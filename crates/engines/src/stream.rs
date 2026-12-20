//! Forward stream: the serialization point for every KV data operation.
//!
//! One dedicated thread executes closures in submission order: model
//! forwards, copy-on-write of blocks, (re)allocation, sampling. This is the
//! "all KV data operations live on the forward stream" rule of the plan: an
//! overlap scheduler may prepare step N+1 while step N is still running, but
//! it can only *enqueue* stream work, never race it.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Shared slot written on the `ForwardStream` thread as soon as step N-1 finishes
/// sampling, allowing a queued lookahead step N (`S-1`) to patch its `input_ids`
/// directly on the stream thread with zero host round-trip bubble.
pub type PendingSampleSlot = Arc<Mutex<Option<Vec<u32>>>>;

/// Reserved owner id matching `backend_cuda::graph::BATCH_GRAPH_OWNER` for
/// pure non-speculative batched decode (`B = 2..=8`) CUDA graph capture (`D-2`).
const BATCH_GRAPH_OWNER: u64 = u64::MAX - 2;

fn pad_block_tables_pow2(attn: &mut OwnedAttentionMetadata) -> u32 {
    let bsz = attn.seq_ids.len();
    if bsz <= 1 || attn.max_blocks_per_seq == 0 {
        return attn
            .max_blocks_per_seq
            .max(1)
            .next_power_of_two()
            .trailing_zeros();
    }
    let old_mb = attn.max_blocks_per_seq;
    let new_mb = old_mb.max(16).next_power_of_two();
    if new_mb > old_mb {
        let mut padded = vec![0i32; bsz * new_mb];
        for i in 0..bsz {
            let src = &attn.block_tables[i * old_mb..(i + 1) * old_mb];
            padded[i * new_mb..i * new_mb + old_mb].copy_from_slice(src);
        }
        attn.block_tables = padded;
        attn.max_blocks_per_seq = new_mb;
    }
    new_mb.trailing_zeros()
}

use engine_core::{
    BatchVisionSlice, ComputeBackend, EngineError, Result, SamplingParams, SeqMropeEntry,
    SpecVerifyRowOut, SpecVerifyRowSpec, TensorHandle,
};

/// Owned attention metadata that can cross the thread boundary.
#[derive(Debug, Clone, Default)]
pub struct OwnedAttentionMetadata {
    pub cu_seqlens_q: Vec<i32>,
    pub slot_mapping: Vec<i32>,
    pub seq_lens: Vec<i32>,
    pub block_tables: Vec<i32>,
    pub max_blocks_per_seq: usize,
    pub max_seq_len: usize,
    pub block_size: usize,
    /// Request id per sequence (recurrent state key).
    pub seq_ids: Vec<u64>,
    /// Tokens preceding the batch, per sequence (n-gram lookups).
    pub history: Vec<Vec<u32>>,
    /// Optional explicit emitting row indices (`None` = last token per sequence;
    /// `Some(vec![])` = non-emitting prefill chunk).
    pub logit_rows: Option<Vec<u32>>,
    /// Multimodal vision embedding slices covering rows in this batch.
    pub vision_embeds: Vec<BatchVisionSlice>,
    /// Optional 3D M-RoPE `[T, H, W]` positions per flattened batch token.
    pub mrope_positions: Option<Vec<[u32; 3]>>,
    /// Per-sequence `(prompt_mrope, rope_delta)` metadata aligned with `seq_ids`.
    pub seq_mrope: Option<Vec<SeqMropeEntry>>,
}

impl OwnedAttentionMetadata {
    pub fn context<'a>(
        &'a self,
        backend: &'a dyn ComputeBackend,
        low_latency: bool,
    ) -> engine_core::ForwardContext<'a> {
        engine_core::ForwardContext {
            profile: if low_latency {
                engine_core::KernelDispatchProfile::LowLatencySingle
            } else {
                engine_core::KernelDispatchProfile::HighThroughputBatched
            },
            cu_seqlens_q: &self.cu_seqlens_q,
            slot_mapping: &self.slot_mapping,
            seq_lens: &self.seq_lens,
            block_tables: &self.block_tables,
            max_blocks_per_seq: self.max_blocks_per_seq,
            max_seq_len: self.max_seq_len,
            block_size: self.block_size,
            backend,
            seq_ids: &self.seq_ids,
            history: &self.history,
            logit_rows: self.logit_rows.as_deref(),
            vision_embeds: &self.vision_embeds,
            mrope_positions: self.mrope_positions.as_deref(),
            seq_mrope: self.seq_mrope.as_deref(),
            mrope_sections: [0, 0, 0],
        }
    }
}

#[allow(clippy::type_complexity)]
enum Command {
    Run(Box<dyn FnOnce(&dyn ComputeBackend) + Send + 'static>),
}

/// A streamed step whose result is still pending.
pub struct StreamTicket<T> {
    rx: Receiver<Result<T>>,
}

#[allow(clippy::type_complexity)]
impl<T> StreamTicket<T> {
    /// A ticket that is already resolved (inline execution).
    pub fn from_result(value: Result<T>) -> Self {
        let (tx, rx) = channel();
        let _ = tx.send(value);
        Self { rx }
    }

    pub fn wait(self) -> Result<T> {
        self.rx
            .recv()
            .map_err(|_| EngineError::Backend("forward stream closed".into()))?
    }

    pub fn try_wait(&self) -> Option<Result<T>> {
        self.rx.try_recv().ok()
    }
}

/// Handle to the stream thread.
pub struct ForwardStream {
    tx: Sender<Command>,
    #[allow(dead_code)]
    handle: Option<JoinHandle<()>>,
    pub backend: Arc<dyn ComputeBackend>,
}

impl ForwardStream {
    pub fn new(backend: Arc<dyn ComputeBackend>) -> Self {
        let (tx, rx) = channel::<Command>();
        let b = Arc::clone(&backend);
        let handle = std::thread::Builder::new()
            .name("forward-stream".into())
            .spawn(move || {
                for Command::Run(f) in rx {
                    f(b.as_ref());
                }
            })
            .expect("spawn forward stream");
        Self {
            tx,
            handle: Some(handle),
            backend,
        }
    }

    fn submit<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn ComputeBackend) -> Result<T> + Send + 'static,
    ) -> StreamTicket<T> {
        let (reply, rx) = channel();
        let wrapped = move |b: &dyn ComputeBackend| {
            let _ = reply.send(f(b));
        };
        // A closed channel means the stream is gone; the ticket then fails on wait().
        let _ = self.tx.send(Command::Run(Box::new(wrapped)));
        StreamTicket { rx }
    }

    /// Run an arbitrary closure serialized on the forward stream thread.
    pub fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn ComputeBackend) -> Result<T> + Send + 'static,
    ) -> StreamTicket<T> {
        self.submit(f)
    }

    /// Queue a model forward. `attn` must already carry `seq_ids` / `history`.
    pub fn submit_forward(
        &self,
        model: Arc<dyn engine_core::CausalLM>,
        input_ids: Vec<u32>,
        positions: Vec<u32>,
        attn: OwnedAttentionMetadata,
        low_latency: bool,
    ) -> StreamTicket<TensorHandle> {
        self.submit(move |b| {
            let graph = attn.seq_ids.len() == 1 && input_ids.len() == 1;
            if graph {
                b.begin_step_tagged(attn.seq_ids[0], 1, &input_ids);
            }
            let out = model.forward(&input_ids, &positions, &attn.context(b, low_latency));
            if graph {
                match (out, b.end_step()) {
                    (Ok(v), Ok(())) => Ok(v),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            } else {
                out
            }
        })
    }

    /// Queue a model forward + post-`end_step()` sampling in a single stream round-trip.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_forward_sampled(
        &self,
        model: Arc<dyn engine_core::CausalLM>,
        input_ids: Vec<u32>,
        positions: Vec<u32>,
        attn: OwnedAttentionMetadata,
        low_latency: bool,
        emit_params: Vec<SamplingParams>,
    ) -> StreamTicket<(TensorHandle, Vec<u32>)> {
        self.submit_forward_sampled_into(
            model,
            input_ids,
            positions,
            attn,
            low_latency,
            emit_params,
            None,
            None,
        )
    }

    /// Queue a model forward + sampling, optionally patching `input_ids` from
    /// `prev_samples` (`S-1` placeholder-lookahead) and publishing sampled tokens
    /// into `sample_out` for the next lookahead step.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_forward_sampled_into(
        &self,
        model: Arc<dyn engine_core::CausalLM>,
        mut input_ids: Vec<u32>,
        positions: Vec<u32>,
        mut attn: OwnedAttentionMetadata,
        low_latency: bool,
        emit_params: Vec<SamplingParams>,
        prev_samples: Option<PendingSampleSlot>,
        sample_out: Option<PendingSampleSlot>,
    ) -> StreamTicket<(TensorHandle, Vec<u32>)> {
        self.submit(move |b| {
            if let Some(prev_slot) = prev_samples {
                if let Some(prev) = prev_slot.lock().expect("pending_sample").as_ref() {
                    let n = input_ids.len().min(prev.len());
                    input_ids[..n].copy_from_slice(&prev[..n]);
                }
            }
            let single_graph = attn.seq_ids.len() == 1 && input_ids.len() == 1;
            let batch_graph = !single_graph
                && (2..=8).contains(&attn.seq_ids.len())
                && input_ids.len() == attn.seq_ids.len()
                && b.can_capture_trunk_graph(input_ids.len(), attn.seq_ids.len());
            if single_graph {
                b.begin_step_tagged(attn.seq_ids[0], 1, &input_ids);
            } else if batch_graph {
                let mb_log2 = pad_block_tables_pow2(&mut attn);
                b.begin_step_tagged(
                    BATCH_GRAPH_OWNER,
                    300 + (mb_log2 << 4) + attn.seq_ids.len() as u32,
                    &input_ids,
                );
            }
            let out = model.forward(&input_ids, &positions, &attn.context(b, low_latency));
            let logits = if single_graph || batch_graph {
                match (out, b.end_step()) {
                    (Ok(v), Ok(())) => v,
                    (Err(e), _) | (_, Err(e)) => return Err(e),
                }
            } else {
                out?
            };
            let sampled =
                if emit_params.is_empty() || logits.shape().first().copied().unwrap_or(0) == 0 {
                    Vec::new()
                } else if emit_params.iter().all(|p| p.is_greedy() || p.top_k == 1) {
                    b.argmax(&logits)?
                } else {
                    b.sample_next_tokens(&logits, emit_params.len(), &emit_params)?
                };
            if let Some(out_slot) = sample_out {
                *out_slot.lock().expect("pending_sample") = Some(sampled.clone());
            }
            Ok((logits, sampled))
        })
    }

    /// Queue an export/verify forward (for DFly2 / Qwen4 MTP speculative decoding).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_forward_export(
        &self,
        model: Arc<dyn engine_core::CausalLM>,
        input_ids: Vec<u32>,
        positions: Vec<u32>,
        attn: OwnedAttentionMetadata,
        logit_rows: Vec<u32>,
        low_latency: bool,
        greedy: bool,
        spec_verify_ids: Vec<u64>,
        graph_tag: Option<(u64, u32)>,
    ) -> StreamTicket<engine_core::VerifyForwardOutput> {
        self.submit(move |b| {
            for &id in &spec_verify_ids {
                b.begin_recurrent_spec_verify(id)?;
            }
            if let Some((rid, tag)) = graph_tag {
                b.begin_step_tagged(rid, tag, &input_ids);
            }
            let ctx = attn.context(b, low_latency);
            let out = if greedy {
                model.forward_export_greedy(&input_ids, &positions, &ctx, &logit_rows)
            } else {
                model.forward_export(&input_ids, &positions, &ctx, &logit_rows)
            };
            if graph_tag.is_some() {
                match (out, b.end_step()) {
                    (Ok(v), Ok(())) => Ok(v),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            } else {
                out
            }
        })
    }

    /// Queue an export/verify forward + post-`end_step()` sampling/`read_argmax_keys`
    /// or Leviathan-Chen stochastic speculative verification in a single stream round-trip.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub fn submit_forward_export_sampled(
        &self,
        model: Arc<dyn engine_core::CausalLM>,
        input_ids: Vec<u32>,
        positions: Vec<u32>,
        attn: OwnedAttentionMetadata,
        logit_rows: Vec<u32>,
        low_latency: bool,
        greedy_export: bool,
        all_greedy_emit: bool,
        row_params: Vec<SamplingParams>,
        verify_specs: Option<Vec<SpecVerifyRowSpec>>,
        spec_verify_ids: Vec<u64>,
        graph_tag: Option<(u64, u32)>,
    ) -> StreamTicket<(
        engine_core::VerifyForwardOutput,
        Vec<u32>,
        Option<Vec<SpecVerifyRowOut>>,
    )> {
        self.submit(move |b| {
            for &id in &spec_verify_ids {
                b.begin_recurrent_spec_verify(id)?;
            }
            if let Some((rid, tag)) = graph_tag {
                b.begin_step_tagged(rid, tag, &input_ids);
            }
            let ctx = attn.context(b, low_latency);
            let out = if greedy_export {
                model.forward_export_greedy(&input_ids, &positions, &ctx, &logit_rows)
            } else {
                model.forward_export(&input_ids, &positions, &ctx, &logit_rows)
            };
            let export = if graph_tag.is_some() {
                match (out, b.end_step()) {
                    (Ok(v), Ok(())) => v,
                    (Err(e), _) | (_, Err(e)) => return Err(e),
                }
            } else {
                out?
            };
            if let Some(specs) = verify_specs {
                let n_rows = export.logits.shape().first().copied().unwrap_or(0);
                let verified = if n_rows == 0 || specs.is_empty() {
                    Vec::new()
                } else {
                    b.verify_speculative_tokens(&export.logits, &specs)?
                };
                return Ok((export, Vec::new(), Some(verified)));
            }
            let sampled = if logit_rows.is_empty() {
                Vec::new()
            } else if let Some(ref keys) = export.greedy_argmax_keys {
                b.read_argmax_keys(keys)?
            } else if all_greedy_emit {
                b.argmax(&export.logits)?
            } else {
                let n_rows = export.logits.shape().first().copied().unwrap_or(0);
                if n_rows == 0 {
                    Vec::new()
                } else {
                    b.sample_next_tokens(&export.logits, n_rows, &row_params)?
                }
            };
            Ok((export, sampled, None))
        })
    }

    pub fn submit_sample(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: Vec<SamplingParams>,
    ) -> StreamTicket<Vec<u32>> {
        let logits = logits.clone();
        self.submit(move |b| b.sample_next_tokens(&logits, num_seqs, &params))
    }

    pub fn copy_blocks(&self, src: Vec<i32>, dst: Vec<i32>) -> StreamTicket<()> {
        self.submit(move |b| b.kv_copy_blocks(&src, &dst))
    }

    pub fn allocate_kv(
        &self,
        layer_prefix: String,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> StreamTicket<()> {
        self.submit(move |b| {
            b.allocate_kv_cache(
                &layer_prefix,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            )
        })
    }

    pub fn sync(&self) -> StreamTicket<()> {
        self.submit(|b| {
            b.synchronize();
            Ok(())
        })
    }

    pub fn get_floats(&self, t: &TensorHandle) -> StreamTicket<Vec<f32>> {
        let t = t.clone();
        self.submit(move |b| b.get_floats(&t))
    }

    /// Block until everything submitted so far has finished.
    pub fn synchronize(&self) -> Result<()> {
        self.sync().wait()
    }
}

impl Drop for ForwardStream {
    fn drop(&mut self) {
        // dropping the sender ends the worker loop
        let (tx, _rx) = channel();
        self.tx = tx;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
