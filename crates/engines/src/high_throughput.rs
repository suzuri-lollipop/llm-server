//! High-Throughput Engine (Engine B).
//!
//! Owns a [`scheduler::Scheduler`] and shares the model/backend with Engine
//! A. `submit_step` / `collect_step` split a step so that the caller can
//! overlap host-side post-processing of step N-1 (detokenization, HTTP
//! streaming) with the forward of step N on the [`ForwardStream`].

use std::sync::Arc;

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, Result, SamplingParams, SequenceRequest,
};
use scheduler::{Scheduler, SchedulerOutput, StepOutput};

use crate::stream::{ForwardStream, OwnedAttentionMetadata, StreamTicket};

pub struct HighThroughputEngine {
    config: EngineConfig,
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
    scheduler: Scheduler,
    stream: Option<Arc<ForwardStream>>,
    /// Logits of the most recent collected step (`[n_seqs, vocab]`).
    pub last_logits: Option<engine_core::TensorHandle>,
    pending_batch_tokens: usize,
    /// Request ids in row order of `last_logits`.
    pub last_logits_rows: Vec<u64>,
}

/// A step that has been submitted to the stream but not collected.
pub struct StepTicket {
    out: SchedulerOutput,
    params: Vec<SamplingParams>,
    forward: Option<StreamTicket<engine_core::TensorHandle>>,
}

impl HighThroughputEngine {
    /// Build the engine and allocate the paged KV cache on the backend.
    pub fn new(
        config: EngineConfig,
        model: Arc<dyn CausalLM>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let (blocks, bs) = (config.scheduler.num_kv_blocks, config.scheduler.block_size);
        for l in (0..model.num_layers()).filter(|&l| model.layer_needs_kv_cache(l)) {
            backend.allocate_kv_cache(
                &model.kv_cache_layer_prefix(l),
                blocks,
                bs,
                model.num_kv_heads(),
                model.head_dim(),
            )?;
        }
        let mut scheduler = Scheduler::new(config.scheduler.clone());
        scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        scheduler.set_num_blocks(blocks);
        Ok(Self {
            config,
            model,
            backend,
            scheduler,
            stream: None,
            last_logits: None,
            last_logits_rows: Vec::new(),
            pending_batch_tokens: 0,
        })
    }

    /// Route forwards through a dedicated stream thread (overlap scheduler).
    pub fn with_stream(mut self, stream: Arc<ForwardStream>) -> Self {
        self.stream = Some(stream);
        self
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    pub fn scheduler_mut(&mut self) -> &mut Scheduler {
        &mut self.scheduler
    }

    pub fn backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.backend
    }

    pub fn model(&self) -> &Arc<dyn CausalLM> {
        &self.model
    }

    pub fn enqueue(&mut self, req: SequenceRequest) -> Result<()> {
        self.scheduler.add_request(req)
    }

    pub fn has_work(&self) -> bool {
        self.scheduler.has_work()
    }

    /// Hot-swap the model (prefix cache must be dropped).
    pub fn swap_model(&mut self, model: Arc<dyn CausalLM>) -> Result<()> {
        if model.num_layers() != self.model.num_layers()
            || model.head_dim() != self.model.head_dim()
            || model.num_kv_heads() != self.model.num_kv_heads()
        {
            for l in (0..model.num_layers()).filter(|&l| model.layer_needs_kv_cache(l)) {
                self.backend.allocate_kv_cache(
                    &model.kv_cache_layer_prefix(l),
                    self.config.scheduler.num_kv_blocks,
                    self.config.scheduler.block_size,
                    model.num_kv_heads(),
                    model.head_dim(),
                )?;
            }
        }
        self.scheduler.clear_prefix_cache();
        self.model = model;
        Ok(())
    }

    /// Plan the step and hand the forward to the stream. Returns `None` when
    /// nothing is runnable (idle).
    pub fn submit_step(&mut self) -> Result<Option<StepTicket>> {
        let out = self.scheduler.schedule()?;
        if out.input_ids.is_empty() && out.failed.is_empty() {
            return Ok(None);
        }
        if out.input_ids.is_empty() {
            // Nothing to forward, but requests failed admission (e.g. KV pool
            // too small): surface them through collect_step so callers can end
            // the request instead of hanging.
            return Ok(Some(StepTicket {
                out,
                params: Vec::new(),
                forward: None,
            }));
        }
        let params: Vec<SamplingParams> = out
            .scheduled
            .iter()
            .filter_map(|s| self.scheduler.get(s.request_id))
            .map(|r| r.sampling.clone())
            .collect();
        self.pending_batch_tokens = out.num_tokens();
        // Row order of the logits is fixed by the batch, so publish it at submit time.
        self.last_logits_rows = out.scheduled.iter().map(|s| s.request_id).collect();
        let attn = OwnedAttentionMetadata {
            cu_seqlens_q: out.cu_seqlens_q.clone(),
            slot_mapping: out.slot_mapping.clone(),
            seq_lens: out.seq_lens.clone(),
            block_tables: out.block_tables.clone(),
            max_blocks_per_seq: out.max_blocks_per_seq,
            max_seq_len: out.max_seq_len,
            block_size: self.config.scheduler.block_size,
            seq_ids: Vec::new(),
            history: Vec::new(),
        };
        // per-sequence batch context: request ids and the tokens before the batch
        let mut seq_ids = Vec::with_capacity(out.scheduled.len());
        let mut history: Vec<Vec<u32>> = Vec::with_capacity(out.scheduled.len());
        for s in &out.scheduled {
            seq_ids.push(s.request_id);
            let hist = self
                .scheduler
                .running_entry(s.running_index)
                .map(|e| {
                    let mut t = e.seq.prompt_tokens.clone();
                    t.extend_from_slice(&e.seq.generated_tokens);
                    t.truncate(e.seq.num_computed_tokens);
                    t
                })
                .unwrap_or_default();
            history.push(hist);
        }
        // a preempted sequence recomputes from position 0: drop its recurrent state
        for id in &out.preempted {
            self.backend.reset_recurrent_state(*id);
        }
        self.pending_batch_tokens = out.num_tokens();
        let mut attn = attn;
        attn.seq_ids = seq_ids;
        attn.history = history;
        let forward = match &self.stream {
            Some(stream) => stream.submit_forward(
                Arc::clone(&self.model),
                out.input_ids.clone(),
                out.positions.clone(),
                attn,
                false,
            ),
            None => {
                // Run inline on the calling thread but keep the ticket API.
                let result = self.model.forward(
                    &out.input_ids,
                    &out.positions,
                    &attn.context(self.backend.as_ref(), false),
                );
                StreamTicket::from_result(result)
            }
        };
        Ok(Some(StepTicket {
            out,
            params,
            forward: Some(forward),
        }))
    }

    /// Wait for the forward, sample and advance the scheduler.
    pub fn collect_step(&mut self, ticket: StepTicket) -> Result<Vec<StepOutput>> {
        let StepTicket {
            out,
            params,
            forward,
        } = ticket;
        let mut results = match forward {
            Some(f) => {
                let logits = f.wait()?;
                self.last_logits = Some(logits.clone());
                self.last_logits_rows = out.scheduled.iter().map(|s| s.request_id).collect();
                let sampled =
                    self.backend
                        .sample_next_tokens(&logits, out.scheduled.len(), &params)?;
                self.scheduler.update_after_forward(&out, &sampled)
            }
            None => Vec::new(),
        };
        // Requests that failed admission (e.g. KV pool too small) must still
        // terminate so callers do not hang waiting for tokens.
        for (id, _why) in &out.failed {
            self.backend.reset_recurrent_state(*id);
            results.push(StepOutput::Finished {
                request_id: *id,
                reason: engine_core::StopReason::Cancelled,
                token: None,
            });
        }
        // a finished request's recurrent state (DeltaNet state, conv history)
        // is dead weight; drop it so a reused request id starts clean
        for r in &results {
            if let StepOutput::Finished { request_id, .. } = r {
                self.backend.reset_recurrent_state(*request_id);
            }
        }
        Ok(results)
    }

    /// Synchronous convenience: submit + collect (the plan's `step_batched`).
    pub fn step_batched(&mut self) -> Result<Vec<StepOutput>> {
        match self.submit_step()? {
            Some(t) => self.collect_step(t),
            None => Ok(Vec::new()),
        }
    }

    /// Run until every request finished, calling `on_output` for each event.
    pub fn run_until_idle(&mut self, mut on_output: impl FnMut(StepOutput)) -> Result<()> {
        while self.has_work() {
            for o in self.step_batched()? {
                on_output(o);
            }
        }
        Ok(())
    }
}
