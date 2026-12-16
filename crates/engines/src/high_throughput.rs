//! High-Throughput Engine (Engine B).
//!
//! Owns a [`scheduler::Scheduler`] and shares the model/backend with Engine
//! A. `submit_step` / `collect_step` split a step so that the caller can
//! overlap host-side post-processing of step N-1 (detokenization, HTTP
//! streaming) with the forward of step N on the [`ForwardStream`].
//!
//! When a checkpoint-native DFly2 speculative drafter is loaded and enabled
//! (`with_spec_k(k)` with `k > 0`), decoding steps automatically draft up to
//! `k` candidate tokens per active sequence using read-only target KV caches
//! and verify them losslessly in one batched target forward pass.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, Result, SamplingParams, SequenceRequest, TensorHandle,
    VerifyForwardOutput,
};
use models::dfly2::DraftPolicy;
use scheduler::{Scheduler, SchedulerOutput, StepOutput};

use crate::stream::{ForwardStream, OwnedAttentionMetadata, StreamTicket};
use crate::suffix_drafter::SuffixDrafter;

/// Aggregate speculative decoding metrics.
#[derive(Clone, Debug, Default)]
pub struct SpecMetrics {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub committed: u64,
    pub suffix_rounds: u64,
    pub suffix_drafted: u64,
    pub suffix_accepted: u64,
}

impl SpecMetrics {
    pub fn mean_committed(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.committed as f64 / self.rounds as f64
        }
    }

    pub fn accept_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

struct SeqDflyState {
    /// Post-`output_norm` hidden state `[1, hidden]` at the last accepted/prompt position.
    last_hidden: TensorHandle,
    /// Per DFly2 target index layer: sparse physical KV slots (empty = dense).
    last_selections: Vec<Vec<i32>>,
}

pub struct HighThroughputEngine {
    config: EngineConfig,
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
    scheduler: Scheduler,
    stream: Option<Arc<ForwardStream>>,
    /// Logits of the most recent collected step (`[n_seqs, vocab]`).
    pub last_logits: Option<TensorHandle>,
    pending_batch_tokens: usize,
    /// Request ids in row order of `last_logits`.
    pub last_logits_rows: Vec<u64>,
    /// Maximum DFly2 draft tokens per round (0 = disabled).
    spec_k: usize,
    /// Maximum concurrent decoding sequences to run DFly2 drafting on.
    spec_max_batch: usize,
    /// Per-sequence DFly2 carried state (post-norm hidden + sparse selections).
    dfly_states: HashMap<u64, SeqDflyState>,
    /// Online expected-tokens-per-ms draft policy for single-stream drafting.
    draft_policy: DraftPolicy,
    /// Speculative decoding telemetry.
    spec_metrics: SpecMetrics,
    /// PRNG state for lossless stochastic rejection sampling.
    rng_state: u64,
    /// True when at least one SWA layer uses compact per-sequence ring KV storage.
    has_swa_ring: bool,
    /// Enable n-gram SuffixDrafter lookup bypass + hybrid DFly2 continuation.
    suffix_draft_enabled: bool,
    /// Per-sequence incremental n-gram suffix drafters (cleaned up on finish/abort).
    suffix_drafters: HashMap<u64, SuffixDrafter>,
}

#[derive(Clone, Debug, Default)]
struct DraftPlanMeta {
    dfly_confs: Vec<f32>,
    lookup_match_len: usize,
    lookup_count: usize,
}

/// Collision-resistant 128-bit key over an exact token prefix for SWA tail snapshots.
fn prefix_hash_128(tokens: &[u32]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for &tok in tokens {
        let v = tok as u64;
        h1 ^= v;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2 ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h2 ^= h2 >> 30;
    }
    h1 ^= tokens.len() as u64;
    h1 = h1.wrapping_mul(0x94d0_49bb_1331_11eb);
    h1 ^= h1 >> 31;
    h2 ^= tokens.len() as u64;
    h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
    h2 ^= h2 >> 31;
    ((h1 as u128) << 64) | (h2 as u128)
}

fn allocate_model_kv_caches(
    config: &EngineConfig,
    model: &dyn CausalLM,
    backend: &dyn ComputeBackend,
) -> Result<bool> {
    let (blocks, bs) = (config.scheduler.num_kv_blocks, config.scheduler.block_size);
    let max_seqs = config.scheduler.max_num_seqs.max(1);
    let max_step_per_seq = config
        .scheduler
        .per_request_chunk_cap
        .min(config.scheduler.max_num_batched_tokens)
        .max(32);
    let mut has_swa_ring = false;
    for l in (0..model.num_layers()).filter(|&l| model.layer_needs_kv_cache(l)) {
        let prefix = model.kv_cache_layer_prefix(l);
        if let Some(window) = model.layer_sliding_window(l) {
            let ring_cap = window + max_step_per_seq + 64;
            if max_seqs * ring_cap < blocks * bs
                && backend.allocate_swa_kv_cache(
                    &prefix,
                    blocks,
                    bs,
                    max_seqs,
                    ring_cap,
                    window,
                    model.num_kv_heads(),
                    model.head_dim(),
                )?
            {
                has_swa_ring = true;
                continue;
            }
        }
        backend.allocate_kv_cache(&prefix, blocks, bs, model.num_kv_heads(), model.head_dim())?;
    }
    model.allocate_aux_kv_caches(backend, blocks, bs)?;
    Ok(has_swa_ring)
}

enum ForwardResult {
    Standard(StreamTicket<TensorHandle>),
    Export {
        ticket: StreamTicket<VerifyForwardOutput>,
        /// For each scheduled sequence: `(start_row_in_logits, num_rows_in_logits)`.
        row_ranges: Vec<(usize, usize)>,
        /// Draft plan metadata (DFly2 confidences + suffix lookup info) per request_id.
        draft_meta: HashMap<u64, DraftPlanMeta>,
        /// Wall-clock start of the round (includes draft + verify) for DraftPolicy.
        round_start: Instant,
        /// Number of drafting sequences in this step (1 => update single-stream policy).
        draft_batch_size: usize,
    },
}

/// A step that has been submitted to the stream but not collected.
pub struct StepTicket {
    out: SchedulerOutput,
    params: Vec<SamplingParams>,
    forward: Option<ForwardResult>,
}

impl HighThroughputEngine {
    /// Build the engine and allocate the paged KV cache on the backend.
    pub fn new(
        config: EngineConfig,
        model: Arc<dyn CausalLM>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let blocks = config.scheduler.num_kv_blocks;
        let has_swa_ring = allocate_model_kv_caches(&config, model.as_ref(), backend.as_ref())?;
        let mut scheduler = Scheduler::new(config.scheduler.clone());
        scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        scheduler.set_num_blocks(blocks);
        let spec_max_batch = std::env::var("LK_SPEC_MAX_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4);
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1;
        Ok(Self {
            config,
            model,
            backend,
            scheduler,
            stream: None,
            last_logits: None,
            last_logits_rows: Vec::new(),
            pending_batch_tokens: 0,
            spec_k: 0,
            spec_max_batch,
            dfly_states: HashMap::new(),
            draft_policy: DraftPolicy::new(),
            spec_metrics: SpecMetrics::default(),
            rng_state: seed,
            has_swa_ring,
            suffix_draft_enabled: std::env::var_os("LK_NO_SUFFIX_DRAFT").is_none(),
            suffix_drafters: HashMap::new(),
        })
    }

    /// Route forwards through a dedicated stream thread (overlap scheduler).
    pub fn with_stream(mut self, stream: Arc<ForwardStream>) -> Self {
        self.stream = Some(stream);
        self
    }

    /// Enable checkpoint-native DFly2 speculative decoding up to `spec_k` draft
    /// tokens per round (0 disables speculative decoding).
    pub fn with_spec_k(mut self, spec_k: usize) -> Self {
        let cap = self.model.dfly2_max_draft_tokens();
        self.spec_k = if self.model.supports_dfly2(self.backend.as_ref()) && cap > 0 {
            spec_k.min(cap)
        } else {
            0
        };
        self
    }

    pub fn spec_k(&self) -> usize {
        self.spec_k
    }

    pub fn spec_metrics(&self) -> &SpecMetrics {
        &self.spec_metrics
    }

    pub fn has_swa_ring(&self) -> bool {
        self.has_swa_ring
    }

    pub fn with_suffix_draft(mut self, enabled: bool) -> Self {
        self.suffix_draft_enabled = enabled;
        self
    }

    fn dfly_active(&self) -> bool {
        self.spec_k > 0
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

    /// Abort a request and release its KV, recurrent, and speculative state.
    pub fn abort(&mut self, request_id: u64) -> bool {
        self.dfly_states.remove(&request_id);
        self.suffix_drafters.remove(&request_id);
        self.backend.reset_recurrent_state(request_id);
        self.scheduler.abort(request_id)
    }

    /// Hot-swap the model (prefix cache must be dropped).
    pub fn swap_model(&mut self, model: Arc<dyn CausalLM>) -> Result<()> {
        if model.num_layers() != self.model.num_layers()
            || model.head_dim() != self.model.head_dim()
            || model.num_kv_heads() != self.model.num_kv_heads()
        {
            self.has_swa_ring =
                allocate_model_kv_caches(&self.config, model.as_ref(), self.backend.as_ref())?;
        } else {
            model.allocate_aux_kv_caches(
                self.backend.as_ref(),
                self.config.scheduler.num_kv_blocks,
                self.config.scheduler.block_size,
            )?;
        }
        self.scheduler.clear_prefix_cache();
        self.dfly_states.clear();
        self.suffix_drafters.clear();
        self.model = model;
        if !self.model.supports_dfly2(self.backend.as_ref()) {
            self.spec_k = 0;
        }
        Ok(())
    }

    /// Execute a backend closure on the forward stream (when configured) so all
    /// CUDA ops share one thread and never race KV operations.
    fn run_on_backend<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn ComputeBackend) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        match &self.stream {
            Some(stream) => stream.run(f).wait(),
            None => f(self.backend.as_ref()),
        }
    }

    /// Run SuffixDrafter + DFly2 drafting for eligible decoding sequences before scheduling.
    #[allow(clippy::type_complexity)]
    #[allow(clippy::needless_range_loop)]
    fn draft_for_decode_step(
        &mut self,
    ) -> Result<(HashMap<u64, Vec<u32>>, HashMap<u64, DraftPlanMeta>)> {
        let mut draft_map = HashMap::new();
        let mut meta_map: HashMap<u64, DraftPlanMeta> = HashMap::new();
        if !self.dfly_active() {
            return Ok((draft_map, meta_map));
        }
        // Skip drafting only when prefill work will actually piggyback onto THIS
        // step: during decode-only steps reserved by `decode_prefill_interval > 1`,
        // keep speculative drafting active at full decode speed.
        let any_prefill = (!self.scheduler.waiting.is_empty()
            || self
                .scheduler
                .running
                .iter()
                .any(|e| !e.seq.is_finished() && e.seq.remaining_prefill_tokens() > 0))
            && self.scheduler.next_step_allows_piggyback_prefill();
        if any_prefill {
            return Ok((draft_map, meta_map));
        }
        // Collect eligible decoding sequences that have carried DFly2 hidden state.
        let ctx_len = self.scheduler.config.context_len;
        let pool_cap = self.scheduler.pool.num_blocks() * self.scheduler.config.block_size;
        let mut eligible: Vec<usize> = Vec::new();
        for (idx, e) in self.scheduler.running.iter().enumerate() {
            if !e.seq.is_decoding() || e.seq.is_finished() {
                continue;
            }
            if !self.dfly_states.contains_key(&e.seq.request_id) {
                continue;
            }
            let start = e.seq.num_computed_tokens;
            let rem_ctx = ctx_len.saturating_sub(start);
            let rem_pool = pool_cap.saturating_sub(start);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.generated_tokens.len())
            } else {
                usize::MAX
            };
            if rem_ctx >= 2 && rem_pool >= 2 && rem_max >= 2 {
                eligible.push(idx);
            }
        }
        let total_bsz = eligible.len();
        if total_bsz == 0 || total_bsz > self.spec_max_batch {
            return Ok((draft_map, meta_map));
        }
        // Scale draft window with concurrent decode batch size so total verify
        // tokens stay in the sweet spot of GPU/CPU MoE amortization.
        let k_cap = match total_bsz {
            1 => self.spec_k,
            2 => self.spec_k.min(4),
            3 | 4 => self.spec_k.min(3),
            _ => self.spec_k.min(2),
        };
        if k_cap == 0 {
            return Ok((draft_map, meta_map));
        }
        // Suffix lookup / hybrid extension can stretch single-stream verify up to 7 drafts (W=8).
        let suffix_max_cap = match total_bsz {
            1 => 7usize,
            2 => 5usize,
            _ => k_cap,
        };
        let fixed_k = std::env::var_os("LK_SPEC_FIXED_K").is_some();

        // Phase A: Sync per-sequence SuffixDrafter and check pure-lookup bypass
        // (0.01 ms CPU lookup -> skips ~10 ms DFly2 forward on strong suffix hits!).
        let mut dfly_eligible: Vec<usize> = Vec::with_capacity(total_bsz);
        for &idx in &eligible {
            let e = &self.scheduler.running[idx];
            let req_id = e.seq.request_id;
            let start = e.seq.num_computed_tokens;
            let rem_ctx = ctx_len.saturating_sub(start + 1);
            let rem_pool = pool_cap.saturating_sub(start + 1);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.generated_tokens.len() + 1)
            } else {
                usize::MAX
            };
            let seq_suffix_cap = suffix_max_cap.min(rem_ctx).min(rem_pool).min(rem_max);
            if self.suffix_draft_enabled {
                let drafter = self
                    .suffix_drafters
                    .entry(req_id)
                    .or_insert_with(|| SuffixDrafter::new(&e.seq.prompt_tokens));
                drafter.sync_tokens(&e.seq.prompt_tokens, &e.seq.generated_tokens);
                if seq_suffix_cap >= 4 {
                    if let Some((mut l_toks, mlen)) = drafter.draft(&[], 5, seq_suffix_cap) {
                        if l_toks.len() >= 4 {
                            if total_bsz == 1 && !fixed_k {
                                let pick =
                                    self.draft_policy
                                        .choose_k_with_lookup(&[], mlen, l_toks.len());
                                l_toks.truncate(pick);
                            }
                            if !l_toks.is_empty() {
                                let lcnt = l_toks.len();
                                draft_map.insert(req_id, l_toks);
                                meta_map.insert(
                                    req_id,
                                    DraftPlanMeta {
                                        dfly_confs: Vec::new(),
                                        lookup_match_len: mlen,
                                        lookup_count: lcnt,
                                    },
                                );
                                continue;
                            }
                        }
                    }
                }
            }
            dfly_eligible.push(idx);
        }

        let bsz = dfly_eligible.len();
        if bsz == 0 {
            return Ok((draft_map, meta_map));
        }

        let bs = self.scheduler.config.block_size;
        let mut req_ids = Vec::with_capacity(bsz);
        let mut seeds = Vec::with_capacity(bsz);
        let mut positions = Vec::with_capacity(bsz);
        let mut prefix_lens = Vec::with_capacity(bsz);
        let mut max_blocks = 0usize;
        let mut per_seq_k = Vec::with_capacity(bsz);
        let mut per_seq_suffix_cap = Vec::with_capacity(bsz);
        for &idx in &dfly_eligible {
            let e = &self.scheduler.running[idx];
            let start = e.seq.num_computed_tokens;
            req_ids.push(e.seq.request_id);
            seeds.push(e.seq.last_token());
            positions.push(start as u32);
            prefix_lens.push(start as i32);
            max_blocks = max_blocks.max(e.blocks.len());
            let rem_ctx = ctx_len.saturating_sub(start + 1);
            let rem_pool = pool_cap.saturating_sub(start + 1);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.generated_tokens.len() + 1)
            } else {
                usize::MAX
            };
            let rem = rem_ctx.min(rem_pool).min(rem_max);
            per_seq_k.push(k_cap.min(rem));
            per_seq_suffix_cap.push(suffix_max_cap.min(rem));
        }
        let max_k = per_seq_k.iter().copied().max().unwrap_or(0);
        if max_k == 0 {
            return Ok((draft_map, meta_map));
        }

        let mut block_tables = vec![0i32; bsz * max_blocks];
        for (row, &idx) in dfly_eligible.iter().enumerate() {
            if max_blocks > 0 {
                self.scheduler.running[idx]
                    .blocks
                    .write_table(&mut block_tables[row * max_blocks..(row + 1) * max_blocks]);
            }
        }
        let n_sel_layers = req_ids
            .first()
            .and_then(|id| self.dfly_states.get(id))
            .map(|st| st.last_selections.len())
            .unwrap_or(0);
        let mut target_selections: Vec<Vec<Vec<i32>>> = vec![Vec::with_capacity(bsz); n_sel_layers];
        let mut hiddens: Vec<TensorHandle> = Vec::with_capacity(bsz);
        for id in &req_ids {
            let st = &self.dfly_states[id];
            hiddens.push(st.last_hidden.clone());
            for l in 0..n_sel_layers {
                target_selections[l].push(st.last_selections.get(l).cloned().unwrap_or_default());
            }
        }

        let conf_threshold = std::env::var("LK_SPEC_CONF_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.25);
        let policy_opt = if bsz == 1 && total_bsz == 1 && !fixed_k {
            Some(self.draft_policy.clone())
        } else {
            None
        };
        let eff_max_k = match &policy_opt {
            Some(pol) => pol.effective_max_k(max_k),
            None => max_k,
        };
        let model = Arc::clone(&self.model);
        let proposal = self.run_on_backend(move |be| {
            let target_hidden = if hiddens.len() == 1 {
                hiddens[0].clone()
            } else {
                let refs: Vec<&TensorHandle> = hiddens.iter().collect();
                be.stack_rows(&refs)?
            };
            let stop_cb = policy_opt.as_ref().map(|pol| {
                move |prev: &[f32], next: f32| -> bool {
                    !pol.can_beat_prefix(prev, next, eff_max_k)
                }
            });
            let stop_ref: Option<engine_core::DraftEarlyStop<'_>> = stop_cb
                .as_ref()
                .map(|f| f as engine_core::DraftEarlyStop<'_>);
            model.draft_dfly2(
                be,
                &seeds,
                &positions,
                &target_hidden,
                &prefix_lens,
                &block_tables,
                max_blocks,
                bs,
                &target_selections,
                eff_max_k,
                conf_threshold,
                stop_ref,
            )
        })?;

        // Phase B: Optionally extend DFly2 drafts with SuffixDrafter hybrid continuation
        // (stretches DFly2's 5-token cap up to 7 drafts when the draft tail hits a known suffix).
        for b in 0..bsz {
            let id = req_ids[b];
            let mut toks = proposal.tokens[b].clone();
            let mut confs = proposal.confidences[b].clone();
            let cap_b = per_seq_k[b];
            if toks.len() > cap_b {
                toks.truncate(cap_b);
                confs.truncate(cap_b);
            }
            let mut lookup_match_len = 0usize;
            let mut lookup_count = 0usize;
            if self.suffix_draft_enabled
                && !toks.is_empty()
                && toks.len() < per_seq_suffix_cap[b]
                && confs.last().copied().unwrap_or(0.0) >= 0.45
            {
                let ext_budget = per_seq_suffix_cap[b] - toks.len();
                if let Some(drafter) = self.suffix_drafters.get(&id) {
                    if let Some((ext, mlen)) = drafter.draft(&toks, 4, ext_budget) {
                        lookup_match_len = mlen;
                        lookup_count = ext.len();
                        toks.extend_from_slice(&ext);
                    }
                }
            }
            if bsz == 1 && total_bsz == 1 && !fixed_k && !toks.is_empty() {
                let pick = if lookup_count > 0 {
                    self.draft_policy
                        .choose_k_with_lookup(&confs, lookup_match_len, lookup_count)
                } else {
                    self.draft_policy.choose_k(&confs)
                };
                toks.truncate(pick);
                let kept_dfly = confs.len().min(pick);
                confs.truncate(kept_dfly);
                lookup_count = pick.saturating_sub(kept_dfly);
                if lookup_count == 0 {
                    lookup_match_len = 0;
                }
            }
            if !toks.is_empty() {
                draft_map.insert(id, toks);
                meta_map.insert(
                    id,
                    DraftPlanMeta {
                        dfly_confs: confs,
                        lookup_match_len,
                        lookup_count,
                    },
                );
            }
        }
        Ok((draft_map, meta_map))
    }

    /// Plan the step and hand the forward to the stream. Returns `None` when
    /// nothing is runnable (idle).
    pub fn submit_step(&mut self) -> Result<Option<StepTicket>> {
        let round_start = Instant::now();
        if std::env::var_os("LK_SPEC_TIMING").is_some() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static LAST: AtomicU64 = AtomicU64::new(0);
            static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            let ep = EPOCH.get_or_init(Instant::now);
            let now_us = ep.elapsed().as_micros() as u64;
            let prev = LAST.swap(now_us, Ordering::Relaxed);
            if prev > 0 {
                eprintln!(
                    "[period] submit_gap={:.2}ms",
                    (now_us - prev) as f64 / 1000.0
                );
            }
        }
        let (draft_map, draft_meta) = self.draft_for_decode_step()?;
        let draft_batch_size = draft_map.len();
        if std::env::var_os("LK_SPEC_TIMING").is_some() {
            eprintln!(
                "[round] draft={:.2}ms",
                round_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        let out = if self.has_swa_ring {
            let backend = Arc::clone(&self.backend);
            let stream = self.stream.clone();
            let mut validate = |req_id: u64, prefix_toks: &[u32]| -> Result<bool> {
                let key = prefix_hash_128(prefix_toks);
                let len = prefix_toks.len();
                match &stream {
                    Some(st) => st
                        .run(move |be| be.restore_swa_snapshot(req_id, key, len))
                        .wait(),
                    None => backend.restore_swa_snapshot(req_id, key, len),
                }
            };
            self.scheduler
                .schedule_with_drafts_and_prefix_validator(&draft_map, Some(&mut validate))?
        } else {
            self.scheduler.schedule_with_drafts(&draft_map)?
        };
        for id in &out.preempted {
            self.dfly_states.remove(id);
            self.suffix_drafters.remove(id);
        }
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
        // Per-sequence batch context: request ids and only the small trailing
        // window of prior tokens needed by n-gram modules (Engram / PLE look
        // back at most `ngram_size - 1`, <= 8 tokens). Avoids O(L^2) cloning
        // of full multi-K prompts on every decode step.
        const HISTORY_WINDOW: usize = 16;
        let mut seq_ids = Vec::with_capacity(out.scheduled.len());
        let mut history: Vec<Vec<u32>> = Vec::with_capacity(out.scheduled.len());
        for s in &out.scheduled {
            seq_ids.push(s.request_id);
            let hist = self
                .scheduler
                .running_entry(s.running_index)
                .map(|e| {
                    let n = e.seq.num_computed_tokens;
                    let start = n.saturating_sub(HISTORY_WINDOW);
                    let plen = e.seq.prompt_tokens.len();
                    let mut t = Vec::with_capacity(n - start);
                    for p in start..n {
                        if p < plen {
                            t.push(e.seq.prompt_tokens[p]);
                        } else if let Some(&tok) = e.seq.generated_tokens.get(p - plen) {
                            t.push(tok);
                        }
                    }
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

        let forward = if self.dfly_active() {
            // Compute which flattened rows need logits + exported hidden/selections:
            // - speculative decode seqs need ALL `1 + k` verify rows
            // - normal emitting seqs (prefill end or non-spec decode) need only their last row
            // - non-emitting prefill chunks need 0 rows
            let mut logit_rows: Vec<u32> = Vec::new();
            let mut row_ranges: Vec<(usize, usize)> = Vec::with_capacity(out.scheduled.len());
            for s in &out.scheduled {
                if !s.emits {
                    row_ranges.push((0, 0));
                } else if s.is_decode && !s.spec_drafts.is_empty() {
                    let start = logit_rows.len();
                    for j in 0..s.num_new_tokens {
                        logit_rows.push((s.batch_offset + j) as u32);
                    }
                    row_ranges.push((start, s.num_new_tokens));
                } else {
                    let start = logit_rows.len();
                    logit_rows.push((s.batch_offset + s.num_new_tokens - 1) as u32);
                    row_ranges.push((start, 1));
                }
            }
            if logit_rows.is_empty() {
                logit_rows.push((out.num_tokens() - 1) as u32);
            }
            let ticket = match &self.stream {
                Some(stream) => stream.submit_forward_export(
                    Arc::clone(&self.model),
                    out.input_ids.clone(),
                    out.positions.clone(),
                    attn,
                    logit_rows,
                    false,
                ),
                None => {
                    let result = self.model.forward_export(
                        &out.input_ids,
                        &out.positions,
                        &attn.context(self.backend.as_ref(), false),
                        &logit_rows,
                    );
                    StreamTicket::from_result(result)
                }
            };
            ForwardResult::Export {
                ticket,
                row_ranges,
                draft_meta,
                round_start,
                draft_batch_size,
            }
        } else {
            let ticket = match &self.stream {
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
            ForwardResult::Standard(ticket)
        };
        Ok(Some(StepTicket {
            out,
            params,
            forward: Some(forward),
        }))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Save SWA tail-window snapshots for sequences completing prefill or finishing
    /// generation while their ring slots are still live (before `update_after_verify`
    /// retires them and before `reset_recurrent_state` frees their slots).
    fn save_swa_snapshots_before_update(
        &self,
        out: &SchedulerOutput,
        committed: &[Vec<u32>],
    ) -> Result<()> {
        let bs = self.config.scheduler.block_size.max(1);
        let context_len = self.config.scheduler.context_len;
        let eos_id = self.scheduler.eos_token_id;
        for (row, s) in out.scheduled.iter().enumerate() {
            if !s.emits {
                continue;
            }
            let Some(e) = self.scheduler.running_entry(s.running_index) else {
                continue;
            };
            // 1. Prompt-prefix snapshot right after prefill completes (for identical prompt reuse).
            if !s.is_decode {
                let snap_len = (e.seq.prompt_tokens.len().saturating_sub(1) / bs) * bs;
                if snap_len > 0 {
                    let key = prefix_hash_128(&e.seq.prompt_tokens[..snap_len]);
                    let req_id = s.request_id;
                    self.run_on_backend(move |be| be.save_swa_snapshot(req_id, key, snap_len))?;
                }
            }
            // 2. Full-conversation snapshot when this step finishes the sequence (multi-turn reuse).
            let toks = committed.get(row).map(|v| v.as_slice()).unwrap_or(&[]);
            let step_advance = if s.is_decode && !s.spec_drafts.is_empty() {
                toks.len().clamp(1, s.num_new_tokens)
            } else {
                s.num_new_tokens
            };
            let mut gen_len = e.seq.generated_tokens.len();
            let mut will_finish = false;
            for &token in toks {
                gen_len += 1;
                let hit_eos = eos_id == Some(token) && !e.seq.sampling.ignore_eos;
                let hit_max = e.seq.sampling.max_tokens > 0 && gen_len >= e.seq.sampling.max_tokens;
                let hit_ctx = e.seq.prompt_tokens.len() + gen_len >= context_len;
                if hit_eos || hit_max || hit_ctx {
                    will_finish = true;
                    break;
                }
            }
            if will_finish {
                let new_computed = e.seq.num_computed_tokens + step_advance;
                let snap_len = (new_computed / bs) * bs;
                if snap_len > 0 {
                    let mut full = Vec::with_capacity(
                        e.seq.prompt_tokens.len() + e.seq.generated_tokens.len() + toks.len(),
                    );
                    full.extend_from_slice(&e.seq.prompt_tokens);
                    full.extend_from_slice(&e.seq.generated_tokens);
                    full.extend_from_slice(toks);
                    if full.len() >= snap_len {
                        let key = prefix_hash_128(&full[..snap_len]);
                        let req_id = s.request_id;
                        self.run_on_backend(move |be| be.save_swa_snapshot(req_id, key, snap_len))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Wait for the forward, verify/sample and advance the scheduler.
    pub fn collect_step(&mut self, ticket: StepTicket) -> Result<Vec<StepOutput>> {
        let StepTicket {
            out,
            params,
            forward,
        } = ticket;
        let mut results = match forward {
            Some(ForwardResult::Standard(f)) => {
                let logits = f.wait()?;
                self.last_logits = Some(logits.clone());
                self.last_logits_rows = out.scheduled.iter().map(|s| s.request_id).collect();
                let sampled =
                    self.backend
                        .sample_next_tokens(&logits, out.scheduled.len(), &params)?;
                if self.has_swa_ring {
                    let committed_std: Vec<Vec<u32>> = (0..out.scheduled.len())
                        .map(|r| vec![sampled.get(r).copied().unwrap_or(0)])
                        .collect();
                    self.save_swa_snapshots_before_update(&out, &committed_std)?;
                }
                self.scheduler.update_after_forward(&out, &sampled)
            }
            Some(ForwardResult::Export {
                ticket,
                row_ranges,
                draft_meta,
                round_start,
                draft_batch_size,
            }) => {
                let fw0 = Instant::now();
                let export = ticket.wait()?;
                let forward_ms = fw0.elapsed().as_secs_f64() * 1000.0;
                let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                if std::env::var_os("LK_SPEC_TIMING").is_some() {
                    eprintln!(
                        "[round] forward_wait={forward_ms:.2}ms round_so_far={round_ms:.2}ms"
                    );
                }
                self.last_logits = Some(export.logits.clone());
                self.last_logits_rows = out.scheduled.iter().map(|s| s.request_id).collect();

                let total_rows = export.logits.shape()[0];
                let vocab = export.logits.shape()[1];
                let all_greedy = out
                    .scheduled
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.emits)
                    .all(|(i, _)| params[i].is_greedy());

                // Fast path 1: GPU argmax when all emitting sequences are greedy (4 B/row D2H!)
                let argmax_ids: Option<Vec<u32>> = if all_greedy {
                    let logits_t = export.logits.clone();
                    Some(self.run_on_backend(move |be| be.argmax(&logits_t))?)
                } else {
                    None
                };
                // Fast path 2: GPU exact stochastic verification when any emitting sequence has
                // temperature > 0 (12 B/row D2H, zero full-vocab transfer or host sort!).
                let gpu_verified: Option<Vec<(f32, u32, u32)>> = if !all_greedy {
                    let mut row_drafts = vec![-1i32; total_rows];
                    let mut row_params = vec![SamplingParams::default(); total_rows];
                    let mut row_seeds = vec![1u64; total_rows];
                    for (seq_i, s) in out.scheduled.iter().enumerate() {
                        if !s.emits {
                            continue;
                        }
                        let (r0, rcnt) = row_ranges[seq_i];
                        let base_seed = params[seq_i].seed.unwrap_or_else(|| self.next_u64());
                        for j in 0..rcnt {
                            let r = r0 + j;
                            if r < total_rows {
                                row_params[r] = params[seq_i].clone();
                                row_seeds[r] = base_seed
                                    .wrapping_add((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                                    .max(1);
                                if j < s.spec_drafts.len() {
                                    row_drafts[r] = s.spec_drafts[j] as i32;
                                }
                            }
                        }
                    }
                    let logits_t = export.logits.clone();
                    self.run_on_backend(move |be| {
                        be.verify_stochastic_rows(&logits_t, &row_drafts, &row_params, &row_seeds)
                    })?
                } else {
                    None
                };
                // Fallback: host logits only when backend does not implement GPU stochastic verify.
                let host_logits: Option<Vec<f32>> = if !all_greedy && gpu_verified.is_none() {
                    let logits_t = export.logits.clone();
                    Some(self.run_on_backend(move |be| be.get_floats(&logits_t))?)
                } else {
                    None
                };

                let mut committed: Vec<Vec<u32>> = Vec::with_capacity(out.scheduled.len());
                let mut keep_rows: Vec<(u64, usize)> = Vec::new();
                for (seq_i, s) in out.scheduled.iter().enumerate() {
                    if !s.emits {
                        committed.push(Vec::new());
                        continue;
                    }
                    let (r0, rcnt) = row_ranges[seq_i];
                    if s.spec_drafts.is_empty() {
                        let tok = if let Some(ref am) = argmax_ids {
                            am[r0]
                        } else if let Some(ref gv) = gpu_verified {
                            gv[r0].1
                        } else {
                            let row = &host_logits.as_ref().unwrap()[r0 * vocab..(r0 + 1) * vocab];
                            let seed = params[seq_i].seed.unwrap_or_else(|| self.next_u64());
                            sample_row(row, &params[seq_i], seed)
                        };
                        committed.push(vec![tok]);
                        keep_rows.push((s.request_id, r0));
                        if s.is_decode && draft_batch_size == 0 && out.scheduled.len() == 1 {
                            // Record baseline 1-token round cost for DraftPolicy.
                            self.draft_policy.observe(&[], 0, round_ms);
                        }
                    } else {
                        let k = s.spec_drafts.len();
                        debug_assert_eq!(rcnt, 1 + k);
                        let (toks, accepted) = if let Some(ref am) = argmax_ids {
                            let mut a = 0usize;
                            let mut out_toks = Vec::with_capacity(1 + k);
                            while a < k && am[r0 + a] == s.spec_drafts[a] {
                                out_toks.push(s.spec_drafts[a]);
                                a += 1;
                            }
                            out_toks.push(am[r0 + a]);
                            (out_toks, a)
                        } else if let Some(ref gv) = gpu_verified {
                            if params[seq_i].is_greedy() {
                                let mut a = 0usize;
                                let mut out_toks = Vec::with_capacity(1 + k);
                                while a < k && gv[r0 + a].1 == s.spec_drafts[a] {
                                    out_toks.push(s.spec_drafts[a]);
                                    a += 1;
                                }
                                out_toks.push(gv[r0 + a].1);
                                (out_toks, a)
                            } else {
                                let seed = params[seq_i].seed.unwrap_or_else(|| self.next_u64());
                                let mut rng = XorShift64::new(seed ^ 0x5a5a_a5a5_f0f0_0f0f);
                                let mut a = 0usize;
                                let mut out_toks = Vec::with_capacity(1 + k);
                                while a < k {
                                    let (p_d, _full, res_tok) = gv[r0 + a];
                                    if rng.next_f32() < p_d {
                                        out_toks.push(s.spec_drafts[a]);
                                        a += 1;
                                    } else {
                                        out_toks.push(res_tok);
                                        break;
                                    }
                                }
                                if out_toks.len() == k {
                                    out_toks.push(gv[r0 + k].1);
                                }
                                (out_toks, a)
                            }
                        } else if params[seq_i].is_greedy() {
                            let hl = host_logits.as_ref().unwrap();
                            let mut a = 0usize;
                            let mut out_toks = Vec::with_capacity(1 + k);
                            while a < k {
                                let row = &hl[(r0 + a) * vocab..(r0 + a + 1) * vocab];
                                let best = argmax_slice(row);
                                if best == s.spec_drafts[a] {
                                    out_toks.push(s.spec_drafts[a]);
                                    a += 1;
                                } else {
                                    out_toks.push(best);
                                    break;
                                }
                            }
                            if out_toks.len() == k {
                                let row = &hl[(r0 + k) * vocab..(r0 + k + 1) * vocab];
                                out_toks.push(argmax_slice(row));
                            }
                            (out_toks, a)
                        } else {
                            let hl = host_logits.as_ref().unwrap();
                            let seed = params[seq_i].seed.unwrap_or_else(|| self.next_u64());
                            verify_stochastic(hl, r0, vocab, &s.spec_drafts, &params[seq_i], seed)
                        };
                        self.spec_metrics.rounds += 1;
                        self.spec_metrics.drafted += k as u64;
                        self.spec_metrics.accepted += accepted as u64;
                        self.spec_metrics.committed += toks.len() as u64;
                        if let Some(meta) = draft_meta.get(&s.request_id) {
                            let n_dfly = meta.dfly_confs.len();
                            if meta.lookup_count > 0 {
                                self.spec_metrics.suffix_rounds += 1;
                                self.spec_metrics.suffix_drafted += meta.lookup_count as u64;
                                let suffix_acc = accepted.saturating_sub(n_dfly);
                                self.spec_metrics.suffix_accepted += suffix_acc as u64;
                                if draft_batch_size == 1 && accepted >= n_dfly {
                                    self.draft_policy.observe_lookup(
                                        meta.lookup_match_len,
                                        meta.lookup_count,
                                        suffix_acc,
                                    );
                                }
                            }
                            if draft_batch_size == 1 && !meta.dfly_confs.is_empty() {
                                self.draft_policy.observe(
                                    &meta.dfly_confs,
                                    accepted.min(n_dfly),
                                    round_ms,
                                );
                            }
                        }
                        committed.push(toks);
                        keep_rows.push((s.request_id, r0 + accepted));
                    }
                }

                if self.has_swa_ring {
                    self.save_swa_snapshots_before_update(&out, &committed)?;
                }
                let results = self.scheduler.update_after_verify(&out, &committed);
                if std::env::var_os("LK_SPEC_TIMING").is_some() {
                    eprintln!(
                        "[round] FULL={:.2}ms (post-forward host={:.2}ms)",
                        round_start.elapsed().as_secs_f64() * 1000.0,
                        round_start.elapsed().as_secs_f64() * 1000.0 - forward_ms
                    );
                }

                // Extract per-request carried DFly2 hidden state and sparse selections
                // for sequences that are still running after this step.
                let finished_ids: Vec<u64> = results
                    .iter()
                    .filter_map(|r| match r {
                        StepOutput::Finished { request_id, .. } => Some(*request_id),
                        _ => None,
                    })
                    .collect();
                for id in &finished_ids {
                    self.dfly_states.remove(id);
                }
                for (req_id, row_idx) in keep_rows {
                    if finished_ids.contains(&req_id) {
                        continue;
                    }
                    let hidden_row = if total_rows == 1 && row_idx == 0 {
                        export.hidden.clone()
                    } else {
                        let h = export.hidden.clone();
                        let r = row_idx as u32;
                        self.run_on_backend(move |be| be.gather_rows(&h, &[r]))?
                    };
                    let sels: Vec<Vec<i32>> = export
                        .target_selections
                        .iter()
                        .map(|layer_sels| layer_sels.get(row_idx).cloned().unwrap_or_default())
                        .collect();
                    self.dfly_states.insert(
                        req_id,
                        SeqDflyState {
                            last_hidden: hidden_row,
                            last_selections: sels,
                        },
                    );
                }
                results
            }
            None => Vec::new(),
        };
        // Requests that failed admission (e.g. KV pool too small) must still
        // terminate so callers do not hang waiting for tokens.
        for (id, _why) in &out.failed {
            self.backend.reset_recurrent_state(*id);
            self.dfly_states.remove(id);
            self.suffix_drafters.remove(id);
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
                self.dfly_states.remove(request_id);
                self.suffix_drafters.remove(request_id);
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

#[inline]
fn argmax_slice(row: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Build the normalized target probability distribution `(token_id, prob)` for
/// one logit row under `params` (temperature, top-k, top-p).
fn target_probs(row: &[f32], params: &SamplingParams) -> Vec<(usize, f32)> {
    let mut cands: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
    if params.top_k > 0 && params.top_k < cands.len() {
        cands.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(params.top_k);
    }
    if params.top_p < 1.0 {
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max = cands[0].1;
        let exp: f32 = cands.iter().map(|(_, v)| (v - max).exp()).sum();
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        for (i, (_, v)) in cands.iter().enumerate() {
            cum += (v - max).exp() / exp;
            if cum > params.top_p {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep);
    }
    let max = cands
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let temp = params.temperature.max(1e-6);
    let mut sum = 0.0f32;
    for (_, v) in &mut cands {
        let w = ((*v - max) / temp).exp();
        *v = w;
        sum += w;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for (_, v) in &mut cands {
        *v *= inv;
    }
    cands
}

fn draw_from_probs(probs: &[(usize, f32)], rng: &mut XorShift64) -> u32 {
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= r {
            return id as u32;
        }
    }
    probs.last().map(|&(id, _)| id as u32).unwrap_or(0)
}

fn sample_row(row: &[f32], params: &SamplingParams, seed: u64) -> u32 {
    if params.is_greedy() {
        return argmax_slice(row);
    }
    let probs = target_probs(row, params);
    let mut rng = XorShift64::new(seed);
    draw_from_probs(&probs, &mut rng)
}

/// Lossless Leviathan/Chen rejection sampling for greedy drafts `q(x) = 1[x == d]`
/// against stochastic target distribution `p(x)`:
/// - accept `d` with probability `p(d)`
/// - on rejection, sample from exact residual `p'(x) = p(x) / (1 - p(d))` for `x != d`
/// - if all `k` drafts accepted, sample bonus token from `p_k`.
fn verify_stochastic(
    host_logits: &[f32],
    r0: usize,
    vocab: usize,
    drafts: &[u32],
    params: &SamplingParams,
    seed: u64,
) -> (Vec<u32>, usize) {
    let mut rng = XorShift64::new(seed);
    let k = drafts.len();
    let mut out = Vec::with_capacity(1 + k);
    let mut accepted = 0usize;
    for (j, &d) in drafts.iter().enumerate() {
        let row = &host_logits[(r0 + j) * vocab..(r0 + j + 1) * vocab];
        let mut probs = target_probs(row, params);
        let p_d = probs
            .iter()
            .find(|&&(id, _)| id == d as usize)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        if rng.next_f32() < p_d {
            out.push(d);
            accepted += 1;
        } else {
            // Exact residual distribution: zero out `d` and renormalize.
            let mut rem = 0.0f32;
            for (id, p) in &mut probs {
                if *id == d as usize {
                    *p = 0.0;
                } else {
                    rem += *p;
                }
            }
            if rem > 0.0 {
                let inv = 1.0 / rem;
                for (_, p) in &mut probs {
                    *p *= inv;
                }
                out.push(draw_from_probs(&probs, &mut rng));
            } else {
                out.push(d);
            }
            return (out, accepted);
        }
    }
    let bonus_row = &host_logits[(r0 + k) * vocab..(r0 + k + 1) * vocab];
    let bonus_probs = target_probs(bonus_row, params);
    out.push(draw_from_probs(&bonus_probs, &mut rng));
    (out, accepted)
}
