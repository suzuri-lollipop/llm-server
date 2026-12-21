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
    BatchVisionSlice, CausalLM, ComputeBackend, DraftSparseDist, EngineConfig, Result,
    SamplingParams, SequenceRequest, SparseSelectionDevice, SpecVerifyRowOut, SpecVerifyRowSpec,
    TensorHandle, VerifyForwardOutput,
};
use models::dfly2::DraftPolicy;
use scheduler::{Scheduler, SchedulerOutput, StepOutput};

use crate::stream::{ForwardStream, OwnedAttentionMetadata, PendingSampleSlot, StreamTicket};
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

/// Per-sequence exponential moving average of speculative draft acceptance
/// used to adapt per-sequence draft width `k_b` on `B >= 2` batches (`D-3b`).
#[derive(Clone, Copy, Debug, Default)]
struct SeqDraftStats {
    accept_ema: f32,
    rounds: u32,
}

/// Carried decode metadata on [`StepTicket`] enabling zero-bubble async
/// lookahead submission of step N+1 (`S-1`).
struct LookaheadBase {
    attn: OwnedAttentionMetadata,
    positions: Vec<u32>,
    out_slot: PendingSampleSlot,
}

/// A speculatively queued decode step N+1 on [`ForwardStream`] whose `input_ids`
/// are patched on-stream from step N's sampled tokens (`S-1`).
pub struct LookaheadTicket {
    ticket: StreamTicket<(TensorHandle, Vec<u32>)>,
    seq_ids: Vec<u64>,
    next_positions: Vec<u32>,
    next_slots: Vec<i32>,
    next_attn: OwnedAttentionMetadata,
    out_slot: PendingSampleSlot,
}

struct SeqDflyState {
    /// Post-`output_norm` hidden state (`[total_rows, hidden]` when `hidden_row` is `Some(r)`,
    /// or `[1, hidden]` when `hidden_row` is `None`).
    last_hidden: TensorHandle,
    /// Row index inside `last_hidden` (`None` means already a single-row `[1, hidden]` tensor).
    hidden_row: Option<usize>,
    /// Per DFly2 target index layer: sparse physical KV slots (empty = dense).
    last_selections: Vec<Vec<i32>>,
    /// Per DFly2 target index layer: zero-sync device-resident sparse selection handle + row.
    last_selections_device: Vec<Option<(SparseSelectionDevice, usize)>>,
}

struct SeqMtpState {
    /// Trunk pre-head residual `[1, hc * hidden]` of the last committed position
    /// (`pos - 1`), paired with the next token at `pos`.
    pending_h: TensorHandle,
    /// Accepted tokens whose MTP layer KV still holds draft hiddens and need
    /// exact target-hidden overwrite before the next draft pass.
    sync_tokens: Vec<u32>,
    /// Target trunk residuals `[sync_tokens.len(), hc * hidden]` paired with `sync_tokens`.
    sync_hiddens: Option<TensorHandle>,
    /// Position of `sync_tokens[0]` (or of the next seed token when `sync_tokens` is empty).
    next_sync_pos: u32,
    /// Private MTP KV ring slot index (`0..mtp_num_slots`) allocated to this sequence.
    ring_slot: usize,
}

pub struct HighThroughputEngine {
    config: EngineConfig,
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
    scheduler: Scheduler,
    stream: Option<Arc<ForwardStream>>,
    /// Logits of the most recent collected step (`[n_seqs, vocab]`).
    pub last_logits: Option<TensorHandle>,
    /// Whether to retain `last_logits` across steps (true by default for verification;
    /// disabled in the HTTP server to avoid pinning `[T, vocab]` VRAM between steps).
    retain_last_logits: bool,
    pending_batch_tokens: usize,
    /// Request ids in row order of `last_logits`.
    pub last_logits_rows: Vec<u64>,
    /// Maximum DFly2 / in-file MTP draft tokens per round (0 = disabled).
    spec_k: usize,
    /// Maximum concurrent decoding sequences to run speculative drafting on.
    spec_max_batch: usize,
    /// Per-sequence DFly2 carried state (post-norm hidden + sparse selections).
    dfly_states: HashMap<u64, SeqDflyState>,
    /// Per-sequence in-file MTP carried state (Qwen4 `blk.40`).
    mtp_states: HashMap<u64, SeqMtpState>,
    /// Whether extra MTP KV layers have been allocated on the backend.
    mtp_kv_allocated: bool,
    /// Blocks per sequence-private MTP ring (`cap_blocks >= 2`).
    mtp_ring_blocks: usize,
    /// Total sequence-private MTP ring slots allocated in the MTP KV pool.
    mtp_num_slots: usize,
    /// Available MTP ring slot indices (`0..mtp_num_slots`).
    mtp_free_slots: Vec<usize>,
    /// Online expected-tokens-per-ms draft policies for single-stream drafting
    /// (kept separate for greedy vs stochastic sampling because temperature > 0
    /// has a distinct acceptance-vs-confidence curve).
    draft_policy_greedy: DraftPolicy,
    draft_policy_stochastic: DraftPolicy,
    /// Speculative decoding telemetry.
    spec_metrics: SpecMetrics,
    /// PRNG state for lossless stochastic rejection sampling.
    rng_state: u64,
    /// True when at least one SWA layer uses compact per-sequence ring KV storage.
    has_swa_ring: bool,
    /// Enable n-gram SuffixDrafter lookup bypass + hybrid DFly2 continuation.
    suffix_draft_enabled: bool,
    /// True when speculative verification is driven solely by the 0-VRAM
    /// n-gram `SuffixDrafter` (no neural DFly2/DSpark/MTP drafter loaded).
    suffix_only_spec: bool,
    /// Per-sequence incremental n-gram suffix drafters (cleaned up on finish/abort).
    suffix_drafters: HashMap<u64, SuffixDrafter>,
    /// Per-sequence speculative draft acceptance EMA (`D-3b`, `B >= 2`).
    seq_draft_stats: HashMap<u64, SeqDraftStats>,
    /// Cached `LK_NO_ASYNC_OVERLAP` flag (`S-1`).
    no_async_overlap: bool,
    /// True once all routed MoE experts are confirmed resident in GPU VRAM.
    all_experts_gpu_resident: bool,
    /// True between `submit_step` returning `Some(ticket)` and `collect_step` finishing.
    in_flight: bool,
    /// Request ids whose `abort` arrived while a step was in flight (applied in `collect_step`).
    pending_aborts: Vec<u64>,
    /// Cached `LK_NO_MIXED_SPEC` flag (avoid per-step env locks).
    no_mixed_spec: bool,
    /// Cached `LK_SPEC_FIXED_K` flag.
    spec_fixed_k: bool,
    /// Cached `LK_SPEC_CONF_THRESH` value (default `0.25`).
    spec_conf_thresh: f32,
    /// Cached `LK_SPEC_TIMING` flag.
    spec_timing: bool,
}

#[derive(Clone, Debug, Default)]
struct DraftPlanMeta {
    dfly_confs: Vec<f32>,
    draft_dists: Vec<DraftSparseDist>,
    lookup_match_len: usize,
    lookup_count: usize,
}

/// Streaming collision-resistant 128-bit prefix hasher for SWA tail snapshots.
struct PrefixHasher128 {
    h1: u64,
    h2: u64,
    len: usize,
}

impl PrefixHasher128 {
    #[inline]
    fn new() -> Self {
        Self {
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
            len: 0,
        }
    }

    #[inline]
    fn update(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            let v = tok as u64;
            self.h1 ^= v;
            self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01b3);
            self.h2 = (self.h2 ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15))
                .wrapping_mul(0xbf58_476d_1ce4_e5b9);
            self.h2 ^= self.h2 >> 30;
        }
        self.len += tokens.len();
    }

    #[inline]
    fn finish(&self) -> u128 {
        let mut h1 = self.h1 ^ (self.len as u64);
        h1 = h1.wrapping_mul(0x94d0_49bb_1331_11eb);
        h1 ^= h1 >> 31;
        let mut h2 = self.h2 ^ (self.len as u64);
        h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
        h2 ^= h2 >> 31;
        ((h1 as u128) << 64) | (h2 as u128)
    }
}

/// Collision-resistant 128-bit key over an exact token prefix for SWA tail snapshots.
fn prefix_hash_128(tokens: &[u32]) -> u128 {
    let mut h = PrefixHasher128::new();
    h.update(tokens);
    h.finish()
}

/// Stream-hash the first `target_len` tokens across `slices` without heap allocation.
fn prefix_hash_128_slices(slices: &[&[u32]], target_len: usize) -> Option<u128> {
    let mut h = PrefixHasher128::new();
    let mut rem = target_len;
    for &s in slices {
        if rem == 0 {
            break;
        }
        let take = s.len().min(rem);
        h.update(&s[..take]);
        rem -= take;
    }
    (rem == 0).then(|| h.finish())
}

/// Compute `(len, prefix_hash_128)` for `prefix_tokens` and every block-aligned
/// SWA landmark `< prefix_tokens.len()` in one linear pass (returned descending by length).
fn prefix_hashes_for_landmarks(prefix_tokens: &[u32], bs: usize) -> Vec<(usize, u128)> {
    let orig_len = prefix_tokens.len();
    let mut out = Vec::new();
    let mut h = PrefixHasher128::new();
    let mut cur = 0usize;
    for &lm in scheduler::SWA_SNAPSHOT_LANDMARKS {
        if lm >= orig_len {
            break;
        }
        if !lm.is_multiple_of(bs) {
            continue;
        }
        h.update(&prefix_tokens[cur..lm]);
        cur = lm;
        out.push((lm, h.finish()));
    }
    h.update(&prefix_tokens[cur..orig_len]);
    out.push((orig_len, h.finish()));
    out.reverse();
    out
}

fn allocate_model_kv_caches(
    config: &EngineConfig,
    model: &dyn CausalLM,
    backend: &dyn ComputeBackend,
) -> Result<bool> {
    let max_chunk = config
        .scheduler
        .per_request_chunk_cap
        .max(config.scheduler.max_prefill_tokens)
        .min(config.scheduler.context_len.max(1));
    crate::allocate_model_kv_caches(config, model, backend, max_chunk)
}

enum ForwardResult {
    Standard(StreamTicket<(TensorHandle, Vec<u32>)>),
    Export {
        #[allow(clippy::type_complexity)]
        ticket: StreamTicket<(VerifyForwardOutput, Vec<u32>, Option<Vec<SpecVerifyRowOut>>)>,
        /// For each scheduled sequence: `(start_row_in_logits, num_rows_in_logits)`.
        row_ranges: Vec<(usize, usize)>,
        /// Per-request DFly2 confidences + SuffixDrafter lookup metadata.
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
    lookahead: Option<LookaheadBase>,
}

impl StepTicket {
    pub fn scheduled(&self) -> &[scheduler::ScheduledSequence] {
        &self.out.scheduled
    }
}

impl HighThroughputEngine {
    /// Build the engine and allocate the paged KV cache on the backend.
    pub fn new(
        config: EngineConfig,
        model: Arc<dyn CausalLM>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        config.scheduler.validate()?;
        let kv_dtype = engine_core::KvDtype::parse(&config.kv_cache_dtype)?;
        backend.set_kv_cache_dtype(kv_dtype)?;
        let blocks = config.scheduler.num_kv_blocks;
        let has_swa_ring = allocate_model_kv_caches(&config, model.as_ref(), backend.as_ref())?;
        let mut scheduler = Scheduler::new(config.scheduler.clone());
        scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        // When SWA ring KV layers are active, keep prefix cache enabled and validate
        // hits fail-closed via `restore_swa_snapshot` in `submit_step`.
        // For DeepSeek-V4.1 `ratio == 2`, compressed pairs align to block boundaries iff `block_size` is even.
        scheduler.disable_prefix_cache =
            config.model.deepseek41.is_some() && !config.scheduler.block_size.is_multiple_of(2);
        scheduler.set_num_blocks(blocks);
        let spec_max_batch = std::env::var("LK_SPEC_MAX_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8);
        let suffix_draft_enabled = std::env::var_os("LK_NO_SUFFIX_DRAFT").is_none();
        let no_mixed_spec = std::env::var_os("LK_NO_MIXED_SPEC").is_some();
        let spec_fixed_k = std::env::var_os("LK_SPEC_FIXED_K").is_some();
        let spec_conf_thresh = std::env::var("LK_SPEC_CONF_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.25);
        let spec_timing = std::env::var_os("LK_SPEC_TIMING").is_some();
        let no_async_overlap = std::env::var_os("LK_NO_ASYNC_OVERLAP").is_some();
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1;
        let is_block_drafter = config.model.deepseek41.is_some();
        Ok(Self {
            config,
            model,
            backend,
            scheduler,
            stream: None,
            last_logits: None,
            retain_last_logits: true,
            last_logits_rows: Vec::new(),
            pending_batch_tokens: 0,
            spec_k: 0,
            spec_max_batch,
            dfly_states: HashMap::new(),
            mtp_states: HashMap::new(),
            mtp_kv_allocated: false,
            mtp_ring_blocks: 0,
            mtp_num_slots: 0,
            mtp_free_slots: Vec::new(),
            draft_policy_greedy: DraftPolicy::new().with_block_drafter(is_block_drafter),
            draft_policy_stochastic: DraftPolicy::new().with_block_drafter(is_block_drafter),
            spec_metrics: SpecMetrics::default(),
            rng_state: seed,
            has_swa_ring,
            suffix_draft_enabled,
            suffix_only_spec: false,
            suffix_drafters: HashMap::new(),
            seq_draft_stats: HashMap::new(),
            no_async_overlap,
            all_experts_gpu_resident: false,
            in_flight: false,
            pending_aborts: Vec::new(),
            no_mixed_spec,
            spec_fixed_k,
            spec_conf_thresh,
            spec_timing,
        })
    }

    pub fn has_swa_ring(&self) -> bool {
        self.has_swa_ring
    }

    /// Control whether `last_logits` is retained after each `collect_step`.
    /// Defaults to `true` (used by verification tests); HTTP serving sets `false`
    /// so `[T, vocab]` FP32 logit buffers are freed immediately after sampling.
    pub fn set_retain_last_logits(&mut self, retain: bool) {
        self.retain_last_logits = retain;
        if !retain {
            self.last_logits = None;
            self.last_logits_rows.clear();
        }
    }

    /// True when a neural GPU drafter (DFly2 / in-file MTP) runs synchronously inside `submit_step`.
    pub fn is_neural_spec_active(&self) -> bool {
        self.dfly_active() || self.mtp_active()
    }

    /// Enable or disable n-gram SuffixDrafter lookup bypass / hybrid DFly2 extension.
    pub fn with_suffix_draft(mut self, enabled: bool) -> Self {
        self.suffix_draft_enabled = enabled;
        if !enabled && self.suffix_only_spec {
            self.suffix_only_spec = false;
            self.spec_k = 0;
        }
        self
    }

    /// Route forwards through a dedicated stream thread (overlap scheduler).
    pub fn with_stream(mut self, stream: Arc<ForwardStream>) -> Self {
        self.stream = Some(stream);
        self
    }

    /// Enable checkpoint-native DFly2 or in-file MTP speculative decoding up to
    /// `spec_k` draft tokens per round (0 disables speculative decoding).
    pub fn with_spec_k(mut self, spec_k: usize) -> Self {
        self.set_spec_k(spec_k);
        self
    }

    pub fn spec_k(&self) -> usize {
        self.spec_k
    }

    /// Propagate 100% GPU-resident MoE expert status into the engine's adaptive
    /// speculative draft policies so they immediately adopt the flat VRAM cost curve.
    pub fn set_all_experts_gpu_resident(&mut self, resident: bool) {
        self.all_experts_gpu_resident = resident;
        self.draft_policy_greedy
            .set_all_experts_gpu_resident(resident);
        self.draft_policy_stochastic
            .set_all_experts_gpu_resident(resident);
    }

    pub fn all_experts_gpu_resident(&self) -> bool {
        self.all_experts_gpu_resident
    }

    /// Change the active speculative draft width (e.g. `0` to disable for reference runs),
    /// validating model capability, clamping to model limits, and allocating per-sequence
    /// MTP KV ring slots when needed.
    pub fn set_spec_k(&mut self, spec_k: usize) {
        if spec_k == 0 {
            self.spec_k = 0;
            self.suffix_only_spec = false;
            return;
        }
        let dfly_cap = self.model.dfly2_max_draft_tokens();
        let mtp_cap = self.model.mtp_max_draft_tokens();
        if self.model.supports_dfly2(self.backend.as_ref()) && dfly_cap > 0 {
            self.suffix_only_spec = false;
            self.spec_k = spec_k.min(dfly_cap);
        } else if self.model.supports_mtp(self.backend.as_ref()) && mtp_cap > 0 {
            self.suffix_only_spec = false;
            let extra = self.model.extra_kv_cache_layers(self.backend.as_ref());
            let mut ok = true;
            if !self.mtp_kv_allocated && !extra.is_empty() {
                let (blocks, bs) = (
                    self.config.scheduler.num_kv_blocks,
                    self.config.scheduler.block_size,
                );
                // Each active sequence gets its own isolated compact local ring
                // (`mtp_ring_blocks` blocks, up to 2,048 tokens) so parallel decode
                // and mixed prefill never collide in blk.40's KV cache.
                let ring_blocks = blocks.min(2048usize.div_ceil(bs)).max(2);
                let want_slots = self.config.scheduler.max_num_seqs.max(1);
                let fallback_slots = self.spec_max_batch.max(1).min(want_slots);
                let n_kv_heads = self.model.num_kv_heads();
                let head_dim = self.model.head_dim();
                let mut allocated_slots = 0usize;
                for &slots in &[want_slots, fallback_slots, 1usize] {
                    if slots == 0 {
                        continue;
                    }
                    let total_blocks = slots * ring_blocks;
                    let extra_c = extra.clone();
                    let res = self.run_on_backend(move |be| {
                        for prefix in &extra_c {
                            be.allocate_kv_cache(prefix, total_blocks, bs, n_kv_heads, head_dim)?;
                        }
                        Ok(())
                    });
                    if res.is_ok() {
                        allocated_slots = slots;
                        break;
                    } else if slots == 1 {
                        if let Err(e) = res {
                            eprintln!("MTP KV cache allocation failed ({e}); disabling MTP");
                        }
                    }
                }
                if allocated_slots > 0 {
                    self.mtp_kv_allocated = true;
                    self.mtp_ring_blocks = ring_blocks;
                    self.mtp_num_slots = allocated_slots;
                    self.mtp_free_slots = (0..allocated_slots).rev().collect();
                } else {
                    ok = false;
                }
            }
            self.spec_k = if ok { spec_k.min(mtp_cap) } else { 0 };
        } else if self.suffix_draft_enabled && self.model.supports_export_forward() {
            self.suffix_only_spec = true;
            self.spec_k = spec_k.min(7);
        } else {
            self.suffix_only_spec = false;
            self.spec_k = 0;
        }
    }

    fn remove_mtp_state(&mut self, req_id: u64) -> bool {
        if let Some(st) = self.mtp_states.remove(&req_id) {
            if st.ring_slot < self.mtp_num_slots && !self.mtp_free_slots.contains(&st.ring_slot) {
                self.mtp_free_slots.push(st.ring_slot);
            }
            true
        } else {
            false
        }
    }

    fn clear_mtp_states(&mut self) {
        self.mtp_states.clear();
        self.mtp_free_slots = (0..self.mtp_num_slots).rev().collect();
    }

    fn alloc_mtp_ring_slot(&mut self, req_id: u64) -> Option<usize> {
        if let Some(st) = self.mtp_states.get(&req_id) {
            return Some(st.ring_slot);
        }
        self.mtp_free_slots.pop()
    }

    fn mtp_ring_block_table(&self, slot: usize) -> Vec<i32> {
        let start = slot * self.mtp_ring_blocks;
        (start..start + self.mtp_ring_blocks)
            .map(|b| b as i32)
            .collect()
    }

    pub fn spec_metrics(&self) -> &SpecMetrics {
        &self.spec_metrics
    }

    fn dfly_active(&self) -> bool {
        self.spec_k > 0 && self.model.supports_dfly2(self.backend.as_ref())
    }

    fn mtp_active(&self) -> bool {
        self.spec_k > 0 && self.model.supports_mtp(self.backend.as_ref())
    }

    fn spec_active(&self) -> bool {
        self.spec_k > 0
            && (self.dfly_active()
                || self.mtp_active()
                || (self.suffix_only_spec && self.suffix_draft_enabled))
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
    /// If a `StepTicket` is currently in flight, the abort is queued and applied
    /// as soon as `collect_step` finishes so in-flight GPU writes never alias
    /// freed blocks or shift `running_index` mid-step.
    pub fn abort(&mut self, request_id: u64) -> bool {
        if self.in_flight {
            let known = self.scheduler.get(request_id).is_some()
                || self.dfly_states.contains_key(&request_id)
                || self.mtp_states.contains_key(&request_id)
                || self.suffix_drafters.contains_key(&request_id);
            if known && !self.pending_aborts.contains(&request_id) {
                self.pending_aborts.push(request_id);
            }
            return known;
        }
        self.abort_immediate(request_id)
    }

    fn cleanup_request_spec_state(&mut self, request_id: u64) -> bool {
        let had_dfly = self.dfly_states.remove(&request_id).is_some();
        let had_mtp = self.remove_mtp_state(request_id);
        let had_sfx = self.suffix_drafters.remove(&request_id).is_some();
        self.seq_draft_stats.remove(&request_id);
        had_dfly || had_mtp || had_sfx
    }

    fn abort_immediate(&mut self, request_id: u64) -> bool {
        let had_spec = self.cleanup_request_spec_state(request_id);
        let aborted = self.scheduler.abort(request_id);
        if aborted || had_spec {
            let _ = self.run_on_backend(move |be| {
                be.reset_recurrent_state(request_id);
                Ok(())
            });
        }
        aborted
    }

    fn drain_pending_aborts(&mut self) {
        if self.pending_aborts.is_empty() {
            return;
        }
        let ids = std::mem::take(&mut self.pending_aborts);
        for id in ids {
            self.abort_immediate(id);
        }
    }

    /// Hot-swap the model (prefix cache must be dropped).
    pub fn swap_model(&mut self, model: Arc<dyn CausalLM>) -> Result<()> {
        if self.in_flight {
            return Err(engine_core::EngineError::Backend(
                "cannot swap_model while a StepTicket is in flight".into(),
            ));
        }
        let same_shape = model.num_layers() == self.model.num_layers()
            && model.head_dim() == self.model.head_dim()
            && model.num_kv_heads() == self.model.num_kv_heads()
            && (0..model.num_layers()).all(|l| {
                model.layer_needs_kv_cache(l) == self.model.layer_needs_kv_cache(l)
                    && model.layer_kv_window(l) == self.model.layer_kv_window(l)
                    && model.kv_cache_layer_prefix(l) == self.model.kv_cache_layer_prefix(l)
            });
        let cfg_c = self.config.clone();
        let model_c = Arc::clone(&model);
        let blocks = self.config.scheduler.num_kv_blocks;
        let bs = self.config.scheduler.block_size;
        let has_swa_ring = self.run_on_backend(move |be| {
            if !same_shape {
                allocate_model_kv_caches(&cfg_c, model_c.as_ref(), be)
            } else {
                model_c.allocate_aux_kv_caches(be, blocks, bs)?;
                Ok(be.has_swa_ring())
            }
        })?;
        self.has_swa_ring = has_swa_ring;
        self.scheduler.disable_prefix_cache = self.config.model.deepseek41.is_some()
            && !self.config.scheduler.block_size.is_multiple_of(2);
        self.scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        if !same_shape {
            self.scheduler.reset();
        } else {
            self.scheduler.clear_prefix_cache();
        }
        self.dfly_states.clear();
        self.mtp_kv_allocated = false;
        self.mtp_ring_blocks = 0;
        self.mtp_num_slots = 0;
        self.clear_mtp_states();
        self.suffix_drafters.clear();
        self.seq_draft_stats.clear();
        self.suffix_only_spec = false;
        self.model = model;
        let prev_k = self.spec_k;
        self.set_spec_k(prev_k);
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

    /// Run DFly2 (with optional SuffixDrafter bypass/extension) or in-file MTP
    /// drafting for eligible decoding sequences before scheduling.
    #[allow(clippy::type_complexity)]
    #[allow(clippy::needless_range_loop)]
    fn draft_for_decode_step(
        &mut self,
    ) -> Result<(HashMap<u64, Vec<u32>>, HashMap<u64, DraftPlanMeta>)> {
        let mut draft_map = HashMap::new();
        let mut meta_map: HashMap<u64, DraftPlanMeta> = HashMap::new();
        if !self.spec_active() {
            return Ok((draft_map, meta_map));
        }
        // Skip MTP drafting on piggyback prefill steps (keeps Qwen4 recurrent/graph path
        // untouched), while allowing Hy4 DFly2 + SuffixDrafter to ride on mixed decode+prefill
        // steps where prefill already pays the MoE expert read cost (`LK_NO_MIXED_SPEC=1` disables).
        let any_prefill = (!self.scheduler.waiting.is_empty()
            || self
                .scheduler
                .running
                .iter()
                .any(|e| !e.seq.is_finished() && e.seq.remaining_prefill_tokens() > 0))
            && self.scheduler.next_step_allows_piggyback_prefill();
        if any_prefill && (!(self.dfly_active() || self.suffix_only_spec) || self.no_mixed_spec) {
            return Ok((draft_map, meta_map));
        }
        if self.mtp_active() {
            return self.draft_mtp_for_decode_step();
        }
        // Collect eligible decoding sequences that have carried DFly2 hidden state
        // (not needed in standalone 0-VRAM `suffix_only_spec` mode).
        let ctx_len = self.scheduler.config.context_len;
        let pool_cap = self.scheduler.pool.num_blocks() * self.scheduler.config.block_size;
        let mut eligible: Vec<usize> = Vec::new();
        let need_dfly_state = self.dfly_active();
        for (idx, e) in self.scheduler.running.iter().enumerate() {
            if !e.seq.is_decoding() || e.seq.is_finished() {
                continue;
            }
            if need_dfly_state && !self.dfly_states.contains_key(&e.seq.request_id) {
                continue;
            }
            let start = e.seq.num_computed_tokens;
            let rem_ctx = ctx_len.saturating_sub(start);
            let rem_pool = pool_cap.saturating_sub(start);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.total_generated_tokens())
            } else {
                usize::MAX
            };
            if rem_ctx >= 2 && rem_pool >= 2 && rem_max >= 2 {
                eligible.push(idx);
            }
        }
        let total_bsz = eligible.len();
        if total_bsz == 0 {
            return Ok((draft_map, meta_map));
        }
        let allow_dfly = self.dfly_active() && total_bsz <= self.spec_max_batch;
        // Scale draft window with concurrent decode batch size so total verify
        // tokens stay in the sweet spot of GPU/CPU MoE amortization (<= 32 rows).
        let k_cap = match total_bsz {
            1 => self.spec_k,
            2 => self.spec_k.min(4),
            3 | 4 => self.spec_k.min(3),
            5..=8 => self
                .spec_k
                .min((32 / total_bsz).saturating_sub(1).clamp(1, 2)),
            _ => self.spec_k.min(2),
        };
        if k_cap == 0 {
            return Ok((draft_map, meta_map));
        }
        let mut suffix_max_cap = match total_bsz {
            1 => 7usize,
            2 => 5usize,
            3 | 4 => k_cap,
            _ => self.spec_k.min(3),
        };
        if self.suffix_only_spec {
            suffix_max_cap = suffix_max_cap.min(self.spec_k);
        }
        let fixed_k = self.spec_fixed_k;

        // Phase A: Sync per-sequence SuffixDrafter and check pure-lookup bypass
        // (0.01 ms CPU lookup -> skips ~4-10 ms DFly2 forward on strong suffix hits,
        // and stays active even when `total_bsz > spec_max_batch` where DFly2 is skipped!).
        let mut dfly_eligible: Vec<usize> = Vec::with_capacity(total_bsz);
        for &idx in &eligible {
            let e = &self.scheduler.running[idx];
            let req_id = e.seq.request_id;
            let is_greedy = e.seq.sampling.temperature <= 0.0;
            let start = e.seq.num_computed_tokens;
            let rem_ctx = ctx_len.saturating_sub(start + 1);
            let rem_pool = pool_cap.saturating_sub(start + 1);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.total_generated_tokens() + 1)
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
                let min_lookup_drafts = if allow_dfly { 4 } else { 2 };
                let min_match = if allow_dfly { 5 } else { 3 };
                if seq_suffix_cap >= min_lookup_drafts {
                    if let Some((mut l_toks, mlen)) = drafter.draft(&[], min_match, seq_suffix_cap)
                    {
                        if l_toks.len() >= min_lookup_drafts {
                            if total_bsz == 1 && !fixed_k {
                                let pol = if is_greedy {
                                    &self.draft_policy_greedy
                                } else {
                                    &self.draft_policy_stochastic
                                };
                                let pick = pol.choose_k_with_lookup(&[], mlen, l_toks.len());
                                l_toks.truncate(pick);
                            }
                            if !l_toks.is_empty() {
                                let lcnt = l_toks.len();
                                let dists: Vec<DraftSparseDist> = l_toks
                                    .iter()
                                    .map(|&t| DraftSparseDist::deterministic(t))
                                    .collect();
                                draft_map.insert(req_id, l_toks);
                                meta_map.insert(
                                    req_id,
                                    DraftPlanMeta {
                                        dfly_confs: Vec::new(),
                                        draft_dists: dists,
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
            if allow_dfly {
                dfly_eligible.push(idx);
            }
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
            let rot_pos = (start as i64 + e.seq.rope_delta as i64).max(0) as u32;
            positions.push(rot_pos);
            prefix_lens.push(start as i32);
            max_blocks = max_blocks.max(e.blocks.len());
            let rem_ctx = ctx_len.saturating_sub(start + 1);
            let rem_pool = pool_cap.saturating_sub(start + 1);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.total_generated_tokens() + 1)
            } else {
                usize::MAX
            };
            let rem = rem_ctx.min(rem_pool).min(rem_max);
            let mut k_b = k_cap.min(rem);
            if total_bsz >= 2 && !fixed_k {
                if let Some(st) = self.seq_draft_stats.get(&e.seq.request_id) {
                    if st.rounds >= 3 {
                        if st.accept_ema < 0.25 {
                            k_b = k_b.min(1);
                        } else if st.accept_ema > 0.70 {
                            k_b = self.spec_k.min(4).min(rem);
                        }
                    }
                }
            }
            per_seq_k.push(k_b);
            per_seq_suffix_cap.push(suffix_max_cap.min(rem));
        }
        if total_bsz >= 2 && !fixed_k {
            // Keep total verify tokens `sum_b (1 + k_b) <= 32` so batched MoE verify stays fast.
            let mut total_verify: usize = per_seq_k.iter().map(|&k| 1 + k).sum();
            while total_verify > 32 {
                if let Some((idx, &max_v)) = per_seq_k.iter().enumerate().max_by_key(|&(_, &v)| v) {
                    if max_v == 0 {
                        break;
                    }
                    per_seq_k[idx] -= 1;
                    total_verify -= 1;
                } else {
                    break;
                }
            }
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
            .map(|st| {
                st.last_selections
                    .len()
                    .max(st.last_selections_device.len())
            })
            .unwrap_or(0);
        let mut target_selections: Vec<Vec<Vec<i32>>> = vec![Vec::with_capacity(bsz); n_sel_layers];
        let mut target_selections_device: Vec<Vec<Option<(SparseSelectionDevice, usize)>>> =
            vec![Vec::with_capacity(bsz); n_sel_layers];
        let mut hiddens: Vec<(TensorHandle, Option<usize>)> = Vec::with_capacity(bsz);
        for id in &req_ids {
            let st = &self.dfly_states[id];
            hiddens.push((st.last_hidden.clone(), st.hidden_row));
            for l in 0..n_sel_layers {
                target_selections[l].push(st.last_selections.get(l).cloned().unwrap_or_default());
                target_selections_device[l]
                    .push(st.last_selections_device.get(l).and_then(|v| v.clone()));
            }
        }

        let base_conf_threshold = self.spec_conf_thresh;
        let conf_threshold = if bsz >= 5 {
            base_conf_threshold.max(0.40)
        } else {
            base_conf_threshold
        };
        let single_is_greedy = total_bsz == 1
            && bsz == 1
            && self.scheduler.running[dfly_eligible[0]]
                .seq
                .sampling
                .temperature
                <= 0.0;
        let policy_opt = if total_bsz == 1 && bsz == 1 && !fixed_k {
            Some(if single_is_greedy {
                self.draft_policy_greedy.clone()
            } else {
                self.draft_policy_stochastic.clone()
            })
        } else {
            None
        };
        let eff_max_k = match &policy_opt {
            Some(pol) => pol.effective_max_k(max_k),
            None => max_k,
        };
        let seq_sampling: Vec<SamplingParams> = dfly_eligible
            .iter()
            .map(|&idx| self.scheduler.running[idx].seq.sampling.clone())
            .collect();
        let any_stochastic = seq_sampling
            .iter()
            .any(|sp| !sp.is_greedy() && sp.top_k != 1);
        let step_seeds: Option<Vec<u64>> = if any_stochastic {
            let mut ss = Vec::with_capacity(bsz * eff_max_k);
            for (b, sp) in seq_sampling.iter().enumerate() {
                let anchor_pos = positions[b] as u64;
                for step in 0..eff_max_k {
                    let s = match sp.seed {
                        Some(seed) => mix_seed(seed ^ 0xDF17_2026_u64, anchor_pos + step as u64),
                        None => self.next_u64(),
                    };
                    ss.push(s);
                }
            }
            Some(ss)
        } else {
            None
        };
        let model = Arc::clone(&self.model);
        let req_ids_for_draft = req_ids.clone();
        let proposal = self.run_on_backend(move |be| {
            let target_hidden = if hiddens.len() == 1 {
                let (h, row_opt) = &hiddens[0];
                match *row_opt {
                    None => h.clone(),
                    Some(r) => be.slice_rows(h, r, 1)?,
                }
            } else {
                let mut rows_owned: Vec<TensorHandle> = Vec::with_capacity(hiddens.len());
                for (h, row_opt) in &hiddens {
                    match *row_opt {
                        None => rows_owned.push(h.clone()),
                        Some(r) => rows_owned.push(be.slice_rows(h, r, 1)?),
                    }
                }
                let refs: Vec<&TensorHandle> = rows_owned.iter().collect();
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
            if any_stochastic {
                model.draft_block_stochastic(
                    be,
                    &req_ids_for_draft,
                    &seeds,
                    &positions,
                    &target_hidden,
                    &prefix_lens,
                    &block_tables,
                    max_blocks,
                    bs,
                    &target_selections,
                    &target_selections_device,
                    eff_max_k,
                    conf_threshold,
                    stop_ref,
                    Some(&seq_sampling),
                    step_seeds.as_deref(),
                )
            } else {
                model.draft_block_device(
                    be,
                    &req_ids_for_draft,
                    &seeds,
                    &positions,
                    &target_hidden,
                    &prefix_lens,
                    &block_tables,
                    max_blocks,
                    bs,
                    &target_selections,
                    &target_selections_device,
                    eff_max_k,
                    conf_threshold,
                    stop_ref,
                )
            }
        })?;

        // Phase B: Optionally extend DFly2 drafts with SuffixDrafter hybrid continuation
        // (stretches DFly2's 5-token cap up to 7 drafts when the draft tail hits a known suffix).
        for b in 0..bsz {
            let id = req_ids[b];
            let mut toks = proposal.tokens[b].clone();
            let mut confs = proposal.confidences[b].clone();
            let mut dists: Vec<DraftSparseDist> =
                proposal.distributions.get(b).cloned().unwrap_or_else(|| {
                    toks.iter()
                        .map(|&t| DraftSparseDist::deterministic(t))
                        .collect()
                });
            if dists.len() < toks.len() {
                for &t in &toks[dists.len()..] {
                    dists.push(DraftSparseDist::deterministic(t));
                }
            }
            let cap_b = per_seq_k[b];
            if toks.len() > cap_b {
                toks.truncate(cap_b);
                confs.truncate(cap_b);
                dists.truncate(cap_b);
            }
            let mut lookup_match_len = 0usize;
            let mut lookup_count = 0usize;
            let allow_hybrid_suffix = !(self.config.model.deepseek41.is_some() && any_stochastic);
            if self.suffix_draft_enabled
                && allow_hybrid_suffix
                && !toks.is_empty()
                && toks.len() < per_seq_suffix_cap[b]
                && confs.last().copied().unwrap_or(0.0) >= 0.45
            {
                let ext_budget = per_seq_suffix_cap[b] - toks.len();
                if let Some(drafter) = self.suffix_drafters.get(&id) {
                    if let Some((ext, mlen)) = drafter.draft(&toks, 4, ext_budget) {
                        lookup_match_len = mlen;
                        lookup_count = ext.len();
                        for &t in &ext {
                            dists.push(DraftSparseDist::deterministic(t));
                        }
                        toks.extend_from_slice(&ext);
                    }
                }
            }
            if bsz == 1 && total_bsz == 1 && !fixed_k && !toks.is_empty() {
                let pol = if single_is_greedy {
                    &self.draft_policy_greedy
                } else {
                    &self.draft_policy_stochastic
                };
                let pick = if lookup_count > 0 {
                    pol.choose_k_with_lookup(&confs, lookup_match_len, lookup_count)
                } else {
                    pol.choose_k(&confs)
                };
                toks.truncate(pick);
                dists.truncate(pick);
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
                        draft_dists: dists,
                        lookup_match_len,
                        lookup_count,
                    },
                );
            }
        }
        Ok((draft_map, meta_map))
    }

    /// Run in-file MTP (`blk.40`) drafting for eligible decoding sequences.
    #[allow(clippy::type_complexity)]
    fn draft_mtp_for_decode_step(
        &mut self,
    ) -> Result<(HashMap<u64, Vec<u32>>, HashMap<u64, DraftPlanMeta>)> {
        let mut draft_map = HashMap::new();
        let meta_map: HashMap<u64, DraftPlanMeta> = HashMap::new();
        let ctx_len = self.scheduler.config.context_len;
        let bs = self.scheduler.config.block_size;
        let pool_cap = self.scheduler.pool.num_blocks() * bs;
        let mut eligible: Vec<usize> = Vec::new();
        for (idx, e) in self.scheduler.running.iter().enumerate() {
            if !e.seq.is_decoding() || e.seq.is_finished() {
                continue;
            }
            if !self.mtp_states.contains_key(&e.seq.request_id) {
                continue;
            }
            let start = e.seq.num_computed_tokens;
            let rem_ctx = ctx_len.saturating_sub(start);
            let rem_pool = pool_cap.saturating_sub(start);
            let rem_max = if e.seq.sampling.max_tokens > 0 {
                e.seq
                    .sampling
                    .max_tokens
                    .saturating_sub(e.seq.total_generated_tokens())
            } else {
                usize::MAX
            };
            if rem_ctx >= 2 && rem_pool >= 2 && rem_max >= 2 {
                eligible.push(idx);
            }
        }
        // In-file MTP runs per sequence (best at bsz == 1..spec_max_batch).
        let bsz = eligible.len();
        if bsz == 0 || bsz > self.spec_max_batch {
            return Ok((draft_map, meta_map));
        }
        let k_cap = match bsz {
            1 => self.spec_k,
            2 => self.spec_k.min(2),
            _ => self.spec_k.min(1),
        };
        if k_cap == 0 {
            return Ok((draft_map, meta_map));
        }
        // Collect all MTP draft jobs and execute them inside one ForwardStream round-trip,
        // passing each sequence's isolated MTP ring block table (`ring_slot`).
        struct MtpDraftJob {
            req_id: u64,
            seed: u32,
            max_k: usize,
            ring_table: Vec<i32>,
            sync_tokens: Vec<u32>,
            sync_hiddens: Option<TensorHandle>,
            seed_hidden: TensorHandle,
            start_pos: u32,
        }
        let mut jobs = Vec::with_capacity(bsz);
        for &idx in &eligible {
            let (req_id, seed, max_k) = {
                let e = &self.scheduler.running[idx];
                let start = e.seq.num_computed_tokens;
                let rem_ctx = ctx_len.saturating_sub(start + 1);
                let rem_pool = pool_cap.saturating_sub(start + 1);
                let rem_max = if e.seq.sampling.max_tokens > 0 {
                    e.seq
                        .sampling
                        .max_tokens
                        .saturating_sub(e.seq.total_generated_tokens() + 1)
                } else {
                    usize::MAX
                };
                (
                    e.seq.request_id,
                    e.seq.last_token(),
                    k_cap.min(rem_ctx).min(rem_pool).min(rem_max),
                )
            };
            if max_k == 0 {
                continue;
            }
            let (ring_slot, sync_tokens, sync_hiddens, seed_hidden, start_pos) = {
                let st = self.mtp_states.get_mut(&req_id).unwrap();
                let toks = std::mem::take(&mut st.sync_tokens);
                let hids = st.sync_hiddens.take();
                let sp = st.next_sync_pos;
                (st.ring_slot, toks, hids, st.pending_h.clone(), sp)
            };
            let ring_table = self.mtp_ring_block_table(ring_slot);
            jobs.push(MtpDraftJob {
                req_id,
                seed,
                max_k,
                ring_table,
                sync_tokens,
                sync_hiddens,
                seed_hidden,
                start_pos,
            });
        }
        if !jobs.is_empty() {
            let model = Arc::clone(&self.model);
            let all_drafts = self.run_on_backend(move |be| {
                let mut res = Vec::with_capacity(jobs.len());
                for job in jobs {
                    let drafts = model.mtp_sync_and_draft(
                        be,
                        job.req_id,
                        &job.sync_tokens,
                        job.sync_hiddens.as_ref(),
                        Some(job.seed),
                        Some(&job.seed_hidden),
                        job.start_pos,
                        &job.ring_table,
                        bs,
                        job.max_k,
                    )?;
                    res.push((job.req_id, drafts));
                }
                Ok(res)
            })?;
            for (req_id, drafts) in all_drafts {
                if !drafts.is_empty() {
                    draft_map.insert(req_id, drafts);
                }
            }
        }
        Ok((draft_map, meta_map))
    }

    /// Plan the step and hand the forward to the stream. Returns `None` when
    /// nothing is runnable (idle).
    pub fn submit_step(&mut self) -> Result<Option<StepTicket>> {
        let round_start = Instant::now();
        if self.spec_timing {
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
        if self.spec_timing {
            eprintln!(
                "[round] draft={:.2}ms",
                round_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut swa_restored: HashMap<u64, Option<usize>> = HashMap::new();
        let mut out = if self.has_swa_ring {
            let stream = self.stream.clone();
            let backend = Arc::clone(&self.backend);
            let bs = self.config.scheduler.block_size.max(1);
            let mut validator = |req_id: u64, prefix_tokens: &[u32]| -> Result<bool> {
                let want_len = prefix_tokens.len();
                if let Some(&cached_restored) = swa_restored.get(&req_id) {
                    match cached_restored {
                        Some(rlen) if rlen == want_len => return Ok(true),
                        Some(rlen) if want_len > rlen => return Ok(false),
                        None => return Ok(false),
                        Some(_) => {
                            // Scheduler skipped the larger restored landmark (e.g. KV watermark);
                            // restore this shorter landmark directly.
                            let key = prefix_hash_128(prefix_tokens);
                            let hit = match &stream {
                                Some(st) => st
                                    .run(move |be| {
                                        be.reset_recurrent_state(req_id);
                                        be.restore_swa_snapshot(req_id, key, want_len)
                                    })
                                    .wait()?,
                                None => {
                                    backend.reset_recurrent_state(req_id);
                                    backend.restore_swa_snapshot(req_id, key, want_len)?
                                }
                            };
                            if hit {
                                swa_restored.insert(req_id, Some(want_len));
                            }
                            return Ok(hit);
                        }
                    }
                }
                // First probe for `req_id`: hash `orig_len` + all smaller block-aligned
                // landmarks in one linear pass and probe/restore them in a single
                // ForwardStream round-trip (eliminating up to 31 sequential round-trips).
                let candidates = prefix_hashes_for_landmarks(prefix_tokens, bs);
                let restored = match &stream {
                    Some(st) => st
                        .run(move |be| {
                            be.reset_recurrent_state(req_id);
                            for (len, key) in candidates {
                                if be.restore_swa_snapshot(req_id, key, len)? {
                                    return Ok(Some(len));
                                }
                            }
                            Ok(None)
                        })
                        .wait()?,
                    None => {
                        backend.reset_recurrent_state(req_id);
                        let mut found = None;
                        for (len, key) in candidates {
                            if backend.restore_swa_snapshot(req_id, key, len)? {
                                found = Some(len);
                                break;
                            }
                        }
                        found
                    }
                };
                swa_restored.insert(req_id, restored);
                Ok(restored == Some(want_len))
            };
            self.scheduler
                .schedule_with_drafts_and_prefix_validator(&draft_map, Some(&mut validator))?
        } else {
            self.scheduler.schedule_with_drafts(&draft_map)?
        };
        // If a shorter landmark was restored speculatively during validation but the
        // scheduler ultimately fell back to `num_cached_tokens == 0`, reset its ring.
        if !swa_restored.is_empty() {
            let stale_ids: Vec<u64> = swa_restored
                .iter()
                .filter_map(|(&id, restored)| {
                    restored.is_some().then_some(id).filter(|&rid| {
                        out.scheduled.iter().any(|s| {
                            s.request_id == rid
                                && self
                                    .scheduler
                                    .running_entry(s.running_index)
                                    .is_some_and(|e| e.num_cached_tokens == 0)
                        })
                    })
                })
                .collect();
            if !stale_ids.is_empty() {
                self.run_on_backend(move |be| {
                    for id in stale_ids {
                        be.reset_recurrent_state(id);
                    }
                    Ok(())
                })?;
            }
        }
        for id in &out.preempted {
            self.cleanup_request_spec_state(*id);
        }
        if out.input_ids.is_empty() && out.failed.is_empty() {
            return Ok(None);
        }
        if out.input_ids.is_empty() {
            // Nothing to forward, but requests failed admission (e.g. KV pool
            // too small): surface them through collect_step so callers can end
            // the request instead of hanging.
            self.in_flight = true;
            return Ok(Some(StepTicket {
                out,
                params: Vec::new(),
                forward: None,
                lookahead: None,
            }));
        }
        let params: Vec<SamplingParams> = out
            .scheduled
            .iter()
            .filter_map(|s| self.scheduler.get(s.request_id))
            .map(|r| r.sampling.clone())
            .collect();
        self.pending_batch_tokens = out.num_tokens();
        // Row order of the logits covers only emitting sequences (empty on pure
        // intermediate prefill chunks so `!any_emit` skips `lm_head` + sampler).
        if self.retain_last_logits {
            self.last_logits_rows = out
                .scheduled
                .iter()
                .filter(|s| s.emits)
                .map(|s| s.request_id)
                .collect();
        } else {
            self.last_logits_rows.clear();
        }
        let (mut attn, any_mrope) = self.build_batch_attention_meta(&mut out);
        // A preempted sequence recomputes from position 0: always drop its
        // recurrent state UNLESS SWA ring KV is active AND the scheduler already
        // re-admitted it with a restored cached prefix (`num_cached_tokens > 0`,
        // in which case the validator above already reset & restored its SWA slot).
        if !out.preempted.is_empty() {
            let ids: Vec<u64> = out
                .preempted
                .iter()
                .copied()
                .filter(|id| {
                    if !self.has_swa_ring {
                        return true;
                    }
                    !out.scheduled.iter().any(|s| {
                        s.request_id == *id
                            && self
                                .scheduler
                                .running_entry(s.running_index)
                                .is_some_and(|e| e.num_cached_tokens > 0)
                    })
                })
                .collect();
            if !ids.is_empty() {
                self.run_on_backend(move |be| {
                    for id in ids {
                        be.reset_recurrent_state(id);
                    }
                    Ok(())
                })?;
            }
        }
        self.pending_batch_tokens = out.num_tokens();

        let (forward, lookahead) = if self.spec_active() {
            // Compute which flattened rows need logits + exported hidden/selections:
            // - speculative decode seqs need ALL `1 + k` verify rows
            // - normal emitting seqs (prefill end or non-spec decode) need only their last row
            // - non-emitting prefill chunks need 0 rows (skips final norm + lm_head + sampler)
            let mut logit_rows: Vec<u32> = Vec::new();
            let mut row_ranges: Vec<(usize, usize)> = Vec::with_capacity(out.scheduled.len());
            let mut spec_verify_ids: Vec<u64> = Vec::new();
            for s in &out.scheduled {
                if !s.emits {
                    row_ranges.push((0, 0));
                } else if s.is_decode && !s.spec_drafts.is_empty() {
                    let start = logit_rows.len();
                    for j in 0..s.num_new_tokens {
                        logit_rows.push((s.batch_offset + j) as u32);
                    }
                    row_ranges.push((start, s.num_new_tokens));
                    if self.scheduler.recurrent {
                        spec_verify_ids.push(s.request_id);
                    }
                } else {
                    let start = logit_rows.len();
                    logit_rows.push((s.batch_offset + s.num_new_tokens - 1) as u32);
                    row_ranges.push((start, 1));
                }
            }
            let single_decode = out.scheduled.len() == 1
                && out.scheduled[0].is_decode
                && (1..=8).contains(&out.input_ids.len());
            let any_emit = !logit_rows.is_empty();
            let all_greedy_emit = any_emit
                && out
                    .scheduled
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.emits)
                    .all(|(i, _)| params[i].is_greedy() || params[i].top_k == 1);
            let greedy_export = all_greedy_emit
                && (self.mtp_active() || self.dfly_active())
                && logit_rows.len() <= 32;
            let row_params: Vec<SamplingParams> = if any_emit && !all_greedy_emit {
                let n_rows = logit_rows.len();
                let mut rp_vec = vec![SamplingParams::default(); n_rows];
                for (seq_i, s) in out.scheduled.iter().enumerate() {
                    if !s.emits {
                        continue;
                    }
                    let (r0, rcnt) = row_ranges[seq_i];
                    let base_p = &params[seq_i];
                    let base_pos = out
                        .positions
                        .get(s.batch_offset + s.num_new_tokens - rcnt)
                        .copied()
                        .unwrap_or(0) as u64;
                    for j in 0..rcnt {
                        let mut rp = base_p.clone();
                        if !rp.is_greedy() && rp.top_k != 1 {
                            rp.seed = Some(match base_p.seed {
                                Some(seed) => mix_seed(seed, base_pos + j as u64),
                                None => self.next_u64(),
                            });
                        }
                        if r0 + j < n_rows {
                            rp_vec[r0 + j] = rp;
                        }
                    }
                }
                rp_vec
            } else {
                Vec::new()
            };
            let any_spec_drafts = out
                .scheduled
                .iter()
                .any(|s| s.emits && !s.spec_drafts.is_empty());
            let verify_specs: Option<Vec<SpecVerifyRowSpec>> =
                if any_emit && !all_greedy_emit && any_spec_drafts {
                    let n_rows = logit_rows.len();
                    let mut specs = Vec::with_capacity(n_rows);
                    for r in 0..n_rows {
                        specs.push(SpecVerifyRowSpec {
                            draft: None,
                            params: row_params.get(r).cloned().unwrap_or_default(),
                        });
                    }
                    for (seq_i, s) in out.scheduled.iter().enumerate() {
                        if !s.emits || s.spec_drafts.is_empty() {
                            continue;
                        }
                        let (r0, _) = row_ranges[seq_i];
                        let meta_dists = draft_meta.get(&s.request_id).map(|m| &m.draft_dists);
                        for (j, &dtok) in s.spec_drafts.iter().enumerate() {
                            let dist = meta_dists
                                .and_then(|v| v.get(j))
                                .cloned()
                                .unwrap_or_else(|| DraftSparseDist::deterministic(dtok));
                            if r0 + j < specs.len() {
                                specs[r0 + j].draft = Some((dtok, dist));
                            }
                        }
                    }
                    Some(specs)
                } else {
                    None
                };
            let graph_tag = if single_decode
                && (self.mtp_active()
                    || self.backend.can_capture_trunk_graph(out.input_ids.len(), 1))
            {
                let base = if greedy_export { 200u32 } else { 100u32 };
                Some((
                    out.scheduled[0].request_id,
                    base + out.input_ids.len() as u32,
                ))
            } else {
                None
            };
            let low_latency = single_decode;
            let ticket = match &self.stream {
                Some(stream) => stream.submit_forward_export_sampled(
                    Arc::clone(&self.model),
                    out.input_ids.clone(),
                    out.positions.clone(),
                    attn,
                    logit_rows,
                    low_latency,
                    greedy_export,
                    all_greedy_emit,
                    row_params,
                    verify_specs,
                    spec_verify_ids,
                    graph_tag,
                ),
                None => {
                    let mut res = Ok(());
                    for &id in &spec_verify_ids {
                        if let Err(e) = self.backend.begin_recurrent_spec_verify(id) {
                            res = Err(e);
                            break;
                        }
                    }
                    let result = match res {
                        Err(e) => Err(e),
                        Ok(()) => {
                            if let Some((rid, tag)) = graph_tag {
                                self.backend.begin_step_tagged(rid, tag, &out.input_ids);
                            }
                            let ctx = attn.context(self.backend.as_ref(), low_latency);
                            let r = if greedy_export {
                                self.model.forward_export_greedy(
                                    &out.input_ids,
                                    &out.positions,
                                    &ctx,
                                    &logit_rows,
                                )
                            } else {
                                self.model.forward_export(
                                    &out.input_ids,
                                    &out.positions,
                                    &ctx,
                                    &logit_rows,
                                )
                            };
                            let export_res = if graph_tag.is_some() {
                                match (r, self.backend.end_step()) {
                                    (Ok(v), Ok(())) => Ok(v),
                                    (Err(e), _) | (_, Err(e)) => Err(e),
                                }
                            } else {
                                r
                            };
                            export_res.and_then(|export| {
                                if let Some(specs) = verify_specs {
                                    let n_rows =
                                        export.logits.shape().first().copied().unwrap_or(0);
                                    let verified = if n_rows == 0 || specs.is_empty() {
                                        Vec::new()
                                    } else {
                                        self.backend
                                            .verify_speculative_tokens(&export.logits, &specs)?
                                    };
                                    return Ok((export, Vec::new(), Some(verified)));
                                }
                                let sampled = if logit_rows.is_empty() {
                                    Vec::new()
                                } else if let Some(ref keys) = export.greedy_argmax_keys {
                                    self.backend.read_argmax_keys(keys)?
                                } else if all_greedy_emit {
                                    self.backend.argmax(&export.logits)?
                                } else {
                                    let n_rows =
                                        export.logits.shape().first().copied().unwrap_or(0);
                                    if n_rows == 0 {
                                        Vec::new()
                                    } else {
                                        self.backend.sample_next_tokens(
                                            &export.logits,
                                            n_rows,
                                            &row_params,
                                        )?
                                    }
                                };
                                Ok((export, sampled, None))
                            })
                        }
                    };
                    StreamTicket::from_result(result)
                }
            };
            (
                ForwardResult::Export {
                    ticket,
                    row_ranges,
                    draft_meta,
                    round_start,
                    draft_batch_size,
                },
                None,
            )
        } else {
            let mut emit_rows = Vec::new();
            let mut emit_params = Vec::new();
            for (seq_i, s) in out.scheduled.iter().enumerate() {
                if !s.emits {
                    continue;
                }
                let row_idx = s.batch_offset + s.num_new_tokens - 1;
                emit_rows.push(row_idx as u32);
                let mut rp = params[seq_i].clone();
                if !rp.is_greedy() && rp.top_k != 1 {
                    let emit_pos = out.positions.get(row_idx).copied().unwrap_or(0) as u64;
                    rp.seed = Some(match rp.seed {
                        Some(seed) => mix_seed(seed, emit_pos),
                        None => self.next_u64(),
                    });
                }
                emit_params.push(rp);
            }
            attn.logit_rows = Some(emit_rows);
            let single_decode =
                out.scheduled.len() == 1 && out.scheduled[0].is_decode && out.input_ids.len() == 1;
            let can_lookahead_base = self.stream.is_some()
                && !self.no_async_overlap
                && !self.has_swa_ring
                && !self.scheduler.recurrent
                && !any_mrope
                && !out.scheduled.is_empty()
                && out.preempted.is_empty()
                && out.failed.is_empty()
                && out
                    .scheduled
                    .iter()
                    .all(|s| s.is_decode && s.num_new_tokens == 1 && s.emits)
                && params
                    .iter()
                    .all(|p| p.is_greedy() || p.top_k == 1 || p.seed.is_some());
            let (out_slot_opt, lookahead_base) = if can_lookahead_base {
                let slot: PendingSampleSlot = Arc::new(std::sync::Mutex::new(None));
                let base = LookaheadBase {
                    attn: attn.clone(),
                    positions: out.positions.clone(),
                    out_slot: Arc::clone(&slot),
                };
                (Some(slot), Some(base))
            } else {
                (None, None)
            };
            let ticket = match &self.stream {
                Some(stream) => stream.submit_forward_sampled_into(
                    Arc::clone(&self.model),
                    out.input_ids.clone(),
                    out.positions.clone(),
                    attn,
                    single_decode,
                    emit_params,
                    None,
                    out_slot_opt,
                ),
                None => {
                    // Run inline on the calling thread while preserving the consolidated ticket API.
                    let graph = attn.seq_ids.len() == 1 && out.input_ids.len() == 1;
                    if graph {
                        self.backend
                            .begin_step_tagged(attn.seq_ids[0], 1, &out.input_ids);
                    }
                    let fw = self.model.forward(
                        &out.input_ids,
                        &out.positions,
                        &attn.context(self.backend.as_ref(), single_decode),
                    );
                    let logits_res = if graph {
                        match (fw, self.backend.end_step()) {
                            (Ok(v), Ok(())) => Ok(v),
                            (Err(e), _) | (_, Err(e)) => Err(e),
                        }
                    } else {
                        fw
                    };
                    let result = logits_res.and_then(|logits| {
                        let sampled = if emit_params.is_empty()
                            || logits.shape().first().copied().unwrap_or(0) == 0
                        {
                            Vec::new()
                        } else if emit_params.iter().all(|p| p.is_greedy() || p.top_k == 1) {
                            self.backend.argmax(&logits)?
                        } else {
                            self.backend.sample_next_tokens(
                                &logits,
                                emit_params.len(),
                                &emit_params,
                            )?
                        };
                        Ok((logits, sampled))
                    });
                    StreamTicket::from_result(result)
                }
            };
            (ForwardResult::Standard(ticket), lookahead_base)
        };
        // Overlap SuffixDrafter prompt indexing with in-flight GPU prefill chunks
        // so decode step 0 never stalls hashing a 262K prompt synchronously.
        if self.suffix_draft_enabled && self.spec_active() {
            for s in &out.scheduled {
                if !s.is_decode {
                    if let Some(e) = self.scheduler.running_entry(s.running_index) {
                        let end = (e.seq.num_computed_tokens + s.num_new_tokens)
                            .min(e.seq.prompt_tokens.len());
                        let drafter =
                            self.suffix_drafters.entry(s.request_id).or_insert_with(|| {
                                SuffixDrafter::with_capacity(e.seq.prompt_tokens.len())
                            });
                        drafter.sync_tokens(&e.seq.prompt_tokens[..end], &[]);
                    }
                }
            }
        }
        self.in_flight = true;
        Ok(Some(StepTicket {
            out,
            params,
            forward: Some(forward),
            lookahead,
        }))
    }

    /// Build `OwnedAttentionMetadata` (KV tables, n-gram history window, vision
    /// slices, and 3D M-RoPE positions) shared by `submit_step` and fallback
    /// `submit_scheduled_standard`.
    fn build_batch_attention_meta(
        &self,
        out: &mut SchedulerOutput,
    ) -> (OwnedAttentionMetadata, bool) {
        const HISTORY_WINDOW: usize = 16;
        let mut seq_ids = Vec::with_capacity(out.scheduled.len());
        let mut history: Vec<Vec<u32>> = Vec::with_capacity(out.scheduled.len());
        let mut vision_embeds: Vec<BatchVisionSlice> = Vec::new();
        let mut any_mrope = false;
        for s in &out.scheduled {
            seq_ids.push(s.request_id);
            let hist = self
                .scheduler
                .running_entry(s.running_index)
                .map(|e| {
                    if e.seq.has_mrope() {
                        any_mrope = true;
                    }
                    if !s.is_decode && !e.seq.vision_embeds.is_empty() && s.num_new_tokens > 0 {
                        let c0 = out.positions[s.batch_offset] as usize;
                        let c1 = c0 + s.num_new_tokens;
                        for span in &e.seq.vision_embeds {
                            let lo = c0.max(span.start_token_idx);
                            let hi = c1.min(span.start_token_idx + span.num_rows);
                            if lo < hi {
                                vision_embeds.push(BatchVisionSlice {
                                    batch_row_offset: s.batch_offset + (lo - c0),
                                    data: Arc::clone(&span.data),
                                    span_row_offset: lo - span.start_token_idx,
                                    num_rows: hi - lo,
                                    hidden_size: span.hidden_size,
                                });
                            }
                        }
                    }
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
        let (mrope_positions, seq_mrope) = if any_mrope {
            let mut mp = Vec::with_capacity(out.input_ids.len());
            let mut sm = Vec::with_capacity(out.scheduled.len());
            for s in &out.scheduled {
                if let Some(e) = self.scheduler.running_entry(s.running_index) {
                    for j in 0..s.num_new_tokens {
                        let cell = out.positions[s.batch_offset + j] as usize;
                        mp.push(e.seq.mrope_at(cell));
                    }
                    sm.push((e.seq.prompt_mrope.clone(), e.seq.rope_delta));
                } else {
                    for j in 0..s.num_new_tokens {
                        let p = out.positions[s.batch_offset + j];
                        mp.push([p, p, p]);
                    }
                    sm.push((None, 0));
                }
            }
            (Some(mp), Some(sm))
        } else {
            (None, None)
        };
        let attn = OwnedAttentionMetadata {
            cu_seqlens_q: std::mem::take(&mut out.cu_seqlens_q),
            slot_mapping: std::mem::take(&mut out.slot_mapping),
            seq_lens: std::mem::take(&mut out.seq_lens),
            block_tables: std::mem::take(&mut out.block_tables),
            max_blocks_per_seq: out.max_blocks_per_seq,
            max_seq_len: out.max_seq_len,
            block_size: self.config.scheduler.block_size,
            seq_ids,
            history,
            logit_rows: None,
            vision_embeds,
            mrope_positions,
            seq_mrope,
        };
        (attn, any_mrope)
    }

    /// Queue step N+1 onto [`ForwardStream`] immediately after submitting step N
    /// (`S-1` placeholder-lookahead overlap), patching `input_ids` on the stream
    /// thread from step N's sampled tokens without mutating scheduler state early.
    pub fn try_submit_lookahead(&self, prev: &StepTicket) -> Result<Option<LookaheadTicket>> {
        let Some(stream) = &self.stream else {
            return Ok(None);
        };
        if self.no_async_overlap
            || self.spec_active()
            || self.has_swa_ring
            || self.scheduler.recurrent
            || self.scheduler.num_waiting() > 0
        {
            return Ok(None);
        }
        let Some(base) = &prev.lookahead else {
            return Ok(None);
        };
        let bs = self.config.scheduler.block_size.max(1);
        let ctx_len = self.config.scheduler.context_len;
        let pool_cap = self.scheduler.pool.num_blocks() * bs;
        let n = prev.out.scheduled.len();
        if n == 0
            || n != base.attn.seq_ids.len()
            || n != prev.params.len()
            || n != base.positions.len()
            || n != base.attn.slot_mapping.len()
            || n != base.attn.seq_lens.len()
        {
            return Ok(None);
        }
        let mut next_attn = base.attn.clone();
        let mut next_positions = Vec::with_capacity(n);
        let mut emit_params = Vec::with_capacity(n);
        const HISTORY_WINDOW: usize = 16;
        for (i, s) in prev.out.scheduled.iter().enumerate() {
            let Some(e) = self.scheduler.running_entry(s.running_index) else {
                return Ok(None);
            };
            if e.seq.request_id != s.request_id
                || !e.seq.is_decoding()
                || e.seq.is_finished()
                || e.seq.has_mrope()
            {
                return Ok(None);
            }
            let next_computed = e.seq.num_computed_tokens + 1;
            // Must stay inside the same already-allocated physical KV block so no
            // new block allocation can race or fail before `collect_step(N)`.
            if next_computed.is_multiple_of(bs) {
                return Ok(None);
            }
            let total_after_prev = e.seq.num_tokens() + 1;
            if total_after_prev >= ctx_len || (pool_cap > 0 && total_after_prev > pool_cap) {
                return Ok(None);
            }
            if e.seq.sampling.max_tokens > 0
                && e.seq.total_generated_tokens() + 1 >= e.seq.sampling.max_tokens
            {
                return Ok(None);
            }
            next_attn.slot_mapping[i] += 1;
            next_attn.seq_lens[i] += 1;
            let next_pos = base.positions[i] + 1;
            next_positions.push(next_pos);
            if let Some(hist) = next_attn.history.get_mut(i) {
                hist.push(prev.out.input_ids[i]);
                if hist.len() > HISTORY_WINDOW {
                    let drop_n = hist.len() - HISTORY_WINDOW;
                    hist.drain(0..drop_n);
                }
            }
            let mut rp = prev.params[i].clone();
            if !rp.is_greedy() && rp.top_k != 1 {
                let Some(seed) = rp.seed else {
                    return Ok(None);
                };
                rp.seed = Some(mix_seed(seed, next_pos as u64));
            }
            emit_params.push(rp);
        }
        next_attn.max_seq_len += 1;
        let next_slots = next_attn.slot_mapping.clone();
        let seq_ids = next_attn.seq_ids.clone();
        let next_attn_saved = next_attn.clone();
        let next_out_slot: PendingSampleSlot = Arc::new(std::sync::Mutex::new(None));
        let single_decode = n == 1;
        let ticket = stream.submit_forward_sampled_into(
            Arc::clone(&self.model),
            vec![0u32; n],
            next_positions.clone(),
            next_attn,
            single_decode,
            emit_params,
            Some(Arc::clone(&base.out_slot)),
            Some(Arc::clone(&next_out_slot)),
        );
        Ok(Some(LookaheadTicket {
            ticket,
            seq_ids,
            next_positions,
            next_slots,
            next_attn: next_attn_saved,
            out_slot: next_out_slot,
        }))
    }

    /// Adopt a previously queued [`LookaheadTicket`] after `collect_step(N)` has
    /// advanced the scheduler cleanly (zero aborts/admissions/EOS). Returns
    /// `Ok(None)` and drains the lookahead forward if scheduler metadata diverged.
    pub fn adopt_lookahead(&mut self, lookahead: LookaheadTicket) -> Result<Option<StepTicket>> {
        if self.spec_active()
            || self.has_swa_ring
            || self.scheduler.num_waiting() > 0
            || self.scheduler.running.len() != lookahead.seq_ids.len()
            || !self
                .scheduler
                .running
                .iter()
                .zip(lookahead.seq_ids.iter())
                .all(|(e, &id)| {
                    e.seq.request_id == id && e.seq.is_decoding() && !e.seq.is_finished()
                })
        {
            self.discard_lookahead(lookahead);
            return Ok(None);
        }
        let mut out = self.scheduler.schedule()?;
        let exact_match = out.preempted.is_empty()
            && out.failed.is_empty()
            && out.scheduled.len() == lookahead.seq_ids.len()
            && out
                .scheduled
                .iter()
                .zip(lookahead.seq_ids.iter())
                .all(|(s, &id)| {
                    s.request_id == id && s.is_decode && s.num_new_tokens == 1 && s.emits
                })
            && out.positions == lookahead.next_positions
            && out.slot_mapping == lookahead.next_slots;
        if !exact_match {
            // Scheduler unexpectedly diverged: wait for lookahead to finish on
            // `ForwardStream` and fall back to running `out` cleanly? Wait: we
            // already scheduled `out`, so wait out `lookahead` and execute `out`!
            let _ = lookahead.ticket.wait();
            return self.submit_scheduled_standard(out);
        }
        let params: Vec<SamplingParams> = out
            .scheduled
            .iter()
            .filter_map(|s| self.scheduler.get(s.request_id))
            .map(|r| r.sampling.clone())
            .collect();
        self.pending_batch_tokens = out.num_tokens();
        if self.retain_last_logits {
            self.last_logits_rows = out
                .scheduled
                .iter()
                .filter(|s| s.emits)
                .map(|s| s.request_id)
                .collect();
        } else {
            self.last_logits_rows.clear();
        }
        // Clear moved metadata fields matching `submit_step`'s state.
        let _ = std::mem::take(&mut out.cu_seqlens_q);
        let _ = std::mem::take(&mut out.slot_mapping);
        let _ = std::mem::take(&mut out.seq_lens);
        let _ = std::mem::take(&mut out.block_tables);
        let lookahead_base = Some(LookaheadBase {
            attn: lookahead.next_attn,
            positions: out.positions.clone(),
            out_slot: lookahead.out_slot,
        });
        self.in_flight = true;
        Ok(Some(StepTicket {
            out,
            params,
            forward: Some(ForwardResult::Standard(lookahead.ticket)),
            lookahead: lookahead_base,
        }))
    }

    /// Synchronously wait for a superseded lookahead forward on [`ForwardStream`]
    /// so no KV slot write can race subsequent block reuse.
    pub fn discard_lookahead(&self, lookahead: LookaheadTicket) {
        let _ = lookahead.ticket.wait();
    }

    /// Fallback submission helper when `adopt_lookahead` scheduled `out` but
    /// metadata did not match `lookahead` (rare edge case).
    fn submit_scheduled_standard(
        &mut self,
        mut out: SchedulerOutput,
    ) -> Result<Option<StepTicket>> {
        if out.input_ids.is_empty() && out.failed.is_empty() {
            return Ok(None);
        }
        if out.input_ids.is_empty() {
            self.in_flight = true;
            return Ok(Some(StepTicket {
                out,
                params: Vec::new(),
                forward: None,
                lookahead: None,
            }));
        }
        let params: Vec<SamplingParams> = out
            .scheduled
            .iter()
            .filter_map(|s| self.scheduler.get(s.request_id))
            .map(|r| r.sampling.clone())
            .collect();
        self.pending_batch_tokens = out.num_tokens();
        if self.retain_last_logits {
            self.last_logits_rows = out
                .scheduled
                .iter()
                .filter(|s| s.emits)
                .map(|s| s.request_id)
                .collect();
        } else {
            self.last_logits_rows.clear();
        }
        let (mut attn, _) = self.build_batch_attention_meta(&mut out);
        let mut emit_rows = Vec::new();
        let mut emit_params = Vec::new();
        for (seq_i, s) in out.scheduled.iter().enumerate() {
            if !s.emits {
                continue;
            }
            let row_idx = s.batch_offset + s.num_new_tokens - 1;
            emit_rows.push(row_idx as u32);
            let mut rp = params[seq_i].clone();
            if !rp.is_greedy() && rp.top_k != 1 {
                let emit_pos = out.positions.get(row_idx).copied().unwrap_or(0) as u64;
                rp.seed = Some(match rp.seed {
                    Some(seed) => mix_seed(seed, emit_pos),
                    None => self.next_u64(),
                });
            }
            emit_params.push(rp);
        }
        attn.logit_rows = Some(emit_rows);
        let single_decode =
            out.scheduled.len() == 1 && out.scheduled[0].is_decode && out.input_ids.len() == 1;
        let ticket = match &self.stream {
            Some(stream) => stream.submit_forward_sampled(
                Arc::clone(&self.model),
                out.input_ids.clone(),
                out.positions.clone(),
                attn,
                single_decode,
                emit_params,
            ),
            None => unreachable!("adopt_lookahead only used with stream"),
        };
        self.in_flight = true;
        Ok(Some(StepTicket {
            out,
            params,
            forward: Some(ForwardResult::Standard(ticket)),
            lookahead: None,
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

    /// Save compact SWA tail-window snapshots for sequences crossing landmarks,
    /// finishing prefill, or finishing generation while their ring slots are still live
    /// (batched into a single `ForwardStream` round-trip per step).
    fn save_swa_snapshots_before_update(
        &self,
        out: &SchedulerOutput,
        committed: &[Vec<u32>],
    ) -> Result<()> {
        let bs = self.config.scheduler.block_size.max(1);
        let context_len = self.config.scheduler.context_len;
        let pool_cap_tokens = self.scheduler.pool.num_blocks() * bs;
        let eos_id = self.scheduler.eos_token_id;
        let mut to_save: Vec<(u64, u128, usize)> = Vec::new();
        for (row, s) in out.scheduled.iter().enumerate() {
            let Some(e) = self.scheduler.running_entry(s.running_index) else {
                continue;
            };
            if e.seq.request_id != s.request_id {
                continue;
            }
            // 1. Save any crossed SWA prefix landmarks during prefill (both
            //    intermediate and final prefill chunks, since the ring retains
            //    `win + max_chunk` tokens!).
            if !s.is_decode {
                let old_computed = e.seq.num_computed_tokens;
                let new_computed = old_computed + s.num_new_tokens;
                for &lm in scheduler::SWA_SNAPSHOT_LANDMARKS {
                    if old_computed < lm
                        && lm <= new_computed
                        && lm < e.seq.prompt_tokens.len()
                        && lm.is_multiple_of(bs)
                        && ((self.config.model.deepseek41.is_none()
                            && self.config.model.hy4.is_none())
                            || lm + bs >= new_computed)
                    {
                        let key = prefix_hash_128(&e.seq.prompt_tokens[..lm]);
                        to_save.push((s.request_id, key, lm));
                    }
                }
            }
            if !s.emits {
                continue;
            }
            // 2. Prompt-prefix snapshot right after prefill completes (for identical prompt reuse).
            if !s.is_decode {
                let snap_len = (e.seq.prompt_tokens.len().saturating_sub(1) / bs) * bs;
                if snap_len > 0
                    && !to_save
                        .iter()
                        .any(|&(id, _, len)| id == s.request_id && len == snap_len)
                {
                    let key = prefix_hash_128(&e.seq.prompt_tokens[..snap_len]);
                    to_save.push((s.request_id, key, snap_len));
                }
            }
            // 3. Full-conversation snapshot when this step finishes the sequence (multi-turn reuse).
            let raw_toks = committed.get(row).map(|v| v.as_slice()).unwrap_or(&[]);
            let mut gen_len = e.seq.total_generated_tokens();
            let mut will_finish = false;
            let mut kept_toks = 0usize;
            for &token in raw_toks {
                kept_toks += 1;
                gen_len += 1;
                let hit_eos = eos_id == Some(token) && !e.seq.sampling.ignore_eos;
                let hit_max = e.seq.sampling.max_tokens > 0 && gen_len >= e.seq.sampling.max_tokens;
                let total_after = e.seq.num_tokens() + kept_toks;
                let hit_ctx = total_after >= context_len
                    || (pool_cap_tokens > 0 && total_after > pool_cap_tokens);
                if hit_eos || hit_max || hit_ctx {
                    will_finish = true;
                    break;
                }
            }
            let toks = &raw_toks[..kept_toks];
            let step_advance = if s.is_decode && !s.spec_drafts.is_empty() {
                kept_toks.clamp(1, s.num_new_tokens)
            } else {
                s.num_new_tokens
            };
            if will_finish {
                let new_computed = e.seq.num_computed_tokens + step_advance;
                let snap_len = (new_computed / bs) * bs;
                if snap_len > 0 {
                    if let Some(key) = prefix_hash_128_slices(
                        &[&e.seq.prompt_tokens, &e.seq.generated_tokens, toks],
                        snap_len,
                    ) {
                        to_save.push((s.request_id, key, snap_len));
                    }
                }
            }
        }
        if !to_save.is_empty() {
            self.run_on_backend(move |be| {
                for (req_id, key, snap_len) in to_save {
                    be.save_swa_snapshot(req_id, key, snap_len)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Wait for the forward, verify/sample and advance the scheduler.
    pub fn collect_step(&mut self, ticket: StepTicket) -> Result<Vec<StepOutput>> {
        let res = self.collect_step_inner(ticket);
        self.in_flight = false;
        self.drain_pending_aborts();
        res
    }

    fn collect_step_inner(&mut self, ticket: StepTicket) -> Result<Vec<StepOutput>> {
        let StepTicket {
            out,
            params,
            forward,
            lookahead: _,
        } = ticket;
        let mut results = match forward {
            Some(ForwardResult::Standard(f)) => {
                let (logits, sampled_emit) = f.wait()?;
                if self.retain_last_logits {
                    self.last_logits = Some(logits);
                    self.last_logits_rows = out
                        .scheduled
                        .iter()
                        .filter(|s| s.emits)
                        .map(|s| s.request_id)
                        .collect();
                } else {
                    drop(logits);
                    self.last_logits = None;
                    self.last_logits_rows.clear();
                }
                let mut sampled = vec![0u32; out.scheduled.len()];
                let mut ei = 0usize;
                for (i, s) in out.scheduled.iter().enumerate() {
                    if s.emits {
                        sampled[i] = sampled_emit.get(ei).copied().unwrap_or(0);
                        ei += 1;
                    }
                }
                if self.has_swa_ring {
                    let committed: Vec<Vec<u32>> = out
                        .scheduled
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            if s.emits {
                                vec![sampled[i]]
                            } else {
                                Vec::new()
                            }
                        })
                        .collect();
                    self.save_swa_snapshots_before_update(&out, &committed)?;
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
                let (export, sampled_ids, verify_out) = ticket.wait()?;
                let forward_ms = fw0.elapsed().as_secs_f64() * 1000.0;
                if self.spec_timing {
                    let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[round] forward_wait={forward_ms:.2}ms round_so_far={round_ms:.2}ms"
                    );
                }
                if !self.retain_last_logits || export.greedy_argmax_keys.is_some() {
                    self.last_logits = None;
                    self.last_logits_rows.clear();
                } else if export.logits.shape()[0] == 0 {
                    self.last_logits = Some(export.logits.clone());
                    self.last_logits_rows.clear();
                } else {
                    let mut rows_map = Vec::with_capacity(export.logits.shape()[0]);
                    for (idx, &(start, count)) in row_ranges.iter().enumerate() {
                        if count > 0 {
                            let req_id = out.scheduled[idx].request_id;
                            for _ in start..start + count {
                                rows_map.push(req_id);
                            }
                        }
                    }
                    if rows_map.len() == export.logits.shape()[0] {
                        self.last_logits = Some(export.logits.clone());
                        self.last_logits_rows = rows_map;
                    } else {
                        self.last_logits = None;
                        self.last_logits_rows.clear();
                    }
                }

                let total_rows = export.hidden.shape()[0];
                let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;

                let mut committed: Vec<Vec<u32>> = Vec::with_capacity(out.scheduled.len());
                let mut keep_rows: Vec<(u64, usize)> = Vec::new();
                let mut verify_commits: Vec<(u64, usize, usize)> = Vec::new();
                let mut seq_accepted: Vec<usize> = vec![0; out.scheduled.len()];
                let has_prefill = out.scheduled.iter().any(|s| !s.is_decode);
                for (seq_i, s) in out.scheduled.iter().enumerate() {
                    if !s.emits {
                        committed.push(Vec::new());
                        continue;
                    }
                    let (r0, rcnt) = row_ranges[seq_i];
                    if s.spec_drafts.is_empty() {
                        let tok = match &verify_out {
                            Some(ver) => ver[r0].token,
                            None => sampled_ids[r0],
                        };
                        committed.push(vec![tok]);
                        keep_rows.push((s.request_id, r0));
                        if s.is_decode
                            && !has_prefill
                            && draft_batch_size == 0
                            && out.scheduled.len() == 1
                        {
                            // Record baseline 1-token round cost for DraftPolicy.
                            if params[seq_i].temperature <= 0.0 {
                                self.draft_policy_greedy.observe(&[], 0, round_ms);
                            } else {
                                self.draft_policy_stochastic.observe(&[], 0, round_ms);
                            }
                        }
                    } else {
                        let k = s.spec_drafts.len();
                        debug_assert_eq!(rcnt, 1 + k);
                        // Exact lossless verification:
                        // - Stochastic: Leviathan-Chen rejection sampling (`ver[r0+a].accepted`,
                        //   emitting residual sample `ver[r0+a].token` on first rejection or bonus
                        //   sample `ver[r0+k].token` if all `k` drafts accepted).
                        // - Greedy: exact argmax match (`sampled_ids[r0+a] == spec_drafts[a]`).
                        let mut a = 0usize;
                        let mut toks = Vec::with_capacity(1 + k);
                        if let Some(ref ver) = verify_out {
                            while a < k && ver[r0 + a].accepted {
                                toks.push(s.spec_drafts[a]);
                                a += 1;
                            }
                            toks.push(ver[r0 + a].token);
                        } else {
                            while a < k && sampled_ids[r0 + a] == s.spec_drafts[a] {
                                toks.push(s.spec_drafts[a]);
                                a += 1;
                            }
                            toks.push(sampled_ids[r0 + a]);
                        }
                        let accepted = a;
                        self.spec_metrics.rounds += 1;
                        self.spec_metrics.drafted += k as u64;
                        self.spec_metrics.accepted += accepted as u64;
                        self.spec_metrics.committed += toks.len() as u64;
                        seq_accepted[seq_i] = accepted;
                        if k > 0 {
                            let rate = accepted as f32 / k as f32;
                            let entry = self.seq_draft_stats.entry(s.request_id).or_default();
                            entry.accept_ema = if entry.rounds == 0 {
                                rate
                            } else {
                                0.75 * entry.accept_ema + 0.25 * rate
                            };
                            entry.rounds = entry.rounds.saturating_add(1);
                        }
                        if self.scheduler.recurrent {
                            verify_commits.push((s.request_id, 1 + accepted, 1 + k));
                        }
                        if let Some(meta) = draft_meta.get(&s.request_id) {
                            let n_dfly = meta.dfly_confs.len();
                            let pol = if params[seq_i].temperature <= 0.0 {
                                &mut self.draft_policy_greedy
                            } else {
                                &mut self.draft_policy_stochastic
                            };
                            if meta.lookup_count > 0 {
                                self.spec_metrics.suffix_rounds += 1;
                                self.spec_metrics.suffix_drafted += meta.lookup_count as u64;
                                let suffix_acc = accepted.saturating_sub(n_dfly);
                                self.spec_metrics.suffix_accepted += suffix_acc as u64;
                                if draft_batch_size == 1 && accepted >= n_dfly {
                                    pol.observe_lookup(
                                        meta.lookup_match_len,
                                        meta.lookup_count,
                                        suffix_acc,
                                    );
                                }
                            }
                            if draft_batch_size == 1 && !meta.dfly_confs.is_empty() {
                                // On mixed decode+prefill steps pass 0.0 ms so confidence
                                // bins update without polluting decode-only latency costs.
                                let obs_ms = if has_prefill { 0.0 } else { round_ms };
                                pol.observe_with_window(
                                    &meta.dfly_confs,
                                    accepted.min(n_dfly),
                                    1 + n_dfly + meta.lookup_count,
                                    obs_ms,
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

                // Commit / rollback recurrent state (GDN + PLE conv) on partial rejection!
                if !verify_commits.is_empty() {
                    self.run_on_backend(move |be| {
                        for (id, n_keep, n_total) in verify_commits {
                            be.commit_recurrent_spec_verify(id, n_keep, n_total)?;
                        }
                        Ok(())
                    })?;
                }

                let results = self.scheduler.update_after_verify(&out, &committed);
                if self.spec_timing {
                    eprintln!(
                        "[round] FULL={:.2}ms (post-forward host={:.2}ms)",
                        round_start.elapsed().as_secs_f64() * 1000.0,
                        round_start.elapsed().as_secs_f64() * 1000.0 - forward_ms
                    );
                }

                let finished_ids: Vec<u64> = results
                    .iter()
                    .filter_map(|r| match r {
                        StepOutput::Finished { request_id, .. } => Some(*request_id),
                        _ => None,
                    })
                    .collect();
                for id in &finished_ids {
                    self.cleanup_request_spec_state(*id);
                }

                if self.mtp_active() {
                    let bs = self.config.scheduler.block_size;
                    let mtp_ring_window = (self.mtp_ring_blocks.saturating_sub(1) * bs).max(bs);
                    let all_h = export.mtp_all_hidden.as_ref().unwrap_or(&export.hidden);
                    enum MtpCollectOp {
                        Prefill {
                            req_id: u64,
                            ring_slot: usize,
                            ring_table: Vec<i32>,
                            off: usize,
                            n: usize,
                            start_pos: u32,
                            need_sync: bool,
                            chunk_tokens: Vec<u32>,
                            prev_h: Option<TensorHandle>,
                        },
                        Verify {
                            req_id: u64,
                            ring_slot: usize,
                            r0: usize,
                            a: usize,
                            verify_start_pos: u32,
                            sync_tokens: Vec<u32>,
                        },
                        DecodeAppend {
                            req_id: u64,
                            ring_slot: usize,
                            r0: usize,
                            prev_p: TensorHandle,
                            prev_sh: Option<TensorHandle>,
                            sync_tokens: Vec<u32>,
                            next_sync_pos: u32,
                        },
                        DecodeFresh {
                            req_id: u64,
                            ring_slot: usize,
                            r0: usize,
                            pos: u32,
                        },
                    }
                    let mut ops: Vec<MtpCollectOp> = Vec::with_capacity(out.scheduled.len());
                    for (seq_i, s) in out.scheduled.iter().enumerate() {
                        if finished_ids.contains(&s.request_id) {
                            continue;
                        }
                        let req_id = s.request_id;
                        let Some(ring_slot) = self.alloc_mtp_ring_slot(req_id) else {
                            continue;
                        };
                        if !s.is_decode {
                            let ring_table = self.mtp_ring_block_table(ring_slot);
                            let off = s.batch_offset;
                            let n = s.num_new_tokens;
                            let start_pos = out.positions[off];
                            let rem_prompt = self
                                .scheduler
                                .get(req_id)
                                .map(|r| {
                                    r.prompt_tokens.len().saturating_sub(start_pos as usize + n)
                                })
                                .unwrap_or(0);
                            let need_sync = rem_prompt < mtp_ring_window;
                            let chunk_tokens = out.input_ids[off..off + n].to_vec();
                            let prev_h =
                                self.mtp_states.get(&req_id).map(|st| st.pending_h.clone());
                            ops.push(MtpCollectOp::Prefill {
                                req_id,
                                ring_slot,
                                ring_table,
                                off,
                                n,
                                start_pos,
                                need_sync,
                                chunk_tokens,
                                prev_h,
                            });
                        } else if !s.spec_drafts.is_empty() {
                            let (r0, _) = row_ranges[seq_i];
                            let a = seq_accepted[seq_i];
                            let verify_start_pos = out.positions[s.batch_offset];
                            ops.push(MtpCollectOp::Verify {
                                req_id,
                                ring_slot,
                                r0,
                                a,
                                verify_start_pos,
                                sync_tokens: s.spec_drafts[..a].to_vec(),
                            });
                        } else {
                            let (r0, _) = row_ranges[seq_i];
                            let tok = out.input_ids[s.batch_offset];
                            let pos = out.positions[s.batch_offset];
                            if let Some(prev) = self.mtp_states.remove(&req_id) {
                                let mut sync_tokens = prev.sync_tokens;
                                let next_sync_pos = if sync_tokens.is_empty() {
                                    pos
                                } else {
                                    prev.next_sync_pos
                                };
                                sync_tokens.push(tok);
                                ops.push(MtpCollectOp::DecodeAppend {
                                    req_id,
                                    ring_slot: prev.ring_slot,
                                    r0,
                                    prev_p: prev.pending_h,
                                    prev_sh: prev.sync_hiddens,
                                    sync_tokens,
                                    next_sync_pos,
                                });
                            } else {
                                ops.push(MtpCollectOp::DecodeFresh {
                                    req_id,
                                    ring_slot,
                                    r0,
                                    pos,
                                });
                            }
                        }
                    }
                    if !ops.is_empty() {
                        let all_h_c = all_h.clone();
                        let hidden_c = export.hidden.clone();
                        let model = Arc::clone(&self.model);
                        let built = self.run_on_backend(move |be| {
                            let mut out_states: Vec<(u64, SeqMtpState)> =
                                Vec::with_capacity(ops.len());
                            for op in ops {
                                match op {
                                    MtpCollectOp::Prefill {
                                        req_id,
                                        ring_slot,
                                        ring_table,
                                        off,
                                        n,
                                        start_pos,
                                        need_sync,
                                        chunk_tokens,
                                        prev_h,
                                    } => {
                                        if need_sync {
                                            let first_row =
                                                be.gather_rows(&all_h_c, &[off as u32])?;
                                            let h_prev = match prev_h {
                                                Some(h) => h,
                                                None => be.scale(&first_row, 0.0)?,
                                            };
                                            let h_in = if n == 1 {
                                                h_prev
                                            } else {
                                                let idx: Vec<u32> =
                                                    (off..off + n - 1).map(|i| i as u32).collect();
                                                let tail = be.gather_rows(&all_h_c, &idx)?;
                                                be.stack_rows(&[&h_prev, &tail])?
                                            };
                                            model.mtp_sync_and_draft(
                                                be,
                                                req_id,
                                                &chunk_tokens,
                                                Some(&h_in),
                                                None,
                                                None,
                                                start_pos,
                                                &ring_table,
                                                bs,
                                                0,
                                            )?;
                                        }
                                        let pend =
                                            be.gather_rows(&all_h_c, &[(off + n - 1) as u32])?;
                                        out_states.push((
                                            req_id,
                                            SeqMtpState {
                                                pending_h: pend,
                                                sync_tokens: Vec::new(),
                                                sync_hiddens: None,
                                                next_sync_pos: start_pos + n as u32,
                                                ring_slot,
                                            },
                                        ));
                                    }
                                    MtpCollectOp::Verify {
                                        req_id,
                                        ring_slot,
                                        r0,
                                        a,
                                        verify_start_pos,
                                        sync_tokens,
                                    } => {
                                        let pend = be.gather_rows(&hidden_c, &[(r0 + a) as u32])?;
                                        let sh = if a > 0 {
                                            let rows: Vec<u32> =
                                                (r0..r0 + a).map(|i| i as u32).collect();
                                            Some(be.gather_rows(&hidden_c, &rows)?)
                                        } else {
                                            None
                                        };
                                        out_states.push((
                                            req_id,
                                            SeqMtpState {
                                                pending_h: pend,
                                                sync_tokens,
                                                sync_hiddens: sh,
                                                next_sync_pos: verify_start_pos + 1,
                                                ring_slot,
                                            },
                                        ));
                                    }
                                    MtpCollectOp::DecodeAppend {
                                        req_id,
                                        ring_slot,
                                        r0,
                                        prev_p,
                                        prev_sh,
                                        sync_tokens,
                                        next_sync_pos,
                                    } => {
                                        let pend = be.gather_rows(&hidden_c, &[r0 as u32])?;
                                        let merged = match prev_sh {
                                            Some(sh) => be.stack_rows(&[&sh, &prev_p])?,
                                            None => prev_p,
                                        };
                                        out_states.push((
                                            req_id,
                                            SeqMtpState {
                                                pending_h: pend,
                                                sync_tokens,
                                                sync_hiddens: Some(merged),
                                                next_sync_pos,
                                                ring_slot,
                                            },
                                        ));
                                    }
                                    MtpCollectOp::DecodeFresh {
                                        req_id,
                                        ring_slot,
                                        r0,
                                        pos,
                                    } => {
                                        let pend = be.gather_rows(&hidden_c, &[r0 as u32])?;
                                        out_states.push((
                                            req_id,
                                            SeqMtpState {
                                                pending_h: pend,
                                                sync_tokens: Vec::new(),
                                                sync_hiddens: None,
                                                next_sync_pos: pos + 1,
                                                ring_slot,
                                            },
                                        ));
                                    }
                                }
                            }
                            Ok(out_states)
                        })?;
                        for (req_id, st) in built {
                            self.mtp_states.insert(req_id, st);
                        }
                    }
                } else if self.dfly_active() {
                    // Carry per-request DFly2 hidden state and sparse selections for
                    // sequences still running after this step. For compact verify batches
                    // (`total_rows <= 32`), defer `slice_rows` into `draft_for_decode_step`'s
                    // `ForwardStream` closure to avoid a per-round stream round-trip!
                    let active_keep: Vec<(u64, usize)> = keep_rows
                        .into_iter()
                        .filter(|(req_id, _)| !finished_ids.contains(req_id))
                        .collect();
                    let hidden_rows: Vec<(TensorHandle, Option<usize>)> = if active_keep.is_empty()
                    {
                        let h = export.hidden;
                        self.run_on_backend(move |_be| {
                            drop(h);
                            Ok(())
                        })?;
                        Vec::new()
                    } else if total_rows <= 32 {
                        let h = export.hidden;
                        active_keep
                            .iter()
                            .map(|&(_, r)| {
                                let row_opt = if total_rows == 1 && r == 0 {
                                    None
                                } else {
                                    Some(r)
                                };
                                (h.clone(), row_opt)
                            })
                            .collect()
                    } else {
                        let h = export.hidden;
                        let row_ids: Vec<usize> = active_keep.iter().map(|&(_, r)| r).collect();
                        self.run_on_backend(move |be| {
                            let mut sliced = Vec::with_capacity(row_ids.len());
                            for r in row_ids {
                                sliced.push((be.slice_rows(&h, r, 1)?, None));
                            }
                            drop(h);
                            Ok(sliced)
                        })?
                    };
                    for ((req_id, row_idx), (hidden_row, hidden_row_opt)) in
                        active_keep.into_iter().zip(hidden_rows)
                    {
                        let sels: Vec<Vec<i32>> = export
                            .target_selections
                            .iter()
                            .map(|layer_sels| layer_sels.get(row_idx).cloned().unwrap_or_default())
                            .collect();
                        let sels_dev: Vec<Option<(SparseSelectionDevice, usize)>> = export
                            .target_selections_device
                            .iter()
                            .map(|layer_sels| layer_sels.get(row_idx).and_then(|v| v.clone()))
                            .collect();
                        self.dfly_states.insert(
                            req_id,
                            SeqDflyState {
                                last_hidden: hidden_row,
                                hidden_row: hidden_row_opt,
                                last_selections: sels,
                                last_selections_device: sels_dev,
                            },
                        );
                    }
                } else {
                    // Standalone SuffixDrafter mode does not carry per-sequence hidden states.
                    let h = export.hidden;
                    self.run_on_backend(move |_be| {
                        drop(h);
                        Ok(())
                    })?;
                }
                results
            }
            None => Vec::new(),
        };
        // Requests that failed admission (e.g. KV pool too small) must still
        // terminate so callers do not hang waiting for tokens.
        let mut reset_ids: Vec<u64> = Vec::new();
        for (id, _why) in &out.failed {
            reset_ids.push(*id);
            self.cleanup_request_spec_state(*id);
            results.push(StepOutput::Finished {
                request_id: *id,
                reason: engine_core::StopReason::Cancelled,
                token: None,
            });
        }
        // a finished request's recurrent state (DeltaNet state, conv history)
        // is dead weight; drop it on the forward stream so a reused request id
        // starts clean without racing in-flight GPU work or thread-local pools.
        for r in &results {
            if let StepOutput::Finished { request_id, .. } = r {
                if !reset_ids.contains(request_id) {
                    reset_ids.push(*request_id);
                }
                self.cleanup_request_spec_state(*request_id);
            }
        }
        if !reset_ids.is_empty() {
            self.run_on_backend(move |be| {
                for id in reset_ids {
                    be.reset_recurrent_state(id);
                }
                Ok(())
            })?;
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

/// Derive an independent, deterministic per-position RNG seed from `(base_seed, pos)`.
#[inline]
pub(crate) fn mix_seed(base: u64, pos: u64) -> u64 {
    let mut x = base ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockModel {
        cfg: engine_core::ModelConfig,
    }

    impl CausalLM for MockModel {
        fn architecture(&self) -> &str {
            "mock"
        }
        fn config(&self) -> &engine_core::ModelConfig {
            &self.cfg
        }
        fn num_layers(&self) -> usize {
            1
        }
        fn num_kv_heads(&self) -> usize {
            1
        }
        fn head_dim(&self) -> usize {
            4
        }
        fn get_input_embeddings(
            &self,
            input_ids: &[u32],
            backend: &dyn ComputeBackend,
        ) -> Result<TensorHandle> {
            backend.host_tensor(
                input_ids.len(),
                1,
                input_ids.iter().map(|&x| x as f32).collect(),
            )
        }
        fn kv_cache_layer_prefix(&self, layer: usize) -> String {
            format!("blk.{layer}")
        }
        fn forward(
            &self,
            input_ids: &[u32],
            positions: &[u32],
            ctx: &engine_core::ForwardContext,
        ) -> Result<TensorHandle> {
            let vocab = self.cfg.vocab_size;
            let rows: Vec<usize> = match ctx.logit_rows {
                Some(r) => r.iter().map(|&x| x as usize).collect(),
                None => (0..ctx.seq_ids.len())
                    .map(|s| ctx.cu_seqlens_q[s + 1] as usize - 1)
                    .collect(),
            };
            let mut logits = vec![0.0f32; rows.len() * vocab];
            for (out_r, &tok_r) in rows.iter().enumerate() {
                let seq_i = (0..ctx.seq_ids.len())
                    .find(|&s| {
                        tok_r >= ctx.cu_seqlens_q[s] as usize
                            && tok_r < ctx.cu_seqlens_q[s + 1] as usize
                    })
                    .unwrap_or(0);
                let hist_hash: u32 = ctx
                    .history
                    .get(seq_i)
                    .map(|h| {
                        h.iter()
                            .fold(0u32, |a, &x| a.wrapping_mul(31).wrapping_add(x + 1))
                    })
                    .unwrap_or(0);
                let next_tok = ((input_ids[tok_r]
                    .wrapping_mul(7)
                    .wrapping_add(positions[tok_r].wrapping_mul(3))
                    .wrapping_add(ctx.slot_mapping[tok_r] as u32)
                    .wrapping_add(ctx.seq_lens[seq_i] as u32)
                    .wrapping_add(hist_hash))
                    % vocab as u32) as usize;
                for v in 0..vocab {
                    logits[out_r * vocab + v] = if v == next_tok { 10.0 } else { 0.1 * v as f32 };
                }
            }
            ctx.backend.host_tensor(rows.len(), vocab, logits)
        }
    }

    #[test]
    fn lookahead_overlap_matches_sync_step_bit_identical() {
        let mcfg = engine_core::ModelConfig {
            architecture: "mock".into(),
            num_layers: 1,
            hidden_size: 4,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            intermediate_size: 8,
            vocab_size: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_type: engine_core::RopeType::Norm,
            rope_dimension_count: None,
            max_position_embeddings: 64,
            head_dim: 4,
            num_experts: 0,
            num_experts_per_tok: 0,
            shared_expert_intermediate_size: 0,
            normalize_expert_weights: false,
            tie_word_embeddings: false,
            qwen4: None,
            hy4: None,
            deepseek41: None,
        };
        let mut scfg = engine_core::SchedulerConfig::local_default(64);
        scfg.block_size = 4;
        scfg.num_kv_blocks = 32;
        scfg.max_num_seqs = 4;
        let cfg = EngineConfig::new(mcfg.clone(), scfg);

        let run_mode = |use_lookahead: bool| -> (HashMap<u64, Vec<u32>>, usize) {
            let backend: Arc<dyn ComputeBackend> =
                Arc::new(backend_cpu::CpuBackend::new(Default::default()));
            let model: Arc<dyn CausalLM> = Arc::new(MockModel { cfg: mcfg.clone() });
            let mut eng =
                HighThroughputEngine::new(cfg.clone(), model, Arc::clone(&backend)).unwrap();
            if use_lookahead {
                eng = eng.with_stream(Arc::new(ForwardStream::new(Arc::clone(&backend))));
            }
            eng.scheduler_mut().eos_token_id = Some(31);
            let p1 = SamplingParams {
                temperature: 0.0,
                max_tokens: 18,
                ..Default::default()
            };
            let p2 = SamplingParams {
                temperature: 0.0,
                max_tokens: 12,
                ..Default::default()
            };
            eng.enqueue(SequenceRequest::new(1, vec![1, 2, 3]).with_sampling(p1))
                .unwrap();
            eng.enqueue(SequenceRequest::new(2, vec![4, 5, 6]).with_sampling(p2))
                .unwrap();

            let mut out_tokens: HashMap<u64, Vec<u32>> = HashMap::new();
            let mut adopted_count = 0usize;
            let mut in_flight: Option<StepTicket> = None;
            let mut next_la: Option<LookaheadTicket> = None;
            loop {
                let mut any_fin = false;
                if let Some(t) = in_flight.take() {
                    let evs = eng.collect_step(t).unwrap();
                    for ev in evs {
                        match ev {
                            StepOutput::Token { request_id, token } => {
                                out_tokens.entry(request_id).or_default().push(token);
                            }
                            StepOutput::Finished {
                                request_id, token, ..
                            } => {
                                any_fin = true;
                                if let Some(tok) = token {
                                    out_tokens.entry(request_id).or_default().push(tok);
                                }
                            }
                        }
                    }
                }
                if !eng.has_work() {
                    if let Some(la) = next_la.take() {
                        eng.discard_lookahead(la);
                    }
                    break;
                }
                in_flight = if let Some(la) = next_la.take() {
                    if !any_fin {
                        if let Some(t) = eng.adopt_lookahead(la).unwrap() {
                            adopted_count += 1;
                            Some(t)
                        } else {
                            eng.submit_step().unwrap()
                        }
                    } else {
                        eng.discard_lookahead(la);
                        eng.submit_step().unwrap()
                    }
                } else {
                    eng.submit_step().unwrap()
                };
                if use_lookahead {
                    if let Some(ref t) = in_flight {
                        next_la = eng.try_submit_lookahead(t).unwrap();
                    }
                }
            }
            (out_tokens, adopted_count)
        };

        let (sync_toks, _) = run_mode(false);
        let (la_toks, adopted) = run_mode(true);
        assert!(adopted > 0, "expected lookahead adoptions, got {adopted}");
        assert_eq!(
            sync_toks, la_toks,
            "lookahead must be bit-identical to sync"
        );
    }
}
