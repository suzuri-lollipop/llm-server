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
    CausalLM, ComputeBackend, EngineConfig, Result, SamplingParams, SequenceRequest,
    SparseSelectionDevice, TensorHandle, VerifyForwardOutput,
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
    let pool_tokens = blocks * bs;
    let max_chunk = config
        .scheduler
        .per_request_chunk_cap
        .max(config.scheduler.max_prefill_tokens)
        .min(config.scheduler.context_len.max(1));
    for l in (0..model.num_layers()).filter(|&l| model.layer_needs_kv_cache(l)) {
        let win = model.layer_kv_window(l);
        if win > 0 && pool_tokens > win * 2 {
            let ring_cap = (win + max_chunk + 64).div_ceil(64) * 64;
            backend.allocate_kv_cache_window(
                &model.kv_cache_layer_prefix(l),
                blocks,
                bs,
                model.num_kv_heads(),
                model.head_dim(),
                win,
                ring_cap,
            )?;
        } else {
            backend.allocate_kv_cache(
                &model.kv_cache_layer_prefix(l),
                blocks,
                bs,
                model.num_kv_heads(),
                model.head_dim(),
            )?;
        }
    }
    model.allocate_aux_kv_caches(backend, blocks, bs)?;
    Ok(backend.has_swa_ring())
}

enum ForwardResult {
    Standard(StreamTicket<TensorHandle>),
    Export {
        ticket: StreamTicket<VerifyForwardOutput>,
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
}

impl HighThroughputEngine {
    /// Build the engine and allocate the paged KV cache on the backend.
    pub fn new(
        config: EngineConfig,
        model: Arc<dyn CausalLM>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        let kv_dtype = engine_core::KvDtype::parse(&config.kv_cache_dtype)?;
        backend.set_kv_cache_dtype(kv_dtype)?;
        let blocks = config.scheduler.num_kv_blocks;
        let has_swa_ring = allocate_model_kv_caches(&config, model.as_ref(), backend.as_ref())?;
        let mut scheduler = Scheduler::new(config.scheduler.clone());
        scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        // When SWA ring KV layers are active, keep prefix cache enabled and validate
        // hits fail-closed via `restore_swa_snapshot` in `submit_step`.
        scheduler.disable_prefix_cache = false;
        scheduler.set_num_blocks(blocks);
        let spec_max_batch = std::env::var("LK_SPEC_MAX_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8);
        let suffix_draft_enabled = std::env::var_os("LK_NO_SUFFIX_DRAFT").is_none();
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
            mtp_states: HashMap::new(),
            mtp_kv_allocated: false,
            draft_policy_greedy: DraftPolicy::new(),
            draft_policy_stochastic: DraftPolicy::new(),
            spec_metrics: SpecMetrics::default(),
            rng_state: seed,
            has_swa_ring,
            suffix_draft_enabled,
            suffix_drafters: HashMap::new(),
        })
    }

    pub fn has_swa_ring(&self) -> bool {
        self.has_swa_ring
    }

    /// Enable or disable n-gram SuffixDrafter lookup bypass / hybrid DFly2 extension.
    pub fn with_suffix_draft(mut self, enabled: bool) -> Self {
        self.suffix_draft_enabled = enabled;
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
        if spec_k == 0 {
            self.spec_k = 0;
            return self;
        }
        let dfly_cap = self.model.dfly2_max_draft_tokens();
        let mtp_cap = self.model.mtp_max_draft_tokens();
        if self.model.supports_dfly2(self.backend.as_ref()) && dfly_cap > 0 {
            self.spec_k = spec_k.min(dfly_cap);
        } else if self.model.supports_mtp(self.backend.as_ref()) && mtp_cap > 0 {
            let extra = self.model.extra_kv_cache_layers(self.backend.as_ref());
            let mut ok = true;
            if !self.mtp_kv_allocated && !extra.is_empty() {
                let (blocks, bs) = (
                    self.config.scheduler.num_kv_blocks,
                    self.config.scheduler.block_size,
                );
                // The in-file MTP drafter attends over a compact local ring
                // (up to 2,048 tokens = 2.1 MiB at int8 KV, matching QSA's
                // 2,048-token attention budget) while the trunk keeps the full
                // 262,144-token KV + QSA sparse index.
                let mtp_blocks = blocks.min(2048usize.div_ceil(bs));
                for prefix in &extra {
                    if let Err(e) = self.backend.allocate_kv_cache(
                        prefix,
                        mtp_blocks,
                        bs,
                        self.model.num_kv_heads(),
                        self.model.head_dim(),
                    ) {
                        eprintln!("MTP KV cache allocation failed ({e}); disabling MTP");
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.mtp_kv_allocated = true;
                }
            }
            self.spec_k = if ok { spec_k.min(mtp_cap) } else { 0 };
        } else {
            self.spec_k = 0;
        }
        self
    }

    pub fn spec_k(&self) -> usize {
        self.spec_k
    }

    /// Change the active speculative draft width (e.g. `0` to disable for reference runs).
    pub fn set_spec_k(&mut self, k: usize) {
        self.spec_k = k;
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
        self.spec_k > 0 && (self.dfly_active() || self.mtp_active())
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
        let had_dfly = self.dfly_states.remove(&request_id).is_some();
        let had_mtp = self.mtp_states.remove(&request_id).is_some();
        let had_sfx = self.suffix_drafters.remove(&request_id).is_some();
        let aborted = self.scheduler.abort(request_id);
        if aborted || had_dfly || had_mtp || had_sfx {
            let _ = self.run_on_backend(move |be| {
                be.reset_recurrent_state(request_id);
                Ok(())
            });
        }
        aborted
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
        self.scheduler.disable_prefix_cache = false;
        self.scheduler.recurrent = models::model_is_recurrent(model.as_ref());
        self.scheduler.clear_prefix_cache();
        self.dfly_states.clear();
        self.mtp_states.clear();
        self.suffix_drafters.clear();
        self.mtp_kv_allocated = false;
        self.model = model;
        if !self.model.supports_dfly2(self.backend.as_ref())
            && !self.model.supports_mtp(self.backend.as_ref())
        {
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
        if any_prefill && (!self.dfly_active() || std::env::var_os("LK_NO_MIXED_SPEC").is_some()) {
            return Ok((draft_map, meta_map));
        }
        if self.mtp_active() {
            return self.draft_mtp_for_decode_step();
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
        if total_bsz == 0 {
            return Ok((draft_map, meta_map));
        }
        let allow_dfly = total_bsz <= self.spec_max_batch;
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
        let suffix_max_cap = match total_bsz {
            1 => 7usize,
            2 => 5usize,
            3 | 4 => k_cap,
            _ => self.spec_k.min(3),
        };
        let fixed_k = std::env::var_os("LK_SPEC_FIXED_K").is_some();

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
                let min_lookup_drafts = if allow_dfly { 4 } else { 2 };
                if seq_suffix_cap >= min_lookup_drafts {
                    if let Some((mut l_toks, mlen)) = drafter.draft(&[], 5, seq_suffix_cap) {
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
            .map(|st| {
                st.last_selections
                    .len()
                    .max(st.last_selections_device.len())
            })
            .unwrap_or(0);
        let mut target_selections: Vec<Vec<Vec<i32>>> = vec![Vec::with_capacity(bsz); n_sel_layers];
        let mut target_selections_device: Vec<Vec<Option<(SparseSelectionDevice, usize)>>> =
            vec![Vec::with_capacity(bsz); n_sel_layers];
        let mut hiddens: Vec<TensorHandle> = Vec::with_capacity(bsz);
        for id in &req_ids {
            let st = &self.dfly_states[id];
            hiddens.push(st.last_hidden.clone());
            for l in 0..n_sel_layers {
                target_selections[l].push(st.last_selections.get(l).cloned().unwrap_or_default());
                target_selections_device[l]
                    .push(st.last_selections_device.get(l).and_then(|v| v.clone()));
            }
        }

        let base_conf_threshold = std::env::var("LK_SPEC_CONF_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.25);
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
            model.draft_dfly2_device(
                be,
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
                    .saturating_sub(e.seq.generated_tokens.len())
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
                        .saturating_sub(e.seq.generated_tokens.len() + 1)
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
            let block_table = self.scheduler.running[idx].blocks.blocks.clone();
            let (sync_tokens, sync_hiddens, seed_hidden, start_pos) = {
                let st = self.mtp_states.get_mut(&req_id).unwrap();
                let toks = std::mem::take(&mut st.sync_tokens);
                let hids = st.sync_hiddens.take();
                let sp = st.next_sync_pos;
                (toks, hids, st.pending_h.clone(), sp)
            };
            let model = Arc::clone(&self.model);
            let drafts = self.run_on_backend(move |be| {
                model.mtp_sync_and_draft(
                    be,
                    req_id,
                    &sync_tokens,
                    sync_hiddens.as_ref(),
                    Some(seed),
                    Some(&seed_hidden),
                    start_pos,
                    &block_table,
                    bs,
                    max_k,
                )
            })?;
            if !drafts.is_empty() {
                draft_map.insert(req_id, drafts);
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
            let stream = self.stream.clone();
            let backend = Arc::clone(&self.backend);
            let mut validator = move |req_id: u64, prefix_tokens: &[u32]| -> Result<bool> {
                let key = prefix_hash_128(prefix_tokens);
                let len = prefix_tokens.len();
                match &stream {
                    Some(st) => st
                        .run(move |be| be.restore_swa_snapshot(req_id, key, len))
                        .wait(),
                    None => backend.restore_swa_snapshot(req_id, key, len),
                }
            };
            self.scheduler
                .schedule_with_drafts_and_prefix_validator(&draft_map, Some(&mut validator))?
        } else {
            self.scheduler.schedule_with_drafts(&draft_map)?
        };
        for id in &out.preempted {
            self.dfly_states.remove(id);
            self.mtp_states.remove(id);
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
        // a preempted sequence recomputes from position 0: drop its recurrent state,
        // EXCEPT if the scheduler already re-admitted it into `out.scheduled` in this
        // same step (which already ran `restore_swa_snapshot` for its restored prefix!).
        if !out.preempted.is_empty() {
            let ids: Vec<u64> = out
                .preempted
                .iter()
                .copied()
                .filter(|id| !out.scheduled.iter().any(|s| s.request_id == *id))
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
        let mut attn = attn;
        attn.seq_ids = seq_ids;
        attn.history = history;

        let forward = if self.spec_active() {
            // Compute which flattened rows need logits + exported hidden/selections:
            // - speculative decode seqs need ALL `1 + k` verify rows
            // - normal emitting seqs (prefill end or non-spec decode) need only their last row
            // - non-emitting prefill chunks need 0 rows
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
                    spec_verify_ids.push(s.request_id);
                } else {
                    let start = logit_rows.len();
                    logit_rows.push((s.batch_offset + s.num_new_tokens - 1) as u32);
                    row_ranges.push((start, 1));
                }
            }
            if logit_rows.is_empty() {
                logit_rows.push((out.num_tokens() - 1) as u32);
            }
            let single_decode = out.scheduled.len() == 1
                && out.scheduled[0].is_decode
                && (1..=8).contains(&out.input_ids.len());
            let any_emit = out.scheduled.iter().any(|s| s.emits);
            let all_greedy_emit = any_emit
                && out
                    .scheduled
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.emits)
                    .all(|(i, _)| params[i].is_greedy());
            let greedy_export = all_greedy_emit
                && (self.mtp_active() || self.dfly_active())
                && logit_rows.len() <= 32;
            let graph_tag = if single_decode && self.mtp_active() {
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
                Some(stream) => stream.submit_forward_export(
                    Arc::clone(&self.model),
                    out.input_ids.clone(),
                    out.positions.clone(),
                    attn,
                    logit_rows,
                    low_latency,
                    greedy_export,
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
                            if graph_tag.is_some() {
                                match (r, self.backend.end_step()) {
                                    (Ok(v), Ok(())) => Ok(v),
                                    (Err(e), _) | (_, Err(e)) => Err(e),
                                }
                            } else {
                                r
                            }
                        }
                    };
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
            let single_decode =
                out.scheduled.len() == 1 && out.scheduled[0].is_decode && out.input_ids.len() == 1;
            let ticket = match &self.stream {
                Some(stream) => stream.submit_forward(
                    Arc::clone(&self.model),
                    out.input_ids.clone(),
                    out.positions.clone(),
                    attn,
                    single_decode,
                ),
                None => {
                    // Run inline on the calling thread but keep the ticket API.
                    let result = self.model.forward(
                        &out.input_ids,
                        &out.positions,
                        &attn.context(self.backend.as_ref(), single_decode),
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

    /// Save compact SWA tail-window snapshots for sequences finishing prefill or
    /// generation while their ring slots are still live (before `update_after_*`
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
            let Some(e) = self.scheduler.running_entry(s.running_index) else {
                continue;
            };
            if !s.emits {
                // Save intermediate chunk-boundary SWA snapshots at common prefix
                // landmarks so shared-prefix requests hit the snapshot cache.
                if !s.is_decode {
                    let new_computed = e.seq.num_computed_tokens + s.num_new_tokens;
                    if matches!(new_computed, 512 | 1024 | 2048 | 4096)
                        && new_computed.is_multiple_of(bs)
                        && e.seq.prompt_tokens.len() >= new_computed
                    {
                        let key = prefix_hash_128(&e.seq.prompt_tokens[..new_computed]);
                        let req_id = s.request_id;
                        self.run_on_backend(move |be| {
                            be.save_swa_snapshot(req_id, key, new_computed)
                        })?;
                    }
                }
                continue;
            }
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
            let raw_toks = committed.get(row).map(|v| v.as_slice()).unwrap_or(&[]);
            let mut gen_len = e.seq.generated_tokens.len();
            let mut will_finish = false;
            let mut kept_toks = 0usize;
            for &token in raw_toks {
                kept_toks += 1;
                gen_len += 1;
                let hit_eos = eos_id == Some(token) && !e.seq.sampling.ignore_eos;
                let hit_max = e.seq.sampling.max_tokens > 0 && gen_len >= e.seq.sampling.max_tokens;
                let hit_ctx = e.seq.prompt_tokens.len() + gen_len >= context_len;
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
                let n_seqs = out.scheduled.len();
                let logits_t = logits.clone();
                let row_params = params.clone();
                let sampled = self.run_on_backend(move |be| {
                    be.sample_next_tokens(&logits_t, n_seqs, &row_params)
                })?;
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
                let export = ticket.wait()?;
                let forward_ms = fw0.elapsed().as_secs_f64() * 1000.0;
                if std::env::var_os("LK_SPEC_TIMING").is_some() {
                    let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[round] forward_wait={forward_ms:.2}ms round_so_far={round_ms:.2}ms"
                    );
                }
                if export.greedy_argmax_keys.is_some() || export.logits.shape()[0] == 0 {
                    self.last_logits = None;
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
                let all_greedy = out
                    .scheduled
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.emits)
                    .all(|(i, _)| params[i].is_greedy());

                // Device-side sampling for ALL rows (greedy 2-bit screened head,
                // GPU argmax, or exact GPU batch top-k/top-p/temperature sampler).
                // Zero multi-MB logit D2H and zero CPU O(V log V) sorting!
                let sampled_ids: Vec<u32> = if let Some(ref keys) = export.greedy_argmax_keys {
                    let keys_t = keys.clone();
                    self.run_on_backend(move |be| be.read_argmax_keys(&keys_t))?
                } else if all_greedy {
                    let logits_t = export.logits.clone();
                    self.run_on_backend(move |be| be.argmax(&logits_t))?
                } else {
                    let n_rows = export.logits.shape()[0];
                    let mut row_params = vec![SamplingParams::default(); n_rows];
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
                            if !rp.is_greedy() {
                                rp.seed = Some(match base_p.seed {
                                    Some(seed) => mix_seed(seed, base_pos + j as u64),
                                    None => self.next_u64(),
                                });
                            }
                            if r0 + j < n_rows {
                                row_params[r0 + j] = rp;
                            }
                        }
                    }
                    let logits_t = export.logits.clone();
                    self.run_on_backend(move |be| {
                        be.sample_next_tokens(&logits_t, n_rows, &row_params)
                    })?
                };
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
                        committed.push(vec![sampled_ids[r0]]);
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
                        // Exact lossless verification for both greedy and stochastic
                        // draws: each row `r0 + j` is an independent sample `y_j ~ p_j`
                        // from the target distribution conditioned on `d_0..d_{j-1}`.
                        // Accepting iff `y_j == d_j` and emitting `y_j` in both cases
                        // matches the exact autoregressive target distribution!
                        let mut a = 0usize;
                        let mut toks = Vec::with_capacity(1 + k);
                        while a < k && sampled_ids[r0 + a] == s.spec_drafts[a] {
                            toks.push(s.spec_drafts[a]);
                            a += 1;
                        }
                        toks.push(sampled_ids[r0 + a]);
                        let accepted = a;
                        self.spec_metrics.rounds += 1;
                        self.spec_metrics.drafted += k as u64;
                        self.spec_metrics.accepted += accepted as u64;
                        self.spec_metrics.committed += toks.len() as u64;
                        seq_accepted[seq_i] = accepted;
                        verify_commits.push((s.request_id, 1 + accepted, 1 + k));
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
                                pol.observe(&meta.dfly_confs, accepted.min(n_dfly), obs_ms);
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
                if std::env::var_os("LK_SPEC_TIMING").is_some() {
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
                    self.dfly_states.remove(id);
                    self.mtp_states.remove(id);
                    self.suffix_drafters.remove(id);
                }

                if self.mtp_active() {
                    let bs = self.config.scheduler.block_size;
                    let all_h = export.mtp_all_hidden.as_ref().unwrap_or(&export.hidden);
                    for (seq_i, s) in out.scheduled.iter().enumerate() {
                        if finished_ids.contains(&s.request_id) {
                            continue;
                        }
                        let req_id = s.request_id;
                        if !s.is_decode {
                            // Prefill chunk [off .. off + n]: sync blk.40's compact
                            // 2,048-token local ring only for chunks within the final
                            // 2,048 prompt tokens (earlier chunks would be overwritten
                            // before decoding starts).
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
                            let need_sync = rem_prompt < 2048;
                            let chunk_tokens = out.input_ids[off..off + n].to_vec();
                            let bt_start = seq_i * out.max_blocks_per_seq;
                            let bt_end = bt_start + out.max_blocks_per_seq;
                            let block_table = out.block_tables[bt_start..bt_end].to_vec();
                            let prev_h =
                                self.mtp_states.get(&req_id).map(|st| st.pending_h.clone());
                            let h_src = all_h.clone();
                            let model = Arc::clone(&self.model);
                            let new_pending = self.run_on_backend(move |be| {
                                if need_sync {
                                    let first_row = be.gather_rows(&h_src, &[off as u32])?;
                                    let h_prev = match prev_h {
                                        Some(h) => h,
                                        None => be.scale(&first_row, 0.0)?,
                                    };
                                    let h_in = if n == 1 {
                                        h_prev
                                    } else {
                                        let idx: Vec<u32> =
                                            (off..off + n - 1).map(|i| i as u32).collect();
                                        let tail = be.gather_rows(&h_src, &idx)?;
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
                                        &block_table,
                                        bs,
                                        0,
                                    )?;
                                }
                                be.gather_rows(&h_src, &[(off + n - 1) as u32])
                            })?;
                            self.mtp_states.insert(
                                req_id,
                                SeqMtpState {
                                    pending_h: new_pending,
                                    sync_tokens: Vec::new(),
                                    sync_hiddens: None,
                                    next_sync_pos: start_pos + n as u32,
                                },
                            );
                        } else if !s.spec_drafts.is_empty() {
                            // Verify step of `1 + k` tokens at `verify_start_pos`:
                            // pos `verify_start_pos` already has exact KV in blk.40;
                            // accepted drafts `0..a` need exact target hiddens `r0..r0+a`,
                            // and `pending_h` becomes row `r0 + a`.
                            let (r0, _) = row_ranges[seq_i];
                            let a = seq_accepted[seq_i];
                            let verify_start_pos = out.positions[s.batch_offset];
                            let h_src = export.hidden.clone();
                            let (sync_hiddens, new_pending) = self.run_on_backend(move |be| {
                                let pend = be.gather_rows(&h_src, &[(r0 + a) as u32])?;
                                let sh = if a > 0 {
                                    let rows: Vec<u32> = (r0..r0 + a).map(|i| i as u32).collect();
                                    Some(be.gather_rows(&h_src, &rows)?)
                                } else {
                                    None
                                };
                                Ok((sh, pend))
                            })?;
                            self.mtp_states.insert(
                                req_id,
                                SeqMtpState {
                                    pending_h: new_pending,
                                    sync_tokens: s.spec_drafts[..a].to_vec(),
                                    sync_hiddens,
                                    next_sync_pos: verify_start_pos + 1,
                                },
                            );
                        } else {
                            // Non-spec single-token decode: queue `(tok, prev_pending_h)` for
                            // next MTP sync and advance `pending_h` to this token's residual.
                            let (r0, _) = row_ranges[seq_i];
                            let tok = out.input_ids[s.batch_offset];
                            let pos = out.positions[s.batch_offset];
                            let h_src = export.hidden.clone();
                            let new_pending = self
                                .run_on_backend(move |be| be.gather_rows(&h_src, &[r0 as u32]))?;
                            if let Some(prev) = self.mtp_states.remove(&req_id) {
                                let prev_p = prev.pending_h;
                                let prev_sh = prev.sync_hiddens;
                                let merged = self.run_on_backend(move |be| match prev_sh {
                                    Some(sh) => be.stack_rows(&[&sh, &prev_p]),
                                    None => Ok(prev_p),
                                })?;
                                let mut sync_tokens = prev.sync_tokens;
                                let next_sync_pos = if sync_tokens.is_empty() {
                                    pos
                                } else {
                                    prev.next_sync_pos
                                };
                                sync_tokens.push(tok);
                                self.mtp_states.insert(
                                    req_id,
                                    SeqMtpState {
                                        pending_h: new_pending,
                                        sync_tokens,
                                        sync_hiddens: Some(merged),
                                        next_sync_pos,
                                    },
                                );
                            } else {
                                self.mtp_states.insert(
                                    req_id,
                                    SeqMtpState {
                                        pending_h: new_pending,
                                        sync_tokens: Vec::new(),
                                        sync_hiddens: None,
                                        next_sync_pos: pos + 1,
                                    },
                                );
                            }
                        }
                    }
                } else {
                    // Extract per-request carried DFly2 hidden state and sparse selections
                    // for sequences that are still running after this step (single batched
                    // ForwardStream call instead of B separate round-trips).
                    let active_keep: Vec<(u64, usize)> = keep_rows
                        .into_iter()
                        .filter(|(req_id, _)| !finished_ids.contains(req_id))
                        .collect();
                    let hidden_rows: Vec<TensorHandle> = if active_keep.is_empty() {
                        let h = export.hidden;
                        self.run_on_backend(move |_be| {
                            drop(h);
                            Ok(())
                        })?;
                        Vec::new()
                    } else if active_keep.len() == 1 && total_rows == 1 && active_keep[0].1 == 0 {
                        vec![export.hidden]
                    } else {
                        let h = export.hidden;
                        let row_ids: Vec<usize> = active_keep.iter().map(|&(_, r)| r).collect();
                        self.run_on_backend(move |be| {
                            let mut sliced = Vec::with_capacity(row_ids.len());
                            for r in row_ids {
                                sliced.push(be.slice_rows(&h, r, 1)?);
                            }
                            drop(h);
                            Ok(sliced)
                        })?
                    };
                    for ((req_id, row_idx), hidden_row) in active_keep.into_iter().zip(hidden_rows)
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
                                last_selections: sels,
                                last_selections_device: sels_dev,
                            },
                        );
                    }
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
            self.dfly_states.remove(id);
            self.mtp_states.remove(id);
            self.suffix_drafters.remove(id);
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
                self.dfly_states.remove(request_id);
                self.mtp_states.remove(request_id);
                self.suffix_drafters.remove(request_id);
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
fn mix_seed(base: u64, pos: u64) -> u64 {
    let mut x = base ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)).max(1)
}
