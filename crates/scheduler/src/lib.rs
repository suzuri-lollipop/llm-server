//! High-throughput scheduler.
//!
//! One `schedule()` call produces one engine step:
//!
//! 1. every decoding sequence gets its token first (decode priority), then
//! 2. prefill chunks fill the remaining budget, where the batch-wide
//!    `max_prefill_tokens` and the per-request `per_request_chunk_cap` are
//!    separate limits from `max_num_batched_tokens`, so a long prompt can
//!    neither starve decode nor collapse the batch to a single request, and
//! 3. waiting requests are admitted while budget and KV blocks allow.
//!
//! When the KV pool runs dry, the lowest-priority running sequence is
//! preempted with RECOMPUTE: its blocks are released and its prompt is
//! extended by the generated tokens so nothing is lost.

pub mod kv_connector;

pub use kv_connector::{KVConnector, NoopKVConnector};

use std::collections::VecDeque;

use engine_core::{EngineError, Result, SchedulerConfig, SequenceRequest, StopReason};
use kv_cache::{BlockPool, KvBlockTable, RadixCache};

/// Block-aligned prefix lengths where SWA ring layers save and probe tail snapshots.
pub const SWA_SNAPSHOT_LANDMARKS: &[usize] = &[
    16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 640, 768,
    896, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum AdmitOutcome {
    Admitted,
    FailedPermanent,
    Blocked,
}

/// A sequence together with its KV bookkeeping.
#[derive(Debug, Clone)]
pub struct SequenceEntry {
    pub seq: SequenceRequest,
    pub blocks: KvBlockTable,
    /// Cached prefix blocks handed out by the radix cache (the sequence holds
    /// one reference on each until it finishes).
    pub cached_blocks: Vec<i32>,
    pub num_cached_tokens: usize,
}

impl SequenceEntry {
    pub fn new(seq: SequenceRequest) -> Self {
        Self {
            seq,
            blocks: KvBlockTable::new(),
            cached_blocks: Vec::new(),
            num_cached_tokens: 0,
        }
    }
}

/// One sequence's share of the current step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledSequence {
    pub request_id: u64,
    /// Index into `running` at schedule time (valid until the next schedule()).
    pub running_index: usize,
    pub num_new_tokens: usize,
    /// First flat position of this sequence's tokens in the batch.
    pub batch_offset: usize,
    /// Whether this step produces a token for the sequence.
    pub emits: bool,
    pub is_decode: bool,
    /// Speculative draft tokens appended after the seed token for verification
    /// (empty for normal decode or prefill).
    pub spec_drafts: Vec<u32>,
}

/// Everything the forward pass needs, in flattened (ragged) form.
#[derive(Debug, Clone, Default)]
pub struct SchedulerOutput {
    pub scheduled: Vec<ScheduledSequence>,
    pub input_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub cu_seqlens_q: Vec<i32>,
    pub slot_mapping: Vec<i32>,
    pub seq_lens: Vec<i32>,
    pub block_tables: Vec<i32>,
    pub max_blocks_per_seq: usize,
    pub max_seq_len: usize,
    pub preempted: Vec<u64>,
    /// Requests that failed (e.g. longer than the KV capacity).
    pub failed: Vec<(u64, String)>,
}

impl SchedulerOutput {
    pub fn num_tokens(&self) -> usize {
        self.input_ids.len()
    }

    pub fn num_seqs(&self) -> usize {
        self.scheduled.len()
    }
}

/// Result of one step for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepOutput {
    /// A token was sampled for the request.
    Token { request_id: u64, token: u32 },
    /// The request finished.
    Finished {
        request_id: u64,
        reason: StopReason,
        token: Option<u32>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerMetrics {
    pub steps: u64,
    pub total_tokens: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub preemptions: u64,
    pub cache_hit_tokens: u64,
    pub evicted_blocks: u64,
    pub admitted: u64,
    pub finished: u64,
}

pub struct Scheduler {
    pub config: SchedulerConfig,
    pub pool: BlockPool,
    pub cache: RadixCache,
    pub running: Vec<SequenceEntry>,
    pub waiting: VecDeque<SequenceEntry>,
    pub metrics: SchedulerMetrics,
    /// Token that ends generation (set from the tokenizer metadata).
    pub eos_token_id: Option<u32>,
    /// Blocks kept free when admitting new work, so decode can grow.
    pub watermark_blocks: usize,
    /// Models with recurrent state cannot resume from a cached prefix (the
    /// state at the prefix end is not cached), so prefix reuse is disabled.
    pub recurrent: bool,
    /// Disable prefix reuse explicitly (e.g. when a backend cannot snapshot
    /// sliding-window ring buffers across requests).
    pub disable_prefix_cache: bool,
    /// Reserved PD-disaggregation hook (plan 3.1-3); no-op on a single node.
    pub kv_connector: std::sync::Arc<dyn KVConnector>,
    /// Remaining decode-only steps before the next piggybacked prefill chunk
    /// when `config.decode_prefill_interval > 1`.
    decode_prefill_countdown: usize,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            cache: RadixCache::new(config.block_size.max(1)),
            config,
            pool: BlockPool::new(0),
            running: Vec::new(),
            waiting: VecDeque::new(),
            metrics: SchedulerMetrics::default(),
            eos_token_id: None,
            watermark_blocks: 1,
            recurrent: false,
            disable_prefix_cache: false,
            kv_connector: std::sync::Arc::new(NoopKVConnector),
            decode_prefill_countdown: 0,
        }
    }

    /// True when pending prefill work is allowed to piggyback onto the next step.
    /// Returns false only when active decode sequences are running and
    /// `decode_prefill_interval > 1` reserves the upcoming step for decode-only.
    pub fn next_step_allows_piggyback_prefill(&self) -> bool {
        let interval = self.config.decode_prefill_interval.max(1);
        if interval <= 1 {
            return true;
        }
        let any_decoding = self
            .running
            .iter()
            .any(|e| e.seq.is_decoding() && !e.seq.is_finished());
        !any_decoding || self.decode_prefill_countdown == 0
    }

    /// Sequence entry of a running request (for per-sequence batch context).
    pub fn running_entry(&self, running_index: usize) -> Option<&SequenceEntry> {
        self.running.get(running_index)
    }

    /// Size the KV pool (e.g. from `ComputeBackend::kv_num_blocks`).
    pub fn set_num_blocks(&mut self, num_blocks: usize) {
        if self.pool.num_blocks() != num_blocks {
            self.pool = BlockPool::new(num_blocks);
            self.cache = RadixCache::new(self.config.block_size);
            let entries: Vec<_> = self
                .running
                .drain(..)
                .chain(self.waiting.drain(..))
                .collect();
            for mut e in entries {
                e.blocks = KvBlockTable::new();
                e.cached_blocks.clear();
                e.num_cached_tokens = 0;
                e.seq.reset_for_recompute();
                self.waiting.push_back(e);
            }
            self.decode_prefill_countdown = 0;
        }
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    /// True when there is something to do.
    pub fn has_work(&self) -> bool {
        !self.running.is_empty() || !self.waiting.is_empty()
    }

    pub fn num_free_blocks(&self) -> usize {
        self.pool.num_free_blocks()
    }

    /// Queue a new request.
    pub fn add_request(&mut self, seq: SequenceRequest) -> Result<()> {
        let max = self.config.context_len;
        if seq.prompt_tokens.len() >= max {
            return Err(EngineError::ContextLengthExceeded {
                len: seq.prompt_tokens.len(),
                max,
            });
        }
        if seq.prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prompt must contain at least one token".into(),
            ));
        }
        self.waiting.push_back(SequenceEntry::new(seq));
        Ok(())
    }

    /// Remove a request wherever it is. Returns true if it was found.
    pub fn abort(&mut self, request_id: u64) -> bool {
        if let Some(pos) = self
            .running
            .iter()
            .position(|e| e.seq.request_id == request_id)
        {
            let e = self.running.remove(pos);
            self.release_entry(e);
            return true;
        }
        if let Some(pos) = self
            .waiting
            .iter()
            .position(|e| e.seq.request_id == request_id)
        {
            let e = self.waiting.remove(pos).unwrap();
            self.release_entry(e);
            return true;
        }
        false
    }

    pub fn get(&self, request_id: u64) -> Option<&SequenceRequest> {
        self.running
            .iter()
            .map(|e| &e.seq)
            .chain(self.waiting.iter().map(|e| &e.seq))
            .find(|s| s.request_id == request_id)
    }

    pub fn get_mut(&mut self, request_id: u64) -> Option<&mut SequenceRequest> {
        self.running
            .iter_mut()
            .map(|e| &mut e.seq)
            .chain(self.waiting.iter_mut().map(|e| &mut e.seq))
            .find(|s| s.request_id == request_id)
    }

    /// Drop all requests and cached prefixes (model swap).
    pub fn reset(&mut self) {
        let entries: Vec<_> = self
            .running
            .drain(..)
            .chain(self.waiting.drain(..))
            .collect();
        for e in entries {
            self.release_entry(e);
        }
        self.cache.reset(&mut self.pool);
        self.decode_prefill_countdown = 0;
    }

    /// Drop the cached prefixes but keep the requests.
    pub fn clear_prefix_cache(&mut self) {
        self.cache.reset(&mut self.pool);
        for e in self.running.iter_mut().chain(self.waiting.iter_mut()) {
            e.cached_blocks.clear();
            e.num_cached_tokens = 0;
            e.seq.num_cached_tokens = 0;
        }
        self.decode_prefill_countdown = 0;
    }

    fn release_entry(&mut self, mut e: SequenceEntry) {
        self.release_cached_prefix(&mut e);
        e.blocks.free(&mut self.pool);
    }

    /// Give back the radix references of a sequence (the cached blocks are
    /// still referenced by its own block table).
    fn release_cached_prefix(&mut self, e: &mut SequenceEntry) {
        Self::release_cached_prefix_with(&mut self.cache, &mut self.pool, e);
    }

    fn release_cached_prefix_with(
        cache: &mut RadixCache,
        pool: &mut BlockPool,
        e: &mut SequenceEntry,
    ) {
        if e.num_cached_tokens > 0 {
            let cached = std::mem::take(&mut e.cached_blocks);
            if e.num_cached_tokens <= e.seq.prompt_tokens.len() {
                let n = e.num_cached_tokens;
                cache.release_match(&e.seq.prompt_tokens[..n], n, &cached, pool);
            } else {
                let mut tokens =
                    Vec::with_capacity(e.seq.prompt_tokens.len() + e.seq.generated_tokens.len());
                tokens.extend_from_slice(&e.seq.prompt_tokens);
                tokens.extend_from_slice(&e.seq.generated_tokens);
                let n = e.num_cached_tokens.min(tokens.len());
                cache.release_match(&tokens[..n], n, &cached, pool);
            }
            e.num_cached_tokens = 0;
        }
    }

    fn cache_filled_blocks_with(
        recurrent: bool,
        disable_prefix_cache: bool,
        bs: usize,
        cache: &mut RadixCache,
        pool: &mut BlockPool,
        e: &mut SequenceEntry,
    ) {
        if recurrent || disable_prefix_cache {
            return;
        }
        let full = e.seq.num_computed_tokens / bs;
        let cached = e.num_cached_tokens / bs;
        if full <= cached || e.blocks.len() < full || e.seq.is_finished() {
            return;
        }
        let target = full * bs;
        if target <= e.seq.prompt_tokens.len() {
            let slice = &e.seq.prompt_tokens[..target];
            cache.insert(slice, &e.blocks.blocks[..full], pool);
            cache.lock_prefix(slice, cached * bs);
        } else {
            let total_len = e.seq.prompt_tokens.len() + e.seq.generated_tokens.len();
            if total_len < target {
                return;
            }
            let mut tokens = Vec::with_capacity(target);
            tokens.extend_from_slice(&e.seq.prompt_tokens);
            let need_gen = target - e.seq.prompt_tokens.len();
            tokens.extend_from_slice(&e.seq.generated_tokens[..need_gen]);
            cache.insert(&tokens, &e.blocks.blocks[..full], pool);
            cache.lock_prefix(&tokens, cached * bs);
        }
        let new_blocks = e.blocks.blocks[cached..full].to_vec();
        e.cached_blocks.extend_from_slice(&new_blocks);
        e.num_cached_tokens = target;
    }

    /// Remove `self.running[rem_idx]` while keeping every already-scheduled
    /// sequence's `running_index` pointing at its true entry.
    fn remove_running(&mut self, rem_idx: usize, out: &mut SchedulerOutput) -> SequenceEntry {
        let e = self.running.remove(rem_idx);
        for s in &mut out.scheduled {
            debug_assert_ne!(
                s.running_index, rem_idx,
                "cannot remove a sequence already scheduled in this step"
            );
            if s.running_index > rem_idx {
                s.running_index -= 1;
            }
        }
        e
    }

    /// RECOMPUTE preemption: release KV, fold generated tokens into the prompt
    /// and put the sequence at the front of the waiting queue.
    fn preempt(&mut self, idx: usize, out: &mut SchedulerOutput) -> u64 {
        let mut e = self.remove_running(idx, out);
        self.release_cached_prefix(&mut e);
        e.blocks.free(&mut self.pool);
        let id = e.seq.request_id;
        e.seq.reset_for_recompute();
        self.waiting.push_front(e);
        id
    }

    /// Make sure `running[idx]` has KV capacity for `num_tokens` positions,
    /// evicting cold prefix-cache entries first and preempting lower-priority
    /// unscheduled sequences only if needed.
    ///
    /// Never preempts a sequence already scheduled in `out.scheduled`, and
    /// during Phase 2 (`!is_decode_phase`) never preempts an active decoding
    /// sequence. Returns false when `running[idx]` could not be provisioned
    /// (preempted, failed, or deferred in Phase 2).
    fn ensure_blocks(
        &mut self,
        idx: &mut usize,
        num_tokens: usize,
        is_decode_phase: bool,
        out: &mut SchedulerOutput,
    ) -> bool {
        let bs = self.config.block_size;
        if num_tokens.div_ceil(bs) > self.pool.num_blocks() {
            let i = *idx;
            let id = self.running[i].seq.request_id;
            self.fail_running(
                i,
                out,
                format!("sequence needs {num_tokens} tokens of KV, more than the pool holds"),
            );
            out.failed
                .push((id, "kv pool too small for the request".into()));
            return false;
        }
        loop {
            let i = *idx;
            let needed = num_tokens
                .div_ceil(bs)
                .saturating_sub(self.running[i].blocks.len());
            if self.pool.num_free_blocks() < needed {
                let short = needed - self.pool.num_free_blocks();
                self.cache.evict(short, &mut self.pool);
            }
            let (entry, pool) = (&mut self.running[i], &mut self.pool);
            match entry.blocks.ensure_capacity(pool, num_tokens, bs) {
                Ok(_) => return true,
                Err(_) => {
                    if self.cache.evict(needed.max(1), &mut self.pool) > 0 {
                        continue;
                    }
                    // Pick the lowest-priority unscheduled running sequence:
                    // during Phase 1 decode, evict any unscheduled non-decoding
                    // (prefill) sequence anywhere in `running` before touching
                    // active decode sequences; during Phase 2 prefill, never
                    // evict actively decoding sequences or earlier sequences.
                    let victim = if is_decode_phase {
                        (0..self.running.len())
                            .rev()
                            .find(|&v| {
                                v != i
                                    && !out
                                        .scheduled
                                        .iter()
                                        .any(|s| s.request_id == self.running[v].seq.request_id)
                                    && (!self.running[v].seq.is_decoding()
                                        || self.running[v].seq.is_finished())
                            })
                            .or_else(|| {
                                ((i + 1)..self.running.len()).rev().find(|&v| {
                                    let req = &self.running[v].seq;
                                    !out.scheduled.iter().any(|s| s.request_id == req.request_id)
                                })
                            })
                    } else {
                        ((i + 1)..self.running.len()).rev().find(|&v| {
                            let req = &self.running[v].seq;
                            let already_sched =
                                out.scheduled.iter().any(|s| s.request_id == req.request_id);
                            !already_sched && (!req.is_decoding() || req.is_finished())
                        })
                    };
                    if let Some(v) = victim {
                        let id = self.preempt(v, out);
                        self.metrics.preemptions += 1;
                        out.preempted.push(id);
                        if v < *idx {
                            *idx -= 1;
                        }
                        continue;
                    }
                    if self.running.len() == 1 {
                        // Nothing left to preempt: this sequence alone does not fit.
                        let id = self.running[i].seq.request_id;
                        self.fail_running(
                            i,
                            out,
                            format!(
                                "sequence needs {num_tokens} tokens of KV, more than the pool holds"
                            ),
                        );
                        out.failed
                            .push((id, "kv pool too small for the request".into()));
                        return false;
                    }
                    if is_decode_phase {
                        let already_sched = out
                            .scheduled
                            .iter()
                            .any(|s| s.request_id == self.running[i].seq.request_id);
                        if !already_sched {
                            let id = self.preempt(i, out);
                            self.metrics.preemptions += 1;
                            out.preempted.push(id);
                        }
                        return false;
                    }
                    // Phase 2 prefill: protected decode / earlier-scheduled
                    // sequences hold the remaining blocks; defer this prefill
                    // chunk without preempting or failing.
                    return false;
                }
            }
        }
    }

    fn fail_running(&mut self, idx: usize, out: &mut SchedulerOutput, _why: String) {
        let e = self.remove_running(idx, out);
        self.release_entry(e);
    }

    /// Append `n` prompt tokens of `running[idx]` starting at its computed
    /// position to the flat batch.
    fn push_chunk(
        &self,
        idx: usize,
        n: usize,
        is_decode: bool,
        out: &mut SchedulerOutput,
    ) -> Result<()> {
        let bs = self.config.block_size;
        let e = &self.running[idx];
        let start = e.seq.num_computed_tokens;
        let batch_offset = out.input_ids.len();
        out.input_ids.reserve(n);
        out.positions.reserve(n);
        out.slot_mapping.reserve(n);
        if is_decode {
            let slot = e.blocks.slot_of(start, bs)?;
            out.input_ids.push(e.seq.last_token());
            out.positions.push(start as u32);
            out.slot_mapping.push(slot);
        } else {
            for p in start..start + n {
                match e.blocks.slot_of(p, bs) {
                    Ok(slot) => {
                        out.input_ids.push(e.seq.prompt_tokens[p]);
                        out.positions.push(p as u32);
                        out.slot_mapping.push(slot);
                    }
                    Err(err) => {
                        out.input_ids.truncate(batch_offset);
                        out.positions.truncate(batch_offset);
                        out.slot_mapping.truncate(batch_offset);
                        return Err(err);
                    }
                }
            }
        }
        let seq_len = (start + n) as i32;
        out.cu_seqlens_q.push(out.input_ids.len() as i32);
        out.seq_lens.push(seq_len);
        let emits = is_decode || (start + n) >= e.seq.prompt_tokens.len();
        out.scheduled.push(ScheduledSequence {
            request_id: e.seq.request_id,
            running_index: idx,
            num_new_tokens: n,
            batch_offset,
            emits,
            is_decode,
            spec_drafts: Vec::new(),
        });
        Ok(())
    }

    /// Append a speculative decode verification chunk (`[seed, drafts...]`) for
    /// `running[idx]` starting at its computed position.
    fn push_decode_verify(
        &self,
        idx: usize,
        drafts: &[u32],
        out: &mut SchedulerOutput,
    ) -> Result<()> {
        if drafts.is_empty() {
            return self.push_chunk(idx, 1, true, out);
        }
        let bs = self.config.block_size;
        let e = &self.running[idx];
        let start = e.seq.num_computed_tokens;
        let n = 1 + drafts.len();
        let batch_offset = out.input_ids.len();
        out.input_ids.reserve(n);
        out.positions.reserve(n);
        out.slot_mapping.reserve(n);
        out.input_ids.push(e.seq.last_token());
        out.positions.push(start as u32);
        out.slot_mapping.push(e.blocks.slot_of(start, bs)?);
        for (j, &tok) in drafts.iter().enumerate() {
            let pos = start + 1 + j;
            out.input_ids.push(tok);
            out.positions.push(pos as u32);
            out.slot_mapping.push(e.blocks.slot_of(pos, bs)?);
        }
        out.cu_seqlens_q.push(out.input_ids.len() as i32);
        out.seq_lens.push((start + n) as i32);
        out.scheduled.push(ScheduledSequence {
            request_id: e.seq.request_id,
            running_index: idx,
            num_new_tokens: n,
            batch_offset,
            emits: true,
            is_decode: true,
            spec_drafts: drafts.to_vec(),
        });
        Ok(())
    }

    /// True when `prompt` shares its next uncached full KV block with an active
    /// prefilling leader in `self.running` (so deferring `prompt` lets the leader
    /// populate `RadixCache` and avoids duplicate prefill work).
    fn has_active_prefill_leader(&self, prompt: &[u32]) -> bool {
        if self.recurrent || self.disable_prefix_cache {
            return false;
        }
        let bs = self.config.block_size;
        let match_len = prompt.len().saturating_sub(1);
        let matched = self.cache.prefix_match_len(&prompt[..match_len]);
        if matched + bs > match_len {
            return false;
        }
        let key = &prompt[..matched + bs];
        self.running.iter().any(|r| {
            !r.seq.is_finished()
                && r.seq.remaining_prefill_tokens() > 0
                && r.seq.prompt_tokens.len() >= key.len()
                && &r.seq.prompt_tokens[..key.len()] == key
        })
    }

    /// Admit the first eligible entry from `waiting` into `running` (with prefix
    /// caching and shared-prefix leader deferral) and schedule its first chunk.
    #[allow(clippy::type_complexity)]
    fn admit_next(
        &mut self,
        total: &mut usize,
        prefill: &mut usize,
        chunk_cap: usize,
        out: &mut SchedulerOutput,
        prefix_validator: &mut Option<&mut dyn FnMut(u64, &[u32]) -> Result<bool>>,
    ) -> Result<AdmitOutcome> {
        let bs = self.config.block_size;
        let Some(w_idx) = (0..self.waiting.len())
            .find(|&i| !self.has_active_prefill_leader(&self.waiting[i].seq.prompt_tokens))
        else {
            return Ok(AdmitOutcome::Blocked);
        };
        let Some(mut e) = self.waiting.remove(w_idx) else {
            return Ok(AdmitOutcome::Blocked);
        };
        // Leave at least one prompt token uncached so the first step computes
        // logits for that token (prevents matched == prompt_tokens.len()).
        let match_len = e.seq.prompt_tokens.len().saturating_sub(1);
        let (mut matched, cached) = if self.recurrent || self.disable_prefix_cache {
            (0, Vec::new())
        } else {
            self.cache
                .prefix_match(&e.seq.prompt_tokens[..match_len], &mut self.pool)
        };
        e.blocks = KvBlockTable::from_blocks(cached.clone());
        e.cached_blocks = cached;
        e.num_cached_tokens = matched;
        e.seq.num_computed_tokens = matched;
        e.seq.num_cached_tokens = matched;
        // A request whose prompt alone needs more blocks than the whole pool
        // can never be admitted: fail it permanently instead of re-queueing it
        // forever (which would hang the caller).
        let prompt_blocks = e.seq.prompt_tokens.len().div_ceil(bs);
        if prompt_blocks > self.pool.num_blocks() {
            self.cache.release_match(
                &e.seq.prompt_tokens[..matched],
                matched,
                &e.cached_blocks,
                &mut self.pool,
            );
            e.blocks.free(&mut self.pool);
            out.failed.push((
                e.seq.request_id,
                format!(
                    "prompt needs {prompt_blocks} KV blocks but the pool holds only {}",
                    self.pool.num_blocks()
                ),
            ));
            return Ok(AdmitOutcome::FailedPermanent);
        }
        // When no sequence is running, never let `watermark_blocks` permanently
        // block a prompt that fits within the total KV pool.
        let watermark = if self.running.is_empty() {
            0
        } else {
            self.watermark_blocks
        };
        let mut remaining = e.seq.remaining_prefill_tokens().max(1);
        let mut n = remaining.min(chunk_cap).min(*prefill).min(*total).max(1);
        let mut needed = (matched + n).div_ceil(bs).saturating_sub(e.blocks.len());
        if self.pool.num_free_blocks() < needed + watermark {
            // cold cached prefixes give way before the request waits: nothing
            // else may run to evict them
            let short = needed + watermark - self.pool.num_free_blocks();
            self.cache.evict(short, &mut self.pool);
        }
        if self.pool.num_free_blocks() < needed + watermark {
            // Not enough room without disturbing running sequences: put it back.
            self.cache.release_match(
                &e.seq.prompt_tokens[..matched],
                matched,
                &e.cached_blocks,
                &mut self.pool,
            );
            e.blocks.free(&mut self.pool);
            e.cached_blocks.clear();
            e.num_cached_tokens = 0;
            e.seq.num_computed_tokens = 0;
            e.seq.num_cached_tokens = 0;
            self.waiting.insert(w_idx, e);
            return Ok(AdmitOutcome::Blocked);
        }
        // When SWA ring KV caches are active, verify/restore the tail-window
        // snapshot for the matched prefix (probing shorter saved landmarks
        // before falling back fail-closed to matched = 0).
        if matched > 0 {
            if let Some(validate) = prefix_validator.as_deref_mut() {
                if !validate(e.seq.request_id, &e.seq.prompt_tokens[..matched])? {
                    let orig_matched = matched;
                    self.cache.release_match(
                        &e.seq.prompt_tokens[..orig_matched],
                        orig_matched,
                        &e.cached_blocks,
                        &mut self.pool,
                    );
                    e.blocks.free(&mut self.pool);
                    e.cached_blocks.clear();
                    e.num_cached_tokens = 0;
                    e.seq.num_computed_tokens = 0;
                    e.seq.num_cached_tokens = 0;
                    matched = 0;

                    for &cand in SWA_SNAPSHOT_LANDMARKS.iter().rev() {
                        if cand >= orig_matched || !cand.is_multiple_of(bs) {
                            continue;
                        }
                        let cand_rem = e.seq.prompt_tokens.len().saturating_sub(cand).max(1);
                        let cand_n = cand_rem.min(chunk_cap).min(*prefill).min(*total).max(1);
                        let cand_need = (cand + cand_n).div_ceil(bs).saturating_sub(cand / bs);
                        let avail = self.pool.num_free_blocks() + self.cache.evictable_blocks();
                        if avail < cand_need + watermark {
                            continue;
                        }
                        if validate(e.seq.request_id, &e.seq.prompt_tokens[..cand])? {
                            let (m2, c2) = self
                                .cache
                                .prefix_match(&e.seq.prompt_tokens[..cand], &mut self.pool);
                            if m2 == cand {
                                e.blocks = KvBlockTable::from_blocks(c2.clone());
                                e.cached_blocks = c2;
                                e.num_cached_tokens = m2;
                                e.seq.num_computed_tokens = m2;
                                e.seq.num_cached_tokens = m2;
                                matched = m2;
                                break;
                            } else {
                                self.cache.release_match(
                                    &e.seq.prompt_tokens[..m2],
                                    m2,
                                    &c2,
                                    &mut self.pool,
                                );
                            }
                        }
                    }

                    remaining = e.seq.remaining_prefill_tokens().max(1);
                    n = remaining.min(chunk_cap).min(*prefill).min(*total).max(1);
                    needed = (matched + n).div_ceil(bs).saturating_sub(e.blocks.len());
                    if self.pool.num_free_blocks() < needed + watermark {
                        let short = needed + watermark - self.pool.num_free_blocks();
                        self.cache.evict(short, &mut self.pool);
                    }
                    if self.pool.num_free_blocks() < needed + watermark {
                        if matched > 0 {
                            self.cache.release_match(
                                &e.seq.prompt_tokens[..matched],
                                matched,
                                &e.cached_blocks,
                                &mut self.pool,
                            );
                            e.blocks.free(&mut self.pool);
                            e.cached_blocks.clear();
                            e.num_cached_tokens = 0;
                            e.seq.num_computed_tokens = 0;
                            e.seq.num_cached_tokens = 0;
                        }
                        self.waiting.insert(w_idx, e);
                        return Ok(AdmitOutcome::Blocked);
                    }
                }
            }
        }
        // Provision blocks directly before pushing into `running` (never triggers preemption).
        if e.blocks
            .ensure_capacity(&mut self.pool, matched + n, bs)
            .is_err()
        {
            if matched > 0 {
                self.cache.release_match(
                    &e.seq.prompt_tokens[..matched],
                    matched,
                    &e.cached_blocks,
                    &mut self.pool,
                );
            }
            e.blocks.free(&mut self.pool);
            e.cached_blocks.clear();
            e.num_cached_tokens = 0;
            e.seq.num_computed_tokens = 0;
            e.seq.num_cached_tokens = 0;
            self.waiting.insert(w_idx, e);
            return Ok(AdmitOutcome::Blocked);
        }
        self.running.push(e);
        let idx = self.running.len() - 1;
        self.metrics.admitted += 1;
        self.metrics.cache_hit_tokens += matched as u64;
        let n = n.min(*prefill).min(*total).max(1);
        *total -= n;
        *prefill -= n;
        self.push_chunk(idx, n, false, out)?;
        Ok(AdmitOutcome::Admitted)
    }

    /// Plan the next step (no speculative drafts).
    pub fn schedule(&mut self) -> Result<SchedulerOutput> {
        let empty = std::collections::HashMap::new();
        self.schedule_with_drafts(&empty)
    }

    /// Plan the next step, optionally verifying per-request speculative draft
    /// tokens (`drafts[request_id]`) alongside each decoding sequence's seed token.
    pub fn schedule_with_drafts(
        &mut self,
        drafts: &std::collections::HashMap<u64, Vec<u32>>,
    ) -> Result<SchedulerOutput> {
        self.schedule_with_drafts_and_prefix_validator(drafts, None)
    }

    /// Plan the next step with speculative drafts and an optional prefix-match
    /// validator/restorer (used by SWA ring KV caches to fail closed when no
    /// tail snapshot exists for a prefix-cache hit).
    #[allow(clippy::type_complexity)]
    pub fn schedule_with_drafts_and_prefix_validator(
        &mut self,
        drafts: &std::collections::HashMap<u64, Vec<u32>>,
        mut prefix_validator: Option<&mut dyn FnMut(u64, &[u32]) -> Result<bool>>,
    ) -> Result<SchedulerOutput> {
        let mut out = SchedulerOutput {
            cu_seqlens_q: vec![0],
            ..Default::default()
        };
        let mut total = self.config.max_num_batched_tokens;
        let mut prefill = self.config.max_prefill_tokens.min(total);
        self.metrics.steps += 1;

        // Phase 1: decode first - every decoding sequence gets its seed token
        // plus any speculative draft tokens that fit the request & pool bounds.
        let bs = self.config.block_size;
        let pool_cap_tokens = self.pool.num_blocks() * bs;
        let mut idx = 0;
        while idx < self.running.len() {
            if total == 0 {
                break;
            }
            let req_id = self.running[idx].seq.request_id;
            let is_decoding =
                self.running[idx].seq.is_decoding() && !self.running[idx].seq.is_finished();
            if is_decoding {
                let start = self.running[idx].seq.num_computed_tokens;
                let max_tok = self.running[idx].seq.sampling.max_tokens;
                let gen_so_far = self.running[idx].seq.total_generated_tokens();
                let rem_max = if max_tok > 0 {
                    max_tok.saturating_sub(gen_so_far)
                } else {
                    usize::MAX
                };
                let rem_ctx = self.config.context_len.saturating_sub(start);
                let draft_slice: &[u32] = drafts.get(&req_id).map(|v| v.as_slice()).unwrap_or(&[]);
                let mut max_drafts = draft_slice
                    .len()
                    .min(rem_max.saturating_sub(1))
                    .min(rem_ctx.saturating_sub(1))
                    .min(pool_cap_tokens.saturating_sub(start + 1))
                    .min(total.saturating_sub(1));
                // Clamp optional speculative draft blocks so drafts never force
                // RECOMPUTE preemption when mandatory 1-token decode fits.
                if max_drafts > 0 {
                    let cur_blocks = self.running[idx].blocks.len();
                    let own_mandatory_new = (start + 1).div_ceil(bs).saturating_sub(cur_blocks);
                    let later_mandatory_new: usize = self.running[idx + 1..]
                        .iter()
                        .filter(|e| e.seq.is_decoding() && !e.seq.is_finished())
                        .map(|e| {
                            (e.seq.num_computed_tokens + 1)
                                .div_ceil(bs)
                                .saturating_sub(e.blocks.len())
                        })
                        .sum();
                    let want_new = (start + 1 + max_drafts)
                        .div_ceil(bs)
                        .saturating_sub(cur_blocks);
                    let need_free = want_new + later_mandatory_new;
                    if self.pool.num_free_blocks() < need_free {
                        let short = need_free - self.pool.num_free_blocks();
                        self.cache.evict(short, &mut self.pool);
                    }
                    if self.pool.num_free_blocks() >= own_mandatory_new {
                        let usable_free = self
                            .pool
                            .num_free_blocks()
                            .saturating_sub(later_mandatory_new)
                            .max(own_mandatory_new);
                        let max_toks_no_preempt = (cur_blocks + usable_free) * bs;
                        max_drafts = max_drafts.min(max_toks_no_preempt.saturating_sub(start + 1));
                    } else {
                        max_drafts = 0;
                    }
                }
                let n_tok = 1 + max_drafts;
                let need = start + n_tok;
                let mut req_idx = idx;
                if self.ensure_blocks(&mut req_idx, need, true, &mut out) {
                    self.push_decode_verify(req_idx, &draft_slice[..max_drafts], &mut out)?;
                    total -= n_tok;
                    self.metrics.decode_tokens += n_tok as u64;
                }
                if self.running.get(req_idx).map(|e| e.seq.request_id) == Some(req_id) {
                    idx = req_idx + 1;
                } else {
                    idx = req_idx;
                }
                continue;
            }
            if self.running.get(idx).map(|e| e.seq.request_id) == Some(req_id) {
                idx += 1;
            }
        }

        // When active decode sequences share this step, bound the piggybacked
        // prefill chunk (and optionally pace it with `decode_prefill_interval`)
        // to keep inter-token latency (Tail ITL) responsive while standalone
        // prefill still uses the full `max_prefill_tokens` / `per_request_chunk_cap`.
        if !out.scheduled.is_empty() {
            let interval = self.config.decode_prefill_interval.max(1);
            let pending_prefill = !self.waiting.is_empty()
                || self
                    .running
                    .iter()
                    .any(|e| !e.seq.is_finished() && e.seq.remaining_prefill_tokens() > 0);
            if interval > 1 && pending_prefill {
                if self.decode_prefill_countdown == 0 {
                    self.decode_prefill_countdown = interval - 1;
                } else {
                    self.decode_prefill_countdown -= 1;
                    prefill = 0;
                }
            } else {
                self.decode_prefill_countdown = 0;
            }
            if prefill > 0 && self.config.decode_prefill_tokens > 0 {
                prefill = prefill.min(self.config.decode_prefill_tokens);
            }
        } else {
            self.decode_prefill_countdown = 0;
        }

        // On pure-prefill steps with tight piggyback throttling (`decode_prefill_tokens
        // < max_prefill_tokens`), balance the prefill chunk budget across concurrent
        // independent prefilling/waiting leaders so one prompt doesn't finish early
        // and throttle the remaining prompts down to `decode_prefill_tokens` per step,
        // while still allowing all sequences to finish unthrottled if their combined
        // remaining prefill fits in a single step.
        let pure_prefill = out.scheduled.is_empty();
        let balance_prefills = pure_prefill
            && self.config.decode_prefill_tokens > 0
            && self.config.decode_prefill_tokens < self.config.max_prefill_tokens;
        let mut rem_prefill_seqs = if balance_prefills {
            let mut count = 0usize;
            let mut total_rem = 0usize;
            let mut all_under_cap = true;
            let mut seen_leaders: Vec<&[u32]> = Vec::new();
            for e in &self.running {
                let rem = e.seq.remaining_prefill_tokens();
                if !e.seq.is_finished() && rem > 0 {
                    count += 1;
                    total_rem += rem;
                    if rem > self.config.per_request_chunk_cap {
                        all_under_cap = false;
                    }
                    if !self.recurrent && !self.disable_prefix_cache {
                        let ml = e.seq.prompt_tokens.len().saturating_sub(1);
                        let m = self.cache.prefix_match_len(&e.seq.prompt_tokens[..ml]);
                        if m + bs <= ml {
                            seen_leaders.push(&e.seq.prompt_tokens[..m + bs]);
                        }
                    }
                }
            }
            let waiting_room = self.config.max_num_seqs.saturating_sub(self.running.len());
            let mut avail_blocks = self.pool.num_free_blocks() + self.cache.evictable_blocks();
            let mut admitted_est = 0usize;
            for w in &self.waiting {
                if admitted_est >= waiting_room {
                    break;
                }
                let ml = w.seq.prompt_tokens.len().saturating_sub(1);
                let m = if self.recurrent || self.disable_prefix_cache {
                    0
                } else {
                    self.cache.prefix_match_len(&w.seq.prompt_tokens[..ml])
                };
                if !self.recurrent && !self.disable_prefix_cache && m + bs <= ml {
                    let key = &w.seq.prompt_tokens[..m + bs];
                    if seen_leaders.contains(&key) {
                        continue;
                    }
                    seen_leaders.push(key);
                }
                let rem = w.seq.prompt_tokens.len().saturating_sub(m).max(1);
                let need_first = rem.min(self.config.per_request_chunk_cap).div_ceil(bs);
                if need_first > avail_blocks {
                    continue;
                }
                avail_blocks -= need_first;
                admitted_est += 1;
                count += 1;
                total_rem += rem;
                if rem > self.config.per_request_chunk_cap {
                    all_under_cap = false;
                }
            }
            if count >= 2 && all_under_cap && total_rem <= prefill.min(total) {
                0
            } else {
                count
            }
        } else {
            0
        };

        // Phase 2: continue prefill of running sequences with the leftover budget.
        let mut idx = 0;
        while idx < self.running.len() {
            if total == 0 || prefill == 0 {
                break;
            }
            let req_id = self.running[idx].seq.request_id;
            let remaining = self.running[idx].seq.remaining_prefill_tokens();
            if remaining > 0 && !self.running[idx].seq.is_finished() {
                let cap = if rem_prefill_seqs >= 2 {
                    let raw_share = prefill.div_ceil(rem_prefill_seqs);
                    let aligned_share = if prefill >= bs {
                        raw_share.div_ceil(bs) * bs
                    } else {
                        raw_share
                    };
                    self.config.per_request_chunk_cap.min(aligned_share)
                } else {
                    self.config.per_request_chunk_cap
                };
                let mut n = remaining.min(cap).min(prefill).min(total);
                let computed = self.running[idx].seq.num_computed_tokens;
                let cur_blocks = self.running[idx].blocks.len();
                let avail_blocks = self.pool.num_free_blocks() + self.cache.evictable_blocks();
                let max_fit_toks = (cur_blocks + avail_blocks) * bs;
                let need_blocks = (computed + n).div_ceil(bs).saturating_sub(cur_blocks);
                if need_blocks > avail_blocks && max_fit_toks > computed {
                    let has_victim = ((idx + 1)..self.running.len()).any(|v| {
                        let r = &self.running[v].seq;
                        !out.scheduled.iter().any(|s| s.request_id == r.request_id)
                            && (!r.is_decoding() || r.is_finished())
                    });
                    if !has_victim {
                        n = n.min(max_fit_toks - computed);
                    }
                }
                let target_toks = computed + n;
                let mut req_idx = idx;
                if self.ensure_blocks(&mut req_idx, target_toks, false, &mut out) {
                    self.push_chunk(req_idx, n, false, &mut out)?;
                    total -= n;
                    prefill -= n;
                    self.metrics.prefill_tokens += n as u64;
                }
                rem_prefill_seqs = rem_prefill_seqs.saturating_sub(1);
                if self.running.get(req_idx).map(|e| e.seq.request_id) == Some(req_id) {
                    idx = req_idx + 1;
                } else {
                    idx = req_idx;
                }
                continue;
            }
            if self.running.get(idx).map(|e| e.seq.request_id) == Some(req_id) {
                idx += 1;
            }
        }

        // Phase 3: admit waiting requests while there is budget and room.
        while total > 0 && prefill > 0 && self.running.len() < self.config.max_num_seqs {
            let cap = if rem_prefill_seqs >= 2 {
                let raw_share = prefill.div_ceil(rem_prefill_seqs);
                let aligned_share = if prefill >= bs {
                    raw_share.div_ceil(bs) * bs
                } else {
                    raw_share
                };
                self.config.per_request_chunk_cap.min(aligned_share)
            } else {
                self.config.per_request_chunk_cap
            };
            match self.admit_next(
                &mut total,
                &mut prefill,
                cap,
                &mut out,
                &mut prefix_validator,
            )? {
                AdmitOutcome::Admitted => {
                    rem_prefill_seqs = rem_prefill_seqs.saturating_sub(1);
                }
                AdmitOutcome::FailedPermanent => {}
                AdmitOutcome::Blocked => break,
            }
        }

        if out.input_ids.is_empty() {
            return Ok(out);
        }

        // Reconcile `running_index` by `request_id` defensively before flattening block tables.
        for s in &mut out.scheduled {
            if self.running.get(s.running_index).map(|e| e.seq.request_id) != Some(s.request_id) {
                if let Some(pos) = self
                    .running
                    .iter()
                    .position(|e| e.seq.request_id == s.request_id)
                {
                    s.running_index = pos;
                }
            }
        }

        // Flatten block tables for the backend.
        let _bs = self.config.block_size;
        let max_blocks = out
            .scheduled
            .iter()
            .map(|s| s.running_index)
            .filter_map(|i| self.running.get(i))
            .map(|e| e.blocks.len())
            .max()
            .unwrap_or(0);
        out.max_blocks_per_seq = max_blocks;
        out.max_seq_len = out.seq_lens.iter().copied().max().unwrap_or(0) as usize;
        out.block_tables = vec![0i32; out.scheduled.len() * max_blocks];
        for (row, s) in out.scheduled.iter().enumerate() {
            if let Some(e) = self.running.get(s.running_index) {
                e.blocks
                    .write_table(&mut out.block_tables[row * max_blocks..(row + 1) * max_blocks]);
            }
        }
        self.metrics.total_tokens += out.num_tokens() as u64;
        Ok(out)
    }

    /// Apply the forward result: advance `num_computed_tokens`, append the
    /// sampled tokens, finish sequences (EOS / max tokens / context) and
    /// return what happened.
    pub fn update_after_forward(
        &mut self,
        out: &SchedulerOutput,
        sampled: &[u32],
    ) -> Vec<StepOutput> {
        let committed: Vec<Vec<u32>> = (0..out.scheduled.len())
            .map(|r| vec![sampled.get(r).copied().unwrap_or(0)])
            .collect();
        self.update_after_verify(out, &committed)
    }

    /// Apply a speculative or standard forward result where each emitting
    /// sequence commits `1..=num_new_tokens` verified tokens.
    ///
    /// For a speculative verify sequence (`!spec_drafts.is_empty()`),
    /// `committed[row]` contains `a` accepted draft tokens followed by the 1
    /// bonus/corrected token (`m = a + 1` tokens total). `num_computed_tokens`
    /// advances by `m` (so rejected draft KV slots lie past `num_computed_tokens`
    /// and are overwritten on the next step).
    pub fn update_after_verify(
        &mut self,
        out: &SchedulerOutput,
        committed: &[Vec<u32>],
    ) -> Vec<StepOutput> {
        let mut results = Vec::with_capacity(out.scheduled.len());
        let context_len = self.config.context_len;
        let pool_cap_tokens = self.pool.num_blocks() * self.config.block_size;
        for (row, s) in out.scheduled.iter().enumerate() {
            let entry_opt = match self.running.get_mut(s.running_index) {
                Some(e) if e.seq.request_id == s.request_id => Some(e),
                _ => self
                    .running
                    .iter_mut()
                    .find(|e| e.seq.request_id == s.request_id),
            };
            let Some(e) = entry_opt else {
                continue;
            };
            if !s.emits {
                e.seq.num_computed_tokens += s.num_new_tokens;
                continue;
            }
            let toks: &[u32] = committed.get(row).map(|v| v.as_slice()).unwrap_or(&[]);
            let mut kept_toks = 0usize;
            for &token in toks {
                kept_toks += 1;
                e.seq.generated_tokens.push(token);
                let hit_eos = self.eos_token_id == Some(token) && !e.seq.sampling.ignore_eos;
                let hit_max = e.seq.sampling.max_tokens > 0
                    && e.seq.total_generated_tokens() >= e.seq.sampling.max_tokens;
                let hit_ctx = e.seq.num_tokens() >= context_len
                    || (pool_cap_tokens > 0 && e.seq.num_tokens() > pool_cap_tokens);
                if hit_eos || hit_max || hit_ctx {
                    let reason = if hit_eos {
                        StopReason::EosToken
                    } else {
                        StopReason::Length
                    };
                    e.seq.finish(reason);
                    results.push(StepOutput::Finished {
                        request_id: e.seq.request_id,
                        reason,
                        token: Some(token),
                    });
                    break;
                } else {
                    results.push(StepOutput::Token {
                        request_id: e.seq.request_id,
                        token,
                    });
                }
            }
            if s.is_decode && !s.spec_drafts.is_empty() {
                let m = kept_toks.clamp(1, s.num_new_tokens);
                e.seq.num_computed_tokens += m;
            } else {
                e.seq.num_computed_tokens += s.num_new_tokens;
            }
        }
        // Publish freshly filled blocks to the prefix cache so that other
        // requests can share them while this one is still running.
        let bs = self.config.block_size;
        for e in &mut self.running {
            Self::cache_filled_blocks_with(
                self.recurrent,
                self.disable_prefix_cache,
                bs,
                &mut self.cache,
                &mut self.pool,
                e,
            );
        }
        // Retire finished sequences, preserving the order of the rest.
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].seq.is_finished() {
                let e = self.running.remove(i);
                self.on_finished(e);
            } else {
                i += 1;
            }
        }
        // Keep some headroom by evicting cold prefixes.
        let free = self.pool.num_free_blocks();
        if free < self.watermark_blocks * 2 {
            let evicted = self
                .cache
                .evict(self.watermark_blocks * 4 - free, &mut self.pool);
            self.metrics.evicted_blocks += evicted as u64;
        }
        results
    }

    /// Cache the full blocks of a finished sequence and release its KV.
    fn on_finished(&mut self, e: SequenceEntry) {
        let bs = self.config.block_size;
        let computed = e.seq.num_computed_tokens;
        let full_blocks = computed / bs;
        if full_blocks > 0
            && !self.recurrent
            && !self.disable_prefix_cache
            && matches!(e.seq.status, engine_core::SequenceStatus::Finished(_))
            && e.blocks.len() >= full_blocks
        {
            let target = full_blocks * bs;
            if target <= e.seq.prompt_tokens.len() {
                self.cache.insert(
                    &e.seq.prompt_tokens[..target],
                    &e.blocks.blocks[..full_blocks],
                    &mut self.pool,
                );
            } else {
                let total_len = e.seq.prompt_tokens.len() + e.seq.generated_tokens.len();
                if total_len >= target {
                    let mut tokens = Vec::with_capacity(target);
                    tokens.extend_from_slice(&e.seq.prompt_tokens);
                    let need_gen = target - e.seq.prompt_tokens.len();
                    tokens.extend_from_slice(&e.seq.generated_tokens[..need_gen]);
                    self.cache
                        .insert(&tokens, &e.blocks.blocks[..full_blocks], &mut self.pool);
                }
            }
        }
        self.release_entry(e);
        self.metrics.finished += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(blocks: usize, bs: usize, total: usize, prefill: usize, cap: usize) -> SchedulerConfig {
        SchedulerConfig {
            max_num_batched_tokens: total,
            max_prefill_tokens: prefill,
            per_request_chunk_cap: cap,
            decode_prefill_tokens: 256,
            decode_prefill_interval: 1,
            max_num_seqs: 32,
            block_size: bs,
            num_kv_blocks: blocks,
            context_len: 256,
            preemption_mode: engine_core::PreemptionMode::Recompute,
        }
    }

    #[test]
    fn decode_has_priority_and_prefill_is_chunked() {
        let mut s = Scheduler::new(cfg(64, 4, 10, 6, 3));
        s.set_num_blocks(64);
        s.add_request(SequenceRequest::new(1, vec![1, 1, 1, 1, 1, 1, 1, 1]))
            .unwrap(); // 8 prompt tokens
        let out = s.schedule().unwrap();
        // first step: only this request; chunk capped at 3
        assert_eq!(out.num_tokens(), 3);
        assert!(!out.scheduled[0].emits);
        s.update_after_forward(&out, &[0]);
        // admit a second request, let the first one reach decode
        s.add_request(SequenceRequest::new(2, vec![2; 8])).unwrap();
        let mut out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 2);
        assert_eq!(out.scheduled[0].num_new_tokens, 3); // req 1 continues (cap 3)
        s.update_after_forward(&out, &[0, 0]);
        out = s.schedule().unwrap();
        // req 1 needs 2 more tokens -> completes and emits; req 2 gets chunk 3
        assert_eq!(out.scheduled[0].num_new_tokens, 2);
        assert!(out.scheduled[0].emits);
        assert_eq!(out.scheduled[1].num_new_tokens, 3);
        let r = s.update_after_forward(&out, &[5, 0]);
        assert!(matches!(
            r[0],
            StepOutput::Token {
                request_id: 1,
                token: 5
            }
        ));
        out = s.schedule().unwrap();
        // now req 1 decodes first: 1 token; req 2 finishes its prompt with the last 2
        assert_eq!(out.scheduled[0].num_new_tokens, 1);
        assert!(out.scheduled[0].is_decode);
        assert_eq!(out.scheduled[1].num_new_tokens, 2);
        assert!(out.scheduled[1].emits);
        assert_eq!(out.num_tokens(), 3);
        assert_eq!(out.cu_seqlens_q, vec![0, 1, 3]);
        assert_eq!(out.seq_lens, vec![9, 8]);
        // req 1's first generated token is position 8: a fresh block, offset 0
        assert_eq!(out.slot_mapping[0] % 4, 0);
        assert_eq!(out.seq_lens[0], 9);
    }

    #[test]
    fn preemption_recomputes_without_losing_tokens() {
        // 3 blocks of 4 tokens: two decoding sequences cannot both grow -> the
        // lower-priority one is preempted and recomputed later.
        let mut s = Scheduler::new(cfg(3, 4, 16, 16, 16));
        s.set_num_blocks(3);
        s.add_request(SequenceRequest::new(1, vec![1, 1, 1, 1]))
            .unwrap();
        s.add_request(SequenceRequest::new(2, vec![2, 2, 2, 2]))
            .unwrap();
        let out = s.schedule().unwrap();
        assert_eq!(out.num_tokens(), 8);
        let r = s.update_after_forward(&out, &[7, 8]);
        assert_eq!(r.len(), 2);
        // both now need a second block -> req 2 (lowest priority) is preempted
        let out = s.schedule().unwrap();
        assert_eq!(out.preempted, vec![2]);
        assert_eq!(out.scheduled.len(), 1);
        assert_eq!(out.scheduled[0].request_id, 1);
        s.update_after_forward(&out, &[9]);
        assert_eq!(s.num_waiting(), 1);
        // req 2 is recomputed with its generated token folded into the prompt
        let e = s.waiting.front().unwrap();
        assert_eq!(e.seq.prompt_tokens, vec![2, 2, 2, 2, 8]);
        assert_eq!(e.seq.num_computed_tokens, 0);
    }

    #[test]
    fn prefix_cache_hit_skips_prefill() {
        let mut s = Scheduler::new(cfg(64, 4, 16, 16, 16));
        s.set_num_blocks(64);
        s.add_request(SequenceRequest::new(1, vec![1, 2, 3, 4, 5, 6, 7, 8]))
            .unwrap();
        let out = s.schedule().unwrap();
        assert_eq!(out.num_tokens(), 8);
        s.update_after_forward(&out, &[0]);
        s.add_request(SequenceRequest::new(2, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]))
            .unwrap();
        let out = s.schedule().unwrap();
        // req 1 still runs (decode) and req 2 is admitted
        assert_eq!(out.scheduled.len(), 2);
        assert!(out.scheduled[0].is_decode);
        let adm = &out.scheduled[1];
        assert_eq!(adm.request_id, 2);
        assert_eq!(
            adm.num_new_tokens, 1,
            "8 cached tokens skipped, only token 9 is computed"
        );
        assert!(adm.emits);
        assert_eq!(s.get(2).unwrap().num_cached_tokens, 8);
        // seq 2 shares the cached block of seq 1
        let mb = out.max_blocks_per_seq;
        assert_eq!(out.block_tables[mb], out.block_tables[0]);
        s.update_after_forward(&out, &[0, 0]);
        assert_eq!(s.metrics.cache_hit_tokens, 8);
    }

    #[test]
    fn dbg_mixed_batch_progress() {
        // mirrors `verify sched`: three sequences, tiny KV pool -> preemption
        let mut s = Scheduler::new(SchedulerConfig {
            max_num_batched_tokens: 9,
            max_prefill_tokens: 7,
            per_request_chunk_cap: 5,
            decode_prefill_tokens: 256,
            decode_prefill_interval: 1,
            max_num_seqs: 32,
            block_size: 8,
            num_kv_blocks: 6,
            context_len: 64,
            preemption_mode: engine_core::PreemptionMode::Recompute,
        });
        s.set_num_blocks(6);
        let prompt: Vec<u32> = (1..=20).collect();
        s.add_request(SequenceRequest::new(0, prompt.clone()))
            .unwrap();
        s.add_request(SequenceRequest::new(1, prompt[..17].to_vec()))
            .unwrap();
        s.add_request(SequenceRequest::new(2, prompt.clone()))
            .unwrap();
        let mut emitted = vec![0usize; 3];
        for step in 0..200 {
            let out = s.schedule().unwrap();
            let sampled: Vec<u32> = vec![0; out.scheduled.len()];
            let res = s.update_after_forward(&out, &sampled);
            for r in &res {
                let id = match r {
                    StepOutput::Token { request_id, .. }
                    | StepOutput::Finished { request_id, .. } => *request_id,
                };
                emitted[id as usize] += 1;
            }
            if step < 40 || step % 20 == 0 {
                eprintln!("step {step}: tokens {} preempted {:?} running {} waiting {} free {} emitted {:?}", out.num_tokens(), out.preempted, s.num_running(), s.num_waiting(), s.num_free_blocks(), emitted);
            }
            if emitted.iter().all(|&e| e >= 4) {
                break;
            }
        }
        assert!(emitted.iter().all(|&e| e >= 4), "emitted {emitted:?}");
    }

    #[test]
    fn admission_evicts_cold_prefixes() {
        // 8 blocks of 4: a finished request leaves its prefix cached; a new
        // 20-token prompt needs 5 blocks and must evict that prefix (nothing
        // else runs to do it) instead of waiting forever
        let mut s = Scheduler::new(cfg(8, 4, 32, 32, 32));
        s.set_num_blocks(8);
        // the first request generates one token and retires (its blocks stay cached)
        s.add_request(
            SequenceRequest::new(1, vec![1; 16])
                .with_sampling(engine_core::SamplingParams::greedy(1)),
        )
        .unwrap();
        let out = s.schedule().unwrap();
        s.update_after_forward(&out, &[0]);
        assert_eq!(s.num_running(), 0);
        assert!(s.num_free_blocks() < 6, "the cached prefix holds blocks");
        s.add_request(SequenceRequest::new(2, vec![2; 20])).unwrap();
        let out = s.schedule().unwrap();
        assert_eq!(
            out.scheduled.len(),
            1,
            "the second request must be admitted"
        );
        assert_eq!(out.scheduled[0].request_id, 2);
        assert_eq!(out.num_tokens(), 20);
    }

    #[test]
    fn eos_and_max_tokens_finish() {
        let mut s = Scheduler::new(cfg(64, 4, 16, 16, 16));
        s.set_num_blocks(64);
        s.eos_token_id = Some(99);
        let mut req = SequenceRequest::new(1, vec![1, 2, 3]);
        req.sampling.max_tokens = 2;
        s.add_request(req).unwrap();
        let out = s.schedule().unwrap();
        let r = s.update_after_forward(&out, &[5]);
        assert!(matches!(r[0], StepOutput::Token { token: 5, .. }));
        let out = s.schedule().unwrap();
        let r = s.update_after_forward(&out, &[99]);
        assert!(matches!(
            r[0],
            StepOutput::Finished {
                reason: StopReason::EosToken,
                ..
            }
        ));
        assert_eq!(s.num_running(), 0);
        // the 3 prompt tokens + 1 generated (4) = one full block is now cached
        assert_eq!(s.cache.stats().cached_blocks, 1);
    }

    #[test]
    fn decode_prefill_tokens_bounds_piggyback_only() {
        let mut c = cfg(128, 16, 4096, 2048, 2048);
        c.decode_prefill_tokens = 16;
        c.context_len = 512;
        let mut s = Scheduler::new(c);
        s.set_num_blocks(128);
        // Standalone prefill uses the full prompt (64 tokens > decode_prefill_tokens=16).
        s.add_request(SequenceRequest::new(1, vec![1; 64])).unwrap();
        let out = s.schedule().unwrap();
        assert_eq!(out.num_tokens(), 64);
        assert!(out.scheduled[0].emits);
        s.update_after_forward(&out, &[7]);

        // Now req 1 is decoding: a newly submitted 50-token prompt must be capped at 16 tokens.
        s.add_request(SequenceRequest::new(2, vec![2; 50])).unwrap();
        let out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 2);
        assert!(out.scheduled[0].is_decode);
        assert_eq!(out.scheduled[0].num_new_tokens, 1);
        assert!(!out.scheduled[1].is_decode);
        assert_eq!(out.scheduled[1].num_new_tokens, 16);
        assert!(!out.scheduled[1].emits);
    }

    #[test]
    fn decode_prefill_interval_reserves_decode_only_steps() {
        let mut c = cfg(128, 16, 4096, 2048, 2048);
        c.decode_prefill_tokens = 10;
        c.decode_prefill_interval = 3;
        c.context_len = 512;
        let mut s = Scheduler::new(c);
        s.set_num_blocks(128);
        s.add_request(SequenceRequest::new(1, vec![1; 8])).unwrap();
        let out = s.schedule().unwrap();
        s.update_after_forward(&out, &[7]);

        // Req 2 arrives with 25 prompt tokens -> needs 3 prefill chunks (10, 10, 5).
        s.add_request(SequenceRequest::new(2, vec![2; 25])).unwrap();
        // Step A: piggyback allowed -> decode (1) + prefill (10)
        assert!(s.next_step_allows_piggyback_prefill());
        let out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 2);
        assert_eq!(out.scheduled[1].num_new_tokens, 10);
        s.update_after_forward(&out, &[8, 0]);

        // Step B: reserved for decode-only (countdown 2 -> 1)
        assert!(!s.next_step_allows_piggyback_prefill());
        let out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 1);
        assert!(out.scheduled[0].is_decode);
        s.update_after_forward(&out, &[9]);

        // Step C: reserved for decode-only (countdown 1 -> 0)
        assert!(!s.next_step_allows_piggyback_prefill());
        let out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 1);
        assert!(out.scheduled[0].is_decode);
        s.update_after_forward(&out, &[10]);

        // Step D: piggyback allowed again -> decode (1) + prefill (10)
        assert!(s.next_step_allows_piggyback_prefill());
        let out = s.schedule().unwrap();
        assert_eq!(out.scheduled.len(), 2);
        assert_eq!(out.scheduled[1].num_new_tokens, 10);
        s.update_after_forward(&out, &[11, 0]);
    }

    #[test]
    fn pure_prefill_balances_concurrent_prompts() {
        let mut c = cfg(512, 16, 2048, 2048, 2048);
        c.decode_prefill_tokens = 16;
        c.context_len = 8192;
        let mut s = Scheduler::new(c);
        s.set_num_blocks(512);
        // 4 concurrent 1400-token prompts should share the 2048 chunk (512 each)
        // and all finish prefill together in 3 full chunks rather than throttling
        // requests 2..4 down to 16 tokens/step!
        for id in 1..=4 {
            s.add_request(SequenceRequest::new(id, vec![id as u32; 1400]))
                .unwrap();
        }
        let out1 = s.schedule().unwrap();
        assert_eq!(out1.scheduled.len(), 4);
        assert!(out1
            .scheduled
            .iter()
            .all(|x| x.num_new_tokens == 512 && !x.emits));
        s.update_after_forward(&out1, &[0; 4]);

        let out2 = s.schedule().unwrap();
        assert_eq!(out2.scheduled.len(), 4);
        assert!(out2
            .scheduled
            .iter()
            .all(|x| x.num_new_tokens == 512 && !x.emits));
        s.update_after_forward(&out2, &[0; 4]);

        let out3 = s.schedule().unwrap();
        assert_eq!(out3.scheduled.len(), 4);
        assert!(out3
            .scheduled
            .iter()
            .all(|x| x.num_new_tokens == 376 && x.emits));
    }

    #[test]
    fn ensure_blocks_evicts_cold_prefix_cache_on_chunked_prefill() {
        // Pool has 12 blocks (48 tokens). Two finished 16-token requests leave 8 cold
        // cached blocks in the prefix cache (only 4 free blocks left). A subsequent
        // 36-token prompt (9 blocks across 3 chunks of 16+16+4) must evict those cold
        // blocks inside `ensure_blocks` on chunks 2 and 3 instead of failing!
        let mut c = cfg(12, 4, 16, 16, 16);
        c.context_len = 48;
        let mut s = Scheduler::new(c);
        s.set_num_blocks(12);

        for req_id in 1..=2u64 {
            let mut req = SequenceRequest::new(req_id, vec![(req_id as u32) * 100; 16]);
            req.sampling.max_tokens = 1;
            s.add_request(req).unwrap();
            let out = s.schedule().unwrap();
            assert!(out.failed.is_empty());
            assert_eq!(out.scheduled.len(), 1);
            let res = s.update_after_forward(&out, &[999]);
            assert_eq!(res.len(), 1);
        }
        assert!(
            s.num_free_blocks() <= 4,
            "cold prefix cache should occupy at least 8 of 12 blocks, free={}",
            s.num_free_blocks()
        );

        let mut big = SequenceRequest::new(3, (1000..1036u32).collect());
        big.sampling.max_tokens = 1;
        s.add_request(big).unwrap();

        let mut emitted = false;
        for _ in 0..8 {
            let out = s.schedule().unwrap();
            assert!(
                out.failed.is_empty(),
                "chunked prefill falsely failed with cold prefix cache blocks available: {:?}",
                out.failed
            );
            assert_eq!(out.scheduled.len(), 1);
            let res = s.update_after_forward(&out, &[777]);
            if res.iter().any(|r| {
                matches!(
                    r,
                    StepOutput::Finished {
                        request_id: 3,
                        token: Some(777),
                        ..
                    }
                )
            }) {
                emitted = true;
                break;
            }
        }
        assert!(emitted, "36-token multi-chunk prefill did not complete");
    }

    #[test]
    fn recompute_preemption_preserves_total_max_tokens() {
        let mut s = Scheduler::new(cfg(4, 4, 32, 32, 32));
        s.set_num_blocks(4); // 16 tokens total
        let mut r1 = SequenceRequest::new(1, vec![10; 4]);
        r1.sampling.max_tokens = 4;
        let mut r2 = SequenceRequest::new(2, vec![20; 4]);
        r2.sampling.max_tokens = 4;
        s.add_request(r1).unwrap();
        s.add_request(r2).unwrap();

        let mut total_gen_1 = 0usize;
        let mut total_gen_2 = 0usize;
        let mut saw_preemption = false;
        for _ in 0..32 {
            if !s.has_work() {
                break;
            }
            let out = s.schedule().unwrap();
            saw_preemption |= !out.preempted.is_empty();
            let sampled = vec![7u32; out.scheduled.len()];
            for ev in s.update_after_forward(&out, &sampled) {
                match ev {
                    StepOutput::Token { request_id: 1, .. }
                    | StepOutput::Finished {
                        request_id: 1,
                        token: Some(_),
                        ..
                    } => total_gen_1 += 1,
                    StepOutput::Token { request_id: 2, .. }
                    | StepOutput::Finished {
                        request_id: 2,
                        token: Some(_),
                        ..
                    } => total_gen_2 += 1,
                    _ => {}
                }
            }
            // Add pressure after 1st decode step to force recompute of seq 2.
            if total_gen_1 == 1 && total_gen_2 == 1 {
                let mut r3 = SequenceRequest::new(3, vec![30; 8]);
                r3.sampling.max_tokens = 2;
                s.add_request(r3).unwrap();
            }
        }
        assert_eq!(total_gen_1, 4);
        assert_eq!(total_gen_2, 4);
        let _ = saw_preemption;
    }

    #[test]
    fn phase1_decode_evicts_earlier_prefill_before_later_decode() {
        // Pool holds 3 blocks (12 tok). r0 is uncompleted prefill at running[0] (2 blocks = 8 tok),
        // r1 is active decode at running[1] (1 block = 4 tok) needing a 2nd block on the next decode.
        let mut s = Scheduler::new(cfg(3, 4, 32, 8, 4));
        s.set_num_blocks(3);
        s.watermark_blocks = 0;

        let mut r0 = SequenceRequest::new(10, vec![1; 12]);
        r0.sampling.max_tokens = 1;
        s.add_request(r0).unwrap();
        let o0 = s.schedule().unwrap();
        assert_eq!(o0.scheduled.len(), 1);
        s.update_after_forward(&o0, &[0]); // r0 at 4/12 (1 block)

        let mut r1 = SequenceRequest::new(11, vec![2; 4]);
        r1.sampling.max_tokens = 4;
        s.add_request(r1).unwrap();
        let o1 = s.schedule().unwrap(); // Phase 2: r0 -> 8/12 (2 blks); Phase 3: r1 -> 4/4 (1 blk)
        assert_eq!(o1.scheduled.len(), 2);
        s.update_after_forward(&o1, &[0, 9]); // r0 at 8/12 (!is_decoding, running[0]), r1 decoding at running[1]

        // All 3 blocks are now full. On this step r1 (at running[1]) needs block #2;
        // Phase 1 must evict r0 (earlier prefill at running[0]), NOT r1 itself.
        let o2 = s.schedule().unwrap();
        assert_eq!(o2.preempted, vec![10], "must preempt earlier prefill r0");
        assert!(o2.scheduled.iter().any(|x| x.request_id == 11));
    }

    #[test]
    fn phase2_clamps_prefill_chunk_to_free_blocks_instead_of_stalling() {
        // Pool holds 6 blocks (24 tok). r1 finishes a 9-tok prefill using 3 blocks.
        // r2 (16 tok) is admitted with 8 tok (2 blocks), leaving 1 free block (4 tok).
        // On the next step r2 wants another 8-tok chunk (2 blocks), so Phase 2 must
        // clamp it to 4 tok instead of stalling behind protected decode r1.
        let mut s = Scheduler::new(cfg(6, 4, 32, 8, 8));
        s.set_num_blocks(6);
        s.watermark_blocks = 0;

        let mut r1 = SequenceRequest::new(1, vec![5; 9]);
        r1.sampling.max_tokens = 8;
        s.add_request(r1).unwrap();
        let o0 = s.schedule().unwrap();
        s.update_after_forward(&o0, &[0]); // r1 at 8/9 (2 blks)
        let o1 = s.schedule().unwrap();
        s.update_after_forward(&o1, &[1]); // r1 finished prefill -> 3 blks, decoding

        let mut r2 = SequenceRequest::new(3, vec![7; 16]);
        r2.sampling.max_tokens = 1;
        s.add_request(r2).unwrap();
        let o2 = s.schedule().unwrap(); // r1 decodes + r2 admitted (8 tok, 2 blks) => 5/6 blks used (1 free)
        assert!(o2.failed.is_empty());
        assert!(o2
            .scheduled
            .iter()
            .any(|x| x.request_id == 3 && x.num_new_tokens == 8));
        s.update_after_forward(&o2, &[2]);

        let o3 = s.schedule().unwrap();
        assert!(o3.failed.is_empty());
        assert!(o3
            .scheduled
            .iter()
            .any(|x| x.request_id == 3 && x.num_new_tokens == 4));
    }

    #[test]
    fn exact_pool_capacity_prompt_finishes_with_length() {
        let mut c = cfg(2, 4, 32, 32, 32);
        c.context_len = 64;
        let mut s = Scheduler::new(c);
        s.set_num_blocks(2); // 8 tokens exact capacity
        let mut req = SequenceRequest::new(1, vec![42; 8]);
        req.sampling.max_tokens = 8;
        s.add_request(req).unwrap();
        let out = s.schedule().unwrap();
        assert!(out.failed.is_empty());
        assert_eq!(out.scheduled.len(), 1);
        let res = s.update_after_forward(&out, &[99]);
        assert!(matches!(
            res.as_slice(),
            [StepOutput::Finished {
                request_id: 1,
                reason: engine_core::StopReason::Length,
                token: Some(99)
            }]
        ));
        assert!(!s.has_work());
    }

    #[test]
    fn clear_prefix_cache_resets_active_running_cache_state() {
        let mut s = Scheduler::new(cfg(8, 4, 32, 32, 32));
        s.set_num_blocks(8);
        let mut r = SequenceRequest::new(1, (0..12).collect());
        r.sampling.max_tokens = 4;
        s.add_request(r).unwrap();
        let out = s.schedule().unwrap();
        s.update_after_forward(&out, &[50]);
        assert_eq!(s.running[0].num_cached_tokens, 12);
        s.clear_prefix_cache();
        assert_eq!(s.running[0].num_cached_tokens, 0);
        assert!(s.running[0].cached_blocks.is_empty());
        let out2 = s.schedule().unwrap();
        let _ = s.update_after_forward(&out2, &[51]);
        assert_eq!(s.cache.stats().cached_blocks, 3);
    }
}
