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
            cache: RadixCache::new(config.block_size),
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
        self.decode_prefill_countdown = 0;
    }

    fn release_entry(&mut self, mut e: SequenceEntry) {
        self.release_cached_prefix(&mut e);
        e.blocks.free(&mut self.pool);
    }

    /// Give back the radix references of a sequence (the cached blocks are
    /// still referenced by its own block table).
    fn release_cached_prefix(&mut self, e: &mut SequenceEntry) {
        if e.num_cached_tokens > 0 {
            // the cached prefix may extend into generated tokens
            let mut tokens = e.seq.prompt_tokens.clone();
            tokens.extend_from_slice(&e.seq.generated_tokens);
            let n = e.num_cached_tokens.min(tokens.len());
            let cached = std::mem::take(&mut e.cached_blocks);
            self.cache
                .release_match(&tokens[..n], n, &cached, &mut self.pool);
            e.num_cached_tokens = 0;
        }
    }

    /// RECOMPUTE preemption: release KV, fold generated tokens into the prompt
    /// and put the sequence at the front of the waiting queue.
    fn preempt(&mut self, idx: usize) -> u64 {
        let mut e = self.running.remove(idx);
        self.release_cached_prefix(&mut e);
        e.blocks.free(&mut self.pool);
        let id = e.seq.request_id;
        e.seq.reset_for_recompute();
        self.waiting.push_front(e);
        id
    }

    /// Make sure `running[idx]` has KV capacity for `num_tokens` positions,
    /// preempting lower-priority sequences if needed. Returns false when the
    /// sequence itself had to be preempted (or failed).
    fn ensure_blocks(&mut self, idx: usize, num_tokens: usize, out: &mut SchedulerOutput) -> bool {
        let bs = self.config.block_size;
        loop {
            let (entry, pool) = (&mut self.running[idx], &mut self.pool);
            match entry.blocks.ensure_capacity(pool, num_tokens, bs) {
                Ok(_) => return true,
                Err(_) => {
                    if self.running.len() == 1 {
                        // Nothing left to preempt: this sequence alone does not fit.
                        let id = self.running[idx].seq.request_id;
                        self.fail_running(idx, format!("sequence needs {num_tokens} tokens of KV, more than the pool holds"));
                        out.failed
                            .push((id, "kv pool too small for the request".into()));
                        return false;
                    }
                    let victim = self.running.len() - 1;
                    let id = self.preempt(victim);
                    self.metrics.preemptions += 1;
                    out.preempted.push(id);
                    if victim == idx {
                        return false;
                    }
                }
            }
        }
    }

    fn fail_running(&mut self, idx: usize, _why: String) {
        let e = self.running.remove(idx);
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
        let mut slots = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        if is_decode {
            ids.push(e.seq.last_token());
            positions.push(start as u32);
            slots.push(e.blocks.slot_of(start, bs)?);
        } else {
            for p in start..start + n {
                ids.push(e.seq.prompt_tokens[p]);
                positions.push(p as u32);
                slots.push(e.blocks.slot_of(p, bs)?);
            }
        }
        let seq_len = (start + n) as i32;
        out.input_ids.extend_from_slice(&ids);
        out.positions.extend_from_slice(&positions);
        out.slot_mapping.extend_from_slice(&slots);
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

    /// Admit `waiting` front into `running` (with prefix caching) and schedule
    /// its first chunk. Returns false when it could not be admitted.
    #[allow(clippy::type_complexity)]
    fn admit_front(
        &mut self,
        total: &mut usize,
        prefill: &mut usize,
        chunk_cap: usize,
        out: &mut SchedulerOutput,
        prefix_validator: &mut Option<&mut dyn FnMut(u64, &[u32]) -> Result<bool>>,
    ) -> Result<bool> {
        let bs = self.config.block_size;
        let Some(mut e) = self.waiting.pop_front() else {
            return Ok(false);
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
            return Ok(false);
        }
        let mut remaining = e.seq.remaining_prefill_tokens().max(1);
        let mut n = remaining.min(chunk_cap).min(*prefill).min(*total).max(1);
        let mut needed = (matched + n).div_ceil(bs).saturating_sub(e.blocks.len());
        if self.pool.num_free_blocks() < needed + self.watermark_blocks {
            // cold cached prefixes give way before the request waits: nothing
            // else may run to evict them
            let short = needed + self.watermark_blocks - self.pool.num_free_blocks();
            self.cache.evict(short, &mut self.pool);
        }
        if self.pool.num_free_blocks() < needed + self.watermark_blocks {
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
            self.waiting.push_front(e);
            return Ok(false);
        }
        // When SWA ring KV caches are active, verify/restore the tail-window
        // snapshot for the matched prefix. Fail-closed to matched = 0 when no
        // matching snapshot is available so SWA layers stay exact.
        if matched > 0 {
            if let Some(validate) = prefix_validator.as_deref_mut() {
                if !validate(e.seq.request_id, &e.seq.prompt_tokens[..matched])? {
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
                    matched = 0;
                    remaining = e.seq.remaining_prefill_tokens().max(1);
                    n = remaining.min(chunk_cap).min(*prefill).min(*total).max(1);
                    needed = n.div_ceil(bs);
                    if self.pool.num_free_blocks() < needed + self.watermark_blocks {
                        let short = needed + self.watermark_blocks - self.pool.num_free_blocks();
                        self.cache.evict(short, &mut self.pool);
                    }
                    if self.pool.num_free_blocks() < needed + self.watermark_blocks {
                        self.waiting.push_front(e);
                        return Ok(false);
                    }
                }
            }
        }
        self.running.push(e);
        let idx = self.running.len() - 1;
        self.metrics.admitted += 1;
        self.metrics.cache_hit_tokens += matched as u64;
        self.ensure_blocks(idx, matched + n, out);
        if idx >= self.running.len() || self.running[idx].seq.is_finished() {
            return Ok(false);
        }
        let n = n.min(*prefill).min(*total).max(1);
        *total -= n;
        *prefill -= n;
        self.push_chunk(idx, n, false, out)?;
        Ok(true)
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
        let pool_cap_tokens = self.pool.num_blocks() * self.config.block_size;
        let mut idx = 0;
        while idx < self.running.len() {
            if total == 0 {
                break;
            }
            let is_decoding =
                self.running[idx].seq.is_decoding() && !self.running[idx].seq.is_finished();
            if is_decoding {
                let req_id = self.running[idx].seq.request_id;
                let start = self.running[idx].seq.num_computed_tokens;
                let max_tok = self.running[idx].seq.sampling.max_tokens;
                let gen_so_far = self.running[idx].seq.generated_tokens.len();
                let rem_max = if max_tok > 0 {
                    max_tok.saturating_sub(gen_so_far)
                } else {
                    usize::MAX
                };
                let rem_ctx = self.config.context_len.saturating_sub(start);
                let draft_slice: &[u32] = drafts.get(&req_id).map(|v| v.as_slice()).unwrap_or(&[]);
                let max_drafts = draft_slice
                    .len()
                    .min(rem_max.saturating_sub(1))
                    .min(rem_ctx.saturating_sub(1))
                    .min(pool_cap_tokens.saturating_sub(start + 1))
                    .min(total.saturating_sub(1));
                let n_tok = 1 + max_drafts;
                let need = start + n_tok;
                if self.ensure_blocks(idx, need, &mut out) {
                    self.push_decode_verify(idx, &draft_slice[..max_drafts], &mut out)?;
                    total -= n_tok;
                    self.metrics.decode_tokens += n_tok as u64;
                }
            }
            idx += 1;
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
        // < max_prefill_tokens`), balance the prefill chunk budget evenly across all
        // concurrent prefilling/waiting requests so one prompt doesn't finish early
        // and throttle the remaining prompts down to `decode_prefill_tokens` per step.
        let pure_prefill = out.scheduled.is_empty();
        let balance_prefills = pure_prefill
            && self.config.decode_prefill_tokens > 0
            && self.config.decode_prefill_tokens < self.config.max_prefill_tokens;
        let mut rem_prefill_seqs = if balance_prefills {
            let running_pre = self
                .running
                .iter()
                .filter(|e| !e.seq.is_finished() && e.seq.remaining_prefill_tokens() > 0)
                .count();
            let waiting_room = self.config.max_num_seqs.saturating_sub(self.running.len());
            running_pre + self.waiting.len().min(waiting_room)
        } else {
            0
        };

        // Phase 2: continue prefill of running sequences with the leftover budget.
        let mut idx = 0;
        while idx < self.running.len() {
            if total == 0 || prefill == 0 {
                break;
            }
            let remaining = self.running[idx].seq.remaining_prefill_tokens();
            if remaining > 0 && !self.running[idx].seq.is_finished() {
                let cap = if rem_prefill_seqs >= 2 {
                    self.config
                        .per_request_chunk_cap
                        .min(prefill.div_ceil(rem_prefill_seqs))
                } else {
                    self.config.per_request_chunk_cap
                };
                let n = remaining.min(cap).min(prefill).min(total);
                if self.ensure_blocks(idx, self.running[idx].seq.num_computed_tokens + n, &mut out)
                {
                    self.push_chunk(idx, n, false, &mut out)?;
                    total -= n;
                    prefill -= n;
                    self.metrics.prefill_tokens += n as u64;
                }
                rem_prefill_seqs = rem_prefill_seqs.saturating_sub(1);
            }
            idx += 1;
        }

        // Phase 3: admit waiting requests while there is budget and room.
        while total > 0 && prefill > 0 && self.running.len() < self.config.max_num_seqs {
            let cap = if rem_prefill_seqs >= 2 {
                self.config
                    .per_request_chunk_cap
                    .min(prefill.div_ceil(rem_prefill_seqs))
            } else {
                self.config.per_request_chunk_cap
            };
            if !self.admit_front(
                &mut total,
                &mut prefill,
                cap,
                &mut out,
                &mut prefix_validator,
            )? {
                break;
            }
            rem_prefill_seqs = rem_prefill_seqs.saturating_sub(1);
        }

        if out.input_ids.is_empty() {
            return Ok(out);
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
        for (row, s) in out.scheduled.iter().enumerate() {
            let Some(e) = self.running.get_mut(s.running_index) else {
                continue;
            };
            if !s.emits {
                e.seq.num_computed_tokens += s.num_new_tokens;
                continue;
            }
            let toks: &[u32] = committed.get(row).map(|v| v.as_slice()).unwrap_or(&[]);
            if s.is_decode && !s.spec_drafts.is_empty() {
                let m = toks.len().clamp(1, s.num_new_tokens);
                e.seq.num_computed_tokens += m;
            } else {
                e.seq.num_computed_tokens += s.num_new_tokens;
            }
            for &token in toks {
                e.seq.generated_tokens.push(token);
                let hit_eos = self.eos_token_id == Some(token) && !e.seq.sampling.ignore_eos;
                let hit_max = e.seq.sampling.max_tokens > 0
                    && e.seq.generated_tokens.len() >= e.seq.sampling.max_tokens;
                let hit_ctx = e.seq.num_tokens() >= context_len;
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
        }
        // Publish freshly filled blocks to the prefix cache so that other
        // requests can share them while this one is still running.
        for i in 0..self.running.len() {
            let mut e = std::mem::replace(
                &mut self.running[i],
                SequenceEntry::new(SequenceRequest::new(0, vec![0])),
            );
            self.cache_filled_blocks(&mut e);
            self.running[i] = e;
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

    /// Insert the sequence's full blocks that are not cached yet and lock them.
    fn cache_filled_blocks(&mut self, e: &mut SequenceEntry) {
        if self.recurrent || self.disable_prefix_cache {
            return;
        }
        let bs = self.config.block_size;
        let full = e.seq.num_computed_tokens / bs;
        let cached = e.num_cached_tokens / bs;
        if full <= cached || e.blocks.len() < full || e.seq.is_finished() {
            return;
        }
        let mut tokens = e.seq.prompt_tokens.clone();
        tokens.extend_from_slice(&e.seq.generated_tokens);
        if tokens.len() < full * bs {
            return;
        }
        self.cache.insert(
            &tokens[..full * bs],
            &e.blocks.blocks[..full],
            &mut self.pool,
        );
        self.cache.lock_prefix(&tokens[..full * bs], cached * bs);
        let new_blocks = e.blocks.blocks[cached..full].to_vec();
        e.cached_blocks.extend_from_slice(&new_blocks);
        e.num_cached_tokens = full * bs;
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
        {
            let mut tokens = e.seq.prompt_tokens.clone();
            tokens.extend_from_slice(&e.seq.generated_tokens);
            if tokens.len() >= full_blocks * bs && e.blocks.len() >= full_blocks {
                self.cache.insert(
                    &tokens[..full_blocks * bs],
                    &e.blocks.blocks[..full_blocks],
                    &mut self.pool,
                );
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
}
