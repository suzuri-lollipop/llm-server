//! Low-Latency Engine (Engine A).
//!
//! Optimized for a single sequence: a minimal synchronous loop, no scheduler
//! queue, whole-prompt prefill in (large) chunks, and n-gram speculative
//! decoding ("prompt lookup") that verifies several draft tokens per forward.
//! It still uses paged KV blocks and the radix prefix cache, so multi-turn
//! conversations skip recomputing earlier turns.

use std::sync::Arc;

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, ForwardContext, KernelDispatchProfile, Result,
    SequenceRequest, StopReason,
};
use kv_cache::{BlockPool, KvBlockTable, RadixCache};

use crate::SuffixDrafter;

#[derive(Debug, Clone, Default)]
pub struct LowLatencyStats {
    pub steps: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub draft_tokens: u64,
    pub accepted_draft_tokens: u64,
    pub cache_hit_tokens: u64,
}

/// Per-sequence KV state owned by the engine between calls.
#[derive(Default)]
pub struct SequenceState {
    pub blocks: KvBlockTable,
    cached_blocks: Vec<i32>,
    num_cached_tokens: usize,
    suffix_drafter: SuffixDrafter,
}

impl SequenceState {
    pub fn reset(&mut self, pool: &mut BlockPool, cache: &mut RadixCache, tokens: &[u32]) {
        if self.num_cached_tokens > 0 {
            cache.release_match(
                &tokens[..self.num_cached_tokens],
                self.num_cached_tokens,
                &self.cached_blocks,
                pool,
            );
        }
        self.blocks.free(pool);
        self.cached_blocks.clear();
        self.num_cached_tokens = 0;
        self.suffix_drafter.clear();
    }
}

pub struct LowLatencyEngine {
    config: EngineConfig,
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
    pool: BlockPool,
    cache: RadixCache,
    pub stats: LowLatencyStats,
    /// Longest n-gram used by the speculative decoder (0 disables drafting).
    pub spec_ngram: usize,
    pub spec_max_drafts: usize,
    /// Token that ends generation in `generate` (from the tokenizer).
    pub eos_token_id: Option<u32>,
    /// Logits of the most recent step (`[1, vocab]`), for verification.
    pub last_logits: Option<engine_core::TensorHandle>,
}

impl LowLatencyEngine {
    /// Build the engine and allocate the paged KV cache on the backend.
    pub fn new(
        config: EngineConfig,
        model: Arc<dyn CausalLM>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Result<Self> {
        config.scheduler.validate()?;
        let kv_dtype = engine_core::KvDtype::parse(&config.kv_cache_dtype)?;
        backend.set_kv_cache_dtype(kv_dtype)?;
        Self::allocate_model_kv_caches(&config, model.as_ref(), backend.as_ref())?;
        let (blocks, bs) = (config.scheduler.num_kv_blocks, config.scheduler.block_size);
        let spec_ngram = if models::model_is_recurrent(model.as_ref()) {
            0
        } else {
            3
        };
        Ok(Self {
            config,
            model,
            backend,
            pool: BlockPool::new(blocks),
            cache: RadixCache::new(bs),
            stats: LowLatencyStats::default(),
            spec_ngram,
            spec_max_drafts: 4,
            eos_token_id: None,
            last_logits: None,
        })
    }

    fn allocate_model_kv_caches(
        config: &EngineConfig,
        model: &dyn CausalLM,
        backend: &dyn ComputeBackend,
    ) -> Result<()> {
        let max_chunk = config
            .scheduler
            .max_num_batched_tokens
            .min(config.scheduler.context_len.max(1));
        let _ = crate::allocate_model_kv_caches(config, model, backend, max_chunk)?;
        Ok(())
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.backend
    }

    pub fn model(&self) -> &Arc<dyn CausalLM> {
        &self.model
    }

    /// Hot-swap the model; KV pages and prefix cache are kept compatible only
    /// when the architecture is unchanged, so the cache is dropped.
    pub fn swap_model(&mut self, model: Arc<dyn CausalLM>) -> Result<()> {
        if model.num_layers() != self.model.num_layers()
            || model.head_dim() != self.model.head_dim()
            || model.num_kv_heads() != self.model.num_kv_heads()
        {
            Self::allocate_model_kv_caches(&self.config, model.as_ref(), self.backend.as_ref())?;
        } else {
            model.allocate_aux_kv_caches(
                self.backend.as_ref(),
                self.config.scheduler.num_kv_blocks,
                self.config.scheduler.block_size,
            )?;
        }
        self.cache.reset(&mut self.pool);
        if models::model_is_recurrent(model.as_ref()) {
            self.spec_ngram = 0;
        } else if self.spec_ngram == 0 {
            self.spec_ngram = 3;
        }
        self.last_logits = None;
        self.model = model;
        Ok(())
    }

    fn full_tokens(req: &SequenceRequest) -> Vec<u32> {
        let mut t = req.prompt_tokens.clone();
        t.extend_from_slice(&req.generated_tokens);
        t
    }

    /// Look up the prompt in the prefix cache and bind `state` to it.
    pub fn start_sequence(
        &mut self,
        req: &mut SequenceRequest,
        state: &mut SequenceState,
    ) -> Result<()> {
        if !req.vision_embeds.is_empty() || req.has_mrope() {
            return Err(engine_core::EngineError::InvalidArgument(
                "LowLatencyEngine does not support multimodal vision/M-RoPE inputs; use HighThroughputEngine".into(),
            ));
        }
        let tokens = Self::full_tokens(req);
        state.reset(&mut self.pool, &mut self.cache, &tokens);
        let skip_prefix = models::model_is_recurrent(self.model.as_ref())
            || models::model_has_swa_layers(self.model.as_ref());
        let match_len = req.prompt_tokens.len().saturating_sub(1);
        let (matched, cached) = if skip_prefix {
            (0, Vec::new())
        } else {
            self.cache
                .prefix_match(&req.prompt_tokens[..match_len], &mut self.pool)
        };
        state.blocks = KvBlockTable::from_blocks(cached.clone());
        state.cached_blocks = cached;
        state.num_cached_tokens = matched;
        req.num_computed_tokens = matched;
        req.num_cached_tokens = matched;
        self.stats.cache_hit_tokens += matched as u64;
        Ok(())
    }

    /// Release the KV of a finished sequence and cache its full blocks.
    pub fn finish_sequence(&mut self, req: &SequenceRequest, state: &mut SequenceState) {
        let bs = self.config.scheduler.block_size;
        let tokens = Self::full_tokens(req);
        let full = req.num_computed_tokens.min(tokens.len()) / bs;
        let skip_prefix = models::model_is_recurrent(self.model.as_ref())
            || models::model_has_swa_layers(self.model.as_ref());
        if !skip_prefix && full > 0 && state.blocks.len() >= full {
            self.cache.insert(
                &tokens[..full * bs],
                &state.blocks.blocks[..full],
                &mut self.pool,
            );
        }
        // the node locks cover the prefix that is now (also) cached by insert
        state.reset(&mut self.pool, &mut self.cache, &tokens);
        if self.pool.num_free_blocks() < 2 {
            self.cache.evict(8, &mut self.pool);
        }
        self.backend.reset_recurrent_state(req.request_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn context<'a>(
        &'a self,
        _ids: &'a [u32],
        _positions: &'a [u32],
        slots: &'a [i32],
        cu: &'a [i32],
        seq_lens: &'a [i32],
        tables: &'a [i32],
        max_blocks: usize,
        profile: KernelDispatchProfile,
        seq_ids: &'a [u64],
        history: &'a [Vec<u32>],
    ) -> ForwardContext<'a> {
        ForwardContext {
            profile,
            cu_seqlens_q: cu,
            slot_mapping: slots,
            seq_lens,
            block_tables: tables,
            max_blocks_per_seq: max_blocks,
            max_seq_len: seq_lens.iter().copied().max().unwrap_or(0) as usize,
            block_size: self.config.scheduler.block_size,
            backend: self.backend.as_ref(),
            seq_ids,
            history,
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        }
    }

    /// Ensure the block table can hold `n` positions.
    fn ensure_blocks(&mut self, state: &mut SequenceState, n: usize) -> Result<()> {
        let bs = self.config.scheduler.block_size;
        if state.blocks.ensure_capacity(&mut self.pool, n, bs).is_err() {
            // make room by evicting cold prefixes, then retry
            self.cache
                .evict(self.config.scheduler.num_kv_blocks, &mut self.pool);
            state.blocks.ensure_capacity(&mut self.pool, n, bs)?;
        }
        Ok(())
    }

    /// One synchronous step for a single sequence (the plan's `step_single`):
    /// prefill the remaining prompt (bounded by `max_num_batched_tokens`) or
    /// decode one token. Returns the sampled token when the prompt is complete.
    pub fn step_single(
        &mut self,
        req: &mut SequenceRequest,
        state: &mut SequenceState,
    ) -> Result<u32> {
        if req.prompt_tokens.is_empty() {
            return Err(engine_core::EngineError::InvalidArgument(
                "step_single: empty prompt".into(),
            ));
        }
        if !req.vision_embeds.is_empty() || req.has_mrope() {
            return Err(engine_core::EngineError::InvalidArgument(
                "LowLatencyEngine does not support multimodal vision/M-RoPE inputs; use HighThroughputEngine".into(),
            ));
        }
        let bs = self.config.scheduler.block_size;
        let was_prefill = !req.is_decoding();
        let (input_ids, positions): (Vec<u32>, Vec<u32>) = if was_prefill {
            let start = req.num_computed_tokens;
            let end =
                (start + self.config.scheduler.max_num_batched_tokens).min(req.prompt_tokens.len());
            (
                req.prompt_tokens[start..end].to_vec(),
                (start as u32..end as u32).collect(),
            )
        } else {
            (vec![req.last_token()], vec![req.num_computed_tokens as u32])
        };
        let n = input_ids.len();
        let will_emit = !was_prefill || req.num_computed_tokens + n >= req.prompt_tokens.len();
        // tokens before this batch (PLE n-gram lookups): prompt + generated so far
        let mut history: Vec<u32> = req.prompt_tokens.clone();
        history.extend_from_slice(&req.generated_tokens);
        history.truncate(req.num_computed_tokens);
        self.ensure_blocks(state, req.num_computed_tokens + n)?;
        let slots: Vec<i32> = positions
            .iter()
            .map(|&p| state.blocks.slot_of(p as usize, bs).unwrap())
            .collect();
        let tables = state.blocks.blocks.clone();
        let cu = [0i32, n as i32];
        let seq_lens = [(req.num_computed_tokens + n) as i32];
        let mut ctx = self.context(
            &input_ids,
            &positions,
            &slots,
            &cu,
            &seq_lens,
            &tables,
            tables.len(),
            KernelDispatchProfile::LowLatencySingle,
            std::slice::from_ref(&req.request_id),
            std::slice::from_ref(&history),
        );
        let empty_rows: [u32; 0] = [];
        if !will_emit {
            ctx.logit_rows = Some(&empty_rows);
        }
        struct StepEndGuard<'a>(&'a dyn ComputeBackend, bool);
        impl Drop for StepEndGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.end_step();
                }
            }
        }
        self.backend.begin_step(req.request_id, &input_ids);
        let mut step_guard = StepEndGuard(self.backend.as_ref(), true);
        let logits = self.model.forward(&input_ids, &positions, &ctx)?;
        self.last_logits = Some(logits.clone());
        step_guard.1 = false;
        self.backend.end_step()?;
        let next = if will_emit {
            let mut sp = req.sampling.clone();
            if !sp.is_greedy() && sp.top_k != 1 {
                if let Some(seed) = sp.seed {
                    let emit_pos = *positions.last().unwrap_or(&0) as u64;
                    sp.seed = Some(crate::high_throughput::mix_seed(seed, emit_pos));
                }
            }
            let params = [sp];
            let tokens = self.backend.sample_next_tokens(&logits, 1, &params)?;
            let tok = tokens[0];
            req.generated_tokens.push(tok);
            tok
        } else {
            0
        };
        req.num_computed_tokens += n;
        if was_prefill {
            self.stats.prefill_tokens += n as u64;
        } else {
            self.stats.decode_tokens += 1;
        }
        self.stats.steps += 1;
        if req.is_decoding() {
            // publish full blocks while running (multi-turn sharing)
            let mut tokens = req.prompt_tokens.clone();
            tokens.extend_from_slice(&req.generated_tokens);
            let full = req.num_computed_tokens.min(tokens.len()) / bs;
            if full > state.num_cached_tokens / bs && state.blocks.len() >= full {
                self.cache.insert(
                    &tokens[..full * bs],
                    &state.blocks.blocks[..full],
                    &mut self.pool,
                );
                self.cache
                    .lock_prefix(&tokens[..full * bs], state.num_cached_tokens);
                state
                    .cached_blocks
                    .extend_from_slice(&state.blocks.blocks[state.num_cached_tokens / bs..full]);
                state.num_cached_tokens = full * bs;
            }
        }
        Ok(next)
    }

    /// Run the prompt and generate until EOS / `max_tokens` / context.
    /// Greedy (optionally n-gram drafted) generation for one request. The
    /// request's recurrent state is dropped when generation ends.
    pub fn generate(
        &mut self,
        req: &mut SequenceRequest,
        state: &mut SequenceState,
        on_token: impl FnMut(u32, &SequenceRequest),
    ) -> Result<StopReason> {
        struct RecurrentResetGuard(Arc<dyn ComputeBackend>, u64);
        impl Drop for RecurrentResetGuard {
            fn drop(&mut self) {
                self.0.reset_recurrent_state(self.1);
            }
        }
        let _reset_guard = RecurrentResetGuard(Arc::clone(&self.backend), req.request_id);
        self.generate_inner(req, state, on_token)
    }

    fn generate_inner(
        &mut self,
        req: &mut SequenceRequest,
        state: &mut SequenceState,
        mut on_token: impl FnMut(u32, &SequenceRequest),
    ) -> Result<StopReason> {
        let eos = self.eos_token_id;
        let ctx_len = self.config.scheduler.context_len;
        if req.num_tokens() >= ctx_len {
            req.finish(StopReason::Length);
            return Ok(StopReason::Length);
        }
        let ctx_room = ctx_len - req.num_tokens();
        let max_new = if req.sampling.max_tokens == 0 {
            ctx_room
        } else {
            ctx_room.min(
                req.sampling
                    .max_tokens
                    .saturating_sub(req.total_generated_tokens()),
            )
        };
        if max_new == 0 {
            req.finish(StopReason::Length);
            return Ok(StopReason::Length);
        }
        let pool_cap = self.pool.num_blocks() * self.config.scheduler.block_size;
        let mut generated = 0usize;
        loop {
            let was_decoding = req.is_decoding();
            let allow_ngram = (req.sampling.is_greedy() || req.sampling.top_k == 1)
                && self.spec_ngram > 0
                && was_decoding;
            let token = if allow_ngram {
                let p0 = req.num_computed_tokens;
                let draft_cap = self
                    .spec_max_drafts
                    .min(ctx_len.saturating_sub(p0 + 1))
                    .min(pool_cap.saturating_sub(p0 + 1))
                    .min(max_new.saturating_sub(generated + 1));
                let drafts = if draft_cap > 0 {
                    if self.spec_ngram >= 3 {
                        state
                            .suffix_drafter
                            .sync_tokens(&req.prompt_tokens, &req.generated_tokens);
                        state
                            .suffix_drafter
                            .draft(&[], 3, draft_cap)
                            .map(|(toks, _)| toks)
                            .unwrap_or_else(|| self.propose_short_ngram(req, draft_cap, 2))
                    } else {
                        self.propose_drafts(req, draft_cap)
                    }
                } else {
                    Vec::new()
                };
                if drafts.is_empty() {
                    self.step_single(req, state)?
                } else {
                    let (accepted, bonus) = self.step_single_speculative(req, state, &drafts)?;
                    self.stats.draft_tokens += drafts.len() as u64;
                    self.stats.accepted_draft_tokens += accepted as u64;
                    // Speculative decoding must match greedy exactly: evaluate
                    // stopping uniformly over `drafts[..accepted]` + `bonus`.
                    let eos_stop = (0..=accepted).find(|&k| {
                        let t = if k < accepted { drafts[k] } else { bonus };
                        Some(t) == eos && !req.sampling.ignore_eos
                    });
                    let len_stop =
                        (generated + accepted + 1 >= max_new).then_some(max_new - generated - 1);
                    let stop_k = match (eos_stop, len_stop) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    if let Some(k) = stop_k {
                        let drop_cnt = accepted - k;
                        req.generated_tokens
                            .truncate(req.generated_tokens.len() - drop_cnt);
                        req.num_computed_tokens -= drop_cnt;
                        for t in drafts
                            .iter()
                            .copied()
                            .take(accepted)
                            .chain(std::iter::once(bonus))
                            .take(k + 1)
                        {
                            on_token(t, req);
                        }
                        let last_t = if k < accepted { drafts[k] } else { bonus };
                        let reason = if Some(last_t) == eos && !req.sampling.ignore_eos {
                            StopReason::EosToken
                        } else {
                            StopReason::Length
                        };
                        req.finish(reason);
                        return Ok(reason);
                    }
                    generated += accepted;
                    for t in &drafts[..accepted] {
                        on_token(*t, req);
                    }
                    bonus
                }
            } else {
                self.step_single(req, state)?
            };
            if !was_decoding && !req.is_decoding() {
                // Intermediate prefill chunk completed; continue prefilling before emitting tokens.
                continue;
            }
            on_token(token, req);
            generated += 1;
            if eos == Some(token) && !req.sampling.ignore_eos {
                req.finish(StopReason::EosToken);
                return Ok(StopReason::EosToken);
            }
            if generated >= max_new || req.num_tokens() >= ctx_len {
                req.finish(StopReason::Length);
                return Ok(StopReason::Length);
            }
        }
    }

    /// N-gram "prompt lookup" drafting: the longest suffix of the context
    /// that occurred earlier proposes the tokens that followed it.
    pub fn propose_drafts(&self, req: &SequenceRequest, max_drafts: usize) -> Vec<u32> {
        self.propose_ngram_window(req, max_drafts, self.spec_ngram, usize::MAX)
    }

    fn propose_short_ngram(
        &self,
        req: &SequenceRequest,
        max_drafts: usize,
        max_n: usize,
    ) -> Vec<u32> {
        // Bounded recent window keeps 1-/2-gram fallback O(1) even on 262K contexts.
        const SHORT_NGRAM_WINDOW: usize = 4096;
        self.propose_ngram_window(req, max_drafts, max_n, SHORT_NGRAM_WINDOW)
    }

    fn propose_ngram_window(
        &self,
        req: &SequenceRequest,
        max_drafts: usize,
        max_n: usize,
        max_lookback: usize,
    ) -> Vec<u32> {
        let plen = req.prompt_tokens.len();
        let total = plen + req.generated_tokens.len();
        let n_max = max_n.min(total.saturating_sub(1));
        if n_max == 0 || max_drafts == 0 {
            return Vec::new();
        }
        let tok_at = |i: usize| -> u32 {
            if i < plen {
                req.prompt_tokens[i]
            } else {
                req.generated_tokens[i - plen]
            }
        };
        let min_i = total.saturating_sub(max_lookback);
        for n in (1..=n_max).rev() {
            let suf_start = total - n;
            let hi = total - n - 1;
            if min_i > hi {
                continue;
            }
            // Scan backwards so the first match is automatically the most recent occurrence.
            for i in (min_i..=hi).rev() {
                if (0..n).all(|k| tok_at(i + k) == tok_at(suf_start + k)) {
                    let mut drafts = Vec::with_capacity(max_drafts.min(total - (i + n)));
                    let mut j = i + n;
                    while drafts.len() < max_drafts && j < total {
                        drafts.push(tok_at(j));
                        j += 1;
                    }
                    return drafts;
                }
            }
        }
        Vec::new()
    }

    /// Verify `drafts` in one forward (the drafted tokens are separate
    /// single-token segments sharing the sequence's block table). Returns the
    /// number of accepted drafts and the first token after them.
    pub fn step_single_speculative(
        &mut self,
        req: &mut SequenceRequest,
        state: &mut SequenceState,
        drafts: &[u32],
    ) -> Result<(usize, u32)> {
        if drafts.is_empty() {
            return Ok((0, self.step_single(req, state)?));
        }
        let bs = self.config.scheduler.block_size;
        let p0 = req.num_computed_tokens;
        let mut input_ids = vec![req.last_token()];
        input_ids.extend_from_slice(drafts);
        let n = input_ids.len();
        self.ensure_blocks(state, p0 + n)?;
        let positions: Vec<u32> = (p0 as u32..(p0 + n) as u32).collect();
        let slots: Vec<i32> = positions
            .iter()
            .map(|&p| state.blocks.slot_of(p as usize, bs).unwrap())
            .collect();
        let tables = state.blocks.blocks.clone();
        // Committed tokens prior to p0 (for Engram / PLE n-gram hashing).
        let plen = req.prompt_tokens.len();
        let h_start = p0.saturating_sub(16);
        let mut hist = Vec::with_capacity(p0 - h_start);
        for p in h_start..p0 {
            if p < plen {
                hist.push(req.prompt_tokens[p]);
            } else if let Some(&tok) = req.generated_tokens.get(p - plen) {
                hist.push(tok);
            }
        }
        let cu_single = [0i32, n as i32];
        let seq_lens_single = [(p0 + n) as i32];
        let all_rows: Vec<u32> = (0..n as u32).collect();
        let ctx_single = self.context(
            &input_ids,
            &positions,
            &slots,
            &cu_single,
            &seq_lens_single,
            &tables,
            tables.len(),
            KernelDispatchProfile::LowLatencySingle,
            std::slice::from_ref(&req.request_id),
            std::slice::from_ref(&hist),
        );
        let logits = match self
            .model
            .forward_export(&input_ids, &positions, &ctx_single, &all_rows)
        {
            Ok(exp) => exp.logits,
            Err(engine_core::EngineError::UnsupportedArchitecture(_)) => {
                // Stateless models that do not implement `forward_export` fall back
                // to `n` single-token causal segments sharing the same block table.
                let cu: Vec<i32> = (0..=n as i32).collect();
                let seq_lens: Vec<i32> = (1..=n).map(|j| (p0 + j) as i32).collect();
                let mut flat_tables = Vec::with_capacity(n * tables.len());
                for _ in 0..n {
                    flat_tables.extend_from_slice(&tables);
                }
                let seq_ids = vec![req.request_id; n];
                let mut histories = Vec::with_capacity(n);
                for j in 0..n {
                    let mut h = hist.clone();
                    h.extend_from_slice(&input_ids[..j]);
                    histories.push(h);
                }
                let ctx = self.context(
                    &input_ids,
                    &positions,
                    &slots,
                    &cu,
                    &seq_lens,
                    &flat_tables,
                    tables.len(),
                    KernelDispatchProfile::LowLatencySingle,
                    &seq_ids,
                    &histories,
                );
                self.model.forward(&input_ids, &positions, &ctx)?
            }
            Err(e) => return Err(e),
        };
        self.last_logits = Some(logits.clone());
        let greedy = self.backend.argmax(&logits)?;
        let mut accepted = 0usize;
        while accepted < drafts.len() && drafts[accepted] == greedy[accepted] {
            accepted += 1;
        }
        let bonus = greedy[accepted];
        req.num_computed_tokens += 1 + accepted;
        req.generated_tokens.extend_from_slice(&drafts[..accepted]);
        req.generated_tokens.push(bonus);
        self.stats.steps += 1;
        self.stats.decode_tokens += 1;
        Ok((accepted, bonus))
    }
}
