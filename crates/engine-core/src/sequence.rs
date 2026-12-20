//! Per-request state shared by both engines.

use std::sync::Arc;

use crate::config::SamplingParams;

/// Pre-encoded multimodal vision embedding rows belonging to a prompt span.
#[derive(Clone, Debug)]
pub struct ImageEmbeddingSpan {
    /// First token index in `SequenceRequest::prompt_tokens`.
    pub start_token_idx: usize,
    /// Number of expanded rows (`oh * (ow + 1)`).
    pub num_rows: usize,
    pub hidden_size: usize,
    /// Row-major FP32 `[num_rows, hidden_size]`.
    pub data: Arc<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    EosToken,
    StopString,
    Length,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceStatus {
    /// In the waiting queue; nothing computed yet.
    Waiting,
    /// Admitted: has KV blocks and is being prefilled or decoded.
    Running,
    Finished(StopReason),
}

/// A request as seen by the scheduler.
///
/// `prompt_tokens` are the tokens that must be prefilled;
/// `generated_tokens` is what the model produced so far;
/// `num_computed_tokens` is how many of `prompt + generated` already have KV.
#[derive(Clone, Debug)]
pub struct SequenceRequest {
    pub request_id: u64,
    pub prompt_tokens: Vec<u32>,
    /// Original prompt length captured when the request entered the engine
    /// (preserved across `reset_for_recompute` so `max_tokens` never resets).
    pub initial_prompt_len: usize,
    pub generated_tokens: Vec<u32>,
    pub num_computed_tokens: usize,
    pub sampling: SamplingParams,
    pub status: SequenceStatus,
    /// How many prompt tokens were served from the prefix cache.
    pub num_cached_tokens: usize,
    /// Optional pre-encoded vision embedding spans overwriting synthetic prompt tokens.
    pub vision_embeds: Vec<ImageEmbeddingSpan>,
    /// Optional per-prompt-token 3D M-RoPE coordinates `[t, h, w]` (length == original prompt len).
    pub prompt_mrope: Option<Arc<Vec<[u32; 3]>>>,
    /// Rotary cursor offset (`cursor_end - original_prompt_len`) for text tokens after the prompt.
    pub rope_delta: i32,
}

impl SequenceRequest {
    pub fn new(request_id: u64, prompt_tokens: Vec<u32>) -> Self {
        let initial_prompt_len = prompt_tokens.len();
        Self {
            request_id,
            prompt_tokens,
            initial_prompt_len,
            generated_tokens: Vec::new(),
            num_computed_tokens: 0,
            sampling: SamplingParams::default(),
            status: SequenceStatus::Waiting,
            num_cached_tokens: 0,
            vision_embeds: Vec::new(),
            prompt_mrope: None,
            rope_delta: 0,
        }
    }

    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_vision(
        mut self,
        vision_embeds: Vec<ImageEmbeddingSpan>,
        prompt_mrope: Option<Arc<Vec<[u32; 3]>>>,
        rope_delta: i32,
    ) -> Self {
        self.vision_embeds = vision_embeds;
        self.prompt_mrope = prompt_mrope;
        self.rope_delta = rope_delta;
        self
    }

    /// True when this request uses 3D M-RoPE coordinates or a non-zero rotary delta.
    #[inline]
    pub fn has_mrope(&self) -> bool {
        self.prompt_mrope.is_some() || self.rope_delta != 0
    }

    /// 3D M-RoPE coordinate `[t, h, w]` for logical KV cell `cell_idx`.
    #[inline]
    pub fn mrope_at(&self, cell_idx: usize) -> [u32; 3] {
        if let Some(pm) = &self.prompt_mrope {
            if let Some(&pos) = pm.get(cell_idx) {
                return pos;
            }
        }
        let p = (cell_idx as i64 + self.rope_delta as i64).max(0) as u32;
        [p, p, p]
    }

    /// Prompt tokens that still need to be computed.
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prompt_tokens
            .len()
            .saturating_sub(self.num_computed_tokens)
    }

    /// True once the whole prompt has KV and the request is generating.
    pub fn is_decoding(&self) -> bool {
        self.num_computed_tokens >= self.prompt_tokens.len()
    }

    /// Total tokens that have (or will have) KV: prompt + generated.
    pub fn num_tokens(&self) -> usize {
        self.prompt_tokens.len() + self.generated_tokens.len()
    }

    /// Total tokens generated for this request across any RECOMPUTE preemptions.
    pub fn total_generated_tokens(&self) -> usize {
        self.num_tokens().saturating_sub(self.initial_prompt_len)
    }

    /// Tokens that do not have KV yet.
    pub fn num_uncomputed_tokens(&self) -> usize {
        self.num_tokens() - self.num_computed_tokens.min(self.num_tokens())
    }

    pub fn is_finished(&self) -> bool {
        matches!(self.status, SequenceStatus::Finished(_))
    }

    pub fn finish(&mut self, reason: StopReason) {
        self.status = SequenceStatus::Finished(reason);
    }

    /// The token to feed for the next decode step: the last generated token,
    /// or the last prompt token right after prefill.
    pub fn last_token(&self) -> u32 {
        *self
            .generated_tokens
            .last()
            .or_else(|| self.prompt_tokens.last())
            .unwrap_or(&0)
    }

    /// Reset to "waiting, nothing computed" while keeping the generated text
    /// (used by RECOMPUTE preemption: the generated tokens are folded into the
    /// prompt so the sequence resumes without losing progress).
    pub fn reset_for_recompute(&mut self) {
        let generated = std::mem::take(&mut self.generated_tokens);
        self.prompt_tokens.extend(generated);
        self.num_computed_tokens = 0;
        self.num_cached_tokens = 0;
        self.status = SequenceStatus::Waiting;
    }

    /// Maximum tokens this request may generate, considering `max_tokens`
    /// (`0` = unlimited) and the context length.
    pub fn max_generate_tokens(&self, context_len: usize) -> usize {
        let room = context_len.saturating_sub(self.num_tokens());
        if self.sampling.max_tokens == 0 {
            room
        } else {
            room.min(
                self.sampling
                    .max_tokens
                    .saturating_sub(self.total_generated_tokens()),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recompute_keeps_progress() {
        let mut req = SequenceRequest::new(1, vec![1, 2, 3, 4]);
        req.num_computed_tokens = 4;
        req.generated_tokens = vec![9, 8];
        assert!(req.is_decoding());
        assert_eq!(req.remaining_prefill_tokens(), 0);
        assert_eq!(req.total_generated_tokens(), 2);
        req.reset_for_recompute();
        assert_eq!(req.prompt_tokens, vec![1, 2, 3, 4, 9, 8]);
        assert_eq!(req.initial_prompt_len, 4);
        assert_eq!(req.total_generated_tokens(), 2);
        assert_eq!(req.num_computed_tokens, 0);
        assert_eq!(req.remaining_prefill_tokens(), 6);
        assert!(!req.is_decoding());
    }

    #[test]
    fn max_generate_tokens_respects_context() {
        let mut req = SequenceRequest::new(1, vec![1; 10]);
        req.sampling.max_tokens = 50;
        assert_eq!(req.max_generate_tokens(40), 30);
        req.sampling.max_tokens = 0;
        assert_eq!(req.max_generate_tokens(40), 30);
    }
}
