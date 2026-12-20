//! Model interface and capability traits (design principle 3).
//!
//! `CausalLM` is the *only* mandatory trait. Everything else - vision, MoE,
//! recurrent state, multi-token prediction - is an optional trait that a model
//! implements on top, so new capabilities never widen the base signature.

use crate::backend::{ComputeBackend, ForwardContext, SparseSelectionDevice};
use crate::config::ModelConfig;
use crate::tensor::TensorHandle;
use crate::Result;

/// Minimal causal language model.
pub trait CausalLM: Send + Sync {
    /// Architecture name as registered in the [`crate::ModelRegistry`].
    fn architecture(&self) -> &str;

    fn config(&self) -> &ModelConfig;

    /// Run one forward step.
    ///
    /// `input_ids[t]` is the token at `positions[t]`; all tokens of all
    /// sequences are flattened. Returns the last-position logits of every
    /// sequence that produced a token this step, `[num_seqs, vocab]`.
    fn forward(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
    ) -> Result<TensorHandle>;

    /// Token embeddings `[num_tokens, hidden]` (also used by speculative
    /// decoders and by vision models that merge into the token stream).
    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle>;

    /// Prefix under which the backend stores this layer's KV pages, e.g.
    /// `model.layers.0.self_attn`. Engines call `allocate_kv_cache` with it.
    fn kv_cache_layer_prefix(&self, layer: usize) -> String;

    /// Whether layer `layer` has a paged KV cache (attention layers); models
    /// with linear-attention layers return false for those, so no cache is
    /// allocated for them.
    fn layer_needs_kv_cache(&self, _layer: usize) -> bool {
        true
    }

    /// True when the model keeps recurrent state (DeltaNet / SSM / PLE conv)
    /// that cannot be arbitrarily resumed from a paged KV prefix cache.
    fn has_recurrent_state(&self) -> bool {
        (0..self.num_layers()).any(|l| !self.layer_needs_kv_cache(l))
    }

    /// Sliding-window capacity (in tokens) for layer `layer`, or `0` when the
    /// layer retains full context. Backends use this to size SWA layers as
    /// compact per-sequence ring buffers instead of full-context page pools.
    fn layer_kv_window(&self, _layer: usize) -> usize {
        0
    }

    /// Pre-allocate any auxiliary paged KV caches required by the model (such as
    /// Hy4 sparse-attention indexer pools) alongside the main attention KV cache.
    fn allocate_aux_kv_caches(
        &self,
        _backend: &dyn ComputeBackend,
        _num_blocks: usize,
        _block_size: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn num_layers(&self) -> usize {
        self.config().num_layers
    }

    fn num_kv_heads(&self) -> usize {
        self.config().num_kv_heads()
    }

    fn head_dim(&self) -> usize {
        self.config().head_dim()
    }

    /// View as [`SupportsMoE`] when this model routes through MoE experts.
    fn as_moe(&self) -> Option<&dyn SupportsMoE> {
        None
    }

    /// True when the model implements [`CausalLM::forward_export`] for
    /// multi-token speculative verification (e.g. `deepseek41`, `hy4flash`, `qwen4`).
    fn supports_export_forward(&self) -> bool {
        false
    }

    /// True when the model has a checkpoint-native DFly2/DSpark block speculative drafter loaded.
    fn supports_dfly2(&self, _backend: &dyn ComputeBackend) -> bool {
        false
    }

    /// Maximum number of draft tokens per DFly2 block (0 if unsupported).
    fn dfly2_max_draft_tokens(&self) -> usize {
        0
    }

    /// Extra KV cache layer prefixes beyond `0..num_layers()` that engines must
    /// allocate when present (e.g., Qwen4's in-file MTP block `blk.40`).
    fn extra_kv_cache_layers(&self, _backend: &dyn ComputeBackend) -> Vec<String> {
        Vec::new()
    }

    /// True when the model has a checkpoint-native in-file MTP drafter loaded
    /// (e.g., Qwen4 `blk.40`) that maintains its own KV cache and drafts
    /// autoregressively from trunk residuals.
    fn supports_mtp(&self, _backend: &dyn ComputeBackend) -> bool {
        false
    }

    /// Maximum number of autoregressive MTP draft tokens per round (0 if unsupported).
    fn mtp_max_draft_tokens(&self) -> usize {
        0
    }

    /// Run the in-file MTP block to sync KV for `sync_tokens` + `sync_hiddens`
    /// (and optionally draft up to `max_k` tokens starting from `seed_token` +
    /// `seed_hidden` at `start_pos + sync_tokens.len()`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_sync_and_draft(
        &self,
        _backend: &dyn ComputeBackend,
        _request_id: u64,
        _sync_tokens: &[u32],
        _sync_hiddens: Option<&TensorHandle>,
        _seed_token: Option<u32>,
        _seed_hidden: Option<&TensorHandle>,
        _start_pos: u32,
        _block_table: &[i32],
        _block_size: usize,
        _max_k: usize,
    ) -> Result<Vec<u32>> {
        Err(crate::EngineError::UnsupportedArchitecture(
            "this model does not support in-file MTP drafting".into(),
        ))
    }

    /// Forward pass returning logits, post-final-norm hidden states, and target
    /// sparse selections for `logit_rows` (indices into the flattened batch).
    /// Used for DFly2 speculative decoding (both prefill-end export and
    /// multi-token verification).
    fn forward_export(
        &self,
        _input_ids: &[u32],
        _positions: &[u32],
        _ctx: &ForwardContext,
        _logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        Err(crate::EngineError::UnsupportedArchitecture(
            "this model does not support export/verify forward".into(),
        ))
    }

    /// Greedy-only variant of [`CausalLM::forward_export`]: may skip full
    /// vocabulary logit materialization when the backend provides an exact
    /// device argmax screening kernel (`argmax_linear_device`).
    fn forward_export_greedy(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        self.forward_export(input_ids, positions, ctx, logit_rows)
    }

    /// Run one DFly2 block draft pass for a batch of `B = seeds.len()` decoding
    /// sequences, reading the target KV caches read-only.
    ///
    /// When `early_stop` is `Some(f)` and `seeds.len() == 1`, `f(accepted_confs, next_conf)`
    /// is evaluated after each step's confidence head and BEFORE the expensive
    /// `lm_head`; returning `true` terminates drafting immediately.
    #[allow(clippy::too_many_arguments)]
    fn draft_dfly2(
        &self,
        _backend: &dyn ComputeBackend,
        _seeds: &[u32],
        _positions: &[u32],
        _target_hidden: &TensorHandle,
        _prefix_lens: &[i32],
        _block_tables: &[i32],
        _max_blocks_per_seq: usize,
        _block_size: usize,
        _target_selections: &[Vec<Vec<i32>>],
        _max_k: usize,
        _conf_threshold: f32,
        _early_stop: Option<DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        Err(crate::EngineError::UnsupportedArchitecture(
            "this model does not support DFly2 drafting".into(),
        ))
    }

    /// Block-drafter entry point carrying per-sequence `seq_ids` (used by DSpark
    /// to address per-sequence KV rings; defaults to [`Self::draft_dfly2_device`]).
    #[allow(clippy::too_many_arguments)]
    fn draft_block_device(
        &self,
        backend: &dyn ComputeBackend,
        _seq_ids: &[u64],
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        self.draft_dfly2_device(
            backend,
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            target_selections_device,
            max_k,
            conf_threshold,
            early_stop,
        )
    }

    /// Zero-sync variant of [`Self::draft_dfly2`] accepting device-resident
    /// sparse selections per DFly2 target index layer (`[layer][b] = Some((handle, row))`).
    #[allow(clippy::too_many_arguments)]
    fn draft_dfly2_device(
        &self,
        backend: &dyn ComputeBackend,
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        _target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        self.draft_dfly2(
            backend,
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            max_k,
            conf_threshold,
            early_stop,
        )
    }

    /// Block-drafter stochastic entry point carrying per-sequence `seq_ids`
    /// (used by DSpark; defaults to [`Self::draft_dfly2_stochastic`]).
    #[allow(clippy::too_many_arguments)]
    fn draft_block_stochastic(
        &self,
        backend: &dyn ComputeBackend,
        _seq_ids: &[u64],
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<DraftEarlyStop<'_>>,
        sampling: Option<&[crate::config::SamplingParams]>,
        step_seeds: Option<&[u64]>,
    ) -> Result<DraftProposal> {
        self.draft_dfly2_stochastic(
            backend,
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            target_selections_device,
            max_k,
            conf_threshold,
            early_stop,
            sampling,
            step_seeds,
        )
    }

    /// Probabilistic variant of [`Self::draft_dfly2_device`] supporting per-sequence
    /// `SamplingParams` (`temperature`, `top_k`, `top_p`) and per-(seq, step) RNG
    /// seeds (`step_seeds` length `seeds.len() * max_k`) for lossless Leviathan-Chen
    /// speculative rejection sampling.
    #[allow(clippy::too_many_arguments)]
    fn draft_dfly2_stochastic(
        &self,
        backend: &dyn ComputeBackend,
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<DraftEarlyStop<'_>>,
        _sampling: Option<&[crate::config::SamplingParams]>,
        _step_seeds: Option<&[u64]>,
    ) -> Result<DraftProposal> {
        self.draft_dfly2_device(
            backend,
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            target_selections_device,
            max_k,
            conf_threshold,
            early_stop,
        )
    }
}

/// Optional per-step early-stop predicate for single-stream DFly2 drafting:
/// receives `(accepted_confs_so_far, next_token_conf)` and returns `true` to
/// halt drafting before the `lm_head` projection.
pub type DraftEarlyStop<'a> = &'a dyn Fn(&[f32], f32) -> bool;

/// Output of [`CausalLM::forward_export`] for speculative decoding.
#[derive(Clone)]
pub struct VerifyForwardOutput {
    /// Vocabulary logits for the requested `logit_rows`, `[logit_rows.len(), vocab]`.
    pub logits: TensorHandle,
    /// Post-final-norm hidden states for `logit_rows`, `[logit_rows.len(), hidden]`.
    pub hidden: TensorHandle,
    /// Per DFly2 target index layer, per requested row: selected physical KV slots
    /// (empty inner `Vec` means dense: attend all prefix positions `0..=pos`).
    pub target_selections: Vec<Vec<Vec<i32>>>,
    /// Zero-sync device-resident counterpart to `target_selections`:
    /// `[layer][row] = Some((device_handle, row_idx_in_handle))`.
    pub target_selections_device: Vec<Vec<Option<(SparseSelectionDevice, usize)>>>,
    /// Optional full-batch trunk pre-head hidden states `[T, hc * hidden]` for
    /// in-file MTP KV synchronization during prefill (when `logit_rows.len() < T`).
    pub mtp_all_hidden: Option<TensorHandle>,
    /// Optional device-side exact greedy argmax keys from `argmax_linear_device`
    /// (skips full `[rows, vocab]` logit projection during greedy verify).
    pub greedy_argmax_keys: Option<TensorHandle>,
}

/// Maximum support size of a compact sparse draft distribution `Q`.
pub const MAX_DRAFT_SUPP: usize = 128;

/// Normalized sparse discrete draft distribution `Q` over at most
/// [`MAX_DRAFT_SUPP`] unique token IDs, sorted ascending by `id` for O(log S)
/// probability lookup during Leviathan-Chen speculative rejection sampling.
#[derive(Clone, Debug, Default)]
pub struct DraftSparseDist {
    /// Unique token IDs sorted strictly ascending (`ids.len() == probs.len() <= MAX_DRAFT_SUPP`).
    pub ids: Vec<u32>,
    /// Normalized probabilities summing to 1.0 (`probs[i] >= 0.0`).
    pub probs: Vec<f32>,
    /// Probability `Q(drafted_token)` of the drafted token (`1.0` for deterministic drafts).
    pub drafted_prob: f32,
}

impl DraftSparseDist {
    /// Point-mass distribution `Q(token) = 1.0` (used for greedy / suffix / MTP drafts).
    pub fn deterministic(token: u32) -> Self {
        Self {
            ids: vec![token],
            probs: vec![1.0],
            drafted_prob: 1.0,
        }
    }

    /// Look up `Q(token)` via binary search (`0.0` outside the sparse support).
    #[inline]
    pub fn prob_of(&self, token: u32) -> f32 {
        match self.ids.binary_search(&token) {
            Ok(i) => self.probs[i],
            Err(_) => 0.0,
        }
    }
}

/// Draft tokens and confidence scores produced by one DFly2 block pass.
#[derive(Clone, Debug, Default)]
pub struct DraftProposal {
    /// Proposed draft tokens per sequence (`tokens[b].len() <= max_k`).
    pub tokens: Vec<Vec<u32>>,
    /// Sigmoid acceptance probability from `confidence_head` per drafted token.
    pub confidences: Vec<Vec<f32>>,
    /// Optional sparse draft distributions `Q` aligned with `tokens` (empty for
    /// greedy-only passes, where callers treat each draft as deterministic).
    pub distributions: Vec<Vec<DraftSparseDist>>,
}

/// Image input for multimodal models.
#[derive(Clone, Debug)]
pub struct ImageInput {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
}

/// Optional: the model accepts images and tells the engine how many embedding
/// vectors an image contributes.
pub trait SupportsVision: CausalLM {
    fn image_num_tokens(&self, image: &ImageInput) -> usize;

    /// Encode images into hidden states that replace the image placeholder
    /// spans of `input_ids`.
    fn encode_images(
        &self,
        images: &[ImageInput],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle>;
}

/// Optional: sparse mixture-of-experts layers.
pub trait SupportsMoE: CausalLM {
    fn num_experts(&self) -> usize;

    fn experts_per_tok(&self) -> usize;

    /// Weight prefix of expert `expert` in layer `layer` (without the
    /// `.{gate,up,down}_proj` suffix).
    fn expert_prefix(&self, layer: usize, expert: usize) -> String;

    /// First block layer index that uses MoE experts (`0` for `deepseek41`,
    /// `1` for `hy4flash` which has one leading dense layer).
    fn first_moe_layer(&self) -> usize {
        0
    }

    /// Expert ids used by layer `layer` for the tokens of the last forward.
    /// Offload controllers use this to decide which experts to prefetch.
    fn last_expert_usage(&self, layer: usize) -> Vec<u32> {
        let _ = layer;
        Vec::new()
    }
}

/// Optional: the model keeps recurrent state (Mamba / DeltaNet / RWKV) next to
/// the attention KV cache.
///
/// Snapshots must be taken *on the forward stream* so that an overlap
/// scheduler never observes a half-updated state (see plan 3.1-2).
pub trait SupportsRecurrentState: CausalLM {
    fn snapshot_state_on_forward_stream(&self, request_id: u64);

    fn restore_state_on_forward_stream(&self, request_id: u64);
}

/// Optional: the model has a multi-token-prediction head usable for
/// speculative decoding (DeepSeek-V3 style "in-file MTP").
pub trait SupportsMTP: CausalLM {
    /// Number of draft tokens produced per step.
    fn num_draft_tokens(&self) -> usize;

    /// Produce `num_draft_tokens` draft token ids per sequence from the last
    /// hidden state `[num_seqs, hidden]`.
    fn draft(&self, hidden: &TensorHandle, backend: &dyn ComputeBackend) -> Result<TensorHandle>;
}
