//! Model interface and capability traits (design principle 3).
//!
//! `CausalLM` is the *only* mandatory trait. Everything else - vision, MoE,
//! recurrent state, multi-token prediction - is an optional trait that a model
//! implements on top, so new capabilities never widen the base signature.

use crate::backend::{ComputeBackend, ForwardContext};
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

    fn num_layers(&self) -> usize {
        self.config().num_layers
    }

    fn num_kv_heads(&self) -> usize {
        self.config().num_kv_heads()
    }

    fn head_dim(&self) -> usize {
        self.config().head_dim()
    }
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
