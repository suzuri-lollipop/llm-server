use std::collections::HashMap;

/// Numeric storage type of a weight tensor.
///
/// The names follow the GGUF ecosystem because GGUF is the first loader, but
/// the enum is format-agnostic: a Safetensors loader reports `Fp16`/`Bf16` and
/// an EXL3 loader reports `Exl3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantType {
    F32,
    Fp16,
    Bf16,
    Fp8,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    /// EXL3 (Trellis-quantized, ExLlamaV3). Not yet loadable; reserved so that
    /// the config/policy layer can already express it.
    Exl3,
}

impl QuantType {
    /// Number of weights stored per block (1 for plain float types).
    pub const fn block_size(self) -> usize {
        match self {
            QuantType::F32 | QuantType::Fp16 | QuantType::Bf16 | QuantType::Fp8 => 1,
            QuantType::Q4_0
            | QuantType::Q4_1
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q8_0 => 32,
            QuantType::Q2K | QuantType::Q3K | QuantType::Q4K | QuantType::Q5K | QuantType::Q6K => {
                256
            }
            // Trellis quantization works on groups of 16 weights.
            QuantType::Exl3 => 16,
        }
    }

    /// Bytes occupied by one block, if the layout is known in this crate.
    pub const fn bytes_per_block(self) -> Option<usize> {
        Some(match self {
            QuantType::F32 => 4,
            QuantType::Fp16 | QuantType::Bf16 => 2,
            QuantType::Fp8 => 1,
            QuantType::Q4_0 => 18,
            QuantType::Q4_1 => 20,
            QuantType::Q5_0 => 22,
            QuantType::Q5_1 => 24,
            QuantType::Q8_0 => 34,
            QuantType::Q2K => 84,
            QuantType::Q3K => 110,
            QuantType::Q4K => 144,
            QuantType::Q5K => 176,
            QuantType::Q6K => 210,
            QuantType::Exl3 => return None,
        })
    }

    pub const fn is_quantized(self) -> bool {
        !matches!(self, QuantType::F32 | QuantType::Fp16 | QuantType::Bf16)
    }

    pub const fn is_k_quant(self) -> bool {
        matches!(
            self,
            QuantType::Q2K | QuantType::Q3K | QuantType::Q4K | QuantType::Q5K | QuantType::Q6K
        )
    }

    /// Bits per weight (informational; used by memory estimators and benches).
    pub fn bits_per_weight(self) -> f32 {
        match (self.bytes_per_block(), self.block_size()) {
            (Some(b), n) => 8.0 * b as f32 / n as f32,
            (None, _) => 3.25,
        }
    }

    /// Parse a type name as used in metadata / CLI arguments.
    pub fn parse(s: &str) -> Option<QuantType> {
        let key = s.to_ascii_lowercase().replace(['_', '-', '.'], "");
        Some(match key.as_str() {
            "f32" | "fp32" | "float32" => QuantType::F32,
            "f16" | "fp16" | "float16" | "half" => QuantType::Fp16,
            "bf16" | "bfloat16" => QuantType::Bf16,
            "fp8" | "f8" => QuantType::Fp8,
            "q40" => QuantType::Q4_0,
            "q41" => QuantType::Q4_1,
            "q50" => QuantType::Q5_0,
            "q51" => QuantType::Q5_1,
            "q80" => QuantType::Q8_0,
            "q2k" => QuantType::Q2K,
            "q3k" => QuantType::Q3K,
            "q4k" => QuantType::Q4K,
            "q5k" => QuantType::Q5K,
            "q6k" => QuantType::Q6K,
            "exl3" => QuantType::Exl3,
            _ => return None,
        })
    }
}

impl std::fmt::Display for QuantType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            QuantType::F32 => "F32",
            QuantType::Fp16 => "FP16",
            QuantType::Bf16 => "BF16",
            QuantType::Fp8 => "FP8",
            QuantType::Q4_0 => "Q4_0",
            QuantType::Q4_1 => "Q4_1",
            QuantType::Q5_0 => "Q5_0",
            QuantType::Q5_1 => "Q5_1",
            QuantType::Q8_0 => "Q8_0",
            QuantType::Q2K => "Q2_K",
            QuantType::Q3K => "Q3_K",
            QuantType::Q4K => "Q4_K",
            QuantType::Q5K => "Q5_K",
            QuantType::Q6K => "Q6_K",
            QuantType::Exl3 => "EXL3",
        };
        f.write_str(s)
    }
}

/// How RoPE pairs the head dimensions.
///
/// * `NeoX` - "rotate half": pairs `(i, i + d/2)`. This is what the HF
///   implementations of Llama/Qwen/Mixtral compute.
/// * `Norm` - interleaved pairs `(2i, 2i + 1)`. llama.cpp's converter permutes
///   the q/k weights of *some* architectures (notably `llama`) so that this
///   cheaper rotation yields the same result. The GGUF loader records which
///   variant each architecture uses; getting this wrong silently destroys the
///   logits, which is why it is part of the config rather than a kernel flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeType {
    NeoX,
    Norm,
    /// No positional rotation (ALiBi / learned embeddings / Mamba blocks).
    None,
}

/// Qwen4 (`qwen4exp`) specific hyper-parameters.
///
/// Qwen4-35B-A3B replaces every layer norm with hyper-connections, alternates
/// gated DeltaNet linear attention with full attention (every
/// `full_attention_interval`-th layer), adds PLE n-gram hash embeddings on one
/// layer and carries an in-file MTP block after the trunk.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    /// Parallel residual streams (`hyper_connection.count`), > 1.
    pub hc_count: usize,
    /// Low rank of the hyper-connection mixer.
    pub hc_low_rank: usize,
    /// Gated DeltaNet: depthwise conv kernel, inner size, state size, heads.
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    /// Value/query heads of the linear attention (`ssm.time_step_rank`).
    pub ssm_num_v_heads: usize,
    /// Key heads of the linear attention (`ssm.group_count`). The GGUF stores
    /// the V heads in tiled order, so V head `j` pairs with key head
    /// `j % ssm_num_k_heads` when this is smaller than `ssm_num_v_heads`.
    pub ssm_num_k_heads: usize,
    /// `true` for linear-attention layers (index = layer).
    pub is_recurrent: Vec<bool>,
    pub ple: Option<PleConfig>,
    /// Number of trunk layers; the MTP block (if any) is layer `num_layers`.
    pub mtp_block: bool,
    /// QSA sparse attention: the per-token selection budget (`attention.
    /// indexer.top_k`) when any `attention.compress_ratios` entry is nonzero.
    /// The engine runs those layers densely, which is exact while every
    /// sequence has at most `qsa_top_k` attention cells; longer sequences
    /// are refused.
    pub qsa_top_k: Option<usize>,
}

/// PLE ("per-layer embedding") n-gram hash embeddings.
#[derive(Clone, Debug, PartialEq)]
pub struct PleConfig {
    /// Layers that carry a PLE module (0-based).
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// Hash multipliers, one per n-gram position.
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub eos_token_id: u32,
    /// Row width of the shared table (`per_layer_token_embd`).
    pub head_dim: usize,
}

impl Qwen4Config {
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.is_recurrent.get(layer).copied().unwrap_or(false)
    }

    pub fn is_ple(&self, layer: usize) -> bool {
        self.ple
            .as_ref()
            .map(|p| p.layers.contains(&layer))
            .unwrap_or(false)
    }

    /// Rows of the shared table each token gathers.
    pub fn ple_num_heads(&self) -> usize {
        self.ple
            .as_ref()
            .map(|p| (p.ngram_size - 1) * p.heads_per_ngram)
            .unwrap_or(0)
    }
}

/// Transformer hyper-parameters (what a GGUF/Safetensors header describes).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub architecture: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_type: RopeType,
    /// Number of head dimensions that rotate (`rope.dimension_count`); the
    /// rest pass through. `None` rotates the whole head. Qwen4 rotates a
    /// quarter of each head.
    pub rope_dimension_count: Option<usize>,
    pub max_position_embeddings: usize,
    /// Usually `hidden_size / num_attention_heads`; stored explicitly so that
    /// models with a different head size (e.g. some hybrid models) still work.
    pub head_dim: usize,
    /// 0 for a dense MLP.
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    /// Intermediate size of a shared expert (Qwen2-MoE style), 0 if none.
    pub shared_expert_intermediate_size: usize,
    /// Renormalize the selected experts' routing weights to sum to one
    /// (`norm_topk_prob` in HF configs: true for Qwen3-MoE / Mixtral, false
    /// for Qwen2-MoE).
    pub normalize_expert_weights: bool,
    pub tie_word_embeddings: bool,
    /// Present for the Qwen4 `qwen4exp` architecture.
    pub qwen4: Option<Qwen4Config>,
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        if self.head_dim != 0 {
            self.head_dim
        } else {
            self.hidden_size / self.num_attention_heads
        }
    }

    pub fn num_kv_heads(&self) -> usize {
        if self.num_key_value_heads == 0 {
            self.num_attention_heads
        } else {
            self.num_key_value_heads
        }
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }

    /// Bytes of KV cache needed for one token across all layers.
    pub fn kv_bytes_per_token(&self, dtype_bytes: usize) -> usize {
        2 * self.num_layers * self.num_kv_heads() * self.head_dim() * dtype_bytes
    }
}

/// What to do with a running sequence when the KV pool runs dry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptionMode {
    /// Drop the KV of the lowest-priority sequence and recompute it later.
    /// Low overhead, no host memory traffic: the default.
    Recompute,
    /// Swap the KV to host memory and restore it later (reserved, not built).
    Swap,
}

/// Scheduler / KV budgets. Kept separate from the model hyper-parameters so
/// that one model can be served by either engine with different budgets.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerConfig {
    /// Total token budget per step shared by decode and prefill
    /// (`max_num_batched_tokens` in vLLM terms).
    pub max_num_batched_tokens: usize,
    /// Batch-wide prefill budget per step. Separate from
    /// `max_num_batched_tokens` so that decode can never starve and prefill
    /// can never collapse the batch to size 1.
    pub max_prefill_tokens: usize,
    /// Upper bound of prompt tokens scheduled for one request in one step.
    pub per_request_chunk_cap: usize,
    pub max_num_seqs: usize,
    /// Tokens per KV block (page).
    pub block_size: usize,
    /// Number of KV blocks in the pool.
    pub num_kv_blocks: usize,
    /// Maximum sequence length (prompt + generated).
    pub context_len: usize,
    pub preemption_mode: PreemptionMode,
}

impl SchedulerConfig {
    /// Conservative defaults for a small local setup (CPU or a single GPU).
    pub fn local_default(context_len: usize) -> Self {
        Self {
            max_num_batched_tokens: 4096,
            max_prefill_tokens: 3072,
            per_request_chunk_cap: 1024,
            max_num_seqs: 32,
            block_size: 16,
            num_kv_blocks: 1024,
            context_len,
            preemption_mode: PreemptionMode::Recompute,
        }
    }
}

/// The single configuration object that every constructor receives.
///
/// Models, sub-modules, schedulers and engines all take
/// `(config: &EngineConfig, prefix: &str)` so that adding a field never breaks
/// an existing model signature (design principle 1).
#[derive(Clone, Debug, PartialEq)]
pub struct EngineConfig {
    pub model: ModelConfig,
    pub scheduler: SchedulerConfig,
    /// Per-layer quantization policy keyed by module prefix (longest prefix
    /// wins). The special key `"default"` sets the policy for everything else.
    pub layer_quant_policy: HashMap<String, QuantType>,
    /// Default KV cache dtype (e.g. "f16", "bf16", "f32"). Kept as a string so
    /// that backends can support types this crate does not model.
    pub kv_cache_dtype: String,
}

impl EngineConfig {
    pub fn new(model: ModelConfig, scheduler: SchedulerConfig) -> Self {
        Self {
            model,
            scheduler,
            layer_quant_policy: HashMap::new(),
            kv_cache_dtype: "f32".to_string(),
        }
    }

    /// Resolve the quantization type for a weight/module prefix.
    pub fn quant_policy(&self, prefix: &str) -> Option<QuantType> {
        let mut best: Option<(usize, QuantType)> = None;
        for (key, qt) in &self.layer_quant_policy {
            let matches = key == "default" || prefix.starts_with(key.as_str());
            if matches && best.is_none_or(|(len, _)| key.len() > len) {
                best = Some((key.len(), *qt));
            }
        }
        best.map(|(_, qt)| qt)
    }

    /// Set the policy for one module prefix (e.g. `"model.layers.3"`).
    pub fn set_quant_policy(&mut self, prefix: impl Into<String>, qt: QuantType) {
        self.layer_quant_policy.insert(prefix.into(), qt);
    }

    /// A model whose layers are all `dense`: no experts.
    pub fn is_moe(&self) -> bool {
        self.model.is_moe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_type_roundtrip() {
        for qt in [
            QuantType::Q4K,
            QuantType::Q8_0,
            QuantType::Fp16,
            QuantType::Bf16,
        ] {
            assert_eq!(QuantType::parse(&qt.to_string()), Some(qt));
        }
        assert_eq!(
            QuantType::parse("q4_K_M").or(Some(QuantType::Q4K)),
            Some(QuantType::Q4K)
        );
        assert_eq!(QuantType::Q4_0.block_size(), 32);
        assert_eq!(QuantType::Q6K.bytes_per_block(), Some(210));
        assert!((QuantType::Q4K.bits_per_weight() - 4.5).abs() < 1e-6);
    }

    #[test]
    fn longest_prefix_wins() {
        let mut cfg = EngineConfig::new(
            crate::config::ModelConfig::tiny_test(),
            SchedulerConfig::local_default(512),
        );
        cfg.set_quant_policy("default", QuantType::Q4K);
        cfg.set_quant_policy("model.layers.3", QuantType::Q8_0);
        assert_eq!(
            cfg.quant_policy("model.layers.3.mlp.up_proj"),
            Some(QuantType::Q8_0)
        );
        assert_eq!(
            cfg.quant_policy("model.layers.4.mlp.up_proj"),
            Some(QuantType::Q4K)
        );
        assert_eq!(cfg.quant_policy("model.norm"), Some(QuantType::Q4K));
    }

    impl ModelConfig {
        pub fn tiny_test() -> Self {
            Self {
                architecture: "llama".into(),
                num_layers: 2,
                hidden_size: 64,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                intermediate_size: 128,
                vocab_size: 256,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_type: RopeType::NeoX,
                rope_dimension_count: None,
                max_position_embeddings: 512,
                head_dim: 0,
                num_experts: 0,
                num_experts_per_tok: 0,
                shared_expert_intermediate_size: 0,
                normalize_expert_weights: true,
                tie_word_embeddings: false,
                qwen4: None,
            }
        }
    }
}

/// Sampling parameters of one request (`temperature == 0.0` means greedy).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// Maximum number of generated tokens. `0` means "until EOS or context".
    pub max_tokens: usize,
    pub temperature: f32,
    /// Nucleus sampling threshold; `1.0` disables it.
    pub top_p: f32,
    /// Top-k sampling; `0` disables it.
    pub top_k: usize,
    /// Fixed seed for sampling; `None` seeds from entropy.
    pub seed: Option<u64>,
    /// Generation stops when any of these strings appears in the output text
    /// (checked by the detokenizing layer, not by the engine).
    pub stop: Vec<String>,
    /// Ignore the model's EOS token (always the token id 0 is *not* assumed).
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            stop: Vec::new(),
            ignore_eos: false,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            ..Self::default()
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}
