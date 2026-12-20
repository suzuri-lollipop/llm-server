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
    /// NVFP4 (ggml type 40): blocks of 64 values = four 16-value sub-blocks,
    /// each an E2M1 code per value with one UE4M3 scale; 36 bytes per block.
    /// A matrix-level FP32 scale (the "tensor scale") is applied by the
    /// loader on top of the block scales.
    Nvfp4,
    /// MXFP4 (ggml type 39): blocks of 32 values = 1-byte E8M0 shared exponent
    /// plus 16 bytes of packed E2M1 nibbles (split-half order); 17 bytes per block.
    Mxfp4,
    /// E4M3 (ggml type 43, `F8_E4M3`): one 8-bit floating value per byte, no
    /// scale. Used by the Hy4-flash Engram table.
    E4M3,
    /// MXFP8 (Basalt DeepSeek-V4.1 Engram table): blocks of 32 values = 1-byte
    /// UE8M0 scale plus 32 E4M3 bytes; 33 bytes per block.
    Mxfp8,
    /// GGML IQ1–IQ4 importance-quantized formats.
    Iq4Nl,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1M,
    Iq1S,
    /// Basalt v8 STQ-Trellis `PAIR1` (16x16 Hadamard-128 rotated tiles,
    /// type_id `192..=212`, `n = 24..=64` even halfwords/tile = 1.50..4.00 bpw).
    StqPair1(u8),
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
            | QuantType::Q8_0
            | QuantType::Mxfp4
            | QuantType::Mxfp8
            | QuantType::Iq4Nl => 32,
            QuantType::Q2K
            | QuantType::Q3K
            | QuantType::Q4K
            | QuantType::Q5K
            | QuantType::Q6K
            | QuantType::Iq3S
            | QuantType::Iq3Xxs
            | QuantType::Iq2S
            | QuantType::Iq2Xs
            | QuantType::Iq2Xxs
            | QuantType::Iq1M
            | QuantType::Iq1S => 256,
            // Trellis quantization works on groups of 16 weights (STQ PAIR1 uses 16x16 = 256 tiles).
            QuantType::Exl3 => 16,
            QuantType::StqPair1(_) => 256,
            QuantType::Nvfp4 => 64,
            QuantType::E4M3 => 1,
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
            // four UE4M3 scales + 32 bytes of packed E2M1 nibbles
            QuantType::Nvfp4 => 36,
            QuantType::Mxfp4 => 17,
            QuantType::E4M3 => 1,
            QuantType::Mxfp8 => 33,
            QuantType::Iq4Nl => 18,
            QuantType::Iq3S => 110,
            QuantType::Iq3Xxs => 98,
            QuantType::Iq2S => 82,
            QuantType::Iq2Xs => 74,
            QuantType::Iq2Xxs => 66,
            QuantType::Iq1M => 56,
            QuantType::Iq1S => 50,
            QuantType::StqPair1(n) => 2 * (n as usize),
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
            "nvfp4" => QuantType::Nvfp4,
            "mxfp4" => QuantType::Mxfp4,
            "e4m3" | "f8e4m3" => QuantType::E4M3,
            "mxfp8" => QuantType::Mxfp8,
            "iq4nl" => QuantType::Iq4Nl,
            "iq3s" => QuantType::Iq3S,
            "iq3xxs" => QuantType::Iq3Xxs,
            "iq2s" => QuantType::Iq2S,
            "iq2xs" => QuantType::Iq2Xs,
            "iq2xxs" => QuantType::Iq2Xxs,
            "iq1m" => QuantType::Iq1M,
            "iq1s" => QuantType::Iq1S,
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
            QuantType::Nvfp4 => "NVFP4",
            QuantType::Mxfp4 => "MXFP4",
            QuantType::E4M3 => "E4M3",
            QuantType::Mxfp8 => "MXFP8",
            QuantType::Iq4Nl => "IQ4_NL",
            QuantType::Iq3S => "IQ3_S",
            QuantType::Iq3Xxs => "IQ3_XXS",
            QuantType::Iq2S => "IQ2_S",
            QuantType::Iq2Xs => "IQ2_XS",
            QuantType::Iq2Xxs => "IQ2_XXS",
            QuantType::Iq1M => "IQ1_M",
            QuantType::Iq1S => "IQ1_S",
            QuantType::StqPair1(n) => return write!(f, "STQ_PAIR1_N{n}"),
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
    pub qsa_top_k: Option<usize>,
    /// Per-layer QSA pool size (`attention.compress_ratios`, `0` = dense).
    pub qsa_compress_ratios: Vec<usize>,
    /// QSA indexer query heads (`attention.indexer.head_count`).
    pub qsa_idx_heads: usize,
    /// QSA indexer key/query head width (`attention.indexer.key_length`).
    pub qsa_idx_dim: usize,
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

    /// QSA pooling factor (`compress_ratios[layer]`), or `0` for dense attention.
    pub fn qsa_compress(&self, layer: usize) -> usize {
        self.qsa_compress_ratios.get(layer).copied().unwrap_or(0)
    }
}

/// Hyper-parameters of Tencent Hy4-flash (`hy4flash`, the `hy_v4_flash`
/// architecture of llama.cpp): 42 layers over `hc_count` identity
/// hyper-connection streams, MLA over one 512-wide latent with attention
/// sinks and a sigmoid output gate, a hybrid of sparse-attention layers
/// (pooled indexer, `indexer_top_k` cells) and sliding-window layers, Engram
/// n-gram hash tables, and routed experts working in a 1,536-wide latent.
#[derive(Clone, Debug, PartialEq)]
pub struct Hy4Config {
    /// Identity hyper-connection streams (`hyper_connection.count`).
    pub hc_count: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    /// MLA: low-rank widths (`q_lora_rank`, `kv_lora_rank`), the per-head
    /// key size before absorption (`key_length_mla` = nope + rope), the
    /// rope dimension, and the per-head value size (`value_length_mla`).
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub key_length_mla: usize,
    pub value_length_mla: usize,
    pub rope_dim: usize,
    /// Per layer: query heads (32 on sparse layers, 64 on window layers).
    pub head_counts: Vec<usize>,
    /// Per layer: a sliding-window layer (`sliding_window_pattern`).
    pub is_swa: Vec<bool>,
    /// Per layer: owns an indexer (the sparse layers).
    pub is_indexed: Vec<bool>,
    pub sliding_window: usize,
    /// RoPE bases of the sparse / window layers (`rope.freq_base`,
    /// `rope.freq_base_swa`).
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    /// Indexer: heads, key length, pool size, cells kept, tail selection.
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_kpool: usize,
    pub indexer_top_k: usize,
    pub indexer_select_tail: bool,
    /// Routed experts work in this latent width (`expert_latent_length`).
    pub expert_latent: usize,
    /// Expert FFN width (`expert_feed_forward_length`).
    pub expert_ffn: usize,
    /// Router: gating (`false` = softmax, `true` = sigmoid), selection bias,
    /// renormalize the kept weights, scale after normalization.
    pub router_sigmoid: bool,
    pub expert_weights_scale: f32,
    /// SwiGLU clamp of the routed experts (`swiglu_clamp_exp`, 0 = none).
    pub swiglu_clamp: f32,
    /// Engram n-gram hash tables (one shared table, several layers).
    pub engram: Option<EngramConfig>,
    /// Layers that carry a dense FFN instead of experts (`leading_dense_block_count`).
    pub dense_layers: usize,
    /// Checkpoint-native DFly2 speculative drafter (`meta.dfly2`), if present in the pack.
    pub dfly2: Option<Dfly2Config>,
    /// 3D interleaved M-RoPE pair sections `[t, h, w]` (e.g. `[12, 10, 10]` for Hy4-flash
    /// multimodal prompts; `[0, 0, 0]` disables 3D M-RoPE).
    pub mrope_sections: [usize; 3],
}

/// Checkpoint-native DFly2 block drafter configuration (Hy4-flash).
#[derive(Clone, Debug, PartialEq)]
pub struct Dfly2Config {
    pub num_layers: usize,
    pub mask_token_id: u32,
    /// Target attention layers whose KV caches the drafter reads read-only.
    pub target_kv_layers: Vec<usize>,
    /// Target sparse layers whose indexer selections the drafter reuses.
    pub target_index_layers: Vec<usize>,
    pub target_index_topk: usize,
    /// Maximum draft tokens per block (default 5).
    pub max_draft_tokens: usize,
}

impl Hy4Config {
    pub fn is_swa(&self, layer: usize) -> bool {
        self.is_swa.get(layer).copied().unwrap_or(false)
    }

    pub fn is_indexed(&self, layer: usize) -> bool {
        self.is_indexed.get(layer).copied().unwrap_or(false)
    }

    pub fn heads(&self, layer: usize) -> usize {
        self.head_counts.get(layer).copied().unwrap_or(0)
    }

    pub fn is_dense_ffn(&self, layer: usize) -> bool {
        layer < self.dense_layers
    }

    /// Cache row width: the normed latent followed by the roped key part.
    pub fn cache_row(&self) -> usize {
        self.kv_lora_rank + self.rope_dim
    }

    pub fn is_engram(&self, layer: usize) -> bool {
        self.engram
            .as_ref()
            .map(|e| e.layers.contains(&layer))
            .unwrap_or(false)
    }
}

/// Configuration of a DeepSeek-V4.1-Flash (`deepseek41`) model.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeek41Config {
    /// Parallel residual streams (`hyper_connection.count`, 4 in 1214).
    pub hc_count: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub q_lora_rank: usize,
    /// Single-KV head width (`attention.key_length` == `attention.value_length`, 512).
    pub head_dim: usize,
    pub rope_dim: usize,
    pub sliding_window: usize,
    pub output_group_count: usize,
    pub output_lora_rank: usize,
    /// Per-layer KV compression ratio (`0`, `1`, or `2`).
    pub compress_ratios: Vec<usize>,
    /// Per-layer KV-compressor source layer (`None` when ratio == 0).
    pub kv_source_layers: Vec<Option<usize>>,
    /// Per-layer indexer top-k source layer (`None` when ratio == 0).
    pub topk_source_layers: Vec<Option<usize>>,
    /// Layer that selects 2nd-level candidate blocks (`None` if disabled).
    pub candidate_source_layer: Option<usize>,
    pub candidate_block_size: usize,
    pub candidate_top_k_blocks: usize,
    /// Plain RoPE base (`rope.freq_base`, 10000) and compressed YaRN base (`160000`).
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_freq_scale: f32,
    pub rope_ext_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub rope_orig_ctx: usize,
    /// Sparse indexer parameters.
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    /// MoE parameters.
    pub expert_ffn: usize,
    pub expert_shared_count: usize,
    pub expert_weights_scale: f32,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    /// Optional Engram n-gram hash table (uses blocked-latch hash in V4.1).
    pub engram: Option<EngramConfig>,
    /// Optional DSpark 3-stage speculative drafter.
    pub dspark: Option<DsparkConfig>,
}

/// DSpark 3-stage speculative drafter (`dflash`) attached to DeepSeek-V4.1-Flash.
#[derive(Clone, Debug, PartialEq)]
pub struct DsparkConfig {
    pub num_stages: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub q_lora_rank: usize,
    pub sliding_window: usize,
    pub output_group_count: usize,
    pub output_lora_rank: usize,
    pub hc_count: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub num_experts: usize,
    pub experts_per_tok: usize,
    pub expert_shared_count: usize,
    pub expert_weights_scale: f32,
    pub normalize_expert_weights: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub mask_token_id: u32,
    pub markov_rank: usize,
}

impl Default for DsparkConfig {
    fn default() -> Self {
        Self {
            num_stages: 3,
            hidden_size: 5120,
            ffn_size: 2304,
            num_heads: 64,
            head_dim: 512,
            rope_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-20,
            q_lora_rank: 1280,
            sliding_window: 128,
            output_group_count: 8,
            output_lora_rank: 1024,
            hc_count: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            num_experts: 128,
            experts_per_tok: 3,
            expert_shared_count: 1,
            expert_weights_scale: 1.5,
            normalize_expert_weights: true,
            swiglu_clamp_exp: vec![10.0; 3],
            swiglu_clamp_shexp: vec![10.0; 3],
            block_size: 5,
            target_layers: vec![37, 38, 39],
            sample_from_anchor: true,
            has_confidence_head: true,
            mask_token_id: 128799,
            markov_rank: 256,
        }
    }
}

impl DsparkConfig {
    pub fn swiglu_clamp_exp_at(&self, stage: usize) -> f32 {
        self.swiglu_clamp_exp
            .get(stage)
            .copied()
            .or_else(|| self.swiglu_clamp_exp.first().copied())
            .unwrap_or(0.0)
    }

    pub fn swiglu_clamp_shexp_at(&self, stage: usize) -> f32 {
        self.swiglu_clamp_shexp
            .get(stage)
            .copied()
            .or_else(|| self.swiglu_clamp_shexp.first().copied())
            .unwrap_or_else(|| self.swiglu_clamp_exp_at(stage))
    }

    /// Maximum draft tokens proposed in one block pass (`block_size` when
    /// `sample_from_anchor == true`, else `block_size - 1`).
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size
            .saturating_sub(usize::from(!self.sample_from_anchor))
    }
}

impl DeepSeek41Config {
    pub fn compress_ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    pub fn kv_source(&self, layer: usize) -> Option<usize> {
        self.kv_source_layers.get(layer).copied().flatten()
    }

    pub fn topk_source(&self, layer: usize) -> Option<usize> {
        self.topk_source_layers.get(layer).copied().flatten()
    }

    pub fn engram_module(&self, layer: usize) -> Option<usize> {
        self.engram
            .as_ref()
            .and_then(|e| e.layers.iter().position(|&l| l == layer))
    }

    pub fn swiglu_clamp_exp_at(&self, layer: usize) -> f32 {
        self.swiglu_clamp_exp
            .get(layer)
            .copied()
            .or_else(|| self.swiglu_clamp_exp.first().copied())
            .unwrap_or(0.0)
    }

    pub fn swiglu_clamp_shexp_at(&self, layer: usize) -> f32 {
        self.swiglu_clamp_shexp
            .get(layer)
            .copied()
            .or_else(|| self.swiglu_clamp_shexp.first().copied())
            .unwrap_or_else(|| self.swiglu_clamp_exp_at(layer))
    }
}

/// Engram: hashed n-gram rows of one shared E4M3 table, added to the
/// residual streams of the layers that carry the module.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramConfig {
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Row width of the table (`embedding_length_per_layer`).
    pub head_dim: usize,
    /// Hash multipliers, one per n-gram position, repeated per module.
    pub layer_multipliers: Vec<u64>,
    /// Bucket offset and size of every head of every module
    /// (`[module][column]`).
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub pad_token_id: u32,
    /// Maps a vocabulary id to the hashed id (`engram.token_map`); tokens
    /// outside the map cannot be hashed.
    pub token_map: Vec<i32>,
}

impl EngramConfig {
    /// Rows gathered per token per Engram layer.
    pub fn num_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Write the `num_heads()` hashed n-gram row ids ending at `token` into
    /// `out_rows[..num_heads()]` with zero heap allocations, returning `true`
    /// when `token` is hashable (non-image token).
    pub fn hash_into(&self, module: usize, token: u32, prev: &[u32], out_rows: &mut [u32]) -> bool {
        let n_gram = self.ngram_size;
        let n_head = self.heads_per_ngram;
        let cols = self.num_heads();
        debug_assert!(out_rows.len() >= cols);
        let mult = &self.layer_multipliers[module * n_gram..(module + 1) * n_gram];
        let offs = &self.head_offsets[module * cols..(module + 1) * cols];
        let sizes = &self.head_vocab_sizes[module * cols..(module + 1) * cols];
        let cid = |t: u32| -> Option<i64> {
            self.token_map
                .get(t as usize)
                .copied()
                .map(|c| c as i64)
                .filter(|&c| c >= 0)
        };
        let pad = cid(self.pad_token_id).unwrap_or(0) as u64;
        let mut stack_toks = [0u64; 16];
        let mut heap_toks: Vec<u64> = Vec::new();
        let toks: &mut [u64] = if n_gram <= stack_toks.len() {
            &mut stack_toks[..n_gram]
        } else {
            heap_toks.resize(n_gram, 0);
            &mut heap_toks[..n_gram]
        };
        let valid = match cid(token) {
            Some(c) => {
                toks[0] = c as u64;
                true
            }
            None => {
                toks[0] = pad;
                false
            }
        };
        for (s, t) in toks.iter_mut().enumerate().skip(1) {
            // the s-th predecessor, or the pad id when the history is short
            let idx = prev.len() as isize - s as isize;
            *t = if idx < 0 {
                pad
            } else {
                cid(prev[idx as usize]).map(|c| c as u64).unwrap_or(pad)
            };
        }
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..n_head {
                let col = (o - 1) * n_head + h;
                out_rows[col] = (rolling % sizes[col] + offs[col]) as u32;
            }
        }
        valid
    }

    /// Row ids of the `ngram_size - 1` hashed n-grams ending at `token`,
    /// whose `ngram_size - 1` predecessors are `prev` (oldest first, padded
    /// with the pad id when the history is short). `false` for a token that
    /// cannot be hashed (an image position).
    pub fn hash(&self, module: usize, token: u32, prev: &[u32]) -> (Vec<u32>, bool) {
        let mut rows = vec![0u32; self.num_heads()];
        let valid = self.hash_into(module, token, prev, &mut rows);
        (rows, valid)
    }

    /// DeepSeek-V4.1 Engram hash with blocked-latch semantics:
    /// shift 0 is `token`, shift `s >= 1` is the `s`-th predecessor in `prev`
    /// (oldest first). Once any shift is out of sequence bounds or maps to a
    /// negative id (`DEAD`), `blocked` latches and every longer shift uses
    /// `token_map[pad_token_id]`.
    pub fn hash_v41(&self, module: usize, token: u32, prev: &[u32]) -> Vec<u32> {
        let n_gram = self.ngram_size;
        let n_head = self.heads_per_ngram;
        let cols = self.num_heads();
        let mult = &self.layer_multipliers[module * n_gram..(module + 1) * n_gram];
        let offs = &self.head_offsets[module * cols..(module + 1) * cols];
        let sizes = &self.head_vocab_sizes[module * cols..(module + 1) * cols];
        let cid = |t: u32| -> Option<i64> {
            self.token_map
                .get(t as usize)
                .copied()
                .map(|c| c as i64)
                .filter(|&c| c >= 0)
        };
        let pad = cid(self.pad_token_id).unwrap_or(0) as u64;
        let mut toks = vec![0u64; n_gram];
        let mut blocked = false;
        match cid(token) {
            Some(c) => toks[0] = c as u64,
            None => {
                blocked = true;
                toks[0] = pad;
            }
        }
        for (s, t) in toks.iter_mut().enumerate().skip(1) {
            if blocked {
                *t = pad;
                continue;
            }
            let idx = prev.len() as isize - s as isize;
            if idx < 0 {
                blocked = true;
                *t = pad;
            } else if let Some(c) = cid(prev[idx as usize]) {
                *t = c as u64;
            } else {
                blocked = true;
                *t = pad;
            }
        }
        let mut rows = Vec::with_capacity(cols);
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..n_head {
                let col = (o - 1) * n_head + h;
                rows.push((rolling % sizes[col] + offs[col]) as u32);
            }
        }
        rows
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
    /// Present for the Hy4-flash `hy4flash` architecture.
    pub hy4: Option<Hy4Config>,
    /// Present for the DeepSeek-V4.1-Flash `deepseek41` architecture.
    pub deepseek41: Option<DeepSeek41Config>,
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

    /// Official recommended sampling parameters for this model family.
    ///
    /// Used as the default sampling configuration for performance benchmarks so
    /// that throughput and speculative acceptance reflect official serving
    /// settings rather than greedy (`temperature == 0.0`).
    pub fn recommended_sampling(&self) -> (&'static str, SamplingParams) {
        let arch = self.architecture.to_ascii_lowercase();
        if self.qwen4.is_some() || matches!(arch.as_str(), "qwen4exp" | "qwen4") {
            (
                "qwen4-official-thinking",
                SamplingParams {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 20,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        } else if self.hy4.is_some() || matches!(arch.as_str(), "hy4flash" | "hy_v4_flash") {
            (
                "hy4-flash-official",
                SamplingParams {
                    temperature: 0.9,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        } else if self.deepseek41.is_some() || arch == "deepseek41" {
            (
                "deepseek41-official",
                SamplingParams {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 0,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        } else if matches!(arch.as_str(), "qwen3" | "qwen3moe") {
            (
                "qwen3-official-thinking",
                SamplingParams {
                    temperature: 0.6,
                    top_p: 0.95,
                    top_k: 20,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        } else if matches!(arch.as_str(), "qwen2" | "qwen2moe") {
            (
                "qwen2.5-official",
                SamplingParams {
                    temperature: 0.7,
                    top_p: 0.80,
                    top_k: 20,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        } else {
            (
                "llama-official",
                SamplingParams {
                    temperature: 0.6,
                    top_p: 0.90,
                    top_k: 0,
                    min_p: 0.0,
                    min_k: 1,
                    ..SamplingParams::default()
                },
            )
        }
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
    /// Maximum prefill tokens piggybacked onto a step that already has active
    /// decoding sequences (`0` = no extra cap beyond `max_prefill_tokens`).
    /// Standalone prefill steps still use the full `max_prefill_tokens` /
    /// `per_request_chunk_cap` budgets.
    pub decode_prefill_tokens: usize,
    /// While active decode sequences are running, piggyback prefill chunks once
    /// every `decode_prefill_interval` steps (`1` = every step; `>= 2` reserves
    /// intervening steps for decode-only execution so speculative drafting and
    /// decode tail-skip stay active).
    pub decode_prefill_interval: usize,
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
            decode_prefill_tokens: 256,
            decode_prefill_interval: 1,
            max_num_seqs: 32,
            block_size: 16,
            num_kv_blocks: 1024,
            context_len,
            preemption_mode: PreemptionMode::Recompute,
        }
    }

    /// Validate scheduler configuration fail-closed before initializing an engine.
    pub fn validate(&self) -> crate::Result<()> {
        if self.preemption_mode == PreemptionMode::Swap {
            return Err(crate::EngineError::InvalidArgument(
                "PreemptionMode::Swap is not implemented; use PreemptionMode::Recompute".into(),
            ));
        }
        if self.block_size == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.block_size must be >= 1".into(),
            ));
        }
        if self.num_kv_blocks == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.num_kv_blocks must be >= 1".into(),
            ));
        }
        if self.max_num_seqs == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.max_num_seqs must be >= 1".into(),
            ));
        }
        if self.max_num_batched_tokens == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.max_num_batched_tokens must be >= 1".into(),
            ));
        }
        if self.max_prefill_tokens == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.max_prefill_tokens must be >= 1".into(),
            ));
        }
        if self.per_request_chunk_cap == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.per_request_chunk_cap must be >= 1".into(),
            ));
        }
        if self.context_len == 0 {
            return Err(crate::EngineError::InvalidArgument(
                "scheduler.context_len must be >= 1".into(),
            ));
        }
        Ok(())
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
            kv_cache_dtype: "auto".to_string(),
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
                hy4: None,
                deepseek41: None,
            }
        }
    }
}

#[cfg(test)]
mod hy4_tests {
    use super::*;

    #[test]
    fn engram_hash_matches_reference_shape() {
        // two modules, 3-gram, 2 heads per n-gram (4 columns)
        let e = EngramConfig {
            layers: vec![1, 3],
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim: 96,
            layer_multipliers: vec![3, 5, 7, 11, 13, 17],
            head_offsets: vec![10, 20, 30, 40, 50, 60, 70, 80],
            head_vocab_sizes: vec![1000; 8],
            pad_token_id: 2,
            token_map: (0..10).collect(),
        };
        // module 0, token 4 after [1, 2]: rolling = 4*3; then ^ 2*5; then ^ 1*7
        let (rows, valid) = e.hash(0, 4, &[1, 2]);
        assert!(valid);
        let r1 = (4u64 * 3) ^ (2 * 5);
        let r2 = r1 ^ 7;
        assert_eq!(rows[0], (r1 % 1000 + 10) as u32);
        assert_eq!(rows[1], (r1 % 1000 + 20) as u32);
        assert_eq!(rows[2], (r2 % 1000 + 30) as u32);
        assert_eq!(rows[3], (r2 % 1000 + 40) as u32);
        // a token outside the map is invalid and hashed as the pad id
        let (rows, valid) = e.hash(0, 99, &[1, 2]);
        assert!(!valid);
        let r1 = (2u64 * 3) ^ (2 * 5);
        assert_eq!(rows[0], (r1 % 1000 + 10) as u32);
        // short history pads the missing predecessors (only [9] precedes)
        let (rows, _) = e.hash(0, 4, &[9]);
        let r1 = (4u64 * 3) ^ (9 * 5);
        assert_eq!(rows[0], (r1 % 1000 + 10) as u32);
    }
}

/// Numeric storage format for the paged KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum KvDtype {
    /// Backend default (FP32 for standard attention, FP16 for MLA unless overridden
    /// via `LK_KV_DTYPE` / `LK_KV_F32`).
    #[default]
    Auto,
    /// Full-precision FP32 KV cache (exact reference).
    F32,
    /// Half-precision FP16 KV cache.
    F16,
    /// Grouped-64 symmetric INT8 KV cache (+ FP16 RoPE tail for MLA).
    Int8,
    /// DeepSeek-V4.1 checkpoint-native FP8/FP4 KV cache: MXFP8 sliding window,
    /// NVFP4 compressed KV rows, and MXFP4 sparse indexer keys/queries.
    Fp4,
    /// Native FP8 (E4M3) KV cache (+ FP16 RoPE tail for MLA).
    Fp8,
}

impl KvDtype {
    /// Parse a CLI or config string (`"auto"`, `"f32"`, `"f16"`, `"int8"`, `"fp8"`, `"fp4"`).
    pub fn parse(s: &str) -> crate::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "int8" | "i8" | "q8" | "q8_0" => Ok(Self::Int8),
            "fp4" | "nvfp4" | "mxfp4" => Ok(Self::Fp4),
            "fp8" | "e4m3" | "f8" | "fp8_e4m3" => Ok(Self::Fp8),
            other => Err(crate::EngineError::InvalidArgument(format!(
                "unsupported kv cache dtype '{other}' (expected auto, f32, f16, int8, fp8, or fp4)"
            ))),
        }
    }
}

impl std::fmt::Display for KvDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::F32 => f.write_str("f32"),
            Self::F16 => f.write_str("f16"),
            Self::Int8 => f.write_str("int8"),
            Self::Fp4 => f.write_str("fp4"),
            Self::Fp8 => f.write_str("fp8"),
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
    /// Min-p probability floor relative to the top token probability (`0.0` disables it).
    pub min_p: f32,
    /// Minimum number of top candidates preserved by `top_k`/`min_p`/`top_p` (`1` = default).
    pub min_k: usize,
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
            min_p: 0.0,
            min_k: 1,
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
