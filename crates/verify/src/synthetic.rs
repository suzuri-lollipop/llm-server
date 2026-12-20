//! Synthetic GGUF models with deterministic random weights.
//!
//! Used to exercise code paths that the tiny public models cannot reach:
//! mixture-of-experts (3-D expert tensors, routing), Qwen3-style q/k norms and
//! K-quantized weights with realistic row sizes. The files are valid for the
//! llama.cpp oracle as well.

use std::path::Path;
use std::sync::Arc;

use engine_core::{EngineConfig, ModelConfig, QuantType, Result, RopeType, SchedulerConfig};
use gguf::{GgmlType, GgufValue, GgufWriter};

/// Deterministic xorshift RNG with a Gaussian-ish output.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Sum of 4 uniforms, centered: cheap bell curve in [-2, 2].
    pub fn normal(&mut self) -> f32 {
        (self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32() - 2.0) * 1.732
    }
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub arch: &'static str,
    pub num_layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub num_experts: usize,
    pub experts_per_tok: usize,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    pub context: usize,
    pub rope_type: RopeType,
}

impl Spec {
    pub fn dense() -> Self {
        Self {
            arch: "qwen3",
            num_layers: 2,
            hidden: 256,
            heads: 8,
            kv_heads: 4,
            intermediate: 512,
            vocab: 320,
            num_experts: 0,
            experts_per_tok: 0,
            expert_ffn: 0,
            shared_ffn: 0,
            context: 512,
            rope_type: RopeType::NeoX,
        }
    }

    /// Qwen3-MoE: sparse experts, q/k norms, no shared expert.
    pub fn moe() -> Self {
        Self {
            arch: "qwen3moe",
            num_layers: 2,
            hidden: 256,
            heads: 8,
            kv_heads: 4,
            intermediate: 0,
            vocab: 320,
            num_experts: 4,
            experts_per_tok: 2,
            expert_ffn: 256,
            shared_ffn: 0,
            context: 512,
            rope_type: RopeType::NeoX,
        }
    }

    /// Qwen2-MoE: sparse experts plus a shared expert.
    pub fn moe_shared() -> Self {
        Self {
            arch: "qwen2moe",
            shared_ffn: 256,
            ..Self::moe()
        }
    }

    pub fn model_config(&self) -> ModelConfig {
        ModelConfig {
            architecture: self.arch.to_string(),
            num_layers: self.num_layers,
            hidden_size: self.hidden,
            num_attention_heads: self.heads,
            num_key_value_heads: self.kv_heads,
            intermediate_size: if self.intermediate > 0 {
                self.intermediate
            } else {
                self.expert_ffn
            },
            vocab_size: self.vocab,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            rope_type: self.rope_type,
            rope_dimension_count: None,
            max_position_embeddings: self.context,
            head_dim: self.hidden / self.heads,
            num_experts: self.num_experts,
            num_experts_per_tok: self.experts_per_tok,
            shared_expert_intermediate_size: self.shared_ffn,
            normalize_expert_weights: self.arch != "qwen2moe",
            tie_word_embeddings: false,
            qwen4: None,
            hy4: None,
            deepseek41: None,
        }
    }

    pub fn engine_config(&self) -> EngineConfig {
        let model = self.model_config();
        EngineConfig::new(model.clone(), SchedulerConfig::local_default(self.context))
    }
}

fn rand_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols).map(|_| rng.normal() * scale).collect()
}

fn add_matrix(
    w: &mut GgufWriter,
    name: &str,
    rows: usize,
    cols: usize,
    data: &[f32],
    ty: QuantType,
) {
    let packed = gguf::writer::quantize_matrix(data, ty).expect("quantize");
    // file order: [cols, rows]
    w.add_tensor(
        name,
        vec![cols as u64, rows as u64],
        GgmlType::from_u32(ggml_type_id(ty)),
        packed,
    );
}

fn ggml_type_id(t: QuantType) -> u32 {
    match t {
        QuantType::F32 => 0,
        QuantType::Fp16 => 1,
        QuantType::Bf16 => 30,
        QuantType::Q4_0 => 2,
        QuantType::Q4_1 => 3,
        QuantType::Q5_0 => 6,
        QuantType::Q5_1 => 7,
        QuantType::Q8_0 => 8,
        other => panic!("{other} cannot be written directly; quantize with llama-quantize"),
    }
}

pub(crate) fn write_tokenizer(w: &mut GgufWriter, vocab: usize) {
    w.add_str("tokenizer.ggml.model", "llama");
    let tokens: Vec<String> = (0..vocab).map(|i| format!("<t{i}>")).collect();
    w.add_strings("tokenizer.ggml.tokens", &tokens);
    w.add_metadata(
        "tokenizer.ggml.scores",
        GgufValue::Array((0..vocab).map(|_| GgufValue::F32(-10.0)).collect()),
    );
    w.add_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(
            (0..vocab)
                .map(|i| GgufValue::I32(if i < 3 { 3 } else { 1 }))
                .collect(),
        ),
    );
    w.add_u32("tokenizer.ggml.bos_token_id", 1);
    w.add_u32("tokenizer.ggml.eos_token_id", 2);
}

/// Write a synthetic model. `weight_type` applies to the matrices that are
/// multiples of 32 elements; norms stay F32.
pub fn write_model(
    path: impl AsRef<Path>,
    spec: &Spec,
    weight_type: QuantType,
    seed: u64,
) -> Result<()> {
    let mut w = GgufWriter::new();
    let a = spec.arch;
    w.add_str("general.architecture", a);
    w.add_u32("general.file_type", 0);
    w.add_str("general.name", format!("synthetic-{a}"));
    w.add_u32(format!("{a}.block_count"), spec.num_layers as u32);
    w.add_u32(format!("{a}.context_length"), spec.context as u32);
    w.add_u32(format!("{a}.embedding_length"), spec.hidden as u32);
    w.add_u32(format!("{a}.feed_forward_length"), spec.intermediate as u32);
    w.add_u32(format!("{a}.attention.head_count"), spec.heads as u32);
    w.add_u32(format!("{a}.attention.head_count_kv"), spec.kv_heads as u32);
    w.add_u32(
        format!("{a}.attention.key_length"),
        (spec.hidden / spec.heads) as u32,
    );
    w.add_u32(
        format!("{a}.attention.value_length"),
        (spec.hidden / spec.heads) as u32,
    );
    w.add_f32(format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
    w.add_f32(format!("{a}.rope.freq_base"), 1_000_000.0);
    w.add_u32(format!("{a}.vocab_size"), spec.vocab as u32);
    if spec.num_experts > 0 {
        w.add_u32(format!("{a}.expert_count"), spec.num_experts as u32);
        w.add_u32(
            format!("{a}.expert_used_count"),
            spec.experts_per_tok as u32,
        );
        w.add_u32(
            format!("{a}.expert_feed_forward_length"),
            spec.expert_ffn as u32,
        );
        w.add_u32(
            format!("{a}.expert_shared_feed_forward_length"),
            spec.shared_ffn as u32,
        );
    }
    write_tokenizer(&mut w, spec.vocab);
    let mut rng = Rng::new(seed);
    let h = spec.hidden;
    let ty = weight_type;
    let norm = |rng: &mut Rng, n: usize| -> Vec<f32> {
        (0..n).map(|_| 1.0 + rng.normal() * 0.1).collect()
    };
    add_matrix(
        &mut w,
        "token_embd.weight",
        spec.vocab,
        h,
        &rand_matrix(&mut rng, spec.vocab, h, 0.05),
        ty,
    );
    w.add_tensor(
        "output_norm.weight".to_string(),
        vec![h as u64],
        GgmlType::F32,
        norm(&mut rng, h)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    add_matrix(
        &mut w,
        "output.weight",
        spec.vocab,
        h,
        &rand_matrix(&mut rng, spec.vocab, h, 0.05),
        ty,
    );
    for l in 0..spec.num_layers {
        let p = format!("blk.{l}");
        let f32t = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        w.add_tensor(
            format!("{p}.attn_norm.weight"),
            vec![h as u64],
            GgmlType::F32,
            f32t(&norm(&mut rng, h)),
        );
        let (qo, ko, vo) = (
            h,
            spec.kv_heads * (h / spec.heads),
            spec.kv_heads * (h / spec.heads),
        );
        add_matrix(
            &mut w,
            &format!("{p}.attn_q.weight"),
            qo,
            h,
            &rand_matrix(&mut rng, qo, h, 0.05),
            ty,
        );
        add_matrix(
            &mut w,
            &format!("{p}.attn_k.weight"),
            ko,
            h,
            &rand_matrix(&mut rng, ko, h, 0.05),
            ty,
        );
        add_matrix(
            &mut w,
            &format!("{p}.attn_v.weight"),
            vo,
            h,
            &rand_matrix(&mut rng, vo, h, 0.05),
            ty,
        );
        let hd = h / spec.heads;
        if spec.arch == "qwen3" || spec.arch == "qwen3moe" {
            w.add_tensor(
                format!("{p}.attn_q_norm.weight"),
                vec![hd as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, hd)),
            );
            w.add_tensor(
                format!("{p}.attn_k_norm.weight"),
                vec![hd as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, hd)),
            );
        }
        add_matrix(
            &mut w,
            &format!("{p}.attn_output.weight"),
            h,
            h,
            &rand_matrix(&mut rng, h, h, 0.05),
            ty,
        );
        w.add_tensor(
            format!("{p}.ffn_norm.weight"),
            vec![h as u64],
            GgmlType::F32,
            f32t(&norm(&mut rng, h)),
        );
        if spec.num_experts == 0 {
            add_matrix(
                &mut w,
                &format!("{p}.ffn_gate.weight"),
                spec.intermediate,
                h,
                &rand_matrix(&mut rng, spec.intermediate, h, 0.05),
                ty,
            );
            add_matrix(
                &mut w,
                &format!("{p}.ffn_up.weight"),
                spec.intermediate,
                h,
                &rand_matrix(&mut rng, spec.intermediate, h, 0.05),
                ty,
            );
            add_matrix(
                &mut w,
                &format!("{p}.ffn_down.weight"),
                h,
                spec.intermediate,
                &rand_matrix(&mut rng, h, spec.intermediate, 0.05),
                ty,
            );
        } else {
            // router in F32 so that routing itself adds no quantization noise
            add_matrix(
                &mut w,
                &format!("{p}.ffn_gate_inp.weight"),
                spec.num_experts,
                h,
                &rand_matrix(&mut rng, spec.num_experts, h, 0.5),
                QuantType::F32,
            );
            let (e, f) = (spec.num_experts, spec.expert_ffn);
            // expert-major 3-D tensors: [hidden, ffn, experts]
            let packed = gguf::writer::quantize_matrix(&rand_matrix(&mut rng, e * f, h, 0.05), ty)?;
            w.add_tensor(
                format!("{p}.ffn_gate_exps.weight"),
                vec![h as u64, f as u64, e as u64],
                GgmlType::from_u32(ggml_type_id(ty)),
                packed,
            );
            let packed = gguf::writer::quantize_matrix(&rand_matrix(&mut rng, e * f, h, 0.05), ty)?;
            w.add_tensor(
                format!("{p}.ffn_up_exps.weight"),
                vec![h as u64, f as u64, e as u64],
                GgmlType::from_u32(ggml_type_id(ty)),
                packed,
            );
            let packed = gguf::writer::quantize_matrix(&rand_matrix(&mut rng, e * h, f, 0.05), ty)?;
            w.add_tensor(
                format!("{p}.ffn_down_exps.weight"),
                vec![f as u64, h as u64, e as u64],
                GgmlType::from_u32(ggml_type_id(ty)),
                packed,
            );
            if spec.shared_ffn > 0 {
                let s = spec.shared_ffn;
                // per-token sigmoid gate of the shared expert: [1, hidden]
                w.add_tensor(
                    format!("{p}.ffn_gate_inp_shexp.weight"),
                    vec![h as u64],
                    GgmlType::F32,
                    f32t(&rand_matrix(&mut rng, 1, h, 0.5)),
                );
                add_matrix(
                    &mut w,
                    &format!("{p}.ffn_gate_shexp.weight"),
                    s,
                    h,
                    &rand_matrix(&mut rng, s, h, 0.05),
                    ty,
                );
                add_matrix(
                    &mut w,
                    &format!("{p}.ffn_up_shexp.weight"),
                    s,
                    h,
                    &rand_matrix(&mut rng, s, h, 0.05),
                    ty,
                );
                add_matrix(
                    &mut w,
                    &format!("{p}.ffn_down_shexp.weight"),
                    h,
                    s,
                    &rand_matrix(&mut rng, h, s, 0.05),
                    ty,
                );
            }
        }
    }
    w.write_to(path)?;
    Ok(())
}

/// Convenience for tests: load a synthetic spec directly (no file).
pub fn spec_engine_config(spec: &Spec) -> EngineConfig {
    spec.engine_config()
}

#[allow(dead_code)]
fn _unused(_b: Arc<dyn engine_core::ComputeBackend>) {}

/// Qwen4 (`qwen4exp`) test model: hyper-connections, 3 gated-DeltaNet layers
/// + 1 full-attention layer, PLE on layer 0, MoE with a shared expert.
///
/// Layout notes follow llama.cpp's loader (`src/models/qwen4exp.cpp`):
/// per-head interleaved `attn_q = [q_h | gate_h]`, merged
/// `attn_qkv_gate = [wqkv | wqkv_gate]`, `ssm_beta_alpha = [beta | alpha]`,
/// `hc_*_down_inject = [down | inject]`, norm gammas folded to `1 + w`,
/// `ssm_a = -exp(A_log)`.
pub fn write_qwen4(
    path: impl AsRef<Path>,
    weight_type: QuantType,
    seed: u64,
) -> Result<(usize, Qwen4Shape)> {
    write_qwen4_with(path, &Qwen4Shape::default(), weight_type, seed)
}

/// `write_qwen4` with an explicit shape (feature toggles for bisecting).
#[allow(clippy::too_many_arguments)]
pub fn write_qwen4_with(
    path: impl AsRef<Path>,
    sh: &Qwen4Shape,
    weight_type: QuantType,
    seed: u64,
) -> Result<(usize, Qwen4Shape)> {
    use gguf::{GgmlType, GgufValue, GgufWriter};
    let sh = sh.clone();
    let mut w = GgufWriter::new();
    let a = "qwen4exp";
    fn u32k(w: &mut GgufWriter, k: String, v: u32) {
        w.add_u32(k, v);
    }
    u32k(&mut w, format!("{a}.block_count"), sh.layers as u32);
    u32k(&mut w, format!("{a}.context_length"), 512);
    u32k(&mut w, format!("{a}.embedding_length"), sh.n as u32);
    u32k(&mut w, format!("{a}.attention.head_count"), sh.heads as u32);
    u32k(
        &mut w,
        format!("{a}.attention.head_count_kv"),
        sh.kv_heads as u32,
    );
    u32k(&mut w, format!("{a}.attention.key_length"), sh.dh as u32);
    u32k(&mut w, format!("{a}.attention.value_length"), sh.dh as u32);
    w.add_f32(format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
    w.add_f32(format!("{a}.rope.freq_base"), 1_000_000.0);
    u32k(
        &mut w,
        format!("{a}.rope.dimension_count"),
        (sh.dh / 4) as u32,
    ); // partial rotary: a quarter of each head
    w.add_metadata(
        format!("{a}.rope.dimension_sections"),
        // sections whose every sector selects the t/h/w component (so the
        // engine's "all components equal the text position" holds exactly);
        // t/h/w split the rotated pairs (dh/8 of them), e gets none
        GgufValue::Array({
            let pairs = (sh.dh / 8) as u32;
            let a = pairs.div_ceil(3);
            vec![
                GgufValue::U32(a),
                GgufValue::U32(a),
                GgufValue::U32(pairs - 2 * a),
                GgufValue::U32(0),
            ]
        }),
    );
    if sh.dense {
        u32k(&mut w, format!("{a}.feed_forward_length"), sh.ffn as u32);
    }
    u32k(
        &mut w,
        format!("{a}.expert_count"),
        if sh.dense { 0 } else { sh.experts as u32 },
    );
    u32k(
        &mut w,
        format!("{a}.expert_used_count"),
        if sh.dense { 0 } else { 2 },
    );
    u32k(
        &mut w,
        format!("{a}.expert_feed_forward_length"),
        sh.ffn as u32,
    );
    u32k(
        &mut w,
        format!("{a}.expert_shared_feed_forward_length"),
        sh.shexp as u32,
    );
    u32k(&mut w, format!("{a}.hyper_connection.count"), sh.hc as u32);
    u32k(
        &mut w,
        format!("{a}.hyper_connection.low_rank"),
        sh.hc_lr as u32,
    );
    // the indexer keys take the model's partial rotary, so they are at
    // least rope.dimension_count wide
    let idx_dim = (sh.dh / 4).max(32);
    let idx_heads = 2;
    u32k(
        &mut w,
        format!("{a}.attention.indexer.head_count"),
        idx_heads as u32,
    );
    u32k(
        &mut w,
        format!("{a}.attention.indexer.key_length"),
        idx_dim as u32,
    );
    u32k(&mut w, format!("{a}.attention.indexer.top_k"), 64);
    w.add_metadata(
        format!("{a}.attention.compress_ratios"),
        GgufValue::Array(vec![GgufValue::U32(sh.compress); sh.layers]),
    );
    u32k(&mut w, format!("{a}.ssm.conv_kernel"), sh.d_conv as u32);
    u32k(
        &mut w,
        format!("{a}.ssm.inner_size"),
        (sh.h * sh.d_state) as u32,
    );
    u32k(&mut w, format!("{a}.ssm.state_size"), sh.d_state as u32);
    u32k(&mut w, format!("{a}.ssm.time_step_rank"), sh.h as u32);
    u32k(
        &mut w,
        format!("{a}.ssm.group_count"),
        sh.hk.unwrap_or(sh.h) as u32,
    );
    u32k(
        &mut w,
        format!("{a}.full_attention_interval"),
        sh.interval.max(1) as u32,
    );
    if let Some(pat) = &sh.pattern {
        w.add_metadata(
            format!("{a}.attention.recurrent_layers"),
            GgufValue::Array(pat.iter().map(|&r| GgufValue::U32(r as u32)).collect()),
        );
    } else if sh.interval == 0 {
        // every layer recurrent (the interval itself must stay > 0)
        w.add_metadata(
            format!("{a}.attention.recurrent_layers"),
            GgufValue::Array(vec![GgufValue::U32(1); sh.layers]),
        );
    }
    u32k(&mut w, format!("{a}.nextn_predict_layers"), 0);
    u32k(&mut w, format!("{a}.vocab_size"), sh.vocab as u32);
    w.add_str("general.architecture", a);
    // PLE on layer 0
    let ple_layer = (0..sh.layers)
        .find(|&l| {
            sh.pattern
                .as_ref()
                .map(|p| p[l])
                .unwrap_or(sh.interval == 0 || (l + 1) % sh.interval.max(1) != 0)
        })
        .unwrap_or(0);
    w.add_metadata(
        format!("{a}.ple.layers"),
        GgufValue::Array(if sh.with_ple {
            vec![GgufValue::U32(ple_layer as u32)]
        } else {
            vec![]
        }),
    );
    u32k(&mut w, format!("{a}.ple.ngram_size"), sh.ple_ngram as u32);
    u32k(
        &mut w,
        format!("{a}.ple.heads_per_ngram"),
        sh.ple_heads_per_ngram as u32,
    );
    u32k(&mut w, format!("{a}.ple.conv_kernel"), sh.ple_conv as u32);
    u32k(&mut w, format!("{a}.ple.eos_token_id"), 2);
    u32k(
        &mut w,
        format!("{a}.embedding_length_per_layer_input"),
        sh.ple_dim as u32,
    );
    let n_heads = (sh.ple_ngram - 1) * sh.ple_heads_per_ngram;
    w.add_metadata(
        format!("{a}.ple.layer_multipliers"),
        GgufValue::Array(
            (0..sh.ple_ngram)
                .map(|i| GgufValue::U64(1_000_003 + i as u64 * 7919))
                .collect(),
        ),
    );
    w.add_metadata(
        format!("{a}.ple.head_offsets"),
        GgufValue::Array(
            (0..n_heads)
                .map(|i| GgufValue::U64(i as u64 * (sh.ple_rows as u64 / n_heads as u64)))
                .collect(),
        ),
    );
    w.add_metadata(
        format!("{a}.ple.head_vocab_sizes"),
        GgufValue::Array(vec![
            GgufValue::U64(sh.ple_rows as u64 / n_heads as u64);
            n_heads
        ]),
    );
    // tokenizer (dummy SPM)
    w.add_str("tokenizer.ggml.model", "llama");
    w.add_strings(
        "tokenizer.ggml.tokens",
        &(0..sh.vocab).map(|i| format!("<t{i}>")).collect::<Vec<_>>(),
    );
    w.add_metadata(
        "tokenizer.ggml.scores",
        GgufValue::Array((0..sh.vocab).map(|_| GgufValue::F32(-10.0)).collect()),
    );
    w.add_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(
            (0..sh.vocab)
                .map(|i| GgufValue::I32(if i < 3 { 3 } else { 1 }))
                .collect(),
        ),
    );
    u32k(&mut w, "tokenizer.ggml.bos_token_id".to_string(), 1);
    u32k(&mut w, "tokenizer.ggml.eos_token_id".to_string(), 2);

    let mut rng = Rng::new(seed);
    let ty = weight_type;
    let f32t = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    // zero_mode: 0 none, 1 all, 2 attention side (DeltaNet+GQA+PLE), 3 FFN side,
    // or a bitmask (+16): 1 FFN, 2 DeltaNet, 4 GQA, 8 PLE
    let bits = if sh.zero_mode >= 16 {
        sh.zero_mode - 16
    } else {
        match sh.zero_mode {
            1 => 15,
            2 => 14,
            3 => 1,
            _ => 0,
        }
    };
    let zero_ffn = bits & 1 != 0;
    let zero_ssm = bits & 2 != 0;
    let zero_gqa = bits & 4 != 0;
    let zero_ple = bits & 8 != 0;
    let zero_attn = zero_ssm && zero_gqa && zero_ple;
    let zero_layers = zero_attn && zero_ffn;
    let zero_ple_key = zero_ple;
    let zero_ple_conv = zero_ple;
    let zero_ple_value = zero_ple;
    fn mat0(
        rng: &mut Rng,
        w: &mut GgufWriter,
        name: String,
        rows: usize,
        cols: usize,
        scale: f32,
        ty: QuantType,
        zero: bool,
    ) -> Result<()> {
        let data = if zero {
            vec![0f32; rows * cols]
        } else {
            rand_matrix(rng, rows, cols, scale)
        };
        let packed = gguf::writer::quantize_matrix(&data, ty)?;
        w.add_tensor(
            name,
            vec![cols as u64, rows as u64],
            GgmlType::from_u32(ggml_type_id(ty)),
            packed,
        );
        Ok(())
    }
    let norm = |rng: &mut Rng, n: usize| -> Vec<f32> {
        (0..n).map(|_| 1.0 + rng.normal() * 0.1).collect()
    };
    mat0(
        &mut rng,
        &mut w,
        "token_embd.weight".into(),
        sh.vocab,
        sh.n,
        0.05,
        ty,
        zero_layers,
    )?;
    mat0(
        &mut rng,
        &mut w,
        "output.weight".into(),
        sh.vocab,
        sh.n,
        0.05,
        ty,
        zero_layers,
    )?;
    // head mixer (no inject)
    w.add_tensor(
        "output_hc_norm.weight".to_string(),
        vec![sh.n as u64, sh.hc as u64],
        GgmlType::F32,
        f32t(&norm(&mut rng, sh.hc * sh.n)).to_vec(),
    );
    mat0(
        &mut rng,
        &mut w,
        "output_hc_down.weight".into(),
        sh.hc_lr,
        sh.hc * sh.n,
        0.05,
        ty,
        zero_layers,
    )?;
    mat0(
        &mut rng,
        &mut w,
        "output_hc_up.weight".into(),
        sh.hc * sh.n,
        sh.hc_lr,
        0.05,
        ty,
        zero_layers,
    )?;
    // PLE table (only when a layer uses it: unused tensors are refused)
    if sh.with_ple {
        mat0(
            &mut rng,
            &mut w,
            "per_layer_token_embd.weight".into(),
            sh.ple_rows,
            sh.ple_dim,
            0.05,
            ty,
            zero_layers,
        )?;
    }
    let (hd, hk, hv) = (sh.d_state, sh.hk.unwrap_or(sh.h), sh.h);
    for l in 0..sh.layers {
        let p = format!("blk.{l}");
        for which in ["attn", "ffn"] {
            w.add_tensor(
                format!("{p}.hc_{which}_norm.weight"),
                vec![sh.n as u64, sh.hc as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, sh.hc * sh.n)).to_vec(),
            );
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.hc_{which}_down_inject.weight"),
                sh.hc_lr + sh.hc,
                sh.hc * sh.n,
                0.05,
                ty,
                zero_layers,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.hc_{which}_up.weight"),
                sh.hc * sh.n,
                sh.hc_lr,
                0.05,
                ty,
                zero_layers,
            )?;
        }
        let is_attn = sh
            .pattern
            .as_ref()
            .map(|p| !p[l])
            .unwrap_or(sh.interval > 0 && (l + 1) % sh.interval == 0);
        if is_attn {
            // full attention: attn_q rows interleaved [q_h | gate_h]
            let (qg, k, v) = (
                2 * sh.dh * sh.heads,
                sh.dh * sh.kv_heads,
                sh.dh * sh.kv_heads,
            );
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.attn_q.weight"),
                qg,
                sh.n,
                0.05,
                ty,
                zero_gqa,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.attn_k.weight"),
                k,
                sh.n,
                0.05,
                ty,
                zero_gqa,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.attn_v.weight"),
                v,
                sh.n,
                0.05,
                ty,
                zero_gqa,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.attn_output.weight"),
                sh.n,
                sh.dh * sh.heads,
                0.05,
                ty,
                zero_gqa,
            )?;
            // indexer tensors are mandatory in the file; unused with compress ratio 0
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.indexer.q_proj.weight"),
                idx_dim * idx_heads,
                sh.n,
                0.05,
                ty,
                zero_gqa,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.indexer.k_proj.weight"),
                idx_dim,
                sh.n,
                0.05,
                ty,
                zero_gqa,
            )?;
            w.add_tensor(
                format!("{p}.indexer.q_norm.weight"),
                vec![idx_dim as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, idx_dim)).to_vec(),
            );
            w.add_tensor(
                format!("{p}.indexer.k_norm.weight"),
                vec![idx_dim as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, idx_dim)).to_vec(),
            );
            w.add_tensor(
                format!("{p}.attn_q_norm.weight"),
                vec![sh.dh as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, sh.dh)).to_vec(),
            );
            w.add_tensor(
                format!("{p}.attn_k_norm.weight"),
                vec![sh.dh as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, sh.dh)).to_vec(),
            );
        } else {
            // gated DeltaNet: qkv = [q(H*D) | k(H*D) | v(H*D)], gate z (H*D)
            // NOTE: despite the "attn_" name this is the DeltaNet block's weight,
            // so it follows zero_ssm (not zero_gqa).
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.attn_qkv_gate.weight"),
                (2 * hk + 2 * hv) * hd,
                sh.n,
                0.05,
                ty,
                zero_ssm,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ssm_conv1d.weight"),
                (2 * hk + hv) * hd,
                sh.d_conv,
                0.2,
                QuantType::F32,
                zero_ssm,
            )?;
            let dt: Vec<f32> = (0..hv).map(|_| rng.normal() * 0.1).collect();
            w.add_tensor(
                format!("{p}.ssm_dt.bias"),
                vec![hv as u64],
                GgmlType::F32,
                f32t(&dt).to_vec(),
            );
            let a_log: Vec<f32> = (0..hv).map(|_| -(rng.normal() * 0.3 + 1.0).exp()).collect(); // folded -exp(A_log)
            w.add_tensor(
                format!("{p}.ssm_a"),
                vec![hv as u64],
                GgmlType::F32,
                f32t(&a_log).to_vec(),
            );
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ssm_beta_alpha.weight"),
                2 * hv,
                sh.n,
                0.5,
                QuantType::F32,
                zero_ssm,
            )?;
            w.add_tensor(
                format!("{p}.ssm_norm.weight"),
                vec![hd as u64],
                GgmlType::F32,
                f32t(&norm(&mut rng, hd)).to_vec(),
            );
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ssm_out.weight"),
                sh.n,
                hv * hd,
                0.05,
                ty,
                zero_ssm,
            )?;
        }
        if l == ple_layer && sh.with_ple {
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ple_key.weight"),
                sh.hc * sh.n,
                sh.ple_dim * n_heads,
                0.05,
                ty,
                zero_ple_key,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ple_value.weight"),
                sh.n,
                sh.ple_dim * n_heads,
                0.05,
                ty,
                zero_ple_value,
            )?;
            for nm in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                w.add_tensor(
                    format!("{p}.{nm}.weight"),
                    vec![sh.n as u64, sh.hc as u64],
                    GgmlType::F32,
                    f32t(&norm(&mut rng, sh.hc * sh.n)).to_vec(),
                );
            }
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ple_conv1d.weight"),
                sh.hc * sh.n,
                sh.ple_conv,
                0.2,
                QuantType::F32,
                zero_ple_conv,
            )?;
        }
        // MoE + shared expert (sigmoid gate)
        if sh.dense {
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ffn_gate.weight"),
                sh.ffn,
                sh.n,
                0.05,
                ty,
                zero_ffn,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ffn_up.weight"),
                sh.ffn,
                sh.n,
                0.05,
                ty,
                zero_ffn,
            )?;
            mat0(
                &mut rng,
                &mut w,
                format!("{p}.ffn_down.weight"),
                sh.n,
                sh.ffn,
                0.05,
                ty,
                zero_ffn,
            )?;
            continue;
        }
        mat0(
            &mut rng,
            &mut w,
            format!("{p}.ffn_gate_inp.weight"),
            sh.experts,
            sh.n,
            0.5,
            QuantType::F32,
            zero_ffn,
        )?;
        let (e, f) = (sh.experts, sh.ffn);
        for (nm, dims, rows, cols) in [
            ("ffn_gate_exps", [sh.n, f, e], e * f, sh.n),
            ("ffn_up_exps", [sh.n, f, e], e * f, sh.n),
            ("ffn_down_exps", [f, sh.n, e], e * sh.n, f),
        ] {
            let data = rand_matrix(&mut rng, rows, cols, 0.05);
            let packed = gguf::writer::quantize_matrix(&data, ty)?;
            w.add_tensor(
                format!("{p}.{nm}.weight"),
                dims.iter().map(|&x| x as u64).collect(),
                GgmlType::from_u32(ggml_type_id(ty)),
                packed,
            );
        }
        mat0(
            &mut rng,
            &mut w,
            format!("{p}.ffn_gate_shexp.weight"),
            sh.shexp,
            sh.n,
            0.05,
            ty,
            zero_ffn,
        )?;
        mat0(
            &mut rng,
            &mut w,
            format!("{p}.ffn_up_shexp.weight"),
            sh.shexp,
            sh.n,
            0.05,
            ty,
            zero_ffn,
        )?;
        mat0(
            &mut rng,
            &mut w,
            format!("{p}.ffn_down_shexp.weight"),
            sh.n,
            sh.shexp,
            0.05,
            ty,
            zero_ffn,
        )?;
        mat0(
            &mut rng,
            &mut w,
            format!("{p}.ffn_gate_inp_shexp.weight"),
            1,
            sh.n,
            0.5,
            QuantType::F32,
            zero_ffn,
        )?;
    }
    w.write_to(path)?;
    Ok((sh.layers, sh))
}

#[derive(Clone, Debug)]
pub struct Qwen4Shape {
    pub layers: usize,
    pub n: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dh: usize,
    pub h: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub experts: usize,
    pub ffn: usize,
    pub shexp: usize,
    pub vocab: usize,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_dim: usize,
    pub ple_rows: usize,
    /// Every `interval`-th layer is full attention (4 = layers 0-2 recurrent).
    pub interval: usize,
    pub with_ple: bool,
    pub with_shared: bool,
    /// Dense SwiGLU FFN instead of MoE.
    pub dense: bool,
    /// Which layer weights are zeroed (bisecting against the oracle):
    /// 0 none, 1 all, 2 attention/DeltaNet side, 3 FFN side.
    pub zero_mode: u8,
    /// Explicit per-layer pattern (true = recurrent); overrides `interval`.
    pub pattern: Option<Vec<bool>>,
    /// Key heads of the linear attention (`ssm.group_count`); `None` = `h`.
    /// Fewer than `h` exercises the tiled V-head order.
    pub hk: Option<usize>,
    /// `attention.compress_ratios` of every layer (0 = dense attention;
    /// nonzero turns the attention layers into QSA layers).
    pub compress: u32,
}

impl Default for Qwen4Shape {
    fn default() -> Self {
        Self {
            layers: 4,
            n: 256,
            hc: 4,
            hc_lr: 64,
            heads: 8,
            kv_heads: 2,
            dh: 32,
            h: 4,
            d_state: 32,
            d_conv: 4,
            experts: 4,
            ffn: 256,
            shexp: 128,
            vocab: 320,
            ple_ngram: 3,
            ple_heads_per_ngram: 2,
            ple_conv: 3,
            ple_dim: 64,
            ple_rows: 256,
            interval: 4,
            with_ple: true,
            with_shared: true,
            dense: false,
            zero_mode: 0,
            pattern: None,
            hk: None,
            compress: 0,
        }
    }
}

#[cfg(test)]
mod qwen4_tests {
    #[test]
    fn writes_qwen4() {
        let dir = std::env::temp_dir().join(format!("q4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("q4.gguf");
        let r = super::write_qwen4(&p, engine_core::QuantType::F32, 1);
        eprintln!(
            "result {:?} size {:?}",
            r.as_ref().err(),
            std::fs::metadata(&p).map(|m| m.len())
        );
        r.unwrap();
        let f = gguf::GgufFile::open(&p).unwrap();
        eprintln!("{} tensors", f.tensors.len());
        let cfg = gguf::read_model_config(&f).unwrap();
        eprintln!(
            "{:?}",
            cfg.qwen4.as_ref().map(|q| (
                q.hc_count,
                q.ssm_num_v_heads,
                q.is_recurrent.clone(),
                q.mtp_block
            ))
        );
    }
}
