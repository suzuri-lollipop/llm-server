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
            max_position_embeddings: self.context,
            head_dim: self.hidden / self.heads,
            num_experts: self.num_experts,
            num_experts_per_tok: self.experts_per_tok,
            shared_expert_intermediate_size: self.shared_ffn,
            normalize_expert_weights: self.arch != "qwen2moe",
            tie_word_embeddings: false,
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

fn write_tokenizer(w: &mut GgufWriter, vocab: usize) {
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
