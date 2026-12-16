//! Synthetic `deepseek41` (DeepSeek-V4.1-Flash) GGUF writer for oracle,
//! scheduler, and CUDA-vs-CPU verification tests.
//!
//! Exercises every component of DeepSeek-V4.1-Flash-1214 in tiny dimensions:
//! - Single-pass mHC (`hc = 4`, 20-iter Sinkhorn-Knopp)
//! - Single-KV MQA (`K = V`, `N_kv = 1`) with attention sinks + De-RoPE
//! - Layer 0 plain window (`ratio = 0`, plain RoPE 10000)
//! - Layers 1–2 compressed KV (`ratio = 2`, YaRN RoPE 160000, shared KV/top-k)
//! - Layers 3–5 compressed KV (`ratio = 1`, YaRN RoPE 160000, 2-level candidate
//!   block indexer with `candidate_source_layer = 3`, level-2 indexer at layer 4)
//! - Engram at layers `[1, 4]` with 4-gram blocked-latch hash (including a dead token)
//! - `sqrt(softplus(z))` MoE router + clamped SwiGLU on routed and shared experts

use engine_core::{QuantType, Result};
use gguf::{GgmlType, GgufValue, GgufWriter};

use crate::synthetic::Rng;

#[derive(Clone, Debug)]
pub struct DeepSeek41Shape {
    pub layers: usize,
    pub n: usize,
    pub hc: usize,
    pub sinkhorn_iters: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub window: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub cand_block_size: usize,
    pub cand_top_k_blocks: usize,
    pub experts: usize,
    pub used: usize,
    pub expert_ffn: usize,
    pub vocab: usize,
    pub engram_layers: Vec<usize>,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub idx_source_layers: Vec<usize>,
    pub cand_source_layer: Option<usize>,
}

impl Default for DeepSeek41Shape {
    fn default() -> Self {
        Self {
            layers: 6,
            n: 64,
            hc: 4,
            sinkhorn_iters: 20,
            heads: 4,
            head_dim: 32,
            rope: 8,
            q_lora: 32,
            o_groups: 2,
            o_lora: 32,
            window: 8,
            idx_heads: 8,
            idx_dim: 32,
            top_k: 6,
            cand_block_size: 4,
            cand_top_k_blocks: 3,
            experts: 6,
            used: 2,
            expert_ffn: 32,
            vocab: 256,
            engram_layers: vec![1, 4],
            compress_ratios: vec![0, 2, 2, 1, 1, 1],
            kv_source_layers: vec![1, 3],
            idx_source_layers: vec![1, 3, 4],
            cand_source_layer: Some(3),
        }
    }
}

struct W<'a> {
    w: &'a mut GgufWriter,
    rng: Rng,
    quant: QuantType,
}

impl W<'_> {
    fn mat(&mut self, name: String, dims: Vec<u64>, fan_in: f32) {
        let n: usize = dims.iter().product::<u64>() as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.rng.normal() / fan_in.sqrt());
        }
        let matmul_operand = [
            "attn_q_a.",
            "attn_q_b.",
            "attn_kv.",
            "attn_output_a.",
            "attn_output_b.",
            "attn_compressor_kv.",
            "attn_compressor_gate.",
            "indexer.attn_k.",
            "indexer.attn_q_b.",
            "indexer.proj.",
            "ffn_gate_exps.",
            "ffn_up_exps.",
            "ffn_down_exps.",
            "ffn_gate_shexp.",
            "ffn_up_shexp.",
            "ffn_down_shexp.",
            "hc_attn_fn.",
            "hc_ffn_fn.",
            "engram_kv.",
            "token_embd.",
            "output.",
        ]
        .iter()
        .any(|m| name.contains(m));
        let keep_f32 = self.quant == QuantType::F32
            || !dims[0].is_multiple_of(self.quant.block_size() as u64)
            || !matmul_operand
            || name.contains("ffn_gate_inp.");
        let (ty, data) = if keep_f32 {
            let mut b = Vec::with_capacity(n * 4);
            for x in &v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (GgmlType::F32, b)
        } else {
            let ty = match self.quant {
                QuantType::Q8_0 => GgmlType::Q8_0,
                QuantType::Q4_0 => GgmlType::Q4_0,
                QuantType::Mxfp4 => GgmlType::Mxfp4,
                _ => GgmlType::F32,
            };
            let data = if ty == GgmlType::F32 {
                v.iter().flat_map(|x| x.to_le_bytes()).collect()
            } else {
                gguf::writer::quantize_matrix(&v, self.quant).expect("quantize")
            };
            (ty, data)
        };
        self.w.add_tensor(name, dims, ty, data);
    }

    fn ones(&mut self, name: String, n: usize) {
        let data: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        self.w.add_tensor(name, vec![n as u64], GgmlType::F32, data);
    }

    fn vec(&mut self, name: String, dims: Vec<u64>, scale: f32) {
        let n: usize = dims.iter().product::<u64>() as usize;
        let data: Vec<u8> = (0..n)
            .flat_map(|_| (self.rng.normal() * scale).to_le_bytes())
            .collect();
        self.w.add_tensor(name, dims, GgmlType::F32, data);
    }
}

pub fn write_deepseek41(
    path: impl AsRef<std::path::Path>,
    sh: &DeepSeek41Shape,
    quant: QuantType,
    seed: u64,
) -> Result<()> {
    let mut w = GgufWriter::new();
    let a = "deepseek41";
    w.add_str("general.architecture", a);
    let u32k = |w: &mut GgufWriter, k: &str, v: usize| {
        w.add_u32(format!("{a}.{k}"), v as u32);
    };
    let u32_arr = |w: &mut GgufWriter, k: &str, vals: &[usize]| {
        w.add_metadata(
            format!("{a}.{k}"),
            GgufValue::Array(vals.iter().map(|&v| GgufValue::U32(v as u32)).collect()),
        );
    };

    u32k(&mut w, "block_count", sh.layers);
    u32k(&mut w, "context_length", 512);
    u32k(&mut w, "embedding_length", sh.n);
    u32k(&mut w, "vocab_size", sh.vocab);
    u32k(&mut w, "attention.head_count", sh.heads);
    u32k(&mut w, "attention.head_count_kv", 1);
    u32k(&mut w, "attention.key_length", sh.head_dim);
    u32k(&mut w, "attention.value_length", sh.head_dim);
    u32k(&mut w, "attention.q_lora_rank", sh.q_lora);
    u32k(&mut w, "attention.sliding_window", sh.window);
    u32k(&mut w, "attention.output_group_count", sh.o_groups);
    u32k(&mut w, "attention.output_lora_rank", sh.o_lora);
    w.add_f32(format!("{a}.attention.layer_norm_rms_epsilon"), 1e-20);
    w.add_f32(format!("{a}.attention.compress_rope_freq_base"), 160_000.0);
    u32_arr(&mut w, "attention.compress_ratios", &sh.compress_ratios);
    u32_arr(&mut w, "attention.kv_source_layers", &sh.kv_source_layers);
    u32_arr(
        &mut w,
        "attention.indexer.source_layers",
        &sh.idx_source_layers,
    );
    u32k(&mut w, "attention.indexer.head_count", sh.idx_heads);
    u32k(&mut w, "attention.indexer.key_length", sh.idx_dim);
    u32k(&mut w, "attention.indexer.top_k", sh.top_k);
    if let Some(cs) = sh.cand_source_layer {
        w.add_metadata(
            format!("{a}.attention.indexer.candidate_source_layer"),
            GgufValue::I32(cs as i32),
        );
        u32k(
            &mut w,
            "attention.indexer.candidate_block_size",
            sh.cand_block_size,
        );
        u32k(
            &mut w,
            "attention.indexer.candidate_top_k_blocks",
            sh.cand_top_k_blocks,
        );
    }

    u32k(&mut w, "rope.dimension_count", sh.rope);
    w.add_f32(format!("{a}.rope.freq_base"), 10_000.0);
    w.add_str(format!("{a}.rope.scaling.type"), "yarn");
    w.add_f32(format!("{a}.rope.scaling.factor"), 4.0);
    u32k(&mut w, "rope.scaling.original_context_length", 128);
    w.add_f32(format!("{a}.rope.scaling.yarn_ext_factor"), 1.0);
    w.add_f32(format!("{a}.rope.scaling.yarn_beta_fast"), 32.0);
    w.add_f32(format!("{a}.rope.scaling.yarn_beta_slow"), 1.0);

    u32k(&mut w, "hyper_connection.count", sh.hc);
    u32k(
        &mut w,
        "hyper_connection.sinkhorn_iterations",
        sh.sinkhorn_iters,
    );
    w.add_f32(format!("{a}.hyper_connection.epsilon"), 1e-6);
    u32k(&mut w, "hash_layer_count", 0);

    u32k(&mut w, "feed_forward_length", sh.expert_ffn);
    u32k(&mut w, "expert_count", sh.experts);
    u32k(&mut w, "expert_used_count", sh.used);
    u32k(&mut w, "expert_shared_count", 1);
    u32k(&mut w, "expert_feed_forward_length", sh.expert_ffn);
    w.add_f32(format!("{a}.expert_weights_scale"), 2.5);
    w.add_bool(format!("{a}.expert_weights_norm"), true);
    u32k(&mut w, "expert_gating_func", 4); // SQRT_SOFTPLUS
    w.add_f32(format!("{a}.swiglu_clamp_exp"), 10.0);
    w.add_f32(format!("{a}.swiglu_clamp_shexp"), 10.0);

    // Engram: 4-gram, 2 heads per ngram => C_e = 6, d_ple = 32
    let modules = sh.engram_layers.len();
    let ngram = 4usize;
    let heads_per_ngram = 2usize;
    let c_e = (ngram - 1) * heads_per_ngram;
    let d_ple = 32usize;
    let mut table_rows = 0u64;
    if modules > 0 {
        let sizes: Vec<u64> = (0..modules * c_e).map(|i| 71 + 2 * i as u64).collect();
        let mut offsets = Vec::with_capacity(modules * c_e);
        let mut cur_off = 0u64;
        for &sz in &sizes {
            offsets.push(cur_off);
            cur_off += sz;
        }
        table_rows = cur_off;
        u32_arr(&mut w, "ple.layers", &sh.engram_layers);
        u32k(&mut w, "ple.ngram_size", ngram);
        u32k(&mut w, "ple.heads_per_ngram", heads_per_ngram);
        u32k(&mut w, "embedding_length_per_layer_input", d_ple);
        w.add_metadata(
            format!("{a}.ple.layer_multipliers"),
            GgufValue::Array(
                (0..modules * ngram)
                    .map(|i| {
                        GgufValue::U64(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1) | 1)
                    })
                    .collect(),
            ),
        );
        w.add_metadata(
            format!("{a}.ple.head_offsets"),
            GgufValue::Array(offsets.into_iter().map(GgufValue::U64).collect()),
        );
        w.add_metadata(
            format!("{a}.ple.head_vocab_sizes"),
            GgufValue::Array(sizes.into_iter().map(GgufValue::U64).collect()),
        );
        u32k(&mut w, "engram.pad_token_id", 0);
        // Include a dead token (id 5 -> -1) to exercise the V4.1 blocked-latch hash!
        let token_map: Vec<GgufValue> = (0..sh.vocab)
            .map(|i| GgufValue::I32(if i == 5 { -1 } else { i as i32 }))
            .collect();
        w.add_metadata(format!("{a}.engram.token_map"), GgufValue::Array(token_map));
    }

    crate::synthetic::write_tokenizer(&mut w, sh.vocab);

    let mut s = W {
        w: &mut w,
        rng: Rng::new(seed),
        quant,
    };
    let d = sh.n as u64;
    let hc = sh.hc as u64;
    let m_hc = (2 + hc) * hc;
    let d_h = sh.head_dim as u64;
    let n_h = sh.heads as u64;
    let r_q = sh.q_lora as u64;
    let o_g = sh.o_groups as u64;
    let r_o = sh.o_lora as u64;
    let d_g = (n_h / o_g) * d_h;
    let n_idx = sh.idx_heads as u64;
    let d_idx = sh.idx_dim as u64;
    let d_ff = sh.expert_ffn as u64;
    let n_e = sh.experts as u64;

    s.mat("token_embd.weight".into(), vec![d, sh.vocab as u64], 1.0);
    s.ones("output_norm.weight".into(), sh.n);
    s.mat(
        "output.weight".into(),
        vec![d, sh.vocab as u64],
        sh.n as f32,
    );
    if table_rows > 0 {
        s.mat(
            "per_layer_token_embd.weight".into(),
            vec![d_ple as u64, table_rows],
            1.0,
        );
    }

    for l in 0..sh.layers {
        let p = |tail: &str| format!("blk.{l}.{tail}");
        s.ones(p("attn_norm.weight"), sh.n);
        s.vec(p("attn_sinks.weight"), vec![n_h], 0.5);
        s.mat(p("attn_q_a.weight"), vec![d, r_q], sh.n as f32);
        s.ones(p("attn_q_a_norm.weight"), sh.q_lora);
        s.mat(p("attn_q_b.weight"), vec![r_q, n_h * d_h], sh.q_lora as f32);
        s.mat(p("attn_kv.weight"), vec![d, d_h], sh.n as f32);
        s.ones(p("attn_kv_a_norm.weight"), sh.head_dim);
        s.mat(p("attn_output_a.weight"), vec![d_g, r_o, o_g], d_g as f32);
        s.mat(
            p("attn_output_b.weight"),
            vec![o_g * r_o, d],
            (o_g * r_o) as f32,
        );

        for which in ["attn", "ffn"] {
            s.mat(
                p(&format!("hc_{which}_fn.weight")),
                vec![hc * d, m_hc],
                (hc * d) as f32,
            );
            s.vec(p(&format!("hc_{which}_base.weight")), vec![m_hc], 0.2);
            let sc: Vec<u8> = [0.5f32, 0.5, 0.5]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            s.w.add_tensor(
                p(&format!("hc_{which}_scale.weight")),
                vec![3],
                GgmlType::F32,
                sc,
            );
        }

        if sh.kv_source_layers.contains(&l) {
            s.mat(p("attn_compressor_kv.weight"), vec![d, d_h], sh.n as f32);
            s.ones(p("attn_compressor_norm.weight"), sh.head_dim);
            if sh.compress_ratios[l] > 1 {
                s.mat(p("attn_compressor_gate.weight"), vec![d, d_h], sh.n as f32);
            }
            s.mat(
                p("indexer.attn_k.weight"),
                vec![d_h, d_idx],
                sh.head_dim as f32,
            );
            s.ones(p("indexer.k_norm.weight"), sh.idx_dim);
        }
        if sh.idx_source_layers.contains(&l) {
            s.mat(
                p("indexer.attn_q_b.weight"),
                vec![r_q, n_idx * d_idx],
                sh.q_lora as f32,
            );
            s.mat(p("indexer.proj.weight"), vec![d, n_idx], sh.n as f32);
        }
        if sh.engram_layers.contains(&l) {
            s.mat(
                p("engram_kv.weight"),
                vec![(c_e * d_ple) as u64, d * (hc + 1)],
                (c_e * d_ple) as f32,
            );
            s.vec(p("engram_gate.weight"), vec![d, hc], 0.5);
        }

        s.ones(p("ffn_norm.weight"), sh.n);
        s.mat(p("ffn_gate_inp.weight"), vec![d, n_e], sh.n as f32);
        s.vec(p("exp_probs_b.bias"), vec![n_e], 0.1);
        s.mat(p("ffn_gate_exps.weight"), vec![d, d_ff, n_e], sh.n as f32);
        s.mat(p("ffn_up_exps.weight"), vec![d, d_ff, n_e], sh.n as f32);
        s.mat(
            p("ffn_down_exps.weight"),
            vec![d_ff, d, n_e],
            sh.expert_ffn as f32,
        );
        s.mat(p("ffn_gate_shexp.weight"), vec![d, d_ff], sh.n as f32);
        s.mat(p("ffn_up_shexp.weight"), vec![d, d_ff], sh.n as f32);
        s.mat(
            p("ffn_down_shexp.weight"),
            vec![d_ff, d],
            sh.expert_ffn as f32,
        );
    }

    w.write_to(path)?;
    Ok(())
}
