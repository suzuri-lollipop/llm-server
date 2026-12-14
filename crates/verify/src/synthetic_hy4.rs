//! Synthetic `hy_v4_flash` (Hy4-flash) GGUF for the llama.cpp oracle test:
//! tiny dimensions, random weights, every component present (identity
//! hyper-connections, absorbed MLA with sinks, a sparse layer with a pooled
//! indexer, a sliding-window layer, Engram, latent MoE with a shared expert
//! and a dense layer). llama.cpp's loader validates the header, so the
//! file must satisfy its rules (see `load_arch_hparams` of hy-v4-flash).

use engine_core::{QuantType, Result};
use gguf::{GgmlType, GgufValue, GgufWriter};

use crate::synthetic::Rng;

#[derive(Clone, Debug)]
pub struct Hy4Shape {
    pub layers: usize,
    pub n: usize,
    pub hc: usize,
    pub heads_swa: usize,
    pub heads_sparse: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub rope: usize,
    pub key_mla: usize,
    pub value_mla: usize,
    pub window: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k: usize,
    pub ffn: usize,
    pub experts: usize,
    pub used: usize,
    pub expert_ffn: usize,
    pub latent: usize,
    pub vocab: usize,
    /// Layers with an Engram module.
    pub engram_layers: Vec<usize>,
    /// Tensor names (substrings) written as zeros, for bisecting against the
    /// oracle: `attn_output` removes the attention blocks' output, `ffn_down`
    /// the FFN outputs, `hc_attn_fn` the attention mixer's dependence on the
    /// streams, and so on.
    pub zero: Vec<String>,
    /// Write the attention sinks as a large negative number (no sink).
    pub no_sinks: bool,
    /// Engram with constant weights: no projection, a bias of ones, gate
    /// and lookup norms of ones, gamma of ones, no per-stream scale, so the
    /// delta of a stream is its gate.
    pub engram_const: bool,
    /// With `engram_const`: the one Engram tensor that keeps random values
    /// (`engram_kv`, `engram_kv_b`, `engram_gate`, `engram_lookup_norm`,
    /// `engram_hc_scale`); the others stay constant.
    pub engram_random: Option<String>,
}

impl Default for Hy4Shape {
    fn default() -> Self {
        Self {
            layers: 4,
            n: 64,
            hc: 2,
            heads_sparse: 2,
            heads_swa: 4,
            q_lora: 32,
            kv_lora: 32,
            rope: 8,
            key_mla: 16,
            value_mla: 16,
            window: 16,
            idx_heads: 2,
            idx_dim: 32,
            kpool: 4,
            top_k: 8,
            ffn: 64,
            experts: 4,
            used: 2,
            expert_ffn: 32,
            latent: 32,
            vocab: 256,
            engram_layers: vec![1, 3],
            zero: Vec::new(),
            no_sinks: false,
            engram_const: false,
            engram_random: None,
        }
    }
}

impl Hy4Shape {
    pub fn is_swa(&self, l: usize) -> bool {
        l % 2 == 1
    }

    pub fn heads(&self, l: usize) -> usize {
        if self.is_swa(l) {
            self.heads_swa
        } else {
            self.heads_sparse
        }
    }

    fn engram_cols(&self) -> usize {
        2 * 2
    }
}

struct W<'a> {
    w: &'a mut GgufWriter,
    rng: Rng,
    quant: QuantType,
    zero: Vec<String>,
}

impl W<'_> {
    /// A matrix with ggml dims `dims` (innermost first) of normal values
    /// scaled by `1 / sqrt(fan_in)`.
    fn mat(&mut self, name: String, dims: Vec<u64>, fan_in: f32) {
        let n: usize = dims.iter().product::<u64>() as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.rng.normal() / fan_in.sqrt());
        }
        if self.zero.iter().any(|z| name.contains(z)) {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        // a quantized row must hold whole 32-value blocks along its innermost axis
        // only tensors llama.cpp feeds to matrix products are quantized;
        // element-wise operands stay F32
        let matmul_operand = [
            "attn_q_a.",
            "attn_q_b.",
            "attn_kv_a_mqa",
            "attn_k_b",
            "attn_v_b",
            "attn_output",
            "attn_gate",
            "ffn_",
            "hc_attn_fn",
            "hc_ffn_fn",
            "output.weight",
            "output_hc_fn",
            "engram_kv.",
            "token_embd",
            "indexer.attn_k",
            "indexer.attn_q_b",
            "indexer_compressor_value",
            "indexer_compressor_gate",
            "indexer.proj",
        ]
        .iter()
        .any(|m| name.contains(m));
        let elementwise = !matmul_operand;
        let data = if self.quant == QuantType::F32 || !dims[0].is_multiple_of(32) || elementwise {
            let mut b = Vec::with_capacity(n * 4);
            for x in &v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        } else {
            gguf::writer::quantize_matrix(&v, self.quant).expect("quantize")
        };
        let ty = if self.quant == QuantType::F32 || !dims[0].is_multiple_of(32) || elementwise {
            GgmlType::F32
        } else {
            match self.quant {
                QuantType::Q8_0 => GgmlType::Q8_0,
                _ => GgmlType::F32,
            }
        };
        self.w.add_tensor(name, dims, ty, data);
    }

    /// A matrix (`dims` in ggml order) of ones, or of zeros.
    fn ones_mat(&mut self, name: String, dims: Vec<u64>, ones: bool) {
        let n: usize = dims.iter().product::<u64>() as usize;
        let v = if ones { 1.0f32 } else { 0.0 };
        let data: Vec<u8> = (0..n).flat_map(|_| v.to_le_bytes()).collect();
        self.w.add_tensor(name, dims, GgmlType::F32, data);
    }

    fn ones(&mut self, name: String, n: usize) {
        let data: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        self.w.add_tensor(name, vec![n as u64], GgmlType::F32, data);
    }

    fn vec(&mut self, name: String, n: usize, scale: f32) {
        let data: Vec<u8> = (0..n)
            .flat_map(|_| {
                let x = self.rng.normal() * scale;
                x.to_le_bytes()
            })
            .collect();
        let data = if self.zero.iter().any(|z| name.contains(z)) {
            vec![0u8; data.len()]
        } else {
            data
        };
        self.w.add_tensor(name, vec![n as u64], GgmlType::F32, data);
    }
}

/// Write the model.
pub fn write_hy4(
    path: impl AsRef<std::path::Path>,
    sh: &Hy4Shape,
    quant: QuantType,
    seed: u64,
) -> Result<()> {
    let mut w = GgufWriter::new();
    let a = "hy_v4_flash";
    w.add_str("general.architecture", a);
    fn u32k(w: &mut GgufWriter, k: String, v: usize) {
        w.add_u32(k, v as u32);
    }
    u32k(&mut w, format!("{a}.block_count"), sh.layers);
    u32k(&mut w, format!("{a}.context_length"), 512);
    u32k(&mut w, format!("{a}.embedding_length"), sh.n);
    u32k(&mut w, format!("{a}.vocab_size"), sh.vocab);
    w.add_metadata(
        format!("{a}.attention.head_count"),
        GgufValue::Array(
            (0..sh.layers)
                .map(|l| GgufValue::U32(sh.heads(l) as u32))
                .collect(),
        ),
    );
    u32k(&mut w, format!("{a}.attention.head_count_kv"), 1);
    u32k(
        &mut w,
        format!("{a}.attention.key_length"),
        sh.kv_lora + sh.rope,
    );
    u32k(&mut w, format!("{a}.attention.value_length"), sh.kv_lora);
    u32k(&mut w, format!("{a}.attention.key_length_mla"), sh.key_mla);
    u32k(
        &mut w,
        format!("{a}.attention.value_length_mla"),
        sh.value_mla,
    );
    u32k(&mut w, format!("{a}.attention.q_lora_rank"), sh.q_lora);
    u32k(&mut w, format!("{a}.attention.kv_lora_rank"), sh.kv_lora);
    w.add_f32(format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
    u32k(&mut w, format!("{a}.attention.sliding_window"), sh.window);
    w.add_metadata(
        format!("{a}.attention.sliding_window_pattern"),
        GgufValue::Array(
            (0..sh.layers)
                .map(|l| GgufValue::Bool(sh.is_swa(l)))
                .collect(),
        ),
    );
    u32k(
        &mut w,
        format!("{a}.attention.indexer.head_count"),
        sh.idx_heads,
    );
    u32k(
        &mut w,
        format!("{a}.attention.indexer.key_length"),
        sh.idx_dim,
    );
    u32k(&mut w, format!("{a}.attention.indexer.kpool"), sh.kpool);
    w.add_bool(format!("{a}.attention.indexer.kpool_select_tail"), true);
    u32k(&mut w, format!("{a}.attention.indexer.top_k"), sh.top_k);
    w.add_metadata(
        format!("{a}.attention.indexer.types"),
        GgufValue::Array(
            (0..sh.layers)
                .map(|l| GgufValue::Bool(!sh.is_swa(l)))
                .collect(),
        ),
    );
    u32k(&mut w, format!("{a}.rope.dimension_count"), sh.rope);
    w.add_f32(format!("{a}.rope.freq_base"), 1_000_000.0);
    w.add_f32(format!("{a}.rope.freq_base_swa"), 10_000.0);
    u32k(&mut w, format!("{a}.hyper_connection.count"), sh.hc);
    w.add_f32(format!("{a}.hyper_connection.epsilon"), 1e-6);
    w.add_f32(format!("{a}.hyper_connection.magnitude"), 2.0);
    u32k(&mut w, format!("{a}.leading_dense_block_count"), 1);
    u32k(&mut w, format!("{a}.feed_forward_length"), sh.ffn);
    u32k(&mut w, format!("{a}.expert_count"), sh.experts);
    u32k(&mut w, format!("{a}.expert_used_count"), sh.used);
    u32k(
        &mut w,
        format!("{a}.expert_feed_forward_length"),
        sh.expert_ffn,
    );
    u32k(&mut w, format!("{a}.expert_shared_count"), 1);
    u32k(&mut w, format!("{a}.expert_latent_length"), sh.latent);
    w.add_bool(format!("{a}.expert_weights_norm"), true);
    w.add_f32(format!("{a}.expert_weights_scale"), 3.998);
    u32k(&mut w, format!("{a}.expert_gating_func"), 2);
    w.add_f32(format!("{a}.swiglu_clamp_exp"), 10.0);
    // Engram: two 3-gram modules sharing one table of 16-wide rows
    let modules = sh.engram_layers.len();
    #[allow(unused_mut)]
    let mut table_rows: u64 = 0;
    if modules > 0 {
        let cols = sh.engram_cols();
        let sizes: Vec<Vec<u64>> = (0..modules)
            .map(|m| (0..cols).map(|c| 101 + 2 * (m * cols + c) as u64).collect())
            .collect();
        let offsets: Vec<Vec<u64>> = (0..modules)
            .map(|m| {
                (0..cols)
                    .map(|c| 1000 * m as u64 + 150 * c as u64)
                    .collect()
            })
            .collect();
        // the shared table ends at the end of the last bucket
        table_rows = (0..modules)
            .flat_map(|m| (0..cols).map(move |c| (m, c)))
            .map(|(m, c)| offsets[m][c] + sizes[m][c])
            .max()
            .unwrap_or(0);
        w.add_metadata(
            format!("{a}.ple.layers"),
            GgufValue::Array(
                sh.engram_layers
                    .iter()
                    .map(|&l| GgufValue::U32(l as u32))
                    .collect(),
            ),
        );
        u32k(&mut w, format!("{a}.ple.ngram_size"), 3);
        u32k(&mut w, format!("{a}.ple.heads_per_ngram"), 2);
        u32k(&mut w, format!("{a}.embedding_length_per_layer_input"), 16);
        w.add_metadata(
            format!("{a}.ple.layer_multipliers"),
            GgufValue::Array(
                (0..modules * 3)
                    .map(|i| {
                        GgufValue::U64(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1) | 1)
                    })
                    .collect(),
            ),
        );
        w.add_metadata(
            format!("{a}.ple.head_offsets"),
            GgufValue::Array(
                offsets
                    .iter()
                    .flatten()
                    .map(|&v| GgufValue::U64(v))
                    .collect(),
            ),
        );
        w.add_metadata(
            format!("{a}.ple.head_vocab_sizes"),
            GgufValue::Array(sizes.iter().flatten().map(|&v| GgufValue::U64(v)).collect()),
        );
        u32k(&mut w, format!("{a}.engram.pad_token_id"), 0);
        w.add_metadata(
            format!("{a}.engram.token_map"),
            GgufValue::Array((0..sh.vocab).map(|i| GgufValue::I32(i as i32)).collect()),
        );
    }
    crate::synthetic::write_tokenizer(&mut w, sh.vocab);

    let mut s = W {
        w: &mut w,
        rng: Rng::new(seed),
        quant,
        zero: sh.zero.clone(),
    };
    let (n, hc) = (sh.n as u64, sh.hc as u64);
    s.mat(
        "token_embd.weight".into(),
        vec![n, sh.vocab as u64],
        sh.n as f32,
    );
    s.vec("output_norm.weight".into(), sh.n, 0.2);
    s.mat(
        "output.weight".into(),
        vec![n, sh.vocab as u64],
        sh.n as f32,
    );
    s.mat("output_hc_fn.weight".into(), vec![hc * n, hc], sh.n as f32);
    s.vec("output_hc_base.weight".into(), sh.hc, 0.5);
    s.vec("output_hc_scale.weight".into(), 1, 0.5);
    if modules > 0 {
        s.mat(
            "per_layer_token_embd.weight".into(),
            vec![16, table_rows],
            1.0,
        );
    }
    let nope = sh.key_mla - sh.rope;
    for l in 0..sh.layers {
        let h = sh.heads(l) as u64;
        let p = format!("blk.{l}.");
        s.vec(format!("{p}attn_norm.weight"), sh.n, 0.2);
        if sh.no_sinks {
            let data: Vec<u8> = (0..sh.heads(l))
                .flat_map(|_| (-1e4f32).to_le_bytes())
                .collect();
            s.w.add_tensor(
                format!("{p}attn_sinks.weight"),
                vec![sh.heads(l) as u64],
                GgmlType::F32,
                data,
            );
        } else {
            s.vec(format!("{p}attn_sinks.weight"), sh.heads(l), 1.0);
        }
        s.mat(
            format!("{p}attn_q_a.weight"),
            vec![n, sh.q_lora as u64],
            sh.n as f32,
        );
        s.vec(format!("{p}attn_q_a_norm.weight"), sh.q_lora, 0.2);
        s.mat(
            format!("{p}attn_q_b.weight"),
            vec![sh.q_lora as u64, h * sh.key_mla as u64],
            sh.q_lora as f32,
        );
        s.mat(
            format!("{p}attn_kv_a_mqa.weight"),
            vec![n, (sh.kv_lora + sh.rope) as u64],
            sh.n as f32,
        );
        s.vec(format!("{p}attn_kv_a_norm.weight"), sh.kv_lora, 0.2);
        s.mat(
            format!("{p}attn_k_b.weight"),
            vec![nope as u64, sh.kv_lora as u64, h],
            sh.kv_lora as f32,
        );
        s.mat(
            format!("{p}attn_v_b.weight"),
            vec![sh.kv_lora as u64, sh.value_mla as u64, h],
            sh.kv_lora as f32,
        );
        s.mat(
            format!("{p}attn_output.weight"),
            vec![h * sh.value_mla as u64, n],
            (sh.heads(l) * sh.value_mla) as f32,
        );
        s.mat(
            format!("{p}attn_gate.weight"),
            vec![n, h * sh.value_mla as u64],
            sh.n as f32,
        );
        s.vec(format!("{p}post_attention_norm.weight"), sh.n, 0.2);
        for which in ["attn", "ffn"] {
            s.mat(
                format!("{p}hc_{which}_fn.weight"),
                vec![hc * n, 2 * hc],
                sh.n as f32,
            );
            s.vec(format!("{p}hc_{which}_base.weight"), 2 * sh.hc, 0.5);
            s.vec(format!("{p}hc_{which}_scale.weight"), 2, 0.5);
        }
        s.vec(format!("{p}ffn_norm.weight"), sh.n, 0.2);
        s.vec(format!("{p}post_ffw_norm.weight"), sh.n, 0.2);
        if !sh.is_swa(l) {
            s.mat(
                format!("{p}indexer.attn_k.weight"),
                vec![n, sh.idx_dim as u64],
                sh.n as f32,
            );
            s.vec(format!("{p}indexer.k_norm.weight"), sh.idx_dim, 0.2);
            s.mat(
                format!("{p}indexer_compressor_value.weight"),
                vec![sh.idx_dim as u64, sh.idx_dim as u64],
                sh.idx_dim as f32,
            );
            s.mat(
                format!("{p}indexer_compressor_gate.weight"),
                vec![sh.idx_dim as u64, sh.idx_dim as u64],
                sh.idx_dim as f32,
            );
            s.mat(
                format!("{p}indexer_compressor_ape.weight"),
                vec![sh.idx_dim as u64, sh.kpool as u64],
                1.0,
            );
            s.vec(
                format!("{p}indexer_compressor_norm.weight"),
                sh.idx_dim,
                0.2,
            );
            s.mat(
                format!("{p}indexer.attn_q_b.weight"),
                vec![sh.q_lora as u64, (sh.idx_dim * sh.idx_heads) as u64],
                sh.q_lora as f32,
            );
            s.mat(
                format!("{p}indexer.proj.weight"),
                vec![n, sh.idx_heads as u64],
                sh.n as f32,
            );
        }
        if sh.engram_layers.contains(&l) && sh.engram_const {
            let cols = sh.engram_cols() as u64;
            let pick = |name: &str| -> bool { sh.engram_random.as_deref() == Some(name) };
            if pick("engram_kv") {
                s.mat(
                    format!("{p}engram_kv.weight"),
                    vec![cols * 16, n * (hc + 1)],
                    (cols * 16) as f32,
                );
            } else {
                s.ones_mat(
                    format!("{p}engram_kv.weight"),
                    vec![cols * 16, n * (hc + 1)],
                    false,
                );
            }
            if pick("engram_kv_b") {
                s.mat(format!("{p}engram_kv_b.weight"), vec![n, hc + 1], 1.0);
            } else {
                s.ones_mat(format!("{p}engram_kv_b.weight"), vec![n, hc + 1], true);
            }
            if pick("engram_gate") {
                s.mat(format!("{p}engram_gate.weight"), vec![n, hc], sh.n as f32);
            } else {
                s.ones_mat(format!("{p}engram_gate.weight"), vec![n, hc], true);
            }
            if pick("engram_lookup_norm") {
                s.mat(format!("{p}engram_lookup_norm.weight"), vec![16, cols], 1.0);
            } else {
                s.ones_mat(
                    format!("{p}engram_lookup_norm.weight"),
                    vec![16, cols],
                    true,
                );
            }
            s.ones(format!("{p}engram_pre_gamma.weight"), n as usize);
            if pick("engram_hc_scale") {
                s.mat(
                    format!("{p}engram_hc_scale.weight"),
                    vec![n, hc],
                    sh.n as f32,
                );
            } else {
                s.ones_mat(format!("{p}engram_hc_scale.weight"), vec![n, hc], false);
            }
        } else if sh.engram_layers.contains(&l) {
            let cols = sh.engram_cols() as u64;
            s.mat(
                format!("{p}engram_kv.weight"),
                vec![cols * 16, n * (hc + 1)],
                (cols * 16) as f32,
            );
            s.mat(format!("{p}engram_kv_b.weight"), vec![n, hc + 1], 1.0);
            s.mat(format!("{p}engram_gate.weight"), vec![n, hc], sh.n as f32);
            s.mat(format!("{p}engram_lookup_norm.weight"), vec![16, cols], 1.0);
            s.vec(format!("{p}engram_pre_gamma.weight"), sh.n, 0.2);
            s.mat(
                format!("{p}engram_hc_scale.weight"),
                vec![n, hc],
                sh.n as f32,
            );
        }
        if l == 0 {
            s.mat(
                format!("{p}ffn_gate.weight"),
                vec![n, sh.ffn as u64],
                sh.n as f32,
            );
            s.mat(
                format!("{p}ffn_down.weight"),
                vec![sh.ffn as u64, n],
                sh.ffn as f32,
            );
            s.mat(
                format!("{p}ffn_up.weight"),
                vec![n, sh.ffn as u64],
                sh.n as f32,
            );
        } else {
            let (e, f, lt) = (sh.experts as u64, sh.expert_ffn as u64, sh.latent as u64);
            s.mat(format!("{p}ffn_gate_inp.weight"), vec![n, e], sh.n as f32);
            s.vec(format!("{p}exp_probs_b.bias"), sh.experts, 0.1);
            s.mat(
                format!("{p}ffn_routed_down.weight"),
                vec![n, lt],
                sh.n as f32,
            );
            s.mat(
                format!("{p}ffn_routed_up.weight"),
                vec![lt, n],
                sh.latent as f32,
            );
            s.mat(
                format!("{p}ffn_gate_exps.weight"),
                vec![lt, f, e],
                sh.latent as f32,
            );
            s.mat(
                format!("{p}ffn_up_exps.weight"),
                vec![lt, f, e],
                sh.latent as f32,
            );
            s.mat(
                format!("{p}ffn_down_exps.weight"),
                vec![f, lt, e],
                sh.expert_ffn as f32,
            );
            s.mat(format!("{p}ffn_gate_shexp.weight"), vec![n, f], sh.n as f32);
            s.mat(format!("{p}ffn_up_shexp.weight"), vec![n, f], sh.n as f32);
            s.mat(
                format!("{p}ffn_down_shexp.weight"),
                vec![f, n],
                sh.expert_ffn as f32,
            );
        }
    }
    w.write_to(path)?;
    Ok(())
}
