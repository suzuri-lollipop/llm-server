//! End-to-end tests for `qwen4exp` `.basalt` v2 packs (`Qwen4-35B-A3B-NVFP4.basalt`
//! layout): `meta.arch` omitted (`gguf_kv["general.architecture"] = "qwen4exp"`),
//! `dense.index` (`kind=2` F32 / `kind=4` BF16 / `kind=5` FP16 / `kind=0`),
//! `dense_i8` (with redundant QSA indexer entries where `dense` wins), `head_i8`,
//! `hc_fp8` (E4M3FN + BF16 row scales merged with `hc_*_inject`), `gguf` section
//! (`Q8_0` `token_embd.weight` + `IQ4_NL` `per_layer_token_embd.weight` with
//! nonzero `engram_ram_offset`), `experts` (`# experts v6` NVFP4 blobs), default
//! Qwen4 chat template fallback (`tokenizer.chat_protocol = "qwen4"`), scheduler
//! equivalence, and CUDA ⇄ CPU cross-verification (both full VRAM tier and
//! partial VRAM tier + Tier-2/Tier-3 `HostExpertCache`).

use std::path::Path;

use llm_tokenizer::{ChatTemplateOptions, Tokenizer};
use serde_json::{json, Map, Value};
use verify::{compare_logits, load_model, low_latency_logits, throughput_logits};

/// Deterministic PRNG for synthetic weights.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32(scale)).collect()
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn fp16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        for &v in blk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn encode_iq4_nl(vals: &[f32]) -> Vec<u8> {
    // 32 elements per block: f16 scale + 16 packed 4-bit indices into IQ4_NL LUT.
    assert_eq!(vals.len() % 32, 0);
    const LUT: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let mut out = Vec::with_capacity((vals.len() / 32) * 18);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = if amax > 0.0 { amax / 113.0 } else { 0.0 };
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        let mut idx = [0u8; 32];
        for (i, &v) in blk.iter().enumerate() {
            let target = v * inv;
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for (k, &lv) in LUT.iter().enumerate() {
                let err = (target - lv as f32).abs();
                if err < best_err {
                    best_err = err;
                    best = k as u8;
                }
            }
            idx[i] = best;
        }
        for j in 0..16 {
            out.push((idx[j] & 0x0f) | ((idx[j + 16] & 0x0f) << 4));
        }
    }
    out
}

fn encode_row_i8_f32scale(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(vals.len(), rows * cols);
    let mut codes = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / s;
        scales.extend_from_slice(&s.to_le_bytes());
        for &v in row {
            codes.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    (codes, scales)
}

fn encode_e4m3_byte(v: f32) -> u8 {
    // Simple exact encoder over finite OCP E4M3FN values (max 448.0).
    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a == 0.0 {
        return sign;
    }
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7eu8 {
        let exp = (code >> 3) & 0x0f;
        let mant = (code & 0x07) as f32;
        let val = if exp == 0 {
            mant * 2.0f32.powi(-9)
        } else {
            (1.0 + mant / 8.0) * 2.0f32.powi(exp as i32 - 7)
        };
        let err = (a - val).abs();
        if err < best_err {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

fn encode_hc_fp8(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(vals.len(), rows * cols);
    let mut codes = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows * 2);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let s = if amax > 0.0 { amax / 240.0 } else { 1.0 };
        let inv = 1.0 / s;
        scales.extend_from_slice(&f32_to_bf16_bits(s).to_le_bytes());
        for &v in row {
            codes.push(encode_e4m3_byte(v * inv));
        }
    }
    (codes, scales)
}

fn encode_nvfp4_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, f32) {
    // 64 elements per block = 36 bytes: 4 UE4M3 sub-block scales + 32 bytes E2M1 nibbles.
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    assert_eq!(vals.len(), rows * cols);
    assert_eq!(cols % 64, 0);
    let global_amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let tensor_scale = if global_amax > 0.0 {
        global_amax / 6.0
    } else {
        1.0
    };
    let mut out = Vec::with_capacity((vals.len() / 64) * 36);
    for blk in vals.as_chunks::<64>().0 {
        let mut scales = [0u8; 4];
        let mut nibs = [0u8; 64];
        for s in 0..4 {
            let sub = &blk[s * 16..(s + 1) * 16];
            let sub_amax = sub.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            // Target UE4M3 scale around 1.0 (0x38 = 1.0 in E4M3).
            let raw_d = if sub_amax > 0.0 {
                (sub_amax / (6.0 * tensor_scale)).clamp(2.0f32.powi(-9), 448.0)
            } else {
                0.0
            };
            let sc_byte = encode_e4m3_byte(raw_d) & 0x7f;
            scales[s] = sc_byte;
            let exp = (sc_byte >> 3) & 0x0f;
            let mant = (sc_byte & 0x07) as f32;
            let d = if exp == 0 {
                mant * 2.0f32.powi(-9)
            } else {
                (1.0 + mant / 8.0) * 2.0f32.powi(exp as i32 - 7)
            };
            let denom = d * tensor_scale;
            for (j, &v) in sub.iter().enumerate() {
                let sign = if v < 0.0 { 8u8 } else { 0u8 };
                let a = if denom > 0.0 { (v / denom).abs() } else { 0.0 };
                let mut best = 0u8;
                let mut best_err = f32::INFINITY;
                for (k, &q) in E2M1.iter().enumerate() {
                    let err = (a - q).abs();
                    if err < best_err {
                        best_err = err;
                        best = k as u8;
                    }
                }
                nibs[s * 16 + j] = sign | best;
            }
        }
        out.extend_from_slice(&scales);
        for s in 0..4 {
            for j in 0..8 {
                let lo = nibs[s * 16 + j] & 0x0f;
                let hi = nibs[s * 16 + j + 8] & 0x0f;
                out.push(lo | (hi << 4));
            }
        }
    }
    (out, tensor_scale)
}

/// Write a valid v2 `.basalt` container file (`BASALTMF`, 2 MiB aligned sections + SHA-256).
fn write_basalt_v2(path: &Path, sections: &[(&str, Vec<u8>)]) {
    use sha2::{Digest, Sha256};
    let align = basalt::SECTION_ALIGN as usize;
    let header_len = basalt::HEADER_BYTES as usize;
    let mut offsets = Vec::with_capacity(sections.len());
    let mut cur = align;
    for (_, data) in sections {
        offsets.push(cur);
        cur += data.len().div_ceil(align).max(1) * align;
    }
    let total_bytes = cur;
    let mut buf = vec![0u8; total_bytes];
    buf[0..8].copy_from_slice(basalt::MAGIC);
    buf[8..12].copy_from_slice(&basalt::VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    buf[16..24].copy_from_slice(&(total_bytes as u64).to_le_bytes());
    assert!(64 + sections.len() * 128 <= header_len);
    for (i, ((name, data), &off)) in sections.iter().zip(&offsets).enumerate() {
        let ent = 64 + i * 128;
        let nb = name.as_bytes();
        buf[ent..ent + nb.len()].copy_from_slice(nb);
        buf[ent + 64..ent + 72].copy_from_slice(&(off as u64).to_le_bytes());
        buf[ent + 72..ent + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
        let mut h = Sha256::new();
        h.update(data);
        buf[ent + 80..ent + 112].copy_from_slice(&h.finalize());
        buf[off..off + data.len()].copy_from_slice(data);
    }
    std::fs::write(path, &buf).unwrap();
}

/// Build a synthetic `qwen4exp` `.basalt` v2 pack matching the exact section layout
/// of `Qwen4-35B-A3B-NVFP4.basalt`:
/// - Layer 0: recurrent DeltaNet (`H_k=4 < H_v=8` tiled V heads) + PLE (`kind=5` FP16 `ple_conv1d`)
/// - Layer 1: full attention + QSA (`compress_ratio=4`, `top_k=8`, `idx_heads=2`, `idx_dim=64`)
///   with BF16 `indexer.{q,k}_proj` in `dense` AND redundant `dense_i8` entries (verifying `dense` wins)
/// - `meta.arch` omitted (`gguf_kv["general.architecture"] = "qwen4exp"`)
/// - `tokenizer.chat_protocol = "qwen4"` without `tokenizer.chat_template`
fn write_synthetic_qwen4_basalt(path: &Path) {
    let mut rng = Rng(0x5177_4e34_b45a_1701);

    let layers = 2usize;
    let n = 256usize;
    let hc = 4usize;
    let hc_lr = 64usize;
    let heads = 8usize;
    let kv_heads = 2usize;
    let dh = 64usize;
    let rope_dim = 16usize;
    let hv = 8usize;
    let hk = 4usize;
    let d_state = 32usize;
    let d_conv = 4usize;
    let ssm_d_inner = hv * d_state; // 256
    let qkv_out = (2 * hk + hv) * d_state; // 512
    let experts = 4usize;
    let used = 2usize;
    let ffn = 256usize;
    let shexp = 128usize;
    let vocab = 320usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize;
    let ple_heads = (ple_ngram - 1) * ple_hpn; // 4
    let ple_dim = 64usize;
    let ple_rows = 256usize;
    let ple_conv = 4usize;
    let idx_heads = 2usize;
    let idx_dim = 64usize;

    // 1. `gguf` section: `token_embd.weight` (Q8_0) + `per_layer_token_embd.weight` (IQ4_NL).
    let mut gguf_sec = Vec::new();
    let tok_embd = encode_q8_0(&rng.vec(vocab * n, 0.08));
    let tok_embd_off = 0u64;
    let tok_embd_bytes = tok_embd.len() as u64;
    gguf_sec.extend_from_slice(&tok_embd);

    let ple_table = encode_iq4_nl(&rng.vec(ple_rows * ple_dim, 0.08));
    let ple_off = gguf_sec.len() as u64;
    let ple_bytes = ple_table.len() as u64;
    gguf_sec.extend_from_slice(&ple_table);

    let meta_tensors = json!({
        "token_embd.weight": {
            "type_id": 8,
            "shape": [n, vocab],
            "offset": tok_embd_off,
            "bytes": tok_embd_bytes
        },
        "per_layer_token_embd.weight": {
            "type_id": 20,
            "shape": [ple_dim, ple_rows],
            "offset": ple_off,
            "bytes": ple_bytes
        }
    });

    // 2. `dense` + `dense.index` v3
    let mut dense_sec = Vec::new();
    let mut dense_idx = String::from("# dense index v3\n");
    let mut push_dense =
        |name: &str, kind: u32, ne0: usize, ne1: usize, type_id: u32, data: &[u8]| {
            let off = if kind == 0 {
                0
            } else {
                // 64-byte alignment inside dense pool.
                let pad = (64 - (dense_sec.len() % 64)) % 64;
                dense_sec.resize(dense_sec.len() + pad, 0);
                let o = dense_sec.len();
                dense_sec.extend_from_slice(data);
                o
            };
            dense_idx.push_str(&format!(
                "{name} 0 {kind} 0 0 {off} {} {ne0} {ne1} {type_id} 0 0\n",
                data.len()
            ));
        };

    // Served kind=0 marker rows for token_embd and output.weight.
    push_dense("token_embd.weight", 0, n, vocab, 8, &[]);
    push_dense("output.weight", 0, n, vocab, 8, &[]);

    // 3. `head_i8`: lm_head [vocab, n]
    let (head_codes, head_scales) = encode_row_i8_f32scale(&rng.vec(vocab * n, 0.06), vocab, n);
    let mut head_sec = head_codes;
    let head_scales_off = head_sec.len();
    head_sec.extend_from_slice(&head_scales);

    // 4. `hc_fp8`: output_hc_{down,up} + per-layer hc_{attn,ffn}_{down,up}
    let mut hc_sec = Vec::new();
    let mut hc_tensors = Map::new();
    let mut push_hc = |name: &str, vals: &[f32], rows: usize, cols: usize| {
        let (codes, scales) = encode_hc_fp8(vals, rows, cols);
        let codes_off = hc_sec.len();
        hc_sec.extend_from_slice(&codes);
        let scales_off = hc_sec.len();
        hc_sec.extend_from_slice(&scales);
        hc_tensors.insert(
            name.to_string(),
            json!({
                "rows": rows,
                "cols": cols,
                "codes": codes_off,
                "scales": scales_off
            }),
        );
    };

    // Global head HC norm & matrices.
    push_dense(
        "output_hc_norm.weight",
        2,
        hc * n,
        0,
        0,
        &f32_bytes(&vec![1.0f32; hc * n]),
    );
    push_hc(
        "output_hc_down.weight",
        &rng.vec(hc_lr * hc * n, 0.04),
        hc_lr,
        hc * n,
    );
    push_hc(
        "output_hc_up.weight",
        &rng.vec(hc * n * hc_lr, 0.04),
        hc * n,
        hc_lr,
    );

    // 5. `dense_i8`: trunk projections
    let mut di8_sec = Vec::new();
    let mut di8_tensors = Map::new();
    let mut di8_kind0: Vec<(String, usize, usize)> = Vec::new();
    let mut push_di8 =
        |name: &str, vals: &[f32], out_dim: usize, in_dim: usize, kind0_in_index: bool| {
            let (codes, scales) = encode_row_i8_f32scale(vals, out_dim, in_dim);
            let offset = di8_sec.len();
            di8_sec.extend_from_slice(&codes);
            let scales_offset = di8_sec.len();
            di8_sec.extend_from_slice(&scales);
            di8_tensors.insert(
                name.to_string(),
                json!({
                    "offset": offset,
                    "in": in_dim,
                    "out": out_dim,
                    "scales_offset": scales_offset,
                    "scales_zero": 0
                }),
            );
            if kind0_in_index {
                di8_kind0.push((name.to_string(), in_dim, out_dim));
            }
        };

    // Per-layer non-experts.
    for l in 0..layers {
        // HC attn + ffn norms, down/up (hc_fp8), inject (BF16 in dense).
        for tag in ["hc_attn", "hc_ffn"] {
            push_dense(
                &format!("blk.{l}.{tag}_norm.weight"),
                2,
                hc * n,
                0,
                0,
                &f32_bytes(&vec![1.0f32; hc * n]),
            );
            push_hc(
                &format!("blk.{l}.{tag}_down.weight"),
                &rng.vec(hc_lr * hc * n, 0.04),
                hc_lr,
                hc * n,
            );
            push_dense(
                &format!("blk.{l}.{tag}_inject.weight"),
                4,
                hc * n,
                hc,
                30,
                &bf16_bytes(&rng.vec(hc * hc * n, 0.04)),
            );
            push_hc(
                &format!("blk.{l}.{tag}_up.weight"),
                &rng.vec(hc * n * hc_lr, 0.04),
                hc * n,
                hc_lr,
            );
        }

        if l == 0 {
            // PLE on layer 0 (`ple_conv1d` as `kind=5` FP16 matching real pack!).
            push_dense(
                "blk.0.ple_key.weight",
                4,
                ple_heads * ple_dim,
                hc * n,
                30,
                &bf16_bytes(&rng.vec(hc * n * ple_heads * ple_dim, 0.04)),
            );
            push_dense(
                "blk.0.ple_value.weight",
                4,
                ple_heads * ple_dim,
                n,
                30,
                &bf16_bytes(&rng.vec(n * ple_heads * ple_dim, 0.04)),
            );
            for nm in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                push_dense(
                    &format!("blk.0.{nm}.weight"),
                    2,
                    hc * n,
                    0,
                    0,
                    &f32_bytes(&vec![1.0f32; hc * n]),
                );
            }
            push_dense(
                "blk.0.ple_conv1d.weight",
                5,
                ple_conv,
                hc * n,
                1,
                &fp16_bytes(&rng.vec(hc * n * ple_conv, 0.05)),
            );

            // Recurrent DeltaNet layer 0.
            push_di8(
                "blk.0.attn_qkv.weight",
                &rng.vec(qkv_out * n, 0.05),
                qkv_out,
                n,
                true,
            );
            push_di8(
                "blk.0.attn_gate.weight",
                &rng.vec(ssm_d_inner * n, 0.05),
                ssm_d_inner,
                n,
                true,
            );
            push_di8(
                "blk.0.ssm_out.weight",
                &rng.vec(n * ssm_d_inner, 0.05),
                n,
                ssm_d_inner,
                true,
            );
            push_dense(
                "blk.0.ssm_beta.weight",
                4,
                n,
                hv,
                30,
                &bf16_bytes(&rng.vec(hv * n, 0.05)),
            );
            push_dense(
                "blk.0.ssm_alpha.weight",
                4,
                n,
                hv,
                30,
                &bf16_bytes(&rng.vec(hv * n, 0.05)),
            );
            // `ssm_a` is already negative `-exp(A_log)`.
            let ssm_a: Vec<f32> = (0..hv).map(|i| -0.5 - 0.1 * i as f32).collect();
            push_dense("blk.0.ssm_a", 2, hv, 1, 0, &f32_bytes(&ssm_a));
            push_dense(
                "blk.0.ssm_dt.bias",
                2,
                hv,
                1,
                0,
                &f32_bytes(&rng.vec(hv, 0.1)),
            );
            push_dense(
                "blk.0.ssm_conv1d.weight",
                2,
                d_conv,
                qkv_out,
                0,
                &f32_bytes(&rng.vec(qkv_out * d_conv, 0.05)),
            );
            push_dense(
                "blk.0.ssm_norm.weight",
                2,
                d_state,
                1,
                0,
                &f32_bytes(&vec![1.0f32; d_state]),
            );
        } else {
            // Full attention + QSA on layer 1.
            // Interleaved per-head `[q_h(dh) | gate_h(dh)]` = `[2 * heads * dh, n]`.
            push_di8(
                "blk.1.attn_q.weight",
                &rng.vec(2 * heads * dh * n, 0.05),
                2 * heads * dh,
                n,
                true,
            );
            push_di8(
                "blk.1.attn_k.weight",
                &rng.vec(kv_heads * dh * n, 0.05),
                kv_heads * dh,
                n,
                true,
            );
            push_di8(
                "blk.1.attn_v.weight",
                &rng.vec(kv_heads * dh * n, 0.05),
                kv_heads * dh,
                n,
                true,
            );
            push_di8(
                "blk.1.attn_output.weight",
                &rng.vec(n * heads * dh, 0.05),
                n,
                heads * dh,
                true,
            );
            push_dense(
                "blk.1.attn_q_norm.weight",
                2,
                dh,
                1,
                0,
                &f32_bytes(&vec![1.0f32; dh]),
            );
            push_dense(
                "blk.1.attn_k_norm.weight",
                2,
                dh,
                1,
                0,
                &f32_bytes(&vec![1.0f32; dh]),
            );

            // QSA indexer: BF16 in `dense` (`kind=4`) + intentionally different redundant
            // `dense_i8` entries (verifying `dense` takes precedence over `dense_i8`).
            let idx_q = rng.vec(idx_heads * idx_dim * n, 0.05);
            let idx_k = rng.vec(idx_dim * n, 0.05);
            push_dense(
                "blk.1.indexer.q_proj.weight",
                4,
                n,
                idx_heads * idx_dim,
                30,
                &bf16_bytes(&idx_q),
            );
            push_dense(
                "blk.1.indexer.k_proj.weight",
                4,
                n,
                idx_dim,
                30,
                &bf16_bytes(&idx_k),
            );
            push_di8(
                "blk.1.indexer.q_proj.weight",
                &vec![0.0f32; idx_heads * idx_dim * n],
                idx_heads * idx_dim,
                n,
                false,
            );
            push_di8(
                "blk.1.indexer.k_proj.weight",
                &vec![0.0f32; idx_dim * n],
                idx_dim,
                n,
                false,
            );
            push_dense(
                "blk.1.indexer.q_norm.weight",
                2,
                idx_dim,
                1,
                0,
                &f32_bytes(&vec![1.0f32; idx_dim]),
            );
            push_dense(
                "blk.1.indexer.k_norm.weight",
                2,
                idx_dim,
                1,
                0,
                &f32_bytes(&vec![1.0f32; idx_dim]),
            );
        }

        // Router + shared expert.
        push_dense(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            4,
            n,
            experts,
            30,
            &bf16_bytes(&rng.vec(experts * n, 0.1)),
        );
        push_dense(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            4,
            n,
            1,
            30,
            &bf16_bytes(&rng.vec(n, 0.05)),
        );
        push_di8(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            &rng.vec(shexp * n, 0.05),
            shexp,
            n,
            true,
        );
        push_di8(
            &format!("blk.{l}.ffn_up_shexp.weight"),
            &rng.vec(shexp * n, 0.05),
            shexp,
            n,
            true,
        );
        push_di8(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            &rng.vec(n * shexp, 0.05),
            n,
            shexp,
            true,
        );
    }
    for (name, in_dim, out_dim) in di8_kind0 {
        push_dense(&name, 0, in_dim, out_dim, 8, &[]);
    }

    // 6. `experts` + `experts.layout` (`# experts v6`, NVFP4 `gu_type=40, d_type=40`).
    let mut exp_sec = Vec::new();
    let mut exp_layout = String::from("# experts v6: layer gu_type d_type offset blob_bytes\n");
    let mat_bytes = (ffn * n / 64) * 36;
    let blob_bytes = 3 * mat_bytes + 16;
    for l in 0..layers {
        let layer_off = exp_sec.len();
        for _e in 0..experts {
            let (g_b, s_g) = encode_nvfp4_matrix(&rng.vec(ffn * n, 0.05), ffn, n);
            let (u_b, s_u) = encode_nvfp4_matrix(&rng.vec(ffn * n, 0.05), ffn, n);
            let (d_b, s_d) = encode_nvfp4_matrix(&rng.vec(n * ffn, 0.05), n, ffn);
            assert_eq!(g_b.len(), mat_bytes);
            assert_eq!(u_b.len(), mat_bytes);
            assert_eq!(d_b.len(), mat_bytes);
            exp_sec.extend_from_slice(&g_b);
            exp_sec.extend_from_slice(&u_b);
            exp_sec.extend_from_slice(&d_b);
            for s in [s_g, s_u, s_d, 0.0f32] {
                exp_sec.extend_from_slice(&s.to_le_bytes());
            }
        }
        exp_layout.push_str(&format!("{l} 40 40 {layer_off} {blob_bytes}\n"));
    }

    // 7. Tokenizer vocab + `gguf_kv` (note: NO top-level `meta.arch`, NO `tokenizer.chat_template`).
    let mut tokens: Vec<String> = Vec::with_capacity(vocab);
    let mut token_types: Vec<i32> = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let (tok, ty) = match i {
            0 => ("<|im_start|>".to_string(), 3),
            1 => ("<|im_end|>".to_string(), 3),
            2 => ("<|endoftext|>".to_string(), 3),
            3 => ("<think>".to_string(), 3),
            4 => ("</think>".to_string(), 3),
            _ => (format!("t{i}"), 1),
        };
        tokens.push(tok);
        token_types.push(ty);
    }

    let mut gguf_kv = Map::new();
    gguf_kv.insert("general.architecture".into(), json!("qwen4exp"));
    gguf_kv.insert("general.name".into(), json!("Synthetic-Qwen4-Basalt"));
    gguf_kv.insert("qwen4exp.block_count".into(), json!(layers));
    gguf_kv.insert("qwen4exp.context_length".into(), json!(4096));
    gguf_kv.insert("qwen4exp.embedding_length".into(), json!(n));
    gguf_kv.insert("qwen4exp.attention.head_count".into(), json!(heads));
    gguf_kv.insert("qwen4exp.attention.head_count_kv".into(), json!(kv_heads));
    gguf_kv.insert("qwen4exp.attention.key_length".into(), json!(dh));
    gguf_kv.insert("qwen4exp.attention.value_length".into(), json!(dh));
    gguf_kv.insert(
        "qwen4exp.attention.layer_norm_rms_epsilon".into(),
        json!(1e-6),
    );
    gguf_kv.insert(
        "qwen4exp.attention.recurrent_layers".into(),
        json!([true, false]),
    );
    gguf_kv.insert("qwen4exp.attention.compress_ratios".into(), json!([0, 4]));
    gguf_kv.insert("qwen4exp.attention.indexer.top_k".into(), json!(8));
    gguf_kv.insert(
        "qwen4exp.attention.indexer.head_count".into(),
        json!(idx_heads),
    );
    gguf_kv.insert(
        "qwen4exp.attention.indexer.key_length".into(),
        json!(idx_dim),
    );
    gguf_kv.insert("qwen4exp.rope.freq_base".into(), json!(10_000_000.0));
    gguf_kv.insert("qwen4exp.rope.dimension_count".into(), json!(rope_dim));
    gguf_kv.insert("qwen4exp.rope.scaling.type".into(), json!("none"));
    gguf_kv.insert("qwen4exp.hyper_connection.count".into(), json!(hc));
    gguf_kv.insert("qwen4exp.hyper_connection.low_rank".into(), json!(hc_lr));
    gguf_kv.insert("qwen4exp.ssm.conv_kernel".into(), json!(d_conv));
    gguf_kv.insert("qwen4exp.ssm.inner_size".into(), json!(ssm_d_inner));
    gguf_kv.insert("qwen4exp.ssm.state_size".into(), json!(d_state));
    gguf_kv.insert("qwen4exp.ssm.time_step_rank".into(), json!(hv));
    gguf_kv.insert("qwen4exp.ssm.group_count".into(), json!(hk));
    gguf_kv.insert("qwen4exp.expert_count".into(), json!(experts));
    gguf_kv.insert("qwen4exp.expert_used_count".into(), json!(used));
    gguf_kv.insert("qwen4exp.expert_feed_forward_length".into(), json!(ffn));
    gguf_kv.insert(
        "qwen4exp.expert_shared_feed_forward_length".into(),
        json!(shexp),
    );
    gguf_kv.insert("qwen4exp.expert_weights_norm".into(), json!(true));
    gguf_kv.insert("qwen4exp.ple.layers".into(), json!([0]));
    gguf_kv.insert("qwen4exp.ple.ngram_size".into(), json!(ple_ngram));
    gguf_kv.insert("qwen4exp.ple.heads_per_ngram".into(), json!(ple_hpn));
    gguf_kv.insert("qwen4exp.ple.conv_kernel".into(), json!(ple_conv));
    gguf_kv.insert(
        "qwen4exp.embedding_length_per_layer_input".into(),
        json!(ple_dim),
    );
    gguf_kv.insert("qwen4exp.ple.eos_token_id".into(), json!(2));
    gguf_kv.insert(
        "qwen4exp.ple.layer_multipliers".into(),
        json!([1000003u64, 1000033u64, 1000037u64]),
    );
    gguf_kv.insert(
        "qwen4exp.ple.head_vocab_sizes".into(),
        json!([64u64, 64u64, 64u64, 64u64]),
    );
    gguf_kv.insert(
        "qwen4exp.ple.head_offsets".into(),
        json!([0u64, 64u64, 128u64, 192u64]),
    );
    gguf_kv.insert("tokenizer.ggml.model".into(), json!("gpt2"));
    gguf_kv.insert("tokenizer.ggml.pre".into(), json!("qwen4"));
    gguf_kv.insert("tokenizer.ggml.tokens".into(), json!(tokens));
    gguf_kv.insert("tokenizer.ggml.token_type".into(), json!(token_types));
    gguf_kv.insert("tokenizer.ggml.merges".into(), json!(Vec::<String>::new()));
    gguf_kv.insert("tokenizer.ggml.bos_token_id".into(), json!(2));
    gguf_kv.insert("tokenizer.ggml.eos_token_id".into(), json!(1));
    gguf_kv.insert("tokenizer.ggml.padding_token_id".into(), json!(2));
    gguf_kv.insert("tokenizer.ggml.add_bos_token".into(), json!(false));
    gguf_kv.insert("tokenizer.chat_protocol".into(), json!("qwen4"));

    let meta = json!({
        "name": "Synthetic-Qwen4-Basalt",
        "tensors": meta_tensors,
        "head_i8": {
            "in": n,
            "out": vocab,
            "scales_offset": head_scales_off
        },
        "hc_fp8": {
            "tensors": Value::Object(hc_tensors)
        },
        "dense_i8": {
            "tensors": Value::Object(di8_tensors)
        },
        "gguf_kv": Value::Object(gguf_kv)
    });

    let sections: Vec<(&str, Vec<u8>)> = vec![
        ("meta", serde_json::to_vec(&meta).unwrap()),
        ("gguf", gguf_sec),
        ("dense", dense_sec),
        ("dense.index", dense_idx.into_bytes()),
        ("head_i8", head_sec),
        ("hc_fp8", hc_sec),
        ("dense_i8", di8_sec),
        ("experts", exp_sec),
        ("experts.layout", exp_layout.into_bytes()),
    ];
    write_basalt_v2(path, &sections);
}

#[test]
fn basalt_rejects_unknown_arch_with_supported_list() {
    let dir = std::env::temp_dir().join(format!("q4b-unknown-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("gemma4.basalt");
    let meta = json!({
        "arch": "gemma4",
        "tensors": [],
        "gguf_kv": {"general.architecture": "gemma4"}
    });
    write_basalt_v2(&p, &[("meta", serde_json::to_vec(&meta).unwrap())]);
    let err = basalt::Pack::open(&p).expect_err("must fail closed");
    let msg = err.to_string();
    assert!(msg.contains("gemma4"), "error missing arch: {msg}");
    assert!(
        msg.contains("hy4flash") && msg.contains("deepseek41") && msg.contains("qwen4exp"),
        "error missing supported list: {msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_basalt_pack_config_staging_template_and_sched_equivalence() {
    let dir = std::env::temp_dir().join(format!("q4b-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("qwen4_synth.basalt");
    write_synthetic_qwen4_basalt(&p);

    // 1. Pack open, config, PLE staging (`engram_ram_offset` > 0 regression check).
    let mut pack = basalt::Pack::open(&p).expect("open qwen4exp .basalt");
    assert_eq!(pack.arch, "qwen4exp");
    assert!(pack.engram_or_ple_bytes() > 0);
    let cfg = pack.config().expect("pack.config()");
    assert_eq!(cfg.model.architecture, "qwen4exp");
    let q4 = cfg.model.qwen4.as_ref().expect("qwen4 config");
    assert_eq!(q4.is_recurrent, vec![true, false]);
    assert_eq!(q4.qsa_compress_ratios, vec![0, 4]);
    assert_eq!(q4.qsa_top_k, Some(8));
    assert!(!q4.mtp_block);
    assert!(q4.ple.is_some());

    let ple_before = pack
        .tensor("per_layer_token_embd.weight")
        .unwrap()
        .data
        .clone();
    let staged_bytes = pack.stage_engram_in_ram().expect("stage PLE in RAM");
    assert_eq!(staged_bytes, ple_before.len());
    assert!(
        pack.engram_ram_offset > 0,
        "PLE offset inside gguf must be nonzero"
    );
    let ple_after = pack
        .tensor("per_layer_token_embd.weight")
        .unwrap()
        .data
        .clone();
    assert_eq!(
        ple_before.as_ref(),
        ple_after.as_ref(),
        "staged PLE bytes must match mmap bytes exactly"
    );

    // 2. Default Qwen4 chat template fallback (`tokenizer.chat_protocol = "qwen4"`).
    let tmeta = pack.tokenizer_meta().expect("tokenizer_meta");
    assert!(tmeta.chat_template.is_some());
    let tok = Tokenizer::from_gguf(&tmeta, p.to_str().unwrap()).expect("Tokenizer::from_gguf");
    assert_eq!(
        tok.supported_reasoning_efforts(),
        Some(&["off", "low", "medium", "high", "xhigh"][..])
    );
    let msgs = vec![json!({"role": "user", "content": "Hello"})];
    let with_think = tok
        .apply_chat_template_with_options(
            &msgs,
            &ChatTemplateOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        with_think.ends_with("<|im_start|>assistant\n<think>\n"),
        "unexpected default thinking render: {with_think:?}"
    );
    assert!(tok.prompt_opens_thinking(&with_think));

    let no_think = tok
        .apply_chat_template_with_options(
            &msgs,
            &ChatTemplateOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "unexpected no-think render: {no_think:?}"
    );
    assert!(!tok.prompt_opens_thinking(&no_think));

    let with_tools = tok
        .apply_chat_template_with_options(
            &[
                json!({"role": "user", "content": "Weather?"}),
                json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]
                }),
                json!({"role": "tool", "content": "sunny"}),
            ],
            &ChatTemplateOptions {
                add_generation_prompt: true,
                tools: Some(vec![json!({"type": "function", "function": {"name": "get_weather"}})]),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(with_tools.contains("<tools>") && with_tools.contains("<function=get_weather>"));
    assert!(with_tools.contains("<parameter=city>\nTokyo\n</parameter>"));
    assert!(with_tools.contains("<tool_response>\nsunny\n</tool_response>"));

    let bad_eff = tok.apply_chat_template_with_options(
        &msgs,
        &ChatTemplateOptions {
            add_generation_prompt: true,
            reasoning_effort: Some("bogus_level".into()),
            ..Default::default()
        },
    );
    assert!(
        bad_eff.is_err(),
        "invalid reasoning_effort must fail closed"
    );

    // 3. CPU load, scheduler equivalence (`verify sched`), and `SupportsMoE` usage recording.
    let loaded = load_model(&p, verify::cpu_backend()).expect("load_model(.basalt)");
    // Verify `dense` BF16 indexer won over zeroed redundant `dense_i8` entry.
    assert!(loaded
        .backend
        .has_weight("model.layers.1.self_attn.indexer.q_proj"));
    let prompt: Vec<u32> = vec![5, 12, 23, 44, 55, 66, 77, 88, 99, 105, 111, 120];
    let base = low_latency_logits(&loaded, &prompt, 3, |_| {}).expect("low_latency_logits");
    let moe = loaded.model.as_moe().expect("Qwen4ForCausalLM::as_moe()");
    assert_eq!(moe.first_moe_layer(), 0);
    assert_eq!(moe.num_experts(), 4);
    assert_eq!(moe.experts_per_tok(), 2);
    assert!(!moe.last_expert_usage(0).is_empty());
    assert!(!moe.last_expert_usage(1).is_empty());

    let chunked = throughput_logits(&loaded, std::slice::from_ref(&prompt), 3, |c| {
        c.scheduler.per_request_chunk_cap = 3;
        c.scheduler.max_prefill_tokens = 5;
        c.scheduler.max_num_batched_tokens = 7;
        c.scheduler.block_size = 4;
    })
    .expect("throughput_logits");
    let d_sched = compare_logits(&base, &chunked[0]);
    assert!(
        d_sched.passes(1e-4),
        "scheduler invariance failed: max_abs={:.3e} argmax_mm={}",
        d_sched.max_abs,
        d_sched.argmax_mismatches
    );

    // 4. CUDA ⇄ CPU cross-verification (full VRAM tier + partial VRAM tier with HostExpertCache).
    #[cfg(feature = "cuda")]
    {
        use backend_cuda::host_cache::{ExpertBackingSource, HostExpertCache};
        use backend_cuda::{CudaBackend, CudaOptions};
        use engine_core::ComputeBackend as _;
        use std::sync::Arc;

        let tokens = &[5u32, 12, 23, 44, 55, 66, 77, 88];
        let cpu_ref = low_latency_logits(&loaded, tokens, 4, |_| {}).unwrap();

        // 4a. Full VRAM tier (`init_expert_tier` warming all 2*4 = 8 experts).
        let cuda_full = Arc::new(
            CudaBackend::new(CudaOptions {
                host_experts: true,
                cpu_experts: true,
                ..Default::default()
            })
            .expect("CudaBackend"),
        );
        let cuda_loaded = load_model(&p, cuda_full.clone()).expect("load_model CUDA");
        let slot_bytes = cuda_full.expert_slot_bytes(0);
        assert!(slot_bytes > 0);
        let slots = cuda_full.init_expert_tier(slot_bytes, Some(16), 0).unwrap();
        assert!(slots >= 8);
        let pairs: Vec<(usize, usize)> = (0..2).flat_map(|l| (0..4).map(move |e| (l, e))).collect();
        let warmed = cuda_full
            .warm_expert_tier_pairs(&pairs, &|l, e| {
                let b = cuda_full.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                Ok((b.as_ptr(), b.len()))
            })
            .unwrap();
        assert_eq!(warmed, 8);
        let got_full = low_latency_logits(&cuda_loaded, tokens, 4, |_| {}).unwrap();
        let d_full = compare_logits(&cpu_ref, &got_full);
        eprintln!(
            "qwen4_basalt CUDA full-tier vs CPU: max_abs={:.3e} mean_abs={:.3e} argmax_mm={}",
            d_full.max_abs, d_full.mean_abs, d_full.argmax_mismatches
        );
        assert!(
            d_full.passes(5e-3),
            "CUDA full-tier mismatch: max_abs={:.3e} argmax_mm={}",
            d_full.max_abs,
            d_full.argmax_mismatches
        );

        // 4b. Partial VRAM tier (2 slots) + HostExpertCache Tier-2/Tier-3 fallback.
        let cuda_part = Arc::new(
            CudaBackend::new(CudaOptions {
                host_experts: true,
                cpu_experts: true,
                ..Default::default()
            })
            .expect("CudaBackend partial"),
        );
        let cuda_part_loaded = load_model(&p, cuda_part.clone()).expect("load_model CUDA partial");
        let _ = cuda_part.init_expert_tier(slot_bytes, Some(2), 0).unwrap();
        let _ = cuda_part
            .warm_expert_tier_pairs(&[(0, 0), (1, 0)], &|l, e| {
                let b = cuda_part.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                Ok((b.as_ptr(), b.len()))
            })
            .unwrap();
        let cache = Arc::new(HostExpertCache::new(slot_bytes, 4).unwrap());
        for &(l, e) in &pairs {
            let b = cuda_part
                .weight_blob(&format!("blk.{l}.experts.{e}.blob"))
                .unwrap();
            cache.register(
                l,
                e,
                ExpertBackingSource::Contiguous {
                    data: b,
                    file_hint: None,
                },
            );
        }
        cuda_part.init_host_expert_cache(cache);
        let got_part = low_latency_logits(&cuda_part_loaded, tokens, 4, |_| {}).unwrap();
        let d_part = compare_logits(&cpu_ref, &got_part);
        eprintln!(
            "qwen4_basalt CUDA partial-tier vs CPU: max_abs={:.3e} mean_abs={:.3e} argmax_mm={}",
            d_part.max_abs, d_part.mean_abs, d_part.argmax_mismatches
        );
        assert!(
            d_part.passes(5e-3),
            "CUDA partial-tier mismatch: max_abs={:.3e} argmax_mm={}",
            d_part.max_abs,
            d_part.argmax_mismatches
        );
        let _ = cuda_part.device_description();
    }

    let _ = std::fs::remove_dir_all(&dir);
}
