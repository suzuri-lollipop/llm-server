//! Independent f64 reference for a single token: the engine's FP32 logits must
//! be within float rounding of it.

use std::sync::Arc;
use verify::{load_model, low_latency_logits};

fn rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}

fn matvec(x: &[f64], w: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows)
        .map(|r| (0..cols).map(|c| x[c] * w[r * cols + c]).sum())
        .collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[test]
fn single_token_matches_f64_reference() {
    let default_model =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stories260K-f32.gguf");
    let path = std::env::var("VERIFY_MODEL")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
        .or_else(|| {
            default_model
                .exists()
                .then(|| default_model.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "/tmp/stories260K.gguf".to_string());
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let cpu = Arc::new(backend_cpu::CpuBackend::default());
    let loaded = load_model(&path, cpu.clone() as Arc<dyn engine_core::ComputeBackend>).unwrap();
    let c = &loaded.info.config.model;
    let f = |p: &str| {
        cpu.weight_f32(p)
            .unwrap()
            .into_iter()
            .map(|v| v as f64)
            .collect::<Vec<f64>>()
    };
    let (h, nh, nkv, hd) = (
        c.hidden_size,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim(),
    );
    let tok = 7u32;
    let emb = f("model.embed_tokens");
    let mut x: Vec<f64> = emb[tok as usize * h..(tok as usize + 1) * h].to_vec();
    for l in 0..c.num_layers {
        let p = format!("model.layers.{l}");
        let xn = rmsnorm(
            &x,
            &f(&format!("{p}.input_layernorm")),
            c.rms_norm_eps as f64,
        );
        let (wq, wk, wv) = (
            f(&format!("{p}.self_attn.q_proj")),
            f(&format!("{p}.self_attn.k_proj")),
            f(&format!("{p}.self_attn.v_proj")),
        );
        let (q, k, v) = (
            matvec(&xn, &wq, nh * hd, h),
            matvec(&xn, &wk, nkv * hd, h),
            matvec(&xn, &wv, nkv * hd, h),
        );
        // single token: attention output is v (softmax over one element)
        let per_head = nh / nkv;
        let mut attn = vec![0f64; nh * hd];
        for h_ in 0..nh {
            let kv = h_ / per_head;
            for d in 0..hd {
                attn[h_ * hd + d] = v[kv * hd + d];
            }
        }
        let o = matvec(&attn, &f(&format!("{p}.self_attn.o_proj")), h, h);
        x = x.iter().zip(o).map(|(a, b)| a + b).collect();
        let xn = rmsnorm(
            &x,
            &f(&format!("{p}.post_attention_layernorm")),
            c.rms_norm_eps as f64,
        );
        let g = matvec(
            &xn,
            &f(&format!("{p}.mlp.gate_proj")),
            c.intermediate_size,
            h,
        );
        let u = matvec(&xn, &f(&format!("{p}.mlp.up_proj")), c.intermediate_size, h);
        let act: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
        let d = matvec(
            &act,
            &f(&format!("{p}.mlp.down_proj")),
            h,
            c.intermediate_size,
        );
        x = x.iter().zip(d).map(|(a, b)| a + b).collect();
        let _ = (q, k);
    }
    let xn = rmsnorm(&x, &f("model.norm"), c.rms_norm_eps as f64);
    let logits64 = matvec(&xn, &f("lm_head"), c.vocab_size, h);
    let ours = low_latency_logits(&loaded, &[tok], 1, |_| {}).unwrap();
    let mut max = 0f64;
    for (a, b) in logits64.iter().zip(&ours[0]) {
        max = max.max((a - *b as f64).abs());
    }
    eprintln!("max |f64 ref - engine fp32| = {max:.3e}");
    assert!(
        max < 2e-4,
        "engine deviates from the f64 reference by {max:.3e}"
    );
}
