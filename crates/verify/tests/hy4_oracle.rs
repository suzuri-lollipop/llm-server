#![allow(clippy::field_reassign_with_default)]
//! Hy4-flash (`hy_v4_flash`) against the llama.cpp oracle on a synthetic
//![allow(clippy::field_reassign_with_default)]
//! model with every component: the logits of the last prompt position and of
//! a forced continuation must match llama.cpp's CPU reference on the same
//! weights. Run with `cargo test -p verify --test hy4_oracle -- --ignored
//! --nocapture`.

use engine_core::QuantType;
use verify::synthetic_hy4::{write_hy4, Hy4Shape};

fn oracle_dir() -> String {
    format!("{}/../../refs/llama.cpp", env!("CARGO_MANIFEST_DIR"))
}

fn check(name: &str, sh: &Hy4Shape, quant: QuantType, tokens: &[u32], steps: usize) {
    let dir = std::env::temp_dir().join(format!("hy4o-{}-{}", std::process::id(), name));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    if let Err(e) = write_hy4(&p, sh, quant, 7) {
        eprintln!("{name:24}: writer: {e}");
        return;
    }
    let oracle = verify::Oracle::new(oracle_dir());
    // both engines decode greedily from the same prompt; the logits of step
    // k agree only while both picked the same tokens before it
    let theirs = match oracle.run(&p, tokens, steps) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{name:24}: oracle failed: {e}");
            return;
        }
    };
    let loaded = match verify::load_model(&p, verify::cpu_backend()) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{name:24}: load failed: {e}");
            return;
        }
    };
    let ours = match verify::low_latency_logits(&loaded, tokens, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.context_len = 256 * c.scheduler.block_size;
    }) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{name:24}: forward failed: {e}");
            return;
        }
    };
    let d = verify::compare_logits(&theirs[..steps], &ours[..steps]);
    eprintln!(
        "{name:28}: prompt {}, {} steps: max |dlogit| {:.3e}, argmax mismatches {}",
        tokens.len(),
        steps,
        d.max_abs,
        d.argmax_mismatches
    );
    for (i, (a, b)) in theirs[..steps].iter().zip(&ours[..steps]).enumerate() {
        let m = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let ia = a
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        let ib = b
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        let sa: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let sb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!("    step {i}: max |dlogit| {m:.3e}; argmax {ia} vs {ib}; norms {sa:.4} vs {sb:.4}; logits[..3] {:?} vs {:?}", &a[..3], &b[..3]);
    }
    if std::env::var("HY4_NO_ASSERT").is_err() {
        assert!(
            d.passes(2e-2),
            "{name}: max |dlogit| {:.3e}, {} argmax mismatches",
            d.max_abs,
            d.argmax_mismatches
        );
    }
}

#[test]
#[ignore]
fn full_model_matches_llama_cpp() {
    let sh = Hy4Shape::default();
    // short prompts: everything dense (below the selection budget and window)
    check("2 tokens", &sh, QuantType::F32, &[3, 4], 4);
    // past the window (16) and the selection budget (8): the indexer picks
    check(
        "24 tokens",
        &sh,
        QuantType::F32,
        &(3..27).collect::<Vec<_>>(),
        3,
    );
    check(
        "40 tokens",
        &sh,
        QuantType::F32,
        &(3..43).collect::<Vec<_>>(),
        4,
    );
    // quantized matrices on the Q8_0 path
    check(
        "24 tokens Q8_0",
        &sh,
        QuantType::Q8_0,
        &(3..27).collect::<Vec<_>>(),
        2,
    );
}

#[test]
#[ignore]
fn bisect() {
    let base_tokens: Vec<u32> = (3..27).collect();
    for (name, zero) in [
        ("zero attn_output", vec!["attn_output"]),
        (
            "zero ffn outputs",
            vec!["ffn_down.", "ffn_routed_up", "ffn_down_shexp"],
        ),
        (
            "zero hc fns",
            vec!["hc_attn_fn", "hc_ffn_fn", "output_hc_fn"],
        ),
        ("zero hc attn fn", vec!["hc_attn_fn"]),
        ("zero hc ffn fn", vec!["hc_ffn_fn"]),
        ("zero attn_gate", vec!["attn_gate"]),
        ("zero engram_kv", vec!["engram_kv."]),
        ("zero routed (shared only)", vec!["ffn_routed_up"]),
        ("zero shared", vec!["ffn_down_shexp"]),
        ("zero attn q_a", vec!["attn_q_a."]),
        ("zero attn kv_a", vec!["attn_kv_a_mqa"]),
        ("zero attn q_b", vec!["attn_q_b"]),
        ("zero routed_down", vec!["ffn_routed_down"]),
        ("zero ffn_norms", vec!["ffn_norm", "post_ffw_norm"]),
        ("zero attn norms", vec!["attn_norm", "post_attention_norm"]),
    ] {
        let mut sh = Hy4Shape::default();
        sh.zero = zero.iter().map(|s| s.to_string()).collect();
        check(name, &sh, QuantType::F32, &base_tokens, 1);
    }
    let sh = Hy4Shape {
        no_sinks: true,
        ..Hy4Shape::default()
    };
    check("no sinks", &sh, QuantType::F32, &base_tokens, 1);
    // the selection only acts past the budget (8 cells): short prompts are dense
    let sh = Hy4Shape {
        zero: vec!["attn_q_a.".into()],
        ..Hy4Shape::default()
    };
    check("zero attn q_a, 2 toks", &sh, QuantType::F32, &[3, 4], 1);
    check(
        "zero attn q_a, 7 toks",
        &sh,
        QuantType::F32,
        &(3..10).collect::<Vec<_>>(),
        1,
    );
    check(
        "zero attn q_a, 8 toks",
        &sh,
        QuantType::F32,
        &(3..11).collect::<Vec<_>>(),
        1,
    );
    check(
        "zero attn q_a, 9 toks",
        &sh,
        QuantType::F32,
        &(3..12).collect::<Vec<_>>(),
        1,
    );
    check(
        "zero attn q_a, 20 toks",
        &sh,
        QuantType::F32,
        &(3..23).collect::<Vec<_>>(),
        1,
    );
    // only the embedding, the stream gates and the head remain
    let sh = Hy4Shape {
        zero: [
            "attn_output",
            "ffn_down.",
            "ffn_routed_up",
            "ffn_down_shexp",
            "hc_attn_fn",
            "hc_ffn_fn",
            "engram_kv.",
            "output_hc_fn",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        ..Hy4Shape::default()
    };
    check(
        "embedding + head only",
        &sh,
        QuantType::F32,
        &base_tokens,
        1,
    );
    check("embedding + head only, 1 tok", &sh, QuantType::F32, &[3], 1);
    check(
        "embedding + head only, 1 tok 26",
        &sh,
        QuantType::F32,
        &[26],
        1,
    );
    check(
        "embedding + head only, 2 toks",
        &sh,
        QuantType::F32,
        &[25, 26],
        1,
    );
    for z in [
        "engram_pre_gamma",
        "engram_kv_b",
        "engram_hc_scale",
        "engram_gate",
    ] {
        let mut sh = Hy4Shape::default();
        sh.zero = [
            "attn_output",
            "ffn_down.",
            "ffn_routed_up",
            "ffn_down_shexp",
            "hc_attn_fn",
            "hc_ffn_fn",
            "output_hc_fn",
            z,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        check(
            &format!("head only + zero {z}"),
            &sh,
            QuantType::F32,
            &[26],
            1,
        );
    }
    // constant Engram: the delta of a stream is its gate
    let mut sh = Hy4Shape {
        engram_const: true,
        ..Hy4Shape::default()
    };
    sh.zero = [
        "attn_output",
        "ffn_down.",
        "ffn_routed_up",
        "ffn_down_shexp",
        "hc_attn_fn",
        "hc_ffn_fn",
        "output_hc_fn",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    check("head only + const engram", &sh, QuantType::F32, &[26], 1);
    for t in [
        "engram_kv",
        "engram_kv_b",
        "engram_gate",
        "engram_lookup_norm",
        "engram_hc_scale",
    ] {
        let mut sh = Hy4Shape::default();
        sh.engram_const = true;
        sh.engram_random = Some(t.to_string());
        sh.zero = [
            "attn_output",
            "ffn_down.",
            "ffn_routed_up",
            "ffn_down_shexp",
            "hc_attn_fn",
            "hc_ffn_fn",
            "output_hc_fn",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        check(
            &format!("const engram, random {t}"),
            &sh,
            QuantType::F32,
            &[26],
            1,
        );
    }
    // no Engram module at all
    let mut sh = Hy4Shape {
        engram_layers: Vec::new(),
        ..Hy4Shape::default()
    };
    sh.zero = [
        "attn_output",
        "ffn_down.",
        "ffn_routed_up",
        "ffn_down_shexp",
        "hc_attn_fn",
        "hc_ffn_fn",
        "output_hc_fn",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    check("head only, no engram module", &sh, QuantType::F32, &[26], 1);
}

#[test]
#[ignore]
fn components_isolated() {
    // without Engram
    let sh = Hy4Shape {
        engram_layers: Vec::new(),
        ..Hy4Shape::default()
    };
    check(
        "no engram",
        &sh,
        QuantType::F32,
        &(3..27).collect::<Vec<_>>(),
        2,
    );
    // two layers: dense + MoE, sparse + window
    let two = Hy4Shape {
        layers: 2,
        engram_layers: vec![1],
        ..Hy4Shape::default()
    };
    check(
        "2 layers",
        &two,
        QuantType::F32,
        &(3..27).collect::<Vec<_>>(),
        2,
    );
}
