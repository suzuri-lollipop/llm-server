//! Feature bisect for the Qwen4 implementation against the llama.cpp oracle:
//! each variant toggles one component (or sequence length) and reports the
//! max logit deviation. Run with `cargo test -p verify --test qwen4_bisect
//! -- --ignored --nocapture`.

use verify::synthetic::{write_qwen4_with, Qwen4Shape};

fn run(name: &str, tokens: &[u32], tweak: impl Fn(&mut Qwen4Shape)) {
    run_q(name, tokens, engine_core::QuantType::F32, tweak)
}

fn run_q(
    name: &str,
    tokens: &[u32],
    quant: engine_core::QuantType,
    tweak: impl Fn(&mut Qwen4Shape),
) {
    let dir = std::env::temp_dir().join(format!(
        "q4b-{}-{}",
        std::process::id(),
        name.replace(' ', "_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut sh = Qwen4Shape::default();
    tweak(&mut sh);
    let p = dir.join("m.gguf");
    let Ok(_) = write_qwen4_with(&p, &sh, quant, 42) else {
        eprintln!("{name:22}: synthetic writer cannot produce {quant:?} for this shape");
        return;
    };
    let oracle_bin = verify::Oracle::new(format!(
        "{}/../../refs/llama.cpp",
        env!("CARGO_MANIFEST_DIR")
    ));
    if !oracle_bin.available() && !oracle_bin.llama_cpp.join("build/src/libllama.a").exists() {
        eprintln!("skipping {name}: llama.cpp oracle not built");
        return;
    }
    let oracle = oracle_bin
        .run(&p, tokens, 1)
        .unwrap_or_else(|e| panic!("{name}: oracle failed: {e}"));
    let loaded = verify::load_model(&p, verify::cpu_backend()).unwrap();
    let ours = verify::low_latency_logits(&loaded, tokens, 1, |_| {}).unwrap();
    let d = verify::compare_logits(&oracle[..1], &ours[..1]);
    eprintln!(
        "{name:22}: tokens {} max {:.3e} argmax mismatches {}",
        tokens.len(),
        d.max_abs,
        d.argmax_mismatches
    );
    assert!(
        d.passes(1e-2),
        "{name}: max {:.3e} argmax mismatches {}",
        d.max_abs,
        d.argmax_mismatches
    );
}

fn two_layer(s: &mut Qwen4Shape) {
    s.layers = 2;
    s.interval = 2;
}

#[test]
#[ignore]
fn bisect() {
    // zero_mode bitmask (+16): 1 FFN, 2 DeltaNet, 4 GQA, 8 PLE
    run("full 4L", &[1, 2], |_| {});
    run("2L both", &[1, 2], two_layer);
    run("2L gqa-only", &[1, 2], |s| {
        two_layer(s);
        s.zero_mode = 16 + 1 + 2 + 8;
    });
    run("2L deltanet-only", &[1, 2], |s| {
        two_layer(s);
        s.zero_mode = 16 + 1 + 4 + 8;
    });
    run("2L no-ffn-ple", &[1, 2], |s| {
        two_layer(s);
        s.zero_mode = 16 + 1 + 8;
    });
    run("2L no-ple", &[1, 2], |s| {
        two_layer(s);
        s.zero_mode = 16 + 8;
    });
    run("2L no-ffn", &[1, 2], |s| {
        two_layer(s);
        s.zero_mode = 16 + 1;
    });
    run("2L hc2", &[1, 2], |s| {
        two_layer(s);
        s.hc = 2;
    });
    run("2L T1", &[1], two_layer);
    run("2L T2", &[1, 2], two_layer);
    run("2L T4", &[1, 2, 3, 4], two_layer);
}

/// Fewer key heads than value heads: the GGUF V heads are in tiled order and
/// V head `j` must pair with key head `j % Hk`. Both the DeltaNet state and
/// the merged qkv/gate/beta/alpha rows change width, so every projection is
/// exercised against the oracle.
#[test]
#[ignore]
fn tiled_v_heads() {
    run("tiled 4L Hk2 Hv4", &[1, 2], |s| s.hk = Some(2));
    run("tiled 4L Hk1 Hv4", &[1, 2, 3], |s| s.hk = Some(1));
    run("tiled 2L T4", &[1, 2, 3, 4], |s| {
        two_layer(s);
        s.hk = Some(2);
    });
}

/// `attention.compress_ratios` nonzero (QSA layers): the engine attends
/// densely and the reference keeps every pool while the sequence fits the
/// selection budget, so the two must agree token for token.
#[test]
#[ignore]
fn qsa_dense_within_budget() {
    run("qsa compress4 4L", &[1, 2], |s| s.compress = 4);
    run("qsa compress4 T6", &[1, 2, 3, 4, 5, 6], |s| s.compress = 4);
    run("qsa compress2 2L", &[1, 2, 3], |s| {
        two_layer(s);
        s.compress = 2;
    });
}

/// Oracle self-consistency: the same weights with `compress_ratios` at 0 and
/// at 4 must give the same logits while every sequence fits the budget (the
/// reference keeps every pool). This pins down whether a deviation is ours.
#[test]
#[ignore]
fn oracle_qsa_vs_dense() {
    let dir = std::env::temp_dir().join(format!("q4b-ora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let oracle = verify::Oracle::new(format!(
        "{}/../../refs/llama.cpp",
        env!("CARGO_MANIFEST_DIR")
    ));
    for tokens in [
        &[1u32, 2][..],
        &[1, 2, 3],
        &[1, 2, 3, 4],
        &[1, 2, 3, 4, 5, 6],
    ] {
        let mut outs = Vec::new();
        for compress in [0u32, 2, 4] {
            let sh = Qwen4Shape {
                compress,
                ..Qwen4Shape::default()
            };
            let p = dir.join(format!("m{compress}.gguf"));
            write_qwen4_with(&p, &sh, engine_core::QuantType::F32, 42).unwrap();
            let o = oracle.run(&p, tokens, 1).unwrap();
            outs.push(o[..1].to_vec());
        }
        let d02 = verify::compare_logits(&outs[0], &outs[1]);
        let d04 = verify::compare_logits(&outs[0], &outs[2]);
        eprintln!(
            "T{} dense-vs-compress2 max {:.3e}  dense-vs-compress4 max {:.3e}",
            tokens.len(),
            d02.max_abs,
            d04.max_abs
        );
        assert!(
            d02.passes(1e-2),
            "T{} dense-vs-compress2 failed: max {:.3e} argmax_mm {}",
            tokens.len(),
            d02.max_abs,
            d02.argmax_mismatches
        );
        assert!(
            d04.passes(1e-2),
            "T{} dense-vs-compress4 failed: max {:.3e} argmax_mm {}",
            tokens.len(),
            d04.max_abs,
            d04.argmax_mismatches
        );
    }
}

/// The same synthetic shapes with the quantized weight types the real
/// checkpoints use: the packed GEMV and the zero-copy row splits of merged
/// Q8_0 tensors are only exercised with real quantization.
#[test]
#[ignore]
fn quantized_qwen4() {
    // Q8_0 is the checkpoint format; the K-quants only where every synthetic
    // tensor is block-aligned for the writer
    for q in [
        engine_core::QuantType::Q8_0,
        engine_core::QuantType::Q4K,
        engine_core::QuantType::Q6K,
    ] {
        run_q(&format!("q4L {q:?}"), &[1, 2, 3], q, |_| {});
        run_q(&format!("qtiled {q:?}"), &[1, 2, 3], q, |s| s.hk = Some(2));
    }
    let q = engine_core::QuantType::Q8_0;
    run_q(&format!("q2L {q:?}"), &[1, 2, 3, 4], q, two_layer);
    run_q(&format!("qqsa {q:?}"), &[1, 2, 3], q, |s| s.compress = 4);
}

/// The dimensions of Qwen4-35B-A3B (hidden 2048, hc 4 x low-rank 256, 16
/// heads of 256 with 2 kv heads, DeltaNet 32 V / 16 K heads of state 128,
/// PLE 16 heads of 128) with fewer layers, experts and vocabulary, so that
/// every shape-dependent path of the real file is checked without
/// quantization noise.
fn real_shape(s: &mut Qwen4Shape) {
    s.layers = 4;
    s.interval = 4;
    s.n = 2048;
    s.hc = 4;
    s.hc_lr = 256;
    s.heads = 16;
    s.kv_heads = 2;
    s.dh = 256;
    s.h = 32;
    s.hk = Some(16);
    s.d_state = 128;
    s.d_conv = 4;
    s.experts = 8;
    s.ffn = 512;
    s.shexp = 512;
    s.vocab = 4096;
    s.ple_ngram = 3;
    s.ple_heads_per_ngram = 8;
    s.ple_conv = 4;
    s.ple_dim = 128;
    s.ple_rows = 1024;
    s.compress = 4;
}

#[test]
#[ignore]
fn real_dimensions() {
    run_q(
        "real-dims f32",
        &[1, 2, 3],
        engine_core::QuantType::F32,
        real_shape,
    );
    run_q(
        "real-dims f32 T5",
        &[1, 2, 3, 4, 5],
        engine_core::QuantType::F32,
        real_shape,
    );
    run_q(
        "real-dims q8",
        &[1, 2, 3],
        engine_core::QuantType::Q8_0,
        real_shape,
    );
    run_q(
        "real-dims bf16",
        &[1, 2, 3],
        engine_core::QuantType::Bf16,
        real_shape,
    );
    run_q(
        "real-dims f16",
        &[1, 2, 3],
        engine_core::QuantType::Fp16,
        real_shape,
    );
}
