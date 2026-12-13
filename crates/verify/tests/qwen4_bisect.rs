//! Feature bisect for the Qwen4 implementation against the llama.cpp oracle:
//! each variant toggles one component (or sequence length) and reports the
//! max logit deviation. Run with `cargo test -p verify --test qwen4_bisect
//! -- --ignored --nocapture`.

use verify::synthetic::{write_qwen4_with, Qwen4Shape};

fn run(name: &str, tokens: &[u32], tweak: impl Fn(&mut Qwen4Shape)) {
    let dir = std::env::temp_dir().join(format!(
        "q4b-{}-{}",
        std::process::id(),
        name.replace(' ', "_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut sh = Qwen4Shape::default();
    tweak(&mut sh);
    let p = dir.join("m.gguf");
    write_qwen4_with(&p, &sh, engine_core::QuantType::F32, 42).unwrap();
    let oracle = match verify::Oracle::new(format!(
        "{}/../../refs/llama.cpp",
        env!("CARGO_MANIFEST_DIR")
    ))
    .run(&p, tokens, 1)
    {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{name:22}: oracle failed: {e}");
            return;
        }
    };
    let loaded = verify::load_model(&p, verify::cpu_backend()).unwrap();
    let ours = verify::low_latency_logits(&loaded, tokens, 1, |_| {}).unwrap();
    let d = verify::compare_logits(&oracle[..1], &ours[..1]);
    eprintln!(
        "{name:22}: tokens {} max {:.3e} argmax mismatches {}",
        tokens.len(),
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
