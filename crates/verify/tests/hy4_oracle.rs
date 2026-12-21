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
    let oracle = verify::Oracle::new(oracle_dir());
    if !oracle.available() && !oracle.llama_cpp.join("build/src/libllama.a").exists() {
        eprintln!("skipping {name}: llama.cpp oracle not built");
        return;
    }
    let dir = std::env::temp_dir().join(format!("hy4o-{}-{}", std::process::id(), name));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    write_hy4(&p, sh, quant, 7).unwrap_or_else(|e| panic!("{name}: writer: {e}"));
    // both engines decode greedily from the same prompt; the logits of step
    // k agree only while both picked the same tokens before it
    let theirs = oracle
        .run(&p, tokens, steps)
        .unwrap_or_else(|e| panic!("{name}: oracle failed: {e}"));
    let loaded = verify::load_model(&p, verify::cpu_backend())
        .unwrap_or_else(|e| panic!("{name}: load failed: {e}"));
    let ours = verify::low_latency_logits(&loaded, tokens, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.context_len = 256 * c.scheduler.block_size;
    })
    .unwrap_or_else(|e| panic!("{name}: forward failed: {e}"));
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

#[test]
fn hy4_vision_and_mrope_cpu_and_cuda_parity() {
    use engine_core::{ImageEmbeddingSpan, SequenceRequest};
    use engines::HighThroughputEngine;
    use std::sync::Arc;

    // Synthetic Hy4 matching real rope_dim=64 + mrope_sections=[12, 10, 10],
    // crossing kpool=4 and top_k=8 sparse indexer boundaries during prefill + decode.
    let sh = Hy4Shape {
        layers: 2,
        n: 64,
        hc: 2,
        heads_sparse: 2,
        heads_swa: 2,
        q_lora: 32,
        kv_lora: 64,
        rope: 64,
        key_mla: 128,
        value_mla: 64,
        window: 12,
        idx_heads: 2,
        idx_dim: 128,
        kpool: 4,
        top_k: 8,
        ffn: 64,
        experts: 4,
        used: 2,
        expert_ffn: 32,
        latent: 32,
        vocab: 256,
        engram_layers: vec![1],
        ..Hy4Shape::default()
    };
    let dir = std::env::temp_dir().join(format!("hy4-mrope-vis-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    write_hy4(&p, &sh, QuantType::F32, 13).unwrap();

    // Prompt: 4 text + 8 vision (2 rows x 4 cols synthetic IDs) + 4 text = 16 tokens.
    let mut prompt = vec![5u32, 9, 14, 21];
    let mut mrope: Vec<[u32; 3]> = (0..4u32).map(|c| [c, c, c]).collect();
    let s = 4u32;
    let ny = 2u32;
    let nx = 4u32;
    for j in 0..(ny * nx) {
        prompt.push(0x8000_0000u32 | (0x100 + j));
        mrope.push([s, s + j / nx, s + j % nx]);
    }
    let mut cur = s + ny.max(nx); // 8
    for tok in [31u32, 42, 55, 67] {
        prompt.push(tok);
        mrope.push([cur, cur, cur]);
        cur += 1;
    }
    let rope_delta = cur as i32 - prompt.len() as i32; // 12 - 16 = -4
    assert_eq!(rope_delta, -4);

    let vis_data: Vec<f32> = (0..(8 * sh.n))
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let span = ImageEmbeddingSpan {
        start_token_idx: 4,
        num_rows: 8,
        hidden_size: sh.n,
        data: Arc::new(vis_data),
    };

    let run_backend = |backend: Arc<dyn engine_core::ComputeBackend>| -> Vec<Vec<f32>> {
        models::install_global();
        let loader = gguf::GgufLoader::new(&p);
        let mut info = loader.inspect().unwrap();
        info.config.model.hy4.as_mut().unwrap().mrope_sections = [12, 10, 10];
        info.config.kv_cache_dtype = "f32".into();
        info.config.scheduler.num_kv_blocks = 32;
        info.config.scheduler.context_len = 256;
        let model = engine_core::registry::build_global(&info.config, "").unwrap();
        loader.load(&info, backend.as_ref()).unwrap();

        let mut engine =
            HighThroughputEngine::new(info.config.clone(), model, Arc::clone(&backend)).unwrap();
        let mut params = engine_core::SamplingParams::default();
        params.max_tokens = 4;
        let req = SequenceRequest::new(1, prompt.clone())
            .with_sampling(params)
            .with_vision(
                vec![span.clone()],
                Some(Arc::new(mrope.clone())),
                rope_delta,
            );
        engine.enqueue(req).unwrap();

        let mut all_logits = Vec::new();
        for _ in 0..4 {
            let ticket = engine.submit_step().unwrap().expect("scheduled step");
            let outs = engine.collect_step(ticket).unwrap();
            assert!(!outs.is_empty());
            let row = verify::logits_row(&backend, engine.last_logits.as_ref().expect("logits"), 0)
                .unwrap();
            assert!(row.iter().all(|v| v.is_finite()), "non-finite logit");
            all_logits.push(row);
        }
        all_logits
    };

    let cpu_logits = run_backend(verify::cpu_backend());
    assert_eq!(cpu_logits.len(), 4);

    // Fail-closed test: synthetic out-of-vocab token WITHOUT covering vision slice must return Err.
    {
        models::install_global();
        let backend = verify::cpu_backend();
        let loader = gguf::GgufLoader::new(&p);
        let mut info = loader.inspect().unwrap();
        info.config.model.hy4.as_mut().unwrap().mrope_sections = [12, 10, 10];
        info.config.kv_cache_dtype = "f32".into();
        info.config.scheduler.num_kv_blocks = 32;
        info.config.scheduler.context_len = 256;
        let model = engine_core::registry::build_global(&info.config, "").unwrap();
        loader.load(&info, backend.as_ref()).unwrap();
        let mut engine = HighThroughputEngine::new(info.config.clone(), model, backend).unwrap();
        engine
            .enqueue(SequenceRequest::new(2, vec![5, 0x8000_0001, 9]))
            .unwrap();
        let res = engine
            .submit_step()
            .and_then(|t| engine.collect_step(t.expect("step")));
        assert!(res.is_err(), "uncovered synthetic token must fail closed");
    }

    #[cfg(feature = "cuda")]
    {
        if let Ok(cuda) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()) {
            let cuda_logits = run_backend(Arc::new(cuda));
            let diff = verify::compare_logits(&cpu_logits, &cuda_logits);
            assert!(
                diff.max_abs < 1e-4 && diff.argmax_mismatches == 0,
                "Hy4 vision+M-RoPE CPU vs CUDA mismatch: max_abs={:.3e}, argmax_mismatches={}",
                diff.max_abs,
                diff.argmax_mismatches
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hy4_fp8_kv_cpu_matches_cuda() {
    use engine_core::{KvDtype, QuantType};
    use std::sync::Arc;
    use verify::synthetic_hy4::{write_hy4, Hy4Shape};

    let dir = std::env::temp_dir().join(format!("hy4-fp8-kv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut sh_mla = Hy4Shape::default();
    sh_mla.kv_lora = 512;
    sh_mla.rope = 64;
    sh_mla.key_mla = 192;
    sh_mla.value_mla = 128;
    sh_mla.idx_dim = 128;

    let cases = [
        (
            "f16_fallback_default",
            Hy4Shape::default(),
            "m_default.gguf",
        ),
        ("mla_fp8_656b", sh_mla, "m_mla_fp8.gguf"),
    ];

    let prompt: Vec<u32> = (3..27).collect();
    let steps = 4usize;

    for (label, sh, fname) in cases {
        let p = dir.join(fname);
        write_hy4(&p, &sh, QuantType::F32, 23).unwrap();

        let run = |backend: Arc<dyn engine_core::ComputeBackend>| -> Vec<Vec<f32>> {
            backend.set_kv_cache_dtype(KvDtype::Fp8).unwrap();
            let loaded = verify::load_model(&p, backend).unwrap();
            verify::low_latency_logits(&loaded, &prompt, steps, |c| {
                c.kv_cache_dtype = "fp8".into();
                c.scheduler.num_kv_blocks = 64;
                c.scheduler.context_len = 64 * c.scheduler.block_size;
            })
            .unwrap()
        };

        let cpu_logits = run(verify::cpu_backend());
        #[cfg(feature = "cuda")]
        {
            if let Ok(cuda) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()) {
                let cuda_logits = run(Arc::new(cuda));
                let diff = verify::compare_logits(&cpu_logits, &cuda_logits);
                eprintln!(
                    "hy4_fp8_kv_cpu_matches_cuda[{label}]: max |dlogit|={:.3e}, argmax mismatches={}",
                    diff.max_abs, diff.argmax_mismatches
                );
                assert!(
                    diff.max_abs < 5e-3 && diff.argmax_mismatches == 0,
                    "Hy4 FP8 KV ({label}) CPU vs CUDA mismatch: max_abs={:.3e}, argmax_mismatches={}",
                    diff.max_abs,
                    diff.argmax_mismatches
                );
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = label;
            assert_eq!(cpu_logits.len(), steps);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
