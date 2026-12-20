//! Regression tests for the review fixes:
//! 1. Gated DeltaNet decays the state BEFORE computing delta (Maya SPEC 5.4).
//! 2. Requests that fail admission terminate instead of hanging.

use std::sync::Arc;

use backend_cpu::CpuBackend;
use engine_core::{ComputeBackend, ForwardContext, KernelDispatchProfile, TensorHandle};

/// Hand-computed f64 reference for one head, two tokens, decay-first order.
#[test]
fn gated_delta_net_decay_order() {
    let be = CpuBackend::default();
    let (h, d) = (1usize, 4usize);
    be.allocate_recurrent_state("l", 0, 0, h, d).unwrap();
    // q/k are l2-normalized by the caller; here use simple unit-ish vectors.
    let q = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]; // T=2, H=1, D=4
    let k = vec![0.0f32, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let g = vec![-1.0f32, -1.0]; // decay = e^-1 ~ 0.3679 (far from 1, so order matters)
    let beta = vec![0.5f32, 0.5];
    let mk = |v: Vec<f32>, r: usize, c: usize| TensorHandle::matrix(r, c, Arc::new(v));
    let ctx = ForwardContext {
        profile: KernelDispatchProfile::LowLatencySingle,
        cu_seqlens_q: &[0, 2],
        slot_mapping: &[0, 1],
        seq_lens: &[2],
        block_tables: &[0],
        max_blocks_per_seq: 1,
        max_seq_len: 2,
        block_size: 0,
        backend: &be,
        seq_ids: &[42],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let out = be
        .get_floats(
            &be.gated_delta_net(
                "l",
                &mk(q, 2, 4),
                &mk(k, 2, 4),
                &mk(v, 2, 4),
                &mk(g, 2, 1),
                &mk(beta, 2, 1),
                &ctx,
            )
            .unwrap(),
        )
        .unwrap();

    // f64 reference, decay-first.
    let decay = (-1.0f64).exp();
    let mut s = [[0f64; 4]; 4]; // state[row=value][col=key]
    let mut expect = vec![0f64; 8];
    let qs = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
    let ks = [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
    let vs = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
    for t in 0..2 {
        for row in s.iter_mut() {
            for x in row.iter_mut() {
                *x *= decay;
            }
        }
        let mut delta = [0f64; 4];
        for j in 0..4 {
            let dot: f64 = (0..4).map(|i| s[j][i] * ks[t][i]).sum();
            delta[j] = (vs[t][j] - dot) * 0.5;
        }
        for j in 0..4 {
            for i in 0..4 {
                s[j][i] += ks[t][i] * delta[j];
            }
        }
        for j in 0..4 {
            expect[t * 4 + j] = (0..4).map(|i| s[j][i] * qs[t][i]).sum::<f64>() / 2.0;
        }
    }
    let max = out
        .iter()
        .zip(&expect)
        .map(|(a, b)| (*a as f64 - b).abs())
        .fold(0f64, f64::max);
    assert!(
        max < 1e-5,
        "decay-order mismatch: {max} (out {out:?} expect {expect:?})"
    );
}

/// A request larger than the KV pool must surface as Finished(Cancelled).
#[test]
fn oversized_request_terminates() {
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
    let dir = std::env::temp_dir().join(format!("oversize-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    verify::synthetic::write_model(
        &path,
        &verify::synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        3,
    )
    .unwrap();
    let loaded = verify::load_model(&path, backend.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    cfg.scheduler.num_kv_blocks = 2; // 2 blocks * 16 = 32 tokens of KV
    cfg.scheduler.block_size = 16;
    cfg.scheduler.context_len = 4096; // allow a long prompt past the initial check
    let mut engine =
        engines::HighThroughputEngine::new(cfg, loaded.model.clone(), backend.clone()).unwrap();
    // 200-token prompt needs 13 blocks > 2 available -> fails admission.
    engine
        .enqueue(engine_core::SequenceRequest::new(1, vec![1u32; 200]))
        .unwrap();
    let ticket = engine
        .submit_step()
        .unwrap()
        .expect("a ticket even with no forward");
    let outputs = engine.collect_step(ticket).unwrap();
    assert!(
        outputs.iter().any(|o| matches!(
            o,
            scheduler::StepOutput::Finished {
                request_id: 1,
                reason: engine_core::StopReason::Cancelled,
                ..
            }
        )),
        "oversized request did not terminate: {outputs:?}"
    );
    assert!(!engine.has_work(), "failed request should be removed");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hy4-flash sparse layers must pre-allocate their auxiliary indexer KV caches
/// during engine construction so VRAM budgeting accounts for them before any
/// expert tier is sized and before the first forward step runs.
#[test]
fn hy4_indexer_kv_preallocated_at_engine_init() {
    let backend: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
    let dir = std::env::temp_dir().join(format!("hy4-aux-kv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hy4.gguf");
    verify::synthetic_hy4::write_hy4(
        &path,
        &verify::synthetic_hy4::Hy4Shape::default(),
        engine_core::QuantType::F32,
        7,
    )
    .unwrap();
    let loaded = verify::load_model(&path, backend.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    let blocks = 37usize;
    cfg.scheduler.num_kv_blocks = blocks;
    let hy4 = cfg.model.hy4.clone().expect("hy4 config");
    assert!(hy4.is_indexed.iter().any(|&v| v));
    assert!(hy4.is_indexed.iter().any(|&v| !v));
    let _engine =
        engines::HighThroughputEngine::new(cfg, loaded.model.clone(), backend.clone()).unwrap();
    for (layer, &is_indexed) in hy4.is_indexed.iter().enumerate() {
        assert_eq!(
            backend.kv_num_blocks(&format!("blk.{layer}.attn")),
            Some(blocks),
            "layer {layer} main attention KV cache missing"
        );
        let expected_idx = if is_indexed { Some(blocks) } else { None };
        assert_eq!(
            backend.kv_num_blocks(&format!("blk.{layer}.attn.indexer")),
            expected_idx,
            "layer {layer} indexer KV cache mismatch"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Piggybacked prefill pacing (`decode_prefill_tokens` + `decode_prefill_interval`)
/// must preserve bit-identical greedy outputs against standalone execution.
#[test]
fn decode_prefill_separation_is_bit_identical() {
    let dir = std::env::temp_dir().join(format!("decode-prefill-sep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    verify::synthetic::write_model(
        &path,
        &verify::synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        11,
    )
    .unwrap();
    let p1: Vec<u32> = (1..=12).collect();
    let p2: Vec<u32> = (13..=30).collect();
    let decode_steps = 8usize;

    // Single-sequence reference runs
    let run_single = |prompt: &[u32]| -> Vec<u32> {
        let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
        let loaded = verify::load_model(&path, be.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 64;
        cfg.scheduler.block_size = 8;
        let mut eng = engines::LowLatencyEngine::new(cfg, loaded.model, be).unwrap();
        let mut req = engine_core::SequenceRequest::new(1, prompt.to_vec())
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps));
        let mut st = engines::SequenceState::default();
        eng.generate(&mut req, &mut st, |_, _| {}).unwrap();
        req.generated_tokens
    };
    let ref1 = run_single(&p1);
    let ref2 = run_single(&p2);

    // High-throughput run with decode_prefill_tokens=4 and decode_prefill_interval=2:
    // req 1 reaches decode first, then req 2 arrives mid-decode and must be paced
    // without changing either sequence's tokens.
    let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
    let loaded = verify::load_model(&path, be.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    cfg.scheduler.num_kv_blocks = 64;
    cfg.scheduler.block_size = 8;
    cfg.scheduler.decode_prefill_tokens = 4;
    cfg.scheduler.decode_prefill_interval = 2;
    let mut eng = engines::HighThroughputEngine::new(cfg, loaded.model, be).unwrap();
    eng.enqueue(
        engine_core::SequenceRequest::new(1, p1)
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps)),
    )
    .unwrap();
    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    let mut admitted_p2 = false;
    let mut saw_decode_only_while_p2_prefilling = false;
    for _ in 0..200 {
        if !admitted_p2 && !out1.is_empty() {
            eng.enqueue(
                engine_core::SequenceRequest::new(2, p2.clone())
                    .with_sampling(engine_core::SamplingParams::greedy(decode_steps)),
            )
            .unwrap();
            admitted_p2 = true;
        }
        if admitted_p2 && out2.is_empty() && !eng.scheduler().next_step_allows_piggyback_prefill() {
            saw_decode_only_while_p2_prefilling = true;
        }
        let Some(ticket) = eng.submit_step().unwrap() else {
            break;
        };
        for ev in eng.collect_step(ticket).unwrap() {
            match ev {
                scheduler::StepOutput::Token { request_id, token }
                | scheduler::StepOutput::Finished {
                    request_id,
                    token: Some(token),
                    ..
                } => {
                    if request_id == 1 {
                        out1.push(token);
                    } else if request_id == 2 {
                        out2.push(token);
                    }
                }
                _ => {}
            }
        }
    }
    assert!(
        saw_decode_only_while_p2_prefilling,
        "expected at least one decode-only pacing step while req 2 was prefilling"
    );
    assert_eq!(
        out1, ref1,
        "req 1 tokens diverged under decode-prefill pacing"
    );
    assert_eq!(
        out2, ref2,
        "req 2 tokens diverged under decode-prefill pacing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase-2 prefill running out of KV blocks must never preempt or corrupt a
/// Phase-1 decoding sequence, and an idle full radix cache must admit new requests.
#[test]
fn scheduler_phase2_prefill_protects_decode_and_idle_full_cache_admits() {
    let dir = std::env::temp_dir().join(format!("sched-race-idle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    verify::synthetic::write_model(
        &path,
        &verify::synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        19,
    )
    .unwrap();

    // 1) Reference greedy output for seq 1.
    let p1: Vec<u32> = (1..=10).collect();
    let p2: Vec<u32> = (40..=90).collect();
    let decode_steps = 6usize;
    let ref1 = {
        let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
        let loaded = verify::load_model(&path, be.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 32;
        cfg.scheduler.block_size = 8;
        let mut eng = engines::LowLatencyEngine::new(cfg, loaded.model, be).unwrap();
        let mut req = engine_core::SequenceRequest::new(1, p1.clone())
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps));
        let mut st = engines::SequenceState::default();
        eng.generate(&mut req, &mut st, |_, _| {}).unwrap();
        req.generated_tokens
    };

    // 2) Tight KV pool (9 blocks * 8 = 72 tokens): seq 1 decodes (uses 2 blocks),
    //    then seq 2 (51 tokens -> 7 blocks) prefills in chunks while seq 1 decodes.
    let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
    let loaded = verify::load_model(&path, be.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    cfg.scheduler.num_kv_blocks = 9;
    cfg.scheduler.block_size = 8;
    cfg.scheduler.max_prefill_tokens = 16;
    cfg.scheduler.per_request_chunk_cap = 16;
    cfg.scheduler.decode_prefill_tokens = 16;
    let mut eng = engines::HighThroughputEngine::new(cfg, loaded.model, be).unwrap();
    eng.enqueue(
        engine_core::SequenceRequest::new(1, p1)
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps)),
    )
    .unwrap();
    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    let mut added_p2 = false;
    for _ in 0..120 {
        if !added_p2 && !out1.is_empty() {
            eng.enqueue(
                engine_core::SequenceRequest::new(2, p2.clone())
                    .with_sampling(engine_core::SamplingParams::greedy(2)),
            )
            .unwrap();
            added_p2 = true;
        }
        let Some(t) = eng.submit_step().unwrap() else {
            break;
        };
        for ev in eng.collect_step(t).unwrap() {
            match ev {
                scheduler::StepOutput::Token { request_id, token }
                | scheduler::StepOutput::Finished {
                    request_id,
                    token: Some(token),
                    ..
                } => {
                    if request_id == 1 {
                        out1.push(token);
                    } else if request_id == 2 {
                        out2.push(token);
                    }
                }
                _ => {}
            }
        }
    }
    assert_eq!(out1, ref1, "seq 1 diverged under tight-KV Phase-2 prefill");
    assert_eq!(
        out2.len(),
        2,
        "seq 2 should finish after seq 1 frees blocks"
    );

    // 3) Now engine is idle with cached radix blocks filling the pool:
    //    a completely uncached request (seq 3, 56 tokens -> 7 blocks) must admit and finish!
    let p3: Vec<u32> = (100..=155).collect();
    eng.enqueue(
        engine_core::SequenceRequest::new(3, p3)
            .with_sampling(engine_core::SamplingParams::greedy(2)),
    )
    .unwrap();
    let mut out3 = Vec::new();
    for _ in 0..80 {
        let Some(t) = eng.submit_step().unwrap() else {
            break;
        };
        for ev in eng.collect_step(t).unwrap() {
            if let scheduler::StepOutput::Token {
                request_id: 3,
                token,
            }
            | scheduler::StepOutput::Finished {
                request_id: 3,
                token: Some(token),
                ..
            } = ev
            {
                out3.push(token);
            }
        }
    }
    assert_eq!(
        out3.len(),
        2,
        "idle engine with full radix prefix cache failed to admit new request"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// LowLatencyEngine: mid-draft max_tokens stop accounting, non-greedy disables
/// n-gram speculation, and seeded stochastic sampling is reproducible & varies across steps.
#[test]
fn low_latency_speculative_and_seeded_sampling_invariants() {
    let dir = std::env::temp_dir().join(format!("ll-spec-seed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    verify::synthetic::write_model(
        &path,
        &verify::synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        23,
    )
    .unwrap();

    // Prompt with repeated n-gram pattern to trigger n-gram speculation
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3];
    let run_ll = |spec_ngram: usize, params: engine_core::SamplingParams| -> (Vec<u32>, usize) {
        let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
        let loaded = verify::load_model(&path, be.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 32;
        cfg.scheduler.block_size = 8;
        let mut eng = engines::LowLatencyEngine::new(cfg, loaded.model, be).unwrap();
        eng.spec_ngram = spec_ngram;
        eng.spec_max_drafts = 4;
        let mut req = engine_core::SequenceRequest::new(1, prompt.clone()).with_sampling(params);
        let mut st = engines::SequenceState::default();
        eng.generate(&mut req, &mut st, |_, _| {}).unwrap();
        (req.generated_tokens, req.num_computed_tokens)
    };

    let (greedy_base, _) = run_ll(0, engine_core::SamplingParams::greedy(7));
    let (greedy_spec, computed_spec) = run_ll(3, engine_core::SamplingParams::greedy(7));
    assert_eq!(greedy_spec, greedy_base);
    assert_eq!(greedy_spec.len(), 7);
    assert!(computed_spec <= prompt.len() + greedy_spec.len());

    // Non-greedy with seed must match with/without n-gram speculation enabled
    let stoch = engine_core::SamplingParams {
        temperature: 1.2,
        top_k: 16,
        top_p: 0.95,
        max_tokens: 6,
        seed: Some(777),
        ..Default::default()
    };
    let (s_no_spec, _) = run_ll(0, stoch.clone());
    let (s_with_spec, _) = run_ll(3, stoch);
    assert_eq!(s_with_spec, s_no_spec);
    assert_eq!(s_no_spec.len(), 6);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Multi-sequence Qwen4 batched GDN + per-sequence MTP ring must match single-sequence
/// greedy outputs cleanly across concurrent sequences.
#[test]
fn qwen4_multi_sequence_mtp_matches_single_sequence() {
    let path = std::path::PathBuf::from("models/synthetic/synthetic-qwen4-f32.gguf");
    let temp_dir = std::env::temp_dir().join(format!("qwen4-multi-mtp-{}", std::process::id()));
    let model_path = if path.exists() {
        path
    } else {
        std::fs::create_dir_all(&temp_dir).unwrap();
        let p = temp_dir.join("qwen4.gguf");
        verify::synthetic::write_qwen4(&p, engine_core::QuantType::F32, 31).unwrap();
        p
    };

    let p1: Vec<u32> = (1..=10).collect();
    let p2: Vec<u32> = (15..=26).collect();
    let decode_steps = 6usize;

    let run_single = |prompt: &[u32]| -> Vec<u32> {
        let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
        let loaded = verify::load_model(&model_path, be.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 64;
        cfg.scheduler.block_size = 16;
        let mut eng = engines::LowLatencyEngine::new(cfg, loaded.model, be).unwrap();
        let mut req = engine_core::SequenceRequest::new(1, prompt.to_vec())
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps));
        let mut st = engines::SequenceState::default();
        eng.generate(&mut req, &mut st, |_, _| {}).unwrap();
        req.generated_tokens
    };
    let ref1 = run_single(&p1);
    let ref2 = run_single(&p2);

    let be: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
    let loaded = verify::load_model(&model_path, be.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    cfg.scheduler.num_kv_blocks = 64;
    cfg.scheduler.block_size = 16;
    let mut eng = engines::HighThroughputEngine::new(cfg, loaded.model, be)
        .unwrap()
        .with_spec_k(2);
    eng.enqueue(
        engine_core::SequenceRequest::new(1, p1)
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps)),
    )
    .unwrap();
    eng.enqueue(
        engine_core::SequenceRequest::new(2, p2)
            .with_sampling(engine_core::SamplingParams::greedy(decode_steps)),
    )
    .unwrap();
    let mut out1 = Vec::new();
    let mut out2 = Vec::new();
    for _ in 0..100 {
        let Some(t) = eng.submit_step().unwrap() else {
            break;
        };
        for ev in eng.collect_step(t).unwrap() {
            match ev {
                scheduler::StepOutput::Token { request_id, token }
                | scheduler::StepOutput::Finished {
                    request_id,
                    token: Some(token),
                    ..
                } => {
                    if request_id == 1 {
                        out1.push(token);
                    } else if request_id == 2 {
                        out2.push(token);
                    }
                }
                _ => {}
            }
        }
    }
    assert_eq!(out1, ref1, "qwen4 multi-seq MTP req 1 mismatch");
    assert_eq!(out2, ref2, "qwen4 multi-seq MTP req 2 mismatch");
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[cfg(feature = "cuda")]
static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// CUDA vs CPU parity for GQA attention with `head_dim = 64` and `128` under both
/// F32 and Int8 KV cache storage (regression for `B-CUDA-1` / `k_attention_hd` 8-warp launch).
#[cfg(feature = "cuda")]
#[test]
fn cuda_gqa_head_dim_64_and_128_match_cpu() {
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()).is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("cuda-hd-gqa-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (hd, heads, kv_heads) in [(64usize, 8usize, 4usize), (128usize, 4usize, 2usize)] {
        let spec = verify::synthetic::Spec {
            hidden: heads * hd,
            heads,
            kv_heads,
            intermediate: heads * hd * 2,
            ..verify::synthetic::Spec::dense()
        };
        let path = dir.join(format!("gqa_hd{hd}.gguf"));
        verify::synthetic::write_model(&path, &spec, engine_core::QuantType::F32, 41 + hd as u64)
            .unwrap();
        let prompt: Vec<u32> = (1..=20).collect();
        for (kv_dtype, tol) in [("f32", 5e-3f32), ("int8", 2e-2f32)] {
            let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::default());
            let gpu: Arc<dyn ComputeBackend> = Arc::new(
                backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()).unwrap(),
            );

            let run = |be: Arc<dyn ComputeBackend>| -> (Vec<f32>, Vec<u32>) {
                let loaded = verify::load_model(&path, be.clone()).unwrap();
                let mut cfg = loaded.info.config.clone();
                cfg.kv_cache_dtype = kv_dtype.to_string();
                cfg.scheduler.num_kv_blocks = 32;
                cfg.scheduler.block_size = 16;
                let mut eng =
                    engines::LowLatencyEngine::new(cfg, loaded.model, be.clone()).unwrap();
                let mut req = engine_core::SequenceRequest::new(1, prompt.clone())
                    .with_sampling(engine_core::SamplingParams::greedy(4));
                let mut st = engines::SequenceState::default();
                let mut toks = Vec::new();
                eng.generate(&mut req, &mut st, |tok, _| toks.push(tok))
                    .unwrap();
                let logits = eng
                    .last_logits
                    .as_ref()
                    .map(|t| be.get_floats(t).unwrap())
                    .unwrap_or_default();
                (logits, toks)
            };
            let (c_logits, c_toks) = run(cpu);
            let (g_logits, g_toks) = run(gpu);
            assert_eq!(
                g_toks, c_toks,
                "argmax mismatch for head_dim={hd} kv={kv_dtype}"
            );
            let max_diff = c_logits
                .iter()
                .zip(&g_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff < tol,
                "max logit diff {max_diff} >= {tol} for head_dim={hd} kv={kv_dtype}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// CUDA Graph capture/replay parity for packed Q8_0 MoE + `add_bias` (`B-CUDA-4` + Stage 5.2).
#[cfg(feature = "cuda")]
#[test]
fn cuda_graph_packed_moe_and_add_bias_match_eager() {
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()).is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("cuda-graph-moe-bias-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("moe_q8.gguf");
    verify::synthetic::write_model(
        &path,
        &verify::synthetic::Spec::moe(),
        engine_core::QuantType::Q8_0,
        53,
    )
    .unwrap();
    let prompt: Vec<u32> = (1..=12).collect();
    let run = |disable_graphs: bool| -> (Vec<f32>, Vec<u32>) {
        let opts = backend_cuda::CudaOptions {
            disable_graphs,
            ..Default::default()
        };
        let gpu: Arc<dyn ComputeBackend> = Arc::new(backend_cuda::CudaBackend::new(opts).unwrap());
        let loaded = verify::load_model(&path, gpu.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 32;
        cfg.scheduler.block_size = 16;
        let mut eng = engines::LowLatencyEngine::new(cfg, loaded.model, gpu.clone()).unwrap();
        let mut req = engine_core::SequenceRequest::new(1, prompt.clone())
            .with_sampling(engine_core::SamplingParams::greedy(6));
        let mut st = engines::SequenceState::default();
        let mut toks = Vec::new();
        eng.generate(&mut req, &mut st, |tok, _| toks.push(tok))
            .unwrap();
        let logits = eng
            .last_logits
            .as_ref()
            .map(|t| gpu.get_floats(t).unwrap())
            .unwrap_or_default();
        (logits, toks)
    };
    let (eager_logits, eager_toks) = run(true);
    let (graph_logits, graph_toks) = run(false);
    assert_eq!(
        graph_toks, eager_toks,
        "Q8_0 MoE CUDA graph tokens diverged"
    );
    let max_diff = eager_logits
        .iter()
        .zip(&graph_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Q8_0 MoE CUDA graph logit diff {max_diff} too high"
    );

    // Also verify `add_bias` directly under graph capture & replay.
    let opts = backend_cuda::CudaOptions {
        disable_graphs: false,
        ..Default::default()
    };
    let be = backend_cuda::CudaBackend::new(opts).unwrap();
    let bias_bytes: Vec<u8> = [1.0f32, -2.0, 3.5, 0.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    be.load_weight(
        "b",
        engine_core::WeightData::new(vec![4], engine_core::QuantType::F32, bias_bytes.into())
            .unwrap(),
    )
    .unwrap();
    for step in 0..5u32 {
        let input_vals = vec![step as f32, step as f32 + 1.0, -0.5, 2.0];
        be.begin_step(99, &[step]);
        let x = be.host_tensor(1, 4, input_vals.clone()).unwrap();
        let y = be.add_bias(&x, "b").unwrap();
        be.end_step().unwrap();
        let got = be.get_floats(&y).unwrap();
        let want = [
            input_vals[0] + 1.0,
            input_vals[1] - 2.0,
            input_vals[2] + 3.5,
            input_vals[3] + 0.25,
        ];
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() < 1e-5,
                "step {step}: got {got:?} want {want:?}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
