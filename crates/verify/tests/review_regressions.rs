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
