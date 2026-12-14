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
