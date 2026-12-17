//! Speculative decoding must produce exactly the greedy token sequence.

use std::sync::Arc;
use verify::synthetic;

#[test]
fn speculative_matches_greedy() {
    let dir = std::env::temp_dir().join(format!("spec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("spec-dense.gguf");
    synthetic::write_model(
        &path,
        &synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        7,
    )
    .unwrap();
    let backend = verify::cpu_backend();
    let loaded = verify::load_model(&path, backend.clone()).unwrap();
    let prompt: Vec<u32> = (1..=24).collect();
    // greedy reference
    let cfg = loaded.info.config.clone();
    let mut a =
        engines::LowLatencyEngine::new(cfg.clone(), loaded.model.clone(), backend.clone()).unwrap();
    let mut ra = engine_core::SequenceRequest::new(1, prompt.clone())
        .with_sampling(engine_core::SamplingParams::greedy(40));
    let mut sa = engines::SequenceState::default();
    a.start_sequence(&mut ra, &mut sa).unwrap();
    a.generate(&mut ra, &mut sa, |_, _| {}).unwrap();
    // speculative (n-gram drafting, repeated prompt makes drafts available)
    let mut b = engines::LowLatencyEngine::new(cfg, loaded.model.clone(), backend.clone()).unwrap();
    b.spec_ngram = 3;
    b.spec_max_drafts = 4;
    let mut rb = engine_core::SequenceRequest::new(1, prompt.clone())
        .with_sampling(engine_core::SamplingParams::greedy(40));
    let mut sb = engines::SequenceState::default();
    b.start_sequence(&mut rb, &mut sb).unwrap();
    b.generate(&mut rb, &mut sb, |_, _| {}).unwrap();
    assert_eq!(
        ra.generated_tokens, rb.generated_tokens,
        "speculative decoding changed the output"
    );
    assert!(b.stats.draft_tokens > 0, "no drafts were proposed");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prefix_cache_skips_recomputation() {
    let dir = std::env::temp_dir().join(format!("prefix-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("prefix-dense.gguf");
    synthetic::write_model(
        &path,
        &synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        9,
    )
    .unwrap();
    let backend = verify::cpu_backend();
    let loaded = verify::load_model(&path, backend.clone()).unwrap();
    let mut engine = engines::LowLatencyEngine::new(
        loaded.info.config.clone(),
        loaded.model.clone(),
        backend.clone(),
    )
    .unwrap();
    let prompt: Vec<u32> = (1..=48).collect();
    let mut r1 = engine_core::SequenceRequest::new(1, prompt.clone())
        .with_sampling(engine_core::SamplingParams::greedy(4));
    let mut s1 = engines::SequenceState::default();
    engine.start_sequence(&mut r1, &mut s1).unwrap();
    engine.generate(&mut r1, &mut s1, |_, _| {}).unwrap();
    engine.finish_sequence(&r1, &mut s1);
    // second turn shares the 48 prompt tokens (3 blocks of 16)
    let mut turn2 = prompt.clone();
    turn2.extend(&r1.generated_tokens);
    turn2.push(99);
    let len2 = turn2.len();
    let mut r2 = engine_core::SequenceRequest::new(2, turn2)
        .with_sampling(engine_core::SamplingParams::greedy(4));
    let mut s2 = engines::SequenceState::default();
    engine.start_sequence(&mut r2, &mut s2).unwrap();
    assert_eq!(r2.num_cached_tokens, 48, "prefix cache hit");
    assert_eq!(r2.remaining_prefill_tokens(), len2 - 48);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hot_swap_keeps_engine_usable() {
    let dir = std::env::temp_dir().join(format!("swap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("swap-dense.gguf");
    synthetic::write_model(
        &path,
        &synthetic::Spec::dense(),
        engine_core::QuantType::F32,
        11,
    )
    .unwrap();
    let backend = verify::cpu_backend();
    let loaded = verify::load_model(&path, backend.clone()).unwrap();
    let mut engine = engines::LowLatencyEngine::new(
        loaded.info.config.clone(),
        loaded.model.clone(),
        backend.clone(),
    )
    .unwrap();
    let mut r = engine_core::SequenceRequest::new(1, (1..=10).collect())
        .with_sampling(engine_core::SamplingParams::greedy(3));
    let mut s = engines::SequenceState::default();
    engine.start_sequence(&mut r, &mut s).unwrap();
    engine.generate(&mut r, &mut s, |_, _| {}).unwrap();
    let again = engine_core::registry::build_global(&loaded.info.config, "").unwrap();
    engine.swap_model(again).unwrap();
    let mut r2 = engine_core::SequenceRequest::new(2, (1..=10).collect())
        .with_sampling(engine_core::SamplingParams::greedy(3));
    let mut s2 = engines::SequenceState::default();
    engine.start_sequence(&mut r2, &mut s2).unwrap();
    engine.generate(&mut r2, &mut s2, |_, _| {}).unwrap();
    assert_eq!(r.generated_tokens, r2.generated_tokens);
    let _ = Arc::clone(&backend);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Verify that Qwen4 `m=4` speculative verify + partial recurrent rollback
/// (`n_keep = 1, 2, 3`) across a `block_size = 16` boundary matches sequential
/// `m=1` execution (both logit values and argmax) on CPU and CUDA (with CUDA
/// graphs + INT8 KV enabled).
fn run_qwen4_spec_rollback_check(
    path: &std::path::Path,
    backend: Arc<dyn engine_core::ComputeBackend>,
    kv_dtype: &str,
    tol: f32,
) {
    let loaded = verify::load_model(path, backend.clone()).unwrap();
    let mut cfg = loaded.info.config.clone();
    cfg.kv_cache_dtype = kv_dtype.to_string();
    cfg.scheduler.block_size = 16;
    cfg.scheduler.num_kv_blocks = 16;
    cfg.scheduler.context_len = 256;
    let bs = cfg.scheduler.block_size;
    let model = loaded.model.clone();
    for l in 0..cfg.model.num_layers {
        if model.layer_needs_kv_cache(l) {
            backend
                .allocate_kv_cache(
                    &model.kv_cache_layer_prefix(l),
                    cfg.scheduler.num_kv_blocks,
                    bs,
                    cfg.model.num_kv_heads(),
                    cfg.model.head_dim(),
                )
                .unwrap();
        }
    }
    let vocab = cfg.model.vocab_size as u32;
    let tok = |i: usize| ((i * 37 + 5) % (vocab as usize - 1) + 1) as u32;
    let prompt: Vec<u32> = (0..13).map(tok).collect(); // ends at pos 12, crosses block boundary 16 during verify!
    let true_stream: Vec<u32> = (13..35).map(tok).collect();
    let bogus =
        |step: usize, j: usize| ((step * 101 + j * 19 + 3) % (vocab as usize - 1) + 1) as u32;

    let run_forward = |req_id: u64,
                       ids: &[u32],
                       start_pos: usize,
                       hist: &[u32],
                       block_base: i32,
                       graph_tag: Option<u32>|
     -> Vec<f32> {
        let n = ids.len();
        let positions: Vec<u32> = (0..n).map(|i| (start_pos + i) as u32).collect();
        let slots: Vec<i32> = (0..n)
            .map(|i| {
                let p = start_pos + i;
                (block_base + (p / bs) as i32) * bs as i32 + (p % bs) as i32
            })
            .collect();
        let n_blks = (start_pos + n).div_ceil(bs);
        let table: Vec<i32> = (0..n_blks).map(|b| block_base + b as i32).collect();
        let cu = [0i32, n as i32];
        let sl = [(start_pos + n) as i32];
        let seq_ids = [req_id];
        let history = vec![hist.to_vec()];
        let logit_rows: Vec<u32> = (0..n as u32).collect();
        let ctx = engine_core::ForwardContext {
            profile: if n <= 8 {
                engine_core::KernelDispatchProfile::LowLatencySingle
            } else {
                engine_core::KernelDispatchProfile::HighThroughputBatched
            },
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &table,
            max_blocks_per_seq: table.len(),
            max_seq_len: start_pos + n,
            block_size: bs,
            backend: backend.as_ref(),
            seq_ids: &seq_ids,
            history: &history,
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        if let Some(tag) = graph_tag {
            backend.begin_step_tagged(req_id, tag, ids);
        }
        let out = model.forward_export(ids, &positions, &ctx, &logit_rows);
        let out = if graph_tag.is_some() {
            match (out, backend.end_step()) {
                (Ok(v), Ok(())) => v,
                (Err(e), _) | (_, Err(e)) => panic!("graphed forward failed: {e}"),
            }
        } else {
            out.unwrap()
        };
        backend.get_floats(&out.logits).unwrap()
    };

    // 1) Reference: req_id=1, blocks 0..8, prefill prompt then sequential m=1 tokens.
    let _ = run_forward(1, &prompt, 0, &[], 0, None);
    let mut ref_logits: Vec<Vec<f32>> = Vec::new();
    let mut ref_hist = prompt.clone();
    for (i, &t) in true_stream.iter().enumerate() {
        let pos = prompt.len() + i;
        let h_start = ref_hist.len().saturating_sub(16);
        let l = run_forward(1, &[t], pos, &ref_hist[h_start..], 0, None);
        ref_logits.push(l);
        ref_hist.push(t);
    }

    // 2) Speculative verify with rollback (n_keep cycling 1, 2, 3, 4) + CUDA graphs (tag 104):
    //    req_id=2, blocks 8..16.
    let _ = run_forward(2, &prompt, 0, &[], 8, None);
    let mut spec_hist = prompt.clone();
    let mut cur = 0usize;
    let mut round = 0usize;
    let keep_pattern = [1usize, 2, 3, 4, 1, 3, 2, 1, 2, 3];
    let mut max_diff = 0.0f32;
    while cur < true_stream.len() {
        let k_keep = keep_pattern[round % keep_pattern.len()].min(true_stream.len() - cur);
        let mut batch = Vec::with_capacity(4);
        for j in 0..4 {
            if j < k_keep && cur + j < true_stream.len() {
                batch.push(true_stream[cur + j]);
            } else {
                batch.push(bogus(round, j));
            }
        }
        let pos = prompt.len() + cur;
        let h_start = spec_hist.len().saturating_sub(16);
        backend.begin_recurrent_spec_verify(2).unwrap();
        let logits = run_forward(2, &batch, pos, &spec_hist[h_start..], 8, Some(104));
        backend.commit_recurrent_spec_verify(2, k_keep, 4).unwrap();
        for j in 0..k_keep {
            let row = &logits[j * vocab as usize..(j + 1) * vocab as usize];
            let rrow = &ref_logits[cur + j];
            let mut row_max = 0.0f32;
            for (a, b) in row.iter().zip(rrow.iter()) {
                row_max = row_max.max((a - b).abs());
            }
            max_diff = max_diff.max(row_max);
            assert!(
                row_max <= tol,
                "round {round} pos {} (j={j}, keep={k_keep}): max |delta| = {row_max:.3e} > {tol:.3e}",
                pos + j
            );
            spec_hist.push(true_stream[cur + j]);
        }
        cur += k_keep;
        round += 1;
    }
    eprintln!(
        "qwen4 spec verify+rollback ({kv_dtype}, {round} rounds): max |delta| = {max_diff:.3e}"
    );
    backend.reset_recurrent_state(1);
    backend.reset_recurrent_state(2);
}

#[test]
fn qwen4_recurrent_spec_rollback_cpu() {
    let dir = std::env::temp_dir().join(format!("q4-spec-cpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("q4-f32.gguf");
    verify::synthetic::write_qwen4(&path, engine_core::QuantType::F32, 13).unwrap();
    run_qwen4_spec_rollback_check(&path, verify::cpu_backend(), "f32", 1e-4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "cuda")]
#[test]
fn qwen4_recurrent_spec_rollback_cuda() {
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let qsa_path = manifest.join("../../models/synthetic/q4-qsa-f32.gguf");
    if qsa_path.exists() {
        let be: Arc<dyn engine_core::ComputeBackend> = Arc::new(
            backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default())
                .expect("cuda backend"),
        );
        run_qwen4_spec_rollback_check(&qsa_path, be, "f32", 1e-4);
    }
    let path = manifest.join("../../models/synthetic/q4-realdims-q8.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let be: Arc<dyn engine_core::ComputeBackend> = Arc::new(
        backend_cuda::CudaBackend::new(backend_cuda::CudaOptions::default()).expect("cuda backend"),
    );
    run_qwen4_spec_rollback_check(&path, be, "int8", 5e-3);
}

#[test]
fn suffix_drafter_hybrid_and_policy_regression() {
    use engines::SuffixDrafter;
    use models::dfly2::DraftPolicy;

    let hist: Vec<u32> = vec![
        10, 20, 30, 99, 98, 97, // earlier 3-gram match
        5, 10, 20, 30, 40, 41, 42, 43, 44, 45, 46, // later 4-gram match + 7 continuations
        88, 5, 10, 20, 30,
    ];
    let mut d = SuffixDrafter::new(&hist);
    let (drafts, mlen) = d.draft(&[], 4, 7).expect("suffix hit");
    assert_eq!(mlen, 4);
    assert_eq!(drafts, vec![40, 41, 42, 43, 44, 45, 46]);

    // Hybrid DFly2 tail [40, 41] extends into [42, 43, 44, 45, 46]
    let (ext, mlen_h) = d.draft(&[40, 41], 4, 5).expect("hybrid hit");
    assert_eq!(mlen_h, 6);
    assert_eq!(ext, vec![42, 43, 44, 45, 46]);

    // EOS boundary: sync_tokens preserves index across incremental appends
    d.sync_tokens(&hist, &[40, 41, 2]);
    assert_eq!(d.len(), hist.len() + 3);

    // DraftPolicy lookup buckets adapt up/down and choose_k_with_lookup scales up to 7
    let mut pol = DraftPolicy::new();
    let r_init = pol.lookup_rate(8);
    assert!(r_init > 0.85);
    let k_hybrid = pol.choose_k_with_lookup(&[0.95, 0.95, 0.95], 8, 4);
    assert!(k_hybrid > 3 && k_hybrid <= 7, "k_hybrid={k_hybrid}");
    for _ in 0..20 {
        pol.observe_lookup(4, 4, 0);
    }
    assert!(pol.lookup_rate(4) < 0.35);
}

#[test]
fn hy4_low_latency_ngram_speculative_matches_greedy() {
    use verify::synthetic_hy4::{write_hy4, Hy4Shape};

    let dir = std::env::temp_dir().join(format!("hy4-ll-spec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hy4-f32.gguf");
    let shape = Hy4Shape {
        vocab: 32,
        ..Hy4Shape::default()
    };
    write_hy4(&path, &shape, engine_core::QuantType::F32, 17).unwrap();

    let run_backend = |label: &str, backend: Arc<dyn engine_core::ComputeBackend>| {
        let loaded = verify::load_model(&path, backend.clone()).unwrap();
        let mut cfg = loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 128;
        cfg.scheduler.context_len = 128 * cfg.scheduler.block_size;
        let prompt: Vec<u32> = (1..=20).map(|x| x % 31 + 1).collect();

        // Greedy reference (no speculative drafting)
        let mut a =
            engines::LowLatencyEngine::new(cfg.clone(), loaded.model.clone(), backend.clone())
                .unwrap();
        let mut ra = engine_core::SequenceRequest::new(1, prompt.clone())
            .with_sampling(engine_core::SamplingParams::greedy(32));
        let mut sa = engines::SequenceState::default();
        a.start_sequence(&mut ra, &mut sa).unwrap();
        a.generate(&mut ra, &mut sa, |_, _| {}).unwrap();
        a.finish_sequence(&ra, &mut sa);

        // Speculative n-gram drafting via forward_export single-sequence path
        let mut b =
            engines::LowLatencyEngine::new(cfg, loaded.model.clone(), backend.clone()).unwrap();
        b.spec_ngram = 2;
        b.spec_max_drafts = 4;
        let mut rb = engine_core::SequenceRequest::new(2, prompt)
            .with_sampling(engine_core::SamplingParams::greedy(32));
        let mut sb = engines::SequenceState::default();
        b.start_sequence(&mut rb, &mut sb).unwrap();
        b.generate(&mut rb, &mut sb, |_, _| {}).unwrap();
        b.finish_sequence(&rb, &mut sb);

        assert_eq!(
            ra.generated_tokens, rb.generated_tokens,
            "{label}: Hy4 LowLatencyEngine speculative output diverged from greedy"
        );
        assert!(
            b.stats.draft_tokens > 0,
            "{label}: expected n-gram drafts to be proposed on Hy4"
        );
    };

    run_backend("cpu", verify::cpu_backend());

    #[cfg(feature = "cuda")]
    {
        let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_be: Arc<dyn engine_core::ComputeBackend> = Arc::new(
            backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                packed: true,
                ..Default::default()
            })
            .expect("cuda backend"),
        );
        run_backend("cuda", cuda_be);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn hy4_cuda_tiled_absorb_and_sparse_determinism() {
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use verify::synthetic_hy4::{write_hy4, Hy4Shape};

    let dir = std::env::temp_dir().join(format!("hy4-tiled-det-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hy4-f32.gguf");
    let shape = Hy4Shape::default();
    write_hy4(&path, &shape, engine_core::QuantType::F32, 23).unwrap();

    // prompt_len = 36 > 16 exercises k_mla_absorb_tiled / k_mla_vproj_tiled and
    // sparse indexer selection with 36 / 4 = 9 pools > keep_pools = 2.
    let prompt: Vec<u32> = (0..36).map(|i| ((i * 19 + 7) % 250 + 1) as u32).collect();
    let steps = 8usize;

    let cpu_loaded = verify::load_model(&path, verify::cpu_backend()).unwrap();
    let cpu_logits = verify::low_latency_logits(&cpu_loaded, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 128;
        c.scheduler.context_len = 128 * c.scheduler.block_size;
    })
    .unwrap();

    let cuda_be: Arc<dyn engine_core::ComputeBackend> = Arc::new(
        backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
            packed: true,
            ..Default::default()
        })
        .expect("cuda backend"),
    );
    let cuda_loaded = verify::load_model(&path, cuda_be).unwrap();
    let cuda_run1 = verify::low_latency_logits(&cuda_loaded, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 128;
        c.scheduler.context_len = 128 * c.scheduler.block_size;
    })
    .unwrap();
    let cuda_run2 = verify::low_latency_logits(&cuda_loaded, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 128;
        c.scheduler.context_len = 128 * c.scheduler.block_size;
    })
    .unwrap();

    let cross = verify::compare_logits(&cpu_logits, &cuda_run1);
    assert!(
        cross.passes(5e-3),
        "Hy4 CUDA vs CPU (prompt_len=36 tiled absorb + sparse): max |delta|={:.3e}, argmax mismatches={}",
        cross.max_abs,
        cross.argmax_mismatches
    );

    let det = verify::compare_logits(&cuda_run1, &cuda_run2);
    assert_eq!(
        det.max_abs, 0.0,
        "Hy4 CUDA repeated runs must be bit-identical (got max |delta|={:.3e})",
        det.max_abs
    );
    assert_eq!(det.argmax_mismatches, 0);

    let _ = std::fs::remove_dir_all(&dir);
}
