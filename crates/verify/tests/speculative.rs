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
