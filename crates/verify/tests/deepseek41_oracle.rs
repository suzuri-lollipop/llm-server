//! DeepSeek-V4.1-Flash (`deepseek41`) numerical verification tests:
//! 1. `deepseek41_matches_llama_cpp` (`#[ignore]`): compares F32, Q8_0, and MXFP4
//!    synthetic 6-layer DeepSeek-V4.1-Flash models against `refs/oracle/llama_logits`.
//! 2. `deepseek41_scheduler_and_cuda_parity`: verifies chunked prefill & batched
//!    multi-sequence decode are bit-identical, and CUDA matches CPU on F32 and MXFP4.

use engine_core::QuantType;
use verify::synthetic_deepseek41::{write_deepseek41, DeepSeek41Shape};

static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "cuda")]
static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn oracle_dir() -> String {
    format!("{}/../../refs/llama.cpp", env!("CARGO_MANIFEST_DIR"))
}

fn check_oracle(
    name: &str,
    sh: &DeepSeek41Shape,
    quant: QuantType,
    seed: u64,
    tokens: &[u32],
    steps: usize,
) {
    let dir = std::env::temp_dir().join(format!("dsv41o-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    write_deepseek41(&p, sh, quant, seed).unwrap();

    let loaded = verify::load_model(&p, verify::cpu_backend()).unwrap();
    let ours = verify::low_latency_logits(&loaded, tokens, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.context_len = 256 * c.scheduler.block_size;
    })
    .unwrap();
    let cont: Vec<u32> = ours[..steps.saturating_sub(1)]
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        })
        .collect();

    let oracle = verify::Oracle::new(oracle_dir());
    let theirs = oracle
        .run_forced(
            &p,
            tokens,
            steps,
            if cont.is_empty() { None } else { Some(&cont) },
        )
        .unwrap_or_else(|e| panic!("{name}: oracle failed: {e}"));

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
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!("  {name} step {i}: max={m:.3e} norm={na:.3}/{nb:.3} argmax={ia} vs {ib}");
    }
    let d = verify::compare_logits(&theirs[..steps], &ours[..steps]);
    eprintln!(
        "{name:24}: prompt={}, steps={steps}: max |dlogit|={:.3e}, mean={:.3e}, argmax_mm={}",
        tokens.len(),
        d.max_abs,
        d.mean_abs,
        d.argmax_mismatches
    );
    // F32 matches llama.cpp to ~2e-6; quantized matmuls in llama.cpp quantize
    // activations to Q8_0 (ours keep F32 activations), yielding ~0.5-1.5%
    // relative diff (~0.1-0.28 at logit L2 norm ~16) with 0 argmax mismatches.
    let tol = if quant == QuantType::F32 {
        1e-4
    } else {
        3.5e-1
    };
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        d.passes(tol),
        "{name}: max |dlogit| {:.3e} > {tol:.3e} or {} argmax mismatches",
        d.max_abs,
        d.argmax_mismatches
    );
}

#[test]
#[ignore]
fn deepseek41_matches_llama_cpp() {
    let sh = DeepSeek41Shape::default();
    // Short prompt (includes dead token 5 -> exercises Engram blocked-latch!)
    check_oracle("2tok-f32", &sh, QuantType::F32, 7, &[3, 5], 4);
    check_oracle("2tok-q8_0", &sh, QuantType::Q8_0, 7, &[3, 5], 3);
    check_oracle("2tok-mxfp4", &sh, QuantType::Mxfp4, 7, &[3, 5], 3);
    // Long prompt (past window=8, top_k=6, candidate blocks -> exercises ALL paths!)
    let long: Vec<u32> = (3..27).collect();
    check_oracle("24tok-f32", &sh, QuantType::F32, 7, &long, 4);
    check_oracle("24tok-q8_0", &sh, QuantType::Q8_0, 7, &long, 3);
    check_oracle("24tok-mxfp4", &sh, QuantType::Mxfp4, 7, &long, 3);
}

#[test]
fn deepseek41_scheduler_and_cuda_parity() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sh = DeepSeek41Shape::default();
    for (tag, quant) in [("f32", QuantType::F32), ("mxfp4", QuantType::Mxfp4)] {
        let dir = std::env::temp_dir().join(format!("dsv41sc-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        write_deepseek41(&p, &sh, quant, 99).unwrap();

        let prompt_a: Vec<u32> = (3..22).collect(); // 19 tokens (odd length, crosses ratio=2 & window=8!)
        let prompt_b: Vec<u32> = (10..26).collect(); // 16 tokens
        let steps = 3;

        let cpu = verify::load_model(&p, verify::cpu_backend()).unwrap();
        let ref_a = verify::low_latency_logits(&cpu, &prompt_a, steps, |c| {
            c.scheduler.num_kv_blocks = 256;
        })
        .unwrap();
        let ref_b = verify::low_latency_logits(&cpu, &prompt_b, steps, |c| {
            c.scheduler.num_kv_blocks = 256;
        })
        .unwrap();

        // Chunked prefill (cap=5) + batched multi-sequence throughput must match single-pass bit-identically!
        let batched =
            verify::throughput_logits(&cpu, &[prompt_a.clone(), prompt_b.clone()], steps, |c| {
                c.scheduler.num_kv_blocks = 256;
                c.scheduler.per_request_chunk_cap = 5;
                c.scheduler.max_prefill_tokens = 9;
                c.scheduler.max_num_batched_tokens = 12;
            })
            .unwrap();
        let da = verify::compare_logits(&ref_a, &batched[0]);
        let db = verify::compare_logits(&ref_b, &batched[1]);
        eprintln!(
            "sched {tag}: seqA max={:.3e} mm={}, seqB max={:.3e} mm={}",
            da.max_abs, da.argmax_mismatches, db.max_abs, db.argmax_mismatches
        );
        assert!(da.passes(1e-5), "sched {tag} seqA: {:?}", da);
        assert!(db.passes(1e-5), "sched {tag} seqB: {:?}", db);

        // CUDA vs CPU cross-backend parity (runs whenever CUDA feature is enabled)
        #[cfg(feature = "cuda")]
        if let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
            packed: true,
            ..Default::default()
        }) {
            let cuda_loaded = verify::load_model(&p, std::sync::Arc::new(cuda_be)).unwrap();
            let got_a = verify::low_latency_logits(&cuda_loaded, &prompt_a, steps, |c| {
                c.scheduler.num_kv_blocks = 256;
            })
            .unwrap();
            let dc = verify::compare_logits(&ref_a, &got_a);
            eprintln!(
                "cuda-vs-cpu {tag}: max={:.3e} mean={:.3e} mm={}",
                dc.max_abs, dc.mean_abs, dc.argmax_mismatches
            );
            assert!(dc.passes(1e-2), "cuda-vs-cpu {tag}: {:?}", dc);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// End-to-end test of 3-tier MoE (`VRAM Tier 1 -> RAM Tier 2 -> SSD Tier 3`)
/// with exclusive VRAM/RAM placement and `.prof` recording/warming on MXFP4
/// `deepseek41` under CUDA (`host_experts = true`).
#[cfg(feature = "cuda")]
#[test]
fn deepseek41_three_tier_offload_and_prof_parity() {
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sh = DeepSeek41Shape::default();
    let dir = std::env::temp_dir().join(format!("dsv41t3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    let prof_path = dir.join("recorded.prof");
    write_deepseek41(&p, &sh, QuantType::Mxfp4, 99).unwrap();

    let prompt: Vec<u32> = (3..22).collect();
    let steps = 3;

    // 1. Reference CPU logits + GPU (all-in-VRAM) logits + record live `.prof`
    let cpu = verify::load_model(&p, verify::cpu_backend()).unwrap();
    let ref_logits = verify::low_latency_logits(&cpu, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
    })
    .unwrap();
    let Ok(gpu_full_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        host_experts: false,
        ..Default::default()
    }) else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let gpu_full = verify::load_model(&p, std::sync::Arc::new(gpu_full_be)).unwrap();
    let gpu_full_logits = verify::low_latency_logits(&gpu_full, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
    })
    .unwrap();
    let moe = cpu
        .model
        .as_moe()
        .expect("deepseek41 implements SupportsMoE");
    assert_eq!(moe.first_moe_layer(), 0);
    let mut rec = engine_core::profile::ExpertProfileRecorder::new(
        prof_path.clone(),
        moe.first_moe_layer(),
        cpu.model.num_layers(),
        moe.num_experts(),
    );
    rec.record_step_from_model(moe).unwrap();
    let recorded = rec.flush().unwrap();
    assert!(recorded > 0, "expected recorded expert hits");

    // 2. CUDA with `host_experts = true`, tiny Tier-1 VRAM (6 slots) and tiny
    //    Tier-2 RAM (6 slots) across 36 total experts -> forces exclusive placement
    //    AND real Tier-1 / Tier-2 / Tier-3 evictions on every layer!
    let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        host_experts: true,
        ..Default::default()
    }) else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let cuda_arc = std::sync::Arc::new(cuda_be);
    let cuda_loaded = verify::load_model(&p, cuda_arc.clone()).unwrap();

    let slot_bytes = cuda_arc.expert_slot_bytes(0);
    assert!(slot_bytes > 0);
    // Disable peer tier for deterministic 6-slot VRAM capacity
    let vram_slots = cuda_arc
        .init_expert_tier(slot_bytes, Some(6), 64 << 20)
        .unwrap();
    assert!(vram_slots >= 6);

    let parsed = engine_core::profile::parse_expert_profile(&prof_path, 0).unwrap();
    let scratch = std::cell::RefCell::new(Vec::<u8>::with_capacity(slot_bytes));
    let warmed_vram = cuda_arc
        .warm_expert_tier_pairs(&parsed.ranked, &|l, e| {
            let (g, u, d) = cuda_arc.host_expert_tri_bytes(&format!("blk.{l}.experts.{e}"))?;
            let mut buf = scratch.borrow_mut();
            buf.clear();
            buf.extend_from_slice(&g);
            buf.extend_from_slice(&u);
            buf.extend_from_slice(&d);
            Ok((buf.as_ptr(), buf.len()))
        })
        .unwrap();
    assert!(warmed_vram > 0);

    let vram_homes = cuda_arc.resident_experts();
    let ram_cache =
        std::sync::Arc::new(backend_cuda::host_cache::HostExpertCache::new(slot_bytes, 6).unwrap());
    let mut all_pairs = Vec::new();
    for l in 0..sh.layers {
        for e in 0..sh.experts {
            let (gate, up, down) = cuda_arc
                .host_expert_tri_bytes(&format!("blk.{l}.experts.{e}"))
                .unwrap();
            ram_cache.register(
                l,
                e,
                backend_cuda::host_cache::ExpertBackingSource::ThreeTensors {
                    gate,
                    up,
                    down,
                    file_hints: Vec::new(),
                },
            );
            all_pairs.push((l, e));
        }
    }
    let warmed_ram = ram_cache.warm_exclusive(&all_pairs, &vram_homes).unwrap();
    assert_eq!(warmed_ram, 6);
    // Verify exclusive placement: NO VRAM home was duplicated into RAM cache!
    for &(l, e) in &vram_homes {
        assert!(!ram_cache.is_resident(l, e));
    }
    cuda_arc.init_host_expert_cache(ram_cache.clone());

    let got = verify::low_latency_logits(&cuda_loaded, &prompt, steps, |c| {
        c.scheduler.num_kv_blocks = 256;
    })
    .unwrap();
    let diff = verify::compare_logits(&ref_logits, &got);
    let diff_gpu_3tier = verify::compare_logits(&gpu_full_logits, &got);
    let diff_cpu_gpu = verify::compare_logits(&ref_logits, &gpu_full_logits);
    let rstats = ram_cache.stats();
    eprintln!(
        "3-tier vs gpu_full: max={:.3e} mm={} | gpu_full vs cpu: max={:.3e} mm={} | 3-tier vs cpu: max={:.3e} mm={} | ram hits={} misses={} ssd_reads={} evictions={}",
        diff_gpu_3tier.max_abs,
        diff_gpu_3tier.argmax_mismatches,
        diff_cpu_gpu.max_abs,
        diff_cpu_gpu.argmax_mismatches,
        diff.max_abs,
        diff.argmax_mismatches,
        rstats.hits,
        rstats.misses,
        rstats.ssd_reads,
        rstats.evictions
    );
    assert!(
        diff_gpu_3tier.passes(1e-5),
        "3-tier vs gpu_full must be bit-identical: {:?}",
        diff_gpu_3tier
    );
    assert!(diff.passes(1e-2), "3-tier parity failed: {:?}", diff);
    assert!(rstats.ssd_reads > 0, "expected real Tier-3 cold reads");
    assert!(rstats.evictions > 0, "expected real Tier-2 RAM evictions");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a valid v2 `.basalt` container file (`BASALTMF`, 2 MiB aligned sections + SHA-256).
fn write_basalt_v2(path: &std::path::Path, sections: &[(&str, Vec<u8>)]) {
    use sha2::{Digest, Sha256};
    let align = basalt::SECTION_ALIGN as usize;
    let header_len = basalt::HEADER_BYTES as usize;
    let mut offsets = Vec::with_capacity(sections.len());
    let mut cur = align;
    for (_, data) in sections {
        offsets.push(cur);
        cur += data.len().div_ceil(align).max(1) * align;
    }
    let total_bytes = cur;
    let mut buf = vec![0u8; total_bytes];
    buf[0..8].copy_from_slice(basalt::MAGIC);
    buf[8..12].copy_from_slice(&basalt::VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    buf[16..24].copy_from_slice(&(total_bytes as u64).to_le_bytes());
    assert!(64 + sections.len() * 128 <= header_len);
    for (i, ((name, data), &off)) in sections.iter().zip(&offsets).enumerate() {
        let ent = 64 + i * 128;
        let nb = name.as_bytes();
        buf[ent..ent + nb.len()].copy_from_slice(nb);
        buf[ent + 64..ent + 72].copy_from_slice(&(off as u64).to_le_bytes());
        buf[ent + 72..ent + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
        let mut h = Sha256::new();
        h.update(data);
        buf[ent + 80..ent + 112].copy_from_slice(&h.finalize());
        buf[off..off + data.len()].copy_from_slice(data);
    }
    std::fs::write(path, &buf).unwrap();
}

/// End-to-end synthetic `.basalt` `deepseek41` pack with `experts.layout` v8
/// variable-width mixed-rate `STQ-Trellis PAIR1` experts, `MXFP8` (type 43)
/// Engram table, embedded `dspark/gguf` section, verified on CPU and CUDA
/// (both full-VRAM and 3-tier VRAM/RAM/SSD offload!).
#[test]
fn deepseek41_basalt_v8_stq_pair1_and_mxfp8_engram_end_to_end() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sh = DeepSeek41Shape {
        layers: 2,
        n: 128,
        expert_ffn: 128,
        experts: 4,
        used: 2,
        engram_layers: vec![1],
        compress_ratios: vec![0, 1],
        kv_source_layers: vec![1],
        idx_source_layers: vec![1],
        cand_source_layer: None,
        ..Default::default()
    };
    let dir = std::env::temp_dir().join(format!("dsv41b8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src_gguf = dir.join("src.gguf");
    let pack_path = dir.join("dsv41_v8_stq.basalt");
    write_deepseek41(&src_gguf, &sh, QuantType::Q8_0, 77).unwrap();

    let gf = gguf::GgufFile::open(&src_gguf).unwrap();
    let mut gguf_kv = serde_json::Map::new();
    for (k, v) in &gf.metadata {
        let jv = match v {
            gguf::GgufValue::U8(x) => serde_json::json!(x),
            gguf::GgufValue::I8(x) => serde_json::json!(x),
            gguf::GgufValue::U16(x) => serde_json::json!(x),
            gguf::GgufValue::I16(x) => serde_json::json!(x),
            gguf::GgufValue::U32(x) => serde_json::json!(x),
            gguf::GgufValue::I32(x) => serde_json::json!(x),
            gguf::GgufValue::U64(x) => serde_json::json!(x),
            gguf::GgufValue::I64(x) => serde_json::json!(x),
            gguf::GgufValue::F32(x) => serde_json::json!(x),
            gguf::GgufValue::F64(x) => serde_json::json!(x),
            gguf::GgufValue::Bool(x) => serde_json::json!(x),
            gguf::GgufValue::String(x) => serde_json::json!(x),
            gguf::GgufValue::Array(arr) => serde_json::Value::Array(
                arr.iter()
                    .map(|e| match e {
                        gguf::GgufValue::U32(x) => serde_json::json!(x),
                        gguf::GgufValue::I32(x) => serde_json::json!(x),
                        gguf::GgufValue::U64(x) => serde_json::json!(x),
                        gguf::GgufValue::F32(x) => serde_json::json!(x),
                        gguf::GgufValue::String(x) => serde_json::json!(x),
                        _ => serde_json::json!(0),
                    })
                    .collect(),
            ),
        };
        gguf_kv.insert(k.clone(), jv);
    }

    // Pack non-expert tensors into `gguf` section, and build MXFP8 (type 43) `engram` section!
    let mut gguf_sec: Vec<u8> = Vec::new();
    let mut engram_sec: Vec<u8> = Vec::new();
    let mut tensors_meta = serde_json::Map::new();
    let mut engram_rows = 0u64;
    let mut engram_row_vals = 32usize;
    for t in &gf.tensors {
        if t.name.ends_with("_exps.weight") {
            continue;
        }
        if t.name == "per_layer_token_embd.weight" {
            // Convert Engram table to MXFP8 (type 43: 1B UE8M0 + 32B E4M3 per 32 vals)
            engram_row_vals = t.dims[0] as usize;
            engram_rows = t.dims[1];
            let row_bytes = (engram_row_vals / 32) * 33;
            engram_sec.resize(engram_rows as usize * row_bytes, 0);
            for r in 0..engram_rows as usize {
                let blk = &mut engram_sec[r * row_bytes..(r + 1) * row_bytes];
                blk[0] = 125; // E8M0 scale = 2^(125-127) = 0.25
                for j in 0..32 {
                    blk[1 + j] = (((r * 7 + j * 13) % 120) as u8)
                        | (if (r + j) % 2 == 0 { 0 } else { 0x80 });
                }
            }
            tensors_meta.insert(
                t.name.clone(),
                serde_json::json!({
                    "type_id": 43,
                    "shape": t.dims,
                    "offset": 0,
                    "bytes": engram_sec.len(),
                    "section": "engram"
                }),
            );
            continue;
        }
        let w = gf.weight(t).unwrap();
        let off = gguf_sec.len();
        gguf_sec.extend_from_slice(&w.data);
        tensors_meta.insert(
            t.name.clone(),
            serde_json::json!({
                "type_id": t.ggml_type.to_u32(),
                "shape": t.dims,
                "offset": off,
                "bytes": w.data.len()
            }),
        );
    }

    // Build v8 mixed-rate STQ-Trellis PAIR1 `experts` section + `experts.layout` text!
    let mut experts_sec: Vec<u8> = Vec::new();
    let mut layout_txt = format!(
        "# experts v8: layer gu d off max_blob up (n_expert {})\n",
        sh.experts
    );
    let mut rng_state = 0xCAFE_BABE_1234_5678u64;
    let mut next_u8 = || -> u8 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng_state >> 33) as u8
    };
    let rate_triples: [(u8, u8, u8); 4] = [(0, 4, 8), (2, 6, 12), (5, 10, 16), (8, 14, 20)];
    for l in 0..sh.layers {
        let layer_off = experts_sec.len();
        let mut elines = String::new();
        let mut max_blob = 0usize;
        for (e, &(gu_r, up_r, d_r)) in rate_triples.iter().enumerate() {
            let g_b = gguf::stq::stq_pair1_trellis_bytes(sh.expert_ffn, sh.n, gu_r);
            let u_b = gguf::stq::stq_pair1_trellis_bytes(sh.expert_ffn, sh.n, up_r);
            let d_b = gguf::stq::stq_pair1_trellis_bytes(sh.n, sh.expert_ffn, d_r);
            let total =
                gguf::stq::stq_pair1_expert_blob_bytes(sh.n, sh.expert_ffn, gu_r, up_r, d_r);
            max_blob = max_blob.max(total);
            let mut blob = vec![0u8; total];
            for b in &mut blob[..g_b + u_b + d_b] {
                *b = next_u8();
            }
            for (idx, ch) in blob[g_b + u_b + d_b..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let v = (if idx % 2 == 0 { 1.0f32 } else { -1.0f32 }) * 0.03;
                ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
            }
            experts_sec.extend_from_slice(&blob);
            elines.push_str(&format!(
                "e {l} {e} {} {} {} {total}\n",
                192 + gu_r as u32,
                192 + d_r as u32,
                192 + up_r as u32,
            ));
        }
        layout_txt.push_str(&format!("{l} 212 212 {layer_off} {max_blob} 212\n"));
        layout_txt.push_str(&elines);
    }

    let meta = serde_json::json!({
        "arch": "deepseek41",
        "name": "Synthetic DeepSeek-V4.1 v8 STQ",
        "gguf_kv": gguf_kv,
        "tensors": tensors_meta,
        "engram": {
            "section": "engram",
            "type_id": 43,
            "rows": engram_rows,
            "row_values": engram_row_vals,
            "row_bytes": (engram_row_vals / 32) * 33
        },
        "dspark": { "stages": 3 }
    });
    let meta_bytes = serde_json::to_vec(&meta).unwrap();
    write_basalt_v2(
        &pack_path,
        &[
            ("meta", meta_bytes),
            ("gguf", gguf_sec),
            ("engram", engram_sec),
            ("experts", experts_sec),
            ("experts.layout", layout_txt.into_bytes()),
            ("dspark/gguf", b"GGUFdummy".to_vec()),
        ],
    );

    // Open & verify the .basalt pack
    let pack = basalt::Pack::open(&pack_path).unwrap();
    assert_eq!(pack.arch, "deepseek41");
    assert!(pack.has_dspark());
    assert!(pack.file.verify_section("experts").unwrap());
    assert!(pack.file.verify_section("engram").unwrap());
    let cfg = pack.config().unwrap();
    assert_eq!(cfg.model.architecture, "deepseek41");
    assert!(cfg.model.deepseek41.as_ref().unwrap().dspark.is_some());

    // Run on CPU (AVX2 q15 STQ-Trellis + MXFP8 Engram)
    models::install_global();
    let cpu_be: std::sync::Arc<dyn engine_core::ComputeBackend> = verify::cpu_backend();
    let model_cpu = engine_core::registry::build_global(&cfg, "").unwrap();
    pack.load_weights(cpu_be.as_ref()).unwrap();
    let make_info = |c: &engine_core::EngineConfig| gguf::GgufModelInfo {
        path: pack_path.clone(),
        shard_paths: vec![pack_path.clone()],
        arch: "deepseek41".to_string(),
        config: c.clone(),
        tokenizer: gguf::TokenizerMeta::default(),
        weights: std::collections::HashMap::new(),
        num_expert_tensors_split: 0,
    };
    let loaded_cpu = verify::LoadedModel {
        info: make_info(&cfg),
        model: model_cpu,
        backend: cpu_be,
        num_weights: 0,
    };
    let prompt: Vec<u32> = (3..15).collect();
    let cpu_logits = verify::low_latency_logits(&loaded_cpu, &prompt, 3, |c| {
        c.scheduler.num_kv_blocks = 128;
    })
    .unwrap();
    assert!(cpu_logits.iter().flatten().all(|v| v.is_finite()));

    // Run on CUDA with 3-tier offload (host_experts = true, tiny 3-slot VRAM + 3-slot RAM across 8 variable-size v8 experts!)
    #[cfg(feature = "cuda")]
    if let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        host_experts: true,
        ..Default::default()
    }) {
        let cuda_arc = std::sync::Arc::new(cuda_be);
        let model_gpu = engine_core::registry::build_global(&cfg, "").unwrap();
        pack.load_weights(cuda_arc.as_ref()).unwrap();
        let slot_bytes = pack.max_expert_blob_bytes();
        cuda_arc
            .init_expert_tier(slot_bytes, Some(3), 64 << 20)
            .unwrap();
        let ram_cache = std::sync::Arc::new(
            backend_cuda::host_cache::HostExpertCache::new(slot_bytes, 3).unwrap(),
        );
        for l in 0..sh.layers {
            for e in 0..sh.experts {
                let b = cuda_arc
                    .weight_blob(&format!("blk.{l}.experts.{e}.blob"))
                    .unwrap();
                ram_cache.register(
                    l,
                    e,
                    backend_cuda::host_cache::ExpertBackingSource::Contiguous {
                        data: b,
                        file_hint: None,
                    },
                );
            }
        }
        cuda_arc.init_host_expert_cache(ram_cache);
        let loaded_gpu = verify::LoadedModel {
            info: make_info(&cfg),
            model: model_gpu,
            backend: cuda_arc,
            num_weights: 0,
        };
        let gpu_logits = verify::low_latency_logits(&loaded_gpu, &prompt, 3, |c| {
            c.scheduler.num_kv_blocks = 128;
        })
        .unwrap();
        let diff = verify::compare_logits(&cpu_logits, &gpu_logits);
        eprintln!(
            "basalt v8 STQ+MXFP8 3-tier cuda-vs-cpu: max={:.3e} mean={:.3e} mm={}",
            diff.max_abs, diff.mean_abs, diff.argmax_mismatches
        );
        assert!(diff.passes(1e-2), "basalt v8 STQ parity failed: {:?}", diff);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression suite covering:
/// 1. `ctx.logit_rows` mixed chunked-prefill (`emits=false`) + decode (`emits=true`)
///    under both greedy and seeded `temperature=0.7` sampling.
/// 2. `RadixCache` `ratio == 2` compressed KV shared 16-token prefix + diverging suffixes
///    (verifying no prefix-block slot collision on odd positions).
/// 3. `.basalt` v8 variable-stride `stage_experts_in_ram()` tight packing, `expert_count()`,
///    bit-identical staged vs unstaged parity, and CUDA CPU-STQ-miss vs GPU-STQ-miss parity.
#[test]
fn deepseek41_logit_rows_radix_ratio2_and_basalt_v8_staging_parity() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::{SamplingParams, SequenceRequest};
    use engines::HighThroughputEngine;

    // -------------------------------------------------------------------------
    // 1. Mixed chunked-prefill + decode (`ctx.logit_rows`) + RadixCache ratio=2
    // -------------------------------------------------------------------------
    let sh = DeepSeek41Shape::default(); // compress_ratios = [0, 2, 2, 1, 1, 1]
    let dir = std::env::temp_dir().join(format!("dsv41reg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("reg.gguf");
    write_deepseek41(&gguf_path, &sh, QuantType::F32, 123).unwrap();

    // Shared 16-token prefix + diverging 15-token suffixes (total 31 tokens: odd, crosses block=16 & ratio=2!)
    let shared_prefix: Vec<u32> = (3..19).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend(20..35);
    let mut prompt_b = shared_prefix.clone();
    prompt_b.extend(35..50);
    assert_eq!(prompt_a.len(), 31);
    assert_eq!(prompt_b.len(), 31);

    let cpu = verify::load_model(&gguf_path, verify::cpu_backend()).unwrap();
    let ref_a = verify::low_latency_logits(&cpu, &prompt_a, 3, |c| {
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.block_size = 16;
    })
    .unwrap();
    let ref_b = verify::low_latency_logits(&cpu, &prompt_b, 3, |c| {
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.block_size = 16;
    })
    .unwrap();

    // Helper: run one request through an existing HighThroughputEngine with prefix caching
    // and collect its emitted logit rows.
    let run_one_cached = |engine: &mut HighThroughputEngine,
                          be: &std::sync::Arc<dyn engine_core::ComputeBackend>,
                          req_id: u64,
                          prompt: &[u32],
                          steps: usize|
     -> Vec<Vec<f32>> {
        let req = SequenceRequest::new(req_id, prompt.to_vec())
            .with_sampling(SamplingParams::greedy(steps));
        engine.enqueue(req).unwrap();
        let mut got = Vec::new();
        for _ in 0..200 {
            if got.len() >= steps {
                break;
            }
            let Some(ticket) = engine.submit_step().unwrap() else {
                break;
            };
            let rows = engine.last_logits_rows.clone();
            let outputs = engine.collect_step(ticket).unwrap();
            let logits = engine.last_logits.clone().unwrap();
            for (r, &id) in rows.iter().enumerate() {
                if id == req_id
                    && outputs.iter().any(|o| {
                        matches!(
                            o,
                            scheduler::StepOutput::Token { request_id, .. }
                                | scheduler::StepOutput::Finished { request_id, .. }
                            if *request_id == req_id
                        )
                    })
                {
                    got.push(verify::logits_row(be, &logits, r).unwrap());
                }
            }
        }
        assert_eq!(got.len(), steps, "req {req_id} expected {steps} steps");
        got
    };

    // 1a. CPU: RadixCache ratio==2 shared prefix + diverging suffix + re-run req A uncorrupted
    {
        let mut cfg = cpu.info.config.clone();
        cfg.scheduler.num_kv_blocks = 256;
        cfg.scheduler.block_size = 16;
        cfg.scheduler.per_request_chunk_cap = 5;
        cfg.scheduler.max_prefill_tokens = 7;
        cfg.scheduler.max_num_batched_tokens = 10;
        let mut engine = HighThroughputEngine::new(
            cfg,
            std::sync::Arc::clone(&cpu.model),
            std::sync::Arc::clone(&cpu.backend),
        )
        .unwrap();

        let got_a1 = run_one_cached(&mut engine, &cpu.backend, 1, &prompt_a, 3);
        let got_b = run_one_cached(&mut engine, &cpu.backend, 2, &prompt_b, 3);
        let got_a2 = run_one_cached(&mut engine, &cpu.backend, 3, &prompt_a, 3);
        let da1 = verify::compare_logits(&ref_a, &got_a1);
        let db = verify::compare_logits(&ref_b, &got_b);
        let da2 = verify::compare_logits(&ref_a, &got_a2);
        eprintln!(
            "radix ratio=2 cpu: A1 max={:.3e} mm={}, B max={:.3e} mm={}, A2 max={:.3e} mm={}",
            da1.max_abs,
            da1.argmax_mismatches,
            db.max_abs,
            db.argmax_mismatches,
            da2.max_abs,
            da2.argmax_mismatches
        );
        assert!(da1.passes(1e-5), "radix cpu A1: {:?}", da1);
        assert!(
            db.passes(1e-5),
            "radix cpu B (shared prefix + diverging odd pos): {:?}",
            db
        );
        assert!(
            da2.passes(1e-5),
            "radix cpu A2 (prefix block must remain uncorrupted): {:?}",
            da2
        );
    }

    // 1b. CPU: Staggered mixed chunked-prefill (emits=false) + emitting decode (emits=true)
    //     under non-greedy temperature=0.7 seeded sampling!
    {
        let mut cfg = cpu.info.config.clone();
        cfg.scheduler.num_kv_blocks = 256;
        cfg.scheduler.block_size = 16;
        cfg.scheduler.per_request_chunk_cap = 5;
        cfg.scheduler.max_prefill_tokens = 7;
        cfg.scheduler.max_num_batched_tokens = 10;
        let mut engine = HighThroughputEngine::new(
            cfg,
            std::sync::Arc::clone(&cpu.model),
            std::sync::Arc::clone(&cpu.backend),
        )
        .unwrap();
        let samp = SamplingParams {
            max_tokens: 4,
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.0,
            top_k: 8,
            min_k: 1,
            seed: Some(42),
            stop: Vec::new(),
            ignore_eos: true,
        };
        engine
            .enqueue(SequenceRequest::new(10, prompt_a[..19].to_vec()).with_sampling(samp.clone()))
            .unwrap();
        let mut emitted_10 = 0usize;
        let mut emitted_11 = 0usize;
        let mut enqueued_11 = false;
        for step in 0..100 {
            if step == 4 && !enqueued_11 {
                engine
                    .enqueue(SequenceRequest::new(11, prompt_b.clone()).with_sampling(samp.clone()))
                    .unwrap();
                enqueued_11 = true;
            }
            let Some(ticket) = engine.submit_step().unwrap() else {
                break;
            };
            let outs = engine.collect_step(ticket).unwrap();
            for o in outs {
                match o {
                    scheduler::StepOutput::Token { request_id: 10, .. }
                    | scheduler::StepOutput::Finished { request_id: 10, .. } => emitted_10 += 1,
                    scheduler::StepOutput::Token { request_id: 11, .. }
                    | scheduler::StepOutput::Finished { request_id: 11, .. } => emitted_11 += 1,
                    _ => {}
                }
            }
            if emitted_10 >= 4 && emitted_11 >= 4 {
                break;
            }
        }
        assert_eq!(
            emitted_10, 4,
            "mixed chunked+decode req 10 must emit 4 tokens"
        );
        assert_eq!(
            emitted_11, 4,
            "mixed chunked+decode req 11 must emit 4 tokens"
        );
    }

    // 1c. CUDA: RadixCache ratio==2 + mixed chunked-prefill/decode parity vs CPU
    #[cfg(feature = "cuda")]
    if let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        ..Default::default()
    }) {
        let cuda_loaded = verify::load_model(&gguf_path, std::sync::Arc::new(cuda_be)).unwrap();
        let mut cfg = cuda_loaded.info.config.clone();
        cfg.scheduler.num_kv_blocks = 256;
        cfg.scheduler.block_size = 16;
        cfg.scheduler.per_request_chunk_cap = 5;
        cfg.scheduler.max_prefill_tokens = 7;
        cfg.scheduler.max_num_batched_tokens = 10;
        let mut engine = HighThroughputEngine::new(
            cfg,
            std::sync::Arc::clone(&cuda_loaded.model),
            std::sync::Arc::clone(&cuda_loaded.backend),
        )
        .unwrap();
        let got_a1 = run_one_cached(&mut engine, &cuda_loaded.backend, 1, &prompt_a, 3);
        let got_b = run_one_cached(&mut engine, &cuda_loaded.backend, 2, &prompt_b, 3);
        let got_a2 = run_one_cached(&mut engine, &cuda_loaded.backend, 3, &prompt_a, 3);
        let da1 = verify::compare_logits(&ref_a, &got_a1);
        let db = verify::compare_logits(&ref_b, &got_b);
        let da2 = verify::compare_logits(&ref_a, &got_a2);
        eprintln!(
            "radix ratio=2 cuda: A1 max={:.3e} mm={}, B max={:.3e} mm={}, A2 max={:.3e} mm={}",
            da1.max_abs,
            da1.argmax_mismatches,
            db.max_abs,
            db.argmax_mismatches,
            da2.max_abs,
            da2.argmax_mismatches
        );
        assert!(da1.passes(1e-2), "radix cuda A1: {:?}", da1);
        assert!(db.passes(1e-2), "radix cuda B: {:?}", db);
        assert!(da2.passes(1e-2), "radix cuda A2: {:?}", da2);
    }

    // -------------------------------------------------------------------------
    // 2. `.basalt` v8 variable-stride `stage_experts_in_ram()` + CPU/GPU STQ parity
    // -------------------------------------------------------------------------
    let sh_v8 = DeepSeek41Shape {
        layers: 2,
        n: 128,
        expert_ffn: 128,
        experts: 4,
        used: 2,
        engram_layers: vec![1],
        compress_ratios: vec![0, 2],
        kv_source_layers: vec![1],
        idx_source_layers: vec![1],
        cand_source_layer: None,
        ..Default::default()
    };
    let src_v8 = dir.join("src_v8.gguf");
    let pack_path = dir.join("v8_staged.basalt");
    write_deepseek41(&src_v8, &sh_v8, QuantType::F32, 321).unwrap();
    let gf = gguf::GgufFile::open(&src_v8).unwrap();
    let mut gguf_kv = serde_json::Map::new();
    for (k, v) in &gf.metadata {
        let jv = match v {
            gguf::GgufValue::U8(x) => serde_json::json!(x),
            gguf::GgufValue::I8(x) => serde_json::json!(x),
            gguf::GgufValue::U16(x) => serde_json::json!(x),
            gguf::GgufValue::I16(x) => serde_json::json!(x),
            gguf::GgufValue::U32(x) => serde_json::json!(x),
            gguf::GgufValue::I32(x) => serde_json::json!(x),
            gguf::GgufValue::U64(x) => serde_json::json!(x),
            gguf::GgufValue::I64(x) => serde_json::json!(x),
            gguf::GgufValue::F32(x) => serde_json::json!(x),
            gguf::GgufValue::F64(x) => serde_json::json!(x),
            gguf::GgufValue::Bool(x) => serde_json::json!(x),
            gguf::GgufValue::String(x) => serde_json::json!(x),
            gguf::GgufValue::Array(arr) => serde_json::Value::Array(
                arr.iter()
                    .map(|e| match e {
                        gguf::GgufValue::U32(x) => serde_json::json!(x),
                        gguf::GgufValue::I32(x) => serde_json::json!(x),
                        gguf::GgufValue::U64(x) => serde_json::json!(x),
                        gguf::GgufValue::F32(x) => serde_json::json!(x),
                        gguf::GgufValue::String(x) => serde_json::json!(x),
                        _ => serde_json::json!(0),
                    })
                    .collect(),
            ),
        };
        gguf_kv.insert(k.clone(), jv);
    }
    let mut gguf_sec: Vec<u8> = Vec::new();
    let mut tensors_meta = serde_json::Map::new();
    for t in &gf.tensors {
        if t.name.ends_with("_exps.weight") {
            continue;
        }
        let w = gf.weight(t).unwrap();
        let off = gguf_sec.len();
        gguf_sec.extend_from_slice(&w.data);
        tensors_meta.insert(
            t.name.clone(),
            serde_json::json!({
                "type_id": t.ggml_type.to_u32(),
                "shape": t.dims,
                "offset": off,
                "bytes": w.data.len()
            }),
        );
    }
    // Deliberately wide spread of rates (0 vs 20) so max_blob_bytes >> avg_blob_bytes!
    let mut experts_sec: Vec<u8> = Vec::new();
    let mut layout_txt = format!(
        "# experts v8: layer gu d off max_blob up (n_expert {})\n",
        sh_v8.experts
    );
    let mut rng_state = 0x1234_5678_ABCD_EF01u64;
    let mut next_u8 = || -> u8 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng_state >> 33) as u8
    };
    let rate_triples: [(u8, u8, u8); 4] = [(0, 0, 0), (1, 2, 1), (3, 3, 2), (20, 20, 20)];
    for l in 0..sh_v8.layers {
        let layer_off = experts_sec.len();
        let mut elines = String::new();
        let mut max_blob = 0usize;
        for (e, &(gu_r, up_r, d_r)) in rate_triples.iter().enumerate() {
            let g_b = gguf::stq::stq_pair1_trellis_bytes(sh_v8.expert_ffn, sh_v8.n, gu_r);
            let u_b = gguf::stq::stq_pair1_trellis_bytes(sh_v8.expert_ffn, sh_v8.n, up_r);
            let d_b = gguf::stq::stq_pair1_trellis_bytes(sh_v8.n, sh_v8.expert_ffn, d_r);
            let total =
                gguf::stq::stq_pair1_expert_blob_bytes(sh_v8.n, sh_v8.expert_ffn, gu_r, up_r, d_r);
            max_blob = max_blob.max(total);
            let mut blob = vec![0u8; total];
            for b in &mut blob[..g_b + u_b + d_b] {
                *b = next_u8();
            }
            for (idx, ch) in blob[g_b + u_b + d_b..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let v = (if idx % 2 == 0 { 1.0f32 } else { -1.0f32 }) * 0.03;
                ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
            }
            experts_sec.extend_from_slice(&blob);
            elines.push_str(&format!(
                "e {l} {e} {} {} {} {total}\n",
                192 + gu_r as u32,
                192 + d_r as u32,
                192 + up_r as u32,
            ));
        }
        layout_txt.push_str(&format!("{l} 212 212 {layer_off} {max_blob} 212\n"));
        layout_txt.push_str(&elines);
    }
    let meta = serde_json::json!({
        "arch": "deepseek41",
        "name": "Synthetic v8 Variable-Stride Staging Test",
        "gguf_kv": gguf_kv,
        "tensors": tensors_meta,
    });
    write_basalt_v2(
        &pack_path,
        &[
            ("meta", serde_json::to_vec(&meta).unwrap()),
            ("gguf", gguf_sec),
            ("experts", experts_sec),
            ("experts.layout", layout_txt.into_bytes()),
        ],
    );

    let pack_unstaged = basalt::Pack::open(&pack_path).unwrap();
    assert_eq!(pack_unstaged.expert_count(), sh_v8.experts);
    assert!(!pack_unstaged.has_nvfp4_experts());

    let mut pack_staged = basalt::Pack::open(&pack_path).unwrap();
    let staged_bytes = pack_staged.stage_experts_in_ram().unwrap();
    let inflated_bytes = pack_staged.max_expert_blob_bytes() * sh_v8.layers * sh_v8.experts;
    assert!(
        staged_bytes < inflated_bytes,
        "staged_bytes ({staged_bytes}) must stay tightly packed below inflated max_blob*L*E ({inflated_bytes})"
    );

    models::install_global();
    let cfg_v8 = pack_unstaged.config().unwrap();
    let make_info = |c: &engine_core::EngineConfig| gguf::GgufModelInfo {
        path: pack_path.clone(),
        shard_paths: vec![pack_path.clone()],
        arch: "deepseek41".to_string(),
        config: c.clone(),
        tokenizer: gguf::TokenizerMeta::default(),
        weights: std::collections::HashMap::new(),
        num_expert_tensors_split: 0,
    };
    let v8_prompt: Vec<u32> = (3..17).collect();

    let cpu_u = verify::cpu_backend();
    pack_unstaged.load_weights(cpu_u.as_ref()).unwrap();
    let loaded_u = verify::LoadedModel {
        info: make_info(&cfg_v8),
        model: engine_core::registry::build_global(&cfg_v8, "").unwrap(),
        backend: cpu_u,
        num_weights: 0,
    };
    let logits_u = verify::low_latency_logits(&loaded_u, &v8_prompt, 3, |c| {
        c.scheduler.num_kv_blocks = 128;
    })
    .unwrap();

    let cpu_s = verify::cpu_backend();
    pack_staged.load_weights(cpu_s.as_ref()).unwrap();
    let loaded_s = verify::LoadedModel {
        info: make_info(&cfg_v8),
        model: engine_core::registry::build_global(&cfg_v8, "").unwrap(),
        backend: cpu_s,
        num_weights: 0,
    };
    let logits_s = verify::low_latency_logits(&loaded_s, &v8_prompt, 3, |c| {
        c.scheduler.num_kv_blocks = 128;
    })
    .unwrap();
    let diff_stage = verify::compare_logits(&logits_u, &logits_s);
    eprintln!(
        "basalt v8 stage_experts_in_ram cpu parity: max={:.3e} mm={} (staged={}B < inflated={}B)",
        diff_stage.max_abs, diff_stage.argmax_mismatches, staged_bytes, inflated_bytes
    );
    assert_eq!(
        diff_stage.max_abs, 0.0,
        "staged vs unstaged must be bit-identical"
    );

    // CUDA: compare staged CPU-STQ-miss (`cpu_experts: true`) vs GPU-STQ-miss (`cpu_experts: false`)
    #[cfg(feature = "cuda")]
    {
        let run_cuda_v8 = |cpu_experts: bool| -> Option<Vec<Vec<f32>>> {
            let be = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                packed: true,
                host_experts: true,
                cpu_experts,
                stq_cpu_misses: cpu_experts,
                ..Default::default()
            })
            .ok()?;
            let arc = std::sync::Arc::new(be);
            pack_staged.load_weights(arc.as_ref()).unwrap();
            let sb = pack_staged.max_expert_blob_bytes();
            arc.init_expert_tier(sb, Some(2), 64 << 20).unwrap();
            let loaded = verify::LoadedModel {
                info: make_info(&cfg_v8),
                model: engine_core::registry::build_global(&cfg_v8, "").unwrap(),
                backend: arc,
                num_weights: 0,
            };
            Some(
                verify::low_latency_logits(&loaded, &v8_prompt, 3, |c| {
                    c.scheduler.num_kv_blocks = 128;
                })
                .unwrap(),
            )
        };
        if let (Some(g_cpu_miss), Some(g_gpu_miss)) = (run_cuda_v8(true), run_cuda_v8(false)) {
            let d_miss = verify::compare_logits(&g_cpu_miss, &g_gpu_miss);
            let d_ref = verify::compare_logits(&logits_u, &g_cpu_miss);
            eprintln!(
                "basalt v8 cuda cpu-miss vs gpu-miss: max={:.3e} mm={} | vs cpu ref: max={:.3e} mm={}",
                d_miss.max_abs, d_miss.argmax_mismatches, d_ref.max_abs, d_ref.argmax_mismatches
            );
            assert!(
                d_miss.passes(1e-4),
                "STQ cpu-miss vs gpu-miss: {:?}",
                d_miss
            );
            assert!(d_ref.passes(1e-3), "STQ staged cuda vs cpu: {:?}", d_ref);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies DeepSeek-V4.1 checkpoint-native FP4/FP8 KV cache (`KvDtype::Fp4`:
/// MXFP8 SWA-ring window + NVFP4 compressed KV + MXFP4 indexer keys & queries),
/// compact `block_size / ratio` `.comp` packing, 16-row per-sequence `comp_pending`,
/// and `HighThroughputEngine` `RadixCache` + SWA snapshot restoration.
#[test]
fn deepseek41_fp4_kv_and_swa_ring_parity() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "cuda")]
    use engine_core::{ComputeBackend, KvDtype, SamplingParams, SequenceRequest};
    #[cfg(feature = "cuda")]
    use engines::HighThroughputEngine;

    let sh = DeepSeek41Shape::default(); // head_dim=32, idx_dim=32, window=8, ratios=[0,2,2,1,1,1]
    let dir = std::env::temp_dir().join(format!("dsv41fp4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("fp4.gguf");
    write_deepseek41(&gguf_path, &sh, QuantType::F32, 777).unwrap();

    // 1. Bit-exact `kv_write_rows` -> `kv_read_rows` roundtrip parity (CPU vs CUDA)
    #[cfg(feature = "cuda")]
    if let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        ..Default::default()
    }) {
        let cuda_loaded = verify::load_model(&gguf_path, std::sync::Arc::new(cuda_be)).unwrap();
        let cpu_loaded = verify::load_model(&gguf_path, verify::cpu_backend()).unwrap();
        let cpu = &cpu_loaded.backend;
        let gpu = &cuda_loaded.backend;
        cpu.set_kv_cache_dtype(KvDtype::Fp4).unwrap();
        gpu.set_kv_cache_dtype(KvDtype::Fp4).unwrap();

        // 1a. MXFP8 raw window rows (`blk.0.attn`, width 32)
        cpu.allocate_kv_cache("blk.0.attn", 4, 16, 1, 32).unwrap();
        gpu.allocate_kv_cache("blk.0.attn", 4, 16, 1, 32).unwrap();
        let raw_vals: Vec<f32> = (0..4 * 32)
            .map(|i| {
                if i / 32 == 2 {
                    0.0
                } else {
                    ((i as f32) * 0.317 - 17.5) * 0.43
                }
            })
            .collect();
        let slots = [0i32, 5, 19, 31];
        let h_cpu = cpu.host_tensor(4, 32, raw_vals.clone()).unwrap();
        let h_gpu = gpu.host_tensor(4, 32, raw_vals).unwrap();
        cpu.kv_write_rows("blk.0.attn", &h_cpu, &slots).unwrap();
        gpu.kv_write_rows("blk.0.attn", &h_gpu, &slots).unwrap();
        let r_cpu = cpu
            .get_floats(&cpu.kv_read_rows("blk.0.attn", &slots).unwrap())
            .unwrap();
        let r_gpu = gpu
            .get_floats(&gpu.kv_read_rows("blk.0.attn", &slots).unwrap())
            .unwrap();
        let max_mxfp8 = r_cpu
            .iter()
            .zip(&r_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_mxfp8, 0.0,
            "MXFP8 kv_write/kv_read CUDA vs CPU must be bit-exact"
        );

        // 1b. NVFP4+MXFP4 compressed rows (`blk.1.comp`, d_h=32, d_idx=32, comp_bs=8)
        cpu.allocate_dsv41_comp_cache("blk.1.comp", 4, 8, 32, 32)
            .unwrap();
        gpu.allocate_dsv41_comp_cache("blk.1.comp", 4, 8, 32, 32)
            .unwrap();
        let comp_vals: Vec<f32> = (0..4 * 64)
            .map(|i| {
                if i / 64 == 1 {
                    0.0
                } else {
                    ((i as f32) * 0.213 - 21.1) * 0.27
                }
            })
            .collect();
        let cslots = [0i32, 3, 11, 27];
        let hc_cpu = cpu.host_tensor(4, 64, comp_vals.clone()).unwrap();
        let hc_gpu = gpu.host_tensor(4, 64, comp_vals).unwrap();
        cpu.kv_write_rows("blk.1.comp", &hc_cpu, &cslots).unwrap();
        gpu.kv_write_rows("blk.1.comp", &hc_gpu, &cslots).unwrap();
        let rc_cpu = cpu
            .get_floats(&cpu.kv_read_rows("blk.1.comp", &cslots).unwrap())
            .unwrap();
        let rc_gpu = gpu
            .get_floats(&gpu.kv_read_rows("blk.1.comp", &cslots).unwrap())
            .unwrap();
        let max_fp4 = rc_cpu
            .iter()
            .zip(&rc_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_fp4, 0.0,
            "NVFP4+MXFP4 kv_write/kv_read CUDA vs CPU must be bit-exact"
        );
    }

    // 2. End-to-end `LowLatencyEngine` + `HighThroughputEngine` `KvDtype::Fp4` parity
    //    (31-token prompt > 3.8x window=8 -> exercises SWA ring wrap-around + RadixCache snapshots!)
    let shared_prefix: Vec<u32> = (3..19).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend(20..35);
    let mut prompt_b = shared_prefix.clone();
    prompt_b.extend(35..50);
    let steps = 3;

    let cpu = verify::load_model(&gguf_path, verify::cpu_backend()).unwrap();
    let cpu_fp4_a = verify::low_latency_logits(&cpu, &prompt_a, steps, |c| {
        c.kv_cache_dtype = "fp4".to_string();
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.block_size = 16;
    })
    .unwrap();
    let cpu_fp4_b = verify::low_latency_logits(&cpu, &prompt_b, steps, |c| {
        c.kv_cache_dtype = "fp4".to_string();
        c.scheduler.num_kv_blocks = 256;
        c.scheduler.block_size = 16;
    })
    .unwrap();
    assert!(cpu_fp4_a.iter().flatten().all(|v| v.is_finite()));
    assert!(cpu_fp4_b.iter().flatten().all(|v| v.is_finite()));

    #[cfg(feature = "cuda")]
    if let Ok(cuda_be) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        ..Default::default()
    }) {
        let cuda_loaded = verify::load_model(&gguf_path, std::sync::Arc::new(cuda_be)).unwrap();
        let gpu_fp4_a = verify::low_latency_logits(&cuda_loaded, &prompt_a, steps, |c| {
            c.kv_cache_dtype = "fp4".to_string();
            c.scheduler.num_kv_blocks = 256;
            c.scheduler.block_size = 16;
        })
        .unwrap();
        assert!(
            cuda_loaded.backend.has_swa_ring(),
            "deepseek41 on CUDA must activate compact SWA ring on blk.0..L.attn"
        );
        let d_ll = verify::compare_logits(&cpu_fp4_a, &gpu_fp4_a);
        eprintln!(
            "fp4 kv low_latency cuda-vs-cpu (swa_ring=true): max={:.3e} mean={:.3e} mm={}",
            d_ll.max_abs, d_ll.mean_abs, d_ll.argmax_mismatches
        );
        assert!(
            d_ll.passes(5e-3),
            "fp4 kv low_latency cuda-vs-cpu: {:?}",
            d_ll
        );

        // HighThroughputEngine RadixCache + SWA snapshot reuse under KvDtype::Fp4
        let cuda_ht_be = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
            packed: true,
            ..Default::default()
        })
        .unwrap();
        let cuda_ht = verify::load_model(&gguf_path, std::sync::Arc::new(cuda_ht_be)).unwrap();
        let mut cfg = cuda_ht.info.config.clone();
        cfg.kv_cache_dtype = "fp4".to_string();
        cfg.scheduler.num_kv_blocks = 256;
        cfg.scheduler.block_size = 16;
        cfg.scheduler.per_request_chunk_cap = 5;
        cfg.scheduler.max_prefill_tokens = 7;
        cfg.scheduler.max_num_batched_tokens = 10;
        let mut engine = HighThroughputEngine::new(
            cfg,
            std::sync::Arc::clone(&cuda_ht.model),
            std::sync::Arc::clone(&cuda_ht.backend),
        )
        .unwrap();
        assert!(engine.has_swa_ring());

        let run_one = |eng: &mut HighThroughputEngine,
                       be: &std::sync::Arc<dyn ComputeBackend>,
                       req_id: u64,
                       prompt: &[u32]|
         -> Vec<Vec<f32>> {
            let req = SequenceRequest::new(req_id, prompt.to_vec())
                .with_sampling(SamplingParams::greedy(steps));
            eng.enqueue(req).unwrap();
            let mut got = Vec::new();
            for _ in 0..200 {
                if got.len() >= steps {
                    break;
                }
                let Some(ticket) = eng.submit_step().unwrap() else {
                    break;
                };
                let rows = eng.last_logits_rows.clone();
                let outs = eng.collect_step(ticket).unwrap();
                let logits = eng.last_logits.clone().unwrap();
                for (r, &id) in rows.iter().enumerate() {
                    if id == req_id
                        && outs.iter().any(|o| {
                            matches!(
                                o,
                                scheduler::StepOutput::Token { request_id, .. }
                                    | scheduler::StepOutput::Finished { request_id, .. }
                                if *request_id == req_id
                            )
                        })
                    {
                        got.push(verify::logits_row(be, &logits, r).unwrap());
                    }
                }
            }
            assert_eq!(got.len(), steps);
            got
        };

        let ht_a1 = run_one(&mut engine, &cuda_ht.backend, 1, &prompt_a);
        let ht_b = run_one(&mut engine, &cuda_ht.backend, 2, &prompt_b);
        let ht_a2 = run_one(&mut engine, &cuda_ht.backend, 3, &prompt_a);
        assert!(
            engine.scheduler().metrics.cache_hit_tokens >= 16,
            "expected RadixCache + SWA snapshot prefix cache hit >= 16 tokens, got {}",
            engine.scheduler().metrics.cache_hit_tokens
        );
        let da1 = verify::compare_logits(&cpu_fp4_a, &ht_a1);
        let db = verify::compare_logits(&cpu_fp4_b, &ht_b);
        let da2 = verify::compare_logits(&cpu_fp4_a, &ht_a2);
        eprintln!(
            "fp4 kv radix+swa_ring cuda: hits={} A1 max={:.3e} mm={}, B max={:.3e} mm={}, A2 max={:.3e} mm={}",
            engine.scheduler().metrics.cache_hit_tokens,
            da1.max_abs, da1.argmax_mismatches,
            db.max_abs, db.argmax_mismatches,
            da2.max_abs, da2.argmax_mismatches
        );
        assert!(da1.passes(5e-3), "fp4 kv radix A1: {:?}", da1);
        assert!(db.passes(5e-3), "fp4 kv radix B: {:?}", db);
        assert!(da2.passes(5e-3), "fp4 kv radix A2: {:?}", da2);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn build_synthetic_dspark_gguf(sh: &DeepSeek41Shape, seed: u64) -> Vec<u8> {
    use gguf::{GgmlType, GgufValue, GgufWriter};
    use verify::synthetic::Rng;

    let mut rng = Rng::new(seed);
    let mut w = GgufWriter::new();
    let stages = 3usize;
    let markov_rank = 32usize;
    let n_exp = 4usize;
    let used = 2usize;
    let d_g = (sh.heads / sh.o_groups) * sh.head_dim;
    let m_hc = (2 + sh.hc) * sh.hc;
    let mask_id = (sh.vocab - 1) as u32;

    w.add_str("general.architecture", "dflash");
    w.add_u32("dflash.block_count", stages as u32);
    w.add_u32("dflash.embedding_length", sh.n as u32);
    w.add_u32("dflash.feed_forward_length", sh.expert_ffn as u32);
    w.add_u32("dflash.attention.head_count", sh.heads as u32);
    w.add_u32("dflash.attention.head_count_kv", 1);
    w.add_u32("dflash.attention.key_length", sh.head_dim as u32);
    w.add_u32("dflash.attention.value_length", sh.head_dim as u32);
    w.add_u32("dflash.rope.dimension_count", sh.rope as u32);
    w.add_f32("dflash.rope.freq_base", 10000.0);
    w.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-20);
    w.add_u32("dflash.attention.q_lora_rank", sh.q_lora as u32);
    w.add_u32("dflash.attention.sliding_window", sh.window as u32);
    w.add_u32("dflash.attention.output_group_count", sh.o_groups as u32);
    w.add_u32("dflash.attention.output_lora_rank", sh.o_lora as u32);
    w.add_metadata(
        "dflash.attention.compress_ratios",
        GgufValue::Array(vec![GgufValue::U32(0); stages]),
    );
    w.add_u32("dflash.hyper_connection.count", sh.hc as u32);
    w.add_u32(
        "dflash.hyper_connection.sinkhorn_iterations",
        sh.sinkhorn_iters as u32,
    );
    w.add_f32("dflash.hyper_connection.epsilon", 1e-6);
    w.add_metadata("dflash.hyper_connection.single_pass", GgufValue::Bool(true));
    w.add_u32("dflash.expert_count", n_exp as u32);
    w.add_u32("dflash.expert_used_count", used as u32);
    w.add_u32("dflash.expert_feed_forward_length", sh.expert_ffn as u32);
    w.add_u32("dflash.expert_shared_count", 1);
    w.add_f32("dflash.expert_weights_scale", 1.5);
    w.add_metadata("dflash.expert_weights_norm", GgufValue::Bool(true));
    w.add_u32("dflash.expert_gating_func", 4);
    w.add_metadata(
        "dflash.swiglu_clamp_exp",
        GgufValue::Array(vec![GgufValue::F32(10.0); stages]),
    );
    w.add_metadata(
        "dflash.swiglu_clamp_shexp",
        GgufValue::Array(vec![GgufValue::F32(10.0); stages]),
    );
    w.add_u32("dflash.block_size", 5);
    w.add_metadata(
        "dflash.target_layers",
        GgufValue::Array(
            (sh.layers - 3..sh.layers)
                .map(|l| GgufValue::U32(l as u32))
                .collect(),
        ),
    );
    w.add_metadata("dflash.sample_from_anchor", GgufValue::Bool(true));
    w.add_metadata("dflash.has_confidence_head", GgufValue::Bool(true));
    w.add_u32("tokenizer.ggml.mask_token_id", mask_id);

    let add_f32 = |w: &mut GgufWriter, name: &str, dims: Vec<u64>, vals: &[f32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.add_tensor(name, dims, GgmlType::F32, bytes);
    };
    let add_q = |w: &mut GgufWriter,
                 rng: &mut Rng,
                 name: &str,
                 dims: Vec<u64>,
                 qt: QuantType,
                 fan_in: f32| {
        let n: usize = dims.iter().product::<u64>() as usize;
        let vals: Vec<f32> = (0..n).map(|_| rng.normal() / fan_in.sqrt()).collect();
        let (ty, data) = match qt {
            QuantType::Q8_0 => (
                GgmlType::Q8_0,
                gguf::writer::quantize_matrix(&vals, QuantType::Q8_0).unwrap(),
            ),
            QuantType::Mxfp4 => (
                GgmlType::Mxfp4,
                gguf::writer::quantize_matrix(&vals, QuantType::Mxfp4).unwrap(),
            ),
            _ => (
                GgmlType::F32,
                vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        };
        w.add_tensor(name, dims, ty, data);
    };

    // Global tensors (note 1-D F32 `conf_proj.weight` matching Xylolabs pack!)
    let conf_v: Vec<f32> = (0..sh.n + markov_rank)
        .map(|_| rng.normal() * 0.05)
        .collect();
    add_f32(
        &mut w,
        "conf_proj.weight",
        vec![(sh.n + markov_rank) as u64],
        &conf_v,
    );
    add_f32(
        &mut w,
        "enc.output_norm.weight",
        vec![sh.n as u64],
        &vec![1.0f32; sh.n],
    );
    add_f32(
        &mut w,
        "output_norm.weight",
        vec![sh.n as u64],
        &vec![1.0f32; sh.n],
    );
    add_q(
        &mut w,
        &mut rng,
        "fc.weight",
        vec![(3 * sh.n) as u64, sh.n as u64],
        QuantType::Q8_0,
        (3 * sh.n) as f32,
    );
    add_q(
        &mut w,
        &mut rng,
        "markov_w1.weight",
        vec![markov_rank as u64, sh.vocab as u64],
        QuantType::Q8_0,
        markov_rank as f32,
    );
    add_q(
        &mut w,
        &mut rng,
        "markov_w2.weight",
        vec![markov_rank as u64, sh.vocab as u64],
        QuantType::Q8_0,
        markov_rank as f32,
    );

    for s in 0..stages {
        let p = |tail: &str| format!("blk.{s}.{tail}");
        add_f32(
            &mut w,
            &p("attn_norm.weight"),
            vec![sh.n as u64],
            &vec![1.0f32; sh.n],
        );
        add_f32(
            &mut w,
            &p("attn_q_a_norm.weight"),
            vec![sh.q_lora as u64],
            &vec![1.0f32; sh.q_lora],
        );
        add_f32(
            &mut w,
            &p("attn_kv_a_norm.weight"),
            vec![sh.head_dim as u64],
            &vec![1.0f32; sh.head_dim],
        );
        add_f32(
            &mut w,
            &p("ffn_norm.weight"),
            vec![sh.n as u64],
            &vec![1.0f32; sh.n],
        );
        let sinks: Vec<f32> = (0..sh.heads).map(|_| -1.5 + rng.normal() * 0.2).collect();
        add_f32(
            &mut w,
            &p("attn_sinks.weight"),
            vec![sh.heads as u64],
            &sinks,
        );
        let bias: Vec<f32> = (0..n_exp).map(|_| rng.normal() * 0.1).collect();
        add_f32(&mut w, &p("exp_probs_b.bias"), vec![n_exp as u64], &bias);
        let base_a: Vec<f32> = (0..m_hc).map(|_| rng.normal() * 0.1).collect();
        let base_f: Vec<f32> = (0..m_hc).map(|_| rng.normal() * 0.1).collect();
        add_f32(
            &mut w,
            &p("hc_attn_base.weight"),
            vec![m_hc as u64],
            &base_a,
        );
        add_f32(&mut w, &p("hc_ffn_base.weight"), vec![m_hc as u64], &base_f);
        add_f32(
            &mut w,
            &p("hc_attn_scale.weight"),
            vec![3],
            &[0.1, 0.1, 0.1],
        );
        add_f32(&mut w, &p("hc_ffn_scale.weight"), vec![3], &[0.1, 0.1, 0.1]);

        // Q8_0 mHC fn weights (matching Xylolabs STQ-2.7bpw.basalt!)
        add_q(
            &mut w,
            &mut rng,
            &p("hc_attn_fn.weight"),
            vec![(sh.hc * sh.n) as u64, m_hc as u64],
            QuantType::Q8_0,
            (sh.hc * sh.n) as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("hc_ffn_fn.weight"),
            vec![(sh.hc * sh.n) as u64, m_hc as u64],
            QuantType::Q8_0,
            (sh.hc * sh.n) as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("attn_q_a.weight"),
            vec![sh.n as u64, sh.q_lora as u64],
            QuantType::Q8_0,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("attn_q_b.weight"),
            vec![sh.q_lora as u64, (sh.heads * sh.head_dim) as u64],
            QuantType::Q8_0,
            sh.q_lora as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("attn_kv.weight"),
            vec![sh.n as u64, sh.head_dim as u64],
            QuantType::Q8_0,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("attn_output_a.weight"),
            vec![d_g as u64, (sh.o_groups * sh.o_lora) as u64],
            QuantType::Q8_0,
            d_g as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("attn_output_b.weight"),
            vec![(sh.o_groups * sh.o_lora) as u64, sh.n as u64],
            QuantType::Q8_0,
            (sh.o_groups * sh.o_lora) as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_gate_inp.weight"),
            vec![sh.n as u64, n_exp as u64],
            QuantType::F32,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_gate_shexp.weight"),
            vec![sh.n as u64, sh.expert_ffn as u64],
            QuantType::Q8_0,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_up_shexp.weight"),
            vec![sh.n as u64, sh.expert_ffn as u64],
            QuantType::Q8_0,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_down_shexp.weight"),
            vec![sh.expert_ffn as u64, sh.n as u64],
            QuantType::Q8_0,
            sh.expert_ffn as f32,
        );
        // MXFP4 3-D routed experts (to exercise `draft_experts = 2` pruning + MXFP4 MoE)
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_gate_exps.weight"),
            vec![sh.n as u64, sh.expert_ffn as u64, n_exp as u64],
            QuantType::Mxfp4,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_up_exps.weight"),
            vec![sh.n as u64, sh.expert_ffn as u64, n_exp as u64],
            QuantType::Mxfp4,
            sh.n as f32,
        );
        add_q(
            &mut w,
            &mut rng,
            &p("ffn_down_exps.weight"),
            vec![sh.expert_ffn as u64, sh.n as u64, n_exp as u64],
            QuantType::Mxfp4,
            sh.expert_ffn as f32,
        );
    }

    w.to_bytes()
}

#[test]
fn deepseek41_dspark_and_suffix_speculative_parity() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::{ComputeBackend, SamplingParams, SequenceRequest};
    use engines::HighThroughputEngine;

    models::install_global();
    let dir = std::env::temp_dir().join(format!("dsv41-dspark-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("target.gguf");

    let sh = DeepSeek41Shape {
        layers: 4,
        n: 64,
        hc: 4,
        sinkhorn_iters: 20,
        heads: 4,
        head_dim: 32,
        rope: 8,
        q_lora: 32,
        o_groups: 2,
        o_lora: 32,
        window: 16,
        idx_heads: 4,
        idx_dim: 32,
        top_k: 6,
        cand_block_size: 4,
        cand_top_k_blocks: 3,
        experts: 4,
        used: 2,
        expert_ffn: 32,
        vocab: 128,
        engram_layers: vec![1],
        compress_ratios: vec![0, 2, 1, 1],
        kv_source_layers: vec![1, 2],
        idx_source_layers: vec![1, 2],
        cand_source_layer: None,
    };
    write_deepseek41(&gguf_path, &sh, QuantType::Q8_0, 777).unwrap();

    let dspark_bytes = build_synthetic_dspark_gguf(&sh, 909);
    let dspark_gf = gguf::GgufFile::from_bytes("dspark/gguf", dspark_bytes.clone().into()).unwrap();
    let dspark_cfg = gguf::dspark::read_dspark_config(&dspark_gf).unwrap();
    assert_eq!(dspark_cfg.num_stages, 3);
    assert_eq!(dspark_cfg.target_layers, vec![1, 2, 3]);
    assert_eq!(dspark_cfg.markov_rank, 32);
    assert_eq!(dspark_cfg.max_draft_tokens(), 5);

    let run_greedy_seq =
        |eng: &mut HighThroughputEngine, req_id: u64, prompt: &[u32], steps: usize| -> Vec<u32> {
            let req = SequenceRequest::new(req_id, prompt.to_vec())
                .with_sampling(SamplingParams::greedy(steps));
            eng.enqueue(req).unwrap();
            let mut out_toks = Vec::new();
            for _ in 0..400 {
                if out_toks.len() >= steps {
                    break;
                }
                let Some(ticket) = eng.submit_step().unwrap() else {
                    break;
                };
                let outs = eng.collect_step(ticket).unwrap();
                for o in outs {
                    match o {
                        scheduler::StepOutput::Token { request_id, token }
                            if request_id == req_id =>
                        {
                            out_toks.push(token)
                        }
                        scheduler::StepOutput::Finished {
                            request_id,
                            token: Some(t),
                            ..
                        } if request_id == req_id => out_toks.push(t),
                        _ => {}
                    }
                }
            }
            assert_eq!(out_toks.len(), steps);
            out_toks
        };

    // Helper to load target + optional DSpark (with `draft_experts = 2` pruning!) onto any backend
    let load_pair = |be: std::sync::Arc<dyn ComputeBackend>, with_dspark: bool| {
        let loader = gguf::GgufLoader::new(&gguf_path);
        let info = loader.inspect().unwrap();
        let mut cfg = info.config.clone();
        cfg.kv_cache_dtype = "fp4".to_string();
        cfg.scheduler.context_len = 2048;
        cfg.scheduler.num_kv_blocks = 128;
        cfg.scheduler.block_size = 16;
        cfg.scheduler.per_request_chunk_cap = 5;
        cfg.scheduler.max_prefill_tokens = 8;
        cfg.scheduler.max_num_batched_tokens = 12;
        if with_dspark {
            cfg.model.deepseek41.as_mut().unwrap().dspark = Some(dspark_cfg.clone());
        }
        let model = engine_core::registry::build_global(&cfg, "").unwrap();
        loader.load(&info, be.as_ref()).unwrap();
        if with_dspark {
            let gf =
                gguf::GgufFile::from_bytes("dspark/gguf", dspark_bytes.clone().into()).unwrap();
            let (nt, nb) =
                gguf::dspark::load_dspark_weights(&gf, &dspark_cfg, be.as_ref(), 2, None).unwrap();
            assert!(nt > 0 && nb > 0);
            // Pruned experts (2, 3) must NOT be uploaded; kept experts (0, 1) must be present.
            assert!(be.has_weight("dspark.blk.0.experts.0.gate"));
            assert!(be.has_weight("dspark.blk.0.experts.1.gate"));
            assert!(!be.has_weight("dspark.blk.0.experts.2.gate"));
            assert!(!be.has_weight("dspark.blk.0.experts.3.gate"));
        }
        (cfg, model)
    };

    // Prompts sharing a 20-token prefix (triggers RadixCache + SWA + DSpark snapshot restore).
    let shared_prefix: Vec<u32> = vec![
        5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    ];
    let mut prompt_1 = shared_prefix.clone();
    prompt_1.extend_from_slice(&[12, 13, 14, 15, 16]);
    let mut prompt_2 = shared_prefix.clone();
    prompt_2.extend_from_slice(&[21, 22, 23, 24]);

    let steps = 28usize;

    // 1) CPU baseline (`spec_k = 0`) vs CPU DSpark (`spec_k = 5`) lossless greedy parity
    let cpu_base_be = verify::cpu_backend();
    let (cfg_b, model_b) = load_pair(std::sync::Arc::clone(&cpu_base_be), false);
    let mut eng_cpu_base = HighThroughputEngine::new(cfg_b, model_b, cpu_base_be).unwrap();
    let ref_cpu_1 = run_greedy_seq(&mut eng_cpu_base, 1, &prompt_1, steps);
    let ref_cpu_2 = run_greedy_seq(&mut eng_cpu_base, 2, &prompt_2, steps);

    let cpu_dsp_be = verify::cpu_backend();
    let (cfg_d, model_d) = load_pair(std::sync::Arc::clone(&cpu_dsp_be), true);
    assert!(model_d.supports_dfly2(cpu_dsp_be.as_ref()));
    let mut eng_cpu_dsp = HighThroughputEngine::new(
        cfg_d,
        std::sync::Arc::clone(&model_d),
        std::sync::Arc::clone(&cpu_dsp_be),
    )
    .unwrap()
    .with_spec_k(5);
    let got_cpu_1 = run_greedy_seq(&mut eng_cpu_dsp, 10, &prompt_1, steps);
    let got_cpu_2 = run_greedy_seq(&mut eng_cpu_dsp, 11, &prompt_2, steps);
    assert_eq!(
        got_cpu_1, ref_cpu_1,
        "CPU DSpark spec_k=5 must match spec_k=0 on prompt 1"
    );
    assert_eq!(
        got_cpu_2, ref_cpu_2,
        "CPU DSpark spec_k=5 must match spec_k=0 on prompt 2"
    );
    assert!(
        eng_cpu_dsp.spec_metrics().drafted > 0,
        "CPU DSpark must actively propose drafts"
    );

    // Capture direct CPU `propose_dspark` outputs at a deterministic anchor after prefill
    let cpu_prop_be = verify::cpu_backend();
    let (cfg_pc, model_pc) = load_pair(std::sync::Arc::clone(&cpu_prop_be), true);
    let mut eng_pc = HighThroughputEngine::new(
        cfg_pc,
        std::sync::Arc::clone(&model_pc),
        std::sync::Arc::clone(&cpu_prop_be),
    )
    .unwrap();
    let _ = run_greedy_seq(&mut eng_pc, 42, &prompt_1, 1);
    let dummy_h_cpu = cpu_prop_be
        .host_tensor(1, sh.n, vec![0.0f32; sh.n])
        .unwrap();
    let prop_cpu = model_pc
        .draft_block_device(
            cpu_prop_be.as_ref(),
            &[42],
            &[prompt_1[prompt_1.len() - 1]],
            &[prompt_1.len() as u32],
            &dummy_h_cpu,
            &[prompt_1.len() as i32],
            &[],
            0,
            16,
            &[],
            &[],
            5,
            0.0,
            None,
        )
        .unwrap();
    assert_eq!(prop_cpu.tokens[0].len(), 5);
    assert_eq!(prop_cpu.confidences[0].len(), 5);

    // 2) Standalone 0-VRAM SuffixDrafter fallback (no DSpark weights loaded!)
    // Cover every possible trigram `(a, b, v)` for `v in 0..sh.vocab` followed by
    // deterministic continuation tokens, then end with `[..., a, b]` so WHATEVER
    // first token `g0` greedy prefill emits, `(a, b, g0)` is 100% guaranteed to
    // trigger a suffix draft on decode step 1 while verifying exact greedy parity!
    let (a, b) = (17u32, 23u32);
    let mut sfx_hit_prompt: Vec<u32> = Vec::with_capacity(sh.vocab * 3 + 4);
    for v in 0..sh.vocab {
        sfx_hit_prompt.push(a);
        sfx_hit_prompt.push(b);
        sfx_hit_prompt.push(v as u32);
    }
    sfx_hit_prompt.extend_from_slice(&[5, 9, a, b]);

    let cpu_sfx_ref2_be = verify::cpu_backend();
    let (mut cfg_sr2, model_sr2) = load_pair(std::sync::Arc::clone(&cpu_sfx_ref2_be), false);
    cfg_sr2.scheduler.per_request_chunk_cap = 128;
    cfg_sr2.scheduler.max_prefill_tokens = 128;
    cfg_sr2.scheduler.max_num_batched_tokens = 256;
    let mut eng_sfx_ref2 = HighThroughputEngine::new(cfg_sr2, model_sr2, cpu_sfx_ref2_be).unwrap();
    let ref_sfx_hit = run_greedy_seq(&mut eng_sfx_ref2, 51, &sfx_hit_prompt, 20);

    let cpu_sfx_be = verify::cpu_backend();
    let (mut cfg_sx, model_sx) = load_pair(std::sync::Arc::clone(&cpu_sfx_be), false);
    cfg_sx.scheduler.per_request_chunk_cap = 128;
    cfg_sx.scheduler.max_prefill_tokens = 128;
    cfg_sx.scheduler.max_num_batched_tokens = 256;
    assert!(!model_sx.supports_dfly2(cpu_sfx_be.as_ref()));
    let mut eng_sfx = HighThroughputEngine::new(cfg_sx, model_sx, cpu_sfx_be)
        .unwrap()
        .with_suffix_draft(true)
        .with_spec_k(4);
    let got_sfx = run_greedy_seq(&mut eng_sfx, 52, &sfx_hit_prompt, 20);
    assert_eq!(
        got_sfx, ref_sfx_hit,
        "Standalone SuffixDrafter must be bit-identical to spec_k=0"
    );
    assert!(
        eng_sfx.spec_metrics().suffix_drafted > 0,
        "Standalone SuffixDrafter must record suffix_drafted > 0 on all-trigram prompt"
    );

    // 3) CUDA parity: direct `propose_dspark` vs CPU, plus full HighThroughputEngine
    //    (chunked prefill + host_experts=true + KvDtype::Fp4 + RadixCache SWA+DSpark snapshot)
    #[cfg(feature = "cuda")]
    if let Ok(cuda_prop_raw) = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
        packed: true,
        host_experts: true,
        ..Default::default()
    }) {
        let cuda_prop_be: std::sync::Arc<dyn ComputeBackend> = std::sync::Arc::new(cuda_prop_raw);
        let (cfg_pg, model_pg) = load_pair(std::sync::Arc::clone(&cuda_prop_be), true);
        let mut eng_pg = HighThroughputEngine::new(
            cfg_pg,
            std::sync::Arc::clone(&model_pg),
            std::sync::Arc::clone(&cuda_prop_be),
        )
        .unwrap();
        let _ = run_greedy_seq(&mut eng_pg, 42, &prompt_1, 1);
        let dummy_h_gpu = cuda_prop_be
            .host_tensor(1, sh.n, vec![0.0f32; sh.n])
            .unwrap();
        let prop_gpu = model_pg
            .draft_block_device(
                cuda_prop_be.as_ref(),
                &[42],
                &[prompt_1[prompt_1.len() - 1]],
                &[prompt_1.len() as u32],
                &dummy_h_gpu,
                &[prompt_1.len() as i32],
                &[],
                0,
                16,
                &[],
                &[],
                5,
                0.0,
                None,
            )
            .unwrap();
        let max_conf_diff = prop_cpu.confidences[0]
            .iter()
            .zip(&prop_gpu.confidences[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "dspark propose CPU vs CUDA: cpu_toks={:?} gpu_toks={:?} max_conf_diff={:.3e}",
            prop_cpu.tokens[0], prop_gpu.tokens[0], max_conf_diff
        );
        assert_eq!(
            prop_gpu.tokens[0], prop_cpu.tokens[0],
            "CUDA DSpark drafted tokens must match CPU reference"
        );
        assert!(
            max_conf_diff < 5e-3,
            "CUDA DSpark confidence diff {max_conf_diff:.3e} >= 5e-3"
        );

        // CUDA HighThroughputEngine: spec_k=0 vs spec_k=5 with RadixCache + SWA + DSpark snapshot
        let cuda_base_be: std::sync::Arc<dyn ComputeBackend> = std::sync::Arc::new(
            backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                packed: true,
                host_experts: true,
                ..Default::default()
            })
            .unwrap(),
        );
        let (cfg_gb, model_gb) = load_pair(std::sync::Arc::clone(&cuda_base_be), false);
        let mut eng_gpu_base = HighThroughputEngine::new(cfg_gb, model_gb, cuda_base_be).unwrap();
        let ref_gpu_1 = run_greedy_seq(&mut eng_gpu_base, 100, &prompt_1, steps);
        let ref_gpu_2 = run_greedy_seq(&mut eng_gpu_base, 101, &prompt_2, steps);

        let cuda_dsp_be: std::sync::Arc<dyn ComputeBackend> = std::sync::Arc::new(
            backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                packed: true,
                host_experts: true,
                ..Default::default()
            })
            .unwrap(),
        );
        let (cfg_gd, model_gd) = load_pair(std::sync::Arc::clone(&cuda_dsp_be), true);
        let mut eng_gpu_dsp = HighThroughputEngine::new(cfg_gd, model_gd, cuda_dsp_be)
            .unwrap()
            .with_spec_k(5);
        assert!(eng_gpu_dsp.has_swa_ring());
        let got_gpu_1 = run_greedy_seq(&mut eng_gpu_dsp, 200, &prompt_1, steps);
        let got_gpu_2 = run_greedy_seq(&mut eng_gpu_dsp, 201, &prompt_2, steps);
        assert_eq!(
            got_gpu_1, ref_gpu_1,
            "CUDA DSpark spec_k=5 must be bit-identical to spec_k=0 on prompt 1"
        );
        assert_eq!(
            got_gpu_2, ref_gpu_2,
            "CUDA DSpark spec_k=5 must be bit-identical to spec_k=0 on prompt 2 (RadixCache + DSpark snapshot hit)"
        );
        assert!(
            eng_gpu_dsp.scheduler().metrics.cache_hit_tokens >= 16,
            "expected RadixCache + SWA/DSpark snapshot hit >= 16 tokens, got {}",
            eng_gpu_dsp.scheduler().metrics.cache_hit_tokens
        );
        assert!(
            eng_gpu_dsp.spec_metrics().drafted > 0,
            "CUDA DSpark must actively propose drafts"
        );
        eprintln!(
            "CUDA DSpark + RadixCache parity PASS: hits={} drafted={} accepted={}",
            eng_gpu_dsp.scheduler().metrics.cache_hit_tokens,
            eng_gpu_dsp.spec_metrics().drafted,
            eng_gpu_dsp.spec_metrics().accepted
        );

        // Stochastic 1-sync GPU-chained DSpark (`temp=1.0, top_p=0.95, top_k=0`) parity vs CPU!
        let stoch_sp = [SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.0,
            min_k: 1,
            seed: Some(12345),
            ..SamplingParams::greedy(5)
        }];
        let stoch_seeds = [101u64, 202, 303, 404, 505];
        let dummy_h_cpu = cpu_prop_be
            .host_tensor(1, sh.n, vec![0.0f32; sh.n])
            .unwrap();
        let prop_s_cpu = model_pc
            .draft_block_stochastic(
                cpu_prop_be.as_ref(),
                &[42],
                &[prompt_1[prompt_1.len() - 1]],
                &[prompt_1.len() as u32],
                &dummy_h_cpu,
                &[prompt_1.len() as i32],
                &[],
                0,
                16,
                &[],
                &[],
                5,
                0.0,
                None,
                Some(&stoch_sp),
                Some(&stoch_seeds),
            )
            .unwrap();
        let prop_s_gpu = model_pg
            .draft_block_stochastic(
                cuda_prop_be.as_ref(),
                &[42],
                &[prompt_1[prompt_1.len() - 1]],
                &[prompt_1.len() as u32],
                &dummy_h_gpu,
                &[prompt_1.len() as i32],
                &[],
                0,
                16,
                &[],
                &[],
                5,
                0.0,
                None,
                Some(&stoch_sp),
                Some(&stoch_seeds),
            )
            .unwrap();
        assert_eq!(prop_s_gpu.tokens[0].len(), prop_s_cpu.tokens[0].len());
        assert_eq!(
            prop_s_gpu.distributions[0].len(),
            prop_s_cpu.distributions[0].len()
        );
        for s in 0..prop_s_cpu.tokens[0].len() {
            let dc = &prop_s_cpu.distributions[0][s];
            let dg = &prop_s_gpu.distributions[0][s];
            assert!(!dg.ids.is_empty() && dg.ids.len() <= engine_core::MAX_DRAFT_SUPP);
            assert!(dg.ids.windows(2).all(|w| w[0] < w[1]));
            let sum_q: f32 = dg.probs.iter().sum();
            assert!((sum_q - 1.0).abs() < 1e-4, "sum_q={sum_q}");
            assert_eq!(
                dg.ids.len(),
                dc.ids.len(),
                "stochastic step {s} support len mismatch: gpu={} cpu={}",
                dg.ids.len(),
                dc.ids.len()
            );
            let max_p_diff = dg
                .probs
                .iter()
                .zip(&dc.probs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_p_diff < 2e-3,
                "stochastic step {s} max_p_diff={max_p_diff:.3e}"
            );
        }
        eprintln!(
            "CUDA DSpark stochastic 1-sync parity PASS: cpu_toks={:?} gpu_toks={:?}",
            prop_s_cpu.tokens[0], prop_s_gpu.tokens[0]
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek41_subchunk_attention_2300_parity() {
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::ComputeBackend;
    use engine_core::ForwardContext;
    models::install_global();
    let dir = std::env::temp_dir().join(format!("dsv41-subchunk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("subchunk.gguf");

    let sh = DeepSeek41Shape {
        layers: 2,
        n: 64,
        hc: 4,
        sinkhorn_iters: 20,
        heads: 2,
        head_dim: 32,
        rope: 8,
        q_lora: 32,
        o_groups: 1,
        o_lora: 32,
        window: 16,
        idx_heads: 2,
        idx_dim: 32,
        top_k: 8,
        cand_block_size: 4,
        cand_top_k_blocks: 4,
        experts: 2,
        used: 1,
        expert_ffn: 32,
        vocab: 64,
        engram_layers: vec![],
        compress_ratios: vec![2, 1],
        kv_source_layers: vec![0, 1],
        idx_source_layers: vec![0, 1],
        cand_source_layer: None,
    };
    write_deepseek41(&gguf_path, &sh, QuantType::F32, 31415).unwrap();
    let total_t = 2300usize;
    let tokens: Vec<u32> = (0..total_t)
        .map(|i| ((i * 7 + 3) % sh.vocab) as u32)
        .collect();
    let slots: Vec<i32> = (0..total_t as i32).collect();
    let positions: Vec<u32> = (0..total_t as u32).collect();
    let tables: Vec<i32> = (0..160).collect();

    let run_once = |be: std::sync::Arc<dyn ComputeBackend>, split: Option<usize>| -> Vec<f32> {
        let loader = gguf::GgufLoader::new(&gguf_path);
        let info = loader.inspect().unwrap();
        let mut cfg = info.config.clone();
        cfg.scheduler.context_len = 4096;
        cfg.scheduler.num_kv_blocks = 160;
        cfg.scheduler.block_size = 16;
        let model = engine_core::registry::build_global(&cfg, "").unwrap();
        loader.load(&info, be.as_ref()).unwrap();
        for l in 0..sh.layers {
            be.allocate_kv_cache(&format!("blk.{l}.attn"), 160, 16, 1, sh.head_dim)
                .unwrap();
        }
        let seq_ids = [1u64];
        let last_logits = if let Some(s) = split {
            let c0 = ForwardContext {
                profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &[0, s as i32],
                slot_mapping: &slots[..s],
                seq_lens: &[s as i32],
                block_tables: &tables,
                max_blocks_per_seq: 160,
                max_seq_len: s,
                block_size: 16,
                backend: be.as_ref(),
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: Some(&[]),
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0; 3],
            };
            let _ = model.forward(&tokens[..s], &positions[..s], &c0).unwrap();
            let c1 = ForwardContext {
                profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &[0, (total_t - s) as i32],
                slot_mapping: &slots[s..],
                seq_lens: &[total_t as i32],
                block_tables: &tables,
                max_blocks_per_seq: 160,
                max_seq_len: total_t,
                block_size: 16,
                backend: be.as_ref(),
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0; 3],
            };
            model.forward(&tokens[s..], &positions[s..], &c1).unwrap()
        } else {
            let c = ForwardContext {
                profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &[0, total_t as i32],
                slot_mapping: &slots,
                seq_lens: &[total_t as i32],
                block_tables: &tables,
                max_blocks_per_seq: 160,
                max_seq_len: total_t,
                block_size: 16,
                backend: be.as_ref(),
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0; 3],
            };
            model.forward(&tokens, &positions, &c).unwrap()
        };
        be.get_floats(&last_logits).unwrap()
    };

    let cpu_single = run_once(verify::cpu_backend(), None);
    let cpu_split = run_once(verify::cpu_backend(), Some(1000));
    let cpu_diff = cpu_single
        .iter()
        .zip(&cpu_split)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("subchunk T=2300 CPU single vs 1000+1300: max={cpu_diff:.3e}");
    assert_eq!(
        cpu_diff, 0.0,
        "CPU sub-chunk attention T=2300 must be bit-identical"
    );

    #[cfg(feature = "cuda")]
    if let (Ok(c1), Ok(c2)) = (
        backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
            packed: true,
            ..Default::default()
        }),
        backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
            packed: true,
            ..Default::default()
        }),
    ) {
        let gpu_single = run_once(std::sync::Arc::new(c1), None);
        let gpu_split = run_once(std::sync::Arc::new(c2), Some(1000));
        let gpu_vs_cpu = gpu_single
            .iter()
            .zip(&cpu_single)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let gpu_diff = gpu_single
            .iter()
            .zip(&gpu_split)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "subchunk T=2300 CUDA single vs 1000+1300: max={gpu_diff:.3e} | gpu vs cpu: max={gpu_vs_cpu:.3e}"
        );
        assert!(gpu_diff < 1e-4, "CUDA sub-chunk diff={gpu_diff:.3e}");
        assert!(gpu_vs_cpu < 1e-3, "CUDA vs CPU diff={gpu_vs_cpu:.3e}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek41_causal_swa_cone_parity() {
    let _env_guard = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "cuda")]
    let _cuda_guard = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }
    impl EnvGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            Self { key, prev }
        }
        fn remove(key: &'static str) -> Self {
            let prev = std::env::var_os(key);
            std::env::remove_var(key);
            Self { key, prev }
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            if let Some(ref v) = self.prev {
                std::env::set_var(self.key, v);
            } else {
                std::env::remove_var(self.key);
            }
        }
    }

    let dir = std::env::temp_dir().join(format!("dsv41-cone-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("cone.gguf");

    // `yl = 3`, `window = 4`, `block_size = 16`, `T = 48`:
    // `tail_anchor = 48 - (4 + 16) = 28`, `cone_span = (6 - 3) * 3 = 9`, `cut = 19 > 0`.
    let sh = DeepSeek41Shape {
        layers: 6,
        n: 64,
        hc: 4,
        sinkhorn_iters: 20,
        heads: 2,
        head_dim: 32,
        rope: 8,
        q_lora: 32,
        o_groups: 1,
        o_lora: 32,
        window: 4,
        idx_heads: 2,
        idx_dim: 32,
        top_k: 4,
        cand_block_size: 2,
        cand_top_k_blocks: 4,
        experts: 4,
        used: 2,
        expert_ffn: 32,
        vocab: 64,
        engram_layers: vec![1],
        compress_ratios: vec![0, 2, 2, 1, 1, 1],
        kv_source_layers: vec![1, 3],
        idx_source_layers: vec![1, 3, 5],
        cand_source_layer: Some(3),
    };
    write_deepseek41(&gguf_path, &sh, QuantType::F32, 20261).unwrap();

    let prompt: Vec<u32> = (0..48).map(|i| ((i * 5 + 3) % sh.vocab) as u32).collect();
    let steps = 4;

    // 1. CPU reference: full forward vs causal SWA cone (`LK_FORCE_PROMPT_SKIP=1`)
    let cpu_loaded = verify::load_model(&gguf_path, verify::cpu_backend()).unwrap();
    let cpu_full = {
        let _g1 = EnvGuard::set("LK_NO_PROMPT_SKIP", "1");
        let _g2 = EnvGuard::remove("LK_FORCE_PROMPT_SKIP");
        verify::low_latency_logits(&cpu_loaded, &prompt, steps, |c| {
            c.scheduler.block_size = 16;
            c.scheduler.num_kv_blocks = 64;
            c.scheduler.context_len = 1024;
        })
        .unwrap()
    };
    let cpu_cone = {
        let _g1 = EnvGuard::remove("LK_NO_PROMPT_SKIP");
        let _g2 = EnvGuard::set("LK_FORCE_PROMPT_SKIP", "1");
        verify::low_latency_logits(&cpu_loaded, &prompt, steps, |c| {
            c.scheduler.block_size = 16;
            c.scheduler.num_kv_blocks = 64;
            c.scheduler.context_len = 1024;
        })
        .unwrap()
    };
    let dc = verify::compare_logits(&cpu_full, &cpu_cone);
    eprintln!(
        "causal_swa_cone CPU T=48 (cut=19, +4 decode): max={:.3e} mean={:.3e} mm={}",
        dc.max_abs, dc.mean_abs, dc.argmax_mismatches
    );
    assert!(dc.passes(1e-6), "CPU causal SWA cone mismatch: {:?}", dc);

    // 2. CUDA HighThroughputEngine (`has_swa_ring() == true`, default cone enabled)
    #[cfg(feature = "cuda")]
    {
        use engine_core::{ComputeBackend, SamplingParams, SequenceRequest};
        use engines::HighThroughputEngine;

        let run_cuda_ht = |disable_skip: bool| -> Vec<Vec<f32>> {
            let _g1 = if disable_skip {
                EnvGuard::set("LK_NO_PROMPT_SKIP", "1")
            } else {
                EnvGuard::remove("LK_NO_PROMPT_SKIP")
            };
            let _g2 = EnvGuard::remove("LK_FORCE_PROMPT_SKIP");
            let cuda_be = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                packed: true,
                ..Default::default()
            })
            .unwrap();
            let loaded = verify::load_model(&gguf_path, std::sync::Arc::new(cuda_be)).unwrap();
            let mut cfg = loaded.info.config.clone();
            cfg.scheduler.block_size = 16;
            cfg.scheduler.num_kv_blocks = 64;
            cfg.scheduler.context_len = 1024;
            cfg.scheduler.max_prefill_tokens = 128;
            cfg.scheduler.per_request_chunk_cap = 128;
            cfg.scheduler.max_num_batched_tokens = 128;
            let mut engine = HighThroughputEngine::new(
                cfg,
                std::sync::Arc::clone(&loaded.model),
                std::sync::Arc::clone(&loaded.backend),
            )
            .unwrap();
            assert!(
                engine.has_swa_ring(),
                "expected SWA ring active on CUDA HighThroughputEngine"
            );
            let req = SequenceRequest::new(1, prompt.clone())
                .with_sampling(SamplingParams::greedy(steps));
            engine.enqueue(req).unwrap();
            let mut got = Vec::new();
            for _ in 0..64 {
                if got.len() >= steps {
                    break;
                }
                let Some(ticket) = engine.submit_step().unwrap() else {
                    break;
                };
                let rows = engine.last_logits_rows.clone();
                let outs = engine.collect_step(ticket).unwrap();
                let logits = engine.last_logits.clone().unwrap();
                for (r, &id) in rows.iter().enumerate() {
                    if id == 1
                        && outs.iter().any(|o| {
                            matches!(
                                o,
                                scheduler::StepOutput::Token { request_id, .. }
                                    | scheduler::StepOutput::Finished { request_id, .. }
                                if *request_id == 1
                            )
                        })
                    {
                        got.push(verify::logits_row(&loaded.backend, &logits, r).unwrap());
                    }
                }
            }
            assert_eq!(got.len(), steps);
            let _ = std::mem::size_of::<&dyn ComputeBackend>();
            got
        };

        let gpu_full = run_cuda_ht(true);
        let gpu_cone = run_cuda_ht(false);
        let dg = verify::compare_logits(&gpu_full, &gpu_cone);
        let dgc = verify::compare_logits(&cpu_full, &gpu_cone);
        eprintln!(
            "causal_swa_cone CUDA T=48 (cut=19, +4 decode): cone-vs-full max={:.3e} mm={} | cone-vs-cpu max={:.3e} mm={}",
            dg.max_abs, dg.argmax_mismatches, dgc.max_abs, dgc.argmax_mismatches
        );
        assert!(dg.passes(1e-4), "CUDA causal SWA cone mismatch: {:?}", dg);
        assert!(
            dgc.passes(1e-3),
            "CUDA causal SWA cone vs CPU mismatch: {:?}",
            dgc
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
