//! DeepSeek-V4.1-Flash (`deepseek41`) numerical verification tests:
//! 1. `deepseek41_matches_llama_cpp` (`#[ignore]`): compares F32, Q8_0, and MXFP4
//!    synthetic 6-layer DeepSeek-V4.1-Flash models against `refs/oracle/llama_logits`.
//! 2. `deepseek41_scheduler_and_cuda_parity`: verifies chunked prefill & batched
//!    multi-sequence decode are bit-identical, and CUDA matches CPU on F32 and MXFP4.

use engine_core::QuantType;
use verify::synthetic_deepseek41::{write_deepseek41, DeepSeek41Shape};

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
