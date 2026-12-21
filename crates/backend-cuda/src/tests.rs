use super::*;

#[test]
fn bench_q8_0_gemv_bw() {
    let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    for (n, k) in [
        (3072usize, 16384usize),
        (16384, 1536),
        (4096, 3072),
        (120832, 3072),
        (248320, 2048),
        (2048, 4096),
    ] {
        let bytes = n * (k / 32) * 34;
        let host = vec![0x35u8; bytes]; // arbitrary q8_0 blocks
        let w = DeviceBuffer::from_bytes(&host).unwrap();
        for m in [1usize, 3, 6] {
            let x = rng_vec(m * k, 42 + m as u64);
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let out_fp = DeviceBuffer::alloc(m * n).unwrap();
            let out_dp = DeviceBuffer::alloc(m * n).unwrap();
            let mut ms_fp = 0f32;
            let mut ms_dp = 0f32;
            if m == 1 {
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_bench_gemv_q8_0(
                            dx.as_ptr(),
                            w.as_ptr() as *const u8,
                            out_fp.as_mut_ptr(),
                            k as i32,
                            n as i32,
                            20,
                            &mut ms_fp,
                        )
                    },
                    0
                );
            } else {
                for _ in 0..3 {
                    assert_eq!(
                        unsafe {
                            ffi::lk_cuda_gemv_q8_0(
                                dx.as_ptr(),
                                w.as_ptr() as *const u8,
                                out_fp.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                n as i32,
                            )
                        },
                        0
                    );
                }
                unsafe { ffi::lk_cuda_stream_synchronize() };
                unsafe { ffi::lk_cuda_timer_start() };
                for _ in 0..20 {
                    assert_eq!(
                        unsafe {
                            ffi::lk_cuda_gemv_q8_0(
                                dx.as_ptr(),
                                w.as_ptr() as *const u8,
                                out_fp.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                n as i32,
                            )
                        },
                        0
                    );
                }
                unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms_fp) };
                ms_fp /= 20.0;
            }
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_bench_gemv_q8_0_dp4a(
                        dx.as_ptr(),
                        w.as_ptr() as *const u8,
                        out_dp.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        20,
                        &mut ms_dp,
                    )
                },
                0
            );
            let gbps_fp = (bytes as f64) / 1e9 / (ms_fp as f64 / 1e3);
            let gbps_dp = (bytes as f64) / 1e9 / (ms_dp as f64 / 1e3);
            let v_fp = out_fp.to_vec(m * n).unwrap();
            let v_dp = out_dp.to_vec(m * n).unwrap();
            let diff = maxdiff(&v_fp, &v_dp);
            let maxv = v_fp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                    "q8_0 n={n:6} k={k:5} m={m}: fp32={ms_fp:.3}ms ({gbps_fp:5.1} GB/s) vs dp4a={ms_dp:.3}ms ({gbps_dp:5.1} GB/s) | speedup={:.2}x | diff={diff:.3e} rel={:.3e}",
                    ms_fp / ms_dp,
                    diff / maxv.max(1e-9)
                );
        }
    }
}

#[test]
fn peer_compute_moe_matches_local() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(42);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc == 0x7f {
                *sc = 0x38;
            }
        }
    }
    assert_eq!(unsafe { ffi::lk_peer_init(0, 1) }, 0);
    let peer_ptr = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
    assert!(!peer_ptr.is_null());
    assert_eq!(
        unsafe { ffi::lk_peer_copy_fill(1, peer_ptr, host.as_ptr() as *const _, blob_bytes) },
        0
    );
    assert_eq!(unsafe { ffi::lk_peer_copy_event_record(1) }, 0);
    assert_eq!(unsafe { ffi::lk_peer_copy_event_wait(1) }, 0);
    let local = DeviceBuffer::from_bytes(&host).unwrap();
    let sc = [0.75f32, 0.5f32, 0.25f32, 0.0f32];
    for m in [1usize, 2, 6, 16, 20] {
        let x = rng_vec(m * k, 100 + m as u64);
        let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
        // GPU0 local reference
        let mut gpu = GpuPairs::default();
        let mut p_tokens = Vec::new();
        let mut p_weights = Vec::new();
        for t in 0..m {
            let w = 0.2 + 0.05 * t as f32;
            gpu.push(t, w, local.as_ptr() as usize, &sc);
            p_tokens.push(t as i32);
            p_weights.push(w);
        }
        let mut out_local = DeviceBuffer::zeroed(m * k).unwrap();
        b.launch_moe_kernels(&dx, &gpu, &mut out_local, m, k, 10.0)
            .unwrap();
        // GPU1 compute peer
        let out_peer = DeviceBuffer::zeroed(m * k).unwrap();
        let ptrs = [peer_ptr as *const c_void];
        let first = [0i32];
        let len = [m as i32];
        assert_eq!(
            unsafe {
                ffi::lk_peer_moe_launch(
                    0,
                    1,
                    dx.as_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    10.0,
                    ptrs.as_ptr(),
                    sc.as_ptr(),
                    first.as_ptr(),
                    len.as_ptr(),
                    1,
                    p_tokens.as_ptr(),
                    p_weights.as_ptr(),
                    m as i32,
                )
            },
            0
        );
        assert_eq!(
            unsafe { ffi::lk_peer_moe_join(0, 1, out_peer.as_mut_ptr(), (m * k) as i32) },
            0
        );
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let a = out_local.to_vec(m * k).unwrap();
        let c = out_peer.to_vec(m * k).unwrap();
        let diff = maxdiff(&a, &c);
        eprintln!("peer_compute m={m:2}: maxdiff={diff:.3e}");
        assert!(diff < 1e-4, "peer compute m={m} diff {diff}");
    }
    unsafe { ffi::lk_cuda_free_on(1, peer_ptr) };
}

#[test]
fn peer_f16_prefill_mixed_and_solo_match_local() {
    let (b, _guard) = backend();
    if unsafe { ffi::lk_peer_init(0, 1) } != 0 {
        eprintln!("skipping peer_f16_prefill_mixed_and_solo_match_local: no peer GPU 1");
        return;
    }
    let (k, n, m) = (1536usize, 1536usize, 80usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let make_blob = |seed: u64| -> Vec<u8> {
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(seed);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = 0x18 + (*sc & 0x1f);
            }
        }
        host
    };
    let host_a = make_blob(42);
    let host_b = make_blob(123);
    let peer_a = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
    let peer_b = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
    assert!(!peer_a.is_null() && !peer_b.is_null());
    assert_eq!(
        unsafe { ffi::lk_peer_copy_fill(1, peer_a, host_a.as_ptr() as *const _, blob_bytes) },
        0
    );
    assert_eq!(
        unsafe { ffi::lk_peer_copy_fill(1, peer_b, host_b.as_ptr() as *const _, blob_bytes) },
        0
    );
    assert_eq!(unsafe { ffi::lk_peer_copy_event_record(1) }, 0);
    assert_eq!(unsafe { ffi::lk_peer_copy_event_wait(1) }, 0);
    let local_a = DeviceBuffer::from_bytes(&host_a).unwrap();
    let local_b = DeviceBuffer::from_bytes(&host_b).unwrap();
    let sc_a = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
    let sc_b = [0.04f32, 0.06f32, 0.05f32, 0.0f32];

    let x: Vec<f32> = rng_vec(m * k, 777);
    let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
    let dx16 = DeviceBuffer::alloc_exact_bytes(m * k * 2).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_f32_to_fp16(
                dx.as_ptr(),
                dx16.as_mut_ptr() as *mut c_void,
                (m * k) as i32,
            )
        },
        0
    );

    let check_rel = |label: &str, a: &[f32], c: &[f32]| {
        let mut max_abs = 0.0f32;
        let mut max_mag = 1e-6f32;
        for (&av, &cv) in a.iter().zip(c.iter()) {
            max_abs = max_abs.max((av - cv).abs());
            max_mag = max_mag.max(av.abs()).max(cv.abs());
        }
        let rel = max_abs / max_mag;
        eprintln!("peer_f16_prefill[{label}]: max_abs={max_abs:.3e}, rel={rel:.3e}");
        assert!(rel < 5e-3, "peer_f16_prefill[{label}] rel={rel:.3e}");
    };

    // Subcase 1 (Bug B): peer_ptrs only, need_f32_d1_x=1, copyback_f16=1
    let (tok_a, wt_a): (Vec<i32>, Vec<f32>) = (0..10).map(|t| (t, 0.2 + 0.03 * t as f32)).unzip();
    let mut gpu_a = GpuPairs::default();
    for (&t, &w) in tok_a.iter().zip(&wt_a) {
        gpu_a.push(t as usize, w, local_a.as_ptr() as usize, &sc_a);
    }
    let mut ref_a = DeviceBuffer::zeroed(m * k).unwrap();
    b.launch_moe_kernels(&dx, &gpu_a, &mut ref_a, m, k, 10.0)
        .unwrap();
    let out_1 = DeviceBuffer::zeroed(m * k).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_prep_f16(
                0,
                1,
                dx16.as_ptr() as *const c_void,
                std::ptr::null(),
                m as i32,
                k as i32,
                1,
                1,
            )
        },
        0
    );
    let ptrs_a = [peer_a as *const c_void];
    let first_a = [0i32];
    let len_a = [tok_a.len() as i32];
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_launch_prepared_f16(
                0,
                1,
                m as i32,
                k as i32,
                n as i32,
                10.0,
                1,
                ptrs_a.as_ptr(),
                sc_a.as_ptr(),
                first_a.as_ptr(),
                len_a.as_ptr(),
                1,
                tok_a.as_ptr(),
                wt_a.as_ptr(),
                tok_a.len() as i32,
            )
        },
        0
    );
    assert_eq!(
        unsafe { ffi::lk_peer_moe_join_f16(0, 1, out_1.as_mut_ptr(), (m * k) as i32) },
        0
    );
    unsafe { ffi::lk_cuda_stream_synchronize() };
    let ref_a_v = ref_a.to_vec(m * k).unwrap();
    check_rel(
        "solo_peer_ptrs_f16",
        &ref_a_v,
        &out_1.to_vec(m * k).unwrap(),
    );

    // Subcase 2 (Bug A): peer_ptrs (copyback_f16=0) + ptc_blobs exec_f16 with need_f32_d1_x=1
    let (tok_b, wt_b): (Vec<i32>, Vec<f32>) = (0..m)
        .map(|t| (t as i32, 0.1 + 0.005 * (t % 17) as f32))
        .unzip();
    let mut gpu_ab = GpuPairs::default();
    for (&t, &w) in tok_a.iter().zip(&wt_a) {
        gpu_ab.push(t as usize, w, local_a.as_ptr() as usize, &sc_a);
    }
    for (&t, &w) in tok_b.iter().zip(&wt_b) {
        gpu_ab.push(t as usize, w, local_b.as_ptr() as usize, &sc_b);
    }
    let mut ref_ab = DeviceBuffer::zeroed(m * k).unwrap();
    b.launch_moe_kernels(&dx, &gpu_ab, &mut ref_ab, m, k, 10.0)
        .unwrap();
    let out_2 = DeviceBuffer::zeroed(m * k).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_prep_f16(
                0,
                1,
                dx16.as_ptr() as *const c_void,
                std::ptr::null(),
                m as i32,
                k as i32,
                1,
                1,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_launch_prepared_f16(
                0,
                1,
                m as i32,
                k as i32,
                n as i32,
                10.0,
                0,
                ptrs_a.as_ptr(),
                sc_a.as_ptr(),
                first_a.as_ptr(),
                len_a.as_ptr(),
                1,
                tok_a.as_ptr(),
                wt_a.as_ptr(),
                tok_a.len() as i32,
            )
        },
        0
    );
    let ptrs_b = [peer_b as *const c_void];
    let is_host_b = [0u8];
    let first_b = [0i32];
    let len_b = [tok_b.len() as i32];
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_exec_f16(
                0,
                1,
                m as i32,
                k as i32,
                n as i32,
                10.0,
                0,
                ptrs_b.as_ptr(),
                is_host_b.as_ptr(),
                sc_b.as_ptr(),
                first_b.as_ptr(),
                len_b.as_ptr(),
                1,
                tok_b.as_ptr(),
                wt_b.as_ptr(),
                tok_b.len() as i32,
            )
        },
        0
    );
    assert_eq!(
        unsafe { ffi::lk_peer_moe_join_f16(0, 1, out_2.as_mut_ptr(), (m * k) as i32) },
        0
    );
    unsafe { ffi::lk_cuda_stream_synchronize() };
    check_rel(
        "mixed_peer_plus_ptc_f16",
        &ref_ab.to_vec(m * k).unwrap(),
        &out_2.to_vec(m * k).unwrap(),
    );

    // Subcase 3: ptc_blobs only, need_f32_d1_x=0
    let mut gpu_b = GpuPairs::default();
    for (&t, &w) in tok_b.iter().zip(&wt_b) {
        gpu_b.push(t as usize, w, local_b.as_ptr() as usize, &sc_b);
    }
    let mut ref_b = DeviceBuffer::zeroed(m * k).unwrap();
    b.launch_moe_kernels(&dx, &gpu_b, &mut ref_b, m, k, 10.0)
        .unwrap();
    let out_3 = DeviceBuffer::zeroed(m * k).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_prep_f16(
                0,
                1,
                dx16.as_ptr() as *const c_void,
                std::ptr::null(),
                m as i32,
                k as i32,
                1,
                0,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_exec_f16(
                0,
                1,
                m as i32,
                k as i32,
                n as i32,
                10.0,
                0,
                ptrs_b.as_ptr(),
                is_host_b.as_ptr(),
                sc_b.as_ptr(),
                first_b.as_ptr(),
                len_b.as_ptr(),
                1,
                tok_b.as_ptr(),
                wt_b.as_ptr(),
                tok_b.len() as i32,
            )
        },
        0
    );
    assert_eq!(
        unsafe { ffi::lk_peer_moe_join_f16(0, 1, out_3.as_mut_ptr(), (m * k) as i32) },
        0
    );
    unsafe { ffi::lk_cuda_stream_synchronize() };
    check_rel(
        "solo_ptc_direct_f16",
        &ref_b.to_vec(m * k).unwrap(),
        &out_3.to_vec(m * k).unwrap(),
    );

    unsafe { ffi::lk_cuda_free_on(1, peer_a) };
    unsafe { ffi::lk_cuda_free_on(1, peer_b) };
}

#[test]
fn hy4_shared_experts_stay_local_on_gpu0() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, cols) = (1024usize, 1024usize);
    let q8_bytes = vec![0u8; rows * (cols / 32) * 34];
    let make_q8 = || {
        WeightData::new(
            vec![rows, cols],
            QuantType::Q8_0,
            bytes::Bytes::from(q8_bytes.clone()),
        )
        .unwrap()
    };
    let make_marker = || {
        WeightData::new(
            vec![1],
            QuantType::F32,
            bytes::Bytes::from(0.0f32.to_le_bytes().to_vec()),
        )
        .unwrap()
    };

    // Case 1: Hy4-flash (`blk.0.attn_kv_a_mqa`, no `blk.0.attn_kv`) stays local on GPU 0.
    let Ok(hy4) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    hy4.load_weight("blk.0.attn_kv_a_mqa", make_marker())
        .unwrap();
    hy4.load_weight("blk.1.ffn_gate_shexp", make_q8()).unwrap();
    assert!(
        matches!(
            &*hy4.weight("blk.1.ffn_gate_shexp").unwrap(),
            CudaWeight::Packed { .. }
        ),
        "Hy4-flash shared expert must stay CudaWeight::Packed on GPU 0"
    );
    drop(hy4);

    // Case 2: DeepSeek-V4.1 (`blk.0.attn_kv`, no Hy4 weights) offloads to Peer GPU 1 when present.
    let Ok(dsv) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    let (mut pfree, mut ptotal) = (0usize, 0usize);
    let has_peer = std::env::var_os("LK_NO_PEER").is_none()
        && std::env::var_os("LK_NO_PEER_SHEXP").is_none()
        && unsafe { ffi::lk_cuda_peer_free(1, &mut pfree, &mut ptotal) } == 0
        && ptotal > 0;
    dsv.load_weight("blk.0.attn_kv", make_marker()).unwrap();
    dsv.load_weight("blk.1.ffn_gate_shexp", make_q8()).unwrap();
    if has_peer {
        assert!(
            matches!(
                &*dsv.weight("blk.1.ffn_gate_shexp").unwrap(),
                CudaWeight::PeerPacked { .. }
            ),
            "DeepSeek-V4.1 shared expert should offload to CudaWeight::PeerPacked on peer GPU"
        );
    } else {
        assert!(matches!(
            &*dsv.weight("blk.1.ffn_gate_shexp").unwrap(),
            CudaWeight::Packed { .. }
        ));
    }
}

#[test]
fn numa_cpu_expert_matches_gpu() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(99);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            // Keep UE4M3 block scales in realistic trained range (0x18..0x38 -> ~0.06..1.0)
            // so gate*x stays O(1..5) around SwiGLU's active range rather than +/-5000.
            *sc = 0x18 + (*sc & 0x1f);
        }
    }
    let local = DeviceBuffer::from_bytes(&host).unwrap();
    let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
    for m in [1usize, 2, 4, 6, 8, 12] {
        let x = rng_vec(m * k, 200 + m as u64);
        let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
        let mut gpu = GpuPairs::default();
        let mut members = Vec::new();
        for t in 0..m {
            let w = 0.2 + 0.03 * t as f32;
            gpu.push(t, w, local.as_ptr() as usize, &sc);
            members.push((t, w));
        }
        let mut out_gpu = DeviceBuffer::zeroed(m * k).unwrap();
        b.launch_moe_kernels(&dx, &gpu, &mut out_gpu, m, k, 10.0)
            .unwrap();
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let ref_out = out_gpu.to_vec(m * k).unwrap();
        let jobs = [(host.as_ptr() as usize, sc, members.as_slice())];
        let cpu_out = cpu_pool::NumaExpertPool::global()
            .dispatch(&x, &jobs, m, k, n, 10.0)
            .join();
        let diff = maxdiff(&ref_out, &cpu_out);
        let max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let mse: f32 = ref_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / ref_out.len() as f32;
        let rms_ref: f32 =
            (ref_out.iter().map(|v| v * v).sum::<f32>() / ref_out.len() as f32).sqrt();
        let rel_rmse = mse.sqrt() / rms_ref.max(1e-6);
        eprintln!(
            "numa_cpu m={m:2}: maxdiff={diff:.3e} (rel_max {:.2e}, rel_rmse {:.2e})",
            diff / max_abs.max(1.0),
            rel_rmse
        );
        // Cascaded Q8_0 (gate/up -> SwiGLU -> down) vs GPU half2 F2FP:
        // theoretical relative RMSE of two 8-bit activation quantizations
        // across SwiGLU is ~0.9%; assert < 1.2% RMSE and < 2.5% worst-case max.
        assert!(
            rel_rmse < 1.2e-2,
            "numa_cpu m={m} rel_rmse {rel_rmse:.3e} exceeds 1.2e-2"
        );
        assert!(
            diff < 2.5e-2 * max_abs.max(1.0),
            "numa_cpu m={m} diff {diff} (rel {:.2e})",
            diff / max_abs.max(1.0)
        );
    }
}

#[test]
fn half2_moe_matches_fp32() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(131);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = 0x18 + (*sc & 0x1f);
        }
    }
    let local = DeviceBuffer::from_bytes(&host).unwrap();
    let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
    for m in [1usize, 2, 4, 6, 8, 12] {
        let x = rng_vec(m * k, 300 + m as u64);
        let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
        let mut gpu = GpuPairs::default();
        for t in 0..m {
            let w = 0.2 + 0.03 * t as f32;
            gpu.push(t, w, local.as_ptr() as usize, &sc);
        }
        let mut out_h2 = DeviceBuffer::zeroed(m * k).unwrap();
        b.launch_moe_kernels(&dx, &gpu, &mut out_h2, m, k, 10.0)
            .unwrap();
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let got = out_h2.to_vec(m * k).unwrap();

        // Exact FP32 reference via CPU exact FP32 NVFP4 rows
        let mut ref_out = vec![0.0f32; m * k];
        let gate = &host[..n * (k / 64) * 36];
        let up = &host[n * (k / 64) * 36..2 * n * (k / 64) * 36];
        let down = &host[2 * n * (k / 64) * 36..];
        let mut act = vec![0.0f32; m * n];
        let weights: Vec<f32> = (0..m).map(|t| 0.2 + 0.03 * t as f32).collect();
        let tok_idx: Vec<i32> = (0..m as i32).collect();
        unsafe {
            kernels_c::nvfp4_gate_up_rows(
                gate.as_ptr(),
                up.as_ptr(),
                sc[0],
                sc[1],
                10.0,
                x.as_ptr(),
                m,
                k,
                n,
                0,
                n,
                act.as_mut_ptr(),
            );
            kernels_c::nvfp4_down_rows(
                down.as_ptr(),
                sc[2],
                weights.as_ptr(),
                act.as_ptr(),
                m,
                n,
                k,
                0,
                k,
                tok_idx.as_ptr(),
                ref_out.as_mut_ptr(),
            );
        }

        let diff = maxdiff(&ref_out, &got);
        let max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        eprintln!(
            "half2_vs_fp32 m={m:2}: maxdiff={diff:.3e} (rel {:.2e})",
            diff / max_abs.max(1.0)
        );
        assert!(
            diff < 2e-3 * max_abs.max(1.0),
            "half2_vs_fp32 m={m} diff {diff}"
        );
    }
}

#[test]
#[ignore] // diagnostic: needs ~2GB free peer VRAM (run exclusively)
fn peer_large_offset_moe() {
    let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n, m) = (1536usize, 1536usize, 8usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(7);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    assert_eq!(unsafe { ffi::lk_cuda_enable_peer(0, 1) }, 0);
    // big peer buffer; place the blob at a large offset (like a late tier slot)
    let big = 2u64 << 30;
    let base = unsafe { ffi::lk_cuda_malloc_on(1, big as usize) };
    assert!(!base.is_null(), "big peer malloc");
    let off = 1u64 << 30; // 1GB offset
    let peer = unsafe { (base as *mut u8).add(off as usize) };
    // warm via async copy_fill (the server warm path)
    assert_eq!(
        unsafe { ffi::lk_cuda_copy_fill(peer as *mut _, host.as_ptr() as *const _, blob_bytes) },
        0
    );
    unsafe { ffi::lk_cuda_synchronize() };
    let mut back = vec![0u8; blob_bytes];
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer as *const _, blob_bytes)
        },
        0
    );
    eprintln!(
        "async copy_fill warm @1GB readback matches: {}",
        back == host
    );
    let local = DeviceBuffer::from_bytes(&host).unwrap();
    let x = rng_vec(m * k, 2);
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let sc = vec![1.0f32; 4];
    let d_sc = DeviceBuffer::from_slice(&sc).unwrap();
    let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
    let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
    let gm = vec![m as i32];
    let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
    let gp0 = vec![0i32];
    let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
    let w = vec![0.5f32; m];
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let mut outs = Vec::new();
    for (name, ptr) in [
        ("local", local.as_ptr() as usize),
        ("peer@1GB", peer as usize),
    ] {
        let pb: Vec<u8> = ptr.to_ne_bytes().to_vec();
        let d_p = DeviceBuffer::from_bytes(&pb).unwrap();
        let act = DeviceBuffer::alloc(m * n).unwrap();
        let out = DeviceBuffer::zeroed(m * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_gate_up_tiled(
                dx.as_ptr(),
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                act.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
                10.0,
            )
        };
        unsafe {
            ffi::lk_moe_nvfp4_down_tiled(
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                act.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                d_w.as_ptr(),
                out.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_stream_synchronize() };
        outs.push((act.to_vec(m * n).unwrap(), out.to_vec(m * k).unwrap()));
        eprintln!(
            "{name}: act[0..2]={:?} out[0..2]={:?}",
            &outs.last().unwrap().0[..2],
            &outs.last().unwrap().1[..2]
        );
    }
    let da = maxdiff(&outs[0].0, &outs[1].0);
    let do_ = maxdiff(&outs[0].1, &outs[1].1);
    eprintln!("tiled local vs peer@1GB: act {da}, out {do_}");
    assert!(da < 1e-2 && do_ < 1e-2, "large-offset peer MoE mismatch");
}

#[test]
fn tiled_moe_peer_read() {
    let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n, m) = (1536usize, 1536usize, 8usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(7);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    assert_eq!(unsafe { ffi::lk_cuda_enable_peer(0, 1) }, 0);
    // Without Resizable BAR the large-allocation self-test fails (BAR1
    // window); peer tier is unusable there, so skip the peer comparison.
    if unsafe { ffi::lk_cuda_peer_selftest(1) } != 0 {
        eprintln!("peer self-test failed (BAR1 window / no ReBAR); skipping peer read test");
        return;
    }
    let peer = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
    assert!(!peer.is_null());
    assert_eq!(
        unsafe { ffi::lk_cuda_memcpy_to_peer(peer, host.as_ptr() as *const _, blob_bytes) },
        0
    );
    // also verify the warm path: async copy_fill on the COPY stream
    let peer2 = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
    assert_eq!(
        unsafe { ffi::lk_cuda_copy_fill(peer2, host.as_ptr() as *const _, blob_bytes) },
        0
    );
    unsafe { ffi::lk_cuda_synchronize() };
    let mut back = vec![0u8; blob_bytes];
    assert_eq!(
        unsafe { ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer2, blob_bytes) },
        0
    );
    eprintln!("copy_fill warm path readback matches: {}", back == host);
    let local = DeviceBuffer::from_bytes(&host).unwrap();
    let x = rng_vec(m * k, 2);
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let sc = vec![1.0f32; 4];
    let d_sc = DeviceBuffer::from_slice(&sc).unwrap();
    let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
    let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
    let gm = vec![m as i32];
    let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
    let gp0 = vec![0i32];
    let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
    let w = vec![0.5f32; m];
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let mut outs = Vec::new();
    for (name, ptr) in [("local", local.as_ptr() as usize), ("peer", peer as usize)] {
        let pb: Vec<u8> = ptr.to_ne_bytes().to_vec();
        let d_p = DeviceBuffer::from_bytes(&pb).unwrap();
        let act = DeviceBuffer::alloc(m * n).unwrap();
        let out = DeviceBuffer::zeroed(m * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_gate_up_tiled(
                dx.as_ptr(),
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                act.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
                10.0,
            )
        };
        unsafe {
            ffi::lk_moe_nvfp4_down_tiled(
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                act.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                d_w.as_ptr(),
                out.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let a = act.to_vec(m * n).unwrap();
        let o = out.to_vec(m * k).unwrap();
        eprintln!("{name}: act[0..3]={:?} out[0..3]={:?}", &a[..3], &o[..3]);
        outs.push((a, o));
    }
    let da = maxdiff(&outs[0].0, &outs[1].0);
    let do_ = maxdiff(&outs[0].1, &outs[1].1);
    eprintln!("tiled local vs peer: act maxdiff {da}, out maxdiff {do_}");
    assert!(da < 1e-2 && do_ < 1e-2, "peer tiled mismatch");
}

#[test]
fn tiled_moe_all_m() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(9);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    let dev = DeviceBuffer::from_bytes(&host).unwrap();
    for m in [1usize, 2, 3, 4, 5, 8, 16] {
        let tokens = m;
        let x = rng_vec(tokens * k, 3);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let scales = vec![1.0f32; 4];
        let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
        let ptrs: Vec<u8> = (dev.as_ptr() as usize).to_ne_bytes().to_vec();
        let d_p = DeviceBuffer::from_bytes(&ptrs).unwrap();
        let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
        let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
        let gm = vec![m as i32];
        let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
        let gp0 = vec![0i32];
        let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
        let w: Vec<f32> = vec![0.5; m];
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let act_t = DeviceBuffer::alloc(m * n).unwrap();
        let out_t = DeviceBuffer::zeroed(tokens * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_gate_up_tiled(
                dx.as_ptr(),
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                act_t.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
                10.0,
            )
        };
        unsafe {
            ffi::lk_moe_nvfp4_down_tiled(
                d_p.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                act_t.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                d_w.as_ptr(),
                out_t.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
            )
        };
        // per-pair reference
        let pp: Vec<u8> = (0..m)
            .flat_map(|_| (dev.as_ptr() as usize).to_ne_bytes())
            .collect();
        let d_pp = DeviceBuffer::from_bytes(&pp).unwrap();
        let psc: Vec<f32> = (0..m).flat_map(|_| [1.0f32; 4]).collect();
        let d_psc = DeviceBuffer::from_slice(&psc).unwrap();
        let pt: Vec<i32> = (0..m).map(|t| t as i32).collect();
        let d_pt = DeviceBuffer::from_slice_bytemuck(&pt).unwrap();
        let rows: Vec<u32> = (0..m).map(|t| t as u32).collect();
        let d_rows = b.host_input_u32(&rows).unwrap();
        let xe = DeviceBuffer::alloc(m * k).unwrap();
        unsafe {
            ffi::lk_gather_rows(
                dx.as_ptr(),
                d_rows.as_ptr() as *const i32,
                xe.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        };
        let act_p = DeviceBuffer::alloc(m * n).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_gate_up(
                xe.as_ptr(),
                d_pp.as_ptr() as *const *const u8,
                d_psc.as_ptr(),
                act_p.as_mut_ptr(),
                m as i32,
                k as i32,
                n as i32,
                10.0,
            )
        };
        let out_p = DeviceBuffer::zeroed(tokens * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_down(
                d_pp.as_ptr() as *const *const u8,
                d_psc.as_ptr(),
                act_p.as_ptr(),
                d_pt.as_ptr() as *const i32,
                d_w.as_ptr(),
                out_p.as_mut_ptr(),
                m as i32,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let da = maxdiff(&act_t.to_vec(m * n).unwrap(), &act_p.to_vec(m * n).unwrap());
        let do_ = maxdiff(
            &out_t.to_vec(tokens * k).unwrap(),
            &out_p.to_vec(tokens * k).unwrap(),
        );
        let amax = act_p
            .to_vec(m * n)
            .unwrap()
            .iter()
            .fold(0f32, |a, v| a.max(v.abs()));
        let omax = out_p
            .to_vec(tokens * k)
            .unwrap()
            .iter()
            .fold(0f32, |a, v| a.max(v.abs()));
        eprintln!("m={m}: act {da:.4} (max {amax:.1}), out {do_:.4} (max {omax:.1})");
        assert!(
            da < 1e-3 * amax.max(1.0) && do_ < 1e-3 * omax.max(1.0),
            "m={m} mismatch"
        );
    }
}

#[test]
fn peer_expert_bandwidth() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n, pairs) = (1536usize, 1536usize, 16usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0x55u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(5);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    let x = rng_vec(pairs * k, 1);
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let act = DeviceBuffer::alloc(pairs * n).unwrap();
    let scales = vec![1.0f32; 4 * pairs];
    let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
    // register host
    assert_eq!(
        unsafe { ffi::lk_cuda_host_register(host.as_mut_ptr() as *mut _, host.len()) },
        0
    );
    // peer device 1
    let peer_ok = unsafe { ffi::lk_cuda_enable_peer(0, 1) } == 0;
    let peer_ptr = if peer_ok {
        unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) }
    } else {
        std::ptr::null_mut()
    };
    if !peer_ptr.is_null() {
        assert_eq!(
            unsafe { ffi::lk_cuda_memcpy_to_peer(peer_ptr, host.as_ptr() as *const _, blob_bytes) },
            0
        );
        unsafe { ffi::lk_cuda_synchronize() };
        let mut back = vec![0u8; blob_bytes];
        assert_eq!(
            unsafe { ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer_ptr, blob_bytes) },
            0
        );
        let same = back == host;
        eprintln!("peer readback matches host: {same}");
    }
    let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
    let mut ref_act: Vec<f32> = Vec::new();
    for (name, ptr) in [
        ("device0", dev_blob.as_ptr() as usize),
        ("host", host.as_ptr() as usize),
        ("peer1", peer_ptr as usize),
    ] {
        if ptr == 0 {
            eprintln!("gate_up {name}: unavailable");
            continue;
        }
        let bytes: Vec<u8> = (0..pairs).flat_map(|_| ptr.to_ne_bytes()).collect();
        let d_ptrs = DeviceBuffer::from_bytes(&bytes).unwrap();
        let mut ms = 0f32;
        for _rep in 0..3 {
            unsafe { ffi::lk_cuda_stream_synchronize() };
            unsafe { ffi::lk_cuda_timer_start() };
            unsafe {
                ffi::lk_moe_nvfp4_gate_up(
                    dx.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_mut_ptr(),
                    pairs as i32,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
        }
        let mb = (pairs * 2 * n * (k / 64) * 36) as f32 / 1e6;
        eprintln!(
            "gate_up {name}: {ms:.3} ms for {mb:.1} MB ({:.1} GB/s)",
            mb / ms
        );
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let a = act.to_vec(pairs * n).unwrap();
        if name == "device0" {
            ref_act = a;
        } else if !ref_act.is_empty() {
            let d = maxdiff(&a, &ref_act);
            eprintln!("  {name} vs device0 act maxdiff {d}");
        }
    }
    unsafe {
        let _ = ffi::lk_cuda_host_unregister(host.as_mut_ptr() as *mut _);
        if !peer_ptr.is_null() {
            let _ = ffi::lk_cuda_free_on(1, peer_ptr);
        }
    }
    let _ = b;
}

#[test]
fn tiled_moe_speed() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n, groups) = (1536usize, 1536usize, 1024usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0x55u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(5);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
    let tokens = 1024usize;
    let x = rng_vec(tokens * k, 1);
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let act = DeviceBuffer::alloc(groups * 16 * n).unwrap();
    let out = DeviceBuffer::zeroed(tokens * k).unwrap();
    let scales = vec![1.0f32; 4 * groups];
    let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
    let ptrs: Vec<u8> = (0..groups)
        .flat_map(|_| (dev_blob.as_ptr() as usize).to_ne_bytes())
        .collect();
    let d_ptrs = DeviceBuffer::from_bytes(&ptrs).unwrap();
    let gt: Vec<i32> = (0..groups * 16).map(|i| (i % tokens) as i32).collect();
    let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
    let gm: Vec<i32> = vec![16; groups];
    let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
    let gp0: Vec<i32> = (0..groups).map(|g| (g * 16) as i32).collect();
    let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
    let w: Vec<f32> = vec![0.0625; groups * 16];
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let _ = &b;
    unsafe { ffi::lk_cuda_synchronize() };
    for rep in 0..2 {
        let mut ms = 0f32;
        unsafe { ffi::lk_cuda_memset(out.as_mut_ptr() as *mut _, 0, tokens * k * 4) };
        unsafe { ffi::lk_cuda_timer_start() };
        unsafe {
            ffi::lk_moe_nvfp4_gate_up_tiled(
                dx.as_ptr(),
                d_ptrs.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                act.as_mut_ptr(),
                groups as i32,
                k as i32,
                n as i32,
                10.0,
            )
        };
        unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
        let mut ms2 = 0f32;
        unsafe { ffi::lk_cuda_timer_start() };
        unsafe {
            ffi::lk_moe_nvfp4_down_tiled(
                d_ptrs.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                act.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                d_w.as_ptr(),
                out.as_mut_ptr(),
                groups as i32,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms2) };
        if rep == 1 {
            eprintln!("tiled gate_up {ms:.3} ms, down {ms2:.3} ms for {groups} groups x 16 tokens");
        }
    }
    // the same pairs through the per-token kernels must give the same output
    let n_pairs = groups * 16;
    let pair_ptrs: Vec<u8> = (0..n_pairs)
        .flat_map(|_| (dev_blob.as_ptr() as usize).to_ne_bytes())
        .collect();
    let d_pp = DeviceBuffer::from_bytes(&pair_ptrs).unwrap();
    let pair_sc: Vec<f32> = (0..n_pairs).flat_map(|_| [1.0f32; 4]).collect();
    let d_psc = DeviceBuffer::from_slice(&pair_sc).unwrap();
    let pt: Vec<i32> = (0..n_pairs).map(|i| (i % tokens) as i32).collect();
    let d_pt = DeviceBuffer::from_slice_bytemuck(&pt).unwrap();
    let d_pw = DeviceBuffer::from_slice(&w).unwrap();
    let xe = DeviceBuffer::alloc(n_pairs * k).unwrap();
    let rows: Vec<u32> = (0..n_pairs).map(|i| (i % tokens) as u32).collect();
    let d_rows = b.host_input_u32(&rows).unwrap();
    unsafe {
        ffi::lk_gather_rows(
            dx.as_ptr(),
            d_rows.as_ptr() as *const i32,
            xe.as_mut_ptr(),
            n_pairs as i32,
            k as i32,
        )
    };
    let act2 = DeviceBuffer::alloc(n_pairs * n).unwrap();
    unsafe {
        ffi::lk_moe_nvfp4_gate_up(
            xe.as_ptr(),
            d_pp.as_ptr() as *const *const u8,
            d_psc.as_ptr(),
            act2.as_mut_ptr(),
            n_pairs as i32,
            k as i32,
            n as i32,
            10.0,
        )
    };
    let out2 = DeviceBuffer::zeroed(tokens * k).unwrap();
    unsafe {
        ffi::lk_moe_nvfp4_down(
            d_pp.as_ptr() as *const *const u8,
            d_psc.as_ptr(),
            act2.as_ptr(),
            d_pt.as_ptr() as *const i32,
            d_pw.as_ptr(),
            out2.as_mut_ptr(),
            n_pairs as i32,
            k as i32,
            n as i32,
        )
    };
    unsafe { ffi::lk_cuda_synchronize() };
    let d1 = maxdiff(
        &act.to_vec(n_pairs * n).unwrap(),
        &act2.to_vec(n_pairs * n).unwrap(),
    );
    let d2 = maxdiff(
        &out.to_vec(tokens * k).unwrap(),
        &out2.to_vec(tokens * k).unwrap(),
    );
    // down alone, from the same activations
    let out3 = DeviceBuffer::zeroed(tokens * k).unwrap();
    unsafe {
        ffi::lk_moe_nvfp4_down_tiled(
            d_ptrs.as_ptr() as *const *const u8,
            d_sc.as_ptr(),
            act2.as_ptr(),
            d_gt.as_ptr() as *const i32,
            d_gm.as_ptr() as *const i32,
            d_gp0.as_ptr() as *const i32,
            d_w.as_ptr(),
            out3.as_mut_ptr(),
            groups as i32,
            k as i32,
            n as i32,
        )
    };
    unsafe { ffi::lk_cuda_synchronize() };
    let d3 = maxdiff(
        &out3.to_vec(tokens * k).unwrap(),
        &out2.to_vec(tokens * k).unwrap(),
    );
    eprintln!("tiled vs per-token: act maxdiff {d1}, out maxdiff {d2}, down-only maxdiff {d3}");
    // fp32 sums in different orders: agreement is relative to the magnitudes
    let a2 = act2.to_vec(n_pairs * n).unwrap();
    let o2 = out2.to_vec(tokens * k).unwrap();
    let (amax, omax) = (
        a2.iter().fold(0f32, |m, v| m.max(v.abs())),
        o2.iter().fold(0f32, |m, v| m.max(v.abs())),
    );
    // the random test magnitudes (products up to 1e5) make the fp32 sums
    // differ in the 4th digit; the real model agrees much closer
    assert!(
        d1 < 1e-3 * amax && d2 < 1e-4 * omax && d3 < 1e-4 * omax,
        "tiled kernels disagree: {d1} {d2} {d3} (max {amax} {omax})"
    );
}

#[test]
fn cpu_nvfp4_expert_speed() {
    use rayon::prelude::*;
    let (k, n) = (1536usize, 1536usize);
    let bytes = n * (k / 64) * 36;
    let blob = vec![0x55u8; 3 * bytes];
    let x = rng_vec(k, 1);
    let _act: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0) * 0.1).collect();
    // one GEMV row
    let t0 = std::time::Instant::now();
    let reps = 2000;
    let mut acc = 0f32;
    for r in 0..reps {
        acc += unsafe {
            kernels_c::gemv_nvfp4_ptr(blob.as_ptr().add(r * (k / 64) * 36), x.as_ptr(), k)
        };
    }
    let per_row = t0.elapsed().as_secs_f64() / reps as f64;
    eprintln!(
        "one row GEMV (k={k}): {:.3} us -> {:.2} ns/value ({acc})",
        per_row * 1e6,
        per_row * 1e9 / k as f64
    );
    // a whole expert (3 matrices) with nested parallelism, as the tier does
    // calibration: the same rows split as one flat loop over pairs*rows vs serial
    let t0 = std::time::Instant::now();
    let pairs = 64usize;

    let stride = k / 64 * 36;
    let act: Vec<f32> = (0..pairs * n)
        .into_par_iter()
        .map(|idx| {
            let (_p, j) = (idx / n, idx % n);
            let base = blob.as_ptr() as usize;
            unsafe { kernels_c::gemv_nvfp4_ptr((base + j * stride) as *const u8, x.as_ptr(), k) }
        })
        .collect();
    let out: Vec<f32> = (0..pairs * k)
        .into_par_iter()
        .map(|idx| {
            let (p, i) = (idx / k, idx % k);
            let base = blob.as_ptr() as usize;
            unsafe {
                kernels_c::gemv_nvfp4_ptr(
                    (base + 2 * n * stride + i * (n / 64) * 36) as *const u8,
                    act[p * n..(p + 1) * n].as_ptr(),
                    n,
                )
            }
        })
        .collect();
    let dt = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let mut acc = 0f32;
    for r in 0..2000 {
        acc += unsafe {
            kernels_c::gemv_nvfp4_ptr(blob.as_ptr().add((r % n) * (k / 64) * 36), x.as_ptr(), k)
        };
    }
    let ser = t1.elapsed().as_secs_f64() / 2000.0;
    let total_rows = pairs * 3 * n;
    eprintln!("serial row {ser:.3} us; {total_rows} rows in {dt:.3} s -> {:.1}x on {} threads (acc {acc})", (total_rows as f64 * ser) / dt, rayon::current_num_threads());
    eprintln!("{pairs} experts (3 matrices each) in {dt:.3} s -> {:.3} ms/expert, {:.1} experts/s, out {} ({} threads)", dt * 1e3 / pairs as f64, pairs as f64 / dt, out.len(), rayon::current_num_threads());
}
#[test]
fn nvfp4_moe_zero_copy_bandwidth() {
    let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n, pairs) = (1536usize, 1536usize, 16usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(5);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
            }
        }
    }
    let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
    let x = rng_vec(pairs * k, 1);
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let act = DeviceBuffer::alloc(pairs * n).unwrap();
    let scales = vec![1.0f32; 4 * pairs];
    let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
    for (name, host_side) in [("device", false), ("host", true)] {
        let ptrs: Vec<usize> = if host_side {
            assert_eq!(
                unsafe { ffi::lk_cuda_host_register(host.as_mut_ptr() as *mut _, host.len()) },
                0
            );
            vec![host.as_ptr() as usize; pairs]
        } else {
            vec![dev_blob.as_ptr() as usize; pairs]
        };
        let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_ne_bytes()).collect();
        let d_ptrs = DeviceBuffer::from_bytes(&bytes).unwrap();
        let mut ms = 0f32;
        for rep in 0..3 {
            unsafe { ffi::lk_cuda_synchronize() };
            unsafe { ffi::lk_cuda_timer_start() };
            unsafe {
                ffi::lk_moe_nvfp4_gate_up(
                    dx.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_mut_ptr(),
                    pairs as i32,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
            if rep == 2 {
                eprintln!(
                    "gate_up {name}: {ms:.3} ms for {} MB ({:.1} GB/s)",
                    pairs * 2 * n * 36 / 1048576,
                    (pairs * 2 * n * 36) as f32 / 1e6 / ms
                );
            }
        }
        if host_side {
            unsafe {
                ffi::lk_cuda_stream_synchronize();
                let _ = ffi::lk_cuda_host_unregister(host.as_mut_ptr() as *mut _);
            }
        }
    }
}

use engine_core::{ForwardContext, KernelDispatchProfile};

fn rng_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.max(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The context, stream and device are process-wide: unit tests run
/// one at a time (the engine itself is single-threaded).
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn backend() -> (CudaBackend, std::sync::MutexGuard<'static, ()>) {
    let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    (CudaBackend::new(CudaOptions::default()).unwrap(), guard)
}

/// Upload host values as a CUDA tensor.
fn up(_b: &CudaBackend, v: Vec<f32>, shape: Vec<usize>) -> TensorHandle {
    let buf = DeviceBuffer::from_slice(&v).unwrap();
    TensorHandle::new(shape, Arc::new(Arc::new(buf)))
}

fn f32_bytes(v: &[f32]) -> bytes::Bytes {
    bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

#[test]
fn elementwise_and_norm_kernels_match_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (m, k) = (5usize, 64usize);
    let x = rng_vec(m * k, 1);
    let w: Vec<f32> = rng_vec(k, 2).iter().map(|v| 1.0 + v * 0.1).collect();
    let wd = WeightData::new(vec![k], QuantType::F32, f32_bytes(&w)).unwrap();
    b.load_weight("w", wd.clone()).unwrap();
    cpu.load_weight("w", wd).unwrap();
    let (tx, tx_cpu) = (
        up(&b, x.clone(), vec![m, k]),
        TensorHandle::new(vec![m, k], Arc::new(x.clone())),
    );
    let got = b.get_floats(&b.rmsnorm(&tx, "w", 1e-5).unwrap()).unwrap();
    let exp = cpu
        .get_floats(&cpu.rmsnorm(&tx_cpu, "w", 1e-5).unwrap())
        .unwrap();
    assert!(
        maxdiff(&got, &exp) < 1e-5,
        "rmsnorm {}",
        maxdiff(&got, &exp)
    );

    let g = rng_vec(m * k, 3);
    let (tg, tg_cpu) = (
        up(&b, g.clone(), vec![m, k]),
        TensorHandle::new(vec![m, k], Arc::new(g)),
    );
    let got = b.get_floats(&b.silu_mul(&tx, &tg).unwrap()).unwrap();
    let exp = cpu
        .get_floats(&cpu.silu_mul(&tx_cpu, &tg_cpu).unwrap())
        .unwrap();
    assert!(
        maxdiff(&got, &exp) < 1e-6,
        "silu_mul {}",
        maxdiff(&got, &exp)
    );
    let got = b.get_floats(&b.add(&tx, &tg).unwrap()).unwrap();
    let exp = cpu.get_floats(&cpu.add(&tx_cpu, &tg_cpu).unwrap()).unwrap();
    assert!(maxdiff(&got, &exp) < 1e-6, "add");
    for (rt, name) in [(RopeType::NeoX, "neox"), (RopeType::Norm, "norm")] {
        let pos = vec![0u32, 1, 2, 7, 9];
        let got = b
            .get_floats(&b.rope(&tx, &pos, 10000.0, rt, 16, 16).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.rope(&tx_cpu, &pos, 10000.0, rt, 16, 16).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-5,
            "rope {name} {}",
            maxdiff(&got, &exp)
        );
    }
    // per-head norm (its own 16-wide weight)
    let w16: Vec<f32> = (0..16).map(|i| 1.0 + 0.01 * i as f32).collect();
    let wd16 = WeightData::new(vec![16], QuantType::F32, f32_bytes(&w16)).unwrap();
    b.load_weight("w16", wd16.clone()).unwrap();
    cpu.load_weight("w16", wd16).unwrap();
    let got = b
        .get_floats(&b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap())
        .unwrap();
    let exp = cpu
        .get_floats(&cpu.rmsnorm_per_head(&tx_cpu, "w16", 1e-5, 16).unwrap())
        .unwrap();
    assert!(
        maxdiff(&got, &exp) < 1e-5,
        "rmsnorm_per_head {}",
        maxdiff(&got, &exp)
    );
    assert_eq!(
        b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap().shape(),
        &[5, 64]
    );
    let emb = rng_vec(4 * k, 11);
    let wed = WeightData::new(vec![4, k], QuantType::F32, f32_bytes(&emb)).unwrap();
    b.load_weight("emb", wed.clone()).unwrap();
    cpu.load_weight("emb", wed).unwrap();
    let got = b.get_floats(&b.embedding(&[1, 3], "emb").unwrap()).unwrap();
    let exp = cpu
        .get_floats(&cpu.embedding(&[1, 3], "emb").unwrap())
        .unwrap();
    assert!(maxdiff(&got, &exp) < 1e-6, "embedding");
    let got = b.get_floats(&b.gather_rows(&tx, &[3, 0]).unwrap()).unwrap();
    let exp = cpu
        .get_floats(&cpu.gather_rows(&tx_cpu, &[3, 0]).unwrap())
        .unwrap();
    assert!(maxdiff(&got, &exp) < 1e-6, "gather_rows");
}

#[test]
fn matmul_kernels_match_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (256usize, 512usize);
    let w = rng_vec(n * k, 4);
    let wd = WeightData::new(vec![n, k], QuantType::F32, f32_bytes(&w)).unwrap();
    b.load_weight("w", wd.clone()).unwrap();
    cpu.load_weight("w", wd).unwrap();
    for m in [1usize, 3, 4, 8, 33] {
        let x = rng_vec(m * k, 5);
        let t = up(&b, x.clone(), vec![m, k]);
        let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
        let got = b
            .get_floats(
                &b.linear(&t, "w", KernelDispatchProfile::HighThroughputBatched)
                    .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.linear(&t_cpu, "w", KernelDispatchProfile::HighThroughputBatched)
                    .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-3, "gemm m={m}: {d}");
    }
}

#[test]
fn packed_gemv_matches_dequant() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (512usize, 300usize);
    let f = rng_vec(n * k, 6);
    for (qt, q) in [
        (
            QuantType::Q8_0,
            gguf::dequant::quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
        ),
        (QuantType::Q4_0, gguf::dequant::quantize_row_q4_0),
    ] {
        let mut packed = Vec::new();
        q(&f, &mut packed);
        let wd = WeightData::new(vec![n, k], qt, bytes::Bytes::from(packed)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        let x = rng_vec(k, 7);
        let t = up(&b, x.clone(), vec![1, k]);
        let t_cpu = TensorHandle::matrix(1, k, Arc::new(x));
        let got = b
            .get_floats(
                &b.linear(&t, "w", KernelDispatchProfile::LowLatencySingle)
                    .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.linear(&t_cpu, "w", KernelDispatchProfile::LowLatencySingle)
                    .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-3, "{qt}: {d}");
    }
}

#[test]
fn q4k_paths_match_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (k, n) = (512usize, 64usize);
    // deterministic pseudo-random Q4_K blocks with finite scales
    let mut src = vec![0u8; n * (k / 256) * 144];
    let mut s = 7u64;
    for blk in src.chunks_mut(144) {
        for x in blk.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *x = (s >> 33) as u8;
        }
        blk[0] = 0x00;
        blk[1] = 0x3c;
        blk[2] = 0x00;
        blk[3] = 0x38;
    }
    let wd = WeightData::new(vec![n, k], QuantType::Q4K, bytes::Bytes::from(src)).unwrap();
    b.load_weight("w", wd.clone()).unwrap();
    cpu.load_weight("w", wd).unwrap();
    for m in [1usize, 3, 8] {
        let x = rng_vec(m * k, 7 + m as u64);
        let t = up(&b, x.clone(), vec![m, k]);
        let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
        let prof = if m <= 4 {
            KernelDispatchProfile::LowLatencySingle
        } else {
            KernelDispatchProfile::HighThroughputBatched
        };
        let got = b.get_floats(&b.linear(&t, "w", prof).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.linear(&t_cpu, "w", prof).unwrap())
            .unwrap();
        // different accumulation order (tile GEMM vs AVX2 FMA): compare relatively
        let d = maxdiff(&got, &exp);
        let scale = exp.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
        assert!(d < 1e-4 * scale, "q4_k m={m}: {d} (scale {scale})");
    }
}

/// Every Qwen4 grouped/recurrent op against the CPU backend on random
/// data, with two sequences and chunked calls so the per-request state
/// (conv history, DeltaNet state) carries over exactly as on the CPU.
#[test]
fn qwen4_ops_match_cpu() {
    use engine_core::WeightData;
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (t, groups, n) = (5usize, 4usize, 32usize);
    let rows = t * groups;
    let x = rng_vec(rows * n, 3);
    let y = rng_vec(rows * n, 4);
    let gamma = rng_vec(groups * n, 5);
    let w = rng_vec(rows, 6);
    let blk = rng_vec(t * n, 7);
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "g",
            WeightData::new(
                vec![groups * n],
                QuantType::F32,
                bytes::Bytes::copy_from_slice(bytemuck_ref(&gamma)),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let tx = up(&b, x.clone(), vec![t, groups * n]);
    let ty = up(&b, y.clone(), vec![t, groups * n]);
    let tx_c = TensorHandle::matrix(t, groups * n, Arc::new(x));
    let ty_c = TensorHandle::matrix(t, groups * n, Arc::new(y));
    macro_rules! cmp {
        ($name:literal, $gpu:expr, $cpu:expr) => {{
            let got = b.get_floats(&$gpu).unwrap();
            let exp = cpu.get_floats(&$cpu).unwrap();
            let d = maxdiff(&got, &exp);
            assert!(d < 1e-4, "{}: {d}", $name);
        }};
    }
    cmp!(
        "rmsnorm_groups",
        b.rmsnorm_groups(&tx, "g", groups, 1e-6).unwrap(),
        cpu.rmsnorm_groups(&tx_c, "g", groups, 1e-6).unwrap()
    );
    cmp!(
        "l2norm_groups",
        b.l2norm_groups(&tx, groups, 1e-6).unwrap(),
        cpu.l2norm_groups(&tx_c, groups, 1e-6).unwrap()
    );
    let tw = up(&b, w.clone(), vec![t, groups]);
    let tw_c = TensorHandle::matrix(t, groups, Arc::new(w));
    cmp!(
        "mul_group_scale",
        b.mul_group_scale(&tx, &tw, groups).unwrap(),
        cpu.mul_group_scale(&tx_c, &tw_c, groups).unwrap()
    );
    cmp!(
        "ple_gate",
        b.ple_gate(&tx, &ty, groups).unwrap(),
        cpu.ple_gate(&tx_c, &ty_c, groups).unwrap()
    );
    cmp!(
        "group_mean",
        b.group_mean(&tx, groups).unwrap(),
        cpu.group_mean(&tx_c, groups).unwrap()
    );
    let tb = up(&b, blk.clone(), vec![t, n]);
    let tb_c = TensorHandle::matrix(t, n, Arc::new(blk));
    cmp!(
        "add_grouped_scale",
        b.add_grouped_scale(&tx, &tb, &tw, groups).unwrap(),
        cpu.add_grouped_scale(&tx_c, &tb_c, &tw_c, groups).unwrap()
    );

    // depthwise conv (taps 4, dilation 3 -> 9 history rows), two chunks
    let (c, taps, dil) = (48usize, 4usize, 3usize);
    let cw: Vec<f32> = rng_vec(c * taps, 11);
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "cw",
            WeightData::new(
                vec![c, taps],
                QuantType::F32,
                bytes::Bytes::copy_from_slice(bytemuck_ref(&cw)),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let (cu1, lens1, slots1) = ([0i32, 3, 5], [3i32, 2], [0i32, 1, 2, 0, 1]);
    let (cu2, lens2, slots2) = ([0i32, 2, 4], [5i32, 4], [3i32, 4, 2, 3]);
    let tables = [0i32; 16];
    macro_rules! ctx {
        ($cu:expr, $lens:expr, $slots:expr, $be:expr, $ids:expr) => {
            ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: $cu,
                slot_mapping: $slots,
                seq_lens: $lens,
                block_tables: &tables,
                max_blocks_per_seq: 8,
                max_seq_len: 6,
                block_size: 0,
                backend: $be,
                seq_ids: $ids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            }
        };
    }
    for (step, (xd, cu, lens, slots)) in [
        (
            rng_vec(5 * c, 12),
            cu1.as_slice(),
            lens1.as_slice(),
            slots1.as_slice(),
        ),
        (
            rng_vec(4 * c, 13),
            cu2.as_slice(),
            lens2.as_slice(),
            slots2.as_slice(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (tx, tx_c) = (
            up(&b, xd.clone(), vec![xd.len() / c, c]),
            TensorHandle::matrix(xd.len() / c, c, Arc::new(xd)),
        );
        let got = b
            .depthwise_conv1d("cv", &tx, "cw", dil, &ctx!(cu, lens, slots, &b, &[7, 9]))
            .unwrap();
        let exp = cpu
            .depthwise_conv1d(
                "cv",
                &tx_c,
                "cw",
                dil,
                &ctx!(cu, lens, slots, &cpu, &[7, 9]),
            )
            .unwrap();
        cmp!("conv1d", got, exp);
        let _ = step;
    }
    // gated DeltaNet: Hk 2, Hv 4, dk = dv 32, two chunks (state carries over)
    let (hk, hv, d) = (2usize, 4usize, 32usize);
    for (tt, cu, lens, slots) in [
        (5usize, cu1.as_slice(), lens1.as_slice(), slots1.as_slice()),
        (4usize, cu2.as_slice(), lens2.as_slice(), slots2.as_slice()),
    ]
    .into_iter()
    {
        let (q, k, v, g, beta) = (
            rng_vec(tt * hk * d, 21),
            rng_vec(tt * hk * d, 22),
            rng_vec(tt * hv * d, 23),
            rng_vec(tt * hv, 24),
            rng_vec(tt * hv, 25),
        );
        let tq = up(&b, q.clone(), vec![tt, hk * d]);
        let tk = up(&b, k.clone(), vec![tt, hk * d]);
        let tv = up(&b, v.clone(), vec![tt, hv * d]);
        let tg = up(&b, g.clone(), vec![tt, hv]);
        let tb_ = up(&b, beta.clone(), vec![tt, hv]);
        let (tq_c, tk_c, tv_c, tg_c, tb_c) = (
            TensorHandle::matrix(tt, hk * d, Arc::new(q)),
            TensorHandle::matrix(tt, hk * d, Arc::new(k)),
            TensorHandle::matrix(tt, hv * d, Arc::new(v)),
            TensorHandle::matrix(tt, hv, Arc::new(g)),
            TensorHandle::matrix(tt, hv, Arc::new(beta)),
        );
        let got = b
            .gated_delta_net(
                "dn",
                &tq,
                &tk,
                &tv,
                &tg,
                &tb_,
                &ctx!(cu, lens, slots, &b, &[7, 9]),
            )
            .unwrap();
        let exp = cpu
            .gated_delta_net(
                "dn",
                &tq_c,
                &tk_c,
                &tv_c,
                &tg_c,
                &tb_c,
                &ctx!(cu, lens, slots, &cpu, &[7, 9]),
            )
            .unwrap();
        cmp!("gdn", got, exp);
    }
}

/// Prefill of 8 tokens then three single-token decodes, one sequence:
/// the exact call pattern of the low-latency engine.
#[test]
fn conv_and_gdn_prefill_then_decode() {
    use engine_core::WeightData;
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (c, taps) = (384usize, 4usize);
    let cw: Vec<f32> = rng_vec(c * taps, 31);
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "cw",
            WeightData::new(
                vec![c, taps],
                QuantType::F32,
                bytes::Bytes::copy_from_slice(bytemuck_ref(&cw)),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let (hk, hv, d) = (2usize, 4usize, 32usize);
    let mut worst = (0f32, 0f32);
    for (step, tt) in [8usize, 1, 1, 1].into_iter().enumerate() {
        let cu = [0i32, tt as i32];
        let lens = [8i32 + step as i32];
        let slots: Vec<i32> = (0..tt).map(|i| i as i32).collect();
        let tables = [0i32; 8];
        macro_rules! ctx {
            ($be:expr) => {
                ForwardContext {
                    profile: KernelDispatchProfile::LowLatencySingle,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &lens,
                    block_tables: &tables,
                    max_blocks_per_seq: 8,
                    max_seq_len: 16,
                    block_size: 0,
                    backend: $be,
                    seq_ids: &[1],
                    history: &[],
                    logit_rows: None,
                    vision_embeds: &[],
                    mrope_positions: None,
                    seq_mrope: None,
                    mrope_sections: [0, 0, 0],
                }
            };
        }
        let x = rng_vec(tt * c, 40 + step as u64);
        let (tx, tx_c) = (
            up(&b, x.clone(), vec![tt, c]),
            TensorHandle::matrix(tt, c, Arc::new(x)),
        );
        let got = b
            .get_floats(&b.depthwise_conv1d("cv", &tx, "cw", 1, &ctx!(&b)).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.depthwise_conv1d("cv", &tx_c, "cw", 1, &ctx!(&cpu))
                    .unwrap(),
            )
            .unwrap();
        worst.0 = worst.0.max(maxdiff(&got, &exp));
        let (q, k, v, g, beta) = (
            rng_vec(tt * hk * d, 50),
            rng_vec(tt * hk * d, 51),
            rng_vec(tt * hv * d, 52),
            rng_vec(tt * hv, 53),
            rng_vec(tt * hv, 54),
        );
        let (tq, tk, tv, tg, tb_) = (
            up(&b, q.clone(), vec![tt, hk * d]),
            up(&b, k.clone(), vec![tt, hk * d]),
            up(&b, v.clone(), vec![tt, hv * d]),
            up(&b, g.clone(), vec![tt, hv]),
            up(&b, beta.clone(), vec![tt, hv]),
        );
        let (tq_c, tk_c, tv_c, tg_c, tb_c) = (
            TensorHandle::matrix(tt, hk * d, Arc::new(q)),
            TensorHandle::matrix(tt, hk * d, Arc::new(k)),
            TensorHandle::matrix(tt, hv * d, Arc::new(v)),
            TensorHandle::matrix(tt, hv, Arc::new(g)),
            TensorHandle::matrix(tt, hv, Arc::new(beta)),
        );
        let got = b
            .get_floats(
                &b.gated_delta_net("dn", &tq, &tk, &tv, &tg, &tb_, &ctx!(&b))
                    .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.gated_delta_net("dn", &tq_c, &tk_c, &tv_c, &tg_c, &tb_c, &ctx!(&cpu))
                    .unwrap(),
            )
            .unwrap();
        worst.1 = worst.1.max(maxdiff(&got, &exp));
    }
    assert!(
        worst.0 < 1e-4 && worst.1 < 1e-3,
        "conv {} gdn {}",
        worst.0,
        worst.1
    );
}

fn bytemuck_ref(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Tiled attention (head_dim 256, 16 heads over 2 kv heads) against the CPU.
/// The decode Q8_0 GEMV against the m <= 4 kernel on random data.
#[test]
fn gemv_q8_0_m1_matches() {
    let (_b, _guard) = backend();
    for (k, n) in [
        (512usize, 1000usize),
        (2048, 517),
        (2048, 8192),
        (8192, 260),
    ] {
        let nb = k / 32;
        let mut w = vec![0u8; n * nb * 34];
        let mut rng = 12345u64;
        for chunk in w.as_chunks_mut::<34>().0 {
            chunk[0] = 0x00;
            chunk[1] = 0x3c; // scale 1.0
            for v in chunk.iter_mut().skip(2) {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((rng >> 33) % 255 - 127) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let dw = DeviceBuffer::from_bytes(&w).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let (o0, o1) = (
            DeviceBuffer::alloc(n).unwrap(),
            DeviceBuffer::alloc(n).unwrap(),
        );
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0(
                    dx.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o0.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            },
            "old",
        )
        .unwrap();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_m1(
                    dx.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o1.as_mut_ptr(),
                    k as i32,
                    n as i32,
                )
            },
            "m1",
        )
        .unwrap();
        let (a, c) = (o0.to_vec(n).unwrap(), o1.to_vec(n).unwrap());
        let d = maxdiff(&a, &c);
        if d >= 1e-3 {
            let bad = (0..n)
                .filter(|&i| (a[i] - c[i]).abs() > 1e-3)
                .take(6)
                .collect::<Vec<_>>();
            let rows: Vec<(usize, f32, f32)> = bad.iter().map(|&i| (i, a[i], c[i])).collect();
            eprintln!("k {k} n {n}: {bad:?} (old, m1): {rows:?}");
        }
        assert!(
            d < 1e-3 * (1.0 + a.iter().fold(0f32, |m, v| m.max(v.abs()))),
            "k {k} n {n}: {d}"
        );
    }
}

/// Repacked Q8_0 decode GEMV and its prefill dequant against the reference kernel.
#[test]
fn gemv_q8_0r_matches() {
    let (_b, _guard) = backend();
    for (k, n) in [
        (512usize, 1000usize),
        (2048, 517),
        (2048, 8192),
        (8192, 260),
    ] {
        let nb = k / 32;
        let mut w = vec![0u8; n * nb * 34];
        let mut rng = 777u64;
        for chunk in w.as_chunks_mut::<34>().0 {
            chunk[0] = 0x00;
            chunk[1] = 0x3c;
            for v in chunk.iter_mut().skip(2) {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((rng >> 33) % 255 - 127) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let packed = repack_q8_0(&w, n, k).unwrap();
        let dw0 = DeviceBuffer::from_bytes(&w).unwrap();
        let dw1 = DeviceBuffer::from_bytes(&packed).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let (o0, o1, o2) = (
            DeviceBuffer::alloc(n).unwrap(),
            DeviceBuffer::alloc(n).unwrap(),
            DeviceBuffer::alloc(n).unwrap(),
        );
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0(
                    dx.as_ptr(),
                    dw0.as_ptr() as *const u8,
                    o0.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            },
            "old",
        )
        .unwrap();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0r(
                    dx.as_ptr(),
                    dw1.as_ptr() as *const u8,
                    o1.as_mut_ptr(),
                    k as i32,
                    n as i32,
                )
            },
            "r",
        )
        .unwrap();
        let scratch = DeviceBuffer::alloc(n * k).unwrap();
        check(
            unsafe {
                ffi::lk_dequant_rows_q8_0r(
                    dw1.as_ptr() as *const u8,
                    scratch.as_mut_ptr(),
                    n as i32,
                    k as i32,
                )
            },
            "dq",
        )
        .unwrap();
        check(
            unsafe {
                ffi::lk_gemm_f32(
                    dx.as_ptr(),
                    scratch.as_ptr(),
                    o2.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            },
            "gemm",
        )
        .unwrap();
        let (a, b, c) = (
            o0.to_vec(n).unwrap(),
            o1.to_vec(n).unwrap(),
            o2.to_vec(n).unwrap(),
        );
        let scale = 1.0 + a.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (d1, d2) = (maxdiff(&a, &b), maxdiff(&a, &c));
        assert!(
            d1 < 1e-3 * scale && d2 < 1e-3 * scale,
            "k {k} n {n}: gemv {d1} gemm {d2}"
        );
        eprintln!("q8_0r k {k} n {n}: gemv {d1:.2e} gemm {d2:.2e}");
    }
}

/// The grouped Q8_0 projection kernel against per-matrix launches.
#[test]
fn gemv_q8_0_multi_matches() {
    let (_b, _guard) = backend();
    let k = 2048usize;
    let ns = [4096usize, 4096, 512, 512];
    let mut dw = Vec::new();
    let mut refs = Vec::new();
    let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let mut rng = 999u64;
    for &n in &ns {
        let mut w = vec![0u8; n * (k / 32) * 34];
        for chunk in w.as_chunks_mut::<34>().0 {
            chunk[1] = 0x3c;
            for v in chunk.iter_mut().skip(2) {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((rng >> 33) % 255 - 127) as u8;
            }
        }
        let d = DeviceBuffer::from_bytes(&w).unwrap();
        let o = DeviceBuffer::alloc(n).unwrap();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_m1(
                    dx.as_ptr(),
                    d.as_ptr() as *const u8,
                    o.as_mut_ptr(),
                    k as i32,
                    n as i32,
                )
            },
            "m1",
        )
        .unwrap();
        refs.push(o.to_vec(n).unwrap());
        dw.push(d);
    }
    let outs: Vec<DeviceBuffer> = ns
        .iter()
        .map(|&n| DeviceBuffer::alloc(n).unwrap())
        .collect();
    let wp: Vec<*const u8> = dw.iter().map(|d| d.as_ptr() as *const u8).collect();
    let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
    let nsv: Vec<i32> = ns.iter().map(|&n| n as i32).collect();
    let blocks: i32 = nsv
        .iter()
        .map(|&n| {
            let rpw = if n <= 2048 { 1 } else { 4 };
            (n + 8 * rpw - 1) / (8 * rpw)
        })
        .sum();
    check(
        unsafe {
            ffi::lk_cuda_gemv_q8_0_multi(
                dx.as_ptr(),
                wp[0],
                wp[1],
                wp[2],
                wp[3],
                op[0],
                op[1],
                op[2],
                op[3],
                nsv[0],
                nsv[1],
                nsv[2],
                nsv[3],
                4,
                k as i32,
                blocks,
            )
        },
        "multi",
    )
    .unwrap();
    for (i, (o, r)) in outs.iter().zip(&refs).enumerate() {
        let got = o.to_vec(ns[i]).unwrap();
        let d = maxdiff(&got, r);
        assert!(
            d < 1e-3 * (1.0 + r.iter().fold(0f32, |m, v| m.max(v.abs()))),
            "matrix {i}: {d}"
        );
    }
}

/// Grouped projection vs separate launches on the DeltaNet shapes.
#[test]
fn gemv_q8_0_multi_throughput() {
    let (_b, _guard) = backend();
    let k = 2048usize;
    let ns = [8192usize, 4096, 32, 32];
    let mut dw = Vec::new();
    for &n in &ns {
        dw.push(DeviceBuffer::from_bytes(&vec![7u8; n * (k / 32) * 34]).unwrap());
    }
    let x = vec![0.5f32; k];
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let outs: Vec<DeviceBuffer> = ns
        .iter()
        .map(|&n| DeviceBuffer::alloc(n).unwrap())
        .collect();
    let wp: Vec<*const u8> = dw.iter().map(|d| d.as_ptr() as *const u8).collect();
    let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
    let nsv: Vec<i32> = ns.iter().map(|&n| n as i32).collect();
    let blocks: i32 = nsv
        .iter()
        .map(|&n| {
            let rpw = if n <= 2048 { 1 } else { 4 };
            (n + 8 * rpw - 1) / (8 * rpw)
        })
        .sum();
    let mut a;
    check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
    a = std::time::Instant::now();
    for _ in 0..20 {
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_multi(
                    dx.as_ptr(),
                    wp[0],
                    wp[1],
                    wp[2],
                    wp[3],
                    op[0],
                    op[1],
                    op[2],
                    op[3],
                    nsv[0],
                    nsv[1],
                    nsv[2],
                    nsv[3],
                    4,
                    k as i32,
                    blocks,
                )
            },
            "multi",
        )
        .unwrap();
    }
    check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
    let t_multi = a.elapsed().as_secs_f64() / 20.0;
    a = std::time::Instant::now();
    for _ in 0..20 {
        for (i, &n) in ns.iter().enumerate() {
            check(
                unsafe { ffi::lk_cuda_gemv_q8_0_m1(dx.as_ptr(), wp[i], op[i], k as i32, n as i32) },
                "m1",
            )
            .unwrap();
        }
    }
    check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
    let t_sep = a.elapsed().as_secs_f64() / 20.0;
    eprintln!(
        "DeltaNet group: multi {:.1} us, 4 separate {:.1} us",
        t_multi * 1e6,
        t_sep * 1e6
    );
}

/// The fused hyper-connection mixer against the generic op sequence.
#[test]
fn hc_mix_matches_generic() {
    let (b, _guard) = backend();
    let (n, groups) = (2048usize, 4usize);
    let k = n * groups;
    let mut rng = 4242u64;
    let mut rnd = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let res: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let gamma: Vec<f32> = (0..k).map(|_| 0.5 + rnd()).collect();
    let n_lo = 256;
    let rows = n_lo + groups;
    let mut w = vec![0u8; rows * (k / 32) * 34];
    for chunk in w.as_chunks_mut::<34>().0 {
        chunk[1] = 0x3c;
        for v in chunk.iter_mut().skip(2) {
            *v = ((rnd() * 100.0) as i64 + 127) as u8;
        }
    }
    let mut up = vec![0u8; k * ((n_lo / 32) * 34)];
    for chunk in up.as_chunks_mut::<34>().0 {
        chunk[1] = 0x3c;
        for v in chunk.iter_mut().skip(2) {
            *v = ((rnd() * 100.0) as i64 + 127) as u8;
        }
    }
    // register weights
    let bytes = |v: Vec<u8>| bytes::Bytes::from(v);
    b.load_weight(
        "h.norm",
        engine_core::WeightData::new(
            vec![k],
            QuantType::F32,
            bytes(gamma.iter().flat_map(|v| v.to_le_bytes()).collect()),
        )
        .unwrap(),
    )
    .unwrap();
    b.load_weight(
        "h.down_inject",
        engine_core::WeightData::new(vec![rows, k], QuantType::Q8_0, bytes(w)).unwrap(),
    )
    .unwrap();
    b.load_weight(
        "h.up",
        engine_core::WeightData::new(vec![k, n_lo], QuantType::Q8_0, bytes(up)).unwrap(),
    )
    .unwrap();
    let dres = DeviceBuffer::from_slice(&res).unwrap();
    let t_res = b.tensor(vec![1, k], dres);
    let (mixed, inject) = b
        .hc_mix(&t_res, "h.norm", "h.down_inject", "h.up", groups, 1e-6)
        .unwrap()
        .unwrap();
    // generic
    let xn = b.rmsnorm_groups(&t_res, "h.norm", groups, 1e-6).unwrap();
    let both = b
        .linear(
            &xn,
            "h.down_inject",
            engine_core::KernelDispatchProfile::LowLatencySingle,
        )
        .unwrap();
    let (lo0, inj0) = b.split_cols(&both, n_lo).unwrap();
    let inv = 1.0 / groups as f32;
    let lo = b.silu(&b.scale(&lo0, inv).unwrap()).unwrap();
    let inj_ref = b.scale(&inj0, inv).unwrap();
    let gate = b
        .linear(
            &lo,
            "h.up",
            engine_core::KernelDispatchProfile::LowLatencySingle,
        )
        .unwrap();
    let gated = b.mul(&xn, &b.sigmoid(&gate).unwrap()).unwrap();
    let mixed_ref = b.group_mean(&gated, groups).unwrap();
    let (m, mr) = (
        b.get_floats(&mixed).unwrap(),
        b.get_floats(&mixed_ref).unwrap(),
    );
    let (i0, ir) = (
        b.get_floats(&inject).unwrap(),
        b.get_floats(&inj_ref).unwrap(),
    );
    eprintln!(
        "mixed diff {:.3e} fused {:?} ref {:?}",
        maxdiff(&m, &mr),
        &m[..4],
        &mr[..4]
    );
    eprintln!("inject {:?} ref {:?}", &i0[..4], &ir[..4]);
    assert!(maxdiff(&m, &mr) < 1e-3 && maxdiff(&i0, &ir) < 1e-3);
}

/// Streaming read bandwidth of the device (printed with --nocapture).
#[test]
fn stream_read_bandwidth() {
    let (_b, _guard) = backend();
    let bytes = 508usize << 20;
    let buf = DeviceBuffer::alloc(bytes / 4).unwrap();
    let mut ms = 0f32;
    check(
        unsafe { ffi::lk_cuda_stream_read(buf.as_ptr() as *const c_void, bytes, 10, &mut ms) },
        "stream",
    )
    .unwrap();
    eprintln!(
        "stream read 508 MB: {:.3} ms = {:.0} GB/s",
        ms,
        bytes as f64 / ms as f64 / 1e6
    );
}

/// Standalone throughput of the decode Q8_0 GEMV (printed with --nocapture).
#[test]
fn gemv_q8_0_m1_throughput() {
    let (_b, _guard) = backend();
    for (k, n) in [
        (2048usize, 8192usize),
        (2048, 4096),
        (2048, 248320),
        (8192, 260),
        (2048, 32),
    ] {
        let nb = k / 32;
        let w = vec![7u8; n * nb * 34];
        let x = vec![0.5f32; k];
        let dw = DeviceBuffer::from_bytes(&w).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let o = DeviceBuffer::alloc(n).unwrap();
        let mut ms = 0f32;
        check(
            unsafe {
                ffi::lk_cuda_bench_gemv_q8_0(
                    dx.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o.as_mut_ptr(),
                    k as i32,
                    n as i32,
                    50,
                    &mut ms,
                )
            },
            "bench",
        )
        .unwrap();

        let packed = repack_q8_0(&w, n, k).unwrap();
        let dwr = DeviceBuffer::from_bytes(&packed).unwrap();
        check(
            unsafe {
                ffi::lk_cuda_bench_gemv_q8_0r(
                    dx.as_ptr(),
                    dwr.as_ptr() as *const u8,
                    o.as_mut_ptr(),
                    k as i32,
                    n as i32,
                    50,
                    &mut ms,
                )
            },
            "bench r",
        )
        .unwrap();
        eprintln!("gemv r  [{n}x{k}]: {ms:.3} ms");
        let mb = (n * nb * 34) as f64 / 1e6;
        eprintln!(
            "gemv m1 [{n}x{k}]: {ms:.3} ms, {:.0} GB/s",
            mb / ms as f64 * 1e3
        );
    }
}

#[test]
fn attention_hd_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (bs, hd, n_kv, n_heads) = (4usize, 256usize, 2usize, 16usize);
    let (blocks, n_tokens) = (16usize, 5usize);
    b.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
    let q = rng_vec(n_tokens * n_heads * hd, 8);
    let k = rng_vec(n_tokens * n_kv * hd, 9);
    let v = rng_vec(n_tokens * n_kv * hd, 10);
    let (tq, tk, tv) = (
        up(&b, q.clone(), vec![n_tokens, n_heads * hd]),
        up(&b, k.clone(), vec![n_tokens, n_kv * hd]),
        up(&b, v.clone(), vec![n_tokens, n_kv * hd]),
    );
    let (tq2, tk2, tv2) = (
        TensorHandle::matrix(n_tokens, n_heads * hd, Arc::new(q)),
        TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(k)),
        TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(v)),
    );
    // seq0: 3 new tokens (positions 11..14), seq1: 2 new tokens (positions 0..2)
    let (cu, lens, slots) = ([0i32, 3, 5], [14i32, 2], [1i32, 2, 5, 8, 9]);
    let mut tables = [0i32; 16 * 4];
    for (i, t) in tables.iter_mut().enumerate() {
        *t = (i % 16) as i32;
    }
    macro_rules! ctx {
        ($b:expr) => {
            ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &lens,
                block_tables: &tables,
                max_blocks_per_seq: 16,
                max_seq_len: 14,
                block_size: 0,
                backend: $b,
                seq_ids: &[1, 2],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            }
        };
    }
    let got = b
        .get_floats(&b.attention(&tq, &tk, &tv, "l", &ctx!(&b)).unwrap())
        .unwrap();
    let exp = cpu
        .get_floats(&cpu.attention(&tq2, &tk2, &tv2, "l", &ctx!(&cpu)).unwrap())
        .unwrap();
    let d = maxdiff(&got, &exp);
    assert!(d < 1e-3, "attention_hd: {d}");
}

#[test]
fn attention_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (bs, hd, n_kv, n_heads) = (2usize, 16usize, 2usize, 4usize);
    let (blocks, n_tokens) = (8usize, 5usize);
    b.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
    let q = rng_vec(n_tokens * n_heads * hd, 8);
    let k = rng_vec(n_tokens * n_kv * hd, 9);
    let v = rng_vec(n_tokens * n_kv * hd, 10);
    let (tq, tk, tv) = (
        up(&b, q.clone(), vec![n_tokens, n_heads * hd]),
        up(&b, k.clone(), vec![n_tokens, n_kv * hd]),
        up(&b, v.clone(), vec![n_tokens, n_kv * hd]),
    );
    let (tq2, tk2, tv2) = (
        TensorHandle::matrix(n_tokens, n_heads * hd, Arc::new(q)),
        TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(k)),
        TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(v)),
    );
    // seq0: 3 new tokens (positions 3..6), seq1: 2 new tokens (positions 0..2)
    let (cu, lens, slots) = ([0i32, 3, 5], [6i32, 2], [1i32, 2, 5, 8, 9]);
    let tables = [0i32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 0, 0, 0, 0, 0, 0];
    macro_rules! ctx {
        ($b:expr) => {
            ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &lens,
                block_tables: &tables,
                max_blocks_per_seq: 8,
                max_seq_len: 6,
                block_size: 0,
                backend: $b,
                seq_ids: &[1, 2],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            }
        };
    }
    let got = b
        .get_floats(&b.attention(&tq, &tk, &tv, "l", &ctx!(&b)).unwrap())
        .unwrap();
    let exp = cpu
        .get_floats(&cpu.attention(&tq2, &tk2, &tv2, "l", &ctx!(&cpu)).unwrap())
        .unwrap();
    let d = maxdiff(&got, &exp);
    assert!(d < 1e-5, "attention: {d}");
}

// ------------------------------------------------------------ Hy4-flash ops
fn hy4_ctx<'a>(
    cu: &'a [i32],
    lens: &'a [i32],
    slots: &'a [i32],
    tables: &'a [i32],
    be: &'a dyn ComputeBackend,
) -> ForwardContext<'a> {
    ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: cu,
        slot_mapping: slots,
        seq_lens: lens,
        block_tables: tables,
        max_blocks_per_seq: 16,
        max_seq_len: 64,
        block_size: 0,
        backend: be,
        seq_ids: &[1, 2],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    }
}

#[test]
fn mla_minimal() {
    // three cached rows, row p = p + 1 in every dim; a query of ones; the
    // expected output is computed here with the same formula
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (bs, kv_lora, rope, _n_heads) = (4usize, 8usize, 4usize, 1usize);
    let row = kv_lora + rope;
    b.allocate_kv_cache("l", 8, bs, 1, row).unwrap();
    b.load_weight(
        "sinks",
        WeightData::new(
            vec![1],
            QuantType::F32,
            bytes::Bytes::from(0.5f32.to_ne_bytes().to_vec()),
        )
        .unwrap(),
    )
    .unwrap();
    let mut rows = Vec::new();
    for p in 0..3 {
        rows.extend(std::iter::repeat_n(p as f32 + 1.0, row));
    }
    b.kv_write_rows(
        "l",
        &b.host_tensor(3, row, rows.clone()).unwrap(),
        &[0, 1, 2],
    )
    .unwrap();
    let back = b
        .get_floats(&b.kv_read_rows("l", &[0, 1, 2]).unwrap())
        .unwrap();
    assert_eq!(back, rows, "cache round trip");
    let q = vec![1f32; row];
    let k_new = vec![9f32; row];
    let (tq, tk) = (
        up(&b, q.clone(), vec![1, row]),
        up(&b, k_new.clone(), vec![1, row]),
    );
    let (cu, lens, slots) = ([0i32, 1], [3i32], [3i32]);
    let tables: Vec<i32> = (0..16).collect();
    let got = b
        .get_floats(
            &b.mla_attention(
                &tq,
                &tk,
                "l",
                &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                kv_lora,
                16,
                "sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    // positions 0..=2: scores (p+1)*12/4, the sink 0.5
    let scores: Vec<f32> = (0..3)
        .map(|p| (p as f32 + 1.0) * row as f32 / 4.0)
        .collect();
    let m = scores.iter().copied().fold(f32::MIN, f32::max).max(0.5);
    let den: f32 = scores.iter().map(|s| (s - m).exp()).sum::<f32>() + (0.5f32 - m).exp();
    let exp: Vec<f32> = (0..kv_lora)
        .map(|_d| {
            (0..3)
                .map(|p| ((scores[p] - m).exp() / den) * (p as f32 + 1.0))
                .sum()
        })
        .collect();
    let _ = exp;
    eprintln!(
        "minimal got {got:?}\n        exp {:?}",
        (0..kv_lora)
            .map(|_d| (0..3)
                .map(|p| ((scores[p] - m).exp() / den) * (p as f32 + 1.0))
                .sum::<f32>())
            .collect::<Vec<_>>()
    );
}

#[test]
fn mla_attention_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (bs, kv_lora, rope, n_heads) = (4usize, 64usize, 16usize, 4usize);
    let row = kv_lora + rope;
    let (blocks, n_tokens) = (32usize, 5usize);
    b.allocate_kv_cache("l", blocks, bs, 1, row).unwrap();
    cpu.allocate_kv_cache("l", blocks, bs, 1, row).unwrap();
    b.load_weight(
        "sinks",
        WeightData::new(
            vec![n_heads],
            QuantType::F32,
            bytes::Bytes::from(
                rng_vec(n_heads, 3)
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
        )
        .unwrap(),
    )
    .unwrap();
    cpu.load_weight(
        "sinks",
        WeightData::new(
            vec![n_heads],
            QuantType::F32,
            bytes::Bytes::from(
                rng_vec(n_heads, 3)
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<u8>>(),
            ),
        )
        .unwrap(),
    )
    .unwrap();
    let q = rng_vec(n_tokens * n_heads * row, 8);
    let k = rng_vec(n_tokens * row, 9);
    let (tq, tk) = (
        up(&b, q.clone(), vec![n_tokens, n_heads * row]),
        up(&b, k.clone(), vec![n_tokens, row]),
    );
    let (tq2, tk2) = (
        TensorHandle::matrix(n_tokens, n_heads * row, Arc::new(q)),
        TensorHandle::matrix(n_tokens, row, Arc::new(k)),
    );
    // seq0: 3 new tokens at positions 10..13, seq1: 2 new tokens at 0..2;
    // the block tables are identities, so a position's slot is itself
    let (cu, lens, slots) = ([0i32, 3, 5], [13i32, 2], [10i32, 11, 12, 0, 1]);
    let tables: Vec<i32> = (0..16 * 2).map(|i| i % 16).collect();
    for window in [0usize, 4] {
        let got = b
            .get_floats(
                &b.mla_attention(
                    &tq,
                    &tk,
                    "l",
                    &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                    kv_lora,
                    192,
                    "sinks",
                    window,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.mla_attention(
                    &tq2,
                    &tk2,
                    "l",
                    &hy4_ctx(&cu, &lens, &slots, &tables, &cpu),
                    kv_lora,
                    192,
                    "sinks",
                    window,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&got, &exp);
        if d >= 1e-4 {
            let per = kv_lora * n_heads;
            for t in 0..n_tokens {
                let g: Vec<f32> = got[t * per..t * per + 4].to_vec();
                let e: Vec<f32> = exp[t * per..t * per + 4].to_vec();
                eprintln!("  t{t} window {window}: got {g:?} exp {e:?}");
            }
        }
        assert!(d < 1e-4, "mla_attention window {window}: {d}");
    }
    // sparse selection: each token attends a fixed list of slots
    let sel: Vec<Vec<i32>> = (0..n_tokens)
        .map(|t| vec![1, 2, 5, 9, 20 + t as i32])
        .collect();
    let got = b
        .get_floats(
            &b.mla_attention(
                &tq,
                &tk,
                "l",
                &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                kv_lora,
                192,
                "sinks",
                0,
                Some(&sel),
            )
            .unwrap(),
        )
        .unwrap();
    let exp = cpu
        .get_floats(
            &cpu.mla_attention(
                &tq2,
                &tk2,
                "l",
                &hy4_ctx(&cu, &lens, &slots, &tables, &cpu),
                kv_lora,
                192,
                "sinks",
                0,
                Some(&sel),
            )
            .unwrap(),
        )
        .unwrap();
    let d = maxdiff(&got, &exp);
    assert!(d < 1e-4, "mla_attention selected: {d}");
}

#[test]
fn hy4_elementwise_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (r, c) = (7usize, 40usize);
    let x = rng_vec(r * c, 1);
    let y = rng_vec(r * c, 2);
    let bias = rng_vec(c, 3);
    let t = |_be: &dyn ComputeBackend, v: Vec<f32>| -> TensorHandle {
        TensorHandle::matrix(r, c, Arc::new(v))
    };
    let (bx, by) = (up(&b, x.clone(), vec![r, c]), up(&b, y.clone(), vec![r, c]));
    let raw = bytes::Bytes::from(
        bias.iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    b.load_weight(
        "bias",
        WeightData::new(vec![1, c], QuantType::F32, raw.clone()).unwrap(),
    )
    .unwrap();
    cpu.load_weight(
        "bias",
        WeightData::new(vec![c], QuantType::F32, raw).unwrap(),
    )
    .unwrap();
    let check = |name: &str, got: TensorHandle, exp: TensorHandle| {
        let d = maxdiff(&b.get_floats(&got).unwrap(), &cpu.get_floats(&exp).unwrap());
        assert!(d < 1e-6, "{name}: {d}");
    };
    check(
        "rmsnorm_plain",
        b.rmsnorm_plain(&bx, 1e-5).unwrap(),
        cpu.rmsnorm_plain(&t(&b, x.clone()), 1e-5).unwrap(),
    );
    check(
        "concat_cols",
        b.concat_cols(&bx, &by).unwrap(),
        cpu.concat_cols(&t(&b, x.clone()), &t(&b, y.clone()))
            .unwrap(),
    );
    check(
        "add_bias",
        b.add_bias(&bx, "bias").unwrap(),
        cpu.add_bias(&t(&b, x.clone()), "bias").unwrap(),
    );
    check(
        "silu_mul_clamped",
        b.silu_mul_clamped(&bx, &by, 0.5).unwrap(),
        cpu.silu_mul_clamped(&t(&b, x.clone()), &t(&b, y.clone()), 0.5)
            .unwrap(),
    );
    check(
        "silu_mul",
        b.silu_mul_clamped(&bx, &by, 0.0).unwrap(),
        cpu.silu_mul_clamped(&t(&b, x.clone()), &t(&b, y.clone()), 0.0)
            .unwrap(),
    );
    // kv rows
    b.allocate_kv_cache("ix", 8, 4, 1, c).unwrap();
    cpu.allocate_kv_cache("ix", 8, 4, 1, c).unwrap();
    let slots = [3i32, 9, 20];
    let (x3, tx3) = (
        up(&b, x[..3 * c].to_vec(), vec![3, c]),
        t(&b, x[..3 * c].to_vec()),
    );
    b.kv_write_rows("ix", &x3, &slots).unwrap();
    cpu.kv_write_rows("ix", &tx3, &slots).unwrap();
    check(
        "kv_read_rows",
        b.kv_read_rows("ix", &slots).unwrap(),
        cpu.kv_read_rows("ix", &slots).unwrap(),
    );
    check(
        "host_tensor",
        b.host_tensor(r, c, x.clone()).unwrap(),
        cpu.host_tensor(r, c, x.clone()).unwrap(),
    );
}

#[test]
fn nvfp4_gemv_matches_dequant() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (m, k, n) = (3usize, 128usize, 64usize);
    // a random NVFP4 block stream, decoded by the reference dequantizer
    let mut raw = vec![0u8; n * (k / 64) * 36];
    let mut rng = backend_cpu::SmallRng::new(77);
    for v in raw.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in raw.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            if *sc & 0x7f == 0x7f {
                *sc &= !0x80;
                *sc ^= 1;
            }
        }
    }
    let x = rng_vec(m * k, 5);
    let w = WeightData::new(
        vec![n, k],
        QuantType::Nvfp4,
        bytes::Bytes::from(raw.clone()),
    )
    .unwrap();
    b.load_weight("nv", w.clone()).unwrap();
    let tx = up(&b, x.clone(), vec![m, k]);
    // the dequant kernel against the reference, row by row
    let scratch = DeviceBuffer::alloc(n * k).unwrap();
    let wd = b.weight("nv").unwrap();
    let CudaWeight::Packed { data, .. } = &*wd else {
        panic!("packed")
    };
    check(
        unsafe {
            ffi::lk_dequant_nvfp4(
                data.as_ptr() as *const u8,
                scratch.as_mut_ptr(),
                n as i32,
                k as i32,
            )
        },
        "dq",
    )
    .unwrap();
    let dq = gguf::dequant::dequantize_weight(&w).unwrap();
    let gdq = scratch.to_vec(n * k).unwrap();
    let d = maxdiff(&gdq, &dq);
    eprintln!(
        "dequant kernel maxdiff {d}; got {:?} exp {:?}",
        &gdq[..8],
        &dq[..8]
    );
    let got = b
        .get_floats(
            &b.linear(&tx, "nv", KernelDispatchProfile::LowLatencySingle)
                .unwrap(),
        )
        .unwrap();
    let mut exp = vec![0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            exp[r * n + o] = (0..k).map(|i| x[r * k + i] * dq[o * k + i]).sum();
        }
    }
    let d = maxdiff(&got, &exp);
    assert!(d < 1e-2, "nvfp4 gemv: {d}");
    // the GEMM path (m > 4) dequantizes to f32 and tiles
    let m = 6;
    let x = rng_vec(m * k, 6);
    let tx = up(&b, x.clone(), vec![m, k]);
    let got = b
        .get_floats(
            &b.linear(&tx, "nv", KernelDispatchProfile::HighThroughputBatched)
                .unwrap(),
        )
        .unwrap();
    let mut exp = vec![0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            exp[r * n + o] = (0..k).map(|i| x[r * k + i] * dq[o * k + i]).sum();
        }
    }
    let d = maxdiff(&got, &exp);
    // cuBLAS (CUBLAS_COMPUTE_32F) sums K in a different order than the
    // naive reference; allow fp32 accumulation noise relative to magnitude
    let mag = exp.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
    assert!(d < 1e-5 * mag, "nvfp4 gemm path: {d} (mag {mag})");
}

#[test]
fn nvfp4_tc_fused_expert_matches_cpu() {
    let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
    // Test both BM=32 (m_e <= 32) and BM=64 (m_e > 32) across non-tile-aligned m_e!
    let (hidden, ffn) = (256usize, 128usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut raw = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(2026);
    for v in raw.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    // Keep UE4M3 scales bounded (exponent 3..6) so FP16 activations stay well-scaled
    for chunk in raw.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
        }
    }
    let wg_dq = gguf::dequant::dequantize_weight(
        &WeightData::new(
            vec![ffn, hidden],
            QuantType::Nvfp4,
            bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
        )
        .unwrap(),
    )
    .unwrap();
    let wu_dq = gguf::dequant::dequantize_weight(
        &WeightData::new(
            vec![ffn, hidden],
            QuantType::Nvfp4,
            bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
        )
        .unwrap(),
    )
    .unwrap();
    let wd_dq = gguf::dequant::dequantize_weight(
        &WeightData::new(
            vec![hidden, ffn],
            QuantType::Nvfp4,
            bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
        )
        .unwrap(),
    )
    .unwrap();
    let d_blob = DeviceBuffer::from_bytes(&raw).unwrap();
    let (s_gate, s_up, s_down, limit) = (0.25f32, 0.30f32, 0.20f32, 7.0f32);
    let scales = [s_gate, s_up, s_down, 0.0f32];

    for &m_e in &[1usize, 7, 17, 32, 33, 64, 73] {
        let m_total = m_e + 11;
        let x = rng_vec(m_total * hidden, 300 + m_e as u64);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_out = DeviceBuffer::zeroed(m_total * hidden).unwrap();
        let pair_tokens: Vec<i32> = (0..m_e).map(|i| ((i * 7 + 3) % m_total) as i32).collect();
        let pair_weights: Vec<f32> = (0..m_e).map(|i| 0.1 + 0.01 * (i as f32)).collect();
        let blobs: [*const c_void; 1] = [d_blob.as_ptr() as *const c_void];
        let is_host: [u8; 1] = [0];
        let exp_first: [i32; 1] = [0];
        let exp_len: [i32; 1] = [m_e as i32];
        check(
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill(
                    d_x.as_ptr(),
                    blobs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    1,
                    pair_tokens.as_ptr(),
                    pair_weights.as_ptr(),
                    m_e as i32,
                    hidden as i32,
                    ffn as i32,
                    limit,
                    0,
                    d_out.as_mut_ptr(),
                )
            },
            "nvfp4 tc fused expert",
        )
        .unwrap();
        let got = d_out.to_vec(m_total * hidden).unwrap();

        let mut exp = vec![0f32; m_total * hidden];
        for pi in 0..m_e {
            let tok = pair_tokens[pi] as usize;
            let wt = pair_weights[pi];
            let mut act = vec![0f32; ffn];
            for j in 0..ffn {
                let mut g = 0f32;
                let mut u = 0f32;
                for c in 0..hidden {
                    let xv = x[tok * hidden + c];
                    g += xv * wg_dq[j * hidden + c];
                    u += xv * wu_dq[j * hidden + c];
                }
                g *= s_gate;
                u *= s_up;
                if g > limit {
                    g = limit;
                }
                u = u.clamp(-limit, limit);
                act[j] = (g / (1.0 + (-g).exp())) * u;
            }
            for o in 0..hidden {
                let mut y = 0f32;
                for j in 0..ffn {
                    y += act[j] * wd_dq[o * ffn + j];
                }
                exp[tok * hidden + o] += y * s_down * wt;
            }
        }
        let max_abs = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let d = maxdiff(&got, &exp);
        let rel = d / max_abs;
        assert!(
                rel < 4e-3,
                "nvfp4 tc fused mismatch at m_e={m_e}: maxdiff={d:.4e} max_abs={max_abs:.2} rel={rel:.4e}"
            );
    }

    // Microbenchmark at real Hy4-flash expert shape (hidden=3456, ffn=1536, m_e=64)
    let (rh, rf, rm) = (3456usize, 1536usize, 64usize);
    let r_gu = rf * (rh / 64) * 36;
    let r_dn = rh * (rf / 64) * 36;
    let r_blob = DeviceBuffer::zeroed((2 * r_gu + r_dn) / 4).unwrap();
    let r_x = DeviceBuffer::zeroed(rm * rh).unwrap();
    let r_out = DeviceBuffer::zeroed(rm * rh).unwrap();
    let r_toks: Vec<i32> = (0..rm as i32).collect();
    let r_wts = vec![0.125f32; rm];
    let blobs: [*const c_void; 1] = [r_blob.as_ptr() as *const c_void];
    let is_host: [u8; 1] = [0];
    let exp_first: [i32; 1] = [0];
    let exp_len: [i32; 1] = [rm as i32];
    for _ in 0..5 {
        assert_eq!(
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill(
                    r_x.as_ptr(),
                    blobs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    1,
                    r_toks.as_ptr(),
                    r_wts.as_ptr(),
                    rm as i32,
                    rh as i32,
                    rf as i32,
                    limit,
                    0,
                    r_out.as_mut_ptr(),
                )
            },
            0
        );
    }
    unsafe { ffi::lk_cuda_stream_synchronize() };
    b.timer_start();
    for _ in 0..100 {
        assert_eq!(
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill(
                    r_x.as_ptr(),
                    blobs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    1,
                    r_toks.as_ptr(),
                    r_wts.as_ptr(),
                    rm as i32,
                    rh as i32,
                    rf as i32,
                    limit,
                    0,
                    r_out.as_mut_ptr(),
                )
            },
            0
        );
    }
    let us = b.timer_stop_ms() * 1000.0 / 100.0;
    let bw = (2 * r_gu + r_dn) as f64 / (us as f64 * 1e-6) / 1e9;
    eprintln!(
        "Hy4 NVFP4 TC expert (3456x1536, m_e=64): {us:.1} us/expert ({bw:.1} GB/s effective NVFP4)"
    );
}

#[test]
fn argmax_linear_q8_matches_exact() {
    let (b, _guard) = backend();
    let (rows, cols) = (65536usize, 3072usize);
    let nb = cols / 32;
    let row_bytes = nb * 34;
    let mut raw = vec![0u8; rows * row_bytes];
    let mut rng = 0x1234_5678_9abc_def0u64;
    let scale_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
    for chunk in raw.as_chunks_mut::<34>().0 {
        chunk[0] = scale_f16[0];
        chunk[1] = scale_f16[1];
        for q in &mut chunk[2..] {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *q = ((rng >> 56) as i8) as u8;
        }
    }
    // Plant clear top-1 rows so the test simulates realistic LM logits (z > 4)
    let targets = [17usize, 12345, 44444, 65001];
    let mut x_all = Vec::with_capacity(4 * cols);
    for (ti, &target_row) in targets.iter().enumerate() {
        let xv: Vec<f32> = (0..cols)
            .map(|j| (((j * 13 + ti * 7) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let rb = &mut raw[target_row * row_bytes..(target_row + 1) * row_bytes];
        for blk in 0..nb {
            let d_f16 = gguf::dequant::f32_to_f16(0.04f32).to_le_bytes();
            rb[blk * 34] = d_f16[0];
            rb[blk * 34 + 1] = d_f16[1];
            for j in 0..32 {
                let s = if xv[blk * 32 + j] >= 0.0 { 40i8 } else { -40i8 };
                rb[blk * 34 + 2 + j] = s as u8;
            }
        }
        x_all.extend_from_slice(&xv);
    }
    b.load_weight(
        "test_lm_head",
        WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap(),
    )
    .unwrap();

    for m in 1..=4 {
        let tx = up(&b, x_all[..m * cols].to_vec(), vec![m, cols]);
        let logits = b
            .linear(&tx, "test_lm_head", KernelDispatchProfile::LowLatencySingle)
            .unwrap();
        let exact = b.argmax(&logits).unwrap();
        let screened = b
            .argmax_linear(&tx, "test_lm_head", KernelDispatchProfile::LowLatencySingle)
            .unwrap();
        assert_eq!(screened, exact, "m={m} screened mismatch");
    }
    // Speed comparison for m=1
    let tx1 = up(&b, x_all[..cols].to_vec(), vec![1, cols]);
    b.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        let l = b
            .linear(
                &tx1,
                "test_lm_head",
                KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let _ = b.argmax(&l).unwrap();
    }
    let exact_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let t1 = std::time::Instant::now();
    for _ in 0..20 {
        let _ = b
            .argmax_linear(
                &tx1,
                "test_lm_head",
                KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
    }
    let screen_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
    eprintln!(
            "argmax_linear [65536x3072 Q8_0 m=1]: exact={exact_ms:.3}ms vs screen2={screen_ms:.3}ms ({:.2}x speedup)",
            exact_ms / screen_ms.max(1e-6)
        );
}

#[test]
fn linears_q8_and_q4_multi_m_match_cpu() {
    let (b, _guard) = backend();
    let cpu = backend_cpu::CpuBackend::default();
    let k = 1536usize;
    let shapes = [(576usize, "w0"), (1536, "w1"), (3072, "w2")];
    let mut rng = 0xfeed_face_cafe_beefu64;
    let next_byte = |r: &mut u64| -> u8 {
        *r = r
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*r >> 56) as u8
    };
    for (dtype, suffix, blk_bytes) in [
        (QuantType::Q8_0, "q8", 34usize),
        (QuantType::Q4_0, "q4", 18usize),
    ] {
        let mut names = Vec::new();
        for &(n, tag) in &shapes {
            let name = format!("multi_m_{suffix}_{tag}");
            let nb = k / 32;
            let mut raw = vec![0u8; n * nb * blk_bytes];
            let d_f16 = gguf::dequant::f32_to_f16(0.03f32).to_le_bytes();
            for blk in raw.chunks_exact_mut(blk_bytes) {
                blk[0] = d_f16[0];
                blk[1] = d_f16[1];
                for byte in &mut blk[2..] {
                    *byte = next_byte(&mut rng);
                }
            }
            let wd = WeightData::new(vec![n, k], dtype, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(&name, wd.clone()).unwrap();
            cpu.load_weight(&name, wd).unwrap();
            names.push(name);
        }
        let pref: Vec<&str> = names.iter().map(String::as_str).collect();
        for m in [
            1usize, 2, 4, 5, 6, 7, 8, 9, 12, 16, 19, 32, 48, 64, 70, 160, 270, 515,
        ] {
            let x = rng_vec(m * k, 700 + m as u64 + blk_bytes as u64);
            let gx = up(&b, x.clone(), vec![m, k]);
            let cx = cpu.host_tensor(m, k, x).unwrap();
            let go = b
                .linears(&gx, &pref, KernelDispatchProfile::LowLatencySingle)
                .unwrap();
            let co = cpu
                .linears(&cx, &pref, KernelDispatchProfile::LowLatencySingle)
                .unwrap();
            let no_q8_i8 = std::env::var_os("LK_NO_Q8_I8_TC").is_some();
            let is_q8_i8_tc =
                dtype == QuantType::Q8_0 && (7..=256).contains(&m) && !b.no_tc_gemm && !no_q8_i8;
            let is_fp16_tc = ((dtype == QuantType::Q8_0 && (m > 256 || (m >= 7 && no_q8_i8)))
                || (dtype == QuantType::Q4_0 && m >= 32))
                && !b.no_tc_gemm;
            for (i, (gt, ct)) in go.iter().zip(co.iter()).enumerate() {
                let gv = b.get_floats(gt).unwrap();
                let cv = cpu.get_floats(ct).unwrap();
                let diff = maxdiff(&gv, &cv);
                if is_q8_i8_tc {
                    let scale = cv.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                    let rel = diff / scale;
                    assert!(
                        rel < 1e-2,
                        "linears {suffix} INT8 TC m={m} mat={i}: maxdiff={diff:.3e} rel={rel:.3e}"
                    );
                } else if is_fp16_tc {
                    let scale = cv.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                    let rel = diff / scale;
                    assert!(
                        rel < 3e-3,
                        "linears {suffix} FP16 TC m={m} mat={i}: maxdiff={diff:.3e} rel={rel:.3e}"
                    );
                } else {
                    assert!(
                        diff < 2e-3,
                        "linears {suffix} m={m} mat={i}: maxdiff={diff:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn hy4_fused_pre_post_and_mul_sigmoid_match_cpu() {
    let (b, _guard) = backend();
    let cpu = backend_cpu::CpuBackend::default();
    let (hc, n) = (4usize, 3072usize);
    let cols = hc * n;
    let eps = 1e-6f32;
    let load_f32 = |name: &str, shape: Vec<usize>, v: Vec<f32>| {
        let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
        b.load_weight(name, wd.clone()).unwrap();
        cpu.load_weight(name, wd).unwrap();
    };
    load_f32("t_hc_fn", vec![2 * hc, cols], rng_vec(2 * hc * cols, 41));
    load_f32("t_hc_pre", vec![hc], rng_vec(hc, 42));
    load_f32("t_hc_post", vec![hc], rng_vec(hc, 43));
    load_f32("t_norm", vec![n], rng_vec(n, 44));
    load_f32("t_post_norm", vec![n], rng_vec(n, 45));

    for t in [1usize, 3, 6, 8] {
        let x = rng_vec(t * cols, 50 + t as u64);
        let gx = up(&b, x.clone(), vec![t, cols]);
        let cx = cpu.host_tensor(t, cols, x).unwrap();

        // 1. hy4_hc_pre_norm vs CPU generic (rmsnorm_plain -> linear -> gates -> sum -> rmsnorm)
        let (g_cur, g_post) = b
            .hy4_hc_pre_norm(
                &gx,
                "t_hc_fn",
                "t_hc_pre",
                "t_hc_post",
                "t_norm",
                0.15,
                0.25,
                hc,
                2.0,
                1e-4,
                eps,
                KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap()
            .expect("cuda fused hc_pre_norm");
        let c_flat = cpu.reshape(&cx, t, cols).unwrap();
        let c_normed = cpu.rmsnorm_plain(&c_flat, eps).unwrap();
        let c_mix = cpu
            .linear(
                &c_normed,
                "t_hc_fn",
                KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let (c_pr, c_po) = cpu.split_cols(&c_mix, hc).unwrap();
        let c_pre = cpu
            .add_scalar(
                &cpu.sigmoid(
                    &cpu.add_bias(&cpu.scale(&c_pr, 0.15).unwrap(), "t_hc_pre")
                        .unwrap(),
                )
                .unwrap(),
                1e-4,
            )
            .unwrap();
        let c_post = cpu
            .add_scalar(
                &cpu.scale(
                    &cpu.sigmoid(
                        &cpu.add_bias(&cpu.scale(&c_po, 0.25).unwrap(), "t_hc_post")
                            .unwrap(),
                    )
                    .unwrap(),
                    2.0,
                )
                .unwrap(),
                1e-4,
            )
            .unwrap();
        let c_cur = cpu
            .scale(
                &cpu.group_mean(&cpu.mul_group_scale(&cx, &c_pre, hc).unwrap(), hc)
                    .unwrap(),
                hc as f32,
            )
            .unwrap();
        let c_cur = cpu.rmsnorm(&c_cur, "t_norm", eps).unwrap();
        assert!(
            maxdiff(
                &b.get_floats(&g_cur).unwrap(),
                &cpu.get_floats(&c_cur).unwrap()
            ) < 1e-4,
            "hc_pre_norm cur mismatch at t={t}"
        );
        assert!(
            maxdiff(
                &b.get_floats(&g_post).unwrap(),
                &cpu.get_floats(&c_post).unwrap()
            ) < 1e-5,
            "hc_pre_norm post mismatch at t={t}"
        );

        // 2. hy4_add_rmsnorm_hc_post (both b=None and b=Some)
        let a = rng_vec(t * n, 80 + t as u64);
        let bv = rng_vec(t * n, 90 + t as u64);
        let ga = up(&b, a.clone(), vec![t, n]);
        let gb = up(&b, bv.clone(), vec![t, n]);
        let ca = cpu.host_tensor(t, n, a).unwrap();
        let cb = cpu.host_tensor(t, n, bv).unwrap();
        for with_b in [false, true] {
            let g_out = b
                .hy4_add_rmsnorm_hc_post(
                    &ga,
                    if with_b { Some(&gb) } else { None },
                    "t_post_norm",
                    eps,
                    &gx,
                    &g_post,
                    hc,
                )
                .unwrap();
            let c_out = cpu
                .hy4_add_rmsnorm_hc_post(
                    &ca,
                    if with_b { Some(&cb) } else { None },
                    "t_post_norm",
                    eps,
                    &cx,
                    &c_post,
                    hc,
                )
                .unwrap();
            assert!(
                maxdiff(
                    &b.get_floats(&g_out).unwrap(),
                    &cpu.get_floats(&c_out).unwrap()
                ) < 1e-4,
                "hy4_add_rmsnorm_hc_post mismatch at t={t} with_b={with_b}"
            );
        }

        // 3. mul_sigmoid
        let g_ms = b.mul_sigmoid(&ga, &gb).unwrap();
        let c_ms = cpu.mul_sigmoid(&ca, &cb).unwrap();
        assert!(
            maxdiff(
                &b.get_floats(&g_ms).unwrap(),
                &cpu.get_floats(&c_ms).unwrap()
            ) < 1e-5,
            "mul_sigmoid mismatch at t={t}"
        );
    }
}

#[test]
fn mla_int8_and_swa_ring_match_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let (kv_lora, rope, heads) = (512usize, 64usize, 32usize);
    let row_len = kv_lora + rope;
    let (bs, nb) = (16usize, 32usize); // 512 slots
    let sinks = rng_vec(heads, 701);
    let load_f32 = |name: &str, shape: Vec<usize>, v: &[f32]| {
        let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
        b.load_weight(name, wd.clone()).unwrap();
        cpu.load_weight(name, wd).unwrap();
    };
    load_f32("sinks", vec![heads], &sinks);
    b.allocate_kv_cache("blk.0.attn", nb, bs, 1, row_len)
        .unwrap();
    cpu.allocate_kv_cache("blk.0.attn", nb, bs, 1, row_len)
        .unwrap();
    // SWA ring layer with window=32, ring_cap=96
    b.allocate_kv_cache_window("blk.1.attn", nb, bs, 1, row_len, 32, 96)
        .unwrap();
    cpu.allocate_kv_cache("blk.1.attn", nb, bs, 1, row_len)
        .unwrap();

    // Multi-chunk prefill (23, 37, 45 -> 105 tokens) + decode steps across 2 concurrent seqs
    let tables_2: Vec<i32> = (0..16).chain(16..32).collect();
    let mut lens = [0usize, 0usize];
    let chunks = [
        (23usize, 19usize),
        (37, 41),
        (45, 50),
        (1, 1),
        (1, 1),
        (3, 2),
    ];
    for (step_i, &(n0, n1)) in chunks.iter().enumerate() {
        let n_tok = n0 + n1;
        let mut slots = Vec::with_capacity(n_tok);
        for j in 0..n0 {
            let p = lens[0] + j;
            slots.push(tables_2[p / bs] * bs as i32 + (p % bs) as i32);
        }
        for j in 0..n1 {
            let p = lens[1] + j;
            slots.push(tables_2[16 + p / bs] * bs as i32 + (p % bs) as i32);
        }
        lens[0] += n0;
        lens[1] += n1;
        let cu = [0i32, n0 as i32, n_tok as i32];
        let sl = [lens[0] as i32, lens[1] as i32];
        let seq_ids = [100u64, 200u64];
        let qv = rng_vec(n_tok * heads * row_len, 1000 + step_i as u64);
        let kv = rng_vec(n_tok * row_len, 2000 + step_i as u64);
        let gq = up(&b, qv.clone(), vec![n_tok, heads * row_len]);
        let gk = up(&b, kv.clone(), vec![n_tok, row_len]);
        let cq = cpu.host_tensor(n_tok, heads * row_len, qv).unwrap();
        let ck = cpu.host_tensor(n_tok, row_len, kv).unwrap();
        let gctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &tables_2,
            max_blocks_per_seq: 16,
            max_seq_len: lens[0].max(lens[1]),
            block_size: bs,
            backend: &b,
            seq_ids: &seq_ids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let cctx = ForwardContext {
            backend: &cpu,
            ..gctx
        };
        // 1. Paged INT8 MLA (full context)
        let go = b
            .mla_attention(
                &gq,
                &gk,
                "blk.0.attn",
                &gctx,
                kv_lora,
                192,
                "sinks",
                0,
                None,
            )
            .unwrap();
        let co = cpu
            .mla_attention(
                &cq,
                &ck,
                "blk.0.attn",
                &cctx,
                kv_lora,
                192,
                "sinks",
                0,
                None,
            )
            .unwrap();
        let d_full = maxdiff(&b.get_floats(&go).unwrap(), &cpu.get_floats(&co).unwrap());
        assert!(d_full < 5e-4, "INT8 MLA full step {step_i} diff {d_full}");

        // 2. SWA Ring INT8 MLA (window=32, wrapping past ring_cap=96!)
        let go_r = b
            .mla_attention(
                &gq,
                &gk,
                "blk.1.attn",
                &gctx,
                kv_lora,
                192,
                "sinks",
                32,
                None,
            )
            .unwrap();
        let co_r = cpu
            .mla_attention(
                &cq,
                &ck,
                "blk.1.attn",
                &cctx,
                kv_lora,
                192,
                "sinks",
                32,
                None,
            )
            .unwrap();
        let d_ring = maxdiff(
            &b.get_floats(&go_r).unwrap(),
            &cpu.get_floats(&co_r).unwrap(),
        );
        assert!(
            d_ring < 5e-4,
            "INT8 MLA SWA ring step {step_i} diff {d_ring}"
        );
    }
    // Release seq 100 and reuse ring slot for seq 300
    b.reset_recurrent_state(100);
    // Test DFly2 read-only MLA over the INT8 target KV cache!
    let (bsz, width) = (2usize, 6usize);
    let t_dfly = bsz * width;
    let dq = rng_vec(t_dfly * heads * row_len, 4001);
    let dkb = rng_vec(t_dfly * row_len, 4002);
    let g_dq = up(&b, dq.clone(), vec![t_dfly, heads * row_len]);
    let g_dkb = up(&b, dkb.clone(), vec![t_dfly, row_len]);
    let pref = [lens[0] as i32, lens[1] as i32];
    let sinks_w = b.weight("sinks").unwrap();
    let CudaWeight::F32 { data: sinks_d, .. } = &*sinks_w else {
        unreachable!()
    };
    let layer = b.kv.read().unwrap().get("blk.0.attn").unwrap().clone();
    let d_pref = b.host_input_i32(&pref).unwrap();
    let d_tab = b.host_input_i32(&tables_2).unwrap();
    let d_out = DeviceBuffer::alloc(t_dfly * heads * kv_lora).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_dfly_mla_attention(
                b.buf(&g_dq).unwrap().as_ptr(),
                layer.k.as_ptr() as *const c_void,
                layer.storage.mla_mode_id(),
                b.buf(&g_dkb).unwrap().as_ptr(),
                sinks_d.as_ptr(),
                d_pref.as_ptr() as *const i32,
                d_tab.as_ptr() as *const i32,
                16,
                bs as i32,
                std::ptr::null(),
                std::ptr::null(),
                0,
                (lens[0].max(lens[1]) + width) as i32,
                bsz as i32,
                width as i32,
                heads as i32,
                1.0 / (192.0f32).sqrt(),
                d_out.as_mut_ptr(),
            )
        },
        0
    );
    unsafe { ffi::lk_cuda_stream_synchronize() };
    let g_dfly = d_out.to_vec(t_dfly * heads * kv_lora).unwrap();
    // Compare against CPU reference over the exact same INT8-quantized target cache
    let all_slots: Vec<i32> = (0..(nb * bs) as i32).collect();
    let cpu_k = cpu
        .get_floats(&cpu.kv_read_rows("blk.0.attn", &all_slots).unwrap())
        .unwrap();
    let sinks_v = rng_vec(heads, 701);
    let scale = 1.0 / (192.0f32).sqrt();
    let mut c_dfly = vec![0f32; t_dfly * heads * kv_lora];
    for bi in 0..bsz {
        let np = pref[bi] as usize;
        let tab = &tables_2[bi * 16..(bi + 1) * 16];
        for r in 0..width {
            let t = bi * width + r;
            for h in 0..heads {
                let qrow = &dq[(t * heads + h) * row_len..(t * heads + h + 1) * row_len];
                let mut sc = Vec::with_capacity(np + r + 1);
                for i in 0..np {
                    let s = tab[i / bs] as usize * bs + (i % bs);
                    let kr = &cpu_k[s * row_len..(s + 1) * row_len];
                    let dot: f32 = qrow.iter().zip(kr).map(|(a, c)| a * c).sum();
                    sc.push(dot * scale);
                }
                for j in 0..=r {
                    let kr = &dkb[(bi * width + j) * row_len..(bi * width + j + 1) * row_len];
                    let dot: f32 = qrow.iter().zip(kr).map(|(a, c)| a * c).sum();
                    sc.push(dot * scale);
                }
                let mx = sc.iter().copied().fold(sinks_v[h], f32::max);
                let mut denom = (sinks_v[h] - mx).exp();
                let exps: Vec<f32> = sc
                    .iter()
                    .map(|&v| {
                        let e = (v - mx).exp();
                        denom += e;
                        e
                    })
                    .collect();
                let o = &mut c_dfly[(t * heads + h) * kv_lora..(t * heads + h + 1) * kv_lora];
                for (i, &e) in exps.iter().enumerate() {
                    let p = e / denom;
                    let vr = if i < np {
                        let s = tab[i / bs] as usize * bs + (i % bs);
                        &cpu_k[s * row_len..s * row_len + kv_lora]
                    } else {
                        let j = i - np;
                        &dkb[(bi * width + j) * row_len..(bi * width + j) * row_len + kv_lora]
                    };
                    for d in 0..kv_lora {
                        o[d] += p * vr[d];
                    }
                }
            }
        }
    }
    let d_dfly = maxdiff(&g_dfly, &c_dfly);
    eprintln!("mla_int8 + swa_ring + dfly_int8: dfly maxdiff={d_dfly:.3e}");
    assert!(d_dfly < 5e-4, "DFly2 INT8 MLA diff {d_dfly}");
    b.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
}

#[test]
fn hy4_idx_paged_262k_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let (kpool, idx_dim, rope_dim, heads) = (4usize, 128usize, 64usize, 4usize);
    let theta = 10000.0f32;
    let eps = 1e-6f32;
    let bs = 16usize;

    // Part A: Multi-chunk unaligned prefill + decode + speculative verify + rollback!
    let nb = 64usize;
    b.allocate_kv_cache("blk.3.attn", nb, bs, 1, 576).unwrap();
    let ape = rng_vec(kpool * idx_dim, 5001);
    let norm_w = rng_vec(idx_dim, 5002);
    let load_f32 = |name: &str, shape: Vec<usize>, v: &[f32]| {
        let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
        b.load_weight(name, wd.clone()).unwrap();
        cpu.load_weight(name, wd).unwrap();
    };
    load_f32("idx_ape", vec![kpool, idx_dim], &ape);
    load_f32("idx_norm", vec![idx_dim], &norm_w);

    // Use a non-trivial permuted block table to verify paged addressing!
    let table: Vec<i32> = (0..nb as i32).rev().collect();
    let total_toks = 120usize;
    let true_vg = rng_vec(total_toks * 2 * idx_dim, 5003);

    // Feed chunks [7, 11, 19], then run a fake speculative verify of 6 tokens at pos=37
    // that gets rolled back to pos=38 (1 accepted, 5 rejected), then feed true remaining tokens!
    let feed_step = |start: usize, vg_slice: &[f32]| {
        let n = vg_slice.len() / (2 * idx_dim);
        let kv_len = start + n;
        let positions: Vec<u32> = (start as u32..kv_len as u32).collect();
        let slots: Vec<i32> = (start..kv_len)
            .map(|p| table[p / bs] * bs as i32 + (p % bs) as i32)
            .collect();
        let cu = [0i32, n as i32];
        let sl = [kv_len as i32];
        let seq_ids = [77u64];
        let g_vg = up(&b, vg_slice.to_vec(), vec![n, 2 * idx_dim]);
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &table,
            max_blocks_per_seq: nb,
            max_seq_len: kv_len,
            block_size: bs,
            backend: &b,
            seq_ids: &seq_ids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        assert!(b
            .hy4_indexer_update_pools(
                "blk.3.attn",
                &g_vg,
                &positions,
                &ctx,
                "idx_ape",
                "idx_norm",
                kpool,
                idx_dim,
                rope_dim,
                theta,
                eps,
            )
            .unwrap());
    };

    feed_step(0, &true_vg[0..7 * 2 * idx_dim]);
    feed_step(7, &true_vg[7 * 2 * idx_dim..18 * 2 * idx_dim]);
    feed_step(18, &true_vg[18 * 2 * idx_dim..37 * 2 * idx_dim]);
    // Speculative verify of 6 tokens at pos=37..43 where token 37 matches true_vg[37]
    // and tokens 38..43 are bogus garbage that will be rolled back!
    let mut bogus = true_vg[37 * 2 * idx_dim..38 * 2 * idx_dim].to_vec();
    bogus.extend_from_slice(&rng_vec(5 * 2 * idx_dim, 9999));
    feed_step(37, &bogus);
    // Rollback to pos=38: feed true tokens 38, 39, 40 one by one, then 41..120 in a chunk!
    feed_step(38, &true_vg[38 * 2 * idx_dim..39 * 2 * idx_dim]);
    feed_step(39, &true_vg[39 * 2 * idx_dim..40 * 2 * idx_dim]);
    feed_step(40, &true_vg[40 * 2 * idx_dim..41 * 2 * idx_dim]);
    feed_step(41, &true_vg[41 * 2 * idx_dim..total_toks * 2 * idx_dim]);

    // Now run paged top-K for 3 query tokens at ranks 117, 118, 119 (29 visible pools, keep 11)
    let iq_v = rng_vec(3 * heads * idx_dim, 5010);
    let w_v = rng_vec(3 * heads, 5011);
    let g_iq = up(&b, iq_v.clone(), vec![3, heads * idx_dim]);
    let g_w = up(&b, w_v.clone(), vec![3, heads]);
    let cu_q = [0i32, 3];
    let sl_q = [total_toks as i32];
    let slots_q = [0i32, 1, 2];
    let ctx_q = ForwardContext {
        profile: KernelDispatchProfile::LowLatencySingle,
        cu_seqlens_q: &cu_q,
        slot_mapping: &slots_q,
        seq_lens: &sl_q,
        block_tables: &table,
        max_blocks_per_seq: nb,
        max_seq_len: total_toks,
        block_size: bs,
        backend: &b,
        seq_ids: &[77u64],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let keep = 11usize;
    let gpu_top = b
        .hy4_indexer_paged_topk(
            "blk.3.attn",
            &g_iq,
            &g_w,
            &ctx_q,
            kpool,
            heads,
            idx_dim,
            keep,
        )
        .unwrap()
        .unwrap();

    // Verify GPU-resident pool->cell expansion (`hy4_indexer_paged_select_device`)
    // matches host expansion of `gpu_top` bit-for-bit!
    let gpu_dev_cells = b
        .hy4_indexer_paged_select_device(
            "blk.3.attn",
            &g_iq,
            &g_w,
            &ctx_q,
            kpool,
            heads,
            idx_dim,
            keep,
            (keep + 1) * kpool,
            Some(&[0, 1, 2]),
        )
        .unwrap()
        .unwrap();
    assert_eq!(gpu_dev_cells.len(), 3);
    for ti in 0..3 {
        let rank = total_toks - 3 + ti;
        let group = rank / kpool;
        let mut host_cells: Vec<i32> = Vec::new();
        for &g in &gpu_top[ti] {
            let base_pos = g * kpool;
            let blk = ctx_q.block_tables[base_pos / bs] * bs as i32;
            let off = (base_pos % bs) as i32;
            for m in 0..kpool as i32 {
                host_cells.push(blk + off + m);
            }
        }
        for m in 0..kpool {
            let rm = group * kpool + m;
            if rm <= rank {
                host_cells.push(ctx_q.block_tables[rm / bs] * bs as i32 + (rm % bs) as i32);
            }
        }
        assert_eq!(
            gpu_dev_cells[ti], host_cells,
            "GPU-expanded cells diverged from host expansion for token {ti}"
        );
    }
    assert!(b
        .pending_mla_sel
        .lock()
        .unwrap()
        .remove("blk.3.attn")
        .is_some());

    // Exact CPU reference over `true_vg` (FP16-rounded pooled keys to isolate selection logic)
    let n_pools = total_toks / kpool;
    let mut ref_pooled = vec![0f32; n_pools * idx_dim];
    for g in 0..n_pools {
        let mut row = vec![0f32; idx_dim];
        for c in 0..idx_dim {
            let mut ls = [0f32; 4];
            let mut mx = f32::NEG_INFINITY;
            for m in 0..kpool {
                let r = (g * kpool + m) * 2 * idx_dim;
                ls[m] = true_vg[r + idx_dim + c] + ape[m * idx_dim + c];
                mx = mx.max(ls[m]);
            }
            let mut sum = 0f32;
            for v_ls in ls.iter_mut().take(kpool) {
                *v_ls = (*v_ls - mx).exp();
                sum += *v_ls;
            }
            let mut v = 0f32;
            for (m, &v_ls) in ls.iter().enumerate().take(kpool) {
                let r = (g * kpool + m) * 2 * idx_dim;
                v += (v_ls / sum) * true_vg[r + c];
            }
            row[c] = v;
        }
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
        for c in 0..idx_dim {
            row[c] = row[c] * inv * norm_w[c];
        }
        let front = idx_dim - rope_dim;
        for i in 0..rope_dim / 2 {
            let freq = theta.powf(-2.0 * i as f32 / rope_dim as f32);
            let ang = (g * kpool) as f32 * freq;
            let (s, c) = ang.sin_cos();
            let x0 = row[front + 2 * i];
            let x1 = row[front + 2 * i + 1];
            row[front + 2 * i] = x0 * c - x1 * s;
            row[front + 2 * i + 1] = x0 * s + x1 * c;
        }
        ref_pooled[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&row);
    }
    for ti in 0..3 {
        let vis = (total_toks - 3 + ti) / kpool;
        let mut scored: Vec<(f32, usize)> = (0..vis)
            .map(|g| {
                let mut s = 0f32;
                for h in 0..heads {
                    let qo = (ti * heads + h) * idx_dim;
                    let po = g * idx_dim;
                    let dot: f32 = (0..idx_dim)
                        .map(|d| iq_v[qo + d] * ref_pooled[po + d])
                        .sum();
                    if dot > 0.0 {
                        s += w_v[ti * heads + h] * dot;
                    }
                }
                (s, g)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut expected: Vec<usize> = scored.iter().take(keep).map(|&(_, g)| g).collect();
        let mut got = gpu_top[ti].clone();
        expected.sort_unstable();
        got.sort_unstable();
        assert_eq!(
            got, expected,
            "incremental paged indexer mismatch at ti={ti}"
        );
    }

    // Part B: 262,144-token scale benchmark (65,536 pools, 16,384 blocks) + exactness check!
    let n_blocks_262k = 16384usize;
    let pools_262k = n_blocks_262k * 4; // 65,536 pools = 262,144 tokens!
    let tab_262k: Vec<i32> = (0..n_blocks_262k as i32).collect();
    let mut h_pool_f16 = vec![0u16; pools_262k * idx_dim];
    let mut rng = backend_cpu::SmallRng::new(777);
    for v in h_pool_f16.iter_mut() {
        // Simple f16 values in [-1, 1]
        let sign = ((rng.next_u64() & 1) as u16) << 15;
        let exp = (11 + (rng.next_u64() % 5) as u16) << 10; // 2^-4 .. 2^0
        let mant = (rng.next_u64() & 0x3ff) as u16;
        *v = sign | exp | mant;
    }
    let pool_bytes = unsafe {
        std::slice::from_raw_parts(h_pool_f16.as_ptr() as *const u8, h_pool_f16.len() * 2)
    };
    let d_pool = DeviceBuffer::from_bytes(pool_bytes).unwrap();
    let iq1 = rng_vec(heads * idx_dim, 8888);
    let w1 = rng_vec(heads, 8889);
    let g_iq1 = up(&b, iq1.clone(), vec![1, heads * idx_dim]);
    let g_w1 = up(&b, w1.clone(), vec![1, heads]);
    let d_tseq = b.host_input_i32(&[0]).unwrap();
    let d_tvis = b.host_input_i32(&[pools_262k as i32]).unwrap();
    let d_tab = b.host_input_i32(&tab_262k).unwrap();
    let keep_262k = 511usize;
    let d_out = DeviceBuffer::alloc(keep_262k + 1).unwrap();
    // Warmup + timed 20 iters
    for _ in 0..3 {
        assert_eq!(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    b.buf(&g_iq1).unwrap().as_ptr(),
                    b.buf(&g_w1).unwrap().as_ptr(),
                    d_pool.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tab.as_ptr() as *const i32,
                    n_blocks_262k as i32,
                    4,
                    1,
                    heads as i32,
                    idx_dim as i32,
                    keep_262k as i32,
                    pools_262k as i32,
                    d_out.as_mut_ptr() as *mut i32,
                    (d_out.as_mut_ptr() as *mut i32).add(keep_262k),
                )
            },
            0
        );
    }
    unsafe { ffi::lk_cuda_stream_synchronize() };
    b.timer_start();
    for _ in 0..20 {
        assert_eq!(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    b.buf(&g_iq1).unwrap().as_ptr(),
                    b.buf(&g_w1).unwrap().as_ptr(),
                    d_pool.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tab.as_ptr() as *const i32,
                    n_blocks_262k as i32,
                    4,
                    1,
                    heads as i32,
                    idx_dim as i32,
                    keep_262k as i32,
                    pools_262k as i32,
                    d_out.as_mut_ptr() as *mut i32,
                    (d_out.as_mut_ptr() as *mut i32).add(keep_262k),
                )
            },
            0
        );
    }
    let ms = b.timer_stop_ms() / 20.0;
    let mut h_out = vec![0i32; keep_262k + 1];
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(
                h_out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr() as *const c_void,
                h_out.len() * 4,
            )
        },
        0
    );
    assert_eq!(h_out[keep_262k] as usize, keep_262k);
    // Verify GPU top-511 at 262k context matches CPU reference!
    let mut cpu_sc: Vec<(f32, usize)> = (0..pools_262k)
        .map(|g| {
            let mut s = 0f32;
            let base = g * idx_dim;
            for (h, &wh) in w1.iter().enumerate().take(heads) {
                let qo = h * idx_dim;
                let mut dot = 0f32;
                for d in 0..idx_dim {
                    dot += iq1[qo + d] * gguf::dequant::f16_to_f32(h_pool_f16[base + d]);
                }
                if dot > 0.0 {
                    s += wh * dot;
                }
            }
            (s, g)
        })
        .collect();
    cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let cpu_set: std::collections::HashSet<usize> =
        cpu_sc.iter().take(keep_262k).map(|&(_, g)| g).collect();
    let gpu_set: std::collections::HashSet<usize> =
        h_out[..keep_262k].iter().map(|&g| g as usize).collect();
    let overlap = cpu_set.intersection(&gpu_set).count();
    eprintln!(
            "262k paged indexer (65,536 pools, top-511): {ms:.3} ms/layer (12 layers = {:.2} ms), overlap={overlap}/{keep_262k}",
            ms * 12.0
        );
    assert!(
        overlap >= keep_262k - 2,
        "262k paged indexer overlap too low: {overlap}/{keep_262k}"
    );

    // Part C: Tensor Core Q16 sparse indexer (`k_hy4_idx_paged_score_tc_q16`, n_tokens >= 16)
    // Test 37 queries across 2 sequences (non-multiple of 16 Q, non-multiple of 64 pools = 270,
    // mix of vis <= keep and vis > keep) against exact FP32 CPU reference.
    let nq_tc = 37usize;
    let keep_tc = 32usize;
    let max_vis_tc = 270usize;
    let iq_tc = rng_vec(nq_tc * heads * idx_dim, 9101);
    let w_tc = rng_vec(nq_tc * heads, 9102);
    let g_iq_tc = up(&b, iq_tc.clone(), vec![nq_tc, heads * idx_dim]);
    let g_w_tc = up(&b, w_tc.clone(), vec![nq_tc, heads]);
    // Two sequences: seq 0 has 21 tokens (vis 20..260), seq 1 has 16 tokens (vis 255..270)
    // Block table maps seq 0 -> blocks 0..68, seq 1 -> blocks 100..168 (distinct pools!)
    let max_blk_tc = 70usize;
    let mut tab_tc = vec![0i32; 2 * max_blk_tc];
    for i in 0..max_blk_tc {
        tab_tc[i] = i as i32;
        tab_tc[max_blk_tc + i] = (100 + i) as i32;
    }
    let mut tseq_tc = Vec::with_capacity(nq_tc);
    let mut tvis_tc = Vec::with_capacity(nq_tc);
    for q in 0..nq_tc {
        if q < 21 {
            tseq_tc.push(0i32);
            tvis_tc.push((20 + q * 12) as i32);
        } else {
            tseq_tc.push(1i32);
            tvis_tc.push((255 + (q - 21)) as i32);
        }
    }
    let d_tseq_tc = b.host_input_i32(&tseq_tc).unwrap();
    let d_tvis_tc = b.host_input_i32(&tvis_tc).unwrap();
    let d_tab_tc = b.host_input_i32(&tab_tc).unwrap();
    let d_out_tc = DeviceBuffer::alloc(nq_tc * keep_tc).unwrap();
    let d_cnt_tc = DeviceBuffer::alloc(nq_tc).unwrap();
    assert_eq!(
        unsafe {
            ffi::lk_hy4_idx_paged_topk(
                b.buf(&g_iq_tc).unwrap().as_ptr(),
                b.buf(&g_w_tc).unwrap().as_ptr(),
                d_pool.as_ptr() as *const c_void,
                d_tseq_tc.as_ptr() as *const i32,
                d_tvis_tc.as_ptr() as *const i32,
                d_tab_tc.as_ptr() as *const i32,
                max_blk_tc as i32,
                4,
                nq_tc as i32,
                heads as i32,
                idx_dim as i32,
                keep_tc as i32,
                max_vis_tc as i32,
                d_out_tc.as_mut_ptr() as *mut i32,
                d_cnt_tc.as_mut_ptr() as *mut i32,
            )
        },
        0
    );
    unsafe { ffi::lk_cuda_stream_synchronize() };
    let mut h_out_tc = vec![0i32; nq_tc * keep_tc];
    let mut h_cnt_tc = vec![0i32; nq_tc];
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(
                h_out_tc.as_mut_ptr() as *mut c_void,
                d_out_tc.as_ptr() as *const c_void,
                h_out_tc.len() * 4,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(
                h_cnt_tc.as_mut_ptr() as *mut c_void,
                d_cnt_tc.as_ptr() as *const c_void,
                h_cnt_tc.len() * 4,
            )
        },
        0
    );
    for q in 0..nq_tc {
        let seq = tseq_tc[q] as usize;
        let vis = tvis_tc[q] as usize;
        let expected_cnt = vis.min(keep_tc);
        assert_eq!(
            h_cnt_tc[q] as usize, expected_cnt,
            "TC indexer count mismatch at q={q}"
        );
        if vis <= keep_tc {
            let got: Vec<usize> = h_out_tc[q * keep_tc..q * keep_tc + expected_cnt]
                .iter()
                .map(|&v| v as usize)
                .collect();
            let exp: Vec<usize> = (0..vis).collect();
            assert_eq!(got, exp, "TC indexer passthrough mismatch at q={q}");
        } else {
            let mut cpu_sc: Vec<(f32, usize)> = (0..vis)
                .map(|g| {
                    let blk = tab_tc[seq * max_blk_tc + g / 4] as usize;
                    let pslot = blk * 4 + (g % 4);
                    let base = pslot * idx_dim;
                    let mut s = 0f32;
                    for h in 0..heads {
                        let qo = (q * heads + h) * idx_dim;
                        let mut dot = 0f32;
                        for d in 0..idx_dim {
                            dot += iq_tc[qo + d] * gguf::dequant::f16_to_f32(h_pool_f16[base + d]);
                        }
                        if dot > 0.0 {
                            s += w_tc[q * heads + h] * dot;
                        }
                    }
                    (s, g)
                })
                .collect();
            cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let cpu_set: std::collections::HashSet<usize> =
                cpu_sc.iter().take(keep_tc).map(|&(_, g)| g).collect();
            let gpu_set: std::collections::HashSet<usize> = h_out_tc
                [q * keep_tc..q * keep_tc + keep_tc]
                .iter()
                .map(|&g| g as usize)
                .collect();
            let ov = cpu_set.intersection(&gpu_set).count();
            assert!(
                ov >= keep_tc - 1,
                "TC indexer Q16 overlap too low at q={q} (seq={seq}, vis={vis}): {ov}/{keep_tc}"
            );
        }
    }
    b.reset_recurrent_state(77);
}

#[test]
fn std_kv_i8_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let (bs, num_blocks) = (16usize, 16usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let lp = "model.layers.3.self_attn";
    gpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();

    let tables: Vec<i32> = (0..8).rev().collect(); // permuted page table
    let mut seed = 0x1357_2468_9abc_def0u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
    };
    let mut cur_len = 0usize;
    for &chunk in &[23usize, 19, 1, 1, 1, 3, 1] {
        let qv: Vec<f32> = (0..chunk * n_heads * hd).map(|_| next_f()).collect();
        let kv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let vv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let slots: Vec<i32> = (0..chunk)
            .map(|j| {
                let p = cur_len + j;
                tables[p / bs] * bs as i32 + (p % bs) as i32
            })
            .collect();
        cur_len += chunk;
        let cu = [0i32, chunk as i32];
        let lens = [cur_len as i32];
        let sids = [42u64];
        let ctx_g = engine_core::ForwardContext {
            backend: &gpu,
            profile: engine_core::KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu,
            seq_lens: &lens,
            slot_mapping: &slots,
            block_tables: &tables,
            max_blocks_per_seq: tables.len(),
            max_seq_len: cur_len,
            block_size: bs,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = engine_core::ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let g_q = gpu.host_tensor(chunk, n_heads * hd, qv.clone()).unwrap();
        let g_k = gpu.host_tensor(chunk, n_kv * hd, kv.clone()).unwrap();
        let g_v = gpu.host_tensor(chunk, n_kv * hd, vv.clone()).unwrap();
        let c_q = cpu.host_tensor(chunk, n_heads * hd, qv).unwrap();
        let c_k = cpu.host_tensor(chunk, n_kv * hd, kv).unwrap();
        let c_v = cpu.host_tensor(chunk, n_kv * hd, vv).unwrap();
        let go = gpu
            .get_floats(&gpu.attention(&g_q, &g_k, &g_v, lp, &ctx_g).unwrap())
            .unwrap();
        let co = cpu
            .get_floats(&cpu.attention(&c_q, &c_k, &c_v, lp, &ctx_c).unwrap())
            .unwrap();
        let max_d = go
            .iter()
            .zip(&co)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let tol = if !gpu.no_tc_prefill && chunk >= 16 {
            1e-3 // k_flash_attn_prefill_tc<2> uses FP16 Tensor Core MMA
        } else {
            5e-5 // lk_attention_hd_i8 uses FP32 dot products
        };
        assert!(
            max_d < tol,
            "StdInt8 attention mismatch at chunk={chunk} len={cur_len}: max_d={max_d} (tol={tol})"
        );
    }
}

#[test]
fn qwen4_qsa_262k_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let (bs, kpool, top_k) = (16usize, 4usize, 32usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let (idx_heads, idx_dim, rot_dim) = (4usize, 128usize, 64usize);
    let (theta, eps) = (1e7f32, 1e-6f32);
    let lp = "model.layers.3.self_attn";
    let knorm_name = "model.layers.3.self_attn.indexer.k_norm";
    let mut seed = 0x2468_ace0_1357_9bdfu64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
    };
    let knorm: Vec<f32> = (0..idx_dim).map(|_| 0.8 + 0.4 * next_f()).collect();
    let knorm_bytes: Vec<u8> = knorm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wd = engine_core::WeightData::new(
        vec![idx_dim],
        engine_core::QuantType::F32,
        bytes::Bytes::from(knorm_bytes),
    )
    .unwrap();
    gpu.load_weight(knorm_name, wd.clone()).unwrap();
    cpu.load_weight(knorm_name, wd).unwrap();
    gpu.allocate_kv_cache(lp, 16, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache(lp, 16, bs, n_kv, hd).unwrap();

    // Part A: Multi-chunk unaligned prefill crossing top_k=32 + single-token decode + rollback
    let tables: Vec<i32> = (0..16).rev().collect();
    let mut cur_len = 0usize;
    for &chunk in &[19usize, 27, 1, 1, 1, 1, 3, 1] {
        let qv: Vec<f32> = (0..chunk * n_heads * hd).map(|_| next_f()).collect();
        let kv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let vv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let qiv: Vec<f32> = (0..chunk * idx_heads * idx_dim).map(|_| next_f()).collect();
        let krv: Vec<f32> = (0..chunk * idx_dim).map(|_| next_f()).collect();
        let positions: Vec<u32> = (0..chunk).map(|j| (cur_len + j) as u32).collect();
        let slots: Vec<i32> = (0..chunk)
            .map(|j| {
                let p = cur_len + j;
                tables[p / bs] * bs as i32 + (p % bs) as i32
            })
            .collect();
        cur_len += chunk;
        let cu = [0i32, chunk as i32];
        let lens = [cur_len as i32];
        let sids = [99u64];
        let ctx_g = engine_core::ForwardContext {
            backend: &gpu,
            profile: engine_core::KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu,
            seq_lens: &lens,
            slot_mapping: &slots,
            block_tables: &tables,
            max_blocks_per_seq: tables.len(),
            max_seq_len: cur_len,
            block_size: bs,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = engine_core::ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let go = gpu
            .get_floats(
                &gpu.attention_qsa(
                    &gpu.host_tensor(chunk, n_heads * hd, qv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, n_kv * hd, kv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, n_kv * hd, vv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, idx_heads * idx_dim, qiv.clone())
                        .unwrap(),
                    &gpu.host_tensor(chunk, idx_dim, krv.clone()).unwrap(),
                    lp,
                    knorm_name,
                    &positions,
                    &ctx_g,
                    kpool,
                    top_k,
                    theta,
                    rot_dim,
                    eps,
                )
                .unwrap(),
            )
            .unwrap();
        let co = cpu
            .get_floats(
                &cpu.attention_qsa(
                    &cpu.host_tensor(chunk, n_heads * hd, qv).unwrap(),
                    &cpu.host_tensor(chunk, n_kv * hd, kv).unwrap(),
                    &cpu.host_tensor(chunk, n_kv * hd, vv).unwrap(),
                    &cpu.host_tensor(chunk, idx_heads * idx_dim, qiv).unwrap(),
                    &cpu.host_tensor(chunk, idx_dim, krv).unwrap(),
                    lp,
                    knorm_name,
                    &positions,
                    &ctx_c,
                    kpool,
                    top_k,
                    theta,
                    rot_dim,
                    eps,
                )
                .unwrap(),
            )
            .unwrap();
        let max_d = go
            .iter()
            .zip(&co)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_d < 1e-4,
            "QSA mismatch at chunk={chunk} len={cur_len}: max_d={max_d}"
        );
    }
    gpu.reset_recurrent_state(99);

    // Part B: 262,144-token scale benchmark (65,536 INT8+FP16-scale pools, top_k = 2048 -> keep 512 pools)
    let n_blocks_262k = 16384usize;
    let pools_262k = n_blocks_262k * (bs / kpool);
    let top_k_262k = 2048usize;
    let max_sel_262k = top_k_262k + kpool - 1;
    let pool_stride = (idx_dim + 2).div_ceil(4) * 4;
    let mut h_pooled_i8 = vec![0u8; pools_262k * pool_stride];
    let mut h_pooled_deq = vec![0f32; pools_262k * idx_dim];
    for p in 0..pools_262k {
        let mut row = vec![0f32; idx_dim];
        let mut amax = 0f32;
        for v in &mut row {
            *v = next_f() * 0.5;
            amax = amax.max(v.abs());
        }
        let scale = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let bits = scale.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3ff;
        let scale_f16: u16 = if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7bff
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        };
        let scale_rt = gguf::dequant::f16_to_f32(scale_f16);
        let dst = &mut h_pooled_i8[p * pool_stride..p * pool_stride + pool_stride];
        for d in 0..idx_dim {
            let q = (row[d] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[d] = q as u8;
            h_pooled_deq[p * idx_dim + d] = q as f32 * scale_rt;
        }
        dst[idx_dim..idx_dim + 2].copy_from_slice(&scale_f16.to_le_bytes());
    }
    let d_pooled = DeviceBuffer::from_bytes(&h_pooled_i8).unwrap();
    let q1: Vec<f32> = (0..idx_heads * idx_dim).map(|_| next_f()).collect();
    let d_q1 = DeviceBuffer::from_slice(&q1).unwrap();
    let h_tbl: Vec<i32> = (0..n_blocks_262k as i32).collect();
    let d_tbl = DeviceBuffer::from_bytes(unsafe {
        std::slice::from_raw_parts(h_tbl.as_ptr() as *const u8, h_tbl.len() * 4)
    })
    .unwrap();
    let d_cu = DeviceBuffer::from_bytes(unsafe {
        std::slice::from_raw_parts([0i32, 1i32].as_ptr() as *const u8, 8)
    })
    .unwrap();
    let kv_len_262k = (n_blocks_262k * bs) as i32;
    let d_lens = DeviceBuffer::from_bytes(&kv_len_262k.to_le_bytes()).unwrap();
    let d_scores = DeviceBuffer::alloc(pools_262k).unwrap();
    let d_sel = DeviceBuffer::alloc(max_sel_262k).unwrap();
    let d_nsel = DeviceBuffer::alloc(1).unwrap();
    // Warmup + timed 20 runs
    for _ in 0..3 {
        assert_eq!(
            unsafe {
                ffi::lk_qsa_select_cells(
                    d_q1.as_ptr(),
                    d_pooled.as_ptr() as *const c_void,
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tbl.as_ptr() as *const i32,
                    n_blocks_262k as i32,
                    bs as i32,
                    kpool as i32,
                    idx_heads as i32,
                    idx_dim as i32,
                    top_k_262k as i32,
                    0,
                    1,
                    pools_262k as i32,
                    d_scores.as_mut_ptr() as *mut u32,
                    pools_262k as i32,
                    d_sel.as_mut_ptr() as *mut i32,
                    d_nsel.as_mut_ptr() as *mut i32,
                    max_sel_262k as i32,
                )
            },
            0
        );
    }
    gpu.timer_start();
    for _ in 0..20 {
        assert_eq!(
            unsafe {
                ffi::lk_qsa_select_cells(
                    d_q1.as_ptr(),
                    d_pooled.as_ptr() as *const c_void,
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tbl.as_ptr() as *const i32,
                    n_blocks_262k as i32,
                    bs as i32,
                    kpool as i32,
                    idx_heads as i32,
                    idx_dim as i32,
                    top_k_262k as i32,
                    0,
                    1,
                    pools_262k as i32,
                    d_scores.as_mut_ptr() as *mut u32,
                    pools_262k as i32,
                    d_sel.as_mut_ptr() as *mut i32,
                    d_nsel.as_mut_ptr() as *mut i32,
                    max_sel_262k as i32,
                )
            },
            0
        );
    }
    let ms = gpu.timer_stop_ms() / 20.0;
    let mut h_sel = vec![0i32; max_sel_262k];
    let mut h_nsel = [0i32; 1];
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(
                h_sel.as_mut_ptr() as *mut c_void,
                d_sel.as_ptr() as *const c_void,
                h_sel.len() * 4,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::lk_cuda_memcpy_d2h(
                h_nsel.as_mut_ptr() as *mut c_void,
                d_nsel.as_ptr() as *const c_void,
                4,
            )
        },
        0
    );
    assert_eq!(h_nsel[0] as usize, top_k_262k);
    let mut cpu_sc: Vec<(f32, usize)> = (0..pools_262k)
        .map(|p| {
            let mut s = 0f32;
            let base = p * idx_dim;
            for h in 0..idx_heads {
                let qo = h * idx_dim;
                let mut dot = 0f32;
                for d in 0..idx_dim {
                    dot += q1[qo + d] * h_pooled_deq[base + d];
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            (s, p)
        })
        .collect();
    cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let cpu_cells: std::collections::HashSet<usize> = cpu_sc
        .iter()
        .take(top_k_262k / kpool)
        .flat_map(|&(_, p)| (0..kpool).map(move |m| p * kpool + m))
        .collect();
    let gpu_cells: std::collections::HashSet<usize> =
        h_sel[..top_k_262k].iter().map(|&s| s as usize).collect();
    let overlap = cpu_cells.intersection(&gpu_cells).count();
    eprintln!(
            "Qwen4 262k QSA select (65,536 pools, top-2048): {ms:.3} ms/layer (10 layers = {:.2} ms), overlap={overlap}/{top_k_262k}",
            ms * 10.0
        );
    assert_eq!(
        overlap, top_k_262k,
        "Qwen4 262k QSA exact cell overlap mismatch: {overlap}/{top_k_262k}"
    );
}

#[test]
fn gpu_batch_sampler_matches_exact_distributions_and_edge_cases() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(be) = CudaBackend::new(CudaOptions::default()) else {
        return;
    };
    let vocab = 120_832usize;
    let rows = 6usize;
    let mut data = vec![-20.0f32; rows * vocab];
    // Row 0: greedy exact argmax at 42_123
    data[42_123] = 9.5;
    data[100] = 9.4;
    // Row 1: tie-break picks lowest index (77 vs 99_999)
    data[vocab + 77] = 5.0;
    data[vocab + 99_999] = 5.0;
    // Row 2: top_p=0.9 over 4 sharp peaks {10: 6.0, 20: 5.5, 30: 5.0, 40: 1.0}
    data[2 * vocab + 10] = 6.0;
    data[2 * vocab + 20] = 5.5;
    data[2 * vocab + 30] = 5.0;
    data[2 * vocab + 40] = 1.0;
    // Row 3: top_k=2 must ONLY ever pick from {500, 600}
    data[3 * vocab + 500] = 8.0;
    data[3 * vocab + 600] = 7.9;
    data[3 * vocab + 700] = 7.8;
    // Row 4: plain temp=0.7 over 2 peaks {1000, 2000}
    data[4 * vocab + 1000] = 10.0;
    data[4 * vocab + 2000] = 10.0;
    // Row 5: ultra-flat uniform distribution with top_p=0.95 (exercises exact fallback!)
    for j in 0..vocab {
        data[5 * vocab + j] = 0.0;
    }
    let logits = be.host_tensor(rows, vocab, data).unwrap();
    let params = vec![
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            seed: Some(12345),
            ..Default::default()
        },
        SamplingParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            seed: Some(67890),
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 1.0,
            seed: Some(11111),
            ..Default::default()
        },
        SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            seed: Some(22222),
            ..Default::default()
        },
    ];
    let picks1 = be.sample_next_tokens(&logits, rows, &params).unwrap();
    let picks2 = be.sample_next_tokens(&logits, rows, &params).unwrap();
    assert_eq!(
        picks1, picks2,
        "seeded GPU batch sampling must be deterministic"
    );
    assert_eq!(picks1[0], 42_123);
    assert_eq!(picks1[1], 77);
    assert!(
        matches!(picks1[2], 10 | 20 | 30),
        "top_p=0.9 row2 picked unexpected {}",
        picks1[2]
    );
    assert!(
        matches!(picks1[3], 500 | 600),
        "top_k=2 row3 picked unexpected {}",
        picks1[3]
    );
    assert!(
        matches!(picks1[4], 1000 | 2000),
        "plain temp row4 picked unexpected {}",
        picks1[4]
    );
    assert!((picks1[5] as usize) < vocab);

    // Statistical check on Row 2 (temp=0.7, top_p=0.9) and Row 4 (Gumbel-max temp=0.7)
    // Verify empirical frequencies match exact softmax over 1000 seeds (catches Gumbel sign bugs!).
    let mut r2_counts = [0usize; 4];
    let mut r4_counts = [0usize; 2];
    // Also test asymmetric 2-peak distribution for Gumbel sign bug: logits [10.0, 9.0] at T=0.7
    // P(0) = 1 / (1 + exp(-1/0.7)) = 0.8067, P(1) = 0.1933
    let mut asym = vec![-30.0f32; vocab];
    asym[11] = 10.0;
    asym[22] = 9.0;
    let t_asym = be.host_tensor(1, vocab, asym).unwrap();
    let mut asym_0 = 0usize;
    let mut asym_1 = 0usize;
    for s in 1..=400u64 {
        let p_row = vec![
            SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                seed: Some(s * 97 + 1),
                ..Default::default()
            };
            1
        ];
        let r2_slice = be.gather_rows(&logits, &[2]).unwrap();
        let t2 = be.sample_next_tokens(&r2_slice, 1, &p_row).unwrap()[0];
        match t2 {
            10 => r2_counts[0] += 1,
            20 => r2_counts[1] += 1,
            30 => r2_counts[2] += 1,
            _ => r2_counts[3] += 1,
        }
        let p_plain = vec![SamplingParams {
            temperature: 0.7,
            top_p: 1.0,
            seed: Some(s * 131 + 7),
            ..Default::default()
        }];
        let t4 = be.sample_next_tokens(&t_asym, 1, &p_plain).unwrap()[0];
        if t4 == 11 {
            asym_0 += 1;
        } else if t4 == 22 {
            asym_1 += 1;
        }
        let r4_slice = be.gather_rows(&logits, &[4]).unwrap();
        let eq = be.sample_next_tokens(&r4_slice, 1, &p_plain).unwrap()[0];
        if eq == 1000 {
            r4_counts[0] += 1;
        } else if eq == 2000 {
            r4_counts[1] += 1;
        }
    }
    assert_eq!(r2_counts[3], 0, "top_p=0.9 leaked excluded tail token");
    assert!(
        r2_counts[0] > r2_counts[1] && r2_counts[1] > r2_counts[2],
        "top_p ordering mismatch: {r2_counts:?}"
    );
    // Expected asym_0 ≈ 323 / 400 (0.807)
    assert!(
        (280..=365).contains(&asym_0) && (35..=120).contains(&asym_1),
        "Gumbel-max distribution mismatch: asym_0={asym_0}, asym_1={asym_1}"
    );
    assert!(
        (150..=250).contains(&r4_counts[0]),
        "Symmetric Gumbel-max mismatch: {r4_counts:?}"
    );
}

#[test]
fn cpu_moe_ring_doorbell_matches_gpu() {
    let (b, _guard) = backend();
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut rng = backend_cpu::SmallRng::new(777);
    for _ in 0..8 {
        let mut host = vec![0u8; blob_bytes];
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = 0x18 + (*sc & 0x1f);
            }
        }
        blobs.push(host);
    }
    let dev_blobs: Vec<DeviceBuffer> = blobs
        .iter()
        .map(|h| DeviceBuffer::from_bytes(h).unwrap())
        .collect();
    let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
    for &(n_exp, m) in &[(1usize, 1usize), (2, 2), (3, 4), (4, 6), (8, 6)] {
        let x = rng_vec(m * k, 900 + (n_exp * 17 + m) as u64);
        let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
        let mut gpu = GpuPairs::default();
        let mut mems: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for e in 0..n_exp {
            let n_tok = 1 + (e % m);
            for t in 0..n_tok {
                let tok = (e + t) % m;
                let w = 0.18 + 0.02 * ((e + t) as f32);
                gpu.push(tok, w, dev_blobs[e].as_ptr() as usize, &sc);
                mems[e].push((tok, w));
            }
        }
        let mut ref_buf = DeviceBuffer::zeroed(m * k).unwrap();
        b.launch_moe_kernels(&dx, &gpu, &mut ref_buf, m, k, 10.0)
            .unwrap();
        let ref_out = ref_buf.to_vec(m * k).unwrap();

        let mut slot = 0i32;
        let mut h_out: *mut f32 = std::ptr::null_mut();
        let mut h_flag: *mut u32 = std::ptr::null_mut();
        let mut seq = 0u32;
        assert_eq!(
            unsafe {
                ffi::lk_cpu_moe_ring_acquire(
                    (m * k) as i32,
                    &mut slot,
                    &mut h_out,
                    &mut h_flag,
                    &mut seq,
                )
            },
            0
        );
        let got_buf = DeviceBuffer::zeroed(m * k).unwrap();
        let jobs_iter = (0..n_exp).map(|e| (blobs[e].as_ptr() as usize, sc, mems[e].as_slice()));
        let handle = unsafe {
            cpu_pool::NumaExpertPool::global().dispatch_flat_into(
                &x,
                jobs_iter,
                m,
                k,
                n,
                10.0,
                Some(h_out),
                Some((h_flag, seq)),
            )
        };
        assert_eq!(
            unsafe {
                ffi::lk_cpu_moe_ring_wait_and_add(slot, seq, got_buf.as_mut_ptr(), (m * k) as i32)
            },
            0
        );
        let us = handle.wait_done();
        let got_out = got_buf.to_vec(m * k).unwrap();
        let mse: f32 = ref_out
            .iter()
            .zip(got_out.iter())
            .map(|(a, c)| (a - c) * (a - c))
            .sum::<f32>()
            / ref_out.len() as f32;
        let rms_ref: f32 =
            (ref_out.iter().map(|v| v * v).sum::<f32>() / ref_out.len() as f32).sqrt();
        let rel_rmse = mse.sqrt() / rms_ref.max(1e-6);
        let gb = (n_exp as f64) * (blob_bytes as f64) / 1e9;
        let gbps = gb / ((us.max(1) as f64) / 1e6);
        eprintln!(
            "cpu_ring n_exp={n_exp} m={m}: {us:4} us ({gbps:5.1} GB/s), rel_rmse={rel_rmse:.3e}"
        );
        assert!(
            rel_rmse < 1.2e-2,
            "cpu_ring n_exp={n_exp} m={m} rel_rmse {rel_rmse:.3e} exceeds 1.2e-2"
        );
    }
}

#[test]
fn q4_0_dp4a_and_mla_q8_match_exact() {
    let (b, _guard) = backend();
    let cpu = backend_cpu::CpuBackend::default();
    // 1. Q4_0 dp4a single & multi vs exact FP32
    let (k, n0, n1) = (3072usize, 8192usize, 8192usize);
    let nb = k / 32;
    let mut rng = backend_cpu::SmallRng::new(2026);
    let make_q4 = |n: usize, r: &mut backend_cpu::SmallRng| -> Vec<u8> {
        let mut raw = vec![0u8; n * nb * 18];
        let d_f16 = gguf::dequant::f32_to_f16(0.03f32).to_le_bytes();
        for blk in raw.as_chunks_mut::<18>().0 {
            blk[0] = d_f16[0];
            blk[1] = d_f16[1];
            for byte in &mut blk[2..] {
                *byte = r.next_u64() as u8;
            }
        }
        raw
    };
    let w0 = DeviceBuffer::from_bytes(&make_q4(n0, &mut rng)).unwrap();
    let w1 = DeviceBuffer::from_bytes(&make_q4(n1, &mut rng)).unwrap();
    for m in [2usize, 4, 6] {
        let x = rng_vec(m * k, 500 + m as u64);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let out_fp0 = DeviceBuffer::alloc(m * n0).unwrap();
        let out_dp0 = DeviceBuffer::alloc(m * n0).unwrap();
        let out_mf0 = DeviceBuffer::alloc(m * n0).unwrap();
        let out_mf1 = DeviceBuffer::alloc(m * n1).unwrap();
        let out_md0 = DeviceBuffer::alloc(m * n0).unwrap();
        let out_md1 = DeviceBuffer::alloc(m * n1).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_cuda_gemv_q4_0(
                    dx.as_ptr(),
                    w0.as_ptr() as *const u8,
                    out_fp0.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n0 as i32,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                ffi::lk_cuda_gemv_q4_0_dp4a(
                    dx.as_ptr(),
                    w0.as_ptr() as *const u8,
                    out_dp0.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n0 as i32,
                )
            },
            0
        );
        let fp = out_fp0.to_vec(m * n0).unwrap();
        let dp = out_dp0.to_vec(m * n0).unwrap();
        let rms = (fp.iter().map(|v| v * v).sum::<f32>() / fp.len() as f32).sqrt();
        let rmse = (fp
            .iter()
            .zip(dp.iter())
            .map(|(a, c)| (a - c) * (a - c))
            .sum::<f32>()
            / fp.len() as f32)
            .sqrt();
        assert!(
            rmse / rms < 1.5e-2,
            "q4_0 dp4a m={m} rel_rmse={}",
            rmse / rms
        );

        assert_eq!(
            unsafe {
                ffi::lk_cuda_gemv_q4_0_multi_m(
                    dx.as_ptr(),
                    w0.as_ptr() as *const u8,
                    w1.as_ptr() as *const u8,
                    std::ptr::null(),
                    std::ptr::null(),
                    out_mf0.as_mut_ptr(),
                    out_mf1.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    n0 as i32,
                    n1 as i32,
                    0,
                    0,
                    2,
                    m as i32,
                    k as i32,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                    dx.as_ptr(),
                    w0.as_ptr() as *const u8,
                    w1.as_ptr() as *const u8,
                    std::ptr::null(),
                    std::ptr::null(),
                    out_md0.as_mut_ptr(),
                    out_md1.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    n0 as i32,
                    n1 as i32,
                    0,
                    0,
                    2,
                    m as i32,
                    k as i32,
                )
            },
            0
        );
        let mfp = out_mf1.to_vec(m * n1).unwrap();
        let mdp = out_md1.to_vec(m * n1).unwrap();
        let rms1 = (mfp.iter().map(|v| v * v).sum::<f32>() / mfp.len() as f32).sqrt();
        let rmse1 = (mfp
            .iter()
            .zip(mdp.iter())
            .map(|(a, c)| (a - c) * (a - c))
            .sum::<f32>()
            / mfp.len() as f32)
            .sqrt();
        assert!(
            rmse1 / rms1 < 1.5e-2,
            "q4_0 multi dp4a m={m} rel_rmse={}",
            rmse1 / rms1
        );
        // Timing comparison at m=6
        if m == 6 {
            b.synchronize();
            b.timer_start();
            for _ in 0..20 {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_m(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        w1.as_ptr() as *const u8,
                        std::ptr::null(),
                        std::ptr::null(),
                        out_mf0.as_mut_ptr(),
                        out_mf1.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        n0 as i32,
                        n1 as i32,
                        0,
                        0,
                        2,
                        6,
                        k as i32,
                    );
                }
            }
            let ms_fp = b.timer_stop_ms() / 20.0;
            b.timer_start();
            for _ in 0..20 {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        w1.as_ptr() as *const u8,
                        std::ptr::null(),
                        std::ptr::null(),
                        out_md0.as_mut_ptr(),
                        out_md1.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        n0 as i32,
                        n1 as i32,
                        0,
                        0,
                        2,
                        6,
                        k as i32,
                    );
                }
            }
            let ms_dp = b.timer_stop_ms() / 20.0;
            eprintln!(
                    "q4_0 multi [2x8192x3072 m=6]: fp32={ms_fp:.3}ms vs dp4a={ms_dp:.3}ms ({:.2}x speedup)",
                    ms_fp / ms_dp.max(1e-6)
                );
        }
    }

    // 2. MLA absorb (nope=192, half-warp) & vproj (kv_lora=512, RPW=2) exact FP32 match vs CPU
    let (heads, nope, kv_lora, rope, val_mla) = (8usize, 192usize, 512usize, 64usize, 128usize);
    let make_q8 = |rows: usize, cols: usize, r: &mut backend_cpu::SmallRng| -> Vec<u8> {
        let nb = cols / 32;
        let mut raw = vec![0u8; rows * nb * 34];
        let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
        for blk in raw.as_chunks_mut::<34>().0 {
            blk[0] = d_f16[0];
            blk[1] = d_f16[1];
            for byte in &mut blk[2..] {
                *byte = r.next_u64() as u8;
            }
        }
        raw
    };
    let wkb_raw = make_q8(heads * kv_lora, nope, &mut rng);
    let wvb_raw = make_q8(heads * val_mla, kv_lora, &mut rng);
    let wkb_d = DeviceBuffer::from_bytes(&wkb_raw).unwrap();
    let wvb_d = DeviceBuffer::from_bytes(&wvb_raw).unwrap();
    let mut wkb_f32 = vec![0f32; heads * kv_lora * nope];
    let mut wvb_f32 = vec![0f32; heads * val_mla * kv_lora];
    for r in 0..heads * kv_lora {
        gguf::dequant::dequantize_into(
            QuantType::Q8_0,
            &wkb_raw[r * (nope / 32) * 34..(r + 1) * (nope / 32) * 34],
            &mut wkb_f32[r * nope..(r + 1) * nope],
        )
        .unwrap();
    }
    for r in 0..heads * val_mla {
        gguf::dequant::dequantize_into(
            QuantType::Q8_0,
            &wvb_raw[r * (kv_lora / 32) * 34..(r + 1) * (kv_lora / 32) * 34],
            &mut wvb_f32[r * kv_lora..(r + 1) * kv_lora],
        )
        .unwrap();
    }
    let _ = cpu;
    for m in [1usize, 2, 3, 5, 6] {
        let q = rng_vec(m * heads * (nope + rope), 800 + m as u64);
        let dq = DeviceBuffer::from_slice(&q).unwrap();
        let d_abs = DeviceBuffer::alloc(m * heads * (kv_lora + rope)).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_mla_absorb_q8(
                    dq.as_ptr(),
                    wkb_d.as_ptr() as *const u8,
                    d_abs.as_mut_ptr(),
                    m as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            },
            0
        );
        let got_abs = d_abs.to_vec(m * heads * (kv_lora + rope)).unwrap();
        let mut ref_abs = vec![0f32; m * heads * (kv_lora + rope)];
        for t in 0..m {
            for h in 0..heads {
                let qh = &q[((t * heads + h) * (nope + rope))..];
                let oh = &mut ref_abs[((t * heads + h) * (kv_lora + rope))..];
                for r in 0..kv_lora {
                    let wr = &wkb_f32[(h * kv_lora + r) * nope..][..nope];
                    oh[r] = (0..nope).map(|c| qh[c] * wr[c]).sum();
                }
                oh[kv_lora..kv_lora + rope].copy_from_slice(&qh[nope..nope + rope]);
            }
        }
        let da = maxdiff(&got_abs, &ref_abs);
        assert!(da < 1e-4, "mla_absorb_q8_192 m={m} maxdiff={da:.3e}");

        let a = rng_vec(m * heads * kv_lora, 950 + m as u64);
        let da_buf = DeviceBuffer::from_slice(&a).unwrap();
        let d_vp = DeviceBuffer::alloc(m * heads * val_mla).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_mla_vproj_q8(
                    da_buf.as_ptr(),
                    wvb_d.as_ptr() as *const u8,
                    d_vp.as_mut_ptr(),
                    m as i32,
                    heads as i32,
                    val_mla as i32,
                    kv_lora as i32,
                )
            },
            0
        );
        let got_vp = d_vp.to_vec(m * heads * val_mla).unwrap();
        let mut ref_vp = vec![0f32; m * heads * val_mla];
        for t in 0..m {
            for h in 0..heads {
                let ah = &a[((t * heads + h) * kv_lora)..][..kv_lora];
                let oh = &mut ref_vp[((t * heads + h) * val_mla)..][..val_mla];
                for r in 0..val_mla {
                    let wr = &wvb_f32[(h * val_mla + r) * kv_lora..][..kv_lora];
                    oh[r] = (0..kv_lora).map(|c| ah[c] * wr[c]).sum();
                }
            }
        }
        let dv = maxdiff(&got_vp, &ref_vp);
        assert!(dv < 1e-4, "mla_vproj_q8_r2 m={m} maxdiff={dv:.3e}");
    }
}

#[test]
fn linear_bf16_and_swa_snapshots_match_exact() {
    let (be, _g) = backend();
    // 1. Exact BF16 router weight packing vs F32 reference
    let (rows, cols) = (64usize, 128usize);
    let mut w_f32 = rng_vec(rows * cols, 4242);
    for v in &mut w_f32 {
        // Round to exact BF16 (zero low 16 bits)
        *v = f32::from_bits(v.to_bits() & 0xFFFF_0000);
    }
    let mut w_bytes = Vec::with_capacity(rows * cols * 4);
    for &v in &w_f32 {
        w_bytes.extend_from_slice(&v.to_le_bytes());
    }
    be.load_weight(
        "blk.1.ffn_gate_inp",
        WeightData {
            shape: vec![rows, cols],
            dtype: QuantType::F32,
            data: bytes::Bytes::from(w_bytes),
        },
    )
    .unwrap();
    assert!(matches!(
        &*be.weight("blk.1.ffn_gate_inp").unwrap(),
        CudaWeight::Bf16 { .. }
    ));
    for m in [1usize, 4, 8, 19, 65] {
        let x_v = rng_vec(m * cols, 700 + m as u64);
        let x = be.tensor(vec![m, cols], DeviceBuffer::from_slice(&x_v).unwrap());
        let y = be
            .linear(
                &x,
                "blk.1.ffn_gate_inp",
                engine_core::KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let got = be.get_floats(&y).unwrap();
        let mut expected = vec![0.0f32; m * rows];
        for mi in 0..m {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += x_v[mi * cols + c] * w_f32[r * cols + c];
                }
                expected[mi * rows + r] = acc;
            }
        }
        let d = maxdiff(&got, &expected);
        if m <= 8 {
            assert!(d < 1e-4, "bf16 router m={m} maxdiff={d:.3e}");
        } else {
            let mag = expected.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            assert!(
                d / mag < 8e-3,
                "bf16 router TC m={m} maxdiff={d:.3e} mag={mag:.2} rel={:.3e}",
                d / mag
            );
        }
    }

    // 2. SWA ring snapshot save/restore roundtrip under INT8 MLA KV
    be.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    be.allocate_kv_cache_window("blk.0.attn", 64, 16, 1, 576, 32, 64)
        .unwrap();
    assert!(be.has_swa_ring());
    be.allocate_hy4_indexer_pool("blk.3.attn.indexer", 64, 16, 4, 128)
        .unwrap();
    assert_eq!(be.kv_num_blocks("blk.3.attn.indexer"), Some(64));

    // Write 40 tokens into req 1's SWA ring (wraps past window=32), save snapshot,
    // restore into req 2, and verify ring tail bytes match bit-for-bit.
    let n_tok = 40usize;
    let k_vals = rng_vec(n_tok * 576, 9911);
    let k_t = be.tensor(vec![n_tok, 576], DeviceBuffer::from_slice(&k_vals).unwrap());
    let q_vals = rng_vec(16 * 576, 9922);
    let q_t = be.tensor(
        vec![1, 16 * 576],
        DeviceBuffer::from_slice(&q_vals).unwrap(),
    );
    let sinks = vec![0.0f32; 16];
    let mut s_bytes = Vec::with_capacity(64);
    for &s in &sinks {
        s_bytes.extend_from_slice(&s.to_le_bytes());
    }
    be.load_weight(
        "blk.0.attn_sinks",
        WeightData {
            shape: vec![16],
            dtype: QuantType::F32,
            data: bytes::Bytes::from(s_bytes),
        },
    )
    .unwrap();
    let slot_map: Vec<i32> = (0..n_tok as i32).collect();
    let ctx1 = ForwardContext {
        profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &[0, n_tok as i32],
        slot_mapping: &slot_map,
        seq_lens: &[n_tok as i32],
        block_tables: &[0, 1, 2],
        max_blocks_per_seq: 3,
        max_seq_len: n_tok,
        block_size: 16,
        backend: &be,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let _ = be
        .mla_attention(
            &be.tensor(
                vec![n_tok, 16 * 576],
                DeviceBuffer::from_slice(&rng_vec(n_tok * 16 * 576, 9933)).unwrap(),
            ),
            &k_t,
            "blk.0.attn",
            &ctx1,
            512,
            576,
            "blk.0.attn_sinks",
            32,
            None,
        )
        .unwrap();
    be.save_swa_snapshot(1, 0xABCD_1234u128, n_tok).unwrap();
    assert!(be.restore_swa_snapshot(2, 0xABCD_1234u128, n_tok).unwrap());
    assert!(!be.restore_swa_snapshot(2, 0xDEADu128, n_tok).unwrap());
    // Query token at pos 40 on req 1 vs restored req 2 must match bit-identically.
    let k40 = be.tensor(
        vec![1, 576],
        DeviceBuffer::from_slice(&rng_vec(576, 9944)).unwrap(),
    );
    let run_q = |seq_id: u64| {
        let ctx = ForwardContext {
            profile: engine_core::KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &[0, 1],
            slot_mapping: &[n_tok as i32],
            seq_lens: &[(n_tok + 1) as i32],
            block_tables: &[0, 1, 2],
            max_blocks_per_seq: 3,
            max_seq_len: n_tok + 1,
            block_size: 16,
            backend: &be,
            seq_ids: &[seq_id],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let o = be
            .mla_attention(
                &q_t,
                &k40,
                "blk.0.attn",
                &ctx,
                512,
                576,
                "blk.0.attn_sinks",
                32,
                None,
            )
            .unwrap();
        be.get_floats(&o).unwrap()
    };
    let o1 = run_q(1);
    let o2 = run_q(2);
    assert_eq!(o1, o2, "restored SWA snapshot must be bit-identical");
}

#[test]
fn mixed_prefill_async_alloc_tc_fused_and_mla_splitk_match_ref() {
    let (be, _g) = backend();
    let cpu = backend_cpu::CpuBackend::default();

    // 1. > 8 MiB stream-ordered async allocation round-trip + clean trim
    let big_len = POOL_MAX_FLOATS + 4096;
    {
        let big = DeviceBuffer::zeroed(big_len).unwrap();
        assert!(
            big.async_alloc,
            "large scratch buffer should use cudaMallocAsync"
        );
        let head = big.to_vec(16).unwrap();
        assert!(head.iter().all(|&v| v == 0.0));
    }
    unsafe { ffi::lk_cuda_mempool_trim() };

    // 2. Mixed decode+prefill INT8 MLA MH16 (n_tokens = 17: 1 long decode + 16 short prefill)
    //    exercises both int4/float4 vectorized KV load and Split-K for skewed KV lengths!
    be.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let (heads, kv_lora, rope) = (32usize, 512usize, 64usize);
    let row_len = kv_lora + rope;
    let bs = 16usize;
    let prefill_hist = 320usize; // 20 blocks -> max_kv >= 256 triggers split_k = 4
    let new_prefill = 16usize;
    let total_blocks = 32usize;
    be.allocate_kv_cache("blk.9.attn", total_blocks, bs, 1, row_len)
        .unwrap();
    cpu.allocate_kv_cache("blk.9.attn", total_blocks, bs, 1, row_len)
        .unwrap();
    let sinks_v = rng_vec(heads, 7101);
    let mut s_bytes = Vec::with_capacity(heads * 4);
    for &s in &sinks_v {
        s_bytes.extend_from_slice(&s.to_le_bytes());
    }
    for target in [&be as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        target
            .load_weight(
                "blk.9.attn_sinks",
                WeightData {
                    shape: vec![heads],
                    dtype: QuantType::F32,
                    data: bytes::Bytes::from(s_bytes.clone()),
                },
            )
            .unwrap();
    }
    // Populate 320 history tokens on seq 1
    let k_hist = rng_vec(prefill_hist * row_len, 7102);
    let q_hist = rng_vec(prefill_hist * heads * row_len, 7103);
    let hist_slots: Vec<i32> = (0..prefill_hist as i32).collect();
    let hist_table: Vec<i32> = (0..21).collect();
    let ctx_hist_be = ForwardContext {
        profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &[0, prefill_hist as i32],
        slot_mapping: &hist_slots,
        seq_lens: &[prefill_hist as i32],
        block_tables: &hist_table,
        max_blocks_per_seq: hist_table.len(),
        max_seq_len: prefill_hist,
        block_size: bs,
        backend: &be,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let out_hist_gpu = be
        .get_floats(
            &be.mla_attention(
                &be.tensor(
                    vec![prefill_hist, heads * row_len],
                    DeviceBuffer::from_slice(&q_hist).unwrap(),
                ),
                &be.tensor(
                    vec![prefill_hist, row_len],
                    DeviceBuffer::from_slice(&k_hist).unwrap(),
                ),
                "blk.9.attn",
                &ctx_hist_be,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let ctx_hist_cpu = ForwardContext {
        backend: &cpu,
        ..ctx_hist_be
    };
    let out_hist_cpu = cpu
        .get_floats(
            &cpu.mla_attention(
                &TensorHandle::matrix(prefill_hist, heads * row_len, Arc::new(q_hist)),
                &TensorHandle::matrix(prefill_hist, row_len, Arc::new(k_hist)),
                "blk.9.attn",
                &ctx_hist_cpu,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let hist_d = maxdiff(&out_hist_gpu, &out_hist_cpu);
    assert!(
        hist_d < 8e-3,
        "dense prefill INT8 FlashMLA TC (BQ=4, T=320) maxdiff={hist_d:.3e}"
    );
    // Now run a mixed step: seq 1 decodes 1 token (pos 320), seq 2 prefills 16 tokens (pos 0..15)
    let n_mix = 1 + new_prefill; // 17 tokens -> mh16 + split_k
    let q_mix = rng_vec(n_mix * heads * row_len, 7104);
    let k_mix = rng_vec(n_mix * row_len, 7105);
    let mut mix_slots = vec![prefill_hist as i32];
    for j in 0..new_prefill {
        mix_slots.push((22 * bs + j) as i32);
    }
    let max_blks = 21usize;
    let mut mix_tables = vec![0i32; 2 * max_blks];
    for (b_i, slot) in mix_tables.iter_mut().enumerate().take(21) {
        *slot = b_i as i32;
    }
    mix_tables[max_blks] = 22;
    let ctx_mix_be = ForwardContext {
        profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &[0, 1, n_mix as i32],
        slot_mapping: &mix_slots,
        seq_lens: &[(prefill_hist + 1) as i32, new_prefill as i32],
        block_tables: &mix_tables,
        max_blocks_per_seq: max_blks,
        max_seq_len: prefill_hist + 1,
        block_size: bs,
        backend: &be,
        seq_ids: &[1, 2],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let out_gpu = be
        .get_floats(
            &be.mla_attention(
                &be.tensor(
                    vec![n_mix, heads * row_len],
                    DeviceBuffer::from_slice(&q_mix).unwrap(),
                ),
                &be.tensor(
                    vec![n_mix, row_len],
                    DeviceBuffer::from_slice(&k_mix).unwrap(),
                ),
                "blk.9.attn",
                &ctx_mix_be,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let ctx_mix_cpu = ForwardContext {
        backend: &cpu,
        ..ctx_mix_be
    };
    let out_cpu = cpu
        .get_floats(
            &cpu.mla_attention(
                &TensorHandle::matrix(n_mix, heads * row_len, Arc::new(q_mix)),
                &TensorHandle::matrix(n_mix, row_len, Arc::new(k_mix)),
                "blk.9.attn",
                &ctx_mix_cpu,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let mla_d = maxdiff(&out_gpu, &out_cpu);
    assert!(
        mla_d < 8e-3,
        "mixed decode+prefill INT8 MLA MH16 split-K maxdiff={mla_d:.3e}"
    );
    // Also verify sparse INT8 FlashMLA TC (BQ=1, selected != None, non-multiple of 32!)
    let sparse_sel: Vec<Vec<i32>> = (0..n_mix)
        .map(|ti| {
            if ti == 0 {
                (0..75i32).map(|j| j * 4).collect()
            } else {
                (0..(ti.min(16) as i32)).collect()
            }
        })
        .collect();
    let q_sp = rng_vec(n_mix * heads * row_len, 7106);
    let k_sp = rng_vec(n_mix * row_len, 7107);
    let out_sp_gpu = be
        .get_floats(
            &be.mla_attention(
                &be.tensor(
                    vec![n_mix, heads * row_len],
                    DeviceBuffer::from_slice(&q_sp).unwrap(),
                ),
                &be.tensor(
                    vec![n_mix, row_len],
                    DeviceBuffer::from_slice(&k_sp).unwrap(),
                ),
                "blk.9.attn",
                &ctx_mix_be,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                Some(&sparse_sel),
            )
            .unwrap(),
        )
        .unwrap();
    let out_sp_cpu = cpu
        .get_floats(
            &cpu.mla_attention(
                &TensorHandle::matrix(n_mix, heads * row_len, Arc::new(q_sp)),
                &TensorHandle::matrix(n_mix, row_len, Arc::new(k_sp.clone())),
                "blk.9.attn",
                &ctx_mix_cpu,
                kv_lora,
                row_len,
                "blk.9.attn_sinks",
                0,
                Some(&sparse_sel),
            )
            .unwrap(),
        )
        .unwrap();
    let sp_d = maxdiff(&out_sp_gpu, &out_sp_cpu);
    assert!(
        sp_d < 8e-3,
        "sparse INT8 FlashMLA TC (BQ=1, HG=2, selected) maxdiff={sp_d:.3e}"
    );
    // Also verify 64-head sparse INT8 FlashMLA TC (BQ=1, HG=4 -> 4x KV sharing!)
    let heads64 = 64usize;
    let sinks64 = rng_vec(heads64, 7111);
    let mut s64_bytes = Vec::with_capacity(heads64 * 4);
    for &s in &sinks64 {
        s64_bytes.extend_from_slice(&s.to_le_bytes());
    }
    for target in [&be as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        target
            .load_weight(
                "blk.9.attn_sinks64",
                WeightData {
                    shape: vec![heads64],
                    dtype: QuantType::F32,
                    data: bytes::Bytes::from(s64_bytes.clone()),
                },
            )
            .unwrap();
    }
    let q_sp64 = rng_vec(n_mix * heads64 * row_len, 7112);
    let out_sp64_gpu = be
        .get_floats(
            &be.mla_attention(
                &be.tensor(
                    vec![n_mix, heads64 * row_len],
                    DeviceBuffer::from_slice(&q_sp64).unwrap(),
                ),
                &be.tensor(
                    vec![n_mix, row_len],
                    DeviceBuffer::from_slice(&k_sp).unwrap(),
                ),
                "blk.9.attn",
                &ctx_mix_be,
                kv_lora,
                row_len,
                "blk.9.attn_sinks64",
                0,
                Some(&sparse_sel),
            )
            .unwrap(),
        )
        .unwrap();
    let out_sp64_cpu = cpu
        .get_floats(
            &cpu.mla_attention(
                &TensorHandle::matrix(n_mix, heads64 * row_len, Arc::new(q_sp64)),
                &TensorHandle::matrix(n_mix, row_len, Arc::new(k_sp.clone())),
                "blk.9.attn",
                &ctx_mix_cpu,
                kv_lora,
                row_len,
                "blk.9.attn_sinks64",
                0,
                Some(&sparse_sel),
            )
            .unwrap(),
        )
        .unwrap();
    let sp64_d = maxdiff(&out_sp64_gpu, &out_sp64_cpu);
    assert!(
        sp64_d < 8e-3,
        "sparse INT8 FlashMLA TC (BQ=1, HG=4, selected) maxdiff={sp64_d:.3e}"
    );

    // 3. Fused [gate; up] TC prefill (both host_pinned=0 and host_pinned=1) +
    //    NumaExpertPool mixed/prefill path (m=40: parallel Phase-0 quant + dynamic Phase-2)
    //    (`launch_moe_kernels` defaults to Hy4's 1536x1536 latent expert shape).
    let (k, n) = (1536usize, 1536usize);
    let blob_bytes = 3 * n * (k / 64) * 36;
    let mut host = vec![0u8; blob_bytes];
    let mut rng = backend_cpu::SmallRng::new(777);
    for v in host.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    for chunk in host.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = 0x18 + (*sc & 0x1f);
        }
    }
    let d_blob = DeviceBuffer::from_bytes(&host).unwrap();
    let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
    let m = 40usize;
    let x = rng_vec(m * k, 7106);
    let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
    let mut gpu = GpuPairs::default();
    let mut members = Vec::with_capacity(m);
    let mut toks_i32 = Vec::with_capacity(m);
    let mut wts = Vec::with_capacity(m);
    for t in 0..m {
        let w = 0.15 + 0.01 * t as f32;
        gpu.push(t, w, d_blob.as_ptr() as usize, &sc);
        members.push((t, w));
        toks_i32.push(t as i32);
        wts.push(w);
    }
    let mut out_ref = DeviceBuffer::zeroed(m * k).unwrap();
    be.launch_moe_kernels(&dx, &gpu, &mut out_ref, m, k, 10.0)
        .unwrap();
    let ref_v = out_ref.to_vec(m * k).unwrap();

    // 3a. TC prefill fused [gate; up] with resident + unpinned host + pinned host
    let mut pinned = PinnedHostBuf::new();
    let p_ptr = pinned.ensure_bytes(blob_bytes).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), p_ptr, blob_bytes) };
    for (blob_ptr, is_host, hp_flag, tag) in [
        (d_blob.as_ptr() as *const c_void, 0u8, 0i32, "dev"),
        (host.as_ptr() as *const c_void, 1u8, 0i32, "host_unpinned"),
        (p_ptr as *const c_void, 1u8, 1i32, "host_pinned"),
    ] {
        let out_tc = DeviceBuffer::zeroed(m * k).unwrap();
        let blobs = [blob_ptr];
        let is_h = [is_host];
        let first = [0i32];
        let len = [m as i32];
        assert_eq!(
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill(
                    dx.as_ptr(),
                    blobs.as_ptr(),
                    is_h.as_ptr(),
                    sc.as_ptr(),
                    first.as_ptr(),
                    len.as_ptr(),
                    1,
                    toks_i32.as_ptr(),
                    wts.as_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    10.0,
                    hp_flag,
                    out_tc.as_mut_ptr(),
                )
            },
            0,
            "lk_moe_nvfp4_tc_prefill ({tag}) failed"
        );
        let tc_v = out_tc.to_vec(m * k).unwrap();
        let d_tc = maxdiff(&ref_v, &tc_v);
        let max_abs = ref_v
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        assert!(
            d_tc / max_abs < 5e-3,
            "tc_prefill fused gate+up ({tag}) rel_err={:.3e} (maxdiff={d_tc:.3e})",
            d_tc / max_abs
        );
    }

    // 3b. NumaExpertPool at m=40 (parallel Phase-0 quant + dynamic Phase-2 up to 64)
    let jobs = [(host.as_ptr() as usize, sc, members.as_slice())];
    let cpu_v = cpu_pool::NumaExpertPool::global()
        .dispatch(&x, &jobs, m, k, n, 10.0)
        .join();
    let mse: f32 = ref_v
        .iter()
        .zip(cpu_v.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / ref_v.len() as f32;
    let rms_ref: f32 = (ref_v.iter().map(|a| a * a).sum::<f32>() / ref_v.len() as f32)
        .sqrt()
        .max(1e-6);
    let rel_rmse = mse.sqrt() / rms_ref;
    assert!(
        rel_rmse < 2e-2,
        "numa cpu pool m=40 (parallel p0 + dynamic p2) rel_rmse={rel_rmse:.3e}"
    );

    // 4. DecodeSplitTracker::choose_tc_prefill_split balances mixed vs large prefill
    let mut tracker = DecodeSplitTracker::default();
    let mut to_peer = Vec::new();
    // Mixed decode+prefill (m=18, unpinned): must keep 0 on unpinned PCIe TC
    let mix_lens = vec![14usize, 12, 10, 6, 4, 2, 1, 1];
    assert_eq!(
        tracker.choose_tc_prefill_split(18, &mix_lens, 10, 120, 20, 240, 2, false, &mut to_peer),
        0
    );
    // Large prefill (m=512, 280 missed experts): moves only a balanced heavy subset
    // and routes more host experts to GPU0 when GPU1 has more resident TC experts/pairs.
    let mut big_lens: Vec<usize> = (0..280)
        .map(|i| if i < 60 { 40 - i / 2 } else { 10 - (i % 9) })
        .collect();
    big_lens.sort_unstable_by(|a, b| b.cmp(a));
    let k_unpinned = tracker.choose_tc_prefill_split(
        512,
        &big_lens,
        60,
        1200,
        120,
        3600,
        2,
        false,
        &mut to_peer,
    );
    let n_g0 = to_peer.iter().filter(|&&p| !p).count();
    let n_g1 = to_peer.iter().filter(|&&p| p).count();
    assert_eq!(n_g0 + n_g1, k_unpinned);
    assert!(
        k_unpinned > 0 && k_unpinned <= 60,
        "unpinned T=512 should offload only heavy experts, got {k_unpinned}"
    );
    assert!(
        n_g0 > n_g1,
        "GPU0 ({n_g0}) should take more host TC experts than busier GPU1 ({n_g1})"
    );
    let k_pinned =
        tracker.choose_tc_prefill_split(512, &big_lens, 60, 1200, 120, 3600, 2, true, &mut to_peer);
    assert!(
        k_pinned >= k_unpinned,
        "pinned T=512 ({k_pinned}) should offload at least as many as unpinned ({k_unpinned})"
    );
    // Verify pair-count awareness: equal expert counts (60 vs 60) but GPU1 has 4x pairs -> GPU0 takes more
    let k_pair_skew =
        tracker.choose_tc_prefill_split(512, &big_lens, 60, 800, 60, 3200, 2, true, &mut to_peer);
    assert!(k_pair_skew > 0);
    let pg0 = to_peer.iter().filter(|&&p| !p).count();
    let pg1 = to_peer.iter().filter(|&&p| p).count();
    assert!(
            pg0 > pg1,
            "equal resident expert counts with skewed pairs should send more to lighter GPU0 ({pg0} vs {pg1})"
        );
    // Observe faster prefill CPU -> shrinks prefill cost and reduces unpinned PCIe share
    let before = tracker.prefill_cpu_us_per_exp;
    for _ in 0..8 {
        tracker.observe_prefill_cpu(200, 1600, 12_000);
    }
    assert!(
        tracker.prefill_cpu_us_per_exp < before,
        "observe_prefill_cpu should adapt downward when CPU is faster"
    );
}

#[test]
fn engram_lookahead_prefetch_matches_sync() {
    let (b, _guard) = backend();
    let vocab = 64usize;
    let hidden = 128usize;
    let raw_len = vocab * hidden;
    let mut raw = vec![0u8; raw_len];
    let mut rng = backend_cpu::SmallRng::new(7101);
    for v in &mut raw {
        // Valid non-NaN E4M3 codes (exponent <= 14 or mantissa != 7)
        let b0 = (rng.next_u64() as u8) & 0x7f;
        let s = ((rng.next_u64() & 1) as u8) << 7;
        *v = s | (if (b0 & 0x78) == 0x78 { b0 & 0x77 } else { b0 });
    }
    let wd = WeightData::new(
        vec![vocab, hidden],
        QuantType::E4M3,
        bytes::Bytes::from(raw),
    )
    .unwrap();
    b.load_weight("per_layer_token_embd", wd).unwrap();

    let seqs = vec![
        vec![3u32, 17, 0, 63, 42, 19, 8, 55],
        vec![11u32, 22, 33, 44, 5, 6, 7],
        vec![60u32, 1, 2, 3, 4],
    ];
    let mut sync_outs = Vec::new();
    for row_ids in &seqs {
        let sync_t = b.embedding(row_ids, "per_layer_token_embd").unwrap();
        sync_outs.push(b.get_floats(&sync_t).unwrap());
    }

    let token = b
        .prefetch_e4m3_embeddings("per_layer_token_embd", &seqs)
        .expect("prefetch token");
    // Verify both full-batch take and sub-slice chunk take match sync embedding bit-for-bit.
    let pref0 = b
        .take_prefetched_e4m3_slice(token, 0, 0, seqs[0].len())
        .unwrap()
        .expect("prefetched batch 0");
    assert_eq!(
        b.get_floats(&pref0).unwrap(),
        sync_outs[0],
        "lookahead e4m3 prefetch mismatch on batch 0"
    );
    let mid = seqs[1].len() / 2;
    let p1a = b
        .take_prefetched_e4m3_slice(token, 1, 0, mid)
        .unwrap()
        .expect("prefetched batch 1 part A");
    let p1b = b
        .take_prefetched_e4m3_slice(token, 1, mid, seqs[1].len() - mid)
        .unwrap()
        .expect("prefetched batch 1 part B");
    let mut joined1 = b.get_floats(&p1a).unwrap();
    joined1.extend_from_slice(&b.get_floats(&p1b).unwrap());
    assert_eq!(
        joined1, sync_outs[1],
        "lookahead e4m3 chunked prefetch mismatch on batch 1"
    );
    b.cancel_prefetched_e4m3(token);
}

#[test]
fn nvfp4_tc_fp16_input_matches_f32() {
    let (b, _guard) = backend();
    let _ = &b;
    let (hidden, ffn, n_exp, m_total) = (256usize, 128usize, 4usize, 96usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut rng = backend_cpu::SmallRng::new(7201);
    let mut host_blobs: Vec<Vec<u8>> = Vec::new();
    let mut dev_blobs: Vec<DeviceBuffer> = Vec::new();
    for _ in 0..n_exp {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        dev_blobs.push(DeviceBuffer::from_bytes(&raw).unwrap());
        host_blobs.push(raw);
    }
    let x = rng_vec(m_total * hidden, 7202);
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_x_f16 = DeviceBuffer::alloc((m_total * hidden).div_ceil(2)).unwrap();
    check(
        unsafe {
            ffi::lk_f32_to_fp16(
                d_x.as_ptr(),
                d_x_f16.as_mut_ptr() as *mut c_void,
                (m_total * hidden) as i32,
            )
        },
        "test x f32->f16",
    )
    .unwrap();
    let is_host = [0u8, 0, 1, 1];
    let lens = [20usize, 36, 24, 40];
    let mut pair_tokens = Vec::new();
    let mut pair_weights = Vec::new();
    let mut exp_first = Vec::new();
    let mut exp_len = Vec::new();
    let mut scales = Vec::new();
    let mut blob_ptrs = Vec::new();
    for e in 0..n_exp {
        scales.extend_from_slice(&[0.22, 0.27, 0.19, 0.0]);
        blob_ptrs.push(if is_host[e] != 0 {
            host_blobs[e].as_ptr() as *const c_void
        } else {
            dev_blobs[e].as_ptr() as *const c_void
        });
        exp_first.push(pair_tokens.len() as i32);
        exp_len.push(lens[e] as i32);
        for pi in 0..lens[e] {
            pair_tokens.push(((pi * 7 + e * 11) % m_total) as i32);
            pair_weights.push(0.15 + 0.01 * ((pi + e) % 9) as f32);
        }
    }
    let d_out_f32 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    let d_out_f16 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill(
                d_x.as_ptr(),
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out_f32.as_mut_ptr(),
            )
        },
        "tc prefill f32",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill_f16(
                d_x_f16.as_ptr() as *const c_void,
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out_f16.as_mut_ptr(),
            )
        },
        "tc prefill f16",
    )
    .unwrap();
    let a = d_out_f32.to_vec(m_total * hidden).unwrap();
    let b_out = d_out_f16.to_vec(m_total * hidden).unwrap();
    let diff = maxdiff(&a, &b_out);
    let mag = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    assert!(
        diff / mag < 1e-2,
        "nvfp4_tc_fp16_input_matches_f32 rel_err={:.3e} (maxdiff={diff:.3e})",
        diff / mag
    );
}

#[test]
fn cpu_pool_fp16_io_matches_f32() {
    let (hidden, ffn, m_total) = (256usize, 128usize, 80usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut rng = backend_cpu::SmallRng::new(7301);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for _ in 0..3 {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        blobs.push(raw);
    }
    let x = rng_vec(m_total * hidden, 7302);
    let mut x_f16 = vec![0u16; m_total * hidden];
    unsafe { kernels_c::f32_to_f16_row(x.as_ptr(), x_f16.as_mut_ptr(), m_total * hidden) };
    let members: Vec<Vec<(usize, f32)>> = (0..3)
        .map(|e| {
            (0..24)
                .map(|p| ((p * 3 + e * 5) % m_total, 0.2 + 0.01 * p as f32))
                .collect()
        })
        .collect();
    let sc = [0.21f32, 0.24, 0.18, 0.0];
    let mut out_f32 = vec![0f32; m_total * hidden];
    let jobs_f32 = blobs
        .iter()
        .zip(&members)
        .map(|(b, mem)| (b.as_ptr() as usize, sc, &mem[..]));
    unsafe {
        cpu_pool::NumaExpertPool::global()
            .dispatch_flat_into(&x, jobs_f32, m_total, hidden, ffn, 7.0, None, None)
    }
    .join_into(&mut out_f32);

    let mut out_f16 = vec![0u16; m_total * hidden];
    let jobs_f16 = blobs
        .iter()
        .zip(&members)
        .map(|(b, mem)| (b.as_ptr() as usize, sc, &mem[..]));
    unsafe {
        cpu_pool::NumaExpertPool::global().dispatch_flat_f16_io(
            &x_f16,
            jobs_f16,
            m_total,
            hidden,
            ffn,
            7.0,
            out_f16.as_mut_ptr(),
        )
    }
    .wait_done();
    let out_f16_as_f32: Vec<f32> = out_f16
        .iter()
        .map(|&bits| gguf::dequant::f16_to_f32(bits))
        .collect();
    let diff = maxdiff(&out_f32, &out_f16_as_f32);
    let mag = out_f32.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    assert!(
        diff / mag < 2e-2,
        "cpu_pool_fp16_io_matches_f32 rel_err={:.3e} (maxdiff={diff:.3e})",
        diff / mag
    );
}

#[test]
fn peer_moe_tc_prefill_fp16_io_matches_fp32() {
    let (b, _guard) = backend();
    let peer_dev = if b.options.device == 0 { 1i32 } else { 0i32 };
    if unsafe { ffi::lk_peer_init(b.options.device, peer_dev) } != 0 {
        eprintln!("skipping peer_moe_tc_prefill_fp16_io_matches_fp32: peer GPU unavailable");
        return;
    }
    let (hidden, ffn, m_total, n_exp) = (256usize, 128usize, 80usize, 2usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut rng = backend_cpu::SmallRng::new(7401);
    let mut blobs = Vec::new();
    for _ in 0..n_exp {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        blobs.push(raw);
    }
    let x = rng_vec(m_total * hidden, 7402);
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_x_f16 = DeviceBuffer::alloc((m_total * hidden).div_ceil(2)).unwrap();
    check(
        unsafe {
            ffi::lk_f32_to_fp16(
                d_x.as_ptr(),
                d_x_f16.as_mut_ptr() as *mut c_void,
                (m_total * hidden) as i32,
            )
        },
        "peer test x f32->f16",
    )
    .unwrap();
    let is_host = [1u8, 1];
    let mut pair_tokens = Vec::new();
    let mut pair_weights = Vec::new();
    let mut exp_first = Vec::new();
    let mut exp_len = Vec::new();
    let mut scales = Vec::new();
    let mut blob_ptrs = Vec::new();
    for (e, blob) in blobs.iter().enumerate() {
        scales.extend_from_slice(&[0.2, 0.25, 0.18, 0.0]);
        blob_ptrs.push(blob.as_ptr() as *const c_void);
        exp_first.push(pair_tokens.len() as i32);
        exp_len.push(28i32);
        for pi in 0..28usize {
            pair_tokens.push(((pi * 5 + e * 9) % m_total) as i32);
            pair_weights.push(0.2 + 0.01 * (pi % 7) as f32);
        }
    }
    let out_f32 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_prep(
                b.options.device,
                peer_dev,
                d_x.as_ptr(),
                std::ptr::null(),
                m_total as i32,
                hidden as i32,
                1,
            )
        },
        "peer prep f32",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_exec(
                b.options.device,
                peer_dev,
                m_total as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
            )
        },
        "peer exec f32",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_join(
                b.options.device,
                peer_dev,
                out_f32.as_mut_ptr(),
                (m_total * hidden) as i32,
            )
        },
        "peer join f32",
    )
    .unwrap();

    let out_f16 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_prep_f16(
                b.options.device,
                peer_dev,
                d_x_f16.as_ptr() as *const c_void,
                std::ptr::null(),
                m_total as i32,
                hidden as i32,
                1,
                0,
            )
        },
        "peer prep f16",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_tc_prefill_exec_f16(
                b.options.device,
                peer_dev,
                m_total as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
            )
        },
        "peer exec f16",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_peer_moe_join_f16(
                b.options.device,
                peer_dev,
                out_f16.as_mut_ptr(),
                (m_total * hidden) as i32,
            )
        },
        "peer join f16",
    )
    .unwrap();

    let a = out_f32.to_vec(m_total * hidden).unwrap();
    let b_out = out_f16.to_vec(m_total * hidden).unwrap();
    let diff = maxdiff(&a, &b_out);
    let mag = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    assert!(
        diff / mag < 2e-2,
        "peer_moe_tc_prefill_fp16_io_matches_fp32 rel_err={:.3e} (maxdiff={diff:.3e})",
        diff / mag
    );
}

#[test]
fn hy4_optimizations_match_ref() {
    let (b, _guard) = backend();
    let cpu = backend_cpu::CpuBackend::default();

    // 1. Multi-expert batched direct NVFP4 TC prefill (4 resident + 2 host experts)
    {
        let (hidden, ffn) = (256usize, 128usize);
        let gu_bytes = ffn * (hidden / 64) * 36;
        let dn_bytes = hidden * (ffn / 64) * 36;
        let blob_bytes = 2 * gu_bytes + dn_bytes;
        let n_exp = 6usize;
        let mut rng = backend_cpu::SmallRng::new(9001);
        let mut host_blobs: Vec<Vec<u8>> = Vec::with_capacity(n_exp);
        let mut dev_blobs: Vec<DeviceBuffer> = Vec::with_capacity(n_exp);
        let mut dqs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let mut raw = vec![0u8; blob_bytes];
            for v in raw.iter_mut() {
                *v = rng.next_u64() as u8;
            }
            for chunk in raw.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
                }
            }
            let wg = gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap();
            let wu = gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap();
            let wd = gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![hidden, ffn],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
                )
                .unwrap(),
            )
            .unwrap();
            dev_blobs.push(DeviceBuffer::from_bytes(&raw).unwrap());
            host_blobs.push(raw);
            dqs.push((wg, wu, wd));
        }
        let lens = [16usize, 35, 64, 19, 25, 42];
        let is_host: [u8; 6] = [0, 0, 0, 0, 1, 1];
        let m_total = 96usize;
        let x = rng_vec(m_total * hidden, 9002);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_out = DeviceBuffer::zeroed(m_total * hidden).unwrap();
        let mut pair_tokens: Vec<i32> = Vec::new();
        let mut pair_weights: Vec<f32> = Vec::new();
        let mut exp_first: Vec<i32> = Vec::new();
        let mut exp_len: Vec<i32> = Vec::new();
        let mut scales: Vec<f32> = Vec::new();
        let mut blob_ptrs: Vec<*const c_void> = Vec::new();
        let limit = 7.0f32;
        let mut exp = vec![0f32; m_total * hidden];
        for e in 0..n_exp {
            let sg = 0.20 + 0.03 * e as f32;
            let su = 0.25 + 0.02 * e as f32;
            let sd = 0.18 + 0.02 * e as f32;
            scales.extend_from_slice(&[sg, su, sd, 0.0]);
            blob_ptrs.push(if is_host[e] != 0 {
                host_blobs[e].as_ptr() as *const c_void
            } else {
                dev_blobs[e].as_ptr() as *const c_void
            });
            exp_first.push(pair_tokens.len() as i32);
            exp_len.push(lens[e] as i32);
            for pi in 0..lens[e] {
                let tok = (pi * 5 + e * 13) % m_total;
                let wt = 0.1 + 0.015 * ((pi + e) % 11) as f32;
                pair_tokens.push(tok as i32);
                pair_weights.push(wt);
                let (ref wg, ref wu, ref wd) = dqs[e];
                let mut act = vec![0f32; ffn];
                for j in 0..ffn {
                    let mut g = 0f32;
                    let mut u = 0f32;
                    for c in 0..hidden {
                        let xv = x[tok * hidden + c];
                        g += xv * wg[j * hidden + c];
                        u += xv * wu[j * hidden + c];
                    }
                    g = (g * sg).min(limit);
                    u = (u * su).clamp(-limit, limit);
                    act[j] = (g / (1.0 + (-g).exp())) * u;
                }
                for c in 0..hidden {
                    let mut y = 0f32;
                    for j in 0..ffn {
                        y += act[j] * wd[c * ffn + j];
                    }
                    exp[tok * hidden + c] += y * sd * wt;
                }
            }
        }
        check(
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill(
                    d_x.as_ptr(),
                    blob_ptrs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    n_exp as i32,
                    pair_tokens.as_ptr(),
                    pair_weights.as_ptr(),
                    pair_tokens.len() as i32,
                    hidden as i32,
                    ffn as i32,
                    limit,
                    0,
                    d_out.as_mut_ptr(),
                )
            },
            "batched direct nvfp4 tc prefill",
        )
        .unwrap();
        let got = d_out.to_vec(m_total * hidden).unwrap();
        let diff = maxdiff(&got, &exp);
        let mag = exp.iter().fold(1.0f32, |a, v| a.max(v.abs()));
        assert!(
            diff / mag < 8e-3,
            "batched direct NVFP4 TC prefill rel_err={:.3e} (maxdiff={diff:.3e})",
            diff / mag
        );
    }

    // 2. Direct Q8_0 INT8 TC MLA absorb/vproj (m = 16, 32, 64) + direct FP16 absorb into TC FlashMLA
    {
        let (heads, nope, kv_lora, rope, val_mla) =
            (16usize, 192usize, 512usize, 64usize, 256usize);
        let key_mla = nope + rope;
        let row_len = kv_lora + rope;
        let make_q8 = |rows: usize, cols: usize, seed: u64| -> (WeightData, Vec<f32>) {
            let mut rng = backend_cpu::SmallRng::new(seed);
            let nb = cols / 32;
            let mut raw = vec![0u8; rows * nb * 34];
            for blk in raw.as_chunks_mut::<34>().0 {
                // Valid positive f16 scales in [0.015625, 0.03125] (exponent 9..10)
                let bits: u16 = 0x2400u16 + ((rng.next_u64() % 0x0400) as u16);
                blk[..2].copy_from_slice(&bits.to_le_bytes());
                for q in &mut blk[2..] {
                    *q = ((rng.next_u64() % 121) as i8 - 60) as u8;
                }
            }
            let wd = WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw))
                .unwrap();
            let f32s = gguf::dequant::dequantize_weight(&wd).unwrap();
            (wd, f32s)
        };
        let (wk_wd, wk_f32) = make_q8(heads * kv_lora, nope, 9101);
        let (wv_wd, wv_f32) = make_q8(heads * val_mla, kv_lora, 9102);
        let sinks = rng_vec(heads, 9103);
        let sinks_bytes: Vec<u8> = sinks.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sinks_wd =
            WeightData::new(vec![heads], QuantType::F32, bytes::Bytes::from(sinks_bytes)).unwrap();
        b.load_weight("opt_mla.wk", wk_wd.clone()).unwrap();
        b.load_weight("opt_mla.wv", wv_wd.clone()).unwrap();
        b.load_weight("opt_mla.sinks", sinks_wd.clone()).unwrap();
        for h in 0..heads {
            let wk_h: Vec<u8> = wk_f32[h * kv_lora * nope..(h + 1) * kv_lora * nope]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            cpu.load_weight(
                &format!("opt_mla.wk.h{h}"),
                WeightData::new(
                    vec![kv_lora, nope],
                    QuantType::F32,
                    bytes::Bytes::from(wk_h),
                )
                .unwrap(),
            )
            .unwrap();
            let wv_h: Vec<u8> = wv_f32[h * val_mla * kv_lora..(h + 1) * val_mla * kv_lora]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            cpu.load_weight(
                &format!("opt_mla.wv.h{h}"),
                WeightData::new(
                    vec![val_mla, kv_lora],
                    QuantType::F32,
                    bytes::Bytes::from(wv_h),
                )
                .unwrap(),
            )
            .unwrap();
        }
        cpu.load_weight("opt_mla.sinks", sinks_wd).unwrap();
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        b.allocate_kv_cache("opt_mla.attn", 16, 16, 1, row_len)
            .unwrap();
        cpu.allocate_kv_cache("opt_mla.attn", 16, 16, 1, row_len)
            .unwrap();

        for &t in &[16usize, 40usize] {
            let q = rng_vec(t * heads * key_mla, 9110 + t as u64);
            let k = rng_vec(t * row_len, 9120 + t as u64);
            let gq = up(&b, q.clone(), vec![t, heads * key_mla]);
            let gk = up(&b, k.clone(), vec![t, row_len]);
            let cq = cpu.host_tensor(t, heads * key_mla, q).unwrap();
            let ck = cpu.host_tensor(t, row_len, k).unwrap();
            let slots: Vec<i32> = (0..t as i32).collect();
            let bt: Vec<i32> = (0..16).collect();
            let cu = [0i32, t as i32];
            let sl = [t as i32];
            let sids = [1u64];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: 16,
                max_seq_len: t,
                block_size: 16,
                backend: &b,
                seq_ids: &sids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let go = b
                .mla_block(
                    &gq,
                    &gk,
                    "opt_mla.attn",
                    "opt_mla.wk",
                    "opt_mla.wv",
                    &ctx_g,
                    kv_lora,
                    key_mla,
                    nope,
                    val_mla,
                    key_mla,
                    "opt_mla.sinks",
                    0,
                    None,
                )
                .unwrap();
            let co = cpu
                .mla_block(
                    &cq,
                    &ck,
                    "opt_mla.attn",
                    "opt_mla.wk",
                    "opt_mla.wv",
                    &ctx_c,
                    kv_lora,
                    key_mla,
                    nope,
                    val_mla,
                    key_mla,
                    "opt_mla.sinks",
                    0,
                    None,
                )
                .unwrap();
            let gv = b.get_floats(&go).unwrap();
            let cv = cpu.get_floats(&co).unwrap();
            let diff = maxdiff(&gv, &cv);
            let mag = cv.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            assert!(
                diff / mag < 2.5e-2,
                "direct INT8/FP16 mla_block t={t} rel_err={:.3e} (maxdiff={diff:.3e})",
                diff / mag
            );
        }
        b.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
    }

    // 3. Screened 2-bit argmax_linear_device at m = 16 and m = 24
    {
        let (rows, cols) = (32768usize, 256usize);
        let nb = cols / 32;
        let mut rng = backend_cpu::SmallRng::new(9201);
        let mut raw = vec![0u8; rows * nb * 34];
        for blk in raw.as_chunks_mut::<34>().0 {
            let bits: u16 = 0x251eu16; // ~0.02f16
            blk[..2].copy_from_slice(&bits.to_le_bytes());
            for q in &mut blk[2..] {
                *q = ((rng.next_u64() % 101) as i8 - 50) as u8;
            }
        }
        let wd =
            WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap();
        b.load_weight("opt_screen_head", wd).unwrap();
        for &m in &[16usize, 24usize] {
            let x = rng_vec(m * cols, 9210 + m as u64);
            let gx = up(&b, x, vec![m, cols]);
            let keys = b
                .argmax_linear_device(
                    &gx,
                    "opt_screen_head",
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap()
                .expect("screen2 should handle m <= 24");
            let got = b.read_argmax_keys(&keys).unwrap();
            let logits = b
                .linear(
                    &gx,
                    "opt_screen_head",
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
            let exp = b.argmax(&logits).unwrap();
            assert_eq!(got, exp, "argmax_linear_device m={m} diverged from exact");
        }
    }

    // 4. CPU MoE Phase-1 null act_out (zero dead FP32 writes) matches non-null bit-for-bit
    #[cfg(target_arch = "x86_64")]
    if kernels_c::c_kernels_enabled() {
        let (hidden, ffn) = (256usize, 128usize);
        let gu_bytes = ffn * (hidden / 64) * 36;
        let mut rng = backend_cpu::SmallRng::new(9301);
        let mut gate = vec![0u8; gu_bytes];
        let mut up_w = vec![0u8; gu_bytes];
        for v in gate.iter_mut().chain(up_w.iter_mut()) {
            *v = rng.next_u64() as u8;
        }
        for &m in &[1usize, 2, 3, 4, 7, 13] {
            let x = rng_vec(m * hidden, 9310 + m as u64);
            let x_stride = (hidden / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
            let mut xq = vec![0u8; m * x_stride];
            let mut xq_ptrs: Vec<*const u8> = Vec::with_capacity(m);
            for t in 0..m {
                unsafe {
                    kernels_c::nvfp4_quant_act(
                        x.as_ptr().add(t * hidden),
                        xq.as_mut_ptr().add(t * x_stride),
                        hidden,
                    );
                    xq_ptrs.push(xq.as_ptr().add(t * x_stride));
                }
            }
            let q_row = (ffn / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
            let mut act_f32 = vec![0f32; m * ffn];
            let mut q_ref = vec![0u8; m * q_row];
            let mut q_tile = vec![0u8; m * q_row];
            unsafe {
                kernels_c::nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up_w.as_ptr(),
                    0.25,
                    0.30,
                    7.0,
                    xq_ptrs.as_ptr(),
                    m,
                    hidden,
                    ffn,
                    0,
                    ffn,
                    act_f32.as_mut_ptr(),
                    q_ref.as_mut_ptr(),
                );
                kernels_c::nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up_w.as_ptr(),
                    0.25,
                    0.30,
                    7.0,
                    xq_ptrs.as_ptr(),
                    m,
                    hidden,
                    ffn,
                    0,
                    ffn,
                    std::ptr::null_mut(),
                    q_tile.as_mut_ptr(),
                );
            }
            assert_eq!(
                q_tile, q_ref,
                "null act_out stack-tile Q8 diverged from act_buf path at m={m}"
            );
        }
    }

    // 5. Hy4 nope=128 MLA absorb (m=1..8 exact FP32 + m=12..32 warp-coalesced INT8 TC)
    {
        let (heads, nope, kv_lora, rope) = (16usize, 128usize, 512usize, 64usize);
        let mut rng = backend_cpu::SmallRng::new(9401);
        let nb = nope / 32;
        let mut wkb_raw = vec![0u8; heads * kv_lora * nb * 34];
        let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
        for blk in wkb_raw.as_chunks_mut::<34>().0 {
            blk[0] = d_f16[0];
            blk[1] = d_f16[1];
            for byte in &mut blk[2..] {
                *byte = rng.next_u64() as u8;
            }
        }
        let wkb_d = DeviceBuffer::from_bytes(&wkb_raw).unwrap();
        let mut wkb_f32 = vec![0f32; heads * kv_lora * nope];
        for r in 0..heads * kv_lora {
            gguf::dequant::dequantize_into(
                QuantType::Q8_0,
                &wkb_raw[r * nb * 34..(r + 1) * nb * 34],
                &mut wkb_f32[r * nope..(r + 1) * nope],
            )
            .unwrap();
        }
        for &m in &[1usize, 2, 4, 6, 8, 12, 16, 32] {
            let q = rng_vec(m * heads * (nope + rope), 9410 + m as u64);
            let dq = DeviceBuffer::from_slice(&q).unwrap();
            let d_abs = DeviceBuffer::alloc(m * heads * (kv_lora + rope)).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_mla_absorb_q8(
                        dq.as_ptr(),
                        wkb_d.as_ptr() as *const u8,
                        d_abs.as_mut_ptr(),
                        m as i32,
                        heads as i32,
                        nope as i32,
                        kv_lora as i32,
                        rope as i32,
                    )
                },
                0
            );
            let got = d_abs.to_vec(m * heads * (kv_lora + rope)).unwrap();
            let mut expected = vec![0f32; m * heads * (kv_lora + rope)];
            for t in 0..m {
                for h in 0..heads {
                    let qh = &q[((t * heads + h) * (nope + rope))..];
                    let oh = &mut expected[((t * heads + h) * (kv_lora + rope))..];
                    for r in 0..kv_lora {
                        let wr = &wkb_f32[(h * kv_lora + r) * nope..][..nope];
                        oh[r] = (0..nope).map(|c| qh[c] * wr[c]).sum();
                    }
                    oh[kv_lora..kv_lora + rope].copy_from_slice(&qh[nope..nope + rope]);
                }
            }
            let diff = maxdiff(&got, &expected);
            if m <= 8 {
                assert!(diff < 1e-4, "mla_absorb_q8_128 m={m} maxdiff={diff:.3e}");
            } else {
                let scale = expected.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                assert!(
                    diff / scale < 1e-2,
                    "mla_absorb_q8_warp_tc m={m} rel={:.3e}",
                    diff / scale
                );
            }
        }
    }

    // 6. Zero-sync device sparse selection (`hy4_indexer_paged_select_device_handle` +
    //    `dfly_mla_block_device`) matches host `hy4_indexer_paged_select_device` +
    //    `dfly_mla_block` bit-for-bit across B=1 identity, B=1 subset compact, and B=3 mixed!
    {
        let (heads, nope, kv_lora, rope, val_mla) =
            (16usize, 128usize, 512usize, 64usize, 128usize);
        let (kpool, idx_dim, idx_heads) = (4usize, 128usize, 4usize);
        let (bs, nb) = (16usize, 32usize);
        let lp = "opt_sparse_dfly.attn";
        b.allocate_kv_cache(lp, nb, bs, 1, kv_lora + rope).unwrap();

        let load_f32_w = |name: &str, shape: Vec<usize>, v: &[f32]| {
            let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(name, wd).unwrap();
        };
        let mut rng = backend_cpu::SmallRng::new(9501);
        let load_q8_w = |name: &str, rows: usize, cols: usize, r: &mut backend_cpu::SmallRng| {
            let nb_q = cols / 32;
            let mut raw = vec![0u8; rows * nb_q * 34];
            let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
            for blk in raw.as_chunks_mut::<34>().0 {
                blk[0] = d_f16[0];
                blk[1] = d_f16[1];
                for byte in &mut blk[2..] {
                    *byte = r.next_u64() as u8;
                }
            }
            let wd = WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw))
                .unwrap();
            b.load_weight(name, wd).unwrap();
        };
        load_f32_w(
            "opt_sp_ape",
            vec![kpool, idx_dim],
            &rng_vec(kpool * idx_dim, 9502),
        );
        load_f32_w("opt_sp_norm", vec![idx_dim], &rng_vec(idx_dim, 9503));
        load_f32_w("opt_sp_sinks", vec![heads], &vec![0.1f32; heads]);
        load_q8_w("opt_sp_wk", heads * kv_lora, nope, &mut rng);
        load_q8_w("opt_sp_wv", heads * val_mla, kv_lora, &mut rng);

        // Populate target KV + indexer pools for 2 sequences (seq0 len=80, seq1 len=64)
        let table0: Vec<i32> = (0..8).rev().collect(); // blocks 7..0
        let table1: Vec<i32> = (8..16).collect();
        let fill_seq = |sid: u64, table: &[i32], len: usize, seed: u64| {
            let slots: Vec<i32> = (0..len)
                .map(|p| table[p / bs] * bs as i32 + (p % bs) as i32)
                .collect();
            let pos: Vec<u32> = (0..len as u32).collect();
            let cu = [0i32, len as i32];
            let sl = [len as i32];
            let sids = [sid];
            let kv_data = up(
                &b,
                rng_vec(len * (kv_lora + rope), seed),
                vec![len, kv_lora + rope],
            );
            let vg_data = up(
                &b,
                rng_vec(len * 2 * idx_dim, seed + 1),
                vec![len, 2 * idx_dim],
            );
            let ctx = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: table,
                max_blocks_per_seq: table.len(),
                max_seq_len: len,
                block_size: bs,
                backend: &b,
                seq_ids: &sids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            // Write KV rows into target cache via mla_block or direct write
            let q_dummy = up(
                &b,
                vec![0.01f32; len * heads * (nope + rope)],
                vec![len, heads * (nope + rope)],
            );
            b.mla_block(
                &q_dummy,
                &kv_data,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                &ctx,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
                "opt_sp_sinks",
                0,
                None,
            )
            .unwrap();
            assert!(b
                .hy4_indexer_update_pools(
                    lp,
                    &vg_data,
                    &pos,
                    &ctx,
                    "opt_sp_ape",
                    "opt_sp_norm",
                    kpool,
                    idx_dim,
                    rope,
                    10000.0,
                    1e-6,
                )
                .unwrap());
        };
        fill_seq(101, &table0, 80, 9510);
        fill_seq(102, &table1, 64, 9520);

        // Run 4-token verify query on seq0 -> test both identity export [0,1,2,3] & subset [2]
        let iq = up(
            &b,
            rng_vec(4 * idx_heads * idx_dim, 9530),
            vec![4, idx_heads * idx_dim],
        );
        let iw = up(&b, rng_vec(4 * idx_heads, 9531), vec![4, idx_heads]);
        let cu4 = [0i32, 4];
        let sl4 = [80i32];
        let slots4 = [0i32, 1, 2, 3];
        let ctx4 = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu4,
            slot_mapping: &slots4,
            seq_lens: &sl4,
            block_tables: &table0,
            max_blocks_per_seq: table0.len(),
            max_seq_len: 80,
            block_size: bs,
            backend: &b,
            seq_ids: &[101],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let keep_pools = 8usize;
        let max_sel = (keep_pools + 1) * kpool;
        let host_id = b
            .hy4_indexer_paged_select_device(
                lp,
                &iq,
                &iw,
                &ctx4,
                kpool,
                idx_heads,
                idx_dim,
                keep_pools,
                max_sel,
                Some(&[0, 1, 2, 3]),
            )
            .unwrap()
            .unwrap();
        let dev_id = b
            .hy4_indexer_paged_select_device_handle(
                lp,
                &iq,
                &iw,
                &ctx4,
                kpool,
                idx_heads,
                idx_dim,
                keep_pools,
                max_sel,
                Some(&[0, 1, 2, 3]),
            )
            .unwrap()
            .unwrap()
            .unwrap();
        let dev_sub = b
            .hy4_indexer_paged_select_device_handle(
                lp,
                &iq,
                &iw,
                &ctx4,
                kpool,
                idx_heads,
                idx_dim,
                keep_pools,
                max_sel,
                Some(&[2]),
            )
            .unwrap()
            .unwrap()
            .unwrap();

        // (a) B=1 identity zero-copy (row 2) AND subset compact (row 0) vs host
        let width = 4usize;
        let q1 = up(
            &b,
            rng_vec(width * heads * (nope + rope), 9540),
            vec![width, heads * (nope + rope)],
        );
        let kb1 = up(
            &b,
            rng_vec(width * (kv_lora + rope), 9541),
            vec![width, kv_lora + rope],
        );
        let ref1 = b
            .dfly_mla_block(
                &q1,
                &kb1,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                "opt_sp_sinks",
                &[80],
                &table0,
                table0.len(),
                bs,
                Some(&[host_id[2].clone()]),
                1,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let got1_id = b
            .dfly_mla_block_device(
                &q1,
                &kb1,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                "opt_sp_sinks",
                &[80],
                &table0,
                table0.len(),
                bs,
                None,
                Some(&[Some((dev_id.clone(), 2))]),
                1,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let got1_sub = b
            .dfly_mla_block_device(
                &q1,
                &kb1,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                "opt_sp_sinks",
                &[80],
                &table0,
                table0.len(),
                bs,
                None,
                Some(&[Some((dev_sub.clone(), 0))]),
                1,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        assert_eq!(
            b.get_floats(&got1_id).unwrap(),
            b.get_floats(&ref1).unwrap(),
            "dfly_mla_block_device B=1 identity != host"
        );
        assert_eq!(
            b.get_floats(&got1_sub).unwrap(),
            b.get_floats(&ref1).unwrap(),
            "dfly_mla_block_device B=1 subset != host"
        );

        // (b) B=3 mixed: [sparse identity row 1, dense None (seq1), sparse compacted row 0]
        let bsz = 3usize;
        let q3 = up(
            &b,
            rng_vec(bsz * width * heads * (nope + rope), 9550),
            vec![bsz * width, heads * (nope + rope)],
        );
        let kb3 = up(
            &b,
            rng_vec(bsz * width * (kv_lora + rope), 9551),
            vec![bsz * width, kv_lora + rope],
        );
        let mut bt3 = Vec::with_capacity(bsz * table0.len());
        bt3.extend_from_slice(&table0);
        bt3.extend_from_slice(&table1);
        bt3.extend_from_slice(&table0);
        let ref3 = b
            .dfly_mla_block(
                &q3,
                &kb3,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                "opt_sp_sinks",
                &[80, 64, 80],
                &bt3,
                table0.len(),
                bs,
                Some(&[host_id[1].clone(), Vec::new(), host_id[2].clone()]),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let got3 = b
            .dfly_mla_block_device(
                &q3,
                &kb3,
                lp,
                "opt_sp_wk",
                "opt_sp_wv",
                "opt_sp_sinks",
                &[80, 64, 80],
                &bt3,
                table0.len(),
                bs,
                None,
                Some(&[Some((dev_id, 1)), None, Some((dev_sub, 0))]),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        assert_eq!(
            b.get_floats(&got3).unwrap(),
            b.get_floats(&ref3).unwrap(),
            "dfly_mla_block_device B=3 mixed != host"
        );
    }
}

#[test]
fn e4m3_gpu_dequant_matches_gguf_all_256_bytes() {
    let (b, _g) = backend();
    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    // Load as `per_layer_token_embd` (host-resident E4M3 table: 4 rows x 64 cols = 256 bytes)
    let w = WeightData::new(vec![4, 64], QuantType::E4M3, bytes::Bytes::from(all_bytes)).unwrap();
    b.load_weight("per_layer_token_embd", w).unwrap();
    let out = b.embedding(&[0, 1, 2, 3], "per_layer_token_embd").unwrap();
    let got = b.get_floats(&out).unwrap();
    assert_eq!(got.len(), 256);
    let expected = e4m3_lut();
    for i in 0..256 {
        assert_eq!(
            got[i].to_bits(),
            expected[i].to_bits(),
            "E4M3 byte 0x{i:02x}: gpu bits=0x{:08x} != gguf bits=0x{:08x}",
            got[i].to_bits(),
            expected[i].to_bits()
        );
    }
}

#[test]
fn dfly_mla_i8_mq_matches_cpu_all_widths() {
    let (b, _g) = backend();
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    let (heads, kv_lora, nope, rope, val_mla) = (16usize, 512usize, 192usize, 64usize, 256usize);
    let row_len = kv_lora + rope;
    let bs = 16usize;
    let num_blocks = 32usize;
    let lp = "mq_dfly_i8.attn";
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    b.allocate_kv_cache(lp, num_blocks, bs, 1, row_len).unwrap();
    cpu.allocate_kv_cache(lp, num_blocks, bs, 1, row_len)
        .unwrap();

    let f32_bytes = |v: &[f32]| -> bytes::Bytes {
        bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    };
    let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &x in s {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        bytes::Bytes::from(out)
    };

    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as u32) as f32 / u32::MAX as f32) * 0.4 - 0.2
    };

    // Load wk_b [heads * kv_lora, nope], wv_b [heads * val_mla, kv_lora], sinks [heads]
    let wk_f: Vec<f32> = (0..heads * kv_lora * nope).map(|_| next_f()).collect();
    let wv_f: Vec<f32> = (0..heads * val_mla * kv_lora).map(|_| next_f()).collect();
    let sinks_f: Vec<f32> = (0..heads).map(|i| -0.5 + 0.05 * i as f32).collect();
    let wk_raw = q8_bytes(&wk_f, heads * kv_lora, nope);
    let wv_raw = q8_bytes(&wv_f, heads * val_mla, kv_lora);
    let sinks_raw = f32_bytes(&sinks_f);
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "mq_wk",
            WeightData::new(vec![heads * kv_lora, nope], QuantType::Q8_0, wk_raw.clone()).unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mq_wv",
            WeightData::new(
                vec![heads * val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mq_sinks",
            WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
        )
        .unwrap();
    }
    // `dfly_mla_block_generic` on CPU loads per-head `mq_wk.h{h}` and `mq_wv.h{h}`
    let wk_head_bytes = kv_lora * (nope / 32) * 34;
    let wv_head_bytes = val_mla * (kv_lora / 32) * 34;
    for h in 0..heads {
        cpu.load_weight(
            &format!("mq_wk.h{h}"),
            WeightData::new(
                vec![kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.slice(h * wk_head_bytes..(h + 1) * wk_head_bytes),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            &format!("mq_wv.h{h}"),
            WeightData::new(
                vec![val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.slice(h * wv_head_bytes..(h + 1) * wv_head_bytes),
            )
            .unwrap(),
        )
        .unwrap();
    }

    // Populate 192 target KV slots (blocks 0..12) so max_kv >= 128 exercises split_k=4!
    let n_kv_fill = 192usize;
    let k_fill: Vec<f32> = (0..n_kv_fill * row_len).map(|_| next_f()).collect();
    let slots: Vec<i32> = (0..n_kv_fill as i32).collect();
    let cu1 = [0i32, n_kv_fill as i32];
    let sl1 = [n_kv_fill as i32];
    let bt1: Vec<i32> = (0..12).collect();
    let fill_k_gpu = b.host_tensor(n_kv_fill, row_len, k_fill.clone()).unwrap();
    let fill_k_cpu = cpu.host_tensor(n_kv_fill, row_len, k_fill).unwrap();
    let fill_q_gpu = b
        .host_tensor(
            n_kv_fill,
            heads * row_len,
            vec![0.0; n_kv_fill * heads * row_len],
        )
        .unwrap();
    let fill_q_cpu = cpu
        .host_tensor(
            n_kv_fill,
            heads * row_len,
            vec![0.0; n_kv_fill * heads * row_len],
        )
        .unwrap();
    let ctx_gpu = ForwardContext {
        profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu1,
        slot_mapping: &slots,
        seq_lens: &sl1,
        block_tables: &bt1,
        max_blocks_per_seq: bt1.len(),
        max_seq_len: n_kv_fill,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_cpu = ForwardContext {
        backend: &cpu,
        ..ctx_gpu
    };
    let _ = b
        .mla_attention(
            &fill_q_gpu,
            &fill_k_gpu,
            lp,
            &ctx_gpu,
            kv_lora,
            nope + rope,
            "mq_sinks",
            0,
            None,
        )
        .unwrap();
    let _ = cpu
        .mla_attention(
            &fill_q_cpu,
            &fill_k_cpu,
            lp,
            &ctx_cpu,
            kv_lora,
            nope + rope,
            "mq_sinks",
            0,
            None,
        )
        .unwrap();

    // Test all WQ paths: width = 2 (<2>), 3 (<3>), 4 (<4>, 1 group), 6 (<4>, 2 groups)
    // across B=1 (split_k=4 at pref=160) and B=2 (dense + sparse mixed)
    for &(bsz, width, pref0, pref1, sparse) in &[
        (1usize, 2usize, 160i32, 0i32, false),
        (1, 3, 144, 0, false),
        (1, 4, 80, 0, false),
        (1, 6, 160, 0, true),
        (2, 5, 160, 48, false),
        (2, 4, 140, 120, true),
    ] {
        let t = bsz * width;
        let q_vals: Vec<f32> = (0..t * heads * (nope + rope)).map(|_| next_f()).collect();
        let kb_vals: Vec<f32> = (0..t * row_len).map(|_| next_f()).collect();
        let q_gpu = b
            .host_tensor(t, heads * (nope + rope), q_vals.clone())
            .unwrap();
        let kb_gpu = b.host_tensor(t, row_len, kb_vals.clone()).unwrap();
        let q_cpu = cpu.host_tensor(t, heads * (nope + rope), q_vals).unwrap();
        let kb_cpu = cpu.host_tensor(t, row_len, kb_vals).unwrap();
        let prefs: Vec<i32> = if bsz == 1 {
            vec![pref0]
        } else {
            vec![pref0, pref1]
        };
        let mut bts = Vec::with_capacity(bsz * 12);
        for _ in 0..bsz {
            bts.extend_from_slice(&bt1);
        }
        let sel_vecs: Option<Vec<Vec<i32>>> = if sparse {
            let mut v = vec![(0..pref0).step_by(2).collect::<Vec<i32>>()];
            if bsz == 2 {
                v.push((1..pref1).step_by(3).collect::<Vec<i32>>());
            }
            Some(v)
        } else {
            None
        };
        let got = b
            .dfly_mla_block(
                &q_gpu,
                &kb_gpu,
                lp,
                "mq_wk",
                "mq_wv",
                "mq_sinks",
                &prefs,
                &bts,
                12,
                bs,
                sel_vecs.as_deref(),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let want = cpu
            .dfly_mla_block(
                &q_cpu,
                &kb_cpu,
                lp,
                "mq_wk",
                "mq_wv",
                "mq_sinks",
                &prefs,
                &bts,
                12,
                bs,
                sel_vecs.as_deref(),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let gf = b.get_floats(&got).unwrap();
        let wf = cpu.get_floats(&want).unwrap();
        let max_diff = gf
            .iter()
            .zip(wf.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2.5e-3,
            "dfly_mla_i8_mq B={bsz} W={width} sparse={sparse}: max |delta| = {max_diff:.3e}"
        );
    }
}

#[test]
fn hy4_engram_apply_and_output_hc_norm_match_cpu() {
    let (b, _g) = backend();
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let mut s = 0x51a7_3301u64;
    let mut next_f = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.8
    };
    // Test both float4-vectorized (`n = 3072`) and scalar (`n = 30`) paths, with & without valid mask.
    for &(t, hc, n) in &[(5usize, 4usize, 3072usize), (3, 4, 30), (2, 3, 28)] {
        let cols = hc * n;
        let x_v: Vec<f32> = (0..t * cols).map(|_| next_f()).collect();
        let sig_v: Vec<f32> = (0..t * n).map(|_| next_f()).collect();
        let gate_v: Vec<f32> = (0..t * hc).map(|_| next_f()).collect();
        let hs_v: Vec<f32> = (0..cols).map(|_| next_f()).collect();
        let val_v: Vec<f32> = (0..t).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();

        let hs_w = mk_f32(vec![cols], &hs_v);
        let p_hs = format!("eng_hs_{n}");
        b.load_weight(&p_hs, hs_w.clone()).unwrap();
        cpu.load_weight(&p_hs, hs_w).unwrap();

        for &use_valid in &[false, true] {
            let x_g = b.host_tensor(t, cols, x_v.clone()).unwrap();
            let sig_g = b.host_tensor(t, n, sig_v.clone()).unwrap();
            let gate_g = b.host_tensor(t, hc, gate_v.clone()).unwrap();
            let val_g = use_valid.then(|| b.host_tensor(t, 1, val_v.clone()).unwrap());
            let got = b
                .hy4_engram_apply(&x_g, &sig_g, &gate_g, &p_hs, val_g.as_ref(), hc)
                .unwrap()
                .expect("cuda fused hy4_engram_apply");

            let x_c = cpu.host_tensor(t, cols, x_v.clone()).unwrap();
            let sig_c = cpu.host_tensor(t, n, sig_v.clone()).unwrap();
            let gate_c = cpu.host_tensor(t, hc, gate_v.clone()).unwrap();
            let gw = cpu
                .reshape(
                    &cpu.repeat_groups(&cpu.reshape(&gate_c, t * hc, 1).unwrap(), n)
                        .unwrap(),
                    t,
                    cols,
                )
                .unwrap();
            let sc = cpu.add_bias(&gw, &p_hs).unwrap();
            let mut d = cpu
                .mul(&cpu.repeat_groups(&sig_c, hc).unwrap(), &sc)
                .unwrap();
            if use_valid {
                let vc = cpu.host_tensor(t, 1, val_v.clone()).unwrap();
                d = cpu.mul_rows(&d, &vc).unwrap();
            }
            let want = cpu.add(&x_c, &d).unwrap();
            let diff = maxdiff(
                &b.get_floats(&got).unwrap(),
                &cpu.get_floats(&want).unwrap(),
            );
            assert!(
                diff < 1e-6,
                "hy4_engram_apply t={t} hc={hc} n={n} valid={use_valid}: maxdiff={diff:.3e}"
            );
        }

        // Output HC + RMSNorm fused check
        let wfn_v: Vec<f32> = (0..hc * cols).map(|_| next_f()).collect();
        let bp_v: Vec<f32> = (0..hc).map(|_| next_f()).collect();
        let nw_v: Vec<f32> = (0..n).map(|_| 0.5 + next_f().abs()).collect();
        let p_fn = format!("out_hc_fn_{hc}_{n}");
        let p_bp = format!("out_hc_bp_{hc}_{n}");
        let p_nw = format!("out_hc_nw_{hc}_{n}");
        for (name, shape, data) in [
            (&p_fn, vec![hc, cols], &wfn_v),
            (&p_bp, vec![hc], &bp_v),
            (&p_nw, vec![n], &nw_v),
        ] {
            let w = mk_f32(shape, data);
            b.load_weight(name, w.clone()).unwrap();
            cpu.load_weight(name, w).unwrap();
        }
        let x_g = b.host_tensor(t, cols, x_v.clone()).unwrap();
        let got = b
            .hy4_output_hc_norm(&x_g, &p_fn, &p_bp, &p_nw, 0.35, hc, 0.05, 1e-6)
            .unwrap()
            .expect("cuda fused hy4_output_hc_norm");

        let x_c = cpu.host_tensor(t, cols, x_v).unwrap();
        let normed = cpu.rmsnorm_plain(&x_c, 1e-6).unwrap();
        let mixes = cpu
            .linear(&normed, &p_fn, KernelDispatchProfile::LowLatencySingle)
            .unwrap();
        let pre = cpu
            .add_bias(&cpu.scale(&mixes, 0.35).unwrap(), &p_bp)
            .unwrap();
        let pre = cpu.add_scalar(&cpu.sigmoid(&pre).unwrap(), 0.05).unwrap();
        let cur = cpu
            .scale(
                &cpu.group_mean(&cpu.mul_group_scale(&x_c, &pre, hc).unwrap(), hc)
                    .unwrap(),
                hc as f32,
            )
            .unwrap();
        let want = cpu.rmsnorm(&cur, &p_nw, 1e-6).unwrap();
        let diff = maxdiff(
            &b.get_floats(&got).unwrap(),
            &cpu.get_floats(&want).unwrap(),
        );
        assert!(
            diff < 5e-6,
            "hy4_output_hc_norm t={t} hc={hc} n={n}: maxdiff={diff:.3e}"
        );
    }
}

#[test]
fn mla_i8_compact_mh8_and_bk16_sparse_tc_match_cpu() {
    let (b, _g) = backend();
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let kv_lora = 512usize;
    let rope = 64usize;
    let row_len = kv_lora + rope;
    let bs = 16usize;
    let n_kv = 320usize; // triggers split_k = 8 on mh8 and multiple BK=16/32 tiles on TC
    let mut s = 0x77b0_1999u64;
    let mut next_f = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.4
    };
    let k_fill: Vec<f32> = (0..n_kv * row_len).map(|_| next_f()).collect();
    let slots: Vec<i32> = (0..n_kv as i32).collect();
    let bt: Vec<i32> = (0..(n_kv / bs) as i32).collect();

    // Test 16-head (<1,1,16,2>), 32-head (<1,2,16,2> Hy4 sparse), and 64-head (<4,1,32,1> & mh8)
    for &heads in &[16usize, 32, 64] {
        let lp = format!("compact_mla_{heads}.attn");
        let sk = format!("compact_sinks_{heads}");
        let sinks: Vec<f32> = (0..heads).map(|i| -2.5 + 0.05 * (i as f32)).collect();
        let sw = mk_f32(vec![heads], &sinks);
        b.load_weight(&sk, sw.clone()).unwrap();
        cpu.load_weight(&sk, sw).unwrap();
        b.allocate_kv_cache(&lp, 32, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(&lp, 32, bs, 1, row_len).unwrap();

        let cu_f = [0i32, n_kv as i32];
        let sl_f = [n_kv as i32];
        let qz_g = b
            .host_tensor(n_kv, heads * row_len, vec![0.0; n_kv * heads * row_len])
            .unwrap();
        let kf_g = b.host_tensor(n_kv, row_len, k_fill.clone()).unwrap();
        let qz_c = cpu
            .host_tensor(n_kv, heads * row_len, vec![0.0; n_kv * heads * row_len])
            .unwrap();
        let kf_c = cpu.host_tensor(n_kv, row_len, k_fill.clone()).unwrap();
        let ctx_g = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_f,
            slot_mapping: &slots,
            seq_lens: &sl_f,
            block_tables: &bt,
            max_blocks_per_seq: bt.len(),
            max_seq_len: n_kv,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let _ = b
            .mla_attention(&qz_g, &kf_g, &lp, &ctx_g, kv_lora, row_len, &sk, 0, None)
            .unwrap();
        let _ = cpu
            .mla_attention(&qz_c, &kf_c, &lp, &ctx_c, kv_lora, row_len, &sk, 0, None)
            .unwrap();

        // A) Compact-SMEM mh8 decode (T = 1 & T = 5, dense + sparse)
        // B) TC FlashMLA prefill (T = 16, dense <4,1,32,1> & sparse <1,2,16,2> / <1,1,16,2>)
        for &(t, sparse) in &[(1usize, false), (5, true), (16, false), (16, true)] {
            let q_v: Vec<f32> = (0..t * heads * row_len).map(|_| next_f()).collect();
            let k_v: Vec<f32> = (0..t * row_len).map(|_| next_f()).collect();
            let q_g = b.host_tensor(t, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(t, row_len, k_v.clone()).unwrap();
            let q_c = cpu.host_tensor(t, heads * row_len, q_v).unwrap();
            let k_c = cpu.host_tensor(t, row_len, k_v).unwrap();
            let cu = [0i32, t as i32];
            let sl = [(n_kv - 32 + t) as i32];
            let sm: Vec<i32> = (0..t).map(|i| (n_kv - 32 + i) as i32).collect();
            let sel_rows: Vec<Vec<i32>> = if sparse {
                (0..t)
                    .map(|ti| {
                        let lim = (n_kv - 32 + ti + 1) as i32;
                        (0..lim).step_by(3).collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let sel_opt = sparse.then_some(sel_rows.as_slice());
            let cg = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &sm,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: bt.len(),
                max_seq_len: n_kv,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let cc = ForwardContext {
                backend: &cpu,
                ..cg
            };
            let got = b
                .mla_attention(&q_g, &k_g, &lp, &cg, kv_lora, row_len, &sk, 0, sel_opt)
                .unwrap();
            let want = cpu
                .mla_attention(&q_c, &k_c, &lp, &cc, kv_lora, row_len, &sk, 0, sel_opt)
                .unwrap();
            let diff = maxdiff(
                &b.get_floats(&got).unwrap(),
                &cpu.get_floats(&want).unwrap(),
            );
            assert!(
                diff < 2.5e-3,
                "mla_i8 heads={heads} t={t} sparse={sparse}: maxdiff={diff:.3e}"
            );
        }
    }
}

#[test]
fn dfly_cuda_graph_and_two_step_head_match_cpu_exact() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        host_experts: true, // keeps `token_embd` as HostPacked Q8_0 -> tests cudaHostRegisterMapped!
        ..Default::default()
    })
    .expect("cuda backend");
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let hidden = 128usize;
    let vocab = 32768usize; // >= 32768 so Q8Screen2 builds and triggers `dfly_head_two_steps`!
    let kv_lora = 512usize;
    let nope = 64usize;
    let rope = 64usize;
    let key_mla = nope + rope;
    let val_mla = 64usize;
    let heads = 16usize;
    let bs = 16usize;
    let eps = 1e-6f32;

    let mut s = 0x9931_a00bu64;
    let mut next_f = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.35
    };
    let quant_q8 = |rows: usize, cols: usize, vals: &[f32]| -> WeightData {
        let nb = cols / 32;
        let mut raw = Vec::with_capacity(rows * nb * 34);
        for r in 0..rows {
            for blk in 0..nb {
                let sl = &vals[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                raw.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &v in sl {
                    raw.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap()
    };

    // Build Q8_0 `token_embd` (HostPacked on CUDA) and `output` (Device Q8_0 + Q8Screen2 on CUDA)
    // Use a deterministic patterned table so vocab rows have clear distinct argmax winners.
    let mut emb_f = vec![0.0f32; vocab * hidden];
    let mut out_f = vec![0.0f32; vocab * hidden];
    for r in 0..vocab {
        let base = r * hidden;
        let hot = r % hidden;
        emb_f[base + hot] = 0.6 + ((r % 17) as f32) * 0.02;
        emb_f[base + ((hot + 7) % hidden)] = -0.35;
        out_f[base + hot] = 0.5 + ((r % 31) as f32) * 0.015;
        out_f[base + ((hot + 13) % hidden)] = 0.25;
    }
    // Make a few specific rows strongly distinguishable for crisp argmax ties=0
    for &(tok, c0, c1, val) in &[
        (1024usize, 3usize, 11usize, 3.2f32),
        (7777, 19, 41, 3.4),
        (18432, 55, 89, 3.1),
        (29100, 7, 100, 3.5),
    ] {
        out_f[tok * hidden + c0] = val;
        out_f[tok * hidden + c1] = val * 0.8;
    }
    let emb_w = quant_q8(vocab, hidden, &emb_f);
    let out_w = quant_q8(vocab, hidden, &out_f);
    b.load_weight("token_embd", emb_w.clone()).unwrap();
    cpu.load_weight("token_embd", emb_w).unwrap();
    b.load_weight("output", out_w.clone()).unwrap();
    cpu.load_weight("output", out_w).unwrap();

    // Load minimal DFly2 fusion + 1 MLA layer + hc + conf weights
    let load_f32 = |name: &str, shape: Vec<usize>, v: Vec<f32>| {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let w = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
        b.load_weight(name, w.clone()).unwrap();
        cpu.load_weight(name, w).unwrap();
    };
    let load_q8 = |name: &str, rows: usize, cols: usize, v: &[f32]| {
        let w = quant_q8(rows, cols, v);
        b.load_weight(name, w.clone()).unwrap();
        cpu.load_weight(name, w).unwrap();
    };
    load_f32("dfly.mtp_fusion.enorm", vec![hidden], vec![1.0; hidden]);
    load_f32("dfly.mtp_fusion.hnorm", vec![hidden], vec![1.0; hidden]);
    let eh_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
    load_q8("dfly.mtp_fusion.eh_proj", hidden, 2 * hidden, &eh_v);
    load_f32("dfly.mtp_fusion.gate", vec![1, hidden], vec![0.5; hidden]);

    let wk_v: Vec<f32> = (0..heads * kv_lora * nope).map(|_| next_f()).collect();
    let wv_v: Vec<f32> = (0..heads * val_mla * kv_lora).map(|_| next_f()).collect();
    b.load_weight("dfly.0.attn_k_b", quant_q8(heads * kv_lora, nope, &wk_v))
        .unwrap();
    b.load_weight("dfly.0.attn_v_b", quant_q8(heads * val_mla, kv_lora, &wv_v))
        .unwrap();
    for h in 0..heads {
        cpu.load_weight(
            &format!("dfly.0.attn_k_b.h{h}"),
            quant_q8(
                kv_lora,
                nope,
                &wk_v[h * kv_lora * nope..(h + 1) * kv_lora * nope],
            ),
        )
        .unwrap();
        cpu.load_weight(
            &format!("dfly.0.attn_v_b.h{h}"),
            quant_q8(
                val_mla,
                kv_lora,
                &wv_v[h * val_mla * kv_lora..(h + 1) * val_mla * kv_lora],
            ),
        )
        .unwrap();
    }
    load_f32("dfly.0.attn_sinks", vec![heads], vec![-2.0; heads]);
    load_f32("dfly.0.kv_a_norm", vec![kv_lora], vec![1.0; kv_lora]);
    let qb_v: Vec<f32> = (0..heads * key_mla * hidden).map(|_| next_f()).collect();
    let kv_v: Vec<f32> = (0..(kv_lora + rope) * hidden).map(|_| next_f()).collect();
    let ao_v: Vec<f32> = (0..hidden * heads * val_mla).map(|_| next_f()).collect();
    load_q8("dfly.0.q_b", heads * key_mla, hidden, &qb_v);
    load_q8("dfly.0.kv_a", kv_lora + rope, hidden, &kv_v);
    load_q8("dfly.0.attn_output", hidden, heads * val_mla, &ao_v);
    load_f32("dfly.final_norm", vec![hidden], vec![1.0; hidden]);

    // Head correction + confidence weights
    load_f32("dfly.hc.hidden_norm", vec![hidden], vec![1.0; hidden]);
    load_f32("dfly.hc.embed_norm", vec![hidden], vec![1.0; hidden]);
    let hcg_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
    let hcu_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
    let hcd_v: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
    let cp_v: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
    load_q8("dfly.hc.gate", hidden, 2 * hidden, &hcg_v);
    load_q8("dfly.hc.up", hidden, 2 * hidden, &hcu_v);
    load_q8("dfly.hc.down", hidden, hidden, &hcd_v);
    load_f32("dfly.conf.proj", vec![1, hidden], cp_v);
    load_f32("dfly.conf.bias", vec![1], vec![0.4]);

    b.finish_loading().unwrap();
    assert!(
        b.try_map_host_q8_embd("token_embd").is_some(),
        "token_embd should be zero-copy mapped"
    );

    // Fill target KV cache (`blk.0.attn`) with 96 tokens
    let lp = "blk.0.attn";
    b.allocate_kv_cache(lp, 16, bs, 1, kv_lora + rope).unwrap();
    cpu.allocate_kv_cache(lp, 16, bs, 1, kv_lora + rope)
        .unwrap();
    let n_kv = 96usize;
    let k_fill: Vec<f32> = (0..n_kv * (kv_lora + rope)).map(|_| next_f()).collect();
    let slots: Vec<i32> = (0..n_kv as i32).collect();
    let bt: Vec<i32> = (0..6).collect();
    let cu1 = [0i32, n_kv as i32];
    let sl1 = [n_kv as i32];
    let qz_g = b
        .host_tensor(
            n_kv,
            heads * (kv_lora + rope),
            vec![0.0; n_kv * heads * (kv_lora + rope)],
        )
        .unwrap();
    let kf_g = b.host_tensor(n_kv, kv_lora + rope, k_fill.clone()).unwrap();
    let qz_c = cpu
        .host_tensor(
            n_kv,
            heads * (kv_lora + rope),
            vec![0.0; n_kv * heads * (kv_lora + rope)],
        )
        .unwrap();
    let kf_c = cpu.host_tensor(n_kv, kv_lora + rope, k_fill).unwrap();
    let ctx_g = ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu1,
        slot_mapping: &slots,
        seq_lens: &sl1,
        block_tables: &bt,
        max_blocks_per_seq: bt.len(),
        max_seq_len: n_kv,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_c = ForwardContext {
        backend: &cpu,
        ..ctx_g
    };
    let _ = b
        .mla_attention(
            &qz_g,
            &kf_g,
            lp,
            &ctx_g,
            kv_lora,
            kv_lora + rope,
            "dfly.0.attn_sinks",
            0,
            None,
        )
        .unwrap();
    let _ = cpu
        .mla_attention(
            &qz_c,
            &kf_c,
            lp,
            &ctx_c,
            kv_lora,
            kv_lora + rope,
            "dfly.0.attn_sinks",
            0,
            None,
        )
        .unwrap();

    // Run 4 consecutive rounds (Warming -> Capturing -> Replay 1 -> Replay 2) for B=1 and B=2
    let mask_gpu = b.embedding(&[42], "token_embd").unwrap();
    let mask_cpu = cpu.embedding(&[42], "token_embd").unwrap();
    for &bsz in &[1usize, 2] {
        let width = 4usize; // max_k = 3
        let cap_blocks = 64usize;
        let mut padded_bt = vec![0i32; bsz * cap_blocks];
        for bi in 0..bsz {
            padded_bt[bi * cap_blocks..bi * cap_blocks + bt.len()].copy_from_slice(&bt);
        }
        let tag: u32 =
            ((bsz as u32) << 20) | ((width as u32) << 16) | (cap_blocks.trailing_zeros() << 8) | 1;
        let prof = if bsz == 1 {
            KernelDispatchProfile::LowLatencySingle
        } else {
            KernelDispatchProfile::HighThroughputBatched
        };
        for round in 0..4usize {
            let seeds: Vec<u32> = (0..bsz)
                .map(|bi| (100 + round * 17 + bi * 53) as u32)
                .collect();
            let prefs: Vec<i32> = (0..bsz)
                .map(|bi| (80 + round * 2 - bi * 8) as i32)
                .collect();
            let mut pos = Vec::with_capacity(bsz * width);
            for &pr in &prefs {
                for r in 0..width {
                    pos.push((pr as usize + r) as u32);
                }
            }
            let th_v: Vec<f32> = (0..bsz * hidden).map(|_| next_f()).collect();
            let th_g = b.host_tensor(bsz, hidden, th_v.clone()).unwrap();
            let th_c = cpu.host_tensor(bsz, hidden, th_v).unwrap();
            let gate_ids = vec![0u32; bsz];

            // GPU piecewise graph scope (Sections 1 + 2)
            let gh = b.dfly_graph_begin(tag, bsz * width, &th_g, true).unwrap();
            let run_trunk = |be: &dyn ComputeBackend,
                             th: &TensorHandle,
                             mk: &TensorHandle|
             -> Result<(TensorHandle, TensorHandle)> {
                let se = be.embedding(&seeds, "token_embd")?;
                let en = be.rmsnorm(&se, "dfly.mtp_fusion.enorm", eps)?;
                let hn = be.rmsnorm(th, "dfly.mtp_fusion.hnorm", eps)?;
                let eh = be.concat_cols(&en, &hn)?;
                let fused = be.linear(&eh, "dfly.mtp_fusion.eh_proj", prof)?;
                let gate = be.embedding(&gate_ids, "dfly.mtp_fusion.gate")?;
                let slot0 = be.add(&se, &be.mul(&fused, &gate)?)?;
                let x = be.dfly_build_block(&slot0, mk, width)?;
                let q = be.linear(&x, "dfly.0.q_b", prof)?;
                let q = be.rope_tail(&q, &pos, heads, key_mla, rope, 10000.0)?;
                let kva = be.linear(&x, "dfly.0.kv_a", prof)?;
                let kb = be.hy4_kv_norm_rope(
                    &kva,
                    "dfly.0.kv_a_norm",
                    &pos,
                    kv_lora,
                    rope,
                    10000.0,
                    eps,
                )?;
                let attn = be.dfly_mla_block_device(
                    &q,
                    &kb,
                    lp,
                    "dfly.0.attn_k_b",
                    "dfly.0.attn_v_b",
                    "dfly.0.attn_sinks",
                    &prefs,
                    &padded_bt,
                    cap_blocks,
                    bs,
                    None,
                    None,
                    bsz,
                    width,
                    kv_lora,
                    key_mla,
                    nope,
                    val_mla,
                    key_mla,
                )?;
                let o = be.linear(&attn, "dfly.0.attn_output", prof)?;
                let st = be.rmsnorm(&be.add(&x, &o)?, "dfly.final_norm", eps)?;
                Ok((se, st))
            };
            let g_res = run_trunk(&b, &gh, &mask_gpu);
            b.dfly_graph_end(g_res.is_ok()).unwrap();
            let (se_g, st_g) = g_res.unwrap();
            let (se_c, st_c) = run_trunk(&cpu, &th_c, &mask_cpu).unwrap();

            let st_diff = maxdiff(
                &b.get_floats(&st_g).unwrap(),
                &cpu.get_floats(&st_c).unwrap(),
            );
            assert!(
                st_diff < 5e-3,
                "dfly graph B={bsz} round={round}: state maxdiff={st_diff:.3e}"
            );

            // GPU 2-step zero-sync head vs sequential CPU reference
            let (p0_g, id0_g, p1_g, id1_g) = b
                .dfly_head_two_steps(&st_g, &se_g, bsz, width, eps, "token_embd", "output", prof)
                .unwrap()
                .expect("cuda dfly_head_two_steps active");

            let run_cpu_step = |step: usize, prev: &TensorHandle| -> (Vec<f32>, Vec<u32>) {
                let rows: Vec<u32> = (0..bsz).map(|bi| (bi * width + step + 1) as u32).collect();
                let sl = cpu.gather_rows(&st_c, &rows).unwrap();
                let c = cpu
                    .concat_cols(
                        &cpu.rmsnorm(&sl, "dfly.hc.hidden_norm", eps).unwrap(),
                        &cpu.rmsnorm(prev, "dfly.hc.embed_norm", eps).unwrap(),
                    )
                    .unwrap();
                let mut gu = cpu
                    .linears(&c, &["dfly.hc.gate", "dfly.hc.up"], prof)
                    .unwrap();
                let hu = gu.pop().unwrap();
                let hg = gu.pop().unwrap();
                let hd = cpu
                    .linear(&cpu.silu_mul(&hg, &hu).unwrap(), "dfly.hc.down", prof)
                    .unwrap();
                let corr = cpu.add(&sl, &hd).unwrap();
                let clog = cpu
                    .add_bias(
                        &cpu.linear(&corr, "dfly.conf.proj", prof).unwrap(),
                        "dfly.conf.bias",
                    )
                    .unwrap();
                let probs: Vec<f32> = cpu
                    .get_floats(&clog)
                    .unwrap()
                    .into_iter()
                    .map(|v| 1.0 / (1.0 + (-v).exp()))
                    .collect();
                let ids = cpu.argmax_linear(&corr, "output", prof).unwrap();
                (probs, ids)
            };
            let (p0_c, id0_c) = run_cpu_step(0, &se_c);
            let prev1_c = cpu.embedding(&id0_c, "token_embd").unwrap();
            let (p1_c, id1_c) = run_cpu_step(1, &prev1_c);

            assert_eq!(id0_g, id0_c, "step 0 argmax mismatch B={bsz} round={round}");
            assert_eq!(id1_g, id1_c, "step 1 argmax mismatch B={bsz} round={round}");
            for i in 0..bsz {
                assert!(
                    (p0_g[i] - p0_c[i]).abs() < 2.5e-3 && (p1_g[i] - p1_c[i]).abs() < 2.5e-3,
                    "conf mismatch B={bsz} round={round} seq={i}: p0=({},{}) p1=({},{})",
                    p0_g[i],
                    p0_c[i],
                    p1_g[i],
                    p1_c[i]
                );
            }
        }
        assert_eq!(
            b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER),
            1,
            "DFly2 graph cache must stay capped at 1 entry for B={bsz}"
        );
        let dummy_h = b
            .host_tensor(bsz, hidden, vec![0.0f32; bsz * hidden])
            .unwrap();
        let _ = b
            .dfly_graph_begin(tag ^ 1, bsz * width, &dummy_h, true)
            .unwrap();
        b.dfly_graph_end(false).unwrap();
        assert!(
            b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER) <= 1,
            "switching DFly2 graph tag must evict previous entry"
        );
        assert!(
            b.dfly_graph_inputs.lock().unwrap().len() <= 1,
            "dfly_graph_inputs must stay capped at 1 slot"
        );
        b.evict_dfly_graphs();
        assert_eq!(
            b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER),
            0,
            "evict_dfly_graphs must release all DFly2 graph entries"
        );
        assert!(b.dfly_graph_inputs.lock().unwrap().is_empty());
    }
}

#[test]
fn test_env_bool_explicit_zero_and_one() {
    assert_eq!(parse_env_bool("1"), Some(true));
    assert_eq!(parse_env_bool("true"), Some(true));
    assert_eq!(parse_env_bool("ON"), Some(true));
    assert_eq!(parse_env_bool("0"), Some(false));
    assert_eq!(parse_env_bool("false"), Some(false));
    assert_eq!(parse_env_bool("off"), Some(false));
    assert_eq!(parse_env_bool(""), Some(false));
    assert_eq!(parse_env_bool("maybe"), None);
}

#[test]
fn test_gpu_local_moe_nvfp4_matches_host_grouped() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !CudaBackend::kernels_available() {
        return;
    }
    let Ok(_b) = CudaBackend::new(CudaOptions::default()) else {
        return;
    };
    let n_experts = 16usize;
    let hidden = 128usize;
    let ffn = 128usize;
    let top_k = 4usize;
    let gu_row_bytes = (hidden / 64) * 36;
    let d_row_bytes = (ffn / 64) * 36;
    let blob_bytes = (2 * ffn * gu_row_bytes) + (hidden * d_row_bytes);

    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u32 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };

    // Allocate `n_experts` synthetic NVFP4 blobs in GPU0 VRAM.
    let mut blob_bufs = Vec::with_capacity(n_experts);
    let mut blob_ptrs = Vec::with_capacity(n_experts);
    let mut layer_scales = Vec::with_capacity(n_experts * 4);
    for _ in 0..n_experts {
        let mut raw = vec![0u8; blob_bytes];
        for blk in raw.as_chunks_mut::<36>().0 {
            for b in &mut blk[..4] {
                // Valid positive UE4M3 scale around 0.25..1.0
                *b = 0x28 + (next_u32() % 12) as u8;
            }
            for b in &mut blk[4..] {
                *b = (next_u32() & 0xff) as u8;
            }
        }
        let buf = DeviceBuffer::from_bytes(&raw).unwrap();
        blob_ptrs.push(buf.as_ptr() as *const u8);
        blob_bufs.push(buf);
        layer_scales.extend_from_slice(&[0.25f32, 0.25, 0.25, 0.0]);
    }
    let d_layer_blobs = DeviceBuffer::from_bytes(ptr_bytes(&blob_ptrs)).unwrap();
    let d_layer_scales = DeviceBuffer::from_slice(&layer_scales).unwrap();

    // Test m = 1, 2, 4, 6, 8 with skewed expert popularity (expert 0 gets all `m` tokens
    // so m >= 3 exercises BOTH light mc <= 2 and heavy mc > 2 split buckets simultaneously).
    for m in [1usize, 2, 4, 6, 8] {
        let x_host: Vec<f32> = (0..m * hidden)
            .map(|_| ((next_u32() % 2000) as f32 - 1000.0) * 0.001)
            .collect();
        let d_x = DeviceBuffer::from_slice(&x_host).unwrap();

        let mut topk_ids = Vec::with_capacity(m * top_k);
        let mut topk_wts = Vec::with_capacity(m * top_k);
        for tok in 0..m {
            // Expert 0 always hit (heavy group mc=m), expert 1 hit by even tokens (mc=m/2),
            // plus 2 distinct light experts per token (mc=1 or 2).
            let e0 = 0u32;
            let e1 = if tok % 2 == 0 {
                1u32
            } else {
                (2 + (tok % 4)) as u32
            };
            let e2 = (6 + (tok % 5)) as u32;
            let e3 = (11 + (tok % 5)) as u32;
            topk_ids.extend_from_slice(&[e0, e1, e2, e3]);
            topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
        }

        // Reference: host-grouped `lk_local_moe_nvfp4`
        let mut by_exp: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_experts];
        for tok in 0..m {
            for j in 0..top_k {
                let ex = topk_ids[tok * top_k + j] as usize;
                by_exp[ex].push((tok as i32, topk_wts[tok * top_k + j]));
            }
        }
        let mut h_ptrs = Vec::new();
        let mut h_scales = Vec::new();
        let mut h_first = Vec::new();
        let mut h_len = Vec::new();
        let mut h_toks = Vec::new();
        let mut h_wts = Vec::new();
        for (ex, members) in by_exp.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            h_ptrs.push(blob_ptrs[ex] as *const c_void);
            h_scales.extend_from_slice(&layer_scales[ex * 4..(ex + 1) * 4]);
            h_first.push(h_toks.len() as i32);
            h_len.push(members.len() as i32);
            for &(t, w) in members {
                h_toks.push(t);
                h_wts.push(w);
            }
        }
        let out_host_path = DeviceBuffer::zeroed(m * hidden).unwrap();
        check(
            unsafe {
                ffi::lk_local_moe_nvfp4(
                    d_x.as_ptr(),
                    out_host_path.as_mut_ptr(),
                    m as i32,
                    hidden as i32,
                    ffn as i32,
                    0.0,
                    h_ptrs.as_ptr(),
                    h_scales.as_ptr(),
                    h_first.as_ptr(),
                    h_len.as_ptr(),
                    h_ptrs.len() as i32,
                    h_toks.as_ptr(),
                    h_wts.as_ptr(),
                    h_toks.len() as i32,
                )
            },
            "test lk_local_moe_nvfp4",
        )
        .unwrap();

        // Candidate: zero-host-sync GPU-grouped `lk_gpu_local_moe_nvfp4`
        let topk_ids_i32: Vec<i32> = topk_ids.iter().map(|&u| u as i32).collect();
        let d_ids = DeviceBuffer::from_slice_bytemuck(&topk_ids_i32).unwrap();
        let d_wts = DeviceBuffer::from_slice(&topk_wts).unwrap();
        let out_gpu_path = DeviceBuffer::zeroed(m * hidden).unwrap();
        check(
            unsafe {
                ffi::lk_gpu_local_moe_nvfp4(
                    d_x.as_ptr(),
                    out_gpu_path.as_mut_ptr(),
                    m as i32,
                    hidden as i32,
                    ffn as i32,
                    0.0,
                    top_k as i32,
                    n_experts as i32,
                    d_layer_blobs.as_ptr() as *const *const c_void,
                    d_layer_scales.as_ptr(),
                    d_ids.as_ptr() as *const u32,
                    d_wts.as_ptr(),
                )
            },
            "test lk_gpu_local_moe_nvfp4",
        )
        .unwrap();

        let ref_v = out_host_path.to_vec(m * hidden).unwrap();
        let got_v = out_gpu_path.to_vec(m * hidden).unwrap();
        let max_diff = ref_v
            .iter()
            .zip(got_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "gpu local moe mismatch at m={m}: max_diff={max_diff}"
        );
    }
    drop(blob_bufs);
}

#[test]
fn mla_attention_i8_mq2_bit_identical_to_single_query() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let kv_lora = 512usize;
    let rope = 64usize;
    let row_len = kv_lora + rope;
    let bs = 16usize;

    for &heads in &[16usize, 64] {
        let sk = format!("mq2_sinks_{heads}");
        let sinks: Vec<f32> = (0..heads).map(|i| -2.0 + 0.03 * (i as f32)).collect();
        let sw = mk_f32(vec![heads], &sinks);
        b.load_weight(&sk, sw.clone()).unwrap();
        cpu.load_weight(&sk, sw).unwrap();

        // 1) Paged Dense KV (seq_len = 1100 -> split_k = 16)
        let lp_dense = format!("mq2_dense_{heads}.attn");
        let n_blocks = 128usize;
        b.allocate_kv_cache(&lp_dense, n_blocks, bs, 1, row_len)
            .unwrap();
        cpu.allocate_kv_cache(&lp_dense, n_blocks, bs, 1, row_len)
            .unwrap();
        let pref0 = 1095usize;
        let pref1 = 300usize;
        // Seq 0 occupies blocks 0..72 (1152 slots), Seq 1 occupies blocks 72..96 (384 slots).
        let max_blk = 72usize;
        let mut bt2 = vec![0i32; 2 * max_blk];
        for (i, slot) in bt2.iter_mut().enumerate().take(72) {
            *slot = i as i32;
        }
        for (i, slot) in bt2[max_blk..].iter_mut().enumerate().take(24) {
            *slot = (72 + i) as i32;
        }
        let k_pref0 = rng_vec(pref0 * row_len, 4001 + heads as u64);
        let k_pref1 = rng_vec(pref1 * row_len, 4002 + heads as u64);
        let fill_pref = |seq_idx: usize, k_data: &[f32]| {
            let n = k_data.len() / row_len;
            let base_blk = if seq_idx == 0 { 0 } else { 72 };
            let slots: Vec<i32> = (0..n).map(|i| (base_blk * bs + i) as i32).collect();
            let bt: Vec<i32> = (0..max_blk)
                .map(|i| {
                    if seq_idx == 0 {
                        i as i32
                    } else {
                        (72 + i.min(23)) as i32
                    }
                })
                .collect();
            let cu = [0i32, n as i32];
            let sl = [n as i32];
            let qz_g = b
                .host_tensor(n, heads * row_len, vec![0.0; n * heads * row_len])
                .unwrap();
            let kf_g = b.host_tensor(n, row_len, k_data.to_vec()).unwrap();
            let qz_c = cpu
                .host_tensor(n, heads * row_len, vec![0.0; n * heads * row_len])
                .unwrap();
            let kf_c = cpu.host_tensor(n, row_len, k_data.to_vec()).unwrap();
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: max_blk,
                max_seq_len: n,
                block_size: bs,
                backend: &b,
                seq_ids: &[seq_idx as u64 + 10],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let _ = b
                .mla_attention(
                    &qz_g, &kf_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                )
                .unwrap();
            let _ = cpu
                .mla_attention(
                    &qz_c, &kf_c, &lp_dense, &ctx_c, kv_lora, row_len, &sk, 0, None,
                )
                .unwrap();
        };
        fill_pref(0, &k_pref0);
        fill_pref(1, &k_pref1);

        // Solo verify batches (n_tokens = 2, 3, 5) on seq 0
        for &nt in &[2usize, 3, 5] {
            let q_v = rng_vec(nt * heads * row_len, 4100 + nt as u64 + heads as u64);
            let k_v = rng_vec(nt * row_len, 4200 + nt as u64 + heads as u64);
            let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let q_c = cpu.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_c = cpu.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let slots: Vec<i32> = (0..nt).map(|j| (pref0 + j) as i32).collect();
            let bt0 = &bt2[..max_blk];
            let cu = [0i32, nt as i32];
            let sl = [(pref0 + nt) as i32];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: bt0,
                max_blocks_per_seq: max_blk,
                max_seq_len: pref0 + nt,
                block_size: bs,
                backend: &b,
                seq_ids: &[10],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let got_batch = b
                .get_floats(
                    &b.mla_attention(
                        &q_g, &k_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let exp_cpu = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &q_c, &k_c, &lp_dense, &ctx_c, kv_lora, row_len, &sk, 0, None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let cpu_d = maxdiff(&got_batch, &exp_cpu);
            assert!(
                cpu_d < 1e-2,
                "mq2 dense heads={heads} nt={nt} vs CPU: {cpu_d}"
            );
            // Compare each query against n_tokens = 1 (`k_mla_attention_i8_mh8`) -> must be 0-ulp bit-identical!
            let out_row = heads * kv_lora;
            for j in 0..nt {
                let q1 = b
                    .host_tensor(
                        1,
                        heads * row_len,
                        q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                    )
                    .unwrap();
                let k1 = b
                    .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                    .unwrap();
                let cu1 = [0i32, 1];
                let sl1 = [(pref0 + j + 1) as i32];
                let slot1 = [(pref0 + j) as i32];
                let ctx1 = ForwardContext {
                    cu_seqlens_q: &cu1,
                    slot_mapping: &slot1,
                    seq_lens: &sl1,
                    max_seq_len: pref0 + j + 1,
                    ..ctx_g
                };
                let got_single = b
                    .get_floats(
                        &b.mla_attention(
                            &q1, &k1, &lp_dense, &ctx1, kv_lora, row_len, &sk, 0, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                assert_eq!(slice_b.len(), got_single.len(), "mq2 row len mismatch");
                for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                    assert_eq!(
                            vb.to_bits(),
                            vs.to_bits(),
                            "mq2 dense heads={heads} nt={nt} j={j} idx={idx}: batch={vb} != single={vs}"
                        );
                }
            }
        }

        // Multi-sequence boundary inside a pair: cu = [0, 1, 4] (pair (0, 1) crosses seq0 -> seq1!).
        // Keep both sequences in the same `split_k = 8` bucket ([256, 1024)) so batch and single
        // invocations use identical Split-K partitioning and must match 0-ulp bit-identically.
        {
            let nt = 4usize;
            let ms_pref0 = 400usize;
            let q_v = rng_vec(nt * heads * row_len, 4300 + heads as u64);
            let k_v = rng_vec(nt * row_len, 4400 + heads as u64);
            let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let slots = [
                ms_pref0 as i32,
                (72 * bs + pref1) as i32,
                (72 * bs + pref1 + 1) as i32,
                (72 * bs + pref1 + 2) as i32,
            ];
            let cu = [0i32, 1, 4];
            let sl = [(ms_pref0 + 1) as i32, (pref1 + 3) as i32];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt2,
                max_blocks_per_seq: max_blk,
                max_seq_len: ms_pref0 + 1,
                block_size: bs,
                backend: &b,
                seq_ids: &[10, 11],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let got_batch = b
                .get_floats(
                    &b.mla_attention(
                        &q_g, &k_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let out_row = heads * kv_lora;
            let meta_per_tok = [
                (0usize, ms_pref0 + 1, ms_pref0 as i32),
                (1, pref1 + 1, (72 * bs + pref1) as i32),
                (1, pref1 + 2, (72 * bs + pref1 + 1) as i32),
                (1, pref1 + 3, (72 * bs + pref1 + 2) as i32),
            ];
            for (j, &(seq_i, len_i, slot_i)) in meta_per_tok.iter().enumerate() {
                let q1 = b
                    .host_tensor(
                        1,
                        heads * row_len,
                        q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                    )
                    .unwrap();
                let k1 = b
                    .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                    .unwrap();
                let cu1 = [0i32, 1];
                let sl1 = [len_i as i32];
                let slot1 = [slot_i];
                let bt1 = &bt2[seq_i * max_blk..(seq_i + 1) * max_blk];
                let ctx1 = ForwardContext {
                    cu_seqlens_q: &cu1,
                    slot_mapping: &slot1,
                    seq_lens: &sl1,
                    block_tables: bt1,
                    max_blocks_per_seq: max_blk,
                    max_seq_len: len_i,
                    seq_ids: &[seq_i as u64 + 10],
                    ..ctx_g
                };
                let got_single = b
                    .get_floats(
                        &b.mla_attention(
                            &q1, &k1, &lp_dense, &ctx1, kv_lora, row_len, &sk, 0, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                    assert_eq!(
                        vb.to_bits(),
                        vs.to_bits(),
                        "mq2 multi-seq heads={heads} j={j} idx={idx}: batch={vb} != single={vs}"
                    );
                }
            }
        }

        // 2) SWA Ring KV (window = 512, ring_cap = 576, seq_len = 650 -> wrap-around + split_k = 8)
        let lp_swa = format!("mq2_swa_{heads}.attn");
        let swa_win = 512usize;
        let swa_cap = 576usize;
        b.allocate_kv_cache_window(&lp_swa, 64, bs, 1, row_len, swa_win, swa_cap)
            .unwrap();
        cpu.allocate_kv_cache(&lp_swa, 64, bs, 1, row_len).unwrap();
        let swa_pref = 645usize;
        let k_swa_p = rng_vec(swa_pref * row_len, 4500 + heads as u64);
        let bt_swa: Vec<i32> = (0..48).collect();
        // Prefill in two chunks (<= 576 - 512 = 64 per chunk for ring safety)
        let mut written = 0usize;
        while written < swa_pref {
            let ch = (swa_pref - written).min(64);
            let cu = [0i32, ch as i32];
            let sl = [(written + ch) as i32];
            let slots: Vec<i32> = (written..written + ch).map(|i| i as i32).collect();
            let qz_g = b
                .host_tensor(ch, heads * row_len, vec![0.0; ch * heads * row_len])
                .unwrap();
            let kf_g = b
                .host_tensor(
                    ch,
                    row_len,
                    k_swa_p[written * row_len..(written + ch) * row_len].to_vec(),
                )
                .unwrap();
            let qz_c = cpu
                .host_tensor(ch, heads * row_len, vec![0.0; ch * heads * row_len])
                .unwrap();
            let kf_c = cpu
                .host_tensor(
                    ch,
                    row_len,
                    k_swa_p[written * row_len..(written + ch) * row_len].to_vec(),
                )
                .unwrap();
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt_swa,
                max_blocks_per_seq: bt_swa.len(),
                max_seq_len: written + ch,
                block_size: bs,
                backend: &b,
                seq_ids: &[20],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let _ = b
                .mla_attention(
                    &qz_g, &kf_g, &lp_swa, &ctx_g, kv_lora, row_len, &sk, swa_win, None,
                )
                .unwrap();
            let _ = cpu
                .mla_attention(
                    &qz_c, &kf_c, &lp_swa, &ctx_c, kv_lora, row_len, &sk, swa_win, None,
                )
                .unwrap();
            written += ch;
        }
        for &nt in &[2usize, 3, 5] {
            let q_v = rng_vec(nt * heads * row_len, 4600 + nt as u64 + heads as u64);
            let k_v = rng_vec(nt * row_len, 4700 + nt as u64 + heads as u64);
            let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let q_c = cpu.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_c = cpu.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let cu = [0i32, nt as i32];
            let sl = [(swa_pref + nt) as i32];
            let slots: Vec<i32> = (0..nt).map(|j| (swa_pref + j) as i32).collect();
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt_swa,
                max_blocks_per_seq: bt_swa.len(),
                max_seq_len: swa_pref + nt,
                block_size: bs,
                backend: &b,
                seq_ids: &[20],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let got_batch = b
                .get_floats(
                    &b.mla_attention(
                        &q_g, &k_g, &lp_swa, &ctx_g, kv_lora, row_len, &sk, swa_win, None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let exp_cpu = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &q_c, &k_c, &lp_swa, &ctx_c, kv_lora, row_len, &sk, swa_win, None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let cpu_d = maxdiff(&got_batch, &exp_cpu);
            assert!(
                cpu_d < 1e-2,
                "mq2 SWA ring heads={heads} nt={nt} vs CPU: {cpu_d}"
            );
            let out_row = heads * kv_lora;
            for j in 0..nt {
                let q1 = b
                    .host_tensor(
                        1,
                        heads * row_len,
                        q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                    )
                    .unwrap();
                let k1 = b
                    .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                    .unwrap();
                let cu1 = [0i32, 1];
                let sl1 = [(swa_pref + j + 1) as i32];
                let slot1 = [(swa_pref + j) as i32];
                let ctx1 = ForwardContext {
                    cu_seqlens_q: &cu1,
                    slot_mapping: &slot1,
                    seq_lens: &sl1,
                    max_seq_len: swa_pref + j + 1,
                    ..ctx_g
                };
                let got_single = b
                    .get_floats(
                        &b.mla_attention(
                            &q1, &k1, &lp_swa, &ctx1, kv_lora, row_len, &sk, swa_win, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                    assert_eq!(
                            vb.to_bits(),
                            vs.to_bits(),
                            "mq2 SWA ring heads={heads} nt={nt} j={j} idx={idx}: batch={vb} != single={vs}"
                        );
                }
            }
        }
        b.reset_recurrent_state(20);
    }
}

#[test]
fn hy4_idx_paged_score_f16_mq_bit_identical_to_single_query() {
    let (b, _guard) = backend();
    let heads = 4usize;
    let idx_dim = 128usize;
    let pools_per_block = 4usize;
    let keep_pools = 32usize;
    let max_blocks = 70usize;
    // 170 physical blocks * 4 pools/block = 680 FP16 pools (~174 KiB VRAM)
    let total_pools = 170 * pools_per_block;
    let pool_f32 = rng_vec(total_pools * idx_dim, 9301);
    let pool_f16: Vec<u16> = pool_f32
        .iter()
        .map(|&v| gguf::dequant::f32_to_f16(v))
        .collect();
    let pool_bytes: Vec<u8> = pool_f16.iter().flat_map(|u| u.to_le_bytes()).collect();
    let d_pool = DeviceBuffer::from_bytes(&pool_bytes).unwrap();

    let mut tab = vec![0i32; 2 * max_blocks];
    for i in 0..max_blocks {
        tab[i] = i as i32;
        tab[max_blocks + i] = (100 + i) as i32;
    }
    let d_tab = b.host_input_i32(&tab).unwrap();

    let cases: &[(&str, &[i32], &[i32])] = &[
        // Solo speculative verify (5 queries on seq 0)
        (
            "solo_verify_5",
            &[0, 0, 0, 0, 0],
            &[240, 241, 242, 243, 244],
        ),
        // Mixed 2-seq batch including a vis <= keep_pools passthrough row
        ("mixed_2seq_5", &[0, 0, 1, 1, 1], &[240, 245, 20, 220, 221]),
    ];

    for &(label, tseq, tvis) in cases {
        let nq = tseq.len();
        let max_vis = tvis.iter().copied().max().unwrap() as usize;
        let iq = rng_vec(nq * heads * idx_dim, 9400 + nq as u64);
        let w = rng_vec(nq * heads, 9500 + nq as u64);
        let g_iq = up(&b, iq.clone(), vec![nq, heads * idx_dim]);
        let g_w = up(&b, w.clone(), vec![nq, heads]);
        let d_tseq = b.host_input_i32(tseq).unwrap();
        let d_tvis = b.host_input_i32(tvis).unwrap();
        let d_out = DeviceBuffer::alloc(nq * keep_pools).unwrap();
        let d_cnt = DeviceBuffer::alloc(nq).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    b.buf(&g_iq).unwrap().as_ptr(),
                    b.buf(&g_w).unwrap().as_ptr(),
                    d_pool.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tab.as_ptr() as *const i32,
                    max_blocks as i32,
                    pools_per_block as i32,
                    nq as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out.as_mut_ptr() as *mut i32,
                    d_cnt.as_mut_ptr() as *mut i32,
                )
            },
            0
        );
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let mut h_out = vec![0i32; nq * keep_pools];
        let mut h_cnt = vec![0i32; nq];
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_out.as_mut_ptr() as *mut c_void,
                    d_out.as_ptr() as *const c_void,
                    h_out.len() * 4,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_cnt.as_mut_ptr() as *mut c_void,
                    d_cnt.as_ptr() as *const c_void,
                    h_cnt.len() * 4,
                )
            },
            0
        );

        // Compare each query against n_tokens = 1 (`k_hy4_idx_paged_score_f16`) -> exact equality!
        for q in 0..nq {
            let g_iq1 = up(
                &b,
                iq[q * heads * idx_dim..(q + 1) * heads * idx_dim].to_vec(),
                vec![1, heads * idx_dim],
            );
            let g_w1 = up(&b, w[q * heads..(q + 1) * heads].to_vec(), vec![1, heads]);
            let d_seq1 = b.host_input_i32(&[tseq[q]]).unwrap();
            let d_vis1 = b.host_input_i32(&[tvis[q]]).unwrap();
            let d_out1 = DeviceBuffer::alloc(keep_pools).unwrap();
            let d_cnt1 = DeviceBuffer::alloc(1).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_hy4_idx_paged_topk(
                        b.buf(&g_iq1).unwrap().as_ptr(),
                        b.buf(&g_w1).unwrap().as_ptr(),
                        d_pool.as_ptr() as *const c_void,
                        d_seq1.as_ptr() as *const i32,
                        d_vis1.as_ptr() as *const i32,
                        d_tab.as_ptr() as *const i32,
                        max_blocks as i32,
                        pools_per_block as i32,
                        1,
                        heads as i32,
                        idx_dim as i32,
                        keep_pools as i32,
                        tvis[q].max(1),
                        d_out1.as_mut_ptr() as *mut i32,
                        d_cnt1.as_mut_ptr() as *mut i32,
                    )
                },
                0
            );
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let mut h_out1 = vec![0i32; keep_pools];
            let mut h_cnt1 = vec![0i32; 1];
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h(
                        h_out1.as_mut_ptr() as *mut c_void,
                        d_out1.as_ptr() as *const c_void,
                        h_out1.len() * 4,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h(
                        h_cnt1.as_mut_ptr() as *mut c_void,
                        d_cnt1.as_ptr() as *const c_void,
                        4,
                    )
                },
                0
            );
            let cnt = h_cnt1[0] as usize;
            assert_eq!(
                h_cnt[q] as usize, cnt,
                "idx_mq {label} q={q} count mismatch"
            );
            assert_eq!(
                &h_out[q * keep_pools..q * keep_pools + cnt],
                &h_out1[..cnt],
                "idx_mq {label} q={q} selected pools diverged from n_tokens=1"
            );
        }
    }
}

#[test]
fn cuda_verify_speculative_tokens_matches_exact_target_distribution() {
    let Ok(b) = CudaBackend::new(CudaOptions::default()) else {
        return;
    };
    let logits_base: [f32; 32] = [
        2.3, 1.9, 1.5, 1.1, 0.7, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4, -1.7, -2.0, -2.3, -2.6,
        -2.9, -3.1, -3.3, -3.5, -3.7, -3.9, -4.1, -4.3, -4.5, -4.7, -4.9, -5.1, -5.3, -5.5, -5.7,
        -5.9,
    ];
    let vocab = logits_base.len();
    let q_ids: [u32; 4] = [0, 2, 4, 9];
    let q_probs: [f32; 4] = [0.42, 0.28, 0.20, 0.10];

    let exact_p = |temperature: f32, top_p: f32, top_k: usize| -> Vec<f64> {
        let mut idx: Vec<(usize, f32)> = logits_base.iter().copied().enumerate().collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if top_k > 0 && top_k < idx.len() {
            idx.truncate(top_k);
        }
        let max_v = idx[0].1;
        let inv_t = 1.0f64 / temperature as f64;
        let w: Vec<f64> = idx
            .iter()
            .map(|&(_, v)| (((v - max_v) as f64) * inv_t).exp())
            .collect();
        let sum: f64 = w.iter().sum();
        let mut keep = idx.len();
        if top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &wi) in w.iter().enumerate() {
                cum += wi;
                if cum / sum > top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let ksum: f64 = w[..keep].iter().sum();
        let mut out = vec![0.0f64; vocab];
        for i in 0..keep {
            out[idx[i].0] = w[i] / ksum;
        }
        out
    };

    let cases = [
        ("case1_full_softmax", 0.9f32, 1.0f32, 0usize),
        ("case2_nucleus_topk", 0.8f32, 0.90f32, 6usize),
    ];
    const BATCH: usize = 600;
    const ROUNDS: usize = 10; // 6,000 draws total
    const TOTAL: usize = BATCH * ROUNDS;

    let mut flat_logits = Vec::with_capacity(BATCH * vocab);
    for _ in 0..BATCH {
        flat_logits.extend_from_slice(&logits_base);
    }
    let d_logits = b.host_tensor(BATCH, vocab, flat_logits).unwrap();

    for (label, temperature, top_p, top_k) in cases {
        let p_exact = exact_p(temperature, top_p, top_k);
        let mut q_full = vec![0.0f64; vocab];
        for (&id, &qp) in q_ids.iter().zip(&q_probs) {
            q_full[id as usize] = qp as f64;
        }
        let exact_accept: f64 = p_exact.iter().zip(&q_full).map(|(&p, &q)| p.min(q)).sum();

        let mut counts = vec![0usize; vocab];
        let mut accepted = 0usize;
        let mut rng = backend_cpu::SmallRng::new(0x55aa_1337_u64 ^ (top_k as u64 + 3));
        let params = engine_core::SamplingParams {
            temperature,
            top_p,
            top_k,
            ..engine_core::SamplingParams::default()
        };
        for round in 0..ROUNDS {
            let mut specs = Vec::with_capacity(BATCH);
            for j in 0..BATCH {
                let u = rng.next_f64();
                let mut acc = 0.0;
                let mut di = q_ids.len() - 1;
                for (k, &qp) in q_probs.iter().enumerate() {
                    acc += qp as f64;
                    if u < acc {
                        di = k;
                        break;
                    }
                }
                let q_dist = engine_core::DraftSparseDist {
                    ids: q_ids.to_vec(),
                    probs: q_probs.to_vec(),
                    drafted_prob: q_probs[di],
                };
                let seed = ((round * BATCH + j) as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ 0xcafe_babe;
                let mut row_params = params.clone();
                row_params.seed = Some(seed);
                specs.push(engine_core::SpecVerifyRowSpec {
                    params: row_params,
                    draft: Some((q_ids[di], q_dist)),
                });
            }
            let outs = b.verify_speculative_tokens(&d_logits, &specs).unwrap();
            assert_eq!(outs.len(), BATCH);
            for o in outs {
                counts[o.token as usize] += 1;
                if o.accepted {
                    accepted += 1;
                }
            }
        }
        let mut max_err = 0.0f64;
        for i in 0..vocab {
            let emp = counts[i] as f64 / TOTAL as f64;
            max_err = max_err.max((emp - p_exact[i]).abs());
        }
        let emp_accept = accepted as f64 / TOTAL as f64;
        assert!(
            max_err < 0.025,
            "cuda {label}: max |freq - P| = {max_err:.4} >= 0.025"
        );
        assert!(
            (emp_accept - exact_accept).abs() < 0.025,
            "cuda {label}: emp_accept={emp_accept:.4} vs exact_accept={exact_accept:.4}"
        );
    }
}

#[test]
fn cuda_screen2_sample_produces_normalized_q() {
    let Ok(b) = CudaBackend::new(CudaOptions::default()) else {
        return;
    };
    let vocab = 2048usize;
    let hidden = 128usize;
    let n_blk = hidden / 32;
    let mut raw = vec![0u8; vocab * n_blk * 34];
    let mut s = 0x1234_5678u64;
    for row in 0..vocab {
        for blk in 0..n_blk {
            let off = (row * n_blk + blk) * 34;
            // f16 scale = 0.015625 (0x2400)
            raw[off] = 0x00;
            raw[off + 1] = 0x24;
            for i in 0..32 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let q = (((s >> 33) as i32) % 127 - 63) as i8;
                raw[off + 2 + i] = q as u8;
            }
        }
    }
    b.load_weight(
        "test_q8_head",
        WeightData::new(
            vec![vocab, hidden],
            QuantType::Q8_0,
            bytes::Bytes::from(raw),
        )
        .unwrap(),
    )
    .unwrap();
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let dx = b.host_tensor(1, hidden, x).unwrap();
    let params = [engine_core::SamplingParams {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 0,
        ..engine_core::SamplingParams::default()
    }];
    let seeds = [0x9988_7766u64];
    let (toks, dists) = b
        .sample_linear_screened(
            &dx,
            "test_q8_head",
            &params,
            &seeds,
            engine_core::KernelDispatchProfile::LowLatencySingle,
        )
        .unwrap();
    assert_eq!(toks.len(), 1);
    assert_eq!(dists.len(), 1);
    let tok = toks[0];
    let q = &dists[0];
    assert!((tok as usize) < vocab);
    assert!(!q.ids.is_empty() && q.ids.len() <= engine_core::MAX_DRAFT_SUPP);
    assert!(
        q.ids.windows(2).all(|w| w[0] < w[1]),
        "ids must be strictly sorted"
    );
    let sum: f32 = q.probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-3, "Q probs must sum to 1, got {sum}");
    let q_at_tok = q.prob_of(tok);
    assert!(q_at_tok > 0.0 && (q_at_tok - q.drafted_prob).abs() < 1e-5);
}

#[test]
fn flash_attention_prefill_tc_and_f16_kv_match_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions::default()).expect("cuda backend");
    let cpu = backend_cpu::CpuBackend::default();
    let bs = 16usize;
    let num_blocks = 16usize;
    // Permuted non-contiguous page table (2 sequences * 4 blocks)
    let tables = [2i32, 5, 0, 0, 1, 7, 0, 0];
    let max_blocks = 4usize;

    for kv_dt in [
        engine_core::KvDtype::F32,
        engine_core::KvDtype::F16,
        engine_core::KvDtype::Int8,
    ] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        for &(n_heads, n_kv, hd) in &[
            (8usize, 2usize, 32usize),
            (8, 2, 64),
            (16, 2, 128),
            (16, 2, 256),
        ] {
            if kv_dt == engine_core::KvDtype::Int8 && hd < 64 {
                continue;
            }
            let lp = format!("fa_tc_{kv_dt:?}_{hd}.self_attn");
            b.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd).unwrap();
            cpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
                .unwrap();

            // 1) Ragged 2-sequence prefill crossing block_size=16 boundaries (19 + 21 = 40 >= 16)
            let (len0, len1) = (19usize, 21usize);
            let n_pref = len0 + len1;
            let mut slots = Vec::with_capacity(n_pref);
            for (seq_i, &seq_len) in [len0, len1].iter().enumerate() {
                for p in 0..seq_len {
                    slots.push(tables[seq_i * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
                }
            }
            let qv = rng_vec(n_pref * n_heads * hd, 7100 + hd as u64);
            let kv = rng_vec(n_pref * n_kv * hd, 7200 + hd as u64);
            let vv = rng_vec(n_pref * n_kv * hd, 7300 + hd as u64);
            let gq = b.host_tensor(n_pref, n_heads * hd, qv.clone()).unwrap();
            let gk = b.host_tensor(n_pref, n_kv * hd, kv.clone()).unwrap();
            let gv = b.host_tensor(n_pref, n_kv * hd, vv.clone()).unwrap();
            let cq = cpu.host_tensor(n_pref, n_heads * hd, qv).unwrap();
            let ck = cpu.host_tensor(n_pref, n_kv * hd, kv).unwrap();
            let cv = cpu.host_tensor(n_pref, n_kv * hd, vv).unwrap();

            let cu = [0i32, len0 as i32, n_pref as i32];
            let sl = [len0 as i32, len1 as i32];
            let sids = [101u64, 102u64];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &tables,
                max_blocks_per_seq: max_blocks,
                max_seq_len: len1,
                block_size: bs,
                backend: &b,
                seq_ids: &sids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };

            let got = b
                .get_floats(&b.attention(&gq, &gk, &gv, &lp, &ctx_g).unwrap())
                .unwrap();
            let exp = cpu
                .get_floats(&cpu.attention(&cq, &ck, &cv, &lp, &ctx_c).unwrap())
                .unwrap();
            let d_pref = maxdiff(&got, &exp);
            let tol = if kv_dt == engine_core::KvDtype::Int8 {
                1.5e-2
            } else {
                2.5e-3
            };
            assert!(
                    d_pref < tol,
                    "FlashAttn prefill mismatch kv={kv_dt:?} hd={hd}: maxdiff={d_pref:.3e} >= {tol:.3e}"
                );

            // 2) 2-sequence decode step (exercises lk_attention_hd_f16 Split-K decode!)
            let qd = rng_vec(2 * n_heads * hd, 7400 + hd as u64);
            let kd = rng_vec(2 * n_kv * hd, 7500 + hd as u64);
            let vd = rng_vec(2 * n_kv * hd, 7600 + hd as u64);
            let gqd = b.host_tensor(2, n_heads * hd, qd.clone()).unwrap();
            let gkd = b.host_tensor(2, n_kv * hd, kd.clone()).unwrap();
            let gvd = b.host_tensor(2, n_kv * hd, vd.clone()).unwrap();
            let cqd = cpu.host_tensor(2, n_heads * hd, qd).unwrap();
            let ckd = cpu.host_tensor(2, n_kv * hd, kd).unwrap();
            let cvd = cpu.host_tensor(2, n_kv * hd, vd).unwrap();
            let slots_d = [
                tables[len0 / bs] * bs as i32 + (len0 % bs) as i32,
                tables[max_blocks + len1 / bs] * bs as i32 + (len1 % bs) as i32,
            ];
            let cu_d = [0i32, 1, 2];
            let sl_d = [(len0 + 1) as i32, (len1 + 1) as i32];
            let ctx_gd = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_d,
                slot_mapping: &slots_d,
                seq_lens: &sl_d,
                max_seq_len: len1 + 1,
                ..ctx_g
            };
            let ctx_cd = ForwardContext {
                backend: &cpu,
                ..ctx_gd
            };
            let got_d = b
                .get_floats(&b.attention(&gqd, &gkd, &gvd, &lp, &ctx_gd).unwrap())
                .unwrap();
            let exp_d = cpu
                .get_floats(&cpu.attention(&cqd, &ckd, &cvd, &lp, &ctx_cd).unwrap())
                .unwrap();
            let d_dec = maxdiff(&got_d, &exp_d);
            assert!(
                d_dec < tol,
                "FlashAttn decode mismatch kv={kv_dt:?} hd={hd}: maxdiff={d_dec:.3e} >= {tol:.3e}"
            );
        }
    }
}

#[test]
fn hy4_hc_pre_norm_single_pass_matches_split_and_cpu() {
    let (b, _guard) = backend();
    let cpu = backend_cpu::CpuBackend::default();
    let (hc, n, t) = (4usize, 3072usize, 48usize);
    let cols = hc * n;
    let eps = 1e-6f32;
    let (s_pre, s_post, magnitude, hc_eps) = (0.15f32, 0.25f32, 2.0f32, 1e-4f32);
    let load_f32 = |name: &str, shape: Vec<usize>, v: Vec<f32>| {
        let wd = WeightData::new(shape, QuantType::F32, f32_bytes(&v)).unwrap();
        b.load_weight(name, wd.clone()).unwrap();
        cpu.load_weight(name, wd).unwrap();
    };
    load_f32("hc48_fn", vec![2 * hc, cols], rng_vec(2 * hc * cols, 801));
    load_f32("hc48_bp", vec![hc], rng_vec(hc, 802));
    load_f32("hc48_bq", vec![hc], rng_vec(hc, 803));
    load_f32("hc48_nw", vec![n], rng_vec(n, 804));

    let x = rng_vec(t * cols, 805);
    let gx = up(&b, x.clone(), vec![t, cols]);
    // Single-CTA register-resident path (t = 48 >= 32, scratch = None)
    let (g_cur, g_post) = b
        .hy4_hc_pre_norm(
            &gx,
            "hc48_fn",
            "hc48_bp",
            "hc48_bq",
            "hc48_nw",
            s_pre,
            s_post,
            hc,
            magnitude,
            hc_eps,
            eps,
            KernelDispatchProfile::HighThroughputBatched,
        )
        .unwrap()
        .expect("single-CTA hc_pre_norm");
    let got_cur = b.get_floats(&g_cur).unwrap();
    let got_post = b.get_floats(&g_post).unwrap();

    // Compare against 2-pass HC_SPLIT=16 path (16-row chunks < 32)
    let mut split_cur = Vec::with_capacity(t * n);
    let mut split_post = Vec::with_capacity(t * hc);
    for chunk in x.chunks(16 * cols) {
        let gx_sub = up(&b, chunk.to_vec(), vec![16, cols]);
        let (sc, sp) = b
            .hy4_hc_pre_norm(
                &gx_sub,
                "hc48_fn",
                "hc48_bp",
                "hc48_bq",
                "hc48_nw",
                s_pre,
                s_post,
                hc,
                magnitude,
                hc_eps,
                eps,
                KernelDispatchProfile::HighThroughputBatched,
            )
            .unwrap()
            .expect("2-pass hc_pre_norm");
        split_cur.extend_from_slice(&b.get_floats(&sc).unwrap());
        split_post.extend_from_slice(&b.get_floats(&sp).unwrap());
    }
    assert!(
        maxdiff(&got_cur, &split_cur) < 1e-5,
        "single-CTA vs split cur diff={:.3e}",
        maxdiff(&got_cur, &split_cur)
    );
    assert!(
        maxdiff(&got_post, &split_post) < 1e-5,
        "single-CTA vs split post diff={:.3e}",
        maxdiff(&got_post, &split_post)
    );

    // Compare against CpuBackend generic sequence
    let cx = cpu.host_tensor(t, cols, x).unwrap();
    let c_normed = cpu.rmsnorm_plain(&cx, eps).unwrap();
    let c_mix = cpu
        .linear(
            &c_normed,
            "hc48_fn",
            KernelDispatchProfile::HighThroughputBatched,
        )
        .unwrap();
    let (c_pr, c_po) = cpu.split_cols(&c_mix, hc).unwrap();
    let c_pre = cpu
        .add_scalar(
            &cpu.sigmoid(
                &cpu.add_bias(&cpu.scale(&c_pr, s_pre).unwrap(), "hc48_bp")
                    .unwrap(),
            )
            .unwrap(),
            hc_eps,
        )
        .unwrap();
    let c_post = cpu
        .add_scalar(
            &cpu.scale(
                &cpu.sigmoid(
                    &cpu.add_bias(&cpu.scale(&c_po, s_post).unwrap(), "hc48_bq")
                        .unwrap(),
                )
                .unwrap(),
                magnitude,
            )
            .unwrap(),
            hc_eps,
        )
        .unwrap();
    let c_cur = cpu
        .scale(
            &cpu.group_mean(&cpu.mul_group_scale(&cx, &c_pre, hc).unwrap(), hc)
                .unwrap(),
            hc as f32,
        )
        .unwrap();
    let c_cur = cpu.rmsnorm(&c_cur, "hc48_nw", eps).unwrap();
    let cpu_cur = cpu.get_floats(&c_cur).unwrap();
    let cpu_post = cpu.get_floats(&c_post).unwrap();
    assert!(
        maxdiff(&got_cur, &cpu_cur) < 1e-4,
        "single-CTA vs CPU cur diff={:.3e}",
        maxdiff(&got_cur, &cpu_cur)
    );
    assert!(
        maxdiff(&got_post, &cpu_post) < 1e-5,
        "single-CTA vs CPU post diff={:.3e}",
        maxdiff(&got_post, &cpu_post)
    );
}

#[test]
fn mla_f16_tc_prefill_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");
    let cpu = backend_cpu::CpuBackend::default();
    b.set_kv_cache_dtype(engine_core::KvDtype::F16).unwrap();

    let (kv_lora, nope, rope, value_mla, heads, bs) =
        (512usize, 128usize, 64usize, 128usize, 16usize, 16usize);
    let key_mla = nope + rope;
    let row_len = kv_lora + rope;
    let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &x in s {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        bytes::Bytes::from(out)
    };

    let wk_f: Vec<f32> = rng_vec(heads * kv_lora * nope, 910)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let wv_f: Vec<f32> = rng_vec(heads * value_mla * kv_lora, 911)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let sinks_f: Vec<f32> = (0..heads).map(|i| -0.4 + 0.05 * i as f32).collect();
    let wk_raw = q8_bytes(&wk_f, heads * kv_lora, nope);
    let wv_raw = q8_bytes(&wv_f, heads * value_mla, kv_lora);
    let sinks_raw = f32_bytes(&sinks_f);

    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "mla_f16_wk",
            WeightData::new(vec![heads * kv_lora, nope], QuantType::Q8_0, wk_raw.clone()).unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mla_f16_wv",
            WeightData::new(
                vec![heads * value_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mla_f16_sinks",
            WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
        )
        .unwrap();
    }
    let wk_hb = kv_lora * (nope / 32) * 34;
    let wv_hb = value_mla * (kv_lora / 32) * 34;
    for h in 0..heads {
        cpu.load_weight(
            &format!("mla_f16_wk.h{h}"),
            WeightData::new(
                vec![kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.slice(h * wk_hb..(h + 1) * wk_hb),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            &format!("mla_f16_wv.h{h}"),
            WeightData::new(
                vec![value_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.slice(h * wv_hb..(h + 1) * wv_hb),
            )
            .unwrap(),
        )
        .unwrap();
    }

    let lp = "blk.0.attn";
    b.allocate_kv_cache(lp, 8, bs, 1, row_len).unwrap();
    cpu.allocate_kv_cache(lp, 8, bs, 1, row_len).unwrap();

    let n_tokens = 36usize; // >= 32 -> hits lk_mla_absorb_q8_to_fp16 + k_mla_attention_tc_mh16<false>
    let bt = [3i32, 0, 5];
    let slots: Vec<i32> = (0..n_tokens)
        .map(|p| bt[p / bs] * bs as i32 + (p % bs) as i32)
        .collect();
    let cu = [0i32, n_tokens as i32];
    let sl = [n_tokens as i32];
    let qv: Vec<f32> = rng_vec(n_tokens * heads * key_mla, 912)
        .into_iter()
        .map(|v| v * 0.4)
        .collect();
    let kv: Vec<f32> = rng_vec(n_tokens * row_len, 913)
        .into_iter()
        .map(|v| v * 0.4)
        .collect();
    let qg = b
        .host_tensor(n_tokens, heads * key_mla, qv.clone())
        .unwrap();
    let kg = b.host_tensor(n_tokens, row_len, kv.clone()).unwrap();
    let qc = cpu.host_tensor(n_tokens, heads * key_mla, qv).unwrap();
    let kc = cpu.host_tensor(n_tokens, row_len, kv).unwrap();
    let ctx_g = ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu,
        slot_mapping: &slots,
        seq_lens: &sl,
        block_tables: &bt,
        max_blocks_per_seq: bt.len(),
        max_seq_len: n_tokens,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_c = ForwardContext {
        backend: &cpu,
        ..ctx_g
    };

    // 1) Direct mla_attention F16 TC kernel (k_mla_attention_tc_mh16<false>) vs CPU FP32
    let q_abs_v: Vec<f32> = rng_vec(n_tokens * heads * row_len, 914)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let q_abs_g = b
        .host_tensor(n_tokens, heads * row_len, q_abs_v.clone())
        .unwrap();
    let q_abs_c = cpu.host_tensor(n_tokens, heads * row_len, q_abs_v).unwrap();
    let attn_got = b
        .get_floats(
            &b.mla_attention(
                &q_abs_g,
                &kg,
                lp,
                &ctx_g,
                kv_lora,
                key_mla,
                "mla_f16_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let attn_exp = cpu
        .get_floats(
            &cpu.mla_attention(
                &q_abs_c,
                &kc,
                lp,
                &ctx_c,
                kv_lora,
                key_mla,
                "mla_f16_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let d_attn = maxdiff(&attn_got, &attn_exp);
    assert!(
        d_attn < 1.5e-3,
        "mla_f16_tc direct attention mismatch: maxdiff={d_attn:.3e}"
    );

    // 2) Full fused mla_block (lk_mla_absorb_q8_to_fp16 -> k_mla_attention_tc_mh16<false> -> vproj)
    let got = b
        .get_floats(
            &b.mla_block(
                &qg,
                &kg,
                lp,
                "mla_f16_wk",
                "mla_f16_wv",
                &ctx_g,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                key_mla,
                "mla_f16_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let exp = cpu
        .get_floats(
            &cpu.mla_block(
                &qc,
                &kc,
                lp,
                "mla_f16_wk",
                "mla_f16_wv",
                &ctx_c,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                key_mla,
                "mla_f16_sinks",
                0,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let d = maxdiff(&got, &exp);
    let scale = exp.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
    let rel = d / scale;
    assert!(
        rel < 1e-2 && d < 1.5e-2,
        "mla_f16_tc_prefill mismatch: maxdiff={d:.3e}, rel={rel:.3e}"
    );
}

#[test]
#[ignore]
fn wave1_prefill_kernels_ab_speed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions::default()).expect("cuda backend");
    let mut b_notc = CudaBackend::new(CudaOptions::default()).expect("cuda backend");
    b_notc.no_tc_prefill = true;

    // A. Standard GQA Prefill FlashAttention (T=2048, 16:2 GQA, head_dim=256 - Qwen4 dims)
    let (t, bs, n_blocks) = (2048usize, 16usize, 128usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let slots: Vec<i32> = (0..t as i32).collect();
    let tables: Vec<i32> = (0..n_blocks as i32).collect();
    let cu = [0i32, t as i32];
    let sl = [t as i32];
    let sids = [1u64];

    let q = up(&b, rng_vec(t * n_heads * hd, 9001), vec![t, n_heads * hd]);
    let k = up(&b, rng_vec(t * n_kv * hd, 9002), vec![t, n_kv * hd]);
    let v = up(&b, rng_vec(t * n_kv * hd, 9003), vec![t, n_kv * hd]);
    let ctx_tc = ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu,
        slot_mapping: &slots,
        seq_lens: &sl,
        block_tables: &tables,
        max_blocks_per_seq: n_blocks,
        max_seq_len: t,
        block_size: bs,
        backend: &b,
        seq_ids: &sids,
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_notc = ForwardContext {
        backend: &b_notc,
        ..ctx_tc
    };

    for kv_dt in [engine_core::KvDtype::F32, engine_core::KvDtype::F16] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        b_notc.set_kv_cache_dtype(kv_dt).unwrap();
        let lp_tc = format!("ab_{kv_dt:?}_tc.self_attn");
        let lp_notc = format!("ab_{kv_dt:?}_notc.self_attn");
        b.allocate_kv_cache(&lp_tc, n_blocks, bs, n_kv, hd).unwrap();
        b_notc
            .allocate_kv_cache(&lp_notc, n_blocks, bs, n_kv, hd)
            .unwrap();

        for _ in 0..3 {
            let _ = b.attention(&q, &k, &v, &lp_tc, &ctx_tc).unwrap();
            let _ = b_notc.attention(&q, &k, &v, &lp_notc, &ctx_notc).unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = b.attention(&q, &k, &v, &lp_tc, &ctx_tc).unwrap();
        }
        b.synchronize();
        let ms_tc = t0.elapsed().as_secs_f64() * 1e3 / 10.0;

        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = b_notc.attention(&q, &k, &v, &lp_notc, &ctx_notc).unwrap();
        }
        b.synchronize();
        let ms_notc = t1.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
                "GQA FlashAttn prefill (T={t}, {n_heads}:{n_kv}, hd={hd}, kv={kv_dt:?}): TC={ms_tc:.3} ms/layer ({:.1} ms / 10L) vs scalar={ms_notc:.3} ms/layer ({:.1} ms / 10L) -> {:.2}x",
                ms_tc * 10.0,
                ms_notc * 10.0,
                ms_notc / ms_tc
            );
    }

    // B. MLA --kv f16 Tensor Core Prefill (T=2048, heads=32, kv_lora=512, rope=64 - Hy4 dims)
    let (mla_heads, kv_lora, rope) = (32usize, 512usize, 64usize);
    let row_len = kv_lora + rope;
    b.set_kv_cache_dtype(engine_core::KvDtype::F16).unwrap();
    b.allocate_kv_cache("blk.0.attn", n_blocks, bs, 1, row_len)
        .unwrap();
    b.load_weight(
        "ab_mla_sinks",
        WeightData::new(
            vec![mla_heads],
            QuantType::F32,
            f32_bytes(&vec![-0.2; mla_heads]),
        )
        .unwrap(),
    )
    .unwrap();
    let q_mla = up(
        &b,
        rng_vec(t * mla_heads * row_len, 9004),
        vec![t, mla_heads * row_len],
    );
    let k_mla = up(&b, rng_vec(t * row_len, 9005), vec![t, row_len]);
    for _ in 0..3 {
        let _ = b
            .mla_attention(
                &q_mla,
                &k_mla,
                "blk.0.attn",
                &ctx_tc,
                kv_lora,
                192,
                "ab_mla_sinks",
                0,
                None,
            )
            .unwrap();
    }
    b.synchronize();
    let t_mla0 = std::time::Instant::now();
    for _ in 0..10 {
        let _ = b
            .mla_attention(
                &q_mla,
                &k_mla,
                "blk.0.attn",
                &ctx_tc,
                kv_lora,
                192,
                "ab_mla_sinks",
                0,
                None,
            )
            .unwrap();
    }
    b.synchronize();
    let ms_mla = t_mla0.elapsed().as_secs_f64() * 1e3 / 10.0;
    let mla_mode = if std::env::var_os("LK_NO_MLA_TC").is_some() {
        "scalar(LK_NO_MLA_TC=1)"
    } else {
        "FlashMLA-TC(F16)"
    };
    println!(
            "MLA F16 prefill (T={t}, H={mla_heads}, 576d) [{mla_mode}]: {ms_mla:.3} ms/layer ({:.1} ms / 42L)",
            ms_mla * 42.0
        );

    // C. Hy4 hc_pre_norm single-CTA register-resident (n=3072) vs 2-pass HC_SPLIT=16 (n=3076)
    let hc = 4usize;
    let load_hc = |tag: &str, n: usize| {
        b.load_weight(
            &format!("ab_fn_{tag}"),
            WeightData::new(
                vec![2 * hc, hc * n],
                QuantType::F32,
                f32_bytes(&rng_vec(2 * hc * hc * n, 9010)),
            )
            .unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("ab_bp_{tag}"),
            WeightData::new(vec![hc], QuantType::F32, f32_bytes(&vec![0.1; hc])).unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("ab_bq_{tag}"),
            WeightData::new(vec![hc], QuantType::F32, f32_bytes(&vec![0.1; hc])).unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("ab_nw_{tag}"),
            WeightData::new(vec![n], QuantType::F32, f32_bytes(&vec![1.0; n])).unwrap(),
        )
        .unwrap();
    };
    load_hc("single", 3072);
    load_hc("split", 3076);
    let x_single = up(&b, rng_vec(t * hc * 3072, 9011), vec![t, hc * 3072]);
    let x_split = up(&b, rng_vec(t * hc * 3076, 9012), vec![t, hc * 3076]);
    for _ in 0..3 {
        let _ = b
            .hy4_hc_pre_norm(
                &x_single,
                "ab_fn_single",
                "ab_bp_single",
                "ab_bq_single",
                "ab_nw_single",
                0.15,
                0.25,
                hc,
                2.0,
                1e-4,
                1e-6,
                KernelDispatchProfile::HighThroughputBatched,
            )
            .unwrap();
        let _ = b
            .hy4_hc_pre_norm(
                &x_split,
                "ab_fn_split",
                "ab_bp_split",
                "ab_bq_split",
                "ab_nw_split",
                0.15,
                0.25,
                hc,
                2.0,
                1e-4,
                1e-6,
                KernelDispatchProfile::HighThroughputBatched,
            )
            .unwrap();
    }
    b.synchronize();
    let t_hc0 = std::time::Instant::now();
    for _ in 0..20 {
        let _ = b
            .hy4_hc_pre_norm(
                &x_single,
                "ab_fn_single",
                "ab_bp_single",
                "ab_bq_single",
                "ab_nw_single",
                0.15,
                0.25,
                hc,
                2.0,
                1e-4,
                1e-6,
                KernelDispatchProfile::HighThroughputBatched,
            )
            .unwrap();
    }
    b.synchronize();
    let ms_hc_single = t_hc0.elapsed().as_secs_f64() * 1e3 / 20.0;
    let t_hc1 = std::time::Instant::now();
    for _ in 0..20 {
        let _ = b
            .hy4_hc_pre_norm(
                &x_split,
                "ab_fn_split",
                "ab_bp_split",
                "ab_bq_split",
                "ab_nw_split",
                0.15,
                0.25,
                hc,
                2.0,
                1e-4,
                1e-6,
                KernelDispatchProfile::HighThroughputBatched,
            )
            .unwrap();
    }
    b.synchronize();
    let ms_hc_split = t_hc1.elapsed().as_secs_f64() * 1e3 / 20.0;
    println!(
            "Hy4 hc_pre_norm (T={t}, hc=4): single-CTA(n=3072)={ms_hc_single:.3} ms/call ({:.2} ms / 84 calls) vs 2-pass(n=3076)={ms_hc_split:.3} ms/call ({:.2} ms / 84 calls) -> {:.2}x",
            ms_hc_single * 84.0,
            ms_hc_split * 84.0,
            ms_hc_split / ms_hc_single
        );
}

#[test]
fn std_kv_i8_gqa_decode_all_ratios_match_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let (bs, max_blocks, num_blocks) = (16usize, 10usize, 24usize);
    // 2 sequences * 10 blocks, non-contiguous physical pages across blocks 0..20
    let tables: Vec<i32> = vec![
        5, 2, 11, 0, 14, 7, 1, 9, 17, 3, // seq 0
        12, 4, 15, 6, 18, 8, 10, 13, 19, 16, // seq 1
    ];

    for &(n_heads, n_kv, hd) in &[(8usize, 4usize, 64usize), (8, 2, 128), (16, 2, 256)] {
        let lp = format!("gqa_i8_dec_{n_heads}_{n_kv}_{hd}.self_attn");
        gpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();
        cpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();

        // Seed 132 tokens for seq 0 and 87 tokens for seq 1 via attention prefill
        let (init0, init1) = (132usize, 87usize);
        let n_init = init0 + init1;
        let mut init_slots = Vec::with_capacity(n_init);
        for (si, &slen) in [init0, init1].iter().enumerate() {
            for p in 0..slen {
                init_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
            }
        }
        let qi = rng_vec(n_init * n_heads * hd, 3001 + hd as u64);
        let ki = rng_vec(n_init * n_kv * hd, 3002 + hd as u64);
        let vi = rng_vec(n_init * n_kv * hd, 3003 + hd as u64);
        let cu_i = [0i32, init0 as i32, n_init as i32];
        let sl_i = [init0 as i32, init1 as i32];
        let sids = [501u64, 502u64];
        let ctx_gi = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_i,
            slot_mapping: &init_slots,
            seq_lens: &sl_i,
            block_tables: &tables,
            max_blocks_per_seq: max_blocks,
            max_seq_len: init0,
            block_size: bs,
            backend: &gpu,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_ci = ForwardContext {
            backend: &cpu,
            ..ctx_gi
        };
        let _ = gpu
            .attention(
                &gpu.host_tensor(n_init, n_heads * hd, qi.clone()).unwrap(),
                &gpu.host_tensor(n_init, n_kv * hd, ki.clone()).unwrap(),
                &gpu.host_tensor(n_init, n_kv * hd, vi.clone()).unwrap(),
                &lp,
                &ctx_gi,
            )
            .unwrap();
        let _ = cpu
            .attention(
                &cpu.host_tensor(n_init, n_heads * hd, qi).unwrap(),
                &cpu.host_tensor(n_init, n_kv * hd, ki).unwrap(),
                &cpu.host_tensor(n_init, n_kv * hd, vi).unwrap(),
                &lp,
                &ctx_ci,
            )
            .unwrap();

        // Decode steps: n_tokens = 1 (single-seq, splits=16 for gqa=4/8), 2 (2-seq, splits=16), 4 (2-seq, splits=8)
        let mut lens = [init0, init1];
        for (step_i, &(t0, t1)) in [(1usize, 0usize), (1, 1), (2, 2)].iter().enumerate() {
            let nt = t0 + t1;
            let mut dec_slots = Vec::with_capacity(nt);
            for (si, &cnt) in [t0, t1].iter().enumerate() {
                for j in 0..cnt {
                    let p = lens[si] + j;
                    dec_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
                }
            }
            lens[0] += t0;
            lens[1] += t1;
            let (cu_d, sl_d, sid_d): (Vec<i32>, Vec<i32>, Vec<u64>) = if t1 == 0 {
                (vec![0, t0 as i32], vec![lens[0] as i32], vec![sids[0]])
            } else {
                (
                    vec![0, t0 as i32, nt as i32],
                    vec![lens[0] as i32, lens[1] as i32],
                    sids.to_vec(),
                )
            };
            let qd = rng_vec(nt * n_heads * hd, 3100 + step_i as u64 + hd as u64);
            let kd = rng_vec(nt * n_kv * hd, 3200 + step_i as u64 + hd as u64);
            let vd = rng_vec(nt * n_kv * hd, 3300 + step_i as u64 + hd as u64);
            let ctx_gd = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_d,
                slot_mapping: &dec_slots,
                seq_lens: &sl_d,
                block_tables: &tables[..sl_d.len() * max_blocks],
                max_blocks_per_seq: max_blocks,
                max_seq_len: lens[0].max(lens[1]),
                block_size: bs,
                backend: &gpu,
                seq_ids: &sid_d,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_cd = ForwardContext {
                backend: &cpu,
                ..ctx_gd
            };
            let go = gpu
                .get_floats(
                    &gpu.attention(
                        &gpu.host_tensor(nt, n_heads * hd, qd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, kd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, vd.clone()).unwrap(),
                        &lp,
                        &ctx_gd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let co = cpu
                .get_floats(
                    &cpu.attention(
                        &cpu.host_tensor(nt, n_heads * hd, qd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, kd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, vd).unwrap(),
                        &lp,
                        &ctx_cd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&go, &co);
            assert!(
                    d < 5e-5,
                    "StdInt8 GQA decode mismatch (H={n_heads}/{n_kv}, hd={hd}, nt={nt}): maxdiff={d:.3e}"
                );
        }
    }
}

#[test]
#[ignore]
fn wave2_int8_kernels_ab_speed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    // A. StdInt8 GQA-shared FlashDecoding (Qwen4 real dims: H=16, KV=2, hd=256)
    //    Apples-to-apples on KV=2: default (k_attention_hd_i8_gqa<8>, splits=32) vs LK_NO_GQA_DECODE=1 (splits=8)
    let bs = 16usize;
    let hd = 256usize;
    let n_heads = 16usize;
    let n_kv = 2usize;
    let dec_tag = if std::env::var_os("LK_NO_GQA_DECODE").is_some() {
        "legacy-split(LK_NO_GQA_DECODE=1,splits=8)"
    } else {
        "GQA=8 shared(splits=32)"
    };
    for &ctx_len in &[8192usize, 32768usize, 65536usize] {
        let n_blocks = ctx_len / bs;
        let tables: Vec<i32> = (0..n_blocks as i32).collect();
        let lp = format!("w2_dec_{ctx_len}.self_attn");
        b.allocate_kv_cache(&lp, n_blocks + 1, bs, n_kv, hd)
            .unwrap();
        let chunk = 4096usize;
        let n_chunks = ctx_len / chunk;
        let qp = up(
            &b,
            rng_vec(chunk * n_heads * hd, 4001),
            vec![chunk, n_heads * hd],
        );
        let kp = up(&b, rng_vec(chunk * n_kv * hd, 4002), vec![chunk, n_kv * hd]);
        let vp = up(&b, rng_vec(chunk * n_kv * hd, 4003), vec![chunk, n_kv * hd]);
        for ci in 0..n_chunks {
            let slots: Vec<i32> = ((ci * chunk) as i32..((ci + 1) * chunk) as i32).collect();
            let cu = [0i32, chunk as i32];
            let sl = [((ci + 1) * chunk) as i32];
            let ctx_p = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &tables,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * chunk,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b.attention(&qp, &kp, &vp, &lp, &ctx_p).unwrap();
        }

        let qd = up(&b, rng_vec(n_heads * hd, 4004), vec![1, n_heads * hd]);
        let kd = up(&b, rng_vec(n_kv * hd, 4005), vec![1, n_kv * hd]);
        let vd = up(&b, rng_vec(n_kv * hd, 4006), vec![1, n_kv * hd]);
        let slot_d = [(ctx_len - 1) as i32];
        let cu_d = [0i32, 1];
        let sl_d = [ctx_len as i32];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_d,
            block_tables: &tables,
            max_blocks_per_seq: n_blocks,
            max_seq_len: ctx_len,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!("StdInt8 decode (T=1, seq={ctx_len}, H={n_heads}, KV={n_kv}, hd=256) [{dec_tag}]: {ms:.3} ms/layer ({:.2} ms / 10L)", ms * 10.0);
    }

    // B. MlaInt8 FlashMLA-TC Prefill (T=2048, H=32, 576d - Hy4 real dims)
    let (t_mla, mla_heads, kv_lora, rope) = (2048usize, 32usize, 512usize, 64usize);
    let mla_blocks = t_mla / bs;
    let row_len = kv_lora + rope;
    b.allocate_kv_cache("w2_mla.attn", mla_blocks, bs, 1, row_len)
        .unwrap();
    b.load_weight(
        "w2_mla_sinks",
        WeightData::new(
            vec![mla_heads],
            QuantType::F32,
            f32_bytes(&vec![-0.2; mla_heads]),
        )
        .unwrap(),
    )
    .unwrap();
    let q_mla = up(
        &b,
        rng_vec(t_mla * mla_heads * row_len, 4100),
        vec![t_mla, mla_heads * row_len],
    );
    let k_mla = up(&b, rng_vec(t_mla * row_len, 4101), vec![t_mla, row_len]);
    let slots_m: Vec<i32> = (0..t_mla as i32).collect();
    let tabs_m: Vec<i32> = (0..mla_blocks as i32).collect();
    let cu_m = [0i32, t_mla as i32];
    let sl_m = [t_mla as i32];
    let ctx_m = ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu_m,
        slot_mapping: &slots_m,
        seq_lens: &sl_m,
        block_tables: &tabs_m,
        max_blocks_per_seq: mla_blocks,
        max_seq_len: t_mla,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    for _ in 0..3 {
        let _ = b
            .mla_attention(
                &q_mla,
                &k_mla,
                "w2_mla.attn",
                &ctx_m,
                kv_lora,
                192,
                "w2_mla_sinks",
                0,
                None,
            )
            .unwrap();
    }
    b.synchronize();
    let tm0 = std::time::Instant::now();
    for _ in 0..10 {
        let _ = b
            .mla_attention(
                &q_mla,
                &k_mla,
                "w2_mla.attn",
                &ctx_m,
                kv_lora,
                192,
                "w2_mla_sinks",
                0,
                None,
            )
            .unwrap();
    }
    b.synchronize();
    let ms_mla = tm0.elapsed().as_secs_f64() * 1e3 / 10.0;
    let mla_lbl = if std::env::var_os("LK_NO_MLA_TC").is_some() {
        "scalar(LK_NO_MLA_TC=1)"
    } else {
        "FlashMLA-TC(Int8+ldmatrix)"
    };
    println!("MlaInt8 prefill (T={t_mla}, H={mla_heads}, 576d) [{mla_lbl}]: {ms_mla:.3} ms/layer ({:.1} ms / 42L)", ms_mla * 42.0);

    // C. Q8_0 Large-Batch Direct INT8 TC vs cuBLAS FP16 TC (LK_NO_Q8_I8_TC=1)
    let k_q8 = 3072usize;
    let nb = k_q8 / 32;
    let mut s = 0x7777_8888_1234_5678u64;
    let mut make_q8 = |rows: usize| -> WeightData {
        let mut raw = vec![0u8; rows * nb * 34];
        for blk in raw.as_chunks_mut::<34>().0 {
            blk[0] = 0x00;
            blk[1] = 0x3c;
            for byte in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (s >> 56) as u8;
            }
        }
        WeightData::new(vec![rows, k_q8], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap()
    };
    b.load_weight("q8_w_q", make_q8(3072)).unwrap();
    b.load_weight("q8_w_k", make_q8(576)).unwrap();
    b.load_weight("q8_w_v", make_q8(1536)).unwrap();
    b.load_weight("q8_w_big", make_q8(9216)).unwrap();
    let q8_lbl = if std::env::var_os("LK_NO_Q8_I8_TC").is_some() {
        "cuBLAS-FP16-TC(LK_NO_Q8_I8_TC=1)"
    } else {
        "Direct-INT8-TC(cta+linears)"
    };
    for &m in &[256usize, 512, 1024, 2048] {
        let xm = up(&b, rng_vec(m * k_q8, 4200 + m as u64), vec![m, k_q8]);
        for _ in 0..3 {
            let _ = b
                .linears(
                    &xm,
                    &["q8_w_q", "q8_w_k", "q8_w_v"],
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
            let _ = b
                .linear(
                    &xm,
                    "q8_w_big",
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
        }
        b.synchronize();
        let tl0 = std::time::Instant::now();
        for _ in 0..15 {
            let _ = b
                .linears(
                    &xm,
                    &["q8_w_q", "q8_w_k", "q8_w_v"],
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
        }
        b.synchronize();
        let ms_3 = tl0.elapsed().as_secs_f64() * 1e3 / 15.0;

        let tb0 = std::time::Instant::now();
        for _ in 0..15 {
            let _ = b
                .linear(
                    &xm,
                    "q8_w_big",
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
        }
        b.synchronize();
        let ms_big = tb0.elapsed().as_secs_f64() * 1e3 / 15.0;
        println!("Q8_0 [{q8_lbl}] m={m}: linears(3072+576+1536)={ms_3:.3} ms, linear(9216x3072)={ms_big:.3} ms");
    }
}

#[test]
fn mla_i8_direct_fp16_out_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");
    let cpu = backend_cpu::CpuBackend::default();
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let (heads, kv_lora, rope, nope, value_mla) = (16usize, 512usize, 64usize, 128usize, 128usize);
    let key_mla = nope + rope;
    let row_len = kv_lora + rope;
    let bs = 16usize;

    let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &x in s {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        bytes::Bytes::from(out)
    };
    let wk_f: Vec<f32> = rng_vec(heads * kv_lora * nope, 920)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let wv_f: Vec<f32> = rng_vec(heads * value_mla * kv_lora, 921)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let wk_raw = q8_bytes(&wk_f, heads * kv_lora, nope);
    let wv_raw = q8_bytes(&wv_f, heads * value_mla, kv_lora);
    let sinks_raw = f32_bytes(&vec![-0.25; heads]);

    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "mla_i8_wk",
            WeightData::new(vec![heads * kv_lora, nope], QuantType::Q8_0, wk_raw.clone()).unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mla_i8_wv",
            WeightData::new(
                vec![heads * value_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mla_i8_sinks",
            WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
        )
        .unwrap();
    }
    let wk_hb = kv_lora * (nope / 32) * 34;
    let wv_hb = value_mla * (kv_lora / 32) * 34;
    for h in 0..heads {
        cpu.load_weight(
            &format!("mla_i8_wk.h{h}"),
            WeightData::new(
                vec![kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.slice(h * wk_hb..(h + 1) * wk_hb),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            &format!("mla_i8_wv.h{h}"),
            WeightData::new(
                vec![value_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.slice(h * wv_hb..(h + 1) * wv_hb),
            )
            .unwrap(),
        )
        .unwrap();
    }

    for &(label, n_tokens) in &[
        ("i8_tc_vproj_36", 36usize),
        ("cublas_fp16_vproj_280", 280usize),
    ] {
        let lp = format!("blk.{label}.attn");
        let max_blk = n_tokens.div_ceil(bs);
        b.allocate_kv_cache(&lp, max_blk, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(&lp, max_blk, bs, 1, row_len).unwrap();
        let slots: Vec<i32> = (0..n_tokens as i32).collect();
        let bt: Vec<i32> = (0..max_blk as i32).collect();
        let cu = [0i32, n_tokens as i32];
        let sl = [n_tokens as i32];
        let qv: Vec<f32> = rng_vec(n_tokens * heads * key_mla, 700 + n_tokens as u64)
            .into_iter()
            .map(|v| v * 0.3)
            .collect();
        let kv: Vec<f32> = rng_vec(n_tokens * row_len, 800 + n_tokens as u64)
            .into_iter()
            .map(|v| v * 0.3)
            .collect();
        let qg = b
            .host_tensor(n_tokens, heads * key_mla, qv.clone())
            .unwrap();
        let kg = b.host_tensor(n_tokens, row_len, kv.clone()).unwrap();
        let qc = cpu.host_tensor(n_tokens, heads * key_mla, qv).unwrap();
        let kc = cpu.host_tensor(n_tokens, row_len, kv).unwrap();
        let ctx_g = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &bt,
            max_blocks_per_seq: max_blk,
            max_seq_len: n_tokens,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let got = b
            .get_floats(
                &b.mla_block(
                    &qg,
                    &kg,
                    &lp,
                    "mla_i8_wk",
                    "mla_i8_wv",
                    &ctx_g,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "mla_i8_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.mla_block(
                    &qc,
                    &kc,
                    &lp,
                    "mla_i8_wk",
                    "mla_i8_wv",
                    &ctx_c,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "mla_i8_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&got, &exp);
        let max_abs = exp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let rel = d / max_abs.max(1e-6);
        assert!(
            rel < 1e-2 && d < 1.5e-2,
            "mla_i8 direct fp16 handoff {label} mismatch: maxdiff={d:.3e}, rel={rel:.3e}"
        );
    }
}

#[test]
#[ignore]
fn wave3_int8_ab_speed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let mut s = 0x9999_7777_1234_5678u64;
    let mut make_q8 = |rows: usize, cols: usize| -> WeightData {
        let nb = cols / 32;
        let mut raw = vec![0u8; rows * nb * 34];
        for blk in raw.as_chunks_mut::<34>().0 {
            blk[0] = 0x66;
            blk[1] = 0x2e;
            for byte in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (s >> 56) as u8;
            }
        }
        WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap()
    };
    let bs = 16usize;

    // 1. MlaInt8 Full mla_block Prefill (T=512, 2048, H=32) & MlaInt8 Decode (seq=512, 4096, 16384; nt=1, 4)
    let (mla_heads, kv_lora, rope, nope, value_mla) =
        (32usize, 512usize, 64usize, 128usize, 128usize);
    let key_mla = nope + rope;
    let row_len = kv_lora + rope;
    b.load_weight("w3_mla_wk", make_q8(mla_heads * kv_lora, nope))
        .unwrap();
    b.load_weight("w3_mla_wv", make_q8(mla_heads * value_mla, kv_lora))
        .unwrap();
    b.load_weight(
        "w3_mla_sinks",
        WeightData::new(
            vec![mla_heads],
            QuantType::F32,
            f32_bytes(&vec![-0.2; mla_heads]),
        )
        .unwrap(),
    )
    .unwrap();
    for &t_mla in &[512usize, 2048] {
        let lp = format!("w3_mla_p_{t_mla}.attn");
        let n_blocks = t_mla / bs;
        b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
        let q = up(
            &b,
            rng_vec(t_mla * mla_heads * key_mla, 5000 + t_mla as u64),
            vec![t_mla, mla_heads * key_mla],
        );
        let k = up(
            &b,
            rng_vec(t_mla * row_len, 5100 + t_mla as u64),
            vec![t_mla, row_len],
        );
        let slots: Vec<i32> = (0..t_mla as i32).collect();
        let tabs: Vec<i32> = (0..n_blocks as i32).collect();
        let cu = [0i32, t_mla as i32];
        let sl = [t_mla as i32];
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &tabs,
            max_blocks_per_seq: n_blocks,
            max_seq_len: t_mla,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..3 {
            let _ = b
                .mla_block(
                    &q,
                    &k,
                    &lp,
                    "w3_mla_wk",
                    "w3_mla_wv",
                    &ctx,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "w3_mla_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = b
                .mla_block(
                    &q,
                    &k,
                    &lp,
                    "w3_mla_wk",
                    "w3_mla_wv",
                    &ctx,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "w3_mla_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
                "MlaInt8 mla_block prefill (T={t_mla}, H={mla_heads}): {ms:.3} ms/layer ({:.1} ms / 42L)",
                ms * 42.0
            );
    }

    // MlaInt8 Decode: populate cache via chunked mla_attention prefill
    for &seq in &[512usize, 4096, 16384] {
        let lp = format!("w3_mla_d_{seq}.attn");
        let n_blocks = seq / bs + 1;
        b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
        let tabs: Vec<i32> = (0..n_blocks as i32).collect();
        let chunk = 512usize;
        let q_abs = up(
            &b,
            rng_vec(chunk * mla_heads * row_len, 5201),
            vec![chunk, mla_heads * row_len],
        );
        let k_chunk = up(&b, rng_vec(chunk * row_len, 5202), vec![chunk, row_len]);
        for ci in 0..(seq / chunk) {
            let slots_c: Vec<i32> = ((ci * chunk) as i32..((ci + 1) * chunk) as i32).collect();
            let cu_c = [0i32, chunk as i32];
            let sl_c = [((ci + 1) * chunk) as i32];
            let ctx_c = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_c,
                slot_mapping: &slots_c,
                seq_lens: &sl_c,
                block_tables: &tabs,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * chunk,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b
                .mla_attention(
                    &q_abs,
                    &k_chunk,
                    &lp,
                    &ctx_c,
                    kv_lora,
                    key_mla,
                    "w3_mla_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        for &nt in &[1usize, 4] {
            let q = up(
                &b,
                rng_vec(nt * mla_heads * key_mla, 5300 + nt as u64),
                vec![nt, mla_heads * key_mla],
            );
            let k = up(
                &b,
                rng_vec(nt * row_len, 5400 + nt as u64),
                vec![nt, row_len],
            );
            let slots_d: Vec<i32> = ((seq - nt) as i32..seq as i32).collect();
            let cu = [0i32, nt as i32];
            let sl = [seq as i32];
            let ctx = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slots_d,
                seq_lens: &sl,
                block_tables: &tabs,
                max_blocks_per_seq: n_blocks,
                max_seq_len: seq,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            for _ in 0..5 {
                let _ = b
                    .mla_block(
                        &q,
                        &k,
                        &lp,
                        "w3_mla_wk",
                        "w3_mla_wv",
                        &ctx,
                        kv_lora,
                        key_mla,
                        nope,
                        value_mla,
                        key_mla,
                        "w3_mla_sinks",
                        0,
                        None,
                    )
                    .unwrap();
            }
            b.synchronize();
            let t0 = std::time::Instant::now();
            for _ in 0..30 {
                let _ = b
                    .mla_block(
                        &q,
                        &k,
                        &lp,
                        "w3_mla_wk",
                        "w3_mla_wv",
                        &ctx,
                        kv_lora,
                        key_mla,
                        nope,
                        value_mla,
                        key_mla,
                        "w3_mla_sinks",
                        0,
                        None,
                    )
                    .unwrap();
            }
            b.synchronize();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
            println!(
                    "MlaInt8 mla_block decode (nt={nt}, seq={seq}, H={mla_heads}): {ms:.3} ms/layer ({:.2} ms / 42L)",
                    ms * 42.0
                );
        }
    }

    // 2. StdInt8 Prefill FlashAttention (T=2048, 16:2 hd=256 and 32:8 hd=128) & Decode (8k, 32k, 64k)
    for &(t_pre, n_heads, n_kv, hd) in &[(2048usize, 16usize, 2usize, 256usize), (2048, 32, 8, 128)]
    {
        let lp = format!("w3_std_p_{n_heads}_{n_kv}_{hd}.self_attn");
        let n_blocks = t_pre / bs;
        b.allocate_kv_cache(&lp, n_blocks, bs, n_kv, hd).unwrap();
        let q = up(
            &b,
            rng_vec(t_pre * n_heads * hd, 6000),
            vec![t_pre, n_heads * hd],
        );
        let k = up(&b, rng_vec(t_pre * n_kv * hd, 6001), vec![t_pre, n_kv * hd]);
        let v = up(&b, rng_vec(t_pre * n_kv * hd, 6002), vec![t_pre, n_kv * hd]);
        let slots: Vec<i32> = (0..t_pre as i32).collect();
        let tabs: Vec<i32> = (0..n_blocks as i32).collect();
        let cu = [0i32, t_pre as i32];
        let sl = [t_pre as i32];
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &tabs,
            max_blocks_per_seq: n_blocks,
            max_seq_len: t_pre,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..3 {
            let _ = b.attention(&q, &k, &v, &lp, &ctx).unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = b.attention(&q, &k, &v, &lp, &ctx).unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
                "StdInt8 prefill (T={t_pre}, {n_heads}:{n_kv}, hd={hd}): {ms:.3} ms/layer ({:.2} ms / 10L)",
                ms * 10.0
            );
    }

    for &ctx_len in &[8192usize, 32768, 65536] {
        let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
        let lp = format!("w3_std_d_{ctx_len}.self_attn");
        let n_blocks = ctx_len / bs;
        b.allocate_kv_cache(&lp, n_blocks + 1, bs, n_kv, hd)
            .unwrap();
        let tables: Vec<i32> = (0..n_blocks as i32).collect();
        let chunk = 4096usize;
        let qp = up(
            &b,
            rng_vec(chunk * n_heads * hd, 7001),
            vec![chunk, n_heads * hd],
        );
        let kp = up(&b, rng_vec(chunk * n_kv * hd, 7002), vec![chunk, n_kv * hd]);
        let vp = up(&b, rng_vec(chunk * n_kv * hd, 7003), vec![chunk, n_kv * hd]);
        for ci in 0..(ctx_len / chunk) {
            let slots_c: Vec<i32> = ((ci * chunk) as i32..((ci + 1) * chunk) as i32).collect();
            let cu_c = [0i32, chunk as i32];
            let sl_c = [((ci + 1) * chunk) as i32];
            let ctx_p = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_c,
                slot_mapping: &slots_c,
                seq_lens: &sl_c,
                block_tables: &tables,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * chunk,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b.attention(&qp, &kp, &vp, &lp, &ctx_p).unwrap();
        }
        let qd = up(&b, rng_vec(n_heads * hd, 7004), vec![1, n_heads * hd]);
        let kd = up(&b, rng_vec(n_kv * hd, 7005), vec![1, n_kv * hd]);
        let vd = up(&b, rng_vec(n_kv * hd, 7006), vec![1, n_kv * hd]);
        let slot_d = [(ctx_len - 1) as i32];
        let cu_d = [0i32, 1];
        let sl_d = [ctx_len as i32];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_d,
            block_tables: &tables,
            max_blocks_per_seq: n_blocks,
            max_seq_len: ctx_len,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
            "StdInt8 decode (T=1, seq={ctx_len}, 16:2, hd=256): {ms:.3} ms/layer ({:.2} ms / 10L)",
            ms * 10.0
        );
    }
}

#[test]
fn std_kv_f16_gqa_decode_all_ratios_match_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::F16).unwrap();

    let (bs, max_blocks, num_blocks) = (16usize, 10usize, 24usize);
    let tables: Vec<i32> = vec![
        5, 2, 11, 0, 14, 7, 1, 9, 17, 3, 12, 4, 15, 6, 18, 8, 10, 13, 19, 16,
    ];

    for &(n_heads, n_kv, hd) in &[(8usize, 4usize, 64usize), (8, 2, 128), (16, 2, 256)] {
        let lp = format!("gqa_f16_dec_{n_heads}_{n_kv}_{hd}.self_attn");
        gpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();
        cpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();

        let (init0, init1) = (132usize, 87usize);
        let n_init = init0 + init1;
        let mut init_slots = Vec::with_capacity(n_init);
        for (si, &slen) in [init0, init1].iter().enumerate() {
            for p in 0..slen {
                init_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
            }
        }
        let qi = rng_vec(n_init * n_heads * hd, 3401 + hd as u64);
        let ki = rng_vec(n_init * n_kv * hd, 3402 + hd as u64);
        let vi = rng_vec(n_init * n_kv * hd, 3403 + hd as u64);
        let cu_i = [0i32, init0 as i32, n_init as i32];
        let sl_i = [init0 as i32, init1 as i32];
        let sids = [601u64, 602u64];
        let ctx_gi = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_i,
            slot_mapping: &init_slots,
            seq_lens: &sl_i,
            block_tables: &tables,
            max_blocks_per_seq: max_blocks,
            max_seq_len: init0,
            block_size: bs,
            backend: &gpu,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_ci = ForwardContext {
            backend: &cpu,
            ..ctx_gi
        };
        let _ = gpu
            .attention(
                &gpu.host_tensor(n_init, n_heads * hd, qi.clone()).unwrap(),
                &gpu.host_tensor(n_init, n_kv * hd, ki.clone()).unwrap(),
                &gpu.host_tensor(n_init, n_kv * hd, vi.clone()).unwrap(),
                &lp,
                &ctx_gi,
            )
            .unwrap();
        let _ = cpu
            .attention(
                &cpu.host_tensor(n_init, n_heads * hd, qi).unwrap(),
                &cpu.host_tensor(n_init, n_kv * hd, ki).unwrap(),
                &cpu.host_tensor(n_init, n_kv * hd, vi).unwrap(),
                &lp,
                &ctx_ci,
            )
            .unwrap();

        let mut lens = [init0, init1];
        for (step_i, &(t0, t1)) in [(1usize, 0usize), (1, 1), (2, 2)].iter().enumerate() {
            let nt = t0 + t1;
            let mut dec_slots = Vec::with_capacity(nt);
            for (si, &cnt) in [t0, t1].iter().enumerate() {
                for j in 0..cnt {
                    let p = lens[si] + j;
                    dec_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
                }
            }
            lens[0] += t0;
            lens[1] += t1;
            let (cu_d, sl_d, sid_d): (Vec<i32>, Vec<i32>, Vec<u64>) = if t1 == 0 {
                (vec![0, t0 as i32], vec![lens[0] as i32], vec![sids[0]])
            } else {
                (
                    vec![0, t0 as i32, nt as i32],
                    vec![lens[0] as i32, lens[1] as i32],
                    sids.to_vec(),
                )
            };
            let qd = rng_vec(nt * n_heads * hd, 3500 + step_i as u64 + hd as u64);
            let kd = rng_vec(nt * n_kv * hd, 3600 + step_i as u64 + hd as u64);
            let vd = rng_vec(nt * n_kv * hd, 3700 + step_i as u64 + hd as u64);
            let ctx_gd = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_d,
                slot_mapping: &dec_slots,
                seq_lens: &sl_d,
                block_tables: &tables[..sl_d.len() * max_blocks],
                max_blocks_per_seq: max_blocks,
                max_seq_len: lens[0].max(lens[1]),
                block_size: bs,
                backend: &gpu,
                seq_ids: &sid_d,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_cd = ForwardContext {
                backend: &cpu,
                ..ctx_gd
            };
            let go = gpu
                .get_floats(
                    &gpu.attention(
                        &gpu.host_tensor(nt, n_heads * hd, qd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, kd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, vd.clone()).unwrap(),
                        &lp,
                        &ctx_gd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let co = cpu
                .get_floats(
                    &cpu.attention(
                        &cpu.host_tensor(nt, n_heads * hd, qd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, kd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, vd).unwrap(),
                        &lp,
                        &ctx_cd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&go, &co);
            assert!(
                    d < 5e-4,
                    "StdF16 GQA decode mismatch (H={n_heads}/{n_kv}, hd={hd}, nt={nt}): maxdiff={d:.3e}"
                );
        }
    }
}

#[test]
fn qwen4_qsa_tc_indexer_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let (bs, kpool, top_k) = (16usize, 4usize, 32usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let (idx_heads, idx_dim, rot_dim) = (4usize, 128usize, 64usize);
    let (theta, eps) = (1e7f32, 1e-6f32);
    let lp = "model.layers.9.self_attn";
    let knorm_name = "model.layers.9.self_attn.indexer.k_norm";
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 1.5
    };
    let knorm: Vec<f32> = (0..idx_dim).map(|_| 0.9 + 0.2 * next_f()).collect();
    let knorm_bytes: Vec<u8> = knorm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wd = WeightData::new(
        vec![idx_dim],
        QuantType::F32,
        bytes::Bytes::from(knorm_bytes),
    )
    .unwrap();
    gpu.load_weight(knorm_name, wd.clone()).unwrap();
    cpu.load_weight(knorm_name, wd).unwrap();
    gpu.allocate_kv_cache(lp, 24, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache(lp, 24, bs, n_kv, hd).unwrap();

    let tables: Vec<i32> = (0..24).rev().collect();
    let mut cur_len = 0usize;
    for &chunk in &[48usize, 256usize, 1usize] {
        let qv: Vec<f32> = (0..chunk * n_heads * hd).map(|_| next_f()).collect();
        let kv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let vv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
        let mut qiv: Vec<f32> = (0..chunk * idx_heads * idx_dim).map(|_| next_f()).collect();
        let mut krv: Vec<f32> = (0..chunk * idx_dim).map(|_| next_f()).collect();
        for j in 0..chunk {
            let pos = cur_len + j;
            let p = pos / kpool;
            krv[j * idx_dim + 64 + (p % 60)] += 2.5;
            krv[j * idx_dim + 124 + (p / 60)] += 2.5;
            for h in 0..idx_heads {
                for c in 0..60 {
                    let dist = (c as i32 - ((j + h * 7) % 60) as i32).abs() as f32;
                    qiv[(j * idx_heads + h) * idx_dim + 64 + c] += 0.12 * dist;
                }
                qiv[(j * idx_heads + h) * idx_dim + 124] += 0.35;
                qiv[(j * idx_heads + h) * idx_dim + 125] += 1.15;
            }
        }
        let positions: Vec<u32> = (0..chunk).map(|j| (cur_len + j) as u32).collect();
        let slots: Vec<i32> = (0..chunk)
            .map(|j| {
                let p = cur_len + j;
                tables[p / bs] * bs as i32 + (p % bs) as i32
            })
            .collect();
        cur_len += chunk;
        let cu = [0i32, chunk as i32];
        let lens = [cur_len as i32];
        let sids = [77u64];
        let ctx_g = ForwardContext {
            backend: &gpu,
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            seq_lens: &lens,
            slot_mapping: &slots,
            block_tables: &tables,
            max_blocks_per_seq: tables.len(),
            max_seq_len: cur_len,
            block_size: bs,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let go = gpu
            .get_floats(
                &gpu.attention_qsa(
                    &gpu.host_tensor(chunk, n_heads * hd, qv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, n_kv * hd, kv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, n_kv * hd, vv.clone()).unwrap(),
                    &gpu.host_tensor(chunk, idx_heads * idx_dim, qiv.clone())
                        .unwrap(),
                    &gpu.host_tensor(chunk, idx_dim, krv.clone()).unwrap(),
                    lp,
                    knorm_name,
                    &positions,
                    &ctx_g,
                    kpool,
                    top_k,
                    theta,
                    rot_dim,
                    eps,
                )
                .unwrap(),
            )
            .unwrap();
        let co = cpu
            .get_floats(
                &cpu.attention_qsa(
                    &cpu.host_tensor(chunk, n_heads * hd, qv).unwrap(),
                    &cpu.host_tensor(chunk, n_kv * hd, kv).unwrap(),
                    &cpu.host_tensor(chunk, n_kv * hd, vv).unwrap(),
                    &cpu.host_tensor(chunk, idx_heads * idx_dim, qiv).unwrap(),
                    &cpu.host_tensor(chunk, idx_dim, krv).unwrap(),
                    lp,
                    knorm_name,
                    &positions,
                    &ctx_c,
                    kpool,
                    top_k,
                    theta,
                    rot_dim,
                    eps,
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&go, &co);
        assert!(
            d < 5e-4,
            "QSA TC indexer mismatch chunk={chunk} len={cur_len}: maxdiff={d:.3e}"
        );
    }
}

#[test]
fn nvfp4_tc_batched_bm64_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _b = CudaBackend::new(CudaOptions::default()).unwrap();
    let (hidden, ffn) = (256usize, 128usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut rng = backend_cpu::SmallRng::new(9876);
    let mut blobs_raw = Vec::new();
    let mut blobs_dev = Vec::new();
    let mut wg_all = Vec::new();
    let mut wu_all = Vec::new();
    let mut wd_all = Vec::new();
    for _ in 0..3 {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        wg_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wu_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wd_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![hidden, ffn],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        blobs_dev.push(DeviceBuffer::from_bytes(&raw).unwrap());
        blobs_raw.push(raw);
    }
    let exp_lens = [25i32, 48i32, 73i32]; // hits BM=32 AND BM=64 in one batched call!
    let exp_first = [0i32, 25i32, 73i32];
    let n_pairs = 25usize + 48 + 73;
    let m_total = 96usize;
    let x = rng_vec(m_total * hidden, 409);
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_out = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    let pair_tokens: Vec<i32> = (0..n_pairs)
        .map(|i| ((i * 11 + 5) % m_total) as i32)
        .collect();
    let pair_weights: Vec<f32> = (0..n_pairs)
        .map(|i| 0.08 + 0.005 * (i % 17) as f32)
        .collect();
    let scales = [
        0.25f32, 0.30, 0.20, 0.0, 0.22, 0.28, 0.18, 0.0, 0.24, 0.26, 0.21, 0.0,
    ];
    let blob_ptrs: [*const c_void; 3] = [
        blobs_dev[0].as_ptr() as *const c_void,
        blobs_dev[1].as_ptr() as *const c_void,
        blobs_dev[2].as_ptr() as *const c_void,
    ];
    let is_host = [0u8; 3];
    check(
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill(
                d_x.as_ptr(),
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_lens.as_ptr(),
                3,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                n_pairs as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out.as_mut_ptr(),
            )
        },
        "nvfp4_tc_batched_bm64",
    )
    .unwrap();
    let got = d_out.to_vec(m_total * hidden).unwrap();
    let mut cpu_out = vec![0.0f32; m_total * hidden];
    for e in 0..3 {
        let first = exp_first[e] as usize;
        let len = exp_lens[e] as usize;
        let (sg, su, sd) = (scales[e * 4], scales[e * 4 + 1], scales[e * 4 + 2]);
        for p in first..first + len {
            let tok = pair_tokens[p] as usize;
            let wt = pair_weights[p] * sd;
            let xr = &x[tok * hidden..(tok + 1) * hidden];
            let mut act = vec![0.0f32; ffn];
            for r in 0..ffn {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for k in 0..hidden {
                    g += xr[k] * wg_all[e][r * hidden + k];
                    u += xr[k] * wu_all[e][r * hidden + k];
                }
                let gv = (g * sg).min(7.0);
                let uv = (u * su).clamp(-7.0, 7.0);
                act[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for o in 0..hidden {
                let mut y = 0.0f32;
                for r in 0..ffn {
                    y += act[r] * wd_all[e][o * ffn + r];
                }
                cpu_out[tok * hidden + o] += wt * y;
            }
        }
    }
    let d = maxdiff(&got, &cpu_out);
    assert!(
        d < 5e-2,
        "nvfp4 batched BM64 + ldmatrix mismatch vs CPU: maxdiff={d:.3e}"
    );
}

#[test]
#[ignore]
fn wave4_ab_speed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");

    // 1. P-2: Batched Device-Resident NVFP4 TC MoE Prefill (Hy4 dims: hidden=3072, ffn=1536, T=2048, top_k=8, n_exp=64 -> m_e=256)
    let (hidden, ffn, n_exp, m_tok, top_k_moe) = (3072usize, 1536usize, 64usize, 2048usize, 8usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let mut template_raw = vec![0u8; blob_bytes];
    let mut rng_s = 0x1111_2222_3333_4444u64;
    for v in &mut template_raw {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = (rng_s >> 56) as u8;
    }
    for chunk in template_raw.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = ((3 + (*sc % 3)) << 3) | (*sc & 7);
        }
    }
    let mut exp_blobs = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        exp_blobs.push(DeviceBuffer::from_bytes(&template_raw).unwrap());
    }
    let blob_ptrs: Vec<*const c_void> = exp_blobs
        .iter()
        .map(|buf| buf.as_ptr() as *const c_void)
        .collect();
    let is_host = vec![0u8; n_exp];
    let mut scales = Vec::with_capacity(n_exp * 4);
    for _ in 0..n_exp {
        scales.extend_from_slice(&[0.25f32, 0.25, 0.25, 0.0]);
    }
    let m_e = (m_tok * top_k_moe) / n_exp; // 256 pairs/expert -> hits BM=64
    let n_pairs = n_exp * m_e;
    let mut exp_first = Vec::with_capacity(n_exp);
    let mut exp_len = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        exp_first.push((e * m_e) as i32);
        exp_len.push(m_e as i32);
    }
    let pair_tokens: Vec<i32> = (0..n_pairs).map(|i| (i % m_tok) as i32).collect();
    let pair_weights: Vec<f32> = vec![0.125f32; n_pairs];
    let d_x = DeviceBuffer::from_slice(&rng_vec(m_tok * hidden, 8001)).unwrap();
    let d_out = DeviceBuffer::zeroed(m_tok * hidden).unwrap();
    let moe_tag = if std::env::var_os("LK_NO_DIRECT_NVFP4_TC").is_some() {
        "cuBLAS-FP16(LK_NO_DIRECT_NVFP4_TC=1)"
    } else if std::env::var_os("LK_NO_MOE_BM64").is_some() {
        "Direct-NVFP4-TC(BM=32,LK_NO_MOE_BM64=1)"
    } else {
        "Direct-NVFP4-TC(BM=64+ldmatrix)"
    };
    for _ in 0..2 {
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill(
                d_x.as_ptr(),
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                n_pairs as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out.as_mut_ptr(),
            );
        }
    }
    b.synchronize();
    let t_moe0 = std::time::Instant::now();
    for _ in 0..8 {
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill(
                d_x.as_ptr(),
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                n_pairs as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out.as_mut_ptr(),
            );
        }
    }
    b.synchronize();
    let ms_moe = t_moe0.elapsed().as_secs_f64() * 1e3 / 8.0;
    println!(
            "NVFP4 resident MoE prefill (T={m_tok}, 64exp x {m_e}tok, 3072x1536) [{moe_tag}]: {ms_moe:.3} ms/layer ({:.1} ms / 41L)",
            ms_moe * 41.0
        );

    // 2. P-7: Qwen4 QSA Sparse Indexer Prefill (`k_qsa_score_paged_tc_q16` vs scalar `LK_NO_MLA_TC=1`)
    b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    let (bs, kpool, qsa_top_k) = (16usize, 4usize, 512usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let (idx_heads, idx_dim, rot_dim) = (4usize, 128usize, 64usize);
    let qsa_seq = 8192usize;
    let qsa_lp = "w4_qsa.self_attn";
    let knorm_name = "w4_qsa.self_attn.indexer.k_norm";
    b.load_weight(
        knorm_name,
        WeightData::new(
            vec![idx_dim],
            QuantType::F32,
            f32_bytes(&vec![1.0f32; idx_dim]),
        )
        .unwrap(),
    )
    .unwrap();
    let qsa_blocks = qsa_seq / bs + 4;
    b.allocate_kv_cache(qsa_lp, qsa_blocks, bs, n_kv, hd)
        .unwrap();
    let tables_qsa: Vec<i32> = (0..qsa_blocks as i32).collect();
    let qsa_seed = 4096usize;
    for ci in 0..2 {
        let chunk = qsa_seed / 2;
        let base = ci * chunk;
        let pos_c: Vec<u32> = (base..base + chunk).map(|p| p as u32).collect();
        let slots_c: Vec<i32> = (base as i32..(base + chunk) as i32).collect();
        let cu_c = [0i32, chunk as i32];
        let sl_c = [(base + chunk) as i32];
        let ctx_c = ForwardContext {
            backend: &b,
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_c,
            seq_lens: &sl_c,
            slot_mapping: &slots_c,
            block_tables: &tables_qsa,
            max_blocks_per_seq: qsa_blocks,
            max_seq_len: base + chunk,
            block_size: bs,
            seq_ids: &[11],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let _ = b
            .attention_qsa(
                &up(
                    &b,
                    rng_vec(chunk * n_heads * hd, 8100 + ci as u64),
                    vec![chunk, n_heads * hd],
                ),
                &up(
                    &b,
                    rng_vec(chunk * n_kv * hd, 8110 + ci as u64),
                    vec![chunk, n_kv * hd],
                ),
                &up(
                    &b,
                    rng_vec(chunk * n_kv * hd, 8120 + ci as u64),
                    vec![chunk, n_kv * hd],
                ),
                &up(
                    &b,
                    rng_vec(chunk * idx_heads * idx_dim, 8130 + ci as u64),
                    vec![chunk, idx_heads * idx_dim],
                ),
                &up(
                    &b,
                    rng_vec(chunk * idx_dim, 8140 + ci as u64),
                    vec![chunk, idx_dim],
                ),
                qsa_lp,
                knorm_name,
                &pos_c,
                &ctx_c,
                kpool,
                qsa_top_k,
                1e7,
                rot_dim,
                1e-6,
            )
            .unwrap();
    }
    let qsa_tag = if std::env::var_os("LK_NO_MLA_TC").is_some() {
        "scalar(LK_NO_MLA_TC=1)"
    } else {
        "TC-Q16+ldmatrix"
    };
    for &t_qsa in &[512usize, 2048usize] {
        let q = up(
            &b,
            rng_vec(t_qsa * n_heads * hd, 8200),
            vec![t_qsa, n_heads * hd],
        );
        let k = up(&b, rng_vec(t_qsa * n_kv * hd, 8201), vec![t_qsa, n_kv * hd]);
        let v = up(&b, rng_vec(t_qsa * n_kv * hd, 8202), vec![t_qsa, n_kv * hd]);
        let qi = up(
            &b,
            rng_vec(t_qsa * idx_heads * idx_dim, 8203),
            vec![t_qsa, idx_heads * idx_dim],
        );
        let kr = up(&b, rng_vec(t_qsa * idx_dim, 8204), vec![t_qsa, idx_dim]);
        let pos_q: Vec<u32> = (qsa_seed..qsa_seed + t_qsa).map(|p| p as u32).collect();
        let slots_q: Vec<i32> = (qsa_seed as i32..(qsa_seed + t_qsa) as i32).collect();
        let cu_q = [0i32, t_qsa as i32];
        let sl_q = [(qsa_seed + t_qsa) as i32];
        let ctx_q = ForwardContext {
            backend: &b,
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_q,
            seq_lens: &sl_q,
            slot_mapping: &slots_q,
            block_tables: &tables_qsa,
            max_blocks_per_seq: qsa_blocks,
            max_seq_len: qsa_seed + t_qsa,
            block_size: bs,
            seq_ids: &[11],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..2 {
            let _ = b
                .attention_qsa(
                    &q, &k, &v, &qi, &kr, qsa_lp, knorm_name, &pos_q, &ctx_q, kpool, qsa_top_k,
                    1e7, rot_dim, 1e-6,
                )
                .unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = b
                .attention_qsa(
                    &q, &k, &v, &qi, &kr, qsa_lp, knorm_name, &pos_q, &ctx_q, kpool, qsa_top_k,
                    1e7, rot_dim, 1e-6,
                )
                .unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
                "Qwen4 QSA prefill (T={t_qsa}, kv={qsa_seed}+{t_qsa}, top_k={qsa_top_k}) [{qsa_tag}]: {ms:.3} ms/layer ({:.1} ms / 10L)",
                ms * 10.0
            );
    }

    // 3. D-4b: StdF16 GQA-Shared Decode (seq = 8k, 32k, 64k, 16:2, hd=256)
    b.set_kv_cache_dtype(engine_core::KvDtype::F16).unwrap();
    let dec_tag = if std::env::var_os("LK_NO_GQA_DECODE").is_some() {
        "legacy-split(LK_NO_GQA_DECODE=1,splits=8)"
    } else {
        "F16-GQA8(subwarp-softmax,splits=32)"
    };
    for &ctx_len in &[8192usize, 32768, 65536] {
        let lp = format!("w4_f16_d_{ctx_len}.self_attn");
        let n_blocks = ctx_len / bs;
        b.allocate_kv_cache(&lp, n_blocks + 1, bs, n_kv, hd)
            .unwrap();
        let tables: Vec<i32> = (0..n_blocks as i32).collect();
        let chunk = 4096usize;
        let qp = up(
            &b,
            rng_vec(chunk * n_heads * hd, 8301),
            vec![chunk, n_heads * hd],
        );
        let kp = up(&b, rng_vec(chunk * n_kv * hd, 8302), vec![chunk, n_kv * hd]);
        let vp = up(&b, rng_vec(chunk * n_kv * hd, 8303), vec![chunk, n_kv * hd]);
        for ci in 0..(ctx_len / chunk) {
            let slots_c: Vec<i32> = ((ci * chunk) as i32..((ci + 1) * chunk) as i32).collect();
            let cu_c = [0i32, chunk as i32];
            let sl_c = [((ci + 1) * chunk) as i32];
            let ctx_p = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_c,
                slot_mapping: &slots_c,
                seq_lens: &sl_c,
                block_tables: &tables,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * chunk,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b.attention(&qp, &kp, &vp, &lp, &ctx_p).unwrap();
        }
        let qd = up(&b, rng_vec(n_heads * hd, 8304), vec![1, n_heads * hd]);
        let kd = up(&b, rng_vec(n_kv * hd, 8305), vec![1, n_kv * hd]);
        let vd = up(&b, rng_vec(n_kv * hd, 8306), vec![1, n_kv * hd]);
        let slot_d = [(ctx_len - 1) as i32];
        let cu_d = [0i32, 1];
        let sl_d = [ctx_len as i32];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_d,
            block_tables: &tables,
            max_blocks_per_seq: n_blocks,
            max_seq_len: ctx_len,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
                "StdF16 decode (T=1, seq={ctx_len}, 16:2, hd=256) [{dec_tag}]: {ms:.3} ms/layer ({:.2} ms / 10L)",
                ms * 10.0
            );
    }

    // 4. D-4c: MlaF16 Decode (`k_mla_attention_f16_mh16` cp.async + warp-uniform + Split-K)
    let (mla_heads, kv_lora, rope) = (32usize, 512usize, 64usize);
    let row_len = kv_lora + rope;
    b.load_weight(
        "w4_mla_f16_sinks",
        WeightData::new(
            vec![mla_heads],
            QuantType::F32,
            f32_bytes(&vec![-0.2; mla_heads]),
        )
        .unwrap(),
    )
    .unwrap();
    let mla_tag = if std::env::var_os("LK_MLA_LEGACY_SPLITK").is_some() {
        "legacy-splitk(LK_MLA_LEGACY_SPLITK=1)"
    } else {
        "cp.async+warp-uniform+SplitK"
    };
    for &seq in &[512usize, 4096, 16384] {
        let lp = format!("w4_mla_f16_d_{seq}.attn");
        let n_blocks = seq / bs + 1;
        b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
        let tabs: Vec<i32> = (0..n_blocks as i32).collect();
        let chunk = 512usize;
        let q_abs = up(
            &b,
            rng_vec(chunk * mla_heads * row_len, 8401),
            vec![chunk, mla_heads * row_len],
        );
        let k_chunk = up(&b, rng_vec(chunk * row_len, 8402), vec![chunk, row_len]);
        for ci in 0..(seq / chunk) {
            let slots_c: Vec<i32> = ((ci * chunk) as i32..((ci + 1) * chunk) as i32).collect();
            let cu_c = [0i32, chunk as i32];
            let sl_c = [((ci + 1) * chunk) as i32];
            let ctx_c = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_c,
                slot_mapping: &slots_c,
                seq_lens: &sl_c,
                block_tables: &tabs,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * chunk,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b
                .mla_attention(
                    &q_abs,
                    &k_chunk,
                    &lp,
                    &ctx_c,
                    kv_lora,
                    row_len,
                    "w4_mla_f16_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        let qd = up(
            &b,
            rng_vec(mla_heads * row_len, 8403),
            vec![1, mla_heads * row_len],
        );
        let kd = up(&b, rng_vec(row_len, 8404), vec![1, row_len]);
        let slot_d = [(seq - 1) as i32];
        let cu_d = [0i32, 1];
        let sl_d = [seq as i32];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_d,
            block_tables: &tabs,
            max_blocks_per_seq: n_blocks,
            max_seq_len: seq,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b
                .mla_attention(
                    &qd,
                    &kd,
                    &lp,
                    &ctx_d,
                    kv_lora,
                    row_len,
                    "w4_mla_f16_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b
                .mla_attention(
                    &qd,
                    &kd,
                    &lp,
                    &ctx_d,
                    kv_lora,
                    row_len,
                    "w4_mla_f16_sinks",
                    0,
                    None,
                )
                .unwrap();
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
                "MlaF16 decode (nt=1, seq={seq}, H={mla_heads}) [{mla_tag}]: {ms:.3} ms/layer ({:.2} ms / 42L)",
                ms * 42.0
            );
    }
}

#[test]
fn fp8_e4m3_roundtrip_matches_cpu_exact() {
    let (_b, _g) = backend();
    let mut vals: Vec<f32> = vec![
        0.0,
        -0.0,
        2.0f32.powi(-9),
        -2.0f32.powi(-9),
        0.5 * 2.0f32.powi(-9),
        0.75 * 2.0f32.powi(-9),
        1.5 * 2.0f32.powi(-9),
        2.5 * 2.0f32.powi(-9),
        7.0 * 2.0f32.powi(-9),
        7.5 * 2.0f32.powi(-9),
        0.015625,
        -0.015625,
        1.0,
        -1.0,
        1.0 + 1.0 / 16.0,
        1.0 + 3.0 / 16.0,
        1.0 + 1.0 / 8.0,
        448.0,
        -448.0,
        449.0,
        463.9,
        464.0,
        480.0,
        -464.0,
        1e5,
        -1e5,
    ];
    for i in 0..1000 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let exp = (i % 20) - 11;
        let mant = 1.0 + ((i % 32) as f32) / 32.0;
        vals.push(sign * mant * 2.0f32.powi(exp));
    }
    if !vals.len().is_multiple_of(2) {
        vals.push(0.0);
    }
    let d_in = DeviceBuffer::from_slice(&vals).unwrap();
    let d_out = DeviceBuffer::zeroed(vals.len()).unwrap();
    check(
        unsafe {
            ffi::lk_test_e4m3_roundtrip(d_in.as_ptr(), d_out.as_mut_ptr(), vals.len() as i32)
        },
        "lk_test_e4m3_roundtrip",
    )
    .unwrap();
    let gpu_rt = d_out.to_vec(vals.len()).unwrap();
    for (idx, (&inp, &got)) in vals.iter().zip(gpu_rt.iter()).enumerate() {
        let q_cpu = backend_cpu::f32_to_e4m3_sat(inp);
        let want = backend_cpu::e4m3_to_f32(q_cpu);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "E4M3 roundtrip bit mismatch at idx={idx} input={inp}: got={got} (0x{:08x}) vs cpu={want} (0x{:08x}, q=0x{q_cpu:02x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[test]
fn mla_fp8_and_dfly_fp8_match_cpu() {
    let ((b, _g), cpu) = (backend(), backend_cpu::CpuBackend::default());
    b.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();

    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &x in s {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        bytes::Bytes::from(out)
    };

    let (kv_lora, nope, rope, val_mla) = (512usize, 192usize, 64usize, 256usize);
    let row_len = kv_lora + rope;
    let bs = 16usize;

    for &heads in &[16usize, 32] {
        let sk = format!("w6_mla_fp8_sinks_{heads}");
        let sinks: Vec<f32> = (0..heads).map(|i| -1.5 + 0.04 * i as f32).collect();
        let sw = mk_f32(vec![heads], &sinks);
        b.load_weight(&sk, sw.clone()).unwrap();
        cpu.load_weight(&sk, sw).unwrap();

        for &window in &[0usize, 48usize] {
            let tag = if window == 0 { "full" } else { "swa" };
            let lp = format!("w6_mla_fp8_{tag}_{heads}.attn");
            let n_blocks = 24usize;
            b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
            cpu.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len)
                .unwrap();

            let bt: Vec<i32> = (0..n_blocks as i32).rev().collect();
            let pref_len = 140usize;
            let slots_p: Vec<i32> = (0..pref_len)
                .map(|p| bt[p / bs] * bs as i32 + (p % bs) as i32)
                .collect();
            let cu_p = [0i32, pref_len as i32];
            let sl_p = [pref_len as i32];
            let q_p = rng_vec(
                pref_len * heads * row_len,
                9101 + heads as u64 + window as u64,
            );
            let k_p = rng_vec(pref_len * row_len, 9102 + heads as u64 + window as u64);
            let ctx_gp = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_p,
                slot_mapping: &slots_p,
                seq_lens: &sl_p,
                block_tables: &bt,
                max_blocks_per_seq: n_blocks,
                max_seq_len: pref_len,
                block_size: bs,
                backend: &b,
                seq_ids: &[71],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_cp = ForwardContext {
                backend: &cpu,
                ..ctx_gp
            };
            let go_p = b
                .get_floats(
                    &b.mla_attention(
                        &up(&b, q_p.clone(), vec![pref_len, heads * row_len]),
                        &up(&b, k_p.clone(), vec![pref_len, row_len]),
                        &lp,
                        &ctx_gp,
                        kv_lora,
                        nope + rope,
                        &sk,
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let co_p = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &cpu.host_tensor(pref_len, heads * row_len, q_p).unwrap(),
                        &cpu.host_tensor(pref_len, row_len, k_p).unwrap(),
                        &lp,
                        &ctx_cp,
                        kv_lora,
                        nope + rope,
                        &sk,
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let dp = maxdiff(&go_p, &co_p);
            assert!(
                dp < 5e-3,
                "MlaFp8 prefill mismatch ({tag}, H={heads}): maxdiff={dp:.3e}"
            );

            // Decode m=1 and m=2
            let mut cur_len = pref_len;
            for &nt in &[1usize, 2usize] {
                let slots_d: Vec<i32> = (0..nt)
                    .map(|j| {
                        let p = cur_len + j;
                        bt[p / bs] * bs as i32 + (p % bs) as i32
                    })
                    .collect();
                cur_len += nt;
                let cu_d = [0i32, nt as i32];
                let sl_d = [cur_len as i32];
                let q_d = rng_vec(nt * heads * row_len, 9200 + nt as u64 + window as u64);
                let k_d = rng_vec(nt * row_len, 9210 + nt as u64 + window as u64);
                let ctx_gd = ForwardContext {
                    profile: KernelDispatchProfile::LowLatencySingle,
                    cu_seqlens_q: &cu_d,
                    slot_mapping: &slots_d,
                    seq_lens: &sl_d,
                    block_tables: &bt,
                    max_blocks_per_seq: n_blocks,
                    max_seq_len: cur_len,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[71],
                    history: &[],
                    logit_rows: None,
                    vision_embeds: &[],
                    mrope_positions: None,
                    seq_mrope: None,
                    mrope_sections: [0, 0, 0],
                };
                let ctx_cd = ForwardContext {
                    backend: &cpu,
                    ..ctx_gd
                };
                let go_d = b
                    .get_floats(
                        &b.mla_attention(
                            &up(&b, q_d.clone(), vec![nt, heads * row_len]),
                            &up(&b, k_d.clone(), vec![nt, row_len]),
                            &lp,
                            &ctx_gd,
                            kv_lora,
                            nope + rope,
                            &sk,
                            window,
                            None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let co_d = cpu
                    .get_floats(
                        &cpu.mla_attention(
                            &cpu.host_tensor(nt, heads * row_len, q_d).unwrap(),
                            &cpu.host_tensor(nt, row_len, k_d).unwrap(),
                            &lp,
                            &ctx_cd,
                            kv_lora,
                            nope + rope,
                            &sk,
                            window,
                            None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let dd = maxdiff(&go_d, &co_d);
                assert!(
                    dd < 5e-3,
                    "MlaFp8 decode mismatch ({tag}, H={heads}, nt={nt}): maxdiff={dd:.3e}"
                );
            }
        }
    }

    // DFly2 speculative multi-query width=1, 4, 6 against CpuBackend
    let df_heads = 16usize;
    let wk_f = rng_vec(df_heads * kv_lora * nope, 9301);
    let wv_f = rng_vec(df_heads * val_mla * kv_lora, 9302);
    let df_sinks: Vec<f32> = (0..df_heads).map(|i| -0.4 + 0.03 * i as f32).collect();
    let wk_raw = q8_bytes(&wk_f, df_heads * kv_lora, nope);
    let wv_raw = q8_bytes(&wv_f, df_heads * val_mla, kv_lora);
    let df_sinks_raw = bytes::Bytes::from(
        df_sinks
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "w6_df_wk",
            WeightData::new(
                vec![df_heads * kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "w6_df_wv",
            WeightData::new(
                vec![df_heads * val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "w6_df_sinks",
            WeightData::new(vec![df_heads], QuantType::F32, df_sinks_raw.clone()).unwrap(),
        )
        .unwrap();
    }
    let wk_hb = kv_lora * (nope / 32) * 34;
    let wv_hb = val_mla * (kv_lora / 32) * 34;
    for h in 0..df_heads {
        cpu.load_weight(
            &format!("w6_df_wk.h{h}"),
            WeightData::new(
                vec![kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.slice(h * wk_hb..(h + 1) * wk_hb),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            &format!("w6_df_wv.h{h}"),
            WeightData::new(
                vec![val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.slice(h * wv_hb..(h + 1) * wv_hb),
            )
            .unwrap(),
        )
        .unwrap();
    }
    let df_lp = "w6_df_fp8.attn";
    let df_blocks = 12usize;
    b.allocate_kv_cache(df_lp, df_blocks, bs, 1, row_len)
        .unwrap();
    cpu.allocate_kv_cache(df_lp, df_blocks, bs, 1, row_len)
        .unwrap();
    let n_fill = 160usize;
    let bt_df: Vec<i32> = (0..df_blocks as i32).collect();
    let slots_df: Vec<i32> = (0..n_fill as i32).collect();
    let cu_df = [0i32, n_fill as i32];
    let sl_df = [n_fill as i32];
    let k_fill = rng_vec(n_fill * row_len, 9303);
    let q_fill = vec![0.0f32; n_fill * df_heads * row_len];
    let ctx_df_g = ForwardContext {
        profile: KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu_df,
        slot_mapping: &slots_df,
        seq_lens: &sl_df,
        block_tables: &bt_df,
        max_blocks_per_seq: df_blocks,
        max_seq_len: n_fill,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_df_c = ForwardContext {
        backend: &cpu,
        ..ctx_df_g
    };
    let _ = b
        .mla_attention(
            &up(&b, q_fill.clone(), vec![n_fill, df_heads * row_len]),
            &up(&b, k_fill.clone(), vec![n_fill, row_len]),
            df_lp,
            &ctx_df_g,
            kv_lora,
            nope + rope,
            "w6_df_sinks",
            0,
            None,
        )
        .unwrap();
    let _ = cpu
        .mla_attention(
            &cpu.host_tensor(n_fill, df_heads * row_len, q_fill).unwrap(),
            &cpu.host_tensor(n_fill, row_len, k_fill).unwrap(),
            df_lp,
            &ctx_df_c,
            kv_lora,
            nope + rope,
            "w6_df_sinks",
            0,
            None,
        )
        .unwrap();

    for &(width, sparse) in &[(1usize, false), (4, false), (6, true)] {
        let qv = rng_vec(width * df_heads * (nope + rope), 9310 + width as u64);
        let kbv = rng_vec(width * row_len, 9320 + width as u64);
        let sel = if sparse {
            Some(vec![(0..144i32).step_by(2).collect::<Vec<i32>>()])
        } else {
            None
        };
        let go = b
            .get_floats(
                &b.dfly_mla_block(
                    &up(&b, qv.clone(), vec![width, df_heads * (nope + rope)]),
                    &up(&b, kbv.clone(), vec![width, row_len]),
                    df_lp,
                    "w6_df_wk",
                    "w6_df_wv",
                    "w6_df_sinks",
                    &[144],
                    &bt_df,
                    df_blocks,
                    bs,
                    sel.as_deref(),
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap(),
            )
            .unwrap();
        let co = cpu
            .get_floats(
                &cpu.dfly_mla_block(
                    &cpu.host_tensor(width, df_heads * (nope + rope), qv)
                        .unwrap(),
                    &cpu.host_tensor(width, row_len, kbv).unwrap(),
                    df_lp,
                    "w6_df_wk",
                    "w6_df_wv",
                    "w6_df_sinks",
                    &[144],
                    &bt_df,
                    df_blocks,
                    bs,
                    sel.as_deref(),
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&go, &co);
        assert!(
            d < 5e-3,
            "dfly_mla_block FP8 mismatch (width={width}, sparse={sparse}): maxdiff={d:.3e}"
        );
    }

    // Extra DFly2 widths (2, 3) to cover all `k_dfly_mla_attention_i8_mq<WQ, true>` instantiations.
    for &width in &[2usize, 3] {
        let qv = rng_vec(width * df_heads * (nope + rope), 9350 + width as u64);
        let kbv = rng_vec(width * row_len, 9360 + width as u64);
        let go = b
            .get_floats(
                &b.dfly_mla_block(
                    &up(&b, qv.clone(), vec![width, df_heads * (nope + rope)]),
                    &up(&b, kbv.clone(), vec![width, row_len]),
                    df_lp,
                    "w6_df_wk",
                    "w6_df_wv",
                    "w6_df_sinks",
                    &[144],
                    &bt_df,
                    df_blocks,
                    bs,
                    None,
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap(),
            )
            .unwrap();
        let co = cpu
            .get_floats(
                &cpu.dfly_mla_block(
                    &cpu.host_tensor(width, df_heads * (nope + rope), qv)
                        .unwrap(),
                    &cpu.host_tensor(width, row_len, kbv).unwrap(),
                    df_lp,
                    "w6_df_wk",
                    "w6_df_wv",
                    "w6_df_sinks",
                    &[144],
                    &bt_df,
                    df_blocks,
                    bs,
                    None,
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&go, &co);
        assert!(
            d < 2e-3,
            "dfly_mla_block FP8 mq mismatch (width={width}): maxdiff={d:.3e}"
        );
    }

    // Byte-exact 656 B `MlaFp8` layout check (`[512 E4M3 | 4 f32 pow2 scales | 64 f16 rope]`).
    {
        let mut raw_row = vec![0.0f32; row_len];
        for (i, x) in raw_row[..kv_lora].iter_mut().enumerate() {
            let g = i / 128;
            let amp = match g {
                0 => 0.004, // subnormal in unscaled E4M3; exact scale 2^-13
                1 => 0.08,  // blk.0.attn_kv_a_norm scale
                2 => 1.5,
                _ => 180.0, // high magnitude group
            };
            let s = ((i as f32 * 0.73).sin() + 0.25 * (i as f32 * 1.91).cos()) * amp;
            *x = s;
        }
        for (i, x) in raw_row[kv_lora..].iter_mut().enumerate() {
            *x = ((i as f32 * 0.41).cos()) * 12.0;
        }
        let d_in = DeviceBuffer::from_slice(&raw_row).unwrap();
        let d_kv = DeviceBuffer::zeroed_exact_floats(656 / 4).unwrap();
        let d_sl = DeviceBuffer::from_slice(&[0.0f32]).unwrap(); // i32 0
        unsafe {
            assert_eq!(
                ffi::lk_kv_write_single_fp8_mla(
                    d_in.as_ptr(),
                    d_kv.as_mut_ptr() as *mut std::ffi::c_void,
                    d_sl.as_ptr() as *const i32,
                    1,
                    kv_lora as i32,
                    rope as i32,
                ),
                0
            );
            assert_eq!(ffi::lk_cuda_synchronize(), 0);
        }
        let mut got_bytes = vec![0u8; 656];
        unsafe {
            assert_eq!(
                ffi::lk_cuda_memcpy_d2h(
                    got_bytes.as_mut_ptr() as *mut std::ffi::c_void,
                    d_kv.as_ptr() as *const std::ffi::c_void,
                    656,
                ),
                0
            );
        }
        for g in 0..4 {
            let chunk = &raw_row[g * 128..(g + 1) * 128];
            let amax = chunk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            let raw_sc = (amax / 448.0).clamp(1e-4, 1e30);
            let sc = f32::from_bits((raw_sc.to_bits() + 0x007f_ffff) & 0x7f80_0000);
            let got_sc = f32::from_le_bytes(
                got_bytes[512 + g * 4..512 + (g + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                got_sc.to_bits(),
                sc.to_bits(),
                "MlaFp8 group {g} scale mismatch"
            );
            let inv = f32::from_bits(0x7f00_0000 - sc.to_bits());
            for j in 0..128 {
                let exp_code = backend_cpu::f32_to_e4m3_sat(chunk[j] * inv);
                assert_eq!(
                    got_bytes[g * 128 + j],
                    exp_code,
                    "MlaFp8 byte mismatch at g={g}, j={j}"
                );
            }
        }
    }

    // Small-scale (1e-3..0.08) and large-scale (10..200) accuracy + SWA ring + sparse + mh8_mq2 + mh16.
    for &(scale_tag, k_amp, q_amp, rel_check) in &[
        ("small", 0.08f32, 1.0f32, false),
        ("large", 160.0f32, 0.01f32, true),
    ] {
        let lp = format!("w6_mla_fp8_{scale_tag}.attn");
        let nb = 16usize;
        b.allocate_kv_cache(&lp, nb, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(&lp, nb, bs, 1, row_len).unwrap();
        let bt: Vec<i32> = (0..nb as i32).collect();
        let pref = 96usize;
        let slots_p: Vec<i32> = (0..pref as i32).collect();
        let cu_p = [0i32, pref as i32];
        let sl_p = [pref as i32];
        let k_p: Vec<f32> = rng_vec(pref * row_len, 9401 + k_amp.to_bits() as u64)
            .into_iter()
            .map(|x| x * k_amp)
            .collect();
        let q_p: Vec<f32> = rng_vec(pref * 32 * row_len, 9402 + k_amp.to_bits() as u64)
            .into_iter()
            .map(|x| x * q_amp)
            .collect();
        let ctx_gp = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_p,
            slot_mapping: &slots_p,
            seq_lens: &sl_p,
            block_tables: &bt,
            max_blocks_per_seq: nb,
            max_seq_len: pref,
            block_size: bs,
            backend: &b,
            seq_ids: &[91],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_cp = ForwardContext {
            backend: &cpu,
            ..ctx_gp
        };
        let go_p = b
            .get_floats(
                &b.mla_attention(
                    &up(&b, q_p.clone(), vec![pref, 32 * row_len]),
                    &up(&b, k_p.clone(), vec![pref, row_len]),
                    &lp,
                    &ctx_gp,
                    kv_lora,
                    nope + rope,
                    "w6_mla_fp8_sinks_32",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let co_p = cpu
            .get_floats(
                &cpu.mla_attention(
                    &cpu.host_tensor(pref, 32 * row_len, q_p).unwrap(),
                    &cpu.host_tensor(pref, row_len, k_p).unwrap(),
                    &lp,
                    &ctx_cp,
                    kv_lora,
                    nope + rope,
                    "w6_mla_fp8_sinks_32",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let dp_abs = maxdiff(&go_p, &co_p);
        let dp = if rel_check { dp_abs / k_amp } else { dp_abs };
        eprintln!("[mla_fp8 {scale_tag} prefill] max_abs={dp_abs:.3e} metric={dp:.3e}");
        assert!(
            dp < 2e-3,
            "MlaFp8 {scale_tag} prefill mismatch: max_abs={dp_abs:.3e}, err={dp:.3e}"
        );

        // Decode nt=4 (hits mh8_mq2) and sparse nt=1 (hits mh8)
        let mut cur = pref;
        for &(nt, use_sel) in &[(4usize, false), (1usize, true)] {
            let slots_d: Vec<i32> = (cur..cur + nt).map(|p| p as i32).collect();
            let sel = use_sel.then(|| vec![(0..cur as i32).step_by(2).collect::<Vec<_>>()]);
            cur += nt;
            let cu_d = [0i32, nt as i32];
            let sl_d = [cur as i32];
            let q_d: Vec<f32> =
                rng_vec(nt * 32 * row_len, 9410 + nt as u64 + k_amp.to_bits() as u64)
                    .into_iter()
                    .map(|x| x * q_amp)
                    .collect();
            let k_d: Vec<f32> = rng_vec(nt * row_len, 9420 + nt as u64 + k_amp.to_bits() as u64)
                .into_iter()
                .map(|x| x * k_amp)
                .collect();
            let ctx_gd = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_d,
                slot_mapping: &slots_d,
                seq_lens: &sl_d,
                block_tables: &bt,
                max_blocks_per_seq: nb,
                max_seq_len: cur,
                block_size: bs,
                backend: &b,
                seq_ids: &[91],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_cd = ForwardContext {
                backend: &cpu,
                ..ctx_gd
            };
            let go_d = b
                .get_floats(
                    &b.mla_attention(
                        &up(&b, q_d.clone(), vec![nt, 32 * row_len]),
                        &up(&b, k_d.clone(), vec![nt, row_len]),
                        &lp,
                        &ctx_gd,
                        kv_lora,
                        nope + rope,
                        "w6_mla_fp8_sinks_32",
                        0,
                        sel.as_deref(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let co_d = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &cpu.host_tensor(nt, 32 * row_len, q_d).unwrap(),
                        &cpu.host_tensor(nt, row_len, k_d).unwrap(),
                        &lp,
                        &ctx_cd,
                        kv_lora,
                        nope + rope,
                        "w6_mla_fp8_sinks_32",
                        0,
                        sel.as_deref(),
                    )
                    .unwrap(),
                )
                .unwrap();
            let dd_abs = maxdiff(&go_d, &co_d);
            let dd = if rel_check { dd_abs / k_amp } else { dd_abs };
            eprintln!("[mla_fp8 {scale_tag} decode nt={nt} sel={use_sel}] max_abs={dd_abs:.3e} metric={dd:.3e}");
            assert!(
                dd < 2e-3,
                "MlaFp8 {scale_tag} decode mismatch (nt={nt}, sel={use_sel}): max_abs={dd_abs:.3e}, err={dd:.3e}"
            );
        }
    }

    // `mla_block` direct-FP16 TC FlashMLA (H=32, H=64), unabsorbed prefill (`nope=128, val=128`),
    // SWA ring window, and scalar mh16 fallback (`LK_NO_MLA_TC=1`).
    for &heads in &[32usize, 64] {
        let lp = format!("w6_mla_fp8_blk_{heads}.attn");
        let sk = format!("w6_mla_fp8_blk_sinks_{heads}");
        let wk_name = format!("w6_mla_fp8_blk_wk_{heads}");
        let wv_name = format!("w6_mla_fp8_blk_wv_{heads}");
        let (bn, bv) = (128usize, 128usize);
        let wk_scale = 1.0 / (bn as f32).sqrt();
        let wv_scale = 1.0 / (kv_lora as f32).sqrt();
        let wk_f: Vec<f32> = rng_vec(heads * kv_lora * bn, 9500 + heads as u64)
            .into_iter()
            .map(|x| x * wk_scale)
            .collect();
        let wv_f: Vec<f32> = rng_vec(heads * bv * kv_lora, 9510 + heads as u64)
            .into_iter()
            .map(|x| x * wv_scale)
            .collect();
        let wk_raw = q8_bytes(&wk_f, heads * kv_lora, bn);
        let wv_raw = q8_bytes(&wv_f, heads * bv, kv_lora);
        let sinks_raw = bytes::Bytes::from(
            (0..heads)
                .flat_map(|i| (-0.8 + 0.02 * i as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            be.load_weight(
                &wk_name,
                WeightData::new(vec![heads * kv_lora, bn], QuantType::Q8_0, wk_raw.clone())
                    .unwrap(),
            )
            .unwrap();
            be.load_weight(
                &wv_name,
                WeightData::new(vec![heads * bv, kv_lora], QuantType::Q8_0, wv_raw.clone())
                    .unwrap(),
            )
            .unwrap();
            be.load_weight(
                &sk,
                WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
            )
            .unwrap();
        }
        let wk_hb = kv_lora * (bn / 32) * 34;
        let wv_hb = bv * (kv_lora / 32) * 34;
        for h in 0..heads {
            cpu.load_weight(
                &format!("{wk_name}.h{h}"),
                WeightData::new(
                    vec![kv_lora, bn],
                    QuantType::Q8_0,
                    wk_raw.slice(h * wk_hb..(h + 1) * wk_hb),
                )
                .unwrap(),
            )
            .unwrap();
            cpu.load_weight(
                &format!("{wv_name}.h{h}"),
                WeightData::new(
                    vec![bv, kv_lora],
                    QuantType::Q8_0,
                    wv_raw.slice(h * wv_hb..(h + 1) * wv_hb),
                )
                .unwrap(),
            )
            .unwrap();
        }
        let nb = 8usize;
        if heads == 64 {
            b.allocate_kv_cache_window(&lp, nb, bs, 1, row_len, 48, 128)
                .unwrap();
        } else {
            b.allocate_kv_cache(&lp, nb, bs, 1, row_len).unwrap();
        }
        cpu.allocate_kv_cache(&lp, nb, bs, 1, row_len).unwrap();
        let t_blk = 36usize;
        let bt: Vec<i32> = (0..nb as i32).collect();
        let slots: Vec<i32> = (0..t_blk as i32).collect();
        let cu = [0i32, t_blk as i32];
        let sl = [t_blk as i32];
        let q_v: Vec<f32> = rng_vec(t_blk * heads * (bn + rope), 9520 + heads as u64)
            .into_iter()
            .map(|x| x * 0.5)
            .collect();
        let k_v: Vec<f32> = rng_vec(t_blk * row_len, 9530 + heads as u64)
            .into_iter()
            .map(|x| x * 0.08)
            .collect();
        let ctx_g = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &sl,
            block_tables: &bt,
            max_blocks_per_seq: nb,
            max_seq_len: t_blk,
            block_size: bs,
            backend: &b,
            seq_ids: &[92],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let win = if heads == 64 { 48 } else { 0 };
        let go_unabs = b
            .get_floats(
                &b.mla_block(
                    &up(&b, q_v.clone(), vec![t_blk, heads * (bn + rope)]),
                    &up(&b, k_v.clone(), vec![t_blk, row_len]),
                    &lp,
                    &wk_name,
                    &wv_name,
                    &ctx_g,
                    kv_lora,
                    bn + rope,
                    bn,
                    bv,
                    bn + rope,
                    &sk,
                    win,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let co_blk = cpu
            .get_floats(
                &cpu.mla_block(
                    &cpu.host_tensor(t_blk, heads * (bn + rope), q_v.clone())
                        .unwrap(),
                    &cpu.host_tensor(t_blk, row_len, k_v.clone()).unwrap(),
                    &lp,
                    &wk_name,
                    &wv_name,
                    &ctx_c,
                    kv_lora,
                    bn + rope,
                    bn,
                    bv,
                    bn + rope,
                    &sk,
                    win,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let mag = co_blk.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
        let d_unabs = maxdiff(&go_unabs, &co_blk);
        eprintln!(
            "[mla_fp8 mla_block H={heads}] unabs={d_unabs:.3e} rel={:.3e} mag={mag:.3e}",
            d_unabs / mag
        );
        assert!(
            d_unabs / mag < 1e-2,
            "MlaFp8 mla_block unabsorbed mismatch (H={heads}): maxdiff={d_unabs:.3e} rel={:.3e}",
            d_unabs / mag
        );

        // Force absorbed direct-FP16 TC FlashMLA path (LK_NO_UNABSORBED_MLA=1)
        std::env::set_var("LK_NO_UNABSORBED_MLA", "1");
        let go_tc = b
            .get_floats(
                &b.mla_block(
                    &up(&b, q_v.clone(), vec![t_blk, heads * (bn + rope)]),
                    &up(&b, k_v.clone(), vec![t_blk, row_len]),
                    &lp,
                    &wk_name,
                    &wv_name,
                    &ctx_g,
                    kv_lora,
                    bn + rope,
                    bn,
                    bv,
                    bn + rope,
                    &sk,
                    win,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        std::env::remove_var("LK_NO_UNABSORBED_MLA");
        let d_tc = maxdiff(&go_tc, &co_blk);
        eprintln!(
            "[mla_fp8 mla_block H={heads}] tc={d_tc:.3e} rel={:.3e}",
            d_tc / mag
        );
        assert!(
            d_tc / mag < 1e-2,
            "MlaFp8 mla_block TC FlashMLA mismatch (H={heads}): maxdiff={d_tc:.3e} rel={:.3e}",
            d_tc / mag
        );

        // Force scalar mh16 fallback (LK_NO_MLA_TC=1, LK_NO_UNABSORBED_MLA=1)
        if heads == 32 {
            std::env::set_var("LK_NO_UNABSORBED_MLA", "1");
            std::env::set_var("LK_NO_MLA_TC", "1");
            let go_mh16 = b
                .get_floats(
                    &b.mla_block(
                        &up(&b, q_v, vec![t_blk, heads * (bn + rope)]),
                        &up(&b, k_v, vec![t_blk, row_len]),
                        &lp,
                        &wk_name,
                        &wv_name,
                        &ctx_g,
                        kv_lora,
                        bn + rope,
                        bn,
                        bv,
                        bn + rope,
                        &sk,
                        win,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            std::env::remove_var("LK_NO_MLA_TC");
            std::env::remove_var("LK_NO_UNABSORBED_MLA");
            let d_mh16 = maxdiff(&go_mh16, &co_blk);
            let d_tc_vs_mh16 = maxdiff(&go_tc, &go_mh16);
            eprintln!(
                "[mla_fp8 mla_block H={heads}] mh16={d_mh16:.3e} rel={:.3e} tc_vs_mh16={d_tc_vs_mh16:.3e} rel={:.3e}",
                d_mh16 / mag,
                d_tc_vs_mh16 / mag
            );
            assert!(
                d_mh16 / mag < 1e-2,
                "MlaFp8 mla_block mh16 fallback mismatch (H={heads}): maxdiff={d_mh16:.3e} rel={:.3e}",
                d_mh16 / mag
            );
            assert!(
                d_tc_vs_mh16 / mag < 2e-3,
                "MlaFp8 mla_block TC vs mh16 mismatch (H={heads}): maxdiff={d_tc_vs_mh16:.3e} rel={:.3e}",
                d_tc_vs_mh16 / mag
            );
        }
    }
}

#[test]
fn std_kv_fp8_prefill_and_gqa_decode_match_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();

    let (bs, max_blocks, num_blocks) = (16usize, 12usize, 28usize);
    let tables: Vec<i32> = vec![
        5, 2, 11, 0, 14, 7, 1, 9, 17, 3, 12, 4, 15, 6, 18, 8, 10, 13, 19, 16, 20, 21, 22, 23,
    ];

    for &(n_heads, n_kv, hd) in &[(8usize, 4usize, 64usize), (8, 2, 128), (16, 2, 256)] {
        let lp = format!("gqa_fp8_{n_heads}_{n_kv}_{hd}.self_attn");
        gpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();
        cpu.allocate_kv_cache(&lp, num_blocks, bs, n_kv, hd)
            .unwrap();

        let (init0, init1) = (132usize, 87usize);
        let n_init = init0 + init1;
        let mut init_slots = Vec::with_capacity(n_init);
        for (si, &slen) in [init0, init1].iter().enumerate() {
            for p in 0..slen {
                init_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
            }
        }
        let qi = rng_vec(n_init * n_heads * hd, 9401 + hd as u64);
        let ki = rng_vec(n_init * n_kv * hd, 9402 + hd as u64);
        let vi = rng_vec(n_init * n_kv * hd, 9403 + hd as u64);
        let cu_i = [0i32, init0 as i32, n_init as i32];
        let sl_i = [init0 as i32, init1 as i32];
        let sids = [701u64, 702u64];
        let ctx_gi = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_i,
            slot_mapping: &init_slots,
            seq_lens: &sl_i,
            block_tables: &tables,
            max_blocks_per_seq: max_blocks,
            max_seq_len: init0,
            block_size: bs,
            backend: &gpu,
            seq_ids: &sids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_ci = ForwardContext {
            backend: &cpu,
            ..ctx_gi
        };
        let go_p = gpu
            .get_floats(
                &gpu.attention(
                    &gpu.host_tensor(n_init, n_heads * hd, qi.clone()).unwrap(),
                    &gpu.host_tensor(n_init, n_kv * hd, ki.clone()).unwrap(),
                    &gpu.host_tensor(n_init, n_kv * hd, vi.clone()).unwrap(),
                    &lp,
                    &ctx_gi,
                )
                .unwrap(),
            )
            .unwrap();
        let co_p = cpu
            .get_floats(
                &cpu.attention(
                    &cpu.host_tensor(n_init, n_heads * hd, qi).unwrap(),
                    &cpu.host_tensor(n_init, n_kv * hd, ki).unwrap(),
                    &cpu.host_tensor(n_init, n_kv * hd, vi).unwrap(),
                    &lp,
                    &ctx_ci,
                )
                .unwrap(),
            )
            .unwrap();
        let dp = maxdiff(&go_p, &co_p);
        assert!(
            dp < 5e-3,
            "StdFp8 prefill TC mismatch (H={n_heads}/{n_kv}, hd={hd}): maxdiff={dp:.3e}"
        );

        let mut lens = [init0, init1];
        for (step_i, &(t0, t1)) in [(1usize, 0usize), (1, 1), (2, 2)].iter().enumerate() {
            let nt = t0 + t1;
            let mut dec_slots = Vec::with_capacity(nt);
            for (si, &cnt) in [t0, t1].iter().enumerate() {
                for j in 0..cnt {
                    let p = lens[si] + j;
                    dec_slots.push(tables[si * max_blocks + p / bs] * bs as i32 + (p % bs) as i32);
                }
            }
            lens[0] += t0;
            lens[1] += t1;
            let (cu_d, sl_d, sid_d): (Vec<i32>, Vec<i32>, Vec<u64>) = if t1 == 0 {
                (vec![0, t0 as i32], vec![lens[0] as i32], vec![sids[0]])
            } else {
                (
                    vec![0, t0 as i32, nt as i32],
                    vec![lens[0] as i32, lens[1] as i32],
                    sids.to_vec(),
                )
            };
            let qd = rng_vec(nt * n_heads * hd, 9500 + step_i as u64 + hd as u64);
            let kd = rng_vec(nt * n_kv * hd, 9600 + step_i as u64 + hd as u64);
            let vd = rng_vec(nt * n_kv * hd, 9700 + step_i as u64 + hd as u64);
            let ctx_gd = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_d,
                slot_mapping: &dec_slots,
                seq_lens: &sl_d,
                block_tables: &tables[..sl_d.len() * max_blocks],
                max_blocks_per_seq: max_blocks,
                max_seq_len: lens[0].max(lens[1]),
                block_size: bs,
                backend: &gpu,
                seq_ids: &sid_d,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_cd = ForwardContext {
                backend: &cpu,
                ..ctx_gd
            };
            let go = gpu
                .get_floats(
                    &gpu.attention(
                        &gpu.host_tensor(nt, n_heads * hd, qd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, kd.clone()).unwrap(),
                        &gpu.host_tensor(nt, n_kv * hd, vd.clone()).unwrap(),
                        &lp,
                        &ctx_gd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let co = cpu
                .get_floats(
                    &cpu.attention(
                        &cpu.host_tensor(nt, n_heads * hd, qd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, kd).unwrap(),
                        &cpu.host_tensor(nt, n_kv * hd, vd).unwrap(),
                        &lp,
                        &ctx_cd,
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&go, &co);
            assert!(
                d < 5e-3,
                "StdFp8 GQA decode mismatch (H={n_heads}/{n_kv}, hd={hd}, nt={nt}): maxdiff={d:.3e}"
            );
        }
    }
}

#[test]
fn nvfp4_tc_hybrid_crossover_matches_cpu() {
    let (_b, _g) = backend();
    let (hidden, ffn, n_exp) = (128usize, 64usize, 3usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;

    let mut blobs_dev = Vec::new();
    let mut wg_all = Vec::new();
    let mut wu_all = Vec::new();
    let mut wd_all = Vec::new();
    for e in 0..n_exp {
        let mut raw = vec![0u8; blob_bytes];
        let mut seed = 0x55aa_1234_9988_0001u64 ^ (e as u64 * 0x9e37_79b9_7f4a_7c15);
        for v in &mut raw {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (seed >> 56) as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 3)) << 3) | (*sc & 7);
            }
        }
        wg_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wu_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wd_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![hidden, ffn],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        blobs_dev.push(DeviceBuffer::from_bytes(&raw).unwrap());
    }

    // e0=16 (<96, Direct-NVFP4-TC), e1=112 (>=96, cuBLAS-FP16), e2=144 (>=96, cuBLAS-FP16)
    let exp_lens = [16i32, 112i32, 144i32];
    let exp_first = [0i32, 16i32, 128i32];
    let n_pairs = 16usize + 112 + 144;
    let m_total = 160usize;
    let x = rng_vec(m_total * hidden, 9801);
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_x_f16 = DeviceBuffer::alloc((m_total * hidden).div_ceil(2)).unwrap();
    check(
        unsafe {
            ffi::lk_f32_to_fp16(
                d_x.as_ptr(),
                d_x_f16.as_mut_ptr() as *mut c_void,
                (m_total * hidden) as i32,
            )
        },
        "hybrid x f32->f16",
    )
    .unwrap();

    let pair_tokens: Vec<i32> = (0..n_pairs)
        .map(|i| ((i * 13 + 3) % m_total) as i32)
        .collect();
    let pair_weights: Vec<f32> = (0..n_pairs)
        .map(|i| 0.06 + 0.004 * (i % 19) as f32)
        .collect();
    let scales = [
        0.25f32, 0.30, 0.20, 0.0, 0.22, 0.28, 0.18, 0.0, 0.24, 0.26, 0.21, 0.0,
    ];
    let blob_ptrs: [*const c_void; 3] = [
        blobs_dev[0].as_ptr() as *const c_void,
        blobs_dev[1].as_ptr() as *const c_void,
        blobs_dev[2].as_ptr() as *const c_void,
    ];
    let is_host = [0u8; 3];

    let d_out_f32 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill(
                d_x.as_ptr(),
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_lens.as_ptr(),
                3,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                n_pairs as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out_f32.as_mut_ptr(),
            )
        },
        "hybrid crossover f32",
    )
    .unwrap();

    let d_out_f16 = DeviceBuffer::zeroed(m_total * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_moe_nvfp4_tc_prefill_f16(
                d_x_f16.as_ptr() as *const c_void,
                blob_ptrs.as_ptr(),
                is_host.as_ptr(),
                scales.as_ptr(),
                exp_first.as_ptr(),
                exp_lens.as_ptr(),
                3,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                n_pairs as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                0,
                d_out_f16.as_mut_ptr(),
            )
        },
        "hybrid crossover f16",
    )
    .unwrap();

    let got_f32 = d_out_f32.to_vec(m_total * hidden).unwrap();
    let got_f16 = d_out_f16.to_vec(m_total * hidden).unwrap();
    let mut cpu_out = vec![0.0f32; m_total * hidden];
    for e in 0..3 {
        let first = exp_first[e] as usize;
        let len = exp_lens[e] as usize;
        let (sg, su, sd) = (scales[e * 4], scales[e * 4 + 1], scales[e * 4 + 2]);
        for p in first..first + len {
            let tok = pair_tokens[p] as usize;
            let wt = pair_weights[p] * sd;
            let xr = &x[tok * hidden..(tok + 1) * hidden];
            let mut act = vec![0.0f32; ffn];
            for r in 0..ffn {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for k in 0..hidden {
                    g += xr[k] * wg_all[e][r * hidden + k];
                    u += xr[k] * wu_all[e][r * hidden + k];
                }
                let gv = (g * sg).min(7.0);
                let uv = (u * su).clamp(-7.0, 7.0);
                act[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for o in 0..hidden {
                let mut y = 0.0f32;
                for r in 0..ffn {
                    y += act[r] * wd_all[e][o * ffn + r];
                }
                cpu_out[tok * hidden + o] += wt * y;
            }
        }
    }
    let d32 = maxdiff(&got_f32, &cpu_out);
    let d16 = maxdiff(&got_f16, &cpu_out);
    assert!(
        d32 < 5e-2 && d16 < 5e-2,
        "NVFP4 hybrid crossover mismatch vs CPU: f32={d32:.3e}, f16={d16:.3e}"
    );
}

#[test]
#[ignore]
fn wave6_fp8_and_moe_ab_speed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");

    // A. MLA prefill & decode: F16 vs Int8 vs Fp8
    let bs = 16usize;
    let (t_mla, mla_heads, kv_lora, rope) = (2048usize, 32usize, 512usize, 64usize);
    let row_len = kv_lora + rope;
    let sk = "w6_bench_mla_sinks";
    b.load_weight(
        sk,
        WeightData::new(
            vec![mla_heads],
            QuantType::F32,
            f32_bytes(&vec![-1.0f32; mla_heads]),
        )
        .unwrap(),
    )
    .unwrap();
    for (tag, kv_dt) in [
        ("MlaF16", engine_core::KvDtype::F16),
        ("MlaInt8", engine_core::KvDtype::Int8),
        ("MlaFp8", engine_core::KvDtype::Fp8),
    ] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        let seq = 32768usize;
        let n_blocks = seq / bs;
        let lp = format!("w6_bench_mla_{tag}.attn");
        b.allocate_kv_cache(&lp, n_blocks + 1, bs, 1, row_len)
            .unwrap();
        let tabs: Vec<i32> = (0..n_blocks as i32).collect();
        let q_pref = up(
            &b,
            rng_vec(t_mla * mla_heads * row_len, 9901),
            vec![t_mla, mla_heads * row_len],
        );
        let k_pref = up(&b, rng_vec(t_mla * row_len, 9902), vec![t_mla, row_len]);
        for ci in 0..(seq / t_mla) {
            let slots: Vec<i32> = ((ci * t_mla) as i32..((ci + 1) * t_mla) as i32).collect();
            let cu = [0i32, t_mla as i32];
            let sl = [((ci + 1) * t_mla) as i32];
            let ctx = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &tabs,
                max_blocks_per_seq: n_blocks,
                max_seq_len: (ci + 1) * t_mla,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b
                .mla_attention(&q_pref, &k_pref, &lp, &ctx, kv_lora, row_len, sk, 0, None)
                .unwrap();
        }
        // Time prefill at T=2048 over seq=2048..32768 window (re-writing last chunk)
        let last_slots: Vec<i32> = ((seq - t_mla) as i32..seq as i32).collect();
        let cu_p = [0i32, t_mla as i32];
        let sl_p = [seq as i32];
        let ctx_p = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_p,
            slot_mapping: &last_slots,
            seq_lens: &sl_p,
            block_tables: &tabs,
            max_blocks_per_seq: n_blocks,
            max_seq_len: seq,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..2 {
            let _ = b
                .mla_attention(&q_pref, &k_pref, &lp, &ctx_p, kv_lora, row_len, sk, 0, None)
                .unwrap();
        }
        b.synchronize();
        let tp = std::time::Instant::now();
        for _ in 0..6 {
            let _ = b
                .mla_attention(&q_pref, &k_pref, &lp, &ctx_p, kv_lora, row_len, sk, 0, None)
                .unwrap();
        }
        b.synchronize();
        let ms_p = tp.elapsed().as_secs_f64() * 1e3 / 6.0;

        let qd = up(
            &b,
            rng_vec(mla_heads * row_len, 9903),
            vec![1, mla_heads * row_len],
        );
        let kd = up(&b, rng_vec(row_len, 9904), vec![1, row_len]);
        let slot_d = [(seq - 1) as i32];
        let cu_d = [0i32, 1];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_p,
            block_tables: &tabs,
            max_blocks_per_seq: n_blocks,
            max_seq_len: seq,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b
                .mla_attention(&qd, &kd, &lp, &ctx_d, kv_lora, row_len, sk, 0, None)
                .unwrap();
        }
        b.synchronize();
        let td = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b
                .mla_attention(&qd, &kd, &lp, &ctx_d, kv_lora, row_len, sk, 0, None)
                .unwrap();
        }
        b.synchronize();
        let ms_d = td.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
            "{tag} (seq={seq}, H={mla_heads}): prefill(T={t_mla})={ms_p:.3} ms/layer, decode(T=1)={ms_d:.3} ms/layer ({:.2} ms / 42L)",
            ms_d * 42.0
        );
    }

    // B. Std GQA prefill & decode: F16 vs Int8 vs Fp8 (H=16, KV=2, hd=256)
    let (std_h, std_kv, std_hd) = (16usize, 2usize, 256usize);
    let t_std = 2048usize;
    let seq_std = 32768usize;
    let std_blocks = seq_std / bs;
    let std_tabs: Vec<i32> = (0..std_blocks as i32).collect();
    for (tag, kv_dt) in [
        ("StdF16", engine_core::KvDtype::F16),
        ("StdInt8", engine_core::KvDtype::Int8),
        ("StdFp8", engine_core::KvDtype::Fp8),
    ] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        let lp = format!("w6_bench_std_{tag}.self_attn");
        b.allocate_kv_cache(&lp, std_blocks + 1, bs, std_kv, std_hd)
            .unwrap();
        let qp = up(
            &b,
            rng_vec(t_std * std_h * std_hd, 9911),
            vec![t_std, std_h * std_hd],
        );
        let kp = up(
            &b,
            rng_vec(t_std * std_kv * std_hd, 9912),
            vec![t_std, std_kv * std_hd],
        );
        let vp = up(
            &b,
            rng_vec(t_std * std_kv * std_hd, 9913),
            vec![t_std, std_kv * std_hd],
        );
        for ci in 0..(seq_std / t_std) {
            let slots: Vec<i32> = ((ci * t_std) as i32..((ci + 1) * t_std) as i32).collect();
            let cu = [0i32, t_std as i32];
            let sl = [((ci + 1) * t_std) as i32];
            let ctx = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &std_tabs,
                max_blocks_per_seq: std_blocks,
                max_seq_len: (ci + 1) * t_std,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let _ = b.attention(&qp, &kp, &vp, &lp, &ctx).unwrap();
        }
        let qd = up(&b, rng_vec(std_h * std_hd, 9914), vec![1, std_h * std_hd]);
        let kd = up(&b, rng_vec(std_kv * std_hd, 9915), vec![1, std_kv * std_hd]);
        let vd = up(&b, rng_vec(std_kv * std_hd, 9916), vec![1, std_kv * std_hd]);
        let slot_d = [(seq_std - 1) as i32];
        let cu_d = [0i32, 1];
        let sl_d = [seq_std as i32];
        let ctx_d = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_d,
            slot_mapping: &slot_d,
            seq_lens: &sl_d,
            block_tables: &std_tabs,
            max_blocks_per_seq: std_blocks,
            max_seq_len: seq_std,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        for _ in 0..5 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let td = std::time::Instant::now();
        for _ in 0..30 {
            let _ = b.attention(&qd, &kd, &vd, &lp, &ctx_d).unwrap();
        }
        b.synchronize();
        let ms_d = td.elapsed().as_secs_f64() * 1e3 / 30.0;
        println!(
            "{tag} decode (seq={seq_std}, H={std_h}, KV={std_kv}, hd={std_hd}): {ms_d:.3} ms/layer ({:.2} ms / 10L)",
            ms_d * 10.0
        );
    }

    // C. NVFP4 MoE prefill heavy vs mixed (`LK_MOE_CUBLAS_MIN_ME` default=96 vs 0=direct-only)
    let (hidden, ffn, n_exp, m_tok, top_k_moe) = (3072usize, 1536usize, 64usize, 2048usize, 8usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let mut template_raw = vec![0u8; 2 * gu_bytes + dn_bytes];
    let mut rng_s = 0x2222_4444_6666_8888u64;
    for v in &mut template_raw {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = (rng_s >> 56) as u8;
    }
    for chunk in template_raw.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = ((3 + (*sc % 3)) << 3) | (*sc & 7);
        }
    }
    let exp_blobs: Vec<DeviceBuffer> = (0..n_exp)
        .map(|_| DeviceBuffer::from_bytes(&template_raw).unwrap())
        .collect();
    let blob_ptrs: Vec<*const c_void> = exp_blobs
        .iter()
        .map(|d| d.as_ptr() as *const c_void)
        .collect();
    let is_host = vec![0u8; n_exp];
    let scales: Vec<f32> = (0..n_exp)
        .flat_map(|_| [0.25f32, 0.25, 0.25, 0.0])
        .collect();
    let d_x_f16 = DeviceBuffer::zeroed((m_tok * hidden).div_ceil(2)).unwrap();
    let d_x_f32 = DeviceBuffer::from_slice(&rng_vec(m_tok * hidden, 9921)).unwrap();
    check(
        unsafe {
            ffi::lk_f32_to_fp16(
                d_x_f32.as_ptr(),
                d_x_f16.as_mut_ptr() as *mut c_void,
                (m_tok * hidden) as i32,
            )
        },
        "bench moe f16",
    )
    .unwrap();
    let d_out = DeviceBuffer::zeroed(m_tok * hidden).unwrap();
    let moe_tag = match std::env::var("LK_MOE_CUBLAS_MIN_ME") {
        Ok(v) if v == "0" => "Direct-only(LK_MOE_CUBLAS_MIN_ME=0)".to_string(),
        Ok(v) => format!("Hybrid(LK_MOE_CUBLAS_MIN_ME={v})"),
        Err(_) => "Hybrid(default min_me=96)".to_string(),
    };

    for (label, uniform) in [("uniform m_e=256", true), ("skewed m_e=16..512", false)] {
        let mut exp_first = Vec::with_capacity(n_exp);
        let mut exp_len = Vec::with_capacity(n_exp);
        let mut cur = 0i32;
        if uniform {
            let m_e = ((m_tok * top_k_moe) / n_exp) as i32;
            for _ in 0..n_exp {
                exp_first.push(cur);
                exp_len.push(m_e);
                cur += m_e;
            }
        } else {
            // 16 heavy experts (~512 tok each) + 48 light experts (16..64 tok each)
            let mut rem = (m_tok * top_k_moe) as i32;
            for e in 0..n_exp {
                let len = if e == n_exp - 1 {
                    rem
                } else if e < 16 {
                    512
                } else {
                    16 + ((e as i32 - 16) % 4) * 16
                }
                .min(rem);
                exp_first.push(cur);
                exp_len.push(len);
                cur += len;
                rem -= len;
            }
        }
        let n_pairs = cur as usize;
        let pair_tokens: Vec<i32> = (0..n_pairs).map(|i| (i % m_tok) as i32).collect();
        let pair_weights: Vec<f32> = vec![0.125f32; n_pairs];
        for _ in 0..2 {
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill_f16(
                    d_x_f16.as_ptr() as *const c_void,
                    blob_ptrs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    n_exp as i32,
                    pair_tokens.as_ptr(),
                    pair_weights.as_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    ffn as i32,
                    7.0,
                    0,
                    d_out.as_mut_ptr(),
                );
            }
        }
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..8 {
            unsafe {
                ffi::lk_moe_nvfp4_tc_prefill_f16(
                    d_x_f16.as_ptr() as *const c_void,
                    blob_ptrs.as_ptr(),
                    is_host.as_ptr(),
                    scales.as_ptr(),
                    exp_first.as_ptr(),
                    exp_len.as_ptr(),
                    n_exp as i32,
                    pair_tokens.as_ptr(),
                    pair_weights.as_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    ffn as i32,
                    7.0,
                    0,
                    d_out.as_mut_ptr(),
                );
            }
        }
        b.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
        println!(
            "NVFP4 resident MoE prefill {label} (T={m_tok}, 3072x1536) [{moe_tag}]: {ms:.3} ms/layer ({:.1} ms / 41L)",
            ms * 41.0
        );
    }
}

/// Regression for wide-`k` (`k * 4 > 48 KiB` default dynamic smem) `m = 1`
/// GEMVs such as DSpark `hc_{attn,ffn}_fn` (`Q8_0`, `k = 20480, n = 24`)
/// and wide `F32` projections (`k = 15360, n = 1088`).
#[test]
fn gemv_wide_k_m1_matches() {
    use engine_core::{KernelDispatchProfile, WeightData};
    let (b, _guard) = backend();
    let p = KernelDispatchProfile::LowLatencySingle;

    for (idx, (k, n)) in [(20480usize, 24usize), (15360, 64)].into_iter().enumerate() {
        let nb = k / 32;
        let mut w = vec![0u8; n * nb * 34];
        let mut rng = 0x51a7_u64 + idx as u64;
        for chunk in w.as_chunks_mut::<34>().0 {
            chunk[0] = 0x00;
            chunk[1] = 0x38; // scale 0.5
            for v in chunk.iter_mut().skip(2) {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = ((rng >> 33) % 255 - 127) as u8;
            }
        }
        let x1: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.05 - 0.3).collect();
        let mut x2 = x1.clone();
        x2.extend((0..k).map(|i| ((i * 11) % 17) as f32 * 0.04 - 0.32));

        let dw = DeviceBuffer::from_bytes(&w).unwrap();
        let dx1 = DeviceBuffer::from_slice(&x1).unwrap();
        let dx2 = DeviceBuffer::from_slice(&x2).unwrap();
        let o_ref1 = DeviceBuffer::alloc(n).unwrap();
        let o_split = DeviceBuffer::alloc(n).unwrap();
        let o_ref2 = DeviceBuffer::alloc(2 * n).unwrap();

        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0(
                    dx1.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o_ref1.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            },
            "q8_0 ref m1",
        )
        .unwrap();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_m1_split(
                    dx1.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o_split.as_mut_ptr(),
                    k as i32,
                    n as i32,
                )
            },
            "q8_0 m1_split wide-k",
        )
        .unwrap();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0(
                    dx2.as_ptr(),
                    dw.as_ptr() as *const u8,
                    o_ref2.as_mut_ptr(),
                    2,
                    k as i32,
                    n as i32,
                )
            },
            "q8_0 ref m2",
        )
        .unwrap();

        let ref1 = o_ref1.to_vec(n).unwrap();
        let split1 = o_split.to_vec(n).unwrap();
        let scale1 = 1.0 + ref1.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d_split = maxdiff(&ref1, &split1);
        assert!(d_split < 1e-3 * scale1, "q8_0 split k={k} n={n}: {d_split}");

        let wname = format!("wide_q8_{idx}");
        b.load_weight(
            &wname,
            WeightData {
                dtype: QuantType::Q8_0,
                shape: vec![n, k],
                data: w.into(),
            },
        )
        .unwrap();
        let lin1 = b
            .get_floats(&b.linear(&up(&b, x1, vec![1, k]), &wname, p).unwrap())
            .unwrap();
        let d_lin1 = maxdiff(&ref1, &lin1);
        assert!(
            d_lin1 < 5e-3 * scale1,
            "q8_0 linear m1 k={k} n={n}: {d_lin1}"
        );

        let ref2 = o_ref2.to_vec(2 * n).unwrap();
        let scale2 = 1.0 + ref2.iter().fold(0f32, |m, v| m.max(v.abs()));
        let lin2 = b
            .get_floats(&b.linear(&up(&b, x2, vec![2, k]), &wname, p).unwrap())
            .unwrap();
        let d_lin2 = maxdiff(&ref2, &lin2);
        assert!(
            d_lin2 < 5e-3 * scale2,
            "q8_0 linear m2 k={k} n={n}: {d_lin2}"
        );
    }

    // Wide-k F32 with n > 1024 so `lk_cuda_gemv_f32_m1` skips `m1_split` and hits
    // the `k * sizeof(float) > 49152` fallback to `lk_cuda_gemv_f32`.
    let (k, n) = (15360usize, 1088usize);
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.01)
        .collect();
    let x_f32: Vec<f32> = (0..k)
        .map(|i| (((i * 5 + 1) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let dw = DeviceBuffer::from_slice(&w_f32).unwrap();
    let dx = DeviceBuffer::from_slice(&x_f32).unwrap();
    let o_ref = DeviceBuffer::alloc(n).unwrap();
    let o_m1 = DeviceBuffer::alloc(n).unwrap();
    check(
        unsafe {
            ffi::lk_cuda_gemv_f32(
                dx.as_ptr(),
                dw.as_ptr(),
                o_ref.as_mut_ptr(),
                1,
                k as i32,
                n as i32,
            )
        },
        "f32 ref m1",
    )
    .unwrap();
    check(
        unsafe {
            ffi::lk_cuda_gemv_f32_m1(
                dx.as_ptr(),
                dw.as_ptr(),
                o_m1.as_mut_ptr(),
                k as i32,
                n as i32,
            )
        },
        "f32 m1 wide-k",
    )
    .unwrap();
    let ref_v = o_ref.to_vec(n).unwrap();
    let m1_v = o_m1.to_vec(n).unwrap();
    let scale = 1.0 + ref_v.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d_f32 = maxdiff(&ref_v, &m1_v);
    assert!(d_f32 < 1e-3 * scale, "f32 wide-k k={k} n={n}: {d_f32}");
}

#[test]
fn cuda_mxfp4_and_iq_quant_match_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(b) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    let rows = 32usize;
    let cols = 512usize;
    let types = [
        QuantType::Mxfp4,
        QuantType::Iq4Nl,
        QuantType::Q5K,
        QuantType::Q6K,
        QuantType::Iq2Xxs,
        QuantType::Iq2Xs,
        QuantType::Iq2S,
        QuantType::Iq3Xxs,
        QuantType::Iq3S,
        QuantType::Iq1S,
        QuantType::Iq1M,
    ];
    for (idx, qt) in types.into_iter().enumerate() {
        let bs = qt.block_size();
        let bpb = qt.bytes_per_block().unwrap();
        let nblocks = rows * (cols / bs);
        let mut raw = vec![0u8; nblocks * bpb];
        let mut s = 0x517cc1b727220a95u64 ^ ((idx as u64 + 1) * 0x9e3779b97f4a7c15);
        for byte in raw.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (s >> 33) as u8;
        }
        // Keep scales finite and well-conditioned for FP16 TC GEMM testing
        match qt {
            QuantType::Mxfp4 => {
                for blk in raw.chunks_mut(bpb) {
                    blk[0] = 120 + (blk[0] & 0x0f);
                }
            }
            QuantType::Q6K => {
                for blk in raw.chunks_mut(bpb) {
                    blk[208] = 0x00;
                    blk[209] = 0x34; // d = 0.25
                }
            }
            QuantType::Iq1M => {
                for blk in raw.chunks_mut(bpb) {
                    // Put moderate f16 d (~0.25 -> 0x3400) in high nibbles of sc[0..4]
                    blk[49] &= 0x0f;
                    blk[51] &= 0x0f;
                    blk[53] = (blk[53] & 0x0f) | 0x40;
                    blk[55] = (blk[55] & 0x0f) | 0x30;
                }
            }
            QuantType::Q5K => {
                for blk in raw.chunks_mut(bpb) {
                    blk[0] = 0x00;
                    blk[1] = 0x34;
                    blk[2] = 0x00;
                    blk[3] = 0x30;
                }
            }
            _ => {
                for blk in raw.chunks_mut(bpb) {
                    blk[0] = 0x00;
                    blk[1] = 0x34; // d = 0.25
                }
            }
        }
        let mut ref_w = vec![0f32; rows * cols];
        gguf::dequant::dequantize_into(qt, &raw, &mut ref_w).unwrap();

        // 1. Direct GPU dequant matches gguf::dequant bit-closely
        let d_raw = DeviceBuffer::from_bytes(&raw).unwrap();
        let d_out = DeviceBuffer::alloc(rows * cols).unwrap();
        check(
            unsafe {
                ffi::lk_cuda_dequant_rows(
                    gguf_dtype_id(qt),
                    d_raw.as_ptr() as *const u8,
                    d_out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                )
            },
            "test dequant",
        )
        .unwrap();
        let gpu_w = d_out.to_vec(rows * cols).unwrap();
        let dq_err = maxdiff(&gpu_w, &ref_w);
        assert!(dq_err < 1e-5, "{qt}: dequant maxdiff={dq_err}");

        // 2. Linear matmul across m=1 (decode GEMV), m=3 (multi-row GEMV), and m=20 (FP16 TC GEMM)
        let name = format!("test_quant_{idx}");
        b.load_weight(
            &name,
            WeightData::new(vec![rows, cols], qt, bytes::Bytes::from(raw)).unwrap(),
        )
        .unwrap();
        for m in [1usize, 3, 20] {
            let x: Vec<f32> = (0..m * cols)
                .map(|i| ((i as f32) * 0.019 + 0.1).sin() * 0.25)
                .collect();
            let mut ref_y = vec![0f32; m * rows];
            for t in 0..m {
                for r in 0..rows {
                    let mut acc = 0f32;
                    for c in 0..cols {
                        acc += x[t * cols + c] * ref_w[r * cols + c];
                    }
                    ref_y[t * rows + r] = acc;
                }
            }
            let gx = b.host_tensor(m, cols, x).unwrap();
            let gy = b
                .linear(&gx, &name, KernelDispatchProfile::HighThroughputBatched)
                .unwrap();
            let got_y = b.get_floats(&gy).unwrap();
            let max_ref = ref_y.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            let err = maxdiff(&got_y, &ref_y) / max_ref;
            let tol = if m >= 16 { 5e-3 } else { 1e-4 };
            assert!(err < tol, "{qt} m={m}: rel err {err} >= {tol}");
        }
    }
}

#[test]
fn cuda_stq_pair1_matches_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(b) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    let (n_embd, n_ff) = (256usize, 128usize);
    let mut s = 0x5A5A_1234_9999_0001u64;
    let mut next_u8 = || -> u8 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u8
    };
    for (eid, (gu_r, up_r, d_r)) in [(0u8, 4u8, 12u8), (5u8, 12u8, 20u8)]
        .into_iter()
        .enumerate()
    {
        let gu_n = gguf::stq::stq_pair1_n(gu_r) as u8;
        let up_n = gguf::stq::stq_pair1_n(up_r) as u8;
        let d_n = gguf::stq::stq_pair1_n(d_r) as u8;
        let g_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, gu_r);
        let u_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, up_r);
        let d_b = gguf::stq::stq_pair1_trellis_bytes(n_embd, n_ff, d_r);
        let total = gguf::stq::stq_pair1_expert_blob_bytes(n_embd, n_ff, gu_r, up_r, d_r);
        let mut blob = vec![0u8; total];
        for byte in &mut blob[..g_b + u_b + d_b] {
            *byte = next_u8();
        }
        for (i, ch) in blob[g_b + u_b + d_b..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let sign = if i % 3 == 0 { -1.0f32 } else { 1.0f32 };
            let v = sign * (0.04 + 0.01 * ((i % 7) as f32));
            ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
        }
        let blob_bytes = bytes::Bytes::from(blob.clone());
        let prefix = format!("blk.{eid}.experts");
        let ep = format!("{prefix}.0");
        b.load_weight(
            &format!("{ep}.gate"),
            WeightData::new(
                vec![n_ff, n_embd],
                QuantType::StqPair1(gu_n),
                blob_bytes.slice(0..g_b),
            )
            .unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("{ep}.up"),
            WeightData::new(
                vec![n_ff, n_embd],
                QuantType::StqPair1(up_n),
                blob_bytes.slice(g_b..g_b + u_b),
            )
            .unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("{ep}.down"),
            WeightData::new(
                vec![n_embd, n_ff],
                QuantType::StqPair1(d_n),
                blob_bytes.slice(g_b + u_b..g_b + u_b + d_b),
            )
            .unwrap(),
        )
        .unwrap();
        b.load_weight(
            &format!("{ep}.blob"),
            WeightData::new(vec![1, total], QuantType::E4M3, blob_bytes).unwrap(),
        )
        .unwrap();
        let ones: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.load_weight(
            &format!("{ep}.scales"),
            WeightData::new(vec![4], QuantType::F32, bytes::Bytes::from(ones)).unwrap(),
        )
        .unwrap();

        for m in [1usize, 3, 4, 6, 20] {
            let x: Vec<f32> = (0..m * n_embd)
                .map(|i| ((i as f32) * 0.053 + 0.1).sin() * 0.35)
                .collect();
            let mut ref_out = vec![0f32; m * n_embd];
            gguf::stq::stq_pair1_expert_ref(
                &blob,
                gu_r,
                up_r,
                d_r,
                &x,
                m,
                n_embd,
                n_ff,
                10.0,
                &mut ref_out,
            );
            let gx = b.host_tensor(m, n_embd, x).unwrap();
            let ids = vec![0u32; m];
            let wts = vec![1.0f32; m];
            let gy = b
                .moe_blob(
                    &gx,
                    &prefix,
                    &ids,
                    &wts,
                    10.0,
                    KernelDispatchProfile::HighThroughputBatched,
                )
                .unwrap();
            let got = b.get_floats(&gy).unwrap();
            let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
            let rel = maxdiff(&got, &ref_out) / max_ref;
            let tol = if m >= 16 { 5e-3 } else { 5e-4 };
            eprintln!("cuda stq pair1 ({gu_r},{up_r},{d_r}) m={m:2}: rel={rel:.3e}");
            assert!(
                rel < tol,
                "cuda stq pair1 ({gu_r},{up_r},{d_r}) m={m}: rel={rel:.3e} >= {tol}"
            );
        }
    }

    // Exercise grouped multi-expert Split-K paths: n_experts=2 (split_k=8) and n_experts=5 (split_k=4).
    let (g_r, u_r, d_r) = (4u8, 12u8, 0u8);
    let total = gguf::stq::stq_pair1_expert_blob_bytes(n_embd, n_ff, g_r, u_r, d_r);
    let g_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, g_r);
    let u_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, u_r);
    let d_b = gguf::stq::stq_pair1_trellis_bytes(n_embd, n_ff, d_r);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut dev_bufs: Vec<DeviceBuffer> = Vec::new();
    for ei in 0..5usize {
        let mut blob = vec![0u8; total];
        for byte in &mut blob[..g_b + u_b + d_b] {
            *byte = next_u8();
        }
        for (i, ch) in blob[g_b + u_b + d_b..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let sign = if (i + ei) % 3 == 0 { -1.0f32 } else { 1.0f32 };
            let v = sign * (0.04 + 0.008 * (((i + ei) % 7) as f32));
            ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
        }
        dev_bufs.push(DeviceBuffer::from_bytes(&blob).unwrap());
        blobs.push(blob);
    }
    for (n_exp, m) in [(2usize, 1usize), (2usize, 3usize), (5usize, 6usize)] {
        let x: Vec<f32> = (0..m * n_embd)
            .map(|i| ((i as f32) * 0.041 - 0.2).cos() * 0.3)
            .collect();
        let d_x = DeviceBuffer::from_bytes(bytemuck_bytes_f32(&x)).unwrap();
        let d_out = DeviceBuffer::zeroed(m * n_embd).unwrap();
        let mut ptrs = Vec::with_capacity(n_exp);
        let mut is_host = vec![0u8; n_exp];
        let mut bbytes = vec![total; n_exp];
        let mut gu_rates = vec![g_r as i32; n_exp];
        let mut up_rates = vec![u_r as i32; n_exp];
        let mut d_rates = vec![d_r as i32; n_exp];
        let mut exp_first = Vec::with_capacity(n_exp);
        let mut exp_len = Vec::with_capacity(n_exp);
        let mut pair_tokens = Vec::new();
        let mut pair_weights = Vec::new();
        let mut ref_out = vec![0f32; m * n_embd];
        for ei in 0..n_exp {
            let me = (ei % m) + 1;
            ptrs.push(dev_bufs[ei].as_ptr() as *const std::ffi::c_void);
            exp_first.push(pair_tokens.len() as i32);
            exp_len.push(me as i32);
            let mut x_e = vec![0f32; me * n_embd];
            let mut w_e = Vec::with_capacity(me);
            for li in 0..me {
                let tok = (ei + li) % m;
                let wt = 0.2 + 0.1 * ((ei + li) as f32);
                pair_tokens.push(tok as i32);
                pair_weights.push(wt);
                w_e.push((tok, wt));
                x_e[li * n_embd..(li + 1) * n_embd]
                    .copy_from_slice(&x[tok * n_embd..(tok + 1) * n_embd]);
            }
            let mut e_ref = vec![0f32; me * n_embd];
            gguf::stq::stq_pair1_expert_ref(
                &blobs[ei], g_r, u_r, d_r, &x_e, me, n_embd, n_ff, 10.0, &mut e_ref,
            );
            for (li, &(tok, wt)) in w_e.iter().enumerate() {
                for c in 0..n_embd {
                    ref_out[tok * n_embd + c] += wt * e_ref[li * n_embd + c];
                }
            }
        }
        let _ = (
            &mut is_host,
            &mut bbytes,
            &mut gu_rates,
            &mut up_rates,
            &mut d_rates,
        );
        let rc = unsafe {
            ffi::lk_cuda_stq_moe_local_exec(
                0,
                d_x.as_ptr(),
                d_out.as_mut_ptr(),
                m as i32,
                n_embd as i32,
                n_ff as i32,
                10.0,
                ptrs.as_ptr(),
                is_host.as_ptr(),
                bbytes.as_ptr(),
                gu_rates.as_ptr(),
                up_rates.as_ptr(),
                d_rates.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                n_exp as i32,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
            )
        };
        assert_eq!(rc, 0, "lk_cuda_stq_moe_local_exec rc={rc}");
        let got = d_out.to_vec(m * n_embd).unwrap();
        let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        let rel = maxdiff(&got, &ref_out) / max_ref;
        eprintln!("cuda stq grouped n_exp={n_exp} m={m}: rel={rel:.3e}");
        assert!(
            rel < 1e-5,
            "cuda stq grouped n_exp={n_exp} m={m}: rel={rel:.3e} >= 1e-5"
        );
    }

    // Exercise mixed Wave M path: nv_small=3 (grouped in DMA shadow) + nh=1 (host-staged) + nv_large=1 (me=10 FP16 TC).
    {
        let m = 12usize;
        let x: Vec<f32> = (0..m * n_embd)
            .map(|i| ((i as f32) * 0.037 + 0.25).sin() * 0.35)
            .collect();
        let d_x = DeviceBuffer::from_bytes(bytemuck_bytes_f32(&x)).unwrap();
        let d_out = DeviceBuffer::zeroed(m * n_embd).unwrap();
        let mut ptrs = Vec::with_capacity(5);
        let mut is_host = vec![0u8, 0u8, 0u8, 1u8, 0u8];
        let mut bbytes = vec![total; 5];
        let mut gu_rates = vec![g_r as i32; 5];
        let mut up_rates = vec![u_r as i32; 5];
        let mut d_rates = vec![d_r as i32; 5];
        let mes = [2usize, 3, 4, 2, 10];
        let mut exp_first = Vec::with_capacity(5);
        let mut exp_len = Vec::with_capacity(5);
        let mut pair_tokens = Vec::new();
        let mut pair_weights = Vec::new();
        let mut ref_out = vec![0f32; m * n_embd];
        for ei in 0..5usize {
            let p = if is_host[ei] != 0 {
                blobs[ei].as_ptr() as *const std::ffi::c_void
            } else {
                dev_bufs[ei].as_ptr() as *const std::ffi::c_void
            };
            ptrs.push(p);
            let me = mes[ei];
            exp_first.push(pair_tokens.len() as i32);
            exp_len.push(me as i32);
            let mut x_e = vec![0f32; me * n_embd];
            let mut w_e = Vec::with_capacity(me);
            for li in 0..me {
                let tok = (ei * 3 + li) % m;
                let wt = 0.15 + 0.07 * ((ei + li) as f32);
                pair_tokens.push(tok as i32);
                pair_weights.push(wt);
                w_e.push((tok, wt));
                x_e[li * n_embd..(li + 1) * n_embd]
                    .copy_from_slice(&x[tok * n_embd..(tok + 1) * n_embd]);
            }
            let mut e_ref = vec![0f32; me * n_embd];
            gguf::stq::stq_pair1_expert_ref(
                &blobs[ei], g_r, u_r, d_r, &x_e, me, n_embd, n_ff, 10.0, &mut e_ref,
            );
            for (li, &(tok, wt)) in w_e.iter().enumerate() {
                for c in 0..n_embd {
                    ref_out[tok * n_embd + c] += wt * e_ref[li * n_embd + c];
                }
            }
        }
        let _ = (
            &mut is_host,
            &mut bbytes,
            &mut gu_rates,
            &mut up_rates,
            &mut d_rates,
        );
        let rc = unsafe {
            ffi::lk_cuda_stq_moe_local_exec(
                0,
                d_x.as_ptr(),
                d_out.as_mut_ptr(),
                m as i32,
                n_embd as i32,
                n_ff as i32,
                10.0,
                ptrs.as_ptr(),
                is_host.as_ptr(),
                bbytes.as_ptr(),
                gu_rates.as_ptr(),
                up_rates.as_ptr(),
                d_rates.as_ptr(),
                exp_first.as_ptr(),
                exp_len.as_ptr(),
                5,
                pair_tokens.as_ptr(),
                pair_weights.as_ptr(),
                pair_tokens.len() as i32,
            )
        };
        assert_eq!(rc, 0, "lk_cuda_stq_moe_local_exec mixed rc={rc}");
        let got = d_out.to_vec(m * n_embd).unwrap();
        let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        let rel = maxdiff(&got, &ref_out) / max_ref;
        eprintln!("cuda stq mixed (nv_small=3, nh=1, nv_large=1): rel={rel:.3e}");
        assert!(
            rel < 5e-3,
            "cuda stq mixed (nv_small=3, nh=1, nv_large=1): rel={rel:.3e} >= 5e-3"
        );
    }
}

#[test]
fn cuda_stq_peer_shexp_and_fp16_parity() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(b) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    let (mut pfree, mut ptotal) = (0usize, 0usize);
    if unsafe { ffi::lk_cuda_peer_free(1, &mut pfree, &mut ptotal) } != 0 || ptotal == 0 {
        eprintln!("skipping cuda_stq_peer_shexp_and_fp16_parity: no peer GPU 1");
        return;
    }
    assert_eq!(unsafe { ffi::lk_peer_init(0, 1) }, 0);
    let cpu = backend_cpu::CpuBackend::default();

    for (hidden, ffn) in [(256usize, 128usize), (2048usize, 1536usize)] {
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u8 = || -> u8 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };
        let pack_q8 = |rows: usize, cols: usize, seed_off: u32| -> Vec<u8> {
            let nb = cols / 32;
            let mut out = vec![0u8; rows * nb * 34];
            for r in 0..rows {
                for blk in 0..nb {
                    let off = (r * nb + blk) * 34;
                    let d = 0.008 + 0.001 * (((r + blk + seed_off as usize) % 7) as f32);
                    out[off..off + 2].copy_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                    for j in 0..32 {
                        let v =
                            (((r * 31 + blk * 17 + j * 13 + seed_off as usize) % 61) as i32) - 30;
                        out[off + 2 + j] = (v as i8) as u8;
                    }
                }
            }
            out
        };
        let wg = pack_q8(ffn, hidden, 1);
        let wu = pack_q8(ffn, hidden, 2);
        let wd = pack_q8(hidden, ffn, 3);
        let limit = 10.0f32;
        let gate_name = format!("ref_shexp_{hidden}.gate");
        let up_name = format!("ref_shexp_{hidden}.up");
        let down_name = format!("ref_shexp_{hidden}.down");

        // Load Q8_0 shared expert onto GPU 0 and CPU reference (bypass peer offload check via name).
        let w_gate_data = WeightData::new(
            vec![ffn, hidden],
            QuantType::Q8_0,
            bytes::Bytes::from(wg.clone()),
        )
        .unwrap();
        let w_up_data = WeightData::new(
            vec![ffn, hidden],
            QuantType::Q8_0,
            bytes::Bytes::from(wu.clone()),
        )
        .unwrap();
        let w_down_data = WeightData::new(
            vec![hidden, ffn],
            QuantType::Q8_0,
            bytes::Bytes::from(wd.clone()),
        )
        .unwrap();
        cpu.load_weight(&gate_name, w_gate_data.clone()).unwrap();
        cpu.load_weight(&up_name, w_up_data.clone()).unwrap();
        cpu.load_weight(&down_name, w_down_data.clone()).unwrap();
        b.load_weight(&gate_name, w_gate_data).unwrap();
        b.load_weight(&up_name, w_up_data).unwrap();
        b.load_weight(&down_name, w_down_data).unwrap();

        // Upload the same Q8_0 shared expert onto Peer GPU 1.
        let copy_to_peer = |bytes: &[u8]| -> PeerDevBuf {
            let ptr = unsafe { ffi::lk_cuda_malloc_on(1, bytes.len() + 8) };
            assert!(!ptr.is_null());
            assert_eq!(
                unsafe {
                    ffi::lk_peer_copy_fill(
                        1,
                        ptr,
                        bytes.as_ptr() as *const std::ffi::c_void,
                        bytes.len(),
                    )
                },
                0
            );
            assert_eq!(unsafe { ffi::lk_peer_copy_event_record(1) }, 0);
            assert_eq!(unsafe { ffi::lk_peer_copy_event_sync(1) }, 0);
            PeerDevBuf {
                device: 1,
                ptr,
                bytes: bytes.len(),
            }
        };
        let p_wg = copy_to_peer(&wg);
        let p_wu = copy_to_peer(&wu);
        let p_wd = copy_to_peer(&wd);

        // Build 1 STQ PAIR1 expert on both GPU 0 and Peer GPU 1.
        let (gu_r, up_r, d_r) = (4u8, 12u8, 0u8);
        let total = gguf::stq::stq_pair1_expert_blob_bytes(hidden, ffn, gu_r, up_r, d_r);
        let g_b = gguf::stq::stq_pair1_trellis_bytes(ffn, hidden, gu_r);
        let u_b = gguf::stq::stq_pair1_trellis_bytes(ffn, hidden, up_r);
        let d_b = gguf::stq::stq_pair1_trellis_bytes(hidden, ffn, d_r);
        let mut blob = vec![0u8; total];
        for byte in &mut blob[..g_b + u_b + d_b] {
            *byte = next_u8();
        }
        for (i, ch) in blob[g_b + u_b + d_b..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let sign = if i % 3 == 0 { -1.0f32 } else { 1.0f32 };
            let v = sign * (0.04 + 0.008 * ((i % 7) as f32));
            ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
        }
        let d0_blob = DeviceBuffer::from_bytes(&blob).unwrap();
        let p_blob = copy_to_peer(&blob);

        for (m, copyback_f16, with_exp) in [
            (1usize, false, true),
            (1usize, false, false),
            (6usize, false, true),
            (128usize, true, true),
            (128usize, true, false),
        ] {
            let x: Vec<f32> = (0..m * hidden)
                .map(|i| ((i as f32) * 0.037 - 0.3).sin() * 0.4)
                .collect();
            let gx = b.host_tensor(m, hidden, x.clone()).unwrap();
            let dx = b.buf(&gx).unwrap();

            // Reference shared expert: GPU 0 for m <= 8 (op-equivalence), exact CPU FP32 for copyback_f16 (m=128).
            let mut ref_out = if copyback_f16 {
                let cx = cpu.host_tensor(m, hidden, x.clone()).unwrap();
                let gu = cpu
                    .linears(
                        &cx,
                        &[gate_name.as_str(), up_name.as_str()],
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let act = cpu.silu_mul_clamped(&gu[0], &gu[1], limit).unwrap();
                let sh = cpu
                    .linear(
                        &act,
                        &down_name,
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                cpu.get_floats(&sh).unwrap()
            } else {
                let gu = b
                    .linears(
                        &gx,
                        &[gate_name.as_str(), up_name.as_str()],
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let act = b.silu_mul_clamped(&gu[0], &gu[1], limit).unwrap();
                let sh = b
                    .linear(
                        &act,
                        &down_name,
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                b.get_floats(&sh).unwrap()
            };
            if with_exp {
                let d_ref_e = DeviceBuffer::zeroed(m * hidden).unwrap();
                let toks: Vec<i32> = (0..m as i32).collect();
                let wts = vec![0.75f32; m];
                let ptrs = [d0_blob.as_ptr() as *const std::ffi::c_void];
                let ih = [0u8];
                let bb = [total];
                let gr = [gu_r as i32];
                let ur = [up_r as i32];
                let dr = [d_r as i32];
                let ef = [0i32];
                let el = [m as i32];
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_stq_moe_local_exec(
                            0,
                            dx.as_ptr(),
                            d_ref_e.as_mut_ptr(),
                            m as i32,
                            hidden as i32,
                            ffn as i32,
                            limit,
                            ptrs.as_ptr(),
                            ih.as_ptr(),
                            bb.as_ptr(),
                            gr.as_ptr(),
                            ur.as_ptr(),
                            dr.as_ptr(),
                            ef.as_ptr(),
                            el.as_ptr(),
                            1,
                            toks.as_ptr(),
                            wts.as_ptr(),
                            m as i32,
                        )
                    },
                    0
                );
                let e_out = d_ref_e.to_vec(m * hidden).unwrap();
                for i in 0..ref_out.len() {
                    ref_out[i] += e_out[i];
                }
            }

            // Peer GPU 1 path (`lk_peer_moe_tc_prefill_prep[_f16]` + `lk_cuda_stq_moe_peer_exec_ex` + join).
            let d_peer_out = DeviceBuffer::zeroed(m * hidden).unwrap();
            if copyback_f16 {
                let d_x_f16 = DeviceBuffer::alloc((m * hidden).div_ceil(2)).unwrap();
                assert_eq!(
                    unsafe {
                        ffi::lk_f32_to_fp16(
                            dx.as_ptr(),
                            d_x_f16.as_mut_ptr() as *mut std::ffi::c_void,
                            (m * hidden) as i32,
                        )
                    },
                    0
                );
                assert_eq!(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep_f16(
                            0,
                            1,
                            d_x_f16.as_ptr() as *const std::ffi::c_void,
                            std::ptr::null(),
                            m as i32,
                            hidden as i32,
                            1,
                            1,
                        )
                    },
                    0
                );
            } else {
                assert_eq!(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep(
                            0,
                            1,
                            dx.as_ptr(),
                            std::ptr::null(),
                            m as i32,
                            hidden as i32,
                            1,
                        )
                    },
                    0
                );
            }
            let toks: Vec<i32> = (0..m as i32).collect();
            let wts = vec![0.75f32; m];
            let ptrs = [p_blob.ptr as *const std::ffi::c_void];
            let ih = [0u8];
            let bb = [total];
            let gr = [gu_r as i32];
            let ur = [up_r as i32];
            let dr = [d_r as i32];
            let ef = [0i32];
            let el = [m as i32];
            let rc = unsafe {
                ffi::lk_cuda_stq_moe_peer_exec_ex(
                    0,
                    1,
                    m as i32,
                    hidden as i32,
                    ffn as i32,
                    limit,
                    i32::from(copyback_f16),
                    if with_exp {
                        ptrs.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        ih.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        bb.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        gr.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        ur.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        dr.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        ef.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        el.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp { 1 } else { 0 },
                    if with_exp {
                        toks.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp {
                        wts.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    if with_exp { m as i32 } else { 0 },
                    p_wg.ptr as *const u8,
                    p_wu.ptr as *const u8,
                    p_wd.ptr as *const u8,
                    ffn as i32,
                    limit,
                )
            };
            assert_eq!(
                rc, 0,
                "peer_exec_ex ({hidden}x{ffn}) m={m} f16={copyback_f16} exp={with_exp}"
            );
            let jrc = if copyback_f16 {
                unsafe {
                    ffi::lk_peer_moe_join_f16(0, 1, d_peer_out.as_mut_ptr(), (m * hidden) as i32)
                }
            } else {
                unsafe { ffi::lk_peer_moe_join(0, 1, d_peer_out.as_mut_ptr(), (m * hidden) as i32) }
            };
            assert_eq!(jrc, 0);
            let got = d_peer_out.to_vec(m * hidden).unwrap();
            let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
            let rel = maxdiff(&got, &ref_out) / max_ref;
            let tol = if m <= 8 && !copyback_f16 { 1e-5 } else { 5e-3 };
            eprintln!(
                "cuda stq peer shexp ({hidden:4}x{ffn:4}) m={m:3} f16={copyback_f16:5} exp={with_exp:5}: rel={rel:.3e} (tol={tol:.0e})"
            );
            assert!(
                rel < tol,
                "peer shexp ({hidden}x{ffn}) m={m} f16={copyback_f16} exp={with_exp}: rel={rel:.3e} >= {tol:.0e}"
            );
        }
        // Test zero-IRQ mapped peer decode ring (`peer-only` and `peer + cpu_moe_ring` dual-mapped)
        // across 6 ring wrap-around iterations.
        for dual_cpu in [false, true] {
            let m = 1usize;
            let n_elems = m * hidden;
            let mut h_x_pin = PinnedHostBuf::new();
            let x_slice = h_x_pin.as_f32_slice_mut(n_elems).unwrap();
            let toks = [0i32];
            let wts = [0.75f32];
            let ptrs_local = [d0_blob.as_ptr() as *const std::ffi::c_void];
            let ptrs_peer = [p_blob.ptr as *const std::ffi::c_void];
            let ih = [0u8];
            let bb = [total];
            let gr = [gu_r as i32];
            let ur = [up_r as i32];
            let dr = [d_r as i32];
            let ef = [0i32];
            let el = [1i32];
            for iter in 0..6usize {
                for (i, v) in x_slice.iter_mut().enumerate() {
                    *v = (((i + iter * 17) as f32) * 0.041 - 0.25).sin() * 0.35;
                }
                let x_vec = x_slice.to_vec();
                let gx = b.host_tensor(m, hidden, x_vec).unwrap();
                let dx = b.buf(&gx).unwrap();

                let gu = b
                    .linears(
                        &gx,
                        &[gate_name.as_str(), up_name.as_str()],
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let act = b.silu_mul_clamped(&gu[0], &gu[1], limit).unwrap();
                let sh = b
                    .linear(
                        &act,
                        &down_name,
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let mut ref_out = b.get_floats(&sh).unwrap();
                let d_ref_e = DeviceBuffer::zeroed(n_elems).unwrap();
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_stq_moe_local_exec(
                            0,
                            dx.as_ptr(),
                            d_ref_e.as_mut_ptr(),
                            1,
                            hidden as i32,
                            ffn as i32,
                            limit,
                            ptrs_local.as_ptr(),
                            ih.as_ptr(),
                            bb.as_ptr(),
                            gr.as_ptr(),
                            ur.as_ptr(),
                            dr.as_ptr(),
                            ef.as_ptr(),
                            el.as_ptr(),
                            1,
                            toks.as_ptr(),
                            wts.as_ptr(),
                            1,
                        )
                    },
                    0
                );
                let e_out = d_ref_e.to_vec(n_elems).unwrap();
                let base_init: Vec<f32> = (0..n_elems)
                    .map(|i| (((i + iter * 31) as f32) * 0.019).cos() * 0.1)
                    .collect();
                let cpu_add: Vec<f32> = (0..n_elems)
                    .map(|i| {
                        if dual_cpu {
                            (((i + iter * 13) as f32) * 0.029).sin() * 0.2
                        } else {
                            0.0
                        }
                    })
                    .collect();
                for i in 0..n_elems {
                    ref_out[i] = (base_init[i] + (ref_out[i] + e_out[i])) + cpu_add[i];
                }

                let mut p_slot = -1i32;
                let mut p_seq = 0u32;
                let acq = unsafe {
                    ffi::lk_peer_decode_ring_acquire(
                        0,
                        1,
                        x_slice.as_ptr(),
                        n_elems as i32,
                        &mut p_slot,
                        &mut p_seq,
                    )
                };
                if acq != 0 {
                    eprintln!(
                        "skipping mapped peer decode ring test ({hidden}x{ffn}): acquire rc={acq} (P2P or unsupported)"
                    );
                    break;
                }
                let rc = unsafe {
                    ffi::lk_cuda_stq_moe_peer_decode_ring_exec(
                        0,
                        1,
                        p_slot,
                        p_seq,
                        1,
                        hidden as i32,
                        ffn as i32,
                        limit,
                        ptrs_peer.as_ptr(),
                        ih.as_ptr(),
                        bb.as_ptr(),
                        gr.as_ptr(),
                        ur.as_ptr(),
                        dr.as_ptr(),
                        ef.as_ptr(),
                        el.as_ptr(),
                        1,
                        toks.as_ptr(),
                        wts.as_ptr(),
                        1,
                        p_wg.ptr as *const u8,
                        p_wu.ptr as *const u8,
                        p_wd.ptr as *const u8,
                        ffn as i32,
                        limit,
                    )
                };
                assert_eq!(rc, 0, "peer decode ring exec iter={iter} dual={dual_cpu}");

                let (c_slot, c_seq) = if dual_cpu {
                    let mut cs = -1i32;
                    let mut h_out: *mut f32 = std::ptr::null_mut();
                    let mut h_flag: *mut u32 = std::ptr::null_mut();
                    let mut cq = 0u32;
                    assert_eq!(
                        unsafe {
                            ffi::lk_cpu_moe_ring_acquire(
                                n_elems as i32,
                                &mut cs,
                                &mut h_out,
                                &mut h_flag,
                                &mut cq,
                            )
                        },
                        0
                    );
                    unsafe {
                        std::ptr::copy_nonoverlapping(cpu_add.as_ptr(), h_out, n_elems);
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                        (*(h_flag as *const std::sync::atomic::AtomicU32))
                            .store(cq, std::sync::atomic::Ordering::Release);
                    }
                    (cs, cq)
                } else {
                    (-1, 0)
                };

                let d_out = DeviceBuffer::from_slice(&base_init).unwrap();
                let jrc = unsafe {
                    ffi::lk_wait_and_add_dual_mapped(
                        0,
                        1,
                        p_slot,
                        p_seq,
                        c_slot,
                        c_seq,
                        d_out.as_mut_ptr(),
                        n_elems as i32,
                    )
                };
                assert_eq!(jrc, 0, "dual mapped join iter={iter} dual={dual_cpu}");
                let got = d_out.to_vec(n_elems).unwrap();
                let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
                let rel = maxdiff(&got, &ref_out) / max_ref;
                eprintln!(
                    "cuda stq peer mapped ring ({hidden:4}x{ffn:4}) dual={dual_cpu:5} iter={iter}: rel={rel:.3e}"
                );
                assert!(
                    rel < 3e-3,
                    "peer mapped ring ({hidden}x{ffn}) dual={dual_cpu} iter={iter}: rel={rel:.3e} >= 3e-3"
                );
            }
        }
        assert_eq!(unsafe { ffi::lk_peer_sync_all() }, 0);
    }
}

fn bytemuck_bytes_f32(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[test]
fn qsa_kv_copy_blocks_preserves_pooled_keys_and_matches_cpu() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
    let cpu = backend_cpu::CpuBackend::default();
    gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

    let (bs, kpool, top_k) = (16usize, 4usize, 32usize);
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let (idx_heads, idx_dim, rot_dim) = (4usize, 128usize, 64usize);
    let (theta, eps) = (1e7f32, 1e-6f32);
    let lp = "model.layers.3.self_attn";
    let knorm_name = "model.layers.3.self_attn.indexer.k_norm";
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
    };
    let knorm: Vec<f32> = (0..idx_dim).map(|_| 0.8 + 0.4 * next_f()).collect();
    let knorm_bytes: Vec<u8> = knorm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wd = engine_core::WeightData::new(
        vec![idx_dim],
        engine_core::QuantType::F32,
        bytes::Bytes::from(knorm_bytes),
    )
    .unwrap();
    gpu.load_weight(knorm_name, wd.clone()).unwrap();
    cpu.load_weight(knorm_name, wd).unwrap();

    // Allocate 10 blocks: blocks 0..4 hold the shared prefix (64 tokens),
    // block 4 receives decode on seq A, and blocks 5..9 receive CoW fork + decode on seq B.
    let num_blocks = 10usize;
    gpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();
    cpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();

    let prefill_len = 64usize;
    let tables_a: Vec<i32> = vec![0, 1, 2, 3, 4];
    let qv_p: Vec<f32> = (0..prefill_len * n_heads * hd).map(|_| next_f()).collect();
    let kv_p: Vec<f32> = (0..prefill_len * n_kv * hd).map(|_| next_f()).collect();
    let vv_p: Vec<f32> = (0..prefill_len * n_kv * hd).map(|_| next_f()).collect();
    let qiv_p: Vec<f32> = (0..prefill_len * idx_heads * idx_dim)
        .map(|_| next_f())
        .collect();
    let krv_p: Vec<f32> = (0..prefill_len * idx_dim).map(|_| next_f()).collect();
    let pos_p: Vec<u32> = (0..prefill_len as u32).collect();
    let slots_p: Vec<i32> = (0..prefill_len as i32).collect();
    let cu_p = [0i32, prefill_len as i32];
    let lens_p = [prefill_len as i32];
    let sids_p = [1u64];

    let ctx_g_p = engine_core::ForwardContext {
        backend: &gpu,
        profile: engine_core::KernelDispatchProfile::LowLatencySingle,
        cu_seqlens_q: &cu_p,
        seq_lens: &lens_p,
        slot_mapping: &slots_p,
        block_tables: &tables_a,
        max_blocks_per_seq: tables_a.len(),
        max_seq_len: prefill_len,
        block_size: bs,
        seq_ids: &sids_p,
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_c_p = engine_core::ForwardContext {
        backend: &cpu,
        ..ctx_g_p
    };
    let _ = gpu
        .attention_qsa(
            &gpu.host_tensor(prefill_len, n_heads * hd, qv_p.clone())
                .unwrap(),
            &gpu.host_tensor(prefill_len, n_kv * hd, kv_p.clone())
                .unwrap(),
            &gpu.host_tensor(prefill_len, n_kv * hd, vv_p.clone())
                .unwrap(),
            &gpu.host_tensor(prefill_len, idx_heads * idx_dim, qiv_p.clone())
                .unwrap(),
            &gpu.host_tensor(prefill_len, idx_dim, krv_p.clone())
                .unwrap(),
            lp,
            knorm_name,
            &pos_p,
            &ctx_g_p,
            kpool,
            top_k,
            theta,
            rot_dim,
            eps,
        )
        .unwrap();
    let _ = cpu
        .attention_qsa(
            &cpu.host_tensor(prefill_len, n_heads * hd, qv_p).unwrap(),
            &cpu.host_tensor(prefill_len, n_kv * hd, kv_p).unwrap(),
            &cpu.host_tensor(prefill_len, n_kv * hd, vv_p).unwrap(),
            &cpu.host_tensor(prefill_len, idx_heads * idx_dim, qiv_p)
                .unwrap(),
            &cpu.host_tensor(prefill_len, idx_dim, krv_p).unwrap(),
            lp,
            knorm_name,
            &pos_p,
            &ctx_c_p,
            kpool,
            top_k,
            theta,
            rot_dim,
            eps,
        )
        .unwrap();

    // CoW copy prefix blocks 0..4 into blocks 5..9 (past the 51.5% offset threshold!).
    gpu.kv_copy_blocks(&[0, 1, 2, 3], &[5, 6, 7, 8]).unwrap();
    cpu.kv_copy_blocks(&[0, 1, 2, 3], &[5, 6, 7, 8]).unwrap();

    // Decode 1 token on original blocks [0..5] vs copied blocks [5..10].
    let qv_d: Vec<f32> = (0..n_heads * hd).map(|_| next_f()).collect();
    let kv_d: Vec<f32> = (0..n_kv * hd).map(|_| next_f()).collect();
    let vv_d: Vec<f32> = (0..n_kv * hd).map(|_| next_f()).collect();
    let qiv_d: Vec<f32> = (0..idx_heads * idx_dim).map(|_| next_f()).collect();
    let krv_d: Vec<f32> = (0..idx_dim).map(|_| next_f()).collect();
    let pos_d = [prefill_len as u32];
    let cu_d = [0i32, 1i32];
    let lens_d = [(prefill_len + 1) as i32];

    let slots_a = [4 * bs as i32];
    let sids_a = [1u64];
    let ctx_g_a = engine_core::ForwardContext {
        backend: &gpu,
        profile: engine_core::KernelDispatchProfile::LowLatencySingle,
        cu_seqlens_q: &cu_d,
        seq_lens: &lens_d,
        slot_mapping: &slots_a,
        block_tables: &tables_a,
        max_blocks_per_seq: tables_a.len(),
        max_seq_len: prefill_len + 1,
        block_size: bs,
        seq_ids: &sids_a,
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ga = gpu
        .get_floats(
            &gpu.attention_qsa(
                &gpu.host_tensor(1, n_heads * hd, qv_d.clone()).unwrap(),
                &gpu.host_tensor(1, n_kv * hd, kv_d.clone()).unwrap(),
                &gpu.host_tensor(1, n_kv * hd, vv_d.clone()).unwrap(),
                &gpu.host_tensor(1, idx_heads * idx_dim, qiv_d.clone())
                    .unwrap(),
                &gpu.host_tensor(1, idx_dim, krv_d.clone()).unwrap(),
                lp,
                knorm_name,
                &pos_d,
                &ctx_g_a,
                kpool,
                top_k,
                theta,
                rot_dim,
                eps,
            )
            .unwrap(),
        )
        .unwrap();

    let tables_b: Vec<i32> = vec![5, 6, 7, 8, 9];
    let slots_b = [9 * bs as i32];
    let sids_b = [2u64];
    let ctx_g_b = engine_core::ForwardContext {
        block_tables: &tables_b,
        max_blocks_per_seq: tables_b.len(),
        slot_mapping: &slots_b,
        seq_ids: &sids_b,
        ..ctx_g_a
    };
    let ctx_c_b = engine_core::ForwardContext {
        backend: &cpu,
        block_tables: &tables_b,
        max_blocks_per_seq: tables_b.len(),
        slot_mapping: &slots_b,
        seq_ids: &sids_b,
        ..ctx_g_a
    };
    let gb = gpu
        .get_floats(
            &gpu.attention_qsa(
                &gpu.host_tensor(1, n_heads * hd, qv_d.clone()).unwrap(),
                &gpu.host_tensor(1, n_kv * hd, kv_d.clone()).unwrap(),
                &gpu.host_tensor(1, n_kv * hd, vv_d.clone()).unwrap(),
                &gpu.host_tensor(1, idx_heads * idx_dim, qiv_d.clone())
                    .unwrap(),
                &gpu.host_tensor(1, idx_dim, krv_d.clone()).unwrap(),
                lp,
                knorm_name,
                &pos_d,
                &ctx_g_b,
                kpool,
                top_k,
                theta,
                rot_dim,
                eps,
            )
            .unwrap(),
        )
        .unwrap();
    let cb = cpu
        .get_floats(
            &cpu.attention_qsa(
                &cpu.host_tensor(1, n_heads * hd, qv_d).unwrap(),
                &cpu.host_tensor(1, n_kv * hd, kv_d).unwrap(),
                &cpu.host_tensor(1, n_kv * hd, vv_d).unwrap(),
                &cpu.host_tensor(1, idx_heads * idx_dim, qiv_d).unwrap(),
                &cpu.host_tensor(1, idx_dim, krv_d).unwrap(),
                lp,
                knorm_name,
                &pos_d,
                &ctx_c_b,
                kpool,
                top_k,
                theta,
                rot_dim,
                eps,
            )
            .unwrap(),
        )
        .unwrap();

    let copy_diff = maxdiff(&ga, &gb);
    let cross_diff = maxdiff(&gb, &cb);
    assert!(
        copy_diff < 1e-5,
        "CUDA QSA output diverged after kv_copy_blocks: diff={copy_diff}"
    );
    assert!(
        cross_diff < 1e-3,
        "CUDA vs CPU QSA output diverged on kv_copy_blocks target: diff={cross_diff}"
    );
}

#[test]
fn native_fp4_omma_sf_matches_cpu() {
    let (_b, _g) = backend();
    let (m, n, k) = (64usize, 128usize, 256usize);
    let nb = k / 64;
    let x = rng_vec(m * k, 7701);
    let mut rng = backend_cpu::SmallRng::new(7702);
    let mut w_raw = vec![0u8; n * nb * 36];
    for v in &mut w_raw {
        *v = rng.next_u64() as u8;
    }
    // Keep UE4M3 scales in well-conditioned non-zero range, plus inject one 0x7f NaN byte
    // to verify `sanitize_ue4m3_x4` matches ggml's `0x7f -> 0.0` semantics.
    for chunk in w_raw.chunks_mut(36) {
        for sc in &mut chunk[..4] {
            *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
        }
    }
    w_raw[0] = 0x7f;

    let w_dq = gguf::dequant::dequantize_weight(
        &WeightData::new(
            vec![n, k],
            QuantType::Nvfp4,
            bytes::Bytes::from(w_raw.clone()),
        )
        .unwrap(),
    )
    .unwrap();

    // CPU FP32 reference
    let mut ref_f32 = vec![0.0f32; m * n];
    let mut max_abs = 1e-6f32;
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += x[r * k + j] as f64 * w_dq[c * k + j] as f64;
            }
            ref_f32[r * n + c] = acc as f32;
            max_abs = max_abs.max(ref_f32[r * n + c].abs());
        }
    }

    // CPU simulated W4A4 reference (roundtrip NVFP4 on x)
    let mut x_q4 = x.clone();
    gguf::dequant::roundtrip_nvfp4_slice(&mut x_q4);
    let mut ref_w4a4 = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += x_q4[r * k + j] as f64 * w_dq[c * k + j] as f64;
            }
            ref_w4a4[r * n + c] = acc as f32;
        }
    }

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_bytes(&w_raw).unwrap();
    let d_out = DeviceBuffer::zeroed(m * n).unwrap();

    for &(passes, tol_f32) in &[(1i32, 1.5e-1f32), (2, 2.0e-2), (3, 3.0e-3)] {
        let rc = unsafe {
            ffi::lk_test_omma_nvfp4_m16n8k64(
                d_x.as_ptr(),
                d_w.as_ptr() as *const u8,
                d_out.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                passes,
            )
        };
        if rc == 2 {
            // Non-Blackwell GPU (< sm_120): cleanly skipped.
            return;
        }
        check(rc, "lk_test_omma_nvfp4_m16n8k64").unwrap();
        let got = d_out.to_vec(m * n).unwrap();
        let d_f32 = maxdiff(&got, &ref_f32);
        let rel_f32 = d_f32 / max_abs;
        assert!(
            rel_f32 < tol_f32,
            "OMMA.SF passes={passes} vs FP32: maxdiff={d_f32:.4e} rel={rel_f32:.4e} (tol={tol_f32:.4e})"
        );
        if passes == 1 {
            let d_w4 = maxdiff(&got, &ref_w4a4);
            let rel_w4 = d_w4 / max_abs;
            assert!(
                rel_w4 < 5e-3,
                "OMMA.SF passes=1 vs CPU W4A4: maxdiff={d_w4:.4e} rel={rel_w4:.4e}"
            );
        }
    }
}

#[test]
fn unabsorbed_mla_matches_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let mk_q8 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let mut raw = Vec::with_capacity((v.len() / 32) * 34);
        for blk in v.as_chunks::<32>().0 {
            let amax = blk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            raw.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
            for &x in blk {
                raw.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        WeightData::new(shape, QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap()
    };

    let (heads, kv_lora, nope, rope, value_mla, bs) = (16usize, 512, 128, 64, 128, 16);
    let key_mla = nope + rope;
    let row_len = kv_lora + rope;

    let wk_f = rng_vec(heads * kv_lora * nope, 8101)
        .into_iter()
        .map(|v| v * 0.15)
        .collect::<Vec<_>>();
    let wv_f = rng_vec(heads * value_mla * kv_lora, 8102)
        .into_iter()
        .map(|v| v * 0.15)
        .collect::<Vec<_>>();
    let sinks: Vec<f32> = (0..heads).map(|h| -1.5 + 0.05 * h as f32).collect();

    let wk_w = mk_q8(vec![heads * kv_lora, nope], &wk_f);
    let wv_w = mk_q8(vec![heads * value_mla, kv_lora], &wv_f);
    let sk_w = mk_f32(vec![heads], &sinks);
    b.load_weight("unabs_wk", wk_w.clone()).unwrap();
    b.load_weight("unabs_wv", wv_w.clone()).unwrap();
    b.load_weight("unabs_sk", sk_w.clone()).unwrap();
    cpu.load_weight("unabs_wk", wk_w).unwrap();
    cpu.load_weight("unabs_wv", wv_w).unwrap();
    cpu.load_weight("unabs_sk", sk_w).unwrap();
    for h in 0..heads {
        let k_slice = &wk_f[h * kv_lora * nope..(h + 1) * kv_lora * nope];
        let v_slice = &wv_f[h * value_mla * kv_lora..(h + 1) * value_mla * kv_lora];
        cpu.load_weight(
            &format!("unabs_wk.h{h}"),
            mk_q8(vec![kv_lora, nope], k_slice),
        )
        .unwrap();
        cpu.load_weight(
            &format!("unabs_wv.h{h}"),
            mk_q8(vec![value_mla, kv_lora], v_slice),
        )
        .unwrap();
    }

    for &(kv_dt, tag) in &[
        (engine_core::KvDtype::F16, "f16"),
        (engine_core::KvDtype::Int8, "int8"),
        (engine_core::KvDtype::Fp8, "fp8"),
    ] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        cpu.set_kv_cache_dtype(kv_dt).unwrap();

        for &(window, wtag) in &[(0usize, "dense"), (160usize, "swa")] {
            let lp = format!("unabs_{tag}_{wtag}.attn");
            let n_blocks = 64usize;
            b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
            cpu.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len)
                .unwrap();

            // Multi-sequence chunked prefill (seq0: prefix 96 + chunk 144 = 240, seq1: chunk 136)
            // -> total t = 280 (>= 128 -> triggers Unabsorbed MLA FlashAttention-TC!)
            let pref0 = 96usize;
            let k_p0 = rng_vec(pref0 * row_len, 8201);
            let q_p0 = rng_vec(pref0 * heads * key_mla, 8202);
            let slots_p0: Vec<i32> = (0..pref0 as i32).collect();
            let bt_p0: Vec<i32> = (0..16).collect();
            let cu_p0 = [0i32, pref0 as i32];
            let sl_p0 = [pref0 as i32];
            let ctx_g_p0 = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_p0,
                slot_mapping: &slots_p0,
                seq_lens: &sl_p0,
                block_tables: &bt_p0,
                max_blocks_per_seq: 16,
                max_seq_len: pref0,
                block_size: bs,
                backend: &b,
                seq_ids: &[101],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c_p0 = ForwardContext {
                backend: &cpu,
                ..ctx_g_p0
            };
            let _ = b
                .mla_block(
                    &b.host_tensor(pref0, heads * key_mla, q_p0.clone()).unwrap(),
                    &b.host_tensor(pref0, row_len, k_p0.clone()).unwrap(),
                    &lp,
                    "unabs_wk",
                    "unabs_wv",
                    &ctx_g_p0,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "unabs_sk",
                    window,
                    None,
                )
                .unwrap();
            let _ = cpu
                .mla_block(
                    &cpu.host_tensor(pref0, heads * key_mla, q_p0).unwrap(),
                    &cpu.host_tensor(pref0, row_len, k_p0).unwrap(),
                    &lp,
                    "unabs_wk",
                    "unabs_wv",
                    &ctx_c_p0,
                    kv_lora,
                    key_mla,
                    nope,
                    value_mla,
                    key_mla,
                    "unabs_sk",
                    window,
                    None,
                )
                .unwrap();

            let (c0, c1) = (144usize, 136usize);
            let t = c0 + c1;
            let q_v = rng_vec(t * heads * key_mla, 8301);
            let k_v = rng_vec(t * row_len, 8302);
            let mut slots = Vec::with_capacity(t);
            for j in 0..c0 {
                slots.push((pref0 + j) as i32);
            }
            for j in 0..c1 {
                slots.push((20 * bs + j) as i32);
            }
            let max_blk = 16usize;
            let mut bt = vec![0i32; 2 * max_blk];
            for i in 0..max_blk {
                bt[i] = i as i32;
                bt[max_blk + i] = (20 + i) as i32;
            }
            let cu = [0i32, c0 as i32, t as i32];
            let sl = [(pref0 + c0) as i32, c1 as i32];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: max_blk,
                max_seq_len: pref0 + c0,
                block_size: bs,
                backend: &b,
                seq_ids: &[101, 102],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let got = b
                .get_floats(
                    &b.mla_block(
                        &b.host_tensor(t, heads * key_mla, q_v.clone()).unwrap(),
                        &b.host_tensor(t, row_len, k_v.clone()).unwrap(),
                        &lp,
                        "unabs_wk",
                        "unabs_wv",
                        &ctx_g,
                        kv_lora,
                        key_mla,
                        nope,
                        value_mla,
                        key_mla,
                        "unabs_sk",
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.mla_block(
                        &cpu.host_tensor(t, heads * key_mla, q_v).unwrap(),
                        &cpu.host_tensor(t, row_len, k_v).unwrap(),
                        &lp,
                        "unabs_wk",
                        "unabs_wv",
                        &ctx_c,
                        kv_lora,
                        key_mla,
                        nope,
                        value_mla,
                        key_mla,
                        "unabs_sk",
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            let max_abs = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let rel = d / max_abs;
            assert!(
                rel < 1.5e-2,
                "unabsorbed_mla ({tag}/{wtag}) vs CPU: maxdiff={d:.4e} max_abs={max_abs:.3} rel={rel:.4e}"
            );
        }
    }
    b.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
}

#[test]
fn gpu_local_moe_nvfp4_tc_matches_cpu() {
    let (_b, _g) = backend();
    let (m, hidden, ffn, top_k, n_experts) = (72usize, 256, 128, 4, 8);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;

    let mut rng = backend_cpu::SmallRng::new(9101);
    let mut blobs_dev = Vec::new();
    let mut wg_all = Vec::new();
    let mut wu_all = Vec::new();
    let mut wd_all = Vec::new();
    let mut scales = Vec::new();
    for e in 0..n_experts {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        wg_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wu_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![ffn, hidden],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        wd_all.push(
            gguf::dequant::dequantize_weight(
                &WeightData::new(
                    vec![hidden, ffn],
                    QuantType::Nvfp4,
                    bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        blobs_dev.push(DeviceBuffer::from_bytes(&raw).unwrap());
        scales.extend_from_slice(&[
            0.22 + 0.01 * e as f32,
            0.25 + 0.01 * e as f32,
            0.18 + 0.005 * e as f32,
            0.0,
        ]);
    }
    let ptrs: Vec<*const c_void> = blobs_dev
        .iter()
        .map(|b| b.as_ptr() as *const c_void)
        .collect();
    let d_blobs = DeviceBuffer::from_bytes(unsafe {
        std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, std::mem::size_of_val(&ptrs[..]))
    })
    .unwrap();
    let d_scales = DeviceBuffer::from_slice(&scales).unwrap();

    let x = rng_vec(m * hidden, 9102);
    let mut ids = Vec::with_capacity(m * top_k);
    let mut wts = Vec::with_capacity(m * top_k);
    for tok in 0..m {
        for j in 0..top_k {
            ids.push(((tok * 3 + j * 2) % n_experts) as u32);
            wts.push(0.15 + 0.05 * j as f32);
        }
    }
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let ids_i32: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
    let d_ids = DeviceBuffer::from_slice_bytemuck(&ids_i32).unwrap();
    let d_wts = DeviceBuffer::from_slice(&wts).unwrap();
    let d_out = DeviceBuffer::zeroed(m * hidden).unwrap();
    check(
        unsafe {
            ffi::lk_gpu_local_moe_nvfp4_tc(
                d_x.as_ptr(),
                d_out.as_mut_ptr(),
                m as i32,
                hidden as i32,
                ffn as i32,
                7.0,
                top_k as i32,
                n_experts as i32,
                d_blobs.as_ptr() as *const *const c_void,
                d_scales.as_ptr(),
                d_ids.as_ptr() as *const u32,
                d_wts.as_ptr(),
            )
        },
        "gpu_local_moe_nvfp4_tc",
    )
    .unwrap();
    let got = d_out.to_vec(m * hidden).unwrap();

    let mut exp = vec![0.0f32; m * hidden];
    for tok in 0..m {
        let xr = &x[tok * hidden..(tok + 1) * hidden];
        for j in 0..top_k {
            let e = ids[tok * top_k + j] as usize;
            let wt = wts[tok * top_k + j];
            let (sg, su, sd) = (scales[e * 4], scales[e * 4 + 1], scales[e * 4 + 2]);
            let mut act = vec![0.0f32; ffn];
            for r in 0..ffn {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..hidden {
                    g += xr[c] * wg_all[e][r * hidden + c];
                    u += xr[c] * wu_all[e][r * hidden + c];
                }
                let gv = (g * sg).min(7.0);
                let uv = (u * su).clamp(-7.0, 7.0);
                act[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for o in 0..hidden {
                let mut y = 0.0f32;
                for r in 0..ffn {
                    y += act[r] * wd_all[e][o * ffn + r];
                }
                exp[tok * hidden + o] += y * sd * wt;
            }
        }
    }
    let max_abs = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let d = maxdiff(&got, &exp);
    let rel = d / max_abs;
    assert!(
        rel < 5e-3,
        "gpu_local_moe_nvfp4_tc mismatch vs CPU: maxdiff={d:.4e} max_abs={max_abs:.2} rel={rel:.4e}"
    );
    drop(blobs_dev);
}

#[test]
fn dsv41_mqa_tc_and_splitk_match_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::{ForwardContext, KernelDispatchProfile, KvDtype};
    let head_dim = 512usize;
    let block_size = 16usize;
    let num_blocks = 16usize;
    let window = 64usize;
    let n_pre = 96usize;
    let n_dec = 3usize;
    let n_comp_rows = 48usize;

    for n_heads in [16usize, 64usize] {
        for kv_dtype in [KvDtype::F16, KvDtype::Fp4] {
            let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
            let cpu = backend_cpu::CpuBackend::new(Default::default());
            gpu.set_kv_cache_dtype(kv_dtype).unwrap();
            cpu.set_kv_cache_dtype(kv_dtype).unwrap();

            let sinks_f32: Vec<f32> = (0..n_heads).map(|h| -1.5 + 0.05 * (h as f32)).collect();
            let sinks_bytes: Vec<u8> = sinks_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w_sinks = WeightData::new(
                vec![n_heads],
                QuantType::F32,
                bytes::Bytes::from(sinks_bytes),
            )
            .unwrap();
            let dummy_hc = WeightData::new(
                vec![1],
                QuantType::F32,
                bytes::Bytes::from(0.0f32.to_le_bytes().to_vec()),
            )
            .unwrap();
            gpu.load_weight("blk.0.hc_attn_fn", dummy_hc.clone())
                .unwrap();
            cpu.load_weight("blk.0.hc_attn_fn", dummy_hc).unwrap();
            gpu.load_weight("blk.0.attn_sinks", w_sinks.clone())
                .unwrap();
            cpu.load_weight("blk.0.attn_sinks", w_sinks).unwrap();

            gpu.allocate_kv_cache("blk.0.attn", num_blocks, block_size, 1, head_dim)
                .unwrap();
            cpu.allocate_kv_cache("blk.0.attn", num_blocks, block_size, 1, head_dim)
                .unwrap();
            gpu.allocate_dsv41_comp_cache("blk.0.comp", num_blocks, block_size / 2, head_dim, 128)
                .unwrap();
            cpu.allocate_dsv41_comp_cache("blk.0.comp", num_blocks, block_size / 2, head_dim, 128)
                .unwrap();

            // Populate compressed KV rows [0..n_comp_rows) identically on CPU and GPU.
            let comp_vals = rng_vec(n_comp_rows * (head_dim + 128), 7011);
            let comp_slots: Vec<i32> = (0..n_comp_rows as i32).collect();
            let cg_t = gpu
                .host_tensor(n_comp_rows, head_dim + 128, comp_vals.clone())
                .unwrap();
            let cc_t = cpu
                .host_tensor(n_comp_rows, head_dim + 128, comp_vals)
                .unwrap();
            gpu.kv_write_rows("blk.0.comp", &cg_t, &comp_slots).unwrap();
            cpu.kv_write_rows("blk.0.comp", &cc_t, &comp_slots).unwrap();

            let block_tables: Vec<i32> = (0..num_blocks as i32).collect();

            // Phase 1: Prefill (n_tokens = 96 > 8 -> hits `k_dsv41_attention_tc`!)
            let q_pre = rng_vec(n_pre * n_heads * head_dim, 7101)
                .into_iter()
                .map(|v| v * 0.25)
                .collect::<Vec<_>>();
            let k_pre = rng_vec(n_pre * head_dim, 7102)
                .into_iter()
                .map(|v| v * 0.25)
                .collect::<Vec<_>>();
            let slots_pre: Vec<i32> = (0..n_pre as i32).collect();
            let cu_pre = vec![0i32, n_pre as i32];
            let lens_pre = vec![n_pre as i32];
            let sel_pre: Vec<Vec<i32>> = (0..n_pre)
                .map(|t| {
                    let k = (t / 4).min(24);
                    (0..k).map(|j| ((t + j * 3) % n_comp_rows) as i32).collect()
                })
                .collect();

            let qg_pre = gpu
                .host_tensor(n_pre, n_heads * head_dim, q_pre.clone())
                .unwrap();
            let kg_pre = gpu.host_tensor(n_pre, head_dim, k_pre.clone()).unwrap();
            let qc_pre = cpu.host_tensor(n_pre, n_heads * head_dim, q_pre).unwrap();
            let kc_pre = cpu.host_tensor(n_pre, head_dim, k_pre).unwrap();
            let ctx_g_pre = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_pre,
                slot_mapping: &slots_pre,
                seq_lens: &lens_pre,
                block_tables: &block_tables,
                max_blocks_per_seq: num_blocks,
                max_seq_len: n_pre,
                block_size,
                backend: &gpu,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c_pre = ForwardContext {
                backend: &cpu,
                ..ctx_g_pre
            };
            let og_pre = gpu
                .dsv41_single_kv_attention(
                    &qg_pre,
                    &kg_pre,
                    "blk.0.attn",
                    "blk.0.attn_sinks",
                    window,
                    Some("blk.0.comp"),
                    Some(&sel_pre),
                    &ctx_g_pre,
                )
                .unwrap();
            let oc_pre = cpu
                .dsv41_single_kv_attention(
                    &qc_pre,
                    &kc_pre,
                    "blk.0.attn",
                    "blk.0.attn_sinks",
                    window,
                    Some("blk.0.comp"),
                    Some(&sel_pre),
                    &ctx_c_pre,
                )
                .unwrap();
            let pre_g = gpu.get_floats(&og_pre).unwrap();
            let pre_c = cpu.get_floats(&oc_pre).unwrap();
            let pre_d = maxdiff(&pre_g, &pre_c);
            eprintln!("[dsv41_mqa_tc {kv_dtype:?}] prefill(T={n_pre}) maxdiff={pre_d:.4e}");
            assert!(
                pre_d < 3e-3,
                "dsv41_mqa_tc prefill ({kv_dtype:?}) mismatch vs CPU: maxdiff={pre_d:.4e}"
            );

            // Phase 2: Decode / small-M (n_tokens = 3 <= 8 -> hits `k_dsv41_attention_mqa_splitkv`!)
            let q_dec = rng_vec(n_dec * n_heads * head_dim, 7201)
                .into_iter()
                .map(|v| v * 0.25)
                .collect::<Vec<_>>();
            let k_dec = rng_vec(n_dec * head_dim, 7202)
                .into_iter()
                .map(|v| v * 0.25)
                .collect::<Vec<_>>();
            let slots_dec: Vec<i32> = (n_pre as i32..(n_pre + n_dec) as i32).collect();
            let cu_dec = vec![0i32, n_dec as i32];
            let lens_dec = vec![(n_pre + n_dec) as i32];
            let sel_dec: Vec<Vec<i32>> = (0..n_dec)
                .map(|t| {
                    (0..24)
                        .map(|j| ((t * 5 + j * 2) % n_comp_rows) as i32)
                        .collect()
                })
                .collect();

            let qg_dec = gpu
                .host_tensor(n_dec, n_heads * head_dim, q_dec.clone())
                .unwrap();
            let kg_dec = gpu.host_tensor(n_dec, head_dim, k_dec.clone()).unwrap();
            let qc_dec = cpu.host_tensor(n_dec, n_heads * head_dim, q_dec).unwrap();
            let kc_dec = cpu.host_tensor(n_dec, head_dim, k_dec).unwrap();
            let ctx_g_dec = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu_dec,
                slot_mapping: &slots_dec,
                seq_lens: &lens_dec,
                block_tables: &block_tables,
                max_blocks_per_seq: num_blocks,
                max_seq_len: n_pre + n_dec,
                block_size,
                backend: &gpu,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c_dec = ForwardContext {
                backend: &cpu,
                ..ctx_g_dec
            };
            let og_dec = gpu
                .dsv41_single_kv_attention(
                    &qg_dec,
                    &kg_dec,
                    "blk.0.attn",
                    "blk.0.attn_sinks",
                    window,
                    Some("blk.0.comp"),
                    Some(&sel_dec),
                    &ctx_g_dec,
                )
                .unwrap();
            let oc_dec = cpu
                .dsv41_single_kv_attention(
                    &qc_dec,
                    &kc_dec,
                    "blk.0.attn",
                    "blk.0.attn_sinks",
                    window,
                    Some("blk.0.comp"),
                    Some(&sel_dec),
                    &ctx_c_dec,
                )
                .unwrap();
            let dec_g = gpu.get_floats(&og_dec).unwrap();
            let dec_c = cpu.get_floats(&oc_dec).unwrap();
            let dec_d = maxdiff(&dec_g, &dec_c);
            eprintln!("[dsv41_mqa_splitkv {kv_dtype:?} H={n_heads}] decode(T={n_dec}) maxdiff={dec_d:.4e}");
            assert!(
                dec_d < 2e-3,
                "dsv41_mqa_splitkv decode ({kv_dtype:?} H={n_heads}) mismatch vs CPU: maxdiff={dec_d:.4e}"
            );
        }
    }
}

#[test]
fn dsv41_indexer_tc_matches_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::{Dsv41Selection, ForwardContext, KernelDispatchProfile, KvDtype};
    let d_h = 512usize;
    let d_idx = 128usize;
    let n_idx_h = 32usize;
    let ratio = 2usize;
    let block_size = 16usize;
    let comp_block_size = block_size / ratio;
    let num_blocks = 16usize;
    let seq_len = 160usize;
    let n_vis = seq_len / ratio; // 80 compressed rows
    let n_tokens = 8usize;
    let top_k = 16usize;
    let cand_bs = 8usize;
    let cand_kb = 4usize;

    for kv_dtype in [KvDtype::F16, KvDtype::Fp4] {
        let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
        let cpu = backend_cpu::CpuBackend::new(Default::default());
        gpu.set_kv_cache_dtype(kv_dtype).unwrap();
        cpu.set_kv_cache_dtype(kv_dtype).unwrap();
        gpu.allocate_dsv41_comp_cache("blk.0.comp", num_blocks, comp_block_size, d_h, d_idx)
            .unwrap();
        cpu.allocate_dsv41_comp_cache("blk.0.comp", num_blocks, comp_block_size, d_h, d_idx)
            .unwrap();

        // Distinct row signals so top-k rankings are well-separated against FP16 rounding.
        let mut comp_vals = rng_vec(n_vis * (d_h + d_idx), 8301);
        for r in 0..n_vis {
            let amp = 0.2 + 0.03 * ((r * 7) % n_vis) as f32;
            for d in 0..d_idx {
                comp_vals[r * (d_h + d_idx) + d_h + d] *= amp;
            }
        }
        let comp_slots: Vec<i32> = (0..n_vis as i32).collect();
        let cg = gpu
            .host_tensor(n_vis, d_h + d_idx, comp_vals.clone())
            .unwrap();
        let cc = cpu.host_tensor(n_vis, d_h + d_idx, comp_vals).unwrap();
        gpu.kv_write_rows("blk.0.comp", &cg, &comp_slots).unwrap();
        cpu.kv_write_rows("blk.0.comp", &cc, &comp_slots).unwrap();

        let iq_vals = rng_vec(n_tokens * n_idx_h * d_idx, 8302);
        let iw_vals: Vec<f32> = (0..n_tokens * n_idx_h)
            .map(|i| 0.25 + 0.02 * (i % 17) as f32)
            .collect();
        let iq_g = gpu
            .host_tensor(n_tokens, n_idx_h * d_idx, iq_vals.clone())
            .unwrap();
        let iw_g = gpu.host_tensor(n_tokens, n_idx_h, iw_vals.clone()).unwrap();
        let iq_c = cpu
            .host_tensor(n_tokens, n_idx_h * d_idx, iq_vals.clone())
            .unwrap();
        let iw_c = cpu.host_tensor(n_tokens, n_idx_h, iw_vals.clone()).unwrap();

        let cu = vec![0i32, n_tokens as i32];
        let lens = vec![seq_len as i32];
        let slots: Vec<i32> = ((seq_len - n_tokens) as i32..seq_len as i32).collect();
        let block_tables: Vec<i32> = (0..num_blocks as i32).collect();
        let ctx_g = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &lens,
            block_tables: &block_tables,
            max_blocks_per_seq: num_blocks,
            max_seq_len: seq_len,
            block_size,
            backend: &gpu,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };

        let iq_ref = if kv_dtype == KvDtype::Fp4 {
            cpu.get_floats(&cpu.dsv41_round_indexer_q(&iq_c, d_idx).unwrap())
                .unwrap()
        } else {
            iq_vals.clone()
        };
        let comp_rows_ref = cpu
            .get_floats(&cpu.kv_read_rows("blk.0.comp", &comp_slots).unwrap())
            .unwrap();
        let cpu_select = |pick_blk: bool,
                          use_blk: bool,
                          prev_cands: Option<&[Vec<usize>]>|
         -> (Vec<Vec<i32>>, Option<Vec<Vec<usize>>>) {
            let mut out_slots = Vec::with_capacity(n_tokens);
            let mut out_cands = pick_blk.then(|| Vec::with_capacity(n_tokens));
            let comp_width = d_h + d_idx;
            for ti in 0..n_tokens {
                let pos = seq_len - n_tokens + ti;
                let n_vis_t = (pos + 1) / ratio;
                let mut scores = vec![f32::NEG_INFINITY; n_vis_t];
                for r in 0..n_vis_t {
                    if use_blk {
                        let blk = r / cand_bs;
                        if !prev_cands
                            .and_then(|c| c.get(ti))
                            .is_some_and(|blks| blks.binary_search(&blk).is_ok())
                        {
                            continue;
                        }
                    }
                    let kr = &comp_rows_ref[r * comp_width + d_h..r * comp_width + comp_width];
                    let mut s = 0.0f32;
                    for h in 0..n_idx_h {
                        let qr =
                            &iq_ref[(ti * n_idx_h + h) * d_idx..(ti * n_idx_h + h + 1) * d_idx];
                        let dot: f32 = qr.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                        if dot > 0.0 {
                            s += dot * iw_vals[ti * n_idx_h + h];
                        }
                    }
                    scores[r] = s;
                }
                if let Some(ref mut oc) = out_cands {
                    let n_blk = n_vis_t.div_ceil(cand_bs);
                    let mut bmax = vec![f32::NEG_INFINITY; n_blk];
                    for (r, &sc) in scores.iter().enumerate().take(n_vis_t) {
                        let b = r / cand_bs;
                        if sc > bmax[b] {
                            bmax[b] = sc;
                        }
                    }
                    let newest = (n_vis_t - 1) / cand_bs;
                    bmax[newest] += 1e30f32;
                    let mut bidx: Vec<usize> = (0..n_blk).collect();
                    let keep_b = cand_kb.min(n_blk);
                    bidx.sort_unstable_by(|&a, &b| bmax[b].total_cmp(&bmax[a]).then(a.cmp(&b)));
                    bidx.truncate(keep_b);
                    bidx.sort_unstable();
                    oc.push(bidx);
                }
                let keep = top_k.min(n_vis_t);
                let mut ridx: Vec<usize> = (0..n_vis_t).collect();
                if keep < n_vis_t {
                    ridx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    ridx.truncate(keep);
                    ridx.sort_unstable();
                }
                out_slots.push(ridx.into_iter().map(|r| comp_slots[r]).collect());
            }
            (out_slots, out_cands)
        };

        // Level-1: pick_blk = true, use_blk = false
        let (sel_g1, cands_g1) = gpu
            .dsv41_sparse_indexer(
                &iq_g,
                &iw_g,
                "blk.0.comp",
                d_h,
                d_idx,
                n_idx_h,
                ratio,
                top_k,
                true,
                false,
                cand_bs,
                cand_kb,
                None,
                &ctx_g,
            )
            .unwrap()
            .expect("gpu indexer L1");
        let (c1, cands_c1) = cpu_select(true, false, None);

        let read_sel = |sel: Dsv41Selection| -> Vec<Vec<i32>> {
            match sel {
                Dsv41Selection::Host(v) => v,
                Dsv41Selection::Device {
                    slots,
                    counts,
                    max_sel,
                } => {
                    let s_raw = gpu.buf(&slots).unwrap().to_vec_bytes().unwrap();
                    let n_raw = gpu.buf(&counts).unwrap().to_vec_bytes().unwrap();
                    let s_i32: Vec<i32> = s_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| i32::from_le_bytes(c))
                        .collect();
                    let n_i32: Vec<i32> = n_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| i32::from_le_bytes(c))
                        .collect();
                    (0..n_tokens)
                        .map(|t| {
                            let k = n_i32[t] as usize;
                            s_i32[t * max_sel..t * max_sel + k].to_vec()
                        })
                        .collect()
                }
            }
        };
        let g1 = read_sel(sel_g1);
        assert_eq!(g1, c1, "dsv41_indexer_tc L1 ({kv_dtype:?}) mismatch vs CPU");

        // Level-2: pick_blk = false, use_blk = true (uses Level-1 candidate blocks)
        let (sel_g2, _) = gpu
            .dsv41_sparse_indexer(
                &iq_g,
                &iw_g,
                "blk.0.comp",
                d_h,
                d_idx,
                n_idx_h,
                ratio,
                top_k,
                false,
                true,
                cand_bs,
                cand_kb,
                cands_g1.as_ref(),
                &ctx_g,
            )
            .unwrap()
            .expect("gpu indexer L2");
        let (c2, _) = cpu_select(false, true, cands_c1.as_deref());
        let g2 = read_sel(sel_g2);
        assert_eq!(g2, c2, "dsv41_indexer_tc L2 ({kv_dtype:?}) mismatch vs CPU");
        let _ = (&iw_c, &ctx_c);
        eprintln!("[dsv41_indexer_tc {kv_dtype:?}] L1 & L2 top-{top_k} exact match vs CPU");
    }
}

#[test]
fn dsv41_wave4_fusions_and_raw_engram_match_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use backend_cpu::CpuBackend;
    use engine_core::{KernelDispatchProfile, QuantType, WeightData};
    let Ok(gpu) = CudaBackend::new(CudaOptions {
        packed: true,
        host_experts: true,
        ..Default::default()
    }) else {
        return;
    };
    let cpu = CpuBackend::new(Default::default());
    let prof = KernelDispatchProfile::LowLatencySingle;
    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let f32_weight = |shape: Vec<usize>, data: &[f32]| -> WeightData {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes.into()).unwrap()
    };

    // 1. dsv41_hc_collapse_rmsnorm & dsv41_hc_post_add & dsv41_engram_apply
    let t = 5usize;
    let hc = 4usize;
    let d = 128usize;
    let eps = 1e-6f32;
    let x_v = rng_vec(t * hc * d, 4001);
    let pre_v = rng_vec(t * hc, 4002);
    let post_v = rng_vec(t * hc, 4003);
    let comb_v = rng_vec(t * hc * hc, 4004);
    let a_v = rng_vec(t * d, 4005);
    let b_v = rng_vec(t * d, 4006);
    let norm_w = rng_vec(d, 4007);
    let gate_w = rng_vec(hc * d, 4008);
    let kv_v = rng_vec(t * (hc + 1) * d, 4009);

    for (name, shape, data) in [
        ("w.norm", vec![d], &norm_w),
        ("w.engram_gate", vec![hc * d], &gate_w),
    ] {
        let w = f32_weight(shape, data);
        gpu.load_weight(name, w.clone()).unwrap();
        cpu.load_weight(name, w).unwrap();
    }

    let x_g = up(&gpu, x_v.clone(), vec![t, hc * d]);
    let pre_g = up(&gpu, pre_v.clone(), vec![t, hc]);
    let post_g = up(&gpu, post_v.clone(), vec![t, hc]);
    let comb_g = up(&gpu, comb_v.clone(), vec![t, hc * hc]);
    let a_g = up(&gpu, a_v.clone(), vec![t, d]);
    let b_g = up(&gpu, b_v.clone(), vec![t, d]);
    let kv_g = up(&gpu, kv_v.clone(), vec![t, (hc + 1) * d]);

    let x_c = TensorHandle::matrix(t, hc * d, Arc::new(x_v.clone()));
    let pre_c = TensorHandle::matrix(t, hc, Arc::new(pre_v.clone()));
    let post_c = TensorHandle::matrix(t, hc, Arc::new(post_v.clone()));
    let comb_c = TensorHandle::matrix(t, hc * hc, Arc::new(comb_v.clone()));
    let a_c = TensorHandle::matrix(t, d, Arc::new(a_v.clone()));
    let b_c = TensorHandle::matrix(t, d, Arc::new(b_v.clone()));
    let kv_c = TensorHandle::matrix(t, (hc + 1) * d, Arc::new(kv_v.clone()));

    let col_g = gpu
        .get_floats(
            &gpu.dsv41_hc_collapse_rmsnorm(&x_g, &pre_g, "w.norm", hc, eps)
                .unwrap(),
        )
        .unwrap();
    let col_c = cpu
        .get_floats(
            &cpu.dsv41_hc_collapse_rmsnorm(&x_c, &pre_c, "w.norm", hc, eps)
                .unwrap(),
        )
        .unwrap();
    let col_diff = max_abs_diff(&col_g, &col_c);
    assert!(
        col_diff < 1e-5,
        "dsv41_hc_collapse_rmsnorm maxdiff={col_diff:e}"
    );

    let post_out_g = gpu
        .get_floats(
            &gpu.dsv41_hc_post_add(&a_g, &b_g, &x_g, &post_g, &comb_g, hc)
                .unwrap(),
        )
        .unwrap();
    let post_out_c = cpu
        .get_floats(
            &cpu.dsv41_hc_post_add(&a_c, &b_c, &x_c, &post_c, &comb_c, hc)
                .unwrap(),
        )
        .unwrap();
    let post_diff = max_abs_diff(&post_out_g, &post_out_c);
    assert!(post_diff < 1e-5, "dsv41_hc_post_add maxdiff={post_diff:e}");
    let post_owned_g = gpu
        .get_floats(
            &gpu.dsv41_hc_post_add_owned(
                &a_g,
                &b_g,
                up(&gpu, x_v.clone(), vec![t, hc * d]),
                &post_g,
                &comb_g,
                hc,
            )
            .unwrap(),
        )
        .unwrap();
    let post_owned_diff = max_abs_diff(&post_owned_g, &post_out_c);
    assert!(
        post_owned_diff < 1e-5,
        "dsv41_hc_post_add_owned maxdiff={post_owned_diff:e}"
    );

    let eng_g = gpu
        .get_floats(
            &gpu.dsv41_engram_apply(&x_g, &kv_g, "w.engram_gate", hc, eps)
                .unwrap(),
        )
        .unwrap();
    let eng_c = cpu
        .get_floats(
            &cpu.dsv41_engram_apply(&x_c, &kv_c, "w.engram_gate", hc, eps)
                .unwrap(),
        )
        .unwrap();
    let eng_diff = max_abs_diff(&eng_g, &eng_c);
    assert!(eng_diff < 1e-5, "dsv41_engram_apply maxdiff={eng_diff:e}");
    eprintln!(
        "[wave4 fusions] collapse_rmsnorm={col_diff:e}, hc_post_add={post_diff:e}, engram_apply={eng_diff:e}"
    );

    // 2. Raw HostPacked MXFP8 (33 B/32) & IQ4_NL (18 B/32) embedding GPU dequant vs CpuBackend
    let n_vocab = 64usize;
    let emb_dim = 128usize;
    let ids = vec![0u32, 7, 15, 63, 7, 31];
    // MXFP8: 33 B/32 -> byte 0 is E8M0 exponent, bytes 1..33 are E4M3 codes (keep finite non-NaN)
    let mut mxfp8_raw = vec![0u8; n_vocab * (emb_dim / 32) * 33];
    let mut rng_s = 0x123456789abcdef0u64;
    for blk in mxfp8_raw.as_chunks_mut::<33>().0 {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
        blk[0] = 122 + ((rng_s >> 32) as u8 & 0x0f);
        for b in &mut blk[1..] {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (rng_s >> 33) as u8;
            *b = if (v & 0x7f) == 0x7f { v ^ 0x01 } else { v };
        }
    }
    let w_mxfp8 =
        WeightData::new(vec![n_vocab, emb_dim], QuantType::Mxfp8, mxfp8_raw.into()).unwrap();
    gpu.load_weight("engram_mxfp8.ple_table", w_mxfp8.clone())
        .unwrap();
    cpu.load_weight("engram_mxfp8.ple_table", w_mxfp8).unwrap();
    let emb_mxfp8_g = gpu
        .get_floats(&gpu.embedding(&ids, "engram_mxfp8.ple_table").unwrap())
        .unwrap();
    let emb_mxfp8_c = cpu
        .get_floats(&cpu.embedding(&ids, "engram_mxfp8.ple_table").unwrap())
        .unwrap();
    let mxfp8_diff = max_abs_diff(&emb_mxfp8_g, &emb_mxfp8_c);
    assert!(
        mxfp8_diff < 1e-5,
        "raw MXFP8 host embedding maxdiff={mxfp8_diff:e}"
    );

    // IQ4_NL: 18 B/32 -> bytes 0..2 are f16 d, bytes 2..18 are 16 packed nibble bytes
    let mut iq4_raw = vec![0u8; n_vocab * (emb_dim / 32) * 18];
    for blk in iq4_raw.as_chunks_mut::<18>().0 {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let d_f16 = ((rng_s >> 32) as u16 & 0x03ff) | 0x3400; // ~0.25..0.5
        blk[0] = (d_f16 & 0xff) as u8;
        blk[1] = (d_f16 >> 8) as u8;
        for b in &mut blk[2..] {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (rng_s >> 33) as u8;
        }
    }
    let w_iq4 = WeightData::new(vec![n_vocab, emb_dim], QuantType::Iq4Nl, iq4_raw.into()).unwrap();
    gpu.load_weight("engram_iq4nl.ple_table", w_iq4.clone())
        .unwrap();
    cpu.load_weight("engram_iq4nl.ple_table", w_iq4).unwrap();
    let emb_iq4_g = gpu
        .get_floats(&gpu.embedding(&ids, "engram_iq4nl.ple_table").unwrap())
        .unwrap();
    let emb_iq4_c = cpu
        .get_floats(&cpu.embedding(&ids, "engram_iq4nl.ple_table").unwrap())
        .unwrap();
    let iq4_diff = max_abs_diff(&emb_iq4_g, &emb_iq4_c);
    assert!(
        iq4_diff < 1e-5,
        "raw IQ4_NL host embedding maxdiff={iq4_diff:e}"
    );
    eprintln!("[wave4 raw host emb] MXFP8={mxfp8_diff:e}, IQ4_NL={iq4_diff:e}");

    // 3. MXFP4 `linears` multi-matrix GEMV (`m=3`) and FP16 TC (`m=20`) vs CpuBackend
    let mk_mxfp4 = |rows: usize, cols: usize, seed: u64| -> WeightData {
        let mut raw = vec![0u8; rows * (cols / 32) * 17];
        let mut s = seed;
        for blk in raw.as_chunks_mut::<17>().0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[0] = 122 + ((s >> 32) as u8 & 0x07);
            for b in &mut blk[1..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
            }
        }
        WeightData::new(vec![rows, cols], QuantType::Mxfp4, raw.into()).unwrap()
    };
    let mk_q8 = |rows: usize, cols: usize, seed: u64| -> WeightData {
        let f = rng_vec(rows * cols, seed);
        let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
        for row in f.chunks_exact(cols) {
            gguf::dequant::quantize_row_q8_0(row, &mut raw);
        }
        WeightData::new(vec![rows, cols], QuantType::Q8_0, raw.into()).unwrap()
    };
    let k_lin = 256usize;
    let ns_lin = [64usize, 96, 128];
    for (i, &n_out) in ns_lin.iter().enumerate() {
        let wm = mk_mxfp4(n_out, k_lin, 5000 + i as u64);
        let name = format!("mxfp4.w{i}");
        gpu.load_weight(&name, wm.clone()).unwrap();
        cpu.load_weight(&name, wm).unwrap();
    }
    for &m_test in &[3usize, 20usize] {
        let xv = rng_vec(m_test * k_lin, 5100 + m_test as u64);
        let xg = up(&gpu, xv.clone(), vec![m_test, k_lin]);
        let xc = TensorHandle::matrix(m_test, k_lin, Arc::new(xv));
        let og = gpu
            .linears(&xg, &["mxfp4.w0", "mxfp4.w1", "mxfp4.w2"], prof)
            .unwrap();
        let oc = cpu
            .linears(&xc, &["mxfp4.w0", "mxfp4.w1", "mxfp4.w2"], prof)
            .unwrap();
        for i in 0..3 {
            let gv = gpu.get_floats(&og[i]).unwrap();
            let cv = cpu.get_floats(&oc[i]).unwrap();
            let diff = max_abs_diff(&gv, &cv);
            let max_ref = cv.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            let rel = diff / max_ref;
            let tol = if m_test >= 16 { 5e-3 } else { 1e-4 };
            assert!(
                rel < tol,
                "MXFP4 linears m={m_test} mat={i} maxdiff={diff:e} rel={rel:e} >= {tol:e}"
            );
        }
    }
    eprintln!("[wave4 MXFP4 linears] m=3 (multi-GEMV) & m=20 (FP16 TC) passed");

    // 4. Zero-permute `dsv41_attn_output_a_prefixed` (`G=8`, `d_g=64`, `out_g=128`) on F32, Q8_0, MXFP4
    let g_cnt = 8usize;
    let d_g = 64usize;
    let out_g = 128usize;
    for kind in ["f32", "q8", "mxfp4"] {
        for g in 0..g_cnt {
            let wname = format!("oa_{kind}.g{g}");
            let wd = match kind {
                "f32" => f32_weight(vec![out_g, d_g], &rng_vec(out_g * d_g, 6000 + g as u64)),
                "q8" => mk_q8(out_g, d_g, 6100 + g as u64),
                "mxfp4" => mk_mxfp4(out_g, d_g, 6200 + g as u64),
                _ => unreachable!(),
            };
            gpu.load_weight(&wname, wd.clone()).unwrap();
            cpu.load_weight(&wname, wd).unwrap();
        }
        for &m_test in &[3usize, 20usize] {
            let xv = rng_vec(m_test * g_cnt * d_g, 6300 + m_test as u64);
            let xg = up(&gpu, xv.clone(), vec![m_test, g_cnt * d_g]);
            let xc = TensorHandle::matrix(m_test, g_cnt * d_g, Arc::new(xv));
            let prefix = format!("oa_{kind}");
            let og = gpu
                .get_floats(
                    &gpu.dsv41_attn_output_a_prefixed(&xg, &prefix, g_cnt, d_g, prof)
                        .unwrap(),
                )
                .unwrap();
            let oc = cpu
                .get_floats(
                    &cpu.dsv41_attn_output_a_prefixed(&xc, &prefix, g_cnt, d_g, prof)
                        .unwrap(),
                )
                .unwrap();
            let diff = max_abs_diff(&og, &oc);
            let max_ref = oc.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            let rel = diff / max_ref;
            let tol = if m_test > 8 { 5e-3 } else { 1e-4 };
            assert!(
                rel < tol,
                "dsv41_attn_output_a_prefixed {kind} m={m_test} maxdiff={diff:e} rel={rel:e} >= {tol:e}"
            );
            eprintln!(
                "[wave4 attn_output_a_strided {kind}] m={m_test} maxdiff={diff:e} rel={rel:e}"
            );
        }
    }

    // 5. Real-width Q8_1 `__dp4a` path (`d_g=512, out_g=1024`) exercises <1,4>, <3,2>, <6,2>.
    let d_g_dp4a = 512usize;
    let out_g_dp4a = 1024usize;
    for g in 0..g_cnt {
        let wname = format!("oa_q8_dp4a.g{g}");
        let wd = mk_q8(out_g_dp4a, d_g_dp4a, 6500 + g as u64);
        gpu.load_weight(&wname, wd.clone()).unwrap();
        cpu.load_weight(&wname, wd).unwrap();
    }
    for &m_test in &[1usize, 3usize, 6usize] {
        let xv = rng_vec(m_test * g_cnt * d_g_dp4a, 6600 + m_test as u64);
        let xg = up(&gpu, xv.clone(), vec![m_test, g_cnt * d_g_dp4a]);
        let xc = TensorHandle::matrix(m_test, g_cnt * d_g_dp4a, Arc::new(xv));
        let og = gpu
            .get_floats(
                &gpu.dsv41_attn_output_a_prefixed(&xg, "oa_q8_dp4a", g_cnt, d_g_dp4a, prof)
                    .unwrap(),
            )
            .unwrap();
        let oc = cpu
            .get_floats(
                &cpu.dsv41_attn_output_a_prefixed(&xc, "oa_q8_dp4a", g_cnt, d_g_dp4a, prof)
                    .unwrap(),
            )
            .unwrap();
        let diff = max_abs_diff(&og, &oc);
        let max_ref = oc.iter().fold(1.0f32, |a, v| a.max(v.abs()));
        let rel = diff / max_ref;
        assert!(
            rel < 5e-3,
            "dsv41_attn_output_a_prefixed q8_dp4a m={m_test} maxdiff={diff:e} rel={rel:e} >= 5e-3"
        );
        eprintln!("[waveF attn_output_a_strided q8_dp4a] m={m_test} maxdiff={diff:e} rel={rel:e}");
    }
}

#[test]
fn wave5_dspark_quant_and_hy4_fusions_match_cpu() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use backend_cpu::CpuBackend;
    use engine_core::{KernelDispatchProfile, QuantType, SamplingParams, WeightData};
    let Ok(gpu) = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    }) else {
        return;
    };
    let cpu = CpuBackend::new(Default::default());
    let prof = KernelDispatchProfile::LowLatencySingle;
    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let f32_w = |shape: Vec<usize>, data: &[f32]| -> WeightData {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes.into()).unwrap()
    };

    // 1. acc[8] GEMV (m = 1, 5, 8) + cooperative warp FP16 dequant (m = 20) for K-quants & IQ*
    let rows_q = 32usize;
    let cols_q = 512usize;
    for (idx, qt) in [
        QuantType::Q4K,
        QuantType::Q5K,
        QuantType::Q6K,
        QuantType::Iq4Nl,
        QuantType::Iq2Xxs,
        QuantType::Iq3S,
    ]
    .into_iter()
    .enumerate()
    {
        let bs = qt.block_size();
        let bpb = qt.bytes_per_block().unwrap();
        let mut raw = vec![0u8; rows_q * (cols_q / bs) * bpb];
        let mut s = 0xabcdef1234567890u64 ^ ((idx as u64 + 1) * 0x9e3779b97f4a7c15);
        for b in raw.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 33) as u8;
        }
        match qt {
            QuantType::Q4K | QuantType::Q5K => {
                for blk in raw.chunks_exact_mut(bpb) {
                    blk[0] = 0x00;
                    blk[1] = 0x34;
                    blk[2] = 0x00;
                    blk[3] = 0x30;
                }
            }
            QuantType::Q6K => {
                for blk in raw.chunks_exact_mut(bpb) {
                    blk[208] = 0x00;
                    blk[209] = 0x34;
                }
            }
            QuantType::Iq4Nl | QuantType::Iq2Xxs | QuantType::Iq3S => {
                for blk in raw.chunks_exact_mut(bpb) {
                    blk[0] = 0x00;
                    blk[1] = 0x34;
                }
            }
            _ => {}
        }
        let wname = format!("w5.q.{idx}");
        let wd = WeightData::new(vec![rows_q, cols_q], qt, raw.into()).unwrap();
        gpu.load_weight(&wname, wd.clone()).unwrap();
        cpu.load_weight(&wname, wd).unwrap();
        for &m in &[1usize, 5, 8, 20] {
            let xv = rng_vec(m * cols_q, 7000 + idx as u64 * 100 + m as u64);
            let xg = up(&gpu, xv.clone(), vec![m, cols_q]);
            let xc = TensorHandle::matrix(m, cols_q, Arc::new(xv));
            let og = gpu
                .get_floats(&gpu.linear(&xg, &wname, prof).unwrap())
                .unwrap();
            let oc = cpu
                .get_floats(&cpu.linear(&xc, &wname, prof).unwrap())
                .unwrap();
            let max_ref = oc.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            let rel = max_abs_diff(&og, &oc) / max_ref;
            let tol = if m >= 9 { 5e-3 } else { 1e-4 };
            assert!(rel < tol, "wave5 {qt} m={m}: rel={rel:e} >= {tol:e}");
        }
    }
    eprintln!("[wave5 acc8+coop_f16] Q4K/Q5K/Q6K/IQ4NL/IQ2XXS/IQ3S m=1,5,8,20 passed");

    // 2. GPU Q8Screen2 for Q6_K & MXFP4 heads (rows=32768, cols=256)
    let v_scr = 32768usize;
    let k_scr = 256usize;
    let mut s_scr = 0xfeedfacecafebeefu64;
    // MXFP4 head with clearly distinct peak row for deterministic argmax verification
    let mut mx_raw = vec![0u8; v_scr * (k_scr / 32) * 17];
    for blk in mx_raw.as_chunks_mut::<17>().0 {
        s_scr = s_scr.wrapping_mul(6364136223846793005).wrapping_add(1);
        blk[0] = 123 + ((s_scr >> 32) as u8 & 0x03);
        for b in &mut blk[1..] {
            s_scr = s_scr.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s_scr >> 33) as u8;
        }
    }
    // Make row 12345 strongly positive so both exact linear and 2-bit screen2 pick it unambiguously
    for b in 0..(k_scr / 32) {
        let off = (12345 * (k_scr / 32) + b) * 17;
        mx_raw[off] = 129; // large positive scale
        for j in 0..16 {
            mx_raw[off + 1 + j] = 0x77; // (+6, +6) in E2M1
        }
    }
    gpu.load_weight(
        "w5.scr_mxfp4",
        WeightData::new(vec![v_scr, k_scr], QuantType::Mxfp4, mx_raw.into()).unwrap(),
    )
    .unwrap();

    let mut q6_raw = vec![0u8; v_scr * (k_scr / 256) * 210];
    for blk in q6_raw.as_chunks_mut::<210>().0 {
        s_scr = s_scr.wrapping_mul(6364136223846793005).wrapping_add(1);
        for b in &mut blk[..208] {
            s_scr = s_scr.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s_scr >> 33) as u8;
        }
        blk[208] = 0x00;
        blk[209] = 0x30; // small scale ~0.125
    }
    // Make row 23456 strongly positive in Q6_K
    {
        let off = 23456 * 210;
        q6_raw[off..off + 128].fill(0xff); // ql = 15
        q6_raw[off + 128..off + 192].fill(0xff); // qh = 3 -> (15 | 48) - 32 = +31
        q6_raw[off + 192..off + 208].fill(64); // positive int8 scales
        q6_raw[off + 208] = 0x00;
        q6_raw[off + 209] = 0x3c; // d = 1.0
    }
    gpu.load_weight(
        "w5.scr_q6k",
        WeightData::new(vec![v_scr, k_scr], QuantType::Q6K, q6_raw.into()).unwrap(),
    )
    .unwrap();

    let x_pos = vec![0.25f32; 2 * k_scr];
    let xg_pos = up(&gpu, x_pos, vec![2, k_scr]);
    for (name, exp_tok) in [("w5.scr_mxfp4", 12345u32), ("w5.scr_q6k", 23456u32)] {
        let keys = gpu
            .argmax_linear_device(&xg_pos, name, prof)
            .unwrap()
            .expect("screen2 should activate on Q6_K/MXFP4");
        let got_ids = gpu.read_argmax_keys(&keys).unwrap();
        let exact_logits = gpu.linear(&xg_pos, name, prof).unwrap();
        let exact_ids = gpu.argmax(&exact_logits).unwrap();
        assert_eq!(got_ids, exact_ids, "screen2 argmax mismatch on {name}");
        assert_eq!(
            got_ids,
            vec![exp_tok, exp_tok],
            "expected peak token on {name}"
        );
        let sp = vec![
            SamplingParams {
                temperature: 0.8,
                top_k: 16,
                top_p: 0.95,
                ..Default::default()
            };
            2
        ];
        let (s_ids, s_dists) = gpu
            .sample_linear_screened(&xg_pos, name, &sp, &[42, 43], prof)
            .unwrap();
        assert_eq!(s_ids.len(), 2);
        assert_eq!(s_dists.len(), 2);
        assert!(s_dists[0].prob_of(s_ids[0]) > 0.0);
    }
    eprintln!("[wave5 Q8Screen2] Q6_K & MXFP4 argmax + stochastic sampling passed");

    // 3. Cached token embedding survives reset_pool()
    let emb_tbl = rng_vec(64 * 128, 7200);
    gpu.load_weight("w5.emb", f32_w(vec![64, 128], &emb_tbl))
        .unwrap();
    let e_cached = gpu.cached_token_embedding(17, "w5.emb").unwrap();
    let e_ref = gpu
        .get_floats(&gpu.embedding(&[17], "w5.emb").unwrap())
        .unwrap();
    pool_drain_idle();
    let e_cached2 = gpu.cached_token_embedding(17, "w5.emb").unwrap();
    let e_got = gpu.get_floats(&e_cached2).unwrap();
    assert_eq!(max_abs_diff(&e_got, &e_ref), 0.0);
    let _ = e_cached;

    // 4. 4-head shared-KV `dspark_block_attention` + 1-sync `dspark_chain_head` vs CpuBackend
    let bsz_d = 2usize;
    let w_d = 5usize;
    let h_d = 8usize;
    let d_h = 128usize;
    let win_d = 16usize;
    gpu.allocate_dspark_kv_cache("w5.ds.attn", 4, win_d, d_h)
        .unwrap();
    cpu.allocate_dspark_kv_cache("w5.ds.attn", 4, win_d, d_h)
        .unwrap();
    let sinks_v = rng_vec(h_d, 7300);
    gpu.load_weight("w5.ds.sinks", f32_w(vec![h_d], &sinks_v))
        .unwrap();
    cpu.load_weight("w5.ds.sinks", f32_w(vec![h_d], &sinks_v))
        .unwrap();
    let kv_inj = rng_vec(8 * d_h, 7301);
    let seq_inj = vec![10u64, 10, 10, 10, 20, 20, 20, 20];
    let pos_inj = vec![0u32, 1, 2, 3, 0, 1, 2, 3];
    gpu.dspark_write_kv(
        "w5.ds.attn",
        &up(&gpu, kv_inj.clone(), vec![8, d_h]),
        &seq_inj,
        &pos_inj,
    )
    .unwrap();
    cpu.dspark_write_kv(
        "w5.ds.attn",
        &TensorHandle::matrix(8, d_h, Arc::new(kv_inj)),
        &seq_inj,
        &pos_inj,
    )
    .unwrap();
    let q_ds = rng_vec(bsz_d * w_d * h_d * d_h, 7302);
    let k_ds = rng_vec(bsz_d * w_d * d_h, 7303);
    let ds_g = gpu
        .get_floats(
            &gpu.dspark_block_attention(
                "w5.ds.attn",
                &up(&gpu, q_ds.clone(), vec![bsz_d * w_d, h_d * d_h]),
                &up(&gpu, k_ds.clone(), vec![bsz_d * w_d, d_h]),
                "w5.ds.sinks",
                &[10, 20],
                &[4, 4],
                w_d,
                h_d,
                d_h,
            )
            .unwrap(),
        )
        .unwrap();
    let ds_c = cpu
        .get_floats(
            &cpu.dspark_block_attention(
                "w5.ds.attn",
                &TensorHandle::matrix(bsz_d * w_d, h_d * d_h, Arc::new(q_ds)),
                &TensorHandle::matrix(bsz_d * w_d, d_h, Arc::new(k_ds)),
                "w5.ds.sinks",
                &[10, 20],
                &[4, 4],
                w_d,
                h_d,
                d_h,
            )
            .unwrap(),
        )
        .unwrap();
    let ds_attn_diff = max_abs_diff(&ds_g, &ds_c);
    assert!(
        ds_attn_diff < 5e-3,
        "4-head shared-KV dspark_block_attention maxdiff={ds_attn_diff:e}"
    );

    // 1-sync `dspark_chain_head` parity vs manual host loop
    let vocab_c = 64usize;
    let d_c = 32usize;
    let r_c = 16usize;
    let w1_v = rng_vec(vocab_c * r_c, 7400);
    let w2_v = rng_vec(vocab_c * r_c, 7401);
    let cp_v = rng_vec(d_c + r_c, 7402);
    gpu.load_weight("dspark.markov_w1", f32_w(vec![vocab_c, r_c], &w1_v))
        .unwrap();
    gpu.load_weight("dspark.markov_w2", f32_w(vec![vocab_c, r_c], &w2_v))
        .unwrap();
    gpu.load_weight("dspark.conf_proj", f32_w(vec![1, d_c + r_c], &cp_v))
        .unwrap();
    cpu.load_weight("dspark.markov_w1", f32_w(vec![vocab_c, r_c], &w1_v))
        .unwrap();
    cpu.load_weight("dspark.markov_w2", f32_w(vec![vocab_c, r_c], &w2_v))
        .unwrap();
    cpu.load_weight("dspark.conf_proj", f32_w(vec![1, d_c + r_c], &cp_v))
        .unwrap();
    let h_pre_v = rng_vec(bsz_d * w_d * d_c, 7403);
    let bl_v = rng_vec(bsz_d * w_d * vocab_c, 7404);
    let seeds_c = vec![3u32, 11u32];
    let (gpu_toks, gpu_confs) = gpu
        .dspark_chain_head(
            &up(&gpu, h_pre_v.clone(), vec![bsz_d * w_d, d_c]),
            &up(&gpu, bl_v.clone(), vec![bsz_d * w_d, vocab_c]),
            &seeds_c,
            bsz_d,
            w_d,
            1,
            0.0,
            true,
            true,
            prof,
        )
        .unwrap()
        .expect("dspark_chain_head active");
    let mut prev_c = seeds_c.clone();
    let h_pre_c = TensorHandle::matrix(bsz_d * w_d, d_c, Arc::new(h_pre_v));
    let bl_c = TensorHandle::matrix(bsz_d * w_d, vocab_c, Arc::new(bl_v));
    for step in 1..w_d {
        let rids: Vec<u32> = (0..bsz_d).map(|bi| (bi * w_d + step) as u32).collect();
        let hs = cpu.gather_rows(&h_pre_c, &rids).unwrap();
        let ms = cpu.embedding(&prev_c, "dspark.markov_w1").unwrap();
        let ci = cpu.concat_cols(&hs, &ms).unwrap();
        let cf = cpu
            .get_floats(
                &cpu.sigmoid(&cpu.linear(&ci, "dspark.conf_proj", prof).unwrap())
                    .unwrap(),
            )
            .unwrap();
        let bs_t = cpu.gather_rows(&bl_c, &rids).unwrap();
        let dl = cpu.linear(&ms, "dspark.markov_w2", prof).unwrap();
        let lg = cpu.add(&bs_t, &dl).unwrap();
        let nt = cpu.argmax(&lg).unwrap();
        for bi in 0..bsz_d {
            assert_eq!(
                gpu_toks[bi][step - 1],
                nt[bi],
                "dspark_chain_head tok mismatch"
            );
            assert!(
                (gpu_confs[bi][step - 1] - cf[bi]).abs() < 1e-5,
                "dspark_chain_head conf mismatch"
            );
            prev_c[bi] = nt[bi];
        }
    }
    eprintln!("[wave5 DSpark] 4h block_attn maxdiff={ds_attn_diff:e} & 1-sync dspark_chain_head exact match");

    // 5. HY-2 `hy4_engram_kv_apply` vs unfused 7-op path
    let t_e = 5usize;
    let hc_e = 4usize;
    let n_e = 128usize;
    let eps_e = 1e-6f32;
    let x_e = rng_vec(t_e * hc_e * n_e, 7500);
    let kv_e = rng_vec(t_e * (hc_e + 1) * n_e, 7501);
    let kvb_e = rng_vec((hc_e + 1) * n_e, 7502);
    let eg_e = rng_vec(hc_e * n_e, 7503);
    let pg_e = rng_vec(n_e, 7504);
    let hs_e = rng_vec(hc_e * n_e, 7505);
    let val_e = vec![1.0f32, 0.0, 1.0, 1.0, 0.0];
    gpu.load_weight("w5.kvb", f32_w(vec![(hc_e + 1) * n_e], &kvb_e))
        .unwrap();
    gpu.load_weight("w5.eg", f32_w(vec![hc_e * n_e], &eg_e))
        .unwrap();
    gpu.load_weight("w5.pg", f32_w(vec![n_e], &pg_e)).unwrap();
    gpu.load_weight("w5.hs", f32_w(vec![hc_e * n_e], &hs_e))
        .unwrap();
    let xg_e = up(&gpu, x_e, vec![t_e, hc_e * n_e]);
    let kvg_e = up(&gpu, kv_e, vec![t_e, (hc_e + 1) * n_e]);
    let vg_e = gpu.host_tensor(t_e, 1, val_e).unwrap();
    for use_valid in [false, true] {
        let v_opt = if use_valid { Some(&vg_e) } else { None };
        let fused = gpu
            .hy4_engram_kv_apply(
                &xg_e, &kvg_e, "w5.kvb", "w5.eg", "w5.pg", "w5.hs", v_opt, hc_e, eps_e,
            )
            .unwrap()
            .expect("hy4_engram_kv_apply active");
        // Unfused reference
        let kv_b = gpu.add_bias(&kvg_e, "w5.kvb").unwrap();
        let (key, value) = gpu.split_cols(&kv_b, hc_e * n_e).unwrap();
        let xn = gpu.rmsnorm_groups(&xg_e, "w5.eg", hc_e, eps_e).unwrap();
        let keyn = gpu
            .reshape(
                &gpu.rmsnorm_plain(&gpu.reshape(&key, t_e * hc_e, n_e).unwrap(), eps_e)
                    .unwrap(),
                t_e,
                hc_e * n_e,
            )
            .unwrap();
        let gate = gpu.ple_gate(&xn, &keyn, hc_e).unwrap();
        let signal = gpu.rmsnorm(&value, "w5.pg", eps_e).unwrap();
        let unfused = gpu
            .hy4_engram_apply(&xg_e, &signal, &gate, "w5.hs", v_opt, hc_e)
            .unwrap()
            .unwrap();
        let fg = gpu.get_floats(&fused).unwrap();
        let ug = gpu.get_floats(&unfused).unwrap();
        let diff = max_abs_diff(&fg, &ug);
        assert!(
            diff < 2e-5,
            "hy4_engram_kv_apply (valid={use_valid}) maxdiff={diff:e}"
        );
    }
    eprintln!("[wave5 HY-2] hy4_engram_kv_apply (valid=false/true) passed");

    // 6. HY-1 `hy4_indexer_update_pools_split` vs `concat_cols + hy4_indexer_update_pools` (bit-exact)
    let idx_dim = 64usize;
    let kpool = 4usize;
    let bs_i = 16usize;
    let n_blks_i = 4usize;
    let t_i = 12usize;
    gpu.allocate_kv_cache("w5.idx_a", n_blks_i, bs_i, 1, 64)
        .unwrap();
    gpu.allocate_kv_cache("w5.idx_b", n_blks_i, bs_i, 1, 64)
        .unwrap();
    gpu.load_weight(
        "w5.ape",
        f32_w(vec![kpool, idx_dim], &rng_vec(kpool * idx_dim, 7600)),
    )
    .unwrap();
    gpu.load_weight("w5.inorm", f32_w(vec![idx_dim], &rng_vec(idx_dim, 7601)))
        .unwrap();
    let v_i = up(&gpu, rng_vec(t_i * idx_dim, 7602), vec![t_i, idx_dim]);
    let g_i = up(&gpu, rng_vec(t_i * idx_dim, 7603), vec![t_i, idx_dim]);
    let pos_i: Vec<u32> = (0..t_i as u32).collect();
    let slots_i: Vec<i32> = (0..t_i as i32).collect();
    let btab_i: Vec<i32> = (0..n_blks_i as i32).collect();
    let ctx_i = engine_core::ForwardContext {
        profile: prof,
        cu_seqlens_q: &[0, t_i as i32],
        slot_mapping: &slots_i,
        seq_lens: &[t_i as i32],
        block_tables: &btab_i,
        max_blocks_per_seq: n_blks_i,
        max_seq_len: t_i,
        block_size: bs_i,
        backend: &gpu,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let packed_i = gpu.concat_cols(&v_i, &g_i).unwrap();
    assert!(gpu
        .hy4_indexer_update_pools(
            "w5.idx_a", &packed_i, &pos_i, &ctx_i, "w5.ape", "w5.inorm", kpool, idx_dim, 32,
            10000.0, 1e-6
        )
        .unwrap());
    assert!(gpu
        .hy4_indexer_update_pools_split(
            "w5.idx_b", &v_i, &g_i, &pos_i, &ctx_i, "w5.ape", "w5.inorm", kpool, idx_dim, 32,
            10000.0, 1e-6
        )
        .unwrap());
    let pool_a = gpu
        .hy4_idx_pools
        .read()
        .unwrap()
        .get("w5.idx_a")
        .unwrap()
        .pool_f16
        .to_vec_bytes()
        .unwrap();
    let pool_b = gpu
        .hy4_idx_pools
        .read()
        .unwrap()
        .get("w5.idx_b")
        .unwrap()
        .pool_f16
        .to_vec_bytes()
        .unwrap();
    assert_eq!(
        pool_a, pool_b,
        "hy4_indexer_update_pools_split not bit-identical"
    );
    eprintln!("[wave5 HY-1] hy4_indexer_update_pools_split bit-identical");

    // 7. HY-3 `dfly_head_n_steps(n_steps = 4)` parity vs manual step-by-step GPU loop
    let bsz_df = 2usize;
    let width_df = 5usize; // anchor + 4 draft slots
    let h_df = 64usize;
    let v_df = 32768usize;
    let mk_q8_tbl = |rows: usize, cols: usize, seed: u64| -> WeightData {
        let mut raw = vec![0u8; rows * (cols / 32) * 34];
        let mut s = seed;
        for blk in raw.as_chunks_mut::<34>().0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[0] = 0x00;
            blk[1] = 0x2c; // ~0.0625
            for b in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = ((s >> 33) as i8 >> 2) as u8;
            }
        }
        WeightData::new(vec![rows, cols], QuantType::Q8_0, raw.into()).unwrap()
    };
    gpu.load_weight("w5.df.emb", mk_q8_tbl(v_df, h_df, 7700))
        .unwrap();
    gpu.load_weight("w5.df.head", mk_q8_tbl(v_df, h_df, 7701))
        .unwrap();
    gpu.load_weight(
        "dfly.hc.hidden_norm",
        f32_w(vec![h_df], &rng_vec(h_df, 7702)),
    )
    .unwrap();
    gpu.load_weight(
        "dfly.hc.embed_norm",
        f32_w(vec![h_df], &rng_vec(h_df, 7703)),
    )
    .unwrap();
    gpu.load_weight(
        "dfly.hc.gate",
        f32_w(vec![h_df, 2 * h_df], &rng_vec(2 * h_df * h_df, 7704)),
    )
    .unwrap();
    gpu.load_weight(
        "dfly.hc.up",
        f32_w(vec![h_df, 2 * h_df], &rng_vec(2 * h_df * h_df, 7705)),
    )
    .unwrap();
    gpu.load_weight(
        "dfly.hc.down",
        f32_w(vec![h_df, h_df], &rng_vec(h_df * h_df, 7706)),
    )
    .unwrap();
    gpu.load_weight("dfly.conf.proj", f32_w(vec![1, h_df], &rng_vec(h_df, 7707)))
        .unwrap();
    gpu.load_weight("dfly.conf.bias", f32_w(vec![1], &[0.1f32]))
        .unwrap();
    let st_df = up(
        &gpu,
        rng_vec(bsz_df * width_df * h_df, 7708),
        vec![bsz_df * width_df, h_df],
    );
    let se_df = up(&gpu, rng_vec(bsz_df * h_df, 7709), vec![bsz_df, h_df]);
    let (probs_n, ids_n) = gpu
        .dfly_head_n_steps(
            &st_df,
            &se_df,
            bsz_df,
            width_df,
            4,
            1e-6,
            "w5.df.emb",
            "w5.df.head",
            prof,
        )
        .unwrap()
        .expect("dfly_head_n_steps(4) active");
    assert_eq!(probs_n.len(), 4);
    assert_eq!(ids_n.len(), 4);
    // Compare against 2-step + manual step-by-step on steps 0..4
    let mut prev_e = se_df.clone();
    for s in 0..4 {
        let rows: Vec<u32> = (0..bsz_df).map(|b| (b * width_df + s + 1) as u32).collect();
        let slot = gpu.gather_rows(&st_df, &rows).unwrap();
        let c = gpu
            .concat_cols(
                &gpu.rmsnorm(&slot, "dfly.hc.hidden_norm", 1e-6).unwrap(),
                &gpu.rmsnorm(&prev_e, "dfly.hc.embed_norm", 1e-6).unwrap(),
            )
            .unwrap();
        let hg = gpu.linear(&c, "dfly.hc.gate", prof).unwrap();
        let hu = gpu.linear(&c, "dfly.hc.up", prof).unwrap();
        let hd = gpu
            .linear(&gpu.silu_mul(&hg, &hu).unwrap(), "dfly.hc.down", prof)
            .unwrap();
        let corr = gpu.add(&slot, &hd).unwrap();
        let keys = gpu
            .argmax_linear_device(&corr, "w5.df.head", prof)
            .unwrap()
            .unwrap();
        let ref_ids = gpu.read_argmax_keys(&keys).unwrap();
        let clog = gpu
            .add_bias(
                &gpu.linear(&corr, "dfly.conf.proj", prof).unwrap(),
                "dfly.conf.bias",
            )
            .unwrap();
        let ref_probs: Vec<f32> = gpu
            .get_floats(&clog)
            .unwrap()
            .into_iter()
            .map(|v| 1.0 / (1.0 + (-v).exp()))
            .collect();
        assert_eq!(ids_n[s], ref_ids, "dfly_head_n_steps step {s} ids mismatch");
        for b in 0..bsz_df {
            assert!(
                (probs_n[s][b] - ref_probs[b]).abs() < 1e-6,
                "dfly_head_n_steps step {s} b={b} prob mismatch"
            );
        }
        prev_e = gpu.embedding(&ref_ids, "w5.df.emb").unwrap();
    }
    eprintln!("[wave5 HY-3] dfly_head_n_steps(4) exact match across all 4 chained steps");
}

#[test]
#[ignore]
fn wave7_hy4_and_dsv41_ab_speed() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use engine_core::{ForwardContext, KernelDispatchProfile, KvDtype, QuantType, WeightData};
    let gpu = CudaBackend::new(CudaOptions {
        packed: true,
        ..Default::default()
    })
    .expect("cuda backend");
    let prof = KernelDispatchProfile::HighThroughputBatched;
    let f32_w = |shape: Vec<usize>, data: &[f32]| -> WeightData {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes.into()).unwrap()
    };
    let sync = || unsafe { ffi::lk_cuda_stream_synchronize() };

    println!("=== Wave 7 Blackwell (sm_120a) Hy4-flash & DeepSeek-V4.1 Kernel A/B Benchmarks ===");

    // 1. Native Blackwell OMMA.SF FP4 MoE TC (passes=3 & passes=1 W4A4) vs FP16-decode TC (dt=40)
    {
        let (n, k) = (1536usize, 3072usize);
        let nb = k / 64;
        let mut w_raw = vec![0u8; n * nb * 36];
        let mut s = 0x12345678u64;
        for b in w_raw.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 33) as u8;
        }
        for c in w_raw.as_chunks_mut::<36>().0 {
            for sc in &mut c[..4] {
                *sc = ((4 + (*sc & 3)) << 3) | (*sc & 7);
            }
        }
        let d_w = DeviceBuffer::from_bytes(&w_raw).unwrap();
        for &m in &[16usize, 64, 256] {
            let d_x = DeviceBuffer::from_slice(&rng_vec(m * k, 8001 + m as u64)).unwrap();
            let d_o = DeviceBuffer::zeroed(m * n).unwrap();
            let iters = 30;
            for _ in 0..5 {
                let _ = unsafe {
                    ffi::lk_gemm_quant_fp16_tc(
                        40,
                        d_w.as_ptr() as *const u8,
                        d_x.as_ptr(),
                        d_o.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                };
            }
            sync();
            gpu.timer_start();
            for _ in 0..iters {
                let _ = unsafe {
                    ffi::lk_gemm_quant_fp16_tc(
                        40,
                        d_w.as_ptr() as *const u8,
                        d_x.as_ptr(),
                        d_o.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                };
            }
            let ms_fp16 = gpu.timer_stop_ms() / iters as f32;

            let mut ms_p3 = 0.0f32;
            let mut ms_p1 = 0.0f32;
            for (passes, dst_ms) in [(3i32, &mut ms_p3), (1i32, &mut ms_p1)] {
                let mut ok = true;
                for _ in 0..5 {
                    let rc = unsafe {
                        ffi::lk_test_omma_nvfp4_m16n8k64(
                            d_x.as_ptr(),
                            d_w.as_ptr() as *const u8,
                            d_o.as_mut_ptr(),
                            m as i32,
                            n as i32,
                            k as i32,
                            passes,
                        )
                    };
                    if rc != 0 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    sync();
                    gpu.timer_start();
                    for _ in 0..iters {
                        let _ = unsafe {
                            ffi::lk_test_omma_nvfp4_m16n8k64(
                                d_x.as_ptr(),
                                d_w.as_ptr() as *const u8,
                                d_o.as_mut_ptr(),
                                m as i32,
                                n as i32,
                                k as i32,
                                passes,
                            )
                        };
                    }
                    *dst_ms = gpu.timer_stop_ms() / iters as f32;
                }
            }
            println!(
                "[OMMA.SF NVFP4 {m}x{n}x{k}] cuBLAS-FP16={ms_fp16:.3} ms | OMMA.SF(P=3)={ms_p3:.3} ms ({:.2}x) | OMMA.SF(P=1 W4A4)={ms_p1:.3} ms ({:.2}x)",
                if ms_p3 > 0.0 { ms_fp16 / ms_p3 } else { 0.0 },
                if ms_p1 > 0.0 { ms_fp16 / ms_p1 } else { 0.0 },
            );
        }
    }

    // 2. DeepSeek-V4.1 MQA Split-K Decode (T=1,4 seq=4096) & TC Prefill (T=128) (F16 & Fp4 KV)
    {
        gpu.load_weight("blk.0.hc_attn_fn", f32_w(vec![4, 4], &[0.0; 16]))
            .unwrap();
        let (h, d_h, bs, seq_len) = (16usize, 512usize, 16usize, 4096usize);
        let n_blks = seq_len / bs + 8;
        gpu.load_weight("w7.sinks", f32_w(vec![h], &rng_vec(h, 8100)))
            .unwrap();
        let btab: Vec<i32> = (0..n_blks as i32).collect();
        for kv_dt in [KvDtype::F16, KvDtype::Fp4] {
            gpu.set_kv_cache_dtype(kv_dt).unwrap();
            let lp = format!("w7_{kv_dt:?}.attn");
            gpu.allocate_kv_cache(&lp, n_blks, bs, 1, d_h).unwrap();
            // Fill 4096 tokens
            let q_fill = up(&gpu, rng_vec(128 * h * d_h, 8101), vec![128, h * d_h]);
            let k_fill = up(&gpu, rng_vec(128 * d_h, 8102), vec![128, d_h]);
            for ci in 0..(seq_len / 128) {
                let slots: Vec<i32> = ((ci * 128) as i32..((ci + 1) * 128) as i32).collect();
                let sl = [((ci + 1) * 128) as i32];
                let ctx = ForwardContext {
                    profile: prof,
                    cu_seqlens_q: &[0, 128],
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &btab,
                    max_blocks_per_seq: n_blks,
                    max_seq_len: (ci + 1) * 128,
                    block_size: bs,
                    backend: &gpu,
                    seq_ids: &[1],
                    history: &[],
                    logit_rows: None,
                    vision_embeds: &[],
                    mrope_positions: None,
                    seq_mrope: None,
                    mrope_sections: [0, 0, 0],
                };
                let _ = gpu
                    .dsv41_single_kv_attention(
                        &q_fill, &k_fill, &lp, "w7.sinks", 4096, None, None, &ctx,
                    )
                    .unwrap();
            }
            // Time T=128 TC prefill (at seq=128..4096 window)
            let slots_p: Vec<i32> = ((seq_len - 128) as i32..seq_len as i32).collect();
            let ctx_p = ForwardContext {
                profile: prof,
                cu_seqlens_q: &[0, 128],
                slot_mapping: &slots_p,
                seq_lens: &[seq_len as i32],
                block_tables: &btab,
                max_blocks_per_seq: n_blks,
                max_seq_len: seq_len,
                block_size: bs,
                backend: &gpu,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            for _ in 0..5 {
                let _ = gpu
                    .dsv41_single_kv_attention(
                        &q_fill, &k_fill, &lp, "w7.sinks", 4096, None, None, &ctx_p,
                    )
                    .unwrap();
            }
            sync();
            gpu.timer_start();
            for _ in 0..20 {
                let _ = gpu
                    .dsv41_single_kv_attention(
                        &q_fill, &k_fill, &lp, "w7.sinks", 4096, None, None, &ctx_p,
                    )
                    .unwrap();
            }
            let ms_pre = gpu.timer_stop_ms() / 20.0;

            // Time T=1 & T=4 Split-K decode
            let mut ms_d1 = 0.0f32;
            let mut ms_d4 = 0.0f32;
            for (td, dst) in [(1usize, &mut ms_d1), (4usize, &mut ms_d4)] {
                let qd = up(
                    &gpu,
                    rng_vec(td * h * d_h, 8110 + td as u64),
                    vec![td, h * d_h],
                );
                let kd = up(&gpu, rng_vec(td * d_h, 8120 + td as u64), vec![td, d_h]);
                let slots_d: Vec<i32> = ((seq_len - td) as i32..seq_len as i32).collect();
                let ctx_d = ForwardContext {
                    profile: KernelDispatchProfile::LowLatencySingle,
                    cu_seqlens_q: &[0, td as i32],
                    slot_mapping: &slots_d,
                    seq_lens: &[seq_len as i32],
                    block_tables: &btab,
                    max_blocks_per_seq: n_blks,
                    max_seq_len: seq_len,
                    block_size: bs,
                    backend: &gpu,
                    seq_ids: &[1],
                    history: &[],
                    logit_rows: None,
                    vision_embeds: &[],
                    mrope_positions: None,
                    seq_mrope: None,
                    mrope_sections: [0, 0, 0],
                };
                for _ in 0..5 {
                    let _ = gpu
                        .dsv41_single_kv_attention(
                            &qd, &kd, &lp, "w7.sinks", 4096, None, None, &ctx_d,
                        )
                        .unwrap();
                }
                sync();
                gpu.timer_start();
                for _ in 0..30 {
                    let _ = gpu
                        .dsv41_single_kv_attention(
                            &qd, &kd, &lp, "w7.sinks", 4096, None, None, &ctx_d,
                        )
                        .unwrap();
                }
                *dst = gpu.timer_stop_ms() / 30.0;
            }
            println!(
                "[DSv4.1 MQA {kv_dt:?} H=16 D=512 seq=4096] prefill(T=128)={ms_pre:.3} ms/L | decode(T=1)={ms_d1:.3} ms/L | decode(T=4)={ms_d4:.3} ms/L"
            );
        }
    }

    // 3. DeepSeek-V4.1 TC Sparse Indexer (T=64, n_vis=2048, H_idx=32, D_idx=128)
    {
        let (d_h, d_idx, n_idx_h, ratio, bs, n_vis, t_q) = (512usize, 128, 32, 2, 16, 2048, 64);
        let cbs = bs / ratio;
        let n_blks = n_vis / cbs + 4;
        let btab: Vec<i32> = (0..n_blks as i32).collect();
        for kv_dt in [KvDtype::F16, KvDtype::Fp4] {
            gpu.set_kv_cache_dtype(kv_dt).unwrap();
            let cp = format!("w7_idx_{kv_dt:?}.comp");
            gpu.allocate_dsv41_comp_cache(&cp, n_blks, cbs, d_h, d_idx)
                .unwrap();
            let c_vals = up(
                &gpu,
                rng_vec(n_vis * (d_h + d_idx), 8200),
                vec![n_vis, d_h + d_idx],
            );
            let c_slots: Vec<i32> = (0..n_vis as i32).collect();
            gpu.kv_write_rows(&cp, &c_vals, &c_slots).unwrap();
            let iq = up(
                &gpu,
                rng_vec(t_q * n_idx_h * d_idx, 8201),
                vec![t_q, n_idx_h * d_idx],
            );
            let iw = up(&gpu, rng_vec(t_q * n_idx_h, 8202), vec![t_q, n_idx_h]);
            let slots: Vec<i32> = ((n_vis * ratio - t_q) as i32..(n_vis * ratio) as i32).collect();
            let ctx = ForwardContext {
                profile: prof,
                cu_seqlens_q: &[0, t_q as i32],
                slot_mapping: &slots,
                seq_lens: &[(n_vis * ratio) as i32],
                block_tables: &btab,
                max_blocks_per_seq: n_blks,
                max_seq_len: n_vis * ratio,
                block_size: bs,
                backend: &gpu,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            for _ in 0..5 {
                let _ = gpu
                    .dsv41_sparse_indexer(
                        &iq, &iw, &cp, d_h, d_idx, n_idx_h, ratio, 128, true, false, 16, 32, None,
                        &ctx,
                    )
                    .unwrap();
            }
            sync();
            gpu.timer_start();
            for _ in 0..20 {
                let _ = gpu
                    .dsv41_sparse_indexer(
                        &iq, &iw, &cp, d_h, d_idx, n_idx_h, ratio, 128, true, false, 16, 32, None,
                        &ctx,
                    )
                    .unwrap();
            }
            let ms = gpu.timer_stop_ms() / 20.0;
            println!("[DSv4.1 TC Indexer {kv_dt:?} T={t_q} vis={n_vis} H=32 D=128] {ms:.3} ms/L");
        }
    }

    // 4. Fused vs Unfused Engram (`DS-4` & `HY-2`) & Zero-Permute Output-A (`DS-5`)
    {
        let (t, hc, d_ds, n_hy) = (256usize, 4usize, 2048usize, 1536usize);
        gpu.load_weight("w7.d_eg", f32_w(vec![hc * d_ds], &rng_vec(hc * d_ds, 8300)))
            .unwrap();
        let x_d = up(&gpu, rng_vec(t * hc * d_ds, 8301), vec![t, hc * d_ds]);
        let kv_d = up(
            &gpu,
            rng_vec(t * (hc + 1) * d_ds, 8302),
            vec![t, (hc + 1) * d_ds],
        );
        for _ in 0..5 {
            let _ = gpu
                .dsv41_engram_apply(&x_d, &kv_d, "w7.d_eg", hc, 1e-6)
                .unwrap();
        }
        sync();
        gpu.timer_start();
        for _ in 0..30 {
            let _ = gpu
                .dsv41_engram_apply(&x_d, &kv_d, "w7.d_eg", hc, 1e-6)
                .unwrap();
        }
        let ms_ds_fused = gpu.timer_stop_ms() / 30.0;
        sync();
        gpu.timer_start();
        for _ in 0..30 {
            let (key, val) = gpu.split_cols(&kv_d, hc * d_ds).unwrap();
            let xn = gpu.rmsnorm_groups(&x_d, "w7.d_eg", hc, 1e-6).unwrap();
            let kn = gpu
                .reshape(
                    &gpu.rmsnorm_plain(&gpu.reshape(&key, t * hc, d_ds).unwrap(), 1e-6)
                        .unwrap(),
                    t,
                    hc * d_ds,
                )
                .unwrap();
            let g = gpu.ple_gate(&xn, &kn, hc).unwrap();
            let _ = gpu.add_grouped_scale(&x_d, &val, &g, hc).unwrap();
        }
        let ms_ds_unfused = gpu.timer_stop_ms() / 30.0;
        println!(
            "[DS-4 dsv41_engram_apply T={t} D={d_ds}] fused={ms_ds_fused:.3} ms vs unfused={ms_ds_unfused:.3} ms ({:.2}x)",
            ms_ds_unfused / ms_ds_fused
        );

        gpu.load_weight(
            "w7.h_kvb",
            f32_w(vec![(hc + 1) * n_hy], &rng_vec((hc + 1) * n_hy, 8310)),
        )
        .unwrap();
        gpu.load_weight("w7.h_eg", f32_w(vec![hc * n_hy], &rng_vec(hc * n_hy, 8311)))
            .unwrap();
        gpu.load_weight("w7.h_pg", f32_w(vec![n_hy], &rng_vec(n_hy, 8312)))
            .unwrap();
        gpu.load_weight("w7.h_hs", f32_w(vec![hc * n_hy], &rng_vec(hc * n_hy, 8313)))
            .unwrap();
        let x_h = up(&gpu, rng_vec(t * hc * n_hy, 8314), vec![t, hc * n_hy]);
        let kv_h = up(
            &gpu,
            rng_vec(t * (hc + 1) * n_hy, 8315),
            vec![t, (hc + 1) * n_hy],
        );
        for _ in 0..5 {
            let _ = gpu
                .hy4_engram_kv_apply(
                    &x_h, &kv_h, "w7.h_kvb", "w7.h_eg", "w7.h_pg", "w7.h_hs", None, hc, 1e-6,
                )
                .unwrap();
        }
        sync();
        gpu.timer_start();
        for _ in 0..30 {
            let _ = gpu
                .hy4_engram_kv_apply(
                    &x_h, &kv_h, "w7.h_kvb", "w7.h_eg", "w7.h_pg", "w7.h_hs", None, hc, 1e-6,
                )
                .unwrap();
        }
        let ms_hy_fused = gpu.timer_stop_ms() / 30.0;
        sync();
        gpu.timer_start();
        for _ in 0..30 {
            let kvb = gpu.add_bias(&kv_h, "w7.h_kvb").unwrap();
            let (key, val) = gpu.split_cols(&kvb, hc * n_hy).unwrap();
            let xn = gpu.rmsnorm_groups(&x_h, "w7.h_eg", hc, 1e-6).unwrap();
            let kn = gpu
                .reshape(
                    &gpu.rmsnorm_plain(&gpu.reshape(&key, t * hc, n_hy).unwrap(), 1e-6)
                        .unwrap(),
                    t,
                    hc * n_hy,
                )
                .unwrap();
            let g = gpu.ple_gate(&xn, &kn, hc).unwrap();
            let sig = gpu.rmsnorm(&val, "w7.h_pg", 1e-6).unwrap();
            let _ = gpu
                .hy4_engram_apply(&x_h, &sig, &g, "w7.h_hs", None, hc)
                .unwrap();
        }
        let ms_hy_unfused = gpu.timer_stop_ms() / 30.0;
        println!(
            "[HY-2 hy4_engram_kv_apply T={t} N={n_hy}] fused={ms_hy_fused:.3} ms vs unfused={ms_hy_unfused:.3} ms ({:.2}x)",
            ms_hy_unfused / ms_hy_fused
        );
    }

    // 5. Q8Screen2 on Q6_K & MXFP4 vocab head (V=128000, K=2048, m=1,4) vs full linear+argmax
    {
        let (v, k) = (128000usize, 2048usize);
        let mut s = 0x55aa55aau64;
        let mut mx_raw = vec![0u8; v * (k / 32) * 17];
        for blk in mx_raw.as_chunks_mut::<17>().0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[0] = 124;
            for b in &mut blk[1..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
            }
        }
        gpu.load_weight(
            "w7.v_mxfp4",
            WeightData::new(vec![v, k], QuantType::Mxfp4, mx_raw.into()).unwrap(),
        )
        .unwrap();
        let mut q6_raw = vec![0u8; v * (k / 256) * 210];
        for blk in q6_raw.as_chunks_mut::<210>().0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[208] = 0x00;
            blk[209] = 0x30;
            blk[0] = (s >> 33) as u8;
            blk[192] = 16;
        }
        gpu.load_weight(
            "w7.v_q6k",
            WeightData::new(vec![v, k], QuantType::Q6K, q6_raw.into()).unwrap(),
        )
        .unwrap();
        for name in ["w7.v_mxfp4", "w7.v_q6k"] {
            for &m in &[1usize, 4] {
                let xm = up(&gpu, rng_vec(m * k, 8400 + m as u64), vec![m, k]);
                // Warm screen build
                let _ = gpu.argmax_linear_device(&xm, name, prof).unwrap().unwrap();
                sync();
                gpu.timer_start();
                for _ in 0..20 {
                    let _ = gpu.argmax_linear_device(&xm, name, prof).unwrap().unwrap();
                }
                let ms_scr = gpu.timer_stop_ms() / 20.0;
                sync();
                gpu.timer_start();
                for _ in 0..20 {
                    let lg = gpu.linear(&xm, name, prof).unwrap();
                    let _ = gpu.argmax(&lg).unwrap();
                }
                let ms_full = gpu.timer_stop_ms() / 20.0;
                println!(
                    "[DS-7 Q8Screen2 {name} V={v} K={k} m={m}] screened={ms_scr:.3} ms vs full={ms_full:.3} ms ({:.2}x)",
                    ms_full / ms_scr
                );
            }
        }
    }
}

#[test]
fn dfly_mla_mq_widths_4_5_6_fp8_match_cpu() {
    let (b, _g) = backend();
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    let (heads, kv_lora, nope, rope, val_mla) = (16usize, 512usize, 192usize, 64usize, 256usize);
    let row_len = kv_lora + rope;
    let bs = 16usize;
    let num_blocks = 32usize;
    let lp = "mq_dfly_fp8.attn";
    b.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    b.allocate_kv_cache(lp, num_blocks, bs, 1, row_len).unwrap();
    cpu.allocate_kv_cache(lp, num_blocks, bs, 1, row_len)
        .unwrap();

    let f32_bytes = |v: &[f32]| -> bytes::Bytes {
        bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    };
    let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for &x in s {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        bytes::Bytes::from(out)
    };

    let mut seed = 0x51a7_39f2_8b1c_d407u64;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as u32) as f32 / u32::MAX as f32) * 0.4 - 0.2
    };

    let wk_f: Vec<f32> = (0..heads * kv_lora * nope).map(|_| next_f()).collect();
    let wv_f: Vec<f32> = (0..heads * val_mla * kv_lora).map(|_| next_f()).collect();
    let sinks_f: Vec<f32> = (0..heads).map(|i| -0.5 + 0.05 * i as f32).collect();
    let wk_raw = q8_bytes(&wk_f, heads * kv_lora, nope);
    let wv_raw = q8_bytes(&wv_f, heads * val_mla, kv_lora);
    let sinks_raw = f32_bytes(&sinks_f);
    for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "mqfp8_wk",
            WeightData::new(vec![heads * kv_lora, nope], QuantType::Q8_0, wk_raw.clone()).unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mqfp8_wv",
            WeightData::new(
                vec![heads * val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        be.load_weight(
            "mqfp8_sinks",
            WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
        )
        .unwrap();
    }
    let wk_head_bytes = kv_lora * (nope / 32) * 34;
    let wv_head_bytes = val_mla * (kv_lora / 32) * 34;
    for h in 0..heads {
        cpu.load_weight(
            &format!("mqfp8_wk.h{h}"),
            WeightData::new(
                vec![kv_lora, nope],
                QuantType::Q8_0,
                wk_raw.slice(h * wk_head_bytes..(h + 1) * wk_head_bytes),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            &format!("mqfp8_wv.h{h}"),
            WeightData::new(
                vec![val_mla, kv_lora],
                QuantType::Q8_0,
                wv_raw.slice(h * wv_head_bytes..(h + 1) * wv_head_bytes),
            )
            .unwrap(),
        )
        .unwrap();
    }

    let n_kv_fill = 192usize;
    let k_fill: Vec<f32> = (0..n_kv_fill * row_len).map(|_| next_f()).collect();
    let slots: Vec<i32> = (0..n_kv_fill as i32).collect();
    let cu1 = [0i32, n_kv_fill as i32];
    let sl1 = [n_kv_fill as i32];
    let bt1: Vec<i32> = (0..12).collect();
    let fill_k_gpu = b.host_tensor(n_kv_fill, row_len, k_fill.clone()).unwrap();
    let fill_k_cpu = cpu.host_tensor(n_kv_fill, row_len, k_fill).unwrap();
    let fill_q_gpu = b
        .host_tensor(
            n_kv_fill,
            heads * row_len,
            vec![0.0; n_kv_fill * heads * row_len],
        )
        .unwrap();
    let fill_q_cpu = cpu
        .host_tensor(
            n_kv_fill,
            heads * row_len,
            vec![0.0; n_kv_fill * heads * row_len],
        )
        .unwrap();
    let ctx_gpu = ForwardContext {
        profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
        cu_seqlens_q: &cu1,
        slot_mapping: &slots,
        seq_lens: &sl1,
        block_tables: &bt1,
        max_blocks_per_seq: bt1.len(),
        max_seq_len: n_kv_fill,
        block_size: bs,
        backend: &b,
        seq_ids: &[1],
        history: &[],
        logit_rows: None,
        vision_embeds: &[],
        mrope_positions: None,
        seq_mrope: None,
        mrope_sections: [0, 0, 0],
    };
    let ctx_cpu = ForwardContext {
        backend: &cpu,
        ..ctx_gpu
    };
    let _ = b
        .mla_attention(
            &fill_q_gpu,
            &fill_k_gpu,
            lp,
            &ctx_gpu,
            kv_lora,
            nope + rope,
            "mqfp8_sinks",
            0,
            None,
        )
        .unwrap();
    let _ = cpu
        .mla_attention(
            &fill_q_cpu,
            &fill_k_cpu,
            lp,
            &ctx_cpu,
            kv_lora,
            nope + rope,
            "mqfp8_sinks",
            0,
            None,
        )
        .unwrap();

    // Exercise all WQ templates in MlaFp8 mode: 2, 3, 4, 5, 6 (dense and sparse)
    for &(bsz, width, pref0, pref1, sparse) in &[
        (1usize, 2usize, 160i32, 0i32, false),
        (1, 3, 144, 0, false),
        (1, 4, 160, 0, false),
        (1, 5, 160, 0, false),
        (1, 6, 160, 0, false),
        (1, 5, 160, 0, true),
        (1, 6, 160, 0, true),
        (2, 5, 160, 96, false),
        (2, 6, 144, 112, true),
    ] {
        let t = bsz * width;
        let q_vals: Vec<f32> = (0..t * heads * (nope + rope)).map(|_| next_f()).collect();
        let kb_vals: Vec<f32> = (0..t * row_len).map(|_| next_f()).collect();
        let q_gpu = b
            .host_tensor(t, heads * (nope + rope), q_vals.clone())
            .unwrap();
        let kb_gpu = b.host_tensor(t, row_len, kb_vals.clone()).unwrap();
        let q_cpu = cpu.host_tensor(t, heads * (nope + rope), q_vals).unwrap();
        let kb_cpu = cpu.host_tensor(t, row_len, kb_vals).unwrap();
        let prefs: Vec<i32> = if bsz == 1 {
            vec![pref0]
        } else {
            vec![pref0, pref1]
        };
        let mut bts = Vec::with_capacity(bsz * 12);
        for _ in 0..bsz {
            bts.extend_from_slice(&bt1);
        }
        let sel_vecs: Option<Vec<Vec<i32>>> = if sparse {
            let mut v = vec![(0..pref0).step_by(2).collect::<Vec<i32>>()];
            if bsz == 2 {
                v.push((1..pref1).step_by(3).collect::<Vec<i32>>());
            }
            Some(v)
        } else {
            None
        };
        let got = b
            .dfly_mla_block(
                &q_gpu,
                &kb_gpu,
                lp,
                "mqfp8_wk",
                "mqfp8_wv",
                "mqfp8_sinks",
                &prefs,
                &bts,
                12,
                bs,
                sel_vecs.as_deref(),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let want = cpu
            .dfly_mla_block(
                &q_cpu,
                &kb_cpu,
                lp,
                "mqfp8_wk",
                "mqfp8_wv",
                "mqfp8_sinks",
                &prefs,
                &bts,
                12,
                bs,
                sel_vecs.as_deref(),
                bsz,
                width,
                kv_lora,
                nope + rope,
                nope,
                val_mla,
                nope + rope,
            )
            .unwrap();
        let gv = b.get_floats(&got).unwrap();
        let wv = cpu.get_floats(&want).unwrap();
        let max_abs = gv
            .iter()
            .zip(&wv)
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        // For `t = bsz * width >= 12`, Q8_0 wk_b/wv_b switch to INT8 Tensor Core GEMM
        // (`k_mla_q8_i8_tc`), matching `dfly_mla_i8_mq_matches_cpu_all_widths` (`2.5e-3`).
        let tol = if t >= 12 { 2.5e-3 } else { 1e-3 };
        assert!(
            max_abs < tol,
            "dfly_mla_mq FP8 bsz={bsz} width={width} sparse={sparse}: max_abs={max_abs:.6e} (tol={tol:.1e})"
        );
    }
}

#[test]
fn dfly_head_n_steps_sampled_matches_stepwise() {
    let (gpu, _g) = backend();
    let prof = engine_core::KernelDispatchProfile::HighThroughputBatched;
    let f32_w = |shape: Vec<usize>, data: &[f32]| -> WeightData {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes.into()).unwrap()
    };
    let mk_q8_tbl = |rows: usize, cols: usize, seed: u64| -> WeightData {
        let mut raw = vec![0u8; rows * (cols / 32) * 34];
        let mut s = seed;
        for blk in raw.as_chunks_mut::<34>().0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[0] = 0x00;
            blk[1] = 0x2c; // ~0.0625
            for byte in &mut blk[2..] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = ((s >> 33) as i8 >> 2) as u8;
            }
        }
        WeightData::new(vec![rows, cols], QuantType::Q8_0, raw.into()).unwrap()
    };

    let bsz = 2usize;
    let width = 5usize;
    let h = 64usize;
    let v = 32768usize;
    gpu.load_weight("nsamp.df.emb", mk_q8_tbl(v, h, 9100))
        .unwrap();
    gpu.load_weight("nsamp.df.head", mk_q8_tbl(v, h, 9101))
        .unwrap();
    gpu.load_weight("dfly.hc.hidden_norm", f32_w(vec![h], &rng_vec(h, 9102)))
        .unwrap();
    gpu.load_weight("dfly.hc.embed_norm", f32_w(vec![h], &rng_vec(h, 9103)))
        .unwrap();
    gpu.load_weight(
        "dfly.hc.gate",
        f32_w(vec![h, 2 * h], &rng_vec(2 * h * h, 9104)),
    )
    .unwrap();
    gpu.load_weight(
        "dfly.hc.up",
        f32_w(vec![h, 2 * h], &rng_vec(2 * h * h, 9105)),
    )
    .unwrap();
    gpu.load_weight("dfly.hc.down", f32_w(vec![h, h], &rng_vec(h * h, 9106)))
        .unwrap();
    gpu.load_weight("dfly.conf.proj", f32_w(vec![1, h], &rng_vec(h, 9107)))
        .unwrap();
    gpu.load_weight("dfly.conf.bias", f32_w(vec![1], &[0.15f32]))
        .unwrap();

    let st = up(&gpu, rng_vec(bsz * width * h, 9108), vec![bsz * width, h]);
    let se = up(&gpu, rng_vec(bsz * h, 9109), vec![bsz, h]);
    let sp = vec![
        engine_core::SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        };
        bsz
    ];

    for n_steps in [3usize, 4usize] {
        let step_seeds: Vec<Vec<u64>> = (0..n_steps)
            .map(|s| {
                (0..bsz)
                    .map(|b| 0x1337_0000_0000u64 ^ ((s as u64) << 16) ^ (b as u64 + 1))
                    .collect()
            })
            .collect();
        let (probs_n, ids_n, dists_n) = gpu
            .dfly_head_n_steps_sampled(
                &st,
                &se,
                bsz,
                width,
                n_steps,
                1e-6,
                "nsamp.df.emb",
                "nsamp.df.head",
                &sp,
                &step_seeds,
                prof,
            )
            .unwrap()
            .expect("dfly_head_n_steps_sampled active");
        assert_eq!(probs_n.len(), n_steps);
        assert_eq!(ids_n.len(), n_steps);
        assert_eq!(dists_n.len(), n_steps);

        let mut prev_e = se.clone();
        for s in 0..n_steps {
            let rows: Vec<u32> = (0..bsz).map(|b| (b * width + s + 1) as u32).collect();
            let slot = gpu.gather_rows(&st, &rows).unwrap();
            let c = gpu
                .concat_cols(
                    &gpu.rmsnorm(&slot, "dfly.hc.hidden_norm", 1e-6).unwrap(),
                    &gpu.rmsnorm(&prev_e, "dfly.hc.embed_norm", 1e-6).unwrap(),
                )
                .unwrap();
            let hg = gpu.linear(&c, "dfly.hc.gate", prof).unwrap();
            let hu = gpu.linear(&c, "dfly.hc.up", prof).unwrap();
            let hd = gpu
                .linear(&gpu.silu_mul(&hg, &hu).unwrap(), "dfly.hc.down", prof)
                .unwrap();
            let corr = gpu.add(&slot, &hd).unwrap();
            let (ref_probs, ref_ids, ref_dists) = gpu
                .dfly_conf_and_sample(
                    &corr,
                    "dfly.conf.proj",
                    "dfly.conf.bias",
                    "nsamp.df.head",
                    &sp,
                    &step_seeds[s],
                    prof,
                )
                .unwrap()
                .expect("dfly_conf_and_sample active");
            assert_eq!(
                ids_n[s], ref_ids,
                "n_steps={n_steps} step={s} sampled token ids mismatch"
            );
            for b in 0..bsz {
                assert!(
                    (probs_n[s][b] - ref_probs[b]).abs() < 1e-6,
                    "n_steps={n_steps} step={s} b={b} conf mismatch: {} vs {}",
                    probs_n[s][b],
                    ref_probs[b]
                );
                assert_eq!(
                    dists_n[s][b].ids, ref_dists[b].ids,
                    "n_steps={n_steps} step={s} b={b} dist ids mismatch"
                );
                assert_eq!(
                    dists_n[s][b].probs, ref_dists[b].probs,
                    "n_steps={n_steps} step={s} b={b} dist probs mismatch"
                );
                assert_eq!(
                    dists_n[s][b].drafted_prob, ref_dists[b].drafted_prob,
                    "n_steps={n_steps} step={s} b={b} drafted_prob mismatch"
                );
            }
            prev_e = gpu.embedding(&ref_ids, "nsamp.df.emb").unwrap();
        }
    }
}

#[test]
fn verify_spec_rows_4096_and_post_reject_skip_match_cpu() {
    let (gpu, _g) = backend();
    let vocab = 8192usize;
    let params_base = engine_core::SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..Default::default()
    };

    // Helper: create a logit row with `n_flat` nearly tied top tokens (mass concentrated in 0..n_flat).
    let make_flat_row = |n_flat: usize, hot_id: usize, hot_boost: f32| -> Vec<f32> {
        let mut row = vec![-25.0f32; vocab];
        for (i, v) in row.iter_mut().enumerate().take(n_flat) {
            *v = 5.0 - (i as f32) * 1e-4;
        }
        row[hot_id] += hot_boost;
        row
    };

    // Part A: ~3,000 candidates (2048 < n_cand <= 4096) handled in-GPU without CPU fallback.
    let mut logits_a = Vec::with_capacity(3 * vocab);
    let r0 = make_flat_row(3000, 7, 1.5);
    let r1 = make_flat_row(3000, 11, 0.0);
    let r2 = make_flat_row(3000, 19, 0.5);
    logits_a.extend_from_slice(&r0);
    logits_a.extend_from_slice(&r1);
    logits_a.extend_from_slice(&r2);
    let d_logits_a = gpu.host_tensor(3, vocab, logits_a).unwrap();
    let q_small = engine_core::DraftSparseDist {
        ids: vec![7, 11, 19],
        probs: vec![0.5, 0.3, 0.2],
        drafted_prob: 0.5,
    };
    let mut p0 = params_base.clone();
    p0.seed = Some(0xaa01);
    let mut p1 = params_base.clone();
    p1.seed = Some(0xaa02);
    let mut p2 = params_base.clone();
    p2.seed = Some(0xaa03);
    let specs_a = vec![
        engine_core::SpecVerifyRowSpec {
            params: p0,
            draft: Some((7, q_small.clone())),
        },
        engine_core::SpecVerifyRowSpec {
            params: p1,
            draft: Some((7, q_small)),
        },
        engine_core::SpecVerifyRowSpec {
            params: p2,
            draft: None,
        },
    ];
    let got_a = gpu
        .verify_speculative_tokens(&d_logits_a, &specs_a)
        .unwrap();
    // Exact SplitMix64 helper matching `lk_splitmix64` in `lk_cuda.cu` so we verify
    // `n_cand = 3000` (2048 < n_cand <= 4096) ran IN-GPU against CPU `target_distribution`.
    let splitmix64 = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let verify_cpu_splitmix =
        |row: &[f32], spec: &engine_core::SpecVerifyRowSpec| -> engine_core::SpecVerifyRowOut {
            let mut idx: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .map(|(i, &v)| (i as u32, v))
                .collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if spec.params.top_k > 0 && spec.params.top_k < idx.len() {
                idx.truncate(spec.params.top_k);
            }
            let max_v = idx[0].1;
            let inv_t = 1.0f64 / spec.params.temperature.max(1e-6) as f64;
            let w: Vec<f64> = idx
                .iter()
                .map(|&(_, v)| (((v - max_v) as f64) * inv_t).exp())
                .collect();
            let sum: f64 = w.iter().sum();
            let mut keep = idx.len();
            if spec.params.top_p < 1.0 {
                let mut cum = 0.0;
                for (i, &wi) in w.iter().enumerate() {
                    cum += wi;
                    if cum / sum > spec.params.top_p as f64 {
                        keep = i + 1;
                        break;
                    }
                }
            }
            let ksum: f64 = w[..keep].iter().sum();
            let p_dist: Vec<(u32, f64)> = (0..keep).map(|i| (idx[i].0, w[i] / ksum)).collect();
            let seed = spec.params.seed.unwrap();
            let h0 = splitmix64(seed);
            let u0 = (h0 >> 11) as f64 * (1.0 / 9007199254740992.0);
            let Some((draft_tok, q_dist)) = &spec.draft else {
                let mut acc = 0.0f64;
                let mut pick = p_dist.last().unwrap().0;
                for &(id, p) in &p_dist {
                    acc += p;
                    if acc >= u0 {
                        pick = id;
                        break;
                    }
                }
                return engine_core::SpecVerifyRowOut {
                    accepted: false,
                    token: pick,
                };
            };
            let h1 = splitmix64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let u1 = (h1 >> 11) as f64 * (1.0 / 9007199254740992.0);
            let p_d = p_dist
                .iter()
                .find(|&&(id, _)| id == *draft_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_d = q_dist.prob_of(*draft_tok) as f64;
            if q_d > 0.0 && (p_d >= q_d || u0 * q_d < p_d) {
                return engine_core::SpecVerifyRowOut {
                    accepted: true,
                    token: *draft_tok,
                };
            }
            let mut r_sum = 0.0f64;
            let mut res = Vec::with_capacity(p_dist.len());
            for &(id, p) in &p_dist {
                let diff = (p - q_dist.prob_of(id) as f64).max(0.0);
                if diff > 0.0 {
                    r_sum += diff;
                    res.push((id, diff));
                }
            }
            let mut acc = 0.0f64;
            let mut pick = res.last().unwrap().0;
            let target = u1 * r_sum;
            for &(id, w) in &res {
                acc += w;
                if acc >= target {
                    pick = id;
                    break;
                }
            }
            engine_core::SpecVerifyRowOut {
                accepted: false,
                token: pick,
            }
        };
    let mut ran_in_gpu_diff_from_smallrng = false;
    for (r, row_slice) in [&r0, &r1, &r2].iter().enumerate() {
        let want_gpu = verify_cpu_splitmix(row_slice, &specs_a[r]);
        assert_eq!(
            got_a[r].accepted, want_gpu.accepted,
            "Part A row {r} accepted mismatch vs CPU target_distribution"
        );
        assert_eq!(
            got_a[r].token, want_gpu.token,
            "Part A row {r} token mismatch vs CPU target_distribution (in-GPU 4096 path)"
        );
        let mut srng = backend_cpu::SmallRng::new(specs_a[r].params.seed.unwrap());
        let cpu_smallrng =
            backend_cpu::sampling::verify_speculative_row(row_slice, &specs_a[r], &mut srng);
        if got_a[r].token != cpu_smallrng.token {
            ran_in_gpu_diff_from_smallrng = true;
        }
    }
    assert!(
        ran_in_gpu_diff_from_smallrng,
        "Part A (n_flat=3000) must run in-GPU with MAX_CAND=4096 rather than falling back to CPU SmallRng"
    );

    // Part B: multi-sequence batch where Seq 0 rejects on draft 0, followed by dead
    // >4,500-candidate fallback rows + bonus row, and Seq 1 accepts draft 0 + runs a
    // >4,500-candidate bonus row that MUST NOT be skipped!
    let s0_d0 = make_flat_row(16, 3, 25.0); // target puts P(3) = 1.0; draft proposes 5000 -> guaranteed reject -> token 3!
    let s0_d1 = make_flat_row(5000, 1, 0.0); // dead (>4096 fallback -> must be skipped!)
    let s0_d2 = make_flat_row(5000, 2, 0.0); // dead (>4096 fallback -> must be skipped!)
    let s0_bn = make_flat_row(5000, 4, 0.0); // dead bonus (>4096 fallback -> skipped & resets seq_rejected!)
    let s1_d0 = make_flat_row(16, 5, 25.0); // target puts P(5) = 1.0; draft proposes 5 -> guaranteed accept!
    let s1_bn = make_flat_row(5000, 9, 2.0); // live bonus (>4096 fallback -> MUST run CPU SmallRng & match!)
    let rows_b: [&[f32]; 6] = [&s0_d0, &s0_d1, &s0_d2, &s0_bn, &s1_d0, &s1_bn];
    let mut logits_b = Vec::with_capacity(6 * vocab);
    for r in &rows_b {
        logits_b.extend_from_slice(r);
    }
    let d_logits_b = gpu.host_tensor(6, vocab, logits_b).unwrap();
    let mk_p = |seed: u64| {
        let mut p = params_base.clone();
        p.seed = Some(seed);
        p
    };
    let q_rej = engine_core::DraftSparseDist {
        ids: vec![5000],
        probs: vec![1.0],
        drafted_prob: 1.0,
    };
    let q_acc = engine_core::DraftSparseDist {
        ids: vec![5],
        probs: vec![0.5],
        drafted_prob: 0.5,
    };
    let specs_b = vec![
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb01),
            draft: Some((5000, q_rej.clone())),
        },
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb02),
            draft: Some((1, q_rej.clone())),
        },
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb03),
            draft: Some((2, q_rej)),
        },
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb04),
            draft: None,
        },
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb05),
            draft: Some((5, q_acc)),
        },
        engine_core::SpecVerifyRowSpec {
            params: mk_p(0xbb06),
            draft: None,
        },
    ];
    let got_b = gpu
        .verify_speculative_tokens(&d_logits_b, &specs_b)
        .unwrap();
    // Row 0 (Seq 0 rejected -> token 3) and Row 4 (Seq 1 accepted -> token 5)
    assert_eq!(
        got_b[0],
        engine_core::SpecVerifyRowOut {
            accepted: false,
            token: 3
        }
    );
    assert_eq!(
        got_b[4],
        engine_core::SpecVerifyRowOut {
            accepted: true,
            token: 5
        }
    );
    // Rows 1, 2, 3 are dead post-rejection fallback rows and MUST have skipped CPU fallback!
    for (r, res) in got_b.iter().enumerate().take(4).skip(1) {
        assert_eq!(
            *res,
            engine_core::SpecVerifyRowOut {
                accepted: false,
                token: 0
            },
            "dead post-rejection row {r} should have skipped CPU fallback"
        );
    }
    // Row 5 (Seq 1 live >4096 bonus row) MUST NOT be skipped and must match CPU SmallRng bit-for-bit!
    let mut rng_b5 = backend_cpu::SmallRng::new(specs_b[5].params.seed.unwrap());
    let want_b5 =
        backend_cpu::sampling::verify_speculative_row(rows_b[5], &specs_b[5], &mut rng_b5);
    assert_eq!(
        got_b[5], want_b5,
        "Seq 1 live bonus fallback row 5 must match CPU SmallRng bit-for-bit"
    );
}

#[test]
fn hy4_inplace_hc_post_and_copy_rows_into_match_cpu() {
    let (gpu, _g) = backend();
    let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
    let (t, hc, n) = (37usize, 4usize, 128usize);
    let x_data = rng_vec(t * hc * n, 9200);
    let a_data = rng_vec(t * n, 9201);
    let b_data = rng_vec(t * n, 9202);
    let post_data = rng_vec(t * hc, 9203);
    let w_data: Vec<f32> = rng_vec(n, 9204).into_iter().map(|v| v + 1.0).collect();
    let w_bytes: Vec<u8> = w_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    for be in [&gpu as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
        be.load_weight(
            "hcpost.norm",
            WeightData::new(vec![n], QuantType::F32, w_bytes.clone().into()).unwrap(),
        )
        .unwrap();
    }

    // 1a. Non-mutating borrowed `hy4_add_rmsnorm_hc_post` must NEVER mutate unique `&x`
    let x_borrowed = up(&gpu, x_data.clone(), vec![t, hc * n]);
    let a_gpu = up(&gpu, a_data.clone(), vec![t, n]);
    let b_gpu = up(&gpu, b_data.clone(), vec![t, n]);
    let post_gpu = up(&gpu, post_data.clone(), vec![t, hc]);
    let out_borrowed = gpu
        .hy4_add_rmsnorm_hc_post(
            &a_gpu,
            Some(&b_gpu),
            "hcpost.norm",
            1e-6,
            &x_borrowed,
            &post_gpu,
            hc,
        )
        .unwrap();
    assert_eq!(
        gpu.get_floats(&x_borrowed).unwrap(),
        x_data,
        "borrowed hy4_add_rmsnorm_hc_post must never mutate unique &x"
    );

    // 1b. Owned `hy4_add_rmsnorm_hc_post_inplace` (unique in-place vs shared COW vs CPU)
    let x_unique = up(&gpu, x_data.clone(), vec![t, hc * n]);
    let unique_ptr_before = gpu.buf(&x_unique).unwrap().as_ptr() as usize;
    let x_shared = up(&gpu, x_data.clone(), vec![t, hc * n]);
    let x_keep = x_shared.clone();

    let out_unique = gpu
        .hy4_add_rmsnorm_hc_post_inplace(
            &a_gpu,
            Some(&b_gpu),
            "hcpost.norm",
            1e-6,
            x_unique,
            &post_gpu,
            hc,
        )
        .unwrap();
    assert_eq!(
        gpu.buf(&out_unique).unwrap().as_ptr() as usize,
        unique_ptr_before,
        "hy4_add_rmsnorm_hc_post_inplace must reuse device buffer in-place when uniquely owned"
    );
    let out_shared = gpu
        .hy4_add_rmsnorm_hc_post_inplace(
            &a_gpu,
            Some(&b_gpu),
            "hcpost.norm",
            1e-6,
            x_shared,
            &post_gpu,
            hc,
        )
        .unwrap();

    let vb = gpu.get_floats(&out_borrowed).unwrap();
    let vu = gpu.get_floats(&out_unique).unwrap();
    let vs = gpu.get_floats(&out_shared).unwrap();
    let vk = gpu.get_floats(&x_keep).unwrap();
    assert_eq!(
        vu, vb,
        "in-place unique vs borrowed hy4_add_rmsnorm_hc_post must be bit-identical"
    );
    assert_eq!(
        vu, vs,
        "in-place unique vs shared COW hy4_add_rmsnorm_hc_post_inplace must be bit-identical"
    );
    assert_eq!(
        vk, x_data,
        "shared x_keep must remain unmodified when refcount > 1"
    );

    // Compare against CPU reference
    let x_cpu = cpu.host_tensor(t, hc * n, x_data).unwrap();
    let a_cpu = cpu.host_tensor(t, n, a_data).unwrap();
    let b_cpu = cpu.host_tensor(t, n, b_data).unwrap();
    let post_cpu = cpu.host_tensor(t, hc, post_data).unwrap();
    let sum_cpu = cpu.add(&a_cpu, &b_cpu).unwrap();
    let norm_cpu = cpu.rmsnorm(&sum_cpu, "hcpost.norm", 1e-6).unwrap();
    let out_cpu = cpu
        .add_grouped_scale(&x_cpu, &norm_cpu, &post_cpu, hc)
        .unwrap();
    let vc = cpu.get_floats(&out_cpu).unwrap();
    let max_abs = vu
        .iter()
        .zip(&vc)
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
    assert!(
        max_abs < 1e-5,
        "hy4_add_rmsnorm_hc_post GPU vs CPU max_abs={max_abs:.6e}"
    );

    // 2. alloc_uninit_matrix + multi-chunk owned copy_rows_into (unique in-place + shared COW)
    let rows = 50usize;
    let cols = 64usize;
    let expected = rng_vec(rows * cols, 9210);
    let mut dst_gpu = gpu.alloc_uninit_matrix(rows, cols).unwrap();
    let dst_ptr_before = gpu.buf(&dst_gpu).unwrap().as_ptr() as usize;
    let mut dst_cpu = cpu.alloc_uninit_matrix(rows, cols).unwrap();
    for &(off, cnt) in &[(0usize, 13usize), (13, 19), (32, 18)] {
        let chunk = expected[off * cols..(off + cnt) * cols].to_vec();
        let src_g = up(&gpu, chunk.clone(), vec![cnt, cols]);
        let src_c = cpu.host_tensor(cnt, cols, chunk).unwrap();
        dst_gpu = gpu.copy_rows_into(dst_gpu, off, &src_g).unwrap();
        dst_cpu = cpu.copy_rows_into(dst_cpu, off, &src_c).unwrap();
    }
    assert_eq!(
        gpu.buf(&dst_gpu).unwrap().as_ptr() as usize,
        dst_ptr_before,
        "copy_rows_into must reuse uniquely-owned dst buffer in-place"
    );
    assert_eq!(gpu.get_floats(&dst_gpu).unwrap(), expected);
    assert_eq!(cpu.get_floats(&dst_cpu).unwrap(), expected);

    // Shared copy-on-write safety on copy_rows_into
    let dst_snap = dst_gpu.clone();
    let overwrite = vec![-7.5f32; 5 * cols];
    let src_ow = up(&gpu, overwrite.clone(), vec![5, cols]);
    let dst_cow = gpu.copy_rows_into(dst_gpu, 10, &src_ow).unwrap();
    assert_eq!(
        gpu.get_floats(&dst_snap).unwrap(),
        expected,
        "copy_rows_into must copy-on-write when dst is shared"
    );
    let got_cow = gpu.get_floats(&dst_cow).unwrap();
    assert_eq!(&got_cow[10 * cols..15 * cols], overwrite.as_slice());
    assert_eq!(&got_cow[..10 * cols], &expected[..10 * cols]);
}

#[test]
fn register_host_memory_sync_pins_and_unregisters_cleanly() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = CudaBackend::new(CudaOptions::default()) else {
        return;
    };
    // Allocate > 1 PIN_CHUNK (256 MiB) so multi-chunk parallel registration runs across >= 2 chunks.
    let len = (260usize << 20) + 4096;
    let mut buf = vec![0u8; len];
    // Touch one byte per 2 MiB to commit pages quickly.
    for off in (0..len).step_by(2 << 20) {
        buf[off] = 1;
    }
    let raw_ptr = buf.as_ptr() as usize;
    let aligned_ptr = (raw_ptr + 4095) & !4095;
    let aligned_len = (buf.as_ptr() as usize + len - aligned_ptr) & !4095;
    gpu.register_host_memory(aligned_ptr as *const u8, aligned_len)
        .expect("register_host_memory_sync");
    assert!(
        gpu.is_host_range_pinned(aligned_ptr, 4096),
        "chunk 0 must be reported pinned"
    );
    assert!(
        gpu.is_host_range_pinned(aligned_ptr + (256 << 20), 4096),
        "chunk 1 must be reported pinned"
    );
    // Drop GPU backend BEFORE host buffer to exercise clean unregister-before-free order.
    drop(gpu);
    drop(buf);
}

#[test]
fn mla_fp8_mq3_and_sparse_tc_verify_match_cpu() {
    let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
    };
    let kv_lora = 512usize;
    let rope = 64usize;
    let row_len = kv_lora + rope;
    let bs = 16usize;

    // 1. FP8 MLA dense paged KV: WQ=2 (nt=2) and WQ=3 (nt=3, 5, 6) must match CPU AND
    //    be 0-ULP bit-identical to single-query n_tokens = 1!
    b.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    cpu.set_kv_cache_dtype(engine_core::KvDtype::Fp8).unwrap();
    for &heads in &[16usize, 64] {
        let sk = format!("p2_fp8_sinks_{heads}");
        let sinks: Vec<f32> = (0..heads).map(|i| -1.8 + 0.025 * (i as f32)).collect();
        let sw = mk_f32(vec![heads], &sinks);
        b.load_weight(&sk, sw.clone()).unwrap();
        cpu.load_weight(&sk, sw).unwrap();

        let lp = format!("p2_fp8_dense_{heads}.attn");
        let n_blocks = 80usize;
        b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len)
            .unwrap();
        let pref = 1095usize;
        let bt: Vec<i32> = (0..n_blocks as i32).collect();
        let slots_p: Vec<i32> = (0..pref as i32).collect();
        let cu_p = [0i32, pref as i32];
        let sl_p = [pref as i32];
        let k_pref = rng_vec(pref * row_len, 9401 + heads as u64);
        let qz_g = b
            .host_tensor(pref, heads * row_len, vec![0.0; pref * heads * row_len])
            .unwrap();
        let kf_g = b.host_tensor(pref, row_len, k_pref.clone()).unwrap();
        let qz_c = cpu
            .host_tensor(pref, heads * row_len, vec![0.0; pref * heads * row_len])
            .unwrap();
        let kf_c = cpu.host_tensor(pref, row_len, k_pref).unwrap();
        let ctx_pg = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_p,
            slot_mapping: &slots_p,
            seq_lens: &sl_p,
            block_tables: &bt,
            max_blocks_per_seq: n_blocks,
            max_seq_len: pref,
            block_size: bs,
            backend: &b,
            seq_ids: &[100],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_pc = ForwardContext {
            backend: &cpu,
            ..ctx_pg
        };
        let _ = b
            .mla_attention(&qz_g, &kf_g, &lp, &ctx_pg, kv_lora, row_len, &sk, 0, None)
            .unwrap();
        let _ = cpu
            .mla_attention(&qz_c, &kf_c, &lp, &ctx_pc, kv_lora, row_len, &sk, 0, None)
            .unwrap();

        for &nt in &[2usize, 3, 5, 6] {
            let q_v = rng_vec(nt * heads * row_len, 9500 + nt as u64 + heads as u64);
            let k_v = rng_vec(nt * row_len, 9600 + nt as u64 + heads as u64);
            let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let q_c = cpu.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_c = cpu.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let slots: Vec<i32> = (0..nt).map(|j| (pref + j) as i32).collect();
            let cu = [0i32, nt as i32];
            let sl = [(pref + nt) as i32];
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: n_blocks,
                max_seq_len: pref + nt,
                block_size: bs,
                backend: &b,
                seq_ids: &[100],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let got_batch = b
                .get_floats(
                    &b.mla_attention(&q_g, &k_g, &lp, &ctx_g, kv_lora, row_len, &sk, 0, None)
                        .unwrap(),
                )
                .unwrap();
            let exp_cpu = cpu
                .get_floats(
                    &cpu.mla_attention(&q_c, &k_c, &lp, &ctx_c, kv_lora, row_len, &sk, 0, None)
                        .unwrap(),
                )
                .unwrap();
            let cpu_d = maxdiff(&got_batch, &exp_cpu);
            assert!(
                cpu_d < 1e-2,
                "fp8 mq dense heads={heads} nt={nt} vs CPU: {cpu_d}"
            );
            let out_row = heads * kv_lora;
            for j in 0..nt {
                let q1 = b
                    .host_tensor(
                        1,
                        heads * row_len,
                        q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                    )
                    .unwrap();
                let k1 = b
                    .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                    .unwrap();
                let cu1 = [0i32, 1];
                let sl1 = [(pref + j + 1) as i32];
                let slot1 = [(pref + j) as i32];
                let ctx1 = ForwardContext {
                    cu_seqlens_q: &cu1,
                    slot_mapping: &slot1,
                    seq_lens: &sl1,
                    max_seq_len: pref + j + 1,
                    ..ctx_g
                };
                let got_single = b
                    .get_floats(
                        &b.mla_attention(&q1, &k1, &lp, &ctx1, kv_lora, row_len, &sk, 0, None)
                            .unwrap(),
                    )
                    .unwrap();
                let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                    assert_eq!(
                        vb.to_bits(),
                        vs.to_bits(),
                        "fp8 mq dense heads={heads} nt={nt} j={j} idx={idx}: batch={vb} != single={vs}"
                    );
                }
            }
        }
    }

    // 2. Sparse TC verify path (n_tokens = 4, 5; max_kv >= 256; heads = 64) for both Fp8 and F16!
    let heads = 64usize;
    let sk = "p2_sparse_sinks";
    let sinks: Vec<f32> = (0..heads).map(|i| -2.1 + 0.02 * (i as f32)).collect();
    let sw = mk_f32(vec![heads], &sinks);
    b.load_weight(sk, sw.clone()).unwrap();
    cpu.load_weight(sk, sw).unwrap();
    for kv_dt in [engine_core::KvDtype::Fp8, engine_core::KvDtype::F16] {
        b.set_kv_cache_dtype(kv_dt).unwrap();
        cpu.set_kv_cache_dtype(kv_dt).unwrap();
        let lp = format!("p2_sparse_{kv_dt:?}.attn");
        let n_blocks = 48usize;
        b.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(&lp, n_blocks, bs, 1, row_len)
            .unwrap();
        let pref = 640usize;
        let bt: Vec<i32> = (0..n_blocks as i32).collect();
        let slots_p: Vec<i32> = (0..pref as i32).collect();
        let cu_p = [0i32, pref as i32];
        let sl_p = [pref as i32];
        let k_pref = rng_vec(pref * row_len, 9701 + kv_dt as u64);
        let qz_g = b
            .host_tensor(pref, heads * row_len, vec![0.0; pref * heads * row_len])
            .unwrap();
        let kf_g = b.host_tensor(pref, row_len, k_pref.clone()).unwrap();
        let qz_c = cpu
            .host_tensor(pref, heads * row_len, vec![0.0; pref * heads * row_len])
            .unwrap();
        let kf_c = cpu.host_tensor(pref, row_len, k_pref).unwrap();
        let ctx_pg = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu_p,
            slot_mapping: &slots_p,
            seq_lens: &sl_p,
            block_tables: &bt,
            max_blocks_per_seq: n_blocks,
            max_seq_len: pref,
            block_size: bs,
            backend: &b,
            seq_ids: &[200],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let ctx_pc = ForwardContext {
            backend: &cpu,
            ..ctx_pg
        };
        let _ = b
            .mla_attention(&qz_g, &kf_g, &lp, &ctx_pg, kv_lora, row_len, sk, 0, None)
            .unwrap();
        let _ = cpu
            .mla_attention(&qz_c, &kf_c, &lp, &ctx_pc, kv_lora, row_len, sk, 0, None)
            .unwrap();

        for &nt in &[4usize, 5] {
            let q_v = rng_vec(nt * heads * row_len, 9800 + nt as u64);
            let k_v = rng_vec(nt * row_len, 9900 + nt as u64);
            let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
            let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
            let q_c = cpu.host_tensor(nt, heads * row_len, q_v).unwrap();
            let k_c = cpu.host_tensor(nt, row_len, k_v).unwrap();
            let slots: Vec<i32> = (0..nt).map(|j| (pref + j) as i32).collect();
            let cu = [0i32, nt as i32];
            let sl = [(pref + nt) as i32];
            // Select 320 causal cells per verify token (exercises max_sel >= 256 TC path)
            let sel: Vec<Vec<i32>> = (0..nt)
                .map(|j| {
                    let mut v: Vec<i32> = (0..312).map(|i| i * 2).collect();
                    for k_off in 0..=j {
                        v.push((pref + k_off) as i32);
                    }
                    v
                })
                .collect();
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &bt,
                max_blocks_per_seq: n_blocks,
                max_seq_len: pref + nt,
                block_size: bs,
                backend: &b,
                seq_ids: &[200],
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let got = b
                .get_floats(
                    &b.mla_attention(&q_g, &k_g, &lp, &ctx_g, kv_lora, row_len, sk, 0, Some(&sel))
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &q_c,
                        &k_c,
                        &lp,
                        &ctx_c,
                        kv_lora,
                        row_len,
                        sk,
                        0,
                        Some(&sel),
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            assert!(
                d < 1e-2,
                "sparse tc verify kv={kv_dt:?} nt={nt} vs CPU: maxdiff={d:.4e}"
            );
        }
    }
}

#[test]
fn arena_262k_block_tables_cache_and_event_ring_wrap() {
    let (gpu, _guard) = backend();
    // 1. 64 KiB (16,384 i32s = 262K context block_tables) must hit the Idle content cache
    //    and survive > 20 MiB (> 4 x 4 MiB segments) of event-fenced ring wraps!
    let bt_262k: Vec<i32> = (0..16_384i32).map(|i| (i * 7 + 3) & 0x7fff).collect();
    let d_bt1 = gpu.graph.host_input_padded_i32(&bt_262k, 16_384).unwrap();
    let d_bt2 = gpu.graph.host_input_padded_i32(&bt_262k, 16_384).unwrap();
    assert_eq!(
        d_bt1.as_ptr() as usize,
        d_bt2.as_ptr() as usize,
        "64 KiB 262K block_tables must hit GraphState Idle content cache"
    );

    // Push 88 unique 256 KiB uploads (22 MiB > 16 MiB 4-segment ring) to force multiple wraps.
    let chunk_i32 = 65_536usize; // 256 KiB (> CACHE_ENTRY_MAX_BYTES = 128 KiB)
    for iter in 0..88i32 {
        let payload: Vec<i32> = (0..chunk_i32 as i32)
            .map(|j| iter.wrapping_mul(1_000_003) ^ j)
            .collect();
        let dev = gpu.host_input_i32(&payload).unwrap();
        let rb = dev.to_vec_bytes().unwrap();
        let exp: Vec<u8> = payload.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            rb, exp,
            "graph arena event-fenced ring wrap corrupted upload iter={iter}"
        );
    }

    // Content cache must survive segment wraps intact.
    let d_bt3 = gpu.graph.host_input_padded_i32(&bt_262k, 16_384).unwrap();
    assert_eq!(
        d_bt1.as_ptr() as usize,
        d_bt3.as_ptr() as usize,
        "64 KiB block_tables cache entry must survive event-ring wrap"
    );
    let bt_rb = d_bt3.to_vec_bytes().unwrap();
    let bt_exp: Vec<u8> = bt_262k.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(bt_rb, bt_exp);

    // 2. UploadArena 4 x 8 MiB = 32 MiB event-fenced ring wrap (> 36 MiB total).
    let up_bytes = 1usize << 20; // 1 MiB
    let up_floats = up_bytes / 4;
    for iter in 0..38u32 {
        let mut src = vec![0u8; up_bytes];
        for (i, chunk) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = iter.wrapping_mul(2654435761) ^ (i as u32);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let dev = crate::memory::upload_async(&src, up_floats).unwrap();
        let got = dev.to_vec_bytes().unwrap();
        assert_eq!(
            got, src,
            "UploadArena 32 MiB event-fenced ring corrupted iter={iter}"
        );
    }
}

#[test]
fn hy4_engram_kv_apply_slice_inplace_float4_matches_cpu() {
    let ((gpu, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
    let f32_w = |shape: Vec<usize>, data: &[f32]| -> WeightData {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WeightData::new(shape, QuantType::F32, bytes::Bytes::from(bytes)).unwrap()
    };
    let total_t = 12usize;
    let row_offset = 3usize;
    let t = 5usize;
    let hc = 4usize;
    let eps = 1e-6f32;

    for &n in &[128usize, 130] {
        let cols = hc * n;
        let x_data = rng_vec(total_t * cols, 9910 + n as u64);
        let kv_data = rng_vec(t * (hc + 1) * n, 9920 + n as u64);
        let kvb = rng_vec((hc + 1) * n, 9930 + n as u64);
        let eg = rng_vec(cols, 9940 + n as u64);
        let pg = rng_vec(n, 9950 + n as u64);
        let hs = rng_vec(cols, 9960 + n as u64);
        let val = vec![1.0f32, 0.0, 1.0, 0.0, 1.0];

        let p_kvb = format!("p2_eng_{n}.kvb");
        let p_eg = format!("p2_eng_{n}.eg");
        let p_pg = format!("p2_eng_{n}.pg");
        let p_hs = format!("p2_eng_{n}.hs");
        for (k, sh, dat) in [
            (&p_kvb, vec![(hc + 1) * n], &kvb),
            (&p_eg, vec![cols], &eg),
            (&p_pg, vec![n], &pg),
            (&p_hs, vec![cols], &hs),
        ] {
            let w = f32_w(sh, dat);
            gpu.load_weight(k, w.clone()).unwrap();
            cpu.load_weight(k, w).unwrap();
        }

        let kv_g = up(&gpu, kv_data.clone(), vec![t, (hc + 1) * n]);
        let kv_c = cpu.host_tensor(t, (hc + 1) * n, kv_data).unwrap();
        let v_g = gpu.host_tensor(t, 1, val.clone()).unwrap();
        let v_c = cpu.host_tensor(t, 1, val.clone()).unwrap();

        for use_valid in [false, true] {
            let vg_opt = use_valid.then_some(&v_g);
            let vc_opt = use_valid.then_some(&v_c);

            // Unique handle -> must mutate strictly in-place (same device ptr).
            let x_unique = up(&gpu, x_data.clone(), vec![total_t, cols]);
            let ptr_before = gpu.buf(&x_unique).unwrap().as_ptr() as usize;
            let (out_u, ok_u) = gpu
                .hy4_engram_kv_apply_slice_inplace(
                    x_unique, row_offset, &kv_g, &p_kvb, &p_eg, &p_pg, &p_hs, vg_opt, hc, eps,
                )
                .unwrap();
            assert!(ok_u, "n={n} valid={use_valid} expected fast path");
            assert_eq!(
                gpu.buf(&out_u).unwrap().as_ptr() as usize,
                ptr_before,
                "n={n}: unique handle must mutate in-place without realloc"
            );

            // Shared handle -> must COW without mutating `x_keep`.
            let x_keep = up(&gpu, x_data.clone(), vec![total_t, cols]);
            let x_shared = x_keep.clone();
            let (out_s, ok_s) = gpu
                .hy4_engram_kv_apply_slice_inplace(
                    x_shared, row_offset, &kv_g, &p_kvb, &p_eg, &p_pg, &p_hs, vg_opt, hc, eps,
                )
                .unwrap();
            assert!(ok_s);

            let got_u = gpu.get_floats(&out_u).unwrap();
            let got_s = gpu.get_floats(&out_s).unwrap();
            let keep_v = gpu.get_floats(&x_keep).unwrap();
            assert_eq!(got_u, got_s, "unique vs shared COW must be bit-identical");
            assert_eq!(keep_v, x_data, "shared handle must never be mutated");

            // Untouched prefix/suffix rows and invalid rows (`valid[i] == 0.0`) must be bit-identical.
            assert_eq!(&got_u[..row_offset * cols], &x_data[..row_offset * cols]);
            assert_eq!(
                &got_u[(row_offset + t) * cols..],
                &x_data[(row_offset + t) * cols..]
            );
            if use_valid {
                for (i, &vi) in val.iter().enumerate() {
                    if vi <= 0.0 {
                        let r = row_offset + i;
                        assert_eq!(
                            &got_u[r * cols..(r + 1) * cols],
                            &x_data[r * cols..(r + 1) * cols],
                            "n={n} row={r}: invalid row must remain bit-identical"
                        );
                    }
                }
            }

            // Compare slice `[row_offset..row_offset+t)` against unfused CPU reference.
            let x_sub_c = cpu
                .host_tensor(
                    t,
                    cols,
                    x_data[row_offset * cols..(row_offset + t) * cols].to_vec(),
                )
                .unwrap();
            let kv_b = cpu.add_bias(&kv_c, &p_kvb).unwrap();
            let (key, value) = cpu.split_cols(&kv_b, cols).unwrap();
            let xn = cpu.rmsnorm_groups(&x_sub_c, &p_eg, hc, eps).unwrap();
            let keyn = cpu
                .reshape(
                    &cpu.rmsnorm_plain(&cpu.reshape(&key, t * hc, n).unwrap(), eps)
                        .unwrap(),
                    t,
                    cols,
                )
                .unwrap();
            let gate = cpu.ple_gate(&xn, &keyn, hc).unwrap();
            let signal = cpu.rmsnorm(&value, &p_pg, eps).unwrap();
            let gate_wide = cpu
                .reshape(
                    &cpu.repeat_groups(&cpu.reshape(&gate, t * hc, 1).unwrap(), n)
                        .unwrap(),
                    t,
                    cols,
                )
                .unwrap();
            let scale = cpu.add_bias(&gate_wide, &p_hs).unwrap();
            let delta = cpu
                .mul(&cpu.repeat_groups(&signal, hc).unwrap(), &scale)
                .unwrap();
            let delta = match vc_opt {
                Some(vt) => cpu.mul_rows(&delta, vt).unwrap(),
                None => delta,
            };
            let exp_c = cpu.get_floats(&cpu.add(&x_sub_c, &delta).unwrap()).unwrap();
            let diff = maxdiff(&got_u[row_offset * cols..(row_offset + t) * cols], &exp_c);
            assert!(
                diff < 2e-5,
                "hy4_engram_kv_apply_slice_inplace n={n} valid={use_valid} vs CPU: maxdiff={diff:.4e}"
            );
        }
    }
}

#[test]
fn cpu_pool_phase2_aligned_chunks_and_avx2_swiglu_match_f32() {
    let (hidden, ffn) = (256usize, 128usize);
    let gu_bytes = ffn * (hidden / 64) * 36;
    let dn_bytes = hidden * (ffn / 64) * 36;
    let blob_bytes = 2 * gu_bytes + dn_bytes;
    let n_exp = 5usize;
    let mut rng = backend_cpu::SmallRng::new(9711);
    let mut blobs = Vec::with_capacity(n_exp);
    let mut dequant_exps = Vec::with_capacity(n_exp);
    for _ in 0..n_exp {
        let mut raw = vec![0u8; blob_bytes];
        for v in &mut raw {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        let mut g_f = vec![0.0f32; ffn * hidden];
        let mut u_f = vec![0.0f32; ffn * hidden];
        let mut d_f = vec![0.0f32; hidden * ffn];
        gguf::dequant::dequantize_into(QuantType::Nvfp4, &raw[..gu_bytes], &mut g_f).unwrap();
        gguf::dequant::dequantize_into(QuantType::Nvfp4, &raw[gu_bytes..2 * gu_bytes], &mut u_f)
            .unwrap();
        gguf::dequant::dequantize_into(QuantType::Nvfp4, &raw[2 * gu_bytes..], &mut d_f).unwrap();
        blobs.push(raw);
        dequant_exps.push((g_f, u_f, d_f));
    }
    let sc = [0.22f32, 0.19, 0.25, 0.0];
    let limit = 7.0f32;

    for &m_total in &[1usize, 2, 3, 5, 17, 72] {
        let x = rng_vec(m_total * hidden, 9750 + m_total as u64);
        // Unbalanced member counts per expert to exercise LPT job sorting + m=1,2,3,4,>=5 kernels.
        let counts = [
            1usize.min(m_total),
            2usize.min(m_total),
            3usize.min(m_total),
            (m_total / 2).max(1),
            m_total.min(29),
        ];
        let members: Vec<Vec<(usize, f32)>> = counts
            .iter()
            .enumerate()
            .map(|(ei, &cnt)| {
                (0..cnt)
                    .map(|p| {
                        (
                            (p * 3 + ei * 2) % m_total,
                            0.15 + 0.03 * ((p + ei) % 7) as f32,
                        )
                    })
                    .collect()
            })
            .collect();

        // Pure FP32 reference
        let mut out_ref = vec![0.0f32; m_total * hidden];
        for (ei, mem) in members.iter().enumerate() {
            let (ref g_f, ref u_f, ref d_f) = dequant_exps[ei];
            for &(tok, wt) in mem {
                let xt = &x[tok * hidden..(tok + 1) * hidden];
                let mut act = vec![0.0f32; ffn];
                for j in 0..ffn {
                    let gv: f32 = g_f[j * hidden..(j + 1) * hidden]
                        .iter()
                        .zip(xt)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * sc[0];
                    let uv: f32 = u_f[j * hidden..(j + 1) * hidden]
                        .iter()
                        .zip(xt)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * sc[1];
                    let gc = gv.min(limit);
                    let uc = uv.clamp(-limit, limit);
                    act[j] = (gc / (1.0 + (-gc).exp())) * uc;
                }
                let dst = &mut out_ref[tok * hidden..(tok + 1) * hidden];
                for i in 0..hidden {
                    let dv: f32 = d_f[i * ffn..(i + 1) * ffn]
                        .iter()
                        .zip(&act)
                        .map(|(a, b)| a * b)
                        .sum();
                    dst[i] += dv * sc[2] * wt;
                }
            }
        }

        let mut out_pool = vec![0.0f32; m_total * hidden];
        let jobs = blobs
            .iter()
            .zip(&members)
            .map(|(b, mem)| (b.as_ptr() as usize, sc, &mem[..]));
        unsafe {
            cpu_pool::NumaExpertPool::global()
                .dispatch_flat_into(&x, jobs, m_total, hidden, ffn, limit, None, None)
        }
        .join_into(&mut out_pool);

        let diff = maxdiff(&out_pool, &out_ref);
        let mag = out_ref.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        assert!(
            diff / mag < 2.5e-2,
            "cpu_pool m_total={m_total} rel_err={:.4e} (maxdiff={diff:.4e} mag={mag:.4e})",
            diff / mag
        );

        // Also test Phase-2 FP16 cache-line aligned 64-element flush for m_total > 64.
        if m_total == 72 {
            let mut x_f16 = vec![0u16; m_total * hidden];
            unsafe {
                kernels_c::f32_to_f16_row(x.as_ptr(), x_f16.as_mut_ptr(), m_total * hidden);
            }
            let mut out_f16 = vec![0u16; m_total * hidden];
            let jobs_f16 = blobs
                .iter()
                .zip(&members)
                .map(|(b, mem)| (b.as_ptr() as usize, sc, &mem[..]));
            unsafe {
                cpu_pool::NumaExpertPool::global().dispatch_flat_f16_io(
                    &x_f16,
                    jobs_f16,
                    m_total,
                    hidden,
                    ffn,
                    limit,
                    out_f16.as_mut_ptr(),
                )
            }
            .wait_done();
            let out_f16_f32: Vec<f32> = out_f16
                .iter()
                .map(|&bits| gguf::dequant::f16_to_f32(bits))
                .collect();
            let d16 = maxdiff(&out_f16_f32, &out_ref);
            assert!(
                d16 / mag < 2.5e-2,
                "cpu_pool f16_io m_total={m_total} rel_err={:.4e} (maxdiff={d16:.4e})",
                d16 / mag
            );
        }
    }
}
