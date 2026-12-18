//! DeepSeek-V4.1 STQ-Trellis `PAIR1` v8 and generic multi-quant 3-tier MoE
//! execution for `CudaBackend` (`VRAM Tier 1 -> RAM Tier 2 -> SSD Tier 3`),
//! including dual-GPU compute-peer streaming and optional AVX2 CPU miss eval.

use std::ffi::c_void;
use std::sync::Arc;

use engine_core::{ComputeBackend, EngineError, QuantType, Result, TensorHandle};

use crate::ffi;
use crate::memory::{check, DeviceBuffer};
use crate::tier::{ExpertTier, PinnedTierGuard, StqExpertMeta, StqLayerMetaTable};
use crate::{read_expert_scales, CudaBackend, CudaWeight};

impl CudaBackend {
    /// Evaluate one STQ-Trellis `PAIR1` v8 expert whose full blob
    /// `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]` lives at `base_dev`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_stq_pair1_expert_device(
        &self,
        xe: &DeviceBuffer,
        n: usize,
        hidden: usize,
        ff: usize,
        limit: f32,
        base_dev: *const u8,
        gu_n: u8,
        up_n: u8,
        d_n: u8,
    ) -> Result<DeviceBuffer> {
        let (Some(gu_r), Some(up_r), Some(d_r)) = (
            gguf::stq::stq_pair1_rate_idx(gu_n),
            gguf::stq::stq_pair1_rate_idx(up_n),
            gguf::stq::stq_pair1_rate_idx(d_n),
        ) else {
            return Err(EngineError::Backend(format!(
                "invalid STQ PAIR1 rates ({gu_n}, {up_n}, {d_n})"
            )));
        };
        let g_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, gu_r);
        let u_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, up_r);
        let d_bytes = gguf::stq::stq_pair1_trellis_bytes(hidden, ff, d_r);
        let tail = unsafe { base_dev.add(g_bytes + u_bytes + d_bytes) };
        let suh_g = tail;
        let svh_g = unsafe { tail.add(2 * hidden) };
        let suh_u = unsafe { tail.add(2 * (hidden + ff)) };
        let svh_u = unsafe { tail.add(2 * (2 * hidden + ff)) };
        let suh_d = unsafe { tail.add(2 * (2 * hidden + 2 * ff)) };
        let svh_d = unsafe { tail.add(2 * (2 * hidden + 3 * ff)) };

        let g_buf = DeviceBuffer::alloc(n * ff)?;
        let u_buf = DeviceBuffer::alloc(n * ff)?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev,
                    gu_r as i32,
                    suh_g,
                    svh_g,
                    xe.as_ptr(),
                    g_buf.as_mut_ptr(),
                    n as i32,
                    hidden as i32,
                    ff as i32,
                )
            },
            "stq pair1 gate",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev.add(g_bytes),
                    up_r as i32,
                    suh_u,
                    svh_u,
                    xe.as_ptr(),
                    u_buf.as_mut_ptr(),
                    n as i32,
                    hidden as i32,
                    ff as i32,
                )
            },
            "stq pair1 up",
        )?;
        let g_t = self.tensor(vec![n, ff], g_buf);
        let u_t = self.tensor(vec![n, ff], u_buf);
        let act = self.silu_mul_clamped(&g_t, &u_t, limit)?;
        let act_buf = self.buf(&act)?;
        let out_buf = DeviceBuffer::alloc(n * hidden)?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev.add(g_bytes + u_bytes),
                    d_r as i32,
                    suh_d,
                    svh_d,
                    act_buf.as_ptr(),
                    out_buf.as_mut_ptr(),
                    n as i32,
                    ff as i32,
                    hidden as i32,
                )
            },
            "stq pair1 down",
        )?;
        Ok(out_buf)
    }

    /// Lazily build and return the flat per-expert STQ-Trellis `PAIR1` metadata table
    /// for `prefix` (returns `Ok(None)` if `prefix` is not an STQ layer).
    fn get_stq_expert_meta(
        &self,
        prefix: &str,
        min_experts: usize,
        hidden: usize,
    ) -> Result<Option<StqLayerMetaTable>> {
        {
            let guard = self.stq_expert_meta.lock().expect("stq_expert_meta");
            if let Some(entry) = guard.get(prefix) {
                match entry {
                    None => return Ok(None),
                    Some(cached) if cached.len() >= min_experts => {
                        return Ok(Some(Arc::clone(cached)));
                    }
                    Some(_) => {}
                }
            }
        }
        let weights = self.weights.read().expect("weights");
        let is_stq = weights
            .get(&format!("{prefix}.0.gate"))
            .is_some_and(|w| matches!(weight_dtype_and_bytes(w).0, QuantType::StqPair1(_)));
        if !is_stq {
            drop(weights);
            self.stq_expert_meta
                .lock()
                .expect("stq_expert_meta")
                .insert(prefix.to_string(), None);
            return Ok(None);
        }
        let max_idx = weights
            .keys()
            .filter_map(|k| {
                k.strip_prefix(prefix)
                    .and_then(|r| r.strip_prefix('.'))
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<usize>().ok())
            })
            .max()
            .map(|x| x + 1)
            .unwrap_or(0)
            .max(min_experts);
        let mut table = Vec::with_capacity(max_idx);
        for e in 0..max_idx {
            let ep = format!("{prefix}.{e}");
            let (Some(wg), Some(wu), Some(wd)) = (
                weights.get(&format!("{ep}.gate")),
                weights.get(&format!("{ep}.up")),
                weights.get(&format!("{ep}.down")),
            ) else {
                table.push(None);
                continue;
            };
            let ff = wg.rows();
            let (g_dt, g_bytes) = weight_dtype_and_bytes(wg);
            let (u_dt, u_bytes) = weight_dtype_and_bytes(wu);
            let (d_dt, d_bytes) = weight_dtype_and_bytes(wd);
            let (QuantType::StqPair1(gu_n), QuantType::StqPair1(up_n), QuantType::StqPair1(d_n)) =
                (g_dt, u_dt, d_dt)
            else {
                table.push(None);
                continue;
            };
            let (Some(gu_r), Some(up_r), Some(d_r)) = (
                gguf::stq::stq_pair1_rate_idx(gu_n),
                gguf::stq::stq_pair1_rate_idx(up_n),
                gguf::stq::stq_pair1_rate_idx(d_n),
            ) else {
                return Err(EngineError::Backend(format!(
                    "invalid STQ PAIR1 rates ({gu_n}, {up_n}, {d_n}) on {ep}"
                )));
            };
            let total_bytes =
                g_bytes + u_bytes + d_bytes + gguf::stq::stq_pair1_tail_bytes(hidden, ff);
            let (blob_ptr, blob_len, keepalive) = match weights.get(&format!("{ep}.blob")) {
                Some(bw) => match &**bw {
                    CudaWeight::HostPacked { data, .. } => (
                        Some(data.as_ptr()),
                        data.len().min(total_bytes),
                        Some(Arc::clone(bw)),
                    ),
                    _ => (None, 0, None),
                },
                None => (None, 0, None),
            };
            table.push(Some(StqExpertMeta {
                ff,
                gu_r,
                up_r,
                d_r,
                total_bytes,
                blob_ptr,
                blob_len,
                _keepalive: keepalive,
            }));
        }
        drop(weights);
        let arc = Arc::new(table);
        self.stq_expert_meta
            .lock()
            .expect("stq_expert_meta")
            .insert(prefix.to_string(), Some(Arc::clone(&arc)));
        Ok(Some(arc))
    }

    /// Evaluate a set of missed STQ-Trellis `PAIR1` experts in parallel across all
    /// CPU cores via tile-striped AVX2 `q15` kernels, accumulating weighted outputs
    /// directly into `cpu_out [m * hidden]`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn eval_stq_cpu_misses_parallel(
        jobs: &[(usize, u8, u8, u8, &[(usize, f32)])],
        h_x: &[f32],
        m: usize,
        hidden: usize,
        ff: usize,
        limit: f32,
        cpu_out: &mut [f32],
    ) {
        use rayon::prelude::*;
        struct JobBufs {
            blob_addr: usize,
            g_bytes: usize,
            u_bytes: usize,
            d_bytes: usize,
            gu_r: u8,
            up_r: u8,
            d_r: u8,
            me: usize,
            xq_g: Vec<i16>,
            xsc_g: Vec<f64>,
            xq_u: Vec<i16>,
            xsc_u: Vec<f64>,
            g_buf: Vec<f32>,
            u_buf: Vec<f32>,
            xq_d: Vec<i16>,
            xsc_d: Vec<f64>,
            out_e: Vec<f32>,
        }

        let mut bufs: Vec<JobBufs> = Vec::with_capacity(jobs.len());
        let mut xe_scratch: Vec<f32> = Vec::new();
        for &(blob_addr, gu_r, up_r, d_r, members) in jobs {
            let me = members.len();
            let g_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, gu_r);
            let u_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, up_r);
            let d_bytes = gguf::stq::stq_pair1_trellis_bytes(hidden, ff, d_r);
            xe_scratch.clear();
            xe_scratch.reserve(me * hidden);
            for &(tok, _) in members {
                xe_scratch.extend_from_slice(&h_x[tok * hidden..(tok + 1) * hidden]);
            }
            let mut xq_g = vec![0i16; me * hidden];
            let mut xsc_g = vec![0f64; me];
            let mut xq_u = vec![0i16; me * hidden];
            let mut xsc_u = vec![0f64; me];
            let tail = blob_addr + g_bytes + u_bytes + d_bytes;
            let suh_g = tail as *const u8;
            let suh_u = (tail + 2 * (hidden + ff)) as *const u8;
            unsafe {
                kernels_c::stq_pair1_pre_quant_avx2(
                    suh_g,
                    xe_scratch.as_ptr(),
                    me,
                    hidden,
                    xq_g.as_mut_ptr(),
                    xsc_g.as_mut_ptr(),
                );
                kernels_c::stq_pair1_pre_quant_avx2(
                    suh_u,
                    xe_scratch.as_ptr(),
                    me,
                    hidden,
                    xq_u.as_mut_ptr(),
                    xsc_u.as_mut_ptr(),
                );
            }
            bufs.push(JobBufs {
                blob_addr,
                g_bytes,
                u_bytes,
                d_bytes,
                gu_r,
                up_r,
                d_r,
                me,
                xq_g,
                xsc_g,
                xq_u,
                xsc_u,
                g_buf: vec![0f32; me * ff],
                u_buf: vec![0f32; me * ff],
                xq_d: vec![0i16; me * ff],
                xsc_d: vec![0f64; me],
                out_e: vec![0f32; me * hidden],
            });
        }

        // Phase 1: tile-striped parallel Gate + Up across all missed experts (4 tiles = 64 rows/chunk)
        const CHUNK_NT: usize = 4;
        let nt_ff = ff / 16;
        let mut gu_tasks: Vec<(usize, bool, usize, usize)> =
            Vec::with_capacity(bufs.len() * 2 * nt_ff.div_ceil(CHUNK_NT));
        for ji in 0..bufs.len() {
            let mut nt0 = 0;
            while nt0 < nt_ff {
                let nt1 = (nt0 + CHUNK_NT).min(nt_ff);
                gu_tasks.push((ji, false, nt0, nt1));
                gu_tasks.push((ji, true, nt0, nt1));
                nt0 = nt1;
            }
        }
        let gu_ptrs: Vec<(
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            u8,
            u8,
            usize,
        )> = bufs
            .iter_mut()
            .map(|b| {
                (
                    b.blob_addr,
                    b.blob_addr + b.g_bytes,
                    b.xq_g.as_ptr() as usize,
                    b.xsc_g.as_ptr() as usize,
                    b.xq_u.as_ptr() as usize,
                    b.xsc_u.as_ptr() as usize,
                    b.g_buf.as_mut_ptr() as usize,
                    b.u_buf.as_mut_ptr() as usize,
                    b.gu_r,
                    b.up_r,
                    b.me,
                )
            })
            .collect();
        gu_tasks.par_iter().for_each(|&(ji, is_up, nt0, nt1)| {
            let (gp, up, xqg, xsg, xqu, xsu, gb, ub, gu_r, up_r, me) = gu_ptrs[ji];
            unsafe {
                if !is_up {
                    kernels_c::stq_pair1_matvec_rows_avx2(
                        gp as *const u8,
                        gu_r,
                        xqg as *const i16,
                        xsg as *const f64,
                        me,
                        hidden,
                        ff,
                        nt0,
                        nt1,
                        gb as *mut f32,
                    );
                } else {
                    kernels_c::stq_pair1_matvec_rows_avx2(
                        up as *const u8,
                        up_r,
                        xqu as *const i16,
                        xsu as *const f64,
                        me,
                        hidden,
                        ff,
                        nt0,
                        nt1,
                        ub as *mut f32,
                    );
                }
            }
        });

        // Phase 2: Post-Hadamard(g, u) + clamped SwiGLU + Pre-quant(down)
        for b in &mut bufs {
            let tail = b.blob_addr + b.g_bytes + b.u_bytes + b.d_bytes;
            let svh_g = (tail + 2 * hidden) as *const u8;
            let svh_u = (tail + 2 * (2 * hidden + ff)) as *const u8;
            let suh_d = (tail + 2 * (2 * hidden + 2 * ff)) as *const u8;
            unsafe {
                kernels_c::stq_pair1_post_avx2(svh_g, b.g_buf.as_mut_ptr(), b.me, ff);
                kernels_c::stq_pair1_post_avx2(svh_u, b.u_buf.as_mut_ptr(), b.me, ff);
            }
            for i in 0..(b.me * ff) {
                let mut gv = b.g_buf[i];
                let mut uv = b.u_buf[i];
                if limit > 0.0 {
                    if gv > limit {
                        gv = limit;
                    }
                    uv = uv.clamp(-limit, limit);
                }
                b.g_buf[i] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            unsafe {
                kernels_c::stq_pair1_pre_quant_avx2(
                    suh_d,
                    b.g_buf.as_ptr(),
                    b.me,
                    ff,
                    b.xq_d.as_mut_ptr(),
                    b.xsc_d.as_mut_ptr(),
                );
            }
        }

        // Phase 3: tile-striped parallel Down across all missed experts
        let nt_h = hidden / 16;
        let mut down_tasks: Vec<(usize, usize, usize)> =
            Vec::with_capacity(bufs.len() * nt_h.div_ceil(CHUNK_NT));
        for ji in 0..bufs.len() {
            let mut nt0 = 0;
            while nt0 < nt_h {
                let nt1 = (nt0 + CHUNK_NT).min(nt_h);
                down_tasks.push((ji, nt0, nt1));
                nt0 = nt1;
            }
        }
        let down_ptrs: Vec<(usize, usize, usize, usize, u8, usize)> = bufs
            .iter_mut()
            .map(|b| {
                (
                    b.blob_addr + b.g_bytes + b.u_bytes,
                    b.xq_d.as_ptr() as usize,
                    b.xsc_d.as_ptr() as usize,
                    b.out_e.as_mut_ptr() as usize,
                    b.d_r,
                    b.me,
                )
            })
            .collect();
        down_tasks.par_iter().for_each(|&(ji, nt0, nt1)| {
            let (dp, xqd, xsd, ob, d_r, me) = down_ptrs[ji];
            unsafe {
                kernels_c::stq_pair1_matvec_rows_avx2(
                    dp as *const u8,
                    d_r,
                    xqd as *const i16,
                    xsd as *const f64,
                    me,
                    ff,
                    hidden,
                    nt0,
                    nt1,
                    ob as *mut f32,
                );
            }
        });

        // Phase 4: Post-Hadamard(down) + weighted accumulation into `cpu_out [m * hidden]`
        cpu_out[..m * hidden].fill(0.0);
        for (b, &(_, _, _, _, members)) in bufs.iter_mut().zip(jobs.iter()) {
            let tail = b.blob_addr + b.g_bytes + b.u_bytes + b.d_bytes;
            let svh_d = (tail + 2 * (2 * hidden + 3 * ff)) as *const u8;
            unsafe {
                kernels_c::stq_pair1_post_avx2(svh_d, b.out_e.as_mut_ptr(), b.me, hidden);
            }
            for (li, &(tok, w)) in members.iter().enumerate() {
                let src = &b.out_e[li * hidden..(li + 1) * hidden];
                let dst = &mut cpu_out[tok * hidden..(tok + 1) * hidden];
                for c in 0..hidden {
                    dst[c] += w * src[c];
                }
            }
        }
    }

    /// 3-way concurrent STQ-Trellis `PAIR1` MoE execution (GPU 0 local hits + Peer GPU 1
    /// local compute + parallel 44-core AVX2 CPU misses on decode, and non-evicting 50/50
    /// dual-GPU streaming on prefill).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn moe_blob_tier_stq(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        stq_table: &[Option<StqExpertMeta>],
        layer: usize,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
    ) -> Result<TensorHandle> {
        #[derive(Default)]
        struct StqGpuBatch {
            ptrs: Vec<usize>,
            is_host: Vec<u8>,
            bytes: Vec<usize>,
            gu_rates: Vec<i32>,
            up_rates: Vec<i32>,
            d_rates: Vec<i32>,
            exp_first: Vec<i32>,
            exp_len: Vec<i32>,
            pair_tokens: Vec<i32>,
            pair_weights: Vec<f32>,
            has_host: bool,
        }
        impl StqGpuBatch {
            #[allow(clippy::too_many_arguments)]
            fn push(
                &mut self,
                ptr: *const u8,
                is_host: bool,
                bytes: usize,
                gu_r: u8,
                up_r: u8,
                d_r: u8,
                members: &[(usize, f32)],
            ) {
                let first = self.pair_tokens.len() as i32;
                for &(tok, w) in members {
                    self.pair_tokens.push(tok as i32);
                    self.pair_weights.push(w);
                }
                self.ptrs.push(ptr as usize);
                self.is_host.push(u8::from(is_host));
                if is_host {
                    self.has_host = true;
                }
                self.bytes.push(bytes);
                self.gu_rates.push(gu_r as i32);
                self.up_rates.push(up_r as i32);
                self.d_rates.push(d_r as i32);
                self.exp_first.push(first);
                self.exp_len.push(members.len() as i32);
            }
            fn is_empty(&self) -> bool {
                self.ptrs.is_empty()
            }
        }

        let can_step_fill = tier.begin_layer(layer)?;
        let host_cache = self.host_expert_cache();
        let out = DeviceBuffer::zeroed(m * hidden)?;
        let peer_dev_opt = tier.peer_device();
        let is_decode = m <= 8;
        let use_cpu_stq = is_decode
            && self.options.cpu_experts
            && kernels_c::c_kernels_enabled()
            && (self.options.stq_cpu_misses
                || std::env::var("LK_STQ_CPU_MISS").as_deref() == Ok("1"));

        let mut ff = 0usize;
        let mut hit_slots: Vec<usize> = Vec::new();
        let mut local_batch = StqGpuBatch::default();
        let mut peer_batch = StqGpuBatch::default();
        let mut cpu_jobs: Vec<(usize, u8, u8, u8, &[(usize, f32)])> = Vec::new();
        let mut cpu_pairs = 0usize;
        let mut deferred_fill: Option<(usize, *const u8, usize)> = None;
        let mut used_dynamic_hc_gpu = false;
        let mut stream_rr = 0usize;

        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let meta = stq_table.get(e).and_then(|x| x.as_ref()).ok_or_else(|| {
                EngineError::Backend(format!(
                    "moe_blob_tier_stq: missing STQ metadata for blk.{layer}.experts.{e}"
                ))
            })?;
            ff = meta.ff;

            if let Some(slot) = tier.lookup_fast(layer, e) {
                hit_slots.push(slot);
                let dev_ptr = tier.ptr(slot);
                if tier.is_peer(slot) && peer_dev_opt.is_some() {
                    peer_batch.push(
                        dev_ptr,
                        false,
                        meta.total_bytes,
                        meta.gu_r,
                        meta.up_r,
                        meta.d_r,
                        members,
                    );
                } else {
                    local_batch.push(
                        dev_ptr,
                        false,
                        meta.total_bytes,
                        meta.gu_r,
                        meta.up_r,
                        meta.d_r,
                        members,
                    );
                }
                continue;
            }

            // Tier-1 VRAM miss -> resolve from Tier-2 static arena, dynamic LRU cache, or mmap blob.
            let mut is_dynamic_hc = false;
            let (src_ptr, src_len, perm_fill): (*const u8, usize, Option<(*const u8, usize)>) =
                if let Some((p, slen)) = host_cache.as_ref().and_then(|hc| hc.static_get(layer, e))
                {
                    let l = slen.min(meta.total_bytes);
                    (p, l, Some((p, l)))
                } else if let Some(hc) = &host_cache {
                    match hc.get_or_load_pinned(layer, e) {
                        Ok((p, l)) => {
                            is_dynamic_hc = true;
                            let perm = meta.blob_ptr.map(|bp| (bp, meta.blob_len));
                            (p, l.min(meta.total_bytes), perm)
                        }
                        Err(_) if meta.blob_ptr.is_some() => {
                            let bp = meta.blob_ptr.unwrap();
                            (bp, meta.blob_len, Some((bp, meta.blob_len)))
                        }
                        Err(err) => return Err(err),
                    }
                } else if let Some(bp) = meta.blob_ptr {
                    (bp, meta.blob_len, Some((bp, meta.blob_len)))
                } else {
                    return Err(EngineError::Backend(format!(
                        "moe_blob_tier_stq: no host blob backing blk.{layer}.experts.{e}"
                    )));
                };

            if is_decode {
                if can_step_fill && deferred_fill.is_none() {
                    if let Some((pp, pl)) = perm_fill {
                        deferred_fill = Some((e, pp, pl));
                    } else {
                        let _ = tier.miss(layer, e, src_ptr, src_len, false, false)?;
                    }
                } else {
                    let _ = tier.miss(layer, e, src_ptr, src_len, false, false)?;
                }
                if use_cpu_stq {
                    cpu_jobs.push((
                        src_ptr as usize,
                        meta.gu_r,
                        meta.up_r,
                        meta.d_r,
                        members.as_slice(),
                    ));
                    cpu_pairs += members.len();
                } else {
                    if is_dynamic_hc {
                        used_dynamic_hc_gpu = true;
                    }
                    self.pcie_decode_experts
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.pcie_decode_pairs
                        .fetch_add(members.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    let to_peer = peer_dev_opt.is_some() && (stream_rr & 1) == 1;
                    stream_rr += 1;
                    if to_peer {
                        peer_batch.push(
                            src_ptr, true, src_len, meta.gu_r, meta.up_r, meta.d_r, members,
                        );
                    } else {
                        local_batch.push(
                            src_ptr, true, src_len, meta.gu_r, meta.up_r, meta.d_r, members,
                        );
                    }
                }
            } else {
                // Prefill (m > 8): NEVER evict hot Tier-1 decode slots! Split 50/50 across GPUs.
                let _ = tier.miss(layer, e, src_ptr, src_len, false, false)?;
                if is_dynamic_hc {
                    used_dynamic_hc_gpu = true;
                }
                let to_peer = peer_dev_opt.is_some() && (stream_rr & 1) == 1;
                stream_rr += 1;
                if to_peer {
                    peer_batch.push(
                        src_ptr, true, src_len, meta.gu_r, meta.up_r, meta.d_r, members,
                    );
                } else {
                    local_batch.push(
                        src_ptr, true, src_len, meta.gu_r, meta.up_r, meta.d_r, members,
                    );
                }
            }
        }

        if ff == 0 {
            if let Some(hc) = &host_cache {
                hc.unpin_all();
            }
            return Ok(self.tensor(vec![m, hidden], out));
        }

        // Batch-pin all Tier-1 hit slots so deferred async fill cannot evict them.
        tier.record_hits_and_pin_batch(&hit_slots);
        let _pin_guard = PinnedTierGuard(tier);

        // 1. Enqueue async D2H of `x` + record route event BEFORE GPU 0 MoE work so CPU can
        //    start immediately after `x` lands without waiting for GPU 0 local hits!
        let mut d2h_guard = if !cpu_jobs.is_empty() {
            let mut g = self.cpu_d2h_pinned.lock().expect("d2h pinned");
            let dst = g.as_f32_slice_mut(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        dst.as_mut_ptr() as *mut c_void,
                        x.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "stq cpu d2h async",
            )?;
            check(
                unsafe { ffi::lk_cuda_route_event_record() },
                "stq cpu route event record",
            )?;
            Some(g)
        } else {
            None
        };

        // 2. Prepare Peer GPU 1 on the main thread BEFORE local_exec queues onto g_stream!
        let peer_launched = if !peer_batch.is_empty() {
            let pdev = peer_dev_opt.expect("peer device");
            check(
                unsafe {
                    ffi::lk_cuda_stq_moe_peer_prep(
                        self.options.device,
                        pdev,
                        x.as_ptr(),
                        m as i32,
                        hidden as i32,
                    )
                },
                "stq peer prep",
            )?;
            Some(pdev)
        } else {
            None
        };

        // 3. Execute GPU 0 & Peer GPU 1 (concurrently via rayon::join on prefill!).
        let main_dev = self.options.device;
        let run_local = || -> Result<()> {
            if local_batch.is_empty() {
                return Ok(());
            }
            check(
                unsafe {
                    ffi::lk_cuda_stq_moe_local_exec(
                        main_dev,
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        m as i32,
                        hidden as i32,
                        ff as i32,
                        limit,
                        local_batch.ptrs.as_ptr() as *const *const c_void,
                        local_batch.is_host.as_ptr(),
                        local_batch.bytes.as_ptr(),
                        local_batch.gu_rates.as_ptr(),
                        local_batch.up_rates.as_ptr(),
                        local_batch.d_rates.as_ptr(),
                        local_batch.exp_first.as_ptr(),
                        local_batch.exp_len.as_ptr(),
                        local_batch.ptrs.len() as i32,
                        local_batch.pair_tokens.as_ptr(),
                        local_batch.pair_weights.as_ptr(),
                        local_batch.pair_tokens.len() as i32,
                    )
                },
                "stq local exec",
            )
        };
        let run_peer = |pdev: i32| -> Result<()> {
            check(
                unsafe {
                    ffi::lk_cuda_stq_moe_peer_exec(
                        main_dev,
                        pdev,
                        m as i32,
                        hidden as i32,
                        ff as i32,
                        limit,
                        peer_batch.ptrs.as_ptr() as *const *const c_void,
                        peer_batch.is_host.as_ptr(),
                        peer_batch.bytes.as_ptr(),
                        peer_batch.gu_rates.as_ptr(),
                        peer_batch.up_rates.as_ptr(),
                        peer_batch.d_rates.as_ptr(),
                        peer_batch.exp_first.as_ptr(),
                        peer_batch.exp_len.as_ptr(),
                        peer_batch.ptrs.len() as i32,
                        peer_batch.pair_tokens.as_ptr(),
                        peer_batch.pair_weights.as_ptr(),
                        peer_batch.pair_tokens.len() as i32,
                    )
                },
                "stq peer exec",
            )
        };

        if let Some(pdev) = peer_launched {
            if !local_batch.is_empty()
                && (!is_decode || local_batch.has_host || peer_batch.has_host)
            {
                let (r_loc, r_peer) = rayon::join(run_local, || run_peer(pdev));
                r_loc?;
                r_peer?;
            } else {
                run_peer(pdev)?;
                run_local()?;
            }
        } else {
            run_local()?;
        }

        // 4. Execute CPU STQ misses across all 44 Xeon cores IN PARALLEL with GPU 0 + GPU 1!
        if let Some(mut d2h_buf) = d2h_guard.take() {
            check(
                unsafe { ffi::lk_cuda_route_event_sync() },
                "stq cpu route event sync",
            )?;
            let t_cpu = std::time::Instant::now();
            let h_x = d2h_buf.as_f32_slice_mut(m * hidden)?;
            let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let cpu_out = h2d_buf.as_f32_slice_mut(m * hidden)?;
            Self::eval_stq_cpu_misses_parallel(&cpu_jobs, h_x, m, hidden, ff, limit, cpu_out);
            drop(d2h_buf);
            let cpu_us = t_cpu.elapsed().as_micros() as u64;
            let d_cpu = DeviceBuffer::alloc(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu.as_mut_ptr() as *mut c_void,
                        cpu_out.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "stq cpu h2d async",
            )?;
            drop(h2d_buf);
            check(
                unsafe {
                    ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                },
                "stq cpu add",
            )?;
            self.cpu_expert_us
                .fetch_add(cpu_us, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_pairs
                .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_layers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        // 5. Join Peer GPU 1 partial sum on GPU 0 stream (non-blocking to host!)
        if let Some(pdev) = peer_launched {
            check(
                unsafe {
                    ffi::lk_peer_moe_join(main_dev, pdev, out.as_mut_ptr(), (m * hidden) as i32)
                },
                "stq peer moe join",
            )?;
        }

        // 6. Queue at most 1 non-blocking background Tier-1 promotion (permanent pointer only).
        if let Some((e, perm_ptr, perm_len)) = deferred_fill {
            if tier
                .miss(layer, e, perm_ptr, perm_len, false, true)?
                .is_some()
            {
                tier.record_step_fill();
            }
        }

        // 7. Unpin Tier-1 and Tier-2 slots (sync stream first if dynamic Tier-2 slots were read by GPU).
        drop(_pin_guard);
        if let Some(hc) = &host_cache {
            if used_dynamic_hc_gpu {
                unsafe { ffi::lk_cuda_stream_synchronize() };
            }
            hc.unpin_all();
        }
        Ok(self.tensor(vec![m, hidden], out))
    }

    /// Multi-quant 3-tier MoE execution (`VRAM Tier 1 -> RAM Tier 2 -> SSD Tier 3`)
    /// for GGUF and `.basalt` v5/v8 experts (`STQ PAIR1`, `MXFP4`, `IQ1`–`IQ4`, `Q4_K`–`Q8_0`, `F32`, ...).
    /// Each Tier-1 VRAM slot holds contiguous `[gate | up | down (+ tail)]` bytes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_blob_tier_generic(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let layer: usize = prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        if let Some(stq_table) = self.get_stq_expert_meta(prefix, by_expert.len(), hidden)? {
            return self.moe_blob_tier_stq(x, by_expert, &stq_table, layer, m, hidden, limit, tier);
        }

        let _ = tier.begin_layer(layer)?;
        let host_cache = self.host_expert_cache();
        let out = DeviceBuffer::zeroed(m * hidden)?;
        let mut assemble_buf: Vec<u8> = Vec::new();
        // On prefill (m > 8), stage non-STQ misses in a 1-slot non-evicting device scratch
        // buffer so large prefills do not evict hot Tier-1 decode experts.
        let mut prefill_stage: Option<DeviceBuffer> = None;

        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let wg_meta = self.weight(&format!("{ep}.gate"))?;
            let wu_meta = self.weight(&format!("{ep}.up"))?;
            let wd_meta = self.weight(&format!("{ep}.down"))?;
            let ff = wg_meta.rows();
            let (g_dtype, g_bytes) = weight_dtype_and_bytes(&wg_meta);
            let (u_dtype, u_bytes) = weight_dtype_and_bytes(&wu_meta);
            let (d_dtype, d_bytes) = weight_dtype_and_bytes(&wd_meta);
            let is_stq = matches!(g_dtype, QuantType::StqPair1(_));
            let total_bytes = if is_stq {
                g_bytes + u_bytes + d_bytes + gguf::stq::stq_pair1_tail_bytes(hidden, ff)
            } else {
                g_bytes + u_bytes + d_bytes
            };
            let scales = self.weight(&format!("{ep}.scales"))?;
            let sc = read_expert_scales(&scales)?;

            // Tier-1 VRAM lookup -> on miss, resolve from Tier-2 RAM cache (or Tier-3 SSD).
            let base_dev = match tier.lookup(layer, e) {
                Some(slot) => {
                    tier.pin(slot);
                    self.stage_slot(tier, slot)?
                }
                None => {
                    let (src_ptr, src_len) = if let Some((p, slen)) =
                        host_cache.as_ref().and_then(|hc| hc.static_get(layer, e))
                    {
                        (p, slen.min(total_bytes))
                    } else if let Some(hc) = &host_cache {
                        hc.get_or_load_pinned(layer, e)?
                    } else if let Ok(blob) = self.weight_blob(&format!("{ep}.blob")) {
                        (blob.as_ptr(), blob.len().min(total_bytes))
                    } else {
                        let (gb, ub, db) = self.host_expert_tri_bytes(&ep)?;
                        assemble_buf.clear();
                        assemble_buf.reserve(total_bytes);
                        assemble_buf.extend_from_slice(&gb);
                        assemble_buf.extend_from_slice(&ub);
                        assemble_buf.extend_from_slice(&db);
                        (assemble_buf.as_ptr(), assemble_buf.len())
                    };
                    if m > 8 {
                        let _ = tier.miss(layer, e, src_ptr, src_len, false, false)?;
                        let stage = match &prefill_stage {
                            Some(b) if b.len * 4 >= src_len => b,
                            _ => {
                                prefill_stage = Some(DeviceBuffer::alloc(
                                    tier.slot_bytes.max(src_len).div_ceil(4),
                                )?);
                                prefill_stage.as_ref().unwrap()
                            }
                        };
                        check(
                            unsafe {
                                ffi::lk_cuda_memcpy_h2d(
                                    stage.as_mut_ptr() as *mut c_void,
                                    src_ptr as *const c_void,
                                    src_len,
                                )
                            },
                            "moe_blob_tier_generic prefill stage",
                        )?;
                        stage.as_ptr() as *const u8
                    } else {
                        let slot = tier
                            .miss(layer, e, src_ptr, src_len, true, false)?
                            .ok_or_else(|| {
                                EngineError::Backend(format!(
                                    "moe_blob_tier_generic: failed to fill slot for {ep}"
                                ))
                            })?;
                        tier.pin(slot);
                        self.stage_slot(tier, slot)?
                    }
                }
            };

            let n = members.len();
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let wts: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let d_w = DeviceBuffer::from_slice(&wts)?;
            let d_t = DeviceBuffer::from_slice_bytemuck(&tidx)?;
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            let d_rows = self.host_input_u32(&rows)?;
            let xe = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_gather_rows(
                        x.as_ptr(),
                        d_rows.as_ptr() as *const i32,
                        xe.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic gather",
            )?;

            let db: Arc<DeviceBuffer> = if let (
                QuantType::StqPair1(gu_n),
                QuantType::StqPair1(up_n),
                QuantType::StqPair1(d_n),
            ) = (g_dtype, u_dtype, d_dtype)
            {
                Arc::new(self.eval_stq_pair1_expert_device(
                    &xe, n, hidden, ff, limit, base_dev, gu_n, up_n, d_n,
                )?)
            } else {
                let gate_ptr = base_dev;
                let up_ptr = unsafe { base_dev.add(g_bytes) };
                let down_ptr = unsafe { base_dev.add(g_bytes + u_bytes) };
                let g = self.matmul_device_ptr(&xe, n, hidden, g_dtype, gate_ptr, ff, profile)?;
                let u = self.matmul_device_ptr(&xe, n, hidden, u_dtype, up_ptr, ff, profile)?;
                let g = if sc[0] != 1.0 {
                    self.scale(&g, sc[0])?
                } else {
                    g
                };
                let u = if sc[1] != 1.0 {
                    self.scale(&u, sc[1])?
                } else {
                    u
                };
                let act = self.silu_mul_clamped(&g, &u, limit)?;
                let act_buf = self.buf(&act)?;
                let d =
                    self.matmul_device_ptr(act_buf, n, ff, d_dtype, down_ptr, hidden, profile)?;
                let d = if sc[2] != 1.0 {
                    self.scale(&d, sc[2])?
                } else {
                    d
                };
                Arc::clone(self.buf(&d)?)
            };
            let weighted = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_mul_rows(
                        db.as_ptr(),
                        d_w.as_ptr(),
                        weighted.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic weights",
            )?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        weighted.as_ptr(),
                        out.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic scatter",
            )?;
            // All kernels reading this slot are enqueued in FIFO order on g_stream;
            // unpin now so wide prefills work even when active experts > tier slots.
            tier.unpin_all();
        }
        tier.unpin_all();
        if let Some(hc) = &host_cache {
            hc.unpin_all();
        }
        Ok(self.tensor(vec![m, hidden], out))
    }

    /// Whether the expert layer under `prefix` uses NVFP4 blobs (Hy4-flash fast path).
    pub(crate) fn is_nvfp4_blob_layer(&self, prefix: &str) -> bool {
        if !self.has_weight(&format!("{prefix}.0.blob")) {
            return false;
        }
        matches!(
            self.weight(&format!("{prefix}.0.gate")),
            Ok(w) if matches!(
                &*w,
                CudaWeight::HostPacked { dtype: QuantType::Nvfp4, .. }
                    | CudaWeight::Packed { dtype: QuantType::Nvfp4, .. }
            )
        )
    }
}

pub(crate) fn weight_dtype_and_bytes(w: &CudaWeight) -> (QuantType, usize) {
    match w {
        CudaWeight::F32 { rows, cols, .. } | CudaWeight::HostF32 { rows, cols, .. } => {
            (QuantType::F32, rows * cols * 4)
        }
        CudaWeight::Packed {
            dtype, rows, cols, ..
        } => {
            let bs = dtype.block_size();
            let bpb = dtype.bytes_per_block().unwrap_or(0);
            (*dtype, rows * (cols / bs) * bpb)
        }
        CudaWeight::HostPacked { dtype, data, .. } => (*dtype, data.len()),
        CudaWeight::PackedQ8R { rows, cols, .. } => (QuantType::Q8_0, rows * (cols / 32) * 34),
        CudaWeight::Bf16 { rows, cols, .. } => (QuantType::Bf16, rows * cols * 2),
    }
}
