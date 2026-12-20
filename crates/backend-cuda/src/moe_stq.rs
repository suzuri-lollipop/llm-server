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

#[derive(Clone, Copy)]
pub(crate) struct PeerShexp {
    pub(crate) gate: *const u8,
    pub(crate) up: *const u8,
    pub(crate) down: *const u8,
    pub(crate) ffn: usize,
    pub(crate) limit: f32,
}
unsafe impl Send for PeerShexp {}
unsafe impl Sync for PeerShexp {}

/// Persistent per-expert scratch reused across MoE layers by CPU STQ miss eval (`DS-3`).
#[derive(Default)]
pub(crate) struct StqCpuJobBuf {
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

#[derive(Default)]
pub(crate) struct StqCpuScratch {
    bufs: Vec<StqCpuJobBuf>,
    xe_scratch: Vec<f32>,
    gu_tasks: Vec<(usize, bool, usize, usize)>,
    down_tasks: Vec<(usize, usize, usize)>,
}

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
    /// directly into `cpu_out [m * hidden]`, reusing `scratch` across layers (`DS-3`).
    #[allow(dead_code, clippy::too_many_arguments, clippy::type_complexity)]
    fn eval_stq_cpu_misses_parallel(
        scratch: &mut StqCpuScratch,
        jobs: &[(usize, u8, u8, u8, &[(usize, f32)])],
        h_x: &[f32],
        m: usize,
        hidden: usize,
        ff: usize,
        limit: f32,
        cpu_out: &mut [f32],
    ) {
        use rayon::prelude::*;
        if scratch.bufs.len() < jobs.len() {
            scratch.bufs.resize_with(jobs.len(), StqCpuJobBuf::default);
        }
        let bufs = &mut scratch.bufs[..jobs.len()];
        let xe_scratch = &mut scratch.xe_scratch;
        for (b, &(blob_addr, gu_r, up_r, d_r, members)) in bufs.iter_mut().zip(jobs.iter()) {
            let me = members.len();
            let g_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, gu_r);
            let u_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, up_r);
            let d_bytes = gguf::stq::stq_pair1_trellis_bytes(hidden, ff, d_r);
            xe_scratch.clear();
            xe_scratch.reserve(me * hidden);
            for &(tok, _) in members {
                xe_scratch.extend_from_slice(&h_x[tok * hidden..(tok + 1) * hidden]);
            }
            b.blob_addr = blob_addr;
            b.g_bytes = g_bytes;
            b.u_bytes = u_bytes;
            b.d_bytes = d_bytes;
            b.gu_r = gu_r;
            b.up_r = up_r;
            b.d_r = d_r;
            b.me = me;
            b.xq_g.resize(me * hidden, 0);
            b.xsc_g.resize(me, 0.0);
            b.xq_u.resize(me * hidden, 0);
            b.xsc_u.resize(me, 0.0);
            b.g_buf.resize(me * ff, 0.0);
            b.u_buf.resize(me * ff, 0.0);
            b.xq_d.resize(me * ff, 0);
            b.xsc_d.resize(me, 0.0);
            b.out_e.resize(me * hidden, 0.0);
            let tail = blob_addr + g_bytes + u_bytes + d_bytes;
            let suh_g = tail as *const u8;
            let suh_u = (tail + 2 * (hidden + ff)) as *const u8;
            unsafe {
                kernels_c::stq_pair1_pre_quant_avx2(
                    suh_g,
                    xe_scratch.as_ptr(),
                    me,
                    hidden,
                    b.xq_g.as_mut_ptr(),
                    b.xsc_g.as_mut_ptr(),
                );
                kernels_c::stq_pair1_pre_quant_avx2(
                    suh_u,
                    xe_scratch.as_ptr(),
                    me,
                    hidden,
                    b.xq_u.as_mut_ptr(),
                    b.xsc_u.as_mut_ptr(),
                );
            }
        }

        // Phase 1: tile-striped parallel Gate + Up across all missed experts
        let chunk_nt = if bufs.len() == 1 { 2usize } else { 4usize };
        let nt_ff = ff / 16;
        scratch.gu_tasks.clear();
        for ji in 0..bufs.len() {
            let mut nt0 = 0;
            while nt0 < nt_ff {
                let nt1 = (nt0 + chunk_nt).min(nt_ff);
                scratch.gu_tasks.push((ji, false, nt0, nt1));
                scratch.gu_tasks.push((ji, true, nt0, nt1));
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
        scratch
            .gu_tasks
            .par_iter()
            .for_each(|&(ji, is_up, nt0, nt1)| {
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

        // Phase 2: Post-Hadamard(g, u) + clamped SwiGLU + Pre-quant(down) (parallel across experts)
        let phase2_one = |b: &mut StqCpuJobBuf| {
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
        };
        if bufs.len() >= 2 {
            bufs.par_iter_mut().for_each(phase2_one);
        } else {
            for b in bufs.iter_mut() {
                phase2_one(b);
            }
        }

        // Phase 3: tile-striped parallel Down across all missed experts
        let nt_h = hidden / 16;
        scratch.down_tasks.clear();
        for ji in 0..bufs.len() {
            let mut nt0 = 0;
            while nt0 < nt_h {
                let nt1 = (nt0 + chunk_nt).min(nt_h);
                scratch.down_tasks.push((ji, nt0, nt1));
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
        scratch.down_tasks.par_iter().for_each(|&(ji, nt0, nt1)| {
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

        // Phase 4: Post-Hadamard(down) (parallel across experts) + weighted accumulation into `cpu_out [m * hidden]`
        let phase4_one = |b: &mut StqCpuJobBuf| {
            let tail = b.blob_addr + b.g_bytes + b.u_bytes + b.d_bytes;
            let svh_d = (tail + 2 * (2 * hidden + 3 * ff)) as *const u8;
            unsafe {
                kernels_c::stq_pair1_post_avx2(svh_d, b.out_e.as_mut_ptr(), b.me, hidden);
            }
        };
        if bufs.len() >= 2 {
            bufs.par_iter_mut().for_each(phase4_one);
        } else {
            for b in bufs.iter_mut() {
                phase4_one(b);
            }
        }
        cpu_out[..m * hidden].fill(0.0);
        for (b, &(_, _, _, _, members)) in bufs.iter().zip(jobs.iter()) {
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
        peer_shexp: Option<PeerShexp>,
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
                host_kind: u8,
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
                self.is_host.push(host_kind);
                if host_kind != 0 {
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

        self.flush_pending_ring_add()?;
        crate::tier::flush_pending_cpu_moe();
        let pre_staged = self
            .pre_staged_cpu_x
            .lock()
            .expect("pre_staged_cpu_x")
            .take();
        let pre_staged_f16 = self
            .pre_staged_f16_x
            .lock()
            .expect("pre_staged_f16_x")
            .take();
        let is_decode = m <= 8;
        if !is_decode && layer <= 1 {
            tier.wait_bg_fill_idle();
        }
        let can_step_fill = tier.begin_layer(layer)?;
        let host_cache = self.host_expert_cache();
        let mut _hc_pin_guard = crate::host_cache::HostCachePinGuard::new(host_cache.as_deref());
        let out = Arc::new(DeviceBuffer::zeroed(m * hidden)?);
        let peer_dev_opt = tier.peer_device();
        let use_cpu_stq = is_decode
            && self.options.cpu_experts
            && kernels_c::c_kernels_enabled()
            && hidden.is_multiple_of(128)
            && std::env::var("LK_STQ_CPU_MISS").as_deref() != Ok("0");

        let mut ff = 0usize;
        let tail_start = m.saturating_sub(128);
        let gen_tail_start = m.saturating_sub(2);
        let mut pin_slots: Vec<usize> = Vec::new();
        let mut touch_slots: Vec<usize> = Vec::new();
        let mut local_batch = StqGpuBatch::default();
        let mut peer_batch = StqGpuBatch::default();
        let mut cpu_jobs: Vec<(usize, u8, u8, u8, &[(usize, f32)])> = Vec::new();
        let mut cpu_pairs = 0usize;
        let mut any_dynamic_hc_on_cpu = false;
        let mut decode_misses: Vec<(*const u8, usize, bool, u8, u8, u8, u8, &[(usize, f32)])> =
            Vec::new();
        let mut prefill_misses: Vec<(*const u8, usize, bool, u8, u8, u8, &[(usize, f32)])> =
            Vec::new();
        let mut local_hit_us = 0.0f32;
        let mut peer_hit_us = 0.0f32;
        let mut best_deferred_fills: Vec<(u32, usize, *const u8, usize)> = Vec::new();
        let mut best_first_touch: Option<(usize, usize, *const u8, usize)> = None;
        let mut used_decode_pcie = false;
        let mut stream_rr = 0usize;
        if is_decode {
            tier.tick_decode_looks_decay();
        } else if layer == 0 && m >= 32 {
            // Halve (rather than wipe) session `looks` on a new prompt so hot `<think>`
            // backbone experts survive across requests (cf. Basalt `session_prompt.cpp`),
            // gated on >= 1,600 decode layer ticks so chunked/short runs don't over-decay.
            tier.maybe_decay_on_new_prompt();
        }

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
                pin_slots.push(slot);
                if is_decode {
                    let decode_look_add =
                        if m == 1 || members.len() >= 2 || members.iter().any(|&(tok, _)| tok <= 2)
                        {
                            1u32
                        } else {
                            0u32
                        };
                    tier.note_look(layer, e, decode_look_add);
                    touch_slots.push(slot);
                } else {
                    if members.iter().any(|&(tok, _)| tok >= tail_start) {
                        touch_slots.push(slot);
                    }
                    if members.iter().any(|&(tok, _)| tok >= gen_tail_start) {
                        tier.note_look(layer, e, 1);
                    }
                }
                let dev_ptr = tier.ptr(slot);
                let hit_cost = if members.len() <= 8 {
                    25.0f32
                } else if is_decode || members.len() <= 256 {
                    110.0f32
                } else {
                    110.0f32 + 0.40 * ((members.len() - 256) as f32)
                };
                if tier.is_peer(slot) && peer_dev_opt.is_some() {
                    peer_hit_us += hit_cost;
                    peer_batch.push(
                        dev_ptr,
                        0,
                        meta.total_bytes,
                        meta.gu_r,
                        meta.up_r,
                        meta.d_r,
                        members,
                    );
                } else {
                    local_hit_us += hit_cost;
                    local_batch.push(
                        dev_ptr,
                        0,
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
                tier.misses
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let decode_look_add =
                    if m == 1 || members.len() >= 2 || members.iter().any(|&(tok, _)| tok <= 2) {
                        1u32
                    } else {
                        0u32
                    };
                let cl = tier.note_look(layer, e, decode_look_add);
                if can_step_fill && decode_look_add > 0 {
                    if let Some((pp, pl)) = perm_fill {
                        if cl >= 2 {
                            best_deferred_fills.push((cl, e, pp, pl));
                        } else if cl == 1
                            && best_first_touch.is_none_or(|(bm, _, _, bl)| {
                                (members.len(), usize::MAX - pl) > (bm, usize::MAX - bl)
                            })
                        {
                            best_first_touch = Some((members.len(), e, pp, pl));
                        }
                    }
                }
                let host_kind = if self.is_host_range_pinned(src_ptr as usize, src_len) {
                    2u8
                } else {
                    1u8
                };
                decode_misses.push((
                    src_ptr,
                    src_len,
                    is_dynamic_hc,
                    host_kind,
                    meta.gu_r,
                    meta.up_r,
                    meta.d_r,
                    members.as_slice(),
                ));
            } else {
                // Prefill (m > 8): NEVER evict hot Tier-1 decode slots or run background
                // FillWorker DMAs during prefill (matches upstream Basalt `session_prompt.cpp`:
                // keeps `.prof`-ranked and `<think>` backbone experts intact for decode token 1).
                // Record a look hint only on the final 2 generation-boundary tokens so repeating
                // boundary experts reach `cl == 2` one decode round earlier.
                if members.iter().any(|&(tok, _)| tok >= gen_tail_start) {
                    tier.note_look(layer, e, 1);
                }
                let _ = tail_start;
                prefill_misses.push((
                    src_ptr,
                    src_len,
                    is_dynamic_hc,
                    meta.gu_r,
                    meta.up_r,
                    meta.d_r,
                    members.as_slice(),
                ));
            }
        }

        // Self-calibrating 3-way decode miss water-filler (CPU + Peer GPU 1 + Local GPU 0):
        // places single-token / largest-byte blobs on CPU and multi-token / smallest-byte
        // pinned blobs on PCIe to minimize `max(T_cpu, T_peer1, T_local0)`.
        if !decode_misses.is_empty() {
            if use_cpu_stq && ff.is_multiple_of(128) {
                decode_misses
                    .sort_unstable_by(|a, b| a.7.len().cmp(&b.7.len()).then_with(|| b.1.cmp(&a.1)));
                let allow_split = !self.no_decode_pcie_split
                    && std::env::var("LK_STQ_DECODE_PCIE_SPLIT").as_deref() != Ok("0");
                let local_fill_pending = tier
                    .fill_worker
                    .local_pending
                    .load(std::sync::atomic::Ordering::Acquire);
                let peer_fill_pending = tier
                    .fill_worker
                    .peer_pending
                    .load(std::sync::atomic::Ordering::Acquire);
                let n_miss = decode_misses.len();
                let max_peer_cap = if allow_split && peer_dev_opt.is_some() {
                    if peer_fill_pending > 0 {
                        if n_miss >= 5 {
                            1usize
                        } else {
                            0usize
                        }
                    } else if n_miss >= 5 {
                        2usize
                    } else if n_miss >= 3 {
                        1usize
                    } else {
                        0usize
                    }
                } else {
                    0usize
                };
                let max_local_cap = if allow_split {
                    if local_fill_pending > 0 {
                        if n_miss >= 7 {
                            1usize
                        } else {
                            0usize
                        }
                    } else if m >= 2 && n_miss >= 7 {
                        2usize
                    } else if n_miss >= 4 {
                        1usize
                    } else {
                        0usize
                    }
                } else {
                    0usize
                };
                let base_us = crate::tier::STQ_DECODE_CPU_BASE_US
                    .load(std::sync::atomic::Ordering::Relaxed)
                    as f32;
                let extra_us = crate::tier::STQ_DECODE_CPU_EXTRA_PAIR_US
                    .load(std::sync::atomic::Ordering::Relaxed)
                    as f32;
                let peer_comp_base = if peer_dev_opt.is_some() {
                    90.0f32
                        + (peer_batch.ptrs.len() as f32) * 28.0
                        + if peer_shexp.is_some() { 130.0 } else { 0.0 }
                } else {
                    f32::INFINITY
                };
                let peer_dma_base = if peer_dev_opt.is_some() {
                    if peer_fill_pending > 0 {
                        950.0f32
                    } else {
                        0.0f32
                    }
                } else {
                    f32::INFINITY
                };
                let local_comp_base = 85.0f32 + (local_batch.ptrs.len() as f32) * 28.0;
                let local_post_us = 65.0f32;
                let local_dma_base = if local_fill_pending > 0 {
                    950.0f32
                } else {
                    0.0f32
                };
                let dma_one_us = |src_len: usize| -> f32 { (src_len as f32) / 11500.0 };
                let hcomp_one_us = |me: usize| -> f32 {
                    if me <= 8 {
                        35.0
                    } else {
                        85.0
                    }
                };
                let peer_fin = |dma: f32, hc: f32, cnt: usize| -> f32 {
                    if cnt == 0 {
                        0.0
                    } else {
                        peer_comp_base.max(dma) + hc + 60.0
                    }
                };
                let local_fin = |dma: f32, hc: f32, cnt: usize| -> f32 {
                    if cnt == 0 {
                        0.0
                    } else {
                        local_comp_base.max(dma) + hc + local_post_us
                    }
                };
                #[allow(clippy::too_many_arguments)]
                let choose_pcie_lane = |eligible_pcie: bool,
                                        src_len: usize,
                                        me: usize,
                                        p_cnt: usize,
                                        p_dma: f32,
                                        p_hc: f32,
                                        l_cnt: usize,
                                        l_dma: f32,
                                        l_hc: f32|
                 -> Option<(bool, f32, f32)> {
                    if !eligible_pcie {
                        return None;
                    }
                    let d_one = dma_one_us(src_len);
                    let hc_one = hcomp_one_us(me);
                    let can_peer = p_cnt < max_peer_cap;
                    let can_local = l_cnt < max_local_cap;
                    let next_p = peer_fin(p_dma + d_one, p_hc + hc_one, p_cnt + 1);
                    let next_l = local_fin(l_dma + d_one, l_hc + hc_one, l_cnt + 1);
                    if can_peer && (!can_local || next_p <= next_l) {
                        Some((true, d_one, hc_one))
                    } else if can_local {
                        Some((false, d_one, hc_one))
                    } else {
                        None
                    }
                };
                // Keep at least 1 miss on CPU so `update_stq_decode_cpu_ema` stays live and small batches avoid PCIe latency.
                let max_k_pcie = n_miss.saturating_sub(1).min(max_peer_cap + max_local_cap);
                let mut best_k = 0usize;
                let mut best_makespan = f32::INFINITY;
                for k_pcie in 0..=max_k_pcie {
                    let mut cpu_cnt = 0usize;
                    let mut cpu_extra = 0usize;
                    let mut p_cnt = 0usize;
                    let mut l_cnt = 0usize;
                    let mut p_dma = peer_dma_base;
                    let mut p_hc = 0.0f32;
                    let mut l_dma = local_dma_base;
                    let mut l_hc = 0.0f32;
                    let split_idx = n_miss - k_pcie;
                    for (idx, item) in decode_misses.iter().enumerate() {
                        let me = item.7.len();
                        let eligible_pcie = idx >= split_idx && !item.2 && item.3 == 2;
                        if let Some((to_peer, d_one, hc_one)) = choose_pcie_lane(
                            eligible_pcie,
                            item.1,
                            me,
                            p_cnt,
                            p_dma,
                            p_hc,
                            l_cnt,
                            l_dma,
                            l_hc,
                        ) {
                            if to_peer {
                                p_dma += d_one;
                                p_hc += hc_one;
                                p_cnt += 1;
                            } else {
                                l_dma += d_one;
                                l_hc += hc_one;
                                l_cnt += 1;
                            }
                            continue;
                        }
                        cpu_cnt += 1;
                        cpu_extra += me.saturating_sub(1);
                    }
                    let c_us = if cpu_cnt == 0 {
                        0.0f32
                    } else {
                        (cpu_cnt as f32) * base_us + (cpu_extra as f32) * extra_us
                    };
                    let makespan = c_us
                        .max(peer_fin(p_dma, p_hc, p_cnt))
                        .max(local_fin(l_dma, l_hc, l_cnt));
                    if k_pcie == 0 || makespan + 90.0 < best_makespan {
                        best_makespan = makespan;
                        best_k = k_pcie;
                    }
                }
                let split_idx = n_miss - best_k;
                let mut p_cnt = 0usize;
                let mut l_cnt = 0usize;
                let mut p_dma = peer_dma_base;
                let mut p_hc = 0.0f32;
                let mut l_dma = local_dma_base;
                let mut l_hc = 0.0f32;
                for (idx, (src_ptr, src_len, is_dynamic_hc, host_kind, gu_r, up_r, d_r, members)) in
                    decode_misses.into_iter().enumerate()
                {
                    let me = members.len();
                    let eligible_pcie = idx >= split_idx && !is_dynamic_hc && host_kind == 2;
                    if let Some((to_peer, d_one, hc_one)) = choose_pcie_lane(
                        eligible_pcie,
                        src_len,
                        me,
                        p_cnt,
                        p_dma,
                        p_hc,
                        l_cnt,
                        l_dma,
                        l_hc,
                    ) {
                        used_decode_pcie = true;
                        self.pcie_decode_experts
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.pcie_decode_pairs
                            .fetch_add(me as u64, std::sync::atomic::Ordering::Relaxed);
                        if to_peer {
                            p_dma += d_one;
                            p_hc += hc_one;
                            p_cnt += 1;
                            peer_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                        } else {
                            l_dma += d_one;
                            l_hc += hc_one;
                            l_cnt += 1;
                            local_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                        }
                        continue;
                    }
                    if is_dynamic_hc {
                        any_dynamic_hc_on_cpu = true;
                        _hc_pin_guard.mark_cpu_pin();
                    }
                    cpu_jobs.push((src_ptr as usize, gu_r, up_r, d_r, members));
                    cpu_pairs += me;
                }
            } else {
                for (src_ptr, src_len, is_dynamic_hc, host_kind, gu_r, up_r, d_r, members) in
                    decode_misses
                {
                    if is_dynamic_hc {
                        _hc_pin_guard.mark_gpu_dma();
                    }
                    used_decode_pcie = true;
                    self.pcie_decode_experts
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.pcie_decode_pairs
                        .fetch_add(members.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    let to_peer = peer_dev_opt.is_some() && (stream_rr & 1) == 1;
                    stream_rr += 1;
                    if to_peer {
                        peer_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                    } else {
                        local_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                    }
                }
            }
        }

        // Self-calibrating byte-accurate 3-way prefill split (`GPU0 TC` + `GPU1 TC` +
        // `40-core Xeon AVX2 STQ`): places lightest-`me`, largest-byte blobs on CPU while
        // minimizing `max(T_cpu, T_gpu0, T_gpu1)`.
        static PREFILL_CPU_BASE_US: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(380);
        static PREFILL_CPU_PAIR_SMALL_US: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(22);
        static PREFILL_CPU_PAIR_LARGE_US: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(7);
        let mut prefill_pred_cpu_us = 0.0f32;
        if !prefill_misses.is_empty() {
            let allow_prefill_cpu = self.options.cpu_experts
                && kernels_c::c_kernels_enabled()
                && hidden.is_multiple_of(128)
                && ff.is_multiple_of(128)
                && prefill_misses.len() >= 4
                && std::env::var_os("LK_NO_PREFILL_CPU_STQ").is_none();
            if allow_prefill_cpu {
                prefill_misses
                    .sort_unstable_by(|a, b| a.6.len().cmp(&b.6.len()).then_with(|| b.1.cmp(&a.1)));
            }
            let base_us = PREFILL_CPU_BASE_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
            let pair_small_us =
                PREFILL_CPU_PAIR_SMALL_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
            let pair_large_us =
                PREFILL_CPU_PAIR_LARGE_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
            let n_links = if peer_dev_opt.is_some() {
                2.0f32
            } else {
                1.0f32
            };
            let bw_bp_us = if self.pinned_host_bytes() > 0 {
                12300.0f32
            } else {
                10200.0f32
            };
            let est_gpu_miss = |src_len: usize, me: usize| -> f32 {
                (src_len as f32) / bw_bp_us
                    + if me <= 8 {
                        45.0f32
                    } else {
                        115.0f32 + 0.04 * (me as f32) + 0.40 * (me.saturating_sub(256) as f32)
                    }
            };
            let mut local_est_us = local_hit_us;
            let peer_xfer_shexp_us = if peer_dev_opt.is_some() {
                let elem_bytes = if m > 64 && !self.no_pcie_fp16 { 2 } else { 4 };
                let xfer_bytes = (m * hidden * elem_bytes) as f32;
                180.0
                    + xfer_bytes / 12400.0
                    + xfer_bytes / 11000.0
                    + if peer_shexp.is_some() {
                        180.0 + 0.26 * (m as f32)
                    } else {
                        0.0
                    }
            } else {
                0.0
            };
            let mut peer_est_us = peer_hit_us + peer_xfer_shexp_us;
            let mut rem_gpu_us: f32 = prefill_misses
                .iter()
                .map(|x| est_gpu_miss(x.1, x.6.len()))
                .sum();
            let mut cpu_us_est = 0.0f32;
            let mut cpu_taken = 0usize;
            for (src_ptr, src_len, is_dynamic_hc, gu_r, up_r, d_r, members) in prefill_misses {
                let me = members.len();
                let est_one = base_us
                    + pair_small_us * (me.min(4) as f32)
                    + pair_large_us * (me.saturating_sub(4) as f32);
                let est_gpu_i = est_gpu_miss(src_len, me);
                let gpu_after_take = ((local_hit_us + peer_hit_us + rem_gpu_us - est_gpu_i)
                    / n_links)
                    .max(local_hit_us.max(peer_hit_us));
                if allow_prefill_cpu
                    && !is_dynamic_hc
                    && cpu_taken < 192
                    && me <= 256
                    && cpu_us_est + est_one <= gpu_after_take * 0.95
                {
                    cpu_jobs.push((src_ptr as usize, gu_r, up_r, d_r, members));
                    cpu_pairs += me;
                    cpu_taken += 1;
                    cpu_us_est += est_one;
                    rem_gpu_us = (rem_gpu_us - est_gpu_i).max(0.0);
                } else {
                    if is_dynamic_hc {
                        _hc_pin_guard.mark_gpu_dma();
                    }
                    let host_kind = if self.is_host_range_pinned(src_ptr as usize, src_len) {
                        2u8
                    } else {
                        1u8
                    };
                    let to_peer = peer_dev_opt.is_some() && peer_est_us < local_est_us;
                    if to_peer {
                        peer_est_us += est_gpu_i;
                        peer_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                    } else {
                        local_est_us += est_gpu_i;
                        local_batch.push(src_ptr, host_kind, src_len, gu_r, up_r, d_r, members);
                    }
                }
            }
            prefill_pred_cpu_us = cpu_us_est;
        }

        if ff == 0 && peer_shexp.is_none() {
            return Ok(self.tensor_arc(vec![m, hidden], out));
        }

        // Batch-pin all Tier-1 hit slots so deferred async fill cannot evict them.
        tier.pin_only_and_count_hits(&pin_slots, &touch_slots);
        let _pin_guard = PinnedTierGuard(tier);

        // 1. Copy `x` to pinned host RAM (FP16 for `m > 64` prefill!) and immediately dispatch
        //    the persistent NUMA-pinned `NumaExpertPool` + Peer GPU 1 prep sharing one DMA.
        let use_pcie_fp16 = m > 64 && !self.no_pcie_fp16;
        let need_peer = peer_dev_opt.is_some() && (!peer_batch.is_empty() || peer_shexp.is_some());
        let main_dev = self.options.device;
        let mut d2h_guard = None;
        let mut xf16_sync_guard = None;
        let mut out_f16_sync_guard = None;
        let mut pipelined_cpu: Option<(crate::cpu_pool::CpuJobHandle<'static>, i32, u32)> = None;
        let mut sync_cpu: Option<crate::cpu_pool::CpuJobHandle<'static>> = None;
        let mut sync_cpu_is_f16 = false;
        let mut peer_launched: Option<i32> = None;
        let mut peer_ring: Option<(i32, i32, u32)> = None;

        if use_pcie_fp16 && (!cpu_jobs.is_empty() || need_peer) {
            let n_elems = m * hidden;
            let need_words = n_elems.div_ceil(2);
            let already_f16 = pre_staged_f16 == Some((x.as_ptr() as usize, n_elems));
            let mut d_xf16_guard = self.stq_x_f16_dev.lock().expect("stq_x_f16_dev");
            if d_xf16_guard.as_ref().is_none_or(|b| b.len < need_words) {
                *d_xf16_guard = Some(DeviceBuffer::alloc(
                    need_words + (need_words >> 2).min(4 << 20),
                )?);
            }
            let d_x_fp16 = d_xf16_guard.as_ref().unwrap();
            if !already_f16 {
                check(
                    unsafe {
                        ffi::lk_f32_to_fp16(
                            x.as_ptr(),
                            d_x_fp16.as_mut_ptr() as *mut c_void,
                            n_elems as i32,
                        )
                    },
                    "stq x f32_to_fp16",
                )?;
            }
            if !cpu_jobs.is_empty() {
                let mut xf16_guard = self.stq_x_f16_pinned.lock().expect("stq_x_f16_pinned");
                let xf16_dst = xf16_guard.as_u16_slice_mut(n_elems)?;
                if !already_f16 {
                    check(
                        unsafe {
                            ffi::lk_cuda_d2h_async(
                                xf16_dst.as_mut_ptr() as *mut c_void,
                                d_x_fp16.as_ptr() as *const c_void,
                                n_elems * 2,
                            )
                        },
                        "stq cpu x fp16 d2h async",
                    )?;
                    check(
                        unsafe { ffi::lk_cuda_route_event_record() },
                        "stq cpu route event record",
                    )?;
                    check(
                        unsafe { ffi::lk_cuda_route_event_sync() },
                        "stq cpu route event sync",
                    )?;
                }
                if need_peer {
                    let pdev = peer_dev_opt.expect("peer device");
                    check(
                        unsafe {
                            ffi::lk_peer_moe_tc_prefill_prep_f16(
                                main_dev,
                                pdev,
                                d_x_fp16.as_ptr() as *const c_void,
                                xf16_dst.as_ptr() as *const c_void,
                                m as i32,
                                hidden as i32,
                                1,
                                1,
                            )
                        },
                        "stq peer prep f16 (shared host)",
                    )?;
                    peer_launched = Some(pdev);
                }
                let mut out_f16 = self.stq_out_f16_pinned.lock().expect("stq_out_f16_pinned");
                let dst_f16 = out_f16.as_u16_slice_mut(n_elems)?;
                let handle = unsafe {
                    crate::cpu_pool::NumaExpertPool::global().dispatch_stq_f16_into(
                        xf16_dst,
                        cpu_jobs.iter().copied(),
                        m,
                        hidden,
                        ff,
                        limit,
                        dst_f16.as_mut_ptr(),
                    )
                };
                xf16_sync_guard = Some(xf16_guard);
                out_f16_sync_guard = Some(out_f16);
                sync_cpu = Some(handle);
                sync_cpu_is_f16 = true;
            } else if need_peer {
                let pdev = peer_dev_opt.expect("peer device");
                let h_opt = if already_f16 && self.options.cpu_experts {
                    let g = self.stq_x_f16_pinned.lock().expect("stq_x_f16_pinned");
                    if g.cap() >= n_elems * 2 {
                        g.ptr as *const c_void
                    } else {
                        std::ptr::null()
                    }
                } else {
                    std::ptr::null()
                };
                check(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep_f16(
                            main_dev,
                            pdev,
                            d_x_fp16.as_ptr() as *const c_void,
                            h_opt,
                            m as i32,
                            hidden as i32,
                            1,
                            1,
                        )
                    },
                    "stq peer prep f16",
                )?;
                peer_launched = Some(pdev);
            }
            drop(d_xf16_guard);
        } else {
            let mut h_x_for_peer: *const f32 = std::ptr::null();
            if !cpu_jobs.is_empty() {
                let already_staged = pre_staged == Some((x.as_ptr() as usize, m * hidden));
                let mut g = self.cpu_d2h_pinned.lock().expect("d2h pinned");
                if !already_staged {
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
                    if m <= 64 && !self.no_hy4_doorbell {
                        let mut route_seq = 0u32;
                        check(
                            unsafe { ffi::lk_cuda_route_doorbell_record(&mut route_seq) },
                            "stq cpu route doorbell record",
                        )?;
                        check(
                            unsafe { ffi::lk_cuda_route_doorbell_wait(route_seq) },
                            "stq cpu route doorbell wait",
                        )?;
                    } else {
                        check(
                            unsafe { ffi::lk_cuda_route_event_record() },
                            "stq cpu route event record",
                        )?;
                        check(
                            unsafe { ffi::lk_cuda_route_event_sync() },
                            "stq cpu route event sync",
                        )?;
                    }
                }
                let h_x = g.as_f32_slice_mut(m * hidden)?;
                h_x_for_peer = h_x.as_ptr();
                let want_pipe = !self.no_cpu_pipeline
                    && self.graph.mode() == crate::graph::Mode::Idle
                    && m <= 64
                    && !any_dynamic_hc_on_cpu;
                let mut ring_slot = 0i32;
                let mut h_out: *mut f32 = std::ptr::null_mut();
                let mut h_flag: *mut u32 = std::ptr::null_mut();
                let mut ring_seq = 0u32;
                let pipe_ok = want_pipe
                    && unsafe {
                        ffi::lk_cpu_moe_ring_acquire(
                            (m * hidden) as i32,
                            &mut ring_slot,
                            &mut h_out,
                            &mut h_flag,
                            &mut ring_seq,
                        ) == 0
                    };
                if pipe_ok {
                    let handle = unsafe {
                        crate::cpu_pool::NumaExpertPool::global().dispatch_stq_into(
                            h_x,
                            cpu_jobs.iter().copied(),
                            m,
                            hidden,
                            ff,
                            limit,
                            Some(h_out),
                            Some((h_flag, ring_seq)),
                        )
                    };
                    drop(g);
                    pipelined_cpu = Some((handle, ring_slot, ring_seq));
                } else {
                    let handle = unsafe {
                        crate::cpu_pool::NumaExpertPool::global().dispatch_stq_into(
                            h_x,
                            cpu_jobs.iter().copied(),
                            m,
                            hidden,
                            ff,
                            limit,
                            None,
                            None,
                        )
                    };
                    d2h_guard = Some(g);
                    sync_cpu = Some(handle);
                }
            } else if pre_staged == Some((x.as_ptr() as usize, m * hidden)) {
                let g = self.cpu_d2h_pinned.lock().expect("d2h pinned");
                if g.cap() >= m * hidden * 4 {
                    h_x_for_peer = g.ptr as *const f32;
                }
            }
            if need_peer {
                let pdev = peer_dev_opt.expect("peer device");
                let mut p_slot = 0i32;
                let mut p_seq = 0u32;
                let ring_ok = is_decode
                    && !h_x_for_peer.is_null()
                    && self.graph.mode() == crate::graph::Mode::Idle
                    && unsafe {
                        ffi::lk_peer_decode_ring_acquire(
                            main_dev,
                            pdev,
                            h_x_for_peer,
                            (m * hidden) as i32,
                            &mut p_slot,
                            &mut p_seq,
                        ) == 0
                    };
                if ring_ok {
                    peer_ring = Some((pdev, p_slot, p_seq));
                    peer_launched = Some(pdev);
                } else {
                    check(
                        unsafe {
                            ffi::lk_peer_moe_tc_prefill_prep(
                                main_dev,
                                pdev,
                                x.as_ptr(),
                                h_x_for_peer,
                                m as i32,
                                hidden as i32,
                                1,
                            )
                        },
                        "stq peer prep",
                    )?;
                    peer_launched = Some(pdev);
                }
            }
        }

        // 3. Execute GPU 0 & Peer GPU 1 (concurrently via rayon::join on prefill!).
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
        let (sg_addr, su_addr, sd_addr, shexp_ffn, shexp_limit) = match peer_shexp {
            Some(ps) => (
                ps.gate as usize,
                ps.up as usize,
                ps.down as usize,
                ps.ffn as i32,
                ps.limit,
            ),
            None => (0usize, 0usize, 0usize, 0i32, 0.0f32),
        };
        let run_peer = |pdev: i32| -> Result<()> {
            let n_exp = peer_batch.ptrs.len() as i32;
            let (ptrs, ih, by, gr, ur, dr, ef, el, pt, pw, np) = if n_exp > 0 {
                (
                    peer_batch.ptrs.as_ptr() as *const *const c_void,
                    peer_batch.is_host.as_ptr(),
                    peer_batch.bytes.as_ptr(),
                    peer_batch.gu_rates.as_ptr(),
                    peer_batch.up_rates.as_ptr(),
                    peer_batch.d_rates.as_ptr(),
                    peer_batch.exp_first.as_ptr(),
                    peer_batch.exp_len.as_ptr(),
                    peer_batch.pair_tokens.as_ptr(),
                    peer_batch.pair_weights.as_ptr(),
                    peer_batch.pair_tokens.len() as i32,
                )
            } else {
                (
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                )
            };
            let rc = if let Some((_, r_slot, r_seq)) = peer_ring {
                unsafe {
                    ffi::lk_cuda_stq_moe_peer_decode_ring_exec(
                        main_dev,
                        pdev,
                        r_slot,
                        r_seq,
                        m as i32,
                        hidden as i32,
                        ff as i32,
                        limit,
                        ptrs,
                        ih,
                        by,
                        gr,
                        ur,
                        dr,
                        ef,
                        el,
                        n_exp,
                        pt,
                        pw,
                        np,
                        sg_addr as *const u8,
                        su_addr as *const u8,
                        sd_addr as *const u8,
                        shexp_ffn,
                        shexp_limit,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_cuda_stq_moe_peer_exec_ex(
                        main_dev,
                        pdev,
                        m as i32,
                        hidden as i32,
                        ff as i32,
                        limit,
                        i32::from(use_pcie_fp16),
                        ptrs,
                        ih,
                        by,
                        gr,
                        ur,
                        dr,
                        ef,
                        el,
                        n_exp,
                        pt,
                        pw,
                        np,
                        sg_addr as *const u8,
                        su_addr as *const u8,
                        sd_addr as *const u8,
                        shexp_ffn,
                        shexp_limit,
                    )
                }
            };
            check(rc, "stq peer exec")
        };

        // 3. Execute GPU 0 & Peer GPU 1 concurrently using a persistent 1-thread peer launcher
        //    (avoids waking the 88-thread global Rayon pool and preempting pinned CPU workers).
        if let Some(pdev) = peer_launched {
            if !local_batch.is_empty()
                && (!is_decode
                    || peer_ring.is_some()
                    || local_batch.has_host
                    || peer_batch.has_host)
            {
                struct StqPeerExecTask {
                    main_dev: i32,
                    peer_dev: i32,
                    ring_slot: i32,
                    ring_seq: u32,
                    m: i32,
                    hidden: i32,
                    ff: i32,
                    limit: f32,
                    use_f16_io: i32,
                    ptrs: usize,
                    is_host: usize,
                    bytes: usize,
                    gu_rates: usize,
                    up_rates: usize,
                    d_rates: usize,
                    exp_first: usize,
                    exp_len: usize,
                    n_experts: i32,
                    pair_tokens: usize,
                    pair_weights: usize,
                    n_pairs: i32,
                    sg: usize,
                    su: usize,
                    sd: usize,
                    shexp_ffn: i32,
                    shexp_limit: f32,
                }
                struct PeerExecMailbox {
                    task: std::cell::UnsafeCell<Option<StqPeerExecTask>>,
                    rc: std::sync::atomic::AtomicI32,
                    req_seq: std::sync::atomic::AtomicU64,
                    done_seq: std::sync::atomic::AtomicU64,
                    parked: std::sync::atomic::AtomicBool,
                    wake_mu: std::sync::Mutex<()>,
                    wake_cv: std::sync::Condvar,
                }
                unsafe impl Sync for PeerExecMailbox {}
                struct StqPeerExecWorker {
                    submit_mu: std::sync::Mutex<u64>,
                    mailbox: Arc<PeerExecMailbox>,
                }
                static PEER_EXEC: std::sync::OnceLock<StqPeerExecWorker> =
                    std::sync::OnceLock::new();
                let worker = PEER_EXEC.get_or_init(|| {
                    let mailbox = Arc::new(PeerExecMailbox {
                        task: std::cell::UnsafeCell::new(None),
                        rc: std::sync::atomic::AtomicI32::new(0),
                        req_seq: std::sync::atomic::AtomicU64::new(0),
                        done_seq: std::sync::atomic::AtomicU64::new(0),
                        parked: std::sync::atomic::AtomicBool::new(false),
                        wake_mu: std::sync::Mutex::new(()),
                        wake_cv: std::sync::Condvar::new(),
                    });
                    let mb_w = Arc::clone(&mailbox);
                    std::thread::Builder::new()
                        .name("lk-stq-peer-exec".into())
                        .spawn(move || {
                            // Dedicated reserved core on the opposite NUMA socket (zero collision
                            // with `FillWorker` lane 0/1 or `NumaExpertPool` workers).
                            crate::tier::pin_fill_worker_cpu(2);
                            let mut last_peer_dev = -1i32;
                            let mut seen = 0u64;
                            loop {
                                let spin_t0 = std::time::Instant::now();
                                let mut sp = 0u32;
                                let mut seq =
                                    mb_w.req_seq.load(std::sync::atomic::Ordering::Acquire);
                                while seq == seen {
                                    sp = sp.wrapping_add(1);
                                    if (sp & 255) == 0
                                        && spin_t0.elapsed()
                                            >= std::time::Duration::from_micros(3_000)
                                    {
                                        let mut g = mb_w.wake_mu.lock().expect("peer exec wake");
                                        mb_w.parked
                                            .store(true, std::sync::atomic::Ordering::SeqCst);
                                        while mb_w.req_seq.load(std::sync::atomic::Ordering::SeqCst)
                                            == seen
                                        {
                                            g = mb_w.wake_cv.wait(g).expect("peer exec wait");
                                        }
                                        mb_w.parked
                                            .store(false, std::sync::atomic::Ordering::SeqCst);
                                        seq =
                                            mb_w.req_seq.load(std::sync::atomic::Ordering::Acquire);
                                        break;
                                    }
                                    std::hint::spin_loop();
                                    seq = mb_w.req_seq.load(std::sync::atomic::Ordering::Acquire);
                                }
                                let Some(t) = (unsafe { (*mb_w.task.get()).take() }) else {
                                    seen = seq;
                                    continue;
                                };
                                if last_peer_dev != t.peer_dev {
                                    unsafe {
                                        let _ = ffi::lk_cuda_set_device(t.peer_dev);
                                    }
                                    last_peer_dev = t.peer_dev;
                                }
                                let rc = if t.ring_slot >= 0 {
                                    unsafe {
                                        ffi::lk_cuda_stq_moe_peer_decode_ring_exec(
                                            t.main_dev,
                                            t.peer_dev,
                                            t.ring_slot,
                                            t.ring_seq,
                                            t.m,
                                            t.hidden,
                                            t.ff,
                                            t.limit,
                                            t.ptrs as *const *const c_void,
                                            t.is_host as *const u8,
                                            t.bytes as *const usize,
                                            t.gu_rates as *const i32,
                                            t.up_rates as *const i32,
                                            t.d_rates as *const i32,
                                            t.exp_first as *const i32,
                                            t.exp_len as *const i32,
                                            t.n_experts,
                                            t.pair_tokens as *const i32,
                                            t.pair_weights as *const f32,
                                            t.n_pairs,
                                            t.sg as *const u8,
                                            t.su as *const u8,
                                            t.sd as *const u8,
                                            t.shexp_ffn,
                                            t.shexp_limit,
                                        )
                                    }
                                } else {
                                    unsafe {
                                        ffi::lk_cuda_stq_moe_peer_exec_ex(
                                            t.main_dev,
                                            t.peer_dev,
                                            t.m,
                                            t.hidden,
                                            t.ff,
                                            t.limit,
                                            t.use_f16_io,
                                            t.ptrs as *const *const c_void,
                                            t.is_host as *const u8,
                                            t.bytes as *const usize,
                                            t.gu_rates as *const i32,
                                            t.up_rates as *const i32,
                                            t.d_rates as *const i32,
                                            t.exp_first as *const i32,
                                            t.exp_len as *const i32,
                                            t.n_experts,
                                            t.pair_tokens as *const i32,
                                            t.pair_weights as *const f32,
                                            t.n_pairs,
                                            t.sg as *const u8,
                                            t.su as *const u8,
                                            t.sd as *const u8,
                                            t.shexp_ffn,
                                            t.shexp_limit,
                                        )
                                    }
                                };
                                mb_w.rc.store(rc, std::sync::atomic::Ordering::Release);
                                mb_w.done_seq
                                    .store(seq, std::sync::atomic::Ordering::Release);
                                seen = seq;
                            }
                        })
                        .expect("spawn lk-stq-peer-exec");
                    StqPeerExecWorker {
                        submit_mu: std::sync::Mutex::new(0),
                        mailbox,
                    }
                });
                let (ring_slot, ring_seq) = match peer_ring {
                    Some((_, s, q)) => (s, q),
                    None => (-1, 0),
                };
                let n_exp = peer_batch.ptrs.len() as i32;
                let task = if n_exp > 0 {
                    StqPeerExecTask {
                        main_dev,
                        peer_dev: pdev,
                        ring_slot,
                        ring_seq,
                        m: m as i32,
                        hidden: hidden as i32,
                        ff: ff as i32,
                        limit,
                        use_f16_io: i32::from(use_pcie_fp16),
                        ptrs: peer_batch.ptrs.as_ptr() as usize,
                        is_host: peer_batch.is_host.as_ptr() as usize,
                        bytes: peer_batch.bytes.as_ptr() as usize,
                        gu_rates: peer_batch.gu_rates.as_ptr() as usize,
                        up_rates: peer_batch.up_rates.as_ptr() as usize,
                        d_rates: peer_batch.d_rates.as_ptr() as usize,
                        exp_first: peer_batch.exp_first.as_ptr() as usize,
                        exp_len: peer_batch.exp_len.as_ptr() as usize,
                        n_experts: n_exp,
                        pair_tokens: peer_batch.pair_tokens.as_ptr() as usize,
                        pair_weights: peer_batch.pair_weights.as_ptr() as usize,
                        n_pairs: peer_batch.pair_tokens.len() as i32,
                        sg: sg_addr,
                        su: su_addr,
                        sd: sd_addr,
                        shexp_ffn,
                        shexp_limit,
                    }
                } else {
                    StqPeerExecTask {
                        main_dev,
                        peer_dev: pdev,
                        ring_slot,
                        ring_seq,
                        m: m as i32,
                        hidden: hidden as i32,
                        ff: ff as i32,
                        limit,
                        use_f16_io: i32::from(use_pcie_fp16),
                        ptrs: 0,
                        is_host: 0,
                        bytes: 0,
                        gu_rates: 0,
                        up_rates: 0,
                        d_rates: 0,
                        exp_first: 0,
                        exp_len: 0,
                        n_experts: 0,
                        pair_tokens: 0,
                        pair_weights: 0,
                        n_pairs: 0,
                        sg: sg_addr,
                        su: su_addr,
                        sd: sd_addr,
                        shexp_ffn,
                        shexp_limit,
                    }
                };
                let mut seq_guard = worker.submit_mu.lock().expect("peer exec submit");
                let seq = *seq_guard + 1;
                *seq_guard = seq;
                let mb = &worker.mailbox;
                unsafe {
                    *mb.task.get() = Some(task);
                }
                mb.req_seq.store(seq, std::sync::atomic::Ordering::SeqCst);
                if mb.parked.load(std::sync::atomic::Ordering::SeqCst) {
                    let _g = mb.wake_mu.lock().expect("peer exec wake notify");
                    mb.wake_cv.notify_one();
                }
                let r_loc = run_local();
                while mb.done_seq.load(std::sync::atomic::Ordering::Acquire) != seq {
                    std::hint::spin_loop();
                }
                let peer_rc = mb.rc.load(std::sync::atomic::Ordering::Acquire);
                drop(seq_guard);
                r_loc?;
                check(peer_rc, "stq peer exec")?;
            } else {
                run_peer(pdev)?;
                run_local()?;
            }
        } else {
            run_local()?;
        }

        // 4. Join Peer GPU 1 partial sum on GPU 0 stream (deferred on decode so GPU 0
        //    overlaps `hc_ffn_fn` + 20-iter Sinkhorn with Peer GPU 1 & CPU!).
        if let Some(pdev) = peer_launched {
            if let Some((rpdev, p_slot, p_seq)) = peer_ring {
                let mut g = self.pending_peer_join.lock().expect("pending_peer_join");
                *g = Some(crate::PendingPeerJoin::MappedRing {
                    pdev: rpdev,
                    slot: p_slot,
                    seq: p_seq,
                    out: Arc::clone(&out),
                    n_elems: (m * hidden) as i32,
                });
                self.has_pending_peer_join
                    .store(true, std::sync::atomic::Ordering::Release);
            } else if is_decode {
                let mut g = self.pending_peer_join.lock().expect("pending_peer_join");
                *g = Some(crate::PendingPeerJoin::Event {
                    pdev,
                    fp16: use_pcie_fp16,
                    out: Arc::clone(&out),
                    n_elems: (m * hidden) as i32,
                });
                self.has_pending_peer_join
                    .store(true, std::sync::atomic::Ordering::Release);
            } else {
                let rc = if use_pcie_fp16 {
                    unsafe {
                        ffi::lk_peer_moe_join_f16(
                            main_dev,
                            pdev,
                            out.as_mut_ptr(),
                            (m * hidden) as i32,
                        )
                    }
                } else {
                    unsafe {
                        ffi::lk_peer_moe_join(main_dev, pdev, out.as_mut_ptr(), (m * hidden) as i32)
                    }
                };
                check(rc, "stq peer moe join")?;
            }
        }

        // 5. Defer zero-copy GPU doorbell wait + add so GPU0 executes the Shared Expert
        //    concurrently with the 42-core CPU pool; `self.buf(&moe)` flushes before consumption.
        if let Some((handle, ring_slot, ring_seq)) = pipelined_cpu {
            {
                let mut g = self.pending_ring_add.lock().expect("pending_ring_add");
                *g = Some((ring_slot, ring_seq, Arc::clone(&out), (m * hidden) as i32));
                self.has_pending_ring_add
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            *crate::tier::PENDING_CPU_MOE
                .lock()
                .expect("pending cpu moe") = Some(crate::tier::PendingCpuMoe {
                handle,
                is_decode,
                cpu_experts: cpu_jobs.len(),
                cpu_pairs,
                cpu_expert_us: Arc::clone(&self.cpu_expert_us),
                cpu_expert_pairs: Arc::clone(&self.cpu_expert_pairs),
                cpu_expert_layers: Arc::clone(&self.cpu_expert_layers),
                decode_split: None,
                stq_decode_calib: if is_decode {
                    Some((cpu_jobs.len(), cpu_pairs.saturating_sub(cpu_jobs.len())))
                } else {
                    None
                },
            });
            crate::tier::HAS_PENDING_CPU_MOE.store(true, std::sync::atomic::Ordering::Release);
        } else if let Some(handle) = sync_cpu {
            let need_elems = m * hidden;
            let cpu_us = if sync_cpu_is_f16 {
                let us = handle.wait_done();
                drop(xf16_sync_guard);
                let out_f16 = out_f16_sync_guard.take().expect("stq_out_f16_pinned guard");
                let dst_f16 = out_f16.ptr as *const c_void;
                let mut d_guard = self.stq_sync_cpu_dev.lock().expect("stq_sync_cpu_dev");
                let need_f32_words = need_elems.div_ceil(2);
                if d_guard.as_ref().is_none_or(|b| b.len < need_f32_words) {
                    *d_guard = Some(DeviceBuffer::alloc(
                        need_f32_words + (need_f32_words >> 2).min(4 << 20),
                    )?);
                }
                let d_cpu = d_guard.as_ref().unwrap();
                check(
                    unsafe {
                        ffi::lk_cuda_h2d_async(
                            d_cpu.as_mut_ptr() as *mut c_void,
                            dst_f16,
                            need_elems * 2,
                        )
                    },
                    "stq cpu h2d async fp16",
                )?;
                drop(out_f16);
                check(
                    unsafe {
                        ffi::lk_add_fp16_inplace(
                            out.as_mut_ptr(),
                            d_cpu.as_ptr() as *const c_void,
                            need_elems as i32,
                        )
                    },
                    "stq cpu add fp16",
                )?;
                drop(d_guard);
                us
            } else {
                let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
                let cpu_out = h2d_buf.as_f32_slice_mut(need_elems)?;
                let us = handle.join_into_us(cpu_out);
                drop(d2h_guard);
                let mut d_guard = self.stq_sync_cpu_dev.lock().expect("stq_sync_cpu_dev");
                if d_guard.as_ref().is_none_or(|b| b.len < need_elems) {
                    *d_guard = Some(DeviceBuffer::alloc(
                        need_elems + (need_elems >> 2).min(4 << 20),
                    )?);
                }
                let d_cpu = d_guard.as_ref().unwrap();
                check(
                    unsafe {
                        ffi::lk_cuda_h2d_async(
                            d_cpu.as_mut_ptr() as *mut c_void,
                            cpu_out.as_ptr() as *const c_void,
                            need_elems * 4,
                        )
                    },
                    "stq cpu h2d async",
                )?;
                drop(h2d_buf);
                check(
                    unsafe {
                        ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), need_elems as i32)
                    },
                    "stq cpu add",
                )?;
                drop(d_guard);
                us
            };
            if m <= 8 {
                self.cpu_expert_us
                    .fetch_add(cpu_us, std::sync::atomic::Ordering::Relaxed);
                self.cpu_expert_pairs
                    .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
                self.cpu_expert_layers
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::tier::update_stq_decode_cpu_ema(
                    cpu_jobs.len(),
                    cpu_pairs.saturating_sub(cpu_jobs.len()),
                    cpu_us,
                );
            }
            if m > 8 && cpu_jobs.len() >= 4 && cpu_us > 0 && prefill_pred_cpu_us > 1.0 {
                let mean_me = (cpu_pairs as f32) / (cpu_jobs.len() as f32);
                let ratio = ((cpu_us as f32) / prefill_pred_cpu_us).clamp(0.5, 2.0);
                let alpha = if ratio > 1.05 { 0.50 } else { 0.25 };
                let scale = (1.0 - alpha) + alpha * ratio;
                let cur_base =
                    PREFILL_CPU_BASE_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
                if mean_me <= 6.0 {
                    let cur_small =
                        PREFILL_CPU_PAIR_SMALL_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
                    PREFILL_CPU_BASE_US.store(
                        (cur_base * scale).clamp(100.0, 1200.0).round() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    PREFILL_CPU_PAIR_SMALL_US.store(
                        (cur_small * scale).clamp(4.0, 120.0).round() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                } else {
                    let cur_large =
                        PREFILL_CPU_PAIR_LARGE_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
                    let scale_b = 0.85 + 0.15 * ratio;
                    PREFILL_CPU_BASE_US.store(
                        (cur_base * scale_b).clamp(100.0, 1200.0).round() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    PREFILL_CPU_PAIR_LARGE_US.store(
                        (cur_large * scale).clamp(2.0, 80.0).round() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
        }

        // 6. Queue up to 2 non-blocking background Tier-1 promotions per layer during decode
        //    using full FillWorker capacity + `kAdmitMargin = 2` (referencing upstream basalt
        //    `model.cpp` `kClaimsPerRow = 128`, `kAdmitMargin = 2`). Prefill performs zero
        //    evictions (matching upstream basalt `session_prompt.cpp`).
        if is_decode {
            if !best_deferred_fills.is_empty() {
                best_deferred_fills.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                for (cl, e, perm_ptr, perm_len) in best_deferred_fills.into_iter().take(2) {
                    let pinned = self.is_host_range_pinned(perm_ptr as usize, perm_len);
                    if tier
                        .try_async_promote_with_looks(layer, e, perm_ptr, perm_len, pinned, cl)?
                        .is_some()
                    {
                        tier.record_step_fill();
                    }
                }
            } else if !used_decode_pcie && tier.fill_worker.is_idle() {
                // Warm untouched `vo_looks == 0` slots on idle PCIe during cold starts;
                // `tier.rs` strictly prevents `cl == 1` from evicting any `vo_looks >= 1` slot.
                if let Some((_, e, perm_ptr, perm_len)) = best_first_touch {
                    let pinned = self.is_host_range_pinned(perm_ptr as usize, perm_len);
                    if tier
                        .try_async_promote_with_looks(layer, e, perm_ptr, perm_len, pinned, 1)?
                        .is_some()
                    {
                        tier.record_step_fill();
                    }
                }
            }
        }

        // 7. Unpin Tier-1 and Tier-2 slots (RAII guard flushes CPU/GPU DMA before unpinning).
        drop(_pin_guard);
        drop(_hc_pin_guard);
        Ok(self.tensor_arc(vec![m, hidden], out))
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
        peer_shexp: Option<PeerShexp>,
    ) -> Result<TensorHandle> {
        let layer: usize = prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        if let Some(stq_table) = self.get_stq_expert_meta(prefix, by_expert.len(), hidden)? {
            return self.moe_blob_tier_stq(
                x, by_expert, &stq_table, layer, m, hidden, limit, tier, peer_shexp,
            );
        }

        let _ = tier.begin_layer(layer)?;
        let host_cache = self.host_expert_cache();
        let mut _hc_pin_guard = crate::host_cache::HostCachePinGuard::new(host_cache.as_deref());
        let out = DeviceBuffer::zeroed(m * hidden)?;
        let mut assemble_buf: Vec<u8> = Vec::new();
        // On prefill (m > 8), stage non-STQ misses in a 1-slot non-evicting device scratch
        // buffer so large prefills do not evict hot Tier-1 decode experts.
        let mut prefill_stage: Option<DeviceBuffer> = None;
        // On decode (`m <= 8`) with `cpu_experts`, evaluate missed MXFP4 experts in parallel
        // via AVX2 `kernels_c::{mxfp4_gate_up_rows, mxfp4_down_rows}` (`DS-3`).
        let use_cpu_mxfp4 = m <= 8
            && self.options.cpu_experts
            && kernels_c::c_kernels_enabled()
            && hidden.is_multiple_of(32);
        struct Mxfp4CpuJob<'a> {
            gate_addr: usize,
            up_addr: usize,
            down_addr: usize,
            ff: usize,
            members: &'a [(usize, f32)],
            _keep: Option<bytes::Bytes>,
        }
        let mut mxfp4_cpu_jobs: Vec<Mxfp4CpuJob<'_>> = Vec::new();
        let mut mxfp4_keep_blobs: Vec<Vec<u8>> = Vec::new();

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
                        _hc_pin_guard.mark_gpu_dma();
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
                    } else if use_cpu_mxfp4
                        && g_dtype == QuantType::Mxfp4
                        && u_dtype == QuantType::Mxfp4
                        && d_dtype == QuantType::Mxfp4
                        && ff.is_multiple_of(32)
                        && sc[0] == 1.0
                        && sc[1] == 1.0
                        && sc[2] == 1.0
                    {
                        let _ = tier.miss(layer, e, src_ptr, src_len, false, false)?;
                        let (base_addr, keep_opt) = if src_ptr == assemble_buf.as_ptr() {
                            mxfp4_keep_blobs.push(assemble_buf.clone());
                            (mxfp4_keep_blobs.last().unwrap().as_ptr() as usize, None)
                        } else if let Ok(blob) = self.weight_blob(&format!("{ep}.blob")) {
                            if blob.as_ptr() == src_ptr {
                                (src_ptr as usize, Some(blob))
                            } else {
                                _hc_pin_guard.mark_cpu_pin();
                                (src_ptr as usize, None)
                            }
                        } else {
                            _hc_pin_guard.mark_cpu_pin();
                            (src_ptr as usize, None)
                        };
                        mxfp4_cpu_jobs.push(Mxfp4CpuJob {
                            gate_addr: base_addr,
                            up_addr: base_addr + g_bytes,
                            down_addr: base_addr + g_bytes + u_bytes,
                            ff,
                            members: members.as_slice(),
                            _keep: keep_opt,
                        });
                        continue;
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
        if !mxfp4_cpu_jobs.is_empty() {
            use rayon::prelude::*;
            let mut d2h_buf = self.cpu_d2h_pinned.lock().expect("d2h pinned");
            let h_x = d2h_buf.as_f32_slice_mut(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h_stream(
                        h_x.as_mut_ptr() as *mut c_void,
                        x.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "mxfp4 cpu d2h",
            )?;
            let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let cpu_out = h2d_buf.as_f32_slice_mut(m * hidden)?;
            cpu_out[..m * hidden].fill(0.0);
            let h_x_ref: &[f32] = &h_x[..m * hidden];
            let partials: Vec<Vec<f32>> = mxfp4_cpu_jobs
                .par_iter()
                .map(|job| {
                    let me = job.members.len();
                    let mut xe = Vec::with_capacity(me * hidden);
                    let mut wts = Vec::with_capacity(me);
                    let mut tidx = Vec::with_capacity(me);
                    for &(tok, w) in job.members {
                        xe.extend_from_slice(&h_x_ref[tok * hidden..(tok + 1) * hidden]);
                        wts.push(w);
                        tidx.push(tok as i32);
                    }
                    let mut act = vec![0.0f32; me * job.ff];
                    let mut local_out = vec![0.0f32; m * hidden];
                    unsafe {
                        kernels_c::mxfp4_gate_up_rows(
                            job.gate_addr as *const u8,
                            job.up_addr as *const u8,
                            limit,
                            xe.as_ptr(),
                            me,
                            hidden,
                            job.ff,
                            0,
                            job.ff,
                            act.as_mut_ptr(),
                        );
                        kernels_c::mxfp4_down_rows(
                            job.down_addr as *const u8,
                            wts.as_ptr(),
                            act.as_ptr(),
                            me,
                            job.ff,
                            hidden,
                            0,
                            hidden,
                            tidx.as_ptr(),
                            local_out.as_mut_ptr(),
                        );
                    }
                    local_out
                })
                .collect();
            for p in &partials {
                for i in 0..(m * hidden) {
                    cpu_out[i] += p[i];
                }
            }
            let d_cpu = DeviceBuffer::alloc(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu.as_mut_ptr() as *mut c_void,
                        cpu_out.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "mxfp4 cpu h2d",
            )?;
            check(
                unsafe {
                    ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                },
                "mxfp4 cpu add",
            )?;
            drop(h2d_buf);
            drop(d2h_buf);
        }
        drop(mxfp4_cpu_jobs);
        drop(mxfp4_keep_blobs);
        drop(_hc_pin_guard);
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
        }
        | CudaWeight::PeerPacked {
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
