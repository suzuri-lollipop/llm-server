//! Routed & shared Mixture-of-Experts execution for `CudaBackend`:
//! fused Q8_0/Q4_K MoE, NVFP4 zero-copy/tiered CPU+GPU0+GPU1 hybrid MoE,
//! dual-GPU PCIe TC prefill, and `hy4_ffn_fused`.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{ComputeBackend, EngineError, QuantType, Result, TensorHandle};

use crate::cpu_pool;
use crate::ffi;
use crate::graph;
use crate::memory::{check, DeviceBuffer};
use crate::tier::{
    flush_pending_cpu_moe, ExpertLayerMeta, ExpertMeta, ExpertTier, GpuPairs, L2PrefetchEntry,
    L2PrefetchGuard, MoeScratch, PendingCpuMoe, PinnedTierGuard, HAS_PENDING_CPU_MOE,
    PENDING_CPU_MOE, TIER_GRID_EXPERTS,
};
use crate::{gguf_dtype_id, read_expert_scales, CudaBackend, CudaWeight};

/// Raw bytes of a pointer slice (for uploading pointer tables).
pub(crate) fn ptr_bytes(v: &[*const u8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Capture a thread-local `lk_cuda_last_error()` message on the worker thread
/// that ran a peer CUDA call, before returning to the main thread.
#[inline]
fn capture_worker_rc(rc: i32) -> (i32, String) {
    if rc == 0 {
        (0, String::new())
    } else {
        let msg = unsafe {
            std::ffi::CStr::from_ptr(ffi::lk_cuda_last_error())
                .to_string_lossy()
                .into_owned()
        };
        (rc, msg)
    }
}

#[inline]
fn check_worker((code, msg): (i32, String), what: &str) -> Result<()> {
    crate::memory::ops_tick(what);
    if code == 0 {
        return Ok(());
    }
    Err(EngineError::BackendOp {
        backend: "cuda".into(),
        msg: format!("{what}: {msg}"),
    })
}

/// The shared expert of a MoE layer (folded into the fused MoE kernels).
pub(crate) struct SharedExpert {
    pub(crate) prefix: String,
    pub(crate) gate_prefix: String,
}

pub(crate) struct ExpertTables {
    pub(crate) dtype: i32,
    pub(crate) ffn: usize,
    pub(crate) k: usize,
    pub(crate) gate: DeviceBuffer,
    pub(crate) up: DeviceBuffer,
    pub(crate) down: DeviceBuffer,
}

/// Whether the expert weight under `prefix` is a packed device tensor.
pub(crate) fn experts_packed(be: &CudaBackend, prefix: &str) -> bool {
    matches!(be.weight(prefix), Ok(w) if matches!(&*w, CudaWeight::Packed { .. }))
}

/// Whether the expert weight under `prefix` is a packed GPU tensor supported by
/// the fused device-side MoE kernels (`Q8_0` or `Q4_K`), enabling CUDA Graph capture.
pub(crate) fn experts_fused_packed(be: &CudaBackend, prefix: &str) -> bool {
    matches!(
        be.weight(prefix),
        Ok(w) if matches!(
            &*w,
            CudaWeight::Packed {
                dtype: QuantType::Q8_0 | QuantType::Q4K,
                ..
            }
        )
    )
}

/// Q8_0 rows -> 4-block groups of 144 bytes: quants of 4 blocks (128 B),
/// then their 4 scales (8 B), then 8 bytes of padding.
pub(crate) fn repack_q8_0(data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    let nb = cols / 32;
    if !nb.is_multiple_of(4) || data.len() < rows * nb * 34 {
        return Err(EngineError::Backend("q8_0 repack: bad shape".into()));
    }
    let ng = nb / 4;
    let mut out = vec![0u8; rows * ng * 144];
    for r in 0..rows {
        let src = &data[r * nb * 34..(r + 1) * nb * 34];
        let dst = &mut out[r * ng * 144..(r + 1) * ng * 144];
        for g in 0..ng {
            let d = &mut dst[g * 144..(g + 1) * 144];
            for b in 0..4 {
                let blk = &src[(g * 4 + b) * 34..(g * 4 + b + 1) * 34];
                d[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
                d[128 + 2 * b..130 + 2 * b].copy_from_slice(&blk[0..2]);
            }
        }
    }
    Ok(out)
}

fn expert_tables(be: &CudaBackend, prefix: &str) -> Result<Arc<ExpertTables>> {
    if let Some(t) = be.expert_tables.lock().expect("expert tables").get(prefix) {
        return Ok(Arc::clone(t));
    }
    let scan = be.weights.read().expect("weights");
    let n = scan
        .keys()
        .filter_map(|k| {
            k.strip_prefix(prefix)
                .and_then(|r| r.strip_prefix('.'))
                .and_then(|r| r.split('.').next())
                .and_then(|e| e.parse::<usize>().ok())
        })
        .max()
        .map(|e| e + 1)
        .ok_or_else(|| EngineError::Backend(format!("{prefix}: no experts loaded")))?;
    let mut gate = vec![std::ptr::null::<u8>(); n];
    let mut up = gate.clone();
    let mut down = gate.clone();
    let (mut dtype, mut ffn, mut k) = (0i32, 0usize, 0usize);
    for e in 0..n {
        let (g, u, d) = (
            scan.get(&format!("{prefix}.{e}.gate_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.gate_proj missing")))?,
            scan.get(&format!("{prefix}.{e}.up_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.up_proj missing")))?,
            scan.get(&format!("{prefix}.{e}.down_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.down_proj missing")))?,
        );
        let ptr = |w: &CudaWeight| -> Result<(*const u8, usize, usize)> {
            match w {
                CudaWeight::Packed {
                    dtype,
                    data,
                    rows,
                    cols,
                    ..
                } => {
                    match dtype {
                        QuantType::Q8_0 | QuantType::Q4K | QuantType::Mxfp4 | QuantType::Iq4Nl => {}
                        other => {
                            return Err(EngineError::Backend(format!(
                                "moe: no fused kernel for {other}"
                            )))
                        }
                    }
                    Ok((data.as_ptr() as *const u8, *rows, *cols))
                }
                _ => Err(EngineError::Backend(
                    "moe: experts must be packed on the device".into(),
                )),
            }
        };
        let (gp, rows, cols) = ptr(g)?;
        let (up_, _, _) = ptr(u)?;
        let (dp, _, _) = ptr(d)?;
        gate[e] = gp;
        up[e] = up_;
        down[e] = dp;
        dtype = match &**g {
            CudaWeight::Packed { dtype, .. } => gguf_dtype_id(*dtype),
            _ => 0,
        };
        ffn = rows;
        k = cols;
    }
    drop(scan);
    let t = Arc::new(ExpertTables {
        dtype,
        ffn,
        k,
        gate: DeviceBuffer::from_bytes(ptr_bytes(&gate))?,
        up: DeviceBuffer::from_bytes(ptr_bytes(&up))?,
        down: DeviceBuffer::from_bytes(ptr_bytes(&down))?,
    });
    be.expert_tables
        .lock()
        .expect("expert tables")
        .insert(prefix.to_string(), Arc::clone(&t));
    Ok(t)
}

/// Decode MoE for one token: two fused kernels over the selected experts
/// (gate|up, then down with the routing weights accumulated on device).
pub(crate) fn moe_decode(
    be: &CudaBackend,
    input: &TensorHandle,
    prefix: &str,
    ids: &[u32],
    weights: &[f32],
    hidden: usize,
) -> Result<TensorHandle> {
    let t = expert_tables(be, prefix)?;
    let x = be.buf(input)?;
    let n_sel = ids.len();
    let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
    let d_ids = DeviceBuffer::from_slice_bytemuck(&ids_i32)?;
    let d_weights = DeviceBuffer::from_slice(weights)?;
    let act = DeviceBuffer::alloc(n_sel * t.ffn)?;
    let out = DeviceBuffer::alloc(hidden)?;
    check(
        unsafe {
            ffi::lk_moe_gate_up(
                x.as_ptr(),
                t.gate.as_ptr() as *const *const u8,
                t.up.as_ptr() as *const *const u8,
                d_ids.as_ptr() as *const i32,
                act.as_mut_ptr(),
                t.dtype,
                1,
                t.k as i32,
                t.ffn as i32,
                n_sel as i32,
                n_sel as i32,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        },
        "moe_gate_up",
    )?;
    check(
        unsafe {
            ffi::lk_moe_down(
                t.down.as_ptr() as *const *const u8,
                act.as_ptr(),
                d_weights.as_ptr(),
                d_ids.as_ptr() as *const i32,
                out.as_mut_ptr(),
                t.dtype,
                1,
                t.ffn as i32,
                hidden as i32,
                n_sel as i32,
                n_sel as i32,
                std::ptr::null(),
                0,
            )
        },
        "moe_down",
    )?;
    Ok(be.tensor(vec![1, hidden], out))
}

struct TcPrefillStats {
    host_g0: usize,
    host_g1: usize,
    res_tc_gpu0: usize,
    res_pairs_gpu0: usize,
    res_tc_gpu1: usize,
    res_pairs_gpu1: usize,
}

impl CudaBackend {
    /// Prefetch up to 28 MiB of the next layer's first attention projections
    /// (or `output` lm_head after the final layer) into GPU0's 48 MiB L2 during
    /// GPU0's idle wait behind CPU MoE.
    fn begin_l2_prefetch_next_layer(&self, layer: usize, guard: &mut L2PrefetchGuard) {
        let cached = self
            .l2_prefetch_cache
            .lock()
            .expect("l2_prefetch")
            .get(&layer)
            .copied();
        let entry = if let Some(entry) = cached {
            entry
        } else {
            let next_layer = layer + 1;
            let cand_names = [
                format!("blk.{next_layer}.attn_q_a"),
                format!("blk.{next_layer}.attn_kv_a_mqa"),
                format!("blk.{next_layer}.attn_q_b"),
                format!("blk.{next_layer}.attn_gate"),
            ];
            let mut entry = L2PrefetchEntry {
                ptrs: [std::ptr::null(); 4],
                sizes: [0; 4],
                count: 0,
            };
            {
                let weights = self.weights.read().expect("weights");
                for name in &cand_names {
                    if let Some(w) = weights.get(name) {
                        if let CudaWeight::Packed { data, .. } = &**w {
                            let bytes = data.len.saturating_sub(2) * 4;
                            if bytes >= 4096 {
                                entry.ptrs[entry.count] = data.as_ptr() as *const c_void;
                                entry.sizes[entry.count] = bytes;
                                entry.count += 1;
                            }
                        }
                    }
                }
                if entry.count == 0 {
                    if let Some(w) = weights.get("output") {
                        if let CudaWeight::Packed { data, .. } = &**w {
                            let bytes = data.len.saturating_sub(2) * 4;
                            if bytes >= 4096 {
                                entry.ptrs[0] = data.as_ptr() as *const c_void;
                                entry.sizes[0] = bytes;
                                entry.count = 1;
                            }
                        }
                    }
                }
            }
            self.l2_prefetch_cache
                .lock()
                .expect("l2_prefetch")
                .insert(layer, entry);
            entry
        };
        if entry.count > 0 {
            unsafe {
                ffi::lk_l2_prefetch_begin(
                    entry.ptrs.as_ptr(),
                    entry.sizes.as_ptr(),
                    entry.count as i32,
                );
            }
            guard.activate();
        }
    }

    /// Routed experts plus (optionally) the shared expert as one extra
    /// always-selected expert whose weight is sigmoid(shared_gate_logit).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fused_moe(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared: Option<&SharedExpert>,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (m, hidden) = input.try_dims2("moe")?;
        let (rows, n_experts) = router_logits.try_dims2("router")?;
        let shared_ok = match shared {
            None => true,
            Some(sh) => {
                experts_packed(self, &format!("{}.gate_proj", sh.prefix))
                    && matches!(self.weight(&sh.gate_prefix), Ok(w) if matches!(&*w, CudaWeight::F32 { .. }))
            }
        };
        if (1..=32).contains(&m) && rows == m && k <= 16 && shared_ok {
            if let Ok(t) = expert_tables(self, prefix) {
                if let Some(out) = self.replaying() {
                    return Ok(out);
                }
                let n_routed = k;
                let n_sel = k + usize::from(shared.is_some());
                let (x, r) = (self.buf(input)?, self.buf(router_logits)?);
                let d_ids = DeviceBuffer::alloc(m * n_sel)?;
                let d_w = DeviceBuffer::alloc(m * n_sel)?;
                let (sg, su, sd, sdtype, gate_w_ptr) = match shared {
                    None => (
                        std::ptr::null::<u8>(),
                        std::ptr::null::<u8>(),
                        std::ptr::null::<u8>(),
                        0,
                        std::ptr::null::<f32>(),
                    ),
                    Some(sh) => {
                        let gate_w = self.weight(&sh.gate_prefix)?;
                        let gate_ptr = match &*gate_w {
                            CudaWeight::F32 { data, .. } => data.as_ptr(),
                            _ => {
                                return Err(EngineError::Backend(
                                    "cuda: shared gate must be f32".into(),
                                ))
                            }
                        };
                        let g = self.weight(&format!("{}.gate_proj", sh.prefix))?;
                        let u = self.weight(&format!("{}.up_proj", sh.prefix))?;
                        let d = self.weight(&format!("{}.down_proj", sh.prefix))?;
                        let ptr = |w: &Arc<CudaWeight>| -> Result<(*const u8, i32)> {
                            match &**w {
                                CudaWeight::Packed { dtype, data, .. } => {
                                    Ok((data.as_ptr() as *const u8, gguf_dtype_id(*dtype)))
                                }
                                _ => Err(EngineError::Backend(
                                    "cuda: shared expert must be packed".into(),
                                )),
                            }
                        };
                        let (gp, _) = ptr(&g)?;
                        let (up, _) = ptr(&u)?;
                        let (dp, dt) = ptr(&d)?;
                        (gp, up, dp, dt, gate_ptr)
                    }
                };
                if n_experts <= 256 {
                    check(
                        unsafe {
                            ffi::lk_topk_softmax_m(
                                r.as_ptr(),
                                x.as_ptr(),
                                gate_w_ptr,
                                m as i32,
                                hidden as i32,
                                n_experts as i32,
                                n_routed as i32,
                                normalize as i32,
                                d_ids.as_mut_ptr() as *mut i32,
                                d_w.as_mut_ptr(),
                                n_experts as i32,
                            )
                        },
                        "topk_softmax_m",
                    )?;
                } else {
                    let d_gate = if !gate_w_ptr.is_null() {
                        Some(DeviceBuffer::alloc(m)?)
                    } else {
                        None
                    };
                    for tok in 0..m {
                        let sgate = if let Some(ref dg) = d_gate {
                            check(
                                unsafe {
                                    ffi::lk_shared_gate(
                                        x.as_ptr().add(tok * hidden),
                                        gate_w_ptr,
                                        hidden as i32,
                                        dg.as_mut_ptr().add(tok),
                                    )
                                },
                                "shared_gate",
                            )?;
                            unsafe { dg.as_ptr().add(tok) }
                        } else {
                            std::ptr::null()
                        };
                        check(
                            unsafe {
                                ffi::lk_topk_softmax(
                                    r.as_ptr().add(tok * n_experts),
                                    n_experts as i32,
                                    n_routed as i32,
                                    normalize as i32,
                                    (d_ids.as_mut_ptr() as *mut i32).add(tok * n_sel),
                                    d_w.as_mut_ptr().add(tok * n_sel),
                                    sgate,
                                    n_experts as i32,
                                )
                            },
                            "topk_softmax",
                        )?;
                    }
                }
                let act = DeviceBuffer::alloc(m * n_sel * t.ffn)?;
                let out = DeviceBuffer::alloc(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_moe_gate_up(
                            x.as_ptr(),
                            t.gate.as_ptr() as *const *const u8,
                            t.up.as_ptr() as *const *const u8,
                            d_ids.as_ptr() as *const i32,
                            act.as_mut_ptr(),
                            t.dtype,
                            m as i32,
                            t.k as i32,
                            t.ffn as i32,
                            n_sel as i32,
                            n_routed as i32,
                            sg,
                            su,
                            sdtype,
                        )
                    },
                    "moe_gate_up",
                )?;
                check(
                    unsafe {
                        ffi::lk_moe_down(
                            t.down.as_ptr() as *const *const u8,
                            act.as_ptr(),
                            d_w.as_ptr(),
                            d_ids.as_ptr() as *const i32,
                            out.as_mut_ptr(),
                            t.dtype,
                            m as i32,
                            t.ffn as i32,
                            hidden as i32,
                            n_sel as i32,
                            n_routed as i32,
                            sd,
                            sdtype,
                        )
                    },
                    "moe_down",
                )?;
                return Ok(self.tensor(vec![m, hidden], out));
            }
        }
        // generic path
        let (ids, weights) = self.topk_softmax(router_logits, k, normalize)?;
        let mut out = self.moe(input, prefix, &ids, &weights, profile)?;
        if let Some(sh) = shared {
            let (g, u) = (
                self.linear(input, &format!("{}.gate_proj", sh.prefix), profile)?,
                self.linear(input, &format!("{}.up_proj", sh.prefix), profile)?,
            );
            let act = self.silu_mul(&g, &u)?;
            let down = self.linear(&act, &format!("{}.down_proj", sh.prefix), profile)?;
            let gate = self.linear(input, &sh.gate_prefix, profile)?;
            let sg = self.sigmoid(&gate)?;
            let shared_out = self.mul_rows(&down, &sg)?;
            out = self.add(&out, &shared_out)?;
        }
        Ok(out)
    }

    /// The routed pairs of one layer split between the GPU tier and the CPU:
    /// resident experts run in the two MoE kernels while the host computes
    /// the experts that are not resident from page-locked RAM (AVX2 NVFP4
    /// GEMVs on every core), in parallel with the GPU. An expert missed
    /// twice in a row earns a GPU slot (filled on the copy stream).
    /// The routed pairs of one layer split across three concurrent compute
    /// engines: GPU0 local experts (+ optional shared expert), GPU1 Compute
    /// Peer experts (local GDDR7 @ 617 GB/s), and the NUMA-pinned 44-core CPU
    /// expert pool (local DRAM @ 85 GB/s, batched across tokens per expert).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_blob_tier(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
    ) -> Result<TensorHandle> {
        self.flush_pending_ring_add()?;
        let (out, _) = self
            .moe_blob_tier_with_shared(x, by_expert, prefix, m, hidden, limit, tier, None, None)?;
        Ok(out)
    }

    /// Lazily build and return the flat per-expert metadata table for `prefix`,
    /// also resolving `{prefix}.0.gate` rows under the same `RwLock` read.
    pub(crate) fn get_expert_meta(
        &self,
        prefix: &str,
        n_experts: usize,
    ) -> Result<Arc<ExpertLayerMeta>> {
        if let Some(cached) = self.expert_meta.lock().expect("expert_meta").get(prefix) {
            if cached.experts.len() >= n_experts {
                return Ok(Arc::clone(cached));
            }
        }
        let weights = self.weights.read().expect("weights");
        let ffn_n = weights
            .get(&format!("{prefix}.0.gate"))
            .map(|w| w.rows())
            .unwrap_or(0);
        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let blob_key = format!("{prefix}.{e}.blob");
            let scale_key = format!("{prefix}.{e}.scales");
            if let (Some(blob_w), Some(scale_w)) = (weights.get(&blob_key), weights.get(&scale_key))
            {
                if let CudaWeight::HostPacked { data, .. } = &**blob_w {
                    let scales = read_expert_scales(scale_w)?;
                    experts.push(Some(ExpertMeta {
                        blob_ptr: data.as_ptr(),
                        blob_len: data.len(),
                        scales,
                        _keepalive: Arc::clone(blob_w),
                    }));
                    continue;
                }
            }
            experts.push(None);
        }
        drop(weights);
        let arc = Arc::new(ExpertLayerMeta { ffn_n, experts });
        self.expert_meta
            .lock()
            .expect("expert_meta")
            .insert(prefix.to_string(), Arc::clone(&arc));
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn moe_blob_tier_with_shared(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
        shared_work: Option<(
            &TensorHandle,
            &TensorHandle,
            &str,
            engine_core::KernelDispatchProfile,
        )>,
        pre_copied_x_pinned: Option<&[f32]>,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        flush_pending_cpu_moe();
        let t_moe_start = std::time::Instant::now();
        let layer: usize = prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        // Once per step (on layer <= last_layer), wait GPU-side for the previous
        // step's async fills and reset the step fill budget.
        let can_step_fill = tier.begin_layer(layer)?;
        let meta_table = self.get_expert_meta(prefix, by_expert.len())?;
        let host_cache = self.host_expert_cache();

        let mut gpu = GpuPairs::default();
        // Peer GPU compute batch: GPU1 executes its own experts in local GDDR7!
        let mut peer_ptrs: Vec<*const c_void> = Vec::new();
        let mut peer_scales: Vec<f32> = Vec::new();
        let mut peer_first: Vec<i32> = Vec::new();
        let mut peer_len: Vec<i32> = Vec::new();
        let mut peer_tokens: Vec<i32> = Vec::new();
        let mut peer_weights: Vec<f32> = Vec::new();
        // Grouped missed experts for the NUMA-pinned CPU pool: (blob_ptr, scales, members_slice)
        let mut cpu_jobs: Vec<(usize, [f32; 4], &[(usize, f32)])> = Vec::new();
        let mut cpu_pairs = 0usize;
        // Large-M prefill Tensor Core batches:
        // GPU0 takes GPU0 large resident (m_e >= 16) + half of streamed host RAM (m_e >= 9);
        // GPU1 takes GPU1 large resident (m_e >= 16) + other half of streamed host RAM (m_e >= 9)
        // concurrently across BOTH PCIe x16 links (~22 GB/s aggregate) & BOTH Blackwell GPUs!
        let use_tc_prefill = m >= 16 && !self.no_tc_prefill;
        let peer_dev_opt = tier.peer_device();
        let mut tc_blobs: Vec<usize> = Vec::new();
        let mut tc_is_host: Vec<u8> = Vec::new();
        let mut tc_scales: Vec<f32> = Vec::new();
        let mut tc_first: Vec<i32> = Vec::new();
        let mut tc_len: Vec<i32> = Vec::new();
        let mut tc_tokens: Vec<i32> = Vec::new();
        let mut tc_weights: Vec<f32> = Vec::new();
        let mut ptc_blobs: Vec<usize> = Vec::new();
        let mut ptc_is_host: Vec<u8> = Vec::new();
        let mut ptc_scales: Vec<f32> = Vec::new();
        let mut ptc_first: Vec<i32> = Vec::new();
        let mut ptc_len: Vec<i32> = Vec::new();
        let mut ptc_tokens: Vec<i32> = Vec::new();
        let mut ptc_weights: Vec<f32> = Vec::new();
        let mut stream_rr = 0usize;
        // Never thrash the hot decode tier during prefill (m > 8), and cap to at most
        // 1 fill per layer through the background fill worker.
        let is_decode_promote = m <= 8;
        if is_decode_promote {
            tier.tick_decode_looks_decay();
        } else if layer <= 1 && m >= 32 {
            tier.maybe_decay_on_new_prompt();
        }
        let max_fills_this_layer = if is_decode_promote && can_step_fill {
            1usize
        } else {
            0usize
        };
        let mut best_fill: Option<(usize, u32, usize, *const u8, usize)> = None;
        let _tier_pin_guard = PinnedTierGuard(tier.as_ref());
        let mut _hc_pin_guard = crate::host_cache::HostCachePinGuard::new(host_cache.as_deref());
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let meta = meta_table.experts[e].as_ref().ok_or_else(|| {
                EngineError::Backend(format!("moe_blob: missing host blob for {prefix}.{e}"))
            })?;
            let sc = meta.scales;
            let mut resident = tier.lookup(layer, e);
            let mut resolved_ptr = meta.blob_ptr;
            let mut resolved_len = meta.blob_len;
            let mut is_dynamic_hc = false;
            if resident.is_none() {
                if let Some(hc) = &host_cache {
                    if let Some((hp, hl)) = hc.static_get(layer, e) {
                        resolved_ptr = hp;
                        resolved_len = hl;
                    } else {
                        let (hp, hl) = hc.get_or_load_pinned(layer, e)?;
                        resolved_ptr = hp;
                        resolved_len = hl;
                        is_dynamic_hc = true;
                    }
                }
            }
            if resident.is_none() && !self.options.cpu_experts {
                // no CPU tier: the expert is filled now and runs on the GPU
                if is_dynamic_hc {
                    _hc_pin_guard.mark_gpu_dma();
                }
                resident = tier.miss(layer, e, resolved_ptr, resolved_len, true, false)?;
            }
            match resident {
                Some(slot) if tier.is_peer(slot) => {
                    tier.pin(slot);
                    if is_decode_promote {
                        tier.note_decode_look(layer, e, m, members);
                    }
                    if use_tc_prefill && members.len() >= 16 {
                        ptc_blobs.push(tier.ptr(slot) as usize);
                        ptc_is_host.push(0);
                        ptc_scales.extend_from_slice(&sc);
                        ptc_first.push(ptc_tokens.len() as i32);
                        ptc_len.push(members.len() as i32);
                        for &(t, w) in members {
                            ptc_tokens.push(t as i32);
                            ptc_weights.push(w);
                        }
                    } else {
                        peer_ptrs.push(tier.ptr(slot) as *const c_void);
                        peer_scales.extend_from_slice(&sc);
                        peer_first.push(peer_tokens.len() as i32);
                        peer_len.push(members.len() as i32);
                        for &(t, w) in members {
                            peer_tokens.push(t as i32);
                            peer_weights.push(w);
                        }
                    }
                }
                Some(slot) => {
                    tier.pin(slot);
                    if is_decode_promote {
                        tier.note_decode_look(layer, e, m, members);
                    }
                    if use_tc_prefill && members.len() >= 16 {
                        tc_blobs.push(tier.ptr(slot) as usize);
                        tc_is_host.push(0);
                        tc_scales.extend_from_slice(&sc);
                        tc_first.push(tc_tokens.len() as i32);
                        tc_len.push(members.len() as i32);
                        for &(t, w) in members {
                            tc_tokens.push(t as i32);
                            tc_weights.push(w);
                        }
                    } else {
                        let p = tier.ptr(slot) as usize;
                        for &(t, w) in members {
                            gpu.push(t, w, p, &sc);
                        }
                    }
                }
                None => {
                    if use_tc_prefill && members.len() >= 9 {
                        // Split streamed missed experts 50/50 between GPU0 and GPU1!
                        if is_dynamic_hc {
                            _hc_pin_guard.mark_gpu_dma();
                        }
                        let to_peer = peer_dev_opt.is_some() && (stream_rr & 1) == 1;
                        stream_rr += 1;
                        if to_peer {
                            ptc_blobs.push(resolved_ptr as usize);
                            ptc_is_host.push(1);
                            ptc_scales.extend_from_slice(&sc);
                            ptc_first.push(ptc_tokens.len() as i32);
                            ptc_len.push(members.len() as i32);
                            for &(t, w) in members {
                                ptc_tokens.push(t as i32);
                                ptc_weights.push(w);
                            }
                        } else {
                            tc_blobs.push(resolved_ptr as usize);
                            tc_is_host.push(1);
                            tc_scales.extend_from_slice(&sc);
                            tc_first.push(tc_tokens.len() as i32);
                            tc_len.push(members.len() as i32);
                            for &(t, w) in members {
                                tc_tokens.push(t as i32);
                                tc_weights.push(w);
                            }
                        }
                        let _ = tier.miss(layer, e, meta.blob_ptr, meta.blob_len, false, false)?;
                    } else {
                        if is_dynamic_hc {
                            _hc_pin_guard.mark_cpu_pin();
                        }
                        cpu_jobs.push((resolved_ptr as usize, sc, members.as_slice()));
                        cpu_pairs += members.len();
                        tier.misses
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if is_decode_promote {
                            let cl = tier.note_decode_look(layer, e, m, members);
                            if max_fills_this_layer > 0
                                && cl >= 3
                                && best_fill.is_none_or(|(bm, bcl, _, _, _)| {
                                    (members.len(), cl) > (bm, bcl)
                                })
                            {
                                // Prefer permanent immutable Tier-2 static RAM arena (avoids SSD page faults),
                                // falling back to permanent file mmap `meta.blob_ptr` (never a dynamic LRU slot).
                                let (f_ptr, f_len) = host_cache
                                    .as_ref()
                                    .and_then(|hc| hc.static_get(layer, e))
                                    .unwrap_or((meta.blob_ptr, meta.blob_len));
                                best_fill = Some((members.len(), cl, e, f_ptr, f_len));
                            }
                        }
                    }
                }
            }
        }
        let t_after_part = std::time::Instant::now();
        let ffn_n = if meta_table.ffn_n > 0 {
            meta_table.ffn_n
        } else {
            1536
        };

        // 1. Dispatch the 40-core NUMA CPU pool NON-BLOCKING immediately!
        //    When `pre_copied_x_pinned` is provided (from single-sync `hy4_ffn_fused`),
        //    `x` is ALREADY in pinned host RAM -> ZERO D2H sync!
        let t_d2h0 = std::time::Instant::now();
        let mut d2h_guard = None;
        let cpu_handle = if !cpu_jobs.is_empty() {
            if let Some(xh) = pre_copied_x_pinned {
                let handle = cpu_pool::NumaExpertPool::global()
                    .dispatch(xh, &cpu_jobs, m, hidden, ffn_n, limit);
                Some((std::time::Instant::now(), handle))
            } else {
                let mut d2h_buf = self.cpu_d2h_pinned.lock().expect("d2h pinned");
                let xh = d2h_buf.as_f32_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            xh.as_mut_ptr() as *mut c_void,
                            x.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "moe cpu x d2h",
                )?;
                let handle = cpu_pool::NumaExpertPool::global()
                    .dispatch(xh, &cpu_jobs, m, hidden, ffn_n, limit);
                d2h_guard = Some(d2h_buf);
                Some((std::time::Instant::now(), handle))
            }
        } else {
            None
        };
        let t_after_d2h = std::time::Instant::now();

        // Allocate zeroed output buffer AFTER d2h so k_fill never delays d2h!
        let mut out = DeviceBuffer::zeroed(m * hidden)?;

        // 2. Launch GPU1 Compute Peer NON-BLOCKING (overlaps with CPU + GPU0!)
        //    When `pre_copied_x_pinned` is available, GPU1 reads `x` directly from
        //    pinned host RAM with ZERO GPU0 ready_ev wait and ZERO redundant host-stage copy!
        let peer_launched = if !peer_tokens.is_empty() {
            let pdev = tier.peer_device().expect("peer device");
            let rc = if let Some(xh) = pre_copied_x_pinned {
                unsafe {
                    ffi::lk_peer_moe_launch_host_x(
                        self.options.device,
                        pdev,
                        xh.as_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        peer_ptrs.as_ptr(),
                        peer_scales.as_ptr(),
                        peer_first.as_ptr(),
                        peer_len.as_ptr(),
                        peer_ptrs.len() as i32,
                        peer_tokens.as_ptr(),
                        peer_weights.as_ptr(),
                        peer_tokens.len() as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_peer_moe_launch(
                        self.options.device,
                        pdev,
                        x.as_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        peer_ptrs.as_ptr(),
                        peer_scales.as_ptr(),
                        peer_first.as_ptr(),
                        peer_len.as_ptr(),
                        peer_ptrs.len() as i32,
                        peer_tokens.as_ptr(),
                        peer_weights.as_ptr(),
                        peer_tokens.len() as i32,
                    )
                }
            };
            check(rc, "peer moe launch")?;
            Some(pdev)
        } else {
            None
        };

        // 3. Launch GPU0 Local Experts NON-BLOCKING (overlaps with CPU + GPU1!)
        if !gpu.tokens.is_empty() {
            self.launch_moe_kernels_with_ffn(x, &gpu, &mut out, m, hidden, ffn_n, limit)?;
        }

        // 4. Launch GPU0 Shared Expert NON-BLOCKING right behind GPU0 local experts
        //    so it overlaps completely with GPU1 + CPU!
        let shared_out = if let Some((g_sh, u_sh, down_prefix, prof)) = shared_work {
            let act_sh = self.silu_mul(g_sh, u_sh)?;
            Some(self.linear(&act_sh, down_prefix, prof)?)
        } else {
            None
        };

        // 4b. Dual-GPU Concurrent Large-M Prefill Tensor Core Pipeline!
        //     GPU0 and GPU1 stream their 50/50 split of missed experts concurrently
        //     across BOTH PCIe x16 links and BOTH Blackwell Tensor Core arrays!
        let mut peer_launched = peer_launched;
        if !tc_blobs.is_empty() || !ptc_blobs.is_empty() {
            tier.wait_bg_fill_idle();
            let blob_len_est = meta_table
                .experts
                .iter()
                .flatten()
                .next()
                .map(|e| e.blob_len)
                .unwrap_or(0);
            let all_tc_pinned = self.is_host_range_pinned(0, 0)
                || (tc_blobs
                    .iter()
                    .zip(tc_is_host.iter())
                    .all(|(&p, &h)| h == 0 || self.is_host_range_pinned(p, blob_len_est))
                    && ptc_blobs
                        .iter()
                        .zip(ptc_is_host.iter())
                        .all(|(&p, &h)| h == 0 || self.is_host_range_pinned(p, blob_len_est)));
            let hp_flag = i32::from(all_tc_pinned);
            if !ptc_blobs.is_empty() {
                let pdev = peer_dev_opt.expect("peer device");
                let zero_out = i32::from(peer_launched.is_none());
                let xh_ptr = pre_copied_x_pinned.map_or(std::ptr::null(), |xh| xh.as_ptr());
                check(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep(
                            self.options.device,
                            pdev,
                            x.as_ptr(),
                            xh_ptr,
                            m as i32,
                            hidden as i32,
                            zero_out,
                        )
                    },
                    "peer moe tc prep",
                )?;
                peer_launched = Some(pdev);
            }
            let main_dev = self.options.device;
            let (rc0, rc1) = std::thread::scope(|s| {
                let h1 = if !ptc_blobs.is_empty() {
                    let pdev = peer_dev_opt.expect("peer device");
                    let b_ref = &ptc_blobs;
                    let h_ref = &ptc_is_host;
                    let s_ref = &ptc_scales;
                    let f_ref = &ptc_first;
                    let l_ref = &ptc_len;
                    let t_ref = &ptc_tokens;
                    let w_ref = &ptc_weights;
                    Some(s.spawn(move || {
                        capture_worker_rc(unsafe {
                            ffi::lk_peer_moe_tc_prefill_exec(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                b_ref.as_ptr() as *const *const c_void,
                                h_ref.as_ptr(),
                                s_ref.as_ptr(),
                                f_ref.as_ptr(),
                                l_ref.as_ptr(),
                                b_ref.len() as i32,
                                t_ref.as_ptr(),
                                w_ref.as_ptr(),
                                t_ref.len() as i32,
                            )
                        })
                    }))
                } else {
                    None
                };
                let r0 = if !tc_blobs.is_empty() {
                    unsafe {
                        ffi::lk_moe_nvfp4_tc_prefill(
                            x.as_ptr(),
                            tc_blobs.as_ptr() as *const *const c_void,
                            tc_is_host.as_ptr(),
                            tc_scales.as_ptr(),
                            tc_first.as_ptr(),
                            tc_len.as_ptr(),
                            tc_blobs.len() as i32,
                            tc_tokens.as_ptr(),
                            tc_weights.as_ptr(),
                            tc_tokens.len() as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            out.as_mut_ptr(),
                        )
                    }
                } else {
                    0
                };
                let r1 = h1
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| (1, "peer thread panicked".into()))
                    })
                    .unwrap_or_else(|| (0, String::new()));
                (r0, r1)
            });
            check(rc0, "moe tc prefill gpu0")?;
            check_worker(rc1, "moe tc prefill gpu1")?;
        }
        let t_after_gpu_launch = std::time::Instant::now();

        // 4c. GPU0 L2 Cache Read-Ahead
        let mut l2_prefetch = L2PrefetchGuard::new();
        if cpu_handle.is_some() && m <= 16 && tc_blobs.is_empty() && ptc_blobs.is_empty() {
            self.begin_l2_prefetch_next_layer(layer, &mut l2_prefetch);
        }

        // 5. Join CPU NUMA pool into reusable pinned H2D buffer and accumulate into out!
        let mut cpu_pure_us = 0u64;
        if let Some((t_cpu_only, handle)) = cpu_handle {
            let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let dst = h2d_buf.as_f32_slice_mut(m * hidden)?;
            handle.join_into(dst);
            drop(d2h_guard);
            l2_prefetch.stop();
            cpu_pure_us = t_cpu_only.elapsed().as_micros() as u64;
            let d_cpu = DeviceBuffer::alloc(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu.as_mut_ptr() as *mut c_void,
                        dst.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "moe cpu h2d async",
            )?;
            drop(h2d_buf);
            check(
                unsafe {
                    ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                },
                "moe cpu add",
            )?;
            self.cpu_expert_us
                .fetch_add(cpu_pure_us, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_pairs
                .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_layers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let t_after_cpu_join = std::time::Instant::now();

        // 6. Join GPU1 Compute Peer (GPU-side event wait + k_add_inplace, non-blocking to host!)
        if let Some(pdev) = peer_launched {
            check(
                unsafe {
                    ffi::lk_peer_moe_join(
                        self.options.device,
                        pdev,
                        out.as_mut_ptr(),
                        (m * hidden) as i32,
                    )
                },
                "peer moe join",
            )?;
        }

        // 7. Queue at most 1 non-blocking pinned background fill while current-layer
        //    slots are still pinned (so eviction can never overwrite an in-flight slot!).
        //    The GPU-side wait runs once at the start of the NEXT step (zero critical-path stall!).
        let t_fill0 = std::time::Instant::now();
        if let Some((_, cl, e, ptr, len)) = best_fill {
            let src_pinned = self.is_host_range_pinned(ptr as usize, len);
            let _ =
                tier.try_async_promote_decode_with_looks(layer, e, ptr, len, src_pinned, cl, 2)?;
        }
        tier.unpin_all();
        drop(_hc_pin_guard);
        drop(meta_table);
        if self.hy4_profile && layer == 1 {
            eprintln!(
                "[hy4 moe L1 m={m}] gpu0={} gpu1={} cpu={} ({}p) | part={}us d2h={}us gpu_q={}us cpu_join={}us (pure_cpu={}us) fill={}us tot={}us",
                gpu.exp_ptrs.len(),
                peer_ptrs.len(),
                cpu_jobs.len(),
                cpu_pairs,
                (t_after_part - t_moe_start).as_micros(),
                (t_after_d2h - t_d2h0).as_micros(),
                (t_after_gpu_launch - t_after_d2h).as_micros(),
                (t_after_cpu_join - t_after_gpu_launch).as_micros(),
                cpu_pure_us,
                t_fill0.elapsed().as_micros(),
                t_moe_start.elapsed().as_micros(),
            );
        }
        Ok((self.tensor(vec![m, hidden], out), shared_out))
    }

    #[cfg(all(test, cuda_kernels))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_kernels(
        &self,
        x: &Arc<DeviceBuffer>,
        gpu: &GpuPairs,
        out: &mut DeviceBuffer,
        m: usize,
        hidden: usize,
        limit: f32,
    ) -> Result<usize> {
        self.launch_moe_kernels_with_ffn(x, gpu, out, m, hidden, 0, limit)
    }

    /// Launch GPU0's local resident NVFP4 MoE experts via one async pinned
    /// metadata upload and the unified Blackwell F2FP grouped kernel (identical
    /// to GPU1, zero pageable H2D syncs, zero `k_gather_rows`).
    #[allow(clippy::too_many_arguments)]
    fn launch_moe_kernels_with_ffn(
        &self,
        x: &Arc<DeviceBuffer>,
        gpu: &GpuPairs,
        out: &mut DeviceBuffer,
        m: usize,
        hidden: usize,
        ffn_n: usize,
        limit: f32,
    ) -> Result<usize> {
        let n_pairs = gpu.tokens.len();
        if n_pairs == 0 {
            return Ok(0);
        }
        let n = if ffn_n > 0 {
            ffn_n
        } else {
            self.weight("blk.1.experts.0.gate")
                .or_else(|_| self.weight("blk.0.experts.0.gate"))
                .map(|w| w.rows())
                .unwrap_or(1536)
        };
        check(
            unsafe {
                ffi::lk_local_moe_nvfp4(
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    hidden as i32,
                    n as i32,
                    limit,
                    gpu.exp_ptrs.as_ptr(),
                    gpu.exp_scales.as_ptr(),
                    gpu.exp_first.as_ptr(),
                    gpu.exp_len.as_ptr(),
                    gpu.exp_ptrs.len() as i32,
                    gpu.tokens.as_ptr(),
                    gpu.weights.as_ptr(),
                    n_pairs as i32,
                )
            },
            "local moe nvfp4",
        )?;
        Ok(n_pairs)
    }

    /// All routed (token, expert) pairs of a layer in two kernels, reading
    /// the experts' NVFP4 blobs directly from page-locked host memory.
    pub(crate) fn moe_blob_zero_copy(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
    ) -> Result<TensorHandle> {
        let (mut tokens, mut weights, mut ptrs, mut scales) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let blob = self.weight(&format!("{ep}.blob"))?;
            let CudaWeight::HostPacked { data, .. } = &*blob else {
                return Err(EngineError::Backend(
                    "moe_blob: zero copy needs host blobs".into(),
                ));
            };
            let sc = read_expert_scales(&*self.weight(&format!("{ep}.scales"))?)?;
            for &(t, w) in members {
                tokens.push(t as i32);
                weights.push(w);
                ptrs.push(data.as_ptr());
                scales.extend_from_slice(&sc);
            }
        }
        let n_pairs = tokens.len();
        if n_pairs == 0 {
            return Ok(self.tensor(vec![m, hidden], DeviceBuffer::zeroed(m * hidden)?));
        }
        let rows: Vec<u32> = by_expert.iter().flatten().map(|&(t, _)| t as u32).collect();
        let d_rows = self.host_input_u32(&rows)?;
        let xe = DeviceBuffer::alloc(n_pairs * hidden)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    x.as_ptr(),
                    d_rows.as_ptr() as *const i32,
                    xe.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                )
            },
            "moe gather",
        )?;
        let ptr_bytes: Vec<u8> = ptrs
            .iter()
            .flat_map(|p| (*p as usize).to_ne_bytes())
            .collect();
        let d_ptrs = DeviceBuffer::from_bytes(&ptr_bytes)?;
        let d_sc = DeviceBuffer::from_slice(&scales)?;
        let d_t = DeviceBuffer::from_slice_bytemuck(&tokens)?;
        let d_w = DeviceBuffer::from_slice(&weights)?;
        let n = self.weight(&format!("{prefix}.0.gate"))?.rows();
        let act = DeviceBuffer::alloc(n_pairs * n)?;
        check(
            unsafe {
                ffi::lk_moe_nvfp4_gate_up(
                    xe.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    n as i32,
                    limit,
                )
            },
            "moe gate_up",
        )?;
        let out = DeviceBuffer::zeroed(m * hidden)?;
        check(
            unsafe {
                ffi::lk_moe_nvfp4_down(
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_ptr(),
                    d_t.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    n as i32,
                )
            },
            "moe down",
        )?;
        Ok(self.tensor(vec![m, hidden], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hy4_tc_prefill_dual_gpu(
        &self,
        tier: &ExpertTier,
        scratch: &MoeScratch,
        x: &DeviceBuffer,
        d_x_fp16: Option<&DeviceBuffer>,
        xh: &[f32],
        xh_f16_ptr: *const c_void,
        out: &mut DeviceBuffer,
        peer_launched: &mut Option<i32>,
        peer_dev_opt: Option<i32>,
        m: usize,
        hidden: usize,
        ffn_n: usize,
        limit: f32,
        host_pinned: bool,
        stats: &TcPrefillStats,
    ) -> Result<()> {
        let tc = &scratch.tc;
        let ptc = &scratch.ptc;
        tier.wait_bg_fill_idle();
        let t_tc0 = std::time::Instant::now();
        let hp_flag = i32::from(host_pinned);
        let direct_tc_ok = !self.no_direct_nvfp4_tc && (hidden & 63) == 0 && (ffn_n & 63) == 0;
        if !ptc.is_empty() {
            let pdev = peer_dev_opt.expect("peer device");
            let zero_out = i32::from(peer_launched.is_none());
            if let Some(dx16) = d_x_fp16 {
                if zero_out != 0 {
                    check(
                        unsafe {
                            ffi::lk_peer_moe_tc_prefill_prep_f16(
                                self.options.device,
                                pdev,
                                dx16.as_ptr() as *const c_void,
                                xh_f16_ptr,
                                m as i32,
                                hidden as i32,
                                1,
                                0,
                            )
                        },
                        "peer moe tc prep f16",
                    )?;
                }
            } else {
                check(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep(
                            self.options.device,
                            pdev,
                            x.as_ptr(),
                            xh.as_ptr(),
                            m as i32,
                            hidden as i32,
                            zero_out,
                        )
                    },
                    "peer moe tc prep",
                )?;
            }
            *peer_launched = Some(pdev);
        }
        let main_dev = self.options.device;
        let use_f16_peer_tc = d_x_fp16.is_some();
        let (rc0, rc1) = std::thread::scope(|s| {
            let h1 = if !ptc.is_empty() {
                let pdev = peer_dev_opt.expect("peer device");
                Some(s.spawn(move || {
                    capture_worker_rc(unsafe {
                        if use_f16_peer_tc {
                            ffi::lk_peer_moe_tc_prefill_exec_f16(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                ptc.blobs.as_ptr() as *const *const c_void,
                                ptc.is_host.as_ptr(),
                                ptc.scales.as_ptr(),
                                ptc.first.as_ptr(),
                                ptc.len.as_ptr(),
                                ptc.blobs.len() as i32,
                                ptc.tokens.as_ptr(),
                                ptc.weights.as_ptr(),
                                ptc.tokens.len() as i32,
                            )
                        } else {
                            ffi::lk_peer_moe_tc_prefill_exec(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                ptc.blobs.as_ptr() as *const *const c_void,
                                ptc.is_host.as_ptr(),
                                ptc.scales.as_ptr(),
                                ptc.first.as_ptr(),
                                ptc.len.as_ptr(),
                                ptc.blobs.len() as i32,
                                ptc.tokens.as_ptr(),
                                ptc.weights.as_ptr(),
                                ptc.tokens.len() as i32,
                            )
                        }
                    })
                }))
            } else {
                None
            };
            let r0 = if !tc.is_empty() {
                if let (true, Some(dx16)) = (direct_tc_ok, d_x_fp16) {
                    unsafe {
                        ffi::lk_moe_nvfp4_tc_prefill_f16(
                            dx16.as_ptr() as *const c_void,
                            tc.blobs.as_ptr() as *const *const c_void,
                            tc.is_host.as_ptr(),
                            tc.scales.as_ptr(),
                            tc.first.as_ptr(),
                            tc.len.as_ptr(),
                            tc.blobs.len() as i32,
                            tc.tokens.as_ptr(),
                            tc.weights.as_ptr(),
                            tc.tokens.len() as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            out.as_mut_ptr(),
                        )
                    }
                } else {
                    unsafe {
                        ffi::lk_moe_nvfp4_tc_prefill(
                            x.as_ptr(),
                            tc.blobs.as_ptr() as *const *const c_void,
                            tc.is_host.as_ptr(),
                            tc.scales.as_ptr(),
                            tc.first.as_ptr(),
                            tc.len.as_ptr(),
                            tc.blobs.len() as i32,
                            tc.tokens.as_ptr(),
                            tc.weights.as_ptr(),
                            tc.tokens.len() as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            out.as_mut_ptr(),
                        )
                    }
                }
            } else {
                0
            };
            let r1 = h1
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| (1, "peer thread panicked".into()))
                })
                .unwrap_or_else(|| (0, String::new()));
            (r0, r1)
        });
        check(rc0, "moe tc prefill gpu0")?;
        check_worker(rc1, "moe tc prefill gpu1")?;
        if stats.host_g0 + stats.host_g1 >= 2 {
            let tc_us = t_tc0.elapsed().as_micros() as u64;
            self.decode_split
                .lock()
                .expect("decode_split")
                .observe_tc_host(
                    m,
                    stats.host_g0,
                    stats.host_g1,
                    stats.res_tc_gpu0,
                    stats.res_pairs_gpu0,
                    stats.res_tc_gpu1,
                    stats.res_pairs_gpu1,
                    host_pinned,
                    tc_us,
                );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn join_hy4_cpu_moe_sync(
        &self,
        handle: cpu_pool::CpuJobHandle<'_>,
        is_f16: bool,
        h2d_f16_guard: &mut Option<std::sync::MutexGuard<'_, crate::memory::PinnedHostBuf>>,
        l2_prefetch: &mut L2PrefetchGuard,
        out: &mut DeviceBuffer,
        m: usize,
        hidden: usize,
        cpu_experts: usize,
        cpu_pairs: usize,
    ) -> Result<u64> {
        let cpu_pure_us = if is_f16 {
            let cpu_pure_us = handle.wait_done();
            l2_prefetch.stop();
            self.decode_split
                .lock()
                .expect("decode_split")
                .observe_prefill_cpu(cpu_experts, cpu_pairs, cpu_pure_us);
            let mut h2d_buf = h2d_f16_guard.take().expect("h2d_f16_guard");
            let src_f16 = h2d_buf.as_u16_slice_mut(m * hidden)?;
            let d_cpu_f16 = DeviceBuffer::alloc((m * hidden).div_ceil(2))?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu_f16.as_mut_ptr() as *mut c_void,
                        src_f16.as_ptr() as *const c_void,
                        m * hidden * 2,
                    )
                },
                "moe cpu f16 h2d async",
            )?;
            drop(h2d_buf);
            check(
                unsafe {
                    ffi::lk_add_fp16_inplace(
                        out.as_mut_ptr(),
                        d_cpu_f16.as_ptr() as *const c_void,
                        (m * hidden) as i32,
                    )
                },
                "moe cpu f16 add",
            )?;
            cpu_pure_us
        } else {
            let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let dst = h2d_buf.as_f32_slice_mut(m * hidden)?;
            let cpu_pure_us = handle.join_into_us(dst);
            l2_prefetch.stop();
            if m <= 64 {
                self.decode_split.lock().expect("decode_split").observe_cpu(
                    cpu_experts,
                    cpu_pairs,
                    cpu_pure_us,
                );
            } else {
                self.decode_split
                    .lock()
                    .expect("decode_split")
                    .observe_prefill_cpu(cpu_experts, cpu_pairs, cpu_pure_us);
            }
            let d_cpu = DeviceBuffer::alloc(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu.as_mut_ptr() as *mut c_void,
                        dst.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "moe cpu h2d async",
            )?;
            drop(h2d_buf);
            check(
                unsafe {
                    ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                },
                "moe cpu add",
            )?;
            cpu_pure_us
        };
        self.cpu_expert_us
            .fetch_add(cpu_pure_us, std::sync::atomic::Ordering::Relaxed);
        self.cpu_expert_pairs
            .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
        self.cpu_expert_layers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(cpu_pure_us)
    }

    fn hy4_shared_expert_subchunked(
        &self,
        cur: &TensorHandle,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (m, cur_cols) = cur.try_dims2("hy4_shared_expert_subchunked cur")?;
        const SHEXP_SUB_CHUNK: usize = 2048;
        if m <= SHEXP_SUB_CHUNK || self.graph.mode() != graph::Mode::Idle {
            let sh_gu = self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
            let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
            drop(sh_gu);
            let s_out = self.linear(&act_sh, shared_down_prefix, profile)?;
            drop(act_sh);
            return Ok(s_out);
        }
        let mut out = self.alloc_uninit_matrix(m, cur_cols)?;
        for s0 in (0..m).step_by(SHEXP_SUB_CHUNK) {
            let sub_m = (m - s0).min(SHEXP_SUB_CHUNK);
            let cur_sub = self.slice_rows(cur, s0, sub_m)?;
            let sh_gu = self.linears(&cur_sub, &[shared_gate_prefix, shared_up_prefix], profile)?;
            drop(cur_sub);
            let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
            drop(sh_gu);
            let part = self.linear(&act_sh, shared_down_prefix, profile)?;
            drop(act_sh);
            out = self.copy_rows_into(out, s0, &part)?;
            drop(part);
        }
        Ok(out)
    }

    /// Fast path when all experts of `layer` fit locally in GPU0 VRAM: runs
    /// device-side top-k + GPU-local MoE (`lk_gpu_local_moe_nvfp4[_tc]`) with
    /// zero host route D2H sync.
    #[allow(clippy::too_many_arguments)]
    fn try_hy4_ffn_device_resident(
        &self,
        tier: &Arc<ExpertTier>,
        layer: usize,
        cur: &TensorHandle,
        logits: &TensorHandle,
        latent: &TensorHandle,
        x: &Arc<DeviceBuffer>,
        bias_ptr: *const f32,
        held_ptr: *const i32,
        prior: f32,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        t: usize,
        m: usize,
        hidden: usize,
        e: usize,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let n_out = t * k;
        let can_gpu_moe_small = self.gpu_moe_dispatch
            && m <= 512
            && n_out <= 512
            && self.route_tail_skip == 0
            && !self.hy4_profile
            && tier.is_layer_fully_local(layer, e);
        let ffn_n = self
            .weight(&format!("{experts_prefix}.0.gate"))
            .map(|w| w.rows())
            .unwrap_or(1536);
        let can_gpu_moe_tc = self.gpu_moe_dispatch
            && !can_gpu_moe_small
            && m <= 4096
            && e <= TIER_GRID_EXPERTS
            && !self.no_direct_nvfp4_tc
            && (hidden & 63) == 0
            && (ffn_n & 63) == 0
            && self.graph.mode() == graph::Mode::Idle
            && !self.hy4_profile
            && tier.is_layer_fully_local(layer, e);
        if !can_gpu_moe_small && !can_gpu_moe_tc {
            return Ok(None);
        }
        let Some((d_layer_blobs, d_layer_scales)) =
            self.ensure_layer_gpu_moe_table(tier, layer, experts_prefix, e)?
        else {
            return Ok(None);
        };
        if self.graph.mode() == graph::Mode::Replaying {
            let _ = (logits, latent, x);
            let sh_gu = self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
            let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
            drop(sh_gu);
            let shared_out = self.linear(&act_sh, shared_down_prefix, profile)?;
            drop(act_sh);
            let moe = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hy4_ffn_fused replay".into()))?;
            tier.hits
                .fetch_add(n_out as u64, std::sync::atomic::Ordering::Relaxed);
            let moe = self.linear(&moe, routed_up_prefix, profile)?;
            return Ok(Some((moe, shared_out)));
        }
        let lb = self.buf(logits)?;
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_ffn_fused route",
        )?;
        if self.graph.mode() != graph::Mode::Capturing {
            flush_pending_cpu_moe();
        }
        let sh_gu = self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
        let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
        drop(sh_gu);
        let shared_out = self.linear(&act_sh, shared_down_prefix, profile)?;
        drop(act_sh);

        let out = DeviceBuffer::zeroed(m * hidden)?;
        if can_gpu_moe_small {
            check(
                unsafe {
                    ffi::lk_gpu_local_moe_nvfp4(
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        k as i32,
                        e as i32,
                        d_layer_blobs.as_ptr() as *const *const c_void,
                        d_layer_scales.as_ptr(),
                        d_both.as_ptr() as *const u32,
                        d_both.as_ptr().add(n_out),
                    )
                },
                "gpu local moe nvfp4",
            )?;
        } else {
            check(
                unsafe {
                    ffi::lk_gpu_local_moe_nvfp4_tc(
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        k as i32,
                        e as i32,
                        d_layer_blobs.as_ptr() as *const *const c_void,
                        d_layer_scales.as_ptr(),
                        d_both.as_ptr() as *const u32,
                        d_both.as_ptr().add(n_out),
                    )
                },
                "gpu local moe nvfp4 tc",
            )?;
        }
        drop(d_both);
        tier.hits
            .fetch_add(n_out as u64, std::sync::atomic::Ordering::Relaxed);
        let moe = self.tensor(vec![m, hidden], out);
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        Ok(Some((moe, shared_out)))
    }

    /// Populate zero-allocation CSR expert groups (`scratch.grouped_members`,
    /// `scratch.expert_ranges`) from pinned host route output `rh`, applying
    /// optional decode `tail_skip` pruning. Returns `max_ex`.
    #[allow(clippy::too_many_arguments)]
    fn build_hy4_host_routing(
        &self,
        tier: &ExpertTier,
        scratch: &mut MoeScratch,
        rh: &[u32],
        layer: usize,
        m: usize,
        e: usize,
        k: usize,
    ) -> usize {
        let n_out = m * k;
        scratch.ids.clear();
        scratch.ids.extend_from_slice(&rh[..n_out]);
        scratch.wts.clear();
        scratch.wts.reserve(n_out);
        for &bits in &rh[n_out..2 * n_out] {
            scratch.wts.push(f32::from_bits(bits));
        }

        let mut max_ex = 0usize;
        for &id in &scratch.ids {
            if (id as usize) < e && (id as usize + 1) > max_ex {
                max_ex = id as usize + 1;
            }
        }
        // Lossy decode tail-skip stays strictly restricted to decode/verify (`m * k <= 512`,
        // i.e. `m <= 32`, matching `route_prior`); prefill batches always run exact routing.
        let tail_skip = self.route_tail_skip;
        if tail_skip >= 1 && tail_skip < k && n_out <= 512 {
            let MoeScratch {
                ids,
                wts,
                tail,
                non_tail_gen,
                tail_gen,
                ..
            } = scratch;
            tail.clear();
            tail.resize(n_out, false);
            for tok in 0..m {
                let row = &wts[tok * k..(tok + 1) * k];
                for (j, &wi) in row.iter().enumerate() {
                    let mut rank = 0usize;
                    for (jj, &wj) in row.iter().enumerate() {
                        if wj > wi || (wj == wi && jj < j) {
                            rank += 1;
                        }
                    }
                    tail[tok * k + j] = rank >= tail_skip;
                }
            }
            *tail_gen = tail_gen.wrapping_add(1);
            if *tail_gen == 0 {
                non_tail_gen.fill(0);
                *tail_gen = 1;
            }
            let gen = *tail_gen;
            for i in 0..n_out {
                if !tail[i] {
                    let ex = ids[i] as usize;
                    if ex < max_ex {
                        non_tail_gen[ex] = gen;
                    }
                }
            }
            for i in 0..n_out {
                let ex = ids[i] as usize;
                if ex >= max_ex || tier.is_resident_fast(layer, ex) {
                    continue;
                }
                if non_tail_gen[ex] != gen {
                    ids[i] = u32::MAX;
                    wts[i] = 0.0;
                }
            }
        }

        // Group active (expert -> [(tok, wt)]) with ZERO heap allocations!
        let MoeScratch {
            ids,
            wts,
            exp_head,
            pair_next,
            pair_tok,
            pair_wt,
            active_experts,
            grouped_members,
            expert_ranges,
            ..
        } = scratch;
        pair_next.clear();
        pair_tok.clear();
        pair_wt.clear();
        active_experts.clear();
        for tok in 0..m {
            for j in 0..k {
                let i = tok * k + j;
                let ex = ids[i] as usize;
                if ex < max_ex {
                    let p_idx = pair_tok.len() as i32;
                    let prev = exp_head[ex];
                    if prev < 0 {
                        active_experts.push(ex);
                    }
                    exp_head[ex] = p_idx;
                    pair_next.push(prev);
                    pair_tok.push(tok);
                    pair_wt.push(wts[i]);
                }
            }
        }
        active_experts.sort_unstable();
        grouped_members.clear();
        expert_ranges.clear();
        for &ex in active_experts.iter() {
            let start = grouped_members.len();
            let mut cur_p = exp_head[ex];
            exp_head[ex] = -1;
            while cur_p >= 0 {
                let idx = cur_p as usize;
                grouped_members.push((pair_tok[idx], pair_wt[idx]));
                cur_p = pair_next[idx];
            }
            // Preserve ascending token order inside each expert group.
            let end = grouped_members.len();
            grouped_members[start..end].reverse();
            expert_ranges.push((ex, start, end));
        }
        max_ex
    }

    /// Host-tiered hybrid MoE execution (GPU0 resident + GPU1 peer + dual-GPU
    /// TC/decode PCIe streaming + 40-core NUMA CPU pool with zero-copy doorbell).
    #[allow(clippy::too_many_arguments)]
    fn run_hy4_ffn_host_tiered(
        &self,
        tier: &Arc<ExpertTier>,
        layer: usize,
        cur: &TensorHandle,
        x: Arc<DeviceBuffer>,
        d_x_fp16: Option<DeviceBuffer>,
        mut d2h_buf: std::sync::MutexGuard<'_, crate::memory::PinnedHostBuf>,
        mut scratch: std::sync::MutexGuard<'_, MoeScratch>,
        mut shared_out_opt: Option<TensorHandle>,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        m: usize,
        hidden: usize,
        max_ex: usize,
        limit: f32,
        need_host_x: bool,
        use_pcie_fp16: bool,
        prev_pure_cpu_us: u64,
        t_flush0: Option<std::time::Instant>,
        t_rsync0: Option<std::time::Instant>,
        t_after_rsync: Option<std::time::Instant>,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<(TensorHandle, TensorHandle)> {
        let prof = self.hy4_profile;
        let can_step_fill = tier.begin_layer(layer)?;
        let _tier_pin_guard = PinnedTierGuard(tier.as_ref());
        let host_cache = self.host_expert_cache();
        let mut _hc_pin_guard = crate::host_cache::HostCachePinGuard::new(host_cache.as_deref());
        let mut hc_dynamic_miss = false;
        let meta_table = self.get_expert_meta(experts_prefix, max_ex)?;
        let use_tc_prefill = m >= 16 && !self.no_tc_prefill;
        let peer_dev_opt = tier.peer_device();

        let (
            ffn_n,
            host_pinned,
            res_tc_gpu0,
            res_pairs_gpu0,
            res_tc_gpu1,
            res_pairs_gpu1,
            tc_host_g0,
            tc_host_g1,
            tc_host_count,
            cpu_pairs,
            unrecorded_misses,
            is_decode_promote,
            best_fill,
        ) = {
            let MoeScratch {
                grouped_members,
                expert_ranges,
                gpu,
                peer,
                tc,
                ptc,
                dec_pcie0,
                dec_pcie1,
                miss_lens,
                tc_to_peer,
                cpu_jobs,
                hit_slots,
                ..
            } = &mut *scratch;
            gpu.clear();
            peer.clear();
            tc.clear();
            ptc.clear();
            dec_pcie0.clear();
            dec_pcie1.clear();
            cpu_jobs.clear();
            hit_slots.clear();
            // Restrict async FillWorker promotion & session look tracking strictly to
            // decode / speculative verify (`m <= 8`) so prefill chunks never churn `.prof`
            // or hot decode residency; pick the single hottest missed expert (`looks >= 3`).
            let is_decode_promote = m <= 8;
            if is_decode_promote {
                tier.tick_decode_looks_decay();
            } else if layer <= 1 && m >= 32 {
                tier.maybe_decay_on_new_prompt();
            }
            let max_fills_this_layer = usize::from(is_decode_promote && can_step_fill);
            let mut best_fill: Option<(usize, u32, usize, *const u8, usize)> = None;
            let mut cpu_pairs = 0usize;
            let mut unrecorded_misses = 0u64;

            for &(ex, start, end) in expert_ranges.iter() {
                let members = &grouped_members[start..end];
                let meta = meta_table.experts[ex].as_ref().ok_or_else(|| {
                    EngineError::Backend(format!(
                        "moe_blob: missing host blob for {experts_prefix}.{ex}"
                    ))
                })?;
                let sc = meta.scales;
                let mut resident = tier.lookup_fast(layer, ex);
                let mut resolved_ptr = meta.blob_ptr;
                let mut resolved_len = meta.blob_len;
                let mut perm_ptr = meta.blob_ptr;
                let mut perm_len = meta.blob_len;
                let mut is_dynamic_hc = false;
                if resident.is_none() {
                    if let Some((hp, hl)) =
                        host_cache.as_ref().and_then(|hc| hc.static_get(layer, ex))
                    {
                        let l = hl.min(meta.blob_len);
                        resolved_ptr = hp;
                        resolved_len = l;
                        perm_ptr = hp;
                        perm_len = l;
                    } else if let Some(hc) = &host_cache {
                        let (hp, hl) = hc.get_or_load_pinned(layer, ex)?;
                        resolved_ptr = hp;
                        resolved_len = hl.min(meta.blob_len);
                        is_dynamic_hc = true;
                    }
                    if !self.options.cpu_experts {
                        if is_dynamic_hc {
                            _hc_pin_guard.mark_gpu_dma();
                        }
                        resident = tier.miss(layer, ex, resolved_ptr, resolved_len, true, false)?;
                    }
                }
                match resident {
                    Some(slot) if tier.is_peer(slot) => {
                        if !self.options.cpu_experts {
                            tier.pin(slot);
                        }
                        hit_slots.push(slot);
                        if is_decode_promote {
                            tier.note_decode_look(layer, ex, m, members);
                        }
                        if use_tc_prefill && members.len() >= 16 {
                            ptc.push_expert(tier.ptr(slot) as usize, 0, &sc, members);
                        } else {
                            peer.push_expert(tier.ptr(slot) as usize, 0, &sc, members);
                        }
                    }
                    Some(slot) => {
                        if !self.options.cpu_experts {
                            tier.pin(slot);
                        }
                        hit_slots.push(slot);
                        if is_decode_promote {
                            tier.note_decode_look(layer, ex, m, members);
                        }
                        if use_tc_prefill && members.len() >= 16 {
                            tc.push_expert(tier.ptr(slot) as usize, 0, &sc, members);
                        } else {
                            let p = tier.ptr(slot) as usize;
                            for &(tok, w) in members {
                                gpu.push(tok, w, p, &sc);
                            }
                        }
                    }
                    None => {
                        if is_dynamic_hc {
                            hc_dynamic_miss = true;
                        }
                        cpu_jobs.push((resolved_ptr as usize, sc, start, end));
                        cpu_pairs += members.len();
                        unrecorded_misses += 1;
                        if is_decode_promote {
                            let cl = tier.note_decode_look(layer, ex, m, members);
                            if max_fills_this_layer > 0
                                && cl >= 3
                                && best_fill.is_none_or(|(bm, bcl, _, _, _)| {
                                    (members.len(), cl) > (bm, bcl)
                                })
                            {
                                best_fill = Some((members.len(), cl, ex, perm_ptr, perm_len));
                            }
                        }
                    }
                }
            }

            let ffn_n = if meta_table.ffn_n > 0 {
                meta_table.ffn_n
            } else {
                1536
            };
            let blob_len_est = meta_table
                .experts
                .iter()
                .flatten()
                .next()
                .map(|e| e.blob_len)
                .unwrap_or(0);
            let host_pinned = self.is_host_range_pinned(0, 0)
                || (!cpu_jobs.is_empty()
                    && cpu_jobs
                        .iter()
                        .all(|&(p, _, _, _)| self.is_host_range_pinned(p, blob_len_est)));
            let n_links = if peer_dev_opt.is_some() { 2 } else { 1 };
            let res_tc_gpu0 = tc.blobs.len();
            let res_pairs_gpu0 = tc.tokens.len();
            let res_tc_gpu1 = ptc.blobs.len();
            let res_pairs_gpu1 = ptc.tokens.len();
            let mut tc_host_g0 = 0usize;
            let mut tc_host_g1 = 0usize;

            // Dynamic minmax balancing of host-missed experts between 40-core NUMA CPU
            // and Dual-GPU PCIe TC prefill (`m >= 16`)
            if use_tc_prefill && cpu_jobs.len() >= 2 {
                cpu_jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.3 - j.2));
                miss_lens.clear();
                miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                let k_tc = self
                    .decode_split
                    .lock()
                    .expect("decode_split")
                    .choose_tc_prefill_split(
                        m,
                        miss_lens,
                        res_tc_gpu0,
                        res_pairs_gpu0,
                        res_tc_gpu1,
                        res_pairs_gpu1,
                        n_links,
                        host_pinned,
                        tc_to_peer,
                    )
                    .min(cpu_jobs.len());
                if k_tc > 0 {
                    let mut tc_pairs = 0usize;
                    for (idx, &(blob_ptr, sc, start, end)) in cpu_jobs[..k_tc].iter().enumerate() {
                        let members = &grouped_members[start..end];
                        tc_pairs += members.len();
                        let to_peer =
                            peer_dev_opt.is_some() && tc_to_peer.get(idx).copied().unwrap_or(false);
                        if to_peer {
                            tc_host_g1 += 1;
                            ptc.push_expert(blob_ptr, 1, &sc, members);
                        } else {
                            tc_host_g0 += 1;
                            tc.push_expert(blob_ptr, 1, &sc, members);
                        }
                    }
                    cpu_jobs.drain(..k_tc);
                    cpu_pairs = cpu_pairs.saturating_sub(tc_pairs);
                }
            }
            let tc_host_count = tc_host_g0 + tc_host_g1;

            // Optional decode / mixed-prefill CPU + dual-GPU PCIe hybrid miss splitting
            if !self.no_decode_pcie_split
                && m <= 64
                && cpu_jobs.len() >= 2
                && tc_host_count == 0
                && self.graph.mode() == graph::Mode::Idle
            {
                let unpinned_peer_only = !host_pinned
                    && self.decode_pcie_share_override.is_none()
                    && peer_dev_opt.is_some()
                    && self.enable_unpinned_peer_split
                    && cpu_jobs.len() >= 4;
                if host_pinned || self.decode_pcie_share_override.is_some() || unpinned_peer_only {
                    cpu_jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.3 - j.2));
                    let k_pcie = if let Some(share) = self.decode_pcie_share_override {
                        ((cpu_jobs.len() as f32) * share).round() as usize
                    } else if unpinned_peer_only {
                        miss_lens.clear();
                        miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                        self.decode_split
                            .lock()
                            .expect("decode_split")
                            .choose_k_peer_unpinned(m, miss_lens, peer.blobs.len())
                    } else {
                        miss_lens.clear();
                        miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                        self.decode_split
                            .lock()
                            .expect("decode_split")
                            .choose_k_pcie(m, miss_lens, n_links, host_pinned)
                    }
                    .min(cpu_jobs.len());
                    if k_pcie > 0 {
                        let mut dec_pcie_pairs = 0usize;
                        for (idx, &(blob_ptr, sc, start, end)) in
                            cpu_jobs[..k_pcie].iter().enumerate()
                        {
                            let members = &grouped_members[start..end];
                            dec_pcie_pairs += members.len();
                            let to_peer =
                                unpinned_peer_only || (peer_dev_opt.is_some() && (idx & 1) == 1);
                            if to_peer {
                                dec_pcie1.push_expert(blob_ptr, 1, &sc, members);
                            } else {
                                dec_pcie0.push_expert(blob_ptr, 1, &sc, members);
                            }
                        }
                        cpu_jobs.drain(..k_pcie);
                        cpu_pairs = cpu_pairs.saturating_sub(dec_pcie_pairs);
                        self.pcie_decode_experts
                            .fetch_add(k_pcie as u64, std::sync::atomic::Ordering::Relaxed);
                        self.pcie_decode_pairs
                            .fetch_add(dec_pcie_pairs as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }

            if hc_dynamic_miss {
                if !cpu_jobs.is_empty() {
                    _hc_pin_guard.mark_cpu_pin();
                }
                if tc_host_count > 0 || !dec_pcie0.is_empty() || !dec_pcie1.is_empty() {
                    _hc_pin_guard.mark_gpu_dma();
                }
            }

            (
                ffn_n,
                host_pinned,
                res_tc_gpu0,
                res_pairs_gpu0,
                res_tc_gpu1,
                res_pairs_gpu1,
                tc_host_g0,
                tc_host_g1,
                tc_host_count,
                cpu_pairs,
                unrecorded_misses,
                is_decode_promote,
                best_fill,
            )
        };

        let need_xh_now = !scratch.cpu_jobs.is_empty()
            || !scratch.peer.tokens.is_empty()
            || !scratch.ptc.is_empty()
            || !scratch.dec_pcie1.is_empty();
        if !need_host_x && need_xh_now {
            let need_bytes = if use_pcie_fp16 {
                m * hidden * 2
            } else {
                m * hidden * 4
            };
            if d2h_buf.cap() < need_bytes {
                flush_pending_cpu_moe();
            }
            if let Some(ref dx16) = d_x_fp16 {
                let xh_fill = d2h_buf.as_u16_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            xh_fill.as_mut_ptr() as *mut c_void,
                            dx16.as_ptr() as *const c_void,
                            m * hidden * 2,
                        )
                    },
                    "hy4_ffn_fused latent f16 d2h fallback",
                )?;
            } else {
                let xh_fill = d2h_buf.as_f32_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            xh_fill.as_mut_ptr() as *mut c_void,
                            x.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "hy4_ffn_fused latent d2h fallback",
                )?;
            }
        }
        let (xh, xh_f16): (&[f32], &[u16]) = if use_pcie_fp16 {
            let s: &[u16] = if need_host_x || need_xh_now {
                d2h_buf.as_u16_slice_mut(m * hidden)?
            } else {
                &[]
            };
            (&[], s)
        } else {
            let s: &[f32] = if need_host_x || need_xh_now {
                d2h_buf.as_f32_slice_mut(m * hidden)?
            } else {
                &[]
            };
            (s, &[])
        };

        // Immediately dispatch 40-core NUMA CPU pool NON-BLOCKING (<4us after route sync)!
        let t_after_part = prof.then(std::time::Instant::now);
        // Declare `h2d_f16_guard` BEFORE `sync_cpu` so Rust's reverse drop order always joins
        // worker threads in `CpuJobHandle::drop` before unlocking `cpu_h2d_pinned`.
        let mut h2d_f16_guard = if use_pcie_fp16 && !scratch.cpu_jobs.is_empty() {
            let mut g = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let _ = g.as_u16_slice_mut(m * hidden)?;
            Some(g)
        } else {
            None
        };
        let mut pipelined_cpu: Option<(cpu_pool::CpuJobHandle<'static>, i32, u32)> = None;
        let mut sync_cpu: Option<(cpu_pool::CpuJobHandle<'static>, bool)> = None;
        if !scratch.cpu_jobs.is_empty() {
            let jobs_iter = scratch
                .cpu_jobs
                .iter()
                .map(|&(ptr, sc, s, e)| (ptr, sc, &scratch.grouped_members[s..e]));
            if use_pcie_fp16 {
                let dst_f16_ptr = h2d_f16_guard
                    .as_mut()
                    .expect("h2d_f16_guard")
                    .as_u16_slice_mut(m * hidden)?
                    .as_mut_ptr();
                let handle = unsafe {
                    cpu_pool::NumaExpertPool::global().dispatch_flat_f16_io(
                        xh_f16,
                        jobs_iter,
                        m,
                        hidden,
                        ffn_n,
                        limit,
                        dst_f16_ptr,
                    )
                };
                sync_cpu = Some((handle, true));
            } else {
                let want_pipe =
                    !self.no_cpu_pipeline && self.graph.mode() == graph::Mode::Idle && m <= 64;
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
                        cpu_pool::NumaExpertPool::global().dispatch_flat_into(
                            xh,
                            jobs_iter,
                            m,
                            hidden,
                            ffn_n,
                            limit,
                            Some(h_out),
                            Some((h_flag, ring_seq)),
                        )
                    };
                    pipelined_cpu = Some((handle, ring_slot, ring_seq));
                } else {
                    let handle = unsafe {
                        cpu_pool::NumaExpertPool::global()
                            .dispatch_flat_into(xh, jobs_iter, m, hidden, ffn_n, limit, None, None)
                    };
                    sync_cpu = Some((handle, false));
                }
            }
        }
        let t_after_cpu_disp = prof.then(std::time::Instant::now);

        let mut out = DeviceBuffer::zeroed(m * hidden)?;

        // Launch GPU1 Compute Peer NON-BLOCKING (overlaps with CPU + GPU0!)
        let xh_f16_ptr = if xh_f16.is_empty() {
            std::ptr::null()
        } else {
            xh_f16.as_ptr() as *const c_void
        };
        let mut peer_launched = if !scratch.peer.tokens.is_empty() {
            let pdev = tier.peer_device().expect("peer device");
            let peer = &scratch.peer;
            if let Some(ref dx16) = d_x_fp16 {
                check(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep_f16(
                            self.options.device,
                            pdev,
                            dx16.as_ptr() as *const c_void,
                            xh_f16_ptr,
                            m as i32,
                            hidden as i32,
                            1,
                            1,
                        )
                    },
                    "peer moe tc prep f16 (with peer_tokens)",
                )?;
                check(
                    unsafe {
                        ffi::lk_peer_moe_launch_prepared_f16(
                            self.options.device,
                            pdev,
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            i32::from(scratch.ptc.is_empty()),
                            peer.blobs.as_ptr() as *const *const c_void,
                            peer.scales.as_ptr(),
                            peer.first.as_ptr(),
                            peer.len.as_ptr(),
                            peer.blobs.len() as i32,
                            peer.tokens.as_ptr(),
                            peer.weights.as_ptr(),
                            peer.tokens.len() as i32,
                        )
                    },
                    "peer moe launch f16",
                )?;
            } else {
                check(
                    unsafe {
                        ffi::lk_peer_moe_launch_host_x(
                            self.options.device,
                            pdev,
                            xh.as_ptr(),
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            peer.blobs.as_ptr() as *const *const c_void,
                            peer.scales.as_ptr(),
                            peer.first.as_ptr(),
                            peer.len.as_ptr(),
                            peer.blobs.len() as i32,
                            peer.tokens.as_ptr(),
                            peer.weights.as_ptr(),
                            peer.tokens.len() as i32,
                        )
                    },
                    "peer moe launch",
                )?;
            }
            Some(pdev)
        } else {
            None
        };
        let t_after_peer = prof.then(std::time::Instant::now);

        // Launch GPU0 Local Experts NON-BLOCKING (overlaps with CPU + GPU1!)
        if !scratch.gpu.tokens.is_empty() {
            self.launch_moe_kernels_with_ffn(&x, &scratch.gpu, &mut out, m, hidden, ffn_n, limit)?;
        }

        // Dual-GPU Concurrent Large-M Prefill Tensor Core Pipeline (reuses pinned `xh`/`xh_f16`!)
        if !scratch.tc.is_empty() || !scratch.ptc.is_empty() {
            let tc_stats = TcPrefillStats {
                host_g0: tc_host_g0,
                host_g1: tc_host_g1,
                res_tc_gpu0,
                res_pairs_gpu0,
                res_tc_gpu1,
                res_pairs_gpu1,
            };
            self.launch_hy4_tc_prefill_dual_gpu(
                tier,
                &scratch,
                &x,
                d_x_fp16.as_ref(),
                xh,
                xh_f16_ptr,
                &mut out,
                &mut peer_launched,
                peer_dev_opt,
                m,
                hidden,
                ffn_n,
                limit,
                host_pinned,
                &tc_stats,
            )?;
        }

        // Dual-GPU concurrent decode / mixed-prefill PCIe hybrid streaming
        if !scratch.dec_pcie0.is_empty() || !scratch.dec_pcie1.is_empty() {
            let hp_flag = i32::from(host_pinned);
            let dec_pcie0 = &scratch.dec_pcie0;
            let dec_pcie1 = &scratch.dec_pcie1;
            if !dec_pcie1.is_empty() {
                let pdev = peer_dev_opt.expect("peer device");
                let zero_out = i32::from(peer_launched.is_none());
                check(
                    unsafe {
                        ffi::lk_peer_moe_decode_prep(
                            self.options.device,
                            pdev,
                            x.as_ptr(),
                            xh.as_ptr(),
                            m as i32,
                            hidden as i32,
                            zero_out,
                        )
                    },
                    "peer moe decode prep",
                )?;
                peer_launched = Some(pdev);
            }
            let main_dev = self.options.device;
            let (rc0, rc1) = std::thread::scope(|s| {
                let h1 = if !dec_pcie1.is_empty() {
                    let pdev = peer_dev_opt.expect("peer device");
                    Some(s.spawn(move || {
                        capture_worker_rc(unsafe {
                            ffi::lk_peer_moe_nvfp4_stream(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                dec_pcie1.blobs.as_ptr() as *const *const c_void,
                                dec_pcie1.scales.as_ptr(),
                                dec_pcie1.first.as_ptr(),
                                dec_pcie1.len.as_ptr(),
                                dec_pcie1.blobs.len() as i32,
                                dec_pcie1.tokens.as_ptr(),
                                dec_pcie1.weights.as_ptr(),
                                dec_pcie1.tokens.len() as i32,
                            )
                        })
                    }))
                } else {
                    None
                };
                let r0 = if !dec_pcie0.is_empty() {
                    unsafe {
                        ffi::lk_local_moe_nvfp4_stream(
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            dec_pcie0.blobs.as_ptr() as *const *const c_void,
                            dec_pcie0.scales.as_ptr(),
                            dec_pcie0.first.as_ptr(),
                            dec_pcie0.len.as_ptr(),
                            dec_pcie0.blobs.len() as i32,
                            dec_pcie0.tokens.as_ptr(),
                            dec_pcie0.weights.as_ptr(),
                            dec_pcie0.tokens.len() as i32,
                        )
                    }
                } else {
                    0
                };
                let r1 = h1
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| (1, "peer thread panicked".into()))
                    })
                    .unwrap_or_else(|| (0, String::new()));
                (r0, r1)
            });
            check(rc0, "local moe decode pcie stream")?;
            check_worker(rc1, "peer moe decode pcie stream")?;
        }

        // Deferred Shared Expert for `m > 64` (`P-1b`): enqueued on GPU0 AFTER CPU MoE
        // dispatch & GPU0/GPU1 TC pipelines so Shared Expert overlaps 100% with CPU wait!
        let shared_out = match shared_out_opt.take() {
            Some(s) => s,
            None => self.hy4_shared_expert_subchunked(
                cur,
                shared_gate_prefix,
                shared_up_prefix,
                shared_down_prefix,
                profile,
            )?,
        };

        // GPU0 L2 Cache Read-Ahead during GPU0's idle wait behind CPU MoE
        let mut l2_prefetch = L2PrefetchGuard::new();
        if (pipelined_cpu.is_some() || sync_cpu.is_some())
            && scratch.tc.is_empty()
            && scratch.ptc.is_empty()
            && m <= 64
        {
            self.begin_l2_prefetch_next_layer(layer, &mut l2_prefetch);
        }

        // Join GPU1 Compute Peer BEFORE waiting on CPU doorbell!
        if let Some(pdev) = peer_launched {
            if use_pcie_fp16 {
                check(
                    unsafe {
                        ffi::lk_peer_moe_join_f16(
                            self.options.device,
                            pdev,
                            out.as_mut_ptr(),
                            (m * hidden) as i32,
                        )
                    },
                    "peer moe join f16",
                )?;
            } else {
                check(
                    unsafe {
                        ffi::lk_peer_moe_join(
                            self.options.device,
                            pdev,
                            out.as_mut_ptr(),
                            (m * hidden) as i32,
                        )
                    },
                    "peer moe join",
                )?;
            }
        }

        // Queue zero-copy GPU doorbell wait + add (NON-BLOCKING to host!) or sync fallback
        let mut sync_pure_cpu_us = 0u64;
        if let Some((handle, ring_slot, ring_seq)) = pipelined_cpu {
            check(
                unsafe {
                    ffi::lk_cpu_moe_ring_wait_and_add(
                        ring_slot,
                        ring_seq,
                        out.as_mut_ptr(),
                        (m * hidden) as i32,
                    )
                },
                "cpu moe ring wait_and_add",
            )?;
            *PENDING_CPU_MOE.lock().expect("pending cpu moe") = Some(PendingCpuMoe {
                handle,
                is_decode: m <= 8,
                cpu_experts: scratch.cpu_jobs.len(),
                cpu_pairs,
                cpu_expert_us: Arc::clone(&self.cpu_expert_us),
                cpu_expert_pairs: Arc::clone(&self.cpu_expert_pairs),
                cpu_expert_layers: Arc::clone(&self.cpu_expert_layers),
                decode_split: Some(Arc::clone(&self.decode_split)),
                stq_decode_calib: None,
            });
            HAS_PENDING_CPU_MOE.store(true, std::sync::atomic::Ordering::Release);
        } else if let Some((handle, is_f16)) = sync_cpu {
            sync_pure_cpu_us = self.join_hy4_cpu_moe_sync(
                handle,
                is_f16,
                &mut h2d_f16_guard,
                &mut l2_prefetch,
                &mut out,
                m,
                hidden,
                scratch.cpu_jobs.len(),
                cpu_pairs,
            )?;
        }
        let t_after_gpu_q = prof.then(std::time::Instant::now);

        // Batch-update LRU heat (decode only) + pin slots, then queue at most 1
        // non-blocking background promotion for the hottest missed expert (`looks >= 3`).
        let n_gpu0 = scratch.gpu.exp_ptrs.len() + scratch.tc.blobs.len();
        let n_gpu1 = scratch.peer.blobs.len() + scratch.ptc.blobs.len();
        let n_cpu = scratch.cpu_jobs.len();
        if is_decode_promote {
            tier.record_hits_and_pin_batch(&scratch.hit_slots);
        } else {
            tier.pin_only_and_count_hits(&scratch.hit_slots, &[]);
        }
        if unrecorded_misses > 0 {
            tier.misses
                .fetch_add(unrecorded_misses, std::sync::atomic::Ordering::Relaxed);
        }
        if tc_host_count == 0 {
            if let Some((_, cl, ex, ptr, len)) = best_fill {
                let src_pinned = self.is_host_range_pinned(ptr as usize, len);
                let _ = tier
                    .try_async_promote_decode_with_looks(layer, ex, ptr, len, src_pinned, cl, 2)?;
            }
        }
        tier.unpin_all();
        drop(_hc_pin_guard);
        drop(meta_table);
        drop(scratch);
        drop(d2h_buf);
        drop(x);

        if prof {
            #[derive(Default)]
            struct DecProf {
                layers: usize,
                miss_layers: usize,
                gpu0_exp: usize,
                gpu1_exp: usize,
                tc_host_exp: usize,
                cpu_exp: usize,
                cpu_pairs: usize,
                flush_us: u64,
                pure_cpu_us: u64,
                rsync_us: u64,
                rsync_miss_us: u64,
                rsync_hit_us: u64,
                prev_missed: bool,
                part_us: u64,
                cpu_disp_us: u64,
                peer_us: u64,
                gpu_q_us: u64,
                fill_us: u64,
            }
            static DEC_PROF: Mutex<Option<DecProf>> = Mutex::new(None);
            let mut g = DEC_PROF.lock().unwrap();
            let st = g.get_or_insert_with(DecProf::default);
            if layer == 1 {
                *st = DecProf::default();
            }
            let flush_u = (t_rsync0.unwrap() - t_flush0.unwrap()).as_micros() as u64;
            let rsync_u = (t_after_rsync.unwrap() - t_rsync0.unwrap()).as_micros() as u64;
            let part_u = (t_after_part.unwrap() - t_after_rsync.unwrap()).as_micros() as u64;
            let disp_u = (t_after_cpu_disp.unwrap() - t_after_part.unwrap()).as_micros() as u64;
            let peer_u = (t_after_peer.unwrap() - t_after_cpu_disp.unwrap()).as_micros() as u64;
            let gq_u = (t_after_gpu_q.unwrap() - t_after_peer.unwrap()).as_micros() as u64;
            let fill_u = t_after_gpu_q.unwrap().elapsed().as_micros() as u64;
            st.layers += 1;
            if n_cpu > 0 {
                st.miss_layers += 1;
            }
            st.gpu0_exp += n_gpu0;
            st.gpu1_exp += n_gpu1;
            st.tc_host_exp += tc_host_count;
            st.cpu_exp += n_cpu;
            st.cpu_pairs += cpu_pairs;
            st.flush_us += flush_u;
            st.pure_cpu_us += prev_pure_cpu_us + sync_pure_cpu_us;
            st.rsync_us += rsync_u;
            if st.prev_missed {
                st.rsync_miss_us += rsync_u;
            } else {
                st.rsync_hit_us += rsync_u;
            }
            st.prev_missed = n_cpu > 0;
            st.part_us += part_u;
            st.cpu_disp_us += disp_u;
            st.peer_us += peer_u;
            st.gpu_q_us += gq_u;
            st.fill_us += fill_u;
            if layer == 41 {
                eprintln!(
                    "[hy4 moe-dec T={m}] L={} missL={} exp(g0={} g1={} tch={} cpu={} {}p) | flush={:.2}ms (pure_cpu={:.2}ms) rsync={:.2}ms (hit={:.2} miss={:.2}) part={:.2}ms disp={:.2}ms peer={:.2}ms gq={:.2}ms fill={:.2}ms",
                    st.layers,
                    st.miss_layers,
                    st.gpu0_exp,
                    st.gpu1_exp,
                    st.tc_host_exp,
                    st.cpu_exp,
                    st.cpu_pairs,
                    st.flush_us as f64 / 1000.0,
                    st.pure_cpu_us as f64 / 1000.0,
                    st.rsync_us as f64 / 1000.0,
                    st.rsync_hit_us as f64 / 1000.0,
                    st.rsync_miss_us as f64 / 1000.0,
                    st.part_us as f64 / 1000.0,
                    st.cpu_disp_us as f64 / 1000.0,
                    st.peer_us as f64 / 1000.0,
                    st.gpu_q_us as f64 / 1000.0,
                    st.fill_us as f64 / 1000.0,
                );
            }
        }

        let moe = self.tensor(vec![m, hidden], out);
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        Ok((moe, shared_out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_ffn_fused_impl(
        &self,
        cur: &TensorHandle,
        gate_inp_prefix: &str,
        bias_prefix: &str,
        routed_down_prefix: &str,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let Some(tier) = self.expert_tier.lock().expect("tier").clone() else {
            return Ok(None);
        };
        if cur.try_dims2("hy4_ffn_fused cur")?.0 > 64 && self.graph.mode() == graph::Mode::Idle {
            self.evict_dfly_graphs();
        }
        // 1. Enqueue ONLY router logits + latent projection FIRST (both tiny)
        //    so routing + latent D2H complete BEFORE the heavier shared expert!
        let logits = self.linear(cur, gate_inp_prefix, profile)?;
        let (t, e) = logits.try_dims2("hy4_ffn_fused logits")?;
        if e > TIER_GRID_EXPERTS || k == 0 || k > 32 || k > e {
            return Ok(None);
        }
        let latent = self.linear(cur, routed_down_prefix, profile)?;
        let (m, hidden) = latent.try_dims2("hy4_ffn_fused latent")?;
        let x = Arc::clone(self.buf(&latent)?);

        let bias_w = self.weight(bias_prefix).ok();
        let bias_ptr = match bias_w.as_deref() {
            Some(CudaWeight::F32 { data, cols, .. }) if *cols == e => data.as_ptr(),
            _ => std::ptr::null(),
        };
        let layer: usize = experts_prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let prior = self.route_prior;
        let held_buf;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let held = tier.held_experts(layer, e);
            let hi: Vec<i32> = held.iter().map(|&h| if h { 1 } else { -1 }).collect();
            held_buf = self.host_input_i32(&hi)?;
            held_buf.as_ptr() as *const i32
        } else {
            std::ptr::null()
        };

        if let Some(res) = self.try_hy4_ffn_device_resident(
            &tier,
            layer,
            cur,
            &logits,
            &latent,
            &x,
            bias_ptr,
            held_ptr,
            prior,
            routed_up_prefix,
            shared_gate_prefix,
            shared_up_prefix,
            shared_down_prefix,
            experts_prefix,
            t,
            m,
            hidden,
            e,
            k,
            router_sigmoid,
            normalize,
            scale,
            limit,
            profile,
        )? {
            return Ok(Some(res));
        }

        // 2. Launch device-side top-k + queue BOTH async pinned D2H copies
        //    (route ids/weights + latent x) + record ONE event — NON-BLOCKING!
        let n_out = t * k;
        let lb = self.buf(&logits)?;
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_ffn_fused route",
        )?;
        drop(logits);

        let need_host_x = !tier.is_layer_fully_local(layer, e);
        let use_pcie_fp16 = m > 64 && !self.no_pcie_fp16;
        let d_x_fp16 = if use_pcie_fp16 {
            let buf = DeviceBuffer::alloc((m * hidden).div_ceil(2))?;
            check(
                unsafe {
                    ffi::lk_f32_to_fp16(
                        x.as_ptr(),
                        buf.as_mut_ptr() as *mut c_void,
                        (m * hidden) as i32,
                    )
                },
                "hy4_ffn_fused x f32->f16",
            )?;
            Some(buf)
        } else {
            None
        };
        let mut route_buf = self.route_pinned.lock().expect("route pinned");
        let mut d2h_buf = self.cpu_d2h_pinned.lock().expect("d2h pinned");
        let need_d2h_bytes = if use_pcie_fp16 {
            m * hidden * 2
        } else {
            m * hidden * 4
        };
        if route_buf.cap() < 2 * n_out * 4 || (need_host_x && d2h_buf.cap() < need_d2h_bytes) {
            flush_pending_cpu_moe();
        }
        let rh = route_buf.as_u32_slice_mut(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    rh.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "hy4_ffn_fused route d2h async",
        )?;
        if need_host_x {
            if let Some(ref dx16) = d_x_fp16 {
                let xh_dst = d2h_buf.as_u16_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_d2h_async(
                            xh_dst.as_mut_ptr() as *mut c_void,
                            dx16.as_ptr() as *const c_void,
                            m * hidden * 2,
                        )
                    },
                    "hy4_ffn_fused latent f16 d2h async",
                )?;
            } else {
                let xh_dst = d2h_buf.as_f32_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_d2h_async(
                            xh_dst.as_mut_ptr() as *mut c_void,
                            x.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "hy4_ffn_fused latent d2h async",
                )?;
            }
        }
        let mut route_seq = 0u32;
        if !self.no_hy4_doorbell {
            check(
                unsafe { ffi::lk_cuda_route_doorbell_record(&mut route_seq) },
                "hy4_ffn_fused route doorbell record",
            )?;
        } else {
            check(
                unsafe { ffi::lk_cuda_route_event_record() },
                "hy4_ffn_fused route event record",
            )?;
        }

        // 3. For decode (`m <= 64`), enqueue the shared expert on GPU0 BEFORE awaiting
        //    the route doorbell so GPU0 hides host doorbell wait latency. For large-batch
        //    prefill (`m > 64`, `P-1b`), defer the shared expert until AFTER `NumaExpertPool`
        //    async dispatch + GPU0/GPU1 TC pipeline launch so 40-core CPU MoE starts immediately
        //    after `x` D2H and overlaps 100% with GPU0 Shared Expert + TC prefill!
        let shared_out_opt = if m <= 64 {
            Some(self.hy4_shared_expert_subchunked(
                cur,
                shared_gate_prefix,
                shared_up_prefix,
                shared_down_prefix,
                profile,
            )?)
        } else {
            None
        };

        // 4. Join any in-flight pipelined CPU MoE from layer L-1 BEFORE blocking
        //    on layer L's route + latent D2H event (guarantees GPU0 never stalls
        //    on layer L-1's doorbell flag!).
        let prof = self.hy4_profile;
        let t_flush0 = prof.then(std::time::Instant::now);
        let prev_pure_cpu_us = flush_pending_cpu_moe();
        let t_rsync0 = prof.then(std::time::Instant::now);
        if !self.no_hy4_doorbell {
            check(
                unsafe { ffi::lk_cuda_route_doorbell_wait(route_seq) },
                "hy4_ffn_fused route doorbell wait",
            )?;
        } else {
            check(
                unsafe { ffi::lk_cuda_route_event_sync() },
                "hy4_ffn_fused route event sync",
            )?;
        }
        let t_after_rsync = prof.then(std::time::Instant::now);
        drop(d_both);

        // 5. Build zero-alloc CSR routing groups and execute the host-tiered MoE path.
        let mut scratch = self.moe_scratch.lock().expect("moe_scratch");
        let max_ex = self.build_hy4_host_routing(&tier, &mut scratch, rh, layer, m, e, k);
        drop(route_buf);
        drop(latent);

        let res = self.run_hy4_ffn_host_tiered(
            &tier,
            layer,
            cur,
            x,
            d_x_fp16,
            d2h_buf,
            scratch,
            shared_out_opt,
            routed_up_prefix,
            shared_gate_prefix,
            shared_up_prefix,
            shared_down_prefix,
            experts_prefix,
            m,
            hidden,
            max_ex,
            limit,
            need_host_x,
            use_pcie_fp16,
            prev_pure_cpu_us,
            t_flush0,
            t_rsync0,
            t_after_rsync,
            profile,
        )?;
        Ok(Some(res))
    }
}
