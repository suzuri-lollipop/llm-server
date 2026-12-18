//! Hybrid CPU/GPU expert tiering, dynamic split tracker, async background fill/prefetch, and L2 prefetch guard.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::Mutex;

use engine_core::Result;

use crate::cpu_pool;
use crate::ffi;
use crate::memory::{
    check, upload_async_with, DeviceBuffer, PeerSlots, PinnedHostBuf, UPLOAD_ASYNC_DIRECT_MAX,
};
use crate::CudaWeight;

/// Adaptive estimator for decode/verify & prefill CPU vs dual-GPU PCIe hybrid miss splitting.
pub(crate) struct DecodeSplitTracker {
    pub(crate) cpu_us_per_exp: f32,
    pub(crate) cpu_us_per_pair: f32,
    /// Large-batch prefill (`m > 64`) CPU cost model (8-wide AVX2 amortized over many experts).
    pub(crate) prefill_cpu_us_per_exp: f32,
    pub(crate) prefill_cpu_us_per_pair: f32,
    /// Estimated GPU-resident TC expert fixed launch+tile overhead (µs).
    pub(crate) res_tc_us: f32,
    /// Estimated GPU-resident TC expert compute cost per `(token, expert)` pair (µs).
    pub(crate) res_tc_us_per_pair: f32,
    pub(crate) pcie_us_pinned: f32,
    pub(crate) pcie_us_unpinned: f32,
    /// Unpinned GPU1 (`peer_dev`) decode/verify staging (`fast_stage_memcpy_nt` + Gen3 x16 DMA).
    pub(crate) peer_unpinned_us: f32,
}

impl Default for DecodeSplitTracker {
    fn default() -> Self {
        Self {
            cpu_us_per_exp: 32.0,
            cpu_us_per_pair: 14.0,
            prefill_cpu_us_per_exp: 80.0,
            prefill_cpu_us_per_pair: 4.5,
            // Batched direct NVFP4 TC runs all resident experts in 2 launches (~14us + ~0.35us/pair).
            res_tc_us: 14.0,
            res_tc_us_per_pair: 0.35,
            // Direct zero-copy Gen3 x16 DMA (~3.80 MiB / 11.5 GB/s ≈ 330 µs) when `--pin-experts` is set.
            pcie_us_pinned: 320.0,
            // Unpinned host RAM -> pinned staging memcpy + Gen3 x16 DMA (dynamically refined by observe_tc_host).
            pcie_us_unpinned: 950.0,
            peer_unpinned_us: 580.0,
        }
    }
}

impl DecodeSplitTracker {
    /// Choose how many of the largest-`m_e` missed experts (sorted descending by
    /// member count) should stream to Dual-GPU TC prefill (`m > 16`) and which GPU
    /// (`false` = GPU0, `true` = GPU1 peer) each offloaded expert goes to, minimizing
    /// `max(T_cpu, T_gpu0, T_gpu1)` while accounting for asymmetric GPU0/GPU1 resident TC load.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn choose_tc_prefill_split(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        res_tc_gpu0: usize,
        res_pairs_gpu0: usize,
        res_tc_gpu1: usize,
        res_pairs_gpu1: usize,
        n_links: usize,
        host_pinned: bool,
        out_to_peer: &mut Vec<bool>,
    ) -> usize {
        out_to_peer.clear();
        let n_miss = miss_lens_desc.len();
        if m <= 16 || n_miss < 2 || n_links == 0 {
            return 0;
        }
        // Keep decode & mixed decode+prefill steps (`m <= 64`) on zero-copy doorbell
        // `pipelined_cpu` so TC prefill never stalls GPU0's `g_stream` behind PCIe DMA!
        if m <= 64 {
            return 0;
        }
        // Only offload heavy experts (`m_e >= 12`) where GPU TC amortizes FP16 dequant+GEMM.
        let eligible = miss_lens_desc.iter().take_while(|&&len| len >= 12).count();
        if eligible == 0 {
            return 0;
        }
        let pcie_unit = if host_pinned {
            self.pcie_us_pinned
        } else {
            self.pcie_us_unpinned
        };
        let exp_cost = |len: usize| -> f32 {
            if m > 64 {
                self.prefill_cpu_us_per_exp + self.prefill_cpu_us_per_pair * (len as f32)
            } else {
                let passes = len.div_ceil(8) as f32;
                self.cpu_us_per_exp * passes + self.cpu_us_per_pair * (len as f32)
            }
        };
        let mut rem_cpu: f32 = miss_lens_desc.iter().map(|&l| exp_cost(l)).sum();
        let mut gpu0_t = (res_tc_gpu0 as f32) * self.res_tc_us
            + (res_pairs_gpu0 as f32) * self.res_tc_us_per_pair;
        let mut gpu1_t = if n_links >= 2 {
            (res_tc_gpu1 as f32) * self.res_tc_us
                + (res_pairs_gpu1 as f32) * self.res_tc_us_per_pair
        } else {
            0.0
        };
        let base_gpu = gpu0_t.max(gpu1_t);
        if rem_cpu <= base_gpu + pcie_unit * 0.5 {
            return 0;
        }
        let mut k_tc = 0usize;
        while k_tc < eligible {
            let cur = rem_cpu.max(gpu0_t.max(gpu1_t));
            let to_peer = n_links >= 2 && gpu1_t < gpu0_t;
            let next_g0 = if to_peer { gpu0_t } else { gpu0_t + pcie_unit };
            let next_g1 = if to_peer { gpu1_t + pcie_unit } else { gpu1_t };
            let next_cpu = (rem_cpu - exp_cost(miss_lens_desc[k_tc])).max(0.0);
            let next = next_cpu.max(next_g0.max(next_g1));
            if next + 25.0 < cur {
                out_to_peer.push(to_peer);
                gpu0_t = next_g0;
                gpu1_t = next_g1;
                rem_cpu = next_cpu;
                k_tc += 1;
            } else {
                break;
            }
        }
        k_tc
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_tc_host(
        &mut self,
        _m: usize,
        host_g0: usize,
        host_g1: usize,
        res_g0: usize,
        res_pairs_g0: usize,
        res_g1: usize,
        res_pairs_g1: usize,
        host_pinned: bool,
        us: u64,
    ) {
        let max_host = host_g0.max(host_g1);
        if max_host < 2 || us == 0 || us > 2_000_000 {
            return;
        }
        // When `host_pinned`, `run_tc_prefill_pipeline` launches zero-copy async DMA +
        // compute on `g_stream` and returns in ~2ms CPU time without syncing; do NOT
        // let host enqueue time poison `pcie_us_pinned` (keep calibrated Gen3 x16 DMA ~320us).
        if host_pinned {
            return;
        }
        let (busier_res, busier_pairs) = if host_g1 >= host_g0 {
            (res_g1, res_pairs_g1)
        } else {
            (res_g0, res_pairs_g0)
        };
        let est_res_us =
            (busier_res as f32) * self.res_tc_us + (busier_pairs as f32) * self.res_tc_us_per_pair;
        let host_us = ((us as f32) - est_res_us).max((us as f32) * 0.4);
        let per_link = host_us / (max_host as f32);
        let alpha = 0.12f32;
        self.pcie_us_unpinned =
            (self.pcie_us_unpinned * (1.0 - alpha) + per_link * alpha).clamp(350.0, 2500.0);
    }

    pub(crate) fn observe_prefill_cpu(&mut self, n_exp: usize, n_pairs: usize, actual_us: u64) {
        if n_exp < 8 || n_pairs == 0 || actual_us == 0 || actual_us > 2_000_000 {
            return;
        }
        let pred = (self.prefill_cpu_us_per_exp * (n_exp as f32)
            + self.prefill_cpu_us_per_pair * (n_pairs as f32))
            .max(1.0);
        let ratio = ((actual_us as f32) / pred).clamp(0.5, 2.0);
        let alpha = 0.12f32;
        let scale = 1.0 - alpha + alpha * ratio;
        self.prefill_cpu_us_per_exp = (self.prefill_cpu_us_per_exp * scale).clamp(25.0, 250.0);
        self.prefill_cpu_us_per_pair = (self.prefill_cpu_us_per_pair * scale).clamp(1.0, 20.0);
    }

    /// Choose how many of the largest-`m_e` missed experts (sorted descending by
    /// member count) should stream over PCIe across `n_links` GPUs to minimize
    /// `max(cpu_us, pcie_us)`.
    pub(crate) fn choose_k_pcie(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        n_links: usize,
        host_pinned: bool,
    ) -> usize {
        let n_miss = miss_lens_desc.len();
        // Keep mixed decode+prefill steps (`m >= 12`) 100% on zero-copy doorbell `pipelined_cpu`
        // so `dec_pcie` never blocks the next layer's attention behind synchronous `g_stream` DMA!
        if m >= 12 || n_miss < 2 || n_links == 0 || !host_pinned {
            return 0;
        }
        let pcie_unit = self.pcie_us_pinned;
        let total_pairs: usize = miss_lens_desc.iter().sum();
        let est_cpu = |e: usize, p: usize| -> f32 {
            if e == 0 {
                0.0
            } else {
                self.cpu_us_per_exp * (e as f32) + self.cpu_us_per_pair * (p as f32)
            }
        };
        // Only split heavy multi-stream decode misses onto `g_stream` PCIe when CPU miss
        // work genuinely dominates `g_stream` overlap (`est_cpu > 3.5 * pcie_unit`).
        if est_cpu(n_miss, total_pairs) <= pcie_unit * 3.50 {
            return 0;
        }
        let mut k_pcie = 0usize;
        let mut cpu_exp = n_miss;
        let mut cpu_pairs = total_pairs;
        let max_pcie = (n_links * 2).min(n_miss);
        let est_pcie = |k: usize| -> f32 {
            if k == 0 {
                0.0
            } else {
                (k.div_ceil(n_links) as f32) * pcie_unit
            }
        };
        while k_pcie < max_pcie {
            let cur = est_cpu(cpu_exp, cpu_pairs).max(est_pcie(k_pcie));
            let step = n_links.min(max_pcie - k_pcie);
            let removed_pairs: usize = miss_lens_desc[k_pcie..k_pcie + step].iter().sum();
            let next_cpu = est_cpu(cpu_exp - step, cpu_pairs - removed_pairs);
            let next_pcie = est_pcie(k_pcie + step);
            let next = next_cpu.max(next_pcie);
            if next + 25.0 < cur {
                k_pcie += step;
                cpu_exp -= step;
                cpu_pairs -= removed_pairs;
            } else {
                break;
            }
        }
        k_pcie
    }

    /// Choose how many of the heaviest-`m_e` missed experts (`1..=2`) to offload
    /// exclusively to GPU1 (`peer_dev`) via unpinned AVX2-NT pinned staging during
    /// decode/verify (`m <= 32`) when `--pin-experts` is NOT set and the opt-in
    /// `LK_UNPINNED_PEER_SPLIT=1` flag is enabled. Disabled by default because
    /// staging 3.80 MiB host blobs competes with the 40-core `NumaExpertPool` for
    /// DDR4 bandwidth on dual-socket Xeon systems.
    pub(crate) fn choose_k_peer_unpinned(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        peer_res_experts: usize,
    ) -> usize {
        let n_miss = miss_lens_desc.len();
        if m == 0 || m > 32 || n_miss < 4 {
            return 0;
        }
        let total_pairs: usize = miss_lens_desc.iter().sum();
        let est_cpu = |e: usize, p: usize| -> f32 {
            if e == 0 {
                0.0
            } else {
                self.cpu_us_per_exp * (e as f32) + self.cpu_us_per_pair * (p as f32)
            }
        };
        let gpu1_base = (peer_res_experts as f32) * 16.0 + 60.0;
        if est_cpu(n_miss, total_pairs) <= gpu1_base + self.peer_unpinned_us + 200.0 {
            return 0;
        }
        let mut k_peer = 0usize;
        let mut cpu_exp = n_miss;
        let mut cpu_pairs = total_pairs;
        let max_peer = 2usize.min(n_miss - 1);
        while k_peer < max_peer {
            let cur = est_cpu(cpu_exp, cpu_pairs)
                .max(gpu1_base + (k_peer as f32) * self.peer_unpinned_us);
            let removed = miss_lens_desc[k_peer];
            let next_cpu = est_cpu(cpu_exp - 1, cpu_pairs - removed);
            let next_gpu1 = gpu1_base + ((k_peer + 1) as f32) * self.peer_unpinned_us;
            let next = next_cpu.max(next_gpu1);
            if next + 80.0 < cur {
                k_peer += 1;
                cpu_exp -= 1;
                cpu_pairs -= removed;
            } else {
                break;
            }
        }
        k_peer
    }

    pub(crate) fn observe_cpu(&mut self, n_exp: usize, n_pairs: usize, actual_us: u64) {
        if n_exp == 0 || n_pairs == 0 || actual_us == 0 || actual_us > 10_000 {
            return;
        }
        let pred = (self.cpu_us_per_exp * (n_exp as f32) + self.cpu_us_per_pair * (n_pairs as f32))
            .max(1.0);
        let ratio = ((actual_us as f32) / pred).clamp(0.7, 1.4);
        let alpha = 0.04f32;
        self.cpu_us_per_exp =
            (self.cpu_us_per_exp * (1.0 - alpha + alpha * ratio)).clamp(15.0, 80.0);
        self.cpu_us_per_pair =
            (self.cpu_us_per_pair * (1.0 - alpha + alpha * ratio)).clamp(6.0, 35.0);
    }
}

/// The (token, expert) pairs of one layer whose experts are GPU-resident,
/// packed directly in the per-expert grouped format expected by `lk_local_moe_nvfp4`.
#[derive(Default)]
pub(crate) struct GpuPairs {
    pub(crate) tokens: Vec<i32>,
    pub(crate) weights: Vec<f32>,
    pub(crate) exp_ptrs: Vec<*const c_void>,
    pub(crate) exp_scales: Vec<f32>,
    pub(crate) exp_first: Vec<i32>,
    pub(crate) exp_len: Vec<i32>,
}

impl GpuPairs {
    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
        self.weights.clear();
        self.exp_ptrs.clear();
        self.exp_scales.clear();
        self.exp_first.clear();
        self.exp_len.clear();
    }

    pub(crate) fn push(&mut self, token: usize, weight: f32, ptr: usize, scales: &[f32]) {
        let first = self.tokens.len() as i32;
        let p = ptr as *const c_void;
        match self.exp_ptrs.last() {
            Some(&last_p)
                if last_p == p
                    && *self.exp_first.last().unwrap() + *self.exp_len.last().unwrap() == first =>
            {
                *self.exp_len.last_mut().unwrap() += 1;
            }
            _ => {
                self.exp_ptrs.push(p);
                self.exp_scales.extend_from_slice(&scales[..4]);
                self.exp_first.push(first);
                self.exp_len.push(1);
            }
        }
        self.tokens.push(token as i32);
        self.weights.push(weight);
    }
}

/// Reusable scratch buffers for zero-allocation decode & mixed-prefill MoE partitioning & dispatch.
pub(crate) struct MoeScratch {
    pub(crate) ids: Vec<u32>,
    pub(crate) wts: Vec<f32>,
    pub(crate) tail: Vec<bool>,
    pub(crate) non_tail_gen: Vec<u32>,
    pub(crate) tail_gen: u32,
    pub(crate) exp_head: Vec<i32>,
    pub(crate) pair_next: Vec<i32>,
    pub(crate) pair_tok: Vec<usize>,
    pub(crate) pair_wt: Vec<f32>,
    pub(crate) active_experts: Vec<usize>,
    pub(crate) grouped_members: Vec<(usize, f32)>,
    pub(crate) expert_ranges: Vec<(usize, usize, usize)>,
    pub(crate) gpu: GpuPairs,
    pub(crate) peer_ptrs: Vec<*const c_void>,
    pub(crate) peer_scales: Vec<f32>,
    pub(crate) peer_first: Vec<i32>,
    pub(crate) peer_len: Vec<i32>,
    pub(crate) peer_tokens: Vec<i32>,
    pub(crate) peer_weights: Vec<f32>,
    pub(crate) tc_blobs: Vec<usize>,
    pub(crate) tc_is_host: Vec<u8>,
    pub(crate) tc_scales: Vec<f32>,
    pub(crate) tc_first: Vec<i32>,
    pub(crate) tc_len: Vec<i32>,
    pub(crate) tc_tokens: Vec<i32>,
    pub(crate) tc_weights: Vec<f32>,
    pub(crate) ptc_blobs: Vec<usize>,
    pub(crate) ptc_is_host: Vec<u8>,
    pub(crate) ptc_scales: Vec<f32>,
    pub(crate) ptc_first: Vec<i32>,
    pub(crate) ptc_len: Vec<i32>,
    pub(crate) ptc_tokens: Vec<i32>,
    pub(crate) ptc_weights: Vec<f32>,
    pub(crate) dec_pcie0_blobs: Vec<usize>,
    pub(crate) dec_pcie0_scales: Vec<f32>,
    pub(crate) dec_pcie0_first: Vec<i32>,
    pub(crate) dec_pcie0_len: Vec<i32>,
    pub(crate) dec_pcie0_tokens: Vec<i32>,
    pub(crate) dec_pcie0_weights: Vec<f32>,
    pub(crate) dec_pcie1_blobs: Vec<usize>,
    pub(crate) dec_pcie1_scales: Vec<f32>,
    pub(crate) dec_pcie1_first: Vec<i32>,
    pub(crate) dec_pcie1_len: Vec<i32>,
    pub(crate) dec_pcie1_tokens: Vec<i32>,
    pub(crate) dec_pcie1_weights: Vec<f32>,
    pub(crate) miss_lens: Vec<usize>,
    pub(crate) tc_to_peer: Vec<bool>,
    pub(crate) cpu_jobs: Vec<(usize, [f32; 4], usize, usize)>,
    pub(crate) hit_slots: Vec<usize>,
    pub(crate) deferred_fills: Vec<(usize, *const u8, usize)>,
}

unsafe impl Send for MoeScratch {}

impl Default for MoeScratch {
    fn default() -> Self {
        Self {
            ids: Vec::with_capacity(1024),
            wts: Vec::with_capacity(1024),
            tail: Vec::with_capacity(256),
            non_tail_gen: vec![0u32; TIER_GRID_EXPERTS],
            tail_gen: 0,
            exp_head: vec![-1i32; TIER_GRID_EXPERTS],
            pair_next: Vec::with_capacity(1024),
            pair_tok: Vec::with_capacity(1024),
            pair_wt: Vec::with_capacity(1024),
            active_experts: Vec::with_capacity(512),
            grouped_members: Vec::with_capacity(1024),
            expert_ranges: Vec::with_capacity(512),
            gpu: GpuPairs::default(),
            peer_ptrs: Vec::with_capacity(128),
            peer_scales: Vec::with_capacity(512),
            peer_first: Vec::with_capacity(128),
            peer_len: Vec::with_capacity(128),
            peer_tokens: Vec::with_capacity(256),
            peer_weights: Vec::with_capacity(256),
            tc_blobs: Vec::new(),
            tc_is_host: Vec::new(),
            tc_scales: Vec::new(),
            tc_first: Vec::new(),
            tc_len: Vec::new(),
            tc_tokens: Vec::new(),
            tc_weights: Vec::new(),
            ptc_blobs: Vec::new(),
            ptc_is_host: Vec::new(),
            ptc_scales: Vec::new(),
            ptc_first: Vec::new(),
            ptc_len: Vec::new(),
            ptc_tokens: Vec::new(),
            ptc_weights: Vec::new(),
            dec_pcie0_blobs: Vec::new(),
            dec_pcie0_scales: Vec::new(),
            dec_pcie0_first: Vec::new(),
            dec_pcie0_len: Vec::new(),
            dec_pcie0_tokens: Vec::new(),
            dec_pcie0_weights: Vec::new(),
            dec_pcie1_blobs: Vec::new(),
            dec_pcie1_scales: Vec::new(),
            dec_pcie1_first: Vec::new(),
            dec_pcie1_len: Vec::new(),
            dec_pcie1_tokens: Vec::new(),
            dec_pcie1_weights: Vec::new(),
            miss_lens: Vec::with_capacity(128),
            tc_to_peer: Vec::with_capacity(128),
            cpu_jobs: Vec::with_capacity(256),
            hit_slots: Vec::with_capacity(256),
            deferred_fills: Vec::with_capacity(4),
        }
    }
}

/// In-flight pipelined CPU MoE computation whose result is written directly into
/// mapped pinned RAM and released via a hardware-visible doorbell flag so GPU0
/// wakes immediately while the host thread enqueues layer `L` tail and `L+1`.
pub(crate) struct PendingCpuMoe {
    pub(crate) handle: cpu_pool::CpuJobHandle<'static>,
    pub(crate) cpu_experts: usize,
    pub(crate) cpu_pairs: usize,
    pub(crate) cpu_expert_us: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) cpu_expert_pairs: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) cpu_expert_layers: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) decode_split: Option<Arc<Mutex<DecodeSplitTracker>>>,
}

pub(crate) static HAS_PENDING_CPU_MOE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(crate) static PENDING_CPU_MOE: Mutex<Option<PendingCpuMoe>> = Mutex::new(None);

/// Ensure any in-flight pipelined CPU MoE job has completed and released its GPU
/// doorbell flag before any blocking stream sync or subsequent CPU dispatch.
/// Returns the pure CPU compute duration (microseconds) if a job was flushed.
#[inline]
pub(crate) fn flush_pending_cpu_moe() -> u64 {
    if !HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    let pending = PENDING_CPU_MOE.lock().expect("pending cpu moe").take();
    HAS_PENDING_CPU_MOE.store(false, std::sync::atomic::Ordering::Release);
    if let Some(p) = pending {
        let pure_us = p.handle.wait_done();
        p.cpu_expert_us
            .fetch_add(pure_us, std::sync::atomic::Ordering::Relaxed);
        p.cpu_expert_pairs
            .fetch_add(p.cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
        p.cpu_expert_layers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(ds) = &p.decode_split {
            ds.lock()
                .expect("decode_split")
                .observe_cpu(p.cpu_experts, p.cpu_pairs, pure_us);
        }
        return pure_us;
    }
    0
}

#[inline]
pub(crate) fn dfly_q4_dp4a_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LK_NO_DFLY_Q4_DP4A").is_none())
}

/// Pre-indexed metadata for one host-resident routed expert (zero locks/allocs in hot loop).
pub(crate) struct ExpertMeta {
    pub(crate) blob_ptr: *const u8,
    pub(crate) blob_len: usize,
    pub(crate) scales: [f32; 4],
    pub(crate) _keepalive: Arc<CudaWeight>,
}
unsafe impl Send for ExpertMeta {}
unsafe impl Sync for ExpertMeta {}

/// Pre-indexed metadata for one STQ-Trellis `PAIR1` routed expert (zero locks/format! per token).
pub(crate) struct StqExpertMeta {
    pub(crate) ff: usize,
    pub(crate) gu_r: u8,
    pub(crate) up_r: u8,
    pub(crate) d_r: u8,
    pub(crate) total_bytes: usize,
    pub(crate) blob_ptr: Option<*const u8>,
    pub(crate) blob_len: usize,
    pub(crate) _keepalive: Option<Arc<CudaWeight>>,
}
unsafe impl Send for StqExpertMeta {}
unsafe impl Sync for StqExpertMeta {}

pub(crate) type StqLayerMetaTable = Arc<Vec<Option<StqExpertMeta>>>;

/// Per-layer cached expert metadata (`ffn_n` resolved once alongside host blobs).
pub(crate) struct ExpertLayerMeta {
    pub(crate) ffn_n: usize,
    pub(crate) experts: Vec<Option<ExpertMeta>>,
}

/// Cached next-layer GPU0 L2 prefetch targets (avoids 4x `format!()` + `RwLock` per layer).
#[derive(Clone, Copy)]
pub(crate) struct L2PrefetchEntry {
    pub(crate) ptrs: [*const c_void; 4],
    pub(crate) sizes: [usize; 4],
    pub(crate) count: usize,
}
unsafe impl Send for L2PrefetchEntry {}
unsafe impl Sync for L2PrefetchEntry {}

/// 2-bit Lloyd-Max screening index for a large Q8_0 vocabulary projection
/// (`lm_head`), built lazily once on GPU (~1.5 ms, ~104 MB for 120k x 3072)
/// so DFly2 `argmax_linear` scans 4x fewer bytes before exact Q8_0 rescoring.
pub(crate) struct Q8Screen2 {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) codes: DeviceBuffer,
    pub(crate) scales: DeviceBuffer,
}

pub(crate) struct FillRequest {
    pub(crate) slot: usize,
    pub(crate) layer: usize,
    pub(crate) expert: usize,
    pub(crate) dst: usize,
    pub(crate) src: usize,
    pub(crate) bytes: usize,
    pub(crate) peer_dev: Option<i32>,
}

pub(crate) struct FillWorker {
    pub(crate) tx: Mutex<Option<std::sync::mpsc::SyncSender<FillRequest>>>,
    pub(crate) busy: Arc<std::sync::atomic::AtomicBool>,
    pub(crate) completed: Arc<Mutex<Option<(usize, usize, usize)>>>,
    pub(crate) in_flight_slot: std::sync::atomic::AtomicUsize,
    pub(crate) handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for FillWorker {
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            *g = None;
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl FillWorker {
    pub(crate) fn spawn(main_device: i32) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<FillRequest>(1);
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let completed = Arc::new(Mutex::new(None));
        let busy_bg = Arc::clone(&busy);
        let completed_bg = Arc::clone(&completed);
        let handle = std::thread::Builder::new()
            .name("tier-fill-bg".into())
            .spawn(move || {
                unsafe {
                    let _ = ffi::lk_cuda_set_device(main_device);
                }
                // Pin to node 1's reserved CPU (if dual-socket) so we never contend with
                // CPU 0 (main engine) or any of the 42 NUMA expert workers.
                #[cfg(target_os = "linux")]
                if let Ok(txt) = std::fs::read_to_string("/sys/devices/system/node/node1/cpulist") {
                    if let Some(first_cpu) = txt
                        .trim()
                        .split([',', '-'])
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                    {
                        unsafe {
                            let mut set: libc::cpu_set_t = std::mem::zeroed();
                            libc::CPU_ZERO(&mut set);
                            libc::CPU_SET(first_cpu, &mut set);
                            libc::sched_setaffinity(
                                0,
                                std::mem::size_of::<libc::cpu_set_t>(),
                                &set,
                            );
                        }
                    }
                }
                let mut staging = PinnedHostBuf::new();
                while let Ok(req) = rx.recv() {
                    let ok = if let Ok(staged) = staging.ensure_bytes(req.bytes) {
                        unsafe {
                            std::ptr::copy_nonoverlapping(req.src as *const u8, staged, req.bytes);
                        }
                        if let Some(pdev) = req.peer_dev {
                            let r0 = unsafe {
                                ffi::lk_peer_copy_fill(
                                    pdev,
                                    req.dst as *mut c_void,
                                    staged as *const c_void,
                                    req.bytes,
                                )
                            };
                            let r1 = if r0 == 0 {
                                unsafe { ffi::lk_peer_copy_event_record(pdev) }
                            } else {
                                r0
                            };
                            let r2 = if r1 == 0 {
                                unsafe { ffi::lk_peer_copy_event_sync(pdev) }
                            } else {
                                r1
                            };
                            r2 == 0
                        } else {
                            let r0 = unsafe {
                                ffi::lk_cuda_copy_fill(
                                    req.dst as *mut c_void,
                                    staged as *const c_void,
                                    req.bytes,
                                )
                            };
                            let r1 = if r0 == 0 {
                                unsafe { ffi::lk_cuda_copy_event_record() }
                            } else {
                                r0
                            };
                            let r2 = if r1 == 0 {
                                unsafe { ffi::lk_cuda_copy_event_sync() }
                            } else {
                                r1
                            };
                            r2 == 0
                        }
                    } else {
                        false
                    };
                    if ok {
                        *completed_bg.lock().expect("fill completed") =
                            Some((req.slot, req.layer, req.expert));
                    } else {
                        // Return slot to free list via sentinel (usize::MAX, 0)
                        *completed_bg.lock().expect("fill completed") =
                            Some((req.slot, usize::MAX, 0));
                    }
                    busy_bg.store(false, std::sync::atomic::Ordering::Release);
                }
            })
            .ok();
        Self {
            tx: Mutex::new(Some(tx)),
            busy,
            completed,
            in_flight_slot: std::sync::atomic::AtomicUsize::new(usize::MAX),
            handle,
        }
    }
}

pub(crate) const TIER_GRID_LAYERS: usize = 64;
pub(crate) const TIER_GRID_EXPERTS: usize = 1024;

pub struct ExpertTier {
    pub slot_bytes: usize,
    pub(crate) buffer: DeviceBuffer,
    pub(crate) local_slots: usize,
    pub(crate) peer: Option<PeerSlots>,
    pub(crate) free: Mutex<VecDeque<usize>>,
    pub(crate) resident: Mutex<HashMap<(usize, usize), usize>>,
    /// Lock-free O(1) residency mirror `resident_grid[layer * 1024 + expert] -> slot or -1`.
    pub(crate) resident_grid: Vec<std::sync::atomic::AtomicI32>,
    /// Exact count of experts in each layer currently residing in local GPU0 slots (`0..local_slots`).
    pub(crate) layer_local_count: Box<[std::sync::atomic::AtomicUsize]>,
    /// Monotonic epoch bumped whenever any `(layer, expert)` slot assignment changes.
    pub(crate) grid_epoch: std::sync::atomic::AtomicU64,
    /// Reverse map `slot -> (layer, expert)` for O(1) eviction.
    pub(crate) slot_owner: Mutex<Vec<Option<(usize, usize)>>>,
    /// Per slot: (last use, heat). Heat counts uses (capped) and halves every
    /// `capacity` fills, so an expert that recurs every few tokens keeps its
    /// slot through runs of experts that come once.
    pub(crate) lru: Mutex<Vec<(u64, u32)>>,
    /// Recent misses per (layer, expert): the second one earns a background fill.
    pub(crate) misses_recent: Mutex<HashMap<(usize, usize), u32>>,
    /// Slots a queued kernel of the current layer still reads; eviction skips
    /// them so a later miss cannot overwrite an earlier expert's slot mid-layer.
    /// Stored as `(is_pinned_by_slot, pinned_list)` for O(1) pin/unpin/check.
    pub(crate) pinned: Mutex<(Vec<bool>, Vec<usize>)>,
    /// Clock hand for O(1) 64-sample approximate-LFU/LRU victim selection
    /// (replaces 9,141-slot linear HashSet scan that cost ~406us/fill).
    pub(crate) evict_hand: std::sync::atomic::AtomicUsize,
    /// Dedicated background fill worker (pinned to node-1 reserved CPU): does
    /// pinned memcpy + PCIe DMA + event sync off the critical path (~2us host cost).
    pub(crate) fill_worker: FillWorker,
    pub(crate) freeze_tier: bool,
    pub filled: std::sync::atomic::AtomicU64,
    pub(crate) clock: std::sync::atomic::AtomicU64,
    pub hits: std::sync::atomic::AtomicU64,
    pub misses: std::sync::atomic::AtomicU64,
}

impl ExpertTier {
    pub(crate) fn new(
        slot_bytes: usize,
        slots: usize,
        peer: Option<PeerSlots>,
        main_device: i32,
    ) -> Result<Self> {
        let peer_slots = peer.as_ref().map(|p| p.slots).unwrap_or(0);
        let total = slots + peer_slots;
        let resident_grid = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicI32::new(-1))
            .collect();
        let layer_local_count = (0..TIER_GRID_LAYERS)
            .map(|_| std::sync::atomic::AtomicUsize::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            slot_bytes,
            // DeviceBuffer counts floats
            buffer: DeviceBuffer::alloc((slot_bytes * slots).div_ceil(4))?,
            local_slots: slots,
            peer,
            free: Mutex::new((0..total).collect()),
            resident: Mutex::new(HashMap::new()),
            resident_grid,
            layer_local_count,
            grid_epoch: std::sync::atomic::AtomicU64::new(0),
            slot_owner: Mutex::new(vec![None; total]),
            lru: Mutex::new(vec![(0, 0); total]),
            misses_recent: Mutex::new(HashMap::new()),
            pinned: Mutex::new((vec![false; total], Vec::with_capacity(128))),
            evict_hand: std::sync::atomic::AtomicUsize::new(0),
            fill_worker: FillWorker::spawn(main_device),
            freeze_tier: std::env::var_os("LK_FREEZE_TIER").is_some(),
            filled: std::sync::atomic::AtomicU64::new(0),
            clock: std::sync::atomic::AtomicU64::new(1),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        })
    }

    #[inline]
    pub(crate) fn set_grid(&self, layer: usize, expert: usize, slot: i32) {
        if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            let old = self.resident_grid[layer * TIER_GRID_EXPERTS + expert]
                .swap(slot, std::sync::atomic::Ordering::AcqRel);
            if old != slot {
                self.grid_epoch
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            let was_local = old >= 0 && (old as usize) < self.local_slots;
            let now_local = slot >= 0 && (slot as usize) < self.local_slots;
            if !was_local && now_local {
                self.layer_local_count[layer].fetch_add(1, std::sync::atomic::Ordering::Release);
            } else if was_local && !now_local {
                self.layer_local_count[layer].fetch_sub(1, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// True when no peer GPU is attached and every expert `0..n_expert` of `layer`
    /// is resident in local GPU0 VRAM (so zero CPU/peer work can run for `layer`).
    #[inline]
    pub(crate) fn is_layer_fully_local(&self, layer: usize, n_expert: usize) -> bool {
        self.peer.is_none()
            && n_expert > 0
            && n_expert <= TIER_GRID_EXPERTS
            && layer < TIER_GRID_LAYERS
            && self.layer_local_count[layer].load(std::sync::atomic::Ordering::Acquire) >= n_expert
    }

    #[inline]
    pub(crate) fn grid_lookup(&self, layer: usize, expert: usize) -> Option<i32> {
        if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            Some(
                self.resident_grid[layer * TIER_GRID_EXPERTS + expert]
                    .load(std::sync::atomic::Ordering::Acquire),
            )
        } else {
            None
        }
    }

    /// Device pointer of a slot (local HBM or the peer GPU over P2P).
    pub(crate) fn slot_ptr(&self, slot: usize) -> *mut u8 {
        if slot < self.local_slots {
            unsafe { (self.buffer.as_mut_ptr() as *mut u8).add(slot * self.slot_bytes) }
        } else {
            let p = self.peer.as_ref().expect("peer slot");
            unsafe { (p.ptr as *mut u8).add((slot - self.local_slots) * self.slot_bytes) }
        }
    }

    pub fn capacity(&self) -> usize {
        self.lru.lock().map(|v| v.len()).unwrap_or(0)
    }

    pub fn local_slots(&self) -> usize {
        self.local_slots
    }

    pub fn peer_info(&self) -> Option<(i32, usize)> {
        self.peer.as_ref().map(|p| (p.device, p.slots))
    }

    /// Protect a slot from eviction until the layer's kernels are queued.
    pub fn pin(&self, slot: usize) {
        let mut p = self.pinned.lock().expect("pin");
        if slot < p.0.len() && !p.0[slot] {
            p.0[slot] = true;
            p.1.push(slot);
        }
    }

    /// Release all pins after the layer's MoE kernels are enqueued (any later
    /// fill is stream-ordered after those kernels read the slots).
    pub fn unpin_all(&self) {
        let mut p = self.pinned.lock().expect("pin");
        let (flags, list) = &mut *p;
        for s in list.drain(..) {
            flags[s] = false;
        }
    }
}

pub(crate) struct PinnedTierGuard<'a>(pub(crate) &'a ExpertTier);
impl Drop for PinnedTierGuard<'_> {
    fn drop(&mut self) {
        self.0.unpin_all();
    }
}

pub(crate) struct L2PrefetchGuard {
    pub(crate) active: bool,
}
impl L2PrefetchGuard {
    pub(crate) fn new() -> Self {
        Self { active: false }
    }
    pub(crate) fn activate(&mut self) {
        self.active = true;
    }
    pub(crate) fn stop(&mut self) {
        if self.active {
            self.active = false;
            unsafe { ffi::lk_l2_prefetch_stop() };
        }
    }
}
impl Drop for L2PrefetchGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

impl ExpertTier {
    pub fn resident(&self) -> usize {
        self.resident.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Snapshot of every `(blk_layer, expert)` currently resident in VRAM
    /// (local GPU 0 + peer GPU 1) for exclusive host RAM placement.
    pub fn resident_experts(&self) -> HashSet<(usize, usize)> {
        self.resident
            .lock()
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Lock-free O(1) residency check for decode fast paths.
    #[inline]
    pub(crate) fn is_resident_fast(&self, layer: usize, expert: usize) -> bool {
        match self.grid_lookup(layer, expert) {
            Some(s) => s >= 0,
            None => self
                .resident
                .lock()
                .expect("tier")
                .contains_key(&(layer, expert)),
        }
    }

    /// Lock-free O(1) slot lookup (defers LRU heat update and pinning to
    /// [`record_hits_and_pin_batch`] so the CPU MoE pool dispatches immediately).
    #[inline]
    pub(crate) fn lookup_fast(&self, layer: usize, expert: usize) -> Option<usize> {
        match self.grid_lookup(layer, expert) {
            Some(s) if s < 0 => None,
            Some(s) => Some(s as usize),
            None => self
                .resident
                .lock()
                .expect("tier")
                .get(&(layer, expert))
                .copied(),
        }
    }

    /// Batch-update LRU heat and pin all hit slots of a layer with a single
    /// `lru` lock and a single `pinned` lock (replaces ~100 lock pairs/layer).
    pub(crate) fn record_hits_and_pin_batch(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let n = slots.len() as u64;
        let base_clock = self
            .clock
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        {
            let mut lru = self.lru.lock().expect("tier lru");
            for (i, &slot) in slots.iter().enumerate() {
                if slot < lru.len() {
                    lru[slot] = (base_clock + i as u64, (lru[slot].1 + 1).min(15));
                }
            }
        }
        {
            let mut p = self.pinned.lock().expect("pin");
            let (flags, list) = &mut *p;
            for &slot in slots {
                if slot < flags.len() && !flags[slot] {
                    flags[slot] = true;
                    list.push(slot);
                }
            }
        }
        self.hits.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Touch LRU recency and heat for a batch of local slots without pinning
    /// (used periodically by device-dispatched local layers so their slots stay warm).
    pub(crate) fn touch_slots_batch(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut lru = self.lru.lock().expect("tier lru");
        for &slot in slots {
            if slot < lru.len() {
                lru[slot] = (clock, (lru[slot].1 + 1).min(15));
            }
        }
    }

    /// The resident slot of `(layer, expert)`, bumping its heat.
    pub(crate) fn lookup(&self, layer: usize, expert: usize) -> Option<usize> {
        let slot = match self.grid_lookup(layer, expert) {
            Some(s) if s < 0 => return None,
            Some(s) => s as usize,
            None => *self.resident.lock().expect("tier").get(&(layer, expert))?,
        };
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut lru = self.lru.lock().expect("tier lru");
        lru[slot] = (clock, (lru[slot].1 + 1).min(15));
        self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(slot)
    }

    /// Count a miss of `(layer, expert)`; `Some(slot)` when it earned a GPU
    /// slot (its fourth recent miss, capped per layer, never evicting a hotter
    /// resident expert): the fill runs asynchronously on the copy stream.
    pub(crate) fn miss(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        fill_now: bool,
        allow_async_fill: bool,
    ) -> Result<Option<usize>> {
        self.misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if fill_now {
            // the expert is needed on the GPU this step: fill on the compute stream
            let slot = self.fill(layer, expert, host, bytes, false)?;
            return Ok(Some(slot));
        }
        if !allow_async_fill || self.freeze_tier {
            return Ok(None);
        }
        let recent = {
            let mut misses = self.misses_recent.lock().expect("tier misses");
            let n = misses.entry((layer, expert)).or_insert(0);
            *n = (*n + 1).min(8);
            let n = *n;
            if misses.len() > 4 * self.capacity() {
                misses.retain(|_, v| *v > 1);
                for v in misses.values_mut() {
                    *v >>= 1;
                }
            }
            n
        };
        if recent < 3 {
            return Ok(None);
        }
        // Only dispatch to the background worker if it is idle (0.002ms non-blocking!).
        if self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Ok(None);
        }
        self.commit_completed_fill();
        let slot = self.fill(layer, expert, host, bytes, true)?;
        Ok(Some(slot))
    }

    /// Commit any DMA-completed background fill into `resident` (called before
    /// layer lookups and before starting a new background fill).
    pub(crate) fn commit_completed_fill(&self) {
        let done = self
            .fill_worker
            .completed
            .lock()
            .expect("fill completed")
            .take();
        if let Some((slot, layer, expert)) = done {
            self.fill_worker
                .in_flight_slot
                .store(usize::MAX, std::sync::atomic::Ordering::Release);
            if layer == usize::MAX {
                self.free.lock().expect("tier free").push_back(slot);
                return;
            }
            const MAX_HEAT: u32 = 15;
            let clock = self
                .clock
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut resident = self.resident.lock().expect("tier");
            let mut slot_owner = self.slot_owner.lock().expect("tier owner");
            let mut lru = self.lru.lock().expect("tier lru");
            if resident.contains_key(&(layer, expert)) {
                self.free.lock().expect("tier free").push_back(slot);
                return;
            }
            resident.insert((layer, expert), slot);
            self.set_grid(layer, expert, slot as i32);
            slot_owner[slot] = Some((layer, expert));
            lru[slot] = (clock, MAX_HEAT);
            let filled = self
                .filled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            let half_every = (lru.len() / 8).clamp(256, 1024) as u64;
            if filled.is_multiple_of(half_every) {
                for (_, heat) in lru.iter_mut() {
                    *heat >>= 1;
                }
            }
        }
    }

    /// Fill a slot for `(layer, expert)` from host RAM: when `async_` is true,
    /// dispatches to the background fill worker (~2us host cost) and does not
    /// expose `(layer, expert)` in `resident` until DMA finishes; when false,
    /// performs a synchronous stream-ordered fill on the compute stream.
    pub(crate) fn fill(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
    ) -> Result<usize> {
        const MAX_HEAT: u32 = 15;
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let in_flight = self
            .fill_worker
            .in_flight_slot
            .load(std::sync::atomic::Ordering::Acquire);
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        if let Some(&slot) = resident.get(&(layer, expert)) {
            lru[slot] = (clock, MAX_HEAT);
            return Ok(slot);
        }
        let slot = match self.free.lock().expect("tier free").pop_front() {
            Some(s) => s,
            None => {
                let pinned = self.pinned.lock().expect("pin");
                let flags = &pinned.0;
                let n_slots = lru.len();
                // O(1) 64-sample clock-hand eviction (picks bottom ~1.5% coldest
                // in <0.3us instead of scanning all 9,141 slots in ~406us).
                let sample = n_slots.min(64);
                let start = self
                    .evict_hand
                    .fetch_add(sample, std::sync::atomic::Ordering::Relaxed)
                    % n_slots;
                let mut best: Option<(usize, (u32, u64))> = None;
                for off in 0..sample {
                    let idx = (start + off) % n_slots;
                    if flags[idx] || idx == in_flight {
                        continue;
                    }
                    let (used, heat) = lru[idx];
                    let key = (heat, used);
                    if best.is_none_or(|(_, bk)| key < bk) {
                        best = Some((idx, key));
                    }
                }
                let s = match best {
                    Some((idx, _)) => idx,
                    None => (0..n_slots)
                        .find(|&idx| !flags[idx] && idx != in_flight)
                        .expect("all tier slots pinned"),
                };
                if let Some(old_key) = slot_owner[s].take() {
                    resident.remove(&old_key);
                    self.set_grid(old_key.0, old_key.1, -1);
                }
                s
            }
        };
        let dst = self.slot_ptr(slot) as *mut c_void;
        if async_ {
            // Hand off to background thread; slot stays out of `resident` until DMA completes.
            self.fill_worker
                .in_flight_slot
                .store(slot, std::sync::atomic::Ordering::Release);
            self.fill_worker
                .busy
                .store(true, std::sync::atomic::Ordering::Release);
            drop(lru);
            drop(slot_owner);
            drop(resident);
            let peer_dev = if self.is_peer(slot) {
                self.peer.as_ref().map(|p| p.device)
            } else {
                None
            };
            let req = FillRequest {
                slot,
                layer,
                expert,
                dst: dst as usize,
                src: host as usize,
                bytes,
                peer_dev,
            };
            let sent = self
                .fill_worker
                .tx
                .lock()
                .expect("fill tx")
                .as_ref()
                .is_some_and(|tx| tx.try_send(req).is_ok());
            if !sent {
                self.fill_worker
                    .in_flight_slot
                    .store(usize::MAX, std::sync::atomic::Ordering::Release);
                self.fill_worker
                    .busy
                    .store(false, std::sync::atomic::Ordering::Release);
                self.free.lock().expect("tier free").push_back(slot);
            }
            return Ok(slot);
        }
        let r = if self.is_peer(slot) {
            let pdev = self.peer.as_ref().expect("peer").device;
            let rc = unsafe { ffi::lk_peer_copy_fill(pdev, dst, host as *const c_void, bytes) };
            if rc == 0 {
                let r1 = unsafe { ffi::lk_peer_copy_event_record(pdev) };
                let r2 = unsafe { ffi::lk_peer_copy_event_wait(pdev) };
                if r1 != 0 {
                    r1
                } else {
                    r2
                }
            } else {
                rc
            }
        } else {
            unsafe { ffi::lk_cuda_copy_auto(dst, host as *const c_void, bytes) }
        };
        check(r, "expert tier fill")?;
        resident.insert((layer, expert), slot);
        self.set_grid(layer, expert, slot as i32);
        slot_owner[slot] = Some((layer, expert));
        lru[slot] = (clock, MAX_HEAT);
        let filled = self
            .filled
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        // Periodically decay heat so old-topic experts give way to the current workload.
        let half_every = (lru.len() / 8).clamp(256, 1024) as u64;
        if filled.is_multiple_of(half_every) {
            for (_, heat) in lru.iter_mut() {
                *heat >>= 1;
            }
        }
        Ok(slot)
    }

    pub(crate) fn ptr(&self, slot: usize) -> *const u8 {
        self.slot_ptr(slot) as *const u8
    }

    pub(crate) fn is_peer(&self, slot: usize) -> bool {
        slot >= self.local_slots
    }

    /// Residency of every expert of a layer (true = held in local or peer tier).
    pub(crate) fn held_experts(&self, layer: usize, n_expert: usize) -> Vec<bool> {
        if layer < TIER_GRID_LAYERS && n_expert <= TIER_GRID_EXPERTS {
            let base = layer * TIER_GRID_EXPERTS;
            return (0..n_expert)
                .map(|e| {
                    self.resident_grid[base + e].load(std::sync::atomic::Ordering::Acquire) >= 0
                })
                .collect();
        }
        let res = self.resident.lock().expect("tier");
        let mut held = vec![false; n_expert];
        for &(l, e) in res.keys() {
            if l == layer && e < n_expert {
                held[e] = true;
            }
        }
        held
    }

    pub(crate) fn peer_device(&self) -> Option<i32> {
        self.peer.as_ref().map(|p| p.device)
    }

    /// Called at the start of every MoE layer: commits any finished background
    /// fill into `resident` (~100 ns) and returns whether the background worker
    /// is idle and ready to accept another fill this layer.
    pub(crate) fn begin_layer(&self, _layer: usize) -> Result<bool> {
        self.commit_completed_fill();
        Ok(!self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn record_step_fill(&self) {}

    /// Wait until any in-flight background fill finishes touching `g_copy_stream`
    /// (called before large-M prefill borrows `g_copy_stream` for its streaming ring).
    pub(crate) fn wait_bg_fill_idle(&self) {
        while self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire)
        {
            std::hint::spin_loop();
        }
        self.commit_completed_fill();
    }

    /// Warm the tier with the highest-priority `(layer, expert)` pairs.
    /// When a compute peer GPU is present, hot experts are interleaved
    /// proportionally across GPU0 and GPU1 so both GPUs compute concurrently
    /// on every MoE layer (and warm in parallel on both copy streams).
    pub fn warm(
        &self,
        pairs: &[(usize, usize)],
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let mut n = 0;
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        let mut free = self.free.lock().expect("tier free");
        // Separate local and peer free slots for proportional hot interleaving
        let mut free_local: VecDeque<usize> = VecDeque::new();
        let mut free_peer: VecDeque<usize> = VecDeque::new();
        while let Some(s) = free.pop_front() {
            if s < self.local_slots {
                free_local.push_back(s);
            } else {
                free_peer.push_back(s);
            }
        }
        let w_local = free_local.len();
        let w_peer = free_peer.len();
        let peer_dev = self.peer.as_ref().map(|p| p.device);
        let mut acc_local = 0usize;
        let mut acc_peer = 0usize;
        for &(l, e) in pairs {
            if resident.contains_key(&(l, e)) {
                continue;
            }
            let use_peer = match (free_local.is_empty(), free_peer.is_empty()) {
                (true, true) => break,
                (true, false) => true,
                (false, true) => false,
                (false, false) => {
                    // Weighted Bresenham interleaving proportional to slot counts
                    acc_local += w_local;
                    acc_peer += w_peer;
                    if acc_peer >= acc_local {
                        acc_peer = acc_peer.saturating_sub(w_local + w_peer);
                        true
                    } else {
                        acc_local = acc_local.saturating_sub(w_local + w_peer);
                        false
                    }
                }
            };
            let slot = if use_peer {
                free_peer.pop_front().unwrap()
            } else {
                free_local.pop_front().unwrap()
            };
            let (p, b) = blob(l, e)?;
            let dst = self.slot_ptr(slot) as *mut c_void;
            let rc = if use_peer {
                unsafe { ffi::lk_peer_copy_fill(peer_dev.unwrap(), dst, p as *const c_void, b) }
            } else {
                unsafe { ffi::lk_cuda_copy_fill(dst, p as *const c_void, b) }
            };
            check(rc, "expert tier warm")?;
            resident.insert((l, e), slot);
            self.set_grid(l, e, slot as i32);
            slot_owner[slot] = Some((l, e));
            // Give top-ranked profile experts higher initial heat (4 down to 1)
            // plus a layer boost for early wide-routing MoE layers (1..=15) so
            // actively hit experts climb past unused warmed slots quickly.
            let base_heat = if n < pairs.len() / 4 {
                4
            } else if n < pairs.len() / 2 {
                3
            } else if n < (pairs.len() * 3) / 4 {
                2
            } else {
                1
            };
            let layer_boost = if (1..=10).contains(&l) {
                2
            } else if (11..=15).contains(&l) {
                1
            } else {
                0
            };
            lru[slot] = (n as u64, (base_heat + layer_boost).min(15));
            n += 1;
        }
        // Return any unused slots back to free
        free.extend(free_local);
        free.extend(free_peer);
        check(
            unsafe { ffi::lk_cuda_copy_event_record() },
            "warm copy event record",
        )?;
        check(
            unsafe { ffi::lk_cuda_copy_event_wait() },
            "warm copy event wait",
        )?;
        if let Some(pdev) = peer_dev {
            check(
                unsafe { ffi::lk_peer_copy_event_record(pdev) },
                "warm peer copy event record",
            )?;
            check(
                unsafe { ffi::lk_peer_copy_event_wait(pdev) },
                "warm peer copy event wait",
            )?;
        }
        Ok(n)
    }
}

pub(crate) fn gather_e4m3_rows_into(data: &[u8], hidden: usize, ids: &[u32], dst: &mut [u8]) {
    use rayon::prelude::*;
    if ids.len() >= 256 {
        const CHUNK_ROWS: usize = 64;
        dst.par_chunks_mut(CHUNK_ROWS * hidden)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let base = ci * CHUNK_ROWS;
                let cnt = out_chunk.len() / hidden;
                for j in 0..cnt {
                    let start = ids[base + j] as usize * hidden;
                    out_chunk[j * hidden..(j + 1) * hidden]
                        .copy_from_slice(&data[start..start + hidden]);
                }
            });
    } else {
        for (i, &id) in ids.iter().enumerate() {
            let start = id as usize * hidden;
            dst[i * hidden..(i + 1) * hidden].copy_from_slice(&data[start..start + hidden]);
        }
    }
}

pub(crate) fn dequant_e4m3_to_device(
    d_raw: &DeviceBuffer,
    total_bytes: usize,
) -> Result<DeviceBuffer> {
    let out = DeviceBuffer::alloc(total_bytes)?;
    check(
        unsafe {
            ffi::lk_dequant_e4m3_to_f32(
                d_raw.as_ptr() as *const u8,
                out.as_mut_ptr(),
                total_bytes as i32,
            )
        },
        "dequant_e4m3_to_f32",
    )?;
    Ok(out)
}

pub(crate) fn upload_e4m3_slice_and_dequant(raw: &[u8]) -> Result<DeviceBuffer> {
    let total_bytes = raw.len();
    let d_raw = if total_bytes <= UPLOAD_ASYNC_DIRECT_MAX {
        upload_async_with(total_bytes, total_bytes.div_ceil(4) + 2, |dst| {
            dst.copy_from_slice(raw);
        })?
    } else {
        DeviceBuffer::from_bytes(raw)?
    };
    dequant_e4m3_to_device(&d_raw, total_bytes)
}

pub(crate) struct EngramPrefetchJob {
    pub(crate) token: u64,
    pub(crate) data: bytes::Bytes,
    pub(crate) hidden: usize,
    pub(crate) batches: Vec<Vec<u32>>,
}

pub(crate) struct EngramPrefetchInner {
    pub(crate) mu: Mutex<EngramPrefetchState>,
    pub(crate) cv: std::sync::Condvar,
    pub(crate) slots: Mutex<Vec<Arc<Mutex<Vec<u8>>>>>,
    pub(crate) active_token: std::sync::atomic::AtomicU64,
    pub(crate) active_hidden: std::sync::atomic::AtomicUsize,
    pub(crate) cancel_token: std::sync::atomic::AtomicU64,
    pub(crate) ready_batches: std::sync::atomic::AtomicUsize,
}

pub(crate) struct EngramPrefetchState {
    pub(crate) shutdown: bool,
    pub(crate) busy: bool,
    pub(crate) job: Option<EngramPrefetchJob>,
}

/// Persistent single-worker lookahead prefetcher for E4M3 host tables (e.g.
/// Hy4 Engram modules 0..3). Overlaps mmap page faults and host row gathers
/// with GPU trunk layers `[0 .. 1, 1 .. 5, 5 .. 9, 9 .. 13]`.
pub(crate) struct EngramPrefetcher {
    pub(crate) inner: Arc<EngramPrefetchInner>,
    pub(crate) next_token: std::sync::atomic::AtomicU64,
    pub(crate) worker: Option<std::thread::JoinHandle<()>>,
}

impl EngramPrefetcher {
    pub(crate) fn new() -> Self {
        let inner = Arc::new(EngramPrefetchInner {
            mu: Mutex::new(EngramPrefetchState {
                shutdown: false,
                busy: false,
                job: None,
            }),
            cv: std::sync::Condvar::new(),
            slots: Mutex::new(Vec::new()),
            active_token: std::sync::atomic::AtomicU64::new(0),
            active_hidden: std::sync::atomic::AtomicUsize::new(0),
            cancel_token: std::sync::atomic::AtomicU64::new(0),
            ready_batches: std::sync::atomic::AtomicUsize::new(0),
        });
        let worker_inner = Arc::clone(&inner);
        let worker = std::thread::Builder::new()
            .name("engram-prefetch".into())
            .spawn(move || Self::run(worker_inner))
            .ok();
        Self {
            inner,
            next_token: std::sync::atomic::AtomicU64::new(0),
            worker,
        }
    }

    pub(crate) fn run(inner: Arc<EngramPrefetchInner>) {
        loop {
            let job = {
                let mut st = inner.mu.lock().expect("engram prefetch mu");
                while !st.shutdown && st.job.is_none() {
                    st = inner.cv.wait(st).expect("engram prefetch cv");
                }
                if st.shutdown {
                    return;
                }
                st.job.take()
            };
            let Some(job) = job else { continue };
            let n_batches = job.batches.len();
            let slot_arcs: Vec<Arc<Mutex<Vec<u8>>>> = {
                let mut sg = inner.slots.lock().expect("engram slots");
                while sg.len() < n_batches {
                    sg.push(Arc::new(Mutex::new(Vec::new())));
                }
                sg[..n_batches].to_vec()
            };
            for (bi, ids) in job.batches.iter().enumerate() {
                if inner
                    .cancel_token
                    .load(std::sync::atomic::Ordering::Acquire)
                    >= job.token
                {
                    break;
                }
                let need_bytes = ids.len() * job.hidden;
                {
                    let mut buf = slot_arcs[bi].lock().expect("engram slot buf");
                    if buf.len() != need_bytes {
                        buf.resize(need_bytes, 0);
                    }
                    if need_bytes > 0 {
                        gather_e4m3_rows_into(&job.data, job.hidden, ids, &mut buf);
                    }
                }
                inner
                    .ready_batches
                    .store(bi + 1, std::sync::atomic::Ordering::Release);
                inner.cv.notify_all();
            }
            let mut st = inner.mu.lock().expect("engram prefetch mu");
            st.busy = false;
            inner.cv.notify_all();
        }
    }

    pub(crate) fn start(
        &self,
        data: bytes::Bytes,
        hidden: usize,
        batches: &[Vec<u32>],
    ) -> Option<u64> {
        self.worker.as_ref()?;
        let tok = self
            .next_token
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        let mut st = self.inner.mu.lock().expect("engram prefetch mu");
        if st.busy {
            let prev = self
                .inner
                .active_token
                .load(std::sync::atomic::Ordering::Acquire);
            if prev > 0 {
                self.inner
                    .cancel_token
                    .fetch_max(prev, std::sync::atomic::Ordering::AcqRel);
            }
            while st.busy {
                st = self.inner.cv.wait(st).expect("engram prefetch cv");
            }
        }
        self.inner
            .ready_batches
            .store(0, std::sync::atomic::Ordering::Release);
        self.inner
            .active_hidden
            .store(hidden, std::sync::atomic::Ordering::Release);
        self.inner
            .active_token
            .store(tok, std::sync::atomic::Ordering::Release);
        st.busy = true;
        st.job = Some(EngramPrefetchJob {
            token: tok,
            data,
            hidden,
            batches: batches.to_vec(),
        });
        self.inner.cv.notify_all();
        Some(tok)
    }

    pub(crate) fn cancel(&self, token: u64) {
        if self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire)
            == token
        {
            self.inner
                .cancel_token
                .fetch_max(token, std::sync::atomic::Ordering::AcqRel);
            let _g = self.inner.mu.lock().expect("engram prefetch mu");
            self.inner.cv.notify_all();
        }
    }

    pub(crate) fn take_slice(
        &self,
        token: u64,
        batch_idx: usize,
        row_start: usize,
        row_count: usize,
    ) -> Result<Option<(DeviceBuffer, usize, usize)>> {
        if self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire)
            != token
            || self
                .inner
                .cancel_token
                .load(std::sync::atomic::Ordering::Acquire)
                >= token
        {
            return Ok(None);
        }
        if self
            .inner
            .ready_batches
            .load(std::sync::atomic::Ordering::Acquire)
            <= batch_idx
        {
            let mut st = self.inner.mu.lock().expect("engram prefetch mu");
            while self
                .inner
                .ready_batches
                .load(std::sync::atomic::Ordering::Acquire)
                <= batch_idx
            {
                if self
                    .inner
                    .cancel_token
                    .load(std::sync::atomic::Ordering::Acquire)
                    >= token
                    || (!st.busy && st.job.is_none())
                {
                    return Ok(None);
                }
                st = self.inner.cv.wait(st).expect("engram prefetch cv");
            }
        }
        let hidden = self
            .inner
            .active_hidden
            .load(std::sync::atomic::Ordering::Acquire);
        let slot_arc = {
            let sg = self.inner.slots.lock().expect("engram slots");
            sg.get(batch_idx).cloned()
        };
        let Some(slot_arc) = slot_arc else {
            return Ok(None);
        };
        let buf = slot_arc.lock().expect("engram slot buf");
        let byte_start = row_start.saturating_mul(hidden);
        let byte_end = (row_start + row_count).saturating_mul(hidden);
        if hidden == 0 || row_count == 0 || byte_end > buf.len() {
            return Ok(None);
        }
        let dev = upload_e4m3_slice_and_dequant(&buf[byte_start..byte_end])?;
        Ok(Some((dev, row_count, hidden)))
    }
}

impl Drop for EngramPrefetcher {
    fn drop(&mut self) {
        let tok = self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire);
        if tok > 0 {
            self.inner
                .cancel_token
                .fetch_max(tok, std::sync::atomic::Ordering::AcqRel);
        }
        {
            let mut st = self.inner.mu.lock().expect("engram prefetch mu");
            st.shutdown = true;
            st.job = None;
            self.inner.cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
