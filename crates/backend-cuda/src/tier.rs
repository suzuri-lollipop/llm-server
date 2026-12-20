//! Hybrid CPU/GPU expert tiering, dynamic split tracker, async background fill/prefetch, and L2 prefetch guard.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::Mutex;

use engine_core::Result;

use crate::cpu_pool;
use crate::ffi;
use crate::memory::{check, DeviceBuffer, PeerSlots, PinnedHostBuf};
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
    pub(crate) is_decode: bool,
    pub(crate) cpu_experts: usize,
    pub(crate) cpu_pairs: usize,
    pub(crate) cpu_expert_us: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) cpu_expert_pairs: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) cpu_expert_layers: Arc<std::sync::atomic::AtomicU64>,
    pub(crate) decode_split: Option<Arc<Mutex<DecodeSplitTracker>>>,
    pub(crate) stq_decode_calib: Option<(usize, usize)>,
}

pub(crate) static HAS_PENDING_CPU_MOE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(crate) static PENDING_CPU_MOE: Mutex<Option<PendingCpuMoe>> = Mutex::new(None);
pub(crate) static STQ_DECODE_CPU_BASE_US: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(380);
pub(crate) static STQ_DECODE_CPU_EXTRA_PAIR_US: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(40);

#[inline]
pub(crate) fn update_stq_decode_cpu_ema(n_exp: usize, extra_pairs: usize, pure_us: u64) {
    if n_exp == 0 || pure_us == 0 || pure_us > 50_000 {
        return;
    }
    let cur_base = STQ_DECODE_CPU_BASE_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
    let cur_extra = STQ_DECODE_CPU_EXTRA_PAIR_US.load(std::sync::atomic::Ordering::Relaxed) as f32;
    let pred = (n_exp as f32) * cur_base + (extra_pairs as f32) * cur_extra;
    if pred > 1.0 {
        let ratio = ((pure_us as f32) / pred).clamp(0.5, 2.0);
        let alpha = if ratio > 1.05 { 0.35 } else { 0.18 };
        let scale = (1.0 - alpha) + alpha * ratio;
        STQ_DECODE_CPU_BASE_US.store(
            (cur_base * scale).clamp(80.0, 900.0).round() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if extra_pairs > 0 {
            STQ_DECODE_CPU_EXTRA_PAIR_US.store(
                (cur_extra * scale).clamp(15.0, 350.0).round() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
}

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
        if p.is_decode {
            p.cpu_expert_us
                .fetch_add(pure_us, std::sync::atomic::Ordering::Relaxed);
            p.cpu_expert_pairs
                .fetch_add(p.cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
            p.cpu_expert_layers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(ds) = &p.decode_split {
            ds.lock()
                .expect("decode_split")
                .observe_cpu(p.cpu_experts, p.cpu_pairs, pure_us);
        }
        if let Some((n_exp, extra_pairs)) = p.stq_decode_calib {
            update_stq_decode_cpu_ema(n_exp, extra_pairs, pure_us);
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
    pub(crate) src_pinned: bool,
}

pub(crate) const FILL_QUEUE_CAP: usize = 96;

pub(crate) type FillCompletedQueue = Arc<Mutex<Vec<(usize, usize, usize, bool)>>>;

pub(crate) struct FillWorker {
    pub(crate) local_tx: Mutex<Option<std::sync::mpsc::SyncSender<FillRequest>>>,
    pub(crate) peer_tx: Mutex<Option<std::sync::mpsc::SyncSender<FillRequest>>>,
    pub(crate) local_pending: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) peer_pending: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) has_peer: bool,
    pub(crate) completed: FillCompletedQueue,
    pub(crate) handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for FillWorker {
    fn drop(&mut self) {
        if let Ok(mut g) = self.local_tx.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.peer_tx.lock() {
            *g = None;
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub(crate) fn pin_fill_worker_cpu(lane_idx: usize) {
    // Pin background lanes to reserved housekeeping cores drained by `NumaExpertPool`:
    //   lane 0/1 -> GPU's local NUMA node core 1 (and its SMT sibling) for FillWorker
    //   lane 2   -> opposite NUMA node physical core 1 for `lk-stq-peer-exec` (zero collision!)
    #[cfg(target_os = "linux")]
    {
        let gpu_node = crate::cpu_pool::detect_gpu_numa_node();
        let other_node = if gpu_node == 0 { 1 } else { 0 };
        let path = if lane_idx == 2 {
            let p = format!("/sys/devices/system/node/node{other_node}/cpulist");
            if std::path::Path::new(&p).exists() {
                p
            } else {
                format!("/sys/devices/system/node/node{gpu_node}/cpulist")
            }
        } else {
            format!("/sys/devices/system/node/node{gpu_node}/cpulist")
        };
        if let Ok(txt) = std::fs::read_to_string(path) {
            let mut cpus = Vec::new();
            for part in txt.trim().split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        cpus.extend(s..=e);
                    }
                } else if let Ok(c) = part.parse::<usize>() {
                    cpus.push(c);
                }
            }
            let target = if lane_idx == 1 {
                cpus.get(cpus.len() / 2 + 1)
                    .copied()
                    .or_else(|| cpus.get(1).copied())
                    .or_else(|| cpus.first().copied())
            } else {
                cpus.get(1).copied().or_else(|| cpus.first().copied())
            };
            if let Some(cpu) = target {
                if cpu < libc::CPU_SETSIZE as usize {
                    unsafe {
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_ZERO(&mut set);
                        libc::CPU_SET(cpu, &mut set);
                        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = lane_idx;
}

impl FillWorker {
    #[inline]
    pub(crate) fn local_has_space(&self) -> bool {
        self.local_pending
            .load(std::sync::atomic::Ordering::Acquire)
            < FILL_QUEUE_CAP
    }

    #[inline]
    pub(crate) fn peer_has_space(&self) -> bool {
        self.has_peer
            && self.peer_pending.load(std::sync::atomic::Ordering::Acquire) < FILL_QUEUE_CAP
    }

    #[inline]
    pub(crate) fn has_capacity(&self) -> bool {
        self.local_has_space() || self.peer_has_space()
    }

    #[inline]
    pub(crate) fn is_idle(&self) -> bool {
        self.local_pending
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
            && self.peer_pending.load(std::sync::atomic::Ordering::Acquire) == 0
    }

    fn spawn_lane(
        name: &'static str,
        lane_idx: usize,
        main_device: i32,
        rx: std::sync::mpsc::Receiver<FillRequest>,
        pending: Arc<std::sync::atomic::AtomicUsize>,
        completed: FillCompletedQueue,
    ) -> Option<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                unsafe {
                    let _ = ffi::lk_cuda_set_device(main_device);
                }
                pin_fill_worker_cpu(lane_idx);
                let mut staging = PinnedHostBuf::new();
                while let Ok(req) = rx.recv() {
                    let src_for_dma: Option<*const c_void> = if req.src_pinned {
                        Some(req.src as *const c_void)
                    } else if let Ok(staged) = staging.ensure_bytes(req.bytes) {
                        unsafe {
                            if req.bytes >= 65536 {
                                ffi::lk_host_stream_memcpy_nt(
                                    staged as *mut c_void,
                                    req.src as *const c_void,
                                    req.bytes,
                                );
                            } else {
                                std::ptr::copy_nonoverlapping(
                                    req.src as *const u8,
                                    staged,
                                    req.bytes,
                                );
                            }
                        }
                        Some(staged as *const c_void)
                    } else {
                        None
                    };
                    let ok = if let Some(dma_src) = src_for_dma {
                        if let Some(pdev) = req.peer_dev {
                            let r0 = unsafe {
                                ffi::lk_peer_copy_fill(
                                    pdev,
                                    req.dst as *mut c_void,
                                    dma_src,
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
                                ffi::lk_cuda_copy_fill(req.dst as *mut c_void, dma_src, req.bytes)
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
                    completed
                        .lock()
                        .expect("fill completed")
                        .push((req.slot, req.layer, req.expert, ok));
                    pending.fetch_sub(1, std::sync::atomic::Ordering::Release);
                }
            })
            .ok()
    }

    pub(crate) fn spawn(main_device: i32, has_peer: bool) -> Self {
        let (local_tx, local_rx) = std::sync::mpsc::sync_channel::<FillRequest>(FILL_QUEUE_CAP);
        let (peer_tx, peer_rx) = std::sync::mpsc::sync_channel::<FillRequest>(FILL_QUEUE_CAP);
        let local_pending = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peer_pending = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let completed = Arc::new(Mutex::new(Vec::with_capacity(FILL_QUEUE_CAP * 2)));
        let mut handles = Vec::with_capacity(2);
        if let Some(h) = Self::spawn_lane(
            "tier-fill-local",
            0,
            main_device,
            local_rx,
            Arc::clone(&local_pending),
            Arc::clone(&completed),
        ) {
            handles.push(h);
        }
        if has_peer {
            if let Some(h) = Self::spawn_lane(
                "tier-fill-peer",
                1,
                main_device,
                peer_rx,
                Arc::clone(&peer_pending),
                Arc::clone(&completed),
            ) {
                handles.push(h);
            }
        }
        Self {
            local_tx: Mutex::new(Some(local_tx)),
            peer_tx: Mutex::new(if has_peer { Some(peer_tx) } else { None }),
            local_pending,
            peer_pending,
            has_peer,
            completed,
            handles,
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
    /// Optional per-slot device pointers and 256B-aligned capacities for tightly
    /// packed variable-width `.basalt` v8 (e.g. STQ-Trellis) expert tiers.
    pub(crate) packed_ptrs: Option<Box<[usize]>>,
    pub(crate) packed_caps: Option<Box<[usize]>>,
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
    /// Per-layer resident slot indices (`layer_slots[l]` for packed tiers; empty falls back to clock scan).
    pub(crate) layer_slots: Vec<Vec<usize>>,
    /// Unified session lookup count per `(layer, expert)` (`looks[layer * 1024 + expert]`).
    /// Untouched `.prof`-warmed slots stay at `0`, enabling best-fit eviction & ping-pong immunity.
    pub(crate) looks: Box<[std::sync::atomic::AtomicU32]>,
    pub(crate) look_layer_ticks: std::sync::atomic::AtomicU64,
    pub(crate) last_prompt_decay_tick: std::sync::atomic::AtomicU64,
    /// Per slot: (last use, heat). Heat counts uses (capped) and halves every
    /// `capacity` fills, so an expert that recurs every few tokens keeps its
    /// slot through runs of experts that come once.
    pub(crate) lru: Mutex<Vec<(u64, u32)>>,
    /// Recent misses per (layer, expert): fixed-point 8.8 EMA (`D-5b`) with periodic
    /// halving and hysteresis so one-shot cold misses never thrash hot resident experts.
    pub(crate) miss_ema: Box<[std::sync::atomic::AtomicU32]>,
    pub(crate) miss_decay_tick: std::sync::atomic::AtomicU64,
    /// Fallback miss counter map for out-of-grid `(layer, expert)` coordinates.
    pub(crate) misses_recent: Mutex<HashMap<(usize, usize), u32>>,
    /// Slots a queued kernel of the current layer still reads; eviction skips
    /// them so a later miss cannot overwrite an earlier expert's slot mid-layer.
    /// Stored as `(is_pinned_by_slot, pinned_list)` for O(1) pin/unpin/check.
    pub(crate) pinned: Mutex<(Vec<bool>, Vec<usize>)>,
    /// Clock hand for O(1) 64-sample approximate-LFU/LRU victim selection
    /// (replaces 9,141-slot linear HashSet scan that cost ~406us/fill).
    pub(crate) evict_hand: std::sync::atomic::AtomicUsize,
    /// Per-slot in-flight background DMA guard so eviction never reuses an active copy target.
    pub(crate) in_flight_slots: Box<[std::sync::atomic::AtomicBool]>,
    /// Set of `(layer, expert)` pairs currently queued/copying on either PCIe worker lane.
    pub(crate) in_flight_experts: Mutex<HashSet<(usize, usize)>>,
    /// Dedicated dual-PCIe background fill workers (GPU0 local + GPU1 peer).
    pub(crate) fill_worker: FillWorker,
    pub(crate) freeze_tier: bool,
    pub(crate) step_fills: std::sync::atomic::AtomicUsize,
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
        let miss_ema = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let looks = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            slot_bytes,
            // DeviceBuffer counts floats
            buffer: DeviceBuffer::alloc((slot_bytes * slots).div_ceil(4))?,
            local_slots: slots,
            peer,
            packed_ptrs: None,
            packed_caps: None,
            free: Mutex::new((0..total).collect()),
            resident: Mutex::new(HashMap::new()),
            resident_grid,
            layer_local_count,
            grid_epoch: std::sync::atomic::AtomicU64::new(0),
            slot_owner: Mutex::new(vec![None; total]),
            layer_slots: Vec::new(),
            looks,
            look_layer_ticks: std::sync::atomic::AtomicU64::new(0),
            last_prompt_decay_tick: std::sync::atomic::AtomicU64::new(0),
            lru: Mutex::new(vec![(0, 0); total]),
            miss_ema,
            miss_decay_tick: std::sync::atomic::AtomicU64::new(0),
            misses_recent: Mutex::new(HashMap::new()),
            pinned: Mutex::new((vec![false; total], Vec::with_capacity(128))),
            evict_hand: std::sync::atomic::AtomicUsize::new(0),
            in_flight_slots: (0..total)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            in_flight_experts: Mutex::new(HashSet::new()),
            fill_worker: FillWorker::spawn(main_device, peer_slots > 0),
            freeze_tier: std::env::var_os("LK_FREEZE_TIER").is_some(),
            step_fills: std::sync::atomic::AtomicUsize::new(0),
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

    /// Allocate raw VRAM buffers on GPU0 (`local_bytes`) and optional Peer GPU1
    /// (`peer_raw`), tightly pack variable-width experts at 256B alignment using
    /// weighted Bresenham interleaving, and asynchronously warm all slots.
    #[allow(clippy::type_complexity)]
    pub(crate) fn new_and_warm_packed(
        max_slot_bytes: usize,
        local_bytes: usize,
        peer_raw: Option<(i32, *mut c_void, usize)>,
        main_device: i32,
        pairs: &[(usize, usize)],
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<(Self, usize)> {
        let local_buf = DeviceBuffer::alloc_exact_bytes(local_bytes)?;
        let local_base = local_buf.as_ptr() as usize;
        let peer_bytes = peer_raw.as_ref().map(|p| p.2).unwrap_or(0);
        let peer_base = peer_raw.as_ref().map(|p| p.1 as usize).unwrap_or(0);
        let peer_dev = peer_raw.as_ref().map(|p| p.0);

        let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(pairs.len());
        let mut local_plan: Vec<(usize, usize, usize, usize, *const u8, usize, usize)> = Vec::new();
        let mut peer_plan: Vec<(usize, usize, usize, usize, *const u8, usize, usize)> = Vec::new();
        let mut local_used = 0usize;
        let mut peer_used = 0usize;
        let w_local = local_bytes;
        let w_peer = peer_bytes;
        let mut acc_local = 0usize;
        let mut acc_peer = 0usize;

        for &(l, e) in pairs {
            if !seen.insert((l, e)) {
                continue;
            }
            let (p, b) = blob(l, e)?;
            if b == 0 {
                continue;
            }
            let aligned = (b + 255) & !255;
            let fits_local = local_used.saturating_add(aligned) <= local_bytes;
            let fits_peer = peer_dev.is_some() && peer_used.saturating_add(aligned) <= peer_bytes;
            let use_peer = match (fits_local, fits_peer) {
                (false, false) => {
                    // Smaller experts later in the profile may still fit the slack tail.
                    if local_bytes.saturating_sub(local_used) < 1024
                        && peer_bytes.saturating_sub(peer_used) < 1024
                    {
                        break;
                    }
                    continue;
                }
                (false, true) => true,
                (true, false) => false,
                (true, true) => {
                    acc_local = acc_local.saturating_add(w_local);
                    acc_peer = acc_peer.saturating_add(w_peer);
                    if acc_peer >= acc_local {
                        acc_peer = acc_peer.saturating_sub(w_local.saturating_add(w_peer));
                        true
                    } else {
                        acc_local = acc_local.saturating_sub(w_local.saturating_add(w_peer));
                        false
                    }
                }
            };
            let orig_rank = local_plan.len() + peer_plan.len();
            if use_peer {
                peer_plan.push((l, e, peer_used, aligned, p, b, orig_rank));
                peer_used += aligned;
            } else {
                local_plan.push((l, e, local_used, aligned, p, b, orig_rank));
                local_used += aligned;
            }
        }

        let local_slots = local_plan.len();
        let peer_slots = peer_plan.len();
        let total = local_slots + peer_slots;
        let peer = peer_raw.map(|(device, ptr, _)| PeerSlots {
            ptr,
            device,
            slots: peer_slots,
        });

        let mut packed_ptrs = Vec::with_capacity(total);
        let mut packed_caps = Vec::with_capacity(total);
        let mut resident = HashMap::with_capacity(total);
        let mut slot_owner = vec![None; total];
        let mut layer_slots = vec![Vec::new(); TIER_GRID_LAYERS];
        let mut lru = vec![(0u64, 0u32); total];
        let resident_grid: Vec<std::sync::atomic::AtomicI32> = (0..TIER_GRID_LAYERS
            * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicI32::new(-1))
            .collect();
        let layer_local_count = (0..TIER_GRID_LAYERS)
            .map(|_| std::sync::atomic::AtomicUsize::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let miss_ema = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let looks = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let heat_for = |orig_rank: usize, _l: usize| -> u32 {
            if orig_rank < total / 4 {
                4
            } else if orig_rank < total / 2 {
                3
            } else if orig_rank < (total * 3) / 4 {
                2
            } else {
                1
            }
        };
        let used_for =
            |orig_rank: usize| -> u64 { (total.saturating_sub(orig_rank)).max(1) as u64 };

        for &(l, e, off, cap, src, len, orig_rank) in &local_plan {
            let dst = local_base + off;
            let rc =
                unsafe { ffi::lk_cuda_copy_fill(dst as *mut c_void, src as *const c_void, len) };
            check(rc, "expert tier packed warm local")?;
            let slot = packed_ptrs.len();
            packed_ptrs.push(dst);
            packed_caps.push(cap);
            resident.insert((l, e), slot);
            if l < TIER_GRID_LAYERS && e < TIER_GRID_EXPERTS {
                resident_grid[l * TIER_GRID_EXPERTS + e]
                    .store(slot as i32, std::sync::atomic::Ordering::Release);
                layer_local_count[l].fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            slot_owner[slot] = Some((l, e));
            if l < TIER_GRID_LAYERS {
                layer_slots[l].push(slot);
            }
            lru[slot] = (used_for(orig_rank), heat_for(orig_rank, l));
        }
        if let Some(pdev) = peer_dev {
            for &(l, e, off, cap, src, len, orig_rank) in &peer_plan {
                let dst = peer_base + off;
                let rc = unsafe {
                    ffi::lk_peer_copy_fill(pdev, dst as *mut c_void, src as *const c_void, len)
                };
                check(rc, "expert tier packed warm peer")?;
                let slot = packed_ptrs.len();
                packed_ptrs.push(dst);
                packed_caps.push(cap);
                resident.insert((l, e), slot);
                if l < TIER_GRID_LAYERS && e < TIER_GRID_EXPERTS {
                    resident_grid[l * TIER_GRID_EXPERTS + e]
                        .store(slot as i32, std::sync::atomic::Ordering::Release);
                }
                slot_owner[slot] = Some((l, e));
                if l < TIER_GRID_LAYERS {
                    layer_slots[l].push(slot);
                }
                lru[slot] = (used_for(orig_rank), heat_for(orig_rank, l));
            }
        }
        if local_slots > 0 {
            check(
                unsafe { ffi::lk_cuda_copy_event_record() },
                "packed warm copy event record",
            )?;
            check(
                unsafe { ffi::lk_cuda_copy_event_wait() },
                "packed warm copy event wait",
            )?;
        }
        if let Some(pdev) = peer_dev {
            if peer_slots > 0 {
                check(
                    unsafe { ffi::lk_peer_copy_event_record(pdev) },
                    "packed warm peer copy event record",
                )?;
                check(
                    unsafe { ffi::lk_peer_copy_event_wait(pdev) },
                    "packed warm peer copy event wait",
                )?;
            }
        }

        eprintln!(
            "expert tier (packed 256B): local {local_slots} ({:.2}/{:.2} GiB) + peer {peer_slots} ({:.2}/{:.2} GiB) = {total} experts",
            local_used as f64 / 1073741824.0,
            local_bytes as f64 / 1073741824.0,
            peer_used as f64 / 1073741824.0,
            peer_bytes as f64 / 1073741824.0,
        );

        Ok((
            Self {
                slot_bytes: max_slot_bytes,
                buffer: local_buf,
                local_slots,
                peer,
                packed_ptrs: Some(packed_ptrs.into_boxed_slice()),
                packed_caps: Some(packed_caps.into_boxed_slice()),
                free: Mutex::new(VecDeque::new()),
                resident: Mutex::new(resident),
                resident_grid,
                layer_local_count,
                grid_epoch: std::sync::atomic::AtomicU64::new(1),
                slot_owner: Mutex::new(slot_owner),
                layer_slots,
                looks,
                look_layer_ticks: std::sync::atomic::AtomicU64::new(0),
                last_prompt_decay_tick: std::sync::atomic::AtomicU64::new(0),
                lru: Mutex::new(lru),
                miss_ema,
                miss_decay_tick: std::sync::atomic::AtomicU64::new(0),
                misses_recent: Mutex::new(HashMap::new()),
                pinned: Mutex::new((vec![false; total], Vec::with_capacity(128))),
                evict_hand: std::sync::atomic::AtomicUsize::new(0),
                in_flight_slots: (0..total)
                    .map(|_| std::sync::atomic::AtomicBool::new(false))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                in_flight_experts: Mutex::new(HashSet::new()),
                fill_worker: FillWorker::spawn(main_device, peer_slots > 0),
                freeze_tier: std::env::var_os("LK_FREEZE_TIER").is_some(),
                step_fills: std::sync::atomic::AtomicUsize::new(0),
                filled: std::sync::atomic::AtomicU64::new(0),
                clock: std::sync::atomic::AtomicU64::new((total as u64).saturating_add(2)),
                hits: std::sync::atomic::AtomicU64::new(0),
                misses: std::sync::atomic::AtomicU64::new(0),
            },
            total,
        ))
    }

    #[inline]
    pub(crate) fn slot_fits(&self, slot: usize, bytes: usize) -> bool {
        match &self.packed_caps {
            Some(caps) => slot < caps.len() && caps[slot] >= bytes,
            None => bytes <= self.slot_bytes,
        }
    }

    /// Device pointer of a slot (local HBM or the peer GPU over P2P).
    pub(crate) fn slot_ptr(&self, slot: usize) -> *mut u8 {
        if let Some(ptrs) = &self.packed_ptrs {
            return ptrs[slot] as *mut u8;
        }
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

    /// Pin all `pin_slots` so queued layer kernels cannot be evicted mid-layer,
    /// count `pin_slots.len()` hits, and bump LRU recency/heat only for `lru_touch_slots`.
    pub(crate) fn pin_only_and_count_hits(&self, pin_slots: &[usize], lru_touch_slots: &[usize]) {
        if pin_slots.is_empty() {
            return;
        }
        if !lru_touch_slots.is_empty() {
            let n_touch = lru_touch_slots.len() as u64;
            let base_clock = self
                .clock
                .fetch_add(n_touch, std::sync::atomic::Ordering::Relaxed);
            let mut lru = self.lru.lock().expect("tier lru");
            for (i, &slot) in lru_touch_slots.iter().enumerate() {
                if slot < lru.len() {
                    lru[slot] = (base_clock + i as u64, (lru[slot].1 + 1).min(15));
                }
            }
        }
        {
            let mut p = self.pinned.lock().expect("pin");
            let (flags, list) = &mut *p;
            for &slot in pin_slots {
                if slot < flags.len() && !flags[slot] {
                    flags[slot] = true;
                    list.push(slot);
                }
            }
        }
        self.hits
            .fetch_add(pin_slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record a miss and bump the lock-free fixed-point 8.8 EMA by `bump` (capped at `2048`).
    /// Returns the updated EMA value (`0` if frozen or `bump == 0`).
    #[allow(dead_code)]
    pub(crate) fn record_miss_and_bump_ema(
        &self,
        layer: usize,
        expert: usize,
        bump: u32,
        count_miss: bool,
    ) -> u32 {
        if count_miss {
            self.misses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.freeze_tier || bump == 0 {
            return 0;
        }
        if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            let slot_idx = layer * TIER_GRID_EXPERTS + expert;
            let prev = self.miss_ema[slot_idx].load(std::sync::atomic::Ordering::Relaxed);
            let next = (prev.saturating_add(bump)).min(2048);
            self.miss_ema[slot_idx].store(next, std::sync::atomic::Ordering::Relaxed);
            let tick = self
                .miss_decay_tick
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if tick.is_multiple_of(4096) {
                for cell in self.miss_ema.iter() {
                    let v = cell.load(std::sync::atomic::Ordering::Relaxed);
                    if v != 0 {
                        cell.store(v >> 1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            next
        } else {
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
            n * 256
        }
    }

    #[inline]
    pub(crate) fn decay_session_looks(&self, shift: u32) {
        if self.freeze_tier {
            return;
        }
        for cell in self.looks.iter() {
            let v = cell.load(std::sync::atomic::Ordering::Relaxed);
            if v != 0 {
                cell.store(v >> shift, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn maybe_decay_on_new_prompt(&self) {
        if self.freeze_tier {
            return;
        }
        let cur = self
            .look_layer_ticks
            .load(std::sync::atomic::Ordering::Relaxed);
        let prev = self
            .last_prompt_decay_tick
            .load(std::sync::atomic::Ordering::Relaxed);
        if cur.saturating_sub(prev) >= 1_600 {
            self.last_prompt_decay_tick
                .store(cur, std::sync::atomic::Ordering::Relaxed);
            self.decay_session_looks(1);
        }
    }

    #[inline]
    pub(crate) fn note_look(&self, layer: usize, expert: usize, add: u32) -> u32 {
        if add == 0 || layer >= TIER_GRID_LAYERS || expert >= TIER_GRID_EXPERTS {
            return 0;
        }
        let idx = layer * TIER_GRID_EXPERTS + expert;
        let prev = self.looks[idx].load(std::sync::atomic::Ordering::Relaxed);
        let next = prev.saturating_add(add).min(65535);
        self.looks[idx].store(next, std::sync::atomic::Ordering::Relaxed);
        next
    }

    #[inline]
    pub(crate) fn tick_decode_looks_decay(&self) {
        if self.freeze_tier {
            return;
        }
        let tick = self
            .look_layer_ticks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if tick.is_multiple_of(10_240) {
            self.last_prompt_decay_tick
                .store(tick, std::sync::atomic::Ordering::Relaxed);
            self.decay_session_looks(1);
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn try_async_promote_decode_with_looks(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        src_pinned: bool,
        cand_looks: u32,
        max_lane_pending: usize,
    ) -> Result<Option<usize>> {
        let allow_local = self
            .fill_worker
            .local_pending
            .load(std::sync::atomic::Ordering::Acquire)
            < max_lane_pending;
        let allow_peer = self.fill_worker.has_peer
            && self
                .fill_worker
                .peer_pending
                .load(std::sync::atomic::Ordering::Acquire)
                < max_lane_pending;
        if self.freeze_tier || (!allow_local && !allow_peer) {
            return Ok(None);
        }
        self.commit_completed_fill();
        self.fill_core_opts(
            layer,
            expert,
            host,
            bytes,
            true,
            src_pinned,
            u32::MAX,
            Some(cand_looks),
            allow_local,
            allow_peer,
        )
    }

    pub(crate) fn try_async_promote_with_looks(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        src_pinned: bool,
        cand_looks: u32,
    ) -> Result<Option<usize>> {
        if self.freeze_tier || !self.fill_worker.has_capacity() {
            return Ok(None);
        }
        self.commit_completed_fill();
        self.fill_core_opts(
            layer,
            expert,
            host,
            bytes,
            true,
            src_pinned,
            u32::MAX,
            Some(cand_looks),
            true,
            true,
        )
    }

    /// Dispatch a non-blocking background promotion to `FillWorker` if either PCIe queue has room.
    #[allow(dead_code)]
    pub(crate) fn try_async_promote(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
    ) -> Result<Option<usize>> {
        self.try_async_promote_opts(layer, expert, host, bytes, false)
    }

    pub(crate) fn try_async_promote_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        src_pinned: bool,
    ) -> Result<Option<usize>> {
        self.try_async_promote_margin_opts(layer, expert, host, bytes, src_pinned, u32::MAX)
    }

    pub(crate) fn try_async_promote_margin_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        src_pinned: bool,
        candidate_ema: u32,
    ) -> Result<Option<usize>> {
        self.try_async_promote_lanes(
            layer,
            expert,
            host,
            bytes,
            src_pinned,
            candidate_ema,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_async_promote_lanes(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        src_pinned: bool,
        candidate_ema: u32,
        allow_local_lane: bool,
        allow_peer_lane: bool,
    ) -> Result<Option<usize>> {
        if self.freeze_tier
            || (!allow_local_lane && !allow_peer_lane)
            || !self.fill_worker.has_capacity()
        {
            return Ok(None);
        }
        self.commit_completed_fill();
        let res = self.fill_margin_lanes_opts(
            layer,
            expert,
            host,
            bytes,
            true,
            src_pinned,
            candidate_ema,
            allow_local_lane,
            allow_peer_lane,
        )?;
        if res.is_some() && layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            let slot_idx = layer * TIER_GRID_EXPERTS + expert;
            self.miss_ema[slot_idx].store(0, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(res)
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
            return self.fill(layer, expert, host, bytes, false);
        }
        if !allow_async_fill || self.freeze_tier {
            return Ok(None);
        }
        // Lock-free fixed-point 8.8 EMA (`D-5b`): bump by +256 (1.0 miss), cap at 2048 (8.0),
        // decay all entries by half every 4096 misses, and require hysteresis `ema >= 640`
        // (>= 2.5 effective recent misses) before dispatching a background promotion.
        let promote = if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            let slot_idx = layer * TIER_GRID_EXPERTS + expert;
            let prev = self.miss_ema[slot_idx].load(std::sync::atomic::Ordering::Relaxed);
            let next = (prev.saturating_add(256)).min(2048);
            self.miss_ema[slot_idx].store(next, std::sync::atomic::Ordering::Relaxed);
            let tick = self
                .miss_decay_tick
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if tick.is_multiple_of(4096) {
                for cell in self.miss_ema.iter() {
                    let v = cell.load(std::sync::atomic::Ordering::Relaxed);
                    if v != 0 {
                        cell.store(v >> 1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            if next >= 640 {
                // Reset after promotion attempt so hysteresis prevents rapid re-queueing.
                self.miss_ema[slot_idx].store(next >> 1, std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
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
            recent >= 3
        };
        if !promote {
            return Ok(None);
        }
        // Only dispatch to a background worker if either PCIe queue has room (~2us non-blocking!).
        if !self.fill_worker.has_capacity() {
            return Ok(None);
        }
        self.commit_completed_fill();
        self.fill(layer, expert, host, bytes, true)
    }

    /// Commit any DMA-completed background fills into `resident` (called before
    /// layer lookups and before starting a new background fill).
    pub(crate) fn commit_completed_fill(&self) {
        let done: Vec<(usize, usize, usize, bool)> = {
            let mut g = self.fill_worker.completed.lock().expect("fill completed");
            if g.is_empty() {
                return;
            }
            std::mem::take(&mut *g)
        };
        const PROMOTE_INIT_HEAT: u32 = 5;
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        let mut in_flight_exp = self.in_flight_experts.lock().expect("in_flight_experts");
        let mut free = self.free.lock().expect("tier free");
        let half_every = (lru.len() * 2).max(2048) as u64;
        for (slot, layer, expert, ok) in done {
            if slot < self.in_flight_slots.len() {
                self.in_flight_slots[slot].store(false, std::sync::atomic::Ordering::Release);
            }
            in_flight_exp.remove(&(layer, expert));
            if !ok || resident.contains_key(&(layer, expert)) {
                free.push_back(slot);
                continue;
            }
            let clock = self
                .clock
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            resident.insert((layer, expert), slot);
            self.set_grid(layer, expert, slot as i32);
            slot_owner[slot] = Some((layer, expert));
            lru[slot] = (clock, PROMOTE_INIT_HEAT);
            let filled = self
                .filled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if filled.is_multiple_of(half_every) {
                for (_, heat) in lru.iter_mut() {
                    *heat >>= 1;
                }
            }
        }
    }

    /// Fill a slot for `(layer, expert)` from host RAM: when `async_` is true,
    /// dispatches to the local or peer background fill worker (~2us host cost)
    /// and does not expose `(layer, expert)` in `resident` until DMA finishes;
    /// when false, performs a synchronous stream-ordered fill on the compute stream.
    pub(crate) fn fill(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
    ) -> Result<Option<usize>> {
        self.fill_opts(layer, expert, host, bytes, async_, false)
    }

    pub(crate) fn fill_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
        src_pinned: bool,
    ) -> Result<Option<usize>> {
        self.fill_margin_opts(layer, expert, host, bytes, async_, src_pinned, u32::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_margin_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
        src_pinned: bool,
        candidate_ema: u32,
    ) -> Result<Option<usize>> {
        self.fill_margin_lanes_opts(
            layer,
            expert,
            host,
            bytes,
            async_,
            src_pinned,
            candidate_ema,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_margin_lanes_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
        src_pinned: bool,
        candidate_ema: u32,
        allow_local_lane: bool,
        allow_peer_lane: bool,
    ) -> Result<Option<usize>> {
        self.fill_core_opts(
            layer,
            expert,
            host,
            bytes,
            async_,
            src_pinned,
            candidate_ema,
            None,
            allow_local_lane,
            allow_peer_lane,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_core_opts(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
        src_pinned: bool,
        candidate_ema: u32,
        cand_looks: Option<u32>,
        allow_local_lane: bool,
        allow_peer_lane: bool,
    ) -> Result<Option<usize>> {
        const MAX_HEAT: u32 = 15;
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let allow_local = !async_ || (allow_local_lane && self.fill_worker.local_has_space());
        let allow_peer = !async_ || (allow_peer_lane && self.fill_worker.peer_has_space());
        if async_ && !allow_local && !allow_peer {
            return Ok(None);
        }
        let lane_ok = |idx: usize| -> bool {
            if idx < self.local_slots {
                allow_local
            } else {
                allow_peer
            }
        };
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        if let Some(&slot) = resident.get(&(layer, expert)) {
            lru[slot] = (clock, MAX_HEAT);
            return Ok(Some(slot));
        }
        let mut in_flight_exp = self.in_flight_experts.lock().expect("in_flight_experts");
        if async_ && in_flight_exp.contains(&(layer, expert)) {
            return Ok(None);
        }
        let (slot, was_eviction) = {
            let free_fit = {
                let mut free = self.free.lock().expect("tier free");
                free.iter()
                    .position(|&s| {
                        lane_ok(s)
                            && !self.in_flight_slots[s].load(std::sync::atomic::Ordering::Acquire)
                            && self.slot_fits(s, bytes)
                    })
                    .and_then(|pos| free.remove(pos))
            };
            match free_fit {
                Some(s) => (s, false),
                None => {
                    let pinned = self.pinned.lock().expect("pin");
                    let flags = &pinned.0;
                    let n_slots = lru.len();
                    if n_slots == 0 {
                        return Ok(None);
                    }
                    let use_layer_scan =
                        layer < self.layer_slots.len() && !self.layer_slots[layer].is_empty();
                    let Some(s) = (if use_layer_scan {
                        // Clean-room per-layer best-fit + session `looks` victim selection:
                        // scans only `layer`'s resident slots (~73), picks untouched `.prof`
                        // (`looks == 0`) slots best-fit by capacity first, and refuses to
                        // evict active slots unless `cand_looks >= victim_looks + 1`.
                        let mut best_layer: Option<(usize, (u32, usize, u64, usize))> = None;
                        for &idx in &self.layer_slots[layer] {
                            if flags[idx]
                                || !lane_ok(idx)
                                || self.in_flight_slots[idx]
                                    .load(std::sync::atomic::Ordering::Acquire)
                                || !self.slot_fits(idx, bytes)
                            {
                                continue;
                            }
                            let vo_looks = match slot_owner[idx] {
                                Some((ol, oe))
                                    if ol < TIER_GRID_LAYERS && oe < TIER_GRID_EXPERTS =>
                                {
                                    self.looks[ol * TIER_GRID_EXPERTS + oe]
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                }
                                _ => 0,
                            };
                            let cap = self
                                .packed_caps
                                .as_ref()
                                .map_or(self.slot_bytes, |c| c[idx]);
                            let (used, _) = lru[idx];
                            let key = (vo_looks, if vo_looks == 0 { cap } else { 0 }, used, cap);
                            if best_layer.is_none_or(|(_, bk)| key < bk) {
                                best_layer = Some((idx, key));
                            }
                        }
                        match best_layer {
                            Some((idx, (victim_looks, _, _, _))) => {
                                if async_ {
                                    if let Some(cl) = cand_looks {
                                        if victim_looks > 0 && cl < victim_looks.saturating_add(2) {
                                            return Ok(None);
                                        }
                                    }
                                }
                                Some(idx)
                            }
                            None => None,
                        }
                    } else {
                        // O(1) 64-sample clock-hand eviction fallback for non-packed uniform tiers.
                        let hand = self
                            .evict_hand
                            .fetch_add(32, std::sync::atomic::Ordering::Relaxed);
                        let mut best: Option<(usize, (u32, u64))> = None;
                        let mut consider_range = |lo: usize, hi: usize, max_s: usize| {
                            let span = hi.saturating_sub(lo);
                            if span == 0 {
                                return;
                            }
                            let cnt = span.min(max_s);
                            let base = hand % span;
                            for off in 0..cnt {
                                let idx = lo + (base + off) % span;
                                if flags[idx]
                                    || !lane_ok(idx)
                                    || self.in_flight_slots[idx]
                                        .load(std::sync::atomic::Ordering::Acquire)
                                    || !self.slot_fits(idx, bytes)
                                {
                                    continue;
                                }
                                let (used, heat) = lru[idx];
                                let key = (heat, used);
                                if best.is_none_or(|(_, bk)| key < bk) {
                                    best = Some((idx, key));
                                }
                            }
                        };
                        if allow_local
                            && allow_peer
                            && self.local_slots > 0
                            && n_slots > self.local_slots
                        {
                            consider_range(0, self.local_slots, 32);
                            consider_range(self.local_slots, n_slots, 32);
                        } else if allow_local {
                            consider_range(0, self.local_slots.min(n_slots), 64);
                        } else if allow_peer && n_slots > self.local_slots {
                            consider_range(self.local_slots, n_slots, 64);
                        }
                        match best {
                            Some((idx, (victim_heat, _))) => {
                                if async_ && victim_heat >= 8 && candidate_ema < 768 {
                                    return Ok(None);
                                }
                                Some(idx)
                            }
                            None => (0..n_slots).find(|&idx| {
                                !flags[idx]
                                    && lane_ok(idx)
                                    && !self.in_flight_slots[idx]
                                        .load(std::sync::atomic::Ordering::Acquire)
                                    && self.slot_fits(idx, bytes)
                            }),
                        }
                    }) else {
                        return Ok(None);
                    };
                    if let Some(old_key) = slot_owner[s].take() {
                        resident.remove(&old_key);
                        self.set_grid(old_key.0, old_key.1, -1);
                    }
                    (s, true)
                }
            }
        };
        let dst = self.slot_ptr(slot) as *mut c_void;
        if async_ {
            let is_peer = self.is_peer(slot);
            self.in_flight_slots[slot].store(true, std::sync::atomic::Ordering::Release);
            in_flight_exp.insert((layer, expert));
            let pending_cnt = if is_peer {
                &self.fill_worker.peer_pending
            } else {
                &self.fill_worker.local_pending
            };
            pending_cnt.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            drop(in_flight_exp);
            drop(lru);
            drop(slot_owner);
            drop(resident);
            let peer_dev = if is_peer {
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
                src_pinned,
            };
            let tx_mu = if is_peer {
                &self.fill_worker.peer_tx
            } else {
                &self.fill_worker.local_tx
            };
            let sent = tx_mu
                .lock()
                .expect("fill tx")
                .as_ref()
                .is_some_and(|tx| tx.try_send(req).is_ok());
            if !sent {
                pending_cnt.fetch_sub(1, std::sync::atomic::Ordering::Release);
                self.in_flight_slots[slot].store(false, std::sync::atomic::Ordering::Release);
                self.in_flight_experts
                    .lock()
                    .expect("in_flight_experts")
                    .remove(&(layer, expert));
                self.free.lock().expect("tier free").push_back(slot);
                return Ok(None);
            }
            return Ok(Some(slot));
        }
        drop(in_flight_exp);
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
        let n_slots = lru.len().max(1);
        let res_cnt = resident.len();
        if !was_eviction {
            let init_heat = (15usize.saturating_sub(((res_cnt.saturating_sub(1)) * 8) / n_slots))
                .clamp(7, 15) as u32;
            lru[slot] = (clock, init_heat);
        } else {
            lru[slot] = (clock, MAX_HEAT);
            let filled = self
                .filled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            // Periodically decay heat so old-topic experts give way to the current workload.
            let half_every = (lru.len() * 2).max(2048) as u64;
            if filled.is_multiple_of(half_every) {
                for (_, heat) in lru.iter_mut() {
                    *heat >>= 1;
                }
            }
        }
        Ok(Some(slot))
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
    /// fills into `resident` and returns whether either PCIe worker queue has space.
    pub(crate) fn begin_layer(&self, layer: usize) -> Result<bool> {
        if layer == 0 {
            self.step_fills
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.commit_completed_fill();
        Ok(self.fill_worker.has_capacity())
    }

    pub(crate) fn record_step_fill(&self) {
        self.step_fills
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn step_fills(&self) -> usize {
        self.step_fills.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Wait until any in-flight background fills finish touching the copy streams
    /// (called before large-M prefill borrows `g_copy_stream` for its streaming ring).
    pub(crate) fn wait_bg_fill_idle(&self) {
        while !self.fill_worker.is_idle() {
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

#[cfg(test)]
use crate::ple_io::upload_packed_rows_and_dequant;
pub(crate) use crate::ple_io::{
    dequant_e4m3_to_device, gather_raw_rows_direct_or_slice, EngramPrefetcher,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::QuantType;

    #[test]
    fn q5_k_and_q6_k_gpu_dequant_bit_exact() {
        let mut cc_maj = 0;
        let mut cc_min = 0;
        let mut name = [0i8; 64];
        if unsafe { ffi::lk_cuda_init(0, &mut cc_maj, &mut cc_min, name.as_mut_ptr(), 64) } != 0 {
            return;
        }
        // Deterministic pseudo-random blocks (avoid NaN/Inf half exponents).
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let n_rows = 4usize;
        let cols = 512usize;
        for (dtype, row_bytes, f16_offs) in [
            (QuantType::Q5K, (cols / 256) * 176, vec![0usize, 2usize]),
            (QuantType::Q6K, (cols / 256) * 210, vec![208usize]),
        ] {
            let mut raw = vec![0u8; n_rows * row_bytes];
            let bpb = dtype.bytes_per_block().unwrap();
            for b in raw.chunks_exact_mut(bpb) {
                for byte in b.iter_mut() {
                    *byte = next_u8();
                }
                for &off in &f16_offs {
                    // Finite normal fp16 (0x2800..0x3C00)
                    let h = 0x2800u16 | ((next_u8() as u16) << 2);
                    b[off] = (h & 0xff) as u8;
                    b[off + 1] = (h >> 8) as u8;
                }
            }
            let mut cpu_out = vec![0f32; n_rows * cols];
            for r in 0..n_rows {
                gguf::dequant::dequantize_into(
                    dtype,
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &mut cpu_out[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            let d_out =
                upload_packed_rows_and_dequant(dtype, n_rows, cols, row_bytes, &raw).unwrap();
            let gpu_out = d_out.to_vec(n_rows * cols).unwrap();
            let mut max_diff = 0.0f32;
            for (i, (&c, &g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
                let d = (c - g).abs();
                if d > max_diff {
                    max_diff = d;
                }
                assert_eq!(
                    c.to_bits(),
                    g.to_bits(),
                    "{dtype} mismatch at {i}: cpu={c} ({:#x}) gpu={g} ({:#x})",
                    c.to_bits(),
                    g.to_bits()
                );
            }
            eprintln!("{dtype} GPU dequant bit-exact: max_diff={max_diff}");
        }
    }
}
