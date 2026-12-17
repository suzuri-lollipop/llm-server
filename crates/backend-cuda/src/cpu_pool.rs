//! NUMA-pinned persistent CPU worker pool for cache-missed NVFP4 MoE experts.
//!
//! Works hand-in-hand with `basalt::Pack::stage_experts_in_ram`:
//! * Rows `[0 .. rows/2)` of every expert's `gate`, `up`, and `down` live on
//!   NUMA node 0; rows `[rows/2 .. rows)` live on NUMA node 1.
//! * Node 0 physical cores ONLY read rows `[0 .. rows/2)`; node 1 physical
//!   cores ONLY read rows `[rows/2 .. rows)`. Even when a single expert misses,
//!   all physical cores on both sockets read 100% local DRAM.
//! * Multiple tokens routed to the same missed expert are grouped into one
//!   [`CpuExpertJob`] and evaluated in batched AVX2 (`lk_nvfp4_*_rows_q8`), so
//!   DRAM traffic stays flat up to 8 tokens per expert.
//! * Supports zero-copy direct output into mapped pinned host memory with an
//!   atomic GPU doorbell release written by the last finishing worker, so GPU0
//!   wakes up immediately while the host thread overlaps enqueueing the next layer.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

impl PaddedAtomicUsize {
    fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

/// One missed expert and its slice into the flat reusable buffers of [`SharedBatch`].
struct CpuExpertJob {
    /// Base pointer to `[gate | up | down]` in NUMA-striped host RAM.
    blob_ptr: usize,
    scales: [f32; 4],
    /// Offset and count into `all_tokens`, `all_weights`, and `act_buf`.
    pair_offset: usize,
    pair_len: usize,
    /// Offset (in floats) into `all_x_packed`.
    x_offset: usize,
}

/// 64-byte cache-line aligned byte buffer for AVX2 `lk_q8_act64_t` blocks
/// (satisfies C11 `aligned(32)` contract and eliminates 50% L1D split loads).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine([u8; 64]);

struct AlignedBytes64 {
    lines: Vec<CacheLine>,
}

impl AlignedBytes64 {
    fn new() -> Self {
        Self { lines: Vec::new() }
    }

    fn ensure_bytes(&mut self, bytes: usize) {
        let need_lines = bytes.div_ceil(64);
        if self.lines.len() < need_lines {
            self.lines.resize(need_lines, CacheLine([0u8; 64]));
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.lines.as_ptr() as *const u8
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.lines.as_mut_ptr() as *mut u8
    }
}

struct SharedBatch {
    jobs: Vec<CpuExpertJob>,
    all_tokens: Vec<i32>,
    all_weights: Vec<f32>,
    all_x_packed: Vec<f32>,
    all_x_q8: AlignedBytes64,
    /// Per-pair raw pointers into `all_x_q8` (stored as `usize` for `Send`).
    all_x_q8_ptrs: Vec<usize>,
    act_buf: Vec<f32>,
    act_q8_buf: AlignedBytes64,
    out_acc: Vec<f32>,
    /// Optional external destination buffer (e.g. mapped pinned `h_out`).
    /// When non-zero, Phase 2 writes directly here instead of `out_acc`.
    out_dst_ptr: usize,
    /// Optional external FP16 destination buffer (e.g. `cpu_h2d_pinned` for `m > 64`).
    /// When non-zero, Phase 2 converts L1D-hot `local_out` slices straight into FP16.
    out_dst_f16_ptr: usize,
    /// Optional mapped pinned doorbell flag (`*mut u32`) written with `doorbell_seq`
    /// by the last finishing worker right after Phase 2 completes.
    doorbell_ptr: usize,
    doorbell_seq: u32,
    dispatch_start: Instant,
    finish_us: AtomicU64,
    total_m: usize,
    total_pairs: usize,
    hidden: usize,
    ffn: usize,
    limit: f32,
    gu_row_bytes: usize,
    d_row_bytes: usize,
    x_q8_row_bytes: usize,
    act_q8_row_bytes: usize,
    x_host_ptr: usize,
    x_host_f16_ptr: usize,
    use_q8: bool,
    parallel_x_q8: bool,
    p1_chunks: usize,
    p1_inline_q8: bool,
    p2_row_dynamic: bool,
}

struct PoolInner {
    side_totals: [usize; 2],
    active_sides: usize,
    split_mode: bool,
    /// Reserved physical CPU for the dispatching/CUDA engine thread (e.g. CPU 0
    /// on dual-socket or a dedicated P-core on single-socket hybrid CPUs) so it
    /// never migrates onto a worker core or its HT sibling.
    host_cpu: Option<usize>,
    /// Spin-wait budget (microseconds) before workers park on the condvar.
    spin_budget_us: u64,
    generation: AtomicU64,
    all_done_gen: AtomicU64,
    /// Optional Phase-0 parallel input activation quantization (`total_m > 32`).
    p0_next: PaddedAtomicUsize,
    node_p0_done: [PaddedAtomicUsize; 2],
    /// Per-socket cache-line-isolated task & barrier counters (zero cross-socket RMWs!).
    node_p1_next: [PaddedAtomicUsize; 2],
    node_p1_done: [PaddedAtomicUsize; 2],
    node_p1_q8_next: [PaddedAtomicUsize; 2],
    node_p1_q8_done: [PaddedAtomicUsize; 2],
    node_p2_next: [PaddedAtomicUsize; 2],
    node_p2_done: [PaddedAtomicUsize; 2],
    p2_sides_done: PaddedAtomicUsize,
    parked_workers: AtomicUsize,
    shutdown: AtomicBool,
    // Raw pointer to current batch while a dispatch is live (valid from
    // generation increment until all_done_gen == expected_gen).
    batch_ptr: AtomicUsize,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
}

/// Persistent dual-socket NUMA-pinned thread pool.
pub struct NumaExpertPool {
    inner: Arc<PoolInner>,
    /// Exclusive flag serializing dispatches (one layer at a time; makes [`CpuJobHandle`] `Send`).
    active: AtomicBool,
    /// Reusable scratch buffers to avoid per-layer heap churn.
    scratch: Mutex<Box<SharedBatch>>,
    _threads: Vec<std::thread::JoinHandle<()>>,
}

/// In-flight CPU expert computation that can be overlapped with GPU work.
pub struct CpuJobHandle<'a> {
    pool: &'a NumaExpertPool,
    expected_gen: u64,
    total_elems: usize,
    wrote_direct: bool,
    done: bool,
}

impl<'a> CpuJobHandle<'a> {
    fn wait_inner(&mut self) -> u64 {
        if self.done {
            return 0;
        }
        let inner = &self.pool.inner;
        while inner.all_done_gen.load(Ordering::Acquire) < self.expected_gen {
            std::hint::spin_loop();
        }
        inner.batch_ptr.store(0, Ordering::Release);
        let us = {
            let batch = self.pool.scratch.lock().expect("cpu pool scratch");
            batch.finish_us.load(Ordering::Relaxed)
        };
        self.done = true;
        self.pool.active.store(false, Ordering::Release);
        us
    }

    /// Wait for all NUMA workers to finish Phase 2 (for direct-output doorbell mode)
    /// and return pure CPU compute duration in microseconds.
    pub fn wait_done(mut self) -> u64 {
        self.wait_inner()
    }

    /// Wait for all NUMA workers to finish Phase 2 and copy the reduced
    /// `[total_m, hidden]` output directly into `dst` (e.g. a pinned H2D buffer).
    pub fn join_into(self, dst: &mut [f32]) {
        let _ = self.join_into_us(dst);
    }

    /// Like [`Self::join_into`], also returning pure CPU compute duration in microseconds
    /// measured from dispatch to the last finishing worker (independent of GPU overlap).
    pub fn join_into_us(mut self, dst: &mut [f32]) -> u64 {
        if self.done {
            return 0;
        }
        let inner = &self.pool.inner;
        while inner.all_done_gen.load(Ordering::Acquire) < self.expected_gen {
            std::hint::spin_loop();
        }
        inner.batch_ptr.store(0, Ordering::Release);
        let us = {
            let batch = self.pool.scratch.lock().expect("cpu pool scratch");
            if !self.wrote_direct {
                dst[..self.total_elems].copy_from_slice(&batch.out_acc[..self.total_elems]);
            }
            batch.finish_us.load(Ordering::Relaxed)
        };
        self.done = true;
        self.pool.active.store(false, Ordering::Release);
        us
    }

    /// Wait for all NUMA workers to finish Phase 2 and return the reduced
    /// `[total_m, hidden]` output slice (copied into a fresh compact Vec).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn join(self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.total_elems];
        self.join_into(&mut out);
        out
    }
}

impl Drop for CpuJobHandle<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.wait_inner();
        }
    }
}

#[cfg(target_os = "linux")]
fn physical_cpus_for_node(node: usize) -> Vec<usize> {
    let path = format!("/sys/devices/system/node/node{node}/cpulist");
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut all = Vec::new();
    for part in text.trim().split(',') {
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                all.extend(s..=e);
            }
        } else if let Ok(c) = part.parse::<usize>() {
            all.push(c);
        }
    }
    // Keep one thread per physical core (first sibling in thread_siblings_list).
    let mut seen_cores = std::collections::HashSet::new();
    let mut phys = Vec::new();
    for cpu in all {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let primary = std::fs::read_to_string(sib_path)
            .ok()
            .and_then(|s| {
                s.trim()
                    .split([',', '-'])
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .unwrap_or(cpu);
        if seen_cores.insert(primary) {
            phys.push(cpu);
        }
    }
    phys
}

#[cfg(target_os = "linux")]
fn cpu_max_freq_khz(cpu: usize) -> Option<u64> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&f| f > 0)
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn select_single_socket_cpus(
    cpus_with_freq: &[(usize, Option<u64>)],
    max_threads: Option<usize>,
) -> (Option<usize>, Vec<usize>, bool) {
    let mut min_f = u64::MAX;
    let mut max_f = 0u64;
    for &(_, freq) in cpus_with_freq {
        if let Some(f) = freq.filter(|&f| f > 0) {
            min_f = min_f.min(f);
            max_f = max_f.max(f);
        }
    }
    let is_hybrid =
        max_f > 0 && min_f < u64::MAX && min_f.saturating_mul(100) < max_f.saturating_mul(90);

    let mut remaining: Vec<(usize, Option<u64>)> = cpus_with_freq.to_vec();
    let mut host_cpu: Option<usize> = None;
    if is_hybrid && remaining.len() > 4 {
        // Reserve the first highest-frequency P-core for the engine/CUDA submission thread,
        // and leave 1-2 lowest-frequency E-cores unpinned for CUDA driver / FillWorker / OS IRQs.
        let p_idx = remaining
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.1.unwrap_or(0)
                    .cmp(&b.1.unwrap_or(0))
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        host_cpu = Some(remaining.remove(p_idx).0);
        let extra_reserve = if cpus_with_freq.len() >= 12 { 2 } else { 1 };
        for _ in 0..extra_reserve {
            if remaining.len() <= 2 {
                break;
            }
            if let Some(e_idx) = remaining
                .iter()
                .enumerate()
                .min_by(|(ia, a), (ib, b)| {
                    a.1.unwrap_or(u64::MAX)
                        .cmp(&b.1.unwrap_or(u64::MAX))
                        .then_with(|| ia.cmp(ib))
                })
                .map(|(i, _)| i)
            {
                remaining.remove(e_idx);
            }
        }
    } else if remaining.len() > 4 {
        host_cpu = Some(remaining[0].0);
        remaining.drain(..2);
    } else if remaining.len() > 2 {
        host_cpu = Some(remaining[0].0);
        remaining.remove(0);
    }

    let mut workers: Vec<usize> = remaining.into_iter().map(|(c, _)| c).collect();
    if let Some(cap) = max_threads {
        workers.truncate(cap);
    }
    (host_cpu, workers, is_hybrid)
}

#[cfg(target_os = "linux")]
fn pin_to_cpu(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

impl NumaExpertPool {
    /// Global lazily initialized NUMA expert pool.
    pub fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<NumaExpertPool> = std::sync::OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let max_threads = std::env::var("LK_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        // Build worker assignments: (cpu_id_opt, side 0/1, side_idx, side_total, split_mode)
        let mut assignments: Vec<(Option<usize>, usize, usize, usize, bool)> = Vec::new();
        let mut host_cpu: Option<usize> = None;
        let mut spin_budget_us: u64 = 25_000;
        #[cfg(target_os = "linux")]
        {
            let mut n0 = physical_cpus_for_node(0);
            let mut n1 = physical_cpus_for_node(1);
            if !n0.is_empty() && !n1.is_empty() {
                // Reserve two physical cores per socket (e.g. CPUs 0,1 & 22,23)
                // for the main engine thread, CUDA driver, HTTP server, FillWorker,
                // engram-warmer, and OS IRQs so barrier-synchronized workers never
                // suffer CFS preemption tail stalls.
                if n0.len() > 4 && n1.len() > 4 {
                    host_cpu = Some(n0[0]);
                    n0.drain(..2);
                    n1.drain(..2);
                } else if n0.len() > 2 && n1.len() > 2 {
                    host_cpu = Some(n0[0]);
                    n0.remove(0);
                    n1.remove(0);
                }
                if let Some(cap) = max_threads {
                    let half = (cap / 2).max(1);
                    n0.truncate(half);
                    n1.truncate(cap.saturating_sub(half).max(1));
                }
                let t0 = n0.len();
                let t1 = n1.len();
                let mut min_f = u64::MAX;
                let mut max_f = 0u64;
                for &cpu in n0.iter().chain(n1.iter()) {
                    if let Some(f) = cpu_max_freq_khz(cpu) {
                        min_f = min_f.min(f);
                        max_f = max_f.max(f);
                    }
                }
                let is_hybrid = max_f > 0
                    && min_f < u64::MAX
                    && min_f.saturating_mul(100) < max_f.saturating_mul(90);
                if !is_hybrid {
                    spin_budget_us = 100_000;
                }
                for (i, &cpu) in n0.iter().enumerate() {
                    assignments.push((Some(cpu), 0, i, t0, true));
                }
                for (i, &cpu) in n1.iter().enumerate() {
                    assignments.push((Some(cpu), 1, i, t1, true));
                }
            } else {
                let raw_cpus = if !n0.is_empty() { n0 } else { n1 };
                let cpus_with_freq: Vec<(usize, Option<u64>)> = raw_cpus
                    .into_iter()
                    .map(|c| (c, cpu_max_freq_khz(c)))
                    .collect();
                let (hcpu, workers, _is_hybrid) =
                    select_single_socket_cpus(&cpus_with_freq, max_threads);
                host_cpu = hcpu;
                let tot = workers.len().max(1);
                for (i, cpu) in workers.into_iter().enumerate() {
                    assignments.push((Some(cpu), 0, i, tot, false));
                }
            }
        }
        if assignments.is_empty() {
            let tot = max_threads
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(8)
                })
                .max(1);
            for i in 0..tot {
                assignments.push((None, 0, i, tot, false));
            }
        }
        let n_workers = assignments.len();
        let side0_count = assignments.iter().filter(|a| a.1 == 0).count();
        let side1_count = assignments.iter().filter(|a| a.1 == 1).count();
        let active_sides = usize::from(side0_count > 0) + usize::from(side1_count > 0);
        let split_mode = assignments.first().is_some_and(|a| a.4);
        let inner = Arc::new(PoolInner {
            side_totals: [side0_count, side1_count],
            active_sides,
            split_mode,
            host_cpu,
            spin_budget_us,
            generation: AtomicU64::new(0),
            all_done_gen: AtomicU64::new(0),
            p0_next: PaddedAtomicUsize::new(0),
            node_p0_done: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p1_next: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p1_done: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p1_q8_next: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p1_q8_done: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p2_next: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            node_p2_done: [PaddedAtomicUsize::new(0), PaddedAtomicUsize::new(0)],
            p2_sides_done: PaddedAtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            batch_ptr: AtomicUsize::new(0),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
        });
        let mut threads = Vec::with_capacity(n_workers);
        for (wi, (cpu_opt, side, side_idx, side_total, split_mode)) in
            assignments.into_iter().enumerate()
        {
            let inner = Arc::clone(&inner);
            let h = std::thread::Builder::new()
                .name(format!("numa-exp-{side}-{wi}"))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpu) = cpu_opt {
                        pin_to_cpu(cpu);
                    }
                    let _ = cpu_opt;
                    worker_loop(&inner, side, side_idx, side_total, split_mode);
                })
                .expect("spawn numa worker");
            threads.push(h);
        }
        Self {
            inner,
            active: AtomicBool::new(false),
            scratch: Mutex::new(Box::new(SharedBatch {
                jobs: Vec::new(),
                all_tokens: Vec::new(),
                all_weights: Vec::new(),
                all_x_packed: Vec::new(),
                all_x_q8: AlignedBytes64::new(),
                all_x_q8_ptrs: Vec::new(),
                act_buf: Vec::new(),
                act_q8_buf: AlignedBytes64::new(),
                out_acc: Vec::new(),
                out_dst_ptr: 0,
                out_dst_f16_ptr: 0,
                doorbell_ptr: 0,
                doorbell_seq: 0,
                dispatch_start: Instant::now(),
                finish_us: AtomicU64::new(0),
                total_m: 0,
                total_pairs: 0,
                hidden: 0,
                ffn: 0,
                limit: 0.0,
                gu_row_bytes: 0,
                d_row_bytes: 0,
                x_q8_row_bytes: 0,
                act_q8_row_bytes: 0,
                x_host_ptr: 0,
                x_host_f16_ptr: 0,
                use_q8: false,
                parallel_x_q8: false,
                p1_chunks: 1,
                p1_inline_q8: true,
                p2_row_dynamic: false,
            })),
            _threads: threads,
        }
    }

    /// Non-blocking dispatch of missed experts for one layer (outputs to internal
    /// buffer; call [`CpuJobHandle::join_into`] or [`CpuJobHandle::join`]).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub fn dispatch<'a>(
        &'a self,
        x_host: &[f32],
        experts: &[(usize, [f32; 4], &[(usize, f32)])],
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
    ) -> CpuJobHandle<'a> {
        self.dispatch_internal(
            Some(x_host),
            None,
            experts.iter().map(|&(b, s, m)| (b, s, m)),
            total_m,
            hidden,
            ffn,
            limit,
            None,
            None,
            None,
        )
    }

    /// Non-blocking dispatch writing Phase-2 results directly into `dst_out`
    /// (e.g. mapped pinned host RAM) and optionally releasing a GPU-visible
    /// doorbell `(flag_ptr, seq)` from the last finishing worker thread.
    ///
    /// # Safety
    /// `dst_out` must remain valid for `total_m * hidden` `f32` writes until the
    /// returned [`CpuJobHandle`] finishes (`wait_done` / `Drop`), and `flag_ptr`
    /// (if `Some`) must point to an aligned `u32` valid for the same duration.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_flat_into<'a, 'b, I>(
        &'a self,
        x_host: &[f32],
        experts: I,
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
        dst_out: Option<*mut f32>,
        doorbell: Option<(*mut u32, u32)>,
    ) -> CpuJobHandle<'a>
    where
        I: Iterator<Item = (usize, [f32; 4], &'b [(usize, f32)])>,
    {
        self.dispatch_internal(
            Some(x_host),
            None,
            experts,
            total_m,
            hidden,
            ffn,
            limit,
            dst_out,
            None,
            doorbell,
        )
    }

    /// Non-blocking dispatch reading FP16 activations `x_host_f16` (`u16` bits)
    /// and writing Phase-2 reductions directly as FP16 (`u16` bits) into
    /// `dst_out_f16` (e.g. pinned H2D staging for large prefill steps).
    ///
    /// # Safety
    /// `x_host_f16` must stay valid (`>= total_m * hidden` elements) and
    /// `dst_out_f16` must be writable for `total_m * hidden` `u16`s until the
    /// returned [`CpuJobHandle`] finishes (`wait_done` / `Drop`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_flat_f16_io<'a, 'b, I>(
        &'a self,
        x_host_f16: &[u16],
        experts: I,
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
        dst_out_f16: *mut u16,
    ) -> CpuJobHandle<'a>
    where
        I: Iterator<Item = (usize, [f32; 4], &'b [(usize, f32)])>,
    {
        self.dispatch_internal(
            None,
            Some(x_host_f16),
            experts,
            total_m,
            hidden,
            ffn,
            limit,
            None,
            Some(dst_out_f16),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_internal<'a, 'b, I>(
        &'a self,
        x_host: Option<&[f32]>,
        x_host_f16: Option<&[u16]>,
        experts: I,
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
        dst_out: Option<*mut f32>,
        dst_out_f16: Option<*mut u16>,
        doorbell: Option<(*mut u32, u32)>,
    ) -> CpuJobHandle<'a>
    where
        I: Iterator<Item = (usize, [f32; 4], &'b [(usize, f32)])>,
    {
        #[cfg(target_os = "linux")]
        if let Some(cpu) = self.inner.host_cpu {
            thread_local! {
                static PINNED_HOST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            PINNED_HOST.with(|p| {
                if !p.get() {
                    pin_to_cpu(cpu);
                    p.set(true);
                }
            });
        }
        while self
            .active
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        let total_elems = total_m * hidden;
        let mut total_pairs = 0usize;
        static FORCE_FP32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_fp32 = *FORCE_FP32.get_or_init(|| std::env::var_os("LK_CPU_FP32").is_some());
        let p1_half_ok = !self.inner.split_mode || (ffn / 2).is_multiple_of(64);
        let use_q8 = !force_fp32
            && kernels_c::has_kernel(engine_core::QuantType::Q8_0)
            && hidden.is_multiple_of(64)
            && ffn.is_multiple_of(64)
            && p1_half_ok;
        let wrote_direct = dst_out.is_some() || dst_out_f16.is_some();
        {
            let mut batch = self.scratch.lock().expect("cpu pool scratch");
            batch.jobs.clear();
            batch.all_tokens.clear();
            batch.all_weights.clear();
            batch.use_q8 = use_q8;
            batch.dispatch_start = Instant::now();
            batch.finish_us.store(0, Ordering::Relaxed);
            batch.out_dst_ptr = dst_out.map_or(0, |p| p as usize);
            batch.out_dst_f16_ptr = dst_out_f16.map_or(0, |p| p as usize);
            match doorbell {
                Some((ptr, seq)) => {
                    batch.doorbell_ptr = ptr as usize;
                    batch.doorbell_seq = seq;
                }
                None => {
                    batch.doorbell_ptr = 0;
                    batch.doorbell_seq = 0;
                }
            }
            if use_q8 {
                let x_q8_stride = (hidden / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                batch.x_q8_row_bytes = x_q8_stride;
                let need_xq = total_m * x_q8_stride;
                batch.all_x_q8.ensure_bytes(need_xq);
                // Offload `nvfp4_quant_act` to the 42 NUMA workers in Phase 0 once
                // `total_m >= 16`. In zero-copy pipelined mode (`doorbell.is_some()`), copy
                // the compact `[total_m, hidden]` activation into `batch.all_x_packed`
                // so `x_host` can be safely reused on the engine thread immediately.
                let par_q8 = total_m >= 16;
                batch.parallel_x_q8 = par_q8;
                if let Some(xf16) = x_host_f16 {
                    if par_q8 {
                        batch.x_host_ptr = 0;
                        batch.x_host_f16_ptr = xf16.as_ptr() as usize;
                    } else {
                        batch.x_host_ptr = 0;
                        batch.x_host_f16_ptr = 0;
                        for t in 0..total_m {
                            unsafe {
                                kernels_c::nvfp4_quant_act_f16(
                                    xf16.as_ptr().add(t * hidden),
                                    batch.all_x_q8.as_mut_ptr().add(t * x_q8_stride),
                                    hidden,
                                );
                            }
                        }
                    }
                } else {
                    let xf32 = x_host.expect("x_host");
                    batch.x_host_f16_ptr = 0;
                    if par_q8 {
                        if doorbell.is_some() {
                            batch.all_x_packed.clear();
                            batch.all_x_packed.extend_from_slice(&xf32[..total_elems]);
                            batch.x_host_ptr = batch.all_x_packed.as_ptr() as usize;
                        } else {
                            batch.x_host_ptr = xf32.as_ptr() as usize;
                        }
                    } else {
                        batch.x_host_ptr = 0;
                        for t in 0..total_m {
                            unsafe {
                                kernels_c::nvfp4_quant_act(
                                    xf32.as_ptr().add(t * hidden),
                                    batch.all_x_q8.as_mut_ptr().add(t * x_q8_stride),
                                    hidden,
                                );
                            }
                        }
                    }
                }
                let xq_base = batch.all_x_q8.as_ptr() as usize;
                batch.all_x_q8_ptrs.clear();
                for (blob_ptr, scales, members) in experts {
                    if members.is_empty() {
                        continue;
                    }
                    let m = members.len();
                    for &(t, w) in members {
                        batch.all_tokens.push(t as i32);
                        batch.all_weights.push(w);
                        batch.all_x_q8_ptrs.push(xq_base + t * x_q8_stride);
                    }
                    batch.jobs.push(CpuExpertJob {
                        blob_ptr,
                        scales,
                        pair_offset: total_pairs,
                        pair_len: m,
                        x_offset: 0,
                    });
                    total_pairs += m;
                }
                let act_q8_row = (ffn / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                batch.act_q8_row_bytes = act_q8_row;
                let need_aq = total_pairs * act_q8_row;
                batch.act_q8_buf.ensure_bytes(need_aq);
            } else {
                batch.all_x_packed.clear();
                if let Some(xf16) = x_host_f16 {
                    batch.all_x_packed.reserve(total_elems);
                    for &h in &xf16[..total_elems] {
                        batch.all_x_packed.push(f16_bits_to_f32(h));
                    }
                } else {
                    let xf32 = x_host.expect("x_host");
                    batch.all_x_packed.extend_from_slice(&xf32[..total_elems]);
                }
                let packed_len = batch.all_x_packed.len();
                for (blob_ptr, scales, members) in experts {
                    if members.is_empty() {
                        continue;
                    }
                    let m = members.len();
                    let x_offset = if m == 1 {
                        let (t, w) = members[0];
                        batch.all_tokens.push(t as i32);
                        batch.all_weights.push(w);
                        t * hidden
                    } else {
                        let off = batch.all_x_packed.len();
                        for &(t, w) in members {
                            batch.all_tokens.push(t as i32);
                            batch.all_weights.push(w);
                            batch.all_x_packed.extend_from_within(
                                (t * hidden)..((t + 1) * hidden).min(packed_len),
                            );
                        }
                        off
                    };
                    batch.jobs.push(CpuExpertJob {
                        blob_ptr,
                        scales,
                        pair_offset: total_pairs,
                        pair_len: m,
                        x_offset,
                    });
                    total_pairs += m;
                }
                batch.act_q8_row_bytes = 0;
                batch.x_q8_row_bytes = 0;
                batch.parallel_x_q8 = false;
                batch.x_host_ptr = 0;
                batch.x_host_f16_ptr = 0;
            }
            // Choose Phase-1 chunks to eliminate idle-core and 2x tail imbalance
            // on small expert counts (`n_jobs = 1..3`, 80%+ of decode layers!).
            let n_jobs = batch.jobs.len().max(1);
            let p1_span = if self.inner.split_mode { ffn / 2 } else { ffn };
            let p1_aligned_64 = ffn.is_multiple_of(64)
                && p1_span.is_multiple_of(64)
                && p1_span >= 64
                && (!self.inner.split_mode || (ffn - ffn / 2).is_multiple_of(64));
            if use_q8 {
                let max_p1_64 = (p1_span / 64).max(1);
                if n_jobs <= 3 && p1_aligned_64 {
                    // 48 total tasks per socket across 20 cores -> 0 idle cores!
                    // Socket-local parallel Q8 quantization runs in <0.5 us right
                    // after Phase 1 while `act_buf` is L2-hot on this socket.
                    let max_16 = p1_span / 16;
                    let chunks = (48usize / n_jobs).clamp(1, max_16);
                    batch.p1_chunks = chunks;
                    batch.p1_inline_q8 =
                        chunks <= max_p1_64 && (p1_span / 64).is_multiple_of(chunks);
                } else if p1_aligned_64 {
                    let want_p1 = if n_jobs <= 8 {
                        12
                    } else if n_jobs <= 16 {
                        6
                    } else {
                        3
                    };
                    batch.p1_chunks = want_p1.min(max_p1_64);
                    batch.p1_inline_q8 = true;
                } else {
                    let want_p1 = if n_jobs <= 8 { 12 } else { 6 };
                    batch.p1_chunks = want_p1.min((p1_span / 16).max(1));
                    batch.p1_inline_q8 = false;
                }
            } else {
                let want_p1 = if n_jobs == 1 {
                    48
                } else if n_jobs <= 3 {
                    24
                } else if n_jobs <= 8 {
                    12
                } else if n_jobs <= 16 {
                    6
                } else {
                    3
                };
                batch.p1_chunks = want_p1.min((p1_span / 16).max(1));
                batch.p1_inline_q8 = false;
            }
            // Skip allocating/touching FP32 `act_buf` (~74 MiB on 2k prefill!) when
            // Phase 1 quantizes directly from a 2 KiB L1D stack tile into `act_q8_buf`.
            if !use_q8 || !batch.p1_inline_q8 {
                let need_act = total_pairs * ffn;
                if batch.act_buf.len() < need_act {
                    batch.act_buf.resize(need_act, 0.0);
                }
            }
            if !wrote_direct && batch.out_acc.len() < total_elems {
                batch.out_acc.resize(total_elems, 0.0);
            }
            batch.total_m = total_m;
            batch.total_pairs = total_pairs;
            batch.hidden = hidden;
            batch.ffn = ffn;
            batch.limit = limit;
            batch.gu_row_bytes = (hidden / 64) * 36;
            batch.d_row_bytes = (ffn / 64) * 36;

            // Disjoint 16-row dynamic Phase 2 (all `total_m`):
            // Each task owns 16 output rows (64 bytes = 1 cache line, zero false
            // sharing) across all jobs, writing directly into `out_base` with
            // zero intermediate barrier and dynamic work-stealing across all cores!
            let p2_span0 = if self.inner.split_mode {
                hidden / 2
            } else {
                hidden
            };
            let p2_span1 = if self.inner.split_mode {
                hidden - hidden / 2
            } else {
                hidden
            };
            batch.p2_row_dynamic = p2_span0 >= 16
                && p2_span0.is_multiple_of(16)
                && p2_span1 >= 16
                && p2_span1.is_multiple_of(16);

            let raw_ptr = (&**batch as *const SharedBatch) as usize;
            self.inner.p0_next.0.store(0, Ordering::Relaxed);
            self.inner.node_p0_done[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p0_done[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_next[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_next[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_done[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_done[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_q8_next[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_q8_next[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_q8_done[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p1_q8_done[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p2_next[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p2_next[1].0.store(0, Ordering::Relaxed);
            self.inner.node_p2_done[0].0.store(0, Ordering::Relaxed);
            self.inner.node_p2_done[1].0.store(0, Ordering::Relaxed);
            self.inner.p2_sides_done.0.store(0, Ordering::Relaxed);
            self.inner.batch_ptr.store(raw_ptr, Ordering::Release);
        }
        let next_gen = self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Skip mutex + condvar broadcast on the hot path when all workers are spinning.
        if self.inner.parked_workers.load(Ordering::SeqCst) > 0 {
            let mut g = self.inner.wake_mu.lock().expect("wake");
            *g = next_gen;
            self.inner.wake_cv.notify_all();
        }
        CpuJobHandle {
            pool: self,
            expected_gen: next_gen,
            total_elems,
            wrote_direct,
            done: false,
        }
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign)
            + ((frac as f32) * 5.960_464_5e-8f32) * if sign != 0 { -1.0 } else { 1.0 };
    }
    let bits = if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn row_slice(
    total_rows: usize,
    side: usize,
    side_idx: usize,
    side_total: usize,
    split_mode: bool,
) -> (usize, usize) {
    let (base, span) = if split_mode {
        let half = total_rows / 2;
        if side == 0 {
            (0, half)
        } else {
            (half, total_rows - half)
        }
    } else {
        (0, total_rows)
    };
    if span.is_multiple_of(4) && span / 4 >= side_total {
        let chunks = span / 4;
        let s = base + (side_idx * chunks / side_total) * 4;
        let e = base + ((side_idx + 1) * chunks / side_total) * 4;
        return (s, e);
    }
    let s = base + side_idx * span / side_total;
    let e = base + (side_idx + 1) * span / side_total;
    (s, e)
}

#[inline]
fn node_span(total_rows: usize, side: usize, split_mode: bool) -> (usize, usize) {
    if split_mode {
        let half = total_rows / 2;
        if side == 0 {
            (0, half)
        } else {
            (half, total_rows - half)
        }
    } else {
        (0, total_rows)
    }
}

/// Partition `[base .. base + span)` into `chunks` 64-row aligned sub-ranges
/// (for L1-hot Q8_0 quantization of Phase 1 outputs).
#[inline]
fn chunk_slice_64(base: usize, span: usize, chunk_idx: usize, chunks: usize) -> (usize, usize) {
    if span.is_multiple_of(64) && span / 64 >= chunks {
        let blks = span / 64;
        let s = base + (chunk_idx * blks / chunks) * 64;
        let e = base + ((chunk_idx + 1) * blks / chunks) * 64;
        return (s, e);
    }
    chunk_slice(base, span, chunk_idx, chunks)
}

/// Partition `[base .. base + span)` into `chunks` 16-row (64-byte cache-line)
/// aligned sub-ranges when possible, eliminating cross-core false sharing.
#[inline]
fn chunk_slice(base: usize, span: usize, chunk_idx: usize, chunks: usize) -> (usize, usize) {
    if span.is_multiple_of(16) && span / 16 >= chunks {
        let cl = span / 16;
        let s = base + (chunk_idx * cl / chunks) * 16;
        let e = base + ((chunk_idx + 1) * cl / chunks) * 16;
        return (s, e);
    }
    if span.is_multiple_of(4) && span / 4 >= chunks {
        let q = span / 4;
        let s = base + (chunk_idx * q / chunks) * 4;
        let e = base + ((chunk_idx + 1) * q / chunks) * 4;
        return (s, e);
    }
    let s = base + chunk_idx * span / chunks;
    let e = base + (chunk_idx + 1) * span / chunks;
    (s, e)
}

fn finish_worker_gen(
    inner: &PoolInner,
    side: usize,
    side_total: usize,
    cur_gen: u64,
    batch: Option<&SharedBatch>,
) {
    let my_side_done = inner.node_p2_done[side].0.fetch_add(1, Ordering::AcqRel) + 1;
    if my_side_done == side_total {
        let sides_done = inner.p2_sides_done.0.fetch_add(1, Ordering::AcqRel) + 1;
        if sides_done == inner.active_sides {
            if let Some(b) = batch {
                b.finish_us.store(
                    b.dispatch_start.elapsed().as_micros() as u64,
                    Ordering::Relaxed,
                );
                if b.doorbell_ptr != 0 {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    unsafe {
                        let flag = &*(b.doorbell_ptr as *const AtomicU32);
                        flag.store(b.doorbell_seq, Ordering::Release);
                        #[cfg(target_arch = "x86_64")]
                        std::arch::x86_64::_mm_sfence();
                    }
                }
            }
            inner.all_done_gen.store(cur_gen, Ordering::Release);
        }
    }
}

fn worker_loop(
    inner: &PoolInner,
    side: usize,
    side_idx: usize,
    side_total: usize,
    split_mode: bool,
) {
    let mut seen_gen = 0u64;
    // Keep CPU cores warm across inter-layer and DFly2 + attention + engram gaps
    // so Layer 1 never suffers a Linux futex wake storm, while parking promptly on
    // single-socket / hybrid CPUs so idle gaps do not burn PL2 turbo budget.
    let spin_budget_us = inner.spin_budget_us as u128;
    // Reusable worker-local accumulator for static Phase 2 (large prefill `total_m > 16`).
    let mut local_out: Vec<f32> = Vec::new();
    let other_side = 1 - side;
    let other_total = inner.side_totals[other_side];
    loop {
        // Fast spin-wait for the next layer (sub-microsecond latency!)
        let mut cur_gen = inner.generation.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            let spin_start = Instant::now();
            while cur_gen == seen_gen {
                if inner.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                let elapsed_us = spin_start.elapsed().as_micros();
                if elapsed_us >= spin_budget_us {
                    inner.parked_workers.fetch_add(1, Ordering::SeqCst);
                    let mut g = inner.wake_mu.lock().expect("wake");
                    while inner.generation.load(Ordering::SeqCst) == seen_gen {
                        if inner.shutdown.load(Ordering::Relaxed) {
                            inner.parked_workers.fetch_sub(1, Ordering::SeqCst);
                            return;
                        }
                        g = inner.wake_cv.wait(g).expect("wake wait");
                    }
                    drop(g);
                    inner.parked_workers.fetch_sub(1, Ordering::SeqCst);
                    cur_gen = inner.generation.load(Ordering::Acquire);
                    break;
                }
                let pause_iters = if elapsed_us < 2_000 { 32 } else { 256 };
                for _ in 0..pause_iters {
                    std::hint::spin_loop();
                }
                cur_gen = inner.generation.load(Ordering::Acquire);
            }
        }
        seen_gen = cur_gen;
        let ptr = inner.batch_ptr.load(Ordering::Acquire) as *mut SharedBatch;
        if ptr.is_null() {
            finish_worker_gen(inner, side, side_total, cur_gen, None);
            continue;
        }
        let batch = unsafe { &*ptr };
        let ffn = batch.ffn;
        let hidden = batch.hidden;
        let total_m = batch.total_m;
        let limit = batch.limit;
        let gu_bytes = ffn * batch.gu_row_bytes;
        let act_base = batch.act_buf.as_ptr() as *mut f32;
        let act_q8_base = batch.act_q8_buf.as_ptr() as *mut u8;
        let out_f16_base = batch.out_dst_f16_ptr as *mut u16;
        let out_base = if batch.out_dst_ptr != 0 {
            batch.out_dst_ptr as *mut f32
        } else {
            batch.out_acc.as_ptr() as *mut f32
        };
        let all_x = batch.all_x_packed.as_ptr();
        let all_xq_ptrs = batch.all_x_q8_ptrs.as_ptr() as *const *const u8;
        let all_toks = batch.all_tokens.as_ptr();
        let all_wts = batch.all_weights.as_ptr();
        let use_q8 = batch.use_q8;
        let act_q8_row = batch.act_q8_row_bytes;

        // Optional Phase 0: parallel input activation quantization (`total_m >= 16`).
        if batch.parallel_x_q8 {
            let x_q8_dst = batch.all_x_q8.as_ptr() as *mut u8;
            let x_q8_stride = batch.x_q8_row_bytes;
            if batch.x_host_f16_ptr != 0 {
                let x_src_f16 = batch.x_host_f16_ptr as *const u16;
                loop {
                    let t = inner.p0_next.0.fetch_add(1, Ordering::Relaxed);
                    if t >= total_m {
                        break;
                    }
                    unsafe {
                        kernels_c::nvfp4_quant_act_f16(
                            x_src_f16.add(t * hidden),
                            x_q8_dst.add(t * x_q8_stride),
                            hidden,
                        );
                    }
                }
            } else {
                let x_src = batch.x_host_ptr as *const f32;
                loop {
                    let t = inner.p0_next.0.fetch_add(1, Ordering::Relaxed);
                    if t >= total_m {
                        break;
                    }
                    unsafe {
                        kernels_c::nvfp4_quant_act(
                            x_src.add(t * hidden),
                            x_q8_dst.add(t * x_q8_stride),
                            hidden,
                        );
                    }
                }
            }
            inner.node_p0_done[side].0.fetch_add(1, Ordering::AcqRel);
            while inner.node_p0_done[side].0.load(Ordering::Acquire) < side_total {
                std::hint::spin_loop();
            }
            if other_total > 0 {
                while inner.node_p0_done[other_side].0.load(Ordering::Acquire) < other_total {
                    std::hint::spin_loop();
                }
            }
        }

        // Phase 1: dynamic per-NUMA-node work-stealing over cache-line aligned
        // `(job, chunk)` tasks in this socket's local half of `gate` & `up`.
        let (p1_base, p1_span) = node_span(ffn, side, split_mode);
        let p1_chunks = batch.p1_chunks;
        let p1_total = batch.jobs.len() * p1_chunks;
        let p1_inline_q8 = batch.p1_inline_q8;
        loop {
            let task = inner.node_p1_next[side].0.fetch_add(1, Ordering::Relaxed);
            if task >= p1_total {
                break;
            }
            let job = &batch.jobs[task / p1_chunks];
            let (j0, j1) = if use_q8 && p1_inline_q8 {
                chunk_slice_64(p1_base, p1_span, task % p1_chunks, p1_chunks)
            } else {
                chunk_slice(p1_base, p1_span, task % p1_chunks, p1_chunks)
            };
            if j0 < j1 {
                let gate_ptr = job.blob_ptr as *const u8;
                let up_ptr = unsafe { gate_ptr.add(gu_bytes) };
                if use_q8 {
                    let inline_tile =
                        p1_inline_q8 && (j0 & 63) == 0 && (j1 & 63) == 0 && ffn.is_multiple_of(64);
                    let act_out = if inline_tile {
                        std::ptr::null_mut()
                    } else {
                        unsafe { act_base.add(job.pair_offset * ffn) }
                    };
                    let act_q8_out = if inline_tile {
                        unsafe { act_q8_base.add(job.pair_offset * act_q8_row) }
                    } else {
                        std::ptr::null_mut()
                    };
                    let xq_ptr = unsafe { all_xq_ptrs.add(job.pair_offset) };
                    unsafe {
                        kernels_c::nvfp4_gate_up_rows_q8(
                            gate_ptr,
                            up_ptr,
                            job.scales[0],
                            job.scales[1],
                            limit,
                            xq_ptr,
                            job.pair_len,
                            hidden,
                            ffn,
                            j0,
                            j1,
                            act_out,
                            act_q8_out,
                        );
                    }
                } else {
                    let act_out = unsafe { act_base.add(job.pair_offset * ffn) };
                    let x_ptr = unsafe { all_x.add(job.x_offset) };
                    unsafe {
                        kernels_c::nvfp4_gate_up_rows(
                            gate_ptr,
                            up_ptr,
                            job.scales[0],
                            job.scales[1],
                            limit,
                            x_ptr,
                            job.pair_len,
                            hidden,
                            ffn,
                            j0,
                            j1,
                            act_out,
                        );
                    }
                }
            }
        }

        // If Phase 1 used fine 16/32/48-row chunks (for `n_jobs = 1..3`), quantize
        // this socket's L2-hot `[p1_base .. p1_base + p1_span)` slice into `act_q8_buf`
        // in parallel across this socket's cores before signaling Phase-1 completion.
        if use_q8 && !p1_inline_q8 {
            inner.node_p1_done[side].0.fetch_add(1, Ordering::AcqRel);
            while inner.node_p1_done[side].0.load(Ordering::Acquire) < side_total {
                std::hint::spin_loop();
            }
            let blks_per_side = p1_span / 64;
            let q_base_blk = p1_base / 64;
            let total_q_tasks = batch.total_pairs * blks_per_side;
            loop {
                let qt = inner.node_p1_q8_next[side]
                    .0
                    .fetch_add(1, Ordering::Relaxed);
                if qt >= total_q_tasks {
                    break;
                }
                let pair = qt / blks_per_side;
                let b = qt - pair * blks_per_side;
                let row_off = p1_base + b * 64;
                let q_off = (q_base_blk + b) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                unsafe {
                    kernels_c::nvfp4_quant_act(
                        act_base.add(pair * ffn + row_off),
                        act_q8_base.add(pair * act_q8_row + q_off),
                        64,
                    );
                }
            }
        }

        // Per-socket Phase-1 completion barrier (zero cross-socket RMWs!).
        inner.node_p1_q8_done[side].0.fetch_add(1, Ordering::AcqRel);
        while inner.node_p1_q8_done[side].0.load(Ordering::Acquire) < side_total {
            std::hint::spin_loop();
        }
        if other_total > 0 {
            while inner.node_p1_q8_done[other_side].0.load(Ordering::Acquire) < other_total {
                std::hint::spin_loop();
            }
        }

        // Phase 2: down projection on this socket's local half of `down`.
        if batch.p2_row_dynamic {
            let (p2_base, p2_span) = node_span(hidden, side, split_mode);
            // Use 8-row chunks when 16-row chunks leave a steep wave tail on this socket
            // (e.g. 768 / 16 = 48 chunks on 20 cores = 2.4 -> 3 waves, wasting 25% of Phase 2;
            //  768 / 8 = 96 chunks on 20 cores = 4.8 -> 5 waves = 4% tail + 16 KB L1D-hot `local_out`!).
            let chunk = if p2_span.is_multiple_of(8)
                && side_total > 0
                && !(p2_span / 16).is_multiple_of(side_total)
                && p2_span / 8 >= side_total * 2
            {
                8usize
            } else {
                16usize
            };
            let n_chunks = p2_span / chunk;
            let local_elems = total_m * chunk;
            if local_out.len() < local_elems {
                local_out.resize(local_elems, 0.0);
            }
            let local_ptr = local_out.as_mut_ptr();
            loop {
                let c = inner.node_p2_next[side].0.fetch_add(1, Ordering::Relaxed);
                if c >= n_chunks {
                    break;
                }
                let r0 = p2_base + c * chunk;
                local_out[..local_elems].fill(0.0);
                for job in &batch.jobs {
                    let down_ptr = unsafe { (job.blob_ptr as *const u8).add(2 * gu_bytes) };
                    let w_ptr = unsafe { all_wts.add(job.pair_offset) };
                    let t_ptr = unsafe { all_toks.add(job.pair_offset) };
                    let down_r0 = unsafe { down_ptr.add(r0 * batch.d_row_bytes) };
                    if use_q8 {
                        let act_q8_mat = unsafe { act_q8_base.add(job.pair_offset * act_q8_row) };
                        unsafe {
                            kernels_c::nvfp4_down_rows_q8(
                                down_r0,
                                job.scales[2],
                                w_ptr,
                                act_q8_mat,
                                job.pair_len,
                                ffn,
                                chunk,
                                0,
                                chunk,
                                t_ptr,
                                local_ptr,
                            );
                        }
                    } else {
                        let act_mat = unsafe { act_base.add(job.pair_offset * ffn) };
                        unsafe {
                            kernels_c::nvfp4_down_rows(
                                down_r0,
                                job.scales[2],
                                w_ptr,
                                act_mat,
                                job.pair_len,
                                ffn,
                                chunk,
                                0,
                                chunk,
                                t_ptr,
                                local_ptr,
                            );
                        }
                    }
                }
                if !out_f16_base.is_null() {
                    for t in 0..total_m {
                        unsafe {
                            kernels_c::f32_to_f16_row(
                                local_ptr.add(t * chunk),
                                out_f16_base.add(t * hidden + r0),
                                chunk,
                            );
                        }
                    }
                } else {
                    for t in 0..total_m {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                local_ptr.add(t * chunk),
                                out_base.add(t * hidden + r0),
                                chunk,
                            );
                        }
                    }
                }
            }
        } else {
            let (i0, i1) = row_slice(hidden, side, side_idx, side_total, split_mode);
            if i0 < i1 {
                let span = i1 - i0;
                let local_elems = total_m * span;
                if local_out.len() < local_elems {
                    local_out.resize(local_elems, 0.0);
                }
                local_out[..local_elems].fill(0.0);
                let local_ptr = local_out.as_mut_ptr();
                for job in &batch.jobs {
                    let down_ptr = unsafe { (job.blob_ptr as *const u8).add(2 * gu_bytes) };
                    let w_ptr = unsafe { all_wts.add(job.pair_offset) };
                    let t_ptr = unsafe { all_toks.add(job.pair_offset) };
                    let down_i0 = unsafe { down_ptr.add(i0 * batch.d_row_bytes) };
                    if use_q8 {
                        let act_q8_mat = unsafe { act_q8_base.add(job.pair_offset * act_q8_row) };
                        unsafe {
                            kernels_c::nvfp4_down_rows_q8(
                                down_i0,
                                job.scales[2],
                                w_ptr,
                                act_q8_mat,
                                job.pair_len,
                                ffn,
                                span,
                                0,
                                span,
                                t_ptr,
                                local_ptr,
                            );
                        }
                    } else {
                        let act_mat = unsafe { act_base.add(job.pair_offset * ffn) };
                        unsafe {
                            kernels_c::nvfp4_down_rows(
                                down_i0,
                                job.scales[2],
                                w_ptr,
                                act_mat,
                                job.pair_len,
                                ffn,
                                span,
                                0,
                                span,
                                t_ptr,
                                local_ptr,
                            );
                        }
                    }
                }
                if !out_f16_base.is_null() {
                    for t in 0..total_m {
                        unsafe {
                            kernels_c::f32_to_f16_row(
                                local_ptr.add(t * span),
                                out_f16_base.add(t * hidden + i0),
                                span,
                            );
                        }
                    }
                } else {
                    for t in 0..total_m {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                local_ptr.add(t * span),
                                out_base.add(t * hidden + i0),
                                span,
                            );
                        }
                    }
                }
            }
        }

        finish_worker_gen(inner, side, side_total, cur_gen, Some(batch));
    }
}

#[cfg(test)]
mod tests {
    use super::select_single_socket_cpus;

    #[test]
    fn cpu_pool_single_socket_homogeneous_reserves_two_cores() {
        let cpus: Vec<(usize, Option<u64>)> = (0..16).map(|c| (c, Some(4_500_000))).collect();
        let (host, workers, hybrid) = select_single_socket_cpus(&cpus, None);
        assert!(!hybrid);
        assert_eq!(host, Some(0));
        assert_eq!(workers.len(), 14);
        assert!(!workers.contains(&0));
        assert!(!workers.contains(&1));
        assert_eq!(workers[0], 2);

        let (host_cap, workers_cap, _) = select_single_socket_cpus(&cpus, Some(8));
        assert_eq!(host_cap, Some(0));
        assert_eq!(workers_cap.len(), 8);
    }

    #[test]
    fn cpu_pool_single_socket_hybrid_reserves_p_core_for_host_and_e_cores_for_housekeeping() {
        // Core Ultra 7 style topology: 8 P-cores @ 5.2 GHz + 12 E-cores @ 4.6 GHz
        let mut cpus = Vec::new();
        for c in 0..8 {
            cpus.push((c, Some(5_200_000)));
        }
        for c in 8..20 {
            cpus.push((c, Some(4_600_000)));
        }
        let (host, workers, hybrid) = select_single_socket_cpus(&cpus, None);
        assert!(hybrid);
        assert_eq!(host, Some(0), "host_cpu should be a P-core");
        // 1 P-core for host + 2 E-cores for housekeeping => 17 workers (7 P-cores + 10 E-cores)
        assert_eq!(workers.len(), 17);
        assert!(!workers.contains(&0));
        // All remaining 7 P-cores (1..=7) should stay in the worker pool
        for p in 1..8 {
            assert!(workers.contains(&p), "P-core {p} should remain a worker");
        }
        // Two lowest-index E-cores (8, 9) reserved for CUDA driver / FillWorker / OS IRQs
        assert!(!workers.contains(&8));
        assert!(!workers.contains(&9));
    }
}
