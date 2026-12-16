//! NUMA-pinned persistent CPU worker pool for cache-missed NVFP4 MoE experts.
//!
//! Works hand-in-hand with `basalt::Pack::stage_experts_in_ram`:
//! * Rows `[0 .. rows/2)` of every expert's `gate`, `up`, and `down` live on
//!   NUMA node 0; rows `[rows/2 .. rows)` live on NUMA node 1.
//! * Node 0 physical cores ONLY read rows `[0 .. rows/2)`; node 1 physical
//!   cores ONLY read rows `[rows/2 .. rows)`. Even when a single expert misses,
//!   all 44 physical cores read 100% local DRAM (~85 GB/s effective NVFP4 BW).
//! * Multiple tokens routed to the same missed expert are grouped into one
//!   [`CpuExpertJob`] and evaluated in batched AVX2 (`lk_nvfp4_*_rows`), so
//!   DRAM traffic stays flat up to 8 tokens per expert.
//! * Dispatch is non-blocking so GPU0 (local experts + shared expert) and GPU1
//!   (peer experts) execute completely concurrently with the CPU pool.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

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

struct SharedBatch {
    jobs: Vec<CpuExpertJob>,
    all_tokens: Vec<i32>,
    all_weights: Vec<f32>,
    all_x_packed: Vec<f32>,
    all_x_q8: Vec<u8>,
    /// Per-pair raw pointers into `all_x_q8` (stored as `usize` for `Send`).
    all_x_q8_ptrs: Vec<usize>,
    act_buf: Vec<f32>,
    act_q8_buf: Vec<u8>,
    out_acc: Vec<f32>,
    /// Per-worker Phase-2 scratch `[n_workers * total_m * max_half_hidden]`
    /// used for dynamic work-stealing + socket-local reduction (`total_m <= 64`).
    p2_scratch: Vec<f32>,
    total_m: usize,
    hidden: usize,
    ffn: usize,
    limit: f32,
    gu_row_bytes: usize,
    d_row_bytes: usize,
    act_q8_row_bytes: usize,
    use_q8: bool,
    p1_chunks: usize,
    p2_chunks: usize,
    p2_dynamic: bool,
    p2_stride: usize,
    /// Optional external pinned output destination (`0` = use `out_acc`).
    out_override: usize,
    /// Optional GPU-visible mapped pinned doorbell word (`0` = synchronous join).
    doorbell_ptr: usize,
    doorbell_seq: u32,
    dispatch_start: Option<Instant>,
}

struct PoolInner {
    n_workers: usize,
    side_base: [usize; 2],
    split_mode: bool,
    /// Reserved physical CPU for the dispatching/CUDA engine thread (e.g. CPU 0
    /// on dual-socket) so it never migrates onto a worker core or its HT sibling.
    host_cpu: Option<usize>,
    generation: AtomicU64,
    phase1_done: AtomicUsize,
    phase2_done: AtomicUsize,
    /// True while an async doorbell-signaled batch is in flight across workers.
    async_in_flight: AtomicBool,
    /// Pure CPU elapsed microseconds of the most recently completed async batch.
    last_async_us: AtomicU64,
    /// Per-NUMA-node dynamic task counters for Phase 1 and Phase 2 work-stealing.
    node_p1_next: [AtomicUsize; 2],
    node_p2_next: [AtomicUsize; 2],
    node_p2_compute_done: [AtomicUsize; 2],
    parked_workers: AtomicUsize,
    shutdown: AtomicBool,
    // Raw pointer to current batch while a dispatch is live (valid from
    // generation increment until phase2_done == n_workers).
    batch_ptr: AtomicUsize,
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
}

/// Persistent dual-socket NUMA-pinned thread pool.
pub struct NumaExpertPool {
    inner: Arc<PoolInner>,
    /// Exclusive lock serializing dispatches (one layer at a time).
    active: Mutex<()>,
    /// Reusable scratch buffers to avoid per-layer heap churn.
    scratch: Mutex<Box<SharedBatch>>,
    _threads: Vec<std::thread::JoinHandle<()>>,
}

/// In-flight CPU expert computation that can be overlapped with GPU work.
pub struct CpuJobHandle<'a> {
    pool: &'a NumaExpertPool,
    _guard: std::sync::MutexGuard<'a, ()>,
    total_elems: usize,
}

impl<'a> CpuJobHandle<'a> {
    /// Wait for all NUMA workers to finish Phase 2 and copy the reduced
    /// `[total_m, hidden]` output directly into `dst` (e.g. a pinned H2D buffer).
    pub fn join_into(self, dst: &mut [f32]) {
        let inner = &self.pool.inner;
        let target = inner.n_workers;
        while inner.phase2_done.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
        }
        inner.batch_ptr.store(0, Ordering::Release);
        let batch = self.pool.scratch.lock().expect("cpu pool scratch");
        dst[..self.total_elems].copy_from_slice(&batch.out_acc[..self.total_elems]);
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
                for (i, &cpu) in n0.iter().enumerate() {
                    assignments.push((Some(cpu), 0, i, t0, true));
                }
                for (i, &cpu) in n1.iter().enumerate() {
                    assignments.push((Some(cpu), 1, i, t1, true));
                }
            } else {
                let mut cpus = if !n0.is_empty() { n0 } else { n1 };
                if let Some(cap) = max_threads {
                    cpus.truncate(cap);
                }
                let tot = cpus.len().max(1);
                for (i, &cpu) in cpus.iter().enumerate() {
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
        let split_mode = assignments.first().is_some_and(|a| a.4);
        let inner = Arc::new(PoolInner {
            n_workers,
            side_base: [0, side0_count],
            split_mode,
            host_cpu,
            generation: AtomicU64::new(0),
            phase1_done: AtomicUsize::new(0),
            phase2_done: AtomicUsize::new(0),
            async_in_flight: AtomicBool::new(false),
            last_async_us: AtomicU64::new(0),
            node_p1_next: [AtomicUsize::new(0), AtomicUsize::new(0)],
            node_p2_next: [AtomicUsize::new(0), AtomicUsize::new(0)],
            node_p2_compute_done: [AtomicUsize::new(0), AtomicUsize::new(0)],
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
                    worker_loop(&inner, wi, side, side_idx, side_total, split_mode);
                })
                .expect("spawn numa worker");
            threads.push(h);
        }
        Self {
            inner,
            active: Mutex::new(()),
            scratch: Mutex::new(Box::new(SharedBatch {
                jobs: Vec::new(),
                all_tokens: Vec::new(),
                all_weights: Vec::new(),
                all_x_packed: Vec::new(),
                all_x_q8: Vec::new(),
                all_x_q8_ptrs: Vec::new(),
                act_buf: Vec::new(),
                act_q8_buf: Vec::new(),
                out_acc: Vec::new(),
                p2_scratch: Vec::new(),
                total_m: 0,
                hidden: 0,
                ffn: 0,
                limit: 0.0,
                gu_row_bytes: 0,
                d_row_bytes: 0,
                act_q8_row_bytes: 0,
                use_q8: false,
                p1_chunks: 1,
                p2_chunks: 1,
                p2_dynamic: false,
                p2_stride: 0,
                out_override: 0,
                doorbell_ptr: 0,
                doorbell_seq: 0,
                dispatch_start: None,
            })),
            _threads: threads,
        }
    }

    /// Wait until any in-flight async doorbell batch has released the batch scratch.
    #[inline]
    pub fn wait_async_idle(&self) {
        while self.inner.async_in_flight.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    /// Consume the pure CPU duration (us) of the most recently finished async batch.
    #[inline]
    pub fn take_last_async_us(&self) -> u64 {
        self.inner.last_async_us.swap(0, Ordering::Relaxed)
    }

    /// Non-blocking dispatch of missed experts for one layer (caller joins via `CpuJobHandle`).
    /// `by_expert`: `(blob_ptr, scales, [(token_idx, weight)])` for each missed expert.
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
        self.wait_async_idle();
        let guard = self.active.lock().expect("cpu pool active");
        let total_elems =
            self.prepare_and_launch(x_host, experts, total_m, hidden, ffn, limit, 0, 0, 0, false);
        CpuJobHandle {
            pool: self,
            _guard: guard,
            total_elems,
        }
    }

    /// Fire-and-forget dispatch whose last finishing worker writes directly into
    /// pinned host memory `dst_pinned` and rings the GPU-visible mapped doorbell
    /// `*doorbell_flag = doorbell_seq`, enabling zero-bubble inter-layer GPU overlap.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub fn dispatch_to_doorbell(
        &self,
        x_host: &[f32],
        experts: &[(usize, [f32; 4], &[(usize, f32)])],
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
        dst_pinned: *mut f32,
        doorbell_flag: *mut u32,
        doorbell_seq: u32,
    ) {
        self.wait_async_idle();
        let _guard = self.active.lock().expect("cpu pool active");
        self.inner.async_in_flight.store(true, Ordering::Release);
        let _ = self.prepare_and_launch(
            x_host,
            experts,
            total_m,
            hidden,
            ffn,
            limit,
            dst_pinned as usize,
            doorbell_flag as usize,
            doorbell_seq,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn prepare_and_launch(
        &self,
        x_host: &[f32],
        experts: &[(usize, [f32; 4], &[(usize, f32)])],
        total_m: usize,
        hidden: usize,
        ffn: usize,
        limit: f32,
        out_override: usize,
        doorbell_ptr: usize,
        doorbell_seq: u32,
        record_timing: bool,
    ) -> usize {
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
        {
            let mut batch = self.scratch.lock().expect("cpu pool scratch");
            batch.jobs.clear();
            batch.all_tokens.clear();
            batch.all_weights.clear();
            batch.use_q8 = use_q8;
            if use_q8 {
                let x_q8_stride = (hidden / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                let need_xq = total_m * x_q8_stride;
                if batch.all_x_q8.len() < need_xq {
                    batch.all_x_q8.resize(need_xq, 0);
                }
                for t in 0..total_m {
                    unsafe {
                        kernels_c::nvfp4_quant_act(
                            x_host.as_ptr().add(t * hidden),
                            batch.all_x_q8.as_mut_ptr().add(t * x_q8_stride),
                            hidden,
                        );
                    }
                }
                let xq_base = batch.all_x_q8.as_ptr() as usize;
                batch.all_x_q8_ptrs.clear();
                for &(blob_ptr, scales, members) in experts {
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
                if batch.act_q8_buf.len() < need_aq {
                    batch.act_q8_buf.resize(need_aq, 0);
                }
            } else {
                batch.all_x_packed.clear();
                // Copy flat `x_host` once (`total_m * hidden`) at the front of `all_x_packed`;
                // single-token expert jobs index directly into `[0..total_m*hidden)` with zero
                // per-job memcpy, and only multi-token jobs (`m > 1`) pack a contiguous slice.
                batch.all_x_packed.extend_from_slice(&x_host[..total_elems]);
                for &(blob_ptr, scales, members) in experts {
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
                            batch
                                .all_x_packed
                                .extend_from_slice(&x_host[t * hidden..(t + 1) * hidden]);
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
            }
            let need_act = total_pairs * ffn;
            if batch.act_buf.len() < need_act {
                batch.act_buf.resize(need_act, 0.0);
            }
            if out_override == 0 {
                if batch.out_acc.len() < total_elems {
                    batch.out_acc.resize(total_elems, 0.0);
                }
                batch.out_acc[..total_elems].fill(0.0);
            }
            batch.out_override = out_override;
            batch.doorbell_ptr = doorbell_ptr;
            batch.doorbell_seq = doorbell_seq;
            batch.dispatch_start = if record_timing {
                Some(Instant::now())
            } else {
                None
            };
            batch.total_m = total_m;
            batch.hidden = hidden;
            batch.ffn = ffn;
            batch.limit = limit;
            batch.gu_row_bytes = (hidden / 64) * 36;
            batch.d_row_bytes = (ffn / 64) * 36;
            // Choose cache-line / 64-row aligned chunk count per job for dynamic
            // work-stealing (eliminates imbalance, act_buf false sharing, and allows
            // L1-hot Q8_0 quantization of Phase 1 outputs with zero extra pass).
            let n_jobs = batch.jobs.len().max(1);
            if use_q8 {
                let p1_span = if self.inner.split_mode { ffn / 2 } else { ffn };
                let max_p1_chunks = (p1_span / 64).max(1);
                let want_p1 = if n_jobs <= 2 {
                    12
                } else if n_jobs <= 6 {
                    6
                } else if n_jobs <= 16 {
                    4
                } else {
                    2
                };
                batch.p1_chunks = want_p1.min(max_p1_chunks);
            } else {
                batch.p1_chunks = if n_jobs <= 2 {
                    16
                } else if n_jobs <= 6 {
                    8
                } else if n_jobs <= 16 {
                    4
                } else {
                    2
                };
            }
            batch.p2_chunks = if n_jobs <= 2 {
                16
            } else if n_jobs <= 6 {
                8
            } else if n_jobs <= 16 {
                4
            } else {
                2
            };
            // Dynamic Phase 2 uses per-worker scratch `[total_m, span]` and
            // socket-local reduction; covers both decode and typical prefill chunks.
            let p2_dynamic = total_m <= 64 && hidden.is_multiple_of(32);
            batch.p2_dynamic = p2_dynamic;
            if p2_dynamic {
                // Span per worker is at most `hidden` (single-socket) or `hidden - hidden/2` (dual-socket).
                let max_span = if self.inner.side_base[1] < self.inner.n_workers {
                    hidden - hidden / 2
                } else {
                    hidden
                };
                let stride = total_m * max_span;
                batch.p2_stride = stride;
                let need_p2 = self.inner.n_workers * stride;
                if batch.p2_scratch.len() < need_p2 {
                    batch.p2_scratch.resize(need_p2, 0.0);
                }
            } else {
                batch.p2_stride = 0;
            }
            let raw_ptr = (&**batch as *const SharedBatch) as usize;
            self.inner.phase1_done.store(0, Ordering::Relaxed);
            self.inner.phase2_done.store(0, Ordering::Relaxed);
            self.inner.node_p1_next[0].store(0, Ordering::Relaxed);
            self.inner.node_p1_next[1].store(0, Ordering::Relaxed);
            self.inner.node_p2_next[0].store(0, Ordering::Relaxed);
            self.inner.node_p2_next[1].store(0, Ordering::Relaxed);
            self.inner.node_p2_compute_done[0].store(0, Ordering::Relaxed);
            self.inner.node_p2_compute_done[1].store(0, Ordering::Relaxed);
            self.inner.batch_ptr.store(raw_ptr, Ordering::Release);
        }
        let next_gen = self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Skip mutex + condvar broadcast on the hot path when all workers are spinning.
        if self.inner.parked_workers.load(Ordering::SeqCst) > 0 {
            let mut g = self.inner.wake_mu.lock().expect("wake");
            *g = next_gen;
            self.inner.wake_cv.notify_all();
        }
        total_elems
    }
}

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
    // Align slices to 4-row units when span is divisible by 4 so the 4-row
    // AVX2 kernel runs with zero remainder and minimal load imbalance.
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

fn worker_loop(
    inner: &PoolInner,
    worker_id: usize,
    side: usize,
    side_idx: usize,
    side_total: usize,
    split_mode: bool,
) {
    let mut seen_gen = 0u64;
    // Keep CPU cores warm across DFly2 + attention + engram gaps (~15-30ms)
    // so Layer 1 never suffers a 3ms Linux futex wake storm, while parking cleanly
    // as soon as requests finish.
    let spin_budget_us = 100_000u128;
    // Reusable worker-local accumulator for static Phase 2 (large prefill `total_m > 32`).
    let mut local_out: Vec<f32> = Vec::new();
    loop {
        // Fast spin-wait for the next layer (sub-microsecond latency!)
        let mut cur_gen = inner.generation.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            let spin_start = Instant::now();
            while cur_gen == seen_gen {
                if inner.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                if spin_start.elapsed().as_micros() >= spin_budget_us {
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
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                cur_gen = inner.generation.load(Ordering::Acquire);
            }
        }
        seen_gen = cur_gen;
        let ptr = inner.batch_ptr.load(Ordering::Acquire) as *mut SharedBatch;
        if ptr.is_null() {
            inner.phase2_done.fetch_add(1, Ordering::Release);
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
        let out_base = if batch.out_override != 0 {
            batch.out_override as *mut f32
        } else {
            batch.out_acc.as_ptr() as *mut f32
        };
        let all_x = batch.all_x_packed.as_ptr();
        let all_xq_ptrs = batch.all_x_q8_ptrs.as_ptr() as *const *const u8;
        let all_toks = batch.all_tokens.as_ptr();
        let all_wts = batch.all_weights.as_ptr();
        let use_q8 = batch.use_q8;
        let act_q8_row = batch.act_q8_row_bytes;

        // Phase 1: dynamic per-NUMA-node work-stealing over cache-line / 64-row
        // aligned `(job, chunk)` tasks in this socket's local half of `gate` & `up`.
        let (p1_base, p1_span) = node_span(ffn, side, split_mode);
        let p1_chunks = batch.p1_chunks;
        let p1_total = batch.jobs.len() * p1_chunks;
        loop {
            let task = inner.node_p1_next[side].fetch_add(1, Ordering::Relaxed);
            if task >= p1_total {
                break;
            }
            let job = &batch.jobs[task / p1_chunks];
            let (j0, j1) = if use_q8 {
                chunk_slice_64(p1_base, p1_span, task % p1_chunks, p1_chunks)
            } else {
                chunk_slice(p1_base, p1_span, task % p1_chunks, p1_chunks)
            };
            if j0 < j1 {
                let gate_ptr = job.blob_ptr as *const u8;
                let up_ptr = unsafe { gate_ptr.add(gu_bytes) };
                let act_out = unsafe { act_base.add(job.pair_offset * ffn) };
                if use_q8 {
                    let act_q8_out = unsafe { act_q8_base.add(job.pair_offset * act_q8_row) };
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

        // Wait for all workers to finish Phase 1 (so full act[0..ffn] is ready)
        inner.phase1_done.fetch_add(1, Ordering::AcqRel);
        while inner.phase1_done.load(Ordering::Acquire) < inner.n_workers {
            std::hint::spin_loop();
        }

        // Phase 2: down projection on this socket's local half of `down`.
        if batch.p2_dynamic {
            let (p2_base, p2_span) = node_span(hidden, side, split_mode);
            let stride = batch.p2_stride;
            let my_buf = unsafe { (batch.p2_scratch.as_ptr() as *mut f32).add(worker_id * stride) };
            let elems = total_m * p2_span;
            unsafe {
                std::ptr::write_bytes(my_buf, 0, elems);
            }
            let p2_chunks = batch.p2_chunks;
            let p2_total = batch.jobs.len() * p2_chunks;
            loop {
                let task = inner.node_p2_next[side].fetch_add(1, Ordering::Relaxed);
                if task >= p2_total {
                    break;
                }
                let job = &batch.jobs[task / p2_chunks];
                let (i0, i1) = chunk_slice(p2_base, p2_span, task % p2_chunks, p2_chunks);
                if i0 < i1 {
                    let down_ptr = unsafe { (job.blob_ptr as *const u8).add(2 * gu_bytes) };
                    let w_ptr = unsafe { all_wts.add(job.pair_offset) };
                    let t_ptr = unsafe { all_toks.add(job.pair_offset) };
                    // Pass `down_base` aligned to `p2_base` and write into `my_buf[t * p2_span + (i0-p2_base)..(i1-p2_base)]`.
                    let down_side = unsafe { down_ptr.add(p2_base * batch.d_row_bytes) };
                    if use_q8 {
                        let act_q8_mat = unsafe { act_q8_base.add(job.pair_offset * act_q8_row) };
                        unsafe {
                            kernels_c::nvfp4_down_rows_q8(
                                down_side,
                                job.scales[2],
                                w_ptr,
                                act_q8_mat,
                                job.pair_len,
                                ffn,
                                p2_span,
                                i0 - p2_base,
                                i1 - p2_base,
                                t_ptr,
                                my_buf,
                            );
                        }
                    } else {
                        let act_mat = unsafe { act_base.add(job.pair_offset * ffn) };
                        unsafe {
                            kernels_c::nvfp4_down_rows(
                                down_side,
                                job.scales[2],
                                w_ptr,
                                act_mat,
                                job.pair_len,
                                ffn,
                                p2_span,
                                i0 - p2_base,
                                i1 - p2_base,
                                t_ptr,
                                my_buf,
                            );
                        }
                    }
                }
            }
            // Socket-local barrier + parallel reduction across this socket's workers ONLY!
            inner.node_p2_compute_done[side].fetch_add(1, Ordering::AcqRel);
            while inner.node_p2_compute_done[side].load(Ordering::Acquire) < side_total {
                std::hint::spin_loop();
            }
            let (r0, r1) = chunk_slice(0, p2_span, side_idx, side_total);
            if r0 < r1 {
                let w_start = inner.side_base[side];
                let scratch_base = batch.p2_scratch.as_ptr();
                let len = r1 - r0;
                #[cfg(target_arch = "x86_64")]
                let use_c_reduce = kernels_c::c_kernels_enabled();
                #[cfg(not(target_arch = "x86_64"))]
                let use_c_reduce = false;
                for t in 0..total_m {
                    let dst = unsafe { out_base.add(t * hidden + p2_base + r0) };
                    let row_off = t * p2_span + r0;
                    let first_src = unsafe { scratch_base.add(w_start * stride + row_off) };
                    #[cfg(target_arch = "x86_64")]
                    if use_c_reduce {
                        unsafe {
                            kernels_c::f32_reduce_add_strided(
                                dst, first_src, stride, side_total, len,
                            );
                        }
                        continue;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(first_src, dst, len);
                    }
                    for w_off in 1..side_total {
                        let src = unsafe { scratch_base.add((w_start + w_off) * stride + row_off) };
                        for k in 0..len {
                            unsafe {
                                *dst.add(k) += *src.add(k);
                            }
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

        let prev = inner.phase2_done.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == inner.n_workers {
            if let Some(t0) = batch.dispatch_start {
                inner
                    .last_async_us
                    .store(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let db_ptr = batch.doorbell_ptr;
            if db_ptr != 0 {
                let db_seq = batch.doorbell_seq;
                // Release scratch BEFORE signaling GPU doorbell so the next layer's
                // dispatch finds `async_in_flight == false` immediately.
                inner.async_in_flight.store(false, Ordering::Release);
                unsafe {
                    (*(db_ptr as *const AtomicU32)).store(db_seq, Ordering::Release);
                }
            }
        }
    }
}
