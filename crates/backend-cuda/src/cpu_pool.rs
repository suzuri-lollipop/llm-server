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

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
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
    act_buf: Vec<f32>,
    out_acc: Vec<f32>,
    total_m: usize,
    hidden: usize,
    ffn: usize,
    limit: f32,
    gu_row_bytes: usize,
    d_row_bytes: usize,
}

struct PoolInner {
    n_workers: usize,
    generation: AtomicU64,
    phase1_done: AtomicUsize,
    phase2_done: AtomicUsize,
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
        #[cfg(target_os = "linux")]
        {
            let mut n0 = physical_cpus_for_node(0);
            let mut n1 = physical_cpus_for_node(1);
            if !n0.is_empty() && !n1.is_empty() {
                // Reserve the first physical core of each socket (e.g. CPU 0 & CPU 22)
                // for the main engine thread, CUDA driver, HTTP server, and OS IRQs so
                // barrier-synchronized workers never suffer CFS preemption tail stalls!
                if n0.len() > 2 && n1.len() > 2 {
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
        let inner = Arc::new(PoolInner {
            n_workers,
            generation: AtomicU64::new(0),
            phase1_done: AtomicUsize::new(0),
            phase2_done: AtomicUsize::new(0),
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
            active: Mutex::new(()),
            scratch: Mutex::new(Box::new(SharedBatch {
                jobs: Vec::new(),
                all_tokens: Vec::new(),
                all_weights: Vec::new(),
                all_x_packed: Vec::new(),
                act_buf: Vec::new(),
                out_acc: Vec::new(),
                total_m: 0,
                hidden: 0,
                ffn: 0,
                limit: 0.0,
                gu_row_bytes: 0,
                d_row_bytes: 0,
            })),
            _threads: threads,
        }
    }

    /// Non-blocking dispatch of missed experts for one layer.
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
        let guard = self.active.lock().expect("cpu pool active");
        let total_elems = total_m * hidden;
        let mut total_pairs = 0usize;
        {
            let mut batch = self.scratch.lock().expect("cpu pool scratch");
            batch.jobs.clear();
            batch.all_tokens.clear();
            batch.all_weights.clear();
            batch.all_x_packed.clear();
            for &(blob_ptr, scales, members) in experts {
                if members.is_empty() {
                    continue;
                }
                let m = members.len();
                let x_offset = batch.all_x_packed.len();
                for &(t, w) in members {
                    batch.all_tokens.push(t as i32);
                    batch.all_weights.push(w);
                    batch
                        .all_x_packed
                        .extend_from_slice(&x_host[t * hidden..(t + 1) * hidden]);
                }
                batch.jobs.push(CpuExpertJob {
                    blob_ptr,
                    scales,
                    pair_offset: total_pairs,
                    pair_len: m,
                    x_offset,
                });
                total_pairs += m;
            }
            let need_act = total_pairs * ffn;
            if batch.act_buf.len() < need_act {
                batch.act_buf.resize(need_act, 0.0);
            }
            if batch.out_acc.len() < total_elems {
                batch.out_acc.resize(total_elems, 0.0);
            }
            batch.out_acc[..total_elems].fill(0.0);
            batch.total_m = total_m;
            batch.hidden = hidden;
            batch.ffn = ffn;
            batch.limit = limit;
            batch.gu_row_bytes = (hidden / 64) * 36;
            batch.d_row_bytes = (ffn / 64) * 36;
            let raw_ptr = (&**batch as *const SharedBatch) as usize;
            self.inner.phase1_done.store(0, Ordering::Relaxed);
            self.inner.phase2_done.store(0, Ordering::Relaxed);
            self.inner.batch_ptr.store(raw_ptr, Ordering::Release);
        }
        let next_gen = self.inner.generation.fetch_add(1, Ordering::AcqRel) + 1;
        // Wake any parked workers (no-op when workers are hot-spinning between layers).
        if let Ok(mut g) = self.inner.wake_mu.try_lock() {
            *g = next_gen;
            self.inner.wake_cv.notify_all();
        } else {
            let mut g = self.inner.wake_mu.lock().expect("wake");
            *g = next_gen;
            self.inner.wake_cv.notify_all();
        }
        CpuJobHandle {
            pool: self,
            _guard: guard,
            total_elems,
        }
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

fn worker_loop(
    inner: &PoolInner,
    side: usize,
    side_idx: usize,
    side_total: usize,
    split_mode: bool,
) {
    let mut seen_gen = 0u64;
    // Keep CPU cores warm at 2.2 GHz across attention/engram between MoE layers,
    // then park cleanly when no requests are running.
    let spin_budget_us = 15_000u128;
    // Reusable worker-local accumulator for Phase 2 to eliminate all cross-socket
    // QPI false sharing when accumulating multiple experts into out_acc!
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
                    let mut g = inner.wake_mu.lock().expect("wake");
                    while inner.generation.load(Ordering::Acquire) == seen_gen {
                        if inner.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        g = inner.wake_cv.wait(g).expect("wake wait");
                    }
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
        let (j0, j1) = row_slice(ffn, side, side_idx, side_total, split_mode);
        let (i0, i1) = row_slice(hidden, side, side_idx, side_total, split_mode);
        let act_base = batch.act_buf.as_ptr() as *mut f32;
        let out_base = batch.out_acc.as_ptr() as *mut f32;
        let all_x = batch.all_x_packed.as_ptr();
        let all_toks = batch.all_tokens.as_ptr();
        let all_wts = batch.all_weights.as_ptr();

        // Phase 1: gate + up + clamped SwiGLU on this worker's NUMA-local rows [j0..j1)
        if j0 < j1 {
            for job in &batch.jobs {
                let gate_ptr = job.blob_ptr as *const u8;
                let up_ptr = unsafe { gate_ptr.add(gu_bytes) };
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

        // Wait for all workers to finish Phase 1 (so full act[0..ffn] is ready)
        inner.phase1_done.fetch_add(1, Ordering::AcqRel);
        while inner.phase1_done.load(Ordering::Acquire) < inner.n_workers {
            std::hint::spin_loop();
        }

        // Phase 2: down projection on this worker's NUMA-local rows [i0..i1)
        // Accumulate into a worker-local buffer [total_m, span] and flush ONCE
        // to out_acc so there is zero QPI cache-line ping-pong across jobs!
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
                let act_mat = unsafe { act_base.add(job.pair_offset * ffn) };
                let w_ptr = unsafe { all_wts.add(job.pair_offset) };
                let t_ptr = unsafe { all_toks.add(job.pair_offset) };
                // Note: pass down shifted by i0 rows, row_start=0..span, hidden=span!
                let down_i0 = unsafe { down_ptr.add(i0 * batch.d_row_bytes) };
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
            // Flush [total_m, span] -> out_acc[t * hidden + i0 .. i1] ONCE!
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

        inner.phase2_done.fetch_add(1, Ordering::Release);
    }
}
