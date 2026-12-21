//! Decode-step capture: a single-token forward is a fixed sequence of
//! kernels, so it is recorded once into a CUDA graph and replayed for every
//! later token of the same request. Replaying removes the per-op host cost
//! (launches, shape checks, allocation) that dominates small-kernel models.
//!
//! Host data entering the recorded kernels (token ids, positions, attention
//! metadata, gathered table rows) goes through *sites*: a pinned staging
//! buffer plus a device buffer, allocated on first use and written with an
//! asynchronous copy that the graph captures. A replay refreshes the pinned
//! staging memory only; the graph's memcpy node re-reads it.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::{check, ffi, DeviceBuffer, EngineError, Result};

/// Reserved `GraphState` owner id for piecewise DFly2 drafter graphs.
/// Capped to `dfly_graph_max_entries()` live entries (default 1 on `<= 32 GiB` GPUs,
/// 4 on `>= 48 GiB`, override via `LK_DFLY_GRAPH_MAX_ENTRIES`) and evicted automatically on large prefill.
pub const DFLY_GRAPH_OWNER: u64 = u64::MAX - 1;

/// Reserved `GraphState` owner id for batched pure-decode (`B = 2..=8`) trunk CUDA graphs (`D-2`).
pub const BATCH_GRAPH_OWNER: u64 = u64::MAX - 2;

fn dfly_graph_max_entries() -> usize {
    if let Ok(v) = std::env::var("LK_DFLY_GRAPH_MAX_ENTRIES") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.max(1);
        }
    }
    let mut free = 0usize;
    let mut total = 0usize;
    let dev = unsafe { ffi::lk_cuda_get_device() };
    if unsafe { ffi::lk_cuda_memory(dev, &mut free, &mut total) } == 0 && total >= (48usize << 30) {
        4
    } else {
        1
    }
}

/// Pinned host memory owned by a site.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

fn write_padded_i32(pinned: &PinnedBuffer, v: &[i32], capacity: usize, zero_tail: bool) {
    let n = v.len().min(capacity);
    let dst = unsafe { std::slice::from_raw_parts_mut(pinned.ptr as *mut i32, capacity) };
    dst[..n].copy_from_slice(&v[..n]);
    if zero_tail {
        dst[n..].fill(0);
    }
}

impl PinnedBuffer {
    fn alloc(bytes: usize) -> Result<Self> {
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ffi::lk_cuda_pinned_alloc(&mut p, bytes.max(16)) },
            "pinned_alloc",
        )?;
        Ok(Self { ptr: p, bytes })
    }

    /// Copy host bytes into the pinned buffer.
    pub fn write(&self, src: &[u8]) {
        assert!(
            src.len() <= self.bytes,
            "pinned site overflow: {} > {}",
            src.len(),
            self.bytes
        );
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr as *mut u8, src.len()) };
    }

    /// Copy host bytes at `offset` into the pinned buffer.
    pub fn write_at(&self, src: &[u8], offset: usize) {
        assert!(offset + src.len() <= self.bytes, "pinned arena overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (self.ptr as *mut u8).add(offset),
                src.len(),
            )
        };
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { ffi::lk_cuda_pinned_free(self.ptr) };
    }
}

/// One host-input location: pinned staging + the device buffer the kernels read.
struct Site {
    pinned: PinnedBuffer,
    device: std::sync::Arc<DeviceBuffer>,
}

/// Idle-mode staging: a 4-segment event-fenced pinned ring (`4 x 4 MiB = 16 MiB`)
/// shared by every small upload and copied asynchronously on the work stream.
/// Retiring segments record a non-timing CUDA event on `g_stream`; wrapping only
/// waits on the single target segment's event if still in-flight (zero full-stream
/// drains in steady state!). Identical bytes (attention metadata, including 262K
/// `block_tables` up to 64 KiB) upload once and are served from a verified content cache.
const ARENA_NUM_SEGS: usize = 4;
const ARENA_SEG_BYTES: usize = 4 << 20;
const ARENA_BYTES: usize = ARENA_NUM_SEGS * ARENA_SEG_BYTES;
const CACHE_ENTRY_MAX_BYTES: usize = 128 << 10;
const CACHE_MAX_BYTES: usize = 2 << 20;
const CACHE_MAX_ENTRIES: usize = 512;

struct Arena {
    pinned: Option<PinnedBuffer>,
    seg: usize,
    seg_used: usize,
    seg_events: [*mut c_void; ARENA_NUM_SEGS],
    seg_pending: [bool; ARENA_NUM_SEGS],
    /// Verified content cache: hash -> (bytes, device buffer).
    cache: HashMap<u64, (Vec<u8>, std::sync::Arc<DeviceBuffer>)>,
    cache_bytes: usize,
}

unsafe impl Send for Arena {}

impl Default for Arena {
    fn default() -> Self {
        Self {
            pinned: None,
            seg: 0,
            seg_used: 0,
            seg_events: [std::ptr::null_mut(); ARENA_NUM_SEGS],
            seg_pending: [false; ARENA_NUM_SEGS],
            cache: HashMap::new(),
            cache_bytes: 0,
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for ev in &mut self.seg_events {
            if !ev.is_null() {
                unsafe { ffi::lk_cuda_event_destroy(*ev) };
                *ev = std::ptr::null_mut();
            }
        }
    }
}

fn hash_bytes(src: &[u8]) -> u64 {
    // FNV-1a; a hit is verified against the stored bytes, so a collision
    // costs a re-upload, never wrong data.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in src {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^ (src.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// A recorded CUDA graph.
struct Graph {
    exec: *mut c_void,
    graph: *mut c_void,
}

unsafe impl Send for Graph {}

impl Drop for Graph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            crate::flush_pending_cpu_moe();
            let _ = unsafe { ffi::lk_cuda_stream_synchronize() };
        }
        unsafe { ffi::lk_cuda_graph_destroy(self.graph, self.exec) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Eager execution.
    Idle,
    /// Eager step that also allocates the graph's host-input sites.
    Warming,
    /// Recording the kernel sequence (nothing executes).
    Capturing,
    /// Refreshing host inputs; the graph is launched when the step ends.
    Replaying,
}

#[derive(Default)]
struct GraphEntry {
    graph: Option<Graph>,
    sites: Vec<Site>,
    outputs: Vec<engine_core::TensorHandle>,
    /// Intermediate scratch buffers baked into `graph`; pinned here for the
    /// lifetime of `graph` so `Mode::Idle` / `arena.cache` / `pool_drain_idle`
    /// can never alias or free them. Returned to `POOL` when the entry drops.
    scratch: crate::CaptureScratch,
    /// Per-size-class peak new allocations observed during `Warming`, used to
    /// top up the thread-local buffer pool before `Capturing` without leaking
    /// high-water marks across unrelated steps or subtracting externally live
    /// tensors.
    needed_pool: HashMap<usize, usize>,
    warmups: u8,
    /// `pool_drain_epoch()` recorded when `graph` was captured; mismatch forces recapture.
    capture_epoch: u64,
}

#[derive(Default)]
pub struct GraphState {
    pub mode: AtomicU8,
    /// Per-(request_id, shape_tag, n_tokens) recorded graph + its own sites/outputs.
    entries: Mutex<HashMap<(u64, u32, usize), GraphEntry>>,
    /// Active `(request_id, tag, n_tokens)` for the step currently in progress.
    active_key: Mutex<(u64, u32, usize)>,
    /// `pool_live` snapshot taken at the start of `Mode::Warming`.
    warm_start_live: Mutex<HashMap<usize, usize>>,
    /// Next site index for the step in progress.
    site_idx: AtomicUsize,
    /// Next output index for the replay in progress.
    out_idx: std::sync::atomic::AtomicUsize,
    /// `pool_drain_epoch()` recorded immediately before `begin_capture`.
    capture_start_epoch: AtomicU64,
    /// Idle-mode pinned staging arena.
    arena: Mutex<Arena>,
}

impl GraphState {
    pub fn new() -> Self {
        Self {
            mode: AtomicU8::new(0),
            entries: Mutex::new(HashMap::new()),
            active_key: Mutex::new((0, 0, 0)),
            warm_start_live: Mutex::new(HashMap::new()),
            site_idx: AtomicUsize::new(0),
            out_idx: std::sync::atomic::AtomicUsize::new(0),
            capture_start_epoch: AtomicU64::new(0),
            arena: Mutex::new(Arena::default()),
        }
    }

    pub fn mode(&self) -> Mode {
        match self.mode.load(Ordering::Relaxed) {
            1 => Mode::Capturing,
            2 => Mode::Replaying,
            3 => Mode::Warming,
            _ => Mode::Idle,
        }
    }

    fn set_mode(&self, m: Mode) {
        self.mode.store(
            match m {
                Mode::Idle => 0,
                Mode::Capturing => 1,
                Mode::Replaying => 2,
                Mode::Warming => 3,
            },
            Ordering::Relaxed,
        );
    }

    /// A fixed-shape forward starts: capture on the second call for
    /// `(owner, tag, n_tokens)` (the first warms the sites and buffer pool so
    /// no allocation happens under capture), then replay on every later call
    /// with the same `(owner, tag, n_tokens)`.
    #[allow(dead_code)]
    pub fn step_begin(&self, owner: u64, disabled: bool) -> Result<Mode> {
        self.step_begin_tagged(owner, 0, 1, disabled)
    }

    pub fn step_begin_tagged(
        &self,
        owner: u64,
        tag: u32,
        n_tokens: usize,
        disabled: bool,
    ) -> Result<Mode> {
        let key = (owner, tag, n_tokens);
        *self.active_key.lock().unwrap() = key;
        if disabled {
            self.set_mode(Mode::Idle);
            return Ok(Mode::Idle);
        }
        let needed_pool = {
            let epoch = crate::pool_drain_epoch();
            let mut entries = self.entries.lock().unwrap();
            if owner == DFLY_GRAPH_OWNER {
                let max_dfly = dfly_graph_max_entries();
                if max_dfly <= 1 {
                    entries.retain(|&(o, t, n), _| {
                        o != DFLY_GRAPH_OWNER || (t == tag && n == n_tokens)
                    });
                } else if !entries.contains_key(&key) {
                    let cur_cnt = entries
                        .keys()
                        .filter(|&&(o, _, _)| o == DFLY_GRAPH_OWNER)
                        .count();
                    if cur_cnt >= max_dfly {
                        let drop_n = cur_cnt - max_dfly + 1;
                        let victims: Vec<(u64, u32, usize)> = entries
                            .keys()
                            .copied()
                            .filter(|&(o, t, n)| {
                                o == DFLY_GRAPH_OWNER && !(t == tag && n == n_tokens)
                            })
                            .take(drop_n)
                            .collect();
                        for v in victims {
                            entries.remove(&v);
                        }
                    }
                }
            } else if owner == BATCH_GRAPH_OWNER && !entries.contains_key(&key) {
                let cur_cnt = entries
                    .keys()
                    .filter(|&&(o, _, _)| o == BATCH_GRAPH_OWNER)
                    .count();
                if cur_cnt >= 8 {
                    if let Some(victim) = entries
                        .keys()
                        .copied()
                        .find(|&(o, _, _)| o == BATCH_GRAPH_OWNER)
                    {
                        entries.remove(&victim);
                    }
                }
            }
            let any_live_graph = entries
                .values()
                .any(|e| e.graph.is_some() && e.capture_epoch == epoch);
            let entry = entries.entry(key).or_default();
            if entry.graph.is_some() && entry.capture_epoch != epoch {
                // Idle pooled scratch buffers were freed since this graph was captured;
                // drop the stale graph and re-warm/re-capture safely.
                entry.graph = None;
                entry.sites.clear();
                entry.outputs.clear();
                entry.scratch.clear();
                entry.needed_pool.clear();
                entry.warmups = 0;
            }
            if entry.graph.is_some() {
                self.site_idx.store(0, Ordering::Relaxed);
                self.out_idx.store(0, Ordering::Relaxed);
                self.set_mode(Mode::Replaying);
                return Ok(Mode::Replaying);
            }
            if entry.warmups == 0 {
                entry.warmups = 1;
                entry.sites.clear();
                entry.outputs.clear();
                entry.scratch.clear();
                entry.needed_pool.clear();
                self.site_idx.store(0, Ordering::Relaxed);
                // Only drain idle pool when no other live graph depends on pooled scratch.
                if !any_live_graph {
                    crate::pool_drain_idle();
                }
                *self.warm_start_live.lock().unwrap() = crate::pool_live_snapshot();
                crate::pool_reset_high_water();
                self.set_mode(Mode::Warming);
                return Ok(Mode::Warming);
            }
            entry.outputs.clear();
            entry.scratch.clear();
            entry.needed_pool.clone()
        };
        // the warm-up pass created the sites; keep them
        self.site_idx.store(0, Ordering::Relaxed);
        self.out_idx.store(0, Ordering::Relaxed);
        // no allocation may happen under capture: fill the pool first
        crate::flush_pending_cpu_moe();
        crate::pool_top_up_for(&needed_pool)?;
        self.capture_start_epoch
            .store(crate::pool_drain_epoch(), Ordering::Release);
        crate::pool_capture_begin();
        if let Err(e) = check(
            unsafe { ffi::lk_cuda_stream_begin_capture() },
            "begin_capture",
        ) {
            let _ = crate::pool_capture_end();
            return Err(e);
        }
        self.set_mode(Mode::Capturing);
        Ok(Mode::Capturing)
    }

    /// Make `src` (host bytes) available to the kernels as a device buffer of
    /// `len` floats. Under capture the copy is recorded; under replay only
    /// the pinned staging is refreshed.
    /// Like `host_input` but the device buffer always holds `capacity` values
    /// (zero padded), so a growing host slice (block tables) maps to one site.
    pub fn host_input_padded_i32(&self, v: &[i32], capacity: usize) -> Result<DeviceBuffer> {
        let mode = self.mode();
        if mode == Mode::Idle {
            let n = v.len();
            if n == 0 {
                let z = [0i32; 1];
                let bytes = unsafe { std::slice::from_raw_parts(z.as_ptr() as *const u8, 4) };
                return self.arena_input(bytes, 1);
            }
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n * 4) };
            return self.arena_input(bytes, n);
        }
        let cap = capacity.max(v.len()).max(1);
        let idx = self.site_idx.fetch_add(1, Ordering::Relaxed);
        let key = *self.active_key.lock().unwrap();
        let mut entries = self.entries.lock().unwrap();
        let sites = &mut entries.entry(key).or_default().sites;
        let bytes = cap * 4;
        match mode {
            Mode::Warming => {
                let pinned = PinnedBuffer::alloc(bytes)?;
                write_padded_i32(&pinned, v, cap, true);
                let device = std::sync::Arc::new(DeviceBuffer::alloc(cap)?);
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_async(
                            device.as_mut_ptr() as *mut c_void,
                            pinned.as_ptr(),
                            bytes,
                            1,
                        )
                    },
                    "h2d async",
                )?;
                sites.push(Site { pinned, device });
                Ok(sites[idx].device.view(0, cap))
            }
            Mode::Capturing | Mode::Replaying => {
                let site = sites
                    .get(idx)
                    .ok_or_else(|| EngineError::Backend(format!("graph site {idx} missing")))?;
                let site_cap = site.device.len;
                if v.len() > site_cap {
                    return Err(EngineError::Backend(format!(
                        "graph padded site {idx} overflow: {} > {site_cap}",
                        v.len()
                    )));
                }
                write_padded_i32(&site.pinned, v, site_cap, false);
                if mode == Mode::Capturing {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_async(
                                site.device.as_mut_ptr() as *mut c_void,
                                site.pinned.as_ptr(),
                                site_cap * 4,
                                1,
                            )
                        },
                        "h2d async",
                    )?;
                }
                Ok(site.device.view(0, site_cap))
            }
            Mode::Idle => unreachable!(),
        }
    }

    pub fn host_input(&self, src: &[u8], len: usize) -> Result<DeviceBuffer> {
        let mode = self.mode();
        if mode == Mode::Idle {
            return self.arena_input(src, len);
        }
        let idx = self.site_idx.fetch_add(1, Ordering::Relaxed);
        let key = *self.active_key.lock().unwrap();
        let mut entries = self.entries.lock().unwrap();
        let sites = &mut entries.entry(key).or_default().sites;
        match mode {
            Mode::Warming => {
                let pinned = PinnedBuffer::alloc(src.len())?;
                pinned.write(src);
                let device = std::sync::Arc::new(DeviceBuffer::alloc(len)?);
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_async(
                            device.as_mut_ptr() as *mut c_void,
                            pinned.as_ptr(),
                            src.len(),
                            1,
                        )
                    },
                    "h2d async",
                )?;
                sites.push(Site { pinned, device });
                Ok(sites[idx].device.view(0, len))
            }
            Mode::Capturing => {
                // the warm-up pass created the site; record the copy only
                if let Some(site) = sites.get(idx) {
                    site.pinned.write(src);
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_async(
                                site.device.as_mut_ptr() as *mut c_void,
                                site.pinned.as_ptr(),
                                src.len(),
                                1,
                            )
                        },
                        "h2d async",
                    )?;
                    return Ok(site.device.view(0, len));
                }
                let pinned = PinnedBuffer::alloc(src.len())?;
                pinned.write(src);
                let device = std::sync::Arc::new(DeviceBuffer::alloc(len)?);
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_async(
                            device.as_mut_ptr() as *mut c_void,
                            pinned.as_ptr(),
                            src.len(),
                            1,
                        )
                    },
                    "h2d async",
                )?;
                sites.push(Site { pinned, device });
                Ok(sites[idx].device.view(0, len))
            }
            Mode::Replaying => {
                let site = sites
                    .get(idx)
                    .ok_or_else(|| EngineError::Backend(format!("graph site {idx} missing")))?;
                if src.len() > site.pinned.bytes {
                    return Err(EngineError::Backend(format!(
                        "graph site {idx}: {} bytes on replay but {} at capture",
                        src.len(),
                        site.pinned.bytes
                    )));
                }
                site.pinned.write(src);
                Ok(site.device.view(0, len))
            }
            Mode::Idle => unreachable!(),
        }
    }

    /// Idle-mode upload through the 4-segment event-fenced pinned ring.
    fn arena_input(&self, src: &[u8], len: usize) -> Result<DeviceBuffer> {
        if src.len() > ARENA_SEG_BYTES {
            let device = DeviceBuffer::alloc(len)?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_h2d(
                        device.as_mut_ptr() as *mut c_void,
                        src.as_ptr() as *const c_void,
                        src.len(),
                    )
                },
                "h2d large input",
            )?;
            return Ok(device);
        }
        let mut arena = self.arena.lock().expect("arena");
        let cacheable = src.len() <= CACHE_ENTRY_MAX_BYTES;
        let h = if cacheable {
            let h = hash_bytes(src);
            if let Some((bytes, dev)) = arena.cache.get(&h) {
                if bytes == src {
                    return Ok(dev.view(0, len));
                }
            }
            h
        } else {
            0
        };
        if arena.pinned.is_none() {
            arena.pinned = Some(PinnedBuffer::alloc(ARENA_BYTES)?);
        }
        if arena.seg_used + src.len() > ARENA_SEG_BYTES {
            let cur = arena.seg;
            if arena.seg_events[cur].is_null() {
                let mut ev: *mut c_void = std::ptr::null_mut();
                check(
                    unsafe { ffi::lk_cuda_event_create_notiming(&mut ev) },
                    "arena event create",
                )?;
                arena.seg_events[cur] = ev;
            }
            check(
                unsafe { ffi::lk_cuda_event_record_main(arena.seg_events[cur]) },
                "arena event record",
            )?;
            arena.seg_pending[cur] = true;

            let next = (cur + 1) & (ARENA_NUM_SEGS - 1);
            arena.seg = next;
            arena.seg_used = 0;
            if arena.seg_pending[next] {
                let ev = arena.seg_events[next];
                let q = unsafe { ffi::lk_cuda_event_query(ev) };
                if q == 0 {
                    // Only flush CPU MoE doorbell & wait when this oldest segment's
                    // async H2D copies have not yet retired on `g_stream`.
                    crate::flush_pending_cpu_moe();
                    check(unsafe { ffi::lk_cuda_event_sync(ev) }, "arena seg sync")?;
                } else if q < 0 {
                    check(q, "arena seg query")?;
                }
                arena.seg_pending[next] = false;
            }
        }
        if cacheable
            && (arena.cache.len() >= CACHE_MAX_ENTRIES
                || arena.cache_bytes + src.len() > CACHE_MAX_BYTES)
        {
            // Evict metadata cache entries without stalling the GPU stream:
            // evicted DeviceBuffers return directly to the stream-ordered pool.
            arena.cache.clear();
            arena.cache_bytes = 0;
        }
        let at = arena.seg * ARENA_SEG_BYTES + arena.seg_used;
        arena.pinned.as_ref().unwrap().write_at(src, at);
        arena.seg_used = (arena.seg_used + src.len() + 15) & !15;
        if cacheable {
            let device = std::sync::Arc::new(DeviceBuffer::alloc(len)?);
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_async(
                        device.as_mut_ptr() as *mut c_void,
                        arena.pinned.as_ref().unwrap().as_ptr().add(at),
                        src.len(),
                        1,
                    )
                },
                "h2d async",
            )?;
            let out = device.view(0, len);
            arena.cache_bytes += src.len();
            arena.cache.insert(h, (src.to_vec(), device));
            Ok(out)
        } else {
            let device = DeviceBuffer::alloc(len)?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_async(
                        device.as_mut_ptr() as *mut c_void,
                        arena.pinned.as_ref().unwrap().as_ptr().add(at),
                        src.len(),
                        1,
                    )
                },
                "h2d async",
            )?;
            Ok(device)
        }
    }

    /// Record an op output while capturing.
    pub fn record_output(&self, t: &engine_core::TensorHandle) {
        let key = *self.active_key.lock().unwrap();
        let mut entries = self.entries.lock().unwrap();
        entries.entry(key).or_default().outputs.push(t.clone());
    }

    /// The next `n` recorded outputs without consuming them (replay only).
    pub fn peek_outputs(&self, n: usize) -> Option<Vec<engine_core::TensorHandle>> {
        if self.mode() != Mode::Replaying {
            return None;
        }
        let i = self.out_idx.load(Ordering::Relaxed);
        let key = *self.active_key.lock().unwrap();
        let entries = self.entries.lock().unwrap();
        let outs = &entries.get(&key)?.outputs;
        (i + n <= outs.len()).then(|| outs[i..i + n].to_vec())
    }

    /// Next recorded output while replaying.
    pub fn next_output(&self) -> Option<engine_core::TensorHandle> {
        if self.mode() != Mode::Replaying {
            return None;
        }
        let i = self.out_idx.fetch_add(1, Ordering::Relaxed);
        let key = *self.active_key.lock().unwrap();
        let entries = self.entries.lock().unwrap();
        entries.get(&key)?.outputs.get(i).cloned()
    }

    /// The step produced its logits: finish the recording (first time) or
    /// replay the graph, then return to `Mode::Idle`.
    pub fn step_end(&self) -> Result<()> {
        let key = *self.active_key.lock().unwrap();
        match self.mode() {
            Mode::Warming => {
                let hw = crate::pool_high_water_snapshot();
                let start = self.warm_start_live.lock().unwrap().clone();
                let mut needed = HashMap::new();
                for (class, high) in hw {
                    let base = start.get(&class).copied().unwrap_or(0);
                    let delta = high.saturating_sub(base);
                    if delta > 0 {
                        needed.insert(class, delta);
                    }
                }
                if let Some(e) = self.entries.lock().unwrap().get_mut(&key) {
                    e.needed_pool = needed;
                    e.outputs.clear();
                }
                self.set_mode(Mode::Idle);
                Ok(())
            }
            Mode::Idle => Ok(()),
            Mode::Replaying => {
                let now_epoch = crate::pool_drain_epoch();
                let exec = {
                    let mut entries = self.entries.lock().unwrap();
                    let Some(e) = entries.get_mut(&key) else {
                        self.set_mode(Mode::Idle);
                        return Err(EngineError::Backend("graph vanished".into()));
                    };
                    if e.capture_epoch != now_epoch {
                        e.graph = None;
                        e.sites.clear();
                        e.outputs.clear();
                        e.scratch.clear();
                        e.needed_pool.clear();
                        e.warmups = 0;
                        self.set_mode(Mode::Idle);
                        return Err(EngineError::Backend(
                            "CUDA graph invalidated mid-replay by scratch reallocation".into(),
                        ));
                    }
                    e.graph
                        .as_ref()
                        .map(|g| g.exec)
                        .ok_or_else(|| EngineError::Backend("graph vanished".into()))?
                };
                self.set_mode(Mode::Idle);
                check(unsafe { ffi::lk_cuda_graph_launch(exec) }, "graph_launch")?;
                Ok(())
            }
            Mode::Capturing => {
                self.set_mode(Mode::Idle);
                let mut graph: *mut c_void = std::ptr::null_mut();
                let end_rc = unsafe { ffi::lk_cuda_stream_end_capture(&mut graph) };
                let scratch = crate::pool_capture_end();
                if let Err(e) = check(end_rc, "end_capture") {
                    drop(scratch);
                    if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                        ent.outputs.clear();
                        ent.scratch.clear();
                        ent.warmups = 0;
                    }
                    return Err(e);
                }
                let mut exec: *mut c_void = std::ptr::null_mut();
                if let Err(e) = check(
                    unsafe { ffi::lk_cuda_graph_instantiate(graph, &mut exec) },
                    "graph_instantiate",
                ) {
                    unsafe { ffi::lk_cuda_graph_destroy(graph, std::ptr::null_mut()) };
                    drop(scratch);
                    if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                        ent.outputs.clear();
                        ent.scratch.clear();
                        ent.warmups = 0;
                    }
                    return Err(e);
                }
                if let Err(e) = check(unsafe { ffi::lk_cuda_graph_launch(exec) }, "graph_launch") {
                    unsafe { ffi::lk_cuda_graph_destroy(graph, exec) };
                    drop(scratch);
                    if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                        ent.outputs.clear();
                        ent.scratch.clear();
                        ent.warmups = 0;
                    }
                    return Err(e);
                }
                let start_epoch = self.capture_start_epoch.load(Ordering::Acquire);
                let now_epoch = crate::pool_drain_epoch();
                if now_epoch != start_epoch {
                    crate::flush_pending_cpu_moe();
                    let _ = unsafe { ffi::lk_cuda_stream_synchronize() };
                    unsafe { ffi::lk_cuda_graph_destroy(graph, exec) };
                    drop(scratch);
                    if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                        ent.graph = None;
                        ent.outputs.clear();
                        ent.scratch.clear();
                        ent.warmups = 0;
                    }
                    return Ok(());
                }
                if let Some(e) = self.entries.lock().unwrap().get_mut(&key) {
                    e.graph = Some(Graph { exec, graph });
                    e.scratch = scratch;
                    e.capture_epoch = now_epoch;
                }
                Ok(())
            }
        }
    }

    /// True when at least one captured/warming graph entry belongs to `owner`.
    pub fn has_owner(&self, owner: u64) -> bool {
        self.entries
            .lock()
            .unwrap()
            .keys()
            .any(|&(o, _, _)| o == owner)
    }

    /// True when `(owner, tag, n_tokens)` currently has a warming or captured entry.
    pub fn has_key(&self, owner: u64, tag: u32, n_tokens: usize) -> bool {
        self.entries
            .lock()
            .unwrap()
            .contains_key(&(owner, tag, n_tokens))
    }

    #[cfg(test)]
    pub fn owner_entry_count(&self, owner: u64) -> usize {
        self.entries
            .lock()
            .unwrap()
            .keys()
            .filter(|&&(o, _, _)| o == owner)
            .count()
    }

    /// Drop all graphs of a finished request (its state buffers are gone).
    pub fn forget(&self, owner: u64) {
        self.entries
            .lock()
            .unwrap()
            .retain(|&(o, _, _), _| o != owner);
    }

    pub fn disable(&self) {
        self.set_mode(Mode::Idle);
    }

    /// Abort any active capture/warmup/replay cleanly back to `Mode::Idle` on error
    /// so a failed graph scope can never poison subsequent steps.
    pub fn abort_to_idle(&self) {
        let key = *self.active_key.lock().unwrap();
        match self.mode() {
            Mode::Capturing => {
                self.set_mode(Mode::Idle);
                let mut graph: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { ffi::lk_cuda_stream_end_capture(&mut graph) };
                let scratch = crate::pool_capture_end();
                if rc == 0 && !graph.is_null() {
                    unsafe { ffi::lk_cuda_graph_destroy(graph, std::ptr::null_mut()) };
                }
                drop(scratch);
                if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                    ent.outputs.clear();
                    ent.scratch.clear();
                    ent.warmups = 0;
                }
            }
            Mode::Warming => {
                self.set_mode(Mode::Idle);
                if let Some(ent) = self.entries.lock().unwrap().get_mut(&key) {
                    ent.outputs.clear();
                    ent.sites.clear();
                    ent.warmups = 0;
                }
            }
            Mode::Replaying => {
                self.set_mode(Mode::Idle);
            }
            Mode::Idle => {}
        }
    }
}
