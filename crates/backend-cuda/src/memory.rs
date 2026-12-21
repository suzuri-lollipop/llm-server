//! GPU device memory pool, async upload arena, pinned host staging, weight arena, and P2P slots.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{EngineError, Result, TensorHandle};

use crate::ffi;
use crate::tier::{flush_pending_cpu_moe, HAS_PENDING_CPU_MOE};
use crate::CudaWeight;

/// Host-time profile of kernel launches (`LK_CUDA_OPS=1`): the time between
/// two launches is charged to the earlier one, so a sync inside `get_floats`
/// shows up on the op that preceded it.
pub(crate) fn ops_tick(what: &str) {
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static PREV: Mutex<Option<String>> = Mutex::new(None);
    static TABLE: Mutex<Option<std::collections::HashMap<String, (u64, u128)>>> = Mutex::new(None);
    static COUNT: AtomicI64 = AtomicI64::new(0);
    if !*ON.get_or_init(|| {
        std::env::var_os("LK_CUDA_OPS").is_some() || std::env::var_os("LK_CUDA_OPS_SYNC").is_some()
    }) {
        return;
    }
    let sync = *SYNC.get_or_init(|| std::env::var_os("LK_CUDA_OPS_SYNC").is_some());
    if sync {
        // Note: only sync once the model has started inference (avoid blocking during upload).
        if what != "cpu moe ring wait_and_add" {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
        }
    }
    let now = Instant::now();
    let mut last = LAST.lock().unwrap();
    if sync {
        if let Some(t) = *last {
            let dt = now.duration_since(t).as_micros();
            // Ignore idle gaps between requests (> 100ms)
            if dt < 100_000 {
                let mut table = TABLE.lock().unwrap();
                let entry = table
                    .get_or_insert_with(Default::default)
                    .entry(what.to_string())
                    .or_insert((0, 0));
                entry.0 += 1;
                entry.1 += dt;
            }
        }
        *last = Some(Instant::now());
    } else {
        if let (Some(t), Some(prev)) = (*last, PREV.lock().unwrap().clone()) {
            let mut table = TABLE.lock().unwrap();
            let entry = table
                .get_or_insert_with(Default::default)
                .entry(prev)
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += now.duration_since(t).as_micros();
        }
        *last = Some(now);
        *PREV.lock().unwrap() = Some(what.to_string());
    }
    if COUNT.fetch_add(1, Ordering::Relaxed) % 20000 == 19999 {
        let table = TABLE.lock().unwrap();
        if let Some(t) = table.as_ref() {
            let mut rows: Vec<_> = t.iter().map(|(k, (n, us))| (k.clone(), *n, *us)).collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.2));
            eprintln!(
                "--- cuda ops (top 30 by {} time) ---",
                if sync { "gpu-sync" } else { "host" }
            );
            for (k, n, us) in rows.iter().take(30) {
                let per = us / (*n).max(1) as u128;
                eprintln!("{k:32} {n:7} calls {us:10} us  ({per} us/call)");
            }
        }
    }
}

pub(crate) fn check(code: i32, what: &str) -> Result<()> {
    ops_tick(what);
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        std::ffi::CStr::from_ptr(ffi::lk_cuda_last_error())
            .to_string_lossy()
            .into_owned()
    };
    Err(EngineError::BackendOp {
        backend: "cuda".into(),
        msg: format!("{what}: {msg}"),
    })
}

/// Device memory buffer (element count in f32 units unless noted).
pub struct DeviceBuffer {
    pub(crate) ptr: *mut c_void,
    pub len: usize,
    /// Pool size class (the allocation may be larger than `len`).
    pub(crate) class: usize,
    /// CUDA device ordinal this allocation resides on.
    pub(crate) device_id: i32,
    /// Allocated via stream-ordered `cudaMallocAsync` (must be freed with `cudaFreeAsync`).
    pub(crate) async_alloc: bool,
    /// Allocated from the isolated global `SPARSE_SEL_POOL` (never pins `cudaMallocAsync` super-slabs).
    pub(crate) sparse_sel: bool,
    /// A view into another buffer keeps that base alive and frees nothing.
    pub(crate) owner: Option<Arc<DeviceBuffer>>,
    /// Owning thread's pool so cross-thread drops return memory to the allocating
    /// thread's stream-ordered pool (or deferred-free queue) without leaking or racing.
    pub(crate) origin: Option<Arc<OriginPool>>,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

/// Global thread-safe free list dedicated to small cross-step sparse selection buffers
/// (`CudaSparseSel`), kept completely separate from `cudaMallocAsync` so long-lived
/// 16 KiB DFly2 handles never pin 256 MiB prefill super-slabs in the default mempool.
pub(crate) struct RawCudaPtr(*mut c_void);
unsafe impl Send for RawCudaPtr {}
unsafe impl Sync for RawCudaPtr {}

pub(crate) struct OriginPool {
    pub(crate) owner_tid: std::thread::ThreadId,
    pub(crate) device_id: i32,
    pub(crate) pool: Mutex<HashMap<usize, Vec<RawCudaPtr>>>,
    pub(crate) live: Mutex<HashMap<usize, usize>>,
    pub(crate) high: Mutex<HashMap<usize, usize>>,
    pub(crate) deferred_free: Mutex<Vec<(RawCudaPtr, bool)>>, // (ptr, async_alloc)
}

impl Drop for OriginPool {
    fn drop(&mut self) {
        let has_ptrs = self
            .pool
            .lock()
            .map(|p| p.values().any(|v| v.iter().any(|x| !x.0.is_null())))
            .unwrap_or(false)
            || self
                .deferred_free
                .lock()
                .map(|d| d.iter().any(|x| !x.0 .0.is_null()))
                .unwrap_or(false);
        if has_ptrs {
            flush_pending_cpu_moe();
            let _ = unsafe { ffi::lk_cuda_stream_synchronize() };
        }
        if let Ok(mut pool) = self.pool.lock() {
            for (_, v) in pool.drain() {
                for p in v {
                    if !p.0.is_null() {
                        unsafe { ffi::lk_cuda_free_on(self.device_id, p.0) };
                    }
                }
            }
        }
        if let Ok(mut def) = self.deferred_free.lock() {
            for (p, _) in def.drain(..) {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(self.device_id, p.0) };
                }
            }
        }
    }
}

pub(crate) type SparseSelMap = HashMap<(i32, usize), Vec<RawCudaPtr>>;

pub(crate) fn sparse_sel_pool() -> &'static Mutex<SparseSelMap> {
    static POOL: std::sync::OnceLock<Mutex<SparseSelMap>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn drain_sparse_sel_pool() {
    let drained: Vec<(i32, RawCudaPtr)> = sparse_sel_pool()
        .lock()
        .expect("sparse_sel_pool")
        .drain()
        .flat_map(|((dev, _), v)| v.into_iter().map(move |p| (dev, p)))
        .collect();
    if !drained.is_empty() && HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
        flush_pending_cpu_moe();
    }
    for (dev, p) in drained {
        if !p.0.is_null() {
            unsafe { ffi::lk_cuda_free_on(dev, p.0) };
        }
    }
}

// Size-class free list for device buffers: every op allocates its output,
// and a cudaMalloc/cudaFree pair per op costs more than the kernel.
//
// Each thread + device gets an `OriginPool` shared via `Arc` by buffers it
// allocates: a buffer dropped on another thread returns to the allocating
// thread's pool (safe because the allocating thread reuses it strictly in
// FIFO order on its stream) or queues into `deferred_free`.
thread_local! {
    static ORIGIN_POOLS: Mutex<HashMap<i32, Arc<OriginPool>>> = Mutex::new(HashMap::new());
    /// Active while a CUDA graph is capturing on this thread: records every
    /// pooled buffer pointer handed out during capture so `pool_capture_end()`
    /// can pin those scratch buffers exclusively inside `GraphEntry.scratch`.
    static CAPTURE_USED: Mutex<Option<std::collections::HashSet<usize>>> = const { Mutex::new(None) };
    /// Dedicated pinned staging buffers allocated when `upload_async_with` runs
    /// during CUDA graph capture, kept alive as part of `CaptureScratch`.
    static CAPTURE_PINNED: Mutex<Option<Vec<PinnedHostBuf>>> = const { Mutex::new(None) };
}

pub(crate) fn current_device_id() -> i32 {
    unsafe { ffi::lk_cuda_get_device() }
}

pub(crate) fn current_origin_pool() -> Arc<OriginPool> {
    let dev = current_device_id();
    ORIGIN_POOLS.with(|m| {
        let mut map = m.lock().expect("origin_pools");
        Arc::clone(map.entry(dev).or_insert_with(|| {
            Arc::new(OriginPool {
                owner_tid: std::thread::current().id(),
                device_id: dev,
                pool: Mutex::new(HashMap::new()),
                live: Mutex::new(HashMap::new()),
                high: Mutex::new(HashMap::new()),
                deferred_free: Mutex::new(Vec::new()),
            })
        }))
    })
}

pub(crate) fn drain_origin_deferred(origin: &OriginPool) {
    let is_capturing = CAPTURE_USED.with(|c| c.lock().unwrap().is_some());
    if is_capturing {
        return;
    }
    let pending: Vec<(RawCudaPtr, bool)> = {
        let mut g = origin.deferred_free.lock().expect("deferred_free");
        if g.is_empty() {
            return;
        }
        std::mem::take(&mut *g)
    };
    if pending.iter().any(|&(_, is_async)| !is_async)
        && HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire)
    {
        flush_pending_cpu_moe();
    }
    for (p, is_async) in pending {
        if p.0.is_null() {
            continue;
        }
        if is_async {
            unsafe { ffi::lk_cuda_free_async(p.0) };
        } else {
            unsafe { ffi::lk_cuda_free_on(origin.device_id, p.0) };
        }
    }
}

#[derive(Default)]
pub struct CaptureScratch {
    pub buffers: Vec<DeviceBuffer>,
    pub(crate) pinned_hosts: Vec<PinnedHostBuf>,
}

impl CaptureScratch {
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.pinned_hosts.clear();
    }
}

pub(crate) static IS_CAPTURING: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub fn pool_capture_begin() {
    IS_CAPTURING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    CAPTURE_USED.with(|c| {
        *c.lock().unwrap() = Some(std::collections::HashSet::new());
    });
    CAPTURE_PINNED.with(|c| {
        *c.lock().unwrap() = Some(Vec::new());
    });
}

/// Finish tracking capture allocations and extract every idle pooled buffer
/// whose pointer was baked into the captured CUDA graph so no `Mode::Idle` op,
/// cache entry, or `pool_drain_idle` can alias or free it while the graph lives.
pub fn pool_capture_end() -> CaptureScratch {
    IS_CAPTURING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    let pinned_hosts = CAPTURE_PINNED
        .with(|c| c.lock().unwrap().take())
        .unwrap_or_default();
    let used = CAPTURE_USED.with(|c| c.lock().unwrap().take());
    let Some(used) = used else {
        return CaptureScratch {
            buffers: Vec::new(),
            pinned_hosts,
        };
    };
    if used.is_empty() {
        return CaptureScratch {
            buffers: Vec::new(),
            pinned_hosts,
        };
    }
    let origin = current_origin_pool();
    let mut pinned = Vec::new();
    let mut pool = origin.pool.lock().unwrap();
    let mut live = origin.live.lock().unwrap();
    for (&class, bufs) in pool.iter_mut() {
        let mut i = 0;
        while i < bufs.len() {
            if used.contains(&(bufs[i].0 as usize)) {
                let raw = bufs.swap_remove(i);
                *live.entry(class).or_insert(0) += 1;
                pinned.push(DeviceBuffer {
                    ptr: raw.0,
                    len: 0,
                    class,
                    device_id: origin.device_id,
                    async_alloc: false,
                    sparse_sel: false,
                    owner: None,
                    origin: Some(Arc::clone(&origin)),
                });
            } else {
                i += 1;
            }
        }
    }
    CaptureScratch {
        buffers: pinned,
        pinned_hosts,
    }
}

pub fn pool_live_snapshot() -> HashMap<usize, usize> {
    current_origin_pool().live.lock().unwrap().clone()
}

pub fn pool_high_water_snapshot() -> HashMap<usize, usize> {
    current_origin_pool().high.lock().unwrap().clone()
}

/// Reset the pool high-water mark before a graph warm-up so prefill scratch
/// sizes do not cause `pool_top_up` to pre-allocate hundreds of MiB for decode.
pub fn pool_reset_high_water() {
    let origin = current_origin_pool();
    let live = origin.live.lock().unwrap().clone();
    let mut hw = origin.high.lock().unwrap();
    hw.clear();
    for (k, v) in live {
        if v > 0 {
            hw.insert(k, v);
        }
    }
}

pub(crate) static POOL_DRAIN_EPOCH: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Increment `POOL_DRAIN_EPOCH` whenever a persistent device buffer is freed or
/// reallocated so captured CUDA graphs referencing old addresses are invalidated.
pub fn bump_pool_drain_epoch() {
    POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Monotonic counter incremented whenever `POOL` idle buffers or global CUDA
/// scratch buffers are freed/reallocated. Captured CUDA graphs check this epoch
/// before replaying so a graph can never dereference a freed buffer.
pub fn pool_drain_epoch() -> u64 {
    POOL_DRAIN_EPOCH
        .load(std::sync::atomic::Ordering::Acquire)
        .wrapping_add(unsafe { ffi::lk_cuda_scratch_epoch() })
}

/// Free all idle cached scratch buffers back to CUDA.
pub fn pool_drain_idle() {
    flush_pending_cpu_moe();
    unsafe { ffi::lk_cuda_stream_synchronize() };
    let origin = current_origin_pool();
    drain_origin_deferred(&origin);
    let drained: Vec<RawCudaPtr> = origin
        .pool
        .lock()
        .expect("pool")
        .drain()
        .flat_map(|(_, v)| v)
        .collect();
    if !drained.is_empty() {
        POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for p in drained {
        if !p.0.is_null() {
            unsafe { ffi::lk_cuda_free_on(origin.device_id, p.0) };
        }
    }
}

/// Ensure the thread-local buffer pool has at least `count + slack` FREE
/// buffers for every size class in `needed` before entering CUDA graph capture.
pub fn pool_top_up_for(needed: &HashMap<usize, usize>) -> Result<()> {
    let origin = current_origin_pool();
    drain_origin_deferred(&origin);
    let mut pool = origin.pool.lock().unwrap();
    for (&class, &count) in needed {
        if count == 0 {
            continue;
        }
        let slack = if class >= (512 << 10) { 1 } else { 4 };
        let need = count + slack;
        let entry = pool.entry(class).or_default();
        let missing = need.saturating_sub(entry.len());
        for _ in 0..missing {
            let bytes = class * 4;
            let ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            if ptr.is_null() {
                return Err(EngineError::Backend(format!(
                    "cuda: pool top-up failed for {bytes} bytes"
                )));
            }
            entry.push(RawCudaPtr(ptr));
        }
    }
    Ok(())
}

/// Buffers above this many floats (8 MiB) are allocated exactly and never
/// pooled: retaining 16 MiB prefill buffers wastes hundreds of MiB during decode.
pub(crate) const POOL_MAX_FLOATS: usize = 2 << 20;

pub(crate) fn size_class(len: usize) -> usize {
    len.max(256).next_power_of_two()
}

/// Small uploads go through a 4-segment event-fenced pinned ring (`4 x 8 MiB = 32 MiB`)
/// copied asynchronously on the work stream without draining `g_stream` on wrap.
pub(crate) const UPLOAD_ASYNC_MAX: usize = 1 << 20;
pub(crate) const UPLOAD_ASYNC_DIRECT_MAX: usize = 2 << 20;
const UPLOAD_ARENA_SEGS: usize = 4;
const UPLOAD_ARENA_SEG_BYTES: usize = 8 << 20;
pub(crate) const UPLOAD_ARENA_BYTES: usize = UPLOAD_ARENA_SEGS * UPLOAD_ARENA_SEG_BYTES;

pub(crate) fn bytemuck_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub(crate) struct UploadArena {
    pub(crate) ptr: *mut c_void,
    pub(crate) seg: usize,
    pub(crate) seg_used: usize,
    pub(crate) seg_events: [*mut c_void; UPLOAD_ARENA_SEGS],
    pub(crate) seg_pending: [bool; UPLOAD_ARENA_SEGS],
}
unsafe impl Send for UploadArena {}
unsafe impl Sync for UploadArena {}

impl UploadArena {
    pub(crate) fn reset_after_sync(&mut self) {
        self.seg = 0;
        self.seg_used = 0;
        self.seg_pending = [false; UPLOAD_ARENA_SEGS];
    }
}

pub(crate) static UPLOAD_ARENA: Mutex<Option<UploadArena>> = Mutex::new(None);

/// Stage `byte_len` bytes (`<= UPLOAD_ASYNC_DIRECT_MAX`) directly into the
/// pinned upload arena via `fill` and DMA asynchronously into a new `DeviceBuffer`.
pub(crate) fn upload_async_with(
    byte_len: usize,
    floats: usize,
    fill: impl FnOnce(&mut [u8]),
) -> Result<DeviceBuffer> {
    if byte_len == 0 {
        return DeviceBuffer::alloc(floats);
    }
    if IS_CAPTURING.load(std::sync::atomic::Ordering::Acquire) != 0 {
        // Bypass the reusable ring buffer during graph capture so captured H2D
        // nodes reference a dedicated PinnedHostBuf pinned for the graph's life.
        let mut pinned = PinnedHostBuf::new();
        let bytes_ptr = pinned.ensure_bytes(byte_len)?;
        let dst = unsafe { std::slice::from_raw_parts_mut(bytes_ptr, byte_len) };
        fill(dst);
        let b = DeviceBuffer::alloc(floats)?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_async(
                    b.as_mut_ptr() as *mut c_void,
                    bytes_ptr as *const c_void,
                    byte_len,
                    1,
                )
            },
            "upload capture async",
        )?;
        let orphan = CAPTURE_PINNED.with(|c| {
            let mut g = c.lock().unwrap();
            if let Some(v) = g.as_mut() {
                v.push(pinned);
                None
            } else {
                Some(pinned)
            }
        });
        drop(orphan);
        return Ok(b);
    }
    if byte_len > UPLOAD_ARENA_SEG_BYTES {
        let mut host = vec![0u8; byte_len];
        fill(&mut host);
        let b = DeviceBuffer::alloc(floats)?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    b.as_mut_ptr() as *mut c_void,
                    host.as_ptr() as *const c_void,
                    byte_len,
                )
            },
            "upload large fallback",
        )?;
        return Ok(b);
    }
    let mut guard = UPLOAD_ARENA.lock().expect("upload arena");
    if guard.is_none() {
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ffi::lk_cuda_pinned_alloc(&mut p, UPLOAD_ARENA_BYTES) },
            "upload pinned",
        )?;
        *guard = Some(UploadArena {
            ptr: p,
            seg: 0,
            seg_used: 0,
            seg_events: [std::ptr::null_mut(); UPLOAD_ARENA_SEGS],
            seg_pending: [false; UPLOAD_ARENA_SEGS],
        });
    }
    let arena = guard.as_mut().unwrap();
    if arena.seg_used + byte_len > UPLOAD_ARENA_SEG_BYTES {
        let cur = arena.seg;
        if arena.seg_events[cur].is_null() {
            let mut ev: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { ffi::lk_cuda_event_create_notiming(&mut ev) },
                "upload event create",
            )?;
            arena.seg_events[cur] = ev;
        }
        check(
            unsafe { ffi::lk_cuda_event_record_main(arena.seg_events[cur]) },
            "upload event record",
        )?;
        arena.seg_pending[cur] = true;

        let next = (cur + 1) & (UPLOAD_ARENA_SEGS - 1);
        arena.seg = next;
        arena.seg_used = 0;
        if arena.seg_pending[next] {
            let ev = arena.seg_events[next];
            let q = unsafe { ffi::lk_cuda_event_query(ev) };
            if q == 0 {
                flush_pending_cpu_moe();
                check(
                    unsafe { ffi::lk_cuda_event_sync(ev) },
                    "upload arena seg sync",
                )?;
            } else if q < 0 {
                check(q, "upload arena seg query")?;
            }
            arena.seg_pending[next] = false;
        }
    }
    let at = arena.seg * UPLOAD_ARENA_SEG_BYTES + arena.seg_used;
    let dst = unsafe { std::slice::from_raw_parts_mut((arena.ptr as *mut u8).add(at), byte_len) };
    fill(dst);
    arena.seg_used = (arena.seg_used + byte_len + 15) & !15;
    let b = DeviceBuffer::alloc(floats)?;
    check(
        unsafe {
            ffi::lk_cuda_memcpy_async(
                b.as_mut_ptr() as *mut c_void,
                (arena.ptr as *const u8).add(at) as *const c_void,
                byte_len,
                1,
            )
        },
        "upload async",
    )?;
    Ok(b)
}

pub(crate) fn upload_async(data: &[u8], floats: usize) -> Result<DeviceBuffer> {
    upload_async_with(data.len(), floats, |dst| dst.copy_from_slice(data))
}

impl DeviceBuffer {
    /// `len` zeroed floats.
    pub(crate) fn zeroed(len: usize) -> Result<Self> {
        let b = Self::alloc(len)?;
        check(
            unsafe { ffi::lk_fill(b.as_mut_ptr(), 0.0, len as i32) },
            "fill",
        )?;
        Ok(b)
    }

    /// Exact non-pooled device allocation (`class = 0`, freed directly on drop,
    /// never rounded up to a power-of-two size class or counted in `pool_high_water`).
    pub(crate) fn alloc_exact_bytes(bytes: usize) -> Result<Self> {
        let origin = current_origin_pool();
        let dev = origin.device_id;
        drain_origin_deferred(&origin);
        let alloc_bytes = bytes.max(4);
        let mut ptr = unsafe { ffi::lk_cuda_malloc(alloc_bytes) };
        if ptr.is_null() {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            if let Ok(mut g) = UPLOAD_ARENA.lock() {
                if let Some(a) = g.as_mut() {
                    a.reset_after_sync();
                }
            }
            let drained: Vec<RawCudaPtr> = origin
                .pool
                .lock()
                .expect("pool")
                .drain()
                .flat_map(|(_, v)| v)
                .collect();
            if !drained.is_empty() {
                POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            for p in drained {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(dev, p.0) };
                }
            }
            drain_sparse_sel_pool();
            unsafe { ffi::lk_cuda_mempool_trim() };
            ptr = unsafe { ffi::lk_cuda_malloc(alloc_bytes) };
        }
        if ptr.is_null() {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(dev, &mut free, &mut total);
            }
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {alloc_bytes} bytes (free {free} of {total})"
            )));
        }
        Ok(Self {
            ptr,
            len: alloc_bytes.div_ceil(4),
            class: 0,
            device_id: dev,
            async_alloc: false,
            sparse_sel: false,
            owner: None,
            origin: Some(origin),
        })
    }

    pub(crate) fn zeroed_exact_floats(floats: usize) -> Result<Self> {
        let bytes = floats.max(1) * 4;
        let b = Self::alloc_exact_bytes(bytes)?;
        check(
            unsafe { ffi::lk_cuda_memset(b.as_mut_ptr() as *mut c_void, 0, bytes) },
            "memset exact",
        )?;
        Ok(b)
    }

    /// Isolated cross-step small allocation for `CudaSparseSel`:
    /// safe to retain across steps and drop from any thread without polluting
    /// the thread-local pool or pinning `cudaMallocAsync` prefill super-slabs.
    pub(crate) fn alloc_sparse_sel(floats: usize) -> Result<Self> {
        let dev = current_device_id();
        let len = floats.max(1);
        let class = size_class(len);
        const MAX_POOLED_FLOATS: usize = 65536; // 256 KiB cap (covers up to 32 rows x 2048 cells)
        if class <= MAX_POOLED_FLOATS {
            if let Some(raw) = sparse_sel_pool()
                .lock()
                .expect("sparse_sel_pool")
                .get_mut(&(dev, class))
                .and_then(Vec::pop)
            {
                return Ok(Self {
                    ptr: raw.0,
                    len,
                    class,
                    device_id: dev,
                    async_alloc: false,
                    sparse_sel: true,
                    owner: None,
                    origin: None,
                });
            }
            let bytes = class * 4;
            let mut ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            if ptr.is_null() {
                unsafe { ffi::lk_cuda_mempool_trim() };
                ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            }
            if ptr.is_null() {
                return Err(EngineError::Backend(format!(
                    "cuda: failed to allocate sparse_sel {bytes} bytes"
                )));
            }
            return Ok(Self {
                ptr,
                len,
                class,
                device_id: dev,
                async_alloc: false,
                sparse_sel: true,
                owner: None,
                origin: None,
            });
        }
        Self::alloc_exact_bytes(len * 4)
    }

    /// Take `len` floats from the pool (or the device); the buffer returns
    /// to the pool on drop.
    pub(crate) fn alloc(len: usize) -> Result<Self> {
        let origin = current_origin_pool();
        let dev = origin.device_id;
        drain_origin_deferred(&origin);
        let class = if len > POOL_MAX_FLOATS {
            len
        } else {
            size_class(len)
        };
        if len <= POOL_MAX_FLOATS {
            {
                let mut live = origin.live.lock().expect("live");
                let l = live.entry(class).or_insert(0);
                *l += 1;
                let mut hw = origin.high.lock().expect("high water");
                let h = hw.entry(class).or_insert(0);
                *h = (*h).max(*l);
            }
            let popped = origin
                .pool
                .lock()
                .expect("pool")
                .get_mut(&class)
                .and_then(Vec::pop);
            if let Some(raw) = popped {
                CAPTURE_USED.with(|c| {
                    if let Some(set) = c.lock().unwrap().as_mut() {
                        set.insert(raw.0 as usize);
                    }
                });
                return Ok(Self {
                    ptr: raw.0,
                    len,
                    class,
                    device_id: dev,
                    async_alloc: false,
                    sparse_sel: false,
                    owner: None,
                    origin: Some(origin),
                });
            }
        }
        let bytes = class * 4;
        let large_temp = len > POOL_MAX_FLOATS;
        let mut async_alloc = false;
        let mut ptr = if large_temp {
            let p = unsafe { ffi::lk_cuda_malloc_async(bytes) };
            if !p.is_null() {
                async_alloc = true;
                p
            } else {
                unsafe { ffi::lk_cuda_malloc(bytes) }
            }
        } else {
            unsafe { ffi::lk_cuda_malloc(bytes) }
        };
        if ptr.is_null() {
            // Reclaim idle cached scratch buffers from the thread-local pool, upload arena,
            // and stream-ordered CUDA mempool.
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            if let Ok(mut g) = UPLOAD_ARENA.lock() {
                if let Some(a) = g.as_mut() {
                    a.reset_after_sync();
                }
            }
            let drained: Vec<RawCudaPtr> = origin
                .pool
                .lock()
                .expect("pool")
                .drain()
                .flat_map(|(_, v)| v)
                .collect();
            if !drained.is_empty() {
                POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            for p in drained {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(dev, p.0) };
                }
            }
            drain_sparse_sel_pool();
            unsafe { ffi::lk_cuda_mempool_trim() };
            ptr = if large_temp {
                let p = unsafe { ffi::lk_cuda_malloc_async(bytes) };
                if !p.is_null() {
                    async_alloc = true;
                    p
                } else {
                    async_alloc = false;
                    unsafe { ffi::lk_cuda_malloc(bytes) }
                }
            } else {
                unsafe { ffi::lk_cuda_malloc(bytes) }
            };
        }
        if ptr.is_null() {
            if len <= POOL_MAX_FLOATS {
                if let Ok(mut live) = origin.live.lock() {
                    if let Some(c) = live.get_mut(&class) {
                        *c = c.saturating_sub(1);
                    }
                }
            }
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(dev, &mut free, &mut total);
            }
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {bytes} bytes (free {free} of {total})"
            )));
        }
        if len <= POOL_MAX_FLOATS {
            CAPTURE_USED.with(|c| {
                if let Some(set) = c.lock().unwrap().as_mut() {
                    set.insert(ptr as usize);
                }
            });
        }
        Ok(Self {
            ptr,
            len,
            class,
            device_id: dev,
            async_alloc,
            sparse_sel: false,
            owner: None,
            origin: Some(origin),
        })
    }

    /// A view of `len` floats starting `offset_bytes` into this buffer; the
    /// view shares the allocation and must not outlive it (it keeps it alive).
    pub(crate) fn view(self: &Arc<Self>, offset_bytes: usize, len: usize) -> Self {
        Self {
            ptr: unsafe { (self.ptr as *mut u8).add(offset_bytes) } as *mut c_void,
            len,
            class: 0,
            device_id: self.device_id,
            async_alloc: false,
            sparse_sel: false,
            owner: Some(Arc::clone(self)),
            origin: None,
        }
    }

    pub fn as_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    pub fn as_mut_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    /// Upload f32 values.
    pub(crate) fn from_slice(data: &[f32]) -> Result<Self> {
        if data.len() * 4 <= UPLOAD_ASYNC_MAX {
            return upload_async(bytemuck_bytes(data), data.len());
        }
        let b = Self::alloc(data.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len() * 4) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// Download the raw bytes (packed weights).
    pub(crate) fn to_vec_bytes(&self) -> Result<Vec<u8>> {
        flush_pending_cpu_moe();
        let mut out = vec![0u8; self.len * 4];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, out.len())
            },
            "memcpy d2h bytes",
        )?;
        Ok(out)
    }

    /// Upload i32 values.
    pub(crate) fn from_slice_bytemuck(v: &[i32]) -> Result<Self> {
        if v.len() * 4 <= UPLOAD_ASYNC_MAX {
            return upload_async(bytemuck_bytes(v), v.len());
        }
        let b = Self::alloc(v.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, v.as_ptr() as *const _, v.len() * 4) },
            "memcpy h2d i32",
        )?;
        Ok(b)
    }

    /// Upload raw bytes (packed weights); `len` is the byte count here.
    pub(crate) fn from_bytes(data: &[u8]) -> Result<Self> {
        // 8 bytes of slack: the GEMV's unaligned 4-byte reads of the last
        // Q8_0 block may touch up to 2 bytes past the last row
        if data.len() <= UPLOAD_ASYNC_MAX {
            return upload_async(data, data.len().div_ceil(4) + 2);
        }
        let b = Self::alloc(data.len().div_ceil(4) + 2)?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// `n` zeroed 64-bit words (stream-ordered on `g_stream`, never stalls `g_copy_stream`).
    pub(crate) fn zeroed_u64(n: usize) -> Result<Self> {
        let b = Self::alloc(n * 2)?;
        check(
            unsafe { ffi::lk_cuda_memset_async(b.as_mut_ptr() as *mut c_void, 0, n * 8) },
            "memset async",
        )?;
        Ok(b)
    }

    pub(crate) fn to_vec_u64(&self, len: usize) -> Result<Vec<u64>> {
        flush_pending_cpu_moe();
        let mut out = vec![0u64; len];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, len * 8)
            },
            "memcpy d2h u64",
        )?;
        Ok(out)
    }

    pub(crate) fn to_vec(&self, len: usize) -> Result<Vec<f32>> {
        flush_pending_cpu_moe();
        let mut out = vec![0f32; len];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, len * 4)
            },
            "memcpy d2h",
        )?;
        Ok(out)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.owner.is_some() {
            return;
        }
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        let capturing = IS_CAPTURING.load(std::sync::atomic::Ordering::Acquire) > 0;
        if self.sparse_sel {
            let key = (self.device_id, self.class);
            let mut pool = sparse_sel_pool().lock().expect("sparse_sel_pool");
            let entry = pool.entry(key).or_default();
            if capturing || entry.len() < 128 {
                entry.push(RawCudaPtr(ptr));
                return;
            }
            drop(pool);
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
            return;
        }
        if self.async_alloc {
            if capturing {
                let target = self
                    .origin
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(current_origin_pool);
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), true));
                    return;
                };
            }
            if let Some(ref origin) = self.origin {
                if std::thread::current().id() != origin.owner_tid {
                    if let Ok(mut def) = origin.deferred_free.lock() {
                        def.push((RawCudaPtr(ptr), true));
                        return;
                    }
                }
            }
            unsafe { ffi::lk_cuda_free_async(ptr) };
            return;
        }
        let class = self.class;
        if class == 0 || class > POOL_MAX_FLOATS {
            if capturing {
                let target = self
                    .origin
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(current_origin_pool);
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                };
            }
            if let Some(ref origin) = self.origin {
                if std::thread::current().id() != origin.owner_tid {
                    if let Ok(mut def) = origin.deferred_free.lock() {
                        def.push((RawCudaPtr(ptr), false));
                        return;
                    }
                }
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
            return;
        }
        if let Some(ref origin) = self.origin {
            if let Ok(mut live) = origin.live.lock() {
                if let Some(c) = live.get_mut(&class) {
                    *c = c.saturating_sub(1);
                }
            }
            let cap = ((64usize << 20) / (class * 4)).clamp(4, 4096);
            if let Ok(mut pool) = origin.pool.lock() {
                let entry = pool.entry(class).or_default();
                if capturing || entry.len() < cap {
                    entry.push(RawCudaPtr(ptr));
                    return;
                }
            }
            if capturing || std::thread::current().id() != origin.owner_tid {
                if let Ok(mut def) = origin.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                }
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(origin.device_id, ptr) };
        } else {
            if capturing {
                let target = current_origin_pool();
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                };
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
        }
    }
}

/// Sub-allocator for permanent model weights: packs small/medium tensors into
/// 64 MiB aligned device chunks using first-fit across open chunks so neither
/// power-of-two `size_class` rounding, CUDA's 2 MiB VMM page granularity, nor
/// chunk-tail fragmentation wastes VRAM.
#[derive(Default)]
pub(crate) struct WeightArena {
    pub(crate) chunks: Vec<(Arc<DeviceBuffer>, usize, usize)>, // (chunk, used_bytes, cap_bytes)
}

impl WeightArena {
    pub(crate) const CHUNK_BYTES: usize = 64 << 20;
    pub(crate) const SUBALLOC_MAX: usize = 32 << 20;

    pub(crate) fn upload_bytes(&mut self, data: &[u8], slack_bytes: usize) -> Result<DeviceBuffer> {
        let total = data.len() + slack_bytes;
        let need = (total + 255) & !255;
        if need > Self::SUBALLOC_MAX {
            let b = DeviceBuffer::alloc_exact_bytes(total)?;
            check(
                unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
                "weight h2d",
            )?;
            return Ok(b);
        }
        let idx = if let Some(i) = self
            .chunks
            .iter()
            .position(|(_, used, cap)| *used + need <= *cap)
        {
            i
        } else {
            let chunk = Arc::new(DeviceBuffer::alloc_exact_bytes(Self::CHUNK_BYTES)?);
            self.chunks.push((chunk, 0, Self::CHUNK_BYTES));
            self.chunks.len() - 1
        };
        let (chunk, used, _) = &mut self.chunks[idx];
        let off = *used;
        *used += need;
        let view = chunk.view(off, total.div_ceil(4));
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(view.ptr, data.as_ptr() as *const _, data.len()) },
            "weight arena h2d",
        )?;
        Ok(view)
    }

    pub(crate) fn upload_f32(&mut self, data: &[f32]) -> Result<DeviceBuffer> {
        self.upload_bytes(bytemuck_bytes(data), 0)
    }
}

/// Round-robin local slots that stage peer-resident experts for the kernels.
#[allow(dead_code)]
pub(crate) struct PeerScratch {
    pub(crate) buf: DeviceBuffer,
    pub(crate) slot_bytes: usize,
    pub(crate) slots: usize,
    pub(crate) next: usize,
}

/// Slots on a second GPU, read by the work GPU's kernels over P2P (measured
/// ~59 GB/s vs ~6 GB/s for pinned-host reads, ~160 GB/s local).
pub(crate) struct PeerSlots {
    pub(crate) ptr: *mut c_void,
    pub(crate) device: i32,
    pub(crate) slots: usize,
}
unsafe impl Send for PeerSlots {}
unsafe impl Sync for PeerSlots {}
impl Drop for PeerSlots {
    fn drop(&mut self) {
        unsafe { ffi::lk_cuda_free_on(self.device, self.ptr) };
    }
}

/// Reusable page-locked host buffer (`cudaHostAlloc`) for fast D2H/H2D transfers.
pub(crate) struct PinnedHostBuf {
    pub(crate) ptr: *mut u8,
    pub(crate) cap: usize,
}
unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub(crate) fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    pub(crate) fn cap(&self) -> usize {
        self.cap
    }

    pub(crate) fn ensure_bytes(&mut self, bytes: usize) -> Result<*mut u8> {
        if bytes <= self.cap && !self.ptr.is_null() {
            return Ok(self.ptr);
        }
        if !self.ptr.is_null() {
            flush_pending_cpu_moe();
            let _ = unsafe { ffi::lk_peer_sync_all() };
            let _ = unsafe { ffi::lk_cuda_stream_synchronize() };
            unsafe { ffi::lk_cuda_pinned_free(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
        let alloc_bytes = bytes.next_power_of_two().max(65536);
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ffi::lk_cuda_pinned_alloc(&mut p, alloc_bytes) },
            "pinned host alloc",
        )?;
        self.ptr = p as *mut u8;
        self.cap = alloc_bytes;
        Ok(self.ptr)
    }

    pub(crate) fn as_f32_slice_mut(&mut self, len: usize) -> Result<&mut [f32]> {
        let p = self.ensure_bytes(len * 4)? as *mut f32;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }

    pub(crate) fn as_u16_slice_mut(&mut self, len: usize) -> Result<&mut [u16]> {
        let p = self.ensure_bytes(len * 2)? as *mut u16;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }

    pub(crate) fn as_u32_slice_mut(&mut self, len: usize) -> Result<&mut [u32]> {
        let p = self.ensure_bytes(len * 4)? as *mut u32;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            flush_pending_cpu_moe();
            let _ = unsafe { ffi::lk_cuda_stream_synchronize() };
            unsafe { ffi::lk_cuda_pinned_free(self.ptr as *mut c_void) };
        }
    }
}

/// Zero-copy device-mapped host Q8_0 embedding table (`cudaHostRegisterMapped`),
/// keeping the backing `CudaWeight` alive until after `cudaHostUnregister` in `Drop`.
pub(crate) struct MappedHostSlice {
    pub(crate) page_ptr: *mut c_void,
    pub(crate) dev_ptr: *const u8,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) _keepalive: Arc<CudaWeight>,
}

unsafe impl Send for MappedHostSlice {}
unsafe impl Sync for MappedHostSlice {}

impl Drop for MappedHostSlice {
    fn drop(&mut self) {
        if !self.page_ptr.is_null() {
            flush_pending_cpu_moe();
            unsafe {
                let _ = ffi::lk_cuda_stream_synchronize();
                let _ = ffi::lk_cuda_host_unregister(self.page_ptr);
            }
        }
    }
}

// Re-exported so `verify` can build the backend through the feature flag.
pub fn device_buffer_len(t: &TensorHandle) -> Option<usize> {
    t.payload::<Arc<DeviceBuffer>>().map(|b| b.len)
}
