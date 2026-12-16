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
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

use crate::{check, ffi, DeviceBuffer, EngineError, Result};

/// Pinned host memory owned by a site.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

fn write_padded_i32(pinned: &PinnedBuffer, v: &[i32], capacity: usize) {
    let n = v.len().min(capacity);
    let dst = unsafe { std::slice::from_raw_parts_mut(pinned.ptr as *mut i32, capacity) };
    dst[..n].copy_from_slice(&v[..n]);
    dst[n..].fill(0);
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

/// Idle-mode staging: one pinned arena shared by every small upload, copied
/// asynchronously on the work stream. A synchronous pageable `cudaMemcpy`
/// would drain the whole pipeline on every call (the work stream is blocking
/// w.r.t. the legacy stream), which serialized decode into ~200 stalls per
/// token. The arena is recycled only after a stream sync, so a staged slice
/// stays valid until its copy ran. Identical bytes (the attention metadata is
/// the same for every layer of a step) upload once and are served from a
/// verified content cache.
const ARENA_BYTES: usize = 16 << 20;
const CACHE_ENTRY_MAX_BYTES: usize = 4 << 10;
const CACHE_MAX_BYTES: usize = 256 << 10;
const CACHE_MAX_ENTRIES: usize = 512;

#[derive(Default)]
struct Arena {
    pinned: Option<PinnedBuffer>,
    used: usize,
    /// Buffers handed out since the last recycle (keep-alive for the copies).
    live: Vec<std::sync::Arc<DeviceBuffer>>,
    /// Verified content cache: hash -> (bytes, device buffer).
    cache: HashMap<u64, (Vec<u8>, std::sync::Arc<DeviceBuffer>)>,
    cache_bytes: usize,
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
pub struct GraphState {
    pub mode: AtomicU8,
    /// Recorded graphs keyed by the state owner (request id).
    graphs: Mutex<HashMap<u64, Graph>>,
    /// Sites of the graph being recorded or replayed.
    sites: Mutex<Vec<Site>>,
    /// Next site index for the step in progress.
    site_idx: AtomicU8,
    /// The request whose state the current step touches.
    owner: Mutex<u64>,
    /// Single-token steps seen since the last capture (the first warms the pool).
    warmups: AtomicU8,
    /// Op outputs of the recorded step (index order = call order).
    outputs: Mutex<Vec<engine_core::TensorHandle>>,
    /// Next output index for the replay in progress.
    out_idx: std::sync::atomic::AtomicUsize,
    /// Idle-mode pinned staging arena.
    arena: Mutex<Arena>,
}

impl GraphState {
    pub fn new() -> Self {
        Self {
            mode: AtomicU8::new(0),
            graphs: Mutex::new(HashMap::new()),
            sites: Mutex::new(Vec::new()),
            site_idx: AtomicU8::new(0),
            owner: Mutex::new(0),
            warmups: AtomicU8::new(0),
            outputs: Mutex::new(Vec::new()),
            out_idx: std::sync::atomic::AtomicUsize::new(0),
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

    /// A single-token forward starts: capture on the second one (the first
    /// warms the buffer pool so no allocation happens under capture), then
    /// replay. Returns the mode for this step.
    pub fn step_begin(&self, owner: u64, disabled: bool) -> Result<Mode> {
        *self.owner.lock().unwrap() = owner;
        if disabled {
            self.set_mode(Mode::Idle);
            return Ok(Mode::Idle);
        }
        if self.graphs.lock().unwrap().contains_key(&owner) {
            self.site_idx.store(0, Ordering::Relaxed);
            self.out_idx.store(0, Ordering::Relaxed);
            self.set_mode(Mode::Replaying);
            return Ok(Mode::Replaying);
        }
        if self.warmups.fetch_add(1, Ordering::Relaxed) == 0 {
            // warm-up: allocate every site and output buffer now, because
            // neither pinned nor device memory may be allocated under capture
            self.sites.lock().unwrap().clear();
            self.site_idx.store(0, Ordering::Relaxed);
            self.set_mode(Mode::Warming);
            return Ok(Mode::Warming);
        }
        // the warm-up pass created the sites; keep them
        self.outputs.lock().unwrap().clear();
        self.site_idx.store(0, Ordering::Relaxed);
        self.out_idx.store(0, Ordering::Relaxed);
        // no allocation may happen under capture: fill the pool first
        crate::pool_top_up()?;
        check(
            unsafe { ffi::lk_cuda_stream_begin_capture() },
            "begin_capture",
        )?;
        self.set_mode(Mode::Capturing);
        Ok(Mode::Capturing)
    }

    /// Make `src` (host bytes) available to the kernels as a device buffer of
    /// `len` floats. Under capture the copy is recorded; under replay only
    /// the pinned staging is refreshed.
    /// Like `host_input` but the device buffer always holds `capacity` values
    /// (zero padded), so a growing host slice (block tables) maps to one site.
    pub fn host_input_padded_i32(&self, v: &[i32], capacity: usize) -> Result<DeviceBuffer> {
        let idx = self.site_idx.fetch_add(1, Ordering::Relaxed) as usize;
        let mut sites = self.sites.lock().unwrap();
        let bytes = capacity * 4;
        match self.mode() {
            Mode::Warming => {
                let pinned = PinnedBuffer::alloc(bytes)?;
                write_padded_i32(&pinned, v, capacity);
                let device = std::sync::Arc::new(DeviceBuffer::alloc(capacity)?);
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
                Ok(sites[idx].device.view(0, capacity))
            }
            Mode::Capturing | Mode::Replaying => {
                if v.len() > capacity {
                    return Err(EngineError::Backend(format!(
                        "graph site {idx}: {} block-table entries exceed padded capacity {capacity}",
                        v.len()
                    )));
                }
                let site = sites
                    .get(idx)
                    .ok_or_else(|| EngineError::Backend(format!("graph site {idx} missing")))?;
                write_padded_i32(&site.pinned, v, capacity);
                if self.mode() == Mode::Capturing {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_async(
                                site.device.as_mut_ptr() as *mut c_void,
                                site.pinned.as_ptr(),
                                bytes,
                                1,
                            )
                        },
                        "h2d async",
                    )?;
                }
                Ok(site.device.view(0, capacity))
            }
            Mode::Idle => {
                let cap = capacity.max(v.len());
                let mut padded = vec![0i32; cap];
                padded[..v.len()].copy_from_slice(v);
                let bytes =
                    unsafe { std::slice::from_raw_parts(padded.as_ptr() as *const u8, cap * 4) };
                self.arena_input(bytes, cap)
            }
        }
    }

    pub fn host_input(&self, src: &[u8], len: usize) -> Result<DeviceBuffer> {
        let idx = self.site_idx.fetch_add(1, Ordering::Relaxed) as usize;
        let mut sites = self.sites.lock().unwrap();
        match self.mode() {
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
            Mode::Idle => self.arena_input(src, len),
        }
    }

    /// Idle-mode upload through the pinned arena (asynchronous, stream-ordered).
    fn arena_input(&self, src: &[u8], len: usize) -> Result<DeviceBuffer> {
        if src.len() > ARENA_BYTES {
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
        let cap = arena.pinned.as_ref().unwrap().bytes;
        if arena.used + src.len() > cap {
            // Every queued copy ran before the staging memory is recycled.
            check(unsafe { ffi::lk_cuda_stream_synchronize() }, "arena sync")?;
            arena.used = 0;
            arena.live.clear();
            arena.cache.clear();
            arena.cache_bytes = 0;
        } else if cacheable
            && (arena.cache.len() >= CACHE_MAX_ENTRIES
                || arena.cache_bytes + src.len() > CACHE_MAX_BYTES)
        {
            // Evict metadata cache entries without stalling the GPU stream:
            // `arena.live` still keeps the underlying DeviceBuffers alive until
            // the 16 MiB staging arena itself wraps.
            arena.cache.clear();
            arena.cache_bytes = 0;
        }
        let at = arena.used;
        arena.pinned.as_ref().unwrap().write_at(src, at);
        arena.used = (at + src.len() + 15) & !15;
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
        if cacheable {
            arena.cache_bytes += src.len();
            arena
                .cache
                .insert(h, (src.to_vec(), std::sync::Arc::clone(&device)));
        }
        arena.live.push(device);
        Ok(out)
    }

    /// Record an op output while capturing.
    pub fn record_output(&self, t: &engine_core::TensorHandle) {
        self.outputs.lock().unwrap().push(t.clone());
    }

    /// The next `n` recorded outputs without consuming them (replay only).
    pub fn peek_outputs(&self, n: usize) -> Option<Vec<engine_core::TensorHandle>> {
        if self.mode() != Mode::Replaying {
            return None;
        }
        let i = self.out_idx.load(Ordering::Relaxed);
        let outs = self.outputs.lock().unwrap();
        (i + n <= outs.len()).then(|| outs[i..i + n].to_vec())
    }

    /// Next recorded output while replaying.
    pub fn next_output(&self) -> Option<engine_core::TensorHandle> {
        if self.mode() != Mode::Replaying {
            return None;
        }
        let i = self.out_idx.fetch_add(1, Ordering::Relaxed);
        self.outputs.lock().unwrap().get(i).cloned()
    }

    /// The step produced its logits: finish the recording (first time) or
    /// replay the graph, then wait for the result.
    pub fn step_end(&self) -> Result<()> {
        match self.mode() {
            Mode::Warming => {
                // release the recorded outputs back into the pool
                self.outputs.lock().unwrap().clear();
                self.set_mode(Mode::Idle);
                Ok(())
            }
            Mode::Idle => Ok(()),
            Mode::Replaying => {
                let owner = *self.owner.lock().unwrap();
                let g = self.graphs.lock().unwrap();
                let graph = g
                    .get(&owner)
                    .ok_or_else(|| EngineError::Backend("graph vanished".into()))?;
                check(
                    unsafe { ffi::lk_cuda_graph_launch(graph.exec) },
                    "graph_launch",
                )?;
                Ok(())
            }
            Mode::Capturing => {
                let mut graph: *mut c_void = std::ptr::null_mut();
                check(
                    unsafe { ffi::lk_cuda_stream_end_capture(&mut graph) },
                    "end_capture",
                )?;
                let mut exec: *mut c_void = std::ptr::null_mut();
                check(
                    unsafe { ffi::lk_cuda_graph_instantiate(graph, &mut exec) },
                    "graph_instantiate",
                )?;
                let owner = *self.owner.lock().unwrap();
                check(unsafe { ffi::lk_cuda_graph_launch(exec) }, "graph_launch")?;
                self.graphs
                    .lock()
                    .unwrap()
                    .insert(owner, Graph { exec, graph });
                self.set_mode(Mode::Idle);
                Ok(())
            }
        }
    }

    /// Drop the graph of a finished request (its state buffers are gone).
    pub fn forget(&self, owner: u64) {
        self.graphs.lock().unwrap().remove(&owner);
    }

    pub fn disable(&self) {
        self.set_mode(Mode::Idle);
    }
}
