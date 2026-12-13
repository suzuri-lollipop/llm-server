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
                let device = DeviceBuffer::alloc(capacity)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_h2d(
                            device.as_mut_ptr() as *mut c_void,
                            v.as_ptr() as *const c_void,
                            v.len() * 4,
                        )
                    },
                    "h2d",
                )?;
                Ok(device)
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
            Mode::Idle => {
                // eager path: plain synchronous upload
                let device = DeviceBuffer::alloc(len)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_h2d(
                            device.as_mut_ptr() as *mut c_void,
                            src.as_ptr() as *const c_void,
                            src.len(),
                        )
                    },
                    "h2d",
                )?;
                Ok(device)
            }
        }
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
