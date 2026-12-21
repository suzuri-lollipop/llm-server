//! Progressive and synchronous host memory pinning (`cudaHostRegister`) with
//! lock-free chunk-range lookup (`PinFast`) and `>= 16 GiB` `MemAvailable` guard.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{EngineError, Result};

use crate::{ffi, host_cache, CudaBackend};

pub(crate) struct PinFast {
    base: usize,
    len: usize,
    chunk_len: Arc<Vec<std::sync::atomic::AtomicUsize>>,
}

pub(crate) struct BgPinState {
    stop: Arc<std::sync::atomic::AtomicBool>,
    registered_chunks: Arc<Mutex<Vec<usize>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for BgPinState {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let chunks = self.registered_chunks.lock().expect("bg_pin chunks");
        for &addr in chunks.iter() {
            let _ = unsafe { ffi::lk_cuda_host_unregister(addr as *mut c_void) };
        }
    }
}

impl CudaBackend {
    pub(crate) fn retire_pin_fast(&self) {
        self.host_locked
            .store(false, std::sync::atomic::Ordering::Release);
        let old = self
            .pin_fast
            .swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
        if !old.is_null() {
            self.retired_pin_fast
                .lock()
                .expect("retired_pin_fast")
                .push(old as usize);
        }
    }

    pub fn pinned_host_bytes(&self) -> usize {
        let pf = self.pin_fast.load(std::sync::atomic::Ordering::Acquire);
        if pf.is_null() {
            return 0;
        }
        let pf_ref = unsafe { &*pf };
        pf_ref
            .chunk_len
            .iter()
            .map(|c| c.load(std::sync::atomic::Ordering::Acquire))
            .sum()
    }

    /// Progressively page-lock `[ptr .. ptr + len)` in 256 MiB chunks on a background
    /// thread while preserving `>= 16 GiB` `MemAvailable`.
    pub fn register_host_memory_async_with_plan(
        &self,
        ptr: *const u8,
        len: usize,
        chunk_used: Option<Vec<usize>>,
    ) -> Result<()> {
        if len == 0 || ptr.is_null() {
            return Ok(());
        }
        let mut guard = self.bg_pin.lock().expect("bg_pin");
        self.retire_pin_fast();
        *guard = None;
        let base = ptr as usize;
        let n_chunks = len.div_ceil(host_cache::PIN_CHUNK);
        let chunk_len: Arc<Vec<std::sync::atomic::AtomicUsize>> = Arc::new(
            (0..n_chunks)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect(),
        );
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let registered_chunks = Arc::new(Mutex::new(Vec::<usize>::new()));
        let cl_bg = Arc::clone(&chunk_len);
        let stop_bg = Arc::clone(&stop);
        let chunks_bg = Arc::clone(&registered_chunks);
        let dev = self.options.device;
        let raw_pf = Box::into_raw(Box::new(PinFast {
            base,
            len,
            chunk_len,
        }));
        self.pin_fast
            .store(raw_pf, std::sync::atomic::Ordering::Release);
        let handle = std::thread::Builder::new()
            .name("bg-pin-experts".into())
            .spawn(move || {
                let _ = unsafe { ffi::lk_cuda_set_device(dev) };
                let mut off = 0usize;
                let mut ci = 0usize;
                while off < len && !stop_bg.load(std::sync::atomic::Ordering::Acquire) {
                    if host_cache::mem_available_bytes() < (16 << 30) {
                        break;
                    }
                    let max_sz = (len - off).min(host_cache::PIN_CHUNK);
                    let sz = chunk_used
                        .as_ref()
                        .and_then(|u| u.get(ci).copied())
                        .map(|u| u.min(max_sz))
                        .unwrap_or(max_sz);
                    if sz > 0 {
                        let addr = base + off;
                        if unsafe { ffi::lk_cuda_host_register(addr as *mut c_void, sz) } != 0 {
                            break;
                        }
                        chunks_bg.lock().expect("bg_pin chunks").push(addr);
                        cl_bg[ci].store(sz, std::sync::atomic::Ordering::Release);
                    }
                    off += max_sz;
                    ci += 1;
                }
            })
            .ok();
        *guard = Some(BgPinState {
            stop,
            registered_chunks,
            handle,
        });
        Ok(())
    }

    /// Synchronously page-lock populated prefixes of `[ptr .. ptr + len)` in 256 MiB
    /// chunks across up to 16 worker threads so host experts DMA directly (`is_host == 2`)
    /// from both GPUs before serving begins without faulting untouched alignment gaps.
    /// Stops early if `MemAvailable` drops below `16 GiB` (zero-swap safety fuse).
    pub fn register_host_memory_sync(
        &self,
        ptr: *const u8,
        len: usize,
        chunk_used: Option<&[usize]>,
    ) -> Result<()> {
        if len == 0 || ptr.is_null() {
            return Ok(());
        }
        let n_chunks = len.div_ceil(host_cache::PIN_CHUNK);
        let mut guard = self.bg_pin.lock().expect("bg_pin");
        self.retire_pin_fast();
        *guard = None;
        let base = ptr as usize;
        let chunk_len: Arc<Vec<std::sync::atomic::AtomicUsize>> = Arc::new(
            (0..n_chunks)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect(),
        );
        let registered_chunks = Arc::new(Mutex::new(Vec::<usize>::with_capacity(n_chunks)));
        let dev = self.options.device;
        let nthr = 16usize.min(n_chunks);
        let first_err: Mutex<Option<i32>> = Mutex::new(None);
        let all_full = std::sync::atomic::AtomicBool::new(chunk_used.is_none());
        std::thread::scope(|s| {
            for t in 0..nthr {
                let clen = Arc::clone(&chunk_len);
                let rc_list = Arc::clone(&registered_chunks);
                let err_ref = &first_err;
                let all_full_ref = &all_full;
                s.spawn(move || {
                    let _ = unsafe { ffi::lk_cuda_set_device(dev) };
                    let mut done_by_thr = 0usize;
                    for ci in (t..n_chunks).step_by(nthr) {
                        if (done_by_thr & 3) == 0 && host_cache::mem_available_bytes() < (16 << 30)
                        {
                            all_full_ref.store(false, std::sync::atomic::Ordering::Release);
                            return;
                        }
                        let off = ci * host_cache::PIN_CHUNK;
                        let max_sz = (len - off).min(host_cache::PIN_CHUNK);
                        let sz = chunk_used
                            .and_then(|u| u.get(ci).copied())
                            .map(|u| u.min(max_sz))
                            .unwrap_or(max_sz);
                        if sz == 0 {
                            continue;
                        }
                        let addr = base + off;
                        let code = unsafe { ffi::lk_cuda_host_register(addr as *mut c_void, sz) };
                        if code == 0 {
                            rc_list.lock().expect("bg_pin chunks").push(addr);
                            clen[ci].store(sz, std::sync::atomic::Ordering::Release);
                            done_by_thr += 1;
                        } else {
                            all_full_ref.store(false, std::sync::atomic::Ordering::Release);
                            let mut g = err_ref.lock().expect("pin err");
                            if g.is_none() {
                                *g = Some(code);
                            }
                            return;
                        }
                    }
                });
            }
        });
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let err_code = first_err.into_inner().expect("pin err");
        let raw_pf = Box::into_raw(Box::new(PinFast {
            base,
            len,
            chunk_len,
        }));
        self.pin_fast
            .store(raw_pf, std::sync::atomic::Ordering::Release);
        *guard = Some(BgPinState {
            stop,
            registered_chunks,
            handle: None,
        });
        if let Some(code) = err_code {
            return Err(EngineError::Backend(format!(
                "register_host_memory_sync: lk_cuda_host_register failed with code {code}"
            )));
        }
        if all_full.load(std::sync::atomic::Ordering::Acquire) {
            self.host_locked
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    /// Lock-free check: true if `[ptr .. ptr + len)` is page-locked (either via
    /// synchronous `--pin-experts` / `register_host_memory_sync` or already reached by
    /// progressive `--bg-pin-experts`).
    #[allow(dead_code)]
    pub(crate) fn is_host_range_pinned(&self, ptr: usize, len: usize) -> bool {
        if self.host_locked.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        if len == 0 {
            return false;
        }
        let pf = self.pin_fast.load(std::sync::atomic::Ordering::Acquire);
        if pf.is_null() {
            return false;
        }
        let st = unsafe { &*pf };
        let Some(rel_end) = ptr.checked_add(len).and_then(|e| e.checked_sub(st.base)) else {
            return false;
        };
        if ptr < st.base || rel_end > st.len {
            return false;
        }
        // `cudaMemcpyAsync` requires the entire transfer range to reside within
        // a single 256 MiB `cudaHostRegister` chunk (cannot straddle two registrations).
        let rel_start = ptr - st.base;
        let ci = rel_start >> host_cache::PIN_CHUNK_SHIFT;
        if ci != ((rel_end - 1) >> host_cache::PIN_CHUNK_SHIFT) {
            return false;
        }
        let end_in_chunk = rel_end - (ci << host_cache::PIN_CHUNK_SHIFT);
        st.chunk_len
            .get(ci)
            .is_some_and(|cl| end_in_chunk <= cl.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn teardown_bg_pin(&self) {
        self.host_locked
            .store(false, std::sync::atomic::Ordering::Release);
        let cur_pf = self
            .pin_fast
            .swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
        // Join background pin worker and unregister chunks cleanly before freeing PinFast.
        if let Ok(mut g) = self.bg_pin.lock() {
            *g = None;
        }
        if !cur_pf.is_null() {
            unsafe {
                drop(Box::from_raw(cur_pf));
            }
        }
        if let Ok(mut ret) = self.retired_pin_fast.lock() {
            for addr in ret.drain(..) {
                unsafe {
                    drop(Box::from_raw(addr as *mut PinFast));
                }
            }
        }
    }
}
