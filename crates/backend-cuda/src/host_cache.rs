//! Bounded Tier-2 host RAM expert cache with Tier-3 SSD/file fallback and
//! exclusive VRAM/RAM home placement.
//!
//! Together with Tier-1 GPU [`crate::ExpertTier`], this implements the 3-tier
//! memory hierarchy required across all target hardware envelopes:
//! - **Tier 1 (VRAM)**: GPU 0 (+ peer GPU 1) resident hot experts.
//! - **Tier 2 (RAM)**: Bounded anonymous RAM slot pool sized to
//!   `MemAvailable - ram_reserve_bytes`, warming **exclusively** non-VRAM
//!   experts (`!vram_homes.contains(&(l, e))`) so VRAM homes are never
//!   duplicated in host RAM (critical for 96 GB VRAM + 64/128 GB RAM hosts).
//! - **Tier 3 (SSD / File)**: Cold overflow experts stay file/mmap-backed and
//!   fault into a Tier-2 RAM slot on demand (using 64-sample clock-hand
//!   LFU/LRU eviction and `POSIX_FADV_DONTNEED` page-cache hygiene so
//!   24 GB VRAM + 64 GB RAM hosts never bloat page cache or trigger OOM).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use bytes::Bytes;
use engine_core::{EngineError, Result};

const GRID_LAYERS: usize = 64;
const GRID_EXPERTS: usize = 1024;

/// Query available host memory from `/proc/meminfo` (`MemAvailable`) on Linux.
/// Returns `0` if unavailable.
pub fn mem_available_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .find(|l| l.starts_with("MemAvailable:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<usize>().ok())
                    .map(|kb| kb.saturating_mul(1024))
            })
            .unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Optional backing-file byte range for clean page-cache eviction after reading.
#[derive(Clone)]
pub struct FileRangeHint {
    pub file: Arc<File>,
    pub offset: u64,
    pub len: u64,
}

impl FileRangeHint {
    /// Advise the OS to release clean page cache for the page-aligned interior
    /// of this byte range so cold Tier-3 reads never accumulate unbounded page
    /// cache on low-RAM systems.
    pub fn advise_dontneed(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            const PAGE: u64 = 4096;
            let start = self.offset.div_ceil(PAGE) * PAGE;
            let end = (self.offset.saturating_add(self.len) / PAGE) * PAGE;
            if end > start {
                unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        start as libc::off_t,
                        (end - start) as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
    }
}

/// Backing storage for one expert `(layer, expert)` in Tier 3 (mmap / file).
#[derive(Clone)]
pub enum ExpertBackingSource {
    /// Single contiguous `[gate | up | down]` (or v8 variable-width STQ) blob.
    Contiguous {
        data: Bytes,
        file_hint: Option<FileRangeHint>,
    },
    /// Three separate GGUF weight slices assembled into contiguous `[gate | up | down]`.
    ThreeTensors {
        gate: Bytes,
        up: Bytes,
        down: Bytes,
        file_hints: Vec<FileRangeHint>,
    },
}

impl ExpertBackingSource {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Contiguous { data, .. } => data.len(),
            Self::ThreeTensors { gate, up, down, .. } => gate.len() + up.len() + down.len(),
        }
    }

    /// Copy the full expert payload into `dst` (which must have length >= `byte_len()`).
    pub fn copy_into(&self, dst: &mut [u8]) -> Result<usize> {
        let n = self.byte_len();
        if dst.len() < n {
            return Err(EngineError::Backend(format!(
                "host expert cache slot too small: need {n} bytes, slot has {}",
                dst.len()
            )));
        }
        match self {
            Self::Contiguous { data, file_hint } => {
                dst[..data.len()].copy_from_slice(data);
                if let Some(h) = file_hint {
                    h.advise_dontneed();
                }
            }
            Self::ThreeTensors {
                gate,
                up,
                down,
                file_hints,
            } => {
                let g = gate.len();
                let u = up.len();
                let d = down.len();
                dst[..g].copy_from_slice(gate);
                dst[g..g + u].copy_from_slice(up);
                dst[g + u..g + u + d].copy_from_slice(down);
                for h in file_hints {
                    h.advise_dontneed();
                }
            }
        }
        Ok(n)
    }
}

/// Fixed-capacity anonymous host buffer for Tier-2 RAM slots.
struct HostSlotBuffer {
    ptr: *mut u8,
    len: usize,
    #[cfg(not(target_os = "linux"))]
    _owned: Vec<u8>,
    #[cfg(target_os = "linux")]
    is_mmap: bool,
}

unsafe impl Send for HostSlotBuffer {}
unsafe impl Sync for HostSlotBuffer {}

impl HostSlotBuffer {
    fn alloc(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::dangling().as_ptr(),
                len: 0,
                #[cfg(not(target_os = "linux"))]
                _owned: Vec::new(),
                #[cfg(target_os = "linux")]
                is_mmap: false,
            });
        }
        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr != libc::MAP_FAILED {
                unsafe {
                    libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
                }
                return Ok(Self {
                    ptr: ptr as *mut u8,
                    len,
                    is_mmap: true,
                });
            }
            Err(EngineError::Backend(format!(
                "HostExpertCache: mmap({len} bytes) failed"
            )))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut v = vec![0u8; len];
            let ptr = v.as_mut_ptr();
            Ok(Self {
                ptr,
                len,
                _owned: v,
            })
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for HostSlotBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.is_mmap && !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Snapshot of Tier-2 / Tier-3 host expert cache metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostCacheStats {
    pub capacity: usize,
    pub resident: usize,
    pub hits: u64,
    pub misses: u64,
    pub ssd_reads: u64,
    pub ssd_bytes: u64,
    pub evictions: u64,
}

/// Bounded Tier-2 RAM LRU/heat cache backed by Tier-3 file/mmap sources.
pub struct HostExpertCache {
    pub slot_bytes: usize,
    capacity: usize,
    buffer: HostSlotBuffer,
    resident_grid: Vec<AtomicI32>,
    resident: Mutex<HashMap<(usize, usize), usize>>,
    slot_owner: Mutex<Vec<Option<(usize, usize)>>>,
    slot_len: Mutex<Vec<usize>>,
    lru: Mutex<Vec<(u64, u32)>>,
    pinned: Mutex<(Vec<bool>, Vec<usize>)>,
    free: Mutex<VecDeque<usize>>,
    evict_hand: AtomicUsize,
    clock: AtomicU64,
    sources: RwLock<HashMap<(usize, usize), ExpertBackingSource>>,
    /// Per-layer scratch used only when `capacity == 0` (direct SSD read mode).
    cold_scratch: Mutex<Vec<Vec<u8>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    ssd_reads: AtomicU64,
    ssd_bytes: AtomicU64,
    evictions: AtomicU64,
}

impl HostExpertCache {
    /// Allocate a Tier-2 RAM cache with `capacity` slots of `slot_bytes` bytes each.
    /// `capacity == 0` is valid and runs in direct Tier-3 read-through mode.
    pub fn new(slot_bytes: usize, capacity: usize) -> Result<Self> {
        let total_bytes = slot_bytes
            .checked_mul(capacity)
            .ok_or_else(|| EngineError::Backend("HostExpertCache size overflow".into()))?;
        let buffer = HostSlotBuffer::alloc(total_bytes)?;
        let resident_grid = (0..GRID_LAYERS * GRID_EXPERTS)
            .map(|_| AtomicI32::new(-1))
            .collect();
        Ok(Self {
            slot_bytes,
            capacity,
            buffer,
            resident_grid,
            resident: Mutex::new(HashMap::with_capacity(capacity)),
            slot_owner: Mutex::new(vec![None; capacity]),
            slot_len: Mutex::new(vec![0; capacity]),
            lru: Mutex::new(vec![(0, 0); capacity]),
            pinned: Mutex::new((vec![false; capacity], Vec::with_capacity(64))),
            free: Mutex::new((0..capacity).collect()),
            evict_hand: AtomicUsize::new(0),
            clock: AtomicU64::new(1),
            sources: RwLock::new(HashMap::new()),
            cold_scratch: Mutex::new(Vec::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            ssd_reads: AtomicU64::new(0),
            ssd_bytes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        })
    }

    /// Compute a safe Tier-2 RAM slot budget given total non-VRAM experts,
    /// `slot_bytes`, and `ram_reserve_bytes`.
    pub fn plan_capacity(
        non_vram_experts: usize,
        slot_bytes: usize,
        ram_budget_bytes: usize,
    ) -> usize {
        if slot_bytes == 0 {
            return 0;
        }
        let max_by_ram = ram_budget_bytes / slot_bytes;
        non_vram_experts.min(max_by_ram)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn buffer_ptr(&self) -> *const u8 {
        self.buffer.as_ptr()
    }

    pub fn buffer_len(&self) -> usize {
        self.buffer.len
    }

    /// Register the Tier-3 backing source for `(layer, expert)`.
    pub fn register(&self, layer: usize, expert: usize, src: ExpertBackingSource) {
        self.sources
            .write()
            .expect("host cache sources")
            .insert((layer, expert), src);
    }

    #[inline]
    fn set_grid(&self, layer: usize, expert: usize, slot: i32) {
        if layer < GRID_LAYERS && expert < GRID_EXPERTS {
            self.resident_grid[layer * GRID_EXPERTS + expert].store(slot, Ordering::Release);
        }
    }

    #[inline]
    fn grid_lookup(&self, layer: usize, expert: usize) -> Option<i32> {
        if layer < GRID_LAYERS && expert < GRID_EXPERTS {
            Some(self.resident_grid[layer * GRID_EXPERTS + expert].load(Ordering::Acquire))
        } else {
            None
        }
    }

    #[inline]
    fn slot_ptr(&self, slot: usize) -> *mut u8 {
        unsafe { self.buffer.as_mut_ptr().add(slot * self.slot_bytes) }
    }

    /// Pre-warm Tier-2 RAM slots **exclusively** with non-VRAM experts
    /// (`!skip_vram.contains(&(l, e))`), stopping once `capacity` slots are filled.
    ///
    /// Returns the number of experts loaded into Tier-2 RAM.
    pub fn warm_exclusive(
        &self,
        ordered_candidates: &[(usize, usize)],
        skip_vram: &HashSet<(usize, usize)>,
    ) -> Result<usize> {
        if self.capacity == 0 {
            return Ok(0);
        }
        // Build the exact exclusive plan first so we can copy in parallel!
        let sources = self.sources.read().expect("host cache sources");
        let mut to_load: Vec<(usize, usize, usize, ExpertBackingSource)> = Vec::new();
        let mut free = self.free.lock().expect("host cache free");
        let mut resident = self.resident.lock().expect("host cache resident");
        let mut slot_owner = self.slot_owner.lock().expect("host cache owner");
        let mut slot_len = self.slot_len.lock().expect("host cache len");
        let mut lru = self.lru.lock().expect("host cache lru");
        let clock = self.clock.fetch_add(1, Ordering::Relaxed);
        for &(l, e) in ordered_candidates {
            if skip_vram.contains(&(l, e)) || resident.contains_key(&(l, e)) {
                continue;
            }
            let Some(src) = sources.get(&(l, e)) else {
                continue;
            };
            let Some(slot) = free.pop_front() else {
                break;
            };
            let blen = src.byte_len();
            if blen > self.slot_bytes {
                free.push_front(slot);
                return Err(EngineError::Backend(format!(
                    "HostExpertCache: expert ({l}, {e}) is {blen} bytes > slot_bytes {}",
                    self.slot_bytes
                )));
            }
            resident.insert((l, e), slot);
            self.set_grid(l, e, slot as i32);
            slot_owner[slot] = Some((l, e));
            slot_len[slot] = blen;
            // Give pre-warmed experts modest initial heat so a single cold spike doesn't evict them.
            lru[slot] = (clock, 4);
            to_load.push((slot, l, e, src.clone()));
        }
        drop(lru);
        drop(slot_len);
        drop(slot_owner);
        drop(resident);
        drop(free);
        drop(sources);

        let loaded = to_load.len();
        if loaded == 0 {
            return Ok(0);
        }
        let base_addr = self.buffer.as_mut_ptr() as usize;
        let sb = self.slot_bytes;
        let nthr = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4)
            .min(loaded);
        let err: Mutex<Option<EngineError>> = Mutex::new(None);
        std::thread::scope(|s| {
            for t in 0..nthr {
                let start = t * loaded / nthr;
                let end = (t + 1) * loaded / nthr;
                let chunk = &to_load[start..end];
                let err_ref = &err;
                s.spawn(move || {
                    for (slot, _, _, src) in chunk {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((base_addr + slot * sb) as *mut u8, sb)
                        };
                        if let Err(e) = src.copy_into(dst) {
                            let mut g = err_ref.lock().expect("warm err");
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().expect("warm err") {
            return Err(e);
        }
        Ok(loaded)
    }

    /// Pin slot `slot` against eviction until [`Self::unpin_all`] is called at
    /// the end of the current layer.
    pub fn pin(&self, slot: usize) {
        let mut p = self.pinned.lock().expect("host cache pin");
        if slot < p.0.len() && !p.0[slot] {
            p.0[slot] = true;
            p.1.push(slot);
        }
    }

    /// Release all per-layer pins (and any direct-read scratch buffers).
    pub fn unpin_all(&self) {
        let mut p = self.pinned.lock().expect("host cache pin");
        let (flags, list) = &mut *p;
        for s in list.drain(..) {
            flags[s] = false;
        }
        drop(p);
        let mut scratch = self.cold_scratch.lock().expect("host cache scratch");
        if !scratch.is_empty() {
            scratch.clear();
        }
    }

    /// True if `(layer, expert)` is currently resident in Tier-2 RAM.
    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        match self.grid_lookup(layer, expert) {
            Some(s) => s >= 0,
            None => self
                .resident
                .lock()
                .expect("host cache resident")
                .contains_key(&(layer, expert)),
        }
    }

    /// Look up `(layer, expert)` in Tier-2 RAM, or fault it in from Tier-3
    /// storage into a pinned Tier-2 slot. Returns `(ptr, byte_len)` guaranteed
    /// valid and un-evictable until [`Self::unpin_all`].
    pub fn get_or_load_pinned(&self, layer: usize, expert: usize) -> Result<(*const u8, usize)> {
        // 1. Lock-free fast path on Tier-2 hit
        if self.capacity > 0 {
            let hit_slot = match self.grid_lookup(layer, expert) {
                Some(s) if s >= 0 => Some(s as usize),
                Some(_) => None,
                None => self
                    .resident
                    .lock()
                    .expect("host cache resident")
                    .get(&(layer, expert))
                    .copied(),
            };
            if let Some(slot) = hit_slot {
                self.pin(slot);
                let clock = self.clock.fetch_add(1, Ordering::Relaxed);
                {
                    let mut lru = self.lru.lock().expect("host cache lru");
                    lru[slot] = (clock, (lru[slot].1 + 1).min(15));
                }
                let blen = self.slot_len.lock().expect("host cache len")[slot];
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok((self.slot_ptr(slot) as *const u8, blen));
            }
        }

        // 2. Tier-2 miss -> load from Tier-3 backing source
        self.misses.fetch_add(1, Ordering::Relaxed);
        let src = self
            .sources
            .read()
            .expect("host cache sources")
            .get(&(layer, expert))
            .cloned()
            .ok_or_else(|| {
                EngineError::MissingWeight(format!(
                    "HostExpertCache: no backing source for blk.{layer}.experts.{expert}"
                ))
            })?;
        let blen = src.byte_len();
        self.ssd_reads.fetch_add(1, Ordering::Relaxed);
        self.ssd_bytes.fetch_add(blen as u64, Ordering::Relaxed);

        if self.capacity == 0 {
            let mut buf = vec![0u8; blen];
            src.copy_into(&mut buf)?;
            let ptr = buf.as_ptr();
            self.cold_scratch
                .lock()
                .expect("host cache scratch")
                .push(buf);
            return Ok((ptr, blen));
        }

        // Claim a free slot or evict the coldest unpinned slot (64-sample clock-hand)
        let clock = self.clock.fetch_add(1, Ordering::Relaxed);
        let slot = {
            let mut resident = self.resident.lock().expect("host cache resident");
            if let Some(&existing) = resident.get(&(layer, expert)) {
                self.pin(existing);
                let len = self.slot_len.lock().expect("host cache len")[existing];
                return Ok((self.slot_ptr(existing) as *const u8, len));
            }
            let mut slot_owner = self.slot_owner.lock().expect("host cache owner");
            let mut lru = self.lru.lock().expect("host cache lru");
            let chosen = match self.free.lock().expect("host cache free").pop_front() {
                Some(s) => s,
                None => {
                    let pinned = self.pinned.lock().expect("host cache pin");
                    let flags = &pinned.0;
                    let n_slots = self.capacity;
                    let sample = n_slots.min(64);
                    let start = self.evict_hand.fetch_add(sample, Ordering::Relaxed) % n_slots;
                    let mut best: Option<(usize, (u32, u64))> = None;
                    for off in 0..sample {
                        let idx = (start + off) % n_slots;
                        if flags[idx] {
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
                        None => match (0..n_slots).find(|&idx| !flags[idx]) {
                            Some(idx) => idx,
                            None => {
                                // All RAM slots are currently pinned by this layer (e.g. wide prefill);
                                // gracefully spill this cold read into per-layer scratch instead of failing.
                                drop(pinned);
                                drop(lru);
                                drop(slot_owner);
                                drop(resident);
                                let mut buf = vec![0u8; blen];
                                src.copy_into(&mut buf)?;
                                let ptr = buf.as_ptr();
                                self.cold_scratch
                                    .lock()
                                    .expect("host cache scratch")
                                    .push(buf);
                                return Ok((ptr, blen));
                            }
                        },
                    };
                    if let Some(old_key) = slot_owner[s].take() {
                        resident.remove(&old_key);
                        self.set_grid(old_key.0, old_key.1, -1);
                        self.evictions.fetch_add(1, Ordering::Relaxed);
                    }
                    s
                }
            };
            // Pin immediately BEFORE releasing locks so a concurrent fill cannot steal it
            self.pin(chosen);
            slot_owner[chosen] = Some((layer, expert));
            lru[chosen] = (clock, 2);
            chosen
        };

        // Perform the actual Tier-3 copy into our pinned RAM slot without holding map locks
        let dst = unsafe { std::slice::from_raw_parts_mut(self.slot_ptr(slot), self.slot_bytes) };
        let written = src.copy_into(dst)?;

        // Publish into resident map + lock-free grid
        {
            let mut resident = self.resident.lock().expect("host cache resident");
            let mut slot_len = self.slot_len.lock().expect("host cache len");
            slot_len[slot] = written;
            resident.insert((layer, expert), slot);
            self.set_grid(layer, expert, slot as i32);
        }
        Ok((self.slot_ptr(slot) as *const u8, written))
    }

    pub fn stats(&self) -> HostCacheStats {
        HostCacheStats {
            capacity: self.capacity,
            resident: self.resident.lock().map(|m| m.len()).unwrap_or(0),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            ssd_reads: self.ssd_reads.load(Ordering::Relaxed),
            ssd_bytes: self.ssd_bytes.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_warm_skips_vram_homes_and_respects_budget() {
        let slot_bytes = 64;
        // Budget allows only 3 RAM slots even though there are 8 experts total.
        let cap = HostExpertCache::plan_capacity(6, slot_bytes, 3 * slot_bytes);
        assert_eq!(cap, 3);
        let cache = HostExpertCache::new(slot_bytes, cap).unwrap();
        let mut all = Vec::new();
        for e in 0..8usize {
            let payload = vec![(e as u8).wrapping_mul(17).wrapping_add(1); slot_bytes];
            cache.register(
                0,
                e,
                ExpertBackingSource::Contiguous {
                    data: Bytes::from(payload),
                    file_hint: None,
                },
            );
            all.push((0, e));
        }
        // VRAM holds experts 0 and 1 -> RAM warm MUST skip them!
        let mut vram_homes = HashSet::new();
        vram_homes.insert((0, 0));
        vram_homes.insert((0, 1));

        let warmed = cache.warm_exclusive(&all, &vram_homes).unwrap();
        assert_eq!(warmed, 3);
        assert!(!cache.is_resident(0, 0));
        assert!(!cache.is_resident(0, 1));
        assert!(cache.is_resident(0, 2));
        assert!(cache.is_resident(0, 3));
        assert!(cache.is_resident(0, 4));
        assert!(!cache.is_resident(0, 5));

        // Hit expert 2 and 3 (pins them for this layer)
        let (p2, l2) = cache.get_or_load_pinned(0, 2).unwrap();
        let (p3, l3) = cache.get_or_load_pinned(0, 3).unwrap();
        assert_eq!(l2, slot_bytes);
        assert_eq!(l3, slot_bytes);
        assert_eq!(unsafe { *p2 }, 2u8.wrapping_mul(17).wrapping_add(1));
        assert_eq!(unsafe { *p3 }, 3u8.wrapping_mul(17).wrapping_add(1));

        // Fault cold expert 5 -> MUST evict unpinned expert 4 (NOT pinned 2 or 3!)
        let (p5, l5) = cache.get_or_load_pinned(0, 5).unwrap();
        assert_eq!(l5, slot_bytes);
        assert_eq!(unsafe { *p5 }, 5u8.wrapping_mul(17).wrapping_add(1));
        assert!(cache.is_resident(0, 2));
        assert!(cache.is_resident(0, 3));
        assert!(!cache.is_resident(0, 4));
        assert!(cache.is_resident(0, 5));

        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.misses, 1);
        assert_eq!(st.ssd_reads, 1);
        assert_eq!(st.evictions, 1);

        cache.unpin_all();
    }

    #[test]
    fn three_tensor_assembly_and_zero_slot_fallback() {
        let cache = HostExpertCache::new(30, 0).unwrap();
        cache.register(
            1,
            4,
            ExpertBackingSource::ThreeTensors {
                gate: Bytes::from_static(&[1u8; 10]),
                up: Bytes::from_static(&[2u8; 10]),
                down: Bytes::from_static(&[3u8; 10]),
                file_hints: Vec::new(),
            },
        );
        let (ptr, len) = cache.get_or_load_pinned(1, 4).unwrap();
        assert_eq!(len, 30);
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        assert_eq!(&slice[0..10], &[1u8; 10]);
        assert_eq!(&slice[10..20], &[2u8; 10]);
        assert_eq!(&slice[20..30], &[3u8; 10]);
        cache.unpin_all();
    }
}
