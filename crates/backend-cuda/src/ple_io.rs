//! Host PLE / Engram row caching, 4 KiB page-coalesced `O_DIRECT` reads,
//! GPU packed-row dequantization upload, and background lookahead prefetching.

use std::sync::{Arc, Mutex};

use engine_core::{QuantType, Result};

use crate::ffi;
use crate::memory::{check, upload_async_with, DeviceBuffer, UPLOAD_ASYNC_DIRECT_MAX};

#[allow(dead_code)]
pub(crate) fn gather_e4m3_rows_into(data: &[u8], hidden: usize, ids: &[u32], dst: &mut [u8]) {
    gather_raw_rows_direct_or_slice(data, None, hidden, ids, dst);
}

// Sharded direct-mapped in-RAM Engram/PLE row cache (`LK_PLE_ROW_CACHE` MiB,
// default 256 MiB, 0 disables) eliminating redundant NVMe `pread`s on hot n-grams.
const PLE_CACHE_SHARDS: usize = 64;

#[derive(Clone, Copy)]
struct PleCacheTag {
    base_off: u64,
    row_id: u32,
    row_bytes: u32,
}

struct PleCacheShard {
    tags: Vec<PleCacheTag>,
    data: Vec<u8>,
    stride: usize,
}

struct PleRowCache {
    budget_bytes: usize,
    shards: [Mutex<PleCacheShard>; PLE_CACHE_SHARDS],
}

impl PleRowCache {
    fn global() -> Option<&'static Self> {
        static CACHE: std::sync::OnceLock<Option<PleRowCache>> = std::sync::OnceLock::new();
        CACHE
            .get_or_init(|| {
                let mib = std::env::var("LK_PLE_ROW_CACHE")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(256);
                if mib == 0 {
                    return None;
                }
                let budget_bytes = mib.saturating_mul(1024 * 1024);
                let shards: [Mutex<PleCacheShard>; PLE_CACHE_SHARDS] = std::array::from_fn(|_| {
                    Mutex::new(PleCacheShard {
                        tags: Vec::new(),
                        data: Vec::new(),
                        stride: 0,
                    })
                });
                Some(Self {
                    budget_bytes,
                    shards,
                })
            })
            .as_ref()
    }

    #[inline]
    fn slot_of(base_off: u64, id: u32, n_slots: usize) -> usize {
        let mut x = base_off ^ ((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) % n_slots
    }

    fn ensure_stride(shard: &mut PleCacheShard, budget_per_shard: usize, row_bytes: usize) {
        if shard.stride >= row_bytes && !shard.tags.is_empty() {
            return;
        }
        let stride = row_bytes.div_ceil(16) * 16;
        let slot_cost = stride + std::mem::size_of::<PleCacheTag>();
        let n_slots = (budget_per_shard / slot_cost.max(1)).max(64);
        shard.stride = stride;
        shard.tags = vec![
            PleCacheTag {
                base_off: u64::MAX,
                row_id: 0,
                row_bytes: 0,
            };
            n_slots
        ];
        shard.data = vec![0u8; n_slots * stride];
    }

    fn lookup_into(&self, base_off: u64, row_bytes: usize, id: u32, out: &mut [u8]) -> bool {
        let si = (id as usize) & (PLE_CACHE_SHARDS - 1);
        let shard = self.shards[si].lock().expect("ple cache");
        if shard.tags.is_empty() || shard.stride < row_bytes {
            return false;
        }
        let idx = Self::slot_of(base_off, id, shard.tags.len());
        let tag = shard.tags[idx];
        if tag.base_off == base_off && tag.row_id == id && tag.row_bytes as usize == row_bytes {
            let off = idx * shard.stride;
            out.copy_from_slice(&shard.data[off..off + row_bytes]);
            true
        } else {
            false
        }
    }

    fn insert(&self, base_off: u64, row_bytes: usize, id: u32, row: &[u8]) {
        let si = (id as usize) & (PLE_CACHE_SHARDS - 1);
        let mut shard = self.shards[si].lock().expect("ple cache");
        Self::ensure_stride(&mut shard, self.budget_bytes / PLE_CACHE_SHARDS, row_bytes);
        let idx = Self::slot_of(base_off, id, shard.tags.len());
        shard.tags[idx] = PleCacheTag {
            base_off,
            row_id: id,
            row_bytes: row_bytes as u32,
        };
        let off = idx * shard.stride;
        shard.data[off..off + row_bytes].copy_from_slice(row);
    }
}

#[cfg(unix)]
const PLE_PAGE: usize = 4096;
#[cfg(unix)]
const PLE_MAX_SPAN_PAGES: usize = 9;

#[cfg(unix)]
fn ple_io_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let hk_cpus = crate::cpu_pool::reserved_housekeeping_cpus();
        let n_threads = if hk_cpus.is_empty() {
            4
        } else {
            hk_cpus.len().clamp(2, 4)
        };
        let hk_arc = Arc::new(hk_cpus);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .thread_name(|i| format!("lk-ple-io-{i}"))
            .start_handler(move |i| {
                if !hk_arc.is_empty() {
                    crate::cpu_pool::pin_current_thread_to_cpu(hk_arc[i % hk_arc.len()]);
                }
            })
            .build()
            .expect("build lk-ple-io thread pool")
    })
}

#[cfg(target_os = "linux")]
fn lookup_or_open_odirect(file: &std::fs::File) -> Option<Arc<std::fs::File>> {
    use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
    use std::os::unix::io::AsRawFd as _;
    type ODirectFileCache =
        Mutex<std::collections::HashMap<(u64, u64), Option<Arc<std::fs::File>>>>;
    static CACHE: std::sync::OnceLock<ODirectFileCache> = std::sync::OnceLock::new();
    let meta = file.metadata().ok()?;
    let key = (meta.dev(), meta.ino());
    let map = CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let mut g = map.lock().expect("odirect cache");
    if let Some(cached) = g.get(&key) {
        return cached.clone();
    }
    let fd_path = format!("/proc/self/fd/{}", file.as_raw_fd());
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(&fd_path)
        .ok()
        .map(Arc::new);
    g.insert(key, opened.clone());
    opened
}

#[cfg(all(unix, not(target_os = "linux")))]
fn lookup_or_open_odirect(_file: &std::fs::File) -> Option<Arc<std::fs::File>> {
    None
}

#[cfg(unix)]
struct AlignedPageBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

#[cfg(unix)]
impl AlignedPageBuf {
    fn new(pages: usize) -> Self {
        let size = pages * PLE_PAGE;
        let layout =
            std::alloc::Layout::from_size_align(size, PLE_PAGE).expect("AlignedPageBuf layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr, layout }
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.layout.size());
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

#[cfg(unix)]
impl Drop for AlignedPageBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

#[cfg(unix)]
struct PleSpan {
    page_start: u64,
    n_pages: usize,
    ui_start: usize,
    ui_end: usize,
}

#[cfg(unix)]
thread_local! {
    static PLE_ALIGNED_BUF: std::cell::RefCell<AlignedPageBuf> =
        std::cell::RefCell::new(AlignedPageBuf::new(PLE_MAX_SPAN_PAGES));
}

pub(crate) fn gather_raw_rows_direct_or_slice(
    data: &[u8],
    direct: Option<&(Arc<std::fs::File>, u64)>,
    row_bytes: usize,
    ids: &[u32],
    dst: &mut [u8],
) {
    #[cfg(unix)]
    if let Some((file, base_off)) = direct {
        use rayon::prelude::*;
        use std::os::unix::fs::FileExt as _;
        if ids.is_empty() || row_bytes == 0 {
            return;
        }
        let cache = PleRowCache::global();
        let mut misses: Vec<(u32, usize)> = Vec::new();
        if let Some(c) = cache {
            for (i, &id) in ids.iter().enumerate() {
                let out = &mut dst[i * row_bytes..(i + 1) * row_bytes];
                if !c.lookup_into(*base_off, row_bytes, id, out) {
                    misses.push((id, i));
                }
            }
        } else {
            misses.reserve(ids.len());
            for (i, &id) in ids.iter().enumerate() {
                misses.push((id, i));
            }
        }
        if misses.is_empty() {
            return;
        }
        let base_off_val = *base_off;
        let odirect = if row_bytes <= PLE_PAGE {
            lookup_or_open_odirect(file)
        } else {
            None
        };
        let read_single_odirect = |odf: &std::fs::File, off: u64, out: &mut [u8]| -> bool {
            let p0 = off / PLE_PAGE as u64;
            let p1 = (off.saturating_add(row_bytes as u64) - 1) / PLE_PAGE as u64;
            let read_off = p0 * PLE_PAGE as u64;
            let n_pages = (p1 + 1 - p0) as usize;
            if n_pages > PLE_MAX_SPAN_PAGES {
                return false;
            }
            let read_len = n_pages * PLE_PAGE;
            let rel = (off - read_off) as usize;
            let need_end = rel + row_bytes;
            PLE_ALIGNED_BUF.with(|cell| {
                let mut buf = cell.borrow_mut();
                let slice = buf.as_mut_slice(read_len);
                let mut got = 0usize;
                while got < need_end {
                    match odf.read_at(&mut slice[got..read_len], read_off + got as u64) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => return false,
                    }
                }
                if got < need_end {
                    return false;
                }
                out.copy_from_slice(&slice[rel..need_end]);
                true
            })
        };
        if misses.len() == 1 {
            let (id, i) = misses[0];
            let off = base_off_val.saturating_add(id as u64 * row_bytes as u64);
            let out = &mut dst[i * row_bytes..(i + 1) * row_bytes];
            let ok_od = odirect
                .as_deref()
                .is_some_and(|odf| read_single_odirect(odf, off, out));
            if !ok_od && file.read_exact_at(out, off).is_err() {
                let start = id as usize * row_bytes;
                if start + row_bytes <= data.len() {
                    out.copy_from_slice(&data[start..start + row_bytes]);
                }
            } else if let Some(c) = cache {
                c.insert(base_off_val, row_bytes, id, out);
            }
            return;
        }
        // Sort misses ascending by row_id so duplicate lookups coalesce to one NVMe
        // read and adjacent rows share 4 KiB-aligned `O_DIRECT` page spans.
        misses.sort_unstable_by_key(|&(id, _)| id);
        let mut unique_ids: Vec<u32> = Vec::with_capacity(misses.len());
        let mut run_ranges: Vec<(usize, usize)> = Vec::with_capacity(misses.len());
        let mut k = 0usize;
        while k < misses.len() {
            let id = misses[k].0;
            let end = misses[k..].partition_point(|&(x, _)| x == id) + k;
            unique_ids.push(id);
            run_ranges.push((k, end));
            k = end;
        }
        let n_uniq = unique_ids.len();
        let mut spans: Vec<PleSpan> = Vec::new();
        if odirect.is_some() && row_bytes <= PLE_PAGE {
            let mut ui = 0usize;
            while ui < n_uniq {
                let off0 = base_off_val.saturating_add(unique_ids[ui] as u64 * row_bytes as u64);
                let cur_p0 = off0 / PLE_PAGE as u64;
                let mut cur_p_end = (off0.saturating_add(row_bytes as u64) - 1) / PLE_PAGE as u64;
                let ui_start = ui;
                ui += 1;
                while ui < n_uniq {
                    let off_n =
                        base_off_val.saturating_add(unique_ids[ui] as u64 * row_bytes as u64);
                    let np0 = off_n / PLE_PAGE as u64;
                    let np1 = (off_n.saturating_add(row_bytes as u64) - 1) / PLE_PAGE as u64;
                    if np0 <= cur_p_end && (np1 + 1 - cur_p0) as usize <= PLE_MAX_SPAN_PAGES {
                        cur_p_end = cur_p_end.max(np1);
                        ui += 1;
                    } else {
                        break;
                    }
                }
                spans.push(PleSpan {
                    page_start: cur_p0,
                    n_pages: (cur_p_end + 1 - cur_p0) as usize,
                    ui_start,
                    ui_end: ui,
                });
            }
        } else {
            spans.reserve(n_uniq);
            for ui in 0..n_uniq {
                spans.push(PleSpan {
                    page_start: 0,
                    n_pages: 0,
                    ui_start: ui,
                    ui_end: ui + 1,
                });
            }
        }
        let mut fetched = vec![0u8; n_uniq * row_bytes];
        let mut fetched_ok = vec![false; n_uniq];
        let exec_span = |sp: &PleSpan, out_chunk: &mut [u8], ok_chunk: &mut [bool]| {
            if sp.n_pages > 0 {
                if let Some(odf) = odirect.as_deref() {
                    let read_off = sp.page_start * PLE_PAGE as u64;
                    let read_len = sp.n_pages * PLE_PAGE;
                    let last_id = unique_ids[sp.ui_end - 1];
                    let last_end_rel = (base_off_val
                        .saturating_add(last_id as u64 * row_bytes as u64)
                        .saturating_add(row_bytes as u64)
                        - read_off) as usize;
                    let ok = PLE_ALIGNED_BUF.with(|cell| {
                        let mut buf = cell.borrow_mut();
                        let slice = buf.as_mut_slice(read_len);
                        let mut got = 0usize;
                        while got < last_end_rel {
                            match odf.read_at(&mut slice[got..read_len], read_off + got as u64) {
                                Ok(0) => break,
                                Ok(n) => got += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(_) => return false,
                            }
                        }
                        if got < last_end_rel {
                            return false;
                        }
                        for (local_i, ui) in (sp.ui_start..sp.ui_end).enumerate() {
                            let id = unique_ids[ui];
                            let rel = (base_off_val.saturating_add(id as u64 * row_bytes as u64)
                                - read_off) as usize;
                            out_chunk[local_i * row_bytes..(local_i + 1) * row_bytes]
                                .copy_from_slice(&slice[rel..rel + row_bytes]);
                        }
                        true
                    });
                    if ok {
                        ok_chunk.fill(true);
                        return;
                    }
                }
            }
            for (local_i, ui) in (sp.ui_start..sp.ui_end).enumerate() {
                let id = unique_ids[ui];
                let off = base_off_val.saturating_add(id as u64 * row_bytes as u64);
                let row_buf = &mut out_chunk[local_i * row_bytes..(local_i + 1) * row_bytes];
                if file.read_exact_at(row_buf, off).is_ok() {
                    ok_chunk[local_i] = true;
                } else {
                    let start = id as usize * row_bytes;
                    if start + row_bytes <= data.len() {
                        row_buf.copy_from_slice(&data[start..start + row_bytes]);
                        ok_chunk[local_i] = true;
                    }
                }
            }
        };
        let mut span_jobs: Vec<(&PleSpan, &mut [u8], &mut [bool])> =
            Vec::with_capacity(spans.len());
        let mut rem = &mut fetched[..];
        let mut rem_ok = &mut fetched_ok[..];
        for sp in &spans {
            let n_sp = sp.ui_end - sp.ui_start;
            let bytes = n_sp * row_bytes;
            let (head, tail) = rem.split_at_mut(bytes);
            let (ok_head, ok_tail) = rem_ok.split_at_mut(n_sp);
            span_jobs.push((sp, head, ok_head));
            rem = tail;
            rem_ok = ok_tail;
        }
        if span_jobs.len() == 1 {
            let (sp, chunk, ok_chunk) = span_jobs.into_iter().next().unwrap();
            exec_span(sp, chunk, ok_chunk);
        } else {
            ple_io_pool().install(|| {
                span_jobs
                    .into_par_iter()
                    .for_each(|(sp, chunk, ok_chunk)| exec_span(sp, chunk, ok_chunk));
            });
        }
        for (ui, &id) in unique_ids.iter().enumerate() {
            let row_buf = &fetched[ui * row_bytes..(ui + 1) * row_bytes];
            if fetched_ok[ui] {
                if let Some(c) = cache {
                    c.insert(base_off_val, row_bytes, id, row_buf);
                }
            }
            let (rs, re) = run_ranges[ui];
            for &(_, dst_i) in &misses[rs..re] {
                dst[dst_i * row_bytes..(dst_i + 1) * row_bytes].copy_from_slice(row_buf);
            }
        }
        return;
    }
    let _ = direct;
    let copy_slice_prefetched = |ids_sub: &[u32], out_sub: &mut [u8]| {
        let n = ids_sub.len();
        for i in 0..n {
            #[cfg(target_arch = "x86_64")]
            if i + 8 < n {
                let pf_off = ids_sub[i + 8] as usize * row_bytes;
                if pf_off < data.len() {
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            data.as_ptr().add(pf_off) as *const i8,
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                        if row_bytes > 64 && pf_off + 64 < data.len() {
                            std::arch::x86_64::_mm_prefetch(
                                data.as_ptr().add(pf_off + 64) as *const i8,
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                }
            }
            let start = ids_sub[i] as usize * row_bytes;
            out_sub[i * row_bytes..(i + 1) * row_bytes]
                .copy_from_slice(&data[start..start + row_bytes]);
        }
    };
    #[cfg(unix)]
    if ids.len() >= 2048 {
        use rayon::prelude::*;
        // Run large mmap gathers on the housekeeping `ple_io_pool` instead of the
        // global Rayon pool so NumaExpertPool spin workers are never preempted.
        const CHUNK_ROWS: usize = 256;
        ple_io_pool().install(|| {
            dst.par_chunks_mut(CHUNK_ROWS * row_bytes)
                .enumerate()
                .for_each(|(ci, out_chunk)| {
                    let base = ci * CHUNK_ROWS;
                    let cnt = out_chunk.len() / row_bytes;
                    copy_slice_prefetched(&ids[base..base + cnt], out_chunk);
                });
        });
        return;
    }
    copy_slice_prefetched(ids, dst);
}

pub(crate) fn dequant_e4m3_to_device(
    d_raw: &DeviceBuffer,
    total_bytes: usize,
) -> Result<DeviceBuffer> {
    let out = DeviceBuffer::alloc(total_bytes)?;
    check(
        unsafe {
            ffi::lk_dequant_e4m3_to_f32(
                d_raw.as_ptr() as *const u8,
                out.as_mut_ptr(),
                total_bytes as i32,
            )
        },
        "dequant_e4m3_to_f32",
    )?;
    Ok(out)
}

#[allow(dead_code)]
pub(crate) fn upload_e4m3_slice_and_dequant(raw: &[u8]) -> Result<DeviceBuffer> {
    let total_bytes = raw.len();
    let d_raw = if total_bytes <= UPLOAD_ASYNC_DIRECT_MAX {
        upload_async_with(total_bytes, total_bytes.div_ceil(4) + 2, |dst| {
            dst.copy_from_slice(raw);
        })?
    } else {
        DeviceBuffer::from_bytes(raw)?
    };
    dequant_e4m3_to_device(&d_raw, total_bytes)
}

pub(crate) fn dequant_packed_rows_on_device(
    dtype: QuantType,
    d_raw: &DeviceBuffer,
    n_rows: usize,
    cols: usize,
    total_bytes: usize,
) -> Result<DeviceBuffer> {
    match dtype {
        QuantType::E4M3 => dequant_e4m3_to_device(d_raw, total_bytes),
        QuantType::Mxfp8 => {
            let out = DeviceBuffer::alloc(n_rows * cols)?;
            check(
                unsafe {
                    ffi::lk_dequant_mxfp8_rows_to_f32(
                        d_raw.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        (n_rows * (cols / 32)) as i32,
                    )
                },
                "dequant_mxfp8_rows_to_f32",
            )?;
            Ok(out)
        }
        QuantType::Iq4Nl => {
            let out = DeviceBuffer::alloc(n_rows * cols)?;
            check(
                unsafe {
                    ffi::lk_dequant_iq4_nl_rows_to_f32(
                        d_raw.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        (n_rows * (cols / 32)) as i32,
                    )
                },
                "dequant_iq4_nl_rows_to_f32",
            )?;
            Ok(out)
        }
        QuantType::Q5K => {
            let out = DeviceBuffer::alloc(n_rows * cols)?;
            check(
                unsafe {
                    ffi::lk_dequant_q5_k_rows_to_f32(
                        d_raw.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        (n_rows * (cols / 256)) as i32,
                    )
                },
                "dequant_q5_k_rows_to_f32",
            )?;
            Ok(out)
        }
        QuantType::Q6K => {
            let out = DeviceBuffer::alloc(n_rows * cols)?;
            check(
                unsafe {
                    ffi::lk_dequant_q6_k_rows_to_f32(
                        d_raw.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        (n_rows * (cols / 256)) as i32,
                    )
                },
                "dequant_q6_k_rows_to_f32",
            )?;
            Ok(out)
        }
        other => Err(engine_core::EngineError::Backend(format!(
            "dequant_packed_rows_on_device: unsupported dtype {other}"
        ))),
    }
}

pub(crate) fn upload_packed_rows_and_dequant(
    dtype: QuantType,
    n_rows: usize,
    cols: usize,
    row_bytes: usize,
    raw: &[u8],
) -> Result<DeviceBuffer> {
    let total_bytes = n_rows * row_bytes;
    let d_raw = if total_bytes <= UPLOAD_ASYNC_DIRECT_MAX {
        upload_async_with(total_bytes, total_bytes.div_ceil(4) + 2, |dst| {
            dst.copy_from_slice(raw);
        })?
    } else {
        DeviceBuffer::from_bytes(raw)?
    };
    dequant_packed_rows_on_device(dtype, &d_raw, n_rows, cols, total_bytes)
}

pub(crate) struct EngramPrefetchJob {
    pub(crate) token: u64,
    pub(crate) data: bytes::Bytes,
    pub(crate) direct: Option<(Arc<std::fs::File>, u64)>,
    pub(crate) row_bytes: usize,
    pub(crate) batches: Vec<Vec<u32>>,
}

pub(crate) struct EngramPrefetchInner {
    pub(crate) mu: Mutex<EngramPrefetchState>,
    pub(crate) cv: std::sync::Condvar,
    pub(crate) slots: Mutex<Vec<Arc<Mutex<Vec<u8>>>>>,
    pub(crate) active_token: std::sync::atomic::AtomicU64,
    pub(crate) active_cols: std::sync::atomic::AtomicUsize,
    pub(crate) active_row_bytes: std::sync::atomic::AtomicUsize,
    pub(crate) active_dtype: Mutex<QuantType>,
    pub(crate) cancel_token: std::sync::atomic::AtomicU64,
    pub(crate) ready_mask: std::sync::atomic::AtomicU64,
    pub(crate) next_batch_idx: std::sync::atomic::AtomicUsize,
    pub(crate) workers_done: std::sync::atomic::AtomicUsize,
    pub(crate) n_lanes: std::sync::atomic::AtomicUsize,
}

pub(crate) struct EngramPrefetchState {
    pub(crate) shutdown: bool,
    pub(crate) busy: bool,
    pub(crate) job_gen: u64,
    pub(crate) job: Option<Arc<EngramPrefetchJob>>,
}

/// Persistent 2-lane lookahead prefetcher for quantized host tables
/// (`E4M3`, `Mxfp8`, `Iq4Nl`, `Q5K`, `Q6K`). Overlaps direct `pread` / mmap page
/// faults and host row gathers concurrently across layers (e.g. Layer 1 & Layer 14).
pub(crate) struct EngramPrefetcher {
    pub(crate) inner: Arc<EngramPrefetchInner>,
    pub(crate) next_token: std::sync::atomic::AtomicU64,
    pub(crate) workers: Vec<std::thread::JoinHandle<()>>,
}

impl EngramPrefetcher {
    pub(crate) fn new() -> Self {
        let inner = Arc::new(EngramPrefetchInner {
            mu: Mutex::new(EngramPrefetchState {
                shutdown: false,
                busy: false,
                job_gen: 0,
                job: None,
            }),
            cv: std::sync::Condvar::new(),
            slots: Mutex::new(Vec::new()),
            active_token: std::sync::atomic::AtomicU64::new(0),
            active_cols: std::sync::atomic::AtomicUsize::new(0),
            active_row_bytes: std::sync::atomic::AtomicUsize::new(0),
            active_dtype: Mutex::new(QuantType::E4M3),
            cancel_token: std::sync::atomic::AtomicU64::new(0),
            ready_mask: std::sync::atomic::AtomicU64::new(0),
            next_batch_idx: std::sync::atomic::AtomicUsize::new(0),
            workers_done: std::sync::atomic::AtomicUsize::new(0),
            n_lanes: std::sync::atomic::AtomicUsize::new(0),
        });
        let hk_cpus = crate::cpu_pool::reserved_housekeeping_cpus();
        let mut workers = Vec::with_capacity(2);
        for (i, name) in ["engram-prefetch-0", "engram-prefetch-1"]
            .into_iter()
            .enumerate()
        {
            let worker_inner = Arc::clone(&inner);
            let pin_cpu = (!hk_cpus.is_empty()).then(|| hk_cpus[i % hk_cpus.len()]);
            if let Ok(h) = std::thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    if let Some(cpu) = pin_cpu {
                        crate::cpu_pool::pin_current_thread_to_cpu(cpu);
                    }
                    Self::run(worker_inner, i);
                })
            {
                workers.push(h);
            }
        }
        inner
            .n_lanes
            .store(workers.len(), std::sync::atomic::Ordering::Release);
        Self {
            inner,
            next_token: std::sync::atomic::AtomicU64::new(0),
            workers,
        }
    }

    pub(crate) fn run(inner: Arc<EngramPrefetchInner>, _lane: usize) {
        let mut seen_gen = 0u64;
        loop {
            let (job, cur_gen) = {
                let mut st = inner.mu.lock().expect("engram prefetch mu");
                while !st.shutdown && (st.job.is_none() || st.job_gen == seen_gen) {
                    st = inner.cv.wait(st).expect("engram prefetch cv");
                }
                if st.shutdown {
                    return;
                }
                let cur_gen = st.job_gen;
                seen_gen = cur_gen;
                let Some(job) = st.job.clone() else {
                    continue;
                };
                (job, cur_gen)
            };
            let n_batches = job.batches.len();
            let slot_arcs: Vec<Arc<Mutex<Vec<u8>>>> = {
                let mut sg = inner.slots.lock().expect("engram slots");
                while sg.len() < n_batches {
                    sg.push(Arc::new(Mutex::new(Vec::new())));
                }
                sg[..n_batches].to_vec()
            };
            loop {
                if inner
                    .cancel_token
                    .load(std::sync::atomic::Ordering::Acquire)
                    >= job.token
                {
                    break;
                }
                let bi = inner
                    .next_batch_idx
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if bi >= n_batches {
                    break;
                }
                let ids = &job.batches[bi];
                let need_bytes = ids.len() * job.row_bytes;
                {
                    let mut buf = slot_arcs[bi].lock().expect("engram slot buf");
                    if buf.len() != need_bytes {
                        buf.resize(need_bytes, 0);
                    }
                    if need_bytes > 0 {
                        gather_raw_rows_direct_or_slice(
                            &job.data,
                            job.direct.as_ref(),
                            job.row_bytes,
                            ids,
                            &mut buf,
                        );
                    }
                }
                if bi < 64 {
                    inner
                        .ready_mask
                        .fetch_or(1u64 << bi, std::sync::atomic::Ordering::Release);
                }
                let _g = inner.mu.lock().expect("engram prefetch mu");
                inner.cv.notify_all();
            }
            let n_lanes = inner.n_lanes.load(std::sync::atomic::Ordering::Acquire);
            if inner
                .workers_done
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                + 1
                >= n_lanes
            {
                let mut st = inner.mu.lock().expect("engram prefetch mu");
                if st.job_gen == cur_gen {
                    st.busy = false;
                    st.job = None;
                }
                inner.cv.notify_all();
            }
        }
    }

    pub(crate) fn start(
        &self,
        data: bytes::Bytes,
        direct: Option<(Arc<std::fs::File>, u64)>,
        dtype: QuantType,
        cols: usize,
        row_bytes: usize,
        batches: &[Vec<u32>],
    ) -> Option<u64> {
        if self.workers.is_empty() {
            return None;
        }
        let tok = self
            .next_token
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        let mut st = self.inner.mu.lock().expect("engram prefetch mu");
        if st.busy {
            let prev = self
                .inner
                .active_token
                .load(std::sync::atomic::Ordering::Acquire);
            if prev > 0 {
                self.inner
                    .cancel_token
                    .fetch_max(prev, std::sync::atomic::Ordering::AcqRel);
            }
            while st.busy {
                st = self.inner.cv.wait(st).expect("engram prefetch cv");
            }
        }
        self.inner
            .ready_mask
            .store(0, std::sync::atomic::Ordering::Release);
        self.inner
            .next_batch_idx
            .store(0, std::sync::atomic::Ordering::Release);
        self.inner
            .workers_done
            .store(0, std::sync::atomic::Ordering::Release);
        self.inner
            .active_cols
            .store(cols, std::sync::atomic::Ordering::Release);
        self.inner
            .active_row_bytes
            .store(row_bytes, std::sync::atomic::Ordering::Release);
        *self.inner.active_dtype.lock().expect("engram dtype") = dtype;
        self.inner
            .active_token
            .store(tok, std::sync::atomic::Ordering::Release);
        st.job_gen = st.job_gen.wrapping_add(1);
        st.busy = true;
        st.job = Some(Arc::new(EngramPrefetchJob {
            token: tok,
            data,
            direct,
            row_bytes,
            batches: batches.to_vec(),
        }));
        self.inner.cv.notify_all();
        Some(tok)
    }

    pub(crate) fn cancel(&self, token: u64) {
        if self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire)
            == token
        {
            self.inner
                .cancel_token
                .fetch_max(token, std::sync::atomic::Ordering::AcqRel);
            let _g = self.inner.mu.lock().expect("engram prefetch mu");
            self.inner.cv.notify_all();
        }
    }

    pub(crate) fn take_slice(
        &self,
        token: u64,
        batch_idx: usize,
        row_start: usize,
        row_count: usize,
    ) -> Result<Option<(DeviceBuffer, usize, usize)>> {
        if self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire)
            != token
            || self
                .inner
                .cancel_token
                .load(std::sync::atomic::Ordering::Acquire)
                >= token
        {
            return Ok(None);
        }
        let is_ready = |bi: usize, busy: bool| -> bool {
            if bi < 64 {
                (self
                    .inner
                    .ready_mask
                    .load(std::sync::atomic::Ordering::Acquire)
                    & (1u64 << bi))
                    != 0
            } else {
                !busy
            }
        };
        if batch_idx >= 64 || !is_ready(batch_idx, true) {
            let mut st = self.inner.mu.lock().expect("engram prefetch mu");
            while !is_ready(batch_idx, st.busy) {
                if self
                    .inner
                    .cancel_token
                    .load(std::sync::atomic::Ordering::Acquire)
                    >= token
                    || (!st.busy && st.job.is_none())
                {
                    return Ok(None);
                }
                st = self.inner.cv.wait(st).expect("engram prefetch cv");
            }
        }
        let cols = self
            .inner
            .active_cols
            .load(std::sync::atomic::Ordering::Acquire);
        let row_bytes = self
            .inner
            .active_row_bytes
            .load(std::sync::atomic::Ordering::Acquire);
        let dtype = *self.inner.active_dtype.lock().expect("engram dtype");
        let slot_arc = {
            let sg = self.inner.slots.lock().expect("engram slots");
            sg.get(batch_idx).cloned()
        };
        let Some(slot_arc) = slot_arc else {
            return Ok(None);
        };
        let buf = slot_arc.lock().expect("engram slot buf");
        let byte_start = row_start.saturating_mul(row_bytes);
        let byte_end = (row_start + row_count).saturating_mul(row_bytes);
        if cols == 0 || row_bytes == 0 || row_count == 0 || byte_end > buf.len() {
            return Ok(None);
        }
        let dev = upload_packed_rows_and_dequant(
            dtype,
            row_count,
            cols,
            row_bytes,
            &buf[byte_start..byte_end],
        )?;
        Ok(Some((dev, row_count, cols)))
    }
}

impl Drop for EngramPrefetcher {
    fn drop(&mut self) {
        let tok = self
            .inner
            .active_token
            .load(std::sync::atomic::Ordering::Acquire);
        if tok > 0 {
            self.inner
                .cancel_token
                .fetch_max(tok, std::sync::atomic::Ordering::AcqRel);
        }
        {
            let mut st = self.inner.mu.lock().expect("engram prefetch mu");
            st.shutdown = true;
            st.job = None;
            self.inner.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
