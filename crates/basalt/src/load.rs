//! Loading a pack's weights into a [`ComputeBackend`] and describing its
//! tokenizer.
//!
//! Weight names follow the pack's tensor names without the `.weight` /
//! `.bias` suffix: `blk.3.attn_output`, `output_norm`, `token_embd`. The
//! two 3-D MLA projections are split into one 2-D weight per head
//! (`blk.3.attn_k_b.h7` is `[kv_lora, key_nope]`, `blk.3.attn_v_b.h7` is
//! `[value_dim, kv_lora]`), so the absorbed attention runs with plain
//! projections. Every routed expert is three matrices plus its FP32 scales:
//! `blk.5.experts.31.gate`, `.up`, `.down` (NVFP4, zero-copy) and
//! `blk.5.experts.31.scales` (`[s_gate, s_up, s_down, 0]`).

use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;
use engine_core::{ComputeBackend, QuantType, Result, WeightData};

use crate::Pack;

/// Weights the loader skipped (the vision tower and the drafter live in
/// their own sections and are not engine weights).
pub struct LoadReport {
    pub tensors: usize,
    pub expert_matrices: usize,
    pub bytes_mapped: u64,
}

/// Anonymous memory buffer backed by `mmap(MAP_ANONYMOUS)` so we control page
/// placement (NUMA first-touch per half-matrix) and avoid 2 MiB THP collapsing
/// across the NUMA split boundary.
#[cfg(target_os = "linux")]
struct AnonMmap {
    ptr: *mut u8,
    len: usize,
}

#[cfg(target_os = "linux")]
unsafe impl Send for AnonMmap {}
#[cfg(target_os = "linux")]
unsafe impl Sync for AnonMmap {}

#[cfg(target_os = "linux")]
impl AsRef<[u8]> for AnonMmap {
    fn as_ref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for AnonMmap {
    #[allow(clippy::needless_range_loop)]
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Unmap strictly interior 4 KiB PTEs from a read-only file `mmap` range so Linux
/// `POSIX_FADV_DONTNEED` can immediately reclaim duplicate file page cache instead
/// of skipping `folio_mapped` pages and forcing anonymous RAM into swap.
/// Because `[ceil(addr/4096)*4096, floor((addr+len)/4096)*4096)` is strictly interior,
/// disjoint worker byte ranges never overlap on a boundary page.
#[cfg(target_os = "linux")]
fn release_mapped_interior_pages(addr: usize, len: usize) {
    const PAGE: usize = 4096;
    let aligned_start = (addr + PAGE - 1) & !(PAGE - 1);
    let aligned_end = (addr + len) & !(PAGE - 1);
    if aligned_end > aligned_start {
        unsafe {
            libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_end - aligned_start,
                libc::MADV_DONTNEED,
            );
        }
    }
}

const PAGE_ALIGN: usize = 4096;

#[inline]
const fn align_up_4k(x: usize) -> usize {
    (x + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1)
}

/// Parse a Linux sysfs CPU list like `"0-21,44-65"` into deduplicated primary
/// physical CPU IDs (one logical thread per physical core via `thread_siblings_list`).
#[cfg(target_os = "linux")]
fn parse_node_cpus(node: usize) -> Vec<usize> {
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
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for cpu in all {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let primary = std::fs::read_to_string(&sib_path)
            .ok()
            .and_then(|s| {
                s.trim()
                    .split([',', '-'])
                    .next()
                    .and_then(|tok| tok.parse::<usize>().ok())
            })
            .unwrap_or(cpu);
        if seen.insert(primary) {
            out.push(cpu);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn pin_thread_to_cpu(cpu: usize) {
    if cpu >= libc::CPU_SETSIZE as usize {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(target_os = "linux")]
fn evict_section_page_cache(
    addr: usize,
    len: usize,
    path: &std::path::Path,
    file_off: u64,
    file_bytes: u64,
) {
    if len > 0 {
        release_mapped_interior_pages(addr, len);
    }
    if let Ok(f) = std::fs::File::open(path) {
        use std::os::unix::io::AsRawFd;
        unsafe {
            libc::posix_fadvise(
                f.as_raw_fd(),
                file_off as libc::off_t,
                file_bytes as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
}

/// Detect the NUMA node attached to GPU0's PCIe root complex (`P-1e`) so
/// single-socket / non-striped host expert staging pins pages locally for max DMA BW.
#[cfg(target_os = "linux")]
fn detect_gpu_numa_node() -> usize {
    if let Ok(v) = std::env::var("LK_GPU_NUMA_NODE") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n;
        }
    }
    if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
        let mut devs: Vec<std::path::PathBuf> =
            entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        devs.sort();
        for p in devs {
            let Ok(vendor) = std::fs::read_to_string(p.join("vendor")) else {
                continue;
            };
            if vendor.trim().eq_ignore_ascii_case("0x10de") {
                if let Ok(nn) = std::fs::read_to_string(p.join("numa_node")) {
                    if let Ok(n) = nn.trim().parse::<i32>() {
                        if n >= 0 {
                            return n as usize;
                        }
                    }
                }
            }
        }
    }
    0
}

impl Pack {
    /// Total byte size of the pack's `"experts"` section (`0` if absent).
    pub fn experts_section_bytes(&self) -> usize {
        self.file
            .section("experts")
            .map(|s| s.bytes as usize)
            .unwrap_or(0)
    }

    /// File byte `(offset, length)` of one expert inside the `.basalt` file,
    /// used by Tier-3 SSD offload to advise `POSIX_FADV_DONTNEED` after cold reads.
    pub fn expert_file_range(&self, blk_layer: usize, expert: usize) -> Option<(u64, u64)> {
        let sec = self.file.section("experts")?;
        let layer = self.experts_layout.iter().find(|l| l.layer == blk_layer)?;
        let (rel, bytes, _, _, _) = layer.expert_spec(expert);
        Some((sec.offset + layer.offset + rel, bytes))
    }

    /// Advise the OS to release clean file page cache for the `"experts"` section
    /// after experts have been copied into VRAM / exclusive anonymous RAM slots.
    pub fn advise_experts_dontneed(&self) {
        #[cfg(target_os = "linux")]
        if let Some(sec) = self.file.section("experts") {
            // Unmap clean file-backed mmap PTEs first so `posix_fadvise(DONTNEED)` can
            // actually evict the page-cache folios instead of skipping mapped pages.
            let (addr, len) = self
                .file
                .section_bytes("experts")
                .map(|s| (s.as_ptr() as usize, s.len()))
                .unwrap_or((0, 0));
            evict_section_page_cache(addr, len, self.file.path(), sec.offset, sec.bytes);
        }
    }

    /// Copy the routed experts (78 GiB) from the file mapping into anonymous
    /// memory in parallel across NUMA nodes.
    ///
    /// On dual-socket Linux machines, the first half of every matrix's rows
    /// (`gate[0..n/2]`, `up[0..n/2]`, `down[0..n/2]`) is first-touched by
    /// threads pinned to NUMA node 0, and the second half by threads pinned to
    /// NUMA node 1 (with `MADV_NOHUGEPAGE` so 4 KiB pages stay strictly local
    /// to their socket). This doubles multi-socket CPU DRAM bandwidth for every
    /// single missed expert (even when only 1 expert misses) and cuts staging
    /// wall time by ~6-10x.
    pub fn stage_experts_in_ram(&mut self) -> Result<usize> {
        let src = self.file.section_bytes("experts")?;
        let len = src.len();
        let n_expert = self.expert_count();
        // Stage each expert blob on a 4 KiB page boundary using its exact
        // `expert_spec(e)` offset & byte length so variable-width `# experts v8`
        // STQ packs are never padded to `max_blob_bytes` or read out-of-stride.
        let mut blobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut staged_offsets: Vec<Vec<usize>> = Vec::with_capacity(self.experts_layout.len());
        let mut dst_len = len;
        if !self.experts_layout.is_empty() {
            blobs.reserve(self.experts_layout.len() * n_expert);
            let mut cur_dst = 0usize;
            for layer in &self.experts_layout {
                let base = layer.offset as usize;
                let mut layer_offs = Vec::with_capacity(n_expert);
                for e in 0..n_expert {
                    let (rel_in_layer, blob_bytes, _, _, _) = layer.expert_spec(e);
                    let src_at = base + rel_in_layer as usize;
                    let bb = blob_bytes as usize;
                    if src_at + bb > len {
                        return Err(engine_core::EngineError::Format(format!(
                            "stage_experts_in_ram: layer {} expert {e} [{src_at}, +{bb}) exceeds experts section ({len} bytes)",
                            layer.layer
                        )));
                    }
                    // Never let an expert blob straddle a 256 MiB (`PIN_CHUNK`) boundary so
                    // chunked parallel `cudaHostRegister` (`register_host_memory_sync`) always
                    // keeps every blob inside a single registered DMA segment.
                    const PIN_CHUNK: usize = 256 << 20;
                    let aligned_bb = align_up_4k(bb);
                    if aligned_bb > 0
                        && aligned_bb <= PIN_CHUNK
                        && (cur_dst >> 28) != ((cur_dst + aligned_bb - 1) >> 28)
                    {
                        cur_dst = ((cur_dst >> 28) + 1) << 28;
                    }
                    let dst_at = cur_dst;
                    layer_offs.push(dst_at);
                    blobs.push((src_at, dst_at, bb));
                    cur_dst += aligned_bb;
                }
                staged_offsets.push(layer_offs);
            }
            dst_len = cur_dst;
        }
        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    dst_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr != libc::MAP_FAILED {
                unsafe {
                    libc::madvise(ptr, dst_len, libc::MADV_NOHUGEPAGE);
                }
                let dst_addr = ptr as usize;
                let src_addr = src.as_ptr() as usize;
                let node0 = parse_node_cpus(0);
                let node1 = parse_node_cpus(1);
                let is_uniform_non_stq = self.experts_layout.iter().all(|l| {
                    l.per_expert.is_empty()
                        && l.gu_type < 192
                        && l.gu_type == l.up_type
                        && l.gu_type == l.d_type
                });
                let gu_type = self.experts_layout.first().map(|l| l.gu_type).unwrap_or(40);
                let n_ff = self
                    .kv(match self.arch.as_str() {
                        "deepseek41" => "deepseek41.expert_feed_forward_length",
                        "qwen4exp" => "qwen4exp.expert_feed_forward_length",
                        _ => "hy_v4_flash.expert_feed_forward_length",
                    })
                    .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
                    .unwrap_or(1536) as usize;
                let n_in = self
                    .kv(match self.arch.as_str() {
                        "deepseek41" => "deepseek41.embedding_length",
                        "qwen4exp" => "qwen4exp.embedding_length",
                        _ => "hy_v4_flash.expert_latent_length",
                    })
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1536) as usize;
                let dtype = crate::ggml_type_to_quant(gu_type);
                let split_dims = dtype.and_then(|dt| {
                    let bpb = dt.bytes_per_block()?;
                    let row = |n: usize| n / dt.block_size() * bpb;
                    let gu_rows = n_ff * row(n_in);
                    let gu_half = (n_ff / 2) * row(n_in);
                    let d_rows = n_in * row(n_ff);
                    let d_half = (n_in / 2) * row(n_ff);
                    (gu_half.is_multiple_of(4096) && d_half.is_multiple_of(4096))
                        .then_some((gu_rows, gu_half, d_rows, d_half))
                });
                let split_ok = is_uniform_non_stq
                    && gu_type == 40
                    && !node0.is_empty()
                    && !node1.is_empty()
                    && !self.experts_layout.is_empty()
                    && split_dims.is_some();
                if split_ok {
                    let (gu_rows, gu_half, d_rows, d_half) = split_dims.unwrap();
                    let blobs = Arc::new(blobs);
                    let workers_per_node = node0.len().min(node1.len()).clamp(1, 16);
                    std::thread::scope(|s| {
                        for side in 0..2usize {
                            let cpus = if side == 0 { &node0 } else { &node1 };
                            for wi in 0..workers_per_node {
                                let cpu = cpus[wi % cpus.len()];
                                let blobs = Arc::clone(&blobs);
                                s.spawn(move || {
                                    pin_thread_to_cpu(cpu);
                                    // Strictly bind anonymous first-touch pages to this socket's
                                    // NUMA node (MPOL_BIND = 2) so heavy file page cache on Node 1
                                    // triggers local clean-cache reclaim instead of silently
                                    // spilling 39 GiB of experts across QPI onto the remote socket.
                                    let mask: libc::c_ulong = 1u64 << side;
                                    unsafe {
                                        libc::syscall(
                                            libc::SYS_set_mempolicy,
                                            2i32, // MPOL_BIND
                                            &mask as *const libc::c_ulong,
                                            64usize,
                                        );
                                    }
                                    let total = blobs.len();
                                    let start = wi * total / workers_per_node;
                                    let end = (wi + 1) * total / workers_per_node;
                                    for &(src_at, dst_at, bb) in &blobs[start..end] {
                                        let ranges: [(usize, usize); 3] = if side == 0 {
                                            [
                                                (0, gu_half),
                                                (gu_rows, gu_half),
                                                (2 * gu_rows, d_half),
                                            ]
                                        } else {
                                            let tail_end = bb;
                                            let d_start = 2 * gu_rows + d_half;
                                            [
                                                (gu_half, gu_rows - gu_half),
                                                (gu_rows + gu_half, gu_rows - gu_half),
                                                (d_start, tail_end.saturating_sub(d_start)),
                                            ]
                                        };
                                        for (rel_off, sz) in ranges {
                                            if sz > 0
                                                && src_at + rel_off + sz <= len
                                                && dst_at + rel_off + sz <= dst_len
                                            {
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        (src_addr + src_at + rel_off) as *const u8,
                                                        (dst_addr + dst_at + rel_off) as *mut u8,
                                                        sz,
                                                    );
                                                }
                                                release_mapped_interior_pages(
                                                    src_addr + src_at + rel_off,
                                                    sz,
                                                );
                                            }
                                        }
                                    }
                                });
                            }
                        }
                    });
                    let _ = d_rows;
                } else if !blobs.is_empty() {
                    let blobs = Arc::new(blobs);
                    if !node0.is_empty() && !node1.is_empty() {
                        // Dual-socket whole-expert NUMA striping: even blobs on Node 0,
                        // odd blobs on Node 1 so DRAM bandwidth doubles without splitting
                        // variable-width STQ / MXFP4 blobs across QPI.
                        let workers_per_node = node0.len().min(node1.len()).clamp(1, 16);
                        std::thread::scope(|s| {
                            for side in 0..2usize {
                                let cpus = if side == 0 { &node0 } else { &node1 };
                                for wi in 0..workers_per_node {
                                    let cpu = cpus[wi % cpus.len()];
                                    let blobs = Arc::clone(&blobs);
                                    s.spawn(move || {
                                        pin_thread_to_cpu(cpu);
                                        let mask: libc::c_ulong = 1u64 << side;
                                        unsafe {
                                            libc::syscall(
                                                libc::SYS_set_mempolicy,
                                                2i32, // MPOL_BIND
                                                &mask as *const libc::c_ulong,
                                                64usize,
                                            );
                                        }
                                        let mut idx = side + wi * 2;
                                        let step = workers_per_node * 2;
                                        while idx < blobs.len() {
                                            let (src_at, dst_at, bb) = blobs[idx];
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    (src_addr + src_at) as *const u8,
                                                    (dst_addr + dst_at) as *mut u8,
                                                    bb,
                                                );
                                            }
                                            release_mapped_interior_pages(src_addr + src_at, bb);
                                            idx += step;
                                        }
                                    });
                                }
                            }
                        });
                    } else {
                        let gpu_node = detect_gpu_numa_node();
                        let gpu_cpus = parse_node_cpus(gpu_node);
                        let nthr = if !gpu_cpus.is_empty() {
                            gpu_cpus.len().clamp(1, 32)
                        } else {
                            std::thread::available_parallelism()
                                .map(|n| n.get().min(32))
                                .unwrap_or(8)
                        };
                        std::thread::scope(|s| {
                            for t in 0..nthr {
                                let blobs = Arc::clone(&blobs);
                                let cpu_opt = gpu_cpus.get(t % gpu_cpus.len().max(1)).copied();
                                let total = blobs.len();
                                let start = t * total / nthr;
                                let end = (t + 1) * total / nthr;
                                s.spawn(move || {
                                    if let Some(cpu) = cpu_opt {
                                        pin_thread_to_cpu(cpu);
                                        if gpu_node < 64 {
                                            let mask: libc::c_ulong = 1u64 << gpu_node;
                                            unsafe {
                                                libc::syscall(
                                                    libc::SYS_set_mempolicy,
                                                    2i32, // MPOL_BIND
                                                    &mask as *const libc::c_ulong,
                                                    64usize,
                                                );
                                            }
                                        }
                                    }
                                    for &(src_at, dst_at, bb) in &blobs[start..end] {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                (src_addr + src_at) as *const u8,
                                                (dst_addr + dst_at) as *mut u8,
                                                bb,
                                            );
                                        }
                                        release_mapped_interior_pages(src_addr + src_at, bb);
                                    }
                                });
                            }
                        });
                    }
                } else {
                    let gpu_node = detect_gpu_numa_node();
                    let gpu_cpus = parse_node_cpus(gpu_node);
                    let nthr = if !gpu_cpus.is_empty() {
                        gpu_cpus.len().clamp(1, 32)
                    } else {
                        std::thread::available_parallelism()
                            .map(|n| n.get().min(32))
                            .unwrap_or(8)
                    };
                    std::thread::scope(|s| {
                        for t in 0..nthr {
                            let cpu_opt = gpu_cpus.get(t % gpu_cpus.len().max(1)).copied();
                            let start = t * len / nthr;
                            let end = (t + 1) * len / nthr;
                            s.spawn(move || {
                                if let Some(cpu) = cpu_opt {
                                    pin_thread_to_cpu(cpu);
                                    if gpu_node < 64 {
                                        let mask: libc::c_ulong = 1u64 << gpu_node;
                                        unsafe {
                                            libc::syscall(
                                                libc::SYS_set_mempolicy,
                                                2i32, // MPOL_BIND
                                                &mask as *const libc::c_ulong,
                                                64usize,
                                            );
                                        }
                                    }
                                }
                                const CHUNK: usize = 64 << 20;
                                let mut cur = start;
                                while cur < end {
                                    let next = (cur + CHUNK).min(end);
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            (src_addr + cur) as *const u8,
                                            (dst_addr + cur) as *mut u8,
                                            next - cur,
                                        );
                                    }
                                    release_mapped_interior_pages(src_addr + cur, next - cur);
                                    cur = next;
                                }
                            });
                        }
                    });
                }
                self.experts_ram = Some(Bytes::from_owner(AnonMmap {
                    ptr: ptr as *mut u8,
                    len: dst_len,
                }));
                self.staged_expert_offsets = staged_offsets;
                // Unmap remaining mmap PTEs first (`folio_mapped` blocks `POSIX_FADV_DONTNEED`),
                // then drop the now-duplicate 78 GiB `experts` file page cache.
                release_mapped_interior_pages(src_addr, len);
                if let Some(sec) = self.file.section("experts") {
                    if let Ok(f) = std::fs::File::open(self.file.path()) {
                        use std::os::unix::io::AsRawFd;
                        unsafe {
                            libc::posix_fadvise(
                                f.as_raw_fd(),
                                sec.offset as libc::off_t,
                                sec.bytes as libc::off_t,
                                libc::POSIX_FADV_DONTNEED,
                            );
                        }
                    }
                }
                return Ok(dst_len);
            }
        }
        let mut v = vec![0u8; dst_len];
        if !blobs.is_empty() {
            for &(src_at, dst_at, bb) in &blobs {
                v[dst_at..dst_at + bb].copy_from_slice(&src[src_at..src_at + bb]);
            }
        } else {
            v.copy_from_slice(src);
        }
        self.experts_ram = Some(bytes::Bytes::from(v));
        self.staged_expert_offsets = staged_offsets;
        Ok(dst_len)
    }

    /// File range `(abs_file_offset, tensor_rel_offset, byte_len)` of the pack's
    /// Engram (`"engram"` section) or PLE (`per_layer_token_embd.weight` in `"gguf"`) table.
    fn engram_or_ple_range(&self) -> Option<(u64, u64, usize)> {
        if let Some(sec) = self.file.section("engram") {
            if sec.bytes > 0 {
                return Some((sec.offset, 0, sec.bytes as usize));
            }
        }
        if let Some(t) = self.tensors.get("per_layer_token_embd.weight") {
            if t.bytes > 0 {
                let sec_name = t.section.as_deref().unwrap_or("gguf");
                if let Some(sec) = self.file.section(sec_name) {
                    if t.offset
                        .checked_add(t.bytes)
                        .is_some_and(|e| e <= sec.bytes)
                    {
                        return Some((sec.offset + t.offset, t.offset, t.bytes as usize));
                    }
                }
            }
        }
        None
    }

    /// Total disk byte size of the pack's Engram or PLE table (`0` if absent).
    pub fn engram_or_ple_bytes(&self) -> u64 {
        self.engram_or_ple_range()
            .map(|(_, _, len)| len as u64)
            .unwrap_or(0)
    }

    /// Copy the Engram / PLE table into anonymous memory in parallel: its
    /// rows are read at random, which through a cold file mapping is a disk
    /// read per page. Returns the bytes staged.
    pub fn stage_engram_in_ram(&mut self) -> Result<usize> {
        let Some((file_off, rel_off, len)) = self.engram_or_ple_range() else {
            return Err(engine_core::EngineError::Format(
                "pack has no engram or PLE table".into(),
            ));
        };
        let mapped = self.file.mapped();
        let src = &mapped[file_off as usize..file_off as usize + len];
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
                // Spread the Engram / PLE table evenly across all online NUMA nodes
                // before parallel copy threads fault in pages (doubles memory BW on
                // dual-socket hosts; silently ignored if unsupported or single-node).
                if let Ok(online) = std::fs::read_to_string("/sys/devices/system/node/online") {
                    let mut mask = 0u64;
                    for part in online.trim().split(',') {
                        if let Some((a, b)) = part.split_once('-') {
                            if let (Ok(lo), Ok(hi)) = (a.parse::<u32>(), b.parse::<u32>()) {
                                for n in lo..=hi.min(63) {
                                    mask |= 1u64 << n;
                                }
                            }
                        } else if let Ok(n) = part.parse::<u32>() {
                            if n < 64 {
                                mask |= 1u64 << n;
                            }
                        }
                    }
                    if mask.count_ones() >= 2 {
                        const MPOL_INTERLEAVE: libc::c_int = 3;
                        unsafe {
                            let _ = libc::syscall(
                                libc::SYS_mbind,
                                ptr,
                                len,
                                MPOL_INTERLEAVE,
                                &mask as *const u64,
                                64usize,
                                0u32,
                            );
                        }
                    }
                }
                let src_addr = src.as_ptr() as usize;
                let dst_addr = ptr as usize;
                let nthr = std::thread::available_parallelism()
                    .map(|n| n.get().min(16))
                    .unwrap_or(8);
                std::thread::scope(|s| {
                    for t in 0..nthr {
                        let start = t * len / nthr;
                        let end = (t + 1) * len / nthr;
                        s.spawn(move || {
                            const CHUNK: usize = 64 << 20;
                            let mut cur = start;
                            while cur < end {
                                let next = (cur + CHUNK).min(end);
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        (src_addr + cur) as *const u8,
                                        (dst_addr + cur) as *mut u8,
                                        next - cur,
                                    );
                                }
                                release_mapped_interior_pages(src_addr + cur, next - cur);
                                cur = next;
                            }
                        });
                    }
                });
                self.engram_ram = Some(Bytes::from_owner(AnonMmap {
                    ptr: ptr as *mut u8,
                    len,
                }));
                self.engram_ram_offset = rel_off;
                evict_section_page_cache(src_addr, len, self.file.path(), file_off, len as u64);
                return Ok(len);
            }
        }
        let mut v = vec![0u8; len];
        v.copy_from_slice(src);
        self.engram_ram = Some(bytes::Bytes::from(v));
        self.engram_ram_offset = rel_off;
        Ok(len)
    }

    /// Spawn a background thread that sequentially warms the mapped `"engram"`
    /// (or Qwen4 PLE) range into Linux page cache while preserving global &
    /// per-NUMA-node free RAM headroom, avoiding startup delay and preventing
    /// `kswapd` from swapping anonymous Tier-2 expert RAM on dual-socket hosts.
    pub fn spawn_engram_warmer(&self) {
        if self.engram_ram.is_some() || self.ple_io == crate::PleIoMode::Direct {
            return;
        }
        let Some((sec_offset, _, sec_bytes)) = self.engram_or_ple_range() else {
            return;
        };
        if sec_bytes == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        {
            let min_numa_and_global_mem_free = || -> (usize, usize) {
                let global_free = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|txt| {
                        txt.lines()
                            .find(|l| l.starts_with("MemFree:"))
                            .and_then(|l| l.split_whitespace().nth(1))
                            .and_then(|kb| kb.parse::<usize>().ok())
                            .map(|kb| kb * 1024)
                    })
                    .unwrap_or(0);
                let mut min_node = usize::MAX;
                if let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") {
                    for ent in rd.flatten() {
                        let name = ent.file_name();
                        let ns = name.to_string_lossy();
                        if !ns.starts_with("node") || !ns[4..].bytes().all(|b| b.is_ascii_digit()) {
                            continue;
                        }
                        if let Ok(txt) = std::fs::read_to_string(ent.path().join("meminfo")) {
                            if let Some(kb) = txt
                                .lines()
                                .find(|l| l.contains("MemFree:"))
                                .and_then(|l| l.split("MemFree:").nth(1))
                                .and_then(|rest| rest.split_whitespace().next())
                                .and_then(|s| s.parse::<usize>().ok())
                            {
                                min_node = min_node.min(kb * 1024);
                            }
                        }
                    }
                }
                if min_node == usize::MAX {
                    min_node = global_free;
                }
                (min_node, global_free)
            };
            let global_headroom = 20usize << 30;
            let per_node_headroom = 8usize << 30;
            let (min_node_free, global_free) = min_numa_and_global_mem_free();
            let warm_len = if min_node_free <= per_node_headroom {
                0
            } else {
                global_free.saturating_sub(global_headroom).min(sec_bytes)
            };
            if warm_len < (4usize << 30) {
                return;
            }
            let Ok(file) = std::fs::File::open(self.file.path()) else {
                return;
            };
            let warm_cpus: Vec<usize> = {
                let n0 = parse_node_cpus(0);
                let n1 = parse_node_cpus(1);
                let gpu_node = detect_gpu_numa_node();
                if !n0.is_empty() && !n1.is_empty() {
                    let mut v = Vec::with_capacity(4);
                    // Avoid `host_cpu` (`n0[0]` when GPU0 is on node 0, else `n1[0]`) and
                    // spin-pool workers (`n0[2..]` / `n1[2..]`) so background warming never
                    // contends with CUDA dispatch or NUMA expert workers.
                    if n0.len() > 4 && n1.len() > 4 {
                        v.push(n0[1]);
                        v.push(n1[1]);
                        let other_zero = if gpu_node == 1 { n0[0] } else { n1[0] };
                        v.push(other_zero);
                    } else {
                        for &c in n0.iter().skip(1).rev() {
                            v.push(c);
                        }
                        for &c in n1.iter().skip(1).rev() {
                            v.push(c);
                        }
                        if v.is_empty() {
                            v.push(if gpu_node == 1 { n0[0] } else { n1[0] });
                        }
                    }
                    v
                } else {
                    Vec::new()
                }
            };
            let engram_gib = sec_bytes as f64 / 1073741824.0;
            let warm_gib = warm_len as f64 / 1073741824.0;
            let free_gib = global_free as f64 / 1073741824.0;
            let min_node_gib = min_node_free as f64 / 1073741824.0;
            tracing::info!(
                engram_gib,
                warm_gib,
                free_gib,
                min_node_gib,
                "spawning NUMA-balanced background engram page-cache warmer"
            );
            let n_warm_threads = 4usize.min(warm_len.div_ceil(64usize << 20).max(1));
            let file_arc = std::sync::Arc::new(file);
            let warm_cpus_arc = std::sync::Arc::new(warm_cpus);
            let stop_warm = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            for tid in 0..n_warm_threads {
                let file_t = std::sync::Arc::clone(&file_arc);
                let cpus_t = std::sync::Arc::clone(&warm_cpus_arc);
                let stop_t = std::sync::Arc::clone(&stop_warm);
                let _ = std::thread::Builder::new()
                    .name(format!("engram-warmer-{tid}"))
                    .spawn(move || {
                        use std::os::unix::io::AsRawFd;
                        let fd = file_t.as_raw_fd();
                        let chunk = 64usize << 20;
                        let n_chunks = warm_len.div_ceil(chunk);
                        if !cpus_t.is_empty() {
                            pin_thread_to_cpu(cpus_t[tid % cpus_t.len()]);
                        }
                        for (done_t, ci) in (tid..n_chunks).step_by(n_warm_threads).enumerate() {
                            if stop_t.load(std::sync::atomic::Ordering::Relaxed) {
                                break;
                            }
                            if done_t > 0 && done_t.is_multiple_of(4) {
                                // Re-check live global & per-NUMA MemFree every 256 MiB
                                // so background readahead halts before kswapd swaps out
                                // anonymous Tier-2 expert RAM.
                                let (mn, gf) = min_numa_and_global_mem_free();
                                if gf <= global_headroom || mn <= per_node_headroom {
                                    stop_t.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                            }
                            let off = ci * chunk;
                            let end = (off + chunk).min(warm_len);
                            unsafe {
                                libc::posix_fadvise(
                                    fd,
                                    (sec_offset + off as u64) as libc::off_t,
                                    (end - off) as libc::off_t,
                                    libc::POSIX_FADV_WILLNEED,
                                );
                            }
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        drop(file_t);
                    });
            }
        }
    }

    /// Advise the OS to use `MADV_RANDOM` on the mapped `"engram"` (or PLE) range so
    /// cold random 96-byte 3-gram lookups fault a single 4 KiB page instead of triggering
    /// Linux's 128 KiB (`32x`) readahead amplification storm.
    pub fn advise_engram_random(&self) {
        if self.engram_ram.is_some() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some((file_off, _, len)) = self.engram_or_ple_range() {
            let mapped = self.file.mapped();
            let start_off = file_off as usize;
            let end_off = start_off.saturating_add(len).min(mapped.len());
            if end_off > start_off {
                let slice = &mapped[start_off..end_off];
                const PAGE: usize = 4096;
                let base_addr = slice.as_ptr() as usize;
                let page_start = base_addr & !(PAGE - 1);
                let page_end = (base_addr + slice.len()) & !(PAGE - 1);
                if page_end > page_start {
                    unsafe {
                        libc::madvise(
                            page_start as *mut libc::c_void,
                            page_end - page_start,
                            libc::MADV_RANDOM,
                        );
                    }
                }
            }
        }
    }

    /// Advise the OS to drop file page cache & mmap PTEs for the `"engram"` (or PLE) range
    /// before allocating a large anonymous Tier-2 expert arena (prevents stale page
    /// cache from a prior run from starving a NUMA node and forcing swap-out).
    pub fn advise_engram_dontneed(&self) {
        if self.engram_ram.is_some() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some((file_off, _, len)) = self.engram_or_ple_range() {
            let mapped = self.file.mapped();
            let slice = &mapped[file_off as usize..file_off as usize + len];
            evict_section_page_cache(
                slice.as_ptr() as usize,
                slice.len(),
                self.file.path(),
                file_off,
                len as u64,
            );
        }
    }

    /// Size in bytes of a named `.basalt` section (`0` if absent).
    pub fn section_len(&self, name: &str) -> u64 {
        self.file.section(name).map(|s| s.bytes).unwrap_or(0)
    }

    /// Number of routed experts per MoE layer (`0` if the pack has no routed experts).
    pub fn expert_count(&self) -> usize {
        if self.experts_layout.is_empty() {
            return 0;
        }
        self.n_expert_hint
            .or_else(|| {
                let key = match self.arch.as_str() {
                    "deepseek41" => "deepseek41.expert_count",
                    "qwen4exp" => "qwen4exp.expert_count",
                    _ => "hy_v4_flash.expert_count",
                };
                self.kv(key)
                    .and_then(serde_json::Value::as_u64)
                    .map(|v| v as usize)
            })
            .unwrap_or(512)
    }

    /// Total number of routed experts across all MoE layers (e.g. `41 * 512 = 20,992`).
    pub fn total_routed_experts(&self) -> usize {
        self.experts_layout.len() * self.expert_count()
    }

    /// True when the pack's routed experts are uniform NVFP4 (`gu_type == 40`),
    /// which uses `stage_experts_in_ram` half-row NUMA striping + `NumaExpertPool`.
    pub fn has_nvfp4_experts(&self) -> bool {
        !self.experts_layout.is_empty()
            && self
                .experts_layout
                .iter()
                .all(|l| l.per_expert.is_empty() && l.gu_type == 40)
    }

    /// Every `(layer, expert)` pair in the pack, interleaved across layers.
    pub fn routed_expert_pairs(&self) -> Vec<(usize, usize)> {
        let n_expert = self.expert_count();
        if n_expert == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.experts_layout.len() * n_expert);
        for e in 0..n_expert {
            for layer in &self.experts_layout {
                out.push((layer.layer, e));
            }
        }
        out
    }

    /// Release the file page cache occupied by the read-only mmap `"experts"` section
    /// after all routed experts have been copied directly into GPU VRAM (i.e. when
    /// `stage_experts_in_ram` was skipped). Never touches `"gguf"`, `"dense"`, `"dfly"`,
    /// or `"engram"`, preserving host-mapped weights and freeing ~78 GiB of host RAM for
    /// the Engram page cache on 128 GB hosts.
    pub fn release_experts_page_cache(&self) -> usize {
        if self.experts_ram.is_some() {
            return 0;
        }
        let Ok(slice) = self.file.section_slice("experts") else {
            return 0;
        };
        if slice.is_empty() {
            return 0;
        }
        #[cfg(target_os = "linux")]
        {
            release_mapped_interior_pages(slice.as_ptr() as usize, slice.len());
            if let Some(sec) = self.file.section("experts") {
                if let Ok(f) = std::fs::File::open(self.file.path()) {
                    use std::os::unix::io::AsRawFd;
                    unsafe {
                        libc::posix_fadvise(
                            f.as_raw_fd(),
                            sec.offset as libc::off_t,
                            sec.bytes as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        );
                    }
                }
            }
            slice.len()
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// The staged experts as a shared buffer (to page-lock before loading).
    pub fn experts_ram(&self) -> Option<bytes::Bytes> {
        self.experts_ram.clone()
    }

    /// Load all non-expert trunk weights of a `qwen4exp` `.basalt` pack into
    /// `backend` using `Qwen4ForCausalLM`'s canonical HF-style names.
    fn load_qwen4exp_non_expert_weights(
        &self,
        backend: &dyn ComputeBackend,
        report: &mut LoadReport,
    ) -> Result<()> {
        use rayon::prelude::*;
        use std::collections::HashSet;

        let cfg = self.config()?;
        let q4 = cfg.model.qwen4.as_ref().ok_or_else(|| {
            engine_core::EngineError::Format("qwen4exp: missing qwen4 config".into())
        })?;
        let num_layers = cfg.model.num_layers;
        let load_mtp = q4.mtp_block && std::env::var_os("LK_NO_MTP").is_none();
        let head_dim = cfg.model.head_dim();
        let mut consumed: HashSet<String> = HashSet::new();

        // 1. Embeddings and PLE table (`gguf` section).
        if self.tensors.contains_key("token_embd.weight")
            || self
                .dense_index
                .get("token_embd.weight")
                .is_some_and(|r| r.kind != 0)
        {
            let w = self.tensor("token_embd.weight")?;
            report.bytes_mapped += w.data.len() as u64;
            backend.load_weight("model.embed_tokens", w)?;
            report.tensors += 1;
            consumed.insert("token_embd.weight".to_string());
        }
        if self.tensors.contains_key("per_layer_token_embd.weight") {
            let w = self.tensor("per_layer_token_embd.weight")?;
            report.bytes_mapped += w.data.len() as u64;
            backend.load_weight("model.ple_table", w)?;
            report.tensors += 1;
            consumed.insert("per_layer_token_embd.weight".to_string());
        }

        // 2. Output head (`head_i8` row-scaled int8 -> Q8_0, else dense/gguf `output.weight`).
        if let Some(hi8) = self.meta.get("head_i8") {
            if self.file.section("head_i8").is_some() {
                let in_dim = hi8
                    .get("in")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| engine_core::EngineError::Format("head_i8: missing in".into()))?
                    as usize;
                let out_dim = hi8
                    .get("out")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        engine_core::EngineError::Format("head_i8: missing out".into())
                    })? as usize;
                let scales_offset = hi8
                    .get("scales_offset")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        engine_core::EngineError::Format("head_i8: missing scales_offset".into())
                    })? as usize;
                if in_dim != cfg.model.hidden_size || out_dim != cfg.model.vocab_size {
                    return Err(engine_core::EngineError::Format(format!(
                        "head_i8: shape [{out_dim}, {in_dim}] != [{}, {}]",
                        cfg.model.vocab_size, cfg.model.hidden_size
                    )));
                }
                let sec = self.file.section_bytes("head_i8")?;
                let codes_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
                    engine_core::EngineError::Format("head_i8: size overflow".into())
                })?;
                let scales_len = out_dim.checked_mul(4).ok_or_else(|| {
                    engine_core::EngineError::Format("head_i8: scales overflow".into())
                })?;
                if codes_len > sec.len()
                    || scales_offset
                        .checked_add(scales_len)
                        .is_none_or(|end| end > sec.len())
                {
                    return Err(engine_core::EngineError::Format(
                        "head_i8: codes or scales exceed section bounds".into(),
                    ));
                }
                let q8 = quantize_row_i8_f32scale_to_q8_0(
                    &sec[..codes_len],
                    &sec[scales_offset..scales_offset + scales_len],
                    out_dim,
                    in_dim,
                )?;
                report.bytes_mapped += q8.len() as u64;
                backend.load_weight(
                    "lm_head",
                    WeightData::new(vec![out_dim, in_dim], QuantType::Q8_0, Bytes::from(q8))?,
                )?;
                report.tensors += 1;
                consumed.insert("output.weight".to_string());
            }
        }

        // 3. Hyper-connection matrices (`hc_fp8` E4M3FN + BF16 row scales, merged with `hc_*_inject` into Q8_0).
        if let Some(hcf_map) = self
            .meta
            .get("hc_fp8")
            .and_then(|v| v.get("tensors"))
            .and_then(serde_json::Value::as_object)
        {
            if self.file.section("hc_fp8").is_some() {
                let sec = self.file.section_bytes("hc_fp8")?;
                struct HcJob {
                    dst_name: String,
                    rows: usize,
                    cols: usize,
                    codes_off: usize,
                    scales_off: usize,
                    extra_f32: Option<(Vec<f32>, usize)>,
                }
                let parse_hc = |key: &str| -> Result<Option<(usize, usize, usize, usize)>> {
                    let Some(ent) = hcf_map.get(key) else {
                        return Ok(None);
                    };
                    let rows = ent
                        .get("rows")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!("hc_fp8[{key}]: missing rows"))
                        })? as usize;
                    let cols = ent
                        .get("cols")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!("hc_fp8[{key}]: missing cols"))
                        })? as usize;
                    let codes = ent
                        .get("codes")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "hc_fp8[{key}]: missing codes"
                            ))
                        })? as usize;
                    let scales = ent
                        .get("scales")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "hc_fp8[{key}]: missing scales"
                            ))
                        })? as usize;
                    Ok(Some((rows, cols, codes, scales)))
                };

                let hc_layers = num_layers + usize::from(load_mtp);
                let mut jobs: Vec<HcJob> = Vec::with_capacity(hc_layers * 4 + 5);
                for (src_k, dst_k) in [
                    ("output_hc_down.weight", "model.hc_head.down"),
                    ("output_hc_up.weight", "model.hc_head.up"),
                ] {
                    if let Some((rows, cols, codes_off, scales_off)) = parse_hc(src_k)? {
                        jobs.push(HcJob {
                            dst_name: dst_k.to_string(),
                            rows,
                            cols,
                            codes_off,
                            scales_off,
                            extra_f32: None,
                        });
                        consumed.insert(src_k.to_string());
                    }
                }
                for l in 0..hc_layers {
                    let mut specs: Vec<(&str, &str, &str, &str)> = vec![
                        (
                            "hc_attn",
                            "hc_attn_down.weight",
                            "hc_attn_inject.weight",
                            "hc_attn_up.weight",
                        ),
                        (
                            "hc_ffn",
                            "hc_ffn_down.weight",
                            "hc_ffn_inject.weight",
                            "hc_ffn_up.weight",
                        ),
                    ];
                    if load_mtp && l == num_layers {
                        specs.push((
                            "nextn.hc_head",
                            "nextn.hc_head_down.weight",
                            "nextn.hc_head_inject.weight",
                            "nextn.hc_head_up.weight",
                        ));
                    }
                    for (tag, down_s, inj_s, up_s) in specs {
                        let down_k = format!("blk.{l}.{down_s}");
                        let inj_k = format!("blk.{l}.{inj_s}");
                        let up_k = format!("blk.{l}.{up_s}");
                        if let Some((rows, cols, codes_off, scales_off)) = parse_hc(&down_k)? {
                            let (dst_name, extra_f32) = if let Ok(inj_w) = self.tensor(&inj_k) {
                                let inj_rows = inj_w.shape[0];
                                let inj_cols = *inj_w.shape.get(1).unwrap_or(&0);
                                if inj_cols != cols {
                                    return Err(engine_core::EngineError::Format(format!(
                                        "{inj_k}: cols {inj_cols} != {down_k} cols {cols}"
                                    )));
                                }
                                let vals = gguf::dequant::dequantize_weight(&inj_w)?;
                                consumed.insert(inj_k);
                                (
                                    format!("model.layers.{l}.{tag}.down_inject"),
                                    Some((vals, inj_rows)),
                                )
                            } else {
                                (format!("model.layers.{l}.{tag}.down"), None)
                            };
                            jobs.push(HcJob {
                                dst_name,
                                rows,
                                cols,
                                codes_off,
                                scales_off,
                                extra_f32,
                            });
                            consumed.insert(down_k);
                        }
                        if let Some((rows, cols, codes_off, scales_off)) = parse_hc(&up_k)? {
                            jobs.push(HcJob {
                                dst_name: format!("model.layers.{l}.{tag}.up"),
                                rows,
                                cols,
                                codes_off,
                                scales_off,
                                extra_f32: None,
                            });
                            consumed.insert(up_k);
                        }
                    }
                }

                let converted: Result<Vec<(String, WeightData)>> = jobs
                    .par_iter()
                    .map(|job| {
                        let extra_ref = job.extra_f32.as_ref().map(|(v, r)| (v.as_slice(), *r));
                        let total_rows = job.rows + extra_ref.map_or(0, |(_, r)| r);
                        let q8 = quantize_hc_fp8_to_q8_0(
                            sec,
                            job.codes_off,
                            job.scales_off,
                            job.rows,
                            job.cols,
                            extra_ref,
                        )?;
                        let w = WeightData::new(
                            vec![total_rows, job.cols],
                            QuantType::Q8_0,
                            Bytes::from(q8),
                        )?;
                        Ok((job.dst_name.clone(), w))
                    })
                    .collect();
                for (name, w) in converted? {
                    report.bytes_mapped += w.data.len() as u64;
                    backend.load_weight(&name, w)?;
                    report.tensors += 1;
                }
            }
        }

        // 4. `dense_i8` trunk projections -> Q8_0 (prefer higher-precision `dense` pool when `kind != 0`).
        if let Some(di8_map) = self
            .meta
            .get("dense_i8")
            .and_then(|v| v.get("tensors"))
            .and_then(serde_json::Value::as_object)
        {
            if self.file.section("dense_i8").is_some() {
                let sec = self.file.section_bytes("dense_i8")?;
                struct DenseI8Job {
                    layer: usize,
                    tail: String,
                    offset: usize,
                    in_dim: usize,
                    out_dim: usize,
                    scales_offset: usize,
                }
                let mut keys: Vec<&String> = di8_map.keys().collect();
                keys.sort();
                let mut jobs: Vec<DenseI8Job> = Vec::new();
                for tname in keys {
                    if consumed.contains(tname) {
                        continue;
                    }
                    // Keep full-precision BF16/F32 copies in `dense` (e.g. QSA indexer projections).
                    if self.dense_index.get(tname).is_some_and(|r| r.kind != 0) {
                        continue;
                    }
                    let Some((layer, tail)) = parse_blk_layer_tail(tname) else {
                        continue;
                    };
                    if layer >= num_layers + usize::from(load_mtp) {
                        continue;
                    }
                    if load_mtp && layer == num_layers && tail.starts_with("indexer.") {
                        continue;
                    }
                    let ent = &di8_map[tname];
                    let scales_zero = ent
                        .get("scales_zero")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    if scales_zero != 0 {
                        return Err(engine_core::EngineError::UnsupportedArchitecture(format!(
                            "dense_i8[{tname}]: nonzero scales_zero={scales_zero} is not supported"
                        )));
                    }
                    let offset = ent
                        .get("offset")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "dense_i8[{tname}]: missing offset"
                            ))
                        })? as usize;
                    let in_dim = ent
                        .get("in")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "dense_i8[{tname}]: missing in"
                            ))
                        })? as usize;
                    let out_dim = ent
                        .get("out")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "dense_i8[{tname}]: missing out"
                            ))
                        })? as usize;
                    let scales_offset = ent
                        .get("scales_offset")
                        .and_then(serde_json::Value::as_u64)
                        .ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "dense_i8[{tname}]: missing scales_offset"
                            ))
                        })? as usize;
                    consumed.insert(tname.clone());
                    jobs.push(DenseI8Job {
                        layer,
                        tail: tail.to_string(),
                        offset,
                        in_dim,
                        out_dim,
                        scales_offset,
                    });
                }

                let converted: Result<Vec<Vec<(String, WeightData)>>> = jobs
                    .par_iter()
                    .map(|job| {
                        let codes_len = job.out_dim.checked_mul(job.in_dim).ok_or_else(|| {
                            engine_core::EngineError::Format("dense_i8: size overflow".into())
                        })?;
                        let scales_len = job.out_dim.checked_mul(4).ok_or_else(|| {
                            engine_core::EngineError::Format("dense_i8: scales overflow".into())
                        })?;
                        if job
                            .offset
                            .checked_add(codes_len)
                            .is_none_or(|end| end > sec.len())
                            || job
                                .scales_offset
                                .checked_add(scales_len)
                                .is_none_or(|end| end > sec.len())
                        {
                            return Err(engine_core::EngineError::Format(format!(
                                "dense_i8 blk.{}.{}: exceeds section bounds",
                                job.layer, job.tail
                            )));
                        }
                        let q8 = quantize_row_i8_f32scale_to_q8_0(
                            &sec[job.offset..job.offset + codes_len],
                            &sec[job.scales_offset..job.scales_offset + scales_len],
                            job.out_dim,
                            job.in_dim,
                        )?;
                        let w = WeightData::new(
                            vec![job.out_dim, job.in_dim],
                            QuantType::Q8_0,
                            Bytes::from(q8),
                        )?;
                        let is_rec = q4.is_recurrent(job.layer);
                        if !is_rec && job.tail == "attn_q" {
                            let exp_q = cfg.model.num_attention_heads * head_dim;
                            if job.out_dim == 2 * exp_q {
                                let (wq, wg) = split_interleaved_attn_q(&w, head_dim)?;
                                let lp = format!("model.layers.{}", job.layer);
                                return Ok(vec![
                                    (format!("{lp}.self_attn.q_proj"), wq),
                                    (format!("{lp}.self_attn.gate_proj"), wg),
                                ]);
                            } else if job.out_dim != exp_q {
                                return Err(engine_core::EngineError::Format(format!(
                                    "dense_i8 blk.{}.attn_q: out_dim {} is neither {exp_q} nor {}",
                                    job.layer,
                                    job.out_dim,
                                    2 * exp_q
                                )));
                            }
                        }
                        let Some(dst) = qwen4_map_layer_tail(job.layer, &job.tail, is_rec) else {
                            return Ok(Vec::new());
                        };
                        Ok(vec![(dst, w)])
                    })
                    .collect();
                for group in converted? {
                    for (name, w) in group {
                        report.bytes_mapped += w.data.len() as u64;
                        backend.load_weight(&name, w)?;
                        report.tensors += 1;
                    }
                }
            }
        }

        // 5. Remaining `dense.index` (`kind != 0`) and `meta.tensors` entries.
        let mut remaining: Vec<String> = self
            .dense_index
            .iter()
            .filter(|(k, r)| r.kind != 0 && !consumed.contains(*k))
            .map(|(k, _)| k.clone())
            .chain(
                self.tensors
                    .keys()
                    .filter(|k| !consumed.contains(*k))
                    .cloned(),
            )
            .collect();
        remaining.sort();
        remaining.dedup();
        for name in remaining {
            if let Some((layer, tail)) = parse_blk_layer_tail(&name) {
                if layer >= num_layers + usize::from(load_mtp) {
                    continue;
                }
                if load_mtp && layer == num_layers && tail.starts_with("indexer.") {
                    continue;
                }
                let raw_shape = self.raw_tensor_shape(&name)?;
                let w = self.tensor(&name)?;
                let is_rec = q4.is_recurrent(layer);
                let lp = format!("model.layers.{layer}");
                if tail == "ple_conv1d" && raw_shape.len() == 3 && raw_shape[1] == 1 {
                    let norm_w =
                        WeightData::new(vec![raw_shape[0], raw_shape[2]], w.dtype, w.data.clone())?;
                    report.bytes_mapped += norm_w.data.len() as u64;
                    backend.load_weight(&format!("{lp}.ple.conv1d"), norm_w)?;
                    report.tensors += 1;
                    continue;
                }
                if !is_rec && tail == "attn_q" && w.shape.len() == 2 {
                    let exp_q = cfg.model.num_attention_heads * head_dim;
                    if w.shape[0] == 2 * exp_q {
                        let (wq, wg) = split_interleaved_attn_q(&w, head_dim)?;
                        report.bytes_mapped += (wq.data.len() + wg.data.len()) as u64;
                        backend.load_weight(&format!("{lp}.self_attn.q_proj"), wq)?;
                        backend.load_weight(&format!("{lp}.self_attn.gate_proj"), wg)?;
                        report.tensors += 2;
                        continue;
                    } else if w.shape[0] != exp_q {
                        return Err(engine_core::EngineError::Format(format!(
                            "blk.{layer}.attn_q: rows {} is neither {exp_q} nor {}",
                            w.shape[0],
                            2 * exp_q
                        )));
                    }
                }
                if is_rec && tail == "attn_qkv_gate" && w.shape.len() == 2 {
                    let n_qkv = q4.ssm_num_k_heads * q4.ssm_d_state * 2
                        + q4.ssm_num_v_heads * q4.ssm_d_state;
                    if w.shape[0] > n_qkv {
                        let wqkv = w.rows(0, n_qkv)?;
                        let wgate = w.rows(n_qkv, w.shape[0])?;
                        report.bytes_mapped += (wqkv.data.len() + wgate.data.len()) as u64;
                        backend.load_weight(&format!("{lp}.linear_attn.qkv_proj"), wqkv)?;
                        backend.load_weight(&format!("{lp}.linear_attn.gate_proj"), wgate)?;
                        report.tensors += 2;
                        continue;
                    }
                }
                if is_rec && tail == "ssm_beta_alpha" && w.shape.len() == 2 {
                    let h = q4.ssm_num_v_heads;
                    if w.shape[0] > h {
                        let wb = w.rows(0, h)?;
                        let wa = w.rows(h, w.shape[0])?;
                        report.bytes_mapped += (wb.data.len() + wa.data.len()) as u64;
                        backend.load_weight(&format!("{lp}.linear_attn.beta_proj"), wb)?;
                        backend.load_weight(&format!("{lp}.linear_attn.alpha_proj"), wa)?;
                        report.tensors += 2;
                        continue;
                    }
                }
                if let Some(dst) = qwen4_map_layer_tail(layer, tail, is_rec) {
                    report.bytes_mapped += w.data.len() as u64;
                    backend.load_weight(&dst, w)?;
                    report.tensors += 1;
                }
                continue;
            }
            if let Some(dst) = qwen4_map_global_name(&name) {
                let w = self.tensor(&name)?;
                report.bytes_mapped += w.data.len() as u64;
                backend.load_weight(dst, w)?;
                report.tensors += 1;
            }
        }
        Ok(())
    }

    /// Load every engine weight of the pack into `backend`.
    pub fn load_weights(&self, backend: &dyn ComputeBackend) -> Result<LoadReport> {
        let mut report = LoadReport {
            tensors: 0,
            expert_matrices: 0,
            bytes_mapped: 0,
        };
        if self.arch == "qwen4exp" {
            self.load_qwen4exp_non_expert_weights(backend, &mut report)?;
        } else {
            let mut names: Vec<&String> = self.tensors.keys().collect();
            names.sort();
            for name in names {
                let t = &self.tensors[name];
                let (stem, kind) = split_suffix(name);
                if name == "per_layer_token_embd.weight" {
                    // Engram table (hy4flash: E4M3; deepseek41: IQ4_NL/Q5_K/Q6_K/MXFP4/MXFP8), mapped zero-copy
                    let w = self.tensor(name)?;
                    backend.load_weight("per_layer_token_embd", w)?;
                    report.tensors += 1;
                    continue;
                }
                if t.shape.len() == 3 {
                    // [innermost, middle, groups/heads]: one contiguous [middle, innermost] block per slice
                    let (d0, d1, n_grp) = (
                        t.shape[0] as usize,
                        t.shape[1] as usize,
                        t.shape[2] as usize,
                    );
                    let base = self.tensor_bytes(name)?;
                    let dtype = crate::ggml_type_to_quant_for_tensor(t.type_id, &self.arch, name)
                        .ok_or_else(|| {
                        engine_core::EngineError::UnsupportedArchitecture(format!(
                            "{name}: type {}",
                            t.type_id
                        ))
                    })?;
                    let bpb = dtype.bytes_per_block().unwrap() * (d0 / dtype.block_size());
                    let block = d1 * bpb;
                    if self.arch == "deepseek41" && kind == "attn_output_a" {
                        for g in 0..n_grp {
                            let data = base.slice(g * block..(g + 1) * block);
                            let w = WeightData::new(vec![d1, d0], dtype, data)?;
                            backend.load_weight(&format!("{stem}.g{g}"), w)?;
                            report.tensors += 1;
                        }
                    } else {
                        // the whole tensor as [heads * middle, innermost] rows (fused kernels)
                        backend.load_weight(
                            &stem,
                            WeightData::new(vec![n_grp * d1, d0], dtype, base.clone())?,
                        )?;
                        for h in 0..n_grp {
                            let data = base.slice(h * block..(h + 1) * block);
                            let w = WeightData::new(vec![d1, d0], dtype, data)?;
                            backend.load_weight(&format!("{stem}.h{h}"), w)?;
                            report.tensors += 1;
                        }
                    }
                    continue;
                }
                let w = self.tensor(name)?;
                report.bytes_mapped += w.data.len() as u64;
                if self.arch == "deepseek41" {
                    // Real DeepSeek-V4.1-Flash checkpoints store `blk.{l}.attn_output_a.weight`
                    // as a 2-D `[G * r_o, d_g]` matrix (`[8192, 4096]` row-major). Split it into
                    // `G` contiguous `[r_o, d_g]` group views `blk.{l}.attn_output_a.g{g}`.
                    if kind == "attn_output_a" && w.shape.len() == 2 {
                        let n_grp = self
                            .kv("deepseek41.attention.output_group_count")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(8) as usize;
                        let r_o = w.shape[0] / n_grp.max(1);
                        for g in 0..n_grp {
                            let part = w.rows(g * r_o, (g + 1) * r_o)?;
                            backend.load_weight(&format!("{stem}.g{g}"), part)?;
                            report.tensors += 1;
                        }
                        continue;
                    }
                    let force_f32 = kind == "engram_gate"
                        || kind == "hc_attn_base"
                        || kind == "hc_attn_scale"
                        || kind == "hc_ffn_base"
                        || kind == "hc_ffn_scale"
                        || kind == "attn_sinks"
                        || kind == "exp_probs_b"
                        || kind == "exp_probs_b_vl"
                        || kind.ends_with("_norm")
                        || kind == "k_norm";
                    if force_f32 && w.dtype != QuantType::F32 {
                        let f = gguf::dequant::dequantize_weight(&w)?;
                        let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
                        backend.load_weight(
                            &stem,
                            WeightData::new(w.shape, QuantType::F32, Bytes::from(bytes))?,
                        )?;
                    } else {
                        backend.load_weight(&stem, w)?;
                    }
                    report.tensors += 1;
                    continue;
                }
                backend.load_weight(&stem, w.clone())?;
                report.tensors += 1;
                // hy4flash hyper-connection mixer bases are one vector for both gates
                // ([pre | post]); hand each gate its half
                if kind == "hc_attn_base" || kind == "hc_ffn_base" {
                    let hc = w.shape[0] / 2;
                    let half = hc * 4;
                    let pre = WeightData::new(vec![hc], w.dtype, w.data.slice(0..half))?;
                    let post = WeightData::new(vec![hc], w.dtype, w.data.slice(half..2 * half))?;
                    backend.load_weight(&format!("{stem}.pre"), pre)?;
                    backend.load_weight(&format!("{stem}.post"), post)?;
                    report.tensors += 2;
                }
            }
        }
        // experts (v5 / v6 / v7 uniform AND v8 per-expert variable-width STQ PAIR1)
        if self.file.section("experts").is_some() {
            let n_expert = self.expert_count();
            let all = match self.experts_ram.clone() {
                Some(b) => b,
                None => self.file.section_slice("experts")?,
            };
            let n_ff = self
                .kv(match self.arch.as_str() {
                    "deepseek41" => "deepseek41.expert_feed_forward_length",
                    "qwen4exp" => "qwen4exp.expert_feed_forward_length",
                    _ => "hy_v4_flash.expert_feed_forward_length",
                })
                .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
                .unwrap_or(1536) as usize;
            let n_in = self
                .kv(match self.arch.as_str() {
                    "deepseek41" => "deepseek41.embedding_length",
                    "qwen4exp" => "qwen4exp.embedding_length",
                    _ => "hy_v4_flash.expert_latent_length",
                })
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1536) as usize;
            let mat_bytes = |dt: QuantType, rows: usize, cols: usize| -> Result<usize> {
                if let QuantType::StqPair1(n) = dt {
                    let ri = gguf::stq::stq_pair1_rate_idx(n).ok_or_else(|| {
                        engine_core::EngineError::Format(format!("bad STQ PAIR1 n={n}"))
                    })?;
                    return Ok(gguf::stq::stq_pair1_trellis_bytes(rows, cols, ri));
                }
                let bs = dt.block_size();
                let bpb = dt.bytes_per_block().ok_or_else(|| {
                    engine_core::EngineError::UnsupportedArchitecture(format!("expert dtype {dt}"))
                })?;
                Ok(rows * (cols / bs) * bpb)
            };

            let ones_scales: Bytes = Bytes::from(
                [1.0f32; 4]
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let staged = self.experts_ram.is_some();
            for (li, layer) in self.experts_layout.iter().enumerate() {
                for e in 0..n_expert {
                    let (rel_in_layer, blob_bytes, gu_type, up_type, d_type) = layer.expert_spec(e);
                    let at = if staged {
                        self.staged_expert_offsets
                            .get(li)
                            .and_then(|v| v.get(e))
                            .copied()
                            .ok_or_else(|| {
                                engine_core::EngineError::Format(format!(
                                    "blk.{}.experts.{e}: missing staged_expert_offsets entry",
                                    layer.layer
                                ))
                            })?
                    } else {
                        let off_u64 = layer.offset.checked_add(rel_in_layer).ok_or_else(|| {
                            engine_core::EngineError::Format(format!(
                                "blk.{}.experts.{e}: offset overflow",
                                layer.layer
                            ))
                        })?;
                        usize::try_from(off_u64).map_err(|_| {
                            engine_core::EngineError::Format(format!(
                                "blk.{}.experts.{e}: offset {off_u64} out of range",
                                layer.layer
                            ))
                        })?
                    };
                    let g_dt = crate::ggml_type_to_quant(gu_type).ok_or_else(|| {
                        engine_core::EngineError::UnsupportedArchitecture(format!(
                            "expert gate type {gu_type}"
                        ))
                    })?;
                    let u_dt = crate::ggml_type_to_quant(up_type).ok_or_else(|| {
                        engine_core::EngineError::UnsupportedArchitecture(format!(
                            "expert up type {up_type}"
                        ))
                    })?;
                    let d_dt = crate::ggml_type_to_quant(d_type).ok_or_else(|| {
                        engine_core::EngineError::UnsupportedArchitecture(format!(
                            "expert down type {d_type}"
                        ))
                    })?;
                    let g_len = mat_bytes(g_dt, n_ff, n_in)?;
                    let u_len = mat_bytes(u_dt, n_ff, n_in)?;
                    let d_len = mat_bytes(d_dt, n_in, n_ff)?;
                    let is_stq = matches!(g_dt, QuantType::StqPair1(_));
                    let has_nvfp4_tail = gu_type == 40;
                    let body_len = if is_stq {
                        g_len + u_len + d_len + gguf::stq::stq_pair1_tail_bytes(n_in, n_ff)
                    } else {
                        g_len + u_len + d_len
                    };
                    let expected_blob = body_len + if has_nvfp4_tail { 16 } else { 0 };
                    if expected_blob != blob_bytes as usize {
                        return Err(engine_core::EngineError::Format(format!(
                            "blk.{}.experts.{e}: layout blob_bytes={blob_bytes} != computed {expected_blob}",
                            layer.layer
                        )));
                    }
                    if at
                        .checked_add(expected_blob)
                        .is_none_or(|end| end > all.len())
                    {
                        return Err(engine_core::EngineError::Format(format!(
                            "blk.{}.experts.{e}: [{at}, +{expected_blob}) exceeds buffer ({})",
                            layer.layer,
                            all.len()
                        )));
                    }
                    let prefix = format!("blk.{}.experts.{e}", layer.layer);
                    backend.load_weight(
                        &format!("{prefix}.gate"),
                        WeightData::new(vec![n_ff, n_in], g_dt, all.slice(at..at + g_len))?,
                    )?;
                    backend.load_weight(
                        &format!("{prefix}.up"),
                        WeightData::new(
                            vec![n_ff, n_in],
                            u_dt,
                            all.slice(at + g_len..at + g_len + u_len),
                        )?,
                    )?;
                    backend.load_weight(
                        &format!("{prefix}.down"),
                        WeightData::new(
                            vec![n_in, n_ff],
                            d_dt,
                            all.slice(at + g_len + u_len..at + g_len + u_len + d_len),
                        )?,
                    )?;
                    // Contiguous upload/tier blob (includes trailing 6 F16 Hadamard vectors for STQ PAIR1)
                    backend.load_weight(
                        &format!("{prefix}.blob"),
                        WeightData::new(
                            vec![1, body_len],
                            QuantType::E4M3,
                            all.slice(at..at + body_len),
                        )?,
                    )?;
                    let scales_bytes = if has_nvfp4_tail {
                        all.slice(at + body_len..at + body_len + 16)
                    } else {
                        ones_scales.clone()
                    };
                    backend.load_weight(
                        &format!("{prefix}.scales"),
                        WeightData::new(vec![4], QuantType::F32, scales_bytes)?,
                    )?;
                    report.expert_matrices += 3;
                }
            }
        }
        backend.finish_loading()?;
        Ok(report)
    }

    /// True when the pack embeds a DSpark speculative drafter GGUF (`dspark/gguf` section).
    pub fn has_dspark(&self) -> bool {
        self.file.section("dspark/gguf").is_some()
    }

    /// Zero-copy slice of the embedded `dspark/gguf` drafter section.
    pub fn dspark_gguf_bytes(&self) -> Result<Bytes> {
        self.file.section_slice("dspark/gguf")
    }

    /// Parse and load the embedded `dspark/gguf` 3-stage speculative drafter into
    /// `backend` under `"dspark.*"`, keeping only `draft_experts` routed experts
    /// per stage (`0` = all). Fails closed on malformed GGUF headers/tensors.
    pub fn load_dspark_weights(
        &self,
        backend: &dyn ComputeBackend,
        draft_experts: usize,
        rank_override: Option<&[(usize, usize)]>,
    ) -> Result<(usize, u64)> {
        let bytes = self.dspark_gguf_bytes()?;
        let gf = gguf::GgufFile::from_bytes("dspark/gguf", bytes)?;
        let cfg = gguf::dspark::read_dspark_config(&gf)?;
        gguf::dspark::load_dspark_weights(&gf, &cfg, backend, draft_experts, rank_override)
    }

    /// True when the pack carries a DFly2 speculative drafter (`dfly` section + `meta.dfly2`).
    pub fn has_dfly(&self) -> bool {
        self.file.section("dfly").is_some() && self.meta.get("dfly2").is_some()
    }

    /// Load the DFly2 speculative drafter's BF16 safetensors from the `"dfly"`
    /// section into `backend` under `"dfly.*"`, quantizing heavy projections to
    /// Q4_0 (MLP + attention gate/output) and smaller projections to Q8_0 in
    /// parallel on the CPU (~0.55 GiB total on GPU0 vs 1.69 GiB BF16).
    /// Returns `(tensors_loaded, bytes_uploaded)`.
    #[allow(clippy::needless_range_loop)]
    pub fn load_dfly_weights(&self, backend: &dyn ComputeBackend) -> Result<(usize, u64)> {
        use rayon::prelude::*;
        let Some(dmeta) = self.meta.get("dfly2") else {
            return Ok((0, 0));
        };
        let sec = self.file.section_bytes("dfly")?;
        let layers = dmeta
            .get("layers")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        let tensors = dmeta
            .get("tensors")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| {
                engine_core::EngineError::Format("meta.dfly2: missing tensors".into())
            })?;
        let cfg = self.config()?;
        let hy4 =
            cfg.model.hy4.as_ref().ok_or_else(|| {
                engine_core::EngineError::Format("dfly2: missing hy4 config".into())
            })?;
        let kv_lora = hy4.kv_lora_rank;
        if hy4.key_length_mla < hy4.rope_dim {
            return Err(engine_core::EngineError::Format(format!(
                "dfly2: key_length_mla ({}) < rope_dim ({})",
                hy4.key_length_mla, hy4.rope_dim
            )));
        }
        let nope = hy4.key_length_mla - hy4.rope_dim;
        let val_dim = hy4.value_length_mla;

        let raw_slice = |key: &str| -> Result<(&[u8], Vec<usize>)> {
            let t = tensors
                .get(key)
                .ok_or_else(|| engine_core::EngineError::MissingWeight(format!("dfly2.{key}")))?;
            let off_u64 = t
                .get("offset")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    engine_core::EngineError::Format(format!("dfly2.{key}: no offset"))
                })?;
            let bytes_u64 = t
                .get("bytes")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    engine_core::EngineError::Format(format!("dfly2.{key}: no bytes"))
                })?;
            let off = usize::try_from(off_u64).map_err(|_| {
                engine_core::EngineError::Format(format!("dfly2.{key}: offset overflow"))
            })?;
            let bytes = usize::try_from(bytes_u64).map_err(|_| {
                engine_core::EngineError::Format(format!("dfly2.{key}: bytes overflow"))
            })?;
            let shape_arr = t
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    engine_core::EngineError::Format(format!("dfly2.{key}: no shape"))
                })?;
            if shape_arr.is_empty() {
                return Err(engine_core::EngineError::Format(format!(
                    "dfly2.{key}: empty shape"
                )));
            }
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                let d_u64 = dim.as_u64().ok_or_else(|| {
                    engine_core::EngineError::Format(format!(
                        "dfly2.{key}: invalid shape element {dim}"
                    ))
                })?;
                let d = usize::try_from(d_u64).map_err(|_| {
                    engine_core::EngineError::Format(format!(
                        "dfly2.{key}: shape dim {d_u64} out of range"
                    ))
                })?;
                shape.push(d);
            }
            let expected_bf16 = shape
                .iter()
                .try_fold(2usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    engine_core::EngineError::Format(format!(
                        "dfly2.{key}: byte size overflow for {shape:?}"
                    ))
                })?;
            if expected_bf16 != bytes {
                return Err(engine_core::EngineError::Format(format!(
                    "dfly2.{key}: shape {shape:?} expects {expected_bf16} BF16 bytes, got {bytes}"
                )));
            }
            let end = off.checked_add(bytes).ok_or_else(|| {
                engine_core::EngineError::Format(format!("dfly2.{key}: offset overflow"))
            })?;
            if end > sec.len() {
                return Err(engine_core::EngineError::Format(format!(
                    "dfly2.{key}: [{off}, +{bytes}) exceeds dfly section ({})",
                    sec.len()
                )));
            }
            Ok((&sec[off..end], shape))
        };

        #[derive(Clone, Copy)]
        enum TargetKind {
            F32,
            Q8_0,
            Q4_0,
            KvB,
        }
        let mut plan: Vec<(String, String, TargetKind)> = Vec::with_capacity(layers * 15 + 12);
        for i in 0..layers {
            plan.push((
                format!("{i}.input_layernorm.weight"),
                format!("dfly.{i}.input_layernorm"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.post_attention_layernorm.weight"),
                format!("dfly.{i}.post_attention_layernorm"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.self_attn.q_a_proj.weight"),
                format!("dfly.{i}.q_a"),
                TargetKind::Q8_0,
            ));
            plan.push((
                format!("{i}.self_attn.q_a_layernorm.weight"),
                format!("dfly.{i}.q_a_norm"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.self_attn.q_b_proj.weight"),
                format!("dfly.{i}.q_b"),
                TargetKind::Q8_0,
            ));
            plan.push((
                format!("{i}.self_attn.kv_a_proj_with_mqa.weight"),
                format!("dfly.{i}.kv_a"),
                TargetKind::Q8_0,
            ));
            plan.push((
                format!("{i}.self_attn.kv_a_layernorm.weight"),
                format!("dfly.{i}.kv_a_norm"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.self_attn.kv_b_proj.weight"),
                format!("dfly.{i}"),
                TargetKind::KvB,
            ));
            plan.push((
                format!("{i}.self_attn.learnable_sink_param"),
                format!("dfly.{i}.attn_sinks"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.self_attn.linear_gate.weight"),
                format!("dfly.{i}.attn_gate"),
                TargetKind::Q4_0,
            ));
            plan.push((
                format!("{i}.self_attn.o_proj.weight"),
                format!("dfly.{i}.attn_output"),
                TargetKind::Q4_0,
            ));
            plan.push((
                format!("{i}.self_attn.post_proj_norm.weight"),
                format!("dfly.{i}.post_proj_norm"),
                TargetKind::F32,
            ));
            plan.push((
                format!("{i}.mlp.gate_proj.weight"),
                format!("dfly.{i}.mlp_gate"),
                TargetKind::Q4_0,
            ));
            plan.push((
                format!("{i}.mlp.up_proj.weight"),
                format!("dfly.{i}.mlp_up"),
                TargetKind::Q4_0,
            ));
            plan.push((
                format!("{i}.mlp.down_proj.weight"),
                format!("dfly.{i}.mlp_down"),
                TargetKind::Q4_0,
            ));
        }
        plan.push((
            "mtp_fusion.enorm.weight".into(),
            "dfly.mtp_fusion.enorm".into(),
            TargetKind::F32,
        ));
        plan.push((
            "mtp_fusion.hnorm.weight".into(),
            "dfly.mtp_fusion.hnorm".into(),
            TargetKind::F32,
        ));
        plan.push((
            "mtp_fusion.eh_proj.weight".into(),
            "dfly.mtp_fusion.eh_proj".into(),
            TargetKind::Q8_0,
        ));
        plan.push((
            "mtp_fusion.gate".into(),
            "dfly.mtp_fusion.gate".into(),
            TargetKind::F32,
        ));
        plan.push((
            "hidden_correction.hidden_norm.weight".into(),
            "dfly.hc.hidden_norm".into(),
            TargetKind::F32,
        ));
        plan.push((
            "hidden_correction.embed_norm.weight".into(),
            "dfly.hc.embed_norm".into(),
            TargetKind::F32,
        ));
        plan.push((
            "hidden_correction.gate_proj.weight".into(),
            "dfly.hc.gate".into(),
            TargetKind::Q8_0,
        ));
        plan.push((
            "hidden_correction.up_proj.weight".into(),
            "dfly.hc.up".into(),
            TargetKind::Q8_0,
        ));
        plan.push((
            "hidden_correction.down_proj.weight".into(),
            "dfly.hc.down".into(),
            TargetKind::Q8_0,
        ));
        plan.push((
            "final_norm.weight".into(),
            "dfly.final_norm".into(),
            TargetKind::F32,
        ));
        plan.push((
            "confidence_head.proj.weight".into(),
            "dfly.conf.proj".into(),
            TargetKind::F32,
        ));
        plan.push((
            "confidence_head.proj.bias".into(),
            "dfly.conf.bias".into(),
            TargetKind::F32,
        ));

        // Prepare (convert/quantize) all tensors in parallel on CPU first.
        let prepared: Result<Vec<Vec<(String, WeightData)>>> = plan
            .par_iter()
            .map(|(src_key, dst_name, kind)| {
                let (raw, shape) = raw_slice(src_key)?;
                match kind {
                    TargetKind::F32 => {
                        let n = raw.len() / 2;
                        let mut out = vec![0u8; n * 4];
                        for i in 0..n {
                            let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                            let f = f32::from_bits((bits as u32) << 16);
                            out[4 * i..4 * i + 4].copy_from_slice(&f.to_le_bytes());
                        }
                        let w = WeightData::new(shape, QuantType::F32, Bytes::from(out))?;
                        Ok(vec![(dst_name.clone(), w)])
                    }
                    TargetKind::Q8_0 => {
                        if shape.len() != 2 || shape[1] == 0 || !shape[1].is_multiple_of(32) {
                            return Err(engine_core::EngineError::Format(format!(
                                "dfly2.{src_key}: expected 2D shape with cols divisible by 32, got {shape:?}"
                            )));
                        }
                        let (rows, cols) = (shape[0], shape[1]);
                        let q = quantize_bf16_to_q8_0(raw, rows, cols);
                        let w = WeightData::new(vec![rows, cols], QuantType::Q8_0, Bytes::from(q))?;
                        Ok(vec![(dst_name.clone(), w)])
                    }
                    TargetKind::Q4_0 => {
                        if shape.len() != 2 || shape[1] == 0 || !shape[1].is_multiple_of(32) {
                            return Err(engine_core::EngineError::Format(format!(
                                "dfly2.{src_key}: expected 2D shape with cols divisible by 32, got {shape:?}"
                            )));
                        }
                        let (rows, cols) = (shape[0], shape[1]);
                        let q = quantize_bf16_to_q4_0(raw, rows, cols);
                        let w = WeightData::new(vec![rows, cols], QuantType::Q4_0, Bytes::from(q))?;
                        Ok(vec![(dst_name.clone(), w)])
                    }
                    TargetKind::KvB => {
                        // kv_b_proj is [heads * (nope + val_dim), kv_lora] BF16.
                        // Split per head h into:
                        //   k_b[h]: transpose of W_k_nope[h] ([nope, kv_lora] -> [kv_lora, nope]) -> Q8_0
                        //   v_b[h]: W_v[h] ([val_dim, kv_lora]) -> Q8_0
                        if shape.len() != 2 {
                            return Err(engine_core::EngineError::Format(format!(
                                "dfly2.{src_key}: expected 2D kv_b shape, got {shape:?}"
                            )));
                        }
                        let (total_rows, cols) = (shape[0], shape[1]);
                        let per_head = nope + val_dim;
                        if per_head == 0
                            || nope == 0
                            || !nope.is_multiple_of(32)
                            || kv_lora == 0
                            || !kv_lora.is_multiple_of(32)
                            || cols != kv_lora
                            || !total_rows.is_multiple_of(per_head)
                        {
                            return Err(engine_core::EngineError::Format(format!(
                                "dfly2.{src_key}: unexpected kv_b shape {shape:?} (nope={nope}, val_dim={val_dim}, kv_lora={kv_lora})"
                            )));
                        }
                        let heads = total_rows / per_head;
                        let kb_row_bytes = (nope / 32) * 34;
                        let vb_row_bytes = (kv_lora / 32) * 34;
                        let mut kb_all = vec![0u8; heads * kv_lora * kb_row_bytes];
                        let mut vb_all = vec![0u8; heads * val_dim * vb_row_bytes];
                        let mut row_buf = vec![0f32; nope.max(kv_lora)];
                        for h in 0..heads {
                            let h_row_base = h * per_head;
                            // k_b[h]: [kv_lora, nope] = transpose of raw[h_row_base..+nope, 0..kv_lora]
                            for c in 0..kv_lora {
                                for d in 0..nope {
                                    let idx = ((h_row_base + d) * kv_lora + c) * 2;
                                    let bits = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
                                    row_buf[d] = f32::from_bits((bits as u32) << 16);
                                }
                                let dst = &mut kb_all[(h * kv_lora + c) * kb_row_bytes
                                    ..(h * kv_lora + c + 1) * kb_row_bytes];
                                quantize_f32_row_q8_0(&row_buf[..nope], dst);
                            }
                            // v_b[h]: [val_dim, kv_lora] = raw[h_row_base+nope..+val_dim, 0..kv_lora]
                            for v in 0..val_dim {
                                let src_row = (h_row_base + nope + v) * kv_lora * 2;
                                for c in 0..kv_lora {
                                    let bits = u16::from_le_bytes([
                                        raw[src_row + 2 * c],
                                        raw[src_row + 2 * c + 1],
                                    ]);
                                    row_buf[c] = f32::from_bits((bits as u32) << 16);
                                }
                                let dst = &mut vb_all[(h * val_dim + v) * vb_row_bytes
                                    ..(h * val_dim + v + 1) * vb_row_bytes];
                                quantize_f32_row_q8_0(&row_buf[..kv_lora], dst);
                            }
                        }
                        let kb_bytes = Bytes::from(kb_all);
                        let vb_bytes = Bytes::from(vb_all);
                        let mut out = Vec::with_capacity(2 + 2 * heads);
                        out.push((
                            format!("{dst_name}.attn_k_b"),
                            WeightData::new(
                                vec![heads * kv_lora, nope],
                                QuantType::Q8_0,
                                kb_bytes.clone(),
                            )?,
                        ));
                        let kb_head_bytes = kv_lora * kb_row_bytes;
                        for h in 0..heads {
                            out.push((
                                format!("{dst_name}.attn_k_b.h{h}"),
                                WeightData::new(
                                    vec![kv_lora, nope],
                                    QuantType::Q8_0,
                                    kb_bytes.slice(h * kb_head_bytes..(h + 1) * kb_head_bytes),
                                )?,
                            ));
                        }
                        out.push((
                            format!("{dst_name}.attn_v_b"),
                            WeightData::new(
                                vec![heads * val_dim, kv_lora],
                                QuantType::Q8_0,
                                vb_bytes.clone(),
                            )?,
                        ));
                        let vb_head_bytes = val_dim * vb_row_bytes;
                        for h in 0..heads {
                            out.push((
                                format!("{dst_name}.attn_v_b.h{h}"),
                                WeightData::new(
                                    vec![val_dim, kv_lora],
                                    QuantType::Q8_0,
                                    vb_bytes.slice(h * vb_head_bytes..(h + 1) * vb_head_bytes),
                                )?,
                            ));
                        }
                        Ok(out)
                    }
                }
            })
            .collect();

        let groups = prepared?;
        let mut count = 0usize;
        let mut total_bytes = 0u64;
        for group in groups {
            for (name, w) in group {
                // Avoid double-counting zero-VRAM per-head views (.hN) in total_bytes.
                if !name.contains(".attn_k_b.h") && !name.contains(".attn_v_b.h") {
                    total_bytes += w.data.len() as u64;
                }
                backend.load_weight(&name, w)?;
                count += 1;
            }
        }
        Ok((count, total_bytes))
    }

    /// The tokenizer as the GGUF metadata describes it.
    pub fn tokenizer_meta(&self) -> Result<gguf::TokenizerMeta> {
        let kv = |k: &str| self.kv(k);
        let strings = |v: Option<&serde_json::Value>| -> Option<Vec<String>> {
            v?.as_array()?
                .iter()
                .map(|s| s.as_str().map(String::from))
                .collect()
        };
        let ints = |v: Option<&serde_json::Value>| -> Option<Vec<i32>> {
            v?.as_array()?
                .iter()
                .map(|s| s.as_i64().map(|x| x as i32))
                .collect()
        };
        let chat_template = self
            .file
            .section("tokenizer/chat_template.jinja")
            .and_then(|_| self.tokenizer_file("chat_template.jinja").ok())
            .and_then(|b| String::from_utf8(b.to_vec()).ok())
            .or_else(|| kv("tokenizer.chat_template").and_then(|v| v.as_str().map(String::from)))
            .or_else(|| {
                let proto = kv("tokenizer.chat_protocol").and_then(|v| v.as_str());
                if proto == Some("qwen4") || self.arch == "qwen4exp" {
                    Some(DEFAULT_QWEN4_CHAT_TEMPLATE.to_string())
                } else {
                    None
                }
            });
        Ok(gguf::TokenizerMeta {
            model: kv("tokenizer.ggml.model")
                .and_then(|v| v.as_str())
                .unwrap_or("gpt2")
                .to_string(),
            tokens: strings(kv("tokenizer.ggml.tokens")).unwrap_or_default(),
            scores: Vec::new(),
            token_types: ints(kv("tokenizer.ggml.token_type")).unwrap_or_default(),
            merges: strings(kv("tokenizer.ggml.merges")).unwrap_or_default(),
            pre: kv("tokenizer.ggml.pre").and_then(|v| v.as_str().map(String::from)),
            bos_token_id: kv("tokenizer.ggml.bos_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            eos_token_id: kv("tokenizer.ggml.eos_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            pad_token_id: kv("tokenizer.ggml.padding_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            add_bos: kv("tokenizer.ggml.add_bos_token")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            add_eos: kv("tokenizer.ggml.add_eos_token")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            chat_template,
        })
    }
}

/// Clean-room Qwen4 ChatML Jinja2 template used when a `qwen4exp` `.basalt` pack
/// declares `tokenizer.chat_protocol = "qwen4"` without embedding a `.jinja` section.
const DEFAULT_QWEN4_CHAT_TEMPLATE: &str = r#"{%- if reasoning_effort is defined and reasoning_effort not in ['off', 'low', 'medium', 'high', 'xhigh'] -%}
{{ raise_exception('Invalid reasoning_effort: ' ~ reasoning_effort) }}
{%- endif -%}
{%- set has_system = messages and messages[0]['role'] == 'system' -%}
{%- if tools -%}
{{- '<|im_start|>system\n' -}}
{%- if has_system -%}
{{- messages[0]['content'] ~ '\n\n' -}}
{%- endif -%}
{{- '# Tools\n\nYou have access to the following functions:\n\n<tools>\n' -}}
{%- for tool in tools -%}
{{- (tool | tojson(ensure_ascii=False)) ~ '\n' -}}
{%- endfor -%}
{{- '</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call><|im_end|>\n' -}}
{%- elif has_system -%}
{{- '<|im_start|>system\n' ~ messages[0]['content'] ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- set ns = namespace(in_tool=false) -%}
{%- for message in messages -%}
{%- if loop.first and message['role'] == 'system' -%}
{%- elif message['role'] == 'tool' -%}
{%- if not ns.in_tool -%}
{{- '<|im_start|>user' -}}
{%- set ns.in_tool = true -%}
{%- endif -%}
{{- '\n<tool_response>\n' ~ message['content'] ~ '\n</tool_response>' -}}
{%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' -%}
{{- '<|im_end|>\n' -}}
{%- set ns.in_tool = false -%}
{%- endif -%}
{%- elif message['role'] == 'assistant' -%}
{{- '<|im_start|>assistant\n' -}}
{%- if message['reasoning_content'] is defined and message['reasoning_content'] -%}
{{- '<think>\n' ~ message['reasoning_content'] ~ '\n</think>\n\n' -}}
{%- endif -%}
{{- message['content'] or '' -}}
{%- if message['tool_calls'] is defined and message['tool_calls'] -%}
{%- for tc in message['tool_calls'] -%}
{%- set fn = tc['function'] if tc['function'] is defined else tc -%}
{%- if (loop.first and (message['content'] or '')) or not loop.first -%}
{{- '\n' -}}
{%- endif -%}
{{- '<tool_call>\n<function=' ~ fn['name'] ~ '>' -}}
{%- if fn['arguments'] is mapping -%}
{%- for k, v in fn['arguments'].items() -%}
{{- '\n<parameter=' ~ k ~ '>\n' -}}
{%- if v is string -%}
{{- v -}}
{%- else -%}
{{- v | tojson(ensure_ascii=False) -}}
{%- endif -%}
{{- '\n</parameter>' -}}
{%- endfor -%}
{%- endif -%}
{{- '\n</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' ~ message['role'] ~ '\n' ~ message['content'] ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if (enable_thinking is defined and not enable_thinking) or (reasoning_effort is defined and reasoning_effort == 'off') -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}"#;

/// Parse `"blk.<layer>.<tail>[.weight|.bias]"` into `(layer, tail)`.
fn parse_blk_layer_tail(name: &str) -> Option<(usize, &str)> {
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    let rest = stem.strip_prefix("blk.")?;
    let (ls, tail) = rest.split_once('.')?;
    let layer: usize = ls.parse().ok()?;
    Some((layer, tail))
}

fn qwen4_map_global_name(name: &str) -> Option<&'static str> {
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    match stem {
        "token_embd" => Some("model.embed_tokens"),
        "per_layer_token_embd" => Some("model.ple_table"),
        "output" => Some("lm_head"),
        "output_norm" => Some("model.norm"),
        "output_hc_norm" => Some("model.hc_head.norm"),
        "output_hc_down" => Some("model.hc_head.down"),
        "output_hc_up" => Some("model.hc_head.up"),
        _ => None,
    }
}

fn qwen4_map_layer_tail(layer: usize, tail: &str, is_recurrent: bool) -> Option<String> {
    let p = format!("model.layers.{layer}");
    let suffix = match tail {
        "attn_qkv" if is_recurrent => "linear_attn.qkv_proj",
        "attn_gate" if is_recurrent => "linear_attn.gate_proj",
        "attn_qkv" => "self_attn.qkv_proj",
        "attn_gate" => "self_attn.gate_proj",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "attn_v_norm" => "self_attn.v_norm",
        "attn_output" => "self_attn.o_proj",
        "ssm_beta" => "linear_attn.beta_proj",
        "ssm_alpha" => "linear_attn.alpha_proj",
        "ssm_a" => "linear_attn.a_log",
        "ssm_dt" => "linear_attn.dt_bias",
        "ssm_conv1d" => "linear_attn.conv1d",
        "ssm_norm" => "linear_attn.norm",
        "ssm_out" => "linear_attn.out_proj",
        "hc_attn_norm" => "hc_attn.norm",
        "hc_attn_down_inject" => "hc_attn.down_inject",
        "hc_attn_down" => "hc_attn.down",
        "hc_attn_inject" => "hc_attn.inject",
        "hc_attn_up" => "hc_attn.up",
        "hc_ffn_norm" => "hc_ffn.norm",
        "hc_ffn_down_inject" => "hc_ffn.down_inject",
        "hc_ffn_down" => "hc_ffn.down",
        "hc_ffn_inject" => "hc_ffn.inject",
        "hc_ffn_up" => "hc_ffn.up",
        "ple_key" => "ple.key_proj",
        "ple_value" => "ple.value_proj",
        "ple_norm_key" => "ple.norm_key",
        "ple_norm_query" => "ple.norm_query",
        "ple_norm_conv" => "ple.norm_conv",
        "ple_conv1d" => "ple.conv1d",
        "indexer.q_proj" => "self_attn.indexer.q_proj",
        "indexer.k_proj" => "self_attn.indexer.k_proj",
        "indexer.q_norm" => "self_attn.indexer.q_norm",
        "indexer.k_norm" => "self_attn.indexer.k_norm",
        "ffn_gate_inp" => "mlp.gate",
        "ffn_gate_shexp" => "mlp.shared_expert.gate_proj",
        "ffn_up_shexp" => "mlp.shared_expert.up_proj",
        "ffn_down_shexp" => "mlp.shared_expert.down_proj",
        "ffn_gate_inp_shexp" => "mlp.shared_expert_gate",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "nextn.eh_proj" => "nextn.eh_proj",
        "nextn.enorm" => "nextn.enorm",
        "nextn.hnorm" => "nextn.hnorm",
        "nextn.hc_head_norm" => "nextn.hc_head.norm",
        "nextn.hc_head_down_inject" => "nextn.hc_head.down_inject",
        "nextn.hc_head_down" => "nextn.hc_head.down",
        "nextn.hc_head_inject" => "nextn.hc_head.inject",
        "nextn.hc_head_up" => "nextn.hc_head.up",
        _ => return None,
    };
    Some(format!("{p}.{suffix}"))
}

/// Split per-head interleaved `[q_h(head_dim) | gate_h(head_dim)]` packed rows
/// into separate `q_proj` and `gate_proj` tensors without dequantization.
fn split_interleaved_attn_q(w: &WeightData, head_dim: usize) -> Result<(WeightData, WeightData)> {
    if w.shape.len() != 2 || head_dim == 0 {
        return Err(engine_core::EngineError::Format(format!(
            "attn_q split: invalid shape {:?} head_dim={head_dim}",
            w.shape
        )));
    }
    let (rows, cols) = (w.shape[0], w.shape[1]);
    if !rows.is_multiple_of(2 * head_dim) {
        return Err(engine_core::EngineError::Format(format!(
            "attn_q split: rows {rows} not divisible by 2*head_dim ({})",
            2 * head_dim
        )));
    }
    let heads = rows / (2 * head_dim);
    let bs = w.dtype.block_size();
    let bpb = w.dtype.bytes_per_block().unwrap_or(0);
    let row_bytes = if bpb > 0 { (cols / bs) * bpb } else { cols * 4 };
    if w.data.len() < rows * row_bytes {
        return Err(engine_core::EngineError::Format(
            "attn_q split: weight buffer shorter than expected".into(),
        ));
    }
    let src = &w.data[..rows * row_bytes];
    let mut q = Vec::with_capacity(heads * head_dim * row_bytes);
    let mut g = Vec::with_capacity(heads * head_dim * row_bytes);
    for h in 0..heads {
        let rq = h * 2 * head_dim;
        q.extend_from_slice(&src[rq * row_bytes..(rq + head_dim) * row_bytes]);
        g.extend_from_slice(&src[(rq + head_dim) * row_bytes..(rq + 2 * head_dim) * row_bytes]);
    }
    Ok((
        WeightData::new(vec![heads * head_dim, cols], w.dtype, Bytes::from(q))?,
        WeightData::new(vec![heads * head_dim, cols], w.dtype, Bytes::from(g))?,
    ))
}

/// Decode one OCP FP8 `E4M3FN` byte to `f32`.
#[inline]
fn e4m3fn_to_f32(b: u8) -> f32 {
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (mant as f32) * (1.0f32 / 512.0f32);
    }
    let scale = ((1u32 << (exp - 1)) as f32) * (1.0f32 / 64.0f32);
    sign * (1.0f32 + (mant as f32) * 0.125f32) * scale
}

/// Convert row-scaled `int8 [rows][cols]` + `fp32 [rows]` scales into ggml `Q8_0` blocks.
fn quantize_row_i8_f32scale_to_q8_0(
    codes: &[u8],
    scales_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(engine_core::EngineError::Format(format!(
            "row_i8 -> Q8_0: cols {cols} must be a positive multiple of 32"
        )));
    }
    if codes.len() < rows * cols || scales_bytes.len() < rows * 4 {
        return Err(engine_core::EngineError::Format(
            "row_i8 -> Q8_0: buffer shorter than rows*cols / rows*4".into(),
        ));
    }
    let row_out = (cols / 32) * 34;
    let mut out = vec![0u8; rows * row_out];
    out.par_chunks_mut(row_out)
        .enumerate()
        .for_each(|(r, dst)| {
            let s = f32::from_le_bytes(scales_bytes[4 * r..4 * r + 4].try_into().unwrap());
            let crow = &codes[r * cols..(r + 1) * cols];
            let mut vals = vec![0f32; cols];
            for (v, &c) in vals.iter_mut().zip(crow) {
                *v = (c as i8 as f32) * s;
            }
            quantize_f32_row_q8_0(&vals, dst);
        });
    Ok(out)
}

/// Convert `hc_fp8` (`E4M3FN [rows][cols]` + `BF16 [rows]` scales) — optionally
/// followed by extra FP32 rows (e.g. `hc_*_inject` `[hc, cols]`) — into ggml `Q8_0`.
fn quantize_hc_fp8_to_q8_0(
    sec: &[u8],
    codes_off: usize,
    scales_off: usize,
    rows: usize,
    cols: usize,
    extra_f32: Option<(&[f32], usize)>,
) -> Result<Vec<u8>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(engine_core::EngineError::Format(format!(
            "hc_fp8 -> Q8_0: cols {cols} must be a positive multiple of 32"
        )));
    }
    let codes_len = rows
        .checked_mul(cols)
        .ok_or_else(|| engine_core::EngineError::Format("hc_fp8: size overflow".into()))?;
    let scales_len = rows
        .checked_mul(2)
        .ok_or_else(|| engine_core::EngineError::Format("hc_fp8: scales overflow".into()))?;
    if codes_off + codes_len > sec.len() || scales_off + scales_len > sec.len() {
        return Err(engine_core::EngineError::Format(
            "hc_fp8: codes or scales exceed section bounds".into(),
        ));
    }
    let extra_rows = extra_f32.map_or(0, |(_, r)| r);
    let total_rows = rows + extra_rows;
    let row_out = (cols / 32) * 34;
    let mut out = vec![0u8; total_rows * row_out];
    let mut row_buf = vec![0f32; cols];
    for r in 0..rows {
        let s_bits = u16::from_le_bytes([sec[scales_off + 2 * r], sec[scales_off + 2 * r + 1]]);
        let s = f32::from_bits((s_bits as u32) << 16);
        let crow = &sec[codes_off + r * cols..codes_off + (r + 1) * cols];
        for (v, &c) in row_buf.iter_mut().zip(crow) {
            *v = e4m3fn_to_f32(c) * s;
        }
        quantize_f32_row_q8_0(&row_buf, &mut out[r * row_out..(r + 1) * row_out]);
    }
    if let Some((extra, erows)) = extra_f32 {
        for r in 0..erows {
            quantize_f32_row_q8_0(
                &extra[r * cols..(r + 1) * cols],
                &mut out[(rows + r) * row_out..(rows + r + 1) * row_out],
            );
        }
    }
    Ok(out)
}

/// Quantize one row of FP32 values (`len % 32 == 0`) to ggml Q8_0 blocks.
fn quantize_f32_row_q8_0(vals: &[f32], dst: &mut [u8]) {
    let nb = vals.len() / 32;
    for b in 0..nb {
        let v = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &x in v {
            amax = amax.max(x.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let out_b = &mut dst[b * 34..(b + 1) * 34];
        out_b[0..2].copy_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
        for i in 0..32 {
            out_b[2 + i] = (v[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Quantize a BF16 matrix `[rows, cols]` (`cols % 32 == 0`) to ggml Q8_0.
fn quantize_bf16_to_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let nb = cols / 32;
    let row_out = nb * 34;
    let row_in = cols * 2;
    let mut out = vec![0u8; rows * row_out];
    out.par_chunks_mut(row_out)
        .enumerate()
        .for_each(|(r, dst)| {
            let rin = &src[r * row_in..(r + 1) * row_in];
            let mut vals = [0f32; 32];
            for b in 0..nb {
                let base = b * 64;
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let bits = u16::from_le_bytes([rin[base + 2 * i], rin[base + 2 * i + 1]]);
                    let v = f32::from_bits((bits as u32) << 16);
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let out_b = &mut dst[b * 34..(b + 1) * 34];
                out_b[0..2].copy_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for i in 0..32 {
                    out_b[2 + i] = (vals[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        });
    out
}

/// Quantize a BF16 matrix `[rows, cols]` (`cols % 32 == 0`) to ggml Q4_0
/// (standard ggml reference rounding: signed `d = vmax / -8.0`, nibbles `[0..15]`
/// low = `0..16`, high = `16..32`).
fn quantize_bf16_to_q4_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let nb = cols / 32;
    let row_out = nb * 18;
    let row_in = cols * 2;
    let mut out = vec![0u8; rows * row_out];
    out.par_chunks_mut(row_out)
        .enumerate()
        .for_each(|(r, dst)| {
            let rin = &src[r * row_in..(r + 1) * row_in];
            let mut vals = [0f32; 32];
            for b in 0..nb {
                let base = b * 64;
                let mut amax = 0.0f32;
                let mut vmax = 0.0f32;
                for i in 0..32 {
                    let bits = u16::from_le_bytes([rin[base + 2 * i], rin[base + 2 * i + 1]]);
                    let v = f32::from_bits((bits as u32) << 16);
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                        vmax = v;
                    }
                }
                let d = vmax / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let out_b = &mut dst[b * 18..(b + 1) * 18];
                out_b[0..2].copy_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for j in 0..16 {
                    let x0 = (vals[j] * id + 8.5).clamp(0.0, 15.0) as u8;
                    let x1 = (vals[j + 16] * id + 8.5).clamp(0.0, 15.0) as u8;
                    out_b[2 + j] = (x0 & 0x0f) | (x1 << 4);
                }
            }
        });
    out
}

/// `blk.3.attn_output.weight` -> (`blk.3.attn_output`, `attn_output`): the
/// engine weight name and the tensor's own name inside its block.
fn split_suffix(name: &str) -> (String, String) {
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    let kind = stem.rsplit('.').next().unwrap_or(stem).to_string();
    (stem.to_string(), kind)
}

/// Open a pack and hand its configuration back together with the pack.
pub fn open(path: impl AsRef<std::path::Path>) -> Result<(Arc<Pack>, engine_core::EngineConfig)> {
    let pack = Arc::new(Pack::open(path)?);
    let config = pack.config()?;
    Ok((pack, config))
}

/// Load a pack into a backend: weights and the model built from the registry.
pub fn load_pack(
    pack: &Pack,
    backend: &dyn ComputeBackend,
) -> Result<(std::sync::Arc<dyn engine_core::CausalLM>, LoadReport)> {
    let config = pack.config()?;
    let report = pack.load_weights(backend)?;
    let model = engine_core::registry::build_global(&config, "")?;
    Ok((model, report))
}

/// Map every pack tensor name to the engine weight name(s) it loads as.
pub fn weight_names(pack: &Pack) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    for name in pack.tensors.keys() {
        if name == "per_layer_token_embd.weight" {
            out.insert(name.clone(), vec!["per_layer_token_embd".to_string()]);
        } else if pack.tensors[name].shape.len() == 3 {
            let (stem, _) = split_suffix(name);
            let n = pack.tensors[name].shape[2] as usize;
            let mut list = Vec::with_capacity(n + 1);
            list.push(stem.clone());
            for h in 0..n {
                list.push(format!("{stem}.h{h}"));
            }
            out.insert(name.clone(), list);
        } else {
            let (stem, kind) = split_suffix(name);
            let mut list = vec![stem.clone()];
            if kind == "hc_attn_base" || kind == "hc_ffn_base" {
                list.push(format!("{stem}.pre"));
                list.push(format!("{stem}.post"));
            }
            out.insert(name.clone(), list);
        }
    }
    out
}
