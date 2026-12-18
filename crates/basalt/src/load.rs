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
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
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
            if let Ok(slice) = self.file.section_bytes("experts") {
                release_mapped_interior_pages(slice.as_ptr() as usize, slice.len());
            }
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
                    let dst_at = cur_dst;
                    layer_offs.push(dst_at);
                    blobs.push((src_at, dst_at, bb));
                    cur_dst += align_up_4k(bb);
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
                    .kv(if self.arch == "deepseek41" {
                        "deepseek41.expert_feed_forward_length"
                    } else {
                        "hy_v4_flash.expert_feed_forward_length"
                    })
                    .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
                    .unwrap_or(1536) as usize;
                let n_in = self
                    .kv(if self.arch == "deepseek41" {
                        "deepseek41.embedding_length"
                    } else {
                        "hy_v4_flash.expert_latent_length"
                    })
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1536) as usize;
                let dtype = crate::ggml_type_to_quant(gu_type);
                let split_ok = is_uniform_non_stq
                    && gu_type == 40
                    && !node0.is_empty()
                    && !node1.is_empty()
                    && !self.experts_layout.is_empty()
                    && dtype.is_some();
                if split_ok {
                    let dt = dtype.unwrap();
                    let row = |n: usize| n / dt.block_size() * dt.bytes_per_block().unwrap();
                    let gu_rows = n_ff * row(n_in);
                    let gu_half = (n_ff / 2) * row(n_in);
                    let d_rows = n_in * row(n_ff);
                    let d_half = (n_in / 2) * row(n_ff);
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
                        let nthr = std::thread::available_parallelism()
                            .map(|n| n.get().min(32))
                            .unwrap_or(8);
                        std::thread::scope(|s| {
                            for t in 0..nthr {
                                let blobs = Arc::clone(&blobs);
                                let total = blobs.len();
                                let start = t * total / nthr;
                                let end = (t + 1) * total / nthr;
                                s.spawn(move || {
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
                    let nthr = std::thread::available_parallelism()
                        .map(|n| n.get().min(32))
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

    /// Copy the Engram table (59 GiB) into anonymous memory in parallel: its
    /// rows are read at random, which through a cold file mapping is a disk
    /// read per page. Returns the bytes staged.
    pub fn stage_engram_in_ram(&mut self) -> Result<usize> {
        let src = self.file.section_bytes("engram")?;
        let len = src.len();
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
                // Spread the 59 GiB Engram table evenly across all online NUMA nodes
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
                release_mapped_interior_pages(src_addr, len);
                if let Some(sec) = self.file.section("engram") {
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
                return Ok(len);
            }
        }
        let mut v = vec![0u8; len];
        v.copy_from_slice(src);
        self.engram_ram = Some(bytes::Bytes::from(v));
        Ok(len)
    }

    /// Spawn a background thread that sequentially warms the mapped `"engram"`
    /// section into Linux page cache while preserving global & per-NUMA-node free
    /// RAM headroom, avoiding startup delay and preventing `kswapd` from swapping
    /// anonymous Tier-2 expert RAM on dual-socket hosts.
    pub fn spawn_engram_warmer(&self) {
        if self.engram_ram.is_some() {
            return;
        }
        let Some(sec) = self.file.section("engram") else {
            return;
        };
        let sec_offset = sec.offset;
        let sec_bytes = sec.bytes as usize;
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
                if !n0.is_empty() && !n1.is_empty() {
                    let c0 = if n0.len() > 4 { n0[1] } else { n0[0] };
                    let c1 = if n1.len() > 4 { n1[1] } else { n1[0] };
                    vec![c0, c1]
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
            let _ = std::thread::Builder::new()
                .name("engram-warmer".into())
                .spawn(move || {
                    use std::os::unix::io::AsRawFd;
                    let fd = file.as_raw_fd();
                    let chunk = 64usize << 20;
                    let mut off = 0usize;
                    let mut chunks_done = 0usize;
                    while off < warm_len {
                        if chunks_done > 0 && chunks_done.is_multiple_of(4) {
                            // Re-check live global & per-NUMA MemFree every 256 MiB
                            // so background readahead halts before kswapd swaps out
                            // anonymous Tier-2 expert RAM.
                            let (mn, gf) = min_numa_and_global_mem_free();
                            if gf <= global_headroom || mn <= per_node_headroom {
                                break;
                            }
                        }
                        if !warm_cpus.is_empty() {
                            pin_thread_to_cpu(warm_cpus[chunks_done % warm_cpus.len()]);
                        }
                        let end = (off + chunk).min(warm_len);
                        unsafe {
                            libc::posix_fadvise(
                                fd,
                                (sec_offset + off as u64) as libc::off_t,
                                (end - off) as libc::off_t,
                                libc::POSIX_FADV_WILLNEED,
                            );
                        }
                        off = end;
                        chunks_done += 1;
                        std::thread::sleep(std::time::Duration::from_millis(4));
                    }
                    drop(file);
                });
        }
    }

    /// Advise the OS to drop file page cache & mmap PTEs for the `"engram"` section
    /// before allocating a large anonymous Tier-2 expert arena (prevents stale page
    /// cache from a prior run from starving a NUMA node and forcing swap-out).
    pub fn advise_engram_dontneed(&self) {
        if self.engram_ram.is_some() {
            return;
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(slice) = self.file.section_slice("engram") {
                if !slice.is_empty() {
                    release_mapped_interior_pages(slice.as_ptr() as usize, slice.len());
                }
            }
            if let Some(sec) = self.file.section("engram") {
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
                let key = if self.arch == "deepseek41" {
                    "deepseek41.expert_count"
                } else {
                    "hy_v4_flash.expert_count"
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

    /// Load every engine weight of the pack into `backend`.
    pub fn load_weights(&self, backend: &dyn ComputeBackend) -> Result<LoadReport> {
        let mut report = LoadReport {
            tensors: 0,
            expert_matrices: 0,
            bytes_mapped: 0,
        };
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
        // experts (v5 / v6 / v7 uniform AND v8 per-expert variable-width STQ PAIR1)
        if self.file.section("experts").is_some() {
            let is_dsv41 = self.arch == "deepseek41";
            let n_expert = self.expert_count();
            let all = match self.experts_ram.clone() {
                Some(b) => b,
                None => self.file.section_slice("experts")?,
            };
            let n_ff = self
                .kv(if is_dsv41 {
                    "deepseek41.expert_feed_forward_length"
                } else {
                    "hy_v4_flash.expert_feed_forward_length"
                })
                .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
                .unwrap_or(1536) as usize;
            let n_in = self
                .kv(if is_dsv41 {
                    "deepseek41.embedding_length"
                } else {
                    "hy_v4_flash.expert_latent_length"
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
                let layer_rel = layer.offset as usize;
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
                        layer_rel + rel_in_layer as usize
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
                        let tail = &all[at + body_len..at + body_len + 16];
                        Bytes::copy_from_slice(tail)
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
        let nope = hy4.key_length_mla - hy4.rope_dim;
        let val_dim = hy4.value_length_mla;

        let raw_slice = |key: &str| -> Result<(&[u8], Vec<usize>)> {
            let t = tensors
                .get(key)
                .ok_or_else(|| engine_core::EngineError::MissingWeight(format!("dfly2.{key}")))?;
            let off = t
                .get("offset")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    engine_core::EngineError::Format(format!("dfly2.{key}: no offset"))
                })? as usize;
            let bytes = t
                .get("bytes")
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| engine_core::EngineError::Format(format!("dfly2.{key}: no bytes")))?
                as usize;
            let shape: Vec<usize> = t
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| engine_core::EngineError::Format(format!("dfly2.{key}: no shape")))?
                .iter()
                .filter_map(serde_json::Value::as_u64)
                .map(|v| v as usize)
                .collect();
            if off + bytes > sec.len() {
                return Err(engine_core::EngineError::Format(format!(
                    "dfly2.{key}: [{off}, +{bytes}) exceeds dfly section ({})",
                    sec.len()
                )));
            }
            Ok((&sec[off..off + bytes], shape))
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
                        let (rows, cols) = (shape[0], shape[1]);
                        let q = quantize_bf16_to_q8_0(raw, rows, cols);
                        let w = WeightData::new(vec![rows, cols], QuantType::Q8_0, Bytes::from(q))?;
                        Ok(vec![(dst_name.clone(), w)])
                    }
                    TargetKind::Q4_0 => {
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
                        let (total_rows, cols) = (shape[0], shape[1]);
                        let per_head = nope + val_dim;
                        if cols != kv_lora || !total_rows.is_multiple_of(per_head) {
                            return Err(engine_core::EngineError::Format(format!(
                                "dfly2.{src_key}: unexpected kv_b shape {shape:?}"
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
            .or_else(|| kv("tokenizer.chat_template").and_then(|v| v.as_str().map(String::from)));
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
