//! CUDA backend.
//!
//! The kernels live in `kernels/lk_cuda.cu` and are compiled by `build.rs`
//! with nvcc into a static library exposing a C ABI (the "thin C ABI" kernel
//! boundary of the plan). Weights are uploaded once; Q8_0 / Q4_0 / Q4_K stay
//! packed and are dequantized in registers by the GEMV kernels, everything
//! else is dequantized to FP32 on the host before upload.
//!
//! Paged KV storage follows the CPU backend's layout exactly, so the same
//! scheduler drives both and the logit-equivalence test compares them.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

pub mod cpu_pool;
mod ffi;
pub mod graph;
pub mod host_cache;
mod kv;
mod memory;
mod moe;
mod tier;

#[cfg(all(test, cuda_kernels))]
mod tests;

pub use memory::{
    bump_pool_drain_epoch, device_buffer_len, pool_capture_begin, pool_capture_end,
    pool_drain_epoch, pool_drain_idle, pool_high_water_snapshot, pool_live_snapshot,
    pool_reset_high_water, pool_top_up_for, DeviceBuffer,
};
pub use tier::ExpertTier;

use engine_core::{
    ComputeBackend, Dsv41CandBlocks, Dsv41Selection, EngineError, ForwardContext, QuantType,
    Result, RopeType, SamplingParams, SparseSelectionDevice, TensorHandle, WeightData,
};
use kv::*;
use memory::*;
use moe::*;
use tier::*;

/// ggml type ids of the packed types `lk_dequant_rows` / `lk_gemm_quant_fp16_tc` read.
pub(crate) fn gguf_dtype_id(t: QuantType) -> i32 {
    match t {
        QuantType::Q4_0 => 2,
        QuantType::Q8_0 => 8,
        QuantType::Q4K => 12,
        QuantType::Q5K => 13,
        QuantType::Q6K => 14,
        QuantType::Iq2Xxs => 16,
        QuantType::Iq2Xs => 17,
        QuantType::Iq3Xxs => 18,
        QuantType::Iq1S => 19,
        QuantType::Iq4Nl => 20,
        QuantType::Iq3S => 21,
        QuantType::Iq2S => 22,
        QuantType::Iq1M => 29,
        QuantType::Mxfp4 => 39,
        _ => -1,
    }
}

pub(crate) enum CudaWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Small F32 metadata kept on host (e.g. per-expert NVFP4 scales) so we
    /// avoid 20k tiny GPU allocations and per-expert D2H syncs.
    HostF32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Packed {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: Arc<DeviceBuffer>,
    },
    /// Q8_0 dense weight in the 144-byte 4-block group layout (decode GEMV).
    PackedQ8R {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Packed rows kept in host memory (experts, the PLE / Engram table);
    /// every use uploads just the rows it needs.
    HostPacked {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: bytes::Bytes,
    },
    /// Exact BF16 weight matrix stored as raw `u16` (`[rows, cols]`), halving
    /// router VRAM and bandwidth with bit-identical FP32 math.
    Bf16 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
}

pub(crate) fn read_expert_scales(w: &CudaWeight) -> Result<[f32; 4]> {
    match w {
        CudaWeight::HostF32 { data, .. } => Ok([
            data.first().copied().unwrap_or(1.0),
            data.get(1).copied().unwrap_or(1.0),
            data.get(2).copied().unwrap_or(1.0),
            data.get(3).copied().unwrap_or(0.0),
        ]),
        CudaWeight::F32 { data, .. } => {
            let v = data.to_vec(4)?;
            Ok([v[0], v[1], v[2], v[3]])
        }
        _ => Ok([1.0, 1.0, 1.0, 0.0]),
    }
}

/// Quantize a large BF16 matrix `[rows, cols]` (`cols % 32 == 0`) to Q8_0 in
/// parallel on the CPU. Cuts `output` (`lm_head`) VRAM by 3.8x vs F32 and
/// matches Basalt's Q8_0 head rounding.
pub(crate) fn quantize_bf16_to_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let nb = cols / 32;
    let row_bytes_out = nb * 34;
    let row_bytes_in = cols * 2;
    let mut out = vec![0u8; rows * row_bytes_out];
    out.par_chunks_mut(row_bytes_out)
        .enumerate()
        .for_each(|(r, dst)| {
            let row_in = &src[r * row_bytes_in..(r + 1) * row_bytes_in];
            for b in 0..nb {
                let mut vals = [0f32; 32];
                let mut amax = 0f32;
                let base = b * 64;
                for i in 0..32 {
                    let bits = u16::from_le_bytes([row_in[base + 2 * i], row_in[base + 2 * i + 1]]);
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

/// Precomputed exact E4M3 -> f32 LUT (bit-identical to `gguf::dequant`).
pub(crate) fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0f32; 256];
        let mut src = [0u8; 256];
        for (i, b) in src.iter_mut().enumerate() {
            *b = i as u8;
        }
        gguf::dequant::dequantize_into(QuantType::E4M3, &src, &mut table).expect("e4m3 lut init");
        table
    })
}

/// Dequantize table rows on the host (small gathers from packed or
/// host-resident tables). Deduplicates and sorts unique row indices in
/// ascending offset order before paging/dequantizing so large SSD-backed
/// Engram tables (e.g. DeepSeek-V4.1 196.6B) fault sequentially rather than
/// randomly and never dequantize the same row twice.
///
/// For `QuantType::E4M3` (the 59 GiB Hy4 Engram table), ALWAYS runs single-
/// threaded via the prefetching C/AVX2 LUT kernel (or Rust LUT fallback) even
/// for large prefill chunks: waking Rayon's threads onto cores held by
/// `NumaExpertPool`'s 100 ms spin-wait causes severe CFS preemption stalls.
pub(crate) fn gather_rows_host(
    src: &[u8],
    dtype: QuantType,
    ids: &[u32],
    hidden: usize,
    prefix: &str,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let mut rows = vec![0f32; ids.len() * hidden];
    if ids.is_empty() {
        return Ok(rows);
    }
    let (bs, bpb) = (dtype.block_size(), dtype.bytes_per_block().unwrap());
    let row_bytes = (hidden / bs) * bpb;
    let max_id = ids.iter().copied().max().unwrap_or(0) as usize;
    if (max_id + 1) * row_bytes > src.len() {
        return Err(EngineError::Backend(format!(
            "{prefix} row {max_id} out of bounds (table {} bytes)",
            src.len()
        )));
    }

    // Sort (row_id, original_position) ascending by row_id to coalesce duplicates
    // and access mmap pages in monotonically increasing file-offset order.
    let mut order: Vec<(u32, usize)> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    order.sort_unstable_by_key(|&(id, _)| id);

    // Collect unique sorted row IDs + their span in `order`.
    let mut unique: Vec<(u32, usize, usize)> = Vec::with_capacity(order.len());
    let mut idx = 0usize;
    while idx < order.len() {
        let id = order[idx].0;
        let start = idx;
        while idx < order.len() && order[idx].0 == id {
            idx += 1;
        }
        unique.push((id, start, idx));
    }

    // Advise sequential/async read-ahead in ascending offset order for larger batches.
    #[cfg(target_os = "linux")]
    if unique.len() >= 16 && row_bytes > 0 {
        let base = src.as_ptr() as usize;
        for &(id, _, _) in &unique {
            let off = id as usize * row_bytes;
            if off + row_bytes <= src.len() {
                let page_start = (base + off) & !4095usize;
                let page_end = (base + off + row_bytes + 4095usize) & !4095usize;
                unsafe {
                    libc::madvise(
                        page_start as *mut libc::c_void,
                        page_end - page_start,
                        libc::MADV_WILLNEED,
                    );
                }
            }
        }
    }

    if dtype == QuantType::E4M3 {
        #[cfg(target_arch = "x86_64")]
        if kernels_c::c_kernels_enabled() && row_bytes == hidden {
            if unique.len() == ids.len() && unique.len() < 16 {
                // Small all-unique decode gather: call C/AVX2 kernel directly with zero extra allocs.
                // SAFETY: bounds checked above and `c_kernels_enabled()` checks AVX2+FMA.
                unsafe {
                    kernels_c::gather_e4m3_rows(src, ids, hidden, &mut rows);
                }
            } else {
                let unique_ids: Vec<u32> = unique.iter().map(|&(id, _, _)| id).collect();
                let mut uniq_buf = vec![0f32; unique_ids.len() * hidden];
                if unique_ids.len() <= 8192 {
                    // SAFETY: bounds checked above and `c_kernels_enabled()` checks AVX2+FMA.
                    unsafe {
                        kernels_c::gather_e4m3_rows(src, &unique_ids, hidden, &mut uniq_buf);
                    }
                } else {
                    const CHUNK_ROWS: usize = 1024;
                    uniq_buf
                        .par_chunks_mut(CHUNK_ROWS * hidden)
                        .zip(unique_ids.par_chunks(CHUNK_ROWS))
                        .for_each(|(dst_chunk, id_chunk)| unsafe {
                            kernels_c::gather_e4m3_rows(src, id_chunk, hidden, dst_chunk);
                        });
                }
                for (ui, &(_, s, e)) in unique.iter().enumerate() {
                    let decoded = &uniq_buf[ui * hidden..(ui + 1) * hidden];
                    for &(_, orig) in &order[s..e] {
                        rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(decoded);
                    }
                }
            }
            return Ok(rows);
        }
        let lut = e4m3_lut();
        let mut tmp = vec![0f32; hidden];
        for &(id, s, e) in &unique {
            let start = id as usize * row_bytes;
            let slice = &src[start..start + row_bytes];
            for (d, &b) in tmp.iter_mut().zip(slice.iter()) {
                *d = lut[b as usize];
            }
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(&tmp);
            }
        }
        return Ok(rows);
    }

    if unique.len() > 512 {
        let mut uniq_buf = vec![0f32; unique.len() * hidden];
        uniq_buf
            .par_chunks_mut(hidden)
            .zip(unique.par_iter())
            .try_for_each(|(dst, &(id, _, _))| {
                let start = id as usize * row_bytes;
                let slice = &src[start..start + row_bytes];
                gguf::dequant::dequantize_into(dtype, slice, dst)
                    .map_err(|e| EngineError::Backend(format!("{prefix} row {id}: {e}")))
            })?;
        for (ui, &(_, s, e)) in unique.iter().enumerate() {
            let decoded = &uniq_buf[ui * hidden..(ui + 1) * hidden];
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(decoded);
            }
        }
    } else {
        let mut tmp = vec![0f32; hidden];
        for &(id, s, e) in &unique {
            let start = id as usize * row_bytes;
            let slice = &src[start..start + row_bytes];
            gguf::dequant::dequantize_into(dtype, slice, &mut tmp)
                .map_err(|e| EngineError::Backend(format!("{prefix} row {id}: {e}")))?;
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(&tmp);
            }
        }
    }
    Ok(rows)
}

pub(crate) fn parse_env_bool(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

pub(crate) fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .and_then(|v| parse_env_bool(&v))
        .unwrap_or(default)
}

/// The PLE n-gram table (20 GB, 16 rows read per token) always stays on the
/// host; experts and `token_embd` (376 MiB Q8_0, only a few rows gathered per
/// step) stay on host when `host_experts` is set (`LK_GPU_EMBD=1` or >=88 GiB
/// VRAM auto-placement keeps `token_embd` on GPU).
pub(crate) fn is_host_weight(prefix: &str, host_experts: bool, gpu_embd: bool) -> bool {
    // DSpark drafter weights (`dspark.*`) always stay GPU-resident on GPU 0.
    if prefix.starts_with("dspark.") {
        return false;
    }
    prefix.ends_with("ple_table")
        || prefix == "per_layer_token_embd"
        || (host_experts
            && (prefix.contains(".mlp.experts.")
                || prefix.contains(".experts.")
                || (!gpu_embd && prefix == "token_embd")))
}

impl CudaWeight {
    pub(crate) fn rows(&self) -> usize {
        match self {
            CudaWeight::F32 { rows, .. }
            | CudaWeight::HostF32 { rows, .. }
            | CudaWeight::Packed { rows, .. }
            | CudaWeight::PackedQ8R { rows, .. }
            | CudaWeight::HostPacked { rows, .. }
            | CudaWeight::Bf16 { rows, .. } => *rows,
        }
    }
    pub(crate) fn cols(&self) -> usize {
        match self {
            CudaWeight::F32 { cols, .. }
            | CudaWeight::HostF32 { cols, .. }
            | CudaWeight::Packed { cols, .. }
            | CudaWeight::PackedQ8R { cols, .. }
            | CudaWeight::HostPacked { cols, .. }
            | CudaWeight::Bf16 { cols, .. } => *cols,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CudaOptions {
    pub device: i32,
    /// Keep Q8_0/Q4_0/Q4_K packed (register dequantization in the GEMV).
    pub packed: bool,
    /// Use the tiled GEMM above this many query tokens.
    pub gemm_threshold: usize,
    /// Keep MoE experts and the PLE table in host memory (streamed per token)
    /// instead of uploading them: a 35B MoE does not fit a 24 GB card otherwise.
    pub host_experts: bool,
    /// Record a decode step into a CUDA graph and replay it (default on).
    pub disable_graphs: bool,
    /// Experts that are not GPU-resident are computed by the CPU cores from
    /// page-locked RAM (in parallel with the GPU) instead of being streamed
    /// over PCIe. Wins when the CPU runs at full clock and many streams
    /// share the step; loses on a power-limited CPU.
    pub cpu_experts: bool,
    /// Opt-in CPU AVX2 evaluation of missed STQ PAIR1 experts on decode (default
    /// `false`: dual-GPU pinned PCIe streaming is 5-9x faster on Blackwell!).
    pub stq_cpu_misses: bool,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            packed: true,
            gemm_threshold: 8,
            host_experts: false,
            disable_graphs: std::env::var_os("LK_CUDA_NO_GRAPHS").is_some(),
            cpu_experts: false,
            stq_cpu_misses: false,
        }
    }
}

struct DflyGraphSlot {
    hidden_buf: Arc<DeviceBuffer>,
    sparse_layers: Vec<Option<Arc<CudaSparseSel>>>,
}

pub struct CudaBackend {
    options: CudaOptions,
    expert_tier: Mutex<Option<Arc<ExpertTier>>>,
    host_expert_cache: Mutex<Option<Arc<host_cache::HostExpertCache>>>,
    weights: RwLock<HashMap<String, Arc<CudaWeight>>>,
    /// Optional zero-copy device-mapped host Q8_0 embedding tables (`token_embd`).
    mapped_embd: Mutex<HashMap<String, Option<Arc<MappedHostSlice>>>>,
    /// Fixed-address input slots for piecewise DFly2 CUDA Graph capture/replay (at most 1 live entry).
    dfly_graph_inputs: Mutex<HashMap<(u32, usize), DflyGraphSlot>>,
    dfly_graph_active: std::sync::atomic::AtomicBool,
    dfly_graph_cached: std::sync::atomic::AtomicBool,
    kv: RwLock<HashMap<String, Arc<CudaKvLayer>>>,
    kv_dtype: RwLock<engine_core::KvDtype>,
    /// Compact paged FP16 pooled-key caches for Hy4 sparse indexer layers.
    hy4_idx_pools: RwLock<HashMap<String, Arc<Hy4IdxPoolLayer>>>,
    /// Per-sequence 16-row FP32 staging rings for DeepSeek-V4.1 `ratio == 2` pending even tokens.
    dsv41_pending: RwLock<HashMap<String, Dsv41PendingLayer>>,
    /// Per-stage FP16 sliding-window KV rings for DeepSeek-V4.1 DSpark drafter.
    dspark_rings: RwLock<HashMap<String, Arc<Mutex<DsparkRingCuda>>>>,
    /// GPU-resident expanded sparse KV cell selections staged for the immediately
    /// following `mla_attention` call (zero D2H/H2D round-trip during prefill!).
    pending_mla_sel: Mutex<HashMap<String, PendingMlaSel>>,
    /// Tail-window snapshots across SWA ring layers for prefix-cache reuse.
    swa_snapshots: Mutex<VecDeque<SwaSnapshot>>,
    /// Adaptive decode/verify CPU vs dual-GPU PCIe hybrid miss splitter.
    decode_split: Arc<Mutex<DecodeSplitTracker>>,
    /// Count of decode/verify misses offloaded to dual-GPU PCIe streaming.
    pcie_decode_experts: std::sync::atomic::AtomicU64,
    pcie_decode_pairs: std::sync::atomic::AtomicU64,
    /// Compact paged FP32 pooled-key caches for Qwen4 QSA sparse attention layers.
    qsa_pools: RwLock<HashMap<String, Arc<QsaPoolLayer>>>,
    /// Reusable GPU scratch for QSA scoring/selection and Split-K INT8 attention.
    qsa_scratch: Mutex<QsaScratch>,
    /// Packed arena for permanent GPU model weights (avoids VMM & size-class bloat).
    weight_arena: Mutex<WeightArena>,
    /// Per (layer, request) recurrent state of the linear-attention layers.
    recurrent: Mutex<HashMap<(String, u64), RecurrentCuda>>,
    /// Requests currently inside a speculative verify pass whose recurrent
    /// inputs (`conv` & `gdn`) are captured for fast rollback on partial reject.
    spec_recording: Mutex<HashSet<u64>>,
    /// Device-resident expert pointer tables per MoE layer prefix.
    expert_tables: Mutex<HashMap<String, Arc<ExpertTables>>>,
    /// Pre-indexed host expert blob pointers and scales per MoE layer prefix
    /// (`expert_meta[prefix].experts[expert_id]`), eliminating per-expert formatting and RwLock lookups.
    expert_meta: Mutex<HashMap<String, Arc<ExpertLayerMeta>>>,
    /// Pre-indexed STQ-Trellis `PAIR1` expert rates & host pointers per MoE layer prefix.
    stq_expert_meta: Mutex<HashMap<String, Option<StqLayerMetaTable>>>,
    /// Cached next-layer GPU0 L2 prefetch targets per layer index.
    l2_prefetch_cache: Mutex<HashMap<usize, L2PrefetchEntry>>,
    /// Per-layer device-resident `[n_experts]` local GPU0 blob pointer + scale tables for
    /// zero-host-sync `LK_GPU_MOE_DISPATCH=1` dispatch on 100%-GPU-resident layers.
    gpu_moe_tables: Mutex<HashMap<usize, LayerGpuMoeTable>>,
    /// Lazily built 2-bit Lloyd-Max screening indices for large Q8_0 `argmax_linear` weights.
    q8_screens: Mutex<HashMap<String, Option<Arc<Q8Screen2>>>>,
    /// Reusable pinned host buffers for fast CPU-tier D2H (`x`), H2D (`cpu_out`),
    /// and single-sync router top-k readback (`route_pinned`).
    cpu_d2h_pinned: Mutex<PinnedHostBuf>,
    cpu_h2d_pinned: Mutex<PinnedHostBuf>,
    route_pinned: Mutex<PinnedHostBuf>,
    moe_scratch: Mutex<MoeScratch>,
    /// Decode-step CUDA graph capture and replay.
    pub(crate) graph: graph::GraphState,
    /// Seed source for device sampling when a request carries no seed.
    rng: Mutex<backend_cpu::SmallRng>,
    /// A device vector of ones (weightless RMSNorm), grown on demand.
    ones: Mutex<Option<(usize, Arc<DeviceBuffer>)>>,
    /// Set once a host range was page-locked: host experts are then read in
    /// place instead of being uploaded.
    host_locked: std::sync::atomic::AtomicBool,
    /// Keep `token_embd` / large embeddings resident on GPU instead of host RAM.
    gpu_embd: bool,
    /// Local staging slots for peer-resident experts: kernels cannot read the
    /// peer GPU directly on this platform, so a peer hit is copied here (D2D
    /// over P2P, ~59 GB/s) before the MoE kernel reads it.
    #[allow(dead_code)]
    peer_scratch: Mutex<Option<PeerScratch>>,
    /// Host-computed expert pairs and their total microseconds (CPU tier).
    cpu_expert_pairs: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_us: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_layers: Arc<std::sync::atomic::AtomicU64>,
    /// Cached hot-path environment flags (read once in `CudaBackend::new`).
    no_tc_prefill: bool,
    no_tc_gemm: bool,
    no_gqa_decode: bool,
    no_m1: bool,
    no_multi: bool,
    no_dp4a: bool,
    no_cpu_pipeline: bool,
    no_hy4_doorbell: bool,
    no_engram_prefetch: bool,
    no_pcie_fp16: bool,
    no_direct_nvfp4_tc: bool,
    no_decode_pcie_split: bool,
    engram_prefetcher: EngramPrefetcher,
    enable_unpinned_peer_split: bool,
    decode_pcie_share_override: Option<f32>,
    hy4_profile: bool,
    route_prior: f32,
    route_tail_skip: usize,
    gpu_moe_dispatch: bool,
    q8_tc_min_m: usize,
    device_name: String,
}

struct LayerGpuMoeTable {
    epoch: u64,
    n_experts: usize,
    blobs: Arc<DeviceBuffer>,
    scales: Arc<DeviceBuffer>,
    slots: Box<[usize]>,
    touch_counter: std::sync::atomic::AtomicU64,
}

struct VerifyConvCuda {
    x: Arc<DeviceBuffer>,
    start_elem: usize,
    hist_rows: usize,
    c: usize,
}

struct VerifyGdnCuda {
    q: Arc<DeviceBuffer>,
    k: Arc<DeviceBuffer>,
    v: Arc<DeviceBuffer>,
    g: Arc<DeviceBuffer>,
    beta: Arc<DeviceBuffer>,
    start: usize,
    k_heads: usize,
    heads: usize,
    dk: usize,
    dv: usize,
}

#[derive(Default)]
struct RecurrentCuda {
    /// Depthwise conv history `[hist_rows, C]`.
    conv: Option<DeviceBuffer>,
    /// DeltaNet state `[H, dv, dk]`.
    state: Option<DeviceBuffer>,
    /// Pre-verify snapshot of `conv` (exact-size permanent allocation, reused).
    snap_conv: Option<DeviceBuffer>,
    /// Pre-verify snapshot of `state` (exact-size permanent allocation, reused).
    snap_state: Option<DeviceBuffer>,
    /// Input references captured during a verify forward for partial rollback.
    verify_conv: Option<VerifyConvCuda>,
    verify_gdn: Option<VerifyGdnCuda>,
}

impl CudaBackend {
    pub fn new(options: CudaOptions) -> Result<Self> {
        let mut name = [0u8; 256];
        let (mut maj, mut min) = (0, 0);
        check(
            unsafe {
                ffi::lk_cuda_init(
                    options.device,
                    &mut maj,
                    &mut min,
                    name.as_mut_ptr() as *mut _,
                    name.len() as i32,
                )
            },
            "init",
        )?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let device_name = String::from_utf8_lossy(&name[..end]).into_owned();
        let (mut _free_vram, mut total_vram) = (0usize, 0usize);
        let _ = unsafe { ffi::lk_cuda_memory(options.device, &mut _free_vram, &mut total_vram) };
        let gpu_embd = if let Some(explicit) = std::env::var("LK_GPU_EMBD")
            .ok()
            .and_then(|v| parse_env_bool(&v))
        {
            explicit
        } else if env_bool("LK_HOST_EMBD", false) {
            false
        } else {
            total_vram >= (88usize << 30)
        };
        Ok(Self {
            options,
            weights: RwLock::new(HashMap::new()),
            mapped_embd: Mutex::new(HashMap::new()),
            dfly_graph_inputs: Mutex::new(HashMap::new()),
            dfly_graph_active: std::sync::atomic::AtomicBool::new(false),
            dfly_graph_cached: std::sync::atomic::AtomicBool::new(false),
            kv: RwLock::new(HashMap::new()),
            kv_dtype: RwLock::new(engine_core::KvDtype::Auto),
            hy4_idx_pools: RwLock::new(HashMap::new()),
            dsv41_pending: RwLock::new(HashMap::new()),
            dspark_rings: RwLock::new(HashMap::new()),
            pending_mla_sel: Mutex::new(HashMap::new()),
            swa_snapshots: Mutex::new(VecDeque::new()),
            decode_split: Arc::new(Mutex::new(DecodeSplitTracker::default())),
            pcie_decode_experts: std::sync::atomic::AtomicU64::new(0),
            pcie_decode_pairs: std::sync::atomic::AtomicU64::new(0),
            qsa_pools: RwLock::new(HashMap::new()),
            qsa_scratch: Mutex::new(QsaScratch::default()),
            weight_arena: Mutex::new(WeightArena::default()),
            recurrent: Mutex::new(HashMap::new()),
            spec_recording: Mutex::new(HashSet::new()),
            expert_tables: Mutex::new(HashMap::new()),
            expert_meta: Mutex::new(HashMap::new()),
            stq_expert_meta: Mutex::new(HashMap::new()),
            l2_prefetch_cache: Mutex::new(HashMap::new()),
            gpu_moe_tables: Mutex::new(HashMap::new()),
            q8_screens: Mutex::new(HashMap::new()),
            cpu_d2h_pinned: Mutex::new(PinnedHostBuf::new()),
            cpu_h2d_pinned: Mutex::new(PinnedHostBuf::new()),
            route_pinned: Mutex::new(PinnedHostBuf::new()),
            moe_scratch: Mutex::new(MoeScratch::default()),
            graph: graph::GraphState::new(),
            rng: Mutex::new(backend_cpu::SmallRng::new(0x5EED_CAFE)),
            ones: Mutex::new(None),
            expert_tier: Mutex::new(None),
            host_expert_cache: Mutex::new(None),
            host_locked: std::sync::atomic::AtomicBool::new(false),
            gpu_embd,
            peer_scratch: Mutex::new(None),
            cpu_expert_pairs: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            cpu_expert_us: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            cpu_expert_layers: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            no_tc_prefill: env_bool("LK_NO_TC_PREFILL", false),
            no_tc_gemm: env_bool("LK_NO_TC_GEMM", false),
            no_gqa_decode: env_bool("LK_NO_GQA_DECODE", false),
            no_m1: env_bool("LK_CUDA_NO_M1", false),
            no_multi: env_bool("LK_CUDA_NO_MULTI", false),
            no_dp4a: !env_bool("LK_Q8_DP4A", false),
            no_cpu_pipeline: env_bool("LK_NO_CPU_PIPELINE", false),
            no_hy4_doorbell: env_bool("LK_HY4_NO_DOORBELL", false),
            no_engram_prefetch: env_bool("LK_NO_ENGRAM_PREFETCH", false),
            no_pcie_fp16: env_bool("LK_NO_PCIE_FP16", false),
            no_direct_nvfp4_tc: env_bool("LK_NO_DIRECT_NVFP4_TC", false),
            no_decode_pcie_split: env_bool("LK_NO_DECODE_PCIE_SPLIT", false),
            engram_prefetcher: EngramPrefetcher::new(),
            enable_unpinned_peer_split: env_bool("LK_UNPINNED_PEER_SPLIT", false),
            decode_pcie_share_override: std::env::var("LK_DECODE_PCIE_SHARE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 1.0)),
            hy4_profile: env_bool("LK_HY4_PROFILE", false),
            route_prior: std::env::var("LK_ROUTE_PRIOR")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0),
            route_tail_skip: std::env::var("LK_ROUTE_TAIL_SKIP")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            gpu_moe_dispatch: env_bool("LK_GPU_MOE_DISPATCH", true),
            q8_tc_min_m: std::env::var("LK_Q8_TC_MIN_M")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(2, 64))
                .unwrap_or(7),
            device_name: format!("{device_name} (sm_{maj}{min})"),
        })
    }

    /// True when the kernels were compiled in.
    pub fn kernels_available() -> bool {
        cfg!(cuda_kernels)
    }

    /// Device-side timer for a stretch of queued work (profiling).
    pub fn timer_start(&self) {
        unsafe { ffi::lk_cuda_timer_start() };
    }

    /// Milliseconds elapsed on the device since the last `timer_start`.
    pub fn timer_stop_ms(&self) -> f32 {
        flush_pending_cpu_moe();
        let mut ms = 0f32;
        unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
        ms
    }

    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0usize, 0usize);
        check(
            unsafe { ffi::lk_cuda_memory(self.options.device, &mut f, &mut t) },
            "meminfo",
        )?;
        Ok((f, t))
    }

    /// Release any cached DFly2 piecewise CUDA graph + fixed-address input slot so
    /// large prefill passes reclaim 100% of graph scratch VRAM before allocating.
    fn evict_dfly_graphs(&self) {
        if self
            .dfly_graph_cached
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            self.graph.forget(graph::DFLY_GRAPH_OWNER);
            self.dfly_graph_inputs
                .lock()
                .expect("dfly_graph_inputs")
                .clear();
        }
    }

    fn effective_kv_dtype(&self) -> engine_core::KvDtype {
        if std::env::var_os("LK_KV_F32").is_some() {
            return engine_core::KvDtype::F32;
        }
        let configured = *self.kv_dtype.read().expect("kv_dtype");
        if configured != engine_core::KvDtype::Auto {
            return configured;
        }
        if let Ok(v) = std::env::var("LK_KV_DTYPE") {
            if let Ok(dt) = engine_core::KvDtype::parse(&v) {
                return dt;
            }
        }
        engine_core::KvDtype::Auto
    }

    fn select_kv_storage(
        &self,
        layer_prefix: &str,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> KvStorage {
        let is_dsv41_aux = (layer_prefix.ends_with(".comp")
            || layer_prefix.ends_with(".comp_pending"))
            && num_kv_heads == 1;
        let is_mla = layer_prefix.ends_with(".attn") && num_kv_heads == 1;
        let dt = self.effective_kv_dtype();
        if is_dsv41_aux {
            // `blk.{l}.comp` and `blk.{l}.comp_pending` (4 source layers) support both F16
            // and F32 via `kv_write_rows` / `kv_read_rows` / `dsv41_attention`.
            return match dt {
                engine_core::KvDtype::F32 => KvStorage::F32,
                _ if head_dim.is_multiple_of(2) => KvStorage::F16,
                _ => KvStorage::F32,
            };
        }
        if is_mla {
            let is_dsv41 = self
                .weights
                .read()
                .expect("weights")
                .contains_key("blk.0.hc_attn_fn");
            match dt {
                engine_core::KvDtype::F32 => KvStorage::F32,
                engine_core::KvDtype::F16 | engine_core::KvDtype::Auto => {
                    if head_dim.is_multiple_of(2) {
                        KvStorage::F16
                    } else {
                        KvStorage::F32
                    }
                }
                engine_core::KvDtype::Fp4 | engine_core::KvDtype::Int8 => {
                    if is_dsv41 {
                        if head_dim.is_multiple_of(32) {
                            KvStorage::Dsv41Mxfp8
                        } else if head_dim.is_multiple_of(2) {
                            KvStorage::F16
                        } else {
                            KvStorage::F32
                        }
                    } else if head_dim == 576 {
                        KvStorage::MlaInt8 {
                            kv_lora: 512,
                            rope: 64,
                        }
                    } else if head_dim > 64 && (head_dim - 64).is_multiple_of(64) {
                        KvStorage::MlaInt8 {
                            kv_lora: head_dim - 64,
                            rope: 64,
                        }
                    } else if head_dim.is_multiple_of(2) {
                        KvStorage::F16
                    } else {
                        KvStorage::F32
                    }
                }
                engine_core::KvDtype::Fp8 => {
                    if is_dsv41 {
                        if head_dim.is_multiple_of(32) {
                            KvStorage::Dsv41Mxfp8
                        } else if head_dim.is_multiple_of(2) {
                            KvStorage::F16
                        } else {
                            KvStorage::F32
                        }
                    } else if head_dim == 576 {
                        KvStorage::MlaFp8 {
                            kv_lora: 512,
                            rope: 64,
                        }
                    } else if head_dim > 64 && (head_dim - 64).is_multiple_of(16) {
                        KvStorage::MlaFp8 {
                            kv_lora: head_dim - 64,
                            rope: 64,
                        }
                    } else if head_dim.is_multiple_of(2) {
                        KvStorage::F16
                    } else {
                        KvStorage::F32
                    }
                }
            }
        } else if matches!(dt, engine_core::KvDtype::Int8 | engine_core::KvDtype::Fp4)
            && head_dim.is_multiple_of(64)
        {
            KvStorage::StdInt8
        } else if dt == engine_core::KvDtype::Fp8 && head_dim.is_multiple_of(16) {
            KvStorage::StdFp8
        } else if dt == engine_core::KvDtype::F16
            && layer_prefix.ends_with(".self_attn")
            && (32..=256).contains(&head_dim)
            && head_dim.is_multiple_of(32)
        {
            KvStorage::F16
        } else {
            KvStorage::F32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_std_kv(
        layer: &CudaKvLayer,
        v_ptr: *mut f32,
        k_ptr: *const f32,
        v_src: *const f32,
        slots_ptr: *const i32,
        n_tokens: usize,
        row_len: usize,
    ) -> Result<()> {
        match layer.storage {
            KvStorage::StdInt8 => check(
                unsafe {
                    ffi::lk_kv_write_i8(
                        k_ptr,
                        v_src,
                        layer.k.as_mut_ptr() as *mut c_void,
                        v_ptr as *mut c_void,
                        slots_ptr,
                        n_tokens as i32,
                        row_len as i32,
                        layer.storage.row_bytes(row_len) as i32,
                    )
                },
                "kv_write_i8",
            ),
            KvStorage::StdFp8 => check(
                unsafe {
                    ffi::lk_kv_write_fp8(
                        k_ptr,
                        v_src,
                        layer.k.as_mut_ptr() as *mut c_void,
                        v_ptr as *mut c_void,
                        slots_ptr,
                        n_tokens as i32,
                        row_len as i32,
                        layer.storage.row_bytes(row_len) as i32,
                    )
                },
                "kv_write_fp8",
            ),
            KvStorage::F16 => check(
                unsafe {
                    ffi::lk_kv_write_f16(
                        k_ptr,
                        v_src,
                        layer.k.as_mut_ptr() as *mut c_void,
                        v_ptr as *mut c_void,
                        slots_ptr,
                        n_tokens as i32,
                        row_len as i32,
                    )
                },
                "kv_write_f16",
            ),
            _ => check(
                unsafe {
                    ffi::lk_kv_write(
                        k_ptr,
                        v_src,
                        layer.k.as_mut_ptr(),
                        v_ptr,
                        slots_ptr,
                        n_tokens as i32,
                        row_len as i32,
                    )
                },
                "kv_write",
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn std_split_attention(
        sc: &mut QsaScratch,
        layer: &CudaKvLayer,
        v_ptr: *mut f32,
        q_ptr: *const f32,
        d_cu: *const i32,
        d_lens: *const i32,
        d_tables: *const i32,
        sel_ptr: *const i32,
        nsel_ptr: *const i32,
        max_sel: usize,
        max_blocks: usize,
        n_heads: usize,
        n_tokens: usize,
        allow_gqa_decode: bool,
        out_ptr: *mut f32,
    ) -> Result<()> {
        let (hd, n_kv) = (layer.head_dim, layer.num_kv_heads);
        let row_len = n_kv * hd;
        let gqa = if n_kv > 0 && n_heads.is_multiple_of(n_kv) {
            n_heads / n_kv
        } else {
            1
        };
        let splits = if allow_gqa_decode
            && n_tokens <= 2
            && matches!(
                layer.storage,
                KvStorage::StdInt8 | KvStorage::StdFp8 | KvStorage::F16
            )
            && n_kv <= 4
            && matches!(gqa, 4 | 8)
        {
            32
        } else if n_tokens <= 8 {
            8
        } else {
            1
        };
        let split_ptr = if splits > 1 {
            QsaScratch::ensure_buf(&mut sc.split_k, n_tokens * n_heads * splits * (hd + 2))?
        } else {
            std::ptr::null_mut()
        };
        match layer.storage {
            KvStorage::StdInt8 => check(
                unsafe {
                    ffi::lk_attention_hd_i8(
                        q_ptr,
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu,
                        d_lens,
                        d_tables,
                        sel_ptr,
                        nsel_ptr,
                        max_sel as i32,
                        max_blocks as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        layer.storage.row_bytes(row_len) as i32,
                        n_tokens as i32,
                        split_ptr,
                        splits as i32,
                        out_ptr,
                    )
                },
                "attention_hd_i8",
            ),
            KvStorage::StdFp8 => check(
                unsafe {
                    ffi::lk_attention_hd_fp8(
                        q_ptr,
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu,
                        d_lens,
                        d_tables,
                        sel_ptr,
                        nsel_ptr,
                        max_sel as i32,
                        max_blocks as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        layer.storage.row_bytes(row_len) as i32,
                        n_tokens as i32,
                        split_ptr,
                        splits as i32,
                        out_ptr,
                    )
                },
                "attention_hd_fp8",
            ),
            KvStorage::F16 => check(
                unsafe {
                    ffi::lk_attention_hd_f16(
                        q_ptr,
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu,
                        d_lens,
                        d_tables,
                        sel_ptr,
                        nsel_ptr,
                        max_sel as i32,
                        max_blocks as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        n_tokens as i32,
                        split_ptr,
                        splits as i32,
                        out_ptr,
                    )
                },
                "attention_hd_f16",
            ),
            _ => unreachable!("std_split_attention called with unsupported storage"),
        }
    }

    fn weight(&self, prefix: &str) -> Result<Arc<CudaWeight>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .cloned()
            .ok_or_else(|| EngineError::MissingWeight(prefix.to_string()))
    }

    fn insert_weight(&self, key: String, w: CudaWeight) {
        self.weights
            .write()
            .expect("weights")
            .insert(key, Arc::new(w));
        self.l2_prefetch_cache.lock().expect("l2_prefetch").clear();
    }

    pub(crate) fn weights_batch<const N: usize>(
        &self,
        prefixes: [&str; N],
    ) -> Result<[Arc<CudaWeight>; N]> {
        let map = self.weights.read().expect("weights");
        let mut out: [Option<Arc<CudaWeight>>; N] = std::array::from_fn(|_| None);
        for (i, &p) in prefixes.iter().enumerate() {
            out[i] = Some(
                map.get(p)
                    .cloned()
                    .ok_or_else(|| EngineError::MissingWeight(p.to_string()))?,
            );
        }
        Ok(out.map(|x| x.expect("resolved above")))
    }

    pub(crate) fn weights_pair_opt(
        &self,
        a: &str,
        b: &str,
    ) -> (Option<Arc<CudaWeight>>, Option<Arc<CudaWeight>>) {
        let map = self.weights.read().expect("weights");
        (map.get(a).cloned(), map.get(b).cloned())
    }

    fn buf<'a>(&self, t: &'a TensorHandle) -> Result<&'a Arc<DeviceBuffer>> {
        t.expect_payload::<Arc<DeviceBuffer>>("cuda")
    }

    /// Wrap a device buffer as a tensor; under capture the handle is also
    /// recorded as an op output so a replay can hand it back without work.
    fn tensor(&self, shape: Vec<usize>, data: DeviceBuffer) -> TensorHandle {
        let t = TensorHandle::new(shape, Arc::new(Arc::new(data)));
        // the warm-up pass records too, so the buffer high-water mark
        // includes the outputs a capture keeps alive
        if matches!(
            self.graph.mode(),
            graph::Mode::Capturing | graph::Mode::Warming
        ) {
            self.graph.record_output(&t);
        }
        t
    }

    /// Wrap a device buffer as a tensor without recording it in `graph.outputs`
    /// (used for intermediate buffers owned inside a composite op like `mla_block`).
    fn tensor_unrecorded(&self, shape: Vec<usize>, data: DeviceBuffer) -> TensorHandle {
        TensorHandle::new(shape, Arc::new(Arc::new(data)))
    }

    /// Host u32/i32 values as a device buffer (a graph site when recording).
    fn host_input_u32(&self, v: &[u32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    /// Lazily build and cache device-resident `[n_experts]` local GPU0 blob pointer
    /// and scale tables for a 100%-GPU-resident MoE layer. Automatically invalidated
    /// if `tier.grid_epoch` advances.
    fn ensure_layer_gpu_moe_table(
        &self,
        tier: &ExpertTier,
        layer: usize,
        experts_prefix: &str,
        n_experts: usize,
    ) -> Result<Option<(Arc<DeviceBuffer>, Arc<DeviceBuffer>)>> {
        if !tier.is_layer_fully_local(layer, n_experts) {
            return Ok(None);
        }
        let epoch = tier.grid_epoch.load(std::sync::atomic::Ordering::Acquire);
        {
            let guard = self.gpu_moe_tables.lock().expect("gpu_moe_tables");
            if let Some(t) = guard.get(&layer) {
                if t.epoch == epoch && t.n_experts == n_experts {
                    let hit_n = t
                        .touch_counter
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let need_touch = hit_n.is_multiple_of(8);
                    let slots_copy = need_touch.then(|| t.slots.clone());
                    let res = (Arc::clone(&t.blobs), Arc::clone(&t.scales));
                    drop(guard);
                    if let Some(slots) = slots_copy {
                        tier.touch_slots_batch(&slots);
                    }
                    return Ok(Some(res));
                }
            }
        }
        if !matches!(self.graph.mode(), graph::Mode::Idle | graph::Mode::Warming) {
            return Ok(None);
        }
        let meta_table = self.get_expert_meta(experts_prefix, n_experts)?;
        let mut ptrs: Vec<*const u8> = Vec::with_capacity(n_experts);
        let mut scales: Vec<f32> = Vec::with_capacity(n_experts * 4);
        let mut slots: Vec<usize> = Vec::with_capacity(n_experts);
        for (ex, meta_opt) in meta_table.experts.iter().enumerate().take(n_experts) {
            let Some(slot) = tier.lookup_fast(layer, ex) else {
                return Ok(None);
            };
            if tier.is_peer(slot) {
                return Ok(None);
            }
            let Some(meta) = meta_opt.as_ref() else {
                return Ok(None);
            };
            slots.push(slot);
            ptrs.push(tier.ptr(slot));
            scales.extend_from_slice(&meta.scales);
        }
        if tier.grid_epoch.load(std::sync::atomic::Ordering::Acquire) != epoch
            || !tier.is_layer_fully_local(layer, n_experts)
        {
            return Ok(None);
        }
        let blobs = Arc::new(DeviceBuffer::from_bytes(ptr_bytes(&ptrs))?);
        let scales_buf = Arc::new(DeviceBuffer::from_slice(&scales)?);
        let mut guard = self.gpu_moe_tables.lock().expect("gpu_moe_tables");
        guard.insert(
            layer,
            LayerGpuMoeTable {
                epoch,
                n_experts,
                blobs: Arc::clone(&blobs),
                scales: Arc::clone(&scales_buf),
                slots: slots.into_boxed_slice(),
                touch_counter: std::sync::atomic::AtomicU64::new(1),
            },
        );
        Ok(Some((blobs, scales_buf)))
    }

    /// Create the expert tier: `slots` of `slot_bytes` (or as many as the
    /// free memory above `reserve_bytes` allows, capped at the total number of
    /// loaded routed expert blobs or `LK_EXPERT_SLOTS` when auto-sizing so
    /// large-VRAM cards do not waste VRAM on unreachable empty slots). Idempotent.
    pub fn init_expert_tier(
        &self,
        slot_bytes: usize,
        slots: Option<usize>,
        reserve_bytes: usize,
    ) -> Result<usize> {
        let mut guard = self.expert_tier.lock().expect("tier");
        if let Some(t) = guard.as_ref() {
            return Ok(t.capacity());
        }
        let (free, total) = self.memory_info()?;
        // the pool allocator may hold freed blocks: never plan above the card
        let budget = free.min(total).saturating_sub(reserve_bytes);
        let cap = if slots.is_none() {
            let loaded_blobs = self
                .weights
                .read()
                .expect("weights")
                .keys()
                .filter(|k| k.ends_with(".blob") && k.contains(".experts."))
                .count();
            let env_cap = std::env::var("LK_EXPERT_SLOTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&c| c > 0);
            env_cap.or((loaded_blobs > 0).then_some(loaded_blobs))
        } else {
            None
        };
        let mut local_slots = slots.unwrap_or_else(|| budget / slot_bytes.max(1));
        if slots.is_none() {
            if let Some(c) = cap {
                local_slots = local_slots.min(c);
            }
        }
        let peer_cap = if slots.is_none() {
            cap.map(|c| c.saturating_sub(local_slots))
        } else {
            None
        };
        // a second GPU becomes a peer tier: its slots are read over P2P, which
        // is ~10x faster than reading pinned host memory from a kernel
        let peer = self.alloc_peer_tier(slot_bytes, reserve_bytes.min(384 << 20), peer_cap);
        let peer_slots = peer.as_ref().map(|p| p.slots).unwrap_or(0);
        if local_slots + peer_slots == 0 {
            eprintln!("expert tier: 0 local + 0 peer slots available; leaving tier disabled");
            return Ok(0);
        }
        let tier = Arc::new(ExpertTier::new(
            slot_bytes,
            local_slots,
            peer,
            self.options.device,
        )?);
        let n = tier.capacity();
        eprintln!("expert tier: local {local_slots} slots + peer {peer_slots} slots");
        // Pre-warm GPU0/GPU1 cuBLAS handles and TC prefill ring buffers while
        // still in startup so the first multi-token prompt avoids a one-shot stall.
        if !self.no_tc_prefill {
            let peer_dev = tier.peer_device().unwrap_or(-1);
            let (exp_ffn, exp_hidden) = self
                .weight("blk.1.experts.0.gate")
                .map(|w| (w.rows() as i32, w.cols() as i32))
                .unwrap_or((1536, 1536));
            let _ = unsafe {
                ffi::lk_prefill_tc_warmup(
                    self.options.device,
                    peer_dev,
                    slot_bytes,
                    exp_hidden,
                    exp_ffn,
                )
            };
        }
        *guard = Some(tier);
        Ok(n)
    }

    /// A local-readable pointer for a tier slot: local slots pass through;
    /// peer slots are copied into a round-robin local scratch slot first (the
    /// copy is stream-ordered before the MoE kernel that reads it).
    #[allow(dead_code)]
    fn stage_slot(&self, tier: &ExpertTier, slot: usize) -> Result<*const u8> {
        if !tier.is_peer(slot) {
            return Ok(tier.ptr(slot));
        }
        // Stage peer experts into a local scratch slot with one bulk D2D copy
        // (~59 GB/s) and let the kernel read local HBM. The MoE kernels read
        // 36-byte blocks scattered across the row, which is far slower over
        // PCIe than a bulk copy + local read. LK_PEER_DIRECT skips the copy
        // (only worth it for kernels that stream peer memory contiguously).
        if std::env::var_os("LK_PEER_DIRECT").is_some() {
            return Ok(tier.ptr(slot));
        }
        let mut guard = self.peer_scratch.lock().expect("scratch");
        if guard.is_none() {
            let sb = tier.slot_bytes;
            // Cap peer staging scratch at ~256 MiB so large DeepSeek-V4.1 experts
            // (10-16 MiB/slot) don't consume 1+ GiB out of --vram-reserve-mib.
            let slots = ((256usize << 20) / sb.max(1)).clamp(4, 64);
            *guard = Some(PeerScratch {
                buf: DeviceBuffer::alloc((sb * slots).div_ceil(4))?,
                slot_bytes: sb,
                slots,
                next: 0,
            });
        }
        let sc = guard.as_mut().unwrap();
        let idx = sc.next % sc.slots;
        sc.next = sc.next.wrapping_add(1);
        let dst = unsafe { (sc.buf.as_mut_ptr() as *mut u8).add(idx * sc.slot_bytes) };
        check(
            unsafe {
                ffi::lk_cuda_copy_auto(
                    dst as *mut c_void,
                    tier.ptr(slot) as *const c_void,
                    sc.slot_bytes,
                )
            },
            "peer stage",
        )?;
        Ok(dst as *const u8)
    }

    /// BAR1 size of a device from sysfs (the P2P-mappable window).
    #[allow(dead_code)]
    fn peer_bar1_bytes(&self, device: i32) -> Option<usize> {
        let mut buf = [0i8; 64];
        if unsafe { ffi::lk_cuda_pci_bus_id(device, buf.as_mut_ptr(), buf.len() as i32) } != 0 {
            return None;
        }
        let id: String = buf
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8 as char)
            .collect();
        let id = id.trim().to_lowercase();
        let path = format!("/sys/bus/pci/devices/{id}/resource");
        let text = std::fs::read_to_string(path).ok()?;
        // line 1 (0-based) is BAR1: start end flags
        let line = text.lines().nth(1)?;
        let mut it = line.split_whitespace();
        let start = usize::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
        let end = usize::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
        if end < start || end == 0 {
            return None;
        }
        Some(end - start + 1)
    }

    /// Allocate resident expert slots on a second GPU operating as an
    /// independent Compute Peer: the peer runs NVFP4 MoE kernels locally at
    /// full GDDR7 bandwidth (~617 GB/s) and exchanges only tiny activation /
    /// partial-sum tensors (~6 KB/token), so PHB/PCIe bandwidth and BAR1 size
    /// never bottleneck weight reads.
    fn alloc_peer_tier(
        &self,
        slot_bytes: usize,
        _reserve_bytes: usize,
        max_slots: Option<usize>,
    ) -> Option<PeerSlots> {
        if std::env::var_os("LK_NO_PEER").is_some() || max_slots == Some(0) {
            return None;
        }
        let dev = self.options.device;
        for peer in 0..8i32 {
            if peer == dev {
                continue;
            }
            let (mut free, mut total) = (0usize, 0usize);
            if unsafe { ffi::lk_cuda_peer_free(peer, &mut free, &mut total) } != 0 || total == 0 {
                continue;
            }
            if unsafe { ffi::lk_peer_init(dev, peer) } != 0 {
                eprintln!("peer GPU {peer}: lk_peer_init failed, skipping peer compute tier");
                continue;
            }
            // Reserve headroom on peer GPU1 for MoE activations + N_SLOTS=8 prefill ring (512 MiB).
            // GPU1 never runs attention/engram/KV-cache, so do NOT inherit GPU0's 2 GiB reserve!
            let peer_reserve = 512usize << 20;
            let mut slots = free.saturating_sub(peer_reserve) / slot_bytes.max(1);
            if let Some(cap) = max_slots {
                slots = slots.min(cap);
            }
            if let Ok(v) = std::env::var("LK_PEER_SLOTS") {
                if let Ok(n) = v.parse::<usize>() {
                    slots = slots.min(n);
                }
            }
            if slots == 0 {
                continue;
            }
            let bytes = slots * slot_bytes;
            let ptr = unsafe { ffi::lk_cuda_malloc_on(peer, bytes) };
            if ptr.is_null() {
                continue;
            }
            eprintln!(
                "peer GPU {peer}: compute peer enabled, {slots} slots ({:.2} GiB local VRAM)",
                bytes as f64 / 1073741824.0
            );
            return Some(PeerSlots {
                ptr,
                device: peer,
                slots,
            });
        }
        None
    }

    /// A host-resident blob weight's bytes (for tier warm-up).
    pub fn weight_blob(&self, prefix: &str) -> Result<bytes::Bytes> {
        match &*self.weight(prefix)? {
            CudaWeight::HostPacked { data, .. } => Ok(data.clone()),
            _ => Err(EngineError::Backend(format!("{prefix} is not a host blob"))),
        }
    }

    /// Return `(gate, up, down)` host-packed raw byte slices for an expert
    /// loaded from GGUF or `.basalt` under `prefix` (e.g. `blk.0.experts.3`).
    pub fn host_expert_tri_bytes(
        &self,
        prefix: &str,
    ) -> Result<(bytes::Bytes, bytes::Bytes, bytes::Bytes)> {
        let get = |s: &str| -> Result<bytes::Bytes> {
            match &*self.weight(s)? {
                CudaWeight::HostPacked { data, .. } => Ok(data.clone()),
                CudaWeight::HostF32 { data, .. } => {
                    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    Ok(bytes::Bytes::from(bytes))
                }
                _ => Err(EngineError::Backend(format!(
                    "{s} is not a host expert weight"
                ))),
            }
        };
        Ok((
            get(&format!("{prefix}.gate"))?,
            get(&format!("{prefix}.up"))?,
            get(&format!("{prefix}.down"))?,
        ))
    }

    /// Byte size of one expert tier slot probed from `blk.{first_moe_layer}.experts.0`:
    /// uses `.blob` if present (`.basalt`), else `gate + up + down` byte length (GGUF).
    pub fn expert_slot_bytes(&self, first_moe_layer: usize) -> usize {
        let base = format!("blk.{first_moe_layer}.experts.0");
        if let Ok(b) = self.weight_blob(&format!("{base}.blob")) {
            return b.len();
        }
        if let Ok((g, u, d)) = self.host_expert_tri_bytes(&base) {
            return g.len() + u.len() + d.len();
        }
        0
    }

    /// Maximum expert byte length across all layers `[first_moe_layer..num_layers)`
    /// (probing `experts.0` per layer, plus scanning all experts if sizes vary).
    /// Prevents under-sizing `slot_bytes` on mixed-quant GGUFs (`UD-*`, `AD-*`, `GSQ-RCO`).
    pub fn max_expert_slot_bytes(
        &self,
        first_moe_layer: usize,
        num_layers: usize,
        num_experts: usize,
    ) -> usize {
        let mut max_b = 0usize;
        for l in first_moe_layer..num_layers {
            let b0 = self.expert_slot_bytes(l);
            if b0 > max_b {
                max_b = b0;
            }
            if num_experts > 1 {
                // Sample last expert as well in case per-expert rates vary within a layer.
                let last = format!("blk.{l}.experts.{}", num_experts - 1);
                if let Ok(b) = self.weight_blob(&format!("{last}.blob")) {
                    max_b = max_b.max(b.len());
                } else if let Ok((g, u, d)) = self.host_expert_tri_bytes(&last) {
                    max_b = max_b.max(g.len() + u.len() + d.len());
                }
            }
        }
        max_b
    }

    /// Replace the backing host `Bytes` of a `HostPacked` weight (used after
    /// exclusive RAM staging) and invalidate cached expert pointer tables.
    pub fn rebind_host_weight(&self, prefix: &str, new_data: bytes::Bytes) -> Result<()> {
        let mut weights = self.weights.write().expect("weights");
        let Some(existing) = weights.get(prefix).cloned() else {
            return Err(EngineError::MissingWeight(prefix.to_string()));
        };
        let updated = match &*existing {
            CudaWeight::HostPacked {
                dtype, rows, cols, ..
            } => Arc::new(CudaWeight::HostPacked {
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
                data: new_data,
            }),
            _ => {
                return Err(EngineError::Backend(format!(
                    "{prefix}: rebind_host_weight requires HostPacked"
                )));
            }
        };
        weights.insert(prefix.to_string(), updated);
        drop(weights);
        self.invalidate_expert_meta();
        Ok(())
    }

    /// Clear cached per-layer host expert pointer tables after rebinding host buffers.
    pub fn invalidate_expert_meta(&self) {
        self.expert_meta.lock().expect("expert_meta").clear();
    }

    /// Install a bounded Tier-2 RAM LRU/heat cache for non-VRAM experts.
    pub fn init_host_expert_cache(&self, cache: Arc<host_cache::HostExpertCache>) {
        *self.host_expert_cache.lock().expect("host_cache") = Some(cache);
    }

    /// Return the installed Tier-2 host expert cache, if any.
    pub fn host_expert_cache(&self) -> Option<Arc<host_cache::HostExpertCache>> {
        self.host_expert_cache.lock().expect("host_cache").clone()
    }

    /// Snapshot of `(blk_layer, expert)` pairs currently resident in Tier-1 VRAM
    /// (local GPU 0 + peer GPU 1), for exclusive host RAM placement.
    pub fn resident_experts(&self) -> HashSet<(usize, usize)> {
        self.expert_tier
            .lock()
            .expect("tier")
            .as_ref()
            .map(|t| t.resident_experts())
            .unwrap_or_default()
    }

    /// (capacity, resident, hits, misses) of the expert tier.
    pub fn expert_tier_stats(&self) -> Option<(usize, usize, usize, usize)> {
        let guard = self.expert_tier.lock().expect("tier");
        guard.as_ref().map(|t| {
            (
                t.capacity(),
                t.resident(),
                t.hits.load(std::sync::atomic::Ordering::Relaxed) as usize,
                t.misses.load(std::sync::atomic::Ordering::Relaxed) as usize,
            )
        })
    }

    /// Warm the tier from a Basalt routing profile (`<version, layers,
    /// experts, slots, ranked>` then `ranked` x (`layer`, `expert`) u16).
    pub fn warm_expert_tier_from_profile(
        &self,
        path: &std::path::Path,
        first_moe_layer: usize,
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let parsed = engine_core::profile::parse_expert_profile(path, first_moe_layer)?;
        self.warm_expert_tier_pairs(&parsed.ranked, blob)
    }

    /// Warm any remaining free slots in the expert tier from an explicit list of
    /// `(layer, expert)` pairs (already-resident pairs are skipped).
    pub fn warm_expert_tier_pairs(
        &self,
        pairs: &[(usize, usize)],
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let tier = self
            .expert_tier
            .lock()
            .expect("tier")
            .clone()
            .ok_or_else(|| EngineError::Backend("expert tier not initialized".into()))?;
        let n = tier.warm(pairs, blob)?;
        flush_pending_cpu_moe();
        unsafe { ffi::lk_cuda_synchronize() };
        Ok(n)
    }

    /// A device vector of `n` ones (grown on demand).
    fn ones_vector(&self, n: usize) -> Result<Arc<DeviceBuffer>> {
        let mut guard = self.ones.lock().expect("ones");
        if let Some((len, buf)) = guard.as_ref() {
            if *len >= n {
                return Ok(Arc::clone(buf));
            }
        }
        let len = n.max(16384);
        let buf = Arc::new(DeviceBuffer::from_slice(&vec![1f32; len])?);
        if guard.is_some() {
            bump_pool_drain_epoch();
        }
        *guard = Some((len, Arc::clone(&buf)));
        Ok(buf)
    }

    /// A host-resident weight uploaded for one call; device weights pass through.
    fn upload(&self, w: &Arc<CudaWeight>) -> Result<Arc<CudaWeight>> {
        match &**w {
            CudaWeight::HostPacked {
                dtype,
                rows,
                cols,
                data,
            } => Ok(Arc::new(CudaWeight::Packed {
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
                data: Arc::new(DeviceBuffer::from_bytes(data)?),
            })),
            _ => Ok(Arc::clone(w)),
        }
    }

    fn host_input_i32(&self, v: &[i32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    fn host_input_f32(&self, v: &[f32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    /// Replay short-circuit: the recorded output of this op, if replaying.
    fn replaying(&self) -> Option<TensorHandle> {
        self.graph.next_output()
    }

    /// `x[m,k] @ w[n,k]^T` with GEMV / GEMM / packed dispatch.
    /// `x[m,k] @ W[n,k]^T`. The GEMV kernels carry at most 4 token rows, so
    /// wider batches are chunked through them (no dequantization scratch);
    /// the F32 GEMM path handles big prefills directly.
    fn matmul(
        &self,
        x: &Arc<DeviceBuffer>,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let out = DeviceBuffer::alloc(m * n)?;
        self.matmul_ptr_into(x.as_ptr(), m, k, w, n, out.as_mut_ptr(), profile)?;
        Ok(self.tensor(vec![m, n], out))
    }

    /// `x_ptr[m, k] @ w[n, k]^T -> out_ptr[m, n]` using full GEMV/GEMM/TC dispatch.
    #[allow(clippy::too_many_arguments)]
    fn matmul_ptr_into(
        &self,
        x_ptr: *const f32,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        out_ptr: *mut f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<()> {
        let gemv = profile.matmul_kernel(m) == engine_core::MatmulKernel::Gemv;
        // Tensor Core GEMM dispatch:
        // - Q8_0: warp-coalesced Split-K INT8 MMA (`k_gemm_q8_i8_warp_tc`, 0 FP16 VRAM scratch)
        //   wins once m >= 7 (or m == 6 on wide k >= 8192) up to m <= 64, eliminating the m=8
        //   dp4a register-spill cliff; cuBLAS FP16 TC handles m > 64 compute-bound prefills.
        // - PackedQ8R: dequant->FP16 + cuBLAS TC wins once m >= 12.
        // - Q4_0 (0.56 B/elem): 8-row RPW=2 GEMV beats TC up to m < 32 (huge win for DFly2 B=4 W=4!).
        // - Q4K / NVFP4 (4-row GEMV): TC wins once m >= 16.
        let allow_tc = !self.no_tc_gemm
            && match w {
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                } => m >= self.q8_tc_min_m || (self.q8_tc_min_m == 7 && m == 6 && k >= 8192),
                CudaWeight::PackedQ8R { .. } => m >= 12,
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    ..
                } => m >= 32,
                CudaWeight::Packed {
                    dtype: QuantType::Q4K,
                    ..
                } => m >= 9,
                _ => m >= 16,
            };
        match w {
            CudaWeight::Packed { dtype, data, .. } if allow_tc => {
                let dt = match dtype {
                    QuantType::Nvfp4 => Some(40),
                    other => {
                        let id = gguf_dtype_id(*other);
                        if id >= 0 {
                            Some(id)
                        } else {
                            None
                        }
                    }
                };
                if let Some(dt) = dt {
                    check(
                        unsafe {
                            ffi::lk_gemm_quant_fp16_tc(
                                dt,
                                data.as_ptr() as *const u8,
                                x_ptr,
                                out_ptr,
                                m as i32,
                                k as i32,
                                n as i32,
                            )
                        },
                        "gemm_quant_fp16_tc",
                    )?;
                } else {
                    for c in (0..m).step_by(4) {
                        let mc = (m - c).min(4);
                        self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                            out_ptr.add(c * n)
                        })?;
                    }
                }
            }
            CudaWeight::PackedQ8R { data, .. } if allow_tc => {
                check(
                    unsafe {
                        ffi::lk_gemm_quant_fp16_tc(
                            80,
                            data.as_ptr() as *const u8,
                            x_ptr,
                            out_ptr,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    },
                    "gemm_q8r_fp16_tc",
                )?;
            }
            CudaWeight::Bf16 { data, .. } => {
                check(
                    unsafe {
                        ffi::lk_cuda_linear_bf16(
                            x_ptr,
                            data.as_ptr() as *const u16,
                            out_ptr,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    },
                    "linear_bf16",
                )?;
            }
            CudaWeight::F32 { .. } if !gemv => {
                self.matmul_launch(x_ptr, m, k, w, n, out_ptr)?;
            }
            CudaWeight::Packed {
                dtype:
                    QuantType::Q8_0
                    | QuantType::Q4_0
                    | QuantType::Q4K
                    | QuantType::Mxfp4
                    | QuantType::Iq4Nl,
                ..
            } => {
                // Q8_0, Q4_0, Q4_K, MXFP4, and IQ4_NL GEMV kernels handle up to 8 rows in a single
                // pass, halving weight bandwidth for 5..8-token decode/verify.
                for c in (0..m).step_by(8) {
                    let mc = (m - c).min(8);
                    self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                        out_ptr.add(c * n)
                    })?;
                }
            }
            _ => {
                for c in (0..m).step_by(4) {
                    let mc = (m - c).min(4);
                    self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                        out_ptr.add(c * n)
                    })?;
                }
            }
        }
        Ok(())
    }

    /// One kernel launch for at most 4 token rows (the kernels' accumulator
    /// limit) or the F32 GEMM for any `m`.
    fn matmul_launch(
        &self,
        x: *const f32,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        out: *mut f32,
    ) -> Result<()> {
        let r = match w {
            CudaWeight::PackedQ8R { data, .. } if m == 1 && k <= 12288 => unsafe {
                ffi::lk_cuda_gemv_q8_0r(x, data.as_ptr() as *const u8, out, k as i32, n as i32)
            },
            CudaWeight::PackedQ8R {
                data, rows, cols, ..
            } => {
                // prefill: dequantize the repacked rows to a scratch, then GEMM
                let scratch = DeviceBuffer::alloc(rows * cols)?;
                check(
                    unsafe {
                        ffi::lk_dequant_rows_q8_0r(
                            data.as_ptr() as *const u8,
                            scratch.as_mut_ptr(),
                            *rows as i32,
                            k as i32,
                        )
                    },
                    "dequant_rows_q8_0r",
                )?;
                unsafe { ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32) }
            }
            CudaWeight::Bf16 { data, .. } => unsafe {
                ffi::lk_cuda_linear_bf16(
                    x,
                    data.as_ptr() as *const u16,
                    out,
                    m as i32,
                    k as i32,
                    n as i32,
                )
            },
            CudaWeight::HostPacked { .. } | CudaWeight::HostF32 { .. } => {
                return Err(EngineError::Backend(
                    "cuda: host weight reached matmul without upload".into(),
                ))
            }
            CudaWeight::Packed {
                dtype: QuantType::Nvfp4,
                data,
                rows,
                cols,
            } => {
                if m <= 4 {
                    unsafe {
                        ffi::lk_cuda_gemv_nvfp4(
                            x,
                            data.as_ptr() as *const u8,
                            out,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    }
                } else {
                    let scratch = DeviceBuffer::alloc(rows * cols)?;
                    check(
                        unsafe {
                            ffi::lk_dequant_nvfp4(
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                k as i32,
                            )
                        },
                        "dequant_nvfp4",
                    )?;
                    unsafe {
                        ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32)
                    }
                }
            }
            CudaWeight::F32 { data, .. } if m == 1 && k.is_multiple_of(4) => unsafe {
                ffi::lk_cuda_gemv_f32_m1(x, data.as_ptr(), out, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. }
                if (2..=8).contains(&m) && n <= 1024 && k >= 512 && k.is_multiple_of(4) =>
            unsafe {
                ffi::lk_cuda_gemv_f32_split_m(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } if m <= 4 => unsafe {
                ffi::lk_cuda_gemv_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } => unsafe {
                ffi::lk_gemm_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::Packed {
                dtype:
                    dtype @ (QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Mxfp4 | QuantType::Iq4Nl),
                data,
                ..
            } if m <= 8 => match dtype {
                QuantType::Q8_0 if m == 1 && n <= 1024 && (4096..=12224).contains(&k) => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1_split(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0
                    if !self.no_dp4a
                        && k >= 1024
                        && k.is_multiple_of(32)
                        && ((n <= 65536 && (m >= 2 || k >= 1536)) || m >= 4) =>
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_dp4a(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 if m == 1 && !self.no_m1 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 if (2..=8).contains(&m) => {
                    let wp = data.as_ptr() as *const u8;
                    unsafe {
                        ffi::lk_cuda_gemv_q8_0_multi_m(
                            x, wp, wp, wp, wp, out, out, out, out, n as i32, 0, 0, 0, 1, m as i32,
                            k as i32,
                        )
                    }
                }
                QuantType::Q8_0 => unsafe {
                    ffi::lk_cuda_gemv_q8_0(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q4_0 => unsafe {
                    ffi::lk_cuda_gemv_q4_0(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Mxfp4 => unsafe {
                    ffi::lk_cuda_gemv_mxfp4(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Iq4Nl => unsafe {
                    ffi::lk_cuda_gemv_iq4_nl(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                _ => unreachable!(),
            },
            CudaWeight::Packed { dtype, data, .. } if m <= 4 => match dtype {
                QuantType::Q4K => unsafe {
                    ffi::lk_cuda_gemv_q4_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q5K => unsafe {
                    ffi::lk_cuda_gemv_q5_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q6K => unsafe {
                    ffi::lk_cuda_gemv_q6_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Iq1S
                | QuantType::Iq1M
                | QuantType::Iq2Xxs
                | QuantType::Iq2Xs
                | QuantType::Iq2S
                | QuantType::Iq3Xxs
                | QuantType::Iq3S => unsafe {
                    ffi::lk_cuda_gemv_iq(
                        gguf_dtype_id(*dtype),
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                other => {
                    return Err(EngineError::Backend(format!(
                        "no CUDA GEMV kernel for {other}"
                    )))
                }
            },
            CudaWeight::Packed { dtype, data, .. } => {
                // packed weights with more than 4 rows: dequantize the whole
                // matrix to a scratch and run the F32 GEMM
                let dt = gguf_dtype_id(*dtype);
                if dt < 0 {
                    return Err(EngineError::Backend(format!(
                        "no dequant kernel for {dtype}"
                    )));
                }
                let scratch = DeviceBuffer::alloc(w.rows() * k)?;
                check(
                    unsafe {
                        ffi::lk_cuda_dequant_rows(
                            dt,
                            data.as_ptr() as *const u8,
                            scratch.as_mut_ptr(),
                            w.rows() as i32,
                            k as i32,
                        )
                    },
                    "dequant_rows",
                )?;
                unsafe { ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32) }
            }
        };
        check(r, "matmul")
    }
    /// Run `x[m, k] @ W[n, k]^T` where `w_ptr` points directly into a pinned
    /// device buffer (e.g. a Tier-1 `ExpertTier` slot) of packed quant `dtype`.
    #[allow(clippy::too_many_arguments)]
    fn matmul_device_ptr(
        &self,
        x: &DeviceBuffer,
        m: usize,
        k: usize,
        dtype: QuantType,
        w_ptr: *const u8,
        n: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let out = DeviceBuffer::alloc(m * n)?;
        let x_ptr = x.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let gemv = profile.matmul_kernel(m) == engine_core::MatmulKernel::Gemv;
        if dtype == QuantType::F32 {
            let r = if !gemv || m > 4 {
                unsafe {
                    ffi::lk_gemm_f32(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                }
            } else if m == 1 && k.is_multiple_of(4) {
                unsafe {
                    ffi::lk_cuda_gemv_f32_m1(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        k as i32,
                        n as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_cuda_gemv_f32(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                }
            };
            check(r, "matmul_device_ptr f32")?;
            return Ok(self.tensor(vec![m, n], out));
        }
        let allow_tc = !self.no_tc_gemm
            && match dtype {
                QuantType::Q8_0 => m >= 24,
                QuantType::Q4_0 => m >= 32,
                _ => m >= 16,
            };
        if allow_tc {
            let dt = match dtype {
                QuantType::Nvfp4 => 40,
                other => gguf_dtype_id(other),
            };
            if dt >= 0 {
                check(
                    unsafe {
                        ffi::lk_gemm_quant_fp16_tc(
                            dt, w_ptr, x_ptr, out_ptr, m as i32, k as i32, n as i32,
                        )
                    },
                    "matmul_device_ptr tc",
                )?;
                return Ok(self.tensor(vec![m, n], out));
            }
        }
        let step = match dtype {
            QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Mxfp4 | QuantType::Iq4Nl => 8,
            _ => 4,
        };
        for c in (0..m).step_by(step) {
            let mc = (m - c).min(step);
            let xp = unsafe { x_ptr.add(c * k) };
            let op = unsafe { out_ptr.add(c * n) };
            let r = match dtype {
                QuantType::Nvfp4 => unsafe {
                    ffi::lk_cuda_gemv_nvfp4(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q8_0 if mc == 1 && !self.no_m1 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(xp, w_ptr, op, k as i32, n as i32)
                },
                QuantType::Q8_0 => unsafe {
                    ffi::lk_cuda_gemv_q8_0(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q4_0 => unsafe {
                    ffi::lk_cuda_gemv_q4_0(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Mxfp4 => unsafe {
                    ffi::lk_cuda_gemv_mxfp4(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Iq4Nl => unsafe {
                    ffi::lk_cuda_gemv_iq4_nl(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q4K => unsafe {
                    ffi::lk_cuda_gemv_q4_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q5K => unsafe {
                    ffi::lk_cuda_gemv_q5_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q6K => unsafe {
                    ffi::lk_cuda_gemv_q6_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Iq1S
                | QuantType::Iq1M
                | QuantType::Iq2Xxs
                | QuantType::Iq2Xs
                | QuantType::Iq2S
                | QuantType::Iq3Xxs
                | QuantType::Iq3S => unsafe {
                    ffi::lk_cuda_gemv_iq(
                        gguf_dtype_id(dtype),
                        xp,
                        w_ptr,
                        op,
                        mc as i32,
                        k as i32,
                        n as i32,
                    )
                },
                other => {
                    let dt = gguf_dtype_id(other);
                    if dt < 0 {
                        return Err(EngineError::Backend(format!(
                            "matmul_device_ptr: unsupported dtype {other}"
                        )));
                    }
                    let scratch = DeviceBuffer::alloc(n * k)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_dequant_rows(
                                dt,
                                w_ptr,
                                scratch.as_mut_ptr(),
                                n as i32,
                                k as i32,
                            )
                        },
                        "matmul_device_ptr dequant",
                    )?;
                    unsafe {
                        ffi::lk_gemm_f32(xp, scratch.as_ptr(), op, mc as i32, k as i32, n as i32)
                    }
                }
            };
            check(r, "matmul_device_ptr")?;
        }
        Ok(self.tensor(vec![m, n], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn dsv41_single_kv_attention_impl(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected_host: Option<&[Vec<i32>]>,
        comp_selected_dev: Option<(&TensorHandle, &TensorHandle, usize)>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let raw_layer = self
            .kv
            .read()
            .expect("kv")
            .get(raw_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no KV cache for {raw_layer_prefix}"
                ))
            })?;
        let comp_layer = match comp_prefix {
            Some(p) => Some(self.kv.read().expect("kv").get(p).cloned().ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no compressed KV cache for {p}"
                ))
            })?),
            None => None,
        };
        let (n_tokens, q_cols) = q.try_dims2("dsv41_attn q")?;
        let (_, head_dim) = k_raw.try_dims2("dsv41_attn k_raw")?;
        let n_heads = q_cols / head_dim;
        let qb = self.buf(q)?;
        let kb = self.buf(k_raw)?;
        let sinks_w = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks_w else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.host_input_i32(ctx.block_tables)?;

        let mut ring_guard = raw_layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let (raw_kc_mut, ring_bases_dev, ring_cap_i32, write_slots_dev) = if let Some(
            ref mut ring,
        ) = ring_guard
        {
            let n_seqs = ctx.seq_lens.len();
            let mut ring_bases = Vec::with_capacity(n_seqs);
            let mut write_slots = vec![-1i32; n_tokens];
            let rcap = ring.ring_cap;
            for seq in 0..n_seqs {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                if ring.window + n_new > rcap {
                    return Err(EngineError::Backend(format!(
                            "swa ring overflow on {raw_layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                            ring.window
                        )));
                }
                let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                let rslot = ring.slot_for(seq_id)?;
                let base = (rslot * rcap) as i32;
                ring_bases.push(base);
                let kv_len = ctx.seq_lens[seq] as usize;
                let start_pos = kv_len - n_new;
                for j in 0..n_new {
                    let pos = start_pos + j;
                    write_slots[qs + j] = base + (pos % rcap) as i32;
                }
            }
            let d_rb = self.host_input_i32(&ring_bases)?;
            let d_ws = self.host_input_i32(&write_slots)?;
            (ring.buf.as_mut_ptr(), Some(d_rb), rcap as i32, d_ws)
        } else {
            let d_ws = self.host_input_i32(ctx.slot_mapping)?;
            (raw_layer.k.as_mut_ptr(), None, 0i32, d_ws)
        };
        let ring_bases_ptr = ring_bases_dev
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);

        let raw_row_bytes = raw_layer.storage.row_bytes(head_dim) as i32;
        let raw_mode = match raw_layer.storage {
            KvStorage::F32 => 0i32,
            KvStorage::F16 => 1i32,
            KvStorage::Dsv41Mxfp8 => 2i32,
            KvStorage::MlaInt8 { .. }
            | KvStorage::MlaFp8 { .. }
            | KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                return Err(EngineError::Backend(format!(
                    "dsv41_attention: unsupported raw KV storage {:?} on {raw_layer_prefix}",
                    raw_layer.storage
                )));
            }
        };
        match raw_mode {
            2 => check(
                unsafe {
                    ffi::lk_dsv41_kv_write_mxfp8(
                        kb.as_ptr(),
                        raw_kc_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                        raw_row_bytes,
                    )
                },
                "dsv41 kv_write mxfp8",
            )?,
            1 => check(
                unsafe {
                    ffi::lk_kv_write_single_f16(
                        kb.as_ptr(),
                        raw_kc_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write f16",
            )?,
            _ => check(
                unsafe {
                    ffi::lk_kv_write_single(
                        kb.as_ptr(),
                        raw_kc_mut,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write",
            )?,
        }

        let mut d_sel_owned: Option<DeviceBuffer> = None;
        let mut d_nsel_owned: Option<DeviceBuffer> = None;
        let (sel_ptr, nsel_ptr, max_sel) = if comp_layer.is_some() {
            if let Some((slots_t, counts_t, ms)) = comp_selected_dev {
                if ms > 0 {
                    let sb = self.buf(slots_t)?;
                    let cb = self.buf(counts_t)?;
                    (
                        sb.as_ptr() as *const i32,
                        cb.as_ptr() as *const i32,
                        ms as i32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), 0)
                }
            } else if let Some(lists) = comp_selected_host {
                let ms = lists.iter().map(Vec::len).max().unwrap_or(0);
                if ms > 0 {
                    let mut flat = vec![0i32; lists.len() * ms];
                    let mut counts = vec![0i32; lists.len()];
                    for (i, l) in lists.iter().enumerate() {
                        counts[i] = l.len() as i32;
                        flat[i * ms..i * ms + l.len()].copy_from_slice(l);
                    }
                    d_sel_owned = Some(self.host_input_i32(&flat)?);
                    d_nsel_owned = Some(self.host_input_i32(&counts)?);
                    (
                        d_sel_owned.as_ref().unwrap().as_ptr() as *const i32,
                        d_nsel_owned.as_ref().unwrap().as_ptr() as *const i32,
                        ms as i32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), 0)
                }
            } else {
                (std::ptr::null(), std::ptr::null(), 0)
            }
        } else {
            (std::ptr::null(), std::ptr::null(), 0)
        };
        let _ = (&d_sel_owned, &d_nsel_owned);

        let (comp_ptr, comp_mode, comp_row_bytes) = match comp_layer.as_ref() {
            Some(cl) => {
                let cm = match cl.storage {
                    KvStorage::F32 => 0i32,
                    KvStorage::F16 => 1i32,
                    KvStorage::Dsv41CompFp4 { .. } => 2i32,
                    KvStorage::MlaInt8 { .. }
                    | KvStorage::MlaFp8 { .. }
                    | KvStorage::StdInt8
                    | KvStorage::StdFp8
                    | KvStorage::Dsv41Mxfp8 => {
                        return Err(EngineError::Backend(format!(
                            "dsv41_attention: unsupported compressed KV storage {:?}",
                            cl.storage
                        )));
                    }
                };
                let rb = cl.storage.row_bytes(cl.num_kv_heads * cl.head_dim) as i32;
                (cl.k.as_ptr() as *const c_void, cm, rb)
            }
            None => (std::ptr::null(), 0, 0),
        };
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        check(
            unsafe {
                ffi::lk_dsv41_attention(
                    qb.as_ptr(),
                    raw_kc_mut as *const c_void,
                    raw_mode,
                    raw_row_bytes,
                    ring_bases_ptr,
                    ring_cap_i32,
                    comp_ptr,
                    comp_mode,
                    comp_row_bytes,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    ctx.seq_lens.len() as i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    raw_layer.block_size as i32,
                    n_heads as i32,
                    head_dim as i32,
                    1.0 / (head_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    n_tokens as i32,
                    out.as_mut_ptr(),
                )
            },
            "dsv41_attention",
        )?;
        drop(ring_guard);
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    /// Inner MLA attention implementation shared by `mla_attention` (FP32 `q`)
    /// and `mla_block` (zero-copy preloaded FP16 `g_mla_q_fp16` when `q_opt` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn mla_attention_inner(
        &self,
        q_opt: Option<&TensorHandle>,
        n_tokens: usize,
        n_heads: usize,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
        record_output: bool,
        out_to_fp16: bool,
    ) -> Result<TensorHandle> {
        if n_tokens > 64 && self.graph.mode() == graph::Mode::Idle {
            self.evict_dfly_graphs();
        }
        let row_len = k.try_dims2("mla k")?.1;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("mla_attention: no KV cache for {layer_prefix}"))
            })?;
        if layer.head_dim != row_len || layer.num_kv_heads != 1 || kv_lora > row_len {
            return Err(EngineError::Backend(format!(
                "mla_attention: cache {layer_prefix} is {} x {}, q row {row_len}, kv_lora {kv_lora}",
                layer.num_kv_heads, layer.head_dim
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        if sinks.len != n_heads {
            return Err(EngineError::WeightShape {
                prefix: sinks_prefix.to_string(),
                expected: vec![n_heads],
                got: vec![sinks.len],
            });
        }
        if let KvStorage::MlaInt8 {
            kv_lora: l_kv_lora,
            rope: l_rope,
        }
        | KvStorage::MlaFp8 {
            kv_lora: l_kv_lora,
            rope: l_rope,
        } = layer.storage
        {
            if kv_lora != l_kv_lora || (row_len - kv_lora) != l_rope {
                return Err(EngineError::Backend(format!(
                    "mla_attention: quantized MLA cache {layer_prefix} is ({l_kv_lora}+{l_rope}), got ({kv_lora}+{})",
                    row_len - kv_lora
                )));
            }
        }
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;

        // SWA ring layers write/read a compact per-sequence ring instead of the full page pool.
        let mut ring_guard = layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let (kc_ptr_mut, ring_bases_dev, ring_cap_i32, write_slots_dev) = if let Some(
            ref mut ring,
        ) = ring_guard
        {
            let n_seqs = ctx.seq_lens.len();
            let mut ring_bases = Vec::with_capacity(n_seqs);
            let mut write_slots = vec![-1i32; n_tokens];
            let rcap = ring.ring_cap;
            for seq in 0..n_seqs {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                if ring.window + n_new > rcap {
                    return Err(EngineError::Backend(format!(
                            "swa ring overflow on {layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                            ring.window
                        )));
                }
                let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                let rslot = ring.slot_for(seq_id)?;
                let base = (rslot * rcap) as i32;
                ring_bases.push(base);
                let kv_len = ctx.seq_lens[seq] as usize;
                let start_pos = kv_len - n_new;
                for j in 0..n_new {
                    let pos = start_pos + j;
                    write_slots[qs + j] = base + (pos % rcap) as i32;
                }
            }
            let d_rb = self.host_input_i32(&ring_bases)?;
            let d_ws = self.host_input_i32(&write_slots)?;
            (ring.buf.as_mut_ptr(), Some(d_rb), rcap as i32, d_ws)
        } else {
            let d_ws = self.host_input_i32(ctx.slot_mapping)?;
            (layer.k.as_mut_ptr(), None, 0i32, d_ws)
        };
        let ring_bases_ptr = ring_bases_dev
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);

        // sparse selection: prefer explicit host list if provided, otherwise consume
        // GPU-resident cell list staged by `hy4_indexer_paged_select_device` (zero D2H/H2D!).
        let pending_sel = self
            .pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        let mut _keep_sel_host: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let mut _keep_sel_arc: Option<Arc<CudaSparseSel>> = None;
        let (sel_ptr, nsel_ptr, max_sel) = match selected {
            Some(lists) if !lists.is_empty() => {
                let max_sel = lists.iter().map(Vec::len).max().unwrap_or(0);
                let mut flat = vec![0i32; lists.len() * max_sel];
                let mut counts = vec![0i32; lists.len()];
                for (i, l) in lists.iter().enumerate() {
                    counts[i] = l.len() as i32;
                    flat[i * max_sel..i * max_sel + l.len()].copy_from_slice(l);
                }
                let d_sel = self.host_input_i32(&flat)?;
                let d_nsel = self.host_input_i32(&counts)?;
                let sp = d_sel.as_ptr() as *const i32;
                let np = d_nsel.as_ptr() as *const i32;
                _keep_sel_host = Some((d_sel, d_nsel));
                (sp, np, max_sel as i32)
            }
            _ => match pending_sel {
                Some(p) if p.sel.n_rows == n_tokens && p.sel.max_sel > 0 => {
                    let sp = p.sel.d_sel.as_ptr() as *const i32;
                    let np = p.sel.d_nsel.as_ptr() as *const i32;
                    let ms = p.sel.max_sel as i32;
                    _keep_sel_arc = Some(p.sel);
                    (sp, np, ms)
                }
                _ => (std::ptr::null(), std::ptr::null(), 0),
            },
        };
        if self.graph.mode() == graph::Mode::Replaying {
            drop(ring_guard);
            if record_output {
                return self
                    .replaying()
                    .ok_or_else(|| EngineError::Backend("mla_attention replay".into()));
            }
            return Ok(TensorHandle::new(
                vec![n_tokens, n_heads * kv_lora],
                Arc::new(()),
            ));
        }
        let qb_opt = match q_opt {
            Some(q) => Some(self.buf(q)?),
            None => None,
        };
        let kb = self.buf(k)?;

        match layer.storage {
            KvStorage::MlaInt8 { .. } => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_i8_mla(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            kv_lora as i32,
                            (row_len - kv_lora) as i32,
                        )
                    },
                    "mla kv_write i8",
                )?;
            }
            KvStorage::MlaFp8 { .. } => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_fp8_mla(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            kv_lora as i32,
                            (row_len - kv_lora) as i32,
                        )
                    },
                    "mla kv_write fp8",
                )?;
            }
            KvStorage::F16 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_f16(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write f16",
                )?;
            }
            KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: {:?} KV storage invalid for MLA layer {layer_prefix}",
                    layer.storage
                )));
            }
            KvStorage::F32 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single(
                            kb.as_ptr(),
                            kc_ptr_mut,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write",
                )?;
            }
        }
        let max_kv = if max_sel > 0 {
            max_sel
        } else {
            let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
            if window > 0 && m > window as i32 {
                m = window as i32;
            }
            m
        };
        if out_to_fp16
            && !matches!(
                layer.storage,
                KvStorage::MlaInt8 { .. } | KvStorage::MlaFp8 { .. } | KvStorage::F16
            )
        {
            drop(ring_guard);
            return Err(EngineError::Backend(format!(
                "mla_attention: direct FP16 output unsupported for {:?}",
                layer.storage
            )));
        }
        let mut out = if out_to_fp16 {
            None
        } else {
            Some(DeviceBuffer::alloc(n_tokens * n_heads * kv_lora)?)
        };
        let out_ptr = out
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let q_ptr = qb_opt.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        let rc = match layer.storage {
            KvStorage::MlaInt8 { .. } => unsafe {
                ffi::lk_mla_attention_i8(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::MlaFp8 { .. } => unsafe {
                ffi::lk_mla_attention_fp8(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::F16 => unsafe {
                ffi::lk_mla_attention_f16(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: {:?} KV storage invalid for MLA layer {layer_prefix}",
                    layer.storage
                )));
            }
            KvStorage::F32 => {
                if q_ptr.is_null() {
                    return Err(EngineError::Backend(
                        "mla_attention: null FP32 q with F32 KV storage".into(),
                    ));
                }
                unsafe {
                    ffi::lk_mla_attention(
                        q_ptr,
                        kc_ptr_mut as *const f32,
                        sinks.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        kv_lora as i32,
                        (row_len - kv_lora) as i32,
                        1.0 / (scale_dim as f32).sqrt(),
                        window as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel,
                        ring_bases_ptr,
                        ring_cap_i32,
                        n_tokens as i32,
                        out_ptr,
                    )
                }
            }
        };
        drop(ring_guard);
        check(rc, "mla_attention")?;
        let Some(out) = out else {
            return Ok(TensorHandle::new(
                vec![n_tokens, n_heads * kv_lora],
                Arc::new(()),
            ));
        };
        if record_output {
            Ok(self.tensor(vec![n_tokens, n_heads * kv_lora], out))
        } else {
            Ok(self.tensor_unrecorded(vec![n_tokens, n_heads * kv_lora], out))
        }
    }

    /// Zero-copy map a host-resident Q8_0 embedding table (`<= 1 GiB`) so GPU
    /// kernels can gather individual rows over PCIe with zero VRAM overhead.
    fn try_map_host_q8_embd(&self, prefix: &str) -> Option<Arc<MappedHostSlice>> {
        if std::env::var_os("LK_NO_MAPPED_EMBD").is_some() {
            return None;
        }
        {
            let cache = self.mapped_embd.lock().expect("mapped_embd");
            if let Some(entry) = cache.get(prefix) {
                return entry.clone();
            }
        }
        let w = self.weight(prefix).ok()?;
        let CudaWeight::HostPacked {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data,
        } = &*w
        else {
            return None;
        };
        if *rows == 0 || *cols == 0 || !cols.is_multiple_of(32) || data.is_empty() {
            return None;
        }
        let expected = (*rows) * (*cols / 32) * 34;
        if data.len() < expected || data.len() > (1usize << 30) {
            return None;
        }
        let raw_ptr = data.as_ptr() as usize;
        let page_size = 4096usize;
        let page_start = raw_ptr & !(page_size - 1);
        let page_end = (raw_ptr + data.len()).div_ceil(page_size) * page_size;
        let page_len = page_end - page_start;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::lk_cuda_host_register_mapped(
                page_start as *mut c_void,
                page_len,
                data.as_ptr() as *const c_void,
                &mut dev_ptr,
            )
        };
        let mapped = if rc == 0 && !dev_ptr.is_null() {
            Some(Arc::new(MappedHostSlice {
                page_ptr: page_start as *mut c_void,
                dev_ptr: dev_ptr as *const u8,
                rows: *rows,
                cols: *cols,
                _keepalive: Arc::clone(&w),
            }))
        } else {
            None
        };
        self.mapped_embd
            .lock()
            .expect("mapped_embd")
            .insert(prefix.to_string(), mapped.clone());
        mapped
    }

    /// Eagerly build the 2-bit screening index for large Q8_0 output heads during
    /// `finish_loading()` so VRAM is reserved before KV cache / expert tier allocation
    /// (avoiding transient low-free-VRAM fallback on first decode step).
    fn try_prebuild_q8_screen(&self, prefix: &str) {
        if std::env::var_os("LK_NO_SCREEN_HEAD").is_some() {
            return;
        }
        let Ok(w) = self.weight(prefix) else {
            return;
        };
        let CudaWeight::Packed {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data: w_q8,
        } = &*w
        else {
            return;
        };
        let (rows, k) = (*rows, *cols);
        if rows < 32768 || !k.is_multiple_of(64) || k > 8192 {
            return;
        }
        let mut map = self.q8_screens.lock().expect("q8_screens");
        if matches!(map.get(prefix), Some(Some(_))) {
            return;
        }
        let nb64 = k / 64;
        let codes_u32 = rows * nb64 * 4;
        let scales_f32 = (rows * nb64).div_ceil(2);
        let need_bytes = (codes_u32 + scales_f32) * 4;
        let free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
        if free < need_bytes + (64 << 20) {
            return;
        }
        if let (Ok(codes), Ok(scales)) = (
            DeviceBuffer::alloc_exact_bytes(codes_u32 * 4),
            DeviceBuffer::alloc_exact_bytes(scales_f32 * 4),
        ) {
            let rc = unsafe {
                ffi::lk_build_q8_screen2(
                    w_q8.as_ptr() as *const u8,
                    codes.as_mut_ptr() as *mut u32,
                    scales.as_mut_ptr() as *mut c_void,
                    rows as i32,
                    k as i32,
                )
            };
            if rc == 0 {
                map.insert(
                    prefix.to_string(),
                    Some(Arc::new(Q8Screen2 {
                        rows,
                        cols: k,
                        codes,
                        scales,
                    })),
                );
            }
        }
    }

    /// Run GPU paged indexer top-k + pool-to-cell expansion, staging the result
    /// into `pending_mla_sel` and returning the shared `Arc<CudaSparseSel>` with
    /// zero host syncs.
    #[allow(clippy::too_many_arguments)]
    fn run_hy4_indexer_paged_select_gpu(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        use_async_alloc: bool,
    ) -> Result<Option<Option<Arc<CudaSparseSel>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        if n_tokens == 0 || keep_pools == 0 || max_sel == 0 {
            return Ok(Some(None));
        }
        let mut meta = vec![0i32; 3 * n_tokens];
        let mut max_vis_i32 = 0i32;
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                let vis = (rank / kpool).min(total_pools) as i32;
                meta[t] = seq as i32;
                meta[n_tokens + t] = vis;
                meta[2 * n_tokens + t] = rank as i32;
                if vis > max_vis_i32 {
                    max_vis_i32 = vis;
                }
            }
        }
        let max_vis = max_vis_i32.max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_meta = self.host_input_i32(&meta)?;
        let p_tseq = d_meta.as_ptr() as *const i32;
        let p_tvis = unsafe { p_tseq.add(n_tokens) };
        let p_trank = unsafe { p_tseq.add(2 * n_tokens) };
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    p_tseq,
                    p_tvis,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let use_sparse_pool = use_async_alloc && n_tokens <= 32;
        let d_sel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens * max_sel)?
        } else {
            DeviceBuffer::alloc(n_tokens * max_sel)?
        };
        let d_nsel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens)?
        } else {
            DeviceBuffer::alloc(n_tokens)?
        };
        check(
            unsafe {
                ffi::lk_hy4_idx_expand_pools_to_cells(
                    d_out_pools as *const i32,
                    d_out_counts as *const i32,
                    p_tseq,
                    p_trank,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.block_size as i32,
                    kpool as i32,
                    keep_pools as i32,
                    max_sel as i32,
                    n_tokens as i32,
                    d_sel.as_mut_ptr() as *mut i32,
                    d_nsel.as_mut_ptr() as *mut i32,
                )
            },
            "hy4_idx_expand_pools_to_cells",
        )?;
        let sel = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel,
            n_rows: n_tokens,
        });
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .insert(
                layer_prefix.to_string(),
                PendingMlaSel {
                    sel: Arc::clone(&sel),
                },
            );
        Ok(Some(Some(sel)))
    }

    /// Run 2-bit screened Q8_0 rescore + stochastic sparse-Q sampling on GPU.
    /// Returns `(d_keys [m * u64], d_packed [m * (2 + 2 * MAX_DRAFT_SUPP) * u32])`
    /// where `d_packed` layout is:
    /// `[nsupp: m*u32 | draft_prob: m*f32 | ids: m*128*u32 | probs: m*128*f32]`.
    fn screen2_sample_device(
        &self,
        input: &TensorHandle,
        prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
    ) -> Result<Option<(DeviceBuffer, DeviceBuffer)>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, k) = input.try_dims2("screen2_sample_device")?;
        if !(1..=32).contains(&m)
            || params.len() != m
            || seeds.len() != m
            || !k.is_multiple_of(64)
            || k > 8192
            || std::env::var_os("LK_NO_SCREEN_HEAD").is_some()
        {
            return Ok(None);
        }
        let Ok(w) = self.weight(prefix) else {
            return Ok(None);
        };
        let CudaWeight::Packed {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data: w_q8,
        } = &*w
        else {
            return Ok(None);
        };
        if *cols != k || *rows < 32768 {
            return Ok(None);
        }
        let screen_opt = {
            let mut map = self.q8_screens.lock().expect("q8_screens");
            if let Some(Some(cached)) = map.get(prefix) {
                Some(Arc::clone(cached))
            } else {
                let nb64 = k / 64;
                let codes_u32 = rows * nb64 * 4;
                let scales_f32 = (rows * nb64).div_ceil(2);
                let need_bytes = (codes_u32 + scales_f32) * 4;
                let mut free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                if free < need_bytes + (64 << 20) {
                    pool_drain_idle();
                    free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                }
                let built = if free >= need_bytes + (64 << 20) {
                    match (
                        DeviceBuffer::alloc_exact_bytes(codes_u32 * 4),
                        DeviceBuffer::alloc_exact_bytes(scales_f32 * 4),
                    ) {
                        (Ok(codes), Ok(scales)) => {
                            let rc = unsafe {
                                ffi::lk_build_q8_screen2(
                                    w_q8.as_ptr() as *const u8,
                                    codes.as_mut_ptr() as *mut u32,
                                    scales.as_mut_ptr() as *mut c_void,
                                    *rows as i32,
                                    k as i32,
                                )
                            };
                            if rc == 0 {
                                Some(Arc::new(Q8Screen2 {
                                    rows: *rows,
                                    cols: k,
                                    codes,
                                    scales,
                                }))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(ref sc) = built {
                    map.insert(prefix.to_string(), Some(Arc::clone(sc)));
                }
                built
            }
        };
        let Some(sc) = screen_opt else {
            return Ok(None);
        };
        if sc.rows != *rows || sc.cols != k {
            return Ok(None);
        }
        // Pack per-row params: [seeds: m*8 | temps: m*4 | top_ks: m*4 | top_ps: m*4]
        let mut raw = Vec::with_capacity(m * 20);
        for &s in seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.temperature.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&(p.top_k as i32).to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.top_p.to_le_bytes());
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_keys = DeviceBuffer::zeroed_u64(m)?;
        let packed_u32 = m * (2 + 2 * MAX_SUPP);
        let d_packed = DeviceBuffer::alloc(packed_u32)?;
        let xb = self.buf(input)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_temps = unsafe { base_u8.add(m * 8) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(m * 12) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(m * 16) as *const f32 };
        let p_u32 = d_packed.as_mut_ptr() as *mut u32;
        let d_nsupp = p_u32;
        let d_draft_prob = unsafe { p_u32.add(m) as *mut f32 };
        let d_ids = unsafe { p_u32.add(2 * m) };
        let d_probs = unsafe { p_u32.add(2 * m + m * MAX_SUPP) as *mut f32 };
        check(
            unsafe {
                ffi::lk_q8_screen2_sample(
                    xb.as_ptr(),
                    w_q8.as_ptr() as *const u8,
                    sc.codes.as_ptr() as *const u32,
                    sc.scales.as_ptr() as *const c_void,
                    m as i32,
                    k as i32,
                    *rows as i32,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_keys.as_mut_ptr() as *mut u64,
                    d_nsupp,
                    d_ids,
                    d_probs,
                    d_draft_prob,
                )
            },
            "q8_screen2_sample",
        )?;
        Ok(Some((d_keys, d_packed)))
    }

    fn unpack_screen2_q(
        keys_u32: &[u32],
        packed_u32: &[u32],
        m: usize,
    ) -> (Vec<u32>, Vec<engine_core::DraftSparseDist>) {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let mut chosen_ids = Vec::with_capacity(m);
        let mut dists = Vec::with_capacity(m);
        for i in 0..m {
            let key = (keys_u32[i * 2] as u64) | ((keys_u32[i * 2 + 1] as u64) << 32);
            let tok = !(key as u32);
            chosen_ids.push(tok);
            let nsupp = (packed_u32[i] as usize).min(MAX_SUPP);
            let drafted_prob = f32::from_bits(packed_u32[m + i]);
            let id_base = 2 * m + i * MAX_SUPP;
            let pr_base = 2 * m + m * MAX_SUPP + i * MAX_SUPP;
            let mut ids = Vec::with_capacity(nsupp);
            let mut probs = Vec::with_capacity(nsupp);
            for s in 0..nsupp {
                ids.push(packed_u32[id_base + s]);
                probs.push(f32::from_bits(packed_u32[pr_base + s]));
            }
            dists.push(engine_core::DraftSparseDist {
                ids,
                probs,
                drafted_prob,
            });
        }
        (chosen_ids, dists)
    }
}

impl ComputeBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device_description(&self) -> String {
        self.device_name.clone()
    }

    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()> {
        let (rows, cols) = if weight.shape.len() == 2 {
            (weight.shape[0], weight.shape[1])
        } else {
            (1, weight.shape[0])
        };
        // Avoid uploading duplicate per-head slices (`blk.L.attn_k_b.h0..`) when
        // the parent 3-D tensor (`blk.L.attn_k_b`) is already loaded on GPU:
        // bind a zero-VRAM DeviceBuffer::view into the parent allocation.
        if let Some((parent, head_str)) = prefix.rsplit_once(".h") {
            if let Ok(head_idx) = head_str.parse::<usize>() {
                let maybe_view = {
                    let map = self.weights.read().expect("weights");
                    map.get(parent).and_then(|pw| match &**pw {
                        CudaWeight::Packed {
                            dtype,
                            cols: pcols,
                            data: pdata,
                            ..
                        } if *dtype == weight.dtype && *pcols == cols => {
                            let bpb = dtype.bytes_per_block()?;
                            let row_bytes = (cols / dtype.block_size()) * bpb;
                            let head_bytes = rows * row_bytes;
                            let off = head_idx * head_bytes;
                            if off + head_bytes <= pdata.len * 4 {
                                Some(CudaWeight::Packed {
                                    dtype: *dtype,
                                    rows,
                                    cols,
                                    data: Arc::new(pdata.view(off, head_bytes.div_ceil(4))),
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                };
                if let Some(view_w) = maybe_view {
                    self.insert_weight(prefix.to_string(), view_w);
                    return Ok(());
                }
            }
        }
        // Keep tiny per-expert scales on host to avoid 20k GPU mallocs and per-expert D2H syncs.
        if self.options.host_experts
            && prefix.contains(".experts.")
            && prefix.ends_with(".scales")
            && weight.dtype == QuantType::F32
        {
            let f = gguf::dequant::dequantize_weight(&weight)?;
            self.insert_weight(
                prefix.to_string(),
                CudaWeight::HostF32 {
                    rows,
                    cols,
                    data: f,
                },
            );
            return Ok(());
        }
        // packed tables go through the q8_0 gather kernel
        let packed_ok = self.options.packed
            // the depthwise conv reads f32 taps
            && !prefix.ends_with("conv1d")
            && gguf_dtype_id(weight.dtype) >= 0;
        let gpu_embd = self.gpu_embd;
        let is_host_embed_or_ple = prefix.ends_with("ple_table")
            || prefix == "per_layer_token_embd"
            || (!gpu_embd && self.options.host_experts && prefix == "token_embd");
        let host_table_dtype_ok = gguf_dtype_id(weight.dtype) >= 0
            || matches!(
                weight.dtype,
                QuantType::Nvfp4
                    | QuantType::E4M3
                    | QuantType::Mxfp8
                    | QuantType::StqPair1(_)
                    | QuantType::Bf16
                    | QuantType::Fp16
                    | QuantType::Q2K
                    | QuantType::Q3K
                    | QuantType::Q4_1
                    | QuantType::Q5_0
                    | QuantType::Q5_1
            );
        let host_expert_dtype_ok = gguf_dtype_id(weight.dtype) >= 0
            || matches!(
                weight.dtype,
                QuantType::Nvfp4 | QuantType::E4M3 | QuantType::Mxfp8 | QuantType::StqPair1(_)
            );
        let wants_host = is_host_weight(prefix, self.options.host_experts, gpu_embd);
        let host_ok = wants_host
            && weight.shape.len() == 2
            && if is_host_embed_or_ple {
                host_table_dtype_ok
            } else {
                host_expert_dtype_ok
            };
        if wants_host && !host_ok && weight.shape.len() == 2 && weight.data.len() >= (1 << 20) {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "host weight {prefix} dtype {} is not yet supported for host-tiered CUDA execution (refusing to expand to FP32 VRAM)",
                weight.dtype
            )));
        }
        // Keep large untied token embedding tables (>= 128 MiB, e.g. Qwen4 515 MiB)
        // on host RAM so 262k int8 KV fits on a single 24 GB GPU; `finish_loading`
        // re-uploads it if the model ties embeddings (no separate `lm_head`).
        let large_host_embed = prefix == "model.embed_tokens"
            && weight.data.len() >= (128 << 20)
            && weight.shape.len() == 2
            && !gpu_embd;
        let w = if host_ok || (large_host_embed && weight.dtype != QuantType::F32) {
            CudaWeight::HostPacked {
                dtype: weight.dtype,
                rows,
                cols,
                data: weight.data.clone(),
            }
        } else if large_host_embed && weight.dtype == QuantType::F32 {
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::HostF32 {
                rows,
                cols,
                data: f,
            }
        } else if weight.dtype == QuantType::Bf16
            && self.options.packed
            && rows * cols >= 64 * 1024 * 1024
            && cols % 32 == 0
            && std::env::var_os("LK_NO_Q8_HEAD").is_none()
        {
            // Large BF16 matrix (e.g. Hy4-flash lm_head `output`, 708 MiB BF16 -> 1.4 GiB F32):
            // round to Q8_0 (376 MiB) on load, saving >1 GiB VRAM and 3.8x head bandwidth.
            let q8 = quantize_bf16_to_q8_0(&weight.data, rows, cols);
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&q8, 8)?,
                ),
            }
        } else if matches!(weight.dtype, QuantType::Nvfp4 | QuantType::StqPair1(_))
            && (self.options.packed || matches!(weight.dtype, QuantType::StqPair1(_)))
            || (weight.dtype == QuantType::E4M3 && prefix.ends_with(".blob"))
        {
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&weight.data, 0)?,
                ),
            }
        } else if packed_ok
            && weight.dtype == QuantType::Q8_0
            && cols % 128 == 0
            && cols <= 12288
            && !is_host_weight(prefix, true, gpu_embd)
            && !prefix.ends_with("embed_tokens")
            && std::env::var_os("LK_CUDA_REPACK").is_some()
        {
            let rep = repack_q8_0(&weight.data, rows, cols)?;
            CudaWeight::PackedQ8R {
                rows,
                cols,
                data: self
                    .weight_arena
                    .lock()
                    .expect("warena")
                    .upload_bytes(&rep, 8)?,
            }
        } else if packed_ok {
            let slack = if matches!(weight.dtype, QuantType::Q8_0 | QuantType::Q4_0) {
                8
            } else {
                0
            };
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&weight.data, slack)?,
                ),
            }
        } else if prefix.ends_with("ffn_gate_inp")
            && weight.dtype == QuantType::F32
            && self.options.packed
            && cols.is_multiple_of(2)
            && std::env::var_os("LK_NO_BF16_ROUTER").is_none()
            && weight.data.len() == rows * cols * 4
            && weight
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .all(|c| c[0] == 0 && c[1] == 0)
        {
            // Exact BF16 routers stored in F32 (low 16 bits all zero): pack as BF16
            // for bit-identical logits, halving router VRAM (-123 MiB) and read BW.
            let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
            for c in weight.data.as_chunks::<4>().0 {
                bf16_bytes.push(c[2]);
                bf16_bytes.push(c[3]);
            }
            CudaWeight::Bf16 {
                rows,
                cols,
                data: self
                    .weight_arena
                    .lock()
                    .expect("warena")
                    .upload_bytes(&bf16_bytes, 0)?,
            }
        } else {
            if std::env::var_os("LK_CUDA_TRACE").is_some() {
                eprintln!("f32 weight {prefix} {:?} {:?}", weight.shape, weight.dtype);
            }
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::F32 {
                rows,
                cols,
                data: self.weight_arena.lock().expect("warena").upload_f32(&f)?,
            }
        };
        if std::env::var_os("LK_CUDA_TRACE").is_some() {
            let (free, total) = self.memory_info().unwrap_or((0, 0));
            eprintln!("load {prefix}: device uses {} MB", (total - free) / 1048576);
            let mb = |b: usize| b as f64 / 1048576.0;
            let kind = match &w {
                CudaWeight::PackedQ8R { rows, cols, .. } => {
                    format!("packed Q8_0R {:.0} MB", mb(rows * cols))
                }
                CudaWeight::F32 { rows, cols, .. } => format!("f32 {:.0} MB", mb(rows * cols * 4)),
                CudaWeight::Bf16 { rows, cols, .. } => {
                    format!("bf16 {:.0} MB", mb(rows * cols * 2))
                }
                CudaWeight::HostF32 { rows, cols, .. } => {
                    format!("HOST f32 {:.0} MB", mb(rows * cols * 4))
                }
                CudaWeight::Packed {
                    rows, cols, dtype, ..
                } => {
                    format!(
                        "packed {dtype:?} {:.0} MB",
                        mb(rows * cols * dtype.bytes_per_block().unwrap_or(0) / dtype.block_size())
                    )
                }
                CudaWeight::HostPacked {
                    rows, cols, dtype, ..
                } => {
                    format!(
                        "HOST {dtype:?} {:.0} MB",
                        mb(rows * cols * dtype.bytes_per_block().unwrap_or(4) / dtype.block_size())
                    )
                }
            };
            if kind.contains("MB") && !kind.starts_with("f32 0 MB") {
                eprintln!("load {prefix}: {kind}");
            }
        }
        self.insert_weight(prefix.to_string(), w);
        Ok(())
    }

    fn has_weight(&self, prefix: &str) -> bool {
        self.weights.read().expect("weights").contains_key(prefix)
    }

    fn finish_loading(&self) -> Result<()> {
        // If `model.embed_tokens` was kept host-resident to save VRAM, re-upload it
        // when the model ties output embeddings (no separate `lm_head`).
        if !self.has_weight("lm_head") {
            let existing = self
                .weights
                .read()
                .expect("weights")
                .get("model.embed_tokens")
                .cloned();
            if let Some(w) = existing {
                let replacement = match &*w {
                    CudaWeight::HostPacked {
                        dtype,
                        rows,
                        cols,
                        data,
                    } => {
                        if self.options.packed
                            && matches!(dtype, QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K)
                        {
                            Some(CudaWeight::Packed {
                                dtype: *dtype,
                                rows: *rows,
                                cols: *cols,
                                data: Arc::new(DeviceBuffer::from_bytes(data)?),
                            })
                        } else {
                            let wd = WeightData::new(vec![*rows, *cols], *dtype, data.clone())?;
                            let f = gguf::dequant::dequantize_weight(&wd)?;
                            Some(CudaWeight::F32 {
                                rows: *rows,
                                cols: *cols,
                                data: DeviceBuffer::from_slice(&f)?,
                            })
                        }
                    }
                    CudaWeight::HostF32 { rows, cols, data } => Some(CudaWeight::F32 {
                        rows: *rows,
                        cols: *cols,
                        data: DeviceBuffer::from_slice(data)?,
                    }),
                    _ => None,
                };
                if let Some(nw) = replacement {
                    self.insert_weight("model.embed_tokens".to_string(), nw);
                }
            }
        }
        for head in ["output", "lm_head"] {
            self.try_prebuild_q8_screen(head);
        }
        for embd in ["token_embd", "model.embed_tokens"] {
            let _ = self.try_map_host_q8_embd(embd);
        }
        Ok(())
    }

    /// One device allocation per expert tensor: 256 separate uploads of
    /// ~600 KB each lose far more to allocation granularity than they weigh.
    fn load_expert_group(
        &self,
        prefix: &str,
        proj: &'static str,
        weight: &WeightData,
    ) -> Result<bool> {
        if self.options.host_experts || weight.shape.len() != 3 || gguf_dtype_id(weight.dtype) < 0 {
            return Ok(false);
        }
        let (n_e, ffn, hidden) = (weight.shape[0], weight.shape[1], weight.shape[2]);
        let slack = if matches!(weight.dtype, QuantType::Q8_0 | QuantType::Q4_0) {
            8
        } else {
            0
        };
        let base = Arc::new(
            self.weight_arena
                .lock()
                .expect("warena")
                .upload_bytes(&weight.data, slack)?,
        );
        let row_bytes = weight.data.len() / (n_e * ffn);
        let mut map = self.weights.write().expect("weights");
        for e in 0..n_e {
            let off = e * ffn * row_bytes;
            let view = base.view(off, (ffn * row_bytes).div_ceil(4));
            map.insert(
                format!("{prefix}.{e}.{proj}"),
                Arc::new(CudaWeight::Packed {
                    dtype: weight.dtype,
                    rows: ffn,
                    cols: hidden,
                    data: Arc::new(view),
                }),
            );
        }
        drop(map);
        self.l2_prefetch_cache.lock().expect("l2_prefetch").clear();
        // the views keep the base alive; drop our handle so it frees with them
        Ok(true)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .map(|w| vec![w.rows(), w.cols()])
    }

    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let hidden = w.cols();
        // Fast 4x-smaller H2D path for host-resident FP8 E4M3 tables (e.g. 59 GiB
        // Hy4 Engram `per_layer_token_embd`): gather raw 1-byte E4M3 rows on host,
        // upload 4x fewer bytes via async pinned DMA, and dequantize bit-exact on GPU.
        if self.graph.mode() == graph::Mode::Idle {
            if let CudaWeight::HostPacked {
                data,
                dtype: QuantType::E4M3,
                ..
            } = &*w
            {
                let n_ids = input_ids.len();
                let max_rows = data.len() / hidden.max(1);
                if n_ids > 0
                    && hidden > 0
                    && data.len() == max_rows * hidden
                    && input_ids.iter().all(|&id| (id as usize) < max_rows)
                {
                    let total_bytes = n_ids * hidden;
                    let gather_into = |dst: &mut [u8]| {
                        gather_e4m3_rows_into(data, hidden, input_ids, dst);
                    };
                    let d_raw = if total_bytes <= UPLOAD_ASYNC_DIRECT_MAX {
                        upload_async_with(total_bytes, total_bytes.div_ceil(4) + 2, gather_into)?
                    } else {
                        let mut raw = vec![0u8; total_bytes];
                        gather_into(&mut raw);
                        DeviceBuffer::from_bytes(&raw)?
                    };
                    let out = dequant_e4m3_to_device(&d_raw, total_bytes)?;
                    return Ok(self.tensor(vec![n_ids, hidden], out));
                }
            }
        }
        let is_device_resident = matches!(
            &*w,
            CudaWeight::F32 { .. }
                | CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
        );
        // Device-resident tables upload `input_ids` as a graph site; host-gathered
        // tables upload only the gathered rows (skipping a useless `ids_int` upload).
        let ids_int = if is_device_resident {
            Some(self.host_input_u32(input_ids)?)
        } else {
            None
        };
        let host_rows: Option<Vec<f32>> = match &*w {
            CudaWeight::HostF32 { data, .. } => {
                let mut rows = Vec::with_capacity(input_ids.len() * hidden);
                for &id in input_ids {
                    let start = id as usize * hidden;
                    rows.extend_from_slice(&data[start..start + hidden]);
                }
                Some(rows)
            }
            CudaWeight::HostPacked { data, dtype, .. } => {
                Some(gather_rows_host(data, *dtype, input_ids, hidden, prefix)?)
            }
            CudaWeight::Packed { dtype, data, .. } if *dtype != QuantType::Q8_0 => {
                let bytes = data.to_vec_bytes()?;
                Some(gather_rows_host(&bytes, *dtype, input_ids, hidden, prefix)?)
            }
            _ => None,
        };
        if let Some(rows) = host_rows {
            if self.graph.mode() == graph::Mode::Idle {
                let out = DeviceBuffer::from_slice(&rows)?;
                return Ok(self.tensor(vec![input_ids.len(), hidden], out));
            }
            let staged = self.graph.host_input(
                unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4) },
                rows.len(),
            )?;
            if let Some(t) = self.replaying() {
                return Ok(t);
            }
            let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
            check(
                unsafe { ffi::lk_copy_f32(staged.as_ptr(), out.as_mut_ptr(), rows.len()) },
                "embedding rows",
            )?;
            return Ok(self.tensor(vec![input_ids.len(), hidden], out));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let ids_int = ids_int.expect("device-resident table staged ids_int");
        let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
        match &*w {
            CudaWeight::F32 { data, .. } => {
                check(
                    unsafe {
                        ffi::lk_embedding(
                            data.as_ptr(),
                            ids_int.as_ptr() as *const i32,
                            out.as_mut_ptr(),
                            input_ids.len() as i32,
                            hidden as i32,
                        )
                    },
                    "embedding",
                )?;
            }
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data,
                ..
            } => {
                check(
                    unsafe {
                        ffi::lk_gather_q8_0(
                            data.as_ptr() as *const u8,
                            ids_int.as_ptr() as *const i32,
                            out.as_mut_ptr(),
                            input_ids.len() as i32,
                            hidden as i32,
                        )
                    },
                    "embedding q8_0",
                )?;
            }
            _ => unreachable!("host rows returned early for every other table kind"),
        }
        Ok(self.tensor(vec![input_ids.len(), hidden], out))
    }

    fn prefetch_e4m3_embeddings(&self, prefix: &str, batches: &[Vec<u32>]) -> Option<u64> {
        if self.no_engram_prefetch || self.graph.mode() != graph::Mode::Idle || batches.is_empty() {
            return None;
        }
        let w = self.weight(prefix).ok()?;
        let CudaWeight::HostPacked {
            data,
            dtype: QuantType::E4M3,
            cols,
            ..
        } = &*w
        else {
            return None;
        };
        let hidden = *cols;
        if hidden == 0 {
            return None;
        }
        let max_rows = data.len() / hidden;
        if data.len() != max_rows * hidden {
            return None;
        }
        for b in batches {
            if b.iter().any(|&id| (id as usize) >= max_rows) {
                return None;
            }
        }
        self.engram_prefetcher.start(data.clone(), hidden, batches)
    }

    fn take_prefetched_e4m3_slice(
        &self,
        token: u64,
        batch_idx: usize,
        row_start: usize,
        row_count: usize,
    ) -> Result<Option<TensorHandle>> {
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        match self
            .engram_prefetcher
            .take_slice(token, batch_idx, row_start, row_count)?
        {
            Some((buf, rows, cols)) => Ok(Some(self.tensor(vec![rows, cols], buf))),
            None => Ok(None),
        }
    }

    fn cancel_prefetched_e4m3(&self, token: u64) {
        self.engram_prefetcher.cancel(token);
    }

    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(weight_prefix)?;
        let (m, k) = input.try_dims2(weight_prefix)?;
        if w.cols() != k {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![k],
                got: vec![w.cols()],
            });
        }
        let x = self.buf(input)?;
        // a host-resident expert is uploaded for this call only (streamed)
        let uploaded;
        let w: Arc<CudaWeight> = match &*w {
            CudaWeight::HostPacked {
                dtype,
                rows,
                cols,
                data,
            } => {
                uploaded = Arc::new(CudaWeight::Packed {
                    dtype: *dtype,
                    rows: *rows,
                    cols: *cols,
                    data: Arc::new(DeviceBuffer::from_bytes(data)?),
                });
                uploaded.clone()
            }
            _ => w,
        };
        // DFly2 speculative drafter projections are 100% verified by the exact target,
        // so Q8_1 __dp4a is lossless for `dfly.*` Q8_0 (m = 2..8; m >= 9 uses INT8 TC)
        // and Q4_0 (m = 2..32, avoiding slow FP32 Q4_0 GEMV on B=2..8 drafting)!
        if weight_prefix.starts_with("dfly.") && k >= 1024 && k.is_multiple_of(32) {
            match &*w {
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    data,
                    rows,
                    ..
                } if (2..=6).contains(&m) && !(m == 6 && k >= 8192) => {
                    let out = DeviceBuffer::alloc(m * *rows)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_gemv_q8_0_dp4a(
                                x.as_ptr(),
                                data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                *rows as i32,
                            )
                        },
                        "dfly gemv_q8_0_dp4a",
                    )?;
                    return Ok(self.tensor(vec![m, *rows], out));
                }
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    data,
                    rows,
                    ..
                } if (2..=32).contains(&m) && dfly_q4_dp4a_enabled() => {
                    let out = DeviceBuffer::alloc(m * *rows)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_gemv_q4_0_dp4a(
                                x.as_ptr(),
                                data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                *rows as i32,
                            )
                        },
                        "dfly gemv_q4_0_dp4a",
                    )?;
                    return Ok(self.tensor(vec![m, *rows], out));
                }
                _ => {}
            }
        }
        self.matmul(x, m, k, &w, w.rows(), profile)
    }

    fn hc_mix(
        &self,
        res: &TensorHandle,
        norm: &str,
        down_inject: &str,
        up: &str,
        groups: usize,
        eps: f32,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let (m, k) = res.try_dims2("hc_mix")?;
        let [gamma, w, wup] = self.weights_batch([norm, down_inject, up])?;
        let fused = (1..=8).contains(&m)
            && matches!(&*gamma, CudaWeight::F32 { .. })
            && matches!(
                &*w,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
            && matches!(
                &*wup,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
            && w.cols() == k
            && k % 128 == 0
            && wup.rows() == k
            && wup.cols() % 32 == 0;
        if !fused {
            return Ok(None);
        }
        if let Some(t) = self.replaying() {
            let inject = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hc_mix replay".into()))?;
            return Ok(Some((t, inject)));
        }
        let n = k / groups.max(1);
        let n_lo = w.rows() - groups;
        let (wp, upp) = match (&*w, &*wup) {
            (CudaWeight::Packed { data: d, .. }, CudaWeight::Packed { data: u, .. }) => {
                (d.as_ptr() as *const u8, u.as_ptr() as *const u8)
            }
            _ => unreachable!(),
        };
        let (gp, rp) = match (&*gamma, self.buf(res)?) {
            (CudaWeight::F32 { data, .. }, r) => (data.as_ptr(), r.as_ptr()),
            _ => unreachable!(),
        };
        let xn = DeviceBuffer::alloc(m * k)?;
        let lo = DeviceBuffer::alloc(m * n_lo)?;
        let inject = DeviceBuffer::alloc(m * groups.max(1))?;
        let mixed = DeviceBuffer::alloc(m * n)?;
        let inv_hc = 1.0 / groups as f32;
        check(
            unsafe {
                ffi::lk_hc_mix_m(
                    rp,
                    gp,
                    wp,
                    upp,
                    xn.as_mut_ptr(),
                    lo.as_mut_ptr(),
                    inject.as_mut_ptr(),
                    mixed.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    groups as i32,
                    n_lo as i32,
                    eps,
                    inv_hc,
                )
            },
            "hc_mix_m",
        )?;
        Ok(Some((
            self.tensor(vec![m, n], mixed),
            self.tensor(vec![m, groups], inject),
        )))
    }

    fn add_scalar(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        if s == 0.0 {
            return Ok(x.clone());
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_add_scalar(xb.as_ptr(), s, out.as_mut_ptr(), xb.len as i32) },
            "add_scalar",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn rope_tail(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail")?;
        if positions.len() != t
            || cols != heads * head_dim
            || !head_dim.is_multiple_of(2)
            || !rot_dim.is_multiple_of(2)
            || rot_dim > head_dim
        {
            return Err(EngineError::TensorShape("rope_tail: shape mismatch".into()));
        }
        let pos = self.host_input_u32(positions)?;
        if let Some(out) = self.replaying() {
            return Ok(out);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail(
                    xb.as_ptr(),
                    pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    theta,
                )
            },
            "rope_tail",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    fn overwrite_rows_host(
        &self,
        x: &TensorHandle,
        slices: &[engine_core::BatchVisionSlice],
    ) -> Result<TensorHandle> {
        if slices.is_empty() {
            return Ok(x.clone());
        }
        let (rows, cols) = x.try_dims2("overwrite_rows_host")?;
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe { ffi::lk_copy_f32(xb.as_ptr(), out.as_mut_ptr(), rows * cols) },
            "overwrite_rows_host copy base",
        )?;
        for s in slices {
            if s.hidden_size != cols
                || s.batch_row_offset + s.num_rows > rows
                || (s.span_row_offset + s.num_rows) * cols > s.data.len()
            {
                return Err(EngineError::TensorShape(format!(
                    "overwrite_rows_host: slice [{}..+{}) dim {} out of bounds for [{rows}, {cols}]",
                    s.batch_row_offset, s.num_rows, s.hidden_size
                )));
            }
            if s.num_rows == 0 {
                continue;
            }
            let src = &s.data[s.span_row_offset * cols..(s.span_row_offset + s.num_rows) * cols];
            let d_slice = DeviceBuffer::from_slice(src)?;
            check(
                unsafe {
                    ffi::lk_copy_f32(
                        d_slice.as_ptr(),
                        out.as_mut_ptr().add(s.batch_row_offset * cols),
                        s.num_rows * cols,
                    )
                },
                "overwrite_rows_host scatter",
            )?;
        }
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn rope_tail_mrope(
        &self,
        x: &TensorHandle,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail_mrope")?;
        if mrope_pos.len() != t
            || cols != heads * head_dim
            || !head_dim.is_multiple_of(2)
            || !rot_dim.is_multiple_of(2)
            || rot_dim > head_dim
        {
            return Err(EngineError::TensorShape(
                "rope_tail_mrope: shape mismatch".into(),
            ));
        }
        let mut flat = Vec::with_capacity(t * 3);
        for p in mrope_pos {
            flat.push(p[0] as i32);
            flat.push(p[1] as i32);
            flat.push(p[2] as i32);
        }
        let d_pos = self.host_input_i32(&flat)?;
        if let Some(out) = self.replaying() {
            return Ok(out);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail_mrope(
                    xb.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    sections[1] as i32,
                    sections[2] as i32,
                    theta,
                )
            },
            "rope_tail_mrope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let (t, cols) = x.try_dims2("hy4_hc_pre")?;
        if hc == 0 || hc > 8 || cols % hc != 0 {
            return Ok(None);
        }
        let n = cols / hc;
        let [w_fn, bp, bq] = self.weights_batch([fn_prefix, base_pre, base_post])?;
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: bqd, .. },
        ) = (&*w_fn, &*bp, &*bq)
        else {
            return Ok(None);
        };
        if w_fn.rows() != 2 * hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            let post = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hy4_hc_pre replay".into()))?;
            return Ok(Some((cur, post)));
        }
        let xb = self.buf(x)?;
        // Single-pass HC_SPLIT=16 partials buffer: [T, 16, 2*hc + 1]
        let scratch = DeviceBuffer::alloc(t * 16 * (2 * hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        check(
            unsafe {
                ffi::lk_hy4_hc_pre_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    bqd.as_ptr(),
                    std::ptr::null(),
                    s_pre,
                    s_post,
                    magnitude,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                    post.as_mut_ptr(),
                )
            },
            "hy4_hc_pre_f32",
        )?;
        Ok(Some((
            self.tensor(vec![t, n], cur),
            self.tensor(vec![t, hc], post),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre_norm(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        norm_weight: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let (t, cols) = x.try_dims2("hy4_hc_pre_norm")?;
        if hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n > 8192 {
            return Ok(None);
        }
        let [w_fn, bp, bq, nw] =
            self.weights_batch([fn_prefix, base_pre, base_post, norm_weight])?;
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: bqd, .. },
            CudaWeight::F32 { data: nwd, .. },
        ) = (&*w_fn, &*bp, &*bq, &*nw)
        else {
            return Ok(None);
        };
        if w_fn.rows() != 2 * hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            let post = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hy4_hc_pre_norm replay".into()))?;
            return Ok(Some((cur, post)));
        }
        let xb = self.buf(x)?;
        let single_cta = hc == 4 && n.is_multiple_of(4) && n <= 3072 && t >= 32;
        let scratch = if single_cta {
            None
        } else {
            Some(DeviceBuffer::alloc(t * 16 * (2 * hc + 1))?)
        };
        let scratch_ptr = scratch
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let cur = DeviceBuffer::alloc(t * n)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        check(
            unsafe {
                ffi::lk_hy4_hc_pre_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    bqd.as_ptr(),
                    nwd.as_ptr(),
                    s_pre,
                    s_post,
                    magnitude,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch_ptr,
                    cur.as_mut_ptr(),
                    post.as_mut_ptr(),
                )
            },
            "hy4_hc_pre_norm_f32",
        )?;
        Ok(Some((
            self.tensor(vec![t, n], cur),
            self.tensor(vec![t, hc], post),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_output_hc_norm(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        norm_weight: &str,
        s_pre: f32,
        hc: usize,
        hc_eps: f32,
        rms_eps: f32,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_output_hc_norm")?;
        if t == 0 || hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n > 8192 {
            return Ok(None);
        }
        let (w_fn, bp, nw) = (
            self.weight(fn_prefix)?,
            self.weight(base_pre)?,
            self.weight(norm_weight)?,
        );
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: nwd, .. },
        ) = (&*w_fn, &*bp, &*nw)
        else {
            return Ok(None);
        };
        if w_fn.rows() != hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            return Ok(Some(cur));
        }
        let xb = self.buf(x)?;
        let scratch = DeviceBuffer::alloc(t * 16 * (hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        check(
            unsafe {
                ffi::lk_hy4_output_hc_norm_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    nwd.as_ptr(),
                    s_pre,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                )
            },
            "hy4_output_hc_norm_f32",
        )?;
        Ok(Some(self.tensor(vec![t, n], cur)))
    }

    fn hy4_engram_apply(
        &self,
        x: &TensorHandle,
        signal: &TensorHandle,
        gate: &TensorHandle,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_engram_apply x")?;
        let (ts, n) = signal.try_dims2("hy4_engram_apply signal")?;
        let (tg, gh) = gate.try_dims2("hy4_engram_apply gate")?;
        if t == 0 || hc == 0 || ts != t || tg != t || gh != hc || cols != hc * n {
            return Err(EngineError::TensorShape(format!(
                "hy4_engram_apply: x=[{t},{cols}] signal=[{ts},{n}] gate=[{tg},{gh}] hc={hc}"
            )));
        }
        let w = self.weight(hc_scale_prefix)?;
        let CudaWeight::F32 { data: hsd, .. } = &*w else {
            return Ok(None);
        };
        if hsd.len != cols {
            return Ok(None);
        }
        if let Some(out) = self.replaying() {
            return Ok(Some(out));
        }
        let xb = self.buf(x)?;
        let sb = self.buf(signal)?;
        let gb = self.buf(gate)?;
        let v_ptr = match valid {
            Some(vt) => {
                let vb = self.buf(vt)?;
                if vb.len != t {
                    return Err(EngineError::TensorShape(format!(
                        "hy4_engram_apply: valid len {} != {t}",
                        vb.len
                    )));
                }
                vb.as_ptr()
            }
            None => std::ptr::null(),
        };
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_engram_apply(
                    xb.as_ptr(),
                    sb.as_ptr(),
                    gb.as_ptr(),
                    hsd.as_ptr(),
                    v_ptr,
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    n as i32,
                )
            },
            "hy4_engram_apply",
        )?;
        Ok(Some(self.tensor(vec![t, cols], out)))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_add_rmsnorm_hc_post(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: &TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, n) = a.try_dims2("hy4_add_rmsnorm_hc_post")?;
        if hc > 0 && hc <= 8 && n <= 8192 {
            let nw = self.weight(norm_weight)?;
            if let CudaWeight::F32 { data: nwd, .. } = &*nw {
                if let Some(t_out) = self.replaying() {
                    return Ok(t_out);
                }
                let ab = self.buf(a)?;
                let b_ptr = match b {
                    Some(bt) => self.buf(bt)?.as_ptr(),
                    None => std::ptr::null(),
                };
                let xb = self.buf(x)?;
                let pb = self.buf(post)?;
                let out = DeviceBuffer::alloc(t * hc * n)?;
                check(
                    unsafe {
                        ffi::lk_hy4_add_rmsnorm_hc_post(
                            ab.as_ptr(),
                            b_ptr,
                            nwd.as_ptr(),
                            xb.as_ptr(),
                            pb.as_ptr(),
                            out.as_mut_ptr(),
                            eps,
                            t as i32,
                            hc as i32,
                            n as i32,
                        )
                    },
                    "hy4_add_rmsnorm_hc_post",
                )?;
                return Ok(self.tensor(x.shape().to_vec(), out));
            }
        }
        let sum = match b {
            Some(bt) => self.add(a, bt)?,
            None => a.clone(),
        };
        let normed = self.rmsnorm(&sum, norm_weight, eps)?;
        self.add_grouped_scale(x, &normed, post, hc)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let (t, e) = logits.try_dims2("hy4_route_topk")?;
        if e > 1024 || k == 0 || k > 32 || k > e {
            return Ok(None);
        }
        let lb = self.buf(logits)?;
        let bias_w = self.weight(bias_prefix).ok();
        let bias_ptr = match bias_w.as_deref() {
            Some(CudaWeight::F32 { data, cols, .. }) if *cols == e => data.as_ptr(),
            _ => std::ptr::null(),
        };
        let n_out = t * k;
        // Lossy decode routing (Basalt --route-prior): bias the selection score
        // of resident experts by `prior` so top-k prefers held experts (higher
        // tier hit rate); the weights stay the router's own. Decode only.
        let prior = self.route_prior;
        let held_buf;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let layer: usize = bias_prefix
                .trim_start_matches("blk.")
                .split('.')
                .next()
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            let tier = self.expert_tier.lock().expect("tier").clone();
            match tier {
                Some(tier) => {
                    let held = tier.held_experts(layer, e);
                    let hi: Vec<i32> = held.iter().map(|&h| if h { 1 } else { -1 }).collect();
                    held_buf = self.host_input_i32(&hi)?;
                    held_buf.as_ptr() as *const i32
                }
                None => std::ptr::null(),
            }
        } else {
            std::ptr::null()
        };
        // Pack ids [0..n_out) and weights [n_out..2*n_out) into one buffer for a single D2H sync.
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_route_topk",
        )?;
        let mut raw = vec![0u32; 2 * n_out];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    raw.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "route d2h",
        )?;
        let ids = raw[..n_out].to_vec();
        let ws: Vec<f32> = raw[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        Ok(Some((ids, ws)))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_moe_ffn(
        &self,
        latent: &TensorHandle,
        g_sh: &TensorHandle,
        u_sh: &TensorHandle,
        experts_prefix: &str,
        routed_up_prefix: &str,
        shared_down_prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let tier = self.expert_tier.lock().expect("tier").clone();
        if let Some(tier) = tier {
            let (m, hidden) = latent.try_dims2("hy4_moe_ffn")?;
            let k = topk_ids.len() / m.max(1);
            if k == 0 || topk_weights.len() != topk_ids.len() {
                return Err(EngineError::InvalidArgument(
                    "hy4_moe_ffn: topk ids/weights do not match input".into(),
                ));
            }
            let n_expert = topk_ids
                .iter()
                .copied()
                .max()
                .map(|e| e as usize + 1)
                .unwrap_or(0);
            // Lossy decode routing (Basalt --route-tail-skip): an expert no GPU
            // holds is skipped when every window entry naming it ranks R or
            // lower by router weight in its token. Trades a little accuracy for
            // far fewer missed experts (the dominant decode cost). Decode only.
            let tail_skip = self.route_tail_skip;
            let mut ids: Vec<u32> = topk_ids.to_vec();
            let mut wts: Vec<f32> = topk_weights.to_vec();
            if tail_skip >= 1 && tail_skip < k && m * k <= 512 {
                let layer: usize = experts_prefix
                    .trim_start_matches("blk.")
                    .split('.')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let held = tier.held_experts(layer, n_expert);
                // weight rank of each entry within its token (heavier first)
                let mut tail = vec![false; m * k];
                for t in 0..m {
                    for j in 0..k {
                        let i = t * k + j;
                        let wi = wts[i];
                        let rank = (0..k)
                            .filter(|&jj| {
                                let wj = wts[t * k + jj];
                                wj > wi || (wj == wi && t * k + jj < i)
                            })
                            .count();
                        tail[i] = rank >= tail_skip;
                    }
                }
                // drop a non-resident expert only if EVERY entry naming it is tail
                for i in 0..m * k {
                    let e = ids[i] as usize;
                    if e >= n_expert || held[e] {
                        continue;
                    }
                    let all_tail = (0..m * k).filter(|&j| ids[j] == ids[i]).all(|j| tail[j]);
                    if all_tail {
                        ids[i] = u32::MAX;
                        wts[i] = 0.0;
                    }
                }
            }
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
            for t in 0..m {
                for j in 0..k {
                    let e = ids[t * k + j] as usize;
                    if e < n_expert {
                        by_expert[e].push((t, wts[t * k + j]));
                    }
                }
            }
            let x = Arc::new(self.buf(latent)?);
            let (moe, shared) = self.moe_blob_tier_with_shared(
                &x,
                &by_expert,
                experts_prefix,
                m,
                hidden,
                limit,
                &tier,
                Some((g_sh, u_sh, shared_down_prefix, profile)),
                None,
            )?;
            let moe = self.linear(&moe, routed_up_prefix, profile)?;
            let shared = shared.expect("shared_work produces Some");
            return self.add(&moe, &shared);
        }
        let moe = self.moe_blob(
            latent,
            experts_prefix,
            topk_ids,
            topk_weights,
            limit,
            profile,
        )?;
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        let shared = self.linear(&self.silu_mul(g_sh, u_sh)?, shared_down_prefix, profile)?;
        self.add(&moe, &shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_ffn_fused(
        &self,
        cur: &TensorHandle,
        gate_inp_prefix: &str,
        bias_prefix: &str,
        routed_down_prefix: &str,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        self.hy4_ffn_fused_impl(
            cur,
            gate_inp_prefix,
            bias_prefix,
            routed_down_prefix,
            routed_up_prefix,
            shared_gate_prefix,
            shared_up_prefix,
            shared_down_prefix,
            experts_prefix,
            k,
            router_sigmoid,
            normalize,
            scale,
            limit,
            profile,
        )
    }

    fn linears(
        &self,
        input: &TensorHandle,
        prefixes: &[&str],
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<TensorHandle>> {
        let n_mats = prefixes.len();
        if self.graph.mode() == graph::Mode::Replaying {
            let mut outs = Vec::with_capacity(n_mats);
            for _ in 0..n_mats {
                outs.push(
                    self.replaying()
                        .ok_or_else(|| EngineError::Backend("linears replay".into()))?,
                );
            }
            return Ok(outs);
        }
        if self.no_multi || !(2..=4).contains(&n_mats) {
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        let (m, k) = input.try_dims2("linears")?;
        let mut weights: [Option<Arc<CudaWeight>>; 4] = [None, None, None, None];
        {
            let map = self.weights.read().expect("weights");
            for (i, &p) in prefixes.iter().enumerate() {
                weights[i] = Some(
                    map.get(p)
                        .cloned()
                        .ok_or_else(|| EngineError::MissingWeight(p.to_string()))?,
                );
            }
        }
        let mut all_q8 = true;
        let mut all_q4 = true;
        let mut all_q4k = true;
        let mut ns = [0i32; 4];
        let mut wp = [std::ptr::null::<u8>(); 4];
        for (i, slot) in weights[..n_mats].iter().enumerate() {
            let w = slot.as_ref().expect("resolved");
            match &**w {
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    rows,
                    data,
                    ..
                } => {
                    all_q4 = false;
                    all_q4k = false;
                    ns[i] = *rows as i32;
                    wp[i] = data.as_ptr() as *const u8;
                }
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    rows,
                    data,
                    ..
                } => {
                    all_q8 = false;
                    all_q4k = false;
                    ns[i] = *rows as i32;
                    wp[i] = data.as_ptr() as *const u8;
                }
                CudaWeight::Packed {
                    dtype: QuantType::Q4K,
                    rows,
                    data,
                    ..
                } => {
                    all_q8 = false;
                    all_q4 = false;
                    ns[i] = *rows as i32;
                    wp[i] = data.as_ptr() as *const u8;
                }
                _ => {
                    all_q8 = false;
                    all_q4 = false;
                    all_q4k = false;
                    break;
                }
            }
        }
        let can_q8_m1 = all_q8 && m == 1 && k.is_multiple_of(128);
        let can_q8_i8_tc = all_q8
            && !self.no_tc_gemm
            && (self.q8_tc_min_m..=256).contains(&m)
            && k.is_multiple_of(32);
        let fp16_tc_multi_dt = if self.no_tc_gemm {
            None
        } else if all_q8 && m > 256 {
            Some(8)
        } else if all_q4 && m >= 32 {
            Some(2)
        } else if all_q4k && m >= 9 {
            Some(12)
        } else {
            None
        };
        let q8_multi_max = if self.no_tc_gemm {
            24
        } else {
            self.q8_tc_min_m
        };
        let can_q8_multi = all_q8 && (2..q8_multi_max).contains(&m) && k.is_multiple_of(128);
        let can_q4_multi = all_q4 && (1..32).contains(&m) && k.is_multiple_of(32);
        if !can_q8_m1
            && !can_q8_multi
            && !can_q4_multi
            && !can_q8_i8_tc
            && fp16_tc_multi_dt.is_none()
        {
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        let x = self.buf(input)?;
        let (w0, w1, w2, w3) = (wp[0], wp[1], wp[2], wp[3]);
        let (n0, n1, n2, n3) = (ns[0], ns[1], ns[2], ns[3]);
        let mut outs: [Option<DeviceBuffer>; 4] = [None, None, None, None];
        let mut op = [std::ptr::null_mut::<f32>(); 4];
        for i in 0..n_mats {
            let b = DeviceBuffer::alloc(m * ns[i] as usize)?;
            op[i] = b.as_mut_ptr();
            outs[i] = Some(b);
        }
        let (o0, o1, o2, o3) = (op[0], op[1], op[2], op[3]);
        if can_q8_i8_tc || fp16_tc_multi_dt.is_some() {
            let rc = if can_q8_i8_tc {
                unsafe {
                    ffi::lk_gemm_q8_0_i8_tc_multi(
                        x.as_ptr(),
                        w0,
                        w1,
                        w2,
                        w3,
                        o0,
                        o1,
                        o2,
                        o3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        m as i32,
                        k as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_gemm_quant_fp16_tc_multi(
                        fp16_tc_multi_dt.expect("fp16_tc_multi_dt"),
                        x.as_ptr(),
                        w0,
                        w1,
                        w2,
                        w3,
                        o0,
                        o1,
                        o2,
                        o3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        m as i32,
                        k as i32,
                    )
                }
            };
            if rc == 0 {
                let mut handles = Vec::with_capacity(n_mats);
                for (i, slot) in outs.into_iter().take(n_mats).enumerate() {
                    handles.push(self.tensor(vec![m, ns[i] as usize], slot.expect("out buf")));
                }
                return Ok(handles);
            }
            // Fallback (e.g. LK_NO_Q8_I8_TC=1 or pre-Ampere GPU): fall back to per-matrix linear()
            drop(outs);
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        if can_q8_m1 {
            let acc: i32 = ns[..n_mats]
                .iter()
                .map(|&n| {
                    let rpw = if n <= 2048 { 1 } else { 4 };
                    (n + 8 * rpw - 1) / (8 * rpw)
                })
                .sum();
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi(
                        x.as_ptr(),
                        w0,
                        w1,
                        w2,
                        w3,
                        o0,
                        o1,
                        o2,
                        o3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        k as i32,
                        acc,
                    )
                },
                "gemv_multi",
            )?;
            let mut handles = Vec::with_capacity(n_mats);
            for slot in outs.into_iter().take(n_mats) {
                let o = slot.expect("out buf");
                let len = o.len;
                handles.push(self.tensor(vec![1, len], o));
            }
            return Ok(handles);
        }
        // Multi-token (m = 2..23 Q8_0 or m = 1..31 Q4_0) fused multi-matrix GEMV in 8-row chunks
        let is_dfly = prefixes.first().is_some_and(|p| p.starts_with("dfly."));
        for c in (0..m).step_by(8) {
            let mc = (m - c).min(8);
            let xc = unsafe { x.as_ptr().add(c * k) };
            let (co0, co1, co2, co3) = (
                if 0 < n_mats {
                    unsafe { o0.add(c * n0 as usize) }
                } else {
                    std::ptr::null_mut()
                },
                if 1 < n_mats {
                    unsafe { o1.add(c * n1 as usize) }
                } else {
                    std::ptr::null_mut()
                },
                if 2 < n_mats {
                    unsafe { o2.add(c * n2 as usize) }
                } else {
                    std::ptr::null_mut()
                },
                if 3 < n_mats {
                    unsafe { o3.add(c * n3 as usize) }
                } else {
                    std::ptr::null_mut()
                },
            );
            let use_dp4a_multi = all_q8 && k >= 1024 && (!self.no_dp4a || (mc >= 2 && is_dfly));
            let use_q4_dp4a_multi =
                !all_q8 && k >= 1024 && m >= 2 && is_dfly && dfly_q4_dp4a_enabled();
            let rc = if use_dp4a_multi {
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi_dp4a(
                        xc,
                        w0,
                        w1,
                        w2,
                        w3,
                        co0,
                        co1,
                        co2,
                        co3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        mc as i32,
                        k as i32,
                    )
                }
            } else if all_q8 {
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi_m(
                        xc,
                        w0,
                        w1,
                        w2,
                        w3,
                        co0,
                        co1,
                        co2,
                        co3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        mc as i32,
                        k as i32,
                    )
                }
            } else if use_q4_dp4a_multi {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                        xc,
                        w0,
                        w1,
                        w2,
                        w3,
                        co0,
                        co1,
                        co2,
                        co3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        mc as i32,
                        k as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_m(
                        xc,
                        w0,
                        w1,
                        w2,
                        w3,
                        co0,
                        co1,
                        co2,
                        co3,
                        n0,
                        n1,
                        n2,
                        n3,
                        n_mats as i32,
                        mc as i32,
                        k as i32,
                    )
                }
            };
            check(
                rc,
                if all_q8 {
                    "gemv_q8_multi_m"
                } else {
                    "gemv_q4_multi_m"
                },
            )?;
        }
        let mut handles = Vec::with_capacity(n_mats);
        for (i, slot) in outs.into_iter().take(n_mats).enumerate() {
            handles.push(self.tensor(vec![m, ns[i] as usize], slot.expect("out buf")));
        }
        Ok(handles)
    }

    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let prefix = if self.has_weight("lm_head") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        self.linear(hidden, prefix, profile)
    }

    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: norm must be f32"
            )));
        };
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        let x = self.buf(input)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe {
                ffi::lk_rmsnorm(
                    x.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    eps,
                )
            },
            "rmsnorm",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            // the recorded output is the per-head [rows * heads, head_dim] view
            let (rows, cols) = input.try_dims2(weight_prefix)?;
            return Ok(TensorHandle::new(vec![rows, cols], t.payload_arc()));
        }
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} % {head_dim}"
            )));
        }
        // view as [rows * n_heads, head_dim], then restore the logical shape
        let flat =
            TensorHandle::matrix(rows * (cols / head_dim), head_dim, Arc::new(Arc::clone(x)));
        let normed = self.rmsnorm(&flat, weight_prefix, eps)?;
        Ok(TensorHandle::new(vec![rows, cols], normed.payload_arc()))
    }

    fn rope(
        &self,
        input: &TensorHandle,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<TensorHandle> {
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2("rope")?;
        if positions.len() != rows || cols % head_dim != 0 {
            return Err(EngineError::TensorShape("rope: shape mismatch".into()));
        }
        if rope_type == RopeType::None {
            return Ok(input.clone());
        }
        let pos = self.host_input_u32(positions)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        // out-of-place: copy then rotate (after replay check so graph replay does 0 extra copies!)
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe { ffi::lk_copy_f32(x.as_ptr(), out.as_mut_ptr(), rows * cols) },
            "copy",
        )?;

        let rt = if rope_type == RopeType::NeoX { 0 } else { 1 };
        check(
            unsafe {
                ffi::lk_rope(
                    out.as_mut_ptr(),
                    pos.as_ptr() as *const i32,
                    rows as i32,
                    (cols / head_dim) as i32,
                    head_dim as i32,
                    theta,
                    rt,
                    rot_dim as i32,
                )
            },
            "rope",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (x, y) = (self.buf(a)?, self.buf(b)?);
        if x.len != y.len {
            return Err(EngineError::TensorShape(format!(
                "add: len mismatch {} vs {}",
                x.len, y.len
            )));
        }
        let out = DeviceBuffer::alloc(x.len)?;
        check(
            unsafe { ffi::lk_add(x.as_ptr(), y.as_ptr(), out.as_mut_ptr(), x.len as i32) },
            "add",
        )?;
        Ok(self.tensor(a.shape().to_vec(), out))
    }

    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (_, cols) = input.try_dims2("gather_rows")?;
        let idx = self.host_input_u32(rows)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let out = DeviceBuffer::alloc(rows.len() * cols)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    x.as_ptr(),
                    idx.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    rows.len() as i32,
                    cols as i32,
                )
            },
            "gather_rows",
        )?;
        Ok(self.tensor(vec![rows.len(), cols], out))
    }

    fn slice_rows(&self, input: &TensorHandle, start: usize, count: usize) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2("slice_rows")?;
        if start + count > rows {
            return Err(EngineError::InvalidArgument(format!(
                "slice_rows: [{start}..{}) out of bounds for {rows}",
                start + count
            )));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(count * cols)?;
        if count > 0 && cols > 0 {
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        out.as_mut_ptr() as *mut c_void,
                        x.as_ptr().add(start * cols) as *const c_void,
                        count * cols * 4,
                    )
                },
                "slice_rows d2d",
            )?;
        }
        Ok(self.tensor(vec![count, cols], out))
    }

    fn concat_rows(&self, parts: &[&TensorHandle]) -> Result<TensorHandle> {
        if parts.is_empty() {
            return Err(EngineError::InvalidArgument("concat_rows: empty".into()));
        }
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        let cols = parts[0].try_dims2("concat_rows")?.1;
        let mut total_rows = 0usize;
        let mut bufs = Vec::with_capacity(parts.len());
        for p in parts {
            let (r, c) = p.try_dims2("concat_rows")?;
            if c != cols {
                return Err(EngineError::InvalidArgument(format!(
                    "concat_rows: col mismatch {c} vs {cols}"
                )));
            }
            total_rows += r;
            bufs.push((r, self.buf(p)?));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(total_rows * cols)?;
        let mut off = 0usize;
        for (r, b) in bufs {
            if r > 0 && cols > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            out.as_mut_ptr().add(off * cols) as *mut c_void,
                            b.as_ptr() as *const c_void,
                            r * cols * 4,
                        )
                    },
                    "concat_rows d2d",
                )?;
            }
            off += r;
        }
        Ok(self.tensor(vec![total_rows, cols], out))
    }

    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_silu(xb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "silu",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, yb) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_mul(xb.as_ptr(), yb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "mul",
        )?;
        Ok(self.tensor(a.shape().to_vec(), out))
    }

    fn reshape(&self, x: &TensorHandle, rows: usize, cols: usize) -> Result<TensorHandle> {
        Ok(TensorHandle::new(vec![rows, cols], x.payload_arc()))
    }

    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        if let Some(t) = self.replaying() {
            let u = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("split_cols replay".into()))?;
            return Ok((t, u));
        }
        let xb = self.buf(x)?;
        let (rows, cols) = x.try_dims2("split_cols")?;
        let l = DeviceBuffer::alloc(rows * a)?;
        let r = DeviceBuffer::alloc(rows * (cols - a))?;
        check(
            unsafe {
                ffi::lk_split_cols(
                    xb.as_ptr(),
                    l.as_mut_ptr(),
                    r.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    a as i32,
                )
            },
            "split_cols",
        )?;
        Ok((
            self.tensor(vec![rows, a], l),
            self.tensor(vec![rows, cols - a], r),
        ))
    }

    fn repeat_groups(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let (rows, n) = x.try_dims2("repeat_groups")?;
        let out = DeviceBuffer::alloc(rows * groups * n)?;
        check(
            unsafe {
                ffi::lk_repeat_groups(
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "repeat_groups",
        )?;
        Ok(self.tensor(vec![rows, groups * n], out))
    }

    fn l2norm_groups(&self, x: &TensorHandle, groups: usize, eps: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let xb = self.buf(x)?;
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_l2norm_groups(xb.as_ptr(), out.as_mut_ptr(), rows as i32, n as i32, eps)
            },
            "l2norm_groups",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let (xb, sb) = (self.buf(x)?, self.buf(s)?);
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_mul_group_scale(
                    xb.as_ptr(),
                    sb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    n as i32,
                )
            },
            "mul_group_scale",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = a.shape().first().copied().unwrap_or(1) * groups.max(1);
        let (ab, bb) = (self.buf(a)?, self.buf(b)?);
        let n = ab.len / rows.max(1);
        let out = DeviceBuffer::alloc(rows)?;
        check(
            unsafe {
                ffi::lk_ple_gate(
                    ab.as_ptr(),
                    bb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    n as i32,
                )
            },
            "ple_gate",
        )?;
        Ok(self.tensor(vec![rows / groups.max(1), groups], out))
    }
    fn rmsnorm_groups(
        &self,
        x: &TensorHandle,
        gamma_prefix: &str,
        groups: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(gamma_prefix)?;
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{gamma_prefix}: norm must be f32"
            )));
        };
        let xb = self.buf(x)?;
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_rmsnorm_groups(
                    xb.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    groups as i32,
                    n as i32,
                    eps,
                )
            },
            "rmsnorm_groups",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn group_mean(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = x.shape().first().copied().unwrap_or(1);
        let xb = self.buf(x)?;
        let n = xb.len / (t * groups.max(1)).max(1);
        let out = DeviceBuffer::alloc(t * n)?;
        check(
            unsafe {
                ffi::lk_group_mean(
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "group_mean",
        )?;
        Ok(self.tensor(vec![t, n], out))
    }
    fn add_grouped_scale(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        w: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = block.shape().first().copied().unwrap_or(1);
        let (rb, bb, wb) = (self.buf(res)?, self.buf(block)?, self.buf(w)?);
        let n = bb.len / t.max(1);
        let out = DeviceBuffer::alloc(rb.len)?;
        check(
            unsafe {
                ffi::lk_add_grouped_scale(
                    rb.as_ptr(),
                    bb.as_ptr(),
                    wb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "add_grouped_scale",
        )?;
        Ok(self.tensor(res.shape().to_vec(), out))
    }
    fn allocate_recurrent_state(
        &self,
        _layer_prefix: &str,
        _c: usize,
        _h: usize,
        _heads: usize,
        _d: usize,
    ) -> Result<()> {
        // state buffers are created per request on first use
        Ok(())
    }
    fn reset_recurrent_state(&self, request_id: u64) {
        // Only drain the work stream when this request actually owns a captured
        // graph or recurrent state buffers (avoids stalling concurrent decode on
        // stateless models / Hy4 SWA-only requests).
        let has_graph = self.graph.has_owner(request_id);
        let has_rec = self
            .recurrent
            .lock()
            .expect("recurrent")
            .keys()
            .any(|&(_, id)| id == request_id);
        if has_graph || has_rec {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
        }
        self.spec_recording
            .lock()
            .expect("spec")
            .remove(&request_id);
        if has_graph {
            self.graph.forget(request_id);
        }
        if has_rec {
            self.recurrent
                .lock()
                .expect("recurrent")
                .retain(|(_, id), _| *id != request_id);
        }
        for layer in self.kv.read().expect("kv").values() {
            if let Some(ring) = &layer.ring {
                ring.lock().expect("swa ring").release(request_id);
            }
        }
        for idx in self.hy4_idx_pools.read().expect("hy4 idx").values() {
            idx.stage.lock().expect("idx stage").release(request_id);
        }
        for p in self.dsv41_pending.read().expect("dsv41 pending").values() {
            p.stage.lock().expect("dsv41 pending").release(request_id);
        }
        for dr in self.dspark_rings.read().expect("dspark rings").values() {
            dr.lock().expect("dspark ring").release(request_id);
        }
        for qsa in self.qsa_pools.read().expect("qsa pools").values() {
            qsa.stage.lock().expect("qsa stage").release(request_id);
        }
    }
    fn begin_recurrent_spec_verify(&self, request_id: u64) -> Result<()> {
        // Pre-allocate snapshot buffers outside CUDA-graph capture; the actual
        // snapshot writes are fused inline into `k_gdn_prep` / `k_gdn_rows`
        // (and `depthwise_conv1d` for non-GDN conv layers), eliminating 60+
        // per-round cudaMemcpyAsync calls on the critical path.
        let mut rec = self.recurrent.lock().expect("recurrent");
        for ((_, id), entry) in rec.iter_mut() {
            if *id != request_id {
                continue;
            }
            if let Some(ref conv) = entry.conv {
                let need = conv.len;
                if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
            }
            if let Some(ref state) = entry.state {
                let need = state.len;
                if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
            }
            entry.verify_conv = None;
            entry.verify_gdn = None;
        }
        self.spec_recording.lock().expect("spec").insert(request_id);
        Ok(())
    }
    fn commit_recurrent_spec_verify(
        &self,
        request_id: u64,
        n_keep: usize,
        n_total: usize,
    ) -> Result<()> {
        self.spec_recording
            .lock()
            .expect("spec")
            .remove(&request_id);
        let mut rec = self.recurrent.lock().expect("recurrent");
        let mut gdn_scratch: Option<DeviceBuffer> = None;
        for ((_, id), entry) in rec.iter_mut() {
            if *id != request_id {
                continue;
            }
            let vconv = entry.verify_conv.take();
            let vgdn = entry.verify_gdn.take();
            if n_keep >= n_total {
                continue;
            }
            if let (Some(vc), Some(ref conv), Some(ref snap)) =
                (vconv, &entry.conv, &entry.snap_conv)
            {
                check(
                    unsafe { ffi::lk_copy_f32(snap.as_ptr(), conv.as_mut_ptr(), conv.len) },
                    "restore_conv",
                )?;
                if n_keep > 0 {
                    check(
                        unsafe {
                            ffi::lk_conv1d_history(
                                vc.x.as_ptr().add(vc.start_elem) as *mut f32,
                                conv.as_mut_ptr(),
                                n_keep as i32,
                                vc.hist_rows as i32,
                                vc.c as i32,
                            )
                        },
                        "rollback conv1d_history",
                    )?;
                }
            }
            if let (Some(vg), Some(ref state), Some(ref snap)) =
                (vgdn, &entry.state, &entry.snap_state)
            {
                check(
                    unsafe { ffi::lk_copy_f32(snap.as_ptr(), state.as_mut_ptr(), state.len) },
                    "restore_state",
                )?;
                if n_keep > 0 {
                    let need_out = (vg.start + n_keep) * vg.heads * vg.dv;
                    if gdn_scratch.as_ref().is_none_or(|b| b.len < need_out) {
                        gdn_scratch = Some(DeviceBuffer::alloc(need_out)?);
                    }
                    let out = gdn_scratch.as_ref().unwrap();
                    check(
                        unsafe {
                            ffi::lk_gdn(
                                vg.q.as_ptr(),
                                vg.k.as_ptr(),
                                vg.v.as_ptr(),
                                vg.g.as_ptr(),
                                vg.beta.as_ptr(),
                                state.as_mut_ptr(),
                                out.as_mut_ptr(),
                                vg.start as i32,
                                (vg.start + n_keep) as i32,
                                vg.k_heads as i32,
                                vg.heads as i32,
                                vg.dk as i32,
                                vg.dv as i32,
                            )
                        },
                        "rollback gdn",
                    )?;
                }
            }
        }
        Ok(())
    }
    fn depthwise_conv1d(
        &self,
        layer_prefix: &str,
        x: &TensorHandle,
        weight_prefix: &str,
        dilation: usize,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let xb = self.buf(x)?;
        let (rows, c) = x.try_dims2("conv1d")?;
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: wd, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: conv must be f32"
            )));
        };
        let taps = wd.len / c;
        let hist_rows = (taps - 1) * dilation;
        // Record before `replaying()` so CUDA-graph verify replays also capture live inputs!
        {
            let spec = self.spec_recording.lock().expect("spec");
            if !spec.is_empty() {
                let mut rec = self.recurrent.lock().expect("recurrent");
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    if spec.contains(&id) {
                        let start = ctx.cu_seqlens_q[seq] as usize;
                        if let Some(entry) = rec.get_mut(&(layer_prefix.to_string(), id)) {
                            entry.verify_conv = Some(VerifyConvCuda {
                                x: Arc::clone(xb),
                                start_elem: start * c,
                                hist_rows,
                                c,
                            });
                        }
                    }
                }
            }
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(rows * c)?;
        let spec_ids: Vec<u64> = {
            let spec = self.spec_recording.lock().expect("spec");
            ctx.seq_ids
                .iter()
                .copied()
                .filter(|id| spec.contains(id))
                .collect()
        };
        let mut rec = self.recurrent.lock().expect("recurrent");
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let key = (layer_prefix.to_string(), id);
            let entry = rec.entry(key).or_default();
            if entry.conv.is_none() {
                entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
            }
            if spec_ids.contains(&id) {
                let need = hist_rows * c;
                if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
                let hist_r = entry.conv.as_ref().expect("conv");
                let snap = entry.snap_conv.as_ref().expect("snap_conv");
                check(
                    unsafe { ffi::lk_copy_f32(hist_r.as_ptr(), snap.as_mut_ptr(), need) },
                    "snap_conv",
                )?;
                entry.verify_conv = Some(VerifyConvCuda {
                    x: Arc::clone(xb),
                    start_elem: start * c,
                    hist_rows,
                    c,
                });
            }
            let hist = entry.conv.as_ref().expect("conv");
            let t = end - start;
            check(
                unsafe {
                    ffi::lk_conv1d(
                        xb.as_ptr().add(start * c),
                        hist.as_ptr(),
                        wd.as_ptr(),
                        out.as_mut_ptr().add(start * c),
                        t as i32,
                        hist_rows as i32,
                        c as i32,
                        taps as i32,
                        dilation as i32,
                    )
                },
                "conv1d",
            )?;
            check(
                unsafe {
                    ffi::lk_conv1d_history(
                        xb.as_ptr().add(start * c) as *mut f32,
                        hist.as_mut_ptr(),
                        t as i32,
                        hist_rows as i32,
                        c as i32,
                    )
                },
                "conv1d_history",
            )?;
        }
        Ok(self.tensor(vec![rows, c], out))
    }
    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_scale(xb.as_ptr(), out.as_mut_ptr(), s, xb.len as i32) },
            "scale",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn gdn_log_decay(
        &self,
        alpha: &TensorHandle,
        dt_bias: &TensorHandle,
        a_log: &TensorHandle,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (ab, db, lb) = (self.buf(alpha)?, self.buf(dt_bias)?, self.buf(a_log)?);
        let h = db.len;
        if h == 0 || lb.len != h || ab.len % h != 0 {
            return Err(EngineError::TensorShape(format!(
                "gdn_log_decay: alpha {} elements, dt_bias {h}, a_log {}",
                ab.len, lb.len
            )));
        }
        let out = DeviceBuffer::alloc(ab.len)?;
        check(
            unsafe {
                ffi::lk_gdn_decay(
                    ab.as_ptr(),
                    db.as_ptr(),
                    lb.as_ptr(),
                    out.as_mut_ptr(),
                    (ab.len / h) as i32,
                    h as i32,
                )
            },
            "gdn_decay",
        )?;
        Ok(self.tensor(alpha.shape().to_vec(), out))
    }
    fn gdn_log_decay_weights(
        &self,
        alpha: &TensorHandle,
        dt_bias_prefix: &str,
        a_log_prefix: &str,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let ab = self.buf(alpha)?;
        let dw = self.weight(dt_bias_prefix)?;
        let lw = self.weight(a_log_prefix)?;
        let (CudaWeight::F32 { data: db, .. }, CudaWeight::F32 { data: lb, .. }) = (&*dw, &*lw)
        else {
            return Err(EngineError::Backend(format!(
                "gdn_log_decay_weights: {dt_bias_prefix}/{a_log_prefix} must be f32"
            )));
        };
        let h = db.len;
        if h == 0 || lb.len != h || ab.len % h != 0 {
            return Err(EngineError::TensorShape(format!(
                "gdn_log_decay_weights: alpha {} elements, dt_bias {h}, a_log {}",
                ab.len, lb.len
            )));
        }
        let out = DeviceBuffer::alloc(ab.len)?;
        check(
            unsafe {
                ffi::lk_gdn_decay(
                    ab.as_ptr(),
                    db.as_ptr(),
                    lb.as_ptr(),
                    out.as_mut_ptr(),
                    (ab.len / h) as i32,
                    h as i32,
                )
            },
            "gdn_decay",
        )?;
        Ok(self.tensor(alpha.shape().to_vec(), out))
    }
    fn hc_combine(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        inject: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = block.shape().first().copied().unwrap_or(1);
        let (rb, bb, ib) = (self.buf(res)?, self.buf(block)?, self.buf(inject)?);
        let n = bb.len / t.max(1);
        let out = DeviceBuffer::alloc(rb.len)?;
        check(
            unsafe {
                ffi::lk_hc_combine(
                    rb.as_ptr(),
                    bb.as_ptr(),
                    ib.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "hc_combine",
        )?;
        Ok(self.tensor(res.shape().to_vec(), out))
    }
    fn rmsnorm_rope(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if positions.len() != rows || cols % head_dim != 0 {
            return Err(EngineError::TensorShape(
                "rmsnorm_rope: shape mismatch".into(),
            ));
        }
        if rope_type == RopeType::None {
            return self.rmsnorm_per_head(input, weight_prefix, eps, head_dim);
        }
        let pos = self.host_input_u32(positions)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let x = self.buf(input)?;
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: gamma, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: norm must be f32"
            )));
        };
        let out = DeviceBuffer::alloc(rows * cols)?;
        let rt = if rope_type == RopeType::NeoX { 0 } else { 1 };
        check(
            unsafe {
                ffi::lk_rmsnorm_rope(
                    x.as_ptr(),
                    gamma.as_ptr(),
                    pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    rows as i32,
                    (cols / head_dim) as i32,
                    head_dim as i32,
                    theta,
                    rt,
                    rot_dim as i32,
                    eps,
                )
            },
            "rmsnorm_rope",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }
    fn gated_delta_net(
        &self,
        layer_prefix: &str,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        g: &TensorHandle,
        beta: &TensorHandle,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb, gb, bb) = (
            self.buf(q)?,
            self.buf(k)?,
            self.buf(v)?,
            self.buf(g)?,
            self.buf(beta)?,
        );
        let rows = q.shape()[0];
        let heads = bb.len / rows.max(1);
        let dv = vb.len / rows.max(1) / heads.max(1);
        let dk = dv; // ssm.state_size is shared by k and v
        let k_heads = (qb.len / rows.max(1)) / dk.max(1);
        {
            let spec = self.spec_recording.lock().expect("spec");
            if !spec.is_empty() {
                let mut rec = self.recurrent.lock().expect("recurrent");
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    if spec.contains(&id) {
                        let start = ctx.cu_seqlens_q[seq] as usize;
                        if let Some(entry) = rec.get_mut(&(layer_prefix.to_string(), id)) {
                            entry.verify_gdn = Some(VerifyGdnCuda {
                                q: Arc::clone(qb),
                                k: Arc::clone(kb),
                                v: Arc::clone(vb),
                                g: Arc::clone(gb),
                                beta: Arc::clone(bb),
                                start,
                                k_heads,
                                heads,
                                dk,
                                dv,
                            });
                        }
                    }
                }
            }
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(rows * heads * dv)?;
        let spec_ids: Vec<u64> = {
            let spec = self.spec_recording.lock().expect("spec");
            ctx.seq_ids
                .iter()
                .copied()
                .filter(|id| spec.contains(id))
                .collect()
        };
        let mut rec = self.recurrent.lock().expect("recurrent");
        let can_batch_gdn =
            ctx.seq_ids.len() > 1 && dk.is_multiple_of(128) && dk <= 1024 && dv.is_multiple_of(8);
        if can_batch_gdn {
            let n_seqs = ctx.seq_ids.len();
            let mut state_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
            let mut snap_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
            let mut any_snap = false;
            for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                let start = ctx.cu_seqlens_q[seq] as usize;
                let key = (layer_prefix.to_string(), id);
                let entry = rec.entry(key).or_default();
                if entry.state.is_none() {
                    entry.state = Some(DeviceBuffer::zeroed(heads * dv * dk)?);
                }
                let snap_ptr = if spec_ids.contains(&id) {
                    let need = heads * dv * dk;
                    if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                        entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    }
                    entry.verify_gdn = Some(VerifyGdnCuda {
                        q: Arc::clone(qb),
                        k: Arc::clone(kb),
                        v: Arc::clone(vb),
                        g: Arc::clone(gb),
                        beta: Arc::clone(bb),
                        start,
                        k_heads,
                        heads,
                        dk,
                        dv,
                    });
                    any_snap = true;
                    entry.snap_state.as_ref().unwrap().as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                state_ptrs.push(entry.state.as_ref().expect("state").as_mut_ptr());
                snap_ptrs.push(snap_ptr);
            }
            let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
            let state_bytes = unsafe {
                std::slice::from_raw_parts(
                    state_ptrs.as_ptr() as *const u8,
                    std::mem::size_of_val(state_ptrs.as_slice()),
                )
            };
            let d_states = self
                .graph
                .host_input(state_bytes, state_bytes.len().div_ceil(4))?;
            let d_snaps = if any_snap {
                let snap_bytes = unsafe {
                    std::slice::from_raw_parts(
                        snap_ptrs.as_ptr() as *const u8,
                        std::mem::size_of_val(snap_ptrs.as_slice()),
                    )
                };
                Some(
                    self.graph
                        .host_input(snap_bytes, snap_bytes.len().div_ceil(4))?,
                )
            } else {
                None
            };
            let snap_arr = d_snaps
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const *mut f32);
            check(
                unsafe {
                    ffi::lk_gdn_batched(
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        gb.as_ptr(),
                        bb.as_ptr(),
                        d_states.as_ptr() as *const *mut f32,
                        snap_arr,
                        d_cu.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        n_seqs as i32,
                        k_heads as i32,
                        heads as i32,
                        dk as i32,
                        dv as i32,
                    )
                },
                "gdn_batched",
            )?;
            return Ok(self.tensor(vec![rows, heads * dv], out));
        }
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let key = (layer_prefix.to_string(), id);
            let entry = rec.entry(key).or_default();
            if entry.state.is_none() {
                entry.state = Some(DeviceBuffer::zeroed(heads * dv * dk)?);
            }
            let snap_ptr = if spec_ids.contains(&id) {
                let need = heads * dv * dk;
                if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
                entry.verify_gdn = Some(VerifyGdnCuda {
                    q: Arc::clone(qb),
                    k: Arc::clone(kb),
                    v: Arc::clone(vb),
                    g: Arc::clone(gb),
                    beta: Arc::clone(bb),
                    start,
                    k_heads,
                    heads,
                    dk,
                    dv,
                });
                entry.snap_state.as_ref().unwrap().as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let state = entry.state.as_ref().expect("state");
            check(
                unsafe {
                    ffi::lk_gdn_snap(
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        gb.as_ptr(),
                        bb.as_ptr(),
                        state.as_mut_ptr(),
                        snap_ptr,
                        out.as_mut_ptr(),
                        start as i32,
                        end as i32,
                        k_heads as i32,
                        heads as i32,
                        dk as i32,
                        dv as i32,
                    )
                },
                "gdn",
            )?;
        }
        Ok(self.tensor(vec![rows, heads * dv], out))
    }
    fn gdn_prep(
        &self,
        conv_prefix: &str,
        qkv: &TensorHandle,
        conv_w: &str,
        beta_p: &TensorHandle,
        alpha: &TensorHandle,
        dt_bias: &str,
        a_log: &str,
        hk: usize,
        hv: usize,
        d: usize,
        eps: f32,
        ctx: &ForwardContext,
    ) -> Result<(
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
    )> {
        let (rows, c) = qkv.try_dims2("gdn_prep")?;
        let cw = self.weight(conv_w)?;
        let dt_w = self.weight(dt_bias)?;
        let al_w = self.weight(a_log)?;
        let fused_ok = !ctx.seq_ids.is_empty()
            && rows >= 1
            && d == 128
            && c == (2 * hk + hv) * d
            && matches!(&*cw, CudaWeight::F32 { .. })
            && matches!(&*dt_w, CudaWeight::F32 { .. })
            && matches!(&*al_w, CudaWeight::F32 { .. });
        let taps = match &*cw {
            CudaWeight::F32 { data, .. } if c > 0 => data.len / c,
            _ => 0,
        };
        if fused_ok && (1..=4).contains(&taps) {
            let hist_rows = taps - 1;
            {
                let spec = self.spec_recording.lock().expect("spec");
                if !spec.is_empty() {
                    let qkv_b = self.buf(qkv)?;
                    let mut rec = self.recurrent.lock().expect("recurrent");
                    for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                        if spec.contains(&id) {
                            let start = ctx.cu_seqlens_q[seq] as usize;
                            if let Some(entry) = rec.get_mut(&(conv_prefix.to_string(), id)) {
                                entry.verify_conv = Some(VerifyConvCuda {
                                    x: Arc::clone(qkv_b),
                                    start_elem: start * c,
                                    hist_rows,
                                    c,
                                });
                            }
                        }
                    }
                }
            }
            if ctx.seq_ids.len() == 1 {
                if let Some(q) = self.replaying() {
                    let k = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay k".into()))?;
                    let v = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay v".into()))?;
                    let g = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay g".into()))?;
                    let beta = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay beta".into()))?;
                    return Ok((q, k, v, g, beta));
                }
            }
            let (qkv_b, bp_b, alpha_b) = (self.buf(qkv)?, self.buf(beta_p)?, self.buf(alpha)?);
            let (cw_p, dt_p, al_p) = match (&*cw, &*dt_w, &*al_w) {
                (
                    CudaWeight::F32 { data: cw, .. },
                    CudaWeight::F32 { data: dt, .. },
                    CudaWeight::F32 { data: al, .. },
                ) => (cw.as_ptr(), dt.as_ptr(), al.as_ptr()),
                _ => unreachable!(),
            };
            let spec_ids: Vec<u64> = {
                let spec = self.spec_recording.lock().expect("spec");
                ctx.seq_ids
                    .iter()
                    .copied()
                    .filter(|id| spec.contains(id))
                    .collect()
            };
            let q_out = DeviceBuffer::alloc(rows * hk * d)?;
            let k_out = DeviceBuffer::alloc(rows * hk * d)?;
            let v_out = DeviceBuffer::alloc(rows * hv * d)?;
            let g_out = DeviceBuffer::alloc(rows * hv)?;
            let beta_out = DeviceBuffer::alloc(rows * hv)?;
            if ctx.seq_ids.len() == 1 {
                let recording = spec_ids.contains(&ctx.seq_ids[0]);
                let mut rec = self.recurrent.lock().expect("recurrent");
                let entry = rec
                    .entry((conv_prefix.to_string(), ctx.seq_ids[0]))
                    .or_default();
                if entry.conv.is_none() {
                    entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
                }
                let snap_ptr = if recording {
                    let need = hist_rows * c;
                    if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                        entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    }
                    entry.verify_conv = Some(VerifyConvCuda {
                        x: Arc::clone(qkv_b),
                        start_elem: 0,
                        hist_rows,
                        c,
                    });
                    entry.snap_conv.as_ref().unwrap().as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let hist = entry.conv.as_ref().expect("conv");
                check(
                    unsafe {
                        ffi::lk_gdn_prep_snap(
                            qkv_b.as_ptr(),
                            hist.as_mut_ptr(),
                            snap_ptr,
                            cw_p,
                            bp_b.as_ptr(),
                            alpha_b.as_ptr(),
                            dt_p,
                            al_p,
                            q_out.as_mut_ptr(),
                            k_out.as_mut_ptr(),
                            v_out.as_mut_ptr(),
                            g_out.as_mut_ptr(),
                            beta_out.as_mut_ptr(),
                            rows as i32,
                            taps as i32,
                            hk as i32,
                            hv as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "gdn_prep",
                )?;
            } else {
                let n_seqs = ctx.seq_ids.len();
                let mut rec = self.recurrent.lock().expect("recurrent");
                let mut hist_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
                let mut snap_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
                let mut any_snap = false;
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    let start = ctx.cu_seqlens_q[seq] as usize;
                    let entry = rec.entry((conv_prefix.to_string(), id)).or_default();
                    if entry.conv.is_none() {
                        entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
                    }
                    let snap_ptr = if spec_ids.contains(&id) {
                        let need = hist_rows * c;
                        if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                            entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                        }
                        entry.verify_conv = Some(VerifyConvCuda {
                            x: Arc::clone(qkv_b),
                            start_elem: start * c,
                            hist_rows,
                            c,
                        });
                        any_snap = true;
                        entry.snap_conv.as_ref().unwrap().as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    hist_ptrs.push(entry.conv.as_ref().expect("conv").as_mut_ptr());
                    snap_ptrs.push(snap_ptr);
                }
                let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
                let hist_bytes = unsafe {
                    std::slice::from_raw_parts(
                        hist_ptrs.as_ptr() as *const u8,
                        std::mem::size_of_val(hist_ptrs.as_slice()),
                    )
                };
                let d_hists = self
                    .graph
                    .host_input(hist_bytes, hist_bytes.len().div_ceil(4))?;
                let d_snaps = if any_snap {
                    let snap_bytes = unsafe {
                        std::slice::from_raw_parts(
                            snap_ptrs.as_ptr() as *const u8,
                            std::mem::size_of_val(snap_ptrs.as_slice()),
                        )
                    };
                    Some(
                        self.graph
                            .host_input(snap_bytes, snap_bytes.len().div_ceil(4))?,
                    )
                } else {
                    None
                };
                let snap_arr = d_snaps
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr() as *const *mut f32);
                check(
                    unsafe {
                        ffi::lk_gdn_prep_batched(
                            qkv_b.as_ptr(),
                            d_hists.as_ptr() as *const *mut f32,
                            snap_arr,
                            d_cu.as_ptr() as *const i32,
                            cw_p,
                            bp_b.as_ptr(),
                            alpha_b.as_ptr(),
                            dt_p,
                            al_p,
                            q_out.as_mut_ptr(),
                            k_out.as_mut_ptr(),
                            v_out.as_mut_ptr(),
                            g_out.as_mut_ptr(),
                            beta_out.as_mut_ptr(),
                            n_seqs as i32,
                            taps as i32,
                            hk as i32,
                            hv as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "gdn_prep_batched",
                )?;
            }
            return Ok((
                self.tensor(vec![rows, hk * d], q_out),
                self.tensor(vec![rows, hk * d], k_out),
                self.tensor(vec![rows, hv * d], v_out),
                self.tensor(vec![rows, hv], g_out),
                self.tensor(vec![rows, hv], beta_out),
            ));
        }
        // Fallback for non-128 d, multi-sequence batches, or taps > 4.
        let conv = self.depthwise_conv1d(conv_prefix, qkv, conv_w, 1, ctx)?;
        let conv = self.silu(&conv)?;
        let (q, rest) = self.split_cols(&conv, hk * d)?;
        let (k, v) = self.split_cols(&rest, hk * d)?;
        let q = self.l2norm_groups(&q, hk, eps)?;
        let k = self.l2norm_groups(&k, hk, eps)?;
        let beta = self.sigmoid(beta_p)?;
        let g = self.gdn_log_decay_weights(alpha, dt_bias, a_log)?;
        Ok((q, k, v, g, beta))
    }
    fn rmsnorm_per_head_mul_sigmoid(
        &self,
        x: &TensorHandle,
        gate: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let (rows, cols) = x.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} % {head_dim}"
            )));
        }
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: gw, .. } = &*w else {
            let normed = self.rmsnorm_per_head(x, weight_prefix, eps, head_dim)?;
            return self.mul_sigmoid(&normed, gate);
        };
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, gb) = (self.buf(x)?, self.buf(gate)?);
        let out = DeviceBuffer::alloc(rows * cols)?;
        let total_heads = rows * (cols / head_dim);
        check(
            unsafe {
                ffi::lk_rmsnorm_mul_sigmoid(
                    xb.as_ptr(),
                    gb.as_ptr(),
                    gw.as_ptr(),
                    out.as_mut_ptr(),
                    total_heads as i32,
                    head_dim as i32,
                    eps,
                )
            },
            "rmsnorm_mul_sigmoid",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }
    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (g, u) = (self.buf(gate)?, self.buf(up)?);
        let out = DeviceBuffer::alloc(g.len)?;
        check(
            unsafe { ffi::lk_silu_mul(g.as_ptr(), u.as_ptr(), out.as_mut_ptr(), g.len as i32) },
            "silu_mul",
        )?;
        Ok(self.tensor(gate.shape().to_vec(), out))
    }

    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let b = self.buf(x)?;
        let out = DeviceBuffer::alloc(b.len)?;
        check(
            unsafe { ffi::lk_sigmoid(b.as_ptr(), out.as_mut_ptr(), b.len as i32) },
            "sigmoid",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn mul_sigmoid(&self, x: &TensorHandle, gate: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, gb) = (self.buf(x)?, self.buf(gate)?);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_mul_sigmoid(xb.as_ptr(), gb.as_ptr(), out.as_mut_ptr(), xb.len as i32)
            },
            "mul_sigmoid",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, sb) = (self.buf(x)?, self.buf(scale)?);
        let (m, n) = x.try_dims2("mul_rows")?;
        let s = if sb.len == m {
            Arc::clone(sb)
        } else {
            return Err(EngineError::TensorShape(format!(
                "mul_rows: scale len {} for {m} rows",
                sb.len
            )));
        };
        let out = DeviceBuffer::alloc(m * n)?;
        check(
            unsafe {
                ffi::lk_mul_rows(
                    xb.as_ptr(),
                    s.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    n as i32,
                )
            },
            "mul_rows",
        )?;
        Ok(self.tensor(vec![m, n], out))
    }

    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb) = (self.buf(q)?, self.buf(k)?, self.buf(v)?);
        let (n_tokens, q_cols) = q.try_dims2("attention q")?;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("attention: no KV cache for {layer_prefix}"))
            })?;
        let (hd, n_kv) = (layer.head_dim, layer.num_kv_heads);
        // The warp-per-(token,head) kernel splits head_dim across 32 lanes; it
        // is only correct for head_dim <= 32. Fail closed rather than silently
        // computing the first 32 dims and leaving the rest garbage (real Qwen4
        // uses head_dim 256). See docs/review for the tiled-kernel follow-up.
        // the warp-per-(token,head) kernel splits head_dim across 32 lanes
        // (head_dim <= 32); wider heads take the tiled block kernel
        let tiled = hd > 32;
        if tiled && (hd % 32 != 0 || hd > 256) {
            return Err(EngineError::Backend(format!(
                "cuda attention: head_dim {hd} needs a multiple of 32 up to 256"
            )));
        }
        let n_heads = q_cols / hd;
        let row_len = n_kv * hd;
        let slots: Vec<i32> = ctx.slot_mapping.to_vec();
        let cu: Vec<i32> = ctx.cu_seqlens_q.to_vec();
        let seq_lens: Vec<i32> = ctx.seq_lens.to_vec();
        let d_slots = self.host_input_i32(&slots)?;
        let d_cu = self.host_input_i32(&cu)?;
        let d_lens = self.host_input_i32(&seq_lens)?;
        // the table grows as a sequence gains blocks: a fixed-capacity site
        // (16384 blocks = 262,144 tokens) keeps the captured copy valid
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let v_ptr = layer.ensure_v()?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        Self::write_std_kv(
            &layer,
            v_ptr,
            kb.as_ptr(),
            vb.as_ptr(),
            d_slots.as_ptr() as *const i32,
            n_tokens,
            row_len,
        )?;
        if !self.no_tc_prefill
            && n_tokens >= 16
            && (32..=256).contains(&hd)
            && hd.is_multiple_of(32)
            && n_kv > 0
            && n_heads.is_multiple_of(n_kv)
        {
            let kv_mode = match layer.storage {
                KvStorage::F32 => Some(0),
                KvStorage::F16 => Some(1),
                KvStorage::StdInt8 => hd.is_multiple_of(64).then_some(2),
                KvStorage::StdFp8 => hd.is_multiple_of(16).then_some(3),
                KvStorage::MlaInt8 { .. }
                | KvStorage::MlaFp8 { .. }
                | KvStorage::Dsv41Mxfp8
                | KvStorage::Dsv41CompFp4 { .. } => None,
            };
            if let Some(kv_mode) = kv_mode {
                let row_bytes = layer.storage.row_bytes(row_len);
                let rc = unsafe {
                    ffi::lk_flash_attention_prefill(
                        qb.as_ptr(),
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        row_bytes as i32,
                        kv_mode,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                };
                if rc == 0 {
                    return Ok(self.tensor(vec![n_tokens, q_cols], out));
                }
                if rc < 0 {
                    check(rc, "flash_attention_prefill")?;
                }
            }
        }
        if matches!(
            layer.storage,
            KvStorage::StdInt8 | KvStorage::StdFp8 | KvStorage::F16
        ) {
            let mut sc = self.qsa_scratch.lock().expect("qsa scratch");
            Self::std_split_attention(
                &mut sc,
                &layer,
                v_ptr,
                qb.as_ptr(),
                d_cu.as_ptr() as *const i32,
                d_lens.as_ptr() as *const i32,
                d_tables.as_ptr() as *const i32,
                std::ptr::null(),
                std::ptr::null(),
                0,
                ctx.max_blocks_per_seq,
                n_heads,
                n_tokens,
                !self.no_gqa_decode,
                out.as_mut_ptr(),
            )?;
            drop(sc);
            return Ok(self.tensor(vec![n_tokens, q_cols], out));
        }
        let args = (
            layer.k.as_ptr(),
            v_ptr as *const f32,
            d_cu.as_ptr() as *const i32,
            d_lens.as_ptr() as *const i32,
            d_tables.as_ptr() as *const i32,
            ctx.max_blocks_per_seq as i32,
            layer.block_size as i32,
            n_heads as i32,
            n_kv as i32,
            hd as i32,
            n_tokens as i32,
            out.as_mut_ptr(),
        );
        check(
            unsafe {
                if tiled {
                    let (kc, vc, cu, lens, tables, mb, bs, nh, nkv, dim, nt, o) = args;
                    ffi::lk_attention_hd(
                        qb.as_ptr(),
                        kc,
                        vc,
                        cu,
                        lens,
                        tables,
                        mb,
                        bs,
                        nh,
                        nkv,
                        dim,
                        nt,
                        o,
                    )
                } else {
                    let (kc, vc, cu, lens, tables, mb, bs, nh, nkv, dim, nt, o) = args;
                    ffi::lk_attention(
                        qb.as_ptr(),
                        kc,
                        vc,
                        cu,
                        lens,
                        tables,
                        mb,
                        bs,
                        nh,
                        nkv,
                        dim,
                        nt,
                        o,
                    )
                }
            },
            "attention",
        )?;
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_qsa(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        q_idx: &TensorHandle,
        k_raw: &TensorHandle,
        layer_prefix: &str,
        idx_k_norm: &str,
        positions: &[u32],
        ctx: &ForwardContext,
        kpool: usize,
        top_k: usize,
        rope_theta: f32,
        rope_dim: usize,
        rms_norm_eps: f32,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb) = (self.buf(q)?, self.buf(k)?, self.buf(v)?);
        let (qib, krb) = (self.buf(q_idx)?, self.buf(k_raw)?);
        let (n_tokens, q_cols) = q.try_dims2("attention_qsa q")?;
        let (_, qi_cols) = q_idx.try_dims2("attention_qsa q_idx")?;
        let (_, idx_dim) = k_raw.try_dims2("attention_qsa k_raw")?;
        if kpool < 2
            || !top_k.is_multiple_of(kpool)
            || idx_dim == 0
            || !qi_cols.is_multiple_of(idx_dim)
        {
            return Err(EngineError::TensorShape(format!(
                "cuda attention_qsa: invalid geometry kpool={kpool} top_k={top_k} qi_cols={qi_cols} idx_dim={idx_dim}"
            )));
        }
        let idx_heads = qi_cols / idx_dim;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("attention_qsa: no KV cache for {layer_prefix}"))
            })?;
        let (hd, n_kv, bs) = (layer.head_dim, layer.num_kv_heads, layer.block_size);
        if !bs.is_multiple_of(kpool) {
            return Err(EngineError::Backend(format!(
                "cuda attention_qsa: block_size {bs} must be a multiple of kpool {kpool}"
            )));
        }
        let tiled = hd > 32;
        if tiled && (hd % 32 != 0 || hd > 256) {
            return Err(EngineError::Backend(format!(
                "cuda attention_qsa: head_dim {hd} needs a multiple of 32 up to 256"
            )));
        }
        let knorm_w = self.weight(idx_k_norm)?;
        let CudaWeight::F32 { data: knorm, .. } = &*knorm_w else {
            return Err(EngineError::Backend(format!(
                "{idx_k_norm}: norm must be f32"
            )));
        };
        let n_heads = q_cols / hd;
        let row_len = n_kv * hd;
        let ppb = bs / kpool;
        let pool = {
            let existing = self
                .qsa_pools
                .read()
                .expect("qsa pools")
                .get(layer_prefix)
                .cloned();
            match existing {
                Some(p)
                    if p.num_blocks == layer.num_blocks
                        && p.block_size == bs
                        && p.kpool == kpool
                        && p.idx_dim == idx_dim =>
                {
                    p
                }
                _ => {
                    let mut map = self.qsa_pools.write().expect("qsa pools");
                    let pool_stride_f32 = (idx_dim + 2).div_ceil(4);
                    let p = Arc::new(QsaPoolLayer {
                        num_blocks: layer.num_blocks,
                        block_size: bs,
                        kpool,
                        pools_per_block: ppb,
                        idx_dim,
                        pooled: DeviceBuffer::zeroed_exact_floats(
                            layer.num_blocks * ppb * pool_stride_f32,
                        )?,
                        stage: Mutex::new(QsaStageState::new(bs, idx_dim)?),
                    });
                    let replaced = map
                        .insert(layer_prefix.to_string(), Arc::clone(&p))
                        .is_some();
                    if replaced {
                        bump_pool_drain_epoch();
                    }
                    p
                }
            }
        };
        let n_seqs = ctx.seq_lens.len();
        let stage_slots: Vec<i32> = {
            let mut st = pool.stage.lock().expect("qsa stage");
            let mut v = Vec::with_capacity(n_seqs);
            for seq in 0..n_seqs {
                let sid = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                v.push(st.slot_for(sid)? as i32);
            }
            v
        };
        let slots: Vec<i32> = ctx.slot_mapping.to_vec();
        let cu: Vec<i32> = ctx.cu_seqlens_q.to_vec();
        let seq_lens: Vec<i32> = ctx.seq_lens.to_vec();
        let d_slots = self.host_input_i32(&slots)?;
        let d_cu = self.host_input_i32(&cu)?;
        let d_lens = self.host_input_i32(&seq_lens)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let d_pos = self.host_input_u32(positions)?;
        let d_stage_slots = self.host_input_i32(&stage_slots)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let v_ptr = layer.ensure_v()?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        // 1) Write K and V into KV cache
        Self::write_std_kv(
            &layer,
            v_ptr,
            kb.as_ptr(),
            vb.as_ptr(),
            d_slots.as_ptr() as *const i32,
            n_tokens,
            row_len,
        )?;
        // 2) Update raw-key staging ring + completed paged pooled keys
        let rot_dim = rope_dim.min(idx_dim);
        {
            let st = pool.stage.lock().expect("qsa stage");
            if n_tokens == 1 && n_seqs == 1 {
                check(
                    unsafe {
                        ffi::lk_qsa_update_pools_decode(
                            krb.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_lens.as_ptr() as *const i32,
                            d_tables.as_ptr() as *const i32,
                            d_stage_slots.as_ptr() as *const i32,
                            knorm.as_ptr(),
                            st.raw_k.as_mut_ptr(),
                            st.raw_pos.as_mut_ptr() as *mut i32,
                            pool.pooled.as_mut_ptr() as *mut c_void,
                            bs as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_theta,
                            rot_dim as i32,
                            rms_norm_eps,
                        )
                    },
                    "qsa_update_pools_decode",
                )?;
            } else {
                check(
                    unsafe {
                        ffi::lk_qsa_update_pools_batch(
                            krb.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_cu.as_ptr() as *const i32,
                            d_lens.as_ptr() as *const i32,
                            d_tables.as_ptr() as *const i32,
                            d_stage_slots.as_ptr() as *const i32,
                            knorm.as_ptr(),
                            st.raw_k.as_mut_ptr(),
                            st.raw_pos.as_mut_ptr() as *mut i32,
                            pool.pooled.as_mut_ptr() as *mut c_void,
                            n_seqs as i32,
                            n_tokens as i32,
                            ctx.max_blocks_per_seq as i32,
                            bs as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_theta,
                            rot_dim as i32,
                            rms_norm_eps,
                        )
                    },
                    "qsa_update_pools_batch",
                )?;
            }
        }
        // 3) Score visible pooled keys + exact radix top-k cell selection (chunked to cap scratch <= 8 MiB)
        let max_pools_cap = (pool.num_blocks * ppb).max(1);
        let max_sel = top_k + kpool - 1;
        let q_chunk_max = if n_tokens == 1 {
            1
        } else {
            ((4usize << 20) / (max_pools_cap * 4)).clamp(1, n_tokens)
        };
        let mut sc = self.qsa_scratch.lock().expect("qsa scratch");
        let score_ptr =
            QsaScratch::ensure_buf(&mut sc.scores, q_chunk_max * max_pools_cap)? as *mut u32;
        let sel_ptr = QsaScratch::ensure_buf(&mut sc.sel_slots, n_tokens * max_sel)? as *mut i32;
        let nsel_ptr = QsaScratch::ensure_buf(&mut sc.n_sel, n_tokens)? as *mut i32;
        let mut t_base = 0usize;
        while t_base < n_tokens {
            let q_chunk = (n_tokens - t_base).min(q_chunk_max);
            check(
                unsafe {
                    ffi::lk_qsa_select_cells(
                        qib.as_ptr(),
                        pool.pooled.as_ptr() as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        kpool as i32,
                        idx_heads as i32,
                        idx_dim as i32,
                        top_k as i32,
                        t_base as i32,
                        q_chunk as i32,
                        max_pools_cap as i32,
                        score_ptr,
                        max_pools_cap as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel as i32,
                    )
                },
                "qsa_select_cells",
            )?;
            t_base += q_chunk;
        }
        // 4) Attend over selected cells (or dense when n_sel[t] < 0)
        if matches!(
            layer.storage,
            KvStorage::StdInt8 | KvStorage::StdFp8 | KvStorage::F16
        ) {
            Self::std_split_attention(
                &mut sc,
                &layer,
                v_ptr,
                qb.as_ptr(),
                d_cu.as_ptr() as *const i32,
                d_lens.as_ptr() as *const i32,
                d_tables.as_ptr() as *const i32,
                sel_ptr as *const i32,
                nsel_ptr as *const i32,
                max_sel,
                ctx.max_blocks_per_seq,
                n_heads,
                n_tokens,
                !self.no_gqa_decode,
                out.as_mut_ptr(),
            )?;
        } else if tiled {
            check(
                unsafe {
                    ffi::lk_attention_hd_sel(
                        qb.as_ptr(),
                        layer.k.as_ptr(),
                        v_ptr as *const f32,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        sel_ptr as *const i32,
                        nsel_ptr as *const i32,
                        max_sel as i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                },
                "qsa attention_hd_sel",
            )?;
        } else {
            check(
                unsafe {
                    ffi::lk_attention_sel(
                        qb.as_ptr(),
                        layer.k.as_ptr(),
                        v_ptr as *const f32,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        sel_ptr as *const i32,
                        nsel_ptr as *const i32,
                        max_sel as i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                },
                "qsa attention_sel",
            )?;
        }
        drop(sc);
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    fn rmsnorm_plain(&self, input: &TensorHandle, eps: f32) -> Result<TensorHandle> {
        let (rows, cols) = input.try_dims2("rmsnorm_plain")?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let x = self.buf(input)?;
        let ones = self.ones_vector(cols)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe {
                ffi::lk_rmsnorm(
                    x.as_ptr(),
                    ones.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    eps,
                )
            },
            "rmsnorm_plain",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (ra, ca) = a.try_dims2("concat a")?;
        let (rb, cb) = b.try_dims2("concat b")?;
        if ra != rb {
            return Err(EngineError::TensorShape(format!(
                "concat_cols: {ra} and {rb} rows"
            )));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xa, xb) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(ra * (ca + cb))?;
        check(
            unsafe {
                ffi::lk_concat_cols(
                    xa.as_ptr(),
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    ra as i32,
                    ca as i32,
                    cb as i32,
                )
            },
            "concat_cols",
        )?;
        Ok(self.tensor(vec![ra, ca + cb], out))
    }

    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle> {
        if data.len() != rows * cols {
            return Err(EngineError::TensorShape(format!(
                "host_tensor: {} values for {rows}x{cols}",
                data.len()
            )));
        }
        let buf = self.graph.host_input(bytemuck_bytes(&data), data.len())?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        Ok(self.tensor(vec![rows, cols], buf))
    }

    fn add_bias(&self, x: &TensorHandle, bias_prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(bias_prefix)?;
        let CudaWeight::F32 { data, cols, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{bias_prefix} (a bias must be f32)"
            )));
        };
        let (rows, xc) = x.try_dims2(bias_prefix)?;
        if xc != data.len {
            return Err(EngineError::WeightShape {
                prefix: bias_prefix.to_string(),
                expected: vec![xc],
                got: vec![data.len],
            });
        }
        let _ = cols;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(rows * xc)?;
        check(
            unsafe {
                ffi::lk_add_bias(
                    xb.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    xc as i32,
                )
            },
            "add_bias",
        )?;
        Ok(self.tensor(vec![rows, xc], out))
    }

    fn silu_mul_clamped(
        &self,
        gate: &TensorHandle,
        up: &TensorHandle,
        limit: f32,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (g, u) = (self.buf(gate)?, self.buf(up)?);
        if g.len != u.len {
            return Err(EngineError::TensorShape(
                "silu_mul_clamped: gate and up differ".into(),
            ));
        }
        let n = g.len;
        let out = DeviceBuffer::alloc(n)?;
        check(
            unsafe {
                ffi::lk_silu_mul_clamped(g.as_ptr(), u.as_ptr(), out.as_mut_ptr(), n as i32, limit)
            },
            "silu_mul_clamped",
        )?;
        let shape = gate.shape().to_vec();
        Ok(self.tensor(shape, out))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let (n_tokens, q_cols) = q.try_dims2("mla q")?;
        let row_len = k.try_dims2("mla k")?.1;
        let n_heads = q_cols / row_len;
        self.mla_attention_inner(
            Some(q),
            n_tokens,
            n_heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            true,
            false,
        )
    }

    fn rope_tail_yarn(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail_yarn")?;
        if cols != heads * head_dim || positions.len() != t {
            return Err(EngineError::TensorShape(format!(
                "rope_tail_yarn: shape [{t}, {cols}] vs {heads}x{head_dim} / {} pos",
                positions.len()
            )));
        }
        let xb = self.buf(x)?;
        let d_pos = self.host_input_u32(positions)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail_yarn(
                    xb.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    freq_base,
                    freq_scale,
                    ext_factor,
                    beta_fast,
                    beta_slow,
                    n_ctx_orig as i32,
                    i32::from(inverse),
                )
            },
            "rope_tail_yarn",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    fn dsv41_hc_mixes(
        &self,
        mixes: &TensorHandle,
        scale_prefix: &str,
        base_prefix: &str,
        hc: usize,
        eps: f32,
        sinkhorn_iters: usize,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let (t, mdim) = mixes.try_dims2("dsv41_hc_mixes")?;
        let expect = (2 + hc) * hc;
        if mdim != expect {
            return Err(EngineError::TensorShape(format!(
                "dsv41_hc_mixes: expected {expect}, got {mdim}"
            )));
        }
        let mb = self.buf(mixes)?;
        let sc_w = self.weight(scale_prefix)?;
        let CudaWeight::F32 { data: sc, .. } = &*sc_w else {
            return Err(EngineError::MissingWeight(format!("{scale_prefix} (f32)")));
        };
        let bs_w = self.weight(base_prefix)?;
        let CudaWeight::F32 { data: bs, .. } = &*bs_w else {
            return Err(EngineError::MissingWeight(format!("{base_prefix} (f32)")));
        };
        let pre = DeviceBuffer::alloc(t * hc)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        let comb = DeviceBuffer::alloc(t * hc * hc)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_mixes(
                    mb.as_ptr(),
                    sc.as_ptr(),
                    bs.as_ptr(),
                    pre.as_mut_ptr(),
                    post.as_mut_ptr(),
                    comb.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    eps,
                    sinkhorn_iters as i32,
                )
            },
            "dsv41_hc_mixes",
        )?;
        Ok((
            self.tensor(vec![t, hc], pre),
            self.tensor(vec![t, hc], post),
            self.tensor(vec![t, hc * hc], comb),
        ))
    }

    fn dsv41_hc_post(
        &self,
        x: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, d) = x.try_dims2("dsv41_hc_post x")?;
        let xb = self.buf(x)?;
        let rb = self.buf(residual)?;
        let pb = self.buf(post)?;
        let cb = self.buf(comb)?;
        let out = DeviceBuffer::alloc(t * hc * d)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_post(
                    xb.as_ptr(),
                    rb.as_ptr(),
                    pb.as_ptr(),
                    cb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                )
            },
            "dsv41_hc_post",
        )?;
        Ok(self.tensor(vec![t, hc * d], out))
    }

    fn dsv41_hc_collapse(
        &self,
        x: &TensorHandle,
        pre: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, hc_d) = x.try_dims2("dsv41_hc_collapse x")?;
        if hc == 0 || !hc_d.is_multiple_of(hc) {
            return Err(EngineError::TensorShape(format!(
                "dsv41_hc_collapse: cols {hc_d} not divisible by hc={hc}"
            )));
        }
        let d = hc_d / hc;
        let xb = self.buf(x)?;
        let pb = self.buf(pre)?;
        let out = DeviceBuffer::alloc(t * d)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_collapse(
                    xb.as_ptr(),
                    pb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                )
            },
            "dsv41_hc_collapse",
        )?;
        Ok(self.tensor(vec![t, d], out))
    }

    fn dsv41_pool_ratio2(
        &self,
        pend_prefix: &str,
        prev_slots: &[i32],
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        odd_rows: &[u32],
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let n_blocks = odd_rows.len();
        if n_blocks != prev_slots.len() {
            return Err(EngineError::InvalidArgument(
                "dsv41_pool_ratio2: prev_slots and odd_rows length mismatch".into(),
            ));
        }
        let pend_layer = self
            .kv
            .read()
            .expect("kv")
            .get(pend_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_pool_ratio2: no pending KV cache for {pend_prefix}"
                ))
            })?;
        let pend_fp16 = match pend_layer.storage {
            KvStorage::F16 => 1i32,
            KvStorage::F32 => 0i32,
            other => {
                return Err(EngineError::Backend(format!(
                    "dsv41_pool_ratio2: {other:?} pending KV not supported on {pend_prefix}"
                )));
            }
        };
        let d_prev = self.host_input_i32(prev_slots)?;
        let d_odd = self.host_input_u32(odd_rows)?;
        let kvb = self.buf(state_kv)?;
        let scb = self.buf(state_score)?;
        let out = DeviceBuffer::alloc(n_blocks * head_dim)?;
        check(
            unsafe {
                ffi::lk_dsv41_pool_ratio2(
                    pend_layer.k.as_ptr() as *const c_void,
                    pend_fp16,
                    d_prev.as_ptr() as *const i32,
                    kvb.as_ptr(),
                    scb.as_ptr(),
                    d_odd.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    n_blocks as i32,
                    head_dim as i32,
                )
            },
            "dsv41_pool_ratio2",
        )?;
        Ok(self.tensor(vec![n_blocks, head_dim], out))
    }

    fn dsv41_pool_and_stage_ratio2(
        &self,
        pend_prefix: &str,
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        head_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        let stage_arc = self
            .dsv41_pending
            .read()
            .expect("dsv41 pending")
            .get(pend_prefix)
            .map(|p| Arc::clone(&p.stage));
        let Some(stage_mtx) = stage_arc else {
            // Fallback to paged pending cache if allocated via legacy `allocate_kv_cache`
            let bs = if ctx.block_size > 0 {
                ctx.block_size
            } else {
                16
            };
            let slot_of = |seq: usize, pos: usize| -> i32 {
                let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
                tbl[pos / bs] * bs as i32 + (pos % bs) as i32
            };
            let mut even_rows: Vec<u32> = Vec::new();
            let mut even_slots: Vec<i32> = Vec::new();
            let mut prev_slots: Vec<i32> = Vec::new();
            let mut odd_rows: Vec<u32> = Vec::new();
            for (ti, &(seq, pos)) in tok_seq_pos.iter().enumerate() {
                if pos.is_multiple_of(2) {
                    even_rows.push(ti as u32);
                    even_slots.push(slot_of(seq, pos));
                } else {
                    prev_slots.push(slot_of(seq, pos - 1));
                    odd_rows.push(ti as u32);
                }
            }
            if !even_rows.is_empty() {
                let ev_kv = self.gather_rows(state_kv, &even_rows)?;
                let ev_sc = self.gather_rows(state_score, &even_rows)?;
                let ev_packed = self.concat_cols(&ev_kv, &ev_sc)?;
                self.kv_write_rows(pend_prefix, &ev_packed, &even_slots)?;
            }
            if odd_rows.is_empty() {
                return Ok(None);
            }
            return self
                .dsv41_pool_ratio2(
                    pend_prefix,
                    &prev_slots,
                    state_kv,
                    state_score,
                    &odd_rows,
                    head_dim,
                )
                .map(Some);
        };

        let mut stage = stage_mtx.lock().expect("dsv41 pending");
        let mut even_rows: Vec<u32> = Vec::new();
        let mut even_slots: Vec<i32> = Vec::new();
        let mut prev_slots: Vec<i32> = Vec::new();
        let mut odd_rows: Vec<u32> = Vec::new();
        let n_seqs = ctx.seq_lens.len();
        for seq in 0..n_seqs {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            if n_new == 0 {
                continue;
            }
            let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
            let rslot = stage.slot_for(seq_id)?;
            for (ti, &(_, pos)) in tok_seq_pos.iter().enumerate().take(qe).skip(qs) {
                if pos.is_multiple_of(2) {
                    if n_new <= IDX_STAGE_ROWS || ti + 1 == qe {
                        even_rows.push(ti as u32);
                        even_slots
                            .push((rslot * IDX_STAGE_ROWS + ((pos / 2) % IDX_STAGE_ROWS)) as i32);
                    }
                } else {
                    odd_rows.push(ti as u32);
                    if ti > qs {
                        // Intra-chunk partner `ti - 1` lives directly in `(state_kv, state_score)`
                        prev_slots.push(-(ti as i32));
                    } else {
                        prev_slots.push(
                            (rslot * IDX_STAGE_ROWS + (((pos - 1) / 2) % IDX_STAGE_ROWS)) as i32,
                        );
                    }
                }
            }
        }
        if !even_rows.is_empty() {
            let ev_kv = self.gather_rows(state_kv, &even_rows)?;
            let ev_sc = self.gather_rows(state_score, &even_rows)?;
            let ev_packed = self.concat_cols(&ev_kv, &ev_sc)?;
            let d_eslots = self.host_input_i32(&even_slots)?;
            let rb = self.buf(&ev_packed)?;
            check(
                unsafe {
                    ffi::lk_kv_write_single(
                        rb.as_ptr(),
                        stage.buf.as_mut_ptr(),
                        d_eslots.as_ptr() as *const i32,
                        even_rows.len() as i32,
                        (2 * head_dim) as i32,
                    )
                },
                "dsv41 pending stage write",
            )?;
        }
        if odd_rows.is_empty() {
            return Ok(None);
        }
        let n_blocks = odd_rows.len();
        let d_prev = self.host_input_i32(&prev_slots)?;
        let d_odd = self.host_input_u32(&odd_rows)?;
        let kvb = self.buf(state_kv)?;
        let scb = self.buf(state_score)?;
        let out = DeviceBuffer::alloc(n_blocks * head_dim)?;
        check(
            unsafe {
                ffi::lk_dsv41_pool_ratio2(
                    stage.buf.as_ptr() as *const c_void,
                    0,
                    d_prev.as_ptr() as *const i32,
                    kvb.as_ptr(),
                    scb.as_ptr(),
                    d_odd.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    n_blocks as i32,
                    head_dim as i32,
                )
            },
            "dsv41_pool_ratio2 ring",
        )?;
        drop(stage);
        Ok(Some(self.tensor(vec![n_blocks, head_dim], out)))
    }

    fn dsv41_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let (t, e) = logits.try_dims2("dsv41_route_topk")?;
        if e == 0 || e > 1024 || k == 0 || k > e {
            return Err(EngineError::InvalidArgument(format!(
                "dsv41_route_topk: invalid dims e={e}, k={k}"
            )));
        }
        let lb = self.buf(logits)?;
        let bias_upload: Option<DeviceBuffer>;
        let bias_ptr = match bias_prefix {
            Some(p) if self.has_weight(p) => match &*self.weight(p)? {
                CudaWeight::F32 { data, .. } => {
                    bias_upload = None;
                    data.as_ptr()
                }
                CudaWeight::HostF32 { data, .. } => {
                    let buf = DeviceBuffer::from_slice(data)?;
                    let ptr = buf.as_ptr();
                    bias_upload = Some(buf);
                    ptr
                }
                _ => {
                    bias_upload = None;
                    std::ptr::null()
                }
            },
            _ => {
                bias_upload = None;
                std::ptr::null()
            }
        };
        let prior = self.route_prior;
        let held_buf: Option<DeviceBuffer>;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let tier = self.expert_tier.lock().expect("tier").clone();
            match tier {
                Some(tier) => {
                    let held = tier.held_experts(layer, e);
                    let hu: Vec<u8> = held.iter().map(|&h| u8::from(h)).collect();
                    let buf = DeviceBuffer::from_bytes(&hu)?;
                    let ptr = buf.as_ptr() as *const u8;
                    held_buf = Some(buf);
                    ptr
                }
                None => {
                    held_buf = None;
                    std::ptr::null()
                }
            }
        } else {
            held_buf = None;
            std::ptr::null()
        };
        let n_out = t * k;
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_dsv41_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    held_ptr,
                    prior,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                )
            },
            "dsv41_route_topk",
        )?;
        let _ = (&bias_upload, &held_buf);
        let mut raw = vec![0u32; 2 * n_out];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    raw.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "dsv41 route d2h",
        )?;
        let ids = raw[..n_out].to_vec();
        let ws: Vec<f32> = raw[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        Ok((ids, ws))
    }

    fn dsv41_sparse_indexer(
        &self,
        iq: &TensorHandle,
        iw: &TensorHandle,
        comp_prefix: &str,
        d_h: usize,
        d_idx: usize,
        n_idx_h: usize,
        ratio: usize,
        top_k: usize,
        pick_blk: bool,
        use_blk: bool,
        cand_bs: usize,
        cand_kb: usize,
        prev_cands: Option<&Dsv41CandBlocks>,
        ctx: &ForwardContext,
    ) -> Result<Option<(Dsv41Selection, Option<Dsv41CandBlocks>)>> {
        if d_idx > 256 || ratio == 0 {
            return Ok(None);
        }
        let (prev_mask_ptr, prev_max_blks) = if use_blk {
            match prev_cands {
                Some(Dsv41CandBlocks::Device { mask, max_blocks }) => {
                    (self.buf(mask)?.as_ptr() as *const u8, *max_blocks as i32)
                }
                _ => return Ok(None),
            }
        } else {
            (std::ptr::null(), 0i32)
        };
        let comp_layer = self
            .kv
            .read()
            .expect("kv")
            .get(comp_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_sparse_indexer: no compressed KV cache for {comp_prefix}"
                ))
            })?;
        let comp_mode = match comp_layer.storage {
            KvStorage::F32 => 0i32,
            KvStorage::F16 => 1i32,
            KvStorage::Dsv41CompFp4 { .. } => 2i32,
            KvStorage::MlaInt8 { .. }
            | KvStorage::MlaFp8 { .. }
            | KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8 => {
                return Ok(None);
            }
        };
        let comp_row_bytes = comp_layer
            .storage
            .row_bytes(comp_layer.num_kv_heads * comp_layer.head_dim)
            as i32;
        let (t, _) = iq.try_dims2("dsv41_sparse_indexer iq")?;
        let n_seqs = ctx.seq_lens.len();
        let mut max_vis_all = 0usize;
        for s in 0..n_seqs {
            if ctx.cu_seqlens_q[s + 1] > ctx.cu_seqlens_q[s] {
                let max_pos = (ctx.seq_lens[s] as usize).saturating_sub(1);
                max_vis_all = max_vis_all.max((max_pos + 1) / ratio);
            }
        }
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.host_input_i32(ctx.block_tables)?;
        let iqb_raw = self.buf(iq)?;
        let iq_rounded_buf = if comp_mode == 2 && d_idx.is_multiple_of(32) {
            let n_elems = t * n_idx_h * d_idx;
            let dst = DeviceBuffer::alloc(n_elems.max(1))?;
            check(
                unsafe {
                    ffi::lk_dsv41_round_mxfp4(
                        iqb_raw.as_ptr(),
                        dst.as_mut_ptr(),
                        (n_elems / 32) as i32,
                    )
                },
                "dsv41_round_mxfp4 iq",
            )?;
            Some(dst)
        } else {
            None
        };
        let iq_ptr = iq_rounded_buf
            .as_ref()
            .map_or(iqb_raw.as_ptr(), |b| b.as_ptr());
        let iwb = self.buf(iw)?;

        let out_max_blks = if pick_blk {
            max_vis_all.div_ceil(cand_bs.max(1)).max(1)
        } else {
            0
        };
        let cand_buf = if pick_blk {
            Some(DeviceBuffer::alloc((t * out_max_blks).div_ceil(4).max(1))?)
        } else {
            None
        };
        let max_sel = top_k.max(1);
        let sel_buf = DeviceBuffer::alloc(t * max_sel)?;
        let nsel_buf = DeviceBuffer::alloc(t.max(1))?;
        let raw_bs = if ctx.block_size > 0 {
            ctx.block_size
        } else {
            comp_layer.block_size * ratio
        };
        let comp_bs = comp_layer.block_size;
        check(
            unsafe {
                ffi::lk_dsv41_indexer_run(
                    iq_ptr,
                    iwb.as_ptr(),
                    comp_layer.k.as_ptr() as *const c_void,
                    comp_mode,
                    comp_row_bytes,
                    d_h as i32,
                    d_idx as i32,
                    n_idx_h as i32,
                    ratio as i32,
                    top_k as i32,
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    n_seqs as i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    raw_bs as i32,
                    comp_bs as i32,
                    t as i32,
                    max_vis_all as i32,
                    i32::from(pick_blk),
                    i32::from(use_blk),
                    cand_bs as i32,
                    cand_kb as i32,
                    prev_mask_ptr,
                    prev_max_blks,
                    cand_buf
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                    out_max_blks as i32,
                    sel_buf.as_mut_ptr() as *mut i32,
                    nsel_buf.as_mut_ptr() as *mut i32,
                )
            },
            "dsv41_indexer_run",
        )?;
        let sel = Dsv41Selection::Device {
            slots: self.tensor_unrecorded(vec![t, max_sel], sel_buf),
            counts: self.tensor_unrecorded(vec![t], nsel_buf),
            max_sel: top_k,
        };
        let new_cands = cand_buf.map(|b| Dsv41CandBlocks::Device {
            mask: self.tensor_unrecorded(vec![t, out_max_blks], b),
            max_blocks: out_max_blks,
        });
        Ok(Some((sel, new_cands)))
    }

    fn dsv41_attn_output_a_prefixed(
        &self,
        attn: &TensorHandle,
        weight_prefix: &str,
        g_cnt: usize,
        d_g: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (t, cols) = attn.try_dims2("dsv41_attn_output_a")?;
        if g_cnt == 0 || cols != g_cnt * d_g {
            return Err(EngineError::TensorShape(format!(
                "dsv41_attn_output_a: expected cols={}, got {cols}",
                g_cnt * d_g
            )));
        }
        let ab = self.buf(attn)?;
        let mut weights = Vec::with_capacity(g_cnt);
        for gi in 0..g_cnt {
            let w = self.weight(&format!("{weight_prefix}.g{gi}"))?;
            weights.push(self.upload(&w)?);
        }
        let r_o = weights[0].rows();
        if t == 1 {
            let out = DeviceBuffer::alloc(g_cnt * r_o)?;
            for (gi, w) in weights.iter().enumerate() {
                self.matmul_ptr_into(
                    unsafe { ab.as_ptr().add(gi * d_g) },
                    1,
                    d_g,
                    w,
                    r_o,
                    unsafe { out.as_mut_ptr().add(gi * r_o) },
                    profile,
                )?;
            }
            return Ok(self.tensor(vec![1, g_cnt * r_o], out));
        }
        let perm_in = DeviceBuffer::alloc(t * g_cnt * d_g)?;
        check(
            unsafe {
                ffi::lk_dsv41_permute_groups_in(
                    ab.as_ptr(),
                    perm_in.as_mut_ptr(),
                    t as i32,
                    g_cnt as i32,
                    d_g as i32,
                )
            },
            "dsv41_permute_groups_in",
        )?;
        let perm_out = DeviceBuffer::alloc(t * g_cnt * r_o)?;
        for (gi, w) in weights.iter().enumerate() {
            self.matmul_ptr_into(
                unsafe { perm_in.as_ptr().add(gi * t * d_g) },
                t,
                d_g,
                w,
                r_o,
                unsafe { perm_out.as_mut_ptr().add(gi * t * r_o) },
                profile,
            )?;
        }
        let out = DeviceBuffer::alloc(t * g_cnt * r_o)?;
        check(
            unsafe {
                ffi::lk_dsv41_permute_groups_out(
                    perm_out.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    g_cnt as i32,
                    r_o as i32,
                )
            },
            "dsv41_permute_groups_out",
        )?;
        Ok(self.tensor(vec![t, g_cnt * r_o], out))
    }

    fn dsv41_single_kv_attention_sel(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&Dsv41Selection>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        match comp_selected {
            Some(Dsv41Selection::Device {
                slots,
                counts,
                max_sel,
            }) => self.dsv41_single_kv_attention_impl(
                q,
                k_raw,
                raw_layer_prefix,
                sinks_prefix,
                window,
                comp_prefix,
                None,
                Some((slots, counts, *max_sel)),
                ctx,
            ),
            Some(Dsv41Selection::Host(lists)) => self.dsv41_single_kv_attention_impl(
                q,
                k_raw,
                raw_layer_prefix,
                sinks_prefix,
                window,
                comp_prefix,
                Some(lists.as_slice()),
                None,
                ctx,
            ),
            None => self.dsv41_single_kv_attention_impl(
                q,
                k_raw,
                raw_layer_prefix,
                sinks_prefix,
                window,
                comp_prefix,
                None,
                None,
                ctx,
            ),
        }
    }

    fn dsv41_single_kv_attention(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&[Vec<i32>]>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        self.dsv41_single_kv_attention_impl(
            q,
            k_raw,
            raw_layer_prefix,
            sinks_prefix,
            window,
            comp_prefix,
            comp_selected,
            None,
            ctx,
        )
    }

    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()> {
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("kv_write_rows: no KV cache for {layer_prefix}"))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "kv_write_rows: SWA ring KV not supported for {layer_prefix}"
            )));
        }
        let (n, cols) = rows.try_dims2("kv_write_rows")?;
        if cols != layer.head_dim * layer.num_kv_heads || n != slots.len() {
            return Err(EngineError::TensorShape(format!(
                "kv_write_rows: {n}x{cols} rows for {} slots of {}",
                slots.len(),
                layer.head_dim * layer.num_kv_heads
            )));
        }
        let d_slots = self.host_input_i32(slots)?;
        if self.graph.mode() == graph::Mode::Replaying {
            return Ok(());
        }
        let rb = self.buf(rows)?;
        match layer.storage {
            KvStorage::F32 => check(
                unsafe {
                    ffi::lk_kv_write_single(
                        rb.as_ptr(),
                        layer.k.as_mut_ptr(),
                        d_slots.as_ptr() as *const i32,
                        n as i32,
                        cols as i32,
                    )
                },
                "kv_write_rows",
            ),
            KvStorage::F16 => check(
                unsafe {
                    ffi::lk_kv_write_single_f16(
                        rb.as_ptr(),
                        layer.k.as_mut_ptr() as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n as i32,
                        cols as i32,
                    )
                },
                "kv_write_rows f16",
            ),
            KvStorage::Dsv41Mxfp8 => check(
                unsafe {
                    ffi::lk_dsv41_kv_write_mxfp8(
                        rb.as_ptr(),
                        layer.k.as_mut_ptr() as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n as i32,
                        cols as i32,
                        layer.storage.row_bytes(cols) as i32,
                    )
                },
                "kv_write_rows dsv41_mxfp8",
            ),
            KvStorage::Dsv41CompFp4 { d_h, d_idx } => check(
                unsafe {
                    ffi::lk_dsv41_kv_write_comp_fp4(
                        rb.as_ptr(),
                        layer.k.as_mut_ptr() as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n as i32,
                        d_h as i32,
                        d_idx as i32,
                        layer.storage.row_bytes(cols) as i32,
                    )
                },
                "kv_write_rows dsv41_comp_fp4",
            ),
            other => Err(EngineError::Backend(format!(
                "kv_write_rows: {layer_prefix} has unsupported {other:?} storage"
            ))),
        }
    }

    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle> {
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("kv_read_rows: no KV cache for {layer_prefix}"))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "kv_read_rows: SWA ring KV not supported for {layer_prefix}"
            )));
        }
        let cols = layer.head_dim * layer.num_kv_heads;
        let d_slots = self.host_input_i32(slots)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(slots.len() * cols)?;
        match layer.storage {
            KvStorage::F32 => check(
                unsafe {
                    ffi::lk_gather_rows(
                        layer.k.as_ptr(),
                        d_slots.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        slots.len() as i32,
                        cols as i32,
                    )
                },
                "kv_read_rows",
            )?,
            KvStorage::F16 => check(
                unsafe {
                    ffi::lk_gather_rows_f16_to_f32(
                        layer.k.as_ptr() as *const c_void,
                        d_slots.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        slots.len() as i32,
                        cols as i32,
                    )
                },
                "kv_read_rows f16",
            )?,
            KvStorage::Dsv41Mxfp8 => check(
                unsafe {
                    ffi::lk_dsv41_kv_read_mxfp8(
                        layer.k.as_ptr() as *const c_void,
                        d_slots.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        slots.len() as i32,
                        cols as i32,
                        layer.storage.row_bytes(cols) as i32,
                    )
                },
                "kv_read_rows dsv41_mxfp8",
            )?,
            KvStorage::Dsv41CompFp4 { d_h, d_idx } => check(
                unsafe {
                    ffi::lk_dsv41_kv_read_comp_fp4(
                        layer.k.as_ptr() as *const c_void,
                        d_slots.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        slots.len() as i32,
                        d_h as i32,
                        d_idx as i32,
                        layer.storage.row_bytes(cols) as i32,
                    )
                },
                "kv_read_rows dsv41_comp_fp4",
            )?,
            other => {
                return Err(EngineError::Backend(format!(
                    "kv_read_rows: {layer_prefix} has unsupported {other:?} storage"
                )));
            }
        }
        Ok(self.tensor(vec![slots.len(), cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_block(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let generic = |s: &Self| {
            engine_core::mla_block_generic(
                s,
                q,
                k,
                layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                ctx,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
                sinks_prefix,
                window,
                selected,
            )
        };
        // the fused path needs the whole 3-D projections on the device
        let (Some(wk), Some(wv)) = self.weights_pair_opt(wk_b_prefix, wv_b_prefix) else {
            return generic(self);
        };
        let (t, q_cols) = (q.shape()[0], q.shape()[1]);
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        if heads == 0 || wk.cols() != nope || wv.cols() != kv_lora || wv.rows() != heads * value_mla
        {
            return generic(self);
        }
        // Direct Q8_0 MLA absorb & vproj: zero F32 dequant scratch and 4x less VRAM traffic!
        if let (
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wk_data,
                ..
            },
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wv_data,
                ..
            },
        ) = (&*wk, &*wv)
        {
            if nope.is_multiple_of(32) && kv_lora.is_multiple_of(32) {
                if self.graph.mode() == graph::Mode::Replaying {
                    // Refresh `mla_attention_inner`'s host_input sites without launching kernels.
                    let _ = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    return self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("mla_block replay".into()));
                }
                let qb = self.buf(q)?;
                // Direct FP16 absorb into `g_mla_q_fp16` and direct FP16 attn output
                // into `g_mla_attn_fp16` when TC FlashMLA-Prefill will run:
                // skips both 144-288 MiB FP32 scratch allocations AND `k_f32_to_fp16`!
                let can_direct_fp16 = t >= 9
                    && kv_lora == 512
                    && rope == 64
                    && heads.is_multiple_of(16)
                    && self
                        .kv
                        .read()
                        .expect("kv")
                        .get(layer_prefix)
                        .is_some_and(|l| {
                            matches!(
                                l.storage,
                                KvStorage::MlaInt8 { .. }
                                    | KvStorage::MlaFp8 { .. }
                                    | KvStorage::F16
                            )
                        })
                    && {
                        let max_kv_est = if let Some(lists) = selected.filter(|l| !l.is_empty()) {
                            lists.iter().map(Vec::len).max().unwrap_or(0) as i32
                        } else if let Some(p) = self
                            .pending_mla_sel
                            .lock()
                            .expect("pending_mla_sel")
                            .get(layer_prefix)
                            .filter(|p| p.sel.n_rows == t && p.sel.max_sel > 0)
                        {
                            p.sel.max_sel as i32
                        } else {
                            let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
                            if window > 0 && m > window as i32 {
                                m = window as i32;
                            }
                            m
                        };
                        max_kv_est >= 32
                    };
                let used_direct_fp16 = can_direct_fp16
                    && unsafe {
                        ffi::lk_mla_absorb_q8_to_fp16(
                            qb.as_ptr(),
                            wk_data.as_ptr() as *const u8,
                            t as i32,
                            heads as i32,
                            nope as i32,
                            kv_lora as i32,
                            rope as i32,
                        ) == 0
                    };
                let out = DeviceBuffer::alloc(t * heads * value_mla)?;
                if used_direct_fp16 && std::env::var_os("LK_NO_MLA_FP16_ATTN").is_none() {
                    let _ = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        true,
                    )?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                std::ptr::null(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8_fp16",
                    )?;
                } else if used_direct_fp16 {
                    let attn = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    let ab = self.buf(&attn)?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                ab.as_ptr(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8",
                    )?;
                } else {
                    let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
                    check(
                        unsafe {
                            ffi::lk_mla_absorb_q8(
                                qb.as_ptr(),
                                wk_data.as_ptr() as *const u8,
                                absorbed.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                nope as i32,
                                kv_lora as i32,
                                rope as i32,
                            )
                        },
                        "mla_absorb_q8",
                    )?;
                    let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
                    let attn = self.mla_attention_inner(
                        Some(&qt),
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    drop(qt);
                    let ab = self.buf(&attn)?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                ab.as_ptr(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8",
                    )?;
                }
                return Ok(self.tensor(vec![t, heads * value_mla], out));
            }
        }
        if self.graph.mode() == graph::Mode::Replaying {
            let _ = self.mla_attention_inner(
                None,
                t,
                heads,
                k,
                layer_prefix,
                ctx,
                kv_lora,
                scale_dim,
                sinks_prefix,
                window,
                selected,
                false,
                false,
            )?;
            return self
                .replaying()
                .ok_or_else(|| EngineError::Backend("mla_block f32 replay".into()));
        }
        // packed projections are dequantized into a scratch once per call
        let mut keep = Vec::new();
        let f32 = |w: &Arc<CudaWeight>, keep: &mut Vec<DeviceBuffer>| -> Result<*const f32> {
            match &**w {
                CudaWeight::F32 { data, .. } => Ok(data.as_ptr()),
                CudaWeight::Packed {
                    dtype,
                    data,
                    rows,
                    cols,
                    ..
                } => {
                    let scratch = DeviceBuffer::alloc(rows * cols)?;
                    let r = match dtype {
                        QuantType::Nvfp4 => unsafe {
                            ffi::lk_dequant_nvfp4(
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        other if crate::gguf_dtype_id(*other) >= 0 => unsafe {
                            ffi::lk_cuda_dequant_rows(
                                crate::gguf_dtype_id(*dtype),
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        _ => {
                            return Err(EngineError::Backend(format!(
                            "mla_block: {dtype:?} projections are not dequantizable on the device"
                        )))
                        }
                    };
                    check(r, "mla_block dequant")?;
                    let p = scratch.as_ptr();
                    keep.push(scratch);
                    Ok(p)
                }
                _ => Err(EngineError::Backend(
                    "mla_block: unsupported projection storage".into(),
                )),
            }
        };
        let wkd = f32(&wk, &mut keep)?;
        let wvd = f32(&wv, &mut keep)?;
        let qb = self.buf(q)?;
        let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
        // one block per (head, token): fine for decode; prefill tiles 16
        // tokens per block so each weight row is read once per tile
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_absorb_tiled(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_absorb(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        };
        check(r, "mla_absorb")?;
        let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
        let attn = self.mla_attention_inner(
            Some(&qt),
            t,
            heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            false,
            false,
        )?;
        let ab = self.buf(&attn)?;
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_vproj_tiled(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_vproj(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        };
        check(r, "mla_vproj")?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }

    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (m, hidden) = input.try_dims2("moe_blob")?;
        let k = topk_ids.len() / m.max(1);
        if k == 0 || topk_weights.len() != topk_ids.len() {
            return Err(EngineError::InvalidArgument(
                "moe_blob: topk ids/weights do not match input".into(),
            ));
        }
        let n_expert = topk_ids
            .iter()
            .copied()
            .max()
            .map(|e| e as usize + 1)
            .unwrap_or(0);
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        for t in 0..m {
            for j in 0..k {
                by_expert[topk_ids[t * k + j] as usize].push((t, topk_weights[t * k + j]));
            }
        }
        let x = Arc::new(self.buf(input)?);
        let tier = if prefix.starts_with("blk.") {
            self.expert_tier.lock().expect("tier").clone()
        } else {
            None
        };
        if let Some(tier) = tier {
            if self.is_nvfp4_blob_layer(prefix) {
                return self.moe_blob_tier(&x, &by_expert, prefix, m, hidden, limit, &tier);
            }
            return self
                .moe_blob_tier_generic(&x, &by_expert, prefix, m, hidden, limit, &tier, profile);
        }
        if prefix.starts_with("blk.")
            && self.host_locked.load(std::sync::atomic::Ordering::Relaxed)
            && self.has_weight(&format!("{prefix}.0.blob"))
        {
            return self.moe_blob_zero_copy(&x, &by_expert, prefix, m, hidden, limit);
        }
        let out = DeviceBuffer::zeroed(m * hidden)?;
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let n = members.len();
            let scales = self.weight(&format!("{ep}.scales"))?;
            let sc = read_expert_scales(&scales)?;
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let wts: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let d_w = self.host_input_f32(&wts)?;
            let d_t = self.host_input_i32(&tidx)?;
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            // the rows routed to this expert, gathered on the device
            let d_rows = self.host_input_u32(&rows)?;
            let xe = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_gather_rows(
                        x.as_ptr(),
                        d_rows.as_ptr() as *const i32,
                        xe.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob gather",
            )?;
            let wg_meta = self.weight(&format!("{ep}.gate"))?;
            let wu_meta = self.weight(&format!("{ep}.up"))?;
            let wd_meta = self.weight(&format!("{ep}.down"))?;
            let (g_dt, _) = weight_dtype_and_bytes(&wg_meta);
            let (u_dt, _) = weight_dtype_and_bytes(&wu_meta);
            let (d_dt, _) = weight_dtype_and_bytes(&wd_meta);
            if let (
                QuantType::StqPair1(gu_n),
                QuantType::StqPair1(up_n),
                QuantType::StqPair1(d_n),
            ) = (g_dt, u_dt, d_dt)
            {
                let blob = self.upload(&self.weight(&format!("{ep}.blob"))?)?;
                let bptr = match &*blob {
                    CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                    _ => unreachable!(),
                };
                let ff = wg_meta.rows();
                let db = self.eval_stq_pair1_expert_device(
                    &xe, n, hidden, ff, limit, bptr, gu_n, up_n, d_n,
                )?;
                let weighted = DeviceBuffer::alloc(n * hidden)?;
                check(
                    unsafe {
                        ffi::lk_mul_rows(
                            db.as_ptr(),
                            d_w.as_ptr(),
                            weighted.as_mut_ptr(),
                            n as i32,
                            hidden as i32,
                        )
                    },
                    "moe_blob stq weights",
                )?;
                check(
                    unsafe {
                        ffi::lk_scatter_add(
                            weighted.as_ptr(),
                            out.as_mut_ptr(),
                            d_t.as_ptr() as *const i32,
                            n as i32,
                            hidden as i32,
                        )
                    },
                    "moe_blob stq scatter",
                )?;
                continue;
            }
            if self.has_weight(&format!("{ep}.blob")) && g_dt == QuantType::Nvfp4 && n <= 16 {
                let d_sc = self.host_input_f32(&sc)?;
                // one upload of [gate | up | down], one kernel per 4 rows
                let blob = self.upload(&self.weight(&format!("{ep}.blob"))?)?;
                let bptr = match &*blob {
                    CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                    _ => unreachable!(),
                };
                let ff = self.weight(&format!("{ep}.gate"))?.rows() as i32;
                for c in (0..n).step_by(4) {
                    let mc = (n - c).min(4);
                    check(
                        unsafe {
                            ffi::lk_expert_nvfp4(
                                xe.as_ptr().add(c * hidden),
                                bptr,
                                d_sc.as_ptr(),
                                (d_t.as_ptr() as *const i32).add(c),
                                d_w.as_ptr().add(c),
                                out.as_mut_ptr(),
                                mc as i32,
                                hidden as i32,
                                ff,
                                limit,
                            )
                        },
                        "moe_blob expert",
                    )?;
                }
                continue;
            }
            let (wg, wu, wd) = (
                self.upload(&self.weight(&format!("{ep}.gate"))?)?,
                self.upload(&self.weight(&format!("{ep}.up"))?)?,
                self.upload(&self.weight(&format!("{ep}.down"))?)?,
            );
            let ff = wg.rows();
            let xe = Arc::new(xe);
            let g = self.matmul(&xe, n, hidden, &wg, ff, profile)?;
            let u = self.matmul(&xe, n, hidden, &wu, ff, profile)?;
            let g = if sc[0] != 1.0 {
                self.scale(&g, sc[0])?
            } else {
                g
            };
            let u = if sc[1] != 1.0 {
                self.scale(&u, sc[1])?
            } else {
                u
            };
            let act = self.silu_mul_clamped(&g, &u, limit)?;
            let act = Arc::new(self.buf(&act)?);
            let d = self.matmul(&act, n, ff, &wd, hidden, profile)?;
            let d = if sc[2] != 1.0 {
                self.scale(&d, sc[2])?
            } else {
                d
            };
            let db = self.buf(&d)?;
            let weighted = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_mul_rows(
                        db.as_ptr(),
                        d_w.as_ptr(),
                        weighted.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob weights",
            )?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        weighted.as_ptr(),
                        out.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob scatter",
            )?;
        }
        Ok(self.tensor(vec![m, hidden], out))
    }

    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.graph.mode() == graph::Mode::Replaying {
            // the fused MoE routes on the device; the host copy is unused
            return Ok((vec![], vec![]));
        }
        let _ = router_logits.try_dims2("router")?;
        // wider batches: route through the CPU implementation
        let x = self.get_floats(router_logits)?;
        let (_, e) = router_logits.try_dims2("router")?;
        let cpu = backend_cpu::CpuBackend::default();
        let t = TensorHandle::matrix(x.len() / e, e, Arc::new(x));
        cpu.topk_softmax(&t, k, normalize)
    }

    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (m, hidden) = input.try_dims2("moe")?;
        let kk = topk_ids.len() / m.max(1);
        if m == 1 && experts_packed(self, &format!("{prefix}.0.gate_proj")) {
            return moe_decode(
                self,
                input,
                prefix,
                &topk_ids[..kk],
                &topk_weights[..kk],
                hidden,
            );
        }
        let mut by_expert: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for t in 0..m {
            for j in 0..kk {
                by_expert
                    .entry(topk_ids[t * kk + j] as usize)
                    .or_default()
                    .push((t, topk_weights[t * kk + j]));
            }
        }
        // contributions are accumulated on the device; host-resident experts
        // are uploaded one at a time by `linear`
        let acc = DeviceBuffer::zeroed(m * hidden)?;
        for (e, members) in by_expert {
            if members.is_empty() {
                continue;
            }
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            let xe = self.gather_rows(input, &rows)?;
            let gate = self.linear(&xe, &format!("{prefix}.{e}.gate_proj"), profile)?;
            let up = self.linear(&xe, &format!("{prefix}.{e}.up_proj"), profile)?;
            let act = self.silu_mul(&gate, &up)?;
            let down = self.linear(&act, &format!("{prefix}.{e}.down_proj"), profile)?;
            let scales: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let scale_t = self.tensor(vec![members.len()], DeviceBuffer::from_slice(&scales)?);
            let weighted = self.mul_rows(&down, &scale_t)?;
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let d_t = DeviceBuffer::from_slice_bytemuck(&tidx)?;
            let wb = self.buf(&weighted)?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        wb.as_ptr(),
                        acc.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        members.len() as i32,
                        hidden as i32,
                    )
                },
                "scatter_add",
            )?;
        }
        Ok(self.tensor(vec![m, hidden], acc))
    }

    fn moe_routed(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.fused_moe(input, router_logits, prefix, k, normalize, None, profile)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_with_shared(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared_prefix: &str,
        shared_gate_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let shared = SharedExpert {
            prefix: shared_prefix.to_string(),
            gate_prefix: shared_gate_prefix.to_string(),
        };
        self.fused_moe(
            input,
            router_logits,
            prefix,
            k,
            normalize,
            Some(&shared),
            profile,
        )
    }

    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>> {
        let (rows, cols) = logits.try_dims2("argmax")?;
        let b = self.buf(logits)?;
        let keys = DeviceBuffer::zeroed_u64(rows)?;
        check(
            unsafe {
                ffi::lk_cuda_sample(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    0,
                    1.0,
                    0,
                    keys.as_mut_ptr() as *mut u64,
                )
            },
            "argmax",
        )?;
        Ok(keys
            .to_vec_u64(rows)?
            .iter()
            .map(|k| !(*k as u32))
            .collect())
    }

    fn stack_rows(&self, tensors: &[&TensorHandle]) -> Result<TensorHandle> {
        if tensors.is_empty() {
            return Err(EngineError::InvalidArgument("stack_rows: empty".into()));
        }
        if tensors.len() == 1 {
            return Ok(tensors[0].clone());
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (_, cols) = tensors[0].try_dims2("stack_rows")?;
        let mut total_rows = 0usize;
        for t in tensors {
            let (r, c) = t.try_dims2("stack_rows")?;
            if c != cols {
                return Err(EngineError::InvalidArgument(format!(
                    "stack_rows: col mismatch {c} vs {cols}"
                )));
            }
            total_rows += r;
        }
        let out = DeviceBuffer::alloc(total_rows * cols)?;
        let mut off = 0usize;
        for t in tensors {
            let b = self.buf(t)?;
            let n = b.len;
            check(
                unsafe { ffi::lk_copy_f32(b.as_ptr(), out.as_mut_ptr().add(off), n) },
                "stack_rows copy",
            )?;
            off += n;
        }
        Ok(self.tensor(vec![total_rows, cols], out))
    }

    fn argmax_linear_device(
        &self,
        input: &TensorHandle,
        prefix: &str,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<TensorHandle>> {
        let (m, k) = input.try_dims2("argmax_linear_device")?;
        if !(1..=32).contains(&m)
            || !k.is_multiple_of(64)
            || k > 8192
            || std::env::var_os("LK_NO_SCREEN_HEAD").is_some()
        {
            return Ok(None);
        }
        let Ok(w) = self.weight(prefix) else {
            return Ok(None);
        };
        let CudaWeight::Packed {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data: w_q8,
        } = &*w
        else {
            return Ok(None);
        };
        if *cols != k || *rows < 32768 {
            return Ok(None);
        }
        let screen_opt = {
            let mut map = self.q8_screens.lock().expect("q8_screens");
            if let Some(Some(cached)) = map.get(prefix) {
                Some(Arc::clone(cached))
            } else if self.graph.mode() == graph::Mode::Capturing {
                None
            } else {
                let nb64 = k / 64;
                let codes_u32 = rows * nb64 * 4;
                let scales_f32 = (rows * nb64).div_ceil(2);
                let need_bytes = (codes_u32 + scales_f32) * 4;
                let mut free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                if free < need_bytes + (64 << 20) && self.graph.mode() == graph::Mode::Idle {
                    pool_drain_idle();
                    free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                }
                let built = if free >= need_bytes + (64 << 20) {
                    match (
                        DeviceBuffer::alloc_exact_bytes(codes_u32 * 4),
                        DeviceBuffer::alloc_exact_bytes(scales_f32 * 4),
                    ) {
                        (Ok(codes), Ok(scales)) => {
                            let rc = unsafe {
                                ffi::lk_build_q8_screen2(
                                    w_q8.as_ptr() as *const u8,
                                    codes.as_mut_ptr() as *mut u32,
                                    scales.as_mut_ptr() as *mut c_void,
                                    *rows as i32,
                                    k as i32,
                                )
                            };
                            if rc == 0 {
                                Some(Arc::new(Q8Screen2 {
                                    rows: *rows,
                                    cols: k,
                                    codes,
                                    scales,
                                }))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(ref sc) = built {
                    map.insert(prefix.to_string(), Some(Arc::clone(sc)));
                }
                built
            }
        };
        let Some(sc) = screen_opt else {
            return Ok(None);
        };
        if sc.rows != *rows || sc.cols != k {
            return Ok(None);
        }
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let xb = self.buf(input)?;
        let keys = DeviceBuffer::zeroed_u64(m)?;
        check(
            unsafe {
                ffi::lk_q8_screen2_argmax(
                    xb.as_ptr(),
                    w_q8.as_ptr() as *const u8,
                    sc.codes.as_ptr() as *const u32,
                    sc.scales.as_ptr() as *const c_void,
                    m as i32,
                    k as i32,
                    *rows as i32,
                    keys.as_mut_ptr() as *mut u64,
                )
            },
            "q8_screen2_argmax",
        )?;
        Ok(Some(self.tensor(vec![m, 2], keys)))
    }

    fn read_argmax_keys(&self, keys: &TensorHandle) -> Result<Vec<u32>> {
        let (m, _) = keys.try_dims2("read_argmax_keys")?;
        let kb = self.buf(keys)?;
        Ok(kb
            .to_vec_u64(m)?
            .iter()
            .map(|k| {
                let id = !(*k as u32);
                if id == u32::MAX {
                    eprintln!(
                        "warning: argmax_linear produced all-NaN logits; clamping token id to 0"
                    );
                    0
                } else {
                    id
                }
            })
            .collect())
    }

    fn argmax_linear(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<u32>> {
        if let Some(keys) = self.argmax_linear_device(input, prefix, profile)? {
            return self.read_argmax_keys(&keys);
        }
        let logits = self.linear(input, prefix, profile)?;
        self.argmax(&logits)
    }

    fn sample_linear_screened(
        &self,
        input: &TensorHandle,
        prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<(Vec<u32>, Vec<engine_core::DraftSparseDist>)> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let (m, _) = input.try_dims2("sample_linear_screened")?;
        if m == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if let Some((d_keys, d_packed)) =
            self.screen2_sample_device(input, prefix, params, seeds)?
        {
            let packed_u32 = m * (2 + 2 * MAX_SUPP);
            flush_pending_cpu_moe();
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(m * 2 + packed_u32)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_keys.as_ptr() as *const c_void,
                        m * 8,
                    )
                },
                "screen2 sample keys d2h",
            )?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(m * 2) as *mut c_void,
                        d_packed.as_ptr() as *const c_void,
                        packed_u32 * 4,
                    )
                },
                "screen2 sample packed d2h",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "screen2 sample sync",
            )?;
            return Ok(Self::unpack_screen2_q(
                &host[..m * 2],
                &host[m * 2..m * 2 + packed_u32],
                m,
            ));
        }
        // Fallback: full linear + host sparse-Q construction
        let logits = self.linear(input, prefix, profile)?;
        let (rows, cols) = logits.try_dims2("sample_linear_screened fallback")?;
        let flat = self.get_floats(&logits)?;
        let all_ids: Vec<u32> = (0..cols as u32).collect();
        let mut out_ids = Vec::with_capacity(rows);
        let mut out_dists = Vec::with_capacity(rows);
        for r in 0..rows {
            let (tok, dist) = backend_cpu::sampling::sample_draft_q_from_candidates(
                &all_ids,
                &flat[r * cols..(r + 1) * cols],
                &params[r],
                seeds[r],
                MAX_SUPP,
            );
            out_ids.push(tok);
            out_dists.push(dist);
        }
        Ok((out_ids, out_dists))
    }

    fn dfly_conf_and_sample(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<engine_core::DraftSparseDist>)>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, _) = corrected.try_dims2("dfly_conf_and_sample")?;
        if m == 0 {
            return Ok(Some((Vec::new(), Vec::new(), Vec::new())));
        }
        let Some((d_keys, d_packed)) =
            self.screen2_sample_device(corrected, head_prefix, params, seeds)?
        else {
            return Ok(None);
        };
        let clog = self.linear(corrected, conf_proj_prefix, profile)?;
        let clog = self.add_bias(&clog, conf_bias_prefix)?;
        let clog_buf = self.buf(&clog)?;
        let packed_u32 = m * (2 + 2 * MAX_SUPP);
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let total_u32 = m + m * 2 + packed_u32;
        let host = pinned.as_u32_slice_mut(total_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog_buf.as_ptr() as *const c_void,
                    m * 4,
                )
            },
            "dfly conf+sample clog d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m) as *mut c_void,
                    d_keys.as_ptr() as *const c_void,
                    m * 8,
                )
            },
            "dfly conf+sample keys d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m + m * 2) as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly conf+sample packed d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly conf+sample sync",
        )?;
        let mut probs = Vec::with_capacity(m);
        for &bits in &host[..m] {
            let v = f32::from_bits(bits);
            probs.push(1.0 / (1.0 + (-v).exp()));
        }
        let (ids, dists) =
            Self::unpack_screen2_q(&host[m..m + m * 2], &host[m + m * 2..total_u32], m);
        Ok(Some((probs, ids, dists)))
    }

    fn dfly_conf_and_argmax(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, _) = corrected.try_dims2("dfly_conf_and_argmax")?;
        if m == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let Some(keys_handle) = self.argmax_linear_device(corrected, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog = self.linear(corrected, conf_proj_prefix, profile)?;
        let clog = self.add_bias(&clog, conf_bias_prefix)?;
        let clog_buf = self.buf(&clog)?;
        let keys_buf = self.buf(&keys_handle)?;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = m + m * 2;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog_buf.as_ptr() as *const c_void,
                    m * 4,
                )
            },
            "dfly conf d2h async",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m) as *mut c_void,
                    keys_buf.as_ptr() as *const c_void,
                    m * 8,
                )
            },
            "dfly keys d2h async",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly conf+argmax sync",
        )?;
        let mut probs = Vec::with_capacity(m);
        let mut ids = Vec::with_capacity(m);
        for i in 0..m {
            let v = f32::from_bits(host[i]);
            probs.push(1.0 / (1.0 + (-v).exp()));
            let lo = host[m + i * 2] as u64;
            let hi = host[m + i * 2 + 1] as u64;
            let key = lo | (hi << 32);
            ids.push(!(key as u32));
        }
        Ok(Some((probs, ids)))
    }

    fn dfly_graph_begin(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        enabled: bool,
    ) -> Result<TensorHandle> {
        let (h, _) = self.dfly_graph_begin_sparse(tag, n_tokens, target_hidden, &[], enabled)?;
        Ok(h)
    }

    fn dfly_graph_begin_sparse(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        target_selections_device: &[Vec<Option<(engine_core::SparseSelectionDevice, usize)>>],
        enabled: bool,
    ) -> Result<(
        TensorHandle,
        Option<Vec<Vec<Option<(engine_core::SparseSelectionDevice, usize)>>>>,
    )> {
        if !enabled
            || self.options.disable_graphs
            || std::env::var_os("LK_NO_DFLY_GRAPH").is_some()
            || self.graph.mode() != graph::Mode::Idle
        {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let (bsz, hidden) = target_hidden.try_dims2("dfly_graph_begin target_hidden")?;
        let need = bsz * hidden;
        if need == 0 {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let already_known = self.graph.has_key(graph::DFLY_GRAPH_OWNER, tag, n_tokens);
        if !already_known {
            // Single-entry eviction before VRAM check so stale graph scratch is reclaimed first.
            self.evict_dfly_graphs();
            let (mut free, mut _total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(self.options.device, &mut free, &mut _total);
            }
            const MIN_DFLY_GRAPH_FREE_BYTES: usize = 512 << 20;
            if free < MIN_DFLY_GRAPH_FREE_BYTES {
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                return Ok((target_hidden.clone(), None));
            }
        }
        let src = self.buf(target_hidden)?;
        let (slot_hidden, fixed_sparse) = {
            let mut slots = self.dfly_graph_inputs.lock().expect("dfly_graph_inputs");
            slots.retain(|&k, _| k == (tag, n_tokens));
            let entry = if let Some(s) = slots.get_mut(&(tag, n_tokens)) {
                if s.hidden_buf.len != need {
                    s.hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    s.sparse_layers.clear();
                    bump_pool_drain_epoch();
                }
                s
            } else {
                let hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                slots.insert(
                    (tag, n_tokens),
                    DflyGraphSlot {
                        hidden_buf,
                        sparse_layers: Vec::new(),
                    },
                );
                slots.get_mut(&(tag, n_tokens)).unwrap()
            };
            check(
                unsafe { ffi::lk_copy_f32(src.as_ptr(), entry.hidden_buf.as_mut_ptr(), need) },
                "dfly_graph_begin copy hidden",
            )?;
            let fixed = if target_selections_device.is_empty() {
                None
            } else {
                if entry.sparse_layers.len() != target_selections_device.len() {
                    entry
                        .sparse_layers
                        .resize_with(target_selections_device.len(), || None);
                }
                let mut out_layers = Vec::with_capacity(target_selections_device.len());
                for (li, layer) in target_selections_device.iter().enumerate() {
                    let all_some =
                        layer.len() >= bsz && layer.iter().take(bsz).all(Option::is_some);
                    if all_some {
                        let max_sel = layer[0].as_ref().unwrap().0.max_sel;
                        let need_new = entry.sparse_layers[li]
                            .as_ref()
                            .is_none_or(|c| c.n_rows != bsz || c.max_sel != max_sel);
                        if need_new {
                            let d_sel = DeviceBuffer::alloc_exact_bytes(bsz * max_sel * 4)?;
                            let d_nsel = DeviceBuffer::alloc_exact_bytes(bsz * 4)?;
                            entry.sparse_layers[li] = Some(Arc::new(CudaSparseSel {
                                d_sel,
                                d_nsel,
                                max_sel,
                                n_rows: bsz,
                            }));
                            bump_pool_drain_epoch();
                        }
                        let dst = entry.sparse_layers[li].as_ref().unwrap();
                        for (b, item) in layer.iter().take(bsz).enumerate() {
                            let (handle, row_idx) = item.as_ref().unwrap();
                            let src_sel =
                                handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                                    EngineError::Backend(
                                        "dfly_graph_begin_sparse: invalid SparseSelectionDevice"
                                            .into(),
                                    )
                                })?;
                            if *row_idx >= src_sel.n_rows || src_sel.max_sel != max_sel {
                                return Err(EngineError::Backend(format!(
                                    "dfly_graph_begin_sparse: sparse selection mismatch row {row_idx}/{} max_sel {}/{max_sel}",
                                    src_sel.n_rows, src_sel.max_sel
                                )));
                            }
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                        (src_sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                            as *const c_void,
                                        4,
                                    )
                                },
                                "dfly_graph_begin_sparse nsel d2d",
                            )?;
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_sel.as_mut_ptr() as *mut i32).add(b * max_sel)
                                            as *mut c_void,
                                        (src_sel.d_sel.as_ptr() as *const i32)
                                            .add(*row_idx * max_sel)
                                            as *const c_void,
                                        max_sel * 4,
                                    )
                                },
                                "dfly_graph_begin_sparse sel d2d",
                            )?;
                        }
                        let fixed_handle = engine_core::SparseSelectionDevice {
                            num_rows: bsz,
                            max_sel,
                            data: Arc::clone(dst) as Arc<dyn std::any::Any + Send + Sync>,
                        };
                        let rows = (0..bsz).map(|b| Some((fixed_handle.clone(), b))).collect();
                        out_layers.push(rows);
                    } else {
                        if entry.sparse_layers[li].is_some() {
                            entry.sparse_layers[li] = None;
                            bump_pool_drain_epoch();
                        }
                        out_layers.push(vec![None; bsz]);
                    }
                }
                Some(out_layers)
            };
            (Arc::clone(&entry.hidden_buf), fixed)
        };
        match self
            .graph
            .step_begin_tagged(graph::DFLY_GRAPH_OWNER, tag, n_tokens, false)
        {
            Ok(_) => {
                self.dfly_graph_cached
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.dfly_graph_active
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                Ok((
                    TensorHandle::new(vec![bsz, hidden], Arc::new(slot_hidden)),
                    fixed_sparse,
                ))
            }
            Err(_) => {
                self.graph.abort_to_idle();
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok((target_hidden.clone(), None))
            }
        }
    }

    fn dfly_graph_end(&self, ok: bool) -> Result<()> {
        if !self
            .dfly_graph_active
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(());
        }
        if ok {
            self.graph.step_end()
        } else {
            self.graph.abort_to_idle();
            Ok(())
        }
    }

    fn dfly_head_two_steps(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>)>> {
        if self.graph.mode() != graph::Mode::Idle || bsz == 0 || bsz > 32 || width < 3 {
            return Ok(None);
        }
        let emb_w = self.weight(embd_prefix)?;
        let (emb_dev_ptr, vocab_rows, hidden, _keep_mapped): (
            *const u8,
            usize,
            usize,
            Option<Arc<MappedHostSlice>>,
        ) = match &*emb_w {
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data,
            } => (data.as_ptr() as *const u8, *rows, *cols, None),
            CudaWeight::HostPacked {
                dtype: QuantType::Q8_0,
                ..
            } => {
                let Some(mapped) = self.try_map_host_q8_embd(embd_prefix) else {
                    return Ok(None);
                };
                (mapped.dev_ptr, mapped.rows, mapped.cols, Some(mapped))
            }
            _ => return Ok(None),
        };
        if !hidden.is_multiple_of(32) || vocab_rows == 0 {
            return Ok(None);
        }

        // Step 0: slot 1 + seed_emb -> hc -> conf0 + screened argmax keys0
        let rows0: Vec<u32> = (0..bsz).map(|b| (b * width + 1) as u32).collect();
        let slot0 = self.gather_rows(state, &rows0)?;
        let c0 = self.concat_cols(
            &self.rmsnorm(&slot0, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(seed_emb, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu0 = self.linears(&c0, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu0 = hc_gu0.pop().unwrap();
        let hg0 = hc_gu0.pop().unwrap();
        let hd0 = self.linear(&self.silu_mul(&hg0, &hu0)?, "dfly.hc.down", profile)?;
        let corr0 = self.add(&slot0, &hd0)?;
        let Some(keys0) = self.argmax_linear_device(&corr0, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog0 = self.linear(&corr0, "dfly.conf.proj", profile)?;
        let clog0 = self.add_bias(&clog0, "dfly.conf.bias")?;

        // Device-side Q8_0 embedding lookup from step-0 argmax keys -> prev_emb1
        let keys0_buf = self.buf(&keys0)?;
        let prev_emb1_buf = DeviceBuffer::alloc(bsz * hidden)?;
        check(
            unsafe {
                ffi::lk_embed_q8_from_argmax_keys(
                    emb_dev_ptr,
                    keys0_buf.as_ptr() as *const u64,
                    prev_emb1_buf.as_mut_ptr(),
                    bsz as i32,
                    hidden as i32,
                    vocab_rows as i32,
                )
            },
            "dfly embed_q8_from_argmax_keys",
        )?;
        let prev_emb1 = self.tensor(vec![bsz, hidden], prev_emb1_buf);

        // Step 1: slot 2 + prev_emb1 -> hc -> conf1 + screened argmax keys1
        let rows1: Vec<u32> = (0..bsz).map(|b| (b * width + 2) as u32).collect();
        let slot1 = self.gather_rows(state, &rows1)?;
        let c1 = self.concat_cols(
            &self.rmsnorm(&slot1, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(&prev_emb1, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu1 = self.linears(&c1, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu1 = hc_gu1.pop().unwrap();
        let hg1 = hc_gu1.pop().unwrap();
        let hd1 = self.linear(&self.silu_mul(&hg1, &hu1)?, "dfly.hc.down", profile)?;
        let corr1 = self.add(&slot1, &hd1)?;
        let Some(keys1) = self.argmax_linear_device(&corr1, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog1 = self.linear(&corr1, "dfly.conf.proj", profile)?;
        let clog1 = self.add_bias(&clog1, "dfly.conf.bias")?;

        // Single async D2H + 1 stream sync for both steps!
        let clog0_buf = self.buf(&clog0)?;
        let clog1_buf = self.buf(&clog1)?;
        let keys1_buf = self.buf(&keys1)?;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = bsz * 6;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog0_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 clog0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz) as *mut c_void,
                    clog1_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 clog1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz * 2) as *mut c_void,
                    keys0_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 keys0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz * 4) as *mut c_void,
                    keys1_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 keys1 d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly2 two-step head sync",
        )?;
        let mut probs0 = Vec::with_capacity(bsz);
        let mut ids0 = Vec::with_capacity(bsz);
        let mut probs1 = Vec::with_capacity(bsz);
        let mut ids1 = Vec::with_capacity(bsz);
        for i in 0..bsz {
            let v0 = f32::from_bits(host[i]);
            probs0.push(1.0 / (1.0 + (-v0).exp()));
            let v1 = f32::from_bits(host[bsz + i]);
            probs1.push(1.0 / (1.0 + (-v1).exp()));
            let k0 = (host[bsz * 2 + i * 2] as u64) | ((host[bsz * 2 + i * 2 + 1] as u64) << 32);
            ids0.push(!(k0 as u32));
            let k1 = (host[bsz * 4 + i * 2] as u64) | ((host[bsz * 4 + i * 2 + 1] as u64) << 32);
            ids1.push(!(k1 as u32));
        }
        Ok(Some((probs0, ids0, probs1, ids1)))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_head_two_steps_sampled(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        params: &[SamplingParams],
        seeds_step0: &[u64],
        seeds_step1: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<f32>,
            Vec<u32>,
            Vec<engine_core::DraftSparseDist>,
            Vec<f32>,
            Vec<u32>,
            Vec<engine_core::DraftSparseDist>,
        )>,
    > {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle
            || bsz == 0
            || bsz > 32
            || width < 3
            || params.len() != bsz
            || seeds_step0.len() != bsz
            || seeds_step1.len() != bsz
        {
            return Ok(None);
        }
        let emb_w = self.weight(embd_prefix)?;
        let (emb_dev_ptr, vocab_rows, hidden, _keep_mapped): (
            *const u8,
            usize,
            usize,
            Option<Arc<MappedHostSlice>>,
        ) = match &*emb_w {
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data,
            } => (data.as_ptr() as *const u8, *rows, *cols, None),
            CudaWeight::HostPacked {
                dtype: QuantType::Q8_0,
                ..
            } => {
                let Some(mapped) = self.try_map_host_q8_embd(embd_prefix) else {
                    return Ok(None);
                };
                (mapped.dev_ptr, mapped.rows, mapped.cols, Some(mapped))
            }
            _ => return Ok(None),
        };
        if !hidden.is_multiple_of(32) || vocab_rows == 0 {
            return Ok(None);
        }

        // Step 0: slot 1 + seed_emb -> hc -> conf0 + screened stochastic Q0 & keys0 (d_0 ~ Q0)
        let rows0: Vec<u32> = (0..bsz).map(|b| (b * width + 1) as u32).collect();
        let slot0 = self.gather_rows(state, &rows0)?;
        let c0 = self.concat_cols(
            &self.rmsnorm(&slot0, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(seed_emb, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu0 = self.linears(&c0, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu0 = hc_gu0.pop().unwrap();
        let hg0 = hc_gu0.pop().unwrap();
        let hd0 = self.linear(&self.silu_mul(&hg0, &hu0)?, "dfly.hc.down", profile)?;
        let corr0 = self.add(&slot0, &hd0)?;
        let Some((keys0_buf, packed0_buf)) =
            self.screen2_sample_device(&corr0, head_prefix, params, seeds_step0)?
        else {
            return Ok(None);
        };
        let clog0 = self.linear(&corr0, "dfly.conf.proj", profile)?;
        let clog0 = self.add_bias(&clog0, "dfly.conf.bias")?;

        // Zero-sync device-side Q8_0 embedding lookup for the SAMPLED token d_0!
        let prev_emb1_buf = DeviceBuffer::alloc(bsz * hidden)?;
        check(
            unsafe {
                ffi::lk_embed_q8_from_argmax_keys(
                    emb_dev_ptr,
                    keys0_buf.as_ptr() as *const u64,
                    prev_emb1_buf.as_mut_ptr(),
                    bsz as i32,
                    hidden as i32,
                    vocab_rows as i32,
                )
            },
            "dfly sampled embed_q8_from_argmax_keys",
        )?;
        let prev_emb1 = self.tensor(vec![bsz, hidden], prev_emb1_buf);

        // Step 1: slot 2 + emb(d_0) -> hc -> conf1 + screened stochastic Q1 & keys1 (d_1 ~ Q1)
        let rows1: Vec<u32> = (0..bsz).map(|b| (b * width + 2) as u32).collect();
        let slot1 = self.gather_rows(state, &rows1)?;
        let c1 = self.concat_cols(
            &self.rmsnorm(&slot1, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(&prev_emb1, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu1 = self.linears(&c1, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu1 = hc_gu1.pop().unwrap();
        let hg1 = hc_gu1.pop().unwrap();
        let hd1 = self.linear(&self.silu_mul(&hg1, &hu1)?, "dfly.hc.down", profile)?;
        let corr1 = self.add(&slot1, &hd1)?;
        let Some((keys1_buf, packed1_buf)) =
            self.screen2_sample_device(&corr1, head_prefix, params, seeds_step1)?
        else {
            return Ok(None);
        };
        let clog1 = self.linear(&corr1, "dfly.conf.proj", profile)?;
        let clog1 = self.add_bias(&clog1, "dfly.conf.bias")?;

        // Single async pinned D2H + 1 stream sync for both stochastic steps!
        let clog0_buf = self.buf(&clog0)?;
        let clog1_buf = self.buf(&clog1)?;
        let packed_u32 = bsz * (2 + 2 * MAX_SUPP);
        let off_clog1 = bsz;
        let off_keys0 = bsz * 2;
        let off_keys1 = bsz * 4;
        let off_pack0 = bsz * 6;
        let off_pack1 = off_pack0 + packed_u32;
        let total_u32 = off_pack1 + packed_u32;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let host = pinned.as_u32_slice_mut(total_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog0_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 sampled clog0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_clog1) as *mut c_void,
                    clog1_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 sampled clog1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_keys0) as *mut c_void,
                    keys0_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 sampled keys0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_keys1) as *mut c_void,
                    keys1_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 sampled keys1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_pack0) as *mut c_void,
                    packed0_buf.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly2 sampled pack0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_pack1) as *mut c_void,
                    packed1_buf.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly2 sampled pack1 d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly2 two-step sampled sync",
        )?;
        let mut probs0 = Vec::with_capacity(bsz);
        let mut probs1 = Vec::with_capacity(bsz);
        for i in 0..bsz {
            let v0 = f32::from_bits(host[i]);
            probs0.push(1.0 / (1.0 + (-v0).exp()));
            let v1 = f32::from_bits(host[off_clog1 + i]);
            probs1.push(1.0 / (1.0 + (-v1).exp()));
        }
        let (ids0, dists0) = Self::unpack_screen2_q(
            &host[off_keys0..off_keys0 + bsz * 2],
            &host[off_pack0..off_pack0 + packed_u32],
            bsz,
        );
        let (ids1, dists1) = Self::unpack_screen2_q(
            &host[off_keys1..off_keys1 + bsz * 2],
            &host[off_pack1..off_pack1 + packed_u32],
            bsz,
        );
        Ok(Some((probs0, ids0, dists0, probs1, ids1, dists1)))
    }

    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let (rows, cols) = logits.try_dims2("logits")?;
        if rows != num_seqs || params.len() != num_seqs {
            return Err(EngineError::InvalidArgument(format!(
                "sample: {num_seqs} sequences expected, got {rows} rows and {} param sets",
                params.len()
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        if std::env::var_os("LK_HOST_SAMPLE").is_some() {
            let flat = self.get_floats(logits)?;
            let mut rng = self.rng.lock().expect("rng");
            let mut out = Vec::with_capacity(rows);
            for (r, p) in params.iter().enumerate() {
                let row = &flat[r * cols..(r + 1) * cols];
                let tok = if let Some(s) = p.seed {
                    let mut row_rng = backend_cpu::SmallRng::new(s);
                    backend_cpu::sampling::sample(row, p, &mut row_rng)
                } else {
                    backend_cpu::sampling::sample(row, p, &mut rng)
                };
                out.push(tok);
            }
            return Ok(out);
        }
        // Pack per-row sampler parameters into one tiny async H2D buffer:
        // [seeds: rows*u64 (8-byte aligned) | temps: rows*f32 | top_ks: rows*i32 | top_ps: rows*f32]
        let mut seeds = Vec::with_capacity(rows);
        {
            let mut rng = self.rng.lock().expect("rng");
            for p in params {
                seeds.push(p.seed.unwrap_or_else(|| rng.next_u64()));
            }
        }
        let mut raw = Vec::with_capacity(rows * 20);
        for &s in &seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.temperature.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&(p.top_k as i32).to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.top_p.to_le_bytes());
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_out = DeviceBuffer::alloc(rows * 2)?;
        let b = self.buf(logits)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_temps = unsafe { base_u8.add(rows * 8) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(rows * 12) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(rows * 16) as *const f32 };
        let d_tokens = d_out.as_mut_ptr() as *mut u32;
        let d_fallback = unsafe { d_tokens.add(rows) };
        check(
            unsafe {
                ffi::lk_cuda_sample_rows(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_tokens,
                    d_fallback,
                )
            },
            "sample_rows",
        )?;
        flush_pending_cpu_moe();
        let (mut tokens, fallbacks) = {
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(rows * 2)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr() as *const c_void,
                        rows * 8,
                    )
                },
                "sample_rows d2h async",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "sample_rows sync",
            )?;
            (host[..rows].to_vec(), host[rows..rows * 2].to_vec())
        };
        // Rare exact host fallback ONLY for rows with ultra-flat nucleus (>2048 tokens)
        if fallbacks.iter().any(|&f| f != 0) {
            let mut row_buf = vec![0f32; cols];
            for r in 0..rows {
                if fallbacks[r] != 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2h_stream(
                                row_buf.as_mut_ptr() as *mut c_void,
                                b.as_ptr().add(r * cols) as *const c_void,
                                cols * 4,
                            )
                        },
                        "sample_rows fallback row d2h",
                    )?;
                    let mut rng = backend_cpu::SmallRng::new(seeds[r]);
                    tokens[r] = backend_cpu::sampling::sample(&row_buf, &params[r], &mut rng);
                }
            }
        }
        Ok(tokens)
    }

    fn verify_speculative_tokens(
        &self,
        logits: &TensorHandle,
        specs: &[engine_core::SpecVerifyRowSpec],
    ) -> Result<Vec<engine_core::SpecVerifyRowOut>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let (rows, cols) = logits.try_dims2("verify_speculative_tokens")?;
        if rows != specs.len() {
            return Err(EngineError::InvalidArgument(format!(
                "verify_speculative_tokens: {rows} rows vs {} specs",
                specs.len()
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut seeds = Vec::with_capacity(rows);
        {
            let mut rng = self.rng.lock().expect("rng");
            for sp in specs {
                seeds.push(sp.params.seed.unwrap_or_else(|| rng.next_u64()));
            }
        }
        if std::env::var_os("LK_HOST_SAMPLE").is_some() {
            let flat = self.get_floats(logits)?;
            let mut out = Vec::with_capacity(rows);
            for (r, sp) in specs.iter().enumerate() {
                let mut row_rng = backend_cpu::SmallRng::new(seeds[r]);
                out.push(backend_cpu::sampling::verify_speculative_row(
                    &flat[r * cols..(r + 1) * cols],
                    sp,
                    &mut row_rng,
                ));
            }
            return Ok(out);
        }
        // Pack all per-row verification inputs into a single contiguous H2D buffer:
        // [seeds: rows*8 | is_draft: rows*4 | draft_ids: rows*4 | q_lens: rows*4 |
        //  q_draft_probs: rows*4 | temps: rows*4 | top_ks: rows*4 | top_ps: rows*4 |
        //  q_ids_all: rows*128*4 | q_probs_all: rows*128*4]
        let meta_bytes = rows * (8 + 7 * 4 + 2 * MAX_SUPP * 4);
        let mut raw = Vec::with_capacity(meta_bytes);
        for &s in &seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for sp in specs {
            let v: u32 = if sp.draft.is_some() { 1 } else { 0 };
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for sp in specs {
            let d: u32 = sp.draft.as_ref().map(|(tok, _)| *tok).unwrap_or(0);
            raw.extend_from_slice(&d.to_le_bytes());
        }
        for sp in specs {
            let ql: u32 = sp
                .draft
                .as_ref()
                .map(|(_, q)| q.ids.len().min(MAX_SUPP) as u32)
                .unwrap_or(0);
            raw.extend_from_slice(&ql.to_le_bytes());
        }
        for sp in specs {
            let qdp: f32 = sp
                .draft
                .as_ref()
                .map(|(_, q)| q.drafted_prob)
                .unwrap_or(0.0);
            raw.extend_from_slice(&qdp.to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&sp.params.temperature.to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&(sp.params.top_k as i32).to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&sp.params.top_p.to_le_bytes());
        }
        for sp in specs {
            let mut written = 0usize;
            if let Some((_, q)) = &sp.draft {
                for &id in q.ids.iter().take(MAX_SUPP) {
                    raw.extend_from_slice(&id.to_le_bytes());
                    written += 1;
                }
            }
            for _ in written..MAX_SUPP {
                raw.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for sp in specs {
            let mut written = 0usize;
            if let Some((_, q)) = &sp.draft {
                for &pr in q.probs.iter().take(MAX_SUPP) {
                    raw.extend_from_slice(&pr.to_le_bytes());
                    written += 1;
                }
            }
            for _ in written..MAX_SUPP {
                raw.extend_from_slice(&0f32.to_le_bytes());
            }
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_out = DeviceBuffer::alloc(rows * 3)?;
        let b = self.buf(logits)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_is_draft = unsafe { base_u8.add(rows * 8) as *const u32 };
        let d_draft_ids = unsafe { base_u8.add(rows * 12) as *const u32 };
        let d_q_lens = unsafe { base_u8.add(rows * 16) as *const u32 };
        let d_q_draft_probs = unsafe { base_u8.add(rows * 20) as *const f32 };
        let d_temps = unsafe { base_u8.add(rows * 24) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(rows * 28) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(rows * 32) as *const f32 };
        let d_q_ids = unsafe { base_u8.add(rows * 36) as *const u32 };
        let d_q_probs = unsafe { base_u8.add(rows * (36 + MAX_SUPP * 4)) as *const f32 };
        let d_tokens = d_out.as_mut_ptr() as *mut u32;
        let d_accepted = unsafe { d_tokens.add(rows) };
        let d_fallback = unsafe { d_tokens.add(rows * 2) };
        check(
            unsafe {
                ffi::lk_cuda_verify_spec_rows(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    d_is_draft,
                    d_draft_ids,
                    d_q_lens,
                    d_q_ids,
                    d_q_probs,
                    d_q_draft_probs,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_tokens,
                    d_accepted,
                    d_fallback,
                )
            },
            "verify_spec_rows",
        )?;
        flush_pending_cpu_moe();
        let (tokens, accepted, fallbacks) = {
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(rows * 3)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr() as *const c_void,
                        rows * 12,
                    )
                },
                "verify_spec_rows d2h async",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "verify_spec_rows sync",
            )?;
            (
                host[..rows].to_vec(),
                host[rows..rows * 2].to_vec(),
                host[rows * 2..rows * 3].to_vec(),
            )
        };
        let mut out: Vec<engine_core::SpecVerifyRowOut> = (0..rows)
            .map(|r| engine_core::SpecVerifyRowOut {
                accepted: accepted[r] != 0,
                token: tokens[r],
            })
            .collect();
        if fallbacks.iter().any(|&f| f != 0) {
            let mut row_buf = vec![0f32; cols];
            for r in 0..rows {
                if fallbacks[r] != 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2h_stream(
                                row_buf.as_mut_ptr() as *mut c_void,
                                b.as_ptr().add(r * cols) as *const c_void,
                                cols * 4,
                            )
                        },
                        "verify_spec_rows fallback d2h",
                    )?;
                    let mut rng = backend_cpu::SmallRng::new(seeds[r]);
                    out[r] = backend_cpu::sampling::verify_speculative_row(
                        &row_buf, &specs[r], &mut rng,
                    );
                }
            }
        }
        Ok(out)
    }

    fn hy4_indexer_pool(
        &self,
        cache_prefix: &str,
        pool_slots: &[i32],
        ape_prefix: &str,
        n_pool: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        if n_pool == 0 || kpool > 8 || idx_dim > 1024 {
            return Ok(None);
        }
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(cache_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("hy4_indexer_pool: no KV cache for {cache_prefix}"))
            })?;
        if layer.storage != KvStorage::F32 {
            return Ok(None);
        }
        let ape_ids: Vec<u32> = (0..kpool as u32).collect();
        let ape = self.embedding(&ape_ids, ape_prefix)?;
        let d_slots = self.host_input_i32(pool_slots)?;
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let ape_b = self.buf(&ape)?;
        let out = DeviceBuffer::alloc(n_pool * idx_dim)?;
        check(
            unsafe {
                ffi::lk_hy4_indexer_pool(
                    layer.k.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    ape_b.as_ptr(),
                    n_pool as i32,
                    kpool as i32,
                    idx_dim as i32,
                    out.as_mut_ptr(),
                )
            },
            "hy4_indexer_pool",
        )?;
        Ok(Some(self.tensor(vec![n_pool, idx_dim], out)))
    }

    fn hy4_indexer_topk(
        &self,
        iq: &TensorHandle,
        w: &TensorHandle,
        pooled: &TensorHandle,
        tok_seq: &[i32],
        tok_visible: &[i32],
        seq_pool_off: &[i32],
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let n_tokens = tok_seq.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let max_vis = tok_visible.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_pooled = self.buf(pooled)?;
        let d_tseq = self.host_input_i32(tok_seq)?;
        let d_tvis = self.host_input_i32(tok_visible)?;
        let d_soff = self.host_input_i32(seq_pool_off)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools_ptr = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts_ptr = unsafe { d_out_pools_ptr.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_indexer_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    d_pooled.as_ptr(),
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_soff.as_ptr() as *const i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools_ptr,
                    d_out_counts_ptr,
                )
            },
            "hy4_indexer_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_indexer_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    fn dfly_build_block(
        &self,
        slot0: &TensorHandle,
        mask_emb: &TensorHandle,
        width: usize,
    ) -> Result<TensorHandle> {
        let (bsz, hidden) = slot0.try_dims2("dfly slot0")?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let s0 = self.buf(slot0)?;
        let mk = self.buf(mask_emb)?;
        let out = DeviceBuffer::alloc(bsz * width * hidden)?;
        check(
            unsafe {
                ffi::lk_dfly_build_block(
                    s0.as_ptr(),
                    mk.as_ptr(),
                    out.as_mut_ptr(),
                    bsz as i32,
                    width as i32,
                    hidden as i32,
                )
            },
            "dfly_build_block",
        )?;
        Ok(self.tensor(vec![bsz * width, hidden], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        self.dfly_mla_block_device(
            q,
            k_block,
            target_layer_prefix,
            wk_b_prefix,
            wv_b_prefix,
            sinks_prefix,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            selected,
            None,
            bsz,
            width,
            kv_lora,
            key_mla,
            nope,
            value_mla,
            scale_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block_device(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        selected_device: Option<&[Option<(SparseSelectionDevice, usize)>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        let t = bsz * width;
        let q_cols = q.shape()[1];
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        let (wk, wv) = (self.weight(wk_b_prefix)?, self.weight(wv_b_prefix)?);
        let fast_ok = kv_lora == 512
            && rope == 64
            && heads > 0
            && heads.is_multiple_of(16)
            && nope.is_multiple_of(32)
            && matches!(
                (&*wk, &*wv),
                (
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    },
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    }
                )
            );
        if !fast_ok {
            return engine_core::dfly_mla_block_generic(
                self,
                q,
                k_block,
                target_layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                sinks_prefix,
                prefix_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                selected,
                bsz,
                width,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
            );
        }
        let CudaWeight::Packed { data: wk_data, .. } = &*wk else {
            unreachable!()
        };
        let CudaWeight::Packed { data: wv_data, .. } = &*wv else {
            unreachable!()
        };
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(target_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dfly_mla_block: no KV cache for {target_layer_prefix}"
                ))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "dfly_mla_block: SWA ring KV not supported for {target_layer_prefix}"
            )));
        }
        if matches!(layer.storage, KvStorage::StdInt8 | KvStorage::StdFp8) {
            return Err(EngineError::Backend(format!(
                "dfly_mla_block: std quantized KV storage invalid for MLA layer {target_layer_prefix}"
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_pref = self.host_input_i32(prefix_lens)?;
        let dummy_tab = [0i32];
        let tab_slice = if block_tables.is_empty() {
            &dummy_tab[..]
        } else {
            block_tables
        };
        let d_tables = self.host_input_i32(tab_slice)?;
        let has_sel_host = selected
            .map(|l| l.iter().any(|x| !x.is_empty()))
            .unwrap_or(false);
        if !has_sel_host {
            if let Some(t) = self.replaying() {
                return Ok(t);
            }
        }
        let qb = self.buf(q)?;
        let kb = self.buf(k_block)?;
        // 1. Absorb q_nope via direct Q8_0 kernel -> [t, heads * 576]
        let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
        check(
            unsafe {
                ffi::lk_mla_absorb_q8(
                    qb.as_ptr(),
                    wk_data.as_ptr() as *const u8,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            },
            "dfly mla_absorb_q8",
        )?;
        // 2. Read-only target KV + causal scratch block KV attention -> [t, heads * 512]
        let mut _keep_sel_bufs: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let (sel_ptr, nsel_ptr, max_sel) = if let Some(devs) =
            selected_device.filter(|d| d.iter().take(bsz).any(Option::is_some))
        {
            if bsz == 1 {
                let (handle, row_idx) = devs[0].as_ref().unwrap();
                let row_idx = *row_idx;
                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                    EngineError::Backend("dfly_mla_block: invalid SparseSelectionDevice".into())
                })?;
                if row_idx >= sel.n_rows {
                    return Err(EngineError::Backend(format!(
                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                        sel.n_rows
                    )));
                }
                let sp = unsafe { (sel.d_sel.as_ptr() as *const i32).add(row_idx * sel.max_sel) };
                let np = unsafe { (sel.d_nsel.as_ptr() as *const i32).add(row_idx) };
                (sp, np, sel.max_sel as i32)
            } else {
                let contiguous_same = devs.len() >= bsz
                    && devs[0].as_ref().is_some_and(|(h0, r0)| {
                        *r0 == 0
                            && h0.data.downcast_ref::<CudaSparseSel>().is_some_and(|s0| {
                                s0.n_rows >= bsz
                                    && devs.iter().take(bsz).enumerate().all(|(b, item)| {
                                        item.as_ref().is_some_and(|(hb, rb)| {
                                            *rb == b
                                                && hb
                                                    .data
                                                    .downcast_ref::<CudaSparseSel>()
                                                    .is_some_and(|sb| std::ptr::eq(s0, sb))
                                        })
                                    })
                            })
                    });
                if contiguous_same {
                    let (handle, _) = devs[0].as_ref().unwrap();
                    let sel = handle.data.downcast_ref::<CudaSparseSel>().unwrap();
                    (
                        sel.d_sel.as_ptr() as *const i32,
                        sel.d_nsel.as_ptr() as *const i32,
                        sel.max_sel as i32,
                    )
                } else {
                    let max_sel_u = devs
                        .iter()
                        .take(bsz)
                        .flatten()
                        .map(|(h, _)| h.max_sel)
                        .max()
                        .unwrap_or(0);
                    if max_sel_u > 0 {
                        let d_sel = DeviceBuffer::alloc(bsz * max_sel_u)?;
                        let d_nsel = DeviceBuffer::zeroed(bsz)?;
                        for (b, item) in devs.iter().take(bsz).enumerate() {
                            if let Some((handle, row_idx)) = item {
                                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(
                                    || {
                                        EngineError::Backend(
                                            "dfly_mla_block: invalid SparseSelectionDevice".into(),
                                        )
                                    },
                                )?;
                                if *row_idx >= sel.n_rows {
                                    return Err(EngineError::Backend(format!(
                                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                                        sel.n_rows
                                    )));
                                }
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                            (sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                                as *const c_void,
                                            4,
                                        )
                                    },
                                    "dfly_mla_block nsel d2d",
                                )?;
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_sel.as_mut_ptr() as *mut i32).add(b * max_sel_u)
                                                as *mut c_void,
                                            (sel.d_sel.as_ptr() as *const i32)
                                                .add(*row_idx * sel.max_sel)
                                                as *const c_void,
                                            sel.max_sel * 4,
                                        )
                                    },
                                    "dfly_mla_block sel d2d",
                                )?;
                            }
                        }
                        let sp = d_sel.as_ptr() as *const i32;
                        let np = d_nsel.as_ptr() as *const i32;
                        _keep_sel_bufs = Some((d_sel, d_nsel));
                        (sp, np, max_sel_u as i32)
                    } else {
                        (std::ptr::null(), std::ptr::null(), 0)
                    }
                }
            }
        } else if let Some(lists) = selected.filter(|l| l.iter().any(|x| !x.is_empty())) {
            let max_sel_u = lists.iter().map(Vec::len).max().unwrap_or(0);
            let mut flat = vec![0i32; bsz * max_sel_u];
            let mut counts = vec![0i32; bsz];
            for (i, l) in lists.iter().enumerate().take(bsz) {
                counts[i] = l.len() as i32;
                if !l.is_empty() {
                    flat[i * max_sel_u..i * max_sel_u + l.len()].copy_from_slice(l);
                }
            }
            let d_sel = self.host_input_i32(&flat)?;
            let d_nsel = self.host_input_i32(&counts)?;
            let sp = d_sel.as_ptr() as *const i32;
            let np = d_nsel.as_ptr() as *const i32;
            _keep_sel_bufs = Some((d_sel, d_nsel));
            (sp, np, max_sel_u as i32)
        } else {
            (std::ptr::null(), std::ptr::null(), 0)
        };
        let max_kv = if max_sel > 0 {
            max_sel + width as i32
        } else {
            prefix_lens.iter().copied().max().unwrap_or(0) + width as i32
        };
        let attn = DeviceBuffer::alloc(t * heads * kv_lora)?;
        check(
            unsafe {
                ffi::lk_dfly_mla_attention(
                    absorbed.as_ptr(),
                    layer.k.as_ptr() as *const c_void,
                    layer.storage.mla_mode_id(),
                    kb.as_ptr(),
                    sinks.as_ptr(),
                    d_pref.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    max_kv,
                    bsz as i32,
                    width as i32,
                    heads as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    attn.as_mut_ptr(),
                )
            },
            "dfly_mla_attention",
        )?;
        // 3. Project latent attention output to value space via direct Q8_0 vproj -> [t, heads * 256]
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        check(
            unsafe {
                ffi::lk_mla_vproj_q8(
                    attn.as_ptr(),
                    wv_data.as_ptr() as *const u8,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            },
            "dfly mla_vproj_q8",
        )?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_kv_norm_rope(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        positions: &[u32],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = kv_pe.try_dims2("hy4_kv_norm_rope")?;
        if cols != kv_lora + rope_dim || positions.len() != t || !rope_dim.is_multiple_of(2) {
            let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
            let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
            let k_pe = self.rope(&k_pe, positions, theta, RopeType::Norm, rope_dim, rope_dim)?;
            return self.concat_cols(&c_kv, &k_pe);
        }
        let norm_w = self.weight(norm_prefix)?;
        let CudaWeight::F32 { data: nw, .. } = &*norm_w else {
            return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
        };
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_pos = self.host_input_i32(&pos_i32)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let src = self.buf(kv_pe)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_kv_norm_rope(
                    src.as_ptr(),
                    nw.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    t as i32,
                    kv_lora as i32,
                    rope_dim as i32,
                    theta,
                    eps,
                    out.as_mut_ptr(),
                )
            },
            "hy4_kv_norm_rope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_kv_norm_mrope(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = kv_pe.try_dims2("hy4_kv_norm_mrope")?;
        if cols != kv_lora + rope_dim || mrope_pos.len() != t || !rope_dim.is_multiple_of(2) {
            let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
            let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
            let k_pe =
                self.rope_tail_mrope(&k_pe, mrope_pos, sections, 1, rope_dim, rope_dim, theta)?;
            return self.concat_cols(&c_kv, &k_pe);
        }
        let norm_w = self.weight(norm_prefix)?;
        let CudaWeight::F32 { data: nw, .. } = &*norm_w else {
            return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
        };
        let mut flat = Vec::with_capacity(t * 3);
        for p in mrope_pos {
            flat.push(p[0] as i32);
            flat.push(p[1] as i32);
            flat.push(p[2] as i32);
        }
        let d_pos = self.host_input_i32(&flat)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let src = self.buf(kv_pe)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_kv_norm_mrope(
                    src.as_ptr(),
                    nw.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    t as i32,
                    kv_lora as i32,
                    rope_dim as i32,
                    sections[1] as i32,
                    sections[2] as i32,
                    theta,
                    eps,
                    out.as_mut_ptr(),
                )
            },
            "hy4_kv_norm_mrope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_update_pools(
        &self,
        layer_prefix: &str,
        vg: &TensorHandle,
        _positions: &[u32],
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        if kpool == 0 || kpool > 8 || idx_dim == 0 || idx_dim > 512 || !idx_dim.is_multiple_of(2) {
            return Ok(false);
        }
        let main_kv = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "hy4_indexer_update_pools: no KV cache for {layer_prefix}"
                ))
            })?;
        let bs = main_kv.block_size;
        let num_blocks = main_kv.num_blocks;
        if !bs.is_multiple_of(kpool) {
            return Ok(false);
        }
        let pools_per_block = bs / kpool;
        let idx_layer = {
            let existing = self
                .hy4_idx_pools
                .read()
                .expect("hy4 idx")
                .get(layer_prefix)
                .cloned();
            if let Some(l) = existing.filter(|l| {
                l.num_blocks == num_blocks
                    && l.block_size == bs
                    && l.kpool == kpool
                    && l.idx_dim == idx_dim
            }) {
                l
            } else {
                let mut map = self.hy4_idx_pools.write().expect("hy4 idx");
                let entry = map
                    .get(layer_prefix)
                    .filter(|l| {
                        l.num_blocks == num_blocks
                            && l.block_size == bs
                            && l.kpool == kpool
                            && l.idx_dim == idx_dim
                    })
                    .cloned();
                if let Some(l) = entry {
                    l
                } else {
                    let pool_floats = (num_blocks * pools_per_block * idx_dim).div_ceil(2);
                    let pool_f16 = DeviceBuffer::zeroed(pool_floats)?;
                    let l = Arc::new(Hy4IdxPoolLayer {
                        num_blocks,
                        block_size: bs,
                        kpool,
                        pools_per_block,
                        idx_dim,
                        pool_f16,
                        stage: Mutex::new(IdxStageState::new(2 * idx_dim)?),
                    });
                    let replaced = map
                        .insert(layer_prefix.to_string(), Arc::clone(&l))
                        .is_some();
                    if replaced {
                        bump_pool_drain_epoch();
                    }
                    l
                }
            }
        };

        let vg_buf = self.buf(vg)?;
        let mut stage = idx_layer.stage.lock().expect("idx stage");
        let mut mem_srcs: Vec<i32> = Vec::new();
        let mut dst_pool_slots: Vec<i32> = Vec::new();
        let mut pool_pos: Vec<i32> = Vec::new();
        let mut pool_pos3: Vec<i32> = Vec::new();
        let use_mrope = ctx.seq_mrope.is_some() && ctx.mrope_sections[0] > 0;
        let mut copy_src_rows: Vec<i32> = Vec::new();
        let mut copy_dst_rows: Vec<i32> = Vec::new();

        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            if n_new == 0 {
                continue;
            }
            let kv_len = ctx.seq_lens[seq] as usize;
            let batch_start = kv_len - n_new;
            let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
            let sslot = stage.slot_for(seq_id)?;
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];

            // Any completed group g whose final member (g*kpool + kpool - 1) landed in this batch
            let g_first = batch_start / kpool;
            let g_end = kv_len / kpool;
            for g in g_first..g_end {
                let g_base = g * kpool;
                let g_last = g_base + kpool - 1;
                if g_last < batch_start || g_last >= kv_len {
                    continue;
                }
                for m in 0..kpool {
                    let p = g_base + m;
                    if p >= batch_start {
                        mem_srcs.push((qs + (p - batch_start)) as i32);
                    } else {
                        let st_row = sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS);
                        mem_srcs.push(-(1 + st_row as i32));
                    }
                }
                let blk = table[g / pools_per_block];
                dst_pool_slots.push(blk * pools_per_block as i32 + (g % pools_per_block) as i32);
                if use_mrope {
                    let p3 = ctx.mrope_for_seq_cell(seq, g_base);
                    pool_pos3.push(p3[0] as i32);
                    pool_pos3.push(p3[1] as i32);
                    pool_pos3.push(p3[2] as i32);
                } else {
                    pool_pos.push(g_base as i32);
                }
            }

            // Stage the trailing min(n_new, IDX_STAGE_ROWS) rows into mod-16 staging
            // AFTER pooling so speculative verify rollback never clobbers committed prefix rows.
            let keep_tail = n_new.min(IDX_STAGE_ROWS);
            let tail_start = n_new - keep_tail;
            for j in tail_start..n_new {
                let p = batch_start + j;
                copy_src_rows.push((qs + j) as i32);
                copy_dst_rows.push((sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS)) as i32);
            }
        }

        if !dst_pool_slots.is_empty() {
            let ape_w = self.weight(ape_prefix)?;
            let _ape_fallback_handle: Option<TensorHandle>;
            let ape_ptr: *const f32 = match &*ape_w {
                CudaWeight::F32 {
                    data, rows, cols, ..
                } if *rows >= kpool && *cols == idx_dim => data.as_ptr(),
                _ => {
                    let ape_ids: Vec<u32> = (0..kpool as u32).collect();
                    let ape = self.embedding(&ape_ids, ape_prefix)?;
                    let ptr = self.buf(&ape)?.as_ptr();
                    _ape_fallback_handle = Some(ape);
                    ptr
                }
            };
            let norm_w = self.weight(norm_prefix)?;
            let CudaWeight::F32 { data: norm_b, .. } = &*norm_w else {
                return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
            };
            let d_mems = self.host_input_i32(&mem_srcs)?;
            let d_dsts = self.host_input_i32(&dst_pool_slots)?;
            if use_mrope {
                let d_ppos3 = self.host_input_i32(&pool_pos3)?;
                check(
                    unsafe {
                        ffi::lk_hy4_idx_pool_fuse_mrope_f16(
                            vg_buf.as_ptr(),
                            stage.buf.as_ptr(),
                            d_mems.as_ptr() as *const i32,
                            d_dsts.as_ptr() as *const i32,
                            d_ppos3.as_ptr() as *const i32,
                            ape_ptr,
                            norm_b.as_ptr(),
                            dst_pool_slots.len() as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_dim as i32,
                            ctx.mrope_sections[1] as i32,
                            ctx.mrope_sections[2] as i32,
                            rope_theta,
                            eps,
                            idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                        )
                    },
                    "hy4_idx_pool_fuse_mrope_f16",
                )?;
            } else {
                let d_ppos = self.host_input_i32(&pool_pos)?;
                check(
                    unsafe {
                        ffi::lk_hy4_idx_pool_fuse_f16(
                            vg_buf.as_ptr(),
                            stage.buf.as_ptr(),
                            d_mems.as_ptr() as *const i32,
                            d_dsts.as_ptr() as *const i32,
                            d_ppos.as_ptr() as *const i32,
                            ape_ptr,
                            norm_b.as_ptr(),
                            dst_pool_slots.len() as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_dim as i32,
                            rope_theta,
                            eps,
                            idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                        )
                    },
                    "hy4_idx_pool_fuse_f16",
                )?;
            }
        }

        if !copy_src_rows.is_empty() {
            let d_src = self.host_input_i32(&copy_src_rows)?;
            let d_dst = self.host_input_i32(&copy_dst_rows)?;
            check(
                unsafe {
                    ffi::lk_hy4_idx_stage_copy(
                        vg_buf.as_ptr(),
                        stage.buf.as_mut_ptr(),
                        d_src.as_ptr() as *const i32,
                        d_dst.as_ptr() as *const i32,
                        copy_src_rows.len() as i32,
                        (2 * idx_dim) as i32,
                    )
                },
                "hy4_idx_stage_copy",
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_topk(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let mut tok_seq = vec![0i32; n_tokens];
        let mut tok_vis = vec![0i32; n_tokens];
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                tok_seq[t] = seq as i32;
                tok_vis[t] = (rank / kpool).min(total_pools) as i32;
            }
        }
        let max_vis = tok_vis.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_tseq = self.host_input_i32(&tok_seq)?;
        let d_tvis = self.host_input_i32(&tok_vis)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_idx_paged_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            false,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            let exported = export_rows
                .map(|r| vec![Vec::new(); r.len()])
                .unwrap_or_default();
            return Ok(Some(exported));
        };
        let n_tokens = sel.n_rows;
        // Copy back ONLY the few rows needed for DFly2 reuse (0 bytes D2H during prefill!).
        let exported = if let Some(rows) = export_rows {
            if rows.is_empty() {
                Vec::new()
            } else {
                flush_pending_cpu_moe();
                let mut h_nsel = vec![0i32; n_tokens];
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            h_nsel.as_mut_ptr() as *mut c_void,
                            sel.d_nsel.as_ptr() as *const c_void,
                            n_tokens * 4,
                        )
                    },
                    "hy4_idx_expand nsel d2h",
                )?;
                let mut out = Vec::with_capacity(rows.len());
                for &r in rows {
                    let ri = r as usize;
                    if ri >= n_tokens {
                        out.push(Vec::new());
                        continue;
                    }
                    let cnt = (h_nsel[ri].max(0) as usize).min(sel.max_sel);
                    let mut cells = vec![0i32; cnt];
                    if cnt > 0 {
                        check(
                            unsafe {
                                ffi::lk_cuda_memcpy_d2h_stream(
                                    cells.as_mut_ptr() as *mut c_void,
                                    (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel)
                                        as *const c_void,
                                    cnt * 4,
                                )
                            },
                            "hy4_idx_expand row d2h",
                        )?;
                    }
                    out.push(cells);
                }
                out
            }
        } else {
            Vec::new()
        };
        Ok(Some(exported))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device_handle(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Option<SparseSelectionDevice>>> {
        let want_export = export_rows.is_some_and(|r| !r.is_empty());
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            want_export,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            return Ok(Some(None));
        };
        let Some(rows) = export_rows else {
            return Ok(Some(None));
        };
        if rows.is_empty() {
            return Ok(Some(None));
        }
        let n_tokens = sel.n_rows;
        let is_identity =
            rows.len() == n_tokens && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        if is_identity {
            // Common verify/decode path: share the already-computed GPU buffer with ZERO copy
            // and ZERO host sync!
            let handle = SparseSelectionDevice {
                num_rows: sel.n_rows,
                max_sel: sel.max_sel,
                data: sel,
            };
            return Ok(Some(Some(handle)));
        }
        // Prefill / subset export: compact only the requested rows on GPU via async D2D
        // (avoids retaining a 1024-row prefill table across steps, still ZERO host sync!).
        let n_exp = rows.len();
        let d_sel = DeviceBuffer::alloc_sparse_sel(n_exp * sel.max_sel)?;
        let d_nsel = DeviceBuffer::alloc_sparse_sel(n_exp)?;
        check(
            unsafe { ffi::lk_cuda_memset_async(d_nsel.as_mut_ptr() as *mut c_void, 0, n_exp * 4) },
            "hy4_idx_export memset nsel",
        )?;
        for (dst_i, &r) in rows.iter().enumerate() {
            let ri = r as usize;
            if ri >= n_tokens {
                continue;
            }
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_nsel.as_mut_ptr() as *mut i32).add(dst_i) as *mut c_void,
                        (sel.d_nsel.as_ptr() as *const i32).add(ri) as *const c_void,
                        4,
                    )
                },
                "hy4_idx_export nsel d2d",
            )?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_sel.as_mut_ptr() as *mut i32).add(dst_i * sel.max_sel) as *mut c_void,
                        (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel) as *const c_void,
                        sel.max_sel * 4,
                    )
                },
                "hy4_idx_export sel d2d",
            )?;
        }
        let compact = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel: sel.max_sel,
            n_rows: n_exp,
        });
        Ok(Some(Some(SparseSelectionDevice {
            num_rows: n_exp,
            max_sel: sel.max_sel,
            data: compact,
        })))
    }

    fn set_kv_cache_dtype(&self, dtype: engine_core::KvDtype) -> Result<()> {
        *self.kv_dtype.write().expect("kv_dtype") = dtype;
        Ok(())
    }

    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let storage = self.select_kv_storage(layer_prefix, num_kv_heads, head_dim);
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.ring.is_none()
                && l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
                && l.storage == storage
            {
                return Ok(());
            }
        }
        let row_floats = storage.row_floats(num_kv_heads * head_dim);
        let alloc_floats = num_blocks * block_size * row_floats;
        let k = DeviceBuffer::zeroed_exact_floats(alloc_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size,
                    num_blocks,
                    num_kv_heads,
                    head_dim,
                    storage,
                    k,
                    ring: None,
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        // Drop any stale incremental indexer pool cache if geometry changed.
        self.hy4_idx_pools
            .write()
            .expect("hy4 idx")
            .remove(layer_prefix);
        self.qsa_pools
            .write()
            .expect("qsa pools")
            .remove(layer_prefix);
        Ok(())
    }

    fn allocate_kv_cache_window(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: usize,
        ring_cap: usize,
    ) -> Result<()> {
        if std::env::var_os("LK_NO_SWA_RING").is_some() {
            return self.allocate_kv_cache(
                layer_prefix,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            );
        }
        let storage = self.select_kv_storage(layer_prefix, num_kv_heads, head_dim);
        let row_floats = storage.row_floats(num_kv_heads * head_dim);
        let rcap = ring_cap.max(window + 64);
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if let Some(ring) = &l.ring {
                let rg = ring.lock().expect("swa ring");
                if rg.window == window
                    && rg.ring_cap == rcap
                    && l.num_kv_heads == num_kv_heads
                    && l.head_dim == head_dim
                    && l.storage == storage
                {
                    return Ok(());
                }
            }
        }
        // Dummy 1-float stub for `k`; actual storage lives in `ring` (~1.6 MiB/seq vs 400 MiB!).
        let k = DeviceBuffer::zeroed(1)?;
        let ring = SwaRingState::new(window, rcap, row_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size,
                    num_blocks,
                    num_kv_heads,
                    head_dim,
                    storage,
                    k,
                    ring: Some(Mutex::new(ring)),
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        // Any existing SWA snapshots may no longer match the reallocated geometry.
        self.swa_snapshots.lock().expect("swa_snapshots").clear();
        Ok(())
    }

    fn allocate_hy4_indexer_pool(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<()> {
        let key = layer_prefix
            .strip_suffix(".indexer")
            .unwrap_or(layer_prefix);
        if kpool == 0 || !block_size.is_multiple_of(kpool) {
            return self.allocate_kv_cache(layer_prefix, num_blocks, block_size, 1, 2 * idx_dim);
        }
        let pools_per_block = block_size / kpool;
        let mut map = self.hy4_idx_pools.write().expect("hy4 idx");
        if let Some(l) = map.get(key) {
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.kpool == kpool
                && l.idx_dim == idx_dim
            {
                return Ok(());
            }
        }
        let pool_floats = (num_blocks * pools_per_block * idx_dim).div_ceil(2);
        let pool_f16 = DeviceBuffer::zeroed_exact_floats(pool_floats)?;
        let replaced = map
            .insert(
                key.to_string(),
                Arc::new(Hy4IdxPoolLayer {
                    num_blocks,
                    block_size,
                    kpool,
                    pools_per_block,
                    idx_dim,
                    pool_f16,
                    stage: Mutex::new(IdxStageState::new(2 * idx_dim)?),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        Ok(())
    }

    fn has_swa_ring(&self) -> bool {
        self.kv
            .read()
            .expect("kv")
            .values()
            .any(|l| l.ring.is_some())
    }

    fn save_swa_snapshot(
        &self,
        request_id: u64,
        prefix_key: u128,
        prefix_tokens: usize,
    ) -> Result<()> {
        if prefix_tokens == 0 {
            return Ok(());
        }
        let swa_layers: Vec<(String, Arc<CudaKvLayer>)> = {
            let kv = self.kv.read().expect("kv");
            kv.iter()
                .filter(|(_, l)| l.ring.is_some())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        if swa_layers.is_empty() {
            return Ok(());
        }
        let max_snaps: usize = std::env::var("LK_SWA_SNAPSHOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        if max_snaps == 0 {
            return Ok(());
        }
        let mut snaps = self.swa_snapshots.lock().expect("swa_snapshots");
        if let Some(pos) = snaps
            .iter()
            .position(|s| s.prefix_key == prefix_key && s.prefix_tokens == prefix_tokens)
        {
            if let Some(snap) = snaps.remove(pos) {
                snaps.push_back(snap);
            }
            return Ok(());
        }
        let mut saved_layers = Vec::with_capacity(swa_layers.len());
        for (name, layer) in &swa_layers {
            let Some(ring_mtx) = &layer.ring else {
                continue;
            };
            let rg = ring_mtx.lock().expect("swa ring");
            let Some(&slot) = rg.seq_to_slot.get(&request_id) else {
                return Ok(());
            };
            let saved_rows = prefix_tokens.min(rg.window);
            if saved_rows == 0 {
                continue;
            }
            let row_floats = rg.row_floats;
            let row_bytes = row_floats * 4;
            let buf = DeviceBuffer::alloc_exact_bytes(saved_rows * row_bytes)?;
            let lo = prefix_tokens - saved_rows;
            let ring_base = slot * rg.ring_cap;
            let start_off = lo % rg.ring_cap;
            let first = saved_rows.min(rg.ring_cap - start_off);
            let second = saved_rows - first;
            let src_base = rg.buf.as_ptr() as *const u8;
            let dst_base = buf.as_mut_ptr() as *mut u8;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        dst_base as *mut c_void,
                        src_base.add((ring_base + start_off) * row_bytes) as *const c_void,
                        first * row_bytes,
                    )
                },
                "save_swa_snapshot part1",
            )?;
            if second > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_base.add(first * row_bytes) as *mut c_void,
                            src_base.add(ring_base * row_bytes) as *const c_void,
                            second * row_bytes,
                        )
                    },
                    "save_swa_snapshot part2",
                )?;
            }
            saved_layers.push((name.clone(), saved_rows, row_bytes, buf));
        }
        let mut saved_dspark = Vec::new();
        {
            let dspark_list: Vec<(String, Arc<Mutex<DsparkRingCuda>>)> = self
                .dspark_rings
                .read()
                .expect("dspark rings")
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (name, ring_mtx) in dspark_list {
                let rg = ring_mtx.lock().expect("dspark ring");
                let Some(&slot) = rg.seq_to_slot.get(&request_id) else {
                    continue;
                };
                let saved_rows = prefix_tokens.min(rg.window);
                if saved_rows == 0 {
                    continue;
                }
                let row_bytes = rg.head_dim * 2;
                let fp16_buf = DeviceBuffer::alloc_exact_bytes(saved_rows * row_bytes)?;
                let pos_buf = DeviceBuffer::alloc_exact_bytes(saved_rows * 4)?;
                let lo = prefix_tokens - saved_rows;
                let ring_base = slot * rg.ring_cap;
                let start_off = lo % rg.ring_cap;
                let first = saved_rows.min(rg.ring_cap - start_off);
                let second = saved_rows - first;
                let src_fp16 = rg.buf.as_ptr() as *const u8;
                let dst_fp16 = fp16_buf.as_mut_ptr() as *mut u8;
                let src_pos = rg.slot_pos.as_ptr() as *const u8;
                let dst_pos = pos_buf.as_mut_ptr() as *mut u8;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_fp16 as *mut c_void,
                            src_fp16.add((ring_base + start_off) * row_bytes) as *const c_void,
                            first * row_bytes,
                        )
                    },
                    "save_swa_snapshot dspark fp16 part1",
                )?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_pos as *mut c_void,
                            src_pos.add((ring_base + start_off) * 4) as *const c_void,
                            first * 4,
                        )
                    },
                    "save_swa_snapshot dspark pos part1",
                )?;
                if second > 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2d_stream(
                                dst_fp16.add(first * row_bytes) as *mut c_void,
                                src_fp16.add(ring_base * row_bytes) as *const c_void,
                                second * row_bytes,
                            )
                        },
                        "save_swa_snapshot dspark fp16 part2",
                    )?;
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2d_stream(
                                dst_pos.add(first * 4) as *mut c_void,
                                src_pos.add(ring_base * 4) as *const c_void,
                                second * 4,
                            )
                        },
                        "save_swa_snapshot dspark pos part2",
                    )?;
                }
                saved_dspark.push((name, saved_rows, rg.head_dim, fp16_buf, pos_buf));
            }
        }
        while snaps.len() >= max_snaps {
            snaps.pop_front();
        }
        snaps.push_back(SwaSnapshot {
            prefix_key,
            prefix_tokens,
            layers: saved_layers,
            dspark_layers: saved_dspark,
        });
        Ok(())
    }

    fn restore_swa_snapshot(
        &self,
        request_id: u64,
        prefix_key: u128,
        prefix_tokens: usize,
    ) -> Result<bool> {
        if prefix_tokens == 0 {
            return Ok(true);
        }
        let kv = self.kv.read().expect("kv");
        let n_swa = kv.values().filter(|l| l.ring.is_some()).count();
        if n_swa == 0 {
            return Ok(true);
        }
        let mut snaps = self.swa_snapshots.lock().expect("swa_snapshots");
        let Some(pos) = snaps
            .iter()
            .position(|s| s.prefix_key == prefix_key && s.prefix_tokens == prefix_tokens)
        else {
            return Ok(false);
        };
        let snap = &snaps[pos];
        if snap.layers.len() != n_swa {
            return Ok(false);
        }
        for (name, saved_rows, row_bytes, _) in &snap.layers {
            let Some(layer) = kv.get(name) else {
                return Ok(false);
            };
            let Some(ring_mtx) = &layer.ring else {
                return Ok(false);
            };
            let rg = ring_mtx.lock().expect("swa ring");
            if rg.row_floats * 4 != *row_bytes || *saved_rows != prefix_tokens.min(rg.window) {
                return Ok(false);
            }
        }
        for (name, saved_rows, row_bytes, buf) in &snap.layers {
            let layer = &kv[name];
            let Some(ring_mtx) = &layer.ring else {
                return Ok(false);
            };
            let mut rg = ring_mtx.lock().expect("swa ring");
            let slot = rg.slot_for(request_id)?;
            let lo = prefix_tokens - *saved_rows;
            let ring_base = slot * rg.ring_cap;
            let start_off = lo % rg.ring_cap;
            let first = (*saved_rows).min(rg.ring_cap - start_off);
            let second = *saved_rows - first;
            let dst_base = rg.buf.as_mut_ptr() as *mut u8;
            let src_base = buf.as_ptr() as *const u8;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        dst_base.add((ring_base + start_off) * *row_bytes) as *mut c_void,
                        src_base as *const c_void,
                        first * *row_bytes,
                    )
                },
                "restore_swa_snapshot part1",
            )?;
            if second > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_base.add(ring_base * *row_bytes) as *mut c_void,
                            src_base.add(first * *row_bytes) as *const c_void,
                            second * *row_bytes,
                        )
                    },
                    "restore_swa_snapshot part2",
                )?;
            }
        }
        if !snap.dspark_layers.is_empty() {
            let drings = self.dspark_rings.read().expect("dspark rings");
            for (name, saved_rows, head_dim, fp16_buf, pos_buf) in &snap.dspark_layers {
                let Some(ring_mtx) = drings.get(name) else {
                    continue;
                };
                let mut rg = ring_mtx.lock().expect("dspark ring");
                if rg.head_dim != *head_dim || *saved_rows == 0 {
                    continue;
                }
                rg.release(request_id);
                let slot = rg.slot_for(request_id)?;
                let lo = prefix_tokens - *saved_rows;
                let ring_base = slot * rg.ring_cap;
                let start_off = lo % rg.ring_cap;
                let first = (*saved_rows).min(rg.ring_cap - start_off);
                let second = *saved_rows - first;
                let row_bytes = *head_dim * 2;
                let dst_fp16 = rg.buf.as_mut_ptr() as *mut u8;
                let src_fp16 = fp16_buf.as_ptr() as *const u8;
                let dst_pos = rg.slot_pos.as_mut_ptr() as *mut u8;
                let src_pos = pos_buf.as_ptr() as *const u8;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_fp16.add((ring_base + start_off) * row_bytes) as *mut c_void,
                            src_fp16 as *const c_void,
                            first * row_bytes,
                        )
                    },
                    "restore_swa_snapshot dspark fp16 part1",
                )?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_pos.add((ring_base + start_off) * 4) as *mut c_void,
                            src_pos as *const c_void,
                            first * 4,
                        )
                    },
                    "restore_swa_snapshot dspark pos part1",
                )?;
                if second > 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2d_stream(
                                dst_fp16.add(ring_base * row_bytes) as *mut c_void,
                                src_fp16.add(first * row_bytes) as *const c_void,
                                second * row_bytes,
                            )
                        },
                        "restore_swa_snapshot dspark fp16 part2",
                    )?;
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2d_stream(
                                dst_pos.add(ring_base * 4) as *mut c_void,
                                src_pos.add(first * 4) as *const c_void,
                                second * 4,
                            )
                        },
                        "restore_swa_snapshot dspark pos part2",
                    )?;
                }
            }
        }
        // Promote snapshot to MRU
        if let Some(snap) = snaps.remove(pos) {
            snaps.push_back(snap);
        }
        Ok(true)
    }

    fn allocate_dsv41_comp_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        comp_block_size: usize,
        d_h: usize,
        d_idx: usize,
    ) -> Result<()> {
        let dt = self.effective_kv_dtype();
        let width = d_h + d_idx;
        let storage = match dt {
            engine_core::KvDtype::F32 => KvStorage::F32,
            engine_core::KvDtype::Fp4 | engine_core::KvDtype::Fp8 | engine_core::KvDtype::Int8
                if d_h.is_multiple_of(32) && d_idx.is_multiple_of(32) =>
            {
                KvStorage::Dsv41CompFp4 { d_h, d_idx }
            }
            _ if width.is_multiple_of(2) => KvStorage::F16,
            _ => KvStorage::F32,
        };
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.ring.is_none()
                && l.num_blocks == num_blocks
                && l.block_size == comp_block_size
                && l.num_kv_heads == 1
                && l.head_dim == width
                && l.storage == storage
            {
                return Ok(());
            }
        }
        let row_floats = storage.row_floats(width);
        let alloc_floats = num_blocks * comp_block_size * row_floats;
        let k = DeviceBuffer::zeroed_exact_floats(alloc_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size: comp_block_size,
                    num_blocks,
                    num_kv_heads: 1,
                    head_dim: width,
                    storage,
                    k,
                    ring: None,
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        Ok(())
    }

    fn allocate_dsv41_pending_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        _block_size: usize,
        d_h: usize,
    ) -> Result<()> {
        let mut map = self.dsv41_pending.write().expect("dsv41 pending");
        if let Some(p) = map.get(layer_prefix) {
            if p.num_blocks == num_blocks
                && p.stage.lock().expect("dsv41 pending").row_floats == 2 * d_h
            {
                return Ok(());
            }
        }
        let stage = IdxStageState::new(2 * d_h)?;
        map.insert(
            layer_prefix.to_string(),
            Dsv41PendingLayer {
                num_blocks,
                stage: Arc::new(Mutex::new(stage)),
            },
        );
        Ok(())
    }

    fn allocate_dspark_kv_cache(
        &self,
        stage_prefix: &str,
        max_seqs: usize,
        window: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut map = self.dspark_rings.write().expect("dspark rings");
        if let Some(existing) = map.get(stage_prefix) {
            let rg = existing.lock().expect("dspark ring");
            if rg.window == window && rg.head_dim == head_dim {
                return Ok(());
            }
        }
        let ring = DsparkRingCuda::new(max_seqs, window, head_dim)?;
        map.insert(stage_prefix.to_string(), Arc::new(Mutex::new(ring)));
        Ok(())
    }

    fn dspark_write_kv(
        &self,
        stage_prefix: &str,
        kv: &TensorHandle,
        seq_ids: &[u64],
        positions: &[u32],
    ) -> Result<()> {
        let (n_rows, head_dim) = kv.try_dims2("dspark_write_kv")?;
        if n_rows == 0 {
            return Ok(());
        }
        if seq_ids.len() != n_rows || positions.len() != n_rows {
            return Err(EngineError::InvalidArgument(format!(
                "dspark_write_kv: row count {n_rows} mismatches seq_ids ({}) / positions ({})",
                seq_ids.len(),
                positions.len()
            )));
        }
        let ring_mtx = self
            .dspark_rings
            .read()
            .expect("dspark rings")
            .get(stage_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dspark_write_kv: no DSpark KV cache allocated for {stage_prefix}"
                ))
            })?;
        let mut rg = ring_mtx.lock().expect("dspark ring");
        if rg.head_dim != head_dim {
            return Err(EngineError::TensorShape(format!(
                "dspark_write_kv: expected head_dim={}, got {head_dim}",
                rg.head_dim
            )));
        }
        let mut slots = Vec::with_capacity(n_rows);
        for &sid in seq_ids {
            slots.push(rg.slot_for(sid)? as i32);
        }
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_slots = self.host_input_i32(&slots)?;
        let d_pos = self.host_input_i32(&pos_i32)?;
        let kvb = self.buf(kv)?;
        check(
            unsafe {
                ffi::lk_dspark_write_kv(
                    rg.buf.as_mut_ptr() as *mut u16,
                    rg.slot_pos.as_mut_ptr() as *mut i32,
                    kvb.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    d_pos.as_ptr() as *const i32,
                    n_rows as i32,
                    rg.ring_cap as i32,
                    head_dim as i32,
                )
            },
            "lk_dspark_write_kv",
        )
    }

    fn dspark_block_attention(
        &self,
        stage_prefix: &str,
        q: &TensorHandle,
        k_block: &TensorHandle,
        sinks_weight: &str,
        seq_ids: &[u64],
        anchor_positions: &[u32],
        block_width: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let bsz = seq_ids.len();
        if anchor_positions.len() != bsz {
            return Err(EngineError::InvalidArgument(
                "dspark_block_attention: seq_ids and anchor_positions length mismatch".into(),
            ));
        }
        let bw = bsz * block_width;
        let qb = self.buf(q)?;
        let kb = self.buf(k_block)?;
        let sinks_w = self.weight(sinks_weight)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks_w else {
            return Err(EngineError::MissingWeight(format!("{sinks_weight} (f32)")));
        };
        let ring_mtx = self
            .dspark_rings
            .read()
            .expect("dspark rings")
            .get(stage_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dspark_block_attention: no DSpark KV cache allocated for {stage_prefix}"
                ))
            })?;
        let rg = ring_mtx.lock().expect("dspark ring");
        let slots: Vec<i32> = seq_ids
            .iter()
            .map(|sid| rg.seq_to_slot.get(sid).map(|&s| s as i32).unwrap_or(-1))
            .collect();
        let pos_i32: Vec<i32> = anchor_positions.iter().map(|&p| p as i32).collect();
        let d_slots = self.host_input_i32(&slots)?;
        let d_pos = self.host_input_i32(&pos_i32)?;
        let out = DeviceBuffer::alloc(bw * num_heads * head_dim)?;
        check(
            unsafe {
                ffi::lk_dspark_block_attention(
                    qb.as_ptr(),
                    kb.as_ptr(),
                    rg.buf.as_ptr() as *const u16,
                    rg.slot_pos.as_ptr() as *const i32,
                    sinks.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    bsz as i32,
                    block_width as i32,
                    num_heads as i32,
                    head_dim as i32,
                    rg.window as i32,
                    rg.ring_cap as i32,
                )
            },
            "lk_dspark_block_attention",
        )?;
        Ok(self.tensor(vec![bw, num_heads * head_dim], out))
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        if let Some(n) = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .map(|l| l.num_blocks)
        {
            return Some(n);
        }
        if let Some(p) = self
            .dsv41_pending
            .read()
            .expect("dsv41 pending")
            .get(layer_prefix)
        {
            return Some(p.num_blocks);
        }
        let key = layer_prefix
            .strip_suffix(".indexer")
            .unwrap_or(layer_prefix);
        self.hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(key)
            .map(|l| l.num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
        let mut s = vec![0u8; src_blocks.len() * 4];
        for (i, &b) in src_blocks.iter().enumerate() {
            s[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let mut d = vec![0u8; dst_blocks.len() * 4];
        for (i, &b) in dst_blocks.iter().enumerate() {
            d[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let ds = DeviceBuffer::from_bytes(&s)?;
        let dd = DeviceBuffer::from_bytes(&d)?;
        let kv = self.kv.read().expect("kv");
        for l in kv.values() {
            if l.ring.is_some() {
                continue;
            }
            let row_floats = l.row_floats();
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        l.k.as_mut_ptr(),
                        l.v_ptr_opt(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        l.block_size as i32,
                        row_floats as i32,
                    )
                },
                "kv_copy",
            )?;
        }
        let idx_pools = self.hy4_idx_pools.read().expect("hy4 idx");
        for p in idx_pools.values() {
            let row_floats = p.idx_dim.div_ceil(2);
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        p.pool_f16.as_mut_ptr(),
                        std::ptr::null_mut(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        p.pools_per_block as i32,
                        row_floats as i32,
                    )
                },
                "idx_pool kv_copy",
            )?;
        }
        let qsa_pools = self.qsa_pools.read().expect("qsa pools");
        for p in qsa_pools.values() {
            let row_floats = p.idx_dim.div_ceil(2);
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        p.pooled.as_mut_ptr(),
                        std::ptr::null_mut(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        p.pools_per_block as i32,
                        row_floats as i32,
                    )
                },
                "qsa_pool kv_copy",
            )?;
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        let b = self.buf(t)?;
        // `to_vec` issues a stream-ordered async D2H + sync on `g_stream` only
        // (expert fills on `g_copy_stream` keep overlapping).
        b.to_vec(b.len)
    }

    fn synchronize(&self) {
        flush_pending_cpu_moe();
        unsafe { ffi::lk_cuda_synchronize() };
    }
    fn stats(&self) -> Vec<(String, u64)> {
        let mut out = self
            .expert_tier_stats()
            .map(|(cap, res, hits, misses)| {
                vec![
                    ("tier_slots".into(), cap as u64),
                    ("tier_resident".into(), res as u64),
                    ("tier_hits".into(), hits as u64),
                    ("tier_misses".into(), misses as u64),
                    (
                        "tier_filled".into(),
                        self.expert_tier
                            .lock()
                            .ok()
                            .and_then(|g| {
                                g.as_ref()
                                    .map(|t| t.filled.load(std::sync::atomic::Ordering::Relaxed))
                            })
                            .unwrap_or(0),
                    ),
                    (
                        "cpu_pairs".into(),
                        self.cpu_expert_pairs
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    (
                        "pcie_dec_exp".into(),
                        self.pcie_decode_experts
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    (
                        "pcie_dec_pairs".into(),
                        self.pcie_decode_pairs
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    ("cpu_us_per_layer".into(), {
                        let l = self
                            .cpu_expert_layers
                            .load(std::sync::atomic::Ordering::Relaxed);
                        self.cpu_expert_us
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .checked_div(l)
                            .unwrap_or(0)
                    }),
                ]
            })
            .unwrap_or_default();
        if let Some(hc) = self.host_expert_cache() {
            let st = hc.stats();
            out.push(("ram_tier_slots".into(), st.capacity as u64));
            out.push(("ram_tier_resident".into(), st.resident as u64));
            out.push(("ram_tier_hits".into(), st.hits));
            out.push(("ram_tier_misses".into(), st.misses));
            out.push(("ssd_reads".into(), st.ssd_reads));
            out.push(("ssd_bytes".into(), st.ssd_bytes));
            out.push(("ram_tier_evictions".into(), st.evictions));
        }
        out
    }
    fn register_host_memory(&self, ptr: *const u8, len: usize) -> Result<()> {
        check(
            unsafe { ffi::lk_cuda_host_register(ptr as *mut c_void, len) },
            "host register",
        )?;
        self.host_locked
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    fn begin_step(&self, request_id: u64, input_ids: &[u32]) {
        self.begin_step_tagged(request_id, 0, input_ids);
    }
    fn begin_step_tagged(&self, request_id: u64, tag: u32, input_ids: &[u32]) {
        // Fixed-shape single-sequence steps (`tag == 0`: m=1 decode only;
        // `tag != 0`: m=1..=8 Qwen4 verify/draft) are captured into per-
        // `(request_id, tag, n_tokens)` CUDA graphs.
        let has_moe = self.has_weight("model.layers.0.mlp.experts.0.gate_proj")
            || self.has_weight("blk.0.experts.0.gate")
            || self.has_weight("blk.0.experts.0.blob");
        let fused_packed_moe = has_moe
            && !self.options.host_experts
            && experts_fused_packed(self, "model.layers.0.mlp.experts.0.gate_proj");
        let fused_qwen4_moe = fused_packed_moe
            && (self.has_weight("model.hc_head.down")
                || self.has_weight("model.layers.0.linear_attn.a_log"));
        let len_ok = if tag != 0 && fused_qwen4_moe {
            (1..=8).contains(&input_ids.len())
        } else {
            input_ids.len() == 1
        };
        let ok = len_ok
            && !self.options.disable_graphs
            && !self.has_weight("per_layer_token_embd")
            && (!has_moe || fused_packed_moe);
        if let Err(e) = self
            .graph
            .step_begin_tagged(request_id, tag, input_ids.len(), !ok)
        {
            eprintln!("cuda graph: {e}");
        }
    }
    fn end_step(&self) -> Result<()> {
        self.graph.step_end()
    }
}
