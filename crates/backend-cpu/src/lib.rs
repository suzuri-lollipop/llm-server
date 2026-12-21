//! Pure Rust CPU reference backend.
//!
//! * All arithmetic is FP32 on `Vec<f32>` tensors.
//! * Quantized weights are either dequantized at load time (`AlwaysF32`) or
//!   kept packed and dequantized block-by-block inside the GEMV. Packed
//!   Q8_0/Q4_0/Q4_K rows can additionally go through the C/AVX2 kernels of
//!   `kernels-c` when `use_c_kernels` is set; the logit-equivalence test
//!   checks both paths against each other.
//! * Paged KV cache with `block_tables`/`slot_mapping` semantics identical
//!   to the GPU backends, so the scheduler logic is exercised end-to-end on
//!   the CPU.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, KernelDispatchProfile, Result, RopeType,
    SamplingParams, TensorHandle, WeightData,
};
use rayon::prelude::*;

pub mod kernels;
pub mod sampling;
pub mod weights;

pub use sampling::SmallRng;
pub use weights::{Weight, WeightStorage};

/// Tensor payload type of this backend.
mod hy4;

pub type CpuTensor = Vec<f32>;

/// One layer's paged KV cache: `[num_blocks * block_size, num_kv_heads * head_dim]`.
pub struct KvLayer {
    pub block_size: usize,
    pub num_blocks: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvLayer {
    fn new(num_blocks: usize, block_size: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let slots = num_blocks * block_size;
        let row = num_kv_heads * head_dim;
        Self {
            block_size,
            num_blocks,
            num_kv_heads,
            head_dim,
            k: vec![0f32; slots * row],
            v: vec![0f32; slots * row],
        }
    }

    #[inline]
    fn row(&self, slot: usize) -> std::ops::Range<usize> {
        let row = self.num_kv_heads * self.head_dim;
        slot * row..(slot + 1) * row
    }
}

struct VerifyGdnCpu {
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    k_heads: usize,
    heads: usize,
    dk: usize,
    dv: usize,
}

/// Per-request recurrent state of one layer (DeltaNet state + conv history).
#[derive(Default)]
struct RecurrentLayer {
    layout: Option<(usize, usize, usize, usize)>, // conv_channels, conv_hist, heads, state_dim
    conv: HashMap<u64, Vec<f32>>,
    state: HashMap<u64, Vec<f32>>,
    snap_conv: HashMap<u64, Vec<f32>>,
    snap_state: HashMap<u64, Vec<f32>>,
    verify_conv: HashMap<u64, (Vec<f32>, usize, usize)>, // (x[n, c], hist_rows, c)
    verify_gdn: HashMap<u64, VerifyGdnCpu>,
}

struct QsaCpuLayer {
    block_size: usize,
    num_blocks: usize,
    num_slots: usize,
    idx_dim: usize,
    raw_k: Vec<f32>,
    raw_pos: Vec<u32>,
}

struct DsparkRingCpu {
    window: usize,
    ring_cap: usize,
    head_dim: usize,
    /// Per-sequence `(data [ring_cap * head_dim], slot_pos [ring_cap] init -1)`.
    seqs: HashMap<u64, (Vec<f32>, Vec<i32>)>,
}

#[derive(Clone, Debug)]
pub struct CpuBackendOptions {
    /// Rayon worker threads; `0` = rayon default (logical CPUs).
    pub threads: usize,
    pub storage: WeightStorage,
    /// Use the C/AVX2 kernels from `kernels-c` for packed GEMV.
    pub use_c_kernels: bool,
}

impl Default for CpuBackendOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            storage: WeightStorage::Auto,
            use_c_kernels: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CpuMemoryBreakdown {
    pub weights_bytes: u64,
    pub moe_bytes: u64,
    pub engram_bytes: u64,
    pub drafter_bytes: u64,
    pub kv_bytes: u64,
}

pub struct CpuBackend {
    weights: RwLock<HashMap<String, Arc<Weight>>>,
    kv: RwLock<HashMap<String, Arc<RwLock<KvLayer>>>>,
    kv_dtype: RwLock<engine_core::KvDtype>,
    dsv41_comp_dims: RwLock<HashMap<String, (usize, usize)>>,
    dspark_rings: Mutex<HashMap<String, DsparkRingCpu>>,
    qsa_raw: Mutex<HashMap<String, QsaCpuLayer>>,
    recurrent: Mutex<HashMap<String, RecurrentLayer>>,
    spec_recording: Mutex<HashSet<u64>>,
    pub options: CpuBackendOptions,
    rng: Mutex<SmallRng>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new(CpuBackendOptions::default())
    }
}

/// Symmetric grouped-64 INT8 quantize/dequantize round-trip (matches CUDA's
/// grouped-64 INT8 KV layout with FP32 scales `amax / 127.0`).
pub(crate) fn quantize_group64_i8_roundtrip(slice: &mut [f32]) {
    for chunk in slice.as_chunks_mut::<64>().0 {
        let mut amax = 0.0f32;
        for &v in chunk.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let scale = amax / 127.0;
        let inv = 127.0 / amax;
        for v in chunk.iter_mut() {
            let q = (*v * inv).round_ties_even().clamp(-127.0, 127.0);
            *v = q * scale;
        }
    }
}

/// Symmetric grouped-64 INT8 quantize/dequantize round-trip with FP16 scales
/// (matches CUDA's `StdInt8` KV layout `[int8_t q[row_len] | __half scale[row_len/64]]`).
pub(crate) fn quantize_group64_i8_f16scale_roundtrip(slice: &mut [f32]) {
    for chunk in slice.as_chunks_mut::<64>().0 {
        let mut amax = 0.0f32;
        for &v in chunk.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let scale =
            gguf::dequant::f16_to_f32(f32_to_f16_rn((amax / 127.0).clamp(-65504.0, 65504.0)));
        let inv = 127.0 / amax;
        for v in chunk.iter_mut() {
            let q = (*v * inv).round_ties_even().clamp(-127.0, 127.0);
            *v = q * scale;
        }
    }
}

/// Round-trip a slice through IEEE-754 binary16 (matching CUDA `__float2half_rn`).
pub(crate) fn roundtrip_f16_slice(slice: &mut [f32]) {
    for v in slice.iter_mut() {
        let clamped = v.clamp(-65504.0, 65504.0);
        *v = gguf::dequant::f16_to_f32(f32_to_f16_rn(clamped));
    }
}

/// Convert `f32` to OCP FP8 `E4M3fn` with saturation (matching CUDA `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)`).
#[inline]
pub fn f32_to_e4m3_sat(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits >= 0x43e0_0000 {
        return sign | 0x7e;
    }
    if abs_bits < 0x3c80_0000 {
        let scaled = f32::from_bits(abs_bits) * 512.0;
        let q = scaled.round_ties_even() as u8;
        return sign | q;
    }
    let exp_unbiased = ((abs_bits >> 23) as i32) - 127;
    let exp_f8 = (exp_unbiased + 7) as u32;
    let m_full = abs_bits & 0x007f_ffff;
    let mant_3 = m_full >> 20;
    let rem = m_full & 0x000f_ffff;
    let half = 0x0008_0000;
    let mut base = (exp_f8 << 3) | mant_3;
    if rem > half || (rem == half && (base & 1) != 0) {
        base += 1;
    }
    if base >= 0x7f {
        base = 0x7e;
    }
    sign | (base as u8)
}

/// Decode OCP FP8 `E4M3fn` byte to `f32`.
#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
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

/// Round-trip a slice through OCP FP8 `E4M3fn` (matching CUDA `StdFp8` / unscaled `MlaFp8`).
pub(crate) fn roundtrip_e4m3_slice(slice: &mut [f32]) {
    for v in slice.iter_mut() {
        *v = e4m3_to_f32(f32_to_e4m3_sat(*v));
    }
}

/// Power-of-two group-128 E4M3 scale matching `fp8_ds_mla` (`2^ceil(log2(clamp(amax / 448, 1e-4, 1e30)))`).
#[inline]
pub(crate) fn fp8_group128_pow2_scale(amax: f32) -> f32 {
    const INV_448: f32 = 1.0 / 448.0;
    let raw = if amax.is_finite() {
        (amax * INV_448).clamp(1e-4, 1e30)
    } else {
        1.0
    };
    f32::from_bits((raw.to_bits() + 0x007f_ffff) & 0x7f80_0000)
}

/// Round-trip a slice through block-128 power-of-two scaled OCP FP8 `E4M3fn` (matching CUDA 656 B `MlaFp8`).
pub(crate) fn quantize_group128_e4m3_roundtrip(slice: &mut [f32]) {
    for chunk in slice.as_chunks_mut::<128>().0 {
        let amax = chunk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let sc = fp8_group128_pow2_scale(amax);
        let inv = f32::from_bits(0x7f00_0000 - sc.to_bits());
        for x in chunk.iter_mut() {
            *x = e4m3_to_f32(f32_to_e4m3_sat(*x * inv)) * sc;
        }
    }
}

#[inline]
fn roundtrip_std_kv_row(row: &mut [f32], kv_dtype: engine_core::KvDtype, hd: usize) {
    if kv_dtype == engine_core::KvDtype::Int8 && hd.is_multiple_of(64) {
        quantize_group64_i8_f16scale_roundtrip(row);
    } else if kv_dtype == engine_core::KvDtype::Fp8 && hd.is_multiple_of(16) {
        roundtrip_e4m3_slice(row);
    } else if kv_dtype == engine_core::KvDtype::F16 {
        roundtrip_f16_slice(row);
    }
}

#[inline]
fn f32_to_f16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let round = (m >> shift)
            + u32::from(
                (m & (half * 2 - 1)) > half
                    || ((m & (half * 2 - 1)) == half && ((m >> shift) & 1) != 0),
            );
        return sign | (round as u16);
    }
    let half = 1u32 << 12;
    let rem = frac & 0x1fff;
    let mant = (frac >> 13) + u32::from(rem > half || (rem == half && ((frac >> 13) & 1) != 0));
    if mant >= 0x400 {
        let ne = e + 1;
        if ne >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((ne as u16) << 10);
    }
    sign | ((e as u16) << 10) | (mant as u16)
}

/// Physical cores of the machine: logical CPUs divided by the SMT width
/// from `/sys/devices/system/cpu/cpu0/topology/thread_siblings_list` (Linux),
/// else the logical count. GEMV work is AVX2-bound, so SMT siblings only
/// contend for the cores: the default pool uses one thread per physical core.
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_os = "linux")]
    {
        use std::collections::HashSet;
        if let Ok(list) =
            std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
        {
            let siblings: HashSet<u32> = list
                .split(',')
                .filter_map(|part| {
                    part.trim()
                        .split_once('-')
                        .and_then(|(a, b)| Some(a.parse().ok()?..=b.parse().ok()?))
                        .map(|r| r.into_iter().collect::<Vec<_>>())
                        .or_else(|| part.trim().parse().ok().map(|v| vec![v]))
                })
                .flatten()
                .collect();
            if !siblings.is_empty() {
                return (logical / siblings.len()).max(1);
            }
        }
    }
    logical
}

impl CpuBackend {
    pub fn new(options: CpuBackendOptions) -> Self {
        let threads = if options.threads > 0 {
            options.threads
        } else {
            physical_cores()
        };
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
        Self {
            weights: RwLock::new(HashMap::new()),
            kv: RwLock::new(HashMap::new()),
            kv_dtype: RwLock::new(engine_core::KvDtype::Auto),
            dsv41_comp_dims: RwLock::new(HashMap::new()),
            dspark_rings: Mutex::new(HashMap::new()),
            qsa_raw: Mutex::new(HashMap::new()),
            recurrent: Mutex::new(HashMap::new()),
            spec_recording: Mutex::new(HashSet::new()),
            options,
            rng: Mutex::new(SmallRng::new(SmallRng::seed_from_entropy())),
        }
    }

    pub fn weight(&self, prefix: &str) -> Result<Arc<Weight>> {
        self.weights
            .read()
            .expect("weights poisoned")
            .get(prefix)
            .cloned()
            .ok_or_else(|| EngineError::MissingWeight(prefix.to_string()))
    }

    pub fn memory_breakdown(&self) -> CpuMemoryBreakdown {
        let mut out = CpuMemoryBreakdown::default();
        if let Ok(weights) = self.weights.read() {
            for (name, w) in weights.iter() {
                let bytes = w.nbytes() as u64;
                if name == "per_layer_token_embd" || name.ends_with("ple_table") {
                    out.engram_bytes += bytes;
                } else if name.starts_with("dspark.")
                    || name.starts_with("dfly.")
                    || name.starts_with("mtp.")
                {
                    out.drafter_bytes += bytes;
                } else if name.contains(".experts.") || name.contains(".mlp.experts.") {
                    out.moe_bytes += bytes;
                } else {
                    out.weights_bytes += bytes;
                }
            }
        }
        if let Ok(kv) = self.kv.read() {
            for (name, layer) in kv.iter() {
                if let Ok(l) = layer.read() {
                    let bytes = ((l.k.len() + l.v.len()) as u64) * 4;
                    if name.starts_with("mtp.") {
                        out.drafter_bytes += bytes;
                    } else {
                        out.kv_bytes += bytes;
                    }
                }
            }
        }
        if let Ok(qsa) = self.qsa_raw.lock() {
            for q in qsa.values() {
                out.kv_bytes += ((q.raw_k.len() + q.raw_pos.len()) as u64) * 4;
            }
        }
        if let Ok(rec) = self.recurrent.lock() {
            for r in rec.values() {
                let floats: usize = r.conv.values().map(Vec::len).sum::<usize>()
                    + r.state.values().map(Vec::len).sum::<usize>()
                    + r.snap_conv.values().map(Vec::len).sum::<usize>()
                    + r.snap_state.values().map(Vec::len).sum::<usize>()
                    + r.verify_conv
                        .values()
                        .map(|(x, _, _)| x.len())
                        .sum::<usize>()
                    + r.verify_gdn
                        .values()
                        .map(|g| g.k.len() + g.v.len() + g.g.len() + g.beta.len())
                        .sum::<usize>();
                out.kv_bytes += (floats as u64) * 4;
            }
        }
        if let Ok(rings) = self.dspark_rings.lock() {
            for ring in rings.values() {
                for (data, slot_pos) in ring.seqs.values() {
                    out.drafter_bytes += ((data.len() + slot_pos.len()) as u64) * 4;
                }
            }
        }
        out
    }

    pub(crate) fn effective_kv_dtype(&self) -> engine_core::KvDtype {
        static ENV_KV_F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENV_KV_F32.get_or_init(|| std::env::var_os("LK_KV_F32").is_some()) {
            return engine_core::KvDtype::F32;
        }
        let configured = *self.kv_dtype.read().expect("kv_dtype");
        if configured != engine_core::KvDtype::Auto {
            return configured;
        }
        static ENV_KV_DTYPE: std::sync::OnceLock<Option<engine_core::KvDtype>> =
            std::sync::OnceLock::new();
        if let Some(dt) = *ENV_KV_DTYPE.get_or_init(|| {
            std::env::var("LK_KV_DTYPE")
                .ok()
                .and_then(|v| engine_core::KvDtype::parse(&v).ok())
        }) {
            return dt;
        }
        engine_core::KvDtype::Auto
    }

    pub fn weight_types(&self) -> HashMap<String, engine_core::QuantType> {
        self.weights
            .read()
            .expect("weights poisoned")
            .iter()
            .map(|(k, v)| (k.clone(), v.dtype()))
            .collect()
    }

    /// Dequantized copy of a weight (reference computations in tests).
    pub fn weight_f32(&self, prefix: &str) -> Option<Vec<f32>> {
        let w = self.weight(prefix).ok()?;
        let mut out = vec![0f32; w.rows() * w.cols()];
        let mut scratch = vec![0f32; w.cols()];
        for r in 0..w.rows() {
            out[r * w.cols()..(r + 1) * w.cols()].copy_from_slice(w.row_f32(r, &mut scratch));
        }
        Some(out)
    }

    /// Total bytes of weight storage.
    pub fn weight_bytes(&self) -> usize {
        self.weights
            .read()
            .expect("weights poisoned")
            .values()
            .map(|w| w.nbytes())
            .sum()
    }

    /// Reset all KV caches to zero (keeps the allocation).
    pub fn clear_kv(&self) {
        for layer in self.kv.read().expect("kv poisoned").values() {
            let mut l = layer.write().expect("layer poisoned");
            l.k.iter_mut().for_each(|x| *x = 0.0);
            l.v.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    fn tensor<'a>(&self, t: &'a TensorHandle) -> Result<&'a CpuTensor> {
        t.expect_payload::<CpuTensor>(self.name())
    }

    /// `x[m,k] @ W[n,k]^T` with packed/f32 dispatch.
    fn matmul(&self, x: &[f32], m: usize, k: usize, w: &Weight, n: usize, out: &mut [f32]) {
        match w {
            Weight::F32 { data, .. } => kernels::matmul_f32(x, m, k, data, n, out),
            Weight::Packed {
                dtype, cols, data, ..
            } => {
                let cols = *cols;
                if self.options.use_c_kernels && kernels_c::has_kernel(*dtype) {
                    let bs = dtype.block_size();
                    let bpb = dtype.bytes_per_block().unwrap();
                    let nb = cols / bs;
                    kernels::matmul_with(x, m, k, n, out, |col, xi| {
                        let src = &data[col * nb * bpb..(col + 1) * nb * bpb];
                        match dtype {
                            engine_core::QuantType::Q8_0 => unsafe {
                                kernels_c::gemv_q8_0_avx2(src, xi)
                            },
                            engine_core::QuantType::Q4_0 => unsafe {
                                kernels_c::gemv_q4_0_avx2(src, xi)
                            },
                            engine_core::QuantType::Q4K => unsafe {
                                kernels_c::gemv_q4_k_avx2(src, xi)
                            },
                            engine_core::QuantType::Q5K => unsafe {
                                kernels_c::gemv_q5_k_avx2(src, xi)
                            },
                            engine_core::QuantType::Q6K => unsafe {
                                kernels_c::gemv_q6_k_avx2(src, xi)
                            },
                            engine_core::QuantType::Mxfp4 => unsafe {
                                kernels_c::gemv_mxfp4_avx2(src, xi)
                            },
                            engine_core::QuantType::Iq4Nl => unsafe {
                                kernels_c::gemv_iq4_nl_avx2(src, xi)
                            },
                            engine_core::QuantType::Nvfp4 => kernels_c::gemv_nvfp4_avx2(src, xi),
                            _ => unreachable!("kernel listed as available"),
                        }
                    });
                } else {
                    kernels::matmul_packed(x, m, k, n, out, |col, buf| {
                        w.dequant_row_into(col, buf);
                    });
                }
            }
        }
    }

    fn linear_impl(&self, x: &TensorHandle, prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let (m, k) = x.try_dims2(prefix)?;
        let n = w.rows();
        if w.cols() != k {
            return Err(EngineError::WeightShape {
                prefix: prefix.to_string(),
                expected: vec![k],
                got: vec![w.cols()],
            });
        }
        let xi = self.tensor(x)?;
        let mut out = vec![0f32; m * n];
        self.matmul(xi, m, k, &w, n, &mut out);
        Ok(TensorHandle::matrix(m, n, Arc::new(out)))
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device_description(&self) -> String {
        let threads = rayon::current_num_threads();
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        format!(
            "cpu (rayon threads={threads}, avx2={avx2}, c_kernels={})",
            self.options.use_c_kernels
        )
    }

    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()> {
        let w = Weight::from_weight_data(&weight, self.options.storage)?;
        self.weights
            .write()
            .expect("weights poisoned")
            .insert(prefix.to_string(), Arc::new(w));
        Ok(())
    }

    fn has_weight(&self, prefix: &str) -> bool {
        self.weights
            .read()
            .expect("weights poisoned")
            .contains_key(prefix)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>> {
        self.weights
            .read()
            .expect("weights poisoned")
            .get(prefix)
            .map(|w| vec![w.rows(), w.cols()])
    }

    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let hidden = w.cols();
        let mut out = vec![0f32; input_ids.len() * hidden];
        let mut scratch = vec![0f32; hidden];
        for (i, &id) in input_ids.iter().enumerate() {
            if id as usize >= w.rows() {
                return Err(EngineError::InvalidArgument(format!(
                    "token id {id} out of vocab ({} rows in {prefix})",
                    w.rows()
                )));
            }
            out[i * hidden..(i + 1) * hidden].copy_from_slice(w.row_f32(id as usize, &mut scratch));
        }
        Ok(TensorHandle::matrix(input_ids.len(), hidden, Arc::new(out)))
    }

    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        _profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.linear_impl(input, weight_prefix)
    }

    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let prefix = if self.has_weight("lm_head") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        self.linear(hidden, prefix, profile)
    }

    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle> {
        let w = self.weight(weight_prefix)?;
        let Weight::F32 { data, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{weight_prefix} (norm weights must be f32)"
            )));
        };
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols != data.len() {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![cols],
                got: vec![data.len()],
            });
        }
        let mut out = vec![0f32; rows * cols];
        kernels::rmsnorm_rows(x, rows, cols, data, eps, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} not divisible by head_dim {head_dim}"
            )));
        }
        let n_heads = cols / head_dim;
        let w = self.weight(weight_prefix)?;
        let Weight::F32 { data, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{weight_prefix} (norm weights must be f32)"
            )));
        };
        if data.len() != head_dim {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![head_dim],
                got: vec![data.len()],
            });
        }
        let mut out = vec![0f32; rows * cols];
        kernels::rmsnorm_rows(x, rows * n_heads, head_dim, data, eps, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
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
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2("rope")?;
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        if positions.len() != rows {
            return Err(EngineError::TensorShape(format!(
                "rope: {} positions for {rows} tokens",
                positions.len()
            )));
        }
        if rot_dim > head_dim || rot_dim % 2 != 0 {
            return Err(EngineError::TensorShape(format!(
                "rope: rot_dim {rot_dim} for head_dim {head_dim}"
            )));
        }
        if head_dim == 0 || cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "rope: {cols} cols not divisible by head_dim {head_dim}"
            )));
        }
        if rope_type == RopeType::None {
            return Ok(TensorHandle::matrix(rows, cols, Arc::new(x.clone())));
        }
        let n_heads = cols / head_dim;
        let mut out = x.clone();
        out.par_chunks_exact_mut(cols)
            .zip(positions)
            .for_each(|(row, &pos)| {
                kernels::rope_row(row, n_heads, head_dim, pos, theta, rope_type, rot_dim);
            });
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (x, y) = (self.tensor(a)?, self.tensor(b)?);
        if x.len() != y.len() {
            return Err(EngineError::TensorShape(format!(
                "add: {} vs {}",
                x.len(),
                y.len()
            )));
        }
        let mut out = vec![0f32; x.len()];
        kernels::add(x, y, &mut out);
        Ok(TensorHandle::new(a.shape().to_vec(), Arc::new(out)))
    }

    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (_, cols) = input.try_dims2("gather_rows")?;
        let mut out = Vec::with_capacity(rows.len() * cols);
        for &r in rows {
            let r = r as usize;
            if r * cols + cols > x.len() {
                return Err(EngineError::TensorShape(format!(
                    "gather_rows: row {r} out of range"
                )));
            }
            out.extend_from_slice(&x[r * cols..(r + 1) * cols]);
        }
        Ok(TensorHandle::matrix(rows.len(), cols, Arc::new(out)))
    }

    fn alloc_uninit_matrix(&self, rows: usize, cols: usize) -> Result<TensorHandle> {
        Ok(TensorHandle::matrix(
            rows,
            cols,
            Arc::new(vec![0.0f32; rows * cols]),
        ))
    }

    fn copy_rows_into(
        &self,
        dst: TensorHandle,
        dst_row_offset: usize,
        src: &TensorHandle,
    ) -> Result<TensorHandle> {
        let (dst_rows, dst_cols) = dst.try_dims2("copy_rows_into dst")?;
        let (src_rows, src_cols) = src.try_dims2("copy_rows_into src")?;
        if dst_cols != src_cols || dst_row_offset + src_rows > dst_rows {
            return Err(EngineError::TensorShape(format!(
                "copy_rows_into: dst=[{dst_rows}, {dst_cols}] offset={dst_row_offset} src=[{src_rows}, {src_cols}]"
            )));
        }
        let d = self.tensor(&dst)?;
        let s = self.tensor(src)?;
        let mut out = d.to_vec();
        let start = dst_row_offset * dst_cols;
        out[start..start + src_rows * dst_cols].copy_from_slice(&s[..src_rows * dst_cols]);
        Ok(TensorHandle::matrix(dst_rows, dst_cols, Arc::new(out)))
    }

    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        Ok(TensorHandle::new(
            x.shape().to_vec(),
            Arc::new(v.iter().map(|a| kernels::silu(*a)).collect::<Vec<f32>>()),
        ))
    }

    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (x, y) = (self.tensor(a)?, self.tensor(b)?);
        if x.len() != y.len() {
            return Err(EngineError::TensorShape(format!(
                "mul: {} vs {}",
                x.len(),
                y.len()
            )));
        }
        let mut out = vec![0f32; x.len()];
        for i in 0..out.len() {
            out[i] = x[i] * y[i];
        }
        Ok(TensorHandle::new(a.shape().to_vec(), Arc::new(out)))
    }

    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let out: Vec<f32> = v.iter().map(|a| 1.0 / (1.0 + (-a).exp())).collect();
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let out: Vec<f32> = v.iter().map(|a| a * s).collect();
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn gdn_log_decay(
        &self,
        alpha: &TensorHandle,
        dt_bias: &TensorHandle,
        a_log: &TensorHandle,
    ) -> Result<TensorHandle> {
        let a = self.tensor(alpha)?;
        let dt = self.tensor(dt_bias)?;
        let al = self.tensor(a_log)?;
        let h = dt.len();
        if al.len() != h || h == 0 || a.len() % h != 0 {
            return Err(EngineError::TensorShape(format!(
                "gdn_log_decay: alpha {} elements, dt_bias {h}, a_log {}",
                a.len(),
                al.len()
            )));
        }
        let out: Vec<f32> = a
            .chunks_exact(h)
            .flat_map(|row| {
                row.iter().zip(dt.iter().zip(al.iter())).map(|(x, (d, l))| {
                    let v = x + d;
                    l * if v > 20.0 { v } else { (1.0 + v.exp()).ln() }
                })
            })
            .collect();
        Ok(TensorHandle::new(alpha.shape().to_vec(), Arc::new(out)))
    }

    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let s = self.tensor(scale)?;
        let (m, n) = x.try_dims2("mul_rows")?;
        if s.len() == m {
            let mut out = vec![0f32; v.len()];
            for i in 0..m {
                for c in 0..n {
                    out[i * n + c] = v[i * n + c] * s[i];
                }
            }
            Ok(TensorHandle::matrix(m, n, Arc::new(out)))
        } else if s.len() == v.len() {
            Ok(TensorHandle::matrix(
                m,
                n,
                Arc::new(v.iter().zip(s).map(|(a, b)| a * b).collect::<Vec<f32>>()),
            ))
        } else {
            Err(EngineError::TensorShape(format!(
                "mul_rows: scale len {} for {m}x{n}",
                s.len()
            )))
        }
    }

    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle> {
        let (g, u) = (self.tensor(gate)?, self.tensor(up)?);
        if g.len() != u.len() {
            return Err(EngineError::TensorShape(format!(
                "silu_mul: {} vs {}",
                g.len(),
                u.len()
            )));
        }
        let mut out = vec![0f32; g.len()];
        kernels::silu_mul(g, u, &mut out);
        Ok(TensorHandle::new(gate.shape().to_vec(), Arc::new(out)))
    }

    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let qv = self.tensor(q)?;
        let kv = self.tensor(k)?;
        let vv = self.tensor(v)?;
        let (n_tokens, q_cols) = q.try_dims2("attention q")?;
        let (n_kv, kv_cols) = k.try_dims2("attention k")?;
        if n_kv != n_tokens || vv.len() != kv.len() {
            return Err(EngineError::TensorShape(
                "attention: q/k/v token counts differ".into(),
            ));
        }
        let layer_arc = self
            .kv
            .read()
            .expect("kv poisoned")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "attention: no KV cache allocated for {layer_prefix}"
                ))
            })?;
        let mut layer = layer_arc.write().expect("layer poisoned");
        let hd = layer.head_dim;
        let n_heads = q_cols / hd;
        let n_kv_heads = layer.num_kv_heads;
        if kv_cols != n_kv_heads * hd {
            return Err(EngineError::TensorShape(format!(
                "attention: k has {kv_cols} cols, cache expects {}",
                n_kv_heads * hd
            )));
        }
        let bs = layer.block_size;
        let attn = ctx.attention_metadata();
        if attn.slot_mapping.len() != n_tokens {
            return Err(EngineError::TensorShape(format!(
                "attention: {} slots for {n_tokens} tokens",
                attn.slot_mapping.len()
            )));
        }
        let row_len = n_kv_heads * hd;
        let kv_dtype = self.effective_kv_dtype();
        // 1) write new K/V directly into their target slots (O(n_tokens) instead of scanning entire pool)
        {
            let total_slots = layer.num_blocks * bs;
            let KvLayer {
                k: kbuf, v: vbuf, ..
            } = &mut *layer;
            for (t, &slot) in attn.slot_mapping.iter().enumerate() {
                if slot < 0 || (slot as usize) >= total_slots {
                    return Err(EngineError::InvalidArgument(format!(
                        "attention: slot {slot} out of range ({total_slots})"
                    )));
                }
                let s = slot as usize;
                let r = s * row_len..(s + 1) * row_len;
                let kd = &mut kbuf[r.clone()];
                let vd = &mut vbuf[r];
                kd.copy_from_slice(&kv[t * row_len..(t + 1) * row_len]);
                vd.copy_from_slice(&vv[t * row_len..(t + 1) * row_len]);
                roundtrip_std_kv_row(kd, kv_dtype, hd);
                roundtrip_std_kv_row(vd, kv_dtype, hd);
            }
        }
        // 2) attend (fast path for n_tokens == 1 avoids Rayon overhead on small contexts
        //    and parallelizes across heads on long contexts; exact same p=0..=pos sum order)
        let mut out = vec![0f32; n_tokens * q_cols];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = n_heads / n_kv_heads;
        if n_tokens == 1 {
            let seq = (0..attn.num_seqs())
                .find(|&s| (attn.cu_seqlens_q[s] as usize) < (attn.cu_seqlens_q[s + 1] as usize))
                .unwrap_or(0);
            let q_start = attn.cu_seqlens_q[seq] as usize;
            let kv_len = attn.seq_lens[seq] as usize;
            let n_new = attn.cu_seqlens_q[seq + 1] as usize - q_start;
            let pos = kv_len - n_new;
            let table = &attn.block_tables[seq * attn.max_blocks_per_seq..];
            let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
            let work = n_heads * (pos + 1) * hd;
            if work < kernels::SERIAL_ELEMS {
                let mut scores = vec![0f32; pos + 1];
                for h in 0..n_heads {
                    let kvh = h / group;
                    let qrow = &qv[h * hd..(h + 1) * hd];
                    for (p, sc) in scores.iter_mut().enumerate() {
                        let r = layer.row(slot_of(p));
                        let kr = &layer.k[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        *sc = kernels::dot_f32(qrow, kr) * scale;
                    }
                    kernels::softmax_in_place(&mut scores);
                    let o = &mut out[h * hd..(h + 1) * hd];
                    for (p, &prob) in scores.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(p));
                        let vr = &layer.v[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        for d in 0..hd {
                            o[d] += prob * vr[d];
                        }
                    }
                }
            } else {
                out.par_chunks_exact_mut(hd).enumerate().for_each(|(h, o)| {
                    let kvh = h / group;
                    let qrow = &qv[h * hd..(h + 1) * hd];
                    let mut scores = vec![0f32; pos + 1];
                    for (p, sc) in scores.iter_mut().enumerate() {
                        let r = layer.row(slot_of(p));
                        let kr = &layer.k[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        *sc = kernels::dot_f32(qrow, kr) * scale;
                    }
                    kernels::softmax_in_place(&mut scores);
                    for (p, &prob) in scores.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(p));
                        let vr = &layer.v[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        for d in 0..hd {
                            o[d] += prob * vr[d];
                        }
                    }
                });
            }
            return Ok(TensorHandle::matrix(n_tokens, q_cols, Arc::new(out)));
        }
        // Token -> (sequence, index within the sequence's new tokens).
        let mut tok_seq: Vec<(usize, usize)> = vec![(0, 0); n_tokens];
        for seq in 0..attn.num_seqs() {
            let (qs, qe) = (
                attn.cu_seqlens_q[seq] as usize,
                attn.cu_seqlens_q[seq + 1] as usize,
            );
            for (j, t) in (qs..qe).enumerate() {
                if t < n_tokens {
                    tok_seq[t] = (seq, j);
                }
            }
        }
        let max_seq = attn.max_seq_len.max(1);
        out.par_chunks_exact_mut(q_cols)
            .zip(&tok_seq)
            .for_each(|(orow, &(seq, j))| {
                let q_start = attn.cu_seqlens_q[seq] as usize;
                let t = q_start + j;
                let kv_len = attn.seq_lens[seq] as usize;
                let n_new = attn.cu_seqlens_q[seq + 1] as usize - q_start;
                let pos = kv_len - n_new + j; // causal: attend to 0..=pos
                let table = &attn.block_tables[seq * attn.max_blocks_per_seq..];
                let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
                let mut scores = vec![0f32; max_seq];
                for h in 0..n_heads {
                    let kvh = h / group;
                    let qrow = &qv[t * q_cols + h * hd..t * q_cols + (h + 1) * hd];
                    for (p, sc) in scores.iter_mut().enumerate().take(pos + 1) {
                        let r = layer.row(slot_of(p));
                        let kr = &layer.k[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        *sc = kernels::dot_f32(qrow, kr) * scale;
                    }
                    kernels::softmax_in_place(&mut scores[..=pos]);
                    let o = &mut orow[h * hd..(h + 1) * hd];
                    o.iter_mut().for_each(|x| *x = 0.0);
                    for (p, &prob) in scores.iter().enumerate().take(pos + 1) {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(p));
                        let vr = &layer.v[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        for d in 0..hd {
                            o[d] += prob * vr[d];
                        }
                    }
                }
            });
        Ok(TensorHandle::matrix(n_tokens, q_cols, Arc::new(out)))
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
        let qv = self.tensor(q)?;
        let kv = self.tensor(k)?;
        let vv = self.tensor(v)?;
        let qiv = self.tensor(q_idx)?;
        let krv = self.tensor(k_raw)?;
        let (n_tokens, q_cols) = q.try_dims2("attention_qsa q")?;
        let (n_kv, kv_cols) = k.try_dims2("attention_qsa k")?;
        let (n_qi, qi_cols) = q_idx.try_dims2("attention_qsa q_idx")?;
        let (n_kr, idx_dim) = k_raw.try_dims2("attention_qsa k_raw")?;
        if n_kv != n_tokens || vv.len() != kv.len() || n_qi != n_tokens || n_kr != n_tokens {
            return Err(EngineError::TensorShape(
                "attention_qsa: token counts differ".into(),
            ));
        }
        if kpool < 2
            || !top_k.is_multiple_of(kpool)
            || idx_dim == 0
            || !qi_cols.is_multiple_of(idx_dim)
        {
            return Err(EngineError::TensorShape(format!(
                "attention_qsa: invalid geometry kpool={kpool} top_k={top_k} qi_cols={qi_cols} idx_dim={idx_dim}"
            )));
        }
        let idx_heads = qi_cols / idx_dim;
        let knorm_w = self.weight(idx_k_norm)?;
        let Weight::F32 { data: knorm, .. } = &*knorm_w else {
            return Err(EngineError::MissingWeight(format!(
                "{idx_k_norm} (norm weights must be f32)"
            )));
        };
        if knorm.len() != idx_dim {
            return Err(EngineError::WeightShape {
                prefix: idx_k_norm.into(),
                expected: vec![idx_dim],
                got: vec![knorm.len()],
            });
        }
        let layer_arc = self
            .kv
            .read()
            .expect("kv poisoned")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "attention_qsa: no KV cache allocated for {layer_prefix}"
                ))
            })?;
        let mut layer = layer_arc.write().expect("layer poisoned");
        let hd = layer.head_dim;
        let n_heads = q_cols / hd;
        let n_kv_heads = layer.num_kv_heads;
        if kv_cols != n_kv_heads * hd {
            return Err(EngineError::TensorShape(format!(
                "attention_qsa: k has {kv_cols} cols, cache expects {}",
                n_kv_heads * hd
            )));
        }
        let bs = layer.block_size;
        let num_slots = layer.num_blocks * bs;
        let attn = ctx.attention_metadata();
        if attn.slot_mapping.len() != n_tokens || positions.len() != n_tokens {
            return Err(EngineError::TensorShape(format!(
                "attention_qsa: slots {} positions {} for {n_tokens} tokens",
                attn.slot_mapping.len(),
                positions.len()
            )));
        }
        let mut tok_seq: Vec<(usize, usize)> = vec![(0, 0); n_tokens];
        for seq in 0..attn.num_seqs() {
            let (qs, qe) = (
                attn.cu_seqlens_q[seq] as usize,
                attn.cu_seqlens_q[seq + 1] as usize,
            );
            for (j, t) in (qs..qe).enumerate() {
                if t < n_tokens {
                    tok_seq[t] = (seq, j);
                }
            }
        }
        let row_len = n_kv_heads * hd;
        let kv_dtype = self.effective_kv_dtype();
        // 1) write new K/V into their slots
        {
            let mut token_at_slot = vec![usize::MAX; num_slots];
            for (t, &slot) in attn.slot_mapping.iter().enumerate() {
                token_at_slot[slot as usize] = t;
            }
            let kv = &kv[..];
            let vv = &vv[..];
            let KvLayer {
                k: kbuf, v: vbuf, ..
            } = &mut *layer;
            kbuf.par_chunks_exact_mut(row_len)
                .zip(vbuf.par_chunks_exact_mut(row_len))
                .enumerate()
                .for_each(|(slot, (kd, vd))| match token_at_slot[slot] {
                    usize::MAX => {}
                    t => {
                        kd.copy_from_slice(&kv[t * row_len..(t + 1) * row_len]);
                        vd.copy_from_slice(&vv[t * row_len..(t + 1) * row_len]);
                        roundtrip_std_kv_row(kd, kv_dtype, hd);
                        roundtrip_std_kv_row(vd, kv_dtype, hd);
                    }
                });
        }
        // 2) write raw indexer keys + positions and compute completed pooled keys per sequence
        let keep_pools = top_k / kpool;
        let inv_kpool = 1.0f32 / kpool as f32;
        let rot_dim = rope_dim.min(idx_dim);
        let seq_pooled: Vec<Vec<f32>> = {
            let mut map = self.qsa_raw.lock().expect("qsa_raw poisoned");
            let ql = map
                .entry(layer_prefix.to_string())
                .or_insert_with(|| QsaCpuLayer {
                    block_size: bs,
                    num_blocks: num_slots / bs.max(1),
                    num_slots,
                    idx_dim,
                    raw_k: vec![0f32; num_slots * idx_dim],
                    raw_pos: vec![0u32; num_slots],
                });
            if ql.num_slots != num_slots || ql.idx_dim != idx_dim || ql.block_size != bs {
                *ql = QsaCpuLayer {
                    block_size: bs,
                    num_blocks: num_slots / bs.max(1),
                    num_slots,
                    idx_dim,
                    raw_k: vec![0f32; num_slots * idx_dim],
                    raw_pos: vec![0u32; num_slots],
                };
            }
            for t in 0..n_tokens {
                let slot = attn.slot_mapping[t] as usize;
                ql.raw_k[slot * idx_dim..(slot + 1) * idx_dim]
                    .copy_from_slice(&krv[t * idx_dim..(t + 1) * idx_dim]);
                ql.raw_pos[slot] = positions[t];
            }
            let mut per_seq = Vec::with_capacity(attn.num_seqs());
            for seq in 0..attn.num_seqs() {
                let kv_len = attn.seq_lens[seq] as usize;
                let n_pools = kv_len / kpool;
                if n_pools <= keep_pools {
                    per_seq.push(Vec::new());
                    continue;
                }
                let table = &attn.block_tables[seq * attn.max_blocks_per_seq..];
                let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
                let mut pooled = vec![0f32; n_pools * idx_dim];
                let mut tmp = vec![0f32; idx_dim];
                for b in 0..n_pools {
                    tmp.fill(0.0);
                    for m in 0..kpool {
                        let s = slot_of(b * kpool + m);
                        let src = &ql.raw_k[s * idx_dim..(s + 1) * idx_dim];
                        for d in 0..idx_dim {
                            tmp[d] += src[d];
                        }
                    }
                    for v in &mut tmp {
                        *v *= inv_kpool;
                    }
                    let dst = &mut pooled[b * idx_dim..(b + 1) * idx_dim];
                    kernels::rmsnorm_rows(&tmp, 1, idx_dim, knorm, rms_norm_eps, dst);
                    let first_pos = ql.raw_pos[slot_of(b * kpool)];
                    kernels::rope_row(
                        dst,
                        1,
                        idx_dim,
                        first_pos,
                        rope_theta,
                        engine_core::RopeType::NeoX,
                        rot_dim,
                    );
                    roundtrip_f16_slice(dst);
                }
                per_seq.push(pooled);
            }
            per_seq
        };
        // 3) attend (dense when n_pools <= keep_pools, QSA top-k pools + tail otherwise)
        let mut out = vec![0f32; n_tokens * q_cols];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = n_heads / n_kv_heads;
        out.par_chunks_exact_mut(q_cols)
            .zip(&tok_seq)
            .for_each(|(orow, &(seq, j))| {
                let q_start = attn.cu_seqlens_q[seq] as usize;
                let t = q_start + j;
                let kv_len = attn.seq_lens[seq] as usize;
                let n_new = attn.cu_seqlens_q[seq + 1] as usize - q_start;
                let pos = kv_len - n_new + j;
                let n_vis = pos + 1;
                let n_pools = n_vis / kpool;
                let table = &attn.block_tables[seq * attn.max_blocks_per_seq..];
                let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
                let sel_cells: Vec<usize> = if n_pools <= keep_pools {
                    (0..n_vis).collect()
                } else {
                    let pooled = &seq_pooled[seq];
                    let mut pscores: Vec<(f32, usize)> = (0..n_pools)
                        .map(|b| {
                            let prow = &pooled[b * idx_dim..(b + 1) * idx_dim];
                            let mut s = 0f32;
                            for h in 0..idx_heads {
                                let qh = &qiv[(t * idx_heads + h) * idx_dim
                                    ..(t * idx_heads + h + 1) * idx_dim];
                                let dot = kernels::dot_f32(qh, prow);
                                if dot > 0.0 {
                                    s += dot;
                                }
                            }
                            (s, b)
                        })
                        .collect();
                    pscores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let mut cells = Vec::with_capacity(top_k + kpool);
                    for &(_, b) in pscores.iter().take(keep_pools) {
                        for m in 0..kpool {
                            cells.push(b * kpool + m);
                        }
                    }
                    for p in n_pools * kpool..n_vis {
                        cells.push(p);
                    }
                    cells
                };
                let mut scores = vec![0f32; sel_cells.len()];
                for h in 0..n_heads {
                    let kvh = h / group;
                    let qrow = &qv[t * q_cols + h * hd..t * q_cols + (h + 1) * hd];
                    for (idx, &p) in sel_cells.iter().enumerate() {
                        let r = layer.row(slot_of(p));
                        let kr = &layer.k[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        scores[idx] = kernels::dot_f32(qrow, kr) * scale;
                    }
                    kernels::softmax_in_place(&mut scores);
                    let o = &mut orow[h * hd..(h + 1) * hd];
                    o.iter_mut().for_each(|x| *x = 0.0);
                    for (idx, &prob) in scores.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(sel_cells[idx]));
                        let vr = &layer.v[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        for d in 0..hd {
                            o[d] += prob * vr[d];
                        }
                    }
                }
            });
        Ok(TensorHandle::matrix(n_tokens, q_cols, Arc::new(out)))
    }

    fn rmsnorm_plain(&self, input: &TensorHandle, eps: f32) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2("rmsnorm_plain")?;
        let ones = vec![1f32; cols];
        let mut out = vec![0f32; rows * cols];
        kernels::rmsnorm_rows(x, rows, cols, &ones, eps, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let xa = self.tensor(a)?;
        let xb = self.tensor(b)?;
        let (ra, ca) = a.try_dims2("concat a")?;
        let (rb, cb) = b.try_dims2("concat b")?;
        if ra != rb {
            return Err(EngineError::TensorShape(format!(
                "concat_cols: {ra} and {rb} rows"
            )));
        }
        let out = hy4::concat(xa, xb, ra, ca, cb);
        Ok(TensorHandle::matrix(ra, ca + cb, Arc::new(out)))
    }

    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle> {
        if data.len() != rows * cols {
            return Err(EngineError::TensorShape(format!(
                "from_host: {} values for {rows}x{cols}",
                data.len()
            )));
        }
        Ok(TensorHandle::matrix(rows, cols, Arc::new(data)))
    }

    fn add_bias(&self, x: &TensorHandle, bias_prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(bias_prefix)?;
        let Weight::F32 { data, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{bias_prefix} (a bias must be f32)"
            )));
        };
        let xv = self.tensor(x)?;
        let (rows, cols) = x.try_dims2(bias_prefix)?;
        if cols != data.len() {
            return Err(EngineError::WeightShape {
                prefix: bias_prefix.to_string(),
                expected: vec![cols],
                got: vec![data.len()],
            });
        }
        let mut out = xv.clone();
        out.par_chunks_exact_mut(cols)
            .for_each(|r| r.iter_mut().zip(data).for_each(|(v, b)| *v += b));
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn silu_mul_clamped(
        &self,
        gate: &TensorHandle,
        up: &TensorHandle,
        limit: f32,
    ) -> Result<TensorHandle> {
        let g = self.tensor(gate)?;
        let u = self.tensor(up)?;
        let (rows, cols) = gate.try_dims2("silu_mul_clamped")?;
        if u.len() != g.len() {
            return Err(EngineError::TensorShape(
                "silu_mul_clamped: gate and up differ in size".into(),
            ));
        }
        let mut out = vec![0f32; g.len()];
        hy4::silu_mul_clamped(g, u, limit, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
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
        let sinks = self
            .weight_f32(sinks_prefix)
            .ok_or_else(|| EngineError::MissingWeight(sinks_prefix.to_string()))?;
        hy4::mla_attention(
            self,
            q,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            &sinks,
            window,
            selected,
        )
    }

    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        _profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        hy4::moe_blob(self, input, prefix, topk_ids, topk_weights, limit)
    }

    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()> {
        hy4::kv_write_rows(self, layer_prefix, rows, slots)
    }

    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle> {
        hy4::kv_read_rows(self, layer_prefix, slots)
    }

    fn dsv41_round_indexer_q(&self, iq: &TensorHandle, d_idx: usize) -> Result<TensorHandle> {
        if matches!(
            self.effective_kv_dtype(),
            engine_core::KvDtype::Fp4 | engine_core::KvDtype::Int8
        ) && d_idx.is_multiple_of(32)
        {
            let mut vals = self.tensor(iq)?.to_vec();
            gguf::dequant::roundtrip_mxfp4_slice(&mut vals);
            return Ok(TensorHandle::new(iq.shape().to_vec(), Arc::new(vals)));
        }
        Ok(iq.clone())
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
        let sinks = self
            .weight_f32(sinks_prefix)
            .ok_or_else(|| EngineError::MissingWeight(sinks_prefix.to_string()))?;
        hy4::dsv41_single_kv_attention(
            self,
            q,
            k_raw,
            raw_layer_prefix,
            &sinks,
            window,
            comp_prefix,
            comp_selected,
            ctx,
        )
    }

    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let x = self.tensor(router_logits)?;
        let (rows, e) = router_logits.try_dims2("router")?;
        if k == 0 || k > e {
            return Err(EngineError::InvalidArgument(format!(
                "top-k={k} invalid for {e} experts"
            )));
        }
        let per_row: Vec<(Vec<u32>, Vec<f32>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut idx: Vec<usize> = (0..e).collect();
                idx.select_nth_unstable_by(k - 1, |&a, &b| x[r * e + b].total_cmp(&x[r * e + a]));
                idx.truncate(k);
                idx.sort_unstable_by(|&a, &b| x[r * e + b].total_cmp(&x[r * e + a]));
                let max = x[r * e + idx[0]];
                let exps: Vec<f32> = idx.iter().map(|&i| (x[r * e + i] - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let weights = if normalize {
                    exps.iter().map(|v| v / sum).collect::<Vec<f32>>()
                } else {
                    // softmax over all experts restricted to the selected k
                    let total: f32 = (0..e).map(|i| (x[r * e + i] - max).exp()).sum();
                    exps.iter().map(|v| v / total).collect::<Vec<f32>>()
                };
                (idx.iter().map(|&i| i as u32).collect(), weights)
            })
            .collect();
        let mut ids = Vec::with_capacity(rows * k);
        let mut weights = Vec::with_capacity(rows * k);
        for (i, w) in per_row {
            ids.extend(i);
            weights.extend(w);
        }
        Ok((ids, weights))
    }

    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        _profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (m, hidden) = input.try_dims2("moe")?;
        let k = topk_ids.len() / m.max(1);
        if k == 0 || topk_weights.len() != topk_ids.len() {
            return Err(EngineError::InvalidArgument(
                "moe: topk ids/weights do not match input".into(),
            ));
        }
        let num_experts = topk_ids
            .iter()
            .copied()
            .max()
            .map(|e| e as usize + 1)
            .unwrap_or(0);
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
        for t in 0..m {
            for j in 0..k {
                let e = topk_ids[t * k + j] as usize;
                by_expert[e].push((t, topk_weights[t * k + j]));
            }
        }
        // experts run concurrently (one task each, projections nested); the
        // weighted sums are reduced serially because experts share token rows
        type Contribution = Option<(Vec<(usize, f32)>, Vec<f32>)>;
        let contributions: Vec<Contribution> = by_expert
            .into_par_iter()
            .enumerate()
            .map(|(e, members)| -> Result<Contribution> {
                if members.is_empty() {
                    return Ok(None);
                }
                let gate = self.weight(&format!("{prefix}.{e}.gate_proj"))?;
                let up = self.weight(&format!("{prefix}.{e}.up_proj"))?;
                let down = self.weight(&format!("{prefix}.{e}.down_proj"))?;
                let n = members.len();
                let mut xe = vec![0f32; n * hidden];
                for (i, &(t, _)) in members.iter().enumerate() {
                    xe[i * hidden..(i + 1) * hidden]
                        .copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
                }
                let ff = gate.rows();
                let mut g = vec![0f32; n * ff];
                let mut u = vec![0f32; n * ff];
                self.matmul(&xe, n, hidden, &gate, ff, &mut g);
                self.matmul(&xe, n, hidden, &up, ff, &mut u);
                let mut act = vec![0f32; n * ff];
                kernels::silu_mul(&g, &u, &mut act);
                let mut d = vec![0f32; n * hidden];
                self.matmul(&act, n, ff, &down, hidden, &mut d);
                Ok(Some((members, d)))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = vec![0f32; m * hidden];
        for (members, d) in contributions.into_iter().flatten() {
            for (i, &(t, w)) in members.iter().enumerate() {
                for c in 0..hidden {
                    out[t * hidden + c] += w * d[i * hidden + c];
                }
            }
        }
        Ok(TensorHandle::matrix(m, hidden, Arc::new(out)))
    }

    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>> {
        let x = self.tensor(logits)?;
        let (rows, cols) = logits.try_dims2("argmax")?;
        Ok((0..rows)
            .into_par_iter()
            .map(|r| sampling::argmax(&x[r * cols..(r + 1) * cols]))
            .collect())
    }

    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let x = self.tensor(logits)?;
        let (rows, cols) = logits.try_dims2("logits")?;
        if rows != num_seqs || params.len() != num_seqs {
            return Err(EngineError::InvalidArgument(format!(
                "sample: {num_seqs} sequences expected, got {rows} rows and {} param sets",
                params.len()
            )));
        }
        let mut tokens = vec![0u32; num_seqs];
        for r in 0..num_seqs {
            let mut rng = SmallRng::new(
                params[r]
                    .seed
                    .unwrap_or_else(|| self.rng.lock().expect("rng").next_u64()),
            );
            tokens[r] = sampling::sample(&x[r * cols..(r + 1) * cols], &params[r], &mut rng);
        }
        Ok(tokens)
    }

    fn verify_speculative_tokens(
        &self,
        logits: &TensorHandle,
        specs: &[engine_core::SpecVerifyRowSpec],
    ) -> Result<Vec<engine_core::SpecVerifyRowOut>> {
        let x = self.tensor(logits)?;
        let (rows, cols) = logits.try_dims2("verify_speculative_tokens")?;
        if rows != specs.len() {
            return Err(EngineError::InvalidArgument(format!(
                "verify_speculative_tokens: {rows} rows vs {} specs",
                specs.len()
            )));
        }
        let mut out = Vec::with_capacity(rows);
        for (r, spec) in specs.iter().enumerate() {
            let mut rng = SmallRng::new(
                spec.params
                    .seed
                    .unwrap_or_else(|| self.rng.lock().expect("rng").next_u64()),
            );
            out.push(sampling::verify_speculative_row(
                &x[r * cols..(r + 1) * cols],
                spec,
                &mut rng,
            ));
        }
        Ok(out)
    }

    fn reshape(&self, x: &TensorHandle, rows: usize, cols: usize) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        if v.len() != rows * cols {
            return Err(EngineError::TensorShape(format!(
                "reshape: {} into {rows}x{cols}",
                v.len()
            )));
        }
        Ok(TensorHandle::matrix(rows, cols, Arc::new(v.clone())))
    }

    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        let v = self.tensor(x)?;
        let (rows, cols) = x.try_dims2("split_cols")?;
        if a > cols {
            return Err(EngineError::TensorShape(format!(
                "split_cols: {a} > {cols}"
            )));
        }
        let mut left = Vec::with_capacity(rows * a);
        let mut right = Vec::with_capacity(rows * (cols - a));
        for r in 0..rows {
            left.extend_from_slice(&v[r * cols..r * cols + a]);
            right.extend_from_slice(&v[r * cols + a..(r + 1) * cols]);
        }
        Ok((
            TensorHandle::matrix(rows, a, Arc::new(left)),
            TensorHandle::matrix(rows, cols - a, Arc::new(right)),
        ))
    }

    fn repeat_groups(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let (rows, n) = x.try_dims2("repeat_groups")?;
        let mut out = vec![0f32; rows * groups * n];
        for t in 0..rows {
            for g in 0..groups {
                out[t * groups * n + g * n..t * groups * n + (g + 1) * n]
                    .copy_from_slice(&v[t * n..(t + 1) * n]);
            }
        }
        Ok(TensorHandle::matrix(rows, groups * n, Arc::new(out)))
    }

    fn l2norm_groups(&self, x: &TensorHandle, groups: usize, eps: f32) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let rows = x.shape().first().copied().unwrap_or(1);
        if groups == 0 || v.len() % (rows * groups) != 0 {
            return Err(EngineError::TensorShape("l2norm_groups: bad groups".into()));
        }
        let n = v.len() / rows / groups;
        let mut out = v.clone();
        for r in 0..rows * groups {
            let g = &mut out[r * n..(r + 1) * n];
            let norm = g.iter().map(|a| a * a).sum::<f32>().sqrt();
            let inv = 1.0 / norm.max(eps);
            for a in g.iter_mut() {
                *a *= inv;
            }
        }
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        let (v, sv) = (self.tensor(x)?, self.tensor(s)?);
        let rows = x.shape().first().copied().unwrap_or(1);
        if groups == 0 || v.len() % (rows * groups) != 0 || sv.len() != rows * groups {
            return Err(EngineError::TensorShape(
                "mul_group_scale: shape mismatch".into(),
            ));
        }
        let n = v.len() / rows / groups;
        let mut out = v.clone();
        for r in 0..rows * groups {
            let sc = sv[r];
            for a in &mut out[r * n..(r + 1) * n] {
                *a *= sc;
            }
        }
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        let (av, bv) = (self.tensor(a)?, self.tensor(b)?);
        let rows = a.shape().first().copied().unwrap_or(1);
        if av.len() != bv.len() || groups == 0 || av.len() % (rows * groups) != 0 {
            return Err(EngineError::TensorShape("ple_gate: shape mismatch".into()));
        }
        let n = av.len() / rows / groups;
        let mut out = vec![0f32; rows * groups];
        for r in 0..rows * groups {
            let s: f32 = av[r * n..(r + 1) * n]
                .iter()
                .zip(&bv[r * n..(r + 1) * n])
                .map(|(x, y)| x * y)
                .sum::<f32>()
                / (n as f32).sqrt();
            // copysign(sqrt(max(|s|, 1e-6)), s); sign(0) = +1 as in the reference
            let mag = s.abs().max(1e-6).sqrt();
            let sign = if s < 0.0 { -1.0 } else { 1.0 };
            out[r] = 1.0 / (1.0 + (-sign * mag).exp());
        }
        Ok(TensorHandle::matrix(rows, groups, Arc::new(out)))
    }

    fn rmsnorm_groups(
        &self,
        x: &TensorHandle,
        gamma_prefix: &str,
        groups: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let total = v.len();
        let rows = x.shape().first().copied().unwrap_or(1);
        if groups == 0 || total % (rows * groups) != 0 {
            return Err(EngineError::TensorShape(format!(
                "rmsnorm_groups: {total} elements, {groups} groups"
            )));
        }
        let n = total / rows / groups;
        let g = self.weight(gamma_prefix)?;
        let Weight::F32 { data: gamma, .. } = &*g else {
            return Err(EngineError::MissingWeight(format!("{gamma_prefix} (f32)")));
        };
        if gamma.len() != n * groups {
            return Err(EngineError::WeightShape {
                prefix: gamma_prefix.to_string(),
                expected: vec![n * groups],
                got: vec![gamma.len()],
            });
        }
        // x is [T, G, n]: row r = t*G + g uses gamma[g*n..]
        let mut out = vec![0f32; total];
        use rayon::prelude::*;
        out.par_chunks_exact_mut(n).enumerate().for_each(|(r, o)| {
            let xr = &v[r * n..(r + 1) * n];
            let gg = (r % groups) * n;
            let ss: f32 = xr.iter().map(|a| a * a).sum::<f32>() / n as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            for i in 0..n {
                o[i] = xr[i] * inv * gamma[gg + i];
            }
        });
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn group_mean(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let rows = x.shape().first().copied().unwrap_or(1);
        if groups == 0 || v.len() % (rows * groups) != 0 {
            return Err(EngineError::TensorShape(format!(
                "group_mean: shape {:?}",
                x.shape()
            )));
        }
        let n = v.len() / rows / groups;
        let mut out = vec![0f32; rows * n];
        for t in 0..rows {
            for g in 0..groups {
                let src = &v[(t * groups + g) * n..(t * groups + g + 1) * n];
                let dst = &mut out[t * n..(t + 1) * n];
                for i in 0..n {
                    dst[i] += src[i] / groups as f32;
                }
            }
        }
        Ok(TensorHandle::matrix(rows, n, Arc::new(out)))
    }

    fn add_grouped_scale(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        w: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        let (r, b, s) = (self.tensor(res)?, self.tensor(block)?, self.tensor(w)?);
        let rows = block.shape().first().copied().unwrap_or(1);
        let n = b.len() / rows.max(1);
        if r.len() != rows * groups * n || s.len() != rows * groups {
            return Err(EngineError::TensorShape(format!(
                "add_grouped_scale: {:?} {:?} {:?}",
                res.shape(),
                block.shape(),
                w.shape()
            )));
        }
        let mut out = r.clone();
        for t in 0..rows {
            for g in 0..groups {
                let wv = s[t * groups + g];
                let dst = &mut out[(t * groups + g) * n..(t * groups + g + 1) * n];
                for i in 0..n {
                    dst[i] += b[t * n + i] * wv;
                }
            }
        }
        Ok(TensorHandle::new(res.shape().to_vec(), Arc::new(out)))
    }

    fn allocate_recurrent_state(
        &self,
        layer_prefix: &str,
        conv_channels: usize,
        conv_hist: usize,
        state_heads: usize,
        state_dim: usize,
    ) -> Result<()> {
        let mut rec = self.recurrent.lock().expect("recurrent");
        let l = rec.entry(layer_prefix.to_string()).or_default();
        if l.layout
            .is_some_and(|p| p != (conv_channels, conv_hist, state_heads, state_dim))
        {
            l.conv.clear();
            l.state.clear();
        }
        l.layout = Some((conv_channels, conv_hist, state_heads, state_dim));
        Ok(())
    }

    fn reset_recurrent_state(&self, request_id: u64) {
        self.spec_recording
            .lock()
            .expect("spec")
            .remove(&request_id);
        let mut rec = self.recurrent.lock().expect("recurrent");
        for l in rec.values_mut() {
            l.conv.remove(&request_id);
            l.state.remove(&request_id);
            l.snap_conv.remove(&request_id);
            l.snap_state.remove(&request_id);
            l.verify_conv.remove(&request_id);
            l.verify_gdn.remove(&request_id);
        }
        let mut dr = self.dspark_rings.lock().expect("dspark_rings");
        for ring in dr.values_mut() {
            ring.seqs.remove(&request_id);
        }
    }

    fn begin_recurrent_spec_verify(&self, request_id: u64) -> Result<()> {
        let mut rec = self.recurrent.lock().expect("recurrent");
        for l in rec.values_mut() {
            if let Some(c) = l.conv.get(&request_id) {
                l.snap_conv.insert(request_id, c.clone());
            } else {
                l.snap_conv.remove(&request_id);
            }
            if let Some(s) = l.state.get(&request_id) {
                l.snap_state.insert(request_id, s.clone());
            } else {
                l.snap_state.remove(&request_id);
            }
            l.verify_conv.remove(&request_id);
            l.verify_gdn.remove(&request_id);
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
        for l in rec.values_mut() {
            let vconv = l.verify_conv.remove(&request_id);
            let vgdn = l.verify_gdn.remove(&request_id);
            if n_keep >= n_total {
                continue;
            }
            if let Some((vx, hist, c)) = vconv {
                let mut padded = l
                    .snap_conv
                    .get(&request_id)
                    .cloned()
                    .unwrap_or_else(|| vec![0f32; hist * c]);
                padded.extend_from_slice(&vx[..n_keep * c]);
                let keep_from = padded.len() - hist * c;
                l.conv.insert(request_id, padded[keep_from..].to_vec());
            }
            if let Some(vg) = vgdn {
                let mut st = l
                    .snap_state
                    .get(&request_id)
                    .cloned()
                    .unwrap_or_else(|| vec![0f32; vg.heads * vg.dv * vg.dk]);
                let (k_heads, heads, dk, dv) = (vg.k_heads, vg.heads, vg.dk, vg.dv);
                st.par_chunks_exact_mut(dv * dk)
                    .enumerate()
                    .for_each(|(h, s)| {
                        let kh = h % k_heads;
                        let mut delta = vec![0f32; dv];
                        for t in 0..n_keep {
                            let kt = &vg.k[(t * k_heads + kh) * dk..(t * k_heads + kh + 1) * dk];
                            let vt = &vg.v[(t * heads + h) * dv..(t * heads + h + 1) * dv];
                            let decay = vg.g[t * heads + h].exp();
                            let b = vg.beta[t * heads + h];
                            for x in s.iter_mut() {
                                *x *= decay;
                            }
                            for j in 0..dv {
                                let row = &s[j * dk..(j + 1) * dk];
                                let sum: f32 = row.iter().zip(kt).map(|(a, b)| a * b).sum();
                                delta[j] = (vt[j] - sum) * b;
                            }
                            for j in 0..dv {
                                let row = &mut s[j * dk..(j + 1) * dk];
                                for i in 0..dk {
                                    row[i] += kt[i] * delta[j];
                                }
                            }
                        }
                    });
                l.state.insert(request_id, st);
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
        let v = self.tensor(x)?;
        let (rows, c) = x.try_dims2("conv1d")?;
        let w = self.weight(weight_prefix)?;
        // the weight is stored HF-style as [channels, taps]
        let (c_w, k) = (w.rows(), w.cols());
        if c_w != c {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![c],
                got: vec![c_w],
            });
        }
        let hist = (k - 1) * dilation;
        let mut scratch = vec![0f32; k];
        let mut kern: Vec<f32> = Vec::with_capacity(k * c); // [tap][channel]
        let mut by_channel = vec![0f32; c * k];
        for ch in 0..c {
            by_channel[ch * k..(ch + 1) * k].copy_from_slice(w.row_f32(ch, &mut scratch));
        }
        for kk in 0..k {
            for ch in 0..c {
                kern.push(by_channel[ch * k + kk]);
            }
        }
        let mut rec = self.recurrent.lock().expect("recurrent");
        let layer = rec.entry(layer_prefix.to_string()).or_default();
        let mut out = vec![0f32; rows * c];
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let recording = self.spec_recording.lock().expect("spec").contains(&id);
            if recording {
                layer
                    .verify_conv
                    .insert(id, (v[start * c..end * c].to_vec(), hist, c));
            }
            let history = layer
                .conv
                .entry(id)
                .or_insert_with(|| vec![0f32; hist * c])
                .clone();
            let n = end - start;
            let mut padded = Vec::with_capacity((hist + n) * c);
            padded.extend_from_slice(&history);
            padded.extend_from_slice(&v[start * c..end * c]);
            for t in 0..n {
                let o = &mut out[(start + t) * c..(start + t + 1) * c];
                for kk in 0..k {
                    let src_t = hist + t - (k - 1 - kk) * dilation;
                    let kr = &kern[kk * c..(kk + 1) * c];
                    let xr = &padded[src_t * c..(src_t + 1) * c];
                    for ch in 0..c {
                        o[ch] += kr[ch] * xr[ch];
                    }
                }
            }
            let keep_from = padded.len() - hist * c;
            layer.conv.insert(id, padded[keep_from..].to_vec());
        }
        Ok(TensorHandle::matrix(rows, c, Arc::new(out)))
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
        let (qv, kv, vv, gv, bv) = (
            self.tensor(q)?,
            self.tensor(k)?,
            self.tensor(v)?,
            self.tensor(g)?,
            self.tensor(beta)?,
        );
        // q/k are [T, Hk*D] and v is [T, Hv*D]; beta/g are [T, Hv]; the
        // per-head state is [dv, dk]. The V heads are in tiled order: V head
        // j pairs with key head j % Hk (Hv is a multiple of Hk).
        let (rows, qcols) = q.try_dims2("gdn q")?;
        let (vrows, vcols) = v.try_dims2("gdn v")?;
        let heads = bv.len() / rows.max(1);
        let dv = vcols / heads.max(1);
        let k_heads = qcols.checked_div(dv).unwrap_or(0);
        if heads == 0
            || k_heads == 0
            || qcols != k_heads * dv
            || vrows != rows
            || vcols != heads * dv
            || heads % k_heads != 0
        {
            return Err(EngineError::TensorShape(format!(
                "gated_delta_net: q {qcols} cols, v {vcols} cols, beta {} elems",
                bv.len()
            )));
        }
        let (dk, dv) = (qcols / k_heads, dv);
        let mut rec = self.recurrent.lock().expect("recurrent");
        let layer = rec.entry(layer_prefix.to_string()).or_default();
        let scale = 1.0 / (dk as f32).sqrt();
        // one task per head: the heads share nothing, and every head walks
        // its sequence in token order
        use rayon::prelude::*;
        let mut out = vec![0f32; rows * heads * dv];
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let recording = self.spec_recording.lock().expect("spec").contains(&id);
            if recording {
                layer.verify_gdn.insert(
                    id,
                    VerifyGdnCpu {
                        k: kv[start * k_heads * dk..end * k_heads * dk].to_vec(),
                        v: vv[start * heads * dv..end * heads * dv].to_vec(),
                        g: gv[start * heads..end * heads].to_vec(),
                        beta: bv[start * heads..end * heads].to_vec(),
                        k_heads,
                        heads,
                        dk,
                        dv,
                    },
                );
            }
            let mut st: Vec<f32> = layer
                .state
                .remove(&id)
                .unwrap_or_else(|| vec![0f32; heads * dv * dk]);
            // head-major outputs, gathered into [T, H, D] below
            let mut ho = vec![0f32; heads * (end - start) * dv];
            st.par_chunks_exact_mut(dv * dk)
                .zip(ho.par_chunks_exact_mut((end - start) * dv))
                .enumerate()
                .for_each(|(h, (s, ho))| {
                    let kh = h % k_heads;
                    let mut delta = vec![0f32; dv];
                    for (i, t) in (start..end).enumerate() {
                        let qt = &qv[(t * k_heads + kh) * dk..(t * k_heads + kh + 1) * dk];
                        let kt = &kv[(t * k_heads + kh) * dk..(t * k_heads + kh + 1) * dk];
                        let vt = &vv[(t * heads + h) * dv..(t * heads + h + 1) * dv];
                        let decay = gv[t * heads + h].exp();
                        let b = bv[t * heads + h];
                        // 1) decay the whole state first (ggml ops.cpp / Maya SPEC 5.4)
                        for x in s.iter_mut() {
                            *x *= decay;
                        }
                        // 2) delta from the DECAYED state, all rows before any update
                        for j in 0..dv {
                            let row = &s[j * dk..(j + 1) * dk];
                            let sum: f32 = row.iter().zip(kt).map(|(a, b)| a * b).sum();
                            delta[j] = (vt[j] - sum) * b;
                        }
                        // 3) rank-1 update
                        for j in 0..dv {
                            let row = &mut s[j * dk..(j + 1) * dk];
                            for i in 0..dk {
                                row[i] += kt[i] * delta[j];
                            }
                        }
                        let o = &mut ho[i * dv..(i + 1) * dv];
                        for j in 0..dv {
                            let row = &s[j * dk..(j + 1) * dk];
                            o[j] = row.iter().zip(qt).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                    }
                });
            for (i, t) in (start..end).enumerate() {
                for h in 0..heads {
                    let o = &mut out[(t * heads + h) * dv..(t * heads + h + 1) * dv];
                    o.copy_from_slice(&ho[(h * (end - start) + i) * dv..][..dv]);
                }
            }
            layer.state.insert(id, st);
        }
        Ok(TensorHandle::matrix(rows, heads * dv, Arc::new(out)))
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
        let mut kv = self.kv.write().expect("kv poisoned");
        if let Some(existing) = kv.get(layer_prefix) {
            let l = existing.read().expect("layer poisoned");
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
            {
                return Ok(());
            }
        }
        kv.insert(
            layer_prefix.to_string(),
            Arc::new(RwLock::new(KvLayer::new(
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            ))),
        );
        self.qsa_raw.lock().expect("qsa_raw").remove(layer_prefix);
        Ok(())
    }

    fn allocate_dsv41_comp_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        comp_block_size: usize,
        d_h: usize,
        d_idx: usize,
    ) -> Result<()> {
        self.dsv41_comp_dims
            .write()
            .expect("dsv41_comp_dims")
            .insert(layer_prefix.to_string(), (d_h, d_idx));
        self.allocate_kv_cache(layer_prefix, num_blocks, comp_block_size, 1, d_h + d_idx)
    }

    fn allocate_dspark_kv_cache(
        &self,
        stage_prefix: &str,
        _max_seqs: usize,
        window: usize,
        head_dim: usize,
    ) -> Result<()> {
        let ring_cap = (window + 64).next_power_of_two();
        self.dspark_rings.lock().expect("dspark_rings").insert(
            stage_prefix.to_string(),
            DsparkRingCpu {
                window,
                ring_cap,
                head_dim,
                seqs: HashMap::new(),
            },
        );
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
        if seq_ids.len() != n_rows || positions.len() != n_rows {
            return Err(EngineError::InvalidArgument(format!(
                "dspark_write_kv: row count {n_rows} mismatches seq_ids ({}) / positions ({})",
                seq_ids.len(),
                positions.len()
            )));
        }
        let kv_f = self.tensor(kv)?;
        let mut rings = self.dspark_rings.lock().expect("dspark_rings");
        let ring = rings.get_mut(stage_prefix).ok_or_else(|| {
            EngineError::Backend(format!(
                "dspark_write_kv: no DSpark KV cache allocated for {stage_prefix}"
            ))
        })?;
        if ring.head_dim != head_dim {
            return Err(EngineError::TensorShape(format!(
                "dspark_write_kv: expected head_dim={}, got {head_dim}",
                ring.head_dim
            )));
        }
        let cap = ring.ring_cap;
        for i in 0..n_rows {
            let sid = seq_ids[i];
            let pos = positions[i] as usize;
            let entry = ring
                .seqs
                .entry(sid)
                .or_insert_with(|| (vec![0.0f32; cap * head_dim], vec![-1i32; cap]));
            let slot = pos % cap;
            let dst = &mut entry.0[slot * head_dim..(slot + 1) * head_dim];
            dst.copy_from_slice(&kv_f[i * head_dim..(i + 1) * head_dim]);
            entry.1[slot] = pos as i32;
        }
        Ok(())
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
        let q_f = self.tensor(q)?;
        let kb_f = self.tensor(k_block)?;
        if q.shape() != [bw, num_heads * head_dim] || k_block.shape() != [bw, head_dim] {
            return Err(EngineError::TensorShape(format!(
                "dspark_block_attention: expected q=[{bw}, {}] k_block=[{bw}, {head_dim}], got q={:?} k_block={:?}",
                num_heads * head_dim,
                q.shape(),
                k_block.shape()
            )));
        }
        let sinks = self
            .weight_f32(sinks_weight)
            .ok_or_else(|| EngineError::MissingWeight(sinks_weight.to_string()))?;
        if sinks.len() < num_heads {
            return Err(EngineError::Format(format!(
                "dspark_block_attention: {sinks_weight} has {} entries, need {num_heads}",
                sinks.len()
            )));
        }
        let rings = self.dspark_rings.lock().expect("dspark_rings");
        let ring = rings.get(stage_prefix).ok_or_else(|| {
            EngineError::Backend(format!(
                "dspark_block_attention: no DSpark KV cache allocated for {stage_prefix}"
            ))
        })?;
        let window = ring.window;
        let cap = ring.ring_cap;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; bw * num_heads * head_dim];

        for bi in 0..bsz {
            let sid = seq_ids[bi];
            let p_anchor = anchor_positions[bi] as usize;
            let p_lo = p_anchor.saturating_sub(window);
            let seq_ring = ring.seqs.get(&sid);
            for r in 0..block_width {
                let row = bi * block_width + r;
                for h in 0..num_heads {
                    let q_slice = &q_f[(row * num_heads + h) * head_dim..][..head_dim];
                    let mut m = sinks[h];
                    let mut l = 1.0f32;
                    let mut acc = vec![0.0f32; head_dim];

                    // 1. Attend over valid target-injected ring rows `[max(0, P - W) .. P)`.
                    if let Some((rdata, rpos)) = seq_ring {
                        for p in p_lo..p_anchor {
                            let slot = p % cap;
                            if rpos[slot] != p as i32 {
                                continue;
                            }
                            let k = &rdata[slot * head_dim..(slot + 1) * head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q_slice[d] * k[d];
                            }
                            let s = dot * scale;
                            let m_new = m.max(s);
                            let alpha = (m - m_new).exp();
                            let beta = (s - m_new).exp();
                            l = l * alpha + beta;
                            for d in 0..head_dim {
                                acc[d] = acc[d] * alpha + beta * k[d];
                            }
                            m = m_new;
                        }
                    }

                    // 2. Attend non-causally over all `W` block rows of sequence `bi`.
                    for r2 in 0..block_width {
                        let k = &kb_f[(bi * block_width + r2) * head_dim..][..head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_slice[d] * k[d];
                        }
                        let s = dot * scale;
                        let m_new = m.max(s);
                        let alpha = (m - m_new).exp();
                        let beta = (s - m_new).exp();
                        l = l * alpha + beta;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + beta * k[d];
                        }
                        m = m_new;
                    }

                    let inv_l = 1.0f32 / l;
                    let out_slice = &mut out[(row * num_heads + h) * head_dim..][..head_dim];
                    for d in 0..head_dim {
                        out_slice[d] = acc[d] * inv_l;
                    }
                }
            }
        }
        Ok(TensorHandle::matrix(
            bw,
            num_heads * head_dim,
            Arc::new(out),
        ))
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        self.kv
            .read()
            .expect("kv poisoned")
            .get(layer_prefix)
            .map(|l| l.read().expect("layer").num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
        if src_blocks.len() != dst_blocks.len() {
            return Err(EngineError::InvalidArgument(
                "kv_copy_blocks: src/dst length mismatch".into(),
            ));
        }
        for layer in self.kv.read().expect("kv poisoned").values() {
            let mut l = layer.write().expect("layer poisoned");
            let bs = l.block_size;
            let rows_per_block = bs * l.num_kv_heads * l.head_dim;
            for (&s, &d) in src_blocks.iter().zip(dst_blocks) {
                if s < 0 || d < 0 || (s as usize) >= l.num_blocks || (d as usize) >= l.num_blocks {
                    return Err(EngineError::InvalidArgument(format!(
                        "kv_copy_blocks: {s} -> {d} out of range"
                    )));
                }
                let src = (s as usize) * rows_per_block..((s as usize) + 1) * rows_per_block;
                let dst = (d as usize) * rows_per_block;
                l.k.copy_within(src.clone(), dst);
                l.v.copy_within(src, dst);
            }
        }
        for ql in self.qsa_raw.lock().expect("qsa_raw poisoned").values_mut() {
            let bs = ql.block_size;
            let k_per_block = bs * ql.idx_dim;
            for (&s, &d) in src_blocks.iter().zip(dst_blocks) {
                if s < 0 || d < 0 || (s as usize) >= ql.num_blocks || (d as usize) >= ql.num_blocks
                {
                    return Err(EngineError::InvalidArgument(format!(
                        "kv_copy_blocks qsa_raw: {s} -> {d} out of range"
                    )));
                }
                let src_k = (s as usize) * k_per_block..((s as usize) + 1) * k_per_block;
                let dst_k = (d as usize) * k_per_block;
                ql.raw_k.copy_within(src_k, dst_k);
                let src_p = (s as usize) * bs..((s as usize) + 1) * bs;
                let dst_p = (d as usize) * bs;
                ql.raw_pos.copy_within(src_p, dst_p);
            }
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        Ok(self.tensor(t)?.clone())
    }

    fn synchronize(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use engine_core::{ForwardContext, QuantType};

    fn q4k_weight(rows: usize) -> WeightData {
        let mut data = vec![0u8; rows * 144];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (i * 7 % 251) as u8;
        }
        WeightData::new(vec![rows, 256], QuantType::Q4K, Bytes::from(data)).unwrap()
    }

    #[test]
    fn packed_and_f32_paths_agree() {
        let opts = CpuBackendOptions {
            storage: WeightStorage::AlwaysF32,
            ..Default::default()
        };
        let (b, b2) = (CpuBackend::default(), CpuBackend::new(opts));
        b.load_weight("w", q4k_weight(2)).unwrap();
        b2.load_weight("w", q4k_weight(2)).unwrap();
        let x = TensorHandle::matrix(
            3,
            256,
            Arc::new(
                (0..768)
                    .map(|i| (i as f32) * 0.01 - 3.0)
                    .collect::<Vec<f32>>(),
            ),
        );
        let p = KernelDispatchProfile::LowLatencySingle;
        let a = b.get_floats(&b.linear(&x, "w", p).unwrap()).unwrap();
        let c = b2.get_floats(&b2.linear(&x, "w", p).unwrap()).unwrap();
        assert_eq!(a.len(), 6);
        assert!(
            (a[0] - c[0]).abs() < 1e-5 && (a[5] - c[5]).abs() < 1e-5,
            "{a:?} vs {c:?}"
        );
    }

    #[test]
    fn paged_attention_matches_dense_math() {
        let b = CpuBackend::default();
        let (bs, hd, n_kv, n_heads) = (2usize, 4usize, 1usize, 2usize);
        b.allocate_kv_cache("l0", 4, bs, n_kv, hd).unwrap();
        let qf: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.1).sin()).collect(); // 3 tokens x 8
        let kf: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.2).cos()).collect(); // 3 tokens x 4
        let vf: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.3 + 1.0).cos()).collect();
        let q = TensorHandle::matrix(3, n_heads * hd, Arc::new(qf.clone()));
        let k = TensorHandle::matrix(3, n_kv * hd, Arc::new(kf.clone()));
        let v = TensorHandle::matrix(3, n_kv * hd, Arc::new(vf.clone()));
        // seq0: table [0,1], cached pos0,pos1 in slots 0,1; new pos2 (token 0) -> slot 2
        // seq1: table [2,3], cached pos0 in slot 4; new pos1,pos2 (tokens 1,2) -> slots 5,6
        let (cu, seq_lens, block_tables, slots) =
            ([0i32, 1, 3], [3i32, 3], [0i32, 1, 2, 3], [2i32, 5, 6]);
        {
            let l = b.kv.read().unwrap().get("l0").unwrap().clone();
            let mut l = l.write().unwrap();
            for slot in [0usize, 1, 4] {
                let r = l.row(slot);
                l.k[r.clone()].copy_from_slice(&kf[..hd]);
                l.v[r].copy_from_slice(&vf[..hd]);
            }
        }
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &seq_lens,
            block_tables: &block_tables,
            max_blocks_per_seq: 2,
            max_seq_len: 3,
            block_size: 0,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let out = b
            .get_floats(&b.attention(&q, &k, &v, "l0", &ctx).unwrap())
            .unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let cached = &kf[..hd];
        let cached_v = &vf[..hd];
        // per sequence: list of (K, V) for positions 0..3
        #[allow(clippy::type_complexity)]
        let seqs: [(usize, usize, Vec<(&[f32], &[f32])>); 2] = [
            (
                0,
                1,
                vec![
                    (cached, cached_v),
                    (cached, cached_v),
                    (&kf[0..hd], &vf[0..hd]),
                ],
            ),
            (
                1,
                2,
                vec![
                    (cached, cached_v),
                    (&kf[hd..2 * hd], &vf[hd..2 * hd]),
                    (&kf[2 * hd..], &vf[2 * hd..]),
                ],
            ),
        ];
        let mut expect = vec![0f32; 3 * n_heads * hd];
        for (qstart, n_new, kv) in seqs {
            for j in 0..n_new {
                let pos = 3 - n_new + j;
                for h in 0..n_heads {
                    let qrow = &qf[(qstart + j) * n_heads * hd + h * hd..][..hd];
                    let mut sc = vec![];
                    sc.extend(
                        kv.iter()
                            .take(pos + 1)
                            .map(|(k, _)| kernels::dot_f32(qrow, k) * scale),
                    );
                    kernels::softmax_in_place(&mut sc);
                    for p in 0..=pos {
                        for d in 0..hd {
                            expect[(qstart + j) * n_heads * hd + h * hd + d] += sc[p] * kv[p].1[d];
                        }
                    }
                }
            }
        }
        for (a, e) in out.iter().zip(&expect) {
            assert!((a - e).abs() < 1e-5, "{out:?} vs {expect:?}");
        }
    }

    #[test]
    fn kv_copy_blocks_copies_qsa_raw_keys_and_positions() {
        let be = CpuBackend::default();
        be.allocate_kv_cache("l0", 4, 2, 1, 4).unwrap();
        {
            let mut map = be.qsa_raw.lock().unwrap();
            let mut raw_k = vec![0f32; 4 * 2 * 3];
            for (i, v) in raw_k.iter_mut().enumerate() {
                *v = i as f32 + 1.0;
            }
            let raw_pos = vec![10, 11, 20, 21, 0, 0, 0, 0];
            map.insert(
                "l0".to_string(),
                QsaCpuLayer {
                    block_size: 2,
                    num_blocks: 4,
                    num_slots: 8,
                    idx_dim: 3,
                    raw_k,
                    raw_pos,
                },
            );
        }
        be.kv_copy_blocks(&[1], &[3]).unwrap();
        let map = be.qsa_raw.lock().unwrap();
        let ql = &map["l0"];
        assert_eq!(&ql.raw_k[3 * 6..4 * 6], &ql.raw_k[6..12]);
        assert_eq!(&ql.raw_pos[3 * 2..4 * 2], &[20, 21]);
    }
}
