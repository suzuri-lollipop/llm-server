//! Rust side of the C kernel boundary.
//!
//! The C kernels live in `kernels/` and are compiled by `build.rs`. Every
//! public function is a thin, length-checked wrapper around the C ABI, and
//! callers dispatch on [`has_kernel`] (runtime CPUID + type support) with the
//! pure Rust path as the fallback.

use std::sync::atomic::{AtomicBool, Ordering};

use engine_core::QuantType;

static FORCE_DISABLE: AtomicBool = AtomicBool::new(false);

/// Globally disable all C/AVX2/ASM kernels (used by `--no-c-kernels`).
pub fn set_c_kernels_disabled(disabled: bool) {
    FORCE_DISABLE.store(disabled, Ordering::Release);
}

/// True when C/AVX2/ASM kernels are both supported on this CPU and enabled
/// (not disabled via [`set_c_kernels_disabled`] or `LK_NO_C_KERNELS=1`).
pub fn c_kernels_enabled() -> bool {
    if FORCE_DISABLE.load(Ordering::Acquire) {
        return false;
    }
    static ENV_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ENV_DISABLED.get_or_init(|| std::env::var_os("LK_NO_C_KERNELS").is_some()) {
        return false;
    }
    cpu_supported()
}

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn lk_cpu_has_avx2() -> i32;
    fn lk_dot_f32_avx2(a: *const f32, b: *const f32, n: i32) -> f32;
    fn lk_gather_e4m3_rows(src: *const u8, ids: *const u32, n_rows: i32, cols: i32, dst: *mut f32);
    fn lk_f32_reduce_add_strided(
        dst: *mut f32,
        base: *const f32,
        worker_stride: usize,
        n_workers: i32,
        len: i32,
    );
    fn lk_gemv_q8_0(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q4_0(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q4_k(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_nvfp4(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_nvfp4_gate_up_rows(
        gate: *const u8,
        up: *const u8,
        s_gate: f32,
        s_up: f32,
        limit: f32,
        x_mat: *const f32,
        m: i32,
        k: i32,
        n: i32,
        row_start: i32,
        row_end: i32,
        act_out: *mut f32,
    );
    fn lk_nvfp4_down_rows(
        down: *const u8,
        s_down: f32,
        weights: *const f32,
        act_mat: *const f32,
        m: i32,
        n: i32,
        hidden: i32,
        row_start: i32,
        row_end: i32,
        tok_idx: *const i32,
        out_acc: *mut f32,
    );
    fn lk_nvfp4_quant_act(src: *const f32, dst_bytes: *mut u8, len: i32);
    fn lk_nvfp4_quant_act_f16(src_f16: *const u16, dst_bytes: *mut u8, len: i32);
    fn lk_f32_to_f16_row(src: *const f32, dst_f16: *mut u16, len: i32);
    fn lk_nvfp4_gate_up_rows_q8(
        gate: *const u8,
        up: *const u8,
        s_gate: f32,
        s_up: f32,
        limit: f32,
        x_q8_ptrs: *const *const u8,
        m: i32,
        k: i32,
        n: i32,
        row_start: i32,
        row_end: i32,
        act_out: *mut f32,
        act_q8_out: *mut u8,
    );
    fn lk_nvfp4_down_rows_q8(
        down: *const u8,
        s_down: f32,
        weights: *const f32,
        act_q8: *const u8,
        m: i32,
        n: i32,
        hidden: i32,
        row_start: i32,
        row_end: i32,
        tok_idx: *const i32,
        out_acc: *mut f32,
    );
}

#[cfg(target_arch = "x86_64")]
fn cpu_supported() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| unsafe { lk_cpu_has_avx2() != 0 })
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_supported() -> bool {
    false
}

/// True when a C/AVX2/ASM kernel exists for `dtype` on this CPU and is enabled.
pub fn has_kernel(dtype: QuantType) -> bool {
    c_kernels_enabled() && matches!(dtype, QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K)
}

/// FP32 dot product via x86_64 AVX2+FMA 4-accumulator inline assembly.
///
/// # Safety
/// Caller must ensure `c_kernels_enabled()` (AVX2+FMA available).
#[cfg(target_arch = "x86_64")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    lk_dot_f32_avx2(a.as_ptr(), b.as_ptr(), n as i32)
}

/// Single-threaded OCP E4M3 -> FP32 table row gather with software prefetching.
///
/// # Safety
/// Every `id` in `ids` must satisfy `(id as usize + 1) * cols <= src.len()`,
/// `dst.len() >= ids.len() * cols`, and `c_kernels_enabled()` must hold.
#[cfg(target_arch = "x86_64")]
pub unsafe fn gather_e4m3_rows(src: &[u8], ids: &[u32], cols: usize, dst: &mut [f32]) {
    debug_assert!(dst.len() >= ids.len() * cols);
    lk_gather_e4m3_rows(
        src.as_ptr(),
        ids.as_ptr(),
        ids.len() as i32,
        cols as i32,
        dst.as_mut_ptr(),
    );
}

/// AVX2 4-way unrolled strided reduction across `n_workers` buffers into `dst`.
///
/// # Safety
/// `dst` must hold `len` floats, `base` must hold
/// `(n_workers - 1) * worker_stride + len` floats, and `c_kernels_enabled()` must hold.
#[cfg(target_arch = "x86_64")]
pub unsafe fn f32_reduce_add_strided(
    dst: *mut f32,
    base: *const f32,
    worker_stride: usize,
    n_workers: usize,
    len: usize,
) {
    lk_f32_reduce_add_strided(dst, base, worker_stride, n_workers as i32, len as i32);
}

/// Dispatch table exposed for the benchmark tool.
pub const KERNEL_TYPES: &[QuantType] = &[QuantType::Q8_0, QuantType::Q4_0, QuantType::Q4K];

#[inline]
fn check(src: &[u8], x: &[f32], bpb: usize) -> (usize, usize) {
    let k = x.len();
    assert_eq!(k % 32, 0, "row length must be a multiple of 32");
    assert_eq!(src.len(), k / 32 * bpb, "packed row has the wrong size");
    (k, k / 32)
}

/// # Safety
/// `src` must hold one packed Q8_0 row of `x.len()` weights.
pub unsafe fn gemv_q8_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 34);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q8_0(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q4_0 row of `x.len()` weights.
pub unsafe fn gemv_q4_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q4_0(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q4_K row of `x.len()` weights.
pub unsafe fn gemv_q4_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18); // 144 bytes per 256 weights = 18 per 32
    assert_eq!(src.len(), k / 256 * 144);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q4_k(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_row(k: usize) -> Vec<f32> {
        (0..k).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect()
    }

    fn reference(dtype: QuantType, src: &[u8], x: &[f32]) -> f32 {
        let mut w = vec![0f32; x.len()];
        gguf::dequant::dequantize_into(dtype, src, &mut w).unwrap();
        w.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn avx2_kernels_match_reference() {
        if !cpu_supported() {
            eprintln!("avx2+fma not available, skipping");
            return;
        }
        let k = 512;
        let x = x_row(k);
        for (dtype, n, pack) in [
            (
                QuantType::Q8_0,
                34,
                gguf::dequant::quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
            ),
            (QuantType::Q4_0, 18, gguf::dequant::quantize_row_q4_0),
        ] {
            let mut src = Vec::new();
            pack(&x, &mut src);
            assert_eq!(src.len(), k / 32 * n);
            let r = reference(dtype, &src, &x);
            let got = match dtype {
                QuantType::Q8_0 => unsafe { gemv_q8_0_avx2(&src, &x) },
                _ => unsafe { gemv_q4_0_avx2(&src, &x) },
            };
            assert!(
                (got - r).abs() < 1e-4 * r.abs().max(1.0),
                "{dtype}: {got} vs {r}"
            );
        }
    }

    #[test]
    fn q4k_kernel_matches_reference() {
        if !cpu_supported() {
            return;
        }
        let k = 512;
        let x = x_row(k);
        // deterministic pseudo-random Q4_K blocks
        let mut src = vec![0u8; k / 256 * 144];
        let mut s = 7u64;
        for b in src.chunks_mut(144) {
            for x in b.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *x = (s >> 33) as u8;
            }
            b[0] = 0x00;
            b[1] = 0x3c; // d = 1.0
            b[2] = 0x00;
            b[3] = 0x38; // dmin = 0.5
        }
        let r = reference(QuantType::Q4K, &src, &x);
        let got = unsafe { gemv_q4_k_avx2(&src, &x) };
        assert!((got - r).abs() < 1e-4 * r.abs().max(1.0), "{got} vs {r}");
    }
}

const NVFP4_CODES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
fn ue4m3_to_f32(v: u8) -> f32 {
    if v == 0 || v == 0x7f {
        return 0.0;
    }
    let exp = (v >> 3) & 0xf;
    let man = (v & 7) as f32;
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    raw * 0.5
}

fn gemv_nvfp4_scalar(src: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, blk) in src.as_chunks::<36>().0.iter().enumerate() {
        let xb = &x[b * 64..(b + 1) * 64];
        for s in 0..4 {
            let d = ue4m3_to_f32(blk[s]);
            let qs = &blk[4 + s * 8..4 + (s + 1) * 8];
            let mut acc = 0.0f32;
            for j in 0..8 {
                let q = qs[j];
                acc += NVFP4_CODES[(q & 0xf) as usize] as f32 * xb[s * 16 + j]
                    + NVFP4_CODES[(q >> 4) as usize] as f32 * xb[s * 16 + j + 8];
            }
            sum += d * acc;
        }
    }
    sum
}

/// Dot of one NVFP4 row (`k` values, `k / 64` 36-byte blocks) with `x` (AVX2+FMA
/// when available and enabled, otherwise pure Rust fallback).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn gemv_nvfp4_avx2(src: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(64),
        "row length must be a multiple of 64"
    );
    assert_eq!(src.len(), x.len() / 64 * 36, "nvfp4 row has the wrong size");
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        return unsafe { lk_gemv_nvfp4(src.as_ptr(), x.as_ptr(), x.len() as i32) };
    }
    gemv_nvfp4_scalar(src, x)
}

/// Dot of one NVFP4 row through a raw pointer (the CPU expert tier reads
/// page-locked host memory in place).
///
/// # Safety
/// `src` must hold `k / 64 * 36` readable bytes and `x` `k` floats; `k % 64 == 0`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub unsafe fn gemv_nvfp4_ptr(src: *const u8, x: *const f32, k: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        return lk_gemv_nvfp4(src, x, k as i32);
    }
    let src_s = std::slice::from_raw_parts(src, k / 64 * 36);
    let x_s = std::slice::from_raw_parts(x, k);
    gemv_nvfp4_scalar(src_s, x_s)
}

/// Batched NVFP4 gate+up+SwiGLU over row range `[row_start..row_end)` for `m`
/// tokens (`x_mat` is `[m, k]`, `act_out` is `[m, n]`). Reads weights once for
/// up to 8 tokens.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_gate_up_rows(
    gate: *const u8,
    up: *const u8,
    s_gate: f32,
    s_up: f32,
    limit: f32,
    x_mat: *const f32,
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    act_out: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_gate_up_rows(
            gate,
            up,
            s_gate,
            s_up,
            limit,
            x_mat,
            m as i32,
            k as i32,
            n as i32,
            row_start as i32,
            row_end as i32,
            act_out,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            gate, up, s_gate, s_up, limit, x_mat, m, k, n, row_start, row_end, act_out,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Batched NVFP4 down projection + weighted accumulation over row range
/// `[row_start..row_end)` for `m` tokens (`act_mat` is `[m, n]`, `out_acc` is
/// `[total_tokens, hidden]`). Disjoint `[row_start..row_end)` ranges are safe
/// across threads without atomics.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_down_rows(
    down: *const u8,
    s_down: f32,
    weights: *const f32,
    act_mat: *const f32,
    m: usize,
    n: usize,
    hidden: usize,
    row_start: usize,
    row_end: usize,
    tok_idx: *const i32,
    out_acc: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_down_rows(
            down,
            s_down,
            weights,
            act_mat,
            m as i32,
            n as i32,
            hidden as i32,
            row_start as i32,
            row_end as i32,
            tok_idx,
            out_acc,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            down, s_down, weights, act_mat, m, n, hidden, row_start, row_end, tok_idx, out_acc,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}
/// Pre-packed Q8_0 activation block size: 128 bytes per 64 floats.
pub const NVFP4_Q8_BLOCK_BYTES: usize = 128;

/// Quantize `len` floats (multiple of 64) into `(len / 64) * 128` bytes of
/// pre-packed Q8_0 activation blocks for [`nvfp4_gate_up_rows_q8`] / [`nvfp4_down_rows_q8`].
///
/// # Safety
/// `src` must hold `len` floats, `dst` `(len / 64) * 128` writable bytes, `len % 64 == 0`, AVX2+FMA.
pub unsafe fn nvfp4_quant_act(src: *const f32, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_quant_act(src, dst, len as i32);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Quantize `len` FP16 values (`u16` bits, multiple of 64) directly into `(len / 64) * 128`
/// bytes of pre-packed Q8_0 activation blocks using AVX2+F16C when available.
///
/// # Safety
/// `src_f16` must hold `len` `u16`s, `dst` `(len / 64) * 128` writable bytes, `len % 64 == 0`, AVX2+FMA.
pub unsafe fn nvfp4_quant_act_f16(src_f16: *const u16, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_quant_act_f16(src_f16, dst, len as i32);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src_f16, dst, len);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Convert `len` FP32 values to IEEE-754 binary16 bits (clamped to `[-65504, 65504]`).
///
/// # Safety
/// `src` must hold `len` readable `f32`s and `dst_f16` `len` writable `u16`s.
pub unsafe fn f32_to_f16_row(src: *const f32, dst_f16: *mut u16, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if c_kernels_enabled() {
            lk_f32_to_f16_row(src, dst_f16, len as i32);
            return;
        }
    }
    let s = std::slice::from_raw_parts(src, len);
    let d = std::slice::from_raw_parts_mut(dst_f16, len);
    for (dst, &f) in d.iter_mut().zip(s.iter()) {
        let clamped = f.clamp(-65504.0, 65504.0);
        let bits = clamped.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let mag = bits & 0x7fff_ffff;
        *dst = if mag > 0x477f_e000 {
            sign | 0x7bff
        } else if mag < 0x3880_0000 {
            let mant = (bits & 0x007f_ffff) | 0x0080_0000;
            let shift = 113i32 - (mag >> 23) as i32;
            if shift > 24 {
                sign
            } else {
                let sft = shift as u32;
                let rounded = mant + (1u32 << (sft - 1)) - 1 + ((mant >> sft) & 1);
                sign | ((rounded >> sft) as u16)
            }
        } else {
            let h = (mag - 0x3800_0000) >> 13;
            let rem = (mag - 0x3800_0000) & 0x1fff;
            let rounded = if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
                h + 1
            } else {
                h
            };
            sign | (rounded as u16)
        };
    }
}

/// Batched Q8_0-activation AVX2 NVFP4 gate+up+SwiGLU (`vpmaddubsw` + `vpmaddwd`).
/// When `act_q8_out` is non-null and `row_start, row_end, n` are multiples of 64,
/// also quantizes the computed `[row_start..row_end)` SwiGLU slice while L1-hot.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_gate_up_rows_q8(
    gate: *const u8,
    up: *const u8,
    s_gate: f32,
    s_up: f32,
    limit: f32,
    x_q8_ptrs: *const *const u8,
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    act_out: *mut f32,
    act_q8_out: *mut u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_gate_up_rows_q8(
            gate,
            up,
            s_gate,
            s_up,
            limit,
            x_q8_ptrs,
            m as i32,
            k as i32,
            n as i32,
            row_start as i32,
            row_end as i32,
            act_out,
            act_q8_out,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            gate, up, s_gate, s_up, limit, x_q8_ptrs, m, k, n, row_start, row_end, act_out,
            act_q8_out,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Batched Q8_0-activation AVX2 NVFP4 down projection + weighted accumulation.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_down_rows_q8(
    down: *const u8,
    s_down: f32,
    weights: *const f32,
    act_q8: *const u8,
    m: usize,
    n: usize,
    hidden: usize,
    row_start: usize,
    row_end: usize,
    tok_idx: *const i32,
    out_acc: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_down_rows_q8(
            down,
            s_down,
            weights,
            act_q8,
            m as i32,
            n as i32,
            hidden as i32,
            row_start as i32,
            row_end as i32,
            tok_idx,
            out_acc,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            down, s_down, weights, act_q8, m, n, hidden, row_start, row_end, tok_idx, out_acc,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

#[cfg(test)]
mod nvfp4_tests {
    use super::*;

    #[test]
    fn nvfp4_gemv_matches_dequant() {
        if !cpu_supported() {
            return;
        }
        let k = 192usize;
        let mut raw = vec![0u8; k / 64 * 36];
        let mut rng = 12345u64;
        for v in raw.iter_mut() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (rng >> 33) as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 / 3.0 - 2.0).collect();
        let mut dq = vec![0f32; k];
        gguf::dequant::dequantize_into(QuantType::Nvfp4, &raw, &mut dq).unwrap();
        let expected: f32 = dq.iter().zip(&x).map(|(w, xi)| w * xi).sum();
        let got = gemv_nvfp4_avx2(&raw, &x);
        assert!(
            (got - expected).abs() < 1e-4 * expected.abs().max(1.0),
            "{got} vs {expected}"
        );
    }

    #[test]
    fn nvfp4_q8_rows_match_fp32_all_m() {
        if !cpu_supported() {
            return;
        }
        let k = 256usize;
        let n = 128usize;
        let row_bytes = (k / 64) * 36;
        let d_row_bytes = (n / 64) * 36;
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let mut make_mat = |rows: usize, rb: usize| {
            let mut v = vec![0u8; rows * rb];
            for chunk in v.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    // moderate UE4M3 scales in [0x20..0x48]
                    *sc = 0x20 + (next_u8() & 0x1f);
                }
                for b in &mut chunk[4..] {
                    *b = next_u8();
                }
            }
            v
        };
        let gate = make_mat(n, row_bytes);
        let up = make_mat(n, row_bytes);
        let down = make_mat(k, d_row_bytes);
        let s_gate = 0.05f32;
        let s_up = 0.04f32;
        let s_down = 0.03f32;
        let limit = 10.0f32;

        for m in [1usize, 2, 3, 4, 5, 8, 10] {
            let x_mat: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.031 + 0.1).sin() * 1.2)
                .collect();
            let weights: Vec<f32> = (0..m).map(|t| 0.3 + 0.1 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();

            // Reference FP32 activation path
            let mut act_ref = vec![0.0f32; m * n];
            let mut out_ref = vec![0.0f32; m * k];
            unsafe {
                nvfp4_gate_up_rows(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_mat.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_ref.as_mut_ptr(),
                );
                nvfp4_down_rows(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_ref.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k,
                    tok_idx.as_ptr(),
                    out_ref.as_mut_ptr(),
                );
            }

            // New Q8_0 activation path
            let x_q8_stride = (k / 64) * NVFP4_Q8_BLOCK_BYTES;
            let mut x_q8 = vec![0u8; m * x_q8_stride];
            let mut x_ptrs = Vec::with_capacity(m);
            for t in 0..m {
                unsafe {
                    nvfp4_quant_act(
                        x_mat.as_ptr().add(t * k),
                        x_q8.as_mut_ptr().add(t * x_q8_stride),
                        k,
                    );
                }
                x_ptrs.push(unsafe { x_q8.as_ptr().add(t * x_q8_stride) });
            }
            let mut act_q8_f32 = vec![0.0f32; m * n];
            let mut act_q8 = vec![0u8; m * (n / 64) * NVFP4_Q8_BLOCK_BYTES];
            let mut out_q8 = vec![0.0f32; m * k];
            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_q8_f32.as_mut_ptr(),
                    act_q8.as_mut_ptr(),
                );
                nvfp4_down_rows_q8(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_q8.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k,
                    tok_idx.as_ptr(),
                    out_q8.as_mut_ptr(),
                );
            }

            let mut max_diff = 0.0f32;
            let mut max_ref = 1e-6f32;
            for (&a, &b) in out_ref.iter().zip(&out_q8) {
                max_diff = max_diff.max((a - b).abs());
                max_ref = max_ref.max(a.abs());
            }
            let rel = max_diff / max_ref;
            assert!(
                rel < 0.02,
                "m={m}: Q8_0 NVFP4 diverged from FP32: max_diff={max_diff} max_ref={max_ref} rel={rel}"
            );
        }
    }

    #[test]
    fn nvfp4_q8_batched_m_ge_5_matches_m1_bit_exact() {
        if !cpu_supported() {
            return;
        }
        let k = 256usize;
        let n = 128usize;
        let row_bytes = (k / 64) * 36;
        let d_row_bytes = (n / 64) * 36;
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let mut make_mat = |rows: usize, rb: usize| {
            let mut v = vec![0u8; rows * rb];
            for chunk in v.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    *sc = 0x20 + (next_u8() & 0x1f);
                }
                for b in &mut chunk[4..] {
                    *b = next_u8();
                }
            }
            v
        };
        let gate = make_mat(n, row_bytes);
        let up = make_mat(n, row_bytes);
        let down = make_mat(k, d_row_bytes);
        let (s_gate, s_up, s_down, limit) = (0.05f32, 0.04f32, 0.03f32, 10.0f32);
        let x_q8_stride = (k / 64) * NVFP4_Q8_BLOCK_BYTES;
        let act_q8_stride = (n / 64) * NVFP4_Q8_BLOCK_BYTES;

        // Exercise mc = 4, 3, 2, 1 in nvfp4_q8_dot_2r_mc and odd row_end tails.
        for m in [5usize, 7, 9, 13] {
            let x_mat: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.023 + 0.17).sin() * 1.1)
                .collect();
            let weights: Vec<f32> = (0..m).map(|t| 0.25 + 0.07 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();

            let mut x_q8 = vec![0u8; m * x_q8_stride];
            let mut x_ptrs = Vec::with_capacity(m);
            for t in 0..m {
                unsafe {
                    nvfp4_quant_act(
                        x_mat.as_ptr().add(t * k),
                        x_q8.as_mut_ptr().add(t * x_q8_stride),
                        k,
                    );
                }
                x_ptrs.push(unsafe { x_q8.as_ptr().add(t * x_q8_stride) });
            }

            // 1) gate+up with fused Q8 re-quantization over even [0..n) rows,
            //    followed by down over odd [0..k-1) rows (covers 1-row odd tail!).
            let mut act_batched = vec![0.0f32; m * n];
            let mut act_q8_batched = vec![0u8; m * act_q8_stride];
            let mut out_batched = vec![0.0f32; m * k];
            let mut act_single = vec![0.0f32; m * n];
            let mut act_q8_single = vec![0u8; m * act_q8_stride];
            let mut out_single = vec![0.0f32; m * k];

            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_batched.as_mut_ptr(),
                    act_q8_batched.as_mut_ptr(),
                );
                nvfp4_down_rows_q8(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_q8_batched.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k - 1,
                    tok_idx.as_ptr(),
                    out_batched.as_mut_ptr(),
                );

                for (t, &xp) in x_ptrs.iter().enumerate() {
                    let tp = [xp];
                    nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up.as_ptr(),
                        s_gate,
                        s_up,
                        limit,
                        tp.as_ptr(),
                        1,
                        k,
                        n,
                        0,
                        n,
                        act_single.as_mut_ptr().add(t * n),
                        act_q8_single.as_mut_ptr().add(t * act_q8_stride),
                    );
                    nvfp4_down_rows_q8(
                        down.as_ptr(),
                        s_down,
                        &weights[t],
                        act_q8_single.as_ptr().add(t * act_q8_stride),
                        1,
                        n,
                        k,
                        0,
                        k - 1,
                        &tok_idx[t],
                        out_single.as_mut_ptr(),
                    );
                }
            }

            assert_eq!(
                act_batched, act_single,
                "m={m}: fused gate_up act_out mismatch vs m=1"
            );
            assert_eq!(
                act_q8_batched, act_q8_single,
                "m={m}: fused gate_up act_q8_out mismatch vs m=1"
            );
            let max_down_diff = out_batched
                .iter()
                .zip(&out_single)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_down_diff < 1e-6,
                "m={m}: batched down mismatch vs m=1: max_diff={max_down_diff}"
            );

            // 2) gate+up with act_q8_out = NULL over odd [0..n-1) rows.
            let mut act_null_batched = vec![0.0f32; m * n];
            let mut act_null_single = vec![0.0f32; m * n];
            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n - 1,
                    act_null_batched.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                for (t, &xp) in x_ptrs.iter().enumerate() {
                    let tp = [xp];
                    nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up.as_ptr(),
                        s_gate,
                        s_up,
                        limit,
                        tp.as_ptr(),
                        1,
                        k,
                        n,
                        0,
                        n - 1,
                        act_null_single.as_mut_ptr().add(t * n),
                        std::ptr::null_mut(),
                    );
                }
            }
            assert_eq!(
                act_null_batched, act_null_single,
                "m={m}: null-q8 odd gate_up mismatch vs m=1"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn dot_f32_asm_matches_scalar() {
        if !cpu_supported() {
            return;
        }
        for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 100, 1536, 4096] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013 - 0.5).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029 + 0.2).cos()).collect();
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = unsafe { dot_f32_avx2(&a, &b) };
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() < tol,
                "n={n}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gather_e4m3_matches_dequant_bit_exact() {
        if !cpu_supported() {
            return;
        }
        // Exhaustively verify all 256 byte codes plus multi-row Engram-shaped (96-col) gathers.
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let mut ref_all = vec![0.0f32; 256];
        gguf::dequant::dequantize_into(QuantType::E4M3, &all_bytes, &mut ref_all).unwrap();
        let mut got_all = vec![0.0f32; 256];
        unsafe { gather_e4m3_rows(&all_bytes, &[0], 256, &mut got_all) };
        for i in 0..256 {
            if ref_all[i].is_nan() {
                assert!(got_all[i].is_nan(), "code {i:#x} expected NaN");
            } else {
                assert_eq!(
                    got_all[i].to_bits(),
                    ref_all[i].to_bits(),
                    "code {i:#x}: got {} vs ref {}",
                    got_all[i],
                    ref_all[i]
                );
            }
        }
        // Multi-row gather (64 rows of 96 cols = Hy4 Engram shape)
        let cols = 96usize;
        let table_rows = 128usize;
        let mut table = vec![0u8; table_rows * cols];
        let mut rng = 0x517cc1b727220a95u64;
        for b in &mut table {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut v = (rng >> 33) as u8;
            if (v & 0x7f) == 0x7f {
                v = 0x38;
            }
            *b = v;
        }
        let ids: Vec<u32> = (0..64)
            .map(|i| ((i * 37 + 11) % table_rows) as u32)
            .collect();
        let mut got = vec![0.0f32; ids.len() * cols];
        unsafe { gather_e4m3_rows(&table, &ids, cols, &mut got) };
        let mut expected = vec![0.0f32; cols];
        for (r, &id) in ids.iter().enumerate() {
            let off = id as usize * cols;
            gguf::dequant::dequantize_into(QuantType::E4M3, &table[off..off + cols], &mut expected)
                .unwrap();
            for c in 0..cols {
                assert_eq!(
                    got[r * cols + c].to_bits(),
                    expected[c].to_bits(),
                    "row {r} col {c}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn f32_reduce_add_strided_matches_scalar() {
        if !cpu_supported() {
            return;
        }
        for n_workers in [1usize, 2, 4, 5, 7, 20] {
            for len in [1usize, 7, 8, 15, 32, 768] {
                let stride = len + 13;
                let base: Vec<f32> = (0..n_workers * stride)
                    .map(|i| ((i as f32) * 0.019 - 0.3).sin())
                    .collect();
                let mut got = vec![0.0f32; len];
                unsafe {
                    f32_reduce_add_strided(got.as_mut_ptr(), base.as_ptr(), stride, n_workers, len);
                }
                for c in 0..len {
                    let mut exp = 0.0f32;
                    for w in 0..n_workers {
                        exp += base[w * stride + c];
                    }
                    assert!(
                        (got[c] - exp).abs() < 1e-5 * exp.abs().max(1.0),
                        "w={n_workers} len={len} c={c}: got={} exp={exp}",
                        got[c]
                    );
                }
            }
        }
    }
}
