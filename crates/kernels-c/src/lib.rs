//! Rust side of the C kernel boundary.
//!
//! The C kernels live in `kernels/` and are compiled by `build.rs`. Every
//! public function is a thin, length-checked wrapper around the C ABI, and
//! callers dispatch on [`has_kernel`] (runtime CPUID + type support) with the
//! pure Rust path as the fallback.

use engine_core::QuantType;

extern "C" {
    fn lk_cpu_has_avx2() -> i32;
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

/// True when a C/AVX2 kernel exists for `dtype` on this CPU.
pub fn has_kernel(dtype: QuantType) -> bool {
    cpu_supported() && matches!(dtype, QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K)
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
    lk_gemv_q8_0(src.as_ptr(), x.as_ptr(), k as i32)
}

/// # Safety
/// `src` must hold one packed Q4_0 row of `x.len()` weights.
pub unsafe fn gemv_q4_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18);
    lk_gemv_q4_0(src.as_ptr(), x.as_ptr(), k as i32)
}

/// # Safety
/// `src` must hold one packed Q4_K row of `x.len()` weights.
pub unsafe fn gemv_q4_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18); // 144 bytes per 256 weights = 18 per 32
    assert_eq!(src.len(), k / 256 * 144);
    lk_gemv_q4_k(src.as_ptr(), x.as_ptr(), k as i32)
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

/// Dot of one NVFP4 row (`k` values, `k / 64` 36-byte blocks) with `x` (AVX2+FMA).
///
/// # Safety
/// The caller guarantees AVX2+FMA (see [`has_kernel`]) and `k % 64 == 0`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn gemv_nvfp4_avx2(src: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(64),
        "row length must be a multiple of 64"
    );
    assert_eq!(src.len(), x.len() / 64 * 36, "nvfp4 row has the wrong size");
    unsafe { lk_gemv_nvfp4(src.as_ptr(), x.as_ptr(), x.len() as i32) }
}

/// Dot of one NVFP4 row through a raw pointer (the CPU expert tier reads
/// page-locked host memory in place).
///
/// # Safety
/// `src` must hold `k / 64 * 36` readable bytes and `x` `k` floats; AVX2+FMA.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub unsafe fn gemv_nvfp4_ptr(src: *const u8, x: *const f32, k: usize) -> f32 {
    lk_gemv_nvfp4(src, x, k as i32)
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
}
