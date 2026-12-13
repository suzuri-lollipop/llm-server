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
