//! Low-level numeric kernels of the CPU reference backend.
//!
//! Everything here is plain Rust on `f32`. Reductions are written so that
//! the result is deterministic for a given input regardless of the thread
//! count (each output element is accumulated by one thread in a fixed order),
//! which is what makes the backend usable as the *reference* in the logit
//! equivalence tests.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Dot product `a . b` with runtime C/ASM AVX2+FMA (4-acc) and Rust AVX2 dispatch.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(target_arch = "x86_64")]
    if n >= 256 && kernels_c::c_kernels_enabled() {
        // SAFETY: `c_kernels_enabled()` checks AVX2+FMA via CPUID.
        return unsafe { kernels_c::dot_f32_avx2(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: feature checked above; slices are valid for n elements.
        return unsafe { dot_avx2(a, b) };
    }
    dot_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= len {
        let x0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let y0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let x1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let y1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc0 = _mm256_fmadd_ps(x0, y0, acc0);
        acc1 = _mm256_fmadd_ps(x1, y1, acc1);
        i += 16;
    }
    if i + 8 <= len {
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(x, y, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let mut lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    let mut sums = _mm_hadd_ps(lo, lo);
    sums = _mm_hadd_ps(sums, sums);
    let mut sum = _mm_cvtss_f32(sums);
    while i < len {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0f32;
    for i in 0..a.len().min(b.len()) {
        sum += a[i] * b[i];
    }
    sum
}

/// `x[m,k] @ w[n,k]^T -> out[m,n]` for an `f32` weight.
///
/// Each weight row is read once and dotted against every token row, so the
/// work is parallel over the `n` output columns (good even for `m == 1`).
/// Below this many multiply-accumulates a product runs on the calling
/// thread: waking the pool costs ~100 us, more than the work itself.
pub const SERIAL_ELEMS: usize = 1 << 20;

/// At least this many output columns per pool task, so the splitting overhead
/// stays small next to the dot products.
const MIN_COLS_PER_TASK: usize = 16;

/// `x[m,k] @ W[n,k]^T` with `dot(col, x_row)` the product of output column
/// `col`. Decode (`m == 1`) writes straight into `out`; wider batches go
/// through a column-major scratch so each task reads one weight row once.
pub fn matmul_with<D>(x: &[f32], m: usize, k: usize, n: usize, out: &mut [f32], dot: D)
where
    D: Fn(usize, &[f32]) -> f32 + Send + Sync,
{
    use rayon::prelude::*;
    if m == 1 {
        let xr = &x[..k];
        if n * k < SERIAL_ELEMS {
            for (c, o) in out.iter_mut().enumerate() {
                *o = dot(c, xr);
            }
        } else {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(MIN_COLS_PER_TASK)
                .for_each(|(c, o)| *o = dot(c, xr));
        }
        return;
    }
    let mut tmp = vec![0f32; n * m]; // column-major scratch [n][m]
    if n * k * m < SERIAL_ELEMS {
        for (col, o) in tmp.chunks_exact_mut(m).enumerate() {
            for (i, o_i) in o.iter_mut().enumerate() {
                *o_i = dot(col, &x[i * k..(i + 1) * k]);
            }
        }
    } else {
        tmp.par_chunks_exact_mut(m)
            .enumerate()
            .with_min_len(MIN_COLS_PER_TASK)
            .for_each(|(col, o)| {
                for (i, o_i) in o.iter_mut().enumerate() {
                    *o_i = dot(col, &x[i * k..(i + 1) * k]);
                }
            });
    }
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        for (c, o) in row.iter_mut().enumerate() {
            *o = tmp[c * m + i];
        }
    }
}

pub fn matmul_f32(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    matmul_with(x, m, k, n, out, |col, xr| {
        dot_f32(xr, &w[col * k..(col + 1) * k])
    });
}

/// Row-major `x[m,k] @ w[n,k]^T` where each weight row is produced by
/// `dequant_row(row) -> scratch`. Used for packed quantized weights.
pub fn matmul_packed<F>(x: &[f32], m: usize, k: usize, n: usize, out: &mut [f32], dequant_row: F)
where
    F: Fn(usize, &mut [f32]) + Send + Sync,
{
    use rayon::prelude::*;
    let mut tmp = vec![0f32; n * m];
    tmp.par_chunks_exact_mut(m)
        .enumerate()
        .for_each(|(col, o)| {
            let mut buf = vec![0f32; k];
            dequant_row(col, &mut buf);
            for (i, o_i) in o.iter_mut().enumerate() {
                *o_i = dot_f32(&x[i * k..(i + 1) * k], &buf);
            }
        });
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        for (c, o) in row.iter_mut().enumerate() {
            *o = tmp[c * m + i];
        }
    }
}

/// In-place RMSNorm over the last dimension of each row.
pub fn rmsnorm_rows(x: &[f32], rows: usize, cols: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    use rayon::prelude::*;
    out[..rows * cols]
        .par_chunks_exact_mut(cols)
        .enumerate()
        .for_each(|(r, o)| {
            let row = &x[r * cols..(r + 1) * cols];
            let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            for c in 0..cols {
                o[c] = row[c] * inv * w[c];
            }
        });
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `out = silu(gate) * up`.
pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

pub fn add(a: &[f32], b: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = a[i] + b[i];
    }
}

/// Rotary embedding for one token row.
///
/// `x` is `[num_heads, head_dim]`; `rope_type` selects the pairing.
/// `rot_dim` (even, <= head_dim) leading dimensions of each head rotate; the
/// rest pass through (partial rotary). Frequencies are spaced over `rot_dim`.
#[allow(clippy::too_many_arguments)]
pub fn rope_row(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: u32,
    theta: f32,
    rope_type: engine_core::RopeType,
    rot_dim: usize,
) {
    let rot = if rot_dim == 0 { head_dim } else { rot_dim };
    match rope_type {
        engine_core::RopeType::None => {}
        engine_core::RopeType::NeoX => {
            let half = rot / 2;
            for h in 0..num_heads {
                let r = &mut x[h * head_dim..(h + 1) * head_dim];
                for i in 0..half {
                    let freq = theta.powf(-(2.0 * i as f32) / rot as f32);
                    let angle = pos as f32 * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = r[i];
                    let x1 = r[i + half];
                    r[i] = x0 * c - x1 * s;
                    r[i + half] = x0 * s + x1 * c;
                }
            }
        }
        engine_core::RopeType::Norm => {
            for h in 0..num_heads {
                let r = &mut x[h * head_dim..(h + 1) * head_dim];
                for i in 0..rot / 2 {
                    let freq = theta.powf(-(2.0 * i as f32) / rot as f32);
                    let angle = pos as f32 * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = r[2 * i];
                    let x1 = r[2 * i + 1];
                    r[2 * i] = x0 * c - x1 * s;
                    r[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

pub fn softmax_in_place(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_scalar() {
        let a: Vec<f32> = (0..100).map(|i| i as f32 * 0.1 - 3.0).collect();
        let b: Vec<f32> = (0..100).map(|i| -(i as f32) * 0.03 + 1.0).collect();
        let (x, y) = (dot_f32(&a, &b), dot_scalar(&a, &b));
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }

    #[test]
    fn matmul_is_correct() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let w = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]; // 4x3
        let mut out = vec![0f32; 8];
        matmul_f32(&x, 2, 3, &w, 4, &mut out);
        assert_eq!(out, vec![1.0, 2.0, 3.0, 6.0, 4.0, 5.0, 6.0, 15.0]);
    }

    #[test]
    fn rope_norm_matches_neox_on_permuted_layout() {
        // The GGUF converter permutes q/k so that NORM rope on the permuted
        // row equals NEOX rope on the original row. Check that identity.
        let (h, d) = (1usize, 8usize);
        let orig: Vec<f32> = (0..d).map(|i| i as f32 + 0.5).collect();
        let mut neox = orig.clone();
        rope_row(&mut neox, h, d, 7, 10000.0, engine_core::RopeType::NeoX, d);
        // permute: pairs (i, i+half) become adjacent: [x0, x4, x1, x5, x2, x6, x3, x7]
        let mut perm = vec![0f32; d];
        for i in 0..d / 2 {
            perm[2 * i] = orig[i];
            perm[2 * i + 1] = orig[i + d / 2];
        }
        rope_row(&mut perm, h, d, 7, 10000.0, engine_core::RopeType::Norm, d);
        for i in 0..d / 2 {
            assert!((perm[2 * i] - neox[i]).abs() < 1e-5);
            assert!((perm[2 * i + 1] - neox[i + d / 2]).abs() < 1e-5);
        }
    }
}
