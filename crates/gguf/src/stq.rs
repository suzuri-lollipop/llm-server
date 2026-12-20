//! STQ-Trellis (`PAIR1`, `pair1-w16-v1`, Basalt `experts.layout` v8) clean-room
//! reference implementation (see `docs/ir/06-quant-and-stq.md`).
//!
//! - Type IDs `192..=212` encode 21 bit-rates `n = 24 + 2 * rate_idx`
//!   (`rate_idx = 0..=20`, `n ∈ {24, 26, ..., 64}`, 1.500..4.000 bpw).
//! - Each 16×16 tile occupies `2 * n` bytes (`nw = n / 2` little-endian `u32`
//!   words), laid out pair-first `[OT / 2][IT][2][2 * n]` where `IT = cols / 16`
//!   and `OT = rows / 16` (both `rows` and `cols` are multiples of 128).
//! - Full projection: `y = svh ⊙ H_n(W_inner @ H_k(suh ⊙ x))`, where `H_128` is
//!   the normalized Sylvester-Hadamard transform on each 128-element block.

use crate::dequant::{f16_to_f32, f32_to_f16};

/// Lowest GGML/Basalt type ID for STQ-Trellis `PAIR1`.
pub const STQ_PAIR1_TYPE_BASE: u32 = 192;
/// Highest GGML/Basalt type ID for STQ-Trellis `PAIR1` (inclusive).
pub const STQ_PAIR1_TYPE_MAX: u32 = 212;
/// Number of supported bit-rates (`n = 24, 26, ..., 64`).
pub const STQ_PAIR1_NUM_RATES: usize = 21;
/// Hadamard block size.
pub const STQ_HADAMARD_DIM: usize = 128;

/// `pair1-w16-v1` codebook parameters `(mult, rot, mask0, mask1)` for each
/// `rate_idx = 0..21` (`n = 24 + 2 * rate_idx`).
pub const PAIR1_PARAMS: [(u32, u32, u32, u32); STQ_PAIR1_NUM_RATES] = [
    (0x58F4_1BF3, 3, 0x8ED7_8C13, 0x8EEE_8C03), // 0: n = 24 (1.500 bpw)
    (0x58F4_1BF3, 3, 0x8ED7_8C13, 0x8EEE_8C03), // 1: n = 26 (1.625 bpw)
    (0x7AA2_BE15, 3, 0x8ED7_8C13, 0x8ECE_8C03), // 2: n = 28 (1.750 bpw)
    (0x7B22_9E11, 3, 0x8ED7_8C13, 0x8ECE_8C03), // 3: n = 30 (1.875 bpw)
    (0x3B22_BE15, 3, 0x8ED7_8C13, 0x8ECE_8C03), // 4: n = 32 (2.000 bpw)
    (0x46C6_3E17, 19, 0x8F9A_8E6E, 0x8E25_8FFE), // 5: n = 34 (2.125 bpw)
    (0x46C6_3E17, 19, 0x8F9A_8E6E, 0x8E25_8FFE), // 6: n = 36 (2.250 bpw)
    (0x46C6_3E17, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 7: n = 38 (2.375 bpw)
    (0x46C6_3E17, 19, 0x8F9A_8E6E, 0x8E25_8FFE), // 8: n = 40 (2.500 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 9: n = 42 (2.625 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 10: n = 44 (2.750 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 11: n = 46 (2.875 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 12: n = 48 (3.000 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 13: n = 50 (3.125 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 14: n = 52 (3.250 bpw)
    (0xF75D_60FF, 19, 0x8E6E_8F9A, 0x8E25_8FFE), // 15: n = 54 (3.375 bpw)
    (0x8243_9F67, 19, 0x8E6E_8F9A, 0x8E25_8FAE), // 16: n = 56 (3.500 bpw)
    (0xE2C7_FC0D, 19, 0x8F40_8FB0, 0x8F91_8F89), // 17: n = 58 (3.625 bpw)
    (0xE2C7_FC0D, 19, 0x8F40_8FA0, 0x8F11_8FC9), // 18: n = 60 (3.750 bpw)
    (0xE2C7_FC0D, 19, 0x8F40_8FA0, 0x8F11_8FC9), // 19: n = 62 (3.875 bpw)
    (0xE2C7_FC0D, 19, 0x8F40_8FA0, 0x8F11_8FC9), // 20: n = 64 (4.000 bpw)
];

/// Bit-rate parameter `n = 24 + 2 * rate_idx` (even, `24..=64`).
#[inline]
pub const fn stq_pair1_n(rate_idx: u8) -> usize {
    24 + 2 * (rate_idx as usize)
}

/// Convert `n ∈ {24, 26, ..., 64}` (as stored in `QuantType::StqPair1(n)`) to
/// `rate_idx ∈ 0..=20`, or `None` if invalid.
#[inline]
pub const fn stq_pair1_rate_idx(n: u8) -> Option<u8> {
    if n >= 24 && n <= 64 && (n & 1) == 0 {
        Some((n - 24) / 2)
    } else {
        None
    }
}

/// Convert GGML/Basalt type ID `192..=212` into `(n, rate_idx)`.
#[inline]
pub const fn stq_pair1_from_type_id(type_id: u32) -> Option<(u8, u8)> {
    if type_id >= STQ_PAIR1_TYPE_BASE && type_id <= STQ_PAIR1_TYPE_MAX {
        let rate_idx = (type_id - STQ_PAIR1_TYPE_BASE) as u8;
        Some((24 + 2 * rate_idx, rate_idx))
    } else {
        None
    }
}

/// Byte length of one 16×16 tile (`2 * n` bytes).
#[inline]
pub const fn stq_pair1_tile_bytes(rate_idx: u8) -> usize {
    2 * stq_pair1_n(rate_idx)
}

/// Byte length of a `[rows, cols]` STQ-Trellis `PAIR1` matrix (excluding scale vectors).
#[inline]
pub const fn stq_pair1_trellis_bytes(rows: usize, cols: usize, rate_idx: u8) -> usize {
    (rows / 16) * (cols / 16) * stq_pair1_tile_bytes(rate_idx)
}

/// Byte length of the trailing 6 FP16 Hadamard scale vectors in a v8 expert blob:
/// `[suh_g(D), svh_g(d_ff), suh_u(D), svh_u(d_ff), suh_d(d_ff), svh_d(D)]`.
#[inline]
pub const fn stq_pair1_tail_bytes(n_embd: usize, n_ff: usize) -> usize {
    6 * (n_embd + n_ff)
}

/// Byte length of a complete v8 `PAIR1` expert blob
/// `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]`.
#[inline]
pub const fn stq_pair1_expert_blob_bytes(
    n_embd: usize,
    n_ff: usize,
    gu_rate: u8,
    up_rate: u8,
    d_rate: u8,
) -> usize {
    stq_pair1_trellis_bytes(n_ff, n_embd, gu_rate)
        + stq_pair1_trellis_bytes(n_ff, n_embd, up_rate)
        + stq_pair1_trellis_bytes(n_embd, n_ff, d_rate)
        + stq_pair1_tail_bytes(n_embd, n_ff)
}

/// Byte offset of tile `(kt, nt)` inside a pair-first `[OT/2][IT][2][2*n]` matrix.
#[inline]
pub const fn stq_pair1_tile_offset(kt: usize, nt: usize, it: usize, n: usize) -> usize {
    ((nt / 2) * it + kt) * (4 * n) + (nt & 1) * (2 * n)
}

/// Exact FP16 reference decode of one masked 32-bit half-pair:
/// `f16(f16(h0 + h1) * 4096.0)`.
#[inline]
pub fn half_sum_scaled_f32(masked: u32) -> f32 {
    let h0 = f16_to_f32((masked & 0xFFFF) as u16);
    let h1 = f16_to_f32((masked >> 16) as u16);
    let sum_h = f16_to_f32(f32_to_f16(h0 + h1));
    f16_to_f32(f32_to_f16(sum_h * 4096.0))
}

/// Pure integer exact decode of one masked 32-bit half-pair in `×4096` units
/// (`|out| <= 15464`, exact match to `(h0 + h1) * 4096 * 4096` before FP16 rounding).
#[inline]
pub fn half_sum_scaled_i32(masked: u32) -> i32 {
    #[inline]
    fn half_mag_signed(h: u32) -> i32 {
        let x = (h & 0x0FFF) as i32;
        let u = x + (x - 2048).max(0);
        let mag = u + (u - 4096).max(0);
        if (h & 0x8000) != 0 {
            -mag
        } else {
            mag
        }
    }
    half_mag_signed(masked & 0xFFFF) + half_mag_signed(masked >> 16)
}

/// Extract 16-bit tail-biting codeword `j ∈ 0..128` from a tile's `nw = n / 2` LE `u32` words.
#[inline]
pub fn extract_codeword(w32: &[u32], j: usize, n: usize, nw: usize) -> u32 {
    let e = ((2 * j + 2) * n) >> 4;
    let hi = (e - 1) / 32;
    let lo = (hi + nw - 1) % nw;
    let v64 = ((w32[lo] as u64) << 32) | (w32[hi] as u64);
    ((v64 >> ((hi + 1) * 32 - e)) & 0xFFFF) as u32
}

/// Decode one 16×16 `PAIR1` tile into row-major `[16, 16]` `i32` weights scaled by `4096`.
pub fn decode_pair1_tile_i32(tile: &[u8], rate_idx: u8, out: &mut [i32; 256]) {
    let (mult, rot, mask0, mask1) = PAIR1_PARAMS[rate_idx as usize];
    let n = stq_pair1_n(rate_idx);
    let nw = n / 2;
    let mut w32 = [0u32; 32];
    for (i, dst) in w32[..nw].iter_mut().enumerate() {
        *dst = u32::from_le_bytes(tile[4 * i..4 * i + 4].try_into().unwrap());
    }
    for j in 0..128usize {
        let cw = extract_codeword(&w32[..nw], j, n, nw);
        let prod = cw.wrapping_mul(mult);
        let rprod = prod.rotate_left(rot);
        let w0 = half_sum_scaled_i32(prod & mask0);
        let w1 = half_sum_scaled_i32(rprod & mask1);
        let in_c = 2 * ((j / 4) % 4) + 8 * (j % 2);
        let out_r = (j / 16) + 8 * ((j % 4) / 2);
        out[out_r * 16 + in_c] = w0;
        out[out_r * 16 + in_c + 1] = w1;
    }
}

/// Decode one 16×16 `PAIR1` tile into row-major `[16, 16]` `f32` weights (exact FP16 path).
pub fn decode_pair1_tile_f32(tile: &[u8], rate_idx: u8, out: &mut [f32; 256]) {
    let (mult, rot, mask0, mask1) = PAIR1_PARAMS[rate_idx as usize];
    let n = stq_pair1_n(rate_idx);
    let nw = n / 2;
    let mut w32 = [0u32; 32];
    for (i, dst) in w32[..nw].iter_mut().enumerate() {
        *dst = u32::from_le_bytes(tile[4 * i..4 * i + 4].try_into().unwrap());
    }
    for j in 0..128usize {
        let cw = extract_codeword(&w32[..nw], j, n, nw);
        let prod = cw.wrapping_mul(mult);
        let rprod = prod.rotate_left(rot);
        let w0 = half_sum_scaled_f32(prod & mask0);
        let w1 = half_sum_scaled_f32(rprod & mask1);
        let in_c = 2 * ((j / 4) % 4) + 8 * (j % 2);
        let out_r = (j / 16) + 8 * ((j % 4) / 2);
        out[out_r * 16 + in_c] = w0;
        out[out_r * 16 + in_c + 1] = w1;
    }
}

/// Normalized Sylvester-Hadamard-128 transform in-place over every 128-element block.
pub fn hadamard_128_inplace(x: &mut [f32]) {
    const INV_SQRT128: f32 = 0.088_388_35; // 1 / sqrt(128)
    debug_assert!(x.len().is_multiple_of(STQ_HADAMARD_DIM));
    for blk in x.as_chunks_mut::<STQ_HADAMARD_DIM>().0 {
        let mut step = 1usize;
        while step < STQ_HADAMARD_DIM {
            let mut base = 0usize;
            while base < STQ_HADAMARD_DIM {
                for j in 0..step {
                    let a = blk[base + j];
                    let b = blk[base + j + step];
                    blk[base + j] = a + b;
                    blk[base + j + step] = a - b;
                }
                base += 2 * step;
            }
            step <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= INV_SQRT128;
        }
    }
}

/// Reference `PAIR1` matrix multiplication:
/// `out[t, :] = svh ⊙ H_n(W_inner @ H_k(suh ⊙ x[t, :]))` for `t = 0..m`.
#[allow(clippy::too_many_arguments)]
pub fn stq_pair1_matvec_ref(
    trellis: &[u8],
    rate_idx: u8,
    suh_f16: &[u8],
    svh_f16: &[u8],
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(k.is_multiple_of(128) && n.is_multiple_of(128));
    let it = k / 16;
    let ot = n / 16;
    let rate_n = stq_pair1_n(rate_idx);
    let tile_b = 2 * rate_n;

    // 1. Pre-scale by suh_f16 and apply H_128 per row
    let mut xh = vec![0f32; m * k];
    for t in 0..m {
        let src = &x[t * k..(t + 1) * k];
        let dst = &mut xh[t * k..(t + 1) * k];
        for i in 0..k {
            let s = f16_to_f32(u16::from_le_bytes([suh_f16[2 * i], suh_f16[2 * i + 1]]));
            dst[i] = src[i] * s;
        }
        hadamard_128_inplace(dst);
    }

    // 2. Inner matmul over 16×16 tiles
    out[..m * n].fill(0.0);
    let mut tile_w = [0f32; 256];
    for nt in 0..ot {
        for kt in 0..it {
            let off = stq_pair1_tile_offset(kt, nt, it, rate_n);
            decode_pair1_tile_f32(&trellis[off..off + tile_b], rate_idx, &mut tile_w);
            for t in 0..m {
                let x_blk = &xh[t * k + kt * 16..t * k + kt * 16 + 16];
                let y_blk = &mut out[t * n + nt * 16..t * n + nt * 16 + 16];
                for r in 0..16 {
                    let wr = &tile_w[r * 16..(r + 1) * 16];
                    let mut acc = 0f32;
                    for c in 0..16 {
                        acc += wr[c] * x_blk[c];
                    }
                    y_blk[r] += acc;
                }
            }
        }
    }

    // 3. Apply H_128 and post-scale by svh_f16
    for t in 0..m {
        let dst = &mut out[t * n..(t + 1) * n];
        hadamard_128_inplace(dst);
        for i in 0..n {
            let s = f16_to_f32(u16::from_le_bytes([svh_f16[2 * i], svh_f16[2 * i + 1]]));
            dst[i] *= s;
        }
    }
}

/// Reference v8 `PAIR1` SwiGLU expert evaluation on a full expert blob
/// `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]`.
#[allow(clippy::too_many_arguments)]
pub fn stq_pair1_expert_ref(
    blob: &[u8],
    gu_rate: u8,
    up_rate: u8,
    d_rate: u8,
    x: &[f32],
    m: usize,
    n_embd: usize,
    n_ff: usize,
    limit: f32,
    out: &mut [f32],
) {
    let g_bytes = stq_pair1_trellis_bytes(n_ff, n_embd, gu_rate);
    let u_bytes = stq_pair1_trellis_bytes(n_ff, n_embd, up_rate);
    let d_bytes = stq_pair1_trellis_bytes(n_embd, n_ff, d_rate);
    let tail_off = g_bytes + u_bytes + d_bytes;
    let tail = &blob[tail_off..tail_off + stq_pair1_tail_bytes(n_embd, n_ff)];
    let suh_g = &tail[0..2 * n_embd];
    let svh_g = &tail[2 * n_embd..2 * (n_embd + n_ff)];
    let suh_u = &tail[2 * (n_embd + n_ff)..2 * (2 * n_embd + n_ff)];
    let svh_u = &tail[2 * (2 * n_embd + n_ff)..2 * (2 * n_embd + 2 * n_ff)];
    let suh_d = &tail[2 * (2 * n_embd + 2 * n_ff)..2 * (2 * n_embd + 3 * n_ff)];
    let svh_d = &tail[2 * (2 * n_embd + 3 * n_ff)..2 * (3 * n_embd + 3 * n_ff)];

    let mut g = vec![0f32; m * n_ff];
    let mut u = vec![0f32; m * n_ff];
    stq_pair1_matvec_ref(
        &blob[0..g_bytes],
        gu_rate,
        suh_g,
        svh_g,
        x,
        m,
        n_embd,
        n_ff,
        &mut g,
    );
    stq_pair1_matvec_ref(
        &blob[g_bytes..g_bytes + u_bytes],
        up_rate,
        suh_u,
        svh_u,
        x,
        m,
        n_embd,
        n_ff,
        &mut u,
    );
    let mut act = vec![0f32; m * n_ff];
    for i in 0..m * n_ff {
        let gv = if limit > 0.0 { g[i].min(limit) } else { g[i] };
        let uv = if limit > 0.0 {
            u[i].clamp(-limit, limit)
        } else {
            u[i]
        };
        let sig = 1.0 / (1.0 + (-gv).exp());
        act[i] = gv * sig * uv;
    }
    stq_pair1_matvec_ref(
        &blob[g_bytes + u_bytes..tail_off],
        d_rate,
        suh_d,
        svh_d,
        &act,
        m,
        n_ff,
        n_embd,
        out,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair1_integer_decoder_matches_fp16_across_all_rates_and_codewords() {
        for (rate_idx, &(mult, rot, mask0, mask1)) in PAIR1_PARAMS.iter().enumerate() {
            let mut max_err = 0f32;
            let mut max_abs_i32 = 0i32;
            for cw in 0u32..=65535 {
                let prod = cw.wrapping_mul(mult);
                let rprod = prod.rotate_left(rot);
                for masked in [prod & mask0, rprod & mask1] {
                    let f_ref = half_sum_scaled_f32(masked);
                    let i_val = half_sum_scaled_i32(masked);
                    max_abs_i32 = max_abs_i32.max(i_val.abs());
                    let f_int = (i_val as f32) * (1.0 / 4096.0);
                    let err = (f_ref - f_int).abs();
                    max_err = max_err.max(err);
                }
            }
            // Maximum difference is strictly FP16 rounding of `h0 + h1` (<= 2e-3).
            assert!(
                max_err <= 2.5e-3,
                "rate {rate_idx} (n={}): max_err={max_err:.3e}",
                stq_pair1_n(rate_idx as u8)
            );
            assert!(
                max_abs_i32 <= 16384,
                "rate {rate_idx}: max_abs_i32={max_abs_i32}"
            );
        }
    }

    #[test]
    fn hadamard_128_is_involutory() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17).sin()).collect();
        let mut x = orig.clone();
        hadamard_128_inplace(&mut x);
        hadamard_128_inplace(&mut x);
        let max_err = orig
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_err < 1e-5, "H(H(x)) error {max_err:.3e}");
    }
}
