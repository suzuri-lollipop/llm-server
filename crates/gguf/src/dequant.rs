//! Numeric conversions and block dequantization.
//!
//! Clean-room implementation from the *format specification* (see
//! `docs/ir/01-gguf-and-quantization.md`): every function below is a direct
//! transcription of the per-block arithmetic into safe Rust operating on byte
//! offsets, so no `#[repr(C)]` layout assumptions are needed.

use engine_core::{EngineError, QuantType};

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 => {
            // subnormal: +/- frac * 2^-24
            let v = (frac as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        0x1f => (sign << 31) | 0x7f80_0000 | (frac << 13),
        _ => (sign << 31) | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

/// Round-to-nearest-even conversion, matching IEEE 754 binary16 semantics.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        // inf / nan
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00; // overflow -> inf
    }
    if e <= 0 {
        // subnormal or zero
        if e < -10 {
            return sign;
        }
        let mant = mant | 0x80_0000;
        let shift = (14 - e) as u32; // 14..=24
        let mut m = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1; // may carry into the exponent, which is exactly right
    }
    sign | (((e as u32) << 10) + m) as u16
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 {
        // preserve nan payload, quiet it
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits + round) >> 16) as u16
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Dequantize `src` (whole blocks of `dtype`) into `dst`.
///
/// `dst.len()` must equal `src.len() / bytes_per_block * block_size`.
pub fn dequantize_into(dtype: QuantType, src: &[u8], dst: &mut [f32]) -> Result<(), EngineError> {
    let bs = dtype.block_size();
    let bpb = dtype
        .bytes_per_block()
        .ok_or_else(|| EngineError::Format(format!("{dtype} has no known block layout")))?;
    if !src.len().is_multiple_of(bpb) {
        return Err(EngineError::Format(format!(
            "{dtype}: {} bytes is not a multiple of the {}-byte block",
            src.len(),
            bpb
        )));
    }
    let nb = src.len() / bpb;
    if dst.len() != nb * bs {
        return Err(EngineError::Format(format!(
            "{dtype}: destination has {} elements, expected {}",
            dst.len(),
            nb * bs
        )));
    }
    for i in 0..nb {
        let b = &src[i * bpb..(i + 1) * bpb];
        let y = &mut dst[i * bs..(i + 1) * bs];
        dequant_block(dtype, b, y)?;
    }
    Ok(())
}

fn dequant_block(dt: QuantType, b: &[u8], y: &mut [f32]) -> Result<(), EngineError> {
    match dt {
        QuantType::F32 => {
            for (o, v) in y.iter_mut().enumerate() {
                *v = f32::from_le_bytes([b[4 * o], b[4 * o + 1], b[4 * o + 2], b[4 * o + 3]]);
            }
        }
        QuantType::Fp16 => {
            for (o, v) in y.iter_mut().enumerate() {
                *v = f16_to_f32(rd_u16(b, 2 * o));
            }
        }
        QuantType::Bf16 => {
            for (o, v) in y.iter_mut().enumerate() {
                *v = bf16_to_f32(rd_u16(b, 2 * o));
            }
        }
        QuantType::Q4_0 => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..18];
            for j in 0..16 {
                y[j] = ((qs[j] & 0x0f) as i32 - 8) as f32 * d;
                y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
            }
        }
        QuantType::Q4_1 => {
            let d = f16_to_f32(rd_u16(b, 0));
            let m = f16_to_f32(rd_u16(b, 2));
            let qs = &b[4..20];
            for j in 0..16 {
                y[j] = (qs[j] & 0x0f) as f32 * d + m;
                y[j + 16] = (qs[j] >> 4) as f32 * d + m;
            }
        }
        QuantType::Q5_0 => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qh = rd_u32(b, 2);
            let qs = &b[6..22];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                y[j] = (((qs[j] & 0x0f) as i32 | xh0) - 16) as f32 * d;
                y[j + 16] = (((qs[j] >> 4) as i32 | xh1) - 16) as f32 * d;
            }
        }
        QuantType::Q5_1 => {
            let d = f16_to_f32(rd_u16(b, 0));
            let m = f16_to_f32(rd_u16(b, 2));
            let qh = rd_u32(b, 4);
            let qs = &b[8..24];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                y[j] = (((qs[j] & 0x0f) as i32 | xh0) as f32) * d + m;
                y[j + 16] = (((qs[j] >> 4) as i32 | xh1) as f32) * d + m;
            }
        }
        QuantType::Q8_0 => {
            let d = f16_to_f32(rd_u16(b, 0));
            for j in 0..32 {
                y[j] = (b[2 + j] as i8) as f32 * d;
            }
        }
        QuantType::Q2K => {
            let scales = &b[0..16];
            let qs = &b[16..80];
            let d = f16_to_f32(rd_u16(b, 80));
            let dmin = f16_to_f32(rd_u16(b, 82));
            let mut is = 0usize;
            let mut yi = 0usize;
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                let mut shift = 0u32;
                for _j in 0..4 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xf) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[yi + l] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                    }
                    yi += 16;
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xf) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        y[yi + l] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                    }
                    yi += 16;
                    shift += 2;
                }
            }
        }
        QuantType::Q3K => {
            let hm = &b[0..32];
            let qs = &b[32..96];
            // 12 scale bytes expand to 16 bytes of int8 "scales - 32"
            let mut aux = [0u32; 4];
            aux[0] = rd_u32(b, 96);
            aux[1] = rd_u32(b, 100);
            let tmp = rd_u32(b, 104);
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
            aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
            let scales: [i8; 16] = bytemuck_cast(aux);
            let d_all = f16_to_f32(rd_u16(b, 108));
            let mut is = 0usize;
            let mut yi = 0usize;
            let mut m: u8 = 1;
            for n in 0..2 {
                let q = &qs[n * 32..n * 32 + 32];
                let mut shift = 0u32;
                for _j in 0..4 {
                    let dl = d_all * (scales[is] as f32 - 32.0);
                    is += 1;
                    for l in 0..16 {
                        let hi = if hm[l] & m != 0 { 0 } else { 4 };
                        y[yi + l] = dl * (((q[l] >> shift) & 3) as i32 - hi) as f32;
                    }
                    yi += 16;
                    let dl = d_all * (scales[is] as f32 - 32.0);
                    is += 1;
                    for l in 0..16 {
                        let hi = if hm[l + 16] & m != 0 { 0 } else { 4 };
                        y[yi + l] = dl * (((q[l + 16] >> shift) & 3) as i32 - hi) as f32;
                    }
                    yi += 16;
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        QuantType::Q4K => {
            let d = f16_to_f32(rd_u16(b, 0));
            let dmin = f16_to_f32(rd_u16(b, 2));
            let sc = &b[4..16];
            let qs = &b[16..144];
            let mut is = 0usize;
            let mut yi = 0usize;
            for j in 0..4 {
                let q = &qs[j * 32..j * 32 + 32];
                let (s0, m0) = scale_min_k4(is, sc);
                let d1 = d * s0 as f32;
                let m1 = dmin * m0 as f32;
                let (s1, m1_) = scale_min_k4(is + 1, sc);
                let d2 = d * s1 as f32;
                let m2 = dmin * m1_ as f32;
                for l in 0..32 {
                    y[yi + l] = d1 * (q[l] & 0x0f) as f32 - m1;
                }
                yi += 32;
                for l in 0..32 {
                    y[yi + l] = d2 * (q[l] >> 4) as f32 - m2;
                }
                yi += 32;
                is += 2;
            }
        }
        QuantType::Q5K => {
            let d = f16_to_f32(rd_u16(b, 0));
            let dmin = f16_to_f32(rd_u16(b, 2));
            let sc = &b[4..16];
            let qh = &b[16..48];
            let qs = &b[48..176];
            let mut is = 0usize;
            let mut yi = 0usize;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for j in 0..4 {
                let ql = &qs[j * 32..j * 32 + 32];
                let (s0, m0) = scale_min_k4(is, sc);
                let d1 = d * s0 as f32;
                let m1 = dmin * m0 as f32;
                let (s1, m1_) = scale_min_k4(is + 1, sc);
                let d2 = d * s1 as f32;
                let m2 = dmin * m1_ as f32;
                for l in 0..32 {
                    let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                    y[yi + l] = d1 * ((ql[l] & 0x0f) as i32 + hi) as f32 - m1;
                }
                yi += 32;
                for l in 0..32 {
                    let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[yi + l] = d2 * ((ql[l] >> 4) as i32 + hi) as f32 - m2;
                }
                yi += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        QuantType::Q6K => {
            let ql = &b[0..128];
            let qh = &b[128..192];
            let sc = &b[192..208];
            let d = f16_to_f32(rd_u16(b, 208));
            for n in 0..2 {
                let ql = &ql[n * 64..n * 64 + 64];
                let qh = &qh[n * 32..n * 32 + 32];
                let sc = &sc[n * 8..n * 8 + 8];
                let yo = n * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[l] & 0x0f) as i32) | (((qh[l]) & 3) as i32) << 4) - 32;
                    let q2 = (((ql[l + 32] & 0x0f) as i32) | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
                    let q3 = (((ql[l] >> 4) as i32) | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
                    let q4 = (((ql[l + 32] >> 4) as i32) | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
                    y[yo + l] = d * sc[is] as i8 as f32 * q1 as f32;
                    y[yo + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    y[yo + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    y[yo + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        QuantType::Nvfp4 => {
            // 4 sub-blocks of 16: one UE4M3 scale byte each, then 32 bytes
            // of E2M1 nibbles; within a sub-block the low nibbles come first
            for s in 0..4 {
                let d = ue4m3_to_f32(b[s]);
                for j in 0..8 {
                    let byte = b[4 + s * 8 + j];
                    y[s * 16 + j] = KVALUES_FP4[(byte & 0x0f) as usize] as f32 * d;
                    y[s * 16 + j + 8] = KVALUES_FP4[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        QuantType::E4M3 => {
            for (o, v) in y.iter_mut().enumerate() {
                *v = e4m3_to_f32(b[o]);
            }
        }
        other => {
            return Err(EngineError::Format(format!(
                "{other} dequantization is not implemented"
            )));
        }
    }
    Ok(())
}

/// E2M1 codebook of MXFP4 / NVFP4 (ggml `kvalues_fp4`).
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// UE4M3 block scale as ggml reads it (`ggml_ue4m3_to_fp32`): unsigned, 4
/// exponent bits with bias 7 and 3 mantissa bits; 0 and the NaN code give 0,
/// every other value is halved (ggml's NVFP4 convention).
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = (x >> 3) & 0xf;
    let man = (x & 7) as f32;
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    raw * 0.5
}

/// OCP FP8 E4M3 (ggml `ggml_f8_e4m3_to_fp32`): bias 7, no infinities, both
/// 0x7F and 0xFF are NaN.
pub fn e4m3_to_f32(x: u8) -> f32 {
    let ax = x & 0x7f;
    if ax == 0x7f {
        return f32::NAN;
    }
    let exp = ((ax >> 3) & 0xf) as u32;
    let man = (ax & 7) as u32;
    let value = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    };
    f32::from_bits(value.to_bits() | ((x & 0x80) as u32) << 24)
}

/// Unpack the 6-bit scale/min pair `j` from the 12 packed bytes of Q4_K/Q5_K.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | (q[j] >> 6) << 4,
        )
    }
}

#[inline]
fn bytemuck_cast(aux: [u32; 4]) -> [i8; 16] {
    // safe reinterpret of the little-endian scale bytes
    let mut out = [0i8; 16];
    for i in 0..4 {
        out[4 * i..4 * i + 4].copy_from_slice(&aux[i].to_le_bytes().map(|x| x as i8));
    }
    out
}

/// Dequantize a whole weight into a new `Vec<f32>`.
pub fn dequantize_weight(w: &engine_core::WeightData) -> Result<Vec<f32>, EngineError> {
    let mut out = vec![0f32; w.len()];
    dequantize_into(w.dtype, &w.data, &mut out)?;
    Ok(out)
}

/// Reference row quantizers (used by the test-model writer).
pub fn quantize_row_q8_0(x: &[f32], out: &mut Vec<u8>) {
    for b in x.chunks(32) {
        let max = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = max / 127.0;
        let d = if d == 0.0 { 1.0 } else { d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in b {
            let q = (v / d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
}

pub fn quantize_row_q4_0(x: &[f32], out: &mut Vec<u8>) {
    for b in x.chunks(32) {
        let max = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = max / -8.0;
        let d = if d == 0.0 { -1.0 } else { d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut nib = [0u8; 16];
        for (i, &v) in b.iter().enumerate() {
            let q = (v / d).round() + 8.0;
            let q = q.clamp(0.0, 15.0) as u8;
            if i < 16 {
                nib[i] |= q;
            } else {
                nib[i - 16] |= q << 4;
            }
        }
        out.extend_from_slice(&nib);
    }
}

pub fn quantize_row_q4_1(x: &[f32], out: &mut Vec<u8>) {
    for b in x.chunks(32) {
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in b {
            min = min.min(v);
            max = max.max(v);
        }
        let d = (max - min) / 15.0;
        let d = if d == 0.0 { 1.0 } else { d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(min).to_le_bytes());
        let mut nib = [0u8; 16];
        for (i, &v) in b.iter().enumerate() {
            let q = ((v - min) / d).round().clamp(0.0, 15.0) as u8;
            if i < 16 {
                nib[i] |= q;
            } else {
                nib[i - 16] |= q << 4;
            }
        }
        out.extend_from_slice(&nib);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_special_values() {
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1e6), 0x7c00); // inf
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x8001), -2.0f32.powi(-24)); // negative subnormal keeps its sign
        assert_eq!(f32_to_f16(f16_to_f32(0x0001)), 0x0001);
        assert_eq!(f32_to_f16(f16_to_f32(0x0400)), 0x0400); // smallest normal
                                                            // round to nearest even at the midpoint
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3c02);
        let mut rng = 12345u64;
        for _ in 0..10_000 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = f32::from_bits((rng >> 40) as u32);
            if v.is_finite() && v.abs() < 65504.0 {
                let back = f16_to_f32(f32_to_f16(v));
                let tol = (v.abs() * 2.0f32.powi(-10)).max(2.0f32.powi(-24));
                assert!((back - v).abs() <= tol, "{v} -> {back}");
            }
        }
    }

    #[test]
    fn bf16_roundtrip() {
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert!(bf16_to_f32(0x7fc0).is_nan());
    }

    #[test]
    fn quantize_dequantize_roundtrips() {
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 30.0) * 0.37).collect();
        for (qt, q) in [
            (
                QuantType::Q8_0,
                quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
            ),
            (QuantType::Q4_0, quantize_row_q4_0),
            (QuantType::Q4_1, quantize_row_q4_1),
        ] {
            let mut packed = Vec::new();
            q(&x, &mut packed);
            assert_eq!(packed.len(), 64 / 32 * qt.bytes_per_block().unwrap());
            let mut y = vec![0f32; 64];
            dequantize_into(qt, &packed, &mut y).unwrap();
            let err: f32 = x
                .iter()
                .zip(&y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            // half a quantization step at the signal's amplitude (~12.5)
            let bound = match qt {
                QuantType::Q8_0 => 12.5 / 127.0,
                QuantType::Q4_0 => 12.5 / 8.0,
                _ => 25.0 / 15.0,
            };
            assert!(err < bound, "{qt}: max err {err}");
        }
    }

    #[test]
    fn bad_sizes_are_rejected() {
        let mut y = vec![0f32; 32];
        assert!(dequantize_into(QuantType::Q4_0, &[0u8; 17], &mut y).is_err());
        assert!(dequantize_into(QuantType::Q4_0, &[0u8; 18], &mut y[..16]).is_err());
    }
}
