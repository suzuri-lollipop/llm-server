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
        QuantType::Mxfp4 => {
            let d = e8m0_to_f32_half(b[0]);
            for j in 0..16 {
                let byte = b[1 + j];
                y[j] = KVALUES_FP4[(byte & 0x0f) as usize] as f32 * d;
                y[j + 16] = KVALUES_FP4[(byte >> 4) as usize] as f32 * d;
            }
        }
        QuantType::E4M3 => {
            for (o, v) in y.iter_mut().enumerate() {
                *v = e4m3_to_f32(b[o]);
            }
        }
        QuantType::Mxfp8 => {
            let d = ue8m0_to_f32_zero_nan(b[0]);
            for j in 0..32 {
                let v = e4m3_to_f32(b[1 + j]);
                y[j] = if v.is_nan() { 0.0 } else { v * d };
            }
        }
        QuantType::Iq4Nl => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..18];
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
        QuantType::Iq2Xxs => {
            let d = f16_to_f32(rd_u16(b, 0));
            for ib32 in 0..8 {
                let off = 2 + 8 * ib32;
                let aux1 = rd_u32(b, off + 4);
                let db = (d * (0.5 + (aux1 >> 28) as f32)) * 0.25;
                for l in 0..4 {
                    let g = crate::iq_grids::KGRID_IQ2_XXS[b[off + l] as usize];
                    let signs = ksigns_iq2xs(((aux1 >> (7 * l)) & 0x7f) as u8);
                    for j in 0..8 {
                        let mag = IQ2_VALS[((g >> (2 * j)) & 3) as usize] as f32;
                        let s = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                        y[32 * ib32 + 8 * l + j] = (db * mag) * s;
                    }
                }
            }
        }
        QuantType::Iq2Xs => {
            let d = f16_to_f32(rd_u16(b, 0));
            let scales = &b[66..74];
            for ib32 in 0..8 {
                let db = [
                    (d * (0.5 + (scales[ib32] & 0x0f) as f32)) * 0.25,
                    (d * (0.5 + (scales[ib32] >> 4) as f32)) * 0.25,
                ];
                for l in 0..4 {
                    let q16 = rd_u16(b, 2 + 2 * (4 * ib32 + l));
                    let g = crate::iq_grids::KGRID_IQ2_XS[(q16 & 0x1ff) as usize];
                    let signs = ksigns_iq2xs((q16 >> 9) as u8);
                    let dl = db[l >> 1];
                    for j in 0..8 {
                        let mag = IQ2_VALS[((g >> (2 * j)) & 3) as usize] as f32;
                        let s = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                        y[32 * ib32 + 8 * l + j] = (dl * mag) * s;
                    }
                }
            }
        }
        QuantType::Iq2S => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..34];
            let signs_arr = &b[34..66];
            let qh = &b[66..74];
            let scales = &b[74..82];
            for ib32 in 0..8 {
                let db = [
                    (d * (0.5 + (scales[ib32] & 0x0f) as f32)) * 0.25,
                    (d * (0.5 + (scales[ib32] >> 4) as f32)) * 0.25,
                ];
                for l in 0..4 {
                    let dl = db[l >> 1];
                    let gidx =
                        qs[4 * ib32 + l] as usize | ((((qh[ib32] >> (2 * l)) & 3) as usize) << 8);
                    let g = crate::iq_grids::KGRID_IQ2_S[gidx];
                    let sgn = signs_arr[4 * ib32 + l];
                    for j in 0..8 {
                        let mag = IQ2_VALS[((g >> (2 * j)) & 3) as usize] as f32;
                        let s = if sgn & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                        y[32 * ib32 + 8 * l + j] = (dl * mag) * s;
                    }
                }
            }
        }
        QuantType::Iq3Xxs => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..66];
            for ib32 in 0..8 {
                let aux32 = rd_u32(b, 66 + 4 * ib32);
                let db = (d * (0.5 + (aux32 >> 28) as f32)) * 0.5;
                for l in 0..4 {
                    let signs = ksigns_iq2xs(((aux32 >> (7 * l)) & 0x7f) as u8);
                    let g1 = crate::iq_grids::KGRID_IQ3_XXS[qs[8 * ib32 + 2 * l] as usize];
                    let g2 = crate::iq_grids::KGRID_IQ3_XXS[qs[8 * ib32 + 2 * l + 1] as usize];
                    for j in 0..4 {
                        let m1 = IQ3XXS_VALS[((g1 >> (3 * j)) & 7) as usize] as f32;
                        let m2 = IQ3XXS_VALS[((g2 >> (3 * j)) & 7) as usize] as f32;
                        let s1 = if signs & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                        let s2 = if signs & (1u8 << (j + 4)) != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                        y[32 * ib32 + 8 * l + j] = (db * m1) * s1;
                        y[32 * ib32 + 8 * l + j + 4] = (db * m2) * s2;
                    }
                }
            }
        }
        QuantType::Iq3S => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..66];
            let qh = &b[66..74];
            let signs_arr = &b[74..106];
            let scales = &b[106..110];
            for ib32 in 0..8 {
                let sc4 = if ib32 & 1 == 0 {
                    scales[ib32 >> 1] & 0x0f
                } else {
                    scales[ib32 >> 1] >> 4
                };
                let db = d * (1 + 2 * sc4 as i32) as f32;
                for l in 0..4 {
                    let gidx1 = qs[8 * ib32 + 2 * l] as usize
                        | ((((qh[ib32] >> (2 * l)) & 1) as usize) << 8);
                    let gidx2 = qs[8 * ib32 + 2 * l + 1] as usize
                        | ((((qh[ib32] >> (2 * l + 1)) & 1) as usize) << 8);
                    let g1 = crate::iq_grids::KGRID_IQ3_S[gidx1];
                    let g2 = crate::iq_grids::KGRID_IQ3_S[gidx2];
                    let sgn = signs_arr[4 * ib32 + l];
                    for j in 0..4 {
                        let m1 = (2 * ((g1 >> (3 * j)) & 7) + 1) as f32;
                        let m2 = (2 * ((g2 >> (3 * j)) & 7) + 1) as f32;
                        let s1 = if sgn & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                        let s2 = if sgn & (1u8 << (j + 4)) != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                        y[32 * ib32 + 8 * l + j] = (db * m1) * s1;
                        y[32 * ib32 + 8 * l + j + 4] = (db * m2) * s2;
                    }
                }
            }
        }
        QuantType::Iq1S => {
            let d = f16_to_f32(rd_u16(b, 0));
            let qs = &b[2..34];
            for ib in 0..8 {
                let q = rd_u16(b, 34 + 2 * ib);
                let dl = d * (2 * ((q >> 12) & 7) + 1) as f32;
                let delta = if q & 0x8000 != 0 { -0.125f32 } else { 0.125f32 };
                for l in 0..4 {
                    let gidx = qs[4 * ib + l] as usize | ((((q >> (3 * l)) & 7) as usize) << 8);
                    let g = crate::iq_grids::KGRID_IQ1_S[gidx];
                    for j in 0..8 {
                        let gv = (((g >> (2 * j)) & 3) as i8 - 1) as f32;
                        y[32 * ib + 8 * l + j] = dl * (gv + delta);
                    }
                }
            }
        }
        QuantType::Iq1M => {
            let qs = &b[0..32];
            let qh = &b[32..48];
            let sc = [rd_u16(b, 48), rd_u16(b, 50), rd_u16(b, 52), rd_u16(b, 54)];
            let d_u16 = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00f0)
                | ((sc[2] >> 4) & 0x0f00)
                | (sc[3] & 0xf000);
            let d = f16_to_f32(d_u16);
            for g in 0..32 {
                let sb = g >> 1;
                let sc3 = (sc[sb >> 2] >> (3 * (sb & 3))) & 7;
                let dl = d * (2 * sc3 + 1) as f32;
                let nib = (qh[g >> 1] >> (4 * (g & 1))) & 0x0f;
                let gidx = qs[g] as usize | (((nib & 7) as usize) << 8);
                let delta = if nib & 8 != 0 { -0.125f32 } else { 0.125f32 };
                let grid = crate::iq_grids::KGRID_IQ1_S[gidx];
                for j in 0..8 {
                    let gv = (((grid >> (2 * j)) & 3) as i8 - 1) as f32;
                    y[8 * g + j] = dl * (gv + delta);
                }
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

/// E2M1 codebook of MXFP4 / NVFP4 (ggml `kvalues_fp4`, 2x OCP E2M1).
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Non-linear 4-bit codebook of IQ4_NL (ggml `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const IQ2_VALS: [u8; 4] = [8, 25, 43, 0];
const IQ3XXS_VALS: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];

/// Even-parity 8-bit sign mask for 7-bit IQ2/IQ3 sign index `s in 0..128`.
#[inline]
pub const fn ksigns_iq2xs(s: u8) -> u8 {
    s | (((s.count_ones() as u8) & 1) << 7)
}

/// MXFP4 shared E8M0 half-scale (`0.5 * 2^(e - 127) = 2^(e - 128)`), matching
/// `ggml_e8m0_to_fp32_half` bit-for-bit (including `e = 0, 1` subnormals and `e = 255 -> 2^127`).
#[inline]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000u32 << e)
    } else {
        f32::from_bits(((e - 1) as u32) << 23)
    }
}

/// Basalt MXFP8 UE8M0 scale (`0xff -> 0.0`, `0 -> 2^-127`, else `2^(e - 127)`).
#[inline]
pub fn ue8m0_to_f32_zero_nan(e: u8) -> f32 {
    if e == 0xff {
        0.0
    } else if e == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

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

/// Round-to-nearest-even conversion to OCP FP8 E4M3 (bias 7, max finite `±448.0`,
/// never emits `0x7f`/`0xff` NaN). Bit-exact with `dsv41_f32_to_e4m3_rne` in `lk_cuda.cu`.
#[inline]
pub fn f32_to_e4m3_rne(x: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let ax = bits & 0x7fff_ffff;
    if ax >= 0x43e0_0000 {
        return sign | 0x7e;
    }
    let f_exp = ((ax >> 23) & 0xff) as i32;
    let f_man = ax & 0x7f_ffff;
    let e4 = f_exp - 120;
    if e4 <= 0 {
        if e4 < -3 {
            return sign;
        }
        let full_man = 0x80_0000u32 | f_man;
        let shift = (21 - e4) as u32;
        let mut m = full_man >> shift;
        let rem = full_man & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        return sign | (m as u8);
    }
    let mut m = f_man >> 20;
    let rem = f_man & 0x0f_ffff;
    if rem > 0x08_0000 || (rem == 0x08_0000 && (m & 1) == 1) {
        m += 1;
    }
    let code = (((e4 as u32) << 3) + m).min(0x7e);
    sign | (code as u8)
}

/// Exact power-of-two `ceil(log2(r)) + 127` E8M0 byte from positive ratio `r`,
/// using pure IEEE-754 bit extraction (bit-exact across CPU and CUDA).
#[inline]
pub fn ceil_e8m0_from_ratio(r: f32, max_e: i32) -> u8 {
    if !r.is_finite() || r <= 0.0 {
        return 0;
    }
    let bits = r.to_bits();
    let f_exp = ((bits >> 23) & 0xff) as i32;
    let f_man = bits & 0x7f_ffff;
    if f_exp == 0 {
        0
    } else {
        (f_exp + i32::from(f_man != 0)).clamp(0, max_e) as u8
    }
}

/// Exact round-to-nearest-even E2M1 code (in `KVALUES_FP4` units `[0,1,2,3,4,6,8,12]`)
/// for value `v` with inverse scale `inv_d = 1.0 / d`.
#[inline]
pub fn f32_to_e2m1_rne(v: f32, inv_d: f32) -> u8 {
    if !v.is_finite() || inv_d <= 0.0 {
        return 0;
    }
    let ax = v.abs() * inv_d;
    let mag: u8 = if ax <= 0.5 {
        0
    } else if ax < 1.5 {
        1
    } else if ax <= 2.5 {
        2
    } else if ax < 3.5 {
        3
    } else if ax <= 5.0 {
        4
    } else if ax < 7.0 {
        5
    } else if ax <= 10.0 {
        6
    } else {
        7
    };
    if mag == 0 {
        0
    } else if v.to_bits() & 0x8000_0000 != 0 {
        mag | 8
    } else {
        mag
    }
}

/// Quantize one 32-element block into 33 bytes of MXFP8 (`1 UE8M0 scale + 32 E4M3 codes`).
#[inline]
pub fn quantize_block32_mxfp8(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), 32);
    debug_assert_eq!(dst.len(), 33);
    let mut amax = 0.0f32;
    for &v in src {
        if v.is_finite() {
            amax = amax.max(v.abs());
        }
    }
    if amax == 0.0 {
        dst[0] = 0xff;
        dst[1..33].fill(0);
        return;
    }
    let e = ceil_e8m0_from_ratio(amax * (1.0f32 / 448.0f32), 254);
    let d = ue8m0_to_f32_zero_nan(e);
    let inv_d = 1.0f32 / d;
    dst[0] = e;
    for j in 0..32 {
        let v = if src[j].is_finite() { src[j] } else { 0.0 };
        dst[1 + j] = f32_to_e4m3_rne((v * inv_d).clamp(-448.0, 448.0));
    }
}

/// In-place MXFP8 quantize-dequantize roundtrip on a slice whose length is a multiple of 32.
pub fn roundtrip_mxfp8_slice(buf: &mut [f32]) {
    let mut blk = [0u8; 33];
    for chunk in buf.as_chunks_mut::<32>().0 {
        quantize_block32_mxfp8(chunk, &mut blk);
        let d = ue8m0_to_f32_zero_nan(blk[0]);
        for j in 0..32 {
            let v = e4m3_to_f32(blk[1 + j]);
            chunk[j] = if v.is_nan() { 0.0 } else { v * d };
        }
    }
}

/// Quantize one 16-element sub-block into NVFP4 `(ue4m3_scale, 8 packed E2M1 nibble bytes)`.
#[inline]
pub fn quantize_subblock16_nvfp4(src: &[f32]) -> (u8, [u8; 8]) {
    debug_assert_eq!(src.len(), 16);
    let mut amax = 0.0f32;
    for &v in src {
        if v.is_finite() {
            amax = amax.max(v.abs());
        }
    }
    if amax == 0.0 {
        return (0, [0u8; 8]);
    }
    let sc = (f32_to_e4m3_rne(amax * (1.0f32 / 6.0f32)) & 0x7f).clamp(1, 0x7e);
    let d = ue4m3_to_f32(sc);
    let inv_d = 1.0f32 / d;
    let mut nib = [0u8; 8];
    for j in 0..8 {
        let lo = f32_to_e2m1_rne(src[j], inv_d);
        let hi = f32_to_e2m1_rne(src[j + 8], inv_d);
        nib[j] = lo | (hi << 4);
    }
    (sc, nib)
}

/// In-place NVFP4 quantize-dequantize roundtrip on a slice whose length is a multiple of 16.
pub fn roundtrip_nvfp4_slice(buf: &mut [f32]) {
    for chunk in buf.as_chunks_mut::<16>().0 {
        let (sc, nib) = quantize_subblock16_nvfp4(chunk);
        let d = ue4m3_to_f32(sc);
        for j in 0..8 {
            let b = nib[j];
            chunk[j] = KVALUES_FP4[(b & 0x0f) as usize] as f32 * d;
            chunk[j + 8] = KVALUES_FP4[(b >> 4) as usize] as f32 * d;
        }
    }
}

/// Quantize one 32-element block into MXFP4 `(e8m0_scale, 16 packed E2M1 nibble bytes)`
/// using bit-exact IEEE-754 scale extraction and RNE E2M1 rounding.
#[inline]
pub fn quantize_block32_mxfp4_rne(src: &[f32]) -> (u8, [u8; 16]) {
    debug_assert_eq!(src.len(), 32);
    let mut amax = 0.0f32;
    for &v in src {
        if v.is_finite() {
            amax = amax.max(v.abs());
        }
    }
    if amax == 0.0 {
        return (0, [0u8; 16]);
    }
    let e = ceil_e8m0_from_ratio(amax * (1.0f32 / 6.0f32), 254);
    let d = e8m0_to_f32_half(e);
    let inv_d = 1.0f32 / d;
    let mut nib = [0u8; 16];
    for j in 0..16 {
        let lo = f32_to_e2m1_rne(src[j], inv_d);
        let hi = f32_to_e2m1_rne(src[j + 16], inv_d);
        nib[j] = lo | (hi << 4);
    }
    (e, nib)
}

/// In-place MXFP4 quantize-dequantize roundtrip on a slice whose length is a multiple of 32.
pub fn roundtrip_mxfp4_slice(buf: &mut [f32]) {
    for chunk in buf.as_chunks_mut::<32>().0 {
        let (e, nib) = quantize_block32_mxfp4_rne(chunk);
        let d = e8m0_to_f32_half(e);
        for j in 0..16 {
            let b = nib[j];
            chunk[j] = KVALUES_FP4[(b & 0x0f) as usize] as f32 * d;
            chunk[j + 16] = KVALUES_FP4[(b >> 4) as usize] as f32 * d;
        }
    }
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
pub fn quantize_row_mxfp4(x: &[f32], out: &mut Vec<u8>) {
    for b in x.chunks(32) {
        let max = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        // Max representable magnitude in KVALUES_FP4 is 12 * e8m0_to_f32_half(e) = 6 * 2^(e - 127).
        let e: u8 = if max == 0.0 {
            0
        } else {
            let exp = (max / 6.0).log2().ceil() as i32 + 127;
            exp.clamp(0, 254) as u8
        };
        let d = e8m0_to_f32_half(e);
        out.push(e);
        let mut nib = [0u8; 16];
        for (i, &v) in b.iter().enumerate() {
            let target = if d > 0.0 { v / d } else { 0.0 };
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for (c, &kv) in KVALUES_FP4.iter().enumerate() {
                let err = (target - kv as f32).abs();
                if err < best_err {
                    best_err = err;
                    best = c as u8;
                }
            }
            if i < 16 {
                nib[i] |= best;
            } else {
                nib[i - 16] |= best << 4;
            }
        }
        out.extend_from_slice(&nib);
    }
}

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

    #[test]
    fn dsv41_mxfp8_nvfp4_mxfp4_roundtrips() {
        // Exact E4M3 boundaries & RNE midpoints
        assert_eq!(f32_to_e4m3_rne(0.0), 0x00);
        assert_eq!(e4m3_to_f32(f32_to_e4m3_rne(448.0)), 448.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3_rne(-500.0)), -448.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3_rne(1.0)), 1.0);
        assert_eq!(
            e4m3_to_f32(f32_to_e4m3_rne(2.0f32.powi(-9))),
            2.0f32.powi(-9)
        );
        // E2M1 RNE midpoint checks (in KVALUES_FP4 units, d=1.0 -> inv_d=1.0)
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(0.5, 1.0) as usize], 0);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(1.5, 1.0) as usize], 2);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(2.5, 1.0) as usize], 2);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(3.5, 1.0) as usize], 4);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(5.0, 1.0) as usize], 4);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(7.0, 1.0) as usize], 8);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(10.0, 1.0) as usize], 8);
        assert_eq!(KVALUES_FP4[f32_to_e2m1_rne(-10.1, 1.0) as usize], -12);

        // Zero blocks stay exact zero
        let mut z = vec![0.0f32; 64];
        roundtrip_mxfp8_slice(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));
        roundtrip_nvfp4_slice(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));
        roundtrip_mxfp4_slice(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));

        // Non-zero signal accuracy checks
        let orig: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.19).collect();
        let mut a = orig.clone();
        roundtrip_mxfp8_slice(&mut a);
        let err8 = orig
            .iter()
            .zip(&a)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err8 < 0.35, "mxfp8 max err {err8}");

        let mut b = orig.clone();
        roundtrip_nvfp4_slice(&mut b);
        let err_nv = orig
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err_nv < 1.2, "nvfp4 max err {err_nv}");

        let mut c = orig.clone();
        roundtrip_mxfp4_slice(&mut c);
        let err_mx = orig
            .iter()
            .zip(&c)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err_mx < 1.6, "mxfp4 max err {err_mx}");
    }
}
