// Quantized GEMV kernels (AVX2 + FMA).
//
// Strategy: dequantize the weights to f32 *in registers* and accumulate
// with fused multiply-adds against the unmodified f32 activations. This
// yields the same arithmetic as the dequantize-then-multiply reference path
// (up to one ulp from FMA contraction), unlike int8-activation kernels which
// add their own activation-quantization error. Since the GEMV is memory
// bound, the extra shuffles are hidden behind the weight stream.

#include "lk_kernels.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

__attribute__((target("avx2,fma")))
static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ff;
    if (exp == 0) {
        if (frac == 0) {
            float z;
            __builtin_memcpy(&z, &sign, 4);
            return z;
        }
        return (sign ? -1.0f : 1.0f) * (float)frac * 5.9604644775390625e-8f; /* 2^-24 */
    }
    uint32_t bits = (exp == 0x1f) ? (sign | 0x7f800000u | (frac << 13)) : (sign | ((exp + 112) << 23) | (frac << 13));
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

static int cached_has_avx2 = -1;
static int cached_has_f16c = -1;

int lk_cpu_has_avx2(void) {
    int v = __atomic_load_n(&cached_has_avx2, __ATOMIC_RELAXED);
    if (v < 0) {
        __builtin_cpu_init();
        int has_avx2 = __builtin_cpu_supports("avx2");
        int has_fma  = __builtin_cpu_supports("fma");
        int has_f16c = __builtin_cpu_supports("f16c");
        v = (has_avx2 && has_fma && has_f16c) ? 1 : 0;
        __atomic_store_n(&cached_has_f16c, v, __ATOMIC_RELAXED);
        __atomic_store_n(&cached_has_avx2, v, __ATOMIC_RELAXED);
    }
    return v;
}

static inline int has_f16c_fast(void) {
    int v = __atomic_load_n(&cached_has_f16c, __ATOMIC_RELAXED);
    if (v < 0) return lk_cpu_has_avx2();
    return v;
}

static inline uint16_t f32_to_f16_scalar(float f) {
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mag  = bits & 0x7fffffffu;
    if (mag > 0x477fe000u) return (uint16_t) (sign | 0x7bffu);
    if (mag < 0x38800000u) {
        uint32_t mant = (bits & 0x7fffffu) | 0x800000u;
        int shift = 113 - (int) (mag >> 23);
        if (shift > 24) return (uint16_t) sign;
        mant += (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
        return (uint16_t) (sign | (mant >> shift));
    }
    uint32_t h = (mag - 0x38000000u) >> 13;
    uint32_t rem = (mag - 0x38000000u) & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t) (sign | h);
}

// normal f16 (exponent 1..30) -> f32 by bit shift; the two special exponents
// take the exact path
static inline float f16_to_f32_fast(uint16_t h) {
    uint32_t exp = (h >> 10) & 0x1f;
    if (exp == 0 || exp == 0x1f) return f16_to_f32(h);
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t body = ((uint32_t)(h & 0x7fffu) << 13) + 0x38000000u;
    uint32_t bits = sign | body;
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

// Q8_0 block: f16 d, int8 qs[32]
__attribute__((target("avx2,fma")))
float lk_gemv_q8_0(const uint8_t * src, const float * x, int k) {
    // two accumulators: four FMAs into one register serialize on its latency
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 34;
        const float d = f16_to_f32_fast((uint16_t)(blk[0] | (blk[1] << 8)));
        const __m256i q = _mm256_loadu_si256((const __m256i *)(blk + 2));
        const __m128i lo = _mm256_castsi256_si128(q);
        const __m128i hi = _mm256_extracti128_si256(q, 1);
        const __m256 dv = _mm256_set1_ps(d);
        const float * xb = x + b * 32;
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv), _mm256_loadu_ps(xb), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), dv), _mm256_loadu_ps(xb + 8), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv), _mm256_loadu_ps(xb + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), dv), _mm256_loadu_ps(xb + 24), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// Q4_0 block: f16 d, uint8 qs[16] (low nibbles -> first 16, high -> next 16)
__attribute__((target("avx2,fma")))
float lk_gemv_q4_0(const uint8_t * src, const float * x, int k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i lut = _mm_setr_epi8(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 18;
        const float d = f16_to_f32_fast((uint16_t)(blk[0] | (blk[1] << 8)));
        const __m128i qs = _mm_loadu_si128((const __m128i *)(blk + 2));
        const __m128i lo_n = _mm_and_si128(qs, mask);
        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(qs, 4), mask);
        const __m128i lo = _mm_shuffle_epi8(lut, lo_n);
        const __m128i hi = _mm_shuffle_epi8(lut, hi_n);
        const __m256 dv = _mm256_set1_ps(d);
        const float * xb = x + b * 32;
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv), _mm256_loadu_ps(xb), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), dv), _mm256_loadu_ps(xb + 8), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv), _mm256_loadu_ps(xb + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), dv), _mm256_loadu_ps(xb + 24), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// Q4_K: 6-bit scale/min pairs packed into 12 bytes
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Q4_K block: f16 d, f16 dmin, uint8 scales[12], uint8 qs[128]
// 8 sub-blocks of 32: y = d*sc*(nibble) - dmin*m
__attribute__((target("avx2,fma")))
float lk_gemv_q4_k(const uint8_t * src, const float * x, int k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0f);
    const int nb = k / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 144;
        const float d = f16_to_f32_fast((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32_fast((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j, scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const __m256 d1 = _mm256_set1_ps(d * sc0);
            const __m256 d2 = _mm256_set1_ps(d * sc1);
            const __m256 mm1 = _mm256_set1_ps(-(dmin * m0));
            const __m256 mm2 = _mm256_set1_ps(-(dmin * m1));
            const __m128i q0 = _mm_loadu_si128((const __m128i *)(blk + 16 + 32 * j));
            const __m128i q1 = _mm_loadu_si128((const __m128i *)(blk + 16 + 32 * j + 16));
            /* 32 bytes -> 32 low-nibble weights (y[0..32)) then 32 high-nibble weights (y[32..64)) */
            const __m128i lo0 = _mm_and_si128(q0, mask);
            const __m128i lo1 = _mm_and_si128(q1, mask);
            const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask);
            const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask);
            const __m128i parts[8] = {
                lo0, _mm_bsrli_si128(lo0, 8), lo1, _mm_bsrli_si128(lo1, 8),
                hi0, _mm_bsrli_si128(hi0, 8), hi1, _mm_bsrli_si128(hi1, 8),
            };
            const float * xb = x + b * 256 + j * 64;
            for (int p = 0; p < 8; p += 2) {
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p]));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p + 1]));
                const __m256 dv = (p < 4) ? d1 : d2;
                const __m256 mv = (p < 4) ? mm1 : mm2;
                w0 = _mm256_fmadd_ps(w0, dv, mv);
                w1 = _mm256_fmadd_ps(w1, dv, mv);
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + p * 8), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + (p + 1) * 8), acc1);
            }
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// Q5_K block (176 B / 256 weights): f16 d, f16 dmin, uint8 scales[12], uint8 qh[32], uint8 qs[128]
__attribute__((target("avx2,fma")))
float lk_gemv_q5_k(const uint8_t * src, const float * x, int k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i mask4 = _mm_set1_epi8(0x0f);
    const __m128i bit16 = _mm_set1_epi8(16);
    const int nb = k / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + (size_t) b * 176;
        const float d = f16_to_f32_fast((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32_fast((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const __m128i qh0 = _mm_loadu_si128((const __m128i *)(blk + 16));
        const __m128i qh1 = _mm_loadu_si128((const __m128i *)(blk + 32));
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j, scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const __m256 d1 = _mm256_set1_ps(d * sc0);
            const __m256 d2 = _mm256_set1_ps(d * sc1);
            const __m256 mm1 = _mm256_set1_ps(-(dmin * m0));
            const __m256 mm2 = _mm256_set1_ps(-(dmin * m1));
            const __m128i q0 = _mm_loadu_si128((const __m128i *)(blk + 48 + 32 * j));
            const __m128i q1 = _mm_loadu_si128((const __m128i *)(blk + 48 + 32 * j + 16));
            const __m128i u_lo = _mm_set1_epi8((char)(1u << (2 * j)));
            const __m128i u_hi = _mm_set1_epi8((char)(1u << (2 * j + 1)));
            const __m128i hb_lo0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, u_lo), u_lo), bit16);
            const __m128i hb_lo1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, u_lo), u_lo), bit16);
            const __m128i hb_hi0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, u_hi), u_hi), bit16);
            const __m128i hb_hi1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, u_hi), u_hi), bit16);
            const __m128i lo0 = _mm_or_si128(_mm_and_si128(q0, mask4), hb_lo0);
            const __m128i lo1 = _mm_or_si128(_mm_and_si128(q1, mask4), hb_lo1);
            const __m128i hi0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), mask4), hb_hi0);
            const __m128i hi1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), mask4), hb_hi1);
            const __m128i parts[8] = {
                lo0, _mm_bsrli_si128(lo0, 8), lo1, _mm_bsrli_si128(lo1, 8),
                hi0, _mm_bsrli_si128(hi0, 8), hi1, _mm_bsrli_si128(hi1, 8),
            };
            const float * xb = x + (size_t) b * 256 + j * 64;
            for (int p = 0; p < 8; p += 2) {
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p]));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p + 1]));
                const __m256 dv = (p < 4) ? d1 : d2;
                const __m256 mv = (p < 4) ? mm1 : mm2;
                w0 = _mm256_fmadd_ps(w0, dv, mv);
                w1 = _mm256_fmadd_ps(w1, dv, mv);
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + p * 8), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + (p + 1) * 8), acc1);
            }
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// Q6_K block (210 B / 256 weights): uint8 ql[128], uint8 qh[64], int8 scales[16], f16 d
__attribute__((target("avx2,fma")))
float lk_gemv_q6_k(const uint8_t * src, const float * x, int k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i mask4 = _mm_set1_epi8(0x0f);
    const __m128i mask2h = _mm_set1_epi8(0x30);
    const __m128i sub32 = _mm_set1_epi8(32);
    const int nb = k / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + (size_t) b * 210;
        const float d = f16_to_f32_fast((uint16_t)(blk[208] | (blk[209] << 8)));
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = blk + half * 64;
            const uint8_t * qh = blk + 128 + half * 32;
            const int8_t * sc = (const int8_t *)(blk + 192) + half * 8;
            const float * xb = x + (size_t) b * 256 + half * 128;
            for (int is = 0; is < 2; ++is) {
                const __m128i ql0 = _mm_loadu_si128((const __m128i *)(ql + is * 16));
                const __m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + 32 + is * 16));
                const __m128i qhl = _mm_loadu_si128((const __m128i *)(qh + is * 16));

                const __m128i q0 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(ql0, mask4), _mm_and_si128(_mm_slli_epi16(qhl, 4), mask2h)),
                    sub32);
                const __m128i q1 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(ql1, mask4), _mm_and_si128(_mm_slli_epi16(qhl, 2), mask2h)),
                    sub32);
                const __m128i q2 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4), _mm_and_si128(qhl, mask2h)),
                    sub32);
                const __m128i q3 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4), _mm_and_si128(_mm_srli_epi16(qhl, 2), mask2h)),
                    sub32);

                const __m256 s0 = _mm256_set1_ps(d * (float) sc[is]);
                const __m256 s1 = _mm256_set1_ps(d * (float) sc[is + 2]);
                const __m256 s2 = _mm256_set1_ps(d * (float) sc[is + 4]);
                const __m256 s3 = _mm256_set1_ps(d * (float) sc[is + 6]);
                const int o = is * 16;

                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), s0), _mm256_loadu_ps(xb + o), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q0, 8))), s0), _mm256_loadu_ps(xb + o + 8), acc1);

                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), s1), _mm256_loadu_ps(xb + 32 + o), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q1, 8))), s1), _mm256_loadu_ps(xb + 32 + o + 8), acc1);

                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), s2), _mm256_loadu_ps(xb + 64 + o), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q2, 8))), s2), _mm256_loadu_ps(xb + 64 + o + 8), acc1);

                acc0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), s3), _mm256_loadu_ps(xb + 96 + o), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q3, 8))), s3), _mm256_loadu_ps(xb + 96 + o + 8), acc1);
            }
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// E2M1 codebook (low nibble: indices 0..7, high nibble: 8..15)
static const int8_t nvfp4_codes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// UE4M3 block scale (NVFP4) and OCP E4M3 table (Engram), precomputed once.
static float ue4m3_table[256];
static float e4m3_table[256];
__attribute__((constructor)) static void ue4m3_init(void) {
    for (int v = 0; v < 256; ++v) {
        float r = 0.0f;
        if (v != 0 && v != 0x7f) {
            int e = (v >> 3) & 0xf;
            int m = v & 7;
            r = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
            r *= 0.5f;
        }
        ue4m3_table[v] = r;

        uint32_t ax = (uint32_t)v & 0x7fu;
        uint32_t bits;
        if (ax == 0x7fu) {
            bits = 0x7fc00000u; /* quiet NaN, matches gguf::dequant::e4m3_to_f32 */
        } else {
            uint32_t exp = (ax >> 3) & 0xfu;
            uint32_t man = ax & 7u;
            if (exp == 0) {
                float sub = (float)man * (1.0f / 512.0f);
                __builtin_memcpy(&bits, &sub, 4);
            } else {
                bits = ((exp + 120u) << 23) | (man << 20);
            }
            bits |= ((uint32_t)v & 0x80u) << 24;
        }
        __builtin_memcpy(&e4m3_table[v], &bits, 4);
    }
}

// FP32 dot product using a 4-accumulator x86_64 AVX2+FMA inline assembly main
// loop (32 floats / iter, 4 independent YMM accumulators saturate both FMA ports,
// horizontal reduction directly in xmm0 with zero stack traffic).
__attribute__((target("avx2,fma")))
float lk_dot_f32_avx2(const float * a, const float * b, int n) {
    if (n <= 0) return 0.0f;
    float sum = 0.0f;
    int i = 0;
#if defined(__x86_64__)
    const size_t chunks = (size_t)n / 32;
    if (chunks > 0) {
        const float * pa = a;
        const float * pb = b;
        size_t cnt = chunks;
        float asm_sum;
        __asm__ __volatile__ (
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            ".p2align 4\n\t"
            "1:\n\t"
            "prefetcht0 512(%[pa])\n\t"
            "prefetcht0 512(%[pb])\n\t"
            "vmovups   0(%[pa]), %%ymm4\n\t"
            "vmovups  32(%[pa]), %%ymm5\n\t"
            "vmovups  64(%[pa]), %%ymm6\n\t"
            "vmovups  96(%[pa]), %%ymm7\n\t"
            "vfmadd231ps   0(%[pb]), %%ymm4, %%ymm0\n\t"
            "vfmadd231ps  32(%[pb]), %%ymm5, %%ymm1\n\t"
            "vfmadd231ps  64(%[pb]), %%ymm6, %%ymm2\n\t"
            "vfmadd231ps  96(%[pb]), %%ymm7, %%ymm3\n\t"
            "addq $128, %[pa]\n\t"
            "addq $128, %[pb]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"
            "vaddps %%ymm3, %%ymm1, %%ymm1\n\t"
            "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
            "vextractf128 $1, %%ymm0, %%xmm1\n\t"
            "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
            "vhaddps %%xmm0, %%xmm0, %%xmm0\n\t"
            "vhaddps %%xmm0, %%xmm0, %%xmm0\n\t"
            "vmovss %%xmm0, %%xmm0, %[res]\n\t"
            : [pa] "+r" (pa), [pb] "+r" (pb), [cnt] "+r" (cnt), [res] "=x" (asm_sum)
            :
            : "memory", "cc",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7"
        );
        sum = asm_sum;
        i = (int)(chunks * 32);
    }
#endif
    if (i + 7 < n) {
        __m256 acc = _mm256_setzero_ps();
        for (; i + 7 < n; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
        }
        sum += hsum8(acc);
    }
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Single-threaded OCP E4M3 -> FP32 row gather with 10-row lookahead software
// prefetching and 8-wide bit-identical AVX2 decode (zero L1D gather LUT ports).
// Keeps large Engram gathers off Rayon so NumaExpertPool spin cores are never
// preempted during mixed decode+prefill steps.
__attribute__((target("avx2,fma")))
void lk_gather_e4m3_rows(const uint8_t * __restrict__ src,
                         const uint32_t * __restrict__ ids,
                         int n_rows, int cols, float * __restrict__ dst) {
    const size_t stride = (size_t)cols;
    const __m256i v_sbit = _mm256_set1_epi32(0x80);
    const __m256i v_amask = _mm256_set1_epi32(0x7f);
    const __m256i v_bias = _mm256_set1_epi32(120 << 3);
    const __m256i v_8 = _mm256_set1_epi32(8);
    const __m256i v_nan = _mm256_set1_epi32(0x7fc00000);
    const __m256 v_sub_scale = _mm256_set1_ps(1.0f / 512.0f);
    for (int r = 0; r < n_rows; ++r) {
        if (r + 10 < n_rows) {
            const uint8_t * pf = src + (size_t)ids[r + 10] * stride;
            _mm_prefetch((const char *)pf, _MM_HINT_T0);
            if (cols > 64) {
                _mm_prefetch((const char *)(pf + 64), _MM_HINT_T0);
            }
        }
        const uint8_t * s = src + (size_t)ids[r] * stride;
        float * d = dst + (size_t)r * stride;
        int c = 0;
        for (; c + 7 < cols; c += 8) {
            const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(s + c)));
            const __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(v, v_sbit), 24);
            const __m256i ax = _mm256_and_si256(v, v_amask);
            const __m256i norm_bits = _mm256_or_si256(sgn, _mm256_slli_epi32(_mm256_add_epi32(ax, v_bias), 20));
            const __m256i sub_bits = _mm256_or_si256(
                sgn, _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(ax), v_sub_scale)));
            const __m256i is_sub = _mm256_cmpgt_epi32(v_8, ax);
            const __m256i is_nan = _mm256_cmpeq_epi32(ax, v_amask);
            __m256i res = _mm256_blendv_epi8(norm_bits, sub_bits, is_sub);
            res = _mm256_blendv_epi8(res, v_nan, is_nan);
            _mm256_storeu_ps(d + c, _mm256_castsi256_ps(res));
        }
        for (; c < cols; ++c) {
            d[c] = e4m3_table[s[c]];
        }
    }
}

// AVX2 4-way unrolled strided float reduction across `n_workers` buffers into
// `dst[0..len)` with a single store pass per output vector.
__attribute__((target("avx2,fma")))
void lk_f32_reduce_add_strided(float * __restrict__ dst,
                               const float * __restrict__ base,
                               size_t worker_stride, int n_workers, int len) {
    if (n_workers <= 0 || len <= 0) return;
    int c = 0;
    for (; c + 7 < len; c += 8) {
        const float * p = base + c;
        __m256 acc0 = _mm256_loadu_ps(p);
        int w = 1;
        if (n_workers >= 5) {
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (; w + 3 < n_workers; w += 4) {
                acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(p + (size_t)(w + 0) * worker_stride));
                acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(p + (size_t)(w + 1) * worker_stride));
                acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(p + (size_t)(w + 2) * worker_stride));
                acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(p + (size_t)(w + 3) * worker_stride));
            }
            acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        }
        for (; w < n_workers; ++w) {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(p + (size_t)w * worker_stride));
        }
        _mm256_storeu_ps(dst + c, acc0);
    }
    for (; c < len; ++c) {
        const float * p = base + c;
        float sum = p[0];
        for (int w = 1; w < n_workers; ++w) {
            sum += p[(size_t)w * worker_stride];
        }
        dst[c] = sum;
    }
}
static inline float ue4m3_f32(uint8_t v) {
    return ue4m3_table[v];
}

// NVFP4 row (k values, blocks of 64: 4 UE4M3 scales then 32 code bytes) dot x.
// Exact FP32: defers the sub-block scale multiply until after summing lo8+hi8
// (3 FP ops per 16 weights instead of 4).
__attribute__((target("avx2,fma")))
float lk_gemv_nvfp4(const uint8_t * src, const float * x, int k) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 36;
        const uint8_t * codes = blk + 4;
        const float * xb = x + b * 64;
        for (int s = 0; s < 4; ++s) {
            const __m128i c = _mm_loadl_epi64((const __m128i *) (codes + s * 8));
            __m128i vlo = _mm_shuffle_epi8(table, _mm_and_si128(c, mask));
            __m128i vhi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask));
            __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), _mm256_loadu_ps(xb + s * 16));
            p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), _mm256_loadu_ps(xb + s * 16 + 8), p);
            __m256 d = _mm256_set1_ps(ue4m3_f32(blk[s]));
            if (s & 1) acc1 = _mm256_fmadd_ps(p, d, acc1);
            else       acc0 = _mm256_fmadd_ps(p, d, acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// 2-row exact FP32 NVFP4 dot product sharing x loads across 2 rows.
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_2r(const uint8_t * __restrict__ s0,
                                    const uint8_t * __restrict__ s1,
                                    const float * __restrict__ x, int k,
                                    float * o0, float * o1) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * b0 = s0 + b * 36;
        const uint8_t * b1 = s1 + b * 36;
        const float * xb = x + b * 64;
        for (int s = 0; s < 4; ++s) {
            __m256 x0 = _mm256_loadu_ps(xb + s * 16);
            __m256 x1 = _mm256_loadu_ps(xb + s * 16 + 8);
            __m128i c0 = _mm_loadl_epi64((const __m128i *) (b0 + 4 + s * 8));
            __m128i c1 = _mm_loadl_epi64((const __m128i *) (b1 + 4 + s * 8));
            __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c0, mask)))), x0);
            p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c0, 4), mask)))), x1, p0);
            a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(ue4m3_f32(b0[s])), a0);
            __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c1, mask)))), x0);
            p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c1, 4), mask)))), x1, p1);
            a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(ue4m3_f32(b1[s])), a1);
        }
    }
    *o0 = hsum8(a0);
    *o1 = hsum8(a1);
}

// 4-row exact FP32 NVFP4 dot product sharing x loads across 4 rows
// (e.g. gate[j], gate[j+1], up[j], up[j+1], or down[i..i+3]): ~72 GB/s on 42 cores!
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_4r(const uint8_t * __restrict__ s0,
                                    const uint8_t * __restrict__ s1,
                                    const uint8_t * __restrict__ s2,
                                    const uint8_t * __restrict__ s3,
                                    const float * __restrict__ x, int k,
                                    float * o0, float * o1, float * o2, float * o3) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * b0 = s0 + b * 36;
        const uint8_t * b1 = s1 + b * 36;
        const uint8_t * b2 = s2 + b * 36;
        const uint8_t * b3 = s3 + b * 36;
        const float * xb = x + b * 64;
        for (int s = 0; s < 4; ++s) {
            __m256 x0 = _mm256_loadu_ps(xb + s * 16);
            __m256 x1 = _mm256_loadu_ps(xb + s * 16 + 8);
            #define LK_DO_NVFP4_ROW(bi, ai) do { \
                __m128i c = _mm_loadl_epi64((const __m128i *) ((bi) + 4 + s * 8)); \
                __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c, mask)))), x0); \
                p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask)))), x1, p); \
                (ai) = _mm256_fmadd_ps(p, _mm256_set1_ps(ue4m3_f32((bi)[s])), (ai)); \
            } while (0)
            LK_DO_NVFP4_ROW(b0, a0);
            LK_DO_NVFP4_ROW(b1, a1);
            LK_DO_NVFP4_ROW(b2, a2);
            LK_DO_NVFP4_ROW(b3, a3);
            #undef LK_DO_NVFP4_ROW
        }
    }
    *o0 = hsum8(a0);
    *o1 = hsum8(a1);
    *o2 = hsum8(a2);
    *o3 = hsum8(a3);
}

// Batched NVFP4 single-row dot product against M <= 8 token vectors x_mat[t * k].
// Reads the NVFP4 row from DRAM ONCE and applies it to all m tokens in registers.
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_m(const uint8_t * __restrict__ src,
                                   const float * __restrict__ x_mat,
                                   int m, int k, float * __restrict__ out) {
    if (m == 1) {
        out[0] = lk_gemv_nvfp4(src, x_mat, k);
        return;
    }
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const int nb = k / 64;
    if (m == 2) {
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        const float * x0 = x_mat;
        const float * x1 = x_mat + k;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + b * 36;
            const uint8_t * codes = blk + 4;
            for (int s = 0; s < 4; ++s) {
                const __m128i c = _mm_loadl_epi64((const __m128i *) (codes + s * 8));
                __m128i vlo = _mm_shuffle_epi8(table, _mm_and_si128(c, mask));
                __m128i vhi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask));
                __m256 d = _mm256_set1_ps(ue4m3_f32(blk[s]));
                __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), d);
                __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), d);
                int off = b * 64 + s * 16;
                a00 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + off), a00);
                a01 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + off + 8), a01);
                a10 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + off), a10);
                a11 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + off + 8), a11);
            }
        }
        out[0] = hsum8(_mm256_add_ps(a00, a01));
        out[1] = hsum8(_mm256_add_ps(a10, a11));
        return;
    }
    if (m <= 4) {
        __m256 acc0[4], acc1[4];
        for (int t = 0; t < 4; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); }
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + b * 36;
            const uint8_t * codes = blk + 4;
            for (int s = 0; s < 4; ++s) {
                const __m128i c = _mm_loadl_epi64((const __m128i *) (codes + s * 8));
                __m128i vlo = _mm_shuffle_epi8(table, _mm_and_si128(c, mask));
                __m128i vhi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask));
                __m256 d = _mm256_set1_ps(ue4m3_f32(blk[s]));
                __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), d);
                __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), d);
                int off = b * 64 + s * 16;
                for (int t = 0; t < m; ++t) {
                    const float * xt = x_mat + (size_t) t * k + off;
                    acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), acc1[t]);
                }
            }
        }
        for (int t = 0; t < m; ++t) out[t] = hsum8(_mm256_add_ps(acc0[t], acc1[t]));
        return;
    }
    // 5..=8 tokens: single accumulator per token fits in 8 YMM registers!
    __m256 acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 36;
        const uint8_t * codes = blk + 4;
        for (int s = 0; s < 4; ++s) {
            const __m128i c = _mm_loadl_epi64((const __m128i *) (codes + s * 8));
            __m128i vlo = _mm_shuffle_epi8(table, _mm_and_si128(c, mask));
            __m128i vhi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask));
            __m256 d = _mm256_set1_ps(ue4m3_f32(blk[s]));
            __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), d);
            __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), d);
            int off = b * 64 + s * 16;
            for (int t = 0; t < m; ++t) {
                const float * xt = x_mat + (size_t) t * k + off;
                acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt), acc[t]);
                acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), acc[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum8(acc[t]);
}

// Fast exact-range AVX2 exp(x) using Cody-Waite reduction and degree-6 Taylor polynomial (< 1.5 ULP).
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 lk_exp256_ps(__m256 x) {
    const __m256 lo_lim = _mm256_set1_ps(-87.3f);
    const __m256 hi_lim = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, x));
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 p = _mm256_set1_ps(0.0013888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0083333338f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666679f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.1666666716f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    return _mm256_mul_ps(p, pow2n);
}

// 8-wide lane-independent clamped SwiGLU in AVX2+FMA (zero `call expf` / `VZEROUPPER` stalls).
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 swiglu_clamped_avx2(__m256 g, __m256 u, float limit) {
    if (limit > 0.0f) {
        const __m256 vlim = _mm256_set1_ps(limit);
        const __m256 vnlim = _mm256_set1_ps(-limit);
        g = _mm256_min_ps(g, vlim);
        u = _mm256_min_ps(vlim, _mm256_max_ps(vnlim, u));
    }
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 neg_g = _mm256_sub_ps(_mm256_setzero_ps(), g);
    const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(vone, lk_exp256_ps(neg_g)));
    return _mm256_mul_ps(silu, u);
}

// Scalar lane-0 wrapper around `swiglu_clamped_avx2`: 0-ULP bit-identical to any
// lane of `swiglu_clamped_avx2` so odd-row tails match batched SIMD paths bit-exact.
__attribute__((target("avx2,fma"), always_inline))
static inline float swiglu_clamped_avx2_1(float g, float u, float limit) {
    return _mm256_cvtss_f32(swiglu_clamped_avx2(_mm256_set1_ps(g), _mm256_set1_ps(u), limit));
}

__attribute__((target("avx2,fma"), always_inline))
static inline void apply_swiglu_scaled_avx2(
    const float * __restrict__ g, const float * __restrict__ u,
    float s_gate, float s_up, float limit, int len, float * __restrict__ out) {
    const __m256 vsg = _mm256_set1_ps(s_gate);
    const __m256 vsu = _mm256_set1_ps(s_up);
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        const __m256 gv = _mm256_mul_ps(_mm256_loadu_ps(g + i), vsg);
        const __m256 uv = _mm256_mul_ps(_mm256_loadu_ps(u + i), vsu);
        _mm256_storeu_ps(out + i, swiglu_clamped_avx2(gv, uv, limit));
    }
    for (; i < len; ++i) {
        out[i] = swiglu_clamped_avx2_1(g[i] * s_gate, u[i] * s_up, limit);
    }
}

// 4-row x 2-token exact FP32 NVFP4 dot product: loads x[0] and x[1] ONCE across
// 4 weight rows (gate[j..j+1]+up[j..j+1] or down[i..i+3]), saturating both Broadwell FMA ports.
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_4r_m2(const uint8_t * __restrict__ s0,
                                       const uint8_t * __restrict__ s1,
                                       const uint8_t * __restrict__ s2,
                                       const uint8_t * __restrict__ s3,
                                       const float * __restrict__ x0_vec,
                                       const float * __restrict__ x1_vec, int k,
                                       float o0[2], float o1[2], float o2[2], float o3[2]) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * b0 = s0 + b * 36;
        const uint8_t * b1 = s1 + b * 36;
        const uint8_t * b2 = s2 + b * 36;
        const uint8_t * b3 = s3 + b * 36;
        const float * xb0 = x0_vec + b * 64;
        const float * xb1 = x1_vec + b * 64;
        for (int s = 0; s < 4; ++s) {
            __m256 x0_lo = _mm256_loadu_ps(xb0 + s * 16);
            __m256 x0_hi = _mm256_loadu_ps(xb0 + s * 16 + 8);
            __m256 x1_lo = _mm256_loadu_ps(xb1 + s * 16);
            __m256 x1_hi = _mm256_loadu_ps(xb1 + s * 16 + 8);
            #define LK_DO_4R_M2(bi, ac0, ac1) do { \
                __m128i c = _mm_loadl_epi64((const __m128i *) ((bi) + 4 + s * 8)); \
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c, mask)))); \
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c, 4), mask)))); \
                __m256 d  = _mm256_set1_ps(ue4m3_f32((bi)[s])); \
                __m256 p0 = _mm256_fmadd_ps(w1, x0_hi, _mm256_mul_ps(w0, x0_lo)); \
                __m256 p1 = _mm256_fmadd_ps(w1, x1_hi, _mm256_mul_ps(w0, x1_lo)); \
                (ac0) = _mm256_fmadd_ps(p0, d, (ac0)); \
                (ac1) = _mm256_fmadd_ps(p1, d, (ac1)); \
            } while (0)
            LK_DO_4R_M2(b0, a00, a01);
            LK_DO_4R_M2(b1, a10, a11);
            LK_DO_4R_M2(b2, a20, a21);
            LK_DO_4R_M2(b3, a30, a31);
            #undef LK_DO_4R_M2
        }
    }
    o0[0] = hsum8(a00); o0[1] = hsum8(a01);
    o1[0] = hsum8(a10); o1[1] = hsum8(a11);
    o2[0] = hsum8(a20); o2[1] = hsum8(a21);
    o3[0] = hsum8(a30); o3[1] = hsum8(a31);
}

// 2-row x 3-token exact FP32 NVFP4 dot product (6 accumulator YMMs, shared x loads).
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_2r_m3(const uint8_t * __restrict__ s0,
                                       const uint8_t * __restrict__ s1,
                                       const float * __restrict__ x_mat, int k,
                                       float o0[3], float o1[3]) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
    const float * x0 = x_mat;
    const float * x1 = x_mat + k;
    const float * x2 = x_mat + 2 * k;
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * b0 = s0 + b * 36;
        const uint8_t * b1 = s1 + b * 36;
        for (int s = 0; s < 4; ++s) {
            int off = b * 64 + s * 16;
            __m128i c0 = _mm_loadl_epi64((const __m128i *) (b0 + 4 + s * 8));
            __m256 d0  = _mm256_set1_ps(ue4m3_f32(b0[s]));
            __m256 w00 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c0, mask)))), d0);
            __m256 w01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c0, 4), mask)))), d0);

            __m128i c1 = _mm_loadl_epi64((const __m128i *) (b1 + 4 + s * 8));
            __m256 d1  = _mm256_set1_ps(ue4m3_f32(b1[s]));
            __m256 w10 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c1, mask)))), d1);
            __m256 w11 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c1, 4), mask)))), d1);

            __m256 xv_lo = _mm256_loadu_ps(x0 + off), xv_hi = _mm256_loadu_ps(x0 + off + 8);
            a00 = _mm256_fmadd_ps(w00, xv_lo, a00); a00 = _mm256_fmadd_ps(w01, xv_hi, a00);
            a10 = _mm256_fmadd_ps(w10, xv_lo, a10); a10 = _mm256_fmadd_ps(w11, xv_hi, a10);

            xv_lo = _mm256_loadu_ps(x1 + off); xv_hi = _mm256_loadu_ps(x1 + off + 8);
            a01 = _mm256_fmadd_ps(w00, xv_lo, a01); a01 = _mm256_fmadd_ps(w01, xv_hi, a01);
            a11 = _mm256_fmadd_ps(w10, xv_lo, a11); a11 = _mm256_fmadd_ps(w11, xv_hi, a11);

            xv_lo = _mm256_loadu_ps(x2 + off); xv_hi = _mm256_loadu_ps(x2 + off + 8);
            a02 = _mm256_fmadd_ps(w00, xv_lo, a02); a02 = _mm256_fmadd_ps(w01, xv_hi, a02);
            a12 = _mm256_fmadd_ps(w10, xv_lo, a12); a12 = _mm256_fmadd_ps(w11, xv_hi, a12);
        }
    }
    o0[0] = hsum8(a00); o0[1] = hsum8(a01); o0[2] = hsum8(a02);
    o1[0] = hsum8(a10); o1[1] = hsum8(a11); o1[2] = hsum8(a12);
}

// 2-row x 4-token exact FP32 NVFP4 dot product (8 accumulator YMMs, shared x loads).
__attribute__((target("avx2,fma")))
static inline void nvfp4_row_dot_2r_m4(const uint8_t * __restrict__ s0,
                                       const uint8_t * __restrict__ s1,
                                       const float * __restrict__ x_mat, int k,
                                       float o0[4], float o1[4]) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    const float * x0 = x_mat;
    const float * x1 = x_mat + k;
    const float * x2 = x_mat + 2 * k;
    const float * x3 = x_mat + 3 * k;
    const int nb = k / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * b0 = s0 + b * 36;
        const uint8_t * b1 = s1 + b * 36;
        for (int s = 0; s < 4; ++s) {
            int off = b * 64 + s * 16;
            __m128i c0 = _mm_loadl_epi64((const __m128i *) (b0 + 4 + s * 8));
            __m256 d0  = _mm256_set1_ps(ue4m3_f32(b0[s]));
            __m256 w00 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c0, mask)))), d0);
            __m256 w01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c0, 4), mask)))), d0);

            __m128i c1 = _mm_loadl_epi64((const __m128i *) (b1 + 4 + s * 8));
            __m256 d1  = _mm256_set1_ps(ue4m3_f32(b1[s]));
            __m256 w10 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(c1, mask)))), d1);
            __m256 w11 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(c1, 4), mask)))), d1);

            __m256 xv_lo = _mm256_loadu_ps(x0 + off), xv_hi = _mm256_loadu_ps(x0 + off + 8);
            a00 = _mm256_fmadd_ps(w00, xv_lo, a00); a00 = _mm256_fmadd_ps(w01, xv_hi, a00);
            a10 = _mm256_fmadd_ps(w10, xv_lo, a10); a10 = _mm256_fmadd_ps(w11, xv_hi, a10);

            xv_lo = _mm256_loadu_ps(x1 + off); xv_hi = _mm256_loadu_ps(x1 + off + 8);
            a01 = _mm256_fmadd_ps(w00, xv_lo, a01); a01 = _mm256_fmadd_ps(w01, xv_hi, a01);
            a11 = _mm256_fmadd_ps(w10, xv_lo, a11); a11 = _mm256_fmadd_ps(w11, xv_hi, a11);

            xv_lo = _mm256_loadu_ps(x2 + off); xv_hi = _mm256_loadu_ps(x2 + off + 8);
            a02 = _mm256_fmadd_ps(w00, xv_lo, a02); a02 = _mm256_fmadd_ps(w01, xv_hi, a02);
            a12 = _mm256_fmadd_ps(w10, xv_lo, a12); a12 = _mm256_fmadd_ps(w11, xv_hi, a12);

            xv_lo = _mm256_loadu_ps(x3 + off); xv_hi = _mm256_loadu_ps(x3 + off + 8);
            a03 = _mm256_fmadd_ps(w00, xv_lo, a03); a03 = _mm256_fmadd_ps(w01, xv_hi, a03);
            a13 = _mm256_fmadd_ps(w10, xv_lo, a13); a13 = _mm256_fmadd_ps(w11, xv_hi, a13);
        }
    }
    o0[0] = hsum8(a00); o0[1] = hsum8(a01); o0[2] = hsum8(a02); o0[3] = hsum8(a03);
    o1[0] = hsum8(a10); o1[1] = hsum8(a11); o1[2] = hsum8(a12); o1[3] = hsum8(a13);
}

__attribute__((target("avx2,fma")))
void lk_nvfp4_gate_up_rows(const uint8_t * gate, const uint8_t * up,
                           float s_gate, float s_up, float limit,
                           const float * x_mat, int m, int k, int n,
                           int row_start, int row_end, float * act_out) {
    const size_t stride = (size_t) (k / 64) * 36;
    if (m == 1) {
        float g_buf[64], u_buf[64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            int jj = 0;
            for (; jj + 1 < blk; jj += 2) {
                const int j = j0 + jj;
                const uint8_t * rg0 = gate + (size_t) j * stride;
                const uint8_t * ru0 = up + (size_t) j * stride;
                if (j + 2 < row_end) {
                    _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                }
                nvfp4_row_dot_4r(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, k,
                                 &g_buf[jj], &g_buf[jj + 1], &u_buf[jj], &u_buf[jj + 1]);
            }
            if (jj < blk) {
                const int j = j0 + jj;
                nvfp4_row_dot_2r(gate + (size_t) j * stride, up + (size_t) j * stride,
                                 x_mat, k, &g_buf[jj], &u_buf[jj]);
            }
            apply_swiglu_scaled_avx2(g_buf, u_buf, s_gate, s_up, limit, blk, act_out + j0);
        }
        return;
    }
    if (m == 2) {
        float g_buf[2][64], u_buf[2][64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            int jj = 0;
            for (; jj + 1 < blk; jj += 2) {
                const int j = j0 + jj;
                const uint8_t * rg0 = gate + (size_t) j * stride;
                const uint8_t * ru0 = up + (size_t) j * stride;
                if (j + 2 < row_end) {
                    _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                }
                float g0[2], g1[2], u0[2], u1[2];
                nvfp4_row_dot_4r_m2(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, x_mat + k, k, g0, g1, u0, u1);
                g_buf[0][jj] = g0[0]; g_buf[0][jj + 1] = g1[0];
                u_buf[0][jj] = u0[0]; u_buf[0][jj + 1] = u1[0];
                g_buf[1][jj] = g0[1]; g_buf[1][jj + 1] = g1[1];
                u_buf[1][jj] = u0[1]; u_buf[1][jj + 1] = u1[1];
            }
            if (jj < blk) {
                const int j = j0 + jj;
                float gv[2], uv[2];
                nvfp4_row_dot_m(gate + (size_t) j * stride, x_mat, 2, k, gv);
                nvfp4_row_dot_m(up + (size_t) j * stride, x_mat, 2, k, uv);
                g_buf[0][jj] = gv[0]; u_buf[0][jj] = uv[0];
                g_buf[1][jj] = gv[1]; u_buf[1][jj] = uv[1];
            }
            apply_swiglu_scaled_avx2(g_buf[0], u_buf[0], s_gate, s_up, limit, blk, act_out + j0);
            apply_swiglu_scaled_avx2(g_buf[1], u_buf[1], s_gate, s_up, limit, blk, act_out + n + j0);
        }
        return;
    }
    if (m == 3 || m == 4) {
        float g_buf[4][64], u_buf[4][64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            for (int jj = 0; jj < blk; ++jj) {
                const int j = j0 + jj;
                const uint8_t * rg = gate + (size_t) j * stride;
                const uint8_t * ru = up + (size_t) j * stride;
                if (j + 1 < row_end) {
                    _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                }
                float gv[4], uv[4];
                if (m == 3) nvfp4_row_dot_2r_m3(rg, ru, x_mat, k, gv, uv);
                else nvfp4_row_dot_2r_m4(rg, ru, x_mat, k, gv, uv);
                for (int t = 0; t < m; ++t) {
                    g_buf[t][jj] = gv[t];
                    u_buf[t][jj] = uv[t];
                }
            }
            for (int t = 0; t < m; ++t) {
                apply_swiglu_scaled_avx2(g_buf[t], u_buf[t], s_gate, s_up, limit, blk,
                                         act_out + (size_t) t * n + j0);
            }
        }
        return;
    }
    float g_buf[8][64], u_buf[8][64];
    float gv[8], uv[8];
    for (int c = 0; c < m; c += 8) {
        const int mc = (m - c < 8) ? (m - c) : 8;
        const float * xc = x_mat + (size_t) c * k;
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            for (int jj = 0; jj < blk; ++jj) {
                const int j = j0 + jj;
                const uint8_t * rg = gate + (size_t) j * stride;
                const uint8_t * ru = up + (size_t) j * stride;
                if (j + 1 < row_end) {
                    _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                }
                nvfp4_row_dot_m(rg, xc, mc, k, gv);
                nvfp4_row_dot_m(ru, xc, mc, k, uv);
                for (int t = 0; t < mc; ++t) {
                    g_buf[t][jj] = gv[t];
                    u_buf[t][jj] = uv[t];
                }
            }
            for (int t = 0; t < mc; ++t) {
                apply_swiglu_scaled_avx2(g_buf[t], u_buf[t], s_gate, s_up, limit, blk,
                                         act_out + (size_t) (c + t) * n + j0);
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void lk_nvfp4_down_rows(const uint8_t * down, float s_down,
                        const float * weights, const float * act_mat,
                        int m, int n, int hidden,
                        int row_start, int row_end,
                        const int * tok_idx, float * out_acc) {
    const size_t stride = (size_t) (n / 64) * 36;
    if (m == 1) {
        const float sw = s_down * weights[0];
        float * dst = out_acc + (size_t) tok_idx[0] * hidden;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 4 < row_end) {
                _mm_prefetch((const char *) (r0 + 4 * stride), _MM_HINT_T0);
            }
            float v0, v1, v2, v3;
            nvfp4_row_dot_4r(r0, r0 + stride, r0 + 2 * stride, r0 + 3 * stride,
                             act_mat, n, &v0, &v1, &v2, &v3);
            dst[i]     += v0 * sw;
            dst[i + 1] += v1 * sw;
            dst[i + 2] += v2 * sw;
            dst[i + 3] += v3 * sw;
        }
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            float v0, v1;
            nvfp4_row_dot_2r(r0, r0 + stride, act_mat, n, &v0, &v1);
            dst[i]     += v0 * sw;
            dst[i + 1] += v1 * sw;
        }
        if (i < row_end) {
            dst[i] += lk_gemv_nvfp4(down + (size_t) i * stride, act_mat, n) * sw;
        }
        return;
    }
    if (m == 2) {
        const float sw0 = s_down * weights[0], sw1 = s_down * weights[1];
        float * dst0 = out_acc + (size_t) tok_idx[0] * hidden;
        float * dst1 = out_acc + (size_t) tok_idx[1] * hidden;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 4 < row_end) _mm_prefetch((const char *) (r0 + 4 * stride), _MM_HINT_T0);
            float v0[2], v1[2], v2[2], v3[2];
            nvfp4_row_dot_4r_m2(r0, r0 + stride, r0 + 2 * stride, r0 + 3 * stride,
                                act_mat, act_mat + n, n, v0, v1, v2, v3);
            dst0[i]     += v0[0] * sw0; dst1[i]     += v0[1] * sw1;
            dst0[i + 1] += v1[0] * sw0; dst1[i + 1] += v1[1] * sw1;
            dst0[i + 2] += v2[0] * sw0; dst1[i + 2] += v2[1] * sw1;
            dst0[i + 3] += v3[0] * sw0; dst1[i + 3] += v3[1] * sw1;
        }
        for (; i < row_end; ++i) {
            float dv[2];
            nvfp4_row_dot_m(down + (size_t) i * stride, act_mat, 2, n, dv);
            dst0[i] += dv[0] * sw0;
            dst1[i] += dv[1] * sw1;
        }
        return;
    }
    if (m == 3) {
        const float sw0 = s_down * weights[0], sw1 = s_down * weights[1], sw2 = s_down * weights[2];
        float * d0 = out_acc + (size_t) tok_idx[0] * hidden;
        float * d1 = out_acc + (size_t) tok_idx[1] * hidden;
        float * d2 = out_acc + (size_t) tok_idx[2] * hidden;
        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
            float v0[3], v1[3];
            nvfp4_row_dot_2r_m3(r0, r0 + stride, act_mat, n, v0, v1);
            d0[i]     += v0[0] * sw0; d1[i]     += v0[1] * sw1; d2[i]     += v0[2] * sw2;
            d0[i + 1] += v1[0] * sw0; d1[i + 1] += v1[1] * sw1; d2[i + 1] += v1[2] * sw2;
        }
        if (i < row_end) {
            float dv[3];
            nvfp4_row_dot_m(down + (size_t) i * stride, act_mat, 3, n, dv);
            d0[i] += dv[0] * sw0; d1[i] += dv[1] * sw1; d2[i] += dv[2] * sw2;
        }
        return;
    }
    if (m == 4) {
        const float sw0 = s_down * weights[0], sw1 = s_down * weights[1], sw2 = s_down * weights[2], sw3 = s_down * weights[3];
        float * d0 = out_acc + (size_t) tok_idx[0] * hidden;
        float * d1 = out_acc + (size_t) tok_idx[1] * hidden;
        float * d2 = out_acc + (size_t) tok_idx[2] * hidden;
        float * d3 = out_acc + (size_t) tok_idx[3] * hidden;
        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
            float v0[4], v1[4];
            nvfp4_row_dot_2r_m4(r0, r0 + stride, act_mat, n, v0, v1);
            d0[i]     += v0[0] * sw0; d1[i]     += v0[1] * sw1; d2[i]     += v0[2] * sw2; d3[i]     += v0[3] * sw3;
            d0[i + 1] += v1[0] * sw0; d1[i + 1] += v1[1] * sw1; d2[i + 1] += v1[2] * sw2; d3[i + 1] += v1[3] * sw3;
        }
        if (i < row_end) {
            float dv[4];
            nvfp4_row_dot_m(down + (size_t) i * stride, act_mat, 4, n, dv);
            d0[i] += dv[0] * sw0; d1[i] += dv[1] * sw1; d2[i] += dv[2] * sw2; d3[i] += dv[3] * sw3;
        }
        return;
    }
    float dv[8];
    for (int c = 0; c < m; c += 8) {
        int mc = (m - c < 8) ? (m - c) : 8;
        const float * ac = act_mat + (size_t) c * n;
        for (int i = row_start; i < row_end; ++i) {
            const uint8_t * rd = down + (size_t) i * stride;
            if (i + 1 < row_end) {
                _mm_prefetch((const char *) (rd + stride), _MM_HINT_T0);
            }
            nvfp4_row_dot_m(rd, ac, mc, n, dv);
            for (int t = 0; t < mc; ++t) {
                out_acc[(size_t) tok_idx[c + t] * hidden + i] += dv[t] * s_down * weights[c + t];
            }
        }
    }
}

// ============================================================================
// Clean-room AVX2 Q8_0-activation NVFP4 kernels (`vpmaddubsw` + `vpmaddwd`)
// ============================================================================
// Each 64-element activation block is pre-packed into 128 bytes aligned to 32B:
//   qa[32] = int8[0..15] (sub-block 0) | int8[32..47] (sub-block 2)
//   qb[32] = int8[16..31] (sub-block 1) | int8[48..63] (sub-block 3)
//   da[8]  = {d0, d0, d0, d0, d2, d2, d2, d2}
//   db[8]  = {d1, d1, d1, d1, d3, d3, d3, d3}
// Matching NVFP4's own 16-element sub-block granularity gives higher accuracy
// than 32-element Q8_0 while keeping each 1536-dim token in 3.0 KB (L1-resident).
typedef struct {
    int8_t qa[32];
    int8_t qb[32];
    float da[8];
    float db[8];
} lk_q8_act64_t;

__attribute__((target("avx2,fma")))
static inline __m128i quant16_vecs_avx2(__m256 v0, __m256 v1, float * out_d) {
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 a = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_shuffle_ps(a128, a128, 1));
    float amax = _mm_cvtss_f32(a128);
    float d = amax * (1.0f / 127.0f);
    *out_d = d;
    if (amax == 0.0f) {
        return _mm_setzero_si128();
    }
    __m256 inv_d = _mm256_set1_ps(127.0f / amax);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_d));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_d));
    // Pack 2x8 int32 -> 16 int16 (preserving lane order) -> 16 int8
    __m128i i0_lo = _mm256_castsi256_si128(i0);
    __m128i i0_hi = _mm256_extracti128_si256(i0, 1);
    __m128i i1_lo = _mm256_castsi256_si128(i1);
    __m128i i1_hi = _mm256_extracti128_si256(i1, 1);
    __m128i s0 = _mm_packs_epi32(i0_lo, i0_hi);
    __m128i s1 = _mm_packs_epi32(i1_lo, i1_hi);
    return _mm_packs_epi16(s0, s1);
}

__attribute__((target("avx2,fma")))
static inline __m128i quant16_avx2(const float * src, float * out_d) {
    return quant16_vecs_avx2(_mm256_loadu_ps(src), _mm256_loadu_ps(src + 8), out_d);
}

__attribute__((target("avx2,fma,f16c")))
static inline __m128i quant16_f16_avx2_f16c(const uint16_t * src, float * out_d) {
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) src));
    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (src + 8)));
    return quant16_vecs_avx2(v0, v1, out_d);
}

__attribute__((target("avx2,fma,f16c")))
static void nvfp4_quant_act_f16_f16c(const uint16_t * __restrict__ src, uint8_t * __restrict__ dst_bytes, int len) {
    lk_q8_act64_t * dst = (lk_q8_act64_t *) dst_bytes;
    const int nb = len / 64;
    for (int b = 0; b < nb; ++b) {
        const uint16_t * x = src + (size_t) b * 64;
        float d0, d1, d2, d3;
        __m128i q0 = quant16_f16_avx2_f16c(x,      &d0);
        __m128i q1 = quant16_f16_avx2_f16c(x + 16, &d1);
        __m128i q2 = quant16_f16_avx2_f16c(x + 32, &d2);
        __m128i q3 = quant16_f16_avx2_f16c(x + 48, &d3);
        _mm_storeu_si128((__m128i *) (dst[b].qa),      q0);
        _mm_storeu_si128((__m128i *) (dst[b].qa + 16), q2);
        _mm_storeu_si128((__m128i *) (dst[b].qb),      q1);
        _mm_storeu_si128((__m128i *) (dst[b].qb + 16), q3);
        _mm_storeu_ps(dst[b].da,     _mm_set1_ps(d0));
        _mm_storeu_ps(dst[b].da + 4, _mm_set1_ps(d2));
        _mm_storeu_ps(dst[b].db,     _mm_set1_ps(d1));
        _mm_storeu_ps(dst[b].db + 4, _mm_set1_ps(d3));
    }
}

__attribute__((target("avx2,fma")))
void lk_nvfp4_quant_act_f16(const uint16_t * __restrict__ src_f16, uint8_t * __restrict__ dst_bytes, int len) {
    if (has_f16c_fast()) {
        nvfp4_quant_act_f16_f16c(src_f16, dst_bytes, len);
        return;
    }
    const int nb = len / 64;
    float tmp[64];
    for (int b = 0; b < nb; ++b) {
        const uint16_t * s = src_f16 + (size_t) b * 64;
        for (int i = 0; i < 64; ++i) tmp[i] = f16_to_f32_fast(s[i]);
        lk_nvfp4_quant_act(tmp, dst_bytes + (size_t) b * 128, 64);
    }
}

__attribute__((target("avx2,fma,f16c")))
static void f32_to_f16_row_f16c(const float * __restrict__ src, uint16_t * __restrict__ dst_f16, int len) {
    const __m256 vmax = _mm256_set1_ps(65504.0f);
    const __m256 vmin = _mm256_set1_ps(-65504.0f);
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(src + i), vmin), vmax);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *) (dst_f16 + i), h);
    }
    for (; i < len; ++i) dst_f16[i] = f32_to_f16_scalar(src[i]);
}

void lk_f32_to_f16_row(const float * __restrict__ src, uint16_t * __restrict__ dst_f16, int len) {
    if (has_f16c_fast()) {
        f32_to_f16_row_f16c(src, dst_f16, len);
        return;
    }
    for (int i = 0; i < len; ++i) dst_f16[i] = f32_to_f16_scalar(src[i]);
}

static inline float f16_to_f32_scalar_gemv(uint16_t h) {
    return f16_to_f32_fast(h);
}

__attribute__((target("avx2,fma,f16c")))
static void f16_to_f32_row_f16c(const uint16_t * __restrict__ src_f16, float * __restrict__ dst, int len) {
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *) (src_f16 + i));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < len; ++i) dst[i] = f16_to_f32_scalar_gemv(src_f16[i]);
}

void lk_f16_to_f32_row(const uint16_t * __restrict__ src_f16, float * __restrict__ dst, int len) {
    if (has_f16c_fast()) {
        f16_to_f32_row_f16c(src_f16, dst, len);
        return;
    }
    for (int i = 0; i < len; ++i) dst[i] = f16_to_f32_scalar_gemv(src_f16[i]);
}

// Quantize `len` floats (multiple of 64) into `len / 64` pre-packed `lk_q8_act64_t` blocks.
__attribute__((target("avx2,fma")))
void lk_nvfp4_quant_act(const float * __restrict__ src, uint8_t * __restrict__ dst_bytes, int len) {
    lk_q8_act64_t * dst = (lk_q8_act64_t *) dst_bytes;
    const int nb = len / 64;
    for (int b = 0; b < nb; ++b) {
        const float * x = src + (size_t) b * 64;
        float d0, d1, d2, d3;
        __m128i q0 = quant16_avx2(x,      &d0);
        __m128i q1 = quant16_avx2(x + 16, &d1);
        __m128i q2 = quant16_avx2(x + 32, &d2);
        __m128i q3 = quant16_avx2(x + 48, &d3);
        _mm_storeu_si128((__m128i *) (dst[b].qa),      q0);
        _mm_storeu_si128((__m128i *) (dst[b].qa + 16), q2);
        _mm_storeu_si128((__m128i *) (dst[b].qb),      q1);
        _mm_storeu_si128((__m128i *) (dst[b].qb + 16), q3);
        __m128 vd0 = _mm_set1_ps(d0);
        __m128 vd1 = _mm_set1_ps(d1);
        __m128 vd2 = _mm_set1_ps(d2);
        __m128 vd3 = _mm_set1_ps(d3);
        _mm_storeu_ps(dst[b].da,     vd0);
        _mm_storeu_ps(dst[b].da + 4, vd2);
        _mm_storeu_ps(dst[b].db,     vd1);
        _mm_storeu_ps(dst[b].db + 4, vd3);
    }
}

__attribute__((target("avx2,fma")))
static inline __m256 ue4m3_pair_vec(uint8_t c_lo, uint8_t c_hi) {
    __m128 slo = _mm_broadcast_ss(&ue4m3_table[c_lo]);
    __m128 shi = _mm_broadcast_ss(&ue4m3_table[c_hi]);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(slo), shi, 1);
}

__attribute__((target("avx2,fma")))
static inline __m256i nvfp4_code_table256(void) {
    __m128i t128 = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(t128), t128, 1);
}

// 4-row x 1-token Q8_0 NVFP4 dot product (shares 1 activation block across 4 weight rows).
__attribute__((target("avx2,fma")))
static inline void nvfp4_q8_dot_4r_m1(const uint8_t * __restrict__ s0,
                                      const uint8_t * __restrict__ s1,
                                      const uint8_t * __restrict__ s2,
                                      const uint8_t * __restrict__ s3,
                                      const lk_q8_act64_t * __restrict__ xq, int nb,
                                      float * o0, float * o1, float * o2, float * o3) {
    const __m256i tbl = nvfp4_code_table256();
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i qa = _mm256_loadu_si256((const __m256i *) xq[b].qa);
        const __m256i qb = _mm256_loadu_si256((const __m256i *) xq[b].qb);
        const __m256  da = _mm256_loadu_ps(xq[b].da);
        const __m256  db = _mm256_loadu_ps(xq[b].db);
        #define LK_Q8_ROW_M1(src_ptr, acc) do { \
            const uint8_t * blk = (src_ptr) + (size_t) b * 36; \
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (blk + 4)); \
            const __m256i lo = _mm256_and_si256(q, m4); \
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4); \
            const __m256i wa = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo, hi)); \
            const __m256i wb = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo, hi)); \
            const __m256i aa = _mm256_sign_epi8(wa, wa); \
            const __m256i ab = _mm256_sign_epi8(wb, wb); \
            const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa, wa)), ones); \
            const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb, wb)), ones); \
            const __m256  sa = ue4m3_pair_vec(blk[0], blk[2]); \
            const __m256  sb = ue4m3_pair_vec(blk[1], blk[3]); \
            (acc) = _mm256_fmadd_ps(_mm256_mul_ps(da, sa), _mm256_cvtepi32_ps(pa), (acc)); \
            (acc) = _mm256_fmadd_ps(_mm256_mul_ps(db, sb), _mm256_cvtepi32_ps(pb), (acc)); \
        } while (0)
        LK_Q8_ROW_M1(s0, a0);
        LK_Q8_ROW_M1(s1, a1);
        LK_Q8_ROW_M1(s2, a2);
        LK_Q8_ROW_M1(s3, a3);
        #undef LK_Q8_ROW_M1
    }
    *o0 = hsum8(a0); *o1 = hsum8(a1); *o2 = hsum8(a2); *o3 = hsum8(a3);
}

// 2-row x 1-token Q8_0 NVFP4 dot product.
__attribute__((target("avx2,fma")))
static inline void nvfp4_q8_dot_2r_m1(const uint8_t * __restrict__ s0,
                                      const uint8_t * __restrict__ s1,
                                      const lk_q8_act64_t * __restrict__ xq, int nb,
                                      float * o0, float * o1) {
    const __m256i tbl = nvfp4_code_table256();
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i qa = _mm256_loadu_si256((const __m256i *) xq[b].qa);
        const __m256i qb = _mm256_loadu_si256((const __m256i *) xq[b].qb);
        const __m256  da = _mm256_loadu_ps(xq[b].da);
        const __m256  db = _mm256_loadu_ps(xq[b].db);
        #define LK_Q8_2R_M1(src_ptr, acc) do { \
            const uint8_t * blk = (src_ptr) + (size_t) b * 36; \
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (blk + 4)); \
            const __m256i lo = _mm256_and_si256(q, m4); \
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4); \
            const __m256i wa = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo, hi)); \
            const __m256i wb = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo, hi)); \
            const __m256i aa = _mm256_sign_epi8(wa, wa); \
            const __m256i ab = _mm256_sign_epi8(wb, wb); \
            const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa, wa)), ones); \
            const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb, wb)), ones); \
            (acc) = _mm256_fmadd_ps(_mm256_mul_ps(da, ue4m3_pair_vec(blk[0], blk[2])), _mm256_cvtepi32_ps(pa), (acc)); \
            (acc) = _mm256_fmadd_ps(_mm256_mul_ps(db, ue4m3_pair_vec(blk[1], blk[3])), _mm256_cvtepi32_ps(pb), (acc)); \
        } while (0)
        LK_Q8_2R_M1(s0, a0);
        LK_Q8_2R_M1(s1, a1);
        #undef LK_Q8_2R_M1
    }
    *o0 = hsum8(a0); *o1 = hsum8(a1);
}

// 4-row x 2-token Q8_0 NVFP4 dot product (8 YMM accumulators, L1D-hot activation
// reads, bit-identical half-A-then-half-B reduction order vs `nvfp4_q8_dot_4r_m1`).
__attribute__((target("avx2,fma")))
static inline void nvfp4_q8_dot_4r_m2(const uint8_t * __restrict__ s0,
                                      const uint8_t * __restrict__ s1,
                                      const uint8_t * __restrict__ s2,
                                      const uint8_t * __restrict__ s3,
                                      const lk_q8_act64_t * __restrict__ xq0,
                                      const lk_q8_act64_t * __restrict__ xq1,
                                      int nb,
                                      float o0[2], float o1[2], float o2[2], float o3[2]) {
    const __m256i tbl  = nvfp4_code_table256();
    const __m256i m4   = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const lk_q8_act64_t * x0 = xq0 + b;
        const lk_q8_act64_t * x1 = xq1 + b;
        #define LK_Q8_4R_M2(src_ptr, ac0, ac1) do { \
            const uint8_t * blk = (src_ptr) + (size_t) b * 36; \
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (blk + 4)); \
            const __m256i lo = _mm256_and_si256(q, m4); \
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4); \
            { \
                const __m256i wa  = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo, hi)); \
                const __m256i aa  = _mm256_sign_epi8(wa, wa); \
                const __m256  sa  = ue4m3_pair_vec(blk[0], blk[2]); \
                const __m256i qa0 = _mm256_loadu_si256((const __m256i *) x0->qa); \
                const __m256i pa0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa0, wa)), ones); \
                (ac0) = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x0->da), sa), _mm256_cvtepi32_ps(pa0), (ac0)); \
                const __m256i qa1 = _mm256_loadu_si256((const __m256i *) x1->qa); \
                const __m256i pa1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa1, wa)), ones); \
                (ac1) = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x1->da), sa), _mm256_cvtepi32_ps(pa1), (ac1)); \
            } \
            { \
                const __m256i wb  = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo, hi)); \
                const __m256i ab  = _mm256_sign_epi8(wb, wb); \
                const __m256  sb  = ue4m3_pair_vec(blk[1], blk[3]); \
                const __m256i qb0 = _mm256_loadu_si256((const __m256i *) x0->qb); \
                const __m256i pb0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb0, wb)), ones); \
                (ac0) = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x0->db), sb), _mm256_cvtepi32_ps(pb0), (ac0)); \
                const __m256i qb1 = _mm256_loadu_si256((const __m256i *) x1->qb); \
                const __m256i pb1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb1, wb)), ones); \
                (ac1) = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(x1->db), sb), _mm256_cvtepi32_ps(pb1), (ac1)); \
            } \
        } while (0)
        LK_Q8_4R_M2(s0, a00, a01);
        LK_Q8_4R_M2(s1, a10, a11);
        LK_Q8_4R_M2(s2, a20, a21);
        LK_Q8_4R_M2(s3, a30, a31);
        #undef LK_Q8_4R_M2
    }
    o0[0] = hsum8(a00); o0[1] = hsum8(a01);
    o1[0] = hsum8(a10); o1[1] = hsum8(a11);
    o2[0] = hsum8(a20); o2[1] = hsum8(a21);
    o3[0] = hsum8(a30); o3[1] = hsum8(a31);
}

// 2-row x 2-token Q8_0 NVFP4 dot product (4 accumulators, zero spills).
__attribute__((target("avx2,fma")))
static inline void nvfp4_q8_dot_2r_m2(const uint8_t * __restrict__ s0,
                                      const uint8_t * __restrict__ s1,
                                      const lk_q8_act64_t * __restrict__ xq0,
                                      const lk_q8_act64_t * __restrict__ xq1,
                                      int nb, float o0[2], float o1[2]) {
    const __m256i tbl = nvfp4_code_table256();
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i qa0 = _mm256_loadu_si256((const __m256i *) xq0[b].qa);
        const __m256i qb0 = _mm256_loadu_si256((const __m256i *) xq0[b].qb);
        const __m256  da0 = _mm256_loadu_ps(xq0[b].da);
        const __m256  db0 = _mm256_loadu_ps(xq0[b].db);
        const __m256i qa1 = _mm256_loadu_si256((const __m256i *) xq1[b].qa);
        const __m256i qb1 = _mm256_loadu_si256((const __m256i *) xq1[b].qb);
        const __m256  da1 = _mm256_loadu_ps(xq1[b].da);
        const __m256  db1 = _mm256_loadu_ps(xq1[b].db);
        #define LK_Q8_2R_M2(src_ptr, ac0, ac1) do { \
            const uint8_t * blk = (src_ptr) + (size_t) b * 36; \
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (blk + 4)); \
            const __m256i lo = _mm256_and_si256(q, m4); \
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4); \
            const __m256i wa = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo, hi)); \
            const __m256i aa = _mm256_sign_epi8(wa, wa); \
            const __m256  sa = ue4m3_pair_vec(blk[0], blk[2]); \
            const __m256i pa0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa0, wa)), ones); \
            const __m256i pa1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa1, wa)), ones); \
            (ac0) = _mm256_fmadd_ps(_mm256_mul_ps(da0, sa), _mm256_cvtepi32_ps(pa0), (ac0)); \
            (ac1) = _mm256_fmadd_ps(_mm256_mul_ps(da1, sa), _mm256_cvtepi32_ps(pa1), (ac1)); \
            const __m256i wb = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo, hi)); \
            const __m256i ab = _mm256_sign_epi8(wb, wb); \
            const __m256  sb = ue4m3_pair_vec(blk[1], blk[3]); \
            const __m256i pb0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb0, wb)), ones); \
            const __m256i pb1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb1, wb)), ones); \
            (ac0) = _mm256_fmadd_ps(_mm256_mul_ps(db0, sb), _mm256_cvtepi32_ps(pb0), (ac0)); \
            (ac1) = _mm256_fmadd_ps(_mm256_mul_ps(db1, sb), _mm256_cvtepi32_ps(pb1), (ac1)); \
        } while (0)
        LK_Q8_2R_M2(s0, a00, a01);
        LK_Q8_2R_M2(s1, a10, a11);
        #undef LK_Q8_2R_M2
    }
    o0[0] = hsum8(a00); o0[1] = hsum8(a01);
    o1[0] = hsum8(a10); o1[1] = hsum8(a11);
}

// 2-row x M-token (M = 3, 4) Q8_0 NVFP4 dot product: shares activation loads
// across 2 weight rows (gate[j]+up[j] or down[i..i+1]) for 4-stream decode and
// small piggybacked prefill chunks without YMM spills.
#define LK_DEF_NVFP4_Q8_2R(M) \
__attribute__((target("avx2,fma"))) \
static void nvfp4_q8_dot_2r_m##M(const uint8_t * __restrict__ s0, \
                                 const uint8_t * __restrict__ s1, \
                                 const lk_q8_act64_t * const * __restrict__ xqs, \
                                 int nb, float o0[M], float o1[M]) { \
    const __m256i tbl  = nvfp4_code_table256(); \
    const __m256i m4   = _mm256_set1_epi8(0x0f); \
    const __m256i ones = _mm256_set1_epi16(1); \
    __m256 a0[M], a1[M]; \
    for (int t = 0; t < M; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); } \
    for (int b = 0; b < nb; ++b) { \
        const uint8_t * b0 = s0 + (size_t) b * 36; \
        const uint8_t * b1 = s1 + (size_t) b * 36; \
        const __m256i q0  = _mm256_loadu_si256((const __m256i *) (b0 + 4)); \
        const __m256i lo0 = _mm256_and_si256(q0, m4); \
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4); \
        const __m256i q1  = _mm256_loadu_si256((const __m256i *) (b1 + 4)); \
        const __m256i lo1 = _mm256_and_si256(q1, m4); \
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4); \
        { \
            const __m256i wa0 = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo0, hi0)); \
            const __m256i aa0 = _mm256_sign_epi8(wa0, wa0); \
            const __m256  sa0 = ue4m3_pair_vec(b0[0], b0[2]); \
            const __m256i wa1 = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo1, hi1)); \
            const __m256i aa1 = _mm256_sign_epi8(wa1, wa1); \
            const __m256  sa1 = ue4m3_pair_vec(b1[0], b1[2]); \
            for (int t = 0; t < M; ++t) { \
                const lk_q8_act64_t * xt = xqs[t] + b; \
                const __m256i qa = _mm256_loadu_si256((const __m256i *) xt->qa); \
                const __m256  da = _mm256_loadu_ps(xt->da); \
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa0, _mm256_sign_epi8(qa, wa0)), ones); \
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa1, _mm256_sign_epi8(qa, wa1)), ones); \
                a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(da, sa0), _mm256_cvtepi32_ps(p0), a0[t]); \
                a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(da, sa1), _mm256_cvtepi32_ps(p1), a1[t]); \
            } \
        } \
        { \
            const __m256i wb0 = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo0, hi0)); \
            const __m256i ab0 = _mm256_sign_epi8(wb0, wb0); \
            const __m256  sb0 = ue4m3_pair_vec(b0[1], b0[3]); \
            const __m256i wb1 = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo1, hi1)); \
            const __m256i ab1 = _mm256_sign_epi8(wb1, wb1); \
            const __m256  sb1 = ue4m3_pair_vec(b1[1], b1[3]); \
            for (int t = 0; t < M; ++t) { \
                const lk_q8_act64_t * xt = xqs[t] + b; \
                const __m256i qb = _mm256_loadu_si256((const __m256i *) xt->qb); \
                const __m256  db = _mm256_loadu_ps(xt->db); \
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab0, _mm256_sign_epi8(qb, wb0)), ones); \
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab1, _mm256_sign_epi8(qb, wb1)), ones); \
                a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(db, sb0), _mm256_cvtepi32_ps(p0), a0[t]); \
                a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(db, sb1), _mm256_cvtepi32_ps(p1), a1[t]); \
            } \
        } \
    } \
    for (int t = 0; t < M; ++t) { o0[t] = hsum8(a0[t]); o1[t] = hsum8(a1[t]); } \
}

LK_DEF_NVFP4_Q8_2R(3)
LK_DEF_NVFP4_Q8_2R(4)
#undef LK_DEF_NVFP4_Q8_2R

// 2-row x M-token (1 <= M <= 4) dispatch sharing Q8_0 activation loads within 24 KiB L1D.
__attribute__((target("avx2,fma")))
static inline void nvfp4_q8_dot_2r_mc(const uint8_t * __restrict__ s0,
                                      const uint8_t * __restrict__ s1,
                                      const lk_q8_act64_t * const * __restrict__ xqs,
                                      int mc, int nb, float o0[4], float o1[4]) {
    switch (mc) {
        case 4: nvfp4_q8_dot_2r_m4(s0, s1, xqs, nb, o0, o1); break;
        case 3: nvfp4_q8_dot_2r_m3(s0, s1, xqs, nb, o0, o1); break;
        case 2: nvfp4_q8_dot_2r_m2(s0, s1, xqs[0], xqs[1], nb, o0, o1); break;
        case 1: nvfp4_q8_dot_2r_m1(s0, s1, xqs[0], nb, &o0[0], &o1[0]); break;
    }
}

// 1-row x M-token (compile-time M = 1..8) Q8_0 NVFP4 dot product:
// Keeps all M accumulators strictly in YMM registers (zero stack spills) and
// decodes each 64-weight NVFP4 block ONCE across all M tokens.
#define LK_DEF_NVFP4_Q8_1R(M) \
__attribute__((target("avx2,fma"))) \
static void nvfp4_q8_dot_1r_m##M(const uint8_t * __restrict__ src, \
                                 const lk_q8_act64_t * const * __restrict__ xqs, \
                                 int nb, float * __restrict__ out) { \
    const __m256i tbl  = nvfp4_code_table256(); \
    const __m256i m4   = _mm256_set1_epi8(0x0f); \
    const __m256i ones = _mm256_set1_epi16(1); \
    __m256 acc[M]; \
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps(); \
    for (int b = 0; b < nb; ++b) { \
        const uint8_t * blk = src + (size_t) b * 36; \
        const __m256i q  = _mm256_loadu_si256((const __m256i *) (blk + 4)); \
        const __m256i lo = _mm256_and_si256(q, m4); \
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4); \
        { \
            const __m256i wa = _mm256_shuffle_epi8(tbl, _mm256_unpacklo_epi64(lo, hi)); \
            const __m256i aa = _mm256_sign_epi8(wa, wa); \
            const __m256  sa = ue4m3_pair_vec(blk[0], blk[2]); \
            for (int t = 0; t < M; ++t) { \
                const lk_q8_act64_t * xt = xqs[t] + b; \
                const __m256i qa = _mm256_loadu_si256((const __m256i *) xt->qa); \
                const __m256  da = _mm256_loadu_ps(xt->da); \
                const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(qa, wa)), ones); \
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(da, sa), _mm256_cvtepi32_ps(pa), acc[t]); \
            } \
        } \
        { \
            const __m256i wb = _mm256_shuffle_epi8(tbl, _mm256_unpackhi_epi64(lo, hi)); \
            const __m256i ab = _mm256_sign_epi8(wb, wb); \
            const __m256  sb = ue4m3_pair_vec(blk[1], blk[3]); \
            for (int t = 0; t < M; ++t) { \
                const lk_q8_act64_t * xt = xqs[t] + b; \
                const __m256i qb = _mm256_loadu_si256((const __m256i *) xt->qb); \
                const __m256  db = _mm256_loadu_ps(xt->db); \
                const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(qb, wb)), ones); \
                acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(db, sb), _mm256_cvtepi32_ps(pb), acc[t]); \
            } \
        } \
    } \
    for (int t = 0; t < M; ++t) out[t] = hsum8(acc[t]); \
}

LK_DEF_NVFP4_Q8_1R(1)
LK_DEF_NVFP4_Q8_1R(2)
LK_DEF_NVFP4_Q8_1R(3)
LK_DEF_NVFP4_Q8_1R(4)
LK_DEF_NVFP4_Q8_1R(5)
LK_DEF_NVFP4_Q8_1R(6)
LK_DEF_NVFP4_Q8_1R(7)
LK_DEF_NVFP4_Q8_1R(8)
#undef LK_DEF_NVFP4_Q8_1R

static inline void nvfp4_q8_dot_1r_m(const uint8_t * __restrict__ src,
                                     const lk_q8_act64_t * const * __restrict__ xqs,
                                     int m, int nb, float * __restrict__ out) {
    switch (m) {
        case 1: nvfp4_q8_dot_1r_m1(src, xqs, nb, out); break;
        case 2: nvfp4_q8_dot_1r_m2(src, xqs, nb, out); break;
        case 3: nvfp4_q8_dot_1r_m3(src, xqs, nb, out); break;
        case 4: nvfp4_q8_dot_1r_m4(src, xqs, nb, out); break;
        case 5: nvfp4_q8_dot_1r_m5(src, xqs, nb, out); break;
        case 6: nvfp4_q8_dot_1r_m6(src, xqs, nb, out); break;
        case 7: nvfp4_q8_dot_1r_m7(src, xqs, nb, out); break;
        case 8: nvfp4_q8_dot_1r_m8(src, xqs, nb, out); break;
    }
}

// Phase-1 Q8_0 NVFP4 gate+up+SwiGLU over rows `[row_start, row_end)`.
// `x_q8_ptrs[t]` points to token `t`'s pre-packed `(k/64) * 128` byte activation.
// If `act_q8_out != NULL` and `row_start, row_end, n` are multiples of 64:
//   - when `act_out == NULL`, writes SwiGLU outputs directly into a 2 KiB L1D-hot
//     stack tile `[8][64]` and quantizes straight into `act_q8_out` (0 bytes of
//     dead FP32 `act_buf` write traffic on DDR4!).
//   - when `act_out != NULL`, writes `act_out` and quantizes while L1-hot.
__attribute__((target("avx2,fma")))
void lk_nvfp4_gate_up_rows_q8(const uint8_t * gate, const uint8_t * up,
                              float s_gate, float s_up, float limit,
                              const uint8_t * const * x_q8_ptrs, int m, int k, int n,
                              int row_start, int row_end,
                              float * act_out, uint8_t * act_q8_out) {
    const int nb = k / 64;
    const size_t stride = (size_t) nb * 36;
    const lk_q8_act64_t * const * xqs = (const lk_q8_act64_t * const *) x_q8_ptrs;
    if (act_out == NULL) {
        if (act_q8_out == NULL || (row_start & 63) != 0 || (row_end & 63) != 0 || (n & 63) != 0) {
            return;
        }
        const size_t q_row_bytes = (size_t) (n / 64) * 128;
        if (m == 1) {
            const lk_q8_act64_t * x0 = xqs[0];
            float g_tile[64], u_tile[64], tile[64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; jj += 2) {
                    const int j = jb + jj;
                    const uint8_t * rg0 = gate + (size_t) j * stride;
                    const uint8_t * ru0 = up + (size_t) j * stride;
                    if (j + 2 < row_end) {
                        _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                    }
                    nvfp4_q8_dot_4r_m1(rg0, rg0 + stride, ru0, ru0 + stride, x0, nb,
                                       &g_tile[jj], &g_tile[jj + 1], &u_tile[jj], &u_tile[jj + 1]);
                }
                apply_swiglu_scaled_avx2(g_tile, u_tile, s_gate, s_up, limit, 64, tile);
                lk_nvfp4_quant_act(tile, act_q8_out + (size_t) (jb / 64) * 128, 64);
            }
        } else if (m == 2) {
            const lk_q8_act64_t * x0 = xqs[0];
            const lk_q8_act64_t * x1 = xqs[1];
            float g_tile[2][64], u_tile[2][64], tile[64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; jj += 2) {
                    const int j = jb + jj;
                    const uint8_t * rg0 = gate + (size_t) j * stride;
                    const uint8_t * ru0 = up + (size_t) j * stride;
                    if (j + 2 < row_end) {
                        _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                    }
                    float g0[2], g1[2], u0[2], u1[2];
                    nvfp4_q8_dot_4r_m2(rg0, rg0 + stride, ru0, ru0 + stride, x0, x1, nb, g0, g1, u0, u1);
                    g_tile[0][jj] = g0[0]; g_tile[0][jj + 1] = g1[0];
                    u_tile[0][jj] = u0[0]; u_tile[0][jj + 1] = u1[0];
                    g_tile[1][jj] = g0[1]; g_tile[1][jj + 1] = g1[1];
                    u_tile[1][jj] = u0[1]; u_tile[1][jj + 1] = u1[1];
                }
                const size_t q_off = (size_t) (jb / 64) * 128;
                apply_swiglu_scaled_avx2(g_tile[0], u_tile[0], s_gate, s_up, limit, 64, tile);
                lk_nvfp4_quant_act(tile, act_q8_out + q_off, 64);
                apply_swiglu_scaled_avx2(g_tile[1], u_tile[1], s_gate, s_up, limit, 64, tile);
                lk_nvfp4_quant_act(tile, act_q8_out + q_row_bytes + q_off, 64);
            }
        } else {
            // 64 rows of gate+up = 110.6 KiB (L2-resident), while 4-token activation
            // slices stay strictly <= 24 KiB inside L1D and share loads across gate+up!
            float g_tile[4][64], u_tile[4][64], tile[64];
            float gv[4], uv[4];
            for (int jb = row_start; jb < row_end; jb += 64) {
                const size_t q_off = (size_t) (jb / 64) * 128;
                for (int c = 0; c < m; c += 4) {
                    const int mc = (m - c < 4) ? (m - c) : 4;
                    const lk_q8_act64_t * const * xsub = xqs + c;
                    for (int jj = 0; jj < 64; ++jj) {
                        const int j = jb + jj;
                        const uint8_t * rg = gate + (size_t) j * stride;
                        const uint8_t * ru = up + (size_t) j * stride;
                        if (jj + 1 < 64) {
                            _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                            _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                        }
                        nvfp4_q8_dot_2r_mc(rg, ru, xsub, mc, nb, gv, uv);
                        for (int t = 0; t < mc; ++t) {
                            g_tile[t][jj] = gv[t];
                            u_tile[t][jj] = uv[t];
                        }
                    }
                    for (int t = 0; t < mc; ++t) {
                        apply_swiglu_scaled_avx2(g_tile[t], u_tile[t], s_gate, s_up, limit, 64, tile);
                        lk_nvfp4_quant_act(
                            tile,
                            act_q8_out + (size_t) (c + t) * q_row_bytes + q_off,
                            64
                        );
                    }
                }
            }
        }
        return;
    }
    if (m == 1) {
        const lk_q8_act64_t * x0 = xqs[0];
        float g_buf[64], u_buf[64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            int jj = 0;
            for (; jj + 1 < blk; jj += 2) {
                const int j = j0 + jj;
                const uint8_t * rg0 = gate + (size_t) j * stride;
                const uint8_t * ru0 = up + (size_t) j * stride;
                if (j + 2 < row_end) {
                    _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                }
                nvfp4_q8_dot_4r_m1(rg0, rg0 + stride, ru0, ru0 + stride, x0, nb,
                                   &g_buf[jj], &g_buf[jj + 1], &u_buf[jj], &u_buf[jj + 1]);
            }
            if (jj < blk) {
                const int j = j0 + jj;
                nvfp4_q8_dot_2r_m1(gate + (size_t) j * stride, up + (size_t) j * stride,
                                   x0, nb, &g_buf[jj], &u_buf[jj]);
            }
            apply_swiglu_scaled_avx2(g_buf, u_buf, s_gate, s_up, limit, blk, act_out + j0);
        }
    } else if (m == 2) {
        const lk_q8_act64_t * x0 = xqs[0];
        const lk_q8_act64_t * x1 = xqs[1];
        float g_buf[2][64], u_buf[2][64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            int jj = 0;
            for (; jj + 1 < blk; jj += 2) {
                const int j = j0 + jj;
                const uint8_t * rg0 = gate + (size_t) j * stride;
                const uint8_t * ru0 = up + (size_t) j * stride;
                if (j + 2 < row_end) {
                    _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                }
                float g0[2], g1[2], u0[2], u1[2];
                nvfp4_q8_dot_4r_m2(rg0, rg0 + stride, ru0, ru0 + stride, x0, x1, nb, g0, g1, u0, u1);
                g_buf[0][jj] = g0[0]; g_buf[0][jj + 1] = g1[0];
                u_buf[0][jj] = u0[0]; u_buf[0][jj + 1] = u1[0];
                g_buf[1][jj] = g0[1]; g_buf[1][jj + 1] = g1[1];
                u_buf[1][jj] = u0[1]; u_buf[1][jj + 1] = u1[1];
            }
            if (jj < blk) {
                const int j = j0 + jj;
                float gv[2], uv[2];
                nvfp4_q8_dot_2r_m2(gate + (size_t) j * stride, up + (size_t) j * stride,
                                   x0, x1, nb, gv, uv);
                g_buf[0][jj] = gv[0]; u_buf[0][jj] = uv[0];
                g_buf[1][jj] = gv[1]; u_buf[1][jj] = uv[1];
            }
            apply_swiglu_scaled_avx2(g_buf[0], u_buf[0], s_gate, s_up, limit, blk, act_out + j0);
            apply_swiglu_scaled_avx2(g_buf[1], u_buf[1], s_gate, s_up, limit, blk, act_out + n + j0);
        }
    } else {
        float g_buf[4][64], u_buf[4][64];
        float gv[4], uv[4];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            for (int c = 0; c < m; c += 4) {
                const int mc = (m - c < 4) ? (m - c) : 4;
                const lk_q8_act64_t * const * xsub = xqs + c;
                for (int jj = 0; jj < blk; ++jj) {
                    const int j = j0 + jj;
                    const uint8_t * rg = gate + (size_t) j * stride;
                    const uint8_t * ru = up + (size_t) j * stride;
                    if (jj + 1 < blk) {
                        _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                    }
                    nvfp4_q8_dot_2r_mc(rg, ru, xsub, mc, nb, gv, uv);
                    for (int t = 0; t < mc; ++t) {
                        g_buf[t][jj] = gv[t];
                        u_buf[t][jj] = uv[t];
                    }
                }
                for (int t = 0; t < mc; ++t) {
                    apply_swiglu_scaled_avx2(g_buf[t], u_buf[t], s_gate, s_up, limit, blk,
                                             act_out + (size_t) (c + t) * n + j0);
                }
            }
        }
    }
    // Quantize the just-produced chunk `[row_start..row_end)` directly while L1-hot!
    if (act_q8_out != NULL && (row_start & 63) == 0 && (row_end & 63) == 0 && (n & 63) == 0) {
        const size_t q_row_bytes = (size_t) (n / 64) * 128;
        const size_t q_off = (size_t) (row_start / 64) * 128;
        const int span = row_end - row_start;
        for (int t = 0; t < m; ++t) {
            lk_nvfp4_quant_act(
                act_out + (size_t) t * n + row_start,
                act_q8_out + (size_t) t * q_row_bytes + q_off,
                span
            );
        }
    }
}

// Phase-2 Q8_0 NVFP4 down projection over rows `[row_start, row_end)`.
// `act_q8` holds `m` contiguous packed rows, each `(n/64) * 128` bytes.
__attribute__((target("avx2,fma")))
void lk_nvfp4_down_rows_q8(const uint8_t * down, float s_down,
                           const float * weights, const uint8_t * act_q8,
                           int m, int n, int hidden,
                           int row_start, int row_end,
                           const int * tok_idx, float * out_acc) {
    const int nb = n / 64;
    const size_t stride = (size_t) nb * 36;
    const lk_q8_act64_t * act_base = (const lk_q8_act64_t *) act_q8;
    if (m == 1) {
        const float sw = s_down * weights[0];
        float * dst = out_acc + (size_t) tok_idx[0] * hidden;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 4 < row_end) _mm_prefetch((const char *) (r0 + 4 * stride), _MM_HINT_T0);
            float v0, v1, v2, v3;
            nvfp4_q8_dot_4r_m1(r0, r0 + stride, r0 + 2 * stride, r0 + 3 * stride,
                               act_base, nb, &v0, &v1, &v2, &v3);
            dst[i]     += v0 * sw;
            dst[i + 1] += v1 * sw;
            dst[i + 2] += v2 * sw;
            dst[i + 3] += v3 * sw;
        }
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            float v0, v1;
            nvfp4_q8_dot_2r_m1(r0, r0 + stride, act_base, nb, &v0, &v1);
            dst[i]     += v0 * sw;
            dst[i + 1] += v1 * sw;
        }
        if (i < row_end) {
            const lk_q8_act64_t * p0 = act_base;
            float v0;
            nvfp4_q8_dot_1r_m(down + (size_t) i * stride, &p0, 1, nb, &v0);
            dst[i] += v0 * sw;
        }
        return;
    }
    if (m == 2) {
        const float sw0 = s_down * weights[0], sw1 = s_down * weights[1];
        float * d0 = out_acc + (size_t) tok_idx[0] * hidden;
        float * d1 = out_acc + (size_t) tok_idx[1] * hidden;
        const lk_q8_act64_t * a0 = act_base;
        const lk_q8_act64_t * a1 = act_base + nb;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 4 < row_end) _mm_prefetch((const char *) (r0 + 4 * stride), _MM_HINT_T0);
            float v0[2], v1[2], v2[2], v3[2];
            nvfp4_q8_dot_4r_m2(r0, r0 + stride, r0 + 2 * stride, r0 + 3 * stride,
                               a0, a1, nb, v0, v1, v2, v3);
            d0[i]     += v0[0] * sw0; d1[i]     += v0[1] * sw1;
            d0[i + 1] += v1[0] * sw0; d1[i + 1] += v1[1] * sw1;
            d0[i + 2] += v2[0] * sw0; d1[i + 2] += v2[1] * sw1;
            d0[i + 3] += v3[0] * sw0; d1[i + 3] += v3[1] * sw1;
        }
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            float v0[2], v1[2];
            nvfp4_q8_dot_2r_m2(r0, r0 + stride, a0, a1, nb, v0, v1);
            d0[i]     += v0[0] * sw0; d1[i]     += v0[1] * sw1;
            d0[i + 1] += v1[0] * sw0; d1[i + 1] += v1[1] * sw1;
        }
        if (i < row_end) {
            const lk_q8_act64_t * ptrs[2] = {a0, a1};
            float dv[2];
            nvfp4_q8_dot_1r_m(down + (size_t) i * stride, ptrs, 2, nb, dv);
            d0[i] += dv[0] * sw0; d1[i] += dv[1] * sw1;
        }
        return;
    }
    if (m == 3 || m == 4) {
        const lk_q8_act64_t * ptrs[4];
        float sw[4];
        float * dsts[4];
        for (int t = 0; t < m; ++t) {
            ptrs[t] = act_base + (size_t) t * nb;
            sw[t] = s_down * weights[t];
            dsts[t] = out_acc + (size_t) tok_idx[t] * hidden;
        }
        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
            float v0[4], v1[4];
            if (m == 3) {
                nvfp4_q8_dot_2r_m3(r0, r0 + stride, ptrs, nb, v0, v1);
            } else {
                nvfp4_q8_dot_2r_m4(r0, r0 + stride, ptrs, nb, v0, v1);
            }
            for (int t = 0; t < m; ++t) {
                dsts[t][i]     += v0[t] * sw[t];
                dsts[t][i + 1] += v1[t] * sw[t];
            }
        }
        if (i < row_end) {
            float dv[4];
            nvfp4_q8_dot_1r_m(down + (size_t) i * stride, ptrs, m, nb, dv);
            for (int t = 0; t < m; ++t) {
                dsts[t][i] += dv[t] * sw[t];
            }
        }
        return;
    }
    // m >= 5: 64-column x 16-token L1 stack-tiled accumulation (`P-5`).
    // Keeps each 4 KiB output tile (`16 x 64` floats) strictly L1D-resident while
    // computing row pairs, then flushes contiguously into `out_acc` via AVX2 `_mm256_add_ps`
    // (0-ULP bit-identical to un-tiled scalar adds, eliminating scattered RMW misses!).
    const lk_q8_act64_t * ptrs[8];
    float v0[4], v1[4];
    float tile[16][64] __attribute__((aligned(32)));
    for (int i0 = row_start; i0 < row_end; i0 += 64) {
        const int ncols = (row_end - i0 < 64) ? (row_end - i0) : 64;
        for (int t0 = 0; t0 < m; t0 += 16) {
            const int mt = (m - t0 < 16) ? (m - t0) : 16;
            float sw_blk[16];
            for (int t = 0; t < mt; ++t) sw_blk[t] = s_down * weights[t0 + t];

            int col = 0;
            for (; col + 1 < ncols; col += 2) {
                const int i = i0 + col;
                const uint8_t * r0 = down + (size_t) i * stride;
                const uint8_t * r1 = r0 + stride;
                if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
                for (int c = 0; c < mt; c += 4) {
                    const int mc = (mt - c < 4) ? (mt - c) : 4;
                    for (int u = 0; u < mc; ++u) ptrs[u] = act_base + (size_t) (t0 + c + u) * nb;
                    nvfp4_q8_dot_2r_mc(r0, r1, ptrs, mc, nb, v0, v1);
                    for (int u = 0; u < mc; ++u) {
                        const float sw = sw_blk[c + u];
                        tile[c + u][col]     = v0[u] * sw;
                        tile[c + u][col + 1] = v1[u] * sw;
                    }
                }
            }
            if (col < ncols) {
                float dv[8];
                const uint8_t * rd = down + (size_t) (i0 + col) * stride;
                for (int c = 0; c < mt; c += 8) {
                    const int mc = (mt - c < 8) ? (mt - c) : 8;
                    for (int u = 0; u < mc; ++u) ptrs[u] = act_base + (size_t) (t0 + c + u) * nb;
                    nvfp4_q8_dot_1r_m(rd, ptrs, mc, nb, dv);
                    for (int u = 0; u < mc; ++u) {
                        tile[c + u][col] = dv[u] * sw_blk[c + u];
                    }
                }
            }
            // Contiguous AVX2 RMW flush of each token's 64-float slice into `out_acc`.
            for (int t = 0; t < mt; ++t) {
                float * dst = out_acc + (size_t) tok_idx[t0 + t] * hidden + i0;
                const float * src = tile[t];
                int k = 0;
                for (; k + 7 < ncols; k += 8) {
                    __m256 d = _mm256_loadu_ps(dst + k);
                    __m256 a = _mm256_load_ps(src + k);
                    _mm256_storeu_ps(dst + k, _mm256_add_ps(d, a));
                }
                for (; k < ncols; ++k) {
                    dst[k] += src[k];
                }
            }
        }
    }
}

// ============================================================================
// MXFP4 & IQ4_NL AVX2+FMA kernels (DeepSeek-V4.1-Flash GGUF & Basalt)
// ============================================================================

static inline float e8m0_half_f32(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

static const int8_t iq4nl_codes[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// MXFP4 block: 1 byte E8M0 scale, 16 bytes qs (low nibbles -> 0..16, high -> 16..32)
__attribute__((target("avx2,fma")))
float lk_gemv_mxfp4(const uint8_t * src, const float * x, int k) {
    const __m128i lut = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + (size_t) b * 17;
        const float d = e8m0_half_f32(blk[0]);
        const __m128i qs = _mm_loadu_si128((const __m128i *) (blk + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
        const float * xb = x + (size_t) b * 32;
        __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
        p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), p0);
        __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16));
        p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), p1);
        const __m256 dv = _mm256_set1_ps(d);
        acc0 = _mm256_fmadd_ps(p0, dv, acc0);
        acc1 = _mm256_fmadd_ps(p1, dv, acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// IQ4_NL block: f16 d, 16 bytes qs (low nibbles -> 0..16, high -> 16..32)
__attribute__((target("avx2,fma")))
float lk_gemv_iq4_nl(const uint8_t * src, const float * x, int k) {
    const __m128i lut = _mm_loadu_si128((const __m128i *) iq4nl_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + (size_t) b * 18;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const __m128i qs = _mm_loadu_si128((const __m128i *) (blk + 2));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
        const float * xb = x + (size_t) b * 32;
        __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb));
        p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), p0);
        __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16));
        p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), p1);
        const __m256 dv = _mm256_set1_ps(d);
        acc0 = _mm256_fmadd_ps(p0, dv, acc0);
        acc1 = _mm256_fmadd_ps(p1, dv, acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

// 4-row exact FP32 MXFP4 dot product sharing x loads across 4 rows.
__attribute__((target("avx2,fma")))
static inline void mxfp4_row_dot_4r(const uint8_t * __restrict__ s0,
                                    const uint8_t * __restrict__ s1,
                                    const uint8_t * __restrict__ s2,
                                    const uint8_t * __restrict__ s3,
                                    const float * __restrict__ x, int k,
                                    float * o0, float * o1, float * o2, float * o3) {
    const __m128i lut = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + (size_t) b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb);
        const __m256 x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);
        #define LK_DO_MXFP4_ROW(si, ai) do { \
            const uint8_t * blk = (si) + (size_t) b * 17; \
            const __m128i qs = _mm_loadu_si128((const __m128i *) (blk + 1)); \
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask)); \
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask)); \
            __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), x0); \
            p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), x1, p); \
            p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), x2, p); \
            p = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), x3, p); \
            (ai) = _mm256_fmadd_ps(p, _mm256_set1_ps(e8m0_half_f32(blk[0])), (ai)); \
        } while (0)
        LK_DO_MXFP4_ROW(s0, a0);
        LK_DO_MXFP4_ROW(s1, a1);
        LK_DO_MXFP4_ROW(s2, a2);
        LK_DO_MXFP4_ROW(s3, a3);
        #undef LK_DO_MXFP4_ROW
    }
    *o0 = hsum8(a0);
    *o1 = hsum8(a1);
    *o2 = hsum8(a2);
    *o3 = hsum8(a3);
}

// Batched MXFP4 single-row dot against M <= 8 tokens.
__attribute__((target("avx2,fma")))
static inline void mxfp4_row_dot_m(const uint8_t * __restrict__ src,
                                   const float * __restrict__ x_mat,
                                   int m, int k, float * __restrict__ out) {
    if (m == 1) {
        out[0] = lk_gemv_mxfp4(src, x_mat, k);
        return;
    }
    const __m128i lut = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = _mm256_setzero_ps();
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + (size_t) b * 17;
        const __m256 dv = _mm256_set1_ps(e8m0_half_f32(blk[0]));
        const __m128i qs = _mm_loadu_si128((const __m128i *) (blk + 1));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(lo, 8))), dv);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(hi, 8))), dv);
        const int off = b * 32;
        for (int t = 0; t < m; ++t) {
            const float * xt = x_mat + (size_t) t * k + off;
            __m256 a = acc[t];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt), a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), a);
            acc[t] = a;
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum8(acc[t]);
}

__attribute__((target("avx2,fma")))
void lk_mxfp4_gate_up_rows(const uint8_t * gate, const uint8_t * up,
                           float limit, const float * x_mat,
                           int m, int k, int n,
                           int row_start, int row_end, float * act_out) {
    const size_t stride = (size_t) (k / 32) * 17;
    if (m == 1) {
        float g_buf[64], u_buf[64];
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            int jj = 0;
            for (; jj + 1 < blk; jj += 2) {
                const int j = j0 + jj;
                const uint8_t * rg0 = gate + (size_t) j * stride;
                const uint8_t * ru0 = up + (size_t) j * stride;
                if (j + 2 < row_end) {
                    _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                }
                mxfp4_row_dot_4r(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, k,
                                 &g_buf[jj], &g_buf[jj + 1], &u_buf[jj], &u_buf[jj + 1]);
            }
            if (jj < blk) {
                const int j = j0 + jj;
                g_buf[jj] = lk_gemv_mxfp4(gate + (size_t) j * stride, x_mat, k);
                u_buf[jj] = lk_gemv_mxfp4(up + (size_t) j * stride, x_mat, k);
            }
            apply_swiglu_scaled_avx2(g_buf, u_buf, 1.0f, 1.0f, limit, blk, act_out + j0);
        }
        return;
    }
    float g_buf[8][64], u_buf[8][64];
    float gv[8], uv[8];
    for (int c = 0; c < m; c += 8) {
        const int mc = (m - c < 8) ? (m - c) : 8;
        const float * xc = x_mat + (size_t) c * k;
        for (int j0 = row_start; j0 < row_end; j0 += 64) {
            const int blk = (row_end - j0 < 64) ? (row_end - j0) : 64;
            for (int jj = 0; jj < blk; ++jj) {
                const int j = j0 + jj;
                const uint8_t * rg = gate + (size_t) j * stride;
                const uint8_t * ru = up + (size_t) j * stride;
                if (j + 1 < row_end) {
                    _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                    _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                }
                mxfp4_row_dot_m(rg, xc, mc, k, gv);
                mxfp4_row_dot_m(ru, xc, mc, k, uv);
                for (int t = 0; t < mc; ++t) {
                    g_buf[t][jj] = gv[t];
                    u_buf[t][jj] = uv[t];
                }
            }
            for (int t = 0; t < mc; ++t) {
                apply_swiglu_scaled_avx2(g_buf[t], u_buf[t], 1.0f, 1.0f, limit, blk,
                                         act_out + (size_t) (c + t) * n + j0);
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void lk_mxfp4_down_rows(const uint8_t * down, const float * weights,
                        const float * act_mat, int m, int n, int hidden,
                        int row_start, int row_end,
                        const int * tok_idx, float * out_acc) {
    const size_t stride = (size_t) (n / 32) * 17;
    if (m == 1) {
        const float w0 = weights[0];
        float * dst = out_acc + (size_t) tok_idx[0] * hidden;
        int i = row_start;
        for (; i + 3 < row_end; i += 4) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 4 < row_end) _mm_prefetch((const char *) (r0 + 4 * stride), _MM_HINT_T0);
            float v0, v1, v2, v3;
            mxfp4_row_dot_4r(r0, r0 + stride, r0 + 2 * stride, r0 + 3 * stride,
                             act_mat, n, &v0, &v1, &v2, &v3);
            dst[i]     += v0 * w0;
            dst[i + 1] += v1 * w0;
            dst[i + 2] += v2 * w0;
            dst[i + 3] += v3 * w0;
        }
        for (; i < row_end; ++i) {
            dst[i] += lk_gemv_mxfp4(down + (size_t) i * stride, act_mat, n) * w0;
        }
        return;
    }
    float dv[8];
    for (int c = 0; c < m; c += 8) {
        int mc = (m - c < 8) ? (m - c) : 8;
        const float * ac = act_mat + (size_t) c * n;
        for (int i = row_start; i < row_end; ++i) {
            const uint8_t * rd = down + (size_t) i * stride;
            if (i + 1 < row_end) _mm_prefetch((const char *) (rd + stride), _MM_HINT_T0);
            mxfp4_row_dot_m(rd, ac, mc, n, dv);
            for (int t = 0; t < mc; ++t) {
                out_acc[(size_t) tok_idx[c + t] * hidden + i] += dv[t] * weights[c + t];
            }
        }
    }
}

// ============================================================================
// STQ-Trellis PAIR1 (pair1-w16-v1, Basalt experts.layout v8, types 192..=212)
// ============================================================================

typedef struct {
    uint32_t mult;
    uint32_t rot;
    uint32_t mask0;
    uint32_t mask1;
} lk_pair1_params_t;

static const lk_pair1_params_t lk_pair1_table[21] = {
    { 0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u }, // 0: n=24
    { 0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u }, // 1: n=26
    { 0x7AA2BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u }, // 2: n=28
    { 0x7B229E11u,  3u, 0x8ED78C13u, 0x8ECE8C03u }, // 3: n=30
    { 0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u }, // 4: n=32
    { 0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu }, // 5: n=34
    { 0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu }, // 6: n=36
    { 0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 7: n=38
    { 0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu }, // 8: n=40
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 9: n=42
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 10: n=44
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 11: n=46
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 12: n=48
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 13: n=50
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 14: n=52
    { 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu }, // 15: n=54
    { 0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu }, // 16: n=56
    { 0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u }, // 17: n=58
    { 0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u }, // 18: n=60
    { 0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u }, // 19: n=62
    { 0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u }, // 20: n=64
};

typedef struct {
    uint16_t base_b;
    uint8_t  shared_win;
    uint8_t  pad0;
    uint8_t  shuf[32];
    uint32_t rshift[8];
} lk_pair1_simd_grp_t;

static lk_pair1_simd_grp_t g_pair1_simd[21][8][2] __attribute__((aligned(32)));
static int g_pair1_pos_ready = 0;

__attribute__((constructor))
static void pair1_init_pos_lut(void) {
    if (__atomic_load_n(&g_pair1_pos_ready, __ATOMIC_ACQUIRE)) return;
    // Pre-permute lane order so low 128-bit lane = output row r_lo and high 128-bit lane = r_lo + 8,
    // matching xq's [0,1, 8,9, 2,3, 10,11] / [4,5, 12,13, 6,7, 14,15] layout with zero cross-lane shuffles.
    static const int k_lane_order[8] = { 0, 1, 4, 5, 2, 3, 6, 7 };
    for (int ri = 0; ri < 21; ++ri) {
        const int n = 24 + 2 * ri;
        const int nw = n / 2;
        for (int r_lo = 0; r_lo < 8; ++r_lo) {
            int raw_idx[2][8][3];
            int min_b[2] = { 1024, 1024 };
            int max_b[2] = { -1, -1 };
            uint32_t rsh[2][8];
            for (int grp = 0; grp < 2; ++grp) {
                for (int k = 0; k < 8; ++k) {
                    int j = r_lo * 16 + grp * 8 + k_lane_order[k];
                    int e = ((2 * j + 2) * n) >> 4;
                    int hi = (e - 1) / 32;
                    int shift = (hi + 1) * 32 - e;
                    int b_sh = (shift - 1) >> 3;
                    int r_sh = shift - 8 * b_sh;
                    rsh[grp][k] = (uint32_t) r_sh;
                    for (int bi = 0; bi < 3; ++bi) {
                        int vb = b_sh + bi;
                        int t_idx = (vb < 4) ? (4 * hi + 4 + vb) : (4 * hi + (vb - 4));
                        raw_idx[grp][k][bi] = t_idx;
                        if (t_idx < min_b[grp]) min_b[grp] = t_idx;
                        if (t_idx > max_b[grp]) max_b[grp] = t_idx;
                    }
                }
            }
            (void) nw;
            const int hi_all = (max_b[0] > max_b[1]) ? max_b[0] : max_b[1];
            const int can_share = (min_b[0] >= 4) && (min_b[1] >= min_b[0]) && (hi_all - min_b[0] <= 15);
            for (int grp = 0; grp < 2; ++grp) {
                const int base = (grp == 1 && can_share) ? min_b[0] : min_b[grp];
                lk_pair1_simd_grp_t * g = &g_pair1_simd[ri][r_lo][grp];
                g->base_b = (uint16_t) base;
                g->shared_win = (uint8_t) (can_share ? 1 : 0);
                g->pad0 = 0;
                for (int k = 0; k < 8; ++k) {
                    g->shuf[4 * k + 0] = (uint8_t) (raw_idx[grp][k][0] - base);
                    g->shuf[4 * k + 1] = (uint8_t) (raw_idx[grp][k][1] - base);
                    g->shuf[4 * k + 2] = (uint8_t) (raw_idx[grp][k][2] - base);
                    g->shuf[4 * k + 3] = 0x80u;
                    g->rshift[k] = rsh[grp][k];
                }
            }
        }
    }
    __atomic_store_n(&g_pair1_pos_ready, 1, __ATOMIC_RELEASE);
}

// 6-op exact pure-integer decode of 16 FP16 halves masked by `mask_abs = mask & 0x0FFF0FFF`.
// Every PAIR1 mask sets bit 15 = 1 and bits 14..12 = 0 in both halves, yielding exact w * 4096.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256i pair1_half_signed_raw(__m256i raw, __m256i mask_abs, __m256i c2048, __m256i c4096) {
    __m256i x   = _mm256_and_si256(raw, mask_abs);
    __m256i u   = _mm256_add_epi16(x, _mm256_subs_epu16(x, c2048));
    __m256i mag = _mm256_add_epi16(u, _mm256_subs_epu16(u, c4096));
    return _mm256_sign_epi16(mag, raw);
}

// Decode 8 PAIR1 codewords into 8 packed (int16 w0, int16 w1) pairs scaled by 4096.
// For rot == 19, `vm1_abs` is pre-half-swapped so all 21 rates share a single rot == 3 shift.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256i pair1_decode_cw8_i16(
    __m256i vcw, __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    __m256i c2048, __m256i c4096)
{
    __m256i prod = _mm256_mullo_epi32(vcw, vmult);
    __m256i s0   = pair1_half_signed_raw(prod, vm0_abs, c2048, c4096);
    __m256i rot3 = _mm256_or_si256(_mm256_slli_epi32(prod, 3), _mm256_srli_epi32(prod, 29));
    __m256i s1   = pair1_half_signed_raw(rot3, vm1_abs, c2048, c4096);
    __m256i w0   = _mm256_add_epi16(s0, _mm256_srli_epi32(s0, 16));
    __m256i w1   = _mm256_add_epi16(s1, _mm256_slli_epi32(s1, 16));
    return _mm256_blend_epi16(w0, w1, 0xAA);
}

// Split-half exact decoder (clean-room identity `(s0_lo + s0_hi)*q == s0_lo*q + s0_hi*q`,
// referencing upstream basalt/src/kernels/cpu/stq_pair_avx2.cpp): skips the 5-op pair-sum/blend.
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void pair1_decode_cw8_split_s01(
    __m256i vcw, __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    __m256i c2048, __m256i c4096,
    __m256i * out_s0, __m256i * out_s1)
{
    __m256i prod = _mm256_mullo_epi32(vcw, vmult);
    *out_s0 = pair1_half_signed_raw(prod, vm0_abs, c2048, c4096);
    __m256i rot3 = _mm256_or_si256(_mm256_slli_epi32(prod, 3), _mm256_srli_epi32(prod, 29));
    *out_s1 = pair1_half_signed_raw(rot3, vm1_abs, c2048, c4096);
}

__attribute__((target("avx2,fma,f16c")))
static inline void hadamard_128_block_avx2(float * blk, const float * scale_f32) {
    const __m256 inv = _mm256_set1_ps(0.0883883476f); // 1 / sqrt(128)
    const __m256 sgn1 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, (int)0x80000000u, 0, (int)0x80000000u,
        0, (int)0x80000000u, 0, (int)0x80000000u));
    const __m256 sgn2 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, (int)0x80000000u, (int)0x80000000u,
        0, 0, (int)0x80000000u, (int)0x80000000u));
    const __m256 sgn4 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, 0, 0,
        (int)0x80000000u, (int)0x80000000u, (int)0x80000000u, (int)0x80000000u));
    __m256 v[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(blk + i * 8);
        // Step 1: pairs (0,1),(2,3),(4,5),(6,7)
        x = _mm256_add_ps(_mm256_permute_ps(x, 0xB1), _mm256_xor_ps(x, sgn1));
        // Step 2: pairs (0,2),(1,3),(4,6),(5,7)
        x = _mm256_add_ps(_mm256_permute_ps(x, 0x4E), _mm256_xor_ps(x, sgn2));
        // Step 4: lo128 vs hi128
        x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x01), _mm256_xor_ps(x, sgn4));
        v[i] = x;
    }
    // Step 8
    for (int i = 0; i < 16; i += 2) {
        __m256 a = v[i], c = v[i + 1];
        v[i] = _mm256_add_ps(a, c);
        v[i + 1] = _mm256_sub_ps(a, c);
    }
    // Step 16
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = v[i + j], c = v[i + j + 2];
            v[i + j] = _mm256_add_ps(a, c);
            v[i + j + 2] = _mm256_sub_ps(a, c);
        }
    }
    // Step 32
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            __m256 a = v[i + j], c = v[i + j + 4];
            v[i + j] = _mm256_add_ps(a, c);
            v[i + j + 4] = _mm256_sub_ps(a, c);
        }
    }
    // Step 64 + inv (+ optional post scale)
    for (int j = 0; j < 8; ++j) {
        __m256 a = v[j], c = v[j + 8];
        __m256 r0 = _mm256_mul_ps(_mm256_add_ps(a, c), inv);
        __m256 r1 = _mm256_mul_ps(_mm256_sub_ps(a, c), inv);
        if (scale_f32) {
            r0 = _mm256_mul_ps(r0, _mm256_loadu_ps(scale_f32 + j * 8));
            r1 = _mm256_mul_ps(r1, _mm256_loadu_ps(scale_f32 + (j + 8) * 8));
        }
        _mm256_storeu_ps(blk + j * 8, r0);
        _mm256_storeu_ps(blk + (j + 8) * 8, r1);
    }
}

__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void pair1_decode_rpair_regs(
    const uint8_t * tptr, const uint8_t * wrap, int use_tbuf, int fast_direct,
    uint16_t base0, uint16_t base1, int shared_win,
    __m256i shuf0, __m256i rsh0, __m256i shuf1, __m256i rsh1,
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    __m256i c2048, __m256i c4096, __m256i mask16,
    __m256i * out_p_lo, __m256i * out_p_hi)
{
    const uint8_t * src_lo = fast_direct ? (tptr + (base0 - 4))
        : (use_tbuf ? (tptr + base0)
                    : (base0 < 4 ? (wrap + base0) : (tptr + (base0 - 4))));
    __m256i vwin_lo = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *) src_lo));
    __m256i vcw_lo = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_shuffle_epi8(vwin_lo, shuf0), rsh0),
        mask16);
    *out_p_lo = pair1_decode_cw8_i16(vcw_lo, vmult, vm0_abs, vm1_abs, c2048, c4096);

    __m256i vwin_hi;
    if (shared_win) {
        vwin_hi = vwin_lo;
    } else {
        const uint8_t * src_hi = fast_direct ? (tptr + (base1 - 4))
            : (use_tbuf ? (tptr + base1)
                        : (base1 < 4 ? (wrap + base1) : (tptr + (base1 - 4))));
        vwin_hi = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *) src_hi));
    }
    __m256i vcw_hi = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_shuffle_epi8(vwin_hi, shuf1), rsh1),
        mask16);
    *out_p_hi = pair1_decode_cw8_i16(vcw_hi, vmult, vm0_abs, vm1_abs, c2048, c4096);
}

__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void pair1_decode_rpair_split_regs(
    const uint8_t * tptr, const uint8_t * wrap, int use_tbuf, int fast_direct,
    uint16_t base0, uint16_t base1, int shared_win,
    __m256i shuf0, __m256i rsh0, __m256i shuf1, __m256i rsh1,
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    __m256i c2048, __m256i c4096, __m256i mask16,
    __m256i * out_s0_lo, __m256i * out_s1_lo,
    __m256i * out_s0_hi, __m256i * out_s1_hi)
{
    const uint8_t * src_lo = fast_direct ? (tptr + (base0 - 4))
        : (use_tbuf ? (tptr + base0)
                    : (base0 < 4 ? (wrap + base0) : (tptr + (base0 - 4))));
    __m256i vwin_lo = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *) src_lo));
    __m256i vcw_lo = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_shuffle_epi8(vwin_lo, shuf0), rsh0),
        mask16);
    pair1_decode_cw8_split_s01(vcw_lo, vmult, vm0_abs, vm1_abs, c2048, c4096,
                               out_s0_lo, out_s1_lo);

    __m256i vwin_hi;
    if (shared_win) {
        vwin_hi = vwin_lo;
    } else {
        const uint8_t * src_hi = fast_direct ? (tptr + (base1 - 4))
            : (use_tbuf ? (tptr + base1)
                        : (base1 < 4 ? (wrap + base1) : (tptr + (base1 - 4))));
        vwin_hi = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *) src_hi));
    }
    __m256i vcw_hi = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_shuffle_epi8(vwin_hi, shuf1), rsh1),
        mask16);
    pair1_decode_cw8_split_s01(vcw_hi, vmult, vm0_abs, vm1_abs, c2048, c4096,
                               out_s0_hi, out_s1_hi);
}

__attribute__((target("avx2,fma,f16c")))
static inline int64_t hsum_i64x4(__m256i a) {
    __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return _mm_extract_epi64(s2, 0) + _mm_extract_epi64(s2, 1);
}

// Thread-local scratch eliminating all malloc/free contention in STQ hot paths.
static _Thread_local float   * tls_stq_xh = NULL;
static _Thread_local size_t    tls_stq_xh_cap = 0;
static _Thread_local int16_t * tls_stq_xq = NULL;
static _Thread_local size_t    tls_stq_xq_cap = 0;
static _Thread_local double  * tls_stq_xsc = NULL;
static _Thread_local size_t    tls_stq_xsc_cap = 0;
static _Thread_local float   * tls_stq_g = NULL;
static _Thread_local size_t    tls_stq_g_cap = 0;
static _Thread_local float   * tls_stq_u = NULL;
static _Thread_local size_t    tls_stq_u_cap = 0;
static _Thread_local __m256i * tls_stq_a64 = NULL;
static _Thread_local size_t    tls_stq_a64_cap = 0;

static inline void * tls_ensure(void ** ptr, size_t * cap, size_t need_bytes) {
    if (*cap >= need_bytes) return *ptr;
    void * np = realloc(*ptr, need_bytes);
    if (!np) return NULL;
    *ptr = np;
    *cap = need_bytes;
    return np;
}

__attribute__((target("avx2,fma,f16c")))
void lk_stq_pair1_pre_quant(const uint8_t * suh_f16, const float * x,
                            int m, int k, int16_t * xq, double * xscale) {
    if (m <= 0 || (k & 127) != 0) return;
    pair1_init_pos_lut();
    float * xh = (float *) tls_ensure((void **) &tls_stq_xh, &tls_stq_xh_cap,
                                      (size_t) k * sizeof(float));
    if (!xh) return;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax_q = _mm256_set1_ps(8192.0f);
    const __m256 vmin_q = _mm256_set1_ps(-8192.0f);
    for (int t = 0; t < m; ++t) {
        const float * src = x + (size_t) t * k;
        __m256 vamax = _mm256_setzero_ps();
        for (int b0 = 0; b0 < k; b0 += 128) {
            for (int i = 0; i < 128; i += 8) {
                __m128i hh = _mm_loadu_si128((const __m128i *) (suh_f16 + 2 * (b0 + i)));
                __m256 sv = _mm256_cvtph_ps(hh);
                __m256 xv = _mm256_loadu_ps(src + b0 + i);
                _mm256_storeu_ps(xh + b0 + i, _mm256_mul_ps(xv, sv));
            }
            hadamard_128_block_avx2(xh + b0, NULL);
            for (int i = 0; i < 128; i += 8) {
                __m256 v = _mm256_loadu_ps(xh + b0 + i);
                vamax = _mm256_max_ps(vamax, _mm256_and_ps(v, abs_mask));
            }
        }
        __m128 lo = _mm256_castps256_ps128(vamax);
        __m128 hi = _mm256_extractf128_ps(vamax, 1);
        __m128 mx4 = _mm_max_ps(lo, hi);
        mx4 = _mm_max_ps(mx4, _mm_shuffle_ps(mx4, mx4, 0x4E));
        mx4 = _mm_max_ps(mx4, _mm_shuffle_ps(mx4, mx4, 0xB1));
        float amax = _mm_cvtss_f32(mx4);

        int16_t * qrow = xq + (size_t) t * k;
        if (amax == 0.0f) {
            xscale[t] = 0.0;
            memset(qrow, 0, (size_t) k * sizeof(int16_t));
        } else {
            const __m256 vinv = _mm256_set1_ps(8192.0f / amax);
            xscale[t] = (double) amax / (8192.0 * 4096.0);
            // Store each 16-element tile pre-permuted in PAIR1 column-pair order:
            // [0,1, 8,9, 2,3, 10,11, 4,5, 12,13, 6,7, 14,15] so matvec needs zero shuffles!
            const __m256i pair_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for (int i = 0; i < k; i += 16) {
                __m256 v0 = _mm256_min_ps(vmax_q, _mm256_max_ps(vmin_q, _mm256_mul_ps(_mm256_loadu_ps(xh + i), vinv)));
                __m256 v1 = _mm256_min_ps(vmax_q, _mm256_max_ps(vmin_q, _mm256_mul_ps(_mm256_loadu_ps(xh + i + 8), vinv)));
                __m256i qi0 = _mm256_cvtps_epi32(v0);
                __m256i qi1 = _mm256_cvtps_epi32(v1);
                __m256i q16 = _mm256_packs_epi32(qi0, qi1);
                q16 = _mm256_permute4x64_epi64(q16, 0xD8); // linear [0..15] as 16 x i16 (8 x i32 pairs)
                __m256i qp = _mm256_permutevar8x32_epi32(q16, pair_perm);
                _mm256_storeu_si256((__m256i *) (qrow + i), qp);
            }
        }
    }
}

__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void stq_widen_i32_to_i64(__m256i a32, __m256i * lo64, __m256i * hi64) {
    *lo64 = _mm256_add_epi64(*lo64, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(a32)));
    *hi64 = _mm256_add_epi64(*hi64, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(a32, 1)));
}

static inline void * tls_ensure_aligned32(void ** ptr, size_t * cap, size_t need_bytes) {
    if (*cap >= need_bytes) return *ptr;
    void * np = NULL;
#if defined(_POSIX_VERSION) || defined(__linux__) || defined(__APPLE__)
    if (posix_memalign(&np, 32, need_bytes) != 0) return NULL;
#else
    np = malloc(need_bytes);
    if (!np) return NULL;
#endif
    free(*ptr);
    *ptr = np;
    *cap = need_bytes;
    return np;
}

// Helper to build a 20-byte wrap buffer without calling libc memcpy.
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void stq_fill_wrap20(uint8_t * dst, const uint8_t * tptr, int nw) {
    uint32_t tail4;
    memcpy(&tail4, tptr + (size_t) (nw - 1) * 4, 4);
    memcpy(dst, &tail4, 4);
    _mm_storeu_si128((__m128i *) (dst + 4), _mm_loadu_si128((const __m128i *) tptr));
}

// Compact noinline L1D-resident K-strip micro-kernels for m==1:
// Zero cross-lane shuffles, unified rot == 3, 6-op half_signed_from_raw.
// Overflow safety: |xq| <= 8192, |w| <= 15464 => 4 products/lane/kt;
// 4 kt steps = 16 * 15464 * 8192 = 2,026,897,408 < INT32_MAX, so widen every 4 steps!
__attribute__((target("avx2,fma,f16c"), noinline))
static void stq_matvec_1tile_1rpair_kstrip(
    const uint8_t * trellis_tile, size_t step_kt,
    int nw, int kt_beg, int kt_end, int it, int r_lo,
    const lk_pair1_simd_grp_t * g2,
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    const int16_t * xq, const uint8_t * tbuf0,
    int64_t * io_sum0, int64_t * io_sum8)
{
    const uint16_t base0 = g2[0].base_b;
    const uint16_t base1 = g2[1].base_b;
    const int shared_win = g2[1].shared_win;
    const __m256i shuf0 = _mm256_loadu_si256((const __m256i *) g2[0].shuf);
    const __m256i rsh0  = _mm256_loadu_si256((const __m256i *) g2[0].rshift);
    const __m256i shuf1 = _mm256_loadu_si256((const __m256i *) g2[1].shuf);
    const __m256i rsh1  = _mm256_loadu_si256((const __m256i *) g2[1].rshift);

    const __m256i c2048  = _mm256_set1_epi16(2048);
    const __m256i c4096  = _mm256_set1_epi16(4096);
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);

    __m256i a64_r0 = _mm256_setzero_si256();
    __m256i a64_r8 = _mm256_setzero_si256();
    __m256i c = _mm256_setzero_si256();

    const int has_tail = (kt_end == it) && (it > 0);
    const int kt_main_end = has_tail ? (it - 1) : kt_end;
    const int all_direct = (base0 >= 4) && (base1 >= 4);
    const uint8_t * tptr = trellis_tile + (size_t) kt_beg * step_kt;
    if (all_direct) {
        int kt = kt_beg;
        for (; kt + 4 <= kt_main_end; kt += 4) {
            if (kt + 8 < kt_end) {
                _mm_prefetch((const char *) (tptr + (size_t) 8 * step_kt), _MM_HINT_T0);
            }
            const int16_t * xp = xq + (size_t) kt * 16;
            const uint8_t * tp = tptr;
            __m256i vx_a, vx_b, p_lo, p_hi;
            #define LK_STQ_1T_STEP() \
                vx_a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) xp)); \
                vx_b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (xp + 8))); \
                pair1_decode_rpair_regs(tp, NULL, 0, 1, base0, base1, shared_win, \
                                        shuf0, rsh0, shuf1, rsh1, \
                                        vmult, vm0_abs, vm1_abs, c2048, c4096, mask16, &p_lo, &p_hi); \
                c = _mm256_add_epi32(c, _mm256_madd_epi16(p_lo, vx_a)); \
                c = _mm256_add_epi32(c, _mm256_madd_epi16(p_hi, vx_b)); \
                tp += step_kt; xp += 16;
            LK_STQ_1T_STEP();
            LK_STQ_1T_STEP();
            LK_STQ_1T_STEP();
            LK_STQ_1T_STEP();
            #undef LK_STQ_1T_STEP
            stq_widen_i32_to_i64(c, &a64_r0, &a64_r8);
            c = _mm256_setzero_si256();
            tptr = tp;
        }
        for (; kt < kt_main_end; ++kt) {
            const __m256i vx_a = _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i *) (xq + (size_t) kt * 16)));
            const __m256i vx_b = _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i *) (xq + (size_t) kt * 16 + 8)));
            __m256i p_lo, p_hi;
            pair1_decode_rpair_regs(tptr, NULL, 0, 1, base0, base1, shared_win,
                                    shuf0, rsh0, shuf1, rsh1,
                                    vmult, vm0_abs, vm1_abs, c2048, c4096, mask16, &p_lo, &p_hi);
            c = _mm256_add_epi32(c, _mm256_madd_epi16(p_lo, vx_a));
            c = _mm256_add_epi32(c, _mm256_madd_epi16(p_hi, vx_b));
            tptr += step_kt;
        }
    } else {
        uint8_t wrap0[24] __attribute__((aligned(16)));
        for (int kt = kt_beg; kt < kt_main_end; ++kt) {
            const int step_cnt = kt - kt_beg;
            if ((step_cnt & 7) == 0 && kt + 8 < kt_end) {
                _mm_prefetch((const char *) (tptr + (size_t) 8 * step_kt), _MM_HINT_T0);
            }
            stq_fill_wrap20(wrap0, tptr, nw);
            const __m256i vx_a = _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i *) (xq + (size_t) kt * 16)));
            const __m256i vx_b = _mm256_broadcastsi128_si256(
                _mm_loadu_si128((const __m128i *) (xq + (size_t) kt * 16 + 8)));
            __m256i p_lo, p_hi;
            pair1_decode_rpair_regs(tptr, wrap0, 0, 0, base0, base1, shared_win,
                                    shuf0, rsh0, shuf1, rsh1,
                                    vmult, vm0_abs, vm1_abs, c2048, c4096, mask16, &p_lo, &p_hi);
            c = _mm256_add_epi32(c, _mm256_madd_epi16(p_lo, vx_a));
            c = _mm256_add_epi32(c, _mm256_madd_epi16(p_hi, vx_b));
            tptr += step_kt;
            if ((step_cnt & 3) == 3) {
                stq_widen_i32_to_i64(c, &a64_r0, &a64_r8);
                c = _mm256_setzero_si256();
            }
        }
    }
    if (has_tail) {
        const __m256i vx_a = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *) (xq + (size_t) (it - 1) * 16)));
        const __m256i vx_b = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *) (xq + (size_t) (it - 1) * 16 + 8)));
        __m256i p_lo, p_hi;
        pair1_decode_rpair_regs(tbuf0, NULL, 1, 0, base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16, &p_lo, &p_hi);
        c = _mm256_add_epi32(c, _mm256_madd_epi16(p_lo, vx_a));
        c = _mm256_add_epi32(c, _mm256_madd_epi16(p_hi, vx_b));
    }
    stq_widen_i32_to_i64(c, &a64_r0, &a64_r8);
    (void) r_lo;
    *io_sum0 += hsum_i64x4(a64_r0);
    *io_sum8 += hsum_i64x4(a64_r8);
}

// L1D-blocked multi-band split-half micro-kernel for m==1: processes `n_pair_bands` (1..=4,
// i.e., 32..=128 output rows) with outer `kt0 += 8` (128 input cols) so trellis_pair (~4-8 KiB)
// is streamed from L2/DRAM once instead of 8x and pre-shuffled activations are shared across bands.
// Overflow safety: |xq| <= 8192, each quarter accumulates 4 kt steps (<= 16 * 15464 * 8192 < INT32_MAX).
__attribute__((target("avx2,fma,f16c"), noinline))
static void stq_matvec_m1_pairbands(
    const uint8_t * trellis, int nt_pair0, int n_pair_bands,
    size_t step_kt, size_t tile_stride, int nw, int it,
    const lk_pair1_simd_grp_t (*simd)[2],
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    const int16_t * xq, double sc, float * dst)
{
    const __m256i c2048  = _mm256_set1_epi16(2048);
    const __m256i c4096  = _mm256_set1_epi16(4096);
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);

    __m256i a64[4][2][16] __attribute__((aligned(32)));
    memset(a64, 0, (size_t) n_pair_bands * 2 * 16 * sizeof(__m256i));

    uint8_t tbuf0[160] __attribute__((aligned(32)));
    uint8_t tbuf1[160] __attribute__((aligned(32)));
    memset(tbuf0 + 4 + (size_t) nw * 4, 0, 16);
    memset(tbuf1 + 4 + (size_t) nw * 4, 0, 16);

    int any_wrap = 0;
    for (int r = 0; r < 8; ++r) {
        if (simd[r][0].base_b < 4 || simd[r][1].base_b < 4) {
            any_wrap = 1;
            break;
        }
    }
    uint8_t wrap0_blk[8][24] __attribute__((aligned(16)));
    uint8_t wrap1_blk[8][24] __attribute__((aligned(16)));

    for (int kt0 = 0; kt0 < it; kt0 += 8) {
        __m256i vx_a0[8], vx_a1[8], vx_b0[8], vx_b1[8];
        for (int ki = 0; ki < 8; ++ki) {
            const int16_t * xp = xq + (size_t) (kt0 + ki) * 16;
            __m256i va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) xp));
            __m256i vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (xp + 8)));
            vx_a0[ki] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(va, 0xA0), 0xA0);
            vx_a1[ki] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(va, 0xF5), 0xF5);
            vx_b0[ki] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(vb, 0xA0), 0xA0);
            vx_b1[ki] = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(vb, 0xF5), 0xF5);
        }
        const int is_last_blk = (kt0 + 8 == it);
        for (int bp = 0; bp < n_pair_bands; ++bp) {
            const uint8_t * blk_pair =
                trellis + ((size_t) (nt_pair0 + bp) * (size_t) it + (size_t) kt0) * step_kt;
            if (!is_last_blk) {
                const uint8_t * pf = blk_pair + (size_t) 8 * step_kt;
                _mm_prefetch((const char *) pf, _MM_HINT_T0);
                _mm_prefetch((const char *) (pf + 64), _MM_HINT_T0);
            }
            if (any_wrap) {
                const int w_end = is_last_blk ? 7 : 8;
                for (int ki = 0; ki < w_end; ++ki) {
                    const uint8_t * tp = blk_pair + (size_t) ki * step_kt;
                    stq_fill_wrap20(wrap0_blk[ki], tp, nw);
                    stq_fill_wrap20(wrap1_blk[ki], tp + tile_stride, nw);
                }
            }
            if (is_last_blk) {
                const uint8_t * tlast0 = blk_pair + (size_t) 7 * step_kt;
                const uint8_t * tlast1 = tlast0 + tile_stride;
                memcpy(tbuf0, tlast0 + (size_t) (nw - 1) * 4, 4);
                memcpy(tbuf0 + 4, tlast0, (size_t) nw * 4);
                memcpy(tbuf1, tlast1 + (size_t) (nw - 1) * 4, 4);
                memcpy(tbuf1 + 4, tlast1, (size_t) nw * 4);
            }
            for (int r_lo = 0; r_lo < 8; ++r_lo) {
                const lk_pair1_simd_grp_t * g2 = simd[r_lo];
                const uint16_t base0 = g2[0].base_b;
                const uint16_t base1 = g2[1].base_b;
                const int shared_win = g2[1].shared_win;
                const __m256i shuf0 = _mm256_loadu_si256((const __m256i *) g2[0].shuf);
                const __m256i rsh0  = _mm256_loadu_si256((const __m256i *) g2[0].rshift);
                const __m256i shuf1 = _mm256_loadu_si256((const __m256i *) g2[1].shuf);
                const __m256i rsh1  = _mm256_loadu_si256((const __m256i *) g2[1].rshift);
                const int all_direct = (base0 >= 4) && (base1 >= 4);

                for (int q = 0; q < 2; ++q) {
                    __m256i c0 = _mm256_setzero_si256();
                    __m256i c1 = _mm256_setzero_si256();
                    const int k_beg = q * 4;
                    const int k_end = k_beg + 4;
                    if (all_direct && !is_last_blk) {
                        for (int ki = k_beg; ki < k_end; ++ki) {
                            const uint8_t * tp = blk_pair + (size_t) ki * step_kt;
                            __m256i s0l, s1l, s0h, s1h;
                            pair1_decode_rpair_split_regs(
                                tp, NULL, 0, 1, base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16,
                                &s0l, &s1l, &s0h, &s1h);
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0l, vx_a0[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s1l, vx_a1[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0h, vx_b0[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s1h, vx_b1[ki]));
                            pair1_decode_rpair_split_regs(
                                tp + tile_stride, NULL, 0, 1, base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16,
                                &s0l, &s1l, &s0h, &s1h);
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s0l, vx_a0[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s1l, vx_a1[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s0h, vx_b0[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s1h, vx_b1[ki]));
                        }
                    } else {
                        for (int ki = k_beg; ki < k_end; ++ki) {
                            const int use_tb = is_last_blk && (ki == 7);
                            const uint8_t * tp = blk_pair + (size_t) ki * step_kt;
                            const uint8_t * src0 = use_tb ? tbuf0 : tp;
                            const uint8_t * src1 = use_tb ? tbuf1 : (tp + tile_stride);
                            const uint8_t * w0 = use_tb ? NULL : wrap0_blk[ki];
                            const uint8_t * w1 = use_tb ? NULL : wrap1_blk[ki];
                            const int fd = all_direct && !use_tb;
                            __m256i s0l, s1l, s0h, s1h;
                            pair1_decode_rpair_split_regs(
                                src0, w0, use_tb, fd, base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16,
                                &s0l, &s1l, &s0h, &s1h);
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0l, vx_a0[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s1l, vx_a1[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0h, vx_b0[ki]));
                            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s1h, vx_b1[ki]));
                            pair1_decode_rpair_split_regs(
                                src1, w1, use_tb, fd, base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16,
                                &s0l, &s1l, &s0h, &s1h);
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s0l, vx_a0[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s1l, vx_a1[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s0h, vx_b0[ki]));
                            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s1h, vx_b1[ki]));
                        }
                    }
                    stq_widen_i32_to_i64(c0, &a64[bp][0][r_lo], &a64[bp][0][r_lo + 8]);
                    stq_widen_i32_to_i64(c1, &a64[bp][1][r_lo], &a64[bp][1][r_lo + 8]);
                }
            }
        }
    }
    for (int bp = 0; bp < n_pair_bands; ++bp) {
        float * d = dst + (size_t) bp * 32;
        for (int r = 0; r < 16; ++r) {
            d[r]      = (float) ((double) hsum_i64x4(a64[bp][0][r]) * sc);
            d[r + 16] = (float) ((double) hsum_i64x4(a64[bp][1][r]) * sc);
        }
    }
}

// Step A for m >= 2: decode kb <= 8 weight vector pairs for one r_lo into L1D once
// (0 live accumulators -> 0 YMM spills), reused across ALL m tokens in Step B.
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void stq_decode_1rpair_kblk(
    const uint8_t * const * p_blk, const uint8_t (*wrap_blk)[24],
    const uint8_t * use_tb_blk, int kb, int r_lo,
    const lk_pair1_simd_grp_t (*simd)[2],
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    __m256i * p_lo_blk, __m256i * p_hi_blk)
{
    const lk_pair1_simd_grp_t * g2 = simd[r_lo];
    const uint16_t base0 = g2[0].base_b;
    const uint16_t base1 = g2[1].base_b;
    const int shared_win = g2[1].shared_win;
    const __m256i shuf0 = _mm256_loadu_si256((const __m256i *) g2[0].shuf);
    const __m256i rsh0  = _mm256_loadu_si256((const __m256i *) g2[0].rshift);
    const __m256i shuf1 = _mm256_loadu_si256((const __m256i *) g2[1].shuf);
    const __m256i rsh1  = _mm256_loadu_si256((const __m256i *) g2[1].rshift);
    const __m256i c2048  = _mm256_set1_epi16(2048);
    const __m256i c4096  = _mm256_set1_epi16(4096);
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);

    for (int ki = 0; ki < kb; ++ki) {
        const int use_tb = use_tb_blk[ki];
        const int fast_dir = (base0 >= 4 && base1 >= 4) && !use_tb;
        pair1_decode_rpair_regs(p_blk[ki], wrap_blk[ki], use_tb, fast_dir,
                                base0, base1, shared_win,
                                shuf0, rsh0, shuf1, rsh1,
                                vmult, vm0_abs, vm1_abs, c2048, c4096, mask16,
                                &p_lo_blk[ki], &p_hi_blk[ki]);
    }
}

// Step B for m >= 2: pure L1D vpmaddwd dot product over ALL m tokens in groups of 4.
// Accumulates in 4-step quarters (max 16 products/lane <= 2.027e9 < INT32_MAX) into single a64[t*16+r].
__attribute__((target("avx2,fma,f16c"), noinline))
static void stq_dot_1rpair_all_m_kblk(
    const __m256i * p_lo_blk, const __m256i * p_hi_blk,
    int kb, int r_lo, int m,
    const int16_t * xq, int k, int kt0,
    __m256i * a64)
{
    const size_t x_col0 = (size_t) kt0 * 16;
    for (int k_sub = 0; k_sub < kb; k_sub += 4) {
        const int k_end = (k_sub + 4 < kb) ? (k_sub + 4) : kb;
        int t0 = 0;
        for (; t0 + 4 <= m; t0 += 4) {
            const int16_t * x0 = xq + (size_t) (t0 + 0) * k + x_col0;
            const int16_t * x1 = xq + (size_t) (t0 + 1) * k + x_col0;
            const int16_t * x2 = xq + (size_t) (t0 + 2) * k + x_col0;
            const int16_t * x3 = xq + (size_t) (t0 + 3) * k + x_col0;
            __m256i c0 = _mm256_setzero_si256();
            __m256i c1 = _mm256_setzero_si256();
            __m256i c2 = _mm256_setzero_si256();
            __m256i c3 = _mm256_setzero_si256();
            for (int ki = k_sub; ki < k_end; ++ki) {
                const __m256i pl = p_lo_blk[ki];
                const __m256i ph = p_hi_blk[ki];
                const size_t off = (size_t) ki * 16;
                __m256i va, vb;
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off + 8)));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(pl, va));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(ph, vb));
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x1 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x1 + off + 8)));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(pl, va));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(ph, vb));
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x2 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x2 + off + 8)));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(pl, va));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(ph, vb));
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x3 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x3 + off + 8)));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(pl, va));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(ph, vb));
            }
            stq_widen_i32_to_i64(c0, &a64[(size_t) (t0 + 0) * 16 + r_lo], &a64[(size_t) (t0 + 0) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c1, &a64[(size_t) (t0 + 1) * 16 + r_lo], &a64[(size_t) (t0 + 1) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c2, &a64[(size_t) (t0 + 2) * 16 + r_lo], &a64[(size_t) (t0 + 2) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c3, &a64[(size_t) (t0 + 3) * 16 + r_lo], &a64[(size_t) (t0 + 3) * 16 + r_lo + 8]);
        }
        if (t0 < m) {
            const int mc = m - t0;
            const int16_t * xt = xq + (size_t) t0 * k + x_col0;
            __m256i c0 = _mm256_setzero_si256();
            __m256i c1 = _mm256_setzero_si256();
            __m256i c2 = _mm256_setzero_si256();
            for (int ki = k_sub; ki < k_end; ++ki) {
                const __m256i pl = p_lo_blk[ki];
                const __m256i ph = p_hi_blk[ki];
                const size_t off = (size_t) ki * 16;
                __m256i va, vb;
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (xt + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (xt + off + 8)));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(pl, va));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(ph, vb));
                if (mc > 1) {
                    const int16_t * x1 = xt + (size_t) k + off;
                    va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x1));
                    vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x1 + 8)));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(pl, va));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(ph, vb));
                }
                if (mc > 2) {
                    const int16_t * x2 = xt + (size_t) 2 * k + off;
                    va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x2));
                    vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x2 + 8)));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(pl, va));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(ph, vb));
                }
            }
            stq_widen_i32_to_i64(c0, &a64[(size_t) (t0 + 0) * 16 + r_lo], &a64[(size_t) (t0 + 0) * 16 + r_lo + 8]);
            if (mc > 1) {
                stq_widen_i32_to_i64(c1, &a64[(size_t) (t0 + 1) * 16 + r_lo], &a64[(size_t) (t0 + 1) * 16 + r_lo + 8]);
            }
            if (mc > 2) {
                stq_widen_i32_to_i64(c2, &a64[(size_t) (t0 + 2) * 16 + r_lo], &a64[(size_t) (t0 + 2) * 16 + r_lo + 8]);
            }
        }
    }
}

// Step B (2-tile pair-major) for m >= 2: loads activation pair (va, vb) ONCE per (kt, t)
// and multiplies against BOTH interleaved tiles (nt, nt + 1) in spill-free YMM accumulators.
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void stq_dot_2tile_1rpair_all_m_kblk(
    const __m256i * p0_lo_blk, const __m256i * p0_hi_blk,
    const __m256i * p1_lo_blk, const __m256i * p1_hi_blk,
    int kb, int r_lo, int m,
    const int16_t * xq, int k, int kt0,
    __m256i * a64_0, __m256i * a64_1)
{
    const size_t x_col0 = (size_t) kt0 * 16;
    for (int k_sub = 0; k_sub < kb; k_sub += 4) {
        const int k_end = (k_sub + 4 < kb) ? (k_sub + 4) : kb;
        int t0 = 0;
        for (; t0 + 2 <= m; t0 += 2) {
            const int16_t * x0 = xq + (size_t) (t0 + 0) * k + x_col0;
            const int16_t * x1 = xq + (size_t) (t0 + 1) * k + x_col0;
            __m256i c0_0 = _mm256_setzero_si256();
            __m256i c1_0 = _mm256_setzero_si256();
            __m256i c0_1 = _mm256_setzero_si256();
            __m256i c1_1 = _mm256_setzero_si256();
            for (int ki = k_sub; ki < k_end; ++ki) {
                const __m256i p0l = p0_lo_blk[ki];
                const __m256i p0h = p0_hi_blk[ki];
                const __m256i p1l = p1_lo_blk[ki];
                const __m256i p1h = p1_hi_blk[ki];
                const size_t off = (size_t) ki * 16;
                __m256i va, vb;
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off + 8)));
                c0_0 = _mm256_add_epi32(c0_0, _mm256_madd_epi16(p0l, va));
                c0_0 = _mm256_add_epi32(c0_0, _mm256_madd_epi16(p0h, vb));
                c1_0 = _mm256_add_epi32(c1_0, _mm256_madd_epi16(p1l, va));
                c1_0 = _mm256_add_epi32(c1_0, _mm256_madd_epi16(p1h, vb));
                va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x1 + off)));
                vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x1 + off + 8)));
                c0_1 = _mm256_add_epi32(c0_1, _mm256_madd_epi16(p0l, va));
                c0_1 = _mm256_add_epi32(c0_1, _mm256_madd_epi16(p0h, vb));
                c1_1 = _mm256_add_epi32(c1_1, _mm256_madd_epi16(p1l, va));
                c1_1 = _mm256_add_epi32(c1_1, _mm256_madd_epi16(p1h, vb));
            }
            stq_widen_i32_to_i64(c0_0, &a64_0[(size_t) (t0 + 0) * 16 + r_lo], &a64_0[(size_t) (t0 + 0) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c1_0, &a64_1[(size_t) (t0 + 0) * 16 + r_lo], &a64_1[(size_t) (t0 + 0) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c0_1, &a64_0[(size_t) (t0 + 1) * 16 + r_lo], &a64_0[(size_t) (t0 + 1) * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c1_1, &a64_1[(size_t) (t0 + 1) * 16 + r_lo], &a64_1[(size_t) (t0 + 1) * 16 + r_lo + 8]);
        }
        if (t0 < m) {
            const int16_t * x0 = xq + (size_t) t0 * k + x_col0;
            __m256i c0_0 = _mm256_setzero_si256();
            __m256i c1_0 = _mm256_setzero_si256();
            for (int ki = k_sub; ki < k_end; ++ki) {
                const size_t off = (size_t) ki * 16;
                __m256i va = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off)));
                __m256i vb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (x0 + off + 8)));
                c0_0 = _mm256_add_epi32(c0_0, _mm256_madd_epi16(p0_lo_blk[ki], va));
                c0_0 = _mm256_add_epi32(c0_0, _mm256_madd_epi16(p0_hi_blk[ki], vb));
                c1_0 = _mm256_add_epi32(c1_0, _mm256_madd_epi16(p1_lo_blk[ki], va));
                c1_0 = _mm256_add_epi32(c1_0, _mm256_madd_epi16(p1_hi_blk[ki], vb));
            }
            stq_widen_i32_to_i64(c0_0, &a64_0[(size_t) t0 * 16 + r_lo], &a64_0[(size_t) t0 * 16 + r_lo + 8]);
            stq_widen_i32_to_i64(c1_0, &a64_1[(size_t) t0 * 16 + r_lo], &a64_1[(size_t) t0 * 16 + r_lo + 8]);
        }
    }
}

// Single noinline 2-tile driver for m >= 2 (16 YMM stack ops, skips wrap copies when any_wrap == 0).
__attribute__((target("avx2,fma,f16c"), noinline))
static void stq_matvec_mN_2tile(
    const uint8_t * trellis_pair, size_t step_kt, size_t tile_stride,
    int nw, int it, int m, int k,
    const lk_pair1_simd_grp_t (*simd)[2],
    __m256i vmult, __m256i vm0_abs, __m256i vm1_abs,
    const int16_t * xq, const double * xscale,
    __m256i * a64, uint8_t * tbuf, uint8_t * tbuf1,
    float * out_acc, int out_stride, size_t col_off)
{
    int any_wrap = 0;
    for (int r = 0; r < 8; ++r) {
        if (simd[r][0].base_b < 4 || simd[r][1].base_b < 4) {
            any_wrap = 1;
            break;
        }
    }
    const uint8_t * p0_blk[8];
    const uint8_t * p1_blk[8];
    uint8_t wrap0_blk[8][24] __attribute__((aligned(16)));
    uint8_t wrap1_blk[8][24] __attribute__((aligned(16)));
    uint8_t use_tb_blk[8];
    __m256i p0_lo_blk[8] __attribute__((aligned(32)));
    __m256i p0_hi_blk[8] __attribute__((aligned(32)));
    __m256i p1_lo_blk[8] __attribute__((aligned(32)));
    __m256i p1_hi_blk[8] __attribute__((aligned(32)));
    __m256i * a64_0 = a64;
    __m256i * a64_1 = a64 + (size_t) m * 16;
    memset(a64, 0, 2 * (size_t) m * 16 * sizeof(__m256i));
    for (int kt0 = 0; kt0 < it; kt0 += 8) {
        const int kb = (it - kt0 < 8) ? (it - kt0) : 8;
        if (kt0 + 8 < it) {
            const uint8_t * pf = trellis_pair + (size_t) (kt0 + 8) * step_kt;
            _mm_prefetch((const char *) pf, _MM_HINT_T0);
            _mm_prefetch((const char *) (pf + 64), _MM_HINT_T0);
            if (step_kt > 128) _mm_prefetch((const char *) (pf + 128), _MM_HINT_T0);
        }
        for (int ki = 0; ki < kb; ++ki) {
            const int kt = kt0 + ki;
            const uint8_t * tp0 = trellis_pair + (size_t) kt * step_kt;
            const uint8_t * tp1 = tp0 + tile_stride;
            const int use_tb = (kt + 1 == it);
            use_tb_blk[ki] = (uint8_t) use_tb;
            if (!use_tb) {
                if (any_wrap) {
                    stq_fill_wrap20(wrap0_blk[ki], tp0, nw);
                    stq_fill_wrap20(wrap1_blk[ki], tp1, nw);
                }
                p0_blk[ki] = tp0;
                p1_blk[ki] = tp1;
            } else {
                memcpy(tbuf, tp0 + (size_t) (nw - 1) * 4, 4);
                memcpy(tbuf + 4, tp0, (size_t) nw * 4);
                memcpy(tbuf1, tp1 + (size_t) (nw - 1) * 4, 4);
                memcpy(tbuf1 + 4, tp1, (size_t) nw * 4);
                p0_blk[ki] = tbuf;
                p1_blk[ki] = tbuf1;
            }
        }
        for (int r_lo = 0; r_lo < 8; ++r_lo) {
            stq_decode_1rpair_kblk(p0_blk, wrap0_blk, use_tb_blk, kb, r_lo,
                                   simd, vmult, vm0_abs, vm1_abs, p0_lo_blk, p0_hi_blk);
            stq_decode_1rpair_kblk(p1_blk, wrap1_blk, use_tb_blk, kb, r_lo,
                                   simd, vmult, vm0_abs, vm1_abs, p1_lo_blk, p1_hi_blk);
            asm volatile("" ::: "memory");
            stq_dot_2tile_1rpair_all_m_kblk(p0_lo_blk, p0_hi_blk,
                                            p1_lo_blk, p1_hi_blk,
                                            kb, r_lo, m, xq, k, kt0, a64_0, a64_1);
        }
    }
    for (int ti = 0; ti < m; ++ti) {
        const double sc = xscale[ti];
        float * dst0 = out_acc + (size_t) ti * (size_t) out_stride + col_off;
        const __m256i * row0 = a64_0 + (size_t) ti * 16;
        const __m256i * row1 = a64_1 + (size_t) ti * 16;
        for (int r = 0; r < 16; ++r) {
            dst0[r]      = (float) ((double) hsum_i64x4(row0[r]) * sc);
            dst0[r + 16] = (float) ((double) hsum_i64x4(row1[r]) * sc);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static void stq_pair1_matvec_rows_impl(const uint8_t * trellis, int rate_idx,
                                       const int16_t * xq, const double * xscale,
                                       int m, int k, int n,
                                       int nt_start, int nt_end,
                                       float * out_acc, int out_stride, int nt_out_base) {
    if (rate_idx < 0 || rate_idx >= 21 || m <= 0 || (k & 127) != 0 || (n & 127) != 0) return;
    pair1_init_pos_lut();
    const lk_pair1_params_t p = lk_pair1_table[rate_idx];
    const lk_pair1_simd_grp_t (*simd)[2] = g_pair1_simd[rate_idx];
    const int rate_n = 24 + 2 * rate_idx;
    const int nw = rate_n / 2;
    const int it = k / 16;
    const int ot = n / 16;
    if (nt_start < 0) nt_start = 0;
    if (nt_end > ot) nt_end = ot;

    const uint32_t m1_sw = (p.rot == 19u) ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    const __m256i vmult   = _mm256_set1_epi32((int) p.mult);
    const __m256i vm0_abs = _mm256_set1_epi32((int) (p.mask0 & 0x0FFF0FFFu));
    const __m256i vm1_abs = _mm256_set1_epi32((int) (m1_sw & 0x0FFF0FFFu));

    uint8_t tbuf[160] __attribute__((aligned(32)));
    uint8_t tbuf1[160] __attribute__((aligned(32)));
    memset(tbuf + 4 + nw * 4, 0, 16);
    memset(tbuf1 + 4 + nw * 4, 0, 16);
    const uint8_t * p0_blk[8];
    uint8_t wrap0_blk[8][24] __attribute__((aligned(16)));
    uint8_t use_tb_blk[8];
    const size_t step_kt = (size_t) (4 * rate_n);
    const size_t tile_stride = (size_t) (2 * rate_n);

    __m256i a64_stack[2 * 8 * 16] __attribute__((aligned(32)));
    __m256i * a64 = a64_stack;
    if (m > 8) {
        size_t need_vecs = 2 * (size_t) m * 16;
        __m256i * buf = (__m256i *) tls_ensure_aligned32(
            (void **) &tls_stq_a64, &tls_stq_a64_cap, need_vecs * sizeof(__m256i));
        if (!buf) return;
        a64 = buf;
    }

    for (int nt = nt_start; nt < nt_end; ) {
        if (m == 1 && (nt & 1) == 0 && nt + 1 < nt_end && (it & 7) == 0) {
            const int rem_pairs = (nt_end - nt) / 2;
            const int nb = rem_pairs > 4 ? 4 : rem_pairs;
            const size_t col_off = (size_t) (nt - nt_out_base) * 16;
            stq_matvec_m1_pairbands(trellis, nt / 2, nb, step_kt, tile_stride,
                                    nw, it, simd, vmult, vm0_abs, vm1_abs,
                                    xq, xscale[0], out_acc + col_off);
            nt += 2 * nb;
            continue;
        } else if (m >= 2 && (nt & 1) == 0 && nt + 1 < nt_end) {
            const size_t pair_base = (size_t) (nt / 2) * (size_t) it * step_kt;
            const size_t col_off = (size_t) (nt - nt_out_base) * 16;
            const uint8_t * trellis_pair = trellis + pair_base;
            stq_matvec_mN_2tile(trellis_pair, step_kt, tile_stride, nw, it, m, k,
                                simd, vmult, vm0_abs, vm1_abs, xq, xscale,
                                a64, tbuf, tbuf1, out_acc, out_stride, col_off);
            nt += 2;
            continue;
        }
        const size_t base_nt = (size_t) (nt / 2) * (size_t) it * step_kt
                             + (size_t) (nt & 1) * tile_stride;
        const size_t col_off = (size_t) (nt - nt_out_base) * 16;
        if (m == 1) {
            const uint8_t * trellis_tile = trellis + base_nt;
            if (it > 0) {
                const uint8_t * tlast0 = trellis_tile + (size_t) (it - 1) * step_kt;
                memcpy(tbuf, tlast0 + (size_t) (nw - 1) * 4, 4);
                memcpy(tbuf + 4, tlast0, (size_t) nw * 4);
            }
            const double sc = xscale[0];
            float * dst = out_acc + col_off;
            int64_t sum16[16] = {0};
            for (int r_lo = 0; r_lo < 8; ++r_lo) {
                stq_matvec_1tile_1rpair_kstrip(trellis_tile, step_kt,
                                               nw, 0, it, it, r_lo, simd[r_lo],
                                               vmult, vm0_abs, vm1_abs,
                                               xq, tbuf, &sum16[r_lo], &sum16[r_lo + 8]);
            }
            for (int r = 0; r < 16; ++r) {
                dst[r] = (float) ((double) sum16[r] * sc);
            }
        } else {
            __m256i p_lo_blk[8] __attribute__((aligned(32)));
            __m256i p_hi_blk[8] __attribute__((aligned(32)));
            memset(a64, 0, (size_t) m * 16 * sizeof(__m256i));
            for (int kt0 = 0; kt0 < it; kt0 += 8) {
                const int kb = (it - kt0 < 8) ? (it - kt0) : 8;
                if (kt0 + 8 < it) {
                    const uint8_t * pf = trellis + base_nt + (size_t) (kt0 + 8) * step_kt;
                    _mm_prefetch((const char *) pf, _MM_HINT_T0);
                    _mm_prefetch((const char *) (pf + 64), _MM_HINT_T0);
                }
                for (int ki = 0; ki < kb; ++ki) {
                    const int kt = kt0 + ki;
                    const uint8_t * tptr = trellis + base_nt + (size_t) kt * step_kt;
                    const int use_tb = (kt + 1 == it);
                    use_tb_blk[ki] = (uint8_t) use_tb;
                    if (!use_tb) {
                        stq_fill_wrap20(wrap0_blk[ki], tptr, nw);
                        p0_blk[ki] = tptr;
                    } else {
                        memcpy(tbuf, tptr + (size_t) (nw - 1) * 4, 4);
                        memcpy(tbuf + 4, tptr, (size_t) nw * 4);
                        p0_blk[ki] = tbuf;
                    }
                }
                for (int r_lo = 0; r_lo < 8; ++r_lo) {
                    stq_decode_1rpair_kblk(p0_blk, wrap0_blk, use_tb_blk, kb, r_lo,
                                           simd, vmult, vm0_abs, vm1_abs, p_lo_blk, p_hi_blk);
                    stq_dot_1rpair_all_m_kblk(p_lo_blk, p_hi_blk, kb, r_lo, m,
                                              xq, k, kt0, a64);
                }
            }
            for (int ti = 0; ti < m; ++ti) {
                const double sc = xscale[ti];
                float * dst = out_acc + (size_t) ti * (size_t) out_stride + col_off;
                const __m256i * row = a64 + (size_t) ti * 16;
                for (int r = 0; r < 16; ++r) {
                    dst[r] = (float) ((double) hsum_i64x4(row[r]) * sc);
                }
            }
        }
        ++nt;
    }
}

__attribute__((target("avx2,fma,f16c")))
void lk_stq_pair1_matvec_rows(const uint8_t * trellis, int rate_idx,
                              const int16_t * xq, const double * xscale,
                              int m, int k, int n,
                              int nt_start, int nt_end, float * out_acc) {
    stq_pair1_matvec_rows_impl(trellis, rate_idx, xq, xscale, m, k, n,
                               nt_start, nt_end, out_acc, n, 0);
}

__attribute__((target("avx2,fma,f16c")))
void lk_stq_pair1_matvec_rows_tile(const uint8_t * trellis, int rate_idx,
                                   const int16_t * xq, const double * xscale,
                                   int m, int k, int n,
                                   int nt_start, int nt_end,
                                   float * out_acc, int out_stride, int nt_out_base) {
    stq_pair1_matvec_rows_impl(trellis, rate_idx, xq, xscale, m, k, n,
                               nt_start, nt_end, out_acc, out_stride, nt_out_base);
}

__attribute__((target("avx2,fma,f16c")))
void lk_stq_pair1_post(const uint8_t * svh_f16, float * out, int m, int n) {
    if (m <= 0 || (n & 127) != 0) return;
    float sc_blk[128];
    for (int t = 0; t < m; ++t) {
        float * dst = out + (size_t) t * n;
        for (int b0 = 0; b0 < n; b0 += 128) {
            for (int i = 0; i < 128; i += 8) {
                __m128i hh = _mm_loadu_si128((const __m128i *) (svh_f16 + 2 * (b0 + i)));
                _mm256_storeu_ps(sc_blk + i, _mm256_cvtph_ps(hh));
            }
            hadamard_128_block_avx2(dst + b0, sc_blk);
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
void lk_stq_pair1_post_swiglu_pre_quant(const uint8_t * svh_g, const uint8_t * svh_u,
                                        const uint8_t * suh_d, float * g_row, float * u_row,
                                        int n, float limit, int16_t * xq_d, double * xsc_d) {
    if (n <= 0 || (n & 127) != 0) return;
    pair1_init_pos_lut();
    float * xh = (float *) tls_ensure((void **) &tls_stq_xh, &tls_stq_xh_cap,
                                      (size_t) n * sizeof(float));
    if (!xh) return;
    float sc_g[128], sc_u[128];
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax_q = _mm256_set1_ps(8192.0f);
    const __m256 vmin_q = _mm256_set1_ps(-8192.0f);
    __m256 vamax = _mm256_setzero_ps();
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int i = 0; i < 128; i += 8) {
            _mm256_storeu_ps(sc_g + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (svh_g + 2 * (b0 + i)))));
            _mm256_storeu_ps(sc_u + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (svh_u + 2 * (b0 + i)))));
        }
        hadamard_128_block_avx2(g_row + b0, sc_g);
        hadamard_128_block_avx2(u_row + b0, sc_u);
        for (int i = 0; i < 128; i += 8) {
            __m256 gv = _mm256_loadu_ps(g_row + b0 + i);
            __m256 uv = _mm256_loadu_ps(u_row + b0 + i);
            __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (suh_d + 2 * (b0 + i))));
            _mm256_storeu_ps(xh + b0 + i, _mm256_mul_ps(swiglu_clamped_avx2(gv, uv, limit), sv));
        }
        hadamard_128_block_avx2(xh + b0, NULL);
        for (int i = 0; i < 128; i += 8) {
            vamax = _mm256_max_ps(vamax, _mm256_and_ps(_mm256_loadu_ps(xh + b0 + i), abs_mask));
        }
    }
    __m128 lo = _mm256_castps256_ps128(vamax);
    __m128 hi = _mm256_extractf128_ps(vamax, 1);
    __m128 mx4 = _mm_max_ps(lo, hi);
    mx4 = _mm_max_ps(mx4, _mm_shuffle_ps(mx4, mx4, 0x4E));
    mx4 = _mm_max_ps(mx4, _mm_shuffle_ps(mx4, mx4, 0xB1));
    float amax = _mm_cvtss_f32(mx4);
    if (amax == 0.0f) {
        *xsc_d = 0.0;
        memset(xq_d, 0, (size_t) n * sizeof(int16_t));
    } else {
        const __m256 vinv = _mm256_set1_ps(8192.0f / amax);
        *xsc_d = (double) amax / (8192.0 * 4096.0);
        const __m256i pair_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int i = 0; i < n; i += 16) {
            __m256 v0 = _mm256_min_ps(vmax_q, _mm256_max_ps(vmin_q, _mm256_mul_ps(_mm256_loadu_ps(xh + i), vinv)));
            __m256 v1 = _mm256_min_ps(vmax_q, _mm256_max_ps(vmin_q, _mm256_mul_ps(_mm256_loadu_ps(xh + i + 8), vinv)));
            __m256i q16 = _mm256_packs_epi32(_mm256_cvtps_epi32(v0), _mm256_cvtps_epi32(v1));
            q16 = _mm256_permute4x64_epi64(q16, 0xD8);
            _mm256_storeu_si256((__m256i *) (xq_d + i), _mm256_permutevar8x32_epi32(q16, pair_perm));
        }
    }
}

__attribute__((target("avx2,fma")))
void lk_stq_pair1_matvec(const uint8_t * trellis, int rate_idx,
                         const uint8_t * suh_f16, const uint8_t * svh_f16,
                         const float * x, int m, int k, int n, float * out) {
    if (rate_idx < 0 || rate_idx >= 21 || m <= 0 || (k & 127) != 0 || (n & 127) != 0) {
        return;
    }
    int16_t * xq = (int16_t *) tls_ensure((void **) &tls_stq_xq, &tls_stq_xq_cap,
                                          (size_t) m * (size_t) k * sizeof(int16_t));
    double * xscale = (double *) tls_ensure((void **) &tls_stq_xsc, &tls_stq_xsc_cap,
                                            (size_t) m * sizeof(double));
    if (!xq || !xscale) return;
    lk_stq_pair1_pre_quant(suh_f16, x, m, k, xq, xscale);
    lk_stq_pair1_matvec_rows(trellis, rate_idx, xq, xscale, m, k, n, 0, n / 16, out);
    lk_stq_pair1_post(svh_f16, out, m, n);
}

__attribute__((target("avx2,fma")))
void lk_stq_pair1_expert(const uint8_t * blob, int gu_rate, int up_rate, int d_rate,
                         const float * x, int m, int n_embd, int n_ff,
                         float limit, float * out) {
    size_t g_bytes = (size_t) (n_ff / 16) * (size_t) (n_embd / 16) * (size_t) (2 * (24 + 2 * gu_rate));
    size_t u_bytes = (size_t) (n_ff / 16) * (size_t) (n_embd / 16) * (size_t) (2 * (24 + 2 * up_rate));
    size_t d_bytes = (size_t) (n_embd / 16) * (size_t) (n_ff / 16) * (size_t) (2 * (24 + 2 * d_rate));
    const uint8_t * tail = blob + g_bytes + u_bytes + d_bytes;
    const uint8_t * suh_g = tail;
    const uint8_t * svh_g = tail + 2 * (size_t) n_embd;
    const uint8_t * suh_u = tail + 2 * (size_t) (n_embd + n_ff);
    const uint8_t * svh_u = tail + 2 * (size_t) (2 * n_embd + n_ff);
    const uint8_t * suh_d = tail + 2 * (size_t) (2 * n_embd + 2 * n_ff);
    const uint8_t * svh_d = tail + 2 * (size_t) (2 * n_embd + 3 * n_ff);

    float * g = (float *) tls_ensure((void **) &tls_stq_g, &tls_stq_g_cap,
                                     (size_t) m * (size_t) n_ff * sizeof(float));
    float * u = (float *) tls_ensure((void **) &tls_stq_u, &tls_stq_u_cap,
                                     (size_t) m * (size_t) n_ff * sizeof(float));
    if (!g || !u) return;
    lk_stq_pair1_matvec(blob, gu_rate, suh_g, svh_g, x, m, n_embd, n_ff, g);
    lk_stq_pair1_matvec(blob + g_bytes, up_rate, suh_u, svh_u, x, m, n_embd, n_ff, u);
    const size_t total = (size_t) m * (size_t) n_ff;
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        __m256 gv = _mm256_loadu_ps(g + i);
        __m256 uv = _mm256_loadu_ps(u + i);
        _mm256_storeu_ps(g + i, swiglu_clamped_avx2(gv, uv, limit));
    }
    for (; i < total; ++i) {
        g[i] = swiglu_clamped_avx2_1(g[i], u[i], limit);
    }
    lk_stq_pair1_matvec(blob + g_bytes + u_bytes, d_rate, suh_d, svh_d, g, m, n_ff, n_embd, out);
}
