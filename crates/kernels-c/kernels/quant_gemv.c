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
    if (exp == 0) return (sign ? -1.0f : 1.0f) * (float)frac * 5.9604644775390625e-8f; /* 2^-24 */
    uint32_t bits = (exp == 0x1f) ? (sign | 0x7f800000u | (frac << 13)) : (sign | ((exp + 112) << 23) | (frac << 13));
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

static int cached_has_avx2 = -1;

int lk_cpu_has_avx2(void) {
    if (cached_has_avx2 < 0) {
        __builtin_cpu_init();
        cached_has_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    return cached_has_avx2;
}

// normal f16 (exponent 1..30) -> f32 by bit shift; the two special exponents
// take the exact path
static inline float f16_to_f32_fast(uint16_t h) {
    uint32_t exp = (h >> 10) & 0x1f;
    if (exp == 0 || exp == 0x1f) return f16_to_f32(h);
    uint32_t bits = ((uint32_t)h << 13) + 0x38000000u;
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
    __m256 acc = _mm256_setzero_ps();
    const __m128i lut = _mm_setr_epi8(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const int nb = k / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 18;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const __m128i qs = _mm_loadu_si128((const __m128i *)(blk + 2));
        const __m128i lo_n = _mm_and_si128(qs, mask);
        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(qs, 4), mask);
        const __m128i lo = _mm_shuffle_epi8(lut, lo_n);
        const __m128i hi = _mm_shuffle_epi8(lut, hi_n);
        const __m256 dv = _mm256_set1_ps(d);
        const __m128i halves[4] = {lo, _mm_bsrli_si128(lo, 8), hi, _mm_bsrli_si128(hi, 8)};
        for (int p = 0; p < 4; ++p) {
            __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(halves[p])), dv);
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + b * 32 + p * 8), acc);
        }
    }
    return hsum8(acc);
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
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0f);
    const int nb = k / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 144;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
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
            const int xoff[8] = {0, 8, 16, 24, 32, 40, 48, 56};
            for (int p = 0; p < 8; ++p) {
                __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[p]));
                w = _mm256_fmadd_ps(w, p < 4 ? d1 : d2, p < 4 ? mm1 : mm2);
                acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + b * 256 + j * 64 + xoff[p]), acc);
            }
        }
    }
    return hsum8(acc);
}

// E2M1 codebook (low nibble: indices 0..7, high nibble: 8..15)
static const int8_t nvfp4_codes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// UE4M3 block scale as ggml reads it (0 and the NaN code give 0; halved),
// tabulated: a lookup per sub-block instead of an ldexpf
static float ue4m3_table[256];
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

static inline float swiglu_clamped(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    return (g / (1.0f + expf(-g))) * u;
}

__attribute__((target("avx2,fma")))
void lk_nvfp4_gate_up_rows(const uint8_t * gate, const uint8_t * up,
                           float s_gate, float s_up, float limit,
                           const float * x_mat, int m, int k, int n,
                           int row_start, int row_end, float * act_out) {
    const size_t stride = (size_t) (k / 64) * 36;
    if (m == 1) {
        int j = row_start;
        for (; j + 1 < row_end; j += 2) {
            const uint8_t * rg0 = gate + (size_t) j * stride;
            const uint8_t * ru0 = up + (size_t) j * stride;
            float g0, g1, u0, u1;
            nvfp4_row_dot_4r(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, k, &g0, &g1, &u0, &u1);
            act_out[j]     = swiglu_clamped(g0 * s_gate, u0 * s_up, limit);
            act_out[j + 1] = swiglu_clamped(g1 * s_gate, u1 * s_up, limit);
        }
        if (j < row_end) {
            float g0, u0;
            nvfp4_row_dot_2r(gate + (size_t) j * stride, up + (size_t) j * stride, x_mat, k, &g0, &u0);
            act_out[j] = swiglu_clamped(g0 * s_gate, u0 * s_up, limit);
        }
        return;
    }
    float gv[8], uv[8];
    for (int c = 0; c < m; c += 8) {
        int mc = (m - c < 8) ? (m - c) : 8;
        const float * xc = x_mat + (size_t) c * k;
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            nvfp4_row_dot_m(rg, xc, mc, k, gv);
            nvfp4_row_dot_m(ru, xc, mc, k, uv);
            for (int t = 0; t < mc; ++t) {
                act_out[(size_t) (c + t) * n + j] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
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
