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
        if ((v & 0x7f) != 0 && (v & 0x7f) != 0x7f) {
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
// Dequantize in registers: nibbles index the codebook with a byte shuffle.
__attribute__((target("avx2,fma")))
float lk_gemv_nvfp4(const uint8_t * src, const float * x, int k) {
    const __m128i table = _mm_loadu_si128((const __m128i *) nvfp4_codes);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int b = 0; b < k / 64; ++b) {
        const uint8_t * blk = src + b * 36;
        const uint8_t * codes = blk + 4;
        const float * xb = x + b * 64;
        for (int s = 0; s < 4; ++s) {
            const __m128i c = _mm_loadl_epi64((const __m128i *) (codes + s * 8));
            const __m128i lo = _mm_and_si128(c, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(c, 4), mask);
            __m128i vlo = _mm_shuffle_epi8(table, lo);
            __m128i vhi = _mm_shuffle_epi8(table, hi);
            __m256 d = _mm256_set1_ps(ue4m3_f32(blk[s]));
            // low nibbles are values 0..7, high nibbles 8..15 of the sub-block
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi));
            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(w0, d), _mm256_loadu_ps(xb + s * 16), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(w1, d), _mm256_loadu_ps(xb + s * 16 + 8), acc1);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

__attribute__((target("avx2,fma")))
void lk_expert_nvfp4_row(const uint8_t * gate, const uint8_t * up, const uint8_t * down, const float * x, const float * act,
                         float * out, int k, int n) {
    (void) gate; (void) up; (void) down; (void) x; (void) act; (void) out; (void) k; (void) n;
}
