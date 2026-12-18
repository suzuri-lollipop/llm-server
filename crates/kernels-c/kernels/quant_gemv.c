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
    if (exp == 0) return (sign ? -1.0f : 1.0f) * (float)frac * 5.9604644775390625e-8f; /* 2^-24 */
    uint32_t bits = (exp == 0x1f) ? (sign | 0x7f800000u | (frac << 13)) : (sign | ((exp + 112) << 23) | (frac << 13));
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

static int cached_has_avx2 = -1;
static int cached_has_f16c = -1;

int lk_cpu_has_avx2(void) {
    if (cached_has_avx2 < 0) {
        __builtin_cpu_init();
        cached_has_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
        cached_has_f16c = (cached_has_avx2 && __builtin_cpu_supports("f16c")) ? 1 : 0;
    }
    return cached_has_avx2;
}

static inline int has_f16c_fast(void) {
    if (cached_has_f16c < 0) (void) lk_cpu_has_avx2();
    return cached_has_f16c;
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

// Single-threaded OCP E4M3 -> FP32 row gather with 4-row lookahead software
// prefetching. Keeps large Engram gathers off Rayon so NumaExpertPool spin
// cores are never preempted during mixed decode+prefill steps.
__attribute__((target("avx2,fma")))
void lk_gather_e4m3_rows(const uint8_t * __restrict__ src,
                         const uint32_t * __restrict__ ids,
                         int n_rows, int cols, float * __restrict__ dst) {
    const size_t stride = (size_t)cols;
    for (int r = 0; r < n_rows; ++r) {
        if (r + 4 < n_rows) {
            const uint8_t * pf = src + (size_t)ids[r + 4] * stride;
            _mm_prefetch((const char *)pf, _MM_HINT_T0);
            if (cols > 64) {
                _mm_prefetch((const char *)(pf + 64), _MM_HINT_T0);
            }
        }
        const uint8_t * s = src + (size_t)ids[r] * stride;
        float * d = dst + (size_t)r * stride;
        int c = 0;
        for (; c + 7 < cols; c += 8) {
            d[c + 0] = e4m3_table[s[c + 0]];
            d[c + 1] = e4m3_table[s[c + 1]];
            d[c + 2] = e4m3_table[s[c + 2]];
            d[c + 3] = e4m3_table[s[c + 3]];
            d[c + 4] = e4m3_table[s[c + 4]];
            d[c + 5] = e4m3_table[s[c + 5]];
            d[c + 6] = e4m3_table[s[c + 6]];
            d[c + 7] = e4m3_table[s[c + 7]];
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

static inline float swiglu_clamped(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    return (g / (1.0f + expf(-g))) * u;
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
        int j = row_start;
        for (; j + 1 < row_end; j += 2) {
            const uint8_t * rg0 = gate + (size_t) j * stride;
            const uint8_t * ru0 = up + (size_t) j * stride;
            if (j + 2 < row_end) {
                _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
            }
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
    if (m == 2) {
        int j = row_start;
        for (; j + 1 < row_end; j += 2) {
            const uint8_t * rg0 = gate + (size_t) j * stride;
            const uint8_t * ru0 = up + (size_t) j * stride;
            if (j + 2 < row_end) {
                _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
            }
            float g0[2], g1[2], u0[2], u1[2];
            nvfp4_row_dot_4r_m2(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, x_mat + k, k, g0, g1, u0, u1);
            act_out[j]         = swiglu_clamped(g0[0] * s_gate, u0[0] * s_up, limit);
            act_out[j + 1]     = swiglu_clamped(g1[0] * s_gate, u1[0] * s_up, limit);
            act_out[n + j]     = swiglu_clamped(g0[1] * s_gate, u0[1] * s_up, limit);
            act_out[n + j + 1] = swiglu_clamped(g1[1] * s_gate, u1[1] * s_up, limit);
        }
        if (j < row_end) {
            float gv[2], uv[2];
            nvfp4_row_dot_m(gate + (size_t) j * stride, x_mat, 2, k, gv);
            nvfp4_row_dot_m(up + (size_t) j * stride, x_mat, 2, k, uv);
            act_out[j]     = swiglu_clamped(gv[0] * s_gate, uv[0] * s_up, limit);
            act_out[n + j] = swiglu_clamped(gv[1] * s_gate, uv[1] * s_up, limit);
        }
        return;
    }
    if (m == 3) {
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            float gv[3], uv[3];
            nvfp4_row_dot_2r_m3(rg, ru, x_mat, k, gv, uv);
            for (int t = 0; t < 3; ++t) {
                act_out[(size_t) t * n + j] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
            }
        }
        return;
    }
    if (m == 4) {
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            float gv[4], uv[4];
            nvfp4_row_dot_2r_m4(rg, ru, x_mat, k, gv, uv);
            for (int t = 0; t < 4; ++t) {
                act_out[(size_t) t * n + j] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
            }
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
typedef struct __attribute__((aligned(32))) {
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
            float tile[64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; jj += 2) {
                    const int j = jb + jj;
                    const uint8_t * rg0 = gate + (size_t) j * stride;
                    const uint8_t * ru0 = up + (size_t) j * stride;
                    if (j + 2 < row_end) {
                        _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
                    }
                    float g0, g1, u0, u1;
                    nvfp4_q8_dot_4r_m1(rg0, rg0 + stride, ru0, ru0 + stride, x0, nb, &g0, &g1, &u0, &u1);
                    tile[jj]     = swiglu_clamped(g0 * s_gate, u0 * s_up, limit);
                    tile[jj + 1] = swiglu_clamped(g1 * s_gate, u1 * s_up, limit);
                }
                lk_nvfp4_quant_act(tile, act_q8_out + (size_t) (jb / 64) * 128, 64);
            }
        } else if (m == 2) {
            const lk_q8_act64_t * x0 = xqs[0];
            const lk_q8_act64_t * x1 = xqs[1];
            float tile[2][64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; ++jj) {
                    const int j = jb + jj;
                    const uint8_t * rg = gate + (size_t) j * stride;
                    const uint8_t * ru = up + (size_t) j * stride;
                    if (j + 1 < row_end) {
                        _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                    }
                    float gv[2], uv[2];
                    nvfp4_q8_dot_2r_m2(rg, ru, x0, x1, nb, gv, uv);
                    tile[0][jj] = swiglu_clamped(gv[0] * s_gate, uv[0] * s_up, limit);
                    tile[1][jj] = swiglu_clamped(gv[1] * s_gate, uv[1] * s_up, limit);
                }
                const size_t q_off = (size_t) (jb / 64) * 128;
                lk_nvfp4_quant_act(tile[0], act_q8_out + q_off, 64);
                lk_nvfp4_quant_act(tile[1], act_q8_out + q_row_bytes + q_off, 64);
            }
        } else if (m == 3) {
            float tile[3][64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; ++jj) {
                    const int j = jb + jj;
                    const uint8_t * rg = gate + (size_t) j * stride;
                    const uint8_t * ru = up + (size_t) j * stride;
                    if (j + 1 < row_end) {
                        _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                    }
                    float gv[3], uv[3];
                    nvfp4_q8_dot_2r_m3(rg, ru, xqs, nb, gv, uv);
                    tile[0][jj] = swiglu_clamped(gv[0] * s_gate, uv[0] * s_up, limit);
                    tile[1][jj] = swiglu_clamped(gv[1] * s_gate, uv[1] * s_up, limit);
                    tile[2][jj] = swiglu_clamped(gv[2] * s_gate, uv[2] * s_up, limit);
                }
                const size_t q_off = (size_t) (jb / 64) * 128;
                for (int t = 0; t < 3; ++t) {
                    lk_nvfp4_quant_act(tile[t], act_q8_out + (size_t) t * q_row_bytes + q_off, 64);
                }
            }
        } else if (m == 4) {
            float tile[4][64];
            for (int jb = row_start; jb < row_end; jb += 64) {
                for (int jj = 0; jj < 64; ++jj) {
                    const int j = jb + jj;
                    const uint8_t * rg = gate + (size_t) j * stride;
                    const uint8_t * ru = up + (size_t) j * stride;
                    if (j + 1 < row_end) {
                        _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                        _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
                    }
                    float gv[4], uv[4];
                    nvfp4_q8_dot_2r_m4(rg, ru, xqs, nb, gv, uv);
                    for (int t = 0; t < 4; ++t) {
                        tile[t][jj] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
                    }
                }
                const size_t q_off = (size_t) (jb / 64) * 128;
                for (int t = 0; t < 4; ++t) {
                    lk_nvfp4_quant_act(tile[t], act_q8_out + (size_t) t * q_row_bytes + q_off, 64);
                }
            }
        } else {
            // 64 rows of gate+up = 110.6 KiB (L2-resident), while 4-token activation
            // slices stay strictly <= 24 KiB inside L1D and share loads across gate+up!
            float tile[4][64];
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
                            tile[t][jj] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
                        }
                    }
                    for (int t = 0; t < mc; ++t) {
                        lk_nvfp4_quant_act(
                            tile[t],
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
        int j = row_start;
        for (; j + 1 < row_end; j += 2) {
            const uint8_t * rg0 = gate + (size_t) j * stride;
            const uint8_t * ru0 = up + (size_t) j * stride;
            if (j + 2 < row_end) {
                _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
            }
            float g0, g1, u0, u1;
            nvfp4_q8_dot_4r_m1(rg0, rg0 + stride, ru0, ru0 + stride, x0, nb, &g0, &g1, &u0, &u1);
            act_out[j]     = swiglu_clamped(g0 * s_gate, u0 * s_up, limit);
            act_out[j + 1] = swiglu_clamped(g1 * s_gate, u1 * s_up, limit);
        }
        if (j < row_end) {
            float g0, u0;
            nvfp4_q8_dot_2r_m1(gate + (size_t) j * stride, up + (size_t) j * stride, x0, nb, &g0, &u0);
            act_out[j] = swiglu_clamped(g0 * s_gate, u0 * s_up, limit);
        }
    } else if (m == 2) {
        const lk_q8_act64_t * x0 = xqs[0];
        const lk_q8_act64_t * x1 = xqs[1];
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            float gv[2], uv[2];
            nvfp4_q8_dot_2r_m2(rg, ru, x0, x1, nb, gv, uv);
            act_out[j]     = swiglu_clamped(gv[0] * s_gate, uv[0] * s_up, limit);
            act_out[n + j] = swiglu_clamped(gv[1] * s_gate, uv[1] * s_up, limit);
        }
    } else if (m == 3) {
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            float gv[3], uv[3];
            nvfp4_q8_dot_2r_m3(rg, ru, xqs, nb, gv, uv);
            act_out[(size_t) 0 * n + j] = swiglu_clamped(gv[0] * s_gate, uv[0] * s_up, limit);
            act_out[(size_t) 1 * n + j] = swiglu_clamped(gv[1] * s_gate, uv[1] * s_up, limit);
            act_out[(size_t) 2 * n + j] = swiglu_clamped(gv[2] * s_gate, uv[2] * s_up, limit);
        }
    } else if (m == 4) {
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            float gv[4], uv[4];
            nvfp4_q8_dot_2r_m4(rg, ru, xqs, nb, gv, uv);
            for (int t = 0; t < 4; ++t) {
                act_out[(size_t) t * n + j] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
            }
        }
    } else {
        float gv[4], uv[4];
        for (int j = row_start; j < row_end; ++j) {
            const uint8_t * rg = gate + (size_t) j * stride;
            const uint8_t * ru = up + (size_t) j * stride;
            if (j + 1 < row_end) {
                _mm_prefetch((const char *) (rg + stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru + stride), _MM_HINT_T0);
            }
            // Row-outer / 4-token-inner keeps each 864-byte weight row + Q8_0 acts in L1D.
            for (int c = 0; c < m; c += 4) {
                int mc = (m - c < 4) ? (m - c) : 4;
                const lk_q8_act64_t * const * xsub = xqs + c;
                nvfp4_q8_dot_2r_mc(rg, ru, xsub, mc, nb, gv, uv);
                for (int t = 0; t < mc; ++t) {
                    act_out[(size_t) (c + t) * n + j] = swiglu_clamped(gv[t] * s_gate, uv[t] * s_up, limit);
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
        for (; i + 1 < row_end; i += 2) {
            const uint8_t * r0 = down + (size_t) i * stride;
            if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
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
    const lk_q8_act64_t * ptrs[8];
    float v0[4], v1[4];
    int i = row_start;
    for (; i + 1 < row_end; i += 2) {
        const uint8_t * r0 = down + (size_t) i * stride;
        const uint8_t * r1 = r0 + stride;
        if (i + 2 < row_end) _mm_prefetch((const char *) (r0 + 2 * stride), _MM_HINT_T0);
        // 2-row x 4-token fusion keeps each down row pair + Q8_0 act tile L1D-resident.
        for (int c = 0; c < m; c += 4) {
            int mc = (m - c < 4) ? (m - c) : 4;
            for (int t = 0; t < mc; ++t) ptrs[t] = act_base + (size_t) (c + t) * nb;
            nvfp4_q8_dot_2r_mc(r0, r1, ptrs, mc, nb, v0, v1);
            for (int t = 0; t < mc; ++t) {
                const float sw = s_down * weights[c + t];
                float * dst = out_acc + (size_t) tok_idx[c + t] * hidden;
                dst[i]     += v0[t] * sw;
                dst[i + 1] += v1[t] * sw;
            }
        }
    }
    if (i < row_end) {
        float dv[8];
        const uint8_t * rd = down + (size_t) i * stride;
        for (int c = 0; c < m; c += 8) {
            int mc = (m - c < 8) ? (m - c) : 8;
            for (int t = 0; t < mc; ++t) ptrs[t] = act_base + (size_t) (c + t) * nb;
            nvfp4_q8_dot_1r_m(rd, ptrs, mc, nb, dv);
            for (int t = 0; t < mc; ++t) {
                out_acc[(size_t) tok_idx[c + t] * hidden + i] += dv[t] * s_down * weights[c + t];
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
        int j = row_start;
        for (; j + 1 < row_end; j += 2) {
            const uint8_t * rg0 = gate + (size_t) j * stride;
            const uint8_t * ru0 = up + (size_t) j * stride;
            if (j + 2 < row_end) {
                _mm_prefetch((const char *) (rg0 + 2 * stride), _MM_HINT_T0);
                _mm_prefetch((const char *) (ru0 + 2 * stride), _MM_HINT_T0);
            }
            float g0, g1, u0, u1;
            mxfp4_row_dot_4r(rg0, rg0 + stride, ru0, ru0 + stride, x_mat, k, &g0, &g1, &u0, &u1);
            act_out[j]     = swiglu_clamped(g0, u0, limit);
            act_out[j + 1] = swiglu_clamped(g1, u1, limit);
        }
        if (j < row_end) {
            float g0 = lk_gemv_mxfp4(gate + (size_t) j * stride, x_mat, k);
            float u0 = lk_gemv_mxfp4(up + (size_t) j * stride, x_mat, k);
            act_out[j] = swiglu_clamped(g0, u0, limit);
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
            mxfp4_row_dot_m(rg, xc, mc, k, gv);
            mxfp4_row_dot_m(ru, xc, mc, k, uv);
            for (int t = 0; t < mc; ++t) {
                act_out[(size_t) (c + t) * n + j] = swiglu_clamped(gv[t], uv[t], limit);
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
    uint8_t lo;
    uint8_t hi;
    uint8_t shift;
    uint8_t out_r;
    uint8_t in_c;
} lk_pair1_pos_t;

static lk_pair1_pos_t g_pair1_pos[21][128];
static int g_pair1_pos_ready = 0;

static void pair1_init_pos_lut(void) {
    if (__atomic_load_n(&g_pair1_pos_ready, __ATOMIC_ACQUIRE)) return;
    for (int ri = 0; ri < 21; ++ri) {
        const int n = 24 + 2 * ri;
        const int nw = n / 2;
        for (int j = 0; j < 128; ++j) {
            int e = ((2 * j + 2) * n) >> 4;
            int hi = (e - 1) / 32;
            int lo = (hi + nw - 1) % nw;
            int shift = (hi + 1) * 32 - e;
            int in_c = 2 * ((j / 4) & 3) + 8 * (j & 1);
            int out_r = (j >> 4) + 8 * ((j >> 1) & 1);
            g_pair1_pos[ri][j].lo = (uint8_t) lo;
            g_pair1_pos[ri][j].hi = (uint8_t) hi;
            g_pair1_pos[ri][j].shift = (uint8_t) shift;
            g_pair1_pos[ri][j].out_r = (uint8_t) out_r;
            g_pair1_pos[ri][j].in_c = (uint8_t) in_c;
        }
    }
    __atomic_store_n(&g_pair1_pos_ready, 1, __ATOMIC_RELEASE);
}

__attribute__((target("avx2,fma")))
static inline __m256i pair1_decode_halfsum_i32_x8(__m256i m) {
    const __m256i mask12 = _mm256_set1_epi16(0x0FFF);
    const __m256i c2048  = _mm256_set1_epi16(2048);
    const __m256i c4096  = _mm256_set1_epi16(4096);
    const __m256i zero   = _mm256_setzero_si256();
    const __m256i ones   = _mm256_set1_epi16(1);
    __m256i x = _mm256_and_si256(m, mask12);
    __m256i u = _mm256_add_epi16(x, _mm256_max_epi16(_mm256_sub_epi16(x, c2048), zero));
    __m256i mag = _mm256_add_epi16(u, _mm256_max_epi16(_mm256_sub_epi16(u, c4096), zero));
    __m256i sgn = _mm256_srai_epi16(m, 15);
    __m256i sh  = _mm256_sub_epi16(_mm256_xor_si256(mag, sgn), sgn);
    return _mm256_madd_epi16(sh, ones);
}

__attribute__((target("avx2,fma")))
static inline void pair1_decode_tile_i16(const uint8_t * tile, int rate_idx,
                                         int16_t out[16][16]) {
    const lk_pair1_params_t p = lk_pair1_table[rate_idx];
    const lk_pair1_pos_t * pos = g_pair1_pos[rate_idx];
    const int n = 24 + 2 * rate_idx;
    const int nw = n / 2;
    uint32_t w32[32];
    memcpy(w32, tile, (size_t) nw * sizeof(uint32_t));
    const __m256i vmult = _mm256_set1_epi32((int) p.mult);
    const __m256i vmask0 = _mm256_set1_epi32((int) p.mask0);
    const __m256i vmask1 = _mm256_set1_epi32((int) p.mask1);
    const int rot = (int) p.rot;
    const int rrot = 32 - rot;
    for (int j0 = 0; j0 < 128; j0 += 8) {
        uint32_t cw[8];
        for (int k = 0; k < 8; ++k) {
            const lk_pair1_pos_t pl = pos[j0 + k];
            uint64_t v64 = ((uint64_t) w32[pl.lo] << 32) | (uint64_t) w32[pl.hi];
            cw[k] = (uint32_t) ((v64 >> pl.shift) & 0xFFFFu);
        }
        __m256i vcw = _mm256_loadu_si256((const __m256i *) cw);
        __m256i vprod = _mm256_mullo_epi32(vcw, vmult);
        __m256i vrprod = _mm256_or_si256(_mm256_slli_epi32(vprod, rot),
                                         _mm256_srli_epi32(vprod, rrot));
        __m256i s0 = pair1_decode_halfsum_i32_x8(_mm256_and_si256(vprod, vmask0));
        __m256i s1 = pair1_decode_halfsum_i32_x8(_mm256_and_si256(vrprod, vmask1));
        int32_t a0[8], a1[8];
        _mm256_storeu_si256((__m256i *) a0, s0);
        _mm256_storeu_si256((__m256i *) a1, s1);
        for (int k = 0; k < 8; ++k) {
            const lk_pair1_pos_t pl = pos[j0 + k];
            out[pl.out_r][pl.in_c]     = (int16_t) a0[k];
            out[pl.out_r][pl.in_c + 1] = (int16_t) a1[k];
        }
    }
}

static inline void hadamard_128_f32(float * x, int len) {
    const float inv = 0.0883883476f; // 1 / sqrt(128)
    for (int base0 = 0; base0 < len; base0 += 128) {
        float * blk = x + base0;
        for (int step = 1; step < 128; step <<= 1) {
            for (int b = 0; b < 128; b += 2 * step) {
                for (int j = 0; j < step; ++j) {
                    float a = blk[b + j];
                    float c = blk[b + j + step];
                    blk[b + j]        = a + c;
                    blk[b + j + step] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) blk[i] *= inv;
    }
}

__attribute__((target("avx2,fma")))
static inline int64_t dot16_i16_avx2(const int16_t * a, const int16_t * b) {
    __m256i va = _mm256_loadu_si256((const __m256i *) a);
    __m256i vb = _mm256_loadu_si256((const __m256i *) b);
    __m256i p32 = _mm256_madd_epi16(va, vb); // 8 x int32, each |val| <= 2.54e8
    __m128i lo = _mm256_castsi256_si128(p32);
    __m128i hi = _mm256_extracti128_si256(p32, 1);
    __m128i s4 = _mm_add_epi32(lo, hi); // 4 x int32, each |val| <= 5.07e8
    int32_t tmp[4];
    _mm_storeu_si128((__m128i *) tmp, s4);
    return (int64_t) tmp[0] + (int64_t) tmp[1] + (int64_t) tmp[2] + (int64_t) tmp[3];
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

static inline void * tls_ensure(void ** ptr, size_t * cap, size_t need_bytes) {
    if (*cap >= need_bytes) return *ptr;
    void * np = realloc(*ptr, need_bytes);
    if (!np) return NULL;
    *ptr = np;
    *cap = need_bytes;
    return np;
}

__attribute__((target("avx2,fma")))
void lk_stq_pair1_pre_quant(const uint8_t * suh_f16, const float * x,
                            int m, int k, int16_t * xq, double * xscale) {
    if (m <= 0 || (k & 127) != 0) return;
    pair1_init_pos_lut();
    float * xh = (float *) tls_ensure((void **) &tls_stq_xh, &tls_stq_xh_cap,
                                      (size_t) k * sizeof(float));
    if (!xh) return;
    for (int t = 0; t < m; ++t) {
        const float * src = x + (size_t) t * k;
        for (int i = 0; i < k; ++i) {
            uint16_t bits;
            memcpy(&bits, suh_f16 + 2 * i, 2);
            xh[i] = src[i] * f16_to_f32(bits);
        }
        hadamard_128_f32(xh, k);
        float amax = 0.0f;
        for (int i = 0; i < k; ++i) {
            float a = fabsf(xh[i]);
            if (a > amax) amax = a;
        }
        int16_t * qrow = xq + (size_t) t * k;
        if (amax == 0.0f) {
            xscale[t] = 0.0;
            memset(qrow, 0, (size_t) k * sizeof(int16_t));
        } else {
            float inv = 8192.0f / amax;
            xscale[t] = (double) amax / (8192.0 * 4096.0);
            for (int i = 0; i < k; ++i) {
                float v = xh[i] * inv;
                int32_t q = (int32_t) lrintf(v);
                if (q > 8192) q = 8192;
                if (q < -8192) q = -8192;
                qrow[i] = (int16_t) q;
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void lk_stq_pair1_matvec_rows(const uint8_t * trellis, int rate_idx,
                              const int16_t * xq, const double * xscale,
                              int m, int k, int n,
                              int nt_start, int nt_end, float * out_acc) {
    if (rate_idx < 0 || rate_idx >= 21 || m <= 0 || (k & 127) != 0 || (n & 127) != 0) return;
    pair1_init_pos_lut();
    const int rate_n = 24 + 2 * rate_idx;
    const int it = k / 16;
    const int ot = n / 16;
    if (nt_start < 0) nt_start = 0;
    if (nt_end > ot) nt_end = ot;
    int16_t tile_w[16][16];
    int64_t local_acc[16];
    for (int nt = nt_start; nt < nt_end; ++nt) {
        if (m == 1) {
            memset(local_acc, 0, sizeof(local_acc));
            const size_t base_nt = (size_t) (nt / 2) * (size_t) it * (size_t) (4 * rate_n)
                                 + (size_t) (nt & 1) * (size_t) (2 * rate_n);
            const size_t step_kt = (size_t) (4 * rate_n);
            for (int kt = 0; kt < it; ++kt) {
                pair1_decode_tile_i16(trellis + base_nt + (size_t) kt * step_kt, rate_idx, tile_w);
                const int16_t * xb = xq + (size_t) kt * 16;
                for (int r = 0; r < 16; ++r) {
                    local_acc[r] += dot16_i16_avx2(tile_w[r], xb);
                }
            }
            const double sc = xscale[0];
            float * dst = out_acc + (size_t) nt * 16;
            for (int r = 0; r < 16; ++r) {
                dst[r] = (float) ((double) local_acc[r] * sc);
            }
        } else {
            for (int t = 0; t < m; ++t) {
                memset(out_acc + (size_t) t * n + (size_t) nt * 16, 0, 16 * sizeof(float));
            }
            // Accumulate in exact int64 per tile row across kt for up to m tokens.
            int64_t m_acc_stack[8][16];
            const size_t base_nt = (size_t) (nt / 2) * (size_t) it * (size_t) (4 * rate_n)
                                 + (size_t) (nt & 1) * (size_t) (2 * rate_n);
            const size_t step_kt = (size_t) (4 * rate_n);
            for (int t0 = 0; t0 < m; t0 += 8) {
                int mc = (m - t0 < 8) ? (m - t0) : 8;
                memset(m_acc_stack, 0, (size_t) mc * 16 * sizeof(int64_t));
                for (int kt = 0; kt < it; ++kt) {
                    pair1_decode_tile_i16(trellis + base_nt + (size_t) kt * step_kt, rate_idx, tile_w);
                    for (int ti = 0; ti < mc; ++ti) {
                        const int16_t * xb = xq + (size_t) (t0 + ti) * k + (size_t) kt * 16;
                        for (int r = 0; r < 16; ++r) {
                            m_acc_stack[ti][r] += dot16_i16_avx2(tile_w[r], xb);
                        }
                    }
                }
                for (int ti = 0; ti < mc; ++ti) {
                    const double sc = xscale[t0 + ti];
                    float * dst = out_acc + (size_t) (t0 + ti) * n + (size_t) nt * 16;
                    for (int r = 0; r < 16; ++r) {
                        dst[r] = (float) ((double) m_acc_stack[ti][r] * sc);
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void lk_stq_pair1_post(const uint8_t * svh_f16, float * out, int m, int n) {
    if (m <= 0 || (n & 127) != 0) return;
    for (int t = 0; t < m; ++t) {
        float * dst = out + (size_t) t * n;
        hadamard_128_f32(dst, n);
        for (int i = 0; i < n; ++i) {
            uint16_t bits;
            memcpy(&bits, svh_f16 + 2 * i, 2);
            dst[i] *= f16_to_f32(bits);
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
    for (size_t i = 0; i < total; ++i) {
        float gv = (limit > 0.0f && g[i] > limit) ? limit : g[i];
        float uv = u[i];
        if (limit > 0.0f) {
            if (uv > limit) uv = limit;
            if (uv < -limit) uv = -limit;
        }
        g[i] = (gv / (1.0f + expf(-gv))) * uv;
    }
    lk_stq_pair1_matvec(blob + g_bytes + u_bytes, d_rate, suh_d, svh_d, g, m, n_ff, n_embd, out);
}
