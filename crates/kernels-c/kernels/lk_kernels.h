#ifndef LK_KERNELS_H
#define LK_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if this CPU supports AVX2 + FMA (cached CPUID check). */
int lk_cpu_has_avx2(void);

/* Dot product of one packed weight row (k weights) with x (k floats).
 * k must be a multiple of the block size. Require AVX2+FMA. */
float lk_gemv_q8_0(const uint8_t * src, const float * x, int k);
float lk_gemv_q4_0(const uint8_t * src, const float * x, int k);
float lk_gemv_q4_k(const uint8_t * src, const float * x, int k);
/* NVFP4 row (blocks of 64: 4 UE4M3 scales, 32 E2M1 codes) dot x. */
float lk_gemv_nvfp4(const uint8_t * src, const float * x, int k);

#ifdef __cplusplus
}
#endif

#endif
