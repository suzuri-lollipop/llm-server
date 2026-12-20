#ifndef LK_KERNELS_H
#define LK_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if this CPU supports AVX2 + FMA (cached CPUID check). */
int lk_cpu_has_avx2(void);

/* FP32 dot product using an x86_64 AVX2+FMA 4-accumulator inline assembly loop. */
float lk_dot_f32_avx2(const float * a, const float * b, int n);

/* Single-threaded OCP E4M3 -> FP32 table row gather with software prefetching
 * (used for the 59 GiB Engram table so large chunks never wake Rayon onto
 * NumaExpertPool spin cores). */
void lk_gather_e4m3_rows(const uint8_t * src, const uint32_t * ids,
                         int n_rows, int cols, float * dst);

/* Reduce `n_workers` strided float slices `[base + w * worker_stride .. +len)`
 * into `dst[0..len)` with a single store pass using AVX2 4-way unrolling. */
void lk_f32_reduce_add_strided(float * dst, const float * base,
                               size_t worker_stride, int n_workers, int len);

/* Dot product of one packed weight row (k weights) with x (k floats).
 * k must be a multiple of the block size. Require AVX2+FMA. */
float lk_gemv_q8_0(const uint8_t * src, const float * x, int k);
float lk_gemv_q4_0(const uint8_t * src, const float * x, int k);
float lk_gemv_q4_k(const uint8_t * src, const float * x, int k);
float lk_gemv_q5_k(const uint8_t * src, const float * x, int k);
float lk_gemv_q6_k(const uint8_t * src, const float * x, int k);
/* NVFP4 row (blocks of 64: 4 UE4M3 scales, 32 E2M1 codes) dot x. */
float lk_gemv_nvfp4(const uint8_t * src, const float * x, int k);
/* MXFP4 row (blocks of 32: 1 E8M0 scale, 16 E2M1 code bytes) dot x. */
float lk_gemv_mxfp4(const uint8_t * src, const float * x, int k);
/* IQ4_NL row (blocks of 32: f16 d, 16 non-linear 4-bit code bytes) dot x. */
float lk_gemv_iq4_nl(const uint8_t * src, const float * x, int k);

/* Batched MXFP4 expert kernels for NUMA-partitioned row ranges [row_start..row_end).
 * Reads each MXFP4 weight row ONCE across up to 8 tokens in the chunk. */
void lk_mxfp4_gate_up_rows(const uint8_t * gate, const uint8_t * up,
                           float limit, const float * x_mat,
                           int m, int k, int n,
                           int row_start, int row_end, float * act_out);

void lk_mxfp4_down_rows(const uint8_t * down, const float * weights,
                        const float * act_mat, int m, int n, int hidden,
                        int row_start, int row_end,
                        const int * tok_idx, float * out_acc);

/* Batched NVFP4 expert kernels for NUMA-partitioned row ranges [row_start..row_end).
 * Reads each NVFP4 weight row ONCE across all m <= 8 tokens in the chunk.
 *   gate_up: act_out[t * n + j] = silu(min(g, limit)) * clamp(u, -limit, limit)
 *   down:    out_acc[tok_idx[t] * hidden + i] += d * s_down * weights[t]
 */
void lk_nvfp4_gate_up_rows(const uint8_t * gate, const uint8_t * up,
                           float s_gate, float s_up, float limit,
                           const float * x_mat, int m, int k, int n,
                           int row_start, int row_end, float * act_out);

void lk_nvfp4_down_rows(const uint8_t * down, float s_down,
                        const float * weights, const float * act_mat,
                        int m, int n, int hidden,
                        int row_start, int row_end,
                        const int * tok_idx, float * out_acc);

void lk_nvfp4_quant_act(const float * src, uint8_t * dst_bytes, int len);
void lk_nvfp4_quant_act_f16(const uint16_t * src_f16, uint8_t * dst_bytes, int len);
void lk_f32_to_f16_row(const float * src, uint16_t * dst_f16, int len);
void lk_f16_to_f32_row(const uint16_t * src_f16, float * dst, int len);

void lk_nvfp4_gate_up_rows_q8(const uint8_t * gate, const uint8_t * up,
                              float s_gate, float s_up, float limit,
                              const uint8_t * const * x_q8_ptrs, int m, int k, int n,
                              int row_start, int row_end,
                              float * act_out, uint8_t * act_q8_out);

void lk_nvfp4_down_rows_q8(const uint8_t * down, float s_down,
                           const float * weights, const uint8_t * act_q8,
                           int m, int n, int hidden,
                           int row_start, int row_end,
                           const int * tok_idx, float * out_acc);

/* STQ-Trellis PAIR1 (pair1-w16-v1, type_id = 192 + rate_idx, rate_idx in 0..=20).
 *   out[t, :] = svh_f16 * H_128(W_inner @ H_128(suh_f16 * x[t, :]))
 * k and n must be multiples of 128. */
void lk_stq_pair1_pre_quant(const uint8_t * suh_f16, const float * x,
                            int m, int k, int16_t * xq, double * xscale);
void lk_stq_pair1_matvec_rows(const uint8_t * trellis, int rate_idx,
                              const int16_t * xq, const double * xscale,
                              int m, int k, int n,
                              int nt_start, int nt_end, float * out_acc);
void lk_stq_pair1_matvec_rows_tile(const uint8_t * trellis, int rate_idx,
                                   const int16_t * xq, const double * xscale,
                                   int m, int k, int n,
                                   int nt_start, int nt_end,
                                   float * out_acc, int out_stride, int nt_out_base);
void lk_stq_pair1_post(const uint8_t * svh_f16, float * out, int m, int n);
void lk_stq_pair1_post_swiglu_pre_quant(const uint8_t * svh_g, const uint8_t * svh_u,
                                        const uint8_t * suh_d, float * g_row, float * u_row,
                                        int n, float limit, int16_t * xq_d, double * xsc_d);
void lk_stq_pair1_matvec(const uint8_t * trellis, int rate_idx,
                         const uint8_t * suh_f16, const uint8_t * svh_f16,
                         const float * x, int m, int k, int n, float * out);

/* Full v8 PAIR1 SwiGLU expert over blob [gate | up | down | 6 F16 Hadamard scale vectors]. */
void lk_stq_pair1_expert(const uint8_t * blob, int gu_rate, int up_rate, int d_rate,
                         const float * x, int m, int n_embd, int n_ff,
                         float limit, float * out);

#ifdef __cplusplus
}
#endif

#endif
