#ifndef LK_CUDA_H
#define LK_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int lk_cuda_init(int device, int * cc_major, int * cc_minor, char * name, int name_len);
int lk_cuda_memory(int device, size_t * free_bytes, size_t * total_bytes);
void * lk_cuda_malloc(size_t bytes);
void lk_cuda_free(void * p);
int lk_cuda_memcpy_h2d(void * dst, const void * src, size_t bytes);
int lk_cuda_memcpy_d2h(void * dst, const void * src, size_t bytes);
int lk_cuda_memset(void * dst, int value, size_t bytes);
int lk_cuda_synchronize(void);
const char * lk_cuda_last_error(void);

int lk_rmsnorm(const float * x, const float * w, float * out, int rows, int cols, float eps);
int lk_rope(float * x, const int * pos, int n_tokens, int n_heads, int head_dim, float theta, int rope_type, int rot_dim);
int lk_silu_mul(const float * g, const float * u, float * out, int n);
int lk_add(const float * a, const float * b, float * out, int n);
int lk_sigmoid(const float * x, float * out, int n);
int lk_mul_rows(const float * x, const float * s, float * out, int m, int n);
int lk_embedding(const float * table, const int * ids, float * out, int n_tokens, int hidden);
int lk_gather_rows(const float * x, const int * rows, float * out, int n_rows, int cols);
int lk_cuda_gemv_f32(const float * x, const float * w, float * out, int m, int k, int n);
int lk_gemm_f32(const float * x, const float * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q8_0(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q4_0(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q4_k(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_dequant_rows(int dtype, const uint8_t * src, float * out, int rows, int cols);
int lk_argmax(const float * logits, int rows, int cols, int * out);
int lk_kv_write(const float * k, const float * v, float * kc, float * vc, const int * slots, int n_tokens, int row_len);
int lk_attention(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                 int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out);
int lk_kv_copy(float * kc, float * vc, const int * src, const int * dst, int n, int block_size, int row_len);
int lk_copy_f32(const float * src, float * dst, size_t n);

#ifdef __cplusplus
}
#endif

#endif
