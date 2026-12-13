// CUDA kernels for the inference engine, behind a plain C ABI.
//
// Conventions: all pointers are device pointers unless noted; tensors are
// row-major f32; weights are `[n, k]` (output rows). Every function returns
// 0 on success or a non-zero CUDA error code.
//
// v1 kernels favour clarity over peak throughput: the self-improvement loop
// (plan phase 5) optimizes them under the logit-equivalence gate.

#include "lk_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(call)                                                                                                 \
    do {                                                                                                            \
        cudaError_t err_ = (call);                                                                                  \
        if (err_ != cudaSuccess) {                                                                                  \
            snprintf(last_error, sizeof(last_error), "%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(err_));      \
            return (int) err_;                                                                                      \
        }                                                                                                           \
    } while (0)

static char last_error[512] = {0};

const char * lk_cuda_last_error(void) { return last_error; }

int lk_cuda_init(int device, int * cc_major, int * cc_minor, char * name, int name_len) {
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    if (device < 0 || device >= ndev) {
        snprintf(last_error, sizeof(last_error), "device %d not available (%d devices)", device, ndev);
        return -1;
    }
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, device));
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    if (name && name_len > 0) {
        strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = 0;
    }
    return 0;
}

int lk_cuda_memory(int device, size_t * free_bytes, size_t * total_bytes) {
    CHECK(cudaSetDevice(device));
    CHECK(cudaMemGetInfo(free_bytes, total_bytes));
    return 0;
}

void * lk_cuda_malloc(size_t bytes) {
    void * p = nullptr;
    if (cudaMalloc(&p, bytes ? bytes : 4) != cudaSuccess) {
        return nullptr;
    }
    return p;
}

void lk_cuda_free(void * p) {
    if (p) {
        cudaFree(p);
    }
}

int lk_cuda_memcpy_h2d(void * dst, const void * src, size_t bytes) { CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); return 0; }
int lk_cuda_memcpy_d2h(void * dst, const void * src, size_t bytes) { CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); return 0; }
int lk_cuda_memset(void * dst, int value, size_t bytes) { CHECK(cudaMemset(dst, value, bytes)); return 0; }
int lk_cuda_synchronize(void) { CHECK(cudaDeviceSynchronize()); return 0; }

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ff;
    if (exp == 0) return (sign ? -1.0f : 1.0f) * (float) frac * 5.9604644775390625e-8f;
    uint32_t bits = sign | ((exp + 112) << 23) | (frac << 13);
    return __uint_as_float(bits);
}

// ---------------------------------------------------------------- elementwise

__global__ void k_rmsnorm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int rows, int cols, float eps) {
    extern __shared__ float s[];
    int row = blockIdx.x;
    const float * xr = x + (size_t) row * cols;
    float * orow = out + (size_t) row * cols;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    s[threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < blockDim.x; ++i) total += s[i];
        s[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    float inv = s[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        orow[i] = xr[i] * inv * w[i];
    }
}

extern "C" int lk_rmsnorm(const float * x, const float * w, float * out, int rows, int cols, float eps) {
    int threads = min(cols, 256);
    k_rmsnorm<<<rows, threads, threads * sizeof(float)>>>(x, w, out, rows, cols, eps);
    CHECK(cudaGetLastError());
    return 0;
}

// rot_dim leading dimensions of each head rotate (partial rotary); the rest pass through
__global__ void k_rope(float * __restrict__ x, const int * __restrict__ pos, int n_tokens, int n_heads, int head_dim, float theta, int rope_type, int rot_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs_per_token = n_heads * (rot_dim / 2);
    if (idx >= n_tokens * pairs_per_token) return;
    int t = idx / pairs_per_token;
    int r = idx % pairs_per_token;
    int h = r / (rot_dim / 2);
    int i = r % (rot_dim / 2);
    float p = (float) pos[t];
    float freq = powf(theta, -2.0f * (float) i / (float) rot_dim);
    float ang = p * freq;
    float s, c;
    sincosf(ang, &s, &c);
    float * row = x + ((size_t) t * n_heads + h) * head_dim;
    if (rope_type == 0) { // NeoX: pairs (i, i + half) within the rotated dims
        float x0 = row[i], x1 = row[i + rot_dim / 2];
        row[i]            = x0 * c - x1 * s;
        row[i + rot_dim / 2] = x0 * s + x1 * c;
    } else { // Norm: pairs (2i, 2i + 1)
        float x0 = row[2 * i], x1 = row[2 * i + 1];
        row[2 * i]     = x0 * c - x1 * s;
        row[2 * i + 1] = x0 * s + x1 * c;
    }
}

extern "C" int lk_rope(float * x, const int * pos, int n_tokens, int n_heads, int head_dim, float theta, int rope_type, int rot_dim) {
    int n = n_tokens * n_heads * (rot_dim / 2);
    int threads = 256;
    k_rope<<<(n + threads - 1) / threads, threads>>>(x, pos, n_tokens, n_heads, head_dim, theta, rope_type, rot_dim);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_silu_mul(const float * g, const float * u, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}

__global__ void k_silu(const float * x, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] / (1.f + expf(-x[i]));
}

__global__ void k_mul(const float * a, const float * b, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

extern "C" int lk_silu(const float * x, float * out, int n) {
    int t = 256;
    k_silu<<<(n + t - 1) / t, t>>>(x, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_mul(const float * a, const float * b, float * out, int n) {
    int t = 256;
    k_mul<<<(n + t - 1) / t, t>>>(a, b, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_silu_mul(const float * g, const float * u, float * out, int n) {
    int t = 256;
    k_silu_mul<<<(n + t - 1) / t, t>>>(g, u, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_add(const float * a, const float * b, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" int lk_add(const float * a, const float * b, float * out, int n) {
    int t = 256;
    k_add<<<(n + t - 1) / t, t>>>(a, b, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_sigmoid(const float * x, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.f / (1.f + expf(-x[i]));
}

extern "C" int lk_sigmoid(const float * x, float * out, int n) {
    int t = 256;
    k_sigmoid<<<(n + t - 1) / t, t>>>(x, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

// out[i, :] = x[i, :] * s[i]
__global__ void k_mul_rows(const float * x, const float * s, float * out, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * n) out[i] = x[i] * s[i / n];
}
extern "C" int lk_mul_rows(const float * x, const float * s, float * out, int m, int n) {
    int t = 256;
    int total = m * n;
    k_mul_rows<<<(total + t - 1) / t, t>>>(x, s, out, m, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_embedding(const float * table, const int * ids, float * out, int n_tokens, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens * hidden) return;
    int t = i / hidden;
    int c = i % hidden;
    out[i] = table[(size_t) ids[t] * hidden + c];
}

extern "C" int lk_embedding(const float * table, const int * ids, float * out, int n_tokens, int hidden) {
    int t = 256;
    k_embedding<<<(n_tokens * hidden + t - 1) / t, t>>>(table, ids, out, n_tokens, hidden);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_gather_rows(const float * x, const int * rows, float * out, int n_rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * cols) return;
    int r = i / cols;
    int c = i % cols;
    out[i] = x[(size_t) rows[r] * cols + c];
}

extern "C" int lk_gather_rows(const float * x, const int * rows, float * out, int n_rows, int cols) {
    int t = 256;
    k_gather_rows<<<(n_rows * cols + t - 1) / t, t>>>(x, rows, out, n_rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- matmul

// Decode GEMV: one warp per output row, `m` query rows (m <= 4) kept in
// registers. out[m, n] = x[m, k] @ w[n, k]^T
__global__ void k_gemv_f32(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const float * wr = w + (size_t) row * k;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = lane; i < k; i += 32) {
        float wv = wr[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < m) acc[j] += x[(size_t) j * k + i] * wv;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0 && j < m) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_f32(const float * x, const float * w, float * out, int m, int k, int n) {
    int warps = 8;
    dim3 block(32 * warps);
    k_gemv_f32<<<(n + warps - 1) / warps, block>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Packed Q8_0 GEMV: lane l handles element l of each 32-weight block.
__global__ void k_gemv_q8_0(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const uint8_t * wr = w + (size_t) row * (k / 32) * 34;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < k / 32; ++b) {
        const uint8_t * blk = wr + b * 34;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        float wv = (float) ((int8_t) blk[2 + lane]) * d;
        int i = b * 32 + lane;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < m) acc[j] += x[(size_t) j * k + i] * wv;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0 && j < m) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q8_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    int warps = 8;
    k_gemv_q8_0<<<(n + warps - 1) / warps, 32 * warps>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Packed Q4_0 GEMV: lanes 0..15 carry two weights each (low/high nibble).
__global__ void k_gemv_q4_0(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const uint8_t * wr = w + (size_t) row * (k / 32) * 18;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < k / 32; ++b) {
        const uint8_t * blk = wr + b * 18;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        int base = b * 32;
        // lanes 0..15 carry the two nibbles of byte `lane`; lanes 16..31 idle.
        // All x reads stay within [base, base+31] (no out-of-bounds on the last block).
        if (lane < 16) {
            uint8_t q = blk[2 + lane];
            float wlo = (float) ((int) (q & 0x0f) - 8) * d;
            float whi = (float) ((int) (q >> 4) - 8) * d;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < m) {
                    float xl = x[(size_t) j * k + base + lane];
                    float xh = x[(size_t) j * k + base + 16 + lane];
                    acc[j] += xl * wlo + xh * whi;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0 && j < m) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q4_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    int warps = 8;
    k_gemv_q4_0<<<(n + warps - 1) / warps, 32 * warps>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Packed Q4_K GEMV: 4 groups of 64 weights per 256-block; lane l handles the
// two nibbles of byte l of each 32-byte half.
__global__ void k_gemv_q4_k(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const uint8_t * wr = w + (size_t) row * (k / 256) * 144;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < k / 256; ++b) {
        const uint8_t * blk = wr + b * 144;
        float d    = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * j, scales, &sc0, &m0);
            scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            float d1 = d * sc0, mm1 = -(dmin * m0);
            float d2 = d * sc1, mm2 = -(dmin * m1);
            int base = b * 256 + j * 64;
            // 32 bytes per group: low nibbles -> elements 0..32, high -> 32..64
            uint8_t q0 = qs[j * 32 + lane];
            float wlo = (float) (q0 & 0x0f) * d1 + mm1;
            float whi = (float) (q0 >> 4) * d2 + mm2;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < m) {
                    const float * xt = x + (size_t) t * k + base;
                    acc[t] += xt[lane] * wlo + xt[32 + lane] * whi;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0 && j < m) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q4_k(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    int warps = 8;
    k_gemv_q4_k<<<(n + warps - 1) / warps, 32 * warps>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Tiled GEMM for prefill: out[m, n] = x[m, k] @ w[n, k]^T with 32x32 tiles,
// 8-deep k steps in shared memory.
#define TILE 32
#define KT 8
__global__ void k_gemm_f32(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    __shared__ float sx[TILE][KT + 1];
    __shared__ float sw[TILE][KT + 1];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;
    for (int kk = 0; kk < k; kk += KT) {
        int xr = row;                              // x tile row: threadIdx.y
        int wc = blockIdx.x * TILE + threadIdx.y;  // w tile row: threadIdx.y too
        #pragma unroll
        for (int e = 0; e < KT; ++e) {
            int ki = kk + e;
            sx[threadIdx.y][e] = (xr < m && ki < k) ? x[(size_t) xr * k + ki] : 0.f;
            sw[threadIdx.y][e] = (wc < n && ki < k) ? w[(size_t) wc * k + ki] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < KT; ++e) {
            // thread (tx, ty): x row ty, weight row tx
            acc += sx[threadIdx.y][e] * sw[threadIdx.x][e];
        }
        __syncthreads();
    }
    if (row < m && col < n) out[(size_t) row * n + col] = acc;
}

extern "C" int lk_gemm_f32(const float * x, const float * w, float * out, int m, int k, int n) {
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
    k_gemm_f32<<<grid, block>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Dequantize packed rows to f32 scratch (prefill path for packed weights).
// dtype: 8 = Q8_0, 2 = Q4_0, 12 = Q4_K
__global__ void k_dequant_rows(int dtype, const uint8_t * __restrict__ src, float * __restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols;
    int c = i % cols;
    float v = 0.f;
    if (dtype == 8) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 34 + (c / 32) * 34;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        v = (float) ((int8_t) blk[2 + (c % 32)]) * d;
    } else if (dtype == 2) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 18 + (c / 32) * 18;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        int j = c % 32;
        v = j < 16 ? (float) ((int) (blk[2 + j] & 0x0f) - 8) * d : (float) ((int) (blk[2 + j - 16] >> 4) - 8) * d;
    } else if (dtype == 12) {
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 144 + (c / 256) * 144;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        int g = (c % 256) / 64;
        int l = c % 64;
        uint8_t sc, m;
        scale_min_k4(2 * g + (l >= 32 ? 1 : 0), blk + 4, &sc, &m);
        float dd = d * sc, mm = dmin * m;
        const uint8_t * q = blk + 16 + g * 32 + (l & 31);
        v = (l < 32 ? (float) (q[0] & 0x0f) : (float) (q[0] >> 4)) * dd - mm;
    }
    out[i] = v;
}

extern "C" int lk_cuda_dequant_rows(int dtype, const uint8_t * src, float * out, int rows, int cols) {
    int t = 256;
    int n = rows * cols;
    k_dequant_rows<<<(n + t - 1) / t, t>>>(dtype, src, out, rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- sampling

__global__ void k_argmax(const float * logits, int rows, int cols, int * out) {
    int row = blockIdx.x;
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    const float * r = logits + (size_t) row * cols;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = r[i];
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[threadIdx.x] = bv;
    s_idx[threadIdx.x] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            if (s_val[i] > bv) { bv = s_val[i]; bi = s_idx[i]; }
        }
        out[row] = bi;
    }
}

extern "C" int lk_argmax(const float * logits, int rows, int cols, int * out) {
    int t = min(cols, 256);
    k_argmax<<<rows, t>>>(logits, rows, cols, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- paged attention

// Write K/V of every flat token into its cache slot.
__global__ void k_kv_write(const float * __restrict__ k, const float * __restrict__ v, float * __restrict__ kc, float * __restrict__ vc,
                           const int * __restrict__ slots, int n_tokens, int row_len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens * row_len) return;
    int t = i / row_len;
    int c = i % row_len;
    size_t dst = (size_t) slots[t] * row_len + c;
    kc[dst] = k[i];
    vc[dst] = v[i];
}

extern "C" int lk_kv_write(const float * k, const float * v, float * kc, float * vc, const int * slots, int n_tokens, int row_len) {
    int t = 256;
    k_kv_write<<<(n_tokens * row_len + t - 1) / t, t>>>(k, v, kc, vc, slots, n_tokens, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

// One warp per (token, head). Lanes split head_dim; keys are visited in
// position order through the block table; online softmax.
__global__ void k_attention(const float * __restrict__ q, const float * __restrict__ kc, const float * __restrict__ vc,
                            const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                            int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * __restrict__ out) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int total = n_tokens * n_heads;
    if (warp >= total) return;
    int lane = threadIdx.x % 32;
    int t = warp / n_heads;
    int h = warp % n_heads;
    // find sequence of token t
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    int kvh = h / (n_heads / n_kv_heads);
    const float * qv = q + ((size_t) t * n_heads + h) * head_dim;
    float scale = rsqrtf((float) head_dim);
    // per-lane accumulators over head_dim lanes (head_dim <= 32 assumed)
    float o = 0.f;
    float m = -INFINITY;
    float l = 0.f;
    float ql = (lane < head_dim) ? qv[lane] : 0.f;
    for (int p = 0; p <= pos; ++p) {
        int slot = table[p / block_size] * block_size + p % block_size;
        const float * kr = kc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
        float dot = (lane < head_dim) ? ql * kr[lane] * scale : 0.f;
        dot = warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float new_m = fmaxf(m, dot);
        float alpha = expf(m - new_m);
        float pj = expf(dot - new_m);
        const float * vr = vc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
        o = o * alpha + ((lane < head_dim) ? pj * vr[lane] : 0.f);
        l = l * alpha + pj;
        m = new_m;
    }
    if (lane < head_dim) {
        out[((size_t) t * n_heads + h) * head_dim + lane] = o / l;
    }
}

extern "C" int lk_attention(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                            int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out) {
    int warps = 4;
    int total = n_tokens * n_heads;
    k_attention<<<(total + warps - 1) / warps, 32 * warps>>>(q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// Copy whole blocks (all layers share the same layout; one call per layer).
__global__ void k_kv_copy(float * kc, float * vc, const int * src, const int * dst, int n, int block_size, int row_len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int per_block = block_size * row_len;
    if (i >= n * per_block) return;
    int b = i / per_block;
    int c = i % per_block;
    size_t s = (size_t) src[b] * per_block + c;
    size_t d = (size_t) dst[b] * per_block + c;
    kc[d] = kc[s];
    vc[d] = vc[s];
}
extern "C" int lk_kv_copy(float * kc, float * vc, const int * src, const int * dst, int n, int block_size, int row_len) {
    int total = n * block_size * row_len;
    int t = 256;
    k_kv_copy<<<(total + t - 1) / t, t>>>(kc, vc, src, dst, n, block_size, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

// Copy n f32 values (device to device).
extern "C" int lk_copy_f32(const float * src, float * dst, size_t n) { CHECK(cudaMemcpy(dst, src, n * 4, cudaMemcpyDeviceToDevice)); return 0; }
