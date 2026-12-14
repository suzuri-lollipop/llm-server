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
#include <mutex>

#define CHECK(call)                                                                                                 \
    do {                                                                                                            \
        cudaError_t err_ = (call);                                                                                  \
        if (err_ != cudaSuccess) {                                                                                  \
            snprintf(last_error, sizeof(last_error), "%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(err_));      \
            return (int) err_;                                                                                      \
        }                                                                                                           \
    } while (0)


static char last_error[512] = {0};
// Trace aid: report a pending CUDA error at the entry of each extern.
static bool trace_enabled() {
    static int cached = -1;
    if (cached < 0) cached = getenv("LK_CUDA_TRACE") ? 1 : 0;
    return cached != 0;
}
static inline void trace_pending(const char * fn) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "pending cuda error before %s: %s (cleared)\n", fn, cudaGetErrorString(e));
    }
}


// Every launch and transfer goes through this stream so that a decode step
// can be captured into a CUDA graph and replayed without host launches.
static cudaStream_t g_stream = nullptr;
// created once, however many threads initialize backends at the same time
static cudaStream_t work_stream() {
    static std::once_flag once;
    std::call_once(once, [] { if (!g_stream) cudaStreamCreate(&g_stream); });
    return g_stream;
}
extern "C" int lk_cuda_stream_begin_capture() {
    if (trace_enabled()) trace_pending("lk_cuda_stream_begin_capture");
    work_stream();
    CHECK(cudaStreamSynchronize(g_stream));
    CHECK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
    return 0;
}
extern "C" int lk_cuda_stream_end_capture(void ** graph) {
    if (trace_enabled()) trace_pending("lk_cuda_stream_end_capture");
    cudaGraph_t g = nullptr;
    CHECK(cudaStreamEndCapture(g_stream, &g));
    *graph = g;
    return 0;
}
extern "C" int lk_cuda_graph_instantiate(void * graph, void ** exec) {
    if (trace_enabled()) trace_pending("lk_cuda_graph_instantiate");
    CHECK(cudaGraphInstantiate((cudaGraphExec_t *) exec, (cudaGraph_t) graph, nullptr, nullptr, 0));
    return 0;
}
extern "C" int lk_cuda_graph_launch(void * exec) {
    if (trace_enabled()) trace_pending("lk_cuda_graph_launch");
    CHECK(cudaGraphLaunch((cudaGraphExec_t) exec, g_stream));
    return 0;
}
extern "C" int lk_cuda_graph_destroy(void * graph, void * exec) {
    if (trace_enabled()) trace_pending("lk_cuda_graph_destroy");
    cudaGraphExecDestroy((cudaGraphExec_t) exec);
    cudaGraphDestroy((cudaGraph_t) graph);
    return 0;
}
extern "C" int lk_cuda_pinned_alloc(void ** p, size_t bytes) {
    if (trace_enabled()) trace_pending("lk_cuda_pinned_alloc");
    CHECK(cudaHostAlloc(p, bytes, cudaHostAllocDefault));
    return 0;
}
extern "C" int lk_cuda_pinned_free(void * p) {
    if (trace_enabled()) trace_pending("lk_cuda_pinned_free");
    CHECK(cudaFreeHost(p));
    return 0;
}
// Asynchronous transfer through the capture stream.
extern "C" int lk_cuda_memcpy_async(void * dst, const void * src, size_t bytes, int to_device) {
    if (trace_enabled()) trace_pending("lk_cuda_memcpy_async");
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, bytes, to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, g_stream));
    return 0;
}
// Device-side elapsed time between a start and a stop marker on the stream.
static cudaEvent_t g_t0 = nullptr, g_t1 = nullptr;
extern "C" int lk_cuda_timer_start() {
    if (trace_enabled()) trace_pending("lk_cuda_timer_start");
    work_stream();
    if (!g_t0) { cudaEventCreate(&g_t0); cudaEventCreate(&g_t1); }
    CHECK(cudaEventRecord(g_t0, g_stream));
    return 0;
}
extern "C" int lk_cuda_timer_stop_ms(float * ms) {
    if (trace_enabled()) trace_pending("lk_cuda_timer_stop_ms");
    CHECK(cudaEventRecord(g_t1, g_stream));
    CHECK(cudaEventSynchronize(g_t1));
    CHECK(cudaEventElapsedTime(ms, g_t0, g_t1));
    return 0;
}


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
// Copy with the kind inferred from the pointers: a peer-GPU destination is
// device memory, so an explicit HostToDevice kind would misroute the copy.
int lk_cuda_copy_auto(void * dst, const void * src, size_t bytes) {
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, g_stream));
    return 0;
}
// Wait only for the work stream: a device-wide sync would also drain the
// expert-copy stream and serialize fills that are meant to overlap.
int lk_cuda_stream_synchronize(void) { work_stream(); CHECK(cudaStreamSynchronize(g_stream)); return 0; }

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

// Unaligned 4-byte read of the Q8_0 quants (the 34-byte block stride keeps
// them at 2-byte alignment): two aligned words and a funnel shift.
__device__ __forceinline__ uint unaligned_uint4(const uint8_t * p) {
    uintptr_t a = (uintptr_t) p;
    const uint * base = reinterpret_cast<const uint *>(a & ~(uintptr_t) 3);
    uint lo = *base;
    if ((a & 3) == 0) return lo;
    uint hi = *reinterpret_cast<const uint *>(reinterpret_cast<uintptr_t>(base) + 4);
    return __funnelshift_r(lo, hi, (unsigned) (a & 3) * 8);
}

// Decode GEMV (m = 1) for Q8_0: one warp per four output rows; each lane
// reads four quants of each row per 128-element tile (aligned 4-byte loads),
// so 16 bytes of weights are in flight per lane and iteration.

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
    if (trace_enabled()) trace_pending("lk_rmsnorm");
    int threads = min(cols, 256);
    k_rmsnorm<<<rows, threads, threads * sizeof(float), g_stream>>>(x, w, out, rows, cols, eps);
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
    if (trace_enabled()) trace_pending("lk_rope");
    int n = n_tokens * n_heads * (rot_dim / 2);
    int threads = 256;
    k_rope<<<(n + threads - 1) / threads, threads, 0, g_stream>>>(x, pos, n_tokens, n_heads, head_dim, theta, rope_type, rot_dim);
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
    if (trace_enabled()) trace_pending("lk_silu");
    int t = 256;
    k_silu<<<(n + t - 1) / t, t, 0, g_stream>>>(x, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_mul(const float * a, const float * b, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_mul");
    int t = 256;
    k_mul<<<(n + t - 1) / t, t, 0, g_stream>>>(a, b, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_silu_mul(const float * g, const float * u, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_silu_mul");
    int t = 256;
    k_silu_mul<<<(n + t - 1) / t, t, 0, g_stream>>>(g, u, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_add(const float * a, const float * b, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" int lk_add(const float * a, const float * b, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_add");
    int t = 256;
    k_add<<<(n + t - 1) / t, t, 0, g_stream>>>(a, b, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_sigmoid(const float * x, float * out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.f / (1.f + expf(-x[i]));
}

extern "C" int lk_sigmoid(const float * x, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_sigmoid");
    int t = 256;
    k_sigmoid<<<(n + t - 1) / t, t, 0, g_stream>>>(x, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

// out[i, :] = x[i, :] * s[i]
__global__ void k_mul_rows(const float * x, const float * s, float * out, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * n) out[i] = x[i] * s[i / n];
}
extern "C" int lk_mul_rows(const float * x, const float * s, float * out, int m, int n) {
    if (trace_enabled()) trace_pending("lk_mul_rows");
    int t = 256;
    int total = m * n;
    k_mul_rows<<<(total + t - 1) / t, t, 0, g_stream>>>(x, s, out, m, n);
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
    if (trace_enabled()) trace_pending("lk_embedding");
    int t = 256;
    k_embedding<<<(n_tokens * hidden + t - 1) / t, t, 0, g_stream>>>(table, ids, out, n_tokens, hidden);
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
    if (trace_enabled()) trace_pending("lk_gather_rows");
    int t = 256;
    k_gather_rows<<<(n_rows * cols + t - 1) / t, t, 0, g_stream>>>(x, rows, out, n_rows, cols);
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
    if (trace_enabled()) trace_pending("lk_cuda_gemv_f32");
    int warps = 8;
    dim3 block(32 * warps);
    k_gemv_f32<<<(n + warps - 1) / warps, block, 0, g_stream>>>(x, w, out, m, k, n);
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
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0");
    int warps = 8;
    k_gemv_q8_0<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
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
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0");
    int warps = 8;
    k_gemv_q4_0<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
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
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_k");
    int warps = 8;
    k_gemv_q4_k<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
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
    if (trace_enabled()) trace_pending("lk_gemm_f32");
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
    k_gemm_f32<<<grid, block, 0, g_stream>>>(x, w, out, m, k, n);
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
    if (trace_enabled()) trace_pending("lk_cuda_dequant_rows");
    int t = 256;
    int n = rows * cols;
    k_dequant_rows<<<(n + t - 1) / t, t, 0, g_stream>>>(dtype, src, out, rows, cols);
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
    if (trace_enabled()) trace_pending("lk_argmax");
    int t = min(cols, 256);
    k_argmax<<<rows, t, 0, g_stream>>>(logits, rows, cols, out);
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
    if (trace_enabled()) trace_pending("lk_kv_write");
    int t = 256;
    k_kv_write<<<(n_tokens * row_len + t - 1) / t, t, 0, g_stream>>>(k, v, kc, vc, slots, n_tokens, row_len);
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
    if (trace_enabled()) trace_pending("lk_attention");
    int warps = 4;
    int total = n_tokens * n_heads;
    k_attention<<<(total + warps - 1) / warps, 32 * warps, 0, g_stream>>>(q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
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
    if (trace_enabled()) trace_pending("lk_kv_copy");
    int total = n * block_size * row_len;
    int t = 256;
    k_kv_copy<<<(total + t - 1) / t, t, 0, g_stream>>>(kc, vc, src, dst, n, block_size, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

// Copy n f32 values (device to device).
extern "C" int lk_copy_f32(const float * src, float * dst, size_t n) {
    if (trace_enabled()) trace_pending("lk_copy_f32");
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, g_stream));
    return 0;
}

// ---------------------------------------------------------------- Qwen4 grouped ops
// Tensors are [T, G, n] row-major (row r = t*G + g).

// RMSNorm over n per row, gamma per group: out[r,i] = x[r,i] * rsqrt(mean(x[r]^2)+eps) * gamma[(r%G)*n+i]
__global__ void k_rmsnorm_groups(const float * __restrict__ x, const float * __restrict__ gamma, float * __restrict__ out,
                                 int rows, int groups, int n, float eps) {
    extern __shared__ float s[];
    int r = blockIdx.x;
    const float * xr = x + (size_t) r * n;
    const float * gr = gamma + (size_t)(r % groups) * n;
    float * orow = out + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    s[threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < blockDim.x; ++i) total += s[i];
        s[0] = rsqrtf(total / n + eps);
    }
    __syncthreads();
    float inv = s[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * inv * gr[i];
}

extern "C" int lk_rmsnorm_groups(const float * x, const float * gamma, float * out, int rows, int groups, int n, float eps) {
    if (trace_enabled()) trace_pending("lk_rmsnorm_groups");
    k_rmsnorm_groups<<<rows, 256, 256 * sizeof(float), g_stream>>>(x, gamma, out, rows, groups, n, eps);
    CHECK(cudaGetLastError());
    return 0;
}

// L2 normalize each row to unit length: x / max(|x|, eps)
__global__ void k_l2norm_groups(const float * __restrict__ x, float * __restrict__ out, int rows, int n, float eps) {
    extern __shared__ float s[];
    int r = blockIdx.x;
    const float * xr = x + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    s[threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < blockDim.x; ++i) total += s[i];
        s[0] = 1.f / fmaxf(sqrtf(total), eps);
    }
    __syncthreads();
    float inv = s[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) r * n + i] = xr[i] * inv;
}

extern "C" int lk_l2norm_groups(const float * x, float * out, int rows, int n, float eps) {
    if (trace_enabled()) trace_pending("lk_l2norm_groups");
    k_l2norm_groups<<<rows, 256, 256 * sizeof(float), g_stream>>>(x, out, rows, n, eps);
    CHECK(cudaGetLastError());
    return 0;
}

// out[t,i] = sum_g x[t,g,i] / G
__global__ void k_group_mean(const float * __restrict__ x, float * __restrict__ out, int T, int G, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n) return;
    int t = i / n;
    float acc = 0.f;
    for (int g = 0; g < G; ++g) acc += x[((size_t) t * G + g) * n + i % n];
    out[i] = acc / (float) G;
}

extern "C" int lk_group_mean(const float * x, float * out, int T, int G, int n) {
    if (trace_enabled()) trace_pending("lk_group_mean");
    int total = T * n, t = 256;
    k_group_mean<<<(total + t - 1) / t, t, 0, g_stream>>>(x, out, T, G, n);
    CHECK(cudaGetLastError());
    return 0;
}

// out[t,g,i] = res[t,g,i] + block[t,i] * w[t,g]
__global__ void k_add_grouped_scale(const float * __restrict__ res, const float * __restrict__ block, const float * __restrict__ w,
                                    float * __restrict__ out, int T, int G, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * G * n) return;
    int gn = G * n;
    int t = i / gn;
    int r = (i / n) % G;
    out[i] = res[i] + block[(size_t) t * n + i % n] * w[t * G + r];
}

extern "C" int lk_add_grouped_scale(const float * res, const float * block, const float * w, float * out, int T, int G, int n) {
    if (trace_enabled()) trace_pending("lk_add_grouped_scale");
    size_t total = (size_t) T * G * n;
    int t = 256;
    k_add_grouped_scale<<<(unsigned) ((total + t - 1) / t), t, 0, g_stream>>>(res, block, w, out, T, G, n);
    CHECK(cudaGetLastError());
    return 0;
}

// out[r,i] = x[r,i] * s[r]
__global__ void k_mul_group_scale(const float * __restrict__ x, const float * __restrict__ s, float * __restrict__ out, int rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) rows * n) return;
    out[i] = x[i] * s[i / n];
}

extern "C" int lk_mul_group_scale(const float * x, const float * s, float * out, int rows, int n) {
    if (trace_enabled()) trace_pending("lk_mul_group_scale");
    size_t total = (size_t) rows * n;
    int t = 256;
    k_mul_group_scale<<<(unsigned) ((total + t - 1) / t), t, 0, g_stream>>>(x, s, out, rows, n);
    CHECK(cudaGetLastError());
    return 0;
}

// PLE gate: s = (a[r] . b[r]) / sqrt(n); out[r] = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
__global__ void k_ple_gate(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int rows, int n) {
    extern __shared__ float s[];
    int r = blockIdx.x;
    const float * ar = a + (size_t) r * n;
    const float * br = b + (size_t) r * n;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += ar[i] * br[i];
    s[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < blockDim.x; ++i) total += s[i];
        float d = total / sqrtf((float) n);
        out[r] = 1.f / (1.f + __expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
}

extern "C" int lk_ple_gate(const float * a, const float * b, float * out, int rows, int n) {
    if (trace_enabled()) trace_pending("lk_ple_gate");
    k_ple_gate<<<rows, 256, 256 * sizeof(float), g_stream>>>(a, b, out, rows, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Depthwise causal conv over one sequence: rows [hist_rows history | T new] x[C],
// out[t,c] = sum_k w[c*K + k] * x[t - (K-1-k)*dilation, c] with history for negative t.
__global__ void k_conv1d(const float * __restrict__ x, const float * __restrict__ hist, const float * __restrict__ w, float * __restrict__ out,
                         int T, int hist_rows, int C, int K, int dilation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * C) return;
    int t = i / C, c = i % C;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        int src = t - (K - 1 - k) * dilation;
        float xv = (src >= 0) ? x[(size_t) src * C + c] : hist[(size_t)(hist_rows + src) * C + c];
        acc += w[c * K + k] * xv;
    }
    out[i] = acc;
}

// New history = last hist_rows rows of [old history | x]: padded row T + h
// (see k_conv1d layout) is x[T + h - hist_rows] when that is a new token, else
// the old history row T + h. One thread per column walks h upwards so a read
// of row T + h happens before that row is overwritten (T + h > h).
__global__ void k_conv1d_history(const float * __restrict__ x, float * __restrict__ hist, int T, int hist_rows, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int h = 0; h < hist_rows; ++h) {
        float v = (T + h >= hist_rows) ? x[(size_t)(T + h - hist_rows) * C + c] : hist[(size_t)(T + h) * C + c];
        hist[(size_t) h * C + c] = v;
    }
}

extern "C" int lk_conv1d(const float * x, const float * hist, const float * w, float * out, int T, int hist_rows, int C, int K, int dilation) {
    if (trace_enabled()) trace_pending("lk_conv1d");
    int t = 256;
    k_conv1d<<<(unsigned) (((size_t) T * C + t - 1) / t), t, 0, g_stream>>>(x, hist, w, out, T, hist_rows, C, K, dilation);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_conv1d_history(float * x, float * hist, int T, int hist_rows, int C) {
    if (trace_enabled()) trace_pending("lk_conv1d_history");
    // x is const; cast away for the shared signature
    int t = 256;
    k_conv1d_history<<<(unsigned) ((C + t - 1) / t), t, 0, g_stream>>>(x, hist, T, hist_rows, C);
    CHECK(cudaGetLastError());
    return 0;
}

// Gated DeltaNet over the tokens [t0, t1) of one sequence, one block per V head.
// q/k are [tokens, Hk*dk], v/g/beta [tokens, H*dv]; state [H, dv, dk] per request.
__global__ void k_gdn(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                      const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ state, float * __restrict__ out,
                      int t0, int t1, int k_heads, int heads, int dk, int dv, float scale) {
    extern __shared__ float sm[]; // dv deltas
    int h = blockIdx.x;
    int kh = h % k_heads;
    float * S = state + (size_t) h * dv * dk;
    for (int t = t0; t < t1; ++t) {
        const float * qt = q + (size_t)(t * k_heads + kh) * dk;
        const float * kt = k + (size_t)(t * k_heads + kh) * dk;
        const float * vt = v + (size_t)(t * heads + h) * dv;
        float decay = __expf(g[t * heads + h]);
        float b = beta[t * heads + h];
        // 1) decay the whole state
        for (int e = threadIdx.x; e < dv * dk; e += blockDim.x) S[e] *= decay;
        __syncthreads();
        // 2) delta from the decayed state, all rows before any update
        for (int j = threadIdx.x; j < dv; j += blockDim.x) {
            const float * row = S + (size_t) j * dk;
            float sum = 0.f;
            for (int i = 0; i < dk; ++i) sum += row[i] * kt[i];
            sm[j] = (vt[j] - sum) * b;
        }
        __syncthreads();
        // 3) rank-1 update and 4) output
        for (int j = threadIdx.x; j < dv; j += blockDim.x) {
            float *row = S + (size_t) j * dk;
            float d = sm[j];
            float o = 0.f;
            for (int i = 0; i < dk; ++i) {
                row[i] += kt[i] * d;
                o += row[i] * qt[i];
            }
            out[(size_t)(t * heads + h) * dv + j] = o * scale;
        }
        __syncthreads();
    }
}

// Gated DeltaNet, decode shape (dk % 128 == 0, dv % 8 == 0): every state row
// is independent (delta and update touch only row j), so one warp owns a row
// and keeps its 4 consecutive cells per lane in registers across the three
// phases: one load and one store per token instead of three passes.
__global__ void k_gdn_rows(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                           const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ state, float * __restrict__ out,
                           int t0, int t1, int k_heads, int heads, int dk, int dv, float scale) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int rows_per_block = blockDim.x / 32;
    int h = blockIdx.x / ((dv + rows_per_block - 1) / rows_per_block);
    int j = (blockIdx.x % ((dv + rows_per_block - 1) / rows_per_block)) * rows_per_block + warp;
    if (j >= dv) return;
    int kh = h % k_heads;
    const int chunks = dk / 128;
    float * S = state + (size_t) h * dv * dk + (size_t) j * dk;
    for (int t = t0; t < t1; ++t) {
        const float * qt = q + (size_t)(t * k_heads + kh) * dk;
        const float * kt = k + (size_t)(t * k_heads + kh) * dk;
        const float * vt = v + (size_t)(t * heads + h) * dv;
        float decay = __expf(g[t * heads + h]);
        float b = beta[t * heads + h];
        // phase 1 + 2: decay the row (in registers) and the delta
        float sum = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= chunks) break;
            float4 cell = *reinterpret_cast<const float4 *>(S + c * 128 + lane * 4);
            const float4 kk = *reinterpret_cast<const float4 *>(kt + c * 128 + lane * 4);
            cell.x *= decay; cell.y *= decay; cell.z *= decay; cell.w *= decay;
            sum += cell.x * kk.x + cell.y * kk.y + cell.z * kk.z + cell.w * kk.w;
            *reinterpret_cast<float4 *>(&S[c * 128 + lane * 4]) = cell;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        float d = (vt[j] - sum) * b;
        // phase 3 + 4: rank-1 update and output
        float o = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= chunks) break;
            float4 cell = *reinterpret_cast<const float4 *>(S + c * 128 + lane * 4);
            const float4 kk = *reinterpret_cast<const float4 *>(kt + c * 128 + lane * 4);
            const float4 qq = *reinterpret_cast<const float4 *>(qt + c * 128 + lane * 4);
            cell.x += kk.x * d; cell.y += kk.y * d; cell.z += kk.z * d; cell.w += kk.w * d;
            o += cell.x * qq.x + cell.y * qq.y + cell.z * qq.z + cell.w * qq.w;
            *reinterpret_cast<float4 *>(&S[c * 128 + lane * 4]) = cell;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
        if (lane == 0) out[(size_t)(t * heads + h) * dv + j] = o * scale;
    }
}

extern "C" int lk_gdn(const float * q, const float * k, const float * v, const float * g, const float * beta, float * state, float * out,
                      int t0, int t1, int k_heads, int heads, int dk, int dv) {
    if (trace_enabled()) trace_pending("lk_gdn");
    if (dk % 128 == 0 && dk <= 1024 && dv % 8 == 0) {
        int rows_per_block = 8;
        int blocks = heads * ((dv + rows_per_block - 1) / rows_per_block);
        k_gdn_rows<<<blocks, 32 * rows_per_block, 0, g_stream>>>(q, k, v, g, beta, state, out, t0, t1, k_heads, heads, dk, dv, rsqrtf((float) dk));
    } else {
        k_gdn<<<heads, 256, dv * sizeof(float), g_stream>>>(q, k, v, g, beta, state, out, t0, t1, k_heads, heads, dk, dv, rsqrtf((float) dk));
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Attention for head_dim up to 256: one block (head_dim threads = 8 warps) per
// (token, head); each warp scores one key position, 8 positions per tile.
__global__ void k_attention_hd(const float * __restrict__ q, const float * __restrict__ kc, const float * __restrict__ vc,
                               const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                               int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] partials, [8] dots, [head_dim] q
    float *part = sm;
    float *dots = sm + 8 * head_dim;
    float *qv = dots + 8;
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int *table = tables + seq * max_blocks;
    int kvh = h / (n_heads / n_kv_heads);
    float scale = rsqrtf((float) head_dim);
    qv[threadIdx.x] = q[((size_t) t * n_heads + h) * head_dim + threadIdx.x];
    float o = 0.f, m = -INFINITY, l = 0.f;
    __syncthreads();
    int per_lane = head_dim / 32;
    for (int base = 0; base <= pos; base += 8) {
        int p = base + warp;
        float dot = -INFINITY;
        if (p <= pos) {
            int slot = table[p / block_size] * block_size + p % block_size;
            const float *kr = kc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
            dot = 0.f;
            for (int j = 0; j < per_lane; ++j) {
                int d = lane * per_lane + j;
                dot += qv[d] * kr[d];
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) dots[warp] = dot * scale;
        }
        __syncwarp();
        if (p <= pos) {
            // the warp's lanes fetch the value row (8 consecutive dims each)
            int slot = table[p / block_size] * block_size + p % block_size;
            const float *vr = vc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
            for (int j = 0; j < per_lane; ++j) part[warp * head_dim + lane * per_lane + j] = vr[lane * per_lane + j];
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w <= pos) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = __expf(m - tile_max);
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w > pos) break;
            float pj = __expf(dots[w] - tile_max);
            o_new += pj * part[w * head_dim + threadIdx.x];
            l_new += pj;
        }
        o = o * alpha + o_new;
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    out[((size_t) t * n_heads + h) * head_dim + threadIdx.x] = o / l;
}

extern "C" int lk_attention_hd(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                               int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd");
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * head_dim + 8 + head_dim) * sizeof(float);
    k_attention_hd<<<grid, head_dim, smem, g_stream>>>(q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- elementwise helpers
__global__ void k_scale(const float * __restrict__ x, float * __restrict__ out, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] * s;
}
extern "C" int lk_scale(const float * x, float * out, float s, int n) {
    if (trace_enabled()) trace_pending("lk_scale");
    int t = 256;
    k_scale<<<(n + t - 1) / t, t, 0, g_stream>>>(x, out, s, n);
    CHECK(cudaGetLastError());
    return 0;
}

// g[t,h] = a_log[h] * softplus(alpha[t,h] + dt_bias[h])
__global__ void k_gdn_decay(const float * __restrict__ alpha, const float * __restrict__ dt, const float * __restrict__ al,
                            float * __restrict__ out, int rows, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * h) return;
    float v = alpha[i] + dt[i % h];
    out[i] = al[i % h] * (v > 20.f ? v : log1pf(__expf(v)));
}
extern "C" int lk_gdn_decay(const float * alpha, const float * dt, const float * al, float * out, int rows, int h) {
    if (trace_enabled()) trace_pending("lk_gdn_decay");
    int total = rows * h, t = 256;
    k_gdn_decay<<<(total + t - 1) / t, t, 0, g_stream>>>(alpha, dt, al, out, rows, h);
    CHECK(cudaGetLastError());
    return 0;
}

// out[t[i]*hidden + c] += contrib[i*hidden + c] over all tokens i
__global__ void k_scatter_add(const float * __restrict__ contrib, float * __restrict__ out, const int * __restrict__ t, int n_members, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n_members * hidden) return;
    int m = i / hidden, c = i % hidden;
    atomicAdd(out + (size_t) t[m] * hidden + c, contrib[i]);
}
extern "C" int lk_scatter_add(const float * contrib, float * out, const int * t, int n_members, int hidden) {
    if (trace_enabled()) trace_pending("lk_scatter_add");
    size_t total = (size_t) n_members * hidden;
    int th = 256;
    k_scatter_add<<<(unsigned) ((total + th - 1) / th), th, 0, g_stream>>>(contrib, out, t, n_members, hidden);
    CHECK(cudaGetLastError());
    return 0;
}

// Gather rows of a packed table on the device: out[i*cols..] = dequant(row ids[i])
__global__ void k_gather_q8_0(const uint8_t * __restrict__ table, const int * __restrict__ ids, float * __restrict__ out, int n_rows, int cols) {
    // one block per gathered row, 256 threads; Q8_0 block = 32 values
    int r = blockIdx.x;
    const uint8_t * src = table + (size_t) ids[r] * (cols / 32) * 34;
    float * o = out + (size_t) r * cols;
    for (int b = threadIdx.x; b < cols / 32; b += blockDim.x) {
        const uint8_t * blk = src + b * 34;
        // exact f16 -> f32 (embedding rows can carry denormal scales)
        unsigned short h = (unsigned short)(blk[0] | (blk[1] << 8));
        unsigned int sign = (unsigned int)(h >> 15) << 31;
        unsigned int ex = (h >> 10) & 0x1f;
        unsigned int fr = h & 0x3ff;
        unsigned int bits = (ex == 0)
            ? __float_as_uint((sign ? -1.0f : 1.0f) * (float) fr * 5.9604644775390625e-8f)
            : sign | ((ex + 112) << 23) | (fr << 13);
        float d = __uint_as_float(bits);
        for (int j = 0; j < 32; ++j) o[b * 32 + j] = d * (float) (signed char) blk[2 + j];
    }
}
extern "C" int lk_gather_q8_0(const uint8_t * table, const int * ids, float * out, int n_rows, int cols) {
    if (trace_enabled()) trace_pending("lk_gather_q8_0");
    k_gather_q8_0<<<n_rows, 256, 0, g_stream>>>(table, ids, out, n_rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- fused MoE (decode)
// Lane-parallel partial dot of x[k] with one packed weight row.
__device__ __forceinline__ float row_partial(int dtype, const float * __restrict__ x, const uint8_t * __restrict__ wr, int k, int lane) {
    float acc = 0.f;
    if (dtype == 8) { // Q8_0
        for (int b = 0; b < k / 32; ++b) {
            const uint8_t * blk = wr + b * 34;
            float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            acc += x[b * 32 + lane] * (float) ((int8_t) blk[2 + lane]) * d;
        }
        return acc;
    }
    // Q4_K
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
            uint8_t q0 = qs[j * 32 + lane];
            float wlo = (float) (q0 & 0x0f) * (d * sc0) - (dmin * m0);
            float whi = (float) (q0 >> 4) * (d * sc1) - (dmin * m1);
            int base = b * 256 + j * 64;
            acc += x[base + lane] * wlo + x[base + 32 + lane] * whi;
        }
    }
    return acc;
}

__device__ __forceinline__ size_t row_stride(int dtype, int k) {
    return dtype == 8 ? (size_t)(k / 32) * 34 : (size_t)(k / 256) * 144;
}

// One Q8_0 row against x (x in shared memory): lane covers 4 consecutive
// quants of a 128-element tile (aligned 4-byte reads).
__device__ __forceinline__ float row_q8_0(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    const int nb = k / 32;
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32;
    float acc = 0.f;
    for (int t = 0; t < k; t += 128) {
        const float4 xv = *reinterpret_cast<const float4 *>(sx + t + e0);
        const size_t bi = (size_t)(t / 32 + blk) * 34;
        uint q = unaligned_uint4(wr + bi + 2 + off);
        const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
        const float d = f16_to_f32((uint16_t)(wr[bi] | (wr[bi + 1] << 8)));
        acc += (qq[0] * xv.x + qq[1] * xv.y + qq[2] * xv.z + qq[3] * xv.w) * d;
    }
    return acc;
}

// One Q4_K row against x (x in shared memory): lane reads 4 consecutive quant
// bytes of a 256-element block (8 quants: 4 low-nibble of group 2j, 4
// high-nibble of group 2j + 1, j = lane / 8) with one 4-byte load.
__device__ __forceinline__ float row_q4_k(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    const int nb = k / 256;
    const int i0 = lane * 4;          // first byte of this lane within a block
    const int j = i0 / 32;            // 64-element pair index
    const int ip = i0 % 32;           // byte index within the pair
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * 144;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        uint8_t sc0, m0, sc1, m1;
        scale_min_k4(2 * j, blk + 4, &sc0, &m0);
        scale_min_k4(2 * j + 1, blk + 4, &sc1, &m1);
        const float lo_s = d * (float) sc0, hi_s = d * (float) sc1;
        const float lo_m = dmin * (float) m0, hi_m = dmin * (float) m1;
        uint q = unaligned_uint4(blk + 16 + i0);
        const uint8_t * qq = reinterpret_cast<const uint8_t *>(&q);
        const int base = b * 256 + j * 64;
        const float4 xa = *reinterpret_cast<const float4 *>(sx + base + ip);
        const float4 xb = *reinterpret_cast<const float4 *>(sx + base + 32 + ip);
        acc += ((float) (qq[0] & 0x0f) * lo_s - lo_m) * xa.x + ((float) (qq[1] & 0x0f) * lo_s - lo_m) * xa.y
             + ((float) (qq[2] & 0x0f) * lo_s - lo_m) * xa.z + ((float) (qq[3] & 0x0f) * lo_s - lo_m) * xa.w
             + ((float) (qq[0] >> 4) * hi_s - hi_m) * xb.x + ((float) (qq[1] >> 4) * hi_s - hi_m) * xb.y
             + ((float) (qq[2] >> 4) * hi_s - hi_m) * xb.z + ((float) (qq[3] >> 4) * hi_s - hi_m) * xb.w;
    }
    return acc;
}

__device__ __forceinline__ float row_fast(int dtype, const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    return dtype == 8 ? row_q8_0(sx, wr, k, lane) : row_q4_k(sx, wr, k, lane);
}

// act[s][r] = silu(g) * u with g = Wg_s[r] . x, u = Wu_s[r] . x. x in shared
// memory; selection s == n_routed_sel (the last one) is the shared expert,
// whose weights may use another dtype.
__global__ void k_moe_gate_up(const float * __restrict__ x, const uint8_t * const * __restrict__ wg, const uint8_t * const * __restrict__ wu,
                              const int * __restrict__ ids, float * __restrict__ act, int dtype, int k, int ffn, int n_routed_sel,
                              const uint8_t * __restrict__ sg, const uint8_t * __restrict__ su, int sdtype) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= ffn) return;
    int lane = threadIdx.x % 32;
    int s = blockIdx.y;
    bool shared = s >= n_routed_sel;
    int dt = shared ? sdtype : dtype;
    const uint8_t * pg = shared ? sg : wg[ids[s]];
    const uint8_t * pu = shared ? su : wu[ids[s]];
    size_t rs = row_stride(dt, k);
    float g = warp_sum(row_fast(dt, sx, pg + (size_t) row * rs, k, lane));
    float u = warp_sum(row_fast(dt, sx, pu + (size_t) row * rs, k, lane));
    if (lane == 0) act[(size_t) s * ffn + row] = (g / (1.f + __expf(-g))) * u;
}

// out[r] += w_s * (Wd_s[r] . act[s]); act[s] (k floats) in shared memory.
__global__ void k_moe_down(const uint8_t * const * __restrict__ wd, const float * __restrict__ act, const float * __restrict__ weights,
                           const int * __restrict__ ids, float * __restrict__ out, int dtype, int k, int hidden, int n_routed_sel,
                           const uint8_t * __restrict__ sd, int sdtype) {
    extern __shared__ float sx[];
    {
        const float * a = act + (size_t) blockIdx.y * k;
        for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = a[i];
    }
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= hidden) return;
    int lane = threadIdx.x % 32;
    int s = blockIdx.y;
    bool shared = s >= n_routed_sel;
    int dt = shared ? sdtype : dtype;
    const uint8_t * pd = shared ? sd : wd[ids[s]];
    size_t rs = row_stride(dt, k);
    float v = warp_sum(row_fast(dt, sx, pd + (size_t) row * rs, k, lane));
    if (lane == 0) atomicAdd(out + row, v * weights[s]);
}

extern "C" int lk_moe_gate_up(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const int * ids, float * act, int dtype, int k, int ffn, int n_sel,
                               int n_routed_sel, const uint8_t * sg, const uint8_t * su, int sdtype) {
    if (trace_enabled()) trace_pending("lk_moe_gate_up");
    dim3 grid((ffn + 7) / 8, n_sel);
    k_moe_gate_up<<<grid, 256, k * sizeof(float), g_stream>>>(x, wg, wu, ids, act, dtype, k, ffn, n_routed_sel, sg, su, sdtype);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_down(const uint8_t * const * wd, const float * act, const float * weights, const int * ids, float * out, int dtype, int k, int hidden, int n_sel,
                           int n_routed_sel, const uint8_t * sd, int sdtype) {
    if (trace_enabled()) trace_pending("lk_moe_down");
    dim3 grid((hidden + 7) / 8, n_sel);
    k_moe_down<<<grid, 256, k * sizeof(float), g_stream>>>(wd, act, weights, ids, out, dtype, k, hidden, n_routed_sel, sd, sdtype);
    CHECK(cudaGetLastError());
    return 0;
}

// Device top-k softmax for one router row: ids[n] (int32) and weights[n]
// (f32). Parallel arg-max: one thread per expert, warp then block reduction,
// `kk` rounds. With a shared-gate logit, one extra selection (index
// `shared_id`, weight sigmoid(logit)) is appended for the shared expert.
__global__ void k_topk_softmax(const float * __restrict__ logits, int n_experts, int kk, int normalize, int * __restrict__ ids, float * __restrict__ weights,
                               const float * __restrict__ shared_logit, int shared_id) {
    extern __shared__ float sm[]; // logits copy, then 8 warp-best values
    float * wb = sm + n_experts;   // 8 floats + 8 ints
    int * wi = reinterpret_cast<int *>(wb + 8);
    for (int i = threadIdx.x; i < n_experts; i += blockDim.x) sm[i] = logits[i];
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
    float maxv = -INFINITY;
    for (int i = threadIdx.x; i < n_experts; i += blockDim.x) maxv = fmaxf(maxv, sm[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) maxv = fmaxf(maxv, __shfl_xor_sync(0xffffffffu, maxv, off));
    if (lane == 0) wb[warp] = maxv;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w2 = 1; w2 < nwarps; ++w2) maxv = fmaxf(maxv, wb[w2]);
        wb[0] = maxv;
    }
    __syncthreads();
    maxv = wb[0];
    float total = 0.f;
    int chosen[16];
    float vals[16];
    for (int j = 0; j < kk; ++j) {
        // best (value, index) across the block
        float bv = -INFINITY;
        int bi = -1;
        for (int i = threadIdx.x; i < n_experts; i += blockDim.x) {
            if (sm[i] > bv) { bv = sm[i]; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wb[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            bv = wb[0]; bi = wi[0];
            for (int w2 = 1; w2 < nwarps; ++w2) {
                if (wb[w2] > bv || (wb[w2] == bv && wi[w2] < bi)) { bv = wb[w2]; bi = wi[w2]; }
            }
            sm[bi] = -INFINITY;
            chosen[j] = bi;
            vals[j] = __expf(bv - maxv);
            total += vals[j];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int j = 0; j < kk; ++j) {
            ids[j] = chosen[j];
            weights[j] = normalize ? vals[j] / total : vals[j];
        }
        if (shared_logit) {
            ids[kk] = shared_id;
            weights[kk] = 1.f / (1.f + __expf(-shared_logit[0]));
        }
    }
}

// Shared expert gate logit for one token (w . x), one block; the top-k
// kernel applies the sigmoid.
__global__ void k_shared_gate(const float * __restrict__ x, const float * __restrict__ w, int k, float * __restrict__ out) {
    float acc = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) acc += x[i] * w[i];
    __shared__ float red[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < 8; ++j) acc += red[j];
        out[0] = acc;
    }
}
extern "C" int lk_shared_gate(const float * x, const float * w, int k, float * out) {
    k_shared_gate<<<1, 256, 0, g_stream>>>(x, w, k, out);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_topk_softmax(const float * logits, int n_experts, int kk, int normalize, int * ids, float * weights,
                                const float * shared_logit, int shared_id) {
    if (trace_enabled()) trace_pending("lk_topk_softmax");
    k_topk_softmax<<<1, 256, (n_experts + 16) * sizeof(float), g_stream>>>(logits, n_experts, kk, normalize, ids, weights, shared_logit, shared_id);
    CHECK(cudaGetLastError());
    return 0;
}

// Fill with a constant (replaces synchronous cudaMemset on the hot path).
__global__ void k_fill(float * __restrict__ out, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = v;
}
extern "C" int lk_fill(float * out, float v, int n) {
    if (trace_enabled()) trace_pending("lk_fill");
    int t = 256;
    k_fill<<<(n + t - 1) / t, t, 0, g_stream>>>(out, v, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Device-side timing of the fused MoE kernels (trace mode only).
extern "C" int lk_moe_timed(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const uint8_t * const * wd,
                            const float * router, int n_experts, int kk, int normalize, int dtype, int k, int ffn, int hidden, float * out,
                            float * ms_topk, float * ms_gate_up, float * ms_down) {
    if (trace_enabled()) trace_pending("lk_moe_timed");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    int * ids = nullptr;
    float * w = nullptr;
    float * act = nullptr;
    cudaMalloc(&ids, kk * 4);
    cudaMalloc(&w, kk * 4);
    cudaMalloc(&act, (size_t) kk * ffn * 4);
    cudaEventRecord(a);
    k_topk_softmax<<<1, 256, n_experts * sizeof(float), g_stream>>>(router, n_experts, kk, normalize, ids, w, nullptr, -1);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms_topk, a, b);
    cudaEventRecord(a);
    k_moe_gate_up<<<dim3((ffn + 7) / 8, kk), 256, k * sizeof(float), g_stream>>>(x, wg, wu, ids, act, dtype, k, ffn, kk, nullptr, nullptr, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms_gate_up, a, b);
    cudaEventRecord(a);
    k_fill<<<(hidden + 255) / 256, 256, 0, g_stream>>>(out, 0.f, hidden);
    k_moe_down<<<dim3((hidden + 7) / 8, kk), 256, k * sizeof(float), g_stream>>>(wd, act, w, ids, out, dtype, k, hidden, kk, nullptr, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms_down, a, b);
    cudaFree(ids);
    cudaFree(w);
    cudaFree(act);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}

// Split [rows, cols] into [rows, a] and [rows, cols - a] (device copies).
__global__ void k_split_cols(const float * __restrict__ x, float * __restrict__ l, float * __restrict__ r, int rows, int cols, int a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int c = i % cols;
    float v = x[i];
    int row = i / cols;
    if (c < a) l[row * a + c] = v;
    else r[row * (cols - a) + (c - a)] = v;
}
extern "C" int lk_split_cols(const float * x, float * l, float * r, int rows, int cols, int a) {
    if (trace_enabled()) trace_pending("lk_split_cols");
    int t = 256;
    k_split_cols<<<(rows * cols + t - 1) / t, t, 0, g_stream>>>(x, l, r, rows, cols, a);
    CHECK(cudaGetLastError());
    return 0;
}

// out[t, g, :] = x[t, :] for every group g.
__global__ void k_repeat_groups(const float * __restrict__ x, float * __restrict__ out, int rows, int groups, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups * n) return;
    int gn = groups * n;
    out[i] = x[(i / gn) * n + i % n];
}
extern "C" int lk_repeat_groups(const float * x, float * out, int rows, int groups, int n) {
    if (trace_enabled()) trace_pending("lk_repeat_groups");
    int t = 256;
    k_repeat_groups<<<(rows * groups * n + t - 1) / t, t, 0, g_stream>>>(x, out, rows, groups, n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_gemv_q8_0_m1(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n, int rpw) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    const int nb = k / 32;
    int row = blockIdx.x * (blockDim.x / 32) * rpw + warp * rpw;
    const bool live = row < n;
    const int rows = live ? min(rpw, n - row) : 0;
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32; // multiple of 4
    // the input row is read straight from L2 (no shared staging, no barrier)
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < k && live; t += 128) {
        const float4 xv = *reinterpret_cast<const float4 *>(x + t + e0);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rows) {
                const uint8_t * wr = w + (size_t)(row + r) * nb * 34;
                const size_t bi = (size_t)(t / 32 + blk) * 34;
                uint q = unaligned_uint4(wr + bi + 2 + off);
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                const float dot = qq[0] * xv.x + qq[1] * xv.y + qq[2] * xv.z + qq[3] * xv.w;
                const float d = f16_to_f32((uint16_t)(wr[bi] | (wr[bi + 1] << 8)));
                acc[r] += dot * d;
            }
        }
    }
    if (!live) return;
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
        for (int r = 0; r < rows; ++r) out[row + r] = acc[r];
    }
}

extern "C" int lk_cuda_gemv_q8_0_m1(const float * x, const uint8_t * w, float * out, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0_m1");
    int warps = 8;
    // few rows: fewer rows per warp so more blocks cover the GPU
    int rpw = n <= 2048 ? 1 : (n <= 4096 ? 2 : 4);
    if (getenv("LK_RPW")) rpw = atoi(getenv("LK_RPW"));
    if (getenv("LK_WARPS")) warps = atoi(getenv("LK_WARPS"));
    int rows_per_block = warps * rpw;
    k_gemv_q8_0_m1<<<(n + rows_per_block - 1) / rows_per_block, 32 * warps, 0, g_stream>>>(x, w, out, k, n, rpw);
    CHECK(cudaGetLastError());
    return 0;
}

// Decode GEMV (m = 1) for f32 weights: one warp per four rows, each lane
// reading four consecutive weights (float4).
__global__ void k_gemv_f32_m1(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int k, int n) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int row = blockIdx.x * (blockDim.x / 32) * 4 + warp * 4;
    if (row >= n) return;
    const int rows = min(4, n - row);
    const int e0 = lane * 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < k; t += 128) {
        const int e = t + e0;
        if (e < k) {
            const float4 xv = *reinterpret_cast<const float4 *>(sx + e);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rows) {
                    const float4 wv = *reinterpret_cast<const float4 *>(w + (size_t)(row + r) * k + e);
                    acc[r] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
        for (int r = 0; r < rows; ++r) out[row + r] = acc[r];
    }
}

extern "C" int lk_cuda_gemv_f32_m1(const float * x, const float * w, float * out, int k, int n) {
    k_gemv_f32_m1<<<(n + 31) / 32, 256, k * sizeof(float), g_stream>>>(x, w, out, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Decode GEMV for tall-skinny outputs (n <= 1024, large k): each row is split
// over 4 warps along k so the whole GPU works on a 260-row matrix.
__global__ void k_gemv_q8_0_m1_split(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    extern __shared__ float sx[];            // k floats
    __shared__ float partial[8][4];           // per warp, per row quarter
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;              // 0..7: warp = row_in_block * 4 + quarter
    int rib = warp / 4, quarter = warp % 4;
    int row = blockIdx.x * 2 + rib;
    if (row < n) {
        const int nb = k / 32;
        const uint8_t * wr = w + (size_t) row * nb * 34;
        // this warp covers blocks [quarter * nb / 4, (quarter + 1) * nb / 4)
        const int b_begin = quarter * (nb / 4);
        const int b_end = (quarter == 3) ? nb : (quarter + 1) * (nb / 4);
        const int e0 = lane * 4;
        const int blk = e0 / 32;
        const int off = e0 % 32;
        float acc = 0.f;
        for (int t = b_begin * 32; t < b_end * 32; t += 128) {
            const int e = t + e0;
            if (e < b_end * 32) {
                const float4 xv = *reinterpret_cast<const float4 *>(sx + e);
                const size_t bi = (size_t)(t / 32 + blk) * 34;
                const float d = f16_to_f32((uint16_t)(wr[bi] | (wr[bi + 1] << 8)));
                uint q = unaligned_uint4(wr + bi + 2 + off);
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                acc += (qq[0] * xv.x + qq[1] * xv.y + qq[2] * xv.z + qq[3] * xv.w) * d;
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) partial[rib][quarter] = acc;
    }
    __syncthreads();
    if (quarter == 0 && lane == 0 && row < n) {
        out[row] = partial[rib][0] + partial[rib][1] + partial[rib][2] + partial[rib][3];
    }
}

extern "C" int lk_cuda_gemv_q8_0_m1_split(const float * x, const uint8_t * w, float * out, int k, int n) {
    k_gemv_q8_0_m1_split<<<(n + 1) / 2, 256, k * sizeof(float), g_stream>>>(x, w, out, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Micro-benchmark: time N launches of the decode Q8_0 GEMV (trace aid).
extern "C" int lk_cuda_bench_gemv_q8_0(const float * x, const uint8_t * w, float * out, int k, int n, int iters, float * ms) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) lk_cuda_gemv_q8_0_m1(x, w, out, k, n);
    cudaStreamSynchronize(g_stream);
    cudaEventRecord(a, g_stream);
    for (int i = 0; i < iters; ++i) lk_cuda_gemv_q8_0_m1(x, w, out, k, n);
    cudaEventRecord(b, g_stream);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms, a, b);
    *ms /= iters;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}

// ---------------------------------------------------------------- repacked Q8_0 (dense decode)
// Four Q8_0 blocks as one 144-byte group: [qs x4 (128 B, 16-byte aligned)]
// [d x4 (8 B)] [pad (8 B)], so a lane reads 16 quants with one int4 load.
__global__ void k_gemv_q8_0r(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    const int ng = k / 128; // 4-block groups per row
    int row = blockIdx.x * (blockDim.x / 32) * 8 + warp * 8;
    if (row >= n) return;
    const int rows = min(8, n - row);
    // per iteration the warp covers 4 groups (512 elements): lanes 8g..8g+7
    // read group g, lane L covering quants [16 (L % 8), +16) of block (L % 8) / 2
    const int qoff = (lane % 8) * 16;
    const int db = (lane % 8) / 2;
    const int gdb = lane / 8;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.f;
    for (int g = 0; g < ng; g += 4) {
        const int e = g * 128 + lane * 16;
        const bool live = g + gdb < ng; // ng may not be a multiple of 4
        float4 xa = {0.f, 0.f, 0.f, 0.f}, xb = xa, xc = xa, xd = xa;
        if (live) {
            xa = *reinterpret_cast<const float4 *>(sx + e);
            xb = *reinterpret_cast<const float4 *>(sx + e + 4);
            xc = *reinterpret_cast<const float4 *>(sx + e + 8);
            xd = *reinterpret_cast<const float4 *>(sx + e + 12);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < rows && live) {
                const uint8_t * grp = w + ((size_t)(row + r) * ng + g + gdb) * 144;
                const int4 q = *reinterpret_cast<const int4 *>(grp + qoff);
                const float d = f16_to_f32((uint16_t)(grp[128 + 2 * db] | (grp[129 + 2 * db] << 8)));
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s += (float) qq[i] * (&xa.x)[i] + (float) qq[4 + i] * (&xb.x)[i]
                       + (float) qq[8 + i] * (&xc.x)[i] + (float) qq[12 + i] * (&xd.x)[i];
                }
                acc[r] += s * d;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
        for (int r = 0; r < rows; ++r) out[row + r] = acc[r];
    }
}

extern "C" int lk_cuda_gemv_q8_0r(const float * x, const uint8_t * w, float * out, int k, int n) {
    int warps = 4; // 8 rows per warp
    k_gemv_q8_0r<<<(n + warps * 8 - 1) / (warps * 8), 32 * warps, k * sizeof(float), g_stream>>>(x, w, out, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Dequantize repacked Q8_0 rows to f32 (prefill path): one thread per block.
__global__ void k_dequant_rows_q8_0r(const uint8_t * __restrict__ src, float * __restrict__ out, int rows, int k) {
    int nb = k / 32;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    int r = i / nb, b = i % nb;
    const uint8_t * grp = src + ((size_t) r * (nb / 4) + b / 4) * 144;
    const float d = f16_to_f32((uint16_t)(grp[128 + 2 * (b % 4)] | (grp[129 + 2 * (b % 4)] << 8)));
    const uint8_t * q = grp + (b % 4) * 32;
    float * o = out + (size_t) r * k + b * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = (float) ((int8_t) q[j]) * d;
}
extern "C" int lk_dequant_rows_q8_0r(const uint8_t * src, float * out, int rows, int k) {
    int total = rows * (k / 32), t = 256;
    k_dequant_rows_q8_0r<<<(total + t - 1) / t, t, 0, g_stream>>>(src, out, rows, k);
    CHECK(cudaGetLastError());
    return 0;
}
extern "C" int lk_cuda_bench_gemv_q8_0r(const float * x, const uint8_t * w, float * out, int k, int n, int iters, float * ms) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) lk_cuda_gemv_q8_0r(x, w, out, k, n);
    cudaStreamSynchronize(g_stream);
    cudaEventRecord(a, g_stream);
    for (int i = 0; i < iters; ++i) lk_cuda_gemv_q8_0r(x, w, out, k, n);
    cudaEventRecord(b, g_stream);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms, a, b);
    *ms /= iters;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}

// ---------------------------------------------------------------- fused projections
// Several Q8_0 projections of the same input row in one launch: up to four
// matrices with the same k. Blocks are assigned to matrices in chunks of 32
// rows; the body is the decode GEMV (4 rows per warp). The pointers travel
// as kernel arguments, so a captured graph keeps them.
__global__ void k_gemv_q8_0_multi(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                  const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                  float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                  int n0, int n1, int n2, int n3, int nmat, int k) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const uint8_t * wptr[4] = {w0, w1, w2, w3};
    float * optr[4] = {o0, o1, o2, o3};
    const int ns[4] = {n0, n1, n2, n3};
    // rows per warp by matrix height (as in the single GEMV)
    int rpw[4];
    int bb[5];
    bb[0] = 0;
    for (int i = 0; i < 4; ++i) {
        rpw[i] = i < nmat ? (ns[i] <= 2048 ? 1 : 4) : 1;
        bb[i + 1] = bb[i] + (i < nmat ? (ns[i] + 8 * rpw[i] - 1) / (8 * rpw[i]) : 0);
    }
    int b = blockIdx.x;
    int mi = 0;
    while (mi + 1 < nmat && b >= bb[mi + 1]) ++mi;
    int row0 = (b - bb[mi]) * (blockDim.x / 32) * rpw[mi] + (threadIdx.x / 32) * rpw[mi];
    const int n = ns[mi];
    if (row0 >= n) return;
    const uint8_t * w = wptr[mi];
    float * out = optr[mi];
    int lane = threadIdx.x % 32;
    const int nb = k / 32;
    const int rows = min(rpw[mi], n - row0);
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < k; t += 128) {
        const int e = t + e0;
        const float4 xv = *reinterpret_cast<const float4 *>(sx + e);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rows) {
                const uint8_t * wr = w + (size_t)(row0 + r) * nb * 34;
                const size_t bi = (size_t)(t / 32 + blk) * 34;
                uint q = unaligned_uint4(wr + bi + 2 + off);
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                const float dot = qq[0] * xv.x + qq[1] * xv.y + qq[2] * xv.z + qq[3] * xv.w;
                const float d = f16_to_f32((uint16_t)(wr[bi] | (wr[bi + 1] << 8)));
                acc[r] += dot * d;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (lane == 0) {
        for (int r = 0; r < rows; ++r) out[row0 + r] = acc[r];
    }
}

extern "C" int lk_cuda_gemv_q8_0_multi(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                       float * o0, float * o1, float * o2, float * o3, int n0, int n1, int n2, int n3, int nmat, int k, int blocks) {
    k_gemv_q8_0_multi<<<blocks, 256, k * sizeof(float), g_stream>>>(
        x, w0, nmat > 1 ? w1 : w0, nmat > 2 ? w2 : w0, nmat > 3 ? w3 : w0,
        o0, nmat > 1 ? o1 : o0, nmat > 2 ? o2 : o0, nmat > 3 ? o3 : o0,
        n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0, nmat, k);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- device sampling
// Many blocks per row. mode 0: argmax. mode 1: Gumbel-max of logits / T
// (exact multinomial sampling; shift-free, so no max pass is needed) with
// hash-based uniforms from (seed, index). Each block folds its best
// (value, index) into one 64-bit key and keeps the maximum with an atomic;
// the host decodes the key.
__device__ __forceinline__ unsigned long long sample_key(float v, int idx) {
    // monotonic integer for the float (handles negatives), index inverted so
    // a larger key prefers the smaller index on ties
    unsigned int u = __float_as_uint(v);
    unsigned int mono = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) mono << 32) | (unsigned long long)(~(unsigned int) idx);
}

__global__ void k_sample(const float * __restrict__ logits, int cols, int mode, float temperature, unsigned long long seed,
                         unsigned long long * __restrict__ keys) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
    int r = blockIdx.y;
    const float * row = logits + (size_t) r * cols;
    float best = -INFINITY;
    int idx = -1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        float v;
        if (mode == 0) {
            v = row[i];
        } else {
            unsigned long long h = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long) (i + 1));
            h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 32; h *= 0x94D049BB133111EBULL; h ^= h >> 31;
            float u = (float) ((h >> 40) * (1.0f / 16777216.0f));
            u = fminf(fmaxf(u, 1e-7f), 1.f - 1e-7f);
            v = row[i] / temperature + __logf(-__logf(u));
        }
        if (v > best) { best = v; idx = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, off);
        int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w2 = 1; w2 < nwarps; ++w2) {
            if (bv[w2] > best || (bv[w2] == best && bi[w2] < idx)) { best = bv[w2]; idx = bi[w2]; }
        }
        if (idx >= 0) atomicMax(keys + r, sample_key(best, idx));
    }
}

extern "C" int lk_cuda_sample(const float * logits, int rows, int cols, int mode, float temperature, unsigned long long seed,
                              unsigned long long * keys) {
    // keys must be zeroed by the caller; the largest key holds the answer
    dim3 grid((cols + 2047) / 2048, rows);
    k_sample<<<grid, 256, 0, g_stream>>>(logits, cols, mode, temperature, seed, keys);
    CHECK(cudaGetLastError());
    return 0;
}


// ---------------------------------------------------------------- fused hc mixer
// Hyper-connection mixer, first half, decode (one token): xn = rmsnorm(res)
// per group (gamma), lo = silu((xn . W_down[r]) * inv_hc) for rows < n_lo,
// inject = (xn . W_inject[r]) * inv_hc for the rest. W is the merged
// [down | inject] matrix [n_lo + hc, hc * n]; k is split over 4 warps per row.
__global__ void k_hc_down(const float * __restrict__ res, const float * __restrict__ gamma, const uint8_t * __restrict__ w,
                          float * __restrict__ xn, float * __restrict__ lo, float * __restrict__ inject,
                          int n, int groups, int n_lo, float eps, float inv_hc) {
    extern __shared__ float sx[]; // res -> xn (k floats); gamma stays in global (L2)
    const int k = n * groups;
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = res[i];
    __syncthreads();
    // per-group mean square, one warp per group
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float ms[32];
    if (warp < groups) {
        float s = 0.f;
        for (int i = lane; i < n; i += 32) s += sx[warp * n + i] * sx[warp * n + i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) ms[warp] = rsqrtf(s / n + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = sx[i] * ms[i / n] * gamma[i];
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) xn[i] = sx[i];
    // split-k GEMV: warp = row_in_block * 4 + quarter, 2 rows per block
    int rib = warp / 4, quarter = warp % 4;
    int row = blockIdx.x * 2 + rib;
    const int nb = k / 32;
    const uint8_t * wr = w + (size_t) row * nb * 34;
    const int b_begin = quarter * (nb / 4);
    const int b_end = (quarter == 3) ? nb : (quarter + 1) * (nb / 4);
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32;
    float acc = 0.f;
    {
        for (int t = b_begin * 32; t < b_end * 32; t += 128) {
            const int e = t + e0;
            if (e < b_end * 32) {
                const float4 xv = *reinterpret_cast<const float4 *>(sx + e);
                const size_t bi = (size_t)(t / 32 + blk) * 34;
                uint q = unaligned_uint4(wr + bi + 2 + off);
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                const float d = f16_to_f32((uint16_t)(wr[bi] | (wr[bi + 1] << 8)));
                acc += (qq[0] * xv.x + qq[1] * xv.y + qq[2] * xv.z + qq[3] * xv.w) * d;
            }
        }
    }
    __shared__ float partial[8][4];
    acc = warp_sum(acc);
    if (lane == 0) partial[rib][quarter] = acc;
    __syncthreads();
    if (quarter == 0 && lane == 0) {
        float v = (partial[rib][0] + partial[rib][1] + partial[rib][2] + partial[rib][3]) * inv_hc;
        if (row < n_lo) lo[row] = v / (1.f + __expf(-v));
        else inject[row - n_lo] = v;
    }
}

extern "C" int lk_hc_down(const float * res, const float * gamma, const uint8_t * w, float * xn, float * lo, float * inject,
                          int n, int groups, int n_lo, int n_inject, float eps, float inv_hc) {
    int rows = n_lo + n_inject;
    size_t smem = (size_t) n * groups * sizeof(float);
    k_hc_down<<<(rows + 1) / 2, 256, smem, g_stream>>>(res, gamma, w, xn, lo, inject, n, groups, n_lo, eps, inv_hc);
    CHECK(cudaGetLastError());
    return 0;
}

// Second half: mixed[i] = mean over groups g of xn[g, i] * sigmoid(gate[g, i])
// (one output per column, `n` columns).
__global__ void k_sigmoid_mul_mean(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ out, int groups, int n, float inv_groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int g = 0; g < groups; ++g) {
        size_t idx = (size_t) g * n + i;
        s += xn[idx] / (1.f + __expf(-gate[idx]));
    }
    out[i] = s * inv_groups;
}
extern "C" int lk_sigmoid_mul_mean(const float * xn, const float * gate, float * out, int groups, int n) {
    int t = 256;
    k_sigmoid_mul_mean<<<(n + t - 1) / t, t, 0, g_stream>>>(xn, gate, out, groups, n, 1.f / groups);
    CHECK(cudaGetLastError());
    return 0;
}

// Streaming-read benchmark (trace aid): sum 16-byte loads over `bytes`.
__global__ void k_stream_read(const uint4 * __restrict__ src, size_t n4, float * __restrict__ out) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    if (i < n4) {
        uint4 v = src[i];
        acc = v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = 1.f;
}
extern "C" int lk_cuda_stream_read(const void * src, size_t bytes, int iters, float * ms) {
    size_t n4 = bytes / 16;
    int t = 256;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaDeviceSynchronize();
    cudaEventRecord(a, g_stream);
    for (int i = 0; i < iters; ++i) k_stream_read<<<(unsigned) ((n4 + t - 1) / t), t, 0, g_stream>>>((const uint4 *) src, n4, ms);
    cudaEventRecord(b, g_stream);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms, a, b);
    *ms /= iters;
    cudaEventDestroy(a); cudaEventDestroy(b);
    return 0;
}

// ---------------------------------------------------------------- Hy4-flash MLA
// Absorbed query: q_abs[t, h, :] (kv_lora) = wk_b[h] (kv_lora x nope) . q_nope[t, h, :] (nope),
// followed by the roped part: out[t, h, 0..kv_lora) = q_abs, out[t, h, kv_lora..kv_lora+rope) = q_pe.
__global__ void k_mla_absorb(const float * __restrict__ q, const float * __restrict__ wkb, float * __restrict__ out,
                             int n_heads, int nope, int kv_lora, int rope) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int key_mla = nope + rope;
    const float *qh = q + ((size_t) t * n_heads + h) * key_mla;
    const float *w = wkb + ((size_t) h * kv_lora) * nope; // [kv_lora][nope], row-major
    float *o = out + ((size_t) t * n_heads + h) * (kv_lora + rope);
    __shared__ float sq[256];
    for (int i = threadIdx.x; i < nope; i += blockDim.x) sq[i] = qh[i];
    __syncthreads();
    for (int r = threadIdx.x; r < kv_lora; r += blockDim.x) {
        float acc = 0.f;
        const float *wr = w + (size_t) r * nope;
        #pragma unroll 4
        for (int i = 0; i < nope; ++i) acc += wr[i] * sq[i];
        o[r] = acc;
    }
    for (int i = threadIdx.x; i < rope; i += blockDim.x) o[kv_lora + i] = qh[nope + i];
}

extern "C" int lk_mla_absorb(const float * q, const float * wkb, float * out, int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_mla_absorb");
    dim3 grid(n_tokens, n_heads);
    k_mla_absorb<<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, nope, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

// Value up-projection after the latent attention: out[t, h, :] (value_mla) = wv_b[h] (value_mla x kv_lora) . attn[t, h, :] (kv_lora)
__global__ void k_mla_vproj(const float * __restrict__ a, const float * __restrict__ wvb, float * __restrict__ out,
                            int n_heads, int value_mla, int kv_lora) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    const float *ah = a + ((size_t) t * n_heads + h) * kv_lora;
    const float *w = wvb + ((size_t) h * value_mla) * kv_lora; // [value_mla][kv_lora]
    float *o = out + ((size_t) t * n_heads + h) * value_mla;
    __shared__ float sa[512];
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) sa[i] = ah[i];
    __syncthreads();
    for (int r = threadIdx.x; r < value_mla; r += blockDim.x) {
        float acc = 0.f;
        const float *wr = w + (size_t) r * kv_lora;
        #pragma unroll 4
        for (int i = 0; i < kv_lora; ++i) acc += wr[i] * sa[i];
        o[r] = acc;
    }
}

extern "C" int lk_mla_vproj(const float * a, const float * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora) {
    if (trace_enabled()) trace_pending("lk_mla_vproj");
    dim3 grid(n_tokens, n_heads);
    k_mla_vproj<<<grid, 256, 0, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora);
    CHECK(cudaGetLastError());
    return 0;
}

// Absorbed MLA over paged rows of row_len = kv_lora + rope (the row is [c_kv | k_pe], the value
// is its first kv_lora values). Scores q . row / sqrt(scale_dim); a learnable sink per head
// joins the softmax as an extra logit. window > 0 restricts the query to positions > pos - window.
// selected (optional): per query token, n_sel[t] cache slots it may attend (sparse selection).
__global__ void k_mla_attention(const float * __restrict__ q, const float * __restrict__ kc, const float * __restrict__ sinks,
                                const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel, int n_tokens,
                                float * __restrict__ out) {
    extern __shared__ float sm[]; // part[8][kv_lora], dots[8], q[row_len]
    float *part = sm;
    float *dots = sm + 8 * kv_lora;
    float *qv = dots + 8;
    const int row_len = kv_lora + rope;
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int *table = tables + seq * max_blocks;
    const float *qrow = q + ((size_t) t * n_heads + h) * row_len;
    for (int i = threadIdx.x; i < row_len; i += blockDim.x) qv[i] = qrow[i];
    float sink = sinks[h];
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = selected ? n_sel[t] : (pos - lo + 1);
    const int *sel = selected ? selected + (size_t) t * max_sel : nullptr;
    __syncthreads();
    // output dims of this thread: threadIdx.x, + blockDim.x, ... (two for kv_lora = 512)
    const int ND = 2;
    int dpos[ND];
    int nd = 0;
    for (int d = threadIdx.x; d < kv_lora && nd < ND; d += blockDim.x) dpos[nd++] = d;
    for (int i = nd; i < ND; ++i) dpos[i] = -1;
    float oacc[ND] = {0.f, 0.f};
    float m = -INFINITY, l = 0.f;
    for (int base = 0; base < n_count; base += 8) {
        int i = base + warp;
        float dot = -INFINITY;
        int slot = -1;
        if (i < n_count) {
            slot = selected ? sel[i] : table[(lo + i) / block_size] * block_size + (lo + i) % block_size;
            const float *kr = kc + (size_t) slot * row_len;
            dot = 0.f;
            for (int d = lane; d < row_len; d += 32) dot += qv[d] * kr[d];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) dots[warp] = dot * scale;
        }
        __syncwarp();
        if (slot >= 0) {
            // the warp that scored the position loads its value row; the lanes
            // cover kv_lora (the output dims belong to other threads)
            const float *vr = kc + (size_t) slot * row_len;
            for (int d = lane; d < kv_lora; d += 32) part[warp * kv_lora + d] = vr[d];
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < n_count) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = __expf(m - tile_max);
        float on[ND] = {0.f, 0.f};
        float l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= n_count) break;
            float pj = __expf(dots[w] - tile_max);
            for (int i = 0; i < nd; ++i) on[i] += pj * part[w * kv_lora + dpos[i]];
            l_new += pj;
        }
        for (int i = 0; i < ND; ++i) oacc[i] = oacc[i] * alpha + on[i];
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    // the sink joins the denominator only
    float sink_m = fmaxf(m, sink);
    float inv = 1.f / (l * __expf(m - sink_m) + __expf(sink - sink_m));
    float *o = out + ((size_t) t * n_heads + h) * kv_lora;
    for (int i = 0; i < nd; ++i) o[dpos[i]] = oacc[i] * __expf(m - sink_m) * inv;
}

extern "C" int lk_mla_attention(const float * q, const float * kc, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                const int * selected, const int * n_sel, int max_sel, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention");
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * kv_lora + 8 + kv_lora + rope) * sizeof(float);
    k_mla_attention<<<grid, 256, smem, g_stream>>>(q, kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads,
                                                   kv_lora, rope, scale, window, selected, n_sel, max_sel, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- NVFP4 experts
// NVFP4 row: blocks of 64 values, each 4 UE4M3 scale bytes then 32 E2M1 code bytes
// (low nibble = value j, high nibble = value j + 8 of each sub-block of 16).
// UE4M3 block scale as ggml reads it (see gguf::dequant::ue4m3_to_f32)
__device__ __forceinline__ float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.f;
    int e = (x >> 3) & 0xf;
    int m = x & 7;
    float raw = (e == 0) ? ldexpf((float) m, -9) : ldexpf(1.f + m / 8.f, e - 7);
    return raw * 0.5f;
}

__global__ void k_gemv_nvfp4(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    // one warp per output row; each lane handles two values per 64-block
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const uint8_t *wr = w + (size_t) row * (k / 64) * 36;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    static const float codes[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    for (int b = 0; b < k / 64; ++b) {
        const uint8_t *blk = wr + b * 36;
        // 9 words per block: lanes 0..8 load them, shuffle to all
        uint32_t word = 0;
        if (lane < 9) word = ((const uint32_t *) blk)[lane];
        uint32_t scale_word = __shfl_sync(0xffffffffu, word, 0);
        int sub = lane / 8;                  // sub-block of this lane
        int j = lane % 8;                    // code byte within the sub-block
        // the 32 code bytes are 8 words; sub-block s owns bytes 8s..8s+8 = words 2s+1, 2s+2
        uint32_t code_word = __shfl_sync(0xffffffffu, word, 1 + 2 * sub + j / 4);
        int sc = (scale_word >> (8 * sub)) & 0xff;
        float d = ue4m3(sc);
        uint8_t c = (code_word >> (8 * (j % 4))) & 0xff;
        float v0 = codes[c & 0x0f] * d;
        float v1 = codes[c >> 4] * d;
        int base = b * 64 + sub * 16 + j;
        for (int r = 0; r < m; ++r) {
            const float *xr = x + (size_t) r * k;
            acc[r] += xr[base] * v0 + xr[base + 8] * v1;
        }
    }
    for (int r = 0; r < m; ++r) {
        float s = acc[r];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) out[(size_t) r * n + row] = s;
    }
}

extern "C" int lk_cuda_gemv_nvfp4(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_nvfp4");
    int warps = 8;
    k_gemv_nvfp4<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Dequantize NVFP4 rows to f32 (prefill path): one thread per value.
__global__ void k_dequant_nvfp4(const uint8_t * __restrict__ src, float * __restrict__ out, int rows, int k) {
    static const float codes[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * k;
    if (idx >= total) return;
    int row = idx / k;
    int col = idx % k;
    const uint8_t *blk = src + ((size_t) row * (k / 64) + col / 64) * 36;
    int sub = (col % 64) / 16;
    float d = ue4m3(blk[sub]);
    uint8_t c = blk[4 + sub * 8 + (col % 16) % 8];
    float v = ((col % 16) < 8) ? codes[c & 0x0f] : codes[c >> 4];
    out[idx] = v * d;
}

extern "C" int lk_dequant_nvfp4(const uint8_t * src, float * out, int rows, int k) {
    if (trace_enabled()) trace_pending("lk_dequant_nvfp4");
    int total = rows * k;
    int t = 256;
    k_dequant_nvfp4<<<(total + t - 1) / t, t, 0, g_stream>>>(src, out, rows, k);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- small element-wise ops
__global__ void k_concat_cols(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int rows, int ca, int cb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * (ca + cb);
    if (i >= total) return;
    int r = i / (ca + cb);
    int c = i % (ca + cb);
    out[i] = c < ca ? a[(size_t) r * ca + c] : b[(size_t) r * cb + c - ca];
}

extern "C" int lk_concat_cols(const float * a, const float * b, float * out, int rows, int ca, int cb) {
    if (trace_enabled()) trace_pending("lk_concat_cols");
    int n = rows * (ca + cb);
    int t = 256;
    k_concat_cols<<<(n + t - 1) / t, t, 0, g_stream>>>(a, b, out, rows, ca, cb);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_add_bias(const float * __restrict__ x, const float * __restrict__ bias, float * __restrict__ out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    out[i] = x[i] + bias[i % cols];
}

extern "C" int lk_add_bias(const float * x, const float * bias, float * out, int rows, int cols) {
    if (trace_enabled()) trace_pending("lk_add_bias");
    int n = rows * cols;
    int t = 256;
    k_add_bias<<<(n + t - 1) / t, t, 0, g_stream>>>(x, bias, out, rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

// silu(min(g, limit)) * clamp(u, -limit, limit); limit <= 0 disables the clamp
__global__ void k_silu_mul_clamped(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ out, int n, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (limit > 0.f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    out[i] = gv / (1.f + __expf(-gv)) * uv;
}

extern "C" int lk_silu_mul_clamped(const float * g, const float * u, float * out, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_silu_mul_clamped");
    int t = 256;
    k_silu_mul_clamped<<<(n + t - 1) / t, t, 0, g_stream>>>(g, u, out, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

// One NVFP4 expert for up to 4 rows: the blob is [gate | up | down] (rows of
// 36-byte blocks), the FP32 scales {s_gate, s_up, s_down}. act = silu(min(g, limit)) *
// clamp(u, -limit, limit) with g = s_gate * gate . x, u = s_up * up . x; out[t] += w * s_down * down . act.
__global__ void k_expert_nvfp4(const float * __restrict__ x, const uint8_t * __restrict__ blob, const float * __restrict__ scales,
                               const int * __restrict__ tokens, const float * __restrict__ weights, float * __restrict__ out,
                               int m, int k, int n, float limit) {
    extern __shared__ float sm[]; // x[m][k], act[m][n]
    float *sx = sm;
    float *act = sm + m * k;
    const uint8_t *wg = blob;
    const uint8_t *wu = blob + (size_t) n * (k / 64) * 36;
    const uint8_t *wd = wu + (size_t) n * (k / 64) * 36;
    for (int i = threadIdx.x; i < m * k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    static const float codes[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    // phase 1: every thread computes act[r][j] for its share of (r, j)
    for (int idx = threadIdx.x; idx < m * n; idx += blockDim.x) {
        int r = idx / n;
        int j = idx % n;
        const uint8_t *rg = wg + (size_t) j * (k / 64) * 36;
        const uint8_t *ru = wu + (size_t) j * (k / 64) * 36;
        const float *xr = sx + r * k;
        float g = 0.f, u = 0.f;
        for (int b = 0; b < k / 64; ++b) {
            const uint8_t *bg = rg + b * 36;
            const uint8_t *bu = ru + b * 36;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float dg = ue4m3(bg[s]);
                float du = ue4m3(bu[s]);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int c0 = b * 64 + s * 16 + t;
                    float xg0 = xr[c0], xg1 = xr[c0 + 8];
                    uint8_t cg = bg[4 + s * 8 + t];
                    uint8_t cu = bu[4 + s * 8 + t];
                    g += xg0 * (codes[cg & 0x0f] * dg) + xg1 * (codes[cg >> 4] * dg);
                    u += xg0 * (codes[cu & 0x0f] * du) + xg1 * (codes[cu >> 4] * du);
                }
            }
        }
        g *= scales[0];
        u *= scales[1];
        if (limit > 0.f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        act[r * n + j] = g / (1.f + __expf(-g)) * u;
    }
    __syncthreads();
    // phase 2: out[tokens[r]] += weights[r] * s_down * down . act[r]
    for (int idx = threadIdx.x; idx < m * k; idx += blockDim.x) {
        int r = idx / k;
        int i = idx % k;
        const uint8_t *rd = wd + (size_t) i * (n / 64) * 36;
        const float *a = act + r * n;
        float d = 0.f;
        for (int b = 0; b < n / 64; ++b) {
            const uint8_t *bd = rd + b * 36;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float dd = ue4m3(bd[s]);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    int c0 = b * 64 + s * 16 + t;
                    uint8_t c = bd[4 + s * 8 + t];
                    d += a[c0] * (codes[c & 0x0f] * dd) + a[c0 + 8] * (codes[c >> 4] * dd);
                }
            }
        }
        atomicAdd(out + (size_t) tokens[r] * k + i, d * scales[2] * weights[r]);
    }
}

extern "C" int lk_expert_nvfp4(const float * x, const uint8_t * blob, const float * scales, const int * tokens, const float * weights,
                               float * out, int m, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_expert_nvfp4");
    size_t smem = (size_t) m * (k + n) * sizeof(float);
    k_expert_nvfp4<<<1, 256, smem, g_stream>>>(x, blob, scales, tokens, weights, out, m, k, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

// Page-lock host memory so kernels can read it directly over PCIe.
extern "C" int lk_cuda_host_register(void * p, size_t bytes) {
    if (trace_enabled()) trace_pending("lk_cuda_host_register");
    cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterDefault);
    if (e != cudaSuccess) {
        snprintf(last_error, sizeof(last_error), "host register %zu bytes: %s", bytes, cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

// Routed experts of one layer for a decode step: every (token, expert) pair is
// a row of x [n_pairs, k]; blob_ptrs[pair] is the expert's [gate | up | down]
// (host or device memory), scales[pair] its 4 FP32 scales. Two kernels:
//   gate_up: act[pair][j] = silu(min(g, limit)) * clamp(u, -limit, limit)
//   down:    out[token[pair]] += weight[pair] * s_down * down_i . act[pair]
// One warp per output value; a lane covers one 64-value NVFP4 block (24 of 32
// lanes), loaded as 9 words.

// dot of x over one 36-byte block (9 words: 4 scales, 32 code bytes)
__device__ __forceinline__ float nvfp4_block_dot(const uint32_t * __restrict__ w, const float * __restrict__ x) {
    static const float codes[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    uint32_t sc = w[0];
    float acc = 0.f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float d = ue4m3((sc >> (8 * s)) & 0xff);
        uint32_t cw = w[1 + 2 * s];        // bytes 0..3 of the sub-block
        uint32_t cw2 = w[2 + 2 * s];     // bytes 4..7
        const float *xb = x + s * 16;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint8_t c = (cw >> (8 * t)) & 0xff;
            acc += xb[t] * codes[c & 0x0f] * d + xb[t + 8] * codes[c >> 4] * d;
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint8_t c = (cw2 >> (8 * t)) & 0xff;
            acc += xb[4 + t] * codes[c & 0x0f] * d + xb[4 + t + 8] * codes[c >> 4] * d;
        }
    }
    return acc;
}

__global__ void k_moe_nvfp4_gate_up(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                                    float * __restrict__ act, int n_pairs, int k, int n, float limit) {
    int pair = blockIdx.x;
    int j = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32; // output of gate / up
    int lane = threadIdx.x % 32;
    if (j >= n) return;
    const uint8_t *blob = blobs[pair];
    const uint32_t *rg = (const uint32_t *) (blob + (size_t) j * (k / 64) * 36);
    const uint32_t *ru = (const uint32_t *) (blob + (size_t) n * (k / 64) * 36 + (size_t) j * (k / 64) * 36);
    const float *xr = x + (size_t) pair * k;
    float g = 0.f, u = 0.f;
    if (lane < k / 64) {
        g = nvfp4_block_dot(rg + lane * 9, xr + lane * 64);
        u = nvfp4_block_dot(ru + lane * 9, xr + lane * 64);
    }
    for (int off = 16; off > 0; off >>= 1) {
        g += __shfl_down_sync(0xffffffffu, g, off);
        u += __shfl_down_sync(0xffffffffu, u, off);
    }
    if (lane == 0) {
        g *= scales[pair * 4];
        u *= scales[pair * 4 + 1];
        if (limit > 0.f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        act[(size_t) pair * n + j] = g / (1.f + __expf(-g)) * u;
    }
}

__global__ void k_moe_nvfp4_down(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                                 const int * __restrict__ tokens, const float * __restrict__ weights, float * __restrict__ out,
                                 int n_pairs, int k, int n) {
    int pair = blockIdx.x;
    int i = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32; // output of down
    int lane = threadIdx.x % 32;
    if (i >= k) return;
    const uint32_t *rd = (const uint32_t *) (blobs[pair] + (size_t) 2 * n * (k / 64) * 36 + (size_t) i * (n / 64) * 36);
    const float *a = act + (size_t) pair * n;
    float d = 0.f;
    if (lane < n / 64) d = nvfp4_block_dot(rd + lane * 9, a + lane * 64);
    for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);
    if (lane == 0) atomicAdd(out + (size_t) tokens[pair] * k + i, d * scales[pair * 4 + 2] * weights[pair]);
}

extern "C" int lk_moe_nvfp4_gate_up(const float * x, const uint8_t * const * blobs, const float * scales, float * act, int n_pairs, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_gate_up");
    int warps = 8;
    dim3 grid(n_pairs, (n + warps - 1) / warps);
    k_moe_nvfp4_gate_up<<<grid, 32 * warps, 0, g_stream>>>(x, blobs, scales, act, n_pairs, k, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_nvfp4_down(const uint8_t * const * blobs, const float * scales, const float * act, const int * tokens, const float * weights,
                                 float * out, int n_pairs, int k, int n) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_down");
    int warps = 8;
    dim3 grid(n_pairs, (k + warps - 1) / warps);
    k_moe_nvfp4_down<<<grid, 32 * warps, 0, g_stream>>>(blobs, scales, act, tokens, weights, out, n_pairs, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- expert tier fills on a copy stream
// Fills of GPU expert slots run on their own stream so PCIe transfers overlap
// with compute; the compute stream waits on one event per step before it
// reads slots the copy stream filled.
static cudaStream_t g_copy_stream = nullptr;
static cudaEvent_t g_copy_event = nullptr;
extern "C" int lk_cuda_copy_fill(void * dst, const void * src, size_t bytes) {
    if (trace_enabled()) trace_pending("lk_cuda_copy_fill");
    if (!g_copy_stream) {
        if (cudaStreamCreate(&g_copy_stream) != cudaSuccess) return 1;
        if (cudaEventCreateWithFlags(&g_copy_event, cudaEventDisableTiming) != cudaSuccess) return 1;
    }
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, g_copy_stream) != cudaSuccess) return 1;
    return 0;
}
extern "C" int lk_cuda_copy_event_record() {
    if (!g_copy_stream || !g_copy_event) return 0;
    return cudaEventRecord(g_copy_event, g_copy_stream) == cudaSuccess ? 0 : 1;
}
extern "C" int lk_cuda_copy_event_wait() {
    if (!g_copy_stream || !g_copy_event) return 0;
    return cudaStreamWaitEvent(g_stream, g_copy_event, 0) == cudaSuccess ? 0 : 1;
}

// Prefill MoE: the same experts for many tokens. Groups are the (expert,
// token-block) pairs of a layer: group g reads blob g's weights once and
// applies them to its m <= 16 tokens (x rows in shared memory), so the
// weight traffic per layer falls by the token count per block.
#define MOE_TILE 16
__device__ __forceinline__ float codes_f(uint8_t c) {
    static const float codes[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return codes[c];
}

// Prefill MoE tile: one block per (expert, up to 16 tokens). The activations
// sit in shared memory as [token][k + 1] (the pad keeps the banks apart); a
// lane owns (token t = lane % 16, half h = lane / 16) of every weight row, so
// each row costs one pass over the weights and 32 fused multiply-adds per lane.
#define MOE_TILE 16
#define MOE_ROW_PAD 1
__global__ void k_moe_nvfp4_gate_up_tiled(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                                          const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                                          float * __restrict__ act, int k, int n, float limit) {
    extern __shared__ float sx[]; // [MOE_TILE][k + MOE_ROW_PAD]
    int g = blockIdx.x;
    int m = group_m[g];
    const uint8_t *blob = blobs[g];
    const float *sc = scales + (size_t) g * 4;
    for (int i = threadIdx.x; i < m * k; i += blockDim.x) {
        int t = i / k;
        sx[t * (k + MOE_ROW_PAD) + i % k] = x[(size_t) group_tokens[g * MOE_TILE + t] * k + i % k];
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    // Each lane owns a stride of the 64-value blocks of the weight row and
    // loads them ONCE, then applies them to every token of the group: the
    // expert's weights cross PCIe/HBM once per row regardless of the batch.
    for (int j = warp; j < n; j += blockDim.x / 32) {
        const uint32_t *rg = (const uint32_t *) (blob + (size_t) j * (k / 64) * 36);
        const uint32_t *ru = (const uint32_t *) (blob + (size_t) n * (k / 64) * 36 + (size_t) j * (k / 64) * 36);
        float gs[MOE_TILE], us[MOE_TILE];
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) { gs[t] = 0.f; us[t] = 0.f; }
        for (int blk = lane; blk < k / 64; blk += 32) {
            const uint32_t *bg = rg + blk * 9;
            const uint32_t *bu = ru + blk * 9;
            float dg[4], du[4];
            uint64_t gw[4], uw[4];
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                dg[sb] = ue4m3((bg[0] >> (8 * sb)) & 0xff);
                du[sb] = ue4m3((bu[0] >> (8 * sb)) & 0xff);
                gw[sb] = (uint64_t) bg[1 + 2 * sb] | ((uint64_t) bg[2 + 2 * sb] << 32);
                uw[sb] = (uint64_t) bu[1 + 2 * sb] | ((uint64_t) bu[2 + 2 * sb] << 32);
            }
            // gw[sb] holds the 4 code bytes of sub-block sb (values q,q+8,q+4,q+12)
            for (int t = 0; t < m; ++t) {
                const float *xg = sx + t * (k + MOE_ROW_PAD) + blk * 64;
                float gacc = 0.f, uacc = 0.f;
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    const float *xb = xg + sb * 16;
                    uint64_t gcode = gw[sb], ucode = uw[sb];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float x0 = xb[q], x1 = xb[q + 8], x2 = xb[q + 4], x3 = xb[q + 12];
                        uint8_t a = (gcode >> (8 * q)) & 0xff, b = (gcode >> (8 * (q + 4))) & 0xff;
                        gacc += (x0 * codes_f(a & 0x0f) + x1 * codes_f(a >> 4) + x2 * codes_f(b & 0x0f) + x3 * codes_f(b >> 4)) * dg[sb];
                        a = (ucode >> (8 * q)) & 0xff; b = (ucode >> (8 * (q + 4))) & 0xff;
                        uacc += (x0 * codes_f(a & 0x0f) + x1 * codes_f(a >> 4) + x2 * codes_f(b & 0x0f) + x3 * codes_f(b >> 4)) * du[sb];
                    }
                }
                gs[t] += gacc; us[t] += uacc;
            }
        }
        // reduce each token's partials across the lanes (blocks)
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gs[t] += __shfl_down_sync(0xffffffffu, gs[t], off);
                us[t] += __shfl_down_sync(0xffffffffu, us[t], off);
            }
        }
        if (lane == 0) {
            for (int t = 0; t < m; ++t) {
                float gv = gs[t] * sc[0], uv = us[t] * sc[1];
                if (limit > 0.f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
                act[(size_t) (group_pair0[g] + t) * n + j] = gv / (1.f + __expf(-gv)) * uv;
            }
        }
    }
}

__global__ void k_moe_nvfp4_down_tiled(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                                        const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                                        const float * __restrict__ weights, float * __restrict__ out, int k, int n) {
    extern __shared__ float sa[]; // [MOE_TILE][n + MOE_ROW_PAD]
    int g = blockIdx.x;
    int m = group_m[g];
    const uint8_t *blob = blobs[g];
    const float *sc = scales + (size_t) g * 4;
    for (int i = threadIdx.x; i < m * n; i += blockDim.x) {
        int t = i / n;
        sa[t * (n + MOE_ROW_PAD) + i % n] = act[(size_t) (group_pair0[g] + t) * n + i % n];
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    for (int i = warp; i < k; i += blockDim.x / 32) {
        const uint32_t *rd = (const uint32_t *) (blob + (size_t) 2 * n * (k / 64) * 36 + (size_t) i * (n / 64) * 36);
        float ds[MOE_TILE];
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) ds[t] = 0.f;
        for (int blk = lane; blk < n / 64; blk += 32) {
            const uint32_t *bd = rd + blk * 9;
            float dd[4]; uint64_t dw[4];
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                dd[sb] = ue4m3((bd[0] >> (8 * sb)) & 0xff);
                dw[sb] = (uint64_t) bd[1 + 2 * sb] | ((uint64_t) bd[2 + 2 * sb] << 32);
            }
            for (int t = 0; t < m; ++t) {
                const float *av = sa + t * (n + MOE_ROW_PAD) + blk * 64;
                float acc = 0.f;
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    const float *ab = av + sb * 16;
                    uint64_t code = dw[sb];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float a0 = ab[q], a1 = ab[q + 8], a2 = ab[q + 4], a3 = ab[q + 12];
                        uint8_t p = (code >> (8 * q)) & 0xff, r = (code >> (8 * (q + 4))) & 0xff;
                        acc += (a0 * codes_f(p & 0x0f) + a1 * codes_f(p >> 4) + a2 * codes_f(r & 0x0f) + a3 * codes_f(r >> 4)) * dd[sb];
                    }
                }
                ds[t] += acc;
            }
        }
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ds[t] += __shfl_down_sync(0xffffffffu, ds[t], off);
        }
        if (lane == 0) {
            for (int t = 0; t < m; ++t) {
                int pair = group_pair0[g] + t;
                atomicAdd(out + (size_t) group_tokens[g * MOE_TILE + t] * k + i, ds[t] * sc[2] * weights[pair]);
            }
        }
    }
}

extern "C" int lk_moe_nvfp4_gate_up_tiled(const float * x, const uint8_t * const * blobs, const float * scales, const int * group_tokens, const int * group_m,
                                          const int * group_pair0, float * act, int n_groups, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_gate_up_tiled");
    int warps = 8;
    size_t smem = (size_t) MOE_TILE * (k + MOE_ROW_PAD) * sizeof(float);
    static bool attr_set = false;
    if (!attr_set) {
        int dev = 0, optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int want = optin > 0 && optin < 200 * 1024 ? optin : 200 * 1024;
        cudaError_t e1 = cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_tiled, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        cudaError_t e2 = cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_tiled, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            snprintf(last_error, sizeof(last_error), "tiled MoE shared memory: %s", cudaGetErrorString(e1 != cudaSuccess ? e1 : e2));
            return 1;
        }
        attr_set = true;
    }
    k_moe_nvfp4_gate_up_tiled<<<n_groups, 32 * warps, smem, g_stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_nvfp4_down_tiled(const uint8_t * const * blobs, const float * scales, const float * act, const int * group_tokens, const int * group_m,
                                       const int * group_pair0, const float * weights, float * out, int n_groups, int k, int n) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_down_tiled");
    int warps = 8;
    size_t smem = (size_t) MOE_TILE * (n + MOE_ROW_PAD) * sizeof(float);
    k_moe_nvfp4_down_tiled<<<n_groups, 32 * warps, smem, g_stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Prefill MLA projections: one block per (head, 16 tokens); the block's
// weight rows are streamed once and applied to every token of the block.
#define MLA_TILE 16
__global__ void k_mla_absorb_tiled(const float * __restrict__ q, const float * __restrict__ wkb, float * __restrict__ out,
                                   int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    extern __shared__ float sq[]; // [MLA_TILE][nope]
    int h = blockIdx.x;
    int t0 = blockIdx.y * MLA_TILE;
    int key_mla = nope + rope;
    int m = min(MLA_TILE, n_tokens - t0);
    for (int i = threadIdx.x; i < m * nope; i += blockDim.x) {
        int t = i / nope;
        sq[i] = q[((size_t) (t0 + t) * n_heads + h) * key_mla + i % nope];
    }
    __syncthreads();
    const float *w = wkb + (size_t) h * kv_lora * nope;
    // thread (tk, quarter): token tk = threadIdx.x / 16, outputs r = threadIdx.x % 16, +16, +32, ...
    int tk = threadIdx.x / 16;
    int rq = threadIdx.x % 16;
    if (tk >= m) return;
    float *o = out + ((size_t) (t0 + tk) * n_heads + h) * (kv_lora + rope);
    for (int r0 = 0; r0 < kv_lora; r0 += 16) {
        int r = r0 + rq;
        float acc = 0.f;
        const float *wr = w + (size_t) r * nope;
        #pragma unroll 8
        for (int i = 0; i < nope; ++i) acc += wr[i] * sq[tk * nope + i];
        o[r] = acc;
    }
    for (int i = threadIdx.x; i < rope; i += blockDim.x) o[kv_lora + i] = q[((size_t) (t0 + tk) * n_heads + h) * key_mla + nope + i];
}

__global__ void k_mla_vproj_tiled(const float * __restrict__ a, const float * __restrict__ wvb, float * __restrict__ out,
                                  int n_tokens, int n_heads, int value_mla, int kv_lora) {
    extern __shared__ float sa[]; // [MLA_TILE][kv_lora]
    int h = blockIdx.x;
    int t0 = blockIdx.y * MLA_TILE;
    int m = min(MLA_TILE, n_tokens - t0);
    for (int i = threadIdx.x; i < m * kv_lora; i += blockDim.x) {
        int t = i / kv_lora;
        sa[i] = a[((size_t) (t0 + t) * n_heads + h) * kv_lora + i % kv_lora];
    }
    __syncthreads();
    const float *w = wvb + (size_t) h * value_mla * kv_lora;
    int tk = threadIdx.x / 16;
    int rq = threadIdx.x % 16;
    if (tk >= m) return;
    float *o = out + ((size_t) (t0 + tk) * n_heads + h) * value_mla;
    for (int r0 = 0; r0 < value_mla; r0 += 16) {
        int r = r0 + rq;
        float acc = 0.f;
        const float *wr = w + (size_t) r * kv_lora;
        #pragma unroll 8
        for (int i = 0; i < kv_lora; ++i) acc += wr[i] * sa[tk * kv_lora + i];
        o[r] = acc;
    }
}

extern "C" int lk_mla_absorb_tiled(const float * q, const float * wkb, float * out, int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_mla_absorb_tiled");
    size_t smem = (size_t) MLA_TILE * nope * sizeof(float);
    dim3 grid(n_heads, (n_tokens + MLA_TILE - 1) / MLA_TILE);
    k_mla_absorb_tiled<<<grid, 256, smem, g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_mla_vproj_tiled(const float * a, const float * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora) {
    if (trace_enabled()) trace_pending("lk_mla_vproj_tiled");
    size_t smem = (size_t) MLA_TILE * kv_lora * sizeof(float);
    dim3 grid(n_heads, (n_tokens + MLA_TILE - 1) / MLA_TILE);
    k_mla_vproj_tiled<<<grid, 256, smem, g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- peer GPU memory
// Allocate on another device (the expert tier's peer slots). The caller must
// enable peer access from the work device before kernels dereference it.
extern "C" void * lk_cuda_malloc_on(int device, size_t bytes) {
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    void * p = nullptr;
    if (cudaMalloc(&p, bytes ? bytes : 4) != cudaSuccess) p = nullptr;
    cudaSetDevice(cur);
    return p;
}
extern "C" int lk_cuda_free_on(int device, void * p) {
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(device);
    cudaError_t e = cudaFree(p);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}
extern "C" int lk_cuda_enable_peer(int from, int to) {
    int cur = 0, can = 0;
    cudaGetDevice(&cur);
    if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) return 1;
    cudaSetDevice(from);
    cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
    cudaSetDevice(cur);
    return (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) ? 0 : 1;
}
extern "C" int lk_cuda_peer_free(int device, size_t * free_bytes, size_t * total_bytes) {
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(device) != cudaSuccess) return 1;
    cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}
// Copy host -> a peer device buffer (staged through the work device's stream).
extern "C" int lk_cuda_memcpy_to_peer(void * dst, const void * src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDefault) == cudaSuccess ? 0 : 1;
}

// ---------------------------------------------------------------- P2P self-test
// cudaDeviceCanAccessPeer / EnablePeerAccess can report success while the
// IOMMU (VT-d in translated mode) or the PCIe topology (PHB) silently blocks
// device-to-device transactions: host<->peer memcpy still works through the
// copy engine, but a kernel on the work device reading peer memory returns
// garbage. Validate an actual kernel read before trusting a peer tier.
__global__ void k_peer_probe(const float * __restrict__ src, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
extern "C" int lk_cuda_peer_selftest(int peer_dev) {
    // Two checks: (1) a small kernel read validates basic P2P routing;
    // (2) a large allocation read near its end validates that the peer BAR1
    // window covers the whole tier (with BAR1=256MB and no Resizable BAR,
    // reads beyond the window return garbage even though small reads pass).
    const int N = 256;
    float *loc = nullptr, *rem = nullptr;
    if (cudaMalloc(&loc, N * sizeof(float)) != cudaSuccess) return 1;
    rem = (float *) lk_cuda_malloc_on(peer_dev, N * sizeof(float));
    if (!rem) { cudaFree(loc); return 1; }
    float h[N], out[N];
    for (int i = 0; i < N; ++i) h[i] = (float) i * 1.5f - 100.f;
    int ok = 0;
    if (cudaMemcpy(rem, h, N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
        cudaMemset(loc, 0, N * sizeof(float));
        k_peer_probe<<<1, N>>>(rem, loc, N);
        if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(out, loc, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            ok = 1;
            for (int i = 0; i < N; ++i) if (out[i] != h[i]) { ok = 0; break; }
        }
    }
    cudaFree(loc);
    lk_cuda_free_on(peer_dev, rem);
    if (!ok) return 1;

    // large-allocation check: 512MB, read the last 256 floats (offset 512MB-1KB)
    const size_t BIG = 512UL << 20;
    float *big = (float *) lk_cuda_malloc_on(peer_dev, BIG);
    if (!big) return 1; // cannot even allocate beyond the BAR1 window
    float *bl = nullptr;
    if (cudaMalloc(&bl, N * sizeof(float)) != cudaSuccess) { lk_cuda_free_on(peer_dev, big); return 1; }
    long tail = (long) (BIG / sizeof(float)) - N;
    for (int i = 0; i < N; ++i) h[i] = (float) i * 0.75f + 3.f;
    ok = 0;
    if (cudaMemcpy(big + tail, h, N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
        cudaMemset(bl, 0, N * sizeof(float));
        k_peer_probe<<<1, N>>>(big + tail, bl, N);
        if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(out, bl, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            ok = 1;
            for (int i = 0; i < N; ++i) if (out[i] != h[i]) { ok = 0; break; }
        }
    }
    cudaFree(bl);
    lk_cuda_free_on(peer_dev, big);
    return ok ? 0 : 1;
}

// Verify a kernel can read the TAIL of an existing peer allocation: write a
// pattern there via the copy engine, read it back with a kernel, compare.
// Detects the BAR1-window limit on the actual tier buffer (small reads pass
// while reads beyond the window return garbage).
extern "C" int lk_cuda_peer_verify_tail(const void * peer_ptr, size_t bytes) {
    const int N = 256;
    if (bytes < (size_t) N * sizeof(float)) return 1;
    float *loc = nullptr;
    if (cudaMalloc(&loc, N * sizeof(float)) != cudaSuccess) return 1;
    float h[N], out[N];
    for (int i = 0; i < N; ++i) h[i] = (float) i * 0.75f + 3.f;
    const float *tail = (const float *) ((const uint8_t *) peer_ptr + bytes - (size_t) N * sizeof(float));
    int ok = 0;
    if (cudaMemcpy((void *) tail, h, N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
        cudaMemset(loc, 0, N * sizeof(float));
        k_peer_probe<<<1, N>>>(tail, loc, N);
        if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(out, loc, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            ok = 1;
            for (int i = 0; i < N; ++i) if (out[i] != h[i]) { ok = 0; break; }
        }
    }
    cudaFree(loc);
    return ok ? 0 : 1;
}

// PCI bus id of a CUDA device (for reading its BAR1 size from sysfs).
extern "C" int lk_cuda_pci_bus_id(int device, char * buf, int len) {
    return cudaDeviceGetPCIBusId(buf, len, device) == cudaSuccess ? 0 : 1;
}
