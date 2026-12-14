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
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <mutex>
#include <vector>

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
        cudaGetLastError(); // clear sticky error so caller can drain pool and retry cleanly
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
// Templated over M = 1..=8 so 5..8-token decode/verify batches read every
// weight byte ONCE instead of splitting into two 4-row passes.
template <int M>
__global__ void k_gemv_q8_0_m(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    const uint8_t * wr = w + (size_t) row * (k / 32) * 34;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.f;
    for (int b = 0; b < k / 32; ++b) {
        const uint8_t * blk = wr + b * 34;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        float wv = (float) ((int8_t) blk[2 + lane]) * d;
        int i = b * 32 + lane;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            acc[j] = fmaf(x[(size_t) j * k + i], wv, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q8_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0");
    int warps = 8;
    int grid = (n + warps - 1) / warps;
    switch (m) {
        case 1: k_gemv_q8_0_m<1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 2: k_gemv_q8_0_m<2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 3: k_gemv_q8_0_m<3><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 4: k_gemv_q8_0_m<4><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 5: k_gemv_q8_0_m<5><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 6: k_gemv_q8_0_m<6><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 7: k_gemv_q8_0_m<7><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 8: k_gemv_q8_0_m<8><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        default: return -1;
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Packed Q4_0 GEMV: lanes 0..15 carry two weights each (low/high nibble).
// Templated over M = 1..=8 for single-pass DFly2/verify batches.
template <int M>
__global__ void k_gemv_q4_0_m(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    const uint8_t * wr = w + (size_t) row * (k / 32) * 18;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.f;
    for (int b = 0; b < k / 32; ++b) {
        const uint8_t * blk = wr + b * 18;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        int base = b * 32;
        if (lane < 16) {
            uint8_t q = blk[2 + lane];
            float wlo = (float) ((int) (q & 0x0f) - 8) * d;
            float whi = (float) ((int) (q >> 4) - 8) * d;
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                float xl = x[(size_t) j * k + base + lane];
                float xh = x[(size_t) j * k + base + 16 + lane];
                acc[j] = fmaf(xh, whi, fmaf(xl, wlo, acc[j]));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q4_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0");
    int warps = 8;
    int grid = (n + warps - 1) / warps;
    switch (m) {
        case 1: k_gemv_q4_0_m<1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 2: k_gemv_q4_0_m<2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 3: k_gemv_q4_0_m<3><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 4: k_gemv_q4_0_m<4><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 5: k_gemv_q4_0_m<5><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 6: k_gemv_q4_0_m<6><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 7: k_gemv_q4_0_m<7><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 8: k_gemv_q4_0_m<8><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        default: return -1;
    }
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

static cublasHandle_t g_cublas = nullptr;
static cublasHandle_t get_cublas() {
    if (!g_cublas) {
        if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS) {
            g_cublas = nullptr;
            return nullptr;
        }
        cublasSetStream(g_cublas, g_stream);
    }
    return g_cublas;
}

extern "C" int lk_gemm_f32(const float * x, const float * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_gemm_f32");
    if (m <= 0 || k <= 0 || n <= 0) return 0;
    cublasHandle_t h = get_cublas();
    if (h) {
        const float alpha = 1.0f, beta = 0.0f;
        // Row-major out[m, n] = x[m, k] @ w[n, k]^T
        // Col-major Out[n, m] = W[k, n]^T @ X[k, m]
        cublasStatus_t st = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            n, m, k,
            &alpha,
            w, CUDA_R_32F, k,
            x, CUDA_R_32F, k,
            &beta,
            out, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st == CUBLAS_STATUS_SUCCESS) return 0;
    }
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
    if (vc) vc[d] = vc[s];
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
    static int env_init = 0, env_rpw = 0, env_warps = 0;
    if (!env_init) {
        if (const char * v = getenv("LK_RPW")) env_rpw = atoi(v);
        if (const char * v = getenv("LK_WARPS")) env_warps = atoi(v);
        env_init = 1;
    }
    int warps = env_warps > 0 ? env_warps : 8;
    // few rows: fewer rows per warp so more blocks cover the GPU
    int rpw = env_rpw > 0 ? env_rpw : (n <= 2048 ? 1 : (n <= 4096 ? 2 : 4));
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
// UE4M3 block scale as ggml reads it (see gguf::dequant::ue4m3_to_f32):
// exact IEEE-754 bit math (zero ldexpf overhead, bit-identical for all 256 byte values).
__device__ __forceinline__ float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.f;
    uint32_t e = (x >> 3) & 0xfu;
    uint32_t m = x & 7u;
    if (e == 0) return (float) m * (1.0f / 1024.0f);
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

// Register-packed E2M1 decode: {0,1,2,3,4,6,8,12} packed as nibbles in 0xC8643210u.
// Zero memory / constant-cache traffic, bit-exact.
__device__ __forceinline__ float e2m1_f32(uint32_t c) {
    uint32_t mag = (0xC8643210u >> ((c & 7u) * 4u)) & 0xfu;
    float v = __uint2float_rn(mag);
    return (c & 8u) ? -v : v;
}

// Dot product of one 16-value NVFP4 sub-block (scale d, 8 code bytes as cw0/cw1)
// with 16 contiguous floats x[0..16) (4 float4 loads).
__device__ __forceinline__ float nvfp4_subblock_dot(float d, uint32_t cw0, uint32_t cw1, const float * __restrict__ xb) {
    float4 x0 = *reinterpret_cast<const float4 *>(xb);
    float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
    float4 x2 = *reinterpret_cast<const float4 *>(xb + 8);
    float4 x3 = *reinterpret_cast<const float4 *>(xb + 12);
    float s =
        x0.x * e2m1_f32(cw0 & 0xfu)         + x2.x * e2m1_f32((cw0 >> 4) & 0xfu)  +
        x0.y * e2m1_f32((cw0 >> 8) & 0xfu)  + x2.y * e2m1_f32((cw0 >> 12) & 0xfu) +
        x0.z * e2m1_f32((cw0 >> 16) & 0xfu) + x2.z * e2m1_f32((cw0 >> 20) & 0xfu) +
        x0.w * e2m1_f32((cw0 >> 24) & 0xfu) + x2.w * e2m1_f32((cw0 >> 28) & 0xfu) +
        x1.x * e2m1_f32(cw1 & 0xfu)         + x3.x * e2m1_f32((cw1 >> 4) & 0xfu)  +
        x1.y * e2m1_f32((cw1 >> 8) & 0xfu)  + x3.y * e2m1_f32((cw1 >> 12) & 0xfu) +
        x1.z * e2m1_f32((cw1 >> 16) & 0xfu) + x3.z * e2m1_f32((cw1 >> 20) & 0xfu) +
        x1.w * e2m1_f32((cw1 >> 24) & 0xfu) + x3.w * e2m1_f32((cw1 >> 28) & 0xfu);
    return s * d;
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

// Fast 32-lane NVFP4 MoE decode kernels:
// - Stages x[pair] once in shared memory per block (16-byte aligned float4 loads).
// - All 32 warp lanes active over 16-value sub-blocks (96 = 32 * 3 for k = 1536).
// - Bit-math UE4M3 + register-packed E2M1 (zero ldexpf, zero LUT traffic).
// - Processes 32 rows per block (4 rows per warp across 8 warps) to amortize smem load.
#define MOE_ROWS_PER_BLOCK 32
__global__ void k_moe_nvfp4_gate_up(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                                    float * __restrict__ act, int n_pairs, int k, int n, float limit) {
    extern __shared__ float sx[]; // [k]
    int pair = blockIdx.x;
    const float * xr = x + (size_t) pair * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = xr[i];
    __syncthreads();
    const uint8_t * blob = blobs[pair];
    const size_t row_bytes = (size_t) (k / 64) * 36;
    const uint8_t * wg = blob;
    const uint8_t * wu = blob + (size_t) n * row_bytes;
    const float sg = scales[pair * 4];
    const float su = scales[pair * 4 + 1];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int j_base = blockIdx.y * MOE_ROWS_PER_BLOCK;
    int j_end = min(n, j_base + MOE_ROWS_PER_BLOCK);
    int n_sb = k / 16;
    for (int j = j_base + warp; j < j_end; j += blockDim.x / 32) {
        const uint8_t * rg = wg + (size_t) j * row_bytes;
        const uint8_t * ru = wu + (size_t) j * row_bytes;
        float g = 0.f, u = 0.f;
        for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
            int blk = sb_idx >> 2;
            int sb = sb_idx & 3;
            const uint8_t * bg = rg + (size_t) blk * 36;
            const uint8_t * bu = ru + (size_t) blk * 36;
            const uint32_t * cg = reinterpret_cast<const uint32_t *>(bg + 4 + sb * 8);
            const uint32_t * cu = reinterpret_cast<const uint32_t *>(bu + 4 + sb * 8);
            const float * xb = sx + sb_idx * 16;
            g += nvfp4_subblock_dot(ue4m3(bg[sb]), cg[0], cg[1], xb);
            u += nvfp4_subblock_dot(ue4m3(bu[sb]), cu[0], cu[1], xb);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) {
            g *= sg;
            u *= su;
            if (limit > 0.f) {
                g = fminf(g, limit);
                u = fminf(fmaxf(u, -limit), limit);
            }
            act[(size_t) pair * n + j] = g / (1.f + __expf(-g)) * u;
        }
    }
}

__global__ void k_moe_nvfp4_down(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                                 const int * __restrict__ tokens, const float * __restrict__ weights, float * __restrict__ out,
                                 int n_pairs, int k, int n) {
    extern __shared__ float sa[]; // [n]
    int pair = blockIdx.x;
    const float * a = act + (size_t) pair * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sa[i] = a[i];
    __syncthreads();
    const size_t gu_row_bytes = (size_t) (k / 64) * 36;
    const size_t d_row_bytes = (size_t) (n / 64) * 36;
    const uint8_t * wd = blobs[pair] + (size_t) 2 * n * gu_row_bytes;
    const float mult = scales[pair * 4 + 2] * weights[pair];
    const int tok = tokens[pair];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int i_base = blockIdx.y * MOE_ROWS_PER_BLOCK;
    int i_end = min(k, i_base + MOE_ROWS_PER_BLOCK);
    int n_sb = n / 16;
    for (int i = i_base + warp; i < i_end; i += blockDim.x / 32) {
        const uint8_t * rd = wd + (size_t) i * d_row_bytes;
        float d = 0.f;
        for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
            int blk = sb_idx >> 2;
            int sb = sb_idx & 3;
            const uint8_t * bd = rd + (size_t) blk * 36;
            const uint32_t * cd = reinterpret_cast<const uint32_t *>(bd + 4 + sb * 8);
            d += nvfp4_subblock_dot(ue4m3(bd[sb]), cd[0], cd[1], sa + sb_idx * 16);
        }
        d = warp_sum(d);
        if (lane == 0) atomicAdd(out + (size_t) tok * k + i, d * mult);
    }
}

static int launch_moe_nvfp4_gate_up_on(cudaStream_t stream, const float * x, const uint8_t * const * blobs, const float * scales,
                                       float * act, int n_pairs, int k, int n, float limit) {
    int warps = 8;
    dim3 grid(n_pairs, (n + MOE_ROWS_PER_BLOCK - 1) / MOE_ROWS_PER_BLOCK);
    size_t smem = (size_t) k * sizeof(float);
    k_moe_nvfp4_gate_up<<<grid, 32 * warps, smem, stream>>>(x, blobs, scales, act, n_pairs, k, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

static int launch_moe_nvfp4_down_on(cudaStream_t stream, const uint8_t * const * blobs, const float * scales, const float * act,
                                    const int * tokens, const float * weights, float * out, int n_pairs, int k, int n) {
    int warps = 8;
    dim3 grid(n_pairs, (k + MOE_ROWS_PER_BLOCK - 1) / MOE_ROWS_PER_BLOCK);
    size_t smem = (size_t) n * sizeof(float);
    k_moe_nvfp4_down<<<grid, 32 * warps, smem, stream>>>(blobs, scales, act, tokens, weights, out, n_pairs, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_nvfp4_gate_up(const float * x, const uint8_t * const * blobs, const float * scales, float * act, int n_pairs, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_gate_up");
    return launch_moe_nvfp4_gate_up_on(g_stream, x, blobs, scales, act, n_pairs, k, n, limit);
}

extern "C" int lk_moe_nvfp4_down(const uint8_t * const * blobs, const float * scales, const float * act, const int * tokens, const float * weights,
                                 float * out, int n_pairs, int k, int n) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_down");
    return launch_moe_nvfp4_down_on(g_stream, blobs, scales, act, tokens, weights, out, n_pairs, k, n);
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
extern "C" int lk_cuda_copy_event_sync() {
    if (!g_copy_stream || !g_copy_event) return 0;
    return cudaEventSynchronize(g_copy_event) == cudaSuccess ? 0 : 1;
}

// Fast 32-lane batched/tiled NVFP4 MoE:
// - Row-split across gridDim.y so even small expert counts saturate all SMs!
// - Decodes each 16-value weight sub-block ONCE into registers, then applies
//   to all m <= 16 tokens in shared memory (float4 loads).
#define MOE_TILE 16
__global__ void k_moe_nvfp4_gate_up_tiled(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                                          const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                                          float * __restrict__ act, int k, int n, float limit) {
    extern __shared__ float sx[]; // [m][k]
    int g = blockIdx.x;
    int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sg = scales[(size_t) g * 4];
    const float su = scales[(size_t) g * 4 + 1];
    const int p0 = group_pair0[g];
    for (int i = threadIdx.x; i < m * k; i += blockDim.x) {
        int t = i / k;
        sx[i] = x[(size_t) group_tokens[g * MOE_TILE + t] * k + i % k];
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int n_warps = blockDim.x / 32;
    int rows_per_split = (n + gridDim.y - 1) / gridDim.y;
    int j_start = blockIdx.y * rows_per_split;
    int j_end = min(n, j_start + rows_per_split);
    const size_t row_bytes = (size_t) (k / 64) * 36;
    const uint8_t * wg = blob;
    const uint8_t * wu = blob + (size_t) n * row_bytes;
    int n_sb = k / 16;
    for (int j = j_start + warp; j < j_end; j += n_warps) {
        const uint8_t * rg = wg + (size_t) j * row_bytes;
        const uint8_t * ru = wu + (size_t) j * row_bytes;
        float gs[MOE_TILE], us[MOE_TILE];
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) { gs[t] = 0.f; us[t] = 0.f; }
        for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
            int blk = sb_idx >> 2;
            int sb = sb_idx & 3;
            const uint8_t * bg = rg + (size_t) blk * 36;
            const uint8_t * bu = ru + (size_t) blk * 36;
            float dg = ue4m3(bg[sb]);
            float du = ue4m3(bu[sb]);
            const uint32_t * cg = reinterpret_cast<const uint32_t *>(bg + 4 + sb * 8);
            const uint32_t * cu = reinterpret_cast<const uint32_t *>(bu + 4 + sb * 8);
            // Decode 8 gate + 8 up weights for first half (cw0: elems 0..3 & 8..11) ONCE for all m tokens
            uint32_t gw0 = cg[0], uw0 = cu[0];
            float g0 = e2m1_f32(gw0 & 0xfu) * dg,        g8  = e2m1_f32((gw0 >> 4) & 0xfu) * dg;
            float g1 = e2m1_f32((gw0 >> 8) & 0xfu) * dg, g9  = e2m1_f32((gw0 >> 12) & 0xfu) * dg;
            float g2 = e2m1_f32((gw0 >> 16) & 0xfu) * dg,g10 = e2m1_f32((gw0 >> 20) & 0xfu) * dg;
            float g3 = e2m1_f32((gw0 >> 24) & 0xfu) * dg,g11 = e2m1_f32((gw0 >> 28) & 0xfu) * dg;
            float u0 = e2m1_f32(uw0 & 0xfu) * du,        u8  = e2m1_f32((uw0 >> 4) & 0xfu) * du;
            float u1 = e2m1_f32((uw0 >> 8) & 0xfu) * du, u9  = e2m1_f32((uw0 >> 12) & 0xfu) * du;
            float u2 = e2m1_f32((uw0 >> 16) & 0xfu) * du,u10 = e2m1_f32((uw0 >> 20) & 0xfu) * du;
            float u3 = e2m1_f32((uw0 >> 24) & 0xfu) * du,u11 = e2m1_f32((uw0 >> 28) & 0xfu) * du;
            int xoff = sb_idx * 16;
            for (int t = 0; t < m; ++t) {
                const float * xb = sx + t * k + xoff;
                float4 x0 = *reinterpret_cast<const float4 *>(xb);
                float4 x2 = *reinterpret_cast<const float4 *>(xb + 8);
                gs[t] += x0.x * g0 + x0.y * g1 + x0.z * g2 + x0.w * g3 + x2.x * g8 + x2.y * g9 + x2.z * g10 + x2.w * g11;
                us[t] += x0.x * u0 + x0.y * u1 + x0.z * u2 + x0.w * u3 + x2.x * u8 + x2.y * u9 + x2.z * u10 + x2.w * u11;
            }
            // Second half (cw1: elems 4..7 & 12..15)
            uint32_t gw1 = cg[1], uw1 = cu[1];
            float g4 = e2m1_f32(gw1 & 0xfu) * dg,        g12 = e2m1_f32((gw1 >> 4) & 0xfu) * dg;
            float g5 = e2m1_f32((gw1 >> 8) & 0xfu) * dg, g13 = e2m1_f32((gw1 >> 12) & 0xfu) * dg;
            float g6 = e2m1_f32((gw1 >> 16) & 0xfu) * dg,g14 = e2m1_f32((gw1 >> 20) & 0xfu) * dg;
            float g7 = e2m1_f32((gw1 >> 24) & 0xfu) * dg,g15 = e2m1_f32((gw1 >> 28) & 0xfu) * dg;
            float u4 = e2m1_f32(uw1 & 0xfu) * du,        u12 = e2m1_f32((uw1 >> 4) & 0xfu) * du;
            float u5 = e2m1_f32((uw1 >> 8) & 0xfu) * du, u13 = e2m1_f32((uw1 >> 12) & 0xfu) * du;
            float u6 = e2m1_f32((uw1 >> 16) & 0xfu) * du,u14 = e2m1_f32((uw1 >> 20) & 0xfu) * du;
            float u7 = e2m1_f32((uw1 >> 24) & 0xfu) * du,u15 = e2m1_f32((uw1 >> 28) & 0xfu) * du;
            for (int t = 0; t < m; ++t) {
                const float * xb = sx + t * k + xoff;
                float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
                float4 x3 = *reinterpret_cast<const float4 *>(xb + 12);
                gs[t] += x1.x * g4 + x1.y * g5 + x1.z * g6 + x1.w * g7 + x3.x * g12 + x3.y * g13 + x3.z * g14 + x3.w * g15;
                us[t] += x1.x * u4 + x1.y * u5 + x1.z * u6 + x1.w * u7 + x3.x * u12 + x3.y * u13 + x3.z * u14 + x3.w * u15;
            }
        }
        for (int t = 0; t < m; ++t) {
            float gv = warp_sum(gs[t]);
            float uv = warp_sum(us[t]);
            if (lane == 0) {
                gv *= sg;
                uv *= su;
                if (limit > 0.f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
                act[(size_t) (p0 + t) * n + j] = gv / (1.f + __expf(-gv)) * uv;
            }
        }
    }
}

__global__ void k_moe_nvfp4_down_tiled(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                                       const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                                       const float * __restrict__ weights, float * __restrict__ out, int k, int n) {
    extern __shared__ float sa[]; // [m][n]
    int g = blockIdx.x;
    int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sd = scales[(size_t) g * 4 + 2];
    const int p0 = group_pair0[g];
    for (int i = threadIdx.x; i < m * n; i += blockDim.x) {
        int t = i / n;
        sa[i] = act[(size_t) (p0 + t) * n + i % n];
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int n_warps = blockDim.x / 32;
    int rows_per_split = (k + gridDim.y - 1) / gridDim.y;
    int i_start = blockIdx.y * rows_per_split;
    int i_end = min(k, i_start + rows_per_split);
    const size_t gu_row_bytes = (size_t) (k / 64) * 36;
    const size_t d_row_bytes = (size_t) (n / 64) * 36;
    const uint8_t * wd = blob + (size_t) 2 * n * gu_row_bytes;
    int n_sb = n / 16;
    for (int i = i_start + warp; i < i_end; i += n_warps) {
        const uint8_t * rd = wd + (size_t) i * d_row_bytes;
        float ds[MOE_TILE];
        #pragma unroll
        for (int t = 0; t < MOE_TILE; ++t) ds[t] = 0.f;
        for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
            int blk = sb_idx >> 2;
            int sb = sb_idx & 3;
            const uint8_t * bd = rd + (size_t) blk * 36;
            float dd = ue4m3(bd[sb]);
            const uint32_t * cd = reinterpret_cast<const uint32_t *>(bd + 4 + sb * 8);
            uint32_t dw0 = cd[0], dw1 = cd[1];
            float w0  = e2m1_f32(dw0 & 0xfu) * dd,        w8  = e2m1_f32((dw0 >> 4) & 0xfu) * dd;
            float w1  = e2m1_f32((dw0 >> 8) & 0xfu) * dd, w9  = e2m1_f32((dw0 >> 12) & 0xfu) * dd;
            float w2  = e2m1_f32((dw0 >> 16) & 0xfu) * dd,w10 = e2m1_f32((dw0 >> 20) & 0xfu) * dd;
            float w3  = e2m1_f32((dw0 >> 24) & 0xfu) * dd,w11 = e2m1_f32((dw0 >> 28) & 0xfu) * dd;
            float w4  = e2m1_f32(dw1 & 0xfu) * dd,        w12 = e2m1_f32((dw1 >> 4) & 0xfu) * dd;
            float w5  = e2m1_f32((dw1 >> 8) & 0xfu) * dd, w13 = e2m1_f32((dw1 >> 12) & 0xfu) * dd;
            float w6  = e2m1_f32((dw1 >> 16) & 0xfu) * dd,w14 = e2m1_f32((dw1 >> 20) & 0xfu) * dd;
            float w7  = e2m1_f32((dw1 >> 24) & 0xfu) * dd,w15 = e2m1_f32((dw1 >> 28) & 0xfu) * dd;
            int aoff = sb_idx * 16;
            for (int t = 0; t < m; ++t) {
                const float * ab = sa + t * n + aoff;
                float4 a0 = *reinterpret_cast<const float4 *>(ab);
                float4 a1 = *reinterpret_cast<const float4 *>(ab + 4);
                float4 a2 = *reinterpret_cast<const float4 *>(ab + 8);
                float4 a3 = *reinterpret_cast<const float4 *>(ab + 12);
                ds[t] += a0.x * w0 + a0.y * w1 + a0.z * w2 + a0.w * w3 +
                         a1.x * w4 + a1.y * w5 + a1.z * w6 + a1.w * w7 +
                         a2.x * w8 + a2.y * w9 + a2.z * w10 + a2.w * w11 +
                         a3.x * w12 + a3.y * w13 + a3.z * w14 + a3.w * w15;
            }
        }
        for (int t = 0; t < m; ++t) {
            float dv = warp_sum(ds[t]);
            if (lane == 0) {
                int pair = p0 + t;
                atomicAdd(out + (size_t) group_tokens[g * MOE_TILE + t] * k + i, dv * sd * weights[pair]);
            }
        }
    }
}

static int ensure_tiled_smem_attr_cur_dev() {
    static uint32_t mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 32 && (mask & (1u << dev))) return 0;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    int want = optin > 0 && optin < 200 * 1024 ? optin : 200 * 1024;
    cudaError_t e1 = cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_tiled, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaError_t e2 = cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_tiled, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        snprintf(last_error, sizeof(last_error), "tiled MoE shared memory dev %d: %s", dev, cudaGetErrorString(e1 != cudaSuccess ? e1 : e2));
        return 1;
    }
    if (dev >= 0 && dev < 32) mask |= (1u << dev);
    return 0;
}

static int launch_moe_nvfp4_gate_up_tiled_on(cudaStream_t stream, const float * x, const uint8_t * const * blobs, const float * scales,
                                             const int * group_tokens, const int * group_m, const int * group_pair0,
                                             float * act, int n_groups, int max_m, int k, int n, float limit) {
    if (ensure_tiled_smem_attr_cur_dev() != 0) return 1;
    int warps = 8;
    int row_splits = n_groups < 64 ? min(16, max(1, (64 + n_groups - 1) / max(1, n_groups))) : 1;
    dim3 grid(n_groups, row_splits);
    size_t smem = (size_t) max(1, min(MOE_TILE, max_m)) * k * sizeof(float);
    k_moe_nvfp4_gate_up_tiled<<<grid, 32 * warps, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
    CHECK(cudaGetLastError());
    return 0;
}

static int launch_moe_nvfp4_down_tiled_on(cudaStream_t stream, const uint8_t * const * blobs, const float * scales, const float * act,
                                          const int * group_tokens, const int * group_m, const int * group_pair0,
                                          const float * weights, float * out, int n_groups, int max_m, int k, int n) {
    if (ensure_tiled_smem_attr_cur_dev() != 0) return 1;
    int warps = 8;
    int row_splits = n_groups < 64 ? min(16, max(1, (64 + n_groups - 1) / max(1, n_groups))) : 1;
    dim3 grid(n_groups, row_splits);
    size_t smem = (size_t) max(1, min(MOE_TILE, max_m)) * n * sizeof(float);
    k_moe_nvfp4_down_tiled<<<grid, 32 * warps, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_nvfp4_gate_up_tiled(const float * x, const uint8_t * const * blobs, const float * scales, const int * group_tokens, const int * group_m,
                                          const int * group_pair0, float * act, int n_groups, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_gate_up_tiled");
    return launch_moe_nvfp4_gate_up_tiled_on(g_stream, x, blobs, scales, group_tokens, group_m, group_pair0, act, n_groups, MOE_TILE, k, n, limit);
}

extern "C" int lk_moe_nvfp4_down_tiled(const uint8_t * const * blobs, const float * scales, const float * act, const int * group_tokens, const int * group_m,
                                       const int * group_pair0, const float * weights, float * out, int n_groups, int k, int n) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_down_tiled");
    return launch_moe_nvfp4_down_tiled_on(g_stream, blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, n_groups, MOE_TILE, k, n);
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

// Measure peer->local D2D copy bandwidth (GB/s). P2P over a PCIe host bridge
// (PHB) can be slower than host->device DMA; a peer expert tier only pays off
// when this beats host fills (NVLink / PIX / PXB topologies).
extern "C" int lk_cuda_peer_bandwidth(int peer_dev, float * gbps) {
    const size_t N = 64UL << 20;
    float *loc = nullptr, *rem = nullptr;
    if (cudaMalloc(&loc, N) != cudaSuccess) return 1;
    rem = (float *) lk_cuda_malloc_on(peer_dev, N);
    if (!rem) { cudaFree(loc); return 1; }
    cudaMemset(loc, 0, N);
    cudaMemcpy(rem, loc, N, cudaMemcpyDefault); // warm the mapping
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int r = 0; r < 3; ++r) cudaMemcpyAsync(loc, rem, N, cudaMemcpyDefault, g_stream);
    cudaEventRecord(b);
    cudaDeviceSynchronize();
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaFree(loc);
    lk_cuda_free_on(peer_dev, rem);
    if (ms <= 0) return 1;
    *gbps = (float) ((double) N * 3 / 1e9 / (ms / 1e3));
    return 0;
}

// ---------------------------------------------------------------- Hy4-flash fused ops & Q8 MLA

__global__ void k_add_scalar(const float * __restrict__ x, float s, float * __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + s;
}

extern "C" int lk_add_scalar(const float * x, float s, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_add_scalar");
    int t = 256;
    k_add_scalar<<<(n + t - 1) / t, t, 0, g_stream>>>(x, s, out, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Copy front [0..head_dim-rot_dim) and apply Norm-style RoPE to trailing [head_dim-rot_dim..head_dim).
__global__ void k_rope_tail(const float * __restrict__ x, const int * __restrict__ pos, float * __restrict__ out,
                            int n_tokens, int n_heads, int head_dim, int rot_dim, float theta) {
    int half_hd = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs_per_tok = n_heads * half_hd;
    if (idx >= n_tokens * pairs_per_tok) return;
    int t = idx / pairs_per_tok;
    int rem = idx % pairs_per_tok;
    int h = rem / half_hd;
    int pair = rem % half_hd;
    int front_pairs = (head_dim - rot_dim) / 2;
    size_t off = ((size_t) t * n_heads + h) * head_dim + 2 * pair;
    float x0 = x[off];
    float x1 = x[off + 1];
    if (pair < front_pairs) {
        out[off] = x0;
        out[off + 1] = x1;
    } else {
        int i = pair - front_pairs;
        float p = (float) pos[t];
        float freq = powf(theta, -2.0f * (float) i / (float) rot_dim);
        float s, c;
        sincosf(p * freq, &s, &c);
        out[off] = x0 * c - x1 * s;
        out[off + 1] = x0 * s + x1 * c;
    }
}

extern "C" int lk_rope_tail(const float * x, const int * pos, float * out,
                            int n_tokens, int n_heads, int head_dim, int rot_dim, float theta) {
    if (trace_enabled()) trace_pending("lk_rope_tail");
    int total = n_tokens * n_heads * (head_dim / 2);
    int t = 256;
    k_rope_tail<<<(total + t - 1) / t, t, 0, g_stream>>>(x, pos, out, n_tokens, n_heads, head_dim, rot_dim, theta);
    CHECK(cudaGetLastError());
    return 0;
}

// Fused Hy4 hyper-connection pre-mixer:
// Pass 1: grid(n_tokens, 2*hc + 1), 256 threads.
//   blockIdx.y == 2*hc computes inv_rms[t] = rsqrt(mean(x[t]^2) + rms_eps).
//   blockIdx.y < 2*hc computes dot(w_fn[y], x[t]).
// Output stored in scratch[t * (2*hc + 1) + y].
__global__ void k_hy4_hc_dots_f32(const float * __restrict__ x, const float * __restrict__ w_fn,
                                  float rms_eps, int hc, int cols, float * __restrict__ scratch) {
    int t = blockIdx.x;
    int y = blockIdx.y;
    int n_out = 2 * hc;
    const float * xr = x + (size_t) t * cols;
    float acc = 0.f;
    int cols4 = cols / 4;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    if (y == n_out) {
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 v = x4[i];
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int i = cols4 * 4 + threadIdx.x; i < cols; i += blockDim.x) {
            float v = xr[i];
            acc += v * v;
        }
    } else {
        const float * wr = w_fn + (size_t) y * cols;
        const float4 * w4 = reinterpret_cast<const float4 *>(wr);
        for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
            float4 vx = x4[i];
            float4 vw = w4[i];
            acc += vx.x * vw.x + vx.y * vw.y + vx.z * vw.z + vx.w * vw.w;
        }
        for (int i = cols4 * 4 + threadIdx.x; i < cols; i += blockDim.x) {
            acc += xr[i] * wr[i];
        }
    }
    __shared__ float sm[8];
    acc = warp_sum(acc);
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = lane < (blockDim.x / 32) ? sm[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) {
            if (y == n_out) {
                scratch[(size_t) t * (n_out + 1) + n_out] = rsqrtf(v / (float) cols + rms_eps);
            } else {
                scratch[(size_t) t * (n_out + 1) + y] = v;
            }
        }
    }
}

// Pass 2: derive pre/post gates from scratch and combine streams cur[t, c] = sum_i x[t, i*n + c] * pre[i].
__global__ void k_hy4_hc_combine(const float * __restrict__ x, const float * __restrict__ scratch,
                                 const float * __restrict__ base_pre, const float * __restrict__ base_post,
                                 float s_pre, float s_post, float magnitude, float hc_eps,
                                 int hc, int n, float * __restrict__ cur, float * __restrict__ post) {
    int t = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    int n_out = 2 * hc;
    const float * sc = scratch + (size_t) t * (n_out + 1);
    float inv_rms = sc[n_out];
    float pre_g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < hc) {
            float m_pre = sc[i] * inv_rms * s_pre + base_pre[i];
            pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
        }
    }
    if (blockIdx.y == 0 && threadIdx.x < hc) {
        int i = threadIdx.x;
        float m_post = sc[hc + i] * inv_rms * s_post + base_post[i];
        post[(size_t) t * hc + i] = magnitude / (1.f + expf(-m_post)) + hc_eps;
    }
    if (c >= n) return;
    const float * xr = x + (size_t) t * hc * n;
    float sum = 0.f;
    for (int i = 0; i < hc; ++i) {
        sum += xr[(size_t) i * n + c] * pre_g[i];
    }
    cur[(size_t) t * n + c] = sum;
}

extern "C" int lk_hy4_hc_pre_f32(const float * x, const float * w_fn, const float * base_pre, const float * base_post,
                                 float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                 int n_tokens, int hc, int n, float * scratch, float * cur, float * post) {
    if (trace_enabled()) trace_pending("lk_hy4_hc_pre_f32");
    dim3 g1(n_tokens, 2 * hc + 1);
    k_hy4_hc_dots_f32<<<g1, 256, 0, g_stream>>>(x, w_fn, rms_eps, hc, hc * n, scratch);
    CHECK(cudaGetLastError());
    int threads = 256;
    dim3 g2(n_tokens, (n + threads - 1) / threads);
    k_hy4_hc_combine<<<g2, threads, 0, g_stream>>>(x, scratch, base_pre, base_post, s_pre, s_post, magnitude, hc_eps, hc, n, cur, post);
    CHECK(cudaGetLastError());
    return 0;
}

// Device-side Hy4 router top-k (E <= 1024, k <= 32).
__global__ void k_hy4_route_topk(const float * __restrict__ logits, const float * __restrict__ bias,
                                 int n_experts, int k, int router_sigmoid, int normalize, float scale,
                                 uint32_t * __restrict__ out_ids, float * __restrict__ out_weights,
                                 const int * __restrict__ held, float prior) {
    __shared__ float s_prob[1024];
    __shared__ float s_score[1024];
    __shared__ float s_bval[8];
    __shared__ int s_bidx[8];
    __shared__ uint32_t s_ids[32];
    __shared__ float s_ws[32];

    int t = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;
    const float * row = logits + (size_t) t * n_experts;

    if (router_sigmoid) {
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float p = 1.f / (1.f + expf(-row[e]));
            s_prob[e] = p;
            s_score[e] = p + (bias ? bias[e] : 0.f) + ((held && held[e] >= 0) ? prior : 0.f);
        }
        __syncthreads();
    } else {
        float lmax = -INFINITY;
        for (int e = tid; e < n_experts; e += blockDim.x) lmax = fmaxf(lmax, row[e]);
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
        if (lane == 0) s_bval[warp] = lmax;
        __syncthreads();
        if (warp == 0) {
            float v = lane < (blockDim.x / 32) ? s_bval[lane] : -INFINITY;
            for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            if (lane == 0) s_bval[0] = v;
        }
        __syncthreads();
        float rmax = s_bval[0];
        float lsum = 0.f;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float ex = expf(row[e] - rmax);
            s_prob[e] = ex;
            lsum += ex;
        }
        lsum = warp_sum(lsum);
        if (lane == 0) s_bval[warp] = lsum;
        __syncthreads();
        if (warp == 0) {
            float v = lane < (blockDim.x / 32) ? s_bval[lane] : 0.f;
            v = warp_sum(v);
            if (lane == 0) s_bval[0] = v;
        }
        __syncthreads();
        float inv_sum = 1.f / s_bval[0];
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float p = s_prob[e] * inv_sum;
            s_prob[e] = p;
            s_score[e] = p + (bias ? bias[e] : 0.f) + ((held && held[e] >= 0) ? prior : 0.f);
        }
        __syncthreads();
    }

    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = n_experts;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float v = s_score[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bval[warp] = bv;
            s_bidx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float v = lane < (blockDim.x / 32) ? s_bval[lane] : -INFINITY;
            int idx = lane < (blockDim.x / 32) ? s_bidx[lane] : n_experts;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, off);
                int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) {
                s_ids[r] = (uint32_t) idx;
                s_ws[r] = s_prob[idx];
                s_score[idx] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += s_ws[r];
        sum = fmaxf(sum, 6.1035156e-5f);
        float mult = (normalize ? (1.f / sum) : 1.f) * scale;
        for (int r = 0; r < k; ++r) {
            out_ids[(size_t) t * k + r] = s_ids[r];
            out_weights[(size_t) t * k + r] = s_ws[r] * mult;
        }
    }
}

extern "C" int lk_hy4_route_topk(const float * logits, const float * bias, int n_tokens, int n_experts, int k,
                                 int router_sigmoid, int normalize, float scale, uint32_t * out_ids, float * out_weights,
                                 const int * held, float prior) {
    if (trace_enabled()) trace_pending("lk_hy4_route_topk");
    if (n_experts > 1024 || k > 32) return 1;
    k_hy4_route_topk<<<n_tokens, 256, 0, g_stream>>>(logits, bias, n_experts, k, router_sigmoid, normalize, scale, out_ids, out_weights, held, prior);
    CHECK(cudaGetLastError());
    return 0;
}

// Direct Q8_0 MLA query absorption: reads wk_b [n_heads * kv_lora, nope] directly
// from Q8_0 with zero F32 dequantization scratch, tiled up to 16 tokens per block.
#define MLA_Q8_TILE 16
__global__ void k_mla_absorb_q8(const float * __restrict__ q, const uint8_t * __restrict__ wkb, float * __restrict__ out,
                                int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    extern __shared__ float sq[]; // [MLA_Q8_TILE][nope]
    int h = blockIdx.x;
    int t0 = blockIdx.y * MLA_Q8_TILE;
    int mt = min(MLA_Q8_TILE, n_tokens - t0);
    int key_mla = nope + rope;
    int row_len = kv_lora + rope;
    for (int i = threadIdx.x; i < mt * nope; i += blockDim.x) {
        int ti = i / nope;
        int d = i % nope;
        sq[i] = q[((size_t) (t0 + ti) * n_heads + h) * key_mla + d];
    }
    if (blockIdx.z == 0) {
        for (int i = threadIdx.x; i < mt * rope; i += blockDim.x) {
            int ti = i / rope;
            int d = i % rope;
            out[((size_t) (t0 + ti) * n_heads + h) * row_len + kv_lora + d] =
                q[((size_t) (t0 + ti) * n_heads + h) * key_mla + nope + d];
        }
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int r = blockIdx.z * (blockDim.x / 32) + warp;
    if (r >= kv_lora) return;
    const int nb = nope / 32;
    const uint8_t * wr = wkb + ((size_t) h * kv_lora + r) * nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32;
    float acc[MLA_Q8_TILE];
    #pragma unroll
    for (int ti = 0; ti < MLA_Q8_TILE; ++ti) acc[ti] = 0.f;
    for (int c = 0; c < nope; c += 128) {
        if (c + e0 < nope) {
            const size_t bi = (size_t) (c / 32 + blk) * 34;
            uint qword = unaligned_uint4(wr + bi + 2 + off);
            const int8_t * qq = reinterpret_cast<const int8_t *>(&qword);
            const float d = f16_to_f32((uint16_t) (wr[bi] | (wr[bi + 1] << 8)));
            const float w0 = qq[0] * d, w1 = qq[1] * d, w2 = qq[2] * d, w3 = qq[3] * d;
            for (int ti = 0; ti < mt; ++ti) {
                const float4 xv = *reinterpret_cast<const float4 *>(sq + ti * nope + c + e0);
                acc[ti] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        }
    }
    for (int ti = 0; ti < mt; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) out[((size_t) (t0 + ti) * n_heads + h) * row_len + r] = s;
    }
}

__global__ void k_mla_copy_rope(const float * __restrict__ q, float * __restrict__ out,
                                int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_tokens * n_heads * rope;
    if (idx >= total) return;
    int r = (int) (idx % rope);
    size_t th = idx / rope;
    int key_mla = nope + rope;
    int row_len = kv_lora + rope;
    out[th * row_len + kv_lora + r] = q[th * key_mla + nope + r];
}

// Forward declarations for cuBLAS FP16 Tensor Core MLA absorb / vproj (n_tokens >= 16).
static int mla_absorb_q8_tc(const float * q, const uint8_t * wkb, float * out,
                            int n_tokens, int n_heads, int nope, int kv_lora, int rope);
static int mla_vproj_q8_tc(const float * a, const uint8_t * wvb, float * out,
                           int n_tokens, int n_heads, int value_mla, int kv_lora);

extern "C" int lk_mla_absorb_q8(const float * q, const uint8_t * wkb, float * out,
                                int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_mla_absorb_q8");
    if (n_tokens >= 16 && (nope % 32) == 0) {
        if (mla_absorb_q8_tc(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope) == 0) return 0;
    }
    int warps = 8;
    dim3 grid(n_heads, (n_tokens + MLA_Q8_TILE - 1) / MLA_Q8_TILE, (kv_lora + warps - 1) / warps);
    size_t smem = (size_t) MLA_Q8_TILE * nope * sizeof(float);
    k_mla_absorb_q8<<<grid, 32 * warps, smem, g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

// Direct Q8_0 MLA value up-projection: reads wv_b [n_heads * value_mla, kv_lora]
// directly from Q8_0 with zero F32 dequantization scratch, tiled up to 16 tokens per block.
__global__ void k_mla_vproj_q8(const float * __restrict__ a, const uint8_t * __restrict__ wvb, float * __restrict__ out,
                               int n_tokens, int n_heads, int value_mla, int kv_lora) {
    extern __shared__ float sa[]; // [MLA_Q8_TILE][kv_lora]
    int h = blockIdx.x;
    int t0 = blockIdx.y * MLA_Q8_TILE;
    int mt = min(MLA_Q8_TILE, n_tokens - t0);
    for (int i = threadIdx.x; i < mt * kv_lora; i += blockDim.x) {
        int ti = i / kv_lora;
        int d = i % kv_lora;
        sa[i] = a[((size_t) (t0 + ti) * n_heads + h) * kv_lora + d];
    }
    __syncthreads();
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int r = blockIdx.z * (blockDim.x / 32) + warp;
    if (r >= value_mla) return;
    const int nb = kv_lora / 32;
    const uint8_t * wr = wvb + ((size_t) h * value_mla + r) * nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 / 32;
    const int off = e0 % 32;
    float acc[MLA_Q8_TILE];
    #pragma unroll
    for (int ti = 0; ti < MLA_Q8_TILE; ++ti) acc[ti] = 0.f;
    for (int c = 0; c < kv_lora; c += 128) {
        if (c + e0 < kv_lora) {
            const size_t bi = (size_t) (c / 32 + blk) * 34;
            uint qword = unaligned_uint4(wr + bi + 2 + off);
            const int8_t * qq = reinterpret_cast<const int8_t *>(&qword);
            const float d = f16_to_f32((uint16_t) (wr[bi] | (wr[bi + 1] << 8)));
            const float w0 = qq[0] * d, w1 = qq[1] * d, w2 = qq[2] * d, w3 = qq[3] * d;
            for (int ti = 0; ti < mt; ++ti) {
                const float4 xv = *reinterpret_cast<const float4 *>(sa + ti * kv_lora + c + e0);
                acc[ti] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        }
    }
    for (int ti = 0; ti < mt; ++ti) {
        float s = warp_sum(acc[ti]);
        if (lane == 0) out[((size_t) (t0 + ti) * n_heads + h) * value_mla + r] = s;
    }
}

extern "C" int lk_mla_vproj_q8(const float * a, const uint8_t * wvb, float * out,
                               int n_tokens, int n_heads, int value_mla, int kv_lora) {
    if (trace_enabled()) trace_pending("lk_mla_vproj_q8");
    if (n_tokens >= 16 && (kv_lora % 32) == 0) {
        if (mla_vproj_q8_tc(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) return 0;
    }
    int warps = 8;
    dim3 grid(n_heads, (n_tokens + MLA_Q8_TILE - 1) / MLA_Q8_TILE, (value_mla + warps - 1) / warps);
    size_t smem = (size_t) MLA_Q8_TILE * kv_lora * sizeof(float);
    k_mla_vproj_q8<<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_kv_write_single(const float * __restrict__ k, float * __restrict__ kc,
                                  const int * __restrict__ slots, int n_tokens, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * row_len) return;
    int t = idx / row_len;
    int d = idx % row_len;
    kc[(size_t) slots[t] * row_len + d] = k[idx];
}

extern "C" int lk_kv_write_single(const float * k, float * kc, const int * slots, int n_tokens, int row_len) {
    if (trace_enabled()) trace_pending("lk_kv_write_single");
    int n = n_tokens * row_len;
    int t = 256;
    k_kv_write_single<<<(n + t - 1) / t, t, 0, g_stream>>>(k, kc, slots, n_tokens, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

// Stream-ordered D2H copy + sync on g_stream only (never stalls copy stream!).
extern "C" int lk_cuda_memcpy_d2h_stream(void * dst, const void * src, size_t bytes) {
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream));
    CHECK(cudaStreamSynchronize(g_stream));
    return 0;
}

__global__ void k_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" int lk_add_inplace(float * dst, const float * src, int n) {
    if (trace_enabled()) trace_pending("lk_add_inplace");
    int t = 256;
    k_add_inplace<<<(n + t - 1) / t, t, 0, g_stream>>>(dst, src, n);
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- Dual-GPU Compute Peer Engine
// Peer GPU owns its own resident expert slots in local GDDR7 (617 GB/s!) and
// executes NVFP4 MoE kernels on its own compute stream. Only the tiny activation
// tensor x [m, hidden] (6 KB for m=1) and partial output out [m, hidden] cross
// PCIe (~5.3 us via cudaMemcpyPeerAsync, or host-staged fallback if P2P blocked).

struct PrefillRingState {
    static const int N_SLOTS = 3;
    uint8_t * h_ring[N_SLOTS] = {nullptr, nullptr, nullptr};
    uint8_t * d_ring[N_SLOTS] = {nullptr, nullptr, nullptr};
    cudaEvent_t dma_ev[N_SLOTS] = {nullptr, nullptr, nullptr};
    cudaEvent_t done_ev[N_SLOTS] = {nullptr, nullptr, nullptr};
    size_t slot_cap = 0;

    int * d_tokens = nullptr;
    float * d_weights = nullptr;
    size_t pair_cap = 0;

    __half * d_xe = nullptr;
    float * d_g = nullptr;
    float * d_u = nullptr;
    __half * d_act = nullptr;
    float * d_y = nullptr;
    size_t me_cap = 0;
};

struct PeerComputeState {
    bool initialized = false;
    bool p2p_copy_ok = false;
    int main_dev = 0;
    int peer_dev = -1;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ready_ev = nullptr;     // recorded on main_dev g_stream
    cudaEvent_t done_ev = nullptr;      // recorded on peer_dev stream
    cudaEvent_t copy_ev = nullptr;      // recorded on peer_dev copy_stream
    // Reusable peer device buffers (grown geometrically, never freed per-layer)
    float * d1_x = nullptr;
    size_t d1_x_cap = 0;
    float * d1_xe = nullptr;
    size_t d1_xe_cap = 0;
    float * d1_out = nullptr;
    size_t d1_out_cap = 0;
    float * d1_act = nullptr;
    size_t d1_act_cap = 0;
    uint8_t * d1_meta = nullptr;
    size_t d1_meta_cap = 0;
    // Reusable pinned host buffers (metadata + fallback staging if !p2p_copy_ok)
    uint8_t * h_meta = nullptr;
    size_t h_meta_cap = 0;
    float * h_stage = nullptr;
    size_t h_stage_cap = 0;
    // Reusable main-device receive buffer for peer partial sum
    float * d0_out = nullptr;
    size_t d0_out_cap = 0;
    // Peer Tensor Core prefill state (cuBLAS + 4.5 MiB FP16 weight scratch + 3-slot ring)
    cublasHandle_t cublas = nullptr;
    __half * d1_tc_w = nullptr;
    size_t d1_tc_w_cap = 0;
    PrefillRingState pr;
};

static PeerComputeState g_peers[8];

static bool ensure_dev_buf_on(int dev, void ** ptr, size_t * cap, size_t need) {
    if (need <= *cap && *ptr) return true;
    int cur = 0; cudaGetDevice(&cur);
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (*ptr) cudaFree(*ptr);
    size_t alloc_sz = need < 65536 ? 65536 : (need + (need >> 1));
    alloc_sz = (alloc_sz + 255) & ~255ULL;
    void * p = nullptr;
    cudaError_t e = cudaMalloc(&p, alloc_sz);
    cudaSetDevice(cur);
    if (e != cudaSuccess) { *ptr = nullptr; *cap = 0; return false; }
    *ptr = p;
    *cap = alloc_sz;
    return true;
}

static bool ensure_pinned_buf(void ** ptr, size_t * cap, size_t need) {
    if (need <= *cap && *ptr) return true;
    if (*ptr) cudaFreeHost(*ptr);
    size_t alloc_sz = need < 65536 ? 65536 : (need + (need >> 1));
    alloc_sz = (alloc_sz + 255) & ~255ULL;
    void * p = nullptr;
    if (cudaHostAlloc(&p, alloc_sz, cudaHostAllocDefault) != cudaSuccess) {
        *ptr = nullptr; *cap = 0; return false;
    }
    *ptr = p;
    *cap = alloc_sz;
    return true;
}

extern "C" int lk_peer_init(int main_dev, int peer_dev) {
    if (peer_dev < 0 || peer_dev >= 8 || peer_dev == main_dev) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    if (ps.initialized && ps.main_dev == main_dev) return 0;
    int cur = 0;
    cudaGetDevice(&cur);
    work_stream();

    // Try bidirectional P2P enable + verify small cudaMemcpyPeer actually preserves data
    bool p2p = false;
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, main_dev, peer_dev) == cudaSuccess &&
        cudaDeviceCanAccessPeer(&can10, peer_dev, main_dev) == cudaSuccess && can01 && can10) {
        cudaSetDevice(main_dev);
        cudaError_t e1 = cudaDeviceEnablePeerAccess(peer_dev, 0);
        cudaSetDevice(peer_dev);
        cudaError_t e2 = cudaDeviceEnablePeerAccess(main_dev, 0);
        if ((e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) &&
            (e2 == cudaSuccess || e2 == cudaErrorPeerAccessAlreadyEnabled)) {
            // Verify actual roundtrip cudaMemcpyPeer correctness (guards against broken IOMMU!)
            const int N = 256;
            float h_in[N], h_out[N];
            for (int i = 0; i < N; ++i) h_in[i] = (float) i * 1.25f - 50.f;
            float * a0 = nullptr, * a1 = nullptr;
            cudaSetDevice(main_dev);
            if (cudaMalloc(&a0, N * 4) == cudaSuccess) {
                cudaSetDevice(peer_dev);
                if (cudaMalloc(&a1, N * 4) == cudaSuccess) {
                    cudaSetDevice(main_dev);
                    cudaMemcpy(a0, h_in, N * 4, cudaMemcpyHostToDevice);
                    cudaMemcpyPeer(a1, peer_dev, a0, main_dev, N * 4);
                    cudaMemset(a0, 0, N * 4);
                    cudaMemcpyPeer(a0, main_dev, a1, peer_dev, N * 4);
                    cudaMemcpy(h_out, a0, N * 4, cudaMemcpyDeviceToHost);
                    p2p = true;
                    for (int i = 0; i < N; ++i) if (h_out[i] != h_in[i]) { p2p = false; break; }
                    cudaSetDevice(peer_dev); cudaFree(a1);
                }
                cudaSetDevice(main_dev); cudaFree(a0);
            }
        }
    }

    cudaSetDevice(main_dev);
    if (!ps.ready_ev) {
        if (cudaEventCreateWithFlags(&ps.ready_ev, cudaEventDisableTiming) != cudaSuccess) { cudaSetDevice(cur); return 1; }
    }
    cudaSetDevice(peer_dev);
    if (!ps.stream) {
        if (cudaStreamCreateWithFlags(&ps.stream, cudaStreamNonBlocking) != cudaSuccess) { cudaSetDevice(cur); return 1; }
    }
    if (!ps.copy_stream) {
        if (cudaStreamCreateWithFlags(&ps.copy_stream, cudaStreamNonBlocking) != cudaSuccess) { cudaSetDevice(cur); return 1; }
    }
    if (!ps.done_ev) {
        if (cudaEventCreateWithFlags(&ps.done_ev, cudaEventDisableTiming) != cudaSuccess) { cudaSetDevice(cur); return 1; }
    }
    if (!ps.copy_ev) {
        if (cudaEventCreateWithFlags(&ps.copy_ev, cudaEventDisableTiming) != cudaSuccess) { cudaSetDevice(cur); return 1; }
    }
    ensure_tiled_smem_attr_cur_dev();
    cudaSetDevice(cur);

    ps.initialized = true;
    ps.p2p_copy_ok = p2p;
    ps.main_dev = main_dev;
    ps.peer_dev = peer_dev;
    return 0;
}

extern "C" int lk_peer_copy_fill(int peer_dev, void * dst, const void * src, size_t bytes) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);
    cudaSetDevice(peer_dev);
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ps.copy_stream);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}

extern "C" int lk_peer_copy_event_record(int peer_dev) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);
    cudaSetDevice(peer_dev);
    cudaError_t e = cudaEventRecord(ps.copy_ev, ps.copy_stream);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}

extern "C" int lk_peer_copy_event_wait(int peer_dev) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);
    cudaSetDevice(peer_dev);
    cudaError_t e = cudaStreamWaitEvent(ps.stream, ps.copy_ev, 0);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}
extern "C" int lk_peer_copy_event_sync(int peer_dev) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);
    cudaSetDevice(peer_dev);
    cudaError_t e = cudaEventSynchronize(ps.copy_ev);
    cudaSetDevice(cur);
    return e == cudaSuccess ? 0 : 1;
}

static size_t align16(size_t v) { return (v + 15) & ~15ULL; }

extern "C" int lk_peer_moe_launch(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int ffn, float limit,
                                  const void * const * host_blob_ptrs, const float * host_scales,
                                  const int * host_exp_first, const int * host_exp_len, int n_experts,
                                  const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_pairs <= 0 || n_experts <= 0) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);

    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    size_t act_bytes = (size_t) n_pairs * ffn * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_act, &ps.d1_act_cap, act_bytes)) return 1;
    if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_bytes)) return 1;

    int max_per_exp = 0;
    for (int e = 0; e < n_experts; ++e) if (host_exp_len[e] > max_per_exp) max_per_exp = host_exp_len[e];
    bool tiled = max_per_exp > 1;

    // Pack all metadata into ONE contiguous pinned buffer -> ONE async H2D transfer to peer_dev!
    size_t meta_bytes = 0;
    int n_groups = 0;
    size_t off_ptrs = 0, off_sc = 0, off_tok = 0, off_w = 0, off_gm = 0, off_gp0 = 0;
    if (tiled) {
        for (int e = 0; e < n_experts; ++e) n_groups += (host_exp_len[e] + MOE_TILE - 1) / MOE_TILE;
        off_ptrs = 0;
        off_sc   = align16(off_ptrs + (size_t) n_groups * sizeof(void *));
        off_tok  = align16(off_sc   + (size_t) n_groups * 4 * sizeof(float));
        off_gm   = align16(off_tok  + (size_t) n_groups * MOE_TILE * sizeof(int));
        off_gp0  = align16(off_gm   + (size_t) n_groups * sizeof(int));
        off_w    = align16(off_gp0  + (size_t) n_groups * sizeof(int));
        meta_bytes = align16(off_w  + (size_t) n_pairs * sizeof(float));
    } else {
        size_t xe_bytes = (size_t) n_pairs * hidden * sizeof(float);
        if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_xe, &ps.d1_xe_cap, xe_bytes)) return 1;
        off_ptrs = 0;
        off_sc   = align16(off_ptrs + (size_t) n_pairs * sizeof(void *));
        off_tok  = align16(off_sc   + (size_t) n_pairs * 4 * sizeof(float));
        off_w    = align16(off_tok  + (size_t) n_pairs * sizeof(int));
        meta_bytes = align16(off_w  + (size_t) n_pairs * sizeof(float));
    }
    if (!ensure_pinned_buf((void **) &ps.h_meta, &ps.h_meta_cap, meta_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_meta, &ps.d1_meta_cap, meta_bytes)) return 1;

    // Wait for any prior peer launch that might still be reading h_meta?
    // Since CPU joins the previous layer before entering the next layer, h_meta is always free here!
    if (tiled) {
        const void ** hp = (const void **) (ps.h_meta + off_ptrs);
        float * hsc = (float *) (ps.h_meta + off_sc);
        int * hgt = (int *) (ps.h_meta + off_tok);
        int * hgm = (int *) (ps.h_meta + off_gm);
        int * hgp0 = (int *) (ps.h_meta + off_gp0);
        float * hw = (float *) (ps.h_meta + off_w);
        memcpy(hw, host_pair_weights, (size_t) n_pairs * sizeof(float));
        int gi = 0;
        for (int e = 0; e < n_experts; ++e) {
            int first = host_exp_first[e];
            int len = host_exp_len[e];
            for (int c = 0; c < len; c += MOE_TILE) {
                int mc = (len - c < MOE_TILE) ? (len - c) : MOE_TILE;
                hp[gi] = host_blob_ptrs[e];
                memcpy(hsc + gi * 4, host_scales + e * 4, 4 * sizeof(float));
                hgm[gi] = mc;
                hgp0[gi] = first + c;
                for (int t = 0; t < MOE_TILE; ++t) {
                    hgt[gi * MOE_TILE + t] = (t < mc) ? host_pair_tokens[first + c + t] : 0;
                }
                ++gi;
            }
        }
    } else {
        const void ** hp = (const void **) (ps.h_meta + off_ptrs);
        float * hsc = (float *) (ps.h_meta + off_sc);
        int * htok = (int *) (ps.h_meta + off_tok);
        float * hw = (float *) (ps.h_meta + off_w);
        memcpy(htok, host_pair_tokens, (size_t) n_pairs * sizeof(int));
        memcpy(hw, host_pair_weights, (size_t) n_pairs * sizeof(float));
        for (int e = 0; e < n_experts; ++e) {
            int first = host_exp_first[e];
            int len = host_exp_len[e];
            for (int j = 0; j < len; ++j) {
                hp[first + j] = host_blob_ptrs[e];
                memcpy(hsc + (first + j) * 4, host_scales + e * 4, 4 * sizeof(float));
            }
        }
    }

    // 1. Signal x ready on main_dev g_stream
    cudaSetDevice(main_dev);
    cudaEventRecord(ps.ready_ev, g_stream);

    // 2. Switch to peer_dev: wait for x, copy x, upload metadata, run MoE on peer_dev, copy out back!
    cudaSetDevice(peer_dev);
    cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0);
    if (ps.p2p_copy_ok) {
        cudaMemcpyPeerAsync(ps.d1_x, peer_dev, d0_x, main_dev, x_bytes, ps.stream);
    } else {
        if (!ensure_pinned_buf((void **) &ps.h_stage, &ps.h_stage_cap, x_bytes)) { cudaSetDevice(cur); return 1; }
        cudaSetDevice(main_dev);
        cudaMemcpyAsync(ps.h_stage, d0_x, x_bytes, cudaMemcpyDeviceToHost, g_stream);
        cudaEventRecord(ps.ready_ev, g_stream);
        cudaSetDevice(peer_dev);
        cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0);
        cudaMemcpyAsync(ps.d1_x, ps.h_stage, x_bytes, cudaMemcpyHostToDevice, ps.stream);
    }
    cudaMemcpyAsync(ps.d1_meta, ps.h_meta, meta_bytes, cudaMemcpyHostToDevice, ps.stream);
    cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream);

    int rc = 0;
    if (tiled) {
        const uint8_t * const * d_ptrs = (const uint8_t * const *) (ps.d1_meta + off_ptrs);
        const float * d_sc = (const float *) (ps.d1_meta + off_sc);
        const int * d_gt = (const int *) (ps.d1_meta + off_tok);
        const int * d_gm = (const int *) (ps.d1_meta + off_gm);
        const int * d_gp0 = (const int *) (ps.d1_meta + off_gp0);
        const float * d_w = (const float *) (ps.d1_meta + off_w);
        int max_m = max_per_exp < MOE_TILE ? max_per_exp : MOE_TILE;
        rc = launch_moe_nvfp4_gate_up_tiled_on(ps.stream, ps.d1_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, ps.d1_act, n_groups, max_m, hidden, ffn, limit);
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_tiled_on(ps.stream, d_ptrs, d_sc, ps.d1_act, d_gt, d_gm, d_gp0, d_w, ps.d1_out, n_groups, max_m, hidden, ffn);
        }
    } else {
        const uint8_t * const * d_ptrs = (const uint8_t * const *) (ps.d1_meta + off_ptrs);
        const float * d_sc = (const float *) (ps.d1_meta + off_sc);
        const int * d_tok = (const int *) (ps.d1_meta + off_tok);
        const float * d_w = (const float *) (ps.d1_meta + off_w);
        int gather_n = n_pairs * hidden;
        k_gather_rows<<<(gather_n + 255) / 256, 256, 0, ps.stream>>>(ps.d1_x, d_tok, ps.d1_xe, n_pairs, hidden);
        rc = launch_moe_nvfp4_gate_up_on(ps.stream, ps.d1_xe, d_ptrs, d_sc, ps.d1_act, n_pairs, hidden, ffn, limit);
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_on(ps.stream, d_ptrs, d_sc, ps.d1_act, d_tok, d_w, ps.d1_out, n_pairs, hidden, ffn);
        }
    }
    if (rc != 0) { cudaSetDevice(cur); return rc; }

    // 3. Async copy partial sum back to main_dev d0_out and record done_ev!
    if (ps.p2p_copy_ok) {
        cudaMemcpyPeerAsync(ps.d0_out, main_dev, ps.d1_out, peer_dev, x_bytes, ps.stream);
        cudaEventRecord(ps.done_ev, ps.stream);
    } else {
        cudaMemcpyAsync(ps.h_stage, ps.d1_out, x_bytes, cudaMemcpyDeviceToHost, ps.stream);
        cudaEventRecord(ps.done_ev, ps.stream);
    }

    cudaSetDevice(cur);
    return 0;
}

extern "C" int lk_peer_moe_join(int main_dev, int peer_dev, float * d0_out, int n_elems) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    cudaSetDevice(main_dev);
    cudaStreamWaitEvent(g_stream, ps.done_ev, 0);
    if (!ps.p2p_copy_ok) {
        cudaMemcpyAsync(ps.d0_out, ps.h_stage, (size_t) n_elems * sizeof(float), cudaMemcpyHostToDevice, g_stream);
    }
    int t = 256;
    k_add_inplace<<<(n_elems + t - 1) / t, t, 0, g_stream>>>(d0_out, ps.d0_out, n_elems);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// Step 4A: cuBLAS FP16 Tensor Core Quantized GEMM (m > 4)
// ================================================================

__global__ void k_f32_to_fp16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        v = fminf(fmaxf(v, -65504.f), 65504.f);
        dst[i] = __float2half_rn(v);
    }
}

// Fast 1-warp-per-block Q8_0 -> FP16 dequant (32 elements/warp, coalesced writes)
__global__ void k_dequant_q8_0_to_fp16(const uint8_t * __restrict__ src, __half * __restrict__ out, int total_blocks) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= total_blocks) return;
    const uint8_t * blk = src + (size_t) warp * 34;
    float d = 0.f;
    if (lane == 0) d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
    d = __shfl_sync(0xffffffffu, d, 0);
    float v = (float) ((int8_t) blk[2 + lane]) * d;
    out[(size_t) warp * 32 + lane] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

// Fast 1-warp-per-block NVFP4 -> FP16 dequant (64 elements/warp: 2 elems/lane)
__global__ void k_dequant_nvfp4_to_fp16(const uint8_t * __restrict__ src, __half * __restrict__ out, int total_blocks) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= total_blocks) return;
    const uint8_t * blk = src + (size_t) warp * 36;
    int sub = lane >> 3;      // 0..3
    int j = lane & 7;         // 0..7
    float d = ue4m3(blk[sub]);
    uint8_t byte = blk[4 + sub * 8 + j];
    float v0 = e2m1_f32(byte & 0xf) * d;
    float v1 = e2m1_f32(byte >> 4) * d;
    size_t base = (size_t) warp * 64 + sub * 16 + j;
    out[base]     = __float2half_rn(fminf(fmaxf(v0, -65504.f), 65504.f));
    out[base + 8] = __float2half_rn(fminf(fmaxf(v1, -65504.f), 65504.f));
}

// Generic Q4_0 (2), Q4_K (12), Q8_0R (80) -> FP16 dequant
__global__ void k_dequant_generic_to_fp16(int dtype, const uint8_t * __restrict__ src, __half * __restrict__ out, int rows, int cols) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) rows * cols;
    if (i >= total) return;
    int r = (int) (i / cols);
    int c = (int) (i % cols);
    float v = 0.f;
    if (dtype == 2) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 18 + (c / 32) * 18;
        float d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        int j = c & 31;
        v = j < 16 ? (float) ((int) (blk[2 + j] & 0x0f) - 8) * d : (float) ((int) (blk[2 + j - 16] >> 4) - 8) * d;
    } else if (dtype == 12) {
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 144 + (c / 256) * 144;
        float d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        float dmin = f16_to_f32((uint16_t) (blk[2] | (blk[3] << 8)));
        int g = (c & 255) >> 6;
        int l = c & 63;
        uint8_t sc, mn;
        scale_min_k4(2 * g + (l >= 32 ? 1 : 0), blk + 4, &sc, &mn);
        float dd = d * sc, mm = dmin * mn;
        const uint8_t * q = blk + 16 + g * 32 + (l & 31);
        v = (l < 32 ? (float) (q[0] & 0x0f) : (float) (q[0] >> 4)) * dd - mm;
    } else if (dtype == 80) {
        int ng = cols / 128;
        int g = c >> 7;
        int j = c & 127;
        int b = j >> 5;
        const uint8_t * grp = src + (size_t) r * ng * 144 + (size_t) g * 144;
        float d = f16_to_f32((uint16_t) (grp[128 + 2 * b] | (grp[128 + 2 * b + 1] << 8)));
        v = (float) ((int8_t) grp[j]) * d;
    }
    out[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

static size_t quant_row_bytes(int dtype, int k) {
    if (dtype == 8) return (size_t) (k / 32) * 34;
    if (dtype == 2) return (size_t) (k / 32) * 18;
    if (dtype == 12) return (size_t) (k / 256) * 144;
    if (dtype == 40) return (size_t) (k / 64) * 36;
    if (dtype == 80) return (size_t) (k / 128) * 144;
    return 0;
}

static int launch_dequant_to_fp16(cudaStream_t st, int dtype, const uint8_t * src, __half * dst, int rows, int k) {
    if (dtype == 8) {
        int nblk = rows * (k / 32);
        int warps_per_block = 8; // 256 threads
        k_dequant_q8_0_to_fp16<<<(nblk + warps_per_block - 1) / warps_per_block, warps_per_block * 32, 0, st>>>(src, dst, nblk);
    } else if (dtype == 40) {
        int nblk = rows * (k / 64);
        int warps_per_block = 8;
        k_dequant_nvfp4_to_fp16<<<(nblk + warps_per_block - 1) / warps_per_block, warps_per_block * 32, 0, st>>>(src, dst, nblk);
    } else {
        size_t total = (size_t) rows * k;
        k_dequant_generic_to_fp16<<<(unsigned int) ((total + 255) / 256), 256, 0, st>>>(dtype, src, dst, rows, k);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Reusable FP16 TC scratch (w capped at 64 MiB = 32M halfs; x grown as needed).
static __half * g_tc_w_fp16 = nullptr;
static size_t g_tc_w_cap = 0;
static __half * g_tc_x_fp16 = nullptr;
static size_t g_tc_x_cap = 0;
static const size_t TC_W_MAX_HALFS = 32ULL << 20; // 64 MiB max weight scratch
static const size_t TC_X_MAX_HALFS = 16ULL << 20; // 32 MiB max activation scratch

static int ensure_tc_w(size_t need_halfs) {
    if (need_halfs > TC_W_MAX_HALFS) need_halfs = TC_W_MAX_HALFS;
    if (need_halfs <= g_tc_w_cap && g_tc_w_fp16) return 0;
    if (g_tc_w_fp16) { cudaFree(g_tc_w_fp16); g_tc_w_fp16 = nullptr; g_tc_w_cap = 0; }
    size_t alloc = need_halfs;
    if (alloc < (4ULL << 20)) alloc = 4ULL << 20;
    if (alloc > TC_W_MAX_HALFS) alloc = TC_W_MAX_HALFS;
    if (cudaMalloc(&g_tc_w_fp16, alloc * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_tc_w_cap = alloc;
    return 0;
}

static int ensure_tc_x(size_t need_halfs) {
    if (need_halfs > TC_X_MAX_HALFS) need_halfs = TC_X_MAX_HALFS;
    if (need_halfs <= g_tc_x_cap && g_tc_x_fp16) return 0;
    if (g_tc_x_fp16) { cudaFree(g_tc_x_fp16); g_tc_x_fp16 = nullptr; g_tc_x_cap = 0; }
    size_t alloc = need_halfs < (1ULL << 20) ? (1ULL << 20) : need_halfs;
    if (alloc > TC_X_MAX_HALFS) alloc = TC_X_MAX_HALFS;
    if (cudaMalloc(&g_tc_x_fp16, alloc * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_tc_x_cap = alloc;
    return 0;
}

extern "C" int lk_gemm_quant_fp16_tc(int dtype, const uint8_t * w_packed, const float * x_f32, float * out_f32, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_gemm_quant_fp16_tc");
    if (m <= 0 || k <= 0 || n <= 0) return 0;
    cublasHandle_t h = get_cublas();
    if (!h) return 1;
    size_t rb = quant_row_bytes(dtype, k);
    if (rb == 0) return 1;
    int max_m = (int) (TC_X_MAX_HALFS / (size_t) k);
    if (max_m < 1) max_m = 1;
    int chunk_m = m < max_m ? m : max_m;
    int rc = ensure_tc_x((size_t) chunk_m * k);
    if (rc != 0) return rc;
    int max_rows = (int) (TC_W_MAX_HALFS / (size_t) k);
    if (max_rows < 1) max_rows = 1;
    int chunk_rows = n < max_rows ? n : max_rows;
    rc = ensure_tc_w((size_t) chunk_rows * k);
    if (rc != 0) return rc;
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < n; n0 += chunk_rows) {
        int nc = (n - n0 < chunk_rows) ? (n - n0) : chunk_rows;
        rc = launch_dequant_to_fp16(g_stream, dtype, w_packed + (size_t) n0 * rb, g_tc_w_fp16, nc, k);
        if (rc != 0) return rc;
        for (int m0 = 0; m0 < m; m0 += chunk_m) {
            int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
            size_t x_elems = (size_t) mc * k;
            k_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
                x_f32 + (size_t) m0 * k, g_tc_x_fp16, (int) x_elems);
            CHECK(cudaGetLastError());
            cublasStatus_t st = cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                nc, mc, k,
                &alpha,
                g_tc_w_fp16, CUDA_R_16F, k,
                g_tc_x_fp16, CUDA_R_16F, k,
                &beta,
                out_f32 + (size_t) m0 * n + n0, CUDA_R_32F, n,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return 1;
        }
    }
    return 0;
}

// Zero-transpose cuBLAS FP16 Tensor Core batched MLA absorb & vproj (n_tokens >= 16):
// Dequantizes wkb/wvb ONCE (only 8.4 MiB FP16!) and tiles tokens in <= 32 MiB FP16 chunks.
static int mla_absorb_q8_tc(const float * q, const uint8_t * wkb, float * out,
                            int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    cublasHandle_t h = get_cublas();
    if (!h) return 1;
    size_t w_halfs = (size_t) n_heads * kv_lora * nope;
    if (w_halfs > TC_W_MAX_HALFS) return 1;
    int key_mla = nope + rope;
    int row_len = kv_lora + rope;
    size_t row_q = (size_t) n_heads * key_mla;
    int chunk_t = (int) (TC_X_MAX_HALFS / row_q);
    if (chunk_t < 1) chunk_t = 1;
    if (chunk_t > n_tokens) chunk_t = n_tokens;
    if (ensure_tc_w(w_halfs) != 0) return 1;
    if (ensure_tc_x((size_t) chunk_t * row_q) != 0) return 1;
    if (launch_dequant_to_fp16(g_stream, 8, wkb, g_tc_w_fp16, n_heads * kv_lora, nope) != 0) return 1;
    const float alpha = 1.0f, beta = 0.0f;
    for (int t0 = 0; t0 < n_tokens; t0 += chunk_t) {
        int mt = (n_tokens - t0 < chunk_t) ? (n_tokens - t0) : chunk_t;
        size_t q_halfs = (size_t) mt * row_q;
        k_f32_to_fp16<<<(unsigned int) ((q_halfs + 255) / 256), 256, 0, g_stream>>>(
            q + (size_t) t0 * row_q, g_tc_x_fp16, (int) q_halfs);
        CHECK(cudaGetLastError());
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            kv_lora, mt, nope,
            &alpha,
            g_tc_w_fp16, CUDA_R_16F, nope, (long long) kv_lora * nope,
            g_tc_x_fp16, CUDA_R_16F, n_heads * key_mla, (long long) key_mla,
            &beta,
            out + (size_t) t0 * n_heads * row_len, CUDA_R_32F, n_heads * row_len, (long long) row_len,
            n_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return 1;
    }
    size_t r_total = (size_t) n_tokens * n_heads * rope;
    k_mla_copy_rope<<<(unsigned int) ((r_total + 255) / 256), 256, 0, g_stream>>>(
        q, out, n_tokens, n_heads, nope, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

static int mla_vproj_q8_tc(const float * a, const uint8_t * wvb, float * out,
                           int n_tokens, int n_heads, int value_mla, int kv_lora) {
    cublasHandle_t h = get_cublas();
    if (!h) return 1;
    size_t w_halfs = (size_t) n_heads * value_mla * kv_lora;
    if (w_halfs > TC_W_MAX_HALFS) return 1;
    size_t row_a = (size_t) n_heads * kv_lora;
    int chunk_t = (int) (TC_X_MAX_HALFS / row_a);
    if (chunk_t < 1) chunk_t = 1;
    if (chunk_t > n_tokens) chunk_t = n_tokens;
    if (ensure_tc_w(w_halfs) != 0) return 1;
    if (ensure_tc_x((size_t) chunk_t * row_a) != 0) return 1;
    if (launch_dequant_to_fp16(g_stream, 8, wvb, g_tc_w_fp16, n_heads * value_mla, kv_lora) != 0) return 1;
    const float alpha = 1.0f, beta = 0.0f;
    for (int t0 = 0; t0 < n_tokens; t0 += chunk_t) {
        int mt = (n_tokens - t0 < chunk_t) ? (n_tokens - t0) : chunk_t;
        size_t a_halfs = (size_t) mt * row_a;
        k_f32_to_fp16<<<(unsigned int) ((a_halfs + 255) / 256), 256, 0, g_stream>>>(
            a + (size_t) t0 * row_a, g_tc_x_fp16, (int) a_halfs);
        CHECK(cudaGetLastError());
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            value_mla, mt, kv_lora,
            &alpha,
            g_tc_w_fp16, CUDA_R_16F, kv_lora, (long long) value_mla * kv_lora,
            g_tc_x_fp16, CUDA_R_16F, n_heads * kv_lora, (long long) kv_lora,
            &beta,
            out + (size_t) t0 * n_heads * value_mla, CUDA_R_32F, n_heads * value_mla, (long long) value_mla,
            n_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return 1;
    }
    return 0;
}

// ================================================================
// Step 4B: Prefill MoE FP16 Tensor Core + 3-Slot Pinned Streaming Ring
// ================================================================

__global__ void k_gather_f32_to_fp16(const float * __restrict__ x, const int * __restrict__ tokens,
                                     __half * __restrict__ out, int m_e, int hidden) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) m_e * hidden;
    if (i >= total) return;
    int t = (int) (i / hidden);
    int c = (int) (i % hidden);
    float v = x[(size_t) tokens[t] * hidden + c];
    out[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

__global__ void k_swiglu_clamped_to_fp16(const float * __restrict__ g_in, const float * __restrict__ u_in,
                                         float s_gate, float s_up, float limit,
                                         __half * __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = g_in[i] * s_gate;
    float u = u_in[i] * s_up;
    if (limit > 0.f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
    }
    float v = (g / (1.f + __expf(-g))) * u;
    out[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

__global__ void k_scatter_add_weighted(const float * __restrict__ y, const int * __restrict__ tokens,
                                       const float * __restrict__ weights, float s_down,
                                       float * __restrict__ out, int m_e, int hidden) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) m_e * hidden;
    if (i >= total) return;
    int t = (int) (i / hidden);
    int c = (int) (i % hidden);
    float val = y[i] * s_down * weights[t];
    atomicAdd(out + (size_t) tokens[t] * hidden + c, val);
}

static PrefillRingState g_pr;

static int ensure_prefill_ring_on(PrefillRingState & pr, size_t blob_bytes, size_t n_pairs, size_t max_me_dim) {
    if (blob_bytes > pr.slot_cap) {
        for (int i = 0; i < PrefillRingState::N_SLOTS; ++i) {
            if (pr.h_ring[i]) cudaFreeHost(pr.h_ring[i]);
            if (pr.d_ring[i]) cudaFree(pr.d_ring[i]);
            if (!pr.dma_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.dma_ev[i], cudaEventDisableTiming));
            if (!pr.done_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.done_ev[i], cudaEventDisableTiming));
            CHECK(cudaHostAlloc(&pr.h_ring[i], blob_bytes, cudaHostAllocDefault));
            CHECK(cudaMalloc(&pr.d_ring[i], blob_bytes));
        }
        pr.slot_cap = blob_bytes;
    }
    if (n_pairs > pr.pair_cap) {
        if (pr.d_tokens) cudaFree(pr.d_tokens);
        if (pr.d_weights) cudaFree(pr.d_weights);
        size_t cap = n_pairs < 4096 ? 4096 : n_pairs;
        CHECK(cudaMalloc(&pr.d_tokens, cap * sizeof(int)));
        CHECK(cudaMalloc(&pr.d_weights, cap * sizeof(float)));
        pr.pair_cap = cap;
    }
    if (max_me_dim > pr.me_cap) {
        if (pr.d_xe) cudaFree(pr.d_xe);
        if (pr.d_g) cudaFree(pr.d_g);
        if (pr.d_u) cudaFree(pr.d_u);
        if (pr.d_act) cudaFree(pr.d_act);
        if (pr.d_y) cudaFree(pr.d_y);
        size_t cap = max_me_dim < (256ULL << 10) ? (256ULL << 10) : max_me_dim;
        CHECK(cudaMalloc(&pr.d_xe, cap * sizeof(__half)));
        CHECK(cudaMalloc(&pr.d_g, cap * sizeof(float)));
        CHECK(cudaMalloc(&pr.d_u, cap * sizeof(float)));
        CHECK(cudaMalloc(&pr.d_act, cap * sizeof(__half)));
        CHECK(cudaMalloc(&pr.d_y, cap * sizeof(float)));
        pr.me_cap = cap;
    }
    return 0;
}

static int run_one_tc_expert_on(cudaStream_t st, cublasHandle_t h, __half * w_fp16, PrefillRingState & pr,
                                const float * x, const uint8_t * d_blob,
                                float s_gate, float s_up, float s_down, float limit,
                                const int * d_tok, const float * d_wt, int m_e,
                                int hidden, int ffn, size_t gu_bytes, float * out) {
    const float alpha = 1.0f, beta = 0.0f;
    size_t x_elems = (size_t) m_e * hidden;
    size_t a_elems = (size_t) m_e * ffn;
    k_gather_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, st>>>(x, d_tok, pr.d_xe, m_e, hidden);
    // gate: [ffn, hidden]
    int rc = launch_dequant_to_fp16(st, 40, d_blob, w_fp16, ffn, hidden);
    if (rc != 0) return rc;
    if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ffn, m_e, hidden, &alpha,
                     w_fp16, CUDA_R_16F, hidden, pr.d_xe, CUDA_R_16F, hidden,
                     &beta, pr.d_g, CUDA_R_32F, ffn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
    // up: [ffn, hidden]
    rc = launch_dequant_to_fp16(st, 40, d_blob + gu_bytes, w_fp16, ffn, hidden);
    if (rc != 0) return rc;
    if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ffn, m_e, hidden, &alpha,
                     w_fp16, CUDA_R_16F, hidden, pr.d_xe, CUDA_R_16F, hidden,
                     &beta, pr.d_u, CUDA_R_32F, ffn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
    // clamped SwiGLU -> FP16
    k_swiglu_clamped_to_fp16<<<(unsigned int) ((a_elems + 255) / 256), 256, 0, st>>>(
        pr.d_g, pr.d_u, s_gate, s_up, limit, pr.d_act, (int) a_elems);
    // down: [hidden, ffn]
    rc = launch_dequant_to_fp16(st, 40, d_blob + 2 * gu_bytes, w_fp16, hidden, ffn);
    if (rc != 0) return rc;
    if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, hidden, m_e, ffn, &alpha,
                     w_fp16, CUDA_R_16F, ffn, pr.d_act, CUDA_R_16F, ffn,
                     &beta, pr.d_y, CUDA_R_32F, hidden, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
    // weighted scatter-add into out
    k_scatter_add_weighted<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, st>>>(
        pr.d_y, d_tok, d_wt, s_down, out, m_e, hidden);
    CHECK(cudaGetLastError());
    return 0;
}

static int run_tc_prefill_pipeline(cudaStream_t st, cudaStream_t copy_st, cublasHandle_t h,
                                   __half * w_fp16, PrefillRingState & pr,
                                   const float * x, const void * const * blobs, const uint8_t * is_host,
                                   const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                   const int * pair_tokens, const float * pair_weights, int n_pairs,
                                   int hidden, int ffn, float limit, float * out) {
    size_t gu_bytes = (size_t) ffn * (hidden / 64) * 36;
    size_t d_bytes = (size_t) hidden * (ffn / 64) * 36;
    size_t blob_bytes = 2 * gu_bytes + d_bytes;
    int max_me = 1;
    std::vector<int> dev_list, host_list;
    dev_list.reserve(n_experts);
    host_list.reserve(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        if (exp_len[e] > max_me) max_me = exp_len[e];
        if (is_host[e]) host_list.push_back(e);
        else dev_list.push_back(e);
    }
    size_t max_dim = (hidden > ffn) ? hidden : ffn;
    int rc = ensure_prefill_ring_on(pr, blob_bytes, (size_t) n_pairs, (size_t) max_me * max_dim);
    if (rc != 0) return rc;
    CHECK(cudaMemcpyAsync(pr.d_tokens, pair_tokens, (size_t) n_pairs * sizeof(int), cudaMemcpyHostToDevice, st));
    CHECK(cudaMemcpyAsync(pr.d_weights, pair_weights, (size_t) n_pairs * sizeof(float), cudaMemcpyHostToDevice, st));

    // Pre-stage up to 2 host experts onto copy_st while resident experts compute!
    int n_host = (int) host_list.size();
    int staged = 0;
    int pre = n_host < 2 ? n_host : 2;
    for (; staged < pre; ++staged) {
        int e = host_list[staged];
        int slot = staged % PrefillRingState::N_SLOTS;
        memcpy(pr.h_ring[slot], blobs[e], blob_bytes);
        CHECK(cudaMemcpyAsync(pr.d_ring[slot], pr.h_ring[slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
        CHECK(cudaEventRecord(pr.dma_ev[slot], copy_st));
    }

    // 1. Run all GPU-resident experts immediately
    for (int e : dev_list) {
        const float * sc = scales + (size_t) e * 4;
        rc = run_one_tc_expert_on(st, h, w_fp16, pr, x, (const uint8_t *) blobs[e], sc[0], sc[1], sc[2], limit,
                                  pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                  exp_len[e], hidden, ffn, gu_bytes, out);
        if (rc != 0) return rc;
    }

    // 2. Pipeline all streamed host experts through the 3-slot pinned ring!
    for (int hi = 0; hi < n_host; ++hi) {
        int slot = hi % PrefillRingState::N_SLOTS;
        int e = host_list[hi];
        const float * sc = scales + (size_t) e * 4;
        CHECK(cudaStreamWaitEvent(st, pr.dma_ev[slot], 0));
        rc = run_one_tc_expert_on(st, h, w_fp16, pr, x, pr.d_ring[slot], sc[0], sc[1], sc[2], limit,
                                  pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                  exp_len[e], hidden, ffn, gu_bytes, out);
        if (rc != 0) return rc;
        CHECK(cudaEventRecord(pr.done_ev[slot], st));
        if (staged < n_host) {
            int next_slot = staged % PrefillRingState::N_SLOTS;
            if (staged >= PrefillRingState::N_SLOTS) {
                CHECK(cudaEventSynchronize(pr.done_ev[next_slot]));
            }
            int ne = host_list[staged];
            memcpy(pr.h_ring[next_slot], blobs[ne], blob_bytes);
            CHECK(cudaMemcpyAsync(pr.d_ring[next_slot], pr.h_ring[next_slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            CHECK(cudaEventRecord(pr.dma_ev[next_slot], copy_st));
            staged++;
        }
    }
    return 0;
}

extern "C" int lk_moe_nvfp4_tc_prefill(const float * x, const void * const * blobs, const uint8_t * is_host,
                                       const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                       const int * pair_tokens, const float * pair_weights, int n_pairs,
                                       int hidden, int ffn, float limit, float * out) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_tc_prefill");
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    cublasHandle_t h = get_cublas();
    if (!h) return 1;
    if (!g_copy_stream) {
        CHECK(cudaStreamCreate(&g_copy_stream));
        CHECK(cudaEventCreateWithFlags(&g_copy_event, cudaEventDisableTiming));
    }
    int rc = ensure_tc_w((size_t) hidden * ffn);
    if (rc != 0) return rc;
    return run_tc_prefill_pipeline(g_stream, g_copy_stream, h, g_tc_w_fp16, g_pr,
                                   x, blobs, is_host, scales, exp_first, exp_len, n_experts,
                                   pair_tokens, pair_weights, n_pairs, hidden, ffn, limit, out);
}

// Prepare peer GPU buffers and copy x from main_dev -> peer_dev on the main thread
// BEFORE spawning the concurrent peer prefill thread (zero cross-thread cudaSetDevice races!).
extern "C" int lk_peer_moe_tc_prefill_prep(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int zero_peer_out) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_bytes)) return 1;
    if (!ps.p2p_copy_ok && !ensure_pinned_buf((void **) &ps.h_stage, &ps.h_stage_cap, x_bytes)) return 1;
    cudaSetDevice(main_dev);
    if (zero_peer_out) {
        if (ps.p2p_copy_ok) {
            CHECK(cudaEventRecord(ps.ready_ev, g_stream));
            cudaSetDevice(peer_dev);
            CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
            CHECK(cudaMemcpyPeerAsync(ps.d1_x, peer_dev, d0_x, main_dev, x_bytes, ps.stream));
            CHECK(cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream));
            cudaSetDevice(main_dev);
        } else {
            CHECK(cudaMemcpyAsync(ps.h_stage, d0_x, x_bytes, cudaMemcpyDeviceToHost, g_stream));
            CHECK(cudaEventRecord(ps.ready_ev, g_stream));
            cudaSetDevice(peer_dev);
            CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
            CHECK(cudaMemcpyAsync(ps.d1_x, ps.h_stage, x_bytes, cudaMemcpyHostToDevice, ps.stream));
            CHECK(cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream));
            cudaSetDevice(main_dev);
        }
    }
    return 0;
}

// Execute GPU1 Tensor Core prefill pipeline (resident + streamed host experts) on peer_dev
// and asynchronously copy ps.d1_out back to ps.d0_out + record ps.done_ev.
// Safe to run concurrently with GPU0's lk_moe_nvfp4_tc_prefill on a separate CPU thread!
extern "C" int lk_peer_moe_tc_prefill_exec(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit,
                                           const void * const * blobs, const uint8_t * is_host,
                                           const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                           const int * pair_tokens, const float * pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    CHECK(cudaSetDevice(peer_dev));
    if (!ps.cublas) {
        if (cublasCreate(&ps.cublas) != CUBLAS_STATUS_SUCCESS) return 1;
        cublasSetStream(ps.cublas, ps.stream);
    }
    size_t w_need = (size_t) hidden * ffn;
    if (w_need > ps.d1_tc_w_cap || !ps.d1_tc_w) {
        if (ps.d1_tc_w) cudaFree(ps.d1_tc_w);
        CHECK(cudaMalloc(&ps.d1_tc_w, w_need * sizeof(__half)));
        ps.d1_tc_w_cap = w_need;
    }
    int rc = run_tc_prefill_pipeline(ps.stream, ps.copy_stream, ps.cublas, ps.d1_tc_w, ps.pr,
                                     ps.d1_x, blobs, is_host, scales, exp_first, exp_len, n_experts,
                                     pair_tokens, pair_weights, n_pairs, hidden, ffn, limit, ps.d1_out);
    if (rc != 0) return rc;
    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    if (ps.p2p_copy_ok) {
        CHECK(cudaMemcpyPeerAsync(ps.d0_out, main_dev, ps.d1_out, peer_dev, x_bytes, ps.stream));
    } else {
        CHECK(cudaMemcpyAsync(ps.h_stage, ps.d1_out, x_bytes, cudaMemcpyDeviceToHost, ps.stream));
    }
    CHECK(cudaEventRecord(ps.done_ev, ps.stream));
    return 0;
}

// ================================================================
// Step 4C: FP16 MLA KV Cache Write & Vectorized half2 Attention
// ================================================================

__global__ void k_kv_write_single_f16(const float * __restrict__ k, __half * __restrict__ kc,
                                      const int * __restrict__ slots, int n_tokens, int row_len) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_tokens * row_len;
    if (i >= total) return;
    int t = (int) (i / row_len);
    int c = (int) (i % row_len);
    int s = slots[t];
    if (s >= 0) {
        float v = k[i];
        kc[(size_t) s * row_len + c] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    }
}

extern "C" int lk_kv_write_single_f16(const float * k, void * kc_f16, const int * slots, int n_tokens, int row_len) {
    if (trace_enabled()) trace_pending("lk_kv_write_single_f16");
    size_t n = (size_t) n_tokens * row_len;
    int t = 256;
    k_kv_write_single_f16<<<(unsigned int) ((n + t - 1) / t), t, 0, g_stream>>>(k, (__half *) kc_f16, slots, n_tokens, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_mla_attention_f16(const float * __restrict__ q, const __half * __restrict__ kc, const float * __restrict__ sinks,
                                    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                    int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel, int n_tokens,
                                    float * __restrict__ out) {
    extern __shared__ float sm[];
    float * part = sm;
    float * dots = sm + 8 * kv_lora;
    float * qv = dots + 8;
    const int row_len = kv_lora + rope;
    const int row_h2 = row_len >> 1;
    const int kv_h2 = kv_lora >> 1;
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const float * qrow = q + ((size_t) t * n_heads + h) * row_len;
    for (int i = threadIdx.x; i < row_len; i += blockDim.x) qv[i] = qrow[i];
    float sink = sinks[h];
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = selected ? n_sel[t] : (pos - lo + 1);
    const int * sel = selected ? selected + (size_t) t * max_sel : nullptr;
    __syncthreads();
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
            const __half2 * kr2 = (const __half2 *) (kc + (size_t) slot * row_len);
            dot = 0.f;
            for (int d = lane; d < row_h2; d += 32) {
                float2 kv = __half22float2(kr2[d]);
                dot += qv[2 * d] * kv.x + qv[2 * d + 1] * kv.y;
                if (d < kv_h2) {
                    part[warp * kv_lora + 2 * d]     = kv.x;
                    part[warp * kv_lora + 2 * d + 1] = kv.y;
                }
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) dots[warp] = dot * scale;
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
            for (int j = 0; j < nd; ++j) on[j] += pj * part[w * kv_lora + dpos[j]];
            l_new += pj;
        }
        for (int j = 0; j < ND; ++j) oacc[j] = oacc[j] * alpha + on[j];
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    float sink_m = fmaxf(m, sink);
    float inv = 1.f / (l * __expf(m - sink_m) + __expf(sink - sink_m));
    float * o = out + ((size_t) t * n_heads + h) * kv_lora;
    for (int j = 0; j < nd; ++j) o[dpos[j]] = oacc[j] * __expf(m - sink_m) * inv;
}

// Multi-Head Shared-KV FP16 MLA Attention (FlashMLA-style):
// 16 warps (512 threads) = 16 heads per block SHARE every 8-row KV tile in 18 KB smem!
// Cuts KV DRAM traffic by 16x for BOTH prefill (1024-4096 tok) AND long-context decode!
// Supports Split-K (blockIdx.z) for small batches (n_tokens <= 8) so even T=1 saturates all SMs.
__global__ void k_mla_attention_f16_mh16(
    const float * __restrict__ q, const __half * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
    int split_k, float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part) {
    __shared__ float sm_kv[8][576]; // 18,432 bytes
    __shared__ int s_slots[8];
    const int t = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;   // 0..15 -> head within tile
    const int lane = threadIdx.x & 31;   // 0..31 -> 18 dims of Q, 16 dims of O
    const int h = h_base + warp;

    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = selected ? n_sel[t] : (pos - lo + 1);
    const int * sel = selected ? selected + (size_t) t * max_sel : nullptr;

    int j_start = (n_count * s_idx) / split_k;
    int j_end   = (n_count * (s_idx + 1)) / split_k;

    // Load this head's query [576] into 18 registers (32 lanes * 18 = 576 exact)
    const float * qrow = q + ((size_t) t * n_heads + h) * 576;
    float q_reg[18];
    #pragma unroll
    for (int r = 0; r < 18; ++r) q_reg[r] = qrow[lane + 32 * r];

    float o_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) o_reg[r] = 0.f;
    float m_val = -INFINITY;
    float l_val = 0.f;

    for (int base = j_start; base < j_end; base += 8) {
        int tile = min(8, j_end - base);
        if (threadIdx.x < tile) {
            int i = base + threadIdx.x;
            s_slots[threadIdx.x] = selected
                ? sel[i]
                : table[(lo + i) / block_size] * block_size + (lo + i) % block_size;
        }
        __syncthreads();
        // All 512 threads cooperatively load tile * 288 half2 pairs into sm_kv
        int total_h2 = tile * 288;
        for (int idx = threadIdx.x; idx < total_h2; idx += 512) {
            int j = idx / 288;
            int p = idx - j * 288;
            const __half2 * kr2 = (const __half2 *) (kc + (size_t) s_slots[j] * 576);
            float2 kv = __half22float2(kr2[p]);
            sm_kv[j][2 * p]     = kv.x;
            sm_kv[j][2 * p + 1] = kv.y;
        }
        __syncthreads();
        // Each of the 16 warps scores and accumulates against the shared KV tile!
        for (int j = 0; j < tile; ++j) {
            const float * kv = sm_kv[j];
            float dot = 0.f;
            #pragma unroll
            for (int r = 0; r < 18; ++r) dot = fmaf(q_reg[r], kv[lane + 32 * r], dot);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float m_new = fmaxf(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.f : __expf(m_val - m_new);
            float pj = __expf(score - m_new);
            #pragma unroll
            for (int r = 0; r < 16; ++r) o_reg[r] = fmaf(pj, kv[lane + 32 * r], o_reg[r] * alpha);
            l_val = l_val * alpha + pj;
            m_val = m_new;
        }
        __syncthreads();
    }

    if (split_k == 1) {
        float sink = sinks[h];
        float sink_m = fmaxf(m_val, sink);
        float alpha_f = (m_val == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float inv = 1.f / (l_val * alpha_f + __expf(sink - sink_m));
        float mult = alpha_f * inv;
        float * o_dst = out + ((size_t) t * n_heads + h) * 512;
        #pragma unroll
        for (int r = 0; r < 16; ++r) o_dst[lane + 32 * r] = o_reg[r] * mult;
    } else {
        size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
        float * op = o_part + slot_id * 512;
        #pragma unroll
        for (int r = 0; r < 16; ++r) op[lane + 32 * r] = o_reg[r];
        if (lane == 0) {
            ml_part[slot_id * 2]     = m_val;
            ml_part[slot_id * 2 + 1] = l_val;
        }
    }
}

__global__ void k_mla_splitk_reduce(const float * __restrict__ o_part, const float * __restrict__ ml_part,
                                    const float * __restrict__ sinks, int n_heads, int split_k,
                                    float * __restrict__ out) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..255 -> 2 dims per thread (d, d+256)
    size_t base = ((size_t) t * n_heads + h) * split_k;
    float sink = sinks[h];
    float gm = sink;
    for (int s = 0; s < split_k; ++s) {
        float ls = ml_part[(base + s) * 2 + 1];
        if (ls > 0.f) gm = fmaxf(gm, ml_part[(base + s) * 2]);
    }
    float denom = __expf(sink - gm);
    float acc0 = 0.f, acc1 = 0.f;
    for (int s = 0; s < split_k; ++s) {
        float ls = ml_part[(base + s) * 2 + 1];
        if (ls > 0.f) {
            float w = __expf(ml_part[(base + s) * 2] - gm);
            denom += ls * w;
            const float * op = o_part + (base + s) * 512;
            acc0 = fmaf(op[d], w, acc0);
            acc1 = fmaf(op[d + 256], w, acc1);
        }
    }
    float inv = 1.f / denom;
    float * o_dst = out + ((size_t) t * n_heads + h) * 512;
    o_dst[d]       = acc0 * inv;
    o_dst[d + 256] = acc1 * inv;
}

static float * g_mla_opart = nullptr;
static float * g_mla_mlpart = nullptr;
static size_t g_mla_split_cap = 0;

extern "C" int lk_mla_attention_f16(const float * q, const void * kc_f16, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                    const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                    const int * selected, const int * n_sel, int max_sel, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_f16");
    if (kv_lora == 512 && rope == 64 && (n_heads % 16) == 0) {
        int split_k = (n_tokens <= 8) ? 8 : 1;
        if (split_k > 1) {
            size_t need = (size_t) n_tokens * n_heads * split_k;
            if (need > g_mla_split_cap || !g_mla_opart) {
                if (g_mla_opart) cudaFree(g_mla_opart);
                if (g_mla_mlpart) cudaFree(g_mla_mlpart);
                size_t cap = need < 4096 ? 4096 : need;
                CHECK(cudaMalloc(&g_mla_opart, cap * 512 * sizeof(float)));
                CHECK(cudaMalloc(&g_mla_mlpart, cap * 2 * sizeof(float)));
                g_mla_split_cap = cap;
            }
        }
        dim3 grid(n_tokens, n_heads / 16, split_k);
        k_mla_attention_f16_mh16<<<grid, 512, 0, g_stream>>>(
            q, (const __half *) kc_f16, sinks, cu_seqlens, seq_lens, tables,
            max_blocks, block_size, n_heads, scale, window,
            selected, n_sel, max_sel, split_k, out, g_mla_opart, g_mla_mlpart);
        CHECK(cudaGetLastError());
        if (split_k > 1) {
            dim3 rgrid(n_tokens, n_heads);
            k_mla_splitk_reduce<<<rgrid, 256, 0, g_stream>>>(g_mla_opart, g_mla_mlpart, sinks, n_heads, split_k, out);
            CHECK(cudaGetLastError());
        }
        return 0;
    }
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * kv_lora + 8 + kv_lora + rope) * sizeof(float);
    k_mla_attention_f16<<<grid, 256, smem, g_stream>>>(q, (const __half *) kc_f16, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                                                       n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// Step 4D: GPU-Side Hy4 Sparse Indexer Pooling & Exact Top-K
// ================================================================

__global__ void k_hy4_indexer_pool(const float * __restrict__ kc, const int * __restrict__ pool_slots,
                                   const float * __restrict__ ape, int n_pool, int kpool, int idx_dim,
                                   float * __restrict__ pooled_out) {
    int pi = blockIdx.x;
    int c = threadIdx.x;
    if (pi >= n_pool || c >= idx_dim) return;
    float logits[8];
    float mx = -INFINITY;
    for (int m = 0; m < kpool; ++m) {
        int s = pool_slots[pi * kpool + m];
        float v = kc[(size_t) s * (2 * idx_dim) + idx_dim + c] + ape[m * idx_dim + c];
        logits[m] = v;
        if (v > mx) mx = v;
    }
    float sum = 0.f;
    for (int m = 0; m < kpool; ++m) {
        logits[m] = expf(logits[m] - mx);
        sum += logits[m];
    }
    float acc = 0.f;
    float inv = 1.f / sum;
    for (int m = 0; m < kpool; ++m) {
        int s = pool_slots[pi * kpool + m];
        acc += (logits[m] * inv) * kc[(size_t) s * (2 * idx_dim) + c];
    }
    pooled_out[(size_t) pi * idx_dim + c] = acc;
}

extern "C" int lk_hy4_indexer_pool(const float * kc, const int * pool_slots, const float * ape,
                                   int n_pool, int kpool, int idx_dim, float * pooled_out) {
    if (trace_enabled()) trace_pending("lk_hy4_indexer_pool");
    if (n_pool <= 0) return 0;
    k_hy4_indexer_pool<<<n_pool, idx_dim, 0, g_stream>>>(kc, pool_slots, ape, n_pool, kpool, idx_dim, pooled_out);
    CHECK(cudaGetLastError());
    return 0;
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    uint32_t b = __float_as_uint(f);
    uint32_t m = (b & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return b ^ m;
}

// 1 block (256 threads) per query token: scores all visible pools into global scratch,
// finds the exact keep_pools-th largest score via 32-step monotonic uint32 binary search,
// and emits the exact top keep_pools global pool indices (tie-broken by ascending g).
__global__ void k_hy4_indexer_topk(const float * __restrict__ iq, const float * __restrict__ w,
                                   const float * __restrict__ pooled, const int * __restrict__ tok_seq,
                                   const int * __restrict__ tok_visible, const int * __restrict__ seq_pool_off,
                                   int heads, int idx_dim, int keep_pools, int score_stride,
                                   uint32_t * __restrict__ score_scratch,
                                   int * __restrict__ out_pools, int * __restrict__ out_counts) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int seq = tok_seq[t];
    int vis = tok_visible[t];
    int off = seq_pool_off[seq];
    int * out_t = out_pools + (size_t) t * keep_pools;
    if (vis <= keep_pools) {
        for (int g = tid; g < vis; g += blockDim.x) out_t[g] = off + g;
        if (tid == 0) out_counts[t] = vis;
        return;
    }
    // Load iq[t, heads, idx_dim] and w[t, heads] into shared memory for fast reuse across all pools.
    // When vis <= 8192 (up to 32K context!), ALSO store u_sc[0..vis] in shared memory so the
    // 32-step binary search runs entirely in L1/shared memory with zero DRAM traffic!
    extern __shared__ float sm_idx[];
    float * s_iq = sm_idx;
    float * s_w = sm_idx + heads * idx_dim;
    uint32_t * s_u = (uint32_t *) (s_w + heads);
    bool use_smem_sc = (score_stride == 0);
    __shared__ int s_warp_cnt[8];
    __shared__ int s_out_cnt;
    for (int i = tid; i < heads * idx_dim; i += blockDim.x) s_iq[i] = iq[(size_t) t * heads * idx_dim + i];
    for (int i = tid; i < heads; i += blockDim.x) s_w[i] = w[(size_t) t * heads + i];
    __syncthreads();

    uint32_t * u_sc = use_smem_sc ? s_u : (score_scratch + (size_t) t * score_stride);
    for (int g = tid; g < vis; g += blockDim.x) {
        const float * p = pooled + (size_t) (off + g) * idx_dim;
        float s = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float * qh = s_iq + h * idx_dim;
            float dot = 0.f;
            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * p[d];
            if (dot > 0.f) s += s_w[h] * dot;
        }
        u_sc[g] = f32_to_sortable_u32(s);
    }
    __syncthreads();

    // 32-step exact binary search for the keep_pools-th largest uint32 key
    uint32_t lo = 0u, hi = 0xffffffffu;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int iter = 0; iter < 32; ++iter) {
        uint64_t mid64 = ((uint64_t) lo + (uint64_t) hi + 1ULL) >> 1;
        uint32_t mid = (uint32_t) mid64;
        int my_cnt = 0;
        for (int g = tid; g < vis; g += blockDim.x) {
            if (u_sc[g] >= mid) my_cnt++;
        }
        for (int o = 16; o > 0; o >>= 1) my_cnt += __shfl_down_sync(0xffffffffu, my_cnt, o);
        if (lane == 0) s_warp_cnt[warp] = my_cnt;
        __syncthreads();
        int tot = 0;
        for (int wi = 0; wi < 8; ++wi) tot += s_warp_cnt[wi];
        if (tot >= keep_pools) lo = mid;
        else hi = mid - 1u;
        __syncthreads();
    }
    uint32_t tau = lo;
    if (tid == 0) s_out_cnt = 0;
    __syncthreads();
    // Pass 1: emit all strictly greater pools
    for (int g = tid; g < vis; g += blockDim.x) {
        if (u_sc[g] > tau) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < keep_pools) out_t[pos] = off + g;
        }
    }
    __syncthreads();
    // Pass 2: fill ties (u == tau) in ascending g order on thread 0
    if (tid == 0) {
        int pos = s_out_cnt;
        for (int g = 0; g < vis && pos < keep_pools; ++g) {
            if (u_sc[g] == tau) out_t[pos++] = off + g;
        }
        out_counts[t] = pos;
    }
}

static uint32_t * g_idx_scores = nullptr;
static size_t g_idx_scores_cap = 0;

extern "C" int lk_hy4_indexer_topk(const float * iq, const float * w, const float * pooled,
                                   const int * tok_seq, const int * tok_visible,
                                   const int * seq_pool_off, int n_tokens, int heads, int idx_dim,
                                   int keep_pools, int max_vis, int * out_pools, int * out_counts) {
    if (trace_enabled()) trace_pending("lk_hy4_indexer_topk");
    if (n_tokens <= 0) return 0;
    size_t base_smem = (size_t) (heads * idx_dim + heads) * sizeof(float);
    bool use_smem_sc = (max_vis <= 8192) && (base_smem + (size_t) max_vis * sizeof(uint32_t) <= 46080);
    int score_stride = 0;
    size_t smem = base_smem;
    if (use_smem_sc) {
        smem += (size_t) max_vis * sizeof(uint32_t);
    } else {
        score_stride = max_vis > 0 ? max_vis : 1;
        size_t need = (size_t) n_tokens * score_stride;
        if (need > g_idx_scores_cap || !g_idx_scores) {
            if (g_idx_scores) { cudaFree(g_idx_scores); g_idx_scores = nullptr; g_idx_scores_cap = 0; }
            size_t alloc = need < (64ULL << 10) ? (64ULL << 10) : need;
            CHECK(cudaMalloc(&g_idx_scores, alloc * sizeof(uint32_t)));
            g_idx_scores_cap = alloc;
        }
    }
    k_hy4_indexer_topk<<<n_tokens, 256, smem, g_stream>>>(
        iq, w, pooled, tok_seq, tok_visible, seq_pool_off,
        heads, idx_dim, keep_pools, score_stride, g_idx_scores, out_pools, out_counts);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// Step 6: DFly2 Speculative Drafter Kernels (Zero-Write Target KV)
// ================================================================

__global__ void k_dfly_build_block(const float * __restrict__ slot0, const float * __restrict__ mask_emb,
                                   float * __restrict__ out, int bsz, int width, int hidden) {
    int row = blockIdx.x;
    if (row >= bsz * width) return;
    int b = row / width;
    int r = row - b * width;
    const float * src = (r == 0) ? (slot0 + (size_t) b * hidden) : mask_emb;
    float * dst = out + (size_t) row * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" int lk_dfly_build_block(const float * slot0, const float * mask_emb, float * out,
                                   int bsz, int width, int hidden) {
    if (trace_enabled()) trace_pending("lk_dfly_build_block");
    int rows = bsz * width;
    if (rows <= 0) return 0;
    k_dfly_build_block<<<rows, 256, 0, g_stream>>>(slot0, mask_emb, out, bsz, width, hidden);
    CHECK(cudaGetLastError());
    return 0;
}

// Read-Only Target KV + Causal Scratch Block KV Multi-Head FlashMLA-MH16:
// Reads target layer's KV cache (`kc_target`, FP16 or FP32) without writing a
// single byte to it, then attends the drafter's own `k_block[b*width ..= b*width+r]`.
template <bool FP16_KC>
__global__ void k_dfly_mla_attention_mh16(
    const float * __restrict__ q,
    const void * __restrict__ kc_target,
    const float * __restrict__ k_block,
    const float * __restrict__ sinks,
    const int * __restrict__ prefix_lens,
    const int * __restrict__ tables,
    int max_blocks,
    int block_size,
    const int * __restrict__ selected,
    const int * __restrict__ n_sel,
    int max_sel,
    int width,
    int n_heads,
    float scale,
    int split_k,
    float * __restrict__ out,
    float * __restrict__ o_part,
    float * __restrict__ ml_part) {
    __shared__ float sm_kv[8][576];
    __shared__ int s_slots[8];
    const int t = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h_base + warp;

    const int b = t / width;
    const int r = t - b * width;
    const int * table = tables + b * max_blocks;
    const bool use_sel = (selected != nullptr) && (n_sel[b] > 0);
    const int n_pref = use_sel ? n_sel[b] : prefix_lens[b];
    const int * sel = use_sel ? (selected + (size_t) b * max_sel) : nullptr;
    const int n_total = n_pref + r + 1;

    const int j_start = (n_total * s_idx) / split_k;
    const int j_end   = (n_total * (s_idx + 1)) / split_k;

    const float * qrow = q + ((size_t) t * n_heads + h) * 576;
    float q_reg[18];
    #pragma unroll
    for (int k = 0; k < 18; ++k) q_reg[k] = qrow[lane + 32 * k];

    float o_reg[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) o_reg[k] = 0.f;
    float m_val = -INFINITY;
    float l_val = 0.f;

    for (int base = j_start; base < j_end; base += 8) {
        int tile = min(8, j_end - base);
        if (threadIdx.x < tile) {
            int i = base + threadIdx.x;
            if (i < n_pref) {
                s_slots[threadIdx.x] = use_sel
                    ? sel[i]
                    : table[i / block_size] * block_size + (i % block_size);
            } else {
                // Negative tag encodes scratch block row index (b * width + (i - n_pref))
                s_slots[threadIdx.x] = -(1 + b * width + (i - n_pref));
            }
        }
        __syncthreads();
        int total_pairs = tile * 288;
        for (int idx = threadIdx.x; idx < total_pairs; idx += 512) {
            int j = idx / 288;
            int p = idx - j * 288;
            int slot = s_slots[j];
            if (slot >= 0) {
                if constexpr (FP16_KC) {
                    const __half2 * kr2 = (const __half2 *) (((const __half *) kc_target) + (size_t) slot * 576);
                    float2 kv = __half22float2(kr2[p]);
                    sm_kv[j][2 * p]     = kv.x;
                    sm_kv[j][2 * p + 1] = kv.y;
                } else {
                    const float * kr = ((const float *) kc_target) + (size_t) slot * 576;
                    sm_kv[j][2 * p]     = kr[2 * p];
                    sm_kv[j][2 * p + 1] = kr[2 * p + 1];
                }
            } else {
                int bi = -slot - 1;
                const float * kr = k_block + (size_t) bi * 576;
                sm_kv[j][2 * p]     = kr[2 * p];
                sm_kv[j][2 * p + 1] = kr[2 * p + 1];
            }
        }
        __syncthreads();
        for (int j = 0; j < tile; ++j) {
            const float * kv = sm_kv[j];
            float dot = 0.f;
            #pragma unroll
            for (int k = 0; k < 18; ++k) dot = fmaf(q_reg[k], kv[lane + 32 * k], dot);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float m_new = fmaxf(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.f : __expf(m_val - m_new);
            float pj = __expf(score - m_new);
            #pragma unroll
            for (int k = 0; k < 16; ++k) o_reg[k] = fmaf(pj, kv[lane + 32 * k], o_reg[k] * alpha);
            l_val = l_val * alpha + pj;
            m_val = m_new;
        }
        __syncthreads();
    }

    if (split_k == 1) {
        float sink = sinks[h];
        float sink_m = fmaxf(m_val, sink);
        float alpha_f = (m_val == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float inv = 1.f / (l_val * alpha_f + __expf(sink - sink_m));
        float mult = alpha_f * inv;
        float * o_dst = out + ((size_t) t * n_heads + h) * 512;
        #pragma unroll
        for (int k = 0; k < 16; ++k) o_dst[lane + 32 * k] = o_reg[k] * mult;
    } else {
        size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
        float * op = o_part + slot_id * 512;
        #pragma unroll
        for (int k = 0; k < 16; ++k) op[lane + 32 * k] = o_reg[k];
        if (lane == 0) {
            ml_part[slot_id * 2]     = m_val;
            ml_part[slot_id * 2 + 1] = l_val;
        }
    }
}

extern "C" int lk_dfly_mla_attention(
    const float * q, const void * kc_target, int kc_is_f16, const float * k_block, const float * sinks,
    const int * prefix_lens, const int * tables, int max_blocks, int block_size,
    const int * selected, const int * n_sel, int max_sel,
    int bsz, int width, int n_heads, float scale, float * out) {
    if (trace_enabled()) trace_pending("lk_dfly_mla_attention");
    int n_tokens = bsz * width;
    if (n_tokens <= 0 || (n_heads % 16) != 0) return -1;
    int split_k = (n_tokens <= 16) ? 8 : 1;
    if (split_k > 1) {
        size_t need = (size_t) n_tokens * n_heads * split_k;
        if (need > g_mla_split_cap || !g_mla_opart) {
            if (g_mla_opart) cudaFree(g_mla_opart);
            if (g_mla_mlpart) cudaFree(g_mla_mlpart);
            size_t cap = need < 4096 ? 4096 : need;
            CHECK(cudaMalloc(&g_mla_opart, cap * 512 * sizeof(float)));
            CHECK(cudaMalloc(&g_mla_mlpart, cap * 2 * sizeof(float)));
            g_mla_split_cap = cap;
        }
    }
    dim3 grid(n_tokens, n_heads / 16, split_k);
    if (kc_is_f16) {
        k_dfly_mla_attention_mh16<true><<<grid, 512, 0, g_stream>>>(
            q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
            selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
    } else {
        k_dfly_mla_attention_mh16<false><<<grid, 512, 0, g_stream>>>(
            q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
            selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
    }
    CHECK(cudaGetLastError());
    if (split_k > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_mla_splitk_reduce<<<rgrid, 256, 0, g_stream>>>(g_mla_opart, g_mla_mlpart, sinks, n_heads, split_k, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}
