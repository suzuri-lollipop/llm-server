// CUDA kernels for the inference engine, behind a plain C ABI.
//
// Conventions: all pointers are device pointers unless noted; tensors are
// row-major f32; weights are `[n, k]` (output rows). Every function returns
// 0 on success or a non-zero CUDA error code.
//
// v1 kernels favour clarity over peak throughput: the self-improvement loop
// (plan phase 5) optimizes them under the logit-equivalence gate.

#include "lk_cuda.h"
#include "lk_iq_grids.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sched.h>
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
    std::call_once(once, [] { if (!g_stream) cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking); });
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
    work_stream();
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

int lk_cuda_memcpy_h2d(void * dst, const void * src, size_t bytes) {
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream));
    return 0;
}
int lk_cuda_memcpy_d2h(void * dst, const void * src, size_t bytes) {
    CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    return 0;
}
int lk_cuda_memset(void * dst, int value, size_t bytes) {
    work_stream();
    CHECK(cudaMemsetAsync(dst, value, bytes, g_stream));
    return 0;
}
int lk_cuda_memset_async(void * dst, int value, size_t bytes) { work_stream(); CHECK(cudaMemsetAsync(dst, value, bytes, g_stream)); return 0; }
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
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float load_f16_scale(const uint8_t * p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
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

__global__ void k_mul_sigmoid_f4(const float4 * __restrict__ x, const float4 * __restrict__ gate,
                                 float4 * __restrict__ out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 xv = x[i];
        float4 gv = gate[i];
        float4 r;
        r.x = xv.x / (1.f + expf(-gv.x));
        r.y = xv.y / (1.f + expf(-gv.y));
        r.z = xv.z / (1.f + expf(-gv.z));
        r.w = xv.w / (1.f + expf(-gv.w));
        out[i] = r;
    }
}

__global__ void k_mul_sigmoid(const float * __restrict__ x, const float * __restrict__ gate,
                              float * __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] / (1.f + expf(-gate[i]));
}

extern "C" int lk_mul_sigmoid(const float * x, const float * gate, float * out, int n) {
    if (trace_enabled()) trace_pending("lk_mul_sigmoid");
    int t = 256;
    if ((n & 3) == 0 && (((uintptr_t) x | (uintptr_t) gate | (uintptr_t) out) & 15) == 0) {
        int n4 = n >> 2;
        k_mul_sigmoid_f4<<<(n4 + t - 1) / t, t, 0, g_stream>>>(
            reinterpret_cast<const float4 *>(x), reinterpret_cast<const float4 *>(gate),
            reinterpret_cast<float4 *>(out), n4);
    } else {
        k_mul_sigmoid<<<(n + t - 1) / t, t, 0, g_stream>>>(x, gate, out, n);
    }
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

// Vectorized packed Q8_0 GEMV (M = 1..=8):
// - Each lane reads 4 consecutive int8 quants (unaligned_uint4) -> 128 elems/warp/iter (4x fewer iters)
// - Hardware __half2float scale conversion
// - float4 coalesced loads of x[0..M]
// - Zero local-memory spills (templated over M and RPW)
template <int M, int RPW>
__global__ void k_gemv_q8_0_m(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row0 >= n) return;
    const int rows = min(RPW, n - row0);
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;

    float acc[RPW][M];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < M; ++j) acc[r][j] = 0.f;
    }

    for (int t = 0; t < k; t += 128) {
        const int e = t + e0;
        if (e < k) {
            float4 xv[M];
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                xv[j] = *reinterpret_cast<const float4 *>(x + (size_t) j * k + e);
            }
            const size_t bi = (size_t) ((t >> 5) + blk) * 34;
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * wr = w + (size_t) (row0 + r) * row_bytes + bi;
                    const float d = load_f16_scale(wr);
                    const uint q = unaligned_uint4(wr + 2 + off);
                    const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                    const float w0 = (float) qq[0] * d;
                    const float w1 = (float) qq[1] * d;
                    const float w2 = (float) qq[2] * d;
                    const float w3 = (float) qq[3] * d;
                    #pragma unroll
                    for (int j = 0; j < M; ++j) {
                        acc[r][j] = fmaf(xv[j].w, w3, fmaf(xv[j].z, w2, fmaf(xv[j].y, w1, fmaf(xv[j].x, w0, acc[r][j]))));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r < rows) {
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                float v = warp_sum(acc[r][j]);
                if (lane == 0) out[(size_t) j * n + row0 + r] = v;
            }
        }
    }
}

extern "C" int lk_cuda_gemv_q8_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0");
    // Use 2 rows/warp for large matrices across all m=1..8 to halve x reads;
    // warps=4 for m>=5 lowers per-block register footprint for higher occupancy.
    bool use_rpw2 = (n > 2048);
    int warps = (use_rpw2 && m >= 5) ? 4 : 8;
    int rpw = use_rpw2 ? 2 : 1;
    int grid = (n + warps * rpw - 1) / (warps * rpw);
    if (use_rpw2) {
        switch (m) {
            case 1: k_gemv_q8_0_m<1, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 2: k_gemv_q8_0_m<2, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 3: k_gemv_q8_0_m<3, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 4: k_gemv_q8_0_m<4, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 5: k_gemv_q8_0_m<5, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 6: k_gemv_q8_0_m<6, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 7: k_gemv_q8_0_m<7, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 8: k_gemv_q8_0_m<8, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            default: return -1;
        }
    } else {
        switch (m) {
            case 1: k_gemv_q8_0_m<1, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 2: k_gemv_q8_0_m<2, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 3: k_gemv_q8_0_m<3, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 4: k_gemv_q8_0_m<4, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 5: k_gemv_q8_0_m<5, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 6: k_gemv_q8_0_m<6, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 7: k_gemv_q8_0_m<7, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 8: k_gemv_q8_0_m<8, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            default: return -1;
        }
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Vectorized packed Q4_0 GEMV (M = 1..=8):
// - All 32 warp lanes active (previously lanes 16..31 were idle!).
// - Each lane reads 4 quant bytes (= 8 weights: 4 low-nibble + 4 high-nibble)
//   from 8 Q4_0 blocks per iteration (256 elements/warp/iter, 8x fewer iters).
// - float4 coalesced loads of x[0..M] and hardware __half2float scale conversion.
template <int M, int RPW>
__global__ void k_gemv_q4_0_m(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row0 >= n) return;
    const int rows = min(RPW, n - row0);
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 18;
    const int blk_in_tile = lane >> 2;  // 0..7 -> 8 Q4_0 blocks per iter
    const int qoff = (lane & 3) * 4;    // 0, 4, 8, 12

    float acc[RPW][M];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < M; ++j) acc[r][j] = 0.f;
    }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + blk_in_tile;
        if (b < nb) {
            const int base = b * 32 + qoff;
            const size_t bi = (size_t) b * 18;
            // Load weights for all RPW rows first (4 regs), then stream x[j] one
            // token at a time (8 regs vs 8*M=64 regs) -> STACK:0 even at M=8 RPW=2!
            float dr[RPW];
            uint qr[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * blk = w + (size_t) (row0 + r) * row_bytes + bi;
                    dr[r] = load_f16_scale(blk);
                    qr[r] = unaligned_uint4(blk + 2 + qoff);
                } else {
                    dr[r] = 0.f;
                    qr[r] = 0u;
                }
            }
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const float * xj = x + (size_t) j * k + base;
                const float4 xlo = *reinterpret_cast<const float4 *>(xj);
                const float4 xhi = *reinterpret_cast<const float4 *>(xj + 16);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (r < rows) {
                        const uint q = qr[r];
                        const float d = dr[r];
                        float s = 0.f;
                        s = fmaf(xlo.x, (float) ((int) (q & 0x0fu) - 8), s);
                        s = fmaf(xlo.y, (float) ((int) ((q >> 8) & 0x0fu) - 8), s);
                        s = fmaf(xlo.z, (float) ((int) ((q >> 16) & 0x0fu) - 8), s);
                        s = fmaf(xlo.w, (float) ((int) ((q >> 24) & 0x0fu) - 8), s);
                        s = fmaf(xhi.x, (float) ((int) ((q >> 4) & 0x0fu) - 8), s);
                        s = fmaf(xhi.y, (float) ((int) ((q >> 12) & 0x0fu) - 8), s);
                        s = fmaf(xhi.z, (float) ((int) ((q >> 20) & 0x0fu) - 8), s);
                        s = fmaf(xhi.w, (float) ((int) ((q >> 28) & 0x0fu) - 8), s);
                        acc[r][j] = fmaf(s, d, acc[r][j]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r < rows) {
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                float v = warp_sum(acc[r][j]);
                if (lane == 0) out[(size_t) j * n + row0 + r] = v;
            }
        }
    }
}

extern "C" int lk_cuda_gemv_q4_0(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0");
    bool use_rpw2 = (n > 2048);
    int warps = (use_rpw2 && m >= 5) ? 4 : 8;
    int rpw = use_rpw2 ? 2 : 1;
    int grid = (n + warps * rpw - 1) / (warps * rpw);
    if (use_rpw2) {
        switch (m) {
            case 1: k_gemv_q4_0_m<1, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 2: k_gemv_q4_0_m<2, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 3: k_gemv_q4_0_m<3, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 4: k_gemv_q4_0_m<4, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 5: k_gemv_q4_0_m<5, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 6: k_gemv_q4_0_m<6, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 7: k_gemv_q4_0_m<7, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 8: k_gemv_q4_0_m<8, 2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            default: return -1;
        }
    } else {
        switch (m) {
            case 1: k_gemv_q4_0_m<1, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 2: k_gemv_q4_0_m<2, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 3: k_gemv_q4_0_m<3, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 4: k_gemv_q4_0_m<4, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 5: k_gemv_q4_0_m<5, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 6: k_gemv_q4_0_m<6, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 7: k_gemv_q4_0_m<7, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            case 8: k_gemv_q4_0_m<8, 1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
            default: return -1;
        }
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
        cublasSetStream(g_cublas, work_stream());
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

// ---- MXFP4, Q5_K, Q6_K, IQ* shared helpers & unified dequantizer ----
__device__ __forceinline__ float e8m0_half_f32_dev(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e2m1_fp4_dev(uint32_t c) {
    uint32_t mag = (0xC8643210u >> ((c & 7u) * 4u)) & 0xfu;
    float v = __uint2float_rn(mag);
    return (c & 8u) ? -v : v;
}

__device__ __constant__ int8_t KVALUES_IQ4NL_DEV[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __constant__ uint8_t IQ2_VALS_DEV[4] = {8, 25, 43, 0};
__device__ __constant__ uint8_t IQ3XXS_VALS_DEV[8] = {4, 12, 20, 28, 36, 44, 52, 62};

__device__ __forceinline__ uint16_t rd_u16_dev(const uint8_t * p, int off) {
    return (uint16_t) p[off] | ((uint16_t) p[off + 1] << 8);
}

__device__ __forceinline__ uint32_t rd_u32_dev(const uint8_t * p, int off) {
    return (uint32_t) p[off]
        | ((uint32_t) p[off + 1] << 8)
        | ((uint32_t) p[off + 2] << 16)
        | ((uint32_t) p[off + 3] << 24);
}

__device__ __forceinline__ uint8_t ksigns_iq2xs_dev(uint8_t s) {
    return (uint8_t)(s | ((__popc((unsigned int) s) & 1) << 7));
}

// Unified per-element dequantizer supporting all GGML quant types on both sm_86 and sm_120a.
__device__ __forceinline__ float dequant_elem_generic(int dtype, const uint8_t * __restrict__ src, int r, int c, int cols) {
    if (dtype == 8) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 34 + (c / 32) * 34;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        return (float) ((int8_t) blk[2 + (c & 31)]) * d;
    } else if (dtype == 2) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 18 + (c / 32) * 18;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int j = c & 31;
        return j < 16 ? (float) ((int) (blk[2 + j] & 0x0f) - 8) * d
                      : (float) ((int) (blk[2 + j - 16] >> 4) - 8) * d;
    } else if (dtype == 39) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 17 + (c / 32) * 17;
        float d = e8m0_half_f32_dev(blk[0]);
        int j = c & 31;
        uint32_t nib = j < 16 ? (blk[1 + j] & 0x0f) : (blk[1 + j - 16] >> 4);
        return e2m1_fp4_dev(nib) * d;
    } else if (dtype == 20) {
        int nb = cols / 32;
        const uint8_t * blk = src + (size_t) r * nb * 18 + (c / 32) * 18;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int j = c & 31;
        uint32_t nib = j < 16 ? (blk[2 + j] & 0x0f) : (blk[2 + j - 16] >> 4);
        return (float) KVALUES_IQ4NL_DEV[nib] * d;
    } else if (dtype == 12) {
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 144 + (c / 256) * 144;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        float dmin = f16_to_f32(rd_u16_dev(blk, 2));
        int g = (c & 255) >> 6;
        int l = c & 63;
        uint8_t sc, mn;
        scale_min_k4(2 * g + (l >= 32 ? 1 : 0), blk + 4, &sc, &mn);
        const uint8_t * q = blk + 16 + g * 32 + (l & 31);
        return (l < 32 ? (float) (q[0] & 0x0f) : (float) (q[0] >> 4)) * (d * sc) - (dmin * mn);
    } else if (dtype == 13) {
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 176 + (c / 256) * 176;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        float dmin = f16_to_f32(rd_u16_dev(blk, 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        int g = (c & 255) >> 6;
        int l = c & 63;
        int lo = l < 32;
        int ll = l & 31;
        uint8_t sc, mn;
        scale_min_k4(2 * g + (lo ? 0 : 1), scales, &sc, &mn);
        uint8_t u = (uint8_t) (1u << (2 * g + (lo ? 0 : 1)));
        int q4 = lo ? (qs[g * 32 + ll] & 0x0f) : (qs[g * 32 + ll] >> 4);
        int q5 = (qh[ll] & u) ? 16 : 0;
        return (float) (q4 + q5) * (d * sc) - (dmin * mn);
    } else if (dtype == 14) {
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 210 + (c / 256) * 210;
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t * sc_arr = reinterpret_cast<const int8_t *>(blk + 192);
        float d = f16_to_f32(rd_u16_dev(blk, 208));
        int k256 = c & 255;
        int half = k256 >> 7;
        int rem = k256 & 127;
        int part = rem >> 5;
        int l = rem & 31;
        int is = l >> 4;
        const uint8_t * qlp = ql + half * 64;
        const uint8_t * qhp = qh + half * 32;
        const int8_t * scp = sc_arr + half * 8;
        int q;
        int8_t sc;
        if (part == 0) {
            q = ((qlp[l] & 0x0f) | (((qhp[l] >> 0) & 3) << 4)) - 32;
            sc = scp[is];
        } else if (part == 1) {
            q = ((qlp[l + 32] & 0x0f) | (((qhp[l] >> 2) & 3) << 4)) - 32;
            sc = scp[is + 2];
        } else if (part == 2) {
            q = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
            sc = scp[is + 4];
        } else {
            q = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
            sc = scp[is + 6];
        }
        return d * (float) sc * (float) q;
    } else if (dtype == 16) { // IQ2_XXS
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 66 + (c / 256) * 66;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib32 = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j = k256 & 7;
        const uint8_t * qs = blk + 2 + 8 * ib32;
        uint32_t aux1 = rd_u32_dev(qs, 4);
        float db = (d * (0.5f + (float) (aux1 >> 28))) * 0.25f;
        uint16_t g = KGRID_IQ2_XXS[qs[l]];
        uint8_t signs = ksigns_iq2xs_dev((uint8_t) ((aux1 >> (7 * l)) & 0x7fu));
        float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
        float s = (signs & (1u << j)) ? -1.f : 1.f;
        return (db * mag) * s;
    } else if (dtype == 17) { // IQ2_XS
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 74 + (c / 256) * 74;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib32 = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j = k256 & 7;
        uint8_t scb = blk[66 + ib32];
        float db = (d * (0.5f + (float) ((l < 2) ? (scb & 0x0f) : (scb >> 4)))) * 0.25f;
        uint16_t q = rd_u16_dev(blk, 2 + 2 * (4 * ib32 + l));
        uint16_t g = KGRID_IQ2_XS[q & 511];
        uint8_t signs = ksigns_iq2xs_dev((uint8_t) (q >> 9));
        float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
        float s = (signs & (1u << j)) ? -1.f : 1.f;
        return (db * mag) * s;
    } else if (dtype == 22) { // IQ2_S
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 82 + (c / 256) * 82;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib32 = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j = k256 & 7;
        uint8_t scb = blk[74 + ib32];
        float dl = (d * (0.5f + (float) ((l < 2) ? (scb & 0x0f) : (scb >> 4)))) * 0.25f;
        int gidx = (int) blk[2 + 4 * ib32 + l] | (((blk[66 + ib32] >> (2 * l)) & 3) << 8);
        uint16_t g = KGRID_IQ2_S[gidx];
        uint8_t sgn = blk[34 + 4 * ib32 + l];
        float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
        float s = (sgn & (1u << j)) ? -1.f : 1.f;
        return (dl * mag) * s;
    } else if (dtype == 18) { // IQ3_XXS
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 98 + (c / 256) * 98;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib32 = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j8 = k256 & 7;
        uint32_t aux32 = rd_u32_dev(blk, 66 + 4 * ib32);
        float db = (d * (0.5f + (float) (aux32 >> 28))) * 0.5f;
        uint8_t signs = ksigns_iq2xs_dev((uint8_t) ((aux32 >> (7 * l)) & 0x7fu));
        int half4 = j8 >> 2;
        int j = j8 & 3;
        uint16_t g = KGRID_IQ3_XXS[blk[2 + 8 * ib32 + 2 * l + half4]];
        float mag = (float) IQ3XXS_VALS_DEV[(g >> (3 * j)) & 7];
        float s = (signs & (1u << j8)) ? -1.f : 1.f;
        return (db * mag) * s;
    } else if (dtype == 21) { // IQ3_S
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 110 + (c / 256) * 110;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib32 = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j8 = k256 & 7;
        uint8_t scb = blk[106 + (ib32 >> 1)];
        uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0x0f);
        float db = d * (float) (1 + 2 * (int) sc4);
        int half4 = j8 >> 2;
        int j = j8 & 3;
        int gidx = (int) blk[2 + 8 * ib32 + 2 * l + half4]
                 | (((blk[66 + ib32] >> (2 * l + half4)) & 1) << 8);
        uint16_t g = KGRID_IQ3_S[gidx];
        uint8_t sgn = blk[74 + 4 * ib32 + l];
        float mag = (float) (2 * ((g >> (3 * j)) & 7) + 1);
        float s = (sgn & (1u << j8)) ? -1.f : 1.f;
        return (db * mag) * s;
    } else if (dtype == 19) { // IQ1_S
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 50 + (c / 256) * 50;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        int k256 = c & 255;
        int ib = k256 >> 5;
        int l = (k256 >> 3) & 3;
        int j = k256 & 7;
        uint16_t q = rd_u16_dev(blk, 34 + 2 * ib);
        float dl = d * (float) (2 * ((q >> 12) & 7) + 1);
        float delta = (q & 0x8000u) ? -0.125f : 0.125f;
        int gidx = (int) blk[2 + 4 * ib + l] | (((q >> (3 * l)) & 7) << 8);
        uint16_t g = KGRID_IQ1_S[gidx];
        float gv = (float) ((int) ((g >> (2 * j)) & 3) - 1);
        return dl * (gv + delta);
    } else if (dtype == 29) { // IQ1_M
        int nb = cols / 256;
        const uint8_t * blk = src + (size_t) r * nb * 56 + (c / 256) * 56;
        uint16_t sc0 = rd_u16_dev(blk, 48);
        uint16_t sc1 = rd_u16_dev(blk, 50);
        uint16_t sc2 = rd_u16_dev(blk, 52);
        uint16_t sc3 = rd_u16_dev(blk, 54);
        uint16_t d_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
        float d = f16_to_f32(d_u16);
        int k256 = c & 255;
        int g = k256 >> 3;
        int j = k256 & 7;
        int sb = g >> 1;
        uint16_t scw = (sb >> 2) == 0 ? sc0 : ((sb >> 2) == 1 ? sc1 : ((sb >> 2) == 2 ? sc2 : sc3));
        uint16_t sc3v = (scw >> (3 * (sb & 3))) & 7;
        float dl = d * (float) (2 * sc3v + 1);
        uint8_t nib = (blk[32 + (g >> 1)] >> (4 * (g & 1))) & 0x0fu;
        int gidx = (int) blk[g] | (((int) (nib & 7)) << 8);
        float delta = (nib & 8) ? -0.125f : 0.125f;
        uint16_t grid = KGRID_IQ1_S[gidx];
        float gv = (float) ((int) ((grid >> (2 * j)) & 3) - 1);
        return dl * (gv + delta);
    } else if (dtype == 80) {
        int ng = cols / 128;
        int g = c >> 7;
        int j = c & 127;
        int b = j >> 5;
        const uint8_t * grp = src + (size_t) r * ng * 144 + (size_t) g * 144;
        float d = f16_to_f32(rd_u16_dev(grp, 128 + 2 * b));
        return (float) ((int8_t) grp[j]) * d;
    }
    return 0.f;
}

// Fast warp-per-row MXFP4 GEMV (up to 8 tokens, works on sm_86 and sm_120a).
__global__ void k_gemv_mxfp4(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n) return;
    int nb = k / 32;
    const uint8_t * row_w = w + (size_t) warp * nb * 17;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t * blk = row_w + (size_t) b * 17;
        float d = e8m0_half_f32_dev(blk[0]);
        const uint8_t * qs = blk + 1;
        int base = b * 32;
        for (int t = 0; t < m; ++t) {
            const float * xt = x + (size_t) t * k + base;
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                s = fmaf(e2m1_fp4_dev(q & 0x0fu), xt[j], s);
                s = fmaf(e2m1_fp4_dev(q >> 4),    xt[j + 16], s);
            }
            acc[t] = fmaf(s, d, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < m) {
            float v = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) t * n + warp] = v;
        }
    }
}

extern "C" int lk_cuda_gemv_mxfp4(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_mxfp4");
    int warps = 8;
    k_gemv_mxfp4<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Fast warp-per-row IQ4_NL GEMV (up to 8 tokens).
__global__ void k_gemv_iq4_nl(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n) return;
    int nb = k / 32;
    const uint8_t * row_w = w + (size_t) warp * nb * 18;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t * blk = row_w + (size_t) b * 18;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        const uint8_t * qs = blk + 2;
        int base = b * 32;
        for (int t = 0; t < m; ++t) {
            const float * xt = x + (size_t) t * k + base;
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                s = fmaf((float) KVALUES_IQ4NL_DEV[q & 0x0fu], xt[j], s);
                s = fmaf((float) KVALUES_IQ4NL_DEV[q >> 4],    xt[j + 16], s);
            }
            acc[t] = fmaf(s, d, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < m) {
            float v = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) t * n + warp] = v;
        }
    }
}

extern "C" int lk_cuda_gemv_iq4_nl(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_iq4_nl");
    int warps = 8;
    k_gemv_iq4_nl<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Warp-per-row Q5_K GEMV (m <= 4).
__global__ void k_gemv_q5_k(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    int nb = k / 256;
    const uint8_t * wr = w + (size_t) row * nb * 176;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * 176;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        float dmin = f16_to_f32(rd_u16_dev(blk, 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        uint8_t hb = qh[lane];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * g, scales, &sc0, &m0);
            scale_min_k4(2 * g + 1, scales, &sc1, &m1);
            uint8_t q = qs[g * 32 + lane];
            int qlo = (q & 0x0f) + ((hb & (1u << (2 * g))) ? 16 : 0);
            int qhi = (q >> 4) + ((hb & (1u << (2 * g + 1))) ? 16 : 0);
            float wlo = (float) qlo * (d * sc0) - (dmin * m0);
            float whi = (float) qhi * (d * sc1) - (dmin * m1);
            int base = b * 256 + g * 64;
            for (int t = 0; t < m; ++t) {
                const float * xt = x + (size_t) t * k + base;
                acc[t] = fmaf(xt[lane], wlo, fmaf(xt[32 + lane], whi, acc[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < m) {
            float v = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) t * n + row] = v;
        }
    }
}

extern "C" int lk_cuda_gemv_q5_k(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q5_k");
    int warps = 8;
    k_gemv_q5_k<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Warp-per-row Q6_K GEMV (m <= 4).
__global__ void k_gemv_q6_k(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    int nb = k / 256;
    const uint8_t * wr = w + (size_t) row * nb * 210;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int is = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * 210;
        float d = f16_to_f32(rd_u16_dev(blk, 208));
        for (int half = 0; half < 2; ++half) {
            const uint8_t * ql = blk + half * 64;
            const uint8_t * qh = blk + 128 + half * 32;
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192) + half * 8;
            uint8_t qhl = qh[lane];
            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            float w0 = d * (float) sc[is]     * (float) (((ql0 & 0x0f) | (((qhl >> 0) & 3) << 4)) - 32);
            float w1 = d * (float) sc[is + 2] * (float) (((ql1 & 0x0f) | (((qhl >> 2) & 3) << 4)) - 32);
            float w2 = d * (float) sc[is + 4] * (float) (((ql0 >> 4)   | (((qhl >> 4) & 3) << 4)) - 32);
            float w3 = d * (float) sc[is + 6] * (float) (((ql1 >> 4)   | (((qhl >> 6) & 3) << 4)) - 32);
            int base = b * 256 + half * 128;
            for (int t = 0; t < m; ++t) {
                const float * xt = x + (size_t) t * k + base;
                float s = w0 * xt[lane] + w1 * xt[lane + 32] + w2 * xt[lane + 64] + w3 * xt[lane + 96];
                acc[t] += s;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < m) {
            float v = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) t * n + row] = v;
        }
    }
}

extern "C" int lk_cuda_gemv_q6_k(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q6_k");
    int warps = 8;
    k_gemv_q6_k<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Warp-per-row IQ1/IQ2/IQ3 GEMV (m <= 4): 32 lanes map 1:1 to the 32 groups of 8
// weights inside each 256-value superblock! Coalesced float4 x loads + constant-cache grids.
__global__ void k_gemv_iq(int dtype, const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int m, int k, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    int nb = k / 256;
    int bpb = 0;
    if      (dtype == 16) bpb = 66;
    else if (dtype == 17) bpb = 74;
    else if (dtype == 22) bpb = 82;
    else if (dtype == 18) bpb = 98;
    else if (dtype == 21) bpb = 110;
    else if (dtype == 19) bpb = 50;
    else if (dtype == 29) bpb = 56;
    else return;
    const uint8_t * wr = w + (size_t) row * nb * bpb;
    int ib32 = lane >> 2;
    int l = lane & 3;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * bpb;
        float w8[8];
        if (dtype == 16) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            const uint8_t * qs = blk + 2 + 8 * ib32;
            uint32_t aux1 = rd_u32_dev(qs, 4);
            float db = (d * (0.5f + (float) (aux1 >> 28))) * 0.25f;
            uint16_t g = KGRID_IQ2_XXS[qs[l]];
            uint8_t signs = ksigns_iq2xs_dev((uint8_t) ((aux1 >> (7 * l)) & 0x7fu));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
                w8[j] = (signs & (1u << j)) ? -(db * mag) : (db * mag);
            }
        } else if (dtype == 17) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            uint8_t scb = blk[66 + ib32];
            float db = (d * (0.5f + (float) ((l < 2) ? (scb & 0x0f) : (scb >> 4)))) * 0.25f;
            uint16_t q = rd_u16_dev(blk, 2 + 2 * lane);
            uint16_t g = KGRID_IQ2_XS[q & 511];
            uint8_t signs = ksigns_iq2xs_dev((uint8_t) (q >> 9));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
                w8[j] = (signs & (1u << j)) ? -(db * mag) : (db * mag);
            }
        } else if (dtype == 22) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            uint8_t scb = blk[74 + ib32];
            float dl = (d * (0.5f + (float) ((l < 2) ? (scb & 0x0f) : (scb >> 4)))) * 0.25f;
            int gidx = (int) blk[2 + lane] | (((blk[66 + ib32] >> (2 * l)) & 3) << 8);
            uint16_t g = KGRID_IQ2_S[gidx];
            uint8_t sgn = blk[34 + lane];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float mag = (float) IQ2_VALS_DEV[(g >> (2 * j)) & 3];
                w8[j] = (sgn & (1u << j)) ? -(dl * mag) : (dl * mag);
            }
        } else if (dtype == 18) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            uint32_t aux32 = rd_u32_dev(blk, 66 + 4 * ib32);
            float db = (d * (0.5f + (float) (aux32 >> 28))) * 0.5f;
            uint8_t signs = ksigns_iq2xs_dev((uint8_t) ((aux32 >> (7 * l)) & 0x7fu));
            uint16_t g1 = KGRID_IQ3_XXS[blk[2 + 2 * lane]];
            uint16_t g2 = KGRID_IQ3_XXS[blk[2 + 2 * lane + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float m1 = (float) IQ3XXS_VALS_DEV[(g1 >> (3 * j)) & 7];
                float m2 = (float) IQ3XXS_VALS_DEV[(g2 >> (3 * j)) & 7];
                w8[j]     = (signs & (1u << j))       ? -(db * m1) : (db * m1);
                w8[j + 4] = (signs & (1u << (j + 4))) ? -(db * m2) : (db * m2);
            }
        } else if (dtype == 21) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            uint8_t scb = blk[106 + (ib32 >> 1)];
            uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0x0f);
            float db = d * (float) (1 + 2 * (int) sc4);
            int gidx1 = (int) blk[2 + 2 * lane]     | (((blk[66 + ib32] >> (2 * l))     & 1) << 8);
            int gidx2 = (int) blk[2 + 2 * lane + 1] | (((blk[66 + ib32] >> (2 * l + 1)) & 1) << 8);
            uint16_t g1 = KGRID_IQ3_S[gidx1];
            uint16_t g2 = KGRID_IQ3_S[gidx2];
            uint8_t sgn = blk[74 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float m1 = (float) (2 * ((g1 >> (3 * j)) & 7) + 1);
                float m2 = (float) (2 * ((g2 >> (3 * j)) & 7) + 1);
                w8[j]     = (sgn & (1u << j))       ? -(db * m1) : (db * m1);
                w8[j + 4] = (sgn & (1u << (j + 4))) ? -(db * m2) : (db * m2);
            }
        } else if (dtype == 19) {
            float d = f16_to_f32(rd_u16_dev(blk, 0));
            uint16_t q = rd_u16_dev(blk, 34 + 2 * ib32);
            float dl = d * (float) (2 * ((q >> 12) & 7) + 1);
            float delta = (q & 0x8000u) ? -0.125f : 0.125f;
            int gidx = (int) blk[2 + lane] | (((q >> (3 * l)) & 7) << 8);
            uint16_t g = KGRID_IQ1_S[gidx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w8[j] = dl * ((float) ((int) ((g >> (2 * j)) & 3) - 1) + delta);
            }
        } else { // dtype == 29 (IQ1_M)
            uint16_t sc0 = rd_u16_dev(blk, 48);
            uint16_t sc1 = rd_u16_dev(blk, 50);
            uint16_t sc2 = rd_u16_dev(blk, 52);
            uint16_t sc3 = rd_u16_dev(blk, 54);
            uint16_t d_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
            float d = f16_to_f32(d_u16);
            int sb = lane >> 1;
            uint16_t scw = (sb >> 2) == 0 ? sc0 : ((sb >> 2) == 1 ? sc1 : ((sb >> 2) == 2 ? sc2 : sc3));
            uint16_t sc3v = (scw >> (3 * (sb & 3))) & 7;
            float dl = d * (float) (2 * sc3v + 1);
            uint8_t nib = (blk[32 + (lane >> 1)] >> (4 * (lane & 1))) & 0x0fu;
            int gidx = (int) blk[lane] | (((int) (nib & 7)) << 8);
            float delta = (nib & 8) ? -0.125f : 0.125f;
            uint16_t g = KGRID_IQ1_S[gidx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                w8[j] = dl * ((float) ((int) ((g >> (2 * j)) & 3) - 1) + delta);
            }
        }
        int xoff = b * 256 + lane * 8;
        for (int t = 0; t < m; ++t) {
            const float * xt = x + (size_t) t * k + xoff;
            float4 xa = *reinterpret_cast<const float4 *>(xt);
            float4 xb = *reinterpret_cast<const float4 *>(xt + 4);
            acc[t] += w8[0] * xa.x + w8[1] * xa.y + w8[2] * xa.z + w8[3] * xa.w
                    + w8[4] * xb.x + w8[5] * xb.y + w8[6] * xb.z + w8[7] * xb.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < m) {
            float v = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) t * n + row] = v;
        }
    }
}

extern "C" int lk_cuda_gemv_iq(int dtype, const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_iq");
    int warps = 8;
    k_gemv_iq<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(dtype, x, w, out, m, k, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Dequantize packed rows to f32 scratch (prefill path for packed weights).
__global__ void k_dequant_rows(int dtype, const uint8_t * __restrict__ src, float * __restrict__ out, int rows, int cols) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) rows * cols;
    if (i >= total) return;
    int r = (int) (i / cols);
    int c = (int) (i % cols);
    out[i] = dequant_elem_generic(dtype, src, r, c, cols);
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
    if (dtype == 8) return (size_t)(k / 32) * 34;
    if (dtype == 39) return (size_t)(k / 32) * 17;
    if (dtype == 20) return (size_t)(k / 32) * 18;
    return (size_t)(k / 256) * 144;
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

__device__ __forceinline__ float row_mxfp4(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    int nb = k / 32;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t * blk = wr + (size_t) b * 17;
        float d = e8m0_half_f32_dev(blk[0]);
        const uint8_t * qs = blk + 1;
        const float * xb = sx + b * 32;
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            s = fmaf(e2m1_fp4_dev(q & 0x0fu), xb[j], s);
            s = fmaf(e2m1_fp4_dev(q >> 4),    xb[j + 16], s);
        }
        acc = fmaf(s, d, acc);
    }
    return acc;
}

__device__ __forceinline__ float row_iq4_nl(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    int nb = k / 32;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t * blk = wr + (size_t) b * 18;
        float d = f16_to_f32(rd_u16_dev(blk, 0));
        const uint8_t * qs = blk + 2;
        const float * xb = sx + b * 32;
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            s = fmaf((float) KVALUES_IQ4NL_DEV[q & 0x0fu], xb[j], s);
            s = fmaf((float) KVALUES_IQ4NL_DEV[q >> 4],    xb[j + 16], s);
        }
        acc = fmaf(s, d, acc);
    }
    return acc;
}

__device__ __forceinline__ float row_fast(int dtype, const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    if (dtype == 8) return row_q8_0(sx, wr, k, lane);
    if (dtype == 39) return row_mxfp4(sx, wr, k, lane);
    if (dtype == 20) return row_iq4_nl(sx, wr, k, lane);
    return row_q4_k(sx, wr, k, lane);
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

template <int RPW>
__global__ void k_gemv_q8_0_m1(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 34;
    const int row = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row >= n) return;
    const int rows = min(RPW, n - row);
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;
    float acc[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.f;
    for (int t = 0; t < k; t += 128) {
        if (t + e0 < k) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + t + e0);
            const size_t bi = (size_t) ((t >> 5) + blk) * 34;
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * wr = w + (size_t) (row + r) * row_bytes + bi;
                    const uint q = unaligned_uint4(wr + 2 + off);
                    const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                    const float dot = fmaf(qq[3], xv.w, fmaf(qq[2], xv.z, fmaf(qq[1], xv.y, (float) qq[0] * xv.x)));
                    acc[r] = fmaf(dot, load_f16_scale(wr), acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r < rows) {
            float v = warp_sum(acc[r]);
            if (lane == 0) out[row + r] = v;
        }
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
    if (rpw != 1 && rpw != 2 && rpw != 4) rpw = 4;
    int rows_per_block = warps * rpw;
    int grid = (n + rows_per_block - 1) / rows_per_block;
    if (rpw == 1)      k_gemv_q8_0_m1<1><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n);
    else if (rpw == 2) k_gemv_q8_0_m1<2><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n);
    else               k_gemv_q8_0_m1<4><<<grid, 32 * warps, 0, g_stream>>>(x, w, out, k, n);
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
// Register-clean fused multi-matrix Q8_0 decode GEMV (zero stack spills!).
__global__ void k_gemv_q8_0_multi(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                  const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                  float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                  int n0, int n1, int n2, int n3, int nmat, int k) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int r0 = (n0 <= 2048) ? 1 : 4;
    const int r1 = (nmat > 1 && n1 <= 2048) ? 1 : 4;
    const int r2 = (nmat > 2 && n2 <= 2048) ? 1 : 4;
    const int r3 = (nmat > 3 && n3 <= 2048) ? 1 : 4;
    const int b1 = (n0 + 8 * r0 - 1) / (8 * r0);
    const int b2 = b1 + (nmat > 1 ? (n1 + 8 * r1 - 1) / (8 * r1) : 0);
    const int b3 = b2 + (nmat > 2 ? (n2 + 8 * r2 - 1) / (8 * r2) : 0);

    const int b = blockIdx.x;
    const uint8_t * w;
    float * out;
    int n, rpw, rel_b;
    if (b < b1 || nmat <= 1) {
        w = w0; out = o0; n = n0; rpw = r0; rel_b = b;
    } else if (b < b2 || nmat <= 2) {
        w = w1; out = o1; n = n1; rpw = r1; rel_b = b - b1;
    } else if (b < b3 || nmat <= 3) {
        w = w2; out = o2; n = n2; rpw = r2; rel_b = b - b2;
    } else {
        w = w3; out = o3; n = n3; rpw = r3; rel_b = b - b3;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (rel_b * (blockDim.x >> 5) + warp) * rpw;
    if (row0 >= n) return;
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 34;
    const int rows = min(rpw, n - row0);
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = 0; t < k; t += 128) {
        const float4 xv = *reinterpret_cast<const float4 *>(sx + t + e0);
        const size_t bi = (size_t) ((t >> 5) + blk) * 34;
        #define Q8_ROW_ACC(R, ACC) do { \
            const uint8_t * wr = w + (size_t)(row0 + (R)) * row_bytes + bi; \
            const uint q = unaligned_uint4(wr + 2 + off); \
            const int8_t * qq = reinterpret_cast<const int8_t *>(&q); \
            const float dot = fmaf(qq[3], xv.w, fmaf(qq[2], xv.z, fmaf(qq[1], xv.y, (float) qq[0] * xv.x))); \
            (ACC) = fmaf(dot, load_f16_scale(wr), (ACC)); \
        } while (0)
        Q8_ROW_ACC(0, a0);
        if (rows > 1) Q8_ROW_ACC(1, a1);
        if (rows > 2) Q8_ROW_ACC(2, a2);
        if (rows > 3) Q8_ROW_ACC(3, a3);
        #undef Q8_ROW_ACC
    }
    a0 = warp_sum(a0);
    if (lane == 0) out[row0] = a0;
    if (rows > 1) { a1 = warp_sum(a1); if (lane == 0) out[row0 + 1] = a1; }
    if (rows > 2) { a2 = warp_sum(a2); if (lane == 0) out[row0 + 2] = a2; }
    if (rows > 3) { a3 = warp_sum(a3); if (lane == 0) out[row0 + 3] = a3; }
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

// Multi-token (M = 2..8) fused multi-matrix Q8_0 GEMV (exact FP32, RPW = 2 for n > 2048).
template <int M>
__global__ void k_gemv_q8_0_multi_m(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                    const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                    float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                    int n0, int n1, int n2, int n3, int nmat, int k) {
    const int warps = blockDim.x >> 5;
    const int r0 = (n0 > 2048) ? 2 : 1;
    const int r1 = (nmat > 1 && n1 > 2048) ? 2 : 1;
    const int r2 = (nmat > 2 && n2 > 2048) ? 2 : 1;
    const int r3 = (nmat > 3 && n3 > 2048) ? 2 : 1;
    const int b1 = (n0 + warps * r0 - 1) / (warps * r0);
    const int b2 = b1 + (nmat > 1 ? (n1 + warps * r1 - 1) / (warps * r1) : 0);
    const int b3 = b2 + (nmat > 2 ? (n2 + warps * r2 - 1) / (warps * r2) : 0);

    const int b = blockIdx.x;
    const uint8_t * w;
    float * out;
    int n, rpw, rel_b;
    if (b < b1 || nmat <= 1) {
        w = w0; out = o0; n = n0; rpw = r0; rel_b = b;
    } else if (b < b2 || nmat <= 2) {
        w = w1; out = o1; n = n1; rpw = r1; rel_b = b - b1;
    } else if (b < b3 || nmat <= 3) {
        w = w2; out = o2; n = n2; rpw = r2; rel_b = b - b2;
    } else {
        w = w3; out = o3; n = n3; rpw = r3; rel_b = b - b3;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (rel_b * warps + warp) * rpw;
    if (row0 >= n) return;
    const int rows = min(rpw, n - row0);
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int t = 0; t < k; t += 128) {
        if (t + e0 < k) {
            const size_t bi = (size_t) ((t >> 5) + blk) * 34;
            const uint8_t * wr0 = w + (size_t) row0 * row_bytes + bi;
            const float d0 = load_f16_scale(wr0);
            const uint q0 = unaligned_uint4(wr0 + 2 + off);
            const int8_t * qq0 = reinterpret_cast<const int8_t *>(&q0);
            float d1 = 0.f;
            uint q1 = 0u;
            if (rows > 1) {
                const uint8_t * wr1 = w + (size_t) (row0 + 1) * row_bytes + bi;
                d1 = load_f16_scale(wr1);
                q1 = unaligned_uint4(wr1 + 2 + off);
            }
            const int8_t * qq1 = reinterpret_cast<const int8_t *>(&q1);
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + (size_t) j * k + t + e0);
                const float dot0 = fmaf(qq0[3], xv.w, fmaf(qq0[2], xv.z, fmaf(qq0[1], xv.y, (float) qq0[0] * xv.x)));
                a0[j] = fmaf(dot0, d0, a0[j]);
                if (rows > 1) {
                    const float dot1 = fmaf(qq1[3], xv.w, fmaf(qq1[2], xv.z, fmaf(qq1[1], xv.y, (float) qq1[0] * xv.x)));
                    a1[j] = fmaf(dot1, d1, a1[j]);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v0 = warp_sum(a0[j]);
        if (lane == 0) out[(size_t) j * n + row0] = v0;
        if (rows > 1) {
            float v1 = warp_sum(a1[j]);
            if (lane == 0) out[(size_t) j * n + row0 + 1] = v1;
        }
    }
}

extern "C" int lk_cuda_gemv_q8_0_multi_m(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                         float * o0, float * o1, float * o2, float * o3,
                                         int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0_multi_m");
    if (m < 1 || m > 8 || nmat < 1 || nmat > 4) return -1;
    int warps = (m >= 5) ? 4 : 8;
    int ns[4] = {n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0};
    int blocks = 0;
    for (int i = 0; i < nmat; ++i) {
        int r = (ns[i] > 2048) ? 2 : 1;
        blocks += (ns[i] + warps * r - 1) / (warps * r);
    }
    const uint8_t * pw1 = nmat > 1 ? w1 : w0;
    const uint8_t * pw2 = nmat > 2 ? w2 : w0;
    const uint8_t * pw3 = nmat > 3 ? w3 : w0;
    float * po1 = nmat > 1 ? o1 : o0;
    float * po2 = nmat > 2 ? o2 : o0;
    float * po3 = nmat > 3 ? o3 : o0;
    switch (m) {
        case 1: k_gemv_q8_0_multi_m<1><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 2: k_gemv_q8_0_multi_m<2><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 3: k_gemv_q8_0_multi_m<3><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 4: k_gemv_q8_0_multi_m<4><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 5: k_gemv_q8_0_multi_m<5><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 6: k_gemv_q8_0_multi_m<6><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 7: k_gemv_q8_0_multi_m<7><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 8: k_gemv_q8_0_multi_m<8><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        default: return -1;
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Multi-token (M = 1..8) fused multi-matrix Q4_0 GEMV (exact FP32, RPW = 2 for n > 2048).
template <int M>
__global__ void k_gemv_q4_0_multi_m(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                    const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                    float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                    int n0, int n1, int n2, int n3, int nmat, int k) {
    const int warps = blockDim.x >> 5;
    const int r0 = (n0 > 2048) ? 2 : 1;
    const int r1 = (nmat > 1 && n1 > 2048) ? 2 : 1;
    const int r2 = (nmat > 2 && n2 > 2048) ? 2 : 1;
    const int r3 = (nmat > 3 && n3 > 2048) ? 2 : 1;
    const int b1 = (n0 + warps * r0 - 1) / (warps * r0);
    const int b2 = b1 + (nmat > 1 ? (n1 + warps * r1 - 1) / (warps * r1) : 0);
    const int b3 = b2 + (nmat > 2 ? (n2 + warps * r2 - 1) / (warps * r2) : 0);

    const int b = blockIdx.x;
    const uint8_t * w;
    float * out;
    int n, rpw, rel_b;
    if (b < b1 || nmat <= 1) {
        w = w0; out = o0; n = n0; rpw = r0; rel_b = b;
    } else if (b < b2 || nmat <= 2) {
        w = w1; out = o1; n = n1; rpw = r1; rel_b = b - b1;
    } else if (b < b3 || nmat <= 3) {
        w = w2; out = o2; n = n2; rpw = r2; rel_b = b - b2;
    } else {
        w = w3; out = o3; n = n3; rpw = r3; rel_b = b - b3;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (rel_b * warps + warp) * rpw;
    if (row0 >= n) return;
    const int rows = min(rpw, n - row0);
    const int nb = k / 32;
    const size_t row_bytes = (size_t) nb * 18;
    const int blk_in_tile = lane >> 2;
    const int qoff = (lane & 3) * 4;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int bi_blk = b0 + blk_in_tile;
        if (bi_blk < nb) {
            const int base = bi_blk * 32 + qoff;
            const size_t bi = (size_t) bi_blk * 18;
            const uint8_t * blk0 = w + (size_t) row0 * row_bytes + bi;
            const float d0 = load_f16_scale(blk0);
            const uint q0 = unaligned_uint4(blk0 + 2 + qoff);
            float d1 = 0.f;
            uint q1 = 0u;
            if (rows > 1) {
                const uint8_t * blk1 = w + (size_t) (row0 + 1) * row_bytes + bi;
                d1 = load_f16_scale(blk1);
                q1 = unaligned_uint4(blk1 + 2 + qoff);
            }
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const float * xj = x + (size_t) j * k + base;
                const float4 xlo = *reinterpret_cast<const float4 *>(xj);
                const float4 xhi = *reinterpret_cast<const float4 *>(xj + 16);
                {
                    float s = 0.f;
                    s = fmaf(xlo.x, (float) ((int) (q0 & 0x0fu) - 8), s);
                    s = fmaf(xlo.y, (float) ((int) ((q0 >> 8) & 0x0fu) - 8), s);
                    s = fmaf(xlo.z, (float) ((int) ((q0 >> 16) & 0x0fu) - 8), s);
                    s = fmaf(xlo.w, (float) ((int) ((q0 >> 24) & 0x0fu) - 8), s);
                    s = fmaf(xhi.x, (float) ((int) ((q0 >> 4) & 0x0fu) - 8), s);
                    s = fmaf(xhi.y, (float) ((int) ((q0 >> 12) & 0x0fu) - 8), s);
                    s = fmaf(xhi.z, (float) ((int) ((q0 >> 20) & 0x0fu) - 8), s);
                    s = fmaf(xhi.w, (float) ((int) ((q0 >> 28) & 0x0fu) - 8), s);
                    a0[j] = fmaf(s, d0, a0[j]);
                }
                if (rows > 1) {
                    float s = 0.f;
                    s = fmaf(xlo.x, (float) ((int) (q1 & 0x0fu) - 8), s);
                    s = fmaf(xlo.y, (float) ((int) ((q1 >> 8) & 0x0fu) - 8), s);
                    s = fmaf(xlo.z, (float) ((int) ((q1 >> 16) & 0x0fu) - 8), s);
                    s = fmaf(xlo.w, (float) ((int) ((q1 >> 24) & 0x0fu) - 8), s);
                    s = fmaf(xhi.x, (float) ((int) ((q1 >> 4) & 0x0fu) - 8), s);
                    s = fmaf(xhi.y, (float) ((int) ((q1 >> 12) & 0x0fu) - 8), s);
                    s = fmaf(xhi.z, (float) ((int) ((q1 >> 20) & 0x0fu) - 8), s);
                    s = fmaf(xhi.w, (float) ((int) ((q1 >> 28) & 0x0fu) - 8), s);
                    a1[j] = fmaf(s, d1, a1[j]);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v0 = warp_sum(a0[j]);
        if (lane == 0) out[(size_t) j * n + row0] = v0;
        if (rows > 1) {
            float v1 = warp_sum(a1[j]);
            if (lane == 0) out[(size_t) j * n + row0 + 1] = v1;
        }
    }
}

extern "C" int lk_cuda_gemv_q4_0_multi_m(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                         float * o0, float * o1, float * o2, float * o3,
                                         int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0_multi_m");
    if (m < 1 || m > 8 || nmat < 1 || nmat > 4) return -1;
    int warps = (m >= 5) ? 4 : 8;
    int ns[4] = {n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0};
    int blocks = 0;
    for (int i = 0; i < nmat; ++i) {
        int r = (ns[i] > 2048) ? 2 : 1;
        blocks += (ns[i] + warps * r - 1) / (warps * r);
    }
    const uint8_t * pw1 = nmat > 1 ? w1 : w0;
    const uint8_t * pw2 = nmat > 2 ? w2 : w0;
    const uint8_t * pw3 = nmat > 3 ? w3 : w0;
    float * po1 = nmat > 1 ? o1 : o0;
    float * po2 = nmat > 2 ? o2 : o0;
    float * po3 = nmat > 3 ? o3 : o0;
    switch (m) {
        case 1: k_gemv_q4_0_multi_m<1><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 2: k_gemv_q4_0_multi_m<2><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 3: k_gemv_q4_0_multi_m<3><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 4: k_gemv_q4_0_multi_m<4><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 5: k_gemv_q4_0_multi_m<5><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 6: k_gemv_q4_0_multi_m<6><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 7: k_gemv_q4_0_multi_m<7><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        case 8: k_gemv_q4_0_multi_m<8><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
        default: return -1;
    }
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

// ================================================================
// GPU-side exact stochastic sampling & Leviathan/Chen verification
// (handles temperature, top_k, top_p without full-vocab D2H or host sort)
// ================================================================

__device__ __forceinline__ float blk_reduce_max_f(float v, float * sm) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 16) ? sm[lane] : -INFINITY;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float blk_reduce_min_f(float v, float * sm) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 16) ? sm[lane] : INFINITY;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fminf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float blk_reduce_sum_f(float v, float * sm) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 16) ? sm[lane] : 0.f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ int blk_reduce_sum_i(int v, int * sm) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 16) ? sm[lane] : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    int out = sm[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void blk_reduce_argmax(float & val, int & id, float * sm_v, int * sm_i) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, val, off);
        int oi = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > val || (ov == val && oi >= 0 && (id < 0 || oi < id))) {
            val = ov;
            id = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = val;
        sm_i[warp] = id;
    }
    __syncthreads();
    if (warp == 0) {
        val = (lane < 16) ? sm_v[lane] : -INFINITY;
        id  = (lane < 16) ? sm_i[lane] : -1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, val, off);
            int oi = __shfl_down_sync(0xffffffffu, id, off);
            if (ov > val || (ov == val && oi >= 0 && (id < 0 || oi < id))) {
                val = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            sm_v[0] = val;
            sm_i[0] = id;
        }
    }
    __syncthreads();
    val = sm_v[0];
    id = sm_i[0];
    __syncthreads();
}

__device__ __forceinline__ float gumbel_splitmix64(unsigned long long seed, int row, int idx) {
    unsigned long long z = seed
        ^ ((unsigned long long)(unsigned int) row * 0x9e3779b97f4a7c15ULL)
        ^ ((unsigned long long)(unsigned int) idx * 0xbf58476d1ce4e5b9ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    double u = ((double)(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(-log(-log(u)));
}

__global__ void k_verify_sample_rows(
    const float * __restrict__ logits, int vocab,
    const int * __restrict__ draft_ids, const float * __restrict__ temps,
    const int * __restrict__ top_ks, const float * __restrict__ top_ps,
    const unsigned long long * __restrict__ seeds,
    float * __restrict__ out_p_draft, int * __restrict__ out_full_tok, int * __restrict__ out_res_tok) {
    __shared__ float sm_f[16];
    __shared__ int sm_i[16];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row = logits + (size_t) r * vocab;
    const int draft_id = draft_ids[r];
    const float temp = temps[r];
    const int top_k = top_ks[r];
    const float top_p = top_ps[r];
    const unsigned long long seed = seeds[r];

    // Fast greedy path
    if (temp <= 0.f) {
        float bv = -INFINITY;
        int bi = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (v > bv) { bv = v; bi = i; }
        }
        blk_reduce_argmax(bv, bi, sm_f, sm_i);
        if (tid == 0) {
            out_p_draft[r] = (draft_id == bi) ? 1.f : 0.f;
            out_full_tok[r] = bi;
            out_res_tok[r] = bi;
        }
        return;
    }

    // Pass 1: global max and min logits (warms entire vocab row into L2 cache)
    float lmax = -INFINITY, lmin = INFINITY;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > lmax) lmax = v;
        if (v < lmin) lmin = v;
    }
    const float s_max = blk_reduce_max_f(lmax, sm_f);
    const float s_min = blk_reduce_min_f(lmin, sm_f);

    float tau = s_min - 1.f;
    int id_cut = vocab;

    // Optional top_k threshold via 28-step binary search over L2-resident logits
    if (top_k > 0 && top_k < vocab) {
        float lo = s_min, hi = s_max;
        for (int it = 0; it < 28; ++it) {
            float mid = 0.5f * (lo + hi);
            int c = 0;
            for (int i = tid; i < vocab; i += blockDim.x) {
                if (row[i] >= mid) c++;
            }
            int cnt = blk_reduce_sum_i(c, sm_i);
            if (cnt >= top_k) lo = mid;
            else hi = mid;
        }
        int c_gt = 0, c_ge = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (v > lo) c_gt++;
            if (v >= lo) c_ge++;
        }
        int tot_gt = blk_reduce_sum_i(c_gt, sm_i);
        int tot_ge = blk_reduce_sum_i(c_ge, sm_i);
        if (tot_gt >= top_k) {
            lo = hi;
            c_gt = 0; c_ge = 0;
            for (int i = tid; i < vocab; i += blockDim.x) {
                float v = row[i];
                if (v > lo) c_gt++;
                if (v >= lo) c_ge++;
            }
            tot_gt = blk_reduce_sum_i(c_gt, sm_i);
            tot_ge = blk_reduce_sum_i(c_ge, sm_i);
        }
        tau = lo;
        if (tot_ge > top_k) {
            int need_eq = top_k - tot_gt;
            if (need_eq < 0) need_eq = 0;
            int ilo = 0, ihi = vocab;
            for (int it = 0; it < 18; ++it) {
                int imid = (ilo + ihi) >> 1;
                int ce = 0;
                for (int i = tid; i < imid; i += blockDim.x) {
                    if (row[i] == tau) ce++;
                }
                if (blk_reduce_sum_i(ce, sm_i) >= need_eq) ihi = imid;
                else ilo = imid + 1;
            }
            id_cut = ihi;
        }
    }

    // Optional top_p threshold matching `exp(v - s_max) / Z_top`
    if (top_p > 0.f && top_p < 1.f) {
        float z_loc = 0.f;
        for (int i = tid; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (v > tau || (v == tau && i < id_cut)) {
                float d = v - s_max;
                if (d > -20.f) z_loc += __expf(d);
            }
        }
        const float z_top = blk_reduce_sum_f(z_loc, sm_f);
        const float target_mass = top_p * z_top;
        // Any logit below s_max - 20 contributes < 2.1e-9 to softmax mass; tight initial bracket
        // lets 24 iterations reach ~1e-6 precision without scanning dead tail logits.
        float lo = fmaxf(tau, fmaxf(s_min, s_max - 20.f)), hi = s_max;
        for (int it = 0; it < 24; ++it) {
            float mid = 0.5f * (lo + hi);
            float m_loc = 0.f;
            for (int i = tid; i < vocab; i += blockDim.x) {
                float v = row[i];
                if (v >= mid && (v > tau || (v == tau && i < id_cut))) {
                    m_loc += __expf(v - s_max);
                }
            }
            if (blk_reduce_sum_f(m_loc, sm_f) >= target_mass) lo = mid;
            else hi = mid;
        }
        float m_gt_loc = 0.f;
        int eq_loc = 0;
        for (int i = tid; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (v > tau || (v == tau && i < id_cut)) {
                if (v > lo) {
                    float d = v - s_max;
                    if (d > -20.f) m_gt_loc += __expf(d);
                } else if (v == lo) {
                    eq_loc++;
                }
            }
        }
        float mass_gt = blk_reduce_sum_f(m_gt_loc, sm_f);
        int tot_eq = blk_reduce_sum_i(eq_loc, sm_i);
        if (mass_gt >= target_mass && hi > lo) {
            lo = hi;
            m_gt_loc = 0.f; eq_loc = 0;
            for (int i = tid; i < vocab; i += blockDim.x) {
                float v = row[i];
                if (v > tau || (v == tau && i < id_cut)) {
                    if (v > lo) {
                        float d = v - s_max;
                        if (d > -20.f) m_gt_loc += __expf(d);
                    } else if (v == lo) {
                        eq_loc++;
                    }
                }
            }
            mass_gt = blk_reduce_sum_f(m_gt_loc, sm_f);
            tot_eq = blk_reduce_sum_i(eq_loc, sm_i);
        }
        if (lo > tau) {
            tau = lo;
            id_cut = vocab;
        }
        if (tot_eq > 1) {
            float w_eq = fmaxf(expf(tau - s_max), 1e-38f);
            int need_eq = (int) ceilf(fmaxf(target_mass - mass_gt, 0.f) / w_eq);
            if (need_eq < 1) need_eq = 1;
            if (need_eq < tot_eq) {
                int ilo = 0, ihi = id_cut;
                for (int it = 0; it < 18; ++it) {
                    int imid = (ilo + ihi) >> 1;
                    int ce = 0;
                    for (int i = tid; i < imid; i += blockDim.x) {
                        if (row[i] == tau) ce++;
                    }
                    if (blk_reduce_sum_i(ce, sm_i) >= need_eq) ihi = imid;
                    else ilo = imid + 1;
                }
                id_cut = ihi;
            }
        }
    }

    // Final pass: compute temperature-scaled Z, exact p(draft_id), and Gumbel-max full + residual draws
    const float inv_t = 1.f / fmaxf(temp, 1e-6f);
    float sum_w = 0.f;
    float draft_w = 0.f;
    float best_full_s = -INFINITY;
    int best_full_id = -1;
    float best_res_s = -INFINITY;
    int best_res_id = -1;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > tau || (v == tau && i < id_cut)) {
            float sc = (v - s_max) * inv_t;
            float w = expf(sc);
            sum_w += w;
            if (i == draft_id) draft_w = w;
            float gs = sc + gumbel_splitmix64(seed, r, i);
            if (gs > best_full_s) {
                best_full_s = gs;
                best_full_id = i;
            }
            if (i != draft_id && gs > best_res_s) {
                best_res_s = gs;
                best_res_id = i;
            }
        }
    }
    const float tot_w = blk_reduce_sum_f(sum_w, sm_f);
    const float tot_dw = blk_reduce_max_f(draft_w, sm_f);
    blk_reduce_argmax(best_full_s, best_full_id, sm_f, sm_i);
    blk_reduce_argmax(best_res_s, best_res_id, sm_f, sm_i);
    if (tid == 0) {
        out_p_draft[r] = (draft_id >= 0 && tot_w > 0.f) ? (tot_dw / tot_w) : 0.f;
        out_full_tok[r] = (best_full_id >= 0) ? best_full_id : 0;
        out_res_tok[r] = (best_res_id >= 0) ? best_res_id : out_full_tok[r];
    }
}

extern "C" int lk_cuda_verify_rows(const float * logits, int rows, int vocab, const int * draft_ids, const float * temps,
                                   const int * top_ks, const float * top_ps, const unsigned long long * seeds,
                                   float * out_p_draft, int * out_full_tok, int * out_res_tok) {
    if (trace_enabled()) trace_pending("lk_cuda_verify_rows");
    if (rows <= 0 || vocab <= 0) return 0;
    work_stream();
    k_verify_sample_rows<<<rows, 512, 0, g_stream>>>(
        logits, vocab, draft_ids, temps, top_ks, top_ps, seeds, out_p_draft, out_full_tok, out_res_tok);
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
                                const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
                                const int * __restrict__ ring_bases, int ring_cap, int n_tokens,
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
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;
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
            slot = selected ? sel[i]
                            : (ring_cap > 0 ? ring_base + ((lo + i) % ring_cap)
                                            : table[(lo + i) / block_size] * block_size + (lo + i) % block_size);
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
                                const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention");
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * kv_lora + 8 + kv_lora + rope) * sizeof(float);
    k_mla_attention<<<grid, 256, smem, g_stream>>>(q, kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads,
                                                   kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, n_tokens, out);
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

// Un-halved IEEE UE4M3 scale (exact 2x of `ue4m3`), paired with hardware
// IEEE E2M1 decode (`cvt.rn.f16x2.e2m1x2`, exact 0.5x of ggml's KVALUES_FP4):
// `ue4m3_2x(sc) * ieee_e2m1(c) == ue4m3(sc) * e2m1_f32(c)` bit-for-bit!
__device__ __forceinline__ float ue4m3_2x(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.f;
    uint32_t e = (x >> 3) & 0xfu;
    uint32_t m = x & 7u;
    if (e == 0) return (float) m * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Register-packed E2M1 decode: {0,1,2,3,4,6,8,12} packed as nibbles in 0xC8643210u.
// Zero memory / constant-cache traffic, bit-exact.
__device__ __forceinline__ float e2m1_f32(uint32_t c) {
    uint32_t mag = (0xC8643210u >> ((c & 7u) * 4u)) & 0xfu;
    float v = __uint2float_rn(mag);
    return (c & 8u) ? -v : v;
}

// Blackwell-native hardware E2M1x8 -> 4x float2 decode via `cvt.rn.f16x2.e2m1x2`
// (`F2FP.F16.E2M1.UNPACK_B`, zero I2F instructions). Each byte holds (elem[j], elem[j+8]).
__device__ __forceinline__ void decode_e2m1x8_h2(uint32_t cw, __half2 &h0, __half2 &h1, __half2 &h2, __half2 &h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r0, r1, r2, r3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(cw));
    h0 = *reinterpret_cast<const __half2 *>(&r0);
    h1 = *reinterpret_cast<const __half2 *>(&r1);
    h2 = *reinterpret_cast<const __half2 *>(&r2);
    h3 = *reinterpret_cast<const __half2 *>(&r3);
#else
    h0 = __floats2half2_rn(e2m1_f32(cw & 0xfu) * 0.5f,        e2m1_f32((cw >> 4) & 0xfu) * 0.5f);
    h1 = __floats2half2_rn(e2m1_f32((cw >> 8) & 0xfu) * 0.5f, e2m1_f32((cw >> 12) & 0xfu) * 0.5f);
    h2 = __floats2half2_rn(e2m1_f32((cw >> 16) & 0xfu) * 0.5f, e2m1_f32((cw >> 20) & 0xfu) * 0.5f);
    h3 = __floats2half2_rn(e2m1_f32((cw >> 24) & 0xfu) * 0.5f, e2m1_f32((cw >> 28) & 0xfu) * 0.5f);
#endif
}

__device__ __forceinline__ void decode_e2m1x8_f2(uint32_t cw, float2 &f0, float2 &f1, float2 &f2, float2 &f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r0, r1, r2, r3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(cw));
    f0 = __half22float2(*reinterpret_cast<const __half2 *>(&r0));
    f1 = __half22float2(*reinterpret_cast<const __half2 *>(&r1));
    f2 = __half22float2(*reinterpret_cast<const __half2 *>(&r2));
    f3 = __half22float2(*reinterpret_cast<const __half2 *>(&r3));
#else
    f0 = make_float2(e2m1_f32(cw & 0xfu) * 0.5f,        e2m1_f32((cw >> 4) & 0xfu) * 0.5f);
    f1 = make_float2(e2m1_f32((cw >> 8) & 0xfu) * 0.5f, e2m1_f32((cw >> 12) & 0xfu) * 0.5f);
    f2 = make_float2(e2m1_f32((cw >> 16) & 0xfu) * 0.5f,e2m1_f32((cw >> 20) & 0xfu) * 0.5f);
    f3 = make_float2(e2m1_f32((cw >> 24) & 0xfu) * 0.5f,e2m1_f32((cw >> 28) & 0xfu) * 0.5f);
#endif
}

// Dot product of one 16-value NVFP4 sub-block (un-halved scale d2x, 8 code bytes as cw0/cw1)
// with 16 contiguous floats x[0..16) (4 float4 loads). Uses Blackwell F2FP when sm_120+.
__device__ __forceinline__ float nvfp4_subblock_dot_2x(float d2x, uint32_t cw0, uint32_t cw1, const float * __restrict__ xb) {
    float4 x0 = *reinterpret_cast<const float4 *>(xb);
    float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
    float4 x2 = *reinterpret_cast<const float4 *>(xb + 8);
    float4 x3 = *reinterpret_cast<const float4 *>(xb + 12);
    float2 f0, f1, f2, f3;
    decode_e2m1x8_f2(cw0, f0, f1, f2, f3);
    float s = fmaf(f0.x, x0.x, fmaf(f0.y, x2.x,
              fmaf(f1.x, x0.y, fmaf(f1.y, x2.y,
              fmaf(f2.x, x0.z, fmaf(f2.y, x2.z,
              fmaf(f3.x, x0.w, f3.y * x2.w)))))));
    decode_e2m1x8_f2(cw1, f0, f1, f2, f3);
    s = fmaf(f0.x, x1.x, fmaf(f0.y, x3.x,
        fmaf(f1.x, x1.y, fmaf(f1.y, x3.y,
        fmaf(f2.x, x1.z, fmaf(f2.y, x3.z,
        fmaf(f3.x, x1.w, fmaf(f3.y, x3.w, s))))))));
    return s * d2x;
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
            g += nvfp4_subblock_dot_2x(ue4m3_2x(bg[sb]), cg[0], cg[1], xb);
            u += nvfp4_subblock_dot_2x(ue4m3_2x(bu[sb]), cu[0], cu[1], xb);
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
            d += nvfp4_subblock_dot_2x(ue4m3_2x(bd[sb]), cd[0], cd[1], sa + sb_idx * 16);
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
        if (cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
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

// Blackwell-native spill-free grouped NVFP4 MoE kernels (CAP = 1, 2, 4, 8):
// - Zero local-memory spills (STACK: 0): compile-time CAP unrolls gs/us/ds into registers.
// - Hardware `cvt.rn.f16x2.e2m1x2` (`F2FP`) decodes each 8-weight word ONCE and applies it
//   to all tokens in the group; scale multiply (`ue4m3_2x`) deferred to 1 FMA per sub-block.
// - Dynamic smem sized strictly to `max_m * k * 4` (6 KB for m=1, 24 KB for m=4, 48 KB for m=8)
//   for high occupancy across all 70 SMs.
// - When `m > CAP` (e.g., unit tests passing m=9..16 with STRIDE=16), outer-loops in CAP-sized
//   chunks while staying 100% register-resident (zero stack spills).
#define MOE_TILE 16
#define MOE_CHUNK 8

static int sm_count_cur_dev() {
    static int counts[8] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8) {
        if (counts[dev] == 0) {
            int sm = 64;
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
            counts[dev] = sm > 0 ? sm : 64;
        }
        return counts[dev];
    }
    return 64;
}

template <int CAP, int STRIDE>
__global__ void __launch_bounds__(256)
k_moe_nvfp4_gate_up_grouped(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                            const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                            float * __restrict__ act, int k, int n, float limit) {
    // Pre-paired __half2 shared memory: halves SMEM (24 KB at CAP=8 vs 48 KB)
    // and pairs (x[s*16+p], x[s*16+p+8]) directly matching `cvt.rn.f16x2.e2m1x2`
    // output for zero-shuffle `uint4` loads and 2x-throughput `__hfma2` MACs!
    extern __shared__ __half2 sx_h2[]; // [min(m, CAP)][k / 2]
    __half2 * sx = sx_h2;
    const int g = blockIdx.x;
    const int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sg = scales[(size_t) g * 4];
    const float su = scales[(size_t) g * 4 + 1];
    const int p0 = group_pair0[g];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int rows_per_split = (n + gridDim.y - 1) / gridDim.y;
    const int j_start = blockIdx.y * rows_per_split;
    const int j_end = min(n, j_start + rows_per_split);
    const size_t row_bytes = (size_t) (k / 64) * 36;
    const uint8_t * wg = blob;
    const uint8_t * wu = blob + (size_t) n * row_bytes;
    const int n_sb = k >> 4;
    const int k2 = k >> 1;

    for (int t0 = 0; t0 < m; t0 += CAP) {
        const int mc = min(CAP, m - t0);
        const int total_pairs = mc * k2;
        for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
            const int t = idx / k2;
            const int rem = idx - t * k2;
            const int s = rem >> 3;
            const int p = rem & 7;
            const int tok = group_tokens[g * STRIDE + t0 + t];
            const float * xt = x + (size_t) tok * k + (s << 4) + p;
            sx[idx] = __floats2half2_rn(xt[0], xt[8]);
        }
        __syncthreads();

        for (int j = j_start + warp; j < j_end; j += n_warps) {
            const uint8_t * rg = wg + (size_t) j * row_bytes;
            const uint8_t * ru = wu + (size_t) j * row_bytes;
            float gs[CAP], us[CAP];
            #pragma unroll
            for (int t = 0; t < CAP; ++t) { gs[t] = 0.f; us[t] = 0.f; }

            for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
                const int blk = sb_idx >> 2;
                const int sb = sb_idx & 3;
                const uint8_t * bg = rg + (size_t) blk * 36;
                const uint8_t * bu = ru + (size_t) blk * 36;
                const float dg = ue4m3_2x(bg[sb]);
                const float du = ue4m3_2x(bu[sb]);
                const uint32_t * cg = reinterpret_cast<const uint32_t *>(bg + 4 + sb * 8);
                const uint32_t * cu = reinterpret_cast<const uint32_t *>(bu + 4 + sb * 8);

                __half2 w0, w1, w2, w3;

                // Gate sub-block: cg[0] then cg[1] (reuses w0..w3, zero sub_h array -> STACK:0 for all CAP!)
                decode_e2m1x8_h2(cg[0], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q0 = *reinterpret_cast<const uint4 *>(sx + (t * n_sb + sb_idx) * 8);
                        const __half2 * xa = reinterpret_cast<const __half2 *>(&q0);
                        __half2 a = __hmul2(w0, xa[0]);
                        a = __hfma2(w1, xa[1], a);
                        a = __hfma2(w2, xa[2], a);
                        a = __hfma2(w3, xa[3], a);
                        const float2 f = __half22float2(a);
                        gs[t] = fmaf(f.x + f.y, dg, gs[t]);
                    }
                }
                decode_e2m1x8_h2(cg[1], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q1 = *reinterpret_cast<const uint4 *>(sx + (t * n_sb + sb_idx) * 8 + 4);
                        const __half2 * xb = reinterpret_cast<const __half2 *>(&q1);
                        __half2 a = __hmul2(w0, xb[0]);
                        a = __hfma2(w1, xb[1], a);
                        a = __hfma2(w2, xb[2], a);
                        a = __hfma2(w3, xb[3], a);
                        const float2 f = __half22float2(a);
                        gs[t] = fmaf(f.x + f.y, dg, gs[t]);
                    }
                }

                // Up sub-block: cu[0] then cu[1]
                decode_e2m1x8_h2(cu[0], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q0 = *reinterpret_cast<const uint4 *>(sx + (t * n_sb + sb_idx) * 8);
                        const __half2 * xa = reinterpret_cast<const __half2 *>(&q0);
                        __half2 a = __hmul2(w0, xa[0]);
                        a = __hfma2(w1, xa[1], a);
                        a = __hfma2(w2, xa[2], a);
                        a = __hfma2(w3, xa[3], a);
                        const float2 f = __half22float2(a);
                        us[t] = fmaf(f.x + f.y, du, us[t]);
                    }
                }
                decode_e2m1x8_h2(cu[1], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q1 = *reinterpret_cast<const uint4 *>(sx + (t * n_sb + sb_idx) * 8 + 4);
                        const __half2 * xb = reinterpret_cast<const __half2 *>(&q1);
                        __half2 a = __hmul2(w0, xb[0]);
                        a = __hfma2(w1, xb[1], a);
                        a = __hfma2(w2, xb[2], a);
                        a = __hfma2(w3, xb[3], a);
                        const float2 f = __half22float2(a);
                        us[t] = fmaf(f.x + f.y, du, us[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < CAP; ++t) {
                if (t < mc) {
                    float gv = warp_sum(gs[t]);
                    float uv = warp_sum(us[t]);
                    if (lane == 0) {
                        gv *= sg;
                        uv *= su;
                        if (limit > 0.f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
                        act[(size_t) (p0 + t0 + t) * n + j] = gv / (1.f + __expf(-gv)) * uv;
                    }
                }
            }
        }
        if (t0 + CAP < m) __syncthreads();
    }
}

template <int CAP, int STRIDE>
__global__ void __launch_bounds__(256)
k_moe_nvfp4_down_grouped(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                         const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                         const float * __restrict__ weights, float * __restrict__ out, int k, int n) {
    extern __shared__ __half2 sa_h2[]; // [min(m, CAP)][n / 2]
    __half2 * sa = sa_h2;
    const int g = blockIdx.x;
    const int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sd = scales[(size_t) g * 4 + 2];
    const int p0 = group_pair0[g];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int rows_per_split = (k + gridDim.y - 1) / gridDim.y;
    const int i_start = blockIdx.y * rows_per_split;
    const int i_end = min(k, i_start + rows_per_split);
    const size_t gu_row_bytes = (size_t) (k / 64) * 36;
    const size_t d_row_bytes = (size_t) (n / 64) * 36;
    const uint8_t * wd = blob + (size_t) 2 * n * gu_row_bytes;
    const int n_sb = n >> 4;
    const int n2 = n >> 1;

    for (int t0 = 0; t0 < m; t0 += CAP) {
        const int mc = min(CAP, m - t0);
        const int total_pairs = mc * n2;
        for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
            const int t = idx / n2;
            const int rem = idx - t * n2;
            const int s = rem >> 3;
            const int p = rem & 7;
            const float * at = act + (size_t) (p0 + t0 + t) * n + (s << 4) + p;
            sa[idx] = __floats2half2_rn(at[0], at[8]);
        }
        __syncthreads();

        for (int i = i_start + warp; i < i_end; i += n_warps) {
            const uint8_t * rd = wd + (size_t) i * d_row_bytes;
            float ds[CAP];
            #pragma unroll
            for (int t = 0; t < CAP; ++t) ds[t] = 0.f;

            for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
                const int blk = sb_idx >> 2;
                const int sb = sb_idx & 3;
                const uint8_t * bd = rd + (size_t) blk * 36;
                const float dd = ue4m3_2x(bd[sb]);
                const uint32_t * cd = reinterpret_cast<const uint32_t *>(bd + 4 + sb * 8);

                __half2 w0, w1, w2, w3;

                decode_e2m1x8_h2(cd[0], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q0 = *reinterpret_cast<const uint4 *>(sa + (t * n_sb + sb_idx) * 8);
                        const __half2 * aa = reinterpret_cast<const __half2 *>(&q0);
                        __half2 a = __hmul2(w0, aa[0]);
                        a = __hfma2(w1, aa[1], a);
                        a = __hfma2(w2, aa[2], a);
                        a = __hfma2(w3, aa[3], a);
                        const float2 f = __half22float2(a);
                        ds[t] = fmaf(f.x + f.y, dd, ds[t]);
                    }
                }
                decode_e2m1x8_h2(cd[1], w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) {
                    if (t < mc) {
                        const uint4 q1 = *reinterpret_cast<const uint4 *>(sa + (t * n_sb + sb_idx) * 8 + 4);
                        const __half2 * ab = reinterpret_cast<const __half2 *>(&q1);
                        __half2 a = __hmul2(w0, ab[0]);
                        a = __hfma2(w1, ab[1], a);
                        a = __hfma2(w2, ab[2], a);
                        a = __hfma2(w3, ab[3], a);
                        const float2 f = __half22float2(a);
                        ds[t] = fmaf(f.x + f.y, dd, ds[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < CAP; ++t) {
                if (t < mc) {
                    float dv = warp_sum(ds[t]);
                    if (lane == 0) {
                        int pair = p0 + t0 + t;
                        atomicAdd(out + (size_t) group_tokens[g * STRIDE + t0 + t] * k + i, dv * sd * weights[pair]);
                    }
                }
            }
        }
        if (t0 + CAP < m) __syncthreads();
    }
}

// Exact FP32 grouped NVFP4 MoE kernels (used by `MOE_TILE` / exact FP32 tests
// and `LK_MOE_FP32=1` diagnostic mode).
template <int CAP, int STRIDE>
__global__ void __launch_bounds__(256)
k_moe_nvfp4_gate_up_grouped_f32(const float * __restrict__ x, const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales,
                                const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                                float * __restrict__ act, int k, int n, float limit) {
    extern __shared__ float sx_f32[];
    float * sx = sx_f32;
    const int g = blockIdx.x;
    const int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sg = scales[(size_t) g * 4];
    const float su = scales[(size_t) g * 4 + 1];
    const int p0 = group_pair0[g];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int rows_per_split = (n + gridDim.y - 1) / gridDim.y;
    const int j_start = blockIdx.y * rows_per_split;
    const int j_end = min(n, j_start + rows_per_split);
    const size_t row_bytes = (size_t) (k / 64) * 36;
    const uint8_t * wg = blob;
    const uint8_t * wu = blob + (size_t) n * row_bytes;
    const int n_sb = k / 16;

    for (int t0 = 0; t0 < m; t0 += CAP) {
        const int mc = min(CAP, m - t0);
        const int total_f4 = (mc * k) >> 2;
        const int k4 = k >> 2;
        for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
            int t = idx / k4;
            int c4 = idx - t * k4;
            int tok = group_tokens[g * STRIDE + t0 + t];
            reinterpret_cast<float4 *>(sx)[idx] = reinterpret_cast<const float4 *>(x + (size_t) tok * k)[c4];
        }
        __syncthreads();

        for (int j = j_start + warp; j < j_end; j += n_warps) {
            const uint8_t * rg = wg + (size_t) j * row_bytes;
            const uint8_t * ru = wu + (size_t) j * row_bytes;
            float gs[CAP], us[CAP];
            #pragma unroll
            for (int t = 0; t < CAP; ++t) { gs[t] = 0.f; us[t] = 0.f; }
            for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
                const int blk = sb_idx >> 2;
                const int sb = sb_idx & 3;
                const uint8_t * bg = rg + (size_t) blk * 36;
                const uint8_t * bu = ru + (size_t) blk * 36;
                const float dg = ue4m3_2x(bg[sb]);
                const float du = ue4m3_2x(bu[sb]);
                const uint32_t * cg = reinterpret_cast<const uint32_t *>(bg + 4 + sb * 8);
                const uint32_t * cu = reinterpret_cast<const uint32_t *>(bu + 4 + sb * 8);
                const int xoff = sb_idx * 16;
                float2 f0, f1, f2, f3;
                float sub_acc[CAP];

                decode_e2m1x8_f2(cg[0], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * xb = sx + t * k + xoff;
                    float4 x0 = *reinterpret_cast<const float4 *>(xb);
                    float4 x2 = *reinterpret_cast<const float4 *>(xb + 8);
                    sub_acc[t] = fmaf(f0.x, x0.x, fmaf(f0.y, x2.x, fmaf(f1.x, x0.y, fmaf(f1.y, x2.y,
                                 fmaf(f2.x, x0.z, fmaf(f2.y, x2.z, fmaf(f3.x, x0.w, f3.y * x2.w)))))));
                }
                decode_e2m1x8_f2(cg[1], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * xb = sx + t * k + xoff;
                    float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
                    float4 x3 = *reinterpret_cast<const float4 *>(xb + 12);
                    float s = fmaf(f0.x, x1.x, fmaf(f0.y, x3.x, fmaf(f1.x, x1.y, fmaf(f1.y, x3.y,
                              fmaf(f2.x, x1.z, fmaf(f2.y, x3.z, fmaf(f3.x, x1.w, fmaf(f3.y, x3.w, sub_acc[t]))))))));
                    gs[t] = fmaf(s, dg, gs[t]);
                }
                decode_e2m1x8_f2(cu[0], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * xb = sx + t * k + xoff;
                    float4 x0 = *reinterpret_cast<const float4 *>(xb);
                    float4 x2 = *reinterpret_cast<const float4 *>(xb + 8);
                    sub_acc[t] = fmaf(f0.x, x0.x, fmaf(f0.y, x2.x, fmaf(f1.x, x0.y, fmaf(f1.y, x2.y,
                                 fmaf(f2.x, x0.z, fmaf(f2.y, x2.z, fmaf(f3.x, x0.w, f3.y * x2.w)))))));
                }
                decode_e2m1x8_f2(cu[1], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * xb = sx + t * k + xoff;
                    float4 x1 = *reinterpret_cast<const float4 *>(xb + 4);
                    float4 x3 = *reinterpret_cast<const float4 *>(xb + 12);
                    float s = fmaf(f0.x, x1.x, fmaf(f0.y, x3.x, fmaf(f1.x, x1.y, fmaf(f1.y, x3.y,
                              fmaf(f2.x, x1.z, fmaf(f2.y, x3.z, fmaf(f3.x, x1.w, fmaf(f3.y, x3.w, sub_acc[t]))))))));
                    us[t] = fmaf(s, du, us[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < CAP; ++t) if (t < mc) {
                float gv = warp_sum(gs[t]);
                float uv = warp_sum(us[t]);
                if (lane == 0) {
                    gv *= sg; uv *= su;
                    if (limit > 0.f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
                    act[(size_t) (p0 + t0 + t) * n + j] = gv / (1.f + __expf(-gv)) * uv;
                }
            }
        }
        if (t0 + CAP < m) __syncthreads();
    }
}

template <int CAP, int STRIDE>
__global__ void __launch_bounds__(256)
k_moe_nvfp4_down_grouped_f32(const uint8_t * const * __restrict__ blobs, const float * __restrict__ scales, const float * __restrict__ act,
                             const int * __restrict__ group_tokens, const int * __restrict__ group_m, const int * __restrict__ group_pair0,
                             const float * __restrict__ weights, float * __restrict__ out, int k, int n) {
    extern __shared__ float sa_f32[];
    float * sa = sa_f32;
    const int g = blockIdx.x;
    const int m = group_m[g];
    const uint8_t * blob = blobs[g];
    const float sd = scales[(size_t) g * 4 + 2];
    const int p0 = group_pair0[g];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int rows_per_split = (k + gridDim.y - 1) / gridDim.y;
    const int i_start = blockIdx.y * rows_per_split;
    const int i_end = min(k, i_start + rows_per_split);
    const size_t gu_row_bytes = (size_t) (k / 64) * 36;
    const size_t d_row_bytes = (size_t) (n / 64) * 36;
    const uint8_t * wd = blob + (size_t) 2 * n * gu_row_bytes;
    const int n_sb = n / 16;

    for (int t0 = 0; t0 < m; t0 += CAP) {
        const int mc = min(CAP, m - t0);
        const int total_f4 = (mc * n) >> 2;
        const int n4 = n >> 2;
        for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
            int t = idx / n4;
            int c4 = idx - t * n4;
            reinterpret_cast<float4 *>(sa)[idx] = reinterpret_cast<const float4 *>(act + (size_t) (p0 + t0 + t) * n)[c4];
        }
        __syncthreads();

        for (int i = i_start + warp; i < i_end; i += n_warps) {
            const uint8_t * rd = wd + (size_t) i * d_row_bytes;
            float ds[CAP];
            #pragma unroll
            for (int t = 0; t < CAP; ++t) ds[t] = 0.f;
            for (int sb_idx = lane; sb_idx < n_sb; sb_idx += 32) {
                const int blk = sb_idx >> 2;
                const int sb = sb_idx & 3;
                const uint8_t * bd = rd + (size_t) blk * 36;
                const float dd = ue4m3_2x(bd[sb]);
                const uint32_t * cd = reinterpret_cast<const uint32_t *>(bd + 4 + sb * 8);
                const int aoff = sb_idx * 16;
                float2 f0, f1, f2, f3;
                float sub_acc[CAP];

                decode_e2m1x8_f2(cd[0], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * ab = sa + t * n + aoff;
                    float4 a0 = *reinterpret_cast<const float4 *>(ab);
                    float4 a2 = *reinterpret_cast<const float4 *>(ab + 8);
                    sub_acc[t] = fmaf(f0.x, a0.x, fmaf(f0.y, a2.x, fmaf(f1.x, a0.y, fmaf(f1.y, a2.y,
                                 fmaf(f2.x, a0.z, fmaf(f2.y, a2.z, fmaf(f3.x, a0.w, f3.y * a2.w)))))));
                }
                decode_e2m1x8_f2(cd[1], f0, f1, f2, f3);
                #pragma unroll
                for (int t = 0; t < CAP; ++t) if (t < mc) {
                    const float * ab = sa + t * n + aoff;
                    float4 a1 = *reinterpret_cast<const float4 *>(ab + 4);
                    float4 a3 = *reinterpret_cast<const float4 *>(ab + 12);
                    float s = fmaf(f0.x, a1.x, fmaf(f0.y, a3.x, fmaf(f1.x, a1.y, fmaf(f1.y, a3.y,
                              fmaf(f2.x, a1.z, fmaf(f2.y, a3.z, fmaf(f3.x, a1.w, fmaf(f3.y, a3.w, sub_acc[t]))))))));
                    ds[t] = fmaf(s, dd, ds[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < CAP; ++t) if (t < mc) {
                float dv = warp_sum(ds[t]);
                if (lane == 0) {
                    int pair = p0 + t0 + t;
                    atomicAdd(out + (size_t) group_tokens[g * STRIDE + t0 + t] * k + i, dv * sd * weights[pair]);
                }
            }
        }
        if (t0 + CAP < m) __syncthreads();
    }
}

static bool moe_force_fp32() {
    static int v = -1;
    if (v < 0) v = std::getenv("LK_MOE_FP32") != nullptr ? 1 : 0;
    return v != 0;
}

static int ensure_tiled_smem_attr_cur_dev() {
    static uint32_t mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 32 && (mask & (1u << dev))) return 0;
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    int want = optin > 0 && optin < 96 * 1024 ? optin : 96 * 1024;
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<8, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<8, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaGetLastError();
    if (dev >= 0 && dev < 32) mask |= (1u << dev);
    return 0;
}

template <int STRIDE>
static int launch_moe_nvfp4_gate_up_grouped_on(cudaStream_t stream, const float * x, const uint8_t * const * blobs, const float * scales,
                                               const int * group_tokens, const int * group_m, const int * group_pair0,
                                               float * act, int n_groups, int max_m, int k, int n, float limit) {
    if (n_groups <= 0) return 0;
    // Use fast __half2 F2FP __hfma2 on production `MOE_CHUNK` (GPU0/GPU1 Hy4-flash,
    // 2.5-3.8x faster at m=4..8, 10-bit FP16 > BF16 training precision, 0.000e0 GPU0==GPU1);
    // keep exact FP32 on `MOE_TILE` (legacy tiled API / exact FP32 tests) or `LK_MOE_FP32=1`.
    const bool use_h2 = (STRIDE == MOE_CHUNK) && !moe_force_fp32();
    int target_blocks = sm_count_cur_dev() * (use_h2 ? 4 : 2);
    int max_splits = min(48, max(1, (n + 31) / 32));
    int row_splits = n_groups < target_blocks ? min(max_splits, max(1, (target_blocks + n_groups - 1) / n_groups)) : 1;
    dim3 grid(n_groups, row_splits);
    int cap_m = max(1, min(8, max_m));
    if (use_h2) {
        size_t smem = (size_t) cap_m * k * sizeof(__half);
        if (smem > 48 * 1024) ensure_tiled_smem_attr_cur_dev();
        if (max_m <= 1) {
            k_moe_nvfp4_gate_up_grouped<1, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else if (max_m <= 2) {
            k_moe_nvfp4_gate_up_grouped<2, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else if (max_m <= 4) {
            k_moe_nvfp4_gate_up_grouped<4, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else {
            k_moe_nvfp4_gate_up_grouped<8, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        }
    } else {
        size_t smem = (size_t) cap_m * k * sizeof(float);
        if (smem > 48 * 1024) ensure_tiled_smem_attr_cur_dev();
        if (max_m <= 1) {
            k_moe_nvfp4_gate_up_grouped_f32<1, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else if (max_m <= 2) {
            k_moe_nvfp4_gate_up_grouped_f32<2, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else if (max_m <= 4) {
            k_moe_nvfp4_gate_up_grouped_f32<4, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        } else {
            k_moe_nvfp4_gate_up_grouped_f32<8, STRIDE><<<grid, 256, smem, stream>>>(x, blobs, scales, group_tokens, group_m, group_pair0, act, k, n, limit);
        }
    }
    CHECK(cudaGetLastError());
    return 0;
}

template <int STRIDE>
static int launch_moe_nvfp4_down_grouped_on(cudaStream_t stream, const uint8_t * const * blobs, const float * scales, const float * act,
                                            const int * group_tokens, const int * group_m, const int * group_pair0,
                                            const float * weights, float * out, int n_groups, int max_m, int k, int n) {
    if (n_groups <= 0) return 0;
    const bool use_h2 = (STRIDE == MOE_CHUNK) && !moe_force_fp32();
    int target_blocks = sm_count_cur_dev() * (use_h2 ? 4 : 2);
    int max_splits = min(48, max(1, (k + 31) / 32));
    int row_splits = n_groups < target_blocks ? min(max_splits, max(1, (target_blocks + n_groups - 1) / n_groups)) : 1;
    dim3 grid(n_groups, row_splits);
    int cap_m = max(1, min(8, max_m));
    if (use_h2) {
        size_t smem = (size_t) cap_m * n * sizeof(__half);
        if (smem > 48 * 1024) ensure_tiled_smem_attr_cur_dev();
        if (max_m <= 1) {
            k_moe_nvfp4_down_grouped<1, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else if (max_m <= 2) {
            k_moe_nvfp4_down_grouped<2, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else if (max_m <= 4) {
            k_moe_nvfp4_down_grouped<4, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else {
            k_moe_nvfp4_down_grouped<8, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        }
    } else {
        size_t smem = (size_t) cap_m * n * sizeof(float);
        if (smem > 48 * 1024) ensure_tiled_smem_attr_cur_dev();
        if (max_m <= 1) {
            k_moe_nvfp4_down_grouped_f32<1, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else if (max_m <= 2) {
            k_moe_nvfp4_down_grouped_f32<2, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else if (max_m <= 4) {
            k_moe_nvfp4_down_grouped_f32<4, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        } else {
            k_moe_nvfp4_down_grouped_f32<8, STRIDE><<<grid, 256, smem, stream>>>(blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, k, n);
        }
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_nvfp4_gate_up_tiled(const float * x, const uint8_t * const * blobs, const float * scales, const int * group_tokens, const int * group_m,
                                          const int * group_pair0, float * act, int n_groups, int k, int n, float limit) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_gate_up_tiled");
    return launch_moe_nvfp4_gate_up_grouped_on<MOE_TILE>(g_stream, x, blobs, scales, group_tokens, group_m, group_pair0, act, n_groups, MOE_TILE, k, n, limit);
}

extern "C" int lk_moe_nvfp4_down_tiled(const uint8_t * const * blobs, const float * scales, const float * act, const int * group_tokens, const int * group_m,
                                       const int * group_pair0, const float * weights, float * out, int n_groups, int k, int n) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_down_tiled");
    return launch_moe_nvfp4_down_grouped_on<MOE_TILE>(g_stream, blobs, scales, act, group_tokens, group_m, group_pair0, weights, out, n_groups, MOE_TILE, k, n);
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

// Fused Hy4 hyper-connection pre-mixer (single-pass over x with split-K parallelism):
// Pass 1: grid(n_tokens, HC_SPLIT), 256 threads.
//   Reads x[t] ONCE per split, accumulating all 2*hc dot products and sum-of-squares
//   simultaneously in registers.
// Pass 2: sums HC_SPLIT partials, computes pre/post gates and mixes streams,
//   optionally fusing the subsequent RMSNorm (`norm_w != nullptr`) in one pass!
static constexpr int HC_SPLIT = 16;

__global__ void k_hy4_hc_dots_f32_sp4(const float * __restrict__ x, const float * __restrict__ w_fn,
                                      int cols, float * __restrict__ partials) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float * xr = x + (size_t) t * cols;
    const int cols4 = cols / 4;
    const int c0 = (cols4 * s) / HC_SPLIT;
    const int c1 = (cols4 * (s + 1)) / HC_SPLIT;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    const float4 * w4 = reinterpret_cast<const float4 *>(w_fn);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float ss = 0.f;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f, d4 = 0.f, d5 = 0.f, d6 = 0.f, d7 = 0.f;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 vx = x4[i];
        ss = fmaf(vx.w, vx.w, fmaf(vx.z, vx.z, fmaf(vx.y, vx.y, fmaf(vx.x, vx.x, ss))));
        #define HC_DOT_Y(Y, ACC) do { \
            const float4 vw = w4[(size_t) (Y) * cols4 + i]; \
            (ACC) = fmaf(vx.w, vw.w, fmaf(vx.z, vw.z, fmaf(vx.y, vw.y, fmaf(vx.x, vw.x, (ACC))))); \
        } while (0)
        HC_DOT_Y(0, d0); HC_DOT_Y(1, d1); HC_DOT_Y(2, d2); HC_DOT_Y(3, d3);
        HC_DOT_Y(4, d4); HC_DOT_Y(5, d5); HC_DOT_Y(6, d6); HC_DOT_Y(7, d7);
        #undef HC_DOT_Y
    }
    if (s == HC_SPLIT - 1) {
        for (int i = cols4 * 4 + threadIdx.x; i < cols; i += blockDim.x) {
            const float v = xr[i];
            ss = fmaf(v, v, ss);
            d0 = fmaf(v, w_fn[(size_t) 0 * cols + i], d0);
            d1 = fmaf(v, w_fn[(size_t) 1 * cols + i], d1);
            d2 = fmaf(v, w_fn[(size_t) 2 * cols + i], d2);
            d3 = fmaf(v, w_fn[(size_t) 3 * cols + i], d3);
            d4 = fmaf(v, w_fn[(size_t) 4 * cols + i], d4);
            d5 = fmaf(v, w_fn[(size_t) 5 * cols + i], d5);
            d6 = fmaf(v, w_fn[(size_t) 6 * cols + i], d6);
            d7 = fmaf(v, w_fn[(size_t) 7 * cols + i], d7);
        }
    }
    __shared__ float sm[9][8];
    d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
    d4 = warp_sum(d4); d5 = warp_sum(d5); d6 = warp_sum(d6); d7 = warp_sum(d7);
    ss = warp_sum(ss);
    if (lane == 0) {
        sm[0][warp] = d0; sm[1][warp] = d1; sm[2][warp] = d2; sm[3][warp] = d3;
        sm[4][warp] = d4; sm[5][warp] = d5; sm[6][warp] = d6; sm[7][warp] = d7;
        sm[8][warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x < 9) {
        int y = threadIdx.x;
        float tot = sm[y][0] + sm[y][1] + sm[y][2] + sm[y][3]
                  + sm[y][4] + sm[y][5] + sm[y][6] + sm[y][7];
        partials[((size_t) t * HC_SPLIT + s) * 9 + y] = tot;
    }
}

__global__ void k_hy4_hc_dots_f32_sp(const float * __restrict__ x, const float * __restrict__ w_fn,
                                     int hc, int cols, float * __restrict__ partials) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int n_out = 2 * hc;
    const int stride = n_out + 1;
    const float * xr = x + (size_t) t * cols;
    const int cols4 = cols / 4;
    const int c0 = (cols4 * s) / HC_SPLIT;
    const int c1 = (cols4 * (s + 1)) / HC_SPLIT;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    const float4 * w4 = reinterpret_cast<const float4 *>(w_fn);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float acc[17];
    #pragma unroll
    for (int y = 0; y < 17; ++y) acc[y] = 0.f;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 vx = x4[i];
        acc[n_out] = fmaf(vx.w, vx.w, fmaf(vx.z, vx.z, fmaf(vx.y, vx.y, fmaf(vx.x, vx.x, acc[n_out]))));
        for (int y = 0; y < n_out; ++y) {
            const float4 vw = w4[(size_t) y * cols4 + i];
            acc[y] = fmaf(vx.w, vw.w, fmaf(vx.z, vw.z, fmaf(vx.y, vw.y, fmaf(vx.x, vw.x, acc[y]))));
        }
    }
    if (s == HC_SPLIT - 1) {
        for (int i = cols4 * 4 + threadIdx.x; i < cols; i += blockDim.x) {
            const float v = xr[i];
            acc[n_out] = fmaf(v, v, acc[n_out]);
            for (int y = 0; y < n_out; ++y) acc[y] = fmaf(v, w_fn[(size_t) y * cols + i], acc[y]);
        }
    }
    __shared__ float sm[17][8];
    for (int y = 0; y < stride; ++y) {
        float v = warp_sum(acc[y]);
        if (lane == 0) sm[y][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < stride) {
        int y = threadIdx.x;
        float tot = sm[y][0] + sm[y][1] + sm[y][2] + sm[y][3]
                  + sm[y][4] + sm[y][5] + sm[y][6] + sm[y][7];
        partials[((size_t) t * HC_SPLIT + s) * stride + y] = tot;
    }
}

// Pass 2 (no trailing norm): sum HC_SPLIT partials, emit pre/post gates & mixed streams.
__global__ void k_hy4_hc_combine(const float * __restrict__ x, const float * __restrict__ partials,
                                 const float * __restrict__ base_pre, const float * __restrict__ base_post,
                                 float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                 int hc, int n, float * __restrict__ cur, float * __restrict__ post) {
    __shared__ float s_sc[17];
    const int t = blockIdx.x;
    const int n_out = 2 * hc;
    const int stride = n_out + 1;
    if (threadIdx.x < stride) {
        int y = threadIdx.x;
        float tot = 0.f;
        const float * base = partials + (size_t) t * HC_SPLIT * stride + y;
        #pragma unroll
        for (int s = 0; s < HC_SPLIT; ++s) tot += base[s * stride];
        s_sc[y] = tot;
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_sc[n_out] / (float) (hc * n) + rms_eps);
    float pre_g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < hc) {
            float m_pre = s_sc[i] * inv_rms * s_pre + base_pre[i];
            pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
        }
    }
    if (blockIdx.y == 0 && threadIdx.x < hc) {
        int i = threadIdx.x;
        float m_post = s_sc[hc + i] * inv_rms * s_post + base_post[i];
        post[(size_t) t * hc + i] = magnitude / (1.f + expf(-m_post)) + hc_eps;
    }
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float * xr = x + (size_t) t * hc * n;
    float sum = 0.f;
    for (int i = 0; i < hc; ++i) {
        sum = fmaf(xr[(size_t) i * n + c], pre_g[i], sum);
    }
    cur[(size_t) t * n + c] = sum;
}

// Pass 2 (fused trailing RMSNorm): grid(n_tokens), 256 threads, smem = n * sizeof(float).
// Eliminates the separate `attn_norm` / `ffn_norm` kernel launch and [T, n] DRAM round-trip!
__global__ void k_hy4_hc_combine_norm(const float * __restrict__ x, const float * __restrict__ partials,
                                      const float * __restrict__ base_pre, const float * __restrict__ base_post,
                                      const float * __restrict__ norm_w,
                                      float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                      int hc, int n, float * __restrict__ cur, float * __restrict__ post) {
    extern __shared__ float s_hc_cur[]; // [n]
    __shared__ float s_sc[17];
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_out = 2 * hc;
    const int stride = n_out + 1;
    if (tid < stride) {
        float tot = 0.f;
        const float * base = partials + (size_t) t * HC_SPLIT * stride + tid;
        #pragma unroll
        for (int s = 0; s < HC_SPLIT; ++s) tot += base[s * stride];
        s_sc[tid] = tot;
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_sc[n_out] / (float) (hc * n) + rms_eps);
    float pre_g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < hc) {
            float m_pre = s_sc[i] * inv_rms * s_pre + base_pre[i];
            pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
        }
    }
    if (tid < hc) {
        float m_post = s_sc[hc + tid] * inv_rms * s_post + base_post[tid];
        post[(size_t) t * hc + tid] = magnitude / (1.f + expf(-m_post)) + hc_eps;
    }

    const float * xr = x + (size_t) t * hc * n;
    float ss = 0.f;
    for (int c = tid; c < n; c += blockDim.x) {
        float sum = 0.f;
        for (int i = 0; i < hc; ++i) sum = fmaf(xr[(size_t) i * n + c], pre_g[i], sum);
        s_hc_cur[c] = sum;
        ss = fmaf(sum, sum, ss);
    }
    ss = warp_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / (float) n + rms_eps);
    }
    __syncthreads();
    const float inv_cur = s_red[0];
    float * dst = cur + (size_t) t * n;
    for (int c = tid; c < n; c += blockDim.x) {
        dst[c] = s_hc_cur[c] * inv_cur * norm_w[c];
    }
}

extern "C" int lk_hy4_hc_pre_f32(const float * x, const float * w_fn, const float * base_pre, const float * base_post,
                                 const float * norm_w,
                                 float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                 int n_tokens, int hc, int n, float * scratch, float * cur, float * post) {
    if (trace_enabled()) trace_pending("lk_hy4_hc_pre_f32");
    dim3 g1(n_tokens, HC_SPLIT);
    if (hc == 4) {
        k_hy4_hc_dots_f32_sp4<<<g1, 256, 0, g_stream>>>(x, w_fn, hc * n, scratch);
    } else {
        k_hy4_hc_dots_f32_sp<<<g1, 256, 0, g_stream>>>(x, w_fn, hc, hc * n, scratch);
    }
    CHECK(cudaGetLastError());
    int threads = 256;
    if (norm_w != nullptr && n <= 8192) {
        k_hy4_hc_combine_norm<<<n_tokens, threads, (size_t) n * sizeof(float), g_stream>>>(
            x, scratch, base_pre, base_post, norm_w, s_pre, s_post, magnitude, hc_eps, rms_eps, hc, n, cur, post);
    } else {
        dim3 g2(n_tokens, (n + threads - 1) / threads);
        k_hy4_hc_combine<<<g2, threads, 0, g_stream>>>(
            x, scratch, base_pre, base_post, s_pre, s_post, magnitude, hc_eps, rms_eps, hc, n, cur, post);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Fused Hy4 post-block kernel: out[t, g, c] = x[t, g, c] + rmsnorm(a[t] + b[t], norm_w, eps)[c] * post[t, g].
// Eliminates `add` + `rmsnorm` + `add_grouped_scale` round-trips across all 84 attention/FFN post-blocks!
__global__ void k_hy4_add_rmsnorm_hc_post(const float * __restrict__ a, const float * __restrict__ b,
                                          const float * __restrict__ norm_w, const float * __restrict__ x,
                                          const float * __restrict__ post, float * __restrict__ out,
                                          float eps, int hc, int n) {
    extern __shared__ float s_post_buf[]; // [n]
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float * ar = a + (size_t) t * n;
    const float * br = b ? (b + (size_t) t * n) : nullptr;
    float ss = 0.f;
    for (int c = tid; c < n; c += blockDim.x) {
        float v = br ? (ar[c] + br[c]) : ar[c];
        s_post_buf[c] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    float pw[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < hc) pw[g] = post[(size_t) t * hc + g];
    }
    const float * xr = x + (size_t) t * hc * n;
    float * orow = out + (size_t) t * hc * n;
    for (int c = tid; c < n; c += blockDim.x) {
        const float y = s_post_buf[c] * inv * norm_w[c];
        for (int g = 0; g < hc; ++g) {
            orow[(size_t) g * n + c] = fmaf(y, pw[g], xr[(size_t) g * n + c]);
        }
    }
}

extern "C" int lk_hy4_add_rmsnorm_hc_post(const float * a, const float * b, const float * norm_w,
                                          const float * x, const float * post, float * out,
                                          float eps, int n_tokens, int hc, int n) {
    if (trace_enabled()) trace_pending("lk_hy4_add_rmsnorm_hc_post");
    if (hc <= 0 || hc > 8 || n <= 0 || n > 8192) return -1;
    k_hy4_add_rmsnorm_hc_post<<<n_tokens, 256, (size_t) n * sizeof(float), g_stream>>>(
        a, b, norm_w, x, post, out, eps, hc, n);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// GPU0 L2 Cache Read-Ahead (`cp.async.bulk.prefetch.L2.global` on sm_90+)
// ================================================================
// Prefetches up to 16 MiB of upcoming layer attention / lm_head weights into
// GPU0's 48 MiB L2 in a single ~24 us non-blocking launch on a low-priority
// stream right after GPU0 finishes its local experts (zero PCIe traffic).
static cudaStream_t g_prefetch_stream = nullptr;
static cudaEvent_t g_prefetch_ev = nullptr;
static size_t g_l2_budget = 0;
static int g_l2_init = 0;

static bool init_l2_prefetch() {
    if (g_l2_init) return g_l2_init > 0;
    if (getenv("LK_NO_L2_PREFETCH") != nullptr) {
        g_l2_init = -1;
        return false;
    }
    int l2_bytes = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2_bytes < (8 << 20)) {
        g_l2_init = -1;
        return false;
    }
    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (cudaStreamCreateWithPriority(&g_prefetch_stream, cudaStreamNonBlocking, least_prio) != cudaSuccess) {
        g_l2_init = -1;
        return false;
    }
    if (cudaEventCreateWithFlags(&g_prefetch_ev, cudaEventDisableTiming) != cudaSuccess) {
        g_l2_init = -1;
        return false;
    }
    // Cap to 1/3 of L2 (~16 MiB on 48 MiB L2 -> ~24 us at 672 GB/s, finishes well inside CPU MoE gap)
    g_l2_budget = (size_t) l2_bytes / 3ULL;
    g_l2_init = 1;
    return true;
}

__global__ void k_l2_prefetch_bulk(const uint8_t * p0, size_t s0,
                                   const uint8_t * p1, size_t s1,
                                   const uint8_t * p2, size_t s2,
                                   const uint8_t * p3, size_t s3) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t stripe = 128ULL << 10; // 4 warps x 32 KiB
    const size_t stride = (size_t) gridDim.x * stripe;
    const uint8_t * ptrs[4] = {p0, p1, p2, p3};
    const size_t sizes[4] = {s0, s1, s2, s3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t * ptr = ptrs[k];
        const size_t bytes = sizes[k];
        if (!ptr || bytes == 0) continue;
        for (size_t base = (size_t) blockIdx.x * stripe; base < bytes; base += stride) {
#if __CUDA_ARCH__ >= 900
            if (lane == 0) {
                const size_t off = base + (size_t) warp * 32768ULL;
                if (off < bytes) {
                    size_t rem = bytes - off;
                    uint32_t sz = (uint32_t) ((rem > 32768ULL ? 32768ULL : rem) & ~15ULL);
                    if (sz > 0) {
                        const void * addr = (const void *) (ptr + off);
                        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(addr), "r"(sz) : "memory");
                    }
                }
            }
#else
            uint32_t sink = 0;
            const size_t end = base + stripe < bytes ? base + stripe : bytes;
            for (size_t p = base + (size_t) threadIdx.x * 128ULL; p + 4 <= end; p += (size_t) blockDim.x * 128ULL) {
                sink ^= __ldcg(reinterpret_cast<const uint32_t *>(ptr + p));
            }
            if (sink == 0xdeadbeefu && bytes == 0xdeadbeefULL) __trap();
#endif
        }
    }
}

extern "C" int lk_l2_prefetch_begin(const void * const * ptrs, const size_t * sizes, int count) {
    if (count <= 0 || !init_l2_prefetch()) return 0;
    work_stream();
    if (cudaEventRecord(g_prefetch_ev, g_stream) != cudaSuccess) return 0;
    if (cudaStreamWaitEvent(g_prefetch_stream, g_prefetch_ev, 0) != cudaSuccess) return 0;
    const uint8_t * vp[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t vs[4] = {0, 0, 0, 0};
    int out_n = 0;
    size_t rem_budget = g_l2_budget;
    for (int i = 0; i < count && out_n < 4 && rem_budget >= 4096; ++i) {
        const uint8_t * p = (const uint8_t *) ptrs[i];
        size_t sz = sizes[i];
        if (!p || sz < 4096) continue;
        uintptr_t mis = (uintptr_t) p & 15ULL;
        if (mis) {
            size_t pad = 16ULL - mis;
            if (sz <= pad) continue;
            p += pad;
            sz -= pad;
        }
        if (sz > rem_budget) sz = rem_budget;
        sz &= ~15ULL;
        if (sz < 4096) continue;
        vp[out_n] = p;
        vs[out_n] = sz;
        rem_budget -= sz;
        ++out_n;
    }
    if (out_n > 0) {
        k_l2_prefetch_bulk<<<32, 128, 0, g_prefetch_stream>>>(vp[0], vs[0], vp[1], vs[1], vp[2], vs[2], vp[3], vs[3]);
    }
    return 0;
}

extern "C" void lk_l2_prefetch_stop() {}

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
// from Q8_0 with zero F32 dequantization scratch, templated on tile width so
// accumulators stay in registers and smem scales tightly to actual `n_tokens`.
template <int TILE_M>
__global__ void k_mla_absorb_q8(const float * __restrict__ q, const uint8_t * __restrict__ wkb, float * __restrict__ out,
                                int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    extern __shared__ float sq[]; // [TILE_M][nope]
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * TILE_M;
    const int mt = min(TILE_M, n_tokens - t0);
    const int key_mla = nope + rope;
    const int row_len = kv_lora + rope;
    for (int i = threadIdx.x; i < mt * nope; i += blockDim.x) {
        const int ti = i / nope;
        const int d = i - ti * nope;
        sq[i] = q[((size_t) (t0 + ti) * n_heads + h) * key_mla + d];
    }
    if (blockIdx.z == 0) {
        for (int i = threadIdx.x; i < mt * rope; i += blockDim.x) {
            const int ti = i / rope;
            const int d = i - ti * rope;
            out[((size_t) (t0 + ti) * n_heads + h) * row_len + kv_lora + d] =
                q[((size_t) (t0 + ti) * n_heads + h) * key_mla + nope + d];
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.z * (blockDim.x >> 5) + warp;
    if (r >= kv_lora) return;
    const int nb = nope / 32;
    const uint8_t * wr = wkb + ((size_t) h * kv_lora + r) * nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;
    float acc[TILE_M];
    #pragma unroll
    for (int ti = 0; ti < TILE_M; ++ti) acc[ti] = 0.f;
    for (int c = 0; c < nope; c += 128) {
        if (c + e0 < nope) {
            const size_t bi = (size_t) ((c >> 5) + blk) * 34;
            const uint qword = unaligned_uint4(wr + bi + 2 + off);
            const int8_t * qq = reinterpret_cast<const int8_t *>(&qword);
            const float d = load_f16_scale(wr + bi);
            const float w0 = (float) qq[0] * d, w1 = (float) qq[1] * d, w2 = (float) qq[2] * d, w3 = (float) qq[3] * d;
            #pragma unroll
            for (int ti = 0; ti < TILE_M; ++ti) {
                if (ti < mt) {
                    const float4 xv = *reinterpret_cast<const float4 *>(sq + ti * nope + c + e0);
                    acc[ti] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, acc[ti]))));
                }
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < TILE_M; ++ti) {
        if (ti < mt) {
            float s = warp_sum(acc[ti]);
            if (lane == 0) out[((size_t) (t0 + ti) * n_heads + h) * row_len + r] = s;
        }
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
    const int warps = 8;
    const int gz = (kv_lora + warps - 1) / warps;
    if (n_tokens == 1) {
        k_mla_absorb_q8<1><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) nope * sizeof(float), g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    } else if (n_tokens <= 4) {
        k_mla_absorb_q8<4><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) n_tokens * nope * sizeof(float), g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    } else if (n_tokens <= 8) {
        k_mla_absorb_q8<8><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) n_tokens * nope * sizeof(float), g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    } else {
        dim3 grid(n_heads, (n_tokens + 15) / 16, gz);
        k_mla_absorb_q8<16><<<grid, 32 * warps, (size_t) 16 * nope * sizeof(float), g_stream>>>(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Direct Q8_0 MLA value up-projection: reads wv_b [n_heads * value_mla, kv_lora]
// directly from Q8_0 with zero F32 dequantization scratch, templated on tile width.
template <int TILE_M>
__global__ void k_mla_vproj_q8(const float * __restrict__ a, const uint8_t * __restrict__ wvb, float * __restrict__ out,
                               int n_tokens, int n_heads, int value_mla, int kv_lora) {
    extern __shared__ float sa[]; // [TILE_M][kv_lora]
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * TILE_M;
    const int mt = min(TILE_M, n_tokens - t0);
    for (int i = threadIdx.x; i < mt * kv_lora; i += blockDim.x) {
        const int ti = i / kv_lora;
        const int d = i - ti * kv_lora;
        sa[i] = a[((size_t) (t0 + ti) * n_heads + h) * kv_lora + d];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.z * (blockDim.x >> 5) + warp;
    if (r >= value_mla) return;
    const int nb = kv_lora / 32;
    const uint8_t * wr = wvb + ((size_t) h * value_mla + r) * nb * 34;
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;
    float acc[TILE_M];
    #pragma unroll
    for (int ti = 0; ti < TILE_M; ++ti) acc[ti] = 0.f;
    for (int c = 0; c < kv_lora; c += 128) {
        if (c + e0 < kv_lora) {
            const size_t bi = (size_t) ((c >> 5) + blk) * 34;
            const uint qword = unaligned_uint4(wr + bi + 2 + off);
            const int8_t * qq = reinterpret_cast<const int8_t *>(&qword);
            const float d = load_f16_scale(wr + bi);
            const float w0 = (float) qq[0] * d, w1 = (float) qq[1] * d, w2 = (float) qq[2] * d, w3 = (float) qq[3] * d;
            #pragma unroll
            for (int ti = 0; ti < TILE_M; ++ti) {
                if (ti < mt) {
                    const float4 xv = *reinterpret_cast<const float4 *>(sa + ti * kv_lora + c + e0);
                    acc[ti] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, acc[ti]))));
                }
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < TILE_M; ++ti) {
        if (ti < mt) {
            float s = warp_sum(acc[ti]);
            if (lane == 0) out[((size_t) (t0 + ti) * n_heads + h) * value_mla + r] = s;
        }
    }
}

extern "C" int lk_mla_vproj_q8(const float * a, const uint8_t * wvb, float * out,
                               int n_tokens, int n_heads, int value_mla, int kv_lora) {
    if (trace_enabled()) trace_pending("lk_mla_vproj_q8");
    if (n_tokens >= 16 && (kv_lora % 32) == 0) {
        if (mla_vproj_q8_tc(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) return 0;
    }
    const int warps = 8;
    const int gz = (value_mla + warps - 1) / warps;
    if (n_tokens == 1) {
        k_mla_vproj_q8<1><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) kv_lora * sizeof(float), g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    } else if (n_tokens <= 4) {
        k_mla_vproj_q8<4><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) n_tokens * kv_lora * sizeof(float), g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    } else if (n_tokens <= 8) {
        k_mla_vproj_q8<8><<<dim3(n_heads, 1, gz), 32 * warps, (size_t) n_tokens * kv_lora * sizeof(float), g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    } else {
        dim3 grid(n_heads, (n_tokens + 15) / 16, gz);
        k_mla_vproj_q8<16><<<grid, 32 * warps, (size_t) 16 * kv_lora * sizeof(float), g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
    }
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
static cudaEvent_t g_route_ev = nullptr;

extern "C" int lk_cuda_memcpy_d2h_stream(void * dst, const void * src, size_t bytes) {
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream));
    CHECK(cudaStreamSynchronize(g_stream));
    return 0;
}

extern "C" int lk_cuda_d2h_async(void * dst_pinned, const void * src_dev, size_t bytes) {
    work_stream();
    CHECK(cudaMemcpyAsync(dst_pinned, src_dev, bytes, cudaMemcpyDeviceToHost, g_stream));
    return 0;
}

extern "C" int lk_cuda_h2d_async(void * dst_dev, const void * src_pinned, size_t bytes) {
    work_stream();
    CHECK(cudaMemcpyAsync(dst_dev, src_pinned, bytes, cudaMemcpyHostToDevice, g_stream));
    return 0;
}

extern "C" int lk_cuda_route_event_record(void) {
    work_stream();
    if (!g_route_ev) {
        CHECK(cudaEventCreateWithFlags(&g_route_ev, cudaEventDisableTiming));
    }
    CHECK(cudaEventRecord(g_route_ev, g_stream));
    return 0;
}

extern "C" int lk_cuda_route_event_sync(void) {
    if (!g_route_ev) return 0;
    CHECK(cudaEventSynchronize(g_route_ev));
    return 0;
}

// ================================================================
// Mapped pinned route doorbell & zero-bubble async CPU->GPU MoE join
// ================================================================

static volatile uint32_t * g_route_db_h = nullptr;
static uint32_t * g_route_db_d = nullptr;
static uint32_t g_route_db_seq = 0;

__global__ void k_doorbell_signal(volatile uint32_t * ptr, uint32_t val) {
    __threadfence_system();
    *ptr = val;
}

__global__ void k_wait_doorbell(volatile uint32_t * flag, uint32_t target) {
    while (true) {
        uint32_t v;
#if __CUDA_ARCH__ >= 700
        asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(v) : "l"(flag));
#else
        __threadfence_system();
        v = *flag;
#endif
        if (v >= target) break;
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

extern "C" int lk_cuda_route_doorbell_record(uint32_t * out_seq) {
    work_stream();
    if (!g_route_db_h) {
        void * hp = nullptr;
        CHECK(cudaHostAlloc(&hp, 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hp, 0, 64);
        void * dp = nullptr;
        CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        g_route_db_h = (volatile uint32_t *) hp;
        g_route_db_d = (uint32_t *) dp;
        g_route_db_seq = 0;
    }
    uint32_t seq = ++g_route_db_seq;
    k_doorbell_signal<<<1, 1, 0, g_stream>>>(g_route_db_d, seq);
    CHECK(cudaGetLastError());
    if (out_seq) *out_seq = seq;
    return 0;
}

extern "C" int lk_cuda_route_doorbell_wait(uint32_t target_seq) {
    if (!g_route_db_h || target_seq == 0) return 0;
    uint32_t spins = 0;
    while (__atomic_load_n((uint32_t *) g_route_db_h, __ATOMIC_ACQUIRE) < target_seq) {
        ++spins;
        if ((spins & 0x3fffu) == 0) {
            cudaError_t q = cudaStreamQuery(g_stream);
            if (q != cudaSuccess && q != cudaErrorNotReady) {
                snprintf(last_error, sizeof(last_error), "route_doorbell_wait: %s", cudaGetErrorString(q));
                return (int) q;
            }
            if (q == cudaSuccess) {
                // Stream already drained; re-check after fence.
                if (__atomic_load_n((uint32_t *) g_route_db_h, __ATOMIC_ACQUIRE) >= target_seq) break;
            }
        }
        if (spins < 400000u) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        } else {
            sched_yield();
        }
    }
    return 0;
}

struct CpuAsyncJoinState {
    static constexpr int SLOTS = 2;
    float * h_buf[SLOTS] = {};
    float * d_buf[SLOTS] = {};
    size_t cap_elems[SLOTS] = {};
    volatile uint32_t * h_flag[SLOTS] = {};
    uint32_t * d_flag[SLOTS] = {};
    cudaEvent_t h2d_done[SLOTS] = {};
    bool h2d_armed[SLOTS] = {};
    int cursor = 0;
    uint32_t seq = 0;
};
static CpuAsyncJoinState g_cpu_async;

extern "C" int lk_cuda_cpu_async_begin(size_t n_elems, float ** out_h_buf, uint32_t ** out_h_flag,
                                       uint32_t * out_seq, int * out_slot) {
    work_stream();
    int s = g_cpu_async.cursor;
    g_cpu_async.cursor = (s + 1) & 1;
    if (g_cpu_async.h2d_armed[s]) {
        CHECK(cudaEventSynchronize(g_cpu_async.h2d_done[s]));
        g_cpu_async.h2d_armed[s] = false;
    }
    if (!g_cpu_async.h_flag[s]) {
        void * hp = nullptr;
        CHECK(cudaHostAlloc(&hp, 64, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(hp, 0, 64);
        void * dp = nullptr;
        CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        g_cpu_async.h_flag[s] = (volatile uint32_t *) hp;
        g_cpu_async.d_flag[s] = (uint32_t *) dp;
    }
    if (!g_cpu_async.h2d_done[s]) {
        CHECK(cudaEventCreateWithFlags(&g_cpu_async.h2d_done[s], cudaEventDisableTiming));
    }
    if (n_elems > g_cpu_async.cap_elems[s]) {
        size_t cap = n_elems < (16 * 3072) ? (16 * 3072) : n_elems;
        if (g_cpu_async.h_buf[s]) cudaFreeHost(g_cpu_async.h_buf[s]);
        if (g_cpu_async.d_buf[s]) cudaFree(g_cpu_async.d_buf[s]);
        CHECK(cudaHostAlloc((void **) &g_cpu_async.h_buf[s], cap * sizeof(float), cudaHostAllocDefault));
        CHECK(cudaMalloc((void **) &g_cpu_async.d_buf[s], cap * sizeof(float)));
        g_cpu_async.cap_elems[s] = cap;
    }
    uint32_t seq = ++g_cpu_async.seq;
    *out_h_buf = g_cpu_async.h_buf[s];
    *out_h_flag = (uint32_t *) g_cpu_async.h_flag[s];
    *out_seq = seq;
    *out_slot = s;
    return 0;
}

__global__ void k_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int n);

extern "C" int lk_cuda_cpu_async_join(float * d_out, int slot, uint32_t target_seq, int n_elems) {
    if (slot < 0 || slot >= CpuAsyncJoinState::SLOTS || n_elems <= 0) return 1;
    work_stream();
    k_wait_doorbell<<<1, 1, 0, g_stream>>>(g_cpu_async.d_flag[slot], target_seq);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(g_cpu_async.d_buf[slot], g_cpu_async.h_buf[slot],
                          (size_t) n_elems * sizeof(float), cudaMemcpyHostToDevice, g_stream));
    CHECK(cudaEventRecord(g_cpu_async.h2d_done[slot], g_stream));
    g_cpu_async.h2d_armed[slot] = true;
    int t = 256;
    k_add_inplace<<<(n_elems + t - 1) / t, t, 0, g_stream>>>(d_out, g_cpu_async.d_buf[slot], n_elems);
    CHECK(cudaGetLastError());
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
    static const int N_SLOTS = 4;
    uint8_t * h_ring[N_SLOTS] = {};
    uint8_t * d_ring[N_SLOTS] = {};
    cudaEvent_t dma_ev[N_SLOTS] = {};
    cudaEvent_t done_ev[N_SLOTS] = {};
    bool dma_armed[N_SLOTS] = {};
    bool done_armed[N_SLOTS] = {};
    cudaEvent_t meta_ev[N_SLOTS] = {};
    bool meta_armed[N_SLOTS] = {};
    uint8_t * h_dec_meta[N_SLOTS] = {};
    size_t h_dec_meta_cap[N_SLOTS] = {};
    uint8_t * d_dec_meta[N_SLOTS] = {};
    size_t d_dec_meta_cap[N_SLOTS] = {};
    float * d_dec_act = nullptr;
    size_t d_dec_act_cap = 0;
    int cursor = 0;
    cudaStream_t dec_dma_stream = nullptr;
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

// Shared helper: pack grouped MoE metadata (chunked by MOE_CHUNK=8) into one
// contiguous pinned buffer for a single non-blocking async H2D copy.
struct GroupedMetaLayout {
    int n_groups;
    int max_m;
    size_t off_ptrs, off_sc, off_tok, off_gm, off_gp0, off_w, total_bytes;
};

static GroupedMetaLayout compute_grouped_layout(const int * host_exp_len, int n_experts, int n_pairs) {
    GroupedMetaLayout L = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int e = 0; e < n_experts; ++e) {
        int len = host_exp_len[e];
        if (len > L.max_m) L.max_m = len;
        L.n_groups += (len + MOE_CHUNK - 1) / MOE_CHUNK;
    }
    if (L.max_m > MOE_CHUNK) L.max_m = MOE_CHUNK;
    L.off_ptrs = 0;
    L.off_sc   = align16(L.off_ptrs + (size_t) L.n_groups * sizeof(void *));
    L.off_tok  = align16(L.off_sc   + (size_t) L.n_groups * 4 * sizeof(float));
    L.off_gm   = align16(L.off_tok  + (size_t) L.n_groups * MOE_CHUNK * sizeof(int));
    L.off_gp0  = align16(L.off_gm   + (size_t) L.n_groups * sizeof(int));
    L.off_w    = align16(L.off_gp0  + (size_t) L.n_groups * sizeof(int));
    L.total_bytes = align16(L.off_w + (size_t) n_pairs * sizeof(float));
    return L;
}

static void pack_grouped_meta(uint8_t * h_meta, const GroupedMetaLayout & L,
                              const void * const * host_blob_ptrs, const float * host_scales,
                              const int * host_exp_first, const int * host_exp_len, int n_experts,
                              const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    const void ** hp = (const void **) (h_meta + L.off_ptrs);
    float * hsc = (float *) (h_meta + L.off_sc);
    int * hgt = (int *) (h_meta + L.off_tok);
    int * hgm = (int *) (h_meta + L.off_gm);
    int * hgp0 = (int *) (h_meta + L.off_gp0);
    float * hw = (float *) (h_meta + L.off_w);
    memcpy(hw, host_pair_weights, (size_t) n_pairs * sizeof(float));
    int gi = 0;
    for (int e = 0; e < n_experts; ++e) {
        int first = host_exp_first[e];
        int len = host_exp_len[e];
        for (int c = 0; c < len; c += MOE_CHUNK) {
            int mc = (len - c < MOE_CHUNK) ? (len - c) : MOE_CHUNK;
            hp[gi] = host_blob_ptrs[e];
            memcpy(hsc + gi * 4, host_scales + e * 4, 4 * sizeof(float));
            hgm[gi] = mc;
            hgp0[gi] = first + c;
            for (int t = 0; t < MOE_CHUNK; ++t) {
                hgt[gi * MOE_CHUNK + t] = (t < mc) ? host_pair_tokens[first + c + t] : 0;
            }
            ++gi;
        }
    }
}

// GPU0 local grouped NVFP4 MoE: 4-slot pinned metadata ring + persistent device
// metadata & activation scratch -> ONE truly async H2D copy, zero pageable H2D
// syncs, zero k_gather_rows, identical Blackwell F2FP grouped kernel as GPU1!
struct LocalMoeState {
    static constexpr int SLOTS = 4;
    uint8_t * h_meta[SLOTS] = {};
    size_t h_meta_cap[SLOTS] = {};
    uint8_t * d_meta[SLOTS] = {};
    size_t d_meta_cap[SLOTS] = {};
    cudaEvent_t ev[SLOTS] = {};
    bool ev_armed[SLOTS] = {};
    float * d_act = nullptr;
    size_t d_act_cap = 0;
    int slot = 0;
};
static LocalMoeState g_local_moe;

extern "C" int lk_local_moe_nvfp4(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit,
                                  const void * const * host_blob_ptrs, const float * host_scales,
                                  const int * host_exp_first, const int * host_exp_len, int n_experts,
                                  const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (trace_enabled()) trace_pending("lk_local_moe_nvfp4");
    if (n_pairs <= 0 || n_experts <= 0) return 0;
    (void) m;
    work_stream();
    int cur = 0; cudaGetDevice(&cur);

    GroupedMetaLayout L = compute_grouped_layout(host_exp_len, n_experts, n_pairs);
    size_t act_bytes = (size_t) n_pairs * ffn * sizeof(float);
    if (!ensure_dev_buf_on(cur, (void **) &g_local_moe.d_act, &g_local_moe.d_act_cap, act_bytes)) return 1;

    int s = g_local_moe.slot;
    g_local_moe.slot = (s + 1) % LocalMoeState::SLOTS;
    if (g_local_moe.ev_armed[s]) {
        // Ensure prior layer's H2D from this ring slot has finished before overwriting.
        cudaEventSynchronize(g_local_moe.ev[s]);
        g_local_moe.ev_armed[s] = false;
    }
    if (!g_local_moe.ev[s]) {
        CHECK(cudaEventCreateWithFlags(&g_local_moe.ev[s], cudaEventDisableTiming));
    }
    if (!ensure_pinned_buf((void **) &g_local_moe.h_meta[s], &g_local_moe.h_meta_cap[s], L.total_bytes)) return 1;
    if (!ensure_dev_buf_on(cur, (void **) &g_local_moe.d_meta[s], &g_local_moe.d_meta_cap[s], L.total_bytes)) return 1;

    pack_grouped_meta(g_local_moe.h_meta[s], L, host_blob_ptrs, host_scales,
                      host_exp_first, host_exp_len, n_experts, host_pair_tokens, host_pair_weights, n_pairs);
    CHECK(cudaMemcpyAsync(g_local_moe.d_meta[s], g_local_moe.h_meta[s], L.total_bytes, cudaMemcpyHostToDevice, g_stream));
    CHECK(cudaEventRecord(g_local_moe.ev[s], g_stream));
    g_local_moe.ev_armed[s] = true;

    const uint8_t * const * d_ptrs = (const uint8_t * const *) (g_local_moe.d_meta[s] + L.off_ptrs);
    const float * d_sc = (const float *) (g_local_moe.d_meta[s] + L.off_sc);
    const int * d_gt = (const int *) (g_local_moe.d_meta[s] + L.off_tok);
    const int * d_gm = (const int *) (g_local_moe.d_meta[s] + L.off_gm);
    const int * d_gp0 = (const int *) (g_local_moe.d_meta[s] + L.off_gp0);
    const float * d_w = (const float *) (g_local_moe.d_meta[s] + L.off_w);

    int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
        g_stream, d_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, g_local_moe.d_act, L.n_groups, L.max_m, hidden, ffn, limit);
    if (rc == 0) {
        rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
            g_stream, d_ptrs, d_sc, g_local_moe.d_act, d_gt, d_gm, d_gp0, d_w, d_out, L.n_groups, L.max_m, hidden, ffn);
    }
    return rc;
}

static int peer_moe_launch_impl(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                int m, int hidden, int ffn, float limit,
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
    if (!ps.p2p_copy_ok) {
        if (!ensure_pinned_buf((void **) &ps.h_stage, &ps.h_stage_cap, x_bytes)) return 1;
    }

    GroupedMetaLayout L = compute_grouped_layout(host_exp_len, n_experts, n_pairs);
    if (!ensure_pinned_buf((void **) &ps.h_meta, &ps.h_meta_cap, L.total_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_meta, &ps.d1_meta_cap, L.total_bytes)) return 1;

    pack_grouped_meta(ps.h_meta, L, host_blob_ptrs, host_scales,
                      host_exp_first, host_exp_len, n_experts, host_pair_tokens, host_pair_weights, n_pairs);

    // 1. Transfer x to GPU1:
    //    - Fast path (`h_x_pinned != nullptr`): x is ALREADY in pinned host RAM
    //      from the single route+latent D2H sync -> immediate H2D to GPU1 with ZERO
    //      dependency on GPU0 g_stream!
    //    - Fallback (`d0_x != nullptr`): wait on GPU0 ready_ev, then P2P or host-stage.
    if (h_x_pinned != nullptr) {
        cudaSetDevice(peer_dev);
        cudaMemcpyAsync(ps.d1_x, h_x_pinned, x_bytes, cudaMemcpyHostToDevice, ps.stream);
    } else {
        cudaSetDevice(main_dev);
        cudaEventRecord(ps.ready_ev, g_stream);
        cudaSetDevice(peer_dev);
        cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0);
        if (ps.p2p_copy_ok) {
            cudaMemcpyPeerAsync(ps.d1_x, peer_dev, d0_x, main_dev, x_bytes, ps.stream);
        } else {
            cudaSetDevice(main_dev);
            cudaMemcpyAsync(ps.h_stage, d0_x, x_bytes, cudaMemcpyDeviceToHost, g_stream);
            cudaEventRecord(ps.ready_ev, g_stream);
            cudaSetDevice(peer_dev);
            cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0);
            cudaMemcpyAsync(ps.d1_x, ps.h_stage, x_bytes, cudaMemcpyHostToDevice, ps.stream);
        }
    }
    cudaMemcpyAsync(ps.d1_meta, ps.h_meta, L.total_bytes, cudaMemcpyHostToDevice, ps.stream);
    cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream);

    const uint8_t * const * d_ptrs = (const uint8_t * const *) (ps.d1_meta + L.off_ptrs);
    const float * d_sc = (const float *) (ps.d1_meta + L.off_sc);
    const int * d_gt = (const int *) (ps.d1_meta + L.off_tok);
    const int * d_gm = (const int *) (ps.d1_meta + L.off_gm);
    const int * d_gp0 = (const int *) (ps.d1_meta + L.off_gp0);
    const float * d_w = (const float *) (ps.d1_meta + L.off_w);

    int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
        ps.stream, ps.d1_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, ps.d1_act, L.n_groups, L.max_m, hidden, ffn, limit);
    if (rc == 0) {
        rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
            ps.stream, d_ptrs, d_sc, ps.d1_act, d_gt, d_gm, d_gp0, d_w, ps.d1_out, L.n_groups, L.max_m, hidden, ffn);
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

extern "C" int lk_peer_moe_launch(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int ffn, float limit,
                                  const void * const * host_blob_ptrs, const float * host_scales,
                                  const int * host_exp_first, const int * host_exp_len, int n_experts,
                                  const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    return peer_moe_launch_impl(main_dev, peer_dev, d0_x, nullptr, m, hidden, ffn, limit,
                                host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                host_pair_tokens, host_pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_launch_host_x(int main_dev, int peer_dev, const float * h_x_pinned, int m, int hidden, int ffn, float limit,
                                         const void * const * host_blob_ptrs, const float * host_scales,
                                         const int * host_exp_first, const int * host_exp_len, int n_experts,
                                         const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    return peer_moe_launch_impl(main_dev, peer_dev, nullptr, h_x_pinned, m, hidden, ffn, limit,
                                host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                host_pair_tokens, host_pair_weights, n_pairs);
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

// Fast 1-warp-per-2-blocks MXFP4 -> FP16 dequant (64 elements/warp: 2 elems/lane)
__global__ void k_dequant_mxfp4_to_fp16(const uint8_t * __restrict__ src, __half * __restrict__ out, int total_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk_idx = tid >> 4;
    int j = tid & 15;
    if (blk_idx >= total_blocks) return;
    const uint8_t * blk = src + (size_t) blk_idx * 17;
    float d = e8m0_half_f32_dev(blk[0]);
    uint8_t byte = blk[1 + j];
    float v0 = e2m1_fp4_dev(byte & 0x0fu) * d;
    float v1 = e2m1_fp4_dev(byte >> 4) * d;
    size_t base = (size_t) blk_idx * 32 + j;
    out[base]      = __float2half_rn(fminf(fmaxf(v0, -65504.f), 65504.f));
    out[base + 16] = __float2half_rn(fminf(fmaxf(v1, -65504.f), 65504.f));
}

// Generic packed -> FP16 dequant for all GGML types supported by `dequant_elem_generic`
__global__ void k_dequant_generic_to_fp16(int dtype, const uint8_t * __restrict__ src, __half * __restrict__ out, int rows, int cols) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) rows * cols;
    if (i >= total) return;
    int r = (int) (i / cols);
    int c = (int) (i % cols);
    float v = dequant_elem_generic(dtype, src, r, c, cols);
    out[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

static size_t quant_row_bytes(int dtype, int k) {
    if (dtype == 8) return (size_t) (k / 32) * 34;
    if (dtype == 2) return (size_t) (k / 32) * 18;
    if (dtype == 12) return (size_t) (k / 256) * 144;
    if (dtype == 13) return (size_t) (k / 256) * 176;
    if (dtype == 14) return (size_t) (k / 256) * 210;
    if (dtype == 16) return (size_t) (k / 256) * 66;
    if (dtype == 17) return (size_t) (k / 256) * 74;
    if (dtype == 18) return (size_t) (k / 256) * 98;
    if (dtype == 19) return (size_t) (k / 256) * 50;
    if (dtype == 20) return (size_t) (k / 32) * 18;
    if (dtype == 21) return (size_t) (k / 256) * 110;
    if (dtype == 22) return (size_t) (k / 256) * 82;
    if (dtype == 29) return (size_t) (k / 256) * 56;
    if (dtype == 39) return (size_t) (k / 32) * 17;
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
    } else if (dtype == 39) {
        int nblk = rows * (k / 32);
        size_t threads = (size_t) nblk * 16;
        k_dequant_mxfp4_to_fp16<<<(unsigned int) ((threads + 255) / 256), 256, 0, st>>>(src, dst, nblk);
    } else {
        size_t total = (size_t) rows * k;
        k_dequant_generic_to_fp16<<<(unsigned int) ((total + 255) / 256), 256, 0, st>>>(dtype, src, dst, rows, k);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Reusable FP16 TC scratch (w capped at 64 MiB = 32M halfs; x grown as needed).
static std::mutex g_tc_scratch_mu;
static __half * g_tc_w_fp16 = nullptr;
static size_t g_tc_w_cap = 0;
static __half * g_tc_x_fp16 = nullptr;
static size_t g_tc_x_cap = 0;
static const size_t TC_W_MAX_HALFS = 32ULL << 20; // 64 MiB max weight scratch
static const size_t TC_X_MAX_HALFS = 16ULL << 20; // 32 MiB max activation scratch

static int ensure_tc_w(size_t need_halfs) {
    if (need_halfs > TC_W_MAX_HALFS) need_halfs = TC_W_MAX_HALFS;
    if (need_halfs <= g_tc_w_cap && g_tc_w_fp16) return 0;
    if (g_tc_w_fp16) {
        cudaStreamSynchronize(g_stream);
        cudaFree(g_tc_w_fp16);
        g_tc_w_fp16 = nullptr;
        g_tc_w_cap = 0;
    }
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
    if (g_tc_x_fp16) {
        cudaStreamSynchronize(g_stream);
        cudaFree(g_tc_x_fp16);
        g_tc_x_fp16 = nullptr;
        g_tc_x_cap = 0;
    }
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
    std::lock_guard<std::mutex> tc_lock(g_tc_scratch_mu);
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
    if (!pr.dec_dma_stream) {
        CHECK(cudaStreamCreateWithFlags(&pr.dec_dma_stream, cudaStreamNonBlocking));
    }
    if (blob_bytes > pr.slot_cap) {
        for (int i = 0; i < PrefillRingState::N_SLOTS; ++i) {
            if (pr.h_ring[i]) cudaFreeHost(pr.h_ring[i]);
            if (pr.d_ring[i]) cudaFree(pr.d_ring[i]);
            if (!pr.dma_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.dma_ev[i], cudaEventDisableTiming));
            if (!pr.done_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.done_ev[i], cudaEventDisableTiming));
            CHECK(cudaHostAlloc(&pr.h_ring[i], blob_bytes, cudaHostAllocDefault));
            CHECK(cudaMalloc(&pr.d_ring[i], blob_bytes));
            pr.dma_armed[i] = false;
            pr.done_armed[i] = false;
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
        if (pr.dma_armed[slot]) {
            CHECK(cudaEventSynchronize(pr.dma_ev[slot]));
            pr.dma_armed[slot] = false;
        }
        if (pr.done_armed[slot]) {
            CHECK(cudaStreamWaitEvent(copy_st, pr.done_ev[slot], 0));
            pr.done_armed[slot] = false;
        }
        memcpy(pr.h_ring[slot], blobs[e], blob_bytes);
        CHECK(cudaMemcpyAsync(pr.d_ring[slot], pr.h_ring[slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
        CHECK(cudaEventRecord(pr.dma_ev[slot], copy_st));
        pr.dma_armed[slot] = true;
    }

    // 1. Run all GPU-resident experts immediately
    for (int e : dev_list) {
        const float * sc = scales + (size_t) e * 4;
        rc = run_one_tc_expert_on(st, h, w_fp16, pr, x, (const uint8_t *) blobs[e], sc[0], sc[1], sc[2], limit,
                                  pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                  exp_len[e], hidden, ffn, gu_bytes, out);
        if (rc != 0) return rc;
    }

    // 2. Pipeline all streamed host experts through the 4-slot pinned ring!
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
        pr.done_armed[slot] = true;
        if (staged < n_host) {
            int next_slot = staged % PrefillRingState::N_SLOTS;
            if (pr.dma_armed[next_slot]) {
                CHECK(cudaEventSynchronize(pr.dma_ev[next_slot]));
                pr.dma_armed[next_slot] = false;
            }
            if (pr.done_armed[next_slot]) {
                CHECK(cudaStreamWaitEvent(copy_st, pr.done_ev[next_slot], 0));
                pr.done_armed[next_slot] = false;
            }
            int ne = host_list[staged];
            memcpy(pr.h_ring[next_slot], blobs[ne], blob_bytes);
            CHECK(cudaMemcpyAsync(pr.d_ring[next_slot], pr.h_ring[next_slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            CHECK(cudaEventRecord(pr.dma_ev[next_slot], copy_st));
            pr.dma_armed[next_slot] = true;
            staged++;
        }
    }
    return 0;
}

// Pipelined decode/verify NVFP4 MoE PCIe streamer: streams missed expert blobs
// asynchronously on `pr.dec_dma_stream` into the 4-slot ring and executes the
// direct Blackwell F2FP grouped kernel on `compute_st`, overlapping 100% with
// resident GPU compute, the peer GPU, and the NUMA CPU pool.
static int run_decode_stream_pipeline(int dev, cudaStream_t compute_st, PrefillRingState & pr,
                                      const float * d_x, float * d_out, int m, int hidden, int ffn,
                                      float limit, int host_pinned,
                                      const void * const * host_blob_ptrs, const float * host_scales,
                                      const int * host_exp_first, const int * host_exp_len, int n_experts,
                                      const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    (void) m;
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    size_t gu_bytes = (size_t) ffn * (hidden / 64) * 36;
    size_t d_bytes = (size_t) hidden * (ffn / 64) * 36;
    size_t blob_bytes = 2 * gu_bytes + d_bytes;
    int max_me = 1;
    for (int ei = 0; ei < n_experts; ++ei) {
        if (host_exp_len[ei] > max_me) max_me = host_exp_len[ei];
    }
    if (!pr.dec_dma_stream) {
        CHECK(cudaStreamCreateWithFlags(&pr.dec_dma_stream, cudaStreamNonBlocking));
    }
    if (blob_bytes > pr.slot_cap) {
        for (int i = 0; i < PrefillRingState::N_SLOTS; ++i) {
            if (pr.h_ring[i]) cudaFreeHost(pr.h_ring[i]);
            if (pr.d_ring[i]) cudaFree(pr.d_ring[i]);
            if (!pr.dma_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.dma_ev[i], cudaEventDisableTiming));
            if (!pr.done_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.done_ev[i], cudaEventDisableTiming));
            CHECK(cudaHostAlloc(&pr.h_ring[i], blob_bytes, cudaHostAllocDefault));
            CHECK(cudaMalloc(&pr.d_ring[i], blob_bytes));
            pr.dma_armed[i] = false;
            pr.done_armed[i] = false;
        }
        pr.slot_cap = blob_bytes;
    }
    size_t act_bytes = (size_t) max_me * (size_t) ffn * sizeof(float);
    if (!ensure_dev_buf_on(dev, (void **) &pr.d_dec_act, &pr.d_dec_act_cap, act_bytes)) return 1;

    for (int ei = 0; ei < n_experts; ++ei) {
        int me = host_exp_len[ei];
        if (me <= 0) continue;
        int first = host_exp_first[ei];
        int s = pr.cursor;
        pr.cursor = (pr.cursor + 1) % PrefillRingState::N_SLOTS;
        if (!pr.meta_ev[s]) {
            CHECK(cudaEventCreateWithFlags(&pr.meta_ev[s], cudaEventDisableTiming));
        }

        // Wait for prior DMA read of h_ring[s] (only needed when staging via h_ring)
        // and prior compute H2D read of h_dec_meta[s].
        if (!host_pinned && pr.dma_armed[s]) {
            CHECK(cudaEventSynchronize(pr.dma_ev[s]));
            pr.dma_armed[s] = false;
        }
        if (pr.meta_armed[s]) {
            CHECK(cudaEventSynchronize(pr.meta_ev[s]));
            pr.meta_armed[s] = false;
        }
        // GPU-side wait so dec_dma_stream never overwrites d_ring[s] while compute_st still reads it.
        if (pr.done_armed[s]) {
            CHECK(cudaStreamWaitEvent(pr.dec_dma_stream, pr.done_ev[s], 0));
            pr.done_armed[s] = false;
        }

        // Async H2D weight blob transfer onto pr.d_ring[s]
        if (host_pinned) {
            CHECK(cudaMemcpyAsync(pr.d_ring[s], host_blob_ptrs[ei], blob_bytes, cudaMemcpyHostToDevice, pr.dec_dma_stream));
        } else {
            memcpy(pr.h_ring[s], host_blob_ptrs[ei], blob_bytes);
            CHECK(cudaMemcpyAsync(pr.d_ring[s], pr.h_ring[s], blob_bytes, cudaMemcpyHostToDevice, pr.dec_dma_stream));
        }
        CHECK(cudaEventRecord(pr.dma_ev[s], pr.dec_dma_stream));
        pr.dma_armed[s] = true;

        // Pack single-expert grouped metadata pointing at pr.d_ring[s]
        int one_first = 0;
        int one_len = me;
        const void * one_ptr = (const void *) pr.d_ring[s];
        GroupedMetaLayout L = compute_grouped_layout(&one_len, 1, me);
        if (!ensure_pinned_buf((void **) &pr.h_dec_meta[s], &pr.h_dec_meta_cap[s], L.total_bytes)) return 1;
        if (!ensure_dev_buf_on(dev, (void **) &pr.d_dec_meta[s], &pr.d_dec_meta_cap[s], L.total_bytes)) return 1;
        pack_grouped_meta(pr.h_dec_meta[s], L, &one_ptr, host_scales + (size_t) ei * 4,
                          &one_first, &one_len, 1,
                          host_pair_tokens + first, host_pair_weights + first, me);

        CHECK(cudaMemcpyAsync(pr.d_dec_meta[s], pr.h_dec_meta[s], L.total_bytes, cudaMemcpyHostToDevice, compute_st));
        CHECK(cudaEventRecord(pr.meta_ev[s], compute_st));
        pr.meta_armed[s] = true;

        // GPU-side wait for weight blob DMA before executing Blackwell F2FP MoE kernels
        CHECK(cudaStreamWaitEvent(compute_st, pr.dma_ev[s], 0));

        const uint8_t * const * d_ptrs = (const uint8_t * const *) (pr.d_dec_meta[s] + L.off_ptrs);
        const float * d_sc = (const float *) (pr.d_dec_meta[s] + L.off_sc);
        const int * d_gt = (const int *) (pr.d_dec_meta[s] + L.off_tok);
        const int * d_gm = (const int *) (pr.d_dec_meta[s] + L.off_gm);
        const int * d_gp0 = (const int *) (pr.d_dec_meta[s] + L.off_gp0);
        const float * d_w = (const float *) (pr.d_dec_meta[s] + L.off_w);

        int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
            compute_st, d_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, pr.d_dec_act, L.n_groups, L.max_m, hidden, ffn, limit);
        if (rc != 0) return rc;
        rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
            compute_st, d_ptrs, d_sc, pr.d_dec_act, d_gt, d_gm, d_gp0, d_w, d_out, L.n_groups, L.max_m, hidden, ffn);
        if (rc != 0) return rc;

        CHECK(cudaEventRecord(pr.done_ev[s], compute_st));
        pr.done_armed[s] = true;
    }
    return 0;
}

extern "C" int lk_local_moe_nvfp4_stream(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit, int host_pinned,
                                         const void * const * host_blob_ptrs, const float * host_scales,
                                         const int * host_exp_first, const int * host_exp_len, int n_experts,
                                         const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (trace_enabled()) trace_pending("lk_local_moe_nvfp4_stream");
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    work_stream();
    int cur = 0; cudaGetDevice(&cur);
    return run_decode_stream_pipeline(cur, g_stream, g_pr, d_x, d_out, m, hidden, ffn, limit, host_pinned,
                                      host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                      host_pair_tokens, host_pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_decode_prep(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                       int m, int hidden, int zero_peer_out) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_bytes)) return 1;
    if (!ps.p2p_copy_ok && !ensure_pinned_buf((void **) &ps.h_stage, &ps.h_stage_cap, x_bytes)) return 1;
    if (zero_peer_out) {
        if (h_x_pinned != nullptr) {
            CHECK(cudaSetDevice(peer_dev));
            CHECK(cudaMemcpyAsync(ps.d1_x, h_x_pinned, x_bytes, cudaMemcpyHostToDevice, ps.stream));
            CHECK(cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream));
            CHECK(cudaSetDevice(main_dev));
        } else {
            return lk_peer_moe_tc_prefill_prep(main_dev, peer_dev, d0_x, m, hidden, 1);
        }
    }
    return 0;
}

extern "C" int lk_peer_moe_nvfp4_stream(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                        const void * const * host_blob_ptrs, const float * host_scales,
                                        const int * host_exp_first, const int * host_exp_len, int n_experts,
                                        const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = 0; cudaGetDevice(&cur);
    CHECK(cudaSetDevice(peer_dev));
    int rc = run_decode_stream_pipeline(peer_dev, ps.stream, ps.pr, ps.d1_x, ps.d1_out, m, hidden, ffn, limit, host_pinned,
                                        host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                        host_pair_tokens, host_pair_weights, n_pairs);
    if (rc != 0) { cudaSetDevice(cur); return rc; }
    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    if (ps.p2p_copy_ok) {
        CHECK(cudaMemcpyPeerAsync(ps.d0_out, main_dev, ps.d1_out, peer_dev, x_bytes, ps.stream));
    } else {
        CHECK(cudaMemcpyAsync(ps.h_stage, ps.d1_out, x_bytes, cudaMemcpyDeviceToHost, ps.stream));
    }
    CHECK(cudaEventRecord(ps.done_ev, ps.stream));
    cudaSetDevice(cur);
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
        CHECK(cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking));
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

// Pre-warm GPU0 (and optional GPU1 peer) cuBLAS handles, FP16 scratch, and
// 3-slot PrefillRingState at startup so the first multi-token prompt never
// suffers a one-shot cublasCreate + cudaHostAlloc + cudaMalloc stall.
// Skips gracefully if free VRAM is below a safe margin (64 MiB).
extern "C" int lk_prefill_tc_warmup(int main_dev, int peer_dev, size_t slot_bytes, int hidden, int ffn) {
    const size_t min_free = 64ULL << 20;
    size_t free_b = 0, total_b = 0;
    CHECK(cudaSetDevice(main_dev));
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= min_free) {
        if (!g_copy_stream) {
            CHECK(cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking));
            CHECK(cudaEventCreateWithFlags(&g_copy_event, cudaEventDisableTiming));
        }
        if (get_cublas()) {
            if (hidden > 0 && ffn > 0) {
                (void) ensure_tc_w((size_t) hidden * (size_t) ffn);
            }
            if (slot_bytes > 0) {
                (void) ensure_prefill_ring_on(g_pr, slot_bytes, 4096, 256ULL << 10);
            }
        }
    }
    if (peer_dev >= 0 && peer_dev < 8 && g_peers[peer_dev].initialized) {
        PeerComputeState & ps = g_peers[peer_dev];
        if (cudaSetDevice(peer_dev) == cudaSuccess &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= min_free) {
            if (!ps.cublas) {
                if (cublasCreate(&ps.cublas) == CUBLAS_STATUS_SUCCESS) {
                    cublasSetStream(ps.cublas, ps.stream);
                }
            }
            if (ps.cublas && hidden > 0 && ffn > 0) {
                size_t w_need = (size_t) hidden * (size_t) ffn;
                if (w_need > ps.d1_tc_w_cap || !ps.d1_tc_w) {
                    if (ps.d1_tc_w) cudaFree(ps.d1_tc_w);
                    if (cudaMalloc(&ps.d1_tc_w, w_need * sizeof(__half)) == cudaSuccess) {
                        ps.d1_tc_w_cap = w_need;
                    } else {
                        ps.d1_tc_w = nullptr;
                        ps.d1_tc_w_cap = 0;
                    }
                }
            }
            if (slot_bytes > 0) {
                (void) ensure_prefill_ring_on(ps.pr, slot_bytes, 4096, 256ULL << 10);
            }
        }
        cudaSetDevice(main_dev);
    }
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
                                    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
                                    const int * __restrict__ ring_bases, int ring_cap, int n_tokens,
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
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;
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
            slot = selected ? sel[i]
                            : (ring_cap > 0 ? ring_base + ((lo + i) % ring_cap)
                                            : table[(lo + i) / block_size] * block_size + (lo + i) % block_size);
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
    const int * __restrict__ ring_bases, int ring_cap,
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
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;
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
                : (ring_cap > 0 ? ring_base + ((lo + i) % ring_cap)
                                : table[(lo + i) / block_size] * block_size + (lo + i) % block_size);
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
                                    const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_f16");
    if (kv_lora == 512 && rope == 64 && (n_heads % 16) == 0) {
        int split_k = 1;
        if (n_tokens <= 8) {
            if (max_kv >= 1024) split_k = 8;
            else if (max_kv >= 256) split_k = 4;
        }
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
            selected, n_sel, max_sel, ring_bases, ring_cap, split_k, out, g_mla_opart, g_mla_mlpart);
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
                                                       n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// FP8 (E4M3) MLA KV Cache: 512 B E4M3 c_kv + 128 B FP16 k_pe + 4 B scale (+ 12 B pad = 656 B/row)
// ================================================================
static constexpr size_t KV_FP8_ROW_BYTES = 656;

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3);
    return __half2float(__half(hr));
}

__global__ void k_kv_write_single_fp8(const float * __restrict__ k, uint8_t * __restrict__ kc_fp8,
                                      const int * __restrict__ slots, int n_tokens, int kv_lora, int rope) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int s = slots[t];
    if (s < 0) return;
    const int row_len = kv_lora + rope;
    const float * src = k + (size_t) t * row_len;
    uint8_t * dst = kc_fp8 + (size_t) s * KV_FP8_ROW_BYTES;
    const int tid = threadIdx.x; // 0..255

    // Pass 1: find per-row max(|c_kv|) across 512 dims (2 dims per thread)
    float local_max = 0.f;
    for (int d = tid; d < kv_lora; d += blockDim.x) {
        float av = fabsf(src[d]);
        if (av > local_max) local_max = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float wmax[8];
    if ((tid & 31) == 0) wmax[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, wmax[w]);
        wmax[0] = mx;
    }
    __syncthreads();
    const float amax = wmax[0];
    const float scale = (amax > 0.f) ? (amax / 448.0f) : 0.f;
    const float inv_scale = (amax > 0.f) ? (448.0f / amax) : 0.f;

    // Pass 2: quantize c_kv[0..kv_lora) to E4M3, copy k_pe[0..rope) as FP16, store scale
    for (int d = tid; d < kv_lora; d += blockDim.x) {
        float scaled = src[d] * inv_scale;
        dst[d] = (uint8_t) __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    if (tid < rope) {
        float v = src[kv_lora + tid];
        ((__half *) (dst + kv_lora))[tid] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    }
    if (tid == 0) {
        *(float *) (dst + kv_lora + rope * 2) = scale;
    }
}

extern "C" int lk_kv_write_single_fp8(const float * k, void * kc_fp8, const int * slots, int n_tokens, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_kv_write_single_fp8");
    if (n_tokens <= 0) return 0;
    if (kv_lora != 512 || rope != 64) return -1;
    k_kv_write_single_fp8<<<n_tokens, 256, 0, g_stream>>>(k, (uint8_t *) kc_fp8, slots, n_tokens, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_mla_attention_fp8_mh16(
    const float * __restrict__ q, const uint8_t * __restrict__ kc_fp8, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
    const int * __restrict__ ring_bases, int ring_cap,
    int split_k, float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part) {
    __shared__ float sm_kv[8][576];
    __shared__ int s_slots[8];
    const int t = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h_base + warp;

    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = selected ? n_sel[t] : (pos - lo + 1);
    const int * sel = selected ? selected + (size_t) t * max_sel : nullptr;

    int j_start = (n_count * s_idx) / split_k;
    int j_end   = (n_count * (s_idx + 1)) / split_k;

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
                : (ring_cap > 0 ? ring_base + ((lo + i) % ring_cap)
                                : table[(lo + i) / block_size] * block_size + (lo + i) % block_size);
        }
        __syncthreads();
        // Cooperatively decode tile * 128 u32 (512 E4M3 bytes) + tile * 32 half2 (64 FP16 k_pe)
        // Total 160 units per row (0..127 -> 4 E4M3 bytes; 128..159 -> half2 k_pe)
        int total_u = tile * 160;
        for (int idx = threadIdx.x; idx < total_u; idx += 512) {
            int j = idx / 160;
            int u = idx - j * 160;
            const uint8_t * row = kc_fp8 + (size_t) s_slots[j] * KV_FP8_ROW_BYTES;
            if (u < 128) {
                const float rscale = *(const float *) (row + 640);
                uint32_t w = ((const uint32_t *) row)[u];
                int c = u * 4;
                sm_kv[j][c + 0] = fp8_e4m3_to_f32((uint8_t) (w & 0xffu)) * rscale;
                sm_kv[j][c + 1] = fp8_e4m3_to_f32((uint8_t) ((w >> 8) & 0xffu)) * rscale;
                sm_kv[j][c + 2] = fp8_e4m3_to_f32((uint8_t) ((w >> 16) & 0xffu)) * rscale;
                sm_kv[j][c + 3] = fp8_e4m3_to_f32((uint8_t) ((w >> 24) & 0xffu)) * rscale;
            } else {
                int p = u - 128; // 0..31 -> 2 dims of k_pe
                const __half2 * kr2 = (const __half2 *) (row + 512);
                float2 kv = __half22float2(kr2[p]);
                sm_kv[j][512 + 2 * p]     = kv.x;
                sm_kv[j][512 + 2 * p + 1] = kv.y;
            }
        }
        __syncthreads();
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

extern "C" int lk_mla_attention_fp8(const float * q, const void * kc_fp8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                    const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                    const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_fp8");
    if (kv_lora != 512 || rope != 64 || (n_heads % 16) != 0) return -1;
    int split_k = 1;
    if (n_tokens <= 8) {
        if (max_kv >= 1024) split_k = 8;
        else if (max_kv >= 256) split_k = 4;
    }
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
    k_mla_attention_fp8_mh16<<<grid, 512, 0, g_stream>>>(
        q, (const uint8_t *) kc_fp8, sinks, cu_seqlens, seq_lens, tables,
        max_blocks, block_size, n_heads, scale, window,
        selected, n_sel, max_sel, ring_bases, ring_cap, split_k, out, g_mla_opart, g_mla_mlpart);
    CHECK(cudaGetLastError());
    if (split_k > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_mla_splitk_reduce<<<rgrid, 256, 0, g_stream>>>(g_mla_opart, g_mla_mlpart, sinks, n_heads, split_k, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}

__global__ void k_gather_rows_f16(const __half * __restrict__ src, const int * __restrict__ rows,
                                  float * __restrict__ out, int n_rows, int cols) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_rows * cols;
    if (i >= total) return;
    int r = (int) (i / cols);
    int c = (int) (i % cols);
    out[i] = __half2float(src[(size_t) rows[r] * cols + c]);
}

extern "C" int lk_gather_rows_f16(const void * src_f16, const int * rows, float * out, int n_rows, int cols) {
    if (trace_enabled()) trace_pending("lk_gather_rows_f16");
    size_t n = (size_t) n_rows * cols;
    if (n == 0) return 0;
    int t = 256;
    k_gather_rows_f16<<<(unsigned int) ((n + t - 1) / t), t, 0, g_stream>>>((const __half *) src_f16, rows, out, n_rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_gather_rows_fp8(const uint8_t * __restrict__ src_fp8, const int * __restrict__ rows,
                                  float * __restrict__ out, int n_rows, int kv_lora, int rope) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int row_len = kv_lora + rope;
    const uint8_t * row = src_fp8 + (size_t) rows[r] * KV_FP8_ROW_BYTES;
    const float rscale = *(const float *) (row + kv_lora + rope * 2);
    float * dst = out + (size_t) r * row_len;
    for (int d = threadIdx.x; d < kv_lora; d += blockDim.x) {
        dst[d] = fp8_e4m3_to_f32(row[d]) * rscale;
    }
    if (threadIdx.x < rope) {
        dst[kv_lora + threadIdx.x] = __half2float(((const __half *) (row + kv_lora))[threadIdx.x]);
    }
}

extern "C" int lk_gather_rows_fp8(const void * src_fp8, const int * rows, float * out, int n_rows, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_gather_rows_fp8");
    if (n_rows <= 0) return 0;
    if (kv_lora != 512 || rope != 64) return -1;
    k_gather_rows_fp8<<<n_rows, 256, 0, g_stream>>>((const uint8_t *) src_fp8, rows, out, n_rows, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_hy4_indexer_pool_f16(const __half * __restrict__ kc, const int * __restrict__ pool_slots,
                                       const float * __restrict__ ape, int n_pool, int kpool, int idx_dim,
                                       float * __restrict__ pooled_out) {
    int pi = blockIdx.x;
    int c = threadIdx.x;
    if (pi >= n_pool || c >= idx_dim) return;
    float logits[8];
    float mx = -INFINITY;
    for (int m = 0; m < kpool; ++m) {
        int s = pool_slots[pi * kpool + m];
        float v = __half2float(kc[(size_t) s * (2 * idx_dim) + idx_dim + c]) + ape[m * idx_dim + c];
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
        acc += (logits[m] * inv) * __half2float(kc[(size_t) s * (2 * idx_dim) + c]);
    }
    pooled_out[(size_t) pi * idx_dim + c] = acc;
}

extern "C" int lk_hy4_indexer_pool_f16(const void * kc_f16, const int * pool_slots, const float * ape,
                                       int n_pool, int kpool, int idx_dim, float * pooled_out) {
    if (trace_enabled()) trace_pending("lk_hy4_indexer_pool_f16");
    if (n_pool <= 0) return 0;
    k_hy4_indexer_pool_f16<<<n_pool, idx_dim, 0, g_stream>>>((const __half *) kc_f16, pool_slots, ape, n_pool, kpool, idx_dim, pooled_out);
    CHECK(cudaGetLastError());
    return 0;
}

// BF16 linear projection (e.g. exact-BF16 MoE routers: halves router VRAM & read bandwidth)
template <int M>
__global__ void k_gemv_bf16_m(const float * __restrict__ x, const uint16_t * __restrict__ w,
                              float * __restrict__ out, int k, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;
    const uint32_t * wr2 = (const uint32_t *) (w + (size_t) row * k);
    const int k2 = k >> 1;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int i = lane; i < k2; i += 32) {
        uint32_t packed = wr2[i];
        __nv_bfloat162 b2;
        memcpy(&b2, &packed, sizeof(b2));
        float2 wf = __bfloat1622float2(b2);
        const int col = i << 1;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float * xm = x + (size_t) m * k;
            acc[m] = fmaf(xm[col], wf.x, fmaf(xm[col + 1], wf.y, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = acc[m];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) out[(size_t) m * n + row] = s;
    }
}

extern "C" int lk_cuda_linear_bf16(const float * x, const uint16_t * w_bf16, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_linear_bf16");
    if (m <= 0 || n <= 0 || (k & 1) != 0) return -1;
    work_stream();
    const int blocks = (n + 3) / 4;
    for (int c = 0; c < m; c += 8) {
        int mc = (m - c) < 8 ? (m - c) : 8;
        const float * xc = x + (size_t) c * k;
        float * oc = out + (size_t) c * n;
        switch (mc) {
            case 1: k_gemv_bf16_m<1><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 2: k_gemv_bf16_m<2><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 3: k_gemv_bf16_m<3><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 4: k_gemv_bf16_m<4><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 5: k_gemv_bf16_m<5><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 6: k_gemv_bf16_m<6><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 7: k_gemv_bf16_m<7><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            default: k_gemv_bf16_m<8><<<blocks, 128, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
        }
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_cuda_memcpy_d2d_stream(void * dst, const void * src, size_t bytes) {
    if (trace_enabled()) trace_pending("lk_cuda_memcpy_d2d_stream");
    if (bytes == 0) return 0;
    work_stream();
    CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream));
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
// Reads target layer's KV cache (`kc_target`, 0=FP32, 1=FP16, 2=FP8 E4M3) without
// writing a single byte to it, then attends the drafter's own `k_block[b*width ..= b*width+r]`.
template <int KC_DTYPE>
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
        if constexpr (KC_DTYPE == 2) {
            int total_u = tile * 160;
            for (int idx = threadIdx.x; idx < total_u; idx += 512) {
                int j = idx / 160;
                int u = idx - j * 160;
                int slot = s_slots[j];
                if (slot >= 0) {
                    const uint8_t * row = ((const uint8_t *) kc_target) + (size_t) slot * KV_FP8_ROW_BYTES;
                    if (u < 128) {
                        const float rscale = *(const float *) (row + 640);
                        uint32_t w = ((const uint32_t *) row)[u];
                        int c = u * 4;
                        sm_kv[j][c + 0] = fp8_e4m3_to_f32((uint8_t) (w & 0xffu)) * rscale;
                        sm_kv[j][c + 1] = fp8_e4m3_to_f32((uint8_t) ((w >> 8) & 0xffu)) * rscale;
                        sm_kv[j][c + 2] = fp8_e4m3_to_f32((uint8_t) ((w >> 16) & 0xffu)) * rscale;
                        sm_kv[j][c + 3] = fp8_e4m3_to_f32((uint8_t) ((w >> 24) & 0xffu)) * rscale;
                    } else {
                        int p = u - 128;
                        const __half2 * kr2 = (const __half2 *) (row + 512);
                        float2 kv = __half22float2(kr2[p]);
                        sm_kv[j][512 + 2 * p]     = kv.x;
                        sm_kv[j][512 + 2 * p + 1] = kv.y;
                    }
                } else {
                    int bi = -slot - 1;
                    const float * kr = k_block + (size_t) bi * 576;
                    if (u < 128) {
                        int c = u * 4;
                        sm_kv[j][c + 0] = kr[c + 0];
                        sm_kv[j][c + 1] = kr[c + 1];
                        sm_kv[j][c + 2] = kr[c + 2];
                        sm_kv[j][c + 3] = kr[c + 3];
                    } else {
                        int p = u - 128;
                        sm_kv[j][512 + 2 * p]     = kr[512 + 2 * p];
                        sm_kv[j][512 + 2 * p + 1] = kr[512 + 2 * p + 1];
                    }
                }
            }
        } else {
            int total_pairs = tile * 288;
            for (int idx = threadIdx.x; idx < total_pairs; idx += 512) {
                int j = idx / 288;
                int p = idx - j * 288;
                int slot = s_slots[j];
                if (slot >= 0) {
                    if constexpr (KC_DTYPE == 1) {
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
    const int * selected, const int * n_sel, int max_sel, int max_kv,
    int bsz, int width, int n_heads, float scale, float * out) {
    if (trace_enabled()) trace_pending("lk_dfly_mla_attention");
    int n_tokens = bsz * width;
    if (n_tokens <= 0 || (n_heads % 16) != 0) return -1;
    int split_k = 1;
    if (n_tokens <= 16) {
        if (max_kv >= 1024) split_k = 8;
        else if (max_kv >= 256) split_k = 4;
    }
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
    if (kc_is_f16 == 2) {
        k_dfly_mla_attention_mh16<2><<<grid, 512, 0, g_stream>>>(
            q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
            selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
    } else if (kc_is_f16 == 1) {
        k_dfly_mla_attention_mh16<1><<<grid, 512, 0, g_stream>>>(
            q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
            selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
    } else {
        k_dfly_mla_attention_mh16<0><<<grid, 512, 0, g_stream>>>(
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

// ================================================================
// Step 5: 2-Pass Exact Screened Q8_0 lm_head Argmax (for DFly2)
// ================================================================
// Pass 0 (one-time on GPU, ~1.5 ms): compresses Q8_0 [rows, cols] (394 MB) into
//   2-bit Lloyd-Max codes [rows, nb64 * 4] uint32 (93 MB) + FP16 scales [rows, nb64] (11.6 MB).
// Pass 1 (~0.18 ms): quantizes x[0..M] to int8 in smem, scans ALL 120,832 rows via
//   coalesced uint4 loads + __dp4a using `(2*c - 3).qx = 2*(c.qx) - 3*sum(qx)`, and
//   emits 4 stratified top candidates per block x 256 blocks = 1,024 exact candidates.
// Pass 2 (~0.02 ms): runs 100% EXACT Q8_0 FP32 dot product over those 1,024 candidate
//   rows and reduces to the exact argmax key via `sample_key`.

__global__ void k_build_q8_screen2(const uint8_t * __restrict__ w_q8, uint32_t * __restrict__ codes,
                                   __half * __restrict__ scales, int rows, int cols) {
    const int nb64 = cols >> 6;
    const size_t total_blks = (size_t) rows * nb64;
    const size_t gid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_blks) return;
    const size_t row = gid / (size_t) nb64;
    const int blk = (int) (gid - row * (size_t) nb64);
    const size_t row_bytes = (size_t) (cols >> 5) * 34;
    const uint8_t * b0 = w_q8 + row * row_bytes + (size_t) (blk * 2) * 34;
    const uint8_t * b1 = b0 + 34;
    const float d0 = load_f16_scale(b0);
    const float d1 = load_f16_scale(b1);

    // Pass 1: RMS over the 64-element block -> MSE-optimal symmetric 2-bit step = 0.498 * sigma
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v0 = (float) ((int8_t) b0[2 + i]) * d0;
        float v1 = (float) ((int8_t) b1[2 + i]) * d1;
        ss = fmaf(v0, v0, fmaf(v1, v1, ss));
    }
    const float step = 0.498f * sqrtf(ss * (1.0f / 64.0f));
    const float inv = (step > 1e-12f) ? (1.0f / step) : 0.f;
    scales[gid] = __float2half_rn(step);

    // Pass 2: quantize to 2-bit codes {0,1,2,3} representing {-3,-1,+1,+3}*step,
    // packed byte-interleaved so `(w32 >> (g*2)) & 0x03030303u` aligns directly with int8x4 __dp4a!
    uint32_t * dst = codes + gid * 4;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint8_t * bp = (wi < 2) ? b0 : b1;
        const float d = (wi < 2) ? d0 : d1;
        const int base = (wi & 1) * 16;
        uint32_t packed = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int shift = g * 2;
            #pragma unroll
            for (int lane_b = 0; lane_b < 4; ++lane_b) {
                float val = (float) ((int8_t) bp[2 + base + g * 4 + lane_b]) * d * inv;
                uint32_t c = (val < -2.f) ? 0u : ((val < 0.f) ? 1u : ((val < 2.f) ? 2u : 3u));
                packed |= (c << (lane_b * 8 + shift));
            }
        }
        dst[wi] = packed;
    }
}

extern "C" int lk_build_q8_screen2(const uint8_t * w_q8, uint32_t * codes, void * scales_f16, int rows, int cols) {
    if (trace_enabled()) trace_pending("lk_build_q8_screen2");
    if (rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
    work_stream();
    size_t total_blks = (size_t) rows * (size_t) (cols >> 6);
    int grid = (int) ((total_blks + 255) / 256);
    k_build_q8_screen2<<<grid, 256, 0, g_stream>>>(w_q8, codes, (__half *) scales_f16, rows, cols);
    CHECK(cudaGetLastError());
    return 0;
}

static constexpr int SCREEN2_BLOCKS = 256;
static constexpr int SCREEN2_PER_BLK = 4;
static constexpr int SCREEN2_CANDS = SCREEN2_BLOCKS * SCREEN2_PER_BLK; // 1024 exact candidates

template <int M>
__global__ void k_q8_screen2_topk(const float * __restrict__ x, const uint32_t * __restrict__ codes,
                                  const __half * __restrict__ scales, int rows, int cols,
                                  int * __restrict__ cand_ids) {
    extern __shared__ uint8_t sm_raw[];
    const int nb64 = cols >> 6;
    int8_t * sm_qx = (int8_t *) sm_raw;                                          // [M][cols] (16B aligned)
    float * sm_sx = (float *) (sm_qx + ((M * cols + 15) & ~15));                 // [M][nb64]
    int * sm_sumx = (int *) (sm_sx + M * nb64);                                  // [M][nb64]

    // Step 1: cooperatively quantize x[0..M][0..cols] into int8 per 64-element block
    const int total_xb = M * nb64;
    for (int gb = threadIdx.x; gb < total_xb; gb += blockDim.x) {
        const int t = gb / nb64;
        const int blk = gb - t * nb64;
        const float * xp = x + (size_t) t * cols + blk * 64;
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float4 v = *reinterpret_cast<const float4 *>(xp + i * 4);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float sx = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        sm_sx[gb] = sx;
        int sum_q = 0;
        int8_t * qdst = sm_qx + t * cols + blk * 64;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float4 v = *reinterpret_cast<const float4 *>(xp + i * 4);
            int q0 = __float2int_rn(v.x * inv);
            int q1 = __float2int_rn(v.y * inv);
            int q2 = __float2int_rn(v.z * inv);
            int q3 = __float2int_rn(v.w * inv);
            sum_q += q0 + q1 + q2 + q3;
            uint32_t packed = ((uint32_t) (uint8_t) (int8_t) q0)
                            | (((uint32_t) (uint8_t) (int8_t) q1) << 8)
                            | (((uint32_t) (uint8_t) (int8_t) q2) << 16)
                            | (((uint32_t) (uint8_t) (int8_t) q3) << 24);
            reinterpret_cast<uint32_t *>(qdst)[i] = packed;
        }
        sm_sumx[gb] = sum_q;
    }
    __syncthreads();

    // Step 2: 8 warps scan this block's contiguous row range, keeping top-2 per warp
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_blk = (rows + gridDim.x - 1) / gridDim.x;
    const int r_start = blockIdx.x * rows_per_blk;
    const int r_end = min(rows, r_start + rows_per_blk);
    const uint4 * codes4 = reinterpret_cast<const uint4 *>(codes);

    float top0[M], top1[M];
    int id0[M], id1[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        top0[t] = -INFINITY; top1[t] = -INFINITY;
        id0[t] = -1;         id1[t] = -1;
    }

    for (int r = r_start + warp; r < r_end; r += 8) {
        float acc[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[t] = 0.f;

        for (int blk = lane; blk < nb64; blk += 32) {
            const size_t bidx = (size_t) r * (size_t) nb64 + (size_t) blk;
            const uint4 cw = codes4[bidx];
            const float dw = __half2float(scales[bidx]);

            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const uint4 * qxp = reinterpret_cast<const uint4 *>(sm_qx + t * cols + blk * 64);
                int isum = 0;
                uint4 q0 = qxp[0];
                isum = __dp4a((int) (cw.x & 0x03030303u),         (int) q0.x, isum);
                isum = __dp4a((int) ((cw.x >> 2) & 0x03030303u),  (int) q0.y, isum);
                isum = __dp4a((int) ((cw.x >> 4) & 0x03030303u),  (int) q0.z, isum);
                isum = __dp4a((int) ((cw.x >> 6) & 0x03030303u),  (int) q0.w, isum);

                uint4 q1 = qxp[1];
                isum = __dp4a((int) (cw.y & 0x03030303u),         (int) q1.x, isum);
                isum = __dp4a((int) ((cw.y >> 2) & 0x03030303u),  (int) q1.y, isum);
                isum = __dp4a((int) ((cw.y >> 4) & 0x03030303u),  (int) q1.z, isum);
                isum = __dp4a((int) ((cw.y >> 6) & 0x03030303u),  (int) q1.w, isum);

                uint4 q2 = qxp[2];
                isum = __dp4a((int) (cw.z & 0x03030303u),         (int) q2.x, isum);
                isum = __dp4a((int) ((cw.z >> 2) & 0x03030303u),  (int) q2.y, isum);
                isum = __dp4a((int) ((cw.z >> 4) & 0x03030303u),  (int) q2.z, isum);
                isum = __dp4a((int) ((cw.z >> 6) & 0x03030303u),  (int) q2.w, isum);

                uint4 q3 = qxp[3];
                isum = __dp4a((int) (cw.w & 0x03030303u),         (int) q3.x, isum);
                isum = __dp4a((int) ((cw.w >> 2) & 0x03030303u),  (int) q3.y, isum);
                isum = __dp4a((int) ((cw.w >> 4) & 0x03030303u),  (int) q3.z, isum);
                isum = __dp4a((int) ((cw.w >> 6) & 0x03030303u),  (int) q3.w, isum);

                const int gb = t * nb64 + blk;
                acc[t] = fmaf((float) (2 * isum - 3 * sm_sumx[gb]), dw * sm_sx[gb], acc[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float sc = warp_sum(acc[t]);
            if (lane == 0) {
                if (sc > top0[t]) {
                    top1[t] = top0[t]; id1[t] = id0[t];
                    top0[t] = sc;      id0[t] = r;
                } else if (sc > top1[t]) {
                    top1[t] = sc;      id1[t] = r;
                }
            }
        }
    }

    // Step 3: reduce 8 warps x top-2 = 16 candidates -> top-4 per block
    __shared__ float s_cv[M][16];
    __shared__ int s_ci[M][16];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            s_cv[t][warp * 2]     = top0[t];
            s_ci[t][warp * 2]     = id0[t];
            s_cv[t][warp * 2 + 1] = top1[t];
            s_ci[t][warp * 2 + 1] = id1[t];
        }
    }
    __syncthreads();

    if (threadIdx.x < M) {
        const int t = threadIdx.x;
        int * dst = cand_ids + t * (gridDim.x * SCREEN2_PER_BLK) + blockIdx.x * SCREEN2_PER_BLK;
        #pragma unroll
        for (int c = 0; c < SCREEN2_PER_BLK; ++c) {
            float best = -INFINITY;
            int bi = -1;
            int bslot = -1;
            for (int j = 0; j < 16; ++j) {
                float v = s_cv[t][j];
                int id = s_ci[t][j];
                if (id >= 0 && (v > best || (v == best && id < bi))) {
                    best = v; bi = id; bslot = j;
                }
            }
            dst[c] = bi;
            if (bslot >= 0) s_ci[t][bslot] = -1;
        }
    }
}

// Pass 2: 100% EXACT Q8_0 FP32 dot product on the 1,024 screened candidate rows
// per token, followed by block-reduced atomicMax into `best_keys[0..M]`.
__global__ void k_q8_0_rescore_argmax(const float * __restrict__ x, const uint8_t * __restrict__ w_q8,
                                      const int * __restrict__ cand_ids, int n_cands, int cols,
                                      unsigned long long * __restrict__ best_keys) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int ci = blockIdx.x * 8 + warp;
    int row = (ci < n_cands) ? cand_ids[t * n_cands + ci] : -1;
    float score = -INFINITY;
    if (row >= 0) {
        const int nb = cols >> 5;
        const size_t row_bytes = (size_t) nb * 34;
        const uint8_t * wr0 = w_q8 + (size_t) row * row_bytes;
        const float * xr = x + (size_t) t * cols;
        const int e0 = lane * 4;
        const int blk = e0 >> 5;
        const int off = e0 & 31;
        float acc = 0.f;
        for (int c = 0; c < cols; c += 128) {
            if (c + e0 < cols) {
                const float4 xv = *reinterpret_cast<const float4 *>(xr + c + e0);
                const uint8_t * wr = wr0 + (size_t) ((c >> 5) + blk) * 34;
                const uint q = unaligned_uint4(wr + 2 + off);
                const int8_t * qq = reinterpret_cast<const int8_t *>(&q);
                const float dot = fmaf(qq[3], xv.w, fmaf(qq[2], xv.z, fmaf(qq[1], xv.y, (float) qq[0] * xv.x)));
                acc = fmaf(dot, load_f16_scale(wr), acc);
            }
        }
        score = warp_sum(acc);
    }
    if (lane == 0) {
        bv[warp] = score;
        bi[warp] = row;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = -INFINITY;
        int best_row = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int r = bi[w];
            float v = bv[w];
            if (r >= 0 && (v > best || (v == best && (best_row < 0 || r < best_row)))) {
                best = v;
                best_row = r;
            }
        }
        if (best_row >= 0) {
            atomicMax(best_keys + t, sample_key(best, best_row));
        }
    }
}

static int * g_screen2_cands = nullptr;
static size_t g_screen2_cands_cap = 0;

extern "C" int lk_q8_screen2_argmax(const float * x, const uint8_t * w_q8, const uint32_t * codes, const void * scales_f16,
                                    int m, int cols, int rows, unsigned long long * out_keys) {
    if (trace_enabled()) trace_pending("lk_q8_screen2_argmax");
    if (m <= 0 || m > 4 || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
    work_stream();
    size_t need_cands = (size_t) m * SCREEN2_CANDS;
    if (need_cands > g_screen2_cands_cap || !g_screen2_cands) {
        if (g_screen2_cands) cudaFree(g_screen2_cands);
        size_t cap = need_cands < 4096 ? 4096 : need_cands;
        CHECK(cudaMalloc(&g_screen2_cands, cap * sizeof(int)));
        g_screen2_cands_cap = cap;
    }
    const int nb64 = cols >> 6;
    size_t smem = (size_t) ((m * cols + 15) & ~15) + (size_t) m * nb64 * (sizeof(float) + sizeof(int));
    if (m == 1)      k_q8_screen2_topk<1><<<SCREEN2_BLOCKS, 256, smem, g_stream>>>(x, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands);
    else if (m == 2) k_q8_screen2_topk<2><<<SCREEN2_BLOCKS, 256, smem, g_stream>>>(x, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands);
    else if (m == 3) k_q8_screen2_topk<3><<<SCREEN2_BLOCKS, 256, smem, g_stream>>>(x, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands);
    else             k_q8_screen2_topk<4><<<SCREEN2_BLOCKS, 256, smem, g_stream>>>(x, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands);
    CHECK(cudaGetLastError());

    dim3 rgrid((SCREEN2_CANDS + 7) / 8, m);
    k_q8_0_rescore_argmax<<<rgrid, 256, 0, g_stream>>>(x, w_q8, g_screen2_cands, SCREEN2_CANDS, cols, out_keys);
    CHECK(cudaGetLastError());
    return 0;
}

// ============================================================================
// DeepSeek-V4.1-Flash (`deepseek41`) kernels (sm_86 & sm_120a compatible)
// ============================================================================

__global__ void k_rope_tail_yarn(
    const float * __restrict__ x, const int * __restrict__ pos, float * __restrict__ out,
    int n_tokens, int n_heads, int head_dim, int rot_dim,
    float freq_base, float freq_scale, float ext_factor,
    float low, float high, float sin_sign)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_tokens * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int) (idx % head_dim);
    int nope = head_dim - rot_dim;
    if (d < nope) {
        out[idx] = x[idx];
        return;
    }
    int t = (int) (idx / ((size_t) n_heads * head_dim));
    int r = d - nope;
    int p = r >> 1;
    int is_hi = r & 1;
    size_t base = idx - is_hi;
    float inv_freq = powf(freq_base, -(float)(2 * p) / (float) rot_dim);
    float theta_extrap = (float) pos[t] * inv_freq;
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.f) {
        float y = ((float) p - low) / fmaxf(high - low, 0.001f);
        float ramp = (1.f - fminf(fmaxf(y, 0.f), 1.f)) * ext_factor;
        theta = theta_interp * (1.f - ramp) + theta_extrap * ramp;
    }
    float c = cosf(theta);
    float s = sinf(theta) * sin_sign;
    float x0 = x[base];
    float x1 = x[base + 1];
    out[idx] = is_hi ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
}

extern "C" int lk_rope_tail_yarn(
    const float * x, const int * pos, float * out, int n_tokens, int n_heads, int head_dim, int rot_dim,
    float freq_base, float freq_scale, float ext_factor, float beta_fast, float beta_slow, int n_ctx_orig, int inverse)
{
    if (trace_enabled()) trace_pending("lk_rope_tail_yarn");
    size_t total = (size_t) n_tokens * n_heads * head_dim;
    if (total == 0) return 0;
    float low = 0.f, high = 0.f;
    if (ext_factor != 0.f && n_ctx_orig > 0) {
        const float two_pi = 6.28318530717958647692f;
        float inv_2ln = 1.f / (2.f * logf(freq_base));
        low  = floorf((float) rot_dim * logf((float) n_ctx_orig / (beta_fast * two_pi)) * inv_2ln);
        high = ceilf ((float) rot_dim * logf((float) n_ctx_orig / (beta_slow * two_pi)) * inv_2ln);
        if (low < 0.f) low = 0.f;
        if (high > (float)(rot_dim - 1)) high = (float)(rot_dim - 1);
    }
    float sin_sign = inverse ? -1.f : 1.f;
    k_rope_tail_yarn<<<(unsigned int) ((total + 255) / 256), 256, 0, g_stream>>>(
        x, pos, out, n_tokens, n_heads, head_dim, rot_dim,
        freq_base, freq_scale, ext_factor, low, high, sin_sign);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_dsv41_hc_mixes(
    const float * __restrict__ mixes, const float * __restrict__ scale, const float * __restrict__ base,
    float * __restrict__ pre, float * __restrict__ post, float * __restrict__ comb,
    int n_tokens, int hc, float eps, int sinkhorn_iters)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    int mdim = (2 + hc) * hc;
    const float * mr = mixes + (size_t) t * mdim;
    float s_pre = scale[0], s_post = scale[1], s_comb = scale[2];
    for (int h = 0; h < hc; ++h) {
        float vp = mr[h] * s_pre + base[h];
        pre[(size_t) t * hc + h] = 1.f / (1.f + expf(-vp)) + eps;
        float vo = mr[hc + h] * s_post + base[hc + h];
        post[(size_t) t * hc + h] = 2.f / (1.f + expf(-vo));
    }
    float c[64];
    for (int src = 0; src < hc; ++src) {
        float mx = -INFINITY;
        for (int dst = 0; dst < hc; ++dst) {
            int idx = 2 * hc + src * hc + dst;
            float v = mr[idx] * s_comb + base[idx];
            c[src * hc + dst] = v;
            if (v > mx) mx = v;
        }
        float rsum = 0.f;
        for (int dst = 0; dst < hc; ++dst) {
            float e = expf(c[src * hc + dst] - mx);
            c[src * hc + dst] = e;
            rsum += e;
        }
        float inv = 1.f / rsum;
        for (int dst = 0; dst < hc; ++dst) {
            c[src * hc + dst] = c[src * hc + dst] * inv + eps;
        }
    }
    // NormCols, then (sinkhorn_iters - 1) x (NormRows -> NormCols)
    for (int dst = 0; dst < hc; ++dst) {
        float csum = eps;
        for (int src = 0; src < hc; ++src) csum += c[src * hc + dst];
        float inv = 1.f / csum;
        for (int src = 0; src < hc; ++src) c[src * hc + dst] *= inv;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int src = 0; src < hc; ++src) {
            float rsum = eps;
            for (int dst = 0; dst < hc; ++dst) rsum += c[src * hc + dst];
            float inv = 1.f / rsum;
            for (int dst = 0; dst < hc; ++dst) c[src * hc + dst] *= inv;
        }
        for (int dst = 0; dst < hc; ++dst) {
            float csum = eps;
            for (int src = 0; src < hc; ++src) csum += c[src * hc + dst];
            float inv = 1.f / csum;
            for (int src = 0; src < hc; ++src) c[src * hc + dst] *= inv;
        }
    }
    float * out_c = comb + (size_t) t * hc * hc;
    for (int i = 0; i < hc * hc; ++i) out_c[i] = c[i];
}

extern "C" int lk_dsv41_hc_mixes(
    const float * mixes, const float * scale, const float * base,
    float * pre, float * post, float * comb, int n_tokens, int hc, float eps, int sinkhorn_iters)
{
    if (trace_enabled()) trace_pending("lk_dsv41_hc_mixes");
    if (n_tokens <= 0 || hc <= 0 || hc > 8) return -1;
    k_dsv41_hc_mixes<<<(n_tokens + 63) / 64, 64, 0, g_stream>>>(
        mixes, scale, base, pre, post, comb, n_tokens, hc, eps, sinkhorn_iters);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_dsv41_hc_post(
    const float * __restrict__ x, const float * __restrict__ residual,
    const float * __restrict__ post, const float * __restrict__ comb,
    float * __restrict__ out, int n_tokens, int hc, int d)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_tokens * hc * d;
    if (idx >= total) return;
    int j = (int) (idx % d);
    int rem = (int) (idx / d);
    int dst = rem % hc;
    int t = rem / hc;
    float acc = x[(size_t) t * d + j] * post[(size_t) t * hc + dst];
    const float * ct = comb + (size_t) t * hc * hc;
    const float * rt = residual + (size_t) t * hc * d + j;
    for (int src = 0; src < hc; ++src) {
        acc = fmaf(rt[(size_t) src * d], ct[src * hc + dst], acc);
    }
    out[idx] = acc;
}

extern "C" int lk_dsv41_hc_post(
    const float * x, const float * residual, const float * post, const float * comb,
    float * out, int n_tokens, int hc, int d)
{
    if (trace_enabled()) trace_pending("lk_dsv41_hc_post");
    size_t total = (size_t) n_tokens * hc * d;
    if (total == 0) return 0;
    k_dsv41_hc_post<<<(unsigned int) ((total + 255) / 256), 256, 0, g_stream>>>(
        x, residual, post, comb, out, n_tokens, hc, d);
    CHECK(cudaGetLastError());
    return 0;
}

// One warp per (token, head); supports head_dim up to 1024 (32 elems/lane) with
// single-pass online softmax + attention sink over [raw sliding window | comp_sel].
__global__ void k_dsv41_attention(
    const float * __restrict__ q,
    const void * __restrict__ raw_kc, int raw_fp16,
    const void * __restrict__ comp_kc, int comp_fp16, int comp_stride,
    const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, int n_seqs,
    const int * __restrict__ tables, int max_blocks, int block_size,
    int n_heads, int head_dim, float scale, int window,
    const int * __restrict__ comp_sel, const int * __restrict__ comp_nsel, int max_comp_sel,
    int n_tokens, float * __restrict__ out)
{
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    int tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tokens) return;

    // Locate (seq, pos) for flat token `tok`
    int seq = 0;
    while (seq + 1 < n_seqs && cu_seqlens[seq + 1] <= tok) ++seq;
    int qs = cu_seqlens[seq];
    int qe = cu_seqlens[seq + 1];
    int pos = seq_lens[seq] - (qe - qs) + (tok - qs);

    int lo = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    int n_raw = pos - lo + 1;
    const int * tbl = tables + (size_t) seq * max_blocks;

    float q_reg[32];
    float acc[32];
    int n_elem = (head_dim + 31) >> 5;
    const float * qr = q + (size_t) (tok * n_heads + h) * head_dim;
    for (int e = 0; e < n_elem; ++e) {
        int d = e * 32 + lane;
        q_reg[e] = (d < head_dim) ? qr[d] : 0.f;
        acc[e] = 0.f;
    }

    float m_cur = sinks[h];
    float l_cur = 1.f;

    const float * raw_f32 = reinterpret_cast<const float *>(raw_kc);
    const __half * raw_f16 = reinterpret_cast<const __half *>(raw_kc);
    for (int i = 0; i < n_raw; ++i) {
        int p = lo + i;
        int slot = tbl[p / block_size] * block_size + (p % block_size);
        float k_reg[32];
        float dot = 0.f;
        size_t base = (size_t) slot * head_dim;
        for (int e = 0; e < n_elem; ++e) {
            int d = e * 32 + lane;
            float kv = 0.f;
            if (d < head_dim) {
                kv = raw_fp16 ? __half2float(raw_f16[base + d]) : raw_f32[base + d];
            }
            k_reg[e] = kv;
            dot = fmaf(q_reg[e], kv, dot);
        }
        float score = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_cur, score);
        float alpha = expf(m_cur - m_new);
        float pv = expf(score - m_new);
        l_cur = l_cur * alpha + pv;
        for (int e = 0; e < n_elem; ++e) {
            acc[e] = fmaf(acc[e], alpha, pv * k_reg[e]);
        }
        m_cur = m_new;
    }

    if (comp_kc != nullptr && comp_nsel != nullptr && max_comp_sel > 0) {
        int n_comp = comp_nsel[tok];
        const int * cslots = comp_sel + (size_t) tok * max_comp_sel;
        const float * comp_f32 = reinterpret_cast<const float *>(comp_kc);
        const __half * comp_f16 = reinterpret_cast<const __half *>(comp_kc);
        for (int i = 0; i < n_comp; ++i) {
            int slot = cslots[i];
            float k_reg[32];
            float dot = 0.f;
            size_t base = (size_t) slot * comp_stride;
            for (int e = 0; e < n_elem; ++e) {
                int d = e * 32 + lane;
                float kv = 0.f;
                if (d < head_dim) {
                    kv = comp_fp16 ? __half2float(comp_f16[base + d]) : comp_f32[base + d];
                }
                k_reg[e] = kv;
                dot = fmaf(q_reg[e], kv, dot);
            }
            float score = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
            float m_new = fmaxf(m_cur, score);
            float alpha = expf(m_cur - m_new);
            float pv = expf(score - m_new);
            l_cur = l_cur * alpha + pv;
            for (int e = 0; e < n_elem; ++e) {
                acc[e] = fmaf(acc[e], alpha, pv * k_reg[e]);
            }
            m_cur = m_new;
        }
    }

    float inv_l = 1.f / l_cur;
    float * orow = out + (size_t) (tok * n_heads + h) * head_dim;
    for (int e = 0; e < n_elem; ++e) {
        int d = e * 32 + lane;
        if (d < head_dim) orow[d] = acc[e] * inv_l;
    }
}

extern "C" int lk_dsv41_attention(
    const float * q, const void * raw_kc, int raw_fp16,
    const void * comp_kc, int comp_fp16, int comp_stride,
    const float * sinks, const int * cu_seqlens, const int * seq_lens, int n_seqs,
    const int * tables, int max_blocks, int block_size,
    int n_heads, int head_dim, float scale, int window,
    const int * comp_sel, const int * comp_nsel, int max_comp_sel,
    int n_tokens, float * out)
{
    if (trace_enabled()) trace_pending("lk_dsv41_attention");
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim > 1024) return -1;
    int warps = 8;
    dim3 grid((n_heads + warps - 1) / warps, n_tokens);
    k_dsv41_attention<<<grid, 32 * warps, 0, g_stream>>>(
        q, raw_kc, raw_fp16, comp_kc, comp_fp16, comp_stride,
        sinks, cu_seqlens, seq_lens, n_seqs,
        tables, max_blocks, block_size,
        n_heads, head_dim, scale, window,
        comp_sel, comp_nsel, max_comp_sel,
        n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ============================================================================
// STQ-Trellis PAIR1 (pair1-w16-v1, Basalt experts.layout v8, types 192..=212)
// ============================================================================

struct LkPair1Params {
    uint32_t mult;
    uint32_t rot;
    uint32_t mask0;
    uint32_t mask1;
};

__constant__ LkPair1Params c_pair1_params[21] = {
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

__device__ __forceinline__ float pair1_half_sum_scaled(uint32_t masked) {
    __half2 h2 = *reinterpret_cast<const __half2 *>(&masked);
    __half sum = __hadd(__low2half(h2), __high2half(h2));
    return __half2float(__hmul(sum, __float2half(4096.0f)));
}

__device__ __forceinline__ void pair1_decode_cw(const uint32_t * s_w, int j, int rate_n, int nw,
                                                const LkPair1Params & p, float & w0, float & w1) {
    int e = ((2 * j + 2) * rate_n) >> 4;
    int hi = (e - 1) / 32;
    int lo = (hi + nw - 1) % nw;
    uint64_t v64 = ((uint64_t) s_w[lo] << 32) | (uint64_t) s_w[hi];
    uint32_t cw = (uint32_t) ((v64 >> ((hi + 1) * 32 - e)) & 0xFFFFu);
    uint32_t prod = cw * p.mult;
    uint32_t rprod = (prod << p.rot) | (prod >> (32u - p.rot));
    w0 = pair1_half_sum_scaled(prod & p.mask0);
    w1 = pair1_half_sum_scaled(rprod & p.mask1);
}

// Pre-Hadamard: xh[t, :] = H_128(suh_f16 * x[t, :])
__global__ void k_stq_hadamard_pre(const float * __restrict__ x, const __half * __restrict__ suh,
                                   float * __restrict__ xh, int k) {
    __shared__ float s[128];
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int idx = blk * 128 + tid;
    s[tid] = x[(size_t) t * k + idx] * __half2float(suh[idx]);
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        int partner = tid ^ step;
        float v = s[tid];
        float o = s[partner];
        __syncthreads();
        s[tid] = ((tid & step) == 0) ? (v + o) : (o - v);
        __syncthreads();
    }
    xh[(size_t) t * k + idx] = s[tid] * 0.0883883476f;
}

// Post-Hadamard: out[t, :] = svh_f16 * H_128(acc[t, :])
__global__ void k_stq_hadamard_post(const float * __restrict__ acc, const __half * __restrict__ svh,
                                    float * __restrict__ out, int n) {
    __shared__ float s[128];
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int idx = blk * 128 + tid;
    s[tid] = acc[(size_t) t * n + idx];
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        int partner = tid ^ step;
        float v = s[tid];
        float o = s[partner];
        __syncthreads();
        s[tid] = ((tid & step) == 0) ? (v + o) : (o - v);
        __syncthreads();
    }
    out[(size_t) t * n + idx] = (s[tid] * 0.0883883476f) * __half2float(svh[idx]);
}

// Fused PAIR1 decode GEMV for up to 8 tokens at a time:
// 1 block of 128 threads per 16-row output tile `nt`; thread `j` owns pair `j`.
__global__ void k_stq_pair1_gemv(const uint8_t * __restrict__ trellis, int rate_idx,
                                 const float * __restrict__ xh, float * __restrict__ acc,
                                 int m, int k, int n) {
    const int nt = blockIdx.x;
    const int j = threadIdx.x;
    const int it = k / 16;
    const int rate_n = 24 + 2 * rate_idx;
    const int nw = rate_n / 2;
    const LkPair1Params p = c_pair1_params[rate_idx];
    const int in_c = 2 * ((j / 4) & 3) + 8 * (j & 1);
    const int out_r = (j >> 4) + 8 * ((j >> 1) & 1);
    const int col_slot = in_c >> 1; // 0..7 unique per out_r

    __shared__ uint32_t s_w[32];
    __shared__ float s_red[16][8];

    float a[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) a[t] = 0.0f;

    const size_t base_nt = (size_t) (nt / 2) * (size_t) it * (size_t) (4 * rate_n)
                         + (size_t) (nt & 1) * (size_t) (2 * rate_n);
    const size_t step_kt = (size_t) (4 * rate_n);

    for (int kt = 0; kt < it; ++kt) {
        const uint8_t * tptr = trellis + base_nt + (size_t) kt * step_kt;
        if (j < nw) {
            s_w[j] = *reinterpret_cast<const uint32_t *>(tptr + 4 * j);
        }
        __syncthreads();
        float w0, w1;
        pair1_decode_cw(s_w, j, rate_n, nw, p, w0, w1);
        const int col0 = kt * 16 + in_c;
        for (int t = 0; t < m; ++t) {
            const float * xr = xh + (size_t) t * k + col0;
            a[t] = fmaf(w0, xr[0], fmaf(w1, xr[1], a[t]));
        }
        __syncthreads();
    }

    for (int t = 0; t < m; ++t) {
        s_red[out_r][col_slot] = a[t];
        __syncthreads();
        if (j < 16) {
            float sum = s_red[j][0] + s_red[j][1] + s_red[j][2] + s_red[j][3]
                      + s_red[j][4] + s_red[j][5] + s_red[j][6] + s_red[j][7];
            acc[(size_t) t * n + nt * 16 + j] = sum;
        }
        __syncthreads();
    }
}

// Dequantize PAIR1 inner tiles [n_rows, k] starting at tile row `nt0` to FP16 for cuBLAS TC prefill.
__global__ void k_stq_pair1_dequant_f16(const uint8_t * __restrict__ trellis, int rate_idx,
                                        __half * __restrict__ dst_f16, int k, int nt0) {
    const int nt_rel = blockIdx.x;
    const int nt = nt0 + nt_rel;
    const int kt = blockIdx.y;
    const int j = threadIdx.x;
    const int it = k / 16;
    const int rate_n = 24 + 2 * rate_idx;
    const int nw = rate_n / 2;
    const LkPair1Params p = c_pair1_params[rate_idx];

    __shared__ uint32_t s_w[32];
    const size_t off = ((size_t) (nt / 2) * (size_t) it + (size_t) kt) * (size_t) (4 * rate_n)
                     + (size_t) (nt & 1) * (size_t) (2 * rate_n);
    if (j < nw) {
        s_w[j] = *reinterpret_cast<const uint32_t *>(trellis + off + 4 * j);
    }
    __syncthreads();
    float w0, w1;
    pair1_decode_cw(s_w, j, rate_n, nw, p, w0, w1);
    const int in_c = 2 * ((j / 4) & 3) + 8 * (j & 1);
    const int out_r = (j >> 4) + 8 * ((j >> 1) & 1);
    const size_t row = (size_t) nt_rel * 16 + (size_t) out_r;
    const size_t col = (size_t) kt * 16 + (size_t) in_c;
    dst_f16[row * (size_t) k + col]     = __float2half(w0);
    dst_f16[row * (size_t) k + col + 1] = __float2half(w1);
}

static float * g_stq_xh = nullptr;
static size_t g_stq_xh_cap = 0;
static float * g_stq_acc = nullptr;
static size_t g_stq_acc_cap = 0;

static int ensure_stq_buf(float ** ptr, size_t * cap, size_t need) {
    if (*cap >= need) return 0;
    if (*ptr) {
        cudaStreamSynchronize(g_stream);
        cudaFree(*ptr);
    }
    *ptr = nullptr;
    *cap = 0;
    CHECK(cudaMalloc(ptr, need * sizeof(float)));
    *cap = need;
    return 0;
}

extern "C" int lk_cuda_stq_pair1_matvec(const uint8_t * trellis, int rate_idx,
                                        const uint8_t * suh_f16, const uint8_t * svh_f16,
                                        const float * x, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_stq_pair1_matvec");
    if (rate_idx < 0 || rate_idx >= 21 || m <= 0 || (k & 127) != 0 || (n & 127) != 0) return -1;
    std::lock_guard<std::mutex> tc_lock(g_tc_scratch_mu);

    int rc = ensure_stq_buf(&g_stq_xh, &g_stq_xh_cap, (size_t) m * (size_t) k);
    if (rc != 0) return rc;
    rc = ensure_stq_buf(&g_stq_acc, &g_stq_acc_cap, (size_t) m * (size_t) n);
    if (rc != 0) return rc;

    // 1. Pre-scale + Hadamard-128
    k_stq_hadamard_pre<<<dim3(k / 128, m), 128, 0, g_stream>>>(
        x, reinterpret_cast<const __half *>(suh_f16), g_stq_xh, k);
    CHECK(cudaGetLastError());

    // 2. Inner matmul: FP16 Tensor Core GEMM for m >= 16, fused tile GEMV for m < 16
    if (m >= 16) {
        cublasHandle_t h = get_cublas();
        if (!h) return 1;
        int max_m = (int) (TC_X_MAX_HALFS / (size_t) k);
        if (max_m < 1) max_m = 1;
        int chunk_m = m < max_m ? m : max_m;
        rc = ensure_tc_x((size_t) chunk_m * (size_t) k);
        if (rc != 0) return rc;
        int max_rows = (int) (TC_W_MAX_HALFS / (size_t) k);
        max_rows = (max_rows / 16) * 16;
        if (max_rows < 16) max_rows = 16;
        int chunk_rows = n < max_rows ? n : max_rows;
        rc = ensure_tc_w((size_t) chunk_rows * (size_t) k);
        if (rc != 0) return rc;
        const float alpha = 1.0f, beta = 0.0f;
        for (int n0 = 0; n0 < n; n0 += chunk_rows) {
            int nc = (n - n0 < chunk_rows) ? (n - n0) : chunk_rows;
            k_stq_pair1_dequant_f16<<<dim3(nc / 16, k / 16), 128, 0, g_stream>>>(
                trellis, rate_idx, g_tc_w_fp16, k, n0 / 16);
            CHECK(cudaGetLastError());
            for (int m0 = 0; m0 < m; m0 += chunk_m) {
                int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
                size_t x_elems = (size_t) mc * (size_t) k;
                k_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
                    g_stq_xh + (size_t) m0 * (size_t) k, g_tc_x_fp16, (int) x_elems);
                CHECK(cudaGetLastError());
                cublasStatus_t st = cublasGemmEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N,
                    nc, mc, k,
                    &alpha,
                    g_tc_w_fp16, CUDA_R_16F, k,
                    g_tc_x_fp16, CUDA_R_16F, k,
                    &beta,
                    g_stq_acc + (size_t) m0 * (size_t) n + n0, CUDA_R_32F, n,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) return 1;
            }
        }
    } else {
        for (int c = 0; c < m; c += 8) {
            int mc = (m - c < 8) ? (m - c) : 8;
            k_stq_pair1_gemv<<<n / 16, 128, 0, g_stream>>>(
                trellis, rate_idx, g_stq_xh + (size_t) c * (size_t) k,
                g_stq_acc + (size_t) c * (size_t) n, mc, k, n);
            CHECK(cudaGetLastError());
        }
    }

    // 3. Hadamard-128 + post-scale
    k_stq_hadamard_post<<<dim3(n / 128, m), 128, 0, g_stream>>>(
        g_stq_acc, reinterpret_cast<const __half *>(svh_f16), out, n);
    CHECK(cudaGetLastError());
    return 0;
}
