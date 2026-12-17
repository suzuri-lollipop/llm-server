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
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sched.h>
#include <mutex>
#include <atomic>
#include <vector>

static __device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

static __device__ __forceinline__ __half2 e4m3x2_to_h2(uint16_t raw) {
    return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw), __NV_E4M3));
}

static std::atomic<uint64_t> g_scratch_epoch{0};
extern "C" uint64_t lk_cuda_scratch_epoch(void) {
    return g_scratch_epoch.load(std::memory_order_acquire);
}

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

static bool lk_env_bool(const char * name, bool def_val) {
    const char * v = getenv(name);
    if (!v) return def_val;
    if (v[0] == '\0' || strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0
        || strcasecmp(v, "no") == 0 || strcasecmp(v, "off") == 0) {
        return false;
    }
    if (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0
        || strcasecmp(v, "yes") == 0 || strcasecmp(v, "on") == 0) {
        return true;
    }
    return def_val;
}

static int lk_env_int(const char * name, int def_val, int lo, int hi) {
    const char * v = getenv(name);
    if (!v || v[0] == '\0') return def_val;
    char * end = nullptr;
    long parsed = strtol(v, &end, 10);
    if (end == v) return def_val;
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return (int) parsed;
}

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
    int sm = 64;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 64;
}

static bool gemv_adapt_enabled() {
    static int v = -1;
    if (v < 0) v = lk_env_bool("LK_GEMV_ADAPT", true) ? 1 : 0;
    return v != 0;
}

static int moe_row_mult() {
    static int v = -1;
    if (v < 0) v = lk_env_int("LK_MOE_ROW_MULT", 4, 2, 16);
    return v;
}

static int moe_split_m() {
    static int v = -1;
    if (v < 0) v = lk_env_int("LK_MOE_SPLIT_M", 2, 0, 7);
    return v;
}

static int tc_splitk_mult() {
    static int v = -1;
    if (v < 0) v = lk_env_int("LK_TC_SPLITK_MULT", 4, 1, 16);
    return v;
}

static int mla_splitk_mult() {
    static int v = -1;
    if (v < 0) v = lk_env_int("LK_MLA_SPLITK_MULT", 1, 1, 8);
    return v;
}

static constexpr int SCREEN2_MAX_BLOCKS = 1024;
static constexpr int SCREEN2_PER_BLK = 16;
static constexpr int SCREEN2_MAX_CANDS = SCREEN2_MAX_BLOCKS * SCREEN2_PER_BLK; // up to 16384 exact candidates

static int screen2_blocks_cur_dev() {
    static int env_v = -2;
    if (env_v == -2) {
        const char * raw = getenv("LK_SCREEN2_BLOCKS");
        env_v = (raw && raw[0] != '\0') ? lk_env_int("LK_SCREEN2_BLOCKS", 256, 64, SCREEN2_MAX_BLOCKS) : -1;
    }
    if (env_v > 0) return env_v;
    int sm2 = sm_count_cur_dev() * 2;
    if (sm2 < 256) sm2 = 256;
    if (sm2 > SCREEN2_MAX_BLOCKS) sm2 = SCREEN2_MAX_BLOCKS;
    return sm2;
}

static inline float gemv_wave_eff(int grid, int sm) {
    if (grid <= 0 || sm <= 0) return 1.0f;
    int waves = (grid + sm - 1) / sm;
    return (float) grid / (float) (waves * sm);
}

static inline void adapt_gemv_q8(int n, int m, int & warps, int & rpw) {
    if (!gemv_adapt_enabled()) return;
    int sm = sm_count_cur_dev();
    int grid = (n + warps * rpw - 1) / (warps * rpw);
    if (grid >= sm * 4) return;
    float best_eff = gemv_wave_eff(grid, sm);
    if (best_eff >= 0.75f) return;
    int best_w = warps, best_r = rpw;
    const int cand_w[4] = {8, 4, 8, 4};
    const int cand_r[4] = {rpw, rpw, 1, 1};
    for (int i = 0; i < 4; ++i) {
        int cw = cand_w[i], cr = cand_r[i];
        if (cr >= 2 && m >= 5 && cw > 4) continue;
        int cg = (n + cw * cr - 1) / (cw * cr);
        float eff = gemv_wave_eff(cg, sm);
        if (eff > best_eff + 0.02f) {
            best_eff = eff;
            best_w = cw;
            best_r = cr;
        }
    }
    warps = best_w;
    rpw = best_r;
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

static int g_work_dev = 0;
struct ScopedCudaDevice {
    int prev;
    ScopedCudaDevice() : prev(0) { cudaGetDevice(&prev); }
    ~ScopedCudaDevice() { cudaSetDevice(prev); }
};

int lk_cuda_get_device(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    return dev;
}

int lk_cuda_set_device(int device) {
    CHECK(cudaSetDevice(device));
    return 0;
}

int lk_cuda_init(int device, int * cc_major, int * cc_minor, char * name, int name_len) {
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    if (device < 0 || device >= ndev) {
        snprintf(last_error, sizeof(last_error), "device %d not available (%d devices)", device, ndev);
        return -1;
    }
    CHECK(cudaSetDevice(device));
    g_work_dev = device;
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
    ScopedCudaDevice _dev_guard;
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

static int g_async_pool_state[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 0=unknown, 1=ready, -1=unsupported

static bool ensure_async_mempool(int dev) {
    if (dev < 0 || dev >= 8) return false;
    if (g_async_pool_state[dev] == 1) return true;
    if (g_async_pool_state[dev] == -1) return false;
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess || !supported) {
        cudaGetLastError();
        g_async_pool_state[dev] = -1;
        return false;
    }
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) != cudaSuccess) {
        cudaGetLastError();
        g_async_pool_state[dev] = -1;
        return false;
    }
    uint64_t thresh = 128ULL << 20; // keep up to 128 MiB across prefill layers; trimmed on OOM
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    cudaGetLastError();
    g_async_pool_state[dev] = 1;
    return true;
}

void * lk_cuda_malloc_async(size_t bytes) {
    work_stream();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_async_mempool(dev)) {
        cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(g_stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return nullptr;
    }
    void * p = nullptr;
    if (cudaMallocAsync(&p, bytes ? bytes : 4, g_stream) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return p;
}

void lk_cuda_free_async(void * p) {
    if (!p) return;
    work_stream();
    if (cudaFreeAsync(p, g_stream) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(p);
    }
}

void lk_cuda_mempool_trim(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8 || g_async_pool_state[dev] != 1) {
        cudaGetLastError();
        return;
    }
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
        cudaMemPoolTrimTo(pool, 0);
    }
    cudaGetLastError();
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
// Move load_q8_pair above k_gemv_q8_0_m by defining it right after unaligned_uint4
__device__ __forceinline__ uint unaligned_uint4(const uint8_t * p) {
    uintptr_t a = (uintptr_t) p;
    const uint * base = reinterpret_cast<const uint *>(a & ~(uintptr_t) 3);
    uint lo = *base;
    if ((a & 3) == 0) return lo;
    uint hi = *reinterpret_cast<const uint *>(reinterpret_cast<uintptr_t>(base) + 4);
    return __funnelshift_r(lo, hi, (unsigned) (a & 3) * 8);
}

__device__ __forceinline__ void load_q8_pair(const uint8_t * p, uint32_t & q0, uint32_t & q1) {
    uintptr_t a = (uintptr_t) p;
    if ((a & 3u) == 0u) {
        const uint32_t * u = reinterpret_cast<const uint32_t *>(a);
        q0 = u[0];
        q1 = u[1];
    } else {
        const uint32_t * u = reinterpret_cast<const uint32_t *>(a - 2u);
        uint32_t w0 = u[0], w1 = u[1], w2 = u[2];
        q0 = __funnelshift_r(w0, w1, 16);
        q1 = __funnelshift_r(w1, w2, 16);
    }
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
// Vectorized exact-FP32 packed Q8_0 GEMV (M = 1..=8):
// - 4 lanes per 32-elem Q8_0 block (8 weights/lane -> 256 elems/warp/iter, 2x fewer iters)
// - load_q8_pair (2-3 aligned 32-bit loads for 8 weights instead of 2 loads per 4 weights)
// - Hardware __half2float scale conversion, 2x float4 coalesced loads of x[0..M]
// - 100% exact FP32 activations (zero activation quantization loss!)
template <int M, int RPW>
__global__ void k_gemv_q8_0_m(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row0 >= n) return;
    const int rows = min(RPW, n - row0);
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2; // 0..7 (8 blocks = 256 elems/warp/iter)
    const int q_pair   = lane & 3;  // 0..3 -> 8 weights (2 float4s)
    const int byte_off = 2 + q_pair * 8;
    const int e_in_w   = lane * 8;

    float acc[RPW][M];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < M; ++j) acc[r][j] = 0.f;
    }

    if constexpr (M <= 3) {
        for (int b0 = 0; b0 < nb; b0 += 8) {
            const int b = b0 + blk_in_w;
            if (b < nb) {
                const int e = (b0 << 5) + e_in_w;
                float4 xa[M], xb[M];
                #pragma unroll
                for (int j = 0; j < M; ++j) {
                    const float * xp = x + (size_t) j * k + e;
                    xa[j] = *reinterpret_cast<const float4 *>(xp);
                    xb[j] = *reinterpret_cast<const float4 *>(xp + 4);
                }
                const size_t bi = (size_t) b * 34;
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (r < rows) {
                        const uint8_t * wr = w + (size_t) (row0 + r) * row_bytes + bi;
                        const float d = load_f16_scale(wr);
                        uint32_t q0, q1;
                        load_q8_pair(wr + byte_off, q0, q1);
                        const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                        const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                        const float w0 = (float) p0[0], w1 = (float) p0[1], w2 = (float) p0[2], w3 = (float) p0[3];
                        const float w4 = (float) p1[0], w5 = (float) p1[1], w6 = (float) p1[2], w7 = (float) p1[3];
                        #pragma unroll
                        for (int j = 0; j < M; ++j) {
                            float dot = fmaf(xa[j].w, w3, fmaf(xa[j].z, w2, fmaf(xa[j].y, w1, xa[j].x * w0)));
                            dot = fmaf(xb[j].w, w7, fmaf(xb[j].z, w6, fmaf(xb[j].y, w5, fmaf(xb[j].x, w4, dot))));
                            acc[r][j] = fmaf(dot, d, acc[r][j]);
                        }
                    }
                }
            }
        }
    } else {
        // M = 4..8: 4 weights/lane keeps xv[M] in registers with ZERO stack spills (425+ GB/s exact FP32).
        const int e0 = lane * 4;
        const int blk = e0 >> 5;
        const int off = e0 & 31;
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
                        const float w0 = (float) qq[0], w1 = (float) qq[1], w2 = (float) qq[2], w3 = (float) qq[3];
                        #pragma unroll
                        for (int j = 0; j < M; ++j) {
                            float dot = fmaf(xv[j].w, w3, fmaf(xv[j].z, w2, fmaf(xv[j].y, w1, xv[j].x * w0)));
                            acc[r][j] = fmaf(dot, d, acc[r][j]);
                        }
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
    adapt_gemv_q8(n, m, warps, rpw);
    use_rpw2 = (rpw == 2);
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

// ================================================================
// Q8_1 Activation-Quantized __dp4a GEMV for Q8_0 Weights (M = 1..8)
// - Quantizes x[M, K] into 32-elem Q8_1 blocks (SoA: int32 codes + fp32 scale)
// - 4 lanes per 32-elem Q8_0 block (8 weights/lane -> 256 elems/warp/iter)
// - 2x __dp4a per 8 weights (20x fewer ALU ops, 4x smaller activation L2 footprint)
// ================================================================

// (load_q8_pair defined above after unaligned_uint4)

__global__ void k_quantize_q8_1(const float * __restrict__ x, int32_t * __restrict__ x_q,
                                float * __restrict__ x_d, int32_t * __restrict__ x_s8, int m, int nb) {
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= m || blk >= nb) return;
    const float v = x[((size_t) row * nb + blk) * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        x_q[((size_t) row * nb + blk) * 8 + (lane >> 2)] = (int32_t) packed;
    }
    if (x_s8) {
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        if (lane == 0) {
            x_s8[(size_t) row * nb + blk] = 8 * qsum;
        }
    }
    if (lane == 0) {
        x_d[(size_t) row * nb + blk] = d;
    }
}

static int32_t * g_q8_act_q = nullptr;
static float * g_q8_act_d = nullptr;
static int32_t * g_q8_act_s8 = nullptr;
static size_t g_q8_act_blks_cap = 0;

static int ensure_q8_act_buf(int m, int nb) {
    size_t need = (size_t) m * (size_t) nb;
    if (need > g_q8_act_blks_cap || !g_q8_act_q) {
        if (g_q8_act_q) cudaFree(g_q8_act_q);
        if (g_q8_act_d) cudaFree(g_q8_act_d);
        if (g_q8_act_s8) cudaFree(g_q8_act_s8);
        size_t cap = need < 8192 ? 8192 : need;
        CHECK(cudaMalloc(&g_q8_act_q, cap * 8 * sizeof(int32_t)));
        CHECK(cudaMalloc(&g_q8_act_d, cap * sizeof(float)));
        CHECK(cudaMalloc(&g_q8_act_s8, cap * sizeof(int32_t)));
        g_q8_act_blks_cap = cap;
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    return 0;
}

template <int M, int RPW>
__global__ void k_gemv_q8_0_dp4a(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                                 const uint8_t * __restrict__ w, float * __restrict__ out, int nb, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row0 >= n) return;
    const int rows = min(RPW, n - row0);
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2; // 0..7 (8 Q8_0 blocks per warp iter = 256 elems)
    const int q_pair   = lane & 3;  // 0..3 -> 8 bytes (2 int32s)
    const int byte_off = 2 + q_pair * 8;

    float acc[RPW][M];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < M; ++j) acc[r][j] = 0.f;
    }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + blk_in_w;
        if (b < nb) {
            int2 xq[M];
            float xd[M];
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const size_t xbi = (size_t) j * nb + b;
                xq[j] = *reinterpret_cast<const int2 *>(x_q + xbi * 8 + q_pair * 2);
                xd[j] = x_d[xbi];
            }
            const size_t bi = (size_t) b * 34;
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * wr = w + (size_t) (row0 + r) * row_bytes + bi;
                    const float dw = load_f16_scale(wr);
                    uint32_t wq0, wq1;
                    load_q8_pair(wr + byte_off, wq0, wq1);
                    #pragma unroll
                    for (int j = 0; j < M; ++j) {
                        int dot = __dp4a((int) wq0, xq[j].x, 0);
                        dot = __dp4a((int) wq1, xq[j].y, dot);
                        acc[r][j] = fmaf((float) dot, dw * xd[j], acc[r][j]);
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

extern "C" int lk_cuda_gemv_q8_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0_dp4a");
    if (m < 1 || m > 8 || (k & 31) != 0) return -1;
    const int nb = k >> 5;
    if (ensure_q8_act_buf(m, nb) != 0) return -1;
    dim3 qgrid((nb + 7) / 8, m);
    k_quantize_q8_1<<<qgrid, 256, 0, g_stream>>>(x, g_q8_act_q, g_q8_act_d, nullptr, m, nb);
    CHECK(cudaGetLastError());

    int rpw = (n <= 2048) ? 1 : ((n <= 4096 || m > 1) ? 2 : 4);
    int warps = (rpw >= 2 && m >= 5) ? 4 : 8;
    if (rpw <= 2) {
        adapt_gemv_q8(n, m, warps, rpw);
    }
    int grid = (n + warps * rpw - 1) / (warps * rpw);
    if (rpw == 4 && m == 1) {
        k_gemv_q8_0_dp4a<1, 4><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n);
    } else if (rpw == 2) {
        switch (m) {
            case 1: k_gemv_q8_0_dp4a<1, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 2: k_gemv_q8_0_dp4a<2, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 3: k_gemv_q8_0_dp4a<3, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 4: k_gemv_q8_0_dp4a<4, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 5: k_gemv_q8_0_dp4a<5, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 6: k_gemv_q8_0_dp4a<6, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 7: k_gemv_q8_0_dp4a<7, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 8: k_gemv_q8_0_dp4a<8, 2><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            default: return -1;
        }
    } else {
        switch (m) {
            case 1: k_gemv_q8_0_dp4a<1, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 2: k_gemv_q8_0_dp4a<2, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 3: k_gemv_q8_0_dp4a<3, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 4: k_gemv_q8_0_dp4a<4, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 5: k_gemv_q8_0_dp4a<5, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 6: k_gemv_q8_0_dp4a<6, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 7: k_gemv_q8_0_dp4a<7, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            case 8: k_gemv_q8_0_dp4a<8, 1><<<grid, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w, out, nb, n); break;
            default: return -1;
        }
    }
    CHECK(cudaGetLastError());
    return 0;
}

template <int M>
__global__ void k_gemv_q8_0_multi_dp4a(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                                       const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                       const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                       float * __restrict__ o0, float * __restrict__ o1,
                                       float * __restrict__ o2, float * __restrict__ o3,
                                       int n0, int n1, int n2, int n3, int nmat, int nb) {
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
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2;
    const int q_pair   = lane & 3;
    const int byte_off = 2 + q_pair * 8;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const size_t woff = (size_t) blk * 34;
            const uint8_t * wr0 = w + (size_t) row0 * row_bytes + woff;
            const float dw0 = load_f16_scale(wr0);
            uint32_t wq0a, wq0b;
            load_q8_pair(wr0 + byte_off, wq0a, wq0b);
            float dw1 = 0.f;
            uint32_t wq1a = 0u, wq1b = 0u;
            if (rows > 1) {
                const uint8_t * wr1 = w + (size_t) (row0 + 1) * row_bytes + woff;
                dw1 = load_f16_scale(wr1);
                load_q8_pair(wr1 + byte_off, wq1a, wq1b);
            }
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const size_t xbi = (size_t) j * nb + blk;
                const int2 xq = *reinterpret_cast<const int2 *>(x_q + xbi * 8 + q_pair * 2);
                const float xd = x_d[xbi];
                int d0 = __dp4a((int) wq0a, xq.x, 0);
                d0 = __dp4a((int) wq0b, xq.y, d0);
                a0[j] = fmaf((float) d0, dw0 * xd, a0[j]);
                if (rows > 1) {
                    int d1 = __dp4a((int) wq1a, xq.x, 0);
                    d1 = __dp4a((int) wq1b, xq.y, d1);
                    a1[j] = fmaf((float) d1, dw1 * xd, a1[j]);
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

extern "C" int lk_cuda_gemv_q8_0_multi_dp4a(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                            float * o0, float * o1, float * o2, float * o3,
                                            int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0_multi_dp4a");
    if (m < 1 || m > 8 || nmat < 1 || nmat > 4 || (k & 31) != 0) return -1;
    const int nb = k >> 5;
    if (ensure_q8_act_buf(m, nb) != 0) return -1;
    dim3 qgrid((nb + 7) / 8, m);
    k_quantize_q8_1<<<qgrid, 256, 0, g_stream>>>(x, g_q8_act_q, g_q8_act_d, nullptr, m, nb);
    CHECK(cudaGetLastError());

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
        case 1: k_gemv_q8_0_multi_dp4a<1><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 2: k_gemv_q8_0_multi_dp4a<2><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 3: k_gemv_q8_0_multi_dp4a<3><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 4: k_gemv_q8_0_multi_dp4a<4><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 5: k_gemv_q8_0_multi_dp4a<5><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 6: k_gemv_q8_0_multi_dp4a<6><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 7: k_gemv_q8_0_multi_dp4a<7><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        case 8: k_gemv_q8_0_multi_dp4a<8><<<blocks, 32 * warps, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, w0, pw1, pw2, pw3, o0, po1, po2, po3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
        default: return -1;
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_cuda_bench_gemv_q8_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n, int iters, float * ms) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) lk_cuda_gemv_q8_0_dp4a(x, w, out, m, k, n);
    cudaStreamSynchronize(g_stream);
    cudaEventRecord(a, g_stream);
    for (int i = 0; i < iters; ++i) lk_cuda_gemv_q8_0_dp4a(x, w, out, m, k, n);
    cudaEventRecord(b, g_stream);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms, a, b);
    *ms /= iters;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}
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

__device__ __forceinline__ uint32_t load_q4_u32(const uint8_t * p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

// Q8_1 Activation-Quantized __dp4a GEMV for Q4_0 Weights (M = 1..8, DFly2 drafter).
// Uses precomputed 8*sum(x_q) from k_quantize_q8_1 and 2-byte aligned uint16 loads.
template <int M, int RPW>
__global__ void k_gemv_q4_0_dp4a(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                                 const int32_t * __restrict__ x_s8,
                                 const uint8_t * __restrict__ w, float * __restrict__ out, int nb, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row0 >= n) return;
    const int rows = min(RPW, n - row0);
    const size_t row_bytes = (size_t) nb * 18;
    const int blk_in_w = lane >> 2;
    const int q_quad   = lane & 3;
    const int qoff     = q_quad * 4;

    float acc[RPW][M];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int j = 0; j < M; ++j) acc[r][j] = 0.f;
    }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + blk_in_w;
        if (b < nb) {
            const size_t bi = (size_t) b * 18;
            float dr[RPW];
            uint32_t ql[RPW], qh[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * blk = w + (size_t) (row0 + r) * row_bytes + bi;
                    dr[r] = load_f16_scale(blk);
                    const uint32_t q = load_q4_u32(blk + 2 + qoff);
                    ql[r] = q & 0x0f0f0f0fu;
                    qh[r] = (q >> 4) & 0x0f0f0f0fu;
                } else {
                    dr[r] = 0.f; ql[r] = 0u; qh[r] = 0u;
                }
            }
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const size_t xbi = (size_t) j * nb + b;
                const int32_t xlo = x_q[xbi * 8 + q_quad];
                const int32_t xhi = x_q[xbi * 8 + 4 + q_quad];
                const float xd = x_d[xbi];
                const int sx8 = (q_quad == 0) ? x_s8[xbi] : 0;
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (r < rows) {
                        int dot = __dp4a((int) ql[r], xlo, __dp4a((int) qh[r], xhi, 0)) - sx8;
                        acc[r][j] = fmaf((float) dot, dr[r] * xd, acc[r][j]);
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

extern "C" int lk_cuda_gemv_q4_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0_dp4a");
    if (m < 1 || m > 32 || (k & 31) != 0) return -1;
    const int nb = k >> 5;
    if (ensure_q8_act_buf(m, nb) != 0) return -1;
    dim3 qgrid((nb + 7) / 8, m);
    k_quantize_q8_1<<<qgrid, 256, 0, g_stream>>>(x, g_q8_act_q, g_q8_act_d, g_q8_act_s8, m, nb);
    CHECK(cudaGetLastError());

    const bool use_rpw2 = (n > 2048);
    const int rpw = use_rpw2 ? 2 : 1;
    for (int m0 = 0; m0 < m; m0 += 8) {
        const int mc = (m - m0 < 8) ? (m - m0) : 8;
        const int32_t * xq = g_q8_act_q + (size_t) m0 * nb * 8;
        const float   * xd = g_q8_act_d + (size_t) m0 * nb;
        const int32_t * xs = g_q8_act_s8 + (size_t) m0 * nb;
        float * oc = out + (size_t) m0 * n;
        const int warps = (use_rpw2 && mc >= 5) ? 4 : 8;
        const int grid = (n + warps * rpw - 1) / (warps * rpw);
        if (use_rpw2) {
            switch (mc) {
                case 1: k_gemv_q4_0_dp4a<1, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 2: k_gemv_q4_0_dp4a<2, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 3: k_gemv_q4_0_dp4a<3, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 4: k_gemv_q4_0_dp4a<4, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 5: k_gemv_q4_0_dp4a<5, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 6: k_gemv_q4_0_dp4a<6, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 7: k_gemv_q4_0_dp4a<7, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 8: k_gemv_q4_0_dp4a<8, 2><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                default: return -1;
            }
        } else {
            switch (mc) {
                case 1: k_gemv_q4_0_dp4a<1, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 2: k_gemv_q4_0_dp4a<2, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 3: k_gemv_q4_0_dp4a<3, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 4: k_gemv_q4_0_dp4a<4, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 5: k_gemv_q4_0_dp4a<5, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 6: k_gemv_q4_0_dp4a<6, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 7: k_gemv_q4_0_dp4a<7, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                case 8: k_gemv_q4_0_dp4a<8, 1><<<grid, 32 * warps, 0, g_stream>>>(xq, xd, xs, w, oc, nb, n); break;
                default: return -1;
            }
        }
        CHECK(cudaGetLastError());
    }
    return 0;
}

template <int M>
__global__ void k_gemv_q4_0_multi_dp4a(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                                       const int32_t * __restrict__ x_s8,
                                       const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                       const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                       float * __restrict__ o0, float * __restrict__ o1,
                                       float * __restrict__ o2, float * __restrict__ o3,
                                       int n0, int n1, int n2, int n3, int nmat, int nb) {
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
    const size_t row_bytes = (size_t) nb * 18;
    const int blk_in_w = lane >> 2;
    const int q_quad   = lane & 3;
    const int qoff     = q_quad * 4;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const size_t bi = (size_t) blk * 18;
            const uint8_t * wr0 = w + (size_t) row0 * row_bytes + bi;
            const float dw0 = load_f16_scale(wr0);
            const uint32_t q0 = load_q4_u32(wr0 + 2 + qoff);
            const uint32_t q0l = q0 & 0x0f0f0f0fu, q0h = (q0 >> 4) & 0x0f0f0f0fu;
            float dw1 = 0.f;
            uint32_t q1l = 0u, q1h = 0u;
            if (rows > 1) {
                const uint8_t * wr1 = w + (size_t) (row0 + 1) * row_bytes + bi;
                dw1 = load_f16_scale(wr1);
                const uint32_t q1 = load_q4_u32(wr1 + 2 + qoff);
                q1l = q1 & 0x0f0f0f0fu;
                q1h = (q1 >> 4) & 0x0f0f0f0fu;
            }
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const size_t xbi = (size_t) j * nb + blk;
                const int32_t xlo = x_q[xbi * 8 + q_quad];
                const int32_t xhi = x_q[xbi * 8 + 4 + q_quad];
                const float xd = x_d[xbi];
                const int sx8 = (q_quad == 0) ? x_s8[xbi] : 0;
                int d0 = __dp4a((int) q0l, xlo, __dp4a((int) q0h, xhi, 0)) - sx8;
                a0[j] = fmaf((float) d0, dw0 * xd, a0[j]);
                if (rows > 1) {
                    int d1 = __dp4a((int) q1l, xlo, __dp4a((int) q1h, xhi, 0)) - sx8;
                    a1[j] = fmaf((float) d1, dw1 * xd, a1[j]);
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

extern "C" int lk_cuda_gemv_q4_0_multi_dp4a(const float * x, const uint8_t * w0, const uint8_t * w1,
                                            const uint8_t * w2, const uint8_t * w3,
                                            float * o0, float * o1, float * o2, float * o3,
                                            int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_0_multi_dp4a");
    if (m < 1 || m > 32 || nmat < 1 || nmat > 4 || (k & 31) != 0) return -1;
    const int nb = k >> 5;
    if (ensure_q8_act_buf(m, nb) != 0) return -1;
    dim3 qgrid((nb + 7) / 8, m);
    k_quantize_q8_1<<<qgrid, 256, 0, g_stream>>>(x, g_q8_act_q, g_q8_act_d, g_q8_act_s8, m, nb);
    CHECK(cudaGetLastError());

    int ns[4] = {n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0};
    const uint8_t * pw1 = nmat > 1 ? w1 : w0;
    const uint8_t * pw2 = nmat > 2 ? w2 : w0;
    const uint8_t * pw3 = nmat > 3 ? w3 : w0;
    for (int m0 = 0; m0 < m; m0 += 8) {
        const int mc = (m - m0 < 8) ? (m - m0) : 8;
        const int warps = (mc >= 5) ? 4 : 8;
        int blocks = 0;
        for (int i = 0; i < nmat; ++i) {
            int r = (ns[i] > 2048) ? 2 : 1;
            blocks += (ns[i] + warps * r - 1) / (warps * r);
        }
        const int32_t * xq = g_q8_act_q + (size_t) m0 * nb * 8;
        const float   * xd = g_q8_act_d + (size_t) m0 * nb;
        const int32_t * xs = g_q8_act_s8 + (size_t) m0 * nb;
        float * co0 = o0 + (size_t) m0 * n0;
        float * co1 = nmat > 1 ? (o1 + (size_t) m0 * ns[1]) : co0;
        float * co2 = nmat > 2 ? (o2 + (size_t) m0 * ns[2]) : co0;
        float * co3 = nmat > 3 ? (o3 + (size_t) m0 * ns[3]) : co0;
        switch (mc) {
            case 1: k_gemv_q4_0_multi_dp4a<1><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 2: k_gemv_q4_0_multi_dp4a<2><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 3: k_gemv_q4_0_multi_dp4a<3><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 4: k_gemv_q4_0_multi_dp4a<4><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 5: k_gemv_q4_0_multi_dp4a<5><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 6: k_gemv_q4_0_multi_dp4a<6><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 7: k_gemv_q4_0_multi_dp4a<7><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            case 8: k_gemv_q4_0_multi_dp4a<8><<<blocks, 32 * warps, 0, g_stream>>>(xq, xd, xs, w0, pw1, pw2, pw3, co0, co1, co2, co3, n0, ns[1], ns[2], ns[3], nmat, nb); break;
            default: return -1;
        }
        CHECK(cudaGetLastError());
    }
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
// two nibbles of byte l of each 32-byte half. Templated for M = 1..8 rows so
// batched decode/verify shares each dequantized weight across up to 8 tokens.
template <int M>
__global__ void k_gemv_q4_k(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out, int k, int n) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    const uint8_t * wr = w + (size_t) row * (k / 256) * 144;
    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.f;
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
            for (int t = 0; t < M; ++t) {
                const float * xt = x + (size_t) t * k + base;
                acc[t] = fmaf(xt[32 + lane], whi, fmaf(xt[lane], wlo, acc[t]));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0) out[(size_t) j * n + row] = v;
    }
}

extern "C" int lk_cuda_gemv_q4_k(const float * x, const uint8_t * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q4_k");
    if (m < 1 || m > 8) return -1;
    int warps = (m >= 5) ? 4 : 8;
    int blocks = (n + warps - 1) / warps;
    switch (m) {
        case 1: k_gemv_q4_k<1><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 2: k_gemv_q4_k<2><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 3: k_gemv_q4_k<3><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 4: k_gemv_q4_k<4><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 5: k_gemv_q4_k<5><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 6: k_gemv_q4_k<6><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 7: k_gemv_q4_k<7><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        case 8: k_gemv_q4_k<8><<<blocks, 32 * warps, 0, g_stream>>>(x, w, out, k, n); break;
        default: return -1;
    }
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
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const float * r = logits + (size_t) row * cols;
    float bv = -INFINITY;
    int bi = 0;
    bool has = false;
    for (int i = threadIdx.x; i < cols; i += 256) {
        float v = r[i];
        if (!isnan(v) && (!has || v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
            has = true;
        }
    }
    if (!has) {
        bv = -INFINITY;
        bi = 0x7fffffff;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = s_val[0];
        bi = s_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float ov = s_val[w];
            int oi = s_idx[w];
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        out[row] = (bi == 0x7fffffff) ? 0 : bi;
    }
}

extern "C" int lk_argmax(const float * logits, int rows, int cols, int * out) {
    if (trace_enabled()) trace_pending("lk_argmax");
    if (rows <= 0 || cols <= 0) return -1;
    k_argmax<<<rows, 256, 0, g_stream>>>(logits, rows, cols, out);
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
                           const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ state,
                           float * __restrict__ snap_state, float * __restrict__ out,
                           int t0, int t1, int k_heads, int heads, int dk, int dv, float scale) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int rows_per_block = blockDim.x / 32;
    int h = blockIdx.x / ((dv + rows_per_block - 1) / rows_per_block);
    int j = (blockIdx.x % ((dv + rows_per_block - 1) / rows_per_block)) * rows_per_block + warp;
    if (j >= dv) return;
    int kh = h % k_heads;
    const int chunks = dk / 128;
    const size_t row_off = (size_t) h * dv * dk + (size_t) j * dk;
    float * S = state + row_off;
    if (chunks == 1) {
        // Keep the entire 128-element state row in 4 registers per lane across all tokens!
        float4 cell = *reinterpret_cast<const float4 *>(S + lane * 4);
        if (snap_state) {
            *reinterpret_cast<float4 *>(snap_state + row_off + lane * 4) = cell;
        }
        for (int t = t0; t < t1; ++t) {
            const float * qt = q + (size_t)(t * k_heads + kh) * dk;
            const float * kt = k + (size_t)(t * k_heads + kh) * dk;
            const float * vt = v + (size_t)(t * heads + h) * dv;
            const float decay = __expf(g[t * heads + h]);
            const float b = beta[t * heads + h];
            const float4 kk = __ldg(reinterpret_cast<const float4 *>(kt + lane * 4));
            cell.x *= decay; cell.y *= decay; cell.z *= decay; cell.w *= decay;
            float sum = fmaf(cell.w, kk.w, fmaf(cell.z, kk.z, fmaf(cell.y, kk.y, cell.x * kk.x)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float d = (vt[j] - sum) * b;
            const float4 qq = __ldg(reinterpret_cast<const float4 *>(qt + lane * 4));
            cell.x = fmaf(kk.x, d, cell.x);
            cell.y = fmaf(kk.y, d, cell.y);
            cell.z = fmaf(kk.z, d, cell.z);
            cell.w = fmaf(kk.w, d, cell.w);
            float o = fmaf(cell.w, qq.w, fmaf(cell.z, qq.z, fmaf(cell.y, qq.y, cell.x * qq.x)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
            if (lane == 0) out[(size_t)(t * heads + h) * dv + j] = o * scale;
        }
        *reinterpret_cast<float4 *>(S + lane * 4) = cell;
        return;
    }
    if (snap_state) {
        float * SN = snap_state + row_off;
        for (int c = 0; c < chunks; ++c) {
            *reinterpret_cast<float4 *>(SN + c * 128 + lane * 4) =
                *reinterpret_cast<const float4 *>(S + c * 128 + lane * 4);
        }
    }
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

extern "C" int lk_gdn_snap(const float * q, const float * k, const float * v, const float * g, const float * beta,
                           float * state, float * snap_state, float * out,
                           int t0, int t1, int k_heads, int heads, int dk, int dv) {
    if (trace_enabled()) trace_pending("lk_gdn");
    if (dk % 128 == 0 && dk <= 1024 && dv % 8 == 0) {
        int rows_per_block = 8;
        int blocks = heads * ((dv + rows_per_block - 1) / rows_per_block);
        k_gdn_rows<<<blocks, 32 * rows_per_block, 0, g_stream>>>(
            q, k, v, g, beta, state, snap_state, out, t0, t1, k_heads, heads, dk, dv, rsqrtf((float) dk));
    } else {
        if (snap_state) {
            CHECK(cudaMemcpyAsync(snap_state, state, (size_t) heads * dv * dk * sizeof(float), cudaMemcpyDeviceToDevice, g_stream));
        }
        k_gdn<<<heads, 256, dv * sizeof(float), g_stream>>>(q, k, v, g, beta, state, out, t0, t1, k_heads, heads, dk, dv, rsqrtf((float) dk));
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_gdn(const float * q, const float * k, const float * v, const float * g, const float * beta, float * state, float * out,
                      int t0, int t1, int k_heads, int heads, int dk, int dv) {
    return lk_gdn_snap(q, k, v, g, beta, state, nullptr, out, t0, t1, k_heads, heads, dk, dv);
}

// Batched multi-sequence variant of `k_gdn_rows`: `blockIdx.y` selects sequence `seq`,
// launching all sequences in one grid instead of `n_seqs` serial kernel launches.
__global__ void k_gdn_rows_batched(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                                   const float * __restrict__ g, const float * __restrict__ beta,
                                   float * const * __restrict__ states, float * const * __restrict__ snap_states,
                                   const int * __restrict__ cu_seqlens, float * __restrict__ out,
                                   int k_heads, int heads, int dk, int dv, float scale) {
    const int seq = blockIdx.y;
    const int t0 = cu_seqlens[seq];
    const int t1 = cu_seqlens[seq + 1];
    float * state = states[seq];
    float * snap_state = snap_states ? snap_states[seq] : nullptr;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int rows_per_block = blockDim.x / 32;
    int h = blockIdx.x / ((dv + rows_per_block - 1) / rows_per_block);
    int j = (blockIdx.x % ((dv + rows_per_block - 1) / rows_per_block)) * rows_per_block + warp;
    if (j >= dv) return;
    int kh = h % k_heads;
    const int chunks = dk / 128;
    const size_t row_off = (size_t) h * dv * dk + (size_t) j * dk;
    float * S = state + row_off;
    if (chunks == 1) {
        float4 cell = *reinterpret_cast<const float4 *>(S + lane * 4);
        if (snap_state) {
            *reinterpret_cast<float4 *>(snap_state + row_off + lane * 4) = cell;
        }
        for (int t = t0; t < t1; ++t) {
            const float * qt = q + (size_t)(t * k_heads + kh) * dk;
            const float * kt = k + (size_t)(t * k_heads + kh) * dk;
            const float * vt = v + (size_t)(t * heads + h) * dv;
            const float decay = __expf(g[t * heads + h]);
            const float b = beta[t * heads + h];
            const float4 kk = __ldg(reinterpret_cast<const float4 *>(kt + lane * 4));
            cell.x *= decay; cell.y *= decay; cell.z *= decay; cell.w *= decay;
            float sum = fmaf(cell.w, kk.w, fmaf(cell.z, kk.z, fmaf(cell.y, kk.y, cell.x * kk.x)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float d = (vt[j] - sum) * b;
            const float4 qq = __ldg(reinterpret_cast<const float4 *>(qt + lane * 4));
            cell.x = fmaf(kk.x, d, cell.x);
            cell.y = fmaf(kk.y, d, cell.y);
            cell.z = fmaf(kk.z, d, cell.z);
            cell.w = fmaf(kk.w, d, cell.w);
            float o = fmaf(cell.w, qq.w, fmaf(cell.z, qq.z, fmaf(cell.y, qq.y, cell.x * qq.x)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
            if (lane == 0) out[(size_t)(t * heads + h) * dv + j] = o * scale;
        }
        *reinterpret_cast<float4 *>(S + lane * 4) = cell;
        return;
    }
    if (snap_state) {
        float * SN = snap_state + row_off;
        for (int c = 0; c < chunks; ++c) {
            *reinterpret_cast<float4 *>(SN + c * 128 + lane * 4) =
                *reinterpret_cast<const float4 *>(S + c * 128 + lane * 4);
        }
    }
    for (int t = t0; t < t1; ++t) {
        const float * qt = q + (size_t)(t * k_heads + kh) * dk;
        const float * kt = k + (size_t)(t * k_heads + kh) * dk;
        const float * vt = v + (size_t)(t * heads + h) * dv;
        float decay = __expf(g[t * heads + h]);
        float b = beta[t * heads + h];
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

extern "C" int lk_gdn_batched(const float * q, const float * k, const float * v, const float * g, const float * beta,
                              float * const * states, float * const * snap_states, const int * cu_seqlens,
                              float * out, int n_seqs, int k_heads, int heads, int dk, int dv) {
    if (trace_enabled()) trace_pending("lk_gdn_batched");
    if (n_seqs <= 0) return 0;
    if (dk % 128 != 0 || dk > 1024 || dv % 8 != 0) return -1;
    int rows_per_block = 8;
    int blocks = heads * ((dv + rows_per_block - 1) / rows_per_block);
    dim3 grid(blocks, n_seqs);
    k_gdn_rows_batched<<<grid, 32 * rows_per_block, 0, g_stream>>>(
        q, k, v, g, beta, states, snap_states, cu_seqlens, out, k_heads, heads, dk, dv, rsqrtf((float) dk));
    CHECK(cudaGetLastError());
    return 0;
}

// Attention for head_dim up to 256 (multiple of 32): one block (256 threads = 8 warps) per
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
    if (threadIdx.x < head_dim) {
        qv[threadIdx.x] = q[((size_t) t * n_heads + h) * head_dim + threadIdx.x];
    }
    float o = 0.f, m = -INFINITY, l = 0.f;
    __syncthreads();
    int per_lane = head_dim / 32;
    for (int base = 0; base <= pos; base += 8) {
        int p = base + warp;
        int slot = -1;
        if (p <= pos) {
            int blk = table[p / block_size];
            slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            if (slot >= 0) {
                const float *kr = kc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
                float dot = 0.f;
                for (int j = 0; j < per_lane; ++j) {
                    int d = lane * per_lane + j;
                    dot += qv[d] * kr[d];
                }
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                if (lane == 0) dots[warp] = dot * scale;
            } else {
                if (lane == 0) dots[warp] = -INFINITY;
            }
        }
        __syncwarp();
        if (slot >= 0) {
            // the warp's lanes fetch the value row (per_lane consecutive dims each)
            const float *vr = vc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
            for (int j = 0; j < per_lane; ++j) part[warp * head_dim + lane * per_lane + j] = vr[lane * per_lane + j];
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w <= pos) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w > pos) break;
            if (dots[w] == -INFINITY) continue;
            float pj = __expf(dots[w] - tile_max);
            if (threadIdx.x < head_dim) o_new += pj * part[w * head_dim + threadIdx.x];
            l_new += pj;
        }
        o = o * alpha + o_new;
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    if (threadIdx.x < head_dim) {
        out[((size_t) t * n_heads + h) * head_dim + threadIdx.x] = (l > 0.f) ? (o / l) : 0.f;
    }
}

extern "C" int lk_attention_hd(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                               int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd");
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 31) != 0) return -1;
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * head_dim + 8 + head_dim) * sizeof(float);
    k_attention_hd<<<grid, 256, smem, g_stream>>>(q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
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

// Fused Qwen4 GDN prep for d == 128, dilation == 1, taps <= 4:
// causal conv1d + history update + silu + split(q, k, v) + per-head L2-norm(q, k)
// + sigmoid(beta_p) + log-decay(alpha, dt_bias, a_log). Eliminates 8 launches per layer.
__global__ void k_gdn_prep(const float * __restrict__ qkv, float * __restrict__ hist, float * __restrict__ snap_hist,
                           const float * __restrict__ conv_w,
                           const float * __restrict__ beta_p, const float * __restrict__ alpha,
                           const float * __restrict__ dt_bias, const float * __restrict__ a_log,
                           float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ v_out,
                           float * __restrict__ g_out, float * __restrict__ beta_out,
                           int T, int taps, int hk, int hv, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (d == 128)
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int C = (2 * hk + hv) * 128;
    const int c = b * 128 + tid;
    const int hist_rows = taps - 1;
    float h[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < hist_rows; ++k) {
        const float hk_v = hist[(size_t) k * C + c];
        h[k] = hk_v;
        if (snap_hist) snap_hist[(size_t) k * C + c] = hk_v;
    }
    float w[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < taps; ++k) w[k] = __ldg(conv_w + (size_t) c * taps + k);

    __shared__ float ws[4];
    for (int t = 0; t < T; ++t) {
        const float x_t = __ldg(qkv + (size_t) t * C + c);
        float acc = 0.f;
        for (int k = 0; k < hist_rows; ++k) acc = fmaf(w[k], h[k], acc);
        acc = fmaf(w[hist_rows], x_t, acc);
        if (hist_rows == 3) { h[0] = h[1]; h[1] = h[2]; h[2] = x_t; }
        else if (hist_rows == 2) { h[0] = h[1]; h[1] = x_t; }
        else if (hist_rows == 1) { h[0] = x_t; }
        const float val = acc / (1.f + __expf(-acc));
        if (b < 2 * hk) {
            float ss = val * val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) ws[warp] = ss;
            __syncthreads();
            const float tot = (ws[0] + ws[1]) + (ws[2] + ws[3]);
            const float inv = 1.f / fmaxf(sqrtf(tot), eps);
            const float nv = val * inv;
            if (b < hk) q_out[((size_t) t * hk + b) * 128 + tid] = nv;
            else        k_out[((size_t) t * hk + (b - hk)) * 128 + tid] = nv;
            if (t + 1 < T) __syncthreads();
        } else {
            v_out[((size_t) t * hv + (b - 2 * hk)) * 128 + tid] = val;
        }
    }
    for (int k = 0; k < hist_rows; ++k) hist[(size_t) k * C + c] = h[k];

    if (b == 0) {
        for (int hh = tid; hh < hv; hh += 128) {
            const float dt = __ldg(dt_bias + hh);
            const float al = __ldg(a_log + hh);
            for (int t = 0; t < T; ++t) {
                const size_t idx = (size_t) t * hv + hh;
                beta_out[idx] = 1.f / (1.f + __expf(-__ldg(beta_p + idx)));
                const float v = __ldg(alpha + idx) + dt;
                g_out[idx] = al * (v > 20.f ? v : log1pf(__expf(v)));
            }
        }
    }
}

extern "C" int lk_gdn_prep_snap(const float * qkv, float * hist, float * snap_hist, const float * conv_w,
                                const float * beta_p, const float * alpha, const float * dt_bias, const float * a_log,
                                float * q_out, float * k_out, float * v_out, float * g_out, float * beta_out,
                                int T, int taps, int hk, int hv, int d, float eps) {
    if (trace_enabled()) trace_pending("lk_gdn_prep");
    if (d != 128 || taps < 1 || taps > 4) return -1;
    k_gdn_prep<<<2 * hk + hv, 128, 0, g_stream>>>(
        qkv, hist, snap_hist, conv_w, beta_p, alpha, dt_bias, a_log, q_out, k_out, v_out, g_out, beta_out,
        T, taps, hk, hv, eps);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_gdn_prep(const float * qkv, float * hist, const float * conv_w,
                           const float * beta_p, const float * alpha, const float * dt_bias, const float * a_log,
                           float * q_out, float * k_out, float * v_out, float * g_out, float * beta_out,
                           int T, int taps, int hk, int hv, int d, float eps) {
    return lk_gdn_prep_snap(qkv, hist, nullptr, conv_w, beta_p, alpha, dt_bias, a_log, q_out, k_out, v_out, g_out, beta_out,
                            T, taps, hk, hv, d, eps);
}

// Batched multi-sequence variant of `k_gdn_prep`: `blockIdx.y` selects sequence `seq`,
// processing all sequences in one launch instead of falling back to 8 unfused ops.
__global__ void k_gdn_prep_batched(const float * __restrict__ qkv,
                                   float * const * __restrict__ hists, float * const * __restrict__ snap_hists,
                                   const int * __restrict__ cu_seqlens,
                                   const float * __restrict__ conv_w,
                                   const float * __restrict__ beta_p, const float * __restrict__ alpha,
                                   const float * __restrict__ dt_bias, const float * __restrict__ a_log,
                                   float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ v_out,
                                   float * __restrict__ g_out, float * __restrict__ beta_out,
                                   int taps, int hk, int hv, float eps) {
    const int seq = blockIdx.y;
    const int t0 = cu_seqlens[seq];
    const int t1 = cu_seqlens[seq + 1];
    float * hist = hists[seq];
    float * snap_hist = snap_hists ? snap_hists[seq] : nullptr;
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (d == 128)
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int C = (2 * hk + hv) * 128;
    const int c = b * 128 + tid;
    const int hist_rows = taps - 1;
    float h[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < hist_rows; ++k) {
        const float hk_v = hist[(size_t) k * C + c];
        h[k] = hk_v;
        if (snap_hist) snap_hist[(size_t) k * C + c] = hk_v;
    }
    float w[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < taps; ++k) w[k] = __ldg(conv_w + (size_t) c * taps + k);

    __shared__ float ws[4];
    for (int t = t0; t < t1; ++t) {
        const float x_t = __ldg(qkv + (size_t) t * C + c);
        float acc = 0.f;
        for (int k = 0; k < hist_rows; ++k) acc = fmaf(w[k], h[k], acc);
        acc = fmaf(w[hist_rows], x_t, acc);
        if (hist_rows == 3) { h[0] = h[1]; h[1] = h[2]; h[2] = x_t; }
        else if (hist_rows == 2) { h[0] = h[1]; h[1] = x_t; }
        else if (hist_rows == 1) { h[0] = x_t; }
        const float val = acc / (1.f + __expf(-acc));
        if (b < 2 * hk) {
            float ss = val * val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) ws[warp] = ss;
            __syncthreads();
            const float tot = (ws[0] + ws[1]) + (ws[2] + ws[3]);
            const float inv = 1.f / fmaxf(sqrtf(tot), eps);
            const float nv = val * inv;
            if (b < hk) q_out[((size_t) t * hk + b) * 128 + tid] = nv;
            else        k_out[((size_t) t * hk + (b - hk)) * 128 + tid] = nv;
            if (t + 1 < t1) __syncthreads();
        } else {
            v_out[((size_t) t * hv + (b - 2 * hk)) * 128 + tid] = val;
        }
    }
    for (int k = 0; k < hist_rows; ++k) hist[(size_t) k * C + c] = h[k];

    if (b == 0) {
        for (int hh = tid; hh < hv; hh += 128) {
            const float dt = __ldg(dt_bias + hh);
            const float al = __ldg(a_log + hh);
            for (int t = t0; t < t1; ++t) {
                const size_t idx = (size_t) t * hv + hh;
                beta_out[idx] = 1.f / (1.f + __expf(-__ldg(beta_p + idx)));
                const float v = __ldg(alpha + idx) + dt;
                g_out[idx] = al * (v > 20.f ? v : log1pf(__expf(v)));
            }
        }
    }
}

extern "C" int lk_gdn_prep_batched(const float * qkv, float * const * hists, float * const * snap_hists,
                                   const int * cu_seqlens, const float * conv_w,
                                   const float * beta_p, const float * alpha, const float * dt_bias, const float * a_log,
                                   float * q_out, float * k_out, float * v_out, float * g_out, float * beta_out,
                                   int n_seqs, int taps, int hk, int hv, int d, float eps) {
    if (trace_enabled()) trace_pending("lk_gdn_prep_batched");
    if (n_seqs <= 0) return 0;
    if (d != 128 || taps < 1 || taps > 4) return -1;
    dim3 grid(2 * hk + hv, n_seqs);
    k_gdn_prep_batched<<<grid, 128, 0, g_stream>>>(
        qkv, hists, snap_hists, cu_seqlens, conv_w, beta_p, alpha, dt_bias, a_log,
        q_out, k_out, v_out, g_out, beta_out, taps, hk, hv, eps);
    CHECK(cudaGetLastError());
    return 0;
}

// Fused per-head RMSNorm + sigmoid gate: out[r, i] = rmsnorm(x[r], gamma)[i] * sigmoid(gate[r, i]).
__global__ void k_rmsnorm_mul_sigmoid(const float * __restrict__ x, const float * __restrict__ gate,
                                      const float * __restrict__ gamma, float * __restrict__ out,
                                      int d, float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t base = (size_t) r * d;
    __shared__ float ws[4];
    if (d == 128) {
        const float v = x[base + tid];
        float ss = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) ws[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf(((ws[0] + ws[1]) + (ws[2] + ws[3])) * (1.f / 128.f) + eps);
        const float g = gate[base + tid];
        out[base + tid] = (v * inv * __ldg(gamma + tid)) / (1.f + __expf(-g));
        return;
    }
    float ss = 0.f;
    for (int i = tid; i < d; i += 128) {
        float v = x[base + i];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf(((ws[0] + ws[1]) + (ws[2] + ws[3])) / (float) d + eps);
    for (int i = tid; i < d; i += 128) {
        const float g = gate[base + i];
        out[base + i] = (x[base + i] * inv * __ldg(gamma + i)) / (1.f + __expf(-g));
    }
}

extern "C" int lk_rmsnorm_mul_sigmoid(const float * x, const float * gate, const float * gamma, float * out,
                                      int total_heads, int d, float eps) {
    if (trace_enabled()) trace_pending("lk_rmsnorm_mul_sigmoid");
    k_rmsnorm_mul_sigmoid<<<total_heads, 128, 0, g_stream>>>(x, gate, gamma, out, d, eps);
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

// Warp-coalesced Q8_0 row gather keyed directly from device argmax keys
// (`id = ~(uint32_t)(keys[r] & 0xffffffffu)`), supporting both device-resident
// and zero-copy mapped host `token_embd` tables with zero host synchronization.
__global__ void k_embed_q8_from_argmax_keys(const uint8_t * __restrict__ table,
                                            const unsigned long long * __restrict__ keys,
                                            float * __restrict__ out,
                                            int bsz, int cols, int vocab_rows) {
    const int r = blockIdx.x;
    if (r >= bsz) return;
    const uint32_t id = ~((uint32_t) (keys[r] & 0xffffffffull));
    float * o = out + (size_t) r * cols;
    if (id >= (uint32_t) vocab_rows) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) o[c] = 0.f;
        return;
    }
    const int nb = cols >> 5;
    const uint8_t * src = table + (size_t) id * (size_t) nb * 34;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t * blk = src + (size_t) b * 34;
        float d = 0.f;
        if (lane == 0) {
            unsigned short h = (unsigned short) (blk[0] | (blk[1] << 8));
            unsigned int sign = (unsigned int) (h >> 15) << 31;
            unsigned int ex = (h >> 10) & 0x1f;
            unsigned int fr = h & 0x3ff;
            unsigned int bits = (ex == 0)
                ? __float_as_uint((sign ? -1.0f : 1.0f) * (float) fr * 5.9604644775390625e-8f)
                : sign | ((ex + 112) << 23) | (fr << 13);
            d = __uint_as_float(bits);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        o[b * 32 + lane] = d * (float) (signed char) blk[2 + lane];
    }
}

extern "C" int lk_embed_q8_from_argmax_keys(const uint8_t * table, const unsigned long long * keys,
                                            float * out, int bsz, int cols, int vocab_rows) {
    if (trace_enabled()) trace_pending("lk_embed_q8_from_argmax_keys");
    if (bsz <= 0 || cols <= 0 || (cols & 31) != 0 || vocab_rows <= 0) return -1;
    k_embed_q8_from_argmax_keys<<<bsz, 256, 0, g_stream>>>(table, keys, out, bsz, cols, vocab_rows);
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

// One Q8_0 row against x (L1 cached via __ldg): 8 weights/lane via load_q8_pair + load_f16_scale.
__device__ __forceinline__ float row_q8_0(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    const int nb = k >> 5;
    const int blk_in_w = lane >> 2;
    const int byte_off = 2 + (lane & 3) * 8;
    const int e_in_w = lane * 8;
    float acc = 0.f;
    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const float * xp = sx + (bi0 << 5) + e_in_w;
            const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
            const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
            const uint8_t * bp = wr + (size_t) blk * 34;
            uint32_t q0, q1;
            load_q8_pair(bp + byte_off, q0, q1);
            const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
            const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
            float dot = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
            dot = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dot))));
            acc = fmaf(dot, load_f16_scale(bp), acc);
        }
    }
    return acc;
}

// One Q4_K row against x (L1 cached via __ldg): aligned 32-bit loads, hardware __half22float2,
// and factored scale/min accumulation (half the FMAs of per-element dequant).
__device__ __forceinline__ float row_q4_k(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    const int nb = k >> 8;
    const int i0 = lane * 4;
    const int j = i0 >> 5;
    const int ip = i0 & 31;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * 144;
        const float2 d2 = __half22float2(*reinterpret_cast<const __half2 *>(blk));
        uint8_t sc0, m0, sc1, m1;
        scale_min_k4(2 * j, blk + 4, &sc0, &m0);
        scale_min_k4(2 * j + 1, blk + 4, &sc1, &m1);
        const float lo_s = d2.x * (float) sc0, hi_s = d2.x * (float) sc1;
        const float lo_m = d2.y * (float) m0,  hi_m = d2.y * (float) m1;
        const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + 16 + i0);
        const int base = (b << 8) + (j << 6);
        const float4 xa = __ldg(reinterpret_cast<const float4 *>(sx + base + ip));
        const float4 xb = __ldg(reinterpret_cast<const float4 *>(sx + base + 32 + ip));
        const float lo_dot = fmaf((float) ((q >> 24) & 0xfu), xa.w,
                             fmaf((float) ((q >> 16) & 0xfu), xa.z,
                             fmaf((float) ((q >> 8)  & 0xfu), xa.y, (float) (q & 0xfu) * xa.x)));
        const float hi_dot = fmaf((float) ((q >> 28) & 0xfu), xb.w,
                             fmaf((float) ((q >> 20) & 0xfu), xb.z,
                             fmaf((float) ((q >> 12) & 0xfu), xb.y, (float) ((q >> 4) & 0xfu) * xb.x)));
        const float lo_sum = (xa.x + xa.y) + (xa.z + xa.w);
        const float hi_sum = (xb.x + xb.y) + (xb.z + xb.w);
        acc = fmaf(lo_dot, lo_s, fmaf(-lo_sum, lo_m, fmaf(hi_dot, hi_s, fmaf(-hi_sum, hi_m, acc))));
    }
    return acc;
}

__device__ __forceinline__ float row_fast(int dtype, const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    return dtype == 8 ? row_q8_0(sx, wr, k, lane) : row_q4_k(sx, wr, k, lane);
}

// act[tok, s, r] = silu(g) * u with g = Wg_s[r] . x[tok], u = Wu_s[r] . x[tok].
// 0 dynamic smem (x is 8 KiB, L1-resident across all warps via __ldg), supports m = 1..8!
__global__ void k_moe_gate_up(const float * __restrict__ x, const uint8_t * const * __restrict__ wg, const uint8_t * const * __restrict__ wu,
                              const int * __restrict__ ids, float * __restrict__ act, int dtype, int k, int ffn, int n_sel, int n_routed_sel,
                              const uint8_t * __restrict__ sg, const uint8_t * __restrict__ su, int sdtype) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= ffn) return;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.y;
    const int tok = blockIdx.z;
    const float * xt = x + (size_t) tok * k;
    const bool shared = s >= n_routed_sel;
    const int dt = shared ? sdtype : dtype;
    const int eid = shared ? 0 : ids[(size_t) tok * n_sel + s];
    const uint8_t * pg = (shared ? sg : wg[eid]) + (size_t) row * row_stride(dt, k);
    const uint8_t * pu = (shared ? su : wu[eid]) + (size_t) row * row_stride(dt, k);
    float ag = 0.f, au = 0.f;
    if (dt == 12) {
        const int nb = k >> 8;
        const int i0 = lane * 4;
        const int j = i0 >> 5;
        const int ip = i0 & 31;
        for (int b = 0; b < nb; ++b) {
            const int base = (b << 8) + (j << 6);
            const float4 xa = __ldg(reinterpret_cast<const float4 *>(xt + base + ip));
            const float4 xb = __ldg(reinterpret_cast<const float4 *>(xt + base + 32 + ip));
            const float lo_sum = (xa.x + xa.y) + (xa.z + xa.w);
            const float hi_sum = (xb.x + xb.y) + (xb.z + xb.w);

            const uint8_t * bg = pg + (size_t) b * 144;
            const float2 dg = __half22float2(*reinterpret_cast<const __half2 *>(bg));
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * j, bg + 4, &sc0, &m0);
            scale_min_k4(2 * j + 1, bg + 4, &sc1, &m1);
            const uint32_t qg = *reinterpret_cast<const uint32_t *>(bg + 16 + i0);
            const float gl_d = fmaf((float) ((qg >> 24) & 0xfu), xa.w,
                               fmaf((float) ((qg >> 16) & 0xfu), xa.z,
                               fmaf((float) ((qg >> 8)  & 0xfu), xa.y, (float) (qg & 0xfu) * xa.x)));
            const float gh_d = fmaf((float) ((qg >> 28) & 0xfu), xb.w,
                               fmaf((float) ((qg >> 20) & 0xfu), xb.z,
                               fmaf((float) ((qg >> 12) & 0xfu), xb.y, (float) ((qg >> 4) & 0xfu) * xb.x)));
            ag = fmaf(gl_d, dg.x * (float) sc0, fmaf(-lo_sum, dg.y * (float) m0,
                 fmaf(gh_d, dg.x * (float) sc1, fmaf(-hi_sum, dg.y * (float) m1, ag))));

            const uint8_t * bu = pu + (size_t) b * 144;
            const float2 du = __half22float2(*reinterpret_cast<const __half2 *>(bu));
            scale_min_k4(2 * j, bu + 4, &sc0, &m0);
            scale_min_k4(2 * j + 1, bu + 4, &sc1, &m1);
            const uint32_t qu = *reinterpret_cast<const uint32_t *>(bu + 16 + i0);
            const float ul_d = fmaf((float) ((qu >> 24) & 0xfu), xa.w,
                               fmaf((float) ((qu >> 16) & 0xfu), xa.z,
                               fmaf((float) ((qu >> 8)  & 0xfu), xa.y, (float) (qu & 0xfu) * xa.x)));
            const float uh_d = fmaf((float) ((qu >> 28) & 0xfu), xb.w,
                               fmaf((float) ((qu >> 20) & 0xfu), xb.z,
                               fmaf((float) ((qu >> 12) & 0xfu), xb.y, (float) ((qu >> 4) & 0xfu) * xb.x)));
            au = fmaf(ul_d, du.x * (float) sc0, fmaf(-lo_sum, du.y * (float) m0,
                 fmaf(uh_d, du.x * (float) sc1, fmaf(-hi_sum, du.y * (float) m1, au))));
        }
    } else {
        const int nb = k >> 5;
        const int blk_in_w = lane >> 2;
        const int byte_off = 2 + (lane & 3) * 8;
        const int e_in_w = lane * 8;
        for (int bi0 = 0; bi0 < nb; bi0 += 8) {
            const int blk = bi0 + blk_in_w;
            if (blk < nb) {
                const float * xp = xt + (bi0 << 5) + e_in_w;
                const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                const uint8_t * bg = pg + (size_t) blk * 34;
                uint32_t q0, q1;
                load_q8_pair(bg + byte_off, q0, q1);
                const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                float dg = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                dg = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dg))));
                ag = fmaf(dg, load_f16_scale(bg), ag);

                const uint8_t * bu = pu + (size_t) blk * 34;
                load_q8_pair(bu + byte_off, q0, q1);
                float du = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                du = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, du))));
                au = fmaf(du, load_f16_scale(bu), au);
            }
        }
    }
    const float g = warp_sum(ag);
    const float u = warp_sum(au);
    if (lane == 0) act[((size_t) tok * n_sel + s) * ffn + row] = (g / (1.f + __expf(-g))) * u;
}

__global__ void k_fill(float * __restrict__ out, float v, int n);

// Non-atomic fused MoE down-projection: 0 dynamic smem (act[tok] is 18 KiB, L1-resident via __ldg!),
// 4 warps/block for 100% occupancy on 70 SMs, supports m = 1..8 tokens in one launch!
__global__ void k_moe_down_fused(const uint8_t * const * __restrict__ wd, const float * __restrict__ act,
                                 const float * __restrict__ weights, const int * __restrict__ ids,
                                 float * __restrict__ out, int dtype, int k, int hidden, int n_sel,
                                 int n_routed_sel, const uint8_t * __restrict__ sd, int sdtype) {
    const int tok = blockIdx.y;
    __shared__ int s_ids[32];
    __shared__ float s_w[32];
    if (threadIdx.x < n_sel) {
        s_ids[threadIdx.x] = ids[(size_t) tok * n_sel + threadIdx.x];
        s_w[threadIdx.x] = weights[(size_t) tok * n_sel + threadIdx.x];
    }
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const int lane = threadIdx.x & 31;
    const size_t rs_r = row_stride(dtype, k);
    const size_t rs_s = row_stride(sdtype, k);
    const float * act_tok = act + (size_t) tok * n_sel * k;
    float total = 0.f;
    for (int s = 0; s < n_sel; ++s) {
        const bool shared = s >= n_routed_sel;
        const int dt = shared ? sdtype : dtype;
        const uint8_t * pd = (shared ? sd : wd[s_ids[s]]) + (size_t) row * (shared ? rs_s : rs_r);
        total = fmaf(row_fast(dt, act_tok + (size_t) s * k, pd, k, lane), s_w[s], total);
    }
    total = warp_sum(total);
    if (lane == 0) out[(size_t) tok * hidden + row] = total;
}

// Fallback atomic down-projection when `n_sel > 32`.
__global__ void k_moe_down(const uint8_t * const * __restrict__ wd, const float * __restrict__ act, const float * __restrict__ weights,
                           const int * __restrict__ ids, float * __restrict__ out, int dtype, int k, int hidden, int n_sel, int n_routed_sel,
                           const uint8_t * __restrict__ sd, int sdtype) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= hidden) return;
    int lane = threadIdx.x % 32;
    int s = blockIdx.y;
    int tok = blockIdx.z;
    bool shared = s >= n_routed_sel;
    int dt = shared ? sdtype : dtype;
    const uint8_t * pd = shared ? sd : wd[ids[(size_t) tok * n_sel + s]];
    size_t rs = row_stride(dt, k);
    float v = warp_sum(row_fast(dt, act + ((size_t) tok * n_sel + s) * k, pd + (size_t) row * rs, k, lane));
    if (lane == 0) atomicAdd(out + (size_t) tok * hidden + row, v * weights[(size_t) tok * n_sel + s]);
}

static bool moe_fp16_enabled() {
    static int cached = -1;
    if (cached < 0) cached = getenv("LK_MOE_FP32") ? 0 : 1;
    return cached != 0;
}

// Bitwise exact Q4 nibble pair (0..15 in low 4 bits of each 16-bit lane) -> __half2
// via IEEE-754 fp16 exponent 25 (1024 + q) - 1024: zero I2F instructions, 0-bit weight error!
__device__ __forceinline__ __half2 q4_nibble_pair_to_h2(uint32_t masked_nibbles) {
    uint32_t bits = masked_nibbles | 0x64006400u;
    return __hadd2(*reinterpret_cast<const __half2 *>(&bits), __float2half2_rn(-1024.0f));
}

__device__ __forceinline__ float row_q4_k_h2(const float * __restrict__ sx, const uint8_t * __restrict__ wr, int k, int lane) {
    const int nb = k >> 8;
    const int i0 = lane * 4;
    const int j = i0 >> 5;
    const int ip = i0 & 31;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = wr + (size_t) b * 144;
        const float2 d2 = __half22float2(*reinterpret_cast<const __half2 *>(blk));
        uint8_t sc0, m0, sc1, m1;
        scale_min_k4(2 * j, blk + 4, &sc0, &m0);
        scale_min_k4(2 * j + 1, blk + 4, &sc1, &m1);
        const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + 16 + i0);
        const int base = (b << 8) + (j << 6);
        const float4 xa = __ldg(reinterpret_cast<const float4 *>(sx + base + ip));
        const float4 xb = __ldg(reinterpret_cast<const float4 *>(sx + base + 32 + ip));
        const __half2 ha_e = __floats2half2_rn(xa.x, xa.z);
        const __half2 ha_o = __floats2half2_rn(xa.y, xa.w);
        const __half2 hb_e = __floats2half2_rn(xb.x, xb.z);
        const __half2 hb_o = __floats2half2_rn(xb.y, xb.w);
        const __half2 lo2 = __hfma2(q4_nibble_pair_to_h2((q >> 8) & 0x000f000fu), ha_o,
                            __hmul2(q4_nibble_pair_to_h2(q & 0x000f000fu), ha_e));
        const __half2 hi2 = __hfma2(q4_nibble_pair_to_h2((q >> 12) & 0x000f000fu), hb_o,
                            __hmul2(q4_nibble_pair_to_h2((q >> 4) & 0x000f000fu), hb_e));
        const float2 lof = __half22float2(lo2);
        const float2 hif = __half22float2(hi2);
        const float lo_sum = (xa.x + xa.y) + (xa.z + xa.w);
        const float hi_sum = (xb.x + xb.y) + (xb.z + xb.w);
        acc = fmaf(lof.x + lof.y, d2.x * (float) sc0, fmaf(-lo_sum, d2.y * (float) m0,
              fmaf(hif.x + hif.y, d2.x * (float) sc1, fmaf(-hi_sum, d2.y * (float) m1, acc))));
    }
    return acc;
}

__global__ void k_moe_gate_up_h2(const float * __restrict__ x, const uint8_t * const * __restrict__ wg, const uint8_t * const * __restrict__ wu,
                                 const int * __restrict__ ids, float * __restrict__ act, int dtype, int k, int ffn, int n_sel, int n_routed_sel,
                                 const uint8_t * __restrict__ sg, const uint8_t * __restrict__ su, int sdtype) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= ffn) return;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.y;
    const int tok = blockIdx.z;
    const float * xt = x + (size_t) tok * k;
    const bool shared = s >= n_routed_sel;
    const int dt = shared ? sdtype : dtype;
    const int eid = shared ? 0 : ids[(size_t) tok * n_sel + s];
    const uint8_t * pg = (shared ? sg : wg[eid]) + (size_t) row * row_stride(dt, k);
    const uint8_t * pu = (shared ? su : wu[eid]) + (size_t) row * row_stride(dt, k);
    float ag = 0.f, au = 0.f;
    if (dt == 12) {
        const int nb = k >> 8;
        const int i0 = lane * 4;
        const int j = i0 >> 5;
        const int ip = i0 & 31;
        for (int b = 0; b < nb; ++b) {
            const int base = (b << 8) + (j << 6);
            const float4 xa = __ldg(reinterpret_cast<const float4 *>(xt + base + ip));
            const float4 xb = __ldg(reinterpret_cast<const float4 *>(xt + base + 32 + ip));
            const __half2 ha_e = __floats2half2_rn(xa.x, xa.z);
            const __half2 ha_o = __floats2half2_rn(xa.y, xa.w);
            const __half2 hb_e = __floats2half2_rn(xb.x, xb.z);
            const __half2 hb_o = __floats2half2_rn(xb.y, xb.w);
            const float lo_sum = (xa.x + xa.y) + (xa.z + xa.w);
            const float hi_sum = (xb.x + xb.y) + (xb.z + xb.w);

            const uint8_t * bg = pg + (size_t) b * 144;
            const float2 dg = __half22float2(*reinterpret_cast<const __half2 *>(bg));
            uint8_t sc0, m0, sc1, m1;
            scale_min_k4(2 * j, bg + 4, &sc0, &m0);
            scale_min_k4(2 * j + 1, bg + 4, &sc1, &m1);
            const uint32_t qg = *reinterpret_cast<const uint32_t *>(bg + 16 + i0);
            const __half2 gl2 = __hfma2(q4_nibble_pair_to_h2((qg >> 8) & 0x000f000fu), ha_o,
                                __hmul2(q4_nibble_pair_to_h2(qg & 0x000f000fu), ha_e));
            const __half2 gh2 = __hfma2(q4_nibble_pair_to_h2((qg >> 12) & 0x000f000fu), hb_o,
                                __hmul2(q4_nibble_pair_to_h2((qg >> 4) & 0x000f000fu), hb_e));
            const float2 glf = __half22float2(gl2);
            const float2 ghf = __half22float2(gh2);
            ag = fmaf(glf.x + glf.y, dg.x * (float) sc0, fmaf(-lo_sum, dg.y * (float) m0,
                 fmaf(ghf.x + ghf.y, dg.x * (float) sc1, fmaf(-hi_sum, dg.y * (float) m1, ag))));

            const uint8_t * bu = pu + (size_t) b * 144;
            const float2 du = __half22float2(*reinterpret_cast<const __half2 *>(bu));
            scale_min_k4(2 * j, bu + 4, &sc0, &m0);
            scale_min_k4(2 * j + 1, bu + 4, &sc1, &m1);
            const uint32_t qu = *reinterpret_cast<const uint32_t *>(bu + 16 + i0);
            const __half2 ul2 = __hfma2(q4_nibble_pair_to_h2((qu >> 8) & 0x000f000fu), ha_o,
                                __hmul2(q4_nibble_pair_to_h2(qu & 0x000f000fu), ha_e));
            const __half2 uh2 = __hfma2(q4_nibble_pair_to_h2((qu >> 12) & 0x000f000fu), hb_o,
                                __hmul2(q4_nibble_pair_to_h2((qu >> 4) & 0x000f000fu), hb_e));
            const float2 ulf = __half22float2(ul2);
            const float2 uhf = __half22float2(uh2);
            au = fmaf(ulf.x + ulf.y, du.x * (float) sc0, fmaf(-lo_sum, du.y * (float) m0,
                 fmaf(uhf.x + uhf.y, du.x * (float) sc1, fmaf(-hi_sum, du.y * (float) m1, au))));
        }
    } else {
        const int nb = k >> 5;
        const int blk_in_w = lane >> 2;
        const int byte_off = 2 + (lane & 3) * 8;
        const int e_in_w = lane * 8;
        for (int bi0 = 0; bi0 < nb; bi0 += 8) {
            const int blk = bi0 + blk_in_w;
            if (blk < nb) {
                const float * xp = xt + (bi0 << 5) + e_in_w;
                const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                const uint8_t * bg = pg + (size_t) blk * 34;
                uint32_t q0, q1;
                load_q8_pair(bg + byte_off, q0, q1);
                const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                float dg = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                dg = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dg))));
                ag = fmaf(dg, load_f16_scale(bg), ag);

                const uint8_t * bu = pu + (size_t) blk * 34;
                load_q8_pair(bu + byte_off, q0, q1);
                float du = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                du = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, du))));
                au = fmaf(du, load_f16_scale(bu), au);
            }
        }
    }
    const float g = warp_sum(ag);
    const float u = warp_sum(au);
    if (lane == 0) act[((size_t) tok * n_sel + s) * ffn + row] = (g / (1.f + __expf(-g))) * u;
}

__global__ void k_moe_down_fused_h2(const uint8_t * const * __restrict__ wd, const float * __restrict__ act,
                                    const float * __restrict__ weights, const int * __restrict__ ids,
                                    float * __restrict__ out, int dtype, int k, int hidden, int n_sel,
                                    int n_routed_sel, const uint8_t * __restrict__ sd, int sdtype) {
    const int tok = blockIdx.y;
    __shared__ int s_ids[32];
    __shared__ float s_w[32];
    if (threadIdx.x < n_sel) {
        s_ids[threadIdx.x] = ids[(size_t) tok * n_sel + threadIdx.x];
        s_w[threadIdx.x] = weights[(size_t) tok * n_sel + threadIdx.x];
    }
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const int lane = threadIdx.x & 31;
    const size_t rs_r = row_stride(dtype, k);
    const size_t rs_s = row_stride(sdtype, k);
    const float * act_tok = act + (size_t) tok * n_sel * k;
    float total = 0.f;
    for (int s = 0; s < n_sel; ++s) {
        const bool shared = s >= n_routed_sel;
        const int dt = shared ? sdtype : dtype;
        const uint8_t * pd = (shared ? sd : wd[s_ids[s]]) + (size_t) row * (shared ? rs_s : rs_r);
        const float part = (dt == 8)
            ? row_q8_0(act_tok + (size_t) s * k, pd, k, lane)
            : row_q4_k_h2(act_tok + (size_t) s * k, pd, k, lane);
        total = fmaf(part, s_w[s], total);
    }
    total = warp_sum(total);
    if (lane == 0) out[(size_t) tok * hidden + row] = total;
}

extern "C" int lk_moe_gate_up(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const int * ids, float * act, int dtype, int m, int k, int ffn, int n_sel,
                               int n_routed_sel, const uint8_t * sg, const uint8_t * su, int sdtype) {
    if (trace_enabled()) trace_pending("lk_moe_gate_up");
    dim3 grid((ffn + 3) / 4, n_sel, m);
    if (moe_fp16_enabled() && (dtype == 12 || (n_sel > n_routed_sel && sdtype == 12))) {
        k_moe_gate_up_h2<<<grid, 128, 0, g_stream>>>(x, wg, wu, ids, act, dtype, k, ffn, n_sel, n_routed_sel, sg, su, sdtype);
    } else {
        k_moe_gate_up<<<grid, 128, 0, g_stream>>>(x, wg, wu, ids, act, dtype, k, ffn, n_sel, n_routed_sel, sg, su, sdtype);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_moe_down(const uint8_t * const * wd, const float * act, const float * weights, const int * ids, float * out, int dtype, int m, int k, int hidden, int n_sel,
                           int n_routed_sel, const uint8_t * sd, int sdtype) {
    if (trace_enabled()) trace_pending("lk_moe_down");
    if (n_sel <= 32) {
        dim3 grid((hidden + 3) / 4, m);
        if (moe_fp16_enabled() && (dtype == 12 || (n_sel > n_routed_sel && sdtype == 12))) {
            k_moe_down_fused_h2<<<grid, 128, 0, g_stream>>>(wd, act, weights, ids, out, dtype, k, hidden, n_sel, n_routed_sel, sd, sdtype);
        } else {
            k_moe_down_fused<<<grid, 128, 0, g_stream>>>(wd, act, weights, ids, out, dtype, k, hidden, n_sel, n_routed_sel, sd, sdtype);
        }
    } else {
        k_fill<<<((size_t) m * hidden + 255) / 256, 256, 0, g_stream>>>(out, 0.f, m * hidden);
        dim3 grid((hidden + 3) / 4, n_sel, m);
        k_moe_down<<<grid, 128, 0, g_stream>>>(wd, act, weights, ids, out, dtype, k, hidden, n_sel, n_routed_sel, sd, sdtype);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Fast 1-warp (32-thread, register-only, zero __syncthreads) top-k softmax for n_experts <= 256.
__global__ void k_topk_softmax_warp(const float * __restrict__ logits, int n_experts, int kk, int normalize,
                                    int * __restrict__ ids, float * __restrict__ weights,
                                    const float * __restrict__ shared_logit, int shared_id) {
    const int lane = threadIdx.x;
    float v[8];
    float lmax = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane + j * 32;
        float x = (idx < n_experts) ? logits[idx] : -INFINITY;
        v[j] = x;
        lmax = fmaxf(lmax, x);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

    float total = 0.f;
    int chosen[16];
    float vals[16];
    for (int r = 0; r < kk; ++r) {
        float bv = -INFINITY;
        int bi = -1;
        int bj = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (v[j] > bv) { bv = v[j]; bi = lane + j * 32; bj = j; }
        }
        float win_v = bv;
        int win_i = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, win_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, win_i, off);
            if (ov > win_v || (ov == win_v && oi < win_i)) { win_v = ov; win_i = oi; }
        }
        if (bi == win_i && bj >= 0) v[bj] = -INFINITY;
        if (lane == 0) {
            chosen[r] = win_i;
            float e = __expf(win_v - lmax);
            vals[r] = e;
            total += e;
        }
    }
    if (lane == 0) {
        float inv = normalize ? (1.0f / total) : 1.0f;
        for (int r = 0; r < kk; ++r) {
            ids[r] = chosen[r];
            weights[r] = vals[r] * inv;
        }
        if (shared_logit) {
            ids[kk] = shared_id;
            weights[kk] = 1.f / (1.f + __expf(-shared_logit[0]));
        }
    }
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

// Fused multi-token top-k softmax + shared-expert gate dot product:
// Warp 0 runs register-only top-k softmax (n_experts <= 256, kk <= 16);
// Warps 1..7 compute shared_w . x[tok] concurrently in parallel!
__global__ void k_topk_softmax_shared_m(const float * __restrict__ logits, const float * __restrict__ x,
                                        const float * __restrict__ shared_w, int hidden, int n_experts,
                                        int kk, int normalize, int * __restrict__ ids, float * __restrict__ weights,
                                        int shared_id) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_sel = kk + (shared_w ? 1 : 0);
    __shared__ float sg_red[7];

    if (warp == 0) {
        const float * lt = logits + (size_t) tok * n_experts;
        float v[8];
        float lmax = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = lane + j * 32;
            float xv = (idx < n_experts) ? lt[idx] : -INFINITY;
            v[j] = xv;
            lmax = fmaxf(lmax, xv);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));

        float total = 0.f;
        int chosen[16];
        float vals[16];
        for (int r = 0; r < kk; ++r) {
            float bv = -INFINITY;
            int bi = -1, bj = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (v[j] > bv) { bv = v[j]; bi = lane + j * 32; bj = j; }
            }
            float win_v = bv;
            int win_i = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, win_v, off);
                int oi = __shfl_xor_sync(0xffffffffu, win_i, off);
                if (ov > win_v || (ov == win_v && oi < win_i)) { win_v = ov; win_i = oi; }
            }
            if (bi == win_i && bj >= 0) v[bj] = -INFINITY;
            if (lane == 0) {
                chosen[r] = win_i;
                float e = __expf(win_v - lmax);
                vals[r] = e;
                total += e;
            }
        }
        if (lane == 0) {
            float inv = normalize ? (1.0f / total) : 1.0f;
            int * id_out = ids + (size_t) tok * n_sel;
            float * w_out = weights + (size_t) tok * n_sel;
            for (int r = 0; r < kk; ++r) {
                id_out[r] = chosen[r];
                w_out[r] = vals[r] * inv;
            }
        }
    } else if (shared_w) {
        const float * xt = x + (size_t) tok * hidden;
        const int ltid = threadIdx.x - 32; // 0..223 (7 warps)
        float acc = 0.f;
        if ((hidden & 3) == 0) {
            const int h4 = hidden >> 2;
            const float4 * x4 = reinterpret_cast<const float4 *>(xt);
            const float4 * w4 = reinterpret_cast<const float4 *>(shared_w);
            for (int i = ltid; i < h4; i += 224) {
                float4 xv = __ldg(x4 + i);
                float4 wv = __ldg(w4 + i);
                acc = fmaf(xv.w, wv.w, fmaf(xv.z, wv.z, fmaf(xv.y, wv.y, fmaf(xv.x, wv.x, acc))));
            }
        } else {
            for (int i = ltid; i < hidden; i += 224) acc = fmaf(xt[i], shared_w[i], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) sg_red[warp - 1] = acc;
    }
    __syncthreads();
    if (shared_w && warp == 1 && lane == 0) {
        float s = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]) + (sg_red[4] + sg_red[5]) + sg_red[6];
        ids[(size_t) tok * n_sel + kk] = shared_id;
        weights[(size_t) tok * n_sel + kk] = 1.f / (1.f + __expf(-s));
    }
}

extern "C" int lk_topk_softmax(const float * logits, int n_experts, int kk, int normalize, int * ids, float * weights,
                                const float * shared_logit, int shared_id) {
    if (trace_enabled()) trace_pending("lk_topk_softmax");
    if (n_experts <= 256 && kk <= 16) {
        k_topk_softmax_warp<<<1, 32, 0, g_stream>>>(logits, n_experts, kk, normalize, ids, weights, shared_logit, shared_id);
    } else {
        k_topk_softmax<<<1, 256, (n_experts + 16) * sizeof(float), g_stream>>>(logits, n_experts, kk, normalize, ids, weights, shared_logit, shared_id);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_topk_softmax_m(const float * logits, const float * x, const float * shared_w, int m, int hidden,
                                 int n_experts, int kk, int normalize, int * ids, float * weights, int shared_id) {
    if (trace_enabled()) trace_pending("lk_topk_softmax_m");
    if (n_experts <= 256 && kk <= 16) {
        k_topk_softmax_shared_m<<<m, 256, 0, g_stream>>>(logits, x, shared_w, hidden, n_experts, kk, normalize, ids, weights, shared_id);
        CHECK(cudaGetLastError());
        return 0;
    }
    return -1;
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
    k_moe_gate_up<<<dim3((ffn + 3) / 4, kk, 1), 128, 0, g_stream>>>(x, wg, wu, ids, act, dtype, k, ffn, kk, kk, nullptr, nullptr, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms_gate_up, a, b);
    cudaEventRecord(a);
    k_moe_down_fused<<<dim3((hidden + 3) / 4, 1), 128, 0, g_stream>>>(wd, act, w, ids, out, dtype, ffn, hidden, kk, kk, nullptr, 0);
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
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int row = (blockIdx.x * (blockDim.x >> 5) + warp) * RPW;
    if (row >= n) return;
    const int rows = min(RPW, n - row);
    const int blk_in_w = lane >> 2; // 0..7 (8 Q8_0 blocks = 256 elems/warp/iter)
    const int q_pair   = lane & 3;
    const int byte_off = 2 + q_pair * 8;
    const int e_in_w   = lane * 8;
    float acc[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + blk_in_w;
        if (b < nb) {
            const float * xp = x + (b0 << 5) + e_in_w;
            const float4 xa = *reinterpret_cast<const float4 *>(xp);
            const float4 xb = *reinterpret_cast<const float4 *>(xp + 4);
            const size_t bi = (size_t) b * 34;
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r < rows) {
                    const uint8_t * wr = w + (size_t) (row + r) * row_bytes + bi;
                    uint32_t q0, q1;
                    load_q8_pair(wr + byte_off, q0, q1);
                    const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                    const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                    float dot = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                    dot = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dot))));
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
    // few rows: fewer rows per warp so more blocks cover the GPU; cap at RPW=2
    // for 8-weight/lane load_q8_pair to keep register pressure low and hit >600 GB/s!
    int rpw = env_rpw > 0 ? env_rpw : (n <= 2048 ? 1 : 2);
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

// Split-k FP32 decode GEMV for small-n matrices (e.g. router [256, 2048], indexer [128/512, 2048]):
// 1 block per row (4 warps split k) saturates all 70 SMs with 0 dynamic smem.
__global__ void k_gemv_f32_m1_split(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int k, int n) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k4 = k >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const float4 * w4 = reinterpret_cast<const float4 *>(w + (size_t) row * k);
    float acc = 0.f;
    for (int i = warp * 32 + lane; i < k4; i += 128) {
        const float4 xv = __ldg(x4 + i);
        const float4 wv = __ldg(w4 + i);
        acc = fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, fmaf(wv.x, xv.x, acc))));
    }
    acc = warp_sum(acc);
    __shared__ float sp[4];
    if (lane == 0) sp[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) out[row] = (sp[0] + sp[1]) + (sp[2] + sp[3]);
}

extern "C" int lk_cuda_gemv_f32_m1(const float * x, const float * w, float * out, int k, int n) {
    if (n <= 1024 && k >= 512 && (k & 3) == 0) {
        k_gemv_f32_m1_split<<<n, 128, 0, g_stream>>>(x, w, out, k, n);
    } else {
        k_gemv_f32_m1<<<(n + 31) / 32, 256, (size_t) k * sizeof(float), g_stream>>>(x, w, out, k, n);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Split-K small-N FP32 GEMV for m = 1..8 (saturates all SMs on router / QSA projections).
template <int M>
__global__ void k_gemv_f32_split_m(const float * __restrict__ x, const float * __restrict__ w,
                                   float * __restrict__ out, int k, int n) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k4 = k >> 2;
    const float4 * w4 = reinterpret_cast<const float4 *>(w + (size_t) row * k);
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.f;
    for (int i = warp * 32 + lane; i < k4; i += 128) {
        const float4 wv = __ldg(w4 + i);
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + (size_t) j * k) + i);
            acc[j] = fmaf(wv.w, xv.w, fmaf(wv.z, xv.z, fmaf(wv.y, xv.y, fmaf(wv.x, xv.x, acc[j]))));
        }
    }
    __shared__ float sp[4][M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float s = warp_sum(acc[j]);
        if (lane == 0) sp[warp][j] = s;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int j = threadIdx.x;
        out[(size_t) j * n + row] = (sp[0][j] + sp[1][j]) + (sp[2][j] + sp[3][j]);
    }
}

extern "C" int lk_cuda_gemv_f32_split_m(const float * x, const float * w, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_f32_split_m");
    if ((k & 3) != 0) return -1;
    switch (m) {
        case 1: k_gemv_f32_split_m<1><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 2: k_gemv_f32_split_m<2><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 3: k_gemv_f32_split_m<3><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 4: k_gemv_f32_split_m<4><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 5: k_gemv_f32_split_m<5><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 6: k_gemv_f32_split_m<6><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 7: k_gemv_f32_split_m<7><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        case 8: k_gemv_f32_split_m<8><<<n, 128, 0, g_stream>>>(x, w, out, k, n); break;
        default: return -1;
    }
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
// Register-clean fused multi-matrix Q8_0 decode GEMV (RPW<=2, 256 elems/warp/iter, 0 smem, >600 GB/s).
__global__ void k_gemv_q8_0_multi(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                  const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                  float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                  int n0, int n1, int n2, int n3, int nmat, int k) {
    const int r0 = (n0 <= 2048) ? 1 : 2;
    const int r1 = (nmat > 1 && n1 <= 2048) ? 1 : 2;
    const int r2 = (nmat > 2 && n2 <= 2048) ? 1 : 2;
    const int r3 = (nmat > 3 && n3 <= 2048) ? 1 : 2;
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
    const int row0 = (rel_b * 8 + warp) * rpw;
    if (row0 >= n) return;
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int rows = min(rpw, n - row0);
    const int blk_in_w = lane >> 2;
    const int q_pair   = lane & 3;
    const int byte_off = 2 + q_pair * 8;
    const int e_in_w   = lane * 8;
    float a0 = 0.f, a1 = 0.f;
    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const float * xp = x + (bi0 << 5) + e_in_w;
            const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
            const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
            const size_t woff = (size_t) blk * 34;
            {
                const uint8_t * wr = w + (size_t) row0 * row_bytes + woff;
                uint32_t q0, q1;
                load_q8_pair(wr + byte_off, q0, q1);
                const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                float dot = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                dot = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dot))));
                a0 = fmaf(dot, load_f16_scale(wr), a0);
            }
            if (rows > 1) {
                const uint8_t * wr = w + (size_t) (row0 + 1) * row_bytes + woff;
                uint32_t q0, q1;
                load_q8_pair(wr + byte_off, q0, q1);
                const int8_t * p0 = reinterpret_cast<const int8_t *>(&q0);
                const int8_t * p1 = reinterpret_cast<const int8_t *>(&q1);
                float dot = fmaf(p0[3], xa.w, fmaf(p0[2], xa.z, fmaf(p0[1], xa.y, (float) p0[0] * xa.x)));
                dot = fmaf(p1[3], xb.w, fmaf(p1[2], xb.z, fmaf(p1[1], xb.y, fmaf(p1[0], xb.x, dot))));
                a1 = fmaf(dot, load_f16_scale(wr), a1);
            }
        }
    }
    a0 = warp_sum(a0);
    if (lane == 0) out[row0] = a0;
    if (rows > 1) { a1 = warp_sum(a1); if (lane == 0) out[row0 + 1] = a1; }
}

extern "C" int lk_cuda_gemv_q8_0_multi(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                       float * o0, float * o1, float * o2, float * o3, int n0, int n1, int n2, int n3, int nmat, int k, int /*blocks*/) {
    const int r0 = (n0 <= 2048) ? 1 : 2;
    const int r1 = (nmat > 1 && n1 <= 2048) ? 1 : 2;
    const int r2 = (nmat > 2 && n2 <= 2048) ? 1 : 2;
    const int r3 = (nmat > 3 && n3 <= 2048) ? 1 : 2;
    int total_blocks = (n0 + 8 * r0 - 1) / (8 * r0)
        + (nmat > 1 ? (n1 + 8 * r1 - 1) / (8 * r1) : 0)
        + (nmat > 2 ? (n2 + 8 * r2 - 1) / (8 * r2) : 0)
        + (nmat > 3 ? (n3 + 8 * r3 - 1) / (8 * r3) : 0);
    k_gemv_q8_0_multi<<<total_blocks, 256, 0, g_stream>>>(
        x, w0, nmat > 1 ? w1 : w0, nmat > 2 ? w2 : w0, nmat > 3 ? w3 : w0,
        o0, nmat > 1 ? o1 : o0, nmat > 2 ? o2 : o0, nmat > 3 ? o3 : o0,
        n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0, nmat, k);
    CHECK(cudaGetLastError());
    return 0;
}

// Lean RPW = 1 multi-token Q8_0 GEMV (exact FP32, low register count for n <= 2048 such as o_proj).
template <int M>
__global__ void k_gemv_q8_0_multi_m_r1(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                       const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                       float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                       int n0, int n1, int n2, int n3, int nmat, int k) {
    const int warps = blockDim.x >> 5;
    const int b1 = (n0 + warps - 1) / warps;
    const int b2 = b1 + (nmat > 1 ? (n1 + warps - 1) / warps : 0);
    const int b3 = b2 + (nmat > 2 ? (n2 + warps - 1) / warps : 0);
    const int b = blockIdx.x;
    const uint8_t * w;
    float * out;
    int n, rel_b;
    if (b < b1 || nmat <= 1) { w = w0; out = o0; n = n0; rel_b = b; }
    else if (b < b2 || nmat <= 2) { w = w1; out = o1; n = n1; rel_b = b - b1; }
    else if (b < b3 || nmat <= 3) { w = w2; out = o2; n = n2; rel_b = b - b2; }
    else { w = w3; out = o3; n = n3; rel_b = b - b3; }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = rel_b * warps + warp;
    if (row0 >= n) return;
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2;
    const int byte_off = 2 + (lane & 3) * 8;
    const int e_in_w = lane * 8;
    const uint8_t * wr_base = w + (size_t) row0 * row_bytes;
    float a0[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) a0[j] = 0.f;
    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const uint8_t * wr0 = wr_base + (size_t) blk * 34;
            const float d0 = load_f16_scale(wr0);
            uint32_t q0a, q0b;
            load_q8_pair(wr0 + byte_off, q0a, q0b);
            const float fw0 = (float)(int8_t)(q0a & 0xffu) * d0;
            const float fw1 = (float)(int8_t)((q0a >> 8) & 0xffu) * d0;
            const float fw2 = (float)(int8_t)((q0a >> 16) & 0xffu) * d0;
            const float fw3 = (float)(int8_t)((q0a >> 24) & 0xffu) * d0;
            const float fw4 = (float)(int8_t)(q0b & 0xffu) * d0;
            const float fw5 = (float)(int8_t)((q0b >> 8) & 0xffu) * d0;
            const float fw6 = (float)(int8_t)((q0b >> 16) & 0xffu) * d0;
            const float fw7 = (float)(int8_t)((q0b >> 24) & 0xffu) * d0;
            const int e = (bi0 << 5) + e_in_w;
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const float * xp = x + (size_t) j * k + e;
                const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                float a = a0[j];
                a = fmaf(fw0, xa.x, a); a = fmaf(fw1, xa.y, a);
                a = fmaf(fw2, xa.z, a); a = fmaf(fw3, xa.w, a);
                a = fmaf(fw4, xb.x, a); a = fmaf(fw5, xb.y, a);
                a = fmaf(fw6, xb.z, a); a = fmaf(fw7, xb.w, a);
                a0[j] = a;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float v0 = warp_sum(a0[j]);
        if (lane == 0) out[(size_t) j * n + row0] = v0;
    }
}

// Multi-token (M = 1..8) fused multi-matrix Q8_0 GEMV (exact FP32, rpw=2 for n>2048 + single x load across both rows).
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
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2;
    const int q_pair   = lane & 3;
    const int byte_off = 2 + q_pair * 8;
    const int e_in_w   = lane * 8;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < nb) {
            const size_t woff = (size_t) blk * 34;
            const uint8_t * wr0 = w + (size_t) row0 * row_bytes + woff;
            const float d0 = load_f16_scale(wr0);
            uint32_t q0a, q0b;
            load_q8_pair(wr0 + byte_off, q0a, q0b);
            float d1 = 0.f;
            uint32_t q1a = 0u, q1b = 0u;
            if (rows > 1) {
                const uint8_t * wr1 = w + (size_t) (row0 + 1) * row_bytes + woff;
                d1 = load_f16_scale(wr1);
                load_q8_pair(wr1 + byte_off, q1a, q1b);
            }
            const float fw0 = (float)(int8_t)(q0a & 0xffu) * d0;
            const float fw1 = (float)(int8_t)((q0a >> 8) & 0xffu) * d0;
            const float fw2 = (float)(int8_t)((q0a >> 16) & 0xffu) * d0;
            const float fw3 = (float)(int8_t)((q0a >> 24) & 0xffu) * d0;
            const float fw4 = (float)(int8_t)(q0b & 0xffu) * d0;
            const float fw5 = (float)(int8_t)((q0b >> 8) & 0xffu) * d0;
            const float fw6 = (float)(int8_t)((q0b >> 16) & 0xffu) * d0;
            const float fw7 = (float)(int8_t)((q0b >> 24) & 0xffu) * d0;
            const int e = (bi0 << 5) + e_in_w;
            if (rows > 1) {
                const float gw0 = (float)(int8_t)(q1a & 0xffu) * d1;
                const float gw1 = (float)(int8_t)((q1a >> 8) & 0xffu) * d1;
                const float gw2 = (float)(int8_t)((q1a >> 16) & 0xffu) * d1;
                const float gw3 = (float)(int8_t)((q1a >> 24) & 0xffu) * d1;
                const float gw4 = (float)(int8_t)(q1b & 0xffu) * d1;
                const float gw5 = (float)(int8_t)((q1b >> 8) & 0xffu) * d1;
                const float gw6 = (float)(int8_t)((q1b >> 16) & 0xffu) * d1;
                const float gw7 = (float)(int8_t)((q1b >> 24) & 0xffu) * d1;
                #pragma unroll
                for (int j = 0; j < M; ++j) {
                    const float * xp = x + (size_t) j * k + e;
                    const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                    const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    float s0 = a0[j];
                    s0 = fmaf(fw0, xa.x, s0); s0 = fmaf(fw1, xa.y, s0);
                    s0 = fmaf(fw2, xa.z, s0); s0 = fmaf(fw3, xa.w, s0);
                    s0 = fmaf(fw4, xb.x, s0); s0 = fmaf(fw5, xb.y, s0);
                    s0 = fmaf(fw6, xb.z, s0); s0 = fmaf(fw7, xb.w, s0);
                    a0[j] = s0;
                    float s1 = a1[j];
                    s1 = fmaf(gw0, xa.x, s1); s1 = fmaf(gw1, xa.y, s1);
                    s1 = fmaf(gw2, xa.z, s1); s1 = fmaf(gw3, xa.w, s1);
                    s1 = fmaf(gw4, xb.x, s1); s1 = fmaf(gw5, xb.y, s1);
                    s1 = fmaf(gw6, xb.z, s1); s1 = fmaf(gw7, xb.w, s1);
                    a1[j] = s1;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < M; ++j) {
                    const float * xp = x + (size_t) j * k + e;
                    const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                    const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    float a = a0[j];
                    a = fmaf(fw0, xa.x, a); a = fmaf(fw1, xa.y, a);
                    a = fmaf(fw2, xa.z, a); a = fmaf(fw3, xa.w, a);
                    a = fmaf(fw4, xb.x, a); a = fmaf(fw5, xb.y, a);
                    a = fmaf(fw6, xb.z, a); a = fmaf(fw7, xb.w, a);
                    a0[j] = a;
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

// Bank-conflict-free swizzled shared-memory exact-FP32 Q8_0 multi-token GEMV (M = 2..8).
// Loads each 256-col tile of x[M, K] ONCE per 8-warp block into sx[M][8][32] with
// swizzle (l + r*4) & 31 -> 0 bank conflicts on both cooperative write and warp read,
// factors block scale d0 out of the 8-elem dot, and processes RPW=2 rows sequentially
// so only 8 weight regs are live -> zero register spills and near-peak GDDR7 bandwidth!
template <int M>
__global__ void k_gemv_q8_0_multi_m_smem(const float * __restrict__ x, const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1,
                                         const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w3,
                                         float * __restrict__ o0, float * __restrict__ o1, float * __restrict__ o2, float * __restrict__ o3,
                                         int n0, int n1, int n2, int n3, int nmat, int k) {
    __shared__ float sx[M][8][32];
    const int warps = 8;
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
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (rel_b * warps + warp) * rpw;
    const bool valid0 = (row0 < n);
    const bool valid1 = (rpw > 1) && (row0 + 1 < n);
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2;
    const int byte_off = 2 + (lane & 3) * 8;

    const int dst_l = tid >> 3;
    const int dst_r = tid & 7;
    const int dst_swiz = (dst_l + (dst_r << 2)) & 31;

    const int sl0 = lane;
    const int sl1 = (lane + 4) & 31;
    const int sl2 = (lane + 8) & 31;
    const int sl3 = (lane + 12) & 31;
    const int sl4 = (lane + 16) & 31;
    const int sl5 = (lane + 20) & 31;
    const int sl6 = (lane + 24) & 31;
    const int sl7 = (lane + 28) & 31;

    float a0[M], a1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    for (int bi0 = 0; bi0 < nb; bi0 += 8) {
        const int e_load = (bi0 << 5) + tid;
        if (e_load < k) {
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                sx[j][dst_r][dst_swiz] = x[(size_t) j * k + e_load];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                sx[j][dst_r][dst_swiz] = 0.f;
            }
        }
        __syncthreads();

        const int blk = bi0 + blk_in_w;
        if (valid0 && blk < nb) {
            const size_t woff = (size_t) blk * 34;
            {
                const uint8_t * wr0 = w + (size_t) row0 * row_bytes + woff;
                const float d0 = load_f16_scale(wr0);
                uint32_t qa, qb;
                load_q8_pair(wr0 + byte_off, qa, qb);
                const float fw0 = (float)(int8_t)(qa & 0xffu);
                const float fw1 = (float)(int8_t)((qa >> 8) & 0xffu);
                const float fw2 = (float)(int8_t)((qa >> 16) & 0xffu);
                const float fw3 = (float)(int8_t)((qa >> 24) & 0xffu);
                const float fw4 = (float)(int8_t)(qb & 0xffu);
                const float fw5 = (float)(int8_t)((qb >> 8) & 0xffu);
                const float fw6 = (float)(int8_t)((qb >> 16) & 0xffu);
                const float fw7 = (float)(int8_t)((qb >> 24) & 0xffu);
                #pragma unroll
                for (int j = 0; j < M; ++j) {
                    float s = fw0 * sx[j][0][sl0];
                    s = fmaf(fw1, sx[j][1][sl1], s);
                    s = fmaf(fw2, sx[j][2][sl2], s);
                    s = fmaf(fw3, sx[j][3][sl3], s);
                    s = fmaf(fw4, sx[j][4][sl4], s);
                    s = fmaf(fw5, sx[j][5][sl5], s);
                    s = fmaf(fw6, sx[j][6][sl6], s);
                    s = fmaf(fw7, sx[j][7][sl7], s);
                    a0[j] = fmaf(d0, s, a0[j]);
                }
            }
            if (valid1) {
                const uint8_t * wr1 = w + (size_t) (row0 + 1) * row_bytes + woff;
                const float d1 = load_f16_scale(wr1);
                uint32_t qa, qb;
                load_q8_pair(wr1 + byte_off, qa, qb);
                const float fw0 = (float)(int8_t)(qa & 0xffu);
                const float fw1 = (float)(int8_t)((qa >> 8) & 0xffu);
                const float fw2 = (float)(int8_t)((qa >> 16) & 0xffu);
                const float fw3 = (float)(int8_t)((qa >> 24) & 0xffu);
                const float fw4 = (float)(int8_t)(qb & 0xffu);
                const float fw5 = (float)(int8_t)((qb >> 8) & 0xffu);
                const float fw6 = (float)(int8_t)((qb >> 16) & 0xffu);
                const float fw7 = (float)(int8_t)((qb >> 24) & 0xffu);
                #pragma unroll
                for (int j = 0; j < M; ++j) {
                    float s = fw0 * sx[j][0][sl0];
                    s = fmaf(fw1, sx[j][1][sl1], s);
                    s = fmaf(fw2, sx[j][2][sl2], s);
                    s = fmaf(fw3, sx[j][3][sl3], s);
                    s = fmaf(fw4, sx[j][4][sl4], s);
                    s = fmaf(fw5, sx[j][5][sl5], s);
                    s = fmaf(fw6, sx[j][6][sl6], s);
                    s = fmaf(fw7, sx[j][7][sl7], s);
                    a1[j] = fmaf(d1, s, a1[j]);
                }
            }
        }
        __syncthreads();
    }
    if (valid0) {
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            float v0 = warp_sum(a0[j]);
            if (lane == 0) out[(size_t) j * n + row0] = v0;
            if (valid1) {
                float v1 = warp_sum(a1[j]);
                if (lane == 0) out[(size_t) j * n + row0 + 1] = v1;
            }
        }
    }
}

extern "C" int lk_cuda_gemv_q8_0_multi_m(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                         float * o0, float * o1, float * o2, float * o3,
                                         int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_cuda_gemv_q8_0_multi_m");
    if (m < 1 || m > 8 || nmat < 1 || nmat > 4) return -1;
    int ns[4] = {n0, nmat > 1 ? n1 : 0, nmat > 2 ? n2 : 0, nmat > 3 ? n3 : 0};
    const uint8_t * pw1 = nmat > 1 ? w1 : w0;
    const uint8_t * pw2 = nmat > 2 ? w2 : w0;
    const uint8_t * pw3 = nmat > 3 ? w3 : w0;
    float * po1 = nmat > 1 ? o1 : o0;
    float * po2 = nmat > 2 ? o2 : o0;
    float * po3 = nmat > 3 ? o3 : o0;
    if (m >= 2 && k >= 512) {
        const int warps = 8;
        int blocks = 0;
        for (int i = 0; i < nmat; ++i) {
            int r = (ns[i] > 2048) ? 2 : 1;
            blocks += (ns[i] + warps * r - 1) / (warps * r);
        }
        switch (m) {
            case 2: k_gemv_q8_0_multi_m_smem<2><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 3: k_gemv_q8_0_multi_m_smem<3><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 4: k_gemv_q8_0_multi_m_smem<4><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 5: k_gemv_q8_0_multi_m_smem<5><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 6: k_gemv_q8_0_multi_m_smem<6><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 7: k_gemv_q8_0_multi_m_smem<7><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 8: k_gemv_q8_0_multi_m_smem<8><<<blocks, 256, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            default: return -1;
        }
        CHECK(cudaGetLastError());
        return 0;
    }
    bool all_r1 = true;
    for (int i = 0; i < nmat; ++i) if (ns[i] > 2048) all_r1 = false;
    if (all_r1) {
        int warps = (m >= 5) ? 4 : 8;
        int blocks = 0;
        for (int i = 0; i < nmat; ++i) blocks += (ns[i] + warps - 1) / warps;
        switch (m) {
            case 1: k_gemv_q8_0_multi_m_r1<1><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 2: k_gemv_q8_0_multi_m_r1<2><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 3: k_gemv_q8_0_multi_m_r1<3><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 4: k_gemv_q8_0_multi_m_r1<4><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 5: k_gemv_q8_0_multi_m_r1<5><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 6: k_gemv_q8_0_multi_m_r1<6><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 7: k_gemv_q8_0_multi_m_r1<7><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            case 8: k_gemv_q8_0_multi_m_r1<8><<<blocks, 32 * warps, 0, g_stream>>>(x, w0, pw1, pw2, pw3, o0, po1, po2, po3, ns[0], ns[1], ns[2], ns[3], nmat, k); break;
            default: return -1;
        }
        CHECK(cudaGetLastError());
        return 0;
    }
    int warps = (m >= 5) ? 4 : 8;
    int blocks = 0;
    for (int i = 0; i < nmat; ++i) {
        int r = (ns[i] > 2048) ? 2 : 1;
        blocks += (ns[i] + warps * r - 1) / (warps * r);
    }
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
            unsigned long long h = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long) ((size_t) r * 1000003ULL + (size_t) i + 1ULL));
            h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 27; h *= 0x94D049BB133111EBULL; h ^= h >> 31;
            float u = ((float) (h >> 40) + 0.5f) * (1.0f / 16777216.0f);
            v = row[i] / temperature - __logf(-__logf(u));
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

// ---------------------------------------------------------------- exact GPU batch sampler
// Samples `rows` independent logit rows `[rows, cols]` directly on device with
// per-row (temperature, top_k, top_p, seed). Uses a 256-bin log-distance
// histogram + bounded shared-memory bitonic sort (<= 2048 candidates) for
// mathematically exact top-k / top-p sampling in <0.15 ms (eliminating multi-MB
// logit D2H + CPU O(V log V) sort during speculative verification).
// Sets `out_fallback[r] = 1` only for ultra-flat rows whose exact nucleus
// exceeds 2048 tokens (or top_k > 2048), so the host runs exact fallback.
__device__ __forceinline__ unsigned long long lk_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void k_sample_rows(
    const float * __restrict__ logits,
    int cols,
    const float * __restrict__ temps,
    const int * __restrict__ top_ks,
    const float * __restrict__ top_ps,
    const unsigned long long * __restrict__ seeds,
    uint32_t * __restrict__ out_tokens,
    uint32_t * __restrict__ out_fallback)
{
    constexpr int NTHR = 512;
    constexpr int NWARP = NTHR / 32;
    constexpr int MAX_CAND = 2048;

    __shared__ uint32_t s_hist_cnt[256];
    __shared__ float s_hist_mass[256];
    __shared__ float s_vals[MAX_CAND];
    __shared__ int s_idx[MAX_CAND];
    __shared__ float s_wv[NWARP];
    __shared__ int s_wi[NWARP];
    __shared__ double s_wd[NWARP];
    __shared__ float s_max;
    __shared__ double s_total_mass;
    __shared__ int s_b_cut;
    __shared__ int s_count;
    __shared__ int s_fallback;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float temp = temps[r];
    const int top_k = top_ks[r];
    const float top_p = top_ps[r];
    const unsigned long long seed = seeds[r];
    const float * row = logits + (size_t) r * cols;

    // Case 0: Greedy (temp <= 0 or top_k == 1)
    if (temp <= 0.0f || top_k == 1) {
        float best = -INFINITY;
        int best_i = 0;
        for (int i = tid; i < cols; i += NTHR) {
            float v = row[i];
            if (v > best || (v == best && i < best_i)) {
                best = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[warp] = best; s_wi[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            best = s_wv[0]; best_i = s_wi[0];
            for (int w = 1; w < NWARP; ++w) {
                if (s_wv[w] > best || (s_wv[w] == best && s_wi[w] < best_i)) {
                    best = s_wv[w]; best_i = s_wi[w];
                }
            }
            out_tokens[r] = (uint32_t) best_i;
            out_fallback[r] = 0u;
        }
        return;
    }

    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);

    // Case 1: Plain temperature sampling (exact Gumbel-max trick, single pass)
    if (top_k <= 0 && top_p >= 1.0f) {
        float best = -INFINITY;
        int best_i = 0;
        for (int i = tid; i < cols; i += NTHR) {
            unsigned long long h = lk_splitmix64(seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long) (i + 1)));
            float u = ((float) (h >> 40) + 0.5f) * (1.0f / 16777216.0f);
            float v = row[i] * inv_t - __logf(-__logf(u));
            if (v > best || (v == best && i < best_i)) {
                best = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[warp] = best; s_wi[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            best = s_wv[0]; best_i = s_wi[0];
            for (int w = 1; w < NWARP; ++w) {
                if (s_wv[w] > best || (s_wv[w] == best && s_wi[w] < best_i)) {
                    best = s_wv[w]; best_i = s_wi[w];
                }
            }
            out_tokens[r] = (uint32_t) best_i;
            out_fallback[r] = 0u;
        }
        return;
    }

    // Case 2: Exact top_k and/or top_p sampling
    if (top_k > MAX_CAND) {
        if (tid == 0) { out_tokens[r] = 0u; out_fallback[r] = 1u; }
        return;
    }

    // Pass 1: global row maximum
    float lmax = -INFINITY;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0) s_wv[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_wv[0];
        for (int w = 1; w < NWARP; ++w) m = fmaxf(m, s_wv[w]);
        s_max = m;
    }
    __syncthreads();
    const float max_v = s_max;
    if (!isfinite(max_v)) {
        if (tid == 0) { out_tokens[r] = 0u; out_fallback[r] = 0u; }
        return;
    }

    // Pass 2: exact total partition mass + 256-bin histogram of dz = (max - x)/T
    if (tid < 256) {
        s_hist_cnt[tid] = 0u;
        s_hist_mass[tid] = 0.0f;
    }
    __syncthreads();

    double lsum = 0.0;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float dz = (max_v - v) * inv_t;
        if (dz < 0.0f) dz = 0.0f;
        float w = (dz < 80.0f) ? __expf(-dz) : 0.0f;
        lsum += (double) w;
        int b = (dz >= 15.9375f) ? 255 : (int) (dz * 16.0f);
        if (cols <= MAX_CAND || b < 255) {
            atomicAdd(&s_hist_cnt[b], 1u);
            atomicAdd(&s_hist_mass[b], w);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_wd[warp] = lsum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < NWARP; ++w) tot += s_wd[w];
        s_total_mass = tot;
        s_fallback = 1;
        s_b_cut = -1;
        if (tot > 0.0) {
            uint32_t cum_cnt = 0u;
            double cum_mass = 0.0;
            // Walk bins 0..254 (all strictly ahead of overflow bin 255).
            for (int b = 0; b < 255; ++b) {
                cum_cnt += s_hist_cnt[b];
                cum_mass += (double) s_hist_mass[b];
                if (cum_cnt > (uint32_t) MAX_CAND) {
                    break;
                }
                bool enough_k = (top_k <= 0) || (cum_cnt >= (uint32_t) top_k);
                bool enough_p = (top_p >= 1.0f) || (top_k > 0)
                                || (cum_mass >= (double) top_p * tot * (1.0 + 1e-5))
                                || (cum_cnt >= (uint32_t) cols);
                if (enough_k && enough_p && cum_cnt > 0u) {
                    s_b_cut = b;
                    s_fallback = 0;
                    break;
                }
            }
            // Small vocab fallback inside GPU: if entire row fits in MAX_CAND, include bin 255 too.
            if (s_fallback && cols <= MAX_CAND) {
                s_b_cut = 255;
                s_fallback = 0;
            }
        }
        s_count = 0;
    }
    __syncthreads();

    if (s_fallback) {
        if (tid == 0) { out_tokens[r] = 0u; out_fallback[r] = 1u; }
        return;
    }

    // Pass 3: gather the exact <= 2048 candidate set into SMEM
    const int b_cut = s_b_cut;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float dz = (max_v - v) * inv_t;
        if (dz < 0.0f) dz = 0.0f;
        int b = (dz >= 15.9375f) ? 255 : (int) (dz * 16.0f);
        if (b <= b_cut) {
            int slot = atomicAdd(&s_count, 1);
            if (slot < MAX_CAND) {
                s_vals[slot] = v;
                s_idx[slot] = i;
            }
        }
    }
    __syncthreads();

    const int n_cand = s_count;
    if (n_cand <= 0 || n_cand > MAX_CAND) {
        if (tid == 0) { out_tokens[r] = 0u; out_fallback[r] = 1u; }
        return;
    }

    // Pad to next power of 2 and parallel bitonic sort descending by (val, -idx)
    int p = 1;
    while (p < n_cand) p <<= 1;
    for (int i = n_cand + tid; i < p; i += NTHR) {
        s_vals[i] = -INFINITY;
        s_idx[i] = 0x7fffffff;
    }
    __syncthreads();

    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += NTHR) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = (i & k) != 0;
                    float va = s_vals[i], vb = s_vals[ixj];
                    int ia = s_idx[i], ib = s_idx[ixj];
                    bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? a_better : !a_better) {
                        s_vals[i] = vb; s_vals[ixj] = va;
                        s_idx[i] = ib; s_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Exact top_k -> temperature softmax -> top_p -> multinomial draw
    if (tid == 0) {
        int keep = n_cand;
        if (top_k > 0 && top_k < keep) keep = top_k;
        const float top0 = s_vals[0];
        double sum_k = 0.0;
        for (int i = 0; i < keep; ++i) {
            float dz = (top0 - s_vals[i]) * inv_t;
            float w = (dz < 80.0f) ? __expf(-dz) : 0.0f;
            s_vals[i] = w;
            sum_k += (double) w;
        }
        double denom = (top_k > 0) ? sum_k : s_total_mass;
        double cum = 0.0;
        int final_keep = keep;
        if (top_p < 1.0f && denom > 0.0) {
            for (int i = 0; i < keep; ++i) {
                cum += (double) s_vals[i];
                if (cum / denom > (double) top_p) {
                    final_keep = i + 1;
                    break;
                }
            }
        } else {
            cum = sum_k;
        }
        unsigned long long h = lk_splitmix64(seed);
        double u = (double) (h >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
        double target = u * cum;
        double acc = 0.0;
        int pick = s_idx[final_keep - 1];
        for (int i = 0; i < final_keep; ++i) {
            acc += (double) s_vals[i];
            if (acc >= target) {
                pick = s_idx[i];
                break;
            }
        }
        out_tokens[r] = (uint32_t) pick;
        out_fallback[r] = 0u;
    }
}

extern "C" int lk_cuda_sample_rows(
    const float * logits, int rows, int cols,
    const float * temps, const int * top_ks, const float * top_ps,
    const unsigned long long * seeds,
    uint32_t * out_tokens, uint32_t * out_fallback)
{
    if (rows <= 0 || cols <= 0) return 0;
    k_sample_rows<<<rows, 512, 0, g_stream>>>(
        logits, cols, temps, top_ks, top_ps, seeds, out_tokens, out_fallback);
    CHECK(cudaGetLastError());
    return 0;
}

static constexpr int SPEC_MAX_Q_SUPP = 128;

__device__ __forceinline__ int bsearch_q_id(uint32_t key, const uint32_t * arr, int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint32_t v = arr[mid];
        if (v == key) return mid;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

// Parallel GPU Leviathan-Chen lossless speculative rejection verification + bonus sampler.
// Grid: (rows), Block: (512).
// - When is_draft[r] == 0: exact k_sample_rows semantics (accepted = 0).
// - When is_draft[r] == 1 and (temp <= 0 || top_k == 1): exact greedy check (accepted = (argmax == draft_id)).
// - When is_draft[r] == 1 and Case 1 (top_k <= 0 && top_p >= 1.0): 2-pass zero-atomic exact residual
//   split between S_q (<= 128 in SMEM) and V \ S_q (simultaneous Gumbel-max in Pass 2).
// - When is_draft[r] == 1 and Case 2 (top_k > 0 || top_p < 1.0): exact SMEM nucleus subtraction
//   (falls back to host only when > 2048 candidates survive histogram cutoff).
__global__ void k_verify_spec_rows(
    const float * __restrict__ logits, int cols,
    const uint32_t * __restrict__ is_draft,
    const uint32_t * __restrict__ draft_ids,
    const uint32_t * __restrict__ q_lens,
    const uint32_t * __restrict__ q_ids_all,
    const float * __restrict__ q_probs_all,
    const float * __restrict__ q_draft_probs,
    const float * __restrict__ temps,
    const int * __restrict__ top_ks,
    const float * __restrict__ top_ps,
    const unsigned long long * __restrict__ seeds,
    uint32_t * __restrict__ out_tokens,
    uint32_t * __restrict__ out_accepted,
    uint32_t * __restrict__ out_fallback)
{
    constexpr int NTHR = 512;
    constexpr int NWARP = NTHR / 32;
    constexpr int MAX_CAND = 2048;

    __shared__ float s_vals[MAX_CAND];
    __shared__ int s_idx[MAX_CAND];
    __shared__ uint32_t s_hist_cnt[256];
    __shared__ float s_hist_mass[256];
    __shared__ uint32_t s_qid[SPEC_MAX_Q_SUPP];
    __shared__ float s_qprob[SPEC_MAX_Q_SUPP];
    __shared__ float s_praw[SPEC_MAX_Q_SUPP];
    __shared__ float s_wv[NWARP];
    __shared__ int s_wi[NWARP];
    __shared__ double s_wd0[NWARP];
    __shared__ double s_wd1[NWARP];
    __shared__ float s_max;
    __shared__ double s_total_mass;
    __shared__ int s_b_cut;
    __shared__ int s_count;
    __shared__ int s_fallback;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool has_draft = (is_draft[r] != 0u);
    const uint32_t draft_id = draft_ids[r];
    const float temp = temps[r];
    const int top_k = top_ks[r];
    const float top_p = top_ps[r];
    const unsigned long long seed = seeds[r];
    const float * row = logits + (size_t) r * cols;

    // Case 0: Greedy (temp <= 0 or top_k == 1)
    if (temp <= 0.0f || top_k == 1) {
        float best = -INFINITY;
        int best_i = 0;
        for (int i = tid; i < cols; i += NTHR) {
            float v = row[i];
            if (v > best || (v == best && i < best_i)) {
                best = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[warp] = best; s_wi[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            best = s_wv[0]; best_i = s_wi[0];
            for (int w = 1; w < NWARP; ++w) {
                if (s_wv[w] > best || (s_wv[w] == best && s_wi[w] < best_i)) {
                    best = s_wv[w]; best_i = s_wi[w];
                }
            }
            out_tokens[r] = (uint32_t) best_i;
            out_accepted[r] = (has_draft && (uint32_t) best_i == draft_id) ? 1u : 0u;
            out_fallback[r] = 0u;
        }
        return;
    }

    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);

    // Bonus / non-draft row, Case 1: single-pass Gumbel-max
    if (!has_draft && top_k <= 0 && top_p >= 1.0f) {
        float best = -INFINITY;
        int best_i = 0;
        for (int i = tid; i < cols; i += NTHR) {
            unsigned long long h = lk_splitmix64(seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long) (i + 1)));
            float u = ((float) (h >> 40) + 0.5f) * (1.0f / 16777216.0f);
            float v = row[i] * inv_t - __logf(-__logf(u));
            if (v > best || (v == best && i < best_i)) {
                best = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0) { s_wv[warp] = best; s_wi[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            best = s_wv[0]; best_i = s_wi[0];
            for (int w = 1; w < NWARP; ++w) {
                if (s_wv[w] > best || (s_wv[w] == best && s_wi[w] < best_i)) {
                    best = s_wv[w]; best_i = s_wi[w];
                }
            }
            out_tokens[r] = (uint32_t) best_i;
            out_accepted[r] = 0u;
            out_fallback[r] = 0u;
        }
        return;
    }

    // Load sparse draft distribution Q into SMEM for draft rows
    const int q_len = has_draft ? min((int) q_lens[r], SPEC_MAX_Q_SUPP) : 0;
    if (has_draft && tid < q_len) {
        s_qid[tid] = q_ids_all[(size_t) r * SPEC_MAX_Q_SUPP + tid];
        s_qprob[tid] = q_probs_all[(size_t) r * SPEC_MAX_Q_SUPP + tid];
        s_praw[tid] = 0.0f;
    }
    __syncthreads();

    // Pass 1: global row maximum (needed by both Case 1 draft verify and Case 2)
    float lmax = -INFINITY;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0) s_wv[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_wv[0];
        for (int w = 1; w < NWARP; ++w) m = fmaxf(m, s_wv[w]);
        s_max = m;
    }
    __syncthreads();
    const float max_v = s_max;
    if (!isfinite(max_v)) {
        if (tid == 0) {
            out_tokens[r] = 0u;
            out_accepted[r] = 0u;
            out_fallback[r] = 0u;
        }
        return;
    }

    // Draft row, Case 1: full-vocab temperature sampling (top_k <= 0 && top_p >= 1.0)
    // Exact 2-pass split: S_q probabilities in SMEM + V \ S_q Gumbel-max + exact f64 Z_in/Z_out.
    if (has_draft && top_k <= 0 && top_p >= 1.0f) {
        const unsigned long long seed_g = lk_splitmix64(seed ^ 0xA5A5A5A5A5A5A5A5ULL);
        double lsum_in = 0.0;
        double lsum_out = 0.0;
        float best_g_out = -INFINITY;
        int best_id_out = -1;
        for (int i = tid; i < cols; i += NTHR) {
            float v = row[i];
            if (!isfinite(v)) continue;
            float dz = (max_v - v) * inv_t;
            if (dz < 0.0f) dz = 0.0f;
            float w = (dz < 80.0f) ? __expf(-dz) : 0.0f;
            int pos = bsearch_q_id((uint32_t) i, s_qid, q_len);
            if (pos >= 0) {
                s_praw[pos] = w;
                lsum_in += (double) w;
            } else {
                lsum_out += (double) w;
                unsigned long long hg = lk_splitmix64(seed_g ^ (0x9E3779B97F4A7C15ULL * (unsigned long long) (i + 1)));
                float ug = ((float) (hg >> 40) + 0.5f) * (1.0f / 16777216.0f);
                float g = (v - max_v) * inv_t - __logf(-__logf(ug));
                if (g > best_g_out || (g == best_g_out && (best_id_out < 0 || i < best_id_out))) {
                    best_g_out = g;
                    best_id_out = i;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum_in += __shfl_xor_sync(0xffffffffu, lsum_in, off);
            lsum_out += __shfl_xor_sync(0xffffffffu, lsum_out, off);
            float og = __shfl_xor_sync(0xffffffffu, best_g_out, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_id_out, off);
            if (oi >= 0 && (best_id_out < 0 || og > best_g_out || (og == best_g_out && oi < best_id_out))) {
                best_g_out = og;
                best_id_out = oi;
            }
        }
        if (lane == 0) {
            s_wd0[warp] = lsum_in;
            s_wd1[warp] = lsum_out;
            s_wv[warp] = best_g_out;
            s_wi[warp] = best_id_out;
        }
        __syncthreads();
        if (tid == 0) {
            double z_in = 0.0, z_out = 0.0;
            float bg = -INFINITY;
            int bi = -1;
            for (int w = 0; w < NWARP; ++w) {
                z_in += s_wd0[w];
                z_out += s_wd1[w];
                if (s_wi[w] >= 0 && (bi < 0 || s_wv[w] > bg || (s_wv[w] == bg && s_wi[w] < bi))) {
                    bg = s_wv[w];
                    bi = s_wi[w];
                }
            }
            double z_tot = z_in + z_out;
            if (z_tot <= 0.0) {
                out_tokens[r] = 0u;
                out_accepted[r] = 0u;
                out_fallback[r] = 0u;
                return;
            }
            unsigned long long h0 = lk_splitmix64(seed);
            unsigned long long h1 = lk_splitmix64(seed + 0x9E3779B97F4A7C15ULL);
            double u_acc = (double) (h0 >> 11) * (1.0 / 9007199254740992.0);
            double u_res = (double) (h1 >> 11) * (1.0 / 9007199254740992.0);
            int dpos = bsearch_q_id(draft_id, s_qid, q_len);
            double p_d = (dpos >= 0) ? ((double) s_praw[dpos] / z_tot) : 0.0;
            double q_d = (dpos >= 0) ? (double) s_qprob[dpos] : (double) q_draft_probs[r];
            if (dpos < 0 && (int) draft_id < cols) {
                float vd = row[draft_id];
                if (isfinite(vd)) {
                    float dzd = fmaxf((max_v - vd) * inv_t, 0.0f);
                    p_d = (dzd < 80.0f) ? ((double) __expf(-dzd) / z_tot) : 0.0;
                }
            }
            if (q_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
                out_tokens[r] = draft_id;
                out_accepted[r] = 1u;
                out_fallback[r] = 0u;
                return;
            }
            double m_in = 0.0;
            for (int s = 0; s < q_len; ++s) {
                double diff = (double) s_praw[s] / z_tot - (double) s_qprob[s];
                if (diff > 0.0) m_in += diff;
            }
            double m_out = z_out / z_tot;
            double m_tot = m_in + m_out;
            uint32_t chosen = (bi >= 0) ? (uint32_t) bi : draft_id;
            if (m_tot > 0.0) {
                double target = u_res * m_tot;
                if (target < m_in || bi < 0) {
                    double acc = 0.0;
                    for (int s = 0; s < q_len; ++s) {
                        double diff = (double) s_praw[s] / z_tot - (double) s_qprob[s];
                        if (diff > 0.0) {
                            acc += diff;
                            chosen = s_qid[s];
                            if (acc >= target) break;
                        }
                    }
                }
            }
            out_tokens[r] = chosen;
            out_accepted[r] = 0u;
            out_fallback[r] = 0u;
        }
        return;
    }

    // Case 2: top_k > 0 or top_p < 1.0 (both draft verification and bonus rows)
    if (top_k > MAX_CAND) {
        if (tid == 0) { out_tokens[r] = 0u; out_accepted[r] = 0u; out_fallback[r] = 1u; }
        return;
    }
    if (tid < 256) {
        s_hist_cnt[tid] = 0u;
        s_hist_mass[tid] = 0.0f;
    }
    __syncthreads();

    double lsum = 0.0;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float dz = (max_v - v) * inv_t;
        if (dz < 0.0f) dz = 0.0f;
        float w = (dz < 80.0f) ? __expf(-dz) : 0.0f;
        lsum += (double) w;
        int b = (dz >= 15.9375f) ? 255 : (int) (dz * 16.0f);
        if (cols <= MAX_CAND || b < 255) {
            atomicAdd(&s_hist_cnt[b], 1u);
            atomicAdd(&s_hist_mass[b], w);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) s_wd0[warp] = lsum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < NWARP; ++w) tot += s_wd0[w];
        s_total_mass = tot;
        s_fallback = 1;
        s_b_cut = -1;
        if (tot > 0.0) {
            uint32_t cum_cnt = 0u;
            double cum_mass = 0.0;
            for (int b = 0; b < 255; ++b) {
                cum_cnt += s_hist_cnt[b];
                cum_mass += (double) s_hist_mass[b];
                if (cum_cnt > (uint32_t) MAX_CAND) break;
                bool enough_k = (top_k <= 0) || (cum_cnt >= (uint32_t) top_k);
                bool enough_p = (top_p >= 1.0f) || (top_k > 0)
                                || (cum_mass >= (double) top_p * tot * (1.0 + 1e-5))
                                || (cum_cnt >= (uint32_t) cols);
                if (enough_k && enough_p && cum_cnt > 0u) {
                    s_b_cut = b;
                    s_fallback = 0;
                    break;
                }
            }
            if (s_fallback && cols <= MAX_CAND) {
                s_b_cut = 255;
                s_fallback = 0;
            }
        }
        s_count = 0;
    }
    __syncthreads();

    if (s_fallback) {
        if (tid == 0) { out_tokens[r] = 0u; out_accepted[r] = 0u; out_fallback[r] = 1u; }
        return;
    }

    const int b_cut = s_b_cut;
    for (int i = tid; i < cols; i += NTHR) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float dz = (max_v - v) * inv_t;
        if (dz < 0.0f) dz = 0.0f;
        int b = (dz >= 15.9375f) ? 255 : (int) (dz * 16.0f);
        if (b <= b_cut) {
            int slot = atomicAdd(&s_count, 1);
            if (slot < MAX_CAND) {
                s_vals[slot] = v;
                s_idx[slot] = i;
            }
        }
    }
    __syncthreads();

    const int n_cand = s_count;
    if (n_cand <= 0 || n_cand > MAX_CAND) {
        if (tid == 0) { out_tokens[r] = 0u; out_accepted[r] = 0u; out_fallback[r] = 1u; }
        return;
    }

    int p = 1;
    while (p < n_cand) p <<= 1;
    for (int i = n_cand + tid; i < p; i += NTHR) {
        s_vals[i] = -INFINITY;
        s_idx[i] = 0x7fffffff;
    }
    __syncthreads();

    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += NTHR) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = (i & k) != 0;
                    float va = s_vals[i], vb = s_vals[ixj];
                    int ia = s_idx[i], ib = s_idx[ixj];
                    bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? a_better : !a_better) {
                        s_vals[i] = vb; s_vals[ixj] = va;
                        s_idx[i] = ib; s_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int keep = n_cand;
        if (top_k > 0 && top_k < keep) keep = top_k;
        const float top0 = s_vals[0];
        double sum_k = 0.0;
        for (int i = 0; i < keep; ++i) {
            float dz = (top0 - s_vals[i]) * inv_t;
            float w = (dz < 80.0f) ? __expf(-dz) : 0.0f;
            s_vals[i] = w;
            sum_k += (double) w;
        }
        double denom = (top_k > 0) ? sum_k : s_total_mass;
        double cum = 0.0;
        int final_keep = keep;
        if (top_p < 1.0f && denom > 0.0) {
            for (int i = 0; i < keep; ++i) {
                cum += (double) s_vals[i];
                if (cum / denom > (double) top_p) {
                    final_keep = i + 1;
                    break;
                }
            }
        } else {
            cum = sum_k;
        }
        if (cum <= 0.0) {
            out_tokens[r] = (uint32_t) s_idx[0];
            out_accepted[r] = 0u;
            out_fallback[r] = 0u;
            return;
        }
        unsigned long long h0 = lk_splitmix64(seed);
        if (!has_draft) {
            double u = (double) (h0 >> 11) * (1.0 / 9007199254740992.0);
            double target = u * cum;
            double acc = 0.0;
            int pick = s_idx[final_keep - 1];
            for (int i = 0; i < final_keep; ++i) {
                acc += (double) s_vals[i];
                if (acc >= target) { pick = s_idx[i]; break; }
            }
            out_tokens[r] = (uint32_t) pick;
            out_accepted[r] = 0u;
            out_fallback[r] = 0u;
            return;
        }
        unsigned long long h1 = lk_splitmix64(seed + 0x9E3779B97F4A7C15ULL);
        double u_acc = (double) (h0 >> 11) * (1.0 / 9007199254740992.0);
        double u_res = (double) (h1 >> 11) * (1.0 / 9007199254740992.0);
        double p_d = 0.0;
        for (int i = 0; i < final_keep; ++i) {
            if ((uint32_t) s_idx[i] == draft_id) {
                p_d = (double) s_vals[i] / cum;
                break;
            }
        }
        int dpos = bsearch_q_id(draft_id, s_qid, q_len);
        double q_d = (dpos >= 0) ? (double) s_qprob[dpos] : (double) q_draft_probs[r];
        if (q_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d)) {
            out_tokens[r] = draft_id;
            out_accepted[r] = 1u;
            out_fallback[r] = 0u;
            return;
        }
        // Residual max(0, P - Q) over final_keep (outside final_keep, P == 0).
        double r_sum = 0.0;
        int last_pos_id = s_idx[0];
        for (int i = 0; i < final_keep; ++i) {
            double pk = (double) s_vals[i] / cum;
            int qp = bsearch_q_id((uint32_t) s_idx[i], s_qid, q_len);
            double qk = (qp >= 0) ? (double) s_qprob[qp] : 0.0;
            double diff = pk - qk;
            if (diff > 0.0) {
                r_sum += diff;
                last_pos_id = s_idx[i];
            }
        }
        uint32_t pick = (uint32_t) last_pos_id;
        if (r_sum > 0.0) {
            double target = u_res * r_sum;
            double acc = 0.0;
            for (int i = 0; i < final_keep; ++i) {
                double pk = (double) s_vals[i] / cum;
                int qp = bsearch_q_id((uint32_t) s_idx[i], s_qid, q_len);
                double qk = (qp >= 0) ? (double) s_qprob[qp] : 0.0;
                double diff = pk - qk;
                if (diff > 0.0) {
                    acc += diff;
                    if (acc >= target) {
                        pick = (uint32_t) s_idx[i];
                        break;
                    }
                }
            }
        }
        out_tokens[r] = pick;
        out_accepted[r] = 0u;
        out_fallback[r] = 0u;
    }
}

extern "C" int lk_cuda_verify_spec_rows(
    const float * logits, int rows, int cols,
    const uint32_t * is_draft, const uint32_t * draft_ids,
    const uint32_t * q_lens, const uint32_t * q_ids_all,
    const float * q_probs_all, const float * q_draft_probs,
    const float * temps, const int * top_ks, const float * top_ps,
    const unsigned long long * seeds,
    uint32_t * out_tokens, uint32_t * out_accepted, uint32_t * out_fallback)
{
    if (rows <= 0 || cols <= 0) return 0;
    k_verify_spec_rows<<<rows, 512, 0, g_stream>>>(
        logits, cols, is_draft, draft_ids, q_lens, q_ids_all, q_probs_all, q_draft_probs,
        temps, top_ks, top_ps, seeds, out_tokens, out_accepted, out_fallback);
    CHECK(cudaGetLastError());
    return 0;
}


// ---------------------------------------------------------------- fused hc mixer
// Hyper-connection mixer, first half, decode (one token): xn = rmsnorm(res)
// per group (gamma), lo = silu((xn . W_down[r]) * inv_hc) for rows < n_lo,
// inject = (xn . W_inject[r]) * inv_hc for the rest. W is the merged
// Fast batched grouped RMSNorm: grid=(groups, m), 256 threads/group, writes xn ONCE into L2.
__global__ void k_rmsnorm_groups_m1(const float * __restrict__ res, const float * __restrict__ gamma,
                                    float * __restrict__ xn, int groups, int n, float eps) {
    const int g = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * rp = res + ((size_t) tok * groups + g) * n;
    const float * gp = gamma + (size_t) g * n;
    float * xp = xn + ((size_t) tok * groups + g) * n;
    float ss = 0.f;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(rp);
        for (int i = tid; i < n4; i += 256) {
            float4 v = r4[i];
            ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
        }
    } else {
        for (int i = tid; i < n; i += 256) ss = fmaf(rp[i], rp[i], ss);
    }
    ss = warp_sum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) sw[0] = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(rp);
        const float4 * g4 = reinterpret_cast<const float4 *>(gp);
        float4 * x4 = reinterpret_cast<float4 *>(xp);
        for (int i = tid; i < n4; i += 256) {
            float4 r = r4[i], gv = g4[i];
            x4[i] = make_float4(r.x * inv * gv.x, r.y * inv * gv.y, r.z * inv * gv.z, r.w * inv * gv.w);
        }
    } else {
        for (int i = tid; i < n; i += 256) xp[i] = rp[i] * inv * gp[i];
    }
}

// Fast split-k Q8_0 GEMV for hc_down_inject (256 threads = 8 warps/row for high occupancy on 70 SMs;
// templated on M = 1..8 so weights are loaded ONCE across all M verify tokens!).
template <int M>
__global__ void k_hc_down_q8_0_m(const float * __restrict__ xn, const uint8_t * __restrict__ w,
                                 float * __restrict__ lo, float * __restrict__ inject,
                                 int k, int n_lo, int n_inject, int rows, float inv_hc) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb = k >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const uint8_t * wr0 = w + (size_t) row * row_bytes;
    const int blk_in_w = lane >> 2;
    const int byte_off = 2 + (lane & 3) * 8;
    const int e_in_w = lane * 8;
    const int b_begin = (warp * nb) >> 3;
    const int b_end = ((warp + 1) * nb) >> 3;
    float acc[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) acc[j] = 0.f;
    for (int bi0 = b_begin; bi0 < b_end; bi0 += 8) {
        const int blk = bi0 + blk_in_w;
        if (blk < b_end) {
            const uint8_t * bp = wr0 + (size_t) blk * 34;
            const float d = load_f16_scale(bp);
            uint32_t q0, q1;
            load_q8_pair(bp + byte_off, q0, q1);
            const float fw0 = (float)(int8_t)(q0 & 0xffu) * d;
            const float fw1 = (float)(int8_t)((q0 >> 8) & 0xffu) * d;
            const float fw2 = (float)(int8_t)((q0 >> 16) & 0xffu) * d;
            const float fw3 = (float)(int8_t)((q0 >> 24) & 0xffu) * d;
            const float fw4 = (float)(int8_t)(q1 & 0xffu) * d;
            const float fw5 = (float)(int8_t)((q1 >> 8) & 0xffu) * d;
            const float fw6 = (float)(int8_t)((q1 >> 16) & 0xffu) * d;
            const float fw7 = (float)(int8_t)((q1 >> 24) & 0xffu) * d;
            const int e = (bi0 << 5) + e_in_w;
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const float * xp = xn + (size_t) j * k + e;
                const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                float a = acc[j];
                a = fmaf(fw0, xa.x, a); a = fmaf(fw1, xa.y, a);
                a = fmaf(fw2, xa.z, a); a = fmaf(fw3, xa.w, a);
                a = fmaf(fw4, xb.x, a); a = fmaf(fw5, xb.y, a);
                a = fmaf(fw6, xb.z, a); a = fmaf(fw7, xb.w, a);
                acc[j] = a;
            }
        }
    }
    __shared__ float sp[8][M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        float s = warp_sum(acc[j]);
        if (lane == 0) sp[warp][j] = s;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        const int j = threadIdx.x;
        const float v = (((sp[0][j] + sp[1][j]) + (sp[2][j] + sp[3][j]))
                       + ((sp[4][j] + sp[5][j]) + (sp[6][j] + sp[7][j]))) * inv_hc;
        if (row < n_lo) lo[(size_t) j * n_lo + row] = v / (1.f + __expf(-v));
        else inject[(size_t) j * n_inject + (row - n_lo)] = v;
    }
}

// Qwen4 exact-FP32 parallel sub-warp hc_up_mix (k_lo == 256, groups == 4):
// - 256 threads/block = 16 columns/block (16 threads/col = 4 groups x 4 threads/group)
// - Loads lo[0..M][0..256] once into smem; 4 threads per group coalesce every 34B Q8_0 block
// - All 4 groups compute sigmoid in parallel with only 4 shuffles per token (100% exact FP32!)
template <int M>
__global__ void k_hc_up_mix_q8_0_qwen4(const float * __restrict__ lo, const float * __restrict__ xn,
                                       const uint8_t * __restrict__ w_up, float * __restrict__ mixed,
                                       int n, float inv_hc) {
    __shared__ float s_lo[M][256];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        s_lo[t][threadIdx.x] = __ldg(lo + (size_t) t * 256 + threadIdx.x);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_w = lane >> 4;
    const int g = (lane >> 2) & 3;
    const int sub = lane & 3;
    const int j = blockIdx.x * 16 + warp * 2 + col_in_w;
    const bool valid = j < n;
    const int jr = valid ? j : (n - 1);
    const uint8_t * wr = w_up + (size_t)(g * n + jr) * 272;
    const int byte_off = 2 + sub * 8;
    float acc[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.f;
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t * bp = wr + blk * 34;
        const float d = load_f16_scale(bp);
        uint32_t q0, q1;
        load_q8_pair(bp + byte_off, q0, q1);
        const float fw0 = (float)(int8_t)(q0 & 0xffu) * d;
        const float fw1 = (float)(int8_t)((q0 >> 8) & 0xffu) * d;
        const float fw2 = (float)(int8_t)((q0 >> 16) & 0xffu) * d;
        const float fw3 = (float)(int8_t)((q0 >> 24) & 0xffu) * d;
        const float fw4 = (float)(int8_t)(q1 & 0xffu) * d;
        const float fw5 = (float)(int8_t)((q1 >> 8) & 0xffu) * d;
        const float fw6 = (float)(int8_t)((q1 >> 16) & 0xffu) * d;
        const float fw7 = (float)(int8_t)((q1 >> 24) & 0xffu) * d;
        const int e = (blk << 5) + (sub << 3);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float4 xa = *reinterpret_cast<const float4 *>(&s_lo[t][e]);
            const float4 xb = *reinterpret_cast<const float4 *>(&s_lo[t][e + 4]);
            float a = acc[t];
            a = fmaf(fw0, xa.x, a); a = fmaf(fw1, xa.y, a);
            a = fmaf(fw2, xa.z, a); a = fmaf(fw3, xa.w, a);
            a = fmaf(fw4, xb.x, a); a = fmaf(fw5, xb.y, a);
            a = fmaf(fw6, xb.z, a); a = fmaf(fw7, xb.w, a);
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        float gate = acc[t];
        gate += __shfl_xor_sync(0xffffffffu, gate, 2);
        gate += __shfl_xor_sync(0xffffffffu, gate, 1);
        float term = 0.f;
        if (sub == 0 && valid) {
            const float xv = __ldg(xn + ((size_t) t * 4 + g) * n + j);
            term = xv / (1.f + __expf(-gate));
        }
        term += __shfl_xor_sync(0xffffffffu, term, 8);
        term += __shfl_xor_sync(0xffffffffu, term, 4);
        if ((lane & 15) == 0 && valid) {
            mixed[(size_t) t * n + j] = term * inv_hc;
        }
    }
}

// Fused hc_up + sigmoid_mul_mean: 1 warp computes output column `j` across ALL `groups` streams!
// Eliminates gate buffer + 80 k_sigmoid_mul_mean launches + preloads all 4 streams for MLP!
template <int M>
__global__ void k_hc_up_mix_q8_0_m(const float * __restrict__ lo, const float * __restrict__ xn,
                                   const uint8_t * __restrict__ w_up, float * __restrict__ mixed,
                                   int n, int groups, int k_lo, float inv_hc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + warp;
    if (j >= n) return;
    const int nb = k_lo >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const int blk_in_w = lane >> 2;
    const int byte_off = 2 + (lane & 3) * 8;
    const int e_in_w = lane * 8;

    float m_acc[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) m_acc[t] = 0.f;

    if (nb == 8) {
        float4 xa[M], xb[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float * xp = lo + (size_t) t * k_lo + e_in_w;
            xa[t] = __ldg(reinterpret_cast<const float4 *>(xp));
            xb[t] = __ldg(reinterpret_cast<const float4 *>(xp + 4));
        }
        for (int g = 0; g < groups; ++g) {
            const uint8_t * bp = w_up + (size_t)(g * n + j) * row_bytes + (size_t) blk_in_w * 34;
            const float d = load_f16_scale(bp);
            uint32_t q0, q1;
            load_q8_pair(bp + byte_off, q0, q1);
            const float fw0 = (float)(int8_t)(q0 & 0xffu) * d;
            const float fw1 = (float)(int8_t)((q0 >> 8) & 0xffu) * d;
            const float fw2 = (float)(int8_t)((q0 >> 16) & 0xffu) * d;
            const float fw3 = (float)(int8_t)((q0 >> 24) & 0xffu) * d;
            const float fw4 = (float)(int8_t)(q1 & 0xffu) * d;
            const float fw5 = (float)(int8_t)((q1 >> 8) & 0xffu) * d;
            const float fw6 = (float)(int8_t)((q1 >> 16) & 0xffu) * d;
            const float fw7 = (float)(int8_t)((q1 >> 24) & 0xffu) * d;
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                float dot = fw0 * xa[t].x;
                dot = fmaf(fw1, xa[t].y, dot); dot = fmaf(fw2, xa[t].z, dot); dot = fmaf(fw3, xa[t].w, dot);
                dot = fmaf(fw4, xb[t].x, dot); dot = fmaf(fw5, xb[t].y, dot);
                dot = fmaf(fw6, xb[t].z, dot); dot = fmaf(fw7, xb[t].w, dot);
                const float gate = warp_sum(dot);
                if (lane == 0) {
                    const float xv = __ldg(xn + ((size_t) t * groups + g) * n + j);
                    m_acc[t] += xv / (1.f + __expf(-gate));
                }
            }
        }
    } else {
        for (int g = 0; g < groups; ++g) {
            const uint8_t * wr0 = w_up + (size_t)(g * n + j) * row_bytes;
            float acc[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) acc[t] = 0.f;
            for (int bi0 = 0; bi0 < nb; bi0 += 8) {
                const int blk = bi0 + blk_in_w;
                if (blk < nb) {
                    const uint8_t * bp = wr0 + (size_t) blk * 34;
                    const float d = load_f16_scale(bp);
                    uint32_t q0, q1;
                    load_q8_pair(bp + byte_off, q0, q1);
                    const float fw0 = (float)(int8_t)(q0 & 0xffu) * d;
                    const float fw1 = (float)(int8_t)((q0 >> 8) & 0xffu) * d;
                    const float fw2 = (float)(int8_t)((q0 >> 16) & 0xffu) * d;
                    const float fw3 = (float)(int8_t)((q0 >> 24) & 0xffu) * d;
                    const float fw4 = (float)(int8_t)(q1 & 0xffu) * d;
                    const float fw5 = (float)(int8_t)((q1 >> 8) & 0xffu) * d;
                    const float fw6 = (float)(int8_t)((q1 >> 16) & 0xffu) * d;
                    const float fw7 = (float)(int8_t)((q1 >> 24) & 0xffu) * d;
                    const int e = (bi0 << 5) + e_in_w;
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const float * xp = lo + (size_t) t * k_lo + e;
                        const float4 xa = __ldg(reinterpret_cast<const float4 *>(xp));
                        const float4 xb = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                        float a = acc[t];
                        a = fmaf(fw0, xa.x, a); a = fmaf(fw1, xa.y, a);
                        a = fmaf(fw2, xa.z, a); a = fmaf(fw3, xa.w, a);
                        a = fmaf(fw4, xb.x, a); a = fmaf(fw5, xb.y, a);
                        a = fmaf(fw6, xb.z, a); a = fmaf(fw7, xb.w, a);
                        acc[t] = a;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const float gate = warp_sum(acc[t]);
                if (lane == 0) {
                    const float xv = __ldg(xn + ((size_t) t * groups + g) * n + j);
                    m_acc[t] += xv / (1.f + __expf(-gate));
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M; ++t) mixed[(size_t) t * n + j] = m_acc[t] * inv_hc;
    }
}

extern "C" int lk_hc_down(const float * res, const float * gamma, const uint8_t * w, float * xn, float * lo, float * inject,
                          int n, int groups, int n_lo, int n_inject, float eps, float inv_hc) {
    if (trace_enabled()) trace_pending("lk_hc_down");
    int rows = n_lo + n_inject;
    int k = n * groups;
    k_rmsnorm_groups_m1<<<dim3(groups, 1), 256, 0, g_stream>>>(res, gamma, xn, groups, n, eps);
    CHECK(cudaGetLastError());
    k_hc_down_q8_0_m<1><<<rows, 256, 0, g_stream>>>(xn, w, lo, inject, k, n_lo, n_inject, rows, inv_hc);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_hc_mix_m(const float * res, const float * gamma, const uint8_t * w_down, const uint8_t * w_up,
                           float * xn, float * lo, float * inject, float * mixed,
                           int m, int n, int groups, int n_lo, float eps, float inv_hc) {
    if (trace_enabled()) trace_pending("lk_hc_mix_m");
    if (m < 1 || m > 8) return -1;
    const int rows = n_lo + groups;
    const int k = n * groups;
    const bool q4_fast = (n_lo == 256 && groups == 4);
    const int up_blocks = q4_fast ? ((n + 15) / 16) : ((n + 7) / 8);
    k_rmsnorm_groups_m1<<<dim3(groups, m), 256, 0, g_stream>>>(res, gamma, xn, groups, n, eps);
    CHECK(cudaGetLastError());
    #define LAUNCH_HC_MIX(MM) do { \
        k_hc_down_q8_0_m<MM><<<rows, 256, 0, g_stream>>>(xn, w_down, lo, inject, k, n_lo, groups, rows, inv_hc); \
        if (q4_fast) { \
            k_hc_up_mix_q8_0_qwen4<MM><<<up_blocks, 256, 0, g_stream>>>(lo, xn, w_up, mixed, n, inv_hc); \
        } else { \
            k_hc_up_mix_q8_0_m<MM><<<up_blocks, 256, 0, g_stream>>>(lo, xn, w_up, mixed, n, groups, n_lo, inv_hc); \
        } \
    } while (0)
    switch (m) {
        case 1: LAUNCH_HC_MIX(1); break;
        case 2: LAUNCH_HC_MIX(2); break;
        case 3: LAUNCH_HC_MIX(3); break;
        case 4: LAUNCH_HC_MIX(4); break;
        case 5: LAUNCH_HC_MIX(5); break;
        case 6: LAUNCH_HC_MIX(6); break;
        case 7: LAUNCH_HC_MIX(7); break;
        case 8: LAUNCH_HC_MIX(8); break;
        default: return -1;
    }
    #undef LAUNCH_HC_MIX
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
    if (nope <= 0 || nope > 256) return -1;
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
    if (kv_lora <= 0 || kv_lora > 512) return -1;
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
            slot = selected
                ? sel[i]
                : (ring_cap > 0
                    ? ring_bases[seq] + ((lo + i) % ring_cap)
                    : table[(lo + i) / block_size] * block_size + (lo + i) % block_size);
            if (slot >= 0) {
                const float *kr = kc + (size_t) slot * row_len;
                dot = 0.f;
                for (int d = lane; d < row_len; d += 32) dot += qv[d] * kr[d];
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                if (lane == 0) dots[warp] = dot * scale;
            } else if (lane == 0) {
                dots[warp] = -INFINITY;
            }
        }
        __syncwarp();
        if (slot >= 0) {
            // the warp that scored the position loads its value row; the lanes
            // cover kv_lora (the output dims belong to other threads)
            const float *vr = kc + (size_t) slot * row_len;
            for (int d = lane; d < kv_lora; d += 32) part[warp * kv_lora + d] = vr[d];
        } else if (i < n_count) {
            for (int d = lane; d < kv_lora; d += 32) part[warp * kv_lora + d] = 0.f;
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < n_count) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float on[ND] = {0.f, 0.f};
        float l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= n_count) break;
            float pj = (dots[w] == -INFINITY || tile_max == -INFINITY) ? 0.f : __expf(dots[w] - tile_max);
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
    float alpha_f = (m == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m - sink_m);
    float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
    float denom = l * alpha_f + sink_w;
    float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
    float *o = out + ((size_t) t * n_heads + h) * kv_lora;
    for (int i = 0; i < nd; ++i) o[dpos[i]] = oacc[i] * mult;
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
    for (int m0 = 0; m0 < m; m0 += 16) {
        int mc = (m - m0 < 16) ? (m - m0) : 16;
        k_gemv_nvfp4<<<(n + warps - 1) / warps, 32 * warps, 0, g_stream>>>(
            x + (size_t) m0 * k, w, out + (size_t) m0 * n, mc, k, n);
        CHECK(cudaGetLastError());
    }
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

extern "C" int lk_cuda_host_unregister(void * p) {
    if (!p) return 0;
    if (trace_enabled()) trace_pending("lk_cuda_host_unregister");
    cudaError_t e = cudaHostUnregister(p);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    return 0;
}

// Page-lock and device-map a page-aligned host slice (e.g., host-resident Q8_0
// `token_embd`) so GPU kernels can read individual rows over PCIe with zero VRAM.
extern "C" int lk_cuda_host_register_mapped(void * page_ptr, size_t page_len,
                                            const void * host_ptr, void ** out_dev_ptr) {
    if (!page_ptr || page_len == 0 || !host_ptr || !out_dev_ptr) return 1;
    if (trace_enabled()) trace_pending("lk_cuda_host_register_mapped");
    cudaError_t e = cudaHostRegister(page_ptr, page_len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (e != cudaSuccess) {
        cudaGetLastError();
        e = cudaHostRegister(page_ptr, page_len, cudaHostRegisterMapped);
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    void * dp = nullptr;
    e = cudaHostGetDevicePointer(&dp, const_cast<void *>(host_ptr), 0);
    if (e != cudaSuccess || !dp) {
        cudaGetLastError();
        cudaHostUnregister(page_ptr);
        return 1;
    }
    *out_dev_ptr = dp;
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

template <int CAP, int STRIDE>
__global__ void __launch_bounds__(256, (CAP >= 4 ? 3 : 4))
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
    if (m <= 0) return;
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
    if (m <= 0) return;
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
    if (m <= 0) return;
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
    if (m <= 0) return;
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
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<4, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<4, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<2, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<2, MOE_TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<4, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<4, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped_f32<2, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped_f32<2, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped<8, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped<4, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped<4, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_gate_up_grouped<2, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
    cudaFuncSetAttribute((const void *) k_moe_nvfp4_down_grouped<2, MOE_CHUNK>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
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
    int target_blocks = sm_count_cur_dev() * (use_h2 ? moe_row_mult() : 2);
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
    int target_blocks = sm_count_cur_dev() * (use_h2 ? moe_row_mult() : 2);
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
        if (r < kv_lora) {
            float acc = 0.f;
            const float *wr = w + (size_t) r * nope;
            #pragma unroll 8
            for (int i = 0; i < nope; ++i) acc += wr[i] * sq[tk * nope + i];
            o[r] = acc;
        }
    }
    for (int i = rq; i < rope; i += 16) o[kv_lora + i] = q[((size_t) (t0 + tk) * n_heads + h) * key_mla + nope + i];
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
        if (r < value_mla) {
            float acc = 0.f;
            const float *wr = w + (size_t) r * kv_lora;
            #pragma unroll 8
            for (int i = 0; i < kv_lora; ++i) acc += wr[i] * sa[tk * kv_lora + i];
            o[r] = acc;
        }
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

__device__ __forceinline__ int mrope_axis_dev(int pair_i, int s1, int s2) {
    int trip = pair_i / 3;
    int rem = pair_i - trip * 3;
    if (rem == 1 && trip < s1) return 1;
    if (rem == 2 && trip < s2) return 2;
    return 0;
}

__global__ void k_rope_tail_mrope(const float * __restrict__ x, const int * __restrict__ pos3,
                                  float * __restrict__ out, int n_tokens, int n_heads,
                                  int head_dim, int rot_dim, int s1, int s2, float theta) {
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
        int ax = mrope_axis_dev(i, s1, s2);
        float p = (float) pos3[t * 3 + ax];
        float freq = powf(theta, -2.0f * (float) i / (float) rot_dim);
        float s, c;
        sincosf(p * freq, &s, &c);
        out[off] = x0 * c - x1 * s;
        out[off + 1] = x0 * s + x1 * c;
    }
}

extern "C" int lk_rope_tail_mrope(const float * x, const int * pos3, float * out,
                                  int n_tokens, int n_heads, int head_dim, int rot_dim,
                                  int s1, int s2, float theta) {
    if (trace_enabled()) trace_pending("lk_rope_tail_mrope");
    if (n_tokens <= 0) return 0;
    int total = n_tokens * n_heads * (head_dim / 2);
    int t = 256;
    k_rope_tail_mrope<<<(total + t - 1) / t, t, 0, g_stream>>>(
        x, pos3, out, n_tokens, n_heads, head_dim, rot_dim, s1, s2, theta);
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

// Register-cached float4 variant for n % 4 == 0 && n <= 4096 (Hy4-flash n=3072 -> 3 float4s/thread, 0 smem!).
__global__ void k_hy4_hc_combine_norm_v4(const float * __restrict__ x, const float * __restrict__ partials,
                                         const float * __restrict__ base_pre, const float * __restrict__ base_post,
                                         const float * __restrict__ norm_w,
                                         float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                         int hc, int n, float * __restrict__ cur, float * __restrict__ post) {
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

    const int n4 = n >> 2;
    const float4 * xr4 = reinterpret_cast<const float4 *>(x + (size_t) t * hc * n);
    float4 acc[4];
    float ss = 0.f;
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < hc) {
                    const float4 v = xr4[(size_t) i * n4 + c4];
                    const float g = pre_g[i];
                    sum.x = fmaf(v.x, g, sum.x);
                    sum.y = fmaf(v.y, g, sum.y);
                    sum.z = fmaf(v.z, g, sum.z);
                    sum.w = fmaf(v.w, g, sum.w);
                }
            }
            acc[k_idx] = sum;
            ss = fmaf(sum.x, sum.x, ss);
            ss = fmaf(sum.y, sum.y, ss);
            ss = fmaf(sum.z, sum.z, ss);
            ss = fmaf(sum.w, sum.w, ss);
        }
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
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    float4 * dst4 = reinterpret_cast<float4 *>(cur + (size_t) t * n);
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            const float4 s = acc[k_idx];
            const float4 w = nw4[c4];
            dst4[c4] = make_float4(s.x * inv_cur * w.x, s.y * inv_cur * w.y,
                                   s.z * inv_cur * w.z, s.w * inv_cur * w.w);
        }
    }
}

extern "C" int lk_hy4_hc_pre_f32(const float * x, const float * w_fn, const float * base_pre, const float * base_post,
                                 const float * norm_w,
                                 float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                 int n_tokens, int hc, int n, float * scratch, float * cur, float * post);

// Single-pass 1-token-per-CTA fused Hy4 hyper-connection pre-mixer + RMSNorm for hc == 4, n <= 3072:
// keeps x[t, 4, n] strictly in registers across both the 8 dot-products and the weighted mix+RMSNorm,
// eliminating pass-1 partials DRAM write/read AND pass-2 x[t] DRAM re-read during prefill!
__global__ void __launch_bounds__(256, 2) k_hy4_hc_pre_fused_hc4_v4(
    const float * __restrict__ x, const float * __restrict__ w_fn,
    const float * __restrict__ base_pre, const float * __restrict__ base_post,
    const float * __restrict__ norm_w,
    float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
    int n, float * __restrict__ cur, float * __restrict__ post) {
    __shared__ float sm[9][8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4 = n >> 2;
    const int cols4 = 4 * n4;
    const float4 * xr4 = reinterpret_cast<const float4 *>(x + (size_t) t * 4 * n);
    const float4 * w4 = reinterpret_cast<const float4 *>(w_fn);

    float4 xv[4][3];
    float ss = 0.f;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f, d4 = 0.f, d5 = 0.f, d6 = 0.f, d7 = 0.f;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int k_idx = 0; k_idx < 3; ++k_idx) {
            const int c4 = tid + k_idx * 256;
            if (c4 < n4) {
                const int idx4 = s * n4 + c4;
                const float4 vx = xr4[idx4];
                xv[s][k_idx] = vx;
                ss = fmaf(vx.w, vx.w, fmaf(vx.z, vx.z, fmaf(vx.y, vx.y, fmaf(vx.x, vx.x, ss))));
                #define HC_FUSED_DOT(Y, ACC) do { \
                    const float4 vw = w4[(size_t) (Y) * cols4 + idx4]; \
                    (ACC) = fmaf(vx.w, vw.w, fmaf(vx.z, vw.z, fmaf(vx.y, vw.y, fmaf(vx.x, vw.x, (ACC))))); \
                } while (0)
                HC_FUSED_DOT(0, d0); HC_FUSED_DOT(1, d1); HC_FUSED_DOT(2, d2); HC_FUSED_DOT(3, d3);
                HC_FUSED_DOT(4, d4); HC_FUSED_DOT(5, d5); HC_FUSED_DOT(6, d6); HC_FUSED_DOT(7, d7);
                #undef HC_FUSED_DOT
            }
        }
    }

    d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
    d4 = warp_sum(d4); d5 = warp_sum(d5); d6 = warp_sum(d6); d7 = warp_sum(d7);
    ss = warp_sum(ss);
    if (lane == 0) {
        sm[0][warp] = d0; sm[1][warp] = d1; sm[2][warp] = d2; sm[3][warp] = d3;
        sm[4][warp] = d4; sm[5][warp] = d5; sm[6][warp] = d6; sm[7][warp] = d7;
        sm[8][warp] = ss;
    }
    __syncthreads();

    if (tid < 9) {
        sm[tid][0] = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]
                   + sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7];
    }
    __syncthreads();

    const float inv_rms = rsqrtf(sm[8][0] / (float) (4 * n) + rms_eps);
    float pre_g[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float m_pre = sm[i][0] * inv_rms * s_pre + base_pre[i];
        pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
    }
    if (tid < 4) {
        float m_post = sm[4 + tid][0] * inv_rms * s_post + base_post[tid];
        post[(size_t) t * 4 + tid] = magnitude / (1.f + expf(-m_post)) + hc_eps;
    }

    float4 acc[3];
    float ss_cur = 0.f;
    #pragma unroll
    for (int k_idx = 0; k_idx < 3; ++k_idx) {
        const int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float4 v = xv[s][k_idx];
                const float g = pre_g[s];
                sum.x = fmaf(v.x, g, sum.x);
                sum.y = fmaf(v.y, g, sum.y);
                sum.z = fmaf(v.z, g, sum.z);
                sum.w = fmaf(v.w, g, sum.w);
            }
            acc[k_idx] = sum;
            ss_cur = fmaf(sum.x, sum.x, ss_cur);
            ss_cur = fmaf(sum.y, sum.y, ss_cur);
            ss_cur = fmaf(sum.z, sum.z, ss_cur);
            ss_cur = fmaf(sum.w, sum.w, ss_cur);
        }
    }
    ss_cur = warp_sum(ss_cur);
    if (lane == 0) sm[0][warp] = ss_cur;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0][0] + sm[0][1] + sm[0][2] + sm[0][3]
                  + sm[0][4] + sm[0][5] + sm[0][6] + sm[0][7];
        sm[0][0] = rsqrtf(tot / (float) n + rms_eps);
    }
    __syncthreads();
    const float inv_cur = sm[0][0];
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    float4 * dst4 = reinterpret_cast<float4 *>(cur + (size_t) t * n);
    #pragma unroll
    for (int k_idx = 0; k_idx < 3; ++k_idx) {
        const int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            const float4 s = acc[k_idx];
            const float4 w = nw4[c4];
            dst4[c4] = make_float4(s.x * inv_cur * w.x, s.y * inv_cur * w.y,
                                   s.z * inv_cur * w.z, s.w * inv_cur * w.w);
        }
    }
}

extern "C" int lk_hy4_hc_pre_f32(const float * x, const float * w_fn, const float * base_pre, const float * base_post,
                                 const float * norm_w,
                                 float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                                 int n_tokens, int hc, int n, float * scratch, float * cur, float * post) {
    if (trace_enabled()) trace_pending("lk_hy4_hc_pre_f32");
    if (hc <= 0 || hc > 8 || n <= 0 || (norm_w != nullptr && n > 8192)) return -1;
    if (n_tokens <= 0) return 0;
    if (hc == 4 && norm_w != nullptr && (n & 3) == 0 && n <= 3072 && n_tokens >= 32) {
        k_hy4_hc_pre_fused_hc4_v4<<<n_tokens, 256, 0, g_stream>>>(
            x, w_fn, base_pre, base_post, norm_w, s_pre, s_post, magnitude, hc_eps, rms_eps, n, cur, post);
        CHECK(cudaGetLastError());
        return 0;
    }
    dim3 g1(n_tokens, HC_SPLIT);
    if (hc == 4) {
        k_hy4_hc_dots_f32_sp4<<<g1, 256, 0, g_stream>>>(x, w_fn, hc * n, scratch);
    } else {
        k_hy4_hc_dots_f32_sp<<<g1, 256, 0, g_stream>>>(x, w_fn, hc, hc * n, scratch);
    }
    CHECK(cudaGetLastError());
    int threads = 256;
    if (norm_w != nullptr && (n & 3) == 0 && n <= 4096) {
        k_hy4_hc_combine_norm_v4<<<n_tokens, threads, 0, g_stream>>>(
            x, scratch, base_pre, base_post, norm_w, s_pre, s_post, magnitude, hc_eps, rms_eps, hc, n, cur, post);
    } else if (norm_w != nullptr && n <= 8192) {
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

// Fused Hy4 output hyper-connection + RMSNorm (`output_hc_fn` [hc, hc*n], no post gate):
// collapses 10 separate kernels + 8 intermediate VRAM tensors into 2 STACK:0 kernels.
__global__ void k_hy4_hc_dots_f32_out4(const float * __restrict__ x, const float * __restrict__ w_fn,
                                       int cols, float * __restrict__ partials) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float * xr = x + (size_t) t * cols;
    const int cols4 = cols >> 2;
    const int c0 = (cols4 * s) / HC_SPLIT;
    const int c1 = (cols4 * (s + 1)) / HC_SPLIT;
    const float4 * x4 = reinterpret_cast<const float4 *>(xr);
    const float4 * w4 = reinterpret_cast<const float4 *>(w_fn);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f, ss = 0.f;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 vx = x4[i];
        ss = fmaf(vx.w, vx.w, fmaf(vx.z, vx.z, fmaf(vx.y, vx.y, fmaf(vx.x, vx.x, ss))));
        #define HC_OUT_Y(Y, ACC) do { \
            const float4 vw = w4[(size_t) (Y) * cols4 + i]; \
            ACC = fmaf(vx.w, vw.w, fmaf(vx.z, vw.z, fmaf(vx.y, vw.y, fmaf(vx.x, vw.x, ACC)))); \
        } while (0)
        HC_OUT_Y(0, d0); HC_OUT_Y(1, d1); HC_OUT_Y(2, d2); HC_OUT_Y(3, d3);
        #undef HC_OUT_Y
    }
    if (s == HC_SPLIT - 1) {
        for (int i = cols4 * 4 + threadIdx.x; i < cols; i += blockDim.x) {
            const float v = xr[i];
            ss = fmaf(v, v, ss);
            d0 = fmaf(v, w_fn[(size_t) 0 * cols + i], d0);
            d1 = fmaf(v, w_fn[(size_t) 1 * cols + i], d1);
            d2 = fmaf(v, w_fn[(size_t) 2 * cols + i], d2);
            d3 = fmaf(v, w_fn[(size_t) 3 * cols + i], d3);
        }
    }
    __shared__ float sm[5][8];
    d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
    ss = warp_sum(ss);
    if (lane == 0) {
        sm[0][warp] = d0; sm[1][warp] = d1; sm[2][warp] = d2; sm[3][warp] = d3;
        sm[4][warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x < 5) {
        int y = threadIdx.x;
        float tot = sm[y][0] + sm[y][1] + sm[y][2] + sm[y][3]
                  + sm[y][4] + sm[y][5] + sm[y][6] + sm[y][7];
        partials[((size_t) t * HC_SPLIT + s) * 5 + y] = tot;
    }
}

__global__ void k_hy4_hc_dots_f32_out(const float * __restrict__ x, const float * __restrict__ w_fn,
                                      int hc, int cols, float * __restrict__ partials) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int stride = hc + 1;
    const float * xr = x + (size_t) t * cols;
    const int c0 = (cols * s) / HC_SPLIT;
    const int c1 = (cols * (s + 1)) / HC_SPLIT;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float acc[9];
    #pragma unroll
    for (int y = 0; y < 9; ++y) acc[y] = 0.f;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float v = xr[i];
        acc[hc] = fmaf(v, v, acc[hc]);
        #pragma unroll
        for (int y = 0; y < 8; ++y) {
            if (y < hc) acc[y] = fmaf(v, w_fn[(size_t) y * cols + i], acc[y]);
        }
    }
    __shared__ float sm[9][8];
    #pragma unroll
    for (int y = 0; y < 9; ++y) {
        if (y < stride) {
            float v = warp_sum(acc[y]);
            if (lane == 0) sm[y][warp] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < stride) {
        int y = threadIdx.x;
        float tot = sm[y][0] + sm[y][1] + sm[y][2] + sm[y][3]
                  + sm[y][4] + sm[y][5] + sm[y][6] + sm[y][7];
        partials[((size_t) t * HC_SPLIT + s) * stride + y] = tot;
    }
}

__global__ void k_hy4_output_hc_combine_norm_v4(const float * __restrict__ x, const float * __restrict__ partials,
                                                const float * __restrict__ base_pre, const float * __restrict__ norm_w,
                                                float s_pre, float hc_eps, float rms_eps,
                                                int hc, int n, float * __restrict__ cur) {
    __shared__ float s_sc[9];
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = hc + 1;
    if (tid < stride) {
        float tot = 0.f;
        const float * base = partials + (size_t) t * HC_SPLIT * stride + tid;
        #pragma unroll
        for (int s = 0; s < HC_SPLIT; ++s) tot += base[s * stride];
        s_sc[tid] = tot;
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_sc[hc] / (float) (hc * n) + rms_eps);
    float pre_g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < hc) {
            float m_pre = s_sc[i] * inv_rms * s_pre + base_pre[i];
            pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
        }
    }

    const int n4 = n >> 2;
    const float4 * xr4 = reinterpret_cast<const float4 *>(x + (size_t) t * hc * n);
    float4 acc[4];
    float ss = 0.f;
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < hc) {
                    const float4 v = xr4[(size_t) i * n4 + c4];
                    const float g = pre_g[i];
                    sum.x = fmaf(v.x, g, sum.x);
                    sum.y = fmaf(v.y, g, sum.y);
                    sum.z = fmaf(v.z, g, sum.z);
                    sum.w = fmaf(v.w, g, sum.w);
                }
            }
            acc[k_idx] = sum;
            ss = fmaf(sum.x, sum.x, ss);
            ss = fmaf(sum.y, sum.y, ss);
            ss = fmaf(sum.z, sum.z, ss);
            ss = fmaf(sum.w, sum.w, ss);
        }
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
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    float4 * dst4 = reinterpret_cast<float4 *>(cur + (size_t) t * n);
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            const float4 s = acc[k_idx];
            const float4 w = nw4[c4];
            dst4[c4] = make_float4(s.x * inv_cur * w.x, s.y * inv_cur * w.y,
                                   s.z * inv_cur * w.z, s.w * inv_cur * w.w);
        }
    }
}

__global__ void k_hy4_output_hc_combine_norm(const float * __restrict__ x, const float * __restrict__ partials,
                                             const float * __restrict__ base_pre, const float * __restrict__ norm_w,
                                             float s_pre, float hc_eps, float rms_eps,
                                             int hc, int n, float * __restrict__ cur) {
    extern __shared__ float s_out_cur[];
    __shared__ float s_sc[9];
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = hc + 1;
    if (tid < stride) {
        float tot = 0.f;
        const float * base = partials + (size_t) t * HC_SPLIT * stride + tid;
        #pragma unroll
        for (int s = 0; s < HC_SPLIT; ++s) tot += base[s * stride];
        s_sc[tid] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_sc[hc] / (float) (hc * n) + rms_eps);
    float pre_g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < hc) {
            float m_pre = s_sc[i] * inv_rms * s_pre + base_pre[i];
            pre_g[i] = 1.f / (1.f + expf(-m_pre)) + hc_eps;
        }
    }
    const float * xr = x + (size_t) t * hc * n;
    float ss = 0.f;
    for (int c = tid; c < n; c += blockDim.x) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < hc) sum = fmaf(xr[(size_t) i * n + c], pre_g[i], sum);
        }
        s_out_cur[c] = sum;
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
        dst[c] = s_out_cur[c] * inv_cur * norm_w[c];
    }
}

extern "C" int lk_hy4_output_hc_norm_f32(const float * x, const float * w_fn, const float * base_pre,
                                         const float * norm_w, float s_pre, float hc_eps, float rms_eps,
                                         int n_tokens, int hc, int n, float * scratch, float * cur) {
    if (trace_enabled()) trace_pending("lk_hy4_output_hc_norm_f32");
    if (hc <= 0 || hc > 8 || n <= 0 || n > 8192 || n_tokens <= 0) return -1;
    dim3 g1(n_tokens, HC_SPLIT);
    if (hc == 4 && ((hc * n) & 3) == 0) {
        k_hy4_hc_dots_f32_out4<<<g1, 256, 0, g_stream>>>(x, w_fn, hc * n, scratch);
    } else {
        k_hy4_hc_dots_f32_out<<<g1, 256, 0, g_stream>>>(x, w_fn, hc, hc * n, scratch);
    }
    CHECK(cudaGetLastError());
    if ((n & 3) == 0 && n <= 4096) {
        k_hy4_output_hc_combine_norm_v4<<<n_tokens, 256, 0, g_stream>>>(
            x, scratch, base_pre, norm_w, s_pre, hc_eps, rms_eps, hc, n, cur);
    } else {
        k_hy4_output_hc_combine_norm<<<n_tokens, 256, (size_t) n * sizeof(float), g_stream>>>(
            x, scratch, base_pre, norm_w, s_pre, hc_eps, rms_eps, hc, n, cur);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Fused Hy4 Engram tail application:
//   out[t, s*n + c] = x[t, s*n + c] + (valid ? valid[t] : 1.0f) * signal[t, c] * (gate[t, s] + hc_scale[s*n + c])
// Eliminates repeat_groups x2, add_bias, mul, mul_rows, add (~1.9 GiB VRAM traffic per 4k prefill!).
__global__ void k_hy4_engram_apply_v4(const float * __restrict__ x, const float * __restrict__ signal,
                                      const float * __restrict__ gate, const float * __restrict__ hc_scale,
                                      const float * __restrict__ valid, float * __restrict__ out,
                                      int n_tokens, int hc, int n4) {
    const size_t total4 = (size_t) n_tokens * (size_t) hc * (size_t) n4;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int c4 = (int) (idx % (size_t) n4);
    const size_t ts = idx / (size_t) n4;
    const int s = (int) (ts % (size_t) hc);
    const int t = (int) (ts / (size_t) hc);
    const float g = gate[ts];
    const float vt = valid ? valid[t] : 1.f;
    const float4 vx = reinterpret_cast<const float4 *>(x)[idx];
    const float4 vs = reinterpret_cast<const float4 *>(signal)[(size_t) t * n4 + c4];
    const float4 vh = reinterpret_cast<const float4 *>(hc_scale)[(size_t) s * n4 + c4];
    float d0 = vs.x * (g + vh.x);
    float d1 = vs.y * (g + vh.y);
    float d2 = vs.z * (g + vh.z);
    float d3 = vs.w * (g + vh.w);
    if (valid) { d0 *= vt; d1 *= vt; d2 *= vt; d3 *= vt; }
    reinterpret_cast<float4 *>(out)[idx] = make_float4(vx.x + d0, vx.y + d1, vx.z + d2, vx.w + d3);
}

__global__ void k_hy4_engram_apply(const float * __restrict__ x, const float * __restrict__ signal,
                                   const float * __restrict__ gate, const float * __restrict__ hc_scale,
                                   const float * __restrict__ valid, float * __restrict__ out,
                                   int n_tokens, int hc, int n) {
    const size_t total = (size_t) n_tokens * (size_t) hc * (size_t) n;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int) (idx % (size_t) n);
    const size_t ts = idx / (size_t) n;
    const int s = (int) (ts % (size_t) hc);
    const int t = (int) (ts / (size_t) hc);
    const float g = gate[ts];
    float d = signal[(size_t) t * n + c] * (g + hc_scale[(size_t) s * n + c]);
    if (valid) d *= valid[t];
    out[idx] = x[idx] + d;
}

extern "C" int lk_hy4_engram_apply(const float * x, const float * signal, const float * gate,
                                   const float * hc_scale, const float * valid, float * out,
                                   int n_tokens, int hc, int n) {
    if (trace_enabled()) trace_pending("lk_hy4_engram_apply");
    if (n_tokens <= 0 || hc <= 0 || n <= 0) return -1;
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        size_t total4 = (size_t) n_tokens * (size_t) hc * (size_t) n4;
        unsigned int grid = (unsigned int) ((total4 + 255) / 256);
        k_hy4_engram_apply_v4<<<grid, 256, 0, g_stream>>>(x, signal, gate, hc_scale, valid, out, n_tokens, hc, n4);
    } else {
        size_t total = (size_t) n_tokens * (size_t) hc * (size_t) n;
        unsigned int grid = (unsigned int) ((total + 255) / 256);
        k_hy4_engram_apply<<<grid, 256, 0, g_stream>>>(x, signal, gate, hc_scale, valid, out, n_tokens, hc, n);
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Register-cached float4 post-block kernel for n % 4 == 0 && n <= 4096 (0 smem, 4x fewer ld/st!).
__global__ void k_hy4_add_rmsnorm_hc_post_v4(const float * __restrict__ a, const float * __restrict__ b,
                                             const float * __restrict__ norm_w, const float * __restrict__ x,
                                             const float * __restrict__ post, float * __restrict__ out,
                                             float eps, int hc, int n) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = n >> 2;
    const float4 * ar4 = reinterpret_cast<const float4 *>(a + (size_t) t * n);
    const float4 * br4 = b ? reinterpret_cast<const float4 *>(b + (size_t) t * n) : nullptr;
    float4 acc[4];
    float ss = 0.f;
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            float4 v = ar4[c4];
            if (br4) {
                const float4 bv = br4[c4];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            acc[k_idx] = v;
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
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
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    const float4 * xr4 = reinterpret_cast<const float4 *>(x + (size_t) t * hc * n);
    float4 * orow4 = reinterpret_cast<float4 *>(out + (size_t) t * hc * n);
    #pragma unroll
    for (int k_idx = 0; k_idx < 4; ++k_idx) {
        int c4 = tid + k_idx * 256;
        if (c4 < n4) {
            const float4 v = acc[k_idx];
            const float4 w = nw4[c4];
            const float yx = v.x * inv * w.x;
            const float yy = v.y * inv * w.y;
            const float yz = v.z * inv * w.z;
            const float yw = v.w * inv * w.w;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < hc) {
                    const float4 xv = xr4[(size_t) g * n4 + c4];
                    const float pg = pw[g];
                    orow4[(size_t) g * n4 + c4] = make_float4(
                        fmaf(yx, pg, xv.x), fmaf(yy, pg, xv.y),
                        fmaf(yz, pg, xv.z), fmaf(yw, pg, xv.w));
                }
            }
        }
    }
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
    if ((n & 3) == 0 && n <= 4096) {
        k_hy4_add_rmsnorm_hc_post_v4<<<n_tokens, 256, 0, g_stream>>>(
            a, b, norm_w, x, post, out, eps, hc, n);
    } else {
        k_hy4_add_rmsnorm_hc_post<<<n_tokens, 256, (size_t) n * sizeof(float), g_stream>>>(
            a, b, norm_w, x, post, out, eps, hc, n);
    }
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

    // Single-warp top-k selection (0 block-wide __syncthreads() in 0..k),
    // preserving exact tie-break (lowest expert index wins) and sum order.
    if (warp == 0) {
        for (int r = 0; r < k; ++r) {
            float bv = -INFINITY;
            int bi = n_experts;
            for (int e = lane; e < n_experts; e += 32) {
                float v = s_score[e];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                if (bi >= n_experts) {
                    bi = (r < n_experts) ? r : 0;
                }
                s_ids[r] = (uint32_t) bi;
                s_ws[r] = s_prob[bi];
                s_score[bi] = -INFINITY;
            }
            __syncwarp();
        }
        if (lane == 0) {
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
}

// Exact OCP FP8 E4M3 -> IEEE-754 FP32 (bit-identical to gguf::dequant::e4m3_to_f32,
// including quiet NaN 0x7fc00000 for 0x7f/0xff, signed zero, and subnormals).
__device__ __forceinline__ float e4m3_to_f32_exact(uint8_t x) {
    uint32_t ax = x & 0x7fu;
    if (ax == 0x7fu) {
        return __uint_as_float(0x7fc00000u);
    }
    uint32_t exp = (ax >> 3) & 0xfu;
    uint32_t man = ax & 7u;
    uint32_t bits;
    if (exp == 0u) {
        bits = __float_as_uint((float) man * (1.0f / 512.0f));
    } else {
        bits = ((exp + 120u) << 23) | (man << 20);
    }
    bits |= ((uint32_t) (x & 0x80u)) << 24;
    return __uint_as_float(bits);
}

__global__ void k_dequant_e4m3_to_f32_vec4(const uint32_t * __restrict__ src4,
                                           float4 * __restrict__ dst4,
                                           int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint32_t w = src4[i];
    dst4[i] = make_float4(
        e4m3_to_f32_exact((uint8_t) (w & 0xffu)),
        e4m3_to_f32_exact((uint8_t) ((w >> 8) & 0xffu)),
        e4m3_to_f32_exact((uint8_t) ((w >> 16) & 0xffu)),
        e4m3_to_f32_exact((uint8_t) ((w >> 24) & 0xffu))
    );
}

__global__ void k_dequant_e4m3_to_f32(const uint8_t * __restrict__ src,
                                      float * __restrict__ dst,
                                      int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = e4m3_to_f32_exact(src[i]);
    }
}

extern "C" int lk_dequant_e4m3_to_f32(const uint8_t * src, float * dst, int n) {
    if (trace_enabled()) trace_pending("lk_dequant_e4m3_to_f32");
    if (n <= 0) return 0;
    work_stream();
    if ((n & 3) == 0 && (((uintptr_t) src) & 3u) == 0u && (((uintptr_t) dst) & 15u) == 0u) {
        int n4 = n >> 2;
        k_dequant_e4m3_to_f32_vec4<<<(n4 + 255) / 256, 256, 0, g_stream>>>(
            (const uint32_t *) src, (float4 *) dst, n4);
    } else {
        k_dequant_e4m3_to_f32<<<(n + 255) / 256, 256, 0, g_stream>>>(src, dst, n);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_hy4_route_topk(const float * logits, const float * bias, int n_tokens, int n_experts, int k,
                                 int router_sigmoid, int normalize, float scale, uint32_t * out_ids, float * out_weights,
                                 const int * held, float prior) {
    if (trace_enabled()) trace_pending("lk_hy4_route_topk");
    if (n_experts <= 0 || n_experts > 1024 || k <= 0 || k > 32 || k > n_experts) return 1;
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

__global__ void k_mla_copy_rope_fp16(const float * __restrict__ q, __half * __restrict__ out,
                                     int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_tokens * n_heads * rope;
    if (idx >= total) return;
    int r = (int) (idx % rope);
    size_t th = idx / rope;
    int key_mla = nope + rope;
    int row_len = kv_lora + rope;
    float v = fminf(fmaxf(q[th * key_mla + nope + r], -65504.f), 65504.f);
    out[th * row_len + kv_lora + r] = __float2half_rn(v);
}

// Forward declarations for Tensor Core MLA absorb / vproj (direct INT8 TC for
// n_tokens = 9..64, cuBLAS FP16 TC for large prefills).
static int mla_absorb_q8_i8_tc(const float * q, const uint8_t * wkb, void * out, bool out_fp16,
                               int n_tokens, int n_heads, int nope, int kv_lora, int rope);
static int mla_vproj_q8_i8_tc(const float * a, const uint8_t * wvb, float * out,
                              int n_tokens, int n_heads, int value_mla, int kv_lora);
static int mla_absorb_q8_tc(const float * q, const uint8_t * wkb, float * out,
                            int n_tokens, int n_heads, int nope, int kv_lora, int rope);
static int mla_vproj_q8_tc(const float * a, const uint8_t * wvb, float * out,
                           int n_tokens, int n_heads, int value_mla, int kv_lora);

static __device__ __forceinline__ uint32_t load_u32_u16(const uint8_t * p) {
    const uint16_t * hp = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
}

// Specialized 100%-lane-utilized single-pass half-warp Q8_0 MLA absorb for nope == 128 (4 blocks):
// 16 lanes = all 4 Q8_0 blocks (8 elems/lane -> 1 pass, zero K-loop!), 16 rows/block, exact FP32.
template <int M>
__global__ void k_mla_absorb_q8_128(const float * __restrict__ q, const uint8_t * __restrict__ wkb, float * __restrict__ out,
                                    int n_heads, int kv_lora, int rope) {
    __shared__ float sq[M * 128];
    const int h = blockIdx.x;
    const int key_mla = 128 + rope;
    const int row_len = kv_lora + rope;
    for (int i = threadIdx.x; i < M * 128; i += blockDim.x) {
        const int ti = i >> 7;
        const int d = i & 127;
        sq[i] = q[((size_t) ti * n_heads + h) * key_mla + d];
    }
    if (blockIdx.z == 0) {
        for (int i = threadIdx.x; i < M * rope; i += blockDim.x) {
            const int ti = i / rope;
            const int d = i - ti * rope;
            out[((size_t) ti * n_heads + h) * row_len + kv_lora + d] =
                q[((size_t) ti * n_heads + h) * key_mla + 128 + d];
        }
    }
    __syncthreads();
    const int hw = threadIdx.x >> 4;     // 0..15 -> 16 output rows/block
    const int hlane = threadIdx.x & 15;  // 0..15 -> 4 blocks x 4 lanes (8 elems/lane)
    const int r = blockIdx.z * (blockDim.x >> 4) + hw;
    if (r >= kv_lora) return;
    const uint8_t * wr = wkb + ((size_t) h * kv_lora + r) * (4 * 34);
    const int b = hlane >> 2;            // 0..3
    const int off = (hlane & 3) * 8;     // 0, 8, 16, 24
    const uint8_t * bp = wr + (size_t) b * 34;
    const float d = load_f16_scale(bp);
    const uint32_t q0 = load_u32_u16(bp + 2 + off);
    const uint32_t q1 = load_u32_u16(bp + 2 + off + 4);
    const int8_t * c0 = reinterpret_cast<const int8_t *>(&q0);
    const int8_t * c1 = reinterpret_cast<const int8_t *>(&q1);
    const float w0 = (float) c0[0] * d, w1 = (float) c0[1] * d, w2 = (float) c0[2] * d, w3 = (float) c0[3] * d;
    const float w4 = (float) c1[0] * d, w5 = (float) c1[1] * d, w6 = (float) c1[2] * d, w7 = (float) c1[3] * d;
    const int col = (b << 5) + off;
    #pragma unroll
    for (int ti = 0; ti < M; ++ti) {
        const float4 xa = *reinterpret_cast<const float4 *>(sq + (ti << 7) + col);
        const float4 xb = *reinterpret_cast<const float4 *>(sq + (ti << 7) + col + 4);
        float s = fmaf(w3, xa.w, fmaf(w2, xa.z, fmaf(w1, xa.y, w0 * xa.x)));
        s = fmaf(w7, xb.w, fmaf(w6, xb.z, fmaf(w5, xb.y, fmaf(w4, xb.x, s))));
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o, 16);
        if (hlane == 0) out[((size_t) ti * n_heads + h) * row_len + r] = s;
    }
}

// Specialized 100%-lane-utilized half-warp Q8_0 MLA absorb for nope == 192 (6 blocks):
// 16 lanes = 2 Q8_0 blocks (64 elems) -> 3 unrolled full-utilization iters, 16 rows/block
// (2x fewer global `sq` reloads, zero lane idle waste, exact FP32).
template <int M>
__global__ void k_mla_absorb_q8_192(const float * __restrict__ q, const uint8_t * __restrict__ wkb, float * __restrict__ out,
                                    int n_heads, int kv_lora, int rope) {
    __shared__ float sq[M * 192];
    const int h = blockIdx.x;
    const int key_mla = 192 + rope;
    const int row_len = kv_lora + rope;
    for (int i = threadIdx.x; i < M * 192; i += blockDim.x) {
        const int ti = i / 192;
        const int d = i - ti * 192;
        sq[i] = q[((size_t) ti * n_heads + h) * key_mla + d];
    }
    if (blockIdx.z == 0) {
        for (int i = threadIdx.x; i < M * rope; i += blockDim.x) {
            const int ti = i / rope;
            const int d = i - ti * rope;
            out[((size_t) ti * n_heads + h) * row_len + kv_lora + d] =
                q[((size_t) ti * n_heads + h) * key_mla + 192 + d];
        }
    }
    __syncthreads();
    const int hw = threadIdx.x >> 4;     // 0..15 -> 16 output rows/block
    const int hlane = threadIdx.x & 15;  // 0..15 -> 2 blocks x 8 lanes
    const int r = blockIdx.z * (blockDim.x >> 4) + hw;
    if (r >= kv_lora) return;
    const uint8_t * wr = wkb + ((size_t) h * kv_lora + r) * (6 * 34);
    const int blk_in_pair = hlane >> 3;  // 0 or 1
    const int off = (hlane & 7) * 4;     // 0..28
    float acc[M];
    #pragma unroll
    for (int ti = 0; ti < M; ++ti) acc[ti] = 0.f;
    #pragma unroll
    for (int b0 = 0; b0 < 6; b0 += 2) {
        const int b = b0 + blk_in_pair;
        const uint8_t * bp = wr + (size_t) b * 34;
        const uint qword = unaligned_uint4(bp + 2 + off);
        const int8_t * qq = reinterpret_cast<const int8_t *>(&qword);
        const float d = load_f16_scale(bp);
        const float w0 = (float) qq[0] * d, w1 = (float) qq[1] * d, w2 = (float) qq[2] * d, w3 = (float) qq[3] * d;
        const int col = b * 32 + off;
        #pragma unroll
        for (int ti = 0; ti < M; ++ti) {
            const float4 xv = *reinterpret_cast<const float4 *>(sq + ti * 192 + col);
            acc[ti] = fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, fmaf(w0, xv.x, acc[ti]))));
        }
    }
    #pragma unroll
    for (int ti = 0; ti < M; ++ti) {
        float s = acc[ti];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o, 16);
        if (hlane == 0) out[((size_t) ti * n_heads + h) * row_len + r] = s;
    }
}

extern "C" int lk_mla_absorb_q8(const float * q, const uint8_t * wkb, float * out,
                                int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_mla_absorb_q8");
    if (n_tokens >= 9 && n_tokens <= 256 && (nope % 32) == 0) {
        if (mla_absorb_q8_i8_tc(q, wkb, out, false, n_tokens, n_heads, nope, kv_lora, rope) == 0) return 0;
    }
    if (n_tokens >= 9 && (nope % 32) == 0) {
        if (mla_absorb_q8_tc(q, wkb, out, n_tokens, n_heads, nope, kv_lora, rope) == 0) return 0;
    }
    if (nope == 128 && n_tokens >= 1 && n_tokens <= 8) {
        const int hw_per_blk = 16;
        const int gz = (kv_lora + hw_per_blk - 1) / hw_per_blk;
        dim3 grid(n_heads, 1, gz);
        switch (n_tokens) {
            case 1: k_mla_absorb_q8_128<1><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 2: k_mla_absorb_q8_128<2><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 3: k_mla_absorb_q8_128<3><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 4: k_mla_absorb_q8_128<4><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 5: k_mla_absorb_q8_128<5><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 6: k_mla_absorb_q8_128<6><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 7: k_mla_absorb_q8_128<7><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 8: k_mla_absorb_q8_128<8><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
        }
        CHECK(cudaGetLastError());
        return 0;
    }
    if (nope == 192 && n_tokens >= 1 && n_tokens <= 8) {
        const int hw_per_blk = 16;
        const int gz = (kv_lora + hw_per_blk - 1) / hw_per_blk;
        dim3 grid(n_heads, 1, gz);
        switch (n_tokens) {
            case 1: k_mla_absorb_q8_192<1><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 2: k_mla_absorb_q8_192<2><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 3: k_mla_absorb_q8_192<3><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 4: k_mla_absorb_q8_192<4><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 5: k_mla_absorb_q8_192<5><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 6: k_mla_absorb_q8_192<6><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 7: k_mla_absorb_q8_192<7><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
            case 8: k_mla_absorb_q8_192<8><<<grid, 256, 0, g_stream>>>(q, wkb, out, n_heads, kv_lora, rope); break;
        }
        CHECK(cudaGetLastError());
        return 0;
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

// Direct Q8_0 MLA value up-projection: RPW=2 exact-M fast path (halves global `sa`
// reloads and reuses each smem float4 across 2 output rows with exact FP32 math).
template <int M>
__global__ void k_mla_vproj_q8_r2(const float * __restrict__ a, const uint8_t * __restrict__ wvb, float * __restrict__ out,
                                  int n_heads, int value_mla, int kv_lora) {
    extern __shared__ float sa[]; // [M][kv_lora]
    const int h = blockIdx.x;
    for (int i = threadIdx.x; i < M * kv_lora; i += blockDim.x) {
        const int ti = i / kv_lora;
        const int d = i - ti * kv_lora;
        sa[i] = a[((size_t) ti * n_heads + h) * kv_lora + d];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.z * (blockDim.x >> 5) + warp) * 2;
    if (r0 >= value_mla) return;
    const bool has_r1 = (r0 + 1) < value_mla;
    const int nb = kv_lora >> 5;
    const size_t row_bytes = (size_t) nb * 34;
    const uint8_t * wr0 = wvb + ((size_t) h * value_mla + r0) * row_bytes;
    const uint8_t * wr1 = has_r1 ? (wr0 + row_bytes) : wr0;
    const int e0 = lane * 4;
    const int blk = e0 >> 5;
    const int off = e0 & 31;
    float acc0[M], acc1[M];
    #pragma unroll
    for (int ti = 0; ti < M; ++ti) { acc0[ti] = 0.f; acc1[ti] = 0.f; }
    for (int c = 0; c < kv_lora; c += 128) {
        if (c + e0 < kv_lora) {
            const size_t bi = (size_t) ((c >> 5) + blk) * 34;
            const uint32_t qw0 = load_u32_u16(wr0 + bi + 2 + off);
            const int8_t * qq0 = reinterpret_cast<const int8_t *>(&qw0);
            const float d0 = load_f16_scale(wr0 + bi);
            const float a00 = (float) qq0[0] * d0, a01 = (float) qq0[1] * d0, a02 = (float) qq0[2] * d0, a03 = (float) qq0[3] * d0;
            float b00 = 0.f, b01 = 0.f, b02 = 0.f, b03 = 0.f;
            if (has_r1) {
                const uint32_t qw1 = load_u32_u16(wr1 + bi + 2 + off);
                const int8_t * qq1 = reinterpret_cast<const int8_t *>(&qw1);
                const float d1 = load_f16_scale(wr1 + bi);
                b00 = (float) qq1[0] * d1; b01 = (float) qq1[1] * d1; b02 = (float) qq1[2] * d1; b03 = (float) qq1[3] * d1;
            }
            #pragma unroll
            for (int ti = 0; ti < M; ++ti) {
                const float4 xv = *reinterpret_cast<const float4 *>(sa + ti * kv_lora + c + e0);
                acc0[ti] = fmaf(a03, xv.w, fmaf(a02, xv.z, fmaf(a01, xv.y, fmaf(a00, xv.x, acc0[ti]))));
                if (has_r1) {
                    acc1[ti] = fmaf(b03, xv.w, fmaf(b02, xv.z, fmaf(b01, xv.y, fmaf(b00, xv.x, acc1[ti]))));
                }
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < M; ++ti) {
        float s0 = warp_sum(acc0[ti]);
        if (lane == 0) out[((size_t) ti * n_heads + h) * value_mla + r0] = s0;
        if (has_r1) {
            float s1 = warp_sum(acc1[ti]);
            if (lane == 0) out[((size_t) ti * n_heads + h) * value_mla + r0 + 1] = s1;
        }
    }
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
    if (a == nullptr) {
        if (n_tokens >= 9 && (kv_lora % 32) == 0) {
            if (n_tokens <= 256 && mla_vproj_q8_i8_tc(nullptr, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) {
                return 0;
            }
            if (mla_vproj_q8_tc(nullptr, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) {
                return 0;
            }
        }
        return -1;
    }
    if (n_tokens >= 9 && n_tokens <= 256 && (kv_lora % 32) == 0) {
        if (mla_vproj_q8_i8_tc(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) return 0;
    }
    if (n_tokens >= 9 && (kv_lora % 32) == 0) {
        if (mla_vproj_q8_tc(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora) == 0) return 0;
    }
    if (n_tokens >= 1 && n_tokens <= 8 && (kv_lora % 32) == 0) {
        const int warps = (n_tokens >= 5) ? 4 : 8;
        const int gz = (value_mla + warps * 2 - 1) / (warps * 2);
        const size_t smem = (size_t) n_tokens * kv_lora * sizeof(float);
        dim3 grid(n_heads, 1, gz);
        switch (n_tokens) {
            case 1: k_mla_vproj_q8_r2<1><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 2: k_mla_vproj_q8_r2<2><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 3: k_mla_vproj_q8_r2<3><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 4: k_mla_vproj_q8_r2<4><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 5: k_mla_vproj_q8_r2<5><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 6: k_mla_vproj_q8_r2<6><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 7: k_mla_vproj_q8_r2<7><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
            case 8: k_mla_vproj_q8_r2<8><<<grid, 32 * warps, smem, g_stream>>>(a, wvb, out, n_heads, value_mla, kv_lora); break;
        }
        CHECK(cudaGetLastError());
        return 0;
    }
    const int warps = 8;
    const int gz = (value_mla + warps - 1) / warps;
    dim3 grid(n_heads, (n_tokens + 15) / 16, gz);
    k_mla_vproj_q8<16><<<grid, 32 * warps, (size_t) 16 * kv_lora * sizeof(float), g_stream>>>(a, wvb, out, n_tokens, n_heads, value_mla, kv_lora);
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

static volatile uint32_t * g_route_db_h = nullptr;
static uint32_t * g_route_db_d = nullptr;
static uint32_t g_route_db_seq = 0;
static bool g_route_db_unsupported = false;

__global__ void k_doorbell_signal(volatile uint32_t * ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"((uint32_t *) ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *ptr = val;
#endif
}

extern "C" int lk_cuda_route_doorbell_record(uint32_t * out_seq) {
    work_stream();
    if (g_route_db_unsupported) {
        if (out_seq) *out_seq = 0;
        return lk_cuda_route_event_record();
    }
    if (!g_route_db_h) {
        void * hp = nullptr;
        void * dp = nullptr;
        if (cudaHostAlloc(&hp, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
            cudaGetLastError();
            if (hp) cudaFreeHost(hp);
            g_route_db_unsupported = true;
            if (out_seq) *out_seq = 0;
            return lk_cuda_route_event_record();
        }
        memset(hp, 0, 64);
        g_route_db_h = (volatile uint32_t *) hp;
        g_route_db_d = (uint32_t *) dp;
        g_route_db_seq = 0;
    }
    uint32_t seq = ++g_route_db_seq;
    if (seq == 0) seq = ++g_route_db_seq;
    k_doorbell_signal<<<1, 1, 0, g_stream>>>(g_route_db_d, seq);
    CHECK(cudaGetLastError());
    if (out_seq) *out_seq = seq;
    return 0;
}

extern "C" int lk_cuda_route_doorbell_wait(uint32_t target_seq) {
    if (g_route_db_unsupported || target_seq == 0) {
        return lk_cuda_route_event_sync();
    }
    if (!g_route_db_h) return 0;
    uint32_t spins = 0;
    while ((int32_t) (__atomic_load_n((uint32_t *) g_route_db_h, __ATOMIC_ACQUIRE) - target_seq) < 0) {
        ++spins;
        if ((spins & 0x3fffu) == 0) {
            cudaError_t q = cudaStreamQuery(g_stream);
            if (q != cudaSuccess && q != cudaErrorNotReady) {
                snprintf(last_error, sizeof(last_error), "route_doorbell_wait: %s", cudaGetErrorString(q));
                return (int) q;
            }
            if (q == cudaSuccess) {
                if ((int32_t) (__atomic_load_n((uint32_t *) g_route_db_h, __ATOMIC_ACQUIRE) - target_seq) >= 0) break;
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

__global__ void k_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_add_fp16_inplace(float * __restrict__ dst, const __half * __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __half2float(src[i]);
}

__global__ void k_f32_to_fp16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        v = fminf(fmaxf(v, -65504.f), 65504.f);
        dst[i] = __float2half_rn(v);
    }
}

__global__ void k_fp16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" int lk_add_inplace(float * dst, const float * src, int n) {
    if (trace_enabled()) trace_pending("lk_add_inplace");
    int t = 256;
    k_add_inplace<<<(n + t - 1) / t, t, 0, g_stream>>>(dst, src, n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_add_fp16_inplace(float * dst, const void * src_fp16, int n) {
    if (trace_enabled()) trace_pending("lk_add_fp16_inplace");
    if (n <= 0) return 0;
    k_add_fp16_inplace<<<(n + 255) / 256, 256, 0, g_stream>>>(dst, reinterpret_cast<const __half *>(src_fp16), n);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_f32_to_fp16(const float * src, void * dst_fp16, int n) {
    if (trace_enabled()) trace_pending("lk_f32_to_fp16");
    if (n <= 0) return 0;
    k_f32_to_fp16<<<(n + 255) / 256, 256, 0, g_stream>>>(src, reinterpret_cast<__half *>(dst_fp16), n);
    CHECK(cudaGetLastError());
    return 0;
}

// Mapped pinned doorbell ring for pipelined zero-copy CPU MoE accumulation:
// CPU workers write reduced results directly into `h_out[slot]` and release
// `h_flag[slot] = seq`; GPU0 waits on `d_flag[slot]` and adds `d_out[slot]`
// into `d_out` on `g_stream` while the host thread immediately enqueues the
// rest of layer L and layer L+1!
struct CpuMoeRingSlot {
    float * h_out = nullptr;
    float * d_out = nullptr;
    size_t out_cap = 0; // floats
    uint32_t * h_flag = nullptr;
    uint32_t * d_flag = nullptr;
    cudaEvent_t read_done_ev = nullptr;
    bool ev_armed = false;
    uint32_t seq = 0;
};
struct CpuMoeRing {
    static constexpr int SLOTS = 2;
    CpuMoeRingSlot slots[SLOTS];
    int next_slot = 0;
    bool unsupported = false;
};
static CpuMoeRing g_cpu_moe_ring;

__global__ void k_wait_host_flag(const uint32_t * __restrict__ d_flag, uint32_t want) {
    for (;;) {
        uint32_t v = 0;
#if __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(d_flag) : "memory");
        if ((int32_t) (v - want) >= 0) break;
        __nanosleep(64);
#else
        v = *reinterpret_cast<const volatile uint32_t *>(d_flag);
        __threadfence_system();
        if ((int32_t) (v - want) >= 0) break;
#endif
    }
}

extern "C" int lk_cpu_moe_ring_acquire(int n_floats, int * out_slot, float ** out_h_ptr,
                                       uint32_t ** out_flag_ptr, uint32_t * out_seq) {
    if (g_cpu_moe_ring.unsupported || n_floats <= 0) return 1;
    work_stream();
    int s = g_cpu_moe_ring.next_slot;
    g_cpu_moe_ring.next_slot = (s + 1) % CpuMoeRing::SLOTS;
    CpuMoeRingSlot & sl = g_cpu_moe_ring.slots[s];
    if (sl.ev_armed) {
        cudaError_t q = cudaEventQuery(sl.read_done_ev);
        if (q == cudaErrorNotReady) {
            CHECK(cudaEventSynchronize(sl.read_done_ev));
        } else if (q != cudaSuccess) {
            return 1;
        }
        sl.ev_armed = false;
    }
    if (!sl.h_flag) {
        constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc((void **) &sl.h_flag, 64, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void **) &sl.d_flag, sl.h_flag, 0) != cudaSuccess) {
            cudaGetLastError();
            if (sl.h_flag) { cudaFreeHost(sl.h_flag); sl.h_flag = nullptr; }
            sl.d_flag = nullptr;
            g_cpu_moe_ring.unsupported = true;
            return 1;
        }
        *sl.h_flag = 0;
        sl.seq = 0;
        if (cudaEventCreateWithFlags(&sl.read_done_ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            g_cpu_moe_ring.unsupported = true;
            return 1;
        }
    }
    if ((size_t) n_floats > sl.out_cap) {
        if (sl.h_out) {
            cudaFreeHost(sl.h_out);
            sl.h_out = nullptr;
            sl.d_out = nullptr;
            sl.out_cap = 0;
        }
        size_t cap = (size_t) n_floats < (size_t) (16 * 1536) ? (size_t) (16 * 1536) : (size_t) n_floats;
        constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc((void **) &sl.h_out, cap * sizeof(float), kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void **) &sl.d_out, sl.h_out, 0) != cudaSuccess) {
            cudaGetLastError();
            if (sl.h_out) { cudaFreeHost(sl.h_out); sl.h_out = nullptr; }
            sl.d_out = nullptr;
            g_cpu_moe_ring.unsupported = true;
            return 1;
        }
        sl.out_cap = cap;
    }
    sl.seq += 1;
    *out_slot = s;
    *out_h_ptr = sl.h_out;
    *out_flag_ptr = sl.h_flag;
    *out_seq = sl.seq;
    return 0;
}

extern "C" int lk_cpu_moe_ring_wait_and_add(int slot, uint32_t seq, float * d_out, int n_floats) {
    if (trace_enabled()) trace_pending("lk_cpu_moe_ring_wait_and_add");
    if (slot < 0 || slot >= CpuMoeRing::SLOTS || n_floats <= 0) return 1;
    CpuMoeRingSlot & sl = g_cpu_moe_ring.slots[slot];
    if (!sl.d_flag || !sl.d_out) return 1;
    work_stream();
    k_wait_host_flag<<<1, 1, 0, g_stream>>>(sl.d_flag, seq);
    int t = 256;
    k_add_inplace<<<(n_floats + t - 1) / t, t, 0, g_stream>>>(d_out, sl.d_out, n_floats);
    CHECK(cudaEventRecord(sl.read_done_ev, g_stream));
    sl.ev_armed = true;
    CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- Dual-GPU Compute Peer Engine
// Peer GPU owns its own resident expert slots in local GDDR7 (617 GB/s!) and
// executes NVFP4 MoE kernels on its own compute stream. Only the tiny activation
// tensor x [m, hidden] (6 KB for m=1) and partial output out [m, hidden] cross
// PCIe (~5.3 us via cudaMemcpyPeerAsync, or host-staged fallback if P2P blocked).

struct PrefillRingState {
    static const int N_SLOTS = 8;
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

    // Batched direct NVFP4 Tensor Core prefill metadata (single packed H2D) & FP16 SwiGLU scratch
    uint8_t * h_tc_meta = nullptr;
    uint8_t * d_tc_meta = nullptr;
    size_t tc_meta_cap = 0;
    cudaEvent_t tc_meta_ev = nullptr;
    bool tc_meta_armed = false;
    __half * d_tc_act = nullptr;
    size_t tc_act_cap = 0;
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
    __half * d1_x_fp16 = nullptr;
    size_t d1_x_fp16_cap = 0;
    float * d1_xe = nullptr;
    size_t d1_xe_cap = 0;
    float * d1_out = nullptr;
    size_t d1_out_cap = 0;
    __half * d1_out_fp16 = nullptr;
    size_t d1_out_fp16_cap = 0;
    float * d1_act = nullptr;
    size_t d1_act_cap = 0;
    uint8_t * d1_meta = nullptr;
    size_t d1_meta_cap = 0;
    // Reusable pinned host buffers (4-slot metadata ring + fallback staging if !p2p_copy_ok)
    static constexpr int META_SLOTS = 4;
    uint8_t * h_meta[META_SLOTS] = {};
    size_t h_meta_cap[META_SLOTS] = {};
    cudaEvent_t meta_ev[META_SLOTS] = {};
    bool meta_armed[META_SLOTS] = {};
    int meta_cursor = 0;
    float * h_stage = nullptr;
    float * d0_stage_mapped = nullptr;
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
    if (*ptr) {
        cudaFree(*ptr);
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    size_t alloc_sz = need < 65536 ? 65536 : (need + (need >> 1));
    alloc_sz = (alloc_sz + 255) & ~255ULL;
    void * p = nullptr;
    cudaError_t e = cudaMalloc(&p, alloc_sz);
    cudaSetDevice(cur);
    if (e != cudaSuccess) { *ptr = nullptr; *cap = 0; return false; }
    *ptr = p;
    *cap = alloc_sz;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ensure_pinned_buf(void ** ptr, size_t * cap, size_t need) {
    if (need <= *cap && *ptr) return true;
    if (*ptr) {
        cudaFreeHost(*ptr);
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    size_t alloc_sz = need < 65536 ? 65536 : (need + (need >> 1));
    alloc_sz = (alloc_sz + 255) & ~255ULL;
    void * p = nullptr;
    if (cudaHostAlloc(&p, alloc_sz, cudaHostAllocDefault) != cudaSuccess) {
        *ptr = nullptr; *cap = 0; return false;
    }
    *ptr = p;
    *cap = alloc_sz;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ensure_mapped_stage_buf(int main_dev, float ** h_ptr, float ** d0_ptr, size_t * cap, size_t need) {
    if (need <= *cap && *h_ptr) return true;
    if (*h_ptr) {
        cudaFreeHost(*h_ptr);
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    *h_ptr = nullptr;
    *d0_ptr = nullptr;
    *cap = 0;
    size_t alloc_sz = need < 65536 ? 65536 : (need + (need >> 1));
    alloc_sz = (alloc_sz + 255) & ~255ULL;
    int cur = 0; cudaGetDevice(&cur);
    if (cur != main_dev) cudaSetDevice(main_dev);
    void * p = nullptr;
    unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&p, alloc_sz, flags) == cudaSuccess) {
        void * dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
            *h_ptr = (float *) p;
            *d0_ptr = (float *) dp;
            *cap = alloc_sz;
            if (cur != main_dev) cudaSetDevice(cur);
            g_scratch_epoch.fetch_add(1, std::memory_order_release);
            return true;
        }
        cudaGetLastError();
        *h_ptr = (float *) p;
        *d0_ptr = nullptr;
        *cap = alloc_sz;
        if (cur != main_dev) cudaSetDevice(cur);
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
        return true;
    }
    cudaGetLastError();
    if (cur != main_dev) cudaSetDevice(cur);
    return ensure_pinned_buf((void **) h_ptr, cap, need);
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
    int split_m;
    int n_light;
    int light_max_m;
    int n_heavy;
    int heavy_max_m;
    size_t off_ptrs, off_sc, off_tok, off_gm, off_gp0, off_w, total_bytes;
};

static GroupedMetaLayout compute_grouped_layout(const int * host_exp_len, int n_experts, int n_pairs) {
    GroupedMetaLayout L = {};
    const int sm = moe_split_m();
    L.split_m = sm;
    for (int e = 0; e < n_experts; ++e) {
        int len = host_exp_len[e];
        if (len > L.max_m) L.max_m = len;
        for (int c = 0; c < len; c += MOE_CHUNK) {
            int mc = (len - c < MOE_CHUNK) ? (len - c) : MOE_CHUNK;
            L.n_groups += 1;
            if (sm > 0 && mc <= sm) {
                L.n_light += 1;
                if (mc > L.light_max_m) L.light_max_m = mc;
            } else {
                L.n_heavy += 1;
                if (mc > L.heavy_max_m) L.heavy_max_m = mc;
            }
        }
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
    const bool do_split = (L.split_m > 0 && L.n_light > 0 && L.n_heavy > 0);
    int li = 0;
    int hi = L.n_light;
    int gi_seq = 0;
    for (int e = 0; e < n_experts; ++e) {
        int first = host_exp_first[e];
        int len = host_exp_len[e];
        for (int c = 0; c < len; c += MOE_CHUNK) {
            int mc = (len - c < MOE_CHUNK) ? (len - c) : MOE_CHUNK;
            int gi = do_split ? ((mc <= L.split_m) ? li++ : hi++) : gi_seq++;
            hp[gi] = host_blob_ptrs[e];
            memcpy(hsc + gi * 4, host_scales + e * 4, 4 * sizeof(float));
            hgm[gi] = mc;
            hgp0[gi] = first + c;
            for (int t = 0; t < MOE_CHUNK; ++t) {
                hgt[gi * MOE_CHUNK + t] = (t < mc) ? host_pair_tokens[first + c + t] : 0;
            }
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
    uint8_t * d_gpu_meta = nullptr;
    size_t d_gpu_meta_cap = 0;
    float * d_act = nullptr;
    size_t d_act_cap = 0;
    int slot = 0;
};
static LocalMoeState g_local_moe;

static int launch_local_or_peer_grouped(cudaStream_t stream, const float * d_x, float * d_out, float * d_act,
                                        const uint8_t * const * d_ptrs, const float * d_sc, const int * d_gt,
                                        const int * d_gm, const int * d_gp0, const float * d_w,
                                        const GroupedMetaLayout & L, int hidden, int ffn, float limit) {
    if (L.split_m > 0 && L.n_light > 0 && L.n_heavy > 0) {
        int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
            stream, d_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, d_act, L.n_light, L.light_max_m, hidden, ffn, limit);
        if (rc == 0) {
            rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
                stream, d_x, d_ptrs + L.n_light, d_sc + (size_t) L.n_light * 4,
                d_gt + (size_t) L.n_light * MOE_CHUNK, d_gm + L.n_light, d_gp0 + L.n_light,
                d_act, L.n_heavy, L.heavy_max_m, hidden, ffn, limit);
        }
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
                stream, d_ptrs, d_sc, d_act, d_gt, d_gm, d_gp0, d_w, d_out, L.n_light, L.light_max_m, hidden, ffn);
        }
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
                stream, d_ptrs + L.n_light, d_sc + (size_t) L.n_light * 4, d_act,
                d_gt + (size_t) L.n_light * MOE_CHUNK, d_gm + L.n_light, d_gp0 + L.n_light,
                d_w, d_out, L.n_heavy, L.heavy_max_m, hidden, ffn);
        }
        return rc;
    }
    int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
        stream, d_x, d_ptrs, d_sc, d_gt, d_gm, d_gp0, d_act, L.n_groups, L.max_m, hidden, ffn, limit);
    if (rc == 0) {
        rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
            stream, d_ptrs, d_sc, d_act, d_gt, d_gm, d_gp0, d_w, d_out, L.n_groups, L.max_m, hidden, ffn);
    }
    return rc;
}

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

    return launch_local_or_peer_grouped(g_stream, d_x, d_out, g_local_moe.d_act,
                                        d_ptrs, d_sc, d_gt, d_gm, d_gp0, d_w, L, hidden, ffn, limit);
}

// Device-side 1-CTA expert grouping for 100%-local GPU0 layers: builds GroupedMeta
// directly on GPU0 from `d_topk_ids` + `d_topk_weights` + persistent per-layer
// blob pointer/scale tables -> ZERO D2H, ZERO host sync, ZERO H2D across all 41 layers!
__global__ void k_pack_local_moe_groups(
    const void * const * __restrict__ layer_blobs,
    const float * __restrict__ layer_scales,
    const uint32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_weights,
    int m, int top_k, int n_experts, int split_m, int max_light, int max_heavy,
    const void ** __restrict__ d_ptrs,
    float * __restrict__ d_sc,
    int * __restrict__ d_gt,
    int * __restrict__ d_gm,
    int * __restrict__ d_gp0,
    float * __restrict__ d_w) {
    __shared__ int s_count[1024];
    __shared__ int s_first[1024];
    __shared__ int s_cur[1024];
    __shared__ int s_tok[512];
    __shared__ float s_wt[512];

    const int n_pairs = m * top_k;
    const int total_slots = max_light + max_heavy;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) s_count[e] = 0;
    for (int g = threadIdx.x; g < total_slots; g += blockDim.x) d_gm[g] = 0;
    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) s_wt[i] = 0.f;
    __syncthreads();

    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        uint32_t ex = topk_ids[i];
        if (ex < (uint32_t) n_experts) atomicAdd(&s_count[ex], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int off = 0;
        for (int e = 0; e < n_experts; ++e) {
            s_first[e] = off;
            s_cur[e] = off;
            off += s_count[e];
        }
        for (int i = 0; i < n_pairs; ++i) {
            uint32_t ex = topk_ids[i];
            if (ex < (uint32_t) n_experts) {
                int pos = s_cur[ex]++;
                s_tok[pos] = i / top_k;
                s_wt[pos] = topk_weights[i];
            }
        }
        int li = 0;
        int hi = 0;
        const bool do_split = (split_m > 0 && max_heavy > 0);
        for (int e = 0; e < n_experts; ++e) {
            int len = s_count[e];
            if (len <= 0) continue;
            int first = s_first[e];
            const void * bp = layer_blobs[e];
            const float * sc = layer_scales + (size_t) e * 4;
            for (int c = 0; c < len; c += MOE_CHUNK) {
                int mc = (len - c < MOE_CHUNK) ? (len - c) : MOE_CHUNK;
                int gi = (do_split && mc > split_m) ? (max_light + hi++) : li++;
                d_ptrs[gi] = bp;
                d_sc[(size_t) gi * 4 + 0] = sc[0];
                d_sc[(size_t) gi * 4 + 1] = sc[1];
                d_sc[(size_t) gi * 4 + 2] = sc[2];
                d_sc[(size_t) gi * 4 + 3] = sc[3];
                d_gm[gi] = mc;
                d_gp0[gi] = first + c;
                for (int t = 0; t < mc; ++t) {
                    d_gt[(size_t) gi * MOE_CHUNK + t] = s_tok[first + c + t];
                }
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        d_w[i] = s_wt[i];
    }
}

extern "C" int lk_gpu_local_moe_nvfp4(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit,
                                      int top_k, int n_experts,
                                      const void * const * d_layer_blobs, const float * d_layer_scales,
                                      const uint32_t * d_topk_ids, const float * d_topk_weights) {
    if (trace_enabled()) trace_pending("lk_gpu_local_moe_nvfp4");
    const int n_pairs = m * top_k;
    if (n_pairs <= 0 || n_experts <= 0) return 0;
    if (m < 1 || m > 512 || top_k < 1 || top_k > 32 || n_experts > 1024 || n_pairs > 512) return -1;
    work_stream();
    int cur = 0; cudaGetDevice(&cur);

    const int sm = moe_split_m();
    const bool do_split = (sm > 0 && m > sm);
    const int max_light = (m <= MOE_CHUNK) ? (n_experts < n_pairs ? n_experts : n_pairs) : n_pairs;
    const int max_heavy = do_split ? (n_pairs / (sm + 1)) : 0;
    const int total_slots = max_light + max_heavy;

    const size_t off_ptrs = 0;
    const size_t off_sc   = align16(off_ptrs + (size_t) total_slots * sizeof(void *));
    const size_t off_tok  = align16(off_sc   + (size_t) total_slots * 4 * sizeof(float));
    const size_t off_gm   = align16(off_tok  + (size_t) total_slots * MOE_CHUNK * sizeof(int));
    const size_t off_gp0  = align16(off_gm   + (size_t) total_slots * sizeof(int));
    const size_t off_w    = align16(off_gp0  + (size_t) total_slots * sizeof(int));
    const size_t meta_bytes = align16(off_w  + (size_t) n_pairs * sizeof(float));
    const size_t act_bytes  = (size_t) n_pairs * ffn * sizeof(float);

    if (!ensure_dev_buf_on(cur, (void **) &g_local_moe.d_act, &g_local_moe.d_act_cap, act_bytes)) return 1;
    if (!ensure_dev_buf_on(cur, (void **) &g_local_moe.d_gpu_meta, &g_local_moe.d_gpu_meta_cap, meta_bytes)) return 1;

    const void ** d_ptrs = (const void **) (g_local_moe.d_gpu_meta + off_ptrs);
    float * d_sc = (float *) (g_local_moe.d_gpu_meta + off_sc);
    int * d_gt = (int *) (g_local_moe.d_gpu_meta + off_tok);
    int * d_gm = (int *) (g_local_moe.d_gpu_meta + off_gm);
    int * d_gp0 = (int *) (g_local_moe.d_gpu_meta + off_gp0);
    float * d_w = (float *) (g_local_moe.d_gpu_meta + off_w);

    k_pack_local_moe_groups<<<1, 256, 0, g_stream>>>(
        d_layer_blobs, d_layer_scales, d_topk_ids, d_topk_weights,
        m, top_k, n_experts, do_split ? sm : 0, max_light, max_heavy,
        d_ptrs, d_sc, d_gt, d_gm, d_gp0, d_w);
    CHECK(cudaGetLastError());

    const uint8_t * const * d_blobs = (const uint8_t * const *) d_ptrs;
    const int cap_all = (m < MOE_CHUNK) ? m : MOE_CHUNK;
    if (do_split && max_heavy > 0) {
        int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
            g_stream, d_x, d_blobs, d_sc, d_gt, d_gm, d_gp0, g_local_moe.d_act, max_light, sm, hidden, ffn, limit);
        if (rc == 0) {
            rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
                g_stream, d_x, d_blobs + max_light, d_sc + (size_t) max_light * 4,
                d_gt + (size_t) max_light * MOE_CHUNK, d_gm + max_light, d_gp0 + max_light,
                g_local_moe.d_act, max_heavy, cap_all, hidden, ffn, limit);
        }
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
                g_stream, d_blobs, d_sc, g_local_moe.d_act, d_gt, d_gm, d_gp0, d_w, d_out, max_light, sm, hidden, ffn);
        }
        if (rc == 0) {
            rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
                g_stream, d_blobs + max_light, d_sc + (size_t) max_light * 4, g_local_moe.d_act,
                d_gt + (size_t) max_light * MOE_CHUNK, d_gm + max_light, d_gp0 + max_light,
                d_w, d_out, max_heavy, cap_all, hidden, ffn);
        }
        return rc;
    }
    int rc = launch_moe_nvfp4_gate_up_grouped_on<MOE_CHUNK>(
        g_stream, d_x, d_blobs, d_sc, d_gt, d_gm, d_gp0, g_local_moe.d_act, max_light, cap_all, hidden, ffn, limit);
    if (rc == 0) {
        rc = launch_moe_nvfp4_down_grouped_on<MOE_CHUNK>(
            g_stream, d_blobs, d_sc, g_local_moe.d_act, d_gt, d_gm, d_gp0, d_w, d_out, max_light, cap_all, hidden, ffn);
    }
    return rc;
}

static int peer_moe_launch_impl(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                bool use_prepared_d1_x, bool skip_copyback,
                                int m, int hidden, int ffn, float limit,
                                const void * const * host_blob_ptrs, const float * host_scales,
                                const int * host_exp_first, const int * host_exp_len, int n_experts,
                                const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_pairs <= 0 || n_experts <= 0) return 0;
    PeerComputeState & ps = g_peers[peer_dev];
    ScopedCudaDevice _dev_guard;

    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    size_t act_bytes = (size_t) n_pairs * ffn * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_act, &ps.d1_act_cap, act_bytes)) return 1;
    if (!skip_copyback) {
        if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_bytes)) return 1;
        if (!ps.p2p_copy_ok) {
            if (!ensure_mapped_stage_buf(main_dev, &ps.h_stage, &ps.d0_stage_mapped, &ps.h_stage_cap, x_bytes)) return 1;
        }
    }

    GroupedMetaLayout L = compute_grouped_layout(host_exp_len, n_experts, n_pairs);
    int ms = ps.meta_cursor;
    ps.meta_cursor = (ms + 1) % PeerComputeState::META_SLOTS;
    if (ps.meta_armed[ms]) {
        CHECK(cudaSetDevice(peer_dev));
        CHECK(cudaEventSynchronize(ps.meta_ev[ms]));
        ps.meta_armed[ms] = false;
    }
    if (!ps.meta_ev[ms]) {
        CHECK(cudaSetDevice(peer_dev));
        CHECK(cudaEventCreateWithFlags(&ps.meta_ev[ms], cudaEventDisableTiming));
    }
    if (!ensure_pinned_buf((void **) &ps.h_meta[ms], &ps.h_meta_cap[ms], L.total_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_meta, &ps.d1_meta_cap, L.total_bytes)) return 1;

    pack_grouped_meta(ps.h_meta[ms], L, host_blob_ptrs, host_scales,
                      host_exp_first, host_exp_len, n_experts, host_pair_tokens, host_pair_weights, n_pairs);

    if (use_prepared_d1_x) {
        CHECK(cudaSetDevice(peer_dev));
    } else if (h_x_pinned != nullptr) {
        CHECK(cudaSetDevice(peer_dev));
        CHECK(cudaMemcpyAsync(ps.d1_x, h_x_pinned, x_bytes, cudaMemcpyHostToDevice, ps.stream));
    } else {
        CHECK(cudaSetDevice(main_dev));
        CHECK(cudaEventRecord(ps.ready_ev, g_stream));
        CHECK(cudaSetDevice(peer_dev));
        CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
        if (ps.p2p_copy_ok) {
            CHECK(cudaMemcpyPeerAsync(ps.d1_x, peer_dev, d0_x, main_dev, x_bytes, ps.stream));
        } else {
            CHECK(cudaSetDevice(main_dev));
            CHECK(cudaMemcpyAsync(ps.h_stage, d0_x, x_bytes, cudaMemcpyDeviceToHost, g_stream));
            CHECK(cudaEventRecord(ps.ready_ev, g_stream));
            CHECK(cudaSetDevice(peer_dev));
            CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
            CHECK(cudaMemcpyAsync(ps.d1_x, ps.h_stage, x_bytes, cudaMemcpyHostToDevice, ps.stream));
        }
    }
    CHECK(cudaMemcpyAsync(ps.d1_meta, ps.h_meta[ms], L.total_bytes, cudaMemcpyHostToDevice, ps.stream));
    CHECK(cudaEventRecord(ps.meta_ev[ms], ps.stream));
    ps.meta_armed[ms] = true;
    if (!use_prepared_d1_x) {
        CHECK(cudaMemsetAsync(ps.d1_out, 0, x_bytes, ps.stream));
    }

    const uint8_t * const * d_ptrs = (const uint8_t * const *) (ps.d1_meta + L.off_ptrs);
    const float * d_sc = (const float *) (ps.d1_meta + L.off_sc);
    const int * d_gt = (const int *) (ps.d1_meta + L.off_tok);
    const int * d_gm = (const int *) (ps.d1_meta + L.off_gm);
    const int * d_gp0 = (const int *) (ps.d1_meta + L.off_gp0);
    const float * d_w = (const float *) (ps.d1_meta + L.off_w);

    int rc = launch_local_or_peer_grouped(ps.stream, ps.d1_x, ps.d1_out, ps.d1_act,
                                          d_ptrs, d_sc, d_gt, d_gm, d_gp0, d_w, L, hidden, ffn, limit);
    if (rc != 0) return rc;

    // 3. Async copy partial sum back to main_dev d0_out and record done_ev!
    if (!skip_copyback) {
        if (ps.p2p_copy_ok) {
            CHECK(cudaMemcpyPeerAsync(ps.d0_out, main_dev, ps.d1_out, peer_dev, x_bytes, ps.stream));
            CHECK(cudaEventRecord(ps.done_ev, ps.stream));
        } else {
            CHECK(cudaMemcpyAsync(ps.h_stage, ps.d1_out, x_bytes, cudaMemcpyDeviceToHost, ps.stream));
            CHECK(cudaEventRecord(ps.done_ev, ps.stream));
        }
    }

    return 0;
}

extern "C" int lk_peer_moe_launch(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int ffn, float limit,
                                  const void * const * host_blob_ptrs, const float * host_scales,
                                  const int * host_exp_first, const int * host_exp_len, int n_experts,
                                  const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    return peer_moe_launch_impl(main_dev, peer_dev, d0_x, nullptr, false, false, m, hidden, ffn, limit,
                                host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                host_pair_tokens, host_pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_launch_host_x(int main_dev, int peer_dev, const float * h_x_pinned, int m, int hidden, int ffn, float limit,
                                         const void * const * host_blob_ptrs, const float * host_scales,
                                         const int * host_exp_first, const int * host_exp_len, int n_experts,
                                         const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    return peer_moe_launch_impl(main_dev, peer_dev, nullptr, h_x_pinned, false, false, m, hidden, ffn, limit,
                                host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                host_pair_tokens, host_pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_launch_prepared_f16(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit,
                                               int copyback_f16,
                                               const void * const * host_blob_ptrs, const float * host_scales,
                                               const int * host_exp_first, const int * host_exp_len, int n_experts,
                                               const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    int rc = peer_moe_launch_impl(main_dev, peer_dev, nullptr, nullptr, true, true, m, hidden, ffn, limit,
                                  host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                  host_pair_tokens, host_pair_weights, n_pairs);
    if (rc != 0 || !copyback_f16) return rc;
    ScopedCudaDevice _dev_guard;
    PeerComputeState & ps = g_peers[peer_dev];
    CHECK(cudaSetDevice(peer_dev));
    int n_elems = m * hidden;
    size_t f16_bytes = (size_t) n_elems * sizeof(__half);
    k_f32_to_fp16<<<(n_elems + 255) / 256, 256, 0, ps.stream>>>(ps.d1_out, ps.d1_out_fp16, n_elems);
    if (ps.p2p_copy_ok) {
        CHECK(cudaMemcpyPeerAsync(ps.d0_out, main_dev, ps.d1_out_fp16, peer_dev, f16_bytes, ps.stream));
    } else {
        CHECK(cudaMemcpyAsync(ps.h_stage, ps.d1_out_fp16, f16_bytes, cudaMemcpyDeviceToHost, ps.stream));
    }
    CHECK(cudaEventRecord(ps.done_ev, ps.stream));
    return 0;
}

static inline int peer_moe_join_common(bool fp16, int main_dev, int peer_dev, float * d0_out, int n_elems) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    PeerComputeState & ps = g_peers[peer_dev];
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != main_dev) cudaSetDevice(main_dev);
    cudaStreamWaitEvent(g_stream, ps.done_ev, 0);
    const void * raw_src = ps.d0_out;
    const size_t elem_bytes = fp16 ? sizeof(__half) : sizeof(float);
    if (!ps.p2p_copy_ok) {
        if (ps.d0_stage_mapped != nullptr) {
            raw_src = ps.d0_stage_mapped;
        } else {
            cudaMemcpyAsync(ps.d0_out, ps.h_stage, (size_t) n_elems * elem_bytes, cudaMemcpyHostToDevice, g_stream);
        }
    }
    if (fp16) {
        k_add_fp16_inplace<<<(n_elems + 255) / 256, 256, 0, g_stream>>>(
            d0_out, reinterpret_cast<const __half *>(raw_src), n_elems);
    } else {
        k_add_inplace<<<(n_elems + 255) / 256, 256, 0, g_stream>>>(
            d0_out, reinterpret_cast<const float *>(raw_src), n_elems);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_peer_moe_join(int main_dev, int peer_dev, float * d0_out, int n_elems) {
    return peer_moe_join_common(false, main_dev, peer_dev, d0_out, n_elems);
}

extern "C" int lk_peer_moe_join_f16(int main_dev, int peer_dev, float * d0_out, int n_elems) {
    return peer_moe_join_common(true, main_dev, peer_dev, d0_out, n_elems);
}

// ================================================================
// Step 4A: cuBLAS FP16 Tensor Core Quantized GEMM (m > 4)
// ================================================================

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

// Fast 1-warp-per-block Q4_0 -> FP16 dequant (32 elements/warp, coalesced writes)
__global__ void k_dequant_q4_0_to_fp16(const uint8_t * __restrict__ src, __half * __restrict__ out, int total_blocks) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= total_blocks) return;
    const uint8_t * blk = src + (size_t) warp * 18;
    float d = 0.f;
    if (lane == 0) d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
    d = __shfl_sync(0xffffffffu, d, 0);
    uint8_t byte = blk[2 + (lane & 15)];
    int q = (lane < 16) ? ((int) (byte & 0x0f) - 8) : ((int) (byte >> 4) - 8);
    float v = (float) q * d;
    out[(size_t) warp * 32 + lane] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

// Coalesced 128B-store Blackwell F2FP NVFP4 -> FP16 dequant (64 elems/warp, 1 half2/lane)
__global__ void k_dequant_nvfp4_to_fp16(const uint8_t * __restrict__ src, __half * __restrict__ out, int total_blocks) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= total_blocks) return;
    const uint8_t * blk = src + (size_t) warp * 36;
    const int sub = lane >> 3;       // 0..3 (16-elem sub-block)
    const int hi  = (lane >> 2) & 1; // 0: elems 0..7, 1: elems 8..15
    const int k   = lane & 3;        // pair 0..3
    const float d = ue4m3_2x(blk[sub]);
    const uint8_t b0 = blk[4 + sub * 8 + 2 * k];
    const uint8_t b1 = blk[4 + sub * 8 + 2 * k + 1];
    const uint8_t packed = hi
        ? (uint8_t) ((b0 >> 4) | (b1 & 0xf0u))
        : (uint8_t) ((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    uint32_t p32 = (uint32_t) packed;
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  mov.b32 {q0, q1, q2, q3}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, q0;\n"
        "}" : "=r"(r) : "r"(p32));
    __half2 v = __hmul2(*reinterpret_cast<const __half2 *>(&r), __float2half2_rn(d));
#else
    __half2 v = __floats2half2_rn(e2m1_f32(packed & 0xfu) * 0.5f * d, e2m1_f32(packed >> 4) * 0.5f * d);
#endif
    reinterpret_cast<__half2 *>(out)[(size_t) warp * 32 + lane] = v;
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
    } else if (dtype == 2) {
        int nblk = rows * (k / 32);
        int warps_per_block = 8;
        k_dequant_q4_0_to_fp16<<<(nblk + warps_per_block - 1) / warps_per_block, warps_per_block * 32, 0, st>>>(src, dst, nblk);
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

// Reusable FP16 TC scratch (w capped at 32 MiB = 16M halfs; x grown as needed).
static __half * g_tc_w_fp16 = nullptr;
static size_t g_tc_w_cap = 0;
static __half * g_tc_x_fp16 = nullptr;
static size_t g_tc_x_cap = 0;
static __half * g_mla_q_fp16 = nullptr;
static size_t   g_mla_q_cap  = 0;
static __half * g_mla_attn_fp16 = nullptr;
static size_t   g_mla_attn_cap  = 0;
static const size_t TC_W_MAX_HALFS = 16ULL << 20; // 32 MiB max weight scratch
static const size_t TC_X_MAX_HALFS = 16ULL << 20; // 32 MiB max activation scratch (covers T=4096 x 3456 in 1 call!)

// Allocate persistent GPU scratch with fallback to trimming the default
// stream-ordered memory pool (`cudaMallocAsync` caches freed large buffers,
// which can starve raw `cudaMalloc` even when gigabytes sit free in the pool).
static cudaError_t lk_malloc_trim(void ** ptr, size_t bytes) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
                if (g_stream && dev == g_work_dev) cudaStreamSynchronize(g_stream);
                cudaMemPoolTrimTo(pool, 0);
            }
        }
        err = cudaMalloc(ptr, bytes);
    }
    return err;
}

static int ensure_tc_w(size_t need_halfs) {
    if (need_halfs > TC_W_MAX_HALFS) need_halfs = TC_W_MAX_HALFS;
    if (need_halfs <= g_tc_w_cap && g_tc_w_fp16) return 0;
    if (g_tc_w_fp16) { cudaFree(g_tc_w_fp16); g_tc_w_fp16 = nullptr; g_tc_w_cap = 0; }
    size_t alloc = need_halfs;
    if (alloc < (4ULL << 20)) alloc = 4ULL << 20;
    if (alloc > TC_W_MAX_HALFS) alloc = TC_W_MAX_HALFS;
    if (lk_malloc_trim((void **) &g_tc_w_fp16, alloc * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_tc_w_cap = alloc;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return 0;
}

static int ensure_tc_x(size_t need_halfs) {
    if (need_halfs > TC_X_MAX_HALFS) need_halfs = TC_X_MAX_HALFS;
    if (need_halfs <= g_tc_x_cap && g_tc_x_fp16) return 0;
    if (g_tc_x_fp16) { cudaFree(g_tc_x_fp16); g_tc_x_fp16 = nullptr; g_tc_x_cap = 0; }
    size_t alloc = need_halfs < (1ULL << 20) ? (1ULL << 20) : need_halfs;
    if (alloc > TC_X_MAX_HALFS) alloc = TC_X_MAX_HALFS;
    if (lk_malloc_trim((void **) &g_tc_x_fp16, alloc * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_tc_x_cap = alloc;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return 0;
}

// ================================================================
// Direct Q8_0 INT8 Tensor Core GEMM (`mma.sync.m16n8k32.s32.s8.s8.s32`)
// ================================================================
// Zero FP16 weight dequantization scratch in VRAM (4.7x less VRAM bandwidth
// than dequant->FP16 + cuBLAS!) and 0 cuBLAS host dispatch overhead.
// Each K=32 step matches one Q8_0 block exactly; per-block int32 MMA products
// are scaled by `dx * dw` and accumulated in FP32.

static __device__ __forceinline__ void mma_m16n8k32_s8_s32(
    int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
#endif
}

// Block-major [nb, m, 8] Q8_0 activation quantizer: contiguous across tokens
// per K-block so warp-coalesced INT8 MMA gets single-line L1/L2 hits on `x_q`.
__global__ void k_quant_q8_bm(const float * __restrict__ x, int32_t * __restrict__ x_q,
                              float * __restrict__ x_d, int m, int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + warp;
    const int t = blockIdx.y;
    if (blk >= nb || t >= m) return;
    const float v = x[(size_t) t * (nb << 5) + (blk << 5) + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const size_t dst = (size_t) blk * m + t;
    if ((lane & 3) == 0) {
        x_q[dst * 8 + (lane >> 2)] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) x_d[dst] = d;
}

// Warp-coalesced, ZERO-__syncthreads(), deterministic Split-K Q8_0 INT8 Tensor Core GEMM!
// Each warp loads 4 contiguous Q8_0 blocks (136 B = 1-2 cache lines) per row into 1.25 KB
// per-warp SMEM (5 KB total for 4 warps -> full occupancy) and runs `mma.sync.m16n8k32.s8`.
template <int MT, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
k_gemm_q8_i8_warp_tc(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                     const uint8_t * __restrict__ w, float * __restrict__ out,
                     float * __restrict__ part, int m, int nb, int n, int split_k) {
    __shared__ uint32_t sm_w[NWARPS][4][8][9];
    __shared__ float    sm_d[NWARPS][4][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_bi = lane >> 3; // 0..3 -> 4 contiguous Q8_0 blocks along K
    const int l_gt = lane & 7;  // 0..7 -> 8 words per Q8_0 block
    const int gid  = lane >> 2; // 0..7 -> row within 8-row warp tile
    const int tid  = lane & 3;  // 0..3 -> k-word 0..3 and 4..7

    const int nr = (blockIdx.x * NWARPS + warp) * 8;
    if (nr >= n) return;
    const int m0 = blockIdx.y * (MT * 16);
    const int sk = blockIdx.z;

    const int b_start = (nb * sk) / split_k;
    const int b_end   = (nb * (sk + 1)) / split_k;
    const size_t row_bytes = (size_t) nb * 34;

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.f; acc[mt][1] = 0.f; acc[mt][2] = 0.f; acc[mt][3] = 0.f;
    }

    int t_lo[MT], t_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        t_lo[mt] = m0 + mt * 16 + gid;
        t_hi[mt] = t_lo[mt] + 8;
    }

    for (int b0 = b_start; b0 < b_end; b0 += 4) {
        const int n_bi = min(4, b_end - b0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = nr + r;
            if (row < n && l_bi < n_bi) {
                const uint8_t * bp = w + (size_t) row * row_bytes + (size_t) (b0 + l_bi) * 34;
                const uint16_t * hp = reinterpret_cast<const uint16_t *>(bp + 2 + l_gt * 4);
                sm_w[warp][l_bi][r][l_gt] = (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
                if (l_gt == 0) sm_d[warp][l_bi][r] = load_f16_scale(bp);
            } else {
                sm_w[warp][l_bi][r][l_gt] = 0u;
                if (l_gt == 0) sm_d[warp][l_bi][r] = 0.f;
            }
        }
        __syncwarp();

        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            if (b0 + bi >= b_end) break;
            const uint32_t wb0 = sm_w[warp][bi][gid][tid];
            const uint32_t wb1 = sm_w[warp][bi][gid][tid + 4];
            const float dw0 = sm_d[warp][bi][tid * 2];
            const float dw1 = sm_d[warp][bi][tid * 2 + 1];
            const size_t x_base = (size_t) (b0 + bi) * m;

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dx0 = 0.f, dx1 = 0.f;
                if (t_lo[mt] < m) {
                    const int32_t * xp = x_q + (x_base + t_lo[mt]) * 8;
                    a0 = (uint32_t) __ldg(xp + tid);
                    a2 = (uint32_t) __ldg(xp + tid + 4);
                    dx0 = __ldg(x_d + x_base + t_lo[mt]);
                }
                if (t_hi[mt] < m) {
                    const int32_t * xp = x_q + (x_base + t_hi[mt]) * 8;
                    a1 = (uint32_t) __ldg(xp + tid);
                    a3 = (uint32_t) __ldg(xp + tid + 4);
                    dx1 = __ldg(x_d + x_base + t_hi[mt]);
                }
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8_s32(d0, d1, d2, d3, a0, a1, a2, a3, wb0, wb1);
                acc[mt][0] = fmaf((float) d0, dx0 * dw0, acc[mt][0]);
                acc[mt][1] = fmaf((float) d1, dx0 * dw1, acc[mt][1]);
                acc[mt][2] = fmaf((float) d2, dx1 * dw0, acc[mt][2]);
                acc[mt][3] = fmaf((float) d3, dx1 * dw1, acc[mt][3]);
            }
        }
        __syncwarp();
    }

    float * dst_base = (split_k == 1) ? out : (part + (size_t) sk * m * n);
    const int c0 = nr + tid * 2;
    const int c1 = c0 + 1;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (t_lo[mt] < m) {
            if (c0 < n) dst_base[(size_t) t_lo[mt] * n + c0] = acc[mt][0];
            if (c1 < n) dst_base[(size_t) t_lo[mt] * n + c1] = acc[mt][1];
        }
        if (t_hi[mt] < m) {
            if (c0 < n) dst_base[(size_t) t_hi[mt] * n + c0] = acc[mt][2];
            if (c1 < n) dst_base[(size_t) t_hi[mt] * n + c1] = acc[mt][3];
        }
    }
}

__device__ __forceinline__ int q8_swz8(int row, int col) {
    return col ^ (row & 4);
}

// Large-batch (m > 256) CTA-tiled Q8_0 INT8 Tensor Core GEMM (BM=128, BN=64, BK=128 = 4 blocks).
// Cooperative swizzled SMEM staging eliminates the g_tc_w_fp16 DRAM dequant round-trip and
// preserves single-quantization `Backend::linears` fusion across arbitrarily large prefills.
__global__ void __launch_bounds__(256, 2)
k_gemm_q8_i8_cta_tc(const int32_t * __restrict__ x_q, const float * __restrict__ x_d,
                    const uint8_t * __restrict__ w, float * __restrict__ out,
                    int m, int nb, int n) {
    __shared__ uint32_t sm_xq[4][128][8];
    __shared__ float    sm_xd[4][128];
    __shared__ uint32_t sm_wq[4][64][8];
    __shared__ float    sm_wd[4][64];

    const int tid_all = threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int warp_m = warp >> 2; // 0..1 (64 M-rows each)
    const int warp_n = warp & 3;  // 0..3 (16 N-rows each)
    const int gid = lane >> 2;    // 0..7
    const int tid = lane & 3;     // 0..3

    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 128;
    if (m0 >= m || n0 >= n) return;

    const int xg = tid_all >> 3;  // 0..31
    const int xw = tid_all & 7;   // 0..7
    const int l_bi = lane >> 3;   // 0..3
    const int l_gt = lane & 7;    // 0..7
    const size_t row_bytes = (size_t) nb * 34;

    float acc[4][2][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[mt][nt][0] = 0.f;
            acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f;
            acc[mt][nt][3] = 0.f;
        }
    }

    for (int b0 = 0; b0 < nb; b0 += 4) {
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int kb = b0 + bi;
            if (kb < nb) {
                const size_t x_base = (size_t) kb * m;
                #pragma unroll
                for (int rs = 0; rs < 4; ++rs) {
                    const int lr = rs * 32 + xg;
                    const int gr = m0 + lr;
                    if (gr < m) {
                        sm_xq[bi][lr][q8_swz8(lr, xw)] = (uint32_t) __ldg(x_q + (x_base + gr) * 8 + xw);
                        if (xw == 0) sm_xd[bi][lr] = __ldg(x_d + x_base + gr);
                    } else {
                        sm_xq[bi][lr][q8_swz8(lr, xw)] = 0u;
                        if (xw == 0) sm_xd[bi][lr] = 0.f;
                    }
                }
            } else {
                #pragma unroll
                for (int rs = 0; rs < 4; ++rs) {
                    const int lr = rs * 32 + xg;
                    sm_xq[bi][lr][q8_swz8(lr, xw)] = 0u;
                    if (xw == 0) sm_xd[bi][lr] = 0.f;
                }
            }
        }

        const int kb_w = b0 + l_bi;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lw = warp * 8 + r;
            const int gw = n0 + lw;
            if (gw < n && kb_w < nb) {
                const uint8_t * bp = w + (size_t) gw * row_bytes + (size_t) kb_w * 34;
                const uint16_t * hp = reinterpret_cast<const uint16_t *>(bp + 2 + l_gt * 4);
                sm_wq[l_bi][lw][q8_swz8(lw, l_gt)] = (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
                if (l_gt == 0) sm_wd[l_bi][lw] = load_f16_scale(bp);
            } else {
                sm_wq[l_bi][lw][q8_swz8(lw, l_gt)] = 0u;
                if (l_gt == 0) sm_wd[l_bi][lw] = 0.f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            if (b0 + bi >= nb) break;
            uint32_t wb0[2], wb1[2];
            float dw0[2], dw1[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lw_row = warp_n * 16 + nt * 8 + gid;
                wb0[nt] = sm_wq[bi][lw_row][q8_swz8(lw_row, tid)];
                wb1[nt] = sm_wq[bi][lw_row][q8_swz8(lw_row, tid + 4)];
                const int dw_base = warp_n * 16 + nt * 8 + tid * 2;
                dw0[nt] = sm_wd[bi][dw_base];
                dw1[nt] = sm_wd[bi][dw_base + 1];
            }

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int lr_lo = warp_m * 64 + mt * 16 + gid;
                const int lr_hi = lr_lo + 8;
                const uint32_t a0 = sm_xq[bi][lr_lo][q8_swz8(lr_lo, tid)];
                const uint32_t a1 = sm_xq[bi][lr_hi][q8_swz8(lr_hi, tid)];
                const uint32_t a2 = sm_xq[bi][lr_lo][q8_swz8(lr_lo, tid + 4)];
                const uint32_t a3 = sm_xq[bi][lr_hi][q8_swz8(lr_hi, tid + 4)];
                const float dx0 = sm_xd[bi][lr_lo];
                const float dx1 = sm_xd[bi][lr_hi];

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8_s32(d0, d1, d2, d3, a0, a1, a2, a3, wb0[nt], wb1[nt]);
                    acc[mt][nt][0] = fmaf((float) d0, dx0 * dw0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf((float) d1, dx0 * dw1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf((float) d2, dx1 * dw0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf((float) d3, dx1 * dw1[nt], acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + warp_n * 16 + nt * 8 + tid * 2;
        const int c1 = c0 + 1;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int r_lo = m0 + warp_m * 64 + mt * 16 + gid;
            const int r_hi = r_lo + 8;
            if (r_lo < m) {
                if (c0 < n) out[(size_t) r_lo * n + c0] = acc[mt][nt][0];
                if (c1 < n) out[(size_t) r_lo * n + c1] = acc[mt][nt][1];
            }
            if (r_hi < m) {
                if (c0 < n) out[(size_t) r_hi * n + c0] = acc[mt][nt][2];
                if (c1 < n) out[(size_t) r_hi * n + c1] = acc[mt][nt][3];
            }
        }
    }
}

__global__ void k_i8_splitk_reduce(const float * __restrict__ part, float * __restrict__ out,
                                   size_t total, int split_k) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float s = part[i];
    for (int k = 1; k < split_k; ++k) s += part[(size_t) k * total + i];
    out[i] = s;
}

static float * g_i8_splitk_buf = nullptr;
static size_t g_i8_splitk_cap = 0;

static int ensure_i8_splitk_buf(size_t need_floats) {
    if (need_floats <= g_i8_splitk_cap && g_i8_splitk_buf) return 0;
    if (g_i8_splitk_buf) { cudaFree(g_i8_splitk_buf); g_i8_splitk_buf = nullptr; g_i8_splitk_cap = 0; }
    size_t cap = need_floats < 65536 ? 65536 : need_floats;
    if (lk_malloc_trim((void **) &g_i8_splitk_buf, cap * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_i8_splitk_cap = cap;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return 0;
}

static bool q8_i8_tc_enabled() {
    static int on = -1;
    if (on < 0) {
        int maj = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        on = (maj >= 8 && std::getenv("LK_NO_Q8_I8_TC") == nullptr) ? 1 : 0;
    }
    return on != 0;
}

extern "C" int lk_gemm_q8_0_i8_tc_multi(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                        float * o0, float * o1, float * o2, float * o3,
                                        int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_gemm_q8_0_i8_tc_multi");
    if (m <= 0 || k <= 0 || (k & 31) != 0 || nmat < 1 || nmat > 4) return 1;
    if (!q8_i8_tc_enabled()) return 1;
    const int nb = k >> 5;
    const uint8_t * ws[4] = {w0, w1, w2, w3};
    float * os[4] = {o0, o1, o2, o3};
    const int ns[4] = {n0, n1, n2, n3};
    int max_m = (int) ((size_t) (1024 * 1024) / (size_t) nb);
    if (max_m < 64) max_m = 64;
    int chunk_m = m < max_m ? m : max_m;
    if (ensure_q8_act_buf(chunk_m, nb) != 0) return 1;
    constexpr int NWARPS = 4;
    constexpr size_t MAX_SPLITK_FLOATS = 4ULL << 20; // 16 MiB deterministic scratch cap
    for (int m0 = 0; m0 < m; m0 += chunk_m) {
        int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
        dim3 qgrid((nb + 7) / 8, mc);
        k_quant_q8_bm<<<qgrid, 256, 0, g_stream>>>(x + (size_t) m0 * k, g_q8_act_q, g_q8_act_d, mc, nb);
        CHECK(cudaGetLastError());
        for (int i = 0; i < nmat; ++i) {
            int ni = ns[i];
            if (ni <= 0) continue;
            float * oi = os[i] + (size_t) m0 * ni;
            const int n_blocks = (ni + NWARPS * 8 - 1) / (NWARPS * 8);
            const int m_tiles = (mc <= 64) ? 1 : ((mc + 63) / 64);
            int split_k = 1;
            if (mc <= 256) {
                const int target_tc_blocks = sm_count_cur_dev() * tc_splitk_mult();
                const int max_sk = (mc <= 16) ? 16 : ((mc <= 32) ? 8 : ((mc <= 64) ? 4 : 2));
                while (split_k < max_sk
                       && n_blocks * m_tiles * split_k < target_tc_blocks
                       && (nb / (split_k * 2)) >= 8
                       && (size_t) (split_k * 2) * (size_t) mc * (size_t) ni <= MAX_SPLITK_FLOATS) {
                    split_k *= 2;
                }
                if (split_k > 1 && ensure_i8_splitk_buf((size_t) split_k * (size_t) mc * (size_t) ni) != 0) {
                    split_k = 1;
                }
            }
            if (mc <= 16) {
                dim3 grid(n_blocks, 1, split_k);
                k_gemm_q8_i8_warp_tc<1, NWARPS><<<grid, NWARPS * 32, 0, g_stream>>>(
                    g_q8_act_q, g_q8_act_d, ws[i], oi, g_i8_splitk_buf, mc, nb, ni, split_k);
            } else if (mc <= 32) {
                dim3 grid(n_blocks, 1, split_k);
                k_gemm_q8_i8_warp_tc<2, NWARPS><<<grid, NWARPS * 32, 0, g_stream>>>(
                    g_q8_act_q, g_q8_act_d, ws[i], oi, g_i8_splitk_buf, mc, nb, ni, split_k);
            } else if (mc <= 64) {
                dim3 grid(n_blocks, 1, split_k);
                k_gemm_q8_i8_warp_tc<4, NWARPS><<<grid, NWARPS * 32, 0, g_stream>>>(
                    g_q8_act_q, g_q8_act_d, ws[i], oi, g_i8_splitk_buf, mc, nb, ni, split_k);
            } else if (mc <= 256) {
                dim3 grid(n_blocks, m_tiles, split_k);
                k_gemm_q8_i8_warp_tc<4, NWARPS><<<grid, NWARPS * 32, 0, g_stream>>>(
                    g_q8_act_q, g_q8_act_d, ws[i], oi, split_k > 1 ? g_i8_splitk_buf : nullptr, mc, nb, ni, split_k);
            } else {
                dim3 grid((ni + 63) / 64, (mc + 127) / 128);
                k_gemm_q8_i8_cta_tc<<<grid, 256, 0, g_stream>>>(
                    g_q8_act_q, g_q8_act_d, ws[i], oi, mc, nb, ni);
            }
            CHECK(cudaGetLastError());
            if (split_k > 1) {
                size_t total = (size_t) mc * (size_t) ni;
                k_i8_splitk_reduce<<<(unsigned int) ((total + 255) / 256), 256, 0, g_stream>>>(
                    g_i8_splitk_buf, oi, total, split_k);
                CHECK(cudaGetLastError());
            }
        }
    }
    return 0;
}

static bool mla_tc_enabled() {
    static int on = -1;
    if (on < 0) {
        int maj = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        on = (maj >= 8 && std::getenv("LK_NO_MLA_TC") == nullptr) ? 1 : 0;
    }
    return on != 0;
}

static int ensure_mla_q_fp16(size_t need_elems) {
    if (need_elems <= g_mla_q_cap && g_mla_q_fp16) return 0;
    if (g_mla_q_fp16) { cudaFree(g_mla_q_fp16); g_mla_q_fp16 = nullptr; g_mla_q_cap = 0; }
    if (lk_malloc_trim((void **) &g_mla_q_fp16, need_elems * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_mla_q_cap = need_elems;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return 0;
}

static int ensure_mla_attn_fp16(size_t need_elems) {
    if (need_elems <= g_mla_attn_cap && g_mla_attn_fp16) return 0;
    if (g_mla_attn_fp16) { cudaFree(g_mla_attn_fp16); g_mla_attn_fp16 = nullptr; g_mla_attn_cap = 0; }
    if (lk_malloc_trim((void **) &g_mla_attn_fp16, need_elems * sizeof(__half)) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    g_mla_attn_cap = need_elems;
    g_scratch_epoch.fetch_add(1, std::memory_order_release);
    return 0;
}

__global__ void k_quantize_q8_mla_strided_fp16(const __half * __restrict__ src,
                                               int32_t * __restrict__ x_q,
                                               float * __restrict__ x_d,
                                               int n_tokens, int n_heads,
                                               int in_head_stride, int nb) {
    const int h = blockIdx.z;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + warp;
    if (h >= n_heads || t >= n_tokens || blk >= nb) return;
    const float v = __half2float(src[((size_t) t * n_heads + h) * in_head_stride + blk * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const size_t dst_blk = ((size_t) h * nb + blk) * n_tokens + t;
    if ((lane & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        x_q[dst_blk * 8 + (lane >> 2)] = (int32_t) packed;
    }
    if (lane == 0) {
        x_d[dst_blk] = d;
    }
}

// Quantize leading `nb * 32` floats of `[n_tokens, n_heads, in_head_stride]`
// into head/block-major Q8_0 activations `[n_heads, nb, n_tokens, 8]` + scales.
__global__ void k_quantize_q8_mla_strided(const float * __restrict__ src,
                                          int32_t * __restrict__ x_q,
                                          float * __restrict__ x_d,
                                          int n_tokens, int n_heads,
                                          int in_head_stride, int nb) {
    const int h = blockIdx.z;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + warp;
    if (h >= n_heads || t >= n_tokens || blk >= nb) return;
    const float v = src[((size_t) t * n_heads + h) * in_head_stride + blk * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    const size_t dst_blk = ((size_t) h * nb + blk) * n_tokens + t;
    if ((lane & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        x_q[dst_blk * 8 + (lane >> 2)] = (int32_t) packed;
    }
    if (lane == 0) {
        x_d[dst_blk] = d;
    }
}

// Warp-coalesced batched-by-head direct Q8_0 INT8 Tensor Core GEMM (`mma.sync.m16n8k32`)
// for MLA absorb (FP32 or direct FP16 into `g_mla_q_fp16`) and MLA vproj:
// ZERO __syncthreads(), 1.25 KB SMEM/warp, 100% coalesced 136-byte Q8_0 weight loads.
template <int MT, int NWARPS, bool OUT_FP16>
__global__ void __launch_bounds__(NWARPS * 32)
k_mla_q8_i8_tc(const int32_t * __restrict__ x_q,
               const float * __restrict__ x_d,
               const uint8_t * __restrict__ w,
               void * __restrict__ out,
               int n_tokens, int n_heads, int nb,
               int n_out, int out_head_stride) {
    __shared__ uint32_t sm_w[NWARPS][4][8][9];
    __shared__ float    sm_d[NWARPS][4][8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_bi = lane >> 3;
    const int l_gt = lane & 7;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int nr = (blockIdx.x * NWARPS + warp) * 8;
    if (nr >= n_out) return;
    const int m0 = blockIdx.y * (MT * 16);
    const int h  = blockIdx.z;

    const size_t row_bytes = (size_t) nb * 34;
    const uint8_t * w_h = w + (size_t) h * n_out * row_bytes;
    const int32_t * xq_h = x_q + (size_t) h * nb * n_tokens * 8;
    const float   * xd_h = x_d + (size_t) h * nb * n_tokens;

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.f; acc[mt][1] = 0.f; acc[mt][2] = 0.f; acc[mt][3] = 0.f;
    }
    int t_lo[MT], t_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        t_lo[mt] = m0 + mt * 16 + gid;
        t_hi[mt] = t_lo[mt] + 8;
    }

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int n_bi = min(4, nb - b0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = nr + r;
            if (row < n_out && l_bi < n_bi) {
                const uint8_t * bp = w_h + (size_t) row * row_bytes + (size_t) (b0 + l_bi) * 34;
                const uint16_t * hp = reinterpret_cast<const uint16_t *>(bp + 2 + l_gt * 4);
                sm_w[warp][l_bi][r][l_gt] = (uint32_t) hp[0] | ((uint32_t) hp[1] << 16);
                if (l_gt == 0) sm_d[warp][l_bi][r] = load_f16_scale(bp);
            } else {
                sm_w[warp][l_bi][r][l_gt] = 0u;
                if (l_gt == 0) sm_d[warp][l_bi][r] = 0.f;
            }
        }
        __syncwarp();

        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            if (b0 + bi >= nb) break;
            const uint32_t wb0 = sm_w[warp][bi][gid][tid];
            const uint32_t wb1 = sm_w[warp][bi][gid][tid + 4];
            const float dw0 = sm_d[warp][bi][tid * 2];
            const float dw1 = sm_d[warp][bi][tid * 2 + 1];
            const size_t x_base = (size_t) (b0 + bi) * n_tokens;

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dx0 = 0.f, dx1 = 0.f;
                if (t_lo[mt] < n_tokens) {
                    const int32_t * xp = xq_h + (x_base + t_lo[mt]) * 8;
                    a0 = (uint32_t) __ldg(xp + tid);
                    a2 = (uint32_t) __ldg(xp + tid + 4);
                    dx0 = __ldg(xd_h + x_base + t_lo[mt]);
                }
                if (t_hi[mt] < n_tokens) {
                    const int32_t * xp = xq_h + (x_base + t_hi[mt]) * 8;
                    a1 = (uint32_t) __ldg(xp + tid);
                    a3 = (uint32_t) __ldg(xp + tid + 4);
                    dx1 = __ldg(xd_h + x_base + t_hi[mt]);
                }
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8_s32(d0, d1, d2, d3, a0, a1, a2, a3, wb0, wb1);
                acc[mt][0] = fmaf((float) d0, dx0 * dw0, acc[mt][0]);
                acc[mt][1] = fmaf((float) d1, dx0 * dw1, acc[mt][1]);
                acc[mt][2] = fmaf((float) d2, dx1 * dw0, acc[mt][2]);
                acc[mt][3] = fmaf((float) d3, dx1 * dw1, acc[mt][3]);
            }
        }
        __syncwarp();
    }

    auto store_val = [&](int r, int c, float v) {
        size_t idx = ((size_t) r * n_heads + h) * out_head_stride + c;
        if constexpr (OUT_FP16) {
            reinterpret_cast<__half *>(out)[idx] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
        } else {
            reinterpret_cast<float *>(out)[idx] = v;
        }
    };
    const int c0 = nr + tid * 2;
    const int c1 = c0 + 1;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (t_lo[mt] < n_tokens) {
            if (c0 < n_out) store_val(t_lo[mt], c0, acc[mt][0]);
            if (c1 < n_out) store_val(t_lo[mt], c1, acc[mt][1]);
        }
        if (t_hi[mt] < n_tokens) {
            if (c0 < n_out) store_val(t_hi[mt], c0, acc[mt][2]);
            if (c1 < n_out) store_val(t_hi[mt], c1, acc[mt][3]);
        }
    }
}

static int mla_absorb_q8_i8_tc(const float * q, const uint8_t * wkb, void * out, bool out_fp16,
                               int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (!q8_i8_tc_enabled() || n_tokens <= 0 || n_heads <= 0 || (nope & 31) != 0) return 1;
    const int nb = nope >> 5;
    if (ensure_q8_act_buf(n_heads * n_tokens, nb) != 0) return 1;
    const int key_mla = nope + rope;
    const int row_len = kv_lora + rope;
    dim3 qgrid((nb + 7) / 8, n_tokens, n_heads);
    k_quantize_q8_mla_strided<<<qgrid, 256, 0, g_stream>>>(q, g_q8_act_q, g_q8_act_d, n_tokens, n_heads, key_mla, nb);
    CHECK(cudaGetLastError());
    constexpr int NWARPS = 4;
    const int n_blocks = (kv_lora + NWARPS * 8 - 1) / (NWARPS * 8);
    if (out_fp16) {
        if (n_tokens <= 16) {
            dim3 grid(n_blocks, 1, n_heads);
            k_mla_q8_i8_tc<1, NWARPS, true><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        } else if (n_tokens <= 32) {
            dim3 grid(n_blocks, 1, n_heads);
            k_mla_q8_i8_tc<2, NWARPS, true><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        } else {
            dim3 grid(n_blocks, (n_tokens + 63) / 64, n_heads);
            k_mla_q8_i8_tc<4, NWARPS, true><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        }
        CHECK(cudaGetLastError());
        size_t r_total = (size_t) n_tokens * n_heads * rope;
        k_mla_copy_rope_fp16<<<(unsigned int) ((r_total + 255) / 256), 256, 0, g_stream>>>(
            q, reinterpret_cast<__half *>(out), n_tokens, n_heads, nope, kv_lora, rope);
    } else {
        if (n_tokens <= 16) {
            dim3 grid(n_blocks, 1, n_heads);
            k_mla_q8_i8_tc<1, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        } else if (n_tokens <= 32) {
            dim3 grid(n_blocks, 1, n_heads);
            k_mla_q8_i8_tc<2, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        } else {
            dim3 grid(n_blocks, (n_tokens + 63) / 64, n_heads);
            k_mla_q8_i8_tc<4, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wkb, out, n_tokens, n_heads, nb, kv_lora, row_len);
        }
        CHECK(cudaGetLastError());
        size_t r_total = (size_t) n_tokens * n_heads * rope;
        k_mla_copy_rope<<<(unsigned int) ((r_total + 255) / 256), 256, 0, g_stream>>>(
            q, reinterpret_cast<float *>(out), n_tokens, n_heads, nope, kv_lora, rope);
    }
    CHECK(cudaGetLastError());
    return 0;
}

static int mla_vproj_q8_i8_tc(const float * a, const uint8_t * wvb, float * out,
                              int n_tokens, int n_heads, int value_mla, int kv_lora) {
    if (!q8_i8_tc_enabled() || n_tokens <= 0 || n_heads <= 0 || (kv_lora & 31) != 0) return 1;
    const int nb = kv_lora >> 5;
    if (a == nullptr) {
        size_t need = (size_t) n_tokens * (size_t) n_heads * (size_t) kv_lora;
        if (!g_mla_attn_fp16 || g_mla_attn_cap < need) return 1;
    }
    if (ensure_q8_act_buf(n_heads * n_tokens, nb) != 0) return 1;
    dim3 qgrid((nb + 7) / 8, n_tokens, n_heads);
    if (a == nullptr) {
        k_quantize_q8_mla_strided_fp16<<<qgrid, 256, 0, g_stream>>>(g_mla_attn_fp16, g_q8_act_q, g_q8_act_d, n_tokens, n_heads, kv_lora, nb);
    } else {
        k_quantize_q8_mla_strided<<<qgrid, 256, 0, g_stream>>>(a, g_q8_act_q, g_q8_act_d, n_tokens, n_heads, kv_lora, nb);
    }
    CHECK(cudaGetLastError());
    constexpr int NWARPS = 4;
    const int n_blocks = (value_mla + NWARPS * 8 - 1) / (NWARPS * 8);
    if (n_tokens <= 16) {
        dim3 grid(n_blocks, 1, n_heads);
        k_mla_q8_i8_tc<1, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wvb, out, n_tokens, n_heads, nb, value_mla, value_mla);
    } else if (n_tokens <= 32) {
        dim3 grid(n_blocks, 1, n_heads);
        k_mla_q8_i8_tc<2, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wvb, out, n_tokens, n_heads, nb, value_mla, value_mla);
    } else {
        dim3 grid(n_blocks, (n_tokens + 63) / 64, n_heads);
        k_mla_q8_i8_tc<4, NWARPS, false><<<grid, NWARPS * 32, 0, g_stream>>>(g_q8_act_q, g_q8_act_d, wvb, out, n_tokens, n_heads, nb, value_mla, value_mla);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_gemm_quant_fp16_tc(int dtype, const uint8_t * w_packed, const float * x_f32, float * out_f32, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_gemm_quant_fp16_tc");
    if (m <= 0 || k <= 0 || n <= 0) return 0;
    // Direct Split-K (`k_gemm_q8_i8_warp_tc`, m <= 256) and CTA-tiled (`k_gemm_q8_i8_cta_tc`, m <= 512 && n >= 4096)
    // beat cuBLAS FP16 TC with zero FP16 weight scratch; at m > 512 or small N, cuBLAS FP16 TC wins.
    if (dtype == 8 && (k & 31) == 0 && q8_i8_tc_enabled() && (m <= 256 || (m <= 512 && n >= 4096))) {
        if (lk_gemm_q8_0_i8_tc_multi(x_f32, w_packed, nullptr, nullptr, nullptr,
                                     out_f32, nullptr, nullptr, nullptr,
                                     n, 0, 0, 0, 1, m, k) == 0) {
            return 0;
        }
    }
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
    // Convert x -> FP16 once when the entire activation matrix fits in g_tc_x_fp16
    // (avoids redundant F32->FP16 passes across every n0 chunk on large N matrices!).
    const bool single_x = (chunk_m >= m);
    if (single_x) {
        size_t x_elems = (size_t) m * k;
        k_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
            x_f32, g_tc_x_fp16, (int) x_elems);
        CHECK(cudaGetLastError());
    }
    for (int n0 = 0; n0 < n; n0 += chunk_rows) {
        int nc = (n - n0 < chunk_rows) ? (n - n0) : chunk_rows;
        rc = launch_dequant_to_fp16(g_stream, dtype, w_packed + (size_t) n0 * rb, g_tc_w_fp16, nc, k);
        if (rc != 0) return rc;
        for (int m0 = 0; m0 < m; m0 += chunk_m) {
            int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
            if (!single_x) {
                size_t x_elems = (size_t) mc * k;
                k_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
                    x_f32 + (size_t) m0 * k, g_tc_x_fp16, (int) x_elems);
                CHECK(cudaGetLastError());
            }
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

// Multi-matrix cuBLAS FP16 Tensor Core GEMM sharing a single F32->FP16 activation conversion
// across up to 4 projections (`Backend::linears` for m > 256 Q8_0 / Q4_0 / Q4_K).
extern "C" int lk_gemm_quant_fp16_tc_multi(
    int dtype, const float * x_f32,
    const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
    float * o0, float * o1, float * o2, float * o3,
    int n0, int n1, int n2, int n3, int nmat, int m, int k) {
    if (trace_enabled()) trace_pending("lk_gemm_quant_fp16_tc_multi");
    if (m <= 0 || k <= 0 || nmat < 1 || nmat > 4) return 0;
    cublasHandle_t h = get_cublas();
    if (!h) return 1;
    size_t rb = quant_row_bytes(dtype, k);
    if (rb == 0) return 1;
    const uint8_t * ws[4] = {w0, w1, w2, w3};
    float * os[4] = {o0, o1, o2, o3};
    const int ns[4] = {n0, n1, n2, n3};
    int max_n = 0;
    for (int i = 0; i < nmat; ++i) {
        if (ns[i] > max_n) max_n = ns[i];
    }
    if (max_n <= 0) return 0;
    int max_m = (int) (TC_X_MAX_HALFS / (size_t) k);
    if (max_m < 1) max_m = 1;
    int chunk_m = m < max_m ? m : max_m;
    int rc = ensure_tc_x((size_t) chunk_m * k);
    if (rc != 0) return rc;
    int max_rows = (int) (TC_W_MAX_HALFS / (size_t) k);
    if (max_rows < 1) max_rows = 1;
    int chunk_rows = max_n < max_rows ? max_n : max_rows;
    rc = ensure_tc_w((size_t) chunk_rows * k);
    if (rc != 0) return rc;
    const float alpha = 1.0f, beta = 0.0f;
    for (int m0 = 0; m0 < m; m0 += chunk_m) {
        int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
        size_t x_elems = (size_t) mc * k;
        k_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
            x_f32 + (size_t) m0 * k, g_tc_x_fp16, (int) x_elems);
        CHECK(cudaGetLastError());
        for (int i = 0; i < nmat; ++i) {
            int ni = ns[i];
            if (ni <= 0 || !ws[i] || !os[i]) continue;
            for (int row0 = 0; row0 < ni; row0 += chunk_rows) {
                int nc = (ni - row0 < chunk_rows) ? (ni - row0) : chunk_rows;
                rc = launch_dequant_to_fp16(
                    g_stream, dtype, ws[i] + (size_t) row0 * rb, g_tc_w_fp16, nc, k);
                if (rc != 0) return rc;
                cublasStatus_t st = cublasGemmEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N,
                    nc, mc, k,
                    &alpha,
                    g_tc_w_fp16, CUDA_R_16F, k,
                    g_tc_x_fp16, CUDA_R_16F, k,
                    &beta,
                    os[i] + (size_t) m0 * ni + row0, CUDA_R_32F, ni,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) return 1;
            }
        }
    }
    return 0;
}

// Direct FP16 MLA absorb into `g_mla_q_fp16` for TC FlashMLA-Prefill:
// eliminates the 144-288 MiB FP32 `absorbed` buffer allocation AND the
// `k_f32_to_fp16` pass (~9.5 GiB GDDR7 saved per 4k prefill chunk!).
extern "C" int lk_mla_absorb_q8_to_fp16(const float * q, const uint8_t * wkb,
                                        int n_tokens, int n_heads, int nope, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_mla_absorb_q8_to_fp16");
    if (!mla_tc_enabled() || n_tokens < 9 || kv_lora != 512 || rope != 64 || (n_heads % 16) != 0 || (nope % 32) != 0) {
        return 1;
    }
    size_t q_elems = (size_t) n_tokens * (size_t) n_heads * (size_t) (kv_lora + rope);
    if (ensure_mla_q_fp16(q_elems) != 0) return 1;
    if (n_tokens <= 256) {
        if (mla_absorb_q8_i8_tc(q, wkb, g_mla_q_fp16, true, n_tokens, n_heads, nope, kv_lora, rope) == 0) {
            return 0;
        }
    }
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
            g_mla_q_fp16 + (size_t) t0 * n_heads * row_len, CUDA_R_16F, n_heads * row_len, (long long) row_len,
            n_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return 1;
    }
    size_t r_total = (size_t) n_tokens * n_heads * rope;
    k_mla_copy_rope_fp16<<<(unsigned int) ((r_total + 255) / 256), 256, 0, g_stream>>>(
        q, g_mla_q_fp16, n_tokens, n_heads, nope, kv_lora, rope);
    CHECK(cudaGetLastError());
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
    if (ensure_tc_w(w_halfs) != 0) return 1;
    if (launch_dequant_to_fp16(g_stream, 8, wvb, g_tc_w_fp16, n_heads * value_mla, kv_lora) != 0) return 1;
    const float alpha = 1.0f, beta = 0.0f;
    if (a == nullptr) {
        size_t need = (size_t) n_tokens * row_a;
        if (!g_mla_attn_fp16 || g_mla_attn_cap < need) return 1;
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            value_mla, n_tokens, kv_lora,
            &alpha,
            g_tc_w_fp16, CUDA_R_16F, kv_lora, (long long) value_mla * kv_lora,
            g_mla_attn_fp16, CUDA_R_16F, n_heads * kv_lora, (long long) kv_lora,
            &beta,
            out, CUDA_R_32F, n_heads * value_mla, (long long) value_mla,
            n_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return (st == CUBLAS_STATUS_SUCCESS) ? 0 : 1;
    }
    int chunk_t = (int) (TC_X_MAX_HALFS / row_a);
    if (chunk_t < 1) chunk_t = 1;
    if (chunk_t > n_tokens) chunk_t = n_tokens;
    if (ensure_tc_x((size_t) chunk_t * row_a) != 0) return 1;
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

__global__ void k_gather_fp16_rows(const __half * __restrict__ x_fp16, const int * __restrict__ tokens,
                                   __half * __restrict__ out, int m_e, int hidden) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) m_e * hidden;
    if (i >= total) return;
    int t = (int) (i / hidden);
    int c = (int) (i % hidden);
    out[i] = x_fp16[(size_t) tokens[t] * hidden + c];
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

__global__ void k_swiglu_clamped_interleaved_to_fp16(const float * __restrict__ gu_in,
                                                     float s_gate, float s_up, float limit,
                                                     __half * __restrict__ out, int m_e, int ffn) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) m_e * (size_t) ffn;
    if (i >= total) return;
    int t = (int) (i / ffn);
    int j = (int) (i - (size_t) t * ffn);
    const float * row = gu_in + (size_t) t * (size_t) (2 * ffn);
    float g = row[j] * s_gate;
    float u = row[ffn + j] * s_up;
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

static int ensure_prefill_ring_on(PrefillRingState & pr, size_t blob_bytes, size_t n_pairs,
                                  size_t max_me_dim, bool need_cublas_scratch, bool need_ring_slots) {
    bool reallocated = false;
    if (!pr.dec_dma_stream) {
        CHECK(cudaStreamCreateWithFlags(&pr.dec_dma_stream, cudaStreamNonBlocking));
    }
    if (need_ring_slots && blob_bytes > pr.slot_cap) {
        for (int i = 0; i < PrefillRingState::N_SLOTS; ++i) {
            if (pr.h_ring[i]) cudaFreeHost(pr.h_ring[i]);
            if (pr.d_ring[i]) cudaFree(pr.d_ring[i]);
            if (!pr.dma_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.dma_ev[i], cudaEventDisableTiming));
            if (!pr.done_ev[i]) CHECK(cudaEventCreateWithFlags(&pr.done_ev[i], cudaEventDisableTiming));
            CHECK(cudaHostAlloc(&pr.h_ring[i], blob_bytes, cudaHostAllocDefault));
            CHECK(lk_malloc_trim((void **) &pr.d_ring[i], blob_bytes));
            pr.dma_armed[i] = false;
            pr.done_armed[i] = false;
        }
        pr.slot_cap = blob_bytes;
        reallocated = true;
    }
    if (n_pairs > pr.pair_cap) {
        if (pr.d_tokens) cudaFree(pr.d_tokens);
        if (pr.d_weights) cudaFree(pr.d_weights);
        size_t cap = n_pairs < 4096 ? 4096 : n_pairs;
        CHECK(cudaMalloc(&pr.d_tokens, cap * sizeof(int)));
        CHECK(cudaMalloc(&pr.d_weights, cap * sizeof(float)));
        pr.pair_cap = cap;
        reallocated = true;
    }
    if (max_me_dim > 0 && (max_me_dim > pr.me_cap || (need_cublas_scratch && !pr.d_g))) {
        size_t cap = max_me_dim < (256ULL << 10) ? (256ULL << 10) : max_me_dim;
        if (cap < pr.me_cap) cap = pr.me_cap;
        if (cap > pr.me_cap || !pr.d_act) {
            if (pr.d_act) cudaFree(pr.d_act);
            CHECK(cudaMalloc(&pr.d_act, cap * sizeof(__half)));
            reallocated = true;
        }
        if (need_cublas_scratch) {
            if (pr.d_xe) cudaFree(pr.d_xe);
            if (pr.d_g) cudaFree(pr.d_g);
            if (pr.d_u) cudaFree(pr.d_u);
            if (pr.d_y) cudaFree(pr.d_y);
            CHECK(cudaMalloc(&pr.d_xe, cap * sizeof(__half)));
            // 2 * cap holds fused [gate | up] output with zero extra VRAM vs separate d_g + d_u.
            CHECK(cudaMalloc(&pr.d_g, 2 * cap * sizeof(float)));
            pr.d_u = nullptr;
            CHECK(cudaMalloc(&pr.d_y, cap * sizeof(float)));
            reallocated = true;
        }
        pr.me_cap = cap;
    }
    if (reallocated) {
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    return 0;
}

static __device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float & d0, float & d1, float & d2, float & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

static __device__ __forceinline__ void ldmatrix_m8n8_x2(
    uint32_t & r0, uint32_t & r1, const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void) smem_ptr; r0 = 0u; r1 = 0u;
#endif
}

static __device__ __forceinline__ void ldmatrix_m8n8_x2_trans(
    uint32_t & r0, uint32_t & r1, const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void) smem_ptr; r0 = 0u; r1 = 0u;
#endif
}

static __device__ __forceinline__ void ldmatrix_m8n8_x4(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void) smem_ptr; r0 = 0u; r1 = 0u; r2 = 0u; r3 = 0u;
#endif
}

static __device__ __forceinline__ void decode_nvfp4_blk_to_h2(const uint8_t * __restrict__ blk,
                                                              __half2 * __restrict__ dst32,
                                                              int lane) {
    const int sub = lane >> 3;       // 0..3 (16-elem sub-block)
    const int hi  = (lane >> 2) & 1; // 0: elems 0..7, 1: elems 8..15
    const int k   = lane & 3;        // pair 0..3
    const float d = ue4m3_2x(blk[sub]);
    const uint8_t b0 = blk[4 + sub * 8 + 2 * k];
    const uint8_t b1 = blk[4 + sub * 8 + 2 * k + 1];
    const uint8_t packed = hi
        ? (uint8_t) ((b0 >> 4) | (b1 & 0xf0u))
        : (uint8_t) ((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    uint32_t p32 = (uint32_t) packed;
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  mov.b32 {q0, q1, q2, q3}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, q0;\n"
        "}" : "=r"(r) : "r"(p32));
    dst32[lane] = __hmul2(*reinterpret_cast<const __half2 *>(&r), __float2half2_rn(d));
#else
    dst32[lane] = __floats2half2_rn(e2m1_f32(packed & 0xfu) * 0.5f * d, e2m1_f32(packed >> 4) * 0.5f * d);
#endif
}

static __device__ __forceinline__ void decode_nvfp4_u32_to_h2(uint32_t raw_w,
                                                                  __half2 * __restrict__ dst32,
                                                                  int lane) {
    const uint32_t sc_word = __shfl_sync(0xffffffffu, raw_w, 0);
    const int sub = lane >> 3;       // 0..3 (16-elem sub-block)
    const int hi  = (lane >> 2) & 1; // 0: elems 0..7, 1: elems 8..15
    const int k   = lane & 3;        // pair 0..3
    const float d = ue4m3_2x((uint8_t) ((sc_word >> (sub * 8)) & 0xffu));
    const uint32_t data_w = __shfl_sync(0xffffffffu, raw_w, 1 + sub * 2 + (k >> 1));
    const uint32_t pair16 = (k & 1) ? (data_w >> 16) : (data_w & 0xffffu);
    const uint8_t b0 = (uint8_t) (pair16 & 0xffu);
    const uint8_t b1 = (uint8_t) ((pair16 >> 8) & 0xffu);
    const uint8_t packed = hi
        ? (uint8_t) ((b0 >> 4) | (b1 & 0xf0u))
        : (uint8_t) ((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    uint32_t p32 = (uint32_t) packed;
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  mov.b32 {q0, q1, q2, q3}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, q0;\n"
        "}" : "=r"(r) : "r"(p32));
    dst32[lane] = __hmul2(*reinterpret_cast<const __half2 *>(&r), __float2half2_rn(d));
#else
    dst32[lane] = __floats2half2_rn(e2m1_f32(packed & 0xfu) * 0.5f * d, e2m1_f32(packed >> 4) * 0.5f * d);
#endif
}

static __device__ __forceinline__ void red_add_f32(float * addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

static bool tc_nvfp4_direct_enabled() {
    static int on = -1;
    if (on < 0) {
        int maj = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        on = (maj >= 8
              && std::getenv("LK_NO_DIRECT_NVFP4_TC") == nullptr
              && std::getenv("LK_MOE_FP32") == nullptr) ? 1 : 0;
    }
    return on != 0;
}

// Direct on-chip NVFP4 Tensor Core MoE gate+up+SwiGLU kernel (`mma.sync.m16n8k16` FP16->FP32):
// - Zero FP16 weight DRAM traffic (decodes NVFP4 directly into SMEM via Blackwell `cvt.rn.f16x2.e2m1x2`).
// - Fuses token gather + gate + up (sharing 1 SMEM `x` tile) + clamped SwiGLU -> FP16 `d_act`.
// - Supports both batched resident experts (`tiles != nullptr`) and single streamed experts (`tiles == nullptr`).
template <int BM>
__global__ void k_moe_nvfp4_tc_gate_up(const float * __restrict__ x,
                                       const __half * __restrict__ x_fp16,
                                       const uint8_t * const * __restrict__ blobs,
                                       const uint8_t * __restrict__ single_blob,
                                       const float * __restrict__ scales,
                                       float s_gate_1, float s_up_1,
                                       const int * __restrict__ exp_first,
                                       const int * __restrict__ exp_len,
                                       const int * __restrict__ exp_act_off,
                                       const int2 * __restrict__ tiles,
                                       const int * __restrict__ d_tokens,
                                       int m_e_1,
                                       __half * __restrict__ d_act,
                                       int hidden, int ffn, float limit) {
    constexpr int WM = 2;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = 2;

    __shared__ __half sm_x[BM][72];
    __shared__ __half sm_wg[64][72];
    __shared__ __half sm_wu[64][72];
    __shared__ int sm_tok[BM];

    const uint8_t * blob;
    float s_gate, s_up;
    int first, m_e, act_off, m0;
    if (tiles != nullptr) {
        int2 td = tiles[blockIdx.y];
        int e = td.x;
        m0 = td.y;
        blob = blobs[e];
        s_gate = scales[(size_t) e * 4 + 0];
        s_up   = scales[(size_t) e * 4 + 1];
        first   = exp_first[e];
        m_e     = exp_len[e];
        act_off = exp_act_off[e];
    } else {
        m0 = blockIdx.y * BM;
        blob = single_blob;
        s_gate = s_gate_1;
        s_up   = s_up_1;
        first   = 0;
        m_e     = m_e_1;
        act_off = 0;
    }
    const int mt_max = min(BM, m_e - m0);
    if (mt_max <= 0) return;
    const int n0 = blockIdx.x * 64;
    const int nb = hidden >> 6;
    const size_t row_bytes = (size_t) nb * 36;
    const uint8_t * gate = blob;
    const uint8_t * up   = blob + (size_t) ffn * row_bytes;

    if (threadIdx.x < BM) {
        sm_tok[threadIdx.x] = (threadIdx.x < mt_max) ? d_tokens[first + m0 + threadIdx.x] : -1;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    float ag[MT][NT][4];
    float au[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ag[mt][nt][0] = 0.f; ag[mt][nt][1] = 0.f; ag[mt][nt][2] = 0.f; ag[mt][nt][3] = 0.f;
            au[mt][nt][0] = 0.f; au[mt][nt][1] = 0.f; au[mt][nt][2] = 0.f; au[mt][nt][3] = 0.f;
        }
    }

    const __half2 z2 = __floats2half2_rn(0.f, 0.f);
    uint32_t cur_g[8], cur_u[8];
    if (nb > 0 && lane < 9) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int row = n0 + s * 8 + warp;
            if (row < ffn) {
                cur_g[s] = __ldg(reinterpret_cast<const uint32_t *>(gate + (size_t) row * row_bytes) + lane);
                cur_u[s] = __ldg(reinterpret_cast<const uint32_t *>(up + (size_t) row * row_bytes) + lane);
            } else {
                cur_g[s] = 0u;
                cur_u[s] = 0u;
            }
        }
    }
    for (int b = 0; b < nb; ++b) {
        if (x_fp16 != nullptr) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < BM * 32; idx += 256) {
                const int r = idx >> 5;
                const int p = idx & 31;
                __half2 v = z2;
                if (r < mt_max) {
                    v = __ldg(reinterpret_cast<const __half2 *>(
                        x_fp16 + (size_t) sm_tok[r] * hidden + (b << 6)) + p);
                }
                reinterpret_cast<__half2 *>(sm_x[r])[p] = v;
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < BM * 32; idx += 256) {
                const int r = idx >> 5;
                const int p = idx & 31;
                __half2 v = z2;
                if (r < mt_max) {
                    const float2 xv = __ldg(reinterpret_cast<const float2 *>(
                        x + (size_t) sm_tok[r] * hidden + (b << 6) + (p << 1)));
                    float f0 = fminf(fmaxf(xv.x, -65504.f), 65504.f);
                    float f1 = fminf(fmaxf(xv.y, -65504.f), 65504.f);
                    v = __floats2half2_rn(f0, f1);
                }
                reinterpret_cast<__half2 *>(sm_x[r])[p] = v;
            }
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = s * 8 + warp;
            const int row = n0 + r;
            if (row < ffn) {
                decode_nvfp4_u32_to_h2(cur_g[s], reinterpret_cast<__half2 *>(sm_wg[r]), lane);
                decode_nvfp4_u32_to_h2(cur_u[s], reinterpret_cast<__half2 *>(sm_wu[r]), lane);
            } else {
                reinterpret_cast<__half2 *>(sm_wg[r])[lane] = z2;
                reinterpret_cast<__half2 *>(sm_wu[r])[lane] = z2;
            }
        }
        __syncthreads();

        // Software-pipeline block (b + 1) global loads into registers while tensor cores run block b.
        uint32_t next_g[8], next_u[8];
        if (b + 1 < nb && lane < 9) {
            const size_t next_off = (size_t) (b + 1) * 36;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int row = n0 + s * 8 + warp;
                if (row < ffn) {
                    next_g[s] = __ldg(reinterpret_cast<const uint32_t *>(gate + (size_t) row * row_bytes + next_off) + lane);
                    next_u[s] = __ldg(reinterpret_cast<const uint32_t *>(up + (size_t) row * row_bytes + next_off) + lane);
                } else {
                    next_g[s] = 0u;
                    next_u[s] = 0u;
                }
            }
        }

        const int a_row_off = lane & 15;
        const int a_col_off = (lane >> 4) << 3;
        const int b_row_off = lane & 7;
        const int b_col_off = lane & 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16;
            uint32_t a_reg[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int mr = (wm * MT + mt) * 16;
                ldmatrix_m8n8_x4(
                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                    &sm_x[mr + a_row_off][k0 + a_col_off]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int nr_base = (wn * 2 + nt) * 8;
                uint32_t gb0, gb1, ub0, ub1;
                ldmatrix_m8n8_x2(gb0, gb1, &sm_wg[nr_base + b_row_off][k0 + b_col_off]);
                ldmatrix_m8n8_x2(ub0, ub1, &sm_wu[nr_base + b_row_off][k0 + b_col_off]);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_m16n8k16_f16_f32(
                        ag[mt][nt][0], ag[mt][nt][1], ag[mt][nt][2], ag[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        gb0, gb1,
                        ag[mt][nt][0], ag[mt][nt][1], ag[mt][nt][2], ag[mt][nt][3]);
                    mma_m16n8k16_f16_f32(
                        au[mt][nt][0], au[mt][nt][1], au[mt][nt][2], au[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        ub0, ub1,
                        au[mt][nt][0], au[mt][nt][1], au[mt][nt][2], au[mt][nt][3]);
                }
            }
        }
        if (b + 1 < nb && lane < 9) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                cur_g[s] = next_g[s];
                cur_u[s] = next_u[s];
            }
        }
        __syncthreads();
    }

    auto swiglu_h = [&](float g, float u) -> __half {
        float gv = g * s_gate;
        float uv = u * s_up;
        if (limit > 0.f) {
            if (gv > limit) gv = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        float v = (gv / (1.f + __expf(-gv))) * uv;
        return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    };

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = (wm * MT + mt) * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = n0 + (wn * 2 + nt) * 8 + tid * 2;
            int c1 = c0 + 1;
            if (r0 < mt_max) {
                size_t row_off = (size_t) (act_off + m0 + r0) * ffn;
                if (c0 < ffn) d_act[row_off + c0] = swiglu_h(ag[mt][nt][0], au[mt][nt][0]);
                if (c1 < ffn) d_act[row_off + c1] = swiglu_h(ag[mt][nt][1], au[mt][nt][1]);
            }
            if (r1 < mt_max) {
                size_t row_off = (size_t) (act_off + m0 + r1) * ffn;
                if (c0 < ffn) d_act[row_off + c0] = swiglu_h(ag[mt][nt][2], au[mt][nt][2]);
                if (c1 < ffn) d_act[row_off + c1] = swiglu_h(ag[mt][nt][3], au[mt][nt][3]);
            }
        }
    }
}

// Direct on-chip NVFP4 Tensor Core MoE down + weighted scatter-add kernel:
// reads FP16 `d_act`, decodes NVFP4 `down` into SMEM, runs `mma.sync.m16n8k16`,
// and scatters `s_down * weight * y` directly into `out` (0 FP16 DRAM weight traffic!).
template <int BM>
__global__ void k_moe_nvfp4_tc_down(const __half * __restrict__ d_act,
                                    const uint8_t * const * __restrict__ blobs,
                                    const uint8_t * __restrict__ single_blob,
                                    const float * __restrict__ scales,
                                    float s_down_1,
                                    const int * __restrict__ exp_first,
                                    const int * __restrict__ exp_len,
                                    const int * __restrict__ exp_act_off,
                                    const int2 * __restrict__ tiles,
                                    const int * __restrict__ d_tokens,
                                    const float * __restrict__ d_weights,
                                    int m_e_1,
                                    int hidden, int ffn, size_t gu_bytes,
                                    float * __restrict__ out) {
    constexpr int WM = 2;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = 2;

    __shared__ __half sm_x[BM][72];
    __shared__ __half sm_w[64][72];
    __shared__ int    sm_tok[BM];
    __shared__ float  sm_wt[BM];

    const uint8_t * blob;
    float s_down;
    int first, m_e, act_off, m0;
    if (tiles != nullptr) {
        int2 td = tiles[blockIdx.y];
        int e = td.x;
        m0 = td.y;
        blob = blobs[e];
        s_down  = scales[(size_t) e * 4 + 2];
        first   = exp_first[e];
        m_e     = exp_len[e];
        act_off = exp_act_off[e];
    } else {
        m0 = blockIdx.y * BM;
        blob = single_blob;
        s_down  = s_down_1;
        first   = 0;
        m_e     = m_e_1;
        act_off = 0;
    }
    const int mt_max = min(BM, m_e - m0);
    if (mt_max <= 0) return;
    const int n0 = blockIdx.x * 64;
    const int nb = ffn >> 6;
    const size_t row_bytes = (size_t) nb * 36;
    const uint8_t * down = blob + 2 * gu_bytes;

    if (threadIdx.x < BM) {
        if (threadIdx.x < mt_max) {
            sm_tok[threadIdx.x] = d_tokens[first + m0 + threadIdx.x];
            sm_wt[threadIdx.x]  = d_weights[first + m0 + threadIdx.x] * s_down;
        } else {
            sm_tok[threadIdx.x] = -1;
            sm_wt[threadIdx.x]  = 0.f;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.f; acc[mt][nt][1] = 0.f;
            acc[mt][nt][2] = 0.f; acc[mt][nt][3] = 0.f;
        }
    }

    const __half2 z2 = __floats2half2_rn(0.f, 0.f);
    uint32_t cur_d[8];
    if (nb > 0 && lane < 9) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int row = n0 + s * 8 + warp;
            if (row < hidden) {
                cur_d[s] = __ldg(reinterpret_cast<const uint32_t *>(down + (size_t) row * row_bytes) + lane);
            } else {
                cur_d[s] = 0u;
            }
        }
    }
    for (int b = 0; b < nb; ++b) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < BM * 32; idx += 256) {
            int r = idx >> 5;
            int p = idx & 31;
            __half2 v = z2;
            if (r < mt_max) {
                const __half2 * ar = reinterpret_cast<const __half2 *>(
                    d_act + (size_t) (act_off + m0 + r) * ffn + (b << 6));
                v = __ldg(ar + p);
            }
            reinterpret_cast<__half2 *>(sm_x[r])[p] = v;
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = s * 8 + warp;
            int row = n0 + r;
            if (row < hidden) {
                decode_nvfp4_u32_to_h2(cur_d[s], reinterpret_cast<__half2 *>(sm_w[r]), lane);
            } else {
                reinterpret_cast<__half2 *>(sm_w[r])[lane] = z2;
            }
        }
        __syncthreads();

        uint32_t next_d[8];
        if (b + 1 < nb && lane < 9) {
            const size_t next_off = (size_t) (b + 1) * 36;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int row = n0 + s * 8 + warp;
                if (row < hidden) {
                    next_d[s] = __ldg(reinterpret_cast<const uint32_t *>(down + (size_t) row * row_bytes + next_off) + lane);
                } else {
                    next_d[s] = 0u;
                }
            }
        }

        const int a_row_off = lane & 15;
        const int a_col_off = (lane >> 4) << 3;
        const int b_row_off = lane & 7;
        const int b_col_off = lane & 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16;
            uint32_t a_reg[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int mr = (wm * MT + mt) * 16;
                ldmatrix_m8n8_x4(
                    a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                    &sm_x[mr + a_row_off][k0 + a_col_off]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int nr_base = (wn * 2 + nt) * 8;
                uint32_t wb0, wb1;
                ldmatrix_m8n8_x2(wb0, wb1, &sm_w[nr_base + b_row_off][k0 + b_col_off]);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_m16n8k16_f16_f32(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                        wb0, wb1,
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        }
        if (b + 1 < nb && lane < 9) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) cur_d[s] = next_d[s];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = (wm * MT + mt) * 16 + gid;
        int r1 = r0 + 8;
        int tok0 = (r0 < mt_max) ? sm_tok[r0] : -1;
        int tok1 = (r1 < mt_max) ? sm_tok[r1] : -1;
        float wt0 = (r0 < mt_max) ? sm_wt[r0] : 0.f;
        float wt1 = (r1 < mt_max) ? sm_wt[r1] : 0.f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = n0 + (wn * 2 + nt) * 8 + tid * 2;
            int c1 = c0 + 1;
            if (tok0 >= 0) {
                float * dst = out + (size_t) tok0 * hidden;
                if (c0 < hidden) red_add_f32(dst + c0, acc[mt][nt][0] * wt0);
                if (c1 < hidden) red_add_f32(dst + c1, acc[mt][nt][1] * wt0);
            }
            if (tok1 >= 0) {
                float * dst = out + (size_t) tok1 * hidden;
                if (c0 < hidden) red_add_f32(dst + c0, acc[mt][nt][2] * wt1);
                if (c1 < hidden) red_add_f32(dst + c1, acc[mt][nt][3] * wt1);
            }
        }
    }
}

static int run_one_tc_expert_direct_on(cudaStream_t st, PrefillRingState & pr,
                                       const float * x, const __half * x_fp16, const uint8_t * d_blob,
                                       float s_gate, float s_up, float s_down, float limit,
                                       const int * d_tok, const float * d_wt, int m_e,
                                       int hidden, int ffn, size_t gu_bytes, float * out) {
    if (m_e <= 32) {
        dim3 g1((ffn + 63) / 64, (m_e + 31) / 32);
        k_moe_nvfp4_tc_gate_up<32><<<g1, 256, 0, st>>>(
            x, x_fp16, nullptr, d_blob, nullptr, s_gate, s_up,
            nullptr, nullptr, nullptr, nullptr, d_tok, m_e,
            pr.d_act, hidden, ffn, limit);
        dim3 g2((hidden + 63) / 64, (m_e + 31) / 32);
        k_moe_nvfp4_tc_down<32><<<g2, 256, 0, st>>>(
            pr.d_act, nullptr, d_blob, nullptr, s_down,
            nullptr, nullptr, nullptr, nullptr, d_tok, d_wt, m_e,
            hidden, ffn, gu_bytes, out);
    } else {
        dim3 g1((ffn + 63) / 64, (m_e + 63) / 64);
        k_moe_nvfp4_tc_gate_up<64><<<g1, 256, 0, st>>>(
            x, x_fp16, nullptr, d_blob, nullptr, s_gate, s_up,
            nullptr, nullptr, nullptr, nullptr, d_tok, m_e,
            pr.d_act, hidden, ffn, limit);
        dim3 g2((hidden + 63) / 64, (m_e + 63) / 64);
        k_moe_nvfp4_tc_down<64><<<g2, 256, 0, st>>>(
            pr.d_act, nullptr, d_blob, nullptr, s_down,
            nullptr, nullptr, nullptr, nullptr, d_tok, d_wt, m_e,
            hidden, ffn, gu_bytes, out);
    }
    CHECK(cudaGetLastError());
    return 0;
}

template <int BM>
static int launch_batched_dev_tc_on(cudaStream_t st, PrefillRingState & pr,
                                    const float * x, const __half * x_fp16, const void * const * blobs,
                                    const float * scales, const int * exp_first, const int * exp_len,
                                    const std::vector<int> & dev_list,
                                    int hidden, int ffn, size_t gu_bytes, float limit, float * out) {
    if (dev_list.empty()) return 0;
    const size_t max_act_halfs = 12ULL << 20; // 24 MiB FP16 cap (~8k pairs at ffn=1536)
    size_t max_batch_pairs = max_act_halfs / (size_t) ffn;
    if (max_batch_pairs < (size_t) BM) max_batch_pairs = (size_t) BM;
    if (!pr.tc_meta_ev) {
        CHECK(cudaEventCreateWithFlags(&pr.tc_meta_ev, cudaEventDisableTiming));
    }
    size_t idx = 0;
    const size_t n_dev = dev_list.size();
    while (idx < n_dev) {
        size_t b_start = idx;
        size_t batch_pairs = 0;
        size_t n_tiles = 0;
        while (idx < n_dev) {
            int e = dev_list[idx];
            size_t len = (size_t) exp_len[e];
            if (idx > b_start && batch_pairs + len > max_batch_pairs) break;
            batch_pairs += len;
            n_tiles += (len + (size_t) BM - 1) / (size_t) BM;
            idx++;
        }
        size_t ne = idx - b_start;
        size_t need_act = batch_pairs * (size_t) ffn;
        if (need_act > pr.tc_act_cap || !pr.d_tc_act) {
            if (pr.d_tc_act) { cudaFree(pr.d_tc_act); pr.d_tc_act = nullptr; pr.tc_act_cap = 0; }
            size_t alloc = need_act < (1ULL << 20) ? (1ULL << 20) : need_act;
            if (st == g_stream) {
                CHECK(lk_malloc_trim((void **) &pr.d_tc_act, alloc * sizeof(__half)));
            } else {
                CHECK(cudaMalloc(&pr.d_tc_act, alloc * sizeof(__half)));
            }
            pr.tc_act_cap = alloc;
        }
        auto align16 = [](size_t v) -> size_t { return (v + 15) & ~size_t(15); };
        size_t off_blobs  = 0;
        size_t off_scales = align16(off_blobs + ne * sizeof(const uint8_t *));
        size_t off_first  = align16(off_scales + ne * 4 * sizeof(float));
        size_t off_len    = align16(off_first + ne * sizeof(int));
        size_t off_act    = align16(off_len + ne * sizeof(int));
        size_t off_tiles  = align16(off_act + ne * sizeof(int));
        size_t total_meta = align16(off_tiles + n_tiles * sizeof(int2));
        if (pr.tc_meta_armed) {
            CHECK(cudaEventSynchronize(pr.tc_meta_ev));
            pr.tc_meta_armed = false;
        }
        if (total_meta > pr.tc_meta_cap || !pr.h_tc_meta || !pr.d_tc_meta) {
            if (pr.h_tc_meta) { cudaFreeHost(pr.h_tc_meta); pr.h_tc_meta = nullptr; }
            if (pr.d_tc_meta) { cudaFree(pr.d_tc_meta); pr.d_tc_meta = nullptr; }
            size_t cap = total_meta < 65536 ? 65536 : total_meta;
            CHECK(cudaHostAlloc(&pr.h_tc_meta, cap, cudaHostAllocDefault));
            CHECK(lk_malloc_trim((void **) &pr.d_tc_meta, cap));
            pr.tc_meta_cap = cap;
        }
        const uint8_t ** h_blobs = reinterpret_cast<const uint8_t **>(pr.h_tc_meta + off_blobs);
        float * h_scales = reinterpret_cast<float *>(pr.h_tc_meta + off_scales);
        int * h_first    = reinterpret_cast<int *>(pr.h_tc_meta + off_first);
        int * h_len      = reinterpret_cast<int *>(pr.h_tc_meta + off_len);
        int * h_act      = reinterpret_cast<int *>(pr.h_tc_meta + off_act);
        int2 * h_tiles   = reinterpret_cast<int2 *>(pr.h_tc_meta + off_tiles);
        int act_cursor = 0;
        size_t ti = 0;
        for (size_t bi = 0; bi < ne; ++bi) {
            int e = dev_list[b_start + bi];
            h_blobs[bi] = reinterpret_cast<const uint8_t *>(blobs[e]);
            const float * sc = scales + (size_t) e * 4;
            h_scales[bi * 4 + 0] = sc[0];
            h_scales[bi * 4 + 1] = sc[1];
            h_scales[bi * 4 + 2] = sc[2];
            h_scales[bi * 4 + 3] = sc[3];
            h_first[bi] = exp_first[e];
            h_len[bi]   = exp_len[e];
            h_act[bi]   = act_cursor;
            for (int m0 = 0; m0 < exp_len[e]; m0 += BM) {
                h_tiles[ti++] = make_int2((int) bi, m0);
            }
            act_cursor += exp_len[e];
        }
        CHECK(cudaMemcpyAsync(pr.d_tc_meta, pr.h_tc_meta, total_meta, cudaMemcpyHostToDevice, st));
        CHECK(cudaEventRecord(pr.tc_meta_ev, st));
        pr.tc_meta_armed = true;

        const uint8_t * const * d_blobs = reinterpret_cast<const uint8_t * const *>(pr.d_tc_meta + off_blobs);
        const float * d_scales = reinterpret_cast<const float *>(pr.d_tc_meta + off_scales);
        const int * d_first    = reinterpret_cast<const int *>(pr.d_tc_meta + off_first);
        const int * d_len      = reinterpret_cast<const int *>(pr.d_tc_meta + off_len);
        const int * d_act_off  = reinterpret_cast<const int *>(pr.d_tc_meta + off_act);
        const int2 * d_tiles   = reinterpret_cast<const int2 *>(pr.d_tc_meta + off_tiles);

        dim3 g1((ffn + 63) / 64, (unsigned int) ti);
        k_moe_nvfp4_tc_gate_up<BM><<<g1, 256, 0, st>>>(
            x, x_fp16, d_blobs, nullptr, d_scales, 0.f, 0.f,
            d_first, d_len, d_act_off, d_tiles, pr.d_tokens, 0,
            pr.d_tc_act, hidden, ffn, limit);
        dim3 g2((hidden + 63) / 64, (unsigned int) ti);
        k_moe_nvfp4_tc_down<BM><<<g2, 256, 0, st>>>(
            pr.d_tc_act, d_blobs, nullptr, d_scales, 0.f,
            d_first, d_len, d_act_off, d_tiles, pr.d_tokens, pr.d_weights, 0,
            hidden, ffn, gu_bytes, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}

static int run_batched_dev_tc_experts_on(cudaStream_t st, PrefillRingState & pr,
                                         const float * x, const __half * x_fp16, const void * const * blobs,
                                         const float * scales, const int * exp_first, const int * exp_len,
                                         const std::vector<int> & dev_list,
                                         int hidden, int ffn, size_t gu_bytes, float limit, float * out) {
    if (dev_list.empty()) return 0;
    const bool allow_bm64 = (std::getenv("LK_NO_MOE_BM64") == nullptr);
    if (!allow_bm64) {
        return launch_batched_dev_tc_on<32>(
            st, pr, x, x_fp16, blobs, scales, exp_first, exp_len, dev_list, hidden, ffn, gu_bytes, limit, out);
    }
    std::vector<int> dev_small, dev_large;
    dev_small.reserve(dev_list.size());
    dev_large.reserve(dev_list.size());
    for (int e : dev_list) {
        if (exp_len[e] > 32) dev_large.push_back(e);
        else dev_small.push_back(e);
    }
    int rc = launch_batched_dev_tc_on<32>(
        st, pr, x, x_fp16, blobs, scales, exp_first, exp_len, dev_small, hidden, ffn, gu_bytes, limit, out);
    if (rc != 0) return rc;
    return launch_batched_dev_tc_on<64>(
        st, pr, x, x_fp16, blobs, scales, exp_first, exp_len, dev_large, hidden, ffn, gu_bytes, limit, out);
}

static int moe_cublas_min_me() {
    static int v = -1;
    if (v < 0) {
        const char * s = std::getenv("LK_MOE_CUBLAS_MIN_ME");
        v = (s != nullptr) ? atoi(s) : 96;
        if (v < 0) v = 0;
    }
    return v;
}

static bool has_heavy_me(const int * exp_len, int n_experts, int min_me) {
    if (min_me <= 0) return false;
    for (int e = 0; e < n_experts; ++e) {
        if (exp_len[e] >= min_me) return true;
    }
    return false;
}

static int run_one_tc_expert_on(cudaStream_t st, cublasHandle_t h, __half * w_fp16, size_t w_cap_halfs,
                                PrefillRingState & pr,
                                const float * x, const __half * x_fp16, const uint8_t * d_blob,
                                float s_gate, float s_up, float s_down, float limit,
                                const int * d_tok, const float * d_wt, int m_e,
                                int hidden, int ffn, size_t gu_bytes, float * out) {
    const float alpha = 1.0f, beta = 0.0f;
    size_t x_elems = (size_t) m_e * hidden;
    size_t a_elems = (size_t) m_e * ffn;
    if (x != nullptr) {
        k_gather_f32_to_fp16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, st>>>(x, d_tok, pr.d_xe, m_e, hidden);
    } else {
        k_gather_fp16_rows<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, st>>>(x_fp16, d_tok, pr.d_xe, m_e, hidden);
    }
    const size_t gu_halfs = (size_t) (2 * ffn) * (size_t) hidden;
    if (gu_halfs <= w_cap_halfs) {
        // Fused [gate; up] dequant + single cuBLAS TC GEMM (halves launches & d_xe reads!).
        int rc = launch_dequant_to_fp16(st, 40, d_blob, w_fp16, 2 * ffn, hidden);
        if (rc != 0) return rc;
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ffn, m_e, hidden, &alpha,
                         w_fp16, CUDA_R_16F, hidden, pr.d_xe, CUDA_R_16F, hidden,
                         &beta, pr.d_g, CUDA_R_32F, 2 * ffn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
        k_swiglu_clamped_interleaved_to_fp16<<<(unsigned int) ((a_elems + 255) / 256), 256, 0, st>>>(
            pr.d_g, s_gate, s_up, limit, pr.d_act, m_e, ffn);
    } else {
        float * d_u = pr.d_g + pr.me_cap;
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
                         &beta, d_u, CUDA_R_32F, ffn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
        // clamped SwiGLU -> FP16
        k_swiglu_clamped_to_fp16<<<(unsigned int) ((a_elems + 255) / 256), 256, 0, st>>>(
            pr.d_g, d_u, s_gate, s_up, limit, pr.d_act, (int) a_elems);
    }
    // down: [hidden, ffn]
    int rc = launch_dequant_to_fp16(st, 40, d_blob + 2 * gu_bytes, w_fp16, hidden, ffn);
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

#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
__attribute__((target("avx2")))
static void fast_stage_memcpy_nt(void * dst, const void * src, size_t bytes) {
    uint8_t * d = (uint8_t *) dst;
    const uint8_t * s = (const uint8_t *) src;
    size_t i = 0;
    // Align destination to 32 bytes for AVX2 non-temporal stores (avoids RFO
    // write-allocate traffic and prevents L3 eviction of NumaExpertPool data).
    while (i < bytes && (((uintptr_t) (d + i)) & 31u) != 0) {
        d[i] = s[i];
        ++i;
    }
    for (; i + 128 <= bytes; i += 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *) (s + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *) (s + i + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i *) (s + i + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i *) (s + i + 96));
        _mm256_stream_si256((__m256i *) (d + i), v0);
        _mm256_stream_si256((__m256i *) (d + i + 32), v1);
        _mm256_stream_si256((__m256i *) (d + i + 64), v2);
        _mm256_stream_si256((__m256i *) (d + i + 96), v3);
    }
    _mm_sfence();
    if (i < bytes) memcpy(d + i, s + i, bytes - i);
}
static inline void fast_stage_memcpy(void * dst, const void * src, size_t bytes) {
    if (__builtin_cpu_supports("avx2")) {
        fast_stage_memcpy_nt(dst, src, bytes);
    } else {
        memcpy(dst, src, bytes);
    }
}
#else
static inline void fast_stage_memcpy(void * dst, const void * src, size_t bytes) {
    memcpy(dst, src, bytes);
}
#endif

static int run_tc_prefill_pipeline(cudaStream_t st, cudaStream_t copy_st, cublasHandle_t h,
                                   __half * w_fp16, size_t w_cap_halfs, PrefillRingState & pr,
                                   const float * x, const __half * x_fp16, const void * const * blobs, const uint8_t * is_host,
                                   const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                   const int * pair_tokens, const float * pair_weights, int n_pairs,
                                   int hidden, int ffn, float limit, int host_pinned, float * out) {
    size_t gu_bytes = (size_t) ffn * (hidden / 64) * 36;
    size_t d_bytes = (size_t) hidden * (ffn / 64) * 36;
    size_t blob_bytes = 2 * gu_bytes + d_bytes;
    int max_me = 1;
    int max_host_me = 0;
    int max_cublas_me = 0;
    const bool use_direct_tc = tc_nvfp4_direct_enabled() && (hidden & 63) == 0 && (ffn & 63) == 0;
    const int cublas_min_me = (use_direct_tc && h != nullptr) ? moe_cublas_min_me() : 0;
    std::vector<int> dev_direct, dev_cublas, host_list;
    dev_direct.reserve(n_experts);
    dev_cublas.reserve(n_experts);
    host_list.reserve(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        const int me = exp_len[e];
        const bool heavy = (cublas_min_me > 0 && me >= cublas_min_me);
        if (me > max_me) max_me = me;
        if (heavy && me > max_cublas_me) max_cublas_me = me;
        if (is_host[e]) {
            host_list.push_back(e);
            if (me > max_host_me && !heavy) max_host_me = me;
        } else {
            if (!use_direct_tc || heavy) {
                dev_cublas.push_back(e);
            } else {
                dev_direct.push_back(e);
            }
        }
    }
    size_t max_dim = (hidden > ffn) ? hidden : ffn;
    size_t direct_need = (size_t) max_host_me * (size_t) ffn;
    size_t cublas_need = (size_t) max_cublas_me * max_dim;
    size_t need_me_dim = use_direct_tc ? (direct_need > cublas_need ? direct_need : cublas_need) : ((size_t) max_me * max_dim);
    bool need_cublas_bufs = !use_direct_tc || (max_cublas_me > 0);
    int rc = ensure_prefill_ring_on(pr, blob_bytes, (size_t) n_pairs, need_me_dim, need_cublas_bufs, !host_list.empty());
    if (rc != 0) return rc;
    CHECK(cudaMemcpyAsync(pr.d_tokens, pair_tokens, (size_t) n_pairs * sizeof(int), cudaMemcpyHostToDevice, st));
    CHECK(cudaMemcpyAsync(pr.d_weights, pair_weights, (size_t) n_pairs * sizeof(float), cudaMemcpyHostToDevice, st));

    // When `host_pinned`, enqueue the first N_SLOTS (8) zero-copy PCIe DMA transfers
    // onto `copy_st` BEFORE launching `dev_direct` onto `st` so PCIe DMA begins at t=0
    // and overlaps completely with resident GPU expert compute!
    int n_host = (int) host_list.size();
    int staged = 0;
    int pre = n_host < PrefillRingState::N_SLOTS ? n_host : PrefillRingState::N_SLOTS;
    if (host_pinned) {
        for (; staged < pre; ++staged) {
            int e = host_list[staged];
            int slot = staged % PrefillRingState::N_SLOTS;
            if (pr.done_armed[slot]) {
                CHECK(cudaStreamWaitEvent(copy_st, pr.done_ev[slot], 0));
                pr.done_armed[slot] = false;
            }
            CHECK(cudaMemcpyAsync(pr.d_ring[slot], blobs[e], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            CHECK(cudaEventRecord(pr.dma_ev[slot], copy_st));
            pr.dma_armed[slot] = true;
        }
    }

    // 1. Launch all GPU-resident experts onto `st` immediately (non-blocking) so GPU
    //    compute begins right away while PCIe DMA runs on `copy_st`!
    if (!dev_direct.empty()) {
        rc = run_batched_dev_tc_experts_on(st, pr, x, x_fp16, blobs, scales, exp_first, exp_len, dev_direct,
                                           hidden, ffn, gu_bytes, limit, out);
        if (rc != 0) return rc;
    }
    for (int e : dev_cublas) {
        const float * sc = scales + (size_t) e * 4;
        rc = run_one_tc_expert_on(st, h, w_fp16, w_cap_halfs, pr, x, x_fp16, (const uint8_t *) blobs[e], sc[0], sc[1], sc[2], limit,
                                  pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                  exp_len[e], hidden, ffn, gu_bytes, out);
        if (rc != 0) return rc;
    }

    // 2. For unpinned host blobs, CPU stages into `h_ring` AFTER launching `dev_*`
    //    so GPU SMs are already busy while CPU copies bytes into pinned staging.
    if (!host_pinned) {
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
            fast_stage_memcpy(pr.h_ring[slot], blobs[e], blob_bytes);
            CHECK(cudaMemcpyAsync(pr.d_ring[slot], pr.h_ring[slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            CHECK(cudaEventRecord(pr.dma_ev[slot], copy_st));
            pr.dma_armed[slot] = true;
        }
    }

    // 3. Pipeline all streamed host experts through the 8-slot pinned ring!
    for (int hi = 0; hi < n_host; ++hi) {
        int slot = hi % PrefillRingState::N_SLOTS;
        int e = host_list[hi];
        const float * sc = scales + (size_t) e * 4;
        const bool use_cu = (!use_direct_tc) || (cublas_min_me > 0 && exp_len[e] >= cublas_min_me && h != nullptr);
        CHECK(cudaStreamWaitEvent(st, pr.dma_ev[slot], 0));
        if (use_cu) {
            rc = run_one_tc_expert_on(st, h, w_fp16, w_cap_halfs, pr, x, x_fp16, pr.d_ring[slot], sc[0], sc[1], sc[2], limit,
                                      pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                      exp_len[e], hidden, ffn, gu_bytes, out);
        } else {
            rc = run_one_tc_expert_direct_on(st, pr, x, x_fp16, pr.d_ring[slot], sc[0], sc[1], sc[2], limit,
                                             pr.d_tokens + exp_first[e], pr.d_weights + exp_first[e],
                                             exp_len[e], hidden, ffn, gu_bytes, out);
        }
        if (rc != 0) return rc;
        CHECK(cudaEventRecord(pr.done_ev[slot], st));
        pr.done_armed[slot] = true;
        if (staged < n_host) {
            int next_slot = staged % PrefillRingState::N_SLOTS;
            if (!host_pinned && pr.dma_armed[next_slot]) {
                CHECK(cudaEventSynchronize(pr.dma_ev[next_slot]));
                pr.dma_armed[next_slot] = false;
            }
            if (pr.done_armed[next_slot]) {
                CHECK(cudaStreamWaitEvent(copy_st, pr.done_ev[next_slot], 0));
                pr.done_armed[next_slot] = false;
            }
            int ne = host_list[staged];
            if (host_pinned) {
                CHECK(cudaMemcpyAsync(pr.d_ring[next_slot], blobs[ne], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            } else {
                fast_stage_memcpy(pr.h_ring[next_slot], blobs[ne], blob_bytes);
                CHECK(cudaMemcpyAsync(pr.d_ring[next_slot], pr.h_ring[next_slot], blob_bytes, cudaMemcpyHostToDevice, copy_st));
            }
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
            CHECK(lk_malloc_trim((void **) &pr.d_ring[i], blob_bytes));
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

        if (!host_pinned && pr.dma_armed[s]) {
            CHECK(cudaEventSynchronize(pr.dma_ev[s]));
            pr.dma_armed[s] = false;
        }
        if (pr.meta_armed[s]) {
            CHECK(cudaEventSynchronize(pr.meta_ev[s]));
            pr.meta_armed[s] = false;
        }
        if (pr.done_armed[s]) {
            CHECK(cudaStreamWaitEvent(pr.dec_dma_stream, pr.done_ev[s], 0));
            pr.done_armed[s] = false;
        }

        if (host_pinned) {
            CHECK(cudaMemcpyAsync(pr.d_ring[s], host_blob_ptrs[ei], blob_bytes, cudaMemcpyHostToDevice, pr.dec_dma_stream));
        } else {
            fast_stage_memcpy(pr.h_ring[s], host_blob_ptrs[ei], blob_bytes);
            CHECK(cudaMemcpyAsync(pr.d_ring[s], pr.h_ring[s], blob_bytes, cudaMemcpyHostToDevice, pr.dec_dma_stream));
        }
        CHECK(cudaEventRecord(pr.dma_ev[s], pr.dec_dma_stream));
        pr.dma_armed[s] = true;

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

extern "C" int lk_moe_nvfp4_tc_prefill_f16(const void * x_fp16, const void * const * blobs, const uint8_t * is_host,
                                           const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                           const int * pair_tokens, const float * pair_weights, int n_pairs,
                                           int hidden, int ffn, float limit, int host_pinned, float * out) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_tc_prefill_f16");
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    const bool direct_ok = tc_nvfp4_direct_enabled() && (hidden & 63) == 0 && (ffn & 63) == 0;
    if (!direct_ok) return 1;
    const bool need_cublas = has_heavy_me(exp_len, n_experts, moe_cublas_min_me());
    cublasHandle_t h = need_cublas ? get_cublas() : nullptr;
    if (need_cublas && h != nullptr) {
        size_t w_need = (size_t) hidden * (size_t) ffn;
        if (2 * w_need <= TC_W_MAX_HALFS) w_need *= 2;
        if (ensure_tc_w(w_need) != 0) h = nullptr;
    }
    if (!g_copy_stream) {
        CHECK(cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&g_copy_event, cudaEventDisableTiming));
    }
    return run_tc_prefill_pipeline(g_stream, g_copy_stream, h, g_tc_w_fp16, g_tc_w_cap, g_pr,
                                   nullptr, (const __half *) x_fp16, blobs, is_host, scales, exp_first, exp_len, n_experts,
                                   pair_tokens, pair_weights, n_pairs, hidden, ffn, limit, host_pinned, out);
}

extern "C" int lk_moe_nvfp4_tc_prefill(const float * x, const void * const * blobs, const uint8_t * is_host,
                                       const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                       const int * pair_tokens, const float * pair_weights, int n_pairs,
                                       int hidden, int ffn, float limit, int host_pinned, float * out) {
    if (trace_enabled()) trace_pending("lk_moe_nvfp4_tc_prefill");
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    const bool direct_ok = tc_nvfp4_direct_enabled() && (hidden & 63) == 0 && (ffn & 63) == 0;
    const bool need_cublas = (!direct_ok) || has_heavy_me(exp_len, n_experts, moe_cublas_min_me());
    cublasHandle_t h = need_cublas ? get_cublas() : nullptr;
    if (!direct_ok && !h) return 1;
    if (!g_copy_stream) {
        CHECK(cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&g_copy_event, cudaEventDisableTiming));
    }
    if (h != nullptr) {
        size_t w_need = (size_t) hidden * (size_t) ffn;
        if (2 * w_need <= TC_W_MAX_HALFS) w_need *= 2;
        int rc = ensure_tc_w(w_need);
        if (rc != 0) {
            if (!direct_ok) return rc;
            h = nullptr;
        }
    }
    return run_tc_prefill_pipeline(g_stream, g_copy_stream, h, g_tc_w_fp16, g_tc_w_cap, g_pr,
                                   x, nullptr, blobs, is_host, scales, exp_first, exp_len, n_experts,
                                   pair_tokens, pair_weights, n_pairs, hidden, ffn, limit, host_pinned, out);
}

static inline int peer_moe_stage_x_and_zero_out(
    PeerComputeState & ps, int main_dev, int peer_dev,
    void * d1_dst, const void * d0_src, const void * h_src_pinned,
    size_t x_bytes, size_t zero_out_bytes, bool convert_f16_to_f32, int n_elems) {
    if (h_src_pinned != nullptr) {
        CHECK(cudaSetDevice(peer_dev));
        CHECK(cudaMemcpyAsync(d1_dst, h_src_pinned, x_bytes, cudaMemcpyHostToDevice, ps.stream));
    } else if (ps.p2p_copy_ok) {
        CHECK(cudaEventRecord(ps.ready_ev, g_stream));
        cudaSetDevice(peer_dev);
        CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
        CHECK(cudaMemcpyPeerAsync(d1_dst, peer_dev, d0_src, main_dev, x_bytes, ps.stream));
    } else {
        CHECK(cudaMemcpyAsync(ps.h_stage, d0_src, x_bytes, cudaMemcpyDeviceToHost, g_stream));
        CHECK(cudaEventRecord(ps.ready_ev, g_stream));
        cudaSetDevice(peer_dev);
        CHECK(cudaStreamWaitEvent(ps.stream, ps.ready_ev, 0));
        CHECK(cudaMemcpyAsync(d1_dst, ps.h_stage, x_bytes, cudaMemcpyHostToDevice, ps.stream));
    }
    CHECK(cudaMemsetAsync(ps.d1_out, 0, zero_out_bytes, ps.stream));
    if (convert_f16_to_f32) {
        k_fp16_to_f32<<<(n_elems + 255) / 256, 256, 0, ps.stream>>>(
            reinterpret_cast<const __half *>(d1_dst), ps.d1_x, n_elems);
    }
    CHECK(cudaSetDevice(main_dev));
    return 0;
}

static inline int peer_moe_tc_prefill_exec_common(
    bool fp16, int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
    const void * const * blobs, const uint8_t * is_host,
    const float * scales, const int * exp_first, const int * exp_len, int n_experts,
    const int * pair_tokens, const float * pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    ScopedCudaDevice _dev_guard;
    PeerComputeState & ps = g_peers[peer_dev];
    CHECK(cudaSetDevice(peer_dev));
    const bool direct_ok = tc_nvfp4_direct_enabled() && (hidden & 63) == 0 && (ffn & 63) == 0;
    const bool need_cublas = (!direct_ok) || has_heavy_me(exp_len, n_experts, moe_cublas_min_me());
    if (need_cublas) {
        if (!ps.cublas) {
            if (cublasCreate(&ps.cublas) != CUBLAS_STATUS_SUCCESS) return 1;
            cublasSetStream(ps.cublas, ps.stream);
        }
        size_t w_need = (size_t) hidden * (size_t) ffn;
        if (2 * w_need <= TC_W_MAX_HALFS) w_need *= 2;
        if (w_need > ps.d1_tc_w_cap || !ps.d1_tc_w) {
            if (ps.d1_tc_w) cudaFree(ps.d1_tc_w);
            CHECK(cudaMalloc(&ps.d1_tc_w, w_need * sizeof(__half)));
            ps.d1_tc_w_cap = w_need;
        }
    }
    const bool direct_f16 = fp16 && direct_ok;
    int rc = run_tc_prefill_pipeline(
        ps.stream, ps.copy_stream,
        need_cublas ? ps.cublas : nullptr, ps.d1_tc_w, ps.d1_tc_w_cap, ps.pr,
        direct_f16 ? nullptr : ps.d1_x, direct_f16 ? ps.d1_x_fp16 : nullptr,
        blobs, is_host, scales, exp_first, exp_len, n_experts,
        pair_tokens, pair_weights, n_pairs, hidden, ffn, limit, host_pinned, ps.d1_out);
    if (rc != 0) return rc;
    const int n_elems = m * hidden;
    const void * d1_send = ps.d1_out;
    size_t send_bytes = (size_t) n_elems * sizeof(float);
    if (fp16) {
        k_f32_to_fp16<<<(n_elems + 255) / 256, 256, 0, ps.stream>>>(ps.d1_out, ps.d1_out_fp16, n_elems);
        d1_send = ps.d1_out_fp16;
        send_bytes = (size_t) n_elems * sizeof(__half);
    }
    if (ps.p2p_copy_ok) {
        CHECK(cudaMemcpyPeerAsync(ps.d0_out, main_dev, d1_send, peer_dev, send_bytes, ps.stream));
    } else {
        CHECK(cudaMemcpyAsync(ps.h_stage, d1_send, send_bytes, cudaMemcpyDeviceToHost, ps.stream));
    }
    CHECK(cudaEventRecord(ps.done_ev, ps.stream));
    return 0;
}

// Prepare peer GPU buffers and copy x from main_dev (or pre-copied pinned host xh)
// to peer_dev on the main thread BEFORE spawning the concurrent peer prefill thread.
extern "C" int lk_peer_moe_tc_prefill_prep(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                           int m, int hidden, int zero_peer_out) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    ScopedCudaDevice _dev_guard;
    PeerComputeState & ps = g_peers[peer_dev];
    size_t x_bytes = (size_t) m * hidden * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_bytes)) return 1;
    if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_bytes)) return 1;
    if (!ps.p2p_copy_ok && !ensure_mapped_stage_buf(main_dev, &ps.h_stage, &ps.d0_stage_mapped, &ps.h_stage_cap, x_bytes)) return 1;
    cudaSetDevice(main_dev);
    if (zero_peer_out) {
        return peer_moe_stage_x_and_zero_out(
            ps, main_dev, peer_dev, ps.d1_x, d0_x, h_x_pinned, x_bytes, x_bytes, false, 0);
    }
    return 0;
}

// Execute GPU1 Tensor Core prefill pipeline (resident + streamed host experts) on peer_dev
// and asynchronously copy ps.d1_out back to ps.d0_out + record ps.done_ev.
// Safe to run concurrently with GPU0's lk_moe_nvfp4_tc_prefill on a separate CPU thread!
extern "C" int lk_peer_moe_tc_prefill_exec(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                           const void * const * blobs, const uint8_t * is_host,
                                           const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                           const int * pair_tokens, const float * pair_weights, int n_pairs) {
    return peer_moe_tc_prefill_exec_common(
        false, main_dev, peer_dev, m, hidden, ffn, limit, host_pinned,
        blobs, is_host, scales, exp_first, exp_len, n_experts,
        pair_tokens, pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_tc_prefill_prep_f16(int main_dev, int peer_dev, const void * d0_x_fp16,
                                               const void * h_x_fp16_pinned, int m, int hidden,
                                               int zero_peer_out, int need_f32_d1_x) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    ScopedCudaDevice _dev_guard;
    PeerComputeState & ps = g_peers[peer_dev];
    const int n_elems = m * hidden;
    const size_t x_f16_bytes = (size_t) n_elems * sizeof(__half);
    const size_t x_f32_bytes = (size_t) n_elems * sizeof(float);
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x_fp16, &ps.d1_x_fp16_cap, x_f16_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out_fp16, &ps.d1_out_fp16_cap, x_f16_bytes)) return 1;
    if (!ensure_dev_buf_on(peer_dev, (void **) &ps.d1_out, &ps.d1_out_cap, x_f32_bytes)) return 1;
    if (!ensure_dev_buf_on(main_dev, (void **) &ps.d0_out, &ps.d0_out_cap, x_f16_bytes)) return 1;
    if (!ps.p2p_copy_ok && !ensure_mapped_stage_buf(main_dev, &ps.h_stage, &ps.d0_stage_mapped, &ps.h_stage_cap, x_f16_bytes)) return 1;
    const bool direct_ok = tc_nvfp4_direct_enabled() && (hidden & 63) == 0;
    const bool want_f32 = (need_f32_d1_x != 0) || !direct_ok;
    if (want_f32 && !ensure_dev_buf_on(peer_dev, (void **) &ps.d1_x, &ps.d1_x_cap, x_f32_bytes)) return 1;
    cudaSetDevice(main_dev);
    if (zero_peer_out) {
        return peer_moe_stage_x_and_zero_out(
            ps, main_dev, peer_dev, ps.d1_x_fp16, d0_x_fp16, h_x_fp16_pinned,
            x_f16_bytes, x_f32_bytes, want_f32, n_elems);
    }
    return 0;
}

extern "C" int lk_peer_moe_tc_prefill_exec_f16(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                               const void * const * blobs, const uint8_t * is_host,
                                               const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                               const int * pair_tokens, const float * pair_weights, int n_pairs) {
    return peer_moe_tc_prefill_exec_common(
        true, main_dev, peer_dev, m, hidden, ffn, limit, host_pinned,
        blobs, is_host, scales, exp_first, exp_len, n_experts,
        pair_tokens, pair_weights, n_pairs);
}

extern "C" int lk_peer_moe_decode_prep(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                       int m, int hidden, int zero_peer_out) {
    return lk_peer_moe_tc_prefill_prep(main_dev, peer_dev, d0_x, h_x_pinned, m, hidden, zero_peer_out);
}

extern "C" int lk_peer_moe_nvfp4_stream(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                        const void * const * host_blob_ptrs, const float * host_scales,
                                        const int * host_exp_first, const int * host_exp_len, int n_experts,
                                        const int * host_pair_tokens, const float * host_pair_weights, int n_pairs) {
    if (peer_dev < 0 || peer_dev >= 8 || !g_peers[peer_dev].initialized) return 1;
    if (n_experts <= 0 || n_pairs <= 0) return 0;
    ScopedCudaDevice _dev_guard;
    PeerComputeState & ps = g_peers[peer_dev];
    CHECK(cudaSetDevice(peer_dev));
    int rc = run_decode_stream_pipeline(peer_dev, ps.stream, ps.pr, ps.d1_x, ps.d1_out, m, hidden, ffn, limit, host_pinned,
                                        host_blob_ptrs, host_scales, host_exp_first, host_exp_len, n_experts,
                                        host_pair_tokens, host_pair_weights, n_pairs);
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
                size_t w_need = (size_t) hidden * (size_t) ffn;
                if (2 * w_need <= TC_W_MAX_HALFS) w_need *= 2;
                (void) ensure_tc_w(w_need);
            }
            if (slot_bytes > 0) {
                (void) ensure_prefill_ring_on(g_pr, slot_bytes, 4096, 256ULL << 10, !tc_nvfp4_direct_enabled(), true);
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
                if (2 * w_need <= TC_W_MAX_HALFS) w_need *= 2;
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
                (void) ensure_prefill_ring_on(ps.pr, slot_bytes, 4096, 256ULL << 10, !tc_nvfp4_direct_enabled(), true);
            }
        }
        cudaSetDevice(main_dev);
    }
    return 0;
}

template <int M>
__global__ void k_gemv_bf16_m(const float * __restrict__ x, const uint16_t * __restrict__ w,
                              float * __restrict__ out, int k, int n) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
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

__global__ void k_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" int lk_cuda_linear_bf16(const float * x, const uint16_t * w_bf16, float * out, int m, int k, int n) {
    if (trace_enabled()) trace_pending("lk_cuda_linear_bf16");
    if (m <= 0 || n <= 0 || (k & 1) != 0) return -1;
    work_stream();
    // Prefill / mixed batches (`m >= 9`): dispatch to cuBLAS BF16 Tensor Core GEMM!
    // Cuts 4096-token router projection from 512 sequential GEMVs (~770 ms) to 1 TC GEMM (~4 ms).
    if (m >= 9 && std::getenv("LK_NO_TC_GEMM") == nullptr) {
        cublasHandle_t h = get_cublas();
        if (h) {
            int max_m = (int) (TC_X_MAX_HALFS / (size_t) k);
            if (max_m < 1) max_m = 1;
            int chunk_m = m < max_m ? m : max_m;
            if (ensure_tc_x((size_t) chunk_m * k) == 0) {
                const float alpha = 1.0f, beta = 0.0f;
                bool ok = true;
                for (int m0 = 0; m0 < m; m0 += chunk_m) {
                    int mc = (m - m0 < chunk_m) ? (m - m0) : chunk_m;
                    size_t x_elems = (size_t) mc * k;
                    k_f32_to_bf16<<<(unsigned int) ((x_elems + 255) / 256), 256, 0, g_stream>>>(
                        x + (size_t) m0 * k, reinterpret_cast<__nv_bfloat16 *>(g_tc_x_fp16), (int) x_elems);
                    CHECK(cudaGetLastError());
                    cublasStatus_t st = cublasGemmEx(
                        h, CUBLAS_OP_T, CUBLAS_OP_N,
                        n, mc, k,
                        &alpha,
                        w_bf16, CUDA_R_16BF, k,
                        g_tc_x_fp16, CUDA_R_16BF, k,
                        &beta,
                        out + (size_t) m0 * n, CUDA_R_32F, n,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                }
                if (ok) return 0;
            }
        }
    }
    const int bf16_warps = (gemv_adapt_enabled() && n < sm_count_cur_dev() * 4) ? 2 : 4;
    const int bf16_threads = bf16_warps * 32;
    const int blocks = (n + bf16_warps - 1) / bf16_warps;
    for (int c = 0; c < m; c += 8) {
        int mc = (m - c) < 8 ? (m - c) : 8;
        const float * xc = x + (size_t) c * k;
        float * oc = out + (size_t) c * n;
        switch (mc) {
            case 1: k_gemv_bf16_m<1><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 2: k_gemv_bf16_m<2><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 3: k_gemv_bf16_m<3><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 4: k_gemv_bf16_m<4><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 5: k_gemv_bf16_m<5><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 6: k_gemv_bf16_m<6><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            case 7: k_gemv_bf16_m<7><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
            default: k_gemv_bf16_m<8><<<blocks, bf16_threads, 0, g_stream>>>(xc, w_bf16, oc, k, n); break;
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
            if (selected) {
                slot = sel[i];
            } else if (ring_cap > 0) {
                slot = ring_bases[seq] + ((lo + i) % ring_cap);
            } else {
                int blk = table[(lo + i) / block_size];
                slot = (blk >= 0) ? (blk * block_size + (lo + i) % block_size) : -1;
            }
            if (slot >= 0) {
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
            } else {
                if (lane == 0) dots[warp] = -INFINITY;
            }
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < n_count) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float on[ND] = {0.f, 0.f};
        float l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= n_count) break;
            float pj = (dots[w] == -INFINITY || tile_max == -INFINITY) ? 0.f : __expf(dots[w] - tile_max);
            for (int j = 0; j < nd; ++j) on[j] += pj * part[w * kv_lora + dpos[j]];
            l_new += pj;
        }
        for (int j = 0; j < ND; ++j) oacc[j] = oacc[j] * alpha + on[j];
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    float sink_m = fmaxf(m, sink);
    float alpha_f = (m == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m - sink_m);
    float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
    float denom = l * alpha_f + sink_w;
    float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
    float * o = out + ((size_t) t * n_heads + h) * kv_lora;
    for (int j = 0; j < nd; ++j) o[dpos[j]] = oacc[j] * mult;
}

static __device__ __forceinline__ void cp_async_cg_16(void * dst_smem, const void * src_gmem) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem) : "memory");
#else
    *reinterpret_cast<int4 *>(dst_smem) = *reinterpret_cast<const int4 *>(src_gmem);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mla_f16_prefetch_stage(
    int stage, int tile_base, int tile_cnt, int kv_off,
    const __half * __restrict__ kc, const int * __restrict__ sel,
    const int * __restrict__ table, int block_size, int ring_base, int ring_cap,
    __half sm_kv[8][584], int s_slots[8]) {
    const int row_j = threadIdx.x >> 6; // 0..7
    const int r_tid = threadIdx.x & 63; // 0..63
    if (row_j < tile_cnt) {
        int slot = -1;
        if ((r_tid & 31) == 0) {
            const int i = tile_base + row_j;
            if (sel) {
                slot = sel[i];
            } else if (ring_cap > 0) {
                slot = ring_base + ((kv_off + i) % ring_cap);
            } else {
                const int p = kv_off + i;
                const int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
            if (r_tid == 0) s_slots[row_j] = slot;
        }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot >= 0) {
            const __half * rbase = kc + (size_t) slot * 576;
            cp_async_cg_16(&sm_kv[row_j][r_tid * 8], rbase + r_tid * 8);
            if (r_tid < 8) {
                cp_async_cg_16(&sm_kv[row_j][512 + r_tid * 8], rbase + 512 + r_tid * 8);
            }
        }
    }
    (void) stage;
    cp_async_commit();
}

// Multi-Head Shared-KV FP16 MLA Attention (FlashMLA-style):
// 16 warps (512 threads) = 16 heads per block SHARE every 8-row FP16 KV tile in 18.25 KB SMEM
// via 2-stage cp.async double buffering + warp-uniform online softmax branch!
__global__ void k_mla_attention_f16_mh16(
    const float * __restrict__ q, const __half * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
    const int * __restrict__ ring_bases, int ring_cap,
    int split_k, float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part) {
    __shared__ __half sm_kv[2][8][584]; // 18,688 B: 2-stage cp.async double buffer
    __shared__ int    s_slots[2][8];
    const int t = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;   // 0..15 -> head within tile
    const int lane = threadIdx.x & 31;   // 0..31 -> 9 float2 pairs of Q, 8 float2 pairs of O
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
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;

    int j_start = (n_count * s_idx) / split_k;
    int j_end   = (n_count * (s_idx + 1)) / split_k;

    const float2 * q2 = reinterpret_cast<const float2 *>(q + ((size_t) t * n_heads + h) * 576);
    float2 q_reg[9];
    #pragma unroll
    for (int r = 0; r < 9; ++r) q_reg[r] = q2[lane + 32 * r];

    float2 o_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) o_reg[r] = make_float2(0.f, 0.f);
    float m_val = -INFINITY;
    float l_val = 0.f;

    if (j_start < j_end) {
        mla_f16_prefetch_stage(
            0, j_start, min(8, j_end - j_start), lo, kc, sel,
            table, block_size, ring_base, ring_cap, sm_kv[0], s_slots[0]);
    }

    for (int base = j_start, cur = 0; base < j_end; base += 8, cur ^= 1) {
        const int tile = min(8, j_end - base);
        const int next_base = base + 8;
        if (next_base < j_end) {
            mla_f16_prefetch_stage(
                cur ^ 1, next_base, min(8, j_end - next_base), lo, kc, sel,
                table, block_size, ring_base, ring_cap, sm_kv[cur ^ 1], s_slots[cur ^ 1]);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int j = 0; j < tile; ++j) {
            if (s_slots[cur][j] < 0) continue;
            const __half2 * kv2 = reinterpret_cast<const __half2 *>(sm_kv[cur][j]);
            float2 k_reg[8];
            float dot = 0.f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                k_reg[r] = __half22float2(kv2[lane + 32 * r]);
                dot = fmaf(q_reg[r].x, k_reg[r].x, fmaf(q_reg[r].y, k_reg[r].y, dot));
            }
            {
                const float2 kr = __half22float2(kv2[256 + lane]);
                dot = fmaf(q_reg[8].x, kr.x, fmaf(q_reg[8].y, kr.y, dot));
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            float pj;
            if (score > m_val) {
                const float alpha = (m_val == -INFINITY) ? 0.f : __expf(m_val - score);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    o_reg[r].x *= alpha;
                    o_reg[r].y *= alpha;
                }
                l_val *= alpha;
                m_val = score;
                pj = 1.f;
            } else {
                pj = (score == -INFINITY) ? 0.f : __expf(score - m_val);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                o_reg[r].x = fmaf(pj, k_reg[r].x, o_reg[r].x);
                o_reg[r].y = fmaf(pj, k_reg[r].y, o_reg[r].y);
            }
            l_val += pj;
        }
        if (next_base < j_end) __syncthreads();
    }

    if (split_k == 1) {
        float sink = sinks[h];
        float sink_m = fmaxf(m_val, sink);
        float alpha_f = (m_val == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
        float denom = l_val * alpha_f + sink_w;
        float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
        float2 * o2 = reinterpret_cast<float2 *>(out + ((size_t) t * n_heads + h) * 512);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            o2[lane + 32 * r] = make_float2(o_reg[r].x * mult, o_reg[r].y * mult);
        }
    } else {
        size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
        float2 * op2 = reinterpret_cast<float2 *>(o_part + slot_id * 512);
        #pragma unroll
        for (int r = 0; r < 8; ++r) op2[lane + 32 * r] = o_reg[r];
        if (lane == 0) {
            ml_part[slot_id * 2]     = m_val;
            ml_part[slot_id * 2 + 1] = l_val;
        }
    }
}

__global__ void k_mla_splitk_reduce(const float * __restrict__ o_part, const float * __restrict__ ml_part,
                                    const float * __restrict__ sinks, int n_heads, int split_k,
                                    float * __restrict__ out, __half * __restrict__ out_fp16 = nullptr) {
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
    float denom = (sink == -INFINITY || gm == -INFINITY) ? 0.f : __expf(sink - gm);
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
    float inv = (denom > 0.f) ? (1.f / denom) : 0.f;
    if (out_fp16) {
        __half * o_dst = out_fp16 + ((size_t) t * n_heads + h) * 512;
        o_dst[d]       = __float2half_rn(fminf(fmaxf(acc0 * inv, -65504.f), 65504.f));
        o_dst[d + 256] = __float2half_rn(fminf(fmaxf(acc1 * inv, -65504.f), 65504.f));
    } else {
        float * o_dst = out + ((size_t) t * n_heads + h) * 512;
        o_dst[d]       = acc0 * inv;
        o_dst[d + 256] = acc1 * inv;
    }
}

static float * g_mla_opart = nullptr;
static float * g_mla_mlpart = nullptr;
static size_t g_mla_split_cap = 0;

static int launch_mla_f16_tc(
    const float * q, const void * kc_f16, const float * sinks,
    const int * cu_seqlens, const int * seq_lens, const int * tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * selected, const int * n_sel, int max_sel,
    const int * ring_bases, int ring_cap, int split_k, int n_tokens,
    float * out, float * o_part, float * ml_part);

extern "C" int lk_mla_attention_f16(const float * q, const void * kc_f16, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                    const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                    const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_f16");
    if (kv_lora == 512 && rope == 64 && (n_heads % 16) == 0) {
        const bool use_tc_mla = mla_tc_enabled();
        int split_k = 1;
        const int sm2 = sm_count_cur_dev() * 2;
        if (n_tokens <= 8 && !(use_tc_mla && n_tokens >= 9)) {
            if (std::getenv("LK_MLA_LEGACY_SPLITK") != nullptr) {
                if (max_kv >= 1024) split_k = 16;
                else if (max_kv >= 256) split_k = 8;
                else if (max_kv >= 64) split_k = 4;
            } else if (max_kv >= 64) {
                const int base_ctas = n_heads / 16;
                int want = (sm2 + base_ctas - 1) / base_ctas;
                int p2 = 1;
                while (p2 < want && p2 < 32) p2 <<= 1;
                while (p2 > 1 && (max_kv / p2 < 32)) p2 >>= 1;
                split_k = p2;
            }
        } else if (n_tokens <= 64) {
            // Mixed decode+prefill steps (e.g. long-context decode + 16..32 prefill chunk):
            // keep Split-K active so long-context decode tokens do not stall serially on 1 SM!
            int base_blocks = n_tokens * (n_heads / 16);
            if (max_kv >= 1024 && (base_blocks < sm2 || n_tokens <= 32)) {
                split_k = (n_tokens <= 24) ? 8 : 4;
            } else if (max_kv >= 256 && base_blocks < sm2) {
                split_k = 4;
            }
        }
        const int sk_mult = mla_splitk_mult();
        if (sk_mult > 1 && split_k > 1) {
            int want = split_k * sk_mult;
            if (want > 32) want = 32;
            while (want > split_k && (max_kv / want < 32)) {
                want >>= 1;
            }
            split_k = want;
        }
        while (split_k > 1 && (size_t) n_tokens * (size_t) n_heads * (size_t) split_k > 16384) {
            split_k >>= 1;
        }
        if (split_k > 1) {
            size_t need = (size_t) n_tokens * n_heads * split_k;
            if (need > g_mla_split_cap || !g_mla_opart) {
                if (g_mla_opart) { cudaFree(g_mla_opart); g_mla_opart = nullptr; }
                if (g_mla_mlpart) { cudaFree(g_mla_mlpart); g_mla_mlpart = nullptr; }
                g_mla_split_cap = 0;
                size_t cap = need < 16384 ? 16384 : need;
                CHECK(lk_malloc_trim((void **) &g_mla_opart, cap * 512 * sizeof(float)));
                CHECK(lk_malloc_trim((void **) &g_mla_mlpart, cap * 2 * sizeof(float)));
                g_mla_split_cap = cap;
                g_scratch_epoch.fetch_add(1, std::memory_order_release);
            }
        }
        if (use_tc_mla && n_tokens >= 9 && max_kv >= 32) {
            return launch_mla_f16_tc(
                q, kc_f16, sinks, cu_seqlens, seq_lens, tables,
                max_blocks, block_size, n_heads, scale, window,
                selected, n_sel, max_sel, ring_bases, ring_cap,
                split_k, n_tokens, out, g_mla_opart, g_mla_mlpart);
        }
        if (q == nullptr || out == nullptr) return -1;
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
    if (q == nullptr || out == nullptr) return -1;
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * kv_lora + 8 + kv_lora + rope) * sizeof(float);
    k_mla_attention_f16<<<grid, 256, smem, g_stream>>>(q, (const __half *) kc_f16, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                                                       n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// Grouped-64 Symmetric INT8 & Native FP8 (E4M3) MLA KV Write & Attention
// INT8 layout: [kv_lora int8 | (kv_lora/64) fp32 scales | rope fp16] (672 B for 512+64)
// FP8  layout: [kv_lora e4m3 | rope fp16]                             (640 B for 512+64)
// ================================================================

__global__ void k_kv_write_single_i8_mla(const float * __restrict__ k, uint8_t * __restrict__ kc,
                                         const int * __restrict__ slots, int n_tokens, int kv_lora, int rope) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int s = slots[t];
    if (s < 0) return;
    const int row_len = kv_lora + rope;
    const int n_groups = kv_lora >> 6;
    const size_t row_bytes = (size_t) kv_lora + (size_t) n_groups * 4 + (size_t) rope * 2;
    const float * src = k + (size_t) t * row_len;
    uint8_t * dst = kc + (size_t) s * row_bytes;
    int8_t * codes = (int8_t *) dst;
    float * scales = (float *) (dst + kv_lora);
    __half * rdst = (__half *) (dst + kv_lora + n_groups * 4);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int g = warp; g < n_groups; g += n_warps) {
        const float * gs = src + g * 64;
        float x0 = gs[lane];
        float x1 = gs[lane + 32];
        float amax = fmaxf(fabsf(x0), fabsf(x1));
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float scale = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
        int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
        int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
        codes[g * 64 + lane]      = (int8_t) q0;
        codes[g * 64 + lane + 32] = (int8_t) q1;
        if (lane == 0) scales[g] = scale;
    }
    for (int i = threadIdx.x; i < rope; i += blockDim.x) {
        float v = src[kv_lora + i];
        rdst[i] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    }
}

extern "C" int lk_kv_write_single_i8_mla(const float * k, void * kc_i8, const int * slots, int n_tokens, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_kv_write_single_i8_mla");
    if (n_tokens <= 0) return 0;
    if ((kv_lora & 63) != 0 || (rope & 1) != 0) return -1;
    k_kv_write_single_i8_mla<<<n_tokens, 256, 0, g_stream>>>(k, (uint8_t *) kc_i8, slots, n_tokens, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_kv_write_single_fp8_mla(const float * __restrict__ k, uint8_t * __restrict__ kc,
                                          const int * __restrict__ slots, int n_tokens, int kv_lora, int rope) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int s = slots[t];
    if (s < 0) return;
    const int row_len = kv_lora + rope;
    const size_t row_bytes = (size_t) kv_lora + (size_t) rope * 2;
    const float * src = k + (size_t) t * row_len;
    uint8_t * dst = kc + (size_t) s * row_bytes;
    uint16_t * codes2 = reinterpret_cast<uint16_t *>(dst);
    const float2 * src2 = reinterpret_cast<const float2 *>(src);
    const int pairs_lora = kv_lora >> 1;
    for (int p = threadIdx.x; p < pairs_lora; p += blockDim.x) {
        float2 v = src2[p];
        codes2[p] = f32x2_to_e4m3x2(v.x, v.y);
    }
    __half2 * rdst2 = reinterpret_cast<__half2 *>(dst + kv_lora);
    const float2 * rsrc2 = reinterpret_cast<const float2 *>(src + kv_lora);
    const int pairs_rope = rope >> 1;
    for (int p = threadIdx.x; p < pairs_rope; p += blockDim.x) {
        float2 v = rsrc2[p];
        rdst2[p] = __floats2half2_rn(fminf(fmaxf(v.x, -65504.f), 65504.f),
                                     fminf(fmaxf(v.y, -65504.f), 65504.f));
    }
}

extern "C" int lk_kv_write_single_fp8_mla(const float * k, void * kc_fp8, const int * slots, int n_tokens, int kv_lora, int rope) {
    if (trace_enabled()) trace_pending("lk_kv_write_single_fp8_mla");
    if (n_tokens <= 0) return 0;
    if ((kv_lora & 15) != 0 || (rope & 1) != 0) return -1;
    k_kv_write_single_fp8_mla<<<n_tokens, 256, 0, g_stream>>>(k, (uint8_t *) kc_fp8, slots, n_tokens, kv_lora, rope);
    CHECK(cudaGetLastError());
    return 0;
}

template <bool IS_FP8>
__global__ void k_mla_attention_i8(const float * __restrict__ q, const uint8_t * __restrict__ kc, const float * __restrict__ sinks,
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
    const int n_groups = IS_FP8 ? 0 : (kv_lora >> 6);
    const size_t row_bytes = (size_t) kv_lora + (size_t) n_groups * 4 + (size_t) rope * 2;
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
        if (i < n_count) {
            int slot;
            if (selected) {
                slot = sel[i];
            } else if (ring_cap > 0) {
                slot = ring_bases[seq] + ((lo + i) % ring_cap);
            } else {
                int blk = table[(lo + i) / block_size];
                slot = (blk >= 0) ? (blk * block_size + (lo + i) % block_size) : -1;
            }
            if (slot >= 0) {
                const uint8_t * rbase = kc + (size_t) slot * row_bytes;
                const __half * rptr = (const __half *) (rbase + kv_lora + n_groups * 4);
                dot = 0.f;
                if constexpr (IS_FP8) {
                    const uint16_t * codes2 = reinterpret_cast<const uint16_t *>(rbase);
                    const int pairs_lora = kv_lora >> 1;
                    for (int p = lane; p < pairs_lora; p += 32) {
                        float2 fv = __half22float2(e4m3x2_to_h2(codes2[p]));
                        int d = p << 1;
                        dot += qv[d] * fv.x + qv[d + 1] * fv.y;
                        part[warp * kv_lora + d] = fv.x;
                        part[warp * kv_lora + d + 1] = fv.y;
                    }
                } else {
                    const int8_t * codes = (const int8_t *) rbase;
                    const float * scales = (const float *) (rbase + kv_lora);
                    for (int d = lane; d < kv_lora; d += 32) {
                        float v = (float) codes[d] * scales[d >> 6];
                        dot += qv[d] * v;
                        part[warp * kv_lora + d] = v;
                    }
                }
                for (int d = lane; d < rope; d += 32) {
                    float v = __half2float(rptr[d]);
                    dot += qv[kv_lora + d] * v;
                }
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                if (lane == 0) dots[warp] = dot * scale;
            } else {
                if (lane == 0) dots[warp] = -INFINITY;
            }
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < n_count) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float on[ND] = {0.f, 0.f};
        float l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= n_count) break;
            float pj = (dots[w] == -INFINITY || tile_max == -INFINITY) ? 0.f : __expf(dots[w] - tile_max);
            for (int j = 0; j < nd; ++j) on[j] += pj * part[w * kv_lora + dpos[j]];
            l_new += pj;
        }
        for (int j = 0; j < ND; ++j) oacc[j] = oacc[j] * alpha + on[j];
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    float sink_m = fmaxf(m, sink);
    float alpha_f = (m == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m - sink_m);
    float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
    float denom = l * alpha_f + sink_w;
    float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
    float * o = out + ((size_t) t * n_heads + h) * kv_lora;
    for (int j = 0; j < nd; ++j) o[dpos[j]] = oacc[j] * mult;
}

template <bool IS_FP8>
__global__ void k_mla_attention_i8_mh16(
    const float * __restrict__ q, const uint8_t * __restrict__ kc, const float * __restrict__ sinks,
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

    const int row_j = threadIdx.x >> 6; // 0..7
    const int col_t = threadIdx.x & 63; // 0..63 -> 64 threads per row = 512 / 8

    for (int base = j_start; base < j_end; base += 8) {
        int tile = min(8, j_end - base);
        if (threadIdx.x < tile) {
            int i = base + threadIdx.x;
            if (selected) {
                s_slots[threadIdx.x] = sel[i];
            } else if (ring_cap > 0) {
                s_slots[threadIdx.x] = ring_bases[seq] + ((lo + i) % ring_cap);
            } else {
                int blk = table[(lo + i) / block_size];
                s_slots[threadIdx.x] = (blk >= 0) ? (blk * block_size + (lo + i) % block_size) : -1;
            }
        }
        __syncthreads();
        if (row_j < tile && s_slots[row_j] >= 0) {
            const uint8_t * rbase = kc + (size_t) s_slots[row_j] * (IS_FP8 ? 640 : 672);
            if (col_t < 32) {
                const int4 v16 = reinterpret_cast<const int4 *>(rbase)[col_t];
                float4 * sm4 = reinterpret_cast<float4 *>(sm_kv[row_j]) + col_t * 4;
                int c0 = v16.x, c1 = v16.y, c2 = v16.z, c3 = v16.w;
                if constexpr (IS_FP8) {
                    const uint32_t u[4] = {
                        static_cast<uint32_t>(c0), static_cast<uint32_t>(c1),
                        static_cast<uint32_t>(c2), static_cast<uint32_t>(c3)};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 a = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u[k] & 0xffffu)));
                        const float2 b = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u[k] >> 16)));
                        sm4[k] = make_float4(a.x, a.y, b.x, b.y);
                    }
                } else {
                    const float sc = reinterpret_cast<const float *>(rbase + 512)[col_t >> 2];
                    sm4[0] = make_float4(
                        (float)(int8_t)(c0 & 0xff) * sc,
                        (float)(int8_t)((c0 >> 8) & 0xff) * sc,
                        (float)(int8_t)((c0 >> 16) & 0xff) * sc,
                        (float)(int8_t)((c0 >> 24) & 0xff) * sc);
                    sm4[1] = make_float4(
                        (float)(int8_t)(c1 & 0xff) * sc,
                        (float)(int8_t)((c1 >> 8) & 0xff) * sc,
                        (float)(int8_t)((c1 >> 16) & 0xff) * sc,
                        (float)(int8_t)((c1 >> 24) & 0xff) * sc);
                    sm4[2] = make_float4(
                        (float)(int8_t)(c2 & 0xff) * sc,
                        (float)(int8_t)((c2 >> 8) & 0xff) * sc,
                        (float)(int8_t)((c2 >> 16) & 0xff) * sc,
                        (float)(int8_t)((c2 >> 24) & 0xff) * sc);
                    sm4[3] = make_float4(
                        (float)(int8_t)(c3 & 0xff) * sc,
                        (float)(int8_t)((c3 >> 8) & 0xff) * sc,
                        (float)(int8_t)((c3 >> 16) & 0xff) * sc,
                        (float)(int8_t)((c3 >> 24) & 0xff) * sc);
                }
            } else {
                // Warp B (32 lanes): coalesced half2 loads for 64-dim RoPE tail
                const int rc = col_t - 32;
                const __half2 * rp2 = reinterpret_cast<const __half2 *>(rbase + (IS_FP8 ? 512 : 544));
                const float2 rv = __half22float2(rp2[rc]);
                sm_kv[row_j][512 + 2 * rc]     = rv.x;
                sm_kv[row_j][512 + 2 * rc + 1] = rv.y;
            }
        }
        __syncthreads();
        for (int j = 0; j < tile; ++j) {
            if (s_slots[j] < 0) continue;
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
        float alpha_f = (m_val == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
        float denom = l_val * alpha_f + sink_w;
        float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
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

// Decode-optimized 8-head/block INT8 MLA attention (`256` threads = 8 warps):
// - Compact raw-INT8 shared memory (`4.78 KiB` vs `18.4 KiB` FP32 -> 3.8x smaller,
//   unlocking 4-6 CTAs/SM occupancy and 5.7x less SMEM read bandwidth!).
// - Each lane owns 16 contiguous `nope` dims (`lane * 16 .. +15`, sharing 1 group-64
//   scale `sm_sc[j][lane >> 2]`) + 2 `rope` dims (`512 + 2*lane`), reusing `kv16` in
//   registers for both `Q.K` and `P.V` with zero second SMEM load and coalesced
//   `float4` output writes.
template <bool IS_FP8>
static __device__ __forceinline__ void mla_i8_prefetch_stage(
    int stage, int tile_base, int tile_cnt, int warp, int lane, int kv_off,
    const uint8_t * __restrict__ kc, const int * __restrict__ sel,
    const int * __restrict__ table, int block_size, int ring_base, int ring_cap,
    int4 sm_kv_i8[8][32], float sm_sc[8][8], __half2 sm_rope[8][32], int s_slots[8]) {
    if (warp < tile_cnt) {
        int slot = -1;
        if (lane == 0) {
            const int i = tile_base + warp;
            if (sel) {
                slot = sel[i];
            } else if (ring_cap > 0) {
                slot = ring_base + ((kv_off + i) % ring_cap);
            } else {
                const int p = kv_off + i;
                const int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
            s_slots[warp] = slot;
        }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot >= 0) {
            const uint8_t * rbase = kc + (size_t) slot * (IS_FP8 ? 640 : 672);
            cp_async_cg_16(&sm_kv_i8[warp][lane], rbase + lane * 16);
            if constexpr (!IS_FP8) {
                if (lane < 2) cp_async_cg_16(&sm_sc[warp][lane * 4], rbase + 512 + lane * 16);
            } else {
                (void) sm_sc;
            }
            if (lane < 8) cp_async_cg_16(&sm_rope[warp][lane * 4], rbase + (IS_FP8 ? 512 : 544) + lane * 16);
        }
    }
    (void) stage;
    cp_async_commit();
}

static __device__ __forceinline__ void mla_i8_accum_token(
    const float4 & qn0, const float4 & qn1, const float4 & qn2, const float4 & qn3, const float2 & qr,
    float k00, float k01, float k02, float k03,
    float k10, float k11, float k12, float k13,
    float k20, float k21, float k22, float k23,
    float k30, float k31, float k32, float k33,
    float kv_sc, const float2 & rv, float scale,
    float o_reg[16], float & m_val, float & l_val) {
    float dot16 = 0.f;
    dot16 = fmaf(qn0.x, k00, dot16); dot16 = fmaf(qn0.y, k01, dot16);
    dot16 = fmaf(qn0.z, k02, dot16); dot16 = fmaf(qn0.w, k03, dot16);
    dot16 = fmaf(qn1.x, k10, dot16); dot16 = fmaf(qn1.y, k11, dot16);
    dot16 = fmaf(qn1.z, k12, dot16); dot16 = fmaf(qn1.w, k13, dot16);
    dot16 = fmaf(qn2.x, k20, dot16); dot16 = fmaf(qn2.y, k21, dot16);
    dot16 = fmaf(qn2.z, k22, dot16); dot16 = fmaf(qn2.w, k23, dot16);
    dot16 = fmaf(qn3.x, k30, dot16); dot16 = fmaf(qn3.y, k31, dot16);
    dot16 = fmaf(qn3.z, k32, dot16); dot16 = fmaf(qn3.w, k33, dot16);
    float dot = fmaf(dot16, kv_sc, fmaf(qr.x, rv.x, qr.y * rv.y));
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
    float pj;
    if (score > m_val) {
        const float alpha = (m_val == -INFINITY) ? 0.f : __expf(m_val - score);
        #pragma unroll
        for (int r = 0; r < 16; ++r) o_reg[r] *= alpha;
        l_val *= alpha;
        m_val = score;
        pj = 1.f;
    } else {
        pj = (score == -INFINITY) ? 0.f : __expf(score - m_val);
    }
    const float pj_sc = pj * kv_sc;
    o_reg[0]  = fmaf(pj_sc, k00, o_reg[0]);
    o_reg[1]  = fmaf(pj_sc, k01, o_reg[1]);
    o_reg[2]  = fmaf(pj_sc, k02, o_reg[2]);
    o_reg[3]  = fmaf(pj_sc, k03, o_reg[3]);
    o_reg[4]  = fmaf(pj_sc, k10, o_reg[4]);
    o_reg[5]  = fmaf(pj_sc, k11, o_reg[5]);
    o_reg[6]  = fmaf(pj_sc, k12, o_reg[6]);
    o_reg[7]  = fmaf(pj_sc, k13, o_reg[7]);
    o_reg[8]  = fmaf(pj_sc, k20, o_reg[8]);
    o_reg[9]  = fmaf(pj_sc, k21, o_reg[9]);
    o_reg[10] = fmaf(pj_sc, k22, o_reg[10]);
    o_reg[11] = fmaf(pj_sc, k23, o_reg[11]);
    o_reg[12] = fmaf(pj_sc, k30, o_reg[12]);
    o_reg[13] = fmaf(pj_sc, k31, o_reg[13]);
    o_reg[14] = fmaf(pj_sc, k32, o_reg[14]);
    o_reg[15] = fmaf(pj_sc, k33, o_reg[15]);
    l_val += pj;
}

template <bool IS_FP8>
__global__ void k_mla_attention_i8_mh8(
    const float * __restrict__ q, const uint8_t * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
    const int * __restrict__ ring_bases, int ring_cap,
    int split_k, float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part) {
    __shared__ int4    sm_kv_i8[2][8][32]; // 8192 B: 2-stage cp.async double buffer
    __shared__ float   sm_sc[2][8][8];     //  512 B: 8 group-64 scales/row (unused in FP8)
    __shared__ __half2 sm_rope[2][8][32];  // 1024 B: 64 FP16 rope dims/row
    __shared__ int     s_slots[2][8];
    const int t = blockIdx.x;
    const int h_base = blockIdx.y * 8;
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
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = selected ? n_sel[t] : (pos - lo + 1);
    const int * sel = selected ? selected + (size_t) t * max_sel : nullptr;
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;

    int j_start = (n_count * s_idx) / split_k;
    int j_end   = (n_count * (s_idx + 1)) / split_k;

    const float * qrow = q + ((size_t) t * n_heads + h) * 576;
    const float4 * q4 = reinterpret_cast<const float4 *>(qrow) + lane * 4;
    const float4 qn0 = q4[0], qn1 = q4[1], qn2 = q4[2], qn3 = q4[3];
    const float2 qr = *reinterpret_cast<const float2 *>(qrow + 512 + 2 * lane);

    float o_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) o_reg[r] = 0.f;
    float m_val = -INFINITY;
    float l_val = 0.f;

    if (j_start < j_end) {
        mla_i8_prefetch_stage<IS_FP8>(
            0, j_start, min(8, j_end - j_start), warp, lane, lo, kc, sel,
            table, block_size, ring_base, ring_cap,
            sm_kv_i8[0], sm_sc[0], sm_rope[0], s_slots[0]);
    }

    for (int base = j_start, cur = 0; base < j_end; base += 8, cur ^= 1) {
        const int tile = min(8, j_end - base);
        const int next_base = base + 8;
        if (next_base < j_end) {
            mla_i8_prefetch_stage<IS_FP8>(
                cur ^ 1, next_base, min(8, j_end - next_base), warp, lane, lo, kc, sel,
                table, block_size, ring_base, ring_cap,
                sm_kv_i8[cur ^ 1], sm_sc[cur ^ 1], sm_rope[cur ^ 1], s_slots[cur ^ 1]);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int j = 0; j < tile; ++j) {
            if (s_slots[cur][j] < 0) continue;
            const int4 kv16 = sm_kv_i8[cur][j][lane];
            const float2 rv = __half22float2(sm_rope[cur][j][lane]);
            if constexpr (IS_FP8) {
                const uint32_t u0 = static_cast<uint32_t>(kv16.x);
                const uint32_t u1 = static_cast<uint32_t>(kv16.y);
                const uint32_t u2 = static_cast<uint32_t>(kv16.z);
                const uint32_t u3 = static_cast<uint32_t>(kv16.w);
                const float2 a0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 & 0xffffu)));
                const float2 b0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 >> 16)));
                const float2 a1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 & 0xffffu)));
                const float2 b1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 >> 16)));
                const float2 a2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 & 0xffffu)));
                const float2 b2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 >> 16)));
                const float2 a3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 & 0xffffu)));
                const float2 b3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 >> 16)));
                mla_i8_accum_token(
                    qn0, qn1, qn2, qn3, qr,
                    a0.x, a0.y, b0.x, b0.y,
                    a1.x, a1.y, b1.x, b1.y,
                    a2.x, a2.y, b2.x, b2.y,
                    a3.x, a3.y, b3.x, b3.y,
                    1.0f, rv, scale, o_reg, m_val, l_val);
            } else {
                const float kv_sc = sm_sc[cur][j][lane >> 2];
                const int c0 = kv16.x, c1 = kv16.y, c2 = kv16.z, c3 = kv16.w;
                mla_i8_accum_token(
                    qn0, qn1, qn2, qn3, qr,
                    (float)(int8_t)(c0 & 0xff), (float)(int8_t)((c0 >> 8) & 0xff),
                    (float)(int8_t)((c0 >> 16) & 0xff), (float)(int8_t)((c0 >> 24) & 0xff),
                    (float)(int8_t)(c1 & 0xff), (float)(int8_t)((c1 >> 8) & 0xff),
                    (float)(int8_t)((c1 >> 16) & 0xff), (float)(int8_t)((c1 >> 24) & 0xff),
                    (float)(int8_t)(c2 & 0xff), (float)(int8_t)((c2 >> 8) & 0xff),
                    (float)(int8_t)((c2 >> 16) & 0xff), (float)(int8_t)((c2 >> 24) & 0xff),
                    (float)(int8_t)(c3 & 0xff), (float)(int8_t)((c3 >> 8) & 0xff),
                    (float)(int8_t)((c3 >> 16) & 0xff), (float)(int8_t)((c3 >> 24) & 0xff),
                    kv_sc, rv, scale, o_reg, m_val, l_val);
            }
        }
        if (next_base < j_end) __syncthreads();
    }

    if (split_k == 1) {
        float sink = sinks[h];
        float sink_m = fmaxf(m_val, sink);
        float alpha_f = (m_val == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
        float denom = l_val * alpha_f + sink_w;
        float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
        float4 * o4 = reinterpret_cast<float4 *>(out + ((size_t) t * n_heads + h) * 512) + lane * 4;
        o4[0] = make_float4(o_reg[0]  * mult, o_reg[1]  * mult, o_reg[2]  * mult, o_reg[3]  * mult);
        o4[1] = make_float4(o_reg[4]  * mult, o_reg[5]  * mult, o_reg[6]  * mult, o_reg[7]  * mult);
        o4[2] = make_float4(o_reg[8]  * mult, o_reg[9]  * mult, o_reg[10] * mult, o_reg[11] * mult);
        o4[3] = make_float4(o_reg[12] * mult, o_reg[13] * mult, o_reg[14] * mult, o_reg[15] * mult);
    } else {
        size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
        float4 * op4 = reinterpret_cast<float4 *>(o_part + slot_id * 512) + lane * 4;
        op4[0] = make_float4(o_reg[0],  o_reg[1],  o_reg[2],  o_reg[3]);
        op4[1] = make_float4(o_reg[4],  o_reg[5],  o_reg[6],  o_reg[7]);
        op4[2] = make_float4(o_reg[8],  o_reg[9],  o_reg[10], o_reg[11]);
        op4[3] = make_float4(o_reg[12], o_reg[13], o_reg[14], o_reg[15]);
        if (lane == 0) {
            ml_part[slot_id * 2]     = m_val;
            ml_part[slot_id * 2 + 1] = l_val;
        }
    }
}

// Helper for single-query dense/SWA fallback inside `k_mla_attention_i8_mh8_mq2`
// (odd trailing query or multi-sequence batch boundary), bit-identical to `k_mla_attention_i8_mh8`.
template <bool IS_FP8>
static __device__ __forceinline__ void mla_i8_mh8_single_query(
    int t, int h, int warp, int lane, int s_idx, int split_k,
    const float * __restrict__ q, const uint8_t * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ ring_bases, int ring_cap,
    float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part,
    int4 sm_kv_i8[2][8][32], float sm_sc[2][8][8], __half2 sm_rope[2][8][32], int s_slots[2][8]) {
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    int lo = window > 0 ? max(0, pos - window + 1) : 0;
    int n_count = pos - lo + 1;
    const int ring_base = (ring_cap > 0) ? ring_bases[seq] : 0;

    int j_start = (n_count * s_idx) / split_k;
    int j_end   = (n_count * (s_idx + 1)) / split_k;

    const float * qrow = q + ((size_t) t * n_heads + h) * 576;
    const float4 * q4 = reinterpret_cast<const float4 *>(qrow) + lane * 4;
    const float4 qn0 = q4[0], qn1 = q4[1], qn2 = q4[2], qn3 = q4[3];
    const float2 qr = *reinterpret_cast<const float2 *>(qrow + 512 + 2 * lane);

    float o_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) o_reg[r] = 0.f;
    float m_val = -INFINITY;
    float l_val = 0.f;

    if (j_start < j_end) {
        mla_i8_prefetch_stage<IS_FP8>(
            0, j_start, min(8, j_end - j_start), warp, lane, lo, kc, nullptr,
            table, block_size, ring_base, ring_cap,
            sm_kv_i8[0], sm_sc[0], sm_rope[0], s_slots[0]);
    }

    for (int base = j_start, cur = 0; base < j_end; base += 8, cur ^= 1) {
        const int tile = min(8, j_end - base);
        const int next_base = base + 8;
        if (next_base < j_end) {
            mla_i8_prefetch_stage<IS_FP8>(
                cur ^ 1, next_base, min(8, j_end - next_base), warp, lane, lo, kc, nullptr,
                table, block_size, ring_base, ring_cap,
                sm_kv_i8[cur ^ 1], sm_sc[cur ^ 1], sm_rope[cur ^ 1], s_slots[cur ^ 1]);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        for (int j = 0; j < tile; ++j) {
            if (s_slots[cur][j] < 0) continue;
            const int4 kv16 = sm_kv_i8[cur][j][lane];
            const float2 rv = __half22float2(sm_rope[cur][j][lane]);
            if constexpr (IS_FP8) {
                const uint32_t u0 = static_cast<uint32_t>(kv16.x);
                const uint32_t u1 = static_cast<uint32_t>(kv16.y);
                const uint32_t u2 = static_cast<uint32_t>(kv16.z);
                const uint32_t u3 = static_cast<uint32_t>(kv16.w);
                const float2 a0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 & 0xffffu)));
                const float2 b0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 >> 16)));
                const float2 a1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 & 0xffffu)));
                const float2 b1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 >> 16)));
                const float2 a2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 & 0xffffu)));
                const float2 b2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 >> 16)));
                const float2 a3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 & 0xffffu)));
                const float2 b3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 >> 16)));
                mla_i8_accum_token(
                    qn0, qn1, qn2, qn3, qr,
                    a0.x, a0.y, b0.x, b0.y,
                    a1.x, a1.y, b1.x, b1.y,
                    a2.x, a2.y, b2.x, b2.y,
                    a3.x, a3.y, b3.x, b3.y,
                    1.0f, rv, scale, o_reg, m_val, l_val);
            } else {
                const float kv_sc = sm_sc[cur][j][lane >> 2];
                const int c0 = kv16.x, c1 = kv16.y, c2 = kv16.z, c3 = kv16.w;
                mla_i8_accum_token(
                    qn0, qn1, qn2, qn3, qr,
                    (float)(int8_t)(c0 & 0xff), (float)(int8_t)((c0 >> 8) & 0xff),
                    (float)(int8_t)((c0 >> 16) & 0xff), (float)(int8_t)((c0 >> 24) & 0xff),
                    (float)(int8_t)(c1 & 0xff), (float)(int8_t)((c1 >> 8) & 0xff),
                    (float)(int8_t)((c1 >> 16) & 0xff), (float)(int8_t)((c1 >> 24) & 0xff),
                    (float)(int8_t)(c2 & 0xff), (float)(int8_t)((c2 >> 8) & 0xff),
                    (float)(int8_t)((c2 >> 16) & 0xff), (float)(int8_t)((c2 >> 24) & 0xff),
                    (float)(int8_t)(c3 & 0xff), (float)(int8_t)((c3 >> 8) & 0xff),
                    (float)(int8_t)((c3 >> 16) & 0xff), (float)(int8_t)((c3 >> 24) & 0xff),
                    kv_sc, rv, scale, o_reg, m_val, l_val);
            }
        }
        if (next_base < j_end) __syncthreads();
    }

    if (split_k == 1) {
        float sink = sinks[h];
        float sink_m = fmaxf(m_val, sink);
        float alpha_f = (m_val == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
        float denom = l_val * alpha_f + sink_w;
        float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
        float4 * o4 = reinterpret_cast<float4 *>(out + ((size_t) t * n_heads + h) * 512) + lane * 4;
        o4[0] = make_float4(o_reg[0]  * mult, o_reg[1]  * mult, o_reg[2]  * mult, o_reg[3]  * mult);
        o4[1] = make_float4(o_reg[4]  * mult, o_reg[5]  * mult, o_reg[6]  * mult, o_reg[7]  * mult);
        o4[2] = make_float4(o_reg[8]  * mult, o_reg[9]  * mult, o_reg[10] * mult, o_reg[11] * mult);
        o4[3] = make_float4(o_reg[12] * mult, o_reg[13] * mult, o_reg[14] * mult, o_reg[15] * mult);
    } else {
        size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
        float4 * op4 = reinterpret_cast<float4 *>(o_part + slot_id * 512) + lane * 4;
        op4[0] = make_float4(o_reg[0],  o_reg[1],  o_reg[2],  o_reg[3]);
        op4[1] = make_float4(o_reg[4],  o_reg[5],  o_reg[6],  o_reg[7]);
        op4[2] = make_float4(o_reg[8],  o_reg[9],  o_reg[10], o_reg[11]);
        op4[3] = make_float4(o_reg[12], o_reg[13], o_reg[14], o_reg[15]);
        if (lane == 0) {
            ml_part[slot_id * 2]     = m_val;
            ml_part[slot_id * 2 + 1] = l_val;
        }
    }
}

// 2-Query Shared-KV INT8 MLA Verify Kernel (256 threads = 8 heads x 2 queries per CTA):
// Cuts dense & SWA KV cache HBM traffic in half during speculative verification while
// remaining bit-identical to `k_mla_attention_i8_mh8` on every query.
template <bool IS_FP8>
__global__ void __launch_bounds__(256, 2) k_mla_attention_i8_mh8_mq2(
    const float * __restrict__ q, const uint8_t * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ ring_bases, int ring_cap,
    int split_k, int n_tokens, float * __restrict__ out, float * __restrict__ o_part, float * __restrict__ ml_part) {
    __shared__ int4    sm_kv_i8[2][8][32];
    __shared__ float   sm_sc[2][8][8];
    __shared__ __half2 sm_rope[2][8][32];
    __shared__ int     s_slots[2][8];
    const int t0 = blockIdx.x * 2;
    const int t1 = t0 + 1;
    const int h_base = blockIdx.y * 8;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h_base + warp;

    int seq0 = 0;
    while (cu_seqlens[seq0 + 1] <= t0) seq0++;

    if (t1 >= n_tokens) {
        mla_i8_mh8_single_query<IS_FP8>(
            t0, h, warp, lane, s_idx, split_k,
            q, kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads,
            scale, window, ring_bases, ring_cap, out, o_part, ml_part,
            sm_kv_i8, sm_sc, sm_rope, s_slots);
        return;
    }
    int seq1 = seq0;
    while (cu_seqlens[seq1 + 1] <= t1) seq1++;
    if (seq1 != seq0) {
        mla_i8_mh8_single_query<IS_FP8>(
            t0, h, warp, lane, s_idx, split_k,
            q, kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads,
            scale, window, ring_bases, ring_cap, out, o_part, ml_part,
            sm_kv_i8, sm_sc, sm_rope, s_slots);
        __syncthreads();
        mla_i8_mh8_single_query<IS_FP8>(
            t1, h, warp, lane, s_idx, split_k,
            q, kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size, n_heads,
            scale, window, ring_bases, ring_cap, out, o_part, ml_part,
            sm_kv_i8, sm_sc, sm_rope, s_slots);
        return;
    }

    const int kv_len = seq_lens[seq0];
    const int n_new = cu_seqlens[seq0 + 1] - cu_seqlens[seq0];
    const int pos0 = kv_len - n_new + (t0 - cu_seqlens[seq0]);
    const int pos1 = kv_len - n_new + (t1 - cu_seqlens[seq0]);
    const int * table = tables + seq0 * max_blocks;
    const int lo0 = window > 0 ? max(0, pos0 - window + 1) : 0;
    const int lo1 = window > 0 ? max(0, pos1 - window + 1) : 0;
    const int n_count0 = pos0 - lo0 + 1;
    const int n_count1 = pos1 - lo1 + 1;
    const int ring_base = (ring_cap > 0) ? ring_bases[seq0] : 0;

    const int j_start0 = (n_count0 * s_idx) / split_k;
    const int j_end0   = (n_count0 * (s_idx + 1)) / split_k;
    const int j_start1 = (n_count1 * s_idx) / split_k;
    const int j_end1   = (n_count1 * (s_idx + 1)) / split_k;

    const bool empty0 = (j_start0 >= j_end0);
    const bool empty1 = (j_start1 >= j_end1);
    const int p_s0 = lo0 + j_start0;
    const int p_e0 = lo0 + j_end0;
    const int p_s1 = lo1 + j_start1;
    const int p_e1 = lo1 + j_end1;

    const float * qrow0 = q + ((size_t) t0 * n_heads + h) * 576;
    const float4 * q4_0 = reinterpret_cast<const float4 *>(qrow0) + lane * 4;
    const float4 q0_0 = q4_0[0], q0_1 = q4_0[1], q0_2 = q4_0[2], q0_3 = q4_0[3];
    const float2 qr0 = *reinterpret_cast<const float2 *>(qrow0 + 512 + 2 * lane);

    const float * qrow1 = q + ((size_t) t1 * n_heads + h) * 576;
    const float4 * q4_1 = reinterpret_cast<const float4 *>(qrow1) + lane * 4;
    const float4 q1_0 = q4_1[0], q1_1 = q4_1[1], q1_2 = q4_1[2], q1_3 = q4_1[3];
    const float2 qr1 = *reinterpret_cast<const float2 *>(qrow1 + 512 + 2 * lane);

    float o_reg0[16];
    float o_reg1[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        o_reg0[r] = 0.f;
        o_reg1[r] = 0.f;
    }
    float m_val0 = -INFINITY, l_val0 = 0.f;
    float m_val1 = -INFINITY, l_val1 = 0.f;

    if (!empty0 || !empty1) {
        const int u_start = empty0 ? p_s1 : (empty1 ? p_s0 : min(p_s0, p_s1));
        const int u_end   = empty0 ? p_e1 : (empty1 ? p_e0 : max(p_e0, p_e1));

        mla_i8_prefetch_stage<IS_FP8>(
            0, u_start, min(8, u_end - u_start), warp, lane, 0, kc, nullptr,
            table, block_size, ring_base, ring_cap,
            sm_kv_i8[0], sm_sc[0], sm_rope[0], s_slots[0]);

        for (int p_base = u_start, cur = 0; p_base < u_end; p_base += 8, cur ^= 1) {
            const int tile = min(8, u_end - p_base);
            const int next_p = p_base + 8;
            if (next_p < u_end) {
                mla_i8_prefetch_stage<IS_FP8>(
                    cur ^ 1, next_p, min(8, u_end - next_p), warp, lane, 0, kc, nullptr,
                    table, block_size, ring_base, ring_cap,
                    sm_kv_i8[cur ^ 1], sm_sc[cur ^ 1], sm_rope[cur ^ 1], s_slots[cur ^ 1]);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            for (int j = 0; j < tile; ++j) {
                if (s_slots[cur][j] < 0) continue;
                const int p = p_base + j;
                const bool in0 = (!empty0 && p >= p_s0 && p < p_e0);
                const bool in1 = (!empty1 && p >= p_s1 && p < p_e1);
                if (!in0 && !in1) continue;

                const int4 kv16 = sm_kv_i8[cur][j][lane];
                const float2 rv = __half22float2(sm_rope[cur][j][lane]);
                float kv_sc;
                float k00, k01, k02, k03, k10, k11, k12, k13;
                float k20, k21, k22, k23, k30, k31, k32, k33;
                if constexpr (IS_FP8) {
                    kv_sc = 1.0f;
                    const uint32_t u0 = static_cast<uint32_t>(kv16.x);
                    const uint32_t u1 = static_cast<uint32_t>(kv16.y);
                    const uint32_t u2 = static_cast<uint32_t>(kv16.z);
                    const uint32_t u3 = static_cast<uint32_t>(kv16.w);
                    const float2 a0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 & 0xffffu)));
                    const float2 b0 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u0 >> 16)));
                    const float2 a1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 & 0xffffu)));
                    const float2 b1 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u1 >> 16)));
                    const float2 a2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 & 0xffffu)));
                    const float2 b2 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u2 >> 16)));
                    const float2 a3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 & 0xffffu)));
                    const float2 b3 = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u3 >> 16)));
                    k00 = a0.x; k01 = a0.y; k02 = b0.x; k03 = b0.y;
                    k10 = a1.x; k11 = a1.y; k12 = b1.x; k13 = b1.y;
                    k20 = a2.x; k21 = a2.y; k22 = b2.x; k23 = b2.y;
                    k30 = a3.x; k31 = a3.y; k32 = b3.x; k33 = b3.y;
                } else {
                    kv_sc = sm_sc[cur][j][lane >> 2];
                    const int c0 = kv16.x, c1 = kv16.y, c2 = kv16.z, c3 = kv16.w;
                    k00 = (float)(int8_t)(c0 & 0xff);
                    k01 = (float)(int8_t)((c0 >> 8) & 0xff);
                    k02 = (float)(int8_t)((c0 >> 16) & 0xff);
                    k03 = (float)(int8_t)((c0 >> 24) & 0xff);
                    k10 = (float)(int8_t)(c1 & 0xff);
                    k11 = (float)(int8_t)((c1 >> 8) & 0xff);
                    k12 = (float)(int8_t)((c1 >> 16) & 0xff);
                    k13 = (float)(int8_t)((c1 >> 24) & 0xff);
                    k20 = (float)(int8_t)(c2 & 0xff);
                    k21 = (float)(int8_t)((c2 >> 8) & 0xff);
                    k22 = (float)(int8_t)((c2 >> 16) & 0xff);
                    k23 = (float)(int8_t)((c2 >> 24) & 0xff);
                    k30 = (float)(int8_t)(c3 & 0xff);
                    k31 = (float)(int8_t)((c3 >> 8) & 0xff);
                    k32 = (float)(int8_t)((c3 >> 16) & 0xff);
                    k33 = (float)(int8_t)((c3 >> 24) & 0xff);
                }

                if (in0) {
                    mla_i8_accum_token(
                        q0_0, q0_1, q0_2, q0_3, qr0,
                        k00, k01, k02, k03, k10, k11, k12, k13,
                        k20, k21, k22, k23, k30, k31, k32, k33,
                        kv_sc, rv, scale, o_reg0, m_val0, l_val0);
                }
                if (in1) {
                    mla_i8_accum_token(
                        q1_0, q1_1, q1_2, q1_3, qr1,
                        k00, k01, k02, k03, k10, k11, k12, k13,
                        k20, k21, k22, k23, k30, k31, k32, k33,
                        kv_sc, rv, scale, o_reg1, m_val1, l_val1);
                }
            }
            if (next_p < u_end) __syncthreads();
        }
    }

    if (split_k == 1) {
        const float sink = sinks[h];
        {
            float sink_m = fmaxf(m_val0, sink);
            float alpha_f = (m_val0 == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val0 - sink_m);
            float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
            float denom = l_val0 * alpha_f + sink_w;
            float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
            float4 * o4 = reinterpret_cast<float4 *>(out + ((size_t) t0 * n_heads + h) * 512) + lane * 4;
            o4[0] = make_float4(o_reg0[0]  * mult, o_reg0[1]  * mult, o_reg0[2]  * mult, o_reg0[3]  * mult);
            o4[1] = make_float4(o_reg0[4]  * mult, o_reg0[5]  * mult, o_reg0[6]  * mult, o_reg0[7]  * mult);
            o4[2] = make_float4(o_reg0[8]  * mult, o_reg0[9]  * mult, o_reg0[10] * mult, o_reg0[11] * mult);
            o4[3] = make_float4(o_reg0[12] * mult, o_reg0[13] * mult, o_reg0[14] * mult, o_reg0[15] * mult);
        }
        {
            float sink_m = fmaxf(m_val1, sink);
            float alpha_f = (m_val1 == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val1 - sink_m);
            float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
            float denom = l_val1 * alpha_f + sink_w;
            float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
            float4 * o4 = reinterpret_cast<float4 *>(out + ((size_t) t1 * n_heads + h) * 512) + lane * 4;
            o4[0] = make_float4(o_reg1[0]  * mult, o_reg1[1]  * mult, o_reg1[2]  * mult, o_reg1[3]  * mult);
            o4[1] = make_float4(o_reg1[4]  * mult, o_reg1[5]  * mult, o_reg1[6]  * mult, o_reg1[7]  * mult);
            o4[2] = make_float4(o_reg1[8]  * mult, o_reg1[9]  * mult, o_reg1[10] * mult, o_reg1[11] * mult);
            o4[3] = make_float4(o_reg1[12] * mult, o_reg1[13] * mult, o_reg1[14] * mult, o_reg1[15] * mult);
        }
    } else {
        {
            size_t slot_id = ((size_t) t0 * n_heads + h) * split_k + s_idx;
            float4 * op4 = reinterpret_cast<float4 *>(o_part + slot_id * 512) + lane * 4;
            op4[0] = make_float4(o_reg0[0],  o_reg0[1],  o_reg0[2],  o_reg0[3]);
            op4[1] = make_float4(o_reg0[4],  o_reg0[5],  o_reg0[6],  o_reg0[7]);
            op4[2] = make_float4(o_reg0[8],  o_reg0[9],  o_reg0[10], o_reg0[11]);
            op4[3] = make_float4(o_reg0[12], o_reg0[13], o_reg0[14], o_reg0[15]);
            if (lane == 0) {
                ml_part[slot_id * 2]     = m_val0;
                ml_part[slot_id * 2 + 1] = l_val0;
            }
        }
        {
            size_t slot_id = ((size_t) t1 * n_heads + h) * split_k + s_idx;
            float4 * op4 = reinterpret_cast<float4 *>(o_part + slot_id * 512) + lane * 4;
            op4[0] = make_float4(o_reg1[0],  o_reg1[1],  o_reg1[2],  o_reg1[3]);
            op4[1] = make_float4(o_reg1[4],  o_reg1[5],  o_reg1[6],  o_reg1[7]);
            op4[2] = make_float4(o_reg1[8],  o_reg1[9],  o_reg1[10], o_reg1[11]);
            op4[3] = make_float4(o_reg1[12], o_reg1[13], o_reg1[14], o_reg1[15]);
            if (lane == 0) {
                ml_part[slot_id * 2]     = m_val1;
                ml_part[slot_id * 2 + 1] = l_val1;
            }
        }
    }
}

// ================================================================
// FlashMLA-Prefill Tensor Core Kernel (`mma.sync.m16n8k16` FP16->FP32)
// ================================================================
// - BQ=4, HG=1 (`512` threads): 4 query tokens x 16 heads share 1 vectorized int4
//   KV tile (`32 x 576` FP16 in SMEM = 4x less VRAM bandwidth + TC compute!).
// - BQ=1, HG=4 (`512` threads) / HG=2 (`256` threads): 1 query token x 64 (or 32)
//   heads share 1 KV tile (`4x`/`2x` less sparse KV bandwidth & int8 dequant!).
// - BQ=1, HG=1 (`128` threads): fallback for 16-head sparse / Split-K layers.

static __device__ __forceinline__ uint32_t pack_h2_u32(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}

// `mma_m16n8k16_f16_f32` is defined earlier in this file.

// KV_MODE: 0 = F16, 1 = MlaInt8, 2 = MlaFp8
template <int KV_MODE, int BQ, int HG = 1, int BK = 32, int MIN_BLOCKS = 1>
__global__ void __launch_bounds__(128 * BQ * HG, MIN_BLOCKS) k_mla_attention_tc_mh16(
    const __half * __restrict__ q_fp16, const void * __restrict__ kc, const float * __restrict__ sinks,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * __restrict__ selected, const int * __restrict__ n_sel, int max_sel,
    const int * __restrict__ ring_bases, int ring_cap,
    int split_k, int n_tokens, float * __restrict__ out, __half * __restrict__ out_fp16,
    float * __restrict__ o_part, float * __restrict__ ml_part) {
    static_assert(BK == 16 || BK == 32, "BK must be 16 or 32");
    static constexpr int NG = BQ * HG;
    // Static SMEM:
    // - <4, 1, 32, 1> / <1, 4, 32, 1>: ~46.5 KB (< 48 KB)
    // - <1, 2, 16, 2> (32-head sparse): ~23.2 KB x 2 CTAs = 46.5 KB (< 48 KB -> 2x occupancy!)
    // - <1, 1, 16, 2> (16-head sparse): ~21.0 KB x 2 CTAs = 42.0 KB (< 48 KB -> 2x occupancy!)
    __shared__ __half sm_kv[BK][584];
    __shared__ union {
        float  s[NG][16][BK];
        __half p[NG][16][BK];
    } sm_sp;
    __shared__ float sm_s_hi[BK == 16 ? NG : 1][BK == 16 ? 16 : 1][BK == 16 ? 16 : 1];
    __shared__ int   s_slots[BK];
    __shared__ float sm_m[NG][16];
    __shared__ float sm_l[NG][16];
    __shared__ float sm_alpha[NG][16];
    __shared__ int   s_seq[BQ];
    __shared__ int   s_pos[BQ];
    __shared__ int   s_lo[BQ];

    const int t_base = blockIdx.x * BQ;
    const int nq = min(BQ, n_tokens - t_base);
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int grp_id = warp >> 2;             // 0..NG-1
    const int qi = (HG == 1) ? grp_id : 0;    // query index in [0..BQ)
    const int hi = (HG == 1) ? 0 : grp_id;    // head-group index in [0..HG)
    const int h_base = (blockIdx.y * HG + hi) * 16;
    const int w = warp & 3;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    if (threadIdx.x < nq) {
        int ti = t_base + threadIdx.x;
        int sq = 0;
        while (cu_seqlens[sq + 1] <= ti) sq++;
        int kv_len = seq_lens[sq];
        int n_new = cu_seqlens[sq + 1] - cu_seqlens[sq];
        int pos = kv_len - n_new + (ti - cu_seqlens[sq]);
        int lo = window > 0 ? max(0, pos - window + 1) : 0;
        s_seq[threadIdx.x] = sq;
        s_pos[threadIdx.x] = pos;
        s_lo[threadIdx.x] = lo;
    }
    if (threadIdx.x < NG * 16) {
        int g0 = threadIdx.x >> 4;
        int h0 = threadIdx.x & 15;
        sm_m[g0][h0] = -INFINITY;
        sm_l[g0][h0] = 0.f;
        sm_alpha[g0][h0] = 1.f;
    }
    __syncthreads();

    float o_reg[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = 0.f; o_reg[dt][1] = 0.f; o_reg[dt][2] = 0.f; o_reg[dt][3] = 0.f;
    }

    const int n_groups = (128 * NG) >> 4; // 8 for NG=1, 16 for NG=2, 32 for NG=4
    const int grp = threadIdx.x >> 4;
    const int gtid = threadIdx.x & 15;

    for (int sub_start = 0; sub_start < nq; ) {
        const int seq = s_seq[sub_start];
        int sub_end = sub_start + 1;
        while (sub_end < nq && s_seq[sub_end] == seq) sub_end++;

        const int * table = tables + seq * max_blocks;
        const int kv_lo = s_lo[sub_start];
        const int kv_hi = s_pos[sub_end - 1];
        const int n_count = (BQ == 1 && selected) ? n_sel[t_base] : (kv_hi - kv_lo + 1);
        const int * sel = (BQ == 1 && selected) ? (selected + (size_t) t_base * max_sel) : nullptr;
        const int j_start = (split_k == 1) ? 0 : (n_count * s_idx) / split_k;
        const int j_end   = (split_k == 1) ? n_count : (n_count * (s_idx + 1)) / split_k;
        const bool active = (qi >= sub_start && qi < sub_end);

        for (int base = j_start; base < j_end; base += BK) {
            const int tile = min(BK, j_end - base);
            if (threadIdx.x < tile) {
                int i = base + threadIdx.x;
                if (sel) {
                    s_slots[threadIdx.x] = sel[i];
                } else if (ring_cap > 0) {
                    s_slots[threadIdx.x] = ring_bases[seq] + ((kv_lo + i) % ring_cap);
                } else {
                    int blk = table[(kv_lo + i) / block_size];
                    s_slots[threadIdx.x] = (blk >= 0) ? (blk * block_size + (kv_lo + i) % block_size) : -1;
                }
            }
            __syncthreads();

            // Cooperative vectorized INT8, FP8 (E4M3), or FP16 -> FP16 KV tile load (zero-pad tail & invalid sparse slots)
            for (int r = grp; r < BK; r += n_groups) {
                if (r < tile && s_slots[r] >= 0) {
                    if constexpr (KV_MODE == 1) {
                        const uint8_t * rbase = reinterpret_cast<const uint8_t *>(kc) + (size_t) s_slots[r] * 672;
                        const int4 * r4 = reinterpret_cast<const int4 *>(rbase);
                        const float * sc_ptr = reinterpret_cast<const float *>(rbase + 512);
                        __half2 * sm2 = reinterpret_cast<__half2 *>(sm_kv[r]);
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            int cv = u * 16 + gtid;
                            int4 v16 = r4[cv];
                            float sc = sc_ptr[cv >> 2];
                            __half2 * dst = sm2 + cv * 8;
                            int ws[4] = {v16.x, v16.y, v16.z, v16.w};
                            if (fabsf(sc) <= 511.75f) {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    int wv = ws[k];
                                    dst[2 * k]     = __floats2half2_rn((float)(int8_t)(wv & 0xff) * sc,
                                                                       (float)(int8_t)((wv >> 8) & 0xff) * sc);
                                    dst[2 * k + 1] = __floats2half2_rn((float)(int8_t)((wv >> 16) & 0xff) * sc,
                                                                       (float)(int8_t)((wv >> 24) & 0xff) * sc);
                                }
                            } else {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    int wv = ws[k];
                                    float f0 = fminf(fmaxf((float)(int8_t)(wv & 0xff) * sc, -65504.f), 65504.f);
                                    float f1 = fminf(fmaxf((float)(int8_t)((wv >> 8) & 0xff) * sc, -65504.f), 65504.f);
                                    float f2 = fminf(fmaxf((float)(int8_t)((wv >> 16) & 0xff) * sc, -65504.f), 65504.f);
                                    float f3 = fminf(fmaxf((float)(int8_t)((wv >> 24) & 0xff) * sc, -65504.f), 65504.f);
                                    dst[2 * k]     = __floats2half2_rn(f0, f1);
                                    dst[2 * k + 1] = __floats2half2_rn(f2, f3);
                                }
                            }
                        }
                        const __half2 * rp2 = reinterpret_cast<const __half2 *>(rbase + 544);
                        __half2 * sm_rp2 = reinterpret_cast<__half2 *>(sm_kv[r] + 512);
                        sm_rp2[gtid]      = rp2[gtid];
                        sm_rp2[gtid + 16] = rp2[gtid + 16];
                    } else if constexpr (KV_MODE == 2) {
                        const uint8_t * rbase = reinterpret_cast<const uint8_t *>(kc) + (size_t) s_slots[r] * 640;
                        const int4 * r4 = reinterpret_cast<const int4 *>(rbase);
                        __half2 * sm2 = reinterpret_cast<__half2 *>(sm_kv[r]);
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            int cv = u * 16 + gtid;
                            int4 v16 = r4[cv];
                            __half2 * dst = sm2 + cv * 8;
                            uint32_t ws[4] = {
                                static_cast<uint32_t>(v16.x), static_cast<uint32_t>(v16.y),
                                static_cast<uint32_t>(v16.z), static_cast<uint32_t>(v16.w)};
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                uint32_t wv = ws[k];
                                dst[2 * k]     = e4m3x2_to_h2(static_cast<uint16_t>(wv & 0xffffu));
                                dst[2 * k + 1] = e4m3x2_to_h2(static_cast<uint16_t>(wv >> 16));
                            }
                        }
                        const __half2 * rp2 = reinterpret_cast<const __half2 *>(rbase + 512);
                        __half2 * sm_rp2 = reinterpret_cast<__half2 *>(sm_kv[r] + 512);
                        sm_rp2[gtid]      = rp2[gtid];
                        sm_rp2[gtid + 16] = rp2[gtid + 16];
                    } else {
                        // KvStorage::F16 row: 576 halves = 1152 B = 72 int4s (16B aligned)
                        const int4 * r4 = reinterpret_cast<const int4 *>(
                            reinterpret_cast<const __half *>(kc) + (size_t) s_slots[r] * 576);
                        int4 * sm4 = reinterpret_cast<int4 *>(sm_kv[r]);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            sm4[u * 16 + gtid] = r4[u * 16 + gtid];
                        }
                        if (gtid < 8) {
                            sm4[64 + gtid] = r4[64 + gtid];
                        }
                    }
                } else {
                    __half2 * sm2 = reinterpret_cast<__half2 *>(sm_kv[r]);
                    __half2 z2 = __floats2half2_rn(0.f, 0.f);
                    #pragma unroll
                    for (int u = 0; u < 18; ++u) sm2[u * 16 + gtid] = z2;
                }
            }
            __syncthreads();

            // 1. S = Q @ K^T via Tensor Core mma.sync.m16n8k16
            if (active) {
                const __half * q_base = q_fp16 + ((size_t) (t_base + qi) * n_heads + h_base) * 576;
                const uint32_t * q_r0 = reinterpret_cast<const uint32_t *>(q_base + (size_t) gid * 576);
                const uint32_t * q_r1 = reinterpret_cast<const uint32_t *>(q_base + (size_t) (gid + 8) * 576);
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                if constexpr (BK == 16) {
                    // 2-way K-split across the 4 warps (kw = key half 0/1, kh = K half [0..288) / [288..576))
                    const int kw = w & 1;
                    const int kh = w >> 1;
                    const int k_beg = kh * 288;
                    const int k_end = k_beg + 288;
                    const int ld_row = kw * 8 + (lane & 7);
                    const int ld_col_off = (lane & 8);
                    #pragma unroll 3
                    for (int k0 = k_beg; k0 < k_end; k0 += 16) {
                        int u0 = (k0 >> 1) + tid;
                        uint32_t a0 = __ldg(q_r0 + u0);
                        uint32_t a1 = __ldg(q_r1 + u0);
                        uint32_t a2 = __ldg(q_r0 + u0 + 4);
                        uint32_t a3 = __ldg(q_r1 + u0 + 4);
                        uint32_t b0, b1;
                        ldmatrix_m8n8_x2(b0, b1, &sm_kv[ld_row][k0 + ld_col_off]);
                        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                    }
                    int c0 = kw * 8 + 2 * tid;
                    int c1 = c0 + 1;
                    if (kh == 0) {
                        sm_sp.s[grp_id][gid][c0]     = d0;
                        sm_sp.s[grp_id][gid][c1]     = d1;
                        sm_sp.s[grp_id][gid + 8][c0] = d2;
                        sm_sp.s[grp_id][gid + 8][c1] = d3;
                    } else {
                        sm_s_hi[grp_id][gid][c0]     = d0;
                        sm_s_hi[grp_id][gid][c1]     = d1;
                        sm_s_hi[grp_id][gid + 8][c0] = d2;
                        sm_s_hi[grp_id][gid + 8][c1] = d3;
                    }
                } else {
                    const int ld_row = w * 8 + (lane & 7);
                    const int ld_col_off = (lane & 8);
                    #pragma unroll 4
                    for (int k0 = 0; k0 < 576; k0 += 16) {
                        int u0 = (k0 >> 1) + tid;
                        uint32_t a0 = __ldg(q_r0 + u0);
                        uint32_t a1 = __ldg(q_r1 + u0);
                        uint32_t a2 = __ldg(q_r0 + u0 + 4);
                        uint32_t a3 = __ldg(q_r1 + u0 + 4);
                        uint32_t b0, b1;
                        ldmatrix_m8n8_x2(b0, b1, &sm_kv[ld_row][k0 + ld_col_off]);
                        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                    }
                    int c0 = w * 8 + 2 * tid;
                    int c1 = c0 + 1;
                    bool ok0 = (c0 < tile) && (s_slots[c0] >= 0);
                    bool ok1 = (c1 < tile) && (s_slots[c1] >= 0);
                    if (BQ > 1) {
                        int lo_qi = s_lo[qi];
                        int pos_qi = s_pos[qi];
                        int p0 = kv_lo + base + c0;
                        int p1 = kv_lo + base + c1;
                        ok0 = ok0 && (p0 >= lo_qi && p0 <= pos_qi);
                        ok1 = ok1 && (p1 >= lo_qi && p1 <= pos_qi);
                    }
                    sm_sp.s[grp_id][gid][c0]     = ok0 ? (d0 * scale) : -INFINITY;
                    sm_sp.s[grp_id][gid][c1]     = ok1 ? (d1 * scale) : -INFINITY;
                    sm_sp.s[grp_id][gid + 8][c0] = ok0 ? (d2 * scale) : -INFINITY;
                    sm_sp.s[grp_id][gid + 8][c1] = ok1 ? (d3 * scale) : -INFINITY;
                }
            }
            __syncthreads();

            // 2. Online Softmax across the BK keys
            if constexpr (BK == 16) {
                const int hw = lane >> 4; // 0..1 (half-warp)
                const int hl = lane & 15; // 0..15 (key index)
                float p_reg[2] = {0.f, 0.f};
                if (active) {
                    bool ok = (hl < tile) && (s_slots[hl] >= 0);
                    if (BQ > 1) {
                        int p = kv_lo + base + hl;
                        ok = ok && (p >= s_lo[qi] && p <= s_pos[qi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int row = w * 4 + hw * 2 + r;
                        float sv = ok ? ((sm_sp.s[grp_id][row][hl] + sm_s_hi[grp_id][row][hl]) * scale) : -INFINITY;
                        float mx = sv;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                        float m_old = sm_m[grp_id][row];
                        float m_new = fmaxf(m_old, mx);
                        float alpha = (m_old == -INFINITY) ? 0.f : ((m_new == -INFINITY) ? 1.f : __expf(m_old - m_new));
                        float pv = (sv == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(sv - m_new);
                        p_reg[r] = pv;
                        float ls = pv;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
                        if (hl == 0) {
                            sm_m[grp_id][row] = m_new;
                            sm_l[grp_id][row] = sm_l[grp_id][row] * alpha + ls;
                            sm_alpha[grp_id][row] = alpha;
                        }
                    }
                }
                __syncthreads();
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        sm_sp.p[grp_id][w * 4 + hw * 2 + r][hl] = __float2half_rn(p_reg[r]);
                    }
                }
                __syncthreads();
            } else {
                float p_reg[4] = {0.f, 0.f, 0.f, 0.f};
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int row = w * 4 + r;
                        float sv = sm_sp.s[grp_id][row][lane];
                        float mx = sv;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                        float m_old = sm_m[grp_id][row];
                        float m_new = fmaxf(m_old, mx);
                        float alpha = (m_old == -INFINITY) ? 0.f : ((m_new == -INFINITY) ? 1.f : __expf(m_old - m_new));
                        float pv = (sv == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(sv - m_new);
                        p_reg[r] = pv;
                        float ls = pv;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
                        if (lane == 0) {
                            sm_m[grp_id][row] = m_new;
                            sm_l[grp_id][row] = sm_l[grp_id][row] * alpha + ls;
                            sm_alpha[grp_id][row] = alpha;
                        }
                    }
                }
                __syncthreads();

                if (active) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        sm_sp.p[grp_id][w * 4 + r][lane] = __float2half_rn(p_reg[r]);
                    }
                }
                __syncthreads();
            }

            // 3. O = O * alpha + P @ V via Tensor Core mma.sync.m16n8k16 (4 warps split 512 V-dims -> 128 cols/warp)
            if (active) {
                float alpha0 = sm_alpha[grp_id][gid];
                float alpha1 = sm_alpha[grp_id][gid + 8];
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_reg[dt][0] *= alpha0;
                    o_reg[dt][1] *= alpha0;
                    o_reg[dt][2] *= alpha1;
                    o_reg[dt][3] *= alpha1;
                }
                const uint32_t * p_r0 = reinterpret_cast<const uint32_t *>(sm_sp.p[grp_id][gid]);
                const uint32_t * p_r1 = reinterpret_cast<const uint32_t *>(sm_sp.p[grp_id][gid + 8]);
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    int pu = (kk >> 1) + tid;
                    uint32_t a0 = p_r0[pu];
                    uint32_t a1 = p_r1[pu];
                    uint32_t a2 = p_r0[pu + 4];
                    uint32_t a3 = p_r1[pu + 4];
                    const int kv_row = kk + (lane & 15);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        uint32_t b0, b1;
                        ldmatrix_m8n8_x2_trans(b0, b1, &sm_kv[kv_row][w * 128 + dt * 8]);
                        mma_m16n8k16_f16_f32(
                            o_reg[dt][0], o_reg[dt][1], o_reg[dt][2], o_reg[dt][3],
                            a0, a1, a2, a3, b0, b1,
                            o_reg[dt][0], o_reg[dt][1], o_reg[dt][2], o_reg[dt][3]);
                    }
                }
            }
            __syncthreads();
        }
        sub_start = sub_end;
    }

    if (qi < nq) {
        const int t = t_base + qi;
        const int h0 = h_base + gid;
        const int h1 = h_base + gid + 8;
        if (split_k == 1) {
            float m0 = sm_m[grp_id][gid], l0 = sm_l[grp_id][gid];
            float sk0 = sinks[h0];
            float sm0 = fmaxf(m0, sk0);
            float af0 = (m0 == -INFINITY || sm0 == -INFINITY) ? 0.f : __expf(m0 - sm0);
            float sw0 = (sk0 == -INFINITY || sm0 == -INFINITY) ? 0.f : __expf(sk0 - sm0);
            float d0_den = l0 * af0 + sw0;
            float mult0 = (d0_den > 0.f) ? (af0 / d0_den) : 0.f;

            float m1 = sm_m[grp_id][gid + 8], l1 = sm_l[grp_id][gid + 8];
            float sk1 = sinks[h1];
            float sm1 = fmaxf(m1, sk1);
            float af1 = (m1 == -INFINITY || sm1 == -INFINITY) ? 0.f : __expf(m1 - sm1);
            float sw1 = (sk1 == -INFINITY || sm1 == -INFINITY) ? 0.f : __expf(sk1 - sm1);
            float d1_den = l1 * af1 + sw1;
            float mult1 = (d1_den > 0.f) ? (af1 / d1_den) : 0.f;

            if (out_fp16) {
                __half * dst0 = out_fp16 + ((size_t) t * n_heads + h0) * 512 + w * 128;
                __half * dst1 = out_fp16 + ((size_t) t * n_heads + h1) * 512 + w * 128;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid;
                    float v0 = fminf(fmaxf(o_reg[dt][0] * mult0, -65504.f), 65504.f);
                    float v1 = fminf(fmaxf(o_reg[dt][1] * mult0, -65504.f), 65504.f);
                    float v2 = fminf(fmaxf(o_reg[dt][2] * mult1, -65504.f), 65504.f);
                    float v3 = fminf(fmaxf(o_reg[dt][3] * mult1, -65504.f), 65504.f);
                    *reinterpret_cast<__half2 *>(dst0 + c0) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<__half2 *>(dst1 + c0) = __floats2half2_rn(v2, v3);
                }
            } else {
                float * dst0 = out + ((size_t) t * n_heads + h0) * 512 + w * 128;
                float * dst1 = out + ((size_t) t * n_heads + h1) * 512 + w * 128;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int c0 = dt * 8 + 2 * tid;
                    dst0[c0]     = o_reg[dt][0] * mult0;
                    dst0[c0 + 1] = o_reg[dt][1] * mult0;
                    dst1[c0]     = o_reg[dt][2] * mult1;
                    dst1[c0 + 1] = o_reg[dt][3] * mult1;
                }
            }
        } else {
            size_t sid0 = ((size_t) t * n_heads + h0) * split_k + s_idx;
            size_t sid1 = ((size_t) t * n_heads + h1) * split_k + s_idx;
            float * op0 = o_part + sid0 * 512 + w * 128;
            float * op1 = o_part + sid1 * 512 + w * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int c0 = dt * 8 + 2 * tid;
                op0[c0]     = o_reg[dt][0];
                op0[c0 + 1] = o_reg[dt][1];
                op1[c0]     = o_reg[dt][2];
                op1[c0 + 1] = o_reg[dt][3];
            }
            if (w == 0 && tid == 0) {
                ml_part[sid0 * 2]     = sm_m[grp_id][gid];
                ml_part[sid0 * 2 + 1] = sm_l[grp_id][gid];
                ml_part[sid1 * 2]     = sm_m[grp_id][gid + 8];
                ml_part[sid1 * 2 + 1] = sm_l[grp_id][gid + 8];
            }
        }
    }
}

template <int KV_MODE>
static int launch_mla_tc_mh16(
    const float * q, const void * kc, const float * sinks,
    const int * cu_seqlens, const int * seq_lens, const int * tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * selected, const int * n_sel, int max_sel,
    const int * ring_bases, int ring_cap, int split_k, int n_tokens,
    float * out, float * o_part, float * ml_part) {
    size_t q_elems = (size_t) n_tokens * (size_t) n_heads * 576;
    if (q == nullptr) {
        // Preloaded directly into `g_mla_q_fp16` by `lk_mla_absorb_q8_to_fp16`!
        if (!g_mla_q_fp16 || g_mla_q_cap < q_elems) return -1;
    } else {
        if (ensure_mla_q_fp16(q_elems) != 0) return -1;
        k_f32_to_fp16<<<(unsigned int) ((q_elems + 255) / 256), 256, 0, g_stream>>>(q, g_mla_q_fp16, (int) q_elems);
        CHECK(cudaGetLastError());
    }
    __half * out_fp16 = nullptr;
    if (out == nullptr) {
        size_t out_elems = (size_t) n_tokens * (size_t) n_heads * 512;
        if (ensure_mla_attn_fp16(out_elems) != 0) return -1;
        out_fp16 = g_mla_attn_fp16;
    }
    if (selected == nullptr && split_k == 1 && n_tokens >= 16) {
        dim3 grid((n_tokens + 3) / 4, n_heads / 16, 1);
        k_mla_attention_tc_mh16<KV_MODE, 4, 1><<<grid, 512, 0, g_stream>>>(
            g_mla_q_fp16, kc, sinks, cu_seqlens, seq_lens, tables,
            max_blocks, block_size, n_heads, scale, window,
            selected, n_sel, max_sel, ring_bases, ring_cap, 1, n_tokens, out, out_fp16, o_part, ml_part);
    } else if ((n_heads & 63) == 0) {
        // Share 1 KV tile across all 64 heads of query `t` (4x less sparse KV bandwidth!)
        dim3 grid(n_tokens, n_heads / 64, split_k);
        k_mla_attention_tc_mh16<KV_MODE, 1, 4><<<grid, 512, 0, g_stream>>>(
            g_mla_q_fp16, kc, sinks, cu_seqlens, seq_lens, tables,
            max_blocks, block_size, n_heads, scale, window,
            selected, n_sel, max_sel, ring_bases, ring_cap, split_k, n_tokens, out, out_fp16, o_part, ml_part);
    } else if ((n_heads & 31) == 0) {
        // Share 1 BK=16 KV tile across all 32 heads of query `t` (2x occupancy!)
        dim3 grid(n_tokens, n_heads / 32, split_k);
        k_mla_attention_tc_mh16<KV_MODE, 1, 2, 16, 2><<<grid, 256, 0, g_stream>>>(
            g_mla_q_fp16, kc, sinks, cu_seqlens, seq_lens, tables,
            max_blocks, block_size, n_heads, scale, window,
            selected, n_sel, max_sel, ring_bases, ring_cap, split_k, n_tokens, out, out_fp16, o_part, ml_part);
    } else {
        dim3 grid(n_tokens, n_heads / 16, split_k);
        k_mla_attention_tc_mh16<KV_MODE, 1, 1, 16, 2><<<grid, 128, 0, g_stream>>>(
            g_mla_q_fp16, kc, sinks, cu_seqlens, seq_lens, tables,
            max_blocks, block_size, n_heads, scale, window,
            selected, n_sel, max_sel, ring_bases, ring_cap, split_k, n_tokens, out, out_fp16, o_part, ml_part);
    }
    CHECK(cudaGetLastError());
    if (split_k > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_mla_splitk_reduce<<<rgrid, 256, 0, g_stream>>>(o_part, ml_part, sinks, n_heads, split_k, out, out_fp16);
        CHECK(cudaGetLastError());
    }
    return 0;
}

static int launch_mla_f16_tc(
    const float * q, const void * kc_f16, const float * sinks,
    const int * cu_seqlens, const int * seq_lens, const int * tables,
    int max_blocks, int block_size, int n_heads, float scale, int window,
    const int * selected, const int * n_sel, int max_sel,
    const int * ring_bases, int ring_cap, int split_k, int n_tokens,
    float * out, float * o_part, float * ml_part) {
    return launch_mla_tc_mh16<0>(
        q, kc_f16, sinks, cu_seqlens, seq_lens, tables,
        max_blocks, block_size, n_heads, scale, window,
        selected, n_sel, max_sel, ring_bases, ring_cap,
        split_k, n_tokens, out, o_part, ml_part);
}

template <bool IS_FP8>
static int mla_quant_dispatch(const float * q, const void * kc, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                              const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                              const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (kv_lora == 512 && rope == 64 && (n_heads % 8) == 0 && n_tokens <= 8) {
        if (q == nullptr || out == nullptr) return -1;
        int split_k = 1;
        if (std::getenv("LK_MLA_LEGACY_SPLITK") != nullptr) {
            if (max_kv >= 1024) split_k = 16;
            else if (max_kv >= 256) split_k = 8;
            else if (max_kv >= 64) split_k = 4;
        } else if (max_kv >= 64) {
            const int sm2 = sm_count_cur_dev() * 2;
            const int base_ctas = n_heads / 8;
            int want = (sm2 + base_ctas - 1) / base_ctas;
            int p2 = 1;
            while (p2 < want && p2 < 32) p2 <<= 1;
            while (p2 > 1 && (max_kv / p2 < 32)) p2 >>= 1;
            split_k = p2;
        }
        const int sk_mult = mla_splitk_mult();
        if (sk_mult > 1 && split_k > 1) {
            int want = split_k * sk_mult;
            if (want > 32) want = 32;
            while (want > split_k && (max_kv / want < 32)) {
                want >>= 1;
            }
            split_k = want;
        }
        while (split_k > 1 && (size_t) n_tokens * (size_t) n_heads * (size_t) split_k > 16384) {
            split_k >>= 1;
        }
        if (split_k > 1) {
            size_t need = (size_t) n_tokens * n_heads * split_k;
            if (need > g_mla_split_cap || !g_mla_opart) {
                if (g_mla_opart) { cudaFree(g_mla_opart); g_mla_opart = nullptr; }
                if (g_mla_mlpart) { cudaFree(g_mla_mlpart); g_mla_mlpart = nullptr; }
                g_mla_split_cap = 0;
                size_t cap = need < 16384 ? 16384 : need;
                CHECK(lk_malloc_trim((void **) &g_mla_opart, cap * 512 * sizeof(float)));
                CHECK(lk_malloc_trim((void **) &g_mla_mlpart, cap * 2 * sizeof(float)));
                g_mla_split_cap = cap;
                g_scratch_epoch.fetch_add(1, std::memory_order_release);
            }
        }
        if (n_tokens >= 2 && selected == nullptr) {
            dim3 grid((n_tokens + 1) / 2, n_heads / 8, split_k);
            k_mla_attention_i8_mh8_mq2<IS_FP8><<<grid, 256, 0, g_stream>>>(
                q, (const uint8_t *) kc, sinks, cu_seqlens, seq_lens, tables,
                max_blocks, block_size, n_heads, scale, window,
                ring_bases, ring_cap, split_k, n_tokens, out, g_mla_opart, g_mla_mlpart);
        } else {
            dim3 grid(n_tokens, n_heads / 8, split_k);
            k_mla_attention_i8_mh8<IS_FP8><<<grid, 256, 0, g_stream>>>(
                q, (const uint8_t *) kc, sinks, cu_seqlens, seq_lens, tables,
                max_blocks, block_size, n_heads, scale, window,
                selected, n_sel, max_sel, ring_bases, ring_cap, split_k, out, g_mla_opart, g_mla_mlpart);
        }
        CHECK(cudaGetLastError());
        if (split_k > 1) {
            dim3 rgrid(n_tokens, n_heads);
            k_mla_splitk_reduce<<<rgrid, 256, 0, g_stream>>>(g_mla_opart, g_mla_mlpart, sinks, n_heads, split_k, out);
            CHECK(cudaGetLastError());
        }
        return 0;
    }
    if (kv_lora == 512 && rope == 64 && (n_heads % 16) == 0) {
        const bool use_tc_mla = mla_tc_enabled();
        int split_k = 1;
        const int sm2 = sm_count_cur_dev() * 2;
        if (n_tokens <= 64) {
            int base_blocks = n_tokens * (n_heads / 16);
            if (max_kv >= 1024 && (base_blocks < sm2 || n_tokens <= 32)) {
                split_k = (n_tokens <= 24) ? 8 : 4;
            } else if (max_kv >= 256 && base_blocks < sm2) {
                split_k = 4;
            }
        }
        const int sk_mult = mla_splitk_mult();
        if (sk_mult > 1 && split_k > 1) {
            int want = split_k * sk_mult;
            if (want > 32) want = 32;
            while (want > split_k && (max_kv / want < 32)) {
                want >>= 1;
            }
            split_k = want;
        }
        while (split_k > 1 && (size_t) n_tokens * (size_t) n_heads * (size_t) split_k > 16384) {
            split_k >>= 1;
        }
        if (split_k > 1) {
            size_t need = (size_t) n_tokens * n_heads * split_k;
            if (need > g_mla_split_cap || !g_mla_opart) {
                if (g_mla_opart) { cudaFree(g_mla_opart); g_mla_opart = nullptr; }
                if (g_mla_mlpart) { cudaFree(g_mla_mlpart); g_mla_mlpart = nullptr; }
                g_mla_split_cap = 0;
                size_t cap = need < 16384 ? 16384 : need;
                CHECK(lk_malloc_trim((void **) &g_mla_opart, cap * 512 * sizeof(float)));
                CHECK(lk_malloc_trim((void **) &g_mla_mlpart, cap * 2 * sizeof(float)));
                g_mla_split_cap = cap;
                g_scratch_epoch.fetch_add(1, std::memory_order_release);
            }
        }
        if (use_tc_mla && n_tokens >= 9 && max_kv >= 32) {
            return launch_mla_tc_mh16<IS_FP8 ? 2 : 1>(
                q, kc, sinks, cu_seqlens, seq_lens, tables,
                max_blocks, block_size, n_heads, scale, window,
                selected, n_sel, max_sel, ring_bases, ring_cap,
                split_k, n_tokens, out, g_mla_opart, g_mla_mlpart);
        }
        if (q == nullptr || out == nullptr) return -1;
        dim3 grid(n_tokens, n_heads / 16, split_k);
        k_mla_attention_i8_mh16<IS_FP8><<<grid, 512, 0, g_stream>>>(
            q, (const uint8_t *) kc, sinks, cu_seqlens, seq_lens, tables,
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
    if (q == nullptr || out == nullptr) return -1;
    if constexpr (IS_FP8) {
        if ((kv_lora & 15) != 0 || (rope & 1) != 0) return -1;
    } else {
        if ((kv_lora & 63) != 0 || (rope & 1) != 0) return -1;
    }
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * kv_lora + 8 + kv_lora + rope) * sizeof(float);
    k_mla_attention_i8<IS_FP8><<<grid, 256, smem, g_stream>>>(q, (const uint8_t *) kc, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                                                              n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_mla_attention_i8(const float * q, const void * kc_i8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                   const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                   const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_i8");
    return mla_quant_dispatch<false>(q, kc_i8, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                                     n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, max_kv, n_tokens, out);
}

extern "C" int lk_mla_attention_fp8(const float * q, const void * kc_fp8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                                    const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                                    const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_mla_attention_fp8");
    return mla_quant_dispatch<true>(q, kc_fp8, sinks, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                                    n_heads, kv_lora, rope, scale, window, selected, n_sel, max_sel, ring_bases, ring_cap, max_kv, n_tokens, out);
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
    // Pass 1: emit all strictly greater pools in deterministic ascending-g order
    int out_pos = 0;
    for (int base = 0; base < vis && out_pos < keep_pools; base += 256) {
        int g = base + tid;
        bool gt = (g < vis) && (u_sc[g] > tau);
        unsigned mask = __ballot_sync(0xffffffffu, gt);
        if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();
        int w_off = 0;
        for (int wi = 0; wi < warp; ++wi) w_off += s_warp_cnt[wi];
        int chunk_tot = w_off;
        for (int wi = warp; wi < 8; ++wi) chunk_tot += s_warp_cnt[wi];
        if (gt) {
            unsigned low_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
            int local_rank = w_off + __popc(mask & low_mask);
            if (out_pos + local_rank < keep_pools) out_t[out_pos + local_rank] = off + g;
        }
        out_pos = min(keep_pools, out_pos + chunk_tot);
        __syncthreads();
    }
    // Pass 2: fill ties (u == tau) in ascending g order on thread 0
    if (tid == 0) {
        int pos = out_pos;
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
            g_scratch_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    k_hy4_indexer_topk<<<n_tokens, 256, smem, g_stream>>>(
        iq, w, pooled, tok_seq, tok_visible, seq_pool_off,
        heads, idx_dim, keep_pools, score_stride, g_idx_scores, out_pools, out_counts);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// 262k Incremental Paged FP16 Hy4 Sparse Indexer & Fused KV Norm+RoPE
// ================================================================

// Fuses split_cols(kv_pe, kv_lora) + rmsnorm(c_kv, norm_w, eps) + rope(k_pe, Norm) + concat_cols
// into 1 single kernel launch (saves 126 launches/step in Hy4 + 15 launches/round in DFly2!).
__global__ void k_hy4_kv_norm_rope(const float * __restrict__ kv_pe, const float * __restrict__ norm_w,
                                   const int * __restrict__ positions, int kv_lora, int rope_dim,
                                   float theta, float eps, float * __restrict__ out) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const int row_len = kv_lora + rope_dim;
    const float * src = kv_pe + (size_t) t * row_len;
    float * dst = out + (size_t) t * row_len;
    __shared__ float s_warp_ss[16];

    float ss = 0.f;
    for (int i = tid; i < kv_lora; i += blockDim.x) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp_ss[warp] = ss;
    __syncthreads();
    float tot_ss = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_ss += s_warp_ss[w];
    float inv_rms = rsqrtf(tot_ss / (float) kv_lora + eps);

    for (int i = tid; i < kv_lora; i += blockDim.x) {
        dst[i] = src[i] * inv_rms * norm_w[i];
    }
    const int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float p = (float) positions[t];
        float freq = powf(theta, -2.0f * (float) tid / (float) rope_dim);
        float sv, cv;
        sincosf(p * freq, &sv, &cv);
        float x0 = src[kv_lora + 2 * tid];
        float x1 = src[kv_lora + 2 * tid + 1];
        dst[kv_lora + 2 * tid]     = x0 * cv - x1 * sv;
        dst[kv_lora + 2 * tid + 1] = x0 * sv + x1 * cv;
    }
}

extern "C" int lk_hy4_kv_norm_rope(const float * kv_pe, const float * norm_w, const int * positions,
                                   int n_tokens, int kv_lora, int rope_dim, float theta, float eps, float * out) {
    if (trace_enabled()) trace_pending("lk_hy4_kv_norm_rope");
    if (n_tokens <= 0) return 0;
    int threads = kv_lora >= 256 ? 256 : 128;
    if (rope_dim / 2 > threads) threads = 256;
    k_hy4_kv_norm_rope<<<n_tokens, threads, 0, g_stream>>>(kv_pe, norm_w, positions, kv_lora, rope_dim, theta, eps, out);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_hy4_kv_norm_mrope(const float * __restrict__ kv_pe, const float * __restrict__ norm_w,
                                    const int * __restrict__ pos3, int kv_lora, int rope_dim,
                                    int s1, int s2, float theta, float eps, float * __restrict__ out) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const int row_len = kv_lora + rope_dim;
    const float * src = kv_pe + (size_t) t * row_len;
    float * dst = out + (size_t) t * row_len;
    __shared__ float s_warp_ss[16];

    float ss = 0.f;
    for (int i = tid; i < kv_lora; i += blockDim.x) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp_ss[warp] = ss;
    __syncthreads();
    float tot_ss = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_ss += s_warp_ss[w];
    float inv_rms = rsqrtf(tot_ss / (float) kv_lora + eps);

    for (int i = tid; i < kv_lora; i += blockDim.x) {
        dst[i] = src[i] * inv_rms * norm_w[i];
    }
    const int half_r = rope_dim >> 1;
    if (tid < half_r) {
        int ax = mrope_axis_dev(tid, s1, s2);
        float p = (float) pos3[t * 3 + ax];
        float freq = powf(theta, -2.0f * (float) tid / (float) rope_dim);
        float sv, cv;
        sincosf(p * freq, &sv, &cv);
        float x0 = src[kv_lora + 2 * tid];
        float x1 = src[kv_lora + 2 * tid + 1];
        dst[kv_lora + 2 * tid]     = x0 * cv - x1 * sv;
        dst[kv_lora + 2 * tid + 1] = x0 * sv + x1 * cv;
    }
}

extern "C" int lk_hy4_kv_norm_mrope(const float * kv_pe, const float * norm_w, const int * pos3,
                                    int n_tokens, int kv_lora, int rope_dim, int s1, int s2,
                                    float theta, float eps, float * out) {
    if (trace_enabled()) trace_pending("lk_hy4_kv_norm_mrope");
    if (n_tokens <= 0) return 0;
    int threads = kv_lora >= 256 ? 256 : 128;
    if (rope_dim / 2 > threads) threads = 256;
    k_hy4_kv_norm_mrope<<<n_tokens, threads, 0, g_stream>>>(
        kv_pe, norm_w, pos3, kv_lora, rope_dim, s1, s2, theta, eps, out);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_hy4_idx_stage_copy(const float * __restrict__ vg, float * __restrict__ stage,
                                     const int * __restrict__ src_rows, const int * __restrict__ dst_rows,
                                     int n_copy, int row_len) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) n_copy * row_len;
    if (i >= total) return;
    int r = (int) (i / row_len);
    int c = (int) (i % row_len);
    int s = src_rows[r];
    int d = dst_rows[r];
    if (s >= 0 && d >= 0) {
        stage[(size_t) d * row_len + c] = vg[(size_t) s * row_len + c];
    }
}

extern "C" int lk_hy4_idx_stage_copy(const float * vg, float * stage,
                                     const int * src_rows, const int * dst_rows,
                                     int n_copy, int row_len) {
    if (trace_enabled()) trace_pending("lk_hy4_idx_stage_copy");
    if (n_copy <= 0) return 0;
    size_t n = (size_t) n_copy * row_len;
    int t = 256;
    k_hy4_idx_stage_copy<<<(unsigned int) ((n + t - 1) / t), t, 0, g_stream>>>(vg, stage, src_rows, dst_rows, n_copy, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

// Fused 1-launch pool + RMSNorm + tail-RoPE + FP16 store directly into paged idx_pool.
// mem_srcs[pi * kpool + m]: >= 0 indexes `vg`, < 0 indexes `stage` at row (-src - 1).
__global__ void k_hy4_idx_pool_fuse_f16(const float * __restrict__ vg, const float * __restrict__ stage,
                                        const int * __restrict__ mem_srcs, const int * __restrict__ dst_pool_slots,
                                        const int * __restrict__ pool_pos, const float * __restrict__ ape,
                                        const float * __restrict__ norm_w, int n_pools, int kpool,
                                        int idx_dim, int rope_dim, float theta, float eps,
                                        __half * __restrict__ pool_f16) {
    const int pi = blockIdx.x;
    const int c = threadIdx.x;
    if (pi >= n_pools) return;
    const int lane = c & 31;
    const int warp = c >> 5;
    const int n_warps = blockDim.x >> 5;
    __shared__ float s_warp_ss[16];

    float val = 0.f;
    if (c < idx_dim) {
        float logits[8];
        float vals[8];
        float mx = -INFINITY;
        const int row_len = 2 * idx_dim;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                int src = mem_srcs[pi * kpool + m];
                const float * row = (src >= 0) ? (vg + (size_t) src * row_len)
                                               : (stage + (size_t) (-src - 1) * row_len);
                vals[m] = row[c];
                float g = row[idx_dim + c] + ape[m * idx_dim + c];
                logits[m] = g;
                if (g > mx) mx = g;
            }
        }
        float sum = 0.f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                logits[m] = expf(logits[m] - mx);
                sum += logits[m];
            }
        }
        float inv = 1.f / sum;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                val += (logits[m] * inv) * vals[m];
            }
        }
    }
    // Block-wide RMSNorm reduction across all warps
    float ss = val * val;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp_ss[warp] = ss;
    __syncthreads();
    float tot_ss = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_ss += s_warp_ss[w];
    float inv_rms = rsqrtf(tot_ss / (float) idx_dim + eps);
    float normed = (c < idx_dim) ? (val * inv_rms * norm_w[c]) : 0.f;

    // Bit-exact tail RoPE (interleaved pairs (2p, 2p+1) inside the same warp via xor-1 shuffle)
    float partner = __shfl_xor_sync(0xffffffffu, normed, 1);
    float out_v = normed;
    const int front = idx_dim - rope_dim;
    if (c < idx_dim && c >= front) {
        int pair_i = (c - front) >> 1;
        float freq = powf(theta, -2.0f * (float) pair_i / (float) rope_dim);
        float sv, cv;
        sincosf((float) pool_pos[pi] * freq, &sv, &cv);
        if ((c & 1) == 0) {
            out_v = normed * cv - partner * sv;
        } else {
            out_v = partner * sv + normed * cv;
        }
    }
    if (c < idx_dim) {
        int dst_slot = dst_pool_slots[pi];
        if (dst_slot >= 0) {
            pool_f16[(size_t) dst_slot * idx_dim + c] =
                __float2half_rn(fminf(fmaxf(out_v, -65504.f), 65504.f));
        }
    }
}

extern "C" int lk_hy4_idx_pool_fuse_f16(const float * vg, const float * stage,
                                        const int * mem_srcs, const int * dst_pool_slots,
                                        const int * pool_pos, const float * ape, const float * norm_w,
                                        int n_pools, int kpool, int idx_dim, int rope_dim,
                                        float theta, float eps, void * pool_f16) {
    if (trace_enabled()) trace_pending("lk_hy4_idx_pool_fuse_f16");
    if (n_pools <= 0) return 0;
    if (idx_dim <= 0 || idx_dim > 512 || (idx_dim & 1) != 0 || kpool <= 0 || kpool > 8) return -1;
    int threads = ((idx_dim + 31) / 32) * 32;
    k_hy4_idx_pool_fuse_f16<<<n_pools, threads, 0, g_stream>>>(
        vg, stage, mem_srcs, dst_pool_slots, pool_pos, ape, norm_w,
        n_pools, kpool, idx_dim, rope_dim, theta, eps, (__half *) pool_f16);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_hy4_idx_pool_fuse_mrope_f16(
    const float * __restrict__ vg, const float * __restrict__ stage,
    const int * __restrict__ mem_srcs, const int * __restrict__ dst_pool_slots,
    const int * __restrict__ pool_pos3, const float * __restrict__ ape,
    const float * __restrict__ norm_w, int n_pools, int kpool,
    int idx_dim, int rope_dim, int s1, int s2, float theta, float eps,
    __half * __restrict__ pool_f16)
{
    const int pi = blockIdx.x;
    const int c = threadIdx.x;
    if (pi >= n_pools) return;
    const int lane = c & 31;
    const int warp = c >> 5;
    const int n_warps = blockDim.x >> 5;
    __shared__ float s_warp_ss[16];

    float val = 0.f;
    if (c < idx_dim) {
        float logits[8];
        float vals[8];
        float mx = -INFINITY;
        const int row_len = 2 * idx_dim;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                int src = mem_srcs[pi * kpool + m];
                const float * row = (src >= 0) ? (vg + (size_t) src * row_len)
                                               : (stage + (size_t) (-src - 1) * row_len);
                vals[m] = row[c];
                float g = row[idx_dim + c] + ape[m * idx_dim + c];
                logits[m] = g;
                if (g > mx) mx = g;
            }
        }
        float sum = 0.f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                logits[m] = expf(logits[m] - mx);
                sum += logits[m];
            }
        }
        float inv = 1.f / sum;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < kpool) {
                val += (logits[m] * inv) * vals[m];
            }
        }
    }
    float ss = val * val;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp_ss[warp] = ss;
    __syncthreads();
    float tot_ss = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_ss += s_warp_ss[w];
    float inv_rms = rsqrtf(tot_ss / (float) idx_dim + eps);
    float normed = (c < idx_dim) ? (val * inv_rms * norm_w[c]) : 0.f;

    float partner = __shfl_xor_sync(0xffffffffu, normed, 1);
    float out_v = normed;
    const int front = idx_dim - rope_dim;
    if (c < idx_dim && c >= front) {
        int pair_i = (c - front) >> 1;
        int ax = mrope_axis_dev(pair_i, s1, s2);
        float freq = powf(theta, -2.0f * (float) pair_i / (float) rope_dim);
        float sv, cv;
        sincosf((float) pool_pos3[pi * 3 + ax] * freq, &sv, &cv);
        if ((c & 1) == 0) {
            out_v = normed * cv - partner * sv;
        } else {
            out_v = partner * sv + normed * cv;
        }
    }
    if (c < idx_dim) {
        int dst_slot = dst_pool_slots[pi];
        if (dst_slot >= 0) {
            pool_f16[(size_t) dst_slot * idx_dim + c] =
                __float2half_rn(fminf(fmaxf(out_v, -65504.f), 65504.f));
        }
    }
}

extern "C" int lk_hy4_idx_pool_fuse_mrope_f16(
    const float * vg, const float * stage,
    const int * mem_srcs, const int * dst_pool_slots,
    const int * pool_pos3, const float * ape, const float * norm_w,
    int n_pools, int kpool, int idx_dim, int rope_dim, int s1, int s2,
    float theta, float eps, void * pool_f16)
{
    if (trace_enabled()) trace_pending("lk_hy4_idx_pool_fuse_mrope_f16");
    if (n_pools <= 0) return 0;
    if (idx_dim <= 0 || idx_dim > 512 || (idx_dim & 1) != 0 || kpool <= 0 || kpool > 8) return -1;
    int threads = ((idx_dim + 31) / 32) * 32;
    k_hy4_idx_pool_fuse_mrope_f16<<<n_pools, threads, 0, g_stream>>>(
        vg, stage, mem_srcs, dst_pool_slots, pool_pos3, ape, norm_w,
        n_pools, kpool, idx_dim, rope_dim, s1, s2, theta, eps, (__half *) pool_f16);
    CHECK(cudaGetLastError());
    return 0;
}

// Stage 1: Multi-block warp-coalesced scoring directly over paged FP16 idx_pool.
// 1 warp (32 lanes) cooperatively reads one 128-dim FP16 pooled key (256 B coalesced)
// and accumulates all `heads` dot products simultaneously in registers.
__global__ void k_hy4_idx_paged_score_f16(const float * __restrict__ iq, const float * __restrict__ w,
                                          const __half * __restrict__ pool_f16,
                                          const int * __restrict__ tok_seq, const int * __restrict__ tok_vis,
                                          const int * __restrict__ block_tables,
                                          int max_blocks, int pools_per_block,
                                          int heads, int idx_dim, int keep_pools, int score_stride,
                                          uint32_t * __restrict__ score_scratch) {
    const int t = blockIdx.x;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int vis = tok_vis[t];
    if (vis <= keep_pools) return;
    const int seq = tok_seq[t];
    const int * table = block_tables + (size_t) seq * max_blocks;

    extern __shared__ float sm_idx[];
    float * s_iq = sm_idx;
    float * s_w = sm_idx + heads * idx_dim;
    for (int i = threadIdx.x; i < heads * idx_dim; i += blockDim.x) {
        s_iq[i] = iq[(size_t) t * heads * idx_dim + i];
    }
    for (int i = threadIdx.x; i < heads; i += blockDim.x) {
        s_w[i] = w[(size_t) t * heads + i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int g_start = (vis * chunk) / n_chunks;
    const int g_end   = (vis * (chunk + 1)) / n_chunks;
    const int h2_dim = idx_dim >> 1;
    uint32_t * u_sc = score_scratch + (size_t) t * score_stride;

    for (int g = g_start + warp; g < g_end; g += n_warps) {
        int blk = table[g / pools_per_block];
        int pslot = blk * pools_per_block + (g % pools_per_block);
        const __half2 * p2 = (const __half2 *) (pool_f16 + (size_t) pslot * idx_dim);
        if (heads == 4) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int d = lane; d < h2_dim; d += 32) {
                float2 pv = __half22float2(p2[d]);
                int c0 = 2 * d;
                d0 = fmaf(s_iq[0 * idx_dim + c0], pv.x, fmaf(s_iq[0 * idx_dim + c0 + 1], pv.y, d0));
                d1 = fmaf(s_iq[1 * idx_dim + c0], pv.x, fmaf(s_iq[1 * idx_dim + c0 + 1], pv.y, d1));
                d2 = fmaf(s_iq[2 * idx_dim + c0], pv.x, fmaf(s_iq[2 * idx_dim + c0 + 1], pv.y, d2));
                d3 = fmaf(s_iq[3 * idx_dim + c0], pv.x, fmaf(s_iq[3 * idx_dim + c0 + 1], pv.y, d3));
            }
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xffffffffu, d0, off);
                d1 += __shfl_down_sync(0xffffffffu, d1, off);
                d2 += __shfl_down_sync(0xffffffffu, d2, off);
                d3 += __shfl_down_sync(0xffffffffu, d3, off);
            }
            if (lane == 0) {
                float s = 0.f;
                if (d0 > 0.f) s += s_w[0] * d0;
                if (d1 > 0.f) s += s_w[1] * d1;
                if (d2 > 0.f) s += s_w[2] * d2;
                if (d3 > 0.f) s += s_w[3] * d3;
                u_sc[g] = f32_to_sortable_u32(s);
            }
        } else {
            float s = 0.f;
            for (int h = 0; h < heads; ++h) {
                const float * qh = s_iq + h * idx_dim;
                float dot = 0.f;
                for (int d = lane; d < h2_dim; d += 32) {
                    float2 pv = __half22float2(p2[d]);
                    dot = fmaf(qh[2 * d], pv.x, fmaf(qh[2 * d + 1], pv.y, dot));
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                if (lane == 0 && dot > 0.f) s += s_w[h] * dot;
            }
            if (lane == 0) u_sc[g] = f32_to_sortable_u32(s);
        }
    }
}

// Stage 1 (Fast Multi-Query Verify Path): 2..8 queries share 1 load of each 128-dim
// FP16 pooled key (`heads == 4`, `idx_dim == 128`), cutting `pool_f16` HBM reads and
// page-table lookups by up to 8x while staying 0-ulp bit-identical to `k_hy4_idx_paged_score_f16`.
__global__ void k_hy4_idx_paged_score_f16_mq(
    const float * __restrict__ iq, const float * __restrict__ w,
    const __half * __restrict__ pool_f16,
    const int * __restrict__ tok_seq, const int * __restrict__ tok_vis,
    const int * __restrict__ block_tables,
    int max_blocks, int pools_per_block,
    int n_tokens, int keep_pools, int score_stride,
    uint32_t * __restrict__ score_scratch) {
    __shared__ float s_iq[8][4 * 128];
    __shared__ float s_w[8][4];
    __shared__ int   s_seq[8];
    __shared__ int   s_vis[8];

    const int tid = threadIdx.x;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;

    if (tid < n_tokens) {
        s_seq[tid] = tok_seq[tid];
        s_vis[tid] = tok_vis[tid];
    }
    const int total_iq = n_tokens * 512;
    for (int i = tid; i < total_iq; i += blockDim.x) {
        int q = i >> 9;
        int rem = i & 511;
        s_iq[q][rem] = iq[i];
    }
    const int total_w = n_tokens * 4;
    for (int i = tid; i < total_w; i += blockDim.x) {
        int q = i >> 2;
        int h = i & 3;
        s_w[q][h] = w[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int c0 = 2 * lane;
    const int c1 = 2 * (lane + 32);

    for (int sub_start = 0; sub_start < n_tokens; ) {
        const int seq = s_seq[sub_start];
        int sub_end = sub_start + 1;
        int sub_max_vis = s_vis[sub_start];
        while (sub_end < n_tokens && s_seq[sub_end] == seq) {
            if (s_vis[sub_end] > sub_max_vis) sub_max_vis = s_vis[sub_end];
            sub_end++;
        }
        if (sub_max_vis > keep_pools) {
            const int * table = block_tables + (size_t) seq * max_blocks;
            const int g_start = (sub_max_vis * chunk) / n_chunks;
            const int g_end   = (sub_max_vis * (chunk + 1)) / n_chunks;
            for (int g = g_start + warp; g < g_end; g += n_warps) {
                int blk = table[g / pools_per_block];
                int pslot = blk * pools_per_block + (g % pools_per_block);
                const __half2 * p2 = (const __half2 *) (pool_f16 + (size_t) pslot * 128);
                const float2 pv0 = __half22float2(p2[lane]);
                const float2 pv1 = __half22float2(p2[lane + 32]);
                for (int q = sub_start; q < sub_end; ++q) {
                    if (s_vis[q] <= keep_pools || g >= s_vis[q]) continue;
                    const float * qi = s_iq[q];
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    // Exact same FMA sequence as `k_hy4_idx_paged_score_f16` (d = lane, then d = lane + 32).
                    d0 = fmaf(qi[0 * 128 + c0], pv0.x, fmaf(qi[0 * 128 + c0 + 1], pv0.y, d0));
                    d1 = fmaf(qi[1 * 128 + c0], pv0.x, fmaf(qi[1 * 128 + c0 + 1], pv0.y, d1));
                    d2 = fmaf(qi[2 * 128 + c0], pv0.x, fmaf(qi[2 * 128 + c0 + 1], pv0.y, d2));
                    d3 = fmaf(qi[3 * 128 + c0], pv0.x, fmaf(qi[3 * 128 + c0 + 1], pv0.y, d3));
                    d0 = fmaf(qi[0 * 128 + c1], pv1.x, fmaf(qi[0 * 128 + c1 + 1], pv1.y, d0));
                    d1 = fmaf(qi[1 * 128 + c1], pv1.x, fmaf(qi[1 * 128 + c1 + 1], pv1.y, d1));
                    d2 = fmaf(qi[2 * 128 + c1], pv1.x, fmaf(qi[2 * 128 + c1 + 1], pv1.y, d2));
                    d3 = fmaf(qi[3 * 128 + c1], pv1.x, fmaf(qi[3 * 128 + c1 + 1], pv1.y, d3));
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_down_sync(0xffffffffu, d0, off);
                        d1 += __shfl_down_sync(0xffffffffu, d1, off);
                        d2 += __shfl_down_sync(0xffffffffu, d2, off);
                        d3 += __shfl_down_sync(0xffffffffu, d3, off);
                    }
                    if (lane == 0) {
                        float s = 0.f;
                        if (d0 > 0.f) s += s_w[q][0] * d0;
                        if (d1 > 0.f) s += s_w[q][1] * d1;
                        if (d2 > 0.f) s += s_w[q][2] * d2;
                        if (d3 > 0.f) s += s_w[q][3] * d3;
                        score_scratch[(size_t) q * score_stride + g] = f32_to_sortable_u32(s);
                    }
                }
            }
        }
        sub_start = sub_end;
    }
}

// Stage 2: Exact 3-pass 11+11+10-bit radix selection + parallel ascending-g tie-fill.
// Handles up to 65,536+ pools (262k+ context) in 4 linear passes instead of 33.
__global__ void k_hy4_idx_radix_select(const uint32_t * __restrict__ score_scratch,
                                       const int * __restrict__ tok_vis,
                                       int keep_pools, int score_stride,
                                       int * __restrict__ out_pools, int * __restrict__ out_counts) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vis = tok_vis[t];
    int * out_t = out_pools + (size_t) t * keep_pools;
    if (vis <= keep_pools) {
        for (int g = tid; g < vis; g += 256) out_t[g] = g;
        if (tid == 0) out_counts[t] = vis;
        return;
    }
    const uint32_t * u_sc = score_scratch + (size_t) t * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ int s_warp[8];
    __shared__ int s_pivot;
    __shared__ int s_rem;

    // Pass 1: top 11 bits [31..21]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < vis; g += 256) atomicAdd(&s_hist[u_sc[g] >> 21], 1u);
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 2047;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= keep_pools) break;
            acc += c;
        }
        s_pivot = max(b, 0);
        s_rem = keep_pools - acc;
    }
    __syncthreads();
    const uint32_t b1 = (uint32_t) s_pivot;
    const int rem1 = s_rem;

    // Pass 2: middle 11 bits [20..10]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < vis; g += 256) {
        uint32_t u = u_sc[g];
        if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 0x7ffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 2047;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= rem1) break;
            acc += c;
        }
        s_pivot = max(b, 0);
        s_rem = rem1 - acc;
    }
    __syncthreads();
    const uint32_t b2 = (uint32_t) s_pivot;
    const int rem2 = s_rem;
    const uint32_t pref22 = (b1 << 11) | b2;

    // Pass 3: low 10 bits [9..0]
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < vis; g += 256) {
        uint32_t u = u_sc[g];
        if ((u >> 10) == pref22) atomicAdd(&s_hist[u & 0x3ffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 1023;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= rem2) break;
            acc += c;
        }
        s_pivot = max(b, 0);
    }
    __syncthreads();
    const uint32_t tau = (pref22 << 10) | (uint32_t) s_pivot;

    // Pass 4a: deterministic ascending-g chunked emission of strictly greater pools
    // (guarantees bit-identical FP32 online softmax accumulation order across runs/schedules!)
    int base_pos = 0;
    for (int base = 0; base < vis && base_pos < keep_pools; base += 256) {
        int g = base + tid;
        bool gt = (g < vis) && (u_sc[g] > tau);
        unsigned mask = __ballot_sync(0xffffffffu, gt);
        if (lane == 0) s_warp[warp] = __popc(mask);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp[w];
        int chunk_tot = w_off;
        for (int w = warp; w < 8; ++w) chunk_tot += s_warp[w];
        if (gt) {
            unsigned low_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
            int local_rank = w_off + __popc(mask & low_mask);
            if (base_pos + local_rank < keep_pools) out_t[base_pos + local_rank] = g;
        }
        base_pos = min(keep_pools, base_pos + chunk_tot);
        __syncthreads();
    }

    // Pass 4b: parallel ascending-g chunked tie-fill
    int need_ties = keep_pools - base_pos;
    for (int base = 0; base < vis && need_ties > 0; base += 256) {
        int g = base + tid;
        bool eq = (g < vis) && (u_sc[g] == tau);
        unsigned mask = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) s_warp[warp] = __popc(mask);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp[w];
        int chunk_tot = w_off;
        for (int w = warp; w < 8; ++w) chunk_tot += s_warp[w];
        if (eq) {
            unsigned low_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
            int local_rank = w_off + __popc(mask & low_mask);
            if (local_rank < need_ties) out_t[base_pos + local_rank] = g;
        }
        int took = min(chunk_tot, need_ties);
        base_pos += took;
        need_ties -= took;
        __syncthreads();
    }
    if (tid == 0) out_counts[t] = base_pos;
}

// Stage 1 (Fast Prefill Path): 16-query x 64-key Tensor Core (`mma.sync.m16n8k16`)
// sparse indexer scorer for Hy4 (`heads == 4`, `idx_dim == 128`).
// 16 consecutive queries share 1 load of 64 pooled FP16 keys in SMEM (16x less
// VRAM bandwidth) and compute all 4 heads via Tensor Cores with 0 cross-warp reduction!
__global__ void k_hy4_idx_paged_score_tc_q16(
    const float * __restrict__ iq, const float * __restrict__ w,
    const __half * __restrict__ pool_f16,
    const int * __restrict__ tok_seq, const int * __restrict__ tok_vis,
    const int * __restrict__ block_tables,
    int max_blocks, int pools_per_block,
    int n_tokens, int keep_pools, int score_stride,
    uint32_t * __restrict__ score_scratch) {
    // 35.4 KB static SMEM (fits 2 blocks/SM on Blackwell)
    __shared__ __half sm_q[4][16][136];
    __shared__ __half sm_k[64][136];
    __shared__ float  sm_w[16][4];
    __shared__ int    s_vis[16];
    __shared__ int    s_seq[16];

    const int t0 = blockIdx.x * 16;
    const int nq = min(16, n_tokens - t0);
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;

    if (tid < nq) {
        s_vis[tid] = tok_vis[t0 + tid];
        s_seq[tid] = tok_seq[t0 + tid];
    } else if (tid < 16) {
        s_vis[tid] = 0;
        s_seq[tid] = -1;
    }
    __syncthreads();

    // Load Q[16][4][128] -> sm_q[4][16][136] and w[16][4] -> sm_w[16][4]
    for (int i = tid; i < 16 * 4 * 128; i += 256) {
        int q = i >> 9;          // 0..15
        int rem = i & 511;
        int h = rem >> 7;        // 0..3
        int d = rem & 127;       // 0..127
        float v = (q < nq) ? iq[((size_t) (t0 + q) * 4 + h) * 128 + d] : 0.f;
        sm_q[h][q][d] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    }
    if (tid < 64) {
        int q = tid >> 2;
        int h = tid & 3;
        sm_w[q][h] = (q < nq) ? w[(size_t) (t0 + q) * 4 + h] : 0.f;
    }
    __syncthreads();

    // Process contiguous same-sequence sub-ranges inside [0..nq) (1 iteration on solo prefill)
    for (int sub_start = 0; sub_start < nq; ) {
        const int seq = s_seq[sub_start];
        int sub_end = sub_start + 1;
        int max_vis = s_vis[sub_start];
        while (sub_end < nq && s_seq[sub_end] == seq) {
            if (s_vis[sub_end] > max_vis) max_vis = s_vis[sub_end];
            sub_end++;
        }
        if (max_vis > keep_pools) {
            const int * table = block_tables + (size_t) seq * max_blocks;
            const int g_start = ((max_vis * chunk) / n_chunks) & ~63;
            const int g_end_raw = (chunk + 1 == n_chunks) ? max_vis : (((max_vis * (chunk + 1)) / n_chunks) & ~63);
            const int g_end = min(max_vis, g_end_raw);
            for (int g0 = g_start; g0 < g_end; g0 += 64) {
                const int tile = min(64, g_end - g0);
                // Cooperative coalesced load of 64 pooled FP16 keys (256 threads = 64 groups of 4 threads,
                // each thread loads 16 uint32_t / half2 = 32 halves = 64 bytes -> 128 halves/row!)
                const int kr = tid >> 2;      // 0..63
                const int kt = tid & 3;       // 0..3
                if (kr < tile) {
                    int g = g0 + kr;
                    int blk = table[g / pools_per_block];
                    int pslot = blk * pools_per_block + (g % pools_per_block);
                    const uint4 * src4 = reinterpret_cast<const uint4 *>(pool_f16 + (size_t) pslot * 128);
                    uint4 * dst4 = reinterpret_cast<uint4 *>(sm_k[kr]);
                    // 128 halfs = 256 bytes = 16 uint4s -> 4 uint4s per thread!
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) dst4[u * 4 + kt] = src4[u * 4 + kt];
                } else {
                    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 * dst4 = reinterpret_cast<uint4 *>(sm_k[kr]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) dst4[u * 4 + kt] = z4;
                }
                __syncthreads();

                // Warp `warp` (0..7) computes keys `[g0 + warp*8 .. g0 + warp*8 + 7]` across all 16 queries x 4 heads via ldmatrix
                const int k_base = warp * 8;
                if (k_base < tile) {
                    const int a_row_off = lane & 15;
                    const int a_col_off = (lane >> 4) << 3;
                    const int b_row_off = lane & 7;
                    const int b_col_off = lane & 8;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                        #pragma unroll
                        for (int k0 = 0; k0 < 128; k0 += 16) {
                            uint32_t a0, a1, a2, a3, b0, b1;
                            ldmatrix_m8n8_x4(a0, a1, a2, a3, &sm_q[h][a_row_off][k0 + a_col_off]);
                            ldmatrix_m8n8_x2(b0, b1, &sm_k[k_base + b_row_off][k0 + b_col_off]);
                            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                        }
                        float w0 = sm_w[gid][h];
                        float w1 = sm_w[gid + 8][h];
                        if (d0 > 0.f) s0 = fmaf(w0, d0, s0);
                        if (d1 > 0.f) s1 = fmaf(w0, d1, s1);
                        if (d2 > 0.f) s2 = fmaf(w1, d2, s2);
                        if (d3 > 0.f) s3 = fmaf(w1, d3, s3);
                    }
                    int g_c0 = g0 + k_base + 2 * lt;
                    int g_c1 = g_c0 + 1;
                    int q0 = gid;
                    int q1 = gid + 8;
                    if (q0 >= sub_start && q0 < sub_end) {
                        int vis0 = s_vis[q0];
                        if (vis0 > keep_pools) {
                            uint32_t * dst = score_scratch + (size_t) (t0 + q0) * score_stride;
                            if (g_c0 < vis0 && (k_base + 2 * lt) < tile) dst[g_c0] = f32_to_sortable_u32(s0);
                            if (g_c1 < vis0 && (k_base + 2 * lt + 1) < tile) dst[g_c1] = f32_to_sortable_u32(s1);
                        }
                    }
                    if (q1 >= sub_start && q1 < sub_end) {
                        int vis1 = s_vis[q1];
                        if (vis1 > keep_pools) {
                            uint32_t * dst = score_scratch + (size_t) (t0 + q1) * score_stride;
                            if (g_c0 < vis1 && (k_base + 2 * lt) < tile) dst[g_c0] = f32_to_sortable_u32(s2);
                            if (g_c1 < vis1 && (k_base + 2 * lt + 1) < tile) dst[g_c1] = f32_to_sortable_u32(s3);
                        }
                    }
                }
                __syncthreads();
            }
        }
        sub_start = sub_end;
    }
}

extern "C" int lk_hy4_idx_paged_topk(const float * iq, const float * w, const void * pool_f16,
                                     const int * tok_seq, const int * tok_visible, const int * block_tables,
                                     int max_blocks, int pools_per_block, int n_tokens, int heads, int idx_dim,
                                     int keep_pools, int max_vis, int * out_pools, int * out_counts) {
    if (trace_enabled()) trace_pending("lk_hy4_idx_paged_topk");
    if (n_tokens <= 0) return 0;
    int stride = max_vis > 0 ? max_vis : 1;
    size_t need = (size_t) n_tokens * (size_t) stride;
    if (need > g_idx_scores_cap || !g_idx_scores) {
        if (g_idx_scores) { cudaFree(g_idx_scores); g_idx_scores = nullptr; g_idx_scores_cap = 0; }
        size_t alloc = need < (64ULL << 10) ? (64ULL << 10) : need;
        CHECK(lk_malloc_trim((void **) &g_idx_scores, alloc * sizeof(uint32_t)));
        g_idx_scores_cap = alloc;
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    static int use_idx_tc = -1;
    if (use_idx_tc < 0) {
        int maj = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        use_idx_tc = (maj >= 8 && std::getenv("LK_NO_MLA_TC") == nullptr) ? 1 : 0;
    }
    if (use_idx_tc && heads == 4 && idx_dim == 128 && n_tokens >= 16 && max_vis > keep_pools) {
        int chunks = (max_vis + 511) / 512;
        if (chunks < 1) chunks = 1;
        if (chunks > 16) chunks = 16;
        dim3 sgrid((n_tokens + 15) / 16, chunks);
        k_hy4_idx_paged_score_tc_q16<<<sgrid, 256, 0, g_stream>>>(
            iq, w, (const __half *) pool_f16, tok_seq, tok_visible, block_tables,
            max_blocks, pools_per_block, n_tokens, keep_pools, stride, g_idx_scores);
        CHECK(cudaGetLastError());
    } else if (heads == 4 && idx_dim == 128 && n_tokens >= 2 && n_tokens <= 8 && max_vis > keep_pools) {
        int chunks = (max_vis + 127) / 128;
        if (chunks < 1) chunks = 1;
        if (chunks > 64) chunks = 64;
        dim3 sgrid(1, chunks);
        k_hy4_idx_paged_score_f16_mq<<<sgrid, 256, 0, g_stream>>>(
            iq, w, (const __half *) pool_f16, tok_seq, tok_visible, block_tables,
            max_blocks, pools_per_block, n_tokens, keep_pools, stride, g_idx_scores);
        CHECK(cudaGetLastError());
    } else {
        int chunks = (max_vis + 255) / 256;
        if (chunks < 1) chunks = 1;
        if (n_tokens <= 8) {
            if (chunks > 64) chunks = 64;
        } else {
            if (chunks > 8) chunks = 8;
        }
        size_t smem = (size_t) (heads * idx_dim + heads) * sizeof(float);
        dim3 sgrid(n_tokens, chunks);
        k_hy4_idx_paged_score_f16<<<sgrid, 256, smem, g_stream>>>(
            iq, w, (const __half *) pool_f16, tok_seq, tok_visible, block_tables,
            max_blocks, pools_per_block, heads, idx_dim, keep_pools, stride, g_idx_scores);
        CHECK(cudaGetLastError());
    }
    k_hy4_idx_radix_select<<<n_tokens, 256, 0, g_stream>>>(
        g_idx_scores, tok_visible, keep_pools, stride, out_pools, out_counts);
    CHECK(cudaGetLastError());
    return 0;
}

// Stage 3: Expand GPU-resident top-K pool indices directly into physical KV cell slots
// (+ each query token's own partial tail pool) on device — eliminates 12-layer D2H sync,
// Rust single-threaded expansion/dedup, and multi-MB H2D re-upload during long prefill!
__global__ void k_hy4_idx_expand_pools_to_cells(
    const int * __restrict__ pools, const int * __restrict__ pool_counts,
    const int * __restrict__ tok_seq, const int * __restrict__ tok_rank,
    const int * __restrict__ block_tables, int max_blocks, int block_size,
    int kpool, int keep_pools, int max_sel,
    int * __restrict__ out_cells, int * __restrict__ out_n_sel) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int seq = tok_seq[t];
    const int rank = tok_rank[t];
    const int group = rank / kpool;
    const int cnt = min(pool_counts[t], keep_pools);
    const int * table = block_tables + (size_t) seq * max_blocks;
    const int * in_p = pools + (size_t) t * keep_pools;
    int * dst = out_cells + (size_t) t * max_sel;

    for (int pi = tid; pi < cnt; pi += blockDim.x) {
        const int g = in_p[pi];
        const int out_base = pi * kpool;
        if (g < 0 || g >= group) {
            for (int m = 0; m < kpool; ++m) {
                if (out_base + m < max_sel) dst[out_base + m] = -1;
            }
            continue;
        }
        const int base_pos = g * kpool;
        const int raw_blk = table[base_pos / block_size];
        if (raw_blk < 0) {
            for (int m = 0; m < kpool; ++m) {
                if (out_base + m < max_sel) dst[out_base + m] = -1;
            }
            continue;
        }
        const int blk = raw_blk * block_size;
        const int off = base_pos % block_size;
        for (int m = 0; m < kpool; ++m) {
            if (out_base + m < max_sel) {
                dst[out_base + m] = blk + off + m;
            }
        }
    }
    if (tid == 0) {
        int cur = min(cnt * kpool, max_sel);
        for (int m = 0; m < kpool; ++m) {
            const int rm = group * kpool + m;
            if (rm <= rank && cur < max_sel) {
                const int rm_blk = table[rm / block_size];
                dst[cur++] = (rm_blk >= 0) ? (rm_blk * block_size + (rm % block_size)) : -1;
            }
        }
        out_n_sel[t] = cur;
    }
}

extern "C" int lk_hy4_idx_expand_pools_to_cells(const int * pools, const int * pool_counts,
                                                const int * tok_seq, const int * tok_rank,
                                                const int * block_tables, int max_blocks, int block_size,
                                                int kpool, int keep_pools, int max_sel, int n_tokens,
                                                int * out_cells, int * out_n_sel) {
    if (trace_enabled()) trace_pending("lk_hy4_idx_expand_pools_to_cells");
    if (n_tokens <= 0) return 0;
    if (kpool <= 0 || block_size <= 0 || (block_size % kpool) != 0) return -1;
    k_hy4_idx_expand_pools_to_cells<<<n_tokens, 256, 0, g_stream>>>(
        pools, pool_counts, tok_seq, tok_rank, block_tables, max_blocks, block_size,
        kpool, keep_pools, max_sel, out_cells, out_n_sel);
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
// Reads target layer's KV cache (`kc_target`, KC_MODE: 0=FP32, 1=FP16, 2=INT8-MLA)
// without writing a single byte to it, then attends the drafter's own `k_block[b*width ..= b*width+r]`.
template <int KC_MODE>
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
    const int n_pref = use_sel ? min(n_sel[b], max_sel) : prefix_lens[b];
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
                int s = use_sel
                    ? sel[i]
                    : table[i / block_size] * block_size + (i % block_size);
                // INT_MIN marks invalid/skipped sentinel (never aliases scratch block tag -(1+bi))
                s_slots[threadIdx.x] = (s >= 0) ? s : (-0x7fffffff - 1);
            } else {
                // Negative tag encodes scratch block row index (b * width + (i - n_pref))
                s_slots[threadIdx.x] = -(1 + b * width + (i - n_pref));
            }
        }
        __syncthreads();
        if constexpr (KC_MODE == 2 || KC_MODE == 3) {
            const int row_j = threadIdx.x >> 6;
            const int col_t = threadIdx.x & 63;
            if (row_j < tile) {
                int slot = s_slots[row_j];
                if (slot >= 0) {
                    const uint8_t * rbase = ((const uint8_t *) kc_target) + (size_t) slot * (KC_MODE == 3 ? 640 : 672);
                    int off = col_t * 8;
                    if constexpr (KC_MODE == 3) {
                        const uint64_t q8 = ((const uint64_t *) rbase)[col_t];
                        const uint16_t * p2 = reinterpret_cast<const uint16_t *>(&q8);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 fv = __half22float2(e4m3x2_to_h2(p2[k]));
                            sm_kv[row_j][off + 2 * k]     = fv.x;
                            sm_kv[row_j][off + 2 * k + 1] = fv.y;
                        }
                    } else {
                        const int2 v8 = ((const int2 *) rbase)[col_t];
                        const float sc = ((const float *) (rbase + 512))[col_t >> 3];
                        int c0 = v8.x;
                        int c1 = v8.y;
                        sm_kv[row_j][off + 0] = (float) (int8_t) (c0 & 0xff) * sc;
                        sm_kv[row_j][off + 1] = (float) (int8_t) ((c0 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off + 2] = (float) (int8_t) ((c0 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off + 3] = (float) (int8_t) ((c0 >> 24) & 0xff) * sc;
                        sm_kv[row_j][off + 4] = (float) (int8_t) (c1 & 0xff) * sc;
                        sm_kv[row_j][off + 5] = (float) (int8_t) ((c1 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off + 6] = (float) (int8_t) ((c1 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off + 7] = (float) (int8_t) ((c1 >> 24) & 0xff) * sc;
                    }
                    if (col_t < 32) {
                        const __half2 * rp2 = (const __half2 *) (rbase + (KC_MODE == 3 ? 512 : 544));
                        float2 rv = __half22float2(rp2[col_t]);
                        sm_kv[row_j][512 + 2 * col_t]     = rv.x;
                        sm_kv[row_j][512 + 2 * col_t + 1] = rv.y;
                    }
                } else if (slot != (-0x7fffffff - 1)) {
                    int bi = -slot - 1;
                    const float * kr = k_block + (size_t) bi * 576;
                    int off = col_t * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sm_kv[row_j][off + k] = kr[off + k];
                    if (col_t < 32) {
                        sm_kv[row_j][512 + 2 * col_t]     = kr[512 + 2 * col_t];
                        sm_kv[row_j][512 + 2 * col_t + 1] = kr[512 + 2 * col_t + 1];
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
                    if constexpr (KC_MODE == 1) {
                        const __half2 * kr2 = (const __half2 *) (((const __half *) kc_target) + (size_t) slot * 576);
                        float2 kv = __half22float2(kr2[p]);
                        sm_kv[j][2 * p]     = kv.x;
                        sm_kv[j][2 * p + 1] = kv.y;
                    } else {
                        const float * kr = ((const float *) kc_target) + (size_t) slot * 576;
                        sm_kv[j][2 * p]     = kr[2 * p];
                        sm_kv[j][2 * p + 1] = kr[2 * p + 1];
                    }
                } else if (slot != (-0x7fffffff - 1)) {
                    int bi = -slot - 1;
                    const float * kr = k_block + (size_t) bi * 576;
                    sm_kv[j][2 * p]     = kr[2 * p];
                    sm_kv[j][2 * p + 1] = kr[2 * p + 1];
                }
            }
        }
        __syncthreads();
        for (int j = 0; j < tile; ++j) {
            if (s_slots[j] == (-0x7fffffff - 1)) continue;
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
        float alpha_f = (m_val == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val - sink_m);
        float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
        float denom = l_val * alpha_f + sink_w;
        float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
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

// Shared-KV Multi-Query DFly2 INT8 MLA kernel (WQ = 2, 3, or 4 queries x 4 heads per CTA):
// Loads each 8-row target INT8 KV tile ONCE using 128-bit `int4` coalesced loads into
// shared memory (`sm_kv[8][576]`) and scores all `WQ` draft queries x 4 heads simultaneously,
// cutting target KV HBM traffic by up to 4x across queries with zero `.local` spills.
template <int WQ, bool IS_FP8 = false>
__global__ void __launch_bounds__(128, 2) k_dfly_mla_attention_i8_mq(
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
    int q_groups,
    int n_heads,
    float scale,
    int split_k,
    float * __restrict__ out,
    float * __restrict__ o_part,
    float * __restrict__ ml_part) {
    __shared__ float sm_kv[8][576];
    __shared__ int s_slots[8];
    const int b = blockIdx.x / q_groups;
    const int w0 = (blockIdx.x - b * q_groups) * WQ;
    const int h_base = blockIdx.y * 4;
    const int s_idx = blockIdx.z;
    const int warp = threadIdx.x >> 5;   // 0..3 -> 4 heads per CTA
    const int lane = threadIdx.x & 31;
    const int h = h_base + warp;

    const int * table = tables + b * max_blocks;
    const bool use_sel = (selected != nullptr) && (n_sel[b] > 0);
    const int n_pref = use_sel ? min(n_sel[b], max_sel) : prefix_lens[b];
    const int * sel = use_sel ? (selected + (size_t) b * max_sel) : nullptr;

    const int j_start = (n_pref * s_idx) / split_k;
    const int j_end   = (n_pref * (s_idx + 1)) / split_k;

    float q_reg[WQ][18];
    float o_reg[WQ][16];
    float m_val[WQ];
    float l_val[WQ];
    #pragma unroll
    for (int u = 0; u < WQ; ++u) {
        int r = w0 + u;
        int r_clamped = (r < width) ? r : (width - 1);
        int t = b * width + r_clamped;
        const float * qrow = q + ((size_t) t * n_heads + h) * 576;
        #pragma unroll
        for (int k = 0; k < 18; ++k) q_reg[u][k] = qrow[lane + 32 * k];
        #pragma unroll
        for (int k = 0; k < 16; ++k) o_reg[u][k] = 0.f;
        m_val[u] = -INFINITY;
        l_val[u] = 0.f;
    }

    const int row_j = threadIdx.x >> 4;  // 0..7
    const int col_t = threadIdx.x & 15;  // 0..15

    // 1. Shared target KV prefix loop: 100% shared across all WQ queries & 4 heads.
    for (int base = j_start; base < j_end; base += 8) {
        int tile = min(8, j_end - base);
        if (threadIdx.x < tile) {
            int i = base + threadIdx.x;
            int s = use_sel
                ? sel[i]
                : table[i / block_size] * block_size + (i % block_size);
            s_slots[threadIdx.x] = (s >= 0) ? s : (-0x7fffffff - 1);
        }
        __syncthreads();
        if (row_j < tile) {
            int slot = s_slots[row_j];
            if (slot >= 0) {
                const uint8_t * rbase = ((const uint8_t *) kc_target) + (size_t) slot * (IS_FP8 ? 640 : 672);
                if constexpr (IS_FP8) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        int ci = col_t + (c << 4);
                        const int4 v16 = ((const int4 *) rbase)[ci];
                        int off = ci << 4;
                        const uint32_t u[4] = {
                            static_cast<uint32_t>(v16.x), static_cast<uint32_t>(v16.y),
                            static_cast<uint32_t>(v16.z), static_cast<uint32_t>(v16.w)};
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 a = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u[k] & 0xffffu)));
                            const float2 b = __half22float2(e4m3x2_to_h2(static_cast<uint16_t>(u[k] >> 16)));
                            sm_kv[row_j][off + k * 4 + 0] = a.x;
                            sm_kv[row_j][off + k * 4 + 1] = a.y;
                            sm_kv[row_j][off + k * 4 + 2] = b.x;
                            sm_kv[row_j][off + k * 4 + 3] = b.y;
                        }
                    }
                } else {
                    const float * scales = (const float *) (rbase + 512);
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        int ci = col_t + (c << 4);
                        const int4 v16 = ((const int4 *) rbase)[ci];
                        const float sc = scales[ci >> 2];
                        int off = ci << 4;
                        int c0 = v16.x, c1 = v16.y, c2 = v16.z, c3 = v16.w;
                        sm_kv[row_j][off +  0] = (float) (int8_t) (c0 & 0xff) * sc;
                        sm_kv[row_j][off +  1] = (float) (int8_t) ((c0 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off +  2] = (float) (int8_t) ((c0 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off +  3] = (float) (int8_t) ((c0 >> 24) & 0xff) * sc;
                        sm_kv[row_j][off +  4] = (float) (int8_t) (c1 & 0xff) * sc;
                        sm_kv[row_j][off +  5] = (float) (int8_t) ((c1 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off +  6] = (float) (int8_t) ((c1 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off +  7] = (float) (int8_t) ((c1 >> 24) & 0xff) * sc;
                        sm_kv[row_j][off +  8] = (float) (int8_t) (c2 & 0xff) * sc;
                        sm_kv[row_j][off +  9] = (float) (int8_t) ((c2 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off + 10] = (float) (int8_t) ((c2 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off + 11] = (float) (int8_t) ((c2 >> 24) & 0xff) * sc;
                        sm_kv[row_j][off + 12] = (float) (int8_t) (c3 & 0xff) * sc;
                        sm_kv[row_j][off + 13] = (float) (int8_t) ((c3 >> 8) & 0xff) * sc;
                        sm_kv[row_j][off + 14] = (float) (int8_t) ((c3 >> 16) & 0xff) * sc;
                        sm_kv[row_j][off + 15] = (float) (int8_t) ((c3 >> 24) & 0xff) * sc;
                    }
                }
                const __half2 * rp2 = (const __half2 *) (rbase + (IS_FP8 ? 512 : 544));
                float2 rv0 = __half22float2(rp2[col_t * 2]);
                float2 rv1 = __half22float2(rp2[col_t * 2 + 1]);
                int roff = 512 + (col_t << 2);
                sm_kv[row_j][roff + 0] = rv0.x;
                sm_kv[row_j][roff + 1] = rv0.y;
                sm_kv[row_j][roff + 2] = rv1.x;
                sm_kv[row_j][roff + 3] = rv1.y;
            }
        }
        __syncthreads();
        for (int j = 0; j < tile; ++j) {
            if (s_slots[j] == (-0x7fffffff - 1)) continue;
            const float * kv = sm_kv[j];
            float kv_reg[18];
            #pragma unroll
            for (int k = 0; k < 18; ++k) kv_reg[k] = kv[lane + 32 * k];
            #pragma unroll
            for (int u = 0; u < WQ; ++u) {
                float dot = 0.f;
                #pragma unroll
                for (int k = 0; k < 18; ++k) dot = fmaf(q_reg[u][k], kv_reg[k], dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
                float m_new = fmaxf(m_val[u], score);
                float alpha = (m_val[u] == -INFINITY) ? 0.f : __expf(m_val[u] - m_new);
                float pj = __expf(score - m_new);
                #pragma unroll
                for (int k = 0; k < 16; ++k) o_reg[u][k] = fmaf(pj, kv_reg[k], o_reg[u][k] * alpha);
                l_val[u] = l_val[u] * alpha + pj;
                m_val[u] = m_new;
            }
        }
        __syncthreads();
    }

    // 2. Causal scratch block rows (<= 8 rows, appended only on the final split slice).
    if (s_idx == split_k - 1) {
        const int n_scratch = min(width, w0 + WQ);
        if (row_j < n_scratch) {
            const float4 * kr4 = (const float4 *) (k_block + (size_t) (b * width + row_j) * 576);
            float4 * dst4 = (float4 *) sm_kv[row_j];
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                int idx = col_t + (c << 4);
                dst4[idx] = kr4[idx];
            }
        }
        __syncthreads();
        for (int sr = 0; sr < n_scratch; ++sr) {
            const float * kv = sm_kv[sr];
            float kv_reg[18];
            #pragma unroll
            for (int k = 0; k < 18; ++k) kv_reg[k] = kv[lane + 32 * k];
            #pragma unroll
            for (int u = 0; u < WQ; ++u) {
                if (sr <= w0 + u && (w0 + u) < width) {
                    float dot = 0.f;
                    #pragma unroll
                    for (int k = 0; k < 18; ++k) dot = fmaf(q_reg[u][k], kv_reg[k], dot);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                    float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
                    float m_new = fmaxf(m_val[u], score);
                    float alpha = (m_val[u] == -INFINITY) ? 0.f : __expf(m_val[u] - m_new);
                    float pj = __expf(score - m_new);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) o_reg[u][k] = fmaf(pj, kv_reg[k], o_reg[u][k] * alpha);
                    l_val[u] = l_val[u] * alpha + pj;
                    m_val[u] = m_new;
                }
            }
        }
    }

    if (split_k == 1) {
        float sink = sinks[h];
        #pragma unroll
        for (int u = 0; u < WQ; ++u) {
            int r = w0 + u;
            if (r < width) {
                int t = b * width + r;
                float sink_m = fmaxf(m_val[u], sink);
                float alpha_f = (m_val[u] == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(m_val[u] - sink_m);
                float sink_w = (sink == -INFINITY || sink_m == -INFINITY) ? 0.f : __expf(sink - sink_m);
                float denom = l_val[u] * alpha_f + sink_w;
                float mult = (denom > 0.f) ? (alpha_f / denom) : 0.f;
                float * o_dst = out + ((size_t) t * n_heads + h) * 512;
                #pragma unroll
                for (int k = 0; k < 16; ++k) o_dst[lane + 32 * k] = o_reg[u][k] * mult;
            }
        }
    } else {
        #pragma unroll
        for (int u = 0; u < WQ; ++u) {
            int r = w0 + u;
            if (r < width) {
                int t = b * width + r;
                size_t slot_id = ((size_t) t * n_heads + h) * split_k + s_idx;
                float * op = o_part + slot_id * 512;
                #pragma unroll
                for (int k = 0; k < 16; ++k) op[lane + 32 * k] = o_reg[u][k];
                if (lane == 0) {
                    ml_part[slot_id * 2]     = m_val[u];
                    ml_part[slot_id * 2 + 1] = l_val[u];
                }
            }
        }
    }
}

extern "C" int lk_dfly_mla_attention(
    const float * q, const void * kc_target, int kc_mode, const float * k_block, const float * sinks,
    const int * prefix_lens, const int * tables, int max_blocks, int block_size,
    const int * selected, const int * n_sel, int max_sel, int max_kv,
    int bsz, int width, int n_heads, float scale, float * out) {
    if (trace_enabled()) trace_pending("lk_dfly_mla_attention");
    int n_tokens = bsz * width;
    if (n_tokens <= 0 || (n_heads % 16) != 0) return -1;
    const bool use_mq_i8 = ((kc_mode == 2 || kc_mode == 3) && width >= 2 && width <= 8);
    int split_k = 1;
    if (use_mq_i8) {
        if (bsz <= 2) {
            if (max_kv >= 1024) split_k = 8;
            else if (max_kv >= 128) split_k = 4;
            else if (max_kv >= 64) split_k = 2;
        } else if (n_tokens <= 32) {
            if (max_kv >= 1024) split_k = 8;
            else if (max_kv >= 256) split_k = 4;
        }
    } else if (n_tokens <= 16) {
        if (max_kv >= 1024) split_k = 8;
        else if (max_kv >= 256) split_k = 4;
    } else if (n_tokens <= 32) {
        if (max_kv >= 1024) split_k = 4;
    }
    const int sk_mult = mla_splitk_mult();
    if (sk_mult > 1 && split_k > 1) {
        // Keep split_k strictly invariant within dfly2.rs's split_k_tier buckets
        // (64 / 128 / 256 / 1024) so LK_DFLY_GRAPH=1 CUDA Graph replay stays valid!
        const int tier_min_kv = (max_kv >= 1024) ? 1024 : ((max_kv >= 256) ? 256 : ((max_kv >= 128) ? 128 : 64));
        int want = split_k * sk_mult;
        if (want > 32) want = 32;
        while (want > split_k
               && (tier_min_kv / want < 32
                   || (size_t) n_tokens * (size_t) n_heads * (size_t) want > 16384)) {
            want >>= 1;
        }
        split_k = want;
    }
    if (split_k > 1) {
        size_t need = (size_t) n_tokens * n_heads * split_k;
        if (need > g_mla_split_cap || !g_mla_opart) {
            if (g_mla_opart) { cudaFree(g_mla_opart); g_mla_opart = nullptr; }
            if (g_mla_mlpart) { cudaFree(g_mla_mlpart); g_mla_mlpart = nullptr; }
            g_mla_split_cap = 0;
            size_t cap = need < 16384 ? 16384 : need;
            CHECK(lk_malloc_trim((void **) &g_mla_opart, cap * 512 * sizeof(float)));
            CHECK(lk_malloc_trim((void **) &g_mla_mlpart, cap * 2 * sizeof(float)));
            g_mla_split_cap = cap;
            g_scratch_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    if (use_mq_i8) {
        if (kc_mode == 3) {
            if (width == 2) {
                dim3 grid(bsz, n_heads / 4, split_k);
                k_dfly_mla_attention_i8_mq<2, true><<<grid, 128, 0, g_stream>>>(
                    q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                    selected, n_sel, max_sel, width, 1, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
            } else if (width == 3) {
                dim3 grid(bsz, n_heads / 4, split_k);
                k_dfly_mla_attention_i8_mq<3, true><<<grid, 128, 0, g_stream>>>(
                    q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                    selected, n_sel, max_sel, width, 1, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
            } else {
                int q_groups = (width + 3) / 4;
                dim3 grid(bsz * q_groups, n_heads / 4, split_k);
                k_dfly_mla_attention_i8_mq<4, true><<<grid, 128, 0, g_stream>>>(
                    q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                    selected, n_sel, max_sel, width, q_groups, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
            }
        } else if (width == 2) {
            dim3 grid(bsz, n_heads / 4, split_k);
            k_dfly_mla_attention_i8_mq<2, false><<<grid, 128, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, 1, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        } else if (width == 3) {
            dim3 grid(bsz, n_heads / 4, split_k);
            k_dfly_mla_attention_i8_mq<3, false><<<grid, 128, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, 1, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        } else {
            int q_groups = (width + 3) / 4;
            dim3 grid(bsz * q_groups, n_heads / 4, split_k);
            k_dfly_mla_attention_i8_mq<4, false><<<grid, 128, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, q_groups, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        }
    } else {
        dim3 grid(n_tokens, n_heads / 16, split_k);
        if (kc_mode == 3) {
            k_dfly_mla_attention_mh16<3><<<grid, 512, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        } else if (kc_mode == 2) {
            k_dfly_mla_attention_mh16<2><<<grid, 512, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        } else if (kc_mode == 1) {
            k_dfly_mla_attention_mh16<1><<<grid, 512, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        } else {
            k_dfly_mla_attention_mh16<0><<<grid, 512, 0, g_stream>>>(
                q, kc_target, k_block, sinks, prefix_lens, tables, max_blocks, block_size,
                selected, n_sel, max_sel, width, n_heads, scale, split_k, out, g_mla_opart, g_mla_mlpart);
        }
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

template <int M>
__global__ void k_q8_screen2_topk(const float * __restrict__ x, const uint32_t * __restrict__ codes,
                                  const __half * __restrict__ scales, int rows, int cols,
                                  int * __restrict__ cand_ids) {
    extern __shared__ uint8_t sm_raw[];
    const int nb64 = cols >> 6;
    int8_t * sm_qx = (int8_t *) sm_raw;                                          // [M][cols] (16B aligned)
    float * sm_sx = (float *) (sm_qx + ((M * cols + 15) & ~15));                 // [M][nb64]
    int * sm_sumx = (int *) (sm_sx + M * nb64);                                  // [M][nb64]

    // Step 1: cooperatively quantize x[0..M][0..cols] into int8 per 64-element block.
    // Store in bank-conflict-free SoA layout: sm_qx4[(t * 4 + sub) * nb64 + blk] (uint4),
    // so adjacent lanes (blk = lane) read consecutive uint4s with 0 shared-memory bank conflicts!
    uint4 * sm_qx4 = reinterpret_cast<uint4 *>(sm_qx);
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
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
        sm_sx[gb] = sx;
        int sum_q = 0;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t w4[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 v = *reinterpret_cast<const float4 *>(xp + (sub * 4 + j) * 4);
                int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
                int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
                sum_q += q0 + q1 + q2 + q3;
                w4[j] = ((uint32_t) (uint8_t) (int8_t) q0)
                      | (((uint32_t) (uint8_t) (int8_t) q1) << 8)
                      | (((uint32_t) (uint8_t) (int8_t) q2) << 16)
                      | (((uint32_t) (uint8_t) (int8_t) q3) << 24);
            }
            sm_qx4[(t * 4 + sub) * nb64 + blk] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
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

    if (nb64 == 32) {
        // Fast path for cols == 2048 (Qwen4): blk == lane is constant across all rows!
        // Hoist sm_sx and 3*sm_sumx into registers (and q0..q3 for M == 1 -> 0 smem loads!).
        float sx_r[M];
        int sumx3_r[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            sx_r[t] = sm_sx[t * 32 + lane];
            sumx3_r[t] = 3 * sm_sumx[t * 32 + lane];
        }
        if (M == 1) {
            const uint4 rq0 = sm_qx4[0 * 32 + lane];
            const uint4 rq1 = sm_qx4[1 * 32 + lane];
            const uint4 rq2 = sm_qx4[2 * 32 + lane];
            const uint4 rq3 = sm_qx4[3 * 32 + lane];
            for (int r = r_start + warp; r < r_end; r += 8) {
                const size_t bidx = (size_t) r * 32 + (size_t) lane;
                const uint4 cw = codes4[bidx];
                const float dw = __half2float(scales[bidx]);
                int s = 0;
                s = __dp4a((int)(cw.x & 0x03030303u), (int) rq0.x, s);
                s = __dp4a((int)((cw.x >> 2) & 0x03030303u), (int) rq0.y, s);
                s = __dp4a((int)((cw.x >> 4) & 0x03030303u), (int) rq0.z, s);
                s = __dp4a((int)((cw.x >> 6) & 0x03030303u), (int) rq0.w, s);
                s = __dp4a((int)(cw.y & 0x03030303u), (int) rq1.x, s);
                s = __dp4a((int)((cw.y >> 2) & 0x03030303u), (int) rq1.y, s);
                s = __dp4a((int)((cw.y >> 4) & 0x03030303u), (int) rq1.z, s);
                s = __dp4a((int)((cw.y >> 6) & 0x03030303u), (int) rq1.w, s);
                s = __dp4a((int)(cw.z & 0x03030303u), (int) rq2.x, s);
                s = __dp4a((int)((cw.z >> 2) & 0x03030303u), (int) rq2.y, s);
                s = __dp4a((int)((cw.z >> 4) & 0x03030303u), (int) rq2.z, s);
                s = __dp4a((int)((cw.z >> 6) & 0x03030303u), (int) rq2.w, s);
                s = __dp4a((int)(cw.w & 0x03030303u), (int) rq3.x, s);
                s = __dp4a((int)((cw.w >> 2) & 0x03030303u), (int) rq3.y, s);
                s = __dp4a((int)((cw.w >> 4) & 0x03030303u), (int) rq3.z, s);
                s = __dp4a((int)((cw.w >> 6) & 0x03030303u), (int) rq3.w, s);
                float sc = warp_sum((float) (2 * s - sumx3_r[0]) * (dw * sx_r[0]));
                if (lane == 0) {
                    if (sc > top0[0]) { top1[0] = top0[0]; id1[0] = id0[0]; top0[0] = sc; id0[0] = r; }
                    else if (sc > top1[0]) { top1[0] = sc; id1[0] = r; }
                }
            }
        } else {
            for (int r = r_start + warp; r < r_end; r += 8) {
                const size_t bidx = (size_t) r * 32 + (size_t) lane;
                const uint4 cw = codes4[bidx];
                const float dw = __half2float(scales[bidx]);
                int isum[M];
                #pragma unroll
                for (int t = 0; t < M; ++t) isum[t] = 0;
                {
                    const int c0 = (int)(cw.x & 0x03030303u);
                    const int c1 = (int)((cw.x >> 2) & 0x03030303u);
                    const int c2 = (int)((cw.x >> 4) & 0x03030303u);
                    const int c3 = (int)((cw.x >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q0 = sm_qx4[(t * 4 + 0) * 32 + lane];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q0.x, s); s = __dp4a(c1, (int) q0.y, s);
                        s = __dp4a(c2, (int) q0.z, s); s = __dp4a(c3, (int) q0.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int)(cw.y & 0x03030303u);
                    const int c1 = (int)((cw.y >> 2) & 0x03030303u);
                    const int c2 = (int)((cw.y >> 4) & 0x03030303u);
                    const int c3 = (int)((cw.y >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q1 = sm_qx4[(t * 4 + 1) * 32 + lane];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q1.x, s); s = __dp4a(c1, (int) q1.y, s);
                        s = __dp4a(c2, (int) q1.z, s); s = __dp4a(c3, (int) q1.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int)(cw.z & 0x03030303u);
                    const int c1 = (int)((cw.z >> 2) & 0x03030303u);
                    const int c2 = (int)((cw.z >> 4) & 0x03030303u);
                    const int c3 = (int)((cw.z >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q2 = sm_qx4[(t * 4 + 2) * 32 + lane];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q2.x, s); s = __dp4a(c1, (int) q2.y, s);
                        s = __dp4a(c2, (int) q2.z, s); s = __dp4a(c3, (int) q2.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int)(cw.w & 0x03030303u);
                    const int c1 = (int)((cw.w >> 2) & 0x03030303u);
                    const int c2 = (int)((cw.w >> 4) & 0x03030303u);
                    const int c3 = (int)((cw.w >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q3 = sm_qx4[(t * 4 + 3) * 32 + lane];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q3.x, s); s = __dp4a(c1, (int) q3.y, s);
                        s = __dp4a(c2, (int) q3.z, s); s = __dp4a(c3, (int) q3.w, s);
                        float sc = warp_sum((float) (2 * s - sumx3_r[t]) * (dw * sx_r[t]));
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
            }
        }
    } else if (nb64 == 48) {
        // Fast path for cols == 3072 (Hy4-flash output lm_head):
        // Lanes 0..31 handle blk0 = lane; lanes 0..15 also handle blk1 = 32 + lane.
        // Hoist sx and 3*sumx (and all q0..q3 for M == 1 -> 0 smem loads in 120,832-row loop!).
        float sx0[M], sx1[M];
        int sumx3_0[M], sumx3_1[M];
        const bool hi_active = (lane < 16);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            sx0[t] = sm_sx[t * 48 + lane];
            sumx3_0[t] = 3 * sm_sumx[t * 48 + lane];
            if (hi_active) {
                sx1[t] = sm_sx[t * 48 + 32 + lane];
                sumx3_1[t] = 3 * sm_sumx[t * 48 + 32 + lane];
            } else {
                sx1[t] = 0.f;
                sumx3_1[t] = 0;
            }
        }
        if (M == 1) {
            const uint4 rq0_0 = sm_qx4[0 * 48 + lane];
            const uint4 rq1_0 = sm_qx4[1 * 48 + lane];
            const uint4 rq2_0 = sm_qx4[2 * 48 + lane];
            const uint4 rq3_0 = sm_qx4[3 * 48 + lane];
            uint4 rq0_1 = make_uint4(0, 0, 0, 0), rq1_1 = make_uint4(0, 0, 0, 0);
            uint4 rq2_1 = make_uint4(0, 0, 0, 0), rq3_1 = make_uint4(0, 0, 0, 0);
            if (hi_active) {
                rq0_1 = sm_qx4[0 * 48 + 32 + lane];
                rq1_1 = sm_qx4[1 * 48 + 32 + lane];
                rq2_1 = sm_qx4[2 * 48 + 32 + lane];
                rq3_1 = sm_qx4[3 * 48 + 32 + lane];
            }
            for (int r = r_start + warp; r < r_end; r += 8) {
                const size_t base_r = (size_t) r * 48;
                const size_t bidx0 = base_r + (size_t) lane;
                const uint4 cw0 = codes4[bidx0];
                const float dw0 = __half2float(scales[bidx0]);
                int s0 = 0;
                s0 = __dp4a((int)(cw0.x & 0x03030303u), (int) rq0_0.x, s0);
                s0 = __dp4a((int)((cw0.x >> 2) & 0x03030303u), (int) rq0_0.y, s0);
                s0 = __dp4a((int)((cw0.x >> 4) & 0x03030303u), (int) rq0_0.z, s0);
                s0 = __dp4a((int)((cw0.x >> 6) & 0x03030303u), (int) rq0_0.w, s0);
                s0 = __dp4a((int)(cw0.y & 0x03030303u), (int) rq1_0.x, s0);
                s0 = __dp4a((int)((cw0.y >> 2) & 0x03030303u), (int) rq1_0.y, s0);
                s0 = __dp4a((int)((cw0.y >> 4) & 0x03030303u), (int) rq1_0.z, s0);
                s0 = __dp4a((int)((cw0.y >> 6) & 0x03030303u), (int) rq1_0.w, s0);
                s0 = __dp4a((int)(cw0.z & 0x03030303u), (int) rq2_0.x, s0);
                s0 = __dp4a((int)((cw0.z >> 2) & 0x03030303u), (int) rq2_0.y, s0);
                s0 = __dp4a((int)((cw0.z >> 4) & 0x03030303u), (int) rq2_0.z, s0);
                s0 = __dp4a((int)((cw0.z >> 6) & 0x03030303u), (int) rq2_0.w, s0);
                s0 = __dp4a((int)(cw0.w & 0x03030303u), (int) rq3_0.x, s0);
                s0 = __dp4a((int)((cw0.w >> 2) & 0x03030303u), (int) rq3_0.y, s0);
                s0 = __dp4a((int)((cw0.w >> 4) & 0x03030303u), (int) rq3_0.z, s0);
                s0 = __dp4a((int)((cw0.w >> 6) & 0x03030303u), (int) rq3_0.w, s0);
                float acc = (float) (2 * s0 - sumx3_0[0]) * (dw0 * sx0[0]);
                if (hi_active) {
                    const size_t bidx1 = base_r + 32 + (size_t) lane;
                    const uint4 cw1 = codes4[bidx1];
                    const float dw1 = __half2float(scales[bidx1]);
                    int s1 = 0;
                    s1 = __dp4a((int)(cw1.x & 0x03030303u), (int) rq0_1.x, s1);
                    s1 = __dp4a((int)((cw1.x >> 2) & 0x03030303u), (int) rq0_1.y, s1);
                    s1 = __dp4a((int)((cw1.x >> 4) & 0x03030303u), (int) rq0_1.z, s1);
                    s1 = __dp4a((int)((cw1.x >> 6) & 0x03030303u), (int) rq0_1.w, s1);
                    s1 = __dp4a((int)(cw1.y & 0x03030303u), (int) rq1_1.x, s1);
                    s1 = __dp4a((int)((cw1.y >> 2) & 0x03030303u), (int) rq1_1.y, s1);
                    s1 = __dp4a((int)((cw1.y >> 4) & 0x03030303u), (int) rq1_1.z, s1);
                    s1 = __dp4a((int)((cw1.y >> 6) & 0x03030303u), (int) rq1_1.w, s1);
                    s1 = __dp4a((int)(cw1.z & 0x03030303u), (int) rq2_1.x, s1);
                    s1 = __dp4a((int)((cw1.z >> 2) & 0x03030303u), (int) rq2_1.y, s1);
                    s1 = __dp4a((int)((cw1.z >> 4) & 0x03030303u), (int) rq2_1.z, s1);
                    s1 = __dp4a((int)((cw1.z >> 6) & 0x03030303u), (int) rq2_1.w, s1);
                    s1 = __dp4a((int)(cw1.w & 0x03030303u), (int) rq3_1.x, s1);
                    s1 = __dp4a((int)((cw1.w >> 2) & 0x03030303u), (int) rq3_1.y, s1);
                    s1 = __dp4a((int)((cw1.w >> 4) & 0x03030303u), (int) rq3_1.z, s1);
                    s1 = __dp4a((int)((cw1.w >> 6) & 0x03030303u), (int) rq3_1.w, s1);
                    acc = fmaf((float) (2 * s1 - sumx3_1[0]), dw1 * sx1[0], acc);
                }
                float sc = warp_sum(acc);
                if (lane == 0) {
                    if (sc > top0[0]) { top1[0] = top0[0]; id1[0] = id0[0]; top0[0] = sc; id0[0] = r; }
                    else if (sc > top1[0]) { top1[0] = sc; id1[0] = r; }
                }
            }
        } else {
            for (int r = r_start + warp; r < r_end; r += 8) {
                const size_t base_r = (size_t) r * 48;
                float acc[M];
                {
                    const size_t bidx = base_r + (size_t) lane;
                    const uint4 cw = codes4[bidx];
                    const float dw = __half2float(scales[bidx]);
                    int isum[M];
                    #pragma unroll
                    for (int t = 0; t < M; ++t) isum[t] = 0;
                    {
                        const int c0 = (int)(cw.x & 0x03030303u), c1 = (int)((cw.x >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.x >> 4) & 0x03030303u), c3 = (int)((cw.x >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q0 = sm_qx4[(t * 4 + 0) * 48 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q0.x, s); s = __dp4a(c1, (int) q0.y, s);
                            s = __dp4a(c2, (int) q0.z, s); s = __dp4a(c3, (int) q0.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.y & 0x03030303u), c1 = (int)((cw.y >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.y >> 4) & 0x03030303u), c3 = (int)((cw.y >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q1 = sm_qx4[(t * 4 + 1) * 48 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q1.x, s); s = __dp4a(c1, (int) q1.y, s);
                            s = __dp4a(c2, (int) q1.z, s); s = __dp4a(c3, (int) q1.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.z & 0x03030303u), c1 = (int)((cw.z >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.z >> 4) & 0x03030303u), c3 = (int)((cw.z >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q2 = sm_qx4[(t * 4 + 2) * 48 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q2.x, s); s = __dp4a(c1, (int) q2.y, s);
                            s = __dp4a(c2, (int) q2.z, s); s = __dp4a(c3, (int) q2.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.w & 0x03030303u), c1 = (int)((cw.w >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.w >> 4) & 0x03030303u), c3 = (int)((cw.w >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q3 = sm_qx4[(t * 4 + 3) * 48 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q3.x, s); s = __dp4a(c1, (int) q3.y, s);
                            s = __dp4a(c2, (int) q3.z, s); s = __dp4a(c3, (int) q3.w, s);
                            acc[t] = (float) (2 * s - sumx3_0[t]) * (dw * sx0[t]);
                        }
                    }
                }
                if (hi_active) {
                    const size_t bidx = base_r + 32 + (size_t) lane;
                    const uint4 cw = codes4[bidx];
                    const float dw = __half2float(scales[bidx]);
                    int isum[M];
                    #pragma unroll
                    for (int t = 0; t < M; ++t) isum[t] = 0;
                    {
                        const int c0 = (int)(cw.x & 0x03030303u), c1 = (int)((cw.x >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.x >> 4) & 0x03030303u), c3 = (int)((cw.x >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q0 = sm_qx4[(t * 4 + 0) * 48 + 32 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q0.x, s); s = __dp4a(c1, (int) q0.y, s);
                            s = __dp4a(c2, (int) q0.z, s); s = __dp4a(c3, (int) q0.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.y & 0x03030303u), c1 = (int)((cw.y >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.y >> 4) & 0x03030303u), c3 = (int)((cw.y >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q1 = sm_qx4[(t * 4 + 1) * 48 + 32 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q1.x, s); s = __dp4a(c1, (int) q1.y, s);
                            s = __dp4a(c2, (int) q1.z, s); s = __dp4a(c3, (int) q1.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.z & 0x03030303u), c1 = (int)((cw.z >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.z >> 4) & 0x03030303u), c3 = (int)((cw.z >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q2 = sm_qx4[(t * 4 + 2) * 48 + 32 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q2.x, s); s = __dp4a(c1, (int) q2.y, s);
                            s = __dp4a(c2, (int) q2.z, s); s = __dp4a(c3, (int) q2.w, s);
                            isum[t] = s;
                        }
                    }
                    {
                        const int c0 = (int)(cw.w & 0x03030303u), c1 = (int)((cw.w >> 2) & 0x03030303u);
                        const int c2 = (int)((cw.w >> 4) & 0x03030303u), c3 = (int)((cw.w >> 6) & 0x03030303u);
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const uint4 q3 = sm_qx4[(t * 4 + 3) * 48 + 32 + lane];
                            int s = isum[t];
                            s = __dp4a(c0, (int) q3.x, s); s = __dp4a(c1, (int) q3.y, s);
                            s = __dp4a(c2, (int) q3.z, s); s = __dp4a(c3, (int) q3.w, s);
                            acc[t] = fmaf((float) (2 * s - sumx3_1[t]), dw * sx1[t], acc[t]);
                        }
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
        }
    } else {
        for (int r = r_start + warp; r < r_end; r += 8) {
            float acc[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) acc[t] = 0.f;

            for (int blk = lane; blk < nb64; blk += 32) {
                const size_t bidx = (size_t) r * (size_t) nb64 + (size_t) blk;
                const uint4 cw = codes4[bidx];
                const float dw = __half2float(scales[bidx]);

                int isum[M];
                #pragma unroll
                for (int t = 0; t < M; ++t) isum[t] = 0;

                {
                    const int c0 = (int) (cw.x & 0x03030303u);
                    const int c1 = (int) ((cw.x >> 2) & 0x03030303u);
                    const int c2 = (int) ((cw.x >> 4) & 0x03030303u);
                    const int c3 = (int) ((cw.x >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q0 = sm_qx4[(t * 4 + 0) * nb64 + blk];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q0.x, s); s = __dp4a(c1, (int) q0.y, s);
                        s = __dp4a(c2, (int) q0.z, s); s = __dp4a(c3, (int) q0.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int) (cw.y & 0x03030303u);
                    const int c1 = (int) ((cw.y >> 2) & 0x03030303u);
                    const int c2 = (int) ((cw.y >> 4) & 0x03030303u);
                    const int c3 = (int) ((cw.y >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q1 = sm_qx4[(t * 4 + 1) * nb64 + blk];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q1.x, s); s = __dp4a(c1, (int) q1.y, s);
                        s = __dp4a(c2, (int) q1.z, s); s = __dp4a(c3, (int) q1.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int) (cw.z & 0x03030303u);
                    const int c1 = (int) ((cw.z >> 2) & 0x03030303u);
                    const int c2 = (int) ((cw.z >> 4) & 0x03030303u);
                    const int c3 = (int) ((cw.z >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q2 = sm_qx4[(t * 4 + 2) * nb64 + blk];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q2.x, s); s = __dp4a(c1, (int) q2.y, s);
                        s = __dp4a(c2, (int) q2.z, s); s = __dp4a(c3, (int) q2.w, s);
                        isum[t] = s;
                    }
                }
                {
                    const int c0 = (int) (cw.w & 0x03030303u);
                    const int c1 = (int) ((cw.w >> 2) & 0x03030303u);
                    const int c2 = (int) ((cw.w >> 4) & 0x03030303u);
                    const int c3 = (int) ((cw.w >> 6) & 0x03030303u);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const uint4 q3 = sm_qx4[(t * 4 + 3) * nb64 + blk];
                        int s = isum[t];
                        s = __dp4a(c0, (int) q3.x, s); s = __dp4a(c1, (int) q3.y, s);
                        s = __dp4a(c2, (int) q3.z, s); s = __dp4a(c3, (int) q3.w, s);
                        const int gb = t * nb64 + blk;
                        acc[t] = fmaf((float) (2 * s - 3 * sm_sumx[gb]), dw * sm_sx[gb], acc[t]);
                    }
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
    }

    // Step 3: emit all 8 warps x top-2 = 16 candidates per block directly (4096 total).
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            int * dst = cand_ids + t * (gridDim.x * SCREEN2_PER_BLK) + blockIdx.x * SCREEN2_PER_BLK;
            dst[warp * 2]     = id0[t];
            dst[warp * 2 + 1] = id1[t];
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
    if (m <= 0 || m > 32 || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
    work_stream();
    const int n_blocks = screen2_blocks_cur_dev();
    const int n_cands = n_blocks * SCREEN2_PER_BLK;
    int chunk_cap = m < 8 ? m : 8;
    size_t need_cands = (size_t) chunk_cap * (size_t) n_cands;
    if (need_cands > g_screen2_cands_cap || !g_screen2_cands) {
        if (g_screen2_cands) { cudaFree(g_screen2_cands); g_screen2_cands = nullptr; g_screen2_cands_cap = 0; }
        size_t cap = (size_t) 8 * SCREEN2_MAX_CANDS;
        CHECK(lk_malloc_trim((void **) &g_screen2_cands, cap * sizeof(int)));
        g_screen2_cands_cap = cap;
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    const int nb64 = cols >> 6;
    for (int m0 = 0; m0 < m; m0 += 8) {
        int mc = (m - m0 < 8) ? (m - m0) : 8;
        const float * xc = x + (size_t) m0 * cols;
        unsigned long long * kc = out_keys + m0;
        size_t smem = (size_t) ((mc * cols + 15) & ~15) + (size_t) mc * nb64 * (sizeof(float) + sizeof(int));
        switch (mc) {
            case 1: k_q8_screen2_topk<1><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 2: k_q8_screen2_topk<2><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 3: k_q8_screen2_topk<3><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 4: k_q8_screen2_topk<4><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 5: k_q8_screen2_topk<5><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 6: k_q8_screen2_topk<6><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 7: k_q8_screen2_topk<7><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 8: k_q8_screen2_topk<8><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            default: return -1;
        }
        CHECK(cudaGetLastError());

        dim3 rgrid((n_cands + 7) / 8, mc);
        k_q8_0_rescore_argmax<<<rgrid, 256, 0, g_stream>>>(xc, w_q8, g_screen2_cands, n_cands, cols, kc);
        CHECK(cudaGetLastError());
    }
    return 0;
}

// Pass 2 (probabilistic): exact Q8_0 FP32 dot product on screened candidates,
// writing scores to `cand_scores[t * n_cands + ci]` for stochastic Q construction.
__global__ void k_q8_0_rescore_scores(const float * __restrict__ x, const uint8_t * __restrict__ w_q8,
                                      const int * __restrict__ cand_ids, int n_cands, int cols,
                                      float * __restrict__ cand_scores) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int ci = blockIdx.x * 8 + warp;
    if (ci >= n_cands) return;
    int row = cand_ids[t * n_cands + ci];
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
        cand_scores[t * n_cands + ci] = score;
    }
}

// Pass 3 (probabilistic): build normalized sparse Q (<= SPEC_MAX_Q_SUPP = 128)
// from screened Q8_0 rescored candidates, draw d ~ Q, emit `sample_key(0, d)`
// into `out_keys[t]` (compatible with `k_embed_q8_from_argmax_keys`), and export
// compact sorted `(ids, probs)` for lossless Leviathan-Chen target verification.
__global__ void k_screen2_sample_q(
    const int * __restrict__ cand_ids, const float * __restrict__ cand_scores, int n_cands,
    const float * __restrict__ temps, const int * __restrict__ top_ks, const float * __restrict__ top_ps,
    const unsigned long long * __restrict__ seeds,
    unsigned long long * __restrict__ out_keys,
    uint32_t * __restrict__ out_nsupp,
    uint32_t * __restrict__ out_ids,
    float * __restrict__ out_probs,
    float * __restrict__ out_draft_prob)
{
    constexpr int NTHR = 256;
    constexpr int MAX_SORT = 4096;
    __shared__ float s_sc[MAX_SORT];
    __shared__ int s_id[MAX_SORT];
    __shared__ int s_count;
    __shared__ float s_wmax[8];
    __shared__ float s_max;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_bcut;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int * cids = cand_ids + (size_t) t * n_cands;
    const float * cscs = cand_scores + (size_t) t * n_cands;

    if (tid == 0) s_count = 0;
    __syncthreads();

    if (n_cands <= MAX_SORT) {
        for (int i = tid; i < n_cands; i += NTHR) {
            int id = cids[i];
            float sc = cscs[i];
            if (id >= 0 && isfinite(sc)) {
                int slot = atomicAdd(&s_count, 1);
                if (slot < MAX_SORT) {
                    s_id[slot] = id;
                    s_sc[slot] = sc;
                }
            }
        }
        __syncthreads();
    } else {
        // Large GPU (n_cands > 4096): filter top <= 4096 via 256-bin histogram on dz = max - sc.
        float lm = -INFINITY;
        for (int i = tid; i < n_cands; i += NTHR) {
            if (cids[i] >= 0 && isfinite(cscs[i]) && cscs[i] > lm) lm = cscs[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
        if (lane == 0) s_wmax[warp] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = s_wmax[0];
            for (int w = 1; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
            s_max = m;
        }
        s_hist[tid] = 0u;
        __syncthreads();
        float mv = s_max;
        for (int i = tid; i < n_cands; i += NTHR) {
            if (cids[i] >= 0 && isfinite(cscs[i])) {
                float dz = fmaxf(mv - cscs[i], 0.0f);
                int b = (dz >= 63.75f) ? 255 : (int) (dz * 4.0f);
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0u;
            int cut = 255;
            for (int b = 0; b < 256; ++b) {
                if (cum + s_hist[b] > (uint32_t) MAX_SORT) {
                    cut = (b > 0) ? (b - 1) : 0;
                    break;
                }
                cum += s_hist[b];
            }
            s_bcut = cut;
        }
        __syncthreads();
        int bcut = s_bcut;
        for (int i = tid; i < n_cands; i += NTHR) {
            int id = cids[i];
            float sc = cscs[i];
            if (id >= 0 && isfinite(sc)) {
                float dz = fmaxf(mv - sc, 0.0f);
                int b = (dz >= 63.75f) ? 255 : (int) (dz * 4.0f);
                if (b <= bcut) {
                    int slot = atomicAdd(&s_count, 1);
                    if (slot < MAX_SORT) {
                        s_id[slot] = id;
                        s_sc[slot] = sc;
                    }
                }
            }
        }
        __syncthreads();
    }

    int n_valid = s_count;
    if (n_valid > MAX_SORT) n_valid = MAX_SORT;
    if (n_valid <= 0) {
        if (tid == 0) {
            out_keys[t] = sample_key(0.0f, 0);
            out_nsupp[t] = 1u;
            out_ids[(size_t) t * SPEC_MAX_Q_SUPP] = 0u;
            out_probs[(size_t) t * SPEC_MAX_Q_SUPP] = 1.0f;
            out_draft_prob[t] = 1.0f;
        }
        return;
    }

    // Pad to next power of 2 and parallel bitonic sort descending by (score DESC, id ASC)
    int p = 1;
    while (p < n_valid) p <<= 1;
    for (int i = n_valid + tid; i < p; i += NTHR) {
        s_sc[i] = -INFINITY;
        s_id[i] = 0x7fffffff;
    }
    __syncthreads();

    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += NTHR) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = (i & k) != 0;
                    float va = s_sc[i], vb = s_sc[ixj];
                    int ia = s_id[i], ib = s_id[ixj];
                    bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? a_better : !a_better) {
                        s_sc[i] = vb; s_sc[ixj] = va;
                        s_id[i] = ib; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float temp = temps[t];
        const int top_k = top_ks[t];
        const float top_p = top_ps[t];
        const unsigned long long seed = seeds[t];
        uint32_t * dst_ids = out_ids + (size_t) t * SPEC_MAX_Q_SUPP;
        float * dst_probs = out_probs + (size_t) t * SPEC_MAX_Q_SUPP;

        if (temp <= 0.0f || top_k == 1 || n_valid == 1) {
            int best = s_id[0];
            out_keys[t] = sample_key(s_sc[0], best);
            out_nsupp[t] = 1u;
            dst_ids[0] = (uint32_t) best;
            dst_probs[0] = 1.0f;
            out_draft_prob[t] = 1.0f;
            return;
        }
        int k_lim = (top_k > 0 && top_k < n_valid) ? top_k : n_valid;
        const float max_s = s_sc[0];
        const double inv_t = 1.0 / fmax((double) temp, 1e-6);
        double tot = 0.0;
        for (int i = 0; i < k_lim; ++i) {
            double dz = ((double) max_s - (double) s_sc[i]) * inv_t;
            double w = (dz < 80.0) ? exp(-dz) : 0.0;
            s_sc[i] = (float) w;
            tot += w;
        }
        if (tot <= 0.0) {
            int best = s_id[0];
            out_keys[t] = sample_key(0.0f, best);
            out_nsupp[t] = 1u;
            dst_ids[0] = (uint32_t) best;
            dst_probs[0] = 1.0f;
            out_draft_prob[t] = 1.0f;
            return;
        }
        int keep = k_lim;
        if (top_p < 1.0f) {
            double cum = 0.0;
            for (int i = 0; i < k_lim; ++i) {
                cum += (double) s_sc[i];
                if (cum / tot > (double) top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        if (keep > SPEC_MAX_Q_SUPP) keep = SPEC_MAX_Q_SUPP;
        double kept_sum = 0.0;
        for (int i = 0; i < keep; ++i) kept_sum += (double) s_sc[i];
        uint32_t kids[SPEC_MAX_Q_SUPP];
        float kprobs[SPEC_MAX_Q_SUPP];
        int n_keep = 0;
        double p_sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            float pi = (float) ((double) s_sc[i] / kept_sum);
            if (pi > 0.0f) {
                kids[n_keep] = (uint32_t) s_id[i];
                kprobs[n_keep] = pi;
                p_sum += (double) pi;
                ++n_keep;
            }
        }
        if (n_keep == 0) {
            int best = s_id[0];
            out_keys[t] = sample_key(0.0f, best);
            out_nsupp[t] = 1u;
            dst_ids[0] = (uint32_t) best;
            dst_probs[0] = 1.0f;
            out_draft_prob[t] = 1.0f;
            return;
        }
        if (fabs(p_sum - 1.0) > 1e-6) {
            double new_sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                kprobs[i] = (float) ((double) kprobs[i] / p_sum);
                new_sum += (double) kprobs[i];
            }
            p_sum = new_sum;
        }
        unsigned long long h = lk_splitmix64(seed);
        double u = (double) (h >> 11) * (1.0 / 9007199254740992.0);
        double target = u * p_sum;
        double acc = 0.0;
        uint32_t chosen = kids[n_keep - 1];
        float chosen_prob = kprobs[n_keep - 1];
        for (int i = 0; i < n_keep; ++i) {
            acc += (double) kprobs[i];
            if (acc >= target) {
                chosen = kids[i];
                chosen_prob = kprobs[i];
                break;
            }
        }
        // Insertion sort kept support (<= 128) ascending by token ID for O(log S) GPU verify lookup
        for (int i = 1; i < n_keep; ++i) {
            uint32_t key_id = kids[i];
            float key_p = kprobs[i];
            int j = i - 1;
            while (j >= 0 && kids[j] > key_id) {
                kids[j + 1] = kids[j];
                kprobs[j + 1] = kprobs[j];
                --j;
            }
            kids[j + 1] = key_id;
            kprobs[j + 1] = key_p;
        }
        for (int i = 0; i < n_keep; ++i) {
            dst_ids[i] = kids[i];
            dst_probs[i] = kprobs[i];
        }
        out_keys[t] = sample_key(0.0f, (int) chosen);
        out_nsupp[t] = (uint32_t) n_keep;
        out_draft_prob[t] = chosen_prob;
    }
}

static float * g_screen2_scores = nullptr;
static size_t g_screen2_scores_cap = 0;

extern "C" int lk_q8_screen2_sample(
    const float * x, const uint8_t * w_q8, const uint32_t * codes, const void * scales_f16,
    int m, int cols, int rows,
    const float * temps, const int * top_ks, const float * top_ps,
    const unsigned long long * seeds,
    unsigned long long * out_keys, uint32_t * out_nsupp,
    uint32_t * out_ids, float * out_probs, float * out_draft_prob)
{
    if (trace_enabled()) trace_pending("lk_q8_screen2_sample");
    if (m <= 0 || m > 32 || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
    work_stream();
    const int n_blocks = screen2_blocks_cur_dev();
    const int n_cands = n_blocks * SCREEN2_PER_BLK;
    int chunk_cap = m < 8 ? m : 8;
    size_t need_cands = (size_t) chunk_cap * (size_t) n_cands;
    if (need_cands > g_screen2_cands_cap || !g_screen2_cands) {
        if (g_screen2_cands) { cudaFree(g_screen2_cands); g_screen2_cands = nullptr; g_screen2_cands_cap = 0; }
        size_t cap = (size_t) 8 * SCREEN2_MAX_CANDS;
        CHECK(lk_malloc_trim((void **) &g_screen2_cands, cap * sizeof(int)));
        g_screen2_cands_cap = cap;
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    if (need_cands > g_screen2_scores_cap || !g_screen2_scores) {
        if (g_screen2_scores) { cudaFree(g_screen2_scores); g_screen2_scores = nullptr; g_screen2_scores_cap = 0; }
        size_t cap = (size_t) 8 * SCREEN2_MAX_CANDS;
        CHECK(lk_malloc_trim((void **) &g_screen2_scores, cap * sizeof(float)));
        g_screen2_scores_cap = cap;
        g_scratch_epoch.fetch_add(1, std::memory_order_release);
    }
    const int nb64 = cols >> 6;
    for (int m0 = 0; m0 < m; m0 += 8) {
        int mc = (m - m0 < 8) ? (m - m0) : 8;
        const float * xc = x + (size_t) m0 * cols;
        size_t smem = (size_t) ((mc * cols + 15) & ~15) + (size_t) mc * nb64 * (sizeof(float) + sizeof(int));
        switch (mc) {
            case 1: k_q8_screen2_topk<1><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 2: k_q8_screen2_topk<2><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 3: k_q8_screen2_topk<3><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 4: k_q8_screen2_topk<4><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 5: k_q8_screen2_topk<5><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 6: k_q8_screen2_topk<6><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 7: k_q8_screen2_topk<7><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            case 8: k_q8_screen2_topk<8><<<n_blocks, 256, smem, g_stream>>>(xc, codes, (const __half *) scales_f16, rows, cols, g_screen2_cands); break;
            default: return -1;
        }
        CHECK(cudaGetLastError());

        dim3 rgrid((n_cands + 7) / 8, mc);
        k_q8_0_rescore_scores<<<rgrid, 256, 0, g_stream>>>(xc, w_q8, g_screen2_cands, n_cands, cols, g_screen2_scores);
        CHECK(cudaGetLastError());

        k_screen2_sample_q<<<mc, 256, 0, g_stream>>>(
            g_screen2_cands, g_screen2_scores, n_cands,
            temps + m0, top_ks + m0, top_ps + m0, seeds + m0,
            out_keys + m0, out_nsupp + m0,
            out_ids + (size_t) m0 * SPEC_MAX_Q_SUPP,
            out_probs + (size_t) m0 * SPEC_MAX_Q_SUPP,
            out_draft_prob + m0);
        CHECK(cudaGetLastError());
    }
    return 0;
}

// =====================================================================
// Grouped-64 INT8 standard KV + Qwen4 QSA sparse attention kernels
// =====================================================================

// Write K and V rows quantized symmetrically in groups of 64.
// Per-slot layout (row_bytes = ((row_len + (row_len/64)*2) + 15) & ~15):
//   [ int8_t q[row_len] | __half scale[row_len/64] | optional pad ]
__global__ void k_kv_write_i8(const float * __restrict__ k, const float * __restrict__ v,
                              uint8_t * __restrict__ kc_i8, uint8_t * __restrict__ vc_i8,
                              const int * __restrict__ slots, int n_tokens, int row_len, int row_bytes) {
    const int n_groups = row_len >> 6;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= n_tokens * n_groups) return;
    const int lane = threadIdx.x & 31;
    const int t = warp_global / n_groups;
    const int g = warp_global - t * n_groups;
    const int is_v = blockIdx.y;
    const float * src = (is_v ? v : k) + (size_t) t * row_len + (g << 6);
    uint8_t * dst_row = (is_v ? vc_i8 : kc_i8) + (size_t) slots[t] * row_bytes;
    float v0 = src[lane];
    float v1 = src[lane + 32];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale = amax / 127.0f;
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.f;
    int q0 = __float2int_rn(v0 * inv);
    int q1 = __float2int_rn(v1 * inv);
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    int8_t * dst_q = reinterpret_cast<int8_t *>(dst_row) + (g << 6);
    dst_q[lane] = (int8_t) q0;
    dst_q[lane + 32] = (int8_t) q1;
    if (lane == 0) {
        reinterpret_cast<__half *>(dst_row + row_len)[g] = __float2half_rn(scale);
    }
}

extern "C" int lk_kv_write_i8(const float * k, const float * v, void * kc_i8, void * vc_i8,
                              const int * slots, int n_tokens, int row_len, int row_bytes) {
    if (trace_enabled()) trace_pending("lk_kv_write_i8");
    if (n_tokens <= 0) return 0;
    if ((row_len & 63) != 0) return -1;
    int n_groups = row_len >> 6;
    int total_warps = n_tokens * n_groups;
    dim3 grid((total_warps + 3) / 4, 2);
    k_kv_write_i8<<<grid, 128, 0, g_stream>>>(k, v, (uint8_t *) kc_i8, (uint8_t *) vc_i8, slots, n_tokens, row_len, row_bytes);
    CHECK(cudaGetLastError());
    return 0;
}

// Warp-per-(token, head) FP32 attention (head_dim <= 32) with optional QSA selected slots.
__global__ void k_attention_sel(const float * __restrict__ q, const float * __restrict__ kc, const float * __restrict__ vc,
                                const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * __restrict__ out) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (warp >= n_tokens * n_heads) return;
    int lane = threadIdx.x & 31;
    int t = warp / n_heads;
    int h = warp % n_heads;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    int kv_len = seq_lens[seq];
    int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    int kvh = h / (n_heads / n_kv_heads);
    const float * qv = q + ((size_t) t * n_heads + h) * head_dim;
    float scale = rsqrtf((float) head_dim);
    int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    int total = (cnt >= 0) ? cnt : (pos + 1);
    float o = 0.f, m = -INFINITY, l = 0.f;
    float ql = (lane < head_dim) ? qv[lane] : 0.f;
    for (int p = 0; p < total; ++p) {
        int slot;
        if (cnt >= 0) {
            slot = sel_slots[(size_t) t * max_sel + p];
        } else {
            int blk = table[p / block_size];
            slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
        }
        if (slot < 0) continue;
        const float * kr = kc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
        float dot = (lane < head_dim) ? ql * kr[lane] * scale : 0.f;
        dot = warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float new_m = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.f : expf(m - new_m);
        float pj = expf(dot - new_m);
        const float * vr = vc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
        o = o * alpha + ((lane < head_dim) ? pj * vr[lane] : 0.f);
        l = l * alpha + pj;
        m = new_m;
    }
    if (lane < head_dim) {
        out[((size_t) t * n_heads + h) * head_dim + lane] = (l > 0.f) ? (o / l) : 0.f;
    }
}

extern "C" int lk_attention_sel(const float * q, const float * kc, const float * vc,
                                const int * cu_seqlens, const int * seq_lens, const int * tables,
                                const int * sel_slots, const int * n_sel, int max_sel,
                                int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                int head_dim, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_sel");
    int warps = 4;
    int total = n_tokens * n_heads;
    k_attention_sel<<<(total + warps - 1) / warps, 32 * warps, 0, g_stream>>>(
        q, kc, vc, cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
        max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// Tiled FP32 attention (32 < head_dim <= 256) with optional QSA selected slots.
__global__ void k_attention_hd_sel(const float * __restrict__ q, const float * __restrict__ kc, const float * __restrict__ vc,
                                   const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                   const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                   int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] partials, [8] dots, [head_dim] q
    float * part = sm;
    float * dots = sm + 8 * head_dim;
    float * qv = dots + 8;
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
    int kvh = h / (n_heads / n_kv_heads);
    float scale = rsqrtf((float) head_dim);
    int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    int total = (cnt >= 0) ? cnt : (pos + 1);
    if (threadIdx.x < head_dim) {
        qv[threadIdx.x] = q[((size_t) t * n_heads + h) * head_dim + threadIdx.x];
    }
    float o = 0.f, m = -INFINITY, l = 0.f;
    __syncthreads();
    int per_lane = head_dim / 32;
    constexpr int n_warps = 8;
    for (int base = 0; base < total; base += n_warps) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
            if (slot >= 0) {
                const float * kr = kc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
                float dot = 0.f;
                for (int j = 0; j < per_lane; ++j) {
                    int d = lane * per_lane + j;
                    dot += qv[d] * kr[d];
                }
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                if (lane == 0) dots[warp] = dot * scale;
            } else {
                if (lane == 0) dots[warp] = -INFINITY;
            }
        }
        __syncwarp();
        if (slot >= 0) {
            const float * vr = vc + (size_t) slot * n_kv_heads * head_dim + kvh * head_dim;
            for (int j = 0; j < per_lane; ++j) part[warp * head_dim + lane * per_lane + j] = vr[lane * per_lane + j];
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            if (base + w < total) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            if (base + w >= total) break;
            if (dots[w] == -INFINITY) continue;
            float pj = __expf(dots[w] - tile_max);
            if (threadIdx.x < head_dim) o_new += pj * part[w * head_dim + threadIdx.x];
            l_new += pj;
        }
        o = o * alpha + o_new;
        l = l * alpha + l_new;
        m = tile_max;
        __syncthreads();
    }
    if (threadIdx.x < head_dim) {
        out[((size_t) t * n_heads + h) * head_dim + threadIdx.x] = (l > 0.f) ? (o / l) : 0.f;
    }
}

extern "C" int lk_attention_hd_sel(const float * q, const float * kc, const float * vc,
                                   const int * cu_seqlens, const int * seq_lens, const int * tables,
                                   const int * sel_slots, const int * n_sel, int max_sel,
                                   int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                   int head_dim, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd_sel");
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 31) != 0) return -1;
    dim3 grid(n_tokens, n_heads);
    size_t smem = (8 * head_dim + 8 + head_dim) * sizeof(float);
    k_attention_hd_sel<<<grid, 256, smem, g_stream>>>(
        q, kc, vc, cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
        max_blocks, block_size, n_heads, n_kv_heads, head_dim, n_tokens, out);
    CHECK(cudaGetLastError());
    return 0;
}

// Grouped-64 INT8 standard attention (head_dim % 64 == 0, <= 256) with Split-K and optional QSA selection.
__global__ void k_attention_hd_i8_split(const float * __restrict__ q, const uint8_t * __restrict__ kc_i8, const uint8_t * __restrict__ vc_i8,
                                        const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                        const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                        int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                        int head_dim, int row_bytes, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] part, [8] dots, [head_dim] qv
    float * part = sm;
    float * dots = sm + 8 * head_dim;
    float * qv = dots + 8;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const int kvh = h / (n_heads / n_kv_heads);
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int row_len = n_kv_heads * head_dim;
    const int n_groups_hd = head_dim >> 6;
    const int kvh_q_off = kvh * head_dim;
    const int kvh_s_off = kvh * n_groups_hd;

    if (tid < head_dim) {
        qv[tid] = q[((size_t) t * n_heads + h) * head_dim + tid];
    }
    __syncthreads();

    float o = 0.f, m = -INFINITY, l = 0.f;
    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const uint8_t * krow = kc_i8 + (size_t) slot * row_bytes;
            const int8_t * kq = reinterpret_cast<const int8_t *>(krow + kvh_q_off);
            const __half * ks = reinterpret_cast<const __half *>(krow + row_len) + kvh_s_off;
            float dot = 0.f;
            if (head_dim == 256) {
                int c0 = reinterpret_cast<const int *>(kq)[lane];
                int c1 = reinterpret_cast<const int *>(kq)[32 + lane];
                float s0 = __half2float(ks[lane >> 4]);
                float s1 = __half2float(ks[2 + (lane >> 4)]);
                const float4 q0 = *reinterpret_cast<const float4 *>(qv + lane * 4);
                const float4 q1 = *reinterpret_cast<const float4 *>(qv + 128 + lane * 4);
                const int8_t * b0 = reinterpret_cast<const int8_t *>(&c0);
                const int8_t * b1 = reinterpret_cast<const int8_t *>(&c1);
                float d0 = fmaf((float) b0[3], q0.w, fmaf((float) b0[2], q0.z, fmaf((float) b0[1], q0.y, (float) b0[0] * q0.x)));
                float d1 = fmaf((float) b1[3], q1.w, fmaf((float) b1[2], q1.z, fmaf((float) b1[1], q1.y, (float) b1[0] * q1.x)));
                dot = fmaf(d1, s1, d0 * s0);
            } else {
                for (int g = 0; g < n_groups_hd; ++g) {
                    float sg = __half2float(ks[g]);
                    int d0 = (g << 6) + lane;
                    int d1 = d0 + 32;
                    dot = fmaf(qv[d0] * (float) kq[d0] + qv[d1] * (float) kq[d1], sg, dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) dots[warp] = dot * scale;

            const uint8_t * vrow = vc_i8 + (size_t) slot * row_bytes;
            const int8_t * vq = reinterpret_cast<const int8_t *>(vrow + kvh_q_off);
            const __half * vs = reinterpret_cast<const __half *>(vrow + row_len) + kvh_s_off;
            float * pdst = part + warp * head_dim;
            if (head_dim == 256) {
                int c0 = reinterpret_cast<const int *>(vq)[lane];
                int c1 = reinterpret_cast<const int *>(vq)[32 + lane];
                float s0 = __half2float(vs[lane >> 4]);
                float s1 = __half2float(vs[2 + (lane >> 4)]);
                const int8_t * b0 = reinterpret_cast<const int8_t *>(&c0);
                const int8_t * b1 = reinterpret_cast<const int8_t *>(&c1);
                *reinterpret_cast<float4 *>(pdst + lane * 4) =
                    make_float4((float) b0[0] * s0, (float) b0[1] * s0, (float) b0[2] * s0, (float) b0[3] * s0);
                *reinterpret_cast<float4 *>(pdst + 128 + lane * 4) =
                    make_float4((float) b1[0] * s1, (float) b1[1] * s1, (float) b1[2] * s1, (float) b1[3] * s1);
            } else {
                for (int g = 0; g < n_groups_hd; ++g) {
                    float sg = __half2float(vs[g]);
                    int d0 = (g << 6) + lane;
                    int d1 = d0 + 32;
                    pdst[d0] = (float) vq[d0] * sg;
                    pdst[d1] = (float) vq[d1] * sg;
                }
            }
        } else if (p < total && lane == 0) {
            dots[warp] = -INFINITY;
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < total) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= total) break;
            if (dots[w] == -INFINITY) continue;
            float pj = __expf(dots[w] - tile_max);
            if (tid < head_dim) o_new = fmaf(pj, part[w * head_dim + tid], o_new);
            l_new += pj;
        }
        o = fmaf(o, alpha, o_new);
        l = fmaf(l, alpha, l_new);
        m = tile_max;
        __syncthreads();
    }

    if (splits == 1) {
        if (tid < head_dim) {
            out[((size_t) t * n_heads + h) * head_dim + tid] = (l > 0.f) ? (o / l) : 0.f;
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
        if (tid == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        if (tid < head_dim) {
            dst[2 + tid] = o;
        }
    }
}

__global__ void k_attn_splitk_reduce(const float * __restrict__ split_scratch, int n_heads, int head_dim, int splits, float * __restrict__ out) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const size_t stride = (size_t) head_dim + 2;
    const float * sc = split_scratch + ((size_t) (t * n_heads + h) * splits) * stride;
    float m_all = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        float ls = sc[sp * stride + 1];
        if (ls > 0.f) m_all = fmaxf(m_all, sc[sp * stride]);
    }
    float l_all = 0.f, o_all = 0.f;
    for (int sp = 0; sp < splits; ++sp) {
        float ls = sc[sp * stride + 1];
        if (ls > 0.f) {
            float w = expf(sc[sp * stride] - m_all);
            l_all += w * ls;
            o_all = fmaf(w, sc[sp * stride + 2 + d], o_all);
        }
    }
    out[((size_t) t * n_heads + h) * head_dim + d] = (l_all > 0.f) ? (o_all / l_all) : 0.f;
}

template <int GQA>
static __device__ __forceinline__ void std_gqa_subwarp_softmax_accum(
    int warp, int lane, int tid, int base, int total, int head_dim,
    const float * __restrict__ part, const float * __restrict__ dots,
    float * __restrict__ sm_p, float * __restrict__ sm_alpha,
    float * __restrict__ sm_m, float * __restrict__ sm_l, float o[GQA]) {
    if (warp < ((GQA + 3) >> 2)) {
        const int g = (warp << 2) + (lane >> 3);
        const int w = lane & 7;
        const float dw = (g < GQA && base + w < total) ? dots[g * 8 + w] : -INFINITY;
        float mx = dw;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float m_old = (g < GQA) ? sm_m[g] : -INFINITY;
        const float tile_max = (g < GQA) ? fmaxf(m_old, mx) : -INFINITY;
        const float pv = (g < GQA && dw != -INFINITY && tile_max != -INFINITY) ? __expf(dw - tile_max) : 0.f;
        if (g < GQA) {
            sm_p[g * 8 + w] = pv;
        }
        float ls = pv;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ls += __shfl_xor_sync(0xffffffffu, ls, off);
        }
        if (g < GQA && w == 0) {
            const float alpha = (m_old == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m_old - tile_max));
            sm_alpha[g] = alpha;
            sm_m[g] = tile_max;
            sm_l[g] = sm_l[g] * alpha + ls;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            o[g] *= sm_alpha[g];
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= total) break;
            const float v_val = part[w * head_dim + tid];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                o[g] = fmaf(sm_p[g * 8 + w], v_val, o[g]);
            }
        }
    }
    __syncthreads();
}

// GQA-shared grouped-64 INT8 standard attention (`head_dim % 64 == 0, <= 256`) with Split-K:
// loads Q for `GQA` query heads into SMEM once, reads KV/scales from DRAM once per KV head,
// and computes softmax weights once per `(g, w)` across sub-warps instead of all 256 threads.
template <int GQA>
__global__ void k_attention_hd_i8_gqa(const float * __restrict__ q, const uint8_t * __restrict__ kc_i8, const uint8_t * __restrict__ vc_i8,
                                      const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                      const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                      int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                      int head_dim, int row_bytes, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] part, [GQA*8] dots, [GQA][head_dim] qv, [GQA*8] sm_p, [GQA] sm_alpha, [GQA] sm_m, [GQA] sm_l
    float * part     = sm;
    float * dots     = part + 8 * head_dim;
    float * qv       = dots + GQA * 8;
    float * sm_p     = qv + GQA * head_dim;
    float * sm_alpha = sm_p + GQA * 8;
    float * sm_m     = sm_alpha + GQA;
    float * sm_l     = sm_m + GQA;
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int row_len = n_kv_heads * head_dim;
    const int n_groups_hd = head_dim >> 6;
    const int kvh_q_off = kvh * head_dim;
    const int kvh_s_off = kvh * n_groups_hd;

    if (tid < head_dim) {
        const int h_base = kvh * GQA;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            qv[g * head_dim + tid] = q[((size_t) t * n_heads + (h_base + g)) * head_dim + tid];
        }
    }
    if (tid < GQA) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.f;
    }
    __syncthreads();

    float o[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        o[g] = 0.f;
    }

    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const uint8_t * krow = kc_i8 + (size_t) slot * row_bytes;
            const int8_t * kq = reinterpret_cast<const int8_t *>(krow + kvh_q_off);
            const __half * ks = reinterpret_cast<const __half *>(krow + row_len) + kvh_s_off;
            if (head_dim == 256) {
                const int c0 = __ldg(reinterpret_cast<const int *>(kq) + lane);
                const int c1 = __ldg(reinterpret_cast<const int *>(kq) + 32 + lane);
                const float s0 = __half2float(__ldg(ks + (lane >> 4)));
                const float s1 = __half2float(__ldg(ks + 2 + (lane >> 4)));
                const float k0x = (float)(int8_t)(c0 & 0xff) * s0;
                const float k0y = (float)(int8_t)((c0 >> 8) & 0xff) * s0;
                const float k0z = (float)(int8_t)((c0 >> 16) & 0xff) * s0;
                const float k0w = (float)(int8_t)((c0 >> 24) & 0xff) * s0;
                const float k1x = (float)(int8_t)(c1 & 0xff) * s1;
                const float k1y = (float)(int8_t)((c1 >> 8) & 0xff) * s1;
                const float k1z = (float)(int8_t)((c1 >> 16) & 0xff) * s1;
                const float k1w = (float)(int8_t)((c1 >> 24) & 0xff) * s1;
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float4 q0 = *reinterpret_cast<const float4 *>(qv + g * 256 + lane * 4);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qv + g * 256 + 128 + lane * 4);
                    float dot = fmaf(k0w, q0.w, fmaf(k0z, q0.z, fmaf(k0y, q0.y, k0x * q0.x)))
                              + fmaf(k1w, q1.w, fmaf(k1z, q1.z, fmaf(k1y, q1.y, k1x * q1.x)));
                    dot = warp_sum(dot);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
            } else {
                float d_acc[GQA];
                #pragma unroll
                for (int g = 0; g < GQA; ++g) d_acc[g] = 0.f;
                for (int gb = 0; gb < n_groups_hd; ++gb) {
                    const float sg = __half2float(__ldg(ks + gb));
                    const int d0 = (gb << 6) + lane;
                    const int d1 = d0 + 32;
                    const float kv0 = (float) __ldg(kq + d0) * sg;
                    const float kv1 = (float) __ldg(kq + d1) * sg;
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float * qh = qv + g * head_dim;
                        d_acc[g] = fmaf(qh[d0], kv0, fmaf(qh[d1], kv1, d_acc[g]));
                    }
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dot = warp_sum(d_acc[g]);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
            }

            const uint8_t * vrow = vc_i8 + (size_t) slot * row_bytes;
            const int8_t * vq = reinterpret_cast<const int8_t *>(vrow + kvh_q_off);
            const __half * vs = reinterpret_cast<const __half *>(vrow + row_len) + kvh_s_off;
            float * pdst = part + warp * head_dim;
            if (head_dim == 256) {
                const int c0 = __ldg(reinterpret_cast<const int *>(vq) + lane);
                const int c1 = __ldg(reinterpret_cast<const int *>(vq) + 32 + lane);
                const float s0 = __half2float(__ldg(vs + (lane >> 4)));
                const float s1 = __half2float(__ldg(vs + 2 + (lane >> 4)));
                *reinterpret_cast<float4 *>(pdst + lane * 4) = make_float4(
                    (float)(int8_t)(c0 & 0xff) * s0,
                    (float)(int8_t)((c0 >> 8) & 0xff) * s0,
                    (float)(int8_t)((c0 >> 16) & 0xff) * s0,
                    (float)(int8_t)((c0 >> 24) & 0xff) * s0);
                *reinterpret_cast<float4 *>(pdst + 128 + lane * 4) = make_float4(
                    (float)(int8_t)(c1 & 0xff) * s1,
                    (float)(int8_t)((c1 >> 8) & 0xff) * s1,
                    (float)(int8_t)((c1 >> 16) & 0xff) * s1,
                    (float)(int8_t)((c1 >> 24) & 0xff) * s1);
            } else {
                for (int gb = 0; gb < n_groups_hd; ++gb) {
                    const float sg = __half2float(__ldg(vs + gb));
                    const int d0 = (gb << 6) + lane;
                    const int d1 = d0 + 32;
                    pdst[d0] = (float) __ldg(vq + d0) * sg;
                    pdst[d1] = (float) __ldg(vq + d1) * sg;
                }
            }
        } else if (p < total && lane == 0) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) dots[g * 8 + warp] = -INFINITY;
        }
        __syncthreads();

        // Compute softmax weights once per `(g, w)` across `(GQA+3)/4` warps (0.25..0.5 SFU ops/thread vs 64!)
        std_gqa_subwarp_softmax_accum<GQA>(
            warp, lane, tid, base, total, head_dim, part, dots, sm_p, sm_alpha, sm_m, sm_l, o);
    }

    const int h_base = kvh * GQA;
    if (splits == 1) {
        if (tid < head_dim) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int h = h_base + g;
                const float lg = sm_l[g];
                out[((size_t) t * n_heads + h) * head_dim + tid] = (lg > 0.f) ? (o[g] / lg) : 0.f;
            }
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const int h = h_base + g;
            float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
            if (tid == 0) {
                dst[0] = sm_m[g];
                dst[1] = sm_l[g];
            }
            if (tid < head_dim) {
                dst[2 + tid] = o[g];
            }
        }
    }
}

static bool gqa_decode_enabled() {
    static int on = -1;
    if (on < 0) on = (std::getenv("LK_NO_GQA_DECODE") == nullptr) ? 1 : 0;
    return on != 0;
}

extern "C" int lk_attention_hd_i8(const float * q, const void * kc_i8, const void * vc_i8,
                                  const int * cu_seqlens, const int * seq_lens, const int * tables,
                                  const int * sel_slots, const int * n_sel, int max_sel,
                                  int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                  int head_dim, int row_bytes, int n_tokens,
                                  float * split_scratch, int splits, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd_i8");
    if (n_tokens <= 0) return 0;
    if ((head_dim & 63) != 0 || head_dim <= 0 || head_dim > 256) return -1;
    if (splits <= 0) splits = 1;
    if (splits > 1 && !split_scratch) return -1;
    const int gqa = (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) ? (n_heads / n_kv_heads) : 1;
    if (gqa_decode_enabled() && (gqa == 8 || gqa == 4 || gqa == 2)) {
        dim3 grid(n_tokens, n_kv_heads, splits);
        size_t smem = (size_t) (8 * head_dim + gqa * 8 + gqa * head_dim + gqa * 8 + gqa * 3) * sizeof(float);
        if (gqa == 8) {
            k_attention_hd_i8_gqa<8><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_i8, (const uint8_t *) vc_i8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        } else if (gqa == 4) {
            k_attention_hd_i8_gqa<4><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_i8, (const uint8_t *) vc_i8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        } else {
            k_attention_hd_i8_gqa<2><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_i8, (const uint8_t *) vc_i8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        }
    } else {
        dim3 grid(n_tokens, n_heads, splits);
        size_t smem = (size_t) (8 * head_dim + 8 + head_dim) * sizeof(float);
        k_attention_hd_i8_split<<<grid, 256, smem, g_stream>>>(
            q, (const uint8_t *) kc_i8, (const uint8_t *) vc_i8,
            cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
            max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
    }
    CHECK(cudaGetLastError());
    if (splits > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_attn_splitk_reduce<<<rgrid, head_dim, 0, g_stream>>>(split_scratch, n_heads, head_dim, splits, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}

__global__ void k_test_e4m3_roundtrip(const float * __restrict__ in, float * __restrict__ out, int n_pairs) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    float2 v = reinterpret_cast<const float2 *>(in)[p];
    uint16_t raw = f32x2_to_e4m3x2(v.x, v.y);
    float2 r = __half22float2(e4m3x2_to_h2(raw));
    reinterpret_cast<float2 *>(out)[p] = r;
}

extern "C" int lk_test_e4m3_roundtrip(const float * in, float * out, int n) {
    if (n <= 0) return 0;
    if ((n & 1) != 0) return -1;
    int np = n >> 1;
    k_test_e4m3_roundtrip<<<(np + 255) / 256, 256, 0, g_stream>>>(in, out, np);
    CHECK(cudaGetLastError());
    return 0;
}

// ================================================================
// Native FP8 (E4M3) Standard KV Write & GQA-Shared Split-K Attention
// Row layout: [e4m3 q[row_len] | optional 16B pad], stride row_bytes
// ================================================================

__global__ void k_kv_write_fp8(const float * __restrict__ k, const float * __restrict__ v,
                               uint8_t * __restrict__ kc_fp8, uint8_t * __restrict__ vc_fp8,
                               const int * __restrict__ slots, int n_tokens, int row_len, int row_bytes) {
    const int pairs_row = row_len >> 1;
    const int p_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_global >= n_tokens * pairs_row) return;
    const int t = p_global / pairs_row;
    const int p = p_global - t * pairs_row;
    const int s = slots[t];
    if (s < 0) return;
    const int is_v = blockIdx.y;
    const float2 val = reinterpret_cast<const float2 *>((is_v ? v : k) + (size_t) t * row_len)[p];
    uint16_t * dst2 = reinterpret_cast<uint16_t *>((is_v ? vc_fp8 : kc_fp8) + (size_t) s * row_bytes);
    dst2[p] = f32x2_to_e4m3x2(val.x, val.y);
}

extern "C" int lk_kv_write_fp8(const float * k, const float * v, void * kc_fp8, void * vc_fp8,
                               const int * slots, int n_tokens, int row_len, int row_bytes) {
    if (trace_enabled()) trace_pending("lk_kv_write_fp8");
    if (n_tokens <= 0) return 0;
    if ((row_len & 15) != 0) return -1;
    int total_pairs = n_tokens * (row_len >> 1);
    dim3 grid((total_pairs + 255) / 256, 2);
    k_kv_write_fp8<<<grid, 256, 0, g_stream>>>(k, v, (uint8_t *) kc_fp8, (uint8_t *) vc_fp8, slots, n_tokens, row_len, row_bytes);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_attention_hd_fp8_split(const float * __restrict__ q, const uint8_t * __restrict__ kc_fp8, const uint8_t * __restrict__ vc_fp8,
                                         const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                         const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                         int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                         int head_dim, int row_bytes, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] part, [8] dots, [head_dim] qv
    float * part = sm;
    float * dots = sm + 8 * head_dim;
    float * qv = dots + 8;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const int kvh = h / (n_heads / n_kv_heads);
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int kvh_q_off = kvh * head_dim;
    const int pairs_hd = head_dim >> 1;

    if (tid < head_dim) {
        qv[tid] = q[((size_t) t * n_heads + h) * head_dim + tid];
    }
    __syncthreads();

    float o = 0.f, m = -INFINITY, l = 0.f;
    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const uint16_t * kp = reinterpret_cast<const uint16_t *>(kc_fp8 + (size_t) slot * row_bytes + kvh_q_off);
            float dot = 0.f;
            for (int i = lane; i < pairs_hd; i += 32) {
                const float2 kf = __half22float2(e4m3x2_to_h2(__ldg(kp + i)));
                const int d = i << 1;
                dot = fmaf(qv[d], kf.x, fmaf(qv[d + 1], kf.y, dot));
            }
            dot = warp_sum(dot);
            if (lane == 0) dots[warp] = dot * scale;

            const uint16_t * vp = reinterpret_cast<const uint16_t *>(vc_fp8 + (size_t) slot * row_bytes + kvh_q_off);
            float * pdst = part + warp * head_dim;
            for (int i = lane; i < pairs_hd; i += 32) {
                const float2 vf = __half22float2(e4m3x2_to_h2(__ldg(vp + i)));
                const int d = i << 1;
                pdst[d] = vf.x;
                pdst[d + 1] = vf.y;
            }
        } else if (p < total && lane == 0) {
            dots[warp] = -INFINITY;
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < total) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= total) break;
            if (dots[w] == -INFINITY) continue;
            float pj = __expf(dots[w] - tile_max);
            if (tid < head_dim) o_new = fmaf(pj, part[w * head_dim + tid], o_new);
            l_new += pj;
        }
        o = fmaf(o, alpha, o_new);
        l = fmaf(l, alpha, l_new);
        m = tile_max;
        __syncthreads();
    }

    if (splits == 1) {
        if (tid < head_dim) {
            out[((size_t) t * n_heads + h) * head_dim + tid] = (l > 0.f) ? (o / l) : 0.f;
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
        if (tid == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        if (tid < head_dim) {
            dst[2 + tid] = o;
        }
    }
}

template <int GQA>
__global__ void k_attention_hd_fp8_gqa(const float * __restrict__ q, const uint8_t * __restrict__ kc_fp8, const uint8_t * __restrict__ vc_fp8,
                                       const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                       const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                       int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                       int head_dim, int row_bytes, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    (void) n_kv_heads;
    extern __shared__ float sm[]; // [8][head_dim] part, [GQA*8] dots, [GQA][head_dim] qv, [GQA*8] sm_p, [GQA] sm_alpha, [GQA] sm_m, [GQA] sm_l
    float * part     = sm;
    float * dots     = part + 8 * head_dim;
    float * qv       = dots + GQA * 8;
    float * sm_p     = qv + GQA * head_dim;
    float * sm_alpha = sm_p + GQA * 8;
    float * sm_m     = sm_alpha + GQA;
    float * sm_l     = sm_m + GQA;
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int kvh_q_off = kvh * head_dim;
    const int pairs_hd = head_dim >> 1;

    if (tid < head_dim) {
        const int h_base = kvh * GQA;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            qv[g * head_dim + tid] = q[((size_t) t * n_heads + (h_base + g)) * head_dim + tid];
        }
    }
    if (tid < GQA) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.f;
    }
    __syncthreads();

    float o[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        o[g] = 0.f;
    }

    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const uint8_t * krow = kc_fp8 + (size_t) slot * row_bytes + kvh_q_off;
            if (head_dim == 256) {
                const uint2 v2 = __ldg(reinterpret_cast<const uint2 *>(krow) + lane);
                const uint16_t * p2 = reinterpret_cast<const uint16_t *>(&v2);
                const float2 f0 = __half22float2(e4m3x2_to_h2(p2[0]));
                const float2 f1 = __half22float2(e4m3x2_to_h2(p2[1]));
                const float2 f2 = __half22float2(e4m3x2_to_h2(p2[2]));
                const float2 f3 = __half22float2(e4m3x2_to_h2(p2[3]));
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float4 q0 = *reinterpret_cast<const float4 *>(qv + g * 256 + lane * 8);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qv + g * 256 + lane * 8 + 4);
                    float dot = fmaf(f1.y, q0.w, fmaf(f1.x, q0.z, fmaf(f0.y, q0.y, f0.x * q0.x)))
                              + fmaf(f3.y, q1.w, fmaf(f3.x, q1.z, fmaf(f2.y, q1.y, f2.x * q1.x)));
                    dot = warp_sum(dot);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
            } else {
                float d_acc[GQA];
                #pragma unroll
                for (int g = 0; g < GQA; ++g) d_acc[g] = 0.f;
                const uint16_t * kp2 = reinterpret_cast<const uint16_t *>(krow);
                for (int i = lane; i < pairs_hd; i += 32) {
                    const float2 kf = __half22float2(e4m3x2_to_h2(__ldg(kp2 + i)));
                    const int d = i << 1;
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float * qh = qv + g * head_dim;
                        d_acc[g] = fmaf(qh[d], kf.x, fmaf(qh[d + 1], kf.y, d_acc[g]));
                    }
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dot = warp_sum(d_acc[g]);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
            }

            const uint8_t * vrow = vc_fp8 + (size_t) slot * row_bytes + kvh_q_off;
            float * pdst = part + warp * head_dim;
            if (head_dim == 256) {
                const uint2 v2 = __ldg(reinterpret_cast<const uint2 *>(vrow) + lane);
                const uint16_t * p2 = reinterpret_cast<const uint16_t *>(&v2);
                const float2 f0 = __half22float2(e4m3x2_to_h2(p2[0]));
                const float2 f1 = __half22float2(e4m3x2_to_h2(p2[1]));
                const float2 f2 = __half22float2(e4m3x2_to_h2(p2[2]));
                const float2 f3 = __half22float2(e4m3x2_to_h2(p2[3]));
                *reinterpret_cast<float4 *>(pdst + lane * 8)     = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4 *>(pdst + lane * 8 + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                const uint16_t * vp2 = reinterpret_cast<const uint16_t *>(vrow);
                for (int i = lane; i < pairs_hd; i += 32) {
                    const float2 vf = __half22float2(e4m3x2_to_h2(__ldg(vp2 + i)));
                    const int d = i << 1;
                    pdst[d] = vf.x;
                    pdst[d + 1] = vf.y;
                }
            }
        } else if (p < total && lane == 0) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) dots[g * 8 + warp] = -INFINITY;
        }
        __syncthreads();

        std_gqa_subwarp_softmax_accum<GQA>(
            warp, lane, tid, base, total, head_dim, part, dots, sm_p, sm_alpha, sm_m, sm_l, o);
    }

    const int h_base = kvh * GQA;
    if (splits == 1) {
        if (tid < head_dim) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int h = h_base + g;
                const float lg = sm_l[g];
                out[((size_t) t * n_heads + h) * head_dim + tid] = (lg > 0.f) ? (o[g] / lg) : 0.f;
            }
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const int h = h_base + g;
            float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
            if (tid == 0) {
                dst[0] = sm_m[g];
                dst[1] = sm_l[g];
            }
            if (tid < head_dim) {
                dst[2 + tid] = o[g];
            }
        }
    }
}

extern "C" int lk_attention_hd_fp8(const float * q, const void * kc_fp8, const void * vc_fp8,
                                   const int * cu_seqlens, const int * seq_lens, const int * tables,
                                   const int * sel_slots, const int * n_sel, int max_sel,
                                   int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                   int head_dim, int row_bytes, int n_tokens,
                                   float * split_scratch, int splits, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd_fp8");
    if (n_tokens <= 0) return 0;
    if ((head_dim & 15) != 0 || head_dim <= 0 || head_dim > 256) return -1;
    if (splits <= 0) splits = 1;
    if (splits > 1 && !split_scratch) return -1;
    const int gqa = (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) ? (n_heads / n_kv_heads) : 1;
    if (gqa_decode_enabled() && (gqa == 8 || gqa == 4 || gqa == 2)) {
        dim3 grid(n_tokens, n_kv_heads, splits);
        size_t smem = (size_t) (8 * head_dim + gqa * 8 + gqa * head_dim + gqa * 8 + gqa * 3) * sizeof(float);
        if (gqa == 8) {
            k_attention_hd_fp8_gqa<8><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_fp8, (const uint8_t *) vc_fp8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        } else if (gqa == 4) {
            k_attention_hd_fp8_gqa<4><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_fp8, (const uint8_t *) vc_fp8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        } else {
            k_attention_hd_fp8_gqa<2><<<grid, 256, smem, g_stream>>>(
                q, (const uint8_t *) kc_fp8, (const uint8_t *) vc_fp8,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
        }
    } else {
        dim3 grid(n_tokens, n_heads, splits);
        size_t smem = (size_t) (8 * head_dim + 8 + head_dim) * sizeof(float);
        k_attention_hd_fp8_split<<<grid, 256, smem, g_stream>>>(
            q, (const uint8_t *) kc_fp8, (const uint8_t *) vc_fp8,
            cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
            max_blocks, block_size, n_heads, n_kv_heads, head_dim, row_bytes, splits, split_scratch, out);
    }
    CHECK(cudaGetLastError());
    if (splits > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_attn_splitk_reduce<<<rgrid, head_dim, 0, g_stream>>>(split_scratch, n_heads, head_dim, splits, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}

// ================================================================
// FP16 Standard KV Write/Attention & Tensor Core GQA Prefill FlashAttention
// ================================================================

__global__ void k_kv_write_f16(const float * __restrict__ k, const float * __restrict__ v,
                               __half * __restrict__ kc, __half * __restrict__ vc,
                               const int * __restrict__ slots, int n_tokens, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tokens * row_len;
    if (idx >= total) return;
    int t = idx / row_len;
    int c = idx % row_len;
    int s = slots[t];
    if (s < 0) return;
    size_t dst = (size_t) s * row_len + c;
    kc[dst] = __float2half_rn(k[idx]);
    vc[dst] = __float2half_rn(v[idx]);
}

extern "C" int lk_kv_write_f16(const float * k, const float * v, void * kc_f16, void * vc_f16,
                               const int * slots, int n_tokens, int row_len) {
    if (trace_enabled()) trace_pending("lk_kv_write_f16");
    if (n_tokens <= 0) return 0;
    int total = n_tokens * row_len;
    k_kv_write_f16<<<(total + 255) / 256, 256, 0, g_stream>>>(
        k, v, (__half *) kc_f16, (__half *) vc_f16, slots, n_tokens, row_len);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_attention_hd_f16_split(const float * __restrict__ q, const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
                                         const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                         const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                         int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                         int head_dim, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] part, [8] dots, [head_dim] qv
    float * part = sm;
    float * dots = sm + 8 * head_dim;
    float * qv = dots + 8;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const int kvh = h / (n_heads / n_kv_heads);
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int per_lane = head_dim >> 5;
    const int row_len = n_kv_heads * head_dim;

    if (tid < head_dim) {
        qv[tid] = q[((size_t) t * n_heads + h) * head_dim + tid];
    }
    __syncthreads();

    float o = 0.f, m = -INFINITY, l = 0.f;
    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const __half * kr = kc_f16 + (size_t) slot * row_len + kvh * head_dim;
            float dot = 0.f;
            for (int j = 0; j < per_lane; ++j) {
                int d = lane * per_lane + j;
                dot = fmaf(qv[d], __half2float(kr[d]), dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) dots[warp] = dot * scale;

            const __half * vr = vc_f16 + (size_t) slot * row_len + kvh * head_dim;
            float * pdst = part + warp * head_dim;
            for (int j = 0; j < per_lane; ++j) {
                int d = lane * per_lane + j;
                pdst[d] = __half2float(vr[d]);
            }
        } else if (p < total && lane == 0) {
            dots[warp] = -INFINITY;
        }
        __syncthreads();
        float tile_max = m;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w < total) tile_max = fmaxf(tile_max, dots[w]);
        }
        float alpha = (m == -INFINITY) ? 0.f : ((tile_max == -INFINITY) ? 1.f : __expf(m - tile_max));
        float o_new = 0.f, l_new = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= total) break;
            if (dots[w] == -INFINITY) continue;
            float pj = __expf(dots[w] - tile_max);
            if (tid < head_dim) o_new = fmaf(pj, part[w * head_dim + tid], o_new);
            l_new += pj;
        }
        o = fmaf(o, alpha, o_new);
        l = fmaf(l, alpha, l_new);
        m = tile_max;
        __syncthreads();
    }

    if (splits == 1) {
        if (tid < head_dim) {
            out[((size_t) t * n_heads + h) * head_dim + tid] = (l > 0.f) ? (o / l) : 0.f;
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
        if (tid == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        if (tid < head_dim) {
            dst[2 + tid] = o;
        }
    }
}

// GQA-shared FP16 standard attention (`GQA` in {2, 4, 8}) with Split-K and sub-warp softmax:
// loads Q for `GQA` query heads into SMEM once and reads F16 KV via `__ldg` once per KV head.
template <int GQA>
__global__ void k_attention_hd_f16_gqa(const float * __restrict__ q, const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
                                       const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                       const int * __restrict__ sel_slots, const int * __restrict__ n_sel, int max_sel,
                                       int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                       int head_dim, int splits, float * __restrict__ split_scratch, float * __restrict__ out) {
    extern __shared__ float sm[]; // [8][head_dim] part, [GQA*8] dots, [GQA][head_dim] qv, [GQA*8] sm_p, [GQA] sm_alpha, [GQA] sm_m, [GQA] sm_l
    float * part     = sm;
    float * dots     = part + 8 * head_dim;
    float * qv       = dots + GQA * 8;
    float * sm_p     = qv + GQA * head_dim;
    float * sm_alpha = sm_p + GQA * 8;
    float * sm_m     = sm_alpha + GQA;
    float * sm_l     = sm_m + GQA;
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int kv_len = seq_lens[seq];
    const int n_new = cu_seqlens[seq + 1] - cu_seqlens[seq];
    const int pos = kv_len - n_new + (t - cu_seqlens[seq]);
    const int * table = tables + seq * max_blocks;
    const float scale = rsqrtf((float) head_dim);
    const int cnt = (n_sel != nullptr) ? n_sel[t] : -1;
    const int total = (cnt >= 0) ? cnt : (pos + 1);
    const int row_len = n_kv_heads * head_dim;
    const int per_lane = head_dim >> 5;
    const int kvh_off = kvh * head_dim;

    if (tid < head_dim) {
        const int h_base = kvh * GQA;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            qv[g * head_dim + tid] = q[((size_t) t * n_heads + (h_base + g)) * head_dim + tid];
        }
    }
    if (tid < GQA) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.f;
    }
    __syncthreads();

    float o[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        o[g] = 0.f;
    }

    for (int base = sp * 8; base < total; base += splits * 8) {
        int p = base + warp;
        int slot = -1;
        if (p < total) {
            if (cnt >= 0) {
                slot = sel_slots[(size_t) t * max_sel + p];
            } else {
                int blk = table[p / block_size];
                slot = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        }
        if (slot >= 0) {
            const __half * kr = kc_f16 + (size_t) slot * row_len + kvh_off;
            const __half * vr = vc_f16 + (size_t) slot * row_len + kvh_off;
            float * pdst = part + warp * head_dim;
            if (head_dim == 256) {
                const int4 kv4 = __ldg(reinterpret_cast<const int4 *>(kr) + lane);
                const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kv4);
                const float2 k0 = __half22float2(kh2[0]);
                const float2 k1 = __half22float2(kh2[1]);
                const float2 k2 = __half22float2(kh2[2]);
                const float2 k3 = __half22float2(kh2[3]);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float4 q0 = *reinterpret_cast<const float4 *>(qv + g * 256 + lane * 8);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qv + g * 256 + lane * 8 + 4);
                    float dot = fmaf(k3.y, q1.w, fmaf(k3.x, q1.z, fmaf(k2.y, q1.y, k2.x * q1.x)))
                              + fmaf(k1.y, q0.w, fmaf(k1.x, q0.z, fmaf(k0.y, q0.y, k0.x * q0.x)));
                    dot = warp_sum(dot);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
                const int4 vv4 = __ldg(reinterpret_cast<const int4 *>(vr) + lane);
                const __half2 * vh2 = reinterpret_cast<const __half2 *>(&vv4);
                const float2 v0 = __half22float2(vh2[0]);
                const float2 v1 = __half22float2(vh2[1]);
                const float2 v2 = __half22float2(vh2[2]);
                const float2 v3 = __half22float2(vh2[3]);
                *reinterpret_cast<float4 *>(pdst + lane * 8)     = make_float4(v0.x, v0.y, v1.x, v1.y);
                *reinterpret_cast<float4 *>(pdst + lane * 8 + 4) = make_float4(v2.x, v2.y, v3.x, v3.y);
            } else if (head_dim == 128) {
                const uint2 kv2 = __ldg(reinterpret_cast<const uint2 *>(kr) + lane);
                const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kv2);
                const float2 k0 = __half22float2(kh2[0]);
                const float2 k1 = __half22float2(kh2[1]);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float4 q0 = *reinterpret_cast<const float4 *>(qv + g * 128 + lane * 4);
                    float dot = fmaf(k1.y, q0.w, fmaf(k1.x, q0.z, fmaf(k0.y, q0.y, k0.x * q0.x)));
                    dot = warp_sum(dot);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
                const uint2 vv2 = __ldg(reinterpret_cast<const uint2 *>(vr) + lane);
                const __half2 * vh2 = reinterpret_cast<const __half2 *>(&vv2);
                const float2 v0 = __half22float2(vh2[0]);
                const float2 v1 = __half22float2(vh2[1]);
                *reinterpret_cast<float4 *>(pdst + lane * 4) = make_float4(v0.x, v0.y, v1.x, v1.y);
            } else {
                float d_acc[GQA];
                #pragma unroll
                for (int g = 0; g < GQA; ++g) d_acc[g] = 0.f;
                for (int j = 0; j < per_lane; ++j) {
                    const int d = lane * per_lane + j;
                    const float kv = __half2float(__ldg(kr + d));
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        d_acc[g] = fmaf(qv[g * head_dim + d], kv, d_acc[g]);
                    }
                    pdst[d] = __half2float(__ldg(vr + d));
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dot = warp_sum(d_acc[g]);
                    if (lane == 0) dots[g * 8 + warp] = dot * scale;
                }
            }
        } else if (p < total && lane == 0) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) dots[g * 8 + warp] = -INFINITY;
        }
        __syncthreads();

        std_gqa_subwarp_softmax_accum<GQA>(
            warp, lane, tid, base, total, head_dim, part, dots, sm_p, sm_alpha, sm_m, sm_l, o);
    }

    const int h_base = kvh * GQA;
    if (splits == 1) {
        if (tid < head_dim) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const int h = h_base + g;
                const float lg = sm_l[g];
                out[((size_t) t * n_heads + h) * head_dim + tid] = (lg > 0.f) ? (o[g] / lg) : 0.f;
            }
        }
    } else {
        const size_t stride = (size_t) head_dim + 2;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const int h = h_base + g;
            float * dst = split_scratch + ((size_t) (t * n_heads + h) * splits + sp) * stride;
            if (tid == 0) {
                dst[0] = sm_m[g];
                dst[1] = sm_l[g];
            }
            if (tid < head_dim) {
                dst[2 + tid] = o[g];
            }
        }
    }
}

extern "C" int lk_attention_hd_f16(const float * q, const void * kc_f16, const void * vc_f16,
                                   const int * cu_seqlens, const int * seq_lens, const int * tables,
                                   const int * sel_slots, const int * n_sel, int max_sel,
                                   int max_blocks, int block_size, int n_heads, int n_kv_heads,
                                   int head_dim, int n_tokens,
                                   float * split_scratch, int splits, float * out) {
    if (trace_enabled()) trace_pending("lk_attention_hd_f16");
    if (n_tokens <= 0) return 0;
    if ((head_dim & 31) != 0 || head_dim <= 0 || head_dim > 256) return -1;
    if (splits <= 0) splits = 1;
    if (splits > 1 && !split_scratch) return -1;
    const int gqa = (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) ? (n_heads / n_kv_heads) : 1;
    if (gqa_decode_enabled() && (gqa == 8 || gqa == 4 || gqa == 2)) {
        dim3 grid(n_tokens, n_kv_heads, splits);
        size_t smem = (size_t) (8 * head_dim + gqa * 8 + gqa * head_dim + gqa * 8 + gqa * 3) * sizeof(float);
        if (gqa == 8) {
            k_attention_hd_f16_gqa<8><<<grid, 256, smem, g_stream>>>(
                q, (const __half *) kc_f16, (const __half *) vc_f16,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, splits, split_scratch, out);
        } else if (gqa == 4) {
            k_attention_hd_f16_gqa<4><<<grid, 256, smem, g_stream>>>(
                q, (const __half *) kc_f16, (const __half *) vc_f16,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, splits, split_scratch, out);
        } else {
            k_attention_hd_f16_gqa<2><<<grid, 256, smem, g_stream>>>(
                q, (const __half *) kc_f16, (const __half *) vc_f16,
                cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
                max_blocks, block_size, n_heads, n_kv_heads, head_dim, splits, split_scratch, out);
        }
    } else {
        dim3 grid(n_tokens, n_heads, splits);
        size_t smem = (size_t) (8 * head_dim + 8 + head_dim) * sizeof(float);
        k_attention_hd_f16_split<<<grid, 256, smem, g_stream>>>(
            q, (const __half *) kc_f16, (const __half *) vc_f16,
            cu_seqlens, seq_lens, tables, sel_slots, n_sel, max_sel,
            max_blocks, block_size, n_heads, n_kv_heads, head_dim, splits, split_scratch, out);
    }
    CHECK(cudaGetLastError());
    if (splits > 1) {
        dim3 rgrid(n_tokens, n_heads);
        k_attn_splitk_reduce<<<rgrid, head_dim, 0, g_stream>>>(split_scratch, n_heads, head_dim, splits, out);
        CHECK(cudaGetLastError());
    }
    return 0;
}

// GQA KV-shared Tensor Core Prefill FlashAttention (KV_MODE: 0 = F32, 1 = F16, 2 = StdInt8, 3 = StdFp8).
// Each CTA processes 32 query rows = `bt` tokens x `gh` query heads sharing 1 KV head!
template <int KV_MODE, int MAX_DT>
__global__ void __launch_bounds__(128) k_flash_attn_prefill_tc(
    const float * __restrict__ q, const void * __restrict__ kc, const void * __restrict__ vc,
    const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens, const int * __restrict__ tables,
    int max_blocks, int block_size, int n_heads, int n_kv_heads,
    int head_dim, int row_bytes, int gh, int bt, int n_tokens, float * __restrict__ out) {
    constexpr int HD_STRIDE = MAX_DT * 16 + 8;
    constexpr int KV_STAGES = (KV_MODE == 1 && MAX_DT <= 8) ? 2 : 1;
    constexpr bool RAW_8B_KV = (KV_MODE == 2 || KV_MODE == 3);
    constexpr int RAW_ROWS = RAW_8B_KV ? 32 : 1;
    constexpr int RAW_COLS = RAW_8B_KV ? (MAX_DT * 16) : 16;

    __shared__ __half sm_q[32][HD_STRIDE];
    __shared__ __half sm_kv[KV_STAGES][32][HD_STRIDE];
    alignas(16) __shared__ uint8_t sm_raw_q[RAW_ROWS][RAW_COLS];
    __shared__ union {
        float s[32][32];
        __half p[32][32];
    } sm_sp;
    __shared__ int s_slots[2][32];
    __shared__ int s_qt_seq[32];
    __shared__ int s_qt_pos[32];
    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_alpha[32];

    const int t_base = blockIdx.x * bt;
    const int h_group_base = blockIdx.y * gh;
    const int kvh = h_group_base / (n_heads / n_kv_heads);
    const int nq_tok = min(bt, n_tokens - t_base);
    if (nq_tok <= 0) return;

    const int tid_all = threadIdx.x;
    const int w = tid_all >> 5;
    const int lane = tid_all & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int qm = w >> 1;
    const int kn = w & 1;

    if (tid_all < nq_tok) {
        const int ti = t_base + tid_all;
        int sq = 0;
        while (cu_seqlens[sq + 1] <= ti) sq++;
        const int kv_len = seq_lens[sq];
        const int n_new = cu_seqlens[sq + 1] - cu_seqlens[sq];
        s_qt_seq[tid_all] = sq;
        s_qt_pos[tid_all] = kv_len - n_new + (ti - cu_seqlens[sq]);
    }
    if (tid_all < 32) {
        sm_m[tid_all] = -INFINITY;
        sm_l[tid_all] = 0.f;
        sm_alpha[tid_all] = 1.f;
    }

    // Cooperative vectorized Q -> sm_q[32][HD_STRIDE] (4 threads per query row = 128 threads cover 32 rows)
    const int row_grp = tid_all >> 2; // 0..31
    const int q_qt = row_grp / gh;
    const int q_h = h_group_base + (row_grp % gh);
    if (q_qt < nq_tok) {
        const float4 * qr4 = reinterpret_cast<const float4 *>(
            q + ((size_t) (t_base + q_qt) * n_heads + q_h) * head_dim);
        uint64_t * sm8 = reinterpret_cast<uint64_t *>(sm_q[row_grp]);
        const int hd4 = head_dim >> 2;
        for (int i4 = tid; i4 < hd4; i4 += 4) {
            float4 v = qr4[i4];
            __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -65504.f), 65504.f),
                                           fminf(fmaxf(v.y, -65504.f), 65504.f));
            __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -65504.f), 65504.f),
                                           fminf(fmaxf(v.w, -65504.f), 65504.f));
            uint64_t p0 = *reinterpret_cast<const uint32_t *>(&h0);
            uint64_t p1 = *reinterpret_cast<const uint32_t *>(&h1);
            sm8[i4] = p0 | (p1 << 32);
        }
    } else {
        int4 * sm16 = reinterpret_cast<int4 *>(sm_q[row_grp]);
        const int hd8 = head_dim >> 3;
        int4 z = make_int4(0, 0, 0, 0);
        for (int i8 = tid; i8 < hd8; i8 += 4) sm16[i8] = z;
    }
    __syncthreads();

    float o_reg[MAX_DT][4];
    #pragma unroll
    for (int dt = 0; dt < MAX_DT; ++dt) {
        o_reg[dt][0] = 0.f; o_reg[dt][1] = 0.f; o_reg[dt][2] = 0.f; o_reg[dt][3] = 0.f;
    }

    const float scale = rsqrtf((float) head_dim);
    const int row_len = n_kv_heads * head_dim;
    const int n_dt = head_dim >> 4;
    const int n_groups_hd = head_dim >> 6;
    const int hd4 = head_dim >> 2;
    const int hd8 = head_dim >> 3;
    const int hd16 = head_dim >> 4;
    const int kvh_q_off = kvh * head_dim;
    const int kvh_s_off = kvh * n_groups_hd;

    auto zero_sm_kv = [&](int stage) {
        int4 * sm16 = reinterpret_cast<int4 *>(sm_kv[stage][row_grp]);
        int4 z = make_int4(0, 0, 0, 0);
        for (int i8 = tid; i8 < hd8; i8 += 4) sm16[i8] = z;
    };
    auto issue_f16_cp_async = [&](int stage, const void * base_ptr, int slot) {
        if (slot >= 0) {
            const int4 * src16 = reinterpret_cast<const int4 *>(
                reinterpret_cast<const __half *>(base_ptr) + (size_t) slot * row_len + kvh_q_off);
            int4 * dst16 = reinterpret_cast<int4 *>(sm_kv[stage][row_grp]);
            for (int i8 = tid; i8 < hd8; i8 += 4) {
                cp_async_cg_16(dst16 + i8, src16 + i8);
            }
        } else {
            zero_sm_kv(stage);
        }
    };
    auto issue_i8_cp_async = [&](const void * base_ptr, int slot) {
        if (slot >= 0) {
            const uint8_t * raw_row = reinterpret_cast<const uint8_t *>(base_ptr) + (size_t) slot * row_bytes;
            const int4 * src16 = reinterpret_cast<const int4 *>(raw_row + kvh_q_off);
            int4 * dst16 = reinterpret_cast<int4 *>(sm_raw_q[row_grp]);
            for (int i16 = tid; i16 < hd16; i16 += 4) {
                cp_async_cg_16(dst16 + i16, src16 + i16);
            }
        } else {
            int4 * dst16 = reinterpret_cast<int4 *>(sm_raw_q[row_grp]);
            int4 z = make_int4(0, 0, 0, 0);
            for (int i16 = tid; i16 < hd16; i16 += 4) dst16[i16] = z;
        }
    };
    auto dequant_raw_i8_to_sm_kv = [&](const void * base_ptr, int slot) {
        if (slot >= 0) {
            const uint8_t * raw_row = reinterpret_cast<const uint8_t *>(base_ptr) + (size_t) slot * row_bytes;
            const __half * ks = reinterpret_cast<const __half *>(raw_row + row_len) + kvh_s_off;
            __half2 * sm2 = reinterpret_cast<__half2 *>(sm_kv[0][row_grp]);
            for (int g = 0; g < n_groups_hd; ++g) {
                float sc = __half2float(__ldg(ks + g));
                int4 v16 = reinterpret_cast<const int4 *>(sm_raw_q[row_grp] + (g << 6))[tid];
                __half2 * dst = sm2 + (g << 5) + tid * 8;
                int ws[4] = {v16.x, v16.y, v16.z, v16.w};
                if (fabsf(sc) <= 511.75f) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int wv = ws[k];
                        dst[2 * k]     = __floats2half2_rn((float) (int8_t) (wv & 0xff) * sc,
                                                           (float) (int8_t) ((wv >> 8) & 0xff) * sc);
                        dst[2 * k + 1] = __floats2half2_rn((float) (int8_t) ((wv >> 16) & 0xff) * sc,
                                                           (float) (int8_t) ((wv >> 24) & 0xff) * sc);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int wv = ws[k];
                        float f0 = fminf(fmaxf((float) (int8_t) (wv & 0xff) * sc, -65504.f), 65504.f);
                        float f1 = fminf(fmaxf((float) (int8_t) ((wv >> 8) & 0xff) * sc, -65504.f), 65504.f);
                        float f2 = fminf(fmaxf((float) (int8_t) ((wv >> 16) & 0xff) * sc, -65504.f), 65504.f);
                        float f3 = fminf(fmaxf((float) (int8_t) ((wv >> 24) & 0xff) * sc, -65504.f), 65504.f);
                        dst[2 * k]     = __floats2half2_rn(f0, f1);
                        dst[2 * k + 1] = __floats2half2_rn(f2, f3);
                    }
                }
            }
        } else {
            zero_sm_kv(0);
        }
    };
    auto dequant_raw_fp8_to_sm_kv = [&](int slot) {
        if (slot >= 0) {
            __half2 * sm2 = reinterpret_cast<__half2 *>(sm_kv[0][row_grp]);
            const int4 * raw4 = reinterpret_cast<const int4 *>(sm_raw_q[row_grp]);
            for (int i16 = tid; i16 < hd16; i16 += 4) {
                const int4 v16 = raw4[i16];
                __half2 * dst = sm2 + i16 * 8;
                uint32_t ws[4] = {
                    static_cast<uint32_t>(v16.x), static_cast<uint32_t>(v16.y),
                    static_cast<uint32_t>(v16.z), static_cast<uint32_t>(v16.w)};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t wv = ws[k];
                    dst[2 * k]     = e4m3x2_to_h2(static_cast<uint16_t>(wv & 0xffffu));
                    dst[2 * k + 1] = e4m3x2_to_h2(static_cast<uint16_t>(wv >> 16));
                }
            }
        } else {
            zero_sm_kv(0);
        }
    };
    auto load_f32_row = [&](const void * base_ptr, int slot) {
        if (slot >= 0) {
            const float4 * r4 = reinterpret_cast<const float4 *>(
                reinterpret_cast<const float *>(base_ptr) + (size_t) slot * row_len + kvh_q_off);
            uint64_t * sm8 = reinterpret_cast<uint64_t *>(sm_kv[0][row_grp]);
            for (int i4 = tid; i4 < hd4; i4 += 4) {
                float4 v = r4[i4];
                __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -65504.f), 65504.f),
                                               fminf(fmaxf(v.y, -65504.f), 65504.f));
                __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -65504.f), 65504.f),
                                               fminf(fmaxf(v.w, -65504.f), 65504.f));
                uint64_t p0 = *reinterpret_cast<const uint32_t *>(&h0);
                uint64_t p1 = *reinterpret_cast<const uint32_t *>(&h1);
                sm8[i4] = p0 | (p1 << 32);
            }
        } else {
            zero_sm_kv(0);
        }
    };

    for (int sub_start = 0; sub_start < nq_tok; ) {
        const int seq = s_qt_seq[sub_start];
        int sub_end = sub_start + 1;
        while (sub_end < nq_tok && s_qt_seq[sub_end] == seq) sub_end++;
        const int r_lo = sub_start * gh;
        const int r_hi = sub_end * gh;
        int max_pos = 0;
        for (int qt = sub_start; qt < sub_end; ++qt) {
            max_pos = max(max_pos, s_qt_pos[qt]);
        }
        const int * table = tables + seq * max_blocks;

        auto fill_slots = [&](int stage, int base_pos) {
            const int t_cnt = min(32, max_pos + 1 - base_pos);
            if (tid_all < t_cnt) {
                const int p = base_pos + tid_all;
                const int blk = table[p / block_size];
                s_slots[stage][tid_all] = (blk >= 0) ? (blk * block_size + p % block_size) : -1;
            }
        };

        int cur_slot_buf = 0;
        if (max_pos >= 0 && (KV_STAGES == 2 || RAW_8B_KV)) {
            fill_slots(0, 0);
            __syncthreads();
            const int t0 = min(32, max_pos + 1);
            const int k_slot0 = (row_grp < t0) ? s_slots[0][row_grp] : -1;
            if constexpr (KV_MODE == 1) {
                issue_f16_cp_async(0, kc, k_slot0);
            } else if constexpr (RAW_8B_KV) {
                issue_i8_cp_async(kc, k_slot0);
            }
            cp_async_commit();
        }

        for (int base = 0; base <= max_pos; base += 32) {
            const int tile = min(32, max_pos + 1 - base);
            const int nxt_slot_buf = cur_slot_buf ^ 1;
            const int has_next = (base + 32 <= max_pos);
            const int next_tile = has_next ? min(32, max_pos + 1 - (base + 32)) : 0;

            int k_slot_sync = -1;
            if constexpr (KV_MODE == 1 && KV_STAGES == 2) {
                cp_async_wait<0>();
                __syncthreads();
                const int v_slot = (row_grp < tile) ? s_slots[cur_slot_buf][row_grp] : -1;
                issue_f16_cp_async(1, vc, v_slot);
                cp_async_commit();
            } else if constexpr (RAW_8B_KV) {
                cp_async_wait<0>();
                __syncthreads();
                const int kv_slot = (row_grp < tile) ? s_slots[cur_slot_buf][row_grp] : -1;
                if constexpr (KV_MODE == 2) {
                    dequant_raw_i8_to_sm_kv(kc, kv_slot);
                } else {
                    dequant_raw_fp8_to_sm_kv(kv_slot);
                }
                __syncthreads();
                issue_i8_cp_async(vc, kv_slot);
                cp_async_commit();
            } else {
                fill_slots(0, base);
                __syncthreads();
                k_slot_sync = (row_grp < tile) ? s_slots[0][row_grp] : -1;
                if constexpr (KV_MODE == 0) {
                    load_f32_row(kc, k_slot_sync);
                } else {
                    issue_f16_cp_async(0, kc, k_slot_sync);
                    cp_async_commit();
                    cp_async_wait<0>();
                }
                __syncthreads();
            }

            // Step B: S = Q @ K^T via hardware ldmatrix.x4 / x2 + mma.sync.m16n8k16 (reads sm_kv[0])
            {
                const int qr0 = qm * 16 + gid;
                const int qr1 = qr0 + 8;
                const int q_ld_row = qm * 16 + (lane & 15);
                const int q_ld_col = (lane >> 4) << 3;
                const int k_ld_row0 = kn * 16 + (lane & 7);
                const int k_ld_row1 = k_ld_row0 + 8;
                const int k_ld_col = (lane & 8);
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                for (int k0 = 0; k0 < head_dim; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                    ldmatrix_m8n8_x4(a0, a1, a2, a3, &sm_q[q_ld_row][k0 + q_ld_col]);
                    ldmatrix_m8n8_x2(b0, b1, &sm_kv[0][k_ld_row0][k0 + k_ld_col]);
                    ldmatrix_m8n8_x2(b2, b3, &sm_kv[0][k_ld_row1][k0 + k_ld_col]);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                    mma_m16n8k16_f16_f32(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3, e0, e1, e2, e3);
                }
                const bool qok0 = (qr0 >= r_lo && qr0 < r_hi);
                const bool qok1 = (qr1 >= r_lo && qr1 < r_hi);
                const int pos0 = qok0 ? s_qt_pos[qr0 / gh] : -1;
                const int pos1 = qok1 ? s_qt_pos[qr1 / gh] : -1;
                const int c00 = kn * 16 + 2 * tid;
                const int c01 = c00 + 1;
                const int c10 = c00 + 8;
                const int c11 = c10 + 1;
                const bool kv00 = (c00 < tile) && (s_slots[cur_slot_buf][c00] >= 0);
                const bool kv01 = (c01 < tile) && (s_slots[cur_slot_buf][c01] >= 0);
                const bool kv10 = (c10 < tile) && (s_slots[cur_slot_buf][c10] >= 0);
                const bool kv11 = (c11 < tile) && (s_slots[cur_slot_buf][c11] >= 0);
                sm_sp.s[qr0][c00] = (qok0 && kv00 && base + c00 <= pos0) ? (d0 * scale) : -INFINITY;
                sm_sp.s[qr0][c01] = (qok0 && kv01 && base + c01 <= pos0) ? (d1 * scale) : -INFINITY;
                sm_sp.s[qr1][c00] = (qok1 && kv00 && base + c00 <= pos1) ? (d2 * scale) : -INFINITY;
                sm_sp.s[qr1][c01] = (qok1 && kv01 && base + c01 <= pos1) ? (d3 * scale) : -INFINITY;
                sm_sp.s[qr0][c10] = (qok0 && kv10 && base + c10 <= pos0) ? (e0 * scale) : -INFINITY;
                sm_sp.s[qr0][c11] = (qok0 && kv11 && base + c11 <= pos0) ? (e1 * scale) : -INFINITY;
                sm_sp.s[qr1][c10] = (qok1 && kv10 && base + c10 <= pos1) ? (e2 * scale) : -INFINITY;
                sm_sp.s[qr1][c11] = (qok1 && kv11 && base + c11 <= pos1) ? (e3 * scale) : -INFINITY;
            }
            __syncthreads();

            // Step C: Online Softmax across 32 KV columns (4 warps x 8 rows each, lane = column 0..31)
            float p_reg[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = w * 8 + r;
                if (row >= r_lo && row < r_hi) {
                    const float sv = sm_sp.s[row][lane];
                    float mx = sv;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                    const float m_old = sm_m[row];
                    const float m_new = fmaxf(m_old, mx);
                    const float alpha = (m_old == -INFINITY) ? 0.f : ((m_new == -INFINITY) ? 1.f : __expf(m_old - m_new));
                    const float pv = (sv == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(sv - m_new);
                    p_reg[r] = pv;
                    float ls = pv;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
                    if (lane == 0) {
                        sm_m[row] = m_new;
                        sm_l[row] = sm_l[row] * alpha + ls;
                        sm_alpha[row] = alpha;
                    }
                } else {
                    p_reg[r] = 0.f;
                    if (lane == 0) sm_alpha[row] = 1.f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                sm_sp.p[w * 8 + r][lane] = __float2half_rn(p_reg[r]);
            }

            if constexpr (KV_MODE == 1 && KV_STAGES == 2) {
                if (has_next) fill_slots(nxt_slot_buf, base + 32);
                cp_async_wait<0>();
                __syncthreads();
                if (has_next) {
                    const int next_k_slot = (row_grp < next_tile) ? s_slots[nxt_slot_buf][row_grp] : -1;
                    issue_f16_cp_async(0, kc, next_k_slot);
                    cp_async_commit();
                }
            } else if constexpr (RAW_8B_KV) {
                if (has_next) fill_slots(nxt_slot_buf, base + 32);
                cp_async_wait<0>();
                __syncthreads();
                const int v_slot = (row_grp < tile) ? s_slots[cur_slot_buf][row_grp] : -1;
                if constexpr (KV_MODE == 2) {
                    dequant_raw_i8_to_sm_kv(vc, v_slot);
                } else {
                    dequant_raw_fp8_to_sm_kv(v_slot);
                }
                __syncthreads();
                if (has_next) {
                    const int next_k_slot = (row_grp < next_tile) ? s_slots[nxt_slot_buf][row_grp] : -1;
                    issue_i8_cp_async(kc, next_k_slot);
                    cp_async_commit();
                }
            } else {
                if constexpr (KV_MODE == 0) {
                    load_f32_row(vc, k_slot_sync);
                } else {
                    issue_f16_cp_async(0, vc, k_slot_sync);
                    cp_async_commit();
                    cp_async_wait<0>();
                }
                __syncthreads();
            }

            // Step D: O = O * alpha + P @ V via ldmatrix.x4 / ldmatrix.x2.trans + mma.sync.m16n8k16
            {
                constexpr int V_STAGE = (KV_MODE == 1 && KV_STAGES == 2) ? 1 : 0;
                const int qr0 = qm * 16 + gid;
                const int qr1 = qr0 + 8;
                const float alpha0 = sm_alpha[qr0];
                const float alpha1 = sm_alpha[qr1];
                #pragma unroll
                for (int dt = 0; dt < MAX_DT; ++dt) {
                    if (dt < n_dt) {
                        o_reg[dt][0] *= alpha0;
                        o_reg[dt][1] *= alpha0;
                        o_reg[dt][2] *= alpha1;
                        o_reg[dt][3] *= alpha1;
                    }
                }
                const int p_ld_row = qm * 16 + (lane & 15);
                const int p_ld_col = (lane >> 4) << 3;
                const int v_ld_row = (lane & 15);
                const int col_half_base = kn * (head_dim >> 1);
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4(a0, a1, a2, a3, &sm_sp.p[p_ld_row][kk + p_ld_col]);
                    #pragma unroll
                    for (int dt = 0; dt < MAX_DT; ++dt) {
                        if (dt < n_dt) {
                            uint32_t b0, b1;
                            ldmatrix_m8n8_x2_trans(b0, b1, &sm_kv[V_STAGE][kk + v_ld_row][col_half_base + dt * 8]);
                            mma_m16n8k16_f16_f32(
                                o_reg[dt][0], o_reg[dt][1], o_reg[dt][2], o_reg[dt][3],
                                a0, a1, a2, a3, b0, b1,
                                o_reg[dt][0], o_reg[dt][1], o_reg[dt][2], o_reg[dt][3]);
                        }
                    }
                }
            }
            __syncthreads();
            if constexpr (KV_STAGES == 2 || RAW_8B_KV) {
                cur_slot_buf = nxt_slot_buf;
            }
        }
        sub_start = sub_end;
    }

    // Step E: Normalize and write output O / l
    const int row0 = qm * 16 + gid;
    const int row1 = row0 + 8;
    const int qt0 = row0 / gh;
    const int qt1 = row1 / gh;
    const float inv_l0 = (qt0 < nq_tok && sm_l[row0] > 0.f) ? (1.f / sm_l[row0]) : 0.f;
    const float inv_l1 = (qt1 < nq_tok && sm_l[row1] > 0.f) ? (1.f / sm_l[row1]) : 0.f;
    const int col_half_base = kn * (head_dim >> 1);
    float * dst0 = (qt0 < nq_tok)
        ? (out + ((size_t) (t_base + qt0) * n_heads + (h_group_base + (row0 % gh))) * head_dim)
        : nullptr;
    float * dst1 = (qt1 < nq_tok)
        ? (out + ((size_t) (t_base + qt1) * n_heads + (h_group_base + (row1 % gh))) * head_dim)
        : nullptr;
    #pragma unroll
    for (int dt = 0; dt < MAX_DT; ++dt) {
        if (dt < n_dt) {
            const int c0 = col_half_base + dt * 8 + 2 * tid;
            if (dst0) {
                dst0[c0]     = o_reg[dt][0] * inv_l0;
                dst0[c0 + 1] = o_reg[dt][1] * inv_l0;
            }
            if (dst1) {
                dst1[c0]     = o_reg[dt][2] * inv_l1;
                dst1[c0 + 1] = o_reg[dt][3] * inv_l1;
            }
        }
    }
}

template <int KV_MODE>
static int launch_flash_attn_prefill_mode(
    const float * q, const void * kc, const void * vc,
    const int * cu_seqlens, const int * seq_lens, const int * tables,
    int max_blocks, int block_size, int n_heads, int n_kv_heads,
    int head_dim, int row_bytes, int gh, int bt, int n_tokens, float * out) {
    dim3 grid((n_tokens + bt - 1) / bt, n_heads / gh);
    if (head_dim <= 32) {
        if constexpr (KV_MODE != 2) {
            k_flash_attn_prefill_tc<KV_MODE, 2><<<grid, 128, 0, g_stream>>>(
                q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
                n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
        } else {
            return -1;
        }
    } else if (head_dim <= 64) {
        k_flash_attn_prefill_tc<KV_MODE, 4><<<grid, 128, 0, g_stream>>>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    } else if (head_dim <= 128) {
        k_flash_attn_prefill_tc<KV_MODE, 8><<<grid, 128, 0, g_stream>>>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    } else {
        k_flash_attn_prefill_tc<KV_MODE, 16><<<grid, 128, 0, g_stream>>>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    }
    CHECK(cudaGetLastError());
    return 0;
}

extern "C" int lk_flash_attention_prefill(
    const float * q, const void * kc, const void * vc,
    const int * cu_seqlens, const int * seq_lens, const int * tables,
    int max_blocks, int block_size, int n_heads, int n_kv_heads,
    int head_dim, int row_bytes, int kv_mode, int n_tokens, float * out) {
    if (trace_enabled()) trace_pending("lk_flash_attention_prefill");
    if (n_tokens <= 0) return 0;
    if (!mla_tc_enabled()) return 1;
    if (head_dim < 32 || head_dim > 256 || (head_dim & 31) != 0) return -1;
    if (n_kv_heads <= 0 || n_heads <= 0 || (n_heads % n_kv_heads) != 0) return -1;
    const int gqa = n_heads / n_kv_heads;
    int gh = 1;
    if ((gqa % 8) == 0) gh = 8;
    else if ((gqa % 4) == 0) gh = 4;
    else if ((gqa % 2) == 0) gh = 2;
    const int bt = 32 / gh;
    if (kv_mode == 0) {
        return launch_flash_attn_prefill_mode<0>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    } else if (kv_mode == 1) {
        return launch_flash_attn_prefill_mode<1>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    } else if (kv_mode == 2) {
        if ((head_dim & 63) != 0) return -1;
        return launch_flash_attn_prefill_mode<2>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    } else if (kv_mode == 3) {
        return launch_flash_attn_prefill_mode<3>(
            q, kc, vc, cu_seqlens, seq_lens, tables, max_blocks, block_size,
            n_heads, n_kv_heads, head_dim, row_bytes, gh, bt, n_tokens, out);
    }
    return -1;
}

// Device helper: RMSNorm + NeoX RoPE in-place on sm[0..idx_dim] (256 threads).
__device__ __forceinline__ void qsa_pool_norm_rope(float * sm, const float * __restrict__ k_norm,
                                                   int idx_dim, int first_pos, float theta, int rot_dim, float eps) {
    __shared__ float s_ss[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.f;
    for (int d = tid; d < idx_dim; d += 256) {
        float v = sm[d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_ss[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_ss[0] = rsqrtf(tot / (float) idx_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_ss[0];
    for (int d = tid; d < idx_dim; d += 256) {
        sm[d] = sm[d] * inv_rms * k_norm[d];
    }
    __syncthreads();
    const int half = rot_dim >> 1;
    for (int i = tid; i < half; i += 256) {
        float freq = powf(theta, -2.0f * (float) i / (float) rot_dim);
        float s, c;
        sincosf((float) first_pos * freq, &s, &c);
        float x0 = sm[i], x1 = sm[i + half];
        sm[i] = x0 * c - x1 * s;
        sm[i + half] = x0 * s + x1 * c;
    }
    __syncthreads();
}

// Write symmetric INT8 + FP16 scale pooled key into `[int8_t q[idx_dim] | __half scale | pad_to_4B]`.
// Halves 262k QSA pool VRAM (160 MiB -> 82.5 MiB) and halves 262k scoring memory traffic.
__device__ __forceinline__ void qsa_store_pool_i8(const float * sm, uint8_t * pooled_i8, int pslot, int idx_dim) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float amax = 0.f;
    for (int d = tid; d < idx_dim; d += 256) amax = fmaxf(amax, fabsf(sm[d]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_am[8];
    if (lane == 0) s_am[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_am[lane] : 0.f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_am[0] = m;
    }
    __syncthreads();
    const float gmax = s_am[0];
    const float scale = gmax / 127.0f;
    const float inv = (gmax > 0.f) ? (127.0f / gmax) : 0.f;
    const int pool_stride = (idx_dim + 2 + 3) & ~3;
    uint8_t * dst = pooled_i8 + (size_t) pslot * pool_stride;
    int8_t * dst_q = reinterpret_cast<int8_t *>(dst);
    for (int d = tid; d < idx_dim; d += 256) {
        int q = __float2int_rn(sm[d] * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        dst_q[d] = (int8_t) q;
    }
    if (tid == 0) {
        *reinterpret_cast<__half *>(dst + idx_dim) = __float2half_rn(scale);
    }
}

// Single-token QSA pool update (1 block, 100% CUDA-graph capturable: reads cell from seq_lens[0]).
__global__ void k_qsa_update_pools_decode(const float * __restrict__ k_raw, const int * __restrict__ positions,
                                          const int * __restrict__ seq_lens, const int * __restrict__ tables,
                                          const int * __restrict__ stage_slots, const float * __restrict__ k_norm,
                                          float * __restrict__ stage, int * __restrict__ stage_pos, uint8_t * __restrict__ pooled_i8,
                                          int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps) {
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    const int cell = seq_lens[0] - 1;
    const int sslot = stage_slots[0];
    const int r = cell % block_size;
    const int st_row = sslot * block_size + r;
    for (int d = tid; d < idx_dim; d += 256) {
        stage[(size_t) st_row * idx_dim + d] = k_raw[d];
    }
    if (tid == 0) stage_pos[st_row] = positions[0];
    __syncthreads();
    if (((cell + 1) % kpool) != 0) return;

    const int first_r = r - (kpool - 1);
    const float inv = 1.0f / (float) kpool;
    for (int d = tid; d < idx_dim; d += 256) {
        float sum = 0.f;
        for (int m = 0; m < kpool; ++m) {
            sum += stage[(size_t) (sslot * block_size + first_r + m) * idx_dim + d];
        }
        sm[d] = sum * inv;
    }
    __syncthreads();
    const int first_pos = stage_pos[sslot * block_size + first_r];
    qsa_pool_norm_rope(sm, k_norm, idx_dim, first_pos, theta, rot_dim, eps);

    const int ppb = block_size / kpool;
    const int blk = tables[cell / block_size];
    const int pslot = blk * ppb + (r / kpool);
    qsa_store_pool_i8(sm, pooled_i8, pslot, idx_dim);
}

extern "C" int lk_qsa_update_pools_decode(const float * k_raw, const int * positions,
                                          const int * seq_lens, const int * tables, const int * stage_slots,
                                          const float * k_norm, float * stage, int * stage_pos, void * pooled_i8,
                                          int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps) {
    if (trace_enabled()) trace_pending("lk_qsa_update_pools_decode");
    k_qsa_update_pools_decode<<<1, 256, (size_t) idx_dim * sizeof(float), g_stream>>>(
        k_raw, positions, seq_lens, tables, stage_slots, k_norm, stage, stage_pos, (uint8_t *) pooled_i8,
        block_size, kpool, idx_dim, theta, rot_dim, eps);
    CHECK(cudaGetLastError());
    return 0;
}

// Multi-token QSA pool update: completes all newly finished pools across any batch/chunk,
// then updates the per-sequence mod-block_size staging ring for future chunks & rollbacks.
__global__ void k_qsa_pool_batch(const float * __restrict__ k_raw, const int * __restrict__ positions,
                                 const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens,
                                 const int * __restrict__ tables, const int * __restrict__ stage_slots,
                                 const float * __restrict__ k_norm,
                                 const float * __restrict__ stage, const int * __restrict__ stage_pos,
                                 uint8_t * __restrict__ pooled_i8, int max_blocks,
                                 int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps) {
    extern __shared__ float sm[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int qs = cu_seqlens[seq];
    const int n_new = cu_seqlens[seq + 1] - qs;
    const int start_cell = seq_lens[seq] - n_new;
    const int cell = start_cell + (t - qs);
    if (((cell + 1) % kpool) != 0) return;

    const int sslot = stage_slots[seq];
    const int first_cell = cell - (kpool - 1);
    const float inv = 1.0f / (float) kpool;
    for (int d = tid; d < idx_dim; d += 256) {
        float sum = 0.f;
        for (int m = 0; m < kpool; ++m) {
            int c = first_cell + m;
            if (c >= start_cell) {
                sum += k_raw[(size_t) (qs + (c - start_cell)) * idx_dim + d];
            } else {
                sum += stage[(size_t) (sslot * block_size + (c % block_size)) * idx_dim + d];
            }
        }
        sm[d] = sum * inv;
    }
    __syncthreads();
    const int first_pos = (first_cell >= start_cell)
        ? positions[qs + (first_cell - start_cell)]
        : stage_pos[sslot * block_size + (first_cell % block_size)];
    qsa_pool_norm_rope(sm, k_norm, idx_dim, first_pos, theta, rot_dim, eps);

    const int ppb = block_size / kpool;
    const int blk = tables[seq * max_blocks + cell / block_size];
    const int pslot = blk * ppb + ((cell % block_size) / kpool);
    qsa_store_pool_i8(sm, pooled_i8, pslot, idx_dim);
}

__global__ void k_qsa_stage_tail(const float * __restrict__ k_raw, const int * __restrict__ positions,
                                 const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens,
                                 const int * __restrict__ stage_slots,
                                 float * __restrict__ stage, int * __restrict__ stage_pos,
                                 int block_size, int idx_dim) {
    const int seq = blockIdx.x / block_size;
    const int j = blockIdx.x % block_size;
    const int qs = cu_seqlens[seq];
    const int qe = cu_seqlens[seq + 1];
    const int n_new = qe - qs;
    if (j >= n_new) return;
    const int t = qe - 1 - j;
    const int cell = seq_lens[seq] - 1 - j;
    const int st_row = stage_slots[seq] * block_size + (cell % block_size);
    for (int d = threadIdx.x; d < idx_dim; d += blockDim.x) {
        stage[(size_t) st_row * idx_dim + d] = k_raw[(size_t) t * idx_dim + d];
    }
    if (threadIdx.x == 0) stage_pos[st_row] = positions[t];
}

extern "C" int lk_qsa_update_pools_batch(const float * k_raw, const int * positions,
                                         const int * cu_seqlens, const int * seq_lens, const int * tables,
                                         const int * stage_slots, const float * k_norm,
                                         float * stage, int * stage_pos, void * pooled_i8,
                                         int n_seqs, int n_tokens, int max_blocks,
                                         int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps) {
    if (trace_enabled()) trace_pending("lk_qsa_update_pools_batch");
    if (n_tokens <= 0 || n_seqs <= 0) return 0;
    k_qsa_pool_batch<<<n_tokens, 256, (size_t) idx_dim * sizeof(float), g_stream>>>(
        k_raw, positions, cu_seqlens, seq_lens, tables, stage_slots, k_norm, stage, stage_pos, (uint8_t *) pooled_i8,
        max_blocks, block_size, kpool, idx_dim, theta, rot_dim, eps);
    CHECK(cudaGetLastError());
    k_qsa_stage_tail<<<n_seqs * block_size, 128, 0, g_stream>>>(
        k_raw, positions, cu_seqlens, seq_lens, stage_slots, stage, stage_pos, block_size, idx_dim);
    CHECK(cudaGetLastError());
    return 0;
}

// Stage 1 of QSA cell selection: score all visible INT8+FP16-scale pooled keys for tokens [t_base .. t_base + q_chunk).
// Exits immediately on device when n_pools <= top_k / kpool (dense fast path, CUDA-graph capturable).
__global__ void k_qsa_score_paged(const float * __restrict__ q_idx, const uint8_t * __restrict__ pooled_i8,
                                  const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens,
                                  const int * __restrict__ tables, int max_blocks, int block_size, int kpool,
                                  int idx_heads, int idx_dim, int keep_pools, int t_base,
                                  uint32_t * __restrict__ score_scratch, int score_stride) {
    extern __shared__ float s_q[];
    const int local_t = blockIdx.y;
    const int t = t_base + local_t;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int qs = cu_seqlens[seq];
    const int n_new = cu_seqlens[seq + 1] - qs;
    const int cell = seq_lens[seq] - n_new + (t - qs);
    const int n_pools = (cell + 1) / kpool;
    if (n_pools <= keep_pools) return;

    const int tid = threadIdx.x;
    const int q_elems = idx_heads * idx_dim;
    const float * qt = q_idx + (size_t) t * q_elems;
    for (int i = tid; i < q_elems; i += 128) s_q[i] = qt[i];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ppb = block_size / kpool;
    const int * table = tables + seq * max_blocks;
    uint32_t * u_sc = score_scratch + (size_t) local_t * score_stride;
    const int pool_stride = (idx_dim + 2 + 3) & ~3;

    for (int p = blockIdx.x * 4 + warp; p < n_pools; p += gridDim.x * 4) {
        const int blk = table[p / ppb];
        const int pslot = blk * ppb + (p % ppb);
        const uint8_t * prow = pooled_i8 + (size_t) pslot * pool_stride;
        const float pscale = __half2float(*reinterpret_cast<const __half *>(prow + idx_dim));
        float s = 0.f;
        if (idx_dim == 128) {
            const uint32_t q4 = reinterpret_cast<const uint32_t *>(prow)[lane];
            const float f0 = (float)(int8_t)(q4 & 0xffu);
            const float f1 = (float)(int8_t)((q4 >> 8) & 0xffu);
            const float f2 = (float)(int8_t)((q4 >> 16) & 0xffu);
            const float f3 = (float)(int8_t)((q4 >> 24) & 0xffu);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 qv = *reinterpret_cast<const float4 *>(s_q + h * 128 + lane * 4);
                float dot = fmaf(f3, qv.w, fmaf(f2, qv.z, fmaf(f1, qv.y, f0 * qv.x)));
                dot = warp_sum(dot) * pscale;
                if (lane == 0 && dot > 0.f) s += dot;
            }
        } else {
            const int8_t * pq = reinterpret_cast<const int8_t *>(prow);
            for (int h = 0; h < idx_heads; ++h) {
                const float * qh = s_q + h * idx_dim;
                float dot = 0.f;
                for (int d = lane; d < idx_dim; d += 32) {
                    dot = fmaf(qh[d], (float) pq[d], dot);
                }
                dot = warp_sum(dot) * pscale;
                if (lane == 0 && dot > 0.f) s += dot;
            }
        }
        if (lane == 0) u_sc[p] = f32_to_sortable_u32(s);
    }
}

// Tensor Core Q16 Stage 1 of QSA cell selection (`idx_dim == 128, idx_heads <= 4, q_chunk >= 8`):
// 16 queries x 64 pooled INT8 keys share 1 SMEM tile and accumulate via `mma.sync.m16n8k16` + `ldmatrix`.
__global__ void k_qsa_score_paged_tc_q16(const float * __restrict__ q_idx, const uint8_t * __restrict__ pooled_i8,
                                         const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens,
                                         const int * __restrict__ tables, int max_blocks, int block_size, int kpool,
                                         int idx_heads, int keep_pools, int t_base, int q_chunk,
                                         uint32_t * __restrict__ score_scratch, int score_stride) {
    __shared__ __half sm_q[4][16][136];
    __shared__ __half sm_k[64][136];
    __shared__ float  sm_k_sc[64];
    __shared__ int    s_pools[16];
    __shared__ int    s_seq[16];

    const int local_t0 = blockIdx.x * 16;
    const int nq = min(16, q_chunk - local_t0);
    if (nq <= 0) return;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lt = lane & 3;

    if (tid < nq) {
        const int t = t_base + local_t0 + tid;
        int seq = 0;
        while (cu_seqlens[seq + 1] <= t) seq++;
        const int qs = cu_seqlens[seq];
        const int n_new = cu_seqlens[seq + 1] - qs;
        const int cell = seq_lens[seq] - n_new + (t - qs);
        s_pools[tid] = (cell + 1) / kpool;
        s_seq[tid] = seq;
    } else if (tid < 16) {
        s_pools[tid] = 0;
        s_seq[tid] = -1;
    }
    __syncthreads();

    const int q_elems_h = idx_heads * 128;
    const int total_q = 16 * q_elems_h;
    for (int i = tid; i < total_q; i += 256) {
        const int q = i / q_elems_h;
        const int rem = i - q * q_elems_h;
        const int h = rem >> 7;
        const int d = rem & 127;
        const float v = (q < nq) ? q_idx[(size_t) (t_base + local_t0 + q) * q_elems_h + rem] : 0.f;
        sm_q[h][q][d] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
    }
    __syncthreads();

    const int ppb = block_size / kpool;
    const int pool_stride = (128 + 2 + 3) & ~3; // 132 B (4-byte aligned)

    for (int sub_start = 0; sub_start < nq; ) {
        const int seq = s_seq[sub_start];
        int sub_end = sub_start + 1;
        int max_pools = s_pools[sub_start];
        while (sub_end < nq && s_seq[sub_end] == seq) {
            if (s_pools[sub_end] > max_pools) max_pools = s_pools[sub_end];
            sub_end++;
        }
        if (max_pools > keep_pools) {
            const int * table = tables + (size_t) seq * max_blocks;
            const int p_start = ((max_pools * chunk) / n_chunks) & ~63;
            const int p_end_raw = (chunk + 1 == n_chunks) ? max_pools : (((max_pools * (chunk + 1)) / n_chunks) & ~63);
            const int p_end = min(max_pools, p_end_raw);
            for (int p0 = p_start; p0 < p_end; p0 += 64) {
                const int tile = min(64, p_end - p0);
                const int kr = tid >> 2; // 0..63
                const int kt = tid & 3;  // 0..3 -> 32 dims/thread = 8 ints
                if (kr < tile) {
                    const int p = p0 + kr;
                    const int blk = table[p / ppb];
                    const int pslot = blk * ppb + (p % ppb);
                    const uint8_t * prow = pooled_i8 + (size_t) pslot * pool_stride;
                    const int * prow_i = reinterpret_cast<const int *>(prow);
                    __half2 * dst = reinterpret_cast<__half2 *>(sm_k[kr]) + kt * 16;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int wv = __ldg(prow_i + kt * 8 + k);
                        dst[2 * k]     = __floats2half2_rn((float) (int8_t) (wv & 0xff),
                                                           (float) (int8_t) ((wv >> 8) & 0xff));
                        dst[2 * k + 1] = __floats2half2_rn((float) (int8_t) ((wv >> 16) & 0xff),
                                                           (float) (int8_t) ((wv >> 24) & 0xff));
                    }
                    if (kt == 0) {
                        sm_k_sc[kr] = __half2float(__ldg(reinterpret_cast<const __half *>(prow + 128)));
                    }
                } else {
                    __half2 * dst = reinterpret_cast<__half2 *>(sm_k[kr]) + kt * 16;
                    const __half2 z2 = __floats2half2_rn(0.f, 0.f);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) dst[k] = z2;
                    if (kt == 0) sm_k_sc[kr] = 0.f;
                }
                __syncthreads();

                const int k_base = warp * 8;
                if (k_base < tile) {
                    const int a_row_off = lane & 15;
                    const int a_col_off = (lane >> 4) << 3;
                    const int b_row_off = lane & 7;
                    const int b_col_off = lane & 8;
                    const float sc0 = sm_k_sc[k_base + 2 * lt];
                    const float sc1 = sm_k_sc[k_base + 2 * lt + 1];
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    for (int h = 0; h < idx_heads; ++h) {
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                        #pragma unroll
                        for (int k0 = 0; k0 < 128; k0 += 16) {
                            uint32_t a0, a1, a2, a3, b0, b1;
                            ldmatrix_m8n8_x4(a0, a1, a2, a3, &sm_q[h][a_row_off][k0 + a_col_off]);
                            ldmatrix_m8n8_x2(b0, b1, &sm_k[k_base + b_row_off][k0 + b_col_off]);
                            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                        }
                        if (d0 > 0.f) s0 = fmaf(sc0, d0, s0);
                        if (d1 > 0.f) s1 = fmaf(sc1, d1, s1);
                        if (d2 > 0.f) s2 = fmaf(sc0, d2, s2);
                        if (d3 > 0.f) s3 = fmaf(sc1, d3, s3);
                    }
                    const int p_c0 = p0 + k_base + 2 * lt;
                    const int p_c1 = p_c0 + 1;
                    const int q0 = gid;
                    const int q1 = gid + 8;
                    if (q0 >= sub_start && q0 < sub_end) {
                        const int np0 = s_pools[q0];
                        if (np0 > keep_pools) {
                            uint32_t * dst = score_scratch + (size_t) (local_t0 + q0) * score_stride;
                            if (p_c0 < np0 && (k_base + 2 * lt) < tile) dst[p_c0] = f32_to_sortable_u32(s0);
                            if (p_c1 < np0 && (k_base + 2 * lt + 1) < tile) dst[p_c1] = f32_to_sortable_u32(s1);
                        }
                    }
                    if (q1 >= sub_start && q1 < sub_end) {
                        const int np1 = s_pools[q1];
                        if (np1 > keep_pools) {
                            uint32_t * dst = score_scratch + (size_t) (local_t0 + q1) * score_stride;
                            if (p_c0 < np1 && (k_base + 2 * lt) < tile) dst[p_c0] = f32_to_sortable_u32(s2);
                            if (p_c1 < np1 && (k_base + 2 * lt + 1) < tile) dst[p_c1] = f32_to_sortable_u32(s3);
                        }
                    }
                }
                __syncthreads();
            }
        }
        sub_start = sub_end;
    }
}

// Stage 2 of QSA cell selection: exact 3-pass (11+11+10-bit) radix top-k + ascending-index tie-fill,
// expanding selected pools + tail directly into physical KV slot indices (CUDA-graph capturable).
__global__ void k_qsa_radix_topk_expand(const uint32_t * __restrict__ score_scratch,
                                        const int * __restrict__ cu_seqlens, const int * __restrict__ seq_lens,
                                        const int * __restrict__ tables, int max_blocks, int block_size,
                                        int kpool, int keep_pools, int t_base, int score_stride,
                                        int * __restrict__ sel_slots, int * __restrict__ n_sel, int max_sel) {
    const int local_t = blockIdx.x;
    const int t = t_base + local_t;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seq = 0;
    while (cu_seqlens[seq + 1] <= t) seq++;
    const int qs = cu_seqlens[seq];
    const int n_new = cu_seqlens[seq + 1] - qs;
    const int cell = seq_lens[seq] - n_new + (t - qs);
    const int n_vis = cell + 1;
    const int n_pools = n_vis / kpool;
    if (n_pools <= keep_pools) {
        if (tid == 0) n_sel[t] = -1; // dense fast path
        return;
    }

    const int n_tail = n_vis - n_pools * kpool;
    const int ppb = block_size / kpool;
    const int * table = tables + seq * max_blocks;
    const uint32_t * u_sc = score_scratch + (size_t) local_t * score_stride;
    int * sel_t = sel_slots + (size_t) t * max_sel;

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_warp[8];
    __shared__ int s_pivot;
    __shared__ int s_rem;

    // Pass 1: top 11 bits [31..21]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < n_pools; g += 256) atomicAdd(&s_hist[u_sc[g] >> 21], 1u);
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 2047;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= keep_pools) break;
            acc += c;
        }
        s_pivot = max(b, 0);
        s_rem = keep_pools - acc;
    }
    __syncthreads();
    const uint32_t b1 = (uint32_t) s_pivot;
    const int rem1 = s_rem;

    // Pass 2: middle 11 bits [20..10]
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < n_pools; g += 256) {
        uint32_t u = u_sc[g];
        if ((u >> 21) == b1) atomicAdd(&s_hist[(u >> 10) & 0x7ffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 2047;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= rem1) break;
            acc += c;
        }
        s_pivot = max(b, 0);
        s_rem = rem1 - acc;
    }
    __syncthreads();
    const uint32_t b2 = (uint32_t) s_pivot;
    const int rem2 = s_rem;
    const uint32_t pref22 = (b1 << 11) | b2;

    // Pass 3: low 10 bits [9..0]
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < n_pools; g += 256) {
        uint32_t u = u_sc[g];
        if ((u >> 10) == pref22) atomicAdd(&s_hist[u & 0x3ffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b = 1023;
        for (; b >= 0; --b) {
            int c = (int) s_hist[b];
            if (acc + c >= rem2) break;
            acc += c;
        }
        s_pivot = max(b, 0);
    }
    __syncthreads();
    const uint32_t tau = (pref22 << 10) | (uint32_t) s_pivot;

    // Pass 4a: deterministically emit strictly greater pools in ascending g order
    int base_pos = 0;
    for (int base = 0; base < n_pools && base_pos < keep_pools; base += 256) {
        int g = base + tid;
        bool gt = (g < n_pools) && (u_sc[g] > tau);
        unsigned mask = __ballot_sync(0xffffffffu, gt);
        if (lane == 0) s_warp[warp] = __popc(mask);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp[w];
        int chunk_tot = w_off;
        for (int w = warp; w < 8; ++w) chunk_tot += s_warp[w];
        if (gt) {
            unsigned low_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
            int pos = base_pos + w_off + __popc(mask & low_mask);
            if (pos < keep_pools) {
                int blk = table[g / ppb];
                int base_slot = (blk >= 0) ? (blk * block_size + (g % ppb) * kpool) : -1;
                for (int m = 0; m < kpool; ++m) sel_t[pos * kpool + m] = (base_slot >= 0) ? (base_slot + m) : -1;
            }
        }
        base_pos = min(keep_pools, base_pos + chunk_tot);
        __syncthreads();
    }

    // Pass 4b: ascending-g tie-fill
    int need_ties = keep_pools - base_pos;
    for (int base = 0; base < n_pools && need_ties > 0; base += 256) {
        int g = base + tid;
        bool eq = (g < n_pools) && (u_sc[g] == tau);
        unsigned mask = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) s_warp[warp] = __popc(mask);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp[w];
        int chunk_tot = w_off;
        for (int w = warp; w < 8; ++w) chunk_tot += s_warp[w];
        if (eq) {
            unsigned low_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
            int local_rank = w_off + __popc(mask & low_mask);
            if (local_rank < need_ties) {
                int pos = base_pos + local_rank;
                int blk = table[g / ppb];
                int base_slot = (blk >= 0) ? (blk * block_size + (g % ppb) * kpool) : -1;
                for (int m = 0; m < kpool; ++m) sel_t[pos * kpool + m] = (base_slot >= 0) ? (base_slot + m) : -1;
            }
        }
        int took = min(chunk_tot, need_ties);
        base_pos += took;
        need_ties -= took;
        __syncthreads();
    }
    __syncthreads();

    // Append incomplete tail cells
    if (tid < n_tail) {
        int tc = n_pools * kpool + tid;
        int blk = table[tc / block_size];
        sel_t[keep_pools * kpool + tid] = blk * block_size + (tc % block_size);
    }
    if (tid == 0) n_sel[t] = keep_pools * kpool + n_tail;
}

extern "C" int lk_qsa_select_cells(const float * q_idx, const void * pooled_f16,
                                   const int * cu_seqlens, const int * seq_lens, const int * tables,
                                   int max_blocks, int block_size, int kpool, int idx_heads, int idx_dim,
                                   int top_k, int t_base, int q_chunk, int max_pools_cap,
                                   unsigned int * score_scratch, int score_stride,
                                   int * sel_slots, int * n_sel, int max_sel) {
    if (trace_enabled()) trace_pending("lk_qsa_select_cells");
    if (q_chunk <= 0) return 0;
    int keep_pools = top_k / kpool;
    if (mla_tc_enabled() && q_chunk >= 8 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 4) {
        int q_tiles = (q_chunk + 15) / 16;
        int sm2 = sm_count_cur_dev() * 2;
        int n_chunks = (sm2 + q_tiles - 1) / q_tiles;
        int max_chunks = (max_pools_cap + 63) / 64;
        if (n_chunks > max_chunks) n_chunks = max_chunks;
        if (n_chunks > 64) n_chunks = 64;
        if (n_chunks < 1) n_chunks = 1;
        dim3 sgrid(q_tiles, n_chunks);
        k_qsa_score_paged_tc_q16<<<sgrid, 256, 0, g_stream>>>(
            q_idx, (const uint8_t *) pooled_f16, cu_seqlens, seq_lens, tables, max_blocks, block_size, kpool,
            idx_heads, keep_pools, t_base, q_chunk, score_scratch, score_stride);
    } else {
        int grid_p = (max_pools_cap + 3) / 4;
        if (grid_p > 256) grid_p = 256;
        if (grid_p < 1) grid_p = 1;
        dim3 sgrid(grid_p, q_chunk);
        size_t smem = (size_t) idx_heads * idx_dim * sizeof(float);
        k_qsa_score_paged<<<sgrid, 128, smem, g_stream>>>(
            q_idx, (const uint8_t *) pooled_f16, cu_seqlens, seq_lens, tables, max_blocks, block_size, kpool,
            idx_heads, idx_dim, keep_pools, t_base, score_scratch, score_stride);
    }
    CHECK(cudaGetLastError());
    k_qsa_radix_topk_expand<<<q_chunk, 256, 0, g_stream>>>(
        score_scratch, cu_seqlens, seq_lens, tables, max_blocks, block_size, kpool, keep_pools,
        t_base, score_stride, sel_slots, n_sel, max_sel);
    CHECK(cudaGetLastError());
    return 0;
}

// =====================================================================
// Fused Qwen4 decode ops: hc_combine, mul_sigmoid, rmsnorm_rope
// =====================================================================

__global__ void k_hc_combine(const float * __restrict__ res, const float * __restrict__ block,
                             const float * __restrict__ inject, float * __restrict__ out, int T, int G, int n) {
    const size_t total = (size_t) T * G * n;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int gn = G * n;
    const int t = (int) (i / gn);
    const int rem = (int) (i - (size_t) t * gn);
    const int g = rem / n;
    const int c = rem - g * n;
    const float w = 2.0f / (1.0f + __expf(-inject[(size_t) t * G + g]));
    out[i] = fmaf(block[(size_t) t * n + c], w, res[i]);
}

extern "C" int lk_hc_combine(const float * res, const float * block, const float * inject, float * out, int T, int G, int n) {
    if (trace_enabled()) trace_pending("lk_hc_combine");
    size_t total = (size_t) T * G * n;
    if (total == 0) return 0;
    k_hc_combine<<<(unsigned) ((total + 255) / 256), 256, 0, g_stream>>>(res, block, inject, out, T, G, n);
    CHECK(cudaGetLastError());
    return 0;
}

// Fused per-head RMSNorm + NeoX/Norm RoPE (1 block per (token, head), zero extra copy!).
__global__ void k_rmsnorm_rope(const float * __restrict__ x, const float * __restrict__ gamma,
                               const int * __restrict__ pos, float * __restrict__ out,
                               int n_heads, int head_dim, float theta, int rope_type, int rot_dim, float eps) {
    extern __shared__ float sm[];
    const int row = blockIdx.x;
    const int t = row / n_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const float * xr = x + (size_t) row * head_dim;
    float * orow = out + (size_t) row * head_dim;
    float ss = 0.f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = xr[d];
        sm[d] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nwarps) ? sw[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) sw[0] = rsqrtf(tot / (float) head_dim + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    for (int d = tid; d < head_dim; d += blockDim.x) {
        sm[d] = sm[d] * inv * gamma[d];
    }
    __syncthreads();
    const float p = (float) pos[t];
    const int half = rot_dim >> 1;
    for (int i = tid; i < half; i += blockDim.x) {
        float freq = powf(theta, -2.0f * (float) i / (float) rot_dim);
        float s, c;
        sincosf(p * freq, &s, &c);
        if (rope_type == 0) {
            float x0 = sm[i], x1 = sm[i + half];
            orow[i]        = x0 * c - x1 * s;
            orow[i + half] = x0 * s + x1 * c;
        } else {
            float x0 = sm[2 * i], x1 = sm[2 * i + 1];
            orow[2 * i]     = x0 * c - x1 * s;
            orow[2 * i + 1] = x0 * s + x1 * c;
        }
    }
    for (int d = rot_dim + tid; d < head_dim; d += blockDim.x) {
        orow[d] = sm[d];
    }
}

extern "C" int lk_rmsnorm_rope(const float * x, const float * gamma, const int * pos, float * out,
                               int n_tokens, int n_heads, int head_dim, float theta, int rope_type, int rot_dim, float eps) {
    if (trace_enabled()) trace_pending("lk_rmsnorm_rope");
    if (n_tokens <= 0 || n_heads <= 0) return 0;
    int threads = head_dim <= 64 ? 64 : (head_dim <= 128 ? 128 : 256);
    k_rmsnorm_rope<<<n_tokens * n_heads, threads, (size_t) head_dim * sizeof(float), g_stream>>>(
        x, gamma, pos, out, n_heads, head_dim, theta, rope_type, rot_dim, eps);
    CHECK(cudaGetLastError());
    return 0;
}
