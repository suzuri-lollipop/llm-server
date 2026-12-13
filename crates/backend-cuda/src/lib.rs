//! CUDA backend.
//!
//! The kernels live in `kernels/lk_cuda.cu` and are compiled by `build.rs`
//! with nvcc into a static library exposing a C ABI (the "thin C ABI" kernel
//! boundary of the plan). Weights are uploaded once; Q8_0 / Q4_0 / Q4_K stay
//! packed and are dequantized in registers by the GEMV kernels, everything
//! else is dequantized to FP32 on the host before upload.
//!
//! Paged KV storage follows the CPU backend's layout exactly, so the same
//! scheduler drives both and the logit-equivalence test compares them.

use std::collections::HashMap;
use std::ffi::c_void;
pub mod graph;

use std::sync::{Arc, Mutex, RwLock};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, QuantType, Result, RopeType, SamplingParams,
    TensorHandle, WeightData,
};

/// Real kernels (compiled by `build.rs` with nvcc).
#[cfg(cuda_kernels)]
mod ffi {
    use std::ffi::{c_char, c_void};
    extern "C" {
        pub fn lk_cuda_init(
            device: i32,
            cc_major: *mut i32,
            cc_minor: *mut i32,
            name: *mut c_char,
            name_len: i32,
        ) -> i32;
        pub fn lk_cuda_memory(device: i32, free: *mut usize, total: *mut usize) -> i32;
        pub fn lk_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn lk_cuda_free(p: *mut c_void);
        pub fn lk_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_memset(dst: *mut c_void, value: i32, bytes: usize) -> i32;
        pub fn lk_cuda_synchronize() -> i32;
        pub fn lk_cuda_last_error() -> *const c_char;
        pub fn lk_rmsnorm(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            cols: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_rope(
            x: *mut f32,
            pos: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            rope_type: i32,
            rot_dim: i32,
        ) -> i32;
        pub fn lk_silu_mul(g: *const f32, u: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_silu(x: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_mul(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_add(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_sigmoid(x: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_mul_rows(x: *const f32, s: *const f32, out: *mut f32, m: i32, n: i32) -> i32;
        pub fn lk_embedding(
            table: *const f32,
            ids: *const i32,
            out: *mut f32,
            n_tokens: i32,
            hidden: i32,
        ) -> i32;
        pub fn lk_gather_rows(
            x: *const f32,
            rows: *const i32,
            out: *mut f32,
            n_rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_gemm_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_dequant_rows(
            dtype: i32,
            src: *const u8,
            out: *mut f32,
            rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_0(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_k(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_argmax(logits: *const f32, rows: i32, cols: i32, out: *mut i32) -> i32;
        pub fn lk_rmsnorm_groups(
            x: *const f32,
            gamma: *const f32,
            out: *mut f32,
            rows: i32,
            groups: i32,
            n: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_l2norm_groups(x: *const f32, out: *mut f32, rows: i32, n: i32, eps: f32) -> i32;
        pub fn lk_group_mean(x: *const f32, out: *mut f32, t: i32, groups: i32, n: i32) -> i32;
        pub fn lk_add_grouped_scale(
            res: *const f32,
            block: *const f32,
            w: *const f32,
            out: *mut f32,
            t: i32,
            groups: i32,
            n: i32,
        ) -> i32;
        pub fn lk_mul_group_scale(
            x: *const f32,
            s: *const f32,
            out: *mut f32,
            rows: i32,
            n: i32,
        ) -> i32;
        pub fn lk_ple_gate(a: *const f32, b: *const f32, out: *mut f32, rows: i32, n: i32) -> i32;
        pub fn lk_conv1d(
            x: *const f32,
            hist: *const f32,
            w: *const f32,
            out: *mut f32,
            t: i32,
            hist_rows: i32,
            c: i32,
            k: i32,
            dilation: i32,
        ) -> i32;
        pub fn lk_conv1d_history(
            x: *mut f32,
            hist: *mut f32,
            t: i32,
            hist_rows: i32,
            c: i32,
        ) -> i32;
        pub fn lk_gdn(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            state: *mut f32,
            out: *mut f32,
            t0: i32,
            t1: i32,
            k_heads: i32,
            heads: i32,
            dk: i32,
            dv: i32,
        ) -> i32;
        pub fn lk_attention_hd(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_scale(x: *const f32, out: *mut f32, s: f32, n: i32) -> i32;
        pub fn lk_fill(out: *mut f32, v: f32, n: i32) -> i32;
        pub fn lk_split_cols(
            x: *const f32,
            l: *mut f32,
            r: *mut f32,
            rows: i32,
            cols: i32,
            a: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0_m1_split(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            k: i32,
            n: i32,
        ) -> i32;
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn lk_cuda_bench_gemv_q8_0r(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            k: i32,
            n: i32,
            iters: i32,
            ms: *mut f32,
        ) -> i32;
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn lk_cuda_bench_gemv_q8_0(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            k: i32,
            n: i32,
            iters: i32,
            ms: *mut f32,
        ) -> i32;
        pub fn lk_dequant_rows_q8_0r(src: *const u8, out: *mut f32, rows: i32, k: i32) -> i32;
        pub fn lk_cuda_gemv_q8_0r(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0_multi(
            x: *const f32,
            w0: *const u8,
            w1: *const u8,
            w2: *const u8,
            w3: *const u8,
            o0: *mut f32,
            o1: *mut f32,
            o2: *mut f32,
            o3: *mut f32,
            n0: i32,
            n1: i32,
            n2: i32,
            n3: i32,
            nmat: i32,
            k: i32,
            blocks: i32,
        ) -> i32;
        #[cfg_attr(not(test), allow(dead_code))]
        pub fn lk_cuda_stream_read(
            src: *const c_void,
            bytes: usize,
            iters: i32,
            ms: *mut f32,
        ) -> i32;
        pub fn lk_cuda_gemv_f32_m1(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0_m1(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_repeat_groups(
            x: *const f32,
            out: *mut f32,
            rows: i32,
            groups: i32,
            n: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_sample(
            logits: *const f32,
            rows: i32,
            cols: i32,
            mode: i32,
            temperature: f32,
            seed: u64,
            keys: *mut u64,
        ) -> i32;
        pub fn lk_hc_down(
            res: *const f32,
            gamma: *const f32,
            w: *const u8,
            xn: *mut f32,
            lo: *mut f32,
            inject: *mut f32,
            n: i32,
            groups: i32,
            n_lo: i32,
            n_inject: i32,
            eps: f32,
            inv_hc: f32,
        ) -> i32;
        pub fn lk_sigmoid_mul_mean(
            xn: *const f32,
            gate: *const f32,
            out: *mut f32,
            groups: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_timer_start() -> i32;
        pub fn lk_cuda_timer_stop_ms(ms: *mut f32) -> i32;
        pub fn lk_cuda_stream_begin_capture() -> i32;
        pub fn lk_cuda_stream_end_capture(graph: *mut *mut c_void) -> i32;
        pub fn lk_cuda_graph_instantiate(graph: *mut c_void, exec: *mut *mut c_void) -> i32;
        pub fn lk_cuda_graph_launch(exec: *mut c_void) -> i32;
        pub fn lk_cuda_graph_destroy(graph: *mut c_void, exec: *mut c_void) -> i32;
        pub fn lk_cuda_pinned_alloc(p: *mut *mut c_void, bytes: usize) -> i32;
        pub fn lk_cuda_pinned_free(p: *mut c_void) -> i32;
        pub fn lk_cuda_memcpy_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            to_device: i32,
        ) -> i32;

        #[allow(dead_code)]
        pub fn lk_moe_timed(
            x: *const f32,
            wg: *const *const u8,
            wu: *const *const u8,
            wd: *const *const u8,
            router: *const f32,
            n_experts: i32,
            kk: i32,
            normalize: i32,
            dtype: i32,
            k: i32,
            ffn: i32,
            hidden: i32,
            out: *mut f32,
            ms_topk: *mut f32,
            ms_gate_up: *mut f32,
            ms_down: *mut f32,
        ) -> i32;
        pub fn lk_gdn_decay(
            alpha: *const f32,
            dt: *const f32,
            al: *const f32,
            out: *mut f32,
            rows: i32,
            h: i32,
        ) -> i32;
        pub fn lk_scatter_add(
            contrib: *const f32,
            out: *mut f32,
            t: *const i32,
            n_members: i32,
            hidden: i32,
        ) -> i32;
        pub fn lk_gather_q8_0(
            table: *const u8,
            ids: *const i32,
            out: *mut f32,
            n_rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_moe_gate_up(
            x: *const f32,
            wg: *const *const u8,
            wu: *const *const u8,
            ids: *const i32,
            act: *mut f32,
            dtype: i32,
            k: i32,
            ffn: i32,
            n_sel: i32,
            n_routed_sel: i32,
            sg: *const u8,
            su: *const u8,
            sdtype: i32,
        ) -> i32;
        pub fn lk_moe_down(
            wd: *const *const u8,
            act: *const f32,
            weights: *const f32,
            ids: *const i32,
            out: *mut f32,
            dtype: i32,
            k: i32,
            hidden: i32,
            n_sel: i32,
            n_routed_sel: i32,
            sd: *const u8,
            sdtype: i32,
        ) -> i32;
        pub fn lk_shared_gate(x: *const f32, w: *const f32, k: i32, out: *mut f32) -> i32;
        pub fn lk_topk_softmax(
            logits: *const f32,
            n_experts: i32,
            kk: i32,
            normalize: i32,
            ids: *mut i32,
            weights: *mut f32,
            shared_logit: *const f32,
            shared_id: i32,
        ) -> i32;
        pub fn lk_kv_write(
            k: *const f32,
            v: *const f32,
            kc: *mut f32,
            vc: *mut f32,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_attention(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            cu: *const i32,
            lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_kv_copy(
            kc: *mut f32,
            vc: *mut f32,
            src: *const i32,
            dst: *const i32,
            n: i32,
            block_size: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_copy_f32(src: *const f32, dst: *mut f32, n: usize) -> i32;
    }
}

/// Runtime stubs when nvcc was not available
#[cfg(not(cuda_kernels))]
mod ffi {
    use std::ffi::{c_char, c_void};
    pub fn lk_cuda_init(_: i32, _: *mut i32, _: *mut i32, _: *mut c_char, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_memory(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub fn lk_cuda_malloc(_: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub fn lk_cuda_free(_: *mut c_void) {}
    pub fn lk_cuda_memcpy_h2d(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_memcpy_d2h(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_memset(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_synchronize() -> i32 {
        -1
    }
    pub fn lk_cuda_last_error() -> *const c_char {
        b"\0".as_ptr() as *const c_char
    }
    pub fn lk_rmsnorm(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32, _: f32) -> i32 {
        -1
    }
    pub fn lk_rope(
        _: *mut f32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_silu_mul(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_silu(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_mul(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_add(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_sigmoid(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_mul_rows(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_embedding(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_gather_rows(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_f32(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_gemm_f32(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_dequant_rows(_: i32, _: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q8_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q4_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q4_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_argmax(_: *const f32, _: i32, _: i32, _: *mut i32) -> i32 {
        -1
    }
    pub fn lk_rmsnorm_groups(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_l2norm_groups(_: *const f32, _: *mut f32, _: i32, _: i32, _: f32) -> i32 {
        -1
    }
    pub fn lk_group_mean(_: *const f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_add_grouped_scale(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_mul_group_scale(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_ple_gate(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_conv1d(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_conv1d_history(_: *mut f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_gdn(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_attention_hd(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_fill(_: *mut f32, _: f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_split_cols(_: *const f32, _: *mut f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q8_0_m1_split(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_bench_gemv_q8_0r(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_bench_gemv_q8_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_dequant_rows_q8_0r(_: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q8_0r(_: *const f32, _: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q8_0_multi(
        _: *const f32,
        _: *const u8,
        _: *const u8,
        _: *const u8,
        _: *const u8,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_f32_m1(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_stream_read(_: *const c_void, _: usize, _: i32, _: *mut f32) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q8_0_m1(_: *const f32, _: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_repeat_groups(_: *const f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_sample(
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: u64,
        _: *mut u64,
    ) -> i32 {
        -1
    }
    pub fn lk_hc_down(
        _: *const f32,
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_sigmoid_mul_mean(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_shared_gate(_: *const f32, _: *const f32, _: i32, _: *mut f32) -> i32 {
        -1
    }
    pub fn lk_cuda_timer_start() -> i32 {
        -1
    }
    pub fn lk_cuda_timer_stop_ms(_: *mut f32) -> i32 {
        -1
    }
    pub fn lk_cuda_stream_begin_capture() -> i32 {
        -1
    }
    pub fn lk_cuda_stream_end_capture(_: *mut *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_graph_instantiate(_: *mut c_void, _: *mut *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_graph_launch(_: *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_graph_destroy(_: *mut c_void, _: *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_pinned_alloc(_: *mut *mut c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_pinned_free(_: *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_memcpy_async(_: *mut c_void, _: *const c_void, _: usize, _: i32) -> i32 {
        -1
    }
    pub fn lk_moe_gate_up(
        _: *const f32,
        _: *const *const u8,
        _: *const *const u8,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *const u8,
        _: *const u8,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_moe_down(
        _: *const *const u8,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *const u8,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_topk_softmax(
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut i32,
        _: *mut f32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_moe_timed(
        _: *const f32,
        _: *const *const u8,
        _: *const *const u8,
        _: *const *const u8,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_scale(_: *const f32, _: *mut f32, _: f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_gdn_decay(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_scatter_add(_: *const f32, _: *mut f32, _: *const i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_gather_q8_0(_: *const u8, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_kv_write(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_attention(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_kv_copy(
        _: *mut f32,
        _: *mut f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_copy_f32(_: *const f32, _: *mut f32, _: usize) -> i32 {
        -1
    }
}

fn check(code: i32, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        std::ffi::CStr::from_ptr(ffi::lk_cuda_last_error())
            .to_string_lossy()
            .into_owned()
    };
    Err(EngineError::BackendOp {
        backend: "cuda".into(),
        msg: format!("{what}: {msg}"),
    })
}

/// Device memory buffer (element count in f32 units unless noted).
pub struct DeviceBuffer {
    ptr: *mut c_void,
    pub len: usize,
    /// Pool size class (the allocation may be larger than `len`).
    class: usize,
    /// A view into another buffer keeps that base alive and frees nothing.
    owner: Option<Arc<DeviceBuffer>>,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

// Size-class free list for device buffers: every op allocates its output,
// and a cudaMalloc/cudaFree pair per op costs more than the kernel.
//
// The pool is per thread: a buffer returns to it on drop while its kernels
// may still be in flight, which is only safe for the thread that issued
// them (the engine thread). Concurrent users (unit tests) get their own.
thread_local! {
    static POOL: Mutex<HashMap<usize, Vec<DeviceBuffer>>> = Mutex::new(HashMap::new());
    static POOL_LIVE: Mutex<HashMap<usize, usize>> = Mutex::new(HashMap::new());
    static POOL_HIGH: Mutex<HashMap<usize, usize>> = Mutex::new(HashMap::new());
}

fn buffer_pool() -> &'static Mutex<HashMap<usize, Vec<DeviceBuffer>>> {
    POOL.with(|p| unsafe { std::mem::transmute::<&Mutex<_>, &'static Mutex<_>>(p) })
}

/// Most buffers of each size class alive at once (seen so far).
fn pool_high_water() -> &'static Mutex<HashMap<usize, usize>> {
    POOL_HIGH.with(|p| unsafe { std::mem::transmute::<&Mutex<_>, &'static Mutex<_>>(p) })
}

/// Live buffers per size class (allocated and not yet returned).
fn pool_live() -> &'static Mutex<HashMap<usize, usize>> {
    POOL_LIVE.with(|p| unsafe { std::mem::transmute::<&Mutex<_>, &'static Mutex<_>>(p) })
}

/// Fill the pool so a replayed step never allocates: every size class gets
/// at least as many free buffers as were ever alive at once.
pub fn pool_top_up() -> Result<()> {
    let hw = pool_high_water().lock().unwrap().clone();
    let live = pool_live().lock().unwrap().clone();
    let mut pool = buffer_pool().lock().unwrap();
    for (class, &high) in &hw {
        let need = high + 4;
        let entry = pool.entry(*class).or_default();
        let missing = need.saturating_sub(entry.len() + live.get(class).copied().unwrap_or(0));
        for _ in 0..missing {
            let bytes = class * 4;
            let ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            if ptr.is_null() {
                return Err(EngineError::Backend(format!(
                    "cuda: pool top-up failed for {bytes} bytes"
                )));
            }
            entry.push(DeviceBuffer {
                ptr,
                len: 0,
                class: *class,
                owner: None,
            });
        }
    }
    Ok(())
}

/// Buff above this many floats (16 MB) are allocated exactly and never
/// pooled: rounding them up would waste gigabytes.
const POOL_MAX_FLOATS: usize = 4 << 20;

fn size_class(len: usize) -> usize {
    len.max(256).next_power_of_two()
}

impl DeviceBuffer {
    /// `len` zeroed floats.
    fn zeroed(len: usize) -> Result<Self> {
        let b = Self::alloc(len)?;
        check(
            unsafe { ffi::lk_fill(b.as_mut_ptr(), 0.0, len as i32) },
            "fill",
        )?;
        Ok(b)
    }

    /// Take `len` floats from the pool (or the device); the buffer returns
    /// to the pool on drop.
    fn alloc(len: usize) -> Result<Self> {
        let class = if len > POOL_MAX_FLOATS {
            len
        } else {
            size_class(len)
        };
        if len <= POOL_MAX_FLOATS {
            {
                let mut live = pool_live().lock().expect("live");
                let l = live.entry(class).or_insert(0);
                *l += 1;
                let mut hw = pool_high_water().lock().expect("high water");
                let h = hw.entry(class).or_insert(0);
                *h = (*h).max(*l);
            }
            if let Some(mut b) = buffer_pool()
                .lock()
                .expect("pool")
                .get_mut(&class)
                .and_then(Vec::pop)
            {
                b.len = len;
                return Ok(b);
            }
        }
        let bytes = class * 4;
        let ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
        if ptr.is_null() {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(0, &mut free, &mut total);
            }
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {bytes} bytes (free {free} of {total})"
            )));
        }
        Ok(Self {
            ptr,
            len,
            class,
            owner: None,
        })
    }

    /// A view of `len` floats starting `offset_bytes` into this buffer; the
    /// view shares the allocation and must not outlive it (it keeps it alive).
    fn view(self: &Arc<Self>, offset_bytes: usize, len: usize) -> Self {
        Self {
            ptr: unsafe { (self.ptr as *mut u8).add(offset_bytes) } as *mut c_void,
            len,
            class: 0,
            owner: Some(Arc::clone(self)),
        }
    }

    pub fn as_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    pub fn as_mut_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    /// Upload f32 values.
    fn from_slice(data: &[f32]) -> Result<Self> {
        let b = Self::alloc(data.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len() * 4) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// Download the raw bytes (packed weights).
    fn to_vec_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.len * 4];
        check(
            unsafe { ffi::lk_cuda_memcpy_d2h(out.as_mut_ptr() as *mut _, self.ptr, out.len()) },
            "memcpy d2h bytes",
        )?;
        Ok(out)
    }

    /// Upload i32 values.
    fn from_slice_bytemuck(v: &[i32]) -> Result<Self> {
        let b = Self::alloc(v.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, v.as_ptr() as *const _, v.len() * 4) },
            "memcpy h2d i32",
        )?;
        Ok(b)
    }

    /// Upload raw bytes (packed weights); `len` is the byte count here.
    fn from_bytes(data: &[u8]) -> Result<Self> {
        // 8 bytes of slack: the GEMV's unaligned 4-byte reads of the last
        // Q8_0 block may touch up to 2 bytes past the last row
        let b = Self::alloc(data.len().div_ceil(4) + 2)?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// `n` zeroed 64-bit words.
    fn zeroed_u64(n: usize) -> Result<Self> {
        let b = Self::alloc(n * 2)?;
        check(
            unsafe { ffi::lk_cuda_memset(b.as_mut_ptr() as *mut c_void, 0, n * 8) },
            "memset",
        )?;
        Ok(b)
    }

    fn to_vec_u64(&self, len: usize) -> Result<Vec<u64>> {
        let mut out = vec![0u64; len];
        check(
            unsafe { ffi::lk_cuda_memcpy_d2h(out.as_mut_ptr() as *mut _, self.ptr, len * 8) },
            "memcpy d2h",
        )?;
        Ok(out)
    }

    fn to_vec(&self, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; len];
        check(
            unsafe { ffi::lk_cuda_memcpy_d2h(out.as_mut_ptr() as *mut _, self.ptr, len * 4) },
            "memcpy d2h",
        )?;
        Ok(out)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.owner.is_some() {
            return;
        }
        let class = self.class;
        if class == 0 || class > POOL_MAX_FLOATS {
            unsafe { ffi::lk_cuda_free(self.ptr) };
            return;
        }
        // the thread's pools may already be gone during thread teardown:
        // then the buffer is simply released
        let pooled = POOL
            .try_with(|p| {
                let mut pool = p.lock().expect("pool");
                // small classes are cheap: keep up to 64K of them so a
                // recorded step's many tiny tensors never trigger a free
                // under capture
                let cap = ((256usize << 20) / (class * 4)).clamp(65536, 1 << 30);
                let entry = pool.entry(class).or_default();
                if entry.len() >= cap {
                    return false;
                }
                entry.push(Self {
                    ptr: self.ptr,
                    len: 0,
                    class,
                    owner: None,
                });
                true
            })
            .unwrap_or(false);
        let _ = POOL_LIVE.try_with(|l| {
            if let Ok(mut live) = l.lock() {
                if let Some(c) = live.get_mut(&class) {
                    *c = c.saturating_sub(1);
                }
            }
        });
        if pooled {
            self.ptr = std::ptr::null_mut();
        } else {
            unsafe { ffi::lk_cuda_free(self.ptr) };
        }
    }
}

enum CudaWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    Packed {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Q8_0 dense weight in the 144-byte 4-block group layout (decode GEMV).
    PackedQ8R {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Packed Q8_0 rows kept in host memory (experts, PLE table); every use
    /// uploads just the rows it needs.
    HostQ8 {
        rows: usize,
        cols: usize,
        data: bytes::Bytes,
    },
}

/// Dequantize table rows on the host (small gathers from packed or
/// host-resident tables).
fn gather_rows_host(
    src: &[u8],
    dtype: QuantType,
    ids: &[u32],
    hidden: usize,
    prefix: &str,
) -> Result<Vec<f32>> {
    let mut rows = vec![0f32; ids.len() * hidden];
    let (bs, bpb) = (dtype.block_size(), dtype.bytes_per_block().unwrap());
    for (i, id) in ids.iter().enumerate() {
        let start = *id as usize * (hidden / bs) * bpb;
        let src = &src[start..start + (hidden / bs) * bpb];
        gguf::dequant::dequantize_into(dtype, src, &mut rows[i * hidden..(i + 1) * hidden])
            .map_err(|e| EngineError::Backend(format!("{prefix} row {id}: {e}")))?;
    }
    Ok(rows)
}

/// The PLE n-gram table (20 GB, 16 rows read per token) always stays on the
/// host; experts stay only when `host_experts` is set.
fn is_host_weight(prefix: &str, host_experts: bool) -> bool {
    prefix.ends_with("ple_table") || (host_experts && prefix.contains(".mlp.experts."))
}

impl CudaWeight {
    fn rows(&self) -> usize {
        match self {
            CudaWeight::F32 { rows, .. }
            | CudaWeight::Packed { rows, .. }
            | CudaWeight::PackedQ8R { rows, .. }
            | CudaWeight::HostQ8 { rows, .. } => *rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            CudaWeight::F32 { cols, .. }
            | CudaWeight::Packed { cols, .. }
            | CudaWeight::PackedQ8R { cols, .. }
            | CudaWeight::HostQ8 { cols, .. } => *cols,
        }
    }
}

struct CudaKvLayer {
    block_size: usize,
    num_blocks: usize,
    num_kv_heads: usize,
    head_dim: usize,
    k: DeviceBuffer,
    v: DeviceBuffer,
}

#[derive(Clone, Debug)]
pub struct CudaOptions {
    pub device: i32,
    /// Keep Q8_0/Q4_0/Q4_K packed (register dequantization in the GEMV).
    pub packed: bool,
    /// Use the tiled GEMM above this many query tokens.
    pub gemm_threshold: usize,
    /// Keep MoE experts and the PLE table in host memory (streamed per token)
    /// instead of uploading them: a 35B MoE does not fit a 24 GB card otherwise.
    pub host_experts: bool,
    /// Record a decode step into a CUDA graph and replay it (default on).
    pub disable_graphs: bool,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            packed: true,
            gemm_threshold: 8,
            host_experts: false,
            disable_graphs: std::env::var_os("LK_CUDA_NO_GRAPHS").is_some(),
        }
    }
}

pub struct CudaBackend {
    options: CudaOptions,
    weights: RwLock<HashMap<String, Arc<CudaWeight>>>,
    kv: RwLock<HashMap<String, Arc<CudaKvLayer>>>,
    /// Per (layer, request) recurrent state of the linear-attention layers.
    recurrent: Mutex<HashMap<(String, u64), RecurrentCuda>>,
    /// Device-resident expert pointer tables per MoE layer prefix.
    expert_tables: Mutex<HashMap<String, Arc<ExpertTables>>>,
    /// Decode-step CUDA graph capture and replay.
    pub(crate) graph: graph::GraphState,
    /// Seed source for device sampling when a request carries no seed.
    rng: Mutex<backend_cpu::SmallRng>,
    device_name: String,
}

#[derive(Default)]
struct RecurrentCuda {
    /// Depthwise conv history `[hist_rows, C]`.
    conv: Option<DeviceBuffer>,
    /// DeltaNet state `[H, dv, dk]`.
    state: Option<DeviceBuffer>,
}

impl CudaBackend {
    pub fn new(options: CudaOptions) -> Result<Self> {
        let mut name = [0u8; 256];
        let (mut maj, mut min) = (0, 0);
        check(
            unsafe {
                ffi::lk_cuda_init(
                    options.device,
                    &mut maj,
                    &mut min,
                    name.as_mut_ptr() as *mut _,
                    name.len() as i32,
                )
            },
            "init",
        )?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let device_name = String::from_utf8_lossy(&name[..end]).into_owned();
        Ok(Self {
            options,
            weights: RwLock::new(HashMap::new()),
            kv: RwLock::new(HashMap::new()),
            recurrent: Mutex::new(HashMap::new()),
            expert_tables: Mutex::new(HashMap::new()),
            graph: graph::GraphState::new(),
            rng: Mutex::new(backend_cpu::SmallRng::new(0x5EED_CAFE)),
            device_name: format!("{device_name} (sm_{maj}{min})"),
        })
    }

    /// True when the kernels were compiled in.
    pub fn kernels_available() -> bool {
        cfg!(cuda_kernels)
    }

    /// Device-side timer for a stretch of queued work (profiling).
    pub fn timer_start(&self) {
        unsafe { ffi::lk_cuda_timer_start() };
    }

    /// Milliseconds elapsed on the device since the last `timer_start`.
    pub fn timer_stop_ms(&self) -> f32 {
        let mut ms = 0f32;
        unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
        ms
    }

    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0usize, 0usize);
        check(
            unsafe { ffi::lk_cuda_memory(self.options.device, &mut f, &mut t) },
            "meminfo",
        )?;
        Ok((f, t))
    }

    fn weight(&self, prefix: &str) -> Result<Arc<CudaWeight>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .cloned()
            .ok_or_else(|| EngineError::MissingWeight(prefix.to_string()))
    }

    fn buf<'a>(&self, t: &'a TensorHandle) -> Result<&'a Arc<DeviceBuffer>> {
        t.expect_payload::<Arc<DeviceBuffer>>("cuda")
    }

    /// Wrap a device buffer as a tensor; under capture the handle is also
    /// recorded as an op output so a replay can hand it back without work.
    fn tensor(&self, shape: Vec<usize>, data: DeviceBuffer) -> TensorHandle {
        let t = TensorHandle::new(shape, Arc::new(Arc::new(data)));
        // the warm-up pass records too, so the buffer high-water mark
        // includes the outputs a capture keeps alive
        if matches!(
            self.graph.mode(),
            graph::Mode::Capturing | graph::Mode::Warming
        ) {
            self.graph.record_output(&t);
        }
        t
    }

    /// Host u32/i32 values as a device buffer (a graph site when recording).
    fn host_input_u32(&self, v: &[u32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    fn host_input_i32(&self, v: &[i32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    /// Device pointer behind a recorded tensor handle.
    fn handle_ptr(t: &TensorHandle) -> *mut f32 {
        t.payload_arc()
            .downcast::<Arc<DeviceBuffer>>()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut())
    }

    /// Replay short-circuit: the recorded output of this op, if replaying.
    fn replaying(&self) -> Option<TensorHandle> {
        self.graph.next_output()
    }

    /// `x[m,k] @ w[n,k]^T` with GEMV / GEMM / packed dispatch.
    /// `x[m,k] @ W[n,k]^T`. The GEMV kernels carry at most 4 token rows, so
    /// wider batches are chunked through them (no dequantization scratch);
    /// the F32 GEMM path handles big prefills directly.
    fn matmul(
        &self,
        x: &Arc<DeviceBuffer>,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let out = DeviceBuffer::alloc(m * n)?;
        let gemv = profile.matmul_kernel(m) == engine_core::MatmulKernel::Gemv;
        let x_ptr = x.as_ptr();
        let out_ptr = out.as_mut_ptr();
        match w {
            CudaWeight::F32 { .. } if !gemv => {
                self.matmul_launch(x_ptr, m, k, w, n, out_ptr)?;
            }
            _ => {
                for c in (0..m).step_by(4) {
                    let mc = (m - c).min(4);
                    self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                        out_ptr.add(c * n)
                    })?;
                }
            }
        }
        Ok(self.tensor(vec![m, n], out))
    }

    /// One kernel launch for at most 4 token rows (the kernels' accumulator
    /// limit) or the F32 GEMM for any `m`.
    fn matmul_launch(
        &self,
        x: *const f32,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        out: *mut f32,
    ) -> Result<()> {
        let r = match w {
            CudaWeight::PackedQ8R { data, .. } if m == 1 => unsafe {
                ffi::lk_cuda_gemv_q8_0r(x, data.as_ptr() as *const u8, out, k as i32, n as i32)
            },
            CudaWeight::PackedQ8R {
                data, rows, cols, ..
            } => {
                // prefill: dequantize the repacked rows to a scratch, then GEMM
                let scratch = DeviceBuffer::alloc(rows * cols)?;
                check(
                    unsafe {
                        ffi::lk_dequant_rows_q8_0r(
                            data.as_ptr() as *const u8,
                            scratch.as_mut_ptr(),
                            *rows as i32,
                            k as i32,
                        )
                    },
                    "dequant_rows_q8_0r",
                )?;
                unsafe { ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32) }
            }
            CudaWeight::HostQ8 { .. } => {
                return Err(EngineError::Backend(
                    "cuda: host weight reached matmul without upload".into(),
                ))
            }
            CudaWeight::F32 { data, .. } if m == 1 && k.is_multiple_of(4) => unsafe {
                ffi::lk_cuda_gemv_f32_m1(x, data.as_ptr(), out, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } if m <= 4 => unsafe {
                ffi::lk_cuda_gemv_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } => unsafe {
                ffi::lk_gemm_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::Packed { dtype, data, .. } if m <= 4 => match dtype {
                QuantType::Q8_0 if m == 1 && n <= 1024 && k >= 4096 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1_split(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 if m == 1 && std::env::var_os("LK_CUDA_NO_M1").is_none() => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 => unsafe {
                    ffi::lk_cuda_gemv_q8_0(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q4_0 => unsafe {
                    ffi::lk_cuda_gemv_q4_0(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q4K => unsafe {
                    ffi::lk_cuda_gemv_q4_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                other => {
                    return Err(EngineError::Backend(format!(
                        "no CUDA GEMV kernel for {other}"
                    )))
                }
            },
            CudaWeight::Packed { dtype, data, .. } => {
                // packed weights with more than 4 rows: dequantize the whole
                // matrix to a scratch and run the F32 GEMM
                let dt = match dtype {
                    QuantType::Q8_0 => 8,
                    QuantType::Q4_0 => 2,
                    QuantType::Q4K => 12,
                    other => {
                        return Err(EngineError::Backend(format!(
                            "no dequant kernel for {other}"
                        )))
                    }
                };
                let scratch = DeviceBuffer::alloc(w.rows() * k)?;
                check(
                    unsafe {
                        ffi::lk_cuda_dequant_rows(
                            dt,
                            data.as_ptr() as *const u8,
                            scratch.as_mut_ptr(),
                            w.rows() as i32,
                            k as i32,
                        )
                    },
                    "dequant_rows",
                )?;
                unsafe { ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32) }
            }
        };
        check(r, "matmul")
    }
}

/// Whether the expert weight under `prefix` is a packed device tensor.
fn experts_packed(be: &CudaBackend, prefix: &str) -> bool {
    matches!(be.weight(prefix), Ok(w) if matches!(&*w, CudaWeight::Packed { .. }))
}

/// Q8_0 rows -> 4-block groups of 144 bytes: quants of 4 blocks (128 B),
/// then their 4 scales (8 B), then 8 bytes of padding.
fn repack_q8_0(data: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    let nb = cols / 32;
    if !nb.is_multiple_of(4) || data.len() < rows * nb * 34 {
        return Err(EngineError::Backend("q8_0 repack: bad shape".into()));
    }
    let ng = nb / 4;
    let mut out = vec![0u8; rows * ng * 144];
    for r in 0..rows {
        let src = &data[r * nb * 34..(r + 1) * nb * 34];
        let dst = &mut out[r * ng * 144..(r + 1) * ng * 144];
        for g in 0..ng {
            let d = &mut dst[g * 144..(g + 1) * 144];
            for b in 0..4 {
                let blk = &src[(g * 4 + b) * 34..(g * 4 + b + 1) * 34];
                d[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
                d[128 + 2 * b..130 + 2 * b].copy_from_slice(&blk[0..2]);
            }
        }
    }
    Ok(out)
}

/// Raw bytes of a pointer slice (for uploading pointer tables).
fn ptr_bytes(v: &[*const u8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Decode MoE for one token: two fused kernels over the selected experts
/// (gate|up, then down with the routing weights accumulated on device).
/// Per-layer expert pointer tables (device resident): `[experts]` pointers
/// for gate, up and down, so a decode step uploads only the selected ids.
/// The shared expert of a MoE layer (folded into the fused MoE kernels).
struct SharedExpert {
    prefix: String,
    gate_prefix: String,
}

struct ExpertTables {
    dtype: i32,
    ffn: usize,
    k: usize,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    down: DeviceBuffer,
}

fn expert_tables(be: &CudaBackend, prefix: &str) -> Result<Arc<ExpertTables>> {
    if let Some(t) = be.expert_tables.lock().expect("expert tables").get(prefix) {
        return Ok(Arc::clone(t));
    }
    let scan = be.weights.read().expect("weights");
    let n = scan
        .keys()
        .filter_map(|k| {
            k.strip_prefix(prefix)
                .and_then(|r| r.strip_prefix('.'))
                .and_then(|r| r.split('.').next())
                .and_then(|e| e.parse::<usize>().ok())
        })
        .max()
        .map(|e| e + 1)
        .ok_or_else(|| EngineError::Backend(format!("{prefix}: no experts loaded")))?;
    let mut gate = vec![std::ptr::null::<u8>(); n];
    let mut up = gate.clone();
    let mut down = gate.clone();
    let (mut dtype, mut ffn, mut k) = (0i32, 0usize, 0usize);
    for e in 0..n {
        let (g, u, d) = (
            scan.get(&format!("{prefix}.{e}.gate_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.gate_proj missing")))?,
            scan.get(&format!("{prefix}.{e}.up_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.up_proj missing")))?,
            scan.get(&format!("{prefix}.{e}.down_proj"))
                .ok_or_else(|| EngineError::Backend(format!("{prefix}.{e}.down_proj missing")))?,
        );
        let ptr = |w: &CudaWeight| -> Result<(*const u8, usize, usize)> {
            match w {
                CudaWeight::Packed {
                    dtype,
                    data,
                    rows,
                    cols,
                    ..
                } => {
                    match dtype {
                        QuantType::Q8_0 | QuantType::Q4K => {}
                        other => {
                            return Err(EngineError::Backend(format!(
                                "moe: no fused kernel for {other}"
                            )))
                        }
                    }
                    Ok((data.as_ptr() as *const u8, *rows, *cols))
                }
                _ => Err(EngineError::Backend(
                    "moe: experts must be packed on the device".into(),
                )),
            }
        };
        let (gp, rows, cols) = ptr(g)?;
        let (up_, _, _) = ptr(u)?;
        let (dp, _, _) = ptr(d)?;
        gate[e] = gp;
        up[e] = up_;
        down[e] = dp;
        dtype = match &**g {
            CudaWeight::Packed { dtype, .. } => match dtype {
                QuantType::Q8_0 => 8,
                _ => 12,
            },
            _ => 0,
        };
        ffn = rows;
        k = cols;
    }
    drop(scan);
    let t = Arc::new(ExpertTables {
        dtype,
        ffn,
        k,
        gate: DeviceBuffer::from_bytes(ptr_bytes(&gate))?,
        up: DeviceBuffer::from_bytes(ptr_bytes(&up))?,
        down: DeviceBuffer::from_bytes(ptr_bytes(&down))?,
    });
    be.expert_tables
        .lock()
        .expect("expert tables")
        .insert(prefix.to_string(), Arc::clone(&t));
    Ok(t)
}

/// Decode MoE for one token: two fused kernels over the selected experts
/// (gate|up, then down with the routing weights accumulated on device).
fn moe_decode(
    be: &CudaBackend,
    input: &TensorHandle,
    prefix: &str,
    ids: &[u32],
    weights: &[f32],
    hidden: usize,
) -> Result<TensorHandle> {
    let t = expert_tables(be, prefix)?;
    let x = be.buf(input)?;
    let n_sel = ids.len();
    let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
    let d_ids = DeviceBuffer::from_slice_bytemuck(&ids_i32)?;
    let d_weights = DeviceBuffer::from_slice(weights)?;
    let act = DeviceBuffer::alloc(n_sel * t.ffn)?;
    let out = DeviceBuffer::zeroed(hidden)?;
    check(
        unsafe {
            ffi::lk_moe_gate_up(
                x.as_ptr(),
                t.gate.as_ptr() as *const *const u8,
                t.up.as_ptr() as *const *const u8,
                d_ids.as_ptr() as *const i32,
                act.as_mut_ptr(),
                t.dtype,
                t.k as i32,
                t.ffn as i32,
                n_sel as i32,
                n_sel as i32,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        },
        "moe_gate_up",
    )?;
    check(
        unsafe {
            ffi::lk_moe_down(
                t.down.as_ptr() as *const *const u8,
                act.as_ptr(),
                d_weights.as_ptr(),
                d_ids.as_ptr() as *const i32,
                out.as_mut_ptr(),
                t.dtype,
                t.ffn as i32,
                hidden as i32,
                n_sel as i32,
                n_sel as i32,
                std::ptr::null(),
                0,
            )
        },
        "moe_down",
    )?;
    Ok(be.tensor(vec![1, hidden], out))
}

impl CudaBackend {
    /// Routed experts plus (optionally) the shared expert as one extra
    /// always-selected expert whose weight is sigmoid(shared_gate_logit).
    #[allow(clippy::too_many_arguments)]
    fn fused_moe(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared: Option<&SharedExpert>,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (m, hidden) = input.try_dims2("moe")?;
        let (rows, n_experts) = router_logits.try_dims2("router")?;
        let shared_ok = match shared {
            None => true,
            Some(sh) => {
                experts_packed(self, &format!("{}.gate_proj", sh.prefix))
                    && matches!(self.weight(&sh.gate_prefix), Ok(w) if matches!(&*w, CudaWeight::F32 { .. }))
            }
        };
        if m == 1 && rows == 1 && k <= 16 && shared_ok {
            let Ok(t) = expert_tables(self, prefix) else {
                // unpacked experts (f32 synthetic models): generic path
                let (ids, weights) = self.topk_softmax(router_logits, k, normalize)?;
                return self.moe(input, prefix, &ids, &weights, profile);
            };
            let n_routed = k;
            let n_sel = k + usize::from(shared.is_some());
            let (x, r) = (self.buf(input)?, self.buf(router_logits)?);
            let d_ids = DeviceBuffer::alloc(n_sel)?;
            let d_w = DeviceBuffer::alloc(n_sel)?;
            let no_buf = DeviceBuffer::alloc(0).ok();
            let (sg, su, sd, sdtype, gate_buf) = match shared {
                None => (
                    std::ptr::null::<u8>(),
                    std::ptr::null::<u8>(),
                    std::ptr::null::<u8>(),
                    0,
                    no_buf,
                ),
                Some(sh) => {
                    let gate_w = self.weight(&sh.gate_prefix)?;
                    let gate_ptr = match &*gate_w {
                        CudaWeight::F32 { data, .. } => data.as_ptr(),
                        _ => {
                            return Err(EngineError::Backend(
                                "cuda: shared gate must be f32".into(),
                            ))
                        }
                    };
                    // the sigmoid gate is computed on the device; the buffer
                    // must outlive the top-k launch
                    let d_gate = DeviceBuffer::alloc(1)?;
                    check(
                        unsafe {
                            ffi::lk_shared_gate(
                                x.as_ptr(),
                                gate_ptr,
                                hidden as i32,
                                d_gate.as_mut_ptr(),
                            )
                        },
                        "shared_gate",
                    )?;
                    let g = self.weight(&format!("{}.gate_proj", sh.prefix))?;
                    let u = self.weight(&format!("{}.up_proj", sh.prefix))?;
                    let d = self.weight(&format!("{}.down_proj", sh.prefix))?;
                    let ptr = |w: &Arc<CudaWeight>| -> Result<(*const u8, i32)> {
                        match &**w {
                            CudaWeight::Packed { dtype, data, .. } => {
                                Ok((data.as_ptr() as *const u8, *dtype as i32))
                            }
                            _ => Err(EngineError::Backend(
                                "cuda: shared expert must be packed".into(),
                            )),
                        }
                    };
                    let (gp, _) = ptr(&g)?;
                    let (up, _) = ptr(&u)?;
                    let (dp, dt) = ptr(&d)?;
                    (gp, up, dp, dt, Some(d_gate))
                }
            };
            // the shared expert weight rides as the last selection's weight
            let sgate = gate_buf
                .as_ref()
                .map(|b| b.as_ptr())
                .unwrap_or(std::ptr::null());
            check(
                unsafe {
                    ffi::lk_topk_softmax(
                        r.as_ptr(),
                        n_experts as i32,
                        n_routed as i32,
                        normalize as i32,
                        d_ids.as_mut_ptr() as *mut i32,
                        d_w.as_mut_ptr(),
                        sgate,
                        n_experts as i32,
                    )
                },
                "topk_softmax",
            )?;
            let act = DeviceBuffer::alloc(n_sel * t.ffn)?;
            let out = DeviceBuffer::zeroed(hidden)?;
            check(
                unsafe {
                    ffi::lk_moe_gate_up(
                        x.as_ptr(),
                        t.gate.as_ptr() as *const *const u8,
                        t.up.as_ptr() as *const *const u8,
                        d_ids.as_ptr() as *const i32,
                        act.as_mut_ptr(),
                        t.dtype,
                        t.k as i32,
                        t.ffn as i32,
                        n_sel as i32,
                        n_routed as i32,
                        sg,
                        su,
                        sdtype,
                    )
                },
                "moe_gate_up",
            )?;
            check(
                unsafe {
                    ffi::lk_moe_down(
                        t.down.as_ptr() as *const *const u8,
                        act.as_ptr(),
                        d_w.as_ptr(),
                        d_ids.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        t.dtype,
                        t.ffn as i32,
                        hidden as i32,
                        n_sel as i32,
                        n_routed as i32,
                        sd,
                        sdtype,
                    )
                },
                "moe_down",
            )?;
            return Ok(self.tensor(vec![1, hidden], out));
        }
        // generic path
        let (ids, weights) = self.topk_softmax(router_logits, k, normalize)?;
        let mut out = self.moe(input, prefix, &ids, &weights, profile)?;
        if let Some(sh) = shared {
            let (g, u) = (
                self.linear(input, &format!("{}.gate_proj", sh.prefix), profile)?,
                self.linear(input, &format!("{}.up_proj", sh.prefix), profile)?,
            );
            let act = self.silu_mul(&g, &u)?;
            let down = self.linear(&act, &format!("{}.down_proj", sh.prefix), profile)?;
            let gate = self.linear(input, &sh.gate_prefix, profile)?;
            let sg = self.sigmoid(&gate)?;
            let shared_out = self.mul_rows(&down, &sg)?;
            out = self.add(&out, &shared_out)?;
        }
        Ok(out)
    }
}

impl CudaBackend {
    /// Host sampling after a full logit readback (top-k / top-p rows).
    fn sample_on_host(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let x = self.get_floats(logits)?;
        let cols = logits.shape().get(1).copied().unwrap_or(1);
        let mut tokens = vec![0u32; num_seqs];
        for (r, p) in params.iter().enumerate().take(num_seqs) {
            let mut rng = backend_cpu::SmallRng::new(
                p.seed
                    .unwrap_or_else(|| self.rng.lock().expect("rng").next_u64()),
            );
            tokens[r] = backend_cpu::sampling::sample(&x[r * cols..(r + 1) * cols], p, &mut rng);
        }
        Ok(tokens)
    }
}

impl ComputeBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device_description(&self) -> String {
        self.device_name.clone()
    }

    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()> {
        let (rows, cols) = if weight.shape.len() == 2 {
            (weight.shape[0], weight.shape[1])
        } else {
            (1, weight.shape[0])
        };
        // packed tables go through the q8_0 gather kernel
        let packed_ok = self.options.packed
            // the depthwise conv reads f32 taps
            && !prefix.ends_with("conv1d")
            && matches!(
                weight.dtype,
                QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K
            );
        let host_ok = is_host_weight(prefix, self.options.host_experts)
            && matches!(weight.dtype, QuantType::Q8_0)
            && weight.shape.len() == 2;
        let w = if host_ok {
            CudaWeight::HostQ8 {
                rows,
                cols,
                data: weight.data.clone(),
            }
        } else if packed_ok
            && weight.dtype == QuantType::Q8_0
            && cols % 128 == 0
            && !is_host_weight(prefix, true)
            && !prefix.ends_with("embed_tokens")
            && std::env::var_os("LK_CUDA_REPACK").is_some()
        {
            CudaWeight::PackedQ8R {
                rows,
                cols,
                data: DeviceBuffer::from_bytes(&repack_q8_0(&weight.data, rows, cols)?)?,
            }
        } else if packed_ok {
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: DeviceBuffer::from_bytes(&weight.data)?,
            }
        } else {
            if std::env::var_os("LK_CUDA_TRACE").is_some() {
                eprintln!("f32 weight {prefix} {:?} {:?}", weight.shape, weight.dtype);
            }
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::F32 {
                rows,
                cols,
                data: DeviceBuffer::from_slice(&f)?,
            }
        };
        if std::env::var_os("LK_CUDA_TRACE").is_some() {
            let (free, total) = self.memory_info().unwrap_or((0, 0));
            eprintln!("load {prefix}: device uses {} MB", (total - free) / 1048576);
            let mb = |b: usize| b as f64 / 1048576.0;
            let kind = match &w {
                CudaWeight::PackedQ8R { rows, cols, .. } => {
                    format!("packed Q8_0R {:.0} MB", mb(rows * cols))
                }
                CudaWeight::F32 { rows, cols, .. } => format!("f32 {:.0} MB", mb(rows * cols * 4)),
                CudaWeight::Packed {
                    rows, cols, dtype, ..
                } => {
                    format!(
                        "packed {dtype:?} {:.0} MB",
                        mb(rows * cols * dtype.bytes_per_block().unwrap_or(0) / dtype.block_size())
                    )
                }
                CudaWeight::HostQ8 { rows, cols, .. } => {
                    format!("HOST {:.0} MB", mb(rows * cols * 34 / 32))
                }
            };
            if kind.contains("MB") && !kind.starts_with("f32 0 MB") {
                eprintln!("load {prefix}: {kind}");
            }
        }
        self.weights
            .write()
            .expect("weights")
            .insert(prefix.to_string(), Arc::new(w));
        Ok(())
    }

    fn has_weight(&self, prefix: &str) -> bool {
        self.weights.read().expect("weights").contains_key(prefix)
    }

    /// One device allocation per expert tensor: 256 separate uploads of
    /// ~600 KB each lose far more to allocation granularity than they weigh.
    fn load_expert_group(
        &self,
        prefix: &str,
        proj: &'static str,
        weight: &WeightData,
    ) -> Result<bool> {
        if self.options.host_experts
            || weight.shape.len() != 3
            || !matches!(
                weight.dtype,
                QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K
            )
        {
            return Ok(false);
        }
        let (n_e, ffn, hidden) = (weight.shape[0], weight.shape[1], weight.shape[2]);
        let base = Arc::new(DeviceBuffer::from_bytes(&weight.data)?);
        let row_bytes = weight.data.len() / (n_e * ffn);
        let mut map = self.weights.write().expect("weights");
        for e in 0..n_e {
            let off = e * ffn * row_bytes;
            let view = base.view(off, (ffn * row_bytes).div_ceil(4));
            map.insert(
                format!("{prefix}.{e}.{proj}"),
                Arc::new(CudaWeight::Packed {
                    dtype: weight.dtype,
                    rows: ffn,
                    cols: hidden,
                    data: view,
                }),
            );
        }
        // the views keep the base alive; drop our handle so it frees with them
        Ok(true)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .map(|w| vec![w.rows(), w.cols()])
    }

    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let hidden = w.cols();
        let ids_int = self.host_input_u32(input_ids)?;
        // tables gathered on the host (the PLE n-gram table, other packed
        // tables): the rows are a graph site too, so refresh them before any
        // replay short-circuit
        let host_rows: Option<Vec<f32>> = match &*w {
            CudaWeight::HostQ8 { data, .. } => Some(gather_rows_host(
                data,
                QuantType::Q8_0,
                input_ids,
                hidden,
                prefix,
            )?),
            CudaWeight::Packed { dtype, data, .. } if *dtype != QuantType::Q8_0 => {
                let bytes = data.to_vec_bytes()?;
                Some(gather_rows_host(&bytes, *dtype, input_ids, hidden, prefix)?)
            }
            _ => None,
        };
        let staged = match host_rows {
            Some(rows) => Some((
                self.graph.host_input(
                    unsafe {
                        std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
                    },
                    rows.len(),
                )?,
                rows.len(),
            )),
            None => None,
        };
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
        match (&*w, staged) {
            (CudaWeight::F32 { data, .. }, _) => {
                check(
                    unsafe {
                        ffi::lk_embedding(
                            data.as_ptr(),
                            ids_int.as_ptr() as *const i32,
                            out.as_mut_ptr(),
                            input_ids.len() as i32,
                            hidden as i32,
                        )
                    },
                    "embedding",
                )?;
            }
            (
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    data,
                    ..
                },
                _,
            ) => {
                check(
                    unsafe {
                        ffi::lk_gather_q8_0(
                            data.as_ptr() as *const u8,
                            ids_int.as_ptr() as *const i32,
                            out.as_mut_ptr(),
                            input_ids.len() as i32,
                            hidden as i32,
                        )
                    },
                    "embedding q8_0",
                )?;
            }
            (_, Some((staged, len))) => {
                check(
                    unsafe { ffi::lk_copy_f32(staged.as_ptr(), out.as_mut_ptr(), len) },
                    "embedding rows",
                )?;
            }
            _ => unreachable!("host rows staged for every other table kind"),
        }
        Ok(self.tensor(vec![input_ids.len(), hidden], out))
    }

    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(weight_prefix)?;
        let (m, k) = input.try_dims2(weight_prefix)?;
        if w.cols() != k {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![k],
                got: vec![w.cols()],
            });
        }
        let x = self.buf(input)?;
        // a host-resident expert is uploaded for this call only (streamed)
        let uploaded;
        let w: Arc<CudaWeight> = match &*w {
            CudaWeight::HostQ8 { rows, cols, data } => {
                uploaded = Arc::new(CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    rows: *rows,
                    cols: *cols,
                    data: DeviceBuffer::from_bytes(data)?,
                });
                uploaded.clone()
            }
            _ => w,
        };
        self.matmul(x, m, k, &w, w.rows(), profile)
    }

    fn hc_mix(
        &self,
        res: &TensorHandle,
        norm: &str,
        down_inject: &str,
        up: &str,
        groups: usize,
        eps: f32,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        if let Some(t) = self.replaying() {
            let inject = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hc_mix replay".into()))?;
            return Ok(Some((t, inject)));
        }
        let (m, k) = res.try_dims2("hc_mix")?;
        let (gamma, w, wup) = (
            self.weight(norm)?,
            self.weight(down_inject)?,
            self.weight(up)?,
        );
        let fused = m == 1
            && matches!(&*gamma, CudaWeight::F32 { .. })
            && matches!(
                &*w,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
            && matches!(
                &*wup,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
            && w.cols() == k
            && k % 128 == 0
            && wup.rows() == k;
        if !fused {
            return Ok(None);
        }
        let n = k / groups.max(1);
        let n_lo = w.rows() - groups;
        let (dp, wp, upp) = match (&*w, &*wup) {
            (CudaWeight::Packed { data: d, .. }, CudaWeight::Packed { data: u, .. }) => {
                (d.as_ptr(), d.as_ptr() as *const u8, u.as_ptr() as *const u8)
            }
            _ => unreachable!(),
        };
        let _ = dp;
        let (gp, rp) = match (&*gamma, self.buf(res)?) {
            (CudaWeight::F32 { data, .. }, r) => (data.as_ptr(), r.as_ptr()),
            _ => unreachable!(),
        };
        let xn = DeviceBuffer::alloc(k)?;
        let lo = DeviceBuffer::alloc(n_lo)?;
        let inject = DeviceBuffer::alloc(groups.max(1))?;
        let inv_hc = 1.0 / groups as f32;
        check(
            unsafe {
                ffi::lk_hc_down(
                    rp,
                    gp,
                    wp,
                    xn.as_mut_ptr(),
                    lo.as_mut_ptr(),
                    inject.as_mut_ptr(),
                    n as i32,
                    groups as i32,
                    n_lo as i32,
                    groups as i32,
                    eps,
                    inv_hc,
                )
            },
            "hc_down",
        )?;
        let gate = DeviceBuffer::alloc(k)?;
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_m1(
                    lo.as_ptr(),
                    upp,
                    gate.as_mut_ptr(),
                    wup.cols() as i32,
                    k as i32,
                )
            },
            "hc_up",
        )?;
        let mixed = DeviceBuffer::alloc(n)?;
        check(
            unsafe {
                ffi::lk_sigmoid_mul_mean(
                    xn.as_ptr(),
                    gate.as_ptr(),
                    mixed.as_mut_ptr(),
                    groups as i32,
                    n as i32,
                )
            },
            "hc_mean",
        )?;
        Ok(Some((
            self.tensor(vec![1, n], mixed),
            self.tensor(vec![1, groups], inject),
        )))
    }

    fn linears(
        &self,
        input: &TensorHandle,
        prefixes: &[&str],
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<TensorHandle>> {
        let replaying = self.graph.mode() == graph::Mode::Replaying;
        if std::env::var_os("LK_CUDA_NO_MULTI").is_some() {
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        let (m, k) = input.try_dims2("linears")?;
        let weights: Vec<Arc<CudaWeight>> = prefixes
            .iter()
            .map(|p| self.weight(p))
            .collect::<Result<_>>()?;
        let packed = weights.iter().all(|w| {
            matches!(
                &**w,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
        }) && m == 1;
        if !packed || prefixes.len() < 2 {
            if replaying {
                return (0..prefixes.len())
                    .map(|_| {
                        self.replaying()
                            .ok_or_else(|| EngineError::Backend("linears replay".into()))
                    })
                    .collect();
            }
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        let x = self.buf(input)?;
        // on replay the recorded outputs keep their buffers: refresh the
        // pointer tables with those buffers, not with new allocations
        let outs: Vec<Option<DeviceBuffer>> = if replaying {
            (0..prefixes.len()).map(|_| None).collect()
        } else {
            weights
                .iter()
                .map(|w| DeviceBuffer::alloc(w.rows()).map(Some))
                .collect::<Result<_>>()?
        };
        let ns: Vec<i32> = weights.iter().map(|w| w.rows() as i32).collect();
        // block count per matrix with the kernel's rows-per-warp rule
        let acc: i32 = ns
            .iter()
            .map(|&n| {
                let rpw = if n <= 2048 { 1 } else { 4 };
                (n + 8 * rpw - 1) / (8 * rpw)
            })
            .sum();
        let wp: Vec<*const u8> = weights
            .iter()
            .map(|w| match &**w {
                CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                _ => unreachable!(),
            })
            .collect();
        let op: Vec<*mut f32> = match self.graph.peek_outputs(prefixes.len()) {
            Some(rec) if replaying => rec.iter().map(Self::handle_ptr).collect(),
            _ => outs
                .iter()
                .map(|o| o.as_ref().unwrap().as_mut_ptr())
                .collect(),
        };
        let arg = |i: usize| -> (*const u8, *mut f32, i32) { (wp[i], op[i], ns[i]) };
        let (w0, o0, n0) = arg(0);
        let (w1, o1, n1) = arg(1);
        let (w2, o2, n2) = arg(2);
        let (w3, o3, n3) = arg(3);
        if replaying {
            let mut outs = Vec::with_capacity(prefixes.len());
            for _ in 0..prefixes.len() {
                outs.push(
                    self.replaying()
                        .ok_or_else(|| EngineError::Backend("linears replay".into()))?,
                );
            }
            return Ok(outs);
        }
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_multi(
                    x.as_ptr(),
                    w0,
                    w1,
                    w2,
                    w3,
                    o0,
                    o1,
                    o2,
                    o3,
                    n0,
                    n1,
                    n2,
                    n3,
                    ns.len() as i32,
                    k as i32,
                    acc,
                )
            },
            "gemv_multi",
        )?;
        let handles: Vec<TensorHandle> = outs
            .into_iter()
            .map(|o| self.tensor(vec![1, o.as_ref().unwrap().len], o.unwrap()))
            .collect();
        Ok(handles)
    }

    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let prefix = if self.has_weight("lm_head") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        self.linear(hidden, prefix, profile)
    }

    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: norm must be f32"
            )));
        };
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        let x = self.buf(input)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe {
                ffi::lk_rmsnorm(
                    x.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    eps,
                )
            },
            "rmsnorm",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            // the recorded output is the per-head [rows * heads, head_dim] view
            let (rows, cols) = input.try_dims2(weight_prefix)?;
            return Ok(TensorHandle::new(vec![rows, cols], t.payload_arc()));
        }
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} % {head_dim}"
            )));
        }
        // view as [rows * n_heads, head_dim], then restore the logical shape
        let flat =
            TensorHandle::matrix(rows * (cols / head_dim), head_dim, Arc::new(Arc::clone(x)));
        let normed = self.rmsnorm(&flat, weight_prefix, eps)?;
        Ok(TensorHandle::new(vec![rows, cols], normed.payload_arc()))
    }

    fn rope(
        &self,
        input: &TensorHandle,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<TensorHandle> {
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2("rope")?;
        if positions.len() != rows || cols % head_dim != 0 {
            return Err(EngineError::TensorShape("rope: shape mismatch".into()));
        }
        if rope_type == RopeType::None {
            return Ok(input.clone());
        }
        // out-of-place: copy then rotate
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe { ffi::lk_copy_f32(x.as_ptr(), out.as_mut_ptr(), rows * cols) },
            "copy",
        )?;
        let pos = self.host_input_u32(positions)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let rt = if rope_type == RopeType::NeoX { 0 } else { 1 };
        check(
            unsafe {
                ffi::lk_rope(
                    out.as_mut_ptr(),
                    pos.as_ptr() as *const i32,
                    rows as i32,
                    (cols / head_dim) as i32,
                    head_dim as i32,
                    theta,
                    rt,
                    rot_dim as i32,
                )
            },
            "rope",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (x, y) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(x.len)?;
        check(
            unsafe { ffi::lk_add(x.as_ptr(), y.as_ptr(), out.as_mut_ptr(), x.len as i32) },
            "add",
        )?;
        Ok(self.tensor(a.shape().to_vec(), out))
    }

    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (_, cols) = input.try_dims2("gather_rows")?;
        let idx = self.host_input_u32(rows)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let out = DeviceBuffer::alloc(rows.len() * cols)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    x.as_ptr(),
                    idx.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    rows.len() as i32,
                    cols as i32,
                )
            },
            "gather_rows",
        )?;
        Ok(self.tensor(vec![rows.len(), cols], out))
    }

    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_silu(xb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "silu",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, yb) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_mul(xb.as_ptr(), yb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "mul",
        )?;
        Ok(self.tensor(a.shape().to_vec(), out))
    }

    fn reshape(&self, x: &TensorHandle, rows: usize, cols: usize) -> Result<TensorHandle> {
        Ok(TensorHandle::new(vec![rows, cols], x.payload_arc()))
    }

    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        if let Some(t) = self.replaying() {
            let u = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("split_cols replay".into()))?;
            return Ok((t, u));
        }
        let xb = self.buf(x)?;
        let (rows, cols) = x.try_dims2("split_cols")?;
        let l = DeviceBuffer::alloc(rows * a)?;
        let r = DeviceBuffer::alloc(rows * (cols - a))?;
        check(
            unsafe {
                ffi::lk_split_cols(
                    xb.as_ptr(),
                    l.as_mut_ptr(),
                    r.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    a as i32,
                )
            },
            "split_cols",
        )?;
        Ok((
            self.tensor(vec![rows, a], l),
            self.tensor(vec![rows, cols - a], r),
        ))
    }

    fn repeat_groups(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let (rows, n) = x.try_dims2("repeat_groups")?;
        let out = DeviceBuffer::alloc(rows * groups * n)?;
        check(
            unsafe {
                ffi::lk_repeat_groups(
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "repeat_groups",
        )?;
        Ok(self.tensor(vec![rows, groups * n], out))
    }

    fn l2norm_groups(&self, x: &TensorHandle, groups: usize, eps: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let xb = self.buf(x)?;
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_l2norm_groups(xb.as_ptr(), out.as_mut_ptr(), rows as i32, n as i32, eps)
            },
            "l2norm_groups",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let (xb, sb) = (self.buf(x)?, self.buf(s)?);
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_mul_group_scale(
                    xb.as_ptr(),
                    sb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    n as i32,
                )
            },
            "mul_group_scale",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let rows = a.shape().first().copied().unwrap_or(1) * groups.max(1);
        let (ab, bb) = (self.buf(a)?, self.buf(b)?);
        let n = ab.len / rows.max(1);
        let out = DeviceBuffer::alloc(rows)?;
        check(
            unsafe {
                ffi::lk_ple_gate(
                    ab.as_ptr(),
                    bb.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    n as i32,
                )
            },
            "ple_gate",
        )?;
        Ok(self.tensor(vec![rows / groups.max(1), groups], out))
    }
    fn rmsnorm_groups(
        &self,
        x: &TensorHandle,
        gamma_prefix: &str,
        groups: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let w = self.weight(gamma_prefix)?;
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{gamma_prefix}: norm must be f32"
            )));
        };
        let xb = self.buf(x)?;
        let rows = x.shape().first().copied().unwrap_or(1) * groups.max(1);
        let n = xb.len / rows.max(1);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_rmsnorm_groups(
                    xb.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    groups as i32,
                    n as i32,
                    eps,
                )
            },
            "rmsnorm_groups",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn group_mean(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = x.shape().first().copied().unwrap_or(1);
        let xb = self.buf(x)?;
        let n = xb.len / (t * groups.max(1)).max(1);
        let out = DeviceBuffer::alloc(t * n)?;
        check(
            unsafe {
                ffi::lk_group_mean(
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "group_mean",
        )?;
        Ok(self.tensor(vec![t, n], out))
    }
    fn add_grouped_scale(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        w: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = block.shape().first().copied().unwrap_or(1);
        let (rb, bb, wb) = (self.buf(res)?, self.buf(block)?, self.buf(w)?);
        let n = bb.len / t.max(1);
        let out = DeviceBuffer::alloc(rb.len)?;
        check(
            unsafe {
                ffi::lk_add_grouped_scale(
                    rb.as_ptr(),
                    bb.as_ptr(),
                    wb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "add_grouped_scale",
        )?;
        Ok(self.tensor(res.shape().to_vec(), out))
    }
    fn allocate_recurrent_state(
        &self,
        _layer_prefix: &str,
        _c: usize,
        _h: usize,
        _heads: usize,
        _d: usize,
    ) -> Result<()> {
        // state buffers are created per request on first use
        Ok(())
    }
    fn reset_recurrent_state(&self, request_id: u64) {
        self.recurrent
            .lock()
            .expect("recurrent")
            .retain(|(_, id), _| *id != request_id);
    }
    fn depthwise_conv1d(
        &self,
        layer_prefix: &str,
        x: &TensorHandle,
        weight_prefix: &str,
        dilation: usize,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let (rows, c) = x.try_dims2("conv1d")?;
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: wd, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: conv must be f32"
            )));
        };
        let taps = wd.len / c;
        let hist_rows = (taps - 1) * dilation;
        let out = DeviceBuffer::alloc(rows * c)?;
        let mut rec = self.recurrent.lock().expect("recurrent");
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let key = (layer_prefix.to_string(), id);
            let entry = rec.entry(key).or_default();
            if entry.conv.is_none() {
                entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
            }
            let hist = entry.conv.as_ref().expect("conv");
            let t = end - start;
            check(
                unsafe {
                    ffi::lk_conv1d(
                        xb.as_ptr().add(start * c),
                        hist.as_ptr(),
                        wd.as_ptr(),
                        out.as_mut_ptr().add(start * c),
                        t as i32,
                        hist_rows as i32,
                        c as i32,
                        taps as i32,
                        dilation as i32,
                    )
                },
                "conv1d",
            )?;
            check(
                unsafe {
                    ffi::lk_conv1d_history(
                        xb.as_ptr().add(start * c) as *mut f32,
                        hist.as_mut_ptr(),
                        t as i32,
                        hist_rows as i32,
                        c as i32,
                    )
                },
                "conv1d_history",
            )?;
        }
        Ok(self.tensor(vec![rows, c], out))
    }
    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_scale(xb.as_ptr(), out.as_mut_ptr(), s, xb.len as i32) },
            "scale",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }
    fn gdn_log_decay(
        &self,
        alpha: &TensorHandle,
        dt_bias: &TensorHandle,
        a_log: &TensorHandle,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (ab, db, lb) = (self.buf(alpha)?, self.buf(dt_bias)?, self.buf(a_log)?);
        let h = db.len;
        if h == 0 || lb.len != h || ab.len % h != 0 {
            return Err(EngineError::TensorShape(format!(
                "gdn_log_decay: alpha {} elements, dt_bias {h}, a_log {}",
                ab.len, lb.len
            )));
        }
        let out = DeviceBuffer::alloc(ab.len)?;
        check(
            unsafe {
                ffi::lk_gdn_decay(
                    ab.as_ptr(),
                    db.as_ptr(),
                    lb.as_ptr(),
                    out.as_mut_ptr(),
                    (ab.len / h) as i32,
                    h as i32,
                )
            },
            "gdn_decay",
        )?;
        Ok(self.tensor(alpha.shape().to_vec(), out))
    }
    fn gated_delta_net(
        &self,
        layer_prefix: &str,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        g: &TensorHandle,
        beta: &TensorHandle,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (qb, kb, vb, gb, bb) = (
            self.buf(q)?,
            self.buf(k)?,
            self.buf(v)?,
            self.buf(g)?,
            self.buf(beta)?,
        );
        let rows = q.shape()[0];
        let heads = bb.len / rows.max(1);
        let dv = vb.len / rows.max(1) / heads.max(1);
        let dk = dv; // ssm.state_size is shared by k and v
        let k_heads = (qb.len / rows.max(1)) / dk.max(1);
        let out = DeviceBuffer::alloc(rows * heads * dv)?;
        let mut rec = self.recurrent.lock().expect("recurrent");
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let id = ctx.seq_ids[seq];
            let key = (layer_prefix.to_string(), id);
            let entry = rec.entry(key).or_default();
            if entry.state.is_none() {
                entry.state = Some(DeviceBuffer::zeroed(heads * dv * dk)?);
            }
            let state = entry.state.as_ref().expect("state");
            check(
                unsafe {
                    ffi::lk_gdn(
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        gb.as_ptr(),
                        bb.as_ptr(),
                        state.as_mut_ptr(),
                        out.as_mut_ptr(),
                        start as i32,
                        end as i32,
                        k_heads as i32,
                        heads as i32,
                        dk as i32,
                        dv as i32,
                    )
                },
                "gdn",
            )?;
        }
        Ok(self.tensor(vec![rows, heads * dv], out))
    }
    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (g, u) = (self.buf(gate)?, self.buf(up)?);
        let out = DeviceBuffer::alloc(g.len)?;
        check(
            unsafe { ffi::lk_silu_mul(g.as_ptr(), u.as_ptr(), out.as_mut_ptr(), g.len as i32) },
            "silu_mul",
        )?;
        Ok(self.tensor(gate.shape().to_vec(), out))
    }

    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let b = self.buf(x)?;
        let out = DeviceBuffer::alloc(b.len)?;
        check(
            unsafe { ffi::lk_sigmoid(b.as_ptr(), out.as_mut_ptr(), b.len as i32) },
            "sigmoid",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, sb) = (self.buf(x)?, self.buf(scale)?);
        let (m, n) = x.try_dims2("mul_rows")?;
        let s = if sb.len == m {
            Arc::clone(sb)
        } else {
            return Err(EngineError::TensorShape(format!(
                "mul_rows: scale len {} for {m} rows",
                sb.len
            )));
        };
        let out = DeviceBuffer::alloc(m * n)?;
        check(
            unsafe {
                ffi::lk_mul_rows(
                    xb.as_ptr(),
                    s.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    n as i32,
                )
            },
            "mul_rows",
        )?;
        Ok(self.tensor(vec![m, n], out))
    }

    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb) = (self.buf(q)?, self.buf(k)?, self.buf(v)?);
        let (n_tokens, q_cols) = q.try_dims2("attention q")?;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("attention: no KV cache for {layer_prefix}"))
            })?;
        let (hd, n_kv) = (layer.head_dim, layer.num_kv_heads);
        // The warp-per-(token,head) kernel splits head_dim across 32 lanes; it
        // is only correct for head_dim <= 32. Fail closed rather than silently
        // computing the first 32 dims and leaving the rest garbage (real Qwen4
        // uses head_dim 256). See docs/review for the tiled-kernel follow-up.
        // the warp-per-(token,head) kernel splits head_dim across 32 lanes
        // (head_dim <= 32); wider heads take the tiled block kernel
        let tiled = hd > 32;
        if tiled && (hd % 32 != 0 || hd > 256) {
            return Err(EngineError::Backend(format!(
                "cuda attention: head_dim {hd} needs a multiple of 32 up to 256"
            )));
        }
        let n_heads = q_cols / hd;
        let row_len = n_kv * hd;
        let slots: Vec<i32> = ctx.slot_mapping.to_vec();
        let cu: Vec<i32> = ctx.cu_seqlens_q.to_vec();
        let seq_lens: Vec<i32> = ctx.seq_lens.to_vec();
        let d_slots = self.host_input_i32(&slots)?;
        let d_cu = self.host_input_i32(&cu)?;
        let d_lens = self.host_input_i32(&seq_lens)?;
        // the table grows as a sequence gains blocks: a fixed-capacity site
        // (1024 blocks = 16K tokens) keeps the captured copy valid
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 1024)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        check(
            unsafe {
                ffi::lk_kv_write(
                    kb.as_ptr(),
                    vb.as_ptr(),
                    layer.k.as_mut_ptr(),
                    layer.v.as_mut_ptr(),
                    d_slots.as_ptr() as *const i32,
                    n_tokens as i32,
                    row_len as i32,
                )
            },
            "kv_write",
        )?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        let args = (
            layer.k.as_ptr(),
            layer.v.as_ptr(),
            d_cu.as_ptr() as *const i32,
            d_lens.as_ptr() as *const i32,
            d_tables.as_ptr() as *const i32,
            ctx.max_blocks_per_seq as i32,
            layer.block_size as i32,
            n_heads as i32,
            n_kv as i32,
            hd as i32,
            n_tokens as i32,
            out.as_mut_ptr(),
        );
        check(
            unsafe {
                if tiled {
                    let (kc, vc, cu, lens, tables, mb, bs, nh, nkv, dim, nt, o) = args;
                    ffi::lk_attention_hd(
                        qb.as_ptr(),
                        kc,
                        vc,
                        cu,
                        lens,
                        tables,
                        mb,
                        bs,
                        nh,
                        nkv,
                        dim,
                        nt,
                        o,
                    )
                } else {
                    let (kc, vc, cu, lens, tables, mb, bs, nh, nkv, dim, nt, o) = args;
                    ffi::lk_attention(
                        qb.as_ptr(),
                        kc,
                        vc,
                        cu,
                        lens,
                        tables,
                        mb,
                        bs,
                        nh,
                        nkv,
                        dim,
                        nt,
                        o,
                    )
                }
            },
            "attention",
        )?;
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.graph.mode() == graph::Mode::Replaying {
            // the fused MoE routes on the device; the host copy is unused
            return Ok((vec![], vec![]));
        }
        let _ = router_logits.try_dims2("router")?;
        // wider batches: route through the CPU implementation
        let x = self.get_floats(router_logits)?;
        let (_, e) = router_logits.try_dims2("router")?;
        let cpu = backend_cpu::CpuBackend::default();
        let t = TensorHandle::matrix(x.len() / e, e, Arc::new(x));
        cpu.topk_softmax(&t, k, normalize)
    }

    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (m, hidden) = input.try_dims2("moe")?;
        let kk = topk_ids.len() / m.max(1);
        if m == 1 && experts_packed(self, &format!("{prefix}.0.gate_proj")) {
            return moe_decode(
                self,
                input,
                prefix,
                &topk_ids[..kk],
                &topk_weights[..kk],
                hidden,
            );
        }
        let mut by_expert: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for t in 0..m {
            for j in 0..kk {
                by_expert
                    .entry(topk_ids[t * kk + j] as usize)
                    .or_default()
                    .push((t, topk_weights[t * kk + j]));
            }
        }
        // contributions are accumulated on the device; host-resident experts
        // are uploaded one at a time by `linear`
        let acc = DeviceBuffer::zeroed(m * hidden)?;
        for (e, members) in by_expert {
            if members.is_empty() {
                continue;
            }
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            let xe = self.gather_rows(input, &rows)?;
            let gate = self.linear(&xe, &format!("{prefix}.{e}.gate_proj"), profile)?;
            let up = self.linear(&xe, &format!("{prefix}.{e}.up_proj"), profile)?;
            let act = self.silu_mul(&gate, &up)?;
            let down = self.linear(&act, &format!("{prefix}.{e}.down_proj"), profile)?;
            let scales: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let scale_t = self.tensor(vec![members.len()], DeviceBuffer::from_slice(&scales)?);
            let weighted = self.mul_rows(&down, &scale_t)?;
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let d_t = DeviceBuffer::from_slice_bytemuck(&tidx)?;
            let wb = self.buf(&weighted)?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        wb.as_ptr(),
                        acc.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        members.len() as i32,
                        hidden as i32,
                    )
                },
                "scatter_add",
            )?;
        }
        Ok(self.tensor(vec![m, hidden], acc))
    }

    fn moe_routed(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.fused_moe(input, router_logits, prefix, k, normalize, None, profile)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_with_shared(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared_prefix: &str,
        shared_gate_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let shared = SharedExpert {
            prefix: shared_prefix.to_string(),
            gate_prefix: shared_gate_prefix.to_string(),
        };
        self.fused_moe(
            input,
            router_logits,
            prefix,
            k,
            normalize,
            Some(&shared),
            profile,
        )
    }

    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>> {
        let (rows, cols) = logits.try_dims2("argmax")?;
        let b = self.buf(logits)?;
        let keys = DeviceBuffer::zeroed_u64(rows)?;
        check(
            unsafe {
                ffi::lk_cuda_sample(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    0,
                    1.0,
                    0,
                    keys.as_mut_ptr() as *mut u64,
                )
            },
            "argmax",
        )?;
        Ok(keys
            .to_vec_u64(rows)?
            .iter()
            .map(|k| !(*k as u32))
            .collect())
    }

    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let (rows, cols) = logits.try_dims2("logits")?;
        if rows != num_seqs || params.len() != num_seqs {
            return Err(EngineError::InvalidArgument(format!(
                "sample: {num_seqs} sequences expected, got {rows} rows and {} param sets",
                params.len()
            )));
        }
        // greedy and plain-temperature rows are decided on the device: a 4-byte
        // readback instead of the whole logit row
        let all_greedy = params.iter().all(|p| p.is_greedy());
        let all_plain = params
            .iter()
            .all(|p| p.top_k == 0 && p.top_p >= 1.0 && p.temperature > 0.0);
        if (all_greedy || all_plain) && num_seqs == 1 {
            let b = self.buf(logits)?;
            let keys = DeviceBuffer::zeroed_u64(rows)?;
            let seed = params[0]
                .seed
                .unwrap_or_else(|| self.rng.lock().expect("rng").next_u64());
            check(
                unsafe {
                    ffi::lk_cuda_sample(
                        b.as_ptr(),
                        rows as i32,
                        cols as i32,
                        if all_greedy { 0 } else { 1 },
                        params[0].temperature,
                        seed,
                        keys.as_mut_ptr() as *mut u64,
                    )
                },
                "sample",
            )?;
            let t = !keys.to_vec_u64(rows)?[0] as u32;
            return Ok(vec![t]);
        }
        self.sample_on_host(logits, num_seqs, params)
    }

    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
            {
                return Ok(());
            }
        }
        let n = num_blocks * block_size * num_kv_heads * head_dim;
        let k = DeviceBuffer::alloc(n)?;
        let v = DeviceBuffer::alloc(n)?;
        check(
            unsafe { ffi::lk_cuda_memset(k.as_mut_ptr() as *mut _, 0, n * 4) },
            "memset k",
        )?;
        check(
            unsafe { ffi::lk_cuda_memset(v.as_mut_ptr() as *mut _, 0, n * 4) },
            "memset v",
        )?;
        kv.insert(
            layer_prefix.to_string(),
            Arc::new(CudaKvLayer {
                block_size,
                num_blocks,
                num_kv_heads,
                head_dim,
                k,
                v,
            }),
        );
        Ok(())
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        self.kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .map(|l| l.num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
        let src =
            DeviceBuffer::from_slice(&src_blocks.iter().map(|&b| b as f32).collect::<Vec<_>>())?;
        let mut s = vec![0u8; src_blocks.len() * 4];
        for (i, &b) in src_blocks.iter().enumerate() {
            s[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let mut d = vec![0u8; dst_blocks.len() * 4];
        for (i, &b) in dst_blocks.iter().enumerate() {
            d[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let ds = DeviceBuffer::from_bytes(&s)?;
        let dd = DeviceBuffer::from_bytes(&d)?;
        drop(src);
        let kv = self.kv.read().expect("kv");
        for l in kv.values() {
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        l.k.as_mut_ptr(),
                        l.v.as_mut_ptr(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        l.block_size as i32,
                        (l.num_kv_heads * l.head_dim) as i32,
                    )
                },
                "kv_copy",
            )?;
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        let b = self.buf(t)?;
        check(unsafe { ffi::lk_cuda_synchronize() }, "sync")?;
        b.to_vec(b.len)
    }

    fn synchronize(&self) {
        unsafe { ffi::lk_cuda_synchronize() };
    }
    fn begin_step(&self, request_id: u64, input_ids: &[u32]) {
        // only single-token decode steps have a fixed kernel sequence
        let ok = input_ids.len() == 1
            && !self.options.disable_graphs
            && (self.options.host_experts
                || experts_packed(self, "model.layers.0.mlp.experts.0.gate_proj")
                || !self.has_weight("model.layers.0.mlp.experts.0.gate_proj"));
        if let Err(e) = self.graph.step_begin(request_id, !ok) {
            eprintln!("cuda graph: {e}");
        }
    }
    fn end_step(&self) -> Result<()> {
        self.graph.step_end()
    }
}

// Re-exported so `verify` can build the backend through the feature flag.
pub fn device_buffer_len(t: &TensorHandle) -> Option<usize> {
    t.payload::<Arc<DeviceBuffer>>().map(|b| b.len)
}

#[cfg(all(test, cuda_kernels))]
mod tests {
    use super::*;
    use engine_core::{ForwardContext, KernelDispatchProfile};

    fn rng_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// The context, stream and device are process-wide: unit tests run
    /// one at a time (the engine itself is single-threaded).
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn backend() -> (CudaBackend, std::sync::MutexGuard<'static, ()>) {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        (CudaBackend::new(CudaOptions::default()).unwrap(), guard)
    }

    /// Upload host values as a CUDA tensor.
    fn up(_b: &CudaBackend, v: Vec<f32>, shape: Vec<usize>) -> TensorHandle {
        let buf = DeviceBuffer::from_slice(&v).unwrap();
        TensorHandle::new(shape, Arc::new(Arc::new(buf)))
    }

    fn f32_bytes(v: &[f32]) -> bytes::Bytes {
        bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    #[test]
    fn elementwise_and_norm_kernels_match_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (m, k) = (5usize, 64usize);
        let x = rng_vec(m * k, 1);
        let w: Vec<f32> = rng_vec(k, 2).iter().map(|v| 1.0 + v * 0.1).collect();
        let wd = WeightData::new(vec![k], QuantType::F32, f32_bytes(&w)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        let (tx, tx_cpu) = (
            up(&b, x.clone(), vec![m, k]),
            TensorHandle::new(vec![m, k], Arc::new(x.clone())),
        );
        let got = b.get_floats(&b.rmsnorm(&tx, "w", 1e-5).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.rmsnorm(&tx_cpu, "w", 1e-5).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-5,
            "rmsnorm {}",
            maxdiff(&got, &exp)
        );

        let g = rng_vec(m * k, 3);
        let (tg, tg_cpu) = (
            up(&b, g.clone(), vec![m, k]),
            TensorHandle::new(vec![m, k], Arc::new(g)),
        );
        let got = b.get_floats(&b.silu_mul(&tx, &tg).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.silu_mul(&tx_cpu, &tg_cpu).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-6,
            "silu_mul {}",
            maxdiff(&got, &exp)
        );
        let got = b.get_floats(&b.add(&tx, &tg).unwrap()).unwrap();
        let exp = cpu.get_floats(&cpu.add(&tx_cpu, &tg_cpu).unwrap()).unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "add");
        for (rt, name) in [(RopeType::NeoX, "neox"), (RopeType::Norm, "norm")] {
            let pos = vec![0u32, 1, 2, 7, 9];
            let got = b
                .get_floats(&b.rope(&tx, &pos, 10000.0, rt, 16, 16).unwrap())
                .unwrap();
            let exp = cpu
                .get_floats(&cpu.rope(&tx_cpu, &pos, 10000.0, rt, 16, 16).unwrap())
                .unwrap();
            assert!(
                maxdiff(&got, &exp) < 1e-5,
                "rope {name} {}",
                maxdiff(&got, &exp)
            );
        }
        // per-head norm (its own 16-wide weight)
        let w16: Vec<f32> = (0..16).map(|i| 1.0 + 0.01 * i as f32).collect();
        let wd16 = WeightData::new(vec![16], QuantType::F32, f32_bytes(&w16)).unwrap();
        b.load_weight("w16", wd16.clone()).unwrap();
        cpu.load_weight("w16", wd16).unwrap();
        let got = b
            .get_floats(&b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.rmsnorm_per_head(&tx_cpu, "w16", 1e-5, 16).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-5,
            "rmsnorm_per_head {}",
            maxdiff(&got, &exp)
        );
        assert_eq!(
            b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap().shape(),
            &[5, 64]
        );
        let emb = rng_vec(4 * k, 11);
        let wed = WeightData::new(vec![4, k], QuantType::F32, f32_bytes(&emb)).unwrap();
        b.load_weight("emb", wed.clone()).unwrap();
        cpu.load_weight("emb", wed).unwrap();
        let got = b.get_floats(&b.embedding(&[1, 3], "emb").unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.embedding(&[1, 3], "emb").unwrap())
            .unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "embedding");
        let got = b.get_floats(&b.gather_rows(&tx, &[3, 0]).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.gather_rows(&tx_cpu, &[3, 0]).unwrap())
            .unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "gather_rows");
    }

    #[test]
    fn matmul_kernels_match_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (256usize, 512usize);
        let w = rng_vec(n * k, 4);
        let wd = WeightData::new(vec![n, k], QuantType::F32, f32_bytes(&w)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        for m in [1usize, 3, 4, 8, 33] {
            let x = rng_vec(m * k, 5);
            let t = up(&b, x.clone(), vec![m, k]);
            let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
            let got = b
                .get_floats(
                    &b.linear(&t, "w", KernelDispatchProfile::HighThroughputBatched)
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.linear(&t_cpu, "w", KernelDispatchProfile::HighThroughputBatched)
                        .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            assert!(d < 1e-3, "gemm m={m}: {d}");
        }
    }

    #[test]
    fn packed_gemv_matches_dequant() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (512usize, 300usize);
        let f = rng_vec(n * k, 6);
        for (qt, q) in [
            (
                QuantType::Q8_0,
                gguf::dequant::quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
            ),
            (QuantType::Q4_0, gguf::dequant::quantize_row_q4_0),
        ] {
            let mut packed = Vec::new();
            q(&f, &mut packed);
            let wd = WeightData::new(vec![n, k], qt, bytes::Bytes::from(packed)).unwrap();
            b.load_weight("w", wd.clone()).unwrap();
            cpu.load_weight("w", wd).unwrap();
            let x = rng_vec(k, 7);
            let t = up(&b, x.clone(), vec![1, k]);
            let t_cpu = TensorHandle::matrix(1, k, Arc::new(x));
            let got = b
                .get_floats(
                    &b.linear(&t, "w", KernelDispatchProfile::LowLatencySingle)
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.linear(&t_cpu, "w", KernelDispatchProfile::LowLatencySingle)
                        .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            assert!(d < 1e-3, "{qt}: {d}");
        }
    }

    #[test]
    fn q4k_paths_match_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (512usize, 64usize);
        // deterministic pseudo-random Q4_K blocks with finite scales
        let mut src = vec![0u8; n * (k / 256) * 144];
        let mut s = 7u64;
        for blk in src.chunks_mut(144) {
            for x in blk.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *x = (s >> 33) as u8;
            }
            blk[0] = 0x00;
            blk[1] = 0x3c;
            blk[2] = 0x00;
            blk[3] = 0x38;
        }
        let wd = WeightData::new(vec![n, k], QuantType::Q4K, bytes::Bytes::from(src)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        for m in [1usize, 3, 8] {
            let x = rng_vec(m * k, 7 + m as u64);
            let t = up(&b, x.clone(), vec![m, k]);
            let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
            let prof = if m <= 4 {
                KernelDispatchProfile::LowLatencySingle
            } else {
                KernelDispatchProfile::HighThroughputBatched
            };
            let got = b.get_floats(&b.linear(&t, "w", prof).unwrap()).unwrap();
            let exp = cpu
                .get_floats(&cpu.linear(&t_cpu, "w", prof).unwrap())
                .unwrap();
            // different accumulation order (tile GEMM vs AVX2 FMA): compare relatively
            let d = maxdiff(&got, &exp);
            let scale = exp.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
            assert!(d < 1e-4 * scale, "q4_k m={m}: {d} (scale {scale})");
        }
    }

    /// Every Qwen4 grouped/recurrent op against the CPU backend on random
    /// data, with two sequences and chunked calls so the per-request state
    /// (conv history, DeltaNet state) carries over exactly as on the CPU.
    #[test]
    fn qwen4_ops_match_cpu() {
        use engine_core::WeightData;
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (t, groups, n) = (5usize, 4usize, 32usize);
        let rows = t * groups;
        let x = rng_vec(rows * n, 3);
        let y = rng_vec(rows * n, 4);
        let gamma = rng_vec(groups * n, 5);
        let w = rng_vec(rows, 6);
        let blk = rng_vec(t * n, 7);
        for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            be.load_weight(
                "g",
                WeightData::new(
                    vec![groups * n],
                    QuantType::F32,
                    bytes::Bytes::copy_from_slice(bytemuck_ref(&gamma)),
                )
                .unwrap(),
            )
            .unwrap();
        }
        let tx = up(&b, x.clone(), vec![t, groups * n]);
        let ty = up(&b, y.clone(), vec![t, groups * n]);
        let tx_c = TensorHandle::matrix(t, groups * n, Arc::new(x));
        let ty_c = TensorHandle::matrix(t, groups * n, Arc::new(y));
        macro_rules! cmp {
            ($name:literal, $gpu:expr, $cpu:expr) => {{
                let got = b.get_floats(&$gpu).unwrap();
                let exp = cpu.get_floats(&$cpu).unwrap();
                let d = maxdiff(&got, &exp);
                assert!(d < 1e-4, "{}: {d}", $name);
            }};
        }
        cmp!(
            "rmsnorm_groups",
            b.rmsnorm_groups(&tx, "g", groups, 1e-6).unwrap(),
            cpu.rmsnorm_groups(&tx_c, "g", groups, 1e-6).unwrap()
        );
        cmp!(
            "l2norm_groups",
            b.l2norm_groups(&tx, groups, 1e-6).unwrap(),
            cpu.l2norm_groups(&tx_c, groups, 1e-6).unwrap()
        );
        let tw = up(&b, w.clone(), vec![t, groups]);
        let tw_c = TensorHandle::matrix(t, groups, Arc::new(w));
        cmp!(
            "mul_group_scale",
            b.mul_group_scale(&tx, &tw, groups).unwrap(),
            cpu.mul_group_scale(&tx_c, &tw_c, groups).unwrap()
        );
        cmp!(
            "ple_gate",
            b.ple_gate(&tx, &ty, groups).unwrap(),
            cpu.ple_gate(&tx_c, &ty_c, groups).unwrap()
        );
        cmp!(
            "group_mean",
            b.group_mean(&tx, groups).unwrap(),
            cpu.group_mean(&tx_c, groups).unwrap()
        );
        let tb = up(&b, blk.clone(), vec![t, n]);
        let tb_c = TensorHandle::matrix(t, n, Arc::new(blk));
        cmp!(
            "add_grouped_scale",
            b.add_grouped_scale(&tx, &tb, &tw, groups).unwrap(),
            cpu.add_grouped_scale(&tx_c, &tb_c, &tw_c, groups).unwrap()
        );

        // depthwise conv (taps 4, dilation 3 -> 9 history rows), two chunks
        let (c, taps, dil) = (48usize, 4usize, 3usize);
        let cw: Vec<f32> = rng_vec(c * taps, 11);
        for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            be.load_weight(
                "cw",
                WeightData::new(
                    vec![c, taps],
                    QuantType::F32,
                    bytes::Bytes::copy_from_slice(bytemuck_ref(&cw)),
                )
                .unwrap(),
            )
            .unwrap();
        }
        let (cu1, lens1, slots1) = ([0i32, 3, 5], [3i32, 2], [0i32, 1, 2, 0, 1]);
        let (cu2, lens2, slots2) = ([0i32, 2, 4], [5i32, 4], [3i32, 4, 2, 3]);
        let tables = [0i32; 16];
        macro_rules! ctx {
            ($cu:expr, $lens:expr, $slots:expr, $be:expr, $ids:expr) => {
                ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: $cu,
                    slot_mapping: $slots,
                    seq_lens: $lens,
                    block_tables: &tables,
                    max_blocks_per_seq: 8,
                    max_seq_len: 6,
                    backend: $be,
                    seq_ids: $ids,
                    history: &[],
                }
            };
        }
        for (step, (xd, cu, lens, slots)) in [
            (
                rng_vec(5 * c, 12),
                cu1.as_slice(),
                lens1.as_slice(),
                slots1.as_slice(),
            ),
            (
                rng_vec(4 * c, 13),
                cu2.as_slice(),
                lens2.as_slice(),
                slots2.as_slice(),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let (tx, tx_c) = (
                up(&b, xd.clone(), vec![xd.len() / c, c]),
                TensorHandle::matrix(xd.len() / c, c, Arc::new(xd)),
            );
            let got = b
                .depthwise_conv1d("cv", &tx, "cw", dil, &ctx!(cu, lens, slots, &b, &[7, 9]))
                .unwrap();
            let exp = cpu
                .depthwise_conv1d(
                    "cv",
                    &tx_c,
                    "cw",
                    dil,
                    &ctx!(cu, lens, slots, &cpu, &[7, 9]),
                )
                .unwrap();
            cmp!("conv1d", got, exp);
            let _ = step;
        }
        // gated DeltaNet: Hk 2, Hv 4, dk = dv 32, two chunks (state carries over)
        let (hk, hv, d) = (2usize, 4usize, 32usize);
        for (tt, cu, lens, slots) in [
            (5usize, cu1.as_slice(), lens1.as_slice(), slots1.as_slice()),
            (4usize, cu2.as_slice(), lens2.as_slice(), slots2.as_slice()),
        ]
        .into_iter()
        {
            let (q, k, v, g, beta) = (
                rng_vec(tt * hk * d, 21),
                rng_vec(tt * hk * d, 22),
                rng_vec(tt * hv * d, 23),
                rng_vec(tt * hv, 24),
                rng_vec(tt * hv, 25),
            );
            let tq = up(&b, q.clone(), vec![tt, hk * d]);
            let tk = up(&b, k.clone(), vec![tt, hk * d]);
            let tv = up(&b, v.clone(), vec![tt, hv * d]);
            let tg = up(&b, g.clone(), vec![tt, hv]);
            let tb_ = up(&b, beta.clone(), vec![tt, hv]);
            let (tq_c, tk_c, tv_c, tg_c, tb_c) = (
                TensorHandle::matrix(tt, hk * d, Arc::new(q)),
                TensorHandle::matrix(tt, hk * d, Arc::new(k)),
                TensorHandle::matrix(tt, hv * d, Arc::new(v)),
                TensorHandle::matrix(tt, hv, Arc::new(g)),
                TensorHandle::matrix(tt, hv, Arc::new(beta)),
            );
            let got = b
                .gated_delta_net(
                    "dn",
                    &tq,
                    &tk,
                    &tv,
                    &tg,
                    &tb_,
                    &ctx!(cu, lens, slots, &b, &[7, 9]),
                )
                .unwrap();
            let exp = cpu
                .gated_delta_net(
                    "dn",
                    &tq_c,
                    &tk_c,
                    &tv_c,
                    &tg_c,
                    &tb_c,
                    &ctx!(cu, lens, slots, &cpu, &[7, 9]),
                )
                .unwrap();
            cmp!("gdn", got, exp);
        }
    }

    /// Prefill of 8 tokens then three single-token decodes, one sequence:
    /// the exact call pattern of the low-latency engine.
    #[test]
    fn conv_and_gdn_prefill_then_decode() {
        use engine_core::WeightData;
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (c, taps) = (384usize, 4usize);
        let cw: Vec<f32> = rng_vec(c * taps, 31);
        for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            be.load_weight(
                "cw",
                WeightData::new(
                    vec![c, taps],
                    QuantType::F32,
                    bytes::Bytes::copy_from_slice(bytemuck_ref(&cw)),
                )
                .unwrap(),
            )
            .unwrap();
        }
        let (hk, hv, d) = (2usize, 4usize, 32usize);
        let mut worst = (0f32, 0f32);
        for (step, tt) in [8usize, 1, 1, 1].into_iter().enumerate() {
            let cu = [0i32, tt as i32];
            let lens = [8i32 + step as i32];
            let slots: Vec<i32> = (0..tt).map(|i| i as i32).collect();
            let tables = [0i32; 8];
            macro_rules! ctx {
                ($be:expr) => {
                    ForwardContext {
                        profile: KernelDispatchProfile::LowLatencySingle,
                        cu_seqlens_q: &cu,
                        slot_mapping: &slots,
                        seq_lens: &lens,
                        block_tables: &tables,
                        max_blocks_per_seq: 8,
                        max_seq_len: 16,
                        backend: $be,
                        seq_ids: &[1],
                        history: &[],
                    }
                };
            }
            let x = rng_vec(tt * c, 40 + step as u64);
            let (tx, tx_c) = (
                up(&b, x.clone(), vec![tt, c]),
                TensorHandle::matrix(tt, c, Arc::new(x)),
            );
            let got = b
                .get_floats(&b.depthwise_conv1d("cv", &tx, "cw", 1, &ctx!(&b)).unwrap())
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.depthwise_conv1d("cv", &tx_c, "cw", 1, &ctx!(&cpu))
                        .unwrap(),
                )
                .unwrap();
            worst.0 = worst.0.max(maxdiff(&got, &exp));
            let (q, k, v, g, beta) = (
                rng_vec(tt * hk * d, 50),
                rng_vec(tt * hk * d, 51),
                rng_vec(tt * hv * d, 52),
                rng_vec(tt * hv, 53),
                rng_vec(tt * hv, 54),
            );
            let (tq, tk, tv, tg, tb_) = (
                up(&b, q.clone(), vec![tt, hk * d]),
                up(&b, k.clone(), vec![tt, hk * d]),
                up(&b, v.clone(), vec![tt, hv * d]),
                up(&b, g.clone(), vec![tt, hv]),
                up(&b, beta.clone(), vec![tt, hv]),
            );
            let (tq_c, tk_c, tv_c, tg_c, tb_c) = (
                TensorHandle::matrix(tt, hk * d, Arc::new(q)),
                TensorHandle::matrix(tt, hk * d, Arc::new(k)),
                TensorHandle::matrix(tt, hv * d, Arc::new(v)),
                TensorHandle::matrix(tt, hv, Arc::new(g)),
                TensorHandle::matrix(tt, hv, Arc::new(beta)),
            );
            let got = b
                .get_floats(
                    &b.gated_delta_net("dn", &tq, &tk, &tv, &tg, &tb_, &ctx!(&b))
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.gated_delta_net("dn", &tq_c, &tk_c, &tv_c, &tg_c, &tb_c, &ctx!(&cpu))
                        .unwrap(),
                )
                .unwrap();
            worst.1 = worst.1.max(maxdiff(&got, &exp));
        }
        assert!(
            worst.0 < 1e-4 && worst.1 < 1e-3,
            "conv {} gdn {}",
            worst.0,
            worst.1
        );
    }

    fn bytemuck_ref(v: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
    }

    /// Tiled attention (head_dim 256, 16 heads over 2 kv heads) against the CPU.
    /// The decode Q8_0 GEMV against the m <= 4 kernel on random data.
    #[test]
    fn gemv_q8_0_m1_matches() {
        let (_b, _guard) = backend();
        for (k, n) in [
            (512usize, 1000usize),
            (2048, 517),
            (2048, 8192),
            (8192, 260),
        ] {
            let nb = k / 32;
            let mut w = vec![0u8; n * nb * 34];
            let mut rng = 12345u64;
            for chunk in w.as_chunks_mut::<34>().0 {
                chunk[0] = 0x00;
                chunk[1] = 0x3c; // scale 1.0
                for v in chunk.iter_mut().skip(2) {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *v = ((rng >> 33) % 255 - 127) as u8;
                }
            }
            let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
            let dw = DeviceBuffer::from_bytes(&w).unwrap();
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let (o0, o1) = (
                DeviceBuffer::alloc(n).unwrap(),
                DeviceBuffer::alloc(n).unwrap(),
            );
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0(
                        dx.as_ptr(),
                        dw.as_ptr() as *const u8,
                        o0.as_mut_ptr(),
                        1,
                        k as i32,
                        n as i32,
                    )
                },
                "old",
            )
            .unwrap();
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(
                        dx.as_ptr(),
                        dw.as_ptr() as *const u8,
                        o1.as_mut_ptr(),
                        k as i32,
                        n as i32,
                    )
                },
                "m1",
            )
            .unwrap();
            let (a, c) = (o0.to_vec(n).unwrap(), o1.to_vec(n).unwrap());
            let d = maxdiff(&a, &c);
            if d >= 1e-3 {
                let bad = (0..n)
                    .filter(|&i| (a[i] - c[i]).abs() > 1e-3)
                    .take(6)
                    .collect::<Vec<_>>();
                let rows: Vec<(usize, f32, f32)> = bad.iter().map(|&i| (i, a[i], c[i])).collect();
                eprintln!("k {k} n {n}: {bad:?} (old, m1): {rows:?}");
            }
            assert!(
                d < 1e-3 * (1.0 + a.iter().fold(0f32, |m, v| m.max(v.abs()))),
                "k {k} n {n}: {d}"
            );
        }
    }

    /// Repacked Q8_0 decode GEMV and its prefill dequant against the reference kernel.
    #[test]
    fn gemv_q8_0r_matches() {
        let (_b, _guard) = backend();
        for (k, n) in [
            (512usize, 1000usize),
            (2048, 517),
            (2048, 8192),
            (8192, 260),
        ] {
            let nb = k / 32;
            let mut w = vec![0u8; n * nb * 34];
            let mut rng = 777u64;
            for chunk in w.as_chunks_mut::<34>().0 {
                chunk[0] = 0x00;
                chunk[1] = 0x3c;
                for v in chunk.iter_mut().skip(2) {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *v = ((rng >> 33) % 255 - 127) as u8;
                }
            }
            let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
            let packed = repack_q8_0(&w, n, k).unwrap();
            let dw0 = DeviceBuffer::from_bytes(&w).unwrap();
            let dw1 = DeviceBuffer::from_bytes(&packed).unwrap();
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let (o0, o1, o2) = (
                DeviceBuffer::alloc(n).unwrap(),
                DeviceBuffer::alloc(n).unwrap(),
                DeviceBuffer::alloc(n).unwrap(),
            );
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0(
                        dx.as_ptr(),
                        dw0.as_ptr() as *const u8,
                        o0.as_mut_ptr(),
                        1,
                        k as i32,
                        n as i32,
                    )
                },
                "old",
            )
            .unwrap();
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0r(
                        dx.as_ptr(),
                        dw1.as_ptr() as *const u8,
                        o1.as_mut_ptr(),
                        k as i32,
                        n as i32,
                    )
                },
                "r",
            )
            .unwrap();
            let scratch = DeviceBuffer::alloc(n * k).unwrap();
            check(
                unsafe {
                    ffi::lk_dequant_rows_q8_0r(
                        dw1.as_ptr() as *const u8,
                        scratch.as_mut_ptr(),
                        n as i32,
                        k as i32,
                    )
                },
                "dq",
            )
            .unwrap();
            check(
                unsafe {
                    ffi::lk_gemm_f32(
                        dx.as_ptr(),
                        scratch.as_ptr(),
                        o2.as_mut_ptr(),
                        1,
                        k as i32,
                        n as i32,
                    )
                },
                "gemm",
            )
            .unwrap();
            let (a, b, c) = (
                o0.to_vec(n).unwrap(),
                o1.to_vec(n).unwrap(),
                o2.to_vec(n).unwrap(),
            );
            let scale = 1.0 + a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (d1, d2) = (maxdiff(&a, &b), maxdiff(&a, &c));
            assert!(
                d1 < 1e-3 * scale && d2 < 1e-3 * scale,
                "k {k} n {n}: gemv {d1} gemm {d2}"
            );
            eprintln!("q8_0r k {k} n {n}: gemv {d1:.2e} gemm {d2:.2e}");
        }
    }

    /// The grouped Q8_0 projection kernel against per-matrix launches.
    #[test]
    fn gemv_q8_0_multi_matches() {
        let (_b, _guard) = backend();
        let k = 2048usize;
        let ns = [4096usize, 4096, 512, 512];
        let mut dw = Vec::new();
        let mut refs = Vec::new();
        let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let mut rng = 999u64;
        for &n in &ns {
            let mut w = vec![0u8; n * (k / 32) * 34];
            for chunk in w.as_chunks_mut::<34>().0 {
                chunk[1] = 0x3c;
                for v in chunk.iter_mut().skip(2) {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    *v = ((rng >> 33) % 255 - 127) as u8;
                }
            }
            let d = DeviceBuffer::from_bytes(&w).unwrap();
            let o = DeviceBuffer::alloc(n).unwrap();
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(
                        dx.as_ptr(),
                        d.as_ptr() as *const u8,
                        o.as_mut_ptr(),
                        k as i32,
                        n as i32,
                    )
                },
                "m1",
            )
            .unwrap();
            refs.push(o.to_vec(n).unwrap());
            dw.push(d);
        }
        let outs: Vec<DeviceBuffer> = ns
            .iter()
            .map(|&n| DeviceBuffer::alloc(n).unwrap())
            .collect();
        let wp: Vec<*const u8> = dw.iter().map(|d| d.as_ptr() as *const u8).collect();
        let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
        let nsv: Vec<i32> = ns.iter().map(|&n| n as i32).collect();
        let blocks: i32 = nsv
            .iter()
            .map(|&n| {
                let rpw = if n <= 2048 { 1 } else { 4 };
                (n + 8 * rpw - 1) / (8 * rpw)
            })
            .sum();
        check(
            unsafe {
                ffi::lk_cuda_gemv_q8_0_multi(
                    dx.as_ptr(),
                    wp[0],
                    wp[1],
                    wp[2],
                    wp[3],
                    op[0],
                    op[1],
                    op[2],
                    op[3],
                    nsv[0],
                    nsv[1],
                    nsv[2],
                    nsv[3],
                    4,
                    k as i32,
                    blocks,
                )
            },
            "multi",
        )
        .unwrap();
        for (i, (o, r)) in outs.iter().zip(&refs).enumerate() {
            let got = o.to_vec(ns[i]).unwrap();
            let d = maxdiff(&got, r);
            assert!(
                d < 1e-3 * (1.0 + r.iter().fold(0f32, |m, v| m.max(v.abs()))),
                "matrix {i}: {d}"
            );
        }
    }

    /// Grouped projection vs separate launches on the DeltaNet shapes.
    #[test]
    fn gemv_q8_0_multi_throughput() {
        let (_b, _guard) = backend();
        let k = 2048usize;
        let ns = [8192usize, 4096, 32, 32];
        let mut dw = Vec::new();
        for &n in &ns {
            dw.push(DeviceBuffer::from_bytes(&vec![7u8; n * (k / 32) * 34]).unwrap());
        }
        let x = vec![0.5f32; k];
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let outs: Vec<DeviceBuffer> = ns
            .iter()
            .map(|&n| DeviceBuffer::alloc(n).unwrap())
            .collect();
        let wp: Vec<*const u8> = dw.iter().map(|d| d.as_ptr() as *const u8).collect();
        let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
        let nsv: Vec<i32> = ns.iter().map(|&n| n as i32).collect();
        let blocks: i32 = nsv
            .iter()
            .map(|&n| {
                let rpw = if n <= 2048 { 1 } else { 4 };
                (n + 8 * rpw - 1) / (8 * rpw)
            })
            .sum();
        let mut a;
        check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
        a = std::time::Instant::now();
        for _ in 0..20 {
            check(
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi(
                        dx.as_ptr(),
                        wp[0],
                        wp[1],
                        wp[2],
                        wp[3],
                        op[0],
                        op[1],
                        op[2],
                        op[3],
                        nsv[0],
                        nsv[1],
                        nsv[2],
                        nsv[3],
                        4,
                        k as i32,
                        blocks,
                    )
                },
                "multi",
            )
            .unwrap();
        }
        check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
        let t_multi = a.elapsed().as_secs_f64() / 20.0;
        a = std::time::Instant::now();
        for _ in 0..20 {
            for (i, &n) in ns.iter().enumerate() {
                check(
                    unsafe {
                        ffi::lk_cuda_gemv_q8_0_m1(dx.as_ptr(), wp[i], op[i], k as i32, n as i32)
                    },
                    "m1",
                )
                .unwrap();
            }
        }
        check(unsafe { ffi::lk_cuda_synchronize() }, "sync").unwrap();
        let t_sep = a.elapsed().as_secs_f64() / 20.0;
        eprintln!(
            "DeltaNet group: multi {:.1} us, 4 separate {:.1} us",
            t_multi * 1e6,
            t_sep * 1e6
        );
    }

    /// The fused hyper-connection mixer against the generic op sequence.
    #[test]
    fn hc_mix_matches_generic() {
        let (b, _guard) = backend();
        let (n, groups) = (2048usize, 4usize);
        let k = n * groups;
        let mut rng = 4242u64;
        let mut rnd = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let res: Vec<f32> = (0..k).map(|_| rnd()).collect();
        let gamma: Vec<f32> = (0..k).map(|_| 0.5 + rnd()).collect();
        let n_lo = 256;
        let rows = n_lo + groups;
        let mut w = vec![0u8; rows * (k / 32) * 34];
        for chunk in w.as_chunks_mut::<34>().0 {
            chunk[1] = 0x3c;
            for v in chunk.iter_mut().skip(2) {
                *v = ((rnd() * 100.0) as i64 + 127) as u8;
            }
        }
        let mut up = vec![0u8; k * ((n_lo / 32) * 34)];
        for chunk in up.as_chunks_mut::<34>().0 {
            chunk[1] = 0x3c;
            for v in chunk.iter_mut().skip(2) {
                *v = ((rnd() * 100.0) as i64 + 127) as u8;
            }
        }
        // register weights
        let bytes = |v: Vec<u8>| bytes::Bytes::from(v);
        b.load_weight(
            "h.norm",
            engine_core::WeightData::new(
                vec![k],
                QuantType::F32,
                bytes(gamma.iter().flat_map(|v| v.to_le_bytes()).collect()),
            )
            .unwrap(),
        )
        .unwrap();
        b.load_weight(
            "h.down_inject",
            engine_core::WeightData::new(vec![rows, k], QuantType::Q8_0, bytes(w)).unwrap(),
        )
        .unwrap();
        b.load_weight(
            "h.up",
            engine_core::WeightData::new(vec![k, n_lo], QuantType::Q8_0, bytes(up)).unwrap(),
        )
        .unwrap();
        let dres = DeviceBuffer::from_slice(&res).unwrap();
        let t_res = b.tensor(vec![1, k], dres);
        let (mixed, inject) = b
            .hc_mix(&t_res, "h.norm", "h.down_inject", "h.up", groups, 1e-6)
            .unwrap()
            .unwrap();
        // generic
        let xn = b.rmsnorm_groups(&t_res, "h.norm", groups, 1e-6).unwrap();
        let both = b
            .linear(
                &xn,
                "h.down_inject",
                engine_core::KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let (lo0, inj0) = b.split_cols(&both, n_lo).unwrap();
        let inv = 1.0 / groups as f32;
        let lo = b.silu(&b.scale(&lo0, inv).unwrap()).unwrap();
        let inj_ref = b.scale(&inj0, inv).unwrap();
        let gate = b
            .linear(
                &lo,
                "h.up",
                engine_core::KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let gated = b.mul(&xn, &b.sigmoid(&gate).unwrap()).unwrap();
        let mixed_ref = b.group_mean(&gated, groups).unwrap();
        let (m, mr) = (
            b.get_floats(&mixed).unwrap(),
            b.get_floats(&mixed_ref).unwrap(),
        );
        let (i0, ir) = (
            b.get_floats(&inject).unwrap(),
            b.get_floats(&inj_ref).unwrap(),
        );
        eprintln!(
            "mixed diff {:.3e} fused {:?} ref {:?}",
            maxdiff(&m, &mr),
            &m[..4],
            &mr[..4]
        );
        eprintln!("inject {:?} ref {:?}", &i0[..4], &ir[..4]);
        assert!(maxdiff(&m, &mr) < 1e-3 && maxdiff(&i0, &ir) < 1e-3);
    }

    /// Streaming read bandwidth of the device (printed with --nocapture).
    #[test]
    fn stream_read_bandwidth() {
        let (_b, _guard) = backend();
        let bytes = 508usize << 20;
        let buf = DeviceBuffer::alloc(bytes / 4).unwrap();
        let mut ms = 0f32;
        check(
            unsafe { ffi::lk_cuda_stream_read(buf.as_ptr() as *const c_void, bytes, 10, &mut ms) },
            "stream",
        )
        .unwrap();
        eprintln!(
            "stream read 508 MB: {:.3} ms = {:.0} GB/s",
            ms,
            bytes as f64 / ms as f64 / 1e6
        );
    }

    /// Standalone throughput of the decode Q8_0 GEMV (printed with --nocapture).
    #[test]
    fn gemv_q8_0_m1_throughput() {
        let (_b, _guard) = backend();
        for (k, n) in [
            (2048usize, 8192usize),
            (2048, 4096),
            (2048, 248320),
            (8192, 260),
            (2048, 32),
        ] {
            let nb = k / 32;
            let w = vec![7u8; n * nb * 34];
            let x = vec![0.5f32; k];
            let dw = DeviceBuffer::from_bytes(&w).unwrap();
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let o = DeviceBuffer::alloc(n).unwrap();
            let mut ms = 0f32;
            check(
                unsafe {
                    ffi::lk_cuda_bench_gemv_q8_0(
                        dx.as_ptr(),
                        dw.as_ptr() as *const u8,
                        o.as_mut_ptr(),
                        k as i32,
                        n as i32,
                        50,
                        &mut ms,
                    )
                },
                "bench",
            )
            .unwrap();

            let packed = repack_q8_0(&w, n, k).unwrap();
            let dwr = DeviceBuffer::from_bytes(&packed).unwrap();
            check(
                unsafe {
                    ffi::lk_cuda_bench_gemv_q8_0r(
                        dx.as_ptr(),
                        dwr.as_ptr() as *const u8,
                        o.as_mut_ptr(),
                        k as i32,
                        n as i32,
                        50,
                        &mut ms,
                    )
                },
                "bench r",
            )
            .unwrap();
            eprintln!("gemv r  [{n}x{k}]: {ms:.3} ms");
            let mb = (n * nb * 34) as f64 / 1e6;
            eprintln!(
                "gemv m1 [{n}x{k}]: {ms:.3} ms, {:.0} GB/s",
                mb / ms as f64 * 1e3
            );
        }
    }

    #[test]
    fn attention_hd_matches_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (bs, hd, n_kv, n_heads) = (4usize, 256usize, 2usize, 16usize);
        let (blocks, n_tokens) = (16usize, 5usize);
        b.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        cpu.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        let q = rng_vec(n_tokens * n_heads * hd, 8);
        let k = rng_vec(n_tokens * n_kv * hd, 9);
        let v = rng_vec(n_tokens * n_kv * hd, 10);
        let (tq, tk, tv) = (
            up(&b, q.clone(), vec![n_tokens, n_heads * hd]),
            up(&b, k.clone(), vec![n_tokens, n_kv * hd]),
            up(&b, v.clone(), vec![n_tokens, n_kv * hd]),
        );
        let (tq2, tk2, tv2) = (
            TensorHandle::matrix(n_tokens, n_heads * hd, Arc::new(q)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(k)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(v)),
        );
        // seq0: 3 new tokens (positions 11..14), seq1: 2 new tokens (positions 0..2)
        let (cu, lens, slots) = ([0i32, 3, 5], [14i32, 2], [1i32, 2, 5, 8, 9]);
        let mut tables = [0i32; 16 * 4];
        for (i, t) in tables.iter_mut().enumerate() {
            *t = (i % 16) as i32;
        }
        macro_rules! ctx {
            ($b:expr) => {
                ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &lens,
                    block_tables: &tables,
                    max_blocks_per_seq: 16,
                    max_seq_len: 14,
                    backend: $b,
                    seq_ids: &[1, 2],
                    history: &[],
                }
            };
        }
        let got = b
            .get_floats(&b.attention(&tq, &tk, &tv, "l", &ctx!(&b)).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.attention(&tq2, &tk2, &tv2, "l", &ctx!(&cpu)).unwrap())
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-3, "attention_hd: {d}");
    }

    #[test]
    fn attention_matches_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (bs, hd, n_kv, n_heads) = (2usize, 16usize, 2usize, 4usize);
        let (blocks, n_tokens) = (8usize, 5usize);
        b.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        cpu.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        let q = rng_vec(n_tokens * n_heads * hd, 8);
        let k = rng_vec(n_tokens * n_kv * hd, 9);
        let v = rng_vec(n_tokens * n_kv * hd, 10);
        let (tq, tk, tv) = (
            up(&b, q.clone(), vec![n_tokens, n_heads * hd]),
            up(&b, k.clone(), vec![n_tokens, n_kv * hd]),
            up(&b, v.clone(), vec![n_tokens, n_kv * hd]),
        );
        let (tq2, tk2, tv2) = (
            TensorHandle::matrix(n_tokens, n_heads * hd, Arc::new(q)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(k)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(v)),
        );
        // seq0: 3 new tokens (positions 3..6), seq1: 2 new tokens (positions 0..2)
        let (cu, lens, slots) = ([0i32, 3, 5], [6i32, 2], [1i32, 2, 5, 8, 9]);
        let tables = [0i32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 0, 0, 0, 0, 0, 0];
        macro_rules! ctx {
            ($b:expr) => {
                ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &lens,
                    block_tables: &tables,
                    max_blocks_per_seq: 8,
                    max_seq_len: 6,
                    backend: $b,
                    seq_ids: &[1, 2],
                    history: &[],
                }
            };
        }
        let got = b
            .get_floats(&b.attention(&tq, &tk, &tv, "l", &ctx!(&b)).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.attention(&tq2, &tk2, &tv2, "l", &ctx!(&cpu)).unwrap())
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-5, "attention: {d}");
    }
}
