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

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
pub mod cpu_pool;
pub mod graph;
pub mod host_cache;

use std::sync::{Arc, Mutex, RwLock};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, QuantType, Result, RopeType, SamplingParams,
    SparseSelectionDevice, TensorHandle, WeightData,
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
        pub fn lk_cuda_get_device() -> i32;
        pub fn lk_cuda_set_device(device: i32) -> i32;
        pub fn lk_cuda_memory(device: i32, free: *mut usize, total: *mut usize) -> i32;
        pub fn lk_cuda_malloc(bytes: usize) -> *mut c_void;
        #[allow(dead_code)]
        pub fn lk_cuda_free(p: *mut c_void);
        pub fn lk_cuda_malloc_async(bytes: usize) -> *mut c_void;
        pub fn lk_cuda_free_async(p: *mut c_void);
        pub fn lk_cuda_mempool_trim();
        pub fn lk_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_memset(dst: *mut c_void, value: i32, bytes: usize) -> i32;
        pub fn lk_cuda_memset_async(dst: *mut c_void, value: i32, bytes: usize) -> i32;
        pub fn lk_cuda_synchronize() -> i32;
        pub fn lk_cuda_stream_synchronize() -> i32;
        pub fn lk_cuda_copy_auto(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_malloc_on(device: i32, bytes: usize) -> *mut c_void;
        pub fn lk_cuda_free_on(device: i32, p: *mut c_void) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_enable_peer(from: i32, to: i32) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_peer_selftest(peer_dev: i32) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_peer_verify_tail(peer_ptr: *const c_void, bytes: usize) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_pci_bus_id(device: i32, buf: *mut i8, len: i32) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_peer_bandwidth(peer_dev: i32, gbps: *mut f32) -> i32;
        pub fn lk_cuda_peer_free(device: i32, free: *mut usize, total: *mut usize) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_memcpy_to_peer(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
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
        pub fn lk_mul_sigmoid(x: *const f32, gate: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_mul_rows(x: *const f32, s: *const f32, out: *mut f32, m: i32, n: i32) -> i32;
        pub fn lk_embedding(
            table: *const f32,
            ids: *const i32,
            out: *mut f32,
            n_tokens: i32,
            hidden: i32,
        ) -> i32;
        pub fn lk_dequant_e4m3_to_f32(src: *const u8, dst: *mut f32, n: i32) -> i32;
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
        pub fn lk_cuda_gemv_q8_0_dp4a(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_0_dp4a(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_0_multi_dp4a(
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
            m: i32,
            k: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0_multi_dp4a(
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
            m: i32,
            k: i32,
        ) -> i32;
        #[cfg(test)]
        pub fn lk_cuda_bench_gemv_q8_0_dp4a(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
            iters: i32,
            ms: *mut f32,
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
        pub fn lk_cuda_gemv_q5_k(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q6_k(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_mxfp4(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_iq4_nl(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_iq(
            dtype: i32,
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_stq_pair1_matvec(
            trellis: *const u8,
            rate_idx: i32,
            suh_f16: *const u8,
            svh_f16: *const u8,
            x: *const f32,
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
        pub fn lk_gdn_snap(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            state: *mut f32,
            snap_state: *mut f32,
            out: *mut f32,
            t0: i32,
            t1: i32,
            k_heads: i32,
            heads: i32,
            dk: i32,
            dv: i32,
        ) -> i32;
        pub fn lk_gdn_batched(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: *const f32,
            beta: *const f32,
            states: *const *mut f32,
            snap_states: *const *mut f32,
            cu_seqlens: *const i32,
            out: *mut f32,
            n_seqs: i32,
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
        pub fn lk_kv_write_i8(
            k: *const f32,
            v: *const f32,
            kc_i8: *mut c_void,
            vc_i8: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_attention_sel(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            sel_slots: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_attention_hd_sel(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            sel_slots: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_attention_hd_i8(
            q: *const f32,
            kc_i8: *const c_void,
            vc_i8: *const c_void,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            sel_slots: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            row_bytes: i32,
            n_tokens: i32,
            split_scratch: *mut f32,
            splits: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_qsa_update_pools_decode(
            k_raw: *const f32,
            positions: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            stage_slots: *const i32,
            k_norm: *const f32,
            stage: *mut f32,
            stage_pos: *mut i32,
            pooled_f16: *mut c_void,
            block_size: i32,
            kpool: i32,
            idx_dim: i32,
            theta: f32,
            rot_dim: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_qsa_update_pools_batch(
            k_raw: *const f32,
            positions: *const i32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            stage_slots: *const i32,
            k_norm: *const f32,
            stage: *mut f32,
            stage_pos: *mut i32,
            pooled_f16: *mut c_void,
            n_seqs: i32,
            n_tokens: i32,
            max_blocks: i32,
            block_size: i32,
            kpool: i32,
            idx_dim: i32,
            theta: f32,
            rot_dim: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_qsa_select_cells(
            q_idx: *const f32,
            pooled_f16: *const c_void,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            kpool: i32,
            idx_heads: i32,
            idx_dim: i32,
            top_k: i32,
            t_base: i32,
            q_chunk: i32,
            max_pools_cap: i32,
            score_scratch: *mut u32,
            score_stride: i32,
            sel_slots: *mut i32,
            n_sel: *mut i32,
            max_sel: i32,
        ) -> i32;
        pub fn lk_hc_combine(
            res: *const f32,
            block: *const f32,
            inject: *const f32,
            out: *mut f32,
            t: i32,
            g: i32,
            n: i32,
        ) -> i32;
        pub fn lk_rmsnorm_rope(
            x: *const f32,
            gamma: *const f32,
            pos: *const i32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            rope_type: i32,
            rot_dim: i32,
            eps: f32,
        ) -> i32;

        // Hy4-flash
        pub fn lk_mla_absorb(
            q: *const f32,
            wkb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            nope: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        pub fn lk_mla_vproj(
            a: *const f32,
            wvb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            value_mla: i32,
            kv_lora: i32,
        ) -> i32;
        pub fn lk_mla_attention(
            q: *const f32,
            kc: *const f32,
            sinks: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            kv_lora: i32,
            rope: i32,
            scale: f32,
            window: i32,
            selected: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            ring_bases: *const i32,
            ring_cap: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_cuda_host_register(p: *mut c_void, bytes: usize) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_host_unregister(p: *mut c_void) -> i32;
        pub fn lk_cuda_host_register_mapped(
            page_ptr: *mut c_void,
            page_len: usize,
            host_ptr: *const c_void,
            out_dev_ptr: *mut *mut c_void,
        ) -> i32;
        pub fn lk_cuda_scratch_epoch() -> u64;
        pub fn lk_embed_q8_from_argmax_keys(
            table: *const u8,
            keys: *const u64,
            out: *mut f32,
            bsz: i32,
            cols: i32,
            vocab_rows: i32,
        ) -> i32;
        pub fn lk_cuda_copy_fill(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_copy_event_record() -> i32;
        pub fn lk_cuda_copy_event_wait() -> i32;
        pub fn lk_cuda_copy_event_sync() -> i32;
        pub fn lk_moe_nvfp4_gate_up(
            x: *const f32,
            blobs: *const *const u8,
            scales: *const f32,
            act: *mut f32,
            n_pairs: i32,
            k: i32,
            n: i32,
            limit: f32,
        ) -> i32;
        pub fn lk_moe_nvfp4_down(
            blobs: *const *const u8,
            scales: *const f32,
            act: *const f32,
            tokens: *const i32,
            weights: *const f32,
            out: *mut f32,
            n_pairs: i32,
            k: i32,
            n: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_moe_nvfp4_gate_up_tiled(
            x: *const f32,
            blobs: *const *const u8,
            scales: *const f32,
            group_tokens: *const i32,
            group_m: *const i32,
            group_pair0: *const i32,
            act: *mut f32,
            n_groups: i32,
            k: i32,
            n: i32,
            limit: f32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_moe_nvfp4_down_tiled(
            blobs: *const *const u8,
            scales: *const f32,
            act: *const f32,
            group_tokens: *const i32,
            group_m: *const i32,
            group_pair0: *const i32,
            weights: *const f32,
            out: *mut f32,
            n_groups: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_mla_absorb_tiled(
            q: *const f32,
            wkb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            nope: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        pub fn lk_mla_vproj_tiled(
            a: *const f32,
            wvb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            value_mla: i32,
            kv_lora: i32,
        ) -> i32;
        pub fn lk_expert_nvfp4(
            x: *const f32,
            blob: *const u8,
            scales: *const f32,
            tokens: *const i32,
            weights: *const f32,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
            limit: f32,
        ) -> i32;
        pub fn lk_cuda_gemv_nvfp4(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_dequant_nvfp4(src: *const u8, out: *mut f32, rows: i32, k: i32) -> i32;
        pub fn lk_concat_cols(
            a: *const f32,
            b: *const f32,
            out: *mut f32,
            rows: i32,
            ca: i32,
            cb: i32,
        ) -> i32;
        pub fn lk_add_bias(
            x: *const f32,
            bias: *const f32,
            out: *mut f32,
            rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_silu_mul_clamped(
            g: *const f32,
            u: *const f32,
            out: *mut f32,
            n: i32,
            limit: f32,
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
        pub fn lk_cuda_gemv_q8_0_multi_m(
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
            m: i32,
            k: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_0_multi_m(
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
            m: i32,
            k: i32,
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
        pub fn lk_cuda_gemv_f32_split_m(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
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
        #[allow(dead_code)]
        pub fn lk_cuda_sample_rows(
            logits: *const f32,
            rows: i32,
            cols: i32,
            temps: *const f32,
            top_ks: *const i32,
            top_ps: *const f32,
            seeds: *const u64,
            out_tokens: *mut u32,
            out_fallback: *mut u32,
        ) -> i32;
        #[allow(dead_code)]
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
        pub fn lk_hc_mix_m(
            res: *const f32,
            gamma: *const f32,
            w_down: *const u8,
            w_up: *const u8,
            xn: *mut f32,
            lo: *mut f32,
            inject: *mut f32,
            mixed: *mut f32,
            m: i32,
            n: i32,
            groups: i32,
            n_lo: i32,
            eps: f32,
            inv_hc: f32,
        ) -> i32;
        #[allow(dead_code)]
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
        pub fn lk_gdn_prep_snap(
            qkv: *const f32,
            hist: *mut f32,
            snap_hist: *mut f32,
            conv_w: *const f32,
            beta_p: *const f32,
            alpha: *const f32,
            dt_bias: *const f32,
            a_log: *const f32,
            q_out: *mut f32,
            k_out: *mut f32,
            v_out: *mut f32,
            g_out: *mut f32,
            beta_out: *mut f32,
            t: i32,
            taps: i32,
            hk: i32,
            hv: i32,
            d: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_gdn_prep_batched(
            qkv: *const f32,
            hists: *const *mut f32,
            snap_hists: *const *mut f32,
            cu_seqlens: *const i32,
            conv_w: *const f32,
            beta_p: *const f32,
            alpha: *const f32,
            dt_bias: *const f32,
            a_log: *const f32,
            q_out: *mut f32,
            k_out: *mut f32,
            v_out: *mut f32,
            g_out: *mut f32,
            beta_out: *mut f32,
            n_seqs: i32,
            taps: i32,
            hk: i32,
            hv: i32,
            d: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_rmsnorm_mul_sigmoid(
            x: *const f32,
            gate: *const f32,
            gamma: *const f32,
            out: *mut f32,
            total_heads: i32,
            d: i32,
            eps: f32,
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
            m: i32,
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
            m: i32,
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
        pub fn lk_topk_softmax_m(
            logits: *const f32,
            x: *const f32,
            shared_w: *const f32,
            m: i32,
            hidden: i32,
            n_experts: i32,
            kk: i32,
            normalize: i32,
            ids: *mut i32,
            weights: *mut f32,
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
        pub fn lk_add_scalar(x: *const f32, s: f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_rope_tail(
            x: *const f32,
            pos: *const i32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rot_dim: i32,
            theta: f32,
        ) -> i32;
        pub fn lk_rope_tail_yarn(
            x: *const f32,
            pos: *const i32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rot_dim: i32,
            freq_base: f32,
            freq_scale: f32,
            ext_factor: f32,
            beta_fast: f32,
            beta_slow: f32,
            n_ctx_orig: i32,
            inverse: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_mixes(
            mixes: *const f32,
            scale: *const f32,
            base: *const f32,
            pre: *mut f32,
            post: *mut f32,
            comb: *mut f32,
            n_tokens: i32,
            hc: i32,
            eps: f32,
            sinkhorn_iters: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_post(
            x: *const f32,
            residual: *const f32,
            post: *const f32,
            comb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            d: i32,
        ) -> i32;
        pub fn lk_dsv41_attention(
            q: *const f32,
            raw_kc: *const c_void,
            raw_fp16: i32,
            comp_kc: *const c_void,
            comp_fp16: i32,
            comp_stride: i32,
            sinks: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            n_seqs: i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            head_dim: i32,
            scale: f32,
            window: i32,
            comp_sel: *const i32,
            comp_nsel: *const i32,
            max_comp_sel: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_hy4_hc_pre_f32(
            x: *const f32,
            w_fn: *const f32,
            base_pre: *const f32,
            base_post: *const f32,
            norm_w: *const f32,
            s_pre: f32,
            s_post: f32,
            magnitude: f32,
            hc_eps: f32,
            rms_eps: f32,
            n_tokens: i32,
            hc: i32,
            n: i32,
            scratch: *mut f32,
            cur: *mut f32,
            post: *mut f32,
        ) -> i32;
        pub fn lk_hy4_output_hc_norm_f32(
            x: *const f32,
            w_fn: *const f32,
            base_pre: *const f32,
            norm_w: *const f32,
            s_pre: f32,
            hc_eps: f32,
            rms_eps: f32,
            n_tokens: i32,
            hc: i32,
            n: i32,
            scratch: *mut f32,
            cur: *mut f32,
        ) -> i32;
        pub fn lk_hy4_engram_apply(
            x: *const f32,
            signal: *const f32,
            gate: *const f32,
            hc_scale: *const f32,
            valid: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            n: i32,
        ) -> i32;
        pub fn lk_hy4_add_rmsnorm_hc_post(
            a: *const f32,
            b: *const f32,
            norm_w: *const f32,
            x: *const f32,
            post: *const f32,
            out: *mut f32,
            eps: f32,
            n_tokens: i32,
            hc: i32,
            n: i32,
        ) -> i32;
        pub fn lk_l2_prefetch_begin(
            ptrs: *const *const c_void,
            sizes: *const usize,
            count: i32,
        ) -> i32;
        pub fn lk_l2_prefetch_stop();
        pub fn lk_hy4_route_topk(
            logits: *const f32,
            bias: *const f32,
            n_tokens: i32,
            n_experts: i32,
            k: i32,
            router_sigmoid: i32,
            normalize: i32,
            scale: f32,
            out_ids: *mut u32,
            out_weights: *mut f32,
            held: *const i32,
            prior: f32,
        ) -> i32;
        pub fn lk_mla_absorb_q8(
            q: *const f32,
            wkb: *const u8,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            nope: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        pub fn lk_mla_absorb_q8_to_fp16(
            q: *const f32,
            wkb: *const u8,
            n_tokens: i32,
            n_heads: i32,
            nope: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        pub fn lk_mla_vproj_q8(
            a: *const f32,
            wvb: *const u8,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            value_mla: i32,
            kv_lora: i32,
        ) -> i32;
        pub fn lk_kv_write_single(
            k: *const f32,
            kc: *mut f32,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_cuda_memcpy_d2h_stream(dst: *mut c_void, src: *const c_void, bytes: usize)
            -> i32;
        pub fn lk_cuda_d2h_async(
            dst_pinned: *mut c_void,
            src_dev: *const c_void,
            bytes: usize,
        ) -> i32;
        pub fn lk_cuda_h2d_async(
            dst_dev: *mut c_void,
            src_pinned: *const c_void,
            bytes: usize,
        ) -> i32;
        pub fn lk_cuda_route_event_record() -> i32;
        pub fn lk_cuda_route_event_sync() -> i32;
        pub fn lk_cpu_moe_ring_acquire(
            n_floats: i32,
            out_slot: *mut i32,
            out_h_ptr: *mut *mut f32,
            out_flag_ptr: *mut *mut u32,
            out_seq: *mut u32,
        ) -> i32;
        pub fn lk_cpu_moe_ring_wait_and_add(
            slot: i32,
            seq: u32,
            d_out: *mut f32,
            n_floats: i32,
        ) -> i32;
        pub fn lk_local_moe_nvfp4(
            d_x: *const f32,
            d_out: *mut f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_blob_ptrs: *const *const c_void,
            host_scales: *const f32,
            host_exp_first: *const i32,
            host_exp_len: *const i32,
            n_experts: i32,
            host_pair_tokens: *const i32,
            host_pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_gpu_local_moe_nvfp4(
            d_x: *const f32,
            d_out: *mut f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            top_k: i32,
            n_experts: i32,
            d_layer_blobs: *const *const c_void,
            d_layer_scales: *const f32,
            d_topk_ids: *const u32,
            d_topk_weights: *const f32,
        ) -> i32;
        pub fn lk_peer_init(main_dev: i32, peer_dev: i32) -> i32;
        pub fn lk_peer_copy_fill(
            peer_dev: i32,
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
        ) -> i32;
        pub fn lk_peer_copy_event_record(peer_dev: i32) -> i32;
        pub fn lk_peer_copy_event_wait(peer_dev: i32) -> i32;
        pub fn lk_peer_copy_event_sync(peer_dev: i32) -> i32;
        pub fn lk_peer_moe_launch(
            main_dev: i32,
            peer_dev: i32,
            d0_x: *const f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_blob_ptrs: *const *const c_void,
            host_scales: *const f32,
            host_exp_first: *const i32,
            host_exp_len: *const i32,
            n_experts: i32,
            host_pair_tokens: *const i32,
            host_pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_peer_moe_launch_host_x(
            main_dev: i32,
            peer_dev: i32,
            h_x_pinned: *const f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_blob_ptrs: *const *const c_void,
            host_scales: *const f32,
            host_exp_first: *const i32,
            host_exp_len: *const i32,
            n_experts: i32,
            host_pair_tokens: *const i32,
            host_pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_peer_moe_join(
            main_dev: i32,
            peer_dev: i32,
            d0_out: *mut f32,
            n_elems: i32,
        ) -> i32;
        pub fn lk_add_inplace(dst: *mut f32, src: *const f32, n: i32) -> i32;
        pub fn lk_gemm_quant_fp16_tc(
            dtype: i32,
            w_packed: *const u8,
            x_f32: *const f32,
            out_f32: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_gemm_q8_0_i8_tc_multi(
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
            m: i32,
            k: i32,
        ) -> i32;
        pub fn lk_moe_nvfp4_tc_prefill(
            x: *const f32,
            blobs: *const *const c_void,
            is_host: *const u8,
            scales: *const f32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_pinned: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_peer_moe_tc_prefill_prep(
            main_dev: i32,
            peer_dev: i32,
            d0_x: *const f32,
            h_x_pinned: *const f32,
            m: i32,
            hidden: i32,
            zero_peer_out: i32,
        ) -> i32;
        pub fn lk_peer_moe_tc_prefill_exec(
            main_dev: i32,
            peer_dev: i32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_pinned: i32,
            blobs: *const *const c_void,
            is_host: *const u8,
            scales: *const f32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_kv_write_single_f16(
            k: *const f32,
            kc_f16: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_kv_write_single_i8_mla(
            k: *const f32,
            kc_i8: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        pub fn lk_mla_attention_f16(
            q: *const f32,
            kc_f16: *const c_void,
            sinks: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            kv_lora: i32,
            rope: i32,
            scale: f32,
            window: i32,
            selected: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            ring_bases: *const i32,
            ring_cap: i32,
            max_kv: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_mla_attention_i8(
            q: *const f32,
            kc_i8: *const c_void,
            sinks: *const f32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            kv_lora: i32,
            rope: i32,
            scale: f32,
            window: i32,
            selected: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            ring_bases: *const i32,
            ring_cap: i32,
            max_kv: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_hy4_indexer_pool(
            kc: *const f32,
            pool_slots: *const i32,
            ape: *const f32,
            n_pool: i32,
            kpool: i32,
            idx_dim: i32,
            pooled_out: *mut f32,
        ) -> i32;
        pub fn lk_hy4_indexer_topk(
            iq: *const f32,
            w: *const f32,
            pooled: *const f32,
            tok_seq: *const i32,
            tok_visible: *const i32,
            seq_pool_off: *const i32,
            n_tokens: i32,
            heads: i32,
            idx_dim: i32,
            keep_pools: i32,
            max_vis: i32,
            out_pools: *mut i32,
            out_counts: *mut i32,
        ) -> i32;
        pub fn lk_hy4_kv_norm_rope(
            kv_pe: *const f32,
            norm_w: *const f32,
            positions: *const i32,
            n_tokens: i32,
            kv_lora: i32,
            rope_dim: i32,
            theta: f32,
            eps: f32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_hy4_idx_stage_copy(
            vg: *const f32,
            stage: *mut f32,
            src_rows: *const i32,
            dst_rows: *const i32,
            n_copy: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_hy4_idx_pool_fuse_f16(
            vg: *const f32,
            stage: *const f32,
            mem_srcs: *const i32,
            dst_pool_slots: *const i32,
            pool_pos: *const i32,
            ape: *const f32,
            norm_w: *const f32,
            n_pools: i32,
            kpool: i32,
            idx_dim: i32,
            rope_dim: i32,
            theta: f32,
            eps: f32,
            pool_f16: *mut c_void,
        ) -> i32;
        pub fn lk_hy4_idx_paged_topk(
            iq: *const f32,
            w: *const f32,
            pool_f16: *const c_void,
            tok_seq: *const i32,
            tok_visible: *const i32,
            block_tables: *const i32,
            max_blocks: i32,
            pools_per_block: i32,
            n_tokens: i32,
            heads: i32,
            idx_dim: i32,
            keep_pools: i32,
            max_vis: i32,
            out_pools: *mut i32,
            out_counts: *mut i32,
        ) -> i32;
        pub fn lk_hy4_idx_expand_pools_to_cells(
            pools: *const i32,
            pool_counts: *const i32,
            tok_seq: *const i32,
            tok_rank: *const i32,
            block_tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            kpool: i32,
            keep_pools: i32,
            max_sel: i32,
            n_tokens: i32,
            out_cells: *mut i32,
            out_n_sel: *mut i32,
        ) -> i32;
        pub fn lk_dfly_build_block(
            slot0: *const f32,
            mask_emb: *const f32,
            out: *mut f32,
            bsz: i32,
            width: i32,
            hidden: i32,
        ) -> i32;
        pub fn lk_dfly_mla_attention(
            q: *const f32,
            kc_target: *const c_void,
            kc_is_f16: i32,
            k_block: *const f32,
            sinks: *const f32,
            prefix_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            selected: *const i32,
            n_sel: *const i32,
            max_sel: i32,
            max_kv: i32,
            bsz: i32,
            width: i32,
            n_heads: i32,
            scale: f32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_build_q8_screen2(
            w_q8: *const u8,
            codes: *mut u32,
            scales_f16: *mut c_void,
            rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_q8_screen2_argmax(
            x: *const f32,
            w_q8: *const u8,
            codes: *const u32,
            scales_f16: *const c_void,
            m: i32,
            cols: i32,
            rows: i32,
            out_keys: *mut u64,
        ) -> i32;
        pub fn lk_cuda_route_doorbell_record(out_seq: *mut u32) -> i32;
        pub fn lk_cuda_route_doorbell_wait(target_seq: u32) -> i32;
        pub fn lk_prefill_tc_warmup(
            main_dev: i32,
            peer_dev: i32,
            slot_bytes: usize,
            hidden: i32,
            ffn: i32,
        ) -> i32;
        pub fn lk_local_moe_nvfp4_stream(
            d_x: *const f32,
            d_out: *mut f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_pinned: i32,
            host_blob_ptrs: *const *const c_void,
            host_scales: *const f32,
            host_exp_first: *const i32,
            host_exp_len: *const i32,
            n_experts: i32,
            host_pair_tokens: *const i32,
            host_pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_peer_moe_decode_prep(
            main_dev: i32,
            peer_dev: i32,
            d0_x: *const f32,
            h_x_pinned: *const f32,
            m: i32,
            hidden: i32,
            zero_peer_out: i32,
        ) -> i32;
        pub fn lk_peer_moe_nvfp4_stream(
            main_dev: i32,
            peer_dev: i32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_pinned: i32,
            host_blob_ptrs: *const *const c_void,
            host_scales: *const f32,
            host_exp_first: *const i32,
            host_exp_len: *const i32,
            n_experts: i32,
            host_pair_tokens: *const i32,
            host_pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_cuda_linear_bf16(
            x: *const f32,
            w_bf16: *const u16,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_memcpy_d2d_stream(dst: *mut c_void, src: *const c_void, bytes: usize)
            -> i32;
    }
}

/// Runtime stubs when nvcc was not available
#[cfg(not(cuda_kernels))]
mod ffi {
    use std::ffi::{c_char, c_void};
    pub fn lk_cuda_init(_: i32, _: *mut i32, _: *mut i32, _: *mut c_char, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_get_device() -> i32 {
        0
    }
    pub fn lk_cuda_set_device(_: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_memory(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub fn lk_cuda_malloc(_: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    #[allow(dead_code)]
    pub fn lk_cuda_free(_: *mut c_void) {}
    pub fn lk_cuda_malloc_async(_: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub fn lk_cuda_free_async(_: *mut c_void) {}
    pub fn lk_cuda_mempool_trim() {}
    pub fn lk_cuda_memcpy_h2d(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub fn lk_cuda_memcpy_d2h(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_memset(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_memset_async(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_synchronize() -> i32 {
        -1
    }
    pub fn lk_cuda_stream_synchronize() -> i32 {
        -1
    }
    pub fn lk_cuda_copy_auto(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_malloc_on(_: i32, _: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub fn lk_cuda_free_on(_: i32, _: *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_enable_peer(_: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_peer_selftest(_: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_peer_verify_tail(_: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_pci_bus_id(_: i32, _: *mut i8, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_peer_bandwidth(_: i32, _: *mut f32) -> i32 {
        -1
    }
    pub fn lk_cuda_peer_free(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub fn lk_cuda_memcpy_to_peer(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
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
    pub fn lk_mul_sigmoid(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_mul_rows(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_dequant_e4m3_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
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
    pub fn lk_cuda_gemv_q8_0_dp4a(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q4_0_dp4a(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_cuda_gemv_q4_0_multi_dp4a(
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_cuda_gemv_q8_0_multi_dp4a(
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_cuda_bench_gemv_q8_0_dp4a(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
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
    pub fn lk_cuda_gemv_q5_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_q6_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_mxfp4(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_iq4_nl(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_iq(
        _: i32,
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_stq_pair1_matvec(
        _: *const u8,
        _: i32,
        _: *const u8,
        _: *const u8,
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gdn_snap(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gdn_batched(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const *mut f32,
        _: *const *mut f32,
        _: *const i32,
        _: *mut f32,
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
    pub fn lk_kv_write_i8(
        _: *const f32,
        _: *const f32,
        _: *mut c_void,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_attention_sel(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_attention_hd_sel(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_attention_hd_i8(
        _: *const f32,
        _: *const c_void,
        _: *const c_void,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_qsa_update_pools_decode(
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const f32,
        _: *mut f32,
        _: *mut i32,
        _: *mut c_void,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_qsa_update_pools_batch(
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const f32,
        _: *mut f32,
        _: *mut i32,
        _: *mut c_void,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_qsa_select_cells(
        _: *const f32,
        _: *const c_void,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut u32,
        _: i32,
        _: *mut i32,
        _: *mut i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_hc_combine(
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_rmsnorm_rope(
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }

    pub fn lk_mla_absorb(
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
    pub fn lk_mla_vproj(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_mla_attention(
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
        _: f32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_gemv_nvfp4(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_moe_nvfp4_gate_up_tiled(
        _: *const f32,
        _: *const *const u8,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_moe_nvfp4_down_tiled(
        _: *const *const u8,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_mla_absorb_tiled(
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
    pub fn lk_mla_vproj_tiled(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_expert_nvfp4(
        _: *const f32,
        _: *const u8,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_host_register(_: *mut c_void, _: usize) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub fn lk_cuda_host_unregister(_: *mut c_void) -> i32 {
        -1
    }
    pub fn lk_cuda_host_register_mapped(
        _: *mut c_void,
        _: usize,
        _: *const c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_scratch_epoch() -> u64 {
        0
    }
    pub fn lk_embed_q8_from_argmax_keys(
        _: *const u8,
        _: *const u64,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_copy_fill(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_copy_event_record() -> i32 {
        -1
    }
    pub fn lk_cuda_copy_event_wait() -> i32 {
        -1
    }
    pub fn lk_cuda_copy_event_sync() -> i32 {
        -1
    }
    pub fn lk_moe_nvfp4_gate_up(
        _: *const f32,
        _: *const *const u8,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_moe_nvfp4_down(
        _: *const *const u8,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_dequant_nvfp4(_: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_concat_cols(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_add_bias(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_silu_mul_clamped(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: f32) -> i32 {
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_cuda_gemv_q8_0_multi_m(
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_cuda_gemv_q4_0_multi_m(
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
    pub fn lk_cuda_gemv_f32_split_m(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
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
    pub fn lk_cuda_sample_rows(
        _: *const f32,
        _: i32,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *const u64,
        _: *mut u32,
        _: *mut u32,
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
    pub fn lk_hc_mix_m(
        _: *const f32,
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gdn_prep_snap(
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gdn_prep_batched(
        _: *const f32,
        _: *const *mut f32,
        _: *const *mut f32,
        _: *const i32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub fn lk_rmsnorm_mul_sigmoid(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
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
    pub fn lk_topk_softmax_m(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut i32,
        _: *mut f32,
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
    pub fn lk_add_scalar(_: *const f32, _: f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_rope_tail(
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_rope_tail_yarn(
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: f32,
        _: f32,
        _: f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_dsv41_hc_mixes(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_dsv41_hc_post(
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_dsv41_attention(
        _: *const f32,
        _: *const c_void,
        _: i32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_hc_pre_f32(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: f32,
        _: f32,
        _: f32,
        _: f32,
        _: f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_hy4_output_hc_norm_f32(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: f32,
        _: f32,
        _: f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_hy4_engram_apply(
        _: *const f32,
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_add_rmsnorm_hc_post(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_l2_prefetch_begin(_: *const *const c_void, _: *const usize, _: i32) -> i32 {
        0
    }
    pub fn lk_l2_prefetch_stop() {}
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_route_topk(
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *mut u32,
        _: *mut f32,
        _: *const i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_mla_absorb_q8(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_mla_absorb_q8_to_fp16(
        _: *const f32,
        _: *const u8,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_mla_vproj_q8(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_kv_write_single(_: *const f32, _: *mut f32, _: *const i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_cuda_memcpy_d2h_stream(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_d2h_async(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_h2d_async(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_cuda_route_event_record() -> i32 {
        -1
    }
    pub fn lk_cuda_route_event_sync() -> i32 {
        -1
    }
    pub fn lk_cpu_moe_ring_acquire(
        _: i32,
        _: *mut i32,
        _: *mut *mut f32,
        _: *mut *mut u32,
        _: *mut u32,
    ) -> i32 {
        -1
    }
    pub fn lk_cpu_moe_ring_wait_and_add(_: i32, _: u32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_local_moe_nvfp4(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gpu_local_moe_nvfp4(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: i32,
        _: *const *const c_void,
        _: *const f32,
        _: *const u32,
        _: *const f32,
    ) -> i32 {
        -1
    }
    pub fn lk_peer_init(_: i32, _: i32) -> i32 {
        -1
    }
    pub fn lk_peer_copy_fill(_: i32, _: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub fn lk_peer_copy_event_record(_: i32) -> i32 {
        -1
    }
    pub fn lk_peer_copy_event_wait(_: i32) -> i32 {
        -1
    }
    pub fn lk_peer_copy_event_sync(_: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_peer_moe_launch(
        _: i32,
        _: i32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_peer_moe_launch_host_x(
        _: i32,
        _: i32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_peer_moe_join(_: i32, _: i32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_add_inplace(_: *mut f32, _: *const f32, _: i32) -> i32 {
        -1
    }
    pub fn lk_gemm_quant_fp16_tc(
        _: i32,
        _: *const u8,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_gemm_q8_0_i8_tc_multi(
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
    #[allow(clippy::too_many_arguments)]
    pub fn lk_moe_nvfp4_tc_prefill(
        _: *const f32,
        _: *const *const c_void,
        _: *const u8,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_peer_moe_tc_prefill_prep(
        _: i32,
        _: i32,
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_peer_moe_tc_prefill_exec(
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const *const c_void,
        _: *const u8,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_kv_write_single_f16(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_kv_write_single_i8_mla(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_mla_attention_f16(
        _: *const f32,
        _: *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_mla_attention_i8(
        _: *const f32,
        _: *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_hy4_indexer_pool(
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_indexer_topk(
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
        _: *mut i32,
        _: *mut i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_kv_norm_rope(
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_hy4_idx_stage_copy(
        _: *const f32,
        _: *mut f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_idx_pool_fuse_f16(
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: *mut c_void,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_idx_paged_topk(
        _: *const f32,
        _: *const f32,
        _: *const c_void,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut i32,
        _: *mut i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_hy4_idx_expand_pools_to_cells(
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut i32,
        _: *mut i32,
    ) -> i32 {
        -1
    }
    pub fn lk_dfly_build_block(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_dfly_mla_attention(
        _: *const f32,
        _: *const c_void,
        _: i32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub fn lk_build_q8_screen2(_: *const u8, _: *mut u32, _: *mut c_void, _: i32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_q8_screen2_argmax(
        _: *const f32,
        _: *const u8,
        _: *const u32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: i32,
        _: *mut u64,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_route_doorbell_record(_: *mut u32) -> i32 {
        -1
    }
    pub fn lk_cuda_route_doorbell_wait(_: u32) -> i32 {
        -1
    }
    pub fn lk_prefill_tc_warmup(_: i32, _: i32, _: usize, _: i32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_local_moe_nvfp4_stream(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_peer_moe_decode_prep(
        _: i32,
        _: i32,
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub fn lk_peer_moe_nvfp4_stream(
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const *const c_void,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_linear_bf16(
        _: *const f32,
        _: *const u16,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub fn lk_cuda_memcpy_d2d_stream(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
}

/// Host-time profile of kernel launches (`LK_CUDA_OPS=1`): the time between
/// two launches is charged to the earlier one, so a sync inside `get_floats`
/// shows up on the op that preceded it.
fn ops_tick(what: &str) {
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static PREV: Mutex<Option<String>> = Mutex::new(None);
    static TABLE: Mutex<Option<std::collections::HashMap<String, (u64, u128)>>> = Mutex::new(None);
    static COUNT: AtomicI64 = AtomicI64::new(0);
    if !*ON.get_or_init(|| {
        std::env::var_os("LK_CUDA_OPS").is_some() || std::env::var_os("LK_CUDA_OPS_SYNC").is_some()
    }) {
        return;
    }
    let sync = *SYNC.get_or_init(|| std::env::var_os("LK_CUDA_OPS_SYNC").is_some());
    if sync {
        // Note: only sync once the model has started inference (avoid blocking during upload).
        if what != "cpu moe ring wait_and_add" {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
        }
    }
    let now = Instant::now();
    let mut last = LAST.lock().unwrap();
    if sync {
        if let Some(t) = *last {
            let dt = now.duration_since(t).as_micros();
            // Ignore idle gaps between requests (> 100ms)
            if dt < 100_000 {
                let mut table = TABLE.lock().unwrap();
                let entry = table
                    .get_or_insert_with(Default::default)
                    .entry(what.to_string())
                    .or_insert((0, 0));
                entry.0 += 1;
                entry.1 += dt;
            }
        }
        *last = Some(Instant::now());
    } else {
        if let (Some(t), Some(prev)) = (*last, PREV.lock().unwrap().clone()) {
            let mut table = TABLE.lock().unwrap();
            let entry = table
                .get_or_insert_with(Default::default)
                .entry(prev)
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += now.duration_since(t).as_micros();
        }
        *last = Some(now);
        *PREV.lock().unwrap() = Some(what.to_string());
    }
    if COUNT.fetch_add(1, Ordering::Relaxed) % 20000 == 19999 {
        let table = TABLE.lock().unwrap();
        if let Some(t) = table.as_ref() {
            let mut rows: Vec<_> = t.iter().map(|(k, (n, us))| (k.clone(), *n, *us)).collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.2));
            eprintln!(
                "--- cuda ops (top 30 by {} time) ---",
                if sync { "gpu-sync" } else { "host" }
            );
            for (k, n, us) in rows.iter().take(30) {
                let per = us / (*n).max(1) as u128;
                eprintln!("{k:32} {n:7} calls {us:10} us  ({per} us/call)");
            }
        }
    }
}

fn check(code: i32, what: &str) -> Result<()> {
    ops_tick(what);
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
    /// CUDA device ordinal this allocation resides on.
    device_id: i32,
    /// Allocated via stream-ordered `cudaMallocAsync` (must be freed with `cudaFreeAsync`).
    async_alloc: bool,
    /// Allocated from the isolated global `SPARSE_SEL_POOL` (never pins `cudaMallocAsync` super-slabs).
    sparse_sel: bool,
    /// A view into another buffer keeps that base alive and frees nothing.
    owner: Option<Arc<DeviceBuffer>>,
    /// Owning thread's pool so cross-thread drops return memory to the allocating
    /// thread's stream-ordered pool (or deferred-free queue) without leaking or racing.
    origin: Option<Arc<OriginPool>>,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

/// Global thread-safe free list dedicated to small cross-step sparse selection buffers
/// (`CudaSparseSel`), kept completely separate from `cudaMallocAsync` so long-lived
/// 16 KiB DFly2 handles never pin 256 MiB prefill super-slabs in the default mempool.
struct RawCudaPtr(*mut c_void);
unsafe impl Send for RawCudaPtr {}
unsafe impl Sync for RawCudaPtr {}

struct OriginPool {
    owner_tid: std::thread::ThreadId,
    device_id: i32,
    pool: Mutex<HashMap<usize, Vec<RawCudaPtr>>>,
    live: Mutex<HashMap<usize, usize>>,
    high: Mutex<HashMap<usize, usize>>,
    deferred_free: Mutex<Vec<(RawCudaPtr, bool)>>, // (ptr, async_alloc)
}

impl Drop for OriginPool {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.pool.lock() {
            for (_, v) in pool.drain() {
                for p in v {
                    if !p.0.is_null() {
                        unsafe { ffi::lk_cuda_free_on(self.device_id, p.0) };
                    }
                }
            }
        }
        if let Ok(mut def) = self.deferred_free.lock() {
            for (p, _) in def.drain(..) {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(self.device_id, p.0) };
                }
            }
        }
    }
}

type SparseSelMap = HashMap<(i32, usize), Vec<RawCudaPtr>>;

fn sparse_sel_pool() -> &'static Mutex<SparseSelMap> {
    static POOL: std::sync::OnceLock<Mutex<SparseSelMap>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

fn drain_sparse_sel_pool() {
    let drained: Vec<(i32, RawCudaPtr)> = sparse_sel_pool()
        .lock()
        .expect("sparse_sel_pool")
        .drain()
        .flat_map(|((dev, _), v)| v.into_iter().map(move |p| (dev, p)))
        .collect();
    if !drained.is_empty() && HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
        flush_pending_cpu_moe();
    }
    for (dev, p) in drained {
        if !p.0.is_null() {
            unsafe { ffi::lk_cuda_free_on(dev, p.0) };
        }
    }
}

// Size-class free list for device buffers: every op allocates its output,
// and a cudaMalloc/cudaFree pair per op costs more than the kernel.
//
// Each thread + device gets an `OriginPool` shared via `Arc` by buffers it
// allocates: a buffer dropped on another thread returns to the allocating
// thread's pool (safe because the allocating thread reuses it strictly in
// FIFO order on its stream) or queues into `deferred_free`.
thread_local! {
    static ORIGIN_POOLS: Mutex<HashMap<i32, Arc<OriginPool>>> = Mutex::new(HashMap::new());
    /// Active while a CUDA graph is capturing on this thread: records every
    /// pooled buffer pointer handed out during capture so `pool_capture_end()`
    /// can pin those scratch buffers exclusively inside `GraphEntry.scratch`.
    static CAPTURE_USED: Mutex<Option<std::collections::HashSet<usize>>> = const { Mutex::new(None) };
}

fn current_device_id() -> i32 {
    unsafe { ffi::lk_cuda_get_device() }
}

fn current_origin_pool() -> Arc<OriginPool> {
    let dev = current_device_id();
    ORIGIN_POOLS.with(|m| {
        let mut map = m.lock().expect("origin_pools");
        Arc::clone(map.entry(dev).or_insert_with(|| {
            Arc::new(OriginPool {
                owner_tid: std::thread::current().id(),
                device_id: dev,
                pool: Mutex::new(HashMap::new()),
                live: Mutex::new(HashMap::new()),
                high: Mutex::new(HashMap::new()),
                deferred_free: Mutex::new(Vec::new()),
            })
        }))
    })
}

fn drain_origin_deferred(origin: &OriginPool) {
    let is_capturing = CAPTURE_USED.with(|c| c.lock().unwrap().is_some());
    if is_capturing {
        return;
    }
    let pending: Vec<(RawCudaPtr, bool)> = {
        let mut g = origin.deferred_free.lock().expect("deferred_free");
        if g.is_empty() {
            return;
        }
        std::mem::take(&mut *g)
    };
    if pending.iter().any(|&(_, is_async)| !is_async)
        && HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire)
    {
        flush_pending_cpu_moe();
    }
    for (p, is_async) in pending {
        if p.0.is_null() {
            continue;
        }
        if is_async {
            unsafe { ffi::lk_cuda_free_async(p.0) };
        } else {
            unsafe { ffi::lk_cuda_free_on(origin.device_id, p.0) };
        }
    }
}

static IS_CAPTURING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn pool_capture_begin() {
    IS_CAPTURING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    CAPTURE_USED.with(|c| {
        *c.lock().unwrap() = Some(std::collections::HashSet::new());
    });
}

/// Finish tracking capture allocations and extract every idle pooled buffer
/// whose pointer was baked into the captured CUDA graph so no `Mode::Idle` op,
/// cache entry, or `pool_drain_idle` can alias or free it while the graph lives.
pub fn pool_capture_end() -> Vec<DeviceBuffer> {
    IS_CAPTURING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    let used = CAPTURE_USED.with(|c| c.lock().unwrap().take());
    let Some(used) = used else {
        return Vec::new();
    };
    if used.is_empty() {
        return Vec::new();
    }
    let origin = current_origin_pool();
    let mut pinned = Vec::new();
    let mut pool = origin.pool.lock().unwrap();
    let mut live = origin.live.lock().unwrap();
    for (&class, bufs) in pool.iter_mut() {
        let mut i = 0;
        while i < bufs.len() {
            if used.contains(&(bufs[i].0 as usize)) {
                let raw = bufs.swap_remove(i);
                *live.entry(class).or_insert(0) += 1;
                pinned.push(DeviceBuffer {
                    ptr: raw.0,
                    len: 0,
                    class,
                    device_id: origin.device_id,
                    async_alloc: false,
                    sparse_sel: false,
                    owner: None,
                    origin: Some(Arc::clone(&origin)),
                });
            } else {
                i += 1;
            }
        }
    }
    pinned
}

pub fn pool_live_snapshot() -> HashMap<usize, usize> {
    current_origin_pool().live.lock().unwrap().clone()
}

pub fn pool_high_water_snapshot() -> HashMap<usize, usize> {
    current_origin_pool().high.lock().unwrap().clone()
}

/// Reset the pool high-water mark before a graph warm-up so prefill scratch
/// sizes do not cause `pool_top_up` to pre-allocate hundreds of MiB for decode.
pub fn pool_reset_high_water() {
    let origin = current_origin_pool();
    let live = origin.live.lock().unwrap().clone();
    let mut hw = origin.high.lock().unwrap();
    hw.clear();
    for (k, v) in live {
        if v > 0 {
            hw.insert(k, v);
        }
    }
}

static POOL_DRAIN_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Increment `POOL_DRAIN_EPOCH` whenever a persistent device buffer is freed or
/// reallocated so captured CUDA graphs referencing old addresses are invalidated.
pub fn bump_pool_drain_epoch() {
    POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Monotonic counter incremented whenever `POOL` idle buffers or global CUDA
/// scratch buffers are freed/reallocated. Captured CUDA graphs check this epoch
/// before replaying so a graph can never dereference a freed buffer.
pub fn pool_drain_epoch() -> u64 {
    POOL_DRAIN_EPOCH
        .load(std::sync::atomic::Ordering::Acquire)
        .wrapping_add(unsafe { ffi::lk_cuda_scratch_epoch() })
}

/// Free all idle cached scratch buffers back to CUDA.
pub fn pool_drain_idle() {
    flush_pending_cpu_moe();
    unsafe { ffi::lk_cuda_stream_synchronize() };
    let origin = current_origin_pool();
    drain_origin_deferred(&origin);
    let drained: Vec<RawCudaPtr> = origin
        .pool
        .lock()
        .expect("pool")
        .drain()
        .flat_map(|(_, v)| v)
        .collect();
    if !drained.is_empty() {
        POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for p in drained {
        if !p.0.is_null() {
            unsafe { ffi::lk_cuda_free_on(origin.device_id, p.0) };
        }
    }
}

/// Ensure the thread-local buffer pool has at least `count + slack` FREE
/// buffers for every size class in `needed` before entering CUDA graph capture.
pub fn pool_top_up_for(needed: &HashMap<usize, usize>) -> Result<()> {
    let origin = current_origin_pool();
    drain_origin_deferred(&origin);
    let mut pool = origin.pool.lock().unwrap();
    for (&class, &count) in needed {
        if count == 0 {
            continue;
        }
        let slack = if class >= (512 << 10) { 1 } else { 4 };
        let need = count + slack;
        let entry = pool.entry(class).or_default();
        let missing = need.saturating_sub(entry.len());
        for _ in 0..missing {
            let bytes = class * 4;
            let ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            if ptr.is_null() {
                return Err(EngineError::Backend(format!(
                    "cuda: pool top-up failed for {bytes} bytes"
                )));
            }
            entry.push(RawCudaPtr(ptr));
        }
    }
    Ok(())
}

/// Buffers above this many floats (8 MiB) are allocated exactly and never
/// pooled: retaining 16 MiB prefill buffers wastes hundreds of MiB during decode.
const POOL_MAX_FLOATS: usize = 2 << 20;

fn size_class(len: usize) -> usize {
    len.max(256).next_power_of_two()
}

/// Small uploads go through a pinned arena copied asynchronously on the work
/// stream; a synchronous pageable memcpy would drain the pipeline per call.
const UPLOAD_ASYNC_MAX: usize = 256 << 10;
const UPLOAD_ARENA_BYTES: usize = 16 << 20;

fn bytemuck_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

struct UploadArena {
    ptr: *mut c_void,
    used: usize,
}
unsafe impl Send for UploadArena {}
unsafe impl Sync for UploadArena {}

static UPLOAD_ARENA: Mutex<Option<UploadArena>> = Mutex::new(None);

fn upload_async(data: &[u8], floats: usize) -> Result<DeviceBuffer> {
    let mut guard = UPLOAD_ARENA.lock().expect("upload arena");
    if guard.is_none() {
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ffi::lk_cuda_pinned_alloc(&mut p, UPLOAD_ARENA_BYTES) },
            "upload pinned",
        )?;
        *guard = Some(UploadArena { ptr: p, used: 0 });
    }
    let arena = guard.as_mut().unwrap();
    if arena.used + data.len() > UPLOAD_ARENA_BYTES {
        flush_pending_cpu_moe();
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "upload arena sync",
        )?;
        arena.used = 0;
    }
    let at = arena.used;
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), (arena.ptr as *mut u8).add(at), data.len())
    };
    arena.used = (at + data.len() + 15) & !15;
    let b = DeviceBuffer::alloc(floats)?;
    check(
        unsafe {
            ffi::lk_cuda_memcpy_async(
                b.as_mut_ptr() as *mut c_void,
                (arena.ptr as *const u8).add(at) as *const c_void,
                data.len(),
                1,
            )
        },
        "upload async",
    )?;
    Ok(b)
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

    /// Exact non-pooled device allocation (`class = 0`, freed directly on drop,
    /// never rounded up to a power-of-two size class or counted in `pool_high_water`).
    fn alloc_exact_bytes(bytes: usize) -> Result<Self> {
        let origin = current_origin_pool();
        let dev = origin.device_id;
        drain_origin_deferred(&origin);
        let alloc_bytes = bytes.max(4);
        let mut ptr = unsafe { ffi::lk_cuda_malloc(alloc_bytes) };
        if ptr.is_null() {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            if let Ok(mut g) = UPLOAD_ARENA.lock() {
                if let Some(a) = g.as_mut() {
                    a.used = 0;
                }
            }
            let drained: Vec<RawCudaPtr> = origin
                .pool
                .lock()
                .expect("pool")
                .drain()
                .flat_map(|(_, v)| v)
                .collect();
            if !drained.is_empty() {
                POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            for p in drained {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(dev, p.0) };
                }
            }
            drain_sparse_sel_pool();
            unsafe { ffi::lk_cuda_mempool_trim() };
            ptr = unsafe { ffi::lk_cuda_malloc(alloc_bytes) };
        }
        if ptr.is_null() {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(dev, &mut free, &mut total);
            }
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {alloc_bytes} bytes (free {free} of {total})"
            )));
        }
        Ok(Self {
            ptr,
            len: alloc_bytes.div_ceil(4),
            class: 0,
            device_id: dev,
            async_alloc: false,
            sparse_sel: false,
            owner: None,
            origin: Some(origin),
        })
    }

    fn zeroed_exact_floats(floats: usize) -> Result<Self> {
        let bytes = floats.max(1) * 4;
        let b = Self::alloc_exact_bytes(bytes)?;
        check(
            unsafe { ffi::lk_cuda_memset(b.as_mut_ptr() as *mut c_void, 0, bytes) },
            "memset exact",
        )?;
        Ok(b)
    }

    /// Isolated cross-step small allocation for `CudaSparseSel`:
    /// safe to retain across steps and drop from any thread without polluting
    /// the thread-local pool or pinning `cudaMallocAsync` prefill super-slabs.
    fn alloc_sparse_sel(floats: usize) -> Result<Self> {
        let dev = current_device_id();
        let len = floats.max(1);
        let class = size_class(len);
        const MAX_POOLED_FLOATS: usize = 65536; // 256 KiB cap (covers up to 32 rows x 2048 cells)
        if class <= MAX_POOLED_FLOATS {
            if let Some(raw) = sparse_sel_pool()
                .lock()
                .expect("sparse_sel_pool")
                .get_mut(&(dev, class))
                .and_then(Vec::pop)
            {
                return Ok(Self {
                    ptr: raw.0,
                    len,
                    class,
                    device_id: dev,
                    async_alloc: false,
                    sparse_sel: true,
                    owner: None,
                    origin: None,
                });
            }
            let bytes = class * 4;
            let mut ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            if ptr.is_null() {
                unsafe { ffi::lk_cuda_mempool_trim() };
                ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
            }
            if ptr.is_null() {
                return Err(EngineError::Backend(format!(
                    "cuda: failed to allocate sparse_sel {bytes} bytes"
                )));
            }
            return Ok(Self {
                ptr,
                len,
                class,
                device_id: dev,
                async_alloc: false,
                sparse_sel: true,
                owner: None,
                origin: None,
            });
        }
        Self::alloc_exact_bytes(len * 4)
    }

    /// Take `len` floats from the pool (or the device); the buffer returns
    /// to the pool on drop.
    fn alloc(len: usize) -> Result<Self> {
        let origin = current_origin_pool();
        let dev = origin.device_id;
        drain_origin_deferred(&origin);
        let class = if len > POOL_MAX_FLOATS {
            len
        } else {
            size_class(len)
        };
        if len <= POOL_MAX_FLOATS {
            {
                let mut live = origin.live.lock().expect("live");
                let l = live.entry(class).or_insert(0);
                *l += 1;
                let mut hw = origin.high.lock().expect("high water");
                let h = hw.entry(class).or_insert(0);
                *h = (*h).max(*l);
            }
            let popped = origin
                .pool
                .lock()
                .expect("pool")
                .get_mut(&class)
                .and_then(Vec::pop);
            if let Some(raw) = popped {
                CAPTURE_USED.with(|c| {
                    if let Some(set) = c.lock().unwrap().as_mut() {
                        set.insert(raw.0 as usize);
                    }
                });
                return Ok(Self {
                    ptr: raw.0,
                    len,
                    class,
                    device_id: dev,
                    async_alloc: false,
                    sparse_sel: false,
                    owner: None,
                    origin: Some(origin),
                });
            }
        }
        let bytes = class * 4;
        let large_temp = len > POOL_MAX_FLOATS;
        let mut async_alloc = false;
        let mut ptr = if large_temp {
            let p = unsafe { ffi::lk_cuda_malloc_async(bytes) };
            if !p.is_null() {
                async_alloc = true;
                p
            } else {
                unsafe { ffi::lk_cuda_malloc(bytes) }
            }
        } else {
            unsafe { ffi::lk_cuda_malloc(bytes) }
        };
        if ptr.is_null() {
            // Reclaim idle cached scratch buffers from the thread-local pool, upload arena,
            // and stream-ordered CUDA mempool.
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            if let Ok(mut g) = UPLOAD_ARENA.lock() {
                if let Some(a) = g.as_mut() {
                    a.used = 0;
                }
            }
            let drained: Vec<RawCudaPtr> = origin
                .pool
                .lock()
                .expect("pool")
                .drain()
                .flat_map(|(_, v)| v)
                .collect();
            if !drained.is_empty() {
                POOL_DRAIN_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            for p in drained {
                if !p.0.is_null() {
                    unsafe { ffi::lk_cuda_free_on(dev, p.0) };
                }
            }
            drain_sparse_sel_pool();
            unsafe { ffi::lk_cuda_mempool_trim() };
            ptr = if large_temp {
                let p = unsafe { ffi::lk_cuda_malloc_async(bytes) };
                if !p.is_null() {
                    async_alloc = true;
                    p
                } else {
                    async_alloc = false;
                    unsafe { ffi::lk_cuda_malloc(bytes) }
                }
            } else {
                unsafe { ffi::lk_cuda_malloc(bytes) }
            };
        }
        if ptr.is_null() {
            if len <= POOL_MAX_FLOATS {
                if let Ok(mut live) = origin.live.lock() {
                    if let Some(c) = live.get_mut(&class) {
                        *c = c.saturating_sub(1);
                    }
                }
            }
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(dev, &mut free, &mut total);
            }
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {bytes} bytes (free {free} of {total})"
            )));
        }
        if len <= POOL_MAX_FLOATS {
            CAPTURE_USED.with(|c| {
                if let Some(set) = c.lock().unwrap().as_mut() {
                    set.insert(ptr as usize);
                }
            });
        }
        Ok(Self {
            ptr,
            len,
            class,
            device_id: dev,
            async_alloc,
            sparse_sel: false,
            owner: None,
            origin: Some(origin),
        })
    }

    /// A view of `len` floats starting `offset_bytes` into this buffer; the
    /// view shares the allocation and must not outlive it (it keeps it alive).
    fn view(self: &Arc<Self>, offset_bytes: usize, len: usize) -> Self {
        Self {
            ptr: unsafe { (self.ptr as *mut u8).add(offset_bytes) } as *mut c_void,
            len,
            class: 0,
            device_id: self.device_id,
            async_alloc: false,
            sparse_sel: false,
            owner: Some(Arc::clone(self)),
            origin: None,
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
        if data.len() * 4 <= UPLOAD_ASYNC_MAX {
            return upload_async(bytemuck_bytes(data), data.len());
        }
        let b = Self::alloc(data.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len() * 4) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// Download the raw bytes (packed weights).
    fn to_vec_bytes(&self) -> Result<Vec<u8>> {
        flush_pending_cpu_moe();
        let mut out = vec![0u8; self.len * 4];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, out.len())
            },
            "memcpy d2h bytes",
        )?;
        Ok(out)
    }

    /// Upload i32 values.
    fn from_slice_bytemuck(v: &[i32]) -> Result<Self> {
        if v.len() * 4 <= UPLOAD_ASYNC_MAX {
            return upload_async(bytemuck_bytes(v), v.len());
        }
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
        if data.len() <= UPLOAD_ASYNC_MAX {
            return upload_async(data, data.len().div_ceil(4) + 2);
        }
        let b = Self::alloc(data.len().div_ceil(4) + 2)?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// `n` zeroed 64-bit words (stream-ordered on `g_stream`, never stalls `g_copy_stream`).
    fn zeroed_u64(n: usize) -> Result<Self> {
        let b = Self::alloc(n * 2)?;
        check(
            unsafe { ffi::lk_cuda_memset_async(b.as_mut_ptr() as *mut c_void, 0, n * 8) },
            "memset async",
        )?;
        Ok(b)
    }

    fn to_vec_u64(&self, len: usize) -> Result<Vec<u64>> {
        flush_pending_cpu_moe();
        let mut out = vec![0u64; len];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, len * 8)
            },
            "memcpy d2h u64",
        )?;
        Ok(out)
    }

    fn to_vec(&self, len: usize) -> Result<Vec<f32>> {
        flush_pending_cpu_moe();
        let mut out = vec![0f32; len];
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(out.as_mut_ptr() as *mut _, self.ptr, len * 4)
            },
            "memcpy d2h",
        )?;
        Ok(out)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.owner.is_some() {
            return;
        }
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        let capturing = IS_CAPTURING.load(std::sync::atomic::Ordering::Acquire) > 0;
        if self.sparse_sel {
            let key = (self.device_id, self.class);
            let mut pool = sparse_sel_pool().lock().expect("sparse_sel_pool");
            let entry = pool.entry(key).or_default();
            if capturing || entry.len() < 128 {
                entry.push(RawCudaPtr(ptr));
                return;
            }
            drop(pool);
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
            return;
        }
        if self.async_alloc {
            if capturing {
                let target = self
                    .origin
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(current_origin_pool);
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), true));
                    return;
                };
            }
            if let Some(ref origin) = self.origin {
                if std::thread::current().id() != origin.owner_tid {
                    if let Ok(mut def) = origin.deferred_free.lock() {
                        def.push((RawCudaPtr(ptr), true));
                        return;
                    }
                }
            }
            unsafe { ffi::lk_cuda_free_async(ptr) };
            return;
        }
        let class = self.class;
        if class == 0 || class > POOL_MAX_FLOATS {
            if capturing {
                let target = self
                    .origin
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(current_origin_pool);
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                };
            }
            if let Some(ref origin) = self.origin {
                if std::thread::current().id() != origin.owner_tid {
                    if let Ok(mut def) = origin.deferred_free.lock() {
                        def.push((RawCudaPtr(ptr), false));
                        return;
                    }
                }
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
            return;
        }
        if let Some(ref origin) = self.origin {
            if let Ok(mut live) = origin.live.lock() {
                if let Some(c) = live.get_mut(&class) {
                    *c = c.saturating_sub(1);
                }
            }
            let cap = ((64usize << 20) / (class * 4)).clamp(4, 4096);
            if let Ok(mut pool) = origin.pool.lock() {
                let entry = pool.entry(class).or_default();
                if capturing || entry.len() < cap {
                    entry.push(RawCudaPtr(ptr));
                    return;
                }
            }
            if capturing || std::thread::current().id() != origin.owner_tid {
                if let Ok(mut def) = origin.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                }
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(origin.device_id, ptr) };
        } else {
            if capturing {
                let target = current_origin_pool();
                if let Ok(mut def) = target.deferred_free.lock() {
                    def.push((RawCudaPtr(ptr), false));
                    return;
                };
            }
            if HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
                flush_pending_cpu_moe();
            }
            unsafe { ffi::lk_cuda_free_on(self.device_id, ptr) };
        }
    }
}

enum CudaWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Small F32 metadata kept on host (e.g. per-expert NVFP4 scales) so we
    /// avoid 20k tiny GPU allocations and per-expert D2H syncs.
    HostF32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Packed {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: Arc<DeviceBuffer>,
    },
    /// Q8_0 dense weight in the 144-byte 4-block group layout (decode GEMV).
    PackedQ8R {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    /// Packed rows kept in host memory (experts, the PLE / Engram table);
    /// every use uploads just the rows it needs.
    HostPacked {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: bytes::Bytes,
    },
    /// Exact BF16 weight matrix stored as raw `u16` (`[rows, cols]`), halving
    /// router VRAM and bandwidth with bit-identical FP32 math.
    Bf16 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
}

fn read_expert_scales(w: &CudaWeight) -> Result<[f32; 4]> {
    match w {
        CudaWeight::HostF32 { data, .. } => Ok([
            data.first().copied().unwrap_or(1.0),
            data.get(1).copied().unwrap_or(1.0),
            data.get(2).copied().unwrap_or(1.0),
            data.get(3).copied().unwrap_or(0.0),
        ]),
        CudaWeight::F32 { data, .. } => {
            let v = data.to_vec(4)?;
            Ok([v[0], v[1], v[2], v[3]])
        }
        _ => Ok([1.0, 1.0, 1.0, 0.0]),
    }
}

/// Quantize a large BF16 matrix `[rows, cols]` (`cols % 32 == 0`) to Q8_0 in
/// parallel on the CPU. Cuts `output` (`lm_head`) VRAM by 3.8x vs F32 and
/// matches Basalt's Q8_0 head rounding.
fn quantize_bf16_to_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let nb = cols / 32;
    let row_bytes_out = nb * 34;
    let row_bytes_in = cols * 2;
    let mut out = vec![0u8; rows * row_bytes_out];
    out.par_chunks_mut(row_bytes_out)
        .enumerate()
        .for_each(|(r, dst)| {
            let row_in = &src[r * row_bytes_in..(r + 1) * row_bytes_in];
            for b in 0..nb {
                let mut vals = [0f32; 32];
                let mut amax = 0f32;
                let base = b * 64;
                for i in 0..32 {
                    let bits = u16::from_le_bytes([row_in[base + 2 * i], row_in[base + 2 * i + 1]]);
                    let v = f32::from_bits((bits as u32) << 16);
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let out_b = &mut dst[b * 34..(b + 1) * 34];
                out_b[0..2].copy_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                for i in 0..32 {
                    out_b[2 + i] = (vals[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        });
    out
}

/// Precomputed exact E4M3 -> f32 LUT (bit-identical to `gguf::dequant`).
fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0f32; 256];
        let mut src = [0u8; 256];
        for (i, b) in src.iter_mut().enumerate() {
            *b = i as u8;
        }
        gguf::dequant::dequantize_into(QuantType::E4M3, &src, &mut table).expect("e4m3 lut init");
        table
    })
}

/// Dequantize table rows on the host (small gathers from packed or
/// host-resident tables). Deduplicates and sorts unique row indices in
/// ascending offset order before paging/dequantizing so large SSD-backed
/// Engram tables (e.g. DeepSeek-V4.1 196.6B) fault sequentially rather than
/// randomly and never dequantize the same row twice.
///
/// For `QuantType::E4M3` (the 59 GiB Hy4 Engram table), ALWAYS runs single-
/// threaded via the prefetching C/AVX2 LUT kernel (or Rust LUT fallback) even
/// for large prefill chunks: waking Rayon's threads onto cores held by
/// `NumaExpertPool`'s 100 ms spin-wait causes severe CFS preemption stalls.
fn gather_rows_host(
    src: &[u8],
    dtype: QuantType,
    ids: &[u32],
    hidden: usize,
    prefix: &str,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let mut rows = vec![0f32; ids.len() * hidden];
    if ids.is_empty() {
        return Ok(rows);
    }
    let (bs, bpb) = (dtype.block_size(), dtype.bytes_per_block().unwrap());
    let row_bytes = (hidden / bs) * bpb;
    let max_id = ids.iter().copied().max().unwrap_or(0) as usize;
    if (max_id + 1) * row_bytes > src.len() {
        return Err(EngineError::Backend(format!(
            "{prefix} row {max_id} out of bounds (table {} bytes)",
            src.len()
        )));
    }

    // Sort (row_id, original_position) ascending by row_id to coalesce duplicates
    // and access mmap pages in monotonically increasing file-offset order.
    let mut order: Vec<(u32, usize)> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    order.sort_unstable_by_key(|&(id, _)| id);

    // Collect unique sorted row IDs + their span in `order`.
    let mut unique: Vec<(u32, usize, usize)> = Vec::with_capacity(order.len());
    let mut idx = 0usize;
    while idx < order.len() {
        let id = order[idx].0;
        let start = idx;
        while idx < order.len() && order[idx].0 == id {
            idx += 1;
        }
        unique.push((id, start, idx));
    }

    // Advise sequential/async read-ahead in ascending offset order for larger batches.
    #[cfg(target_os = "linux")]
    if unique.len() >= 16 && row_bytes > 0 {
        let base = src.as_ptr() as usize;
        for &(id, _, _) in &unique {
            let off = id as usize * row_bytes;
            if off + row_bytes <= src.len() {
                let page_start = (base + off) & !4095usize;
                let page_end = (base + off + row_bytes + 4095usize) & !4095usize;
                unsafe {
                    libc::madvise(
                        page_start as *mut libc::c_void,
                        page_end - page_start,
                        libc::MADV_WILLNEED,
                    );
                }
            }
        }
    }

    if dtype == QuantType::E4M3 {
        #[cfg(target_arch = "x86_64")]
        if kernels_c::c_kernels_enabled() && row_bytes == hidden {
            if unique.len() == ids.len() && unique.len() < 16 {
                // Small all-unique decode gather: call C/AVX2 kernel directly with zero extra allocs.
                // SAFETY: bounds checked above and `c_kernels_enabled()` checks AVX2+FMA.
                unsafe {
                    kernels_c::gather_e4m3_rows(src, ids, hidden, &mut rows);
                }
            } else {
                let unique_ids: Vec<u32> = unique.iter().map(|&(id, _, _)| id).collect();
                let mut uniq_buf = vec![0f32; unique_ids.len() * hidden];
                if unique_ids.len() <= 8192 {
                    // SAFETY: bounds checked above and `c_kernels_enabled()` checks AVX2+FMA.
                    unsafe {
                        kernels_c::gather_e4m3_rows(src, &unique_ids, hidden, &mut uniq_buf);
                    }
                } else {
                    const CHUNK_ROWS: usize = 1024;
                    uniq_buf
                        .par_chunks_mut(CHUNK_ROWS * hidden)
                        .zip(unique_ids.par_chunks(CHUNK_ROWS))
                        .for_each(|(dst_chunk, id_chunk)| unsafe {
                            kernels_c::gather_e4m3_rows(src, id_chunk, hidden, dst_chunk);
                        });
                }
                for (ui, &(_, s, e)) in unique.iter().enumerate() {
                    let decoded = &uniq_buf[ui * hidden..(ui + 1) * hidden];
                    for &(_, orig) in &order[s..e] {
                        rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(decoded);
                    }
                }
            }
            return Ok(rows);
        }
        let lut = e4m3_lut();
        let mut tmp = vec![0f32; hidden];
        for &(id, s, e) in &unique {
            let start = id as usize * row_bytes;
            let slice = &src[start..start + row_bytes];
            for (d, &b) in tmp.iter_mut().zip(slice.iter()) {
                *d = lut[b as usize];
            }
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(&tmp);
            }
        }
        return Ok(rows);
    }

    if unique.len() > 512 {
        let mut uniq_buf = vec![0f32; unique.len() * hidden];
        uniq_buf
            .par_chunks_mut(hidden)
            .zip(unique.par_iter())
            .try_for_each(|(dst, &(id, _, _))| {
                let start = id as usize * row_bytes;
                let slice = &src[start..start + row_bytes];
                gguf::dequant::dequantize_into(dtype, slice, dst)
                    .map_err(|e| EngineError::Backend(format!("{prefix} row {id}: {e}")))
            })?;
        for (ui, &(_, s, e)) in unique.iter().enumerate() {
            let decoded = &uniq_buf[ui * hidden..(ui + 1) * hidden];
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(decoded);
            }
        }
    } else {
        let mut tmp = vec![0f32; hidden];
        for &(id, s, e) in &unique {
            let start = id as usize * row_bytes;
            let slice = &src[start..start + row_bytes];
            gguf::dequant::dequantize_into(dtype, slice, &mut tmp)
                .map_err(|e| EngineError::Backend(format!("{prefix} row {id}: {e}")))?;
            for &(_, orig) in &order[s..e] {
                rows[orig * hidden..(orig + 1) * hidden].copy_from_slice(&tmp);
            }
        }
    }
    Ok(rows)
}

fn parse_env_bool(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .and_then(|v| parse_env_bool(&v))
        .unwrap_or(default)
}

/// The PLE n-gram table (20 GB, 16 rows read per token) always stays on the
/// host; experts and `token_embd` (376 MiB Q8_0, only a few rows gathered per
/// step) stay on host when `host_experts` is set (`LK_GPU_EMBD=1` or >=88 GiB
/// VRAM auto-placement keeps `token_embd` on GPU).
fn is_host_weight(prefix: &str, host_experts: bool, gpu_embd: bool) -> bool {
    prefix.ends_with("ple_table")
        || prefix == "per_layer_token_embd"
        || (host_experts
            && (prefix.contains(".mlp.experts.")
                || prefix.contains(".experts.")
                || (!gpu_embd && prefix == "token_embd")))
}

impl CudaWeight {
    fn rows(&self) -> usize {
        match self {
            CudaWeight::F32 { rows, .. }
            | CudaWeight::HostF32 { rows, .. }
            | CudaWeight::Packed { rows, .. }
            | CudaWeight::PackedQ8R { rows, .. }
            | CudaWeight::HostPacked { rows, .. }
            | CudaWeight::Bf16 { rows, .. } => *rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            CudaWeight::F32 { cols, .. }
            | CudaWeight::HostF32 { cols, .. }
            | CudaWeight::Packed { cols, .. }
            | CudaWeight::PackedQ8R { cols, .. }
            | CudaWeight::HostPacked { cols, .. }
            | CudaWeight::Bf16 { cols, .. } => *cols,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvStorage {
    /// Full FP32 rows (`row_len * 4` bytes).
    F32,
    /// FP16 rows (`row_len * 2` bytes).
    F16,
    /// Grouped-64 symmetric INT8 MLA rows: `[kv_lora i8 | (kv_lora/64) f32 | rope f16]`.
    MlaInt8 { kv_lora: usize, rope: usize },
    /// Grouped-64 symmetric INT8 standard K/V rows: `[row_len i8 | (row_len/64) f32]`, 16B aligned.
    StdInt8,
}

impl KvStorage {
    fn row_bytes(self, row_len: usize) -> usize {
        match self {
            KvStorage::F32 => row_len * 4,
            KvStorage::F16 => row_len * 2,
            KvStorage::MlaInt8 { kv_lora, rope } => kv_lora + (kv_lora / 64) * 4 + rope * 2,
            KvStorage::StdInt8 => (row_len + (row_len / 64) * 2).div_ceil(16) * 16,
        }
    }

    fn row_floats(self, row_len: usize) -> usize {
        self.row_bytes(row_len).div_ceil(4)
    }

    fn mla_mode_id(self) -> i32 {
        match self {
            KvStorage::F32 => 0,
            KvStorage::F16 => 1,
            KvStorage::MlaInt8 { .. } => 2,
            KvStorage::StdInt8 => 0,
        }
    }
}

/// Per-sequence sliding-window ring pool for SWA layers (e.g. Hy4-flash's 30
/// SWA-512 layers). Grows lazily by sequence count so single-stream uses only
/// 1 sequence's ring (~1.6 MiB/layer) instead of a full 262k-token page pool.
struct SwaRingState {
    window: usize,
    ring_cap: usize,
    row_floats: usize,
    cap_seqs: usize,
    seq_to_slot: HashMap<u64, usize>,
    free_slots: Vec<usize>,
    buf: DeviceBuffer,
}

impl SwaRingState {
    fn new(window: usize, ring_cap: usize, row_floats: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let total = cap_seqs * ring_cap * row_floats;
        let buf = DeviceBuffer::zeroed(total)?;
        Ok(Self {
            window,
            ring_cap,
            row_floats,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            buf,
        })
    }

    fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        // Grow pool by doubling capacity and copying live sequence rings on-stream.
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_floats = old_cap * self.ring_cap * self.row_floats;
        let new_floats = new_cap * self.ring_cap * self.row_floats;
        let new_buf = DeviceBuffer::zeroed(new_floats)?;
        check(
            unsafe { ffi::lk_copy_f32(self.buf.as_ptr(), new_buf.as_mut_ptr(), old_floats) },
            "swa ring grow copy",
        )?;
        self.buf = new_buf;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Tail-window snapshot of all SWA ring layers for one cached prompt prefix.
struct SwaSnapshot {
    prefix_key: u128,
    prefix_tokens: usize,
    /// Per SWA layer: `(layer_prefix, saved_rows, row_bytes, DeviceBuffer)` storing
    /// the tail `[prefix_tokens - saved_rows .. prefix_tokens)` rows in logical order.
    layers: Vec<(String, usize, usize, DeviceBuffer)>,
}

/// Adaptive estimator for decode/verify & prefill CPU vs dual-GPU PCIe hybrid miss splitting.
struct DecodeSplitTracker {
    cpu_us_per_exp: f32,
    cpu_us_per_pair: f32,
    /// Large-batch prefill (`m > 64`) CPU cost model (8-wide AVX2 amortized over many experts).
    prefill_cpu_us_per_exp: f32,
    prefill_cpu_us_per_pair: f32,
    /// Estimated GPU-resident TC expert duration (µs) for asymmetric GPU0/GPU1 load balancing.
    res_tc_us: f32,
    pcie_us_pinned: f32,
    pcie_us_unpinned: f32,
    /// Unpinned GPU1 (`peer_dev`) decode/verify staging (`fast_stage_memcpy_nt` + Gen3 x16 DMA).
    peer_unpinned_us: f32,
}

impl Default for DecodeSplitTracker {
    fn default() -> Self {
        Self {
            cpu_us_per_exp: 32.0,
            cpu_us_per_pair: 14.0,
            prefill_cpu_us_per_exp: 80.0,
            prefill_cpu_us_per_pair: 4.5,
            // Batched direct NVFP4 TC runs all resident experts in 2 launches (~18us/exp).
            res_tc_us: 18.0,
            // Direct zero-copy Gen3 x16 DMA (~3.80 MiB / 11.5 GB/s ≈ 330 µs) when `--pin-experts` is set.
            pcie_us_pinned: 320.0,
            // Unpinned host RAM -> pinned staging memcpy + Gen3 x16 DMA (dynamically refined by observe_tc_host).
            pcie_us_unpinned: 950.0,
            peer_unpinned_us: 580.0,
        }
    }
}

impl DecodeSplitTracker {
    /// Choose how many of the largest-`m_e` missed experts (sorted descending by
    /// member count) should stream to Dual-GPU TC prefill (`m > 16`) and which GPU
    /// (`false` = GPU0, `true` = GPU1 peer) each offloaded expert goes to, minimizing
    /// `max(T_cpu, T_gpu0, T_gpu1)` while accounting for asymmetric GPU0/GPU1 resident TC load.
    #[allow(clippy::too_many_arguments)]
    fn choose_tc_prefill_split(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        res_tc_gpu0: usize,
        res_tc_gpu1: usize,
        n_links: usize,
        host_pinned: bool,
        out_to_peer: &mut Vec<bool>,
    ) -> usize {
        out_to_peer.clear();
        let n_miss = miss_lens_desc.len();
        if m <= 16 || n_miss < 2 || n_links == 0 {
            return 0;
        }
        // Keep decode & mixed decode+prefill steps (`m <= 64`) on zero-copy doorbell
        // `pipelined_cpu` so TC prefill never stalls GPU0's `g_stream` behind PCIe DMA!
        if m <= 64 {
            return 0;
        }
        // Only offload heavy experts (`m_e >= 12`) where GPU TC amortizes FP16 dequant+GEMM.
        let eligible = miss_lens_desc.iter().take_while(|&&len| len >= 12).count();
        if eligible == 0 {
            return 0;
        }
        let pcie_unit = if host_pinned {
            self.pcie_us_pinned
        } else {
            self.pcie_us_unpinned
        };
        let exp_cost = |len: usize| -> f32 {
            if m > 64 {
                self.prefill_cpu_us_per_exp + self.prefill_cpu_us_per_pair * (len as f32)
            } else {
                let passes = len.div_ceil(8) as f32;
                self.cpu_us_per_exp * passes + self.cpu_us_per_pair * (len as f32)
            }
        };
        let mut rem_cpu: f32 = miss_lens_desc.iter().map(|&l| exp_cost(l)).sum();
        let res_unit = self.res_tc_us * (1.0 + (m as f32) / 3072.0);
        let mut gpu0_t = (res_tc_gpu0 as f32) * res_unit;
        let mut gpu1_t = if n_links >= 2 {
            (res_tc_gpu1 as f32) * res_unit
        } else {
            0.0
        };
        let base_gpu = gpu0_t.max(gpu1_t);
        if rem_cpu <= base_gpu + pcie_unit * 0.5 {
            return 0;
        }
        let mut k_tc = 0usize;
        while k_tc < eligible {
            let cur = rem_cpu.max(gpu0_t.max(gpu1_t));
            let to_peer = n_links >= 2 && gpu1_t < gpu0_t;
            let next_g0 = if to_peer { gpu0_t } else { gpu0_t + pcie_unit };
            let next_g1 = if to_peer { gpu1_t + pcie_unit } else { gpu1_t };
            let next_cpu = (rem_cpu - exp_cost(miss_lens_desc[k_tc])).max(0.0);
            let next = next_cpu.max(next_g0.max(next_g1));
            if next + 25.0 < cur {
                out_to_peer.push(to_peer);
                gpu0_t = next_g0;
                gpu1_t = next_g1;
                rem_cpu = next_cpu;
                k_tc += 1;
            } else {
                break;
            }
        }
        k_tc
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_tc_host(
        &mut self,
        m: usize,
        host_g0: usize,
        host_g1: usize,
        res_g0: usize,
        res_g1: usize,
        host_pinned: bool,
        us: u64,
    ) {
        let max_host = host_g0.max(host_g1);
        if max_host < 2 || us == 0 || us > 2_000_000 {
            return;
        }
        // When `host_pinned`, `run_tc_prefill_pipeline` launches zero-copy async DMA +
        // compute on `g_stream` and returns in ~2ms CPU time without syncing; do NOT
        // let host enqueue time poison `pcie_us_pinned` (keep calibrated Gen3 x16 DMA ~360us).
        if host_pinned {
            return;
        }
        let busier_res = if host_g1 >= host_g0 { res_g1 } else { res_g0 };
        let res_unit = self.res_tc_us * (1.0 + (m as f32) / 3072.0);
        let est_res_us = (busier_res as f32) * res_unit;
        let host_us = ((us as f32) - est_res_us).max((us as f32) * 0.4);
        let per_link = host_us / (max_host as f32);
        let alpha = 0.12f32;
        self.pcie_us_unpinned =
            (self.pcie_us_unpinned * (1.0 - alpha) + per_link * alpha).clamp(350.0, 2500.0);
    }

    fn observe_prefill_cpu(&mut self, n_exp: usize, n_pairs: usize, actual_us: u64) {
        if n_exp < 8 || n_pairs == 0 || actual_us == 0 || actual_us > 2_000_000 {
            return;
        }
        let pred = (self.prefill_cpu_us_per_exp * (n_exp as f32)
            + self.prefill_cpu_us_per_pair * (n_pairs as f32))
            .max(1.0);
        let ratio = ((actual_us as f32) / pred).clamp(0.5, 2.0);
        let alpha = 0.12f32;
        let scale = 1.0 - alpha + alpha * ratio;
        self.prefill_cpu_us_per_exp = (self.prefill_cpu_us_per_exp * scale).clamp(25.0, 250.0);
        self.prefill_cpu_us_per_pair = (self.prefill_cpu_us_per_pair * scale).clamp(1.0, 20.0);
    }

    /// Choose how many of the largest-`m_e` missed experts (sorted descending by
    /// member count) should stream over PCIe across `n_links` GPUs to minimize
    /// `max(cpu_us, pcie_us)`.
    fn choose_k_pcie(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        n_links: usize,
        host_pinned: bool,
    ) -> usize {
        let n_miss = miss_lens_desc.len();
        // Keep mixed decode+prefill steps (`m >= 12`) 100% on zero-copy doorbell `pipelined_cpu`
        // so `dec_pcie` never blocks the next layer's attention behind synchronous `g_stream` DMA!
        if m >= 12 || n_miss < 2 || n_links == 0 || !host_pinned {
            return 0;
        }
        let pcie_unit = self.pcie_us_pinned;
        let total_pairs: usize = miss_lens_desc.iter().sum();
        let est_cpu = |e: usize, p: usize| -> f32 {
            if e == 0 {
                0.0
            } else {
                self.cpu_us_per_exp * (e as f32) + self.cpu_us_per_pair * (p as f32)
            }
        };
        // Only split heavy multi-stream decode misses onto `g_stream` PCIe when CPU miss
        // work genuinely dominates `g_stream` overlap (`est_cpu > 3.5 * pcie_unit`).
        if est_cpu(n_miss, total_pairs) <= pcie_unit * 3.50 {
            return 0;
        }
        let mut k_pcie = 0usize;
        let mut cpu_exp = n_miss;
        let mut cpu_pairs = total_pairs;
        let max_pcie = (n_links * 2).min(n_miss);
        let est_pcie = |k: usize| -> f32 {
            if k == 0 {
                0.0
            } else {
                (k.div_ceil(n_links) as f32) * pcie_unit
            }
        };
        while k_pcie < max_pcie {
            let cur = est_cpu(cpu_exp, cpu_pairs).max(est_pcie(k_pcie));
            let step = n_links.min(max_pcie - k_pcie);
            let removed_pairs: usize = miss_lens_desc[k_pcie..k_pcie + step].iter().sum();
            let next_cpu = est_cpu(cpu_exp - step, cpu_pairs - removed_pairs);
            let next_pcie = est_pcie(k_pcie + step);
            let next = next_cpu.max(next_pcie);
            if next + 25.0 < cur {
                k_pcie += step;
                cpu_exp -= step;
                cpu_pairs -= removed_pairs;
            } else {
                break;
            }
        }
        k_pcie
    }

    /// Choose how many of the heaviest-`m_e` missed experts (`1..=2`) to offload
    /// exclusively to GPU1 (`peer_dev`) via unpinned AVX2-NT pinned staging during
    /// decode/verify (`m <= 32`) when `--pin-experts` is NOT set and the opt-in
    /// `LK_UNPINNED_PEER_SPLIT=1` flag is enabled. Disabled by default because
    /// staging 3.80 MiB host blobs competes with the 40-core `NumaExpertPool` for
    /// DDR4 bandwidth on dual-socket Xeon systems.
    fn choose_k_peer_unpinned(
        &self,
        m: usize,
        miss_lens_desc: &[usize],
        peer_res_experts: usize,
    ) -> usize {
        let n_miss = miss_lens_desc.len();
        if m == 0 || m > 32 || n_miss < 4 {
            return 0;
        }
        let total_pairs: usize = miss_lens_desc.iter().sum();
        let est_cpu = |e: usize, p: usize| -> f32 {
            if e == 0 {
                0.0
            } else {
                self.cpu_us_per_exp * (e as f32) + self.cpu_us_per_pair * (p as f32)
            }
        };
        let gpu1_base = (peer_res_experts as f32) * 16.0 + 60.0;
        if est_cpu(n_miss, total_pairs) <= gpu1_base + self.peer_unpinned_us + 200.0 {
            return 0;
        }
        let mut k_peer = 0usize;
        let mut cpu_exp = n_miss;
        let mut cpu_pairs = total_pairs;
        let max_peer = 2usize.min(n_miss - 1);
        while k_peer < max_peer {
            let cur = est_cpu(cpu_exp, cpu_pairs)
                .max(gpu1_base + (k_peer as f32) * self.peer_unpinned_us);
            let removed = miss_lens_desc[k_peer];
            let next_cpu = est_cpu(cpu_exp - 1, cpu_pairs - removed);
            let next_gpu1 = gpu1_base + ((k_peer + 1) as f32) * self.peer_unpinned_us;
            let next = next_cpu.max(next_gpu1);
            if next + 80.0 < cur {
                k_peer += 1;
                cpu_exp -= 1;
                cpu_pairs -= removed;
            } else {
                break;
            }
        }
        k_peer
    }

    fn observe_cpu(&mut self, n_exp: usize, n_pairs: usize, actual_us: u64) {
        if n_exp == 0 || n_pairs == 0 || actual_us == 0 || actual_us > 10_000 {
            return;
        }
        let pred = (self.cpu_us_per_exp * (n_exp as f32) + self.cpu_us_per_pair * (n_pairs as f32))
            .max(1.0);
        let ratio = ((actual_us as f32) / pred).clamp(0.7, 1.4);
        let alpha = 0.04f32;
        self.cpu_us_per_exp =
            (self.cpu_us_per_exp * (1.0 - alpha + alpha * ratio)).clamp(15.0, 80.0);
        self.cpu_us_per_pair =
            (self.cpu_us_per_pair * (1.0 - alpha + alpha * ratio)).clamp(6.0, 35.0);
    }
}

/// Per-sequence 16-row mod-16 FP32 staging pool for Hy4 incremental indexer
/// partial 4-token groups (16 KB per active sequence per sparse layer).
struct IdxStageState {
    row_floats: usize, // 2 * idx_dim
    cap_seqs: usize,
    seq_to_slot: HashMap<u64, usize>,
    free_slots: Vec<usize>,
    buf: DeviceBuffer,
}

const IDX_STAGE_ROWS: usize = 16;

impl IdxStageState {
    fn new(row_floats: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let buf = DeviceBuffer::zeroed(cap_seqs * IDX_STAGE_ROWS * row_floats)?;
        Ok(Self {
            row_floats,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            buf,
        })
    }

    fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_floats = old_cap * IDX_STAGE_ROWS * self.row_floats;
        let new_floats = new_cap * IDX_STAGE_ROWS * self.row_floats;
        let new_buf = DeviceBuffer::zeroed(new_floats)?;
        check(
            unsafe { ffi::lk_copy_f32(self.buf.as_ptr(), new_buf.as_mut_ptr(), old_floats) },
            "idx stage grow copy",
        )?;
        self.buf = new_buf;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Shared GPU-resident expanded sparse KV cell list (`[n_rows, max_sel]` + `[n_rows]`),
/// shared between `pending_mla_sel` and zero-sync DFly2 `SparseSelectionDevice` handles.
struct CudaSparseSel {
    d_sel: DeviceBuffer,
    d_nsel: DeviceBuffer,
    max_sel: usize,
    n_rows: usize,
}

/// GPU-resident expanded sparse cell selection staged by
/// `hy4_indexer_paged_select_device` and consumed once by `mla_attention`.
struct PendingMlaSel {
    sel: Arc<CudaSparseSel>,
}

/// Compact paged FP16 pooled-key cache for one Hy4 sparse indexer layer:
/// stores ONLY completed `kpool`-token pooled keys (`pools_per_block = block_size / kpool`
/// per KV block -> 16x smaller than raw FP32 [val|gate] cache = 192 MiB total at 262k).
struct Hy4IdxPoolLayer {
    num_blocks: usize,
    block_size: usize,
    kpool: usize,
    pools_per_block: usize,
    idx_dim: usize,
    /// Paged FP16 pooled keys `[num_blocks * pools_per_block * idx_dim / 2]` f32 words.
    pool_f16: DeviceBuffer,
    stage: Mutex<IdxStageState>,
}

/// Per-sequence mod-`block_size` FP32 raw-key + position staging ring for Qwen4 QSA layers.
struct QsaStageState {
    block_size: usize,
    idx_dim: usize,
    cap_seqs: usize,
    seq_to_slot: HashMap<u64, usize>,
    free_slots: Vec<usize>,
    raw_k: DeviceBuffer,
    raw_pos: DeviceBuffer,
}

impl QsaStageState {
    fn new(block_size: usize, idx_dim: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let raw_k = DeviceBuffer::zeroed(cap_seqs * block_size * idx_dim)?;
        let raw_pos = DeviceBuffer::zeroed(cap_seqs * block_size)?;
        Ok(Self {
            block_size,
            idx_dim,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            raw_k,
            raw_pos,
        })
    }

    fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_k = old_cap * self.block_size * self.idx_dim;
        let new_k = new_cap * self.block_size * self.idx_dim;
        let new_raw_k = DeviceBuffer::zeroed(new_k)?;
        check(
            unsafe { ffi::lk_copy_f32(self.raw_k.as_ptr(), new_raw_k.as_mut_ptr(), old_k) },
            "qsa stage k grow",
        )?;
        let old_p = old_cap * self.block_size;
        let new_p = new_cap * self.block_size;
        let new_raw_pos = DeviceBuffer::zeroed(new_p)?;
        check(
            unsafe { ffi::lk_copy_f32(self.raw_pos.as_ptr(), new_raw_pos.as_mut_ptr(), old_p) },
            "qsa stage pos grow",
        )?;
        self.raw_k = new_raw_k;
        self.raw_pos = new_raw_pos;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Paged FP32 pooled-key cache for one Qwen4 QSA layer: stores `block_size / kpool`
/// completed pooled keys per KV block (32 MiB/layer at 262,144 tokens, 320 MiB total).
struct QsaPoolLayer {
    num_blocks: usize,
    block_size: usize,
    kpool: usize,
    pools_per_block: usize,
    idx_dim: usize,
    pooled: DeviceBuffer,
    stage: Mutex<QsaStageState>,
}

/// Sub-allocator for permanent model weights: packs small/medium tensors into
/// 64 MiB aligned device chunks using first-fit across open chunks so neither
/// power-of-two `size_class` rounding, CUDA's 2 MiB VMM page granularity, nor
/// chunk-tail fragmentation wastes VRAM.
#[derive(Default)]
struct WeightArena {
    chunks: Vec<(Arc<DeviceBuffer>, usize, usize)>, // (chunk, used_bytes, cap_bytes)
}

impl WeightArena {
    const CHUNK_BYTES: usize = 64 << 20;
    const SUBALLOC_MAX: usize = 32 << 20;

    fn upload_bytes(&mut self, data: &[u8], slack_bytes: usize) -> Result<DeviceBuffer> {
        let total = data.len() + slack_bytes;
        let need = (total + 255) & !255;
        if need > Self::SUBALLOC_MAX {
            let b = DeviceBuffer::alloc_exact_bytes(total)?;
            check(
                unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
                "weight h2d",
            )?;
            return Ok(b);
        }
        let idx = if let Some(i) = self
            .chunks
            .iter()
            .position(|(_, used, cap)| *used + need <= *cap)
        {
            i
        } else {
            let chunk = Arc::new(DeviceBuffer::alloc_exact_bytes(Self::CHUNK_BYTES)?);
            self.chunks.push((chunk, 0, Self::CHUNK_BYTES));
            self.chunks.len() - 1
        };
        let (chunk, used, _) = &mut self.chunks[idx];
        let off = *used;
        *used += need;
        let view = chunk.view(off, total.div_ceil(4));
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(view.ptr, data.as_ptr() as *const _, data.len()) },
            "weight arena h2d",
        )?;
        Ok(view)
    }

    fn upload_f32(&mut self, data: &[f32]) -> Result<DeviceBuffer> {
        self.upload_bytes(bytemuck_bytes(data), 0)
    }
}

/// Reusable GPU scratch buffers shared across all QSA/INT8 attention layers (pre-allocated
/// during Idle/Warming so CUDA graph capture performs zero allocations).
#[derive(Default)]
struct QsaScratch {
    scores: Option<DeviceBuffer>,
    sel_slots: Option<DeviceBuffer>,
    n_sel: Option<DeviceBuffer>,
    split_k: Option<DeviceBuffer>,
}

impl QsaScratch {
    fn ensure_buf(slot: &mut Option<DeviceBuffer>, need: usize) -> Result<*mut f32> {
        let realloc = slot.as_ref().is_none_or(|b| b.len < need);
        if realloc {
            *slot = Some(DeviceBuffer::alloc(need.max(1))?);
            bump_pool_drain_epoch();
        }
        Ok(slot.as_mut().unwrap().as_mut_ptr())
    }
}

struct CudaKvLayer {
    block_size: usize,
    num_blocks: usize,
    num_kv_heads: usize,
    head_dim: usize,
    storage: KvStorage,
    k: DeviceBuffer,
    /// Optional per-sequence ring buffer for sliding-window layers (`k` is a 1-float stub).
    ring: Option<Mutex<SwaRingState>>,
    /// Allocated lazily on first standard (non-MLA) attention use so MLA and
    /// indexer caches do not waste 50% of KV VRAM on an unused V buffer.
    v: Mutex<Option<DeviceBuffer>>,
}

impl CudaKvLayer {
    fn row_floats(&self) -> usize {
        self.storage.row_floats(self.num_kv_heads * self.head_dim)
    }

    fn ensure_v(&self) -> Result<*mut f32> {
        let mut guard = self.v.lock().expect("kv v");
        if guard.is_none() {
            let n = self.num_blocks * self.block_size * self.row_floats();
            let buf = DeviceBuffer::zeroed_exact_floats(n)?;
            *guard = Some(buf);
        }
        Ok(guard.as_mut().unwrap().as_mut_ptr())
    }

    fn v_ptr_opt(&self) -> *mut f32 {
        self.v
            .lock()
            .expect("kv v")
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr())
    }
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
    /// Experts that are not GPU-resident are computed by the CPU cores from
    /// page-locked RAM (in parallel with the GPU) instead of being streamed
    /// over PCIe. Wins when the CPU runs at full clock and many streams
    /// share the step; loses on a power-limited CPU.
    pub cpu_experts: bool,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            packed: true,
            gemm_threshold: 8,
            host_experts: false,
            disable_graphs: std::env::var_os("LK_CUDA_NO_GRAPHS").is_some(),
            cpu_experts: false,
        }
    }
}

/// The (token, expert) pairs of one layer whose experts are GPU-resident,
/// packed directly in the per-expert grouped format expected by `lk_local_moe_nvfp4`.
#[derive(Default)]
struct GpuPairs {
    tokens: Vec<i32>,
    weights: Vec<f32>,
    exp_ptrs: Vec<*const c_void>,
    exp_scales: Vec<f32>,
    exp_first: Vec<i32>,
    exp_len: Vec<i32>,
}

impl GpuPairs {
    fn clear(&mut self) {
        self.tokens.clear();
        self.weights.clear();
        self.exp_ptrs.clear();
        self.exp_scales.clear();
        self.exp_first.clear();
        self.exp_len.clear();
    }

    fn push(&mut self, token: usize, weight: f32, ptr: usize, scales: &[f32]) {
        let first = self.tokens.len() as i32;
        let p = ptr as *const c_void;
        match self.exp_ptrs.last() {
            Some(&last_p)
                if last_p == p
                    && *self.exp_first.last().unwrap() + *self.exp_len.last().unwrap() == first =>
            {
                *self.exp_len.last_mut().unwrap() += 1;
            }
            _ => {
                self.exp_ptrs.push(p);
                self.exp_scales.extend_from_slice(&scales[..4]);
                self.exp_first.push(first);
                self.exp_len.push(1);
            }
        }
        self.tokens.push(token as i32);
        self.weights.push(weight);
    }
}

/// GPU-resident copies of the most routed experts: fixed-size slots holding
/// one expert blob each, filled on demand (the least recently used slot gives
/// way) and optionally warmed from a routing profile.
/// Round-robin local slots that stage peer-resident experts for the kernels.
#[allow(dead_code)]
struct PeerScratch {
    buf: DeviceBuffer,
    slot_bytes: usize,
    slots: usize,
    next: usize,
}

/// Slots on a second GPU, read by the work GPU's kernels over P2P (measured
/// ~59 GB/s vs ~6 GB/s for pinned-host reads, ~160 GB/s local).
struct PeerSlots {
    ptr: *mut c_void,
    device: i32,
    slots: usize,
}
unsafe impl Send for PeerSlots {}
unsafe impl Sync for PeerSlots {}
impl Drop for PeerSlots {
    fn drop(&mut self) {
        unsafe { ffi::lk_cuda_free_on(self.device, self.ptr) };
    }
}

/// Reusable scratch buffers for zero-allocation decode & mixed-prefill MoE partitioning & dispatch.
struct MoeScratch {
    ids: Vec<u32>,
    wts: Vec<f32>,
    tail: Vec<bool>,
    non_tail_gen: Vec<u32>,
    tail_gen: u32,
    exp_head: Vec<i32>,
    pair_next: Vec<i32>,
    pair_tok: Vec<usize>,
    pair_wt: Vec<f32>,
    active_experts: Vec<usize>,
    grouped_members: Vec<(usize, f32)>,
    expert_ranges: Vec<(usize, usize, usize)>,
    gpu: GpuPairs,
    peer_ptrs: Vec<*const c_void>,
    peer_scales: Vec<f32>,
    peer_first: Vec<i32>,
    peer_len: Vec<i32>,
    peer_tokens: Vec<i32>,
    peer_weights: Vec<f32>,
    tc_blobs: Vec<usize>,
    tc_is_host: Vec<u8>,
    tc_scales: Vec<f32>,
    tc_first: Vec<i32>,
    tc_len: Vec<i32>,
    tc_tokens: Vec<i32>,
    tc_weights: Vec<f32>,
    ptc_blobs: Vec<usize>,
    ptc_is_host: Vec<u8>,
    ptc_scales: Vec<f32>,
    ptc_first: Vec<i32>,
    ptc_len: Vec<i32>,
    ptc_tokens: Vec<i32>,
    ptc_weights: Vec<f32>,
    dec_pcie0_blobs: Vec<usize>,
    dec_pcie0_scales: Vec<f32>,
    dec_pcie0_first: Vec<i32>,
    dec_pcie0_len: Vec<i32>,
    dec_pcie0_tokens: Vec<i32>,
    dec_pcie0_weights: Vec<f32>,
    dec_pcie1_blobs: Vec<usize>,
    dec_pcie1_scales: Vec<f32>,
    dec_pcie1_first: Vec<i32>,
    dec_pcie1_len: Vec<i32>,
    dec_pcie1_tokens: Vec<i32>,
    dec_pcie1_weights: Vec<f32>,
    miss_lens: Vec<usize>,
    tc_to_peer: Vec<bool>,
    cpu_jobs: Vec<(usize, [f32; 4], usize, usize)>,
    hit_slots: Vec<usize>,
    deferred_fills: Vec<(usize, *const u8, usize)>,
}

unsafe impl Send for MoeScratch {}

impl Default for MoeScratch {
    fn default() -> Self {
        Self {
            ids: Vec::with_capacity(1024),
            wts: Vec::with_capacity(1024),
            tail: Vec::with_capacity(256),
            non_tail_gen: vec![0u32; TIER_GRID_EXPERTS],
            tail_gen: 0,
            exp_head: vec![-1i32; TIER_GRID_EXPERTS],
            pair_next: Vec::with_capacity(1024),
            pair_tok: Vec::with_capacity(1024),
            pair_wt: Vec::with_capacity(1024),
            active_experts: Vec::with_capacity(512),
            grouped_members: Vec::with_capacity(1024),
            expert_ranges: Vec::with_capacity(512),
            gpu: GpuPairs::default(),
            peer_ptrs: Vec::with_capacity(128),
            peer_scales: Vec::with_capacity(512),
            peer_first: Vec::with_capacity(128),
            peer_len: Vec::with_capacity(128),
            peer_tokens: Vec::with_capacity(256),
            peer_weights: Vec::with_capacity(256),
            tc_blobs: Vec::new(),
            tc_is_host: Vec::new(),
            tc_scales: Vec::new(),
            tc_first: Vec::new(),
            tc_len: Vec::new(),
            tc_tokens: Vec::new(),
            tc_weights: Vec::new(),
            ptc_blobs: Vec::new(),
            ptc_is_host: Vec::new(),
            ptc_scales: Vec::new(),
            ptc_first: Vec::new(),
            ptc_len: Vec::new(),
            ptc_tokens: Vec::new(),
            ptc_weights: Vec::new(),
            dec_pcie0_blobs: Vec::new(),
            dec_pcie0_scales: Vec::new(),
            dec_pcie0_first: Vec::new(),
            dec_pcie0_len: Vec::new(),
            dec_pcie0_tokens: Vec::new(),
            dec_pcie0_weights: Vec::new(),
            dec_pcie1_blobs: Vec::new(),
            dec_pcie1_scales: Vec::new(),
            dec_pcie1_first: Vec::new(),
            dec_pcie1_len: Vec::new(),
            dec_pcie1_tokens: Vec::new(),
            dec_pcie1_weights: Vec::new(),
            miss_lens: Vec::with_capacity(128),
            tc_to_peer: Vec::with_capacity(128),
            cpu_jobs: Vec::with_capacity(256),
            hit_slots: Vec::with_capacity(256),
            deferred_fills: Vec::with_capacity(4),
        }
    }
}

/// In-flight pipelined CPU MoE computation whose result is written directly into
/// mapped pinned RAM and released via a hardware-visible doorbell flag so GPU0
/// wakes immediately while the host thread enqueues layer `L` tail and `L+1`.
struct PendingCpuMoe {
    handle: cpu_pool::CpuJobHandle<'static>,
    cpu_experts: usize,
    cpu_pairs: usize,
    cpu_expert_us: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_pairs: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_layers: Arc<std::sync::atomic::AtomicU64>,
    decode_split: Option<Arc<Mutex<DecodeSplitTracker>>>,
}

static HAS_PENDING_CPU_MOE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static PENDING_CPU_MOE: Mutex<Option<PendingCpuMoe>> = Mutex::new(None);

/// Ensure any in-flight pipelined CPU MoE job has completed and released its GPU
/// doorbell flag before any blocking stream sync or subsequent CPU dispatch.
/// Returns the pure CPU compute duration (microseconds) if a job was flushed.
#[inline]
pub(crate) fn flush_pending_cpu_moe() -> u64 {
    if !HAS_PENDING_CPU_MOE.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    let pending = PENDING_CPU_MOE.lock().expect("pending cpu moe").take();
    HAS_PENDING_CPU_MOE.store(false, std::sync::atomic::Ordering::Release);
    if let Some(p) = pending {
        let pure_us = p.handle.wait_done();
        p.cpu_expert_us
            .fetch_add(pure_us, std::sync::atomic::Ordering::Relaxed);
        p.cpu_expert_pairs
            .fetch_add(p.cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
        p.cpu_expert_layers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(ds) = &p.decode_split {
            ds.lock()
                .expect("decode_split")
                .observe_cpu(p.cpu_experts, p.cpu_pairs, pure_us);
        }
        return pure_us;
    }
    0
}

#[inline]
fn dfly_q4_dp4a_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LK_NO_DFLY_Q4_DP4A").is_none())
}

/// Reusable page-locked host buffer (`cudaHostAlloc`) for fast D2H/H2D transfers.
struct PinnedHostBuf {
    ptr: *mut u8,
    cap: usize,
}
unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn cap(&self) -> usize {
        self.cap
    }

    fn ensure_bytes(&mut self, bytes: usize) -> Result<*mut u8> {
        if bytes <= self.cap && !self.ptr.is_null() {
            return Ok(self.ptr);
        }
        if !self.ptr.is_null() {
            unsafe { ffi::lk_cuda_pinned_free(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
        let alloc_bytes = bytes.next_power_of_two().max(65536);
        let mut p: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ffi::lk_cuda_pinned_alloc(&mut p, alloc_bytes) },
            "pinned host alloc",
        )?;
        self.ptr = p as *mut u8;
        self.cap = alloc_bytes;
        Ok(self.ptr)
    }

    fn as_f32_slice_mut(&mut self, len: usize) -> Result<&mut [f32]> {
        let p = self.ensure_bytes(len * 4)? as *mut f32;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }

    fn as_u32_slice_mut(&mut self, len: usize) -> Result<&mut [u32]> {
        let p = self.ensure_bytes(len * 4)? as *mut u32;
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::lk_cuda_pinned_free(self.ptr as *mut c_void) };
        }
    }
}

/// Pre-indexed metadata for one host-resident routed expert (zero locks/allocs in hot loop).
struct ExpertMeta {
    blob_ptr: *const u8,
    blob_len: usize,
    scales: [f32; 4],
    _keepalive: Arc<CudaWeight>,
}
unsafe impl Send for ExpertMeta {}
unsafe impl Sync for ExpertMeta {}

/// 2-bit Lloyd-Max screening index for a large Q8_0 vocabulary projection
/// (`lm_head`), built lazily once on GPU (~1.5 ms, ~104 MB for 120k x 3072)
/// so DFly2 `argmax_linear` scans 4x fewer bytes before exact Q8_0 rescoring.
struct Q8Screen2 {
    rows: usize,
    cols: usize,
    codes: DeviceBuffer,
    scales: DeviceBuffer,
}

struct FillRequest {
    slot: usize,
    layer: usize,
    expert: usize,
    dst: usize,
    src: usize,
    bytes: usize,
    peer_dev: Option<i32>,
}

struct FillWorker {
    tx: Mutex<Option<std::sync::mpsc::SyncSender<FillRequest>>>,
    busy: Arc<std::sync::atomic::AtomicBool>,
    completed: Arc<Mutex<Option<(usize, usize, usize)>>>,
    in_flight_slot: std::sync::atomic::AtomicUsize,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for FillWorker {
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            *g = None;
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl FillWorker {
    fn spawn(main_device: i32) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<FillRequest>(1);
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let completed = Arc::new(Mutex::new(None));
        let busy_bg = Arc::clone(&busy);
        let completed_bg = Arc::clone(&completed);
        let handle = std::thread::Builder::new()
            .name("tier-fill-bg".into())
            .spawn(move || {
                unsafe {
                    let _ = ffi::lk_cuda_set_device(main_device);
                }
                // Pin to node 1's reserved CPU (if dual-socket) so we never contend with
                // CPU 0 (main engine) or any of the 42 NUMA expert workers.
                #[cfg(target_os = "linux")]
                if let Ok(txt) = std::fs::read_to_string("/sys/devices/system/node/node1/cpulist") {
                    if let Some(first_cpu) = txt
                        .trim()
                        .split([',', '-'])
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                    {
                        unsafe {
                            let mut set: libc::cpu_set_t = std::mem::zeroed();
                            libc::CPU_ZERO(&mut set);
                            libc::CPU_SET(first_cpu, &mut set);
                            libc::sched_setaffinity(
                                0,
                                std::mem::size_of::<libc::cpu_set_t>(),
                                &set,
                            );
                        }
                    }
                }
                let mut staging = PinnedHostBuf::new();
                while let Ok(req) = rx.recv() {
                    let ok = if let Ok(staged) = staging.ensure_bytes(req.bytes) {
                        unsafe {
                            std::ptr::copy_nonoverlapping(req.src as *const u8, staged, req.bytes);
                        }
                        if let Some(pdev) = req.peer_dev {
                            let r0 = unsafe {
                                ffi::lk_peer_copy_fill(
                                    pdev,
                                    req.dst as *mut c_void,
                                    staged as *const c_void,
                                    req.bytes,
                                )
                            };
                            let r1 = if r0 == 0 {
                                unsafe { ffi::lk_peer_copy_event_record(pdev) }
                            } else {
                                r0
                            };
                            let r2 = if r1 == 0 {
                                unsafe { ffi::lk_peer_copy_event_sync(pdev) }
                            } else {
                                r1
                            };
                            r2 == 0
                        } else {
                            let r0 = unsafe {
                                ffi::lk_cuda_copy_fill(
                                    req.dst as *mut c_void,
                                    staged as *const c_void,
                                    req.bytes,
                                )
                            };
                            let r1 = if r0 == 0 {
                                unsafe { ffi::lk_cuda_copy_event_record() }
                            } else {
                                r0
                            };
                            let r2 = if r1 == 0 {
                                unsafe { ffi::lk_cuda_copy_event_sync() }
                            } else {
                                r1
                            };
                            r2 == 0
                        }
                    } else {
                        false
                    };
                    if ok {
                        *completed_bg.lock().expect("fill completed") =
                            Some((req.slot, req.layer, req.expert));
                    } else {
                        // Return slot to free list via sentinel (usize::MAX, 0)
                        *completed_bg.lock().expect("fill completed") =
                            Some((req.slot, usize::MAX, 0));
                    }
                    busy_bg.store(false, std::sync::atomic::Ordering::Release);
                }
            })
            .ok();
        Self {
            tx: Mutex::new(Some(tx)),
            busy,
            completed,
            in_flight_slot: std::sync::atomic::AtomicUsize::new(usize::MAX),
            handle,
        }
    }
}

const TIER_GRID_LAYERS: usize = 64;
const TIER_GRID_EXPERTS: usize = 1024;

pub struct ExpertTier {
    pub slot_bytes: usize,
    buffer: DeviceBuffer,
    local_slots: usize,
    peer: Option<PeerSlots>,
    free: Mutex<VecDeque<usize>>,
    resident: Mutex<HashMap<(usize, usize), usize>>,
    /// Lock-free O(1) residency mirror `resident_grid[layer * 1024 + expert] -> slot or -1`.
    resident_grid: Vec<std::sync::atomic::AtomicI32>,
    /// Exact count of experts in each layer currently residing in local GPU0 slots (`0..local_slots`).
    layer_local_count: Box<[std::sync::atomic::AtomicUsize]>,
    /// Monotonic epoch bumped whenever any `(layer, expert)` slot assignment changes.
    grid_epoch: std::sync::atomic::AtomicU64,
    /// Reverse map `slot -> (layer, expert)` for O(1) eviction.
    slot_owner: Mutex<Vec<Option<(usize, usize)>>>,
    /// Per slot: (last use, heat). Heat counts uses (capped) and halves every
    /// `capacity` fills, so an expert that recurs every few tokens keeps its
    /// slot through runs of experts that come once.
    lru: Mutex<Vec<(u64, u32)>>,
    /// Recent misses per (layer, expert): the second one earns a background fill.
    misses_recent: Mutex<HashMap<(usize, usize), u32>>,
    /// Slots a queued kernel of the current layer still reads; eviction skips
    /// them so a later miss cannot overwrite an earlier expert's slot mid-layer.
    /// Stored as `(is_pinned_by_slot, pinned_list)` for O(1) pin/unpin/check.
    pinned: Mutex<(Vec<bool>, Vec<usize>)>,
    /// Clock hand for O(1) 64-sample approximate-LFU/LRU victim selection
    /// (replaces 9,141-slot linear HashSet scan that cost ~406us/fill).
    evict_hand: std::sync::atomic::AtomicUsize,
    /// Dedicated background fill worker (pinned to node-1 reserved CPU): does
    /// pinned memcpy + PCIe DMA + event sync off the critical path (~2us host cost).
    fill_worker: FillWorker,
    freeze_tier: bool,
    pub filled: std::sync::atomic::AtomicU64,
    clock: std::sync::atomic::AtomicU64,
    pub hits: std::sync::atomic::AtomicU64,
    pub misses: std::sync::atomic::AtomicU64,
}

impl ExpertTier {
    fn new(
        slot_bytes: usize,
        slots: usize,
        peer: Option<PeerSlots>,
        main_device: i32,
    ) -> Result<Self> {
        let peer_slots = peer.as_ref().map(|p| p.slots).unwrap_or(0);
        let total = slots + peer_slots;
        let resident_grid = (0..TIER_GRID_LAYERS * TIER_GRID_EXPERTS)
            .map(|_| std::sync::atomic::AtomicI32::new(-1))
            .collect();
        let layer_local_count = (0..TIER_GRID_LAYERS)
            .map(|_| std::sync::atomic::AtomicUsize::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            slot_bytes,
            // DeviceBuffer counts floats
            buffer: DeviceBuffer::alloc((slot_bytes * slots).div_ceil(4))?,
            local_slots: slots,
            peer,
            free: Mutex::new((0..total).collect()),
            resident: Mutex::new(HashMap::new()),
            resident_grid,
            layer_local_count,
            grid_epoch: std::sync::atomic::AtomicU64::new(0),
            slot_owner: Mutex::new(vec![None; total]),
            lru: Mutex::new(vec![(0, 0); total]),
            misses_recent: Mutex::new(HashMap::new()),
            pinned: Mutex::new((vec![false; total], Vec::with_capacity(128))),
            evict_hand: std::sync::atomic::AtomicUsize::new(0),
            fill_worker: FillWorker::spawn(main_device),
            freeze_tier: std::env::var_os("LK_FREEZE_TIER").is_some(),
            filled: std::sync::atomic::AtomicU64::new(0),
            clock: std::sync::atomic::AtomicU64::new(1),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        })
    }

    #[inline]
    fn set_grid(&self, layer: usize, expert: usize, slot: i32) {
        if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            let old = self.resident_grid[layer * TIER_GRID_EXPERTS + expert]
                .swap(slot, std::sync::atomic::Ordering::AcqRel);
            if old != slot {
                self.grid_epoch
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            let was_local = old >= 0 && (old as usize) < self.local_slots;
            let now_local = slot >= 0 && (slot as usize) < self.local_slots;
            if !was_local && now_local {
                self.layer_local_count[layer].fetch_add(1, std::sync::atomic::Ordering::Release);
            } else if was_local && !now_local {
                self.layer_local_count[layer].fetch_sub(1, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// True when no peer GPU is attached and every expert `0..n_expert` of `layer`
    /// is resident in local GPU0 VRAM (so zero CPU/peer work can run for `layer`).
    #[inline]
    fn is_layer_fully_local(&self, layer: usize, n_expert: usize) -> bool {
        self.peer.is_none()
            && n_expert > 0
            && n_expert <= TIER_GRID_EXPERTS
            && layer < TIER_GRID_LAYERS
            && self.layer_local_count[layer].load(std::sync::atomic::Ordering::Acquire) >= n_expert
    }

    #[inline]
    fn grid_lookup(&self, layer: usize, expert: usize) -> Option<i32> {
        if layer < TIER_GRID_LAYERS && expert < TIER_GRID_EXPERTS {
            Some(
                self.resident_grid[layer * TIER_GRID_EXPERTS + expert]
                    .load(std::sync::atomic::Ordering::Acquire),
            )
        } else {
            None
        }
    }

    /// Device pointer of a slot (local HBM or the peer GPU over P2P).
    fn slot_ptr(&self, slot: usize) -> *mut u8 {
        if slot < self.local_slots {
            unsafe { (self.buffer.as_mut_ptr() as *mut u8).add(slot * self.slot_bytes) }
        } else {
            let p = self.peer.as_ref().expect("peer slot");
            unsafe { (p.ptr as *mut u8).add((slot - self.local_slots) * self.slot_bytes) }
        }
    }

    pub fn capacity(&self) -> usize {
        self.lru.lock().map(|v| v.len()).unwrap_or(0)
    }

    /// Protect a slot from eviction until the layer's kernels are queued.
    pub fn pin(&self, slot: usize) {
        let mut p = self.pinned.lock().expect("pin");
        if slot < p.0.len() && !p.0[slot] {
            p.0[slot] = true;
            p.1.push(slot);
        }
    }

    /// Release all pins after the layer's MoE kernels are enqueued (any later
    /// fill is stream-ordered after those kernels read the slots).
    pub fn unpin_all(&self) {
        let mut p = self.pinned.lock().expect("pin");
        let (flags, list) = &mut *p;
        for s in list.drain(..) {
            flags[s] = false;
        }
    }
}

struct PinnedTierGuard<'a>(&'a ExpertTier);
impl Drop for PinnedTierGuard<'_> {
    fn drop(&mut self) {
        self.0.unpin_all();
    }
}

struct L2PrefetchGuard {
    active: bool,
}
impl L2PrefetchGuard {
    fn new() -> Self {
        Self { active: false }
    }
    fn activate(&mut self) {
        self.active = true;
    }
    fn stop(&mut self) {
        if self.active {
            self.active = false;
            unsafe { ffi::lk_l2_prefetch_stop() };
        }
    }
}
impl Drop for L2PrefetchGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

impl ExpertTier {
    pub fn resident(&self) -> usize {
        self.resident.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Snapshot of every `(blk_layer, expert)` currently resident in VRAM
    /// (local GPU 0 + peer GPU 1) for exclusive host RAM placement.
    pub fn resident_experts(&self) -> HashSet<(usize, usize)> {
        self.resident
            .lock()
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Lock-free O(1) residency check for decode fast paths.
    #[inline]
    fn is_resident_fast(&self, layer: usize, expert: usize) -> bool {
        match self.grid_lookup(layer, expert) {
            Some(s) => s >= 0,
            None => self
                .resident
                .lock()
                .expect("tier")
                .contains_key(&(layer, expert)),
        }
    }

    /// Lock-free O(1) slot lookup (defers LRU heat update and pinning to
    /// [`record_hits_and_pin_batch`] so the CPU MoE pool dispatches immediately).
    #[inline]
    fn lookup_fast(&self, layer: usize, expert: usize) -> Option<usize> {
        match self.grid_lookup(layer, expert) {
            Some(s) if s < 0 => None,
            Some(s) => Some(s as usize),
            None => self
                .resident
                .lock()
                .expect("tier")
                .get(&(layer, expert))
                .copied(),
        }
    }

    /// Batch-update LRU heat and pin all hit slots of a layer with a single
    /// `lru` lock and a single `pinned` lock (replaces ~100 lock pairs/layer).
    fn record_hits_and_pin_batch(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let n = slots.len() as u64;
        let base_clock = self
            .clock
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        {
            let mut lru = self.lru.lock().expect("tier lru");
            for (i, &slot) in slots.iter().enumerate() {
                if slot < lru.len() {
                    lru[slot] = (base_clock + i as u64, (lru[slot].1 + 1).min(15));
                }
            }
        }
        {
            let mut p = self.pinned.lock().expect("pin");
            let (flags, list) = &mut *p;
            for &slot in slots {
                if slot < flags.len() && !flags[slot] {
                    flags[slot] = true;
                    list.push(slot);
                }
            }
        }
        self.hits.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Touch LRU recency and heat for a batch of local slots without pinning
    /// (used periodically by device-dispatched local layers so their slots stay warm).
    fn touch_slots_batch(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut lru = self.lru.lock().expect("tier lru");
        for &slot in slots {
            if slot < lru.len() {
                lru[slot] = (clock, (lru[slot].1 + 1).min(15));
            }
        }
    }

    /// The resident slot of `(layer, expert)`, bumping its heat.
    fn lookup(&self, layer: usize, expert: usize) -> Option<usize> {
        let slot = match self.grid_lookup(layer, expert) {
            Some(s) if s < 0 => return None,
            Some(s) => s as usize,
            None => *self.resident.lock().expect("tier").get(&(layer, expert))?,
        };
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut lru = self.lru.lock().expect("tier lru");
        lru[slot] = (clock, (lru[slot].1 + 1).min(15));
        self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(slot)
    }

    /// Count a miss of `(layer, expert)`; `Some(slot)` when it earned a GPU
    /// slot (its fourth recent miss, capped per layer, never evicting a hotter
    /// resident expert): the fill runs asynchronously on the copy stream.
    fn miss(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        fill_now: bool,
        allow_async_fill: bool,
    ) -> Result<Option<usize>> {
        self.misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if fill_now {
            // the expert is needed on the GPU this step: fill on the compute stream
            let slot = self.fill(layer, expert, host, bytes, false)?;
            return Ok(Some(slot));
        }
        if !allow_async_fill || self.freeze_tier {
            return Ok(None);
        }
        let recent = {
            let mut misses = self.misses_recent.lock().expect("tier misses");
            let n = misses.entry((layer, expert)).or_insert(0);
            *n = (*n + 1).min(8);
            let n = *n;
            if misses.len() > 4 * self.capacity() {
                misses.retain(|_, v| *v > 1);
                for v in misses.values_mut() {
                    *v >>= 1;
                }
            }
            n
        };
        if recent < 3 {
            return Ok(None);
        }
        // Only dispatch to the background worker if it is idle (0.002ms non-blocking!).
        if self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Ok(None);
        }
        self.commit_completed_fill();
        let slot = self.fill(layer, expert, host, bytes, true)?;
        Ok(Some(slot))
    }

    /// Commit any DMA-completed background fill into `resident` (called before
    /// layer lookups and before starting a new background fill).
    fn commit_completed_fill(&self) {
        let done = self
            .fill_worker
            .completed
            .lock()
            .expect("fill completed")
            .take();
        if let Some((slot, layer, expert)) = done {
            self.fill_worker
                .in_flight_slot
                .store(usize::MAX, std::sync::atomic::Ordering::Release);
            if layer == usize::MAX {
                self.free.lock().expect("tier free").push_back(slot);
                return;
            }
            const MAX_HEAT: u32 = 15;
            let clock = self
                .clock
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut resident = self.resident.lock().expect("tier");
            let mut slot_owner = self.slot_owner.lock().expect("tier owner");
            let mut lru = self.lru.lock().expect("tier lru");
            if resident.contains_key(&(layer, expert)) {
                self.free.lock().expect("tier free").push_back(slot);
                return;
            }
            resident.insert((layer, expert), slot);
            self.set_grid(layer, expert, slot as i32);
            slot_owner[slot] = Some((layer, expert));
            lru[slot] = (clock, MAX_HEAT);
            let filled = self
                .filled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            let half_every = (lru.len() / 8).clamp(256, 1024) as u64;
            if filled.is_multiple_of(half_every) {
                for (_, heat) in lru.iter_mut() {
                    *heat >>= 1;
                }
            }
        }
    }

    /// Fill a slot for `(layer, expert)` from host RAM: when `async_` is true,
    /// dispatches to the background fill worker (~2us host cost) and does not
    /// expose `(layer, expert)` in `resident` until DMA finishes; when false,
    /// performs a synchronous stream-ordered fill on the compute stream.
    fn fill(
        &self,
        layer: usize,
        expert: usize,
        host: *const u8,
        bytes: usize,
        async_: bool,
    ) -> Result<usize> {
        const MAX_HEAT: u32 = 15;
        let clock = self
            .clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let in_flight = self
            .fill_worker
            .in_flight_slot
            .load(std::sync::atomic::Ordering::Acquire);
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        if let Some(&slot) = resident.get(&(layer, expert)) {
            lru[slot] = (clock, MAX_HEAT);
            return Ok(slot);
        }
        let slot = match self.free.lock().expect("tier free").pop_front() {
            Some(s) => s,
            None => {
                let pinned = self.pinned.lock().expect("pin");
                let flags = &pinned.0;
                let n_slots = lru.len();
                // O(1) 64-sample clock-hand eviction (picks bottom ~1.5% coldest
                // in <0.3us instead of scanning all 9,141 slots in ~406us).
                let sample = n_slots.min(64);
                let start = self
                    .evict_hand
                    .fetch_add(sample, std::sync::atomic::Ordering::Relaxed)
                    % n_slots;
                let mut best: Option<(usize, (u32, u64))> = None;
                for off in 0..sample {
                    let idx = (start + off) % n_slots;
                    if flags[idx] || idx == in_flight {
                        continue;
                    }
                    let (used, heat) = lru[idx];
                    let key = (heat, used);
                    if best.is_none_or(|(_, bk)| key < bk) {
                        best = Some((idx, key));
                    }
                }
                let s = match best {
                    Some((idx, _)) => idx,
                    None => (0..n_slots)
                        .find(|&idx| !flags[idx] && idx != in_flight)
                        .expect("all tier slots pinned"),
                };
                if let Some(old_key) = slot_owner[s].take() {
                    resident.remove(&old_key);
                    self.set_grid(old_key.0, old_key.1, -1);
                }
                s
            }
        };
        let dst = self.slot_ptr(slot) as *mut c_void;
        if async_ {
            // Hand off to background thread; slot stays out of `resident` until DMA completes.
            self.fill_worker
                .in_flight_slot
                .store(slot, std::sync::atomic::Ordering::Release);
            self.fill_worker
                .busy
                .store(true, std::sync::atomic::Ordering::Release);
            drop(lru);
            drop(slot_owner);
            drop(resident);
            let peer_dev = if self.is_peer(slot) {
                self.peer.as_ref().map(|p| p.device)
            } else {
                None
            };
            let req = FillRequest {
                slot,
                layer,
                expert,
                dst: dst as usize,
                src: host as usize,
                bytes,
                peer_dev,
            };
            let sent = self
                .fill_worker
                .tx
                .lock()
                .expect("fill tx")
                .as_ref()
                .is_some_and(|tx| tx.try_send(req).is_ok());
            if !sent {
                self.fill_worker
                    .in_flight_slot
                    .store(usize::MAX, std::sync::atomic::Ordering::Release);
                self.fill_worker
                    .busy
                    .store(false, std::sync::atomic::Ordering::Release);
                self.free.lock().expect("tier free").push_back(slot);
            }
            return Ok(slot);
        }
        let r = if self.is_peer(slot) {
            let pdev = self.peer.as_ref().expect("peer").device;
            let rc = unsafe { ffi::lk_peer_copy_fill(pdev, dst, host as *const c_void, bytes) };
            if rc == 0 {
                let r1 = unsafe { ffi::lk_peer_copy_event_record(pdev) };
                let r2 = unsafe { ffi::lk_peer_copy_event_wait(pdev) };
                if r1 != 0 {
                    r1
                } else {
                    r2
                }
            } else {
                rc
            }
        } else {
            unsafe { ffi::lk_cuda_copy_auto(dst, host as *const c_void, bytes) }
        };
        check(r, "expert tier fill")?;
        resident.insert((layer, expert), slot);
        self.set_grid(layer, expert, slot as i32);
        slot_owner[slot] = Some((layer, expert));
        lru[slot] = (clock, MAX_HEAT);
        let filled = self
            .filled
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        // Periodically decay heat so old-topic experts give way to the current workload.
        let half_every = (lru.len() / 8).clamp(256, 1024) as u64;
        if filled.is_multiple_of(half_every) {
            for (_, heat) in lru.iter_mut() {
                *heat >>= 1;
            }
        }
        Ok(slot)
    }

    fn ptr(&self, slot: usize) -> *const u8 {
        self.slot_ptr(slot) as *const u8
    }

    fn is_peer(&self, slot: usize) -> bool {
        slot >= self.local_slots
    }

    /// Residency of every expert of a layer (true = held in local or peer tier).
    fn held_experts(&self, layer: usize, n_expert: usize) -> Vec<bool> {
        if layer < TIER_GRID_LAYERS && n_expert <= TIER_GRID_EXPERTS {
            let base = layer * TIER_GRID_EXPERTS;
            return (0..n_expert)
                .map(|e| {
                    self.resident_grid[base + e].load(std::sync::atomic::Ordering::Acquire) >= 0
                })
                .collect();
        }
        let res = self.resident.lock().expect("tier");
        let mut held = vec![false; n_expert];
        for &(l, e) in res.keys() {
            if l == layer && e < n_expert {
                held[e] = true;
            }
        }
        held
    }

    fn peer_device(&self) -> Option<i32> {
        self.peer.as_ref().map(|p| p.device)
    }

    /// Called at the start of every MoE layer: commits any finished background
    /// fill into `resident` (~100 ns) and returns whether the background worker
    /// is idle and ready to accept another fill this layer.
    fn begin_layer(&self, _layer: usize) -> Result<bool> {
        self.commit_completed_fill();
        Ok(!self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire))
    }

    fn record_step_fill(&self) {}

    /// Wait until any in-flight background fill finishes touching `g_copy_stream`
    /// (called before large-M prefill borrows `g_copy_stream` for its streaming ring).
    fn wait_bg_fill_idle(&self) {
        while self
            .fill_worker
            .busy
            .load(std::sync::atomic::Ordering::Acquire)
        {
            std::hint::spin_loop();
        }
        self.commit_completed_fill();
    }

    /// Warm the tier with the highest-priority `(layer, expert)` pairs.
    /// When a compute peer GPU is present, hot experts are interleaved
    /// proportionally across GPU0 and GPU1 so both GPUs compute concurrently
    /// on every MoE layer (and warm in parallel on both copy streams).
    pub fn warm(
        &self,
        pairs: &[(usize, usize)],
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let mut n = 0;
        let mut resident = self.resident.lock().expect("tier");
        let mut slot_owner = self.slot_owner.lock().expect("tier owner");
        let mut lru = self.lru.lock().expect("tier lru");
        let mut free = self.free.lock().expect("tier free");
        // Separate local and peer free slots for proportional hot interleaving
        let mut free_local: VecDeque<usize> = VecDeque::new();
        let mut free_peer: VecDeque<usize> = VecDeque::new();
        while let Some(s) = free.pop_front() {
            if s < self.local_slots {
                free_local.push_back(s);
            } else {
                free_peer.push_back(s);
            }
        }
        let w_local = free_local.len();
        let w_peer = free_peer.len();
        let peer_dev = self.peer.as_ref().map(|p| p.device);
        let mut acc_local = 0usize;
        let mut acc_peer = 0usize;
        for &(l, e) in pairs {
            if resident.contains_key(&(l, e)) {
                continue;
            }
            let use_peer = match (free_local.is_empty(), free_peer.is_empty()) {
                (true, true) => break,
                (true, false) => true,
                (false, true) => false,
                (false, false) => {
                    // Weighted Bresenham interleaving proportional to slot counts
                    acc_local += w_local;
                    acc_peer += w_peer;
                    if acc_peer >= acc_local {
                        acc_peer = acc_peer.saturating_sub(w_local + w_peer);
                        true
                    } else {
                        acc_local = acc_local.saturating_sub(w_local + w_peer);
                        false
                    }
                }
            };
            let slot = if use_peer {
                free_peer.pop_front().unwrap()
            } else {
                free_local.pop_front().unwrap()
            };
            let (p, b) = blob(l, e)?;
            let dst = self.slot_ptr(slot) as *mut c_void;
            let rc = if use_peer {
                unsafe { ffi::lk_peer_copy_fill(peer_dev.unwrap(), dst, p as *const c_void, b) }
            } else {
                unsafe { ffi::lk_cuda_copy_fill(dst, p as *const c_void, b) }
            };
            check(rc, "expert tier warm")?;
            resident.insert((l, e), slot);
            self.set_grid(l, e, slot as i32);
            slot_owner[slot] = Some((l, e));
            // Give top-ranked profile experts higher initial heat (4 down to 1)
            // plus a layer boost for early wide-routing MoE layers (1..=15) so
            // actively hit experts climb past unused warmed slots quickly.
            let base_heat = if n < pairs.len() / 4 {
                4
            } else if n < pairs.len() / 2 {
                3
            } else if n < (pairs.len() * 3) / 4 {
                2
            } else {
                1
            };
            let layer_boost = if (1..=10).contains(&l) {
                2
            } else if (11..=15).contains(&l) {
                1
            } else {
                0
            };
            lru[slot] = (n as u64, (base_heat + layer_boost).min(15));
            n += 1;
        }
        // Return any unused slots back to free
        free.extend(free_local);
        free.extend(free_peer);
        check(
            unsafe { ffi::lk_cuda_copy_event_record() },
            "warm copy event record",
        )?;
        check(
            unsafe { ffi::lk_cuda_copy_event_wait() },
            "warm copy event wait",
        )?;
        if let Some(pdev) = peer_dev {
            check(
                unsafe { ffi::lk_peer_copy_event_record(pdev) },
                "warm peer copy event record",
            )?;
            check(
                unsafe { ffi::lk_peer_copy_event_wait(pdev) },
                "warm peer copy event wait",
            )?;
        }
        Ok(n)
    }
}

/// Zero-copy device-mapped host Q8_0 embedding table (`cudaHostRegisterMapped`),
/// keeping the backing `CudaWeight` alive until after `cudaHostUnregister` in `Drop`.
struct MappedHostSlice {
    page_ptr: *mut c_void,
    dev_ptr: *const u8,
    rows: usize,
    cols: usize,
    _keepalive: Arc<CudaWeight>,
}

unsafe impl Send for MappedHostSlice {}
unsafe impl Sync for MappedHostSlice {}

impl Drop for MappedHostSlice {
    fn drop(&mut self) {
        if !self.page_ptr.is_null() {
            flush_pending_cpu_moe();
            unsafe {
                let _ = ffi::lk_cuda_stream_synchronize();
                let _ = ffi::lk_cuda_host_unregister(self.page_ptr);
            }
        }
    }
}

struct DflyGraphSlot {
    hidden_buf: Arc<DeviceBuffer>,
    sparse_layers: Vec<Option<Arc<CudaSparseSel>>>,
}

pub struct CudaBackend {
    options: CudaOptions,
    expert_tier: Mutex<Option<Arc<ExpertTier>>>,
    host_expert_cache: Mutex<Option<Arc<host_cache::HostExpertCache>>>,
    weights: RwLock<HashMap<String, Arc<CudaWeight>>>,
    /// Optional zero-copy device-mapped host Q8_0 embedding tables (`token_embd`).
    mapped_embd: Mutex<HashMap<String, Option<Arc<MappedHostSlice>>>>,
    /// Fixed-address input slots for piecewise DFly2 CUDA Graph capture/replay (at most 1 live entry).
    dfly_graph_inputs: Mutex<HashMap<(u32, usize), DflyGraphSlot>>,
    dfly_graph_active: std::sync::atomic::AtomicBool,
    dfly_graph_cached: std::sync::atomic::AtomicBool,
    kv: RwLock<HashMap<String, Arc<CudaKvLayer>>>,
    kv_dtype: RwLock<engine_core::KvDtype>,
    /// Compact paged FP16 pooled-key caches for Hy4 sparse indexer layers.
    hy4_idx_pools: RwLock<HashMap<String, Arc<Hy4IdxPoolLayer>>>,
    /// GPU-resident expanded sparse KV cell selections staged for the immediately
    /// following `mla_attention` call (zero D2H/H2D round-trip during prefill!).
    pending_mla_sel: Mutex<HashMap<String, PendingMlaSel>>,
    /// Tail-window snapshots across SWA ring layers for prefix-cache reuse.
    swa_snapshots: Mutex<VecDeque<SwaSnapshot>>,
    /// Adaptive decode/verify CPU vs dual-GPU PCIe hybrid miss splitter.
    decode_split: Arc<Mutex<DecodeSplitTracker>>,
    /// Count of decode/verify misses offloaded to dual-GPU PCIe streaming.
    pcie_decode_experts: std::sync::atomic::AtomicU64,
    pcie_decode_pairs: std::sync::atomic::AtomicU64,
    /// Compact paged FP32 pooled-key caches for Qwen4 QSA sparse attention layers.
    qsa_pools: RwLock<HashMap<String, Arc<QsaPoolLayer>>>,
    /// Reusable GPU scratch for QSA scoring/selection and Split-K INT8 attention.
    qsa_scratch: Mutex<QsaScratch>,
    /// Packed arena for permanent GPU model weights (avoids VMM & size-class bloat).
    weight_arena: Mutex<WeightArena>,
    /// Per (layer, request) recurrent state of the linear-attention layers.
    recurrent: Mutex<HashMap<(String, u64), RecurrentCuda>>,
    /// Requests currently inside a speculative verify pass whose recurrent
    /// inputs (`conv` & `gdn`) are captured for fast rollback on partial reject.
    spec_recording: Mutex<HashSet<u64>>,
    /// Device-resident expert pointer tables per MoE layer prefix.
    expert_tables: Mutex<HashMap<String, Arc<ExpertTables>>>,
    /// Pre-indexed host expert blob pointers and scales per MoE layer prefix
    /// (`expert_meta[prefix][expert_id]`), eliminating per-expert formatting and RwLock lookups.
    expert_meta: Mutex<HashMap<String, Arc<Vec<Option<ExpertMeta>>>>>,
    /// Per-layer device-resident `[n_experts]` local GPU0 blob pointer + scale tables for
    /// zero-host-sync `LK_GPU_MOE_DISPATCH=1` dispatch on 100%-GPU-resident layers.
    gpu_moe_tables: Mutex<HashMap<usize, LayerGpuMoeTable>>,
    /// Lazily built 2-bit Lloyd-Max screening indices for large Q8_0 `argmax_linear` weights.
    q8_screens: Mutex<HashMap<String, Option<Arc<Q8Screen2>>>>,
    /// Reusable pinned host buffers for fast CPU-tier D2H (`x`), H2D (`cpu_out`),
    /// and single-sync router top-k readback (`route_pinned`).
    cpu_d2h_pinned: Mutex<PinnedHostBuf>,
    cpu_h2d_pinned: Mutex<PinnedHostBuf>,
    route_pinned: Mutex<PinnedHostBuf>,
    moe_scratch: Mutex<MoeScratch>,
    /// Decode-step CUDA graph capture and replay.
    pub(crate) graph: graph::GraphState,
    /// Seed source for device sampling when a request carries no seed.
    rng: Mutex<backend_cpu::SmallRng>,
    /// A device vector of ones (weightless RMSNorm), grown on demand.
    ones: Mutex<Option<(usize, Arc<DeviceBuffer>)>>,
    /// Set once a host range was page-locked: host experts are then read in
    /// place instead of being uploaded.
    host_locked: std::sync::atomic::AtomicBool,
    /// Keep `token_embd` / large embeddings resident on GPU instead of host RAM.
    gpu_embd: bool,
    /// Local staging slots for peer-resident experts: kernels cannot read the
    /// peer GPU directly on this platform, so a peer hit is copied here (D2D
    /// over P2P, ~59 GB/s) before the MoE kernel reads it.
    #[allow(dead_code)]
    peer_scratch: Mutex<Option<PeerScratch>>,
    /// Host-computed expert pairs and their total microseconds (CPU tier).
    cpu_expert_pairs: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_us: Arc<std::sync::atomic::AtomicU64>,
    cpu_expert_layers: Arc<std::sync::atomic::AtomicU64>,
    /// Cached hot-path environment flags (read once in `CudaBackend::new`).
    no_tc_prefill: bool,
    no_tc_gemm: bool,
    no_m1: bool,
    no_multi: bool,
    no_dp4a: bool,
    no_cpu_pipeline: bool,
    no_hy4_doorbell: bool,
    no_decode_pcie_split: bool,
    enable_unpinned_peer_split: bool,
    decode_pcie_share_override: Option<f32>,
    hy4_profile: bool,
    route_prior: f32,
    route_tail_skip: usize,
    gpu_moe_dispatch: bool,
    q8_tc_min_m: usize,
    device_name: String,
}

struct LayerGpuMoeTable {
    epoch: u64,
    n_experts: usize,
    blobs: Arc<DeviceBuffer>,
    scales: Arc<DeviceBuffer>,
    slots: Box<[usize]>,
    touch_counter: std::sync::atomic::AtomicU64,
}

struct VerifyConvCuda {
    x: Arc<DeviceBuffer>,
    start_elem: usize,
    hist_rows: usize,
    c: usize,
}

struct VerifyGdnCuda {
    q: Arc<DeviceBuffer>,
    k: Arc<DeviceBuffer>,
    v: Arc<DeviceBuffer>,
    g: Arc<DeviceBuffer>,
    beta: Arc<DeviceBuffer>,
    start: usize,
    k_heads: usize,
    heads: usize,
    dk: usize,
    dv: usize,
}

#[derive(Default)]
struct RecurrentCuda {
    /// Depthwise conv history `[hist_rows, C]`.
    conv: Option<DeviceBuffer>,
    /// DeltaNet state `[H, dv, dk]`.
    state: Option<DeviceBuffer>,
    /// Pre-verify snapshot of `conv` (exact-size permanent allocation, reused).
    snap_conv: Option<DeviceBuffer>,
    /// Pre-verify snapshot of `state` (exact-size permanent allocation, reused).
    snap_state: Option<DeviceBuffer>,
    /// Input references captured during a verify forward for partial rollback.
    verify_conv: Option<VerifyConvCuda>,
    verify_gdn: Option<VerifyGdnCuda>,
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
        let (mut _free_vram, mut total_vram) = (0usize, 0usize);
        let _ = unsafe { ffi::lk_cuda_memory(options.device, &mut _free_vram, &mut total_vram) };
        let gpu_embd = if let Some(explicit) = std::env::var("LK_GPU_EMBD")
            .ok()
            .and_then(|v| parse_env_bool(&v))
        {
            explicit
        } else if env_bool("LK_HOST_EMBD", false) {
            false
        } else {
            total_vram >= (88usize << 30)
        };
        Ok(Self {
            options,
            weights: RwLock::new(HashMap::new()),
            mapped_embd: Mutex::new(HashMap::new()),
            dfly_graph_inputs: Mutex::new(HashMap::new()),
            dfly_graph_active: std::sync::atomic::AtomicBool::new(false),
            dfly_graph_cached: std::sync::atomic::AtomicBool::new(false),
            kv: RwLock::new(HashMap::new()),
            kv_dtype: RwLock::new(engine_core::KvDtype::Auto),
            hy4_idx_pools: RwLock::new(HashMap::new()),
            pending_mla_sel: Mutex::new(HashMap::new()),
            swa_snapshots: Mutex::new(VecDeque::new()),
            decode_split: Arc::new(Mutex::new(DecodeSplitTracker::default())),
            pcie_decode_experts: std::sync::atomic::AtomicU64::new(0),
            pcie_decode_pairs: std::sync::atomic::AtomicU64::new(0),
            qsa_pools: RwLock::new(HashMap::new()),
            qsa_scratch: Mutex::new(QsaScratch::default()),
            weight_arena: Mutex::new(WeightArena::default()),
            recurrent: Mutex::new(HashMap::new()),
            spec_recording: Mutex::new(HashSet::new()),
            expert_tables: Mutex::new(HashMap::new()),
            expert_meta: Mutex::new(HashMap::new()),
            gpu_moe_tables: Mutex::new(HashMap::new()),
            q8_screens: Mutex::new(HashMap::new()),
            cpu_d2h_pinned: Mutex::new(PinnedHostBuf::new()),
            cpu_h2d_pinned: Mutex::new(PinnedHostBuf::new()),
            route_pinned: Mutex::new(PinnedHostBuf::new()),
            moe_scratch: Mutex::new(MoeScratch::default()),
            graph: graph::GraphState::new(),
            rng: Mutex::new(backend_cpu::SmallRng::new(0x5EED_CAFE)),
            ones: Mutex::new(None),
            expert_tier: Mutex::new(None),
            host_expert_cache: Mutex::new(None),
            host_locked: std::sync::atomic::AtomicBool::new(false),
            gpu_embd,
            peer_scratch: Mutex::new(None),
            cpu_expert_pairs: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            cpu_expert_us: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            cpu_expert_layers: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            no_tc_prefill: env_bool("LK_NO_TC_PREFILL", false),
            no_tc_gemm: env_bool("LK_NO_TC_GEMM", false),
            no_m1: env_bool("LK_CUDA_NO_M1", false),
            no_multi: env_bool("LK_CUDA_NO_MULTI", false),
            no_dp4a: !env_bool("LK_Q8_DP4A", false),
            no_cpu_pipeline: env_bool("LK_NO_CPU_PIPELINE", false),
            no_hy4_doorbell: env_bool("LK_HY4_NO_DOORBELL", false),
            no_decode_pcie_split: env_bool("LK_NO_DECODE_PCIE_SPLIT", false),
            enable_unpinned_peer_split: env_bool("LK_UNPINNED_PEER_SPLIT", false),
            decode_pcie_share_override: std::env::var("LK_DECODE_PCIE_SHARE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 1.0)),
            hy4_profile: env_bool("LK_HY4_PROFILE", false),
            route_prior: std::env::var("LK_ROUTE_PRIOR")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0),
            route_tail_skip: std::env::var("LK_ROUTE_TAIL_SKIP")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            gpu_moe_dispatch: env_bool("LK_GPU_MOE_DISPATCH", true),
            q8_tc_min_m: std::env::var("LK_Q8_TC_MIN_M")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(2, 64))
                .unwrap_or(7),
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
        flush_pending_cpu_moe();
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

    /// Release any cached DFly2 piecewise CUDA graph + fixed-address input slot so
    /// large prefill passes reclaim 100% of graph scratch VRAM before allocating.
    fn evict_dfly_graphs(&self) {
        if self
            .dfly_graph_cached
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            self.graph.forget(graph::DFLY_GRAPH_OWNER);
            self.dfly_graph_inputs
                .lock()
                .expect("dfly_graph_inputs")
                .clear();
        }
    }

    fn effective_kv_dtype(&self) -> engine_core::KvDtype {
        if std::env::var_os("LK_KV_F32").is_some() {
            return engine_core::KvDtype::F32;
        }
        let configured = *self.kv_dtype.read().expect("kv_dtype");
        if configured != engine_core::KvDtype::Auto {
            return configured;
        }
        if let Ok(v) = std::env::var("LK_KV_DTYPE") {
            if let Ok(dt) = engine_core::KvDtype::parse(&v) {
                return dt;
            }
        }
        engine_core::KvDtype::Auto
    }

    fn select_kv_storage(
        &self,
        layer_prefix: &str,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> KvStorage {
        let is_dsv41_aux = (layer_prefix.ends_with(".comp")
            || layer_prefix.ends_with(".comp_pending"))
            && num_kv_heads == 1;
        let is_mla = layer_prefix.ends_with(".attn") && num_kv_heads == 1;
        let dt = self.effective_kv_dtype();
        if is_dsv41_aux {
            // `blk.{l}.comp` and `blk.{l}.comp_pending` are read/written via FP32
            // `kv_write_rows` / `kv_read_rows`; keep them FP32 (only 4 source layers).
            return KvStorage::F32;
        }
        if is_mla {
            let is_dsv41 = head_dim == 512
                && self
                    .weights
                    .read()
                    .expect("weights")
                    .contains_key("blk.0.attn_q_a");
            match dt {
                engine_core::KvDtype::F32 => KvStorage::F32,
                engine_core::KvDtype::F16 | engine_core::KvDtype::Auto => {
                    if head_dim.is_multiple_of(2) {
                        KvStorage::F16
                    } else {
                        KvStorage::F32
                    }
                }
                engine_core::KvDtype::Int8 => {
                    if is_dsv41 {
                        KvStorage::F16
                    } else if head_dim == 576 {
                        KvStorage::MlaInt8 {
                            kv_lora: 512,
                            rope: 64,
                        }
                    } else if head_dim > 64 && (head_dim - 64).is_multiple_of(64) {
                        KvStorage::MlaInt8 {
                            kv_lora: head_dim - 64,
                            rope: 64,
                        }
                    } else if head_dim.is_multiple_of(2) {
                        KvStorage::F16
                    } else {
                        KvStorage::F32
                    }
                }
            }
        } else if dt == engine_core::KvDtype::Int8 && head_dim.is_multiple_of(64) {
            KvStorage::StdInt8
        } else {
            KvStorage::F32
        }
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

    /// Wrap a device buffer as a tensor without recording it in `graph.outputs`
    /// (used for intermediate buffers owned inside a composite op like `mla_block`).
    fn tensor_unrecorded(&self, shape: Vec<usize>, data: DeviceBuffer) -> TensorHandle {
        TensorHandle::new(shape, Arc::new(Arc::new(data)))
    }

    /// Host u32/i32 values as a device buffer (a graph site when recording).
    fn host_input_u32(&self, v: &[u32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
    }

    /// The routed pairs of one layer split between the GPU tier and the CPU:
    /// resident experts run in the two MoE kernels while the host computes
    /// the experts that are not resident from page-locked RAM (AVX2 NVFP4
    /// GEMVs on every core), in parallel with the GPU. An expert missed
    /// twice in a row earns a GPU slot (filled on the copy stream).
    /// The routed pairs of one layer split across three concurrent compute
    /// engines: GPU0 local experts (+ optional shared expert), GPU1 Compute
    /// Peer experts (local GDDR7 @ 617 GB/s), and the NUMA-pinned 44-core CPU
    /// expert pool (local DRAM @ 85 GB/s, batched across tokens per expert).
    #[allow(clippy::too_many_arguments)]
    fn moe_blob_tier(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
    ) -> Result<TensorHandle> {
        let (out, _) = self
            .moe_blob_tier_with_shared(x, by_expert, prefix, m, hidden, limit, tier, None, None)?;
        Ok(out)
    }

    /// Lazily build and return the flat per-expert metadata table for `prefix`.
    fn get_expert_meta(
        &self,
        prefix: &str,
        n_experts: usize,
    ) -> Result<Arc<Vec<Option<ExpertMeta>>>> {
        if let Some(cached) = self.expert_meta.lock().expect("expert_meta").get(prefix) {
            if cached.len() >= n_experts {
                return Ok(Arc::clone(cached));
            }
        }
        let weights = self.weights.read().expect("weights");
        let mut table = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let blob_key = format!("{prefix}.{e}.blob");
            let scale_key = format!("{prefix}.{e}.scales");
            if let (Some(blob_w), Some(scale_w)) = (weights.get(&blob_key), weights.get(&scale_key))
            {
                if let CudaWeight::HostPacked { data, .. } = &**blob_w {
                    let scales = read_expert_scales(scale_w)?;
                    table.push(Some(ExpertMeta {
                        blob_ptr: data.as_ptr(),
                        blob_len: data.len(),
                        scales,
                        _keepalive: Arc::clone(blob_w),
                    }));
                    continue;
                }
            }
            table.push(None);
        }
        drop(weights);
        let arc = Arc::new(table);
        self.expert_meta
            .lock()
            .expect("expert_meta")
            .insert(prefix.to_string(), Arc::clone(&arc));
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn moe_blob_tier_with_shared(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
        shared_work: Option<(
            &TensorHandle,
            &TensorHandle,
            &str,
            engine_core::KernelDispatchProfile,
        )>,
        pre_copied_x_pinned: Option<&[f32]>,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        flush_pending_cpu_moe();
        let t_moe_start = std::time::Instant::now();
        let layer: usize = prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        // Once per step (on layer <= last_layer), wait GPU-side for the previous
        // step's async fills and reset the step fill budget.
        let can_step_fill = tier.begin_layer(layer)?;
        let meta_table = self.get_expert_meta(prefix, by_expert.len())?;
        let host_cache = self.host_expert_cache();

        let mut gpu = GpuPairs::default();
        // Peer GPU compute batch: GPU1 executes its own experts in local GDDR7!
        let mut peer_ptrs: Vec<*const c_void> = Vec::new();
        let mut peer_scales: Vec<f32> = Vec::new();
        let mut peer_first: Vec<i32> = Vec::new();
        let mut peer_len: Vec<i32> = Vec::new();
        let mut peer_tokens: Vec<i32> = Vec::new();
        let mut peer_weights: Vec<f32> = Vec::new();
        // Grouped missed experts for the NUMA-pinned CPU pool: (blob_ptr, scales, members_slice)
        let mut cpu_jobs: Vec<(usize, [f32; 4], &[(usize, f32)])> = Vec::new();
        let mut cpu_pairs = 0usize;
        // Large-M prefill Tensor Core batches:
        // GPU0 takes GPU0 large resident (m_e >= 16) + half of streamed host RAM (m_e >= 9);
        // GPU1 takes GPU1 large resident (m_e >= 16) + other half of streamed host RAM (m_e >= 9)
        // concurrently across BOTH PCIe x16 links (~22 GB/s aggregate) & BOTH Blackwell GPUs!
        let use_tc_prefill = m >= 16 && !self.no_tc_prefill;
        let peer_dev_opt = tier.peer_device();
        let mut tc_blobs: Vec<usize> = Vec::new();
        let mut tc_is_host: Vec<u8> = Vec::new();
        let mut tc_scales: Vec<f32> = Vec::new();
        let mut tc_first: Vec<i32> = Vec::new();
        let mut tc_len: Vec<i32> = Vec::new();
        let mut tc_tokens: Vec<i32> = Vec::new();
        let mut tc_weights: Vec<f32> = Vec::new();
        let mut ptc_blobs: Vec<usize> = Vec::new();
        let mut ptc_is_host: Vec<u8> = Vec::new();
        let mut ptc_scales: Vec<f32> = Vec::new();
        let mut ptc_first: Vec<i32> = Vec::new();
        let mut ptc_len: Vec<i32> = Vec::new();
        let mut ptc_tokens: Vec<i32> = Vec::new();
        let mut ptc_weights: Vec<f32> = Vec::new();
        let mut stream_rr = 0usize;
        // Never thrash the hot decode tier during prefill (m > 8), and cap to at most
        // 1 fill per layer through the background fill worker.
        let max_fills_this_layer = if m <= 8 && can_step_fill {
            1usize
        } else {
            0usize
        };
        let mut deferred_fills: Vec<(usize, *const u8, usize)> = Vec::new();
        let _tier_pin_guard = PinnedTierGuard(tier.as_ref());
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let meta = meta_table[e].as_ref().ok_or_else(|| {
                EngineError::Backend(format!("moe_blob: missing host blob for {prefix}.{e}"))
            })?;
            let sc = meta.scales;
            let mut resident = tier.lookup(layer, e);
            let mut resolved_ptr = meta.blob_ptr;
            let mut resolved_len = meta.blob_len;
            if resident.is_none() {
                if let Some(hc) = &host_cache {
                    let (hp, hl) = hc.get_or_load_pinned(layer, e)?;
                    resolved_ptr = hp;
                    resolved_len = hl;
                }
            }
            if resident.is_none() && !self.options.cpu_experts {
                // no CPU tier: the expert is filled now and runs on the GPU
                resident = tier.miss(layer, e, resolved_ptr, resolved_len, true, false)?;
            }
            match resident {
                Some(slot) if tier.is_peer(slot) => {
                    tier.pin(slot);
                    if use_tc_prefill && members.len() >= 16 {
                        ptc_blobs.push(tier.ptr(slot) as usize);
                        ptc_is_host.push(0);
                        ptc_scales.extend_from_slice(&sc);
                        ptc_first.push(ptc_tokens.len() as i32);
                        ptc_len.push(members.len() as i32);
                        for &(t, w) in members {
                            ptc_tokens.push(t as i32);
                            ptc_weights.push(w);
                        }
                    } else {
                        peer_ptrs.push(tier.ptr(slot) as *const c_void);
                        peer_scales.extend_from_slice(&sc);
                        peer_first.push(peer_tokens.len() as i32);
                        peer_len.push(members.len() as i32);
                        for &(t, w) in members {
                            peer_tokens.push(t as i32);
                            peer_weights.push(w);
                        }
                    }
                }
                Some(slot) => {
                    tier.pin(slot);
                    if use_tc_prefill && members.len() >= 16 {
                        tc_blobs.push(tier.ptr(slot) as usize);
                        tc_is_host.push(0);
                        tc_scales.extend_from_slice(&sc);
                        tc_first.push(tc_tokens.len() as i32);
                        tc_len.push(members.len() as i32);
                        for &(t, w) in members {
                            tc_tokens.push(t as i32);
                            tc_weights.push(w);
                        }
                    } else {
                        let p = tier.ptr(slot) as usize;
                        for &(t, w) in members {
                            gpu.push(t, w, p, &sc);
                        }
                    }
                }
                None => {
                    if use_tc_prefill && members.len() >= 9 {
                        // Split streamed missed experts 50/50 between GPU0 and GPU1!
                        let to_peer = peer_dev_opt.is_some() && (stream_rr & 1) == 1;
                        stream_rr += 1;
                        if to_peer {
                            ptc_blobs.push(resolved_ptr as usize);
                            ptc_is_host.push(1);
                            ptc_scales.extend_from_slice(&sc);
                            ptc_first.push(ptc_tokens.len() as i32);
                            ptc_len.push(members.len() as i32);
                            for &(t, w) in members {
                                ptc_tokens.push(t as i32);
                                ptc_weights.push(w);
                            }
                        } else {
                            tc_blobs.push(resolved_ptr as usize);
                            tc_is_host.push(1);
                            tc_scales.extend_from_slice(&sc);
                            tc_first.push(tc_tokens.len() as i32);
                            tc_len.push(members.len() as i32);
                            for &(t, w) in members {
                                tc_tokens.push(t as i32);
                                tc_weights.push(w);
                            }
                        }
                        let _ = tier.miss(layer, e, meta.blob_ptr, meta.blob_len, false, false)?;
                    } else {
                        cpu_jobs.push((resolved_ptr as usize, sc, members.as_slice()));
                        cpu_pairs += members.len();
                        if deferred_fills.len() < max_fills_this_layer {
                            // Always pass permanent backing `meta.blob_ptr` to async fill worker
                            // so it remains valid after `host_cache.unpin_all()`.
                            deferred_fills.push((e, meta.blob_ptr, meta.blob_len));
                        } else {
                            // Still count the miss for stats/recent tracking without filling
                            let _ =
                                tier.miss(layer, e, meta.blob_ptr, meta.blob_len, false, false)?;
                        }
                    }
                }
            }
        }
        let t_after_part = std::time::Instant::now();
        let ffn_n = self
            .weight(&format!("{prefix}.0.gate"))
            .map(|w| w.rows())
            .unwrap_or(1536);

        // 1. Dispatch the 40-core NUMA CPU pool NON-BLOCKING immediately!
        //    When `pre_copied_x_pinned` is provided (from single-sync `hy4_ffn_fused`),
        //    `x` is ALREADY in pinned host RAM -> ZERO D2H sync!
        let t_d2h0 = std::time::Instant::now();
        let cpu_handle = if !cpu_jobs.is_empty() {
            if let Some(xh) = pre_copied_x_pinned {
                let handle = cpu_pool::NumaExpertPool::global()
                    .dispatch(xh, &cpu_jobs, m, hidden, ffn_n, limit);
                Some((std::time::Instant::now(), handle))
            } else {
                let mut d2h_buf = self.cpu_d2h_pinned.lock().expect("d2h pinned");
                let xh = d2h_buf.as_f32_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            xh.as_mut_ptr() as *mut c_void,
                            x.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "moe cpu x d2h",
                )?;
                let handle = cpu_pool::NumaExpertPool::global()
                    .dispatch(xh, &cpu_jobs, m, hidden, ffn_n, limit);
                drop(d2h_buf);
                Some((std::time::Instant::now(), handle))
            }
        } else {
            None
        };
        let t_after_d2h = std::time::Instant::now();

        // Allocate zeroed output buffer AFTER d2h so k_fill never delays d2h!
        let mut out = DeviceBuffer::zeroed(m * hidden)?;

        // 2. Launch GPU1 Compute Peer NON-BLOCKING (overlaps with CPU + GPU0!)
        //    When `pre_copied_x_pinned` is available, GPU1 reads `x` directly from
        //    pinned host RAM with ZERO GPU0 ready_ev wait and ZERO redundant host-stage copy!
        let peer_launched = if !peer_tokens.is_empty() {
            let pdev = tier.peer_device().expect("peer device");
            let rc = if let Some(xh) = pre_copied_x_pinned {
                unsafe {
                    ffi::lk_peer_moe_launch_host_x(
                        self.options.device,
                        pdev,
                        xh.as_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        peer_ptrs.as_ptr(),
                        peer_scales.as_ptr(),
                        peer_first.as_ptr(),
                        peer_len.as_ptr(),
                        peer_ptrs.len() as i32,
                        peer_tokens.as_ptr(),
                        peer_weights.as_ptr(),
                        peer_tokens.len() as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_peer_moe_launch(
                        self.options.device,
                        pdev,
                        x.as_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn_n as i32,
                        limit,
                        peer_ptrs.as_ptr(),
                        peer_scales.as_ptr(),
                        peer_first.as_ptr(),
                        peer_len.as_ptr(),
                        peer_ptrs.len() as i32,
                        peer_tokens.as_ptr(),
                        peer_weights.as_ptr(),
                        peer_tokens.len() as i32,
                    )
                }
            };
            check(rc, "peer moe launch")?;
            Some(pdev)
        } else {
            None
        };

        // 3. Launch GPU0 Local Experts NON-BLOCKING (overlaps with CPU + GPU1!)
        if !gpu.tokens.is_empty() {
            self.launch_moe_kernels(x, &gpu, &mut out, m, hidden, limit)?;
        }

        // 4. Launch GPU0 Shared Expert NON-BLOCKING right behind GPU0 local experts
        //    so it overlaps completely with GPU1 + CPU!
        let shared_out = if let Some((g_sh, u_sh, down_prefix, prof)) = shared_work {
            let act_sh = self.silu_mul(g_sh, u_sh)?;
            Some(self.linear(&act_sh, down_prefix, prof)?)
        } else {
            None
        };

        // 4b. Dual-GPU Concurrent Large-M Prefill Tensor Core Pipeline!
        //     GPU0 and GPU1 stream their 50/50 split of missed experts concurrently
        //     across BOTH PCIe x16 links and BOTH Blackwell Tensor Core arrays!
        let mut peer_launched = peer_launched;
        if !tc_blobs.is_empty() || !ptc_blobs.is_empty() {
            tier.wait_bg_fill_idle();
            let hp_flag = i32::from(self.host_locked.load(std::sync::atomic::Ordering::Relaxed));
            if !ptc_blobs.is_empty() {
                let pdev = peer_dev_opt.expect("peer device");
                let zero_out = if peer_launched.is_none() { 1 } else { 0 };
                let xh_ptr = pre_copied_x_pinned.map_or(std::ptr::null(), |xh| xh.as_ptr());
                check(
                    unsafe {
                        ffi::lk_peer_moe_tc_prefill_prep(
                            self.options.device,
                            pdev,
                            x.as_ptr(),
                            xh_ptr,
                            m as i32,
                            hidden as i32,
                            zero_out,
                        )
                    },
                    "peer moe tc prep",
                )?;
                peer_launched = Some(pdev);
            }
            let main_dev = self.options.device;
            let (rc0, rc1) = std::thread::scope(|s| {
                let h1 = if !ptc_blobs.is_empty() {
                    let pdev = peer_dev_opt.expect("peer device");
                    let b_ref = &ptc_blobs;
                    let h_ref = &ptc_is_host;
                    let s_ref = &ptc_scales;
                    let f_ref = &ptc_first;
                    let l_ref = &ptc_len;
                    let t_ref = &ptc_tokens;
                    let w_ref = &ptc_weights;
                    Some(s.spawn(move || unsafe {
                        ffi::lk_peer_moe_tc_prefill_exec(
                            main_dev,
                            pdev,
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            b_ref.as_ptr() as *const *const c_void,
                            h_ref.as_ptr(),
                            s_ref.as_ptr(),
                            f_ref.as_ptr(),
                            l_ref.as_ptr(),
                            b_ref.len() as i32,
                            t_ref.as_ptr(),
                            w_ref.as_ptr(),
                            t_ref.len() as i32,
                        )
                    }))
                } else {
                    None
                };
                let r0 = if !tc_blobs.is_empty() {
                    unsafe {
                        ffi::lk_moe_nvfp4_tc_prefill(
                            x.as_ptr(),
                            tc_blobs.as_ptr() as *const *const c_void,
                            tc_is_host.as_ptr(),
                            tc_scales.as_ptr(),
                            tc_first.as_ptr(),
                            tc_len.as_ptr(),
                            tc_blobs.len() as i32,
                            tc_tokens.as_ptr(),
                            tc_weights.as_ptr(),
                            tc_tokens.len() as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            hp_flag,
                            out.as_mut_ptr(),
                        )
                    }
                } else {
                    0
                };
                let r1 = h1.map(|h| h.join().unwrap_or(1)).unwrap_or(0);
                (r0, r1)
            });
            check(rc0, "moe tc prefill gpu0")?;
            check(rc1, "moe tc prefill gpu1")?;
        }
        let t_after_gpu_launch = std::time::Instant::now();

        // 4c. GPU0 L2 Cache Read-Ahead: during GPU0's idle wait behind CPU MoE,
        //     prefetch up to 28 MiB of the next layer's first attention projections
        //     (or `output` lm_head after the final layer) into GPU0's 48 MiB L2.
        let mut l2_prefetch = L2PrefetchGuard::new();
        if cpu_handle.is_some() && m <= 16 && tc_blobs.is_empty() && ptc_blobs.is_empty() {
            let next_layer = layer + 1;
            let cand_names = [
                format!("blk.{next_layer}.attn_q_a"),
                format!("blk.{next_layer}.attn_kv_a_mqa"),
                format!("blk.{next_layer}.attn_q_b"),
                format!("blk.{next_layer}.attn_gate"),
            ];
            let mut ptrs: [*const c_void; 4] = [std::ptr::null(); 4];
            let mut sizes: [usize; 4] = [0; 4];
            let mut count = 0usize;
            for name in &cand_names {
                if let Ok(w) = self.weight(name) {
                    if let CudaWeight::Packed { data, .. } = &*w {
                        let bytes = data.len.saturating_sub(2) * 4;
                        if bytes >= 4096 {
                            ptrs[count] = data.as_ptr() as *const c_void;
                            sizes[count] = bytes;
                            count += 1;
                        }
                    }
                }
            }
            if count == 0 {
                if let Ok(w) = self.weight("output") {
                    if let CudaWeight::Packed { data, .. } = &*w {
                        let bytes = data.len.saturating_sub(2) * 4;
                        if bytes >= 4096 {
                            ptrs[0] = data.as_ptr() as *const c_void;
                            sizes[0] = bytes;
                            count = 1;
                        }
                    }
                }
            }
            if count > 0 {
                unsafe {
                    ffi::lk_l2_prefetch_begin(ptrs.as_ptr(), sizes.as_ptr(), count as i32);
                }
                l2_prefetch.activate();
            }
        }

        // 5. Join CPU NUMA pool into reusable pinned H2D buffer and accumulate into out!
        let mut cpu_pure_us = 0u64;
        if let Some((t_cpu_only, handle)) = cpu_handle {
            let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
            let dst = h2d_buf.as_f32_slice_mut(m * hidden)?;
            handle.join_into(dst);
            l2_prefetch.stop();
            cpu_pure_us = t_cpu_only.elapsed().as_micros() as u64;
            let d_cpu = DeviceBuffer::alloc(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_h2d_async(
                        d_cpu.as_mut_ptr() as *mut c_void,
                        dst.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "moe cpu h2d async",
            )?;
            drop(h2d_buf);
            check(
                unsafe {
                    ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                },
                "moe cpu add",
            )?;
            self.cpu_expert_us
                .fetch_add(cpu_pure_us, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_pairs
                .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
            self.cpu_expert_layers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let t_after_cpu_join = std::time::Instant::now();

        // 6. Join GPU1 Compute Peer (GPU-side event wait + k_add_inplace, non-blocking to host!)
        if let Some(pdev) = peer_launched {
            check(
                unsafe {
                    ffi::lk_peer_moe_join(
                        self.options.device,
                        pdev,
                        out.as_mut_ptr(),
                        (m * hidden) as i32,
                    )
                },
                "peer moe join",
            )?;
        }

        // 7. Queue at most 1 non-blocking pinned background fill while current-layer
        //    slots are still pinned (so eviction can never overwrite an in-flight slot!).
        //    The GPU-side wait runs once at the start of the NEXT step (zero critical-path stall!).
        let t_fill0 = std::time::Instant::now();
        for (e, ptr, len) in deferred_fills {
            if tier.miss(layer, e, ptr, len, false, true)?.is_some() {
                tier.record_step_fill();
            }
        }
        tier.unpin_all();
        if let Some(hc) = &host_cache {
            // If large-M TC prefill streamed directly from pinned host slots, wait for stream before unpinning.
            if !tc_blobs.is_empty() || !ptc_blobs.is_empty() {
                unsafe { ffi::lk_cuda_stream_synchronize() };
            }
            hc.unpin_all();
        }
        drop(meta_table);
        if self.hy4_profile && layer == 1 {
            eprintln!(
                "[hy4 moe L1 m={m}] gpu0={} gpu1={} cpu={} ({}p) | part={}us d2h={}us gpu_q={}us cpu_join={}us (pure_cpu={}us) fill={}us tot={}us",
                gpu.exp_ptrs.len(),
                peer_ptrs.len(),
                cpu_jobs.len(),
                cpu_pairs,
                (t_after_part - t_moe_start).as_micros(),
                (t_after_d2h - t_d2h0).as_micros(),
                (t_after_gpu_launch - t_after_d2h).as_micros(),
                (t_after_cpu_join - t_after_gpu_launch).as_micros(),
                cpu_pure_us,
                t_fill0.elapsed().as_micros(),
                t_moe_start.elapsed().as_micros(),
            );
        }
        Ok((self.tensor(vec![m, hidden], out), shared_out))
    }

    /// Launch GPU0's local resident NVFP4 MoE experts via one async pinned
    /// metadata upload and the unified Blackwell F2FP grouped kernel (identical
    /// to GPU1, zero pageable H2D syncs, zero `k_gather_rows`).
    fn launch_moe_kernels(
        &self,
        x: &Arc<DeviceBuffer>,
        gpu: &GpuPairs,
        out: &mut DeviceBuffer,
        m: usize,
        hidden: usize,
        limit: f32,
    ) -> Result<usize> {
        let n_pairs = gpu.tokens.len();
        if n_pairs == 0 {
            return Ok(0);
        }
        let n = self
            .weight("blk.1.experts.0.gate")
            .map(|w| w.rows())
            .unwrap_or(1536);
        check(
            unsafe {
                ffi::lk_local_moe_nvfp4(
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    hidden as i32,
                    n as i32,
                    limit,
                    gpu.exp_ptrs.as_ptr(),
                    gpu.exp_scales.as_ptr(),
                    gpu.exp_first.as_ptr(),
                    gpu.exp_len.as_ptr(),
                    gpu.exp_ptrs.len() as i32,
                    gpu.tokens.as_ptr(),
                    gpu.weights.as_ptr(),
                    n_pairs as i32,
                )
            },
            "local moe nvfp4",
        )?;
        Ok(n_pairs)
    }

    /// All routed (token, expert) pairs of a layer in two kernels, reading
    /// the experts' NVFP4 blobs directly from page-locked host memory.
    fn moe_blob_zero_copy(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
    ) -> Result<TensorHandle> {
        let (mut tokens, mut weights, mut ptrs, mut scales) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let blob = self.weight(&format!("{ep}.blob"))?;
            let CudaWeight::HostPacked { data, .. } = &*blob else {
                return Err(EngineError::Backend(
                    "moe_blob: zero copy needs host blobs".into(),
                ));
            };
            let sc = read_expert_scales(&*self.weight(&format!("{ep}.scales"))?)?;
            for &(t, w) in members {
                tokens.push(t as i32);
                weights.push(w);
                ptrs.push(data.as_ptr());
                scales.extend_from_slice(&sc);
            }
        }
        let n_pairs = tokens.len();
        if n_pairs == 0 {
            return Ok(self.tensor(vec![m, hidden], DeviceBuffer::zeroed(m * hidden)?));
        }
        let rows: Vec<u32> = by_expert.iter().flatten().map(|&(t, _)| t as u32).collect();
        let d_rows = self.host_input_u32(&rows)?;
        let xe = DeviceBuffer::alloc(n_pairs * hidden)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    x.as_ptr(),
                    d_rows.as_ptr() as *const i32,
                    xe.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                )
            },
            "moe gather",
        )?;
        let ptr_bytes: Vec<u8> = ptrs
            .iter()
            .flat_map(|p| (*p as usize).to_ne_bytes())
            .collect();
        let d_ptrs = DeviceBuffer::from_bytes(&ptr_bytes)?;
        let d_sc = DeviceBuffer::from_slice(&scales)?;
        let d_t = DeviceBuffer::from_slice_bytemuck(&tokens)?;
        let d_w = DeviceBuffer::from_slice(&weights)?;
        let n = self.weight(&format!("{prefix}.0.gate"))?.rows();
        let act = DeviceBuffer::alloc(n_pairs * n)?;
        check(
            unsafe {
                ffi::lk_moe_nvfp4_gate_up(
                    xe.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    n as i32,
                    limit,
                )
            },
            "moe gate_up",
        )?;
        let out = DeviceBuffer::zeroed(m * hidden)?;
        check(
            unsafe {
                ffi::lk_moe_nvfp4_down(
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_ptr(),
                    d_t.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out.as_mut_ptr(),
                    n_pairs as i32,
                    hidden as i32,
                    n as i32,
                )
            },
            "moe down",
        )?;
        Ok(self.tensor(vec![m, hidden], out))
    }

    /// Lazily build and cache device-resident `[n_experts]` local GPU0 blob pointer
    /// and scale tables for a 100%-GPU-resident MoE layer. Automatically invalidated
    /// if `tier.grid_epoch` advances.
    fn ensure_layer_gpu_moe_table(
        &self,
        tier: &ExpertTier,
        layer: usize,
        experts_prefix: &str,
        n_experts: usize,
    ) -> Result<Option<(Arc<DeviceBuffer>, Arc<DeviceBuffer>)>> {
        if !tier.is_layer_fully_local(layer, n_experts) {
            return Ok(None);
        }
        let epoch = tier.grid_epoch.load(std::sync::atomic::Ordering::Acquire);
        {
            let guard = self.gpu_moe_tables.lock().expect("gpu_moe_tables");
            if let Some(t) = guard.get(&layer) {
                if t.epoch == epoch && t.n_experts == n_experts {
                    let hit_n = t
                        .touch_counter
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let need_touch = hit_n.is_multiple_of(8);
                    let slots_copy = need_touch.then(|| t.slots.clone());
                    let res = (Arc::clone(&t.blobs), Arc::clone(&t.scales));
                    drop(guard);
                    if let Some(slots) = slots_copy {
                        tier.touch_slots_batch(&slots);
                    }
                    return Ok(Some(res));
                }
            }
        }
        if !matches!(self.graph.mode(), graph::Mode::Idle | graph::Mode::Warming) {
            return Ok(None);
        }
        let meta_table = self.get_expert_meta(experts_prefix, n_experts)?;
        let mut ptrs: Vec<*const u8> = Vec::with_capacity(n_experts);
        let mut scales: Vec<f32> = Vec::with_capacity(n_experts * 4);
        let mut slots: Vec<usize> = Vec::with_capacity(n_experts);
        for ex in 0..n_experts {
            let Some(slot) = tier.lookup_fast(layer, ex) else {
                return Ok(None);
            };
            if tier.is_peer(slot) {
                return Ok(None);
            }
            let Some(meta) = meta_table[ex].as_ref() else {
                return Ok(None);
            };
            slots.push(slot);
            ptrs.push(tier.ptr(slot));
            scales.extend_from_slice(&meta.scales);
        }
        if tier.grid_epoch.load(std::sync::atomic::Ordering::Acquire) != epoch
            || !tier.is_layer_fully_local(layer, n_experts)
        {
            return Ok(None);
        }
        let blobs = Arc::new(DeviceBuffer::from_bytes(ptr_bytes(&ptrs))?);
        let scales_buf = Arc::new(DeviceBuffer::from_slice(&scales)?);
        let mut guard = self.gpu_moe_tables.lock().expect("gpu_moe_tables");
        guard.insert(
            layer,
            LayerGpuMoeTable {
                epoch,
                n_experts,
                blobs: Arc::clone(&blobs),
                scales: Arc::clone(&scales_buf),
                slots: slots.into_boxed_slice(),
                touch_counter: std::sync::atomic::AtomicU64::new(1),
            },
        );
        Ok(Some((blobs, scales_buf)))
    }

    /// Create the expert tier: `slots` of `slot_bytes` (or as many as the
    /// free memory above `reserve_bytes` allows, capped at the total number of
    /// loaded routed expert blobs or `LK_EXPERT_SLOTS` when auto-sizing so
    /// large-VRAM cards do not waste VRAM on unreachable empty slots). Idempotent.
    pub fn init_expert_tier(
        &self,
        slot_bytes: usize,
        slots: Option<usize>,
        reserve_bytes: usize,
    ) -> Result<usize> {
        let mut guard = self.expert_tier.lock().expect("tier");
        if let Some(t) = guard.as_ref() {
            return Ok(t.capacity());
        }
        let (free, total) = self.memory_info()?;
        // the pool allocator may hold freed blocks: never plan above the card
        let budget = free.min(total).saturating_sub(reserve_bytes);
        let cap = if slots.is_none() {
            let loaded_blobs = self
                .weights
                .read()
                .expect("weights")
                .keys()
                .filter(|k| k.ends_with(".blob") && k.contains(".experts."))
                .count();
            let env_cap = std::env::var("LK_EXPERT_SLOTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&c| c > 0);
            env_cap.or((loaded_blobs > 0).then_some(loaded_blobs))
        } else {
            None
        };
        let mut local_slots = slots.unwrap_or_else(|| budget / slot_bytes.max(1));
        if slots.is_none() {
            if let Some(c) = cap {
                local_slots = local_slots.min(c);
            }
        }
        let peer_cap = if slots.is_none() {
            cap.map(|c| c.saturating_sub(local_slots))
        } else {
            None
        };
        // a second GPU becomes a peer tier: its slots are read over P2P, which
        // is ~10x faster than reading pinned host memory from a kernel
        let peer = self.alloc_peer_tier(slot_bytes, reserve_bytes.min(384 << 20), peer_cap);
        let peer_slots = peer.as_ref().map(|p| p.slots).unwrap_or(0);
        let tier = Arc::new(ExpertTier::new(
            slot_bytes,
            local_slots,
            peer,
            self.options.device,
        )?);
        let n = tier.capacity();
        eprintln!("expert tier: local {local_slots} slots + peer {peer_slots} slots");
        // Pre-warm GPU0/GPU1 cuBLAS handles and TC prefill ring buffers while
        // still in startup so the first multi-token prompt avoids a one-shot stall.
        if !self.no_tc_prefill {
            let peer_dev = tier.peer_device().unwrap_or(-1);
            let (exp_ffn, exp_hidden) = self
                .weight("blk.1.experts.0.gate")
                .map(|w| (w.rows() as i32, w.cols() as i32))
                .unwrap_or((1536, 1536));
            let _ = unsafe {
                ffi::lk_prefill_tc_warmup(
                    self.options.device,
                    peer_dev,
                    slot_bytes,
                    exp_hidden,
                    exp_ffn,
                )
            };
        }
        *guard = Some(tier);
        Ok(n)
    }

    /// A local-readable pointer for a tier slot: local slots pass through;
    /// peer slots are copied into a round-robin local scratch slot first (the
    /// copy is stream-ordered before the MoE kernel that reads it).
    #[allow(dead_code)]
    fn stage_slot(&self, tier: &ExpertTier, slot: usize) -> Result<*const u8> {
        if !tier.is_peer(slot) {
            return Ok(tier.ptr(slot));
        }
        // Stage peer experts into a local scratch slot with one bulk D2D copy
        // (~59 GB/s) and let the kernel read local HBM. The MoE kernels read
        // 36-byte blocks scattered across the row, which is far slower over
        // PCIe than a bulk copy + local read. LK_PEER_DIRECT skips the copy
        // (only worth it for kernels that stream peer memory contiguously).
        if std::env::var_os("LK_PEER_DIRECT").is_some() {
            return Ok(tier.ptr(slot));
        }
        let mut guard = self.peer_scratch.lock().expect("scratch");
        if guard.is_none() {
            let sb = tier.slot_bytes;
            // Cap peer staging scratch at ~256 MiB so large DeepSeek-V4.1 experts
            // (10-16 MiB/slot) don't consume 1+ GiB out of --vram-reserve-mib.
            let slots = ((256usize << 20) / sb.max(1)).clamp(4, 64);
            *guard = Some(PeerScratch {
                buf: DeviceBuffer::alloc((sb * slots).div_ceil(4))?,
                slot_bytes: sb,
                slots,
                next: 0,
            });
        }
        let sc = guard.as_mut().unwrap();
        let idx = sc.next % sc.slots;
        sc.next = sc.next.wrapping_add(1);
        let dst = unsafe { (sc.buf.as_mut_ptr() as *mut u8).add(idx * sc.slot_bytes) };
        check(
            unsafe {
                ffi::lk_cuda_copy_auto(
                    dst as *mut c_void,
                    tier.ptr(slot) as *const c_void,
                    sc.slot_bytes,
                )
            },
            "peer stage",
        )?;
        Ok(dst as *const u8)
    }

    /// BAR1 size of a device from sysfs (the P2P-mappable window).
    #[allow(dead_code)]
    fn peer_bar1_bytes(&self, device: i32) -> Option<usize> {
        let mut buf = [0i8; 64];
        if unsafe { ffi::lk_cuda_pci_bus_id(device, buf.as_mut_ptr(), buf.len() as i32) } != 0 {
            return None;
        }
        let id: String = buf
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8 as char)
            .collect();
        let id = id.trim().to_lowercase();
        let path = format!("/sys/bus/pci/devices/{id}/resource");
        let text = std::fs::read_to_string(path).ok()?;
        // line 1 (0-based) is BAR1: start end flags
        let line = text.lines().nth(1)?;
        let mut it = line.split_whitespace();
        let start = usize::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
        let end = usize::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
        if end < start || end == 0 {
            return None;
        }
        Some(end - start + 1)
    }

    /// Allocate resident expert slots on a second GPU operating as an
    /// independent Compute Peer: the peer runs NVFP4 MoE kernels locally at
    /// full GDDR7 bandwidth (~617 GB/s) and exchanges only tiny activation /
    /// partial-sum tensors (~6 KB/token), so PHB/PCIe bandwidth and BAR1 size
    /// never bottleneck weight reads.
    fn alloc_peer_tier(
        &self,
        slot_bytes: usize,
        _reserve_bytes: usize,
        max_slots: Option<usize>,
    ) -> Option<PeerSlots> {
        if std::env::var_os("LK_NO_PEER").is_some() || max_slots == Some(0) {
            return None;
        }
        let dev = self.options.device;
        for peer in 0..8i32 {
            if peer == dev {
                continue;
            }
            let (mut free, mut total) = (0usize, 0usize);
            if unsafe { ffi::lk_cuda_peer_free(peer, &mut free, &mut total) } != 0 || total == 0 {
                continue;
            }
            if unsafe { ffi::lk_peer_init(dev, peer) } != 0 {
                eprintln!("peer GPU {peer}: lk_peer_init failed, skipping peer compute tier");
                continue;
            }
            // Reserve headroom on peer GPU1 for MoE activations + N_SLOTS=8 prefill ring (512 MiB).
            // GPU1 never runs attention/engram/KV-cache, so do NOT inherit GPU0's 2 GiB reserve!
            let peer_reserve = 512usize << 20;
            let mut slots = free.saturating_sub(peer_reserve) / slot_bytes.max(1);
            if let Some(cap) = max_slots {
                slots = slots.min(cap);
            }
            if let Ok(v) = std::env::var("LK_PEER_SLOTS") {
                if let Ok(n) = v.parse::<usize>() {
                    slots = slots.min(n);
                }
            }
            if slots == 0 {
                continue;
            }
            let bytes = slots * slot_bytes;
            let ptr = unsafe { ffi::lk_cuda_malloc_on(peer, bytes) };
            if ptr.is_null() {
                continue;
            }
            eprintln!(
                "peer GPU {peer}: compute peer enabled, {slots} slots ({:.2} GiB local VRAM)",
                bytes as f64 / 1073741824.0
            );
            return Some(PeerSlots {
                ptr,
                device: peer,
                slots,
            });
        }
        None
    }

    /// A host-resident blob weight's bytes (for tier warm-up).
    pub fn weight_blob(&self, prefix: &str) -> Result<bytes::Bytes> {
        match &*self.weight(prefix)? {
            CudaWeight::HostPacked { data, .. } => Ok(data.clone()),
            _ => Err(EngineError::Backend(format!("{prefix} is not a host blob"))),
        }
    }

    /// Return `(gate, up, down)` host-packed raw byte slices for an expert
    /// loaded from GGUF or `.basalt` under `prefix` (e.g. `blk.0.experts.3`).
    pub fn host_expert_tri_bytes(
        &self,
        prefix: &str,
    ) -> Result<(bytes::Bytes, bytes::Bytes, bytes::Bytes)> {
        let get = |s: &str| -> Result<bytes::Bytes> {
            match &*self.weight(s)? {
                CudaWeight::HostPacked { data, .. } => Ok(data.clone()),
                CudaWeight::HostF32 { data, .. } => {
                    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    Ok(bytes::Bytes::from(bytes))
                }
                _ => Err(EngineError::Backend(format!(
                    "{s} is not a host expert weight"
                ))),
            }
        };
        Ok((
            get(&format!("{prefix}.gate"))?,
            get(&format!("{prefix}.up"))?,
            get(&format!("{prefix}.down"))?,
        ))
    }

    /// Byte size of one expert tier slot probed from `blk.{first_moe_layer}.experts.0`:
    /// uses `.blob` if present (`.basalt`), else `gate + up + down` byte length (GGUF).
    pub fn expert_slot_bytes(&self, first_moe_layer: usize) -> usize {
        let base = format!("blk.{first_moe_layer}.experts.0");
        if let Ok(b) = self.weight_blob(&format!("{base}.blob")) {
            return b.len();
        }
        if let Ok((g, u, d)) = self.host_expert_tri_bytes(&base) {
            return g.len() + u.len() + d.len();
        }
        0
    }

    /// Replace the backing host `Bytes` of a `HostPacked` weight (used after
    /// exclusive RAM staging) and invalidate cached expert pointer tables.
    pub fn rebind_host_weight(&self, prefix: &str, new_data: bytes::Bytes) -> Result<()> {
        let mut weights = self.weights.write().expect("weights");
        let Some(existing) = weights.get(prefix).cloned() else {
            return Err(EngineError::MissingWeight(prefix.to_string()));
        };
        let updated = match &*existing {
            CudaWeight::HostPacked {
                dtype, rows, cols, ..
            } => Arc::new(CudaWeight::HostPacked {
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
                data: new_data,
            }),
            _ => {
                return Err(EngineError::Backend(format!(
                    "{prefix}: rebind_host_weight requires HostPacked"
                )));
            }
        };
        weights.insert(prefix.to_string(), updated);
        drop(weights);
        self.invalidate_expert_meta();
        Ok(())
    }

    /// Clear cached per-layer host expert pointer tables after rebinding host buffers.
    pub fn invalidate_expert_meta(&self) {
        self.expert_meta.lock().expect("expert_meta").clear();
    }

    /// Install a bounded Tier-2 RAM LRU/heat cache for non-VRAM experts.
    pub fn init_host_expert_cache(&self, cache: Arc<host_cache::HostExpertCache>) {
        *self.host_expert_cache.lock().expect("host_cache") = Some(cache);
    }

    /// Return the installed Tier-2 host expert cache, if any.
    pub fn host_expert_cache(&self) -> Option<Arc<host_cache::HostExpertCache>> {
        self.host_expert_cache.lock().expect("host_cache").clone()
    }

    /// Snapshot of `(blk_layer, expert)` pairs currently resident in Tier-1 VRAM
    /// (local GPU 0 + peer GPU 1), for exclusive host RAM placement.
    pub fn resident_experts(&self) -> HashSet<(usize, usize)> {
        self.expert_tier
            .lock()
            .expect("tier")
            .as_ref()
            .map(|t| t.resident_experts())
            .unwrap_or_default()
    }

    /// (capacity, resident, hits, misses) of the expert tier.
    pub fn expert_tier_stats(&self) -> Option<(usize, usize, usize, usize)> {
        let guard = self.expert_tier.lock().expect("tier");
        guard.as_ref().map(|t| {
            (
                t.capacity(),
                t.resident(),
                t.hits.load(std::sync::atomic::Ordering::Relaxed) as usize,
                t.misses.load(std::sync::atomic::Ordering::Relaxed) as usize,
            )
        })
    }

    /// Warm the tier with an explicit list of `(blk_layer, expert)` pairs.
    pub fn warm_expert_tier_pairs(
        &self,
        pairs: &[(usize, usize)],
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let tier = self
            .expert_tier
            .lock()
            .expect("tier")
            .clone()
            .ok_or_else(|| EngineError::Backend("expert tier not initialized".into()))?;
        let n = tier.warm(pairs, blob)?;
        flush_pending_cpu_moe();
        unsafe { ffi::lk_cuda_synchronize() };
        Ok(n)
    }

    /// Warm the tier from a Basalt routing profile (`<version, layers,
    /// experts, slots, ranked>` then `ranked` x (`layer`, `expert`) u16),
    /// shifting 0-based profile layers by `first_moe_layer` (`1` for Hy4-flash,
    /// `0` for DeepSeek-V4.1).
    pub fn warm_expert_tier_from_profile(
        &self,
        path: &std::path::Path,
        first_moe_layer: usize,
        blob: &dyn Fn(usize, usize) -> Result<(*const u8, usize)>,
    ) -> Result<usize> {
        let prof = engine_core::profile::parse_expert_profile(path, first_moe_layer)?;
        self.warm_expert_tier_pairs(&prof.ranked, blob)
    }

    /// A device vector of `n` ones (grown on demand).
    fn ones_vector(&self, n: usize) -> Result<Arc<DeviceBuffer>> {
        let mut guard = self.ones.lock().expect("ones");
        if let Some((len, buf)) = guard.as_ref() {
            if *len >= n {
                return Ok(Arc::clone(buf));
            }
        }
        let len = n.max(16384);
        let buf = Arc::new(DeviceBuffer::from_slice(&vec![1f32; len])?);
        if guard.is_some() {
            bump_pool_drain_epoch();
        }
        *guard = Some((len, Arc::clone(&buf)));
        Ok(buf)
    }

    /// A host-resident weight uploaded for one call; device weights pass through.
    fn upload(&self, w: &Arc<CudaWeight>) -> Result<Arc<CudaWeight>> {
        match &**w {
            CudaWeight::HostPacked {
                dtype,
                rows,
                cols,
                data,
            } => Ok(Arc::new(CudaWeight::Packed {
                dtype: *dtype,
                rows: *rows,
                cols: *cols,
                data: Arc::new(DeviceBuffer::from_bytes(data)?),
            })),
            _ => Ok(Arc::clone(w)),
        }
    }

    fn host_input_i32(&self, v: &[i32]) -> Result<DeviceBuffer> {
        self.graph.host_input(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            v.len(),
        )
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
        // Tensor Core GEMM dispatch:
        // - Q8_0: warp-coalesced Split-K INT8 MMA (`k_gemm_q8_i8_warp_tc`, 0 FP16 VRAM scratch)
        //   wins once m >= 7 (or m == 6 on wide k >= 8192) up to m <= 64, eliminating the m=8
        //   dp4a register-spill cliff; cuBLAS FP16 TC handles m > 64 compute-bound prefills.
        // - PackedQ8R: dequant->FP16 + cuBLAS TC wins once m >= 12.
        // - Q4_0 (0.56 B/elem): 8-row RPW=2 GEMV beats TC up to m < 32 (huge win for DFly2 B=4 W=4!).
        // - Q4K / NVFP4 (4-row GEMV): TC wins once m >= 16.
        let allow_tc = !self.no_tc_gemm
            && match w {
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                } => m >= self.q8_tc_min_m || (self.q8_tc_min_m == 7 && m == 6 && k >= 8192),
                CudaWeight::PackedQ8R { .. } => m >= 12,
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    ..
                } => m >= 32,
                CudaWeight::Packed {
                    dtype: QuantType::Q4K,
                    ..
                } => m >= 9,
                _ => m >= 16,
            };
        match w {
            CudaWeight::Packed { dtype, data, .. } if allow_tc => {
                let dt = match dtype {
                    QuantType::Nvfp4 => Some(40),
                    other => {
                        let id = gguf_dtype_id(*other);
                        if id >= 0 {
                            Some(id)
                        } else {
                            None
                        }
                    }
                };
                if let Some(dt) = dt {
                    check(
                        unsafe {
                            ffi::lk_gemm_quant_fp16_tc(
                                dt,
                                data.as_ptr() as *const u8,
                                x_ptr,
                                out_ptr,
                                m as i32,
                                k as i32,
                                n as i32,
                            )
                        },
                        "gemm_quant_fp16_tc",
                    )?;
                } else {
                    for c in (0..m).step_by(4) {
                        let mc = (m - c).min(4);
                        self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                            out_ptr.add(c * n)
                        })?;
                    }
                }
            }
            CudaWeight::PackedQ8R { data, .. } if allow_tc => {
                check(
                    unsafe {
                        ffi::lk_gemm_quant_fp16_tc(
                            80,
                            data.as_ptr() as *const u8,
                            x_ptr,
                            out_ptr,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    },
                    "gemm_q8r_fp16_tc",
                )?;
            }
            CudaWeight::Bf16 { data, .. } => {
                check(
                    unsafe {
                        ffi::lk_cuda_linear_bf16(
                            x_ptr,
                            data.as_ptr() as *const u16,
                            out_ptr,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    },
                    "linear_bf16",
                )?;
            }
            CudaWeight::F32 { .. } if !gemv => {
                self.matmul_launch(x_ptr, m, k, w, n, out_ptr)?;
            }
            CudaWeight::Packed {
                dtype: QuantType::Q8_0
                    | QuantType::Q4_0
                    | QuantType::Q4K
                    | QuantType::Mxfp4
                    | QuantType::Iq4Nl,
                ..
            } => {
                // Q8_0, Q4_0, Q4_K, MXFP4, and IQ4_NL GEMV kernels handle up to 8 rows in a single
                // pass, halving weight bandwidth for 5..8-token decode/verify.
                for c in (0..m).step_by(8) {
                    let mc = (m - c).min(8);
                    self.matmul_launch(unsafe { x_ptr.add(c * k) }, mc, k, w, n, unsafe {
                        out_ptr.add(c * n)
                    })?;
                }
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
            CudaWeight::Bf16 { data, .. } => unsafe {
                ffi::lk_cuda_linear_bf16(
                    x,
                    data.as_ptr() as *const u16,
                    out,
                    m as i32,
                    k as i32,
                    n as i32,
                )
            },
            CudaWeight::HostPacked { .. } | CudaWeight::HostF32 { .. } => {
                return Err(EngineError::Backend(
                    "cuda: host weight reached matmul without upload".into(),
                ))
            }
            CudaWeight::Packed {
                dtype: QuantType::Nvfp4,
                data,
                rows,
                cols,
            } => {
                if m <= 4 {
                    unsafe {
                        ffi::lk_cuda_gemv_nvfp4(
                            x,
                            data.as_ptr() as *const u8,
                            out,
                            m as i32,
                            k as i32,
                            n as i32,
                        )
                    }
                } else {
                    let scratch = DeviceBuffer::alloc(rows * cols)?;
                    check(
                        unsafe {
                            ffi::lk_dequant_nvfp4(
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                k as i32,
                            )
                        },
                        "dequant_nvfp4",
                    )?;
                    unsafe {
                        ffi::lk_gemm_f32(x, scratch.as_ptr(), out, m as i32, k as i32, n as i32)
                    }
                }
            }
            CudaWeight::F32 { data, .. } if m == 1 && k.is_multiple_of(4) => unsafe {
                ffi::lk_cuda_gemv_f32_m1(x, data.as_ptr(), out, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. }
                if (2..=8).contains(&m) && n <= 1024 && k >= 512 && k.is_multiple_of(4) =>
            unsafe {
                ffi::lk_cuda_gemv_f32_split_m(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } if m <= 4 => unsafe {
                ffi::lk_cuda_gemv_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::F32 { data, .. } => unsafe {
                ffi::lk_gemm_f32(x, data.as_ptr(), out, m as i32, k as i32, n as i32)
            },
            CudaWeight::Packed {
                dtype:
                    dtype @ (QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Mxfp4 | QuantType::Iq4Nl),
                data,
                ..
            } if m <= 8 => match dtype {
                QuantType::Q8_0 if m == 1 && n <= 1024 && k >= 4096 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1_split(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0
                    if !self.no_dp4a
                        && k >= 1024
                        && k.is_multiple_of(32)
                        && ((n <= 65536 && (m >= 2 || k >= 1536)) || m >= 4) =>
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_dp4a(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 if m == 1 && !self.no_m1 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q8_0 if (2..=8).contains(&m) => {
                    let wp = data.as_ptr() as *const u8;
                    unsafe {
                        ffi::lk_cuda_gemv_q8_0_multi_m(
                            x, wp, wp, wp, wp, out, out, out, out, n as i32, 0, 0, 0, 1, m as i32,
                            k as i32,
                        )
                    }
                }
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
                QuantType::Mxfp4 => unsafe {
                    ffi::lk_cuda_gemv_mxfp4(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Iq4Nl => unsafe {
                    ffi::lk_cuda_gemv_iq4_nl(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                _ => unreachable!(),
            },
            CudaWeight::Packed { dtype, data, .. } if m <= 4 => match dtype {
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
                QuantType::Q5K => unsafe {
                    ffi::lk_cuda_gemv_q5_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q6K => unsafe {
                    ffi::lk_cuda_gemv_q6_k(
                        x,
                        data.as_ptr() as *const u8,
                        out,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Iq1S
                | QuantType::Iq1M
                | QuantType::Iq2Xxs
                | QuantType::Iq2Xs
                | QuantType::Iq2S
                | QuantType::Iq3Xxs
                | QuantType::Iq3S => unsafe {
                    ffi::lk_cuda_gemv_iq(
                        gguf_dtype_id(*dtype),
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
                let dt = gguf_dtype_id(*dtype);
                if dt < 0 {
                    return Err(EngineError::Backend(format!(
                        "no dequant kernel for {dtype}"
                    )));
                }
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
    /// Run `x[m, k] @ W[n, k]^T` where `w_ptr` points directly into a pinned
    /// device buffer (e.g. a Tier-1 `ExpertTier` slot) of packed quant `dtype`.
    #[allow(clippy::too_many_arguments)]
    fn matmul_device_ptr(
        &self,
        x: &DeviceBuffer,
        m: usize,
        k: usize,
        dtype: QuantType,
        w_ptr: *const u8,
        n: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let out = DeviceBuffer::alloc(m * n)?;
        let x_ptr = x.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let gemv = profile.matmul_kernel(m) == engine_core::MatmulKernel::Gemv;
        if dtype == QuantType::F32 {
            let r = if !gemv || m > 4 {
                unsafe {
                    ffi::lk_gemm_f32(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                }
            } else if m == 1 && k.is_multiple_of(4) {
                unsafe {
                    ffi::lk_cuda_gemv_f32_m1(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        k as i32,
                        n as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_cuda_gemv_f32(
                        x_ptr,
                        w_ptr as *const f32,
                        out_ptr,
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                }
            };
            check(r, "matmul_device_ptr f32")?;
            return Ok(self.tensor(vec![m, n], out));
        }
        let allow_tc = !self.no_tc_gemm
            && match dtype {
                QuantType::Q8_0 => m >= 24,
                QuantType::Q4_0 => m >= 32,
                _ => m >= 16,
            };
        if allow_tc {
            let dt = match dtype {
                QuantType::Nvfp4 => 40,
                other => gguf_dtype_id(other),
            };
            if dt >= 0 {
                check(
                    unsafe {
                        ffi::lk_gemm_quant_fp16_tc(
                            dt, w_ptr, x_ptr, out_ptr, m as i32, k as i32, n as i32,
                        )
                    },
                    "matmul_device_ptr tc",
                )?;
                return Ok(self.tensor(vec![m, n], out));
            }
        }
        let step = match dtype {
            QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Mxfp4 | QuantType::Iq4Nl => 8,
            _ => 4,
        };
        for c in (0..m).step_by(step) {
            let mc = (m - c).min(step);
            let xp = unsafe { x_ptr.add(c * k) };
            let op = unsafe { out_ptr.add(c * n) };
            let r = match dtype {
                QuantType::Nvfp4 => unsafe {
                    ffi::lk_cuda_gemv_nvfp4(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q8_0 if mc == 1 && !self.no_m1 => unsafe {
                    ffi::lk_cuda_gemv_q8_0_m1(xp, w_ptr, op, k as i32, n as i32)
                },
                QuantType::Q8_0 => unsafe {
                    ffi::lk_cuda_gemv_q8_0(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q4_0 => unsafe {
                    ffi::lk_cuda_gemv_q4_0(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Mxfp4 => unsafe {
                    ffi::lk_cuda_gemv_mxfp4(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Iq4Nl => unsafe {
                    ffi::lk_cuda_gemv_iq4_nl(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q4K => unsafe {
                    ffi::lk_cuda_gemv_q4_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q5K => unsafe {
                    ffi::lk_cuda_gemv_q5_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Q6K => unsafe {
                    ffi::lk_cuda_gemv_q6_k(xp, w_ptr, op, mc as i32, k as i32, n as i32)
                },
                QuantType::Iq1S
                | QuantType::Iq1M
                | QuantType::Iq2Xxs
                | QuantType::Iq2Xs
                | QuantType::Iq2S
                | QuantType::Iq3Xxs
                | QuantType::Iq3S => unsafe {
                    ffi::lk_cuda_gemv_iq(
                        gguf_dtype_id(dtype),
                        xp,
                        w_ptr,
                        op,
                        mc as i32,
                        k as i32,
                        n as i32,
                    )
                },
                other => {
                    let dt = gguf_dtype_id(other);
                    if dt < 0 {
                        return Err(EngineError::Backend(format!(
                            "matmul_device_ptr: unsupported dtype {other}"
                        )));
                    }
                    let scratch = DeviceBuffer::alloc(n * k)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_dequant_rows(
                                dt,
                                w_ptr,
                                scratch.as_mut_ptr(),
                                n as i32,
                                k as i32,
                            )
                        },
                        "matmul_device_ptr dequant",
                    )?;
                    unsafe {
                        ffi::lk_gemm_f32(xp, scratch.as_ptr(), op, mc as i32, k as i32, n as i32)
                    }
                }
            };
            check(r, "matmul_device_ptr")?;
        }
        Ok(self.tensor(vec![m, n], out))
    }

    /// Evaluate one STQ-Trellis `PAIR1` v8 expert whose full blob
    /// `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]` lives at `base_dev`.
    #[allow(clippy::too_many_arguments)]
    fn eval_stq_pair1_expert_device(
        &self,
        xe: &DeviceBuffer,
        n: usize,
        hidden: usize,
        ff: usize,
        limit: f32,
        base_dev: *const u8,
        gu_n: u8,
        up_n: u8,
        d_n: u8,
    ) -> Result<DeviceBuffer> {
        let (Some(gu_r), Some(up_r), Some(d_r)) = (
            gguf::stq::stq_pair1_rate_idx(gu_n),
            gguf::stq::stq_pair1_rate_idx(up_n),
            gguf::stq::stq_pair1_rate_idx(d_n),
        ) else {
            return Err(EngineError::Backend(format!(
                "invalid STQ PAIR1 rates ({gu_n}, {up_n}, {d_n})"
            )));
        };
        let g_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, gu_r);
        let u_bytes = gguf::stq::stq_pair1_trellis_bytes(ff, hidden, up_r);
        let d_bytes = gguf::stq::stq_pair1_trellis_bytes(hidden, ff, d_r);
        let tail = unsafe { base_dev.add(g_bytes + u_bytes + d_bytes) };
        let suh_g = tail;
        let svh_g = unsafe { tail.add(2 * hidden) };
        let suh_u = unsafe { tail.add(2 * (hidden + ff)) };
        let svh_u = unsafe { tail.add(2 * (2 * hidden + ff)) };
        let suh_d = unsafe { tail.add(2 * (2 * hidden + 2 * ff)) };
        let svh_d = unsafe { tail.add(2 * (2 * hidden + 3 * ff)) };

        let g_buf = DeviceBuffer::alloc(n * ff)?;
        let u_buf = DeviceBuffer::alloc(n * ff)?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev,
                    gu_r as i32,
                    suh_g,
                    svh_g,
                    xe.as_ptr(),
                    g_buf.as_mut_ptr(),
                    n as i32,
                    hidden as i32,
                    ff as i32,
                )
            },
            "stq pair1 gate",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev.add(g_bytes),
                    up_r as i32,
                    suh_u,
                    svh_u,
                    xe.as_ptr(),
                    u_buf.as_mut_ptr(),
                    n as i32,
                    hidden as i32,
                    ff as i32,
                )
            },
            "stq pair1 up",
        )?;
        let g_t = self.tensor(vec![n, ff], g_buf);
        let u_t = self.tensor(vec![n, ff], u_buf);
        let act = self.silu_mul_clamped(&g_t, &u_t, limit)?;
        let act_buf = self.buf(&act)?;
        let out_buf = DeviceBuffer::alloc(n * hidden)?;
        check(
            unsafe {
                ffi::lk_cuda_stq_pair1_matvec(
                    base_dev.add(g_bytes + u_bytes),
                    d_r as i32,
                    suh_d,
                    svh_d,
                    act_buf.as_ptr(),
                    out_buf.as_mut_ptr(),
                    n as i32,
                    ff as i32,
                    hidden as i32,
                )
            },
            "stq pair1 down",
        )?;
        Ok(out_buf)
    }

    /// Multi-quant 3-tier MoE execution (`VRAM Tier 1 -> RAM Tier 2 -> SSD Tier 3`)
    /// for GGUF and `.basalt` v5 experts (`MXFP4`, `IQ1`–`IQ4`, `Q4_K`–`Q8_0`, `F32`, ...).
    /// Each Tier-1 VRAM slot holds contiguous `[gate | up | down]` bytes.
    #[allow(clippy::too_many_arguments)]
    fn moe_blob_tier_generic(
        &self,
        x: &Arc<DeviceBuffer>,
        by_expert: &[Vec<(usize, f32)>],
        prefix: &str,
        m: usize,
        hidden: usize,
        limit: f32,
        tier: &Arc<ExpertTier>,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let layer: usize = prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .unwrap_or(0);
        let _ = tier.begin_layer(layer)?;
        let host_cache = self.host_expert_cache();
        let out = DeviceBuffer::zeroed(m * hidden)?;
        let mut assemble_buf: Vec<u8> = Vec::new();

        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let wg_meta = self.weight(&format!("{ep}.gate"))?;
            let wu_meta = self.weight(&format!("{ep}.up"))?;
            let wd_meta = self.weight(&format!("{ep}.down"))?;
            let ff = wg_meta.rows();
            let (g_dtype, g_bytes) = weight_dtype_and_bytes(&wg_meta);
            let (u_dtype, u_bytes) = weight_dtype_and_bytes(&wu_meta);
            let (d_dtype, d_bytes) = weight_dtype_and_bytes(&wd_meta);
            let is_stq = matches!(g_dtype, QuantType::StqPair1(_));
            let total_bytes = if is_stq {
                g_bytes + u_bytes + d_bytes + gguf::stq::stq_pair1_tail_bytes(hidden, ff)
            } else {
                g_bytes + u_bytes + d_bytes
            };
            let scales = self.weight(&format!("{ep}.scales"))?;
            let sc = read_expert_scales(&scales)?;

            // Tier-1 VRAM lookup -> on miss, resolve from Tier-2 RAM cache (or Tier-3 SSD) and fill Tier-1.
            let slot = match tier.lookup(layer, e) {
                Some(s) => s,
                None => {
                    let (src_ptr, src_len) = if let Some(hc) = &host_cache {
                        hc.get_or_load_pinned(layer, e)?
                    } else if let Ok(blob) = self.weight_blob(&format!("{ep}.blob")) {
                        (blob.as_ptr(), blob.len().min(total_bytes))
                    } else {
                        let (gb, ub, db) = self.host_expert_tri_bytes(&ep)?;
                        assemble_buf.clear();
                        assemble_buf.reserve(total_bytes);
                        assemble_buf.extend_from_slice(&gb);
                        assemble_buf.extend_from_slice(&ub);
                        assemble_buf.extend_from_slice(&db);
                        (assemble_buf.as_ptr(), assemble_buf.len())
                    };
                    tier.miss(layer, e, src_ptr, src_len, true, false)?
                        .ok_or_else(|| {
                            EngineError::Backend(format!(
                                "moe_blob_tier_generic: failed to fill slot for {ep}"
                            ))
                        })?
                }
            };
            tier.pin(slot);
            let base_dev = self.stage_slot(tier, slot)?;

            let n = members.len();
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let wts: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let d_w = DeviceBuffer::from_slice(&wts)?;
            let d_t = DeviceBuffer::from_slice_bytemuck(&tidx)?;
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            let d_rows = self.host_input_u32(&rows)?;
            let xe = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_gather_rows(
                        x.as_ptr(),
                        d_rows.as_ptr() as *const i32,
                        xe.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic gather",
            )?;

            let db: Arc<DeviceBuffer> = if let (
                QuantType::StqPair1(gu_n),
                QuantType::StqPair1(up_n),
                QuantType::StqPair1(d_n),
            ) = (g_dtype, u_dtype, d_dtype)
            {
                Arc::new(self.eval_stq_pair1_expert_device(
                    &xe, n, hidden, ff, limit, base_dev, gu_n, up_n, d_n,
                )?)
            } else {
                let gate_ptr = base_dev;
                let up_ptr = unsafe { base_dev.add(g_bytes) };
                let down_ptr = unsafe { base_dev.add(g_bytes + u_bytes) };
                let g = self.matmul_device_ptr(&xe, n, hidden, g_dtype, gate_ptr, ff, profile)?;
                let u = self.matmul_device_ptr(&xe, n, hidden, u_dtype, up_ptr, ff, profile)?;
                let g = if sc[0] != 1.0 {
                    self.scale(&g, sc[0])?
                } else {
                    g
                };
                let u = if sc[1] != 1.0 {
                    self.scale(&u, sc[1])?
                } else {
                    u
                };
                let act = self.silu_mul_clamped(&g, &u, limit)?;
                let act_buf = self.buf(&act)?;
                let d =
                    self.matmul_device_ptr(act_buf, n, ff, d_dtype, down_ptr, hidden, profile)?;
                let d = if sc[2] != 1.0 {
                    self.scale(&d, sc[2])?
                } else {
                    d
                };
                Arc::clone(self.buf(&d)?)
            };
            let weighted = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_mul_rows(
                        db.as_ptr(),
                        d_w.as_ptr(),
                        weighted.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic weights",
            )?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        weighted.as_ptr(),
                        out.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob_tier_generic scatter",
            )?;
            // All kernels reading this slot are enqueued in FIFO order on g_stream;
            // unpin now so wide prefills work even when active experts > tier slots.
            tier.unpin_all();
        }
        tier.unpin_all();
        if let Some(hc) = &host_cache {
            hc.unpin_all();
        }
        Ok(self.tensor(vec![m, hidden], out))
    }

    /// Whether the expert layer under `prefix` uses NVFP4 blobs (Hy4-flash fast path).
    fn is_nvfp4_blob_layer(&self, prefix: &str) -> bool {
        if !self.has_weight(&format!("{prefix}.0.blob")) {
            return false;
        }
        matches!(
            self.weight(&format!("{prefix}.0.gate")),
            Ok(w) if matches!(
                &*w,
                CudaWeight::HostPacked { dtype: QuantType::Nvfp4, .. }
                    | CudaWeight::Packed { dtype: QuantType::Nvfp4, .. }
            )
        )
    }
}

fn weight_dtype_and_bytes(w: &CudaWeight) -> (QuantType, usize) {
    match w {
        CudaWeight::F32 { rows, cols, .. } | CudaWeight::HostF32 { rows, cols, .. } => {
            (QuantType::F32, rows * cols * 4)
        }
        CudaWeight::Packed {
            dtype, rows, cols, ..
        } => {
            let bs = dtype.block_size();
            let bpb = dtype.bytes_per_block().unwrap_or(0);
            (*dtype, rows * (cols / bs) * bpb)
        }
        CudaWeight::HostPacked { dtype, data, .. } => (*dtype, data.len()),
        CudaWeight::PackedQ8R { rows, cols, .. } => (QuantType::Q8_0, rows * (cols / 32) * 34),
        CudaWeight::Bf16 { rows, cols, .. } => (QuantType::Bf16, rows * cols * 2),
    }
}

impl CudaBackend {}

/// Whether the expert weight under `prefix` is a packed device tensor.
fn experts_packed(be: &CudaBackend, prefix: &str) -> bool {
    matches!(be.weight(prefix), Ok(w) if matches!(&*w, CudaWeight::Packed { .. }))
}

/// Whether the expert weight under `prefix` is a packed GPU tensor supported by
/// the fused device-side MoE kernels (`Q8_0` or `Q4_K`), enabling CUDA Graph capture.
fn experts_fused_packed(be: &CudaBackend, prefix: &str) -> bool {
    matches!(
        be.weight(prefix),
        Ok(w) if matches!(
            &*w,
            CudaWeight::Packed {
                dtype: QuantType::Q8_0 | QuantType::Q4K,
                ..
            }
        )
    )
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
                        QuantType::Q8_0 | QuantType::Q4K | QuantType::Mxfp4 | QuantType::Iq4Nl => {}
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
            CudaWeight::Packed { dtype, .. } => gguf_dtype_id(*dtype),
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
    let out = DeviceBuffer::alloc(hidden)?;
    check(
        unsafe {
            ffi::lk_moe_gate_up(
                x.as_ptr(),
                t.gate.as_ptr() as *const *const u8,
                t.up.as_ptr() as *const *const u8,
                d_ids.as_ptr() as *const i32,
                act.as_mut_ptr(),
                t.dtype,
                1,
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
                1,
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
        let (m, hidden) = input.try_dims2("moe")?;
        let (rows, n_experts) = router_logits.try_dims2("router")?;
        let shared_ok = match shared {
            None => true,
            Some(sh) => {
                experts_packed(self, &format!("{}.gate_proj", sh.prefix))
                    && matches!(self.weight(&sh.gate_prefix), Ok(w) if matches!(&*w, CudaWeight::F32 { .. }))
            }
        };
        if (1..=32).contains(&m) && rows == m && k <= 16 && shared_ok {
            if let Ok(t) = expert_tables(self, prefix) {
                if let Some(out) = self.replaying() {
                    return Ok(out);
                }
                let n_routed = k;
                let n_sel = k + usize::from(shared.is_some());
                let (x, r) = (self.buf(input)?, self.buf(router_logits)?);
                let d_ids = DeviceBuffer::alloc(m * n_sel)?;
                let d_w = DeviceBuffer::alloc(m * n_sel)?;
                let (sg, su, sd, sdtype, gate_w_ptr) = match shared {
                    None => (
                        std::ptr::null::<u8>(),
                        std::ptr::null::<u8>(),
                        std::ptr::null::<u8>(),
                        0,
                        std::ptr::null::<f32>(),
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
                        let g = self.weight(&format!("{}.gate_proj", sh.prefix))?;
                        let u = self.weight(&format!("{}.up_proj", sh.prefix))?;
                        let d = self.weight(&format!("{}.down_proj", sh.prefix))?;
                        let ptr = |w: &Arc<CudaWeight>| -> Result<(*const u8, i32)> {
                            match &**w {
                                CudaWeight::Packed { dtype, data, .. } => {
                                    Ok((data.as_ptr() as *const u8, gguf_dtype_id(*dtype)))
                                }
                                _ => Err(EngineError::Backend(
                                    "cuda: shared expert must be packed".into(),
                                )),
                            }
                        };
                        let (gp, _) = ptr(&g)?;
                        let (up, _) = ptr(&u)?;
                        let (dp, dt) = ptr(&d)?;
                        (gp, up, dp, dt, gate_ptr)
                    }
                };
                if n_experts <= 256 {
                    check(
                        unsafe {
                            ffi::lk_topk_softmax_m(
                                r.as_ptr(),
                                x.as_ptr(),
                                gate_w_ptr,
                                m as i32,
                                hidden as i32,
                                n_experts as i32,
                                n_routed as i32,
                                normalize as i32,
                                d_ids.as_mut_ptr() as *mut i32,
                                d_w.as_mut_ptr(),
                                n_experts as i32,
                            )
                        },
                        "topk_softmax_m",
                    )?;
                } else {
                    let d_gate = if !gate_w_ptr.is_null() {
                        Some(DeviceBuffer::alloc(m)?)
                    } else {
                        None
                    };
                    for tok in 0..m {
                        let sgate = if let Some(ref dg) = d_gate {
                            check(
                                unsafe {
                                    ffi::lk_shared_gate(
                                        x.as_ptr().add(tok * hidden),
                                        gate_w_ptr,
                                        hidden as i32,
                                        dg.as_mut_ptr().add(tok),
                                    )
                                },
                                "shared_gate",
                            )?;
                            unsafe { dg.as_ptr().add(tok) }
                        } else {
                            std::ptr::null()
                        };
                        check(
                            unsafe {
                                ffi::lk_topk_softmax(
                                    r.as_ptr().add(tok * n_experts),
                                    n_experts as i32,
                                    n_routed as i32,
                                    normalize as i32,
                                    (d_ids.as_mut_ptr() as *mut i32).add(tok * n_sel),
                                    d_w.as_mut_ptr().add(tok * n_sel),
                                    sgate,
                                    n_experts as i32,
                                )
                            },
                            "topk_softmax",
                        )?;
                    }
                }
                let act = DeviceBuffer::alloc(m * n_sel * t.ffn)?;
                let out = DeviceBuffer::alloc(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_moe_gate_up(
                            x.as_ptr(),
                            t.gate.as_ptr() as *const *const u8,
                            t.up.as_ptr() as *const *const u8,
                            d_ids.as_ptr() as *const i32,
                            act.as_mut_ptr(),
                            t.dtype,
                            m as i32,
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
                            m as i32,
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
                return Ok(self.tensor(vec![m, hidden], out));
            }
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

    /// Inner MLA attention implementation shared by `mla_attention` (FP32 `q`)
    /// and `mla_block` (zero-copy preloaded FP16 `g_mla_q_fp16` when `q_opt` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn mla_attention_inner(
        &self,
        q_opt: Option<&TensorHandle>,
        n_tokens: usize,
        n_heads: usize,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
        record_output: bool,
    ) -> Result<TensorHandle> {
        if n_tokens > 64 && self.graph.mode() == graph::Mode::Idle {
            self.evict_dfly_graphs();
        }
        let row_len = k.try_dims2("mla k")?.1;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("mla_attention: no KV cache for {layer_prefix}"))
            })?;
        if layer.head_dim != row_len || layer.num_kv_heads != 1 || kv_lora > row_len {
            return Err(EngineError::Backend(format!(
                "mla_attention: cache {layer_prefix} is {} x {}, q row {row_len}, kv_lora {kv_lora}",
                layer.num_kv_heads, layer.head_dim
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        if sinks.len != n_heads {
            return Err(EngineError::WeightShape {
                prefix: sinks_prefix.to_string(),
                expected: vec![n_heads],
                got: vec![sinks.len],
            });
        }
        if let KvStorage::MlaInt8 {
            kv_lora: l_kv_lora,
            rope: l_rope,
        } = layer.storage
        {
            if kv_lora != l_kv_lora || (row_len - kv_lora) != l_rope {
                return Err(EngineError::Backend(format!(
                    "mla_attention: MlaInt8 cache {layer_prefix} is ({l_kv_lora}+{l_rope}), got ({kv_lora}+{})",
                    row_len - kv_lora
                )));
            }
        }
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;

        // SWA ring layers write/read a compact per-sequence ring instead of the full page pool.
        let mut ring_guard = layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let (kc_ptr_mut, ring_bases_dev, ring_cap_i32, write_slots_dev) = if let Some(
            ref mut ring,
        ) = ring_guard
        {
            let n_seqs = ctx.seq_lens.len();
            let mut ring_bases = Vec::with_capacity(n_seqs);
            let mut write_slots = vec![-1i32; n_tokens];
            let rcap = ring.ring_cap;
            for seq in 0..n_seqs {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                if ring.window + n_new > rcap {
                    return Err(EngineError::Backend(format!(
                            "swa ring overflow on {layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                            ring.window
                        )));
                }
                let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                let rslot = ring.slot_for(seq_id)?;
                let base = (rslot * rcap) as i32;
                ring_bases.push(base);
                let kv_len = ctx.seq_lens[seq] as usize;
                let start_pos = kv_len - n_new;
                for j in 0..n_new {
                    let pos = start_pos + j;
                    write_slots[qs + j] = base + (pos % rcap) as i32;
                }
            }
            let d_rb = self.host_input_i32(&ring_bases)?;
            let d_ws = self.host_input_i32(&write_slots)?;
            (ring.buf.as_mut_ptr(), Some(d_rb), rcap as i32, d_ws)
        } else {
            let d_ws = self.host_input_i32(ctx.slot_mapping)?;
            (layer.k.as_mut_ptr(), None, 0i32, d_ws)
        };
        let ring_bases_ptr = ring_bases_dev
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);

        // sparse selection: prefer explicit host list if provided, otherwise consume
        // GPU-resident cell list staged by `hy4_indexer_paged_select_device` (zero D2H/H2D!).
        let pending_sel = self
            .pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        let mut _keep_sel_host: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let mut _keep_sel_arc: Option<Arc<CudaSparseSel>> = None;
        let (sel_ptr, nsel_ptr, max_sel) = match selected {
            Some(lists) if !lists.is_empty() => {
                let max_sel = lists.iter().map(Vec::len).max().unwrap_or(0);
                let mut flat = vec![0i32; lists.len() * max_sel];
                let mut counts = vec![0i32; lists.len()];
                for (i, l) in lists.iter().enumerate() {
                    counts[i] = l.len() as i32;
                    flat[i * max_sel..i * max_sel + l.len()].copy_from_slice(l);
                }
                let d_sel = self.host_input_i32(&flat)?;
                let d_nsel = self.host_input_i32(&counts)?;
                let sp = d_sel.as_ptr() as *const i32;
                let np = d_nsel.as_ptr() as *const i32;
                _keep_sel_host = Some((d_sel, d_nsel));
                (sp, np, max_sel as i32)
            }
            _ => match pending_sel {
                Some(p) if p.sel.n_rows == n_tokens && p.sel.max_sel > 0 => {
                    let sp = p.sel.d_sel.as_ptr() as *const i32;
                    let np = p.sel.d_nsel.as_ptr() as *const i32;
                    let ms = p.sel.max_sel as i32;
                    _keep_sel_arc = Some(p.sel);
                    (sp, np, ms)
                }
                _ => (std::ptr::null(), std::ptr::null(), 0),
            },
        };
        if self.graph.mode() == graph::Mode::Replaying {
            drop(ring_guard);
            if record_output {
                return self
                    .replaying()
                    .ok_or_else(|| EngineError::Backend("mla_attention replay".into()));
            }
            return Ok(TensorHandle::new(
                vec![n_tokens, n_heads * kv_lora],
                Arc::new(()),
            ));
        }
        let qb_opt = match q_opt {
            Some(q) => Some(self.buf(q)?),
            None => None,
        };
        let kb = self.buf(k)?;

        match layer.storage {
            KvStorage::MlaInt8 { .. } => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_i8_mla(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            kv_lora as i32,
                            (row_len - kv_lora) as i32,
                        )
                    },
                    "mla kv_write i8",
                )?;
            }
            KvStorage::F16 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_f16(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write f16",
                )?;
            }
            KvStorage::StdInt8 => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: StdInt8 KV storage invalid for MLA layer {layer_prefix}"
                )));
            }
            KvStorage::F32 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single(
                            kb.as_ptr(),
                            kc_ptr_mut,
                            write_slots_dev.as_ptr() as *const i32,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write",
                )?;
            }
        }
        let out = DeviceBuffer::alloc(n_tokens * n_heads * kv_lora)?;
        let max_kv = if max_sel > 0 {
            max_sel
        } else {
            let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
            if window > 0 && m > window as i32 {
                m = window as i32;
            }
            m
        };
        let q_ptr = qb_opt.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        let rc = match layer.storage {
            KvStorage::MlaInt8 { .. } => unsafe {
                ffi::lk_mla_attention_i8(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out.as_mut_ptr(),
                )
            },
            KvStorage::F16 => {
                if q_ptr.is_null() {
                    return Err(EngineError::Backend(
                        "mla_attention: null FP32 q with F16 KV storage".into(),
                    ));
                }
                unsafe {
                    ffi::lk_mla_attention_f16(
                        q_ptr,
                        kc_ptr_mut as *const c_void,
                        sinks.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        kv_lora as i32,
                        (row_len - kv_lora) as i32,
                        1.0 / (scale_dim as f32).sqrt(),
                        window as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel,
                        ring_bases_ptr,
                        ring_cap_i32,
                        max_kv,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                }
            }
            KvStorage::StdInt8 => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: StdInt8 KV storage invalid for MLA layer {layer_prefix}"
                )));
            }
            KvStorage::F32 => {
                if q_ptr.is_null() {
                    return Err(EngineError::Backend(
                        "mla_attention: null FP32 q with F32 KV storage".into(),
                    ));
                }
                unsafe {
                    ffi::lk_mla_attention(
                        q_ptr,
                        kc_ptr_mut as *const f32,
                        sinks.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        kv_lora as i32,
                        (row_len - kv_lora) as i32,
                        1.0 / (scale_dim as f32).sqrt(),
                        window as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel,
                        ring_bases_ptr,
                        ring_cap_i32,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                }
            }
        };
        drop(ring_guard);
        check(rc, "mla_attention")?;
        if record_output {
            Ok(self.tensor(vec![n_tokens, n_heads * kv_lora], out))
        } else {
            Ok(self.tensor_unrecorded(vec![n_tokens, n_heads * kv_lora], out))
        }
    }

    /// Zero-copy map a host-resident Q8_0 embedding table (`<= 1 GiB`) so GPU
    /// kernels can gather individual rows over PCIe with zero VRAM overhead.
    fn try_map_host_q8_embd(&self, prefix: &str) -> Option<Arc<MappedHostSlice>> {
        if std::env::var_os("LK_NO_MAPPED_EMBD").is_some() {
            return None;
        }
        {
            let cache = self.mapped_embd.lock().expect("mapped_embd");
            if let Some(entry) = cache.get(prefix) {
                return entry.clone();
            }
        }
        let w = self.weight(prefix).ok()?;
        let CudaWeight::HostPacked {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data,
        } = &*w
        else {
            return None;
        };
        if *rows == 0 || *cols == 0 || !cols.is_multiple_of(32) || data.is_empty() {
            return None;
        }
        let expected = (*rows) * (*cols / 32) * 34;
        if data.len() < expected || data.len() > (1usize << 30) {
            return None;
        }
        let raw_ptr = data.as_ptr() as usize;
        let page_size = 4096usize;
        let page_start = raw_ptr & !(page_size - 1);
        let page_end = (raw_ptr + data.len()).div_ceil(page_size) * page_size;
        let page_len = page_end - page_start;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::lk_cuda_host_register_mapped(
                page_start as *mut c_void,
                page_len,
                data.as_ptr() as *const c_void,
                &mut dev_ptr,
            )
        };
        let mapped = if rc == 0 && !dev_ptr.is_null() {
            Some(Arc::new(MappedHostSlice {
                page_ptr: page_start as *mut c_void,
                dev_ptr: dev_ptr as *const u8,
                rows: *rows,
                cols: *cols,
                _keepalive: Arc::clone(&w),
            }))
        } else {
            None
        };
        self.mapped_embd
            .lock()
            .expect("mapped_embd")
            .insert(prefix.to_string(), mapped.clone());
        mapped
    }

    /// Eagerly build the 2-bit screening index for large Q8_0 output heads during
    /// `finish_loading()` so VRAM is reserved before KV cache / expert tier allocation
    /// (avoiding transient low-free-VRAM fallback on first decode step).
    fn try_prebuild_q8_screen(&self, prefix: &str) {
        if std::env::var_os("LK_NO_SCREEN_HEAD").is_some() {
            return;
        }
        let Ok(w) = self.weight(prefix) else {
            return;
        };
        let CudaWeight::Packed {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data: w_q8,
        } = &*w
        else {
            return;
        };
        let (rows, k) = (*rows, *cols);
        if rows < 32768 || !k.is_multiple_of(64) || k > 8192 {
            return;
        }
        let mut map = self.q8_screens.lock().expect("q8_screens");
        if matches!(map.get(prefix), Some(Some(_))) {
            return;
        }
        let nb64 = k / 64;
        let codes_u32 = rows * nb64 * 4;
        let scales_f32 = (rows * nb64).div_ceil(2);
        let need_bytes = (codes_u32 + scales_f32) * 4;
        let free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
        if free < need_bytes + (64 << 20) {
            return;
        }
        if let (Ok(codes), Ok(scales)) = (
            DeviceBuffer::alloc_exact_bytes(codes_u32 * 4),
            DeviceBuffer::alloc_exact_bytes(scales_f32 * 4),
        ) {
            let rc = unsafe {
                ffi::lk_build_q8_screen2(
                    w_q8.as_ptr() as *const u8,
                    codes.as_mut_ptr() as *mut u32,
                    scales.as_mut_ptr() as *mut c_void,
                    rows as i32,
                    k as i32,
                )
            };
            if rc == 0 {
                map.insert(
                    prefix.to_string(),
                    Some(Arc::new(Q8Screen2 {
                        rows,
                        cols: k,
                        codes,
                        scales,
                    })),
                );
            }
        }
    }

    /// Run GPU paged indexer top-k + pool-to-cell expansion, staging the result
    /// into `pending_mla_sel` and returning the shared `Arc<CudaSparseSel>` with
    /// zero host syncs.
    #[allow(clippy::too_many_arguments)]
    fn run_hy4_indexer_paged_select_gpu(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        use_async_alloc: bool,
    ) -> Result<Option<Option<Arc<CudaSparseSel>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        if n_tokens == 0 || keep_pools == 0 || max_sel == 0 {
            return Ok(Some(None));
        }
        let mut meta = vec![0i32; 3 * n_tokens];
        let mut max_vis_i32 = 0i32;
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                let vis = (rank / kpool).min(total_pools) as i32;
                meta[t] = seq as i32;
                meta[n_tokens + t] = vis;
                meta[2 * n_tokens + t] = rank as i32;
                if vis > max_vis_i32 {
                    max_vis_i32 = vis;
                }
            }
        }
        let max_vis = max_vis_i32.max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_meta = self.host_input_i32(&meta)?;
        let p_tseq = d_meta.as_ptr() as *const i32;
        let p_tvis = unsafe { p_tseq.add(n_tokens) };
        let p_trank = unsafe { p_tseq.add(2 * n_tokens) };
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    p_tseq,
                    p_tvis,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let use_sparse_pool = use_async_alloc && n_tokens <= 32;
        let d_sel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens * max_sel)?
        } else {
            DeviceBuffer::alloc(n_tokens * max_sel)?
        };
        let d_nsel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens)?
        } else {
            DeviceBuffer::alloc(n_tokens)?
        };
        check(
            unsafe {
                ffi::lk_hy4_idx_expand_pools_to_cells(
                    d_out_pools as *const i32,
                    d_out_counts as *const i32,
                    p_tseq,
                    p_trank,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.block_size as i32,
                    kpool as i32,
                    keep_pools as i32,
                    max_sel as i32,
                    n_tokens as i32,
                    d_sel.as_mut_ptr() as *mut i32,
                    d_nsel.as_mut_ptr() as *mut i32,
                )
            },
            "hy4_idx_expand_pools_to_cells",
        )?;
        let sel = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel,
            n_rows: n_tokens,
        });
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .insert(
                layer_prefix.to_string(),
                PendingMlaSel {
                    sel: Arc::clone(&sel),
                },
            );
        Ok(Some(Some(sel)))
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
        // Avoid uploading duplicate per-head slices (`blk.L.attn_k_b.h0..`) when
        // the parent 3-D tensor (`blk.L.attn_k_b`) is already loaded on GPU:
        // bind a zero-VRAM DeviceBuffer::view into the parent allocation.
        if let Some((parent, head_str)) = prefix.rsplit_once(".h") {
            if let Ok(head_idx) = head_str.parse::<usize>() {
                let maybe_view = {
                    let map = self.weights.read().expect("weights");
                    map.get(parent).and_then(|pw| match &**pw {
                        CudaWeight::Packed {
                            dtype,
                            cols: pcols,
                            data: pdata,
                            ..
                        } if *dtype == weight.dtype && *pcols == cols => {
                            let bpb = dtype.bytes_per_block()?;
                            let row_bytes = (cols / dtype.block_size()) * bpb;
                            let head_bytes = rows * row_bytes;
                            let off = head_idx * head_bytes;
                            if off + head_bytes <= pdata.len * 4 {
                                Some(CudaWeight::Packed {
                                    dtype: *dtype,
                                    rows,
                                    cols,
                                    data: Arc::new(pdata.view(off, head_bytes.div_ceil(4))),
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                };
                if let Some(view_w) = maybe_view {
                    self.weights
                        .write()
                        .expect("weights")
                        .insert(prefix.to_string(), Arc::new(view_w));
                    return Ok(());
                }
            }
        }
        // Keep tiny per-expert scales on host to avoid 20k GPU mallocs and per-expert D2H syncs.
        if self.options.host_experts
            && prefix.contains(".experts.")
            && prefix.ends_with(".scales")
            && weight.dtype == QuantType::F32
        {
            let f = gguf::dequant::dequantize_weight(&weight)?;
            self.weights.write().expect("weights").insert(
                prefix.to_string(),
                Arc::new(CudaWeight::HostF32 {
                    rows,
                    cols,
                    data: f,
                }),
            );
            return Ok(());
        }
        // packed tables go through the q8_0 gather kernel
        let packed_ok = self.options.packed
            // the depthwise conv reads f32 taps
            && !prefix.ends_with("conv1d")
            && gguf_dtype_id(weight.dtype) >= 0;
        let gpu_embd = self.gpu_embd;
        let host_ok = is_host_weight(prefix, self.options.host_experts, gpu_embd)
            && (gguf_dtype_id(weight.dtype) >= 0
                || matches!(
                    weight.dtype,
                    QuantType::Nvfp4 | QuantType::E4M3 | QuantType::Mxfp8 | QuantType::StqPair1(_)
                ))
            && weight.shape.len() == 2;
        // Keep large untied token embedding tables (>= 128 MiB, e.g. Qwen4 515 MiB)
        // on host RAM so 262k int8 KV fits on a single 24 GB GPU; `finish_loading`
        // re-uploads it if the model ties embeddings (no separate `lm_head`).
        let large_host_embed = prefix == "model.embed_tokens"
            && weight.data.len() >= (128 << 20)
            && weight.shape.len() == 2
            && !gpu_embd;
        let w = if host_ok || (large_host_embed && weight.dtype != QuantType::F32) {
            CudaWeight::HostPacked {
                dtype: weight.dtype,
                rows,
                cols,
                data: weight.data.clone(),
            }
        } else if large_host_embed && weight.dtype == QuantType::F32 {
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::HostF32 {
                rows,
                cols,
                data: f,
            }
        } else if weight.dtype == QuantType::Bf16
            && self.options.packed
            && rows * cols >= 64 * 1024 * 1024
            && cols % 32 == 0
            && std::env::var_os("LK_NO_Q8_HEAD").is_none()
        {
            // Large BF16 matrix (e.g. Hy4-flash lm_head `output`, 708 MiB BF16 -> 1.4 GiB F32):
            // round to Q8_0 (376 MiB) on load, saving >1 GiB VRAM and 3.8x head bandwidth.
            let q8 = quantize_bf16_to_q8_0(&weight.data, rows, cols);
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&q8, 8)?,
                ),
            }
        } else if matches!(weight.dtype, QuantType::Nvfp4 | QuantType::StqPair1(_))
            && (self.options.packed || matches!(weight.dtype, QuantType::StqPair1(_)))
            || (weight.dtype == QuantType::E4M3 && prefix.ends_with(".blob"))
        {
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&weight.data, 0)?,
                ),
            }
        } else if packed_ok
            && weight.dtype == QuantType::Q8_0
            && cols % 128 == 0
            && !is_host_weight(prefix, true, gpu_embd)
            && !prefix.ends_with("embed_tokens")
            && std::env::var_os("LK_CUDA_REPACK").is_some()
        {
            let rep = repack_q8_0(&weight.data, rows, cols)?;
            CudaWeight::PackedQ8R {
                rows,
                cols,
                data: self
                    .weight_arena
                    .lock()
                    .expect("warena")
                    .upload_bytes(&rep, 8)?,
            }
        } else if packed_ok {
            let slack = if matches!(weight.dtype, QuantType::Q8_0 | QuantType::Q4_0) {
                8
            } else {
                0
            };
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: Arc::new(
                    self.weight_arena
                        .lock()
                        .expect("warena")
                        .upload_bytes(&weight.data, slack)?,
                ),
            }
        } else if prefix.ends_with("ffn_gate_inp")
            && weight.dtype == QuantType::F32
            && self.options.packed
            && cols.is_multiple_of(2)
            && std::env::var_os("LK_NO_BF16_ROUTER").is_none()
            && weight.data.len() == rows * cols * 4
            && weight
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .all(|c| c[0] == 0 && c[1] == 0)
        {
            // Exact BF16 routers stored in F32 (low 16 bits all zero): pack as BF16
            // for bit-identical logits, halving router VRAM (-123 MiB) and read BW.
            let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
            for c in weight.data.as_chunks::<4>().0 {
                bf16_bytes.push(c[2]);
                bf16_bytes.push(c[3]);
            }
            CudaWeight::Bf16 {
                rows,
                cols,
                data: self
                    .weight_arena
                    .lock()
                    .expect("warena")
                    .upload_bytes(&bf16_bytes, 0)?,
            }
        } else {
            if std::env::var_os("LK_CUDA_TRACE").is_some() {
                eprintln!("f32 weight {prefix} {:?} {:?}", weight.shape, weight.dtype);
            }
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::F32 {
                rows,
                cols,
                data: self.weight_arena.lock().expect("warena").upload_f32(&f)?,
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
                CudaWeight::Bf16 { rows, cols, .. } => {
                    format!("bf16 {:.0} MB", mb(rows * cols * 2))
                }
                CudaWeight::HostF32 { rows, cols, .. } => {
                    format!("HOST f32 {:.0} MB", mb(rows * cols * 4))
                }
                CudaWeight::Packed {
                    rows, cols, dtype, ..
                } => {
                    format!(
                        "packed {dtype:?} {:.0} MB",
                        mb(rows * cols * dtype.bytes_per_block().unwrap_or(0) / dtype.block_size())
                    )
                }
                CudaWeight::HostPacked {
                    rows, cols, dtype, ..
                } => {
                    format!(
                        "HOST {dtype:?} {:.0} MB",
                        mb(rows * cols * dtype.bytes_per_block().unwrap_or(4) / dtype.block_size())
                    )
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

    fn finish_loading(&self) -> Result<()> {
        // If `model.embed_tokens` was kept host-resident to save VRAM, re-upload it
        // when the model ties output embeddings (no separate `lm_head`).
        if !self.has_weight("lm_head") {
            let existing = self
                .weights
                .read()
                .expect("weights")
                .get("model.embed_tokens")
                .cloned();
            if let Some(w) = existing {
                let replacement = match &*w {
                    CudaWeight::HostPacked {
                        dtype,
                        rows,
                        cols,
                        data,
                    } => {
                        if self.options.packed
                            && matches!(dtype, QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K)
                        {
                            Some(CudaWeight::Packed {
                                dtype: *dtype,
                                rows: *rows,
                                cols: *cols,
                                data: Arc::new(DeviceBuffer::from_bytes(data)?),
                            })
                        } else {
                            let wd = WeightData::new(vec![*rows, *cols], *dtype, data.clone())?;
                            let f = gguf::dequant::dequantize_weight(&wd)?;
                            Some(CudaWeight::F32 {
                                rows: *rows,
                                cols: *cols,
                                data: DeviceBuffer::from_slice(&f)?,
                            })
                        }
                    }
                    CudaWeight::HostF32 { rows, cols, data } => Some(CudaWeight::F32 {
                        rows: *rows,
                        cols: *cols,
                        data: DeviceBuffer::from_slice(data)?,
                    }),
                    _ => None,
                };
                if let Some(nw) = replacement {
                    self.weights
                        .write()
                        .expect("weights")
                        .insert("model.embed_tokens".to_string(), Arc::new(nw));
                }
            }
        }
        for head in ["output", "lm_head"] {
            self.try_prebuild_q8_screen(head);
        }
        for embd in ["token_embd", "model.embed_tokens"] {
            let _ = self.try_map_host_q8_embd(embd);
        }
        Ok(())
    }

    /// One device allocation per expert tensor: 256 separate uploads of
    /// ~600 KB each lose far more to allocation granularity than they weigh.
    fn load_expert_group(
        &self,
        prefix: &str,
        proj: &'static str,
        weight: &WeightData,
    ) -> Result<bool> {
        if self.options.host_experts || weight.shape.len() != 3 || gguf_dtype_id(weight.dtype) < 0 {
            return Ok(false);
        }
        let (n_e, ffn, hidden) = (weight.shape[0], weight.shape[1], weight.shape[2]);
        let slack = if matches!(weight.dtype, QuantType::Q8_0 | QuantType::Q4_0) {
            8
        } else {
            0
        };
        let base = Arc::new(
            self.weight_arena
                .lock()
                .expect("warena")
                .upload_bytes(&weight.data, slack)?,
        );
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
                    data: Arc::new(view),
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
        // Fast 4x-smaller H2D path for host-resident FP8 E4M3 tables (e.g. 59 GiB
        // Hy4 Engram `per_layer_token_embd`): gather raw 1-byte E4M3 rows on host,
        // upload 4x fewer bytes via async pinned DMA, and dequantize bit-exact on GPU.
        if self.graph.mode() == graph::Mode::Idle {
            if let CudaWeight::HostPacked {
                data,
                dtype: QuantType::E4M3,
                ..
            } = &*w
            {
                let n_ids = input_ids.len();
                let max_rows = data.len() / hidden.max(1);
                if n_ids > 0
                    && hidden > 0
                    && data.len() == max_rows * hidden
                    && input_ids.iter().all(|&id| (id as usize) < max_rows)
                {
                    let total_bytes = n_ids * hidden;
                    let mut raw = vec![0u8; total_bytes];
                    for (i, &id) in input_ids.iter().enumerate() {
                        let start = id as usize * hidden;
                        raw[i * hidden..(i + 1) * hidden]
                            .copy_from_slice(&data[start..start + hidden]);
                    }
                    let d_raw = DeviceBuffer::from_bytes(&raw)?;
                    let out = DeviceBuffer::alloc(total_bytes)?;
                    check(
                        unsafe {
                            ffi::lk_dequant_e4m3_to_f32(
                                d_raw.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                total_bytes as i32,
                            )
                        },
                        "dequant_e4m3_to_f32",
                    )?;
                    return Ok(self.tensor(vec![n_ids, hidden], out));
                }
            }
        }
        let is_device_resident = matches!(
            &*w,
            CudaWeight::F32 { .. }
                | CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
        );
        // Device-resident tables upload `input_ids` as a graph site; host-gathered
        // tables upload only the gathered rows (skipping a useless `ids_int` upload).
        let ids_int = if is_device_resident {
            Some(self.host_input_u32(input_ids)?)
        } else {
            None
        };
        let host_rows: Option<Vec<f32>> = match &*w {
            CudaWeight::HostF32 { data, .. } => {
                let mut rows = Vec::with_capacity(input_ids.len() * hidden);
                for &id in input_ids {
                    let start = id as usize * hidden;
                    rows.extend_from_slice(&data[start..start + hidden]);
                }
                Some(rows)
            }
            CudaWeight::HostPacked { data, dtype, .. } => {
                Some(gather_rows_host(data, *dtype, input_ids, hidden, prefix)?)
            }
            CudaWeight::Packed { dtype, data, .. } if *dtype != QuantType::Q8_0 => {
                let bytes = data.to_vec_bytes()?;
                Some(gather_rows_host(&bytes, *dtype, input_ids, hidden, prefix)?)
            }
            _ => None,
        };
        if let Some(rows) = host_rows {
            if self.graph.mode() == graph::Mode::Idle {
                let out = DeviceBuffer::from_slice(&rows)?;
                return Ok(self.tensor(vec![input_ids.len(), hidden], out));
            }
            let staged = self.graph.host_input(
                unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4) },
                rows.len(),
            )?;
            if let Some(t) = self.replaying() {
                return Ok(t);
            }
            let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
            check(
                unsafe { ffi::lk_copy_f32(staged.as_ptr(), out.as_mut_ptr(), rows.len()) },
                "embedding rows",
            )?;
            return Ok(self.tensor(vec![input_ids.len(), hidden], out));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let ids_int = ids_int.expect("device-resident table staged ids_int");
        let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
        match &*w {
            CudaWeight::F32 { data, .. } => {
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
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data,
                ..
            } => {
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
            _ => unreachable!("host rows returned early for every other table kind"),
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
            CudaWeight::HostPacked {
                dtype,
                rows,
                cols,
                data,
            } => {
                uploaded = Arc::new(CudaWeight::Packed {
                    dtype: *dtype,
                    rows: *rows,
                    cols: *cols,
                    data: Arc::new(DeviceBuffer::from_bytes(data)?),
                });
                uploaded.clone()
            }
            _ => w,
        };
        // DFly2 speculative drafter projections are 100% verified by the exact target,
        // so Q8_1 __dp4a is lossless for `dfly.*` Q8_0 (m = 2..8; m >= 9 uses INT8 TC)
        // and Q4_0 (m = 2..32, avoiding slow FP32 Q4_0 GEMV on B=2..8 drafting)!
        if weight_prefix.starts_with("dfly.") && k >= 1024 && k.is_multiple_of(32) {
            match &*w {
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    data,
                    rows,
                    ..
                } if (2..=6).contains(&m) && !(m == 6 && k >= 8192) => {
                    let out = DeviceBuffer::alloc(m * *rows)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_gemv_q8_0_dp4a(
                                x.as_ptr(),
                                data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                *rows as i32,
                            )
                        },
                        "dfly gemv_q8_0_dp4a",
                    )?;
                    return Ok(self.tensor(vec![m, *rows], out));
                }
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    data,
                    rows,
                    ..
                } if (2..=32).contains(&m) && dfly_q4_dp4a_enabled() => {
                    let out = DeviceBuffer::alloc(m * *rows)?;
                    check(
                        unsafe {
                            ffi::lk_cuda_gemv_q4_0_dp4a(
                                x.as_ptr(),
                                data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                m as i32,
                                k as i32,
                                *rows as i32,
                            )
                        },
                        "dfly gemv_q4_0_dp4a",
                    )?;
                    return Ok(self.tensor(vec![m, *rows], out));
                }
                _ => {}
            }
        }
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
        let (m, k) = res.try_dims2("hc_mix")?;
        let (gamma, w, wup) = (
            self.weight(norm)?,
            self.weight(down_inject)?,
            self.weight(up)?,
        );
        let fused = (1..=8).contains(&m)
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
            && wup.rows() == k
            && wup.cols() % 32 == 0;
        if !fused {
            return Ok(None);
        }
        if let Some(t) = self.replaying() {
            let inject = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hc_mix replay".into()))?;
            return Ok(Some((t, inject)));
        }
        let n = k / groups.max(1);
        let n_lo = w.rows() - groups;
        let (wp, upp) = match (&*w, &*wup) {
            (CudaWeight::Packed { data: d, .. }, CudaWeight::Packed { data: u, .. }) => {
                (d.as_ptr() as *const u8, u.as_ptr() as *const u8)
            }
            _ => unreachable!(),
        };
        let (gp, rp) = match (&*gamma, self.buf(res)?) {
            (CudaWeight::F32 { data, .. }, r) => (data.as_ptr(), r.as_ptr()),
            _ => unreachable!(),
        };
        let xn = DeviceBuffer::alloc(m * k)?;
        let lo = DeviceBuffer::alloc(m * n_lo)?;
        let inject = DeviceBuffer::alloc(m * groups.max(1))?;
        let mixed = DeviceBuffer::alloc(m * n)?;
        let inv_hc = 1.0 / groups as f32;
        check(
            unsafe {
                ffi::lk_hc_mix_m(
                    rp,
                    gp,
                    wp,
                    upp,
                    xn.as_mut_ptr(),
                    lo.as_mut_ptr(),
                    inject.as_mut_ptr(),
                    mixed.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    groups as i32,
                    n_lo as i32,
                    eps,
                    inv_hc,
                )
            },
            "hc_mix_m",
        )?;
        Ok(Some((
            self.tensor(vec![m, n], mixed),
            self.tensor(vec![m, groups], inject),
        )))
    }

    fn add_scalar(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        if s == 0.0 {
            return Ok(x.clone());
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_add_scalar(xb.as_ptr(), s, out.as_mut_ptr(), xb.len as i32) },
            "add_scalar",
        )?;
        Ok(self.tensor(x.shape().to_vec(), out))
    }

    fn rope_tail(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail")?;
        if positions.len() != t
            || cols != heads * head_dim
            || !head_dim.is_multiple_of(2)
            || !rot_dim.is_multiple_of(2)
            || rot_dim > head_dim
        {
            return Err(EngineError::TensorShape("rope_tail: shape mismatch".into()));
        }
        let pos = self.host_input_u32(positions)?;
        if let Some(out) = self.replaying() {
            return Ok(out);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail(
                    xb.as_ptr(),
                    pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    theta,
                )
            },
            "rope_tail",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let (t, cols) = x.try_dims2("hy4_hc_pre")?;
        if hc == 0 || hc > 8 || cols % hc != 0 {
            return Ok(None);
        }
        let n = cols / hc;
        let (w_fn, bp, bq) = (
            self.weight(fn_prefix)?,
            self.weight(base_pre)?,
            self.weight(base_post)?,
        );
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: bqd, .. },
        ) = (&*w_fn, &*bp, &*bq)
        else {
            return Ok(None);
        };
        if w_fn.rows() != 2 * hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            let post = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hy4_hc_pre replay".into()))?;
            return Ok(Some((cur, post)));
        }
        let xb = self.buf(x)?;
        // Single-pass HC_SPLIT=16 partials buffer: [T, 16, 2*hc + 1]
        let scratch = DeviceBuffer::alloc(t * 16 * (2 * hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        check(
            unsafe {
                ffi::lk_hy4_hc_pre_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    bqd.as_ptr(),
                    std::ptr::null(),
                    s_pre,
                    s_post,
                    magnitude,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                    post.as_mut_ptr(),
                )
            },
            "hy4_hc_pre_f32",
        )?;
        Ok(Some((
            self.tensor(vec![t, n], cur),
            self.tensor(vec![t, hc], post),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre_norm(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        norm_weight: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let (t, cols) = x.try_dims2("hy4_hc_pre_norm")?;
        if hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n > 8192 {
            return Ok(None);
        }
        let (w_fn, bp, bq, nw) = (
            self.weight(fn_prefix)?,
            self.weight(base_pre)?,
            self.weight(base_post)?,
            self.weight(norm_weight)?,
        );
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: bqd, .. },
            CudaWeight::F32 { data: nwd, .. },
        ) = (&*w_fn, &*bp, &*bq, &*nw)
        else {
            return Ok(None);
        };
        if w_fn.rows() != 2 * hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            let post = self
                .replaying()
                .ok_or_else(|| EngineError::Backend("hy4_hc_pre_norm replay".into()))?;
            return Ok(Some((cur, post)));
        }
        let xb = self.buf(x)?;
        let scratch = DeviceBuffer::alloc(t * 16 * (2 * hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        check(
            unsafe {
                ffi::lk_hy4_hc_pre_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    bqd.as_ptr(),
                    nwd.as_ptr(),
                    s_pre,
                    s_post,
                    magnitude,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                    post.as_mut_ptr(),
                )
            },
            "hy4_hc_pre_norm_f32",
        )?;
        Ok(Some((
            self.tensor(vec![t, n], cur),
            self.tensor(vec![t, hc], post),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_output_hc_norm(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        norm_weight: &str,
        s_pre: f32,
        hc: usize,
        hc_eps: f32,
        rms_eps: f32,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_output_hc_norm")?;
        if t == 0 || hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n > 8192 {
            return Ok(None);
        }
        let (w_fn, bp, nw) = (
            self.weight(fn_prefix)?,
            self.weight(base_pre)?,
            self.weight(norm_weight)?,
        );
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: nwd, .. },
        ) = (&*w_fn, &*bp, &*nw)
        else {
            return Ok(None);
        };
        if w_fn.rows() != hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            return Ok(Some(cur));
        }
        let xb = self.buf(x)?;
        let scratch = DeviceBuffer::alloc(t * 16 * (hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        check(
            unsafe {
                ffi::lk_hy4_output_hc_norm_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    nwd.as_ptr(),
                    s_pre,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                )
            },
            "hy4_output_hc_norm_f32",
        )?;
        Ok(Some(self.tensor(vec![t, n], cur)))
    }

    fn hy4_engram_apply(
        &self,
        x: &TensorHandle,
        signal: &TensorHandle,
        gate: &TensorHandle,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_engram_apply x")?;
        let (ts, n) = signal.try_dims2("hy4_engram_apply signal")?;
        let (tg, gh) = gate.try_dims2("hy4_engram_apply gate")?;
        if t == 0 || hc == 0 || ts != t || tg != t || gh != hc || cols != hc * n {
            return Err(EngineError::TensorShape(format!(
                "hy4_engram_apply: x=[{t},{cols}] signal=[{ts},{n}] gate=[{tg},{gh}] hc={hc}"
            )));
        }
        let w = self.weight(hc_scale_prefix)?;
        let CudaWeight::F32 { data: hsd, .. } = &*w else {
            return Ok(None);
        };
        if hsd.len != cols {
            return Ok(None);
        }
        if let Some(out) = self.replaying() {
            return Ok(Some(out));
        }
        let xb = self.buf(x)?;
        let sb = self.buf(signal)?;
        let gb = self.buf(gate)?;
        let v_ptr = match valid {
            Some(vt) => {
                let vb = self.buf(vt)?;
                if vb.len != t {
                    return Err(EngineError::TensorShape(format!(
                        "hy4_engram_apply: valid len {} != {t}",
                        vb.len
                    )));
                }
                vb.as_ptr()
            }
            None => std::ptr::null(),
        };
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_engram_apply(
                    xb.as_ptr(),
                    sb.as_ptr(),
                    gb.as_ptr(),
                    hsd.as_ptr(),
                    v_ptr,
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    n as i32,
                )
            },
            "hy4_engram_apply",
        )?;
        Ok(Some(self.tensor(vec![t, cols], out)))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_add_rmsnorm_hc_post(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: &TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, n) = a.try_dims2("hy4_add_rmsnorm_hc_post")?;
        if hc > 0 && hc <= 8 && n <= 8192 {
            let nw = self.weight(norm_weight)?;
            if let CudaWeight::F32 { data: nwd, .. } = &*nw {
                if let Some(t_out) = self.replaying() {
                    return Ok(t_out);
                }
                let ab = self.buf(a)?;
                let b_ptr = match b {
                    Some(bt) => self.buf(bt)?.as_ptr(),
                    None => std::ptr::null(),
                };
                let xb = self.buf(x)?;
                let pb = self.buf(post)?;
                let out = DeviceBuffer::alloc(t * hc * n)?;
                check(
                    unsafe {
                        ffi::lk_hy4_add_rmsnorm_hc_post(
                            ab.as_ptr(),
                            b_ptr,
                            nwd.as_ptr(),
                            xb.as_ptr(),
                            pb.as_ptr(),
                            out.as_mut_ptr(),
                            eps,
                            t as i32,
                            hc as i32,
                            n as i32,
                        )
                    },
                    "hy4_add_rmsnorm_hc_post",
                )?;
                return Ok(self.tensor(x.shape().to_vec(), out));
            }
        }
        let sum = match b {
            Some(bt) => self.add(a, bt)?,
            None => a.clone(),
        };
        let normed = self.rmsnorm(&sum, norm_weight, eps)?;
        self.add_grouped_scale(x, &normed, post, hc)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let (t, e) = logits.try_dims2("hy4_route_topk")?;
        if e > 1024 || k == 0 || k > 32 || k > e {
            return Ok(None);
        }
        let lb = self.buf(logits)?;
        let bias_w = self.weight(bias_prefix).ok();
        let bias_ptr = match bias_w.as_deref() {
            Some(CudaWeight::F32 { data, cols, .. }) if *cols == e => data.as_ptr(),
            _ => std::ptr::null(),
        };
        let n_out = t * k;
        // Lossy decode routing (Basalt --route-prior): bias the selection score
        // of resident experts by `prior` so top-k prefers held experts (higher
        // tier hit rate); the weights stay the router's own. Decode only.
        let prior = self.route_prior;
        let held_buf;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let layer: usize = bias_prefix
                .trim_start_matches("blk.")
                .split('.')
                .next()
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            let tier = self.expert_tier.lock().expect("tier").clone();
            match tier {
                Some(tier) => {
                    let held = tier.held_experts(layer, e);
                    let hi: Vec<i32> = held.iter().map(|&h| if h { 1 } else { -1 }).collect();
                    held_buf = self.host_input_i32(&hi)?;
                    held_buf.as_ptr() as *const i32
                }
                None => std::ptr::null(),
            }
        } else {
            std::ptr::null()
        };
        // Pack ids [0..n_out) and weights [n_out..2*n_out) into one buffer for a single D2H sync.
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_route_topk",
        )?;
        let mut raw = vec![0u32; 2 * n_out];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    raw.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "route d2h",
        )?;
        let ids = raw[..n_out].to_vec();
        let ws: Vec<f32> = raw[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        Ok(Some((ids, ws)))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_moe_ffn(
        &self,
        latent: &TensorHandle,
        g_sh: &TensorHandle,
        u_sh: &TensorHandle,
        experts_prefix: &str,
        routed_up_prefix: &str,
        shared_down_prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let tier = self.expert_tier.lock().expect("tier").clone();
        if let Some(tier) = tier {
            let (m, hidden) = latent.try_dims2("hy4_moe_ffn")?;
            let k = topk_ids.len() / m.max(1);
            if k == 0 || topk_weights.len() != topk_ids.len() {
                return Err(EngineError::InvalidArgument(
                    "hy4_moe_ffn: topk ids/weights do not match input".into(),
                ));
            }
            let n_expert = topk_ids
                .iter()
                .copied()
                .max()
                .map(|e| e as usize + 1)
                .unwrap_or(0);
            // Lossy decode routing (Basalt --route-tail-skip): an expert no GPU
            // holds is skipped when every window entry naming it ranks R or
            // lower by router weight in its token. Trades a little accuracy for
            // far fewer missed experts (the dominant decode cost). Decode only.
            let tail_skip = self.route_tail_skip;
            let mut ids: Vec<u32> = topk_ids.to_vec();
            let mut wts: Vec<f32> = topk_weights.to_vec();
            if tail_skip >= 1 && tail_skip < k && m * k <= 512 {
                let layer: usize = experts_prefix
                    .trim_start_matches("blk.")
                    .split('.')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let held = tier.held_experts(layer, n_expert);
                // weight rank of each entry within its token (heavier first)
                let mut tail = vec![false; m * k];
                for t in 0..m {
                    for j in 0..k {
                        let i = t * k + j;
                        let wi = wts[i];
                        let rank = (0..k)
                            .filter(|&jj| {
                                let wj = wts[t * k + jj];
                                wj > wi || (wj == wi && t * k + jj < i)
                            })
                            .count();
                        tail[i] = rank >= tail_skip;
                    }
                }
                // drop a non-resident expert only if EVERY entry naming it is tail
                for i in 0..m * k {
                    let e = ids[i] as usize;
                    if e >= n_expert || held[e] {
                        continue;
                    }
                    let all_tail = (0..m * k).filter(|&j| ids[j] == ids[i]).all(|j| tail[j]);
                    if all_tail {
                        ids[i] = u32::MAX;
                        wts[i] = 0.0;
                    }
                }
            }
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
            for t in 0..m {
                for j in 0..k {
                    let e = ids[t * k + j] as usize;
                    if e < n_expert {
                        by_expert[e].push((t, wts[t * k + j]));
                    }
                }
            }
            let x = Arc::new(self.buf(latent)?);
            let (moe, shared) = self.moe_blob_tier_with_shared(
                &x,
                &by_expert,
                experts_prefix,
                m,
                hidden,
                limit,
                &tier,
                Some((g_sh, u_sh, shared_down_prefix, profile)),
                None,
            )?;
            let moe = self.linear(&moe, routed_up_prefix, profile)?;
            let shared = shared.expect("shared_work produces Some");
            return self.add(&moe, &shared);
        }
        let moe = self.moe_blob(
            latent,
            experts_prefix,
            topk_ids,
            topk_weights,
            limit,
            profile,
        )?;
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        let shared = self.linear(&self.silu_mul(g_sh, u_sh)?, shared_down_prefix, profile)?;
        self.add(&moe, &shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_ffn_fused(
        &self,
        cur: &TensorHandle,
        gate_inp_prefix: &str,
        bias_prefix: &str,
        routed_down_prefix: &str,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let Some(tier) = self.expert_tier.lock().expect("tier").clone() else {
            return Ok(None);
        };
        if cur.try_dims2("hy4_ffn_fused cur")?.0 > 64 && self.graph.mode() == graph::Mode::Idle {
            self.evict_dfly_graphs();
        }
        // 1. Enqueue ONLY router logits + latent projection FIRST (both tiny)
        //    so routing + latent D2H complete BEFORE the heavier shared expert!
        let logits = self.linear(cur, gate_inp_prefix, profile)?;
        let (t, e) = logits.try_dims2("hy4_ffn_fused logits")?;
        if e > 1024 || k == 0 || k > 32 || k > e {
            return Ok(None);
        }
        let latent = self.linear(cur, routed_down_prefix, profile)?;
        let (m, hidden) = latent.try_dims2("hy4_ffn_fused latent")?;
        let lb = self.buf(&logits)?;
        let x = Arc::new(self.buf(&latent)?);

        let bias_w = self.weight(bias_prefix).ok();
        let bias_ptr = match bias_w.as_deref() {
            Some(CudaWeight::F32 { data, cols, .. }) if *cols == e => data.as_ptr(),
            _ => std::ptr::null(),
        };
        let layer: usize = experts_prefix
            .trim_start_matches("blk.")
            .split('.')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let prior = self.route_prior;
        let held_buf;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let held = tier.held_experts(layer, e);
            let hi: Vec<i32> = held.iter().map(|&h| if h { 1 } else { -1 }).collect();
            held_buf = self.host_input_i32(&hi)?;
            held_buf.as_ptr() as *const i32
        } else {
            std::ptr::null()
        };

        let n_out = t * k;
        let can_gpu_moe = self.gpu_moe_dispatch
            && m <= 512
            && n_out <= 512
            && self.route_tail_skip == 0
            && !self.hy4_profile
            && tier.is_layer_fully_local(layer, e);
        if can_gpu_moe {
            if let Some((d_layer_blobs, d_layer_scales)) =
                self.ensure_layer_gpu_moe_table(&tier, layer, experts_prefix, e)?
            {
                if self.graph.mode() == graph::Mode::Replaying {
                    drop(logits);
                    drop(x);
                    drop(latent);
                    let sh_gu =
                        self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
                    let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
                    drop(sh_gu);
                    let shared_out = self.linear(&act_sh, shared_down_prefix, profile)?;
                    drop(act_sh);
                    let moe = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("hy4_ffn_fused replay".into()))?;
                    tier.hits
                        .fetch_add(n_out as u64, std::sync::atomic::Ordering::Relaxed);
                    let moe = self.linear(&moe, routed_up_prefix, profile)?;
                    return Ok(Some((moe, shared_out)));
                }
                let d_both = DeviceBuffer::alloc(2 * n_out)?;
                check(
                    unsafe {
                        ffi::lk_hy4_route_topk(
                            lb.as_ptr(),
                            bias_ptr,
                            t as i32,
                            e as i32,
                            k as i32,
                            i32::from(router_sigmoid),
                            i32::from(normalize),
                            scale,
                            d_both.as_mut_ptr() as *mut u32,
                            d_both.as_mut_ptr().add(n_out),
                            held_ptr,
                            prior,
                        )
                    },
                    "hy4_ffn_fused route",
                )?;
                drop(logits);
                if self.graph.mode() != graph::Mode::Capturing {
                    flush_pending_cpu_moe();
                }
                let sh_gu = self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
                let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
                drop(sh_gu);
                let shared_out = self.linear(&act_sh, shared_down_prefix, profile)?;
                drop(act_sh);

                let ffn_n = self
                    .weight(&format!("{experts_prefix}.0.gate"))
                    .map(|w| w.rows())
                    .unwrap_or(1536);
                let out = DeviceBuffer::zeroed(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_gpu_local_moe_nvfp4(
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            k as i32,
                            e as i32,
                            d_layer_blobs.as_ptr() as *const *const c_void,
                            d_layer_scales.as_ptr(),
                            d_both.as_ptr() as *const u32,
                            d_both.as_ptr().add(n_out),
                        )
                    },
                    "gpu local moe nvfp4",
                )?;
                drop(d_both);
                drop(x);
                drop(latent);
                tier.hits
                    .fetch_add(n_out as u64, std::sync::atomic::Ordering::Relaxed);
                let moe = self.tensor(vec![m, hidden], out);
                let moe = self.linear(&moe, routed_up_prefix, profile)?;
                return Ok(Some((moe, shared_out)));
            }
        }

        // 2. Launch device-side top-k + queue BOTH async pinned D2H copies
        //    (route ids/weights + latent x) + record ONE event — NON-BLOCKING!
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_ffn_fused route",
        )?;
        drop(logits);

        let need_host_x = !tier.is_layer_fully_local(layer, e);
        let mut route_buf = self.route_pinned.lock().expect("route pinned");
        let mut d2h_buf = self.cpu_d2h_pinned.lock().expect("d2h pinned");
        if route_buf.cap() < 2 * n_out * 4 || (need_host_x && d2h_buf.cap() < m * hidden * 4) {
            flush_pending_cpu_moe();
        }
        let rh = route_buf.as_u32_slice_mut(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    rh.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "hy4_ffn_fused route d2h async",
        )?;
        if need_host_x {
            let xh_dst = d2h_buf.as_f32_slice_mut(m * hidden)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        xh_dst.as_mut_ptr() as *mut c_void,
                        x.as_ptr() as *const c_void,
                        m * hidden * 4,
                    )
                },
                "hy4_ffn_fused latent d2h async",
            )?;
        }
        let mut route_seq = 0u32;
        if !self.no_hy4_doorbell {
            check(
                unsafe { ffi::lk_cuda_route_doorbell_record(&mut route_seq) },
                "hy4_ffn_fused route doorbell record",
            )?;
        } else {
            check(
                unsafe { ffi::lk_cuda_route_event_record() },
                "hy4_ffn_fused route event record",
            )?;
        }

        // 3. BEFORE awaiting the event, enqueue the ENTIRE shared expert on GPU0!
        //    GPU0 executes g_sh + u_sh + silu_mul + shared_down while host awaits
        //    route doorbell / event and dispatches CPU + GPU1! Also overlaps with
        //    layer L-1's in-flight pipelined CPU MoE!
        let sh_gu = self.linears(cur, &[shared_gate_prefix, shared_up_prefix], profile)?;
        let act_sh = self.silu_mul(&sh_gu[0], &sh_gu[1])?;
        drop(sh_gu);
        let shared_out = self.linear(&act_sh, shared_down_prefix, profile)?;
        drop(act_sh);

        // 4. Join any in-flight pipelined CPU MoE from layer L-1 BEFORE blocking
        //    on layer L's route + latent D2H event (guarantees GPU0 never stalls
        //    on layer L-1's doorbell flag!).
        let prof = self.hy4_profile;
        let t_flush0 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let prev_pure_cpu_us = flush_pending_cpu_moe();
        let t_rsync0 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if !self.no_hy4_doorbell {
            check(
                unsafe { ffi::lk_cuda_route_doorbell_wait(route_seq) },
                "hy4_ffn_fused route doorbell wait",
            )?;
        } else {
            check(
                unsafe { ffi::lk_cuda_route_event_sync() },
                "hy4_ffn_fused route event sync",
            )?;
        }
        let t_after_rsync = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        drop(d_both);

        // Unified zero-allocation + lock-free tier + pipelined zero-copy CPU doorbell +
        // dual-GPU PCIe / TC prefill fast path for ALL `e <= TIER_GRID_EXPERTS`
        // (eliminates the `m = 17` cliff on decode-coexisting prefill steps!).
        if e <= TIER_GRID_EXPERTS {
            let mut scratch = self.moe_scratch.lock().expect("moe_scratch");
            scratch.ids.clear();
            scratch.ids.extend_from_slice(&rh[..n_out]);
            scratch.wts.clear();
            scratch.wts.reserve(n_out);
            for i in 0..n_out {
                scratch.wts.push(f32::from_bits(rh[n_out + i]));
            }
            drop(route_buf);

            let mut max_ex = 0usize;
            for &id in &scratch.ids {
                if (id as usize) < e && (id as usize + 1) > max_ex {
                    max_ex = id as usize + 1;
                }
            }
            // Lossy decode tail-skip stays strictly restricted to decode/verify (`m * k <= 512`,
            // i.e. `m <= 32`, matching `route_prior`); prefill batches always run exact routing.
            let tail_skip = self.route_tail_skip;
            if tail_skip >= 1 && tail_skip < k && n_out <= 512 {
                let MoeScratch {
                    ids,
                    wts,
                    tail,
                    non_tail_gen,
                    tail_gen,
                    ..
                } = &mut *scratch;
                tail.clear();
                tail.resize(n_out, false);
                for tok in 0..m {
                    let row = &wts[tok * k..(tok + 1) * k];
                    for (j, &wi) in row.iter().enumerate() {
                        let mut rank = 0usize;
                        for (jj, &wj) in row.iter().enumerate() {
                            if wj > wi || (wj == wi && jj < j) {
                                rank += 1;
                            }
                        }
                        tail[tok * k + j] = rank >= tail_skip;
                    }
                }
                *tail_gen = tail_gen.wrapping_add(1);
                if *tail_gen == 0 {
                    non_tail_gen.fill(0);
                    *tail_gen = 1;
                }
                let gen = *tail_gen;
                for i in 0..n_out {
                    if !tail[i] {
                        let ex = ids[i] as usize;
                        if ex < max_ex {
                            non_tail_gen[ex] = gen;
                        }
                    }
                }
                for i in 0..n_out {
                    let ex = ids[i] as usize;
                    if ex >= max_ex || tier.is_resident_fast(layer, ex) {
                        continue;
                    }
                    if non_tail_gen[ex] != gen {
                        ids[i] = u32::MAX;
                        wts[i] = 0.0;
                    }
                }
            }

            // Group active (expert -> [(tok, wt)]) with ZERO heap allocations!
            let MoeScratch {
                ids,
                wts,
                exp_head,
                pair_next,
                pair_tok,
                pair_wt,
                active_experts,
                grouped_members,
                expert_ranges,
                gpu,
                peer_ptrs,
                peer_scales,
                peer_first,
                peer_len,
                peer_tokens,
                peer_weights,
                tc_blobs,
                tc_is_host,
                tc_scales,
                tc_first,
                tc_len,
                tc_tokens,
                tc_weights,
                ptc_blobs,
                ptc_is_host,
                ptc_scales,
                ptc_first,
                ptc_len,
                ptc_tokens,
                ptc_weights,
                dec_pcie0_blobs,
                dec_pcie0_scales,
                dec_pcie0_first,
                dec_pcie0_len,
                dec_pcie0_tokens,
                dec_pcie0_weights,
                dec_pcie1_blobs,
                dec_pcie1_scales,
                dec_pcie1_first,
                dec_pcie1_len,
                dec_pcie1_tokens,
                dec_pcie1_weights,
                miss_lens,
                tc_to_peer,
                cpu_jobs,
                hit_slots,
                deferred_fills,
                ..
            } = &mut *scratch;
            pair_next.clear();
            pair_tok.clear();
            pair_wt.clear();
            active_experts.clear();
            for tok in 0..m {
                for j in 0..k {
                    let i = tok * k + j;
                    let ex = ids[i] as usize;
                    if ex < max_ex {
                        let p_idx = pair_tok.len() as i32;
                        let prev = exp_head[ex];
                        if prev < 0 {
                            active_experts.push(ex);
                        }
                        exp_head[ex] = p_idx;
                        pair_next.push(prev);
                        pair_tok.push(tok);
                        pair_wt.push(wts[i]);
                    }
                }
            }
            active_experts.sort_unstable();
            grouped_members.clear();
            expert_ranges.clear();
            for &ex in active_experts.iter() {
                let start = grouped_members.len();
                let mut cur_p = exp_head[ex];
                exp_head[ex] = -1;
                while cur_p >= 0 {
                    let idx = cur_p as usize;
                    grouped_members.push((pair_tok[idx], pair_wt[idx]));
                    cur_p = pair_next[idx];
                }
                // Preserve ascending token order inside each expert group.
                let end = grouped_members.len();
                grouped_members[start..end].reverse();
                expert_ranges.push((ex, start, end));
            }

            let can_step_fill = tier.begin_layer(layer)?;
            let _tier_pin_guard = PinnedTierGuard(tier.as_ref());
            let meta_table = self.get_expert_meta(experts_prefix, max_ex)?;
            let use_tc_prefill = m > 16 && !self.no_tc_prefill;
            let peer_dev_opt = tier.peer_device();
            gpu.clear();
            peer_ptrs.clear();
            peer_scales.clear();
            peer_first.clear();
            peer_len.clear();
            peer_tokens.clear();
            peer_weights.clear();
            tc_blobs.clear();
            tc_is_host.clear();
            tc_scales.clear();
            tc_first.clear();
            tc_len.clear();
            tc_tokens.clear();
            tc_weights.clear();
            ptc_blobs.clear();
            ptc_is_host.clear();
            ptc_scales.clear();
            ptc_first.clear();
            ptc_len.clear();
            ptc_tokens.clear();
            ptc_weights.clear();
            dec_pcie0_blobs.clear();
            dec_pcie0_scales.clear();
            dec_pcie0_first.clear();
            dec_pcie0_len.clear();
            dec_pcie0_tokens.clear();
            dec_pcie0_weights.clear();
            dec_pcie1_blobs.clear();
            dec_pcie1_scales.clear();
            dec_pcie1_first.clear();
            dec_pcie1_len.clear();
            dec_pcie1_tokens.clear();
            dec_pcie1_weights.clear();
            cpu_jobs.clear();
            hit_slots.clear();
            deferred_fills.clear();
            // Allow async background FillWorker promotion across decode, parallel
            // speculative verify, and mixed steps (`m <= 64`), skipping submission
            // whenever TC prefill uses host PCIe DMA (`tc_host_count > 0`).
            let max_fills_this_layer = if m <= 64 && can_step_fill {
                1usize
            } else {
                0usize
            };
            let mut cpu_pairs = 0usize;
            let mut unrecorded_misses = 0u64;

            for &(ex, start, end) in expert_ranges.iter() {
                let members = &grouped_members[start..end];
                let meta = meta_table[ex].as_ref().ok_or_else(|| {
                    EngineError::Backend(format!(
                        "moe_blob: missing host blob for {experts_prefix}.{ex}"
                    ))
                })?;
                let sc = meta.scales;
                let mut resident = tier.lookup_fast(layer, ex);
                if resident.is_none() && !self.options.cpu_experts {
                    resident = tier.miss(layer, ex, meta.blob_ptr, meta.blob_len, true, false)?;
                }
                match resident {
                    Some(slot) if tier.is_peer(slot) => {
                        if !self.options.cpu_experts {
                            tier.pin(slot);
                        }
                        hit_slots.push(slot);
                        if use_tc_prefill && members.len() >= 16 {
                            ptc_blobs.push(tier.ptr(slot) as usize);
                            ptc_is_host.push(0);
                            ptc_scales.extend_from_slice(&sc);
                            ptc_first.push(ptc_tokens.len() as i32);
                            ptc_len.push(members.len() as i32);
                            for &(tok, w) in members {
                                ptc_tokens.push(tok as i32);
                                ptc_weights.push(w);
                            }
                        } else {
                            peer_ptrs.push(tier.ptr(slot) as *const c_void);
                            peer_scales.extend_from_slice(&sc);
                            peer_first.push(peer_tokens.len() as i32);
                            peer_len.push(members.len() as i32);
                            for &(tok, w) in members {
                                peer_tokens.push(tok as i32);
                                peer_weights.push(w);
                            }
                        }
                    }
                    Some(slot) => {
                        if !self.options.cpu_experts {
                            tier.pin(slot);
                        }
                        hit_slots.push(slot);
                        if use_tc_prefill && members.len() >= 16 {
                            tc_blobs.push(tier.ptr(slot) as usize);
                            tc_is_host.push(0);
                            tc_scales.extend_from_slice(&sc);
                            tc_first.push(tc_tokens.len() as i32);
                            tc_len.push(members.len() as i32);
                            for &(tok, w) in members {
                                tc_tokens.push(tok as i32);
                                tc_weights.push(w);
                            }
                        } else {
                            let p = tier.ptr(slot) as usize;
                            for &(tok, w) in members {
                                gpu.push(tok, w, p, &sc);
                            }
                        }
                    }
                    None => {
                        cpu_jobs.push((meta.blob_ptr as usize, sc, start, end));
                        cpu_pairs += members.len();
                        if deferred_fills.len() < max_fills_this_layer {
                            deferred_fills.push((ex, meta.blob_ptr, meta.blob_len));
                        } else {
                            unrecorded_misses += 1;
                        }
                    }
                }
            }

            let ffn_n = self
                .weight(&format!("{experts_prefix}.0.gate"))
                .map(|w| w.rows())
                .unwrap_or(1536);

            let host_pinned = self.host_locked.load(std::sync::atomic::Ordering::Relaxed);
            let n_links = if peer_dev_opt.is_some() { 2 } else { 1 };
            let res_tc_gpu0 = tc_blobs.len();
            let res_tc_gpu1 = ptc_blobs.len();
            let mut tc_host_g0 = 0usize;
            let mut tc_host_g1 = 0usize;

            // Dynamic minmax balancing of host-missed experts between 40-core NUMA CPU
            // and Dual-GPU PCIe TC prefill (`m > 16`): keeps 100% of mixed-step misses
            // (`m <= 64`, unpinned) on fast NUMA CPU + zero-copy doorbell, and at large `m`
            // (`T = 128..1024`) offloads ONLY the heaviest `m_e >= 12` misses to whichever
            // GPU has lighter projected load so `T_cpu ~= T_gpu0 ~= T_gpu1`!
            if use_tc_prefill && cpu_jobs.len() >= 2 {
                cpu_jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.3 - j.2));
                miss_lens.clear();
                miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                let k_tc = self
                    .decode_split
                    .lock()
                    .expect("decode_split")
                    .choose_tc_prefill_split(
                        m,
                        miss_lens,
                        res_tc_gpu0,
                        res_tc_gpu1,
                        n_links,
                        host_pinned,
                        tc_to_peer,
                    )
                    .min(cpu_jobs.len());
                if k_tc > 0 {
                    let mut tc_pairs = 0usize;
                    for (idx, &(blob_ptr, sc, start, end)) in cpu_jobs[..k_tc].iter().enumerate() {
                        let members = &grouped_members[start..end];
                        tc_pairs += members.len();
                        let to_peer =
                            peer_dev_opt.is_some() && tc_to_peer.get(idx).copied().unwrap_or(false);
                        if to_peer {
                            tc_host_g1 += 1;
                            ptc_blobs.push(blob_ptr);
                            ptc_is_host.push(1);
                            ptc_scales.extend_from_slice(&sc);
                            ptc_first.push(ptc_tokens.len() as i32);
                            ptc_len.push(members.len() as i32);
                            for &(tok, w) in members {
                                ptc_tokens.push(tok as i32);
                                ptc_weights.push(w);
                            }
                        } else {
                            tc_host_g0 += 1;
                            tc_blobs.push(blob_ptr);
                            tc_is_host.push(1);
                            tc_scales.extend_from_slice(&sc);
                            tc_first.push(tc_tokens.len() as i32);
                            tc_len.push(members.len() as i32);
                            for &(tok, w) in members {
                                tc_tokens.push(tok as i32);
                                tc_weights.push(w);
                            }
                        }
                    }
                    cpu_jobs.drain(..k_tc);
                    cpu_pairs = cpu_pairs.saturating_sub(tc_pairs);
                }
            }
            let tc_host_count = tc_host_g0 + tc_host_g1;

            // Optional decode / mixed-prefill CPU + dual-GPU PCIe hybrid miss splitting:
            // - When `--pin-experts` (or explicit override) is set: split across both GPUs.
            // - When unpinned with a peer GPU (`peer_dev_opt.is_some()`): opt-in via
            //   `LK_UNPINNED_PEER_SPLIT=1` (off by default because staging 3.80 MiB unpinned
            //   host blobs competes with the 40-core `NumaExpertPool` for DDR4 bandwidth).
            if !self.no_decode_pcie_split
                && cpu_jobs.len() >= 2
                && tc_host_count == 0
                && self.graph.mode() == graph::Mode::Idle
            {
                let unpinned_peer_only = !host_pinned
                    && self.decode_pcie_share_override.is_none()
                    && peer_dev_opt.is_some()
                    && self.enable_unpinned_peer_split
                    && cpu_jobs.len() >= 4;
                if host_pinned || self.decode_pcie_share_override.is_some() || unpinned_peer_only {
                    cpu_jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.3 - j.2));
                    let k_pcie = if let Some(share) = self.decode_pcie_share_override {
                        ((cpu_jobs.len() as f32) * share).round() as usize
                    } else if unpinned_peer_only {
                        miss_lens.clear();
                        miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                        self.decode_split
                            .lock()
                            .expect("decode_split")
                            .choose_k_peer_unpinned(m, miss_lens, peer_ptrs.len())
                    } else {
                        miss_lens.clear();
                        miss_lens.extend(cpu_jobs.iter().map(|j| j.3 - j.2));
                        self.decode_split
                            .lock()
                            .expect("decode_split")
                            .choose_k_pcie(m, miss_lens, n_links, host_pinned)
                    }
                    .min(cpu_jobs.len());
                    if k_pcie > 0 {
                        let mut dec_pcie_pairs = 0usize;
                        for (idx, &(blob_ptr, sc, start, end)) in
                            cpu_jobs[..k_pcie].iter().enumerate()
                        {
                            let members = &grouped_members[start..end];
                            dec_pcie_pairs += members.len();
                            let to_peer =
                                unpinned_peer_only || (peer_dev_opt.is_some() && (idx & 1) == 1);
                            if to_peer {
                                dec_pcie1_blobs.push(blob_ptr);
                                dec_pcie1_scales.extend_from_slice(&sc);
                                dec_pcie1_first.push(dec_pcie1_tokens.len() as i32);
                                dec_pcie1_len.push(members.len() as i32);
                                for &(tok, w) in members {
                                    dec_pcie1_tokens.push(tok as i32);
                                    dec_pcie1_weights.push(w);
                                }
                            } else {
                                dec_pcie0_blobs.push(blob_ptr);
                                dec_pcie0_scales.extend_from_slice(&sc);
                                dec_pcie0_first.push(dec_pcie0_tokens.len() as i32);
                                dec_pcie0_len.push(members.len() as i32);
                                for &(tok, w) in members {
                                    dec_pcie0_tokens.push(tok as i32);
                                    dec_pcie0_weights.push(w);
                                }
                            }
                        }
                        cpu_jobs.drain(..k_pcie);
                        cpu_pairs = cpu_pairs.saturating_sub(dec_pcie_pairs);
                        self.pcie_decode_experts
                            .fetch_add(k_pcie as u64, std::sync::atomic::Ordering::Relaxed);
                        self.pcie_decode_pairs
                            .fetch_add(dec_pcie_pairs as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }

            let need_xh_now = !cpu_jobs.is_empty()
                || !peer_tokens.is_empty()
                || !ptc_blobs.is_empty()
                || !dec_pcie1_blobs.is_empty();
            if !need_host_x && need_xh_now {
                if d2h_buf.cap() < m * hidden * 4 {
                    flush_pending_cpu_moe();
                }
                let xh_fill = d2h_buf.as_f32_slice_mut(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            xh_fill.as_mut_ptr() as *mut c_void,
                            x.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "hy4_ffn_fused latent d2h fallback",
                )?;
            }
            let xh: &[f32] = if need_host_x || need_xh_now {
                d2h_buf.as_f32_slice_mut(m * hidden)?
            } else {
                &[]
            };

            // Immediately dispatch 40-core NUMA CPU pool NON-BLOCKING (<4us after route sync)!
            // Keep mapped doorbell ring active for ALL decode & mixed-prefill steps (`m <= 64`)
            // even when GPU-resident experts run on `tc_blobs`/`ptc_blobs`!
            let t_after_part = if prof {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let mut pipelined_cpu: Option<(cpu_pool::CpuJobHandle<'static>, i32, u32)> = None;
            let mut sync_cpu: Option<cpu_pool::CpuJobHandle<'static>> = None;
            if !cpu_jobs.is_empty() {
                let want_pipe =
                    !self.no_cpu_pipeline && self.graph.mode() == graph::Mode::Idle && m <= 64;
                let mut ring_slot = 0i32;
                let mut h_out: *mut f32 = std::ptr::null_mut();
                let mut h_flag: *mut u32 = std::ptr::null_mut();
                let mut ring_seq = 0u32;
                let pipe_ok = want_pipe
                    && unsafe {
                        ffi::lk_cpu_moe_ring_acquire(
                            (m * hidden) as i32,
                            &mut ring_slot,
                            &mut h_out,
                            &mut h_flag,
                            &mut ring_seq,
                        ) == 0
                    };
                let jobs_iter = cpu_jobs
                    .iter()
                    .map(|&(ptr, sc, s, e)| (ptr, sc, &grouped_members[s..e]));
                if pipe_ok {
                    let handle = unsafe {
                        cpu_pool::NumaExpertPool::global().dispatch_flat_into(
                            xh,
                            jobs_iter,
                            m,
                            hidden,
                            ffn_n,
                            limit,
                            Some(h_out),
                            Some((h_flag, ring_seq)),
                        )
                    };
                    pipelined_cpu = Some((handle, ring_slot, ring_seq));
                } else {
                    let handle = unsafe {
                        cpu_pool::NumaExpertPool::global()
                            .dispatch_flat_into(xh, jobs_iter, m, hidden, ffn_n, limit, None, None)
                    };
                    sync_cpu = Some(handle);
                }
            }
            let t_after_cpu_disp = if prof {
                Some(std::time::Instant::now())
            } else {
                None
            };

            let mut out = DeviceBuffer::zeroed(m * hidden)?;

            // Launch GPU1 Compute Peer NON-BLOCKING (overlaps with CPU + GPU0!)
            let mut peer_launched = if !peer_tokens.is_empty() {
                let pdev = tier.peer_device().expect("peer device");
                check(
                    unsafe {
                        ffi::lk_peer_moe_launch_host_x(
                            self.options.device,
                            pdev,
                            xh.as_ptr(),
                            m as i32,
                            hidden as i32,
                            ffn_n as i32,
                            limit,
                            peer_ptrs.as_ptr(),
                            peer_scales.as_ptr(),
                            peer_first.as_ptr(),
                            peer_len.as_ptr(),
                            peer_ptrs.len() as i32,
                            peer_tokens.as_ptr(),
                            peer_weights.as_ptr(),
                            peer_tokens.len() as i32,
                        )
                    },
                    "peer moe launch",
                )?;
                Some(pdev)
            } else {
                None
            };
            let t_after_peer = if prof {
                Some(std::time::Instant::now())
            } else {
                None
            };

            // Launch GPU0 Local Experts NON-BLOCKING (overlaps with CPU + GPU1!)
            if !gpu.tokens.is_empty() {
                self.launch_moe_kernels(&x, gpu, &mut out, m, hidden, limit)?;
            }

            // Dual-GPU Concurrent Large-M Prefill Tensor Core Pipeline (reuses pinned `xh`!)
            let hp_flag = i32::from(host_pinned);
            if !tc_blobs.is_empty() || !ptc_blobs.is_empty() {
                tier.wait_bg_fill_idle();
                let t_tc0 = std::time::Instant::now();
                if !ptc_blobs.is_empty() {
                    let pdev = peer_dev_opt.expect("peer device");
                    let zero_out = if peer_launched.is_none() { 1 } else { 0 };
                    check(
                        unsafe {
                            ffi::lk_peer_moe_tc_prefill_prep(
                                self.options.device,
                                pdev,
                                x.as_ptr(),
                                xh.as_ptr(),
                                m as i32,
                                hidden as i32,
                                zero_out,
                            )
                        },
                        "peer moe tc prep",
                    )?;
                    peer_launched = Some(pdev);
                }
                let main_dev = self.options.device;
                let (rc0, rc1) = std::thread::scope(|s| {
                    let h1 = if !ptc_blobs.is_empty() {
                        let pdev = peer_dev_opt.expect("peer device");
                        let b_ref = &*ptc_blobs;
                        let h_ref = &*ptc_is_host;
                        let s_ref = &*ptc_scales;
                        let f_ref = &*ptc_first;
                        let l_ref = &*ptc_len;
                        let t_ref = &*ptc_tokens;
                        let w_ref = &*ptc_weights;
                        Some(s.spawn(move || unsafe {
                            ffi::lk_peer_moe_tc_prefill_exec(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                b_ref.as_ptr() as *const *const c_void,
                                h_ref.as_ptr(),
                                s_ref.as_ptr(),
                                f_ref.as_ptr(),
                                l_ref.as_ptr(),
                                b_ref.len() as i32,
                                t_ref.as_ptr(),
                                w_ref.as_ptr(),
                                t_ref.len() as i32,
                            )
                        }))
                    } else {
                        None
                    };
                    let r0 = if !tc_blobs.is_empty() {
                        unsafe {
                            ffi::lk_moe_nvfp4_tc_prefill(
                                x.as_ptr(),
                                tc_blobs.as_ptr() as *const *const c_void,
                                tc_is_host.as_ptr(),
                                tc_scales.as_ptr(),
                                tc_first.as_ptr(),
                                tc_len.as_ptr(),
                                tc_blobs.len() as i32,
                                tc_tokens.as_ptr(),
                                tc_weights.as_ptr(),
                                tc_tokens.len() as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                out.as_mut_ptr(),
                            )
                        }
                    } else {
                        0
                    };
                    let r1 = h1.map(|h| h.join().unwrap_or(1)).unwrap_or(0);
                    (r0, r1)
                });
                check(rc0, "moe tc prefill gpu0")?;
                check(rc1, "moe tc prefill gpu1")?;
                if tc_host_count >= 2 {
                    let tc_us = t_tc0.elapsed().as_micros() as u64;
                    self.decode_split
                        .lock()
                        .expect("decode_split")
                        .observe_tc_host(
                            m,
                            tc_host_g0,
                            tc_host_g1,
                            res_tc_gpu0,
                            res_tc_gpu1,
                            host_pinned,
                            tc_us,
                        );
                }
            }

            // Dual-GPU concurrent decode / mixed-prefill PCIe hybrid streaming
            if !dec_pcie0_blobs.is_empty() || !dec_pcie1_blobs.is_empty() {
                if !dec_pcie1_blobs.is_empty() {
                    let pdev = peer_dev_opt.expect("peer device");
                    let zero_out = if peer_launched.is_none() { 1 } else { 0 };
                    check(
                        unsafe {
                            ffi::lk_peer_moe_decode_prep(
                                self.options.device,
                                pdev,
                                x.as_ptr(),
                                xh.as_ptr(),
                                m as i32,
                                hidden as i32,
                                zero_out,
                            )
                        },
                        "peer moe decode prep",
                    )?;
                    peer_launched = Some(pdev);
                }
                let main_dev = self.options.device;
                let (rc0, rc1) = std::thread::scope(|s| {
                    let h1 = if !dec_pcie1_blobs.is_empty() {
                        let pdev = peer_dev_opt.expect("peer device");
                        let b_ref = &*dec_pcie1_blobs;
                        let s_ref = &*dec_pcie1_scales;
                        let f_ref = &*dec_pcie1_first;
                        let l_ref = &*dec_pcie1_len;
                        let t_ref = &*dec_pcie1_tokens;
                        let w_ref = &*dec_pcie1_weights;
                        Some(s.spawn(move || unsafe {
                            ffi::lk_peer_moe_nvfp4_stream(
                                main_dev,
                                pdev,
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                b_ref.as_ptr() as *const *const c_void,
                                s_ref.as_ptr(),
                                f_ref.as_ptr(),
                                l_ref.as_ptr(),
                                b_ref.len() as i32,
                                t_ref.as_ptr(),
                                w_ref.as_ptr(),
                                t_ref.len() as i32,
                            )
                        }))
                    } else {
                        None
                    };
                    let r0 = if !dec_pcie0_blobs.is_empty() {
                        unsafe {
                            ffi::lk_local_moe_nvfp4_stream(
                                x.as_ptr(),
                                out.as_mut_ptr(),
                                m as i32,
                                hidden as i32,
                                ffn_n as i32,
                                limit,
                                hp_flag,
                                dec_pcie0_blobs.as_ptr() as *const *const c_void,
                                dec_pcie0_scales.as_ptr(),
                                dec_pcie0_first.as_ptr(),
                                dec_pcie0_len.as_ptr(),
                                dec_pcie0_blobs.len() as i32,
                                dec_pcie0_tokens.as_ptr(),
                                dec_pcie0_weights.as_ptr(),
                                dec_pcie0_tokens.len() as i32,
                            )
                        }
                    } else {
                        0
                    };
                    let r1 = h1.map(|h| h.join().unwrap_or(1)).unwrap_or(0);
                    (r0, r1)
                });
                check(rc0, "local moe decode pcie stream")?;
                check(rc1, "peer moe decode pcie stream")?;
            }

            // GPU0 L2 Cache Read-Ahead during GPU0's idle wait behind CPU MoE
            let mut l2_prefetch = L2PrefetchGuard::new();
            if (pipelined_cpu.is_some() || sync_cpu.is_some())
                && tc_blobs.is_empty()
                && ptc_blobs.is_empty()
                && m <= 64
            {
                let next_layer = layer + 1;
                let cand_names = [
                    format!("blk.{next_layer}.attn_q_a"),
                    format!("blk.{next_layer}.attn_kv_a_mqa"),
                    format!("blk.{next_layer}.attn_q_b"),
                    format!("blk.{next_layer}.attn_gate"),
                ];
                let mut ptrs: [*const c_void; 4] = [std::ptr::null(); 4];
                let mut sizes: [usize; 4] = [0; 4];
                let mut count = 0usize;
                for name in &cand_names {
                    if let Ok(w) = self.weight(name) {
                        if let CudaWeight::Packed { data, .. } = &*w {
                            let bytes = data.len.saturating_sub(2) * 4;
                            if bytes >= 4096 {
                                ptrs[count] = data.as_ptr() as *const c_void;
                                sizes[count] = bytes;
                                count += 1;
                            }
                        }
                    }
                }
                if count == 0 {
                    if let Ok(w) = self.weight("output") {
                        if let CudaWeight::Packed { data, .. } = &*w {
                            let bytes = data.len.saturating_sub(2) * 4;
                            if bytes >= 4096 {
                                ptrs[0] = data.as_ptr() as *const c_void;
                                sizes[0] = bytes;
                                count = 1;
                            }
                        }
                    }
                }
                if count > 0 {
                    unsafe {
                        ffi::lk_l2_prefetch_begin(ptrs.as_ptr(), sizes.as_ptr(), count as i32);
                    }
                    l2_prefetch.activate();
                }
            }

            // Join GPU1 Compute Peer BEFORE waiting on CPU doorbell!
            if let Some(pdev) = peer_launched {
                check(
                    unsafe {
                        ffi::lk_peer_moe_join(
                            self.options.device,
                            pdev,
                            out.as_mut_ptr(),
                            (m * hidden) as i32,
                        )
                    },
                    "peer moe join",
                )?;
            }

            // Queue zero-copy GPU doorbell wait + add (NON-BLOCKING to host!) or sync fallback
            let mut sync_pure_cpu_us = 0u64;
            if let Some((handle, ring_slot, ring_seq)) = pipelined_cpu {
                check(
                    unsafe {
                        ffi::lk_cpu_moe_ring_wait_and_add(
                            ring_slot,
                            ring_seq,
                            out.as_mut_ptr(),
                            (m * hidden) as i32,
                        )
                    },
                    "cpu moe ring wait_and_add",
                )?;
                *PENDING_CPU_MOE.lock().expect("pending cpu moe") = Some(PendingCpuMoe {
                    handle,
                    cpu_experts: cpu_jobs.len(),
                    cpu_pairs,
                    cpu_expert_us: Arc::clone(&self.cpu_expert_us),
                    cpu_expert_pairs: Arc::clone(&self.cpu_expert_pairs),
                    cpu_expert_layers: Arc::clone(&self.cpu_expert_layers),
                    decode_split: Some(Arc::clone(&self.decode_split)),
                });
                HAS_PENDING_CPU_MOE.store(true, std::sync::atomic::Ordering::Release);
            } else if let Some(handle) = sync_cpu {
                let mut h2d_buf = self.cpu_h2d_pinned.lock().expect("h2d pinned");
                let dst = h2d_buf.as_f32_slice_mut(m * hidden)?;
                let cpu_pure_us = handle.join_into_us(dst);
                l2_prefetch.stop();
                sync_pure_cpu_us = cpu_pure_us;
                if m <= 64 {
                    self.decode_split.lock().expect("decode_split").observe_cpu(
                        cpu_jobs.len(),
                        cpu_pairs,
                        cpu_pure_us,
                    );
                } else {
                    self.decode_split
                        .lock()
                        .expect("decode_split")
                        .observe_prefill_cpu(cpu_jobs.len(), cpu_pairs, cpu_pure_us);
                }
                let d_cpu = DeviceBuffer::alloc(m * hidden)?;
                check(
                    unsafe {
                        ffi::lk_cuda_h2d_async(
                            d_cpu.as_mut_ptr() as *mut c_void,
                            dst.as_ptr() as *const c_void,
                            m * hidden * 4,
                        )
                    },
                    "moe cpu h2d async",
                )?;
                drop(h2d_buf);
                check(
                    unsafe {
                        ffi::lk_add_inplace(out.as_mut_ptr(), d_cpu.as_ptr(), (m * hidden) as i32)
                    },
                    "moe cpu add",
                )?;
                self.cpu_expert_us
                    .fetch_add(cpu_pure_us, std::sync::atomic::Ordering::Relaxed);
                self.cpu_expert_pairs
                    .fetch_add(cpu_pairs as u64, std::sync::atomic::Ordering::Relaxed);
                self.cpu_expert_layers
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let t_after_gpu_q = if prof {
                Some(std::time::Instant::now())
            } else {
                None
            };

            // Batch-update LRU heat + pin slots (2 locks total instead of ~100-512/layer!),
            // then queue at most 1 non-blocking background fill while slots are pinned.
            let n_gpu0 = gpu.exp_ptrs.len() + tc_blobs.len();
            let n_gpu1 = peer_ptrs.len() + ptc_blobs.len();
            let n_cpu = cpu_jobs.len();
            tier.record_hits_and_pin_batch(hit_slots);
            if unrecorded_misses > 0 {
                tier.misses
                    .fetch_add(unrecorded_misses, std::sync::atomic::Ordering::Relaxed);
            }
            if tc_host_count == 0 {
                for &(ex, ptr, len) in deferred_fills.iter() {
                    if tier.miss(layer, ex, ptr, len, false, true)?.is_some() {
                        tier.record_step_fill();
                    }
                }
            }
            tier.unpin_all();
            drop(meta_table);
            drop(scratch);
            drop(d2h_buf);
            drop(x);
            drop(latent);

            if prof {
                #[derive(Default)]
                struct DecProf {
                    layers: usize,
                    miss_layers: usize,
                    gpu0_exp: usize,
                    gpu1_exp: usize,
                    tc_host_exp: usize,
                    cpu_exp: usize,
                    cpu_pairs: usize,
                    flush_us: u64,
                    pure_cpu_us: u64,
                    rsync_us: u64,
                    rsync_miss_us: u64,
                    rsync_hit_us: u64,
                    prev_missed: bool,
                    part_us: u64,
                    cpu_disp_us: u64,
                    peer_us: u64,
                    gpu_q_us: u64,
                    fill_us: u64,
                }
                static DEC_PROF: Mutex<Option<DecProf>> = Mutex::new(None);
                let mut g = DEC_PROF.lock().unwrap();
                let st = g.get_or_insert_with(DecProf::default);
                if layer == 1 {
                    *st = DecProf::default();
                }
                let flush_u = (t_rsync0.unwrap() - t_flush0.unwrap()).as_micros() as u64;
                let rsync_u = (t_after_rsync.unwrap() - t_rsync0.unwrap()).as_micros() as u64;
                let part_u = (t_after_part.unwrap() - t_after_rsync.unwrap()).as_micros() as u64;
                let disp_u = (t_after_cpu_disp.unwrap() - t_after_part.unwrap()).as_micros() as u64;
                let peer_u = (t_after_peer.unwrap() - t_after_cpu_disp.unwrap()).as_micros() as u64;
                let gq_u = (t_after_gpu_q.unwrap() - t_after_peer.unwrap()).as_micros() as u64;
                let fill_u = t_after_gpu_q.unwrap().elapsed().as_micros() as u64;
                st.layers += 1;
                if n_cpu > 0 {
                    st.miss_layers += 1;
                }
                st.gpu0_exp += n_gpu0;
                st.gpu1_exp += n_gpu1;
                st.tc_host_exp += tc_host_count;
                st.cpu_exp += n_cpu;
                st.cpu_pairs += cpu_pairs;
                st.flush_us += flush_u;
                st.pure_cpu_us += prev_pure_cpu_us + sync_pure_cpu_us;
                st.rsync_us += rsync_u;
                if st.prev_missed {
                    st.rsync_miss_us += rsync_u;
                } else {
                    st.rsync_hit_us += rsync_u;
                }
                st.prev_missed = n_cpu > 0;
                st.part_us += part_u;
                st.cpu_disp_us += disp_u;
                st.peer_us += peer_u;
                st.gpu_q_us += gq_u;
                st.fill_us += fill_u;
                if layer == 41 {
                    eprintln!(
                        "[hy4 moe-dec T={m}] L={} missL={} exp(g0={} g1={} tch={} cpu={} {}p) | flush={:.2}ms (pure_cpu={:.2}ms) rsync={:.2}ms (hit={:.2} miss={:.2}) part={:.2}ms disp={:.2}ms peer={:.2}ms gq={:.2}ms fill={:.2}ms",
                        st.layers,
                        st.miss_layers,
                        st.gpu0_exp,
                        st.gpu1_exp,
                        st.tc_host_exp,
                        st.cpu_exp,
                        st.cpu_pairs,
                        st.flush_us as f64 / 1000.0,
                        st.pure_cpu_us as f64 / 1000.0,
                        st.rsync_us as f64 / 1000.0,
                        st.rsync_hit_us as f64 / 1000.0,
                        st.rsync_miss_us as f64 / 1000.0,
                        st.part_us as f64 / 1000.0,
                        st.cpu_disp_us as f64 / 1000.0,
                        st.peer_us as f64 / 1000.0,
                        st.gpu_q_us as f64 / 1000.0,
                        st.fill_us as f64 / 1000.0,
                    );
                }
            }

            let moe = self.tensor(vec![m, hidden], out);
            let moe = self.linear(&moe, routed_up_prefix, profile)?;
            return Ok(Some((moe, shared_out)));
        }

        let mut ids: Vec<u32> = rh[..n_out].to_vec();
        let mut wts: Vec<f32> = rh[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        drop(route_buf);

        let n_expert = ids
            .iter()
            .copied()
            .max()
            .map(|id| id as usize + 1)
            .unwrap_or(0);
        let tail_skip = self.route_tail_skip;
        if tail_skip >= 1 && tail_skip < k && m * k <= 512 {
            let held = tier.held_experts(layer, n_expert);
            let mut tail = vec![false; m * k];
            for tok in 0..m {
                for j in 0..k {
                    let i = tok * k + j;
                    let wi = wts[i];
                    let rank = (0..k)
                        .filter(|&jj| {
                            let wj = wts[tok * k + jj];
                            wj > wi || (wj == wi && tok * k + jj < i)
                        })
                        .count();
                    tail[i] = rank >= tail_skip;
                }
            }
            for i in 0..m * k {
                let ex = ids[i] as usize;
                if ex >= n_expert || held[ex] {
                    continue;
                }
                let all_tail = (0..m * k).filter(|&j| ids[j] == ids[i]).all(|j| tail[j]);
                if all_tail {
                    ids[i] = u32::MAX;
                    wts[i] = 0.0;
                }
            }
        }

        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        for tok in 0..m {
            for j in 0..k {
                let ex = ids[tok * k + j] as usize;
                if ex < n_expert {
                    by_expert[ex].push((tok, wts[tok * k + j]));
                }
            }
        }

        // 5. True 3-way overlap: CPU + GPU1 read pre-copied pinned `xh` directly
        //    (zero 2nd D2H sync!), while GPU0 executes local experts right behind `shared_out`!
        let xh = d2h_buf.as_f32_slice_mut(m * hidden)?;
        let (moe, _) = self.moe_blob_tier_with_shared(
            &x,
            &by_expert,
            experts_prefix,
            m,
            hidden,
            limit,
            &tier,
            None,
            Some(xh),
        )?;
        drop(d2h_buf);
        drop(x);
        drop(latent);
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        Ok(Some((moe, shared_out)))
    }

    fn linears(
        &self,
        input: &TensorHandle,
        prefixes: &[&str],
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<TensorHandle>> {
        let replaying = self.graph.mode() == graph::Mode::Replaying;
        if self.no_multi {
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
        let all_q8 = weights.iter().all(|w| {
            matches!(
                &**w,
                CudaWeight::Packed {
                    dtype: QuantType::Q8_0,
                    ..
                }
            )
        });
        let all_q4 = weights.iter().all(|w| {
            matches!(
                &**w,
                CudaWeight::Packed {
                    dtype: QuantType::Q4_0,
                    ..
                }
            )
        });
        let can_q8_m1 = all_q8 && m == 1 && k.is_multiple_of(128);
        let can_q8_i8_tc = all_q8
            && !self.no_tc_gemm
            && (self.q8_tc_min_m..=256).contains(&m)
            && k.is_multiple_of(32);
        let q8_multi_max = if self.no_tc_gemm {
            24
        } else {
            self.q8_tc_min_m
        };
        let can_q8_multi = all_q8 && (2..q8_multi_max).contains(&m) && k.is_multiple_of(128);
        let can_q4_multi = all_q4 && (1..32).contains(&m) && k.is_multiple_of(32);
        if (!can_q8_m1 && !can_q8_multi && !can_q4_multi && !can_q8_i8_tc)
            || prefixes.len() < 2
            || prefixes.len() > 4
        {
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
        let x = self.buf(input)?;
        let ns: Vec<i32> = weights.iter().map(|w| w.rows() as i32).collect();
        let wp: Vec<*const u8> = weights
            .iter()
            .map(|w| match &**w {
                CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                _ => unreachable!(),
            })
            .collect();
        if can_q8_i8_tc {
            let outs: Vec<DeviceBuffer> = weights
                .iter()
                .map(|w| DeviceBuffer::alloc(m * w.rows()))
                .collect::<Result<_>>()?;
            let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
            let arg = |i: usize| -> (*const u8, *mut f32, i32) {
                if i < prefixes.len() {
                    (wp[i], op[i], ns[i])
                } else {
                    (std::ptr::null(), std::ptr::null_mut(), 0)
                }
            };
            let (w0, o0, n0) = arg(0);
            let (w1, o1, n1) = arg(1);
            let (w2, o2, n2) = arg(2);
            let (w3, o3, n3) = arg(3);
            let rc = unsafe {
                ffi::lk_gemm_q8_0_i8_tc_multi(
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
                    m as i32,
                    k as i32,
                )
            };
            if rc == 0 {
                let handles: Vec<TensorHandle> = outs
                    .into_iter()
                    .zip(weights.iter())
                    .map(|(o, w)| self.tensor(vec![m, w.rows()], o))
                    .collect();
                return Ok(handles);
            }
            // Fallback (e.g. LK_NO_Q8_I8_TC=1 or pre-Ampere GPU): fall back to per-matrix linear()
            drop(outs);
            return prefixes
                .iter()
                .map(|p| self.linear(input, p, _profile))
                .collect();
        }
        if can_q8_m1 {
            let outs: Vec<DeviceBuffer> = weights
                .iter()
                .map(|w| DeviceBuffer::alloc(w.rows()))
                .collect::<Result<_>>()?;
            let acc: i32 = ns
                .iter()
                .map(|&n| {
                    let rpw = if n <= 2048 { 1 } else { 4 };
                    (n + 8 * rpw - 1) / (8 * rpw)
                })
                .sum();
            let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
            let arg = |i: usize| -> (*const u8, *mut f32, i32) {
                if i < prefixes.len() {
                    (wp[i], op[i], ns[i])
                } else {
                    (std::ptr::null(), std::ptr::null_mut(), 0)
                }
            };
            let (w0, o0, n0) = arg(0);
            let (w1, o1, n1) = arg(1);
            let (w2, o2, n2) = arg(2);
            let (w3, o3, n3) = arg(3);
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
                .map(|o| self.tensor(vec![1, o.len], o))
                .collect();
            return Ok(handles);
        }
        // Multi-token (m = 2..23 Q8_0 or m = 1..31 Q4_0) fused multi-matrix GEMV in 8-row chunks
        let outs: Vec<DeviceBuffer> = weights
            .iter()
            .map(|w| DeviceBuffer::alloc(m * w.rows()))
            .collect::<Result<_>>()?;
        let op: Vec<*mut f32> = outs.iter().map(|o| o.as_mut_ptr()).collect();
        for c in (0..m).step_by(8) {
            let mc = (m - c).min(8);
            let xc = unsafe { x.as_ptr().add(c * k) };
            let arg = |i: usize| -> (*const u8, *mut f32, i32) {
                if i < prefixes.len() {
                    (wp[i], unsafe { op[i].add(c * ns[i] as usize) }, ns[i])
                } else {
                    (std::ptr::null(), std::ptr::null_mut(), 0)
                }
            };
            let (w0, o0, n0) = arg(0);
            let (w1, o1, n1) = arg(1);
            let (w2, o2, n2) = arg(2);
            let (w3, o3, n3) = arg(3);
            let is_dfly = prefixes.first().is_some_and(|p| p.starts_with("dfly."));
            let use_dp4a_multi = all_q8 && k >= 1024 && (!self.no_dp4a || (mc >= 2 && is_dfly));
            let use_q4_dp4a_multi =
                !all_q8 && k >= 1024 && m >= 2 && is_dfly && dfly_q4_dp4a_enabled();
            let rc = if use_dp4a_multi {
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi_dp4a(
                        xc,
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
                        mc as i32,
                        k as i32,
                    )
                }
            } else if all_q8 {
                unsafe {
                    ffi::lk_cuda_gemv_q8_0_multi_m(
                        xc,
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
                        mc as i32,
                        k as i32,
                    )
                }
            } else if use_q4_dp4a_multi {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                        xc,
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
                        mc as i32,
                        k as i32,
                    )
                }
            } else {
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_m(
                        xc,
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
                        mc as i32,
                        k as i32,
                    )
                }
            };
            check(
                rc,
                if all_q8 {
                    "gemv_q8_multi_m"
                } else {
                    "gemv_q4_multi_m"
                },
            )?;
        }
        let handles: Vec<TensorHandle> = outs
            .into_iter()
            .zip(weights.iter())
            .map(|(o, w)| self.tensor(vec![m, w.rows()], o))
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
        let pos = self.host_input_u32(positions)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        // out-of-place: copy then rotate (after replay check so graph replay does 0 extra copies!)
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe { ffi::lk_copy_f32(x.as_ptr(), out.as_mut_ptr(), rows * cols) },
            "copy",
        )?;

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
        if x.len != y.len {
            return Err(EngineError::TensorShape(format!(
                "add: len mismatch {} vs {}",
                x.len, y.len
            )));
        }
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

    fn slice_rows(&self, input: &TensorHandle, start: usize, count: usize) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2("slice_rows")?;
        if start + count > rows {
            return Err(EngineError::InvalidArgument(format!(
                "slice_rows: [{start}..{}) out of bounds for {rows}",
                start + count
            )));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(count * cols)?;
        if count > 0 && cols > 0 {
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        out.as_mut_ptr() as *mut c_void,
                        x.as_ptr().add(start * cols) as *const c_void,
                        count * cols * 4,
                    )
                },
                "slice_rows d2d",
            )?;
        }
        Ok(self.tensor(vec![count, cols], out))
    }

    fn concat_rows(&self, parts: &[&TensorHandle]) -> Result<TensorHandle> {
        if parts.is_empty() {
            return Err(EngineError::InvalidArgument("concat_rows: empty".into()));
        }
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        let cols = parts[0].try_dims2("concat_rows")?.1;
        let mut total_rows = 0usize;
        let mut bufs = Vec::with_capacity(parts.len());
        for p in parts {
            let (r, c) = p.try_dims2("concat_rows")?;
            if c != cols {
                return Err(EngineError::InvalidArgument(format!(
                    "concat_rows: col mismatch {c} vs {cols}"
                )));
            }
            total_rows += r;
            bufs.push((r, self.buf(p)?));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(total_rows * cols)?;
        let mut off = 0usize;
        for (r, b) in bufs {
            if r > 0 && cols > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            out.as_mut_ptr().add(off * cols) as *mut c_void,
                            b.as_ptr() as *const c_void,
                            r * cols * 4,
                        )
                    },
                    "concat_rows d2d",
                )?;
            }
            off += r;
        }
        Ok(self.tensor(vec![total_rows, cols], out))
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
        // Only drain the work stream when this request actually owns a captured
        // graph or recurrent state buffers (avoids stalling concurrent decode on
        // stateless models / Hy4 SWA-only requests).
        let has_graph = self.graph.has_owner(request_id);
        let has_rec = self
            .recurrent
            .lock()
            .expect("recurrent")
            .keys()
            .any(|&(_, id)| id == request_id);
        if has_graph || has_rec {
            flush_pending_cpu_moe();
            unsafe { ffi::lk_cuda_stream_synchronize() };
        }
        self.spec_recording
            .lock()
            .expect("spec")
            .remove(&request_id);
        if has_graph {
            self.graph.forget(request_id);
        }
        if has_rec {
            self.recurrent
                .lock()
                .expect("recurrent")
                .retain(|(_, id), _| *id != request_id);
        }
        for layer in self.kv.read().expect("kv").values() {
            if let Some(ring) = &layer.ring {
                ring.lock().expect("swa ring").release(request_id);
            }
        }
        for idx in self.hy4_idx_pools.read().expect("hy4 idx").values() {
            idx.stage.lock().expect("idx stage").release(request_id);
        }
        for qsa in self.qsa_pools.read().expect("qsa pools").values() {
            qsa.stage.lock().expect("qsa stage").release(request_id);
        }
    }
    fn begin_recurrent_spec_verify(&self, request_id: u64) -> Result<()> {
        // Pre-allocate snapshot buffers outside CUDA-graph capture; the actual
        // snapshot writes are fused inline into `k_gdn_prep` / `k_gdn_rows`
        // (and `depthwise_conv1d` for non-GDN conv layers), eliminating 60+
        // per-round cudaMemcpyAsync calls on the critical path.
        let mut rec = self.recurrent.lock().expect("recurrent");
        for ((_, id), entry) in rec.iter_mut() {
            if *id != request_id {
                continue;
            }
            if let Some(ref conv) = entry.conv {
                let need = conv.len;
                if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
            }
            if let Some(ref state) = entry.state {
                let need = state.len;
                if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
            }
            entry.verify_conv = None;
            entry.verify_gdn = None;
        }
        self.spec_recording.lock().expect("spec").insert(request_id);
        Ok(())
    }
    fn commit_recurrent_spec_verify(
        &self,
        request_id: u64,
        n_keep: usize,
        n_total: usize,
    ) -> Result<()> {
        self.spec_recording
            .lock()
            .expect("spec")
            .remove(&request_id);
        let mut rec = self.recurrent.lock().expect("recurrent");
        let mut gdn_scratch: Option<DeviceBuffer> = None;
        for ((_, id), entry) in rec.iter_mut() {
            if *id != request_id {
                continue;
            }
            let vconv = entry.verify_conv.take();
            let vgdn = entry.verify_gdn.take();
            if n_keep >= n_total {
                continue;
            }
            if let (Some(vc), Some(ref conv), Some(ref snap)) =
                (vconv, &entry.conv, &entry.snap_conv)
            {
                check(
                    unsafe { ffi::lk_copy_f32(snap.as_ptr(), conv.as_mut_ptr(), conv.len) },
                    "restore_conv",
                )?;
                if n_keep > 0 {
                    check(
                        unsafe {
                            ffi::lk_conv1d_history(
                                vc.x.as_ptr().add(vc.start_elem) as *mut f32,
                                conv.as_mut_ptr(),
                                n_keep as i32,
                                vc.hist_rows as i32,
                                vc.c as i32,
                            )
                        },
                        "rollback conv1d_history",
                    )?;
                }
            }
            if let (Some(vg), Some(ref state), Some(ref snap)) =
                (vgdn, &entry.state, &entry.snap_state)
            {
                check(
                    unsafe { ffi::lk_copy_f32(snap.as_ptr(), state.as_mut_ptr(), state.len) },
                    "restore_state",
                )?;
                if n_keep > 0 {
                    let need_out = (vg.start + n_keep) * vg.heads * vg.dv;
                    if gdn_scratch.as_ref().is_none_or(|b| b.len < need_out) {
                        gdn_scratch = Some(DeviceBuffer::alloc(need_out)?);
                    }
                    let out = gdn_scratch.as_ref().unwrap();
                    check(
                        unsafe {
                            ffi::lk_gdn(
                                vg.q.as_ptr(),
                                vg.k.as_ptr(),
                                vg.v.as_ptr(),
                                vg.g.as_ptr(),
                                vg.beta.as_ptr(),
                                state.as_mut_ptr(),
                                out.as_mut_ptr(),
                                vg.start as i32,
                                (vg.start + n_keep) as i32,
                                vg.k_heads as i32,
                                vg.heads as i32,
                                vg.dk as i32,
                                vg.dv as i32,
                            )
                        },
                        "rollback gdn",
                    )?;
                }
            }
        }
        Ok(())
    }
    fn depthwise_conv1d(
        &self,
        layer_prefix: &str,
        x: &TensorHandle,
        weight_prefix: &str,
        dilation: usize,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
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
        // Record before `replaying()` so CUDA-graph verify replays also capture live inputs!
        {
            let spec = self.spec_recording.lock().expect("spec");
            if !spec.is_empty() {
                let mut rec = self.recurrent.lock().expect("recurrent");
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    if spec.contains(&id) {
                        let start = ctx.cu_seqlens_q[seq] as usize;
                        if let Some(entry) = rec.get_mut(&(layer_prefix.to_string(), id)) {
                            entry.verify_conv = Some(VerifyConvCuda {
                                x: Arc::clone(xb),
                                start_elem: start * c,
                                hist_rows,
                                c,
                            });
                        }
                    }
                }
            }
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(rows * c)?;
        let spec_ids: Vec<u64> = {
            let spec = self.spec_recording.lock().expect("spec");
            ctx.seq_ids
                .iter()
                .copied()
                .filter(|id| spec.contains(id))
                .collect()
        };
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
            if spec_ids.contains(&id) {
                let need = hist_rows * c;
                if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
                let hist_r = entry.conv.as_ref().expect("conv");
                let snap = entry.snap_conv.as_ref().expect("snap_conv");
                check(
                    unsafe { ffi::lk_copy_f32(hist_r.as_ptr(), snap.as_mut_ptr(), need) },
                    "snap_conv",
                )?;
                entry.verify_conv = Some(VerifyConvCuda {
                    x: Arc::clone(xb),
                    start_elem: start * c,
                    hist_rows,
                    c,
                });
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
    fn gdn_log_decay_weights(
        &self,
        alpha: &TensorHandle,
        dt_bias_prefix: &str,
        a_log_prefix: &str,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let ab = self.buf(alpha)?;
        let dw = self.weight(dt_bias_prefix)?;
        let lw = self.weight(a_log_prefix)?;
        let (CudaWeight::F32 { data: db, .. }, CudaWeight::F32 { data: lb, .. }) = (&*dw, &*lw)
        else {
            return Err(EngineError::Backend(format!(
                "gdn_log_decay_weights: {dt_bias_prefix}/{a_log_prefix} must be f32"
            )));
        };
        let h = db.len;
        if h == 0 || lb.len != h || ab.len % h != 0 {
            return Err(EngineError::TensorShape(format!(
                "gdn_log_decay_weights: alpha {} elements, dt_bias {h}, a_log {}",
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
    fn hc_combine(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        inject: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let t = block.shape().first().copied().unwrap_or(1);
        let (rb, bb, ib) = (self.buf(res)?, self.buf(block)?, self.buf(inject)?);
        let n = bb.len / t.max(1);
        let out = DeviceBuffer::alloc(rb.len)?;
        check(
            unsafe {
                ffi::lk_hc_combine(
                    rb.as_ptr(),
                    bb.as_ptr(),
                    ib.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    groups as i32,
                    n as i32,
                )
            },
            "hc_combine",
        )?;
        Ok(self.tensor(res.shape().to_vec(), out))
    }
    fn rmsnorm_rope(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if positions.len() != rows || cols % head_dim != 0 {
            return Err(EngineError::TensorShape(
                "rmsnorm_rope: shape mismatch".into(),
            ));
        }
        if rope_type == RopeType::None {
            return self.rmsnorm_per_head(input, weight_prefix, eps, head_dim);
        }
        let pos = self.host_input_u32(positions)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let x = self.buf(input)?;
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: gamma, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: norm must be f32"
            )));
        };
        let out = DeviceBuffer::alloc(rows * cols)?;
        let rt = if rope_type == RopeType::NeoX { 0 } else { 1 };
        check(
            unsafe {
                ffi::lk_rmsnorm_rope(
                    x.as_ptr(),
                    gamma.as_ptr(),
                    pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    rows as i32,
                    (cols / head_dim) as i32,
                    head_dim as i32,
                    theta,
                    rt,
                    rot_dim as i32,
                    eps,
                )
            },
            "rmsnorm_rope",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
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
        {
            let spec = self.spec_recording.lock().expect("spec");
            if !spec.is_empty() {
                let mut rec = self.recurrent.lock().expect("recurrent");
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    if spec.contains(&id) {
                        let start = ctx.cu_seqlens_q[seq] as usize;
                        if let Some(entry) = rec.get_mut(&(layer_prefix.to_string(), id)) {
                            entry.verify_gdn = Some(VerifyGdnCuda {
                                q: Arc::clone(qb),
                                k: Arc::clone(kb),
                                v: Arc::clone(vb),
                                g: Arc::clone(gb),
                                beta: Arc::clone(bb),
                                start,
                                k_heads,
                                heads,
                                dk,
                                dv,
                            });
                        }
                    }
                }
            }
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(rows * heads * dv)?;
        let spec_ids: Vec<u64> = {
            let spec = self.spec_recording.lock().expect("spec");
            ctx.seq_ids
                .iter()
                .copied()
                .filter(|id| spec.contains(id))
                .collect()
        };
        let mut rec = self.recurrent.lock().expect("recurrent");
        let can_batch_gdn =
            ctx.seq_ids.len() > 1 && dk.is_multiple_of(128) && dk <= 1024 && dv.is_multiple_of(8);
        if can_batch_gdn {
            let n_seqs = ctx.seq_ids.len();
            let mut state_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
            let mut snap_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
            let mut any_snap = false;
            for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                let start = ctx.cu_seqlens_q[seq] as usize;
                let key = (layer_prefix.to_string(), id);
                let entry = rec.entry(key).or_default();
                if entry.state.is_none() {
                    entry.state = Some(DeviceBuffer::zeroed(heads * dv * dk)?);
                }
                let snap_ptr = if spec_ids.contains(&id) {
                    let need = heads * dv * dk;
                    if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                        entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    }
                    entry.verify_gdn = Some(VerifyGdnCuda {
                        q: Arc::clone(qb),
                        k: Arc::clone(kb),
                        v: Arc::clone(vb),
                        g: Arc::clone(gb),
                        beta: Arc::clone(bb),
                        start,
                        k_heads,
                        heads,
                        dk,
                        dv,
                    });
                    any_snap = true;
                    entry.snap_state.as_ref().unwrap().as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                state_ptrs.push(entry.state.as_ref().expect("state").as_mut_ptr());
                snap_ptrs.push(snap_ptr);
            }
            let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
            let state_bytes = unsafe {
                std::slice::from_raw_parts(
                    state_ptrs.as_ptr() as *const u8,
                    std::mem::size_of_val(state_ptrs.as_slice()),
                )
            };
            let d_states = self
                .graph
                .host_input(state_bytes, state_bytes.len().div_ceil(4))?;
            let d_snaps = if any_snap {
                let snap_bytes = unsafe {
                    std::slice::from_raw_parts(
                        snap_ptrs.as_ptr() as *const u8,
                        std::mem::size_of_val(snap_ptrs.as_slice()),
                    )
                };
                Some(
                    self.graph
                        .host_input(snap_bytes, snap_bytes.len().div_ceil(4))?,
                )
            } else {
                None
            };
            let snap_arr = d_snaps
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const *mut f32);
            check(
                unsafe {
                    ffi::lk_gdn_batched(
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        gb.as_ptr(),
                        bb.as_ptr(),
                        d_states.as_ptr() as *const *mut f32,
                        snap_arr,
                        d_cu.as_ptr() as *const i32,
                        out.as_mut_ptr(),
                        n_seqs as i32,
                        k_heads as i32,
                        heads as i32,
                        dk as i32,
                        dv as i32,
                    )
                },
                "gdn_batched",
            )?;
            return Ok(self.tensor(vec![rows, heads * dv], out));
        }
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
            let snap_ptr = if spec_ids.contains(&id) {
                let need = heads * dv * dk;
                if entry.snap_state.as_ref().is_none_or(|b| b.len != need) {
                    entry.snap_state = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                }
                entry.verify_gdn = Some(VerifyGdnCuda {
                    q: Arc::clone(qb),
                    k: Arc::clone(kb),
                    v: Arc::clone(vb),
                    g: Arc::clone(gb),
                    beta: Arc::clone(bb),
                    start,
                    k_heads,
                    heads,
                    dk,
                    dv,
                });
                entry.snap_state.as_ref().unwrap().as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let state = entry.state.as_ref().expect("state");
            check(
                unsafe {
                    ffi::lk_gdn_snap(
                        qb.as_ptr(),
                        kb.as_ptr(),
                        vb.as_ptr(),
                        gb.as_ptr(),
                        bb.as_ptr(),
                        state.as_mut_ptr(),
                        snap_ptr,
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
    fn gdn_prep(
        &self,
        conv_prefix: &str,
        qkv: &TensorHandle,
        conv_w: &str,
        beta_p: &TensorHandle,
        alpha: &TensorHandle,
        dt_bias: &str,
        a_log: &str,
        hk: usize,
        hv: usize,
        d: usize,
        eps: f32,
        ctx: &ForwardContext,
    ) -> Result<(
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
    )> {
        let (rows, c) = qkv.try_dims2("gdn_prep")?;
        let cw = self.weight(conv_w)?;
        let dt_w = self.weight(dt_bias)?;
        let al_w = self.weight(a_log)?;
        let fused_ok = !ctx.seq_ids.is_empty()
            && rows >= 1
            && d == 128
            && c == (2 * hk + hv) * d
            && matches!(&*cw, CudaWeight::F32 { .. })
            && matches!(&*dt_w, CudaWeight::F32 { .. })
            && matches!(&*al_w, CudaWeight::F32 { .. });
        let taps = match &*cw {
            CudaWeight::F32 { data, .. } if c > 0 => data.len / c,
            _ => 0,
        };
        if fused_ok && (1..=4).contains(&taps) {
            let hist_rows = taps - 1;
            {
                let spec = self.spec_recording.lock().expect("spec");
                if !spec.is_empty() {
                    let qkv_b = self.buf(qkv)?;
                    let mut rec = self.recurrent.lock().expect("recurrent");
                    for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                        if spec.contains(&id) {
                            let start = ctx.cu_seqlens_q[seq] as usize;
                            if let Some(entry) = rec.get_mut(&(conv_prefix.to_string(), id)) {
                                entry.verify_conv = Some(VerifyConvCuda {
                                    x: Arc::clone(qkv_b),
                                    start_elem: start * c,
                                    hist_rows,
                                    c,
                                });
                            }
                        }
                    }
                }
            }
            if ctx.seq_ids.len() == 1 {
                if let Some(q) = self.replaying() {
                    let k = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay k".into()))?;
                    let v = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay v".into()))?;
                    let g = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay g".into()))?;
                    let beta = self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("gdn_prep replay beta".into()))?;
                    return Ok((q, k, v, g, beta));
                }
            }
            let (qkv_b, bp_b, alpha_b) = (self.buf(qkv)?, self.buf(beta_p)?, self.buf(alpha)?);
            let (cw_p, dt_p, al_p) = match (&*cw, &*dt_w, &*al_w) {
                (
                    CudaWeight::F32 { data: cw, .. },
                    CudaWeight::F32 { data: dt, .. },
                    CudaWeight::F32 { data: al, .. },
                ) => (cw.as_ptr(), dt.as_ptr(), al.as_ptr()),
                _ => unreachable!(),
            };
            let spec_ids: Vec<u64> = {
                let spec = self.spec_recording.lock().expect("spec");
                ctx.seq_ids
                    .iter()
                    .copied()
                    .filter(|id| spec.contains(id))
                    .collect()
            };
            let q_out = DeviceBuffer::alloc(rows * hk * d)?;
            let k_out = DeviceBuffer::alloc(rows * hk * d)?;
            let v_out = DeviceBuffer::alloc(rows * hv * d)?;
            let g_out = DeviceBuffer::alloc(rows * hv)?;
            let beta_out = DeviceBuffer::alloc(rows * hv)?;
            if ctx.seq_ids.len() == 1 {
                let recording = spec_ids.contains(&ctx.seq_ids[0]);
                let mut rec = self.recurrent.lock().expect("recurrent");
                let entry = rec
                    .entry((conv_prefix.to_string(), ctx.seq_ids[0]))
                    .or_default();
                if entry.conv.is_none() {
                    entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
                }
                let snap_ptr = if recording {
                    let need = hist_rows * c;
                    if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                        entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    }
                    entry.verify_conv = Some(VerifyConvCuda {
                        x: Arc::clone(qkv_b),
                        start_elem: 0,
                        hist_rows,
                        c,
                    });
                    entry.snap_conv.as_ref().unwrap().as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let hist = entry.conv.as_ref().expect("conv");
                check(
                    unsafe {
                        ffi::lk_gdn_prep_snap(
                            qkv_b.as_ptr(),
                            hist.as_mut_ptr(),
                            snap_ptr,
                            cw_p,
                            bp_b.as_ptr(),
                            alpha_b.as_ptr(),
                            dt_p,
                            al_p,
                            q_out.as_mut_ptr(),
                            k_out.as_mut_ptr(),
                            v_out.as_mut_ptr(),
                            g_out.as_mut_ptr(),
                            beta_out.as_mut_ptr(),
                            rows as i32,
                            taps as i32,
                            hk as i32,
                            hv as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "gdn_prep",
                )?;
            } else {
                let n_seqs = ctx.seq_ids.len();
                let mut rec = self.recurrent.lock().expect("recurrent");
                let mut hist_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
                let mut snap_ptrs: Vec<*mut f32> = Vec::with_capacity(n_seqs);
                let mut any_snap = false;
                for (seq, &id) in ctx.seq_ids.iter().enumerate() {
                    let start = ctx.cu_seqlens_q[seq] as usize;
                    let entry = rec.entry((conv_prefix.to_string(), id)).or_default();
                    if entry.conv.is_none() {
                        entry.conv = Some(DeviceBuffer::zeroed(hist_rows * c)?);
                    }
                    let snap_ptr = if spec_ids.contains(&id) {
                        let need = hist_rows * c;
                        if entry.snap_conv.as_ref().is_none_or(|b| b.len != need) {
                            entry.snap_conv = Some(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                        }
                        entry.verify_conv = Some(VerifyConvCuda {
                            x: Arc::clone(qkv_b),
                            start_elem: start * c,
                            hist_rows,
                            c,
                        });
                        any_snap = true;
                        entry.snap_conv.as_ref().unwrap().as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    hist_ptrs.push(entry.conv.as_ref().expect("conv").as_mut_ptr());
                    snap_ptrs.push(snap_ptr);
                }
                let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
                let hist_bytes = unsafe {
                    std::slice::from_raw_parts(
                        hist_ptrs.as_ptr() as *const u8,
                        std::mem::size_of_val(hist_ptrs.as_slice()),
                    )
                };
                let d_hists = self
                    .graph
                    .host_input(hist_bytes, hist_bytes.len().div_ceil(4))?;
                let d_snaps = if any_snap {
                    let snap_bytes = unsafe {
                        std::slice::from_raw_parts(
                            snap_ptrs.as_ptr() as *const u8,
                            std::mem::size_of_val(snap_ptrs.as_slice()),
                        )
                    };
                    Some(
                        self.graph
                            .host_input(snap_bytes, snap_bytes.len().div_ceil(4))?,
                    )
                } else {
                    None
                };
                let snap_arr = d_snaps
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr() as *const *mut f32);
                check(
                    unsafe {
                        ffi::lk_gdn_prep_batched(
                            qkv_b.as_ptr(),
                            d_hists.as_ptr() as *const *mut f32,
                            snap_arr,
                            d_cu.as_ptr() as *const i32,
                            cw_p,
                            bp_b.as_ptr(),
                            alpha_b.as_ptr(),
                            dt_p,
                            al_p,
                            q_out.as_mut_ptr(),
                            k_out.as_mut_ptr(),
                            v_out.as_mut_ptr(),
                            g_out.as_mut_ptr(),
                            beta_out.as_mut_ptr(),
                            n_seqs as i32,
                            taps as i32,
                            hk as i32,
                            hv as i32,
                            d as i32,
                            eps,
                        )
                    },
                    "gdn_prep_batched",
                )?;
            }
            return Ok((
                self.tensor(vec![rows, hk * d], q_out),
                self.tensor(vec![rows, hk * d], k_out),
                self.tensor(vec![rows, hv * d], v_out),
                self.tensor(vec![rows, hv], g_out),
                self.tensor(vec![rows, hv], beta_out),
            ));
        }
        // Fallback for non-128 d, multi-sequence batches, or taps > 4.
        let conv = self.depthwise_conv1d(conv_prefix, qkv, conv_w, 1, ctx)?;
        let conv = self.silu(&conv)?;
        let (q, rest) = self.split_cols(&conv, hk * d)?;
        let (k, v) = self.split_cols(&rest, hk * d)?;
        let q = self.l2norm_groups(&q, hk, eps)?;
        let k = self.l2norm_groups(&k, hk, eps)?;
        let beta = self.sigmoid(beta_p)?;
        let g = self.gdn_log_decay_weights(alpha, dt_bias, a_log)?;
        Ok((q, k, v, g, beta))
    }
    fn rmsnorm_per_head_mul_sigmoid(
        &self,
        x: &TensorHandle,
        gate: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let (rows, cols) = x.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} % {head_dim}"
            )));
        }
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data: gw, .. } = &*w else {
            let normed = self.rmsnorm_per_head(x, weight_prefix, eps, head_dim)?;
            return self.mul_sigmoid(&normed, gate);
        };
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, gb) = (self.buf(x)?, self.buf(gate)?);
        let out = DeviceBuffer::alloc(rows * cols)?;
        let total_heads = rows * (cols / head_dim);
        check(
            unsafe {
                ffi::lk_rmsnorm_mul_sigmoid(
                    xb.as_ptr(),
                    gb.as_ptr(),
                    gw.as_ptr(),
                    out.as_mut_ptr(),
                    total_heads as i32,
                    head_dim as i32,
                    eps,
                )
            },
            "rmsnorm_mul_sigmoid",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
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

    fn mul_sigmoid(&self, x: &TensorHandle, gate: &TensorHandle) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xb, gb) = (self.buf(x)?, self.buf(gate)?);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe {
                ffi::lk_mul_sigmoid(xb.as_ptr(), gb.as_ptr(), out.as_mut_ptr(), xb.len as i32)
            },
            "mul_sigmoid",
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
        // (16384 blocks = 262,144 tokens) keeps the captured copy valid
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let v_ptr = layer.ensure_v()?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        if layer.storage == KvStorage::StdInt8 {
            let row_bytes = layer.storage.row_bytes(row_len);
            check(
                unsafe {
                    ffi::lk_kv_write_i8(
                        kb.as_ptr(),
                        vb.as_ptr(),
                        layer.k.as_mut_ptr() as *mut c_void,
                        v_ptr as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n_tokens as i32,
                        row_len as i32,
                        row_bytes as i32,
                    )
                },
                "kv_write_i8",
            )?;
            let splits = if n_tokens <= 8 { 8 } else { 1 };
            let mut sc = self.qsa_scratch.lock().expect("qsa scratch");
            let split_ptr = if splits > 1 {
                QsaScratch::ensure_buf(&mut sc.split_k, n_tokens * n_heads * splits * (hd + 2))?
            } else {
                std::ptr::null_mut()
            };
            check(
                unsafe {
                    ffi::lk_attention_hd_i8(
                        qb.as_ptr(),
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        row_bytes as i32,
                        n_tokens as i32,
                        split_ptr,
                        splits as i32,
                        out.as_mut_ptr(),
                    )
                },
                "attention_hd_i8",
            )?;
            drop(sc);
            return Ok(self.tensor(vec![n_tokens, q_cols], out));
        }
        check(
            unsafe {
                ffi::lk_kv_write(
                    kb.as_ptr(),
                    vb.as_ptr(),
                    layer.k.as_mut_ptr(),
                    v_ptr,
                    d_slots.as_ptr() as *const i32,
                    n_tokens as i32,
                    row_len as i32,
                )
            },
            "kv_write",
        )?;
        let args = (
            layer.k.as_ptr(),
            v_ptr as *const f32,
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

    #[allow(clippy::too_many_arguments)]
    fn attention_qsa(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        q_idx: &TensorHandle,
        k_raw: &TensorHandle,
        layer_prefix: &str,
        idx_k_norm: &str,
        positions: &[u32],
        ctx: &ForwardContext,
        kpool: usize,
        top_k: usize,
        rope_theta: f32,
        rope_dim: usize,
        rms_norm_eps: f32,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb) = (self.buf(q)?, self.buf(k)?, self.buf(v)?);
        let (qib, krb) = (self.buf(q_idx)?, self.buf(k_raw)?);
        let (n_tokens, q_cols) = q.try_dims2("attention_qsa q")?;
        let (_, qi_cols) = q_idx.try_dims2("attention_qsa q_idx")?;
        let (_, idx_dim) = k_raw.try_dims2("attention_qsa k_raw")?;
        if kpool < 2
            || !top_k.is_multiple_of(kpool)
            || idx_dim == 0
            || !qi_cols.is_multiple_of(idx_dim)
        {
            return Err(EngineError::TensorShape(format!(
                "cuda attention_qsa: invalid geometry kpool={kpool} top_k={top_k} qi_cols={qi_cols} idx_dim={idx_dim}"
            )));
        }
        let idx_heads = qi_cols / idx_dim;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("attention_qsa: no KV cache for {layer_prefix}"))
            })?;
        let (hd, n_kv, bs) = (layer.head_dim, layer.num_kv_heads, layer.block_size);
        if !bs.is_multiple_of(kpool) {
            return Err(EngineError::Backend(format!(
                "cuda attention_qsa: block_size {bs} must be a multiple of kpool {kpool}"
            )));
        }
        let tiled = hd > 32;
        if tiled && (hd % 32 != 0 || hd > 256) {
            return Err(EngineError::Backend(format!(
                "cuda attention_qsa: head_dim {hd} needs a multiple of 32 up to 256"
            )));
        }
        let knorm_w = self.weight(idx_k_norm)?;
        let CudaWeight::F32 { data: knorm, .. } = &*knorm_w else {
            return Err(EngineError::Backend(format!(
                "{idx_k_norm}: norm must be f32"
            )));
        };
        let n_heads = q_cols / hd;
        let row_len = n_kv * hd;
        let ppb = bs / kpool;
        let pool = {
            let existing = self
                .qsa_pools
                .read()
                .expect("qsa pools")
                .get(layer_prefix)
                .cloned();
            match existing {
                Some(p)
                    if p.num_blocks == layer.num_blocks
                        && p.block_size == bs
                        && p.kpool == kpool
                        && p.idx_dim == idx_dim =>
                {
                    p
                }
                _ => {
                    let mut map = self.qsa_pools.write().expect("qsa pools");
                    let pool_stride_f32 = (idx_dim + 2).div_ceil(4);
                    let p = Arc::new(QsaPoolLayer {
                        num_blocks: layer.num_blocks,
                        block_size: bs,
                        kpool,
                        pools_per_block: ppb,
                        idx_dim,
                        pooled: DeviceBuffer::zeroed_exact_floats(
                            layer.num_blocks * ppb * pool_stride_f32,
                        )?,
                        stage: Mutex::new(QsaStageState::new(bs, idx_dim)?),
                    });
                    let replaced = map
                        .insert(layer_prefix.to_string(), Arc::clone(&p))
                        .is_some();
                    if replaced {
                        bump_pool_drain_epoch();
                    }
                    p
                }
            }
        };
        let n_seqs = ctx.seq_lens.len();
        let stage_slots: Vec<i32> = {
            let mut st = pool.stage.lock().expect("qsa stage");
            let mut v = Vec::with_capacity(n_seqs);
            for seq in 0..n_seqs {
                let sid = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                v.push(st.slot_for(sid)? as i32);
            }
            v
        };
        let slots: Vec<i32> = ctx.slot_mapping.to_vec();
        let cu: Vec<i32> = ctx.cu_seqlens_q.to_vec();
        let seq_lens: Vec<i32> = ctx.seq_lens.to_vec();
        let d_slots = self.host_input_i32(&slots)?;
        let d_cu = self.host_input_i32(&cu)?;
        let d_lens = self.host_input_i32(&seq_lens)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let d_pos = self.host_input_u32(positions)?;
        let d_stage_slots = self.host_input_i32(&stage_slots)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }

        let v_ptr = layer.ensure_v()?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        // 1) Write K and V into KV cache
        if layer.storage == KvStorage::StdInt8 {
            let row_bytes = layer.storage.row_bytes(row_len);
            check(
                unsafe {
                    ffi::lk_kv_write_i8(
                        kb.as_ptr(),
                        vb.as_ptr(),
                        layer.k.as_mut_ptr() as *mut c_void,
                        v_ptr as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n_tokens as i32,
                        row_len as i32,
                        row_bytes as i32,
                    )
                },
                "qsa kv_write_i8",
            )?;
        } else {
            check(
                unsafe {
                    ffi::lk_kv_write(
                        kb.as_ptr(),
                        vb.as_ptr(),
                        layer.k.as_mut_ptr(),
                        v_ptr,
                        d_slots.as_ptr() as *const i32,
                        n_tokens as i32,
                        row_len as i32,
                    )
                },
                "qsa kv_write",
            )?;
        }
        // 2) Update raw-key staging ring + completed paged pooled keys
        let rot_dim = rope_dim.min(idx_dim);
        {
            let st = pool.stage.lock().expect("qsa stage");
            if n_tokens == 1 && n_seqs == 1 {
                check(
                    unsafe {
                        ffi::lk_qsa_update_pools_decode(
                            krb.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_lens.as_ptr() as *const i32,
                            d_tables.as_ptr() as *const i32,
                            d_stage_slots.as_ptr() as *const i32,
                            knorm.as_ptr(),
                            st.raw_k.as_mut_ptr(),
                            st.raw_pos.as_mut_ptr() as *mut i32,
                            pool.pooled.as_mut_ptr() as *mut c_void,
                            bs as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_theta,
                            rot_dim as i32,
                            rms_norm_eps,
                        )
                    },
                    "qsa_update_pools_decode",
                )?;
            } else {
                check(
                    unsafe {
                        ffi::lk_qsa_update_pools_batch(
                            krb.as_ptr(),
                            d_pos.as_ptr() as *const i32,
                            d_cu.as_ptr() as *const i32,
                            d_lens.as_ptr() as *const i32,
                            d_tables.as_ptr() as *const i32,
                            d_stage_slots.as_ptr() as *const i32,
                            knorm.as_ptr(),
                            st.raw_k.as_mut_ptr(),
                            st.raw_pos.as_mut_ptr() as *mut i32,
                            pool.pooled.as_mut_ptr() as *mut c_void,
                            n_seqs as i32,
                            n_tokens as i32,
                            ctx.max_blocks_per_seq as i32,
                            bs as i32,
                            kpool as i32,
                            idx_dim as i32,
                            rope_theta,
                            rot_dim as i32,
                            rms_norm_eps,
                        )
                    },
                    "qsa_update_pools_batch",
                )?;
            }
        }
        // 3) Score visible pooled keys + exact radix top-k cell selection (chunked to cap scratch <= 8 MiB)
        let max_pools_cap = (pool.num_blocks * ppb).max(1);
        let max_sel = top_k + kpool - 1;
        let q_chunk_max = if n_tokens == 1 {
            1
        } else {
            ((4usize << 20) / (max_pools_cap * 4)).clamp(1, n_tokens)
        };
        let mut sc = self.qsa_scratch.lock().expect("qsa scratch");
        let score_ptr =
            QsaScratch::ensure_buf(&mut sc.scores, q_chunk_max * max_pools_cap)? as *mut u32;
        let sel_ptr = QsaScratch::ensure_buf(&mut sc.sel_slots, n_tokens * max_sel)? as *mut i32;
        let nsel_ptr = QsaScratch::ensure_buf(&mut sc.n_sel, n_tokens)? as *mut i32;
        let mut t_base = 0usize;
        while t_base < n_tokens {
            let q_chunk = (n_tokens - t_base).min(q_chunk_max);
            check(
                unsafe {
                    ffi::lk_qsa_select_cells(
                        qib.as_ptr(),
                        pool.pooled.as_ptr() as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        kpool as i32,
                        idx_heads as i32,
                        idx_dim as i32,
                        top_k as i32,
                        t_base as i32,
                        q_chunk as i32,
                        max_pools_cap as i32,
                        score_ptr,
                        max_pools_cap as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel as i32,
                    )
                },
                "qsa_select_cells",
            )?;
            t_base += q_chunk;
        }
        // 4) Attend over selected cells (or dense when n_sel[t] < 0)
        if layer.storage == KvStorage::StdInt8 {
            let row_bytes = layer.storage.row_bytes(row_len);
            let splits = if n_tokens <= 8 { 8 } else { 1 };
            let split_ptr = if splits > 1 {
                QsaScratch::ensure_buf(&mut sc.split_k, n_tokens * n_heads * splits * (hd + 2))?
            } else {
                std::ptr::null_mut()
            };
            check(
                unsafe {
                    ffi::lk_attention_hd_i8(
                        qb.as_ptr(),
                        layer.k.as_ptr() as *const c_void,
                        v_ptr as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        sel_ptr as *const i32,
                        nsel_ptr as *const i32,
                        max_sel as i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        row_bytes as i32,
                        n_tokens as i32,
                        split_ptr,
                        splits as i32,
                        out.as_mut_ptr(),
                    )
                },
                "qsa attention_hd_i8",
            )?;
        } else if tiled {
            check(
                unsafe {
                    ffi::lk_attention_hd_sel(
                        qb.as_ptr(),
                        layer.k.as_ptr(),
                        v_ptr as *const f32,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        sel_ptr as *const i32,
                        nsel_ptr as *const i32,
                        max_sel as i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                },
                "qsa attention_hd_sel",
            )?;
        } else {
            check(
                unsafe {
                    ffi::lk_attention_sel(
                        qb.as_ptr(),
                        layer.k.as_ptr(),
                        v_ptr as *const f32,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables.as_ptr() as *const i32,
                        sel_ptr as *const i32,
                        nsel_ptr as *const i32,
                        max_sel as i32,
                        ctx.max_blocks_per_seq as i32,
                        bs as i32,
                        n_heads as i32,
                        n_kv as i32,
                        hd as i32,
                        n_tokens as i32,
                        out.as_mut_ptr(),
                    )
                },
                "qsa attention_sel",
            )?;
        }
        drop(sc);
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    fn rmsnorm_plain(&self, input: &TensorHandle, eps: f32) -> Result<TensorHandle> {
        let (rows, cols) = input.try_dims2("rmsnorm_plain")?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let x = self.buf(input)?;
        let ones = self.ones_vector(cols)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe {
                ffi::lk_rmsnorm(
                    x.as_ptr(),
                    ones.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    eps,
                )
            },
            "rmsnorm_plain",
        )?;
        Ok(self.tensor(vec![rows, cols], out))
    }

    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (ra, ca) = a.try_dims2("concat a")?;
        let (rb, cb) = b.try_dims2("concat b")?;
        if ra != rb {
            return Err(EngineError::TensorShape(format!(
                "concat_cols: {ra} and {rb} rows"
            )));
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (xa, xb) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(ra * (ca + cb))?;
        check(
            unsafe {
                ffi::lk_concat_cols(
                    xa.as_ptr(),
                    xb.as_ptr(),
                    out.as_mut_ptr(),
                    ra as i32,
                    ca as i32,
                    cb as i32,
                )
            },
            "concat_cols",
        )?;
        Ok(self.tensor(vec![ra, ca + cb], out))
    }

    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle> {
        if data.len() != rows * cols {
            return Err(EngineError::TensorShape(format!(
                "host_tensor: {} values for {rows}x{cols}",
                data.len()
            )));
        }
        let buf = self.graph.host_input(bytemuck_bytes(&data), data.len())?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        Ok(self.tensor(vec![rows, cols], buf))
    }

    fn add_bias(&self, x: &TensorHandle, bias_prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(bias_prefix)?;
        let CudaWeight::F32 { data, cols, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{bias_prefix} (a bias must be f32)"
            )));
        };
        let (rows, xc) = x.try_dims2(bias_prefix)?;
        if xc != data.len {
            return Err(EngineError::WeightShape {
                prefix: bias_prefix.to_string(),
                expected: vec![xc],
                got: vec![data.len],
            });
        }
        let _ = cols;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(rows * xc)?;
        check(
            unsafe {
                ffi::lk_add_bias(
                    xb.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    xc as i32,
                )
            },
            "add_bias",
        )?;
        Ok(self.tensor(vec![rows, xc], out))
    }

    fn silu_mul_clamped(
        &self,
        gate: &TensorHandle,
        up: &TensorHandle,
        limit: f32,
    ) -> Result<TensorHandle> {
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (g, u) = (self.buf(gate)?, self.buf(up)?);
        if g.len != u.len {
            return Err(EngineError::TensorShape(
                "silu_mul_clamped: gate and up differ".into(),
            ));
        }
        let n = g.len;
        let out = DeviceBuffer::alloc(n)?;
        check(
            unsafe {
                ffi::lk_silu_mul_clamped(g.as_ptr(), u.as_ptr(), out.as_mut_ptr(), n as i32, limit)
            },
            "silu_mul_clamped",
        )?;
        let shape = gate.shape().to_vec();
        Ok(self.tensor(shape, out))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let (n_tokens, q_cols) = q.try_dims2("mla q")?;
        let row_len = k.try_dims2("mla k")?.1;
        let n_heads = q_cols / row_len;
        self.mla_attention_inner(
            Some(q),
            n_tokens,
            n_heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            true,
        )
    }

    fn rope_tail_yarn(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail_yarn")?;
        if cols != heads * head_dim || positions.len() != t {
            return Err(EngineError::TensorShape(format!(
                "rope_tail_yarn: shape [{t}, {cols}] vs {heads}x{head_dim} / {} pos",
                positions.len()
            )));
        }
        let xb = self.buf(x)?;
        let d_pos = self.host_input_u32(positions)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail_yarn(
                    xb.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    freq_base,
                    freq_scale,
                    ext_factor,
                    beta_fast,
                    beta_slow,
                    n_ctx_orig as i32,
                    i32::from(inverse),
                )
            },
            "rope_tail_yarn",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    fn dsv41_hc_mixes(
        &self,
        mixes: &TensorHandle,
        scale_prefix: &str,
        base_prefix: &str,
        hc: usize,
        eps: f32,
        sinkhorn_iters: usize,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let (t, mdim) = mixes.try_dims2("dsv41_hc_mixes")?;
        let expect = (2 + hc) * hc;
        if mdim != expect {
            return Err(EngineError::TensorShape(format!(
                "dsv41_hc_mixes: expected {expect}, got {mdim}"
            )));
        }
        let mb = self.buf(mixes)?;
        let sc_w = self.weight(scale_prefix)?;
        let CudaWeight::F32 { data: sc, .. } = &*sc_w else {
            return Err(EngineError::MissingWeight(format!("{scale_prefix} (f32)")));
        };
        let bs_w = self.weight(base_prefix)?;
        let CudaWeight::F32 { data: bs, .. } = &*bs_w else {
            return Err(EngineError::MissingWeight(format!("{base_prefix} (f32)")));
        };
        let pre = DeviceBuffer::alloc(t * hc)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        let comb = DeviceBuffer::alloc(t * hc * hc)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_mixes(
                    mb.as_ptr(),
                    sc.as_ptr(),
                    bs.as_ptr(),
                    pre.as_mut_ptr(),
                    post.as_mut_ptr(),
                    comb.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    eps,
                    sinkhorn_iters as i32,
                )
            },
            "dsv41_hc_mixes",
        )?;
        Ok((
            self.tensor(vec![t, hc], pre),
            self.tensor(vec![t, hc], post),
            self.tensor(vec![t, hc * hc], comb),
        ))
    }

    fn dsv41_hc_post(
        &self,
        x: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, d) = x.try_dims2("dsv41_hc_post x")?;
        let xb = self.buf(x)?;
        let rb = self.buf(residual)?;
        let pb = self.buf(post)?;
        let cb = self.buf(comb)?;
        let out = DeviceBuffer::alloc(t * hc * d)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_post(
                    xb.as_ptr(),
                    rb.as_ptr(),
                    pb.as_ptr(),
                    cb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                )
            },
            "dsv41_hc_post",
        )?;
        Ok(self.tensor(vec![t, hc * d], out))
    }

    fn dsv41_single_kv_attention(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&[Vec<i32>]>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let raw_layer = self
            .kv
            .read()
            .expect("kv")
            .get(raw_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no KV cache for {raw_layer_prefix}"
                ))
            })?;
        let comp_layer = match comp_prefix {
            Some(p) => Some(self.kv.read().expect("kv").get(p).cloned().ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no compressed KV cache for {p}"
                ))
            })?),
            None => None,
        };
        let (n_tokens, q_cols) = q.try_dims2("dsv41_attn q")?;
        let (_, head_dim) = k_raw.try_dims2("dsv41_attn k_raw")?;
        let n_heads = q_cols / head_dim;
        let qb = self.buf(q)?;
        let kb = self.buf(k_raw)?;
        let sinks_w = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks_w else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_slots = self.host_input_i32(ctx.slot_mapping)?;
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.host_input_i32(ctx.block_tables)?;

        let raw_fp16 = match raw_layer.storage {
            KvStorage::F16 => true,
            KvStorage::F32 => false,
            KvStorage::MlaInt8 { .. } | KvStorage::StdInt8 => {
                return Err(EngineError::Backend(format!(
                    "dsv41_attention does not support INT8 KV storage on {raw_layer_prefix}"
                )));
            }
        };
        if raw_fp16 {
            check(
                unsafe {
                    ffi::lk_kv_write_single_f16(
                        kb.as_ptr(),
                        raw_layer.k.as_mut_ptr() as *mut c_void,
                        d_slots.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write f16",
            )?;
        } else {
            check(
                unsafe {
                    ffi::lk_kv_write_single(
                        kb.as_ptr(),
                        raw_layer.k.as_mut_ptr(),
                        d_slots.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write",
            )?;
        }

        let (d_sel, d_nsel, max_sel) = match (comp_layer.as_ref(), comp_selected) {
            (Some(_), Some(lists)) if !lists.is_empty() => {
                let max_sel = lists.iter().map(Vec::len).max().unwrap_or(0);
                if max_sel > 0 {
                    let mut flat = vec![0i32; lists.len() * max_sel];
                    let mut counts = vec![0i32; lists.len()];
                    for (i, l) in lists.iter().enumerate() {
                        counts[i] = l.len() as i32;
                        flat[i * max_sel..i * max_sel + l.len()].copy_from_slice(l);
                    }
                    (
                        Some(self.host_input_i32(&flat)?),
                        Some(self.host_input_i32(&counts)?),
                        max_sel as i32,
                    )
                } else {
                    (None, None, 0)
                }
            }
            _ => (None, None, 0),
        };
        let (comp_ptr, comp_fp16, comp_stride) = match comp_layer.as_ref() {
            Some(cl) => {
                let is_f16 = match cl.storage {
                    KvStorage::F16 => true,
                    KvStorage::F32 => false,
                    KvStorage::MlaInt8 { .. } | KvStorage::StdInt8 => {
                        return Err(EngineError::Backend(
                            "dsv41_attention does not support INT8 compressed KV storage".into(),
                        ));
                    }
                };
                (
                    cl.k.as_ptr() as *const c_void,
                    i32::from(is_f16),
                    (cl.num_kv_heads * cl.head_dim) as i32,
                )
            }
            None => (std::ptr::null(), 0, 0),
        };
        let sel_ptr = d_sel
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);
        let nsel_ptr = d_nsel
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        check(
            unsafe {
                ffi::lk_dsv41_attention(
                    qb.as_ptr(),
                    raw_layer.k.as_ptr() as *const c_void,
                    i32::from(raw_fp16),
                    comp_ptr,
                    comp_fp16,
                    comp_stride,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    ctx.seq_lens.len() as i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    raw_layer.block_size as i32,
                    n_heads as i32,
                    head_dim as i32,
                    1.0 / (head_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    n_tokens as i32,
                    out.as_mut_ptr(),
                )
            },
            "dsv41_attention",
        )?;
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()> {
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("kv_write_rows: no KV cache for {layer_prefix}"))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "kv_write_rows: SWA ring KV not supported for {layer_prefix}"
            )));
        }
        let (n, cols) = rows.try_dims2("kv_write_rows")?;
        if cols != layer.head_dim * layer.num_kv_heads || n != slots.len() {
            return Err(EngineError::TensorShape(format!(
                "kv_write_rows: {n}x{cols} rows for {} slots of {}",
                slots.len(),
                layer.head_dim * layer.num_kv_heads
            )));
        }
        if layer.storage != KvStorage::F32 {
            return Err(EngineError::Backend(format!(
                "kv_write_rows: {layer_prefix} has {:?} storage, expected F32",
                layer.storage
            )));
        }
        let d_slots = self.host_input_i32(slots)?;
        if self.graph.mode() == graph::Mode::Replaying {
            return Ok(());
        }
        let rb = self.buf(rows)?;
        check(
            unsafe {
                ffi::lk_kv_write_single(
                    rb.as_ptr(),
                    layer.k.as_mut_ptr(),
                    d_slots.as_ptr() as *const i32,
                    n as i32,
                    cols as i32,
                )
            },
            "kv_write_rows",
        )
    }

    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle> {
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("kv_read_rows: no KV cache for {layer_prefix}"))
            })?;
        if layer.storage != KvStorage::F32 {
            return Err(EngineError::Backend(format!(
                "kv_read_rows: {layer_prefix} has {:?} storage, expected F32",
                layer.storage
            )));
        }
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "kv_read_rows: SWA ring KV not supported for {layer_prefix}"
            )));
        }
        let cols = layer.head_dim * layer.num_kv_heads;
        let d_slots = self.host_input_i32(slots)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let out = DeviceBuffer::alloc(slots.len() * cols)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    layer.k.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    slots.len() as i32,
                    cols as i32,
                )
            },
            "kv_read_rows",
        )?;
        Ok(self.tensor(vec![slots.len(), cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_block(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let generic = |s: &Self| {
            engine_core::mla_block_generic(
                s,
                q,
                k,
                layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                ctx,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
                sinks_prefix,
                window,
                selected,
            )
        };
        // the fused path needs the whole 3-D projections on the device
        let (wk, wv) = (self.weight(wk_b_prefix), self.weight(wv_b_prefix));
        let (Ok(wk), Ok(wv)) = (wk, wv) else {
            return generic(self);
        };
        let (t, q_cols) = (q.shape()[0], q.shape()[1]);
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        if heads == 0 || wk.cols() != nope || wv.cols() != kv_lora || wv.rows() != heads * value_mla
        {
            return generic(self);
        }
        // Direct Q8_0 MLA absorb & vproj: zero F32 dequant scratch and 4x less VRAM traffic!
        if let (
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wk_data,
                ..
            },
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wv_data,
                ..
            },
        ) = (&*wk, &*wv)
        {
            if nope.is_multiple_of(32) && kv_lora.is_multiple_of(32) {
                if self.graph.mode() == graph::Mode::Replaying {
                    // Refresh `mla_attention_inner`'s host_input sites without launching kernels.
                    let _ = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                    )?;
                    return self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("mla_block replay".into()));
                }
                let qb = self.buf(q)?;
                // Direct FP16 absorb into `g_mla_q_fp16` when TC FlashMLA-Prefill will run:
                // skips the 144-288 MiB FP32 `absorbed` buffer allocation AND `k_f32_to_fp16`!
                let can_direct_fp16 = t >= 9
                    && kv_lora == 512
                    && rope == 64
                    && heads.is_multiple_of(16)
                    && self
                        .kv
                        .read()
                        .expect("kv")
                        .get(layer_prefix)
                        .is_some_and(|l| matches!(l.storage, KvStorage::MlaInt8 { .. }))
                    && {
                        let max_kv_est = if let Some(lists) = selected.filter(|l| !l.is_empty()) {
                            lists.iter().map(Vec::len).max().unwrap_or(0) as i32
                        } else if let Some(p) = self
                            .pending_mla_sel
                            .lock()
                            .expect("pending_mla_sel")
                            .get(layer_prefix)
                            .filter(|p| p.sel.n_rows == t && p.sel.max_sel > 0)
                        {
                            p.sel.max_sel as i32
                        } else {
                            let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
                            if window > 0 && m > window as i32 {
                                m = window as i32;
                            }
                            m
                        };
                        max_kv_est >= 32
                    };
                let attn = if can_direct_fp16
                    && unsafe {
                        ffi::lk_mla_absorb_q8_to_fp16(
                            qb.as_ptr(),
                            wk_data.as_ptr() as *const u8,
                            t as i32,
                            heads as i32,
                            nope as i32,
                            kv_lora as i32,
                            rope as i32,
                        ) == 0
                    } {
                    self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                    )?
                } else {
                    let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
                    check(
                        unsafe {
                            ffi::lk_mla_absorb_q8(
                                qb.as_ptr(),
                                wk_data.as_ptr() as *const u8,
                                absorbed.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                nope as i32,
                                kv_lora as i32,
                                rope as i32,
                            )
                        },
                        "mla_absorb_q8",
                    )?;
                    let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
                    let attn = self.mla_attention_inner(
                        Some(&qt),
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                    )?;
                    drop(qt);
                    attn
                };
                let ab = self.buf(&attn)?;
                let out = DeviceBuffer::alloc(t * heads * value_mla)?;
                check(
                    unsafe {
                        ffi::lk_mla_vproj_q8(
                            ab.as_ptr(),
                            wv_data.as_ptr() as *const u8,
                            out.as_mut_ptr(),
                            t as i32,
                            heads as i32,
                            value_mla as i32,
                            kv_lora as i32,
                        )
                    },
                    "mla_vproj_q8",
                )?;
                return Ok(self.tensor(vec![t, heads * value_mla], out));
            }
        }
        if self.graph.mode() == graph::Mode::Replaying {
            let _ = self.mla_attention_inner(
                None,
                t,
                heads,
                k,
                layer_prefix,
                ctx,
                kv_lora,
                scale_dim,
                sinks_prefix,
                window,
                selected,
                false,
            )?;
            return self
                .replaying()
                .ok_or_else(|| EngineError::Backend("mla_block f32 replay".into()));
        }
        // packed projections are dequantized into a scratch once per call
        let mut keep = Vec::new();
        let f32 = |w: &Arc<CudaWeight>, keep: &mut Vec<DeviceBuffer>| -> Result<*const f32> {
            match &**w {
                CudaWeight::F32 { data, .. } => Ok(data.as_ptr()),
                CudaWeight::Packed {
                    dtype,
                    data,
                    rows,
                    cols,
                    ..
                } => {
                    let scratch = DeviceBuffer::alloc(rows * cols)?;
                    let r = match dtype {
                        QuantType::Nvfp4 => unsafe {
                            ffi::lk_dequant_nvfp4(
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        other if crate::gguf_dtype_id(*other) >= 0 => unsafe {
                            ffi::lk_cuda_dequant_rows(
                                crate::gguf_dtype_id(*dtype),
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        _ => {
                            return Err(EngineError::Backend(format!(
                            "mla_block: {dtype:?} projections are not dequantizable on the device"
                        )))
                        }
                    };
                    check(r, "mla_block dequant")?;
                    let p = scratch.as_ptr();
                    keep.push(scratch);
                    Ok(p)
                }
                _ => Err(EngineError::Backend(
                    "mla_block: unsupported projection storage".into(),
                )),
            }
        };
        let wkd = f32(&wk, &mut keep)?;
        let wvd = f32(&wv, &mut keep)?;
        let qb = self.buf(q)?;
        let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
        // one block per (head, token): fine for decode; prefill tiles 16
        // tokens per block so each weight row is read once per tile
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_absorb_tiled(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_absorb(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        };
        check(r, "mla_absorb")?;
        let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
        let attn = self.mla_attention_inner(
            Some(&qt),
            t,
            heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            false,
        )?;
        let ab = self.buf(&attn)?;
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_vproj_tiled(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_vproj(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        };
        check(r, "mla_vproj")?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }

    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (m, hidden) = input.try_dims2("moe_blob")?;
        let k = topk_ids.len() / m.max(1);
        if k == 0 || topk_weights.len() != topk_ids.len() {
            return Err(EngineError::InvalidArgument(
                "moe_blob: topk ids/weights do not match input".into(),
            ));
        }
        let n_expert = topk_ids
            .iter()
            .copied()
            .max()
            .map(|e| e as usize + 1)
            .unwrap_or(0);
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        for t in 0..m {
            for j in 0..k {
                by_expert[topk_ids[t * k + j] as usize].push((t, topk_weights[t * k + j]));
            }
        }
        let x = Arc::new(self.buf(input)?);
        let tier = self.expert_tier.lock().expect("tier").clone();
        if let Some(tier) = tier {
            if self.is_nvfp4_blob_layer(prefix) {
                return self.moe_blob_tier(&x, &by_expert, prefix, m, hidden, limit, &tier);
            }
            return self
                .moe_blob_tier_generic(&x, &by_expert, prefix, m, hidden, limit, &tier, profile);
        }
        if self.host_locked.load(std::sync::atomic::Ordering::Relaxed)
            && self.has_weight(&format!("{prefix}.0.blob"))
        {
            return self.moe_blob_zero_copy(&x, &by_expert, prefix, m, hidden, limit);
        }
        let out = DeviceBuffer::zeroed(m * hidden)?;
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let ep = format!("{prefix}.{e}");
            let n = members.len();
            let scales = self.weight(&format!("{ep}.scales"))?;
            let sc = read_expert_scales(&scales)?;
            let d_sc = DeviceBuffer::from_slice(&sc)?;
            let tidx: Vec<i32> = members.iter().map(|&(t, _)| t as i32).collect();
            let wts: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let d_w = DeviceBuffer::from_slice(&wts)?;
            let d_t = DeviceBuffer::from_slice_bytemuck(&tidx)?;
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            // the rows routed to this expert, gathered on the device
            let d_rows = self.host_input_u32(&rows)?;
            let xe = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_gather_rows(
                        x.as_ptr(),
                        d_rows.as_ptr() as *const i32,
                        xe.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob gather",
            )?;
            let wg_meta = self.weight(&format!("{ep}.gate"))?;
            let wu_meta = self.weight(&format!("{ep}.up"))?;
            let wd_meta = self.weight(&format!("{ep}.down"))?;
            let (g_dt, _) = weight_dtype_and_bytes(&wg_meta);
            let (u_dt, _) = weight_dtype_and_bytes(&wu_meta);
            let (d_dt, _) = weight_dtype_and_bytes(&wd_meta);
            if let (
                QuantType::StqPair1(gu_n),
                QuantType::StqPair1(up_n),
                QuantType::StqPair1(d_n),
            ) = (g_dt, u_dt, d_dt)
            {
                let blob = self.upload(&self.weight(&format!("{ep}.blob"))?)?;
                let bptr = match &*blob {
                    CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                    _ => unreachable!(),
                };
                let ff = wg_meta.rows();
                let db = self.eval_stq_pair1_expert_device(
                    &xe, n, hidden, ff, limit, bptr, gu_n, up_n, d_n,
                )?;
                let weighted = DeviceBuffer::alloc(n * hidden)?;
                check(
                    unsafe {
                        ffi::lk_mul_rows(
                            db.as_ptr(),
                            d_w.as_ptr(),
                            weighted.as_mut_ptr(),
                            n as i32,
                            hidden as i32,
                        )
                    },
                    "moe_blob stq weights",
                )?;
                check(
                    unsafe {
                        ffi::lk_scatter_add(
                            weighted.as_ptr(),
                            out.as_mut_ptr(),
                            d_t.as_ptr() as *const i32,
                            n as i32,
                            hidden as i32,
                        )
                    },
                    "moe_blob stq scatter",
                )?;
                continue;
            }
            if self.has_weight(&format!("{ep}.blob")) && g_dt == QuantType::Nvfp4 && n <= 16 {
                // one upload of [gate | up | down], one kernel per 4 rows
                let blob = self.upload(&self.weight(&format!("{ep}.blob"))?)?;
                let bptr = match &*blob {
                    CudaWeight::Packed { data, .. } => data.as_ptr() as *const u8,
                    _ => unreachable!(),
                };
                let ff = self.weight(&format!("{ep}.gate"))?.rows() as i32;
                for c in (0..n).step_by(4) {
                    let mc = (n - c).min(4);
                    check(
                        unsafe {
                            ffi::lk_expert_nvfp4(
                                xe.as_ptr().add(c * hidden),
                                bptr,
                                d_sc.as_ptr(),
                                (d_t.as_ptr() as *const i32).add(c),
                                d_w.as_ptr().add(c),
                                out.as_mut_ptr(),
                                mc as i32,
                                hidden as i32,
                                ff,
                                limit,
                            )
                        },
                        "moe_blob expert",
                    )?;
                }
                continue;
            }
            let (wg, wu, wd) = (
                self.upload(&self.weight(&format!("{ep}.gate"))?)?,
                self.upload(&self.weight(&format!("{ep}.up"))?)?,
                self.upload(&self.weight(&format!("{ep}.down"))?)?,
            );
            let ff = wg.rows();
            let xe = Arc::new(xe);
            let g = self.matmul(&xe, n, hidden, &wg, ff, profile)?;
            let u = self.matmul(&xe, n, hidden, &wu, ff, profile)?;
            let g = if sc[0] != 1.0 {
                self.scale(&g, sc[0])?
            } else {
                g
            };
            let u = if sc[1] != 1.0 {
                self.scale(&u, sc[1])?
            } else {
                u
            };
            let act = self.silu_mul_clamped(&g, &u, limit)?;
            let act = Arc::new(self.buf(&act)?);
            let d = self.matmul(&act, n, ff, &wd, hidden, profile)?;
            let d = if sc[2] != 1.0 {
                self.scale(&d, sc[2])?
            } else {
                d
            };
            let db = self.buf(&d)?;
            let weighted = DeviceBuffer::alloc(n * hidden)?;
            check(
                unsafe {
                    ffi::lk_mul_rows(
                        db.as_ptr(),
                        d_w.as_ptr(),
                        weighted.as_mut_ptr(),
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob weights",
            )?;
            check(
                unsafe {
                    ffi::lk_scatter_add(
                        weighted.as_ptr(),
                        out.as_mut_ptr(),
                        d_t.as_ptr() as *const i32,
                        n as i32,
                        hidden as i32,
                    )
                },
                "moe_blob scatter",
            )?;
        }
        Ok(self.tensor(vec![m, hidden], out))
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

    fn stack_rows(&self, tensors: &[&TensorHandle]) -> Result<TensorHandle> {
        if tensors.is_empty() {
            return Err(EngineError::InvalidArgument("stack_rows: empty".into()));
        }
        if tensors.len() == 1 {
            return Ok(tensors[0].clone());
        }
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let (_, cols) = tensors[0].try_dims2("stack_rows")?;
        let mut total_rows = 0usize;
        for t in tensors {
            let (r, c) = t.try_dims2("stack_rows")?;
            if c != cols {
                return Err(EngineError::InvalidArgument(format!(
                    "stack_rows: col mismatch {c} vs {cols}"
                )));
            }
            total_rows += r;
        }
        let out = DeviceBuffer::alloc(total_rows * cols)?;
        let mut off = 0usize;
        for t in tensors {
            let b = self.buf(t)?;
            let n = b.len;
            check(
                unsafe { ffi::lk_copy_f32(b.as_ptr(), out.as_mut_ptr().add(off), n) },
                "stack_rows copy",
            )?;
            off += n;
        }
        Ok(self.tensor(vec![total_rows, cols], out))
    }

    fn argmax_linear_device(
        &self,
        input: &TensorHandle,
        prefix: &str,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<TensorHandle>> {
        let (m, k) = input.try_dims2("argmax_linear_device")?;
        if !(1..=32).contains(&m)
            || !k.is_multiple_of(64)
            || k > 8192
            || std::env::var_os("LK_NO_SCREEN_HEAD").is_some()
        {
            return Ok(None);
        }
        let Ok(w) = self.weight(prefix) else {
            return Ok(None);
        };
        let CudaWeight::Packed {
            dtype: QuantType::Q8_0,
            rows,
            cols,
            data: w_q8,
        } = &*w
        else {
            return Ok(None);
        };
        if *cols != k || *rows < 32768 {
            return Ok(None);
        }
        let screen_opt = {
            let mut map = self.q8_screens.lock().expect("q8_screens");
            if let Some(Some(cached)) = map.get(prefix) {
                Some(Arc::clone(cached))
            } else if self.graph.mode() == graph::Mode::Capturing {
                None
            } else {
                let nb64 = k / 64;
                let codes_u32 = rows * nb64 * 4;
                let scales_f32 = (rows * nb64).div_ceil(2);
                let need_bytes = (codes_u32 + scales_f32) * 4;
                let mut free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                if free < need_bytes + (64 << 20) && self.graph.mode() == graph::Mode::Idle {
                    pool_drain_idle();
                    free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                }
                let built = if free >= need_bytes + (64 << 20) {
                    match (
                        DeviceBuffer::alloc_exact_bytes(codes_u32 * 4),
                        DeviceBuffer::alloc_exact_bytes(scales_f32 * 4),
                    ) {
                        (Ok(codes), Ok(scales)) => {
                            let rc = unsafe {
                                ffi::lk_build_q8_screen2(
                                    w_q8.as_ptr() as *const u8,
                                    codes.as_mut_ptr() as *mut u32,
                                    scales.as_mut_ptr() as *mut c_void,
                                    *rows as i32,
                                    k as i32,
                                )
                            };
                            if rc == 0 {
                                Some(Arc::new(Q8Screen2 {
                                    rows: *rows,
                                    cols: k,
                                    codes,
                                    scales,
                                }))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(ref sc) = built {
                    map.insert(prefix.to_string(), Some(Arc::clone(sc)));
                }
                built
            }
        };
        let Some(sc) = screen_opt else {
            return Ok(None);
        };
        if sc.rows != *rows || sc.cols != k {
            return Ok(None);
        }
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let xb = self.buf(input)?;
        let keys = DeviceBuffer::zeroed_u64(m)?;
        check(
            unsafe {
                ffi::lk_q8_screen2_argmax(
                    xb.as_ptr(),
                    w_q8.as_ptr() as *const u8,
                    sc.codes.as_ptr() as *const u32,
                    sc.scales.as_ptr() as *const c_void,
                    m as i32,
                    k as i32,
                    *rows as i32,
                    keys.as_mut_ptr() as *mut u64,
                )
            },
            "q8_screen2_argmax",
        )?;
        Ok(Some(self.tensor(vec![m, 2], keys)))
    }

    fn read_argmax_keys(&self, keys: &TensorHandle) -> Result<Vec<u32>> {
        let (m, _) = keys.try_dims2("read_argmax_keys")?;
        let kb = self.buf(keys)?;
        Ok(kb.to_vec_u64(m)?.iter().map(|k| !(*k as u32)).collect())
    }

    fn argmax_linear(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<u32>> {
        if let Some(keys) = self.argmax_linear_device(input, prefix, profile)? {
            return self.read_argmax_keys(&keys);
        }
        let logits = self.linear(input, prefix, profile)?;
        self.argmax(&logits)
    }

    fn dfly_conf_and_argmax(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, _) = corrected.try_dims2("dfly_conf_and_argmax")?;
        if m == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let Some(keys_handle) = self.argmax_linear_device(corrected, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog = self.linear(corrected, conf_proj_prefix, profile)?;
        let clog = self.add_bias(&clog, conf_bias_prefix)?;
        let clog_buf = self.buf(&clog)?;
        let keys_buf = self.buf(&keys_handle)?;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = m + m * 2;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog_buf.as_ptr() as *const c_void,
                    m * 4,
                )
            },
            "dfly conf d2h async",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m) as *mut c_void,
                    keys_buf.as_ptr() as *const c_void,
                    m * 8,
                )
            },
            "dfly keys d2h async",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly conf+argmax sync",
        )?;
        let mut probs = Vec::with_capacity(m);
        let mut ids = Vec::with_capacity(m);
        for i in 0..m {
            let v = f32::from_bits(host[i]);
            probs.push(1.0 / (1.0 + (-v).exp()));
            let lo = host[m + i * 2] as u64;
            let hi = host[m + i * 2 + 1] as u64;
            let key = lo | (hi << 32);
            ids.push(!(key as u32));
        }
        Ok(Some((probs, ids)))
    }

    fn dfly_graph_begin(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        enabled: bool,
    ) -> Result<TensorHandle> {
        let (h, _) = self.dfly_graph_begin_sparse(tag, n_tokens, target_hidden, &[], enabled)?;
        Ok(h)
    }

    fn dfly_graph_begin_sparse(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        target_selections_device: &[Vec<Option<(engine_core::SparseSelectionDevice, usize)>>],
        enabled: bool,
    ) -> Result<(
        TensorHandle,
        Option<Vec<Vec<Option<(engine_core::SparseSelectionDevice, usize)>>>>,
    )> {
        if !enabled
            || self.options.disable_graphs
            || std::env::var_os("LK_NO_DFLY_GRAPH").is_some()
            || self.graph.mode() != graph::Mode::Idle
        {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let (bsz, hidden) = target_hidden.try_dims2("dfly_graph_begin target_hidden")?;
        let need = bsz * hidden;
        if need == 0 {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let already_known = self.graph.has_key(graph::DFLY_GRAPH_OWNER, tag, n_tokens);
        if !already_known {
            // Single-entry eviction before VRAM check so stale graph scratch is reclaimed first.
            self.evict_dfly_graphs();
            let (mut free, mut _total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(self.options.device, &mut free, &mut _total);
            }
            const MIN_DFLY_GRAPH_FREE_BYTES: usize = 512 << 20;
            if free < MIN_DFLY_GRAPH_FREE_BYTES {
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                return Ok((target_hidden.clone(), None));
            }
        }
        let src = self.buf(target_hidden)?;
        let (slot_hidden, fixed_sparse) = {
            let mut slots = self.dfly_graph_inputs.lock().expect("dfly_graph_inputs");
            slots.retain(|&k, _| k == (tag, n_tokens));
            let entry = if let Some(s) = slots.get_mut(&(tag, n_tokens)) {
                if s.hidden_buf.len != need {
                    s.hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    s.sparse_layers.clear();
                    bump_pool_drain_epoch();
                }
                s
            } else {
                let hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                slots.insert(
                    (tag, n_tokens),
                    DflyGraphSlot {
                        hidden_buf,
                        sparse_layers: Vec::new(),
                    },
                );
                slots.get_mut(&(tag, n_tokens)).unwrap()
            };
            check(
                unsafe { ffi::lk_copy_f32(src.as_ptr(), entry.hidden_buf.as_mut_ptr(), need) },
                "dfly_graph_begin copy hidden",
            )?;
            let fixed = if target_selections_device.is_empty() {
                None
            } else {
                if entry.sparse_layers.len() != target_selections_device.len() {
                    entry
                        .sparse_layers
                        .resize_with(target_selections_device.len(), || None);
                }
                let mut out_layers = Vec::with_capacity(target_selections_device.len());
                for (li, layer) in target_selections_device.iter().enumerate() {
                    let all_some =
                        layer.len() >= bsz && layer.iter().take(bsz).all(Option::is_some);
                    if all_some {
                        let max_sel = layer[0].as_ref().unwrap().0.max_sel;
                        let need_new = entry.sparse_layers[li]
                            .as_ref()
                            .is_none_or(|c| c.n_rows != bsz || c.max_sel != max_sel);
                        if need_new {
                            let d_sel = DeviceBuffer::alloc_exact_bytes(bsz * max_sel * 4)?;
                            let d_nsel = DeviceBuffer::alloc_exact_bytes(bsz * 4)?;
                            entry.sparse_layers[li] = Some(Arc::new(CudaSparseSel {
                                d_sel,
                                d_nsel,
                                max_sel,
                                n_rows: bsz,
                            }));
                            bump_pool_drain_epoch();
                        }
                        let dst = entry.sparse_layers[li].as_ref().unwrap();
                        for (b, item) in layer.iter().take(bsz).enumerate() {
                            let (handle, row_idx) = item.as_ref().unwrap();
                            let src_sel =
                                handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                                    EngineError::Backend(
                                        "dfly_graph_begin_sparse: invalid SparseSelectionDevice"
                                            .into(),
                                    )
                                })?;
                            if *row_idx >= src_sel.n_rows || src_sel.max_sel != max_sel {
                                return Err(EngineError::Backend(format!(
                                    "dfly_graph_begin_sparse: sparse selection mismatch row {row_idx}/{} max_sel {}/{max_sel}",
                                    src_sel.n_rows, src_sel.max_sel
                                )));
                            }
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                        (src_sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                            as *const c_void,
                                        4,
                                    )
                                },
                                "dfly_graph_begin_sparse nsel d2d",
                            )?;
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_sel.as_mut_ptr() as *mut i32).add(b * max_sel)
                                            as *mut c_void,
                                        (src_sel.d_sel.as_ptr() as *const i32)
                                            .add(*row_idx * max_sel)
                                            as *const c_void,
                                        max_sel * 4,
                                    )
                                },
                                "dfly_graph_begin_sparse sel d2d",
                            )?;
                        }
                        let fixed_handle = engine_core::SparseSelectionDevice {
                            num_rows: bsz,
                            max_sel,
                            data: Arc::clone(dst) as Arc<dyn std::any::Any + Send + Sync>,
                        };
                        let rows = (0..bsz).map(|b| Some((fixed_handle.clone(), b))).collect();
                        out_layers.push(rows);
                    } else {
                        if entry.sparse_layers[li].is_some() {
                            entry.sparse_layers[li] = None;
                            bump_pool_drain_epoch();
                        }
                        out_layers.push(vec![None; bsz]);
                    }
                }
                Some(out_layers)
            };
            (Arc::clone(&entry.hidden_buf), fixed)
        };
        match self
            .graph
            .step_begin_tagged(graph::DFLY_GRAPH_OWNER, tag, n_tokens, false)
        {
            Ok(_) => {
                self.dfly_graph_cached
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.dfly_graph_active
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                Ok((
                    TensorHandle::new(vec![bsz, hidden], Arc::new(slot_hidden)),
                    fixed_sparse,
                ))
            }
            Err(_) => {
                self.graph.abort_to_idle();
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok((target_hidden.clone(), None))
            }
        }
    }

    fn dfly_graph_end(&self, ok: bool) -> Result<()> {
        if !self
            .dfly_graph_active
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(());
        }
        if ok {
            self.graph.step_end()
        } else {
            self.graph.abort_to_idle();
            Ok(())
        }
    }

    fn dfly_head_two_steps(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>)>> {
        if self.graph.mode() != graph::Mode::Idle || bsz == 0 || bsz > 32 || width < 3 {
            return Ok(None);
        }
        let emb_w = self.weight(embd_prefix)?;
        let (emb_dev_ptr, vocab_rows, hidden, _keep_mapped): (
            *const u8,
            usize,
            usize,
            Option<Arc<MappedHostSlice>>,
        ) = match &*emb_w {
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data,
            } => (data.as_ptr() as *const u8, *rows, *cols, None),
            CudaWeight::HostPacked {
                dtype: QuantType::Q8_0,
                ..
            } => {
                let Some(mapped) = self.try_map_host_q8_embd(embd_prefix) else {
                    return Ok(None);
                };
                (mapped.dev_ptr, mapped.rows, mapped.cols, Some(mapped))
            }
            _ => return Ok(None),
        };
        if !hidden.is_multiple_of(32) || vocab_rows == 0 {
            return Ok(None);
        }

        // Step 0: slot 1 + seed_emb -> hc -> conf0 + screened argmax keys0
        let rows0: Vec<u32> = (0..bsz).map(|b| (b * width + 1) as u32).collect();
        let slot0 = self.gather_rows(state, &rows0)?;
        let c0 = self.concat_cols(
            &self.rmsnorm(&slot0, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(seed_emb, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu0 = self.linears(&c0, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu0 = hc_gu0.pop().unwrap();
        let hg0 = hc_gu0.pop().unwrap();
        let hd0 = self.linear(&self.silu_mul(&hg0, &hu0)?, "dfly.hc.down", profile)?;
        let corr0 = self.add(&slot0, &hd0)?;
        let Some(keys0) = self.argmax_linear_device(&corr0, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog0 = self.linear(&corr0, "dfly.conf.proj", profile)?;
        let clog0 = self.add_bias(&clog0, "dfly.conf.bias")?;

        // Device-side Q8_0 embedding lookup from step-0 argmax keys -> prev_emb1
        let keys0_buf = self.buf(&keys0)?;
        let prev_emb1_buf = DeviceBuffer::alloc(bsz * hidden)?;
        check(
            unsafe {
                ffi::lk_embed_q8_from_argmax_keys(
                    emb_dev_ptr,
                    keys0_buf.as_ptr() as *const u64,
                    prev_emb1_buf.as_mut_ptr(),
                    bsz as i32,
                    hidden as i32,
                    vocab_rows as i32,
                )
            },
            "dfly embed_q8_from_argmax_keys",
        )?;
        let prev_emb1 = self.tensor(vec![bsz, hidden], prev_emb1_buf);

        // Step 1: slot 2 + prev_emb1 -> hc -> conf1 + screened argmax keys1
        let rows1: Vec<u32> = (0..bsz).map(|b| (b * width + 2) as u32).collect();
        let slot1 = self.gather_rows(state, &rows1)?;
        let c1 = self.concat_cols(
            &self.rmsnorm(&slot1, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(&prev_emb1, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu1 = self.linears(&c1, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu1 = hc_gu1.pop().unwrap();
        let hg1 = hc_gu1.pop().unwrap();
        let hd1 = self.linear(&self.silu_mul(&hg1, &hu1)?, "dfly.hc.down", profile)?;
        let corr1 = self.add(&slot1, &hd1)?;
        let Some(keys1) = self.argmax_linear_device(&corr1, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog1 = self.linear(&corr1, "dfly.conf.proj", profile)?;
        let clog1 = self.add_bias(&clog1, "dfly.conf.bias")?;

        // Single async D2H + 1 stream sync for both steps!
        let clog0_buf = self.buf(&clog0)?;
        let clog1_buf = self.buf(&clog1)?;
        let keys1_buf = self.buf(&keys1)?;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = bsz * 6;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog0_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 clog0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz) as *mut c_void,
                    clog1_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 clog1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz * 2) as *mut c_void,
                    keys0_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 keys0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(bsz * 4) as *mut c_void,
                    keys1_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 keys1 d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly2 two-step head sync",
        )?;
        let mut probs0 = Vec::with_capacity(bsz);
        let mut ids0 = Vec::with_capacity(bsz);
        let mut probs1 = Vec::with_capacity(bsz);
        let mut ids1 = Vec::with_capacity(bsz);
        for i in 0..bsz {
            let v0 = f32::from_bits(host[i]);
            probs0.push(1.0 / (1.0 + (-v0).exp()));
            let v1 = f32::from_bits(host[bsz + i]);
            probs1.push(1.0 / (1.0 + (-v1).exp()));
            let k0 = (host[bsz * 2 + i * 2] as u64) | ((host[bsz * 2 + i * 2 + 1] as u64) << 32);
            ids0.push(!(k0 as u32));
            let k1 = (host[bsz * 4 + i * 2] as u64) | ((host[bsz * 4 + i * 2 + 1] as u64) << 32);
            ids1.push(!(k1 as u32));
        }
        Ok(Some((probs0, ids0, probs1, ids1)))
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
        if rows == 0 {
            return Ok(Vec::new());
        }
        if std::env::var_os("LK_HOST_SAMPLE").is_some() {
            let flat = self.get_floats(logits)?;
            let mut rng = self.rng.lock().expect("rng");
            let mut out = Vec::with_capacity(rows);
            for (r, p) in params.iter().enumerate() {
                let row = &flat[r * cols..(r + 1) * cols];
                let tok = if let Some(s) = p.seed {
                    let mut row_rng = backend_cpu::SmallRng::new(s);
                    backend_cpu::sampling::sample(row, p, &mut row_rng)
                } else {
                    backend_cpu::sampling::sample(row, p, &mut rng)
                };
                out.push(tok);
            }
            return Ok(out);
        }
        // Pack per-row sampler parameters into one tiny async H2D buffer:
        // [seeds: rows*u64 (8-byte aligned) | temps: rows*f32 | top_ks: rows*i32 | top_ps: rows*f32]
        let mut seeds = Vec::with_capacity(rows);
        {
            let mut rng = self.rng.lock().expect("rng");
            for p in params {
                seeds.push(p.seed.unwrap_or_else(|| rng.next_u64()));
            }
        }
        let mut raw = Vec::with_capacity(rows * 20);
        for &s in &seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.temperature.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&(p.top_k as i32).to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.top_p.to_le_bytes());
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_out = DeviceBuffer::alloc(rows * 2)?;
        let b = self.buf(logits)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_temps = unsafe { base_u8.add(rows * 8) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(rows * 12) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(rows * 16) as *const f32 };
        let d_tokens = d_out.as_mut_ptr() as *mut u32;
        let d_fallback = unsafe { d_tokens.add(rows) };
        check(
            unsafe {
                ffi::lk_cuda_sample_rows(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_tokens,
                    d_fallback,
                )
            },
            "sample_rows",
        )?;
        let mut host_out = vec![0u32; rows * 2];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    host_out.as_mut_ptr() as *mut c_void,
                    d_out.as_ptr() as *const c_void,
                    rows * 8,
                )
            },
            "sample_rows d2h",
        )?;
        let mut tokens = host_out[..rows].to_vec();
        let fallbacks = &host_out[rows..];
        // Rare exact host fallback ONLY for rows with ultra-flat nucleus (>2048 tokens)
        if fallbacks.iter().any(|&f| f != 0) {
            let mut row_buf = vec![0f32; cols];
            for r in 0..rows {
                if fallbacks[r] != 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2h_stream(
                                row_buf.as_mut_ptr() as *mut c_void,
                                b.as_ptr().add(r * cols) as *const c_void,
                                cols * 4,
                            )
                        },
                        "sample_rows fallback row d2h",
                    )?;
                    let mut rng = backend_cpu::SmallRng::new(seeds[r]);
                    tokens[r] = backend_cpu::sampling::sample(&row_buf, &params[r], &mut rng);
                }
            }
        }
        Ok(tokens)
    }

    fn hy4_indexer_pool(
        &self,
        cache_prefix: &str,
        pool_slots: &[i32],
        ape_prefix: &str,
        n_pool: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        if n_pool == 0 || kpool > 8 || idx_dim > 1024 {
            return Ok(None);
        }
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(cache_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("hy4_indexer_pool: no KV cache for {cache_prefix}"))
            })?;
        if layer.storage != KvStorage::F32 {
            return Ok(None);
        }
        let ape_ids: Vec<u32> = (0..kpool as u32).collect();
        let ape = self.embedding(&ape_ids, ape_prefix)?;
        let d_slots = self.host_input_i32(pool_slots)?;
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let ape_b = self.buf(&ape)?;
        let out = DeviceBuffer::alloc(n_pool * idx_dim)?;
        check(
            unsafe {
                ffi::lk_hy4_indexer_pool(
                    layer.k.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    ape_b.as_ptr(),
                    n_pool as i32,
                    kpool as i32,
                    idx_dim as i32,
                    out.as_mut_ptr(),
                )
            },
            "hy4_indexer_pool",
        )?;
        Ok(Some(self.tensor(vec![n_pool, idx_dim], out)))
    }

    fn hy4_indexer_topk(
        &self,
        iq: &TensorHandle,
        w: &TensorHandle,
        pooled: &TensorHandle,
        tok_seq: &[i32],
        tok_visible: &[i32],
        seq_pool_off: &[i32],
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let n_tokens = tok_seq.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let max_vis = tok_visible.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_pooled = self.buf(pooled)?;
        let d_tseq = self.host_input_i32(tok_seq)?;
        let d_tvis = self.host_input_i32(tok_visible)?;
        let d_soff = self.host_input_i32(seq_pool_off)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools_ptr = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts_ptr = unsafe { d_out_pools_ptr.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_indexer_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    d_pooled.as_ptr(),
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_soff.as_ptr() as *const i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools_ptr,
                    d_out_counts_ptr,
                )
            },
            "hy4_indexer_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_indexer_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    fn dfly_build_block(
        &self,
        slot0: &TensorHandle,
        mask_emb: &TensorHandle,
        width: usize,
    ) -> Result<TensorHandle> {
        let (bsz, hidden) = slot0.try_dims2("dfly slot0")?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let s0 = self.buf(slot0)?;
        let mk = self.buf(mask_emb)?;
        let out = DeviceBuffer::alloc(bsz * width * hidden)?;
        check(
            unsafe {
                ffi::lk_dfly_build_block(
                    s0.as_ptr(),
                    mk.as_ptr(),
                    out.as_mut_ptr(),
                    bsz as i32,
                    width as i32,
                    hidden as i32,
                )
            },
            "dfly_build_block",
        )?;
        Ok(self.tensor(vec![bsz * width, hidden], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        self.dfly_mla_block_device(
            q,
            k_block,
            target_layer_prefix,
            wk_b_prefix,
            wv_b_prefix,
            sinks_prefix,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            selected,
            None,
            bsz,
            width,
            kv_lora,
            key_mla,
            nope,
            value_mla,
            scale_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block_device(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        selected_device: Option<&[Option<(SparseSelectionDevice, usize)>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        let t = bsz * width;
        let q_cols = q.shape()[1];
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        let (wk, wv) = (self.weight(wk_b_prefix)?, self.weight(wv_b_prefix)?);
        let fast_ok = kv_lora == 512
            && rope == 64
            && heads > 0
            && heads.is_multiple_of(16)
            && nope.is_multiple_of(32)
            && matches!(
                (&*wk, &*wv),
                (
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    },
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    }
                )
            );
        if !fast_ok {
            return engine_core::dfly_mla_block_generic(
                self,
                q,
                k_block,
                target_layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                sinks_prefix,
                prefix_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                selected,
                bsz,
                width,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
            );
        }
        let CudaWeight::Packed { data: wk_data, .. } = &*wk else {
            unreachable!()
        };
        let CudaWeight::Packed { data: wv_data, .. } = &*wv else {
            unreachable!()
        };
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(target_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dfly_mla_block: no KV cache for {target_layer_prefix}"
                ))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "dfly_mla_block: SWA ring KV not supported for {target_layer_prefix}"
            )));
        }
        if matches!(layer.storage, KvStorage::StdInt8) {
            return Err(EngineError::Backend(format!(
                "dfly_mla_block: StdInt8 KV storage invalid for MLA layer {target_layer_prefix}"
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_pref = self.host_input_i32(prefix_lens)?;
        let dummy_tab = [0i32];
        let tab_slice = if block_tables.is_empty() {
            &dummy_tab[..]
        } else {
            block_tables
        };
        let d_tables = self.host_input_i32(tab_slice)?;
        let has_sel_host = selected
            .map(|l| l.iter().any(|x| !x.is_empty()))
            .unwrap_or(false);
        if !has_sel_host {
            if let Some(t) = self.replaying() {
                return Ok(t);
            }
        }
        let qb = self.buf(q)?;
        let kb = self.buf(k_block)?;
        // 1. Absorb q_nope via direct Q8_0 kernel -> [t, heads * 576]
        let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
        check(
            unsafe {
                ffi::lk_mla_absorb_q8(
                    qb.as_ptr(),
                    wk_data.as_ptr() as *const u8,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            },
            "dfly mla_absorb_q8",
        )?;
        // 2. Read-only target KV + causal scratch block KV attention -> [t, heads * 512]
        let mut _keep_sel_bufs: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let (sel_ptr, nsel_ptr, max_sel) = if let Some(devs) =
            selected_device.filter(|d| d.iter().take(bsz).any(Option::is_some))
        {
            if bsz == 1 {
                let (handle, row_idx) = devs[0].as_ref().unwrap();
                let row_idx = *row_idx;
                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                    EngineError::Backend("dfly_mla_block: invalid SparseSelectionDevice".into())
                })?;
                if row_idx >= sel.n_rows {
                    return Err(EngineError::Backend(format!(
                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                        sel.n_rows
                    )));
                }
                let sp = unsafe { (sel.d_sel.as_ptr() as *const i32).add(row_idx * sel.max_sel) };
                let np = unsafe { (sel.d_nsel.as_ptr() as *const i32).add(row_idx) };
                (sp, np, sel.max_sel as i32)
            } else {
                let contiguous_same = devs.len() >= bsz
                    && devs[0].as_ref().is_some_and(|(h0, r0)| {
                        *r0 == 0
                            && h0.data.downcast_ref::<CudaSparseSel>().is_some_and(|s0| {
                                s0.n_rows >= bsz
                                    && devs.iter().take(bsz).enumerate().all(|(b, item)| {
                                        item.as_ref().is_some_and(|(hb, rb)| {
                                            *rb == b
                                                && hb
                                                    .data
                                                    .downcast_ref::<CudaSparseSel>()
                                                    .is_some_and(|sb| std::ptr::eq(s0, sb))
                                        })
                                    })
                            })
                    });
                if contiguous_same {
                    let (handle, _) = devs[0].as_ref().unwrap();
                    let sel = handle.data.downcast_ref::<CudaSparseSel>().unwrap();
                    (
                        sel.d_sel.as_ptr() as *const i32,
                        sel.d_nsel.as_ptr() as *const i32,
                        sel.max_sel as i32,
                    )
                } else {
                    let max_sel_u = devs
                        .iter()
                        .take(bsz)
                        .flatten()
                        .map(|(h, _)| h.max_sel)
                        .max()
                        .unwrap_or(0);
                    if max_sel_u > 0 {
                        let d_sel = DeviceBuffer::alloc(bsz * max_sel_u)?;
                        let d_nsel = DeviceBuffer::zeroed(bsz)?;
                        for (b, item) in devs.iter().take(bsz).enumerate() {
                            if let Some((handle, row_idx)) = item {
                                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(
                                    || {
                                        EngineError::Backend(
                                            "dfly_mla_block: invalid SparseSelectionDevice".into(),
                                        )
                                    },
                                )?;
                                if *row_idx >= sel.n_rows {
                                    return Err(EngineError::Backend(format!(
                                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                                        sel.n_rows
                                    )));
                                }
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                            (sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                                as *const c_void,
                                            4,
                                        )
                                    },
                                    "dfly_mla_block nsel d2d",
                                )?;
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_sel.as_mut_ptr() as *mut i32).add(b * max_sel_u)
                                                as *mut c_void,
                                            (sel.d_sel.as_ptr() as *const i32)
                                                .add(*row_idx * sel.max_sel)
                                                as *const c_void,
                                            sel.max_sel * 4,
                                        )
                                    },
                                    "dfly_mla_block sel d2d",
                                )?;
                            }
                        }
                        let sp = d_sel.as_ptr() as *const i32;
                        let np = d_nsel.as_ptr() as *const i32;
                        _keep_sel_bufs = Some((d_sel, d_nsel));
                        (sp, np, max_sel_u as i32)
                    } else {
                        (std::ptr::null(), std::ptr::null(), 0)
                    }
                }
            }
        } else if let Some(lists) = selected.filter(|l| l.iter().any(|x| !x.is_empty())) {
            let max_sel_u = lists.iter().map(Vec::len).max().unwrap_or(0);
            let mut flat = vec![0i32; bsz * max_sel_u];
            let mut counts = vec![0i32; bsz];
            for (i, l) in lists.iter().enumerate().take(bsz) {
                counts[i] = l.len() as i32;
                if !l.is_empty() {
                    flat[i * max_sel_u..i * max_sel_u + l.len()].copy_from_slice(l);
                }
            }
            let d_sel = self.host_input_i32(&flat)?;
            let d_nsel = self.host_input_i32(&counts)?;
            let sp = d_sel.as_ptr() as *const i32;
            let np = d_nsel.as_ptr() as *const i32;
            _keep_sel_bufs = Some((d_sel, d_nsel));
            (sp, np, max_sel_u as i32)
        } else {
            (std::ptr::null(), std::ptr::null(), 0)
        };
        let max_kv = if max_sel > 0 {
            max_sel + width as i32
        } else {
            prefix_lens.iter().copied().max().unwrap_or(0) + width as i32
        };
        let attn = DeviceBuffer::alloc(t * heads * kv_lora)?;
        check(
            unsafe {
                ffi::lk_dfly_mla_attention(
                    absorbed.as_ptr(),
                    layer.k.as_ptr() as *const c_void,
                    layer.storage.mla_mode_id(),
                    kb.as_ptr(),
                    sinks.as_ptr(),
                    d_pref.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    max_kv,
                    bsz as i32,
                    width as i32,
                    heads as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    attn.as_mut_ptr(),
                )
            },
            "dfly_mla_attention",
        )?;
        // 3. Project latent attention output to value space via direct Q8_0 vproj -> [t, heads * 256]
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        check(
            unsafe {
                ffi::lk_mla_vproj_q8(
                    attn.as_ptr(),
                    wv_data.as_ptr() as *const u8,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            },
            "dfly mla_vproj_q8",
        )?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_kv_norm_rope(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        positions: &[u32],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = kv_pe.try_dims2("hy4_kv_norm_rope")?;
        if cols != kv_lora + rope_dim || positions.len() != t || !rope_dim.is_multiple_of(2) {
            let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
            let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
            let k_pe = self.rope(&k_pe, positions, theta, RopeType::Norm, rope_dim, rope_dim)?;
            return self.concat_cols(&c_kv, &k_pe);
        }
        let norm_w = self.weight(norm_prefix)?;
        let CudaWeight::F32 { data: nw, .. } = &*norm_w else {
            return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
        };
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_pos = self.host_input_i32(&pos_i32)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let src = self.buf(kv_pe)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_kv_norm_rope(
                    src.as_ptr(),
                    nw.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    t as i32,
                    kv_lora as i32,
                    rope_dim as i32,
                    theta,
                    eps,
                    out.as_mut_ptr(),
                )
            },
            "hy4_kv_norm_rope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_update_pools(
        &self,
        layer_prefix: &str,
        vg: &TensorHandle,
        _positions: &[u32],
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        if kpool == 0 || kpool > 8 || idx_dim == 0 || idx_dim > 512 || !idx_dim.is_multiple_of(2) {
            return Ok(false);
        }
        let main_kv = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "hy4_indexer_update_pools: no KV cache for {layer_prefix}"
                ))
            })?;
        let bs = main_kv.block_size;
        let num_blocks = main_kv.num_blocks;
        if !bs.is_multiple_of(kpool) {
            return Ok(false);
        }
        let pools_per_block = bs / kpool;
        let idx_layer = {
            let existing = self
                .hy4_idx_pools
                .read()
                .expect("hy4 idx")
                .get(layer_prefix)
                .cloned();
            if let Some(l) = existing.filter(|l| {
                l.num_blocks == num_blocks
                    && l.block_size == bs
                    && l.kpool == kpool
                    && l.idx_dim == idx_dim
            }) {
                l
            } else {
                let mut map = self.hy4_idx_pools.write().expect("hy4 idx");
                let entry = map
                    .get(layer_prefix)
                    .filter(|l| {
                        l.num_blocks == num_blocks
                            && l.block_size == bs
                            && l.kpool == kpool
                            && l.idx_dim == idx_dim
                    })
                    .cloned();
                if let Some(l) = entry {
                    l
                } else {
                    let pool_floats = (num_blocks * pools_per_block * idx_dim).div_ceil(2);
                    let pool_f16 = DeviceBuffer::zeroed(pool_floats)?;
                    let l = Arc::new(Hy4IdxPoolLayer {
                        num_blocks,
                        block_size: bs,
                        kpool,
                        pools_per_block,
                        idx_dim,
                        pool_f16,
                        stage: Mutex::new(IdxStageState::new(2 * idx_dim)?),
                    });
                    let replaced = map
                        .insert(layer_prefix.to_string(), Arc::clone(&l))
                        .is_some();
                    if replaced {
                        bump_pool_drain_epoch();
                    }
                    l
                }
            }
        };

        let vg_buf = self.buf(vg)?;
        let mut stage = idx_layer.stage.lock().expect("idx stage");
        let mut mem_srcs: Vec<i32> = Vec::new();
        let mut dst_pool_slots: Vec<i32> = Vec::new();
        let mut pool_pos: Vec<i32> = Vec::new();
        let mut copy_src_rows: Vec<i32> = Vec::new();
        let mut copy_dst_rows: Vec<i32> = Vec::new();

        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            if n_new == 0 {
                continue;
            }
            let kv_len = ctx.seq_lens[seq] as usize;
            let batch_start = kv_len - n_new;
            let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
            let sslot = stage.slot_for(seq_id)?;
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];

            // Any completed group g whose final member (g*kpool + kpool - 1) landed in this batch
            let g_first = batch_start / kpool;
            let g_end = kv_len / kpool;
            for g in g_first..g_end {
                let g_base = g * kpool;
                let g_last = g_base + kpool - 1;
                if g_last < batch_start || g_last >= kv_len {
                    continue;
                }
                for m in 0..kpool {
                    let p = g_base + m;
                    if p >= batch_start {
                        mem_srcs.push((qs + (p - batch_start)) as i32);
                    } else {
                        let st_row = sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS);
                        mem_srcs.push(-(1 + st_row as i32));
                    }
                }
                let blk = table[g / pools_per_block];
                dst_pool_slots.push(blk * pools_per_block as i32 + (g % pools_per_block) as i32);
                pool_pos.push(g_base as i32);
            }

            // Stage the trailing min(n_new, IDX_STAGE_ROWS) rows into mod-16 staging
            // AFTER pooling so speculative verify rollback never clobbers committed prefix rows.
            let keep_tail = n_new.min(IDX_STAGE_ROWS);
            let tail_start = n_new - keep_tail;
            for j in tail_start..n_new {
                let p = batch_start + j;
                copy_src_rows.push((qs + j) as i32);
                copy_dst_rows.push((sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS)) as i32);
            }
        }

        if !dst_pool_slots.is_empty() {
            let ape_w = self.weight(ape_prefix)?;
            let _ape_fallback_handle: Option<TensorHandle>;
            let ape_ptr: *const f32 = match &*ape_w {
                CudaWeight::F32 {
                    data, rows, cols, ..
                } if *rows >= kpool && *cols == idx_dim => data.as_ptr(),
                _ => {
                    let ape_ids: Vec<u32> = (0..kpool as u32).collect();
                    let ape = self.embedding(&ape_ids, ape_prefix)?;
                    let ptr = self.buf(&ape)?.as_ptr();
                    _ape_fallback_handle = Some(ape);
                    ptr
                }
            };
            let norm_w = self.weight(norm_prefix)?;
            let CudaWeight::F32 { data: norm_b, .. } = &*norm_w else {
                return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
            };
            let d_mems = self.host_input_i32(&mem_srcs)?;
            let d_dsts = self.host_input_i32(&dst_pool_slots)?;
            let d_ppos = self.host_input_i32(&pool_pos)?;
            check(
                unsafe {
                    ffi::lk_hy4_idx_pool_fuse_f16(
                        vg_buf.as_ptr(),
                        stage.buf.as_ptr(),
                        d_mems.as_ptr() as *const i32,
                        d_dsts.as_ptr() as *const i32,
                        d_ppos.as_ptr() as *const i32,
                        ape_ptr,
                        norm_b.as_ptr(),
                        dst_pool_slots.len() as i32,
                        kpool as i32,
                        idx_dim as i32,
                        rope_dim as i32,
                        rope_theta,
                        eps,
                        idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                    )
                },
                "hy4_idx_pool_fuse_f16",
            )?;
        }

        if !copy_src_rows.is_empty() {
            let d_src = self.host_input_i32(&copy_src_rows)?;
            let d_dst = self.host_input_i32(&copy_dst_rows)?;
            check(
                unsafe {
                    ffi::lk_hy4_idx_stage_copy(
                        vg_buf.as_ptr(),
                        stage.buf.as_mut_ptr(),
                        d_src.as_ptr() as *const i32,
                        d_dst.as_ptr() as *const i32,
                        copy_src_rows.len() as i32,
                        (2 * idx_dim) as i32,
                    )
                },
                "hy4_idx_stage_copy",
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_topk(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let mut tok_seq = vec![0i32; n_tokens];
        let mut tok_vis = vec![0i32; n_tokens];
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                tok_seq[t] = seq as i32;
                tok_vis[t] = (rank / kpool).min(total_pools) as i32;
            }
        }
        let max_vis = tok_vis.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_tseq = self.host_input_i32(&tok_seq)?;
        let d_tvis = self.host_input_i32(&tok_vis)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_idx_paged_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            false,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            let exported = export_rows
                .map(|r| vec![Vec::new(); r.len()])
                .unwrap_or_default();
            return Ok(Some(exported));
        };
        let n_tokens = sel.n_rows;
        // Copy back ONLY the few rows needed for DFly2 reuse (0 bytes D2H during prefill!).
        let exported = if let Some(rows) = export_rows {
            if rows.is_empty() {
                Vec::new()
            } else {
                flush_pending_cpu_moe();
                let mut h_nsel = vec![0i32; n_tokens];
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            h_nsel.as_mut_ptr() as *mut c_void,
                            sel.d_nsel.as_ptr() as *const c_void,
                            n_tokens * 4,
                        )
                    },
                    "hy4_idx_expand nsel d2h",
                )?;
                let mut out = Vec::with_capacity(rows.len());
                for &r in rows {
                    let ri = r as usize;
                    if ri >= n_tokens {
                        out.push(Vec::new());
                        continue;
                    }
                    let cnt = (h_nsel[ri].max(0) as usize).min(sel.max_sel);
                    let mut cells = vec![0i32; cnt];
                    if cnt > 0 {
                        check(
                            unsafe {
                                ffi::lk_cuda_memcpy_d2h_stream(
                                    cells.as_mut_ptr() as *mut c_void,
                                    (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel)
                                        as *const c_void,
                                    cnt * 4,
                                )
                            },
                            "hy4_idx_expand row d2h",
                        )?;
                    }
                    out.push(cells);
                }
                out
            }
        } else {
            Vec::new()
        };
        Ok(Some(exported))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device_handle(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Option<SparseSelectionDevice>>> {
        let want_export = export_rows.is_some_and(|r| !r.is_empty());
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            want_export,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            return Ok(Some(None));
        };
        let Some(rows) = export_rows else {
            return Ok(Some(None));
        };
        if rows.is_empty() {
            return Ok(Some(None));
        }
        let n_tokens = sel.n_rows;
        let is_identity =
            rows.len() == n_tokens && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        if is_identity {
            // Common verify/decode path: share the already-computed GPU buffer with ZERO copy
            // and ZERO host sync!
            let handle = SparseSelectionDevice {
                num_rows: sel.n_rows,
                max_sel: sel.max_sel,
                data: sel,
            };
            return Ok(Some(Some(handle)));
        }
        // Prefill / subset export: compact only the requested rows on GPU via async D2D
        // (avoids retaining a 1024-row prefill table across steps, still ZERO host sync!).
        let n_exp = rows.len();
        let d_sel = DeviceBuffer::alloc_sparse_sel(n_exp * sel.max_sel)?;
        let d_nsel = DeviceBuffer::alloc_sparse_sel(n_exp)?;
        check(
            unsafe { ffi::lk_cuda_memset_async(d_nsel.as_mut_ptr() as *mut c_void, 0, n_exp * 4) },
            "hy4_idx_export memset nsel",
        )?;
        for (dst_i, &r) in rows.iter().enumerate() {
            let ri = r as usize;
            if ri >= n_tokens {
                continue;
            }
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_nsel.as_mut_ptr() as *mut i32).add(dst_i) as *mut c_void,
                        (sel.d_nsel.as_ptr() as *const i32).add(ri) as *const c_void,
                        4,
                    )
                },
                "hy4_idx_export nsel d2d",
            )?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_sel.as_mut_ptr() as *mut i32).add(dst_i * sel.max_sel) as *mut c_void,
                        (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel) as *const c_void,
                        sel.max_sel * 4,
                    )
                },
                "hy4_idx_export sel d2d",
            )?;
        }
        let compact = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel: sel.max_sel,
            n_rows: n_exp,
        });
        Ok(Some(Some(SparseSelectionDevice {
            num_rows: n_exp,
            max_sel: sel.max_sel,
            data: compact,
        })))
    }

    fn set_kv_cache_dtype(&self, dtype: engine_core::KvDtype) -> Result<()> {
        *self.kv_dtype.write().expect("kv_dtype") = dtype;
        Ok(())
    }

    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let storage = self.select_kv_storage(layer_prefix, num_kv_heads, head_dim);
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.ring.is_none()
                && l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
                && l.storage == storage
            {
                return Ok(());
            }
        }
        let row_floats = storage.row_floats(num_kv_heads * head_dim);
        let alloc_floats = num_blocks * block_size * row_floats;
        let k = DeviceBuffer::zeroed_exact_floats(alloc_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size,
                    num_blocks,
                    num_kv_heads,
                    head_dim,
                    storage,
                    k,
                    ring: None,
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        // Drop any stale incremental indexer pool cache if geometry changed.
        self.hy4_idx_pools
            .write()
            .expect("hy4 idx")
            .remove(layer_prefix);
        self.qsa_pools
            .write()
            .expect("qsa pools")
            .remove(layer_prefix);
        Ok(())
    }

    fn allocate_kv_cache_window(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: usize,
        ring_cap: usize,
    ) -> Result<()> {
        if std::env::var_os("LK_NO_SWA_RING").is_some() {
            return self.allocate_kv_cache(
                layer_prefix,
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            );
        }
        let storage = self.select_kv_storage(layer_prefix, num_kv_heads, head_dim);
        let row_floats = storage.row_floats(num_kv_heads * head_dim);
        let rcap = ring_cap.max(window + 64);
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if let Some(ring) = &l.ring {
                let rg = ring.lock().expect("swa ring");
                if rg.window == window
                    && rg.ring_cap == rcap
                    && l.num_kv_heads == num_kv_heads
                    && l.head_dim == head_dim
                    && l.storage == storage
                {
                    return Ok(());
                }
            }
        }
        // Dummy 1-float stub for `k`; actual storage lives in `ring` (~1.6 MiB/seq vs 400 MiB!).
        let k = DeviceBuffer::zeroed(1)?;
        let ring = SwaRingState::new(window, rcap, row_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size,
                    num_blocks,
                    num_kv_heads,
                    head_dim,
                    storage,
                    k,
                    ring: Some(Mutex::new(ring)),
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        // Any existing SWA snapshots may no longer match the reallocated geometry.
        self.swa_snapshots.lock().expect("swa_snapshots").clear();
        Ok(())
    }

    fn allocate_hy4_indexer_pool(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<()> {
        let key = layer_prefix
            .strip_suffix(".indexer")
            .unwrap_or(layer_prefix);
        if kpool == 0 || !block_size.is_multiple_of(kpool) {
            return self.allocate_kv_cache(layer_prefix, num_blocks, block_size, 1, 2 * idx_dim);
        }
        let pools_per_block = block_size / kpool;
        let mut map = self.hy4_idx_pools.write().expect("hy4 idx");
        if let Some(l) = map.get(key) {
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.kpool == kpool
                && l.idx_dim == idx_dim
            {
                return Ok(());
            }
        }
        let pool_floats = (num_blocks * pools_per_block * idx_dim).div_ceil(2);
        let pool_f16 = DeviceBuffer::zeroed_exact_floats(pool_floats)?;
        let replaced = map
            .insert(
                key.to_string(),
                Arc::new(Hy4IdxPoolLayer {
                    num_blocks,
                    block_size,
                    kpool,
                    pools_per_block,
                    idx_dim,
                    pool_f16,
                    stage: Mutex::new(IdxStageState::new(2 * idx_dim)?),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        Ok(())
    }

    fn has_swa_ring(&self) -> bool {
        self.kv
            .read()
            .expect("kv")
            .values()
            .any(|l| l.ring.is_some())
    }

    fn save_swa_snapshot(
        &self,
        request_id: u64,
        prefix_key: u128,
        prefix_tokens: usize,
    ) -> Result<()> {
        if prefix_tokens == 0 {
            return Ok(());
        }
        let swa_layers: Vec<(String, Arc<CudaKvLayer>)> = {
            let kv = self.kv.read().expect("kv");
            kv.iter()
                .filter(|(_, l)| l.ring.is_some())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        if swa_layers.is_empty() {
            return Ok(());
        }
        let max_snaps: usize = std::env::var("LK_SWA_SNAPSHOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        if max_snaps == 0 {
            return Ok(());
        }
        let mut snaps = self.swa_snapshots.lock().expect("swa_snapshots");
        if let Some(pos) = snaps
            .iter()
            .position(|s| s.prefix_key == prefix_key && s.prefix_tokens == prefix_tokens)
        {
            if let Some(snap) = snaps.remove(pos) {
                snaps.push_back(snap);
            }
            return Ok(());
        }
        let mut saved_layers = Vec::with_capacity(swa_layers.len());
        for (name, layer) in &swa_layers {
            let Some(ring_mtx) = &layer.ring else {
                continue;
            };
            let rg = ring_mtx.lock().expect("swa ring");
            let Some(&slot) = rg.seq_to_slot.get(&request_id) else {
                return Ok(());
            };
            let saved_rows = prefix_tokens.min(rg.window);
            if saved_rows == 0 {
                continue;
            }
            let row_floats = rg.row_floats;
            let row_bytes = row_floats * 4;
            let buf = DeviceBuffer::alloc_exact_bytes(saved_rows * row_bytes)?;
            let lo = prefix_tokens - saved_rows;
            let ring_base = slot * rg.ring_cap;
            let start_off = lo % rg.ring_cap;
            let first = saved_rows.min(rg.ring_cap - start_off);
            let second = saved_rows - first;
            let src_base = rg.buf.as_ptr() as *const u8;
            let dst_base = buf.as_mut_ptr() as *mut u8;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        dst_base as *mut c_void,
                        src_base.add((ring_base + start_off) * row_bytes) as *const c_void,
                        first * row_bytes,
                    )
                },
                "save_swa_snapshot part1",
            )?;
            if second > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_base.add(first * row_bytes) as *mut c_void,
                            src_base.add(ring_base * row_bytes) as *const c_void,
                            second * row_bytes,
                        )
                    },
                    "save_swa_snapshot part2",
                )?;
            }
            saved_layers.push((name.clone(), saved_rows, row_bytes, buf));
        }
        while snaps.len() >= max_snaps {
            snaps.pop_front();
        }
        snaps.push_back(SwaSnapshot {
            prefix_key,
            prefix_tokens,
            layers: saved_layers,
        });
        Ok(())
    }

    fn restore_swa_snapshot(
        &self,
        request_id: u64,
        prefix_key: u128,
        prefix_tokens: usize,
    ) -> Result<bool> {
        if prefix_tokens == 0 {
            return Ok(true);
        }
        let kv = self.kv.read().expect("kv");
        let n_swa = kv.values().filter(|l| l.ring.is_some()).count();
        if n_swa == 0 {
            return Ok(true);
        }
        let mut snaps = self.swa_snapshots.lock().expect("swa_snapshots");
        let Some(pos) = snaps
            .iter()
            .position(|s| s.prefix_key == prefix_key && s.prefix_tokens == prefix_tokens)
        else {
            return Ok(false);
        };
        let snap = &snaps[pos];
        if snap.layers.len() != n_swa {
            return Ok(false);
        }
        for (name, saved_rows, row_bytes, _) in &snap.layers {
            let Some(layer) = kv.get(name) else {
                return Ok(false);
            };
            let Some(ring_mtx) = &layer.ring else {
                return Ok(false);
            };
            let rg = ring_mtx.lock().expect("swa ring");
            if rg.row_floats * 4 != *row_bytes || *saved_rows != prefix_tokens.min(rg.window) {
                return Ok(false);
            }
        }
        for (name, saved_rows, row_bytes, buf) in &snap.layers {
            let layer = &kv[name];
            let Some(ring_mtx) = &layer.ring else {
                return Ok(false);
            };
            let mut rg = ring_mtx.lock().expect("swa ring");
            let slot = rg.slot_for(request_id)?;
            let lo = prefix_tokens - *saved_rows;
            let ring_base = slot * rg.ring_cap;
            let start_off = lo % rg.ring_cap;
            let first = (*saved_rows).min(rg.ring_cap - start_off);
            let second = *saved_rows - first;
            let dst_base = rg.buf.as_mut_ptr() as *mut u8;
            let src_base = buf.as_ptr() as *const u8;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        dst_base.add((ring_base + start_off) * *row_bytes) as *mut c_void,
                        src_base as *const c_void,
                        first * *row_bytes,
                    )
                },
                "restore_swa_snapshot part1",
            )?;
            if second > 0 {
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2d_stream(
                            dst_base.add(ring_base * *row_bytes) as *mut c_void,
                            src_base.add(first * *row_bytes) as *const c_void,
                            second * *row_bytes,
                        )
                    },
                    "restore_swa_snapshot part2",
                )?;
            }
        }
        // Promote snapshot to MRU
        if let Some(snap) = snaps.remove(pos) {
            snaps.push_back(snap);
        }
        Ok(true)
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        if let Some(n) = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .map(|l| l.num_blocks)
        {
            return Some(n);
        }
        let key = layer_prefix
            .strip_suffix(".indexer")
            .unwrap_or(layer_prefix);
        self.hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(key)
            .map(|l| l.num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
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
        let kv = self.kv.read().expect("kv");
        for l in kv.values() {
            if l.ring.is_some() {
                continue;
            }
            let row_floats = l.row_floats();
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        l.k.as_mut_ptr(),
                        l.v_ptr_opt(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        l.block_size as i32,
                        row_floats as i32,
                    )
                },
                "kv_copy",
            )?;
        }
        let idx_pools = self.hy4_idx_pools.read().expect("hy4 idx");
        for p in idx_pools.values() {
            let row_floats = p.idx_dim.div_ceil(2);
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        p.pool_f16.as_mut_ptr(),
                        std::ptr::null_mut(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        p.pools_per_block as i32,
                        row_floats as i32,
                    )
                },
                "idx_pool kv_copy",
            )?;
        }
        let qsa_pools = self.qsa_pools.read().expect("qsa pools");
        for p in qsa_pools.values() {
            let row_floats = p.idx_dim.div_ceil(2);
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        p.pooled.as_mut_ptr(),
                        std::ptr::null_mut(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        p.pools_per_block as i32,
                        row_floats as i32,
                    )
                },
                "qsa_pool kv_copy",
            )?;
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        let b = self.buf(t)?;
        // `to_vec` issues a stream-ordered async D2H + sync on `g_stream` only
        // (expert fills on `g_copy_stream` keep overlapping).
        b.to_vec(b.len)
    }

    fn synchronize(&self) {
        flush_pending_cpu_moe();
        unsafe { ffi::lk_cuda_synchronize() };
    }
    fn stats(&self) -> Vec<(String, u64)> {
        let mut out = self
            .expert_tier_stats()
            .map(|(cap, res, hits, misses)| {
                vec![
                    ("tier_slots".into(), cap as u64),
                    ("tier_resident".into(), res as u64),
                    ("tier_hits".into(), hits as u64),
                    ("tier_misses".into(), misses as u64),
                    (
                        "tier_filled".into(),
                        self.expert_tier
                            .lock()
                            .ok()
                            .and_then(|g| {
                                g.as_ref()
                                    .map(|t| t.filled.load(std::sync::atomic::Ordering::Relaxed))
                            })
                            .unwrap_or(0),
                    ),
                    (
                        "cpu_pairs".into(),
                        self.cpu_expert_pairs
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    (
                        "pcie_dec_exp".into(),
                        self.pcie_decode_experts
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    (
                        "pcie_dec_pairs".into(),
                        self.pcie_decode_pairs
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                    ("cpu_us_per_layer".into(), {
                        let l = self
                            .cpu_expert_layers
                            .load(std::sync::atomic::Ordering::Relaxed);
                        self.cpu_expert_us
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .checked_div(l)
                            .unwrap_or(0)
                    }),
                ]
            })
            .unwrap_or_default();
        if let Some(hc) = self.host_expert_cache() {
            let st = hc.stats();
            out.push(("ram_tier_slots".into(), st.capacity as u64));
            out.push(("ram_tier_resident".into(), st.resident as u64));
            out.push(("ram_tier_hits".into(), st.hits));
            out.push(("ram_tier_misses".into(), st.misses));
            out.push(("ssd_reads".into(), st.ssd_reads));
            out.push(("ssd_bytes".into(), st.ssd_bytes));
            out.push(("ram_tier_evictions".into(), st.evictions));
        }
        out
    }
    fn register_host_memory(&self, ptr: *const u8, len: usize) -> Result<()> {
        check(
            unsafe { ffi::lk_cuda_host_register(ptr as *mut c_void, len) },
            "host register",
        )?;
        self.host_locked
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    fn begin_step(&self, request_id: u64, input_ids: &[u32]) {
        self.begin_step_tagged(request_id, 0, input_ids);
    }
    fn begin_step_tagged(&self, request_id: u64, tag: u32, input_ids: &[u32]) {
        // Fixed-shape single-sequence steps (`tag == 0`: m=1 decode only;
        // `tag != 0`: m=1..=8 Qwen4 verify/draft) are captured into per-
        // `(request_id, tag, n_tokens)` CUDA graphs.
        let has_moe = self.has_weight("model.layers.0.mlp.experts.0.gate_proj");
        let fused_packed_moe = has_moe
            && !self.options.host_experts
            && experts_fused_packed(self, "model.layers.0.mlp.experts.0.gate_proj");
        let fused_qwen4_moe = fused_packed_moe
            && (self.has_weight("model.hc_head.down")
                || self.has_weight("model.layers.0.linear_attn.a_log"));
        let len_ok = if tag != 0 && fused_qwen4_moe {
            (1..=8).contains(&input_ids.len())
        } else {
            input_ids.len() == 1
        };
        let ok = len_ok
            && !self.options.disable_graphs
            && !self.has_weight("per_layer_token_embd")
            && (!has_moe || fused_packed_moe);
        if let Err(e) = self
            .graph
            .step_begin_tagged(request_id, tag, input_ids.len(), !ok)
        {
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

    #[test]
    fn bench_q8_0_gemv_bw() {
        let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        for (n, k) in [
            (3072usize, 16384usize),
            (16384, 1536),
            (4096, 3072),
            (120832, 3072),
            (248320, 2048),
            (2048, 4096),
        ] {
            let bytes = n * (k / 32) * 34;
            let host = vec![0x35u8; bytes]; // arbitrary q8_0 blocks
            let w = DeviceBuffer::from_bytes(&host).unwrap();
            for m in [1usize, 3, 6] {
                let x = rng_vec(m * k, 42 + m as u64);
                let dx = DeviceBuffer::from_slice(&x).unwrap();
                let out_fp = DeviceBuffer::alloc(m * n).unwrap();
                let out_dp = DeviceBuffer::alloc(m * n).unwrap();
                let mut ms_fp = 0f32;
                let mut ms_dp = 0f32;
                if m == 1 {
                    assert_eq!(
                        unsafe {
                            ffi::lk_cuda_bench_gemv_q8_0(
                                dx.as_ptr(),
                                w.as_ptr() as *const u8,
                                out_fp.as_mut_ptr(),
                                k as i32,
                                n as i32,
                                20,
                                &mut ms_fp,
                            )
                        },
                        0
                    );
                } else {
                    for _ in 0..3 {
                        assert_eq!(
                            unsafe {
                                ffi::lk_cuda_gemv_q8_0(
                                    dx.as_ptr(),
                                    w.as_ptr() as *const u8,
                                    out_fp.as_mut_ptr(),
                                    m as i32,
                                    k as i32,
                                    n as i32,
                                )
                            },
                            0
                        );
                    }
                    unsafe { ffi::lk_cuda_stream_synchronize() };
                    unsafe { ffi::lk_cuda_timer_start() };
                    for _ in 0..20 {
                        assert_eq!(
                            unsafe {
                                ffi::lk_cuda_gemv_q8_0(
                                    dx.as_ptr(),
                                    w.as_ptr() as *const u8,
                                    out_fp.as_mut_ptr(),
                                    m as i32,
                                    k as i32,
                                    n as i32,
                                )
                            },
                            0
                        );
                    }
                    unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms_fp) };
                    ms_fp /= 20.0;
                }
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_bench_gemv_q8_0_dp4a(
                            dx.as_ptr(),
                            w.as_ptr() as *const u8,
                            out_dp.as_mut_ptr(),
                            m as i32,
                            k as i32,
                            n as i32,
                            20,
                            &mut ms_dp,
                        )
                    },
                    0
                );
                let gbps_fp = (bytes as f64) / 1e9 / (ms_fp as f64 / 1e3);
                let gbps_dp = (bytes as f64) / 1e9 / (ms_dp as f64 / 1e3);
                let v_fp = out_fp.to_vec(m * n).unwrap();
                let v_dp = out_dp.to_vec(m * n).unwrap();
                let diff = maxdiff(&v_fp, &v_dp);
                let maxv = v_fp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                eprintln!(
                    "q8_0 n={n:6} k={k:5} m={m}: fp32={ms_fp:.3}ms ({gbps_fp:5.1} GB/s) vs dp4a={ms_dp:.3}ms ({gbps_dp:5.1} GB/s) | speedup={:.2}x | diff={diff:.3e} rel={:.3e}",
                    ms_fp / ms_dp,
                    diff / maxv.max(1e-9)
                );
            }
        }
    }

    #[test]
    fn peer_compute_moe_matches_local() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(42);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc == 0x7f {
                    *sc = 0x38;
                }
            }
        }
        assert_eq!(unsafe { ffi::lk_peer_init(0, 1) }, 0);
        let peer_ptr = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
        assert!(!peer_ptr.is_null());
        assert_eq!(
            unsafe { ffi::lk_peer_copy_fill(1, peer_ptr, host.as_ptr() as *const _, blob_bytes) },
            0
        );
        assert_eq!(unsafe { ffi::lk_peer_copy_event_record(1) }, 0);
        assert_eq!(unsafe { ffi::lk_peer_copy_event_wait(1) }, 0);
        let local = DeviceBuffer::from_bytes(&host).unwrap();
        let sc = [0.75f32, 0.5f32, 0.25f32, 0.0f32];
        for m in [1usize, 2, 6, 16, 20] {
            let x = rng_vec(m * k, 100 + m as u64);
            let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
            // GPU0 local reference
            let mut gpu = GpuPairs::default();
            let mut p_tokens = Vec::new();
            let mut p_weights = Vec::new();
            for t in 0..m {
                let w = 0.2 + 0.05 * t as f32;
                gpu.push(t, w, local.as_ptr() as usize, &sc);
                p_tokens.push(t as i32);
                p_weights.push(w);
            }
            let mut out_local = DeviceBuffer::zeroed(m * k).unwrap();
            b.launch_moe_kernels(&dx, &gpu, &mut out_local, m, k, 10.0)
                .unwrap();
            // GPU1 compute peer
            let out_peer = DeviceBuffer::zeroed(m * k).unwrap();
            let ptrs = [peer_ptr as *const c_void];
            let first = [0i32];
            let len = [m as i32];
            assert_eq!(
                unsafe {
                    ffi::lk_peer_moe_launch(
                        0,
                        1,
                        dx.as_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        10.0,
                        ptrs.as_ptr(),
                        sc.as_ptr(),
                        first.as_ptr(),
                        len.as_ptr(),
                        1,
                        p_tokens.as_ptr(),
                        p_weights.as_ptr(),
                        m as i32,
                    )
                },
                0
            );
            assert_eq!(
                unsafe { ffi::lk_peer_moe_join(0, 1, out_peer.as_mut_ptr(), (m * k) as i32) },
                0
            );
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let a = out_local.to_vec(m * k).unwrap();
            let c = out_peer.to_vec(m * k).unwrap();
            let diff = maxdiff(&a, &c);
            eprintln!("peer_compute m={m:2}: maxdiff={diff:.3e}");
            assert!(diff < 1e-4, "peer compute m={m} diff {diff}");
        }
        unsafe { ffi::lk_cuda_free_on(1, peer_ptr) };
    }

    #[test]
    fn numa_cpu_expert_matches_gpu() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(99);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                // Keep UE4M3 block scales in realistic trained range (0x18..0x38 -> ~0.06..1.0)
                // so gate*x stays O(1..5) around SwiGLU's active range rather than +/-5000.
                *sc = 0x18 + (*sc & 0x1f);
            }
        }
        let local = DeviceBuffer::from_bytes(&host).unwrap();
        let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
        for m in [1usize, 2, 4, 6, 8, 12] {
            let x = rng_vec(m * k, 200 + m as u64);
            let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
            let mut gpu = GpuPairs::default();
            let mut members = Vec::new();
            for t in 0..m {
                let w = 0.2 + 0.03 * t as f32;
                gpu.push(t, w, local.as_ptr() as usize, &sc);
                members.push((t, w));
            }
            let mut out_gpu = DeviceBuffer::zeroed(m * k).unwrap();
            b.launch_moe_kernels(&dx, &gpu, &mut out_gpu, m, k, 10.0)
                .unwrap();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let ref_out = out_gpu.to_vec(m * k).unwrap();
            let jobs = [(host.as_ptr() as usize, sc, members.as_slice())];
            let cpu_out = cpu_pool::NumaExpertPool::global()
                .dispatch(&x, &jobs, m, k, n, 10.0)
                .join();
            let diff = maxdiff(&ref_out, &cpu_out);
            let max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let mse: f32 = ref_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / ref_out.len() as f32;
            let rms_ref: f32 =
                (ref_out.iter().map(|v| v * v).sum::<f32>() / ref_out.len() as f32).sqrt();
            let rel_rmse = mse.sqrt() / rms_ref.max(1e-6);
            eprintln!(
                "numa_cpu m={m:2}: maxdiff={diff:.3e} (rel_max {:.2e}, rel_rmse {:.2e})",
                diff / max_abs.max(1.0),
                rel_rmse
            );
            // Cascaded Q8_0 (gate/up -> SwiGLU -> down) vs GPU half2 F2FP:
            // theoretical relative RMSE of two 8-bit activation quantizations
            // across SwiGLU is ~0.9%; assert < 1.2% RMSE and < 2.5% worst-case max.
            assert!(
                rel_rmse < 1.2e-2,
                "numa_cpu m={m} rel_rmse {rel_rmse:.3e} exceeds 1.2e-2"
            );
            assert!(
                diff < 2.5e-2 * max_abs.max(1.0),
                "numa_cpu m={m} diff {diff} (rel {:.2e})",
                diff / max_abs.max(1.0)
            );
        }
    }

    #[test]
    fn half2_moe_matches_fp32() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(131);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = 0x18 + (*sc & 0x1f);
            }
        }
        let local = DeviceBuffer::from_bytes(&host).unwrap();
        let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
        for m in [1usize, 2, 4, 6, 8, 12] {
            let x = rng_vec(m * k, 300 + m as u64);
            let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
            let mut gpu = GpuPairs::default();
            for t in 0..m {
                let w = 0.2 + 0.03 * t as f32;
                gpu.push(t, w, local.as_ptr() as usize, &sc);
            }
            let mut out_h2 = DeviceBuffer::zeroed(m * k).unwrap();
            b.launch_moe_kernels(&dx, &gpu, &mut out_h2, m, k, 10.0)
                .unwrap();
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let got = out_h2.to_vec(m * k).unwrap();

            // Exact FP32 reference via CPU exact FP32 NVFP4 rows
            let mut ref_out = vec![0.0f32; m * k];
            let gate = &host[..n * (k / 64) * 36];
            let up = &host[n * (k / 64) * 36..2 * n * (k / 64) * 36];
            let down = &host[2 * n * (k / 64) * 36..];
            let mut act = vec![0.0f32; m * n];
            let weights: Vec<f32> = (0..m).map(|t| 0.2 + 0.03 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();
            unsafe {
                kernels_c::nvfp4_gate_up_rows(
                    gate.as_ptr(),
                    up.as_ptr(),
                    sc[0],
                    sc[1],
                    10.0,
                    x.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act.as_mut_ptr(),
                );
                kernels_c::nvfp4_down_rows(
                    down.as_ptr(),
                    sc[2],
                    weights.as_ptr(),
                    act.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k,
                    tok_idx.as_ptr(),
                    ref_out.as_mut_ptr(),
                );
            }

            let diff = maxdiff(&ref_out, &got);
            let max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "half2_vs_fp32 m={m:2}: maxdiff={diff:.3e} (rel {:.2e})",
                diff / max_abs.max(1.0)
            );
            assert!(
                diff < 2e-3 * max_abs.max(1.0),
                "half2_vs_fp32 m={m} diff {diff}"
            );
        }
    }

    #[test]
    #[ignore] // diagnostic: needs ~2GB free peer VRAM (run exclusively)
    fn peer_large_offset_moe() {
        let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n, m) = (1536usize, 1536usize, 8usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(7);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        assert_eq!(unsafe { ffi::lk_cuda_enable_peer(0, 1) }, 0);
        // big peer buffer; place the blob at a large offset (like a late tier slot)
        let big = 2u64 << 30;
        let base = unsafe { ffi::lk_cuda_malloc_on(1, big as usize) };
        assert!(!base.is_null(), "big peer malloc");
        let off = 1u64 << 30; // 1GB offset
        let peer = unsafe { (base as *mut u8).add(off as usize) };
        // warm via async copy_fill (the server warm path)
        assert_eq!(
            unsafe {
                ffi::lk_cuda_copy_fill(peer as *mut _, host.as_ptr() as *const _, blob_bytes)
            },
            0
        );
        unsafe { ffi::lk_cuda_synchronize() };
        let mut back = vec![0u8; blob_bytes];
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer as *const _, blob_bytes)
            },
            0
        );
        eprintln!(
            "async copy_fill warm @1GB readback matches: {}",
            back == host
        );
        let local = DeviceBuffer::from_bytes(&host).unwrap();
        let x = rng_vec(m * k, 2);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let sc = vec![1.0f32; 4];
        let d_sc = DeviceBuffer::from_slice(&sc).unwrap();
        let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
        let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
        let gm = vec![m as i32];
        let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
        let gp0 = vec![0i32];
        let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
        let w = vec![0.5f32; m];
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let mut outs = Vec::new();
        for (name, ptr) in [
            ("local", local.as_ptr() as usize),
            ("peer@1GB", peer as usize),
        ] {
            let pb: Vec<u8> = ptr.to_ne_bytes().to_vec();
            let d_p = DeviceBuffer::from_bytes(&pb).unwrap();
            let act = DeviceBuffer::alloc(m * n).unwrap();
            let out = DeviceBuffer::zeroed(m * k).unwrap();
            unsafe {
                ffi::lk_moe_nvfp4_gate_up_tiled(
                    dx.as_ptr(),
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    act.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe {
                ffi::lk_moe_nvfp4_down_tiled(
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            };
            unsafe { ffi::lk_cuda_stream_synchronize() };
            outs.push((act.to_vec(m * n).unwrap(), out.to_vec(m * k).unwrap()));
            eprintln!(
                "{name}: act[0..2]={:?} out[0..2]={:?}",
                &outs.last().unwrap().0[..2],
                &outs.last().unwrap().1[..2]
            );
        }
        let da = maxdiff(&outs[0].0, &outs[1].0);
        let do_ = maxdiff(&outs[0].1, &outs[1].1);
        eprintln!("tiled local vs peer@1GB: act {da}, out {do_}");
        assert!(da < 1e-2 && do_ < 1e-2, "large-offset peer MoE mismatch");
    }

    #[test]
    fn tiled_moe_peer_read() {
        let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n, m) = (1536usize, 1536usize, 8usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(7);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        assert_eq!(unsafe { ffi::lk_cuda_enable_peer(0, 1) }, 0);
        // Without Resizable BAR the large-allocation self-test fails (BAR1
        // window); peer tier is unusable there, so skip the peer comparison.
        if unsafe { ffi::lk_cuda_peer_selftest(1) } != 0 {
            eprintln!("peer self-test failed (BAR1 window / no ReBAR); skipping peer read test");
            return;
        }
        let peer = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
        assert!(!peer.is_null());
        assert_eq!(
            unsafe { ffi::lk_cuda_memcpy_to_peer(peer, host.as_ptr() as *const _, blob_bytes) },
            0
        );
        // also verify the warm path: async copy_fill on the COPY stream
        let peer2 = unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) };
        assert_eq!(
            unsafe { ffi::lk_cuda_copy_fill(peer2, host.as_ptr() as *const _, blob_bytes) },
            0
        );
        unsafe { ffi::lk_cuda_synchronize() };
        let mut back = vec![0u8; blob_bytes];
        assert_eq!(
            unsafe { ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer2, blob_bytes) },
            0
        );
        eprintln!("copy_fill warm path readback matches: {}", back == host);
        let local = DeviceBuffer::from_bytes(&host).unwrap();
        let x = rng_vec(m * k, 2);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let sc = vec![1.0f32; 4];
        let d_sc = DeviceBuffer::from_slice(&sc).unwrap();
        let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
        let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
        let gm = vec![m as i32];
        let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
        let gp0 = vec![0i32];
        let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
        let w = vec![0.5f32; m];
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let mut outs = Vec::new();
        for (name, ptr) in [("local", local.as_ptr() as usize), ("peer", peer as usize)] {
            let pb: Vec<u8> = ptr.to_ne_bytes().to_vec();
            let d_p = DeviceBuffer::from_bytes(&pb).unwrap();
            let act = DeviceBuffer::alloc(m * n).unwrap();
            let out = DeviceBuffer::zeroed(m * k).unwrap();
            unsafe {
                ffi::lk_moe_nvfp4_gate_up_tiled(
                    dx.as_ptr(),
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    act.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe {
                ffi::lk_moe_nvfp4_down_tiled(
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            };
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let a = act.to_vec(m * n).unwrap();
            let o = out.to_vec(m * k).unwrap();
            eprintln!("{name}: act[0..3]={:?} out[0..3]={:?}", &a[..3], &o[..3]);
            outs.push((a, o));
        }
        let da = maxdiff(&outs[0].0, &outs[1].0);
        let do_ = maxdiff(&outs[0].1, &outs[1].1);
        eprintln!("tiled local vs peer: act maxdiff {da}, out maxdiff {do_}");
        assert!(da < 1e-2 && do_ < 1e-2, "peer tiled mismatch");
    }

    #[test]
    fn tiled_moe_all_m() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(9);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let dev = DeviceBuffer::from_bytes(&host).unwrap();
        for m in [1usize, 2, 3, 4, 5, 8, 16] {
            let tokens = m;
            let x = rng_vec(tokens * k, 3);
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let scales = vec![1.0f32; 4];
            let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
            let ptrs: Vec<u8> = (dev.as_ptr() as usize).to_ne_bytes().to_vec();
            let d_p = DeviceBuffer::from_bytes(&ptrs).unwrap();
            let gt: Vec<i32> = (0..16).map(|t| if t < m { t as i32 } else { 0 }).collect();
            let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
            let gm = vec![m as i32];
            let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
            let gp0 = vec![0i32];
            let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
            let w: Vec<f32> = vec![0.5; m];
            let d_w = DeviceBuffer::from_slice(&w).unwrap();
            let act_t = DeviceBuffer::alloc(m * n).unwrap();
            let out_t = DeviceBuffer::zeroed(tokens * k).unwrap();
            unsafe {
                ffi::lk_moe_nvfp4_gate_up_tiled(
                    dx.as_ptr(),
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    act_t.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe {
                ffi::lk_moe_nvfp4_down_tiled(
                    d_p.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act_t.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out_t.as_mut_ptr(),
                    1,
                    k as i32,
                    n as i32,
                )
            };
            // per-pair reference
            let pp: Vec<u8> = (0..m)
                .flat_map(|_| (dev.as_ptr() as usize).to_ne_bytes())
                .collect();
            let d_pp = DeviceBuffer::from_bytes(&pp).unwrap();
            let psc: Vec<f32> = (0..m).flat_map(|_| [1.0f32; 4]).collect();
            let d_psc = DeviceBuffer::from_slice(&psc).unwrap();
            let pt: Vec<i32> = (0..m).map(|t| t as i32).collect();
            let d_pt = DeviceBuffer::from_slice_bytemuck(&pt).unwrap();
            let rows: Vec<u32> = (0..m).map(|t| t as u32).collect();
            let d_rows = b.host_input_u32(&rows).unwrap();
            let xe = DeviceBuffer::alloc(m * k).unwrap();
            unsafe {
                ffi::lk_gather_rows(
                    dx.as_ptr(),
                    d_rows.as_ptr() as *const i32,
                    xe.as_mut_ptr(),
                    m as i32,
                    k as i32,
                )
            };
            let act_p = DeviceBuffer::alloc(m * n).unwrap();
            unsafe {
                ffi::lk_moe_nvfp4_gate_up(
                    xe.as_ptr(),
                    d_pp.as_ptr() as *const *const u8,
                    d_psc.as_ptr(),
                    act_p.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            let out_p = DeviceBuffer::zeroed(tokens * k).unwrap();
            unsafe {
                ffi::lk_moe_nvfp4_down(
                    d_pp.as_ptr() as *const *const u8,
                    d_psc.as_ptr(),
                    act_p.as_ptr(),
                    d_pt.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out_p.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                )
            };
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let da = maxdiff(&act_t.to_vec(m * n).unwrap(), &act_p.to_vec(m * n).unwrap());
            let do_ = maxdiff(
                &out_t.to_vec(tokens * k).unwrap(),
                &out_p.to_vec(tokens * k).unwrap(),
            );
            let amax = act_p
                .to_vec(m * n)
                .unwrap()
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            let omax = out_p
                .to_vec(tokens * k)
                .unwrap()
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            eprintln!("m={m}: act {da:.4} (max {amax:.1}), out {do_:.4} (max {omax:.1})");
            assert!(
                da < 1e-3 * amax.max(1.0) && do_ < 1e-3 * omax.max(1.0),
                "m={m} mismatch"
            );
        }
    }

    #[test]
    fn peer_expert_bandwidth() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n, pairs) = (1536usize, 1536usize, 16usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0x55u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(5);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let x = rng_vec(pairs * k, 1);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let act = DeviceBuffer::alloc(pairs * n).unwrap();
        let scales = vec![1.0f32; 4 * pairs];
        let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
        // register host
        assert_eq!(
            unsafe { ffi::lk_cuda_host_register(host.as_mut_ptr() as *mut _, host.len()) },
            0
        );
        // peer device 1
        let peer_ok = unsafe { ffi::lk_cuda_enable_peer(0, 1) } == 0;
        let peer_ptr = if peer_ok {
            unsafe { ffi::lk_cuda_malloc_on(1, blob_bytes) }
        } else {
            std::ptr::null_mut()
        };
        if !peer_ptr.is_null() {
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_to_peer(peer_ptr, host.as_ptr() as *const _, blob_bytes)
                },
                0
            );
            unsafe { ffi::lk_cuda_synchronize() };
            let mut back = vec![0u8; blob_bytes];
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h(back.as_mut_ptr() as *mut _, peer_ptr, blob_bytes)
                },
                0
            );
            let same = back == host;
            eprintln!("peer readback matches host: {same}");
        }
        let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
        let mut ref_act: Vec<f32> = Vec::new();
        for (name, ptr) in [
            ("device0", dev_blob.as_ptr() as usize),
            ("host", host.as_ptr() as usize),
            ("peer1", peer_ptr as usize),
        ] {
            if ptr == 0 {
                eprintln!("gate_up {name}: unavailable");
                continue;
            }
            let bytes: Vec<u8> = (0..pairs).flat_map(|_| ptr.to_ne_bytes()).collect();
            let d_ptrs = DeviceBuffer::from_bytes(&bytes).unwrap();
            let mut ms = 0f32;
            for _rep in 0..3 {
                unsafe { ffi::lk_cuda_stream_synchronize() };
                unsafe { ffi::lk_cuda_timer_start() };
                unsafe {
                    ffi::lk_moe_nvfp4_gate_up(
                        dx.as_ptr(),
                        d_ptrs.as_ptr() as *const *const u8,
                        d_sc.as_ptr(),
                        act.as_mut_ptr(),
                        pairs as i32,
                        k as i32,
                        n as i32,
                        10.0,
                    )
                };
                unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
            }
            let mb = (pairs * 2 * n * (k / 64) * 36) as f32 / 1e6;
            eprintln!(
                "gate_up {name}: {ms:.3} ms for {mb:.1} MB ({:.1} GB/s)",
                mb / ms
            );
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let a = act.to_vec(pairs * n).unwrap();
            if name == "device0" {
                ref_act = a;
            } else if !ref_act.is_empty() {
                let d = maxdiff(&a, &ref_act);
                eprintln!("  {name} vs device0 act maxdiff {d}");
            }
        }
        unsafe {
            let _ = ffi::lk_cuda_host_unregister(host.as_mut_ptr() as *mut _);
            if !peer_ptr.is_null() {
                let _ = ffi::lk_cuda_free_on(1, peer_ptr);
            }
        }
        let _ = b;
    }

    #[test]
    fn tiled_moe_speed() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n, groups) = (1536usize, 1536usize, 1024usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0x55u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(5);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
        let tokens = 1024usize;
        let x = rng_vec(tokens * k, 1);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let act = DeviceBuffer::alloc(groups * 16 * n).unwrap();
        let out = DeviceBuffer::zeroed(tokens * k).unwrap();
        let scales = vec![1.0f32; 4 * groups];
        let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
        let ptrs: Vec<u8> = (0..groups)
            .flat_map(|_| (dev_blob.as_ptr() as usize).to_ne_bytes())
            .collect();
        let d_ptrs = DeviceBuffer::from_bytes(&ptrs).unwrap();
        let gt: Vec<i32> = (0..groups * 16).map(|i| (i % tokens) as i32).collect();
        let d_gt = DeviceBuffer::from_slice_bytemuck(&gt).unwrap();
        let gm: Vec<i32> = vec![16; groups];
        let d_gm = DeviceBuffer::from_slice_bytemuck(&gm).unwrap();
        let gp0: Vec<i32> = (0..groups).map(|g| (g * 16) as i32).collect();
        let d_gp0 = DeviceBuffer::from_slice_bytemuck(&gp0).unwrap();
        let w: Vec<f32> = vec![0.0625; groups * 16];
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let _ = &b;
        unsafe { ffi::lk_cuda_synchronize() };
        for rep in 0..2 {
            let mut ms = 0f32;
            unsafe { ffi::lk_cuda_memset(out.as_mut_ptr() as *mut _, 0, tokens * k * 4) };
            unsafe { ffi::lk_cuda_timer_start() };
            unsafe {
                ffi::lk_moe_nvfp4_gate_up_tiled(
                    dx.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    act.as_mut_ptr(),
                    groups as i32,
                    k as i32,
                    n as i32,
                    10.0,
                )
            };
            unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
            let mut ms2 = 0f32;
            unsafe { ffi::lk_cuda_timer_start() };
            unsafe {
                ffi::lk_moe_nvfp4_down_tiled(
                    d_ptrs.as_ptr() as *const *const u8,
                    d_sc.as_ptr(),
                    act.as_ptr(),
                    d_gt.as_ptr() as *const i32,
                    d_gm.as_ptr() as *const i32,
                    d_gp0.as_ptr() as *const i32,
                    d_w.as_ptr(),
                    out.as_mut_ptr(),
                    groups as i32,
                    k as i32,
                    n as i32,
                )
            };
            unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms2) };
            if rep == 1 {
                eprintln!(
                    "tiled gate_up {ms:.3} ms, down {ms2:.3} ms for {groups} groups x 16 tokens"
                );
            }
        }
        // the same pairs through the per-token kernels must give the same output
        let n_pairs = groups * 16;
        let pair_ptrs: Vec<u8> = (0..n_pairs)
            .flat_map(|_| (dev_blob.as_ptr() as usize).to_ne_bytes())
            .collect();
        let d_pp = DeviceBuffer::from_bytes(&pair_ptrs).unwrap();
        let pair_sc: Vec<f32> = (0..n_pairs).flat_map(|_| [1.0f32; 4]).collect();
        let d_psc = DeviceBuffer::from_slice(&pair_sc).unwrap();
        let pt: Vec<i32> = (0..n_pairs).map(|i| (i % tokens) as i32).collect();
        let d_pt = DeviceBuffer::from_slice_bytemuck(&pt).unwrap();
        let d_pw = DeviceBuffer::from_slice(&w).unwrap();
        let xe = DeviceBuffer::alloc(n_pairs * k).unwrap();
        let rows: Vec<u32> = (0..n_pairs).map(|i| (i % tokens) as u32).collect();
        let d_rows = b.host_input_u32(&rows).unwrap();
        unsafe {
            ffi::lk_gather_rows(
                dx.as_ptr(),
                d_rows.as_ptr() as *const i32,
                xe.as_mut_ptr(),
                n_pairs as i32,
                k as i32,
            )
        };
        let act2 = DeviceBuffer::alloc(n_pairs * n).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_gate_up(
                xe.as_ptr(),
                d_pp.as_ptr() as *const *const u8,
                d_psc.as_ptr(),
                act2.as_mut_ptr(),
                n_pairs as i32,
                k as i32,
                n as i32,
                10.0,
            )
        };
        let out2 = DeviceBuffer::zeroed(tokens * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_down(
                d_pp.as_ptr() as *const *const u8,
                d_psc.as_ptr(),
                act2.as_ptr(),
                d_pt.as_ptr() as *const i32,
                d_pw.as_ptr(),
                out2.as_mut_ptr(),
                n_pairs as i32,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_synchronize() };
        let d1 = maxdiff(
            &act.to_vec(n_pairs * n).unwrap(),
            &act2.to_vec(n_pairs * n).unwrap(),
        );
        let d2 = maxdiff(
            &out.to_vec(tokens * k).unwrap(),
            &out2.to_vec(tokens * k).unwrap(),
        );
        // down alone, from the same activations
        let out3 = DeviceBuffer::zeroed(tokens * k).unwrap();
        unsafe {
            ffi::lk_moe_nvfp4_down_tiled(
                d_ptrs.as_ptr() as *const *const u8,
                d_sc.as_ptr(),
                act2.as_ptr(),
                d_gt.as_ptr() as *const i32,
                d_gm.as_ptr() as *const i32,
                d_gp0.as_ptr() as *const i32,
                d_w.as_ptr(),
                out3.as_mut_ptr(),
                groups as i32,
                k as i32,
                n as i32,
            )
        };
        unsafe { ffi::lk_cuda_synchronize() };
        let d3 = maxdiff(
            &out3.to_vec(tokens * k).unwrap(),
            &out2.to_vec(tokens * k).unwrap(),
        );
        eprintln!("tiled vs per-token: act maxdiff {d1}, out maxdiff {d2}, down-only maxdiff {d3}");
        // fp32 sums in different orders: agreement is relative to the magnitudes
        let a2 = act2.to_vec(n_pairs * n).unwrap();
        let o2 = out2.to_vec(tokens * k).unwrap();
        let (amax, omax) = (
            a2.iter().fold(0f32, |m, v| m.max(v.abs())),
            o2.iter().fold(0f32, |m, v| m.max(v.abs())),
        );
        // the random test magnitudes (products up to 1e5) make the fp32 sums
        // differ in the 4th digit; the real model agrees much closer
        assert!(
            d1 < 1e-3 * amax && d2 < 1e-4 * omax && d3 < 1e-4 * omax,
            "tiled kernels disagree: {d1} {d2} {d3} (max {amax} {omax})"
        );
    }

    #[test]
    fn cpu_nvfp4_expert_speed() {
        use rayon::prelude::*;
        let (k, n) = (1536usize, 1536usize);
        let bytes = n * (k / 64) * 36;
        let blob = vec![0x55u8; 3 * bytes];
        let x = rng_vec(k, 1);
        let _act: Vec<f32> = (0..n).map(|i| (i as f32 % 7.0) * 0.1).collect();
        // one GEMV row
        let t0 = std::time::Instant::now();
        let reps = 2000;
        let mut acc = 0f32;
        for r in 0..reps {
            acc += unsafe {
                kernels_c::gemv_nvfp4_ptr(blob.as_ptr().add(r * (k / 64) * 36), x.as_ptr(), k)
            };
        }
        let per_row = t0.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "one row GEMV (k={k}): {:.3} us -> {:.2} ns/value ({acc})",
            per_row * 1e6,
            per_row * 1e9 / k as f64
        );
        // a whole expert (3 matrices) with nested parallelism, as the tier does
        // calibration: the same rows split as one flat loop over pairs*rows vs serial
        let t0 = std::time::Instant::now();
        let pairs = 64usize;

        let stride = k / 64 * 36;
        let act: Vec<f32> = (0..pairs * n)
            .into_par_iter()
            .map(|idx| {
                let (_p, j) = (idx / n, idx % n);
                let base = blob.as_ptr() as usize;
                unsafe {
                    kernels_c::gemv_nvfp4_ptr((base + j * stride) as *const u8, x.as_ptr(), k)
                }
            })
            .collect();
        let out: Vec<f32> = (0..pairs * k)
            .into_par_iter()
            .map(|idx| {
                let (p, i) = (idx / k, idx % k);
                let base = blob.as_ptr() as usize;
                unsafe {
                    kernels_c::gemv_nvfp4_ptr(
                        (base + 2 * n * stride + i * (n / 64) * 36) as *const u8,
                        act[p * n..(p + 1) * n].as_ptr(),
                        n,
                    )
                }
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut acc = 0f32;
        for r in 0..2000 {
            acc += unsafe {
                kernels_c::gemv_nvfp4_ptr(blob.as_ptr().add((r % n) * (k / 64) * 36), x.as_ptr(), k)
            };
        }
        let ser = t1.elapsed().as_secs_f64() / 2000.0;
        let total_rows = pairs * 3 * n;
        eprintln!("serial row {ser:.3} us; {total_rows} rows in {dt:.3} s -> {:.1}x on {} threads (acc {acc})", (total_rows as f64 * ser) / dt, rayon::current_num_threads());
        eprintln!("{pairs} experts (3 matrices each) in {dt:.3} s -> {:.3} ms/expert, {:.1} experts/s, out {} ({} threads)", dt * 1e3 / pairs as f64, pairs as f64 / dt, out.len(), rayon::current_num_threads());
    }
    #[test]
    fn nvfp4_moe_zero_copy_bandwidth() {
        let ((_b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n, pairs) = (1536usize, 1536usize, 16usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(5);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let dev_blob = DeviceBuffer::from_bytes(&host).unwrap();
        let x = rng_vec(pairs * k, 1);
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let act = DeviceBuffer::alloc(pairs * n).unwrap();
        let scales = vec![1.0f32; 4 * pairs];
        let d_sc = DeviceBuffer::from_slice(&scales).unwrap();
        for (name, host_side) in [("device", false), ("host", true)] {
            let ptrs: Vec<usize> = if host_side {
                assert_eq!(
                    unsafe { ffi::lk_cuda_host_register(host.as_mut_ptr() as *mut _, host.len()) },
                    0
                );
                vec![host.as_ptr() as usize; pairs]
            } else {
                vec![dev_blob.as_ptr() as usize; pairs]
            };
            let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_ne_bytes()).collect();
            let d_ptrs = DeviceBuffer::from_bytes(&bytes).unwrap();
            let mut ms = 0f32;
            for rep in 0..3 {
                unsafe { ffi::lk_cuda_synchronize() };
                unsafe { ffi::lk_cuda_timer_start() };
                unsafe {
                    ffi::lk_moe_nvfp4_gate_up(
                        dx.as_ptr(),
                        d_ptrs.as_ptr() as *const *const u8,
                        d_sc.as_ptr(),
                        act.as_mut_ptr(),
                        pairs as i32,
                        k as i32,
                        n as i32,
                        10.0,
                    )
                };
                unsafe { ffi::lk_cuda_timer_stop_ms(&mut ms) };
                if rep == 2 {
                    eprintln!(
                        "gate_up {name}: {ms:.3} ms for {} MB ({:.1} GB/s)",
                        pairs * 2 * n * 36 / 1048576,
                        (pairs * 2 * n * 36) as f32 / 1e6 / ms
                    );
                }
            }
            if host_side {
                unsafe {
                    ffi::lk_cuda_stream_synchronize();
                    let _ = ffi::lk_cuda_host_unregister(host.as_mut_ptr() as *mut _);
                }
            }
        }
    }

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
                    block_size: 0,
                    backend: $be,
                    seq_ids: $ids,
                    history: &[],
                    logit_rows: None,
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
                        block_size: 0,
                        backend: $be,
                        seq_ids: &[1],
                        history: &[],
                        logit_rows: None,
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
                    block_size: 0,
                    backend: $b,
                    seq_ids: &[1, 2],
                    history: &[],
                    logit_rows: None,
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
                    block_size: 0,
                    backend: $b,
                    seq_ids: &[1, 2],
                    history: &[],
                    logit_rows: None,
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

    // ------------------------------------------------------------ Hy4-flash ops
    fn hy4_ctx<'a>(
        cu: &'a [i32],
        lens: &'a [i32],
        slots: &'a [i32],
        tables: &'a [i32],
        be: &'a dyn ComputeBackend,
    ) -> ForwardContext<'a> {
        ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: cu,
            slot_mapping: slots,
            seq_lens: lens,
            block_tables: tables,
            max_blocks_per_seq: 16,
            max_seq_len: 64,
            block_size: 0,
            backend: be,
            seq_ids: &[1, 2],
            history: &[],
            logit_rows: None,
        }
    }

    #[test]
    fn mla_minimal() {
        // three cached rows, row p = p + 1 in every dim; a query of ones; the
        // expected output is computed here with the same formula
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (bs, kv_lora, rope, _n_heads) = (4usize, 8usize, 4usize, 1usize);
        let row = kv_lora + rope;
        b.allocate_kv_cache("l", 8, bs, 1, row).unwrap();
        b.load_weight(
            "sinks",
            WeightData::new(
                vec![1],
                QuantType::F32,
                bytes::Bytes::from(0.5f32.to_ne_bytes().to_vec()),
            )
            .unwrap(),
        )
        .unwrap();
        let mut rows = Vec::new();
        for p in 0..3 {
            rows.extend(std::iter::repeat_n(p as f32 + 1.0, row));
        }
        b.kv_write_rows(
            "l",
            &b.host_tensor(3, row, rows.clone()).unwrap(),
            &[0, 1, 2],
        )
        .unwrap();
        let back = b
            .get_floats(&b.kv_read_rows("l", &[0, 1, 2]).unwrap())
            .unwrap();
        assert_eq!(back, rows, "cache round trip");
        let q = vec![1f32; row];
        let k_new = vec![9f32; row];
        let (tq, tk) = (
            up(&b, q.clone(), vec![1, row]),
            up(&b, k_new.clone(), vec![1, row]),
        );
        let (cu, lens, slots) = ([0i32, 1], [3i32], [3i32]);
        let tables: Vec<i32> = (0..16).collect();
        let got = b
            .get_floats(
                &b.mla_attention(
                    &tq,
                    &tk,
                    "l",
                    &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                    kv_lora,
                    16,
                    "sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        // positions 0..=2: scores (p+1)*12/4, the sink 0.5
        let scores: Vec<f32> = (0..3)
            .map(|p| (p as f32 + 1.0) * row as f32 / 4.0)
            .collect();
        let m = scores.iter().copied().fold(f32::MIN, f32::max).max(0.5);
        let den: f32 = scores.iter().map(|s| (s - m).exp()).sum::<f32>() + (0.5f32 - m).exp();
        let exp: Vec<f32> = (0..kv_lora)
            .map(|_d| {
                (0..3)
                    .map(|p| ((scores[p] - m).exp() / den) * (p as f32 + 1.0))
                    .sum()
            })
            .collect();
        let _ = exp;
        eprintln!(
            "minimal got {got:?}\n        exp {:?}",
            (0..kv_lora)
                .map(|_d| (0..3)
                    .map(|p| ((scores[p] - m).exp() / den) * (p as f32 + 1.0))
                    .sum::<f32>())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn mla_attention_matches_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (bs, kv_lora, rope, n_heads) = (4usize, 64usize, 16usize, 4usize);
        let row = kv_lora + rope;
        let (blocks, n_tokens) = (32usize, 5usize);
        b.allocate_kv_cache("l", blocks, bs, 1, row).unwrap();
        cpu.allocate_kv_cache("l", blocks, bs, 1, row).unwrap();
        b.load_weight(
            "sinks",
            WeightData::new(
                vec![n_heads],
                QuantType::F32,
                bytes::Bytes::from(
                    rng_vec(n_heads, 3)
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect::<Vec<u8>>(),
                ),
            )
            .unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            "sinks",
            WeightData::new(
                vec![n_heads],
                QuantType::F32,
                bytes::Bytes::from(
                    rng_vec(n_heads, 3)
                        .iter()
                        .flat_map(|v| v.to_ne_bytes())
                        .collect::<Vec<u8>>(),
                ),
            )
            .unwrap(),
        )
        .unwrap();
        let q = rng_vec(n_tokens * n_heads * row, 8);
        let k = rng_vec(n_tokens * row, 9);
        let (tq, tk) = (
            up(&b, q.clone(), vec![n_tokens, n_heads * row]),
            up(&b, k.clone(), vec![n_tokens, row]),
        );
        let (tq2, tk2) = (
            TensorHandle::matrix(n_tokens, n_heads * row, Arc::new(q)),
            TensorHandle::matrix(n_tokens, row, Arc::new(k)),
        );
        // seq0: 3 new tokens at positions 10..13, seq1: 2 new tokens at 0..2;
        // the block tables are identities, so a position's slot is itself
        let (cu, lens, slots) = ([0i32, 3, 5], [13i32, 2], [10i32, 11, 12, 0, 1]);
        let tables: Vec<i32> = (0..16 * 2).map(|i| i % 16).collect();
        for window in [0usize, 4] {
            let got = b
                .get_floats(
                    &b.mla_attention(
                        &tq,
                        &tk,
                        "l",
                        &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                        kv_lora,
                        192,
                        "sinks",
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.mla_attention(
                        &tq2,
                        &tk2,
                        "l",
                        &hy4_ctx(&cu, &lens, &slots, &tables, &cpu),
                        kv_lora,
                        192,
                        "sinks",
                        window,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            if d >= 1e-4 {
                let per = kv_lora * n_heads;
                for t in 0..n_tokens {
                    let g: Vec<f32> = got[t * per..t * per + 4].to_vec();
                    let e: Vec<f32> = exp[t * per..t * per + 4].to_vec();
                    eprintln!("  t{t} window {window}: got {g:?} exp {e:?}");
                }
            }
            assert!(d < 1e-4, "mla_attention window {window}: {d}");
        }
        // sparse selection: each token attends a fixed list of slots
        let sel: Vec<Vec<i32>> = (0..n_tokens)
            .map(|t| vec![1, 2, 5, 9, 20 + t as i32])
            .collect();
        let got = b
            .get_floats(
                &b.mla_attention(
                    &tq,
                    &tk,
                    "l",
                    &hy4_ctx(&cu, &lens, &slots, &tables, &b),
                    kv_lora,
                    192,
                    "sinks",
                    0,
                    Some(&sel),
                )
                .unwrap(),
            )
            .unwrap();
        let exp = cpu
            .get_floats(
                &cpu.mla_attention(
                    &tq2,
                    &tk2,
                    "l",
                    &hy4_ctx(&cu, &lens, &slots, &tables, &cpu),
                    kv_lora,
                    192,
                    "sinks",
                    0,
                    Some(&sel),
                )
                .unwrap(),
            )
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-4, "mla_attention selected: {d}");
    }

    #[test]
    fn hy4_elementwise_matches_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (r, c) = (7usize, 40usize);
        let x = rng_vec(r * c, 1);
        let y = rng_vec(r * c, 2);
        let bias = rng_vec(c, 3);
        let t = |_be: &dyn ComputeBackend, v: Vec<f32>| -> TensorHandle {
            TensorHandle::matrix(r, c, Arc::new(v))
        };
        let (bx, by) = (up(&b, x.clone(), vec![r, c]), up(&b, y.clone(), vec![r, c]));
        let raw = bytes::Bytes::from(
            bias.iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        b.load_weight(
            "bias",
            WeightData::new(vec![1, c], QuantType::F32, raw.clone()).unwrap(),
        )
        .unwrap();
        cpu.load_weight(
            "bias",
            WeightData::new(vec![c], QuantType::F32, raw).unwrap(),
        )
        .unwrap();
        let check = |name: &str, got: TensorHandle, exp: TensorHandle| {
            let d = maxdiff(&b.get_floats(&got).unwrap(), &cpu.get_floats(&exp).unwrap());
            assert!(d < 1e-6, "{name}: {d}");
        };
        check(
            "rmsnorm_plain",
            b.rmsnorm_plain(&bx, 1e-5).unwrap(),
            cpu.rmsnorm_plain(&t(&b, x.clone()), 1e-5).unwrap(),
        );
        check(
            "concat_cols",
            b.concat_cols(&bx, &by).unwrap(),
            cpu.concat_cols(&t(&b, x.clone()), &t(&b, y.clone()))
                .unwrap(),
        );
        check(
            "add_bias",
            b.add_bias(&bx, "bias").unwrap(),
            cpu.add_bias(&t(&b, x.clone()), "bias").unwrap(),
        );
        check(
            "silu_mul_clamped",
            b.silu_mul_clamped(&bx, &by, 0.5).unwrap(),
            cpu.silu_mul_clamped(&t(&b, x.clone()), &t(&b, y.clone()), 0.5)
                .unwrap(),
        );
        check(
            "silu_mul",
            b.silu_mul_clamped(&bx, &by, 0.0).unwrap(),
            cpu.silu_mul_clamped(&t(&b, x.clone()), &t(&b, y.clone()), 0.0)
                .unwrap(),
        );
        // kv rows
        b.allocate_kv_cache("ix", 8, 4, 1, c).unwrap();
        cpu.allocate_kv_cache("ix", 8, 4, 1, c).unwrap();
        let slots = [3i32, 9, 20];
        let (x3, tx3) = (
            up(&b, x[..3 * c].to_vec(), vec![3, c]),
            t(&b, x[..3 * c].to_vec()),
        );
        b.kv_write_rows("ix", &x3, &slots).unwrap();
        cpu.kv_write_rows("ix", &tx3, &slots).unwrap();
        check(
            "kv_read_rows",
            b.kv_read_rows("ix", &slots).unwrap(),
            cpu.kv_read_rows("ix", &slots).unwrap(),
        );
        check(
            "host_tensor",
            b.host_tensor(r, c, x.clone()).unwrap(),
            cpu.host_tensor(r, c, x.clone()).unwrap(),
        );
    }

    #[test]
    fn nvfp4_gemv_matches_dequant() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (m, k, n) = (3usize, 128usize, 64usize);
        // a random NVFP4 block stream, decoded by the reference dequantizer
        let mut raw = vec![0u8; n * (k / 64) * 36];
        let mut rng = backend_cpu::SmallRng::new(77);
        for v in raw.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                    *sc ^= 1;
                }
            }
        }
        let x = rng_vec(m * k, 5);
        let w = WeightData::new(
            vec![n, k],
            QuantType::Nvfp4,
            bytes::Bytes::from(raw.clone()),
        )
        .unwrap();
        b.load_weight("nv", w.clone()).unwrap();
        let tx = up(&b, x.clone(), vec![m, k]);
        // the dequant kernel against the reference, row by row
        let scratch = DeviceBuffer::alloc(n * k).unwrap();
        let wd = b.weight("nv").unwrap();
        let CudaWeight::Packed { data, .. } = &*wd else {
            panic!("packed")
        };
        check(
            unsafe {
                ffi::lk_dequant_nvfp4(
                    data.as_ptr() as *const u8,
                    scratch.as_mut_ptr(),
                    n as i32,
                    k as i32,
                )
            },
            "dq",
        )
        .unwrap();
        let dq = gguf::dequant::dequantize_weight(&w).unwrap();
        let gdq = scratch.to_vec(n * k).unwrap();
        let d = maxdiff(&gdq, &dq);
        eprintln!(
            "dequant kernel maxdiff {d}; got {:?} exp {:?}",
            &gdq[..8],
            &dq[..8]
        );
        let got = b
            .get_floats(
                &b.linear(&tx, "nv", KernelDispatchProfile::LowLatencySingle)
                    .unwrap(),
            )
            .unwrap();
        let mut exp = vec![0f32; m * n];
        for r in 0..m {
            for o in 0..n {
                exp[r * n + o] = (0..k).map(|i| x[r * k + i] * dq[o * k + i]).sum();
            }
        }
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-2, "nvfp4 gemv: {d}");
        // the GEMM path (m > 4) dequantizes to f32 and tiles
        let m = 6;
        let x = rng_vec(m * k, 6);
        let tx = up(&b, x.clone(), vec![m, k]);
        let got = b
            .get_floats(
                &b.linear(&tx, "nv", KernelDispatchProfile::HighThroughputBatched)
                    .unwrap(),
            )
            .unwrap();
        let mut exp = vec![0f32; m * n];
        for r in 0..m {
            for o in 0..n {
                exp[r * n + o] = (0..k).map(|i| x[r * k + i] * dq[o * k + i]).sum();
            }
        }
        let d = maxdiff(&got, &exp);
        // cuBLAS (CUBLAS_COMPUTE_32F) sums K in a different order than the
        // naive reference; allow fp32 accumulation noise relative to magnitude
        let mag = exp.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
        assert!(d < 1e-5 * mag, "nvfp4 gemm path: {d} (mag {mag})");
    }

    #[test]
    fn nvfp4_tc_fused_expert_matches_cpu() {
        let ((b, _guard), _cpu) = (backend(), backend_cpu::CpuBackend::default());
        // Test both BM=32 (m_e <= 32) and BM=64 (m_e > 32) across non-tile-aligned m_e!
        let (hidden, ffn) = (256usize, 128usize);
        let gu_bytes = ffn * (hidden / 64) * 36;
        let dn_bytes = hidden * (ffn / 64) * 36;
        let blob_bytes = 2 * gu_bytes + dn_bytes;
        let mut raw = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(2026);
        for v in raw.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        // Keep UE4M3 scales bounded (exponent 3..6) so FP16 activations stay well-scaled
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        let wg_dq = gguf::dequant::dequantize_weight(
            &WeightData::new(
                vec![ffn, hidden],
                QuantType::Nvfp4,
                bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
            )
            .unwrap(),
        )
        .unwrap();
        let wu_dq = gguf::dequant::dequantize_weight(
            &WeightData::new(
                vec![ffn, hidden],
                QuantType::Nvfp4,
                bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
            )
            .unwrap(),
        )
        .unwrap();
        let wd_dq = gguf::dequant::dequantize_weight(
            &WeightData::new(
                vec![hidden, ffn],
                QuantType::Nvfp4,
                bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
            )
            .unwrap(),
        )
        .unwrap();
        let d_blob = DeviceBuffer::from_bytes(&raw).unwrap();
        let (s_gate, s_up, s_down, limit) = (0.25f32, 0.30f32, 0.20f32, 7.0f32);
        let scales = [s_gate, s_up, s_down, 0.0f32];

        for &m_e in &[1usize, 7, 17, 32, 33, 64, 73] {
            let m_total = m_e + 11;
            let x = rng_vec(m_total * hidden, 300 + m_e as u64);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_out = DeviceBuffer::zeroed(m_total * hidden).unwrap();
            let pair_tokens: Vec<i32> = (0..m_e).map(|i| ((i * 7 + 3) % m_total) as i32).collect();
            let pair_weights: Vec<f32> = (0..m_e).map(|i| 0.1 + 0.01 * (i as f32)).collect();
            let blobs: [*const c_void; 1] = [d_blob.as_ptr() as *const c_void];
            let is_host: [u8; 1] = [0];
            let exp_first: [i32; 1] = [0];
            let exp_len: [i32; 1] = [m_e as i32];
            check(
                unsafe {
                    ffi::lk_moe_nvfp4_tc_prefill(
                        d_x.as_ptr(),
                        blobs.as_ptr(),
                        is_host.as_ptr(),
                        scales.as_ptr(),
                        exp_first.as_ptr(),
                        exp_len.as_ptr(),
                        1,
                        pair_tokens.as_ptr(),
                        pair_weights.as_ptr(),
                        m_e as i32,
                        hidden as i32,
                        ffn as i32,
                        limit,
                        0,
                        d_out.as_mut_ptr(),
                    )
                },
                "nvfp4 tc fused expert",
            )
            .unwrap();
            let got = d_out.to_vec(m_total * hidden).unwrap();

            let mut exp = vec![0f32; m_total * hidden];
            for pi in 0..m_e {
                let tok = pair_tokens[pi] as usize;
                let wt = pair_weights[pi];
                let mut act = vec![0f32; ffn];
                for j in 0..ffn {
                    let mut g = 0f32;
                    let mut u = 0f32;
                    for c in 0..hidden {
                        let xv = x[tok * hidden + c];
                        g += xv * wg_dq[j * hidden + c];
                        u += xv * wu_dq[j * hidden + c];
                    }
                    g *= s_gate;
                    u *= s_up;
                    if g > limit {
                        g = limit;
                    }
                    u = u.clamp(-limit, limit);
                    act[j] = (g / (1.0 + (-g).exp())) * u;
                }
                for o in 0..hidden {
                    let mut y = 0f32;
                    for j in 0..ffn {
                        y += act[j] * wd_dq[o * ffn + j];
                    }
                    exp[tok * hidden + o] += y * s_down * wt;
                }
            }
            let max_abs = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let d = maxdiff(&got, &exp);
            let rel = d / max_abs;
            assert!(
                rel < 4e-3,
                "nvfp4 tc fused mismatch at m_e={m_e}: maxdiff={d:.4e} max_abs={max_abs:.2} rel={rel:.4e}"
            );
        }

        // Microbenchmark at real Hy4-flash expert shape (hidden=3456, ffn=1536, m_e=64)
        let (rh, rf, rm) = (3456usize, 1536usize, 64usize);
        let r_gu = rf * (rh / 64) * 36;
        let r_dn = rh * (rf / 64) * 36;
        let r_blob = DeviceBuffer::zeroed((2 * r_gu + r_dn) / 4).unwrap();
        let r_x = DeviceBuffer::zeroed(rm * rh).unwrap();
        let r_out = DeviceBuffer::zeroed(rm * rh).unwrap();
        let r_toks: Vec<i32> = (0..rm as i32).collect();
        let r_wts = vec![0.125f32; rm];
        let blobs: [*const c_void; 1] = [r_blob.as_ptr() as *const c_void];
        let is_host: [u8; 1] = [0];
        let exp_first: [i32; 1] = [0];
        let exp_len: [i32; 1] = [rm as i32];
        for _ in 0..5 {
            assert_eq!(
                unsafe {
                    ffi::lk_moe_nvfp4_tc_prefill(
                        r_x.as_ptr(),
                        blobs.as_ptr(),
                        is_host.as_ptr(),
                        scales.as_ptr(),
                        exp_first.as_ptr(),
                        exp_len.as_ptr(),
                        1,
                        r_toks.as_ptr(),
                        r_wts.as_ptr(),
                        rm as i32,
                        rh as i32,
                        rf as i32,
                        limit,
                        0,
                        r_out.as_mut_ptr(),
                    )
                },
                0
            );
        }
        unsafe { ffi::lk_cuda_stream_synchronize() };
        b.timer_start();
        for _ in 0..100 {
            assert_eq!(
                unsafe {
                    ffi::lk_moe_nvfp4_tc_prefill(
                        r_x.as_ptr(),
                        blobs.as_ptr(),
                        is_host.as_ptr(),
                        scales.as_ptr(),
                        exp_first.as_ptr(),
                        exp_len.as_ptr(),
                        1,
                        r_toks.as_ptr(),
                        r_wts.as_ptr(),
                        rm as i32,
                        rh as i32,
                        rf as i32,
                        limit,
                        0,
                        r_out.as_mut_ptr(),
                    )
                },
                0
            );
        }
        let us = b.timer_stop_ms() * 1000.0 / 100.0;
        let bw = (2 * r_gu + r_dn) as f64 / (us as f64 * 1e-6) / 1e9;
        eprintln!(
            "Hy4 NVFP4 TC expert (3456x1536, m_e=64): {us:.1} us/expert ({bw:.1} GB/s effective NVFP4)"
        );
    }

    #[test]
    fn argmax_linear_q8_matches_exact() {
        let (b, _guard) = backend();
        let (rows, cols) = (65536usize, 3072usize);
        let nb = cols / 32;
        let row_bytes = nb * 34;
        let mut raw = vec![0u8; rows * row_bytes];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let scale_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
        for chunk in raw.as_chunks_mut::<34>().0 {
            chunk[0] = scale_f16[0];
            chunk[1] = scale_f16[1];
            for q in &mut chunk[2..] {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *q = ((rng >> 56) as i8) as u8;
            }
        }
        // Plant clear top-1 rows so the test simulates realistic LM logits (z > 4)
        let targets = [17usize, 12345, 44444, 65001];
        let mut x_all = Vec::with_capacity(4 * cols);
        for (ti, &target_row) in targets.iter().enumerate() {
            let xv: Vec<f32> = (0..cols)
                .map(|j| (((j * 13 + ti * 7) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let rb = &mut raw[target_row * row_bytes..(target_row + 1) * row_bytes];
            for blk in 0..nb {
                let d_f16 = gguf::dequant::f32_to_f16(0.04f32).to_le_bytes();
                rb[blk * 34] = d_f16[0];
                rb[blk * 34 + 1] = d_f16[1];
                for j in 0..32 {
                    let s = if xv[blk * 32 + j] >= 0.0 { 40i8 } else { -40i8 };
                    rb[blk * 34 + 2 + j] = s as u8;
                }
            }
            x_all.extend_from_slice(&xv);
        }
        b.load_weight(
            "test_lm_head",
            WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap(),
        )
        .unwrap();

        for m in 1..=4 {
            let tx = up(&b, x_all[..m * cols].to_vec(), vec![m, cols]);
            let logits = b
                .linear(&tx, "test_lm_head", KernelDispatchProfile::LowLatencySingle)
                .unwrap();
            let exact = b.argmax(&logits).unwrap();
            let screened = b
                .argmax_linear(&tx, "test_lm_head", KernelDispatchProfile::LowLatencySingle)
                .unwrap();
            assert_eq!(screened, exact, "m={m} screened mismatch");
        }
        // Speed comparison for m=1
        let tx1 = up(&b, x_all[..cols].to_vec(), vec![1, cols]);
        b.synchronize();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            let l = b
                .linear(
                    &tx1,
                    "test_lm_head",
                    KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap();
            let _ = b.argmax(&l).unwrap();
        }
        let exact_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            let _ = b
                .argmax_linear(
                    &tx1,
                    "test_lm_head",
                    KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap();
        }
        let screen_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
        eprintln!(
            "argmax_linear [65536x3072 Q8_0 m=1]: exact={exact_ms:.3}ms vs screen2={screen_ms:.3}ms ({:.2}x speedup)",
            exact_ms / screen_ms.max(1e-6)
        );
    }

    #[test]
    fn linears_q8_and_q4_multi_m_match_cpu() {
        let (b, _guard) = backend();
        let cpu = backend_cpu::CpuBackend::default();
        let k = 1536usize;
        let shapes = [(576usize, "w0"), (1536, "w1"), (3072, "w2")];
        let mut rng = 0xfeed_face_cafe_beefu64;
        let next_byte = |r: &mut u64| -> u8 {
            *r = r
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*r >> 56) as u8
        };
        for (dtype, suffix, blk_bytes) in [
            (QuantType::Q8_0, "q8", 34usize),
            (QuantType::Q4_0, "q4", 18usize),
        ] {
            let mut names = Vec::new();
            for &(n, tag) in &shapes {
                let name = format!("multi_m_{suffix}_{tag}");
                let nb = k / 32;
                let mut raw = vec![0u8; n * nb * blk_bytes];
                let d_f16 = gguf::dequant::f32_to_f16(0.03f32).to_le_bytes();
                for blk in raw.chunks_exact_mut(blk_bytes) {
                    blk[0] = d_f16[0];
                    blk[1] = d_f16[1];
                    for byte in &mut blk[2..] {
                        *byte = next_byte(&mut rng);
                    }
                }
                let wd = WeightData::new(vec![n, k], dtype, bytes::Bytes::from(raw)).unwrap();
                b.load_weight(&name, wd.clone()).unwrap();
                cpu.load_weight(&name, wd).unwrap();
                names.push(name);
            }
            let pref: Vec<&str> = names.iter().map(String::as_str).collect();
            for m in [
                1usize, 2, 4, 5, 6, 7, 8, 9, 12, 16, 19, 32, 48, 64, 70, 160, 270,
            ] {
                let x = rng_vec(m * k, 700 + m as u64 + blk_bytes as u64);
                let gx = up(&b, x.clone(), vec![m, k]);
                let cx = cpu.host_tensor(m, k, x).unwrap();
                let go = b
                    .linears(&gx, &pref, KernelDispatchProfile::LowLatencySingle)
                    .unwrap();
                let co = cpu
                    .linears(&cx, &pref, KernelDispatchProfile::LowLatencySingle)
                    .unwrap();
                let is_q8_i8_tc =
                    dtype == QuantType::Q8_0 && (7..=256).contains(&m) && !b.no_tc_gemm;
                let is_fp16_tc = ((dtype == QuantType::Q8_0 && m > 256)
                    || (dtype == QuantType::Q4_0 && m >= 32))
                    && !b.no_tc_gemm;
                for (i, (gt, ct)) in go.iter().zip(co.iter()).enumerate() {
                    let gv = b.get_floats(gt).unwrap();
                    let cv = cpu.get_floats(ct).unwrap();
                    let diff = maxdiff(&gv, &cv);
                    if is_q8_i8_tc {
                        let scale = cv.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                        let rel = diff / scale;
                        assert!(
                            rel < 1e-2,
                            "linears {suffix} INT8 TC m={m} mat={i}: maxdiff={diff:.3e} rel={rel:.3e}"
                        );
                    } else if is_fp16_tc {
                        let scale = cv.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                        let rel = diff / scale;
                        assert!(
                            rel < 3e-3,
                            "linears {suffix} FP16 TC m={m} mat={i}: maxdiff={diff:.3e} rel={rel:.3e}"
                        );
                    } else {
                        assert!(
                            diff < 2e-3,
                            "linears {suffix} m={m} mat={i}: maxdiff={diff:.3e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hy4_fused_pre_post_and_mul_sigmoid_match_cpu() {
        let (b, _guard) = backend();
        let cpu = backend_cpu::CpuBackend::default();
        let (hc, n) = (4usize, 3072usize);
        let cols = hc * n;
        let eps = 1e-6f32;
        let load_f32 = |name: &str, shape: Vec<usize>, v: Vec<f32>| {
            let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(name, wd.clone()).unwrap();
            cpu.load_weight(name, wd).unwrap();
        };
        load_f32("t_hc_fn", vec![2 * hc, cols], rng_vec(2 * hc * cols, 41));
        load_f32("t_hc_pre", vec![hc], rng_vec(hc, 42));
        load_f32("t_hc_post", vec![hc], rng_vec(hc, 43));
        load_f32("t_norm", vec![n], rng_vec(n, 44));
        load_f32("t_post_norm", vec![n], rng_vec(n, 45));

        for t in [1usize, 3, 6, 8] {
            let x = rng_vec(t * cols, 50 + t as u64);
            let gx = up(&b, x.clone(), vec![t, cols]);
            let cx = cpu.host_tensor(t, cols, x).unwrap();

            // 1. hy4_hc_pre_norm vs CPU generic (rmsnorm_plain -> linear -> gates -> sum -> rmsnorm)
            let (g_cur, g_post) = b
                .hy4_hc_pre_norm(
                    &gx,
                    "t_hc_fn",
                    "t_hc_pre",
                    "t_hc_post",
                    "t_norm",
                    0.15,
                    0.25,
                    hc,
                    2.0,
                    1e-4,
                    eps,
                    KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap()
                .expect("cuda fused hc_pre_norm");
            let c_flat = cpu.reshape(&cx, t, cols).unwrap();
            let c_normed = cpu.rmsnorm_plain(&c_flat, eps).unwrap();
            let c_mix = cpu
                .linear(
                    &c_normed,
                    "t_hc_fn",
                    KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap();
            let (c_pr, c_po) = cpu.split_cols(&c_mix, hc).unwrap();
            let c_pre = cpu
                .add_scalar(
                    &cpu.sigmoid(
                        &cpu.add_bias(&cpu.scale(&c_pr, 0.15).unwrap(), "t_hc_pre")
                            .unwrap(),
                    )
                    .unwrap(),
                    1e-4,
                )
                .unwrap();
            let c_post = cpu
                .add_scalar(
                    &cpu.scale(
                        &cpu.sigmoid(
                            &cpu.add_bias(&cpu.scale(&c_po, 0.25).unwrap(), "t_hc_post")
                                .unwrap(),
                        )
                        .unwrap(),
                        2.0,
                    )
                    .unwrap(),
                    1e-4,
                )
                .unwrap();
            let c_cur = cpu
                .scale(
                    &cpu.group_mean(&cpu.mul_group_scale(&cx, &c_pre, hc).unwrap(), hc)
                        .unwrap(),
                    hc as f32,
                )
                .unwrap();
            let c_cur = cpu.rmsnorm(&c_cur, "t_norm", eps).unwrap();
            assert!(
                maxdiff(
                    &b.get_floats(&g_cur).unwrap(),
                    &cpu.get_floats(&c_cur).unwrap()
                ) < 1e-4,
                "hc_pre_norm cur mismatch at t={t}"
            );
            assert!(
                maxdiff(
                    &b.get_floats(&g_post).unwrap(),
                    &cpu.get_floats(&c_post).unwrap()
                ) < 1e-5,
                "hc_pre_norm post mismatch at t={t}"
            );

            // 2. hy4_add_rmsnorm_hc_post (both b=None and b=Some)
            let a = rng_vec(t * n, 80 + t as u64);
            let bv = rng_vec(t * n, 90 + t as u64);
            let ga = up(&b, a.clone(), vec![t, n]);
            let gb = up(&b, bv.clone(), vec![t, n]);
            let ca = cpu.host_tensor(t, n, a).unwrap();
            let cb = cpu.host_tensor(t, n, bv).unwrap();
            for with_b in [false, true] {
                let g_out = b
                    .hy4_add_rmsnorm_hc_post(
                        &ga,
                        if with_b { Some(&gb) } else { None },
                        "t_post_norm",
                        eps,
                        &gx,
                        &g_post,
                        hc,
                    )
                    .unwrap();
                let c_out = cpu
                    .hy4_add_rmsnorm_hc_post(
                        &ca,
                        if with_b { Some(&cb) } else { None },
                        "t_post_norm",
                        eps,
                        &cx,
                        &c_post,
                        hc,
                    )
                    .unwrap();
                assert!(
                    maxdiff(
                        &b.get_floats(&g_out).unwrap(),
                        &cpu.get_floats(&c_out).unwrap()
                    ) < 1e-4,
                    "hy4_add_rmsnorm_hc_post mismatch at t={t} with_b={with_b}"
                );
            }

            // 3. mul_sigmoid
            let g_ms = b.mul_sigmoid(&ga, &gb).unwrap();
            let c_ms = cpu.mul_sigmoid(&ca, &cb).unwrap();
            assert!(
                maxdiff(
                    &b.get_floats(&g_ms).unwrap(),
                    &cpu.get_floats(&c_ms).unwrap()
                ) < 1e-5,
                "mul_sigmoid mismatch at t={t}"
            );
        }
    }

    #[test]
    fn cuda_mxfp4_and_iq_quant_match_cpu() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(b) = CudaBackend::new(CudaOptions {
            packed: true,
            ..Default::default()
        }) else {
            return;
        };
        let rows = 32usize;
        let cols = 512usize;
        let types = [
            QuantType::Mxfp4,
            QuantType::Iq4Nl,
            QuantType::Q5K,
            QuantType::Q6K,
            QuantType::Iq2Xxs,
            QuantType::Iq2Xs,
            QuantType::Iq2S,
            QuantType::Iq3Xxs,
            QuantType::Iq3S,
            QuantType::Iq1S,
            QuantType::Iq1M,
        ];
        for (idx, qt) in types.into_iter().enumerate() {
            let bs = qt.block_size();
            let bpb = qt.bytes_per_block().unwrap();
            let nblocks = rows * (cols / bs);
            let mut raw = vec![0u8; nblocks * bpb];
            let mut s = 0x517cc1b727220a95u64 ^ ((idx as u64 + 1) * 0x9e3779b97f4a7c15);
            for byte in raw.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *byte = (s >> 33) as u8;
            }
            // Keep scales finite and well-conditioned for FP16 TC GEMM testing
            match qt {
                QuantType::Mxfp4 => {
                    for blk in raw.chunks_mut(bpb) {
                        blk[0] = 120 + (blk[0] & 0x0f);
                    }
                }
                QuantType::Q6K => {
                    for blk in raw.chunks_mut(bpb) {
                        blk[208] = 0x00;
                        blk[209] = 0x34; // d = 0.25
                    }
                }
                QuantType::Iq1M => {
                    for blk in raw.chunks_mut(bpb) {
                        // Put moderate f16 d (~0.25 -> 0x3400) in high nibbles of sc[0..4]
                        blk[49] &= 0x0f;
                        blk[51] &= 0x0f;
                        blk[53] = (blk[53] & 0x0f) | 0x40;
                        blk[55] = (blk[55] & 0x0f) | 0x30;
                    }
                }
                QuantType::Q5K => {
                    for blk in raw.chunks_mut(bpb) {
                        blk[0] = 0x00;
                        blk[1] = 0x34;
                        blk[2] = 0x00;
                        blk[3] = 0x30;
                    }
                }
                _ => {
                    for blk in raw.chunks_mut(bpb) {
                        blk[0] = 0x00;
                        blk[1] = 0x34; // d = 0.25
                    }
                }
            }
            let mut ref_w = vec![0f32; rows * cols];
            gguf::dequant::dequantize_into(qt, &raw, &mut ref_w).unwrap();

            // 1. Direct GPU dequant matches gguf::dequant bit-closely
            let d_raw = DeviceBuffer::from_bytes(&raw).unwrap();
            let d_out = DeviceBuffer::alloc(rows * cols).unwrap();
            check(
                unsafe {
                    ffi::lk_cuda_dequant_rows(
                        gguf_dtype_id(qt),
                        d_raw.as_ptr() as *const u8,
                        d_out.as_mut_ptr(),
                        rows as i32,
                        cols as i32,
                    )
                },
                "test dequant",
            )
            .unwrap();
            let gpu_w = d_out.to_vec(rows * cols).unwrap();
            let dq_err = maxdiff(&gpu_w, &ref_w);
            assert!(dq_err < 1e-5, "{qt}: dequant maxdiff={dq_err}");

            // 2. Linear matmul across m=1 (decode GEMV), m=3 (multi-row GEMV), and m=20 (FP16 TC GEMM)
            let name = format!("test_quant_{idx}");
            b.load_weight(
                &name,
                WeightData::new(vec![rows, cols], qt, bytes::Bytes::from(raw)).unwrap(),
            )
            .unwrap();
            for m in [1usize, 3, 20] {
                let x: Vec<f32> = (0..m * cols)
                    .map(|i| ((i as f32) * 0.019 + 0.1).sin() * 0.25)
                    .collect();
                let mut ref_y = vec![0f32; m * rows];
                for t in 0..m {
                    for r in 0..rows {
                        let mut acc = 0f32;
                        for c in 0..cols {
                            acc += x[t * cols + c] * ref_w[r * cols + c];
                        }
                        ref_y[t * rows + r] = acc;
                    }
                }
                let gx = b.host_tensor(m, cols, x).unwrap();
                let gy = b
                    .linear(&gx, &name, KernelDispatchProfile::HighThroughputBatched)
                    .unwrap();
                let got_y = b.get_floats(&gy).unwrap();
                let max_ref = ref_y.iter().fold(1.0f32, |a, v| a.max(v.abs()));
                let err = maxdiff(&got_y, &ref_y) / max_ref;
                let tol = if m >= 16 { 5e-3 } else { 1e-4 };
                assert!(err < tol, "{qt} m={m}: rel err {err} >= {tol}");
            }
        }
    }

    #[test]
    fn cuda_stq_pair1_matches_cpu() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(b) = CudaBackend::new(CudaOptions {
            packed: true,
            ..Default::default()
        }) else {
            return;
        };
        let (n_embd, n_ff) = (256usize, 128usize);
        let mut s = 0x5A5A_1234_9999_0001u64;
        let mut next_u8 = || -> u8 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };
        for (eid, (gu_r, up_r, d_r)) in [(0u8, 4u8, 12u8), (5u8, 12u8, 20u8)]
            .into_iter()
            .enumerate()
        {
            let gu_n = gguf::stq::stq_pair1_n(gu_r) as u8;
            let up_n = gguf::stq::stq_pair1_n(up_r) as u8;
            let d_n = gguf::stq::stq_pair1_n(d_r) as u8;
            let g_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, gu_r);
            let u_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, up_r);
            let d_b = gguf::stq::stq_pair1_trellis_bytes(n_embd, n_ff, d_r);
            let total = gguf::stq::stq_pair1_expert_blob_bytes(n_embd, n_ff, gu_r, up_r, d_r);
            let mut blob = vec![0u8; total];
            for byte in &mut blob[..g_b + u_b + d_b] {
                *byte = next_u8();
            }
            for (i, ch) in blob[g_b + u_b + d_b..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let sign = if i % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let v = sign * (0.04 + 0.01 * ((i % 7) as f32));
                ch.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
            }
            let blob_bytes = bytes::Bytes::from(blob.clone());
            let prefix = format!("blk.{eid}.experts");
            let ep = format!("{prefix}.0");
            b.load_weight(
                &format!("{ep}.gate"),
                WeightData::new(
                    vec![n_ff, n_embd],
                    QuantType::StqPair1(gu_n),
                    blob_bytes.slice(0..g_b),
                )
                .unwrap(),
            )
            .unwrap();
            b.load_weight(
                &format!("{ep}.up"),
                WeightData::new(
                    vec![n_ff, n_embd],
                    QuantType::StqPair1(up_n),
                    blob_bytes.slice(g_b..g_b + u_b),
                )
                .unwrap(),
            )
            .unwrap();
            b.load_weight(
                &format!("{ep}.down"),
                WeightData::new(
                    vec![n_embd, n_ff],
                    QuantType::StqPair1(d_n),
                    blob_bytes.slice(g_b + u_b..g_b + u_b + d_b),
                )
                .unwrap(),
            )
            .unwrap();
            b.load_weight(
                &format!("{ep}.blob"),
                WeightData::new(vec![1, total], QuantType::E4M3, blob_bytes).unwrap(),
            )
            .unwrap();
            let ones: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
            b.load_weight(
                &format!("{ep}.scales"),
                WeightData::new(vec![4], QuantType::F32, bytes::Bytes::from(ones)).unwrap(),
            )
            .unwrap();

            for m in [1usize, 4, 20] {
                let x: Vec<f32> = (0..m * n_embd)
                    .map(|i| ((i as f32) * 0.053 + 0.1).sin() * 0.35)
                    .collect();
                let mut ref_out = vec![0f32; m * n_embd];
                gguf::stq::stq_pair1_expert_ref(
                    &blob,
                    gu_r,
                    up_r,
                    d_r,
                    &x,
                    m,
                    n_embd,
                    n_ff,
                    10.0,
                    &mut ref_out,
                );
                let gx = b.host_tensor(m, n_embd, x).unwrap();
                let ids = vec![0u32; m];
                let wts = vec![1.0f32; m];
                let gy = b
                    .moe_blob(
                        &gx,
                        &prefix,
                        &ids,
                        &wts,
                        10.0,
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let got = b.get_floats(&gy).unwrap();
                let max_ref = ref_out.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
                let rel = maxdiff(&got, &ref_out) / max_ref;
                let tol = if m >= 16 { 5e-3 } else { 5e-4 };
                eprintln!("cuda stq pair1 ({gu_r},{up_r},{d_r}) m={m:2}: rel={rel:.3e}");
                assert!(
                    rel < tol,
                    "cuda stq pair1 ({gu_r},{up_r},{d_r}) m={m}: rel={rel:.3e} >= {tol}"
                );
            }
        }
    }

    #[test]
    fn mla_int8_and_swa_ring_match_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        let (kv_lora, rope, heads) = (512usize, 64usize, 32usize);
        let row_len = kv_lora + rope;
        let (bs, nb) = (16usize, 32usize); // 512 slots
        let sinks = rng_vec(heads, 701);
        let load_f32 = |name: &str, shape: Vec<usize>, v: &[f32]| {
            let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(name, wd.clone()).unwrap();
            cpu.load_weight(name, wd).unwrap();
        };
        load_f32("sinks", vec![heads], &sinks);
        b.allocate_kv_cache("blk.0.attn", nb, bs, 1, row_len)
            .unwrap();
        cpu.allocate_kv_cache("blk.0.attn", nb, bs, 1, row_len)
            .unwrap();
        // SWA ring layer with window=32, ring_cap=96
        b.allocate_kv_cache_window("blk.1.attn", nb, bs, 1, row_len, 32, 96)
            .unwrap();
        cpu.allocate_kv_cache("blk.1.attn", nb, bs, 1, row_len)
            .unwrap();

        // Multi-chunk prefill (23, 37, 45 -> 105 tokens) + decode steps across 2 concurrent seqs
        let tables_2: Vec<i32> = (0..16).chain(16..32).collect();
        let mut lens = [0usize, 0usize];
        let chunks = [
            (23usize, 19usize),
            (37, 41),
            (45, 50),
            (1, 1),
            (1, 1),
            (3, 2),
        ];
        for (step_i, &(n0, n1)) in chunks.iter().enumerate() {
            let n_tok = n0 + n1;
            let mut slots = Vec::with_capacity(n_tok);
            for j in 0..n0 {
                let p = lens[0] + j;
                slots.push(tables_2[p / bs] * bs as i32 + (p % bs) as i32);
            }
            for j in 0..n1 {
                let p = lens[1] + j;
                slots.push(tables_2[16 + p / bs] * bs as i32 + (p % bs) as i32);
            }
            lens[0] += n0;
            lens[1] += n1;
            let cu = [0i32, n0 as i32, n_tok as i32];
            let sl = [lens[0] as i32, lens[1] as i32];
            let seq_ids = [100u64, 200u64];
            let qv = rng_vec(n_tok * heads * row_len, 1000 + step_i as u64);
            let kv = rng_vec(n_tok * row_len, 2000 + step_i as u64);
            let gq = up(&b, qv.clone(), vec![n_tok, heads * row_len]);
            let gk = up(&b, kv.clone(), vec![n_tok, row_len]);
            let cq = cpu.host_tensor(n_tok, heads * row_len, qv).unwrap();
            let ck = cpu.host_tensor(n_tok, row_len, kv).unwrap();
            let gctx = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &tables_2,
                max_blocks_per_seq: 16,
                max_seq_len: lens[0].max(lens[1]),
                block_size: bs,
                backend: &b,
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: None,
            };
            let cctx = ForwardContext {
                backend: &cpu,
                ..gctx
            };
            // 1. Paged INT8 MLA (full context)
            let go = b
                .mla_attention(
                    &gq,
                    &gk,
                    "blk.0.attn",
                    &gctx,
                    kv_lora,
                    192,
                    "sinks",
                    0,
                    None,
                )
                .unwrap();
            let co = cpu
                .mla_attention(
                    &cq,
                    &ck,
                    "blk.0.attn",
                    &cctx,
                    kv_lora,
                    192,
                    "sinks",
                    0,
                    None,
                )
                .unwrap();
            let d_full = maxdiff(&b.get_floats(&go).unwrap(), &cpu.get_floats(&co).unwrap());
            assert!(d_full < 5e-4, "INT8 MLA full step {step_i} diff {d_full}");

            // 2. SWA Ring INT8 MLA (window=32, wrapping past ring_cap=96!)
            let go_r = b
                .mla_attention(
                    &gq,
                    &gk,
                    "blk.1.attn",
                    &gctx,
                    kv_lora,
                    192,
                    "sinks",
                    32,
                    None,
                )
                .unwrap();
            let co_r = cpu
                .mla_attention(
                    &cq,
                    &ck,
                    "blk.1.attn",
                    &cctx,
                    kv_lora,
                    192,
                    "sinks",
                    32,
                    None,
                )
                .unwrap();
            let d_ring = maxdiff(
                &b.get_floats(&go_r).unwrap(),
                &cpu.get_floats(&co_r).unwrap(),
            );
            assert!(
                d_ring < 5e-4,
                "INT8 MLA SWA ring step {step_i} diff {d_ring}"
            );
        }
        // Release seq 100 and reuse ring slot for seq 300
        b.reset_recurrent_state(100);
        // Test DFly2 read-only MLA over the INT8 target KV cache!
        let (bsz, width) = (2usize, 6usize);
        let t_dfly = bsz * width;
        let dq = rng_vec(t_dfly * heads * row_len, 4001);
        let dkb = rng_vec(t_dfly * row_len, 4002);
        let g_dq = up(&b, dq.clone(), vec![t_dfly, heads * row_len]);
        let g_dkb = up(&b, dkb.clone(), vec![t_dfly, row_len]);
        let pref = [lens[0] as i32, lens[1] as i32];
        let sinks_w = b.weight("sinks").unwrap();
        let CudaWeight::F32 { data: sinks_d, .. } = &*sinks_w else {
            unreachable!()
        };
        let layer = b.kv.read().unwrap().get("blk.0.attn").unwrap().clone();
        let d_pref = b.host_input_i32(&pref).unwrap();
        let d_tab = b.host_input_i32(&tables_2).unwrap();
        let d_out = DeviceBuffer::alloc(t_dfly * heads * kv_lora).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_dfly_mla_attention(
                    b.buf(&g_dq).unwrap().as_ptr(),
                    layer.k.as_ptr() as *const c_void,
                    layer.storage.mla_mode_id(),
                    b.buf(&g_dkb).unwrap().as_ptr(),
                    sinks_d.as_ptr(),
                    d_pref.as_ptr() as *const i32,
                    d_tab.as_ptr() as *const i32,
                    16,
                    bs as i32,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    (lens[0].max(lens[1]) + width) as i32,
                    bsz as i32,
                    width as i32,
                    heads as i32,
                    1.0 / (192.0f32).sqrt(),
                    d_out.as_mut_ptr(),
                )
            },
            0
        );
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let g_dfly = d_out.to_vec(t_dfly * heads * kv_lora).unwrap();
        // Compare against CPU reference over the exact same INT8-quantized target cache
        let all_slots: Vec<i32> = (0..(nb * bs) as i32).collect();
        let cpu_k = cpu
            .get_floats(&cpu.kv_read_rows("blk.0.attn", &all_slots).unwrap())
            .unwrap();
        let sinks_v = rng_vec(heads, 701);
        let scale = 1.0 / (192.0f32).sqrt();
        let mut c_dfly = vec![0f32; t_dfly * heads * kv_lora];
        for bi in 0..bsz {
            let np = pref[bi] as usize;
            let tab = &tables_2[bi * 16..(bi + 1) * 16];
            for r in 0..width {
                let t = bi * width + r;
                for h in 0..heads {
                    let qrow = &dq[(t * heads + h) * row_len..(t * heads + h + 1) * row_len];
                    let mut sc = Vec::with_capacity(np + r + 1);
                    for i in 0..np {
                        let s = tab[i / bs] as usize * bs + (i % bs);
                        let kr = &cpu_k[s * row_len..(s + 1) * row_len];
                        let dot: f32 = qrow.iter().zip(kr).map(|(a, c)| a * c).sum();
                        sc.push(dot * scale);
                    }
                    for j in 0..=r {
                        let kr = &dkb[(bi * width + j) * row_len..(bi * width + j + 1) * row_len];
                        let dot: f32 = qrow.iter().zip(kr).map(|(a, c)| a * c).sum();
                        sc.push(dot * scale);
                    }
                    let mx = sc.iter().copied().fold(sinks_v[h], f32::max);
                    let mut denom = (sinks_v[h] - mx).exp();
                    let exps: Vec<f32> = sc
                        .iter()
                        .map(|&v| {
                            let e = (v - mx).exp();
                            denom += e;
                            e
                        })
                        .collect();
                    let o = &mut c_dfly[(t * heads + h) * kv_lora..(t * heads + h + 1) * kv_lora];
                    for (i, &e) in exps.iter().enumerate() {
                        let p = e / denom;
                        let vr = if i < np {
                            let s = tab[i / bs] as usize * bs + (i % bs);
                            &cpu_k[s * row_len..s * row_len + kv_lora]
                        } else {
                            let j = i - np;
                            &dkb[(bi * width + j) * row_len..(bi * width + j) * row_len + kv_lora]
                        };
                        for d in 0..kv_lora {
                            o[d] += p * vr[d];
                        }
                    }
                }
            }
        }
        let d_dfly = maxdiff(&g_dfly, &c_dfly);
        eprintln!("mla_int8 + swa_ring + dfly_int8: dfly maxdiff={d_dfly:.3e}");
        assert!(d_dfly < 5e-4, "DFly2 INT8 MLA diff {d_dfly}");
        b.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
    }

    #[test]
    fn hy4_idx_paged_262k_matches_cpu() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (kpool, idx_dim, rope_dim, heads) = (4usize, 128usize, 64usize, 4usize);
        let theta = 10000.0f32;
        let eps = 1e-6f32;
        let bs = 16usize;

        // Part A: Multi-chunk unaligned prefill + decode + speculative verify + rollback!
        let nb = 64usize;
        b.allocate_kv_cache("blk.3.attn", nb, bs, 1, 576).unwrap();
        let ape = rng_vec(kpool * idx_dim, 5001);
        let norm_w = rng_vec(idx_dim, 5002);
        let load_f32 = |name: &str, shape: Vec<usize>, v: &[f32]| {
            let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(name, wd.clone()).unwrap();
            cpu.load_weight(name, wd).unwrap();
        };
        load_f32("idx_ape", vec![kpool, idx_dim], &ape);
        load_f32("idx_norm", vec![idx_dim], &norm_w);

        // Use a non-trivial permuted block table to verify paged addressing!
        let table: Vec<i32> = (0..nb as i32).rev().collect();
        let total_toks = 120usize;
        let true_vg = rng_vec(total_toks * 2 * idx_dim, 5003);

        // Feed chunks [7, 11, 19], then run a fake speculative verify of 6 tokens at pos=37
        // that gets rolled back to pos=38 (1 accepted, 5 rejected), then feed true remaining tokens!
        let feed_step = |start: usize, vg_slice: &[f32]| {
            let n = vg_slice.len() / (2 * idx_dim);
            let kv_len = start + n;
            let positions: Vec<u32> = (start as u32..kv_len as u32).collect();
            let slots: Vec<i32> = (start..kv_len)
                .map(|p| table[p / bs] * bs as i32 + (p % bs) as i32)
                .collect();
            let cu = [0i32, n as i32];
            let sl = [kv_len as i32];
            let seq_ids = [77u64];
            let g_vg = up(&b, vg_slice.to_vec(), vec![n, 2 * idx_dim]);
            let ctx = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu,
                slot_mapping: &slots,
                seq_lens: &sl,
                block_tables: &table,
                max_blocks_per_seq: nb,
                max_seq_len: kv_len,
                block_size: bs,
                backend: &b,
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: None,
            };
            assert!(b
                .hy4_indexer_update_pools(
                    "blk.3.attn",
                    &g_vg,
                    &positions,
                    &ctx,
                    "idx_ape",
                    "idx_norm",
                    kpool,
                    idx_dim,
                    rope_dim,
                    theta,
                    eps,
                )
                .unwrap());
        };

        feed_step(0, &true_vg[0..7 * 2 * idx_dim]);
        feed_step(7, &true_vg[7 * 2 * idx_dim..18 * 2 * idx_dim]);
        feed_step(18, &true_vg[18 * 2 * idx_dim..37 * 2 * idx_dim]);
        // Speculative verify of 6 tokens at pos=37..43 where token 37 matches true_vg[37]
        // and tokens 38..43 are bogus garbage that will be rolled back!
        let mut bogus = true_vg[37 * 2 * idx_dim..38 * 2 * idx_dim].to_vec();
        bogus.extend_from_slice(&rng_vec(5 * 2 * idx_dim, 9999));
        feed_step(37, &bogus);
        // Rollback to pos=38: feed true tokens 38, 39, 40 one by one, then 41..120 in a chunk!
        feed_step(38, &true_vg[38 * 2 * idx_dim..39 * 2 * idx_dim]);
        feed_step(39, &true_vg[39 * 2 * idx_dim..40 * 2 * idx_dim]);
        feed_step(40, &true_vg[40 * 2 * idx_dim..41 * 2 * idx_dim]);
        feed_step(41, &true_vg[41 * 2 * idx_dim..total_toks * 2 * idx_dim]);

        // Now run paged top-K for 3 query tokens at ranks 117, 118, 119 (29 visible pools, keep 11)
        let iq_v = rng_vec(3 * heads * idx_dim, 5010);
        let w_v = rng_vec(3 * heads, 5011);
        let g_iq = up(&b, iq_v.clone(), vec![3, heads * idx_dim]);
        let g_w = up(&b, w_v.clone(), vec![3, heads]);
        let cu_q = [0i32, 3];
        let sl_q = [total_toks as i32];
        let slots_q = [0i32, 1, 2];
        let ctx_q = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            cu_seqlens_q: &cu_q,
            slot_mapping: &slots_q,
            seq_lens: &sl_q,
            block_tables: &table,
            max_blocks_per_seq: nb,
            max_seq_len: total_toks,
            block_size: bs,
            backend: &b,
            seq_ids: &[77u64],
            history: &[],
            logit_rows: None,
        };
        let keep = 11usize;
        let gpu_top = b
            .hy4_indexer_paged_topk(
                "blk.3.attn",
                &g_iq,
                &g_w,
                &ctx_q,
                kpool,
                heads,
                idx_dim,
                keep,
            )
            .unwrap()
            .unwrap();

        // Verify GPU-resident pool->cell expansion (`hy4_indexer_paged_select_device`)
        // matches host expansion of `gpu_top` bit-for-bit!
        let gpu_dev_cells = b
            .hy4_indexer_paged_select_device(
                "blk.3.attn",
                &g_iq,
                &g_w,
                &ctx_q,
                kpool,
                heads,
                idx_dim,
                keep,
                (keep + 1) * kpool,
                Some(&[0, 1, 2]),
            )
            .unwrap()
            .unwrap();
        assert_eq!(gpu_dev_cells.len(), 3);
        for ti in 0..3 {
            let rank = total_toks - 3 + ti;
            let group = rank / kpool;
            let mut host_cells: Vec<i32> = Vec::new();
            for &g in &gpu_top[ti] {
                let base_pos = g * kpool;
                let blk = ctx_q.block_tables[base_pos / bs] * bs as i32;
                let off = (base_pos % bs) as i32;
                for m in 0..kpool as i32 {
                    host_cells.push(blk + off + m);
                }
            }
            for m in 0..kpool {
                let rm = group * kpool + m;
                if rm <= rank {
                    host_cells.push(ctx_q.block_tables[rm / bs] * bs as i32 + (rm % bs) as i32);
                }
            }
            assert_eq!(
                gpu_dev_cells[ti], host_cells,
                "GPU-expanded cells diverged from host expansion for token {ti}"
            );
        }
        assert!(b
            .pending_mla_sel
            .lock()
            .unwrap()
            .remove("blk.3.attn")
            .is_some());

        // Exact CPU reference over `true_vg` (FP16-rounded pooled keys to isolate selection logic)
        let n_pools = total_toks / kpool;
        let mut ref_pooled = vec![0f32; n_pools * idx_dim];
        for g in 0..n_pools {
            let mut row = vec![0f32; idx_dim];
            for c in 0..idx_dim {
                let mut ls = [0f32; 4];
                let mut mx = f32::NEG_INFINITY;
                for m in 0..kpool {
                    let r = (g * kpool + m) * 2 * idx_dim;
                    ls[m] = true_vg[r + idx_dim + c] + ape[m * idx_dim + c];
                    mx = mx.max(ls[m]);
                }
                let mut sum = 0f32;
                for v_ls in ls.iter_mut().take(kpool) {
                    *v_ls = (*v_ls - mx).exp();
                    sum += *v_ls;
                }
                let mut v = 0f32;
                for (m, &v_ls) in ls.iter().enumerate().take(kpool) {
                    let r = (g * kpool + m) * 2 * idx_dim;
                    v += (v_ls / sum) * true_vg[r + c];
                }
                row[c] = v;
            }
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
            for c in 0..idx_dim {
                row[c] = row[c] * inv * norm_w[c];
            }
            let front = idx_dim - rope_dim;
            for i in 0..rope_dim / 2 {
                let freq = theta.powf(-2.0 * i as f32 / rope_dim as f32);
                let ang = (g * kpool) as f32 * freq;
                let (s, c) = ang.sin_cos();
                let x0 = row[front + 2 * i];
                let x1 = row[front + 2 * i + 1];
                row[front + 2 * i] = x0 * c - x1 * s;
                row[front + 2 * i + 1] = x0 * s + x1 * c;
            }
            ref_pooled[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&row);
        }
        for ti in 0..3 {
            let vis = (total_toks - 3 + ti) / kpool;
            let mut scored: Vec<(f32, usize)> = (0..vis)
                .map(|g| {
                    let mut s = 0f32;
                    for h in 0..heads {
                        let qo = (ti * heads + h) * idx_dim;
                        let po = g * idx_dim;
                        let dot: f32 = (0..idx_dim)
                            .map(|d| iq_v[qo + d] * ref_pooled[po + d])
                            .sum();
                        if dot > 0.0 {
                            s += w_v[ti * heads + h] * dot;
                        }
                    }
                    (s, g)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut expected: Vec<usize> = scored.iter().take(keep).map(|&(_, g)| g).collect();
            let mut got = gpu_top[ti].clone();
            expected.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got, expected,
                "incremental paged indexer mismatch at ti={ti}"
            );
        }

        // Part B: 262,144-token scale benchmark (65,536 pools, 16,384 blocks) + exactness check!
        let n_blocks_262k = 16384usize;
        let pools_262k = n_blocks_262k * 4; // 65,536 pools = 262,144 tokens!
        let tab_262k: Vec<i32> = (0..n_blocks_262k as i32).collect();
        let mut h_pool_f16 = vec![0u16; pools_262k * idx_dim];
        let mut rng = backend_cpu::SmallRng::new(777);
        for v in h_pool_f16.iter_mut() {
            // Simple f16 values in [-1, 1]
            let sign = ((rng.next_u64() & 1) as u16) << 15;
            let exp = (11 + (rng.next_u64() % 5) as u16) << 10; // 2^-4 .. 2^0
            let mant = (rng.next_u64() & 0x3ff) as u16;
            *v = sign | exp | mant;
        }
        let pool_bytes = unsafe {
            std::slice::from_raw_parts(h_pool_f16.as_ptr() as *const u8, h_pool_f16.len() * 2)
        };
        let d_pool = DeviceBuffer::from_bytes(pool_bytes).unwrap();
        let iq1 = rng_vec(heads * idx_dim, 8888);
        let w1 = rng_vec(heads, 8889);
        let g_iq1 = up(&b, iq1.clone(), vec![1, heads * idx_dim]);
        let g_w1 = up(&b, w1.clone(), vec![1, heads]);
        let d_tseq = b.host_input_i32(&[0]).unwrap();
        let d_tvis = b.host_input_i32(&[pools_262k as i32]).unwrap();
        let d_tab = b.host_input_i32(&tab_262k).unwrap();
        let keep_262k = 511usize;
        let d_out = DeviceBuffer::alloc(keep_262k + 1).unwrap();
        // Warmup + timed 20 iters
        for _ in 0..3 {
            assert_eq!(
                unsafe {
                    ffi::lk_hy4_idx_paged_topk(
                        b.buf(&g_iq1).unwrap().as_ptr(),
                        b.buf(&g_w1).unwrap().as_ptr(),
                        d_pool.as_ptr() as *const c_void,
                        d_tseq.as_ptr() as *const i32,
                        d_tvis.as_ptr() as *const i32,
                        d_tab.as_ptr() as *const i32,
                        n_blocks_262k as i32,
                        4,
                        1,
                        heads as i32,
                        idx_dim as i32,
                        keep_262k as i32,
                        pools_262k as i32,
                        d_out.as_mut_ptr() as *mut i32,
                        (d_out.as_mut_ptr() as *mut i32).add(keep_262k),
                    )
                },
                0
            );
        }
        unsafe { ffi::lk_cuda_stream_synchronize() };
        b.timer_start();
        for _ in 0..20 {
            assert_eq!(
                unsafe {
                    ffi::lk_hy4_idx_paged_topk(
                        b.buf(&g_iq1).unwrap().as_ptr(),
                        b.buf(&g_w1).unwrap().as_ptr(),
                        d_pool.as_ptr() as *const c_void,
                        d_tseq.as_ptr() as *const i32,
                        d_tvis.as_ptr() as *const i32,
                        d_tab.as_ptr() as *const i32,
                        n_blocks_262k as i32,
                        4,
                        1,
                        heads as i32,
                        idx_dim as i32,
                        keep_262k as i32,
                        pools_262k as i32,
                        d_out.as_mut_ptr() as *mut i32,
                        (d_out.as_mut_ptr() as *mut i32).add(keep_262k),
                    )
                },
                0
            );
        }
        let ms = b.timer_stop_ms() / 20.0;
        let mut h_out = vec![0i32; keep_262k + 1];
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_out.as_mut_ptr() as *mut c_void,
                    d_out.as_ptr() as *const c_void,
                    h_out.len() * 4,
                )
            },
            0
        );
        assert_eq!(h_out[keep_262k] as usize, keep_262k);
        // Verify GPU top-511 at 262k context matches CPU reference!
        let mut cpu_sc: Vec<(f32, usize)> = (0..pools_262k)
            .map(|g| {
                let mut s = 0f32;
                let base = g * idx_dim;
                for (h, &wh) in w1.iter().enumerate().take(heads) {
                    let qo = h * idx_dim;
                    let mut dot = 0f32;
                    for d in 0..idx_dim {
                        dot += iq1[qo + d] * gguf::dequant::f16_to_f32(h_pool_f16[base + d]);
                    }
                    if dot > 0.0 {
                        s += wh * dot;
                    }
                }
                (s, g)
            })
            .collect();
        cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let cpu_set: std::collections::HashSet<usize> =
            cpu_sc.iter().take(keep_262k).map(|&(_, g)| g).collect();
        let gpu_set: std::collections::HashSet<usize> =
            h_out[..keep_262k].iter().map(|&g| g as usize).collect();
        let overlap = cpu_set.intersection(&gpu_set).count();
        eprintln!(
            "262k paged indexer (65,536 pools, top-511): {ms:.3} ms/layer (12 layers = {:.2} ms), overlap={overlap}/{keep_262k}",
            ms * 12.0
        );
        assert!(
            overlap >= keep_262k - 2,
            "262k paged indexer overlap too low: {overlap}/{keep_262k}"
        );

        // Part C: Tensor Core Q16 sparse indexer (`k_hy4_idx_paged_score_tc_q16`, n_tokens >= 16)
        // Test 37 queries across 2 sequences (non-multiple of 16 Q, non-multiple of 64 pools = 270,
        // mix of vis <= keep and vis > keep) against exact FP32 CPU reference.
        let nq_tc = 37usize;
        let keep_tc = 32usize;
        let max_vis_tc = 270usize;
        let iq_tc = rng_vec(nq_tc * heads * idx_dim, 9101);
        let w_tc = rng_vec(nq_tc * heads, 9102);
        let g_iq_tc = up(&b, iq_tc.clone(), vec![nq_tc, heads * idx_dim]);
        let g_w_tc = up(&b, w_tc.clone(), vec![nq_tc, heads]);
        // Two sequences: seq 0 has 21 tokens (vis 20..260), seq 1 has 16 tokens (vis 255..270)
        // Block table maps seq 0 -> blocks 0..68, seq 1 -> blocks 100..168 (distinct pools!)
        let max_blk_tc = 70usize;
        let mut tab_tc = vec![0i32; 2 * max_blk_tc];
        for i in 0..max_blk_tc {
            tab_tc[i] = i as i32;
            tab_tc[max_blk_tc + i] = (100 + i) as i32;
        }
        let mut tseq_tc = Vec::with_capacity(nq_tc);
        let mut tvis_tc = Vec::with_capacity(nq_tc);
        for q in 0..nq_tc {
            if q < 21 {
                tseq_tc.push(0i32);
                tvis_tc.push((20 + q * 12) as i32);
            } else {
                tseq_tc.push(1i32);
                tvis_tc.push((255 + (q - 21)) as i32);
            }
        }
        let d_tseq_tc = b.host_input_i32(&tseq_tc).unwrap();
        let d_tvis_tc = b.host_input_i32(&tvis_tc).unwrap();
        let d_tab_tc = b.host_input_i32(&tab_tc).unwrap();
        let d_out_tc = DeviceBuffer::alloc(nq_tc * keep_tc).unwrap();
        let d_cnt_tc = DeviceBuffer::alloc(nq_tc).unwrap();
        assert_eq!(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    b.buf(&g_iq_tc).unwrap().as_ptr(),
                    b.buf(&g_w_tc).unwrap().as_ptr(),
                    d_pool.as_ptr() as *const c_void,
                    d_tseq_tc.as_ptr() as *const i32,
                    d_tvis_tc.as_ptr() as *const i32,
                    d_tab_tc.as_ptr() as *const i32,
                    max_blk_tc as i32,
                    4,
                    nq_tc as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_tc as i32,
                    max_vis_tc as i32,
                    d_out_tc.as_mut_ptr() as *mut i32,
                    d_cnt_tc.as_mut_ptr() as *mut i32,
                )
            },
            0
        );
        unsafe { ffi::lk_cuda_stream_synchronize() };
        let mut h_out_tc = vec![0i32; nq_tc * keep_tc];
        let mut h_cnt_tc = vec![0i32; nq_tc];
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_out_tc.as_mut_ptr() as *mut c_void,
                    d_out_tc.as_ptr() as *const c_void,
                    h_out_tc.len() * 4,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_cnt_tc.as_mut_ptr() as *mut c_void,
                    d_cnt_tc.as_ptr() as *const c_void,
                    h_cnt_tc.len() * 4,
                )
            },
            0
        );
        for q in 0..nq_tc {
            let seq = tseq_tc[q] as usize;
            let vis = tvis_tc[q] as usize;
            let expected_cnt = vis.min(keep_tc);
            assert_eq!(
                h_cnt_tc[q] as usize, expected_cnt,
                "TC indexer count mismatch at q={q}"
            );
            if vis <= keep_tc {
                let got: Vec<usize> = h_out_tc[q * keep_tc..q * keep_tc + expected_cnt]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                let exp: Vec<usize> = (0..vis).collect();
                assert_eq!(got, exp, "TC indexer passthrough mismatch at q={q}");
            } else {
                let mut cpu_sc: Vec<(f32, usize)> = (0..vis)
                    .map(|g| {
                        let blk = tab_tc[seq * max_blk_tc + g / 4] as usize;
                        let pslot = blk * 4 + (g % 4);
                        let base = pslot * idx_dim;
                        let mut s = 0f32;
                        for h in 0..heads {
                            let qo = (q * heads + h) * idx_dim;
                            let mut dot = 0f32;
                            for d in 0..idx_dim {
                                dot +=
                                    iq_tc[qo + d] * gguf::dequant::f16_to_f32(h_pool_f16[base + d]);
                            }
                            if dot > 0.0 {
                                s += w_tc[q * heads + h] * dot;
                            }
                        }
                        (s, g)
                    })
                    .collect();
                cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let cpu_set: std::collections::HashSet<usize> =
                    cpu_sc.iter().take(keep_tc).map(|&(_, g)| g).collect();
                let gpu_set: std::collections::HashSet<usize> = h_out_tc
                    [q * keep_tc..q * keep_tc + keep_tc]
                    .iter()
                    .map(|&g| g as usize)
                    .collect();
                let ov = cpu_set.intersection(&gpu_set).count();
                assert!(
                    ov >= keep_tc - 1,
                    "TC indexer Q16 overlap too low at q={q} (seq={seq}, vis={vis}): {ov}/{keep_tc}"
                );
            }
        }
        b.reset_recurrent_state(77);
    }

    #[test]
    fn std_kv_i8_matches_cpu() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
        let cpu = backend_cpu::CpuBackend::default();
        gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

        let (bs, num_blocks) = (16usize, 16usize);
        let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
        let lp = "model.layers.3.self_attn";
        gpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();
        cpu.allocate_kv_cache(lp, num_blocks, bs, n_kv, hd).unwrap();

        let tables: Vec<i32> = (0..8).rev().collect(); // permuted page table
        let mut seed = 0x1357_2468_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
        };
        let mut cur_len = 0usize;
        for &chunk in &[23usize, 19, 1, 1, 1, 3, 1] {
            let qv: Vec<f32> = (0..chunk * n_heads * hd).map(|_| next_f()).collect();
            let kv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
            let vv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
            let slots: Vec<i32> = (0..chunk)
                .map(|j| {
                    let p = cur_len + j;
                    tables[p / bs] * bs as i32 + (p % bs) as i32
                })
                .collect();
            cur_len += chunk;
            let cu = [0i32, chunk as i32];
            let lens = [cur_len as i32];
            let sids = [42u64];
            let ctx_g = engine_core::ForwardContext {
                backend: &gpu,
                profile: engine_core::KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                seq_lens: &lens,
                slot_mapping: &slots,
                block_tables: &tables,
                max_blocks_per_seq: tables.len(),
                max_seq_len: cur_len,
                block_size: bs,
                seq_ids: &sids,
                history: &[],
                logit_rows: None,
            };
            let ctx_c = engine_core::ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let g_q = gpu.host_tensor(chunk, n_heads * hd, qv.clone()).unwrap();
            let g_k = gpu.host_tensor(chunk, n_kv * hd, kv.clone()).unwrap();
            let g_v = gpu.host_tensor(chunk, n_kv * hd, vv.clone()).unwrap();
            let c_q = cpu.host_tensor(chunk, n_heads * hd, qv).unwrap();
            let c_k = cpu.host_tensor(chunk, n_kv * hd, kv).unwrap();
            let c_v = cpu.host_tensor(chunk, n_kv * hd, vv).unwrap();
            let go = gpu
                .get_floats(&gpu.attention(&g_q, &g_k, &g_v, lp, &ctx_g).unwrap())
                .unwrap();
            let co = cpu
                .get_floats(&cpu.attention(&c_q, &c_k, &c_v, lp, &ctx_c).unwrap())
                .unwrap();
            let max_d = go
                .iter()
                .zip(&co)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_d < 5e-5,
                "StdInt8 attention mismatch at chunk={chunk} len={cur_len}: max_d={max_d}"
            );
        }
    }

    #[test]
    fn qwen4_qsa_262k_matches_cpu() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = CudaBackend::new(CudaOptions::default()).unwrap();
        let cpu = backend_cpu::CpuBackend::default();
        gpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

        let (bs, kpool, top_k) = (16usize, 4usize, 32usize);
        let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
        let (idx_heads, idx_dim, rot_dim) = (4usize, 128usize, 64usize);
        let (theta, eps) = (1e7f32, 1e-6f32);
        let lp = "model.layers.3.self_attn";
        let knorm_name = "model.layers.3.self_attn.indexer.k_norm";
        let mut seed = 0x2468_ace0_1357_9bdfu64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
        };
        let knorm: Vec<f32> = (0..idx_dim).map(|_| 0.8 + 0.4 * next_f()).collect();
        let knorm_bytes: Vec<u8> = knorm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wd = engine_core::WeightData::new(
            vec![idx_dim],
            engine_core::QuantType::F32,
            bytes::Bytes::from(knorm_bytes),
        )
        .unwrap();
        gpu.load_weight(knorm_name, wd.clone()).unwrap();
        cpu.load_weight(knorm_name, wd).unwrap();
        gpu.allocate_kv_cache(lp, 16, bs, n_kv, hd).unwrap();
        cpu.allocate_kv_cache(lp, 16, bs, n_kv, hd).unwrap();

        // Part A: Multi-chunk unaligned prefill crossing top_k=32 + single-token decode + rollback
        let tables: Vec<i32> = (0..16).rev().collect();
        let mut cur_len = 0usize;
        for &chunk in &[19usize, 27, 1, 1, 1, 1, 3, 1] {
            let qv: Vec<f32> = (0..chunk * n_heads * hd).map(|_| next_f()).collect();
            let kv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
            let vv: Vec<f32> = (0..chunk * n_kv * hd).map(|_| next_f()).collect();
            let qiv: Vec<f32> = (0..chunk * idx_heads * idx_dim).map(|_| next_f()).collect();
            let krv: Vec<f32> = (0..chunk * idx_dim).map(|_| next_f()).collect();
            let positions: Vec<u32> = (0..chunk).map(|j| (cur_len + j) as u32).collect();
            let slots: Vec<i32> = (0..chunk)
                .map(|j| {
                    let p = cur_len + j;
                    tables[p / bs] * bs as i32 + (p % bs) as i32
                })
                .collect();
            cur_len += chunk;
            let cu = [0i32, chunk as i32];
            let lens = [cur_len as i32];
            let sids = [99u64];
            let ctx_g = engine_core::ForwardContext {
                backend: &gpu,
                profile: engine_core::KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                seq_lens: &lens,
                slot_mapping: &slots,
                block_tables: &tables,
                max_blocks_per_seq: tables.len(),
                max_seq_len: cur_len,
                block_size: bs,
                seq_ids: &sids,
                history: &[],
                logit_rows: None,
            };
            let ctx_c = engine_core::ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let go = gpu
                .get_floats(
                    &gpu.attention_qsa(
                        &gpu.host_tensor(chunk, n_heads * hd, qv.clone()).unwrap(),
                        &gpu.host_tensor(chunk, n_kv * hd, kv.clone()).unwrap(),
                        &gpu.host_tensor(chunk, n_kv * hd, vv.clone()).unwrap(),
                        &gpu.host_tensor(chunk, idx_heads * idx_dim, qiv.clone())
                            .unwrap(),
                        &gpu.host_tensor(chunk, idx_dim, krv.clone()).unwrap(),
                        lp,
                        knorm_name,
                        &positions,
                        &ctx_g,
                        kpool,
                        top_k,
                        theta,
                        rot_dim,
                        eps,
                    )
                    .unwrap(),
                )
                .unwrap();
            let co = cpu
                .get_floats(
                    &cpu.attention_qsa(
                        &cpu.host_tensor(chunk, n_heads * hd, qv).unwrap(),
                        &cpu.host_tensor(chunk, n_kv * hd, kv).unwrap(),
                        &cpu.host_tensor(chunk, n_kv * hd, vv).unwrap(),
                        &cpu.host_tensor(chunk, idx_heads * idx_dim, qiv).unwrap(),
                        &cpu.host_tensor(chunk, idx_dim, krv).unwrap(),
                        lp,
                        knorm_name,
                        &positions,
                        &ctx_c,
                        kpool,
                        top_k,
                        theta,
                        rot_dim,
                        eps,
                    )
                    .unwrap(),
                )
                .unwrap();
            let max_d = go
                .iter()
                .zip(&co)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_d < 1e-4,
                "QSA mismatch at chunk={chunk} len={cur_len}: max_d={max_d}"
            );
        }
        gpu.reset_recurrent_state(99);

        // Part B: 262,144-token scale benchmark (65,536 INT8+FP16-scale pools, top_k = 2048 -> keep 512 pools)
        let n_blocks_262k = 16384usize;
        let pools_262k = n_blocks_262k * (bs / kpool);
        let top_k_262k = 2048usize;
        let max_sel_262k = top_k_262k + kpool - 1;
        let pool_stride = (idx_dim + 2).div_ceil(4) * 4;
        let mut h_pooled_i8 = vec![0u8; pools_262k * pool_stride];
        let mut h_pooled_deq = vec![0f32; pools_262k * idx_dim];
        for p in 0..pools_262k {
            let mut row = vec![0f32; idx_dim];
            let mut amax = 0f32;
            for v in &mut row {
                *v = next_f() * 0.5;
                amax = amax.max(v.abs());
            }
            let scale = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let bits = scale.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (bits >> 13) & 0x3ff;
            let scale_f16: u16 = if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7bff
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            };
            let scale_rt = gguf::dequant::f16_to_f32(scale_f16);
            let dst = &mut h_pooled_i8[p * pool_stride..p * pool_stride + pool_stride];
            for d in 0..idx_dim {
                let q = (row[d] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[d] = q as u8;
                h_pooled_deq[p * idx_dim + d] = q as f32 * scale_rt;
            }
            dst[idx_dim..idx_dim + 2].copy_from_slice(&scale_f16.to_le_bytes());
        }
        let d_pooled = DeviceBuffer::from_bytes(&h_pooled_i8).unwrap();
        let q1: Vec<f32> = (0..idx_heads * idx_dim).map(|_| next_f()).collect();
        let d_q1 = DeviceBuffer::from_slice(&q1).unwrap();
        let h_tbl: Vec<i32> = (0..n_blocks_262k as i32).collect();
        let d_tbl = DeviceBuffer::from_bytes(unsafe {
            std::slice::from_raw_parts(h_tbl.as_ptr() as *const u8, h_tbl.len() * 4)
        })
        .unwrap();
        let d_cu = DeviceBuffer::from_bytes(unsafe {
            std::slice::from_raw_parts([0i32, 1i32].as_ptr() as *const u8, 8)
        })
        .unwrap();
        let kv_len_262k = (n_blocks_262k * bs) as i32;
        let d_lens = DeviceBuffer::from_bytes(&kv_len_262k.to_le_bytes()).unwrap();
        let d_scores = DeviceBuffer::alloc(pools_262k).unwrap();
        let d_sel = DeviceBuffer::alloc(max_sel_262k).unwrap();
        let d_nsel = DeviceBuffer::alloc(1).unwrap();
        // Warmup + timed 20 runs
        for _ in 0..3 {
            assert_eq!(
                unsafe {
                    ffi::lk_qsa_select_cells(
                        d_q1.as_ptr(),
                        d_pooled.as_ptr() as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tbl.as_ptr() as *const i32,
                        n_blocks_262k as i32,
                        bs as i32,
                        kpool as i32,
                        idx_heads as i32,
                        idx_dim as i32,
                        top_k_262k as i32,
                        0,
                        1,
                        pools_262k as i32,
                        d_scores.as_mut_ptr() as *mut u32,
                        pools_262k as i32,
                        d_sel.as_mut_ptr() as *mut i32,
                        d_nsel.as_mut_ptr() as *mut i32,
                        max_sel_262k as i32,
                    )
                },
                0
            );
        }
        gpu.timer_start();
        for _ in 0..20 {
            assert_eq!(
                unsafe {
                    ffi::lk_qsa_select_cells(
                        d_q1.as_ptr(),
                        d_pooled.as_ptr() as *const c_void,
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tbl.as_ptr() as *const i32,
                        n_blocks_262k as i32,
                        bs as i32,
                        kpool as i32,
                        idx_heads as i32,
                        idx_dim as i32,
                        top_k_262k as i32,
                        0,
                        1,
                        pools_262k as i32,
                        d_scores.as_mut_ptr() as *mut u32,
                        pools_262k as i32,
                        d_sel.as_mut_ptr() as *mut i32,
                        d_nsel.as_mut_ptr() as *mut i32,
                        max_sel_262k as i32,
                    )
                },
                0
            );
        }
        let ms = gpu.timer_stop_ms() / 20.0;
        let mut h_sel = vec![0i32; max_sel_262k];
        let mut h_nsel = [0i32; 1];
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_sel.as_mut_ptr() as *mut c_void,
                    d_sel.as_ptr() as *const c_void,
                    h_sel.len() * 4,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                ffi::lk_cuda_memcpy_d2h(
                    h_nsel.as_mut_ptr() as *mut c_void,
                    d_nsel.as_ptr() as *const c_void,
                    4,
                )
            },
            0
        );
        assert_eq!(h_nsel[0] as usize, top_k_262k);
        let mut cpu_sc: Vec<(f32, usize)> = (0..pools_262k)
            .map(|p| {
                let mut s = 0f32;
                let base = p * idx_dim;
                for h in 0..idx_heads {
                    let qo = h * idx_dim;
                    let mut dot = 0f32;
                    for d in 0..idx_dim {
                        dot += q1[qo + d] * h_pooled_deq[base + d];
                    }
                    if dot > 0.0 {
                        s += dot;
                    }
                }
                (s, p)
            })
            .collect();
        cpu_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let cpu_cells: std::collections::HashSet<usize> = cpu_sc
            .iter()
            .take(top_k_262k / kpool)
            .flat_map(|&(_, p)| (0..kpool).map(move |m| p * kpool + m))
            .collect();
        let gpu_cells: std::collections::HashSet<usize> =
            h_sel[..top_k_262k].iter().map(|&s| s as usize).collect();
        let overlap = cpu_cells.intersection(&gpu_cells).count();
        eprintln!(
            "Qwen4 262k QSA select (65,536 pools, top-2048): {ms:.3} ms/layer (10 layers = {:.2} ms), overlap={overlap}/{top_k_262k}",
            ms * 10.0
        );
        assert_eq!(
            overlap, top_k_262k,
            "Qwen4 262k QSA exact cell overlap mismatch: {overlap}/{top_k_262k}"
        );
    }

    #[test]
    fn gpu_batch_sampler_matches_exact_distributions_and_edge_cases() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(be) = CudaBackend::new(CudaOptions::default()) else {
            return;
        };
        let vocab = 120_832usize;
        let rows = 6usize;
        let mut data = vec![-20.0f32; rows * vocab];
        // Row 0: greedy exact argmax at 42_123
        data[42_123] = 9.5;
        data[100] = 9.4;
        // Row 1: tie-break picks lowest index (77 vs 99_999)
        data[vocab + 77] = 5.0;
        data[vocab + 99_999] = 5.0;
        // Row 2: top_p=0.9 over 4 sharp peaks {10: 6.0, 20: 5.5, 30: 5.0, 40: 1.0}
        data[2 * vocab + 10] = 6.0;
        data[2 * vocab + 20] = 5.5;
        data[2 * vocab + 30] = 5.0;
        data[2 * vocab + 40] = 1.0;
        // Row 3: top_k=2 must ONLY ever pick from {500, 600}
        data[3 * vocab + 500] = 8.0;
        data[3 * vocab + 600] = 7.9;
        data[3 * vocab + 700] = 7.8;
        // Row 4: plain temp=0.7 over 2 peaks {1000, 2000}
        data[4 * vocab + 1000] = 10.0;
        data[4 * vocab + 2000] = 10.0;
        // Row 5: ultra-flat uniform distribution with top_p=0.95 (exercises exact fallback!)
        for j in 0..vocab {
            data[5 * vocab + j] = 0.0;
        }
        let logits = be.host_tensor(rows, vocab, data).unwrap();
        let params = vec![
            SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                seed: Some(12345),
                ..Default::default()
            },
            SamplingParams {
                temperature: 1.0,
                top_k: 2,
                top_p: 1.0,
                seed: Some(67890),
                ..Default::default()
            },
            SamplingParams {
                temperature: 0.7,
                top_p: 1.0,
                seed: Some(11111),
                ..Default::default()
            },
            SamplingParams {
                temperature: 1.0,
                top_p: 0.95,
                seed: Some(22222),
                ..Default::default()
            },
        ];
        let picks1 = be.sample_next_tokens(&logits, rows, &params).unwrap();
        let picks2 = be.sample_next_tokens(&logits, rows, &params).unwrap();
        assert_eq!(
            picks1, picks2,
            "seeded GPU batch sampling must be deterministic"
        );
        assert_eq!(picks1[0], 42_123);
        assert_eq!(picks1[1], 77);
        assert!(
            matches!(picks1[2], 10 | 20 | 30),
            "top_p=0.9 row2 picked unexpected {}",
            picks1[2]
        );
        assert!(
            matches!(picks1[3], 500 | 600),
            "top_k=2 row3 picked unexpected {}",
            picks1[3]
        );
        assert!(
            matches!(picks1[4], 1000 | 2000),
            "plain temp row4 picked unexpected {}",
            picks1[4]
        );
        assert!((picks1[5] as usize) < vocab);

        // Statistical check on Row 2 (temp=0.7, top_p=0.9) and Row 4 (Gumbel-max temp=0.7)
        // Verify empirical frequencies match exact softmax over 1000 seeds (catches Gumbel sign bugs!).
        let mut r2_counts = [0usize; 4];
        let mut r4_counts = [0usize; 2];
        // Also test asymmetric 2-peak distribution for Gumbel sign bug: logits [10.0, 9.0] at T=0.7
        // P(0) = 1 / (1 + exp(-1/0.7)) = 0.8067, P(1) = 0.1933
        let mut asym = vec![-30.0f32; vocab];
        asym[11] = 10.0;
        asym[22] = 9.0;
        let t_asym = be.host_tensor(1, vocab, asym).unwrap();
        let mut asym_0 = 0usize;
        let mut asym_1 = 0usize;
        for s in 1..=400u64 {
            let p_row = vec![
                SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    seed: Some(s * 97 + 1),
                    ..Default::default()
                };
                1
            ];
            let r2_slice = be.gather_rows(&logits, &[2]).unwrap();
            let t2 = be.sample_next_tokens(&r2_slice, 1, &p_row).unwrap()[0];
            match t2 {
                10 => r2_counts[0] += 1,
                20 => r2_counts[1] += 1,
                30 => r2_counts[2] += 1,
                _ => r2_counts[3] += 1,
            }
            let p_plain = vec![SamplingParams {
                temperature: 0.7,
                top_p: 1.0,
                seed: Some(s * 131 + 7),
                ..Default::default()
            }];
            let t4 = be.sample_next_tokens(&t_asym, 1, &p_plain).unwrap()[0];
            if t4 == 11 {
                asym_0 += 1;
            } else if t4 == 22 {
                asym_1 += 1;
            }
            let r4_slice = be.gather_rows(&logits, &[4]).unwrap();
            let eq = be.sample_next_tokens(&r4_slice, 1, &p_plain).unwrap()[0];
            if eq == 1000 {
                r4_counts[0] += 1;
            } else if eq == 2000 {
                r4_counts[1] += 1;
            }
        }
        assert_eq!(r2_counts[3], 0, "top_p=0.9 leaked excluded tail token");
        assert!(
            r2_counts[0] > r2_counts[1] && r2_counts[1] > r2_counts[2],
            "top_p ordering mismatch: {r2_counts:?}"
        );
        // Expected asym_0 ≈ 323 / 400 (0.807)
        assert!(
            (280..=365).contains(&asym_0) && (35..=120).contains(&asym_1),
            "Gumbel-max distribution mismatch: asym_0={asym_0}, asym_1={asym_1}"
        );
        assert!(
            (150..=250).contains(&r4_counts[0]),
            "Symmetric Gumbel-max mismatch: {r4_counts:?}"
        );
    }

    #[test]
    fn cpu_moe_ring_doorbell_matches_gpu() {
        let (b, _guard) = backend();
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        let mut rng = backend_cpu::SmallRng::new(777);
        for _ in 0..8 {
            let mut host = vec![0u8; blob_bytes];
            for v in host.iter_mut() {
                *v = rng.next_u64() as u8;
            }
            for chunk in host.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    *sc = 0x18 + (*sc & 0x1f);
                }
            }
            blobs.push(host);
        }
        let dev_blobs: Vec<DeviceBuffer> = blobs
            .iter()
            .map(|h| DeviceBuffer::from_bytes(h).unwrap())
            .collect();
        let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
        for &(n_exp, m) in &[(1usize, 1usize), (2, 2), (3, 4), (4, 6), (8, 6)] {
            let x = rng_vec(m * k, 900 + (n_exp * 17 + m) as u64);
            let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
            let mut gpu = GpuPairs::default();
            let mut mems: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
            for e in 0..n_exp {
                let n_tok = 1 + (e % m);
                for t in 0..n_tok {
                    let tok = (e + t) % m;
                    let w = 0.18 + 0.02 * ((e + t) as f32);
                    gpu.push(tok, w, dev_blobs[e].as_ptr() as usize, &sc);
                    mems[e].push((tok, w));
                }
            }
            let mut ref_buf = DeviceBuffer::zeroed(m * k).unwrap();
            b.launch_moe_kernels(&dx, &gpu, &mut ref_buf, m, k, 10.0)
                .unwrap();
            let ref_out = ref_buf.to_vec(m * k).unwrap();

            let mut slot = 0i32;
            let mut h_out: *mut f32 = std::ptr::null_mut();
            let mut h_flag: *mut u32 = std::ptr::null_mut();
            let mut seq = 0u32;
            assert_eq!(
                unsafe {
                    ffi::lk_cpu_moe_ring_acquire(
                        (m * k) as i32,
                        &mut slot,
                        &mut h_out,
                        &mut h_flag,
                        &mut seq,
                    )
                },
                0
            );
            let got_buf = DeviceBuffer::zeroed(m * k).unwrap();
            let jobs_iter =
                (0..n_exp).map(|e| (blobs[e].as_ptr() as usize, sc, mems[e].as_slice()));
            let handle = unsafe {
                cpu_pool::NumaExpertPool::global().dispatch_flat_into(
                    &x,
                    jobs_iter,
                    m,
                    k,
                    n,
                    10.0,
                    Some(h_out),
                    Some((h_flag, seq)),
                )
            };
            assert_eq!(
                unsafe {
                    ffi::lk_cpu_moe_ring_wait_and_add(
                        slot,
                        seq,
                        got_buf.as_mut_ptr(),
                        (m * k) as i32,
                    )
                },
                0
            );
            let us = handle.wait_done();
            let got_out = got_buf.to_vec(m * k).unwrap();
            let mse: f32 = ref_out
                .iter()
                .zip(got_out.iter())
                .map(|(a, c)| (a - c) * (a - c))
                .sum::<f32>()
                / ref_out.len() as f32;
            let rms_ref: f32 =
                (ref_out.iter().map(|v| v * v).sum::<f32>() / ref_out.len() as f32).sqrt();
            let rel_rmse = mse.sqrt() / rms_ref.max(1e-6);
            let gb = (n_exp as f64) * (blob_bytes as f64) / 1e9;
            let gbps = gb / ((us.max(1) as f64) / 1e6);
            eprintln!(
                "cpu_ring n_exp={n_exp} m={m}: {us:4} us ({gbps:5.1} GB/s), rel_rmse={rel_rmse:.3e}"
            );
            assert!(
                rel_rmse < 1.2e-2,
                "cpu_ring n_exp={n_exp} m={m} rel_rmse {rel_rmse:.3e} exceeds 1.2e-2"
            );
        }
    }

    #[test]
    fn q4_0_dp4a_and_mla_q8_match_exact() {
        let (b, _guard) = backend();
        let cpu = backend_cpu::CpuBackend::default();
        // 1. Q4_0 dp4a single & multi vs exact FP32
        let (k, n0, n1) = (3072usize, 8192usize, 8192usize);
        let nb = k / 32;
        let mut rng = backend_cpu::SmallRng::new(2026);
        let make_q4 = |n: usize, r: &mut backend_cpu::SmallRng| -> Vec<u8> {
            let mut raw = vec![0u8; n * nb * 18];
            let d_f16 = gguf::dequant::f32_to_f16(0.03f32).to_le_bytes();
            for blk in raw.as_chunks_mut::<18>().0 {
                blk[0] = d_f16[0];
                blk[1] = d_f16[1];
                for byte in &mut blk[2..] {
                    *byte = r.next_u64() as u8;
                }
            }
            raw
        };
        let w0 = DeviceBuffer::from_bytes(&make_q4(n0, &mut rng)).unwrap();
        let w1 = DeviceBuffer::from_bytes(&make_q4(n1, &mut rng)).unwrap();
        for m in [2usize, 4, 6] {
            let x = rng_vec(m * k, 500 + m as u64);
            let dx = DeviceBuffer::from_slice(&x).unwrap();
            let out_fp0 = DeviceBuffer::alloc(m * n0).unwrap();
            let out_dp0 = DeviceBuffer::alloc(m * n0).unwrap();
            let out_mf0 = DeviceBuffer::alloc(m * n0).unwrap();
            let out_mf1 = DeviceBuffer::alloc(m * n1).unwrap();
            let out_md0 = DeviceBuffer::alloc(m * n0).unwrap();
            let out_md1 = DeviceBuffer::alloc(m * n1).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_gemv_q4_0(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        out_fp0.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n0 as i32,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_dp4a(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        out_dp0.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n0 as i32,
                    )
                },
                0
            );
            let fp = out_fp0.to_vec(m * n0).unwrap();
            let dp = out_dp0.to_vec(m * n0).unwrap();
            let rms = (fp.iter().map(|v| v * v).sum::<f32>() / fp.len() as f32).sqrt();
            let rmse = (fp
                .iter()
                .zip(dp.iter())
                .map(|(a, c)| (a - c) * (a - c))
                .sum::<f32>()
                / fp.len() as f32)
                .sqrt();
            assert!(
                rmse / rms < 1.5e-2,
                "q4_0 dp4a m={m} rel_rmse={}",
                rmse / rms
            );

            assert_eq!(
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_m(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        w1.as_ptr() as *const u8,
                        std::ptr::null(),
                        std::ptr::null(),
                        out_mf0.as_mut_ptr(),
                        out_mf1.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        n0 as i32,
                        n1 as i32,
                        0,
                        0,
                        2,
                        m as i32,
                        k as i32,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                        dx.as_ptr(),
                        w0.as_ptr() as *const u8,
                        w1.as_ptr() as *const u8,
                        std::ptr::null(),
                        std::ptr::null(),
                        out_md0.as_mut_ptr(),
                        out_md1.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        n0 as i32,
                        n1 as i32,
                        0,
                        0,
                        2,
                        m as i32,
                        k as i32,
                    )
                },
                0
            );
            let mfp = out_mf1.to_vec(m * n1).unwrap();
            let mdp = out_md1.to_vec(m * n1).unwrap();
            let rms1 = (mfp.iter().map(|v| v * v).sum::<f32>() / mfp.len() as f32).sqrt();
            let rmse1 = (mfp
                .iter()
                .zip(mdp.iter())
                .map(|(a, c)| (a - c) * (a - c))
                .sum::<f32>()
                / mfp.len() as f32)
                .sqrt();
            assert!(
                rmse1 / rms1 < 1.5e-2,
                "q4_0 multi dp4a m={m} rel_rmse={}",
                rmse1 / rms1
            );
            // Timing comparison at m=6
            if m == 6 {
                b.synchronize();
                b.timer_start();
                for _ in 0..20 {
                    unsafe {
                        ffi::lk_cuda_gemv_q4_0_multi_m(
                            dx.as_ptr(),
                            w0.as_ptr() as *const u8,
                            w1.as_ptr() as *const u8,
                            std::ptr::null(),
                            std::ptr::null(),
                            out_mf0.as_mut_ptr(),
                            out_mf1.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            n0 as i32,
                            n1 as i32,
                            0,
                            0,
                            2,
                            6,
                            k as i32,
                        );
                    }
                }
                let ms_fp = b.timer_stop_ms() / 20.0;
                b.timer_start();
                for _ in 0..20 {
                    unsafe {
                        ffi::lk_cuda_gemv_q4_0_multi_dp4a(
                            dx.as_ptr(),
                            w0.as_ptr() as *const u8,
                            w1.as_ptr() as *const u8,
                            std::ptr::null(),
                            std::ptr::null(),
                            out_md0.as_mut_ptr(),
                            out_md1.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            n0 as i32,
                            n1 as i32,
                            0,
                            0,
                            2,
                            6,
                            k as i32,
                        );
                    }
                }
                let ms_dp = b.timer_stop_ms() / 20.0;
                eprintln!(
                    "q4_0 multi [2x8192x3072 m=6]: fp32={ms_fp:.3}ms vs dp4a={ms_dp:.3}ms ({:.2}x speedup)",
                    ms_fp / ms_dp.max(1e-6)
                );
            }
        }

        // 2. MLA absorb (nope=192, half-warp) & vproj (kv_lora=512, RPW=2) exact FP32 match vs CPU
        let (heads, nope, kv_lora, rope, val_mla) = (8usize, 192usize, 512usize, 64usize, 128usize);
        let make_q8 = |rows: usize, cols: usize, r: &mut backend_cpu::SmallRng| -> Vec<u8> {
            let nb = cols / 32;
            let mut raw = vec![0u8; rows * nb * 34];
            let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
            for blk in raw.as_chunks_mut::<34>().0 {
                blk[0] = d_f16[0];
                blk[1] = d_f16[1];
                for byte in &mut blk[2..] {
                    *byte = r.next_u64() as u8;
                }
            }
            raw
        };
        let wkb_raw = make_q8(heads * kv_lora, nope, &mut rng);
        let wvb_raw = make_q8(heads * val_mla, kv_lora, &mut rng);
        let wkb_d = DeviceBuffer::from_bytes(&wkb_raw).unwrap();
        let wvb_d = DeviceBuffer::from_bytes(&wvb_raw).unwrap();
        let mut wkb_f32 = vec![0f32; heads * kv_lora * nope];
        let mut wvb_f32 = vec![0f32; heads * val_mla * kv_lora];
        for r in 0..heads * kv_lora {
            gguf::dequant::dequantize_into(
                QuantType::Q8_0,
                &wkb_raw[r * (nope / 32) * 34..(r + 1) * (nope / 32) * 34],
                &mut wkb_f32[r * nope..(r + 1) * nope],
            )
            .unwrap();
        }
        for r in 0..heads * val_mla {
            gguf::dequant::dequantize_into(
                QuantType::Q8_0,
                &wvb_raw[r * (kv_lora / 32) * 34..(r + 1) * (kv_lora / 32) * 34],
                &mut wvb_f32[r * kv_lora..(r + 1) * kv_lora],
            )
            .unwrap();
        }
        let _ = cpu;
        for m in [1usize, 2, 3, 5, 6] {
            let q = rng_vec(m * heads * (nope + rope), 800 + m as u64);
            let dq = DeviceBuffer::from_slice(&q).unwrap();
            let d_abs = DeviceBuffer::alloc(m * heads * (kv_lora + rope)).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_mla_absorb_q8(
                        dq.as_ptr(),
                        wkb_d.as_ptr() as *const u8,
                        d_abs.as_mut_ptr(),
                        m as i32,
                        heads as i32,
                        nope as i32,
                        kv_lora as i32,
                        rope as i32,
                    )
                },
                0
            );
            let got_abs = d_abs.to_vec(m * heads * (kv_lora + rope)).unwrap();
            let mut ref_abs = vec![0f32; m * heads * (kv_lora + rope)];
            for t in 0..m {
                for h in 0..heads {
                    let qh = &q[((t * heads + h) * (nope + rope))..];
                    let oh = &mut ref_abs[((t * heads + h) * (kv_lora + rope))..];
                    for r in 0..kv_lora {
                        let wr = &wkb_f32[(h * kv_lora + r) * nope..][..nope];
                        oh[r] = (0..nope).map(|c| qh[c] * wr[c]).sum();
                    }
                    oh[kv_lora..kv_lora + rope].copy_from_slice(&qh[nope..nope + rope]);
                }
            }
            let da = maxdiff(&got_abs, &ref_abs);
            assert!(da < 1e-4, "mla_absorb_q8_192 m={m} maxdiff={da:.3e}");

            let a = rng_vec(m * heads * kv_lora, 950 + m as u64);
            let da_buf = DeviceBuffer::from_slice(&a).unwrap();
            let d_vp = DeviceBuffer::alloc(m * heads * val_mla).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_mla_vproj_q8(
                        da_buf.as_ptr(),
                        wvb_d.as_ptr() as *const u8,
                        d_vp.as_mut_ptr(),
                        m as i32,
                        heads as i32,
                        val_mla as i32,
                        kv_lora as i32,
                    )
                },
                0
            );
            let got_vp = d_vp.to_vec(m * heads * val_mla).unwrap();
            let mut ref_vp = vec![0f32; m * heads * val_mla];
            for t in 0..m {
                for h in 0..heads {
                    let ah = &a[((t * heads + h) * kv_lora)..][..kv_lora];
                    let oh = &mut ref_vp[((t * heads + h) * val_mla)..][..val_mla];
                    for r in 0..val_mla {
                        let wr = &wvb_f32[(h * val_mla + r) * kv_lora..][..kv_lora];
                        oh[r] = (0..kv_lora).map(|c| ah[c] * wr[c]).sum();
                    }
                }
            }
            let dv = maxdiff(&got_vp, &ref_vp);
            assert!(dv < 1e-4, "mla_vproj_q8_r2 m={m} maxdiff={dv:.3e}");
        }
    }

    #[test]
    fn linear_bf16_and_swa_snapshots_match_exact() {
        let (be, _g) = backend();
        // 1. Exact BF16 router weight packing vs F32 reference
        let (rows, cols) = (64usize, 128usize);
        let mut w_f32 = rng_vec(rows * cols, 4242);
        for v in &mut w_f32 {
            // Round to exact BF16 (zero low 16 bits)
            *v = f32::from_bits(v.to_bits() & 0xFFFF_0000);
        }
        let mut w_bytes = Vec::with_capacity(rows * cols * 4);
        for &v in &w_f32 {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        be.load_weight(
            "blk.1.ffn_gate_inp",
            WeightData {
                shape: vec![rows, cols],
                dtype: QuantType::F32,
                data: bytes::Bytes::from(w_bytes),
            },
        )
        .unwrap();
        assert!(matches!(
            &*be.weight("blk.1.ffn_gate_inp").unwrap(),
            CudaWeight::Bf16 { .. }
        ));
        for m in [1usize, 4, 8, 19, 65] {
            let x_v = rng_vec(m * cols, 700 + m as u64);
            let x = be.tensor(vec![m, cols], DeviceBuffer::from_slice(&x_v).unwrap());
            let y = be
                .linear(
                    &x,
                    "blk.1.ffn_gate_inp",
                    engine_core::KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap();
            let got = be.get_floats(&y).unwrap();
            let mut expected = vec![0.0f32; m * rows];
            for mi in 0..m {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += x_v[mi * cols + c] * w_f32[r * cols + c];
                    }
                    expected[mi * rows + r] = acc;
                }
            }
            let d = maxdiff(&got, &expected);
            if m <= 8 {
                assert!(d < 1e-4, "bf16 router m={m} maxdiff={d:.3e}");
            } else {
                let mag = expected.iter().fold(1.0f32, |a, v| a.max(v.abs()));
                assert!(
                    d / mag < 8e-3,
                    "bf16 router TC m={m} maxdiff={d:.3e} mag={mag:.2} rel={:.3e}",
                    d / mag
                );
            }
        }

        // 2. SWA ring snapshot save/restore roundtrip under INT8 MLA KV
        be.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        be.allocate_kv_cache_window("blk.0.attn", 64, 16, 1, 576, 32, 64)
            .unwrap();
        assert!(be.has_swa_ring());
        be.allocate_hy4_indexer_pool("blk.3.attn.indexer", 64, 16, 4, 128)
            .unwrap();
        assert_eq!(be.kv_num_blocks("blk.3.attn.indexer"), Some(64));

        // Write 40 tokens into req 1's SWA ring (wraps past window=32), save snapshot,
        // restore into req 2, and verify ring tail bytes match bit-for-bit.
        let n_tok = 40usize;
        let k_vals = rng_vec(n_tok * 576, 9911);
        let k_t = be.tensor(vec![n_tok, 576], DeviceBuffer::from_slice(&k_vals).unwrap());
        let q_vals = rng_vec(16 * 576, 9922);
        let q_t = be.tensor(
            vec![1, 16 * 576],
            DeviceBuffer::from_slice(&q_vals).unwrap(),
        );
        let sinks = vec![0.0f32; 16];
        let mut s_bytes = Vec::with_capacity(64);
        for &s in &sinks {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        be.load_weight(
            "blk.0.attn_sinks",
            WeightData {
                shape: vec![16],
                dtype: QuantType::F32,
                data: bytes::Bytes::from(s_bytes),
            },
        )
        .unwrap();
        let slot_map: Vec<i32> = (0..n_tok as i32).collect();
        let ctx1 = ForwardContext {
            profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &[0, n_tok as i32],
            slot_mapping: &slot_map,
            seq_lens: &[n_tok as i32],
            block_tables: &[0, 1, 2],
            max_blocks_per_seq: 3,
            max_seq_len: n_tok,
            block_size: 16,
            backend: &be,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
        };
        let _ = be
            .mla_attention(
                &be.tensor(
                    vec![n_tok, 16 * 576],
                    DeviceBuffer::from_slice(&rng_vec(n_tok * 16 * 576, 9933)).unwrap(),
                ),
                &k_t,
                "blk.0.attn",
                &ctx1,
                512,
                576,
                "blk.0.attn_sinks",
                32,
                None,
            )
            .unwrap();
        be.save_swa_snapshot(1, 0xABCD_1234u128, n_tok).unwrap();
        assert!(be.restore_swa_snapshot(2, 0xABCD_1234u128, n_tok).unwrap());
        assert!(!be.restore_swa_snapshot(2, 0xDEADu128, n_tok).unwrap());
        // Query token at pos 40 on req 1 vs restored req 2 must match bit-identically.
        let k40 = be.tensor(
            vec![1, 576],
            DeviceBuffer::from_slice(&rng_vec(576, 9944)).unwrap(),
        );
        let run_q = |seq_id: u64| {
            let ctx = ForwardContext {
                profile: engine_core::KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &[0, 1],
                slot_mapping: &[n_tok as i32],
                seq_lens: &[(n_tok + 1) as i32],
                block_tables: &[0, 1, 2],
                max_blocks_per_seq: 3,
                max_seq_len: n_tok + 1,
                block_size: 16,
                backend: &be,
                seq_ids: &[seq_id],
                history: &[],
                logit_rows: None,
            };
            let o = be
                .mla_attention(
                    &q_t,
                    &k40,
                    "blk.0.attn",
                    &ctx,
                    512,
                    576,
                    "blk.0.attn_sinks",
                    32,
                    None,
                )
                .unwrap();
            be.get_floats(&o).unwrap()
        };
        let o1 = run_q(1);
        let o2 = run_q(2);
        assert_eq!(o1, o2, "restored SWA snapshot must be bit-identical");
    }

    #[test]
    fn mixed_prefill_async_alloc_tc_fused_and_mla_splitk_match_ref() {
        let (be, _g) = backend();
        let cpu = backend_cpu::CpuBackend::default();

        // 1. > 8 MiB stream-ordered async allocation round-trip + clean trim
        let big_len = POOL_MAX_FLOATS + 4096;
        {
            let big = DeviceBuffer::zeroed(big_len).unwrap();
            assert!(
                big.async_alloc,
                "large scratch buffer should use cudaMallocAsync"
            );
            let head = big.to_vec(16).unwrap();
            assert!(head.iter().all(|&v| v == 0.0));
        }
        unsafe { ffi::lk_cuda_mempool_trim() };

        // 2. Mixed decode+prefill INT8 MLA MH16 (n_tokens = 17: 1 long decode + 16 short prefill)
        //    exercises both int4/float4 vectorized KV load and Split-K for skewed KV lengths!
        be.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        let (heads, kv_lora, rope) = (32usize, 512usize, 64usize);
        let row_len = kv_lora + rope;
        let bs = 16usize;
        let prefill_hist = 320usize; // 20 blocks -> max_kv >= 256 triggers split_k = 4
        let new_prefill = 16usize;
        let total_blocks = 32usize;
        be.allocate_kv_cache("blk.9.attn", total_blocks, bs, 1, row_len)
            .unwrap();
        cpu.allocate_kv_cache("blk.9.attn", total_blocks, bs, 1, row_len)
            .unwrap();
        let sinks_v = rng_vec(heads, 7101);
        let mut s_bytes = Vec::with_capacity(heads * 4);
        for &s in &sinks_v {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for target in [&be as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            target
                .load_weight(
                    "blk.9.attn_sinks",
                    WeightData {
                        shape: vec![heads],
                        dtype: QuantType::F32,
                        data: bytes::Bytes::from(s_bytes.clone()),
                    },
                )
                .unwrap();
        }
        // Populate 320 history tokens on seq 1
        let k_hist = rng_vec(prefill_hist * row_len, 7102);
        let q_hist = rng_vec(prefill_hist * heads * row_len, 7103);
        let hist_slots: Vec<i32> = (0..prefill_hist as i32).collect();
        let hist_table: Vec<i32> = (0..21).collect();
        let ctx_hist_be = ForwardContext {
            profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &[0, prefill_hist as i32],
            slot_mapping: &hist_slots,
            seq_lens: &[prefill_hist as i32],
            block_tables: &hist_table,
            max_blocks_per_seq: hist_table.len(),
            max_seq_len: prefill_hist,
            block_size: bs,
            backend: &be,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
        };
        let out_hist_gpu = be
            .get_floats(
                &be.mla_attention(
                    &be.tensor(
                        vec![prefill_hist, heads * row_len],
                        DeviceBuffer::from_slice(&q_hist).unwrap(),
                    ),
                    &be.tensor(
                        vec![prefill_hist, row_len],
                        DeviceBuffer::from_slice(&k_hist).unwrap(),
                    ),
                    "blk.9.attn",
                    &ctx_hist_be,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let ctx_hist_cpu = ForwardContext {
            backend: &cpu,
            ..ctx_hist_be
        };
        let out_hist_cpu = cpu
            .get_floats(
                &cpu.mla_attention(
                    &TensorHandle::matrix(prefill_hist, heads * row_len, Arc::new(q_hist)),
                    &TensorHandle::matrix(prefill_hist, row_len, Arc::new(k_hist)),
                    "blk.9.attn",
                    &ctx_hist_cpu,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let hist_d = maxdiff(&out_hist_gpu, &out_hist_cpu);
        assert!(
            hist_d < 8e-3,
            "dense prefill INT8 FlashMLA TC (BQ=4, T=320) maxdiff={hist_d:.3e}"
        );
        // Now run a mixed step: seq 1 decodes 1 token (pos 320), seq 2 prefills 16 tokens (pos 0..15)
        let n_mix = 1 + new_prefill; // 17 tokens -> mh16 + split_k
        let q_mix = rng_vec(n_mix * heads * row_len, 7104);
        let k_mix = rng_vec(n_mix * row_len, 7105);
        let mut mix_slots = vec![prefill_hist as i32];
        for j in 0..new_prefill {
            mix_slots.push((22 * bs + j) as i32);
        }
        let max_blks = 21usize;
        let mut mix_tables = vec![0i32; 2 * max_blks];
        for (b_i, slot) in mix_tables.iter_mut().enumerate().take(21) {
            *slot = b_i as i32;
        }
        mix_tables[max_blks] = 22;
        let ctx_mix_be = ForwardContext {
            profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &[0, 1, n_mix as i32],
            slot_mapping: &mix_slots,
            seq_lens: &[(prefill_hist + 1) as i32, new_prefill as i32],
            block_tables: &mix_tables,
            max_blocks_per_seq: max_blks,
            max_seq_len: prefill_hist + 1,
            block_size: bs,
            backend: &be,
            seq_ids: &[1, 2],
            history: &[],
            logit_rows: None,
        };
        let out_gpu = be
            .get_floats(
                &be.mla_attention(
                    &be.tensor(
                        vec![n_mix, heads * row_len],
                        DeviceBuffer::from_slice(&q_mix).unwrap(),
                    ),
                    &be.tensor(
                        vec![n_mix, row_len],
                        DeviceBuffer::from_slice(&k_mix).unwrap(),
                    ),
                    "blk.9.attn",
                    &ctx_mix_be,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let ctx_mix_cpu = ForwardContext {
            backend: &cpu,
            ..ctx_mix_be
        };
        let out_cpu = cpu
            .get_floats(
                &cpu.mla_attention(
                    &TensorHandle::matrix(n_mix, heads * row_len, Arc::new(q_mix)),
                    &TensorHandle::matrix(n_mix, row_len, Arc::new(k_mix)),
                    "blk.9.attn",
                    &ctx_mix_cpu,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let mla_d = maxdiff(&out_gpu, &out_cpu);
        assert!(
            mla_d < 8e-3,
            "mixed decode+prefill INT8 MLA MH16 split-K maxdiff={mla_d:.3e}"
        );
        // Also verify sparse INT8 FlashMLA TC (BQ=1, selected != None, non-multiple of 32!)
        let sparse_sel: Vec<Vec<i32>> = (0..n_mix)
            .map(|ti| {
                if ti == 0 {
                    (0..75i32).map(|j| j * 4).collect()
                } else {
                    (0..(ti.min(16) as i32)).collect()
                }
            })
            .collect();
        let q_sp = rng_vec(n_mix * heads * row_len, 7106);
        let k_sp = rng_vec(n_mix * row_len, 7107);
        let out_sp_gpu = be
            .get_floats(
                &be.mla_attention(
                    &be.tensor(
                        vec![n_mix, heads * row_len],
                        DeviceBuffer::from_slice(&q_sp).unwrap(),
                    ),
                    &be.tensor(
                        vec![n_mix, row_len],
                        DeviceBuffer::from_slice(&k_sp).unwrap(),
                    ),
                    "blk.9.attn",
                    &ctx_mix_be,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    Some(&sparse_sel),
                )
                .unwrap(),
            )
            .unwrap();
        let out_sp_cpu = cpu
            .get_floats(
                &cpu.mla_attention(
                    &TensorHandle::matrix(n_mix, heads * row_len, Arc::new(q_sp)),
                    &TensorHandle::matrix(n_mix, row_len, Arc::new(k_sp.clone())),
                    "blk.9.attn",
                    &ctx_mix_cpu,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks",
                    0,
                    Some(&sparse_sel),
                )
                .unwrap(),
            )
            .unwrap();
        let sp_d = maxdiff(&out_sp_gpu, &out_sp_cpu);
        assert!(
            sp_d < 8e-3,
            "sparse INT8 FlashMLA TC (BQ=1, HG=2, selected) maxdiff={sp_d:.3e}"
        );
        // Also verify 64-head sparse INT8 FlashMLA TC (BQ=1, HG=4 -> 4x KV sharing!)
        let heads64 = 64usize;
        let sinks64 = rng_vec(heads64, 7111);
        let mut s64_bytes = Vec::with_capacity(heads64 * 4);
        for &s in &sinks64 {
            s64_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for target in [&be as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            target
                .load_weight(
                    "blk.9.attn_sinks64",
                    WeightData {
                        shape: vec![heads64],
                        dtype: QuantType::F32,
                        data: bytes::Bytes::from(s64_bytes.clone()),
                    },
                )
                .unwrap();
        }
        let q_sp64 = rng_vec(n_mix * heads64 * row_len, 7112);
        let out_sp64_gpu = be
            .get_floats(
                &be.mla_attention(
                    &be.tensor(
                        vec![n_mix, heads64 * row_len],
                        DeviceBuffer::from_slice(&q_sp64).unwrap(),
                    ),
                    &be.tensor(
                        vec![n_mix, row_len],
                        DeviceBuffer::from_slice(&k_sp).unwrap(),
                    ),
                    "blk.9.attn",
                    &ctx_mix_be,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks64",
                    0,
                    Some(&sparse_sel),
                )
                .unwrap(),
            )
            .unwrap();
        let out_sp64_cpu = cpu
            .get_floats(
                &cpu.mla_attention(
                    &TensorHandle::matrix(n_mix, heads64 * row_len, Arc::new(q_sp64)),
                    &TensorHandle::matrix(n_mix, row_len, Arc::new(k_sp.clone())),
                    "blk.9.attn",
                    &ctx_mix_cpu,
                    kv_lora,
                    row_len,
                    "blk.9.attn_sinks64",
                    0,
                    Some(&sparse_sel),
                )
                .unwrap(),
            )
            .unwrap();
        let sp64_d = maxdiff(&out_sp64_gpu, &out_sp64_cpu);
        assert!(
            sp64_d < 8e-3,
            "sparse INT8 FlashMLA TC (BQ=1, HG=4, selected) maxdiff={sp64_d:.3e}"
        );

        // 3. Fused [gate; up] TC prefill (both host_pinned=0 and host_pinned=1) +
        //    NumaExpertPool mixed/prefill path (m=40: parallel Phase-0 quant + dynamic Phase-2)
        //    (`launch_moe_kernels` defaults to Hy4's 1536x1536 latent expert shape).
        let (k, n) = (1536usize, 1536usize);
        let blob_bytes = 3 * n * (k / 64) * 36;
        let mut host = vec![0u8; blob_bytes];
        let mut rng = backend_cpu::SmallRng::new(777);
        for v in host.iter_mut() {
            *v = rng.next_u64() as u8;
        }
        for chunk in host.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                *sc = 0x18 + (*sc & 0x1f);
            }
        }
        let d_blob = DeviceBuffer::from_bytes(&host).unwrap();
        let sc = [0.05f32, 0.05f32, 0.05f32, 0.0f32];
        let m = 40usize;
        let x = rng_vec(m * k, 7106);
        let dx = Arc::new(DeviceBuffer::from_slice(&x).unwrap());
        let mut gpu = GpuPairs::default();
        let mut members = Vec::with_capacity(m);
        let mut toks_i32 = Vec::with_capacity(m);
        let mut wts = Vec::with_capacity(m);
        for t in 0..m {
            let w = 0.15 + 0.01 * t as f32;
            gpu.push(t, w, d_blob.as_ptr() as usize, &sc);
            members.push((t, w));
            toks_i32.push(t as i32);
            wts.push(w);
        }
        let mut out_ref = DeviceBuffer::zeroed(m * k).unwrap();
        be.launch_moe_kernels(&dx, &gpu, &mut out_ref, m, k, 10.0)
            .unwrap();
        let ref_v = out_ref.to_vec(m * k).unwrap();

        // 3a. TC prefill fused [gate; up] with resident + unpinned host + pinned host
        let mut pinned = PinnedHostBuf::new();
        let p_ptr = pinned.ensure_bytes(blob_bytes).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), p_ptr, blob_bytes) };
        for (blob_ptr, is_host, hp_flag, tag) in [
            (d_blob.as_ptr() as *const c_void, 0u8, 0i32, "dev"),
            (host.as_ptr() as *const c_void, 1u8, 0i32, "host_unpinned"),
            (p_ptr as *const c_void, 1u8, 1i32, "host_pinned"),
        ] {
            let out_tc = DeviceBuffer::zeroed(m * k).unwrap();
            let blobs = [blob_ptr];
            let is_h = [is_host];
            let first = [0i32];
            let len = [m as i32];
            assert_eq!(
                unsafe {
                    ffi::lk_moe_nvfp4_tc_prefill(
                        dx.as_ptr(),
                        blobs.as_ptr(),
                        is_h.as_ptr(),
                        sc.as_ptr(),
                        first.as_ptr(),
                        len.as_ptr(),
                        1,
                        toks_i32.as_ptr(),
                        wts.as_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                        10.0,
                        hp_flag,
                        out_tc.as_mut_ptr(),
                    )
                },
                0,
                "lk_moe_nvfp4_tc_prefill ({tag}) failed"
            );
            let tc_v = out_tc.to_vec(m * k).unwrap();
            let d_tc = maxdiff(&ref_v, &tc_v);
            let max_abs = ref_v
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-6);
            assert!(
                d_tc / max_abs < 5e-3,
                "tc_prefill fused gate+up ({tag}) rel_err={:.3e} (maxdiff={d_tc:.3e})",
                d_tc / max_abs
            );
        }

        // 3b. NumaExpertPool at m=40 (parallel Phase-0 quant + dynamic Phase-2 up to 64)
        let jobs = [(host.as_ptr() as usize, sc, members.as_slice())];
        let cpu_v = cpu_pool::NumaExpertPool::global()
            .dispatch(&x, &jobs, m, k, n, 10.0)
            .join();
        let mse: f32 = ref_v
            .iter()
            .zip(cpu_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / ref_v.len() as f32;
        let rms_ref: f32 = (ref_v.iter().map(|a| a * a).sum::<f32>() / ref_v.len() as f32)
            .sqrt()
            .max(1e-6);
        let rel_rmse = mse.sqrt() / rms_ref;
        assert!(
            rel_rmse < 2e-2,
            "numa cpu pool m=40 (parallel p0 + dynamic p2) rel_rmse={rel_rmse:.3e}"
        );

        // 4. DecodeSplitTracker::choose_tc_prefill_split balances mixed vs large prefill
        let mut tracker = DecodeSplitTracker::default();
        let mut to_peer = Vec::new();
        // Mixed decode+prefill (m=18, unpinned): must keep 0 on unpinned PCIe TC
        let mix_lens = vec![14usize, 12, 10, 6, 4, 2, 1, 1];
        assert_eq!(
            tracker.choose_tc_prefill_split(18, &mix_lens, 10, 20, 2, false, &mut to_peer),
            0
        );
        // Large prefill (m=512, 280 missed experts): moves only a balanced heavy subset
        // and routes more host experts to GPU0 when GPU1 has more resident TC experts.
        let mut big_lens: Vec<usize> = (0..280)
            .map(|i| if i < 60 { 40 - i / 2 } else { 10 - (i % 9) })
            .collect();
        big_lens.sort_unstable_by(|a, b| b.cmp(a));
        let k_unpinned =
            tracker.choose_tc_prefill_split(512, &big_lens, 60, 120, 2, false, &mut to_peer);
        let n_g0 = to_peer.iter().filter(|&&p| !p).count();
        let n_g1 = to_peer.iter().filter(|&&p| p).count();
        assert_eq!(n_g0 + n_g1, k_unpinned);
        assert!(
            k_unpinned > 0 && k_unpinned <= 60,
            "unpinned T=512 should offload only heavy experts, got {k_unpinned}"
        );
        assert!(
            n_g0 > n_g1,
            "GPU0 ({n_g0}) should take more host TC experts than busier GPU1 ({n_g1})"
        );
        let k_pinned =
            tracker.choose_tc_prefill_split(512, &big_lens, 60, 120, 2, true, &mut to_peer);
        assert!(
            k_pinned >= k_unpinned,
            "pinned T=512 ({k_pinned}) should offload at least as many as unpinned ({k_unpinned})"
        );
        // Observe faster prefill CPU -> shrinks prefill cost and reduces unpinned PCIe share
        let before = tracker.prefill_cpu_us_per_exp;
        for _ in 0..8 {
            tracker.observe_prefill_cpu(200, 1600, 12_000);
        }
        assert!(
            tracker.prefill_cpu_us_per_exp < before,
            "observe_prefill_cpu should adapt downward when CPU is faster"
        );
    }

    #[test]
    fn hy4_optimizations_match_ref() {
        let (b, _guard) = backend();
        let cpu = backend_cpu::CpuBackend::default();

        // 1. Multi-expert batched direct NVFP4 TC prefill (4 resident + 2 host experts)
        {
            let (hidden, ffn) = (256usize, 128usize);
            let gu_bytes = ffn * (hidden / 64) * 36;
            let dn_bytes = hidden * (ffn / 64) * 36;
            let blob_bytes = 2 * gu_bytes + dn_bytes;
            let n_exp = 6usize;
            let mut rng = backend_cpu::SmallRng::new(9001);
            let mut host_blobs: Vec<Vec<u8>> = Vec::with_capacity(n_exp);
            let mut dev_blobs: Vec<DeviceBuffer> = Vec::with_capacity(n_exp);
            let mut dqs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_exp);
            for _ in 0..n_exp {
                let mut raw = vec![0u8; blob_bytes];
                for v in raw.iter_mut() {
                    *v = rng.next_u64() as u8;
                }
                for chunk in raw.chunks_mut(36) {
                    for sc in &mut chunk[..4] {
                        *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
                    }
                }
                let wg = gguf::dequant::dequantize_weight(
                    &WeightData::new(
                        vec![ffn, hidden],
                        QuantType::Nvfp4,
                        bytes::Bytes::copy_from_slice(&raw[..gu_bytes]),
                    )
                    .unwrap(),
                )
                .unwrap();
                let wu = gguf::dequant::dequantize_weight(
                    &WeightData::new(
                        vec![ffn, hidden],
                        QuantType::Nvfp4,
                        bytes::Bytes::copy_from_slice(&raw[gu_bytes..2 * gu_bytes]),
                    )
                    .unwrap(),
                )
                .unwrap();
                let wd = gguf::dequant::dequantize_weight(
                    &WeightData::new(
                        vec![hidden, ffn],
                        QuantType::Nvfp4,
                        bytes::Bytes::copy_from_slice(&raw[2 * gu_bytes..]),
                    )
                    .unwrap(),
                )
                .unwrap();
                dev_blobs.push(DeviceBuffer::from_bytes(&raw).unwrap());
                host_blobs.push(raw);
                dqs.push((wg, wu, wd));
            }
            let lens = [16usize, 35, 64, 19, 25, 42];
            let is_host: [u8; 6] = [0, 0, 0, 0, 1, 1];
            let m_total = 96usize;
            let x = rng_vec(m_total * hidden, 9002);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_out = DeviceBuffer::zeroed(m_total * hidden).unwrap();
            let mut pair_tokens: Vec<i32> = Vec::new();
            let mut pair_weights: Vec<f32> = Vec::new();
            let mut exp_first: Vec<i32> = Vec::new();
            let mut exp_len: Vec<i32> = Vec::new();
            let mut scales: Vec<f32> = Vec::new();
            let mut blob_ptrs: Vec<*const c_void> = Vec::new();
            let limit = 7.0f32;
            let mut exp = vec![0f32; m_total * hidden];
            for e in 0..n_exp {
                let sg = 0.20 + 0.03 * e as f32;
                let su = 0.25 + 0.02 * e as f32;
                let sd = 0.18 + 0.02 * e as f32;
                scales.extend_from_slice(&[sg, su, sd, 0.0]);
                blob_ptrs.push(if is_host[e] != 0 {
                    host_blobs[e].as_ptr() as *const c_void
                } else {
                    dev_blobs[e].as_ptr() as *const c_void
                });
                exp_first.push(pair_tokens.len() as i32);
                exp_len.push(lens[e] as i32);
                for pi in 0..lens[e] {
                    let tok = (pi * 5 + e * 13) % m_total;
                    let wt = 0.1 + 0.015 * ((pi + e) % 11) as f32;
                    pair_tokens.push(tok as i32);
                    pair_weights.push(wt);
                    let (ref wg, ref wu, ref wd) = dqs[e];
                    let mut act = vec![0f32; ffn];
                    for j in 0..ffn {
                        let mut g = 0f32;
                        let mut u = 0f32;
                        for c in 0..hidden {
                            let xv = x[tok * hidden + c];
                            g += xv * wg[j * hidden + c];
                            u += xv * wu[j * hidden + c];
                        }
                        g = (g * sg).min(limit);
                        u = (u * su).clamp(-limit, limit);
                        act[j] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for c in 0..hidden {
                        let mut y = 0f32;
                        for j in 0..ffn {
                            y += act[j] * wd[c * ffn + j];
                        }
                        exp[tok * hidden + c] += y * sd * wt;
                    }
                }
            }
            check(
                unsafe {
                    ffi::lk_moe_nvfp4_tc_prefill(
                        d_x.as_ptr(),
                        blob_ptrs.as_ptr(),
                        is_host.as_ptr(),
                        scales.as_ptr(),
                        exp_first.as_ptr(),
                        exp_len.as_ptr(),
                        n_exp as i32,
                        pair_tokens.as_ptr(),
                        pair_weights.as_ptr(),
                        pair_tokens.len() as i32,
                        hidden as i32,
                        ffn as i32,
                        limit,
                        0,
                        d_out.as_mut_ptr(),
                    )
                },
                "batched direct nvfp4 tc prefill",
            )
            .unwrap();
            let got = d_out.to_vec(m_total * hidden).unwrap();
            let diff = maxdiff(&got, &exp);
            let mag = exp.iter().fold(1.0f32, |a, v| a.max(v.abs()));
            assert!(
                diff / mag < 8e-3,
                "batched direct NVFP4 TC prefill rel_err={:.3e} (maxdiff={diff:.3e})",
                diff / mag
            );
        }

        // 2. Direct Q8_0 INT8 TC MLA absorb/vproj (m = 16, 32, 64) + direct FP16 absorb into TC FlashMLA
        {
            let (heads, nope, kv_lora, rope, val_mla) =
                (16usize, 192usize, 512usize, 64usize, 256usize);
            let key_mla = nope + rope;
            let row_len = kv_lora + rope;
            let make_q8 = |rows: usize, cols: usize, seed: u64| -> (WeightData, Vec<f32>) {
                let mut rng = backend_cpu::SmallRng::new(seed);
                let nb = cols / 32;
                let mut raw = vec![0u8; rows * nb * 34];
                for blk in raw.as_chunks_mut::<34>().0 {
                    // Valid positive f16 scales in [0.015625, 0.03125] (exponent 9..10)
                    let bits: u16 = 0x2400u16 + ((rng.next_u64() % 0x0400) as u16);
                    blk[..2].copy_from_slice(&bits.to_le_bytes());
                    for q in &mut blk[2..] {
                        *q = ((rng.next_u64() % 121) as i8 - 60) as u8;
                    }
                }
                let wd =
                    WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw))
                        .unwrap();
                let f32s = gguf::dequant::dequantize_weight(&wd).unwrap();
                (wd, f32s)
            };
            let (wk_wd, wk_f32) = make_q8(heads * kv_lora, nope, 9101);
            let (wv_wd, wv_f32) = make_q8(heads * val_mla, kv_lora, 9102);
            let sinks = rng_vec(heads, 9103);
            let sinks_bytes: Vec<u8> = sinks.iter().flat_map(|v| v.to_le_bytes()).collect();
            let sinks_wd =
                WeightData::new(vec![heads], QuantType::F32, bytes::Bytes::from(sinks_bytes))
                    .unwrap();
            b.load_weight("opt_mla.wk", wk_wd.clone()).unwrap();
            b.load_weight("opt_mla.wv", wv_wd.clone()).unwrap();
            b.load_weight("opt_mla.sinks", sinks_wd.clone()).unwrap();
            for h in 0..heads {
                let wk_h: Vec<u8> = wk_f32[h * kv_lora * nope..(h + 1) * kv_lora * nope]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                cpu.load_weight(
                    &format!("opt_mla.wk.h{h}"),
                    WeightData::new(
                        vec![kv_lora, nope],
                        QuantType::F32,
                        bytes::Bytes::from(wk_h),
                    )
                    .unwrap(),
                )
                .unwrap();
                let wv_h: Vec<u8> = wv_f32[h * val_mla * kv_lora..(h + 1) * val_mla * kv_lora]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                cpu.load_weight(
                    &format!("opt_mla.wv.h{h}"),
                    WeightData::new(
                        vec![val_mla, kv_lora],
                        QuantType::F32,
                        bytes::Bytes::from(wv_h),
                    )
                    .unwrap(),
                )
                .unwrap();
            }
            cpu.load_weight("opt_mla.sinks", sinks_wd).unwrap();
            b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
            b.allocate_kv_cache("opt_mla.attn", 16, 16, 1, row_len)
                .unwrap();
            cpu.allocate_kv_cache("opt_mla.attn", 16, 16, 1, row_len)
                .unwrap();

            for &t in &[16usize, 40usize] {
                let q = rng_vec(t * heads * key_mla, 9110 + t as u64);
                let k = rng_vec(t * row_len, 9120 + t as u64);
                let gq = up(&b, q.clone(), vec![t, heads * key_mla]);
                let gk = up(&b, k.clone(), vec![t, row_len]);
                let cq = cpu.host_tensor(t, heads * key_mla, q).unwrap();
                let ck = cpu.host_tensor(t, row_len, k).unwrap();
                let slots: Vec<i32> = (0..t as i32).collect();
                let bt: Vec<i32> = (0..16).collect();
                let cu = [0i32, t as i32];
                let sl = [t as i32];
                let sids = [1u64];
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &bt,
                    max_blocks_per_seq: 16,
                    max_seq_len: t,
                    block_size: 16,
                    backend: &b,
                    seq_ids: &sids,
                    history: &[],
                    logit_rows: None,
                };
                let ctx_c = ForwardContext {
                    backend: &cpu,
                    ..ctx_g
                };
                let go = b
                    .mla_block(
                        &gq,
                        &gk,
                        "opt_mla.attn",
                        "opt_mla.wk",
                        "opt_mla.wv",
                        &ctx_g,
                        kv_lora,
                        key_mla,
                        nope,
                        val_mla,
                        key_mla,
                        "opt_mla.sinks",
                        0,
                        None,
                    )
                    .unwrap();
                let co = cpu
                    .mla_block(
                        &cq,
                        &ck,
                        "opt_mla.attn",
                        "opt_mla.wk",
                        "opt_mla.wv",
                        &ctx_c,
                        kv_lora,
                        key_mla,
                        nope,
                        val_mla,
                        key_mla,
                        "opt_mla.sinks",
                        0,
                        None,
                    )
                    .unwrap();
                let gv = b.get_floats(&go).unwrap();
                let cv = cpu.get_floats(&co).unwrap();
                let diff = maxdiff(&gv, &cv);
                let mag = cv.iter().fold(1.0f32, |a, v| a.max(v.abs()));
                assert!(
                    diff / mag < 2.5e-2,
                    "direct INT8/FP16 mla_block t={t} rel_err={:.3e} (maxdiff={diff:.3e})",
                    diff / mag
                );
            }
            b.set_kv_cache_dtype(engine_core::KvDtype::Auto).unwrap();
        }

        // 3. Screened 2-bit argmax_linear_device at m = 16 and m = 24
        {
            let (rows, cols) = (32768usize, 256usize);
            let nb = cols / 32;
            let mut rng = backend_cpu::SmallRng::new(9201);
            let mut raw = vec![0u8; rows * nb * 34];
            for blk in raw.as_chunks_mut::<34>().0 {
                let bits: u16 = 0x251eu16; // ~0.02f16
                blk[..2].copy_from_slice(&bits.to_le_bytes());
                for q in &mut blk[2..] {
                    *q = ((rng.next_u64() % 101) as i8 - 50) as u8;
                }
            }
            let wd = WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw))
                .unwrap();
            b.load_weight("opt_screen_head", wd).unwrap();
            for &m in &[16usize, 24usize] {
                let x = rng_vec(m * cols, 9210 + m as u64);
                let gx = up(&b, x, vec![m, cols]);
                let keys = b
                    .argmax_linear_device(
                        &gx,
                        "opt_screen_head",
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap()
                    .expect("screen2 should handle m <= 24");
                let got = b.read_argmax_keys(&keys).unwrap();
                let logits = b
                    .linear(
                        &gx,
                        "opt_screen_head",
                        KernelDispatchProfile::HighThroughputBatched,
                    )
                    .unwrap();
                let exp = b.argmax(&logits).unwrap();
                assert_eq!(got, exp, "argmax_linear_device m={m} diverged from exact");
            }
        }

        // 4. CPU MoE Phase-1 null act_out (zero dead FP32 writes) matches non-null bit-for-bit
        #[cfg(target_arch = "x86_64")]
        if kernels_c::c_kernels_enabled() {
            let (hidden, ffn) = (256usize, 128usize);
            let gu_bytes = ffn * (hidden / 64) * 36;
            let mut rng = backend_cpu::SmallRng::new(9301);
            let mut gate = vec![0u8; gu_bytes];
            let mut up_w = vec![0u8; gu_bytes];
            for v in gate.iter_mut().chain(up_w.iter_mut()) {
                *v = rng.next_u64() as u8;
            }
            for &m in &[1usize, 2, 3, 4, 7, 13] {
                let x = rng_vec(m * hidden, 9310 + m as u64);
                let x_stride = (hidden / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                let mut xq = vec![0u8; m * x_stride];
                let mut xq_ptrs: Vec<*const u8> = Vec::with_capacity(m);
                for t in 0..m {
                    unsafe {
                        kernels_c::nvfp4_quant_act(
                            x.as_ptr().add(t * hidden),
                            xq.as_mut_ptr().add(t * x_stride),
                            hidden,
                        );
                        xq_ptrs.push(xq.as_ptr().add(t * x_stride));
                    }
                }
                let q_row = (ffn / 64) * kernels_c::NVFP4_Q8_BLOCK_BYTES;
                let mut act_f32 = vec![0f32; m * ffn];
                let mut q_ref = vec![0u8; m * q_row];
                let mut q_tile = vec![0u8; m * q_row];
                unsafe {
                    kernels_c::nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up_w.as_ptr(),
                        0.25,
                        0.30,
                        7.0,
                        xq_ptrs.as_ptr(),
                        m,
                        hidden,
                        ffn,
                        0,
                        ffn,
                        act_f32.as_mut_ptr(),
                        q_ref.as_mut_ptr(),
                    );
                    kernels_c::nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up_w.as_ptr(),
                        0.25,
                        0.30,
                        7.0,
                        xq_ptrs.as_ptr(),
                        m,
                        hidden,
                        ffn,
                        0,
                        ffn,
                        std::ptr::null_mut(),
                        q_tile.as_mut_ptr(),
                    );
                }
                assert_eq!(
                    q_tile, q_ref,
                    "null act_out stack-tile Q8 diverged from act_buf path at m={m}"
                );
            }
        }

        // 5. Hy4 nope=128 MLA absorb (m=1..8 exact FP32 + m=12..32 warp-coalesced INT8 TC)
        {
            let (heads, nope, kv_lora, rope) = (16usize, 128usize, 512usize, 64usize);
            let mut rng = backend_cpu::SmallRng::new(9401);
            let nb = nope / 32;
            let mut wkb_raw = vec![0u8; heads * kv_lora * nb * 34];
            let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
            for blk in wkb_raw.as_chunks_mut::<34>().0 {
                blk[0] = d_f16[0];
                blk[1] = d_f16[1];
                for byte in &mut blk[2..] {
                    *byte = rng.next_u64() as u8;
                }
            }
            let wkb_d = DeviceBuffer::from_bytes(&wkb_raw).unwrap();
            let mut wkb_f32 = vec![0f32; heads * kv_lora * nope];
            for r in 0..heads * kv_lora {
                gguf::dequant::dequantize_into(
                    QuantType::Q8_0,
                    &wkb_raw[r * nb * 34..(r + 1) * nb * 34],
                    &mut wkb_f32[r * nope..(r + 1) * nope],
                )
                .unwrap();
            }
            for &m in &[1usize, 2, 4, 6, 8, 12, 16, 32] {
                let q = rng_vec(m * heads * (nope + rope), 9410 + m as u64);
                let dq = DeviceBuffer::from_slice(&q).unwrap();
                let d_abs = DeviceBuffer::alloc(m * heads * (kv_lora + rope)).unwrap();
                assert_eq!(
                    unsafe {
                        ffi::lk_mla_absorb_q8(
                            dq.as_ptr(),
                            wkb_d.as_ptr() as *const u8,
                            d_abs.as_mut_ptr(),
                            m as i32,
                            heads as i32,
                            nope as i32,
                            kv_lora as i32,
                            rope as i32,
                        )
                    },
                    0
                );
                let got = d_abs.to_vec(m * heads * (kv_lora + rope)).unwrap();
                let mut expected = vec![0f32; m * heads * (kv_lora + rope)];
                for t in 0..m {
                    for h in 0..heads {
                        let qh = &q[((t * heads + h) * (nope + rope))..];
                        let oh = &mut expected[((t * heads + h) * (kv_lora + rope))..];
                        for r in 0..kv_lora {
                            let wr = &wkb_f32[(h * kv_lora + r) * nope..][..nope];
                            oh[r] = (0..nope).map(|c| qh[c] * wr[c]).sum();
                        }
                        oh[kv_lora..kv_lora + rope].copy_from_slice(&qh[nope..nope + rope]);
                    }
                }
                let diff = maxdiff(&got, &expected);
                if m <= 8 {
                    assert!(diff < 1e-4, "mla_absorb_q8_128 m={m} maxdiff={diff:.3e}");
                } else {
                    let scale = expected.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                    assert!(
                        diff / scale < 1e-2,
                        "mla_absorb_q8_warp_tc m={m} rel={:.3e}",
                        diff / scale
                    );
                }
            }
        }

        // 6. Zero-sync device sparse selection (`hy4_indexer_paged_select_device_handle` +
        //    `dfly_mla_block_device`) matches host `hy4_indexer_paged_select_device` +
        //    `dfly_mla_block` bit-for-bit across B=1 identity, B=1 subset compact, and B=3 mixed!
        {
            let (heads, nope, kv_lora, rope, val_mla) =
                (16usize, 128usize, 512usize, 64usize, 128usize);
            let (kpool, idx_dim, idx_heads) = (4usize, 128usize, 4usize);
            let (bs, nb) = (16usize, 32usize);
            let lp = "opt_sparse_dfly.attn";
            b.allocate_kv_cache(lp, nb, bs, 1, kv_lora + rope).unwrap();

            let load_f32_w = |name: &str, shape: Vec<usize>, v: &[f32]| {
                let raw: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                let wd = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
                b.load_weight(name, wd).unwrap();
            };
            let mut rng = backend_cpu::SmallRng::new(9501);
            let load_q8_w =
                |name: &str, rows: usize, cols: usize, r: &mut backend_cpu::SmallRng| {
                    let nb_q = cols / 32;
                    let mut raw = vec![0u8; rows * nb_q * 34];
                    let d_f16 = gguf::dequant::f32_to_f16(0.02f32).to_le_bytes();
                    for blk in raw.as_chunks_mut::<34>().0 {
                        blk[0] = d_f16[0];
                        blk[1] = d_f16[1];
                        for byte in &mut blk[2..] {
                            *byte = r.next_u64() as u8;
                        }
                    }
                    let wd =
                        WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw))
                            .unwrap();
                    b.load_weight(name, wd).unwrap();
                };
            load_f32_w(
                "opt_sp_ape",
                vec![kpool, idx_dim],
                &rng_vec(kpool * idx_dim, 9502),
            );
            load_f32_w("opt_sp_norm", vec![idx_dim], &rng_vec(idx_dim, 9503));
            load_f32_w("opt_sp_sinks", vec![heads], &vec![0.1f32; heads]);
            load_q8_w("opt_sp_wk", heads * kv_lora, nope, &mut rng);
            load_q8_w("opt_sp_wv", heads * val_mla, kv_lora, &mut rng);

            // Populate target KV + indexer pools for 2 sequences (seq0 len=80, seq1 len=64)
            let table0: Vec<i32> = (0..8).rev().collect(); // blocks 7..0
            let table1: Vec<i32> = (8..16).collect();
            let fill_seq = |sid: u64, table: &[i32], len: usize, seed: u64| {
                let slots: Vec<i32> = (0..len)
                    .map(|p| table[p / bs] * bs as i32 + (p % bs) as i32)
                    .collect();
                let pos: Vec<u32> = (0..len as u32).collect();
                let cu = [0i32, len as i32];
                let sl = [len as i32];
                let sids = [sid];
                let kv_data = up(
                    &b,
                    rng_vec(len * (kv_lora + rope), seed),
                    vec![len, kv_lora + rope],
                );
                let vg_data = up(
                    &b,
                    rng_vec(len * 2 * idx_dim, seed + 1),
                    vec![len, 2 * idx_dim],
                );
                let ctx = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: table,
                    max_blocks_per_seq: table.len(),
                    max_seq_len: len,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &sids,
                    history: &[],
                    logit_rows: None,
                };
                // Write KV rows into target cache via mla_block or direct write
                let q_dummy = up(
                    &b,
                    vec![0.01f32; len * heads * (nope + rope)],
                    vec![len, heads * (nope + rope)],
                );
                b.mla_block(
                    &q_dummy,
                    &kv_data,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    &ctx,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                    "opt_sp_sinks",
                    0,
                    None,
                )
                .unwrap();
                assert!(b
                    .hy4_indexer_update_pools(
                        lp,
                        &vg_data,
                        &pos,
                        &ctx,
                        "opt_sp_ape",
                        "opt_sp_norm",
                        kpool,
                        idx_dim,
                        rope,
                        10000.0,
                        1e-6,
                    )
                    .unwrap());
            };
            fill_seq(101, &table0, 80, 9510);
            fill_seq(102, &table1, 64, 9520);

            // Run 4-token verify query on seq0 -> test both identity export [0,1,2,3] & subset [2]
            let iq = up(
                &b,
                rng_vec(4 * idx_heads * idx_dim, 9530),
                vec![4, idx_heads * idx_dim],
            );
            let iw = up(&b, rng_vec(4 * idx_heads, 9531), vec![4, idx_heads]);
            let cu4 = [0i32, 4];
            let sl4 = [80i32];
            let slots4 = [0i32, 1, 2, 3];
            let ctx4 = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu4,
                slot_mapping: &slots4,
                seq_lens: &sl4,
                block_tables: &table0,
                max_blocks_per_seq: table0.len(),
                max_seq_len: 80,
                block_size: bs,
                backend: &b,
                seq_ids: &[101],
                history: &[],
                logit_rows: None,
            };
            let keep_pools = 8usize;
            let max_sel = (keep_pools + 1) * kpool;
            let host_id = b
                .hy4_indexer_paged_select_device(
                    lp,
                    &iq,
                    &iw,
                    &ctx4,
                    kpool,
                    idx_heads,
                    idx_dim,
                    keep_pools,
                    max_sel,
                    Some(&[0, 1, 2, 3]),
                )
                .unwrap()
                .unwrap();
            let dev_id = b
                .hy4_indexer_paged_select_device_handle(
                    lp,
                    &iq,
                    &iw,
                    &ctx4,
                    kpool,
                    idx_heads,
                    idx_dim,
                    keep_pools,
                    max_sel,
                    Some(&[0, 1, 2, 3]),
                )
                .unwrap()
                .unwrap()
                .unwrap();
            let dev_sub = b
                .hy4_indexer_paged_select_device_handle(
                    lp,
                    &iq,
                    &iw,
                    &ctx4,
                    kpool,
                    idx_heads,
                    idx_dim,
                    keep_pools,
                    max_sel,
                    Some(&[2]),
                )
                .unwrap()
                .unwrap()
                .unwrap();

            // (a) B=1 identity zero-copy (row 2) AND subset compact (row 0) vs host
            let width = 4usize;
            let q1 = up(
                &b,
                rng_vec(width * heads * (nope + rope), 9540),
                vec![width, heads * (nope + rope)],
            );
            let kb1 = up(
                &b,
                rng_vec(width * (kv_lora + rope), 9541),
                vec![width, kv_lora + rope],
            );
            let ref1 = b
                .dfly_mla_block(
                    &q1,
                    &kb1,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    "opt_sp_sinks",
                    &[80],
                    &table0,
                    table0.len(),
                    bs,
                    Some(&[host_id[2].clone()]),
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            let got1_id = b
                .dfly_mla_block_device(
                    &q1,
                    &kb1,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    "opt_sp_sinks",
                    &[80],
                    &table0,
                    table0.len(),
                    bs,
                    None,
                    Some(&[Some((dev_id.clone(), 2))]),
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            let got1_sub = b
                .dfly_mla_block_device(
                    &q1,
                    &kb1,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    "opt_sp_sinks",
                    &[80],
                    &table0,
                    table0.len(),
                    bs,
                    None,
                    Some(&[Some((dev_sub.clone(), 0))]),
                    1,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            assert_eq!(
                b.get_floats(&got1_id).unwrap(),
                b.get_floats(&ref1).unwrap(),
                "dfly_mla_block_device B=1 identity != host"
            );
            assert_eq!(
                b.get_floats(&got1_sub).unwrap(),
                b.get_floats(&ref1).unwrap(),
                "dfly_mla_block_device B=1 subset != host"
            );

            // (b) B=3 mixed: [sparse identity row 1, dense None (seq1), sparse compacted row 0]
            let bsz = 3usize;
            let q3 = up(
                &b,
                rng_vec(bsz * width * heads * (nope + rope), 9550),
                vec![bsz * width, heads * (nope + rope)],
            );
            let kb3 = up(
                &b,
                rng_vec(bsz * width * (kv_lora + rope), 9551),
                vec![bsz * width, kv_lora + rope],
            );
            let mut bt3 = Vec::with_capacity(bsz * table0.len());
            bt3.extend_from_slice(&table0);
            bt3.extend_from_slice(&table1);
            bt3.extend_from_slice(&table0);
            let ref3 = b
                .dfly_mla_block(
                    &q3,
                    &kb3,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    "opt_sp_sinks",
                    &[80, 64, 80],
                    &bt3,
                    table0.len(),
                    bs,
                    Some(&[host_id[1].clone(), Vec::new(), host_id[2].clone()]),
                    bsz,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            let got3 = b
                .dfly_mla_block_device(
                    &q3,
                    &kb3,
                    lp,
                    "opt_sp_wk",
                    "opt_sp_wv",
                    "opt_sp_sinks",
                    &[80, 64, 80],
                    &bt3,
                    table0.len(),
                    bs,
                    None,
                    Some(&[Some((dev_id, 1)), None, Some((dev_sub, 0))]),
                    bsz,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            assert_eq!(
                b.get_floats(&got3).unwrap(),
                b.get_floats(&ref3).unwrap(),
                "dfly_mla_block_device B=3 mixed != host"
            );
        }
    }

    #[test]
    fn e4m3_gpu_dequant_matches_gguf_all_256_bytes() {
        let (b, _g) = backend();
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        // Load as `per_layer_token_embd` (host-resident E4M3 table: 4 rows x 64 cols = 256 bytes)
        let w =
            WeightData::new(vec![4, 64], QuantType::E4M3, bytes::Bytes::from(all_bytes)).unwrap();
        b.load_weight("per_layer_token_embd", w).unwrap();
        let out = b.embedding(&[0, 1, 2, 3], "per_layer_token_embd").unwrap();
        let got = b.get_floats(&out).unwrap();
        assert_eq!(got.len(), 256);
        let expected = e4m3_lut();
        for i in 0..256 {
            assert_eq!(
                got[i].to_bits(),
                expected[i].to_bits(),
                "E4M3 byte 0x{i:02x}: gpu bits=0x{:08x} != gguf bits=0x{:08x}",
                got[i].to_bits(),
                expected[i].to_bits()
            );
        }
    }

    #[test]
    fn dfly_mla_i8_mq_matches_cpu_all_widths() {
        let (b, _g) = backend();
        let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
        let (heads, kv_lora, nope, rope, val_mla) =
            (16usize, 512usize, 192usize, 64usize, 256usize);
        let row_len = kv_lora + rope;
        let bs = 16usize;
        let num_blocks = 32usize;
        let lp = "mq_dfly_i8.attn";
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        b.allocate_kv_cache(lp, num_blocks, bs, 1, row_len).unwrap();
        cpu.allocate_kv_cache(lp, num_blocks, bs, 1, row_len)
            .unwrap();

        let f32_bytes = |v: &[f32]| -> bytes::Bytes {
            bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        };
        let q8_bytes = |v: &[f32], rows: usize, cols: usize| -> bytes::Bytes {
            let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
            for r in 0..rows {
                for blk in 0..(cols / 32) {
                    let s = &v[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                    let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                    let d = amax / 127.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                    for &x in s {
                        out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                    }
                }
            }
            bytes::Bytes::from(out)
        };

        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next_f = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed as u32) as f32 / u32::MAX as f32) * 0.4 - 0.2
        };

        // Load wk_b [heads * kv_lora, nope], wv_b [heads * val_mla, kv_lora], sinks [heads]
        let wk_f: Vec<f32> = (0..heads * kv_lora * nope).map(|_| next_f()).collect();
        let wv_f: Vec<f32> = (0..heads * val_mla * kv_lora).map(|_| next_f()).collect();
        let sinks_f: Vec<f32> = (0..heads).map(|i| -0.5 + 0.05 * i as f32).collect();
        let wk_raw = q8_bytes(&wk_f, heads * kv_lora, nope);
        let wv_raw = q8_bytes(&wv_f, heads * val_mla, kv_lora);
        let sinks_raw = f32_bytes(&sinks_f);
        for be in [&b as &dyn ComputeBackend, &cpu as &dyn ComputeBackend] {
            be.load_weight(
                "mq_wk",
                WeightData::new(vec![heads * kv_lora, nope], QuantType::Q8_0, wk_raw.clone())
                    .unwrap(),
            )
            .unwrap();
            be.load_weight(
                "mq_wv",
                WeightData::new(
                    vec![heads * val_mla, kv_lora],
                    QuantType::Q8_0,
                    wv_raw.clone(),
                )
                .unwrap(),
            )
            .unwrap();
            be.load_weight(
                "mq_sinks",
                WeightData::new(vec![heads], QuantType::F32, sinks_raw.clone()).unwrap(),
            )
            .unwrap();
        }
        // `dfly_mla_block_generic` on CPU loads per-head `mq_wk.h{h}` and `mq_wv.h{h}`
        let wk_head_bytes = kv_lora * (nope / 32) * 34;
        let wv_head_bytes = val_mla * (kv_lora / 32) * 34;
        for h in 0..heads {
            cpu.load_weight(
                &format!("mq_wk.h{h}"),
                WeightData::new(
                    vec![kv_lora, nope],
                    QuantType::Q8_0,
                    wk_raw.slice(h * wk_head_bytes..(h + 1) * wk_head_bytes),
                )
                .unwrap(),
            )
            .unwrap();
            cpu.load_weight(
                &format!("mq_wv.h{h}"),
                WeightData::new(
                    vec![val_mla, kv_lora],
                    QuantType::Q8_0,
                    wv_raw.slice(h * wv_head_bytes..(h + 1) * wv_head_bytes),
                )
                .unwrap(),
            )
            .unwrap();
        }

        // Populate 192 target KV slots (blocks 0..12) so max_kv >= 128 exercises split_k=4!
        let n_kv_fill = 192usize;
        let k_fill: Vec<f32> = (0..n_kv_fill * row_len).map(|_| next_f()).collect();
        let slots: Vec<i32> = (0..n_kv_fill as i32).collect();
        let cu1 = [0i32, n_kv_fill as i32];
        let sl1 = [n_kv_fill as i32];
        let bt1: Vec<i32> = (0..12).collect();
        let fill_k_gpu = b.host_tensor(n_kv_fill, row_len, k_fill.clone()).unwrap();
        let fill_k_cpu = cpu.host_tensor(n_kv_fill, row_len, k_fill).unwrap();
        let fill_q_gpu = b
            .host_tensor(
                n_kv_fill,
                heads * row_len,
                vec![0.0; n_kv_fill * heads * row_len],
            )
            .unwrap();
        let fill_q_cpu = cpu
            .host_tensor(
                n_kv_fill,
                heads * row_len,
                vec![0.0; n_kv_fill * heads * row_len],
            )
            .unwrap();
        let ctx_gpu = ForwardContext {
            profile: engine_core::KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu1,
            slot_mapping: &slots,
            seq_lens: &sl1,
            block_tables: &bt1,
            max_blocks_per_seq: bt1.len(),
            max_seq_len: n_kv_fill,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
        };
        let ctx_cpu = ForwardContext {
            backend: &cpu,
            ..ctx_gpu
        };
        let _ = b
            .mla_attention(
                &fill_q_gpu,
                &fill_k_gpu,
                lp,
                &ctx_gpu,
                kv_lora,
                nope + rope,
                "mq_sinks",
                0,
                None,
            )
            .unwrap();
        let _ = cpu
            .mla_attention(
                &fill_q_cpu,
                &fill_k_cpu,
                lp,
                &ctx_cpu,
                kv_lora,
                nope + rope,
                "mq_sinks",
                0,
                None,
            )
            .unwrap();

        // Test all WQ paths: width = 2 (<2>), 3 (<3>), 4 (<4>, 1 group), 6 (<4>, 2 groups)
        // across B=1 (split_k=4 at pref=160) and B=2 (dense + sparse mixed)
        for &(bsz, width, pref0, pref1, sparse) in &[
            (1usize, 2usize, 160i32, 0i32, false),
            (1, 3, 144, 0, false),
            (1, 4, 80, 0, false),
            (1, 6, 160, 0, true),
            (2, 5, 160, 48, false),
            (2, 4, 140, 120, true),
        ] {
            let t = bsz * width;
            let q_vals: Vec<f32> = (0..t * heads * (nope + rope)).map(|_| next_f()).collect();
            let kb_vals: Vec<f32> = (0..t * row_len).map(|_| next_f()).collect();
            let q_gpu = b
                .host_tensor(t, heads * (nope + rope), q_vals.clone())
                .unwrap();
            let kb_gpu = b.host_tensor(t, row_len, kb_vals.clone()).unwrap();
            let q_cpu = cpu.host_tensor(t, heads * (nope + rope), q_vals).unwrap();
            let kb_cpu = cpu.host_tensor(t, row_len, kb_vals).unwrap();
            let prefs: Vec<i32> = if bsz == 1 {
                vec![pref0]
            } else {
                vec![pref0, pref1]
            };
            let mut bts = Vec::with_capacity(bsz * 12);
            for _ in 0..bsz {
                bts.extend_from_slice(&bt1);
            }
            let sel_vecs: Option<Vec<Vec<i32>>> = if sparse {
                let mut v = vec![(0..pref0).step_by(2).collect::<Vec<i32>>()];
                if bsz == 2 {
                    v.push((1..pref1).step_by(3).collect::<Vec<i32>>());
                }
                Some(v)
            } else {
                None
            };
            let got = b
                .dfly_mla_block(
                    &q_gpu,
                    &kb_gpu,
                    lp,
                    "mq_wk",
                    "mq_wv",
                    "mq_sinks",
                    &prefs,
                    &bts,
                    12,
                    bs,
                    sel_vecs.as_deref(),
                    bsz,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            let want = cpu
                .dfly_mla_block(
                    &q_cpu,
                    &kb_cpu,
                    lp,
                    "mq_wk",
                    "mq_wv",
                    "mq_sinks",
                    &prefs,
                    &bts,
                    12,
                    bs,
                    sel_vecs.as_deref(),
                    bsz,
                    width,
                    kv_lora,
                    nope + rope,
                    nope,
                    val_mla,
                    nope + rope,
                )
                .unwrap();
            let gf = b.get_floats(&got).unwrap();
            let wf = cpu.get_floats(&want).unwrap();
            let max_diff = gf
                .iter()
                .zip(wf.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2.5e-3,
                "dfly_mla_i8_mq B={bsz} W={width} sparse={sparse}: max |delta| = {max_diff:.3e}"
            );
        }
    }

    #[test]
    fn hy4_engram_apply_and_output_hc_norm_match_cpu() {
        let (b, _g) = backend();
        let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
        let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
        };
        let mut s = 0x51a7_3301u64;
        let mut next_f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.8
        };
        // Test both float4-vectorized (`n = 3072`) and scalar (`n = 30`) paths, with & without valid mask.
        for &(t, hc, n) in &[(5usize, 4usize, 3072usize), (3, 4, 30), (2, 3, 28)] {
            let cols = hc * n;
            let x_v: Vec<f32> = (0..t * cols).map(|_| next_f()).collect();
            let sig_v: Vec<f32> = (0..t * n).map(|_| next_f()).collect();
            let gate_v: Vec<f32> = (0..t * hc).map(|_| next_f()).collect();
            let hs_v: Vec<f32> = (0..cols).map(|_| next_f()).collect();
            let val_v: Vec<f32> = (0..t).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();

            let hs_w = mk_f32(vec![cols], &hs_v);
            let p_hs = format!("eng_hs_{n}");
            b.load_weight(&p_hs, hs_w.clone()).unwrap();
            cpu.load_weight(&p_hs, hs_w).unwrap();

            for &use_valid in &[false, true] {
                let x_g = b.host_tensor(t, cols, x_v.clone()).unwrap();
                let sig_g = b.host_tensor(t, n, sig_v.clone()).unwrap();
                let gate_g = b.host_tensor(t, hc, gate_v.clone()).unwrap();
                let val_g = use_valid.then(|| b.host_tensor(t, 1, val_v.clone()).unwrap());
                let got = b
                    .hy4_engram_apply(&x_g, &sig_g, &gate_g, &p_hs, val_g.as_ref(), hc)
                    .unwrap()
                    .expect("cuda fused hy4_engram_apply");

                let x_c = cpu.host_tensor(t, cols, x_v.clone()).unwrap();
                let sig_c = cpu.host_tensor(t, n, sig_v.clone()).unwrap();
                let gate_c = cpu.host_tensor(t, hc, gate_v.clone()).unwrap();
                let gw = cpu
                    .reshape(
                        &cpu.repeat_groups(&cpu.reshape(&gate_c, t * hc, 1).unwrap(), n)
                            .unwrap(),
                        t,
                        cols,
                    )
                    .unwrap();
                let sc = cpu.add_bias(&gw, &p_hs).unwrap();
                let mut d = cpu
                    .mul(&cpu.repeat_groups(&sig_c, hc).unwrap(), &sc)
                    .unwrap();
                if use_valid {
                    let vc = cpu.host_tensor(t, 1, val_v.clone()).unwrap();
                    d = cpu.mul_rows(&d, &vc).unwrap();
                }
                let want = cpu.add(&x_c, &d).unwrap();
                let diff = maxdiff(
                    &b.get_floats(&got).unwrap(),
                    &cpu.get_floats(&want).unwrap(),
                );
                assert!(
                    diff < 1e-6,
                    "hy4_engram_apply t={t} hc={hc} n={n} valid={use_valid}: maxdiff={diff:.3e}"
                );
            }

            // Output HC + RMSNorm fused check
            let wfn_v: Vec<f32> = (0..hc * cols).map(|_| next_f()).collect();
            let bp_v: Vec<f32> = (0..hc).map(|_| next_f()).collect();
            let nw_v: Vec<f32> = (0..n).map(|_| 0.5 + next_f().abs()).collect();
            let p_fn = format!("out_hc_fn_{hc}_{n}");
            let p_bp = format!("out_hc_bp_{hc}_{n}");
            let p_nw = format!("out_hc_nw_{hc}_{n}");
            for (name, shape, data) in [
                (&p_fn, vec![hc, cols], &wfn_v),
                (&p_bp, vec![hc], &bp_v),
                (&p_nw, vec![n], &nw_v),
            ] {
                let w = mk_f32(shape, data);
                b.load_weight(name, w.clone()).unwrap();
                cpu.load_weight(name, w).unwrap();
            }
            let x_g = b.host_tensor(t, cols, x_v.clone()).unwrap();
            let got = b
                .hy4_output_hc_norm(&x_g, &p_fn, &p_bp, &p_nw, 0.35, hc, 0.05, 1e-6)
                .unwrap()
                .expect("cuda fused hy4_output_hc_norm");

            let x_c = cpu.host_tensor(t, cols, x_v).unwrap();
            let normed = cpu.rmsnorm_plain(&x_c, 1e-6).unwrap();
            let mixes = cpu
                .linear(&normed, &p_fn, KernelDispatchProfile::LowLatencySingle)
                .unwrap();
            let pre = cpu
                .add_bias(&cpu.scale(&mixes, 0.35).unwrap(), &p_bp)
                .unwrap();
            let pre = cpu.add_scalar(&cpu.sigmoid(&pre).unwrap(), 0.05).unwrap();
            let cur = cpu
                .scale(
                    &cpu.group_mean(&cpu.mul_group_scale(&x_c, &pre, hc).unwrap(), hc)
                        .unwrap(),
                    hc as f32,
                )
                .unwrap();
            let want = cpu.rmsnorm(&cur, &p_nw, 1e-6).unwrap();
            let diff = maxdiff(
                &b.get_floats(&got).unwrap(),
                &cpu.get_floats(&want).unwrap(),
            );
            assert!(
                diff < 5e-6,
                "hy4_output_hc_norm t={t} hc={hc} n={n}: maxdiff={diff:.3e}"
            );
        }
    }

    #[test]
    fn mla_i8_compact_mh8_and_bk16_sparse_tc_match_cpu() {
        let (b, _g) = backend();
        let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
        };
        let kv_lora = 512usize;
        let rope = 64usize;
        let row_len = kv_lora + rope;
        let bs = 16usize;
        let n_kv = 320usize; // triggers split_k = 8 on mh8 and multiple BK=16/32 tiles on TC
        let mut s = 0x77b0_1999u64;
        let mut next_f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.4
        };
        let k_fill: Vec<f32> = (0..n_kv * row_len).map(|_| next_f()).collect();
        let slots: Vec<i32> = (0..n_kv as i32).collect();
        let bt: Vec<i32> = (0..(n_kv / bs) as i32).collect();

        // Test 16-head (<1,1,16,2>), 32-head (<1,2,16,2> Hy4 sparse), and 64-head (<4,1,32,1> & mh8)
        for &heads in &[16usize, 32, 64] {
            let lp = format!("compact_mla_{heads}.attn");
            let sk = format!("compact_sinks_{heads}");
            let sinks: Vec<f32> = (0..heads).map(|i| -2.5 + 0.05 * (i as f32)).collect();
            let sw = mk_f32(vec![heads], &sinks);
            b.load_weight(&sk, sw.clone()).unwrap();
            cpu.load_weight(&sk, sw).unwrap();
            b.allocate_kv_cache(&lp, 32, bs, 1, row_len).unwrap();
            cpu.allocate_kv_cache(&lp, 32, bs, 1, row_len).unwrap();

            let cu_f = [0i32, n_kv as i32];
            let sl_f = [n_kv as i32];
            let qz_g = b
                .host_tensor(n_kv, heads * row_len, vec![0.0; n_kv * heads * row_len])
                .unwrap();
            let kf_g = b.host_tensor(n_kv, row_len, k_fill.clone()).unwrap();
            let qz_c = cpu
                .host_tensor(n_kv, heads * row_len, vec![0.0; n_kv * heads * row_len])
                .unwrap();
            let kf_c = cpu.host_tensor(n_kv, row_len, k_fill.clone()).unwrap();
            let ctx_g = ForwardContext {
                profile: KernelDispatchProfile::HighThroughputBatched,
                cu_seqlens_q: &cu_f,
                slot_mapping: &slots,
                seq_lens: &sl_f,
                block_tables: &bt,
                max_blocks_per_seq: bt.len(),
                max_seq_len: n_kv,
                block_size: bs,
                backend: &b,
                seq_ids: &[1],
                history: &[],
                logit_rows: None,
            };
            let ctx_c = ForwardContext {
                backend: &cpu,
                ..ctx_g
            };
            let _ = b
                .mla_attention(&qz_g, &kf_g, &lp, &ctx_g, kv_lora, row_len, &sk, 0, None)
                .unwrap();
            let _ = cpu
                .mla_attention(&qz_c, &kf_c, &lp, &ctx_c, kv_lora, row_len, &sk, 0, None)
                .unwrap();

            // A) Compact-SMEM mh8 decode (T = 1 & T = 5, dense + sparse)
            // B) TC FlashMLA prefill (T = 16, dense <4,1,32,1> & sparse <1,2,16,2> / <1,1,16,2>)
            for &(t, sparse) in &[(1usize, false), (5, true), (16, false), (16, true)] {
                let q_v: Vec<f32> = (0..t * heads * row_len).map(|_| next_f()).collect();
                let k_v: Vec<f32> = (0..t * row_len).map(|_| next_f()).collect();
                let q_g = b.host_tensor(t, heads * row_len, q_v.clone()).unwrap();
                let k_g = b.host_tensor(t, row_len, k_v.clone()).unwrap();
                let q_c = cpu.host_tensor(t, heads * row_len, q_v).unwrap();
                let k_c = cpu.host_tensor(t, row_len, k_v).unwrap();
                let cu = [0i32, t as i32];
                let sl = [(n_kv - 32 + t) as i32];
                let sm: Vec<i32> = (0..t).map(|i| (n_kv - 32 + i) as i32).collect();
                let sel_rows: Vec<Vec<i32>> = if sparse {
                    (0..t)
                        .map(|ti| {
                            let lim = (n_kv - 32 + ti + 1) as i32;
                            (0..lim).step_by(3).collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let sel_opt = sparse.then_some(sel_rows.as_slice());
                let cg = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &sm,
                    seq_lens: &sl,
                    block_tables: &bt,
                    max_blocks_per_seq: bt.len(),
                    max_seq_len: n_kv,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[1],
                    history: &[],
                    logit_rows: None,
                };
                let cc = ForwardContext {
                    backend: &cpu,
                    ..cg
                };
                let got = b
                    .mla_attention(&q_g, &k_g, &lp, &cg, kv_lora, row_len, &sk, 0, sel_opt)
                    .unwrap();
                let want = cpu
                    .mla_attention(&q_c, &k_c, &lp, &cc, kv_lora, row_len, &sk, 0, sel_opt)
                    .unwrap();
                let diff = maxdiff(
                    &b.get_floats(&got).unwrap(),
                    &cpu.get_floats(&want).unwrap(),
                );
                assert!(
                    diff < 2.5e-3,
                    "mla_i8 heads={heads} t={t} sparse={sparse}: maxdiff={diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn dfly_cuda_graph_and_two_step_head_match_cpu_exact() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let b = CudaBackend::new(CudaOptions {
            packed: true,
            host_experts: true, // keeps `token_embd` as HostPacked Q8_0 -> tests cudaHostRegisterMapped!
            ..Default::default()
        })
        .expect("cuda backend");
        let cpu = backend_cpu::CpuBackend::new(backend_cpu::CpuBackendOptions::default());
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();

        let hidden = 128usize;
        let vocab = 32768usize; // >= 32768 so Q8Screen2 builds and triggers `dfly_head_two_steps`!
        let kv_lora = 512usize;
        let nope = 64usize;
        let rope = 64usize;
        let key_mla = nope + rope;
        let val_mla = 64usize;
        let heads = 16usize;
        let bs = 16usize;
        let eps = 1e-6f32;

        let mut s = 0x9931_a00bu64;
        let mut next_f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as i32) as f32) / (i32::MAX as f32) * 0.35
        };
        let quant_q8 = |rows: usize, cols: usize, vals: &[f32]| -> WeightData {
            let nb = cols / 32;
            let mut raw = Vec::with_capacity(rows * nb * 34);
            for r in 0..rows {
                for blk in 0..nb {
                    let sl = &vals[r * cols + blk * 32..r * cols + (blk + 1) * 32];
                    let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    raw.extend_from_slice(&gguf::dequant::f32_to_f16(d).to_le_bytes());
                    for &v in sl {
                        raw.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                    }
                }
            }
            WeightData::new(vec![rows, cols], QuantType::Q8_0, bytes::Bytes::from(raw)).unwrap()
        };

        // Build Q8_0 `token_embd` (HostPacked on CUDA) and `output` (Device Q8_0 + Q8Screen2 on CUDA)
        // Use a deterministic patterned table so vocab rows have clear distinct argmax winners.
        let mut emb_f = vec![0.0f32; vocab * hidden];
        let mut out_f = vec![0.0f32; vocab * hidden];
        for r in 0..vocab {
            let base = r * hidden;
            let hot = r % hidden;
            emb_f[base + hot] = 0.6 + ((r % 17) as f32) * 0.02;
            emb_f[base + ((hot + 7) % hidden)] = -0.35;
            out_f[base + hot] = 0.5 + ((r % 31) as f32) * 0.015;
            out_f[base + ((hot + 13) % hidden)] = 0.25;
        }
        // Make a few specific rows strongly distinguishable for crisp argmax ties=0
        for &(tok, c0, c1, val) in &[
            (1024usize, 3usize, 11usize, 3.2f32),
            (7777, 19, 41, 3.4),
            (18432, 55, 89, 3.1),
            (29100, 7, 100, 3.5),
        ] {
            out_f[tok * hidden + c0] = val;
            out_f[tok * hidden + c1] = val * 0.8;
        }
        let emb_w = quant_q8(vocab, hidden, &emb_f);
        let out_w = quant_q8(vocab, hidden, &out_f);
        b.load_weight("token_embd", emb_w.clone()).unwrap();
        cpu.load_weight("token_embd", emb_w).unwrap();
        b.load_weight("output", out_w.clone()).unwrap();
        cpu.load_weight("output", out_w).unwrap();

        // Load minimal DFly2 fusion + 1 MLA layer + hc + conf weights
        let load_f32 = |name: &str, shape: Vec<usize>, v: Vec<f32>| {
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let w = WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap();
            b.load_weight(name, w.clone()).unwrap();
            cpu.load_weight(name, w).unwrap();
        };
        let load_q8 = |name: &str, rows: usize, cols: usize, v: &[f32]| {
            let w = quant_q8(rows, cols, v);
            b.load_weight(name, w.clone()).unwrap();
            cpu.load_weight(name, w).unwrap();
        };
        load_f32("dfly.mtp_fusion.enorm", vec![hidden], vec![1.0; hidden]);
        load_f32("dfly.mtp_fusion.hnorm", vec![hidden], vec![1.0; hidden]);
        let eh_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
        load_q8("dfly.mtp_fusion.eh_proj", hidden, 2 * hidden, &eh_v);
        load_f32("dfly.mtp_fusion.gate", vec![1, hidden], vec![0.5; hidden]);

        let wk_v: Vec<f32> = (0..heads * kv_lora * nope).map(|_| next_f()).collect();
        let wv_v: Vec<f32> = (0..heads * val_mla * kv_lora).map(|_| next_f()).collect();
        b.load_weight("dfly.0.attn_k_b", quant_q8(heads * kv_lora, nope, &wk_v))
            .unwrap();
        b.load_weight("dfly.0.attn_v_b", quant_q8(heads * val_mla, kv_lora, &wv_v))
            .unwrap();
        for h in 0..heads {
            cpu.load_weight(
                &format!("dfly.0.attn_k_b.h{h}"),
                quant_q8(
                    kv_lora,
                    nope,
                    &wk_v[h * kv_lora * nope..(h + 1) * kv_lora * nope],
                ),
            )
            .unwrap();
            cpu.load_weight(
                &format!("dfly.0.attn_v_b.h{h}"),
                quant_q8(
                    val_mla,
                    kv_lora,
                    &wv_v[h * val_mla * kv_lora..(h + 1) * val_mla * kv_lora],
                ),
            )
            .unwrap();
        }
        load_f32("dfly.0.attn_sinks", vec![heads], vec![-2.0; heads]);
        load_f32("dfly.0.kv_a_norm", vec![kv_lora], vec![1.0; kv_lora]);
        let qb_v: Vec<f32> = (0..heads * key_mla * hidden).map(|_| next_f()).collect();
        let kv_v: Vec<f32> = (0..(kv_lora + rope) * hidden).map(|_| next_f()).collect();
        let ao_v: Vec<f32> = (0..hidden * heads * val_mla).map(|_| next_f()).collect();
        load_q8("dfly.0.q_b", heads * key_mla, hidden, &qb_v);
        load_q8("dfly.0.kv_a", kv_lora + rope, hidden, &kv_v);
        load_q8("dfly.0.attn_output", hidden, heads * val_mla, &ao_v);
        load_f32("dfly.final_norm", vec![hidden], vec![1.0; hidden]);

        // Head correction + confidence weights
        load_f32("dfly.hc.hidden_norm", vec![hidden], vec![1.0; hidden]);
        load_f32("dfly.hc.embed_norm", vec![hidden], vec![1.0; hidden]);
        let hcg_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
        let hcu_v: Vec<f32> = (0..hidden * 2 * hidden).map(|_| next_f()).collect();
        let hcd_v: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let cp_v: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        load_q8("dfly.hc.gate", hidden, 2 * hidden, &hcg_v);
        load_q8("dfly.hc.up", hidden, 2 * hidden, &hcu_v);
        load_q8("dfly.hc.down", hidden, hidden, &hcd_v);
        load_f32("dfly.conf.proj", vec![1, hidden], cp_v);
        load_f32("dfly.conf.bias", vec![1], vec![0.4]);

        b.finish_loading().unwrap();
        assert!(
            b.try_map_host_q8_embd("token_embd").is_some(),
            "token_embd should be zero-copy mapped"
        );

        // Fill target KV cache (`blk.0.attn`) with 96 tokens
        let lp = "blk.0.attn";
        b.allocate_kv_cache(lp, 16, bs, 1, kv_lora + rope).unwrap();
        cpu.allocate_kv_cache(lp, 16, bs, 1, kv_lora + rope)
            .unwrap();
        let n_kv = 96usize;
        let k_fill: Vec<f32> = (0..n_kv * (kv_lora + rope)).map(|_| next_f()).collect();
        let slots: Vec<i32> = (0..n_kv as i32).collect();
        let bt: Vec<i32> = (0..6).collect();
        let cu1 = [0i32, n_kv as i32];
        let sl1 = [n_kv as i32];
        let qz_g = b
            .host_tensor(
                n_kv,
                heads * (kv_lora + rope),
                vec![0.0; n_kv * heads * (kv_lora + rope)],
            )
            .unwrap();
        let kf_g = b.host_tensor(n_kv, kv_lora + rope, k_fill.clone()).unwrap();
        let qz_c = cpu
            .host_tensor(
                n_kv,
                heads * (kv_lora + rope),
                vec![0.0; n_kv * heads * (kv_lora + rope)],
            )
            .unwrap();
        let kf_c = cpu.host_tensor(n_kv, kv_lora + rope, k_fill).unwrap();
        let ctx_g = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu1,
            slot_mapping: &slots,
            seq_lens: &sl1,
            block_tables: &bt,
            max_blocks_per_seq: bt.len(),
            max_seq_len: n_kv,
            block_size: bs,
            backend: &b,
            seq_ids: &[1],
            history: &[],
            logit_rows: None,
        };
        let ctx_c = ForwardContext {
            backend: &cpu,
            ..ctx_g
        };
        let _ = b
            .mla_attention(
                &qz_g,
                &kf_g,
                lp,
                &ctx_g,
                kv_lora,
                kv_lora + rope,
                "dfly.0.attn_sinks",
                0,
                None,
            )
            .unwrap();
        let _ = cpu
            .mla_attention(
                &qz_c,
                &kf_c,
                lp,
                &ctx_c,
                kv_lora,
                kv_lora + rope,
                "dfly.0.attn_sinks",
                0,
                None,
            )
            .unwrap();

        // Run 4 consecutive rounds (Warming -> Capturing -> Replay 1 -> Replay 2) for B=1 and B=2
        let mask_gpu = b.embedding(&[42], "token_embd").unwrap();
        let mask_cpu = cpu.embedding(&[42], "token_embd").unwrap();
        for &bsz in &[1usize, 2] {
            let width = 4usize; // max_k = 3
            let cap_blocks = 64usize;
            let mut padded_bt = vec![0i32; bsz * cap_blocks];
            for bi in 0..bsz {
                padded_bt[bi * cap_blocks..bi * cap_blocks + bt.len()].copy_from_slice(&bt);
            }
            let tag: u32 = ((bsz as u32) << 20)
                | ((width as u32) << 16)
                | (cap_blocks.trailing_zeros() << 8)
                | 1;
            let prof = if bsz == 1 {
                KernelDispatchProfile::LowLatencySingle
            } else {
                KernelDispatchProfile::HighThroughputBatched
            };
            for round in 0..4usize {
                let seeds: Vec<u32> = (0..bsz)
                    .map(|bi| (100 + round * 17 + bi * 53) as u32)
                    .collect();
                let prefs: Vec<i32> = (0..bsz)
                    .map(|bi| (80 + round * 2 - bi * 8) as i32)
                    .collect();
                let mut pos = Vec::with_capacity(bsz * width);
                for &pr in &prefs {
                    for r in 0..width {
                        pos.push((pr as usize + r) as u32);
                    }
                }
                let th_v: Vec<f32> = (0..bsz * hidden).map(|_| next_f()).collect();
                let th_g = b.host_tensor(bsz, hidden, th_v.clone()).unwrap();
                let th_c = cpu.host_tensor(bsz, hidden, th_v).unwrap();
                let gate_ids = vec![0u32; bsz];

                // GPU piecewise graph scope (Sections 1 + 2)
                let gh = b.dfly_graph_begin(tag, bsz * width, &th_g, true).unwrap();
                let run_trunk = |be: &dyn ComputeBackend,
                                 th: &TensorHandle,
                                 mk: &TensorHandle|
                 -> Result<(TensorHandle, TensorHandle)> {
                    let se = be.embedding(&seeds, "token_embd")?;
                    let en = be.rmsnorm(&se, "dfly.mtp_fusion.enorm", eps)?;
                    let hn = be.rmsnorm(th, "dfly.mtp_fusion.hnorm", eps)?;
                    let eh = be.concat_cols(&en, &hn)?;
                    let fused = be.linear(&eh, "dfly.mtp_fusion.eh_proj", prof)?;
                    let gate = be.embedding(&gate_ids, "dfly.mtp_fusion.gate")?;
                    let slot0 = be.add(&se, &be.mul(&fused, &gate)?)?;
                    let x = be.dfly_build_block(&slot0, mk, width)?;
                    let q = be.linear(&x, "dfly.0.q_b", prof)?;
                    let q = be.rope_tail(&q, &pos, heads, key_mla, rope, 10000.0)?;
                    let kva = be.linear(&x, "dfly.0.kv_a", prof)?;
                    let kb = be.hy4_kv_norm_rope(
                        &kva,
                        "dfly.0.kv_a_norm",
                        &pos,
                        kv_lora,
                        rope,
                        10000.0,
                        eps,
                    )?;
                    let attn = be.dfly_mla_block_device(
                        &q,
                        &kb,
                        lp,
                        "dfly.0.attn_k_b",
                        "dfly.0.attn_v_b",
                        "dfly.0.attn_sinks",
                        &prefs,
                        &padded_bt,
                        cap_blocks,
                        bs,
                        None,
                        None,
                        bsz,
                        width,
                        kv_lora,
                        key_mla,
                        nope,
                        val_mla,
                        key_mla,
                    )?;
                    let o = be.linear(&attn, "dfly.0.attn_output", prof)?;
                    let st = be.rmsnorm(&be.add(&x, &o)?, "dfly.final_norm", eps)?;
                    Ok((se, st))
                };
                let g_res = run_trunk(&b, &gh, &mask_gpu);
                b.dfly_graph_end(g_res.is_ok()).unwrap();
                let (se_g, st_g) = g_res.unwrap();
                let (se_c, st_c) = run_trunk(&cpu, &th_c, &mask_cpu).unwrap();

                let st_diff = maxdiff(
                    &b.get_floats(&st_g).unwrap(),
                    &cpu.get_floats(&st_c).unwrap(),
                );
                assert!(
                    st_diff < 5e-3,
                    "dfly graph B={bsz} round={round}: state maxdiff={st_diff:.3e}"
                );

                // GPU 2-step zero-sync head vs sequential CPU reference
                let (p0_g, id0_g, p1_g, id1_g) = b
                    .dfly_head_two_steps(
                        &st_g,
                        &se_g,
                        bsz,
                        width,
                        eps,
                        "token_embd",
                        "output",
                        prof,
                    )
                    .unwrap()
                    .expect("cuda dfly_head_two_steps active");

                let run_cpu_step = |step: usize, prev: &TensorHandle| -> (Vec<f32>, Vec<u32>) {
                    let rows: Vec<u32> =
                        (0..bsz).map(|bi| (bi * width + step + 1) as u32).collect();
                    let sl = cpu.gather_rows(&st_c, &rows).unwrap();
                    let c = cpu
                        .concat_cols(
                            &cpu.rmsnorm(&sl, "dfly.hc.hidden_norm", eps).unwrap(),
                            &cpu.rmsnorm(prev, "dfly.hc.embed_norm", eps).unwrap(),
                        )
                        .unwrap();
                    let mut gu = cpu
                        .linears(&c, &["dfly.hc.gate", "dfly.hc.up"], prof)
                        .unwrap();
                    let hu = gu.pop().unwrap();
                    let hg = gu.pop().unwrap();
                    let hd = cpu
                        .linear(&cpu.silu_mul(&hg, &hu).unwrap(), "dfly.hc.down", prof)
                        .unwrap();
                    let corr = cpu.add(&sl, &hd).unwrap();
                    let clog = cpu
                        .add_bias(
                            &cpu.linear(&corr, "dfly.conf.proj", prof).unwrap(),
                            "dfly.conf.bias",
                        )
                        .unwrap();
                    let probs: Vec<f32> = cpu
                        .get_floats(&clog)
                        .unwrap()
                        .into_iter()
                        .map(|v| 1.0 / (1.0 + (-v).exp()))
                        .collect();
                    let ids = cpu.argmax_linear(&corr, "output", prof).unwrap();
                    (probs, ids)
                };
                let (p0_c, id0_c) = run_cpu_step(0, &se_c);
                let prev1_c = cpu.embedding(&id0_c, "token_embd").unwrap();
                let (p1_c, id1_c) = run_cpu_step(1, &prev1_c);

                assert_eq!(id0_g, id0_c, "step 0 argmax mismatch B={bsz} round={round}");
                assert_eq!(id1_g, id1_c, "step 1 argmax mismatch B={bsz} round={round}");
                for i in 0..bsz {
                    assert!(
                        (p0_g[i] - p0_c[i]).abs() < 2.5e-3 && (p1_g[i] - p1_c[i]).abs() < 2.5e-3,
                        "conf mismatch B={bsz} round={round} seq={i}: p0=({},{}) p1=({},{})",
                        p0_g[i],
                        p0_c[i],
                        p1_g[i],
                        p1_c[i]
                    );
                }
            }
            assert_eq!(
                b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER),
                1,
                "DFly2 graph cache must stay capped at 1 entry for B={bsz}"
            );
            let dummy_h = b
                .host_tensor(bsz, hidden, vec![0.0f32; bsz * hidden])
                .unwrap();
            let _ = b
                .dfly_graph_begin(tag ^ 1, bsz * width, &dummy_h, true)
                .unwrap();
            b.dfly_graph_end(false).unwrap();
            assert!(
                b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER) <= 1,
                "switching DFly2 graph tag must evict previous entry"
            );
            assert!(
                b.dfly_graph_inputs.lock().unwrap().len() <= 1,
                "dfly_graph_inputs must stay capped at 1 slot"
            );
            b.evict_dfly_graphs();
            assert_eq!(
                b.graph.owner_entry_count(graph::DFLY_GRAPH_OWNER),
                0,
                "evict_dfly_graphs must release all DFly2 graph entries"
            );
            assert!(b.dfly_graph_inputs.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn test_env_bool_explicit_zero_and_one() {
        assert_eq!(parse_env_bool("1"), Some(true));
        assert_eq!(parse_env_bool("true"), Some(true));
        assert_eq!(parse_env_bool("ON"), Some(true));
        assert_eq!(parse_env_bool("0"), Some(false));
        assert_eq!(parse_env_bool("false"), Some(false));
        assert_eq!(parse_env_bool("off"), Some(false));
        assert_eq!(parse_env_bool(""), Some(false));
        assert_eq!(parse_env_bool("maybe"), None);
    }

    #[test]
    fn test_gpu_local_moe_nvfp4_matches_host_grouped() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !CudaBackend::kernels_available() {
            return;
        }
        let Ok(_b) = CudaBackend::new(CudaOptions::default()) else {
            return;
        };
        let n_experts = 16usize;
        let hidden = 128usize;
        let ffn = 128usize;
        let top_k = 4usize;
        let gu_row_bytes = (hidden / 64) * 36;
        let d_row_bytes = (ffn / 64) * 36;
        let blob_bytes = (2 * ffn * gu_row_bytes) + (hidden * d_row_bytes);

        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // Allocate `n_experts` synthetic NVFP4 blobs in GPU0 VRAM.
        let mut blob_bufs = Vec::with_capacity(n_experts);
        let mut blob_ptrs = Vec::with_capacity(n_experts);
        let mut layer_scales = Vec::with_capacity(n_experts * 4);
        for _ in 0..n_experts {
            let mut raw = vec![0u8; blob_bytes];
            for blk in raw.as_chunks_mut::<36>().0 {
                for b in &mut blk[..4] {
                    // Valid positive UE4M3 scale around 0.25..1.0
                    *b = 0x28 + (next_u32() % 12) as u8;
                }
                for b in &mut blk[4..] {
                    *b = (next_u32() & 0xff) as u8;
                }
            }
            let buf = DeviceBuffer::from_bytes(&raw).unwrap();
            blob_ptrs.push(buf.as_ptr() as *const u8);
            blob_bufs.push(buf);
            layer_scales.extend_from_slice(&[0.25f32, 0.25, 0.25, 0.0]);
        }
        let d_layer_blobs = DeviceBuffer::from_bytes(ptr_bytes(&blob_ptrs)).unwrap();
        let d_layer_scales = DeviceBuffer::from_slice(&layer_scales).unwrap();

        // Test m = 1, 2, 4, 6, 8 with skewed expert popularity (expert 0 gets all `m` tokens
        // so m >= 3 exercises BOTH light mc <= 2 and heavy mc > 2 split buckets simultaneously).
        for m in [1usize, 2, 4, 6, 8] {
            let x_host: Vec<f32> = (0..m * hidden)
                .map(|_| ((next_u32() % 2000) as f32 - 1000.0) * 0.001)
                .collect();
            let d_x = DeviceBuffer::from_slice(&x_host).unwrap();

            let mut topk_ids = Vec::with_capacity(m * top_k);
            let mut topk_wts = Vec::with_capacity(m * top_k);
            for tok in 0..m {
                // Expert 0 always hit (heavy group mc=m), expert 1 hit by even tokens (mc=m/2),
                // plus 2 distinct light experts per token (mc=1 or 2).
                let e0 = 0u32;
                let e1 = if tok % 2 == 0 {
                    1u32
                } else {
                    (2 + (tok % 4)) as u32
                };
                let e2 = (6 + (tok % 5)) as u32;
                let e3 = (11 + (tok % 5)) as u32;
                topk_ids.extend_from_slice(&[e0, e1, e2, e3]);
                topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
            }

            // Reference: host-grouped `lk_local_moe_nvfp4`
            let mut by_exp: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_experts];
            for tok in 0..m {
                for j in 0..top_k {
                    let ex = topk_ids[tok * top_k + j] as usize;
                    by_exp[ex].push((tok as i32, topk_wts[tok * top_k + j]));
                }
            }
            let mut h_ptrs = Vec::new();
            let mut h_scales = Vec::new();
            let mut h_first = Vec::new();
            let mut h_len = Vec::new();
            let mut h_toks = Vec::new();
            let mut h_wts = Vec::new();
            for (ex, members) in by_exp.iter().enumerate() {
                if members.is_empty() {
                    continue;
                }
                h_ptrs.push(blob_ptrs[ex] as *const c_void);
                h_scales.extend_from_slice(&layer_scales[ex * 4..(ex + 1) * 4]);
                h_first.push(h_toks.len() as i32);
                h_len.push(members.len() as i32);
                for &(t, w) in members {
                    h_toks.push(t);
                    h_wts.push(w);
                }
            }
            let out_host_path = DeviceBuffer::zeroed(m * hidden).unwrap();
            check(
                unsafe {
                    ffi::lk_local_moe_nvfp4(
                        d_x.as_ptr(),
                        out_host_path.as_mut_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn as i32,
                        0.0,
                        h_ptrs.as_ptr(),
                        h_scales.as_ptr(),
                        h_first.as_ptr(),
                        h_len.as_ptr(),
                        h_ptrs.len() as i32,
                        h_toks.as_ptr(),
                        h_wts.as_ptr(),
                        h_toks.len() as i32,
                    )
                },
                "test lk_local_moe_nvfp4",
            )
            .unwrap();

            // Candidate: zero-host-sync GPU-grouped `lk_gpu_local_moe_nvfp4`
            let topk_ids_i32: Vec<i32> = topk_ids.iter().map(|&u| u as i32).collect();
            let d_ids = DeviceBuffer::from_slice_bytemuck(&topk_ids_i32).unwrap();
            let d_wts = DeviceBuffer::from_slice(&topk_wts).unwrap();
            let out_gpu_path = DeviceBuffer::zeroed(m * hidden).unwrap();
            check(
                unsafe {
                    ffi::lk_gpu_local_moe_nvfp4(
                        d_x.as_ptr(),
                        out_gpu_path.as_mut_ptr(),
                        m as i32,
                        hidden as i32,
                        ffn as i32,
                        0.0,
                        top_k as i32,
                        n_experts as i32,
                        d_layer_blobs.as_ptr() as *const *const c_void,
                        d_layer_scales.as_ptr(),
                        d_ids.as_ptr() as *const u32,
                        d_wts.as_ptr(),
                    )
                },
                "test lk_gpu_local_moe_nvfp4",
            )
            .unwrap();

            let ref_v = out_host_path.to_vec(m * hidden).unwrap();
            let got_v = out_gpu_path.to_vec(m * hidden).unwrap();
            let max_diff = ref_v
                .iter()
                .zip(got_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "gpu local moe mismatch at m={m}: max_diff={max_diff}"
            );
        }
        drop(blob_bufs);
    }

    #[test]
    fn mla_attention_i8_mq2_bit_identical_to_single_query() {
        let ((b, _guard), cpu) = (backend(), backend_cpu::CpuBackend::default());
        b.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        cpu.set_kv_cache_dtype(engine_core::KvDtype::Int8).unwrap();
        let mk_f32 = |shape: Vec<usize>, v: &[f32]| -> WeightData {
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            WeightData::new(shape, QuantType::F32, bytes::Bytes::from(raw)).unwrap()
        };
        let kv_lora = 512usize;
        let rope = 64usize;
        let row_len = kv_lora + rope;
        let bs = 16usize;

        for &heads in &[16usize, 64] {
            let sk = format!("mq2_sinks_{heads}");
            let sinks: Vec<f32> = (0..heads).map(|i| -2.0 + 0.03 * (i as f32)).collect();
            let sw = mk_f32(vec![heads], &sinks);
            b.load_weight(&sk, sw.clone()).unwrap();
            cpu.load_weight(&sk, sw).unwrap();

            // 1) Paged Dense KV (seq_len = 1100 -> split_k = 16)
            let lp_dense = format!("mq2_dense_{heads}.attn");
            let n_blocks = 128usize;
            b.allocate_kv_cache(&lp_dense, n_blocks, bs, 1, row_len)
                .unwrap();
            cpu.allocate_kv_cache(&lp_dense, n_blocks, bs, 1, row_len)
                .unwrap();
            let pref0 = 1095usize;
            let pref1 = 300usize;
            // Seq 0 occupies blocks 0..72 (1152 slots), Seq 1 occupies blocks 72..96 (384 slots).
            let max_blk = 72usize;
            let mut bt2 = vec![0i32; 2 * max_blk];
            for (i, slot) in bt2.iter_mut().enumerate().take(72) {
                *slot = i as i32;
            }
            for (i, slot) in bt2[max_blk..].iter_mut().enumerate().take(24) {
                *slot = (72 + i) as i32;
            }
            let k_pref0 = rng_vec(pref0 * row_len, 4001 + heads as u64);
            let k_pref1 = rng_vec(pref1 * row_len, 4002 + heads as u64);
            let fill_pref = |seq_idx: usize, k_data: &[f32]| {
                let n = k_data.len() / row_len;
                let base_blk = if seq_idx == 0 { 0 } else { 72 };
                let slots: Vec<i32> = (0..n).map(|i| (base_blk * bs + i) as i32).collect();
                let bt: Vec<i32> = (0..max_blk)
                    .map(|i| {
                        if seq_idx == 0 {
                            i as i32
                        } else {
                            (72 + i.min(23)) as i32
                        }
                    })
                    .collect();
                let cu = [0i32, n as i32];
                let sl = [n as i32];
                let qz_g = b
                    .host_tensor(n, heads * row_len, vec![0.0; n * heads * row_len])
                    .unwrap();
                let kf_g = b.host_tensor(n, row_len, k_data.to_vec()).unwrap();
                let qz_c = cpu
                    .host_tensor(n, heads * row_len, vec![0.0; n * heads * row_len])
                    .unwrap();
                let kf_c = cpu.host_tensor(n, row_len, k_data.to_vec()).unwrap();
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &bt,
                    max_blocks_per_seq: max_blk,
                    max_seq_len: n,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[seq_idx as u64 + 10],
                    history: &[],
                    logit_rows: None,
                };
                let ctx_c = ForwardContext {
                    backend: &cpu,
                    ..ctx_g
                };
                let _ = b
                    .mla_attention(
                        &qz_g, &kf_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                    )
                    .unwrap();
                let _ = cpu
                    .mla_attention(
                        &qz_c, &kf_c, &lp_dense, &ctx_c, kv_lora, row_len, &sk, 0, None,
                    )
                    .unwrap();
            };
            fill_pref(0, &k_pref0);
            fill_pref(1, &k_pref1);

            // Solo verify batches (n_tokens = 2, 3, 5) on seq 0
            for &nt in &[2usize, 3, 5] {
                let q_v = rng_vec(nt * heads * row_len, 4100 + nt as u64 + heads as u64);
                let k_v = rng_vec(nt * row_len, 4200 + nt as u64 + heads as u64);
                let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
                let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
                let q_c = cpu.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
                let k_c = cpu.host_tensor(nt, row_len, k_v.clone()).unwrap();
                let slots: Vec<i32> = (0..nt).map(|j| (pref0 + j) as i32).collect();
                let bt0 = &bt2[..max_blk];
                let cu = [0i32, nt as i32];
                let sl = [(pref0 + nt) as i32];
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::LowLatencySingle,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: bt0,
                    max_blocks_per_seq: max_blk,
                    max_seq_len: pref0 + nt,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[10],
                    history: &[],
                    logit_rows: None,
                };
                let ctx_c = ForwardContext {
                    backend: &cpu,
                    ..ctx_g
                };
                let got_batch = b
                    .get_floats(
                        &b.mla_attention(
                            &q_g, &k_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let exp_cpu = cpu
                    .get_floats(
                        &cpu.mla_attention(
                            &q_c, &k_c, &lp_dense, &ctx_c, kv_lora, row_len, &sk, 0, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let cpu_d = maxdiff(&got_batch, &exp_cpu);
                assert!(
                    cpu_d < 1e-2,
                    "mq2 dense heads={heads} nt={nt} vs CPU: {cpu_d}"
                );
                // Compare each query against n_tokens = 1 (`k_mla_attention_i8_mh8`) -> must be 0-ulp bit-identical!
                let out_row = heads * kv_lora;
                for j in 0..nt {
                    let q1 = b
                        .host_tensor(
                            1,
                            heads * row_len,
                            q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                        )
                        .unwrap();
                    let k1 = b
                        .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                        .unwrap();
                    let cu1 = [0i32, 1];
                    let sl1 = [(pref0 + j + 1) as i32];
                    let slot1 = [(pref0 + j) as i32];
                    let ctx1 = ForwardContext {
                        cu_seqlens_q: &cu1,
                        slot_mapping: &slot1,
                        seq_lens: &sl1,
                        max_seq_len: pref0 + j + 1,
                        ..ctx_g
                    };
                    let got_single = b
                        .get_floats(
                            &b.mla_attention(
                                &q1, &k1, &lp_dense, &ctx1, kv_lora, row_len, &sk, 0, None,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                    assert_eq!(slice_b.len(), got_single.len(), "mq2 row len mismatch");
                    for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                        assert_eq!(
                            vb.to_bits(),
                            vs.to_bits(),
                            "mq2 dense heads={heads} nt={nt} j={j} idx={idx}: batch={vb} != single={vs}"
                        );
                    }
                }
            }

            // Multi-sequence boundary inside a pair: cu = [0, 1, 4] (pair (0, 1) crosses seq0 -> seq1!).
            // Keep both sequences in the same `split_k = 8` bucket ([256, 1024)) so batch and single
            // invocations use identical Split-K partitioning and must match 0-ulp bit-identically.
            {
                let nt = 4usize;
                let ms_pref0 = 400usize;
                let q_v = rng_vec(nt * heads * row_len, 4300 + heads as u64);
                let k_v = rng_vec(nt * row_len, 4400 + heads as u64);
                let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
                let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
                let slots = [
                    ms_pref0 as i32,
                    (72 * bs + pref1) as i32,
                    (72 * bs + pref1 + 1) as i32,
                    (72 * bs + pref1 + 2) as i32,
                ];
                let cu = [0i32, 1, 4];
                let sl = [(ms_pref0 + 1) as i32, (pref1 + 3) as i32];
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &bt2,
                    max_blocks_per_seq: max_blk,
                    max_seq_len: ms_pref0 + 1,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[10, 11],
                    history: &[],
                    logit_rows: None,
                };
                let got_batch = b
                    .get_floats(
                        &b.mla_attention(
                            &q_g, &k_g, &lp_dense, &ctx_g, kv_lora, row_len, &sk, 0, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let out_row = heads * kv_lora;
                let meta_per_tok = [
                    (0usize, ms_pref0 + 1, ms_pref0 as i32),
                    (1, pref1 + 1, (72 * bs + pref1) as i32),
                    (1, pref1 + 2, (72 * bs + pref1 + 1) as i32),
                    (1, pref1 + 3, (72 * bs + pref1 + 2) as i32),
                ];
                for (j, &(seq_i, len_i, slot_i)) in meta_per_tok.iter().enumerate() {
                    let q1 = b
                        .host_tensor(
                            1,
                            heads * row_len,
                            q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                        )
                        .unwrap();
                    let k1 = b
                        .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                        .unwrap();
                    let cu1 = [0i32, 1];
                    let sl1 = [len_i as i32];
                    let slot1 = [slot_i];
                    let bt1 = &bt2[seq_i * max_blk..(seq_i + 1) * max_blk];
                    let ctx1 = ForwardContext {
                        cu_seqlens_q: &cu1,
                        slot_mapping: &slot1,
                        seq_lens: &sl1,
                        block_tables: bt1,
                        max_blocks_per_seq: max_blk,
                        max_seq_len: len_i,
                        seq_ids: &[seq_i as u64 + 10],
                        ..ctx_g
                    };
                    let got_single = b
                        .get_floats(
                            &b.mla_attention(
                                &q1, &k1, &lp_dense, &ctx1, kv_lora, row_len, &sk, 0, None,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                    for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                        assert_eq!(
                            vb.to_bits(),
                            vs.to_bits(),
                            "mq2 multi-seq heads={heads} j={j} idx={idx}: batch={vb} != single={vs}"
                        );
                    }
                }
            }

            // 2) SWA Ring KV (window = 512, ring_cap = 576, seq_len = 650 -> wrap-around + split_k = 8)
            let lp_swa = format!("mq2_swa_{heads}.attn");
            let swa_win = 512usize;
            let swa_cap = 576usize;
            b.allocate_kv_cache_window(&lp_swa, 64, bs, 1, row_len, swa_win, swa_cap)
                .unwrap();
            cpu.allocate_kv_cache(&lp_swa, 64, bs, 1, row_len).unwrap();
            let swa_pref = 645usize;
            let k_swa_p = rng_vec(swa_pref * row_len, 4500 + heads as u64);
            let bt_swa: Vec<i32> = (0..48).collect();
            // Prefill in two chunks (<= 576 - 512 = 64 per chunk for ring safety)
            let mut written = 0usize;
            while written < swa_pref {
                let ch = (swa_pref - written).min(64);
                let cu = [0i32, ch as i32];
                let sl = [(written + ch) as i32];
                let slots: Vec<i32> = (written..written + ch).map(|i| i as i32).collect();
                let qz_g = b
                    .host_tensor(ch, heads * row_len, vec![0.0; ch * heads * row_len])
                    .unwrap();
                let kf_g = b
                    .host_tensor(
                        ch,
                        row_len,
                        k_swa_p[written * row_len..(written + ch) * row_len].to_vec(),
                    )
                    .unwrap();
                let qz_c = cpu
                    .host_tensor(ch, heads * row_len, vec![0.0; ch * heads * row_len])
                    .unwrap();
                let kf_c = cpu
                    .host_tensor(
                        ch,
                        row_len,
                        k_swa_p[written * row_len..(written + ch) * row_len].to_vec(),
                    )
                    .unwrap();
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &bt_swa,
                    max_blocks_per_seq: bt_swa.len(),
                    max_seq_len: written + ch,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[20],
                    history: &[],
                    logit_rows: None,
                };
                let ctx_c = ForwardContext {
                    backend: &cpu,
                    ..ctx_g
                };
                let _ = b
                    .mla_attention(
                        &qz_g, &kf_g, &lp_swa, &ctx_g, kv_lora, row_len, &sk, swa_win, None,
                    )
                    .unwrap();
                let _ = cpu
                    .mla_attention(
                        &qz_c, &kf_c, &lp_swa, &ctx_c, kv_lora, row_len, &sk, swa_win, None,
                    )
                    .unwrap();
                written += ch;
            }
            for &nt in &[2usize, 3, 5] {
                let q_v = rng_vec(nt * heads * row_len, 4600 + nt as u64 + heads as u64);
                let k_v = rng_vec(nt * row_len, 4700 + nt as u64 + heads as u64);
                let q_g = b.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
                let k_g = b.host_tensor(nt, row_len, k_v.clone()).unwrap();
                let q_c = cpu.host_tensor(nt, heads * row_len, q_v.clone()).unwrap();
                let k_c = cpu.host_tensor(nt, row_len, k_v.clone()).unwrap();
                let cu = [0i32, nt as i32];
                let sl = [(swa_pref + nt) as i32];
                let slots: Vec<i32> = (0..nt).map(|j| (swa_pref + j) as i32).collect();
                let ctx_g = ForwardContext {
                    profile: KernelDispatchProfile::LowLatencySingle,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &sl,
                    block_tables: &bt_swa,
                    max_blocks_per_seq: bt_swa.len(),
                    max_seq_len: swa_pref + nt,
                    block_size: bs,
                    backend: &b,
                    seq_ids: &[20],
                    history: &[],
                    logit_rows: None,
                };
                let ctx_c = ForwardContext {
                    backend: &cpu,
                    ..ctx_g
                };
                let got_batch = b
                    .get_floats(
                        &b.mla_attention(
                            &q_g, &k_g, &lp_swa, &ctx_g, kv_lora, row_len, &sk, swa_win, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let exp_cpu = cpu
                    .get_floats(
                        &cpu.mla_attention(
                            &q_c, &k_c, &lp_swa, &ctx_c, kv_lora, row_len, &sk, swa_win, None,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let cpu_d = maxdiff(&got_batch, &exp_cpu);
                assert!(
                    cpu_d < 1e-2,
                    "mq2 SWA ring heads={heads} nt={nt} vs CPU: {cpu_d}"
                );
                let out_row = heads * kv_lora;
                for j in 0..nt {
                    let q1 = b
                        .host_tensor(
                            1,
                            heads * row_len,
                            q_v[j * heads * row_len..(j + 1) * heads * row_len].to_vec(),
                        )
                        .unwrap();
                    let k1 = b
                        .host_tensor(1, row_len, k_v[j * row_len..(j + 1) * row_len].to_vec())
                        .unwrap();
                    let cu1 = [0i32, 1];
                    let sl1 = [(swa_pref + j + 1) as i32];
                    let slot1 = [(swa_pref + j) as i32];
                    let ctx1 = ForwardContext {
                        cu_seqlens_q: &cu1,
                        slot_mapping: &slot1,
                        seq_lens: &sl1,
                        max_seq_len: swa_pref + j + 1,
                        ..ctx_g
                    };
                    let got_single = b
                        .get_floats(
                            &b.mla_attention(
                                &q1, &k1, &lp_swa, &ctx1, kv_lora, row_len, &sk, swa_win, None,
                            )
                            .unwrap(),
                        )
                        .unwrap();
                    let slice_b = &got_batch[j * out_row..(j + 1) * out_row];
                    for (idx, (&vb, &vs)) in slice_b.iter().zip(got_single.iter()).enumerate() {
                        assert_eq!(
                            vb.to_bits(),
                            vs.to_bits(),
                            "mq2 SWA ring heads={heads} nt={nt} j={j} idx={idx}: batch={vb} != single={vs}"
                        );
                    }
                }
            }
            b.reset_recurrent_state(20);
        }
    }

    #[test]
    fn hy4_idx_paged_score_f16_mq_bit_identical_to_single_query() {
        let (b, _guard) = backend();
        let heads = 4usize;
        let idx_dim = 128usize;
        let pools_per_block = 4usize;
        let keep_pools = 32usize;
        let max_blocks = 70usize;
        // 170 physical blocks * 4 pools/block = 680 FP16 pools (~174 KiB VRAM)
        let total_pools = 170 * pools_per_block;
        let pool_f32 = rng_vec(total_pools * idx_dim, 9301);
        let pool_f16: Vec<u16> = pool_f32
            .iter()
            .map(|&v| gguf::dequant::f32_to_f16(v))
            .collect();
        let pool_bytes: Vec<u8> = pool_f16.iter().flat_map(|u| u.to_le_bytes()).collect();
        let d_pool = DeviceBuffer::from_bytes(&pool_bytes).unwrap();

        let mut tab = vec![0i32; 2 * max_blocks];
        for i in 0..max_blocks {
            tab[i] = i as i32;
            tab[max_blocks + i] = (100 + i) as i32;
        }
        let d_tab = b.host_input_i32(&tab).unwrap();

        let cases: &[(&str, &[i32], &[i32])] = &[
            // Solo speculative verify (5 queries on seq 0)
            (
                "solo_verify_5",
                &[0, 0, 0, 0, 0],
                &[240, 241, 242, 243, 244],
            ),
            // Mixed 2-seq batch including a vis <= keep_pools passthrough row
            ("mixed_2seq_5", &[0, 0, 1, 1, 1], &[240, 245, 20, 220, 221]),
        ];

        for &(label, tseq, tvis) in cases {
            let nq = tseq.len();
            let max_vis = tvis.iter().copied().max().unwrap() as usize;
            let iq = rng_vec(nq * heads * idx_dim, 9400 + nq as u64);
            let w = rng_vec(nq * heads, 9500 + nq as u64);
            let g_iq = up(&b, iq.clone(), vec![nq, heads * idx_dim]);
            let g_w = up(&b, w.clone(), vec![nq, heads]);
            let d_tseq = b.host_input_i32(tseq).unwrap();
            let d_tvis = b.host_input_i32(tvis).unwrap();
            let d_out = DeviceBuffer::alloc(nq * keep_pools).unwrap();
            let d_cnt = DeviceBuffer::alloc(nq).unwrap();
            assert_eq!(
                unsafe {
                    ffi::lk_hy4_idx_paged_topk(
                        b.buf(&g_iq).unwrap().as_ptr(),
                        b.buf(&g_w).unwrap().as_ptr(),
                        d_pool.as_ptr() as *const c_void,
                        d_tseq.as_ptr() as *const i32,
                        d_tvis.as_ptr() as *const i32,
                        d_tab.as_ptr() as *const i32,
                        max_blocks as i32,
                        pools_per_block as i32,
                        nq as i32,
                        heads as i32,
                        idx_dim as i32,
                        keep_pools as i32,
                        max_vis as i32,
                        d_out.as_mut_ptr() as *mut i32,
                        d_cnt.as_mut_ptr() as *mut i32,
                    )
                },
                0
            );
            unsafe { ffi::lk_cuda_stream_synchronize() };
            let mut h_out = vec![0i32; nq * keep_pools];
            let mut h_cnt = vec![0i32; nq];
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h(
                        h_out.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr() as *const c_void,
                        h_out.len() * 4,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    ffi::lk_cuda_memcpy_d2h(
                        h_cnt.as_mut_ptr() as *mut c_void,
                        d_cnt.as_ptr() as *const c_void,
                        h_cnt.len() * 4,
                    )
                },
                0
            );

            // Compare each query against n_tokens = 1 (`k_hy4_idx_paged_score_f16`) -> exact equality!
            for q in 0..nq {
                let g_iq1 = up(
                    &b,
                    iq[q * heads * idx_dim..(q + 1) * heads * idx_dim].to_vec(),
                    vec![1, heads * idx_dim],
                );
                let g_w1 = up(&b, w[q * heads..(q + 1) * heads].to_vec(), vec![1, heads]);
                let d_seq1 = b.host_input_i32(&[tseq[q]]).unwrap();
                let d_vis1 = b.host_input_i32(&[tvis[q]]).unwrap();
                let d_out1 = DeviceBuffer::alloc(keep_pools).unwrap();
                let d_cnt1 = DeviceBuffer::alloc(1).unwrap();
                assert_eq!(
                    unsafe {
                        ffi::lk_hy4_idx_paged_topk(
                            b.buf(&g_iq1).unwrap().as_ptr(),
                            b.buf(&g_w1).unwrap().as_ptr(),
                            d_pool.as_ptr() as *const c_void,
                            d_seq1.as_ptr() as *const i32,
                            d_vis1.as_ptr() as *const i32,
                            d_tab.as_ptr() as *const i32,
                            max_blocks as i32,
                            pools_per_block as i32,
                            1,
                            heads as i32,
                            idx_dim as i32,
                            keep_pools as i32,
                            tvis[q].max(1),
                            d_out1.as_mut_ptr() as *mut i32,
                            d_cnt1.as_mut_ptr() as *mut i32,
                        )
                    },
                    0
                );
                unsafe { ffi::lk_cuda_stream_synchronize() };
                let mut h_out1 = vec![0i32; keep_pools];
                let mut h_cnt1 = vec![0i32; 1];
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h(
                            h_out1.as_mut_ptr() as *mut c_void,
                            d_out1.as_ptr() as *const c_void,
                            h_out1.len() * 4,
                        )
                    },
                    0
                );
                assert_eq!(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h(
                            h_cnt1.as_mut_ptr() as *mut c_void,
                            d_cnt1.as_ptr() as *const c_void,
                            4,
                        )
                    },
                    0
                );
                let cnt = h_cnt1[0] as usize;
                assert_eq!(
                    h_cnt[q] as usize, cnt,
                    "idx_mq {label} q={q} count mismatch"
                );
                assert_eq!(
                    &h_out[q * keep_pools..q * keep_pools + cnt],
                    &h_out1[..cnt],
                    "idx_mq {label} q={q} selected pools diverged from n_tokens=1"
                );
            }
        }
    }
}

/// ggml type ids of the packed types `lk_dequant_rows` / `lk_gemm_quant_fp16_tc` read.
pub(crate) fn gguf_dtype_id(t: QuantType) -> i32 {
    match t {
        QuantType::Q4_0 => 2,
        QuantType::Q8_0 => 8,
        QuantType::Q4K => 12,
        QuantType::Q5K => 13,
        QuantType::Q6K => 14,
        QuantType::Iq2Xxs => 16,
        QuantType::Iq2Xs => 17,
        QuantType::Iq3Xxs => 18,
        QuantType::Iq1S => 19,
        QuantType::Iq4Nl => 20,
        QuantType::Iq3S => 21,
        QuantType::Iq2S => 22,
        QuantType::Iq1M => 29,
        QuantType::Mxfp4 => 39,
        _ => -1,
    }
}
