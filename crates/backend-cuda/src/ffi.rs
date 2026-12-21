//! Thin C ABI declarations for CUDA kernels (`lk_cuda.cu`) and `LK_CUDA_DISABLE=1` stubs.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LkMxfp4ExpDesc {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub sc_g: f32,
    pub sc_u: f32,
    pub sc_d: f32,
    pub first: i32,
    pub me: i32,
    pub pad: i32,
}

#[cfg(cuda_kernels)]
mod inner {
    use super::LkMxfp4ExpDesc;
    use std::ffi::{c_char, c_void};
    extern "C" {
        pub fn lk_cuda_init(
            device: i32,
            cc_major: *mut i32,
            cc_minor: *mut i32,
            name: *mut c_char,
            name_len: i32,
        ) -> i32;
        pub fn lk_cuda_device_info(
            device: i32,
            name: *mut c_char,
            name_len: i32,
            uuid: *mut c_char,
            uuid_len: i32,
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
        pub fn lk_kv_write_f16(
            k: *const f32,
            v: *const f32,
            kc_f16: *mut c_void,
            vc_f16: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_kv_write_fp8(
            k: *const f32,
            v: *const f32,
            kc_fp8: *mut c_void,
            vc_fp8: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_attention_hd_f16(
            q: *const f32,
            kc_f16: *const c_void,
            vc_f16: *const c_void,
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
            split_scratch: *mut f32,
            splits: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_attention_hd_fp8(
            q: *const f32,
            kc_fp8: *const c_void,
            vc_fp8: *const c_void,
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
        pub fn lk_flash_attention_prefill(
            q: *const f32,
            kc: *const c_void,
            vc: *const c_void,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            row_bytes: i32,
            kv_mode: i32,
            n_tokens: i32,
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
        pub fn lk_host_stream_memcpy_nt(dst: *mut c_void, src: *const c_void, bytes: usize);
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
        pub fn lk_cuda_verify_spec_rows(
            logits: *const f32,
            rows: i32,
            cols: i32,
            is_draft: *const u32,
            draft_ids: *const u32,
            q_lens: *const u32,
            q_ids_all: *const u32,
            q_probs_all: *const f32,
            q_draft_probs: *const f32,
            temps: *const f32,
            top_ks: *const i32,
            top_ps: *const f32,
            seeds: *const u64,
            out_tokens: *mut u32,
            out_accepted: *mut u32,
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
        pub fn lk_rope_tail_mrope(
            x: *const f32,
            pos3: *const i32,
            out: *mut f32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            rot_dim: i32,
            s1: i32,
            s2: i32,
            theta: f32,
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
        pub fn lk_cuda_event_create_notiming(out_ev: *mut *mut c_void) -> i32;
        pub fn lk_cuda_event_destroy(ev: *mut c_void);
        pub fn lk_cuda_event_record_main(ev: *mut c_void) -> i32;
        pub fn lk_cuda_event_query(ev: *mut c_void) -> i32;
        pub fn lk_cuda_event_sync(ev: *mut c_void) -> i32;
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
        pub fn lk_peer_moe_launch_prepared_f16(
            main_dev: i32,
            peer_dev: i32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            copyback_f16: i32,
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
        pub fn lk_peer_moe_join_f16(
            main_dev: i32,
            peer_dev: i32,
            d0_out: *mut f32,
            n_elems: i32,
        ) -> i32;
        pub fn lk_peer_decode_ring_acquire(
            main_dev: i32,
            peer_dev: i32,
            h_x_pinned: *const f32,
            n_elems: i32,
            out_slot: *mut i32,
            out_seq: *mut u32,
        ) -> i32;
        pub fn lk_wait_and_add_dual_mapped(
            main_dev: i32,
            peer_dev: i32,
            peer_slot: i32,
            peer_seq: u32,
            cpu_slot: i32,
            cpu_seq: u32,
            d0_out: *mut f32,
            n_elems: i32,
        ) -> i32;
        pub fn lk_cuda_stq_moe_peer_decode_ring_exec(
            main_dev: i32,
            peer_dev: i32,
            ring_slot: i32,
            ring_seq: u32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            blob_ptrs: *const *const c_void,
            is_host: *const u8,
            blob_bytes: *const usize,
            gu_rates: *const i32,
            up_rates: *const i32,
            d_rates: *const i32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
            shexp_gate: *const u8,
            shexp_up: *const u8,
            shexp_down: *const u8,
            shexp_ffn: i32,
            shexp_limit: f32,
        ) -> i32;
        pub fn lk_add_inplace(dst: *mut f32, src: *const f32, n: i32) -> i32;
        pub fn lk_add_fp16_inplace(dst: *mut f32, src_fp16: *const c_void, n: i32) -> i32;
        pub fn lk_f32_to_fp16(src: *const f32, dst_fp16: *mut c_void, n: i32) -> i32;
        pub fn lk_gemm_quant_fp16_tc(
            dtype: i32,
            w_packed: *const u8,
            x_f32: *const f32,
            out_f32: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_gemm_quant_fp16_tc_multi(
            dtype: i32,
            x_f32: *const f32,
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
        pub fn lk_moe_nvfp4_tc_prefill_f16(
            x_fp16: *const c_void,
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
        pub fn lk_peer_moe_tc_prefill_prep_f16(
            main_dev: i32,
            peer_dev: i32,
            d0_x_fp16: *const c_void,
            h_x_fp16_pinned: *const c_void,
            m: i32,
            hidden: i32,
            zero_peer_out: i32,
            need_f32_d1_x: i32,
        ) -> i32;
        pub fn lk_peer_moe_tc_prefill_exec_f16(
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
        pub fn lk_kv_write_single_fp8_mla(
            k: *const f32,
            kc_fp8: *mut c_void,
            slots: *const i32,
            n_tokens: i32,
            kv_lora: i32,
            rope: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_test_e4m3_roundtrip(input: *const f32, out: *mut f32, n: i32) -> i32;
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
        pub fn lk_mla_attention_fp8(
            q: *const f32,
            kc_fp8: *const c_void,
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
        pub fn lk_hy4_kv_norm_mrope(
            kv_pe: *const f32,
            norm_w: *const f32,
            pos3: *const i32,
            n_tokens: i32,
            kv_lora: i32,
            rope_dim: i32,
            s1: i32,
            s2: i32,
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
        pub fn lk_hy4_idx_pool_fuse_mrope_f16(
            vg: *const f32,
            stage: *const f32,
            mem_srcs: *const i32,
            dst_pool_slots: *const i32,
            pool_pos3: *const i32,
            ape: *const f32,
            norm_w: *const f32,
            n_pools: i32,
            kpool: i32,
            idx_dim: i32,
            rope_dim: i32,
            s1: i32,
            s2: i32,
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
        #[allow(dead_code)]
        pub fn lk_build_q8_screen2(
            w_q8: *const u8,
            codes: *mut u32,
            scales_f16: *mut c_void,
            rows: i32,
            cols: i32,
        ) -> i32;
        #[allow(dead_code)]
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
        #[allow(dead_code)]
        pub fn lk_q8_screen2_sample(
            x: *const f32,
            w_q8: *const u8,
            codes: *const u32,
            scales_f16: *const c_void,
            m: i32,
            cols: i32,
            rows: i32,
            temps: *const f32,
            top_ks: *const i32,
            top_ps: *const f32,
            seeds: *const u64,
            out_keys: *mut u64,
            out_nsupp: *mut u32,
            out_ids: *mut u32,
            out_probs: *mut f32,
            out_draft_prob: *mut f32,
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
            raw_mode: i32,
            raw_row_bytes: i32,
            raw_ring_bases: *const i32,
            raw_ring_cap: i32,
            comp_kc: *const c_void,
            comp_mode: i32,
            comp_row_bytes: i32,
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
        pub fn lk_gather_rows_f16_to_f32(
            table_f16: *const c_void,
            indices: *const i32,
            out: *mut f32,
            n_indices: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_collapse(
            x: *const f32,
            pre: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            d: i32,
        ) -> i32;
        pub fn lk_dsv41_pool_ratio2(
            pend_kc: *const c_void,
            pend_fp16: i32,
            prev_slots: *const i32,
            state_kv: *const f32,
            state_score: *const f32,
            odd_rows: *const i32,
            out: *mut f32,
            n_blocks: i32,
            head_dim: i32,
        ) -> i32;
        pub fn lk_dsv41_route_topk(
            logits: *const f32,
            bias: *const f32,
            held: *const u8,
            route_prior: f32,
            n_tokens: i32,
            n_experts: i32,
            top_k: i32,
            normalize: i32,
            weights_scale: f32,
            out_ids: *mut u32,
            out_wts: *mut f32,
        ) -> i32;
        pub fn lk_dsv41_kv_write_mxfp8(
            src: *const f32,
            kc: *mut c_void,
            slots: *const i32,
            n_rows: i32,
            head_dim: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_dsv41_kv_read_mxfp8(
            kc: *const c_void,
            slots: *const i32,
            dst: *mut f32,
            n_rows: i32,
            head_dim: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_dsv41_kv_write_comp_fp4(
            src: *const f32,
            kc: *mut c_void,
            slots: *const i32,
            n_rows: i32,
            d_h: i32,
            d_idx: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_dsv41_kv_read_comp_fp4(
            kc: *const c_void,
            slots: *const i32,
            dst: *mut f32,
            n_rows: i32,
            d_h: i32,
            d_idx: i32,
            row_bytes: i32,
        ) -> i32;
        pub fn lk_dsv41_round_mxfp4(src: *const f32, dst: *mut f32, n_blocks32: i32) -> i32;
        pub fn lk_dsv41_indexer_run(
            iq: *const f32,
            iw: *const f32,
            comp_kc: *const c_void,
            comp_mode: i32,
            comp_row_bytes: i32,
            d_h: i32,
            d_idx: i32,
            n_idx_h: i32,
            ratio: i32,
            top_k: i32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            n_seqs: i32,
            tables: *const i32,
            max_blocks: i32,
            raw_block_size: i32,
            comp_block_size: i32,
            n_tokens: i32,
            max_vis_all: i32,
            pick_blk: i32,
            use_blk: i32,
            cand_bs: i32,
            cand_kb: i32,
            prev_cand_mask: *const u8,
            prev_max_blks: i32,
            out_cand_mask: *mut u8,
            out_max_blks: i32,
            out_sel: *mut i32,
            out_nsel: *mut i32,
        ) -> i32;
        pub fn lk_dsv41_permute_groups_in(
            src: *const f32,
            dst: *mut f32,
            t: i32,
            g: i32,
            d_g: i32,
        ) -> i32;
        pub fn lk_dsv41_permute_groups_out(
            src: *const f32,
            dst: *mut f32,
            t: i32,
            g: i32,
            r_o: i32,
        ) -> i32;
        pub fn lk_dspark_write_kv(
            ring_fp16: *mut u16,
            ring_pos: *mut i32,
            kv: *const f32,
            slots: *const i32,
            positions: *const i32,
            n_rows: i32,
            ring_cap: i32,
            head_dim: i32,
        ) -> i32;
        pub fn lk_dspark_block_attention(
            q: *const f32,
            k_block: *const f32,
            ring_fp16: *const u16,
            ring_pos: *const i32,
            sinks: *const f32,
            slots: *const i32,
            anchor_pos: *const i32,
            out: *mut f32,
            b: i32,
            w: i32,
            h: i32,
            d: i32,
            window: i32,
            ring_cap: i32,
        ) -> i32;
        pub fn lk_cuda_stq_moe_local_exec(
            main_dev: i32,
            d_x: *const f32,
            d_out: *mut f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            blob_ptrs: *const *const c_void,
            is_host: *const u8,
            blob_bytes: *const usize,
            gu_rates: *const i32,
            up_rates: *const i32,
            d_rates: *const i32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_stq_moe_peer_prep(
            main_dev: i32,
            peer_dev: i32,
            d0_x: *const f32,
            m: i32,
            hidden: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_stq_moe_peer_exec(
            main_dev: i32,
            peer_dev: i32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            blob_ptrs: *const *const c_void,
            is_host: *const u8,
            blob_bytes: *const usize,
            gu_rates: *const i32,
            up_rates: *const i32,
            d_rates: *const i32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_peer_sync_all() -> i32;
        pub fn lk_peer_d2h(
            peer_dev: i32,
            dst_host: *mut c_void,
            src_dev: *const c_void,
            bytes: usize,
        ) -> i32;
        pub fn lk_cuda_stq_moe_peer_exec_ex(
            main_dev: i32,
            peer_dev: i32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            copyback_f16: i32,
            blob_ptrs: *const *const c_void,
            is_host: *const u8,
            blob_bytes: *const usize,
            gu_rates: *const i32,
            up_rates: *const i32,
            d_rates: *const i32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
            shexp_gate: *const u8,
            shexp_up: *const u8,
            shexp_down: *const u8,
            shexp_ffn: i32,
            shexp_limit: f32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_test_omma_nvfp4_m16n8k64(
            x: *const f32,
            w_nvfp4: *const u8,
            out: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            passes: i32,
        ) -> i32;
        pub fn lk_gpu_local_moe_nvfp4_tc(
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
        pub fn lk_mla_unabsorbed_prefill(
            q: *const f32,
            wkb: *const u8,
            wvb: *const u8,
            kc: *const c_void,
            kv_mode: i32,
            sinks: *const f32,
            gather_slots: *const i32,
            cu_seqlens: *const i32,
            seq_lens: *const i32,
            seq_kv_off: *const i32,
            seq_kv_lo: *const i32,
            seq_kv_cnt: *const i32,
            n_tokens: i32,
            n_heads: i32,
            n_kv_total: i32,
            scale: f32,
            window: i32,
            out: *mut f32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_cuda_stq_moe_peer_launch(
            main_dev: i32,
            peer_dev: i32,
            d0_x: *const f32,
            m: i32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            blob_ptrs: *const *const c_void,
            is_host: *const u8,
            blob_bytes: *const usize,
            gu_rates: *const i32,
            up_rates: *const i32,
            d_rates: *const i32,
            exp_first: *const i32,
            exp_len: *const i32,
            n_experts: i32,
            pair_tokens: *const i32,
            pair_weights: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_post_dual(
            x1: *const f32,
            x2: *const f32,
            residual: *const f32,
            post: *const f32,
            comb: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            d: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_post_hc4_inplace(
            x1: *const f32,
            x2: *const f32,
            residual_inout: *mut f32,
            post: *const f32,
            comb: *const f32,
            n_tokens: i32,
            d: i32,
        ) -> i32;
        pub fn lk_dsv41_hc_collapse_rmsnorm(
            x: *const f32,
            pre: *const f32,
            gamma: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            d: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_dsv41_engram_apply(
            x: *const f32,
            kv: *const f32,
            gamma: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            d: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_dequant_mxfp8_rows_to_f32(src: *const u8, dst: *mut f32, n_blocks: i32) -> i32;
        pub fn lk_dequant_iq4_nl_rows_to_f32(src: *const u8, dst: *mut f32, n_blocks: i32) -> i32;
        pub fn lk_dequant_q5_k_rows_to_f32(src: *const u8, dst: *mut f32, n_blocks: i32) -> i32;
        pub fn lk_dequant_q6_k_rows_to_f32(src: *const u8, dst: *mut f32, n_blocks: i32) -> i32;
        pub fn lk_cuda_gemv_mxfp4_multi(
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
        pub fn lk_cuda_moe_mxfp4_grouped(
            x: *const f32,
            out: *mut f32,
            hidden: i32,
            ffn: i32,
            limit: f32,
            host_descs: *const LkMxfp4ExpDesc,
            n_experts: i32,
            host_toks: *const i32,
            host_wts: *const f32,
            n_pairs: i32,
        ) -> i32;
        pub fn lk_dsv41_attn_output_a_strided(
            x: *const f32,
            w_ptrs: *const *const u8,
            dtype: i32,
            g_cnt: i32,
            m: i32,
            d_g: i32,
            r_o: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_hy4_engram_kv_apply(
            x: *const f32,
            kv: *const f32,
            kv_b: *const f32,
            engram_gate: *const f32,
            pre_gamma: *const f32,
            hc_scale: *const f32,
            valid: *const f32,
            out: *mut f32,
            n_tokens: i32,
            hc: i32,
            n: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_hy4_idx_stage_copy_split(
            v_buf: *const f32,
            g_buf: *const f32,
            stage: *mut f32,
            src_rows: *const i32,
            dst_rows: *const i32,
            n_copy: i32,
            idx_dim: i32,
        ) -> i32;
        pub fn lk_hy4_idx_pool_fuse_split_f16(
            v_buf: *const f32,
            g_buf: *const f32,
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
        pub fn lk_hy4_idx_pool_fuse_split_mrope_f16(
            v_buf: *const f32,
            g_buf: *const f32,
            stage: *const f32,
            mem_srcs: *const i32,
            dst_pool_slots: *const i32,
            pool_pos3: *const i32,
            ape: *const f32,
            norm_w: *const f32,
            n_pools: i32,
            kpool: i32,
            idx_dim: i32,
            rope_dim: i32,
            s1: i32,
            s2: i32,
            theta: f32,
            eps: f32,
            pool_f16: *mut c_void,
        ) -> i32;
        pub fn lk_build_quant_screen2(
            dtype: i32,
            w: *const u8,
            codes: *mut u32,
            scales_f16: *mut c_void,
            rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_quant_screen2_argmax(
            dtype: i32,
            x: *const f32,
            w: *const u8,
            codes: *const u32,
            scales_f16: *const c_void,
            m: i32,
            cols: i32,
            rows: i32,
            out_keys: *mut u64,
        ) -> i32;
        pub fn lk_quant_screen2_sample(
            dtype: i32,
            x: *const f32,
            w: *const u8,
            codes: *const u32,
            scales_f16: *const c_void,
            m: i32,
            cols: i32,
            rows: i32,
            temps: *const f32,
            top_ks: *const i32,
            top_ps: *const f32,
            seeds: *const u64,
            out_keys: *mut u64,
            out_nsupp: *mut u32,
            out_ids: *mut u32,
            out_probs: *mut f32,
            out_draft_prob: *mut f32,
        ) -> i32;
        pub fn lk_dspark_gather_embed_u32(
            dtype: i32,
            table: *const u8,
            ids: *const u32,
            out: *mut f32,
            m: i32,
            cols: i32,
            vocab: i32,
        ) -> i32;
        pub fn lk_dspark_argmax_step_u32(
            logits: *const f32,
            prev_ids: *mut u32,
            out_toks: *mut u32,
            m: i32,
            vocab: i32,
        ) -> i32;
        pub fn lk_dspark_stochastic_step_u32(
            logits: *const f32,
            m: i32,
            vocab: i32,
            temps: *const f32,
            top_ks: *const i32,
            top_ps: *const f32,
            seeds: *const u64,
            prev_ids: *mut u32,
            out_toks: *mut u32,
            out_nsupp: *mut u32,
            out_ids: *mut u32,
            out_probs: *mut f32,
            out_draft_prob: *mut f32,
        ) -> i32;
    }
}

#[cfg(not(cuda_kernels))]
#[allow(dead_code, clippy::too_many_arguments)]
mod inner {
    use std::ffi::{c_char, c_void};
    pub unsafe fn lk_cuda_init(_: i32, _: *mut i32, _: *mut i32, _: *mut c_char, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_device_info(
        _: i32,
        _: *mut c_char,
        _: i32,
        _: *mut c_char,
        _: i32,
    ) -> i32 {
        1
    }
    pub unsafe fn lk_cuda_get_device() -> i32 {
        0
    }
    pub unsafe fn lk_cuda_set_device(_: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memory(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_malloc(_: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    #[allow(dead_code)]
    pub unsafe fn lk_cuda_free(_: *mut c_void) {}
    pub unsafe fn lk_cuda_malloc_async(_: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn lk_cuda_free_async(_: *mut c_void) {}
    pub unsafe fn lk_cuda_mempool_trim() {}
    pub unsafe fn lk_cuda_memcpy_h2d(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lk_cuda_memcpy_d2h(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memset(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memset_async(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_synchronize() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_stream_synchronize() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_copy_auto(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_malloc_on(_: i32, _: usize) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn lk_cuda_free_on(_: i32, _: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_enable_peer(_: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_peer_selftest(_: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_peer_verify_tail(_: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_pci_bus_id(_: i32, _: *mut i8, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_peer_bandwidth(_: i32, _: *mut f32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_peer_free(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memcpy_to_peer(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_last_error() -> *const c_char {
        b"\0".as_ptr() as *const c_char
    }
    pub unsafe fn lk_rmsnorm(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_rope(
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
    pub unsafe fn lk_silu_mul(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_silu(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_mul(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_add(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_sigmoid(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_mul_sigmoid(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_mul_rows(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_dequant_e4m3_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_embedding(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gather_rows(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_f32(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_gemm_f32(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_dequant_rows(_: i32, _: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0_dp4a(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q4_0_dp4a(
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
    pub unsafe fn lk_cuda_gemv_q4_0_multi_dp4a(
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
    pub unsafe fn lk_cuda_gemv_q8_0_multi_dp4a(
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
    pub unsafe fn lk_cuda_bench_gemv_q8_0_dp4a(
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
    pub unsafe fn lk_cuda_gemv_q4_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q4_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_argmax(_: *const f32, _: i32, _: i32, _: *mut i32) -> i32 {
        -1
    }
    pub unsafe fn lk_rmsnorm_groups(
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
    pub unsafe fn lk_l2norm_groups(_: *const f32, _: *mut f32, _: i32, _: i32, _: f32) -> i32 {
        -1
    }
    pub unsafe fn lk_group_mean(_: *const f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_add_grouped_scale(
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
    pub unsafe fn lk_mul_group_scale(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_ple_gate(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_conv1d(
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
    pub unsafe fn lk_conv1d_history(_: *mut f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gdn(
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
    pub unsafe fn lk_gdn_snap(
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
    pub unsafe fn lk_gdn_batched(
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
    pub unsafe fn lk_attention_hd(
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
    pub unsafe fn lk_kv_write_i8(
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
    pub unsafe fn lk_attention_sel(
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
    pub unsafe fn lk_attention_hd_sel(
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
    pub unsafe fn lk_attention_hd_i8(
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
    pub unsafe fn lk_kv_write_f16(
        _: *const f32,
        _: *const f32,
        _: *mut c_void,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_kv_write_fp8(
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
    pub unsafe fn lk_attention_hd_f16(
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
        _: *mut f32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_attention_hd_fp8(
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
    pub unsafe fn lk_flash_attention_prefill(
        _: *const f32,
        _: *const c_void,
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
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_qsa_update_pools_decode(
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
    pub unsafe fn lk_qsa_update_pools_batch(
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
    pub unsafe fn lk_qsa_select_cells(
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
    pub unsafe fn lk_hc_combine(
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
    pub unsafe fn lk_rmsnorm_rope(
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

    pub unsafe fn lk_mla_absorb(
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
    pub unsafe fn lk_mla_vproj(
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
    pub unsafe fn lk_mla_attention(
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
    pub unsafe fn lk_cuda_gemv_nvfp4(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_moe_nvfp4_gate_up_tiled(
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
    pub unsafe fn lk_moe_nvfp4_down_tiled(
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
    pub unsafe fn lk_mla_absorb_tiled(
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
    pub unsafe fn lk_mla_vproj_tiled(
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
    pub unsafe fn lk_expert_nvfp4(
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
    pub unsafe fn lk_cuda_host_register(_: *mut c_void, _: usize) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lk_cuda_host_unregister(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_host_stream_memcpy_nt(dst: *mut c_void, src: *const c_void, bytes: usize) {
        if !dst.is_null() && !src.is_null() && bytes > 0 {
            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
        }
    }
    pub unsafe fn lk_cuda_host_register_mapped(
        _: *mut c_void,
        _: usize,
        _: *const c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_scratch_epoch() -> u64 {
        0
    }
    pub unsafe fn lk_embed_q8_from_argmax_keys(
        _: *const u8,
        _: *const u64,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_copy_fill(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_copy_event_record() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_copy_event_wait() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_copy_event_sync() -> i32 {
        -1
    }
    pub unsafe fn lk_moe_nvfp4_gate_up(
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
    pub unsafe fn lk_moe_nvfp4_down(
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
    pub unsafe fn lk_dequant_nvfp4(_: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_concat_cols(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_add_bias(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_silu_mul_clamped(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_fill(_: *mut f32, _: f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_split_cols(
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0_m1_split(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_bench_gemv_q8_0r(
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
    pub unsafe fn lk_cuda_bench_gemv_q8_0(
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
    pub unsafe fn lk_dequant_rows_q8_0r(_: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0r(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0_multi(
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
    pub unsafe fn lk_cuda_gemv_q8_0_multi_m(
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
    pub unsafe fn lk_cuda_gemv_q4_0_multi_m(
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
    pub unsafe fn lk_cuda_gemv_f32_m1(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_f32_split_m(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_stream_read(_: *const c_void, _: usize, _: i32, _: *mut f32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0_m1(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_repeat_groups(_: *const f32, _: *mut f32, _: i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_sample(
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
    pub unsafe fn lk_cuda_sample_rows(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_verify_spec_rows(
        _: *const f32,
        _: i32,
        _: i32,
        _: *const u32,
        _: *const u32,
        _: *const u32,
        _: *const u32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *const u64,
        _: *mut u32,
        _: *mut u32,
        _: *mut u32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_hc_down(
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
    pub unsafe fn lk_hc_mix_m(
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
    pub unsafe fn lk_sigmoid_mul_mean(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_shared_gate(_: *const f32, _: *const f32, _: i32, _: *mut f32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_gdn_prep_snap(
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
    pub unsafe fn lk_gdn_prep_batched(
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
    pub unsafe fn lk_rmsnorm_mul_sigmoid(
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
    pub unsafe fn lk_cuda_timer_start() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_timer_stop_ms(_: *mut f32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_stream_begin_capture() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_stream_end_capture(_: *mut *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_graph_instantiate(_: *mut c_void, _: *mut *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_graph_launch(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_graph_destroy(_: *mut c_void, _: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_pinned_alloc(_: *mut *mut c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_pinned_free(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memcpy_async(_: *mut c_void, _: *const c_void, _: usize, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_moe_gate_up(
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
    pub unsafe fn lk_moe_down(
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
    pub unsafe fn lk_topk_softmax(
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
    pub unsafe fn lk_topk_softmax_m(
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
    pub unsafe fn lk_moe_timed(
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
    pub unsafe fn lk_scale(_: *const f32, _: *mut f32, _: f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gdn_decay(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_scatter_add(_: *const f32, _: *mut f32, _: *const i32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gather_q8_0(_: *const u8, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_kv_write(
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
    pub unsafe fn lk_attention(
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
    pub unsafe fn lk_kv_copy(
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
    pub unsafe fn lk_copy_f32(_: *const f32, _: *mut f32, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_add_scalar(_: *const f32, _: f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_rope_tail(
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
    pub unsafe fn lk_rope_tail_mrope(
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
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
    pub unsafe fn lk_hy4_hc_pre_f32(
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
    pub unsafe fn lk_hy4_output_hc_norm_f32(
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
    pub unsafe fn lk_hy4_engram_apply(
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
    pub unsafe fn lk_hy4_add_rmsnorm_hc_post(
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
    pub unsafe fn lk_l2_prefetch_begin(_: *const *const c_void, _: *const usize, _: i32) -> i32 {
        0
    }
    pub unsafe fn lk_l2_prefetch_stop() {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_hy4_route_topk(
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
    pub unsafe fn lk_mla_absorb_q8(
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
    pub unsafe fn lk_mla_absorb_q8_to_fp16(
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
    pub unsafe fn lk_mla_vproj_q8(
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
    pub unsafe fn lk_kv_write_single(
        _: *const f32,
        _: *mut f32,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memcpy_d2h_stream(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_d2h_async(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_h2d_async(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_route_event_record() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_route_event_sync() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_event_create_notiming(_: *mut *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_event_destroy(_: *mut c_void) {}
    pub unsafe fn lk_cuda_event_record_main(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_event_query(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_event_sync(_: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn lk_cpu_moe_ring_acquire(
        _: i32,
        _: *mut i32,
        _: *mut *mut f32,
        _: *mut *mut u32,
        _: *mut u32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cpu_moe_ring_wait_and_add(_: i32, _: u32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_local_moe_nvfp4(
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
    pub unsafe fn lk_gpu_local_moe_nvfp4(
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
    pub unsafe fn lk_peer_init(_: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_copy_fill(_: i32, _: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_copy_event_record(_: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_copy_event_wait(_: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_copy_event_sync(_: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_peer_moe_launch(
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
    pub unsafe fn lk_peer_moe_launch_host_x(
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
    pub unsafe fn lk_peer_moe_launch_prepared_f16(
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
    pub unsafe fn lk_peer_moe_join(_: i32, _: i32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_moe_join_f16(_: i32, _: i32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_decode_ring_acquire(
        _: i32,
        _: i32,
        _: *const f32,
        _: i32,
        _: *mut i32,
        _: *mut u32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_wait_and_add_dual_mapped(
        _: i32,
        _: i32,
        _: i32,
        _: u32,
        _: i32,
        _: u32,
        _: *mut f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_stq_moe_peer_decode_ring_exec(
        _: i32,
        _: i32,
        _: i32,
        _: u32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const u8,
        _: *const usize,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
        _: *const u8,
        _: *const u8,
        _: *const u8,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_add_inplace(_: *mut f32, _: *const f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_add_fp16_inplace(_: *mut f32, _: *const c_void, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_f32_to_fp16(_: *const f32, _: *mut c_void, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gemm_quant_fp16_tc(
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
    pub unsafe fn lk_gemm_quant_fp16_tc_multi(
        _: i32,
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
    pub unsafe fn lk_gemm_q8_0_i8_tc_multi(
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
    pub unsafe fn lk_moe_nvfp4_tc_prefill_f16(
        _: *const c_void,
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
    pub unsafe fn lk_moe_nvfp4_tc_prefill(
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
    pub unsafe fn lk_peer_moe_tc_prefill_prep(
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
    pub unsafe fn lk_peer_moe_tc_prefill_exec(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_peer_moe_tc_prefill_prep_f16(
        _: i32,
        _: i32,
        _: *const c_void,
        _: *const c_void,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_peer_moe_tc_prefill_exec_f16(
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
    pub unsafe fn lk_kv_write_single_f16(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_kv_write_single_i8_mla(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_kv_write_single_fp8_mla(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lk_test_e4m3_roundtrip(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_mla_attention_fp8(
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
    pub unsafe fn lk_mla_attention_f16(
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
    pub unsafe fn lk_mla_attention_i8(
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
    pub unsafe fn lk_hy4_indexer_pool(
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
    pub unsafe fn lk_hy4_indexer_topk(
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
    pub unsafe fn lk_hy4_kv_norm_rope(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_hy4_kv_norm_mrope(
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_hy4_idx_stage_copy(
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
    pub unsafe fn lk_hy4_idx_pool_fuse_f16(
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
    pub unsafe fn lk_hy4_idx_pool_fuse_mrope_f16(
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
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: *mut c_void,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_hy4_idx_paged_topk(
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
    pub unsafe fn lk_hy4_idx_expand_pools_to_cells(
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
    pub unsafe fn lk_dfly_build_block(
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
    pub unsafe fn lk_dfly_mla_attention(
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
    pub unsafe fn lk_build_q8_screen2(
        _: *const u8,
        _: *mut u32,
        _: *mut c_void,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_q8_screen2_argmax(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_q8_screen2_sample(
        _: *const f32,
        _: *const u8,
        _: *const u32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *const u64,
        _: *mut u64,
        _: *mut u32,
        _: *mut u32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_route_doorbell_record(_: *mut u32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_route_doorbell_wait(_: u32) -> i32 {
        -1
    }
    pub unsafe fn lk_prefill_tc_warmup(_: i32, _: i32, _: usize, _: i32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_local_moe_nvfp4_stream(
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
    pub unsafe fn lk_peer_moe_decode_prep(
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
    pub unsafe fn lk_peer_moe_nvfp4_stream(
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
    pub unsafe fn lk_cuda_linear_bf16(
        _: *const f32,
        _: *const u16,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memcpy_d2d_stream(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q5_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q6_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_mxfp4(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_iq4_nl(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_iq(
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
    pub unsafe fn lk_cuda_stq_pair1_matvec(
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
    pub unsafe fn lk_rope_tail_yarn(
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
    pub unsafe fn lk_dsv41_hc_mixes(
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
    pub unsafe fn lk_dsv41_hc_post(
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
    pub unsafe fn lk_dsv41_attention(
        _: *const f32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: *const i32,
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
    pub unsafe fn lk_gather_rows_f16_to_f32(
        _: *const c_void,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_hc_collapse(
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
    pub unsafe fn lk_dsv41_pool_ratio2(
        _: *const c_void,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dsv41_route_topk(
        _: *const f32,
        _: *const f32,
        _: *const u8,
        _: f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *mut u32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_kv_write_mxfp8(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_kv_read_mxfp8(
        _: *const c_void,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_kv_write_comp_fp4(
        _: *const f32,
        _: *mut c_void,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_kv_read_comp_fp4(
        _: *const c_void,
        _: *const i32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_round_mxfp4(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dsv41_indexer_run(
        _: *const f32,
        _: *const f32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *const i32,
        _: *const i32,
        _: i32,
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
        _: *const u8,
        _: i32,
        _: *mut u8,
        _: i32,
        _: *mut i32,
        _: *mut i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_permute_groups_in(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dsv41_permute_groups_out(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dspark_write_kv(
        _: *mut u16,
        _: *mut i32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dspark_block_attention(
        _: *const f32,
        _: *const f32,
        _: *const u16,
        _: *const i32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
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
    pub unsafe fn lk_cuda_stq_moe_local_exec(
        _: i32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const u8,
        _: *const usize,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lk_cuda_stq_moe_peer_prep(_: i32, _: i32, _: *const f32, _: i32, _: i32) -> i32 {
        -1
    }
    #[allow(dead_code, clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_stq_moe_peer_exec(
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const u8,
        _: *const usize,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_peer_sync_all() -> i32 {
        -1
    }
    pub unsafe fn lk_peer_d2h(_: i32, _: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_stq_moe_peer_exec_ex(
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *const *const c_void,
        _: *const u8,
        _: *const usize,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
        _: *const u8,
        _: *const u8,
        _: *const u8,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lk_test_omma_nvfp4_m16n8k64(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_gpu_local_moe_nvfp4_tc(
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_mla_unabsorbed_prefill(
        _: *const f32,
        _: *const u8,
        _: *const u8,
        _: *const c_void,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    #[allow(dead_code, clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_stq_moe_peer_launch(
        _: i32,
        _: i32,
        _: *const f32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: *const *const c_void,
        _: *const u8,
        _: *const usize,
        _: *const i32,
        _: *const i32,
        _: *const i32,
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
    pub unsafe fn lk_dsv41_hc_post_dual(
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
    pub unsafe fn lk_dsv41_hc_post_hc4_inplace(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *const f32,
        _: *const f32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dsv41_hc_collapse_rmsnorm(
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dsv41_engram_apply(
        _: *const f32,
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
    pub unsafe fn lk_dequant_mxfp8_rows_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_dequant_iq4_nl_rows_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_dequant_q5_k_rows_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_dequant_q6_k_rows_to_f32(_: *const u8, _: *mut f32, _: i32) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_cuda_gemv_mxfp4_multi(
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
    pub unsafe fn lk_cuda_moe_mxfp4_grouped(
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: f32,
        _: *const super::LkMxfp4ExpDesc,
        _: i32,
        _: *const i32,
        _: *const f32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_dsv41_attn_output_a_strided(
        _: *const f32,
        _: *const *const u8,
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
    pub unsafe fn lk_hy4_engram_kv_apply(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const f32,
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_hy4_idx_stage_copy_split(
        _: *const f32,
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
    pub unsafe fn lk_hy4_idx_pool_fuse_split_f16(
        _: *const f32,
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
    pub unsafe fn lk_hy4_idx_pool_fuse_split_mrope_f16(
        _: *const f32,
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
        _: i32,
        _: i32,
        _: f32,
        _: f32,
        _: *mut c_void,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_build_quant_screen2(
        _: i32,
        _: *const u8,
        _: *mut u32,
        _: *mut c_void,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_quant_screen2_argmax(
        _: i32,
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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lk_quant_screen2_sample(
        _: i32,
        _: *const f32,
        _: *const u8,
        _: *const u32,
        _: *const c_void,
        _: i32,
        _: i32,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *const u64,
        _: *mut u64,
        _: *mut u32,
        _: *mut u32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dspark_gather_embed_u32(
        _: i32,
        _: *const u8,
        _: *const u32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dspark_argmax_step_u32(
        _: *const f32,
        _: *mut u32,
        _: *mut u32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_dspark_stochastic_step_u32(
        _: *const f32,
        _: i32,
        _: i32,
        _: *const f32,
        _: *const i32,
        _: *const f32,
        _: *const u64,
        _: *mut u32,
        _: *mut u32,
        _: *mut u32,
        _: *mut u32,
        _: *mut f32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
}

pub(crate) use inner::*;
