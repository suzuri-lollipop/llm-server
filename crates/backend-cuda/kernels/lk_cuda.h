#ifndef LK_CUDA_H
#define LK_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
/* Hy4-flash: absorbed MLA, NVFP4 experts, element-wise helpers */
int lk_mla_absorb(const float * q, const float * wkb, float * out, int n_tokens, int n_heads, int nope, int kv_lora, int rope);
int lk_mla_vproj(const float * a, const float * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora);
int lk_mla_attention(const float * q, const float * kc, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                     const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                     const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int n_tokens, float * out);
int lk_cuda_host_register(void * p, size_t bytes);
int lk_cuda_copy_fill(void * dst, const void * src, size_t bytes);
int lk_cuda_copy_event_record();
int lk_cuda_copy_event_wait();
int lk_cuda_copy_event_sync();
int lk_moe_nvfp4_gate_up(const float * x, const uint8_t * const * blobs, const float * scales, float * act, int n_pairs, int k, int n, float limit);
int lk_moe_nvfp4_down(const uint8_t * const * blobs, const float * scales, const float * act, const int * tokens, const float * weights, float * out, int n_pairs, int k, int n);
int lk_moe_nvfp4_gate_up_tiled(const float * x, const uint8_t * const * blobs, const float * scales, const int * group_tokens, const int * group_m, const int * group_pair0, float * act, int n_groups, int k, int n, float limit);
int lk_moe_nvfp4_down_tiled(const uint8_t * const * blobs, const float * scales, const float * act, const int * group_tokens, const int * group_m, const int * group_pair0, const float * weights, float * out, int n_groups, int k, int n);
int lk_mla_absorb_tiled(const float * q, const float * wkb, float * out, int n_tokens, int n_heads, int nope, int kv_lora, int rope);
int lk_mla_vproj_tiled(const float * a, const float * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora);
int lk_expert_nvfp4(const float * x, const uint8_t * blob, const float * scales, const int * tokens, const float * weights, float * out, int m, int k, int n, float limit);
int lk_cuda_gemv_nvfp4(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_dequant_nvfp4(const uint8_t * src, float * out, int rows, int k);
int lk_concat_cols(const float * a, const float * b, float * out, int rows, int ca, int cb);
int lk_add_bias(const float * x, const float * bias, float * out, int rows, int cols);
int lk_add_scalar(const float * x, float s, float * out, int n);
int lk_silu_mul_clamped(const float * g, const float * u, float * out, int n, float limit);
int lk_rope_tail(const float * x, const int * pos, float * out, int n_tokens, int n_heads, int head_dim, int rot_dim, float theta);
int lk_rope_tail_yarn(const float * x, const int * pos, float * out, int n_tokens, int n_heads, int head_dim, int rot_dim,
                      float freq_base, float freq_scale, float ext_factor, float beta_fast, float beta_slow, int n_ctx_orig, int inverse);
int lk_dsv41_hc_mixes(const float * mixes, const float * scale, const float * base,
                      float * pre, float * post, float * comb, int n_tokens, int hc, float eps, int sinkhorn_iters);
int lk_dsv41_hc_post(const float * x, const float * residual, const float * post, const float * comb,
                     float * out, int n_tokens, int hc, int d);
int lk_dsv41_attention(const float * q, const void * raw_kc, int raw_fp16,
                       const void * comp_kc, int comp_fp16, int comp_stride,
                       const float * sinks, const int * cu_seqlens, const int * seq_lens, int n_seqs,
                       const int * tables, int max_blocks, int block_size,
                       int n_heads, int head_dim, float scale, int window,
                       const int * comp_sel, const int * comp_nsel, int max_comp_sel,
                       int n_tokens, float * out);
int lk_hy4_hc_pre_f32(const float * x, const float * w_fn, const float * base_pre, const float * base_post,
                      const float * norm_w,
                      float s_pre, float s_post, float magnitude, float hc_eps, float rms_eps,
                      int n_tokens, int hc, int n, float * scratch, float * cur, float * post);
int lk_hy4_add_rmsnorm_hc_post(const float * a, const float * b, const float * norm_w,
                               const float * x, const float * post, float * out,
                               float eps, int n_tokens, int hc, int n);
int lk_mul_sigmoid(const float * x, const float * gate, float * out, int n);
int lk_l2_prefetch_begin(const void * const * ptrs, const size_t * sizes, int count);
void lk_l2_prefetch_stop(void);
int lk_cuda_gemv_q8_0_multi_m(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                              float * o0, float * o1, float * o2, float * o3,
                              int n0, int n1, int n2, int n3, int nmat, int m, int k);
int lk_cuda_gemv_q4_0_multi_m(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                              float * o0, float * o1, float * o2, float * o3,
                              int n0, int n1, int n2, int n3, int nmat, int m, int k);
int lk_hy4_route_topk(const float * logits, const float * bias, int n_tokens, int n_experts, int k,
                      int router_sigmoid, int normalize, float scale, uint32_t * out_ids, float * out_weights, const int * held, float prior);
int lk_mla_absorb_q8(const float * q, const uint8_t * wkb, float * out, int n_tokens, int n_heads, int nope, int kv_lora, int rope);
int lk_mla_vproj_q8(const float * a, const uint8_t * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora);
int lk_kv_write_single(const float * k, float * kc, const int * slots, int n_tokens, int row_len);
int lk_cuda_memcpy_d2h_stream(void * dst, const void * src, size_t bytes);
int lk_cuda_d2h_async(void * dst_pinned, const void * src_dev, size_t bytes);
int lk_cuda_h2d_async(void * dst_dev, const void * src_pinned, size_t bytes);
int lk_cuda_route_event_record(void);
int lk_cuda_route_event_sync(void);
int lk_cuda_route_doorbell_record(uint32_t * out_seq);
int lk_cuda_route_doorbell_wait(uint32_t target_seq);
int lk_cuda_cpu_async_begin(size_t n_elems, float ** out_h_buf, uint32_t ** out_h_flag, uint32_t * out_seq, int * out_slot);
int lk_cuda_cpu_async_join(float * d_out, int slot, uint32_t target_seq, int n_elems);
int lk_local_moe_nvfp4(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit,
                       const void * const * host_blob_ptrs, const float * host_scales,
                       const int * host_exp_first, const int * host_exp_len, int n_experts,
                       const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
/* Dual-GPU Compute Peer Engine (GPU1 executes its own resident experts at local VRAM BW) */
int lk_peer_init(int main_dev, int peer_dev);
int lk_peer_copy_fill(int peer_dev, void * dst, const void * src, size_t bytes);
int lk_peer_copy_event_record(int peer_dev);
int lk_peer_copy_event_wait(int peer_dev);
int lk_peer_copy_event_sync(int peer_dev);
int lk_peer_moe_launch(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int ffn, float limit,
                       const void * const * host_blob_ptrs, const float * host_scales,
                       const int * host_exp_first, const int * host_exp_len, int n_experts,
                       const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
int lk_peer_moe_launch_host_x(int main_dev, int peer_dev, const float * h_x_pinned, int m, int hidden, int ffn, float limit,
                              const void * const * host_blob_ptrs, const float * host_scales,
                              const int * host_exp_first, const int * host_exp_len, int n_experts,
                              const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
int lk_peer_moe_join(int main_dev, int peer_dev, float * d0_out, int n_elems);
int lk_add_inplace(float * dst, const float * src, int n);
/* cuBLAS FP16 Tensor Core quantized GEMM (m > 4) + Prefill MoE streaming TC */
int lk_gemm_quant_fp16_tc(int dtype, const uint8_t * w_packed, const float * x_f32, float * out_f32, int m, int k, int n);
int lk_moe_nvfp4_tc_prefill(const float * x, const void * const * blobs, const uint8_t * is_host,
                            const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                            const int * pair_tokens, const float * pair_weights, int n_pairs,
                            int hidden, int ffn, float limit, float * out);
int lk_peer_moe_tc_prefill_prep(int main_dev, int peer_dev, const float * d0_x, int m, int hidden, int zero_peer_out);
int lk_peer_moe_tc_prefill_exec(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit,
                                const void * const * blobs, const uint8_t * is_host,
                                const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                const int * pair_tokens, const float * pair_weights, int n_pairs);
/* Decode-time PCIe hybrid NVFP4 MoE streaming (GPU0 + GPU1 concurrent with NUMA CPU pool) */
int lk_local_moe_nvfp4_stream(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit, int host_pinned,
                              const void * const * host_blob_ptrs, const float * host_scales,
                              const int * host_exp_first, const int * host_exp_len, int n_experts,
                              const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
int lk_peer_moe_decode_prep(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                            int m, int hidden, int zero_peer_out);
int lk_peer_moe_nvfp4_stream(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                             const void * const * host_blob_ptrs, const float * host_scales,
                             const int * host_exp_first, const int * host_exp_len, int n_experts,
                             const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
/* FP16 & FP8 (E4M3) MLA KV cache write & attention + SWA ring support */
int lk_kv_write_single_f16(const float * k, void * kc_f16, const int * slots, int n_tokens, int row_len);
int lk_mla_attention_f16(const float * q, const void * kc_f16, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                         const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                         const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out);
int lk_kv_write_single_fp8(const float * k, void * kc_fp8, const int * slots, int n_tokens, int kv_lora, int rope);
int lk_mla_attention_fp8(const float * q, const void * kc_fp8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                         const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                         const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out);
int lk_gather_rows_f16(const void * src_f16, const int * rows, float * out, int n_rows, int cols);
int lk_gather_rows_fp8(const void * src_fp8, const int * rows, float * out, int n_rows, int kv_lora, int rope);
int lk_hy4_indexer_pool_f16(const void * kc_f16, const int * pool_slots, const float * ape,
                            int n_pool, int kpool, int idx_dim, float * pooled_out);
int lk_cuda_linear_bf16(const float * x, const uint16_t * w_bf16, float * out, int m, int k, int n);
int lk_cuda_memcpy_d2d_stream(void * dst, const void * src, size_t bytes);
/* GPU-side Hy4 sparse indexer pooling & exact top-K selection */
int lk_hy4_indexer_pool(const float * kc, const int * pool_slots, const float * ape,
                        int n_pool, int kpool, int idx_dim, float * pooled_out);
int lk_hy4_indexer_topk(const float * iq, const float * w, const float * pooled,
                        const int * tok_seq, const int * tok_visible,
                        const int * seq_pool_off, int n_tokens, int heads, int idx_dim,
                        int keep_pools, int max_vis, int * out_pools, int * out_counts);
/* 2-pass exact screened Q8_0 lm_head argmax (for DFly2 drafting) */
int lk_build_q8_screen2(const uint8_t * w_q8, uint32_t * codes, void * scales_f16, int rows, int cols);
int lk_q8_screen2_argmax(const float * x, const uint8_t * w_q8, const uint32_t * codes, const void * scales_f16,
                         int m, int cols, int rows, unsigned long long * out_keys);
#endif

int lk_cuda_init(int device, int * cc_major, int * cc_minor, char * name, int name_len);
int lk_cuda_memory(int device, size_t * free_bytes, size_t * total_bytes);
void * lk_cuda_malloc(size_t bytes);
void lk_cuda_free(void * p);
int lk_cuda_memcpy_h2d(void * dst, const void * src, size_t bytes);
int lk_cuda_memcpy_d2h(void * dst, const void * src, size_t bytes);
int lk_cuda_memset(void * dst, int value, size_t bytes);
int lk_cuda_memset_async(void * dst, int value, size_t bytes);
int lk_cuda_synchronize(void);
int lk_cuda_stream_synchronize(void);
int lk_cuda_copy_auto(void * dst, const void * src, size_t bytes);
void * lk_cuda_malloc_on(int device, size_t bytes);
int lk_cuda_free_on(int device, void * p);
int lk_cuda_enable_peer(int from, int to);
int lk_cuda_peer_selftest(int peer_dev);
int lk_cuda_peer_verify_tail(const void * peer_ptr, size_t bytes);
int lk_cuda_pci_bus_id(int device, char * buf, int len);
int lk_cuda_peer_bandwidth(int peer_dev, float * gbps);
int lk_cuda_peer_free(int device, size_t * free_bytes, size_t * total_bytes);
int lk_cuda_memcpy_to_peer(void * dst, const void * src, size_t bytes);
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
int lk_cuda_gemv_q8_0_m1_split(const float * x, const uint8_t * w, float * out, int k, int n);
int lk_cuda_bench_gemv_q8_0r(const float * x, const uint8_t * w, float * out, int k, int n, int iters, float * ms);
int lk_cuda_bench_gemv_q8_0(const float * x, const uint8_t * w, float * out, int k, int n, int iters, float * ms);
int lk_dequant_rows_q8_0r(const uint8_t * src, float * out, int rows, int k);
int lk_cuda_gemv_q8_0r(const float * x, const uint8_t * w, float * out, int k, int n);
int lk_cuda_gemv_q8_0_multi(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3, float * o0, float * o1, float * o2, float * o3, int n0, int n1, int n2, int n3, int nmat, int k, int blocks);
int lk_cuda_gemv_f32_m1(const float * x, const float * w, float * out, int k, int n);
int lk_cuda_gemv_q8_0_m1(const float * x, const uint8_t * w, float * out, int k, int n);
int lk_cuda_gemv_q8_0(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q4_0(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q4_k(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q5_k(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q6_k(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_mxfp4(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_iq4_nl(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_iq(int dtype, const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_stq_pair1_matvec(const uint8_t * trellis, int rate_idx,
                             const uint8_t * suh_f16, const uint8_t * svh_f16,
                             const float * x, float * out, int m, int k, int n);
int lk_cuda_dequant_rows(int dtype, const uint8_t * src, float * out, int rows, int cols);
int lk_argmax(const float * logits, int rows, int cols, int * out);
int lk_kv_write(const float * k, const float * v, float * kc, float * vc, const int * slots, int n_tokens, int row_len);
int lk_attention(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                 int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out);
int lk_kv_copy(float * kc, float * vc, const int * src, const int * dst, int n, int block_size, int row_len);
int lk_copy_f32(const float * src, float * dst, size_t n);
/* Qwen4 grouped ops over [T, G, n] rows (row r = t*G + g) */
int lk_rmsnorm_groups(const float * x, const float * gamma, float * out, int rows, int groups, int n, float eps);
int lk_l2norm_groups(const float * x, float * out, int rows, int n, float eps);
int lk_group_mean(const float * x, float * out, int T, int G, int n);
int lk_add_grouped_scale(const float * res, const float * block, const float * w, float * out, int T, int G, int n);
int lk_mul_group_scale(const float * x, const float * s, float * out, int rows, int n);
int lk_ple_gate(const float * a, const float * b, float * out, int rows, int n);
int lk_conv1d(const float * x, const float * hist, const float * w, float * out, int T, int hist_rows, int C, int K, int dilation);
int lk_conv1d_history(float * x, float * hist, int T, int hist_rows, int C);
int lk_gdn(const float * q, const float * k, const float * v, const float * g, const float * beta, float * state, float * out,
           int t0, int t1, int k_heads, int heads, int dk, int dv);
int lk_scale(const float * x, float * out, float s, int n);
int lk_split_cols(const float * x, float * l, float * r, int rows, int cols, int a);
int lk_repeat_groups(const float * x, float * out, int rows, int groups, int n);
int lk_cuda_sample(const float * logits, int rows, int cols, int mode, float temperature, unsigned long long seed, unsigned long long * keys);
int lk_cuda_verify_rows(const float * logits, int rows, int vocab, const int * draft_ids, const float * temps,
                        const int * top_ks, const float * top_ps, const unsigned long long * seeds,
                        float * out_p_draft, int * out_full_tok, int * out_res_tok);
int lk_hc_down(const float * res, const float * gamma, const uint8_t * w, float * xn, float * lo, float * inject, int n, int groups, int n_lo, int n_inject, float eps, float inv_hc);
int lk_sigmoid_mul_mean(const float * xn, const float * gate, float * out, int groups, int n);
int lk_cuda_timer_start();
int lk_cuda_timer_stop_ms(float * ms);
int lk_fill(float * out, float v, int n);
int lk_moe_timed(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const uint8_t * const * wd, const float * router, int n_experts, int kk, int normalize, int dtype, int k, int ffn, int hidden, float * out, float * ms_topk, float * ms_gate_up, float * ms_down);
int lk_gdn_decay(const float * alpha, const float * dt, const float * al, float * out, int rows, int h);
int lk_scatter_add(const float * contrib, float * out, const int * t, int n_members, int hidden);
int lk_gather_q8_0(const uint8_t * table, const int * ids, float * out, int n_rows, int cols);
int lk_moe_gate_up(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const int * ids, float * act, int dtype, int k, int ffn, int n_sel, int n_routed_sel, const uint8_t * sg, const uint8_t * su, int sdtype);
int lk_moe_down(const uint8_t * const * wd, const float * act, const float * weights, const int * ids, float * out, int dtype, int k, int hidden, int n_sel, int n_routed_sel, const uint8_t * sd, int sdtype);
int lk_shared_gate(const float * x, const float * w, int k, float * out);
int lk_topk_softmax(const float * logits, int n_experts, int kk, int normalize, int * ids, float * weights, const float * shared_logit, int shared_id);
int lk_attention_hd(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                    int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out);

#ifdef __cplusplus
}
#endif

#endif
