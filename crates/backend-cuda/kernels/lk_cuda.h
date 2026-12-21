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
int lk_cuda_host_unregister(void * p);
void lk_host_stream_memcpy_nt(void * dst, const void * src, size_t bytes);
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
int lk_dsv41_attention(const float * q, const void * raw_kc, int raw_mode, int raw_row_bytes,
                       const int * raw_ring_bases, int raw_ring_cap,
                       const void * comp_kc, int comp_mode, int comp_row_bytes,
                       const float * sinks, const int * cu_seqlens, const int * seq_lens, int n_seqs,
                       const int * tables, int max_blocks, int block_size,
                       int n_heads, int head_dim, float scale, int window,
                       const int * comp_sel, const int * comp_nsel, int max_comp_sel,
                       int n_tokens, float * out);
int lk_rope_tail_mrope(const float * x, const int * pos3, float * out, int n_tokens, int n_heads, int head_dim, int rot_dim, int s1, int s2, float theta);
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
int lk_mla_absorb_q8_to_fp16(const float * q, const uint8_t * wkb, int n_tokens, int n_heads, int nope, int kv_lora, int rope);
int lk_mla_vproj_q8(const float * a, const uint8_t * wvb, float * out, int n_tokens, int n_heads, int value_mla, int kv_lora);
int lk_kv_write_single(const float * k, float * kc, const int * slots, int n_tokens, int row_len);
int lk_cuda_memcpy_d2h_stream(void * dst, const void * src, size_t bytes);
int lk_cuda_d2h_async(void * dst_pinned, const void * src_dev, size_t bytes);
int lk_cuda_h2d_async(void * dst_dev, const void * src_pinned, size_t bytes);
int lk_cuda_route_event_record(void);
int lk_cuda_route_event_sync(void);
int lk_cuda_event_create_notiming(void ** out_ev);
void lk_cuda_event_destroy(void * ev);
int lk_cuda_event_record_main(void * ev);
int lk_cuda_event_query(void * ev);
int lk_cuda_event_sync(void * ev);
int lk_local_moe_nvfp4(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit,
                       const void * const * host_blob_ptrs, const float * host_scales,
                       const int * host_exp_first, const int * host_exp_len, int n_experts,
                       const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
int lk_gpu_local_moe_nvfp4(const float * d_x, float * d_out, int m, int hidden, int ffn, float limit,
                           int top_k, int n_experts,
                           const void * const * d_layer_blobs, const float * d_layer_scales,
                           const uint32_t * d_topk_ids, const float * d_topk_weights);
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
int lk_peer_moe_launch_prepared_f16(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit,
                                    int copyback_f16,
                                    const void * const * host_blob_ptrs, const float * host_scales,
                                    const int * host_exp_first, const int * host_exp_len, int n_experts,
                                    const int * host_pair_tokens, const float * host_pair_weights, int n_pairs);
int lk_peer_moe_join(int main_dev, int peer_dev, float * d0_out, int n_elems);
int lk_peer_moe_join_f16(int main_dev, int peer_dev, float * d0_out, int n_elems);
int lk_add_inplace(float * dst, const float * src, int n);
int lk_add_fp16_inplace(float * dst, const void * src_fp16, int n);
int lk_f32_to_fp16(const float * src, void * dst_fp16, int n);
/* cuBLAS FP16 Tensor Core quantized GEMM (m > 4) + Prefill MoE streaming TC */
int lk_gemm_quant_fp16_tc(int dtype, const uint8_t * w_packed, const float * x_f32, float * out_f32, int m, int k, int n);
int lk_gemm_quant_fp16_tc_multi(int dtype, const float * x_f32,
                                const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                float * o0, float * o1, float * o2, float * o3,
                                int n0, int n1, int n2, int n3, int nmat, int m, int k);
int lk_gemm_q8_0_i8_tc_multi(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                             float * o0, float * o1, float * o2, float * o3,
                             int n0, int n1, int n2, int n3, int nmat, int m, int k);
int lk_moe_nvfp4_tc_prefill(const float * x, const void * const * blobs, const uint8_t * is_host,
                            const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                            const int * pair_tokens, const float * pair_weights, int n_pairs,
                            int hidden, int ffn, float limit, int host_pinned, float * out);
int lk_moe_nvfp4_tc_prefill_f16(const void * x_fp16, const void * const * blobs, const uint8_t * is_host,
                                const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                const int * pair_tokens, const float * pair_weights, int n_pairs,
                                int hidden, int ffn, float limit, int host_pinned, float * out);
int lk_peer_moe_tc_prefill_prep(int main_dev, int peer_dev, const float * d0_x, const float * h_x_pinned,
                                int m, int hidden, int zero_peer_out);
int lk_peer_moe_tc_prefill_exec(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                const void * const * blobs, const uint8_t * is_host,
                                const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                const int * pair_tokens, const float * pair_weights, int n_pairs);
int lk_peer_moe_tc_prefill_prep_f16(int main_dev, int peer_dev, const void * d0_x_fp16,
                                    const void * h_x_fp16_pinned, int m, int hidden,
                                    int zero_peer_out, int need_f32_d1_x);
int lk_peer_moe_tc_prefill_exec_f16(int main_dev, int peer_dev, int m, int hidden, int ffn, float limit, int host_pinned,
                                    const void * const * blobs, const uint8_t * is_host,
                                    const float * scales, const int * exp_first, const int * exp_len, int n_experts,
                                    const int * pair_tokens, const float * pair_weights, int n_pairs);
/* FP16 & Grouped-64 INT8 MLA KV cache write & attention (paged or SWA ring) */
int lk_kv_write_single_f16(const float * k, void * kc_f16, const int * slots, int n_tokens, int row_len);
int lk_gather_rows_f16_to_f32(const void * table_f16, const int * indices, float * out, int n_indices, int cols);
int lk_kv_write_single_i8_mla(const float * k, void * kc_i8, const int * slots, int n_tokens, int kv_lora, int rope);
int lk_kv_write_single_fp8_mla(const float * k, void * kc_fp8, const int * slots, int n_tokens, int kv_lora, int rope);
int lk_mla_attention_f16(const float * q, const void * kc_f16, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                         const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                         const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out);
int lk_mla_attention_i8(const float * q, const void * kc_i8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                        const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                        const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out);
int lk_mla_attention_fp8(const float * q, const void * kc_fp8, const float * sinks, const int * cu_seqlens, const int * seq_lens,
                         const int * tables, int max_blocks, int block_size, int n_heads, int kv_lora, int rope, float scale, int window,
                         const int * selected, const int * n_sel, int max_sel, const int * ring_bases, int ring_cap, int max_kv, int n_tokens, float * out);
int lk_test_e4m3_roundtrip(const float * in, float * out, int n);
/* GPU-side Hy4 sparse indexer pooling & exact top-K selection */
int lk_hy4_indexer_pool(const float * kc, const int * pool_slots, const float * ape,
                        int n_pool, int kpool, int idx_dim, float * pooled_out);
int lk_hy4_indexer_topk(const float * iq, const float * w, const float * pooled,
                        const int * tok_seq, const int * tok_visible,
                        const int * seq_pool_off, int n_tokens, int heads, int idx_dim,
                        int keep_pools, int max_vis, int * out_pools, int * out_counts);
/* Incremental 262k paged FP16 Hy4 sparse indexer & fused KV norm+RoPE */
int lk_hy4_kv_norm_rope(const float * kv_pe, const float * norm_w, const int * positions,
                        int n_tokens, int kv_lora, int rope_dim, float theta, float eps, float * out);
int lk_hy4_kv_norm_mrope(const float * kv_pe, const float * norm_w, const int * pos3,
                         int n_tokens, int kv_lora, int rope_dim, int s1, int s2, float theta, float eps, float * out);
int lk_hy4_idx_stage_copy(const float * vg, float * stage, const int * src_rows, const int * dst_rows, int n_copy, int row_len);
int lk_hy4_idx_pool_fuse_f16(const float * vg, const float * stage, const int * mem_srcs, const int * dst_pool_slots,
                             const int * pool_pos, const float * ape, const float * norm_w,
                             int n_pools, int kpool, int idx_dim, int rope_dim, float theta, float eps, void * pool_f16);
int lk_hy4_idx_pool_fuse_mrope_f16(const float * vg, const float * stage, const int * mem_srcs, const int * dst_pool_slots,
                                   const int * pool_pos3, const float * ape, const float * norm_w,
                                   int n_pools, int kpool, int idx_dim, int rope_dim, int s1, int s2,
                                   float theta, float eps, void * pool_f16);
int lk_hy4_idx_paged_topk(const float * iq, const float * w, const void * pool_f16,
                          const int * tok_seq, const int * tok_visible, const int * block_tables,
                          int max_blocks, int pools_per_block, int n_tokens, int heads, int idx_dim,
                          int keep_pools, int max_vis, int * out_pools, int * out_counts);
int lk_hy4_idx_expand_pools_to_cells(const int * pools, const int * pool_counts,
                                     const int * tok_seq, const int * tok_rank,
                                     const int * block_tables, int max_blocks, int block_size,
                                     int kpool, int keep_pools, int max_sel, int n_tokens,
                                     int * out_cells, int * out_n_sel);
/* 2-pass exact screened Q8_0 lm_head argmax (for DFly2 drafting) */
int lk_build_q8_screen2(const uint8_t * w_q8, uint32_t * codes, void * scales_f16, int rows, int cols);
int lk_q8_screen2_argmax(const float * x, const uint8_t * w_q8, const uint32_t * codes, const void * scales_f16,
                         int m, int cols, int rows, unsigned long long * out_keys);
int lk_q8_screen2_sample(const float * x, const uint8_t * w_q8, const uint32_t * codes, const void * scales_f16,
                         int m, int cols, int rows,
                         const float * temps, const int * top_ks, const float * top_ps,
                         const unsigned long long * seeds,
                         unsigned long long * out_keys, uint32_t * out_nsupp,
                         uint32_t * out_ids, float * out_probs, float * out_draft_prob);
#endif

int lk_cuda_init(int device, int * cc_major, int * cc_minor, char * name, int name_len);
int lk_cuda_device_info(int device, char * name, int name_len, char * uuid, int uuid_len);
int lk_cuda_memory(int device, size_t * free_bytes, size_t * total_bytes);
void * lk_cuda_malloc(size_t bytes);
void lk_cuda_free(void * p);
void * lk_cuda_malloc_async(size_t bytes);
void lk_cuda_free_async(void * p);
void lk_cuda_mempool_trim(void);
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
int lk_dequant_e4m3_to_f32(const uint8_t * src, float * dst, int n);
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
int lk_cuda_gemv_q8_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q8_0_multi_dp4a(const float * x, const uint8_t * w0, const uint8_t * w1, const uint8_t * w2, const uint8_t * w3,
                                 float * o0, float * o1, float * o2, float * o3, int n0, int n1, int n2, int n3, int nmat, int m, int k);
int lk_cuda_bench_gemv_q8_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n, int iters, float * ms);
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
int lk_cuda_sample_rows(const float * logits, int rows, int cols,
                        const float * temps, const int * top_ks, const float * top_ps,
                        const unsigned long long * seeds,
                        uint32_t * out_tokens, uint32_t * out_fallback);
int lk_cuda_verify_spec_rows(const float * logits, int rows, int cols,
                             const uint32_t * is_draft, const uint32_t * draft_ids,
                             const uint32_t * q_lens, const uint32_t * q_ids_all,
                             const float * q_probs_all, const float * q_draft_probs,
                             const float * temps, const int * top_ks, const float * top_ps,
                             const unsigned long long * seeds,
                             uint32_t * out_tokens, uint32_t * out_accepted, uint32_t * out_fallback);
int lk_hc_down(const float * res, const float * gamma, const uint8_t * w, float * xn, float * lo, float * inject, int n, int groups, int n_lo, int n_inject, float eps, float inv_hc);
int lk_hc_mix_m(const float * res, const float * gamma, const uint8_t * w_down, const uint8_t * w_up,
                float * xn, float * lo, float * inject, float * mixed,
                int m, int n, int groups, int n_lo, float eps, float inv_hc);
int lk_sigmoid_mul_mean(const float * xn, const float * gate, float * out, int groups, int n);
int lk_cuda_timer_start();
int lk_cuda_timer_stop_ms(float * ms);
int lk_fill(float * out, float v, int n);
int lk_moe_timed(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const uint8_t * const * wd, const float * router, int n_experts, int kk, int normalize, int dtype, int k, int ffn, int hidden, float * out, float * ms_topk, float * ms_gate_up, float * ms_down);
int lk_gdn_decay(const float * alpha, const float * dt, const float * al, float * out, int rows, int h);
int lk_gdn_prep(const float * qkv, float * hist, const float * conv_w,
                const float * beta_p, const float * alpha, const float * dt_bias, const float * a_log,
                float * q_out, float * k_out, float * v_out, float * g_out, float * beta_out,
                int T, int taps, int hk, int hv, int d, float eps);
int lk_rmsnorm_mul_sigmoid(const float * x, const float * gate, const float * gamma, float * out,
                           int total_heads, int d, float eps);
int lk_scatter_add(const float * contrib, float * out, const int * t, int n_members, int hidden);
int lk_gather_q8_0(const uint8_t * table, const int * ids, float * out, int n_rows, int cols);
int lk_moe_gate_up(const float * x, const uint8_t * const * wg, const uint8_t * const * wu, const int * ids, float * act, int dtype, int m, int k, int ffn, int n_sel, int n_routed_sel, const uint8_t * sg, const uint8_t * su, int sdtype);
int lk_moe_down(const uint8_t * const * wd, const float * act, const float * weights, const int * ids, float * out, int dtype, int m, int k, int hidden, int n_sel, int n_routed_sel, const uint8_t * sd, int sdtype);
int lk_shared_gate(const float * x, const float * w, int k, float * out);
int lk_topk_softmax(const float * logits, int n_experts, int kk, int normalize, int * ids, float * weights, const float * shared_logit, int shared_id);
int lk_topk_softmax_m(const float * logits, const float * x, const float * shared_w, int m, int hidden, int n_experts, int kk, int normalize, int * ids, float * weights, int shared_id);
int lk_attention_hd(const float * q, const float * kc, const float * vc, const int * cu_seqlens, const int * seq_lens, const int * tables,
                    int max_blocks, int block_size, int n_heads, int n_kv_heads, int head_dim, int n_tokens, float * out);
/* Grouped-64 INT8 standard KV + Qwen4 QSA sparse attention (CUDA-graph capturable) */
int lk_kv_write_i8(const float * k, const float * v, void * kc_i8, void * vc_i8,
                   const int * slots, int n_tokens, int row_len, int row_bytes);
int lk_attention_sel(const float * q, const float * kc, const float * vc,
                     const int * cu_seqlens, const int * seq_lens, const int * tables,
                     const int * sel_slots, const int * n_sel, int max_sel,
                     int max_blocks, int block_size, int n_heads, int n_kv_heads,
                     int head_dim, int n_tokens, float * out);
int lk_attention_hd_sel(const float * q, const float * kc, const float * vc,
                        const int * cu_seqlens, const int * seq_lens, const int * tables,
                        const int * sel_slots, const int * n_sel, int max_sel,
                        int max_blocks, int block_size, int n_heads, int n_kv_heads,
                        int head_dim, int n_tokens, float * out);
int lk_attention_hd_i8(const float * q, const void * kc_i8, const void * vc_i8,
                       const int * cu_seqlens, const int * seq_lens, const int * tables,
                       const int * sel_slots, const int * n_sel, int max_sel,
                       int max_blocks, int block_size, int n_heads, int n_kv_heads,
                       int head_dim, int row_bytes, int n_tokens,
                       float * split_scratch, int splits, float * out);
/* FP16 standard KV write/decode & GQA-shared Tensor Core Prefill FlashAttention */
int lk_kv_write_f16(const float * k, const float * v, void * kc_f16, void * vc_f16,
                    const int * slots, int n_tokens, int row_len);
int lk_kv_write_fp8(const float * k, const float * v, void * kc_fp8, void * vc_fp8,
                    const int * slots, int n_tokens, int row_len, int row_bytes);
int lk_attention_hd_f16(const float * q, const void * kc_f16, const void * vc_f16,
                        const int * cu_seqlens, const int * seq_lens, const int * tables,
                        const int * sel_slots, const int * n_sel, int max_sel,
                        int max_blocks, int block_size, int n_heads, int n_kv_heads,
                        int head_dim, int n_tokens,
                        float * split_scratch, int splits, float * out);
int lk_attention_hd_fp8(const float * q, const void * kc_fp8, const void * vc_fp8,
                        const int * cu_seqlens, const int * seq_lens, const int * tables,
                        const int * sel_slots, const int * n_sel, int max_sel,
                        int max_blocks, int block_size, int n_heads, int n_kv_heads,
                        int head_dim, int row_bytes, int n_tokens,
                        float * split_scratch, int splits, float * out);
int lk_flash_attention_prefill(const float * q, const void * kc, const void * vc,
                               const int * cu_seqlens, const int * seq_lens, const int * tables,
                               int max_blocks, int block_size, int n_heads, int n_kv_heads,
                               int head_dim, int row_bytes, int kv_mode, int n_tokens, float * out);
int lk_qsa_update_pools_decode(const float * k_raw, const int * positions,
                               const int * seq_lens, const int * tables, const int * stage_slots,
                               const float * k_norm, float * stage, int * stage_pos, void * pooled_f16,
                               int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps);
int lk_qsa_update_pools_batch(const float * k_raw, const int * positions,
                              const int * cu_seqlens, const int * seq_lens, const int * tables,
                              const int * stage_slots, const float * k_norm,
                              float * stage, int * stage_pos, void * pooled_f16,
                              int n_seqs, int n_tokens, int max_blocks,
                              int block_size, int kpool, int idx_dim, float theta, int rot_dim, float eps);
int lk_qsa_select_cells(const float * q_idx, const void * pooled_f16,
                        const int * cu_seqlens, const int * seq_lens, const int * tables,
                        int max_blocks, int block_size, int kpool, int idx_heads, int idx_dim,
                        int top_k, int t_base, int q_chunk, int max_pools_cap,
                        unsigned int * score_scratch, int score_stride,
                        int * sel_slots, int * n_sel, int max_sel);
/* Fused Qwen4 decode ops */
int lk_hc_combine(const float * res, const float * block, const float * inject, float * out, int T, int G, int n);
int lk_rmsnorm_rope(const float * x, const float * gamma, const int * pos, float * out,
                    int n_tokens, int n_heads, int head_dim, float theta, int rope_type, int rot_dim, float eps);
/* Mapped pinned doorbell ring for pipelined zero-copy CPU MoE accumulation */
int lk_cpu_moe_ring_acquire(int n_floats, int * out_slot, float ** out_h_ptr,
                            uint32_t ** out_flag_ptr, uint32_t * out_seq);
int lk_cpu_moe_ring_wait_and_add(int slot, uint32_t seq, float * d_out, int n_floats);
/* Q8_1 __dp4a GEMV for Q4_0 weights (used by DFly2 drafter) */
int lk_cuda_gemv_q4_0_dp4a(const float * x, const uint8_t * w, float * out, int m, int k, int n);
int lk_cuda_gemv_q4_0_multi_dp4a(const float * x, const uint8_t * w0, const uint8_t * w1,
                                 const uint8_t * w2, const uint8_t * w3,
                                 float * o0, float * o1, float * o2, float * o3,
                                 int n0, int n1, int n2, int n3, int nmat, int m, int k);
/* Mapped pinned GPU->CPU route doorbell */
int lk_cuda_route_doorbell_record(uint32_t * out_seq);
int lk_cuda_route_doorbell_wait(uint32_t target_seq);
/* Pipelined decode/verify NVFP4 MoE PCIe streamer + TC prefill warmup */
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
int lk_prefill_tc_warmup(int main_dev, int peer_dev, size_t slot_bytes, int hidden, int ffn);
int lk_cuda_get_device(void);
int lk_cuda_set_device(int device);
/* Exact-BF16 router GEMV and stream-ordered D2D copy for SWA snapshots */
int lk_cuda_linear_bf16(const float * x, const uint16_t * w_bf16, float * out, int m, int k, int n);
int lk_cuda_memcpy_d2d_stream(void * dst, const void * src, size_t bytes);
uint64_t lk_cuda_scratch_epoch(void);
int lk_cuda_host_register_mapped(void * page_ptr, size_t page_len, const void * host_ptr, void ** out_dev_ptr);
int lk_embed_q8_from_argmax_keys(const uint8_t * table, const unsigned long long * keys,
                                 float * out, int bsz, int cols, int vocab_rows);
int lk_hy4_output_hc_norm_f32(const float * x, const float * w_fn, const float * base_pre,
                              const float * norm_w, float s_pre, float hc_eps, float rms_eps,
                              int n_tokens, int hc, int n, float * scratch, float * cur);
int lk_hy4_engram_apply(const float * x, const float * signal, const float * gate,
                        const float * hc_scale, const float * valid, float * out,
                        int n_tokens, int hc, int n);
int lk_gdn_batched(const float * q, const float * k, const float * v, const float * g, const float * beta,
                   float * const * states, float * const * snap_states, const int * cu_seqlens,
                   float * out, int n_seqs, int k_heads, int heads, int dk, int dv);
int lk_gdn_prep_batched(const float * qkv, float * const * hists, float * const * snap_hists,
                        const int * cu_seqlens, const float * conv_w,
                        const float * beta_p, const float * alpha, const float * dt_bias, const float * a_log,
                        float * q_out, float * k_out, float * v_out, float * g_out, float * beta_out,
                        int n_seqs, int taps, int hk, int hv, int d, float eps);
/* DeepSeek-V4.1 zero-sync GPU ops & dual-GPU fused STQ PAIR1 MoE */
int lk_dsv41_hc_collapse(const float * x, const float * pre, float * out, int n_tokens, int hc, int d);
int lk_dsv41_pool_ratio2(const void * pend_kc, int pend_fp16, const int * prev_slots,
                         const float * state_kv, const float * state_score,
                         const int * odd_rows, float * out, int n_blocks, int head_dim);
int lk_dsv41_route_topk(const float * logits, const float * bias, const uint8_t * held,
                        float route_prior, int n_tokens, int n_experts, int top_k,
                        int normalize, float weights_scale,
                        uint32_t * out_ids, float * out_wts);
int lk_dsv41_kv_write_mxfp8(const float * src, void * kc, const int * slots,
                            int n_rows, int head_dim, int row_bytes);
int lk_dsv41_kv_read_mxfp8(const void * kc, const int * slots, float * dst,
                           int n_rows, int head_dim, int row_bytes);
int lk_dsv41_kv_write_comp_fp4(const float * src, void * kc, const int * slots,
                               int n_rows, int d_h, int d_idx, int row_bytes);
int lk_dsv41_kv_read_comp_fp4(const void * kc, const int * slots, float * dst,
                              int n_rows, int d_h, int d_idx, int row_bytes);
int lk_dsv41_round_mxfp4(const float * src, float * dst, int n_blocks32);
int lk_dsv41_indexer_run(const float * iq, const float * iw,
                         const void * comp_kc, int comp_mode, int comp_row_bytes,
                         int d_h, int d_idx, int n_idx_h, int ratio, int top_k,
                         const int * cu_seqlens, const int * seq_lens, int n_seqs,
                         const int * tables, int max_blocks, int raw_block_size, int comp_block_size,
                         int n_tokens, int max_vis_all,
                         int pick_blk, int use_blk, int cand_bs, int cand_kb,
                         const uint8_t * prev_cand_mask, int prev_max_blks,
                         uint8_t * out_cand_mask, int out_max_blks,
                         int * out_sel, int * out_nsel);
int lk_dsv41_permute_groups_in(const float * src, float * dst, int t, int g, int d_g);
int lk_dsv41_permute_groups_out(const float * src, float * dst, int t, int g, int r_o);
int lk_dspark_write_kv(uint16_t * ring_fp16, int32_t * ring_pos,
                       const float * kv, const int32_t * slots, const int32_t * positions,
                       int n_rows, int ring_cap, int head_dim);
int lk_dspark_block_attention(const float * q, const float * k_block,
                              const uint16_t * ring_fp16, const int32_t * ring_pos,
                              const float * sinks, const int32_t * slots,
                              const int32_t * anchor_pos, float * out,
                              int B, int W, int H, int D, int window, int ring_cap);
typedef struct LkMxfp4ExpDesc {
    const uint8_t * gate;
    const uint8_t * up;
    const uint8_t * down;
    float sc_g;
    float sc_u;
    float sc_d;
    int first;
    int me;
    int pad;
} LkMxfp4ExpDesc;
int lk_cuda_moe_mxfp4_grouped(const float * x, float * out, int hidden, int ffn, float limit,
                              const LkMxfp4ExpDesc * host_descs, int n_experts,
                              const int * host_toks, const float * host_wts, int n_pairs);
int lk_cuda_stq_moe_local_exec(int main_dev, const float * d_x, float * d_out,
                               int m, int hidden, int ffn, float limit,
                               const void * const * blob_ptrs, const uint8_t * is_host,
                               const size_t * blob_bytes,
                               const int * gu_rates, const int * up_rates, const int * d_rates,
                               const int * exp_first, const int * exp_len, int n_experts,
                               const int * pair_tokens, const float * pair_weights, int n_pairs);
int lk_cuda_stq_moe_peer_prep(int main_dev, int peer_dev, const float * d0_x, int m, int hidden);
int lk_cuda_stq_moe_peer_exec(int main_dev, int peer_dev,
                              int m, int hidden, int ffn, float limit,
                              const void * const * blob_ptrs, const uint8_t * is_host,
                              const size_t * blob_bytes,
                              const int * gu_rates, const int * up_rates, const int * d_rates,
                              const int * exp_first, const int * exp_len, int n_experts,
                              const int * pair_tokens, const float * pair_weights, int n_pairs);
int lk_cuda_stq_moe_peer_launch(int main_dev, int peer_dev, const float * d0_x,
                                int m, int hidden, int ffn, float limit,
                                const void * const * blob_ptrs, const uint8_t * is_host,
                                const size_t * blob_bytes,
                                const int * gu_rates, const int * up_rates, const int * d_rates,
                                const int * exp_first, const int * exp_len, int n_experts,
                                const int * pair_tokens, const float * pair_weights, int n_pairs);

#ifdef __cplusplus
}
#endif

#endif
