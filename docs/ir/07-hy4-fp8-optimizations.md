# Clean-Room Algorithmic Specifications: Hy4-flash (`262K` / `--kv fp8`) Optimization Pass

This document records clean-room algorithmic specifications extracted from sibling reference repositories (`basalt`, `fork`, `freetoken`, `llama.cpp`, `maya`, `sglang`, `strata`, `vllm`) alongside novel `llm-server`-specific optimizations designed for Hy4-flash (`hy4flash`, `148.5 GiB` NVFP4 + `59.01 GiB` E4M3 Engram + `0.52 GiB` DFly2) under `262,144` context, `--kv fp8` (`656 B/row` block-128 pow2-scaled E4M3), stochastic sampling (`temperature=1.0`, `top_p=0.95`), and lossless routing. No source code is copied from reference repositories.

---

## 1. Clean-Room Specifications Extracted from Reference Repositories

### 1.1 Basalt (`v0.10.0`)
- **Single-pass 16K prompt chunking with bounded intermediates**: Process long solo prompts in chunks up to `16K` tokens (matching `17,664` for `~17.1K` chat-templated prompts) so offloaded MoE experts are scanned once rather than `4–5×`, while sub-chunking wide attention / Engram / FFN intermediates to `<= 1,024–2,048` rows to stay inside tight GPU0 VRAM headroom.
- **Repeat-miss VRAM admission & non-evicting prefill**: Require repeated misses (`kPromoteWindow` / session `looks` threshold) before evicting profile-warmed experts, keep peer GPU slots as stable homes, and never allow prefill chunks to churn decode expert residency.
- **Tight peer VRAM reservation**: Reserve only peer MoE activation + staging headroom on secondary GPUs (no attention / KV / Engram cache on peer devices), maximizing resident expert capacity.
- **DFly2 confidence gating**: Gate autoregressive draft head steps against a calibrated expected-tokens-per-millisecond `DraftPolicy` that distinguishes GPU-resident cost scaling from CPU-offloaded MoE cost scaling.

### 1.2 Fork (`fork/{basalt,freetoken,strata}`)
- **Fused identity hyper-connection (`iHC`) stream updates**: Avoid intermediate materialization of `[T, hc * hidden]` buffers across attention and FFN post-blocks.
- **DFly2 target-KV reuse geometry**: 5 dense MLA + SwiGLU layers reading sparse target KV layers (`[25, 29, 33, 37, 41]`) read-only with hidden-correction + confidence head, plus async host Engram staging.
- **Tight discrete-GPU VRAM reserve**: Size GPU reserve from concrete peak activation footprints rather than conservative multi-GiB margins.

### 1.3 Strata
- **Disjoint GPU0/GPU1 expert cache ownership**: Prevent duplicate promotion across primary and peer GPUs so combined VRAM residency is maximized without cross-card waste.
- **NVFP4 PCIe decode streaming avoidance**: Because NVFP4 expert blobs (`3.80 MiB` on Hy4-flash) are ~2× larger than low-bit IQ blobs, high-share PCIe decode streaming over PCIe Gen3 x16 saturates host DMA / QPI and degrades decode latency relative to multi-socket AVX2 CPU execution.

### 1.4 FreeToken
- **Copy-vs-compute prefill amortization**: For offloaded MoE prefill (`chunk_time ≈ max(copy, compute)`), expanding solo prefill chunk size amortizes the fixed per-chunk non-resident expert scan across `4×` more tokens.
- **Lossless Leviathan-Chen rejection invariants**: Maintain exact target distribution `P(x)` equivalence under arbitrary normalized draft distributions `Q(x)`.

### 1.5 Project Maya
- **Bounded multi-threaded load/pinning**: Parallelize host-side initialization work across bounded worker threads while preserving CPU affinity and avoiding OS page-cache/swap thrashing.
- **Hot-swap admission margin**: Require `cand_looks >= victim_looks + margin` before evicting an actively hit GPU resident slot so marginal misses cannot thrash hot slots.

### 1.6 llama.cpp, SGLang, and vLLM
- **llama.cpp (`hy_v4_flash`)**: Reference numerical invariants for iHC, absorbed MLA with learnable sinks and sigmoid gates, pooled sparse indexer, Engram 3-gram hashing, and sigmoid-biased latent MoE.
- **SGLang**: Paged block-FP8 FlashMLA metadata layout and adaptive split-K scheduling.
- **vLLM**: Vectorized hardware `e4m3x2 -> half2` conversion (`cvt.rn.f16x2.e4m3x2`) and `656 B/row` block-128 pow2-scaled E4M3 MLA KV layout (`[512 E4M3 | 4 f32 pow2 scales | 64 f16 rope]`).

---

## 2. Novel `llm-server` Optimizations (Beyond Reference Repositories)

1. **Single-Sync `N`-Step (`2..=5`) GPU-Chained Stochastic DFly2 Heads (`dfly_head_n_steps_sampled`)**:
   - Generalizes 2-step stochastic drafting to `2..=5` GPU-chained steps using zero-copy mapped host `Q8_0` `token_embd` (`lk_embed_q8_from_argmax_keys`) and `Q8Screen2` sparse-`Q` sampling (`lk_quant_screen2_sample`), reducing DFly2 head stream synchronizations from up to `7` down to `1` per round while preserving exact stochastic `Q_j` distributions (`mean_committed = 2.82`, `accept_pct = 62.2%`).
   - Also removes the `step >= 2 && B == 1` guard disabling `dfly_conf_and_sample` on any unchained tail step.

2. **Single-Pass `WQ = 5, 6` Multi-Query DFly2 MLA (`k_dfly_mla_attention_i8_mq<5/6, IS_FP8>`)**:
   - Extends `k_dfly_mla_attention_i8_mq` from `WQ ∈ {2, 3, 4}` to `WQ ∈ {2, 3, 4, 5, 6}` (using `__launch_bounds__(128, 1)` for `WQ >= 5` to remain spill-free), eliminating the `q_groups = 2` double target-KV HBM read cliff at `k = 4, 5` (`width = 5, 6`).

3. **Sequence-Aware Post-Rejection Fallback Skip + `MAX_CAND = 4096` GPU Nucleus Capacity**:
   - Doubles static-SMEM nucleus capacity in `k_sample_rows` and `k_verify_spec_rows` from `2,048` to `4,096` (`~35.5 KiB < 48 KiB` default static SMEM).
   - In `verify_speculative_tokens_impl`, tracks per-sequence rejection boundaries (`specs[r].draft.is_some()` draft chain followed by `specs[r].draft.is_none()` bonus row) and skips host `483 KiB` D2H + `120,832`-element single-core CPU sorts for all dead rows after the first rejected draft token of a sequence.

4. **In-Place `hy4_add_rmsnorm_hc_post` + `copy_rows_into` Zero-Double-Buffering Sub-Chunking**:
   - Removes `__restrict__` aliasing constraints on `(x, out)` in `k_hy4_add_rmsnorm_hc_post[_v4]` and updates `x` `[T, hc * hidden]` in-place when uniquely owned (`TensorHandle::is_uniquely_owned()` + `Arc::strong_count == 1` + `graph::Mode::Idle`), saving `828 MiB` at `T = 17,664`.
   - Adds `alloc_uninit_matrix` + `copy_rows_into` to stream `1,024–2,048`-row sub-chunks directly into a single output buffer across `engram` (in-place into `x`, saving `1,656 MiB`), `attention` (saving `207 MiB`), Layer-0 dense FFN (saving `207 MiB`), and MoE `shared_out` (saving `500+ MiB`), keeping peak GPU0 activations at `T = 17,664` to `~1.34 GiB`.

5. **Safe Drop-Ordered 16-Thread `register_host_memory_sync` + `MADV_RANDOM` Engram Mmap + 4-Thread Warmer**:
   - Reorders `CudaBackend` fields so `bg_pin` unregisters pinned host memory *before* `weights` / `host_expert_cache` unmap backing RAM, routes `register_host_memory` through 16-thread `register_host_memory_sync`, pre-drops stale file page cache before staging, applies `MADV_RANDOM` on mapped Engram ranges to kill Linux's `128 KiB` (`32×`) page-fault readahead storm on random 96-byte 3-gram reads, and parallelizes `spawn_engram_warmer` across 4 NUMA-balanced threads.

6. **Bit-Exact FP16 Power-of-Two Unpack in `MlaFp8` TC Prefill & Gather**:
   - Uses single-instruction `__hmul2(e4m3x2_to_h2(raw), __float2half2_rn(sc))` when `sc ∈ [2^-13, 2^7]` (`[1/8192, 128]`, where `448 * 128 = 57344 <= 65504` and `2^-9 * 2^-13 = 2^-22 >= 2^-24`, guaranteeing exact IEEE-754 FP16 exponent shift with zero overflow and zero rounding drift vs FP32 multiply+round), cutting `MlaFp8` unpack instructions by `4×`.

---

## 3. Pass-2 Refactoring & Deep Audit Optimizations

1. **Unclamped Stochastic DFly2 `n_chained`, Compact `SuffixDrafter`, Hybrid `DraftPolicy`, & Hy4 SWA `ring_cap`**:
   - Removes the `early_stop.is_none()` clamp on `n_chained` in `propose_dfly2_*` so single-stream (`bsz == 1`) stochastic decode chains all `max_k.min(4)` head steps in **1** stream sync (instead of `3–4` syncs + host `embedding` calls), while `DraftPolicy::choose_k` truncates post-draft at zero extra GPU cost.
   - Replaces `SuffixDrafter`'s `HashMap<u64, Vec<u32>>` with an identity-hashed compact fixed-ring `PosRing` (`[u32; 16]`, zero per-bucket heap allocations, O(1) circular insert) updated incrementally during prefill chunks so `262K` first-decode-step latency drops to `~0 ms`.
   - Attributes hybrid DFly2+Suffix rounds to their true target verification window `w = (1 + n_dfly + lookup_count).min(8)` in `DraftPolicy`, caps Hy4 SWA `ring_cap` via `swa_max_chunk = max_chunk.min(1536)` (reclaiming `~303 MiB` GPU0 VRAM = `+80` NVFP4 expert slots), eliminates 840 raw `cudaMalloc` SWA snapshot thrashing on `>= 8K` prefills, and removes the per-round `slice_rows` `ForwardStream` round-trip via deferred slicing in `SeqDflyState`.

2. **`262K` `block_tables` Arena Cache, Dead SWA Upload Skip, & 4-Segment Event-Fenced Staging Rings**:
   - Raises `GraphState::arena` `CACHE_ENTRY_MAX_BYTES` from `4 KiB` to `128 KiB` (`CACHE_MAX_BYTES = 2 MiB`) so `262K` `block_tables` (`64 KiB`) uploads once per step rather than `59×/step`, skips `d_tables` upload completely on all 30 SWA ring layers (`ring_cap > 0`), and packs `(ring_bases, write_slots)` into one H2D upload.
   - Converts `GraphState::arena` (`4 × 4 MiB`) and `UPLOAD_ARENA` (`4 × 8 MiB = 32 MiB`) into 4-segment `cudaEvent_t` (`cudaEventDisableTiming`) fenced rings, eliminating blocking `lk_cuda_stream_synchronize()` mid-step / mid-prefill stalls.

3. **Target MLA Verify (`T = 4..8`) Direct-FP16 Tensor Cores, 0-ULP Dense `MQ = 2/3`, 56-SM Sparse Indexer Waves, & In-Place `float4` Engram**:
   - Enables direct-FP16 cuBLAS TC absorb/vproj (`lk_mla_absorb_q8_to_fp16` / `lk_mla_vproj_q8(nullptr)`) + 32-head Tensor Core `launch_mla_tc_mh16` on sparse verify (`selected != nullptr && t >= 4 && max_kv >= 256`), cutting random `656 B` sparse KV HBM traffic by `4×` and eliminating FP32 `q`/`attn` materialization while keeping INT8-activation TC MLA (`mla_{absorb,vproj}_q8_i8_tc`) at `n_tokens >= 9` to preserve `< 1e-4` decode/speculative verification precision.
   - Keeps `selected == nullptr` `n_tokens <= 8` `split_k` invariant across `n_tokens = 1..8` (capped at `<= 16`) and extends `k_mla_attention_i8_mh8_mq<2/3>` for 0-ULP bit-identical multi-query SWA/dense attention.
   - Scales `k_hy4_idx_paged_score_f16_mq` CTAs from `64` (`56 + 8` 2nd-wave cliff on 56 Blackwell SMs) to `sm_count * 4 = 224` (4 full waves), uses transient `cudaMallocAsync` for `> 8 MiB` `idx_scores` (reclaiming `256–537 MiB` GPU0 VRAM after `262K` prefill), parallelizes sampler nucleus `__expf` across 512 threads, and introduces owned in-place `float4` `hy4_engram_kv_apply_slice_inplace` + `1,024`-row sub-chunked Engram prefetching + last-layer non-emitting prefill short-circuit.

4. **`NumaExpertPool` Cache-Line-Aligned Phase-2, AVX2 Vectorized SwiGLU (`lk_exp256_ps`), & Housekeeping-Core Isolation**:
   - Eliminates `chunk = 8` (`32 B` FP32 / `16 B` FP16) Phase-2 cache-line false sharing and `192×–384×` `act_q8_buf` DRAM/QPI re-reads on `m = 17,664` prefill by enforcing `chunk >= 16` (FP32), `chunk >= 32` (FP16), and `chunk = 64` for large prefill (`total_m > 64`), plus LPT job sorting, Phase-1 wave-tail smoothing (`want_p1 = (160 / n_jobs).clamp(3, 12)`), and Phase-0 `fetch_add(16)`.
   - Vectorizes clamped SwiGLU 8-wide in YMM registers via `lk_exp256_ps` (eliminating scalar `expf` PLT calls and `VZEROUPPER` spills), adds `nvfp4_q8_dot_4r_m2`, fixes atomic CPUID caching, isolates `ple_io_pool` / `EngramPrefetcher` / `spawn_engram_warmer` strictly onto non-`host_cpu` housekeeping cores (never waking global Rayon onto `NumaExpertPool` spin cores), and fixes `PleRowCache` failed-read insertion & `host_cache` straddling-chunk pinning bounds.
