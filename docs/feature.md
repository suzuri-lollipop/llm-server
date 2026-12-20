# 未実装・未最適化機能カタログ (`feature.md`)

このドキュメントは、初期ベースライン (`HEAD f6af57c`) 以降にコミット・統合された実装（`IR-05`、Wave 1〜6、DeepSeek-V4.1 `.basalt` 3 階層オフロード + `fp4` 圧縮 KV、`IMPROVEMENTS.md` Waves 1〜6）を §0 に整理したうえで、**まだ実装・最適化していない項目**を **デコード (Decode)**・**プレフィル (Prefill)**・**その他関連サブシステム** に分けて整理した一覧である。

> [!NOTE]
> 実装済み項目を二重開発・誤認識しないよう、§0 に現時点の実装済みベースラインを明記し、§1〜§3 ではその先に残っている未着手・改善余地のみを記載している。関連設計・性能記録は [README.md](../README.md)、[docs/plan.md](plan.md)、[docs/perf.md](perf.md)、[docs/hy4-flash.md](hy4-flash.md)、[docs/p2p.md](p2p.md) を参照。

---

## 0. 現時点の実装済みベースライン（対象外・前提）

### 0.1 コミット済みベースライン (`HEAD f6af57c`)

| 領域 | 実装済みの機能・カーネル・仕組み |
| :--- | :--- |
| **KV キャッシュ・長文** | 262k コンテキスト対応、Grouped-64 対称 INT8 KV (`MlaInt8`, `StdInt8`)、SWA 30 層リング KV＋128-bit Prefix-Hash テールスナップショット (`SWA_SNAPSHOT_LANDMARKS`) |
| **Attention / Indexer (MLA)** | Blackwell FlashMLA-TC プレフィル (`k_mla_attention_i8_tc_mh16`、`--kv int8` 時)、TC Q16 スパースインデクサー (`k_hy4_idx_paged_score_tc_q16`)＋GPU 側セル展開・ゼロ同期 `SparseSelectionDevice` |
| **Dense / 投影 GEMM** | Split-K Warp コアレス INT8 Tensor Core GEMM (`k_gemm_q8_i8_warp_tc`, `m <= 256`、`linears` 融合維持)、MLA `q8_to_fp16` 吸収・`lk_mla_vproj_q8`、BF16 ルーター GEMM (`lk_cuda_linear_bf16`, `m >= 9`) |
| **MoE 実行・ハイブリッド分散** | オンチップ `NVFP4→FP16` Tensor Core プレフィル (`k_moe_nvfp4_tc_gate_up` / `k_moe_nvfp4_tc_down`)、`N_SLOTS = 8` PCIe リング、`DecodeSplitTracker` による CPU/GPU1 バランシング、Mapped Doorbell＋ゼロコピー CPU MoE (`m <= 64`)、96 GB 単一 GPU 向け自動 `--no-stage-experts`・100% エキスパート自動ウォーム・ゼロ同期デバイス完結 GPU MoE (`lk_gpu_local_moe_nvfp4`, `m * top_k <= 512`) |
| **投機的デコード・ヘッド** | `Q8Screen2` 2-bit スクリーニング `lm_head`、DFly2 2 ステップ GPU ヘッド (`dfly_head_two_steps_*`)＋opt-in 区分 CUDA Graph (`LK_DFLY_GRAPH=1`)、3-gram `SuffixDrafter`、Qwen4 `blk.40` In-File MTP＋DeltaNet/Conv リカレント状態ロールバック |
| **サービング・HTTP** | ステップ `N-1` detokenize / SSE 送信とステップ `N` GPU forward のオーバーラップ (`crates/server/src/engine_thread.rs:398-409`)、HTTP クライアント切断検知時の自動 `engine.abort` (`engine_thread.rs:331-339`)、OpenAI (`/v1/chat/completions`, `/v1/completions`)・Anthropic (`/v1/messages`)・`/metrics` |

### 0.2 統合済み機能（`IR-05` / DeepSeek-V4.1 / Qwen4 `.basalt` / `IMPROVEMENTS.md` Waves 1〜6）

| 機能 | 実装概要・主要箇所 |
| :--- | :--- |
| **確率的 DFly2 投機的デコード** | `temperature > 0` に対する Leviathan-Chen 厳密棄却サンプリング (`k_verify_spec_rows`, `dfly_head_two_steps_sampled`, `propose_dfly2_stochastic_with_mask`, `MAX_DRAFT_SUPP = 128`) |
| **Hy4-flash Vision (CPU ViT) + 3D M-RoPE** | CPU 常駐 SigLIP2 27 層 ViT＋`2×2` 空間マージャ (`crates/basalt/src/vision.rs`, GPU VRAM 消費 `0 B`)、RadixCache/SWA/Engram 互換の合成画像トークン ID、3D インターリーブ M-RoPE `[12, 10, 10]` (`k_rope_tail_mrope`)、OpenAI/Anthropic 画像入力 |

### 0.3 Wave 1 追加実装済み（未コミット高 ROI 最適化）

| ID | 領域 | 実装概要・主要シンボル |
| :--- | :--- | :--- |
| **P-5 (一部)** | **CPU MoE `gate+up` / `down` 融合 (`m >= 5`)** | `crates/kernels-c/kernels/quant_gemv.c` (`nvfp4_q8_dot_2r_mc`, `lk_nvfp4_gate_up_rows_q8`, `lk_nvfp4_down_rows_q8`) でトークン刻み `4`（L1D 32 KiB 収容）＋2 行同時計算へ変更し、活性 Q8 読み込み・SiLU 積を融合 |
| **P-6c** | **MLA `--kv auto` / `--kv f16` TC FlashMLA-Prefill** | `crates/backend-cuda/kernels/lk_cuda.cu` (`k_mla_attention_tc_mh16<false>` / `lk_mla_attention_f16`) と `backend-cuda/src/lib.rs` (`mla_block` の `can_direct_fp16`) により `--kv auto/f16` でも `lk_mla_absorb_q8_to_fp16` 直結 TC プレフィルを実行 |
| **P-9 (hc_pre)** | **Hy4 `hc_pre` 単一 CTA レジスタ常駐融合** | `k_hy4_hc_pre_fused_hc4_v4` (`n_tokens >= 32, hc == 4, n <= 3072`)＋`hy4_hc_pre_norm` の不要スクラッチ確保スキップにより中間 `partials` 往復と 84 回の余分なカーネル起動を削減 |
| **P-4 (一部)** | **Engram H2D 非同期転送拡張・並列収集** | `UPLOAD_ASYNC_MAX = 1 MiB` / `UPLOAD_ASYNC_DIRECT_MAX = 2 MiB` / `upload_async_with` 直接ピン止め書込＋`E4M3` `rayon` 並列 gather (`n_ids >= 256`)＋`ENGRAM_SUB_CHUNK = 1024` (`crates/models/src/hy4.rs`) |
| **D-4b (一部) + P-7 (FA)** | **標準 `.self_attn` `KvStorage::F16` + Split-K デコード + GQA TC FlashAttention** | `lk_kv_write_f16`, `lk_attention_hd_f16` (Split-K / QSA 対応), および GQA グループ共有 Tensor Core プレフィル `k_flash_attn_prefill_tc<0\|1\|2>` (`lk_flash_attention_prefill`, F32/F16/StdInt8, `head_dim <= 256`, `n_tokens >= 16`) |
| **P-10 (LRU) + S-10a (プリセット)** | **画像埋め込み LRU キャッシュ & `bench` 3 プリセット** | `Hy4VisionEncoder` 32 エントリ LRU キャッシュ (`VisionCacheKey` / `rgb_fingerprint_128`, `LK_NO_VISION_CACHE=1`)、`crates/bench/src/main.rs` `--prompt-preset conversation\|prose\|structured` |

### 0.4 Wave 2 追加実装済み（高精度 INT8・`Q8_0` 最適化）

> 精度比較に基づき、`E4M3` FP8（仮数部 3 bit）より量子化誤差が小さい Grouped-64 対称 INT8 KV（`MlaInt8` / `StdInt8`）および `Q8_0` 経路を優先最適化。

| ID | 領域 | 実装概要・主要シンボル |
| :--- | :--- | :--- |
| **P-6b (一部)** | **FlashMLA-TC `ldmatrix`＋`Q` `__ldg`＋スケール事前枝刈り** | `k_mla_attention_tc_mh16` (`ldmatrix_m8n8_x2` / `ldmatrix_m8n8_x2_trans`, `fabsf(sc) <= 511.75f` 無クランプ展開) により `MlaInt8` (`6.574 ms/layer`)・`F16` (`6.508 ms/layer`) 双方の帯域効率を向上 |
| **D-4b (一部)** | **`StdInt8` GQA 共有 Split-K FlashDecoding** | `k_attention_hd_i8_gqa<2\|4\|8>`＋`splits = 32` (`n_kv <= 4, n_tokens <= 2`, `LK_NO_GQA_DECODE=1` で無効化可) により KV 読込・スケール展開を GQA グループ単位で 1 回化し 64k デコード 1.31x 高速化 |
| **P-9 (一部)** | **`Q8_0` 中・大バッチ最適化 (`CTA TC`＋`fp16_tc_multi` 融合)** | `k_gemm_q8_i8_cta_tc` (`BM=128, BN=64`, `m <= 512 && n >= 4096` で 1.42x)＋`lk_gemm_quant_fp16_tc_multi`（`Backend::linears` で `m > 256` の `x` `F32→FP16` 変換を 1 回に共有） |

### 0.5 Wave 3 追加実装済み（INT8 プレフィル・デコード高速化）

> RTX PRO 4000 Blackwell (`sm_120`, 56 SM) 上での実測・数値パリティ検証済み。

| ID | 領域 | 実装概要・主要シンボル | 実測効果 (`wave3_int8_ab_speed` 等) |
| :--- | :--- | :--- | :--- |
| **P-6b (直結)** | **`MlaInt8`/`F16` プレフィル `attn` FP16 直接ハンドオフ** | `g_mla_attn_fp16` (`k_mla_attention_tc_mh16` / `k_mla_splitk_reduce`)→`lk_mla_vproj_q8(nullptr)` (`k_quantize_q8_mla_strided_fp16` / `cublasGemmStridedBatchedEx` 直結、`LK_NO_MLA_FP16_ATTN=1` で切替可) | `MlaInt8 mla_block`: `T=512` `0.696→0.619 ms/L` (1.12x)、`T=2048` `7.144→6.624 ms/L` (-21.8 ms / 42L) |
| **P-7 (FA 強化)** | **`k_flash_attn_prefill_tc` `ldmatrix`＋行優先 `V`＋`StdInt8` 枝刈り** | `ldmatrix_m8n8_x4`/`x2`/`x2_trans`、共有メモリ行優先 `sm_kv[32][264]` 単一化（SMEM `37.9 KiB` 化＋`sm_kv.vt` 散在書込解消）、`float4` Q 読込、`fabsf(sc) <= 511.75f` 枝刈り＋`__ldg` | `StdInt8 T=2048`: `16:2 hd=256` `3.446 ms/L` (vs スカラ 2.11x)、`32:8 hd=128` `3.529 ms/L` (vs スカラ 5.19x)；波及で `F16` `4.051→3.603 ms/L` (1.12x) |
| **D-4b (強化)** | **`StdInt8` GQA デコード サブワープ Softmax 統合** | `k_attention_hd_i8_gqa<2\|4\|8>` 内で `__expf`・オンライン max/sum を `(GQA+3)/4` ワープの共有 `sm_p`/`sm_alpha`/`sm_m`/`sm_l` へ集約し、スレッドあたり SFU 命令・レジスタを大幅削減 (`__ldg` 併用) | `16:2 hd=256`: `8k` `0.155→0.080 ms/L` (Wave 2 比 1.94x)、`32k` `0.599→0.299 ms/L` (2.00x)、`64k` `1.297→0.695 ms/L` (1.87x; `LK_NO_GQA_DECODE=1` 比 2.50x) |
| **D-4c (一部)** | **`MlaInt8` デコード `cp.async` 2 段ダブルバッファ＋動的 Split-K** | `k_mla_attention_i8_mh8` / `_mq2` の 2 段 `cp.async.cg` ダブルバッファ化＋`mla_i8_accum_token` ワープ一様 `score > m_val` 分岐＋SM 数基準のバッチ非依存 `split_k` (`LK_MLA_LEGACY_SPLITK=1` で切替可) | `H=32 nt=1`: `seq=512` `0.035→0.025 ms/L` (1.40x)、`4k` `0.101→0.069 ms/L` (1.47x)、`16k` `0.363→0.234 ms/L` (1.55x)；`mq2 nt=4 seq=512` 1.24x（0-ulp 一致維持） |

### 0.6 Wave 4 追加実装済み（NVFP4 MoE・QSA TC・F16/MLA デコード横展開）

> RTX PRO 4000 Blackwell (`sm_120`, 56 SM) 上での実測・CPU 対比数値パリティ (`qwen4_qsa_tc_indexer_matches_cpu` `< 5e-4`, `nvfp4_tc_batched_bm64_matches_cpu`, `std_kv_f16_gqa_decode_all_ratios_match_cpu`) 検証済み。

| ID | 領域 | 実装概要・主要シンボル | 実測効果 (`wave4_ab_speed` / 切替環境変数比較) |
| :--- | :--- | :--- | :--- |
| **P-2 (一部)** | **Direct NVFP4 TC `ldmatrix`＋`BM=64`** | `k_moe_nvfp4_tc_{gate_up,down}<BM>` の A/B 読込を `ldmatrix_m8n8_x4`/`x2` 化＋`run_batched_dev_tc_experts_on` で `exp_len > 32` 時に `BM=64` タイル切替 (`LK_NO_MOE_BM64=1` で `BM=32` 比較可) | `T=2048 (64exp×256tok)`: `BM=32` `33.018`→`BM=64` **`25.325 ms/L` (1.30x)**（注: 同 `m_e=256` 条件の `cuBLAS-FP16` (`LK_NO_DIRECT_NVFP4_TC=1`) は `10.894 ms/L` であり、本格逆転には `OMMA.SF` / `cp.async` が別途有効） |
| **P-7 (QSA)** | **Qwen4 QSA スパースインデクサー TC Q16 化＋Hy4 `ldmatrix`** | `k_qsa_score_paged_tc_q16` (`idx_dim == 128, idx_heads <= 4, q_chunk >= 8`, 4-byte `__ldg`＋`ldmatrix`＋`mma.sync.m16n8k16`, `LK_NO_MLA_TC=1` で切替可)＋`k_hy4_idx_paged_score_tc_q16` `ldmatrix` 化 | QSA プレフィル全体 (`T=512` `1.433→1.097..1.197 ms/L` **1.20–1.31x**, `T=2048` `5.808→4.167..4.295 ms/L` **1.35–1.39x**) |
| **D-4b (F16)** | **`StdF16` GQA 共有 Split-K＋共有 `std_gqa_subwarp_softmax_accum`** | `k_attention_hd_f16_gqa<2\|4\|8>` (`splits = 32`, `std_split_attention` で `StdInt8` / `F16` 共通有効化, `LK_NO_GQA_DECODE=1` で切替可) | `16:2 hd=256`: `8k` `0.283→0.081 ms/L` (**3.49x**)、`32k` `1.244→0.370 ms/L` (**3.36x**)、`64k` `2.342→0.718 ms/L` (**3.26x**)；`StdInt8` 回帰ゼロ |
| **D-4c (F16)** | **`MlaF16` デコード `cp.async` 2 段＋動的 Split-K** | `mla_f16_prefetch_stage` (`cp.async.cg` 2 段ダブルバッファリング)＋`k_mla_attention_f16_mh16` ワープ一様 `score > m_val` 分岐＋`lk_mla_attention_f16` 動的 Split-K (`LK_MLA_LEGACY_SPLITK=1` で切替可) | `H=32 nt=1`: `seq=512` `0.028→0.018 ms/L` (**1.56x**)、`4k` `0.096→0.054 ms/L` (**1.78x**)、`16k` `0.345→0.199 ms/L` (**1.73x**) |

### 0.7 Wave 5 追加実装済み（Hy4 プレフィル 1,000+ tok/s 化・Engram 先読み・PCIe FP16 圧縮・NVFP4 TC・FA TC `cp.async`）

> RTX PRO 4000 Blackwell (`sm_120`, 56 SM) ×2 + Dual Xeon 環境で全数値パリティ (`engram_lookahead_prefetch_matches_sync` 0-ulp、`nvfp4_tc_fp16_input_matches_f32` `< 1e-2`、`cpu_pool_fp16_io_matches_f32` `< 2e-2`、`peer_moe_tc_prefill_fp16_io_matches_fp32` `< 2e-2`、`flash_attention_prefill_tc_and_f16_kv_match_cpu`、`std_kv_i8_matches_cpu`) および実モデル `Hy4-flash-NVFP4.basalt` (`--kv int8`, `--route-tail-skip 8`) 定常計測で検証済み。

| ID | 領域 | 実装概要・主要シンボル | 実測効果 (`wave3`/`wave4_ab_speed`・実モデル `Hy4-flash` 比較) |
| :--- | :--- | :--- | :--- |
| **P-4** | **Engram 層間 Lookahead スレッド先読み + 生 `E4M3` H2D** | `ComputeBackend::{prefetch_e4m3_embeddings, take_prefetched_e4m3_slice, cancel_prefetched_e4m3}`、`hy4.rs` で層 0 前から全 Engram スライス先読み起動＋`EngramPrefetchGuard`、`CudaBackend::EngramPrefetcher` で並列 host gather → 生 `E4M3` DMA → GPU 展開 (`LK_NO_ENGRAM_PREFETCH=1` で切替可) | **P-1** 併用 A/B (`--pin-experts`, vs `LK_NO_ENGRAM_PREFETCH=1 LK_NO_PCIE_FP16=1`): `5k` `896.0→990.4 tok/s` (**+10.5%**)、`11k` `967.4→1,046.4 tok/s` (**+8.2%**) |
| **P-2 (強化)** | **Direct NVFP4 TC 32-bit 合体ロード・レジスタ先読み・FP16 `x`・`red_add_f32`** | `decode_nvfp4_u32_to_h2`、`k_moe_nvfp4_tc_{gate_up,down}<BM>` の 1 ブロック先行レジスタパイプライニング＋`lk_moe_nvfp4_tc_prefill_f16`＋`red.relaxed.gpu.global.add.f32` (`ptxas`: `0 stack / 0 spill`, 124/128 regs) | `wave4_ab_speed` `Direct-NVFP4-TC(BM=64+ldmatrix)` `T=2048`: `25.325→18.343 ms/L` (**1.38x**) |
| **P-1a / P-1b / P-1d** | **`m > 64` PCIe FP16 圧縮・CPU `cpu_h2d_pinned` 直書込・ペア数考慮 TC 較正** | `lk_nvfp4_quant_act_f16` (`AVX2+F16C`)＋`lk_f32_to_f16_row`＋`NumaExpertPool::dispatch_flat_f16_io`（24 MiB `memcpy` 解消）＋`lk_peer_moe_{tc_prefill_prep_f16,tc_prefill_exec_f16,launch_prepared_f16,join_f16}` (`LK_NO_PCIE_FP16=1` で切替可)＋`DecodeSplitTracker` ペア数 (`res_tc_us_per_pair`) 較正 | `Hy4-flash` 定常 (`--kv int8`, `--pin-experts`): `1k` `634.0`, `5k` `990.4`, `11k` **`1,046.4 tok/s`** (`decode-64`: `65.1 tok/s`)；**unpinned** 既定構成: `1k` `633.2`, `5k` `990.6`, `11k` **`1,045.0 tok/s`** (`decode-64`: **`79.4 tok/s`**, Wave 4 `354.7/538.3/566.6 tok/s` 比 **最大 +84%**) |
| **P-7 (FA 強化)** | **`k_flash_attn_prefill_tc` `cp.async.cg` 2 段ダブルバッファ＋`o_reg` 完全レジスタ化** | `F16` (`MAX_DT <= 8`) 2 段 `sm_kv[2]`＋`StdInt8` `alignas(16) sm_raw_q[32][MAX_DT*16]` 先行非同期 DMA＋`o_reg` `#pragma unroll` (`ptxas`: `<2,16>/<2,8>/<1,8>` すべて `0 stack / 0 spill`, `<1,8>` `124 regs`) | `wave3_int8_ab_speed StdInt8 T=2048`: `16:2 hd=256` `3.516→1.637 ms/L` (**2.15x**)、`32:8 hd=128` `3.599→1.819 ms/L` (**1.98x**) |

### 0.8 Wave 6 追加実装済み（ネイティブ FP8 `E4M3` KV `--kv fp8`・NVFP4/cuBLAS 自動クロスオーバー・DFly2 `mh16` バグ修正）

> RTX PRO 4000 Blackwell (`sm_120`) ×2 + Dual Xeon 環境でビット一致・数値パリティ（`fp8_e4m3_roundtrip_matches_cpu_exact` 0-bit diff、`mla_fp8_and_dfly_fp8_match_cpu` `< 5e-3`、`std_kv_fp8_prefill_and_gqa_decode_match_cpu` `< 5e-3`、`nvfp4_tc_hybrid_crossover_matches_cpu` `< 5e-2`）および `wave6_fp8_and_moe_ab_speed` 実測で検証済み。

| ID | 領域 | 実装概要・主要シンボル | 実測効果 (`wave6_fp8_and_moe_ab_speed`) |
| :--- | :--- | :--- | :--- |
| **D-4a / P-6c / P-7** | **ネイティブ FP8 (`E4M3`) KV キャッシュ (`--kv fp8` / `LK_KV_DTYPE=fp8`)** | `KvDtype::Fp8`、CPU 参照 `f32_to_e4m3_sat`/`e4m3_to_f32`、CUDA `KvStorage::MlaFp8` (640 B/row) & `StdFp8` (16B 整列 E4M3)、`lk_kv_write_single_fp8_mla` / `lk_mla_attention_fp8` (TC FlashMLA `<2>`・2 段 `cp.async.cg` デコード/mq2・DFly2 `kc_mode=3`)、`lk_kv_write_fp8` / `lk_attention_hd_fp8` (GQA 共有 Split-K)・`k_flash_attn_prefill_tc<3>` (`cp.async.cg` prefill) | `MlaFp8` (`seq=32k, H=32`): decode `0.455→0.372 ms/L` (**1.22x vs Int8** / vs `F16` `0.391 ms/L`)、prefill `T=2048` `185.621→178.976 ms/L` (**-3.6%**); `StdFp8` (`seq=32k, 16:2 hd=256`): decode **`0.308 ms/L`** (`F16` `0.370 ms/L` 比 **1.20x**, `StdInt8` 同等＋グループスケール不要) |
| **P-2 (ハイブリッド)** | **Direct-NVFP4-TC × `cuBLAS-FP16` 自動クロスオーバー + `k_dfly_mla_attention_mh16` 修正** | `LK_MOE_CUBLAS_MIN_ME` (既定 `96`, `0` で Direct-only) による重量エキスパート (`exp_len >= 96`) の自動 `cuBLAS-FP16` 切替 (`k_gather_fp16_rows` で FP16 直接入力対応・GPU0/GPU1 両対応＋遅延 `cublas` 確保)、および `k_dfly_mla_attention_mh16` の `width=1` 負スクラッチタグスキップ不具合 (`s_slots[j] < 0` → `== (-0x7fffffff - 1)`) を修正 | `NVFP4 resident MoE prefill` (`T=2048, 3072×1536`): uniform `m_e=256` `17.960→10.641 ms/L` (**1.69x**, `-40.8%`)、skewed `m_e=16..512` `17.788→10.274 ms/L` (**1.73x**, `-42.2%`) |

### 0.9 Wave 7 追加実装済み（Hy4-flash & DeepSeek-V4.1 全最適化 Wave 1〜6 完了）

> RTX PRO 4000 Blackwell (`sm_120a`) ×2 + Dual Xeon 環境で全 CI (`scripts/ci.sh`・`verify sched --tolerance 0` 0.000e0・`verify cross` 全 5 合成モデル `mm=0`・`deepseek41_oracle` 6/6・`hy4_oracle` 1/1・`speculative` 8/8・`backend-cuda` 85/85) および `wave7_hy4_and_dsv41_ab_speed` 実測で検証済み。

| ID | 領域 | 実装概要・主要シンボル | 実測効果 (`wave7_hy4_and_dsv41_ab_speed` / 数値パリティ) |
| :--- | :--- | :--- | :--- |
| **D-1 / P-2 / P-3** | **Blackwell ネイティブ FP4 TC (`OMMA.SF`)・`BM=16`・ゼロ同期任意 `m` GPU MoE** | `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale` (`LK_NO_NATIVE_FP4_TC`, `LK_NVFP4_W4A4`, `LK_NVFP4_OMMA_PASSES`)、`BM=16` タイル切替 (`m_e <= 16`)、`lk_gpu_local_moe_nvfp4_tc` (任意 `m` ゼロ同期デバイス完結 MoE) | `16×1536×3072` W4A4 `0.021–0.022 ms` (**1.03x–1.07x vs cuBLAS-FP16**・ゼロ展開スクラッチ); `native_fp4_omma_sf` / `gpu_local_moe_nvfp4_tc` 全通過 |
| **P-6a / P-6b** | **Unabsorbed MLA FlashAttention-TC + FlashMLA `cp.async`** | `k_mla_unabsorbed_prefill_tc` (`D_qk=192, D_v=128`, `LK_NO_UNABSORBED_MLA=1` で切替可) + `k_mla_attention_tc_mh16` `cp.async.cg` 先行 DMA 化 | `unabsorbed_mla_matches_cpu` (`F16`/`Int8`/`Fp8`) 全通過 |
| **P-5 / P-1b / P-1c / P-1e / D-2 / D-3b / D-5 / S-1 / S-4** | **Hy4 パイプライン・グラフ・スケジューリング・I/O 刷新** | L1 タイル化 AVX2 `NVFP4 down` (`P-5`)、4-way ホスト MoE マイクロバッチ (`P-1c`, `LK_NO_MOE_MICROBATCH`)、GPU0 遅延共有エキスパート (`P-1b`)、GPU PCIe NUMA ステージング (`P-1e`, `LK_GPU_NUMA_NODE`)、Trunk/DFly2 CUDA Graph 拡張 (`D-2`, `LK_DFLY_GRAPH_MAX_ENTRIES`)、シーケンス別適応 `k_b` EMA (`D-3b`)、非同期 placeholder 先読みオーバーラップ (`S-1`, `LK_NO_ASYNC_OVERLAP`)、バックグラウンド pin (`D-5a`, `--bg-pin-experts`)、`miss_ema` 昇格 (`D-5b`)、`--ple-io direct` (`S-4`, `LK_PLE_IO`) | `lookahead_overlap_matches_sync_step_bit_identical` (`0.000e0`)、`verify sched --tolerance 0` (`0.000e0`)、`ple_io_direct_matches_mmap`、`nvfp4_down_rows_q8_tiled_matches_scalar` 全通過 |
| **DS-1 / DS-6** | **DeepSeek-V4.1 16-Head 共有 KV Split-K + TC FlashAttention + TC Sparse Indexer** | `k_dsv41_attention_mqa_splitkv` (512T 16-head 共有 KV 動的 Split-K)、`k_dsv41_attention_tc` (`mma.sync.m16n8k16`, 37.7 KiB SMEM 再利用)、`k_dsv41_indexer_scores_tc<128,4>/<256,1>` | MQA Prefill (`T=128, seq=4096`): `F16` `30.241→2.275 ms/L` (**13.29x**), `Fp4` `33.238→3.842 ms/L` (**8.65x**); TC Indexer (`T=64, vis=2048`): `F16` `0.919→0.177 ms/L` (**5.19x**), `Fp4` `0.876→0.190 ms/L` (**4.61x**) |
| **DS-2 / DS-3 / DS-4 / DS-5** | **DeepSeek-V4.1 MoE・STQ・Engram・mHC/射影融合** | `dsv41_held_cache`＋mapped doorbell＋`--route-tail-skip R`＋`lk_dsv41_hc_post_dual` (`DS-2`)；STQ ゼロコピー pin DMA (`is_host==2`)＋`k_stq_{hadamard_pre,pair1_gemv}_dual`＋永続 `StqCpuScratch`＋並列 AVX2 `MXFP4` CPU ミス (`DS-3`)；ゼロ割当 Engram 履歴＋生 `MXFP8`/`IQ4_NL` H2D GPU 展開 (`0e0`)＋単一パス `lk_dsv41_engram_apply` (`DS-4`)；`lk_dsv41_hc_collapse_rmsnorm`＋ゼロ転置 `lk_dsv41_attn_output_a_strided`＋`MXFP4` `linears` 融合 (`DS-5`) | `dsv41_engram_apply` `0.117→0.013 ms` (**8.83x**); 生 `MXFP8`/`IQ4_NL` 展開 `0e0`; `deepseek41_oracle` 6/6 (`mm=0`, `sched 0.000e0`) |
| **DS-7 / HY-1 / HY-2 / HY-3** | **DSpark・`Q5_K`/`Q6_K`/`IQ*` GEMV・Hy4/DFly2 追加融合** | `acc[8]` `Q5_K`/`Q6_K`/`IQ*` GEMV、協調ワープ FP16 逆量子化、AVX2 `lk_gemv_{q5_k,q6_k}`、GPU 2-bit `Q8Screen2` (`Q6_K`/`MXFP4`)＋`DeepSeek41ForCausalLM::forward_export_greedy`、`cached_token_embedding`、4-head 共有 KV `k_dspark_block_attention_4h`、1-sync `dspark_chain_head`＋`propose_dspark_stochastic` (`DS-7`)；Hy4 4-way/2-way `linears`＋`hy4_indexer_update_pools_split` (`HY-1`)、単一パス `lk_hy4_engram_kv_apply` (`HY-2`)、`dfly_head_n_steps` (`HY-3`, `LK_DFLY_HEAD_STEPS`) | `Q8Screen2` (`V=128k, K=2048`): `MXFP4` **8.58x (`m=1`) / 16.96x (`m=4`)**、`Q6_K` **3.39x (`m=1`) / 4.83x (`m=4`)**；`hy4_engram_kv_apply` `0.084→0.017 ms` (**4.96x**); `wave5_dspark_quant_and_hy4_fusions_match_cpu` 全通過 |

---

## 1. 未実装・未最適化項目：デコード (Decode)

### D-1. Blackwell 第 5 世代ネイティブ FP4 Tensor Core (`OMMA.SF`) デコード・少数トークン検証 (`m = 1..32`)
* **現状の実装箇所と制約**:
  * VRAM 常駐 NVFP4 MoE の少数トークン実行 (`lk_gpu_local_moe_nvfp4` / `k_moe_gate_up_h2` / `k_moe_down_fused_h2`, `crates/backend-cuda/kernels/lk_cuda.cu:3076, 3169, 9755`) は、E2M1 4-bit 重みを `__half2` にソフトウェア展開し SIMT FMA で内積を取っている。
  * Blackwell (`sm_120a`) ハードウェアが持つネイティブ FP4 Tensor Core 命令（`mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale`、16 要素ブロックの `UE4M3` スケールを命令内で自動適用）を使っていない。
* **未実装・改善内容**:
  * `m = 1..32`（単体デコードおよび投機検証バッチ `m = 5..8`、複数ストリーム検証 `B * (1 + k)`）向けに、活性をオンザフライ NVFP4/FP16 量子化またはレジスタパッキングして `OMMA.SF` で処理するグループ化カーネルの実装。
* **期待効果 / 対象環境**:
  * 96 GB 単一 GPU や VRAM 展開された NVFP4 エキスパートのバッチ検証ステップ (`m = 4..32`) において、展開命令オーバーヘッドとレジスタ圧力を削減し計算密度を向上させる。

### D-2. CUDA Graph カバレッジの拡張 (Hy4 Full-VRAM Trunk / DFly2 既定化 / `B > 1` 並列バッチ)
* **現状の実装箇所と制約**:
  * `HighThroughputEngine` (`crates/engines/src/high_throughput.rs:1347-1355, 1488-1492`) で Trunk 側の CUDA Graph (`graph_tag`) が有効になるのは、`single_decode && self.mtp_active()`（Qwen4 `blk.40` MTP）または非投機 `B == 1 && input_ids.len() == 1` のみ。
  * 96 GB Full-VRAM (`can_gpu_moe`) かつ Hy4-flash + DFly2 投機 (`spec_drafts` あり) を実行する場合、`graph_tag = None` となり Trunk 全体が Eager 起動になっている。
  * DFly2 の区分 CUDA Graph (`LK_DFLY_GRAPH=1`, `crates/models/src/dfly2.rs:233, 268`) は既定 `false`（opt-in）で、キャッシュ上限も 1 エントリのみ。
  * `B > 1`（複数リクエスト並列デコード・並列投機検証）のステップもすべて Eager 実行となっている。
* **未実装・改善内容**:
  * Full-VRAM 常駐時の Hy4 Trunk (`m = 1..8`) に対するゼロ同期パディング済み CUDA Graph 捕捉・再生の解禁（グラフ捕捉前に `flush_pending_cpu_moe()` 不変条件を維持する判定付き）。
  * バッチサイズ別バケット (`B ∈ {1, 2, 4, 8, 16}` またはパディング済み検証トークン数) の CUDA Graph キャッシュ（`B > 1` 対応）。
  * DFly2 区分グラフの複数形状対応と既定有効化（ページテーブル再帰や Prefill 共存時のメモリ予算を圧迫しないマルチエントリ管理）。
* **期待効果 / 対象環境**:
  * Launch-bound になりやすい小バッチ・投機デコード（特に Hy4 + DFly2 や高並列 Qwen4）でのホスト側カーネル発行レイテンシ削減。

### D-3. 投機的デコード (Speculative Decoding) の残課題

#### D-3a. Qwen4 In-File MTP (`blk.40`) の確率サンプリング (`temperature > 0`) 対応 & デバイス完結ドラフトループ
* **現状の実装箇所と制約**:
  * `draft_mtp_for_decode_step` (`crates/engines/src/high_throughput.rs:906-1017`) と `Qwen4ForCausalLM::mtp_sync_and_draft` (`crates/models/src/qwen4.rs:900`) は常に `argmax` による決定的ドラフトしか生成せず、`DraftSparseDist` を構築しない。
  * `temperature > 0` で検証側 (`verify_specs`) は確率分布を想定するのに対し、MTP ドラフトは `DraftSparseDist::deterministic(dtok)` 扱いとなり採択率が落ちる。また、複数ステップ (`max_k = 5`) のループが 1 トークン毎にホストへ argmax 結果を D2H 同期している。
* **未実装・改善内容**:
  * `dfly_head_two_steps_sampled` と同様に、`Q8Screen2`＋上位候補疎分布抽出 (`MAX_DRAFT_SUPP = 128`)＋デバイス完結連続ドラフトループを `blk.40` MTP にも実装し、確率サンプリング時の無損失 Leviathan-Chen 検証採択率を最大化する。
* **期待効果 / 対象環境**: Qwen4-35B-A3B の `temperature > 0` 利用時における実質トークンスループット向上。

#### D-3b. 並列ストリーム (`B > 1`) 向けストリーム別適応 `DraftPolicy`
* **現状の実装箇所と制約**:
  * `DraftPolicy` の動的信頼度早期打ち切りおよび Suffix 探索長制限 (`crates/engines/src/high_throughput.rs:613, 737, 868`) は、`total_bsz == 1 && bsz == 1` の単一シーケンス時のみ有効化されている。
  * `B = 2..8` の並列バッチ時は固定閾値・一律 `max_k` にフォールバックするため、採択率が低いリクエストが混ざると全ストリームの検証コストを押し上げる。
* **未実装・改善内容**:
  * バッチ内の各リクエスト単位で独立した統計 EMA とトークン数配分を持ち、バッチ検証負荷 (`total_verify_tokens`) を制約しつつ高い平均採択長を得る並列 `DraftPolicy`。
* **期待効果 / 対象環境**: 2〜8 同時リクエスト時の実効 ITL 安定化。

#### D-3c. ツリー型投機的デコード (Tree Attention / DDTree 型多分岐検証)
* **現状の実装箇所と制約**:
  * `ScheduledSequence::spec_drafts` (`crates/scheduler/src/lib.rs:71`) は線形チェーン `1 + k` トークンを前提としており、Attention カーネルの因果マスクも線形位置 `start_pos + j` のみを仮定している。
* **未実装・改善内容**:
  * DFly2 / MTP / 外部ドラフターの top-2〜top-4 候補を木構造（ビットマスク因果表）として Target モデルの 1 回 Forward で一括検証する Tree Verification と木走査 Leviathan-Chen 棄却サンプリング。
* **期待効果 / 対象環境**: 高信頼度でない箇所（創作・分岐が多い文脈）でのステップあたり期待受理トークン数 (`τ`) の底上げ。

#### D-3d. 外部ドラフター直接ロード (RadixArk `DFlash2` Safetensors / 汎用 Standalone Draft Model の Engine B 統合)
* **現状の実装箇所と制約**:
  * 現行サポートは `.basalt` 内蔵 `dfly.*` と GGUF 内蔵 `blk.40` MTP＋`SuffixDrafter` のみ (`AGENTS.md` §11 #3, `docs/hy4-flash.md` §7)。
  * 外部の軽量ドラフトチェックポイント（例: `RadixArk/hy4-flash-DFlash2` Safetensors や任意の小型 Llama/Qwen GGUF）を別モデルとしてロードし、Target モデルと連携させる仕組みが未実装。
* **未実装・改善内容**:
  * 外部ドラフト重みローダ、ドラフト専用の独立 KV キャッシュ・語彙写像（必要時）管理、`HighThroughputEngine` の汎用 `ExternalDrafter` 抽象化。
* **期待効果 / 対象環境**: 内蔵ドラフターを持たないモデルや外部 DFlash2 チェックポイントの単体/並列高速化。

#### D-3e. `LowLatencyEngine` (Engine A) の機能キャッチアップ
* **現状の実装箇所と制約**:
  * `crates/engines/src/low_latency.rs:78-82, 187-195, 254-258` は Greedy 専用の 3-gram prompt-lookup (`spec_ngram`) のみ対応し、しかもリカレントモデルや SWA 層を含むモデルでは自動無効化される。SWA モデルでは `RadixCache` も全面スキップされ、DFly2/MTP・SWA テールスナップショット・Vision (`vision_embeds`, `mrope_positions`) が接続されていない。
* **未実装・改善内容**:
  * Engine A（組み込み単体同期 API 用途）への SWA テールスナップショット、`SupportsMTP` / DFly2 呼び出し、Vision 入力経路の統合（または Engine B 単一経路への統合方針の整理）。

### D-4. KV キャッシュ量子化・Attention デコードカーネルの未実装領域

#### D-4a. 4-bit 圧縮 KV (`--kv fp4`) および汎用 4-bit (`NVFP4` / `Q4_0`) KV キャッシュ
* **現状の実装箇所と制約**:
  * **実装済み**: `--kv fp8` / `LK_KV_DTYPE=fp8` (`MlaFp8` / `StdFp8`) に加え、DeepSeek-V4.1 向けのネイティブ `--kv fp4` (MXFP8 ウィンドウ + NVFP4 圧縮 KV + MXFP4 インデクサ) が `crates/engine-core/src/config.rs` 等に実装済み。
  * **未実装の残り**: 汎用 GQA / Hy4 モデルの超長文 (262k+) 向け 4-bit グループ量子化 KV（`NVFP4` / `Q4_0` KV）オプション。
* **未実装・改善内容**:
  * さらなる VRAM 節約が必要な構成向けの 4-bit グループ量子化 KV（`NVFP4` / `Q4_0` KV）オプション。
* **期待効果 / 対象環境**: 超長文 (262k+) 構成での KV メモリ半減・同時並列バッチ数上限拡大。

#### D-4b. 標準 GQA/MHA (`Qwen4` / `Llama` / `Qwen3` / `Mixtral`) の残課題 (`F32`/`F16` デコード GQA 共有・既定 `--kv auto` 切替)
* **現状の実装箇所と制約**:
  * **Wave 1〜4 実装済み**: `.self_attn` 向けの `KvStorage::F16` (`--kv f16`, `lk_kv_write_f16`, Split-K 対応 `lk_attention_hd_f16`) に加え、`StdInt8` / `StdF16` 両方に対する GQA 共有 Split-K＋共有 `std_gqa_subwarp_softmax_accum<GQA>` デコード (`k_attention_hd_{i8,f16}_gqa<2|4|8>`, `splits = 32`, `LK_NO_GQA_DECODE=1` で切替可、`StdInt8` 8k〜64k で `0.081〜0.691 ms/L`、`StdF16` 8k〜64k で `0.081〜0.718 ms/L`, `3.26x–3.49x`) を実装済み。
  * ただし `--kv auto` の既定値では互換精度優先で引き続き `KvStorage::F32` を選択し、`F32` 側デコードカーネル (`lk_attention_hd`) および `T >= 2` 投機検証バッチ向け Tensor Core 化がまだ残っている。
* **未実装・改善内容**:
  * `F32` デコード側への GQA 共有・Split-K FlashDecoding 展開（または `T >= 2` 投機検証バッチでの Tensor Core 化）。
* **期待効果 / 対象環境**: Qwen4 や汎用 Llama/Qwen3 モデルの `F16` / `F32` KV 時における長文デコード ITL 短縮。

#### D-4c. MLA デコードのさらなる高速化 (`__dp4a` / Q8 クエリ内積 & FP16 出力直結)
* **現状の実装箇所と制約**:
  * **Wave 3〜4 実装済み**: `k_mla_attention_i8_mh8` / `_mq2` および `MlaF16` 向け `k_mla_attention_f16_mh16` の双方に 2 段 `cp.async.cg` ダブルバッファリング・ワープ一様 `score > m_val` 分岐・SM 数連動動的 Split-K (`LK_MLA_LEGACY_SPLITK=1` で無効化可；`MlaF16` `seq=512..16k` で `0.018..0.199 ms/L`, `1.56x–1.78x`) を導入済み。また `n_tokens >= 9` の FlashMLA-TC では FP16 出力直結 (`g_mla_attn_fp16` -> `lk_mla_vproj_q8`) を実装済み。
  * 残る点として、`n_tokens <= 8` の `k_mla_attention_i8_mh8` は依然として `int8->float` 展開と FP32 内積を行っており、クエリ `Q` 側をオンザフライ Q8 量子化して `__dp4a` でスコア計算する手法、および `n_tokens <= 8` の `vproj` / `k_mla_splitk_reduce` への FP16 直接出力直結は未着手。
* **未実装・改善内容**:
  * `n_tokens <= 8` (`mh8` / `mq2`) 向け `k_mla_splitk_reduce` + `k_mla_vproj_q8_r2` FP16 直結、およびスコア段階の `__dp4a` 化（精度影響評価付き）。

### D-5. ハイブリッド MoE デコード & サンプラ拡張

#### D-5a. バックグラウンド段階的 Expert Pinning
* **現状の実装箇所と制約**:
  * `--pin-experts` は起動時に ~135 GiB のエキスパート記憶域を同期で `cudaHostRegister` するため約 30 秒起動がブロックし、既定 `false` となっている (`AGENTS.md` §4.6)。未 pin 時はデコード/プレフィルの H2D DMA がステージングバッファ経由になり帯域・レイテンシが劣化する。
* **未実装・改善内容**:
  * サーバー起動をブロックせず、推論受け付けと並行してバックグラウンドスレッドでホット層・高頻度エキスパートから小チャンク単位（数百 MiB ずつ）で段階的にページ固定するバックグラウンド Pinner と、`DecodeSplitTracker` への動的完了通知。
* **期待効果 / 対象環境**: 起動 0 秒待ちのまま数十秒後には `--pin-experts` 相当の最高 H2D 帯域へ到達可能。

#### D-5b. 実行時ワークロード適応型の動的 VRAM Expert Tier 昇格・降格
* **現状の実装箇所と制約**:
  * GPU0 / GPU1 に常駐させるエキスパートの初期配置は事前プロファイル (`hy4flash-42x512.prof`) および起動時 100% ウォームアップに固定されている。
  * 対話中にドメイン（自然言語→コード→SQL 等）が変化してルーティング分布が偏っても、実行時に VRAM スロットを非同期に入れ替える機構が無い。
* **未実装・改善内容**:
  * スライディングウィンドウ／EMA で各エキスパートのミス回数を軽量追跡し、アイドル時間やコピーストリームの空き枠でコールド VRAM エキスパートをホットホストエキスパートと入れ替えるバックグラウンド昇格ループ。

#### D-5c. サンプラのペナルティ・フィルタ拡張 (`repetition_penalty`, `frequency_penalty`, `presence_penalty`, `min_p`, `logit_bias`)
* **現状の実装箇所と制約**:
  * `SamplingParams` (`crates/engine-core/src/config.rs:771-787`) は `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `ignore_eos` のみ保持している。
* **未実装・改善内容**:
  * `min_p`、`repetition_penalty`、`frequency_penalty`、`presence_penalty`、`logit_bias` を `SamplingParams`・HTTP API・CPU 参照実装 (`backend-cpu::sampling`)・GPU サンプラ (`k_sample_rows` / `k_verify_spec_rows`) のすべてに同一適用順序・同一タイブレーク（`AGENTS.md` §5 不変条件）で実装する。

---

## 2. 未実装・未最適化項目：プレフィル (Prefill)

> [!TIP]
> Hy4-flash (`2×24 GB + Dual Xeon`) の長文プレフィル内訳では、**MoE 実行（PCIe 往復・ホスト同期・1 エキスパートずつの起動・FP16 展開 MMA）**、**Engram 同期転送**、**Attention (`Unabsorbed` 未切替 / `cp.async` 無し)** が支配的要因となっている。

### P-1. Hy4-flash ハイブリッド MoE (`2×24 GB + Dual Xeon`) プレフィル I/O 圧縮・非同期パイプライン

#### P-1a. PCIe 往復テンソル (`x`, `d1_out`, `cpu_out`) の `FP16` / `Q8_0` 事前圧縮
* **現状の実装箇所と制約**:
  * **Wave 5 実装済み (`FP16`)**: `m > 64` プレフィルにおいて、`x` (`GPU0 → CPU/GPU1`) および部分出力 `d1_out` / `cpu_out` (`GPU1/CPU → GPU0`) を **FP16 (2 B/要素)** へ圧縮転送し、ホスト側では `AVX2+F16C` (`lk_nvfp4_quant_act_f16` / `lk_f32_to_f16_row` + `dispatch_flat_f16_io`) で直接ピン止め `cpu_h2d_pinned` へ書き出す経路を実装済み (`LK_NO_PCIE_FP16=1` で比較切替可)。
  * 残る余地として、`Q8_0` (1.0625 B/要素) へのさらなる `x` 事前量子化のみ未実装。

#### P-1b. `m > 64` での `cpu_h2d_pinned` 直書込＋層 `L` ⇄ `L+1` 非同期オーバーラップ
* **現状の実装箇所と制約**:
  * **Wave 5 一部実装済み**: `m > 64` の `dispatch_flat_f16_io` が一時バッファを介さずピン止め `cpu_h2d_pinned` に直接 FP16 書込するようになり、24 MiB 単一スレッド `memcpy` を解消済み。
  * 残る点として、`m > 64` でもホストスピン待機 (`wait_done`) を外し GPU ドアベル経由で層 `L` ⇄ `L+1` の先頭カーネル投入まで重複させる完全非同期リング化は未着手。

#### P-1c. `run_tc_prefill_pipeline` の複数エキスパート・マイクロバッチ起動 (`2..4 experts/slot`)
* **現状の実装箇所と制約**:
  * `run_tc_prefill_pipeline` (`crates/backend-cuda/kernels/lk_cuda.cu:11635`) はホストから PCIe ストリーミングするエキスパートを **1 エキスパート単位** (`H2D → gate_up → down → cudaEventRecord/StreamWait`) で起動している。
  * 4k チャンクでは 1 層に数百個のエキスパートがアクティブになるため、1 層あたり約 700 回前後のカーネル・イベント起動とコピーストリーム同期待ちが発生し、スケジューリング隙間と細切れ DMA オーバーヘッドが大きい。
* **未実装・改善内容**:
  * スロット容量を活かして `2〜4` エキスパート分の NVFP4 ブロブを 1 回のまとまった H2D 転送（または連続コピーキュー）に束ね、`gate_up` と `down` もマイクロバッチ単位のグループド起動に切り替える。

#### P-1d. `DecodeSplitTracker` の GPU0/GPU1 ペア数考慮較正と `m = 17..64` 分散開放
* **現状の実装箇所と制約**:
  * **Wave 5 一部実装済み**: `DecodeSplitTracker::{choose_tc_prefill_split, observe_tc_host}` に `res_tc_us_per_pair` を導入し、常駐エキスパート数だけでなくペア数 (`tc_tokens.len()`, `ptc_tokens.len()`) を加味した GPU0/GPU1 負荷バランス較正を実装済み。
  * 残る点として、`host_pinned && m <= 64` 混合ステップで GPU1/PCIe を開く最適化や `--pin-experts` 時の実測 EMA 更新は未着手。

#### P-1e. PCIe ルートコンプレックス局所性 (Socket 1) を考慮した NUMA エキスパート配置
* **現状の実装箇所と制約**:
  * `stage_experts_in_ram` (`crates/basalt/src/load.rs`) は全エキスパートを NUMA Node 0 と Node 1 に均等ストライプ配置する。一方、開発実機では 2 枚の GPU (`0000:84`, `0000:88`) がともに Socket 1 側 PCIe ルートコンプレックスに接続されているため、GPU 側へストリームされるエキスパートの約半分が UPI/QPI ソケット間インターコネクトを経由している。
* **未実装・改善内容**:
  * PCIe トポロジ（`sysfs` `numa_node`）を参照し、ホストストリーミング頻度の高い中位エキスパート（GPU に載りきらず CPU よりも PCIe で引く候補）を GPU と同一 NUMA ソケットに優先配置、あるいは両ソケット CPU 計算担当分との帯域バランス最適化。

### P-2. Blackwell ネイティブ NVFP4 Tensor Core (`OMMA.SF`) & `k_moe_nvfp4_tc_*` 高度化
* **現状の実装箇所と制約**:
  * **Wave 4・5・6 実装済み (`cuBLAS` 混在で最大 1.73x 追加短縮)**: Wave 4 (`ldmatrix` + `BM=64`)・Wave 5 (`decode_nvfp4_u32_to_h2` + レジスタ先読み + FP16 `x` + `red_add_f32` → `18.343 ms/L`) に加え、Wave 6 で **`LK_MOE_CUBLAS_MIN_ME` (既定 `96`, `0` で無効)** による軽量/重量エキスパート自動ハイブリッド切替 (`k_gather_fp16_rows`＋GPU0/GPU1 両対応 `dev_direct` / `dev_cublas`) を実装し、`T=2048` での実測は uniform `m_e=256` で **`10.641 ms/L` (1.69x)**・skewed `m_e=16..512` で **`10.274 ms/L` (1.73x)** まで短縮済み。
  * 主な残ボトルネックは、`Direct-NVFP4-TC` 単体側で SMEM/レジスタ上 FP16 展開＋`mma.sync.m16n8k16` を行っている点：
    1. Blackwell ネイティブ `OMMA.SF` (`m16n8k64` `NVFP4`, UE4M3 スケール命令内適用) 未使用（理論 FLOPs 2 倍の余地）。
    2. `cp.async` 多段パイプライン（非同期グローバル→SMEM 転送重複）および段階還元化。
* **未実装・改善内容**:
  * `sm_120a` ネイティブ FP4 `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale` へのカーネル刷新。
  * `cp.async` 2〜3 段パイプラインと段階還元化（`cuBLAS-FP16` 自動クロスオーバー自体は実装済み）。
* **期待効果 / 対象環境**: 全 CUDA 環境（特に 96 GB 単一 GPU プレフィルの主要計算カーネル、および `2×24 GB` での GPU0/GPU1 常駐分エキスパート演算）で **MoE 演算 2 倍超の高速化余地**。

### P-3. 大容量単一 GPU (`96 GB` Full-VRAM) での `m > 32` ゼロ同期デバイス完結 MoE プレフィル
* **現状の実装箇所と制約**:
  * `hy4_ffn_fused` の `can_gpu_moe` (`crates/backend-cuda/src/lib.rs:11123`) と `lk_gpu_local_moe_nvfp4` (`lk_cuda.cu:9755, 9762`) は **`n_pairs = m * top_k <= 512` (`m <= 32`)** がハード上限となっている。また内部の `k_pack_local_moe_groups` (`lk_cuda.cu:9677, 9708`) も `if (threadIdx.x == 0)` の単一スレッドループ実装。
  * 結果として、全エキスパートが GPU VRAM 上にある 96 GB 環境であっても、**`m > 32` のすべてのプレフィルステップで毎層「D2H ルーティング転送 → `route_doorbell_wait` ホスト同期 → CPU バケット集計 → メタデータ H2D」が 41 層分走っている**。
* **未実装・改善内容**:
  * 全ワープ／ブロック並列の GPU ヒストグラム＋Scan（Prefix-Sum）＋`BM=32/64` タイルテーブル構築カーネル (`k_pack_tc_moe_tiles`)。
  * タイル数が動的でもホスト同期せず起動できる Device-side Persistent / Indirect Grouped `k_moe_nvfp4_tc_{gate_up,down}` ディスパッチ（最大タイル上限グリッドで空スロット即リターン、または CUDA Dynamic Parallelism / CUDA Graph 間接起動）。
* **期待効果 / 対象環境**: 96 GB クラス GPU における 41 層のホスト同期完全ゼロ化（CPU スレッド干渉の排除とカーネル連続投入による TTFT 大幅短縮）。

### P-4. Engram (`59 GiB`) 層間 Lookahead スレッド先読み & 生 `E4M3` H2D 転送
* **現状の実装箇所と制約**:
  * **Wave 1・5 実装済み**: Wave 1 の `UPLOAD_ASYNC_MAX = 1 MiB` (`UPLOAD_ASYNC_DIRECT_MAX = 2 MiB`)・`rayon` 並列 gather (`ENGRAM_SUB_CHUNK = 1024`) に加え、Wave 5 で `ComputeBackend::prefetch_e4m3_embeddings` / `hy4.rs` 層 0 前 Lookahead 先読み・バックグラウンド並列 gather・生 `E4M3` (`1 B/要素`, 転送量 1/4) H2D＋GPU 展開パイプラインを実装済み (`LK_NO_ENGRAM_PREFETCH=1` で切替可)。
  * 残る点として、`UPLOAD_ARENA` 以外の直接 copy stream リング化は未実装（現状でも定常 `Hy4-flash` 5k–11k で P-1 と合わせ +8.2%〜+10.5% 改善）。

### P-5. CPU エキスパートティア (`m >= 5`) の `down` トークン局所集約
* **現状の実装箇所と制約**:
  * **Wave 1 実装済み**: `lk_nvfp4_gate_up_rows_q8` および `lk_nvfp4_down_rows_q8` (`m >= 5`) の 2 行×4 トークン AVX2 マイクロカーネル (`nvfp4_q8_dot_2r_mc`) により、L1D キャッシュ内への収容と `gate+up` 活性読み込み融合は実装済み。
  * 残る点として、`lk_nvfp4_down_rows_q8` (`crates/kernels-c/kernels/quant_gemv.c`) の出力書き戻し先が `tok_idx[t] * hidden` の不連続スカラー RMW になっている。
* **未実装・改善内容**:
  * `down` の結果を一旦 `(m_e, hidden)` 連続一時バッファに書き、ソート済みトークン順で局所集約する手法への切替。
* **期待効果 / 対象環境**: `2×24 GB + Xeon CPU` 構成における CPU 側 MoE プレフィル（および中バッチ）スループットのさらなる向上。

### P-6. Hy4 MLA プレフィル: Unabsorbed (非吸収) FlashAttention 切替 & FlashMLA-TC パイプライン改良

#### P-6a. SWA 30 層 (`window = 512`) および短・中距離 (`L <= 2048`) の Unabsorbed FlashAttention (`D_qk = 192, D_v = 128`)
* **現状の実装箇所と制約**:
  * `Hy4ForCausalLM` はプレフィル時も全 42 層でデコード向けの Absorbed MLA (`D_qk = 576, D_v = 512`, `1,088 MAC/token-pair`) を強制している。
  * しかし KV キャッシュへは従来通り圧縮ベクトル `[kv_lora + rope = 576]` を書き込む一方、計算上だけ現在のチャンクの K/V に対して `kv_b_proj` を適用し標準ヘッド幅 (`D_qk = 192, D_v = 128`, `320 MAC/token-pair`) の Unabsorbed FlashAttention を回せば、スコア積・重み付け和の計算量および SMEM 足跡が大幅に減る（SWA 30 層は最大 `window = 512` しか参照しないため、コンテキストが 262k でも常に Unabsorbed が有利）。
* **未実装・改善内容**:
  * `kv_b_proj` を明示展開して Unabsorbed Q/K/V で FlashAttention-2/3 相当の因果＋SWA マスク付き Tensor Core Attention を実行し、同時に吸収後の出力射影ではなく `o_proj` 直結する選択的パス（SWA 層常時および Dense MLA 層の `L <= 2048` 等で動的切替）。
* **期待効果 / 対象環境**: Attention＋前後投影合算 FLOPs を約 1.9〜2.4 倍削減し、長文プレフィル全体のスループットを大きく押し上げる。

#### P-6b. `k_mla_attention_tc_mh16` の `cp.async` ダブルバッファ（FP16 出力直結は Wave 3 実装済み）
* **現状の実装箇所と制約**:
  * **Wave 2・3 実装済み**: `ldmatrix_m8n8_x2` / `ldmatrix_m8n8_x2_trans` 導入、K/Q `__ldg` キャッシュ、`IS_INT8` `fabsf(sc) <= 511.75f` 枝刈り、および出力 `attn` の FP16 バッファ (`g_mla_attn_fp16`) 直接出力＋後段 `lk_mla_vproj_q8(nullptr)` (`k_quantize_q8_mla_strided_fp16` / `cublasGemmStridedBatchedEx`) 直結を完了済み。
  * 残るロスは、SMEM 容量増 (`> 48 KiB` 動的 SMEM 要) を伴う `k_mla_attention_tc_mh16` の `cp.async` K/V ダブルバッファ重畳のみ。
* **未実装・改善内容**:
  * `cudaFuncAttributeMaxDynamicSharedMemorySize` を用いた `cp.async` 2 段ダブルバッファリング。

#### P-6c. `--kv fp8` 等その他の KV 型向け Tensor Core FlashMLA-Prefill（完了）
* **現状の実装箇所と制約**:
  * **Wave 1・6 実装済み（完了）**: Wave 1 の `KvStorage::F16` (`k_mla_attention_tc_mh16<1>`) に加え、Wave 6 で `KvStorage::MlaFp8` (`--kv fp8`, `k_mla_attention_tc_mh16<2>`)・DFly2 `kc_mode=3`・および `k_dfly_mla_attention_mh16` `width=1` スクラッチスロット修正を実装済み。

### P-7. 非 MLA プレフィル残課題 (`BQ=64` タイル拡大、`--kv fp8` は済み)
* **現状の実装箇所と制約**:
  * **Wave 1・3・4・5・6 実装済み**: `k_flash_attn_prefill_tc<0|1|2|3>` に対して、Wave 5 の `F16`/`StdInt8` `cp.async.cg` + `o_reg` 完全レジスタ化 (`0 stack / 0 spill`) に続き、Wave 6 で `StdFp8` (`KV_MODE=3`, `cp.async.cg` 経由 `e4m3x2_to_h2` 展開) を実装済み。
  * 残る点は大バッチ向け `BQ=64` タイル拡大の検討のみ。
* **未実装・改善内容**:
  * `k_flash_attn_prefill_tc` の大タイル `BQ=64` 検討。

### P-8. Qwen4 Gated DeltaNet (30/40 層) のチャンク並列 (WY 表現 Tensor Core) プレフィル
* **現状の実装箇所と制約**:
  * `k_gdn_rows` / `k_gdn_rows_batched` (`crates/backend-cuda/kernels/lk_cuda.cu:2229, 2248`) は、デコードだけでなく**長文プレフィル時も `for (int t = t0; t < t1; ++t)` の完全トークン逐次 FP32 Warp ループ**で線形アテンション状態 `S` を更新している。
  * Qwen4-35B-A3B の 40 層中 30 層 (75%) が DeltaNet であるため、プレフィル計算の大部分で Tensor Core が一切稼働していない。
* **未実装・改善内容**:
  * チャンクサイズ `C = 64` 程度の **チャンク並列 WY 表現 (Chunkwise Parallel GDN)** アルゴリズムへのプレフィル刷新：チャンク内因果相関と補正を BLAS3/Tensor Core 行列積 (`C × d_k × d_v`) で一括計算し、チャンク境界のみ順次伝搬させる（数値安定性とデコードとの bit 許容誤差検証を `verify cross` で担保）。
* **期待効果 / 対象環境**: Qwen4 プレフィル速度の抜本的改善。

### P-9. Dense `Q8_0` 超大バッチ (`m > 512`) の非同期 `cp.async` 直接 INT8 TC GEMM
* **現状の実装箇所と制約**:
  * **Wave 1・2 実装済み**: `lk_hy4_hc_pre_f32` 単一 CTA 化 (`k_hy4_hc_pre_fused_hc4_v4`)、`k_gemm_q8_i8_cta_tc` (`m <= 512 && n >= 4096`)、および `Backend::linears` 用の `lk_gemm_quant_fp16_tc_multi`（`m > 256` でも `F32→FP16` 入力変換を 1 回共有し cuBLAS FP16 TC へ渡す融合パス）を実装済み。
  * 残る点として、`m > 512`（1024〜4096 トークン）では cuBLAS FP16 TC + `g_tc_w_fp16` 逆量子化経路の方が 1 段同期 `k_gemm_q8_i8_cta_tc` より高速なため、これを上回るには `cp.async` 多段パイプライン付きの大バッチ直接 INT8 TC が必要。
* **未実装・改善内容**:
  * `m > 512` でも cuBLAS FP16 TC に勝る `cp.async` 2 段パイプライン＋DP4A/INT8 MMA 大バッチカーネル（または FP16 重み事前パックとのハイブリッド）。

### P-10. マルチモーダル Vision ViT プレフィルの GPU / Tensor Core オフロード & バッチ並列化
* **現状の実装箇所と制約**:
  * **Wave 1 実装済み**: `crates/basalt/src/vision.rs` に 32 エントリ LRU キャッシュ (`VisionCacheKey`＋128-bit `rgb_fingerprint_128`, `LK_NO_VISION_CACHE=1`) を追加し、同一画像の反復送信時の再エンコードを完全省略済み。
  * しかし新規・高解像度画像（最大数千パッチ）や 96 GB 単一 GPU のように VRAM 余剰がある構成では、CPU 単体エンコード時間や複数画像の逐次処理が TTFT の支配項になり得る。
* **未実装・改善内容**:
  * `--gpu-vision` / VRAM 空き容量自動判定による GPU 上の `cuBLAS`/`FP16` ViT＋2×2 `rmsnorm_mlp_adapter` 実行オプション（1 画像完了後またはアイドル時に一時ワークスペースを解放）。
  * 1 リクエスト内または同時到達バッチ内の複数画像のバッチ並列 ViT エンコード。

---

## 3. その他関連サブシステム（KV・スケジューラ・メモリ階層・分散・サービング・検証）

### S-1. Placeholder 先読み型 Async Overlap Scheduler (vLLM V1 `AsyncScheduler` 相当)
* **現状の実装箇所と制約**:
  * `AGENTS.md` §11 #2 の最重要アーキテクチャ課題。現在 `crates/server/src/engine_thread.rs:290-409` はステップ `N-1` の**ホスト後処理（detokenize・SSE 送信）**とステップ `N` の Forward を重ねているが、ステップ `N` 完了後にホスト側で `collect_step(N)`（D2H されたトークン ID / 投機採択数の読み出し）を完了するまでステップ `N+1` の `schedule()` と GPU キュー投入が開始できない（ステップ間のホスト同期バブルが残る）。
* **未実装・改善内容**:
  * `SequenceEntry` に `num_output_placeholders` を導入し、ステップ `N` が GPU 上で走っている間にホストが先読みでステップ `N+1` をスケジュール・カーネル発行する仕組み。
  * ステップ `N` で GPU 上にサンプリング／投機採択された確定トークン ID を、ホスト経由せず GPU デバイス側で直接 `input_ids` / KV `slot_mapping` / リカレント状態ロールバックへ反映・補正する完全非同期実行パイプライン。
* **期待効果 / 対象環境**: 単体・小バッチ Decode や CUDA Graph 再生時の GPU-CPU 間同期バブルを完全消滅させ、実質 ITL を理論下限へ近づける。

### S-2. 階層型 KV キャッシュ (`HiCache`: GPU ⇄ Pinned RAM ⇄ NVMe SSD) と `PreemptionMode::Swap` / KV ストリーミング
* **現状の実装箇所と制約**:
  * `AGENTS.md` §4.4 / §11 #4 に記載されている通り、スケジューラ (`crates/scheduler/src/lib.rs:393`) のプリエンプションは **`Recompute` のみ**実装されており、`Swap` は未実装。
  * `RadixCache` (`crates/kv-cache/src/radix.rs`) から退去されたブロックも即座に破棄され、ホスト RAM や NVMe SSD への非同期オフロード・再昇格（HiCache）が存在しない。
  * 2×24 GB 環境で 262k 超長文や複数高並行セッションを扱う際、VRAM KV プール不足による再計算コストが発生しやすい。
* **未実装・改善内容**:
  * `BlockPool` / `RadixCache` と連動した **GPU VRAM → Host Pinned RAM → NVMe SSD** の 3 階層 KV キャッシュ（バックグラウンド DMA / `io_uring` 非同期退避・プリフェッチ）。
  * `PreemptionMode::Swap`（退避済みシーケンスの状態を KV コピーで即再開）および大容量コンテキスト向けのホスト KV ストリーミングモード (`--kv-resident`, 注意機構の選択的 H2D ストリーミング)。

### S-3. リカレントモデル (`Qwen4` DeltaNet + GDN/PLE Conv) のランドマーク状態スナップショットによる Prefix Cache 解禁
* **現状の実装箇所と制約**:
  * `crates/scheduler/src/lib.rs:138, 345` では `scheduler.recurrent == true` の場合（Qwen4 のように DeltaNet 層や畳み込み履歴を持つモデル）、`RadixCache` への挿入と参照が全面的にスキップされる。
  * Hy4 の SWA リングが `SWA_SNAPSHOT_LANDMARKS`（ブロック境界・ランドマーク位置での状態スナップショット＋128-bit prefix-hash 照合）で長文キャッシュを解禁したのに対し、Qwen4 ではマルチターン会話や長い共有システムプロンプトでも毎回位置 0 からフル再プレフィルしている。
* **未実装・改善内容**:
  * ランドマーク位置 (`256, 512, 1024, ...`) における全 30 層の `(DeltaNet state S, GDN conv buffer, PLE conv buffer)` をコンパクトなスナップショットキャッシュ（GPU LRU ＋ Host RAM 退避可）として保存・復元する実装。
  * `verify sched` 相当の bit-exact 再現テストの整備。
* **期待効果 / 対象環境**: Qwen4-35B-A3B のマルチターン対話・長システムプロンプト環境で TTFT を劇的に削減。

### S-4. 階層オフロード拡張 (`io_uring` / `O_DIRECT`、GGUF MoE・Engram 展開)
* **現状の実装箇所と制約**:
  * **DeepSeek-V4.1 / `.basalt` 実装済み**: `crates/server/src/tier_setup.rs` と `crates/backend-cuda/src/host_cache.rs` に、GPU VRAM + 排他 RAM ステージング + 3 階層 SSD バッキングコールドエキスパートキャッシュ (`--ram-reserve-mib`) が実装済み。
  * **残課題**: Hy4-flash (`59 GiB` Engram を含む) で 128 GB 未満 RAM 構成向けにページキャッシュ汚染を抑える `--ple-io direct` (`io_uring` / `pread` `O_DIRECT` 非同期読込) と、全 `.basalt` / GGUF 大容量 MoE への完全一般化は未着手。
* **未実装・改善内容**:
  * `io_uring` / `pread` (`O_DIRECT`) を用いた Engram (`E4M3`) およびコールド MoE エキスパートの NVMe SSD ストリーミング。
  * Tier-1 (VRAM) / Tier-2 (Host RAM) / Tier-3 (NVMe SSD) の 3 階層配置スケジューラ。

### S-5. Prefill / Decode 分離 (`PD Disaggregation`: `KVConnector` 実トランスポート実装)
* **現状の実装箇所と制約**:
  * `crates/scheduler/src/kv_connector.rs` にトレイト定義はあるものの、実装されているのは `NoopKVConnector` (`crates/scheduler/src/lib.rs:164`) のみ。
  * プレフィル計算ノードとデコードノードを分離し、長いプレフィル負荷による既存デコード Tail ITL 劣化をゼロ化するマルチインスタンス／マルチノード構成に対応していない。
* **未実装・改善内容**:
  * UCX / NIXL / GPUDirect RDMA / TCP ベースの実 `KVConnector` 実装（Paged KV ブロック＋Hy4 SWA テール＋Qwen4 リカレント状態の非同期ハンドオフと `Scheduler` アドミッション連携）。

### S-6. マルチ GPU 並列化の拡張 (Tensor Parallelism `TP` / Pipeline Layer-Split `PP`)
* **現状の実装箇所と制約**:
  * `docs/p2p.md:174` の通り、現状の 2 GPU 活用は `.basalt` ルーティング MoE エキスパート (`PeerMoeTier`) のオフロードに限られる。Attention・Dense MLP・Shared Expert・`lm_head`・Dense モデル・GGUF MoE モデルはすべて GPU0 単一デバイス実行のまま。
  * P2P 無効環境 (IOMMU / BAR1=256 MB 制限環境) でも、層単位で GPU0 (前半分) と GPU1 (後半分) に分割すれば Dense Trunk 重み・KV キャッシュ容量・プレフィル演算を 2 枚で均等分担できるが未実装。
* **未実装・改善内容**:
  * **Pipeline Parallelism (`PP=2..N`)**: 層分割＋ホストピン止め／軽量活性化転送（P2P 非対応・BAR1 制限環境でも動作し、マイクロバッチパイプラインで両 GPU を活用）。
  * **Tensor Parallelism (`TP=2..N`)**: P2P / NVLink 利用可能環境向けの All-Reduce / Row・Col 分割 Attention＋MLP。

### S-7. ローダ・量子化フォーマット・モデルアーキテクチャ拡張

| ID | 項目 | 現状と未実装内容 |
| :--- | :--- | :--- |
| **S-7a** | **HuggingFace `Safetensors` 直接ローダ** | `AGENTS.md` §11 #3, #4。現状は `.gguf` と `.basalt` のみ対応。`config.json`＋`tokenizer.json`＋分割 `*.safetensors` (`BF16`, Block-`FP8`, RadixArk 形式 `NVFP4`) の直接ゼロコピー読込が未実装。 |
| **S-7b** | **`QuantType::Exl3` & Block-`FP8` 計算パス** | `crates/engine-core/src/config.rs:13, 26` に `Fp8` と `Exl3` の列挙子のみ予約済み。逆量子化オラクル照合・AVX2 GEMV・CUDA GEMV/TC カーネル・ローダが未実装。 |
| **S-7c** | **GGUF 系 MoE の階層オフロード汎用化** | GPU1 `PeerMoeTier` および CPU NUMA Doorbell パイプラインは `.basalt` `MoeExpertsBlob` (`NVFP4`) 専用 (`hy4_ffn_fused` 経由)。`Qwen4` / `Qwen3-MoE` / `Mixtral` (`Q4_K` / `Q8_0`) の大型 GGUF モデルでも同じ階層エキスパート実行を使えるようにする汎用化が未実装。 |
| **S-7d** | **汎用マルチモーダル Vision / Video / Audio** | `SupportsVision` (`crates/engine-core/src/model.rs:353`) の現状実装は `.basalt` 内蔵 `hy_v4_flash` 画像のみ。外付け GGUF `mmproj` (`Qwen4-VL` 等)、複数フレーム動画入力（時系列 `t > 1` M-RoPE）、および音声モダリティ入力が未実装。 |
| **S-7e** | **追加アーキテクチャ対応** | `DeepSeek-V3/R1` (MLA＋DeepSeekMoE 汎用版)、`Gemma-3/4`、`Mamba-2 / Jamba` 等の実モデル検証・登録。 |

### S-8. HTTP サーバ / API / 運用機能 (`crates/server`)
*(クライアント切断時自動 `abort` および `/metrics` は実装済み)*

* **S-8a. 構造化出力 / 文法制約デコード (`response_format: json_schema` / CFG・正規表現)**:
  * 現状はチャットテンプレート誘導と `output_parser.rs` の出力分離のみ。ロジット段階で語彙ビットマスクを適用する高速有限オートマトン / JSON Schema 制約デコード（および制約付き投機検証との整合）が未実装。
* **S-8b. `logprobs` / `top_logprobs` 返却**:
  * `ChatRequest` (`crates/server/src/http.rs:108`)・`SamplingParams`・`StepOutput` ともにログ確率の返却経路が無い（要求時のみ `Q8Screen2` argmax スクリーニングを外し、フルロジットからソフトマックス上位確率を取り出す処理が必要）。
* **S-8c. `n > 1` 並列候補生成 (Shared-Prefix Fork Sampling)**:
  * `http.rs:137` の通り `n = 1` のみ対応。同一プレフィル KV を共有しつつ分岐シーケンスとして複数候補を同時生成する実装が未対応。
* **S-8d. エンドポイント・運用基盤の補完**:
  * `/v1/embeddings`・`/v1/rerank`、API キー認証 (`Authorization: Bearer`)、リクエスト優先度／テナント公平スケジューリング (`Priority` / Fair-share QoS)。

### S-9. CPU バックエンド / SIMD 命令セット拡張 (`AVX-512` / `AMX` / `ARM NEON・SME2`)
* **現状の実装箇所と制約**:
  * `crates/kernels-c/kernels/quant_gemv.c` の最適化カーネルは `x86_64` の `AVX2 + FMA (+ FP16C)` 実装のみ。
  * 新世代 Xeon / EPYC 向けの `AVX-512` (`AVX512_VNNI` `vpdpbusd`、`AVX512_BF16`、`Intel AMX`)、および `AArch64`（NVIDIA Grace CPU・Apple Silicon・ARM サーバ）向けの `NEON` / `dotprod` / `i8mm` / `SME2` カーネルが未実装で純 Rust フォールバックになる。
* **未実装・改善内容**: 実行時 CPUID 判定 (`std::is_x86_feature_detected!` / `is_aarch64_feature_detected!`) 付きで `AVX-512 VNNI/BF16`・`AMX`・`NEON dotprod/i8mm` 版の `NVFP4`/`Q4_K`/`Q8_0` 内積カーネルを追加し、`cargo test` + `verify cross` でビット近接検証。

### S-10. ベンチマーク・検証・自己改善ハーネス (`bench` / `verify` / `self-improve`)
* **S-10a. 並行サービング負荷ベンチ (`bench serve`)**:
  * **Wave 1 実装済み**: `crates/bench/src/main.rs` に会話 (`conversation`)・長文散文 (`prose`)・構造化データ (`structured`) の 3 プリセット (`--prompt-preset`) を `Run` / `Compare` に追加済み。
  * 残る点として、現 `bench` は単一リクエスト直列計測のみであり、実サービングを模擬した Poisson 到着・同時接続数スイープ（TTFT / Tail ITL P50・P95・P99・総合 tok/s）の `bench serve` サブコマンドが未実装。
* **S-10b. 新規 WIP 経路 (`IR-05`) の CI 自動ゲート統合**:
  * 確率的 DFly2 投機サンプリング (Leviathan-Chen 統計分布・高速化ベンチ) および Hy4 Vision ViT エンコード＋M-RoPE の数値・回帰テストを `scripts/ci.sh` の定常ゲートへ組み込む整備。

---

## 4. 優先度マトリクスと必須検証ゲート対応表

> [!IMPORTANT]
> いずれの項目に着手する場合でも、[AGENTS.md](../AGENTS.md) §1・§3 の絶対ルールに基づき **数値検証なしの最適化はマージ不可** とする。変更対象に応じた必須ゲートを以下に定義する。

| 優先度 | ID | 対象領域・項目 | 主な変更対象ファイル・シンボル | 期待効果 | 必須検証ゲート (`AGENTS.md` §3) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | **P-7 (残)** | `k_flash_attn_prefill_tc` `BQ=64` 化 (`cp.async.cg` + `o_reg` + `--kv fp8` 済み) | `crates/backend-cuda/kernels/lk_cuda.cu` (`k_flash_attn_prefill_tc`) | Qwen4/Llama 大バッチプレフィル短縮 | `bash scripts/ci.sh`, `verify cross --tolerance 1e-2`, `bench compare --runs 7` |
| **P0** | **P-1c / P-1b(残)** | Hy4 `run_tc_prefill_pipeline` Micro-Batch 化・`m > 64` 完全非同期リング (`FP16 PCIe` + `h2d_pinned` 直書込は済み) | `backend-cuda/src/lib.rs` (`hy4_ffn_fused`), `lk_cuda.cu` (`run_tc_prefill_pipeline`) | `2×24 GB` Hy4-flash TTFT のさらなる短縮 | `verify cross`, `verify sched`, `bench run/compare --backend cuda` |
| **P0** | **P-2 (残) / D-1** | Blackwell ネイティブ FP4 TC (`OMMA.SF`)＋`cp.async` (`BM=64` + 32b 読込 + FP16 `x` + `red_add_f32` + `cuBLAS` 自動切替済み) | `lk_cuda.cu` (`k_moe_nvfp4_tc_*`, `lk_gpu_local_moe_nvfp4`) | 全環境 Direct NVFP4 MoE 高速化 | `verify cross --tolerance 1e-2`, `bench compare --runs 7` |
| **P0** | **P-3 / D-2** | 96 GB Full-VRAM `m > 32` ゼロ同期 MoE＋Hy4/並列 CUDA Graph 拡大 | `lk_cuda.cu` (`k_pack_local_moe_groups`), `engines/src/high_throughput.rs`, `backend-cuda/src/graph.rs` | 96 GB GPU でのホスト同期ゼロ化・ITL 向上 | `verify sched`, `verify cross`, `bench run` |
| **P0** | **P-6a / P-6b(残)** | Unabsorbed FlashAttention (SWA/短距離)＋FlashMLA `cp.async` (`P-6c` `--kv f16/fp8` TC・FP16出力直結は済み) | `models/src/hy4.rs`, `lk_cuda.cu` (`k_mla_attention_*`), `backend-cuda/src/lib.rs` | Hy4 Attention FLOPs 約 2 倍削減 | `verify cross`, `cargo test -p verify --test hy4_oracle` |
| **P1** | **P-4 (完了/残)** | Direct Copy Stream Pinned Ring 最適化 (Lookahead + 生 `E4M3` + GPU 展開は実装済み) | `models/src/hy4.rs`, `backend-cuda/src/lib.rs` | 残余 H2D コピー重複 | `verify cross`, `verify --example profile` |
| **P1** | **S-1** | Placeholder 先読み型 Async Overlap Scheduler | `scheduler/src/lib.rs`, `engines/src/high_throughput.rs`, `server/src/engine_thread.rs` | ステップ間 GPU-CPU バブル解消 | `verify sched` (**bit-identical**), `cargo test -p verify --test speculative` |
| **P1** | **P-8** | Qwen4 Gated DeltaNet チャンク並列 (WY 表現 TC) プレフィル | `lk_cuda.cu` (`k_gdn_rows*`), `backend-cuda/src/lib.rs` | Qwen4 30/40 層の TC 活用による高速化 | `verify cross`, `cargo test -p verify --test qwen4_bisect -- --ignored` |
| **P1** | **D-4a/b (残)** | 4-bit `NVFP4`/`Q4` KV＋`F32` GQA 共有デコード (`--kv fp8` / `StdInt8` / `StdF16` GQA 共有済み) | `engine-core/src/config.rs`, `backend-cuda/src/lib.rs` (`select_kv_storage`), `lk_cuda.cu` | 262k+ 超長文 VRAM 節約 | `verify cross`, `verify check` |
| **P1** | **P-9 / P-5 (残)** | Dense `Q8_0` `m > 512` `cp.async` INT8 TC＋CPU `down` 局所集約 (`CTA TC` / `fp16_tc_multi` 融合済み) | `lk_cuda.cu` (`lk_gemm_quant_fp16_tc`), `kernels-c/kernels/quant_gemv.c` | 大チャンク投影 & CPU MoE 高速化 | `verify cross`, `cargo test -p verify`, `bench compare` |
| **P1** | **D-3a..d** | Qwen4 MTP 確率対応・`B>1` DraftPolicy・Tree Spec・外部 DFlash2 | `engines/src/high_throughput.rs`, `models/src/{qwen4,dfly2}.rs` | 投機的デコード採択率・適用範囲拡大 | `cargo test -p verify --test speculative`, greedy bit-exact 確認 |
| **P2** | **S-2 / S-3 / S-4** | HiCache / `Swap` プリエンプション / Qwen4 状態スナップショット / 3 階層 NVMe Direct I/O | `kv-cache/src/radix.rs`, `scheduler/src/lib.rs`, `backend-cuda/src/lib.rs`, `basalt/` | プリフィックス再利用・メモリ容量制約突破 | `verify sched`, 40 step boundary replay テスト |
| **P2** | **S-7 / P-10 (残)** | Safetensors (`BF16`/`FP8`/NVFP4) 直接ローダ＋GPU ViT・バッチ並列化 (LRU キャッシュ済み) | 新規ローダクレート / `crates/basalt/src/vision.rs`, `server/src/http.rs` | HuggingFace モデル直ロード・マルチモーダル高速化 | `verify check` (oracle 一致), `cargo test --workspace --release` |
| **P2** | **S-8 / S-10** | 構造化出力 CFG・`logprobs`・`n>1`・`bench serve` (`--prompt-preset` 3 種済み) | `server/src/{http,output_parser}.rs`, `bench/src/main.rs` | OpenAI/Anthropic 完全互換・並行評価 | HTTP E2E (`/health`, `/v1/chat/completions`, `/v1/messages`) |
| **P3** | **S-5 / S-6 / S-9** | PD 分離 (`KVConnector`)・PP/TP マルチ GPU 分散・AVX-512 / NEON・SME2 | `scheduler/src/kv_connector.rs`, `backend-cuda/`, `kernels-c/` | マルチノード・P2P 非対応 2 GPU 拡張・新 CPU 対応 | `verify cross`, `bench compare` |
