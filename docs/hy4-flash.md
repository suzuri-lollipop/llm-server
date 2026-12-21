# Hy4-flash (`hy4flash`) — Basalt パックの並列推論実装

Tencent Hy4-flash を Basalt 配布の `.basalt` パック (`jesdga/Hy4-flash-NVFP4`, 148.5 GiB) から読み、
本エンジンの High-Throughput エンジン (継続的バッチング) で動かす実装です。2026-12-20 時点 (262,144 コンテキスト + grouped-64 int8 / 656 B ブロック 128 E4M3 fp8 MLA KV 対応済み) の状態を示します。

## 1. 対象と目的

本家 Basalt は単体では高速 (RTX 5090 + peer で 84〜172 tok/s) ですが、並列実行では要求ごとの速度が半分以下になり、
推論中にプロンプトを受け取ると実行中の推論が止まる / 遅くなります (Basalt の設計: 「プロンプトは単独で読み、他のスロットは
チャンク間で待つ」)。vLLM / SGLang は decode を優先しつつ chunked prefill を同じステップに混ぜるため、これが起きません。
本実装は **同じスケジューラ (`crates/scheduler`: decode 優先、予算分離) を Hy4-flash に適用**し、重みは GPU 常駐の
ホットティア + ページロック RAM から読みます。

## 2. 構成

| crate | 内容 |
| :-- | :-- |
| `basalt` | `.basalt` v2 コンテナリーダ: 64 KiB ヘッダ + 511 セクション (SHA-256 付き)、`meta` JSON (`gguf_kv`, `tensors`, `engram`, `rope`)、`dense.index` v3、`experts.layout` v6。ファイルを 1 回 mmap し、全テンソルをゼロコピーの `Bytes` スライスとして渡す。`stage_experts_in_ram` / `stage_engram_in_ram` でエキスパート (78 GiB) と Engram テーブル (59 GiB) を匿名メモリに置く |
| `gguf::hy4` | 同じアーキテクチャの GGUF (`hy_v4_flash`, llama.cpp 形式) の設定・テンソル読み込み。名前はパックと同じ (`blk.3.attn_output`) なのでモデル実装は共通 |
| `models::hy4` | アーキテクチャ (下記) |
| `engine-core` | `Hy4Config`, `QuantType::Nvfp4` / `E4M3`, 新バックエンド演算 (`mla_attention`, `mla_block`, `moe_blob`, `rmsnorm_plain`, `concat_cols`, `add_bias`, `silu_mul_clamped`, `kv_read_rows` / `kv_write_rows`, `host_tensor`, `register_host_memory`, `stats`) |
| `backend-cpu` | 参照実装 (FP32)。`mla_attention` は 576 幅のページ行、sink、ウィンドウ、sparse 選択 |
| `backend-cuda` | `k_mla_attention` (吸収 MLA, sink, ウィンドウ, セル選択)、`k_mla_absorb` / `k_mla_vproj` (prefill は 16 トークンタイル)、NVFP4 の GEMV / dequant / MoE カーネル (decode はペアごと、prefill は 16 トークンタイル)、エキスパートティア、CPU エキスパートティア |
| `kernels-c` | AVX2 NVFP4 行 GEMV (CPU ティア用) |

### アーキテクチャ (llama.cpp `hy-v4-flash.cpp` を数値の物差しにしたクリーンルーム実装)

* **恒等ハイパーコネクション** (`hc=4` ストリーム): フラットなストリームを RMS 正規化し、ミキサ行列で 2hc 個のゲート
  (`pre = sigmoid(mix·s_pre + base_pre) + ε`, `post = magnitude·sigmoid(...) + ε`) を作る。ストリーム間の混合はない。
* **MLA**: 512 幅の圧縮 KV + 64 幅の RoPE 部。クエリは吸収形 (`w_k_b` を折り込み)、キャッシュ行は 576 値。
  ヘッドごとの学習可能な sink が softmax の分母に加わり、sigmoid の出力ゲート、サンドイッチ Norm。
* **ハイブリッド層**: 12 の sparse 層 (32 ヘッド、pooled indexer で 2,048 セル選択、2,048 位置までは全保持 = dense) と
  30 の sliding-window 層 (64 ヘッド、直近 512 位置)。
* **Engram**: 4 層で 3-gram のハッシュ行 (16 行 × 96、E4M3) をゲート付きで全ストリームに加算。
* **潜在 MoE**: sigmoid ルーティング + 選択バイアス (確率に加算)、top-16 / 512、正規化 × 3.998。エキスパートは 1,536 幅の
  潜在空間で動き、SwiGLU のクランプ (10) は routed のみ。層 0 は dense FFN。

## 3. 検証 (この環境で実測)

| ゲート | 結果 |
| :-- | :-- |
| NVFP4 / E4M3 逆量子化 vs ggml `dequantize_row_*` | 最大相対誤差 **0** (bit-exact) |
| 合成 `hy_v4_flash` GGUF (全部品: hc, MLA + sink + window + indexer 選択, Engram 履歴あり, sigmoid ルーティング + バイアス, dense 層) vs llama.cpp | F32: max \|Δlogit\| **2.7e-7**、argmax 全一致 (2/24/40 トークン、複数ステップ)。Q8_0 行列: 1.2e-2 (llama.cpp 側の活性量子化) |
| 部品バイセクション (スカラー零化 24 種) | 全部品 1e-7 で一致。Engram のゲート broadcast、ルーターのバイアス加算先、indexer の末尾セル重複の 3 不具合を発見・修正 |
| `verify sched` (合成モデル) | chunked prefill / 3 系列 + RECOMPUTE プリエンプションで single-sequence と **bit-identical** |
| `verify cross` (合成モデル, CUDA vs CPU) | max \|Δlogit\| **3.3e-7** |
| CUDA カーネル単体 | `mla_attention` (dense / window / 選択) vs CPU < 1e-4、NVFP4 GEMV / dequant vs 参照、tiled MoE vs ペアごと MoE (相対 1e-4) |
| 実パック (CPU FP32) | 33 トークンのチャットで応答、Basalt (GPU, 同一パック) と teacher-forcing で top-1 一致 20/24, 23〜24/31 (残りは near-tie) |
| 実パック (CUDA) | 「What is the capital of France?」→ `The user is asking for the capital of France and wants the answer in one word.\nThe capital of France is Paris.` (greedy、Basalt の冒頭と一致) |

オラクルテスト: `cargo test -p verify --test hy4_oracle -- --ignored --nocapture` (llama.cpp が必要)。

## 4. GPU メモリ構成 / 実行方式 (RTX PRO 4000 Blackwell 24 GB × 2)

* dense 重み (Q8_0 + F32 + BF16 head): 約 11 GiB 常駐 (GPU0)。grouped-64 symmetric int8 MLA KV (`--kv int8`) により **262,144 コンテキストを約 2.23 GiB** (`kv_est_gib=2.23`)、656 B/row block-128 pow2-scaled E4M3 (`--kv fp8`) により **約 2.1 GiB** で収容。
* **エキスパートティア**: GPU0 ローカル + **GPU1 compute peer** にホットエキスパートをインターリーブ配置
  (プロファイル `refs/basalt/data/profiles/hy4flash-42x512.prof` で事前充填、ランク減衰初期ヒート + 使用回数ベース置換)。
  実測で 8k FP32 KV 時 local 3,359 + peer 6,152 = **9,511 スロット** (35.27 GiB)、**262k int8 KV 時 local 3,172 + peer 6,152 = 9,324 スロット** (34.57 GiB 常駐、既定 `--vram-reserve-mib 1536`)。
* **NUMA 厳密バインド staging**: `stage_experts_in_ram` で各ソケットスレッドに `MPOL_BIND` を張り、コピー直後に
  `POSIX_FADV_DONTNEED` で重複する 78 GiB の `experts` ファイルページキャッシュを解放。Node 0/1 各 39 GiB の
  ローカル配置を保証し、59 GiB の Engram テーブルの追い出しを防ぐ。
* **compute peer**: GPU1 常駐エキスパートは **GPU1 上で計算**する (ローカル HBM 160 GB/s)。
  GPU0 からピアメモリを直接読む方式は PHB 経由 P2P が ~5–10 GB/s と host DMA (~11 GB/s) より遅く逆効果だったため不採用
  (`docs/p2p.md`)。GPU1 で計算することで P2P 帯域問題を回避。
* **バックグラウンド FillWorker**: miss エキスパートのフィル (pinned memcpy + PCIe DMA + event 同期) を
  専用スレッドでクリティカルパス外に実行 (ホストコスト ~2 µs)。
* エキスパートと Engram テーブルはページロック RAM に置く (`--no-stage-experts` で無効化)。
* **DFly2 投機的デコード**: パック内蔵ドラフター (412 テンソル, 0.52 GiB) をロードし、1 ラウンド最大 5 トークンを
  ドラフト → ターゲットで検証。`--spec N` (既定 5、`--spec 0` で無効)。prefill .pending 中はドラフトをスキップして
  チャンクを全速に保つ。実測 accept ~50%、平均 2.14 トークン/ラウンド確定。

## 5. 性能 (実測, 2026-12-15, greedy, 実 148 GiB パック)

> モデル横断の Basalt vs llm-server Decode / Prefill 比較表（更新ルール・自動更新 CLI 含む）は [docs/basalt-comparison.md](basalt-comparison.md) にまとめています。

| 項目 | 従来 (lossless / tail-skip 8) | **最適化後 (lossless)** | **最適化後 (`--route-tail-skip 8`)** |
| :-- | :-- | :-- | :-- |
| decode, 1 ストリーム (**262k + `--kv int8`**) | — | — | **53.62 tok/s** (262k int8 MLA KV 最適化後; 4,657 tok live sparse decode **~45.8 tok/s**; コールド HTTP 初回 128 tok ~49.9 tok/s, Paris greedy **62.7 tok/s**) |
| **decode 同居 prefill (1,277 tok piggyback, 262k + `--kv int8`)** | Stream A **5.82 tok/s** (ITL mean 284.8 / p95 334.9 ms), Stream B TTFT 22.72 s (**56.2 tok/s**) | — | Stream A **14.12 tok/s (+143%)**, ITL **203.1 / p95 238.1 ms**, Stream B TTFT 16.32 s (**78.3 tok/s, +39%**) |
| **単独長文 prefill (1k / 4k / 10k / 21k tok, 262k + `--kv int8`)** | 1k: **88.7 tok/s** (14.66 s) / 4k: **84.0 tok/s** (59.62 s) | — | 1k: **293.6 tok/s (3.31×, 4.43 s)** / 4k: **283.5 tok/s (3.38×, 17.66 s)** / 10.6k: **286.9 tok/s** / 21.1k: **286.4 tok/s** (フラットスケーリング) |
| TTFT (短文プロンプト 37 tok / 28 tok) | 725.3 ms / 1,896 ms | **358–393 ms** | **272.5 ms (-62%)** / **491.5 ms (-74%)** |
| DFly2 ドラフト時間 (B=1 / B=4) | ~9.4 ms / — | **3.5–4.1 ms** (B=1) / **8.3 ms** (B=4) | 同左 |
| サーバ起動時間 (profile warm 込) | ~30 s | **16–25 s** | **16–25 s** |
| プロンプト到着時の既存ストリーム | decode 優先 + chunked prefill で停止しない。decode 同居時の piggyback prefill は `--decode-prefill-tokens` (`--host-experts` 既定 16、通常 256) と `--decode-prefill-interval` (既定 1、2 以上で decode 専用ステップに DFly2 維持) で分離制御、単独 prefill は full chunk | 同左 | 同左 |

**主な最適化 (2026-12-15、クリーンルーム再実装・全数値ゲート通過)**:
1. **同期・キャッシュ・NUMA・スレッド競合の根絶**: `g_stream`/`g_copy_stream` の `cudaStreamNonBlocking` 化 + cuBLAS ストリーム明示紐付け、`graph.rs` アリーナキャッシュ拡張、単スレッド `E4M3_LUT` gather、`ExpertTier` の O(1) ロックフリー常駐グリッドと 64-sample clock-hand 置換 + ランク減衰初期ヒート + 短縮ヒート半減周期。さらに `NumaExpertPool` の起動元スレッドを予約コア CPU 0、`engram-warmer` を予約コア CPU 23 へ固定し、`stage_experts_in_ram` に `MPOL_BIND` と `POSIX_FADV_DONTNEED` を入れて QPI 越境と Engram 追い出しを根絶。VRAM 予備枠調整で常駐スロットを 9,141 → **9,511** (+370) へ拡大。
2. **AVX2 Q8_0 活性量子化 NVFP4 CPU エキスパートカーネル (`kernels-c`)**: 16 要素サブブロック単位の `lk_q8_act64_t` + `_mm256_maddubs_epi16` / `_mm256_madd_epi16` による 1〜8 トークン完全アンロール AVX2 カーネル (`lk_nvfp4_{gate_up,down}_rows_q8`) と Phase-1 L1 ホット量子化を実装（prefill `m=40` CPU MoE を 3.4× 高速化、8-stream `cpu_us_per_layer` を ~665 µs へ削減、`LK_CPU_FP32=1` で FP32 比較可能）。
3. **Blackwell `__half2` `F2FP` スピルフリー統一 grouped NVFP4 MoE + 1-sync 3-way 並列化**: `cvt.rn.f16x2.e2m1x2` (`decode_e2m1x8_h2`) + pre-paired `__half2` SMEM（容量半減: `CAP=8` で 24 KB）+ `__hfma2` により GPU0/GPU1 共通 `MOE_CHUNK` カーネルを最大 **3.8× 高速化**（`mc=8` 59 → 223 GB/s、`k_moe_nvfp4_down_grouped<8,8>` `REG:56 STACK:0`、`gate_up<8,8>` `REG:68 STACK:0`、FP32 比相対誤差 `< 8.1e-4`、GPU0/GPU1 ビット一致 `maxdiff=0.000e0`、`LK_MOE_FP32=1` で FP32 比較可能）。`hy4_ffn_fused` の 1-sync 3-way 並列実行で `route_tail_skip` 対象を `m*k ≤ 256` (`m ≤ 16`) に拡張（4-stream 投機検証をカバー）。
4. **厳密 FP32 `RPW=2` Q8_0 / Q4_0 GEMV・多トークン融合 `linears`・Hy4 前後ブロック融合・GPU0 L2 プリフェッチ**:
   * `k_gemv_q8_0_m<1..8, 2>` / `k_gemv_q4_0_m<1..8, 2>`（`m ≥ 5` は `warps=4` で高占有率化、`STACK:0`）、`allow_tc` 閾値を Q8_0 `m ≥ 24` / Q4_0 `m ≥ 32` に引き上げ（DFly2 `B=4 W=4` と `T=16` の FP16 DRAM 往復を排除）。
   * `k_gemv_{q8_0,q4_0}_multi_m<1..8>` を `CudaBackend::linears` に統合し、全 `m=1..8` で射影を融合。
   * 単一パス split-K `k_hy4_hc_dots_f32_sp4` + `norm_w` 融合 `k_hy4_hc_combine_norm` + `k_mul_sigmoid` + `k_hy4_add_rmsnorm_hc_post`（`routed_up + shared_out` 加算込み）で 1 ステップあたり 250+ カーネル起動と DRAM 往復を削減（全カーネル `STACK:0`）。
   * 低優先ストリーム上のゼロ PCIe `cp.async.bulk.prefetch.L2.global` (`k_l2_prefetch_bulk`, 16 MiB) で GPU0 の CPU 待ち時間に次層 attention 重みを 48 MiB L2 へ先読み（`LK_NO_L2_PREFETCH=1` で無効化可能）。
5. **DFly2 2-bit Lloyd-Max `__dp4a` スクリーニング `argmax_linear` + 校正済み `DraftPolicy`**: 2-bit 索引で 1,024 候補へ絞り厳密 Q8_0 再スコア（2.7× 高速化、厳密 argmax 一致）。`DraftPolicy` に非均一高信頼度ビン・コールドスパイク耐性・古い窓の減衰・`effective_max_k` による動的 DFly2 ブロック幅縮小を導入。
6. **262,144 コンテキスト + grouped-64 symmetric INT8 MLA KV (`--kv int8`) + SWA テールスナップショット + ハイブリッド最適化統合**: MLA 576 要素行を 64 要素グループ単位で対称 int8 量子化し、262k コンテキスト分の KV プールを ~2.23 GiB に圧縮（SWA 30 層リング KV バッファ + 128-bit prefix hash テールスナップショットでマルチターン Prefix Cache を維持、FP16 ページ化 sparse indexer プールを起動時先行確保、exact-BF16 ルーター、ホスト常駐 `token_embd`、層別初期ヒート、mapped pinned route doorbell + ゼロコピー CPU MoE doorbell リング、3-gram `SuffixDrafter`、`--pin-experts` 時デュアル GPU decode PCIe ハイブリッド分散をすべて統合）。単体 decode **53.62 tok/s** (`--route-tail-skip 8`)、4,657 トークンの live sparse-indexed decode で **~45.8 tok/s** を達成。HTTP スモークテスト (`/health`, `/v1/chat/completions`, `/v1/messages`, stream true/false) すべて通過。
7. **Hy4-flash Prefill 総合最適化 (2026-12-16、decode 同居 / 1k–21k 長文 / 短文 TTFT すべて実パック検証・Basalt 同条件比較済み)**:
   * **Stream-ordered async alloc/free (`> 8 MiB`) + pool-trim 保護**: `cudaMallocAsync`/`cudaFreeAsync` により prefill チャンクごとの同期 `cudaFree` ストールを根絶し、生 `cudaMalloc` 確保時は `lk_malloc_trim` (`cudaMemPoolTrimTo`) でプール枯渇 OOM を防止。
   * **`hy4_ffn_fused` の `m ≤ 16` 段差撤廃 + 動的 CPU/Dual-GPU 非対称ロードバランシング + 8-slot 先行プリステージ**: 全 `e ≤ TIER_GRID_EXPERTS` でゼロアロケーション分類・2ロック batch LRU・`m ≤ 64` ゼロコピー doorbell・L2 プリフェッチを共通化。`DecodeSplitTracker` に prefill 専用 CPU EMA 較正と GPU0/GPU1 常駐 TC 非対称負荷の最小最大配分を追加（`m ≤ 64` は 100% NUMA CPU 側で処理、`m > 64` は最重 miss を Dual-GPU PCIe TC へ配分）。`run_tc_prefill_pipeline` は `[gate; up]` 融合 + `N_SLOTS = 8` 先行ステージング（`--pin-experts` 時は `dev_list` 起動前に DMA 開始、未ピン時は AVX2 非一時ストア `fast_stage_memcpy_nt`）を実装。GPU1 `peer_reserve` を 512 MiB に独立化（GPU0 の 2 GiB 予約継承を解消し +170 常駐スロット復帰）。
   * **decode 同居ステップでの DFly2 投機維持 + Q8_0 / BF16 / MLA Tensor Core 拡張**: 混在ステップでも DFly2 ドラフトを許可 (`LK_NO_MIXED_SPEC=1`)。`9 ≤ m ≤ 32` に直接 Q8_0 INT8 Tensor Core GEMM (`k_gemm_q8_0_i8_tc`, `mma.sync.m16n8k32`, `LK_NO_Q8_I8_TC=1`)、`m ≥ 9` の BF16 ルーター射影に cuBLAS BF16 Tensor Core GEMM（4k チャンクの 512 回 GEMV ループ ~770 ms → ~4 ms）、Q8_0/NVFP4/MLA TC 閾値最適化、`TC_{W,X}_MAX_HALFS` 32 MiB 拡張、Layer-41 最終層早期 row gather を実装。
   * **Blackwell Tensor Core FlashMLA-Prefill (`<BQ, HG>`) + TC Q16 スパースインデクサー + サブチャンク化**:
     * `k_mla_attention_i8_tc_mh16<4, 1>`（密/SWA 4 クエリ共有 KV）および `<1, 4>` / `<1, 2>`（64/32 head 疎・混在 Split-K で全 head が 1 つの `sm_kv` タイルを共有し KV 帯域・INT8 逆量子化を 4×/2× 削減、`LK_NO_MLA_TC=1`）。
     * `k_hy4_idx_paged_score_tc_q16`（16 クエリ×64 キー Tensor Core スパースインデクサー）+ `k_hy4_idx_expand_pools_to_cells`（GPU 常駐セル展開）。
     * `attention` (`T > 1536` 時 1024 分割、`T ≤ 1536` 単一パス) / `engram` (512 分割) のサブチャンク化により、単独 prefill の既定チャンクを未ピン **2,048** / `--pin-experts` **4,096** へ拡大しつつピーク VRAM を 2 GiB 予約枠内に収容。`k_dequant_nvfp4_to_fp16` も Blackwell `cvt.rn.f16x2.e2m1x2` 128B コアレス書き込み化。
   * **CPU NVFP4 カーネル L1D 最適化 + Phase-2 8行チャンク化**: `quant_gemv.c` の `m > 8` ループ順序を row-outer 化して 864B 重み行の L1D 常駐を維持し、`cpu_pool.rs` の Phase-2 動的チャンクを 8 行化して端数ロスを 25% → 4% へ削減。
   * **実測改善 (`base` → 現行、262k + `--kv int8` + `--route-tail-skip 8` + `--host-experts` + `--cpu-experts`、同実機 Basalt `--kv fp8` 比較)**:
     * **短文 TTFT (37 tok)** / 起動時間: `base` **725.3 ms** → 未ピン **314.7 ms (起動 20.0 s)** / `--pin-experts` **304–308 ms (起動 25.1 s)**（Basalt **829.1 ms / 起動 47.4 s** に対し **2.7× 高速・起動約 2× 高速**）。
     * **単独 prefill (`--pin-experts` 既定 `T=4096`)**: 1k (1,301 tok) **88.7 → 701.5 tok/s (7.91×、Basalt `381.1` の 1.84×)**、4k (5,006 tok) **84.0 → 795–833 tok/s (9.5–9.9×)**、10.8k **863–879 tok/s**、21.6k **857.7 tok/s**（`--max-prefill-tokens 8192 --vram-reserve-mib 3200` で単一 8k チャンク **1,012.6 tok/s**、4k **853.9 tok/s** / 10.8k **930.2 tok/s**）。未ピン既定 (`T=2048`) でも 1k **451.8 tok/s**（Basalt 超え）/ 4k **456.5 tok/s (5.43×)**。
     * **decode 同居時 prefill (1,277 tok Stream B 到着中、Stream A 稼働)**:
       * 既定 (`--decode-prefill-tokens 16 --decode-prefill-interval 1`): Stream A **5.82 → 12.45 tok/s** / ITL p95 **334.9 → 234.9 ms**（未ピン **227.1 ms**）/ Stream B **22.72 → 16.33–16.78 s**（完全無停止・低遅延最優先）。
       * バランス (`--decode-prefill-tokens 128 --decode-prefill-interval 2`): Stream B **5.96 s (214.2 tok/s)** / Stream A 窓内 **8.50 tok/s** (最大停止 576 ms、全体 **26.56 tok/s**)。
       * 高速混在 (`--decode-prefill-tokens 256 --decode-prefill-interval 4`): Stream B **4.22 s (302.7 tok/s、5.39× 高速化)** / Stream A 窓内 **10.12 tok/s** (平均 round ITL **243.7 ms**、最大 728 ms、全体 **32.52 tok/s**) — Basalt の **3.4 秒完全フリーズ (窓内 1.97 tok/s)** なしで肉薄する TTFT を両立。
8. **Hy4-flash 単独・並列 decode / prefill 総合最適化 & 並列 OOM 根絶 (2026-12-16、実 148 GiB パック全 8 ワークロード検証済み)**:
   * **Warp コアレス確定 Split-K Q8_0 INT8 Tensor Core GEMM & MLA INT8 TC + 厳密 FP32 `nope=128` Absorb**:
     * 旧 `k_gemm_q8_0_i8_tc` を、136B 連続 4 ブロック行ロード・5 KB SMEM・`__syncthreads()` ゼロ・確定 Split-K (`g_i8_splitk_buf` 4 MiB 上限) の `k_gemm_q8_i8_warp_tc<MT, 4>` + `k_quant_q8_bm` + `k_i8_splitk_reduce` に置換し、`m = 7..=64`（および `m == 6 && k >= 8192`）をカバー（旧比 **1.6×–5.6×**、cuBLAS FP16 TC 比 **1.6×–3.7×** 高速化、342–609 GB/s）。
     * `k_mla_q8_i8_tc<MT, 4, OUT_FP16>` の warp コアレス化および `g_mla_q_fp16` への直接 FP16 absorb (`lk_mla_absorb_q8_to_fp16`)、Hy4 `nope=128` 向け単一パス 16-lane half-warp 厳密 FP32 `k_mla_absorb_q8_128<M>` (`m=1..=8`)、`k_mla_vproj_q8_r2` の 2B アライン `load_u32_u16` 化、1-warp `k_dequant_q4_0_to_fp16`、`lk_q8_screen2_argmax` / `Q4_0 dp4a` の `m ≤ 32` 拡張、`lk_dfly_mla_attention` の `16 < n_tokens ≤ 32 && max_kv ≥ 1024` Split-K (`split_k=4`) を実装。
   * **オンチップ直接 NVFP4 Tensor Core MoE Prefill + 常駐エキスパート一括起動**: `k_moe_nvfp4_tc_gate_up<BM>` / `k_moe_nvfp4_tc_down<BM>`（`cvt.rn.f16x2.e2m1x2` + `mma.sync.m16n8k16`、`LK_NO_DIRECT_NVFP4_TC=1` で比較可能）で GPU 常駐エキスパートを 2 カーネル起動へバッチ統合し、不要な cuBLAS スクラッチ (`d_xe`/`d_g`/`d_y`, ~150 MiB) をスキップ。
   * **ゼロ同期 GPU 常駐 DFly2 スパース選択キャッシュ (`SPARSE_SEL_POOL`)**: `SparseSelectionDevice` / `hy4_indexer_paged_select_device_handle` / `dfly_mla_block_device` / `draft_dfly2_device` により、長文スパース検証ステップの D2H/H2D・`flush_pending_cpu_moe()`・ストリーム同期を撤廃。クロスステップ保持の小型ハンドルは専用 `SPARSE_SEL_POOL`（`< 1 MiB`）に分離し、`cudaMallocAsync` 256 MiB スーパースラブの固定化を防止。
   * **並列 prefill / 並列スパース OOM の根絶 + ピーク VRAM 350+ MiB 削減**: `hy4.rs::attention` のマルチシーケンス対応 1,024 サブチャンク化、Layer-0 dense FFN の 1,024 サブチャンク化、`forward_impl` / `attention_chunk` / `hy4_ffn_fused` でのシャドーイング中間バッファ早期 `drop`（`emb` 64 MiB、`attn_in`/`attn_out`/`ffn_in` 192 MiB、`q_raw` 48 MiB、`logits`/`sh_gu`/`act_sh`/`latent` 96 MiB）により、未ピン (`T=2048`)・`--pin-experts` (`T=4096`) 双方の全 8 ワークロードで **ゼロ OOM (`ERROR=0`)** を達成。
   * **CPU MoE・スケジューラ・投機・Engram の底上げ**: CPU MoE Phase-1 スタックタイル Q8 化（~74 MiB/層の中間書込削減）、`ExpertTier` バックグラウンド `FillWorker` の `m ≤ 64` 拡張、`route_tail_skip` 上限の `m*k ≤ 512` 統一、`B > 4` での 3-gram `SuffixDrafter` 維持、`collect_step` `gather_rows` 一括化、`scheduler` の並列 pure-prefill 均等チャンク化、`kernels_c::gather_e4m3_rows` 接続、`stage_engram_in_ram` への `POSIX_FADV_DONTNEED` 追加、`dfly2` アクティブ行コンパクション。
   * **実測比較 (warm page cache, 262k + `--kv int8` + `--route-tail-skip 8` + `--host-experts` + `--max-seqs 8`)**:
     * **短文 TTFT (Warmup / Solo)**: `719.2 ms` → **489.7 ms (-31.9%)** / `300.9 ms` → **272.1 ms (-9.6%)**、単体 decode `53.92` → **56.64 tok/s** (`--pin-experts`: **59.22 tok/s**)。
     * **単独 4k prefill (4,978 tok)**: 未ピン `450.3` → **473.1 tok/s (+5.1%)**、`--pin-experts` **702.1 tok/s (+55.9%, 7.09 s)**。
     * **並列 decode B=4**: 集計 `66.84` → **110.92 tok/s (+65.9%)**、要求ごと `18.74` → **30.93 tok/s (+65.0%)**、wall `6.45 s` → **3.89 s (-39.7%)**。
     * **並列 decode B=8**: 集計 `105.32` → **167.26 tok/s (+58.8%)**、要求ごと `14.74` → **23.25 tok/s (+57.7%)**、wall `6.66 s` → **4.31 s (-35.3%)**。
     * **並列 prefill 4×1k (5,624 tok)**: ベースライン OOM クラッシュ → **ゼロ OOM**、未ピン **568.6 tok/s (9.89 s)** / `--pin-experts` **748.3 tok/s (7.52 s)**。
     * **並列スパース B=2 (2×3.7k = 7,372 tok)**: ベースライン OOM クラッシュ → **ゼロ OOM**、未ピン **576.7 tok/s prefill / 93.29 tok/s 集計 decode (47.12/req)**、`--pin-experts` **683.9 tok/s prefill / 49.88 tok/s per-req decode**。
     * **混在 decode + 1.5k prefill**: Stream A `12.69 tok/s (p95=210.1 ms)` → **23.89 tok/s (+88.3%, p95=98.8 ms, -53.0%)**、Stream B `114.9 tok/s (13.55 s)` → **214.9 tok/s (+87.0%, 7.25 s)**（`--pin-experts`: A **26.52 tok/s** / B **237.8 tok/s, 6.55 s**）。
9. **Hy4-flash 安全性・決定性監査修正 (B1–B16) & lossless 4 象限高速化 (v0.0.4、実 148.5 GiB パック A/B 検証済み)**:
   * **安全性・決定性バグ修正 (B1–B16)**: `DeviceBuffer` プールをデバイス共有 `OriginPool` (`RawCudaPtr` + `deferred_free` + `flush_pending_cpu_moe()`) へ移行し `ForwardStream` 越しの非同期 UAF と VRAM 死蔵を解消、`!p2p` 環境の `ps.d0_stage_mapped` ダングリングポインタを `ensure_mapped_stage_buf` へ統一、`LowLatencyEngine::step_single_speculative` を単一因果系列化、`k_mla_absorb_tiled` の RoPE 境界バグ修正、`k_hy4_idx_radix_select` Pass 4a の競合 `atomicAdd` を決定的 `__ballot_sync` + warp prefix-sum へ置換、`KvStorage::StdInt8` の MLA 層流入を fail-closed 拒否 (`mla_attention` / `dfly_mla_block_device`)、`finish_loading()` での `Q8Screen2` 事前構築および一時 VRAM 不足時の恒久 `None` キャッシュ撤廃、`AlignedBytes64` 64B 整列、GPU1 `ps.h_meta` 4 スロットリング化 + `lk_cuda_host_unregister` 追加。
   * **4 象限高速化**: 共有 KV 128-bit `int4` ロード型マルチクエリ DFly2 MLA (`k_dfly_mla_attention_i8_mq<2/3/4>`, `split_k` 閾値 `max_kv ≥ 64`)、`dfly_mask_emb` キャッシュ、`dfly_conf_and_argmax` 1 同期統合、`m ≥ 5` Q8_0 INT8 TC 解禁、既定 `spec_max_batch` `4 → 8` (`B = 5..8` 適応 `k = 1..2`、`Screen2` 32 行対応)、生 E4M3 H2D + `k_dequant_e4m3_to_f32_vec4` GPU 逆量子化 + `stage_engram_in_ram` Linux `MPOL_INTERLEAVE`、`total_m ≥ 16` 40 コア並列 Phase-0 活性量子化、1-warp `k_hy4_route_topk`、`LK_SWA_SNAPSHOTS` 既定 `4 → 16` + 中間スナップショット保存、および `k_hy4_hc_combine_norm_v4` / `k_hy4_add_rmsnorm_hc_post_v4` / `k_moe_nvfp4_gate_up_grouped` の `.local` スタックスピル除去 (`STACK: 0`)。
   * **実測比較 (lossless `--route-tail-skip 0`, `--stage-engram`, `--host-experts --cpu-experts --kv int8 --overlap --max-seqs 16 --context-len 16384`, `v0.0.3` → `v0.0.4`)**:
     * **単独 Decode (`B = 1`, 5 runs × 128 tok)**: `41.19 ± 5.97` → **52.12 ± 3.58 tok/s (+26.5%, Welch `t = 3.508`, `df = 6.55`, `p = 0.0110`)**、TTFT `342.6` → **248.8 ms (-27.4%)**、decode `cpu_us_per_layer` `1,018` → **613 µs (-39.8%)**。
     * **並列 Decode `B = 4` (4×128 tok)**: 集計 `72.17` → **84.12 tok/s (+16.6%)**、要求ごと `21.65` → **25.60 tok/s (+18.3%)**、p95 ITL `157.6` → **132.3 ms (-16.1%)**。
     * **並列 Decode `B = 8` (8×128 tok)**: 集計 `84.57` → **114.75 tok/s (+35.7%)**、要求ごと `12.93` → **16.99 tok/s (+31.4%)**、TTFT `1,651` → **822 ms (-50.2%)**（`B = 8` でも DFly2 稼働維持、`accept_pct = 58.1%`）。
     * **単独 / 並列 Prefill & 起動**: 単独 3.5k prefill `600.3` → **614.0 tok/s (+2.3%)**、異種 4×865 prefill `482.3` → **497.6 tok/s (+3.2%)**、共通 Prefix 4×800 prefill `619.8` → **705.7 tok/s (+13.8%, TTFT -20.0%)**、起動 (`--stage-engram` + warm) `97 s` → **61 s (-37%)**。
10. **Hy4-flash Phase 3 最適化 (MLA INT8 疎/密刷新・Engram/HC 融合・DFly2 2-step ゼロ同期) & B17/B18 修正 (実 148.5 GiB パック A/B 検証済み)**:
    * **INT8 MLA コンパクト SMEM & `BK=16` 2× Occupancy 疎 FlashMLA-TC (`O9` + `O3`)**: `k_mla_attention_i8_mh8` の SMEM を 19,488 B → **6,432 B** (raw INT8 + スケール直接保持、`REG: 80, STACK: 0`) へ圧縮し 3× occupancy を確保。`k_mla_attention_i8_tc_mh16<BQ, HG, BK, MIN_BLOCKS>` をテンプレート化し、疎層 (`<1,2,16,2>` `SHARED: 24,272 B`, `<1,1,16,2>` `SHARED: 22,032 B`, `STACK: 0`) を 2-way K-split + half-warp Online Softmax で **2× occupancy** 化するとともに、密層 `<4,1,32,1>` のスタックスピル (`STACK: 8 → 0`) を根絶。
    * **Engram / `output_hc` 融合カーネル (`O5b` + `O11c`)**: `lk_hy4_engram_apply` (`k_hy4_engram_apply_v4`, `REG: 24, STACK: 0`) で 4k prefill 時の ~1.9 GiB VRAM 往復を排除、`lk_hy4_output_hc_norm_f32` (`k_hy4_hc_dots_f32_out4` + `k_hy4_output_hc_combine_norm_v4`, `STACK: 0`) で最終層 10 op を 2 カーネルへ集約。
    * **DFly2 2-step ゼロ同期ヘッド & 安全化区分 CUDA Graph (`O1b`)**: ホスト常駐 376 MiB Q8_0 `token_embd` を `cudaHostRegisterMapped` (0 B VRAM) でゼロコピーマップし、`k_embed_q8_from_argmax_keys` (`REG: 26, STACK: 0`) + `dfly_head_two_steps` でステップ 0→1 を 1 ストリーム同期に統合。区分 CUDA Graph は `g_scratch_epoch` 検証・`DFLY_GRAPH_OWNER` 1 エントリ上限・大 prefill (`m > 64`) 自動退避・空き VRAM 512 MiB ガード付きで `LK_DFLY_GRAPH=1` opt-in 化 (未 pin GPU1 decode 分散も DDR4 競合回避のため `LK_UNPINNED_PEER_SPLIT=1` opt-in 化、AVX2-NT `fast_stage_memcpy` は常時有効)。
    * **重大バグ B17 / B18 修正**: (B17) `Scheduler::ensure_blocks` にコールド prefix-cache 退避 (`self.cache.evict`) を追加し、連続サービング後の多チャンク prefill 誤キャンセルを根絶（併せて `engine_thread.rs` の `token: None` 重複終了ログを修正）。(B18) `basalt/src/load.rs` の `stage_experts_in_ram` / `stage_engram_in_ram` で 64 MiB チャンクごとに `madvise(MADV_DONTNEED)` してから `POSIX_FADV_DONTNEED` を実行し、`folio_mapped` による 137 GiB 二重常駐と 30 GiB スワップ発生を根絶（RSS `239.2 → 146.2 GiB`、`--stage-engram` 起動 `61–97 s → 31.6 s`）。
    * **実測比較 (lossless `--kv int8 --overlap --stage-engram --max-seqs 16 --context-len 16384`, `v0.0.4` → Phase 3)**:
      * **`>4k` Live Sparse (`4,843 tok` > `4,096` SWA, 64 tok decode)**: Prefill `580.86` → **633.37 tok/s (+9.04%, TTFT 8.34 → 7.65 s)**、Decode `58.77` → **63.72 tok/s (+8.42%)**。
      * **単独 3.5k Prefill (`3,463 tok`)**: `614.03` (warm `619.57`) → **628.69 tok/s (+2.39%, warm 637.01 / peak 640.07 tok/s, +2.82%)**。
      * **並列 Prefill 合計 (`6,660 tok`, `distinct 4×865` + `shared 4×800`)**: `11.49 s (579.7 tok/s)` → **10.51 s (633.5 tok/s, +9.3%)**（異種 `4×865`: `497.6 → 632.1 tok/s, +27.0%`、単体 794 tok warmup: `1.48 → 1.43 s`）。
      * **単独 / 並列 Decode**: 単独 TTFT `248.8 → 238.7 ms (-4.0%)` / `51.55 tok/s` (peak `59.28`)、`B=4` **84.12 tok/s (+0.01%)**、`B=8` **113.75 tok/s**、全 38 要求で **ERROR/WARN = 0**・スワップ増分 **0.0 GiB**。
11. **大容量単一 GPU (RTX PRO 6000 96 GB / 188 SM 等) 最適化・70-SM ハードコード撤廃 & `LK_*` 環境変数チューニング (2026-12-17)**:
    * **自動 `--no-stage-experts` & GPU 常駐 `token_embd`**: 全エキスパート (`77.84 GiB`) + 推定 KV/Indexer プール + `9 GiB` 余白が GPU0 空き VRAM に収まる構成で、`MemTotal < experts + engram + 32 GiB`（例: 128 GB RAM）なら匿名 RAM staging を自動スキップ（`--pin-experts` / `LK_FORCE_STAGE_EXPERTS=1` で上書き可）。同時に `>= 88 GiB` VRAM GPU では 376 MiB `token_embd` を自動 GPU 常駐化（`LK_GPU_EMBD=0` / `LK_HOST_EMBD=1` で無効化可）。
    * **`ExpertTier` 実エキスパート数上限キャップ (`20,992`) ＋ 100% 自動ウォーム ＋ 充填後 `"experts"` ページキャッシュ解放**: `init_expert_tier` 内部でロード済み routed expert 数（または `LK_EXPERT_SLOTS`）で上限キャップして空費 VRAM (~4.9 GiB) を削減し、`slots >= total_routed_experts` なら `--expert-profile` 省略時でも `warm_expert_tier_pairs` で全 20,992 エキスパートを GPU 充填。非 staging 時は充填直後に `Pack::release_experts_page_cache()` で `"experts"` セクションのみ解放し、`spawn_engram_warmer()` を起動。
    * **全 GPU0 常駐層のゼロ同期デバイス MoE ディスパッチ (`LK_GPU_MOE_DISPATCH=1`, 既定 ON)**: `ExpertTier::layer_local_count` / `grid_epoch` で単一 GPU 全常駐層を O(1) 判定し、1-CTA デバイスグルーピング (`k_pack_local_moe_groups` + `lk_gpu_local_moe_nvfp4`) により 41 層すべての D2H / `route_doorbell_wait` / ホストグルーピング / H2D / `cudaEventSynchronize` を排除（`m > 16` prefill でも不要な `latent` D2H をスキップ）。
    * **SM 数自動適応＋`LK_*` 環境変数ノブ（`llm-launcher` ワンクリックキャリブレーション対応）**:
      * `LK_MOE_SPLIT_M`（既定 `2`）で `mc <= 2` (`CAP=2`) と `mc >= 3` (`CAP=4/8`) を分割起動、`LK_MOE_ROW_MULT`（既定 `4`）で SM 波乗数を制御。
      * `LK_GEMV_ADAPT`（既定 `1`）で高 SM GPU（例: 188 SM）上の `192` CTA / BF16 `128` CTA wave 偏りを自動回避、`LK_Q8_TC_MIN_M`（既定 `7`）＋ `LK_TC_SPLITK_MULT`（既定 `4`、`sm_count * mult` で 70-SM ハードコード `280` を撤廃）・`LK_MLA_SPLITK_MULT`（既定 `1`、`sm_count * 2` で `140` を撤廃）・`LK_SCREEN2_BLOCKS`（既定 `clamp(sm_count * 2, 256, 512)`）・`LK_Q8_DP4A` / `LK_DFLY_GRAPH` / `LK_SPEC_CONF_THRESH` を `"0"`/`"1"` 厳密解釈で統合。
    * **全 VRAM 常駐 `DraftPolicy` コスト曲線 & Think/長文ロックアウト修正**: `PRIOR_SHAPE_GPU_RESIDENT`（`1.00..1.30`、`LK_DRAFT_GPU_COST=0|1` で明示上書き可）を全 20,992 エキスパート常駐時に自動適用し、`anchor_base_ms()` の直近 24 ラウンド優先化 + `observe()` 末尾の物理ステップ比上限ガードにより、コールド Engram 観測後に `w=2` が温まって `can_beat_prefix` が `k=1` に恒久固定される正帰還ロックアウトを根絶。

### 検証ゲート

* `scripts/ci.sh`: fmt / clippy `-D warnings` / 全 workspace テスト (**50/50** CUDA 単体テスト、11/11 `scheduler`、4/4 `basalt`、4/4 `kernels-c`、4/4 `models`、**8/8** `speculative`、`review_regressions` 含む) / `verify sched` (`0.000e0`, argmax 不一致 0) / `verify cross` (`max |delta logit| = 7.629e-6`, `mean |delta| = 1.691e-6`, argmax 不一致 0) — **ALL GATES PASSED**。
* 量子化モデル群 (`BF16`, `Q2_K`〜`Q8_0`, `Q4_0`, 合成 MoE, 合成 Qwen4) および実モデル Qwen4-35B-A3B (`1.431e-5`) の `verify cross` すべて PASS、argmax 不一致 0。
* `peer_compute_moe_matches_local` / `tiled_moe_all_m` (`m=1..20`): `maxdiff = 0.000e0`。`half2_moe_matches_fp32` (`m=1..12`): 相対 `< 8.12e-4`。`numa_cpu_expert_matches_gpu` (`m=1..12`): 相対 RMSE `< 9.2e-3`。`hy4_fused_pre_post_and_mul_sigmoid_match_cpu` / `linears_q8_and_q4_multi_m_match_cpu` / `argmax_linear_q8_matches_exact`: 全 PASS。
* 実パック出力は Basalt greedy と一致 ("The user is asking for the capital of France ... The capital of France is Paris")。

### Basalt lossy decode routing の採用 (`docs/p2p.md` と併読)

decode 窓限定で「わずかな精度と引き換えに miss エキスパートを大幅削減」する 2 つの opt-in ルーティングを実装:

* `--route-tail-skip R` (`LK_ROUTE_TAIL_SKIP`): あるエキスパートが GPU 非駐留で、かつ窓内でそのエキスパートを
  名指す全エントリがルーター重み順位 R 以下（0 始まり、top-k 中）ならスキップ（重み 0）。top-16 なら R=8〜15 が目安（`m*k ≤ 512` で decode / 投機検証に適用、prefill は厳密）。
* `--route-prior L` (`LK_ROUTE_PRIOR`): 駐留エキスパートの選択スコアに L を加算して top-k が駐留を優先
  （重みはルーター本来のまま）。`k_hy4_route_topk` で実装、decode/verify (t≤32) 限定、prefill は厳密ルーティング。

実測（`--route-tail-skip 8`）: **262k + `--kv int8` 単体 53.62 tok/s** (4,657 tok live sparse ~45.8 tok/s)、8k FP32 KV 単体 45.7〜50.3 tok/s (平均 48.0 tok/s)、4 ストリーム集計 **77.7 tok/s** (要求ごと **22.2 tok/s**)、8 ストリーム集計 **123.6 tok/s** (要求ごと **17.3 tok/s**)。
品質は維持（フランスの首都 greedy 完全一致）。

**さらなる高速化の余地**: 262k + int8 KV で単体 **53.62 tok/s** (lossless 8k 単体最大 42.9 / 8 列 93.7、`--route-tail-skip 8` 4 列 77.7 / 8 列 **123.6 tok/s**) に到達。残りの主律速は DDR4 側の非駐留エキスパート帯域および大バッチ時の NVFP4 `OMMA.SF.16864` テンソルコア MMA 化。

## 6. 使い方

```sh
cargo build --release -p server --features cuda
./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts \
    --expert-profile refs/basalt/data/profiles/hy4flash-42x512.prof \
    --context-len 262144 --kv int8 --route-tail-skip 8 --max-seqs 8
```

`--kv auto|fp8|int8|f16|f32` (`--kv-cache-dtype` エイリアス、既定 `auto`、262k は `--kv fp8` または `--kv int8` を指定)、`--spec N` (投機ドラフト数、既定 5、0 で無効)、`--no-suffix-draft`、`--decode-prefill-tokens` / `--decode-prefill-interval`、`--route-tail-skip R` / `--route-prior L` (lossy decode routing、既定 off)、
`--expert-slots N`、`--vram-reserve-mib`、`--no-stage-experts`、`--cpu-experts` / `--no-cpu-experts`、`--no-decode-pcie-split`、`--pin-experts`、
`LK_NO_PEER=1` (compute peer 無効)。CPU 参照は `--backend cpu`。
速度優先の推奨: `--host-experts --context-len 262144 --kv int8 --route-tail-skip 8`（品質わずかにトレード）。

## 7. 未対応 / 既知の制限

* vision (`vision/mmproj`) は読み込まない (DFly2 ドラフターは対応済み)。
* KV は 656 B/row ブロック 128・2 の冪スケール E4M3 (`--kv fp8`, Basalt `--kv fp8` 互換・CPU FP32 参照検証済み)・grouped-64 int8 (`--kv int8`)・FP16・FP32 に対応済み。Basalt `v0.10.0` との 262K `--kv fp8` (`temp=1.0, top_p=0.95, reasoning_effort=max`, lossless) 7 ワークロード比較は [docs/basalt-comparison.md](basalt-comparison.md) §2.2 / §3.3 を参照。
* `--max-context` 1M は KV プール次第。CUDA では sparse indexer のプール更新・TC Q16 スコアリング・top-k・セル展開まで GPU 常駐化済み（21.6k prefill で **857.7 tok/s** 維持）。
* ルーティングの softmax モード (`expert_gating_func = 1`) は実装済みだが実パックでは未検証。
* compute peer は P2P が有効な 2 GPU 構成で動作。単一 GPU / P2P 不可の場合は自動的にローカルティアへフォールバック。
