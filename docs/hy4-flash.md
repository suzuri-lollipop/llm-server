# Hy4-flash (`hy4flash`) — Basalt パックの並列推論実装

Tencent Hy4-flash を Basalt 配布の `.basalt` パック (`jesdga/Hy4-flash-NVFP4`, 148.5 GiB) から読み、
本エンジンの High-Throughput エンジン (継続的バッチング) で動かす実装です。2026-12-15 時点 (262,144 コンテキスト + grouped-64 int8 MLA KV 対応済み) の状態を示します。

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

* dense 重み (Q8_0 + F32 + BF16 head): 約 11 GiB 常駐 (GPU0)。grouped-64 symmetric int8 MLA KV (`--kv int8`) により **262,144 コンテキストを約 2.23 GiB** (`kv_est_gib=2.23`) で収容。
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

| 項目 | 従来 (lossless / tail-skip 8) | **最適化後 (lossless)** | **最適化後 (`--route-tail-skip 8`)** |
| :-- | :-- | :-- | :-- |
| decode, 1 ストリーム (**262k + `--kv int8`**) | — | — | **53.62 tok/s** (262k int8 MLA KV 最適化後; 4,657 tok live sparse decode **~45.8 tok/s**; コールド HTTP 初回 128 tok ~42.7 tok/s, accept 60–63%, tier hit 82.2%) |
| decode, 1 ストリーム (8k FP32 KV, 128 tok 平均) | 26.5 tok/s / ~27.6 tok/s | **39.8 tok/s** (36.7–42.9, **+50%**) | **48.0 tok/s** (45.7–50.3, **+74%**) |
| decode, 4 ストリーム (4×96 tok) | 集計 35.1 tok/s (9.8/req) | **集計 60.5 tok/s** (17.1/req, **+72%**) | **集計 77.7 tok/s** (22.2/req, **+121%**) |
| decode, 8 ストリーム (8×96 tok) | 集計 61.5 tok/s (8.2/req) / 77.6 | **集計 93.7 tok/s** (12.8/req, **+52%**) | **集計 123.6 tok/s** (17.3/req, **+59%**) |
| TTFT (プロンプト 39–40 tok) | ~800 ms | **358–393 ms** | **364–438 ms** |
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

### 検証ゲート

* `scripts/ci.sh`: fmt / clippy `-D warnings` / 全 workspace テスト (32/32 CUDA 単体テスト、4/4 `kernels-c`、2/2 `models` 含む) / `verify sched` (`0.000e0`) / `verify check` (8.345e-6) / `verify cross` (8.106e-6) — **ALL GATES PASSED**。
* 量子化モデル群 (`BF16`, `Q2_K`〜`Q8_0`, `Q4_0`, 合成 MoE, 合成 Qwen4) および実モデル Qwen4-35B-A3B (`1.431e-5`) の `verify cross` すべて PASS、argmax 不一致 0。
* `peer_compute_moe_matches_local` / `tiled_moe_all_m` (`m=1..20`): `maxdiff = 0.000e0`。`half2_moe_matches_fp32` (`m=1..12`): 相対 `< 8.12e-4`。`numa_cpu_expert_matches_gpu` (`m=1..12`): 相対 RMSE `< 9.2e-3`。`hy4_fused_pre_post_and_mul_sigmoid_match_cpu` / `linears_q8_and_q4_multi_m_match_cpu` / `argmax_linear_q8_matches_exact`: 全 PASS。
* 実パック出力は Basalt greedy と一致 ("The user is asking for the capital of France ... The capital of France is Paris")。

### Basalt lossy decode routing の採用 (`docs/p2p.md` と併読)

decode 窓限定で「わずかな精度と引き換えに miss エキスパートを大幅削減」する 2 つの opt-in ルーティングを実装:

* `--route-tail-skip R` (`LK_ROUTE_TAIL_SKIP`): あるエキスパートが GPU 非駐留で、かつ窓内でそのエキスパートを
  名指す全エントリがルーター重み順位 R 以下（0 始まり、top-k 中）ならスキップ（重み 0）。top-16 なら R=8〜15 が目安（`m*k ≤ 256` で decode / 投機検証に適用、prefill は厳密）。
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

`--kv auto|f32|f16|int8` (`--kv-cache-dtype` エイリアス、既定 `auto`、262k は `--kv int8` を指定)、`--spec N` (投機ドラフト数、既定 5、0 で無効)、`--no-suffix-draft`、`--decode-prefill-tokens` / `--decode-prefill-interval`、`--route-tail-skip R` / `--route-prior L` (lossy decode routing、既定 off)、
`--expert-slots N`、`--vram-reserve-mib`、`--no-stage-experts`、`--cpu-experts` / `--no-cpu-experts`、`--no-decode-pcie-split`、`--pin-experts`、
`LK_NO_PEER=1` (compute peer 無効)。CPU 参照は `--backend cpu`。
速度優先の推奨: `--host-experts --context-len 262144 --kv int8 --route-tail-skip 8`（品質わずかにトレード）。

## 7. 未対応 / 既知の制限

* vision (`vision/mmproj`) は読み込まない (DFly2 ドラフターは対応済み)。
* KV は grouped-64 int8 (`--kv int8`) / FP16 / FP32 に対応済み（Basalt の `--kv fp8` 相当の FP8 KV は未実装）。
* `--max-context` 1M は KV プール次第。indexer の選択はホスト側 (Rust、並列) で、prefill が長いとボトルネックになる。
* ルーティングの softmax モード (`expert_gating_func = 1`) は実装済みだが実パックでは未検証。
* compute peer は P2P が有効な 2 GPU 構成で動作。単一 GPU / P2P 不可の場合は自動的にローカルティアへフォールバック。
