# llm-server — 次世代 LLM 推論エンジン (Rust Core + C/C++・CUDA・ASM Kernels)

`docs/plan.md` の計画に基づく実装です。**Rust の安全なオーケストレーション層・C/C++/CUDA の計算カーネル層・AVX2 intrinsics / x86_64 インラインアセンブリ / Blackwell インライン PTX のホットスポット最適化層**の **3 層ハイブリッド構成** を採り、**共通 Base 層 (設定・モデル・KV・デバイス抽象) を単一系統に統一し、実行エンジンだけを単体向け (Low-Latency) と並列サービング向け (High-Throughput) の 2 系統に分離**した、外部 ML フレームワーク非依存の LLM 推論エンジンです。

支えになっている 4 本の柱:

1. **3 層ハイブリッド構成 (Rust + C/C++・CUDA + アセンブリ)** — 制御・スケジューリング・KV 管理は **Rust**、計算カーネルは薄い C ABI 経由の **C / C++ / CUDA**、プロファイラで特定した最内ホットスポットは **AVX2+FMA intrinsics / x86_64 インラインアセンブリ / Blackwell インライン PTX** で高速化します (`--no-c-kernels` で純 Rust 参照パスへ切り替えて A/B 比較可能)。
2. **純 Rust の CPU FP32 参照バックエンドを「物差し」にする** — 量子化・C/ASM・CUDA カーネル・スケジューラ変更は、すべて CPU 参照 (および llama.cpp オラクル) に対する **Logit 等価性テスト**を通過しなければマージできません。
3. **Base 統一 / Engine 分離** — ボトルネックが逆 (単体 = メモリ帯域・起動律速 / 並列 = 演算器・スケジューリング律速) なので、下位基盤は共有し、スケジューリング方針だけを分けます。
4. **モデルを後付けしても壊れない設計** — 統一コンストラクタ `(config, prefix)`、実行形態を知らない `forward()`、capability トレイト、プラグイン型 `ModelRegistry`。

## 現状 (この環境で実測)

| 項目 | 結果 |
| :-- | :-- |
| **実 Qwen4-35B-A3B on CUDA** (RTX PRO 4000 Blackwell 24 GB / Q8_0 dense + Q4_K experts 常駐 / `--context-len 262144 --kv int8`) | 非投機 **119.1 tok/s** (4K live QSA **108.7 tok/s**)、in-file `blk.40` MTP **261.4 tok/s** (`--spec 4`) / **282.8 tok/s** (`--spec 5`, 4K live QSA **257.6 tok/s**, 0 mismatches; コールド 32 tok 自然プロンプト 138〜152、HTTP ストリーミング ~191 tok/s)。CPU 参照との max logit 差 **1.43e-5** (FP32 KV) / **4.65e-3** (int8 KV 合成実次元) |
| 実 Qwen4-35B-A3B on CPU (Xeon E5-2699 v4 ×2, 44 物理コア, Q8_0) | decode **3.9 tok/s** (最適化前は 2.0) |
| **Hy4-flash 148.5 GiB (Basalt `.basalt` パック)** on CUDA (`--context-len 262144 --kv fp8` / `--kv int8`、継続的バッチング) | **`--kv fp8` (656 B) `temp=1.0, top_p=0.95, effort=max`, lossless, `runs=3` 中央値**: `--spec 5` Decode **42.18–57.03 tok/s** (vs Basalt v0.10.0 `peer` **45.81–52.21** / `split` **27.73–50.66**, `0.88x–1.09x`)・Prefill **385.3–1,043.2 tok/s** (**0–4k は全 6 負荷勝利 `1.20x–2.44x` / TTFT `1.19x–2.47x` 高速**、`15/21` 指標勝利; `--spec 0`: Decode **36.21–40.87** / Prefill **410.0–1,053.4**、[`docs/basalt-comparison.md`](docs/basalt-comparison.md) §2.2 / §3.3) ・ 既存 `--kv int8`: 1 列 **53.62 tok/s** (`--route-tail-skip 8`) / lossless (`--stage-engram`) **51.55–52.12 tok/s** (`>4k` live sparse **63.72 tok/s**) ・ 4 列 lossless **84.12** / tail-skip **110.9** ・ 8 列 lossless **113.75–114.75** / tail-skip **167.3 tok/s** ([docs/hy4-flash.md](docs/hy4-flash.md) §5) |
| **DeepSeek-V4.1-Flash-1214 (`314.67 GiB` `.basalt` v8 `STQ-2.7bpw`)** (`--context-len 1048576 --kv fp4`, `temp=1.0, top_p=0.95`, lossless, `runs=3` 中央値, 2× RTX PRO 4000 Blackwell + Dual Xeon) | **`--spec 5` (DSpark) で Basalt v0.10.0 `max(peer, split)` に対し全 7 負荷・21/21 指標勝利**: Decode **25.05–29.93 tok/s** (`1.09x–1.26x`) / TTFT **1,802–12,757 ms** (`1.28x–1.93x` 高速) / 16k Prefill **1,346.4 tok/s** (`1.39x`, `--spec 0`: **1,399.4 tok/s / 27.46 tok/s**)。`2,557` VRAM スロット (`--spec 0`: `2,777`), `tier hit rate 80.1%`, `O_DIRECT` Engram, `DS-11` Causal SWA Cone (`0.000e0` CPU / `8.345e-7` CUDA) — [docs/basalt-comparison.md](docs/basalt-comparison.md) §2.3 / [docs/ir/05-deepseek41.md](docs/ir/05-deepseek41.md) §7 |
| 合成 MoE (256 tok prefill + 32 tok decode) | CUDA **785 tok/s** decode / **14.3k tok/s** prefill vs CPU 56 tok/s |
| サービング | OpenAI 互換 + Anthropic 互換、SSE ストリーミング動作 |
| 性能目標 | RTX PRO 4000 1 枚で **300 tok/s** ([docs/perf.md](docs/perf.md)) |

## クイックスタート

```bash
# ビルド (nvcc があれば CUDA カーネルを自動ビルド、なければスタブ)
cargo build --release
cargo build --release -p server -p verify -p bench --features cuda   # CUDA 有効化

# CPU で 1 モデル立ち上げてみる
./target/release/llm-server --model models/stories260K-Q4_K_M.gguf --port 8080

curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'

# 実モデル (Unsloth GGUF。分割ファイルは先頭シャードを指定 — docs/models.md)
./target/release/llm-server --model models/qwen4-35b-a3b-gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --port 8080
# 24 GB GPU: experts を Q4_K に再量子化して常駐、262k + int8 KV + in-file MTP (docs/perf.md §2)
./target/release/llm-server --model models/qwen4-35b-a3b-gguf/Q8_0-q4k-experts/Qwen4-35B-A3B-Q8_0Q4K-00001-of-00002.gguf \
    --backend cuda --context-len 262144 --kv int8 --port 8080
# Qwen4-35B-A3B (Basalt NVFP4 パック 32 GiB): 262k + int8 KV + NVFP4 ExpertTier + 0-VRAM SuffixDrafter
./target/release/llm-server --model models/Qwen4-35B-A3B-NVFP4.basalt --backend cuda --host-experts \
    --context-len 262144 --kv int8 --max-seqs 1 --kv-blocks 16384 --decode-prefill-tokens 16 --port 8080

# Hy4-flash (Basalt パック 148.5 GiB): 262k + 656 B fp8 / int8 MLA KV + ホットティア + NUMA CPU ティア (docs/hy4-flash.md)
# バックグラウンド pin (`--bg-pin-experts`) やページキャッシュ汚染を抑える `--ple-io direct` も指定可能
./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts \
    --context-len 262144 --kv fp8 --route-tail-skip 0 --pin-experts \
    --expert-profile refs/basalt/data/profiles/hy4flash-42x512.prof --port 8080 --max-seqs 1

# DeepSeek-V4.1-Flash (GGUF 分割シャード / Basalt v5・v8 STQ パック、3 階層オフロード + .prof 記録)
./target/release/llm-server --model models/DeepSeek-V4.1-Flash-1214-STQ-2.7bpw.basalt --backend cuda --host-experts \
    --ram-reserve-mib 4096 --record-expert-profile data/profiles/deepseek41-1214.prof --port 8080

# 数値検証ゲート
./target/release/verify sched --model models/stories260K-f32.gguf   # スケジューラ不変性 (必須)
./target/release/verify check --model model.gguf --oracle-dir refs/llama.cpp   # llama.cpp と比較
./target/release/verify cross --model model.gguf                    # CUDA vs CPU FP32
```

開発時に回すコマンド一覧・変更手順・はまりどころは **[AGENTS.md](AGENTS.md)** にまとめています。

---

## アーキテクチャ

### 層構成

| 層 | 統一 / 分離 | 実装 |
| :-- | :-- | :-- |
| **Core / Base 層** | **完全統一** | `crates/engine-core` — `EngineConfig` (単一設定オブジェクト)、`ComputeBackend` (デバイス抽象)、`CausalLM` + capability トレイト、`ModelRegistry`、`SequenceRequest`。モデルフォーマット知識もデバイス知識も一切持たない |
| **入出力層** | 統一 | `crates/gguf` (GGUF v3 パーサ/ライタ/逆量子化/分割ファイル)、`crates/basalt` (`.basalt` v2 パック リーダ)、`crates/tokenizer` (トークナイザ + Jinja) |
| **Kernel 層** | **共通ライブラリ内のディスパッチ分離** | `crates/backend-cpu` (純 Rust FP32 参照)、`crates/kernels-c` (C/AVX2 量子化 GEMV)、`crates/backend-cuda` (CUDA カーネル + CUDA Graph)。トークン数 $M$ と `KernelDispatchProfile` で **Decode 用 GEMV / 融合カーネル** と **Prefill・Batch 用タイル GEMM / grouped GEMM** を切替 |
| **Engine A: Low-Latency** | 分離 (単体・エッジ特化) | `crates/engines/src/low_latency.rs` — 同期最小の 1 シーケンスループ、n-gram 投機的デコード、モデルホットスワップ (`swap_model`) |
| **Engine B: High-Throughput** | 分離 (並列サービング特化) | `crates/engines/src/high_throughput.rs` + `crates/scheduler` + `crates/kv-cache` — Chunked Prefill (decode 優先・予算分離)、Overlap Scheduler、Paged KV + Radix プレフィックスキャッシュ、RECOMPUTE プリエンプション |
| **サービング層** | 共通 | `crates/server` — OpenAI / Anthropic 互換 HTTP API + SSE |
| **検証・計測** | 共通 | `crates/verify` (f64 参照、llama.cpp オラクル、CUDA⇄CPU、スケジューラ不変性)、`crates/bench` (TTFT / tok/s、インターリーブ A/B + Welch t 検定) |

### 3 層ハイブリッド構成 (言語の使い分け)

Rust / C・C++ / アセンブリの単一選択ではなく、責務ごとに 3 層で使い分けています。

1. **オーケストレーション・ランタイム層 (Rust)** — API サーバ、トークナイザ、スケジューラ、KV ページ管理、重みローダ、MoE オフロード制御。データ競合をコンパイル時に排除し、単一バイナリで配布できるため。
2. **計算カーネル層 (C / C++ / CUDA)** — 推論速度の大半は行列演算とメモリアクセスの品質で決まるため、カーネルは C/C++/CUDA で書き、Rust からは**薄い C ABI** (FFI) 経由で呼ぶ。境界は `crates/kernels-c` と `crates/backend-cuda/build.rs`。
3. **ホットスポット最適化層 (AVX2+FMA intrinsics / x86_64 インラインアセンブリ / インライン PTX)** — プロファイラでボトルネックと判明した最内ループのみ (`lk_dot_f32` の 4-acc AVX2+FMA インラインアセンブリ、L1 タイル化 NVFP4 Q8_0 活性量子化 MoE、AVX2 `Q5_K`/`Q6_K` GEMV、Engram E4M3 先読み LUT ギャザー、CUDA 側 Blackwell ネイティブ FP4 `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale` (`OMMA.SF`) / `cvt.rn.f16x2.e2m1x2` / `cp.async.bulk.prefetch.L2.global` インライン PTX)。エンジン全体をアセンブリで書くと新モデル追従で破綻するため、適用範囲を意図的に絞っています。

### 1 リクエストの一生

```
HTTP (crates/server/src/http.rs)
  → チャットテンプレート適用 → トークン列 (crates/tokenizer)
  → SequenceRequest (engine-core)
  → Scheduler: decode 優先で予算を詰め、残余だけで prefill を chunk 化 (crates/scheduler)
  → Engine ループ (low_latency / high_throughput)
  → Model::forward(input_ids, positions, &ForwardContext)   ← モデルは実行形態を知らない
  → ComputeBackend 演算 (engine-core::backend)
      ├─ CPU 参照 (FP32 / packed GEMV)
      └─ CUDA (graph replay, Q8_0/Q4_K/NVFP4 GEMV, タイル GEMM, paged attention) → kernels-c / .cu
  → KV 書き込みは ForwardStream 上で直列化 (crates/engines/src/stream.rs)
  → サンプリング (CPU argmax / デバイス側 Gumbel-max) → SSE で出力
```

### モデル後付けを壊さない 4 原則

| 原則 | 実装箇所 |
| :-- | :-- |
| **統一コンストラクタ** `(config: &EngineConfig, prefix: &str)` — 機能追加で既存モデルのシグネチャを壊さない。層別非均一量子化も `layer_quant_policy` で解決 | `engine-core/src/config.rs`、`models/src/lib.rs` |
| **モデルは実行形態を知らない** — `forward()` はフラット化された `input_ids` / `positions` と不透明な `ForwardContext` のみを受け取る。1 つのモデル実装が A/B 両エンジンで動く | `engine-core/src/model.rs`、`backend.rs` |
| **Capability トレイト分離** — 必須は最小の `CausalLM` のみ。`SupportsMoE` / `SupportsMTP` / `SupportsRecurrentState` / `SupportsVision` / `supports_dfly2` は後付け | `engine-core/src/model.rs` |
| **プラグイン型 `ModelRegistry`** — アーキテクチャ名 → ファクトリ。エンジン本体に `match` を増やさず新モデルを登録 | `engine-core/src/registry.rs`、`models::register_all` |

### 重点 3 課題に対する解 (設計の由来)

* **課題① 推論中の新規プロンプトで Tail ITL が悪化する**
  * **デコード最優先のトークン予算スケジューラ** — 1 ステップの総予算 `max_num_batched_tokens` を decode で埋め、**残余だけで** prefill を自動分割して同じステップに混在させる。
  * **予算の分離 + decode 共存時 prefill 制御** — `max_prefill_tokens` (バッチ全体) と `per_request_chunk_cap` (1 リクエスト) を別パラメータにしてバッチが 1 に潰れるのを防ぎ、さらに decode 共存ステップ専用の `decode_prefill_tokens` (`--decode-prefill-tokens`) と挿入間隔 `decode_prefill_interval` (`--decode-prefill-interval`) で、大型 MoE (`--host-experts`) へのプロンプト投入時に既存デコードが 1〜2 秒停止するスパイクを除去しつつ、単独 prefill はフルチャンクで高速に保つ。既定値は `SchedulerConfig::local_default` (4096 / 3072 / 1024 / decode 共存 256・`--host-experts` 既定 16 / 間隔 1 / max_num_seqs 32 / block_size 16)。
  * **Overlap Scheduler** — ステップ $N$ の GPU 実行中に $N+1$ のバッチ編成と $N-1$ の後処理を CPU で先行実行。
  * **競合防止の設計制約 (不変条件)** — KV キャッシュとリカレント状態のデータ操作・スナップショットは**すべて Forward ストリーム上に直列化**する。overlap してよいのは *enqueue* まで (`engines/src/stream.rs`)。
  * **PD 分離の拡張口** — `KVConnector` trait + `NoopKVConnector` をスケジューラ境界に予約 (単一ノードでは no-op)。
* **課題② Prefill が遅い**
  * トークン数が閾値を超えたら decode 用 GEMV ではなく**タイル GEMM (テンソルコア)** へ自動切替 (`Q8_0` `m ≥ 7` / `m == 6 && k ≥ 8192`、`PackedQ8R` `m ≥ 12`、`Q4_K` `m ≥ 9`、`Q4_0` `m ≥ 32`、`NVFP4` 等 `m ≥ 16`。`LK_NO_TC_GEMM` / `LK_NO_TC_PREFILL` で無効化して A/B 比較可能)。Attention 側も Blackwell Tensor Core FlashMLA-Prefill (`k_mla_attention_tc_mh16`) と GQA TC FlashAttention (`k_flash_attn_prefill_tc<0|1|2|3>`) を実装済み (Unabsorbed SWA FlashAttention 等は継続最適化)。
  * **Ragged tensor** — バッチ内全トークンを長さ `[total_tokens]` の 1 次元に詰め、パディング FLOPs をゼロに (`cu_seqlens_q`)。
  * **Radix 木でプレフィックス KV を再利用** — ヒットした接頭辞の prefill 計算自体を飛ばす (`kv-cache/src/radix.rs`)。
* **課題③ 並列スループットが落ちる**
  * **プロセス分離** — API 処理 (tokio) と推論ループ (engine thread) を分け、HTTP/トークナイズの CPU 負荷が GPU 実行を阻害しない (`server/src/engine_thread.rs`)。
  * **Paged KV + RECOMPUTE プリエンプション** — メモリ枯渇時は CPU スワップではなく再計算を既定に (`PreemptionMode::Recompute`、`Swap` は予約)。
  * **CUDA Graph 再生** — デコードステップをグラフ化して launch-bound を解消 (`backend-cuda/src/graph.rs`)。

---

## クレート一覧

| crate | 役割 |
| :-- | :-- |
| `engine-core` | 共通 Base 層: `EngineConfig`、`ComputeBackend`、`CausalLM` + 能力トレイト、`ModelRegistry`、`SequenceRequest` |
| `gguf` | GGUF v3 パーサ / ライタ / 逆量子化 (`dequant_oracle` 23 種: F16/BF16, Q4_0〜Q8_0, Q2_K〜Q6_K, IQ1〜IQ4, MXFP4, NVFP4, E4M3; + F32/MXFP8/STQ 等) / 分割ファイル / `hy4`・`deepseek41` 設定 |
| `basalt` | `.basalt` v2 コンテナ (Hy4-flash パック) のリーダ: セクション / meta / dense.index / experts.layout、ゼロコピー重み、エキスパートと Engram の RAM staging |
| `backend-cpu` | 純 Rust CPU FP32 参照バックエンド (paged attention、packed GEMV、AVX2 カーネル呼出、argmax / temperature / top-p / top-k サンプリング) |
| `kernels-c` | C/AVX2+FMA・x86_64 インライン ASM カーネル (Q8_0 / Q4_0 / Q4_K / NVFP4 GEMV・MoE、FP32 4-acc dot、Engram E4M3 先読み LUT ギャザー) — Rust⇄C/ASM の FFI 境界 |
| `backend-cuda` | nvcc でビルドする CUDA カーネル (decode GEMV、タイル GEMM、paged/MLA attention、Qwen4 & Hy4 の層、MoE 融合、エキスパートティア、P2P ピア計算) を C ABI で呼ぶ |
| `kv-cache` | 参照カウントのブロックプール、ブロックテーブル、Radix プレフィックスキャッシュ |
| `scheduler` | Chunked Prefill (decode 優先・予算分離)、RECOMPUTE プリエンプション、`KVConnector` |
| `engines` | Engine A `LowLatencyEngine` (n-gram 投機、ホットスワップ) / Engine B `HighThroughputEngine` + `ForwardStream` (overlap) |
| `models` | Llama / Qwen3 系 dense、Qwen3-MoE / Qwen2-MoE、Qwen4 (`qwen4exp`)、Hy4-flash (`hy4flash`)、DeepSeek-V4.1 (`deepseek41`)、DFly2 / DSpark ドラフター、統一コンストラクタ |
| `llm-tokenizer` | GGUF (`gpt2` / `llama` / `spm`)・`tokenizer.json` からのトークナイザ、Jinja チャットテンプレート (tools / thinking 対応、dialect 判定、非信頼テキスト無害化) |
| `server` | OpenAI 互換 (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) と Anthropic 互換 (`/v1/messages`)、`/health`, `/metrics`, `/slots`, `/v1/meminfo`、SSE、思考・ツール呼び出し (Hy4 / XML / JSON / DSML) 増分パース、画像入力 (`--mmproj` / `.basalt` Vision) |
| `verify` | 数値検証ハーネス (f64 参照、llama.cpp オラクル、CUDA⇄CPU、スケジューラ不変性、合成モデル生成) |
| `bench` | TTFT / prefill / decode tok/s、インターリーブ A/B 比較 (Welch t 検定) |

## 対応モデルとフォーマット

| 種別 | アーキテクチャ名 (GGUF `general.architecture`) | 状態 |
| :-- | :-- | :-- |
| Dense | `llama` `qwen2` `qwen3` `mistral` `mistral3` `smollm3` `granite` `olmo2` | CPU / CUDA 動作 |
| MoE | `qwen2moe` `qwen3moe` `mixtral` `phimoe` `granite_moe` | CPU / CUDA 動作 |
| Qwen4 | `qwen4exp` / `qwen4` (hyper-connections、gated DeltaNet、gated attention + QSA sparse indexer、PLE n-gram 埋め込み、MoE + 共有エキスパート、in-file `blk.40` MTP) | GGUF (合成 + 実モデルでオラクル一致、CUDA 262k + int8 KV + MTP) および `.basalt` v2 パック (`Qwen4-35B-A3B-NVFP4.basalt` / `Qwen3.8-Flash-Next-Basalt`: NVFP4 `ExpertTier` + `dense_i8`/`head_i8`/`hc_fp8` + `IQ4_NL` PLE + `SuffixDrafter`) 対応 |
| Hy4-flash | `hy4flash` / `hy_v4_flash` (恒等 hyper-connections、吸収 MLA + sink + fp8/int8 KV、sparse / sliding-window 層、Engram、潜在 MoE 512 専門家、DFly2 ドラフター、ViT 画像入力 + 3D M-RoPE) | 合成 GGUF は llama.cpp と bit 級一致。実パックは `.basalt` から CUDA 262k で継続バッチング |
| DeepSeek-V4.1 | `deepseek41` (`dspark` ドラフター含む。MLA + 512 エキスパート MoE / STQ `PAIR1`・`MXFP4`・`IQ*` + `MXFP8` Engram + `fp4` 圧縮 KV) | GGUF / `.basalt` v2 (3 階層 SSD オフロード対応)。合成モデルで llama.cpp オラクル & 3 階層 CUDA⇄CPU 一致 |
| フォーマット | GGUF v3 (単一 / 分割シャード)、`.basalt` v2 パック | HF Safetensors は未対応 (数値参照は llama.cpp / f64) |

---

## サーバの使い方

### 起動オプション (主要)

| 分類 | フラグ |
| :-- | :-- |
| モデル | `--model <gguf\|.basalt>`、`--tokenizer <HF dir>`、`--chat-template <jinja>`、`--mmproj <gguf>` (外付け Vision プロジェクタ)、`--allow-remote-image-urls` (既定 off、SSRF 防御のため opt-in) |
| バックエンド | `--backend cpu\|cuda`、`--device N`、`--threads N` (rayon)、`--no-c-kernels` (CPU/ホスト側 C・AVX2・ASM カーネル無効)、`--f32-weights` |
| KV / スケジューラ | `--kv auto\|fp4\|fp8\|int8\|f16\|f32` (`--kv-cache-dtype` エイリアス)、`--kv-blocks`、`--block-size`、`--context-len`、`--max-seqs`、`--max-batched-tokens`、`--max-prefill-tokens`、`--chunk-cap`、`--decode-prefill-tokens`、`--decode-prefill-interval`、`--overlap` (既定 on) / `--no-overlap` |
| 投機的デコード | `--spec N` (`.basalt` の DFly2 / DSpark は既定 5、Qwen4 in-file `blk.40` MTP は既定 4、0 で無効)、`--no-suffix-draft` (3-gram `SuffixDrafter` 無効)、`--dspark <gguf>`、`--draft-experts N` (既定 32、0 で全 128)、`--dspark-profile <file.prof>` |
| MoE / Hy4 / DeepSeek41 (CUDA) | `--host-experts`、`--cpu-experts` / `--no-cpu-experts`、`--no-decode-pcie-split`、`--expert-slots`、`--vram-reserve-mib` (既定 1536)、`--ram-reserve-mib` (既定 4096)、`--expert-profile <file.prof>`、`--record-expert-profile <file.prof>`、`--no-stage-experts`、`--pin-experts`、`--stage-engram` / `--no-warm-engram` |
| 損失的ルーティング | `--route-tail-skip R` (既定 0)、`--route-prior L` (既定 0) — 既定は品質優先。速度優先の構成例は [docs/hy4-flash.md](docs/hy4-flash.md) §6 |
| ネットワーク | `--host 127.0.0.1`、`--port 8080` |

### API

* `POST /v1/chat/completions` — `messages`、`temperature`、`top_p`、`top_k`、`max_tokens` / `max_completion_tokens`、`stop` (文字列 / 配列)、`seed`、`stream`、`tools` / `tool_choice`、`enable_thinking` / `reasoning_effort` / `chat_template_kwargs`
* `POST /v1/completions` — `prompt` (文字列 / 配列)、同上のサンプリング指定 (ツール指定・解析なしの素のストリーム)
* `POST /v1/messages` — Anthropic 形式 (`system`、`messages`、`max_tokens` 必須、`stop_sequences`、`temperature` / `top_p` / `top_k`、`tools` / `tool_choice`、`thinking`、`reasoning_effort`、`stream`)
* `GET /v1/models` (`context_length`・`vision`・対応モデルでは `supported_reasoning_efforts` を公開)、`GET /health` (エンジン生存監視、停止時 503)、`GET /metrics` (スケジューラ設定・実行統計・履歴 JSON)、`GET /slots` (スロット別の状態と `tok/s`)、`GET /v1/meminfo` (ホスト RAM・GPU VRAM・Tier 詳細)

### ツール呼び出しと思考 (reasoning) の分離

モデルのチャットテンプレートを走査して構文 dialect を判定し (`llm-tokenizer` の `chat_dialect()`)、生成テキストを**増分パース**して思考・回答・ツール呼び出しに割り振ります (`server/src/output_parser.rs`。クリーンルーム実装のステートマシンで、タグがチャンク境界で割れていても保持戻しで吸収する)。

| dialect | 思考タグ | ツール呼び出し |
| :-- | :-- | :-- |
| Hy4-flash | `<think:opensource>` … `</think:opensource>` (サフィックスはテンプレートから抽出) | `<tool_calls:opensource><tool_call:opensource>名前<arg_key:opensource>…<arg_value:opensource>…` |
| 標準 (Qwen4 / Qwen3 / DeepSeek ほか) | `<think>` … `</think>`、`<\|channel>thought` … `<channel\|>` | `<tool_call><function=名前><parameter=…>` XML、`<｜DSML｜invoke ...>`、または JSON |

* OpenAI 系: 応答に `message.reasoning_content` と `message.tool_calls` を返し、ツールが出たら `finish_reason` は `tool_calls`。ストリームでは `delta.reasoning_content` と索引付き `delta.tool_calls`。
* Anthropic 系: `thinking` / `text` / `tool_use` の content block として出し分け、ストリームでは `thinking_delta` / `text_delta` / `input_json_delta`。
* 引数はリクエストの `tools` スキーマで型付けする (スキーマが `string` の `"12345"` は文字列のまま)。
* `tool_choice: "none"` はテンプレートにツールを渡さない。`enable_thinking: false` は dialect に応じて `reasoning_effort=no_think` (Hy4) / `enable_thinking=false` (標準) へ変換する。
* 未対応の組み合わせは黙って近似しない — パースできない断片はそのまま content に出す。

SSE ストリーミングは両方の形式で動作します。既定で `127.0.0.1` にバインドし、**認証はありません** (ローカル / 信頼できるネットワーク専用。`--host 0.0.0.0` を張るなら自分の方で守ってください)。HTTP の `top_k` / `top_p` はエンジン側の `SamplingParams` にそのまま渡り、サンプリング順序は `top_k` → 温度 → `top_p` → 多項抽出 (GPU のバッチサンプラも同じ順序・同じタイブレークで、`cargo test -p backend-cuda` の `gpu_batch_sampler_matches_exact_distributions_and_edge_cases` が CPU 参照と突き合わせる)。

## 数値検証ゲート

`verify` サブコマンド。`--tolerance` 既定値は `PACKED_TOLERANCE = 5e-3` で、実測はいつもこの数桁下です。

| コマンド | 何を検査するか |
| :-- | :-- |
| `verify sched --model M` | **スケジューラ不変性** — chunked / batch / preemption / prefix 共有が full prefill と bit-identical か |
| `verify check --model M [--oracle-dir refs/llama.cpp]` | llama.cpp オラクルとの greedy トークン列 / logit 差 |
| `verify cross --model M` | CUDA バックエンド vs CPU FP32 参照 (同一重み) |
| `verify inspect --model M` | 設定とテンソルの棚卸し (ロード可否の切り分け) |
| `verify gen --quantize` | 合成 dense / MoE / Qwen4 テストモデル生成 (+ `llama-quantize` で Q4_K_M/Q5_K_M/Q6_K/Q8_0) |
| `verify build-oracle` | `tools/oracle/*.c` を libllama にリンクしてオラクルバイナリを構築 |

単体テスト: `crates/verify/tests/{reference,review_regressions,speculative,hy4_oracle,qwen4_bisect}.rs`、`crates/gguf/tests/dequant_oracle.rs`。`qwen4_bisect` はオラクル実行のため `--ignored` 付きで回します。

### 検証結果 (この環境で実測)

| ゲート | 結果 |
| :-- | :-- |
| 逆量子化 23 種 vs ggml `dequantize_row_*` (`dequant_oracle`) | 最大相対誤差 **0** |
| 単一トークン logits vs 独立 f64 参照 | 最大誤差 **4.6e-6** |
| greedy トークン列 vs llama.cpp (11 量子化 + 合成 dense/MoE × F32/Q4_K_M/Q6_K/Q8_0) | 全ステップ **argmax 一致** |
| DeepSeek-V4.1 (`deepseek41`) vs llama.cpp & 3 階層 CUDA⇄CPU | `2tok/24tok F32` **2.6e-6 / 1.9e-6**、3 階層 vs full GPU **0.000e0** (bit-identical)、STQ `PAIR1` **1.33e-4**、`argmax_mm=0` |
| Qwen4 (`qwen4exp`) vs llama.cpp (合成モデル) | 多層構成でも max logit 差 ~2.5e-4、argmax 全一致 (`docs/review/REVIEW.md` で decay 順序バグを修正済み) |
| CUDA (GEMV / GEMM / paged attention, packed Q8_0/Q4_0/Q4_K) vs CPU FP32 | 最大 logit 誤差 **3e-6** |
| chunked prefill / バッチ / プリエンプション / prefix 共有 vs full prefill | **bit-identical** |
| 投機的デコード (n-gram / DFly2 / Qwen4 in-file MTP) vs greedy | 出力トークン列は greedy と一致 (EOS 混入バグは `docs/review/REVIEW.md` で修正、DeltaNet/conv リカレント状態ロールバック CPU `0.000e0` / CUDA f32 `1.11e-6` / int8 `2.31e-3` を `speculative.rs` で回帰テスト化) |
| **実 Qwen4-35B-A3B** (Unsloth GGUF, CPU) | F16 重みで llama.cpp と max logit 差 **4.1e-4** (8 ステップ argmax 全一致)、`verify sched` bit-identical、トークナイザ完全一致、`/v1/chat/completions` で応答 (`docs/models.md` §7) |
| **実 Qwen4-35B-A3B on CUDA** (24 GB、Q4_K experts 常駐、262k + int8 KV + QSA + `blk.40` MTP) | `verify cross` **1.43e-5** (FP32 KV) / **4.65e-3** (int8 KV 合成実次元)、QSA INT8 プール 2048/2048 完全一致、非投機 **119.1 tok/s** / MTP **261.4 tok/s** (`--spec 4`) / **282.8 tok/s** (`--spec 5`) / 4K live QSA **257.6 tok/s** (すべて `--verify-spec` 0 mismatches) |
| **Hy4-flash (合成 `hy_v4_flash` GGUF, 全部品)** vs llama.cpp | max logit 差 **2.7e-7** (F32)、argmax 全一致。NVFP4 / E4M3 逆量子化は ggml と bit-exact。CUDA vs CPU **3.3e-7**。実パックは CUDA で Basalt (同一重み) の出力と一致 |

## ベンチマークとプロファイル

```bash
./target/release/bench run --model model.gguf --backend cuda --context-len 262144 --kv int8 --spec 5 --verify-spec --prompt-tokens 512 --decode-tokens 256 [--prompt-text "..." | --prompt-preset conversation|prose|structured] [--json]
./target/release/bench compare --model model.gguf --backend cuda --runs 7   # A/B インターリーブ + Welch t 検定
cargo run --release -p verify --example profile -- model.gguf 8 4           # 演算別内訳 (実モデル)
cargo run --release -p backend-cpu --example gbench -- 8192 2048 20 44      # GEMV マイクロベンチ
cargo run -p gguf --example dump -- model.gguf --tensors --shards           # GGUF メタデータ / テンソル / 分割
cargo run -p llm-tokenizer --example tokenize -- model.gguf                 # トークン ID (--template で Jinja)

# Basalt 対比表 (Decode / Prefill) の記録と docs/basalt-comparison.md 自動更新
python3 tools/bench/basalt_compare.py record-bench --model model.gguf --backend cuda --kv int8 --spec 5 --update-doc
python3 tools/bench/basalt_compare.py ab-http --model-key <key> --basalt-launch "<basalt cmd>" --ours-launch "<llm-server cmd>" --update-doc
```

> 速度に影響する改善を行った場合は、上記コマンド等で**各モデルの公式推奨サンプリングパラメータ (`temperature`, `top_p`, `min_p`, `top_k`, `min_k`)** を用いて実測し、[docs/basalt-comparison.md](docs/basalt-comparison.md) のモデル別 Decode / Prefill 比較表を同じ変更内で更新してください ([AGENTS.md](AGENTS.md) §1・§4.3)。`bench` および `basalt_compare.py` は既定で公式推奨値を自動適用します。

## 自己改善ループ (Phase 5)

```bash
SELF_IMPROVE_API_URL=http://127.0.0.1:8080/v1 SELF_IMPROVE_MODEL=your-model \
  python3 tools/self-improve/self_improve.py run --model model.gguf --backend cuda
```

`profile → generate (LLM がカーネルのパッチを生成) → gate (build / Logit 等価性 / インターリーブ A/B + Welch t 検定) → commit or revert`。ゲートを通らないパッチは自動で戻されます。

## 参照リポジトリとクリーンルーム方針 (gitignore)

`refs/` はコミットされません。設計上の参照は vLLM / SGLang / Strata / TensorRT-LLM / TensorRT-Edge-LLM / LiteRT-LM / infr / Pyxis / ExLlamaV3 / Kapitsa / Basalt / Project Maya で、**アルゴリズム仕様のみ**を `docs/ir/` にファイル単位で抽出しています (Basalt のルーティングプロファイル `refs/basalt/data/profiles/hy4flash-42x512.prof` はエキスパートティアの事前充填に使うためチェックアウトが必要)。llama.cpp は GGUF 形式とオラクル (数値の物差し) としてのみ使い、速度の比較対象にはしません。

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git refs/llama.cpp
cmake -B refs/llama.cpp/build -S refs/llama.cpp -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
  && cmake --build refs/llama.cpp/build --target llama llama-quantize -j
./target/release/verify build-oracle      # tools/oracle/*.c を libllama にリンク
```

## ドキュメントの読み方

| ファイル | 内容 |
| :-- | :-- |
| **README.md** (このファイル) | 概要・アーキテクチャ・使い方・実測状態 |
| **[AGENTS.md](AGENTS.md)** | 開発 (および AI エージェント) の作業手順、必須ゲート、規約、はまりどころ |
| [docs/plan.md](docs/plan.md) | 設計の由来となったバックエンド調査、フェーズ計画、設計確定用の初期スケッチ |
| [docs/ir/](docs/ir/README.md) | Phase 1 の解析仕様書 (クリーンルーム、コードコピーなし) |
| [docs/models.md](docs/models.md) | 実モデル対応計画とダウンロード手順、検証基準 |
| [docs/basalt-comparison.md](docs/basalt-comparison.md) | **Basalt vs llm-server モデル別 Decode / Prefill 性能対比表**（改善ごとに更新） |
| [docs/perf.md](docs/perf.md) | 300 tok/s へのマイルストーンと計測方法 |
| [docs/hy4-flash.md](docs/hy4-flash.md) | Hy4-flash / `.basalt` パックの実装・性能・制限 |
| [docs/p2p.md](docs/p2p.md) | GPU P2P が「有効に見えるのに壊れる」問題 (IOMMU / BAR1) と本エンジンの自動保護 |
| [docs/review/REVIEW.md](docs/review/REVIEW.md) | 初期コードレビュー報告 (実バグ修正と計画準拠チェック) |
| [docs/review/IMPROVEMENTS.md](docs/review/IMPROVEMENTS.md) | コードベース全体の改善点調査と Wave 1〜6 実装状況 |

## 未対応 / 残作業

* **HiCache (階層 KV)** — Radix のみ実装、`PreemptionMode::Swap` は明示拒否 (予約)。
* **Attention 残課題** — FlashMLA-TC (`k_mla_attention_tc_mh16`)・GQA TC FlashAttention (`k_flash_attn_prefill_tc`) は実装済み。Unabsorbed SWA FlashAttention (`D_qk=192, D_v=128`) 等が残課題。
* **Placeholder 先読み型の Overlap Scheduler** — ストリーム直列化までは実装済み、vLLM AsyncScheduler 相当の先読みは未実装。
* **AVX-512 / ARM NEON・SME** — AVX2 のみ。
* **外部 DFlash2 ドラフター (Safetensors)** — n-gram、`.basalt` の DFly2 / DSpark (`--dspark`)、Qwen4 in-file `blk.40` MTP (DeltaNet/conv ロールバック込み) は実装済み。RadixArk DFlash2 は Safetensors ローダと併せて未着手。
* **HF Safetensors ローダ**、**汎用画像入力** (`.basalt` / `--mmproj` の Hy4-flash ViT + 3D M-RoPE + OpenAI/Anthropic 画像 API は実装済み；汎用 GGUF `mmproj` や動画/音声は未着手)、**NVFP4 checkpoint の直接ロード**、**PD 分離**。

優先度順のフォローアップは [docs/review/REVIEW.md](docs/review/REVIEW.md) §5 と [docs/perf.md](docs/perf.md) §3 に従います。

## CI

`scripts/ci.sh` — `cargo fmt --check` → `cargo clippy --workspace --all-targets -- -D warnings` → `cargo test --workspace --release` → `verify sched` → (オラクルがあれば) `verify check` → (GPU があれば) `verify cross`。**このゲートを緑にするのがマージ条件**です。

## ライセンス

Apache License 2.0 ([LICENSE](LICENSE)) — `Copyright 2026 Suzuri Satou`。Cargo.toml の `[workspace.package] license = "Apache-2.0"` を全クレートが継承しています (SPDX: `Apache-2.0`。特許許諾条項を含むため、推論エンジンまわりの実装に安心な側へ振っています)。

* 参照した他実装 (vLLM / SGLang / Strata / TensorRT-LLM / LiteRT-LM / llama.cpp / ExLlamaV3 / Basalt など) からは**アルゴリズム仕様のみ**を抽出したクリーンルーム再実装で、コードのコピーは含みません ([docs/ir/README.md](docs/ir/README.md))。
* ただし以下は本リポジトリに含めず、元のライセンスに従います: `models/` のモデル重み・トークナイザ、`refs/` のチェックアウト (gitignore 済み)、`refs/basalt` のルーティングプロファイル。
