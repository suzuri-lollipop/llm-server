# llm-server — 次世代 LLM 推論エンジン統合実装

`docs/plan.md` の計画に基づく実装です。**共通 Base 層を統一し、単体（Low-Latency）と並列（High-Throughput）で実行エンジンを分離**した、Rust 製の LLM 推論エンジンです。外部 ML ライブラリに依存しない純 Rust の CPU FP32 参照バックエンドを基準に、C/AVX2・CUDA カーネルを薄い C ABI で接続し、**すべての最適化を Logit 等価性テストで検証**します。

## 構成

```
crates/
  engine-core   共通 Base 層: EngineConfig (単一設定), ComputeBackend trait, CausalLM + 能力 trait,
                ModelRegistry (プラグイン登録), SequenceRequest
  gguf          GGUF v3 のパーサ / ライタ / 逆量子化 (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K〜Q6_K) と分割ファイル
  backend-cpu   純 Rust CPU FP32 参照バックエンド (paged attention, packed GEMV, AVX2 カーネル呼出)
  kernels-c     C/AVX2 量子化 GEMV (Q8_0 / Q4_0 / Q4_K) — Rust⇄C の FFI 境界
  backend-cuda  nvcc でビルドする CUDA カーネル (decode GEMV, タイル GEMM, paged attention, Qwen4 の層:
                head_dim 256 attention, DeltaNet, hyper-connection, PLE, fused MoE) を C ABI で呼ぶ
  kv-cache      ブロックプール (参照カウント), ブロックテーブル, Radix プレフィックスキャッシュ
  scheduler     Chunked Prefill (decode 優先, 予算分離), RECOMPUTE プリエンプション, KVConnector (no-op)
  engines       Engine A: LowLatencyEngine (n-gram 投機的デコード, ホットスワップ)
                Engine B: HighThroughputEngine + ForwardStream (overlap scheduler)
  basalt        `.basalt` v2 コンテナ (Basalt の Hy4-flash パック) のリーダ: セクション / meta / dense.index / experts.layout、
                ゼロコピーの重み、エキスパートと Engram テーブルの RAM staging
  models        Llama / Qwen3 系 dense, Qwen3-MoE / Qwen2-MoE, Hy4-flash (`hy4flash`: 恒等 hyper-connections, 吸収 MLA + sink,
                pooled indexer の sparse 層 / sliding-window 層, Engram, 潜在 MoE 512 専門家; docs/hy4-flash.md), Qwen4 (`qwen4exp`: hyper-connections, gated DeltaNet,
                gated attention, PLE n-gram 埋め込み, MoE + 共有エキスパート), 統一コンストラクタ (config, prefix)
  llm-tokenizer GGUF / tokenizer.json からのトークナイザ, Jinja チャットテンプレート
  server        OpenAI 互換 (/v1/chat/completions, /v1/completions, /v1/models) と
                Anthropic 互換 (/v1/messages) の HTTP API (SSE ストリーミング)
  verify        数値検証ハーネス (f64 参照, llama.cpp オラクル, CUDA⇄CPU, スケジューラ不変性)
  bench         TTFT / prefill / decode tok/s、インターリーブ A/B 比較 (Welch t 検定)
docs/plan.md    設計・開発計画 / docs/models.md 実モデル対応計画 / docs/perf.md 性能目標 (RTX PRO 4000 で 300 tok/s)
docs/ir/        Phase 1 の解析仕様書 (クリーンルーム、コードコピーなし)
tools/          オラクル (llama.cpp とリンクする参照バイナリ), 自己改善ループ (Phase 5)
```

## クイックスタート

```bash
# ビルド (CUDA カーネルは nvcc があれば自動でビルド、なければスタブ)
cargo build --release
cargo build --release -p server -p verify -p bench --features cuda   # CUDA 有効化

# 実 Qwen4-35B-A3B (Unsloth GGUF, 分割ファイルは先頭シャードを指定; 詳細は docs/models.md)
./target/release/llm-server --model models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --port 8080
# GPU (24 GB): experts requantized to Q4_K so they stay resident (docs/perf.md §2)
./target/release/llm-server --model models/Qwen4-35B-A3B-Q8_0Q4K-00001-of-00002.gguf --backend cuda --port 8080

# Hy4-flash (Basalt パック, 148 GiB): GPU にエキスパートのホットティア、残りはページロック RAM から (docs/hy4-flash.md)
./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts \
    --expert-profile refs/basalt/data/profiles/hy4flash-42x512.prof --port 8080 --max-seqs 8

# サーバ (OpenAI / Anthropic 互換)
./target/release/llm-server --model models/your-model-Q4_K_M.gguf --port 8080
./target/release/llm-server --model model.gguf --backend cuda --kv-blocks 4096 --max-seqs 64
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true}'

# 数値検証ゲート
./target/release/verify check  --model model.gguf --oracle-dir refs/llama.cpp   # llama.cpp と比較
./target/release/verify sched  --model model.gguf                               # スケジューラ不変性
./target/release/verify cross  --model model.gguf                               # CUDA vs CPU FP32
./target/release/verify gen    --quantize                                       # 合成 dense/MoE/Qwen4 テストモデルを生成
cargo test -p verify --test qwen4_bisect -- --ignored --nocapture               # Qwen4 のオラクル比較 (機能別)

# ベンチマーク
./target/release/bench run --model model.gguf --backend cuda --prompt-tokens 512 --decode-tokens 64
cargo run --release -p verify --example profile -- model.gguf 8 4     # 演算別の内訳 (実モデル)

# 開発用ツール
cargo run -p gguf --example dump -- model.gguf --tensors --shards    # GGUF メタデータ / テンソル一覧 / 分割
cargo run -p llm-tokenizer --example tokenize -- model.gguf           # トークン ID (--template でチャットテンプレート)
refs/oracle/llama_tokenize model.gguf                                  # llama.cpp 側のトークナイザ
```

## 参照リポジトリ (gitignore)

`refs/` はコミットされません。設計上の参照は vLLM / SGLang / Strata / TensorRT-LLM / TensorRT-Edge-LLM / LiteRT-LM / infr / Pyxis / ExLlamaV3 / Kapitsa / Basalt / Project Maya で、`docs/ir/` にファイル単位で抽出しています (Basalt のルーティングプロファイル `data/profiles/hy4flash-42x512.prof` はエキスパートティアの事前充填に使うため `refs/basalt` のチェックアウトが必要)。llama.cpp は GGUF 形式とオラクル (数値の物差し) としてのみ使います (速度の比較対象ではありません)。

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git refs/llama.cpp
cmake -B refs/llama.cpp/build -S refs/llama.cpp -DGGML_CUDA=OFF -DLLAMA_CURL=OFF && cmake --build refs/llama.cpp/build --target llama llama-quantize -j
./target/release/verify build-oracle      # tools/oracle/*.c を libllama にリンク
```

## 検証結果（この環境で実測）

| ゲート | 結果 |
| :-- | :-- |
| 逆量子化 12 種 vs ggml `dequantize_row_*` | 最大相対誤差 **0** |
| 単一トークン logits vs 独立 f64 参照 | 最大誤差 **4.6e-6** |
| greedy トークン列 vs llama.cpp (11 量子化 + 合成 dense/MoE × F32/Q4_K_M/Q6_K/Q8_0) | 全ステップ **argmax 一致** |
| Qwen4 (`qwen4exp`) vs llama.cpp (合成モデル) | 多層構成でも max logit 差 ~2.5e-4、argmax 全一致（`docs/review/REVIEW.md` で decay 順序バグを修正済み） |
| CUDA (GEMV / GEMM / paged attention, packed Q8_0/Q4_0/Q4_K) vs CPU FP32 | 最大 logit 誤差 **3e-6** |
| chunked prefill / バッチ / プリエンプション / prefix 共有 vs full prefill | **bit-identical** |
| 投機的デコード (n-gram) vs greedy | トークン列完全一致 |
| 性能 (合成 MoE, 256 tok prefill + 32 tok decode) | CUDA 785 tok/s (decode), 14.3k tok/s (prefill) vs CPU 56 tok/s |
| 性能 (実 Qwen4-35B-A3B Q8_0, CPU 44 物理コア) | decode **3.9 tok/s** (最適化前 2.0)。GPU 300 tok/s への計画は `docs/perf.md` |
| **実 Qwen4-35B-A3B on CUDA** (RTX PRO 4000 Blackwell 24 GB, Q8_0 dense + Q4_K experts resident, PLE table on host) | `verify cross` max logit 差 **1.8e-5** vs CPU、decode **75 tok/s** (CUDA Graph 再生、Q8_0 デコード GEMV、射影 / hc ミキサー / 共有エキスパートの融合、MoE 行内積のベクトル化、デバイス側サンプリング)。Qwen4 の層 (attention head_dim 256, DeltaNet, hyper-connection, PLE, fused MoE) を CUDA に実装 |
| **Hy4-flash (合成 `hy_v4_flash` GGUF, 全部品)** vs llama.cpp | max logit 差 **2.7e-7** (F32)、argmax 全一致。NVFP4 / E4M3 逆量子化は ggml と bit-exact。CUDA vs CPU **3.3e-7**。実パックは CUDA で Basalt (同一重み) の出力と一致 (`docs/hy4-flash.md`) |
| **実 Qwen4-35B-A3B** (Unsloth GGUF, CPU) | F16 重みで llama.cpp と max logit 差 **4.1e-4** (8 ステップ argmax 全一致)、`verify sched` bit-identical、トークナイザ完全一致、`/v1/chat/completions` で応答 (`docs/models.md` §7) |

## 自己改善ループ (Phase 5)

```bash
SELF_IMPROVE_API_URL=http://127.0.0.1:8080/v1 SELF_IMPROVE_MODEL=your-model \
  python3 tools/self-improve/self_improve.py run --model model.gguf --backend cuda
```

`profile → generate (LLM がカーネルのパッチを生成) → gate (build / Logit 等価性 / インターリーブ A/B + Welch t 検定) → commit or revert` の順で回します。ゲートを通らないパッチは自動で戻されます。

## CI

`scripts/ci.sh` — `cargo fmt --check`、`cargo clippy -D warnings`、全テスト、`verify sched`、(オラクルがあれば) `verify check`。
