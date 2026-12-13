# Phase 1: 解析仕様書（IR）インデックス

各ドキュメントは、参照実装から**アルゴリズム仕様のみ**を抽出したクリーンルーム仕様です。コードは一切コピーしていません（計画書 第6節「クリーンルーム再実装によるライセンス整合」）。参照リポジトリは `refs/`（gitignore 済み）にのみ存在し、数値検証のオラクルとしても使います。

クローン済み参照 (`refs/`, gitignore 済み): llama.cpp, vLLM, SGLang, Strata, TensorRT-LLM, TensorRT-Edge-LLM, LiteRT-LM, infr, Pyxis, ExLlamaV3, Kapitsa, Basalt, Project Maya。

| IR | 参照元 (ファイルは各ドキュメント内に明記) | 本実装での対応 |
| :-- | :-- | :-- |
| [01-gguf-and-quantization.md](01-gguf-and-quantization.md) | llama.cpp (`ggml/src/ggml-common.h`, `ggml-quants.c`) | `crates/gguf` — パーサ、ライタ、12 種の逆量子化。全種を ggml の `dequantize_row_*` と照合（最大相対誤差 0） |
| [02-scheduling-and-kv-cache.md](02-scheduling-and-kv-cache.md) | vLLM V1 (`scheduler.py`, `async_scheduler.py`), SGLang (`radix_cache.py`, HiCache `cache_controller.py`), Strata (BATCHING, KV-streaming) | `crates/scheduler`, `crates/kv-cache`, `crates/engines` |
| [03-moe-speculative.md](03-moe-speculative.md) | llama.cpp / SGLang / Strata / Project Maya / Basalt の Qwen4 (`qwen4exp`) 実装と仕様, TensorRT-Edge-LLM / TensorRT-LLM の DFlash2, vLLM のドラフト判定, Strata / Basalt / Maya の expert cache と VRAM/RAM/SSD 3 層 | `crates/models/src/qwen4.rs` (Qwen4), `crates/models` (MoE), `crates/engines/src/low_latency.rs` (n-gram 投機的デコード) |
| [04-backend-abstraction.md](04-backend-abstraction.md) | infr (`Backend` trait), Pyxis (logit 検証), Strata / Kapitsa / ExLlamaV3 のカーネル・メモリ設計 | `crates/engine-core/src/backend.rs`, `crates/backend-cpu`, `crates/backend-cuda`, `crates/verify` |

## 検証のステータス（本環境で実測）

- 逆量子化 12 種: ggml と完全一致 (`crates/gguf/tests/dequant_oracle.rs`)
- 単一トークン logits: 独立した f64 参照との最大誤差 4.6e-6 (`crates/verify/tests/reference.rs`)
- llama.cpp オラクル (greedy トークン一致): stories260K の 11 量子化変種、合成 dense/qwen3moe/qwen2moe × {F32, Q4_K_M, Q6_K, Q8_0} すべて PASS
- CUDA vs CPU FP32: 最大 logit 誤差 3e-6 (dense/MoE, F32/Q4_K_M/Q8_0, GEMV・GEMM・paged attention)
- スケジューラ不変性: chunked prefill / バッチ / RECOMPUTE プリエンプション / prefix cache 共有のいずれでも single-sequence の full prefill と bit-identical
- Qwen4 (`qwen4exp`): 合成モデル (F32) で多層構成 max |Δlogit| ~3e-4、tiled V (Hk<Hv) と QSA dense フォールバックも一致。実 Qwen4-35B-A3B (Unsloth GGUF, F16 変換) で 4.1e-4、`verify sched` bit-identical (`docs/models.md` §7)

オラクルの検証で見つかった実バグ（いずれも修正済み）: 負の subnormal f16 の符号脱落、Qwen2-MoE の `norm_topk_prob=false`（top-k 重みを再正規化しない）、Q4_K の CUDA GEMV ニブル配置、タイル GEMM の共有メモリ インデックス、attention の warp reduction 未ブロードキャスト。
