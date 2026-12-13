# IR-04: バックエンド抽象化と数値検証

参照 (すべて `refs/` 内):

| エンジン | 参照ファイル | 抽出した点 |
| :-- | :-- | :-- |
| infr | `infr/src/backend.rs` (または `Backend` trait 定義), CUDA / Vulkan / Metal / CPU の各バックエンド | 単一 `Backend` trait の背後に複数 GPU API を統一。GGUF の Hugging Face キャッシュ共有 |
| Pyxis | `pyxis/src/` (最小実行ループ), `pyxis/tests/` (CPU 参照との logit 許容テスト) | 純 Rust フルスクラッチ、**CPU 参照実装に対する logit 誤差許容テスト**を品質保証に使う |
| Strata | `engine/src/kernels/`, `engine/src/q4lite/`, `engine/src/platform/` | CUDA 非依存のカーネル配置、CUDA / SYCL / Metal の切替、トークン予算バッチング (BATCHING.md) |
| Kapitsa | MLX バックエンド (Apple Silicon) | Unified Memory のゼロコピー、OpenAI + Anthropic 両互換 API |
| ExLlamaV3 | `exllamav3/exllamav3/` (QTIP / EXL3) | 超低ビット (EXL3) の逆量子化カーネル設計 |
| TensorRT-LLM | `tensorrt_llm/_torch/models/modeling_dflash.py`, `.../speculative/` | カスタムカーネルと投機的デコードの統合 |
| TensorRT-Edge-LLM | `tensorrt_edgellm/dflash.py`, `.../models/dflash2/` | エッジ向け軽量 C++ ランタイム、in-flight batching |
| LiteRT-LM | (SSD オフロード MoE の議論) | オンデバイス省メモリ実行 |

## 1. `ComputeBackend` trait (Rust ⇄ C/C++/CUDA 境界)

| 分類 | 操作 | 備考 |
| :-- | :-- | :-- |
| 重み | `load_weight`, `has_weight`, `weight_shape`, `finish_loading` | `WeightData { shape, dtype, Bytes }`。mmap からのゼロコピー slice |
| 演算 | `embedding`, `linear`, `lm_head`, `rmsnorm`, `rmsnorm_per_head`, `rope`, `add`, `gather_rows`, `sigmoid`, `silu`, `mul`, `mul_rows`, `silu_mul`, `attention`, `topk_softmax`, `moe` | `linear` は `KernelDispatchProfile` で GEMV/GEMM を切替 |
| グループ化 (Qwen4) | `reshape`, `split_cols`, `repeat_groups`, `rmsnorm_groups`, `l2norm_groups`, `group_mean`, `mul_group_scale`, `add_grouped_scale`, `ple_gate` | hyper-connection と PLE を既存のテンソル語彙で組み立てる |
| リカレント (Qwen4) | `allocate_recurrent_state`, `reset_recurrent_state`, `depthwise_conv1d`, `gated_delta_net` | 状態はリクエスト id で管理し、forward 順に逐次更新 |
| サンプリング | `argmax`, `sample_next_tokens` | temperature=0 は greedy |
| KV | `allocate_kv_cache`, `kv_num_blocks`, `kv_copy_blocks` | 物理ページはバックエンド所有、データ操作は forward stream で直列化 |
| 検証 | `get_floats`, `synchronize` | ホストへコピー。ホットパスでは使わない |

モデルは `forward(input_ids, positions, &ForwardContext)` のみを知り、実行形態 (single / batched) にもバックエンドにも依存しない。`ForwardContext` は `seq_ids` (リカレント状態のキー) と `history` (バッチ前のトークン、PLE の n-gram 参照用) を運ぶ。`TensorHandle` は `Arc<dyn Any + Send + Sync>` の不透明ペイロードを持ち、他バックエンドのテンソルを渡すと実行時エラーになる。

## 2. カーネルディスパッチ (M と profile)

`KernelDispatchProfile::matmul_kernel(m)`: LowLatency は `m ≤ 4` まで GEMV、HighThroughput は `m ≤ 8` まで GEMV、それ以上はタイリング GEMM。decode はメモリ帯域律速 (GEMV)、prefill は計算律速 (GEMM + FlashAttention) というボトルネックの分離 (計画書 3.1) に対応。

### CPU (AVX2, `kernels-c/kernels/quant_gemv.c`)
Q8_0 / Q4_0 / Q4_K の GEMV は「レジスタ上で f32 に逆量子化し、アクチベーションは f32 のまま FMA」する。アクチベーションを int8 に量子化する方式と異なり、逆量子化→FP32 乗算の参照と同等の結果 (検証で ~1e-6) になり、メモリ帯域律速のため dequant コストは隠れる。実行時 CPUID で dispatch、非 AVX2 は純 Rust のスカラーにフォールバック。

### CUDA (`backend-cuda/kernels/lk_cuda.cu`, nvcc → 静的ライブラリ → C ABI)
- decode GEMV: 1 warp が出力行 1 本を担当、最大 4 クエリ行をレジスタに保持。Q8_0 / Q4_0 / Q4_K は packed のままレジスタで逆量子化。
- prefill: 32×32 tile の共有メモリ GEMM。packed 重みは `dequant_rows` でデバイス上の scratch に展開してから GEMM。
- paged attention: (token, head) 毎に 1 warp、lane で head_dim を分割、block table を位置順に辿り online softmax。warp reduction 後は **lane 0 からブロードキャスト** が必要。
- nvcc が無い環境では静的スタブに落ち、全操作が明示的にエラーを返す (ビルドは壊れない)。Qwen4 のグループ化・リカレント操作は CUDA で未実装 (明示的エラー)。

## 3. 数値検証ハーネス (Pyxis の Logit 検証を拡張)

| ゲート | 比較対象 | 実測 |
| :-- | :-- | :-- |
| f64 参照 | 1 トークンの logits を純 f64 で独立計算 (Llama 系) | engine FP32 との最大誤差 4.6e-6 |
| 逆量子化 | ggml `dequantize_row_*` (12 種) | 最大相対誤差 0 |
| オラクル | llama.cpp (FP32 KV, 1 スレッド、flash attention 無効、engine の greedy トークンを強制) | Llama / Qwen3 系: F32 ~1e-3、Q4_K_M ~0.08 (活性 int8 量子化に起因)。argmax 一致。Qwen4 は IR-03 の表参照 |
| カーネル | CUDA vs CPU FP32 (同重み) | 3e-6 |
| スケジューラ | chunked / batched / preempt / prefix cache vs full prefill | bit-identical |
| 投機的デコード | n-gram drafting vs greedy | トークン列完全一致 |

「argmax 不一致」は、参照の top-2 margin が logit 誤差より大きい場合のみ決定的と数える (ランダム重みの near-tie を誤検出しないため)。

`scripts/ci.sh` が fmt / clippy / 全テスト / 上記ゲートを順に実行する。`tools/self-improve/self_improve.py` は build → ゲート → インターリーブ A/B (Welch t 検定) を通過したパッチだけを commit する (計画書 Phase 5)。
