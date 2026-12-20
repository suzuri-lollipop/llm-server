# AGENTS.md — 作業ガイド (開発者 / AI エージェント向け)

このリポジトリで**変更を加える人が最初に読むファイル**。プロジェクトの概要・アーキテクチャは [README.md](README.md)、設計の由来とフェーズ計画は [docs/plan.md](docs/plan.md)。

## 0. 30 秒サマリ

* Rust workspace (edition 2021, 14 クレート)。CPU FP32 参照 + C/AVX2 + CUDA カーネルを薄い C ABI で接続した LLM 推論エンジン。
* **すべての変更は `scripts/ci.sh` のゲートを緑にするのがマージ条件**。特に `verify sched` (スケジューラ不変性) と `verify cross` (CUDA vs CPU)。
* 参照実装からコードを**コピーしない** (クリーンルーム。仕様は `docs/ir/` に抽出済み)。
* `refs/` (クローン) と `models/` (重み) は gitignore 済み。**巨大ファイルをコミットしない**。

## 1. 絶対ルール

| ルール | 意味 |
| :-- | :-- |
| **数値検証なしの最適化を禁止** | カーネル最適化・量子化実装・スケジューラ変更は、CPU FP32 参照 (または llama.cpp オラクル) に対する Logit 等価性テストを通過しないとマージ不可。`bench` で速くても `verify` が赤なら却下。 |
| **黙って間違ったものを出さない (fail-closed)** | 未対応の形状・設定は「動かない」のではなく**明示的にエラーで断る**。静かな数値崩壊よりロード拒否を選ぶ (例: QSA indexer、PLE 3D conv、tiled V、`head_dim` ガード)。 |
| **クリーンルーム再実装** | `refs/` のソースを `crates/` に貼らない。他実装からはアルゴリズム仕様のみを抽出し、`docs/ir/` に落とす。 |
| **不変条件を壊さない** | §5 の設計不変条件 (ForwardStream 直列化、予算分離、統一コンストラクタ) は CI で守られないので人間/エージェントが守る。 |
| **ゲートを回した事実を残す** | PR/コミット説明に実行したコマンドと数値 (`max logit 差`, `tok/s`) を書く。体感報告は不可。 |
| **性能改善時は Basalt 対比表を更新** | デコード/プレフィル速度に影響する改善を加えたら、同じ変更内で対象モデルの **公式推奨サンプリングパラメータ (`temperature`, `top_p`, `min_p`, `top_k`, `min_k`)** を用いて Decode (`tok/s`) と Prefill (`tok/s` / `TTFT`) を計測し [docs/basalt-comparison.md](docs/basalt-comparison.md) のモデル別表を更新する（未計測値は `未計測` と明記し推定しない。greedy `temperature=0` は数値等価性・`--verify-spec` 検証専用）。 |

## 2. セットアップ

```bash
# Rust (本環境: rustc 1.100.1)。CUDA なしでもビルドは通る (CPU 参照のみで動く)
cargo build --release

# CUDA を効かせる (nvcc が PATH に無い場合は CUDA_HOME / CUDA_PATH を張る)
PATH=/usr/local/cuda/bin:$PATH cargo build --release -p server -p verify -p bench --features cuda
# ビルドログで確認: 「no CUDA toolchain found」/「nvcc failed」が出ていればスタブ扱い
cargo build -vv -p backend-cuda 2>&1 | grep -Ei "cuda toolchain|nvcc|LK_CUDA_DISABLE"

# llama.cpp オラクル (数値の物差し。速度比較には使わない)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git refs/llama.cpp
cmake -B refs/llama.cpp/build -S refs/llama.cpp -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
  && cmake --build refs/llama.cpp/build --target llama llama-quantize -j
./target/release/verify build-oracle        # → refs/oracle/{llama_logits,llama_tokenize,ggml_dequant}

# 検証用モデル (ci.sh が自動で落とす)
mkdir -p models && curl -sSL -o models/stories260K-f32.gguf \
  https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
./target/release/verify gen --quantize      # 合成 dense / MoE / moe-shared / Qwen4 テストモデル → models/synthetic/
```

| 前提 | 値 |
| :-- | :-- |
| 開発マシン | Xeon E5-2699 v4 ×2 (44 物理コア, AVX2/FMA) + RTX PRO 4000 Blackwell 24 GB ×2 |
| CUDA アーチ | `nvidia-smi` で自動検出 (検出不可時は `compute_86,code=sm_86;compute_120a,code=sm_120a` フォールバック、実機は `compute_120a,code=sm_120a`；`LK_CUDA_ARCHES` で `;` 区切り上書き) |
| 実モデル | `models/qwen4-35b-a3b-gguf/{Q8_0,Q8_0-q4k-experts}/` (分割 GGUF) |
| Hy4-flash | `models/Hy4-flash-NVFP4.basalt` (148.5 GiB, `jesdga/Hy4-flash-NVFP4`) + `refs/basalt/data/profiles/hy4flash-42x512.prof` |

## 3. ゲートの回し方

| 変更した場所 | 必ず回すもの |
| :-- | :-- |
| 何を変えても (共通) | `bash scripts/ci.sh` … fmt → clippy `-D warnings` → `cargo test --workspace --release` → `verify sched` → (オラクルがあれば) `verify check` → (GPU があれば) `verify cross --tolerance 1e-2` |
| `gguf` / 逆量子化 | `cargo test -p gguf` (`dequant_oracle` が ggml と bit 照合) + `verify check` |
| `scheduler` / `kv-cache` / `engines` | `verify sched` (**bit-identical が要件**、tolerance ではない) + `cargo test -p verify --test speculative` |
| `backend-cuda` / `kernels-c` | `verify cross` + `bench run --backend cuda` + 可能なら `verify check --backend cuda` |
| `models` (新アーキテクチャ) | `verify gen` 相当の合成モデルでオラクル一致 → 実モデルで `verify check` |
| `server` (HTTP) | 起動して `/health`・`/v1/chat/completions` (stream true/false)・`/v1/messages` を実際に叩く |
| 性能パッチ | `bench compare --runs 7` (Welch t 検定) + 上記の数値ゲート + `python3 tools/bench/basalt_compare.py` で [docs/basalt-comparison.md](docs/basalt-comparison.md) のモデル別 Decode / Prefill 比較表を更新 |

```bash
# 単体テストの場所
crates/gguf/tests/dequant_oracle.rs
crates/verify/tests/{reference,review_regressions,speculative,hy4_oracle,qwen4_bisect}.rs
# オラクル実行系 (llama.cpp ビルドが必要) は ignored 付き
cargo test -p verify --test qwen4_bisect -- --ignored --nocapture
```

**期待される数値 (壊れたら自分の変更を疑う)**: f64 参照 vs 単一トークン 4.6e-6 / CUDA vs CPU 3e-6〜1.8e-5 / Hy4 合成 2.7e-7 / `verify sched` は差分ゼロ。許容値既定は `PACKED_TOLERANCE = 5e-3`。

## 4. 変更レシピ

### 4.1 新しいモデルアーキテクチャを増やす
1. `crates/engine-core/src/config.rs` に `*Config` を足し、`ModelConfig` に `Option<T>` で生やす (既存フィールドを削除・リネームしない)。
2. `crates/gguf/src/file.rs` (および必要なら `gguf/src/hy4.rs` のような形式別リーダ) で GGUF メタデータ → config のマッピングを追加。**未対応の値は warn ではなく Err で断る**。
3. `crates/models/src/<name>.rs` に `CausalLM` 実装。コンストラクタは必ず `(config: &EngineConfig, prefix: &str)`、`forward()` は `input_ids` / `positions` / `ForwardContext` しか見ない。
4. 追加機能は capability トレイト (`SupportsMoE` / `SupportsMTP` / `SupportsRecurrentState` / `SupportsVision`) で宣言し、`CausalLM` に押し込まない。
5. `crates/models/src/lib.rs::register_all` にアーキテクチャ名を登録 (`match` をエンジン側に増やさない)。
6. `crates/verify/src/synthetic*.rs` に合成テストモデルを追加 → `verify gen` → llama.cpp オラクルと argmax 一致 → `verify cross` (CUDA)。
7. README の対応モデル表と `docs/models.md` を更新。

### 4.2 量子化フォーマットを増やす
`engine-core::QuantType` → `gguf/src/dequant.rs` (逆量子化は**必ず ggml と bit 照合**) → `kernels-c/kernels/quant_gemv.c` (AVX2) → `backend-cuda/kernels/lk_cuda.cu` → `crates/backend-cuda/src/lib.rs` の dispatch。CPU 参照が物差しなので、CPU 実装を先に正しく書く。

### 4.3 CPU / CUDA カーネルを速くする
1. `cargo run --release -p verify --example profile -- <model> 8 4` で演算別内訳、`bench run` で全体、`LK_CUDA_OPS=1` で op 集計。
2. 疑いを絞る: `LK_CUDA_NO_GRAPHS=1` (グラフ)、`LK_NO_TC_GEMM=1` / `LK_NO_TC_PREFILL=1` (テンソルコア)、`LK_CUDA_NO_M1=1`、`LK_NO_Q8_HEAD=1`、`LK_RPW` / `LK_WARPS` (GEMV の当たり方)。
3. CUDA と CPU で op 列がズレたとき: `LK_TRACE_DIR=<dir> verify cross ...` → `python3 models/inspect/cmp_trace.py`。
4. 採る基準: `verify cross` が閾値内 **かつ** `bench compare` で統計的に有意な高速化 (Welch t 検定)。
5. 同一入力を持つ射影は `Backend::linears` で融合、共有エキスパートは `moe_with_shared`、hc ミキサーは `hc_mix` に寄せる (既存の融合パターンを壊さない)。
6. **対比表の更新**: `python3 tools/bench/basalt_compare.py` (`record-bench` / `record-http` / `ab-http --update-doc`) で対象モデルの Decode (`tok/s`) と Prefill (`tok/s` / `TTFT`) を記録し、[docs/basalt-comparison.md](docs/basalt-comparison.md) (§3・§1/§2) と必要に応じ `README.md` を同じ変更内で更新する。

### 4.4 スケジューラ / KV キャッシュに触る
* 予算は 3 値分離のまま (`max_num_batched_tokens` / `max_prefill_tokens` / `per_request_chunk_cap`) に加え、decode 共存時専用の `decode_prefill_tokens` (`--decode-prefill-tokens`) / `decode_prefill_interval` (`--decode-prefill-interval`) で Tail ITL を分離制御する。1 値に統合しないこと — バッチが 1 に潰れる既知の落とし穴。
* decode は常に最優先。「prefill を待つ」変更は Tail ITL の回帰テストを落とす。
* KV / リカレント状態のデータ操作は**必ず ForwardStream 経由** (`engines/src/stream.rs`)。素のスレッドで `copy_block` しない。
* プリエンプションは `PreemptionMode::Recompute` が既定。`Swap` は予約枠なので実装せずに挙動を変えない。
* `block_size` は 16 前提のカーネル・テストがある (境界を跨ぐ 40 step replay)。

### 4.5 HTTP API を増やす / 変える
* `crates/server/src/http.rs` に OpenAI 系と Anthropic 系の 2 系統があるので、**両方のストリーミング経路** (SSE イベント形) を揃える。
* エンジンは 1 スレッドで回る (`engine_thread.rs`)。HTTP 側で forward を呼ばない。
* oversize 要求は admitted 時に断る (クライアントハング防止)。`context_len` 超過・KV 不足は 202 でも 500 でもなく意味のある 4xx を返す。

### 4.6 `.basalt` / 大容量 MoE のメモリ構成
* expert tier は VRAM 常駐が既定、`--host-experts` でホストストリーミング (検証用、1.9 tok/s まで落ちる)、`--cpu-experts` で NUMA RAM 側計算。
* P2P が効かない環境では自動でローカルティアへフォールバックする (`docs/p2p.md`)。BAR1=256 MB / IOMMU の問題なので、**P2P を前提にした最適化をしない**。
* Engram (59 GiB) は既定で page cache への background warm、`--stage-engram` で匿名 RAM に常駐、`--no-warm-engram` で停止。
* `--pin-experts` は `cudaHostRegister` で ~30 s 起動を止めるので既定 off。

## 5. 設計の不変条件

* `EngineConfig` は単一設定オブジェクト。すべてのコンストラクタは `(config, prefix)`。
* `CausalLM::forward()` は Low-Latency / High-Throughput の区別を知らない。エンジン固有の分岐を `models/` に持ち込まない。
* `ComputeBackend` はデバイス抽象。`crates/models` から `cuda` / `cpu` を直接見ない (FFI は `kernels-c` / `backend-cuda` の内側)。
* CUDA⇄CPU は**同じ重み・同じ op 列**で比較できること。op 分解を怠ると「別の計算を比較して一致した」ことになる (`LK_TRACE_DIR` で確認)。
* 出力の正しさは greedy トークン列の argmax 一致で判定する (logit 差だけでは足りない)。
* サンプリングは **GPU/CPU で同じ順序** (`top_k` → 温度 → `min_p` → `top_p` → 多項抽出、`min_k` 下限保持) と同じタイブレーク (同スコアは token id 昇順) を守る。`backend-cpu::sample` と CUDA `k_sample_rows` は物差し側と被験側なので、片方だけ変えると `verify cross` の stochastic 経路が黙ってズレる (`min_p > 0` / `min_k > 1` は CUDA 側も `backend-cpu::sampling` へ自動委譲して完全一致を保つ)。
* CPU エキスパートティアの **doorbell 未完成ジョブは、ブロッキングな stream sync・graph capture・pinned staging 再利用の前に必ず `flush_pending_cpu_moe()` を呼ぶ**。リング slot と pinned RAM が同時に recycled されるため、忘れると decode が進行しなくなる (切り分けは `LK_NO_CPU_PIPELINE=1`)。
* 新規クレート追加時は `[workspace.package]` を継承する: `version.workspace = true` / `edition.workspace = true` / `license.workspace = true`、依存は `[workspace.dependencies]` に集約。

## 6. はまりどころ (実機で踏んだもの)

* **`--features cuda` を忘れると CUDA がスタブになる** (ビルドは通る)。`verify cross` が意味もなく通るので必ずビルドログを見る。
* **分割 GGUF は先頭シャードを指定する** (`...-00001-of-00002.gguf`)。
* **Qwen4 の attention は head_dim 256**。CUDA 側は専用タイルカーネルがあるので、汎用 attention を当てると黙って壊れる — head_dim ガードを外すときは必ず `verify cross`。
* DeltaNet の `H_k < H_v` (tiled V 順) と PLE conv1d の 3D 重みはリーダで正規化してある。合成モデル (2D / 同一ヘッド数) では**この経路を通らない**ので、実モデルで検証する。
* `verify sched` は tolerance ではなく完全一致。float 再結合法則を変えると赤になる (decay 順序の実バグを REVIEW §1 で修正済み)。
* 数値が怪しいとき、テストの誤分類が隠すことがある — 失敗したアサーションが本当にその対象を見ているか確認する (REVIEW §1 の教訓)。
* 自己改善ループはゲートを通らないパッチを自動 revert するが、`models/` と `refs/` を汚すので作業ブランチで回す。
* nsys / ncu のレポートは `models/inspect/` に置きがち (gitignore 済みだが巨大)。成果物はコミットしない。
* `cargo test` は `--release` 必須 (debug だと実モデル系が遅すぎて落ちる)。

## 7. 環境変数リファレンス (`LK_*`)

| 変数 | 効果 |
| :-- | :-- |
| `CUDA_HOME` / `CUDA_PATH` | nvcc 探索 (無ければ `/usr/local/cuda*` を自動検出) |
| `LK_CUDA_ARCHES` | nvcc の `-gencode arch=`。未設定時は `nvidia-smi` 自動検出 (失敗時は `compute_86,code=sm_86;compute_120a,code=sm_120a`)、`;` 区切り |
| `LK_CUDA_DISABLE` | カーネルをビルドせずランタイムスタブに (FFI 切り分け用) |
| `LK_CUDA_TRACE` | カーネル起動のトレース出力 |
| `LK_CUDA_OPS` | op 単位の回数・時間の集計 |
| `LK_CUDA_NO_GRAPHS` | CUDA Graph を使わない (launch-bound の切り分け) |
| `LK_CUDA_NO_MULTI` / `LK_CUDA_NO_M1` | 複数行 GEMV / m=1 Q8_0 専用パスを無効化 |
| `LK_CUDA_REPACK` | 重みの repack を有効化 |
| `LK_NO_TC_GEMM` / `LK_NO_TC_PREFILL` / `LK_Q8_TC_MIN_M` | テンソルコア GEMM (`Q8_0` `m ≥ 7` [または `m == 6 && k ≥ 8192`], `PackedQ8R` `m ≥ 12`, BF16 ルーター `m ≥ 9`, `Q4_K` `m ≥ 9`, `Q4_0` `m ≥ 32`, `NVFP4` 等 `m ≥ 16`) / prefill を無効化 / Q8_0 TC 閾値手動上書き |
| `LK_NO_Q8_I8_TC` | Q8_0 warp/CTA INT8 Tensor Core GEMM (`k_gemm_q8_i8_warp_tc`, `k_gemm_q8_i8_cta_tc`, `mma.sync.m16n8k32`) および MLA INT8 TC (`k_mla_q8_i8_tc`) を無効化して cuBLAS FP16 TC へ戻す |
| `LK_NO_GQA_DECODE` | `--kv int8` (`StdInt8`) / `f16` (`StdF16`) の GQA 共有 Split-K デコード (`k_attention_hd_{i8,f16}_gqa`, `splits = 32`) を無効化して旧 Split-K (`splits = 8`) へ戻す |
| `LK_NO_MLA_TC` | Blackwell Tensor Core FlashMLA-Prefill (`k_mla_attention_tc_mh16<BQ,HG>`, `mma.sync.m16n8k16`)、GQA TC FlashAttention (`k_flash_attn_prefill_tc`) および TC Q16 スパースインデクサー (`k_hy4_idx_paged_score_tc_q16` / `k_qsa_score_paged_tc_q16`) を無効化してスカラー/FP32 経路へ戻す |
| `LK_NO_MLA_FP16_ATTN` / `LK_MLA_LEGACY_SPLITK` | `mla_block` の `g_mla_attn_fp16` 直接ハンドオフを無効化して FP32 `attn` 経由へ戻す / `MlaInt8`・`MlaF16` デコード Split-K を旧固定段数 (`max_kv >= 1024 -> 16`) へ戻す |
| `LK_NO_CPU_PIPELINE` | CPU エキスパートティアの zero-copy + doorbell パイプラインを止め、同期 H2D 合算に戻す (切り分け用) |
| `LK_NO_DFLY_Q4_DP4A` | DFly2 ドラフターの Q4_0 `__dp4a` GEMV (Q8_1 活性量子化) を無効化して FP32 経路へ |
| `LK_CUDA_OPS_SYNC` | op 集計時にストリーム同期して実時間を入れる (`LK_CUDA_OPS` の下、CPU 待ちが混ざらなくなる) |
| `LK_NO_Q8_HEAD` | int8 出力ヘッドを無効化して FP32 ヘッドに |
| `LK_NO_SCREEN_HEAD` | 2-bit スクリーニング `argmax_linear` (DFly2 / Qwen4 `lm_head`・MTP) を無効化して厳密全行 `linear + argmax` に |
| `LK_NO_L2_PREFETCH` | GPU0 L2 キャッシュ先読み (`cp.async.bulk.prefetch.L2.global`) を無効化 |
| `LK_CPU_FP32` | CPU エキスパートティアの AVX2 Q8_0 活性量子化パスを無効化して厳密 FP32 AVX2 へ切替 |
| `LK_NO_C_KERNELS` | 全 C/AVX2/ASM ホストカーネル (GEMV / FP32 4-acc ASM dot / Engram E4M3 先読み LUT) を無効化して純 Rust パスへ切替 (`--no-c-kernels` と同じ) |
| `LK_MOE_FP32` | GPU 側 grouped NVFP4 MoE (`__half2` `F2FP`) および Q4_K `__half2` MoE (`k_moe_*_h2`) を無効化して厳密 FP32 へ切替 |
| `LK_NO_DIRECT_NVFP4_TC` / `LK_NO_MOE_BM64` / `LK_MOE_CUBLAS_MIN_ME` | GPU 側オンチップ直接 NVFP4 Tensor Core MoE prefill (`k_moe_nvfp4_tc_{gate_up,down}`, `mma.sync.m16n8k16`) を無効化して cuBLAS FP16 逆量子化経路へ戻す / batched 常駐 MoE の `exp_len > 32` 時 `BM=64` タイル切替を無効化し `BM=32` 固定へ戻す / 重量エキスパート (`exp_len >= min_me`) を `cuBLAS-FP16` へ自動切替する閾値 (既定 `96`, `0` で Direct-only 無効化) |
| `LK_NO_NATIVE_FP4_TC` / `LK_NVFP4_W4A4` / `LK_NVFP4_OMMA_PASSES` | Blackwell (`sm_120a`) ネイティブ FP4 `OMMA.SF` (`mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale`) を無効化 / 1-pass W4A4 モード有効化 / 残差パス数上書き (`1`–`3`、既定 `3`) |
| `LK_NO_UNABSORBED_MLA` / `LK_NO_MOE_MICROBATCH` / `LK_GPU_NUMA_NODE` | Unabsorbed MLA FlashAttention-TC (`D_qk=192, D_v=128`) を無効化して Absorbed FlashMLA へ戻す / 4-way ホスト MoE マイクロバッチを無効化 / GPU0 PCIe ステージングの NUMA ノードを手動指定 |
| `LK_NO_ASYNC_OVERLAP` / `LK_PLE_IO` | Overlap Scheduler の非同期 placeholder 先読みオーバーラップを無効化 / Engram・PLE I/O 方式の上書き (`mmap` / `direct`、`--ple-io` と同等) |
| `LK_DFLY_GRAPH` / `LK_NO_DFLY_GRAPH` / `LK_DFLY_GRAPH_MAX_ENTRIES` / `LK_DFLY_HEAD_STEPS` | DFly2 区分 CUDA Graph の有効化 / 無効化 / キャッシュ上限エントリ数 / GPU 連鎖ドラフトヘッド段数上書き (`2`–`5`) |
| `LK_GPU_MOE_DISPATCH` / `LK_STQ_CPU_MISS` | GPU 上デバイス完結 MoE ルーティングディスパッチ (`0` で無効) / STQ `PAIR1` ミスエキスパートを PCIe ではなく CPU エキスパートティアへ強制オフロード (`1`) |
| `LK_FORCE_STAGE_EXPERTS` | 自動非ステージ判断 (non-NVFP4 / 小 RAM 環境での Tier-2 最適化) を上書きして `.basalt` エキスパートをホスト RAM へ強制ステージ |
| `LK_KV_DTYPE` | KV ストレージ型の上書き (`auto` / `fp4` / `fp8` / `int8` / `f16` / `f32`、`--kv` / `--kv-cache-dtype` と同等) |
| `LK_KV_F32` | KV を FP32 保持に強制 (`LK_KV_DTYPE=f32` より優先) |
| `LK_NO_SWA_RING` / `LK_SWA_SNAPSHOTS` | SWA リング KV 無効化 / Prefix Cache 再利用用の SWA テールスナップショット保持上限 (既定 16) |
| `LK_NO_PROMPT_SKIP` / `LK_FORCE_PROMPT_SKIP` | DeepSeek-V4.1 Causal SWA Receptive-Field Cone (`DS-11`) の無効化 / SWA リング非使用バックエンドでの強制有効化 (検証用) |
| `LK_NO_BF16_ROUTER` / `LK_GPU_EMBD` / `LK_HOST_EMBD` | exact-BF16 ルーター圧縮を無効化 / `token_embd`・`model.embed_tokens` を GPU 常駐に (`LK_HOST_EMBD=1` で明示ホスト配置) |
| `LK_HY4_NO_DOORBELL` | GPU→CPU ルーティング待機を mapped pinned doorbell から `cudaEventSynchronize` へ戻す |
| `LK_NO_DECODE_PCIE_SPLIT` / `LK_DECODE_PCIE_SHARE` / `LK_UNPINNED_PEER_SPLIT` | decode 時 CPU+PCIe ハイブリッド miss 分散を無効化 (`--no-decode-pcie-split`) / 分散比率の手動上書き / 未 pin 環境での GPU1 単独オフロードを有効化 (opt-in、既定 off) |
| `LK_NO_SUFFIX_DRAFT` / `LK_HOST_SAMPLE` | 3-gram `SuffixDrafter` を無効化 (`--no-suffix-draft`) / GPU バッチサンプラを CPU 参照へ切替 |
| `LK_RPW` / `LK_WARPS` | GEMV の rows-per-warp / warp 数の手動指定 |
| `LK_CPU_THREADS` | CPU エキスパートティアのスレッド上限 |
| `LK_NO_PEER` / `LK_PEER_SLOTS` / `LK_PEER_DIRECT` | 2 GPU の compute peer を無効 / スロット上限 / バルクコピーせず直接読み (docs/p2p.md) |
| `LK_FREEZE_TIER` | エキスパートティアの非同期充填を止める (再現性) |
| `LK_ROUTE_TAIL_SKIP` / `LK_ROUTE_PRIOR` | 損失的 decode ルーティング (`--route-tail-skip` / `--route-prior` と同じ) |
| `LK_SPEC_MAX_BATCH` / `LK_SPEC_FIXED_K` / `LK_SPEC_CONF_THRESH` / `LK_SPEC_TIMING` / `LK_NO_MIXED_SPEC` | 投機的デコードのバッチ上限 (既定 8、`B = 5..8` は適応 `k = 1..2`) / 固定 k / 信頼度閾値 (既定 0.25) / ラウンド計測 / decode+prefill 混在ステップでの DFly2 投機を無効化 |
| `LK_HY4_PROFILE` / `LK_DFLY_PROFILE` | Hy4 / DFly2 の演算プロファイル出力 |
| `LK_TRACE_DIR` / `LK_TRACE_STEPS` | `verify cross` で両バックエンドの op 列をファイルに記録 (`models/inspect/cmp_trace.py` で比較) |
| `LK_NO_VISION_CACHE` | `Hy4VisionEncoder` の 32 エントリ画像埋め込み LRU キャッシュを無効化 |
| `LK_NO_ENGRAM_PREFETCH` | Hy4 Engram 層間 Lookahead バックグラウンド先読み＋生 `E4M3` H2D パイプラインを無効化 |
| `LK_NO_PCIE_FP16` | Hy4 `m > 64` プレフィルでの PCIe FP16 往復圧縮・CPU `cpu_h2d_pinned` 直接 FP16 書込を無効化 (`FP32` 経路へ戻す) |
| `RUST_LOG` | tracing のフィルタ (既定 `info`) |
| `VERIFY_MODEL` | `scripts/ci.sh` が使う検証モデル (既定 `models/stories260K-f32.gguf`) |
| `SELF_IMPROVE_API_URL` / `SELF_IMPROVE_MODEL` / `SELF_IMPROVE_API_KEY` | 自己改善ループの呼び出し先 |

## 8. 主要ファイル早見表

| 目的 | 場所 |
| :-- | :-- |
| トレイトの語彙 (すべてがこれを見る) | [crates/engine-core/src/backend.rs](crates/engine-core/src/backend.rs), [config.rs](crates/engine-core/src/config.rs), [model.rs](crates/engine-core/src/model.rs) |
| 予算分離されたスケジューラ | [crates/scheduler/src/lib.rs](crates/scheduler/src/lib.rs) |
| KV 操作の直列化 (不変条件) | [crates/engines/src/stream.rs](crates/engines/src/stream.rs) |
| 継続バッチング + 投機 | [crates/engines/src/high_throughput.rs](crates/engines/src/high_throughput.rs) |
| 単体 + n-gram 投機 + ホットスワップ | [crates/engines/src/low_latency.rs](crates/engines/src/low_latency.rs) |
| CUDA カーネル本体 | [crates/backend-cuda/kernels/lk_cuda.cu](crates/backend-cuda/kernels/lk_cuda.cu), dispatch: `crates/backend-cuda/src/lib.rs` |
| AVX2 GEMV | [crates/kernels-c/kernels/quant_gemv.c](crates/kernels-c/kernels/quant_gemv.c) |
| 逆量子化 (ggml 照合対象) | [crates/gguf/src/dequant.rs](crates/gguf/src/dequant.rs) |
| モデル登録 | [crates/models/src/lib.rs](crates/models/src/lib.rs) (`register_all`) |
| HTTP / SSE | [crates/server/src/http.rs](crates/server/src/http.rs), [engine_thread.rs](crates/server/src/engine_thread.rs) |
| 思考 / ツール呼び出しの増分パース | [crates/server/src/output_parser.rs](crates/server/src/output_parser.rs) (dialect は `llm-tokenizer` の `chat_dialect()`) |
| 検証ハーネスの本体関数 | [crates/verify/src/lib.rs](crates/verify/src/lib.rs) (`compare_logits`, `low_latency_logits`, `throughput_logits`) |
| オラクル C / Python | `tools/oracle/`、`./target/release/verify build-oracle` |
| 自己改善ループ | `tools/self-improve/self_improve.py` |
| Basalt 性能比較・表更新 | [docs/basalt-comparison.md](docs/basalt-comparison.md), `tools/bench/basalt_compare.py` |
| P2P 再現プローブ | `tools/diag/build_p2p_probe.sh` → `tools/diag/p2p_probe.cu` |

## 9. コミット / ドキュメントの更新ルール

* コミットメッセージは既存に合わせる: `Hy4-flash: adopt Basalt lossy decode routing (route-tail-skip / route-prior)`、`P2P: cap peer tier to the BAR1 window (auto-detect via sysfs)`、`docs: final Hy4-flash performance ...`。**サブシステム接頭辞 + 何を変えて何が変わったか**。
* 併せて更新する場所:

| 変更 | 更新先 |
| :-- | :-- |
| 使い方・フラグ・API | README.md (本ファイルにも手順を書いたなら §3/§4) |
| アーキテクチャの不変条件・ゲート手順 | 本ファイル (AGENTS.md) |
| 実測性能 | **[docs/basalt-comparison.md](docs/basalt-comparison.md)** (モデル別 Decode/Prefill 対比表、必須) + README の表 + `docs/perf.md` または `docs/hy4-flash.md` |
| モデル対応状況 | `docs/models.md` + README の対応表 |
| フェーズ計画・進捗 | `docs/plan.md` (§4 進捗状況) + README「未対応 / 残作業」 |
| 参照実装から抽出した仕様 | `docs/ir/` (コードは貼らない) |

## 10. 触ってはいけない / コミットしない

* `refs/` (他リポジトリのクローン)、`models/` (重み・プロファイル・プロファイリング成果物)、`target/`。
* `Cargo.lock` はコミット対象 (実行バイナリを配布する workspace なので)。`.gitignore` の分類を緩めない。
* 他ライセンスのソースを `crates/` に置くこと (§1 のクリーンルームルール)。

## 11. 次の一手 (優先度順)

1. ~~Direct NVFP4 MoE のネイティブ FP4 TC (`OMMA.SF`)＋`cp.async` 化、Unabsorbed SWA FlashAttention (`D_qk=192, D_v=128`)、Overlap Scheduler の placeholder 先読み~~ — **Wave 7 で実装・数値検証完了**（DeepSeek-V4.1 MQA TC Prefill・TC Sparse Indexer・DSpark 1-sync GPU 連鎖/確率的ドラフト・`Q8Screen2` (`Q6_K`/`MXFP4`)・`--bg-pin-experts` / `--ple-io direct` 含む。実 `.basalt` パック配置時のエンドツーエンド再計測は [docs/basalt-comparison.md](docs/basalt-comparison.md) へ反映）。
2. NVFP4 checkpoint + 外部 DFlash2 (RadixArk) の直接ロード — Basalt と同じ NVFP4 帯域に届く最終形。
3. HF Safetensors ローダ、`SupportsVision` の実モデル、HiCache 階層 KV。
4. `bench serve` 並行サービング負荷サブコマンドの追加 (`--prompt-text` および `--prompt-preset conversation|prose|structured` は実装済み)。

詳細は [docs/review/REVIEW.md](docs/review/REVIEW.md) §3・§5、[docs/perf.md](docs/perf.md) §3、[docs/hy4-flash.md](docs/hy4-flash.md) §7。
