# 性能目標 — RTX PRO 4000 Blackwell 1 枚で 300 tok/s (Qwen4-35B-A3B)

対象は Basalt が RTX PRO 4000 Blackwell 1 枚で Qwen4-35B-A3B を NVFP4 で動かした Community run (2026-12、`refs/basalt/docs/community/runs/qwen4-35b-a3b/`) です。本ドキュメントはその構成を分解し、本エンジンがどこまで来ていて何が残っているかを数値で示します。

> モデル横断の Basalt vs llm-server Decode / Prefill 対比表および毎回の更新ルールは [docs/basalt-comparison.md](basalt-comparison.md) を参照してください。

## 1. 目標の数字 (Basalt, RTX PRO 4000 Blackwell, 1 枚)

| 項目 | Basalt の計測 | 条件 |
| :-- | :-- | :-- |
| decode (中央値) | **310〜462 tok/s** (会話 185〜292、文章 165〜243、構造化 405〜600) | NVFP4 パック、**エキスパート 10,240 個すべてを VRAM に常駐**、PLE テーブルは NVMe から direct I/O、`--kv int8`、`--max-context 66661` |
| prefill 16k | 5,200〜11,700 tok/s | 同上 |
| 投機的デコード | DFlash2 ドラフター (構造化: 受理率 94.5%、draft 長 6.9) | 会話・文章でも 1.4〜2.4 トークン/ステップ |
| ホスト RAM | 31〜189 GB (31 GB のランでも 310 tok/s) | PLE テーブル (IQ4_NL 10.7 GB) は RAM/SSD から 1 トークンあたり 16 行だけ読む |

帯域の見積り: 1 トークンあたりの実効読み出しはエキスパート (FP4, 約 1.0 B パラメータ) 約 0.5 GB + dense 部 (int8/FP8, 約 1.6 B) 約 1.6 GB + 出力ヘッド (int8) 約 0.5 GB ≈ **2.6 GB/トークン** (GGUF Q8_0 dense + Q4_K experts は約 3.1 GB/トークン)。RTX PRO 4000 Blackwell の GDDR7 帯域は **672 GB/s** (TDP 145 W) のため、非投機の理論上限は NVFP4 で約 258 tok/s、Q8_0+Q4_K で約 217 tok/s です。したがって単体 250〜300+ tok/s には **(1) VRAM 全常駐・CUDA Graph・融合カーネルで実効帯域を引き出すこと** と **(2) 262k int8 KV 上での投機的デコード (in-file MTP / DFlash2)** が不可欠です。

## 2. 現在の位置 (2026-12-15)

| 環境 | decode | 備考 |
| :-- | :-- | :-- |
| **RTX PRO 4000 Blackwell 1 枚 (24 GB)**, Q8_0 dense + **Q4_K エキスパートを VRAM 常駐**, **`--context-len 262144 --kv int8`**, **in-file `blk.40` MTP** | **282.8 tok/s** (`--spec 5`, Rust コード 512p/256d, 100% accept) / **261.4 tok/s** (`--spec 4`, 96.2%) ・ 会話 QA **274.1 / 263.6 tok/s** ・ 文章 **246.9 / 244.3 tok/s** ・ **4K live QSA 257.6 / 242.4 tok/s** (`--verify-spec` すべて **0 mismatches**)。コールド 32p 自然プロンプト **138〜152 tok/s** (accept 38〜43%)、HTTP ストリーミング **~191 tok/s** (accept 60.3%) | 非投機ベースも **119.1 tok/s** (512p) / **108.7 tok/s** (4K live QSA) へ到達 (従来の 81.2 tok/s から +47%)。CPU との logit 差 **1.43e-5** (FP32 KV) / **4.65e-3** (int8 KV 合成実次元)、ロールバック検証 CPU `0.000e0` / CUDA f32 `1.11e-6` / CUDA int8 `2.31e-3` |
| 同上 (最適化前, 2026-12-14 ベースライン) | 80.7〜81.2 tok/s (非投機, FP32 KV, 512 ブロック) | `k_gemv_q8_0_m1`/`multi` スピル根絶 + `RPW=2` 展開時点 |
| 同上, エキスパートをホストからストリーミング (`--host-experts`) | 1.9 tok/s | 1 トークンあたり 1 GB の PCIe 転送。検証用の構成 |
| CPU (Xeon E5-2699 v4 ×2, 44 物理コア, Q8_0) | 3.9 tok/s | §2.1 の最適化後 |

### 2.0b 262k + int8 KV + QSA + in-file MTP 最適化 (2026-12-15)

| 変更 | 効果 |
| :-- | :-- |
| **grouped-64 symmetric int8 KV + QSA sparse indexer** (`top_k=2048, kpool=4`, INT8+FP16 プール圧縮 160 → 82.5 MiB, `2048/2048` 一致) + Qwen4 CUDA カーネル融合 (`k_hc_up_mix_q8_0_qwen4`, `k_moe_gate_up_h2`/`down_fused_h2`, `k_q8_screen2_topk`, `k_gemv_q8_0_multi_m_r1`, `k_gemv_f32_split_m`) | 非投機ベース **81.2 → 119.1 tok/s** (262k + int8 KV 収容、4K live QSA **108.7 tok/s**)、全カーネル `STACK: 0 LOCAL: 0` |
| **in-file `blk.40` MTP 投機デコード + リカレント状態ロールバック** (`begin_recurrent_spec_verify` / `commit_recurrent_spec_verify`、`k_gdn_rows` / `k_gdn_prep` インラインスナップショットで毎ラウンド 61 本の `cudaMemcpyAsync` を排除) | 512p 構造化 **282.8 tok/s** (`--spec 5`) / **261.4 tok/s** (`--spec 4`)、会話 **274.1 tok/s**、文章 **246.9 tok/s**、4K live QSA **257.6 tok/s** (すべて `--verify-spec` **0 mismatches**) |
| **CUDA Graph 安全性・ゼロストール化** (`GraphEntry` の `(owner, tag, n_tokens)` キー化、`pool_capture_begin/end` によるキャプチャ専用スクラッチ固定、`POOL_DRAIN_EPOCH` 無効化、`UploadArena.live` / `graph::Arena.live` 撤去) | デコード途中の 43.77 ms (`9,093 × cudaFree`) ストールと ~100–150 MiB 断片化、および異ステップ間のバッファエイリアシングを根絶 |

### 2.0 GPU 側の実施内容 (RTX PRO 4000, 2026-12-14)

| 変更 | 効果 |
| :-- | :-- |
| Qwen4 の全層を CUDA に実装し、MoE を top-k 込みで gate\|up / down の 2 カーネルに融合 | 1.9 → 31 tok/s (ストリーミング → Q4_K 常駐) |
| デコードステップを **CUDA Graph** として記録して再生 (ホスト入力は pinned の site 経由、出力は記録済みハンドルを返す) | ホストの起動オーバーヘッドを排除。GPU 側のカーネル列が律速になる |
| Q8_0 デコード GEMV を書き直し (1 レーン 4 要素のアライメント読出し、1 ワープ 4 行、x は共有メモリ) | 31 → 33 tok/s |
| 出力が縦長の射影 (hc ミキサー `[260×8192]` など) は k を 4 分割して全 SM を使う | 33 → **46 tok/s** |
| 同じ入力を持つ射影を 1 本に融合 (DeltaNet の qkv / gate / beta / alpha、attention の q / gate / k / v — `Backend::linears`)。ポインタはカーネル引数として渡すのでグラフがそのまま保持 | 46 → **51 tok/s** |
| DeltaNet をワープ 1 本 = 状態 1 行に (行ごとに独立した delta / 更新、セルは 4 個ずつレジスタ保持、トークンごとに 1 回の読み書き) | 51 → **54 tok/s** (k_gdn 48 µs → 4.9 µs) |
| 共有エキスパートを MoE カーネルに「常に選択される 9 番目のエキスパート」として内蔵 (重み = sigmoid(共有ゲット)、dtype はエキスパートごと) — `Backend::moe_with_shared`。ゲート / up / down の GEMV 3 本と silu_mul / mul_rows / add を削除 | 54 → **62 tok/s** |
| 出力行数が少ない GEMV は 1 ワープあたりの行数を減らしてブロック数を増やす (n ≤ 2048 で 1 行、≤ 4096 で 2 行)。F32 の小さい重み (ルーター、共有ゲット) 専用のデコード GEMV | 62 → **65 tok/s** |
| MoE カーネルの行内積をベクトル化 (Q4_K は 1 レーン 4 バイト = 8 量子を 1 回の 4 B 読出し、Q8_0 は 4 量子、x は共有メモリ) | 65 → **73 tok/s** (gate\|up 50 µs → 約 25 µs) |
| top-k を並列 arg-max に (1 スレッドの逐次走査 → ブロック全体で還元)。共有ゲットの内積 `w·x` を MoE パス内の小カーネルで計算し、`shared_expert_gate` の GEMV を削除 (`moe_with_shared` はゲットの重み名を受け取る) | ±0 (トップク 13.7 → 約 6 µs、起動 1 本削減) |
| hyper-connection ミキサーを 3 カーネルに融合 (rmsnorm + split-k GEMV + split + scale + silu → 1 本、sigmoid + mul + group_mean → 1 本) — `Backend::hc_mix`。デコード 1 トークンのみ、それ以外は汎用の演算列 | カーネル数 1,870 → 1,330、速度は ±0 (GPU 側の実行時間が律速) |
| サンプリングをデバイス側で (多ブロック argmax / Gumbel-max、atomic な 64 bit キー)。logit 行全体の D2H とホストの argmax を削除 | 73 → **75 tok/s** |

nsys で 1 ステップを計測すると、グラフ 1 回の再生に GPU は約 11.8 ms を要し、その 55% が Q8_0 の GEMV (DeltaNet の qkv 群が約 470 GB/s、out_proj `[2048×4096]`、lm_head 0.9 ms)、MoE 1.4 ms、残りは hc ミキサー、DeltaNet、attention と小カーネル。ホスト側は約 1.5 ms (グラフ起動 0.9 ms、モデルのグルー、サンプリング)。GEMV は単体では 900 GB/s に出るが、依存連鎖の中では 2 倍遅い (立ち上がり)。Q8_0 を 4 ブロック 144 B のグループに再パックして int4 読み出しにする実験もしたが、単体・実モデルともに差がなかった (既定では無効、`LK_CUDA_REPACK` で有効化)。次の目標は (1) 要素ごとの小カーネル列 (scale / silu / sigmoid / mul / group_mean、hc ミキサーと combine) を層ごとに融合、(2) MoE の top-k を gate_up に取り込む、(3) int8 KV と DFlash2。帯域の下限は約 4 ms/トークン (250 tok/s) なので、300 tok/s には Basalt と同じレベルの融合が必要。

### 2.1 今回実施した CPU / ホスト側の修正 (ゲートはすべて緑)

実モデルのプロファイル (`cargo run --release -p verify --example profile -- <model>`): 1 ステップあたり MoE 46%、線形射影 27%、DeltaNet 15%。以下を変更して 2.0 → 3.9 tok/s になりました。

| 変更 | 効果 | 場所 |
| :-- | :-- | :-- |
| Q8_0 GEMV カーネル: FMA 連鎖を 2 本のアキュムレータに分離、f16 スケール変換をビット演算に | 単一スレッド 1149 → 567 ns/行 (2 倍) | `crates/kernels-c/kernels/quant_gemv.c` |
| rayon プールの既定を物理コア数に (SMT の sibling は AVX2 演算では逆効果) | [8192×2048] GEMV 1.05 → 0.26 ms (68 GB/s) | `backend_cpu::physical_cores` |
| 行列積: 小さい積 (≤ 1 M 要素) は呼び出しスレッドで直列実行、decode (m = 1) は転置用バッファを使わず直接書込み、タスクの最小分割を設定 | [32×2048] 159 → 14 µs、プール起動のオーバーヘッドを回避 | `kernels::matmul_with` |
| DeltaNet の recurrence をヘッド単位で並列化 | 5.0 → 1.3 ms/層 | `backend-cpu` `gated_delta_net` |
| MoE: エキスパートを並列に実行 (重みは 1 回だけ参照) | 11.2 → 2.3 ms/層 | `backend-cpu` `moe` |
| hyper-connection の `[down \| inject]` を 1 回の射影に統合 | 射影呼び出し -320 回/パス | `models/src/qwen4.rs`, `crates/gguf/src/loader.rs` |
| **ホスト往復の排除**: `scale` と `gdn_log_decay` をバックエンド演算化し、`get_floats` を 1 トークンあたり 332 回 → 1 回に | GPU では 1 回あたり 20〜100 µs の同期になるので、これは GPU 性能の前提条件 | `engine-core/src/backend.rs`, 両バックエンド, `qwen4.rs` |

検証: 実モデル F16 で `verify check` max |Δlogit| 4.5e-4 (PASS)、`verify sched` bit-identical、合成モデルの bisect 6 件 PASS、`cargo clippy -D warnings` / 全テスト緑。

### 2.2 CPU で残っているボトルネック (1 パス ≈ 430 ms の内訳)

| 項目 | 時間 | 内容 |
| :-- | :-- | :-- |
| MoE | 94 ms | 8 エキスパート × 3 射影の入れ子並列がまだオーバーヘッド主体。gate と up を 1 つの [1024×2048] に縫い合わせて 1 回の積にする |
| hyper-connection ミキサー | 90 ms | 1 層 2 個 × 40 層の小さな射影 ([260×8192], [8192×256])。プール起動 (~150 µs) が主。rmsnorm + 射影 + silu/sigmoid/mean + scatter を 1 カーネルに融合する |
| 大きな射影 (qkv / gate / out / q) | 93 ms | 帯域に対し 2〜3 倍遅い。mmap した重みの TLB ミスが疑わしい (巨大ページ / `madvise` で確認) |
| DeltaNet | 39 ms | ヘッド並列化済み。内積を SIMD 化すればあと 2〜3 倍 |
| lm_head | 14 ms | 540 MB の Q8_0 を読み切るだけ。帯域律速 |

CPU の帯域律速の理論値は約 14 tok/s (3.4 GB/トークン) なので、上記を潰せば 6〜8 tok/s までは見込みがあります。

## 3. GPU で 300 tok/s に至るまでのマイルストーン

| M | 内容 | 完了条件 |
| :-: | :-- | :-- |
| M1 | ホスト側の構造 (§2.1): トークンごとのホスト往返ゼロ、射影の統合、MoE の並列化 | **完了** (CPU で検証) |
| M2 | **CUDA に Qwen4 の層を実装** — **完了**: gated attention (head_dim 256 のタイルカーネル)、gated DeltaNet (ヘッドごとの状態)、hyper-connection の grouped 演算、PLE (ゲートと depthwise conv)、MoE (top-k をデバイスで行い gate|up / down の 2 カーネルに融合)。合成モデル 6 種と実モデルで `verify cross` PASS、単体テスト 8 件: (a) gated attention (head_dim 256, GQA 16/2, paged, int8 KV), (b) gated DeltaNet (decode: ヘッドごとの状態 [128×128]×32 を rank-1 更新、prefill: チャンク再帰), (c) hyper-connection ミキサーの融合カーネル, (d) PLE (160 M 行のテーブルから 16 行 gather + norm + gate + depthwise conv), (e) MoE (top-8 の grouped GEMM。まず Q8_0 / int8、次に NVFP4), (f) int8 の出力ヘッド | `verify cross` (CUDA vs CPU) が合成モデルと実モデルで 1e-2 以内。`llm-server --backend cuda` で実モデルが応答 |
| M3 | **24 GB VRAM に収める** — **完了 (Q4_K)**: エキスパートを `llama-quantize --tensor-type ffn_*_exps=Q4_K` で再量子化し、エキスパートテンソル単位で 1 回のアップロード (確保単位の無駄を回避)、埋め込みは packed のまま、PLE テーブルはホスト (1 トークン 16 行)、KV は既定 512 ブロック。31 tok/s: エキスパートを NVFP4 (約 20 GB) で VRAM 常駐、dense 部は int8/FP8、PLE テーブルはホスト RAM からトークンごとに 16 行 (8 KB) 転送、KV は int8 | 実モデルが 1 枚で動作、`nvidia-smi` で VRAM < 24 GB |
| M4 | **投機的デコード (in-file MTP / DFlash2)** と起動オーバーヘッドの削減 — **in-file `blk.40` MTP + 262k int8 KV + QSA 完了**: CUDA Graph・射影融合・共有エキスパート内蔵・IEEE-754 `__half2` Q4_K MoE・exact-FP32 sub-warp hc ミキサー・SoA 2-bit スクリーニング・インライン状態スナップショットにより 512p **282.8 tok/s** (`--spec 5`) / **261.4 tok/s** (`--spec 4`)、4K live QSA **257.6 tok/s** 到達。外部 RadixArk DFlash2 + NVFP4 チェックポイント直接ロードが残る | 262k int8 KV で 250+ tok/s (**達成**: 最大 282.8 tok/s)。NVFP4 + DFlash2 で 300〜400+ tok/s |

M2 の各カーネルは `docs/ir/03-moe-speculative.md` の仕様と Basalt / Strata の設計 (`refs/`) が参照先です。GPU の検証は `PATH=/usr/local/cuda/bin:$PATH cargo build --release -p verify -p server -p bench --features cuda` でビルドし、`verify cross` (CUDA vs CPU) と `bench run --backend cuda` で行います。エキスパートの再量子化は `models/qwen4-35b-a3b-gguf/Q8_0-q4k-experts/` (Q8_0 のままだと 34 GB のエキスパートが 24 GB に載らない)。NVFP4 チェックポイント (RadixArk) と外部 DFlash2 のローダーは未着手で、これが Basalt と同じ NVFP4 帯域に届くための最終形です。

## 4. 計測方法

```bash
# CUDA 262k + int8 KV + in-file MTP (実モデル, 数値一致検証付き)
./target/release/bench run \
    --model models/qwen4-35b-a3b-gguf/Q8_0-q4k-experts/Qwen4-35B-A3B-Q8_0Q4K-00001-of-00002.gguf \
    --backend cuda --context-len 262144 --kv int8 --spec 5 --verify-spec \
    --prompt-tokens 512 --decode-tokens 256 --prompt-text "fn main() { ... }"
# CPU decode / prefill (実モデル)
./target/release/bench run --model models/qwen4-35b-a3b-gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
    --backend cpu --prompt-tokens 16 --decode-tokens 16
# 演算別の内訳
cargo run --release -p verify --example profile -- models/qwen4-35b-a3b-gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf 8 4
# GEMV のマイクロベンチ (スレッド数・重み保持形式別)
cargo run --release -p backend-cpu --example gbench -- 8192 2048 20 44
```

`bench run` は `--prompt-text` による任意プロンプト投入、および Basalt と同じ 3 種 (`--prompt-preset conversation|prose|structured`) の組み込みプリセットに対応済みです。自動計測・[docs/basalt-comparison.md](basalt-comparison.md) の対比表更新には `python3 tools/bench/basalt_compare.py` を使用します。
