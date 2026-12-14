# Hy4-flash (`hy4flash`) — Basalt パックの並列推論実装

Tencent Hy4-flash を Basalt 配布の `.basalt` パック (`jesdga/Hy4-flash-NVFP4`, 148.5 GiB) から読み、
本エンジンの High-Throughput エンジン (継続的バッチング) で動かす実装です。2026-12-14 時点の状態を示します。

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

* dense 重み (Q8_0 + F32 + BF16 head): 約 11 GiB 常駐 (GPU0)。KV は 14.6 KB / トークン。
* **エキスパートティア**: GPU0 ローカル + **GPU1 compute peer** にホットエキスパートをインターリーブ配置
  (プロファイル `refs/basalt/data/profiles/hy4flash-42x512.prof` で事前充填、使用回数ベース置換)。
  実測で local 3090 + peer 6051 = 9141 スロット。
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

| 項目 | 結果 |
| :-- | :-- |
| decode, 1 ストリーム | **16.4 tok/s**（lossy routing 有効で **~26–28**） |
| decode, 4 ストリーム | 集計 **42.9 tok/s** (要求ごと 10.7) |
| decode, 8 ストリーム | 集計 **68.6 tok/s** (要求ごと 8.6)、lossy routing 有効で **77.6 / 9.7** |
| 投機的デコード | accept 49.8%、平均 2.14 トークン/ラウンド |
| プロンプト到着時の既存ストリーム | decode 優先 + chunked prefill で停止しない。decode 同居時の piggyback prefill は 256 トークンに制限 (tail ITL 維持)、単独 prefill は full chunk |

**並列時の要求ごと速度低下は解消**: 16.4 → 10.7 → 8.6 tok/s/req (8 ストリームで集計 4.2 倍)。
以前 (4.9 → 3.3 → 2.3) の「半分以下になる」問題は、(1) DFly2 投機で 1 ラウンド複数トークン確定、
(2) compute peer で GPU1 のローカル HBM を使い P2P 読み取りを回避、(3) バックグラウンドフィルで PCIe 転送を
クリティカルパス外へ、(4) prefill piggyback 制限で decode の ITL を保護、ことで解決した。

### 検証ゲート

* `hy4_oracle` (合成 `hy_v4_flash` vs llama.cpp): 3/3 合格 (F32 max |Δlogit| ~2.7e-7)。
* `verify sched`: chunked prefill / バッチ / プリエンプションが single-sequence と **bit-identical**。
* `verify cross` (CUDA vs CPU): PASS。CI 全ゲート PASS。
* 実パック出力は Basalt greedy と一致 ("The user is asking for the capital of France ... The capital of France is Paris")。

### Basalt lossy decode routing の採用 (`docs/p2p.md` と併読)

本家 Basalt の `route_lossy.hpp` / `route_tail_skip.cu` / `router.cu` を採用し、decode 窓限定で
「少しの精度と引き換えに miss エキスパートを大幅削減」する 2 つの opt-in ルーティングを実装:

* `--route-tail-skip R` (`LK_ROUTE_TAIL_SKIP`): あるエキスパートが GPU 非駐留で、かつ窓内でそのエキスパートを
  名指す全エントリがルーター重み順位 R 以下（0 始まり、top-k 中）ならスキップ（重み 0）。
  `hy4_moe_ffn` でホスト側フィルタ（ids/weights は既にホスト）。top-16 なら R=8〜15 が目安。
* `--route-prior L` (`LK_ROUTE_PRIOR`): 駐留エキスパートの選択スコアに L を加算して top-k が駐留を優先
  （重みはルーター本来のまま）。`k_hy4_route_topk` で実装、decode/verify (t≤32) 限定、prefill は厳密ルーティング。

実測（`--route-tail-skip 8`）: 単体 ~26–28 tok/s（従来 22）、8 ストリーム集計 77.6 / 要求ごと 9.7。
ティアヒット率 86–95%、CPU miss 計算ほぼ半減。品質は維持（17×23=391、フランスの首都、俳句とも正常）。
`--route-prior` はヒット率を 95% まで上げるが、decode は NVFP4 エキスパート計算自体（ffn ~49ms）が
律速になるため速度はほぼ変わらず、opt-in とした。

**50 tok/s への残ギャップ**: dense Q8_0 GEMV は既に 597–894 GB/s（ピーク 621 GB/s 付近）で律速でない。
律速は **NVFP4 エキスパート計算**（ffn ~49ms、CUDA コアのスカラー逆量子化）。本家 Basalt は
`nvfp4_grouped_mma.cuh`（テンソルコア MMA）を使う。次の高速化は (1) NVFP4 MoE のテンソルコア化、
(2) ドラフターヘッドの 2-bit スクリーニング（`q80_screen.hpp`、drafter head 8ms→~1ms）、
(3) より速い HBM/CPU（本家 5090 は 1.79 TB/s）。本機（621 GB/s、Xeon 2.5GHz）では ~28 tok/s が現状の実用上限に近い。

## 6. 使い方

```sh
cargo build --release -p server --features cuda
./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts \
    --expert-profile refs/basalt/data/profiles/hy4flash-42x512.prof --context-len 8192 --kv-blocks 512 --max-seqs 8
```

`--spec N` (投機ドラフト数、既定 5、0 で無効)、`--route-tail-skip R` / `--route-prior L` (lossy decode routing、既定 off)、
`--expert-slots N`、`--vram-reserve-mib`、`--no-stage-experts`、`--cpu-experts` / `--no-cpu-experts`、`--pin-experts`、
`LK_NO_PEER=1` (compute peer 無効)。CPU 参照は `--backend cpu`。
速度優先の推奨: `--host-experts --route-tail-skip 8`（品質わずかにトレード）。

## 7. 未対応 / 既知の制限

* vision (`vision/mmproj`) は読み込まない (DFly2 ドラフターは対応済み)。
* KV は FP32 のみ (Basalt の `--kv fp8` 相当は未実装)。
* `--max-context` 1M は KV プール次第。indexer の選択はホスト側 (Rust、並列) で、prefill が長いとボトルネックになる。
* ルーティングの softmax モード (`expert_gating_func = 1`) は実装済みだが実パックでは未検証。
* compute peer は P2P が有効な 2 GPU 構成で動作。単一 GPU / P2P 不可の場合は自動的にローカルティアへフォールバック。
