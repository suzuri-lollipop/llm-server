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

## 4. GPU メモリ構成 (RTX PRO 4000 Blackwell 24 GB × 2 の 1 枚)

* dense 重み (Q8_0 + F32 + BF16 head): 約 11 GiB 常駐。KV は 14.6 KB / トークン。
* **エキスパートティア**: 2,352 スロット × 3.98 MB = 8.7 GiB (全 20,992 個の 11%)。同梱のルーティングプロファイル
  (`refs/basalt/data/profiles/hy4flash-42x512.prof`) で事前充填し、以降は「2 回連続で miss したエキスパート」がコピーストリームで
  スロットを得る (使用回数ベースの置換)。さらにmiss した分は PCIe 経由でストリーム (1 回 4 MB ≈ 360 µs)。
* エキスパートと Engram テーブルはページロック RAM に置き、GPU は直接読む (`--no-stage-experts` で無効化)。
* `--cpu-experts` で miss を CPU コア (AVX2 NVFP4 GEMV) が GPU と並列に計算。ただし **このマシンの CPU は
  governor (schedutil passive) のため全コア負荷でも 1.2 GHz のまま**で、効果が出ない (下記)。`sudo cpupower frequency-set -g performance`
  で変わり得る。

## 5. 性能 (実測, 2026-12-14)

| 項目 | 結果 |
| :-- | :-- |
| 起動 | エキスパート staging 85 s + Engram staging 107 s + 重み 13 s (mmap のため短い) |
| decode, 1 ストリーム | **4.9 tok/s** (プロファイル充填 + LRU) |
| decode, 4 / 8 ストリーム | 集計 **13.4 / 18.6 tok/s** (要求ごと 3.3 / 2.3 tok/s)。スループットは伸びるが要求ごとの速度は下がる |
| 4.4K トークンの prefill | 約 40 tok/s (110 s)。tiled MoE カーネルで 165 → 54+33 ms / 層、indexer を並列化 |
| プロンプト到着時の既存ストリーム | decode 優先 + chunked prefill で停止しない (_kv 不足時は cold prefix を退避: `admission_evicts_cold_prefixes`) |

### 並列時の要求ごとの速度低下の原因 (vLLM との違い)

vLLM は全重みが HBM にあり、バッチを増やしても 1 ステップの重み読み出しはほぼ一定です。このモデルはエキスパート
77.8 GiB が VRAM に載らず、**miss したエキスパートの PCIe 転送がステップ時間に比例して増える**ため、バッチが大きいほど
1 ステップが遅くなります。測定では 8 ストリームで hit rate 65〜73%。要求ごとの速度を維持するには:

1. **PCIe 転送をステップあたり一定にする**: prefill をリングバッファでストリームする (現状は prefill で全エキスパートをスロットに充填し、
   層ごと 512 × 360 µs = 7.6 s / チャンク)、miss を CPU ティアで処理する (`--cpu-experts`、CPU のクロック固定が必要)、
   2 枚目の GPU を peer のエキスパートティアにする (Basalt の TP2 と同じ構成、slots 2.3 倍)。
2. **スロット当たりの byte を減らす**: スロットをゲート / up / down で分け、down だけを常駐させるなどの部分常駐。
3. **ホスト側のオーバーヘッド**: ルーターの D2H (`get_floats`) を層ごとに同期している。GPU 側で sigmoid + bias + top-k を
   行い、ids だけを受け取れば同期が減る。

## 6. 使い方

```sh
cargo build --release -p server --features cuda
./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts \
    --expert-profile refs/basalt/data/profiles/hy4flash-42x512.prof --context-len 8192 --kv-blocks 512 --max-seqs 8
```

`--expert-slots N` (ティアのスロット数、既定は予約 4 GiB を除いて最大)、`--vram-reserve-mib`、`--no-stage-experts`、
`--cpu-experts`。CPU 参照は `--backend cpu` (NVFP4 はスカラー逆量子化なので約 1 tok/s)。

## 7. 未対応 / 既知の制限

* vision (`vision/mmproj`) と DFly2 ドラフター (`dfly`) は読み込まない。
* KV は FP32 のみ (Basalt の `--kv fp8` 相当は未実装)。
* `--max-context` 1M は KV プール次第。indexer の選択はホスト側 (Rust、並列) で、prefill が長いとボトルネックになる。
* エキスパートティアは 1 GPU。2 枚目は未使用。
* ルーティングの softmax モード (`expert_gating_func = 1`) は実装済みだが実パックでは未検証。
