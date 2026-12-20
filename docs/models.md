# 実モデル対応計画 — Qwen4-35B-A3B

`docs/plan.md` の設計に基づく実装が最終的に動かす**実モデル (real checkpoints)** と、その対応順・検証基準を定めます。2026-12-15 時点で **Unsloth GGUF の実 Qwen4-35B-A3B が CPU および CUDA (262,144 コンテキスト + grouped-64 int8 KV + QSA sparse indexer + in-file `blk.40` MTP 投機デコード) で動作し、llama.cpp オラクル等価性 (`verify check`)・スケジューラ不変性 (`verify sched`)・CUDA⇄CPU (`verify cross`)・投機一致 (`--verify-spec`) を通過**しています (§7)。まだ残るギャップは §3 に状態つきで示します。

---

## 1. 対応モデルと優先順位

対応は **① 公式 → ② NVFP4 → ③ Unsloth GGUF → ④ 無検閲 (abliterated)** の順で進めます。**公式 BF16 を数値参照の基準**とし、GGUF 系の基準 (オラクル比較・量子化検証の物差し) は **Unsloth** のリポジトリを使います。

| # | 種別 | リポジトリ | 配布形式 | 本実装での役割 | 状態 |
| :-: | :-- | :-- | :-- | :-- | :-- |
| 1 | **公式 BF16** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Safetensors (BF16) | **数値参照の基準**。以降の全チェックポイントをこれと比較する | 未対応 (Safetensors ローダー未実装) |
| 1 | **公式 FP8** | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Safetensors (block FP8 experts) | ① を FP8 にした公式版。FP8 パスの検証対象 | 未対応 (同上) |
| 2 | **NVFP4** | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | Safetensors (NVFP4 experts, キャリブレーション済み scale) | 32 GB 級 GPU 1 枚に収まる配布。FP4 パスの検証対象 | 未対応 (量子化形式未実装) |
| 2 | DFlash2 ドラフト | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Safetensors (ドラフトヘッド) | 投機的デコード用の補助モデル。単体では動かさず NVFP4 / BF16 に併用 | 未対応 (`SupportsMTP` フックのみ) |
| 3 | **Unsloth GGUF** | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | GGUF (`qwen4exp`) | **GGUF の基準**。llama.cpp オラクル比較・量子化検証はこのリポジトリで行う | **対応済み** — Q8_0 (CPU) および Q8_0+Q4_K experts (CUDA 262k + int8 KV + QSA + in-file `blk.40` MTP 最大 282.8 tok/s) で検証済み (§7) |
| 3.5 | **Basalt NVFP4 パック** | [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) / [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `.basalt` v2 (`qwen4exp`: NVFP4 experts v6 + `dense_i8` / `head_i8` / `hc_fp8` + `IQ4_NL` PLE) | 32 GiB 単一ファイル配布。GPU `ExpertTier` 自動常駐 + 0-VRAM `SuffixDrafter` | **対応済み** — `Qwen4-35B-A3B-NVFP4.basalt` で CUDA 262k + int8 KV 動作検証済み (§7.2) |
| 4 | 無検閲 GGUF | [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | GGUF | 派生 (abliterated)。ロード・生成の互換性のみ検証 | 未検証 (③ と同じ形式なので動作するはず) |
| 4 | 無検閲 GGUF | [huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) | GGUF | 同上 | 未検証 (同上) |

ライセンスは公式が Apache-2.0。各派生のライセンスはダウンロード時に各リポジトリで確認します。モデルファイルは `models/` 配下 (`.gitignore` 対象) に置き、コミットしません。

---

## 2. 各チェックポイントの詳細

### 2.1 ① 公式 BF16 / FP8 (Safetensors)

| 項目 | BF16 | FP8 |
| :-- | :-- | :-- |
| HF クラス | `Qwen4MoeForConditionalGeneration` (llama.cpp の converter は `Qwen4ForConditionalGeneration` / `Qwen4ExpForConditionalGeneration` も受付) | 同左 |
| 重み | BF16 (全テンソル) | エキスパートが block-scaled FP8、その他は BF16 |
| PLE テーブル | `ngram_embedding.safetensors` (行 128 次元、シャード分割) | 同一。シャード全体で 1 つのスカラー scale (`*.ngram_embedding.weight_scale`) |
| MTP | `mtp.*` テンソル (トランク後の 1 ブロック + draft vocab) | 同左 |
| トークナイザ | tiktoken (`tiktoken.model` + `merges.txt`) と Qwen 自身の `encoding_qwen4.py` | 同左 |
| 目安サイズ | 約 70 GB (35B × 2 B) | 約 35 GB |

* **BF16 が最初の目標**。本エンジンは現在 GGUF ローダーのみ (`crates/gguf`) で Safetensors ローダーは未実装 (`docs/plan.md` §3 の Base 層には GGUF / Safetensors の併記あり)。まずは llama.cpp の `convert_hf_to_gguf.py` で BF16 → GGUF (BF16 / F16) に変換したファイルを本エンジンと llama.cpp オラクルの両方に読ませ、**実重みでの `verify check` を通す**ことを第 1 関門とします。Safetensors 直接ロードは FP8 / NVFP4 のネイティブ形式と合わせて後続で追加します。
* **FP8** は llama.cpp と同じく BF16 へ逆量子化してから扱う方法 (オラクルと同一の結果が得られる) と、`QuantType::Fp8` をネイティブに扱う方法の 2 段階で検証します。いずれも BF16 の logits が物差しです。
* 35B の BF16 / FP8 は 32 GB GPU に載りません (SGLang の cookbook も 32 GB では無効化)。VRAM/RAM/SSD の MoE オフロード (計画 Engine A、現在は `SupportsMoE::last_expert_usage` のフックのみ) が前提になるため、最初の検証は **PLE テーブルとエキスパートをホスト RAM に置ける環境**で行います。

### 2.2 ② NVFP4 + DFlash2 (Safetensors)

* **RadixArk/Qwen4-35B-A3B-NVFP4**: ルーティングエキスパートが NVFP4 (16 値ごとの UE4M3 scale + ブロックごとの FP32 scale、キャリブレーション済み)。RTX 5090 (32 GB) でエキスパートを全て GPU に載せ、PLE テーブルのみホスト RAM に置く構成で動作実績があります (SGLang: `--trust-remote-code --qsa-indexer-dtype fp8_e4m3`、ホスト RAM 約 25 GiB)。BF16 / FP8 が 32 GB に載らないことから、**単一 GPU での実運用の中核**になる配布です。
* **RadixArk/Qwen4-35B-A3B-Dflash2**: DFlash 2 ブロックドラフター。SGLang では `--speculative-draft-model-path` として NVFP4 / BF16 に併用します。`docs/ir/03-moe-speculative.md` §3 の `SupportsMTP::draft` 差し替え口を通して実装しますが、これは**本モデル対応の最後** (投機的デコードは速度最適化であり、正しさの検証が先)。
* エンジン側の新規作業: `QuantType` に NVFP4 を追加、逆量子化 (FP4 → BF16/FP32) と Blackwell (SM120 以降) 向けの FP4 GEMV/GEMM カーネル、Safetensors ローダー (scale 付き block 量子化テンソル)。

### 2.3 ③ Unsloth GGUF (GGUF の基準)

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) はアーキテクチャ `qwen4exp` の GGUF で、llama.cpp / SGLang / Strata / vLLM の各種ベンチマークがこのリポジトリを参照しています。**本実装の GGUF 検証 (オラクル比較、量子化種別、分割ファイル、MTP 同梱ファイル) はすべてこのリポジトリを基準**にします。

| 量子化 | 用途 | 本エンジン |
| :-- | :-- | :-- |
| `BF16/` | ① との比較用 (量子化誤差なし) | 対応可 (逆量子化実装済み) |
| `Q8_0/` | **品質参照** (量子化版の物差し、PLE テーブルも Q8_0) | 対応可 |
| `UD-Q4_K_XL/` | **標準構成** (動的 2 シャード、33.74 GiB、各種ベンチの実績最多) | 対応可 (Q4_K / Q6_K 混在) |
| `UD-Q4_K_M`, `UD-Q5_K_M`, `UD-Q5_K_XL`, `UD-Q6_K_XL` | 中間ビット幅 | 対応可 |
| `UD-IQ4_XS`, `UD-IQ3_S`, `UD-IQ3_XXS`, `UD-IQ2_M`, `UD-IQ2_XXS`, `UD-IQ1_M`, `UD-IQ1_S` | 低ビット i-quant | **対応済み** (`crates/gguf` で逆量子化実装・`dequant_oracle` 一致、CPU/CUDA カーネル実装済み；§8 参照) |

* ほとんどの量子化は `-00001-of-00002.gguf` / `-00002-of-00002.gguf` の 2 シャード分割。**分割 GGUF のロード**は実モデル対応で最初に必要になる機能です。
* 同梱ファイル: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (in-file MTP ドラフター、別ロード)、`mmproj-BF16.gguf` (ビジョン、`qwen3vl_merger`、`SupportsVision` は予約のみ)。
* 最初の目標は **`Q8_0` で `verify check` を通すこと** (量子化誤差が最小で、オラクルとの差分が実装バグに帰属しやすい)。次に `UD-Q4_K_XL` を標準構成として検証します。

### 2.4 ④ 無検閲 (abliterated) GGUF

[orcarouter](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) と [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) の 2 リポジトリ。いずれも公式重みに対して拒絶応答を減らす加工 (abliteration) を施した派生で、**アーキテクチャ (`qwen4exp`) とトークナイザは公式 / Unsloth と同一**であることを前提に、③ の実装がそのまま通るかを確認する対象です。

* 検証は ③ と同じゲート (同一ファイルを llama.cpp オラクルと比較、`verify sched`、`verify cross`) のみ。**BF16 との比較は行いません** (重みが意図的に異なるため)。
* 確認事項: テンソル名・量子化種別が Unsloth と同じ規約か、チャットテンプレートや特殊トークンが変更されていないか、シャード構成。

---

## 3. 実モデルをロードするために必要な作業 (既知のギャップ)

`docs/review/REVIEW.md` §3「実モデル互換性のギャップ」とコード上の拒否点を、対応順に沿って整理します。いずれも黙って誤った結果を出さないフェイルクローズですが、① の BF16 GGUF を通すには **3.1〜3.4 が必須**です。

| # | ギャップ | 現状 | 影響するティア |
| :-: | :-- | :-- | :-- |
| 3.1 | **QSA indexer** (sparse attention, 実モデルは `compress_ratio = 4`, `top_k = 2048`) | **対応済み**: 262,144 コンテキスト対応の top-k 選択本体を CPU / CUDA 両方に実装。CUDA 側は INT8+FP16 プール圧縮 (82.5 MiB) で `qwen4_qsa_262k_matches_cpu` が **2048/2048 完全一致**、実モデル 4K prompt live QSA で **257.6 tok/s** (`0 mismatches`) | — |
| 3.2 | **PLE conv1d の 3D 重み** `[kernel, 1, hc_dim]` | **対応済み**: ローダーが `[channels, taps]` に正規化 (Unsloth のファイルは 2D) | — |
| 3.3 | **DeltaNet の tiled V 順序** (`H_k < H_v`) | **対応済み**: 実モデルは `H_k = 16, H_v = 32`。V ヘッド `j` に キー ヘッド `j % H_k` を対応させ、合成モデル (Hk 1/2, Hv 4) と実モデルの両方でオラクルと一致 | — |
| 3.4 | **CUDA attention の `head_dim > 32`** (実モデルは 256) | **対応済み**: head_dim 256 専用タイルカーネル + grouped-64 int8 KV + QSA sparse attention 実装済み | — |
| 3.5 | **分割 GGUF** (`-00001-of-NNNNN.gguf`) のロード | **対応済み** (`gguf::file::open_shards`): ファイル番号は 1 始まり、`split.no` は 0 始まり | — |
| 3.6 | **Safetensors ローダー** | 未実装 (plan.md §3 の Base 層にのみ記載) | ① ② |
| 3.7 | **FP8 / NVFP4 の逆量子化とカーネル** | `QuantType::Nvfp4` / `E4M3` は Hy4-flash 向けに bit-exact 逆量子化・CUDA/AVX2 カーネル実装済み。Safetensors 向け block-FP8 ローダーは未対応 | ① FP8, ② |
| 3.8 | **IQ 系 i-quant** の逆量子化 | **対応済み**: `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M` を `crates/gguf/src/dequant.rs` (`dequant_oracle` max rel 0)・AVX2/CUDA カーネルに実装済み | — |
| 3.9 | **DFlash2 / MTP ドラフター** | **in-file `blk.40` MTP・DSpark 対応済み**: DeltaNet/conv リカレント状態のスナップショット・ロールバック付き Qwen4 `blk.40` MTP (`--spec 4`)、`.basalt` DFly2、DeepSeek-V4.1 `DSpark` (`--dspark`) を実装。外部 Safetensors DFlash2 は未対応 | ② の DFlash2 |
| 3.10 | **MoE オフロード** (VRAM / RAM / SSD) | **対応済み (`.basalt`)**: Hy4-flash・DeepSeek-V4.1 (`.basalt`) 向け GPU ティア + NUMA CPU ティア + 3 階層 SSD コールドエキスパートキャッシュ (`HostExpertCache`・`--ram-reserve-mib`) 実装済み (§8) | — |
| 3.12 | **CUDA バックエンドの Qwen4 層** | **対応済み**: attention (head_dim 256, タイルカーネル, grouped-64 int8 KV, QSA top-k), DeltaNet (インラインスナップショット付き), hyper-connection (exact-FP32 sub-warp), PLE, MoE (IEEE-754 `__half2` Q4_K + 共有エキスパート内蔵), in-file `blk.40` MTP。RTX PRO 4000 Blackwell で 262k + int8 KV 非投機 **119.1 tok/s** / MTP **261.4〜282.8 tok/s** (`docs/perf.md`) | — |
| 3.11 | **F16 / BF16 のメモリ** | 16 bit 浮動小数点テンソルは 1 MiB 以上なら packed のまま保持し GEMV で行変換 (36B パラメータの F16 展開を避ける)。小さいテンソルは F32 に展開 | ① BF16 (GGUF 化時) |

---

## 4. 検証基準

計画 §6「数値検証なしの最適化を禁止」を実モデルに適用します。ティアごとに次のゲートを通過します。

1. **同一重みの等価性 (ハードゲート、全ティア必須)**: 同じチェックポイントを llama.cpp オラクルで読ませた出力と、本エンジンの greedy トークン列が全ステップ argmax 一致、かつ max |Δlogit| ≤ 1e-2 (`verify check`)。Safetensors 系は変換後の GGUF をオラクルに与えます。
2. **BF16 との比較 (ソフトゲート、② ③ の量子化版)**: ① BF16 の logits と比較し、KLD と top-1 一致率を記録。閾値は量子化ビット幅ごとに設定 (Q8_0 は最も厳しく、Q4 系は緩く)。参考として Basalt の NVFP4 パックは BF16 対比で KLD 0.0721 / top-1 93.71% を報告。
3. **スケジューラ不変性**: `verify sched` — chunked prefill / バッチ / RECOMPUTE プリエンプション / prefix 共有が single-sequence の full prefill と bit-identical。
4. **CUDA ⇄ CPU**: `verify cross` — CUDA カーネル (GEMV / GEMM / paged attention) と CPU FP32 参照の最大 logit 誤差 ≤ 1e-2。
5. **実動作確認**: `/v1/chat/completions` と `/v1/messages` でストリーミング生成、ツール呼び出し、reasoning parser (Qwen の thinking タグ) が llama.cpp の出力と整合。

② ④ は ① のゲート通過後に、それぞれ独立した `verify` 対象として CI に追加します。実モデルは巨大なため、CI の通常実行には含めず、`--ignored` テスト (`qwen4_bisect` と同じ形式) とします。

---

## 5. ダウンロード

`hf` (Hugging Face CLI) を使います。`models/` は `.gitignore` 対象です。

```bash
# ① 公式 (BF16 を先に)
hf download Qwen/Qwen4-35B-A3B        --local-dir models/Qwen4-35B-A3B
hf download Qwen/Qwen4-35B-A3B-FP8    --local-dir models/Qwen4-35B-A3B-FP8

# ② NVFP4 と DFlash2 ドラフター
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# ③ Unsloth GGUF (基準: Q8_0 と UD-Q4_K_XL、MTP ドラフター)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" "UD-Q4_K_XL/*" "MTP/*" \
   --local-dir models/Qwen4-35B-A3B-GGUF

# ④ 無検閲 (abliterated) GGUF
hf download orcarouter/Qwen4-35B-A3B-abliterated-GGUF       --local-dir models/Qwen4-35B-A3B-abliterated-orcarouter
hf download huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF --local-dir models/Qwen4-35B-A3B-abliterated-huihui

# ① BF16 → GGUF 変換 (オラクルと本エンジンの両方に読ませる)
python3 refs/llama.cpp/convert_hf_to_gguf.py models/Qwen4-35B-A3B --outfile models/Qwen4-35B-A3B-BF16.gguf --outtype bf16
```

---

## 6. 対応の進め方 (まとめ)

1. **① 公式 BF16**: §3 の 3.1〜3.4 を実装し、変換した BF16 GGUF が llama.cpp オラクルと一致 (`verify check`)。ここで実重みの数値参照が確定。
2. **① 公式 FP8**: BF16 逆量子化パスで一致確認後、ネイティブ FP8 を検証。
3. **② NVFP4**: Safetensors ローダーと FP4 逆量子化・カーネルを追加し、BF16 との KLD / top-1 を測定。DFlash2 は最後。
4. **③ Unsloth GGUF**: 分割ロード (3.5) を実装し、`Q8_0` → `UD-Q4_K_XL` の順で `verify check`。GGUF 基準として確立。
5. **④ 無検閲 GGUF**: ③ の実装でそのまま通ることを確認 (同一ファイルのオラクル比較のみ)。

③ は ② より前に進めても問題ありません (GGUF ローダーは既にあり、③ の成果が ② のオラクル比較にも使えるため)。ただし**数値の物差しは常に ① の BF16** です。

---

## 7. 検証結果 (実 Qwen4-35B-A3B, 2026-12-13, CPU 88 スレッド)

対象は Unsloth GGUF `Q8_0` (2 シャード, 60 GB)。llama.cpp の CPU 実装は量子化重みの GEMV で**活性を Q8_1 (int8) に丸める**ため、Q8_0 のままのオラクル比較は参照側の量子化誤差 (実モデルで max |Δlogit| ≈ 1.7, mean ≈ 0.16) を含みます。そこで `llama-quantize --allow-requantize --pure --keep-split` で同じ重みを **F16** に変換したファイル (llama.cpp は F16 重みに f32 活性の混合ドットを使う) を物差しにします。BF16 は逆に llama.cpp が活性を bf16 に丸めるため密な参照には使えません (合成モデルで |Δ| ≈ 0.1)。

| ゲート | 結果 |
| :-- | :-- |
| `verify check` F16 (16 トークン, 8 ステップ) | max \|Δlogit\| **4.1e-4**、argmax 全ステップ一致 (許容 1e-2 で PASS) |
| `verify check` Q8_0 (6 トークン, 4 ステップ) | max 1.7e0 / mean 1.6e-1、argmax 3/4 — オラクル側の活性量子化による (上記) |
| `verify sched` F16 | chunked prefill / 3 系列 batch + RECOMPUTE プリエンプションともに single-sequence と **bit-identical** |
| 合成モデル (実モデルの次元, F32 / F16) vs オラクル | 1.6e-4 / 2.2e-4 (`cargo test -p verify --test qwen4_bisect -- --ignored`: `real_dimensions`, `tiled_v_heads`, `qsa_dense_within_budget`, `quantized_qwen4`) |
| トークナイザ vs `llama_tokenize` (llama.cpp) | 英語・日本語・韓国語・中国語・ロシア語・絵文字・コード・記号 17 行 + 特殊トークン 3 行で **完全一致** (`tokenizer.ggml.pre = "qwen4"`) |
| サーバ (`/v1/chat/completions`, `/v1/messages`, SSE) | 「フランスの首都は?」→ thinking の後に "The capital of France is Paris."、`<|im_end|>` で停止 (finish_reason `stop`)。日本語の応答も正常。Q8_0 で CPU 3.9 tok/s (約 0.26 秒 / トークン、`docs/perf.md`) |

実モデル対応で見つかった不具合 (いずれも修正済み):

* **分割 GGUF の番号付け**: ファイル名は 1 始まり (`-00001-of-00002`)、`split.no` は 0 始まり。
* **`block_count = 41` は MTP ブロックを含む**: トランクは `block_count - nextn_predict_layers = 40`。
* **チャットテンプレート**: HF の `{% generation %}` タグと `dict.get()` を minijinja は解釈できないため、`if true` / `endif` と `get()` 関数に書き換えてから描画。
* **特殊トークン**: `token_type` が CONTROL / USER_DEFINED の語を特殊トークンとして登録していないと `<|im_start|>` が分割され、モデルが `<|im_end|>` を特殊トークンとして出力しない (生成が止まらない)。
* **SSE のチャンク**: OpenAI 互換の `delta` ではなく `message` を送っていた。
* **リカレント状態の残留**: 終了した要求の DeltaNet 状態・conv 履歴を破棄していなかった (メモリリーク)。`verify sched` は要求 ID を再利用するため、残留状態が偽の不一致 (|Δ| ≈ 1〜6) を出していた。両エンジンで終了時に `reset_recurrent_state` を呼ぶように修正。

### 7.1 CUDA 262k + int8 KV + QSA + in-file MTP 検証結果 (2026-12-15, RTX PRO 4000 Blackwell 1 枚)

対象は `models/qwen4-35b-a3b-gguf/Q8_0-q4k-experts/Qwen4-35B-A3B-Q8_0Q4K-00001-of-00002.gguf` (`--context-len 262144 --kv int8`)。

| ゲート / 計測 | 結果 |
| :-- | :-- |
| `verify cross` (合成実次元 `q4-realdims-q8`, `LK_KV_DTYPE=int8`, 8 ステップ) | max \|Δlogit\| **4.654e-3**、argmax 不一致 **0** (許容 `1e-2` PASS) |
| `verify cross` (`synthetic-moe-shared-Q4_K_M` / `Q8_0`) | **2.102e-3** / **1.669e-6**、argmax 不一致 **0** (PASS) |
| `qwen4_qsa_262k_matches_cpu` (INT8+FP16 QSA プール, 262k 構成) | **2048/2048** 選択インデックス完全一致 (`0.231 ms/層`) |
| `speculative.rs` リカレント状態ロールバック (`qwen4_recurrent_spec_rollback_{cpu,cuda}`) | CPU **0.000e0** / CUDA FP32 KV **1.110e-6** / CUDA int8 KV **2.312e-3** (5/5 PASS) |
| `bench run` 非投機ベース (`prompt 512` / `4096 live QSA`) | **119.1 tok/s** / **108.7 tok/s** |
| `bench run` in-file `blk.40` MTP (`--spec 5` / `--spec 4`, `--verify-spec`) | Rust コード 512p: **282.8 / 261.4 tok/s**、QA 512p: **274.1 / 263.6 tok/s**、文章 512p: **246.9 / 244.3 tok/s**、4K live QSA: **257.6 / 242.4 tok/s** (すべて **0 mismatches**)。コールド 32p 自然プロンプト (`--spec 4`): **138〜152 tok/s** (accept 38〜43%) |

### 7.2 `.basalt` v2 パック (`qwen4exp`: `Qwen4-35B-A3B-NVFP4.basalt` / `Qwen3.8-Flash-Next-Basalt`)

`jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB) および `jesdga/Qwen3.8-Flash-Next-Basalt` (`Qwen3.8-FN-NVFP4-DQ6_K.basalt`) の `.basalt` v2 パックに直接対応しています。

* **メタデータ / 重みロード**: `meta.arch` 省略時に `meta.gguf_kv["general.architecture"] == "qwen4exp"` へフォールバック。`dense_i8` (BF16 の QSA `indexer.{q,k}_proj` は `dense` プールを優先) / `head_i8` / `hc_fp8` (E4M3FN + BF16 スケール、`hc_*_inject` と結合) を Q8_0 へロードし、`dense.index` の `kind=5` FP16 (`ple_conv1d`) および `gguf` セクションの `IQ4_NL` PLE テーブル (ホスト常駐 + バックグラウンド page-cache ウォーミング) を処理します。
* **NVFP4 MoE + 自動エキスパートティア**: `.basalt` モデルでは CUDA 起動時に自動で `--host-experts` 経路に入り、KV キャッシュ確保後の空き VRAM (単 GPU またはピア GPU 含む) に NVFP4 `ExpertTier` を展開・全量常駐します (`--expert-profile qwen4exp-40x256.prof` / `qwen4exp-48x512.prof` 対応、`--record-expert-profile` 対応)。
* **テキスト専用サービングと投機デコード**: 同梱の `vision/mmproj` (`qwen3vl_merger`) はテキスト専用サービング時にフェイルセーフにスキップ (画像入力や明示的 `--mmproj` はフェイルクローズ)。未仕様の `q2_0` MTP セクションはフェイルクローズでスキップし、0-VRAM の損失なし `SuffixDrafter` (`--spec 4` 既定、`--spec 0` / `--no-suffix-draft` で無効化可) を有効化します。
* **チャットテンプレート**: `.jinja` セクションや `tokenizer.chat_template` が省略され `tokenizer.chat_protocol == "qwen4"` のみ記載されるパックでも、クリーンルーム Qwen4 ChatML テンプレート (`<think>` / `enable_thinking` / `reasoning_effort` / `tools` 対応) を自動適用します。

| 検証項目 (RTX PRO 4000 Blackwell 24 GB, `--context-len 262144 --kv-blocks 16384 --kv int8 --max-seqs 1 --host-experts`) | 実測結果 |
| :-- | :-- |
| 合成 `qwen4exp` `.basalt` テスト (`cargo test --release -p verify --features cuda --test qwen4_basalt`) | スケジューラ不変性 PASS、CUDA 全量ティア vs CPU **max \|Δ\| 3.538e-3** (`argmax_mm = 0`)、部分ティア + `HostExpertCache` **max \|Δ\| 4.242e-3** (`argmax_mm = 0`) |
| 起動・VRAM 常駐 (`Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB) | 起動 **16.0 s**、単 GPU 上に **10,240 / 10,240** NVFP4 エキスパート (16.875 GiB) + 262k int8 KV が **100.0% VRAM 常駐** (`live_bytes = 21.28 GiB / 23.43 GiB`、`tier_misses = 0`、`cpu_pairs = 0`) |
| ライブ HTTP 生成 (`/v1/chat/completions`, SSE, `/v1/messages`, `SuffixDrafter --spec 4`) | 日本語 thinking (`東京`) / 英語 `enable_thinking: false` (**75.7 tok/s**) / 日本語 SSE / Anthropic `/v1/messages` (`17 * 23 = 391`, **72.9 tok/s**) すべて `stop` / `end_turn` で正常完了 |
| HTTP サーバ (`/health`, `/v1/chat/completions`, `/v1/messages`, stream true/false) | 全経路 PASS (既定 `spec_k=4`、Rust コードストリーミング 128 tok で **~191 tok/s**, accept 60.3%) |

開発用ツール: `cargo run -p gguf --example dump -- <file.gguf> [--tensors|--shards]` (メタデータ・テンソル一覧)、`cargo run -p llm-tokenizer --example tokenize -- <file.gguf>` (トークン ID、`--template` でチャットテンプレートを書き出し)、`refs/oracle/llama_tokenize` (llama.cpp 側のトークナイザ、`LLAMA_ORACLE_SPECIAL=1` で特殊トークンを解析)。

---

## 8. DeepSeek-V4.1-Flash-1214 (`deepseek41`, 2026-12-16)

763B 総パラメータ（MoE 552B + Engram 196.6B、全 48 層 MoE / 512 エキスパート / top-8）の `deepseek41` アーキテクチャをクリーンルーム仕様書（`docs/ir/05-deepseek41.md`・`docs/ir/06-quant-and-stq.md`）に基づき実装済み。

### 対応配布マトリクス（4 作者）

| 軸 | `.basalt` | `.gguf` | 対応状況 |
| :-- | :-- | :-- | :-- |
| 公式・定番・安定 | `jesdga/DeepSeek-V4.1-Flash-1214-Basalt` (v5 / MXFP4・IQ・MXFP8 Engram) | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` (UD-Q2_K_XL / IQ3 / IQ2 / IQ1) | **実装・合成検証済み** |
| 速度・精度 | `Xylolabs/DeepSeek-V4.1-Flash-1214-Basalt` (v8 `STQ-Trellis PAIR1`, 1.5〜4.0 bpw) | `AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF` & `GSQ-RCO-GGUF` | **実装・合成検証済み** |

### 検証ゲート結果（合成 6 層 `deepseek41` + 合成 `.basalt` v8 STQ + `dequant_oracle`）

- `dequant_oracle`: `MXFP4`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `Q5_K`, `Q6_K` を含む全 23 型が `refs/oracle/ggml_dequant` と **`max rel 0e0`** 一致。
- `deepseek41_matches_llama_cpp`: `2tok-f32` **2.623e-6** / `24tok-f32` **1.907e-6** / `Q8_0`・`MXFP4` 全ステップ `argmax_mm=0`。
- `deepseek41_scheduler_and_cuda_parity`: chunked prefill (`cap=5`) + 2 系列バッチ **`0.000e0`** (bit-identical)、CUDA ⇄ CPU F32 **1.187e-3** / MXFP4 **4.335e-3** (`argmax_mm=0`)。
- `deepseek41_three_tier_offload_and_prof_parity`: 排他的 VRAM/RAM 配置 + 3 階層 SSD オフロード + `.prof` 採取/ウォームアップ、3-tier vs full GPU **`0.000e0`** (bit-identical) / vs CPU **4.335e-3** (`argmax_mm=0`)。
- `deepseek41_basalt_v8_stq_pair1_and_mxfp8_engram_end_to_end`: `.basalt` v2 コンテナ + `experts.layout` v8 可変ビット幅 `STQ-Trellis PAIR1` + `MXFP8` (type 43) Engram + 3 階層 CUDA ⇄ AVX2 `q15` CPU **1.331e-4** (`argmax_mm=0`)。
- マルチアーキ CUDA ビルド: `LK_CUDA_ARCHES="compute_86,code=sm_86;compute_120a,code=sm_120a"` により Ampere (`sm_86`, RTX 3090) と Blackwell (`sm_120a`, RTX PRO 4000 / 6000) の両方でビルド・検証済み。
