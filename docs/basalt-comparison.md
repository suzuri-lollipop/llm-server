# Basalt vs llm-server モデル別性能対比表（Decode / Prefill）

> **運用ルール（必須）**: デコード・プレフィル・スケジューリング・量子化・投機的デコード・MoE 階層配置・KV キャッシュ等に影響する改善・変更を行ったら、**同じ変更内で必ず本ドキュメントの比較表（必要に応じて [README.md](../README.md) も）を更新する**こと。規定は [AGENTS.md §1・§3・§4.3・§9](../AGENTS.md) に定める。

---

## §0 更新ルールと計測規約

1. **同一コミット/PR での更新義務**
   * 推論速度に影響するコード変更を行った場合、`bench compare`（統計的有意性検証）・数値ゲート（`scripts/ci.sh` / `verify sched --tolerance 0` / `verify cross`）に加えて、対象モデルの実測 **Decode 速度 (`tok/s`)** と **Prefill 速度 (`tok/s` および `TTFT`)** を計測して本表を更新する。
2. **Decode と Prefill の分離定義**
   * **Prefill 速度 (`tok/s`)**: `prompt_tokens / ttft_s`（`bench run --json` の `prefill_tok_s`、HTTP SSE では「リクエスト送信開始 → 最初の非空 content / reasoning デルタ到着」を `ttft_s` として算出）。
   * **Decode 速度 (`tok/s`)**: `bench run --json` の `decode_tok_s`（`decode_tokens / decode_elapsed_s`）、または HTTP SSE での **TTFT を除外した** 生成区間速度 `(completion_tokens - 1) / (t_last - t_first)`。1 トークンのみの出力は TTFT と分離できないため Decode 計測対象外とする。
3. **公式推奨サンプリングパラメータの使用義務（必須）**
   * 速度ベンチマーク（`bench run`, `bench compare`, `tools/bench/basalt_compare.py`, HTTP SSE 計測）では、**必ず各モデルの公式推奨サンプリングパラメータ（`temperature`, `top_p`, `min_p`, `top_k`, `min_k` 等）を使用**する。
   * `bench` CLI および `tools/bench/basalt_compare.py` は既定で下記の公式推奨プロファイルを自動適用する（`basalt_compare.py` では `--allow-non-official` なしの上書きを拒否）。greedy (`temperature=0.0`) は数値等価性・`--verify-spec` 検証専用とし、速度比較には使わない。
4. **比較条件の明記・非推定原則**
   * 必ずハードウェア（GPU 型番・枚数 / CPU）、モデル形式（`.basalt` vs `.gguf` と量子化）、`--kv`、`--context-len`、ドラフター（`DFly2` / `DFlash2` / `blk.40 MTP` / `DSpark` / `SuffixDrafter` / なし）、ルーティング方式（`lossless` vs `--route-tail-skip R`）、サンプリング設定（`temp` / `top_p` / `min_p` / `top_k` / `min_k`）、プロンプト条件（`conversation` / `prose` / `structured`、入出力長）、同時実行数（`B=1`, `B=4`, `B=8`, 混在）を併記する。
   * 量子化・ドラフター・KV 型が異なる参照比較では**条件差を明記**する（例: `GGUF Q8_0+Q4_K` + `blk.40 MTP` vs `.basalt NVFP4` + `DFlash2`）。
   * 未計測セルは推定や補間で埋めず、必ず **`未計測 (<理由>)`** と記載する。

### §0.1 モデル別 公式推奨サンプリングパラメータ

| モデル / プロファイルキー | `temperature` | `top_p` | `min_p` | `top_k` | `min_k` | 備考 / 公式ソース |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B Thinking** (`qwen4` / 既定) | `1.0` | `0.95` | `0.0` | `20` | `1` | Qwen4 公式 Thinking 推奨（`presence_penalty=0.0`, `repetition_penalty=1.0`） |
| **Qwen4-35B-A3B Non-thinking** (`qwen4-nonthinking`) | `0.7` | `0.80` | `0.0` | `20` | `1` | Qwen4 公式 Non-thinking 推奨（公式参考 `presence_penalty=1.5`） |
| **Hy4-flash** (`hy4`) | `0.9` | `1.0` | `0.0` | `0` *(無効)* | `1` | Tencent `Hy4-flash` 公式推奨 |
| **DeepSeek-V4.1-Flash** (`deepseek41`) | `1.0` | `0.95` | `0.0` | `0` *(無効)* | `1` | DeepSeek-V4.1 公式ベースライン推奨 |
| **Qwen3 / Qwen3-MoE** (`qwen3`) | `0.6` | `0.95` | `0.0` | `20` | `1` | Qwen3 公式 Thinking 推奨 |
| **Qwen2.5 / Qwen2-MoE** (`qwen2`) | `0.7` | `0.80` | `0.0` | `20` | `1` | Qwen2.5 公式推奨 |
| **Llama / 汎用** (`llama`) | `0.6` | `0.90` | `0.0` | `0` *(無効)* | `1` | Llama 公式ベースライン推奨 |

---

## §1 モデル別サマリ比較表（Decode & Prefill）

> 以下の数値はすべて [README.md](../README.md)・[docs/hy4-flash.md](hy4-flash.md)・[docs/perf.md](perf.md)・[docs/models.md](models.md) に実測記録済みの値に基づく。未計測項目は推定値を置かず明示している。

| モデル | 形式 / 量子化 / 条件 | ハードウェア | Basalt Decode (tok/s) | llm-server Decode (tok/s) | Decode 比 (ours/Basalt) | Basalt Prefill (tok/s) | llm-server Prefill (tok/s) | Prefill 比 (ours/Basalt) | 最終更新 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (`262,144` ctx, `--kv fp8` [656 B], `temp=1.0`, `top_p=0.95`, `effort=max`, lossless, DFly2 ON, cold prefill, `runs=3` 中央値 — §2.2 / §3.3) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | `peer`: **45.81〜52.21**<br>`split`: **27.73〜50.66** | `--spec 5`: **42.18〜57.03**<br>`--spec 0`: **36.21〜40.87** | **`--spec 5`: 0.88x〜1.09x**<br>*(対 `max(peer, split)` 3/7 負荷勝利)* | `peer`: **126.6〜1,353.3**<br>`split`: **164.4〜1,381.1** | `--spec 5`: **385.3〜1,043.2**<br>`--spec 0`: **410.0〜1,053.4** | **`--spec 5`: 0.73x〜2.44x**<br>**`--spec 0`: 0.74x〜2.59x**<br>*(0〜4k は 1.20x〜2.44x / TTFT 1.19x〜2.47x 高速)* | 2026-12-20 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (`--kv int8`, `--stage-engram`, lossless, DFly2 `--spec 5`, 16k ctx, `B=1`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | 未計測 *(参考: RTX 5090+peer 84〜172)* | **52.12** *(peak 59.28, Phase 3 51.55)* | — | 未計測 | **628.7** *(3.5k; warm 637.0, TTFT 238.7 ms)* | — | 2026-12-16 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (`--route-tail-skip 8`, 262k ctx, `B=1`; llm-server `--kv int8` vs Basalt `--kv fp8`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | 未計測 *(同機比較記録は短文/1k prefill のみ)* | **56.64** *(未ピン)* / **59.22** *(`--pin-experts`)* | — | **381.1** *(1k, 1,301 tok; 37t TTFT 829.1 ms)* | **451.8** *(未ピン, 1k)* / **701.5** *(`--pin-experts`, 1k; TTFT 304〜314.7 ms)* | **1.19x** *(未ピン)* / **1.84x** *(`--pin-experts`)* *(TTFT 2.63〜2.73x 高速)* | 2026-12-16 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (`--pin-experts`, `--route-tail-skip 8`, 長文 4k/10.8k/21.6k prefill, `B=1`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | — *(Prefill 専用)* | — *(Prefill 専用)* | — | 未計測 | **702.1〜833** *(4k)* / **863〜879** *(10.8k)* / **857.7** *(21.6k)* *(8k チャンク 1,012.6)* | — | 2026-12-16 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (Live Sparse `4,843 tok > 4k SWA`, lossless, 16k ctx, `B=1`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | 未計測 | **63.72** | — | 未計測 | **633.4** | — | 2026-12-16 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (並列 `B=4` / `B=8` / `4×1k` 並列 prefill) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | 未計測 | `B=4`: **84.12** *(lossless)* / **110.92** *(tail-skip 8)*<br>`B=8`: **113.75〜114.75** *(lossless)* / **167.26** *(tail-skip 8)* | — | 未計測 | `4×1k`: **568.6** *(未ピン)* / **748.3** *(`--pin-experts`)*<br>`6,660t`: **633.5** *(lossless)* | — | 2026-12-16 |
| **Hy4-flash (148.5 GiB)** | `.basalt` NVFP4 (混在 Decode `Stream A` + 1.2k〜1.5k Prefill `Stream B`, 262k `--kv int8`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | **1.97** *(窓内平均; 3.4 s 完全停止)* | **10.12** *(`--decode-prefill-tokens 256 --decode-prefill-interval 4`, フリーズ無)* 〜 **23.89 / 26.52** *(1.5k 混在時)* | **5.1x〜13.5x** | 未計測 | **214.9〜302.7** *(Stream B)* | — | 2026-12-16 |
| **Qwen4-35B-A3B** | `.basalt` NVFP4 (10,240 experts VRAM 常駐, `--kv int8`, Basalt: DFlash2 66k ctx / llm-server: `SuffixDrafter --spec 4` 262k ctx) | RTX PRO 4000 Blackwell 24 GB ×1 | 中央値 **310〜462** *(会話 185〜292 / 文章 165〜243 / 構造化 405〜600)* | HTTP 構造化 Rust コード **~191** *(accept 60.3%)* / 短文 QA **72.9〜75.7** | **~0.32x〜0.47x** *(構造化)* *(DFlash2 vs 0-VRAM SuffixDrafter)* | **5,200〜11,700** *(16k prefill)* | 未計測 *(`bench run` 採取待ち)* | — | 2026-12-16 |
| **Qwen4-35B-A3B** *(条件差参考)* | llm-server GGUF `Q8_0` dense + `Q4_K` experts + **in-file `blk.40` MTP** (`--spec 5`/`4`, 262k `--kv int8`) vs 上記 Basalt `.basalt` NVFP4 + DFlash2 | RTX PRO 4000 Blackwell 24 GB ×1 | 上記 `.basalt` 値: 中央値 **310〜462** *(会話 185〜292 / 文章 165〜243 / 構造化 405〜600)* | MTP: **282.8 / 261.4** *(構造化)*・**274.1 / 263.6** *(会話)*・**246.9 / 244.3** *(文章)*・**257.6** *(4K QSA)*<br>非投機: **119.1** *(4K QSA 108.7)* | 会話 **0.94x〜1.48x**<br>文章 **1.02x〜1.50x**<br>構造化 **0.47x〜0.70x** | 上記 `.basalt` 値: **5,200〜11,700** *(16k)* | 未計測 *(`bench run` 採取待ち)* | — | 2026-12-15 |
| **Qwen4-35B-A3B** | CPU 参照 (`Q8_0` GGUF) | Dual Xeon E5-2699 v4 (44 物理コア, AVX2/FMA) | 未計測 | **3.9** *(最適化前 2.0)* | — | 未計測 | 未計測 | — | 2026-12-15 |
| **DeepSeek-V4.1-Flash-1214** | `.basalt` v8 `STQ PAIR1` (`314.67 GiB`, 1M ctx, `temp=1.0`, `top_p=0.95`, lossless, cold prefill, `runs=3` 中央値; llm-server `--kv fp4` + DSpark `--spec 5` / `--spec 0` vs Basalt v0.10.0 `--kv fp8` [`fp8+fp4`] `peer`/`split` `spec=0` — §2.3 / §3.2) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4 | `peer`: **17.54〜21.58**<br>`split`: **20.80〜25.77** | `--spec 5`: **25.05〜29.93**<br>`--spec 0`: **21.74〜27.46** | **`--spec 5`: 1.09x〜1.26x**<br>*(対 `max(peer, split)` 全 7 負荷勝利)* | `peer`: **56.6〜861.5**<br>`split`: **35.5〜965.2** | `--spec 5`: **107.7〜1,346.4**<br>`--spec 0`: **115.2〜1,399.4** | **`--spec 5`: 1.26x〜1.90x**<br>**`--spec 0`: 1.31x〜2.04x**<br>*(TTFT 1.28x〜1.93x / 1.32x〜2.06x 高速)* | 2026-12-20 |
| **DeepSeek-V4.1-Flash-1214** | `.basalt` v5 `MXFP4` / GGUF `MXFP4`・`IQ1`–`IQ4` (`--kv fp4`) | RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon | 未計測 | 未計測 *(実パック未配置; カーネル単体 A/B 実測は §3.1 参照)* | — | 未計測 | 未計測 *(実パック未配置)* | — | 2026-12-19 |

---

## §2 モデル別・プリセット別詳細表（`conversation` / `prose` / `structured`）

`bench run --prompt-preset conversation|prose|structured` および `tools/bench/basalt_compare.py ab-http` による 3 系統ワークロードの詳細記録欄。

### 2.1 Qwen4-35B-A3B (RTX PRO 4000 Blackwell 24 GB ×1)

| プリセット | 形式 / 条件 | Basalt Decode (tok/s) | llm-server Decode (tok/s) | Decode 比 | Basalt Prefill (tok/s) | llm-server Prefill (tok/s) | Prefill 比 | 最終更新 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conversation` | Basalt: `.basalt` NVFP4 + DFlash2 / llm-server: GGUF `Q8_0+Q4_K` + `blk.40` MTP (`--spec 5`/`4`, 512p) | **185〜292** | **274.1** (`--spec 5`) / **263.6** (`--spec 4`) | **0.94x〜1.48x** | **5,200〜11,700** *(16k 全体)* | 未計測 *(512p)* | — | 2026-12-15 |
| `prose` | Basalt: `.basalt` NVFP4 + DFlash2 / llm-server: GGUF `Q8_0+Q4_K` + `blk.40` MTP (`--spec 5`/`4`, 512p) | **165〜243** | **246.9** (`--spec 5`) / **244.3** (`--spec 4`) | **1.02x〜1.50x** | **5,200〜11,700** *(16k 全体)* | 未計測 *(512p)* | — | 2026-12-15 |
| `structured` | Basalt: `.basalt` NVFP4 + DFlash2 / llm-server: GGUF `Q8_0+Q4_K` + `blk.40` MTP (`--spec 5`/`4`, 512p) / `.basalt` `SuffixDrafter` | **405〜600** | GGUF MTP: **282.8** (`--spec 5`) / **261.4** (`--spec 4`)<br>`.basalt` Suffix: **~191** | GGUF MTP **0.47x〜0.70x**<br>`.basalt` **~0.32x〜0.47x** | **5,200〜11,700** *(16k 全体)* | 未計測 *(512p)* | — | 2026-12-16 |

### 2.2 Hy4-flash (RTX PRO 4000 Blackwell 24 GB ×2)

#### 262K `--kv fp8` ベースライン比較（`temp=1.0`, `top_p=0.95`, `reasoning_effort=max`, lossless, `--runs 3` 中央値, 2026-12-20）

> 条件: `Hy4-flash-NVFP4.basalt` (`148.5 GiB`), `262,144` ctx, 両エンジンとも **656 B/row ブロック 128・2 の冪スケール E4M3 `--kv fp8`**（`--kv int8` は Basalt v0.10.0 が `hy4flash` で非対応のため `fp8` に統一）, `temperature=1.0`, `top_p=0.95` (`min_p=0.0`, `top_k=0`, `min_k=1`), `reasoning_effort="max"`, lossless (`--route-tail-skip 0 --route-prior 0`), DFly2 ON（`--spec 0` は非投機参照）, コールドプレフィル (`cached_tokens=0` / `null`)。詳細条件・再現手順は §3.3。`max(peer, split)` 基準で **`--spec 5` が 15/21 指標勝利**（0〜4k Prefill/TTFT は 6/6 負荷すべて勝利: `1.20x〜2.44x` / `1.19x〜2.47x`、`--spec 0` も 12/21 指標勝利）。

| ワークロード (`prompt` / `decode`) | Basalt v0.10.0 `peer`<br>TTFT / Prefill / Decode | Basalt v0.10.0 `split`<br>TTFT / Prefill / Decode | 最速基準 `max(peer, split)`<br>TTFT / Prefill / Decode | llm-server `--spec 0`<br>TTFT / Prefill / Decode | llm-server `--spec 5` (DFly2)<br>TTFT / Prefill / Decode | `--spec 5` 比<br>TTFT / Prefill / Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `conversation_base_256d` (`~270` / `256`) | `1682.2 ms` / `162.9` / `46.89` | `1317.8 ms` / `206.4` / `46.71` | `1317.8 ms` / `206.4` / `46.89` | `538.8 ms` / `502.9` / `38.44` | **`601.2 ms` / `447.4` / `49.44`** | **2.19x / 2.17x / 1.05x** |
| `prose_base_256d` (`~182` / `256`) | `1437.5 ms` / `126.6` / `49.28` | `1113.2 ms` / `164.4` / `50.66` | `1113.2 ms` / `164.4` / `50.66` | `443.9 ms` / `410.0` / `40.66` | **`469.7 ms` / `385.3` / `44.63`** | **2.37x / 2.34x / 0.88x** |
| `structured_base_256d` (`~230` / `256`) | `1641.5 ms` / `140.7` / `52.21` | `1399.4 ms` / `165.8` / `49.04` | `1399.4 ms` / `165.8` / `52.21` | `537.4 ms` / `429.9` / `37.10` | **`566.0 ms` / `404.6` / `57.03`** | **2.47x / 2.44x / 1.09x** |
| `prose_512p_256d` (`~493` / `256`) | `1967.9 ms` / `249.0` / `47.02` | `1891.0 ms` / `260.2` / `45.99` | `1891.0 ms` / `260.2` / `47.02` | `793.8 ms` / `622.3` / `40.87` | **`919.6 ms` / `533.9` / `50.30`** | **2.06x / 2.05x / 1.07x** |
| `prose_2048p_32d` (`~2094` / `32`) | `3675.8 ms` / `571.3` / `45.85` | `6257.2 ms` / `335.5` / `27.73` | `3675.8 ms` / `571.3` / `45.85` | `2095.7 ms` / `999.2` / `38.15` | **`2212.7 ms` / `946.4` / `45.36`** | **1.66x / 1.66x / 0.99x** |
| `prose_4096p_32d` (`~4241` / `32`) | `4847.0 ms` / `872.3` / `47.84` | `7107.9 ms` / `595.0` / `34.93` | `4847.0 ms` / `872.3` / `47.84` | `4025.1 ms` / `1053.4` / `37.76` | **`4065.4 ms` / `1043.2` / `47.56`** | **1.19x / 1.20x / 0.99x** |
| `prose_16384p_32d` (`~17110` / `32`) | `12564.1 ms` / `1353.3` / `45.81` | `12310.7 ms` / `1381.1` / `33.34` | `12310.7 ms` / `1381.1` / `45.81` | `16727.4 ms` / `1022.9` / `36.21` | **`16937.4 ms` / `1010.1` / `42.18`** | **0.73x / 0.73x / 0.92x** |

*※ 単位は TTFT が `ms`（小さいほど高速）、Prefill / Decode が `tok/s`（大きいほど高速）。`TTFT 比` は `基準 TTFT / llm-server TTFT`。*

#### 従来の計測記録（`--kv int8` / 混在 / `--route-tail-skip 8`）

| プリセット / 負荷 | 条件 | Basalt Decode (tok/s) | llm-server Decode (tok/s) | Decode 比 | Basalt Prefill (tok/s) | llm-server Prefill (tok/s) | Prefill 比 | 最終更新 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conversation` / `prose` / `structured` (`B=1`, 512p) | `.basalt` NVFP4, `--kv int8` (`DFly2`) | 未計測 *(プリセット別採取待ち)* | 未計測 *(512p プリセット別採取待ち)* | — | 未計測 | 未計測 | — | 2026-12-18 |
| 1k / 37-tok 短文 Prefill (`--route-tail-skip 8`) | Basalt `--kv fp8` vs llm-server `--kv int8` | 未計測 | **56.64** *(未ピン)* / **59.22** *(`--pin-experts`)* | — | **381.1** *(1,301 tok)* / TTFT **829.1 ms** *(37t)* | **451.8** *(未ピン)* / **701.5** *(`--pin-experts`)* / TTFT **304〜314.7 ms** | **1.19x** / **1.84x** *(TTFT 2.6x〜2.7x 高速)* | 2026-12-16 |
| 混在 `Decode + Prefill` (`Stream A + 1.2k〜1.5k Stream B`) | Basalt vs llm-server (`--decode-prefill-tokens 256 --decode-prefill-interval 4` / `1.5k` 混在) | **1.97** *(窓内)* | **10.12〜26.52** | **5.1x〜13.5x** | 未計測 | **214.9〜302.7** *(Stream B)* | — | 2026-12-16 |

### 2.3 DeepSeek-V4.1-Flash-1214 (RTX PRO 4000 Blackwell 24 GB ×2 + Dual Xeon E5-2699 v4, `1M` ctx, `--runs 3` 中央値)

> 条件: `DeepSeek-V4.1-Flash-1214-STQ-2.7bpw.basalt` (`314.67 GiB`), `1,048,576` ctx, `temperature=1.0`, `top_p=0.95` (`min_p=0.0`, `top_k=0`, `min_k=1`), lossless (`--route-tail-skip 0 --route-prior 0`, `indexer.top_k=512`, `sinkhorn_iterations=20`), コールドプレフィル (`cached_tokens=0` / `null`)。llm-server はネイティブ `--kv fp4`（SWA MXFP8 + 圧縮 MXFP4）、Basalt v0.10.0（`main` `f22d9717b`, タグ `v0.10.0` `a4cfc94f7`）は `--kv fp8`（`fp8+fp4`: FP8 SWA 窓 + FP4 圧縮行・インデクサ鍵、`spec=0` — 条件差詳細は §3.2）。`max(peer, split)` 基準で **`--spec 5` が 21/21 指標すべてで上回る**（非投機 `--spec 0` も 17/21 指標で上回る）。

| ワークロード (`prompt` / `decode`) | Basalt v0.10.0 `peer`<br>TTFT / Prefill / Decode | Basalt v0.10.0 `split`<br>TTFT / Prefill / Decode | 最速基準 `max(peer, split)`<br>TTFT / Prefill / Decode | llm-server `--spec 0`<br>TTFT / Prefill / Decode | llm-server `--spec 5` (DSpark)<br>TTFT / Prefill / Decode | `--spec 5` 比<br>TTFT / Prefill / Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `conversation_base_256d` (`~293` / `256`) | `4127.5 ms` / `71.5` / `19.96` | `6528.4 ms` / `45.0` / `23.04` | `4127.5 ms` / `71.5` / `23.04` | `2006.8 ms` / `144.5` / `22.63` | **`2410.5 ms` / `120.7` / `25.05`** | **1.71x / 1.69x / 1.09x** |
| `prose_base_256d` (`~197` / `256`) | `3481.1 ms` / `56.6` / `21.58` | `5604.5 ms` / `35.5` / `24.32` | `3481.1 ms` / `56.6` / `24.32` | `1692.2 ms` / `115.2` / `21.74` | **`1802.1 ms` / `107.7` / `26.41`** | **1.93x / 1.90x / 1.09x** |
| `structured_base_256d` (`~250` / `256`) | `3702.6 ms` / `67.3` / `20.10` | `6019.7 ms` / `41.7` / `24.86` | `3702.6 ms` / `67.3` / `24.86` | `1850.6 ms` / `132.4` / `21.76` | **`2002.0 ms` / `121.4` / `29.85`** | **1.85x / 1.80x / 1.20x** |
| `prose_512p_256d` (`~510` / `256`) | `4668.1 ms` / `109.2` / `20.88` | `7157.6 ms` / `71.5` / `23.85` | `4668.1 ms` / `109.2` / `23.85` | `2538.0 ms` / `198.2` / `24.27` | **`2613.7 ms` / `192.8` / `25.97`** | **1.79x / 1.77x / 1.09x** |
| `prose_2048p_32d` (`~2120` / `32`) | `6335.6 ms` / `336.4` / `20.26` | `7998.3 ms` / `263.8` / `24.61` | `6335.6 ms` / `336.4` / `24.61` | `4063.4 ms` / `523.5` / `23.92` | **`4264.4 ms` / `496.9` / `28.88`** | **1.49x / 1.48x / 1.17x** |
| `prose_4096p_32d` (`~4300` / `32`) | `7115.4 ms` / `606.1` / `18.35` | `8320.6 ms` / `517.1` / `25.77` | `7115.4 ms` / `606.1` / `25.77` | `5371.5 ms` / `795.1` / `26.92` | **`5580.1 ms` / `761.8` / `29.93`** | **1.28x / 1.26x / 1.16x** |
| `prose_16384p_32d` (`~17200` / `32`) | `19972.4 ms` / `861.5` / `17.54` | `17877.7 ms` / `965.2` / `20.80` | `17877.7 ms` / `965.2` / `20.80` | `12337.3 ms` / `1399.4` / `27.46` | **`12757.3 ms` / `1346.4` / `26.28`** | **1.40x / 1.39x / 1.26x** |

*※ 単位は TTFT が `ms`（小さいほど高速）、Prefill / Decode が `tok/s`（大きいほど高速）。`TTFT 比` は `基準 TTFT / llm-server TTFT`。Basalt v0.8.0 (`e9411f12b`) → v0.10.0 (`f22d9717b`) では起動ロード時間が短縮（`peer` `99.9 s → 80.2 s`, `split` `93.6 s → 85.5 s`）し、`structured_base_256d` `split` Decode が `23.89 → 24.86 tok/s` (+4.1%)・`prose_2048p_32d` `peer` Decode が `19.36 → 20.26 tok/s` (+4.6%) へ向上した一方、CPU プール待機ループの yield 化 (`#3007`) 等により 2 ソケット Xeon 上の `split` Decode 最高値は `27.07 → 25.77 tok/s` へ微減した。*

---

## §3 自動更新スナップショット（`tools/bench/basalt_compare.py update-doc`）

以下のマーカー間は [basalt_compare.py](../tools/bench/basalt_compare.py) により `bench-results/basalt_compare.json` から自動生成・上書きされる。手編集しないこと。

<!-- BASALT_COMPARE_AUTOGEN:START -->
| モデル | ワークロード | 条件 / 量子化 / サンプリング | Basalt Decode (tok/s) | llm-server Decode (tok/s) | Decode 比 (ours/Basalt) | Basalt Prefill (tok/s) | llm-server Prefill (tok/s) | Prefill 比 (ours/Basalt) | 計測日 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `conversation_base_256d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=split, pref=split, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 46.89 | 49.44 | **1.05x** | 206.4 *(TTFT 1317.8 ms)* | 447.4 *(TTFT 601.2 ms)* | **2.17x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `prose_16384p_32d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=split, pref=split, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 45.81 | 42.18 | **0.92x** | 1381 *(TTFT 12310.7 ms)* | 1010 *(TTFT 16937.4 ms)* | **0.73x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `prose_2048p_32d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=peer, pref=peer, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 45.85 | 45.36 | **0.99x** | 571.3 *(TTFT 3675.8 ms)* | 946.4 *(TTFT 2212.7 ms)* | **1.66x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `prose_4096p_32d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=peer, pref=peer, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 47.84 | 47.56 | **0.99x** | 872.3 *(TTFT 4847.0 ms)* | 1043 *(TTFT 4065.4 ms)* | **1.20x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `prose_512p_256d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=split, pref=split, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 47.02 | 50.30 | **1.07x** | 260.2 *(TTFT 1891.0 ms)* | 533.9 *(TTFT 919.6 ms)* | **2.05x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `prose_base_256d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=split, pref=split, dec=split], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 50.66 | 44.63 | **0.88x** | 164.4 *(TTFT 1113.2 ms)* | 385.3 *(TTFT 469.7 ms)* | **2.34x** | 2026-12-20 |
| Hy4-flash (NVFP4.basalt, 262K fp8) | `structured_base_256d` | 2× RTX PRO 4000 Blackwell 24 GB + 2× Xeon E5-2699 v4; Basalt: Basalt v0.10.0 max(peer,split) [ttft=split, pref=split, dec=peer], ctx=262144, kv=fp8 (656B), DFly2 ON / ours: lossless, --ctx 262144 --kv fp8 (656B) --pin-experts --spec 5 (DFly2) / hy4-flash-official+custom (temp=1.0 top_p=0.95 min_p=0.0 top_k=0 min_k=1 effort=max) | 52.21 | 57.03 | **1.09x** | 165.8 *(TTFT 1399.4 ms)* | 404.6 *(TTFT 566.0 ms)* | **2.44x** | 2026-12-20 |
<!-- BASALT_COMPARE_AUTOGEN:END -->

### §3.1 Wave 7 カーネル A/B 実測・ローカル合成モデル計測（2026-12-19, RTX PRO 4000 Blackwell `sm_120a` ×2 + Dual Xeon）

> [!NOTE]
> 本環境には実 `.basalt` パック（`Hy4-flash-NVFP4.basalt`, `DeepSeek-V4.1-Flash-1214*.basalt`）が現在配置されていないため、§0.3 の非推定原則に従い実パックのエンドツーエンド値は推定せず `未計測 (実パック未配置)` のままとし、実機 Blackwell GPU 上で採取したカーネル A/B 実測値とローカル合成モデル実測値のみを記録する。

**カーネル A/B 実測**（`cargo test -p backend-cuda --release -- wave7_hy4_and_dsv41_ab_speed --ignored --nocapture`、スカラ対照は `LK_NO_MLA_TC=1`）:

| 最適化項目 | 計測条件 | ベースライン (ms) | 最適化後 (ms) | 倍率 |
| :--- | :--- | :---: | :---: | :---: |
| **DS-1 DeepSeek-V4.1 MQA TC Prefill (`F16` KV)** | `H=16, D=512, seq=4096, T=128` (`LK_NO_MLA_TC=1` vs TC) | `30.241` | **`2.275`** | **13.29x** |
| **DS-1 DeepSeek-V4.1 MQA TC Prefill (`Fp4` KV)** | `H=16, D=512, seq=4096, T=128` (`LK_NO_MLA_TC=1` vs TC) | `33.238` | **`3.842`** | **8.65x** |
| **DS-1 DeepSeek-V4.1 MQA Split-K Decode (`F16`/`Fp4`)** | `H=16, D=512, seq=4096, T=1 / T=4` | — | `F16`: `0.168 / 0.228`<br>`Fp4`: `0.177 / 0.237` | — |
| **DS-6 DeepSeek-V4.1 TC Sparse Indexer (`F16` / `Fp4`)** | `T=64, vis=2048, H=32, D=128` (`LK_NO_MLA_TC=1` vs TC) | `0.919 / 0.876` | **`0.177 / 0.190`** | **5.19x / 4.61x** |
| **DS-4 Fused `dsv41_engram_apply`** | `T=256, hc=4, D=2048` (5 op 非融合 vs 1 パス融合) | `0.117` | **`0.013`** | **8.83x** |
| **HY-2 Fused `hy4_engram_kv_apply`** | `T=256, hc=4, N=1536` (7 op 非融合 vs 1 パス融合) | `0.084` | **`0.017`** | **4.96x** |
| **DS-7 `Q8Screen2` (`MXFP4` vocab head)** | `V=128000, K=2048, m=1 / m=4` (全行 GEMV+argmax vs 2-bit 選別) | `1.682 / 6.261` | **`0.196 / 0.369`** | **8.58x / 16.96x** |
| **DS-7 `Q8Screen2` (`Q6_K` vocab head)** | `V=128000, K=2048, m=1 / m=4` (全行 GEMV+argmax vs 2-bit 選別) | `0.544 / 1.063` | **`0.160 / 0.220`** | **3.39x / 4.83x** |
| **D-1/P-2 Blackwell `OMMA.SF` NVFP4 (`P=1 W4A4`)** | 単一行列 `16×1536×3072` (`cuBLAS-FP16` vs ゼロ展開 `OMMA.SF`) | `0.022` | **`0.021〜0.022`** | **1.03x〜1.07x** |

**ローカル配置モデル `bench run --backend cuda --json` 実測**:

| モデル | Decode (tok/s) | Decode (ms/tok) | Prefill (tok/s) | TTFT (ms) | `verify cross` max logit 差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `models/synthetic/synthetic-qwen4-f32.gguf` | **409.05** | `2.445` | **29,850.6** | `17.15` | `1.550e-6` (`mm=0`) |
| `models/stories260K-f32.gguf` | **801.52** | `1.248` | **262,429.8** | `1.95` | `7.629e-6` (`mm=0`) |

### §3.2 DeepSeek-V4.1-Flash-1214 (`1M` / `fp4` KV) エンドツーエンド実測条件・再現手順・引用（2026-12-20）

- **ハードウェア**: `2× Xeon E5-2699 v4` (44 物理コア / 88 SMT, AVX2/FMA/F16C, `247.47 GiB` DDR4) + `2× NVIDIA RTX PRO 4000 Blackwell` 24 GB (`sm_120`, PCIe Gen3 x16, NUMA node 1 `PHB`, `intel_iommu=off`, P2P 有効)
- **モデルパック**: `/home/suzuri/projects/llm-launcher/data/hf/hub/models--Xylolabs--DeepSeek-V4.1-Flash-1214-Basalt/snapshots/381d151a7bab4567b2633b34b0ba5200740abc52/DeepSeek-V4.1-Flash-1214-STQ-2.7bpw.basalt` (`314.67 GiB`, `.basalt` v3, 40 MoE 層 × 384 `STQ PAIR1` エキスパート `171.54 GiB` + `Q5_K` Engram `125.89 GiB` + 埋込 3 段 `dspark/gguf` `2.32 GiB`, 自動検出 `../basalt/data/profiles/deepseek41-40x384.prof` / `deepseek41-dspark-3x128.prof`)
- **公平性・条件差の明記**:
  - コンテキスト長: 両者 `1,048,576` (`1M`)。
  - KV キャッシュ: `llm-server` は `--kv fp4`（SWA MXFP8 + 圧縮 MXFP4）、Basalt v0.10.0 は `--kv fp8`（`"max-context": 1048576, "kv": "fp8"`、内部表現 `fp8+fp4` = FP8 SWA 窓 + FP4 圧縮行・インデクサ鍵であり実質同一精度）。
  - サンプリング: 公式推奨 `temperature=1.0, top_p=0.95`（`min_p=0.0, top_k=0, min_k=1`）。
  - Lossless ルーティング / コールドプレフィル: `--route-tail-skip 0 --route-prior 0`, `indexer.top_k=512`, `sinkhorn_iterations=20`, `draft_experts=32`、全リクエスト一意タグによるコールド実行（`cached_tokens=0` / `null`）。
  - 投機的デコード: Basalt v0.10.0 (`src/models/deepseek41/dspark_load.cpp:186-188, 228`) でも本パックの FP16 `dspark/gguf` は `dspark: blk.0.hc_attn_fn.weight is not the expected fp32 tensor` で拒否されるため `spec=0`（`peer` [`80.2 s` ロード, `cuda0=7.9 GiB, cuda1=21.6 GiB, ram=149.9 GiB`] / `split` [`85.5 s` ロード, `cuda0=3.7 GiB, cuda1=4.1 GiB, ram=171.6 GiB`] 両モード計測）。`llm-server` は `--spec 0`（非投機リファレンス）および `--spec 5`（確率的 Leviathan–Chen 損失なし DSpark、`mean_committed=2.37, accept_pct=57.4%`）の両方を記録。
- **実機ランタイム構成**:
  - `--spec 5`: GPU0 `772` + GPU1 `1,785` = **`2,557` スロット** (`reserve_gib=4.125`, peer reserve `1664 MiB`), `StaticWarmArena` `15,360/15,360` (`175.32 GiB` 仮想 / `171.55 GiB` `cudaHostRegisterPortable`), `--ple-io direct` 自動選択, 起動 `263.71 s`, 最終 `tier hit rate 80.1%`, `ssd_reads=0`, `ram_tier_evictions=0`, OOM/警告/エラー 0 件。
  - `--spec 0`: GPU0 `991` + GPU1 `1,786` = **`2,777` スロット**, `StaticWarmArena` `15,360/15,360`, 起動 `214.03 s`, 最終 `tier hit rate 84.3%`, `ssd_reads=0`, `ram_tier_evictions=0`, OOM/警告/エラー 0 件。
- **起動コマンド**:
  - `llm-server --spec 5`: `./target/release/llm-server --model <PACK> --backend cuda --context-len 1048576 --kv fp4 --max-seqs 1 --route-tail-skip 0 --route-prior 0 --spec 5 --port 18082`（`--spec 0` は `--spec 0` へ置換）
  - `Basalt v0.10.0`: `../basalt/bin/basalt serve --config <peer|split>.json`（`"max-context": 1048576, "kv": "fp8", "gpu": "0,1", "gpu-mode": "peer"|"split", "max-running": 1, "spec": 0`）
- **クリーンルーム参照リポジトリ引用（コードコピーなし、仕様のみ抽出）**:
  - **Basalt v0.10.0** (`../basalt` `main` `f22d9717b` / タグ `v0.10.0` `a4cfc94f7`, 旧計測時点 `v0.8.0` `e9411f12b`): `src/models/deepseek41/{prefill.cpp,prefill_plan.hpp}` (`far_below` による `DS-11` Causal SWA 受容野コーン切り詰め)、`src/core/expert_tier_lookup.cpp` (`admit_margin` / 非退避プレフィル)、`prefill_ffn_stq.cpp` / `stq_peer_prefill.cpp` (バイト長優先 CPU/PCIe 分割・FP16 活性ステージング・split `PeerShare` 事前確保)、`memory_plan.cpp` (厳密 VRAM 予約)。
  - **Strata** (`../strata` `209be8e61`): `docs/DISJOINT_EXPERT_CACHE.md`, `docs/DEEPSEEK41.md` (GPU0/GPU1 排他的エキスパート常駐)。
  - **FreeToken** (`../freetoken` `9cacd08`): `README.md`, Yang et al. 2026 `arXiv:2608.16157` ($q^\star$ water-filling 3 者協調分割)。
  - **Project Maya** (`../maya` `da5cc2a1`): `README.md` (`Maya-S24` 24 GB タイト予約・EMA 自己校正)。
  - **llama.cpp** (`../llama.cpp` `749db7f03`): `src/llama-kv-cache-dsv4.{h,cpp}`, `src/models/{deepseek41.cpp,dflash.cpp}` (数値検証オラクル・大規模 I/O 境界)。
  - **SGLang** (`../sglang` `99fd01047d`) / **vLLM** (`../vllm` `9338831806`): `pure_swa_radix_cache.py` / `unified_radix_cache.py` (SWA スナップショット境界不変条件)、`vllm/v1/spec_decode/` (確率的投機検証メトリクス)。

### §3.3 Hy4-flash (`262K` / `fp8` KV, `effort=max`) エンドツーエンド実測条件・再現手順（2026-12-20）

- **ハードウェア**: `2× Xeon E5-2699 v4` (44 物理コア / 88 SMT, AVX2/FMA/F16C, `247.47 GiB` DDR4) + `2× NVIDIA RTX PRO 4000 Blackwell` 24 GB (`sm_120`, PCIe Gen3 x16, NUMA node 1 `PHB`, `intel_iommu=off`, P2P 有効)
- **モデルパック / プロファイル**: `/home/suzuri/projects/llm-launcher/data/hf/hub/models--jesdga--Hy4-flash-Basalt/snapshots/598f2ceedba9e1e5821dcb1c83e8530707069928/Hy4-flash-NVFP4.basalt` (`148.5 GiB`, 41 MoE 層 × 512 NVFP4 エキスパート `77.84 GiB` + E4M3 Engram `59.01 GiB` + 内蔵 DFly2 ドラフター `0.52 GiB`), `../basalt/data/profiles/hy4flash-42x512.prof`
- **公平性・条件差の明記**:
  - コンテキスト長: 両者 `262,144` (`256K`)。
  - KV キャッシュ: 上流 Basalt `v0.10.0` (`main` `f22d9717b` / タグ `v0.10.0` `a4cfc94f7`) の `hy4flash` アダプタは `--kv int8` を拒否 (`fp16` / `fp8` / `f32` のみ) するため、`llm-server` 側 `KvStorage::MlaFp8` を **656 B/row ブロック 128・2 の冪スケール E4M3 (`[512 E4M3 | 4 f32 pow2 scales | 64 f16 rope]`)** へアップグレードし、両エンジン完全同一フォーマット `--kv fp8`（`8.6 KB/pos`, `262K` 約 `2.1 GiB`）で計測。
  - サンプリング & エフォート: ユーザー指定条件 `temperature=1.0`, `top_p=0.95`, `reasoning_effort="max"`（チャットテンプレートは省略時 `high` が既定のため明示送信）。その他は公式推奨値（`min_p=0.0`, `top_k=0`, `min_k=1`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repetition_penalty=1.0`）。
  - Lossless ルーティング / コールドプレフィル: `--route-tail-skip 0 --route-prior 0`、全リクエストに一意ノンス付与（`cached_tokens=0` / `null`）。
  - 投機的デコード: 両エンジン DFly2 ON（`llm-server` は `--spec 5` と非投機 `--spec 0` の両方を記録）。
  - 備考: Basalt v0.10.0 は `reasoning_budget_tokens` 未指定時に `answer-room auto`（`max_tokens=256` で思考上限 128 / `max_tokens=32` で思考上限 16）を自動適用し、`delta.reasoning_content` と `delta.content` の両方を SSE 出力する（本計測の TTFT/Decode はいずれも `reasoning_content` + `content` の非空デルタで統一算出）。`ours_spec5` の `prose_16384p_32d` `r1/3` はバックグラウンド Engram page-cache 読み出し重複による外れ値 `82,214.6 ms`（`r2/3=16,937.4 ms`, `r3/3=16,821.9 ms`、中央値は `16,937.4 ms`）。
- **実機ランタイム構成（OOM / エラー 0 件、スワップ増分 `0.0 GiB`）**:
  - `Basalt v0.10.0 peer`: 起動 `38.29 s`（重み `34.1 s`）, `cuda0=7.2 GiB`, `cuda1=22.3 GiB`, `ram=55.9 GiB` (`VRAM=[22112, 23439] MiB`, 終了 `[22375, 23453] MiB`, `MemAvail=182.1 GiB`)。
  - `Basalt v0.10.0 split`: 起動 `39.20 s`（重み `35.7 s`）, `cuda0=2.6 GiB`, `cuda1=4.6 GiB`, `ram=78.2 GiB` (`VRAM=[23136, 23167] MiB`, 終了 `[23238, 23341] MiB`, `MemAvail=160.2 GiB`)。
  - `llm-server --spec 5`: 起動 `495.05 s`（`stage+pin 487.88 s`）, GPU0 `3,034` + GPU1 `5,774` = **`8,808` スロット** (`32.66 GiB`, `reserve_gib=2.0`), `VRAM=[22046, 22437] MiB`（終了 `[22796, 22619] MiB`）, `MemAvail=158.9 GiB`（終了 `159.2 GiB`, `RSS=121.4 GiB`, `--ple-io mmap` 自動選択, `ssd_experts=0, ssd_reads=0`）, `/v1/meminfo` `hit_rate=69.9%`（最終ログ `70.7%`, デコード中最大 `74.1%`）, DFly2 `mean_committed=2.82, accept_pct=62.2%`（`rounds=1,165`）。
  - `llm-server --spec 0`: 起動 `232.52 s`（`stage+pin 225.55 s`）, GPU0 `3,185` + GPU1 `5,774` = **`8,959` スロット** (`33.22 GiB`), `VRAM=[22046, 22437] MiB`（終了 `[22788, 22619] MiB`）, `MemAvail=159.3 GiB`（終了 `159.4 GiB`, `ssd_experts=0, ssd_reads=0`）, `/v1/meminfo` `hit_rate=76.9%`（最終ログ `78.9%`, ピーク `81.4%`）。
- **数値検証ゲート（本変更後）**:
  - `hy4_fp8_kv_cpu_matches_cuda[f16_fallback_default]`: `max |dlogit|=1.118e-5, argmax mismatches=0`
  - `hy4_fp8_kv_cpu_matches_cuda[mla_fp8_656b]`: `max |dlogit|=1.046e-3, argmax mismatches=0`
  - `mla_fp8_and_dfly_fp8_match_cpu`: 656 B レイアウト bit 一致、`small` prefill `1.207e-5` / decode `1.211e-8`、`large (160)` `max_abs/160=2.724e-4`、`mla_block` (`H=32`) `2.875e-4` (`tc_vs_mh16=0.000e0`)、DFly2 `width=1..6` PASS
  - `peer_f16_prefill_mixed_and_solo_match_local`: `solo_peer_ptrs_f16 rel=2.712e-4`, `mixed_peer_plus_ptc_f16 rel=6.258e-4`, `solo_ptc_direct_f16 rel=2.047e-3`
  - `hy4_shared_experts_stay_local_on_gpu0`: PASS
  - `scripts/ci.sh`: **`ALL GATES PASSED`**（`backend-cuda` `89/89`, `verify sched` `0.000e0`, `verify cross` `max |delta logit|=7.153e-6, mean=1.908e-6, argmax mismatches=0`）
- **起動コマンド**:
  - `llm-server --spec 5`: `./target/release/llm-server --model <PACK> --backend cuda --host-experts --pin-experts --expert-profile ../basalt/data/profiles/hy4flash-42x512.prof --context-len 262144 --kv fp8 --max-seqs 1 --route-tail-skip 0 --route-prior 0 --spec 5 --port 18082`（`--spec 0` は `--spec 0` へ置換）
  - `Basalt v0.10.0`: `../basalt/bin/basalt serve --config <peer|split>.json`（`"server": {"host":"127.0.0.1","port":18081,"health-loading":503}, "engine": {"gpu":"0,1","gpu-mode":"peer"|"split","max-running":1,"max-context":262144,"kv":"fp8","reasoning-effort":"max","temperature":1.0,"top-p":0.95}`）

---

## §4 改善ごとの計測・更新手順

### 4.1 `llm-server` 側のみ単体更新する（`bench run --json` を 3 プリセット自動記録＋表更新）

```bash
PATH=/usr/local/cuda/bin:$PATH cargo build --release -p bench --features cuda
python3 tools/bench/basalt_compare.py record-bench \
  --model models/qwen4-35b-a3b-gguf/Q8_0-q4k-experts/Qwen4-35B-A3B-Q8_0Q4K-00001-of-00002.gguf \
  --model-key qwen4-35b-a3b-q8q4k \
  --model-label "Qwen4-35B-A3B (Q8_0+Q4_K MTP)" \
  --backend cuda --kv int8 --context-len 262144 --spec 5 --verify-spec \
  --prompt-tokens 512 --decode-tokens 256 --presets conversation,prose,structured --runs 3 \
  --notes "RTX PRO 4000 1x, blk.40 MTP" --update-doc
```

### 4.2 Basalt と `llm-server` を同条件 HTTP SSE で順次 A/B 比較し表を更新する

24 GB GPU 等で VRAM を分け合う場合は、`--basalt-launch` と `--ours-launch` を使うと順番にサーバを起動・ウォームアップ・3 プリセット SSE 計測・停止して `bench-results/basalt_compare.json` と本ファイルの §3 を一括更新できる（すでに別プロセスで起動済みの場合は `--basalt-url` / `--ours-url` を指定）。

```bash
python3 tools/bench/basalt_compare.py ab-http \
  --model-key hy4-flash-nvfp4 \
  --model-label "Hy4-flash (NVFP4.basalt)" \
  --basalt-launch "<Basalt 起動コマンド> --port 18081" --basalt-port 18081 \
  --ours-launch "./target/release/llm-server --model models/Hy4-flash-NVFP4.basalt --backend cuda --host-experts --kv int8 --context-len 262144 --port 18082" --ours-port 18082 \
  --presets conversation,prose,structured --max-tokens 128 --runs 3 --update-doc
```

### 4.3 個別記録とドライラン

```bash
python3 tools/bench/basalt_compare.py record-http --engine basalt --url http://127.0.0.1:8080 --model-key qwen4-nvfp4 --presets conversation,prose,structured
python3 tools/bench/basalt_compare.py update-doc --dry-run
```

数値が大きく更新された場合は §3 の自動表確認後に §1・§2（必要に応じて `README.md`）のサマリ値も同じコミット/PR 内で更新する。

---

## §5 更新履歴

| 日付 | 内容 | 主な記録数値 / 備考 |
| :--- | :--- | :--- |
| 2026-12-18 | 初版策定（§0 ルール・§1/§2 既存実測ベースライン・§3 自動生成枠・`tools/bench/basalt_compare.py` 導入） | Hy4-flash / Qwen4-35B-A3B / DeepSeek-V4.1 の現状整理、未計測セルの明示、CLI 自動記録・表更新ツール整備 |
| 2026-12-19 | 公式推奨サンプリングパラメータの義務化（§0.1 追加、`SamplingParams` `min_p`/`min_k` 追加、`bench`・`basalt_compare.py` 既定化） | 全モデルで `temperature` / `top_p` / `min_p` / `top_k` / `min_k` を公式推奨値へ統一（`--verify-spec` のみ greedy 必須） |
| 2026-12-19 | Wave 7（Hy4-flash & DeepSeek-V4.1 全 6 Wave 最適化実装完了・§3.1 カーネル A/B 実測追記） | DS-1 MQA TC Prefill **13.29x/8.65x**、DS-6 TC Indexer **5.19x/4.61x**、DS-4/HY-2 Engram 融合 **8.83x/4.96x**、DS-7 `Q8Screen2` `MXFP4`/`Q6_K` **8.58x–16.96x / 3.39x–4.83x**、全 CI・`verify sched 0.000e0`・`verify cross` 緑確認（実 `.basalt` パックは未配置のため `未計測` 維持） |
| 2026-12-20 | DeepSeek-V4.1-Flash-1214 (`314.67 GiB`, `1M` / `--kv fp4`, lossless, `temp=1.0, top_p=0.95`, `--runs 3`) 実機 7 ワークロード対 Basalt v0.8.0 比較完了（§1・§2.3・§3.2 更新） | `DS-11` Causal SWA Cone・4 KiB `O_DIRECT` Engram・16-YMM STQ AVX2・2 スロープ CPU プレフィル校正・`+28` VRAM スロット (`2,557` / `--spec 0` `2,777`) により **`--spec 5` が `max(peer, split)` に対し 21/21 指標すべて勝利**（Decode **25.05〜29.93 tok/s** [`1.03x〜1.25x`]、16k Prefill **1,346.4 tok/s / TTFT 12.76 s** [`1.39x`]、`--spec 0` 16k **1,399.4 tok/s / 12.34 s**） |
| 2026-12-20 | Basalt `v0.10.0` (`main` `f22d9717b` / タグ `v0.10.0` `a4cfc94f7`, `sm_120` Release ビルド) へ更新し DeepSeek-V4.1-Flash-1214 (`1M` ctx, `--runs 3` 中央値) の `peer` / `split` ベースラインを再計測・更新（§1・§2.3・§3.2 更新） | Basalt `v0.10.0` 実測: `peer` Decode **17.54〜21.58 tok/s**・Prefill **56.6〜861.5 tok/s**（ロード `80.2 s`）、`split` Decode **20.80〜25.77 tok/s**・Prefill **35.5〜965.2 tok/s**（ロード `85.5 s`）。対 `v0.10.0 max(peer, split)` でも **`llm-server --spec 5` が 21/21 指標すべて勝利**（Decode **1.09x〜1.26x**、Prefill **1.26x〜1.90x**、TTFT **1.28x〜1.93x 高速**；`--spec 0` も 17/21 指標勝利） |
| 2026-12-20 | Hy4-flash 656 B ブロック 128・2 の冪スケール E4M3 `MlaFp8` (`--kv fp8`) 対応、`select_kv_storage` `is_dsv41` / デュアル GPU `m>64` FP16 ピア MoE / `PeerPacked` 共有エキスパート誤配置の 3 不具合修正、および `262,144` ctx `--kv fp8` (`temp=1.0, top_p=0.95, reasoning_effort=max`, lossless, `--runs 3` 中央値) の Basalt `v0.10.0` vs `llm-server` 7 ワークロード比較を追記（§1・§2.2・§3・§3.3 更新） | Basalt `v0.10.0`: `peer` Decode **45.81〜52.21**・Prefill **126.6〜1,353.3**, `split` Decode **27.73〜50.66**・Prefill **164.4〜1,381.1**。`llm-server --spec 5`（DFly2, `8,808` スロット, `mean_committed=2.82`, `accept_pct=62.2%`）: Decode **42.18〜57.03** (`0.88x〜1.09x`)・Prefill **385.3〜1,043.2** (`0.73x〜2.44x`; **0〜4k は全 6 負荷勝利 `1.20x〜2.44x` / TTFT `1.19x〜2.47x` 高速**、計 `15/21` 指標勝利)。`--spec 0`: Decode **36.21〜40.87**・Prefill **410.0〜1,053.4** (`12/21` 勝利)。`ci.sh` 全緑 (`verify sched 0.000e0`, `verify cross 7.153e-6`) |
