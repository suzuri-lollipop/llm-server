# IR-03: MoE・投機的デコード・Qwen4 (`qwen4exp`)

参照 (すべて `refs/` 内、クリーンルームで仕様のみ抽出):

| 領域 | 参照ファイル |
| :-- | :-- |
| Qwen4 アーキテクチャ | `llama.cpp/src/models/qwen4exp.cpp`, `llama.cpp/conversion/qwen4exp.py`, `sglang/python/sglang/srt/models/qwen4_exp.py` (`Qwen4ExpPLELayer`), `sglang/python/sglang/srt/layers/engram.py`, `strata/docs/QWEN4_35B.md`, `project-maya/docs/qwen4moe/SPEC.md` (llama.cpp 実装を独自の言葉で書いた仕様書), `basalt/docs/models/qwen4-35b-a3b.md` |
| MoE オフロード (VRAM/RAM/SSD) の実運用 | `basalt/docs/models/qwen4-35b-a3b.md` (expert tiers, `--ple-io direct/ram`, KV 形式), `project-maya/docs/MEMORY.md` (VRAM + RAM + NVMe の 3 層、使用状況に応じた移動) |
| 投機的デコード (DFlash2 / DDTree) | `TensorRT-Edge-LLM/tensorrt_edgellm/dflash.py`, `.../models/dflash2/modeling_dflash2_draft.py`, `TensorRT-LLM/tensorrt_llm/_torch/speculative/dflash.py` |
| in-file MTP | `llama.cpp/src/models/qwen4exp.cpp` (`graph_mtp`), `strata/docs/QWEN4_35B.md` §9, `vllm/vllm/v1/core/sched/scheduler.py` (`_drafts_go_unused`) |
| MoE オフロード (VRAM/RAM/SSD) | `strata/engine/src/core/expert_cache.cpp` (ranked profile + arena), `LiteRT-LM` の SSD expert 議論, `sglang/python/sglang/srt/mem_cache/engram/embedding.py` (HiCache Engram) |

## 1. Qwen4-35B-A3B (`qwen4exp`) の構造

Qwen3.5 の gated DeltaNet と IM-RoPE を引き継ぎ、次を加える (llama.cpp の converter コメントによる)。

1. **Hyper-connections** が全ての layer norm を置き換える。残差は `hc` 本の並列ストリーム `[n_embd, hc, T]`。各ブロック前にミキサーが
   `xn = rms_norm(x) * gamma[n_embd, hc]` (ストリーム毎の RMS、gamma は `1 + w` に折込み)、
   `lo = silu(mm(down, xn) / hc)`、`gate = mm(up, lo)`、
   `mixed = mean_s(xn * sigmoid(gate))` を作り、ブロック出力を `res += block * 2 * sigmoid(inject)` で全ストリームに散らす。
   `down` と `inject` は `[down | inject]` 行連結の `hc_*_down_inject` として保存され、低ランク `hc_low_rank` を通る。
   最終層に `output_norm` はなく、`output_hc_*` のミキサーが兼ねる。
2. **ハイブリッド attention**: `full_attention_interval` 毎 (Qwen4-35B は 4) に full attention、それ以外は gated DeltaNet。
   - DeltaNet: `attn_qkv_gate = [wqkv | wqkv_gate]` (行連結)。`qkv` を channel 毎の causal conv1d (`ssm_d_conv`) + silu に通し、q/k を L2 正規化 (`x / max(|x|, eps)`)。`beta = sigmoid(ssm_beta)`、`g = -exp(A_log) * softplus(alpha + dt_bias)`。
     状態 `S[dv, dk]` の更新: `S *= exp(g)`、`delta_j = (v_j - S_j · k) * beta`、`S_j += k * delta_j`、出力 `o_j = S_j · q / sqrt(dk)`。出力に `rms_norm(S) * sigmoid(z)`、`ssm_out`。
   - Full attention: `attn_q` はヘッド毎に `[q_h | gate_h]` が交互に並ぶ。q/k はヘッド毎 RMSNorm、IM-RoPE、出力は `attn * sigmoid(gate)`。
     IM-RoPE の詳細 (project-maya SPEC 6.2): 回転するのは `rope.dimension_count` (n_rot) チャネルだけで、**各ヘッドの 4 分の 1** (partial rotary)。テキストトークンの位置成分は `(t, h, w, e) = (p, p, p, 0)` で、ペア i のセクタ `σ = i mod Σsec` が t/h/w/e のどれを使うか決める。変換器の既定セクション `[11, 11, 10, 0]` では e (0) は選ばれないので「全成分 = p」と同じ結果になる。残りのチャネルはそのまま通す。
   - QSA (sparse attention indexer): `attention.indexer.*` と `attention.compress_ratios`。compress_ratio が全て 0 なら dense にフォールバック。
3. **PLE n-gram hash embeddings** (`ple.layers` で指定した 1 層、DeltaNet 層): 各トークンは過去 `ngram_size-1` トークンと n-gram をなし、`mixed = XOR_j ctx[j] * multiplier[j]`、`row = mixed % vocab_size[h] + offset[h]` で共有テーブル `per_layer_token_embd` から `heads_per_ngram * (ngram_size-1)` 行を集める (EOS で窓を切断)。集めた行を連結して `key_proj` / `value_proj`、`key` と残差のクエリを grouped RMSNorm、`gate = sigmoid(sign(s) * sqrt(|s|))` で `s = (key·query)/sqrt(n)`、`gated = value * gate`、grouped norm、ngram_size 倍に膨張した depthwise conv1d + silu、`hidden + gated + conv`。
4. **MoE**: `ffn_gate_inp` (softmax top-k、正規化あり)、`ffn_*_exps`、共有エキスパート `ffn_*_shexp` とその `ffn_gate_inp_shexp` (トークン毎の sigmoid ゲート)。
5. **In-file MTP**: トランク (40 層) の後に `blk.40` + `nextn.*`。`eh_proj([enorm(e) ; hnorm(h_s)])` で hc 残差とトークン埋め込みを融合し、attention + MoE 1 ブロック、`output_hc_*` ミキサー、共有 `output` でドラフトトークンを作る。Strata の実測では `--spec 4` で受理率 40%、エージェント系で +27%。

HF 側は `Qwen4MoeForCausalLM` / `Qwen4ForCausalLM` / `Qwen4ExpForCausalLM` が同じ GGUF アーキテクチャ `qwen4exp` に変換される。vLLM は 2026-12-13 時点で `qwen3_5` までで Qwen4 は未収録、SGLang は `qwen4_exp.py` (+ `qwen4_exp_mtp.py`) を持つ。

## 2. 本実装での対応 (`crates/models/src/qwen4.rs`)

* 実装済み: hyper-connections、gated DeltaNet (リクエスト単位の状態・conv 履歴、トークン順に逐次更新)、gated full attention、PLE (ホスト側ハッシュ + テーブル gather)、MoE + sigmoid ゲート付き共有エキスパート、dense FFN。
* マージテンソルはローダで分割: `attn_q` はヘッド毎の `[q | gate]` を行 gather で f32 化、`attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` はゼロコピーの行分割。
* 制約 (フェイルクローズ): QSA indexer (compress_ratio > 0) は dense で動作し、選択予算 `indexer.top_k` 以下の系列では参照実装と厳密に一致 (全プールが選ばれるため)。予算を超える系列は拒否。top-k 選択本体は未実装。 tiled V 順序 (K ヘッド数 < V ヘッド数、実モデルは 16 < 32) は対応済み: V ヘッド `j` に K ヘッド `j % H_k`。CUDA バックエンドは Qwen4 の層を未実装 (明示的エラー)。MTP ドラフトは `SupportsMTP` のフックのみ (DeltaNet 状態のスナップショットが必要なため n-gram ドラフトに切り替え)。分割 GGUF と `block_count` に含まれる MTP ブロック (トランクは `block_count - nextn_predict_layers`) はローダーが処理する。
* リカレント層を持つモデルはプレフィックスキャッシュを使わない (状態がキャッシュされないため)。RECOMPUTE プリエンプション時に状態をリセットする。

### 検証状況 (合成 `qwen4exp` モデル、llama.cpp オラクル)

`cargo test -p verify --test qwen4_bisect -- --ignored --nocapture`

| 変種 | max \|Δlogit\| |
| :-- | :-: |
| DeltaNet のみ (attention 層をゼロ) | 3e-7 |
| gated attention のみ (DeltaNet をゼロ) | 5e-7 |
| 両方有効 (2 層, T=1 / T=2 / T=4) | 1.7e-4 / 3.9e-2 / 5.1e-2 |
| 4 層フルモデル (argmax 一致) | 1.8e-1 |

**解決済み（レビュー `docs/review/REVIEW.md` §1）**: 原因は (A) `gated_delta_net` の decay 適用順序が仕様と逆（減衰前に delta を計算していた）ことと、(B) bisect のゼロ化が `attn_qkv_gate` を GQA 側に誤分類し DeltaNet の状態再帰を実際に exercising していなかったこと、の2点。修正後は両方有効な多層構成でも max|Δlogit| ~2.5e-4（許容 1e-2 で PASS）。残る ~1e-4 は融合/非融合ミキサーの FMA 順序差（Maya SPEC 3.2）。回帰テスト `review_regressions.rs::gated_delta_net_decay_order` で固定。

## 3. 投機的デコードの設計

* **n-gram (prompt lookup)**: 文脈接尾辞の過去出現位置の直後のトークンを草案にする。ドラフト不要。
* **検証**: `[last, d1..dk]` を k+1 個の 1 トークンセグメントとして同一ブロックテーブルでバッチ化し、各セグメント末尾の logits で先頭から greedy 比較、受理分 + 1 進める。却下分の KV スロットは以後の attention が読まないので安全。
* **DFlash2 / DDTree** (Edge-LLM, TensorRT-LLM): モデルの中間層を tap してドラフトを学習する小型ヘッド。木状の複数草案も「セグメントを増やす」だけで同じ検証パスで処理できる。本実装は `SupportsMTP::draft` を差し替え口として用意。
* **vLLM の注意**: プレフィルチャンクの直後や `max_tokens` に達するステップでは草案が無駄になるため、ドラフトを提案しない (`_drafts_go_unused`)。

## 4. MoE オフロード (VRAM / RAM / SSD)

Basalt と Project Maya は Qwen4-35B-A3B (40 層 x 256 エキスパート、11.5 GB の PLE テーブル) を 1 枚の GPU で動かすために同じ 3 層構造を採る:

- **Basalt** (`docs/models/qwen4-35b-a3b.md`, `docs/architecture/continuous.md`): VRAM に載るエキスパートは常駐、残りはホスト RAM の共有 tier (会話で使うものを adaptive swap で配置)。PLE テーブルは `--ple-io direct` で SSD から必要な行だけを読み (`ram` で RAM に固定)、KV は `fp16 / int8 / nvfp4`、`--kv-resident N` で N セルだけ VRAM に置き残りをピン留め RAM に。連続バッチングはスロットを KV プールから割り当て、`--max-running` が同時実行数 (vLLM の `max_num_seqs` に相当)。
- **Project Maya** (`docs/MEMORY.md`, `docs/qwen4moe/SPEC.md`): 「よく使うエキスパートを GPU、次を RAM、残りを NVMe SSD」に置き、会話しながら移す。VRAM + RAM の合計でモデルが収まるかを判定する。Qwen4 エンジン (`src/qwen4moe/`) は llama.cpp の PR #33626 を仕様としてゼロから書かれ、SPEC.md に正確な CPU セマンティクス (FMA の順、畳み込みの履歴、IM-RoPE の成分選択まで) を記述している。本実装の DeltaNet・hyper-connection の実装はこの SPEC の 3〜6 節と照合済み。

両者とも OpenAI / Anthropic 互換 API、DFlash2 / MTP ドラフター、ビジョン (Qwen3-VL tower) を持つ。

Strata の `expert_cache.cpp` は (層, エキスパート) のペアを実測プロファイル (`tools/make_profile.py`) で順位付けし、VRAM のスロットに載せるペアを決める。載らないペアはピン留めホストメモリの arena に置き、必要時にストリームする (`--expert-cache auto` で全ペント常駐させるとミスゼロ)。Qwen4-35B は 40 x 256 = 10,240 ペア。KV は `--kv int8 --kv-resident N` でホストにピン留めし、セル単位でストリーミングする (KV-streaming)。

本実装の対応: 重みは全てデバイスに置く。`SupportsMoE::last_expert_usage` が直前の forward で使ったエキスパートを返すので、オフロード制御はこれを見て次層のエキスパートを先読みする拡張点として残している (Phase 4 の残作業)。
