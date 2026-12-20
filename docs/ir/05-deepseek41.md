# 05. DeepSeek-V4.1-Flash (`deepseek41`) クリーンルーム仕様書 (IR)

参照仕様（コードのコピーは含まない）: `refs/llama.cpp` (`deepseek4` / `deepseek41` / `llama-kv-cache-dsv4` / `dflash`)、`refs/basalt` (`docs/model-file/deepseek.md` / `models/deepseek41`)。

---

## 1. 記号と代表的なハイパーパラメータ（DeepSeek-V4.1-Flash-1214）

- GGUF 形状表記は最内軸優先 `[ne0, ne1, ...]`。線形層重み `[in, out]` は行優先行列 $W \in \mathbb{R}^{\text{out} \times \text{in}}$（$y = W x$）。
- $L = 40$ (`block_count`), $D = 5120$ (`embedding_length`), $V = 129280$
- $N_h = 64$ (`attention.head_count`), $N_{kv} = 1$ (Single-KV MQA, $K = V$), $d_h = 512$ (`key_length` = `value_length`)
- $d_r = 64$ (`rope.dimension_count`, 末尾 $d_r$ チャネルに回転), $r_q = 1280$ (`q_lora_rank`), $W_{\text{swa}} = 128$ (`sliding_window`)
- $G = 8$ (`output_group_count`), $r_o = 1024$ (`output_lora_rank`), $d_g = (N_h / G) d_h = 4096$
- $H = 4$ (`hyper_connection.count`), $M_{\text{hc}} = (2 + H) H = 24$, $I_{\text{sk}} = 20$ (`sinkhorn_iterations`), $\varepsilon_{\text{hc}} = 10^{-6}$, $\varepsilon_{\text{rms}} = 10^{-20}$
- $N_{\text{idx}} = 32$ (`indexer.head_count`), $d_{\text{idx}} = 128$ (`indexer.key_length`), $K_{\text{idx}} = 512$ (`indexer.top_k`)
- $E = 384$ (`expert_count`), $K_e = 6$ (`expert_used_count`), $E_{\text{sh}} = 1$ (`expert_shared_count`), $d_{\text{ff}} = 2304$, $\lambda = 10.0$ (SwiGLU clamp)
- 層構成:
  - `compress_ratios`: 層 0–1 は `0`、層 2–19 は `2`、層 20–39 は `1`
  - `kv_source_layers`: `[2, 8, 14, 20]`
  - `indexer.source_layers`: `[2, 8, 14, 20, 24, 28, 32, 36]`
  - `indexer.candidate_source_layer`: `20`、`candidate_block_size = 8`、`candidate_top_k_blocks <= 2048`
  - `ple.layers`: `[1, 14]` (`ngram_size = 4`, `heads_per_ngram = 8`, $C_e = 24$, $d_{\text{ple}} = 256$)

---

## 2. GGUF メタデータキー（`deepseek41.*`）

- 共通: `context_length`, `embedding_length`, `block_count`, `attention.head_count`, `attention.head_count_kv` (`1`), `attention.key_length`, `attention.value_length`, `attention.layer_norm_rms_epsilon`, `attention.q_lora_rank`, `attention.sliding_window`, `attention.output_group_count`, `attention.output_lora_rank`, `attention.compress_ratios`, `attention.compress_rope_freq_base` (160000), `attention.indexer.{head_count,key_length,top_k}`, `rope.dimension_count`, `rope.freq_base` (10000), `rope.scaling.{type,factor,original_context_length,yarn_ext_factor,yarn_beta_fast,yarn_beta_slow}`, `hyper_connection.{count,sinkhorn_iterations,epsilon}`, `expert_count`, `expert_used_count`, `expert_shared_count`, `expert_feed_forward_length`, `expert_weights_scale`, `expert_weights_norm`, `expert_gating_func` (`4` = `SQRT_SOFTPLUS`), `swiglu_clamp_exp`, `swiglu_clamp_shexp`
- V4.1 固有:
  - `attention.kv_source_layers`, `attention.indexer.source_layers`
  - `attention.indexer.candidate_source_layer` (optional, $<0$ で 2 段無効), `candidate_top_k_blocks`, `candidate_block_size`
  - Engram (任意): `ple.{layers,ngram_size,heads_per_ngram,layer_multipliers,head_offsets,head_vocab_sizes}`, `embedding_length_per_layer_input`, `engram.{pad_token_id,token_map}`

---

## 3. GGUF テンソル名と形状（`[ne0, ne1, ...]`）

- グローバル: `token_embd.weight` `[D, V]`, `output_norm.weight` `[D]`, `output.weight` `[D, V]`, `per_layer_token_embd.weight` `[d_ple, N_rows]` (Engram 有り時)
- 全層 `blk.<l>.*`:
  - Attention: `attn_norm.weight` `[D]`, `attn_sinks.weight` `[N_h]`, `attn_q_a.weight` `[D, r_q]`, `attn_q_a_norm.weight` `[r_q]`, `attn_q_b.weight` `[r_q, N_h*d_h]`, `attn_kv.weight` `[D, d_h]`, `attn_kv_a_norm.weight` `[d_h]`, `attn_output_a.weight` `[d_g, G*r_o]` (論理 `[d_g, r_o, G]`), `attn_output_b.weight` `[G*r_o, D]`
  - mHC: `hc_{attn,ffn}_fn.weight` `[H*D, M_hc]`, `hc_{attn,ffn}_base.weight` `[M_hc]`, `hc_{attn,ffn}_scale.weight` `[3]`
  - FFN / MoE: `ffn_norm.weight` `[D]`, `ffn_gate_inp.weight` `[D, E]`, `exp_probs_b.bias` `[E]`, (`exp_probs_b_vl.bias` `[E]` 任意), `ffn_{gate,up}_exps.weight` `[D, d_ff, E]`, `ffn_down_exps.weight` `[d_ff, D, E]`, `ffn_{gate,up}_shexp.weight` `[D, d_ff*E_sh]`, `ffn_down_shexp.weight` `[d_ff*E_sh, D]`
- 条件付き (`blk.<l>.*`):
  - KV-source 層 (`kv_src[l] == l`): `attn_compressor_kv.weight` `[D, d_h]`, `attn_compressor_norm.weight` `[d_h]`, `attn_compressor_gate.weight` `[D, d_h]` ($\rho[\ell] > 1$ のみ), `indexer.attn_k.weight` `[d_h, d_idx]`, `indexer.k_norm.weight` `[d_idx]`
  - Indexer-source 層 (`topk_src[l] == l`): `indexer.attn_q_b.weight` `[r_q, N_idx*d_idx]`, `indexer.proj.weight` `[D, N_idx]`
  - Engram 層 ($\ell \in \text{ple.layers}$): `engram_kv.weight` `[C_e*d_ple, D*(H+1)]`, `engram_gate.weight` `[D, H]`

---

## 4. 演算とフォワードパス順序（DeepSeek-V4.1）

1. **RMSNorm**: $\text{RMS}(u; \varepsilon) = u / \sqrt{\frac{1}{d}\sum u_j^2 + \varepsilon}$、全層共通 $\varepsilon = \varepsilon_{\text{rms}} = 10^{-20}$。
2. **RoPE & Inverse RoPE (De-RoPE)**:
   - `NORM` 型（連続ペア $(2k, 2k+1)$）、各ヘッドの**末尾 $d_r$ 次元**に適用。
   - $\rho[\ell] = 0$: 通常 RoPE（`freq_base = 10000`, `freq_scale = 1`, `ext = 0`）。
   - $\rho[\ell] \ne 0$: YaRN（`compress_rope_freq_base = 160000`, $s = 1/F$, `ext = 1.0`, $\beta_{\text{fast}} = 32, \beta_{\text{slow}} = 1, L_0 = 65536$）、**mscale は常に `1.0`**（振幅スケーリング無し）。
   - Attention 出力の末尾 $d_r$ 次元に逆回転 $\operatorname{RoPE}_{p_t}^{-1}$（$-\sin\theta$）を掛けてからグループ射影 $W_{o,a} \to W_{o,b}$ を行う。
3. **初期化**: $X_t^{(0)}[s] = E_{\text{tok}}[\tau_t]$ ($s = 0..H-1$)、$p_{\text{prev}} = \text{None}$。
4. **層ループ $\ell = 0..L-1$**:
   - **(a) Engram** ($\ell \in \text{ple.layers}$):
     - 各シフト $s = 0..N_{\text{gram}}-1$ で `token_map` を引き、境界外または `-1` が出たら `blocked = true` とし以後すべて `c_pad` で埋める。
     - 64 bit ローリング XOR ハッシュ $h_0 = u_0 \mu_0$, $h_o = h_{o-1} \oplus (u_o \mu_o)$、行 ID $= (h_o \bmod P_c) + O_c$。
     - 行結合 $r_t \in \mathbb{R}^{C_e d_{\text{ple}}}$ → $z_t = W_{\text{engram\_kv}} r_t = [K_0, \dots, K_{H-1}, v]$。
     - 各ストリーム $s$: $d_s = \frac{1}{\sqrt{D}} \sum_j \text{RMS}(X[s])_j \text{RMS}(K[s])_j G_{\text{eng}}[s,j]$、$g_s = \sigma(\operatorname{copysign}(\sqrt{\max(|d_s|, 10^{-6})}, d_s))$、$X[s] \mathrel{+}= g_s v$。
   - **(b) Single-Pass mHC (Attention)**:
     - $\operatorname{HCMixes}(X; \text{hc\_attn}_\ell) \to (w^{\text{pre}}_a, w^{\text{post}}_a, C_a)$:
       - $\hat{x} = \text{RMS}(\operatorname{flat}(X))$, $m = W_{\text{fn}} \hat{x}$。
       - $w^{\text{pre}} = \sigma(\alpha_0 m_{0..H} + \beta_{0..H}) + \varepsilon_{\text{hc}}$、$w^{\text{post}} = 2 \sigma(\alpha_1 m_{H..2H} + \beta_{H..2H})$。
       - $A[s,d] = \alpha_2 m_{2H+sH+d} + \beta_{2H+sH+d}$、行 softmax $+\ \varepsilon_{\text{hc}}$ → `NormCols` → ($I_{\text{sk}}-1$) 回 `NormRows` → `NormCols`。
     - 入力縮約は **1 サブ層遅れ**: $h_{\text{in}} = X[0]$ ($\ell = 0$) / $\sum_s p_{\text{prev}}[s] X[s]$ ($\ell > 0$)。
     - $x = \text{RMSNorm}(h_{\text{in}}, w^{\text{attn\_norm}}_\ell)$ → $y_a = \text{Attn}_\ell(x)$。
     - 展開: $X'[d] = w^{\text{post}}_a[d] y_a + \sum_s C_a[s,d] X[s]$。
   - **(c) Attention ($\text{Attn}_\ell(x)$)**:
     - $q_r = \text{RMSNorm}(W_{q,a} x, w_{q,a}^{\text{norm}})$、$Q = \operatorname{RoPE}_{p_t}(W_{q,b} q_r)$（V4.1 は per-head Q norm なし）。
     - $k^{\text{raw}} = \operatorname{RoPE}_{p_t}(\text{RMSNorm}(W_{kv} x, w_{kv}^{\text{norm}}))$ を窓キャッシュ（幅 $W_{\text{swa}} = 128$）へ格納。
     - KV-source 層 ($\rho > 0$): $u = W_{\text{comp\_kv}} x$, $g = W_{\text{comp\_gate}} x$ ($\rho = 1$ なら 0) をリング状態へ。$(p_t+1) \equiv 0 \pmod{\rho}$ でグループ $r = p_t / \rho$ をチャネル別 softmax 集約 → $c_r^{\text{pre}} = \text{RMSNorm}(\tilde{c}_r, w_{\text{comp}}^{\text{norm}})$ → $k_r^{\text{idx}} = \operatorname{RoPE}_{r\rho}(\text{RMSNorm}(W_{\text{idx\_k}} c_r^{\text{pre}}, w_{\text{idx\_k}}^{\text{norm}}))$、$k_r^{\text{comp}} = \operatorname{RoPE}_{r\rho}(c_r^{\text{pre}})$ を圧縮キャッシュへ格納。可視圧縮行数 $n_{\text{vis}} = \lfloor(p_t+1)/\rho\rfloor$。
     - Indexer-source 層 ($\rho > 0, n_{\text{vis}} > 0$): $Q^{\text{idx}} = \operatorname{RoPE}_{p_t}(W_{\text{idx\_q\_b}} q_r)$、$w^{\text{idx}} = (N_{\text{idx}} d_{\text{idx}})^{-1/2} W_{\text{idx\_proj}} x$、$S(t, j) = \sum_h \max(0, \langle Q^{\text{idx}}[h], k_j^{\text{idx}}\rangle) w^{\text{idx}}[h]$。
       - 2 段選択: 層 $c_s$ (`candidate_source_layer`, 20) で $B_c = 8$ 行ブロック最大値（最新可視ブロックに $+10^{30}$ ピン）の top-$K_b$ ブロック $\mathcal{B}_t$ を保存し、自身も top-$K_{\text{idx}}$ 行 $\mathcal{I}_t$ を選択。層 $> c_s$ のインデクサは $\mathcal{B}_t$ 内のみ採点して top-$K_{\text{idx}}$ 選択。非 source 層は直前 `topk_src` の $\mathcal{I}_t$ を再利用。
     - Single-KV MQA ($K = V$, scale $d_h^{-1/2}$, sink $s_h$): `[窓 KV | 選択済み圧縮 KV]` に対し softmax with sink → 値加重和 $O_t[h]$。
     - De-RoPE: $\tilde{O}_t[h] = \operatorname{RoPE}_{p_t}^{-1}(O_t[h])$。
     - グループ低ランク出力射影: $G$ 群に分割し $a_g = W_{o,a}[g] o_g \to y_a = W_{o,b} \operatorname{concat}(a_0 \dots a_{G-1})$。
   - **(d) Single-Pass mHC (FFN / MoE)**:
     - $\operatorname{HCMixes}(X'; \text{hc\_ffn}_\ell) \to (w^{\text{pre}}_f, w^{\text{post}}_f, C_f)$、$p_{\text{prev}} \leftarrow w^{\text{pre}}_f$。
     - 縮約は**同層の Attention $w^{\text{pre}}_a$**: $h_{\text{in}} = \sum_s w^{\text{pre}}_a[s] X'[s]$、$x = \text{RMSNorm}(h_{\text{in}}, w^{\text{ffn\_norm}}_\ell)$。
     - ルータ (FP32): $z = W_{\text{gate\_inp}} x$、$p_i = \sqrt{\ln(1 + e^{z_i})}$、選択スコア $p_i + b_i$ で top-$K_e$ 選出、重みはバイアス無しの $p$ を取得し $K_e > 1$ かつ `norm` 有効なら $\sum + 10^{-20}$ で正規化、$s_w$ 倍。
     - Clamped SwiGLU: $\operatorname{SiLU}(\min(g, \lambda)) \odot \operatorname{clamp}(u, -\lambda, \lambda)$ を routed experts と shared expert に適用し合算 $y_f = y_{\text{moe}} + y_{\text{sh}}$。
     - 展開: $X_{\text{next}}[d] = w^{\text{post}}_f[d] y_f + \sum_s C_f[s,d] X'[s]$。
5. **出力ヘッド**: $h^{\text{final}} = \sum_s p_{\text{prev}}[s] X^{(L)}[s]$ → $\text{RMSNorm}(h^{\text{final}}, w^{\text{out\_norm}})$ → $W_{\text{output}}$。

---

## 5. DSpark 3 段ドラフタ (`dflash`)

- **GGUF メタデータ (`general.architecture = "dflash"`)**:
  - 3 ステージ (`dflash.block_count = 3`, $D = 5120$, $d_{\text{ff}} = 2304$, $N_h = 64$, $N_{kv} = 1$, $d_h = 512$, $d_r = 64$, $\theta = 10000$, $\varepsilon_{\text{rms}} = 10^{-20}$, $r_q = 1280$, $W_{\text{swa}} = 128$, $G = 8$, $r_o = 1024$, `compress_ratios = [0, 0, 0]` により全段通常 RoPE / YaRN なし)。
  - mHC: $H = 4$, $I_{\text{sk}} = 20$, $\varepsilon_{\text{hc}} = 10^{-6}$, `single_pass = true`（`hc_{attn,ffn}_fn.weight` は `F32` / `Q8_0` 等の任意量子化を `be.linear` で直接実行）。
  - MoE: $E = 128$, $K_e = 3$, $E_{\text{sh}} = 1$, `expert_weights_scale = 1.5`, `expert_weights_norm = true`, `expert_gating_func = 4` (`sqrt_softplus`), `swiglu_clamp_{exp,shexp} = [10, 10, 10]`。
  - ドラフト設定: `dflash.block_size = 5`, `dflash.target_layers = [37, 38, 39]`, `dflash.sample_from_anchor = true`, `dflash.has_confidence_head = true`, `tokenizer.ggml.mask_token_id = 128799`, $R_m = 256$ (`markov_w1.weight.dims[0]`)。`token_embd` / `output` をターゲットモデルと共有。
- **Top-$K_{\text{keep}}$ エキスパート常駐制限 (`--draft-experts`, 既定 32)**:
  - 各ステージでルーティング頻度上位 $K_{\text{keep}}$ 個のエキスパートのみ GPU 0 VRAM にロードし、非採用エキスパートの `dspark.blk.{s}.exp_probs_b` へ $-10^{30}$ を焼き込む（`sqrt(softplus(z)) >= 0` のためルータ raw logits ではなくバイアス側でマスクする）。ステージルータは `layer = usize::MAX` としてターゲットの `route_prior` を無効化する。
- **ターゲット特徴注入 (`inject_dspark_target_features`)**:
  - ターゲット各層 $\ell \in \text{target\_layers}$ の Engram 適用後・Attention mHC 適用前（最終層の post-attention early return/gather より前）で、各系列の末尾 $\min(n_{\text{new}}, W_{\text{swa}})$ トークンについてストリーム平均 $f_p^{(\ell)} = \frac{1}{H}\sum_{s=0}^{H-1} X_p^{(\ell)}[s]$ を採取して結合 $[f^{(37)}, f^{(38)}, f^{(39)}] \in \mathbb{R}^{N_{\text{inj}} \times 3D}$ を構成する。
  - $e_p = \text{RMSNorm}(W_{\text{fc}} \operatorname{cat}(f_p), w_{\text{enc}}^{\text{norm}})$ → 各ステージ $s$ で $k_p^{(s)} = \operatorname{RoPE}_p(\text{RMSNorm}(W_{kv}^{(s)} e_p, w_{kv,\text{norm}}^{(s)}))$ を系列別 DSpark SWA リング（容量 $C_{\text{ring}} = 256 \ge W_{\text{swa}} + 8$、スロット毎に `slot_pos: i32` タグを保持、初期値 `-1`）へ書込む。検証失敗行 $[P+a+1..P+k]$ は $C_{\text{ring}} > W_{\text{swa}} + 8$ により有効窓 $[P-W_{\text{swa}}..P)$ を決して上書きしないためロールバック不要。`RadixCache` SWA スナップショットにも DSpark リング＋`slot_pos` を同梱する。
- **ブロックドラフト実行 (`propose_dspark`)**:
  - $i_{\text{beg}} = \mathbb{I}[\neg\text{sample\_from\_anchor}]$（1214 は `0`）、ブロック幅 $W = \min(i_{\text{beg}} + \text{max\_k}, B)$。入力列 $[\text{anchor}, \text{MASK}, \dots, \text{MASK}]$（位置 $[P, P+1, \dots, P+W-1]$）を 3 ステージ通す。
  - ブロック Attention はブロック内 $W$ 行に対し**非因果（双方向）**：各クエリ $(b, r)$ が「リング内の $p \in [\max(0, P_b - W_{\text{swa}}), P_b)$ かつ `slot_pos[p % C_ring] == p` の行」と「ブロック内全 $r' \in [0, W)$ 行」を $K = V$, scale $d_h^{-1/2}$, sink $s_h$ で参照し、De-RoPE とグループ射影 $W_{o,a}[g] \to W_{o,b}$ を適用する。
  - 最終ヘッド: $h^{\text{pre}} = \sum_s p_{\text{prev}}[s] X^{(3)}[s]$（未正規化、信頼度ヘッド入力）、$h^{\text{norm}} = \text{RMSNorm}(h^{\text{pre}}, w_{\text{out}}^{\text{norm}})$、ベース logits $\ell^{\text{base}} = W_{\text{output}} h^{\text{norm}}$ をブロック全体 $(B \cdot W)$ 行に対して **1 回** で計算する。
  - 連鎖 Markov & 信頼度ヘッド ($i = i_{\text{beg}}..W-1$): $\text{prev}_{i_{\text{beg}}} = \text{anchor}$、$m_i = W_{\text{markov\_1}}[\text{prev}_i]$、$c_i = \sigma(W_{\text{conf}} [h_i^{\text{pre}}; m_i])$（1-D `conf_proj.weight` `[5376]` はロード時に `[1, 5376]` へ整形）。しきい値と `early_stop` を満たす系列のみ $\ell_i = \ell_i^{\text{base}} + W_{\text{markov\_2}} m_i$ の $\arg\max$ を採択し次ステップへ連鎖する。

---

## 6. `.basalt` v2 コンテナ（`deepseek41` パック）

- 64 KiB ヘッダ (`BASALTMF`, version 2, 2 MiB セクションアライン, SHA-256)。
- セクション: `meta`, `tokenizer/*`, `dense` + `dense.index` (`v3`), `gguf` (4096 B アライン), `experts` + `experts.layout` (`v5`/`v6`/`v8`), `engram` (`Q5_K`/`Q6_K`/`IQ4_NL`/`MXFP4`/`MXFP8`, 256 値/行), `dspark/gguf` (任意), `vision/mmproj` (任意)。
- `experts.layout`:
  - `v5`: 層単位均一 GGUF ブロック (`[gate | up | down]`)
  - `v6`: 層単位均一 NVFP4 (`[gate | up | down | 16B FP32 scales]`)
  - `v8`: エキスパート単位可変ビット幅タイト配置（`STQ PAIR1`, `type_id` `192..212` = 1.50..4.00 bpw, `[gate | up | down | suh_g | svh_g | suh_u | svh_u | suh_d | svh_d]` F16 ベクトル付属）

---

## 7. マルチ GPU・CPU 協調実行と参照リポジトリ引用

クリーンルーム原則に従い、以下の参照リポジトリ・論文からアルゴリズム仕様のみを抽出し、Rust/C/CUDA/AVX2 で独自に再実装した（ソースコードのコピーは含まない）。

### 7.1 `DS-11` Exact Causal SWA Receptive-Field Cone と主要最適化

- **`DS-11` Causal SWA Receptive-Field Cone** (`crates/models/src/deepseek41.rs`):
  - 最終圧縮 KV ソース層 $\ell_y = 20$ より上の層 $\ell \in [20, 39]$ がすべて同一の `kv_source == Some(20)`、`compress_ratio == 1`、`topk_source >= 20`、`candidate_source_layer >= 20` かつ Engram なしであるとき、層 20 の `update_compressed_kv` を全 $T$ トークンに対して実行して `blk.20.comp` を 100% 構築した後、層 $\ell \in [20, 39]$ の Attention / FFN 計算を末尾 `[cut .. T)` のみへ厳密縮小する。
  - `tail_anchor = min(T - (W_swa + block_size), min(rows), min(inject_rows))`、`cone_span = (L - yl) * (W_swa - 1)`、`cut = tail_anchor.saturating_sub(cone_span)`（$L=40, \ell_y=20, W_{\text{swa}}=128, \text{bs}=16$ では末尾 $2,684$ トークン）。`blk.{2,8,14,20}.comp` 全量、全層の SWA テール、DSpark ターゲット特徴、出力 logits は数学的に完全等価（単体テスト `deepseek41_causal_swa_cone_parity`: CPU `max=0.000e0`, CUDA `cone-vs-full max=8.345e-7 mm=0`）。`LK_NO_PROMPT_SKIP=1` で無効化、`LK_FORCE_PROMPT_SKIP=1` で SWA リング非使用バックエンドでも強制検証可。
  - 併せて `HighThroughputEngine::save_swa_snapshots_before_update` で `deepseek41` の中間 `SWA_SNAPSHOT_LANDMARKS` は `lm + bs >= new_computed` のときのみ保存し、循環 SWA リング上書き・Causal Cone 後の陳腐化スナップショット登録を防止。
- **4 KiB ページ統合 `O_DIRECT` Engram リーダ + `POSIX_FADV_DONTNEED`**:
  - 247 GiB RAM 環境で 171.54 GiB エキスパート + 125.89 GiB `Q5_K` Engram を共存させる際、`--ple-io direct` を自動選択し、16 スレッド `lk-ple-io` プールと 4 KiB ページ結合 `O_DIRECT` 読み込みおよび `advise_engram_dontneed()` でページキャッシュ膨張・スワップを回避。
- **AVX2 STQ カーネル & 2 スロープ自己校正プレフィルコストモデル**:
  - `crates/kernels-c/kernels/quant_gemv.c`: `stq_matvec_m1_pairbands` および 16-YMM `stq_matvec_mN_2tile`（トレリス重みを 2 つの N タイル間で 1 回だけ復号し、`me > 4` で線形コスト償却）。
  - `crates/backend-cuda/src/moe_stq.rs`: プレフィル時の単一傾きを 2 スロープモデル `base_us (380) + pair_small_us (22) * min(me, 4) + pair_large_us (7) * max(me - 4, 0)` に分離（`mean_me <= 6` / `> 6` で独立 EMA 校正）。プレフィル中は退避・`FillWorker` DMA をゼロに保ちつつ、生成境界の末尾 2 トークンのみ `tier.note_look(layer, e, 1)` を記録して 1 ラウンド早期昇格させる。
- **Sunk-cost DSpark ブロックドラフト方針 & 24 GB タイト予約**:
  - `crates/models/src/dfly2.rs`: ドラフトのサンクコストを考慮した適応打ち切り。
  - `crates/server/src/tier_setup.rs` (`min_reserve_mib = 4224`)・`crates/backend-cuda/src/lib.rs` (`peer_raw` 予約 `1664 MiB`): GPU0 `772` + GPU1 `1,785` = **`2,557` スロット**の 256 B アライン密充填 Tier-1 VRAM 常駐（`dsv_solo_chunk = 17664` 単一パス実行）。

### 7.2 参照リポジトリ引用（クリーンルーム）

- **Basalt v0.10.0** (`../basalt` `main` `f22d9717b` / タグ `v0.10.0` `a4cfc94f7`, `docs/changelog/{0.8.0,0.10.0}.md`, `src/core/expert_tier_lookup.cpp`, `src/models/deepseek41/{prefill.cpp,prefill_plan.hpp,prefill_ffn_stq.cpp,stq_peer_prefill.cpp,memory_plan.cpp}`):
  - `prefill.cpp` / `prefill_plan.hpp` (`far_below`): 最終圧縮 KV ソース層以降の Causal SWA 受容野コーン切り詰め（`DS-11` の着想元）。
  - `src/core/expert_tier_lookup.cpp`: 被害スロット熱度マージン付き昇格判定 (`admit_margin` / `#2422`)、非退避プレフィル単発ミス処理、層単位固定スロット所有 (`layer_slots`)、未参照 `.prof` スロット (`looks == 0`) のベストフィット退避 (`cap < best_cap`)、統一セッション参照カウンタ (`looks[candidate] >= looks[victim] + 1`)。
  - `prefill_ffn_stq.cpp` / `stq_peer_prefill.cpp` / `memory_plan.cpp`: 混合ビット幅 v8 層におけるバイト長優先 CPU / PCIe 振り分け、プレフィル活性の事前 FP16 ステージング (`#2405`)、幾何形状ベースの厳密 VRAM 予約 (`#2161` / `#2404`)。
- **Strata** (`../strata` commit `209be8e61`, `docs/DISJOINT_EXPERT_CACHE.md`, `docs/DEEPSEEK41.md`):
  - プライマリ GPU とピア GPU 間で `(layer, expert)` の排他的（disjoint）常駐を保証し、重複昇格による実効 VRAM 容量低下を防止。
- **FreeToken** (`../freetoken` commit `9cacd08`, `README.md`, Yang et al. 2026 `arXiv:2608.16157`):
  - 帯域適応型 CPU–GPU 協調実行 ($q^\star$ water-filling ポリシー) に基づき、`max(T_CPU, T_GPU0, T_GPU1)` を最小化するミス分割。
- **Project Maya** (`../maya` commit `da5cc2a1`, `README.md`):
  - 24 GB カード向けのタイトなワークスペース予約方針 (`Maya-S24`: エキスパート領域拡張優先) と実測レイテンシ EMA による自己校正の設計思想。
- **llama.cpp** (`../llama.cpp` commit `749db7f03`, `src/llama-kv-cache-dsv4.{h,cpp}`, `src/models/{deepseek41.cpp,dflash.cpp}`):
  - `deepseek41` / `dflash` の数値検証オラクル、および圧縮 KV / Engram の大規模ホスト I/O 境界設計の参照。
- **SGLang** (`../sglang` commit `99fd01047d`, `python/sglang/srt/mem_cache/{radix_cache,pure_swa_radix_cache,unified_radix_cache}.py`) & **vLLM** (`../vllm` commit `9338831806`, `vllm/v1/spec_decode/`):
  - SWA + Radix/Prefix Cache 共存時のスナップショット境界不変条件、チャンク化プレフィル予算分離、および損失なし Leviathan–Chen 確率的投機検証メトリクス。
