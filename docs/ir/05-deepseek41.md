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
