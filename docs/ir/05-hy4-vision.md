# IR-05: Hy4-flash 確率的投機的サンプリングとマルチモーダル Vision (`hy_v4_flash`)

クリーンルーム仕様書 (アルゴリズムとテンソル契約のみを抽出; 外部実装のソースコードは含まない)。

---

## 1. 通常温度 (`temperature > 0`) での無損失・確率的 DFly2 投機的デコード

### 1.1 問題と数学的原理 (Leviathan-Chen 棄却サンプリング)

Hy4-flash の `.basalt` メタデータ (`meta.hf_config`) は通常利用時の既定サンプリング設定 `general.sampling.temp = 0.9` および `speculative_config.draft_sample_method = "probabilistic"` を想定している。

ドラフターが各スロット $j$ で貪欲トークン $d_j = \arg\max Q_j$ のみを提案し、ターゲット検証が独立サンプル $y_j \sim P_j$ と $y_j = d_j$ で一致判定する単純方式では、たとえ $Q_j \equiv P_j$ であっても受理率は $\max_x P_j(x)$ に頭打ちになる（$T = 0.7 \sim 0.9$ で約 $42 \sim 48\%$）。

対照的に、任意の正規化済み離散分布 $Q$ ($\sum_x Q(x) = 1, Q(x) \ge 0$) とターゲット分布 $P = \mathrm{Filter}(\mathrm{logits}, \mathrm{top\_k}, T, \mathrm{top\_p})$ に対し:

1. ドラフト $d \sim Q$ を抽出する（次ステップの `dfly.hc` 条件付けにも $d$ を渡す）。
2. 独立な一様乱数 $u_{\mathrm{acc}} \sim \mathrm{Uniform}[0, 1)$ に対し、
   $$u_{\mathrm{acc}} \cdot Q(d) < P(d)$$
   なら $d$ を受理する（受理確率 $\min(1, P(d)/Q(d))$、全トークン平均で $1 - \mathrm{TV}(P, Q) = \sum_x \min(P(x), Q(x))$）。
3. 棄却時は残差分布
   $$R(x) = \frac{\max(0, P(x) - Q(x))}{\sum_z \max(0, P(z) - Q(z))}$$
   から $y \sim R$ を 1 トークン抽出して終了する。全 $k$ ドラフト受理時はボーナス行 $k$ から通常の $y_k \sim P_k$ を抽出する。

この手順では任意の正規化済み $Q$ に対して出力周辺分布が厳密に
$$P_{\mathrm{out}}(x) = \min(Q(x), P(x)) + \mathrm{TV}(P, Q) \cdot \frac{\max(0, P(x) - Q(x))}{\mathrm{TV}(P, Q)} = P(x)$$
に一致する（**数学的無損失**）。

### 1.2 2-bit スクリーニング出力上の疎分布 $Q$ (`MAX_Q_SUPP = 128`)

DFly2 の 2-bit Lloyd-Max スクリーニング (`k_q8_screen2_topk` + 厳密 Q8_0 再評価 `k_q8_0_rescore_scores`) は全語彙 $V = 120{,}832$ から $n_{\mathrm{cands}} \approx 2{,}240$ 個の重複のない上位候補を得る。

- 候補集合上で `top_k` $\to$ 温度 $T$ (`f64` softmax) $\to$ `top_p` を適用し、上位最大 `MAX_Q_SUPP = 128` 語彙に制限して $f64$ で再正規化 ($\sum_{s \in S_Q} Q(s) = 1$) したものをドラフト分布 $Q$ とする。
- $d \sim Q$ を抽出し、GPU 上では `~(uint32_t)d` を argmax キー互換形式で書き出すことで、`dfly_head_two_steps_sampled` のステップ 0 $\to$ ステップ 1 間でホスト同期なしに `k_embed_q8_from_argmax_keys` を直結できる。
- 上記定理より、$Q$ を上位 $128$ 語彙に制限してもターゲット出力分布 $P$ の厳密性は 100% 保たれる。

### 1.3 GPU 並列検証 (`k_verify_spec_rows`)

- **Case 1 (`top_k == 0 && top_p >= 1.0`)**:
  - Pass 1 で行最大値 $m = \max_i z_i$ を求める。
  - Pass 2 で $S_Q$ ($|S_Q| \le 128$, 昇順ソート済み) 内の $w_i = \exp((z_i - m)/T)$ の総和 $Z_{\mathrm{in}}$ と、$V \setminus S_Q$ 上の総和 $Z_{\mathrm{out}}$ ($Z_P = Z_{\mathrm{in}} + Z_{\mathrm{out}}$) を `f64` 積算すると同時に、$i \notin S_Q$ について Gumbel-max $\arg\max_{i \notin S_Q} ((z_i - m)/T - \ln(-\ln u_i))$ を求める。
  - $i \notin S_Q$ では $Q(i) = 0$ のため $\max(0, P(i) - Q(i)) = P(i)$。よって残差質量 $M_{\mathrm{in}} = \sum_{s \in S_Q} \max(0, P(s) - Q(s))$ と $M_{\mathrm{out}} = Z_{\mathrm{out}} / Z_P$ を分割し、確率 $M_{\mathrm{in}}/(M_{\mathrm{in}}+M_{\mathrm{out}})$ で $S_Q$ 内から、確率 $M_{\mathrm{out}}/(M_{\mathrm{in}}+M_{\mathrm{out}})$ で Pass 2 の Gumbel-max 勝者を選ぶことで、2 パス・アトミックゼロ・ホストフォールバックなしで厳密残差抽出が完結する。
- **Case 2 (`top_k > 0 || top_p < 1.0`)**:
  - 共有メモリ上に抽出した上位候補集合 (`final_keep <= 2048`) の外側では $P(i) = 0 \implies \max(0, P(i) - Q(i)) = 0$。したがって共有メモリ内の候補のみから $Q(i)$ を二分探索で差し引いて厳密残差抽出を行う（`n_cand > 2048` の稀な平坦分布のみホスト参照実装へフォールバック）。
  - Pass 2 の 256 ビンヒストグラムでは `cols > MAX_CAND` のときオーバーフロービン `b == 255` が参照されないため、`if (cols <= MAX_CAND || b < 255)` ガードにより共有メモリ `atomicAdd` 競合を 99.5% 削減する（ビット同一）。

---

## 2. Hy4-flash マルチモーダル Vision (`clip.projector_type = "hy_v4_flash"`)

### 2.1 コンテナ構成と特殊トークン

- `.basalt` セクション `vision/mmproj` は埋め込み GGUF v3 コンテナ (`general.architecture = "clip"`, `clip.projector_type = "hy_v4_flash"`, 441 テンソル、約 996 MiB)。
- `meta.hf_config` の特殊トークン ID:
  - `image_start_token_id = 120118` (`<｜hy_image▁start:opensource｜>`)
  - `image_end_token_id = 120119` (`<｜hy_image▁end:opensource｜>`)
  - `image_token_id = 120120` (`<｜hy_image▁pad:opensource｜>`)
  - `image_newline_token_id = 120121`
- チャットテンプレート (`tokenizer/chat_template.jinja`) は `content` 配列の `image` / `image_url` 要素ごとに `<image_start><image_pad><image_end>` (単一の `120120`) を出力する。

### 2.2 画像前処理 (`fit_size`・Keys バイキュービック・2×2 マージ順パッチ化)

1. **安全ガード (fail-closed)**:
   - $w > 0, h > 0$、総画素数 $w \cdot h \le 64 \times 2^{20}$、アスペクト比 $\max(w, h) / \min(w, h) \le 200.0$。
2. **解像度丸め (`fit_size`)**:
   - `patch = 16`, `merge = 2`, 格子単位 $f = 32$、マージ後トークン範囲 $[\text{min\_tokens}, \text{max\_tokens}] = [4, 4096]$（画素範囲 $[4096, 4{,}194{,}304]$）。
   - まず $h_b = \max(32, \mathrm{round\_even}(h/32)\cdot 32)$、$w_b = \max(32, \mathrm{round\_even}(w/32)\cdot 32)$。
   - $h_b w_b > 4{,}194{,}304$ なら $\beta = \sqrt{4{,}194{,}304 / (hw)}$ で切り捨て丸め ($h_b = \max(32, \lfloor h\beta/32 \rfloor \cdot 32)$ 等)。
   - $h_b w_b < 4096$ なら $\beta = \sqrt{4096 / (hw)}$ で切り上げ丸め ($h_b = \max(32, \lceil h\beta/32 \rceil \cdot 32)$ 等)。
   - それでも $(h_b/32)(w_b/32) > 4096$ の場合は長辺を 32 ずつ縮小する。
3. **分離型 Keys バイキュービック補間 ($a = -0.5$)**:
   - 中心整列座標 $s = (i + 0.5) \cdot (L_{\mathrm{in}} / L_{\mathrm{out}}) - 0.5$（$L_{\mathrm{in}} = L_{\mathrm{out}}$ は恒等コピー）。
   - 水平パス ($[h, w, 3] \to [h, w_b, 3]$、重み和正規化・$[0, 255]$ 丸めクリップ) の後に垂直パス ($[h, w_b, 3] \to [h_b, w_b, 3]$)。
4. **正規化と 2×2 マージ順パッチ化**:
   - 画素値 $u \in [0, 255]$ を $(u - 127.5) / 127.5 \in [-1, 1]$ に正規化。
   - $g_x = w_b/16, g_y = h_b/16, o_w = g_x/2, o_h = g_y/2, N = g_x g_y$。
   - 2×2 ブロック $(y_b, x_b) \in (0..g_y\ \text{step}\ 2) \times (0..g_x\ \text{step}\ 2)$ ごとに $(dy, dx) \in \{0,1\}^2$ の順（`p = dy*2 + dx`）で走査し、各パッチをチャネル先行 $[c \in 0..3][k_y \in 0..16][k_x \in 0..16]$ の 768 次元ベクトルとして $[N, 768]$ を構成する。

### 2.3 SigLIP2 ViT (27 層) + `hy_v4_flash` 2×2 マージャー

- ハイパーパラメータ: $E = 1152$, $F = 4304$, $H = 16$, $D = 72$, $L = 27$, $\varepsilon = 10^{-5}$, 射影出力次元 $P = 3072$。
- **パッチ埋め込み + 128×128 双線形位置埋め込み**:
  - $x_0[t] = \mathrm{patch}[t] \cdot W_{\mathrm{patch}}^T + b_{\mathrm{patch}} + \mathrm{pos\_bilinear}(p_x(t), p_y(t))$。
  - パッチ $t$ の 2D 座標: $g = \lfloor t/4 \rfloor, r = t \bmod 4, p_y = \lfloor g / o_w \rfloor \cdot 2 + \lfloor r/2 \rfloor, p_x = (g \bmod o_w) \cdot 2 + (r \bmod 2)$。
  - 位置テーブル `v.position_embd.weight` は F32 $[128 \times 128, 1152]$。各軸長 $L_{\mathrm{out}}$ に対し、$L_{\mathrm{out}} = 128$ なら恒等、そうでなければ $\mathrm{scale} = (L_{\mathrm{out}} + 0.1) / 128.0$ (`f32`)、$v = \max(0, (i + 0.5)/\mathrm{scale} - 0.5)$ で双線形補間する。
- **Transformer ブロック ($l = 0..26$, RoPE なし・双方向 Full Attention)**:
  - $h = \mathrm{LayerNorm}(x, \mathrm{ln1.w}, \mathrm{ln1.b}, 10^{-5})$
  - $Q, K, V = h W_{\{q,k,v\}}^T + b_{\{q,k,v\}}$、ヘッド次元 $72$、スケール $1/\sqrt{72}$ の全対全双方向 Softmax Attention。
  - $x \leftarrow x + \mathrm{AttnOut} \cdot W_{\mathrm{out}}^T + b_{\mathrm{out}}$
  - $h = \mathrm{LayerNorm}(x, \mathrm{ln2.w}, \mathrm{ln2.b}, 10^{-5})$
  - $\mathrm{up} = \mathrm{GELU}_{\tanh}(h W_{\mathrm{up}}^T + b_{\mathrm{up}})$、ここで $\mathrm{GELU}_{\tanh}(z) = \frac{1}{2} z (1 + \tanh(\sqrt{2/\pi}\, z (1 + 0.044715 z^2)))$。
  - $x \leftarrow x + \mathrm{up} \cdot W_{\mathrm{down}}^T + b_{\mathrm{down}}$。
- **2×2 空間マージャー (`hy_v4_flash`) + `v.image_newline`**:
  - $h = \mathrm{RMSNorm}(x, \mathrm{mm.pre\_norm.weight}, 10^{-5})$ ($[N, 1152]$)。
  - 既に 2×2 マージ順のため、連続 4 パッチを連結して $[o_w o_h, 4608]$ とみなす（パッチ $p \in 0..4$ が $[1152p .. 1152(p+1))$）。
  - GGUF の `mm.0.weight` は `ne = [2, 2, 1152, 4608]` であり、メモリ順 `((o * 1152 + c) * 4 + p)` をロード時に `[o, p * 1152 + c]` へ転置した BF16 行列 $W_{\mathrm{merge}}$ ($[4608, 4608]$) を使う。
  - $\mathrm{mid} = \mathrm{GELU}_{\mathrm{erf}}(h_{\mathrm{grouped}} W_{\mathrm{merge}}^T + b_{\mathrm{mm.0}})$、ここで $\mathrm{GELU}_{\mathrm{erf}}(z) = \frac{1}{2} z (1 + \mathrm{erf}(z / \sqrt{2}))$。
  - $\mathrm{merged} = \mathrm{mid} \cdot W_{\mathrm{mm.2}}^T + b_{\mathrm{mm.2}}$ ($[o_w o_h, 3072]$)。
  - 各行 $y \in 0..o_h$ の $o_w$ トークン末尾に `v.image_newline` ($[3072]$) を 1 行追加し、合計
    $$n_{\mathrm{rows}} = o_h \cdot (o_w + 1)$$
    行の $[n_{\mathrm{rows}}, 3072]$ 埋め込みを返す。

### 2.4 トークン展開・Engram マスク・3D インターリーブ M-RoPE (`[12, 10, 10]`)

- プロンプト中の各 `image_token_id` (`120120`) を $n_{\mathrm{rows}} = o_h (o_w + 1)$ 個の合成トークン ID
  $$\mathrm{syn}(j) = \mathrm{0x8000\_0000} \mid (\mathrm{mix64}(\mathrm{image\_hash}, j) \ \& \ \mathrm{0x7fff\_ffff})$$
  に展開する。
  - $\mathrm{syn}(j) \ge \mathrm{vocab\_size}$ のため、`EngramConfig::hash_into` は自動的に `valid = false`（マスク 0.0）かつ後続テキストの n-gram 先行子には `pad_token_id` を代入する。
  - 同一画像のマルチターン会話は同一の合成 ID 列になるため `RadixCache`・SWA スナップショットと完全に整合し、異画像間では衝突しない。
- **3D インターリーブ M-RoPE (`sections = [12, 10, 10]`, `rope_dim = 64` = 32 ペア)**:
  - ペア $i \in 0..32$ の軸割り当て:
    - $i \bmod 3 = 1 \land \lfloor i/3 \rfloor < s_1$ ($s_1 = 10$): 軸 1 ($h$, 10 ペア)
    - $i \bmod 3 = 2 \land \lfloor i/3 \rfloor < s_2$ ($s_2 = 10$): 軸 2 ($w$, 10 ペア)
    - それ以外: 軸 0 ($t$, 12 ペア)
  - 回転カーソル `cursor` は 0 から開始し、テキストトークンは `[cursor, cursor, cursor]`（`cursor += 1`）、画像ブロック開始位置 `start = cursor` の行 $j \in 0..o_h(o_w+1)$ ($n_x = o_w + 1$) は `[start, start + j / n_x, start + j % n_x]` とし、画像終了後に `cursor = start + max(o_h, o_w + 1)` へ進める。
  - プロンプト長 $N_{\mathrm{prompt}}$ 終了時のオフセット $\Delta_{\mathrm{rope}} = \mathrm{cursor}_{\mathrm{end}} - N_{\mathrm{prompt}}$ を保持し、デコード・DFly2・スパースインデクサープールの論理セル $c \ge N_{\mathrm{prompt}}$ には回転位置 $p = c + \Delta_{\mathrm{rope}}$ を与える一方、KV スロット・SWA リング・`prefix_lens` は常に 1D 論理セル番号 $c$ を用いる。
