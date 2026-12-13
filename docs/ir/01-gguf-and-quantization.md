# IR-01: GGUF と量子化フォーマット

参照: `refs/llama.cpp/ggml/src/ggml-common.h` (ブロック定義), `ggml-quants.c` (逆量子化), `docs/gguf.md` (仕様)。以下は仕様の抜粋であり、`crates/gguf` はこれを独立に実装している。

## 1. コンテナ (GGUF v3, little-endian)

```
magic "GGUF" | u32 version(=3) | u64 tensor_count | u64 kv_count
kv_count × { u64 len, utf8 key, u32 value_type, value }
tensor_count × { string name, u32 n_dims, u64[n_dims] dims, u32 type, u64 offset }
padding to general.alignment (default 32)
tensor data...
```

- 値型: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array(u32 elem_type, u64 count, ...), 10 u64, 11 i64, 12 f64
- `dims[0]` が最も速く変化する軸。行列表現 `[rows, cols]` ではファイル上 `dims = [cols, rows]`。したがって `logical_shape = dims.reverse()`。
- 古いファイルは HF 風の `.weight` / `.bias` 接尾辞を持つ (`token_embd.weight`)。ローダは接尾辞を剥がしてから名前を解決する。
- 3 次元の expert テンソル (`ffn_gate_exps`) は `[hidden, ffn, experts]` で expert-major。expert 毎の 2 次元スライスはゼロコピーで切り出せる。

## 2. ggml 型とブロック layout

| 型 (id) | block size | bytes/block | layout |
| :-- | :-: | :-: | :-- |
| F32 (0), F16 (1), BF16 (30) | 1 | 4 / 2 / 2 | 単純配列。BF16 は f32 の上位 16 bit |
| Q4_0 (2) | 32 | 18 | `f16 d; u8 qs[16]` — `y[j]=(qs[j]&0xF)-8`, `y[j+16]=(qs[j]>>4)-8`, ×d |
| Q4_1 (3) | 32 | 20 | `f16 d; f16 m; u8 qs[16]` — `x*d+m` |
| Q5_0 (6) | 32 | 22 | `f16 d; u8 qh[4]; u8 qs[16]` — 5 bit 目は `qh` の bit j / bit j+12 |
| Q5_1 (7) | 32 | 24 | `f16 d; f16 m; qh[4]; qs[16]` |
| Q8_0 (8) | 32 | 34 | `f16 d; i8 qs[32]` — `q*d` |
| Q2_K (10) | 256 | 84 | `u8 scales[16]; u8 qs[64]; f16 d; f16 dmin` — 2 bit × 16 sub-block、`dl=d*(sc&0xF)`, `ml=dmin*(sc>>4)` |
| Q3_K (11) | 256 | 110 | `u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d` — 3 bit (2 bit + hmask 1 bit)、scales は 12 byte から 16 byte の i8 へ展開、`-32` オフセット |
| Q4_K (12) | 256 | 144 | `f16 d; f16 dmin; u8 scales[12]; u8 qs[128]` — 8 sub-block (32 毎)。scale/min は 12 byte に 6 bit × 16 個としてパック (`get_scale_min_k4`) |
| Q5_K (13) | 256 | 176 | `f16 d; f16 dmin; scales[12]; u8 qh[32]; u8 qs[128]` |
| Q6_K (14) | 256 | 210 | `u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d` — 6 bit, `-32` オフセット、scale は 16 sub-block |

`get_scale_min_k4(j, q)`: `j<4` なら `(q[j]&63, q[j+4]&63)`、それ以外は `((q[j+4]&0xF)|((q[j-4]>>6)<<4), (q[j+4]>>4)|(q[j]>>6)<<4)`。

### 実装上の注意（検証で確認した点）

- f16→f32 の subnormal は `±frac * 2^-24`。**符号を落とすと Q5_1 等で誤差になる**（実際に発生したバグ）。
- Q4_K の 32 byte は「低ニブル 32 個 → y[0..32)、高ニブル 32 個 → y[32..64)」であり、Q4_0 の「16 byte を前半/後半に分ける」規則とは**異なる**。
- K-quant の量子化 (=書き込み) は実装せず、テストモデルは `llama-quantize --pure` で作る。量子化誤差の評価は逆量子化後の FP32 計算に対して行う。
- Qwen3-MoE には shared expert がなく、Qwen2-MoE には `ffn_gate_inp_shexp` (sigmoid gate) 付きの shared expert がある。また **Qwen2-MoE の `norm_topk_prob` は false**（top-k 重みを再正規化しない）。これは `ModelConfig.normalize_expert_weights` として model 毎に持つ。

## 3. アーキテクチャ毎の RoPE

llama.cpp の converter は `llama` / `mistral` / `mixtral` 等の q/k 重みを事前置換するため、これらは **interleaved (NORM)** RoPE (`(x[2i], x[2i+1])` のペア) を使う。`qwen2` / `qwen3` / `qwen3moe` 等は HF と同じ **rotate-half (NEOX)**。`GgufLoader` はアーキテクチャ名から `RopeType` を決める。誤ると logits が完全に壊れるため、オラクル検証の主目的の一つ。

## 4. 正準テンソル名

GGUF 名 → エンジン内部名 (HF 風):

```
token_embd            -> model.embed_tokens          output_norm -> model.norm          output -> lm_head
blk.i.attn_norm       -> model.layers.i.input_layernorm           attn_q/k/v -> self_attn.{q,k,v}_proj
blk.i.attn_q_norm/k_norm -> self_attn.q_norm / k_norm (Qwen3 系, head_dim 毎の RMSNorm)
blk.i.attn_output     -> self_attn.o_proj                          ffn_norm    -> post_attention_layernorm
blk.i.ffn_gate/up/down -> mlp.{gate,up,down}_proj
blk.i.ffn_gate_inp    -> mlp.gate (router)                        ffn_gate_exps -> mlp.experts.{e}.gate_proj (3D を分割)
blk.i.ffn_gate_inp_shexp -> mlp.shared_expert_gate               ffn_*_shexp  -> mlp.shared_expert.{gate,up,down}_proj
```
