# IR-03: MoE・投機的デコード

参照: Qwen2/Qwen3-MoE の HF 実装 (`modeling_qwen2_moe.py`, `modeling_qwen3_moe.py`), Strata / TensorRT-Edge-LLM の投機的デコード (DFlash2 / DDTree), LiteRT-LM の SSD バックド MoE の議論。

## 1. Sparse MoE フォワード

```
router = x @ W_gate^T                # [T, E]
(idx, w) = top-k softmax(router, k)  # softmax over all E, select top-k
w = w / sum(w)                       # only if norm_topk_prob (Qwen3-MoE, Mixtral); NOT for Qwen2-MoE
y = Σ_j w_j · down_e(silu(gate_e(x)) · up_e(x))     # e = idx_j
if shared expert:  y += shared(x)  (· sigmoid(shared_gate(x)) for Qwen2-MoE)
```

- 重み: `mlp.experts.{e}.{gate,up,down}_proj` (GGUF の 3D tensor を expert 毎に分割)、`mlp.gate` (router)、`mlp.shared_expert.*`、`mlp.shared_expert_gate`。
- Grouped 実装方針: トークンを expert 毎に gather → expert 毎に GEMM → weighted scatter-add (`ComputeBackend::moe`)。CUDA はこの構造を GroupedGEMM に差し替えられる。
- 計画書の「VRAM/RAM/SSD ハイブリッド MoE オフロード」: `SupportsMoE::last_expert_usage` が直前の forward で使用した expert を返すので、オフロード制御はこれを見て次層の expert を先読みする。本実装では重みは全てデバイスに置く (Phase 4 の拡張点としてフックのみ用意)。

## 2. 投機的デコード (Low-Latency Engine)

### n-gram (prompt lookup) drafting
文脈の接尾辞 (長さ 1..n) が以前に出現した位置を探し、その直後のトークンを草案として提出する。外部の draft model が不要で、コードや繰り返しの多いテキストで受理率が高い。

### 検証 (1 forward で k+1 トークン)
`[last_token, draft_1, ..., draft_k]` を **k+1 個の 1 トークンからなるセグメント**として同じ block table で batch 化する (`cu_seqlens_q = [0,1,...,k+1]`, `seq_lens = [p0+1, ..., p0+k+1]`)。各セグメントの最終位置の logits が、その位置まで消費した場合の next-token 分布になる。greedy なら草案と argmax を先頭から比較し、受理した分 + 1 (bonus) だけ進める。

- 却下された草案位置の KV スロットはゴミが残るが、以後の attention は `seq_len` までしか読まないため安全。次に同じ位置を書くときに上書きされる。
- 統計: `LowLatencyStats.draft_tokens / accepted_draft_tokens`。

### in-file MTP (拡張口)
`SupportsMTP` trait で `draft(hidden) -> TensorHandle` を定義。DeepSeek-V3 系の MTP head を `prefix` 付きで `ModelRegistry` に登録し、`draft()` の出力を n-gram の代わりに提出すれば同一の検証パスで動く。DFlash2 / DDTree (木状の複数草案) もセグメントを増やすだけで同じ機構で検証できる。

## 3. 検証
- MoE (qwen3moe / qwen2moe, K-quant 含む) は llama.cpp オラクルと argmax 一致、logit 最大誤差 ~2e-3 (F32) / ~0.08 (Q4_K_M)。`norm_topk_prob` の違いをオラクル検証が検出した。
- 投機的デコードの受理/却下は、受理結果が greedy 生成 (`step_single` のみ) と同一になることを単体テストで保証する。
