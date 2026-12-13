# コードレビュー報告 — 次世代LLM推論エンジン統合実装

レビュー担当: Qwen4-Max（GLM-5.4 実装分の引き継ぎレビュー）
対象: `c9dc798` / `67b3633` / `8c9034b` の3コミット（crates 13個、約16,000行）
基準: `docs/plan.md`（次世代LLM推論エンジン統合設計・開発計画）

## 0. 総評

計画書の「共通Base＋2エンジン分離」「モデル後付け設計」「数値検証なしの最適化禁止」という中核方針は、コードとしてよく表現されている。とくに数値検証ハーネス（f64参照 / ggml逆量子化照合 / llama.cppオラクル / CUDA⇄CPU / スケジューラ不変性）は計画書の要件を実質的に満たしており、本レビューでもそのゲートがバグ検出に決定的に役立った。

一方で、**既知の「Qwen4多層モデルのlogit差」は未解決ではなく、特定・修正可能な実バグだった**。原因は2つの欠陥の組み合わせで、修正後はオラクルとの最大logit差が ~0.18 → 2.1e-4 に改善し、許容値 1e-2 のゲートを通過する。以下に調査結果と、レビューで発見・修正した他の欠陥、計画書とのギャップを報告する。

本レビューでの修正後: `cargo clippy -D warnings` クリーン、テスト30スイート全PASS、`verify sched` / `verify check`(qwen4, 1e-2) / `verify cross` 全PASS。

---

## 1. 既知不具合の調査と修正（最重要）

### 症状
合成 `qwen4exp` モデルで、DeltaNet層とattention層の両方を含む多層構成において、llama.cppオラクルとのlogit差が T≥2 で 0.04〜0.2 に達する（argmaxは一致）。単一ブロックのみ有効な変種では ~1e-7 で一致すると報告されていた。

### 根本原因（2つの欠陥の組み合わせ）

**欠陥A: `gated_delta_net` の decay 適用順序が仕様と逆**
`crates/backend-cpu/src/lib.rs` の状態更新が、

```
delta_j = (v_j - S_j·k)·β      ← 減衰前の S から delta を計算
S_j     = S_j·exp(g) + k·delta_j
```

となっていた。正仕様（llama.cpp `ggml-cpu/ops.cpp` の GATED_DELTA_NET カーネル、Project Maya `docs/qwen4moe/SPEC.md` 5.4）は

```
S      ← S·exp(g)              ← まず状態全体を減衰
delta_j = (v_j - S_j·k)·β      ← 減衰後の S から delta
S_j    ← S_j + k·delta_j
```

である。両者の差は `k·β·(1-exp(g))·(S·k)` で、減衰が1から離れるほど大きい。合成モデルの `g ≈ -1.9`（exp(g)≈0.15）では無視できない差になり、T≥2（状態が前トークンから引き継がれる場合）でのみ顕在化する。T=1 では S=0 なので差が出ない——症状と完全に整合する。

**欠陥B: 回帰テスト（bisect）のゼロ化分類が誤っており、欠陥Aを検出できなかった**
`crates/verify/src/synthetic.rs` の機能別ゼロ化で、DeltaNetブロックの重み `attn_qkv_gate` が名前の `attn_` 接頭辞により **GQA側 (`zero_gqa`) に誤分類**されていた。このため:
- 「DeltaNetのみ有効」変種（`zero_gqa=true`）では `attn_qkv_gate` がゼロ化され、DeltaNet出力が実は0だった。
- 「GQAのみ有効」変種（`zero_ssm=true`）では `ssm_conv1d` がゼロ化され、やはりDeltaNet出力が0だった。

つまり「単一ブロックは一致する」というこれまでの切り分け結果は**DeltaNetに関しては空振り**で、状態再帰が実際に走る構成（=両方有効）でのみバグが現れていた。これが「原因不明」に見えていた理由。

### 修正
1. `gated_delta_net`: 減衰→delta計算→rank-1更新の順に修正（`crates/backend-cpu/src/lib.rs`）。
2. `synthetic.rs`: `attn_qkv_gate` を `zero_ssm` 側に修正し、bisectがDeltaNetを実際に exercising するようにした。

### 検証（修正後）
| 変種 | 修正前 max\|Δ\| | 修正後 max\|Δ\| |
| :-- | :-: | :-: |
| 2L 両方有効 (T=2) | 3.9e-2 | **2.5e-4** |
| 4L フル (T=2) | 1.1e-1 | **3.5e-4** |
| DeltaNetのみ (T=2) | 3.3e-7（空振り） | 1.4e-4（実測） |
| GQAのみ (T=2) | 4.5e-7 | 4.5e-7 |

`verify check --model synthetic-qwen4-f32.gguf --tolerance 1e-2` → **PASS**（max 2.1e-4）。残る ~1e-4 は Maya SPEC 3.2 が明記する「融合/非融合ミキサー・分割/マージ行列積のFMA順序差」由来のビット差で、FP32参照として許容範囲。

回帰テスト `crates/verify/tests/review_regressions.rs::gated_delta_net_decay_order` を追加（f64手計算参照と照合、減衰順序を固定）。

---

## 2. レビューで発見・修正した他の欠陥

| # | 重要度 | 箇所 | 内容 | 修正 |
| :-: | :-: | :-- | :-- | :-- |
| 1 | **高** | `backend-cuda` attention | カーネルが head_dim≤32 前提（warp lane分割）なのに**ガードが無く**、head_dim>32（実Qwen4は256）で先頭32次元のみ計算し残りをゴミにする** silent corruption** | head_dim>32 で明示エラー（fail-closed）。CPUへ誘導 |
| 2 | **高** | `scheduler` admit_front / `engines` collect_step / `server` | KVプールより大きいプロンプトが**永遠にwaitingに留まりクライアントがハング**。`SchedulerOutput.failed` がcollect_stepで捨てられていた | (a) プロンプト単独でプール容量を超える要求は即 permanent fail、(b) failed を `Finished(Cancelled)` として伝播、(c) forward無しでもticketを返す。実機で cancelled 応答を確認 |
| 3 | 中 | `server` `/v1/completions` | `stop` シーケンスを `map(\|_\| vec![])` で**黙って破棄**していた（chat/anthropicは正常） | 正しく `StopField` を展開。実機で stop 動作を確認 |
| 4 | 中 | `engines` low_latency `generate` | 投機的デコードで**受理されたdraftがEOSでも停止せず**bonus以降を生成しうる（greedyと不一致）。既存テストはEOSが出現せず検出不能 | 受理draft内のEOS/max_tokensで打ち切り、generated_tokensをtruncate。greedy一致を維持 |
| 5 | 中 | `backend-cuda` `k_gemv_q4_0` | lane≥16 が `x[base+16+lane]`（最大 base+47）を読み、最終ブロックで**OOB読み**（値は0乗算で無害だがUB）。デッドコード `xlo` も残存 | lane<16 のみ作業・全読みを [base,base+31] に限定、デッドコード除去 |
| 6 | 低 | `engines` high_throughput inline分岐 | stream無し（inline）経路で `attn.seq_ids/history` が空のままforwardされ、リカレントモデルでPLE/GDNが誤コンテキストになる潜在バグ | attnにseq_ids/historyを設定してからforward。`submit_forward` のAPIも整理 |

補足（修正せず記録）:
- `server` engine_thread: stop文字列で終了したリカレント要求の状態リセットが漏れる（request_idは再利用されないため実害は限定的）。
- `backend-cuda` `moe`: expert毎に host↔device 往復（get_floats/from_slice）があり遅い。HashMap反復順で蓄積順が非決定（crossゲート許容値内）。正しさはOK、性能課題。
- `models` qwen4 `SupportsMTP::num_draft_tokens()=1` なのに `draft()` は常にErr。trait実装として不整合（実害なし、n-gram経路のみ使用）。

---

## 3. 計画書準拠チェック

### 実装済み（計画書の中核要件）
- **共通Base層**: `EngineConfig` 単一設定、`ComputeBackend` trait、`CausalLM`＋能力trait、`ModelRegistry` プラグイン登録、統一コンストラクタ `(config, prefix)` ✓
- **2エンジン分離**: LowLatencyEngine / HighThroughputEngine が同一 Model/Backend を共有 ✓
- **課題① Tail ITL**: decode優先・予算分離（`max_num_batched_tokens` / `max_prefill_tokens` / `per_request_chunk_cap`）Chunked Prefill ✓、RECOMPUTEプリエンプション ✓、Ragged flat化 ✓
- **課題② Prefill**: Radixプレフィックスキャッシュ ✓、GEMV/GEMMディスパッチ ✓
- **課題③ スループット**: Paged KV ✓、プロセス/スレッド分離（ForwardStream＋engine thread＋tokio）✓
- **モデル後付け4原則**: 統一コンストラクタ / forwardはflat ids+positions+ForwardContextのみ / 能力trait分離 / プラグインRegistry ✓
- **数値検証ゲート**: f64参照・ggml照合・オラクル・CUDA⇄CPU・スケジューラ不変性、すべてCIに組込 ✓
- **クリーンルーム**: 参照コードのコピー無し、`refs/` はgitignore、オラクルは検証ツール ✓
- **サービング**: OpenAI互換＋Anthropic互換、SSEストリーミング ✓
- **Qwen4 (`qwen4exp`)**: hyper-connections / gated DeltaNet / gated attention / PLE / MoE+shared expert / partial rotary ✓（QSA indexerはfail-closed拒否）

### 部分実装・未実装（計画書に記載があるがコードが無い/不完全）
| 計画項目 | 状態 | 備考 |
| :-- | :-- | :-- |
| **Overlap Scheduler**（N実行中にN+1編成・N-1後処理） | 部分 | ForwardStreamへの投入順直列化はあるが、placeholderトークンによる次ステップ先読み（vLLM AsyncScheduler相当）は未実装。IR-02に明記済み |
| **KVConnector**（PD分離の拡張口） | **本次で追加** | 計画3.1-3が要求するノーオペレーション実装が存在しなかったため、`scheduler/kv_connector.rs` に trait＋`NoopKVConnector` を追加しSchedulerに保持 |
| **HiCache**（階層的KV: host/storage） | 未実装 | Radixのみ。IR-02に未実装と明記。`PreemptionMode::Swap` は予約のみ |
| **FlashAttentionカーネル**（Prefill特化タイル） | 未実装 | CPU/CUDA attentionはトークン毎の素朴なonline-softmaxで、計画のタイル型FlashAttentionではない。正しさは検証済みだが性能設計が未完成 |
| **CUDA Graph / コマンドグラフキャプチャ** | 未実装 | 課題③の「バッチサイズ刻みのグラフキャプチャ」が無い。launch-bound解消は未達 |
| **AVX-512 / ARM NEON・SME** | 部分 | AVX2のみ。計画Phase3のAVX-512/NEONは未対応（本環境はAVX2/FMAのみなので実用上は十分だが計画文言とは差） |
| **in-file MTP / DFlash2 投機的デコード** | フックのみ | `SupportsMTP` traitとn-gram草案はあるが、Qwen4 MTPブロックの実ドラフトは状態スナップショット未実装のためErr。DFlash2/DDTreeは未実装 |
| **VRAM/RAM/SSDハイブリッドMoEオフロード** | フックのみ | `SupportsMoE::last_expert_usage` はあるが、重みは全デバイス常駐。expert tier/SSDオフロードは未実装 |
| **画像入力 `SupportsVision`** | 予約のみ | trait定義はあるが実装モデル無し（計画では後付け可能とされており整合） |

### 実モデル互換性のギャップ（検証は合成モデルのみ）
- **実Qwen4-35B-A3Bはロード拒否**: QSA indexer（compress_ratio>0）を持つため `read_qwen4_config` がfail-closed拒否。計画が名指しするQwen4-35B-A3Bそのものは現状動かない（dense-indexerのqwen4expのみ可）。
- **PLE conv1d の3D重み**: 実GGUFの `ple_conv1d` は3D `[kernel,1,hc_dim]`。`Weight::from_weight_data` は非2Dを `(1, shape[0])` に潰すため、`depthwise_conv1d` が形状不一致で実行時エラーになる（合成モデルは2Dで書くためテストは通る）。実ファイル対応には3D→[channels,taps]の正規化が必要。
- **DeltaNetの H_k < H_v（tiled V順）**: ローダが拒否（fail-closed）。実Qwen4がこれに該当する場合は未対応。

これらは「不正な結果を黙って出す」のではなく拒否/エラーになる点で安全側だが、計画の目標モデルに到達するには追加実装が要る。

**追記 (2026-12-13)**: 上記 3 点は対応済み — QSA indexer は dense フォールバック (選択予算以下で厳密一致、超過は拒否)、PLE 3D conv はローダーで正規化、tiled V 順序は実装して合成モデルと実モデルの両方でオラクル一致。分割 GGUF ロードも追加し、実 Qwen4-35B-A3B (Unsloth GGUF) が CPU で動作する (`docs/models.md` §7)。CUDA の head_dim > 32 は未対応のまま。

---

## 4. 検証状態（本次レビュー修正後）

- `cargo clippy --workspace --all-targets --features cuda -- -D warnings`: クリーン
- `cargo test --workspace --release --features cuda`: 30スイート全PASS
- `verify sched`（スケジューラ不変性）: bit-identical PASS
- `verify check`（qwen4, 許容1e-2）: PASS（max 2.1e-4）
- `verify cross`（CUDA⇄CPU, 許容1e-2）: PASS
- 実機サーバ: `/v1/completions` の stop 動作、 oversizedプロンプトの cancelled 応答を確認
- 追加回帰テスト: `review_regressions.rs`（DeltaNet減衰順序のf64照合、oversized要求の終了）

## 5. 推奨フォローアップ（優先度順）
1. **実Qwen4-35B-A3B対応**: QSA indexerカーネル、PLE 3D conv重み正規化、tiled V順。計画の目標モデル到達に必須。
2. **FlashAttentionタイルカーネル＋CUDA Graph**: 課題②③の性能要件。現状は正しさ優先の素朴実装。
3. **CUDA attention の head_dim>32 対応**: 本次はガードで封じたが、実モデル（head_dim 128/256）をCUDAで動かすにはタイル化が要る。
4. **Overlap Scheduler のplaceholder先読み**: vLLM AsyncScheduler相当でGPUアイドルを隠蔽。
5. **HiCache / MoEオフロード**: 計画Engine B/Low-Latencyの残要件。
6. 投機的デコードのEOS-in-draft専用回帰テスト（本次は修正したが、EOSが出現するモデルでの固定テストが未整備）。

## 6. 結論
中核アーキテクチャと数値検証基盤は計画書に沿って well-built。既知の最大の問題（Qwen4 logit差）は**テストの誤分類に隠れた実バグ**であり、特定・修正・回帰テスト化まで完了した。silent corruption（CUDA head_dim）とクライアントハング（oversized要求）という運用上重要な欠陥も修正済み。残るは主に性能カーネル（FlashAttention/Graph）と実モデル互換（QSA/PLE3D/tiled-V）で、これらは計画の後続フェーズに相当する未実装項目として明確に切り分けられている。
