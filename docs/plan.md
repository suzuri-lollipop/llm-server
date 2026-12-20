# 次世代LLM推論エンジン 設計・開発計画

> **このドキュメントの役割**: 設計の根拠となったバックエンド調査とフェーズ計画 (ロードマップ)。
> 実装済みのアーキテクチャ解説は [README.md](../README.md)、変更手順・必須ゲート・はまりどころは [AGENTS.md](../AGENTS.md) に移しました (2026-12-15 に重複を解消)。コードの事実上仕様が `crates/` です。

2026年12月4日の **Qwen4-35B-A3B** 公開や **DeepSeek-V4.1** 対応に呼応し、直近1週間（2026年12月6日〜12月13日）で主要な推論バックエンドが一斉に大型更新・対応を競い合っています。

本ドキュメントでは、主要バックエンドの長所を整理したうえで、**「共通ベースを統一し、単体（低レイテンシ）と並列（高スループット）で実行エンジンを分離する」**基本実装方針、モデル後付け設計、およびLLMの解読・自己改善ループを活用した開発計画をまとめます。実装方針の詳細 (層構成・各原則のコード上の対応) は §2 の要約にとどめ、本体は README に移しました。

---

## 1. ここ1週間（2026年12月6日〜13日）に話題・更新された推論バックエンド一覧

| バックエンド | 主言語 | 直近1週間の主な動き（公式ソース） | 統合エンジンへ抽出すべき長所 |
| :--- | :--- | :--- | :--- |
| **Strata** | C++ / SYCL / Metal / CUDA | v0.2.29配布（12/10）、61k超スター到達。Qwen4-35B-A3Bの融合テンソル・in-file MTP・KV-streaming対応が進行。([GitHub](https://github.com/niko1221/strata) / [Issue #7808](https://github.com/Niko1221/Strata/issues/7808)) | 6〜24GB VRAM＋システムRAMでの大規模MoE実行、異種GPU対応インターフェース、in-file MTP投機的デコード、OpenAI＋Anthropic両互換API。 |
| **vLLM** | Python + C++ / CUDA | **v0.35.0** をリリース。CUDAに加えROCm・Intel XPU向けホイールを同時提供。Qwen4-35B-A3B公式推奨サーバー。([Releases](https://github.com/vllm-project/vllm/releases) / [Docs](https://docs.vllm.ai/en/latest/design/arch_overview/)) | V1のマルチプロセス分離（APIサーバー / EngineCore / GPU Worker）、高スループット連続バッチングとページ単位KVキャッシュ管理。 |
| **SGLang** | Python + C++ / CUDA | 12/6〜11にかけてQwen4のスパースアテンション（QSA）やGLM-5.3-FlashのMTP対応を推進。12/10に **DeepSeek-V4.1** 向けドキュメント公開。([Docs](https://docs.sglang.ai/) / [DeepSeek-V4.1](https://docs.sglang.ai/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1)) | **RadixAttention** によるプレフィックスKVキャッシュ再利用と、**HiCache** による階層的KVキャッシュ管理。 |
| **llama.cpp** | C / C++ | 12/10〜12にプレリリース **b13171** を公開（ARM64 Snapdragon・Windows CUDAバイナリ配布、RPC修正）。Qwen4（Text＆Vision）対応。([Releases](https://github.com/ggml-org/llama.cpp/releases) / [README](https://github.com/ggml-org/llama.cpp/blob/master/README.md)) | 単一ファイル規格 **GGUF** のエコシステム、豊富な量子化フォーマット、極小依存のCPU・エッジ移植性。 |
| **TensorRT Edge-LLM** | C++ / CUDA / TensorRT | 12月の **Release 0.12.1** でQwen4-35B-A3BのDay-0対応、DFlash2・DDTree投機的デコード、LiquidAI LFM2.5/LFM3対応を追加。([GitHub](https://github.com/NVIDIA/TensorRT-Edge-LLM)) | 軽量C++エッジランタイム設計、DFlash2/DDTreeによる高度な投機的デコード、mixed prefill/decodeのin-flight batching。 |
| **TensorRT-LLM** | C++ / CUDA / Python | 12/7に最新リリースを公開。PyTorchネイティブバックエンドをコア据え置きで拡張性と最適化を両立。([Releases](https://github.com/NVIDIA/TensorRT-LLM/releases) / [Arch Docs](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/arch_overview.md)) | NVIDIA最新GPU世代向けカスタムカーネル設計、FP8/FP4など低精度演算パイプラインの最適化手法。 |
| **Kapitsa** | Metal / MLX | 12/11更新。Qwen4-35B-A3B（画像入力含む）のMLX 4-bit動作に対応。Qwen・Nemotron特化のApple Silicon高速エンジン。([GitHub](https://github.com/nace-ai/kapitsa)) | Apple SiliconのUnified Memoryに特化したゼロコピー志向の設計、OpenAI＋Anthropic両API互換。 |
| **LiteRT-LM** | C++ / Metal / GPU | 12/10更新。Qwen4-35B-A3Bマルチモーダルおよび `--speculative-decoding=on` 対応を掲載。RAM超過MoEのSSDオフロード設計も議論中。([GitHub](https://github.com/google-ai-edge/LiteRT-LM) / [Issue #4941](https://github.com/google-ai-edge/LiteRT-LM/issues/4941)) | オンデバイス・省メモリ実行基盤、SSDバックドのMoEエキスパート動的ロード設計。 |
| **Pyxis** | Rust / Metal | 12/6にApple M4 Maxでの `llama.cpp` 対比ベンチマークを公開。Candleやllama.cpp非依存の純Rustフルスクラッチ実装。([GitHub](https://github.com/mizzy/pyxis)) | 外部MLフレームワーク非依存の簡潔な純Rustパイプライン、**CPU参照実装に対するLogit誤差許容テスト**による品質保証。 |
| **infr** | Rust / Vulkan / Metal | 12月にベンチマーク更新。純RustでVulkan（`ash` / SPIR-V）・Metal（MSL）・CPUを単一 `Backend` trait背後に統合。Gemma 4やQwen3.5/3.6（ハイブリッドDeltaNet+Attention）対応。([GitHub](https://github.com/kryptic-sh/infr)) | CUDA非依存でAMD/NVIDIA/Intel/Appleを横断する `Backend` trait抽象化、GGUFのHugging Faceキャッシュ共有設計。 |
| **ExLlamaV3** | C++ / CUDA | 12/2〜8にかけ継続開発。Cornell RelaxMLのQTIPを簡素化した高圧縮・高精度量子化 **EXL3** を実装。([GitHub](https://github.com/turboderp-org/exllamav3)) | 超低ビット領域で精度劣化を抑えるEXL3系の高度な逆量子化・行列積カーネル設計。 |

---

## 2. 設計方針 (決定事項の要約)

層構成・データフロー・各原則の実装箇所は **[README.md](../README.md) の「アーキテクチャ」** を参照。
ここでは「なぜこの形にしたか」だけを記録します。

* **3 層ハイブリッド構成** — オーケストレーション (Rust) / 計算カーネル (C・CUDA) / ホットスポット (AVX2 intrinsics・インライン PTX)。エンジン全体をアセンブリで書くと新モデル追従で破綻するため、下層はプロファイラで判明した最内ループに限定する。
* **共通 Base 統一 / 実行 Engine 分離** — 単体推論 (メモリ帯域・カーネル起動律速) と並列サービング (演算器・スケジューリング律速) ではボトルネックが真逆。重み・モデル・KV・デバイス抽象は 1 系統に統合し、スケジューリング方針だけを 2 系統 (Engine A Low-Latency / Engine B High-Throughput) に分ける。
* **重点 3 課題** — ① 推論中の新規プロンプトによる Tail ITL 悪化 → デコード優先のトークン予算 + `max_prefill_tokens` / `per_request_chunk_cap` の予算二重分離 + Overlap Scheduler + PD 分離用 `KVConnector` の拡張口。② Prefill の遅さ → トークン数で decode 用 GEMV からタイル GEMM (テンソルコア) へ自動切替、FlashMLA-TC / GQA TC FlashAttention タイル、Ragged tensor でパディング FLOPs ゼロ、Radix 木で接頭辞の計算自体を捨てる (Unabsorbed SWA FlashAttention 等は継続開発中)。③ 並列スループット → プロセス分離、Paged KV + RECOMPUTE プリエンプション、CUDA Graph。
* **モデル後付け 4 原則** — 統一コンストラクタ `(config, prefix)` / モデルは実行形態を知らない / capability トレイト分離 / プラグイン型 `ModelRegistry`。
* **設計制約として固定した不変条件** — KV キャッシュおよびリカレント状態のデータ操作・スナップショットはすべて GPU の Forward ストリーム上に直列化する (Mamba / DeltaNet 系でのデータ競合を防ぐため、overlap してよいのは enqueue まで)。

---

## 3. アーキテクチャ骨格の初期スケッチ（Rust）

2026-12-13 に設計を確定させるために書いた最小骨格です (共通ベース・モデル後付け登録・2エンジン分離・Chunked Prefill予算分離)。**実測の仕様は `crates/engine-core` と README が優先**で、ここでは論理だけを残します。実際のテンソル演算は `ComputeBackend` の背後に C/C++/CUDA で差し込みます。

```rust
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

// 1. 共通設定 (拡張時に全モデルのシグネチャを壊さない)
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub architecture: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub layer_quant_policy: HashMap<String, QuantType>,
    pub max_num_batched_tokens: usize,
    pub max_prefill_tokens: usize,
    pub per_request_chunk_cap: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum QuantType { Fp16, Fp8, Q4K, Exl3 }

// 2. 計算バックエンド抽象化 (Rust <-> C/C++/ASMカーネル境界)
#[derive(Clone, Debug)]
pub struct TensorHandle {
    pub id: u64,
    pub shape: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub enum KernelDispatchProfile {
    LowLatencySingle,
    HighThroughputBatched,
}

pub struct ForwardContext<'a> {
    pub profile: KernelDispatchProfile,
    pub slot_mapping: &'a [i32],
    pub cu_seqlens_q: &'a [i32],
    pub backend: &'a dyn ComputeBackend,
}

pub trait ComputeBackend: Send + Sync {
    fn linear(&self, input: &TensorHandle, weight_prefix: &str, profile: KernelDispatchProfile) -> TensorHandle;
    fn attention(&self, q: &TensorHandle, k: &TensorHandle, v: &TensorHandle, layer_prefix: &str, ctx: &ForwardContext) -> TensorHandle;
    fn lm_head(&self, hidden: &TensorHandle, profile: KernelDispatchProfile) -> TensorHandle;
    fn sample_next_tokens(&self, logits: &TensorHandle, num_seqs: usize) -> Vec<u32>;
}

// 3. モデルベースインターフェース & 後付け登録 (ModelRegistry)
pub trait CausalLM: Send + Sync {
    fn forward(&self, input_ids: &[u32], positions: &[u32], ctx: &ForwardContext) -> TensorHandle;
    fn get_input_embeddings(&self, input_ids: &[u32], backend: &dyn ComputeBackend) -> TensorHandle;
}

pub trait SupportsRecurrentState {
    fn snapshot_state_on_forward_stream(&self, request_id: u64);
}

pub type ModelFactory = fn(&EngineConfig, &str) -> Arc<dyn CausalLM>;

pub struct ModelRegistry {
    factories: HashMap<String, ModelFactory>,
}

impl ModelRegistry {
    pub fn new() -> Self { Self { factories: HashMap::new() } }
    pub fn register_model(&mut self, arch_name: &str, factory: ModelFactory) {
        self.factories.insert(arch_name.to_string(), factory);
    }
    pub fn build(&self, config: &EngineConfig) -> Result<Arc<dyn CausalLM>, String> {
        let factory = self.factories.get(&config.architecture)
            .ok_or_else(|| format!("未登録のモデルアーキテクチャ: {}", config.architecture))?;
        Ok(factory(config, ""))
    }
}

// 4. 分離された2つの実行エンジン (共通のModelとBackendを共有)
#[derive(Clone, Debug)]
pub struct SequenceRequest {
    pub request_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub num_computed_tokens: usize,
}

impl SequenceRequest {
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.num_computed_tokens)
    }
    pub fn is_decoding(&self) -> bool {
        self.num_computed_tokens >= self.prompt_tokens.len()
    }
}

// エンジンA: Low-Latency Engine (単体・省VRAM特化)
pub struct LowLatencyEngine {
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
}

impl LowLatencyEngine {
    pub fn new(model: Arc<dyn CausalLM>, backend: Arc<dyn ComputeBackend>) -> Self {
        Self { model, backend }
    }

    pub fn step_single(&self, req: &mut SequenceRequest) -> u32 {
        let (input_ids, positions): (Vec<u32>, Vec<u32>) = if !req.is_decoding() {
            let start = req.num_computed_tokens;
            (req.prompt_tokens[start..].to_vec(), (start as u32..req.prompt_tokens.len() as u32).collect())
        } else {
            let last_token = *req.generated_tokens.last().or_else(|| req.prompt_tokens.last()).unwrap_or(&0);
            (vec![last_token], vec![req.num_computed_tokens as u32])
        };

        let cu_seqlens = [0, input_ids.len() as i32];
        let slot_mapping: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::LowLatencySingle,
            slot_mapping: &slot_mapping,
            cu_seqlens_q: &cu_seqlens,
            backend: self.backend.as_ref(),
        };

        let logits = self.model.forward(&input_ids, &positions, &ctx);
        let next_token = self.backend.sample_next_tokens(&logits, 1)[0];
        req.num_computed_tokens += input_ids.len();
        if req.is_decoding() { req.generated_tokens.push(next_token); }
        next_token
    }
}

// エンジンB: High-Throughput Engine (並列サービング・Chunked Prefill特化)
pub struct HighThroughputEngine {
    config: EngineConfig,
    model: Arc<dyn CausalLM>,
    backend: Arc<dyn ComputeBackend>,
    running: Vec<SequenceRequest>,
    waiting: VecDeque<SequenceRequest>,
}

impl HighThroughputEngine {
    pub fn new(config: EngineConfig, model: Arc<dyn CausalLM>, backend: Arc<dyn ComputeBackend>) -> Self {
        Self { config, model, backend, running: Vec::new(), waiting: VecDeque::new() }
    }

    pub fn enqueue(&mut self, req: SequenceRequest) {
        self.waiting.push_back(req);
    }

    pub fn step_batched(&mut self) -> Vec<(u64, Option<u32>)> {
        let mut remaining_total_budget = self.config.max_num_batched_tokens;
        let mut remaining_prefill_budget = self.config.max_prefill_tokens;
        let mut flat_input_ids = Vec::new();
        let mut flat_positions = Vec::new();
        let mut cu_seqlens_q = vec![0];
        let mut slot_mapping = Vec::new();
        let mut scheduled = Vec::new();

        // フェーズ1: Decode中リクエストを最優先で詰める
        for (idx, req) in self.running.iter().enumerate() {
            if req.is_decoding() && remaining_total_budget >= 1 {
                let last_token = *req.generated_tokens.last().or_else(|| req.prompt_tokens.last()).unwrap_or(&0);
                let pos = req.num_computed_tokens as u32;
                flat_input_ids.push(last_token);
                flat_positions.push(pos);
                slot_mapping.push(pos as i32);
                cu_seqlens_q.push(flat_input_ids.len() as i32);
                scheduled.push((idx, 1, true));
                remaining_total_budget -= 1;
            }
        }

        // フェーズ2: 残余予算に新規リクエストを昇格させつつChunked Prefillを詰める
        while remaining_total_budget > 0 && remaining_prefill_budget > 0 {
            if let Some(req) = self.waiting.pop_front() { self.running.push(req); } else { break; }
        }

        for (idx, req) in self.running.iter().enumerate() {
            if !req.is_decoding() && remaining_total_budget > 0 && remaining_prefill_budget > 0 {
                let chunk_len = req.remaining_prefill_tokens()
                    .min(self.config.per_request_chunk_cap)
                    .min(remaining_prefill_budget)
                    .min(remaining_total_budget);

                let start = req.num_computed_tokens;
                let end = start + chunk_len;
                for p in start..end {
                    flat_input_ids.push(req.prompt_tokens[p]);
                    flat_positions.push(p as u32);
                    slot_mapping.push(p as i32);
                }
                cu_seqlens_q.push(flat_input_ids.len() as i32);
                scheduled.push((idx, chunk_len, end >= req.prompt_tokens.len()));
                remaining_total_budget -= chunk_len;
                remaining_prefill_budget -= chunk_len;
            }
        }

        if flat_input_ids.is_empty() { return Vec::new(); }

        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            slot_mapping: &slot_mapping,
            cu_seqlens_q: &cu_seqlens_q,
            backend: self.backend.as_ref(),
        };

        let logits = self.model.forward(&flat_input_ids, &flat_positions, &ctx);
        let sampled_tokens = self.backend.sample_next_tokens(&logits, scheduled.len());

        let mut outputs = Vec::with_capacity(scheduled.len());
        for ((idx, chunk_len, should_emit), tok) in scheduled.into_iter().zip(sampled_tokens) {
            let req = &mut self.running[idx];
            req.num_computed_tokens += chunk_len;
            if should_emit {
                req.generated_tokens.push(tok);
                outputs.push((req.request_id, Some(tok)));
            } else {
                outputs.push((req.request_id, None));
            }
        }
        outputs
    }
}
```

---

## 4. LLM解読＆自己改善ループによる5フェーズ開発計画

全リポジトリのソースコードをそのままLLMに投入せず、**「解析仕様書（IR）化 → 最小コア実装 → 数値検証付き自己改善ループ」**の順に進めます。

### Phase 1: 対象リポジトリの領域別解読と設計仕様書（IR）の抽出
* コードの直接マージは禁止し、アルゴリズム仕様のみをMarkdownへ抽出する。
* **モデル形式・量子化:** `llama.cpp`（GGUF・K-Quant）、`ExLlamaV3`（EXL3）
* **スケジューリング・KVキャッシュ:** `vLLM`（V1プロセス分離・Chunked Prefill）、`SGLang`（RadixAttention / HiCache）
* **ハイブリッドAttention・MoE・投機的デコード:** `Strata`、`TensorRT Edge-LLM`（DFlash2/DDTree）、`LiteRT-LM`（SSDバックドMoE）
* **バックエンド抽象化:** `infr`（`Backend` trait）、`Pyxis`（最小実行ループ・Logit検証）

### Phase 2: Rustによる共通ベースと「数値検証ハーネス」の構築
* 外部MLライブラリ非依存の純RustでCPU FP32参照バックエンドを構築し、Dense型・MoE型の各1モデルをGGUFから1トークン生成できるようにする。
* **Logit等価性テストの自動化:** 参照出力との最大Logit誤差（max delta logit）を許容値未満に収めるCIテストを実装し、自己改善ループの安全装置とする。
* `ComputeBackend` から C/C++カーネルを呼ぶ最小FFI境界を固定する。

### Phase 3: 計算カーネル（C/C++・SIMD・GPU）の段階的実装
* まず主開発マシンのバックエンド1種（CUDA / Metal / Vulkanのいずれか）を完成させ、Decode用GEMVとPrefill用タイリングGEMM・FlashAttentionのディスパッチを実装する。
* CPU向けはAVX-512 / NEONのSIMD Intrinsicsまたはインラインアセンブリで量子化GEMVを高速化する。

### Phase 4: 2系統エンジンと高度機能の統合
* **Low-Latency Engine:** VRAM/RAM/SSDハイブリッドMoEオフロード、in-file MTP / DFlash2投機的デコード。
* **High-Throughput Engine:** RadixAttention＋HiCache、Overlap Scheduler、Chunked Prefill、RECOMPUTEプリエンプション、`KVConnector`。
* **サービング層:** OpenAI互換およびAnthropic互換APIエンドポイントをAxum等で提供。

### Phase 5: LLM自己改善ループ（カーネル自動チューニング基盤）の稼働
1. **プロファイリング:** TTFT / Prefill tok/s / Decode tok/s / メモリ帯域利用率を計測し最遅カーネルを特定。
2. **パッチ生成:** LLMにカーネルコードとハードウェア仕様を渡し、最適化パッチを生成。
3. **自動ゲート検証:** ビルド → **Logit等価性テスト（必須通過）** → インターリーブ実測ベンチマークを実行。
4. **採択・リバート:** Logit誤差が閾値未満かつ統計的に有意な高速化が確認されたパッチのみ自動コミットする。

### 進捗状況 (2026-12-15 時点)

| Phase | 内容 | 状態 |
| :-- | :-- | :-- |
| 1 | 対象リポジトリの領域別解読と IR 抽出 | **完了** — `docs/ir/01〜04` (コードコピーなし) |
| 2 | 共通ベース + 数値検証ハーネス (純 Rust CPU FP32 参照) | **完了** — `engine-core` / `backend-cpu` / `verify`、f64 参照 4.6e-6、llama.cpp オラクルと argmax 全一致 |
| 3 | 計算カーネルの段階的実装 | **完了相当** — CUDA (decode GEMV・タイル GEMM・paged/MLA/QSA attention・grouped-64 int8 KV・Qwen4 & Hy4 の層・CUDA Graph)、C/AVX2 GEMV。AVX-512 / NEON・SME は未対応 |
| 4 | 2系統エンジン + 高度機能 + サービング層 | **ほぼ完了** — Engine A/B、Chunked Prefill、Radix、RECOMPUTE、`KVConnector`、DFly2 & Qwen4 in-file `blk.40` MTP (リカレント状態ロールバック付き)、OpenAI/Anthropic 互換 API。未: FlashAttention タイル、placeholder 先読み、HiCache、MoE の SSD オフロード |
| 5 | 自己改善ループ | **稼働** — `tools/self-improve/self_improve.py` (profile → generate → gate → commit/revert) |
| 追加 | 実モデル対応 | Qwen4-35B-A3B (Unsloth GGUF) が CPU / CUDA (262k + int8 KV + QSA + in-file MTP 最大 282.8 tok/s) で動作、Hy4-flash は Basalt `.basalt` パックで CUDA 262k + int8 MLA KV (53.62 tok/s) + 継続バッチング動作 ([docs/models.md](models.md)、[docs/hy4-flash.md](hy4-flash.md)) |

残作業の優先度順は [AGENTS.md](../AGENTS.md) §11 と [docs/review/REVIEW.md](review/REVIEW.md) §5。

---

## 5. 破綻を防ぐための重要な設計制約

* **クリーンルーム再実装によるライセンス整合:** 既存バックエンドからコードを直接コピーせず、仕様・アルゴリズムを抽出して再実装することで、参照元 (Apache-2.0 / MIT / 他) のライセンスと衝突しない状態を保つ。本リポジトリのコードは **Apache-2.0** ([LICENSE](../LICENSE)) で公開し、派生・再配布時に元のライセンスに従うもの (`models/` の重み、`refs/` のチェックアウト) は同梱しない。運用ルールは [AGENTS.md](../AGENTS.md) §1。
* **数値検証なしの最適化を禁止:** すべてのカーネル最適化・量子化実装・スケジューラ変更は、CPU FP32参照実装に対するLogit誤差テストを通過しない限りマージ不可とする。

---

## 6. 実モデル対応計画（Qwen4-35B-A3B）

実装が最終的に動かす実モデル (real checkpoints) と対応順を次のように定めます。詳細 (各チェックポイントの形式、既知のギャップ、検証基準、ダウンロード方法) は [models.md](models.md) に記載します。

対応は **① 公式 → ② NVFP4 → ③ Unsloth GGUF → ④ 無検閲 (abliterated)** の順で進め、**公式 BF16 を数値参照の基準**、**Unsloth を GGUF の基準**とします。

| # | 種別 | リポジトリ | 配布形式 | 役割 |
| :-: | :-- | :-- | :-- | :-- |
| 1 | 公式 BF16 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Safetensors | 数値参照の基準 |
| 1 | 公式 FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Safetensors (block FP8) | FP8 パスの検証対象 |
| 2 | NVFP4 | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | Safetensors (NVFP4 experts) | 単一 32 GB GPU 向けの中核配布 |
| 2 | DFlash2 ドラフト | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Safetensors | 投機的デコード用の補助モデル |
| 3 | Unsloth GGUF | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | GGUF (`qwen4exp`) | **GGUF の基準** (オラクル比較・量子化検証) |
| 4 | 無検閲 GGUF | [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | GGUF | 派生。ロード・生成の互換性のみ検証 |
| 4 | 無検閲 GGUF | [huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) | GGUF | 同上 |

**進捗 (2026-12-15)**: ③ Unsloth GGUF は完全対応済みで、QSA top-k indexer (262,144 コンテキスト + INT8 プール)・grouped-64 int8 KV・PLE 3D conv・tiled V 順・in-file `blk.40` MTP (DeltaNet/conv ロールバック込み) を実装し、実 Qwen4-35B-A3B が CPU / CUDA (最大 282.8 tok/s @ 262k int8 KV) で動作します (`docs/models.md` §7、`docs/perf.md` §2)。未対応は ① 公式 Safetensors (BF16 / FP8) のローダと ② NVFP4 + 外部 DFlash2 の直接ロード — 第 1 関門は公式 BF16 を GGUF 化して llama.cpp オラクルと一致させ、実重みの数値参照を確定させることです。
