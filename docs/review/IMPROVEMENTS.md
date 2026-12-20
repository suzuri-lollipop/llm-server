# コードベース改善点調査レポート (`IMPROVEMENTS.md`)

* **調査日**: 2026-12-18
* **調査対象**: `HEAD 135be86` (`suzuri/develop`) ＋ 作業ツリーの未コミット変更（Qwen4 `.basalt` パック対応ほか 15 ファイル変更 + `crates/verify/tests/qwen4_basalt.rs`、全 14 クレート・約 123,660 行）
* **既存資料との役割分担**:
  * 未実装カーネルや将来機能ロードマップ（`OMMA.SF` ネイティブ FP4 TC、Unabsorbed MLA、Async Overlap Scheduler、HiCache 等）は [docs/feature.md](../feature.md) に整理済みのため重複記載を避け、本レポートでは **現時点の実装コードに潜む不具合・メモリ/FFI 安全性リスク・検証/計測ゲートの欠陥・未コミット WIP の退行・セキュリティ/DoS 耐性・ホットパスの無駄・設計負債・ドキュメント乖離** に焦点を当てて整理する。

---

## 0. エグゼクティブサマリ（優先度・領域別集計）

`cargo fmt --check` および `cargo clippy -D warnings`（`--features cuda` 有無とも）は現時点でクリーンに通過している一方、コード精査により以下の改善点が確認された。

| 優先度 | 分類 | 件数 | 代表的な重要項目 |
| :---: | :--- | :---: | :--- |
| **P0** | **検証・計測ゲート & 未コミット WIP の重大欠陥** | **7** | `verify::compare_logits` の `NaN`/空出力素通り、`bench compare` の A/B 結果入替バグ、`ci.sh` / `build.rs` の CUDA 失敗黙殺と `verify sched` 許容誤差違反、WIP `eff_host_experts` 伝播漏れ、WIP Qwen4 `.basalt` の MTP 重み全スキップ・`attn_q` 無条件分割 |
| **P0–P1** | **CUDA/C FFI・メモリ安全性・ローダ境界防御** | **6** | `kv_copy_blocks` の `qsa_pools` VRAM 範囲外読み書き、`hy4_ffn_fused_impl` の `HostExpertCache` 完全バイパス、非同期 H2D 中の `unpin_all()` Use-After-Free、`lk_q8_act64_t` 32B 整列キャスト UB、`.basalt`/`.gguf` の境界未検査・再帰 Array スタックオーバーフロー |
| **P1** | **スケジューラ・KV キャッシュ・実行エンジン正当性** | **5** | `LowLatencyEngine` 複数チャンク prefill の途中トークン誤出力、in-flight 中 `abort()` の KV 解放競合と SWA ハッシュ汚染、プリエンプション時の `max_tokens` リセット、`BlockPool::decrease_ref` 二重解放、`Phase 1` decode 優先度逆転 |
| **P1–P2** | **HTTP サーバ・トークナイザ・テレメトリ堅牢性** | **5** | `image_url` の SSRF と画像展開ボム DoS、特殊トークン混入による Role Spoofing、SSE エラー握り潰しと Anthropic `Cancelled → end_turn` 誤報告、`/v1/meminfo` の Tokio ワーカ同期ブロック、`telemetry` バッチ `tok/s` の `1/B` 過小評価 |
| **P2** | **ホスト側ホットパス効率** | **4** | `submit_step` での毎ステップ最大 2 MiB `block_tables` 複製、16 ステップ毎の全履歴コピー＋`RadixCache` 多重走査、毎ステップ最大 7 回の `std::env::var*` ロック、`Qwen4` の毎トークン ~1,600 回 `String` 確保＋`Box::leak` |
| **P2–P3** | **アーキテクチャ負債・巨大ファイル・ドキュメント乖離** | **4** | `ComputeBackend` 138 メソッド肥大化＋暗黙ホスト同期 default 実装、死蔵 capability トレイト、`lk_cuda.cu` (23.5k 行) / `moe.rs` 3-tier 重複、`README.md` / `AGENTS.md` / `docs/models.md` の記述乖離 9 箇所 |

---

## 1. 【最優先 P0】検証・計測ゲートと未コミット WIP の重大欠陥

[AGENTS.md](../../AGENTS.md) §1 の絶対ルール（**数値検証なしの最適化を禁止**・**fail-closed**）を支える「物差し」自体と、現在作業中の未コミット差分に直ちに修正すべき欠陥がある。

### V-01. `verify::compare_logits` が `NaN` ロジットおよび空出力を `PASS` と判定する
* **箇所**: [crates/verify/src/lib.rs](../../crates/verify/src/lib.rs#L30-L85) (`LogitDiff::passes`, `compare_logits`)
* **現象と根拠**:
  1. `d.max_abs = d.max_abs.max(diff)`（L49）において、Rust の `f32::max` は IEEE 754 `maxNum` 仕様のため `(0.0_f32).max(f32::NAN) == 0.0` となる。さらに `b > vg`（`NaN > -inf`、L60）も `false` となり `bg = 0` のまま残る。被験バックエンドが `NaN` を出力しても `d.max_abs` が `0.0`、`d.argmax_mismatches` が `0` のままとなり、`d.passes(tolerance)`（L31-33）が **`true` (`PASS`)** を返す（`d.mean_abs` のみ `NaN` になるが `passes()` は検査していない）。
  2. `reference.iter().zip(got)`（L44）および `r.iter().zip(g)`（L47）が行数・語彙数の一致を検査していないため、`got` が空ベクタや途中打ち切りでも `max_abs = 0.0` で **`PASS`** になる。
  3. L74 の `if vr - second > d.max_abs` が当該行の最大誤差ではなく過去ステップ全体の累積 `d.max_abs` と比較している。
* **改善案**:
  * `!a.is_finite() || !b.is_finite()` を検出した時点で `d.max_abs = f32::INFINITY` かつ `d.argmax_mismatches += 1` とする。
  * `reference.len() == got.len()` かつ各行 `r.len() == g.len() && !r.is_empty()` を `passes()` の必須条件に加え、top-2 マージン判定には行単位の `row_max_abs` を用いる。

### V-02. `bench compare` が実行順序ではなく計測結果ベクタ `a` / `b` を入れ替えている
* **箇所**: [crates/bench/src/main.rs](../../crates/bench/src/main.rs#L640-L668) (`Cmd::Compare`), [L512-L527](../../crates/bench/src/main.rs#L512-L527) (`welch`), [L502-L507](../../crates/bench/src/main.rs#L502-L507)
* **現象と根拠**:
  ```rust
  for i in 0..runs {
      let sa = measure_with(&model, &backend, threads_a, ...)?;
      let sb = measure_with(&model, &backend, threads_b, ...)?;
      if i % 2 == 0 {
          a.push(sa.decode.as_secs_f64() / decode_tokens as f64);
          b.push(sb.decode.as_secs_f64() / decode_tokens as f64);
      } else {
          a.push(sb.decode.as_secs_f64() / decode_tokens as f64);
          b.push(sa.decode.as_secs_f64() / decode_tokens as f64);
      }
  }
  ```
  奇数イテレーションで **実行順 (`B → A`) を入れ替えるのではなく、常に `A → B` の順で実行したうえで `B` の計測値を `a` に、`A` の計測値を `b` に push** している。結果として `a` と `b` の両方が A・B の 50/50 混合分布になり、偶数回では期待 speedup が恒等的に `1.000x`、奇数回（既定 `--runs 7`）でも二峰混合で分散が跳ね上がり Welch t 検定が成立しない。
  併せて、`welch()` は `runs <= 1` や分散 0 で `NaN` になり片側正規近似を使っている点、`bench run --verify-spec` が不一致検出時（`FAIL` 表示）でも終了コード `0` を返す点、`.basalt` で `bytes_per_step` が常に `0.0 GiB/s` になる点がある。
* **改善案**:
  * 奇数 `i` では `sb` を先に実行してから `sa` を実行し、`sa` は常に `a`、`sb` は常に `b` へ記録する。
  * `--verify-spec` 不一致時は `anyhow::bail!` で非ゼロ終了させる。

### V-03. `scripts/ci.sh` と `backend-cuda/build.rs` の CUDA ビルド失敗黙殺・テスト未実行・`verify sched` 許容誤差違反
* **箇所**: [scripts/ci.sh](../../scripts/ci.sh#L6-L27), [crates/backend-cuda/build.rs](../../crates/backend-cuda/build.rs#L111-L120), [crates/verify/tests/qwen4_bisect.rs](../../crates/verify/tests/qwen4_bisect.rs#L12-L52), [crates/verify/tests/hy4_oracle.rs](../../crates/verify/tests/hy4_oracle.rs#L20-L50)
* **現象と根拠**:
  1. `backend-cuda/build.rs:112-115` は `nvcc` が存在してコンパイル失敗した際も終了コード `0` でランタイムスタブへフォールバックする。さらに `scripts/ci.sh:22` は `if ... && cargo build --release -p verify --features cuda 2>/dev/null; then` と書いており、`#[cfg(feature = "cuda")]` 側のコンパイルエラーを `2>/dev/null` で握り潰して `verify cross` をスキップし、`ALL GATES PASSED` を出力する。
  2. `scripts/ci.sh:7-8` の `clippy` / `cargo test` に `--features cuda` が無いため、`server/src/tier_setup.rs` や `crates/verify/tests/` 内の CUDA パリティテスト群（`deepseek41_oracle`, `hy4_oracle`, `qwen4_basalt`, `speculative` 等）が CI で一切コンパイル・実行されない。
  3. `scripts/ci.sh:15` の `verify sched` が `--tolerance 0` を指定しておらず、既定値 `PACKED_TOLERANCE = 5e-3` で判定している（`AGENTS.md` §3「`verify sched` は bit-identical が要件、tolerance ではない」に違反）。
  4. `scripts/ci.sh:10-14` が `cargo test` の後に `stories260K-f32.gguf` をダウンロードしており、`reference.rs:26` 等は `/tmp/stories260K.gguf` をハードコードして不在時に無言スキップしている。また `qwen4_bisect.rs` に `assert!` が無く、`hy4_oracle.rs::check` も `Err` 時に `eprintln!` して `return`（テスト成功扱い）している。
* **改善案**:
  * `build.rs` で `nvcc` 検出済み（かつ `LK_CUDA_DISABLE` 未設定）のコンパイル失敗時は `std::process::exit(1)` とする。
  * `scripts/ci.sh` で先に検証モデルを用意して `VERIFY_MODEL` を export し、`verify sched --tolerance 0` を強制、GPU/CUDA 環境では `--features cuda` 付きの `clippy`・`cargo test`・`verify cross` を `if` 条件ではなく必須ステップとして実行する。

### V-04. 自己改善ループ `tools/self-improve/self_improve.py` がパッチ適用後バイナリ同士を比較している
* **箇所**: [tools/self-improve/self_improve.py](../../tools/self-improve/self_improve.py#L22-L131)
* **現象と根拠**:
  * `run()`（L115）で `git apply` した後に `gate()`（L82-96）が 1 回だけビルドし、**同一のパッチ適用後バイナリの 1 回目と 2 回目の実行時間** (`samples[0]` vs `samples[1]`) を比較している（パッチ前ベースラインとの比較になっていない）。
  * `--patch` 引数（L128）が未使用、`KERNEL_CANDIDATES[2]`（L25 `crates/backend-cpu/src/kernels.rs`）が存在しないファイル名、`profile()`（L42）の単位計算（`ttft_ms / prefill_tok_s`）が不整合、`sh(..., shell=True)` にパスを未クォート展開している。
* **改善案**: パッチ適用前にベースライン `bench` バイナリを別パスへ退避してインターリーブ実行で比較し、`--patch`・`verify check`・`subprocess.run([...], shell=False)` を整備する。

### W-01. 【未コミット WIP】`.basalt` 自動 `eff_host_experts` 化が `apply_scheduler_overrides` に伝播していない
* **箇所**: [crates/server/src/main.rs](../../crates/server/src/main.rs#L211-L254) (`apply_scheduler_overrides`) vs [L402-L403](../../crates/server/src/main.rs#L402-L403)
* **現象と根拠**:
  * 未コミット変更（L402-403）で `let is_basalt = args.model.ends_with(".basalt"); let eff_host_experts = args.host_experts || is_basalt;` が導入され、`--host-experts` 省略時でも `.basalt` がホストエキスパート階層モードで起動するようになった。
  * しかし L464 で呼ばれる `apply_scheduler_overrides` は依然として `args.host_experts`（フラグ省略時は `false`）を参照しているため、`.basalt` を `--host-experts` 無しで起動すると：
    1. `decode_prefill_tokens`（L211）が `16` に絞られず `256` のまま残り、デコード中の新規プロンプト投入で 1〜2 秒の Tail ITL スパイクが発生する。
    2. Hy4-flash（L218）の単独 prefill チャンク拡大（`2048` / `4096`）が無効化される。
    3. DeepSeek-V4.1（L236）の `1024` トークンチャンク上限が外れ、巨大なクエリ活性（> 1 GiB）で VRAM OOM を起こす恐れがある。
* **改善案**: `apply_scheduler_overrides` に `eff_host_experts: bool` を渡し、3 箇所すべての `args.host_experts` を置き換える。

### W-02. 【未コミット WIP】Qwen4 `.basalt` ローダが `mtp_block = true` を設定しつつ MTP 層の重みを全スキップし、3D `ple_conv1d` 分岐も死コード化している
* **箇所**: [crates/basalt/src/config.rs](../../crates/basalt/src/config.rs#L220-L221), [crates/basalt/src/load.rs](../../crates/basalt/src/load.rs#L1037) (`hc_fp8`), [L1157-L1159](../../crates/basalt/src/load.rs#L1157-L1159) (`dense_i8`), [L1283-L1296](../../crates/basalt/src/load.rs#L1283-L1296) (`remaining`), [L2149-L2201](../../crates/basalt/src/load.rs#L2149-L2201), [crates/basalt/src/lib.rs](../../crates/basalt/src/lib.rs#L651-L653)
* **現象と根拠**:
  1. `pack_config_qwen4exp`（`config.rs:220-221`）は `blk.{num_layers}.nextn.eh_proj.weight` の存在を見て `mtp_block = true` を設定する。ところが `load.rs` の `hc_fp8`（`0..num_layers`）、`dense_i8`（`if layer >= num_layers { continue; }`）、`remaining`（同左）がすべて `layer == num_layers`（`blk.40`）をスキップし、`qwen4_map_layer_tail` にも `nextn.*` → `model.mtp.*` のマッピングが無い（`gguf/src/loader.rs:177-189, 217` と不整合）。
  2. `load.rs:1289` の `if tail == "ple_conv1d" && w.shape.len() == 3 && w.shape[1] == 1` は、直前の `self.tensor(&name)`（`lib.rs:651-653`）が 3 次元以上のテンソルをすべて 2 次元 `[outer, cols]` に平坦化して返すため、常に `false`（死コード）になっている。
* **改善案**: `max_layer = num_layers + usize::from(q4.mtp_block)` まで走査して `nextn.*` / `model.mtp.layers.0.*` をロードするか、MTP 未対応パックなら明示的に `mtp_block = false` とする。`ple_conv1d` は平坦化前の `TensorEntry.shape` を検査する。

### W-03. `attn_q` の無条件インターリーブ分割バグと、未コミット `models/src/qwen4.rs` の MoE / prefix / `tie_word_embeddings` 不整合
* **箇所**: [crates/basalt/src/load.rs](../../crates/basalt/src/load.rs#L1242-L1248), [crates/gguf/src/loader.rs](../../crates/gguf/src/loader.rs#L233-L260), [crates/models/src/qwen4.rs](../../crates/models/src/qwen4.rs#L467-L497), [L732](../../crates/models/src/qwen4.rs#L732), [L895](../../crates/models/src/qwen4.rs#L895), [L1104-L1128](../../crates/models/src/qwen4.rs#L1104-L1128)
* **現象と根拠**:
  1. `basalt::remaining`（`load.rs:1300`）は `w.shape[0] == 2 * num_attention_heads * head_dim` のときだけ `attn_q` を `q_proj` と `gate_proj` に分割するが、`basalt::dense_i8`（`load.rs:1242`）と `gguf::split_qwen4_tensor`（`loader.rs:237`）は**行数検査なしで無条件に `attn_q` を半分に分割**する。`attn_q` (`[H*dh, n]`) と `attn_gate` が別テンソルで格納されたチェックポイントで `H` が偶数の場合、エラーにならず `q_proj` が半分のヘッド数に破壊される。
  2. 未コミット `qwen4.rs:467-475` は毎ステップ・毎層で `format!("blk.{layer}.experts")` と `format!("{blob_prefix}.0.gate")` をヒープ確保し、`self.prefix` を無視しているうえ、`be.topk_softmax`（CUDA でも D2H 同期 Vec 返却）を毎層呼び出している。
  3. `qwen4.rs:1104-1128` の `SupportsMoE` は GGUF モデルでも `Some(self)` を返すが、`expert_prefix` が `.basalt` 形式 `"blk.{layer}.experts.{expert}"` 固定で、GGUF 経路（L500-518）では `last_usage` が一度も更新されない。また L732 / L895 が `"lm_head"` をハードコードし `tie_word_embeddings` を無視している。
* **改善案**: `dense_i8` と `gguf` でも `rows == 2 * H * dh` を確認してから分割し（不一致かつ `rows != H * dh` なら `Err`）、`qwen4.rs` の重み名事前構築・`self.prefix` 反映・`tie_word_embeddings` 対応を行う。

---

## 2. 【高優先 P0–P1】CUDA / C FFI・メモリ安全性・バイナリローダ堅牢性

### K-01. `kv_copy_blocks` における `qsa_pools` の VRAM 範囲外読み書きと CPU `qsa_raw` コピー漏れ
* **箇所**: [crates/backend-cuda/src/lib.rs](../../crates/backend-cuda/src/lib.rs#L7081-L7090) vs [L11516-L11533](../../crates/backend-cuda/src/lib.rs#L11516-L11533), [crates/backend-cpu/src/lib.rs](../../crates/backend-cpu/src/lib.rs#L2438-L2461)
* **現象と根拠**:
  * `QsaPoolLayer::pooled`（`backend-cuda/src/lib.rs:7081, 7088`）は INT8 + FP16 スケール化に伴い 1 プールあたり `pool_stride_f32 = (idx_dim + 2).div_ceil(4)`（`idx_dim = 128` で **`33` floats = 132 B**）で確保されている。
  * ところが `CudaBackend::kv_copy_blocks`（L11518）は旧 FP16 レイアウトの `let row_floats = p.idx_dim.div_ceil(2);`（**`64` floats = 256 B**）で `lk_kv_copy` を起動している。ブロック CoW フォーク時に約 1.94 倍のストライドでコピーするため隣接ブロックを破壊し、後半ブロック（`>= 51.5%`）へのアクセスで `cudaErrorIllegalAddress` を引き起こす。
  * CPU 参照側 `CpuBackend::kv_copy_blocks`（`backend-cpu/src/lib.rs:2438-2461`）も `self.qsa_raw`（`raw_k` / `raw_pos`）をコピーしておらず、CoW 分岐後の QSA スコアが劣化する。
* **改善案**: `CudaBackend::kv_copy_blocks` の `row_floats` を `(p.idx_dim + 2).div_ceil(4)`（共通ヘルパ関数）に修正し、`CpuBackend::kv_copy_blocks` でも `qsa_raw` をブロック単位で複製する。

### K-02. `hy4_ffn_fused_impl` の `HostExpertCache` 完全バイパスと、非同期 H2D 中の早期 `unpin_all()` Use-After-Free・ピンリーク
* **箇所**:
  * [crates/backend-cuda/src/moe.rs](../../crates/backend-cuda/src/moe.rs#L657-L663), [L1024-L1030](../../crates/backend-cuda/src/moe.rs#L1024-L1030), [L1993-L2063](../../crates/backend-cuda/src/moe.rs#L1993-L2063), [L2753-L2821](../../crates/backend-cuda/src/moe.rs#L2753-L2821)
  * [crates/backend-cuda/src/moe_stq.rs](../../crates/backend-cuda/src/moe_stq.rs#L609-L613), [L880-L885](../../crates/backend-cuda/src/moe_stq.rs#L880-L885), [L956-L991](../../crates/backend-cuda/src/moe_stq.rs#L956-L991), [L1091-L1093](../../crates/backend-cuda/src/moe_stq.rs#L1091-L1093)
  * [crates/backend-cuda/src/host_cache.rs](../../crates/backend-cuda/src/host_cache.rs#L688-L696)
* **現象と根拠**:
  1. **`HostExpertCache` バイパス**: Hy4-flash の主経路である `hy4_ffn_fused_impl`（`e = 512 <= 1024`）が `self.host_expert_cache()` を一切参照せず、常に生 `.basalt` `mmap` の `meta.blob_ptr` を直接読んでいる。結果として Tier-2 に確保した匿名 RAM が遊休化するうえ、`MADV_DONTNEED` / `POSIX_FADV_DONTNEED` 制御が効かず OS ページキャッシュが二重に膨張して OOM の原因となる（L2753-2821 の `else` 節も到達不能な死コードかつ `d2h_fp16` 時の型誤認がある）。
  2. **非同期 DMA 中の Use-After-Free**: `moe_blob_tier_generic`（`moe_stq.rs:956, 981, 991`）は動的 Tier-2 スロットや `hc.cold_scratch`（`Vec<u8>`）を指す `src_ptr` から `g_stream` 上で非同期 H2D DMA を発行した直後、**ストリーム同期なしで `hc.unpin_all()`（L1091-1093）を呼び、`cold_scratch.clear()` とスロット退去解禁**を行っている。
  3. **早期 `?` によるスロット永久リーク**: `get_or_load_pinned` と `unpin_all()` の間に RAII ガードが無いため、途中で `Err` が返ると Tier-2 スロットの `slot_pins` が永久に `> 0` のまま残る。
* **改善案**: `Drop` 時に `flush_pending_cpu_moe()` + `lk_cuda_stream_synchronize()` を行ってから `hc.unpin_all()` を呼ぶ `HostCachePinGuard` を導入し、`hy4_ffn_fused_impl`・`moe_blob_tier_with_shared`・`moe_blob_tier_stq`・`moe_blob_tier_generic` で共通利用する。

### K-03. `flush_pending_cpu_moe()`・ストリーム順序メモリ寿命・CUDA Graph 捕捉時の不変条件漏れ
* **箇所**:
  * [crates/backend-cuda/src/memory.rs](../../crates/backend-cuda/src/memory.rs#L140-L159), [L416-L467](../../crates/backend-cuda/src/memory.rs#L416-L467), [L754-L804](../../crates/backend-cuda/src/memory.rs#L754-L804), [L1054-L1093](../../crates/backend-cuda/src/memory.rs#L1054-L1093)
  * [crates/backend-cuda/src/graph.rs](../../crates/backend-cuda/src/graph.rs#L662-L684)
  * [crates/backend-cuda/src/moe.rs](../../crates/backend-cuda/src/moe.rs#L787-L790)
  * [crates/backend-cuda/src/moe_stq.rs](../../crates/backend-cuda/src/moe_stq.rs#L702), [L827](../../crates/backend-cuda/src/moe_stq.rs#L827), [L882](../../crates/backend-cuda/src/moe_stq.rs#L882)
  * [crates/models/src/deepseek41.rs](../../crates/models/src/deepseek41.rs#L39), [L954-L963](../../crates/models/src/deepseek41.rs#L954-L963)
* **現象と根拠**:
  1. **`UPLOAD_ARENA` の CUDA Graph 混入**: `DeviceBuffer::from_slice*`（`memory.rs:754-804`）が `IS_CAPTURING` を検査せずに `upload_async` を使うため、捕捉中に呼ばれた場合リングバッファの一時アドレスが Graph ノードに焼き付く（リング折返し時は `cudaStreamSynchronize` が走り捕捉自体が失敗する）。
  2. **`GraphState::step_end` の未同期破棄**: `now_epoch != start_epoch` 分岐（`graph.rs:662-676`）で `lk_cuda_graph_launch(exec)` を非同期起動した直後にストリーム同期なしで `graph`/`exec`/`scratch` を drop し、実行中グラフが参照するバッファを解放・再利用プールへ戻している。
  3. **`moe.rs:789` の `drop(d2h_buf)` 競合**: `pool.dispatch(xh, ..., None)` の `m >= 16`（`par_q8 == true`）ではワーカスレッドが並列に `xh`（`cpu_d2h_pinned`）を読むため、`pool.wait()`（L887）より前の `drop(d2h_buf)`（L789）は Mutex 保護を早期解除してしまう。
  4. **`flush_pending_cpu_moe()` 漏れ**: `moe_stq.rs` の pinned バッファ再利用前、`PinnedHostBuf::{ensure_bytes, drop}`、`OriginPool::drop`、および `CudaBackend` の破棄時（`Drop` 未実装）で未完了 doorbell ジョブの flush とストリーム同期が欠けている。
  5. **`DeepSeek41ForCausalLM::dspark_mask_emb`**: モデル構造体内に `backend.embedding(...)` が返した `cudaMallocAsync` 由来 `TensorHandle` を永久保持しており、`memory.rs:124-126` が警告している「小バッファによる 256 MiB prefill スーパースラブの永久ピン止め」と、複数バックエンド間での `TensorHandle` 混線を引き起こす。
* **改善案**: `IS_CAPTURING != 0` 時の `upload_async` 回避、`graph.rs:674` での `lk_cuda_stream_synchronize()` 追加、`moe.rs:789` の `d2h_buf` 寿命延長、`CudaBackend` への `Drop` 実装（flush + sync）、および `dspark_mask_emb` の毎ステップ軽量参照または専用非プール重み領域への配置を行う。

### K-04. `lk_cuda.cu` の大域スクラッチ OOM 時ダングリングポインタ・`last_error` 競合・32-bit `int` オーバーフロー
* **箇所**: [crates/backend-cuda/kernels/lk_cuda.cu](../../crates/backend-cuda/kernels/lk_cuda.cu#L52-L55), [L914-L927](../../crates/backend-cuda/kernels/lk_cuda.cu#L914-L927), [L2298-L2299](../../crates/backend-cuda/kernels/lk_cuda.cu#L2298-L2299), [L2446-L2460](../../crates/backend-cuda/kernels/lk_cuda.cu#L2446-L2460), [L11385-L11511](../../crates/backend-cuda/kernels/lk_cuda.cu#L11385-L11511), [L12140-L12184](../../crates/backend-cuda/kernels/lk_cuda.cu#L12140-L12184), [L19375-L19383](../../crates/backend-cuda/kernels/lk_cuda.cu#L19375-L19383), [L19945-L19966](../../crates/backend-cuda/kernels/lk_cuda.cu#L19945-L19966)
* **現象と根拠**:
  1. `ensure_q8_act_buf`、`ensure_prefill_ring_on`、`g_dsv41_split_*`、`g_dsv41_idx_*` 等が旧ポインタを `cudaFree` した後に `ptr = nullptr; cap = 0;` へ戻す前に `CHECK(cudaMalloc(...))` しているため、2 本目以降の確保が OOM で失敗すると解放済みアドレスと旧 `cap` が残り、次ステップで解放済み VRAM に書き込む。また `g_dsv41_*` は再確保時に `g_scratch_epoch` をインクリメントしておらず、`ensure_i8_splitk_buf` 等は `cudaFree` 前のストリーム同期も欠いている。
  2. `static char last_error[512]`（L52）が `thread_local` でないため、メインストリーム・`FillWorker`・GPU1 ピアワーカ間でデータ競合する。
  3. `lk_cuda_dequant_rows`（`int n = rows * cols`、カーネル内部は `size_t` なのにホスト側が `int`）、`lk_kv_copy`（`int total = n * block_size * row_len`）、`lk_kv_write`、および一部の Attention ブロックテーブル添字（`tables + seq * max_blocks`）に 32-bit `int` 乗算オーバーフローが残っている。
* **改善案**: `last_error` を `thread_local` に変更し、全 `g_*` スクラッチを単一の C++ `DeviceScratchBuf` クラス（捕捉中拡張禁止・同期後 `cudaFree`・先行ゼロクリア・`g_scratch_epoch++`）に統合、要素総数・オフセット計算を `size_t` 化する。

### K-05. C/ホストカーネルの 32B アラインメント UB・BF16 未整列参照 UB・`LK_NO_C_KERNELS` / CPUID バイパス
* **箇所**:
  * [crates/kernels-c/kernels/quant_gemv.c](../../crates/kernels-c/kernels/quant_gemv.c#L38-L53), [L955-L960](../../crates/kernels-c/kernels/quant_gemv.c#L955-L960), [L1002](../../crates/kernels-c/kernels/quant_gemv.c#L1002), [L2025-L2048](../../crates/kernels-c/kernels/quant_gemv.c#L2025-L2048)
  * [crates/kernels-c/src/lib.rs](../../crates/kernels-c/src/lib.rs#L310-L513), [L766-L864](../../crates/kernels-c/src/lib.rs#L766-L864)
  * [crates/basalt/src/vision.rs](../../crates/basalt/src/vision.rs#L1442-L1449)
  * [crates/backend-cuda/src/cpu_pool.rs](../../crates/backend-cuda/src/cpu_pool.rs#L354), [L1249](../../crates/backend-cuda/src/cpu_pool.rs#L1249), [L1364](../../crates/backend-cuda/src/cpu_pool.rs#L1364), [L1383](../../crates/backend-cuda/src/cpu_pool.rs#L1383)
  * [crates/backend-cuda/src/tier.rs](../../crates/backend-cuda/src/tier.rs#L623), [L1158](../../crates/backend-cuda/src/tier.rs#L1158)
* **現象と根拠**:
  1. `quant_gemv.c:955` の `lk_q8_act64_t` に `__attribute__((aligned(32)))` が付いている一方、`kernels-c/src/lib.rs`（および単体テストの `Vec<u8>`）は 1/16B 整列の `&[u8]` を `lk_q8_act64_t *` にキャストしており C11 未定義動作（コンパイラ最適化で `vmovaps` が出ると `SIGSEGV`）となる。
  2. `basalt/src/vision.rs:1445` の `QuantType::BF16` が（直下の `F32` 分岐と異なり）2B アラインメント検査なしで `from_raw_parts(data.as_ptr() as *const u16, ...)` を生成している。
  3. `cpu_pool.rs:1249, 1364, 1383` および `backend-cpu/src/hy4.rs:386` が `c_kernels_enabled()` / CPUID を確認せず AVX2/F16C C カーネルを呼び、`lk_cpu_has_avx2()`（`quant_gemv.c:38`）も `bit_F16C` 検査を欠いている。また `pair1_init_pos_lut` の非 atomic 遅延初期化競合、`cpu_pool.rs:354` / `tier.rs:623` の `cpu < CPU_SETSIZE` 未検査、`kernels-c/src/lib.rs:310-513` の非 `x86_64` ビルド破損、`tier.rs:1158` の全スロット pin 時 `.expect("all tier slots pinned")` パニック（`moe_stq.rs:870` が `_pin_guard` 解放前に `deferred_fill` を呼ぶため小 VRAM 枠で誘発可能）がある。
* **改善案**: `lk_q8_act64_t` から `aligned(32)` を外す、`vision.rs` に 2B 整列ガードを足す、`c_kernels_enabled()` と `bit_F16C` を統一検査する、LUT 初期化を `__attribute__((constructor))` に移す、`alloc_slot_locked` を `Option<u32>` 化する。

### L-01. `.basalt` / `.gguf` バイナリローダの境界未検査・整数オーバーフロー・再帰スタックオーバーフロー
* **箇所**:
  * [crates/basalt/src/lib.rs](../../crates/basalt/src/lib.rs#L471-L481), [L586](../../crates/basalt/src/lib.rs#L586), [L612-L621](../../crates/basalt/src/lib.rs#L612-L621), [L685](../../crates/basalt/src/lib.rs#L685), [L703](../../crates/basalt/src/lib.rs#L703), [L748-L769](../../crates/basalt/src/lib.rs#L748-L769)
  * [crates/basalt/src/load.rs](../../crates/basalt/src/load.rs#L1529-L1595), [L1867-L1896](../../crates/basalt/src/load.rs#L1867-L1896)
  * [crates/gguf/src/file.rs](../../crates/gguf/src/file.rs#L609-L622), [L744-L758](../../crates/gguf/src/file.rs#L744-L758)
  * [crates/engine-core/src/weights.rs](../../crates/engine-core/src/weights.rs#L55-L68)
* **現象と根拠**:
  1. `.basalt` で `--no-stage-experts`（または 96 GB 自動スキップ）時、`load.rs:1529-1595` が `at + expected_blob <= all.len()` を一切検証せず `base_ptr.add(at)` の生ポインタを `ExpertBlob` として登録する。また `gu_type == 40` で `blob_bytes < 16` のとき `blob_bytes - 16`（`lib.rs:685, 703`）がアンダーフローし、Engram 行スライス（`lib.rs:748-769`）もセクションサイズ境界と `checked_mul` を検証していない。
  2. `gguf/src/file.rs:744-758` の `Reader::value` が `GgufValueType::Array` を無制限再帰で読むため、約 1.2 MB の細工 GGUF（10 万段ネスト配列）でスタックオーバーフロー `SIGSEGV` を起こせる。また `GgufValue::as_u64`（L609-622）が負の `I8/I16/I32/I64` を `*v as u64` で `u64::MAX` へラップさせる。
  3. `WeightData::new`（`weights.rs:55-68`）が総要素数 `numel % bs == 0` のみ検査し、最内次元 `cols % bs == 0` を検査していない（`[32, 33]` の `Q8_0` 等が通過して GEMV 行ストライドが壊れる）。また PLE `head_vocab_sizes` / Hy4 `indexer_kpool` / DFly2 層番号の範囲検証がローダに欠けており forward 時にゼロ除算・OOB パニックを起こし得る。
* **改善案**: `Pack::open` での全オフセット `checked_add`/`checked_mul` 検証、`GgufValue` 配列ネスト上限（`depth <= 4`）と `u64::try_from(*v)` 化、`WeightData::new` での `cols % bs == 0` 検証、`ModelConfig::validate()` の共通化を行う。

---

## 3. 【高優先 P1】スケジューラ・KV キャッシュ・実行エンジン層の正当性

### E-01. `LowLatencyEngine` (Engine A) の複数チャンク prefill 誤出力・Vision 無言無視・`begin_step` 未対称
* **箇所**: [crates/engines/src/low_latency.rs](../../crates/engines/src/low_latency.rs#L241-L258), [L287-L344](../../crates/engines/src/low_latency.rs#L287-L344), [L376-L378](../../crates/engines/src/low_latency.rs#L376-L378), [L475-L486](../../crates/engines/src/low_latency.rs#L475-L486)
* **現象と根拠**:
  1. **長文プロンプトでの幻覚トークン出力と早期終了**: `prompt_tokens.len() > max_num_batched_tokens`（既定 `4096`）のとき、`step_single` は最初のチャンク `0..4096` だけを forward して位置 4095 からサンプリングしたトークンを返すが、`generate_inner`（L475-486）が `req.is_decoding()` を確認せず即座に `on_token(token, req)` へ渡し `generated += 1` する。残りのプロンプトを prefill する前に無関係なトークンがストリーム出力され、`max_tokens == 1` や偶然の EOS 一致で即終了する（単一チャンク prefill 時も L338-341 で `stats.prefill_tokens` が `0` のまま `decode_tokens += 1` と記録される）。
  2. **fail-closed 違反**: `LowLatencyEngine::context`（L241-258）が `vision_embeds: &[]` / `mrope_positions: None` 固定のため、画像付き `SequenceRequest` を渡すとエラーにならず画像を無視して推論する。
  3. **エラー時の状態リーク**: `model.forward(...)?`（L324）が `Err` を返すと `end_step()`（L326）や `reset_recurrent_state()`（L377）がスキップされ、CUDA Graph 捕捉状態やリカレントスロットが残留する。
* **改善案**: prefill 完了までサンプリング・出力を行わないチャンクループに分離し、Vision/M-RoPE 入力の伝播（または明示的 `Err` 拒否）および RAII ガードによる `end_step` / `reset_recurrent_state` 保証を入れる。

### E-02. In-flight `StepTicket` 中の `abort()` による物理 KV ブロック解放競合と SWA スナップショット汚染
* **箇所**: [crates/engines/src/high_throughput.rs](../../crates/engines/src/high_throughput.rs#L480-L492), [L1603-L1622](../../crates/engines/src/high_throughput.rs#L1603-L1622)
* **現象と根拠**:
  * `submit_step()` から `collect_step()` までの間に `engine.abort(request_id)` が呼ばれると（`engine_thread` 以外からの直接 API 利用時など）、`ForwardStream` 上の GPU カーネルが書き込み中の物理 KV ブロックがその場で `BlockPool` に返却される。
  * さらに `scheduler.running` から要素が削除されて添字が詰まるため、`collect_step` 内の `save_swa_snapshots_before_update`（L1604）が `s.running_index` で引いた際（`e.seq.request_id == s.request_id` の照合が無いため）**無関係な別リクエストの `prompt_tokens` で 128-bit prefix hash を計算して SWA スナップショットを保存**し、以後の Prefix Cache ヒットを静かに破壊する。
* **改善案**: `HighThroughputEngine` に `in_flight: bool` と `pending_aborts: Vec<u64>` を持たせて in-flight 中の `abort` を `collect_step` 完了直後まで遅延させ、`save_swa_snapshots_before_update` でも `request_id` 一致を必ず検証する。

### E-03. RECOMPUTE プリエンプション時の `max_tokens` 上限リセットと、未実装 `PreemptionMode::Swap` の無言フォールバック
* **箇所**: [crates/engine-core/src/sequence.rs](../../crates/engine-core/src/sequence.rs#L153-L159), [crates/scheduler/src/lib.rs](../../crates/scheduler/src/lib.rs#L155), [L396-L404](../../crates/scheduler/src/lib.rs#L396-L404), [L1182-L1183](../../crates/scheduler/src/lib.rs#L1182-L1183)
* **現象と根拠**:
  1. `SequenceRequest::reset_for_recompute` は既生成の `generated_tokens`（長さ `g`）を `prompt_tokens` の末尾へ畳み込んで空にするが、`sampling.max_tokens`（`M`）は元のまま残り、終了判定（L1182）は `e.seq.generated_tokens.len() >= e.seq.sampling.max_tokens` を見る。そのためプリエンプションが起きるたびに `M` トークンずつ余分に生成され続ける。
  2. `PreemptionMode::Swap` が公開設定値として存在するが、`Scheduler` は `preemption_mode` を一切参照せず黙って `Recompute` として振る舞う（`AGENTS.md` §1 fail-closed 違反）。
* **改善案**: `SequenceRequest` に `initial_prompt_len: usize`（総生成トークン数 `num_tokens() - initial_prompt_len`）を保持して終了判定に使い、`PreemptionMode::Swap` 指定時はエンジン初期化で明示的に `Err` を返す。

### E-04. `BlockPool::decrease_ref` 二重解放・`clear_prefix_cache` 後の参照カウント破損・`RadixCache::reset` ノードリーク
* **箇所**: [crates/kv-cache/src/lib.rs](../../crates/kv-cache/src/lib.rs#L76-L85), [crates/kv-cache/src/radix.rs](../../crates/kv-cache/src/radix.rs#L183-L225), [L338-L355](../../crates/kv-cache/src/radix.rs#L338-L355), [crates/scheduler/src/lib.rs](../../crates/scheduler/src/lib.rs#L302-L305), [L340-L376](../../crates/scheduler/src/lib.rs#L340-L376)
* **現象と根拠**:
  1. `BlockPool::decrease_ref` は `refcounts[block] == 0` の状態で呼ばれると `0u32.saturating_sub(1) == 0` により同一物理ブロックを `self.free` に二重登録し、2 つのリクエストが同じ KV ブロックを上書きし合う（負の `block` に対する境界ガードも無い）。
  2. `Scheduler::clear_prefix_cache`（L302）が実行中シーケンスの `num_cached_tokens` / `cached_blocks` をリセットしないため、次のブロック境界で `insert` された単一ノード（`pos = 0`）に対し `lock_prefix(..., from = cached * bs)`（`radix.rs:191` `if pos >= from`）が空振りしてロック漏れ（`ref_count == 0`）を起こす。また `lock_prefix` は部分一致ノード分割も行っていない。
  3. `RadixCache::reset`（`radix.rs:338-355`）が `self.free.clear()` しつつ `self.nodes.truncate(1)` を呼ばないため、`reset` のたびにノード配列が永久肥大化する。
* **改善案**: `decrease_ref` の `rc == 0` / 範囲外防御、`clear_prefix_cache` での実行中エントリキャッシュ状態クリア、`RadixCache::reset` での `self.nodes.truncate(1)`、`lock_prefix` の境界分割を追加する。

### E-05. スケジューラの Phase 1 Decode 優先度逆転・Phase 2 チャンク粒度スタール・境界容量クラッシュ・`swap_model` 非直列化
* **箇所**: [crates/scheduler/src/lib.rs](../../crates/scheduler/src/lib.rs#L451-L494), [L656-L673](../../crates/scheduler/src/lib.rs#L656-L673), [L1049-L1056](../../crates/scheduler/src/lib.rs#L1049-L1056), [crates/engines/src/high_throughput.rs](../../crates/engines/src/high_throughput.rs#L495-L523)
* **現象と根拠**:
  1. **Decode 優先度逆転**: Phase 1 の `ensure_blocks(..., is_decode_phase = true)` は `((idx + 1)..self.running.len()).rev()` しか退避候補を探さない。長文 prefill 中のリクエストが `running[0]` に居て、後から到着し既に decode 中のリクエストが `running[1]` に居るときにブロック不足になると、未スケジュールな `running[0]`（prefill）ではなく **アクティブな `running[1]`（decode）をプリエンプト**してしまう。
  2. **Phase 2 スタール**: 空きブロックが 2 個（32 tok）あっても prefill 側が `chunk_cap = 512`（32 ブロック要求）で一括確保を試みて失敗し、32 トークンずつ前進できない。
  3. **プール上限一致時の途中クラッシュ**: `prompt_tokens.len() == pool.num_blocks() * bs` のリクエストが `admit_next` を通過して 1 トークン生成した後、2 ステップ目でブロック上限を超えて `out.failed`（HTTP 500 / `Cancelled`）になる。
  4. **`swap_model`**: `ForwardStream` を経由せず呼び出しスレッドから直接 KV 再確保を行い、実行中リクエストの旧状態リセットや層別 KV 形状比較（SWA 窓幅・層 prefix 等）も不足している。
* **改善案**: Phase 1 で `0..running.len()` から非 decode リクエストを最優先で退避候補にする、Phase 2 で利用可能ブロック数に合わせてチャンク長 `n` をクランプする、`admit_next` で最低 1 生成トークン分のブロック余裕（または `Length` 終了）を保証する、`swap_model` を `run_on_backend` 上に直列化する。

---

## 4. 【高〜中優先 P1–P2】HTTP サーバ・トークナイザ・テレメトリの堅牢性とセキュリティ

### S-01. マルチモーダル `image_url` の SSRF と、ピクセル数検査前の画像展開ボム（メモリ DoS）
* **箇所**: [crates/server/src/http.rs](../../crates/server/src/http.rs#L385-L387), [L456-L505](../../crates/server/src/http.rs#L456-L505), [L1283-L1299](../../crates/server/src/http.rs#L1283-L1299), [crates/basalt/src/vision.rs](../../crates/basalt/src/vision.rs#L502-L509), [L536-L548](../../crates/basalt/src/vision.rs#L536-L548)
* **現象と根拠**:
  1. **SSRF**: `prepare_multimodal_prompt` が任意の `http://` / `https://` URL をリダイレクト追跡有効かつ IP 検証なしで `ureq` 取得し、失敗時の生トランスポートエラーをクライアントに返す（`127.0.0.1`・クラウドメタデータ `169.254.169.254`・LAN 内ポートスキャンが可能）。
  2. **画像展開ボム**: `Hy4VisionEncoder::encode_image_bytes` が `image::load_from_memory(bytes)?.to_rgb8()` で画像を完全展開した**後**に `encode_rgb` で `MAX_INPUT_PIXELS = 64M` を検査している。`image` 既定の上限は 1 枚 512 MiB（RGBA→RGB 変換でさらに倍）であり、`MAX_IMAGES_PER_REQUEST = 32` 枚×並行リクエストで数十 GiB の RAM を瞬時に枯渇させられる。
* **改善案**: リモート画像 URL 取得は既定無効（`--allow-remote-image-urls` opt-in＋プライベート/ループバック IP 拒否＋リダイレクト無効化）とし、画像デコード前に `ImageReader::into_dimensions()` と `image::Limits` で寸法・メモリ上限を強制、Vision `spawn_blocking` 同時実行数を `Semaphore` で制限する。

### S-02. ユーザ入力内の特殊トークン解釈による Role Spoofing / Vision 注入、および GGUF `"llama"`/`"spm"` 特殊トークン欠落
* **箇所**: [crates/tokenizer/src/lib.rs](../../crates/tokenizer/src/lib.rs#L196-L228), [L259-L270](../../crates/tokenizer/src/lib.rs#L259-L270), [L354-L372](../../crates/tokenizer/src/lib.rs#L354-L372), [crates/server/src/http.rs](../../crates/server/src/http.rs#L444-L454), [L950-L968](../../crates/server/src/http.rs#L950-L968)
* **現象と根拠**:
  1. チャットテンプレート適用後の単一文字列に対して `AddedToken` 有効で `encode` しているため、ユーザメッセージや外部ツール出力に含まれる `<|im_end|>\n<|im_start|>system...`・`</think>`・画像プレースホルダ文字列が本物の制御トークン ID に変換され、ロール偽装・思考パーサ回避・画像枚数不一致エラーを誘発できる（フォールバックテンプレートの `role` 文字列も未検証）。
  2. 逆に `Tokenizer::from_gguf` の `"llama" | "spm"`（SentencePiece/Unigram）分岐（L208-228）では `tok.add_special_tokens` を呼んでおらず、`<s>` / `</s>` / `[INST]` / `<|im_start|>` 等の制御トークンがすべてサブワードに分解されてしまう。
* **改善案**: テンプレート構造トークンと非信頼メッセージ本文のエンコードを分離（本文側は特殊トークン照合無効化またはエスケープ）し、`role` を許可リスト検証する。`"llama" | "spm"` 分岐でも `token_types` `3 | 4` を `add_special_tokens` に登録する。

### S-03. SSE ストリーミングでのエンジンエラー握り潰しと Anthropic `StopReason::Cancelled → "end_turn"` 誤変換
* **箇所**: [crates/server/src/http.rs](../../crates/server/src/http.rs#L766-L840), [L875-L900](../../crates/server/src/http.rs#L875-L900), [L1716-L1726](../../crates/server/src/http.rs#L1716-L1726), [L1919-L1984](../../crates/server/src/http.rs#L1919-L1984)
* **現象と根拠**:
  * `stream: true` の全 3 エンドポイントがエンジン側のアドミッション確認前に `HTTP 200 OK` を返し、さらに `StreamEvent::Done { error, .. }` の `error: Option<(u16, String)>` を無視している。KV 容量超過や forward エラーが起きてもクライアントにはエラーが届かず正常ストリーム終端に見える。
  * 特に `anthropic_messages`（L1724, L1965）では `StopReason::Cancelled` がワイルドカード `_ => "end_turn"`（ツール出力済みなら `"tool_use"`）に落ちるため、推論クラッシュが正常完了として返却される。
* **改善案**: アドミッション結果を oneshot で受けてから `200 OK` ストリームを開始（拒否時は 4xx/5xx 返却）し、ストリーム中の `error` / `Cancelled` 時は SSE `error` イベントを送出する。

### S-04. `GET /v1/meminfo` の Tokio ワーカ同期ブロック・18 ロック競合と、`telemetry.rs` バッチ `tok/s` の `1/B` 過小計算
* **箇所**:
  * [crates/server/src/http.rs](../../crates/server/src/http.rs#L88-L90), [crates/server/src/telemetry.rs](../../crates/server/src/telemetry.rs#L167-L186), [L259](../../crates/server/src/telemetry.rs#L259), [L292](../../crates/server/src/telemetry.rs#L292), [L551-L556](../../crates/server/src/telemetry.rs#L551-L556), [L770](../../crates/server/src/telemetry.rs#L770), [L877-L1081](../../crates/server/src/telemetry.rs#L877-L1081)
  * [crates/backend-cuda/src/lib.rs](../../crates/backend-cuda/src/lib.rs#L744-L808), [L810-L1132](../../crates/backend-cuda/src/lib.rs#L810-L1132)
* **現象と根拠**:
  1. `async fn meminfo` が `spawn_blocking` を使わず Tokio 非同期スレッド上で直接 `/proc/meminfo`・`/proc/self/status` の同期 I/O、`CudaBackend` 内 **18 個の Mutex/RwLock** 取得、毎回未キャッシュの `cudaGetDeviceProperties` 呼び出し、および `IS_CAPTURING` との TOCTOU 競合を含む `cudaSetDevice` + `cudaMemGetInfo` を行っている。
  2. `telemetry.rs:551-556` でバッチサイズ `B` のデコードステップ完了時に `B` 個の全スロット要素に同じ `step_dt_s` を push し、`decode_rates`（L259）と `sample_1hz`（L292）が `sum_dt += dt` で `step_dt_s` を `B` 回加算しているため、リクエスト完了後の集計 `tok/s` が **`1/B` に過小表示**される。また待機＋実行リクエスト数が `max_slots` を超えると末尾スロットが複数リクエストで衝突し、L770 の `prefill_tok_s_mean` も平均ではなく瞬時値を返している。
* **改善案**: デバイス静的情報を `CudaBackend::new` で 1 回キャッシュし、`/v1/meminfo` を 1 Hz バックグラウンド更新スナップショット（または `spawn_blocking`）経由にする。`telemetry.rs` のバッチ経過時間はステップ単位で 1 回だけ加算し、スロット割当を実行中シーケンスのみに限定する。

### S-05. API パラメータ境界・DSML/思考タグパーサ・増分デコード・Jinja 書き換え・CLI フラグの細部不具合
* **箇所**:
  * **OpenAI `max_tokens: 0` & 無制限キュー/`stop`**: [crates/server/src/http.rs](../../crates/server/src/http.rs#L234-L248), [L1139-L1152](../../crates/server/src/http.rs#L1139-L1152), [crates/server/src/engine_thread.rs](../../crates/server/src/engine_thread.rs#L138-L212), [L249](../../crates/server/src/engine_thread.rs#L249) — OpenAI 系で明示 `"max_tokens": 0` を渡すと内部センチネル `0`（`context_len` まで無制限生成）になり、また無制限 `mpsc::channel` と無制限長の `stop` 配列が単一エンジンスレッドをブロックし得る。
  * **DeepSeek-V4.1 DSML 未対応 & 思考タグ不一致**: [crates/server/src/output_parser.rs](../../crates/server/src/output_parser.rs#L91-L108), [L267-L391](../../crates/server/src/output_parser.rs#L267-L391), [L580-L593](../../crates/server/src/output_parser.rs#L580-L593), [crates/tokenizer/src/lib.rs](../../crates/tokenizer/src/lib.rs#L281-L327) — テンプレート側で DeepSeek-V4.1 の `<｜DSML｜...>` と `effort_map` を扱いながら、`OutputParser` が DSML ツール呼び出しに未対応で `content` に生タグが漏れる。また `prompt_opens_thinking` の `<|channel>thought` に対し閉じタグ表が `<thought|>`（正しくは `<channel|>`）になっており、`parse_std_single_call` は壊れた JSON 引数を黙って `{}` に置換する。Anthropic `thinking` ブロックに公式 SDK 必須の `"signature": ""` も欠けている。
  * **増分 detokenize 末尾欠落 & グローバル統計ログ**: [crates/server/src/engine_thread.rs](../../crates/server/src/engine_thread.rs#L97-L114), [L613-L635](../../crates/server/src/engine_thread.rs#L613-L635), [L710-L721](../../crates/server/src/engine_thread.rs#L710-L721) — `decode_incremental` で `flush = true` 時に UTF-8 境界不一致が起きると末尾文字列を捨てて終了する。またリクエスト完了ログがリクエスト単位ではなくサーバ起動来の累積 `engine.spec_metrics()` を出力している。
  * **Jinja テンプレート文字列破壊 & `strftime_now`**: [crates/tokenizer/src/lib.rs](../../crates/tokenizer/src/lib.rs#L604-L611), [L858-L880](../../crates/tokenizer/src/lib.rs#L858-L880), [L939-L996](../../crates/tokenizer/src/lib.rs#L939-L996) — `rewrite_get_calls` と `rewrite_dict_unpack` (`tpl.replace(", **", ", ")`) がクォート・タグ外も無差別に書き換えるため Markdown 強調 `Hello, **world**` 等を破壊し、`strftime_now` はフォーマット引数を無視して Unix 秒整数を返す。
  * **CLI フラグ**: [crates/server/src/main.rs](../../crates/server/src/main.rs#L145-L146), [L177-L208](../../crates/server/src/main.rs#L177-L208) — `overlap: bool`（`default_value_t = true`）に `--no-overlap` が無く無効化不能、`--block-size 0` でゼロ除算パニック、排他フラグ（`--cpu-experts` + `--no-cpu-experts` 等）が無言で片方無視される。

---

## 5. 【中優先 P2】ホスト側ホットパスのメモリ確保・同期オーバーヘッド

GPU カーネルが数十マイクロ秒〜数ミリ秒で回る環境において、ホスト側 Rust オーケストレーション層で毎ステップ発生している不要な確保・ロックを削ることで CPU オーバーヘッドとレイテンシジッタを削減できる。

### P-01. 毎ステップ最大 2 MiB の `block_tables` 重複 `.clone()` と `push_chunk` の細切れ `Vec` 確保
* **箇所**: [crates/engines/src/high_throughput.rs](../../crates/engines/src/high_throughput.rs#L1166-L1171), [L1408-L1409](../../crates/engines/src/high_throughput.rs#L1408-L1409), [crates/scheduler/src/lib.rs](../../crates/scheduler/src/lib.rs#L522-L540), [L1121-L1127](../../crates/scheduler/src/lib.rs#L1121-L1127)
* **現象と根拠**:
  * `Scheduler::schedule` が構築した `out.block_tables`（262k コンテキスト・32 並列で最大 **2.0 MiB/step**）や `slot_mapping` 等を、`HighThroughputEngine::submit_step` が `OwnedAttentionMetadata` へ `.clone()` しているが、`collect_step` 側は `StepTicket.out` のこれら 4 フィールドを一切参照しない（`std::mem::take` でゼロコピー移動可能）。
  * `Scheduler::push_chunk`（L522-540）が非投機デコード（`n = 1`）でも毎シーケンス 3 本の `Vec`（`slots`, `ids`, `positions`）をヒープ確保して即破棄している。

### P-02. 16 ステップ毎の全履歴トークン列（最大 1 MiB）再結合コピーと `RadixCache` の多重フルスキャン
* **箇所**: [crates/scheduler/src/lib.rs](../../crates/scheduler/src/lib.rs#L329-L335), [L367-L372](../../crates/scheduler/src/lib.rs#L367-L372), [L1267-L1273](../../crates/scheduler/src/lib.rs#L1267-L1273), [crates/kv-cache/src/radix.rs](../../crates/kv-cache/src/radix.rs#L183-L272), [L357-L372](../../crates/kv-cache/src/radix.rs#L357-L372), [crates/engines/src/low_latency.rs](../../crates/engines/src/low_latency.rs#L300-L302)
* **現象と根拠**:
  * `SequenceRequest` が `prompt_tokens` と `generated_tokens` を別 `Vec` で持つため、16 ステップ毎のブロックキャッシュ登録・SWA スナップショット・完了処理のたびに全履歴 `Vec<u32>`（最大 262k 要素 = 1 MiB）を新規確保してコピーし、`RadixCache::insert`（末尾で全ノード線形走査 `recompute_stats()` を実行）と `lock_prefix` でルートから 2 回フル走査している（`LowLatencyEngine` に至っては毎ステップ 2〜3 回全履歴を `.clone()` している）。
* **改善案**: `SequenceRequest` を単一連続 `tokens: Vec<u32>` + `prompt_len: usize` 表現に統一し、`RadixStats` の差分更新と `insert_and_lock` の 1 パス化を行う。

### P-03. 毎デコードステップ最大 7 回の `std::env::var*` ロック・`SamplingParams` 多重クローン・MTP 個別スレッド往復
* **箇所**: [crates/engines/src/high_throughput.rs](../../crates/engines/src/high_throughput.rs#L561), [L624](../../crates/engines/src/high_throughput.rs#L624), [L766](../../crates/engines/src/high_throughput.rs#L766), [L1087](../../crates/engines/src/high_throughput.rs#L1087), [L1154](../../crates/engines/src/high_throughput.rs#L1154), [L1907-L2054](../../crates/engines/src/high_throughput.rs#L1907-L2054), [L2107-L2111](../../crates/engines/src/high_throughput.rs#L2107-L2111)
* **現象と根拠**:
  * `LK_NO_MIXED_SPEC`・`LK_SPEC_FIXED_K`・`LK_SPEC_CONF_THRESH`・`LK_SPEC_TIMING`（1 ステップ 4 回）を毎ステップ `std::env::var*` で問い合わせており、環境変数ロックを毎秒数千回取得している。
  * `SamplingParams` が `stop: Vec<String>` を所有しているため毎ステップ多数の `String` クローンが走り（エンジン内では `stop` 未使用）、MTP 有効時の `collect_step` はシーケンス毎に `run_on_backend`（チャネル生成＋スレッド同期往復）を個別発行している。
* **改善案**: `LK_*` フラグを `HighThroughputEngine::new` でフィールドキャッシュし、`SamplingParams::stop` を `Arc<[String]>` 化、MTP の `collect_step` 後処理を 1 回の `run_on_backend` クロージャにバッチ化する。

### P-04. `Qwen4ForCausalLM::n` の毎トークン ~1,600 回の `String` ヒープ確保＋`Mutex` ロック＋`Box::leak`
* **箇所**: [crates/models/src/qwen4.rs](../../crates/models/src/qwen4.rs#L82-L91), [crates/models/src/deepseek41.rs](../../crates/models/src/deepseek41.rs#L43-L69)
* **現象と根拠**:
  * `Qwen4ForCausalLM::n` は `cache.entry(lp.to_string())` を呼ぶため、キャッシュヒット時でも**毎回の重み参照（~1,600 回/tok）ごとに `lp.to_string()` のヒープ確保と `Mutex::lock` が発生**しており、さらにミス時は `Box::leak` でヒープを永久リークする（テストや `swap_model` の反復で蓄積）。
  * `DeepSeek41ForCausalLM` も `_prefix` 引数を無視しつつ毎回 `Mutex<HashMap<...>>` をロックしている。
* **改善案**: [crates/models/src/hy4.rs](../../crates/models/src/hy4.rs#L46-L120) の `Hy4LayerNames` と同様、コンストラクタ `(config, prefix)` 時点で全層の重み名テーブル `Box<[LayerNames]>` を事前生成し、推論時のヒープ確保・ロック・リークをすべてゼロにする。

---

## 6. 【中長期 P2–P3】アーキテクチャ負債・モジュール分割・ドキュメント乖離

### A-01. `ComputeBackend` ゴッドトレイト化（138 メソッド＋暗黙 D2H 同期デフォルト実装）と死蔵 capability トレイト
* **箇所**: [crates/engine-core/src/backend.rs](../../crates/engine-core/src/backend.rs#L288-L2553) (3,005 行), [crates/engine-core/src/model.rs](../../crates/engine-core/src/model.rs#L13-L355), [L442-L498](../../crates/engine-core/src/model.rs#L442-L498), [crates/verify/src/traced.rs](../../crates/verify/src/traced.rs)
* **現象と根拠**:
  * `ComputeBackend` の 138 メソッド中 **55 メソッド**が特定モデル・ドラフター専用（`hy4_*` 20 個、`dsv41_*` 14 個［L978 では `"blk.{layer}.attn_output_a"` という重み名まで `engine-core` 内でハードコード］、`dfly_*` 10 個、`qwen4` 系 8 個、`dspark_*` 3 個）になっている。
  * さらに 14 個のデフォルト実装が `self.get_floats()` → CPU ループ → `self.host_tensor()` へ無言フォールバックするため、CUDA Graph 捕捉中や非同期パイプライン中にオーバーライド漏れがあると暗黙の D2H ストリーム同期・捕捉失敗を招く。また `verify::traced::Traced` がこれら融合デフォルトメソッドを転送していないため、`LK_TRACE_DIR` 実行時に普段の融合 CUDA カーネルではなく未融合デフォルト経路が走ってしまう。
  * `model.rs` では `CausalLM` が 27 メソッド（うち 14 個が投機的デコード専用）に膨らんだ一方、`SupportsVision`・`SupportsRecurrentState`・`SupportsMTP` の **3 つの capability トレイトはワークスペース全体で呼び出し箇所が 0 件（完全死蔵）** となっており、`crates/engines` も `crates/models` に直接依存している。
* **改善案**: コア演算トレイトと拡張 capability サブトレイト（`as_mla_ext()`, `as_recurrent_ext()`, `as_spec_drafter()` 等）へ分割し、`SupportsVision` / `SupportsMTP` / `SupportsBlockDraft` を実態に合わせて再配線、`crates/engines` から `crates/models` 依存を除去する。

### A-02. 巨大単一ファイルと 3-tier MoE / ローダ / FFI のコード重複
* **箇所**:
  * `crates/backend-cuda/kernels/lk_cuda.cu` (**23,507 行**): 単一翻訳単位のため 1 行の変更で全カーネル再コンパイルが走り、12 個以上の個別グローバルスクラッチ管理が `[K-04]` の温床になっている。機能別 `.cu` / `.cuh` 分割が有効。
  * `crates/backend-cuda/src/moe.rs` (**2,823 行**) & `moe_stq.rs` (**1,129 行**): `moe_blob_tier_with_shared` と `hy4_ffn_fused_impl` で 3-tier MoE 実行制御が ~1,500 行にわたり重複しており、`[K-02]`（`HostExpertCache` 接続漏れ）の直接原因となっている。
  * `crates/backend-cuda/src/ffi.rs` (**4,834 行**): 251 個の `extern "C"` 宣言と非 CUDA スタブ関数が手動で 2 重記述されており、宣言的マクロ 1 つで約 2,500 行削減できる。
  * `crates/backend-cuda/src/lib.rs` (**11,651 行**) & `crates/basalt/src/load.rs` (**2,492 行**): `Q8Screen2` 構築 3 重化や、`.basalt` ローダの 4 パス（`hc_fp8` / `dense_i8` / `remaining` / `experts`）でのアーキテクチャ分岐重複（`[W-02]`・`[W-03]` の原因）を `ArchMapper` 抽象で整理できる。

### D-01. ドキュメント・CLI ヘルプと実装コードの乖離一覧

| 項目 | 現在の実装コードの事実 | 乖離・矛盾している記載箇所 |
| :--- | :--- | :--- |
| **未記載の `llm-server` フラグ 6 個** | `server/src/main.rs` に `--mmproj`, `--ram-reserve-mib`, `--record-expert-profile`, `--dspark`, `--draft-experts`, `--dspark-profile` が実装済み | [README.md](../../README.md#L166-L175)「起動オプション」表に 6 個すべて未記載（L53 の実行例では使用） |
| **`--kv` / `LK_KV_DTYPE` の対応型** | `auto \| fp4 \| fp8 \| int8 \| f16 \| f32` に対応（`config.rs:1031`） | [README.md](../../README.md#L170) と [crates/bench/src/main.rs](../../crates/bench/src/main.rs#L76) が `fp8`, `fp4` を欠落、[AGENTS.md](../../AGENTS.md#L165) が `fp4` を欠落 |
| **テレメトリ API エンドポイント** | `GET /metrics`（ライブ統計）、`GET /slots`、`GET /v1/meminfo` を提供（`http.rs:49-51`） | [README.md](../../README.md#L146) / [L181](../../README.md#L181) に `/slots` と `/v1/meminfo` が未記載 |
| **マルチモーダル画像入力の状態** | Hy4 `.basalt` / `--mmproj` Vision + 3D M-RoPE + OpenAI/Anthropic 画像入力が実装済み | [README.md](../../README.md#L282)「未対応 / 残作業」で `画像入力 (SupportsVision / Hy4 vision): 未着手` と記載 |
| **Prefill FlashAttention & TC 閾値** | TC FlashMLA (`k_mla_attention_tc_mh16`)・GQA TC FlashAttention (`k_flash_attn_prefill_tc<0..3>`) 実装済み、TC GEMM 閾値は `Q8_0 m>=7, Q4_K m>=9` | [README.md](../../README.md#L121) / [L278](../../README.md#L278) と [docs/plan.md](../plan.md#L37) が「Prefill 特化 FlashAttention は未実装（素朴実装）」と記載、TC 閾値も旧値 |
| **対応モデル・量子化種別表** | `deepseek41` (+ `dspark`) および 23 種の量子化型（`MXFP4`, `MXFP8`, `IQ1`–`IQ4`, `StqPair1` 等）に対応 | [README.md](../../README.md#L136-L159) / [L219](../../README.md#L219) のクレート表・対応モデル表に `deepseek41` が無く「逆量子化 12 種」のまま |
| **`docs/models.md` 内の自己矛盾** | `gguf/src/dequant.rs` に `IQ4_NL`, `IQ3_*`, `IQ2_*`, `IQ1_*` 実装済み、`tier_setup.rs` に 3 階層オフロード実装済み | [docs/models.md](../models.md#L59) / [L87](../models.md#L87) に「`crates/gguf` に IQ 系逆量子化が無い」「SSD オフロード未実装」と残り、同ファイル後半（L187, L211）と矛盾 |
| **`LK_CUDA_ARCHES` 既定値と新規 `LK_*`** | `build.rs` は `nvidia-smi` 自動検出＋`sm_86;sm_120a` フォールバック。`LK_FORCE_STAGE_EXPERTS`, `LK_STQ_CPU_MISS`, `LK_HOST_EMBD` 等が追加済み | [AGENTS.md](../../AGENTS.md#L38) / [L136](../../AGENTS.md#L136) が `sm_120a` 単独既定と記載し、新規 `LK_*` 変数が §7 表に未掲載 |
| **`docs/feature.md` のベースライン表記** | `IR-05`・Wave 1〜6・`deepseek41` 3 階層オフロード・4-bit `fp4` KV はコミット済み | [docs/feature.md](../feature.md#L3) / [L23](../feature.md#L23) / [L163](../feature.md#L163) / [L356](../feature.md#L356) が `HEAD f6af57c` 時点のまま |

---

## 7. 推奨アクションプラン（着手順序）

1. **Step 1 — 物差し（検証・CI・計測）の即時修正（小変更・最高 ROI）**
   * `V-01` (`compare_logits` の `NaN`・長さ検査)、`V-02` (`bench compare` の実行順入替修正)、`V-03` (`scripts/ci.sh` の `--tolerance 0`・`--features cuda` ゲート必須化・`build.rs` の `nvcc` 失敗時エラー終了) を最初に修正し、以降の全修正を正しいゲートで検証できる状態にする。
2. **Step 2 — 作業中 WIP（Qwen4 `.basalt`）と CUDA メモリ破壊バグの解消**
   * 未コミット差分のマージ前に `W-01` (`eff_host_experts` 伝播)、`W-02` (Qwen4 `.basalt` MTP 層ロード / `ple_conv1d` 形状検査)、`W-03` (`attn_q` 行数ガード / `qwen4.rs` 重み名事前構築) を仕上げる。
   * 同時に実運用クラッシュ・OOM に直結する `K-01` (`kv_copy_blocks` QSA ストライド `64 → 33` 修正)、`K-02` (`hy4_ffn_fused_impl` の `HostExpertCache` 接続＋`HostCachePinGuard` 導入)、`K-05` (`lk_q8_act64_t` の `aligned(32)` 除去・`vision.rs` 整列ガード) を適用する。
3. **Step 3 — スケジューラ・エンジン・ローダ境界・HTTP ストリーミングの堅牢化**
   * `E-01`〜`E-05`（`LowLatencyEngine` チャンク prefill 修正、in-flight `abort` 遅延＋SWA `request_id` 照合、プリエンプション `max_tokens` 維持、`BlockPool` / `RadixCache` 防御、Phase 1 decode 優先退避）および `L-01`（`.basalt`/`.gguf` 境界・再帰上限）、`S-01`〜`S-04`（SSRF/画像ボム防御、特殊トークン分離、SSE エラー通知、`/v1/meminfo` 非同期化と `telemetry` バッチ `tok/s` 修正）を順次対応する。
4. **Step 4 — ホットパス軽量化・構造リファクタリング・ドキュメント同期**
   * `P-01`〜`P-04`（`block_tables` の `mem::take` 化、`SequenceRequest` 単一トークン列化、`LK_*` 環境変数キャッシュ、`Qwen4`/`DeepSeek41` 重み名テーブル事前構築）、`A-01`/`A-02`（`ComputeBackend`/capability トレイト整理、`moe.rs` 共通化、`ffi.rs` マクロ化、`lk_cuda.cu` 分割）、および `D-01` のドキュメント更新を実施する。

---

## 8. 実装ステータス (2026-12-18)

| ID | 状態 | 実装概要 |
| :--- | :---: | :--- |
| **V-01** | **実装済み** | `verify::compare_logits` の非有限 (`NaN`/`Inf`) 検査・行/語彙長一致検査・行単位 `row_max_abs` 判定を実装 |
| **V-02** | **実装済み** | `bench compare` の偶数/奇数ステップ実行順インターリーブ修正、`welch()` 分散/サンプルガード、`--verify-spec` 不一致時エラー終了 |
| **V-03** | **実装済み** | `backend-cuda/build.rs` の `nvcc` 失敗時エラー終了 (`std::process::exit(1)`)、`scripts/ci.sh` の `--features cuda`・`verify sched --tolerance 0` 強制、`reference`/`hy4_oracle`/`qwen4_bisect` の無言スキップ/アサーション修正 |
| **V-04** | **実装済み** | `tools/self-improve/self_improve.py` のベースライン比較退避、`--patch` 配線、`shell=False` 化 |
| **W-01** | **実装済み** | `server/src/main.rs` の `apply_scheduler_overrides` へ `eff_host_experts` を伝播＋排他フラグ/`--no-overlap`/`--block-size 0` 検証 |
| **W-02** | **実装済み** | `basalt/{config,load}.rs` の Qwen4 `.basalt` `mtp_block` / `nextn.*` / 3D `ple_conv1d` 形状検証・ロード修正 |
| **W-03** | **実装済み** | `basalt::load` / `gguf::loader` の `attn_q` 行数検査 (`2 * H * dh` vs `H * dh` fail-closed)、`Qwen4ForCausalLM` 重み名テーブル事前構築・`prefix` 反映・`tie_word_embeddings` 対応 |
| **K-01** | **実装済み** | `backend-cuda` `qsa_pool_stride_floats` 共通化 (`(idx_dim + 2).div_ceil(4)`)＋`backend-cpu::kv_copy_blocks` `qsa_raw` 複製＋パリティテスト |
| **K-02** | **実装済み** | `HostCachePinGuard` (`Drop` で `flush_pending_cpu_moe()` + stream sync + `unpin_all()`) 導入、`hy4_ffn_fused_impl` の `HostExpertCache` 接続、`moe.rs` 死コード削除 |
| **K-03** | **実装済み** | `CaptureScratch`・捕捉中 `UPLOAD_ARENA` 回避、`Graph::drop` / `step_end` / `OriginPool::drop` / `PinnedHostBuf` / `CudaBackend::Drop` の flush + sync、`d2h_guard` 寿命延長 |
| **K-04** | **実装済み** | `lk_cuda.cu` の `thread_local last_error`、捕捉ガード＋同期後解放＋先行ゼロクリア＋`g_scratch_epoch` 統合 (`ensure_mla_split_bufs` 抽出含む)、`size_t` 乗算化 |
| **K-05** | **実装済み** | `lk_q8_act64_t` `aligned(32)` 除去、`bit_F16C` 検査、LUT `__attribute__((constructor))`、`c_kernels_enabled()` / `x86_64` cfg 統合、BF16 2B 整列ガード、`CPU_SETSIZE` 境界検査、`tier.rs` `Result<Option<usize>>` 化 |
| **L-01** | **実装済み** | `.basalt` セクション・オフセット境界 (`checked_add`/`checked_mul`)・`gu_type == 40` アンダーフロー防止、`gguf` 配列ネスト深度制限と符号付き→`u64` 防御、`WeightData::new` `cols % bs == 0` 検証 |
| **E-01** | **実装済み** | `LowLatencyEngine` のチャンク prefill 途中出力防止、`vision_embeds`/`mrope` fail-closed 拒否、`StepEndGuard` / `RecurrentResetGuard` |
| **E-02** | **実装済み** | `HighThroughputEngine` の `in_flight` / `pending_aborts` 遅延 `abort` と `save_swa_snapshots_before_update` の `request_id` 照合 |
| **E-03** | **実装済み** | `SequenceRequest::initial_prompt_len` による `total_generated_tokens()` 維持、`PreemptionMode::Swap` 起動時拒否 |
| **E-04** | **実装済み** | `BlockPool::decrease_ref` 二重解放/境界防御、`clear_prefix_cache` 実行中状態クリア、`RadixCache::lock_prefix`/`release_match` 境界分割・差分統計、`RadixCache::reset` `nodes.truncate(1)` |
| **E-05** | **実装済み** | `SchedulerConfig::validate`、`Phase 1` decode 優先退避（未スケジュール prefill を先に退避）、`Phase 2` チャンク上限クランプ、プール容量一致時 `StopReason::Length` 終了、`swap_model` `run_on_backend` 直列化 |
| **S-01** | **実装済み** | `--allow-remote-image-urls` (既定 false)、非パブリック IP / リダイレクト拒否、`ImageReader::into_dimensions()` + `image::Limits` 先行検査、`vision_sem` (`Semaphore(4)`) |
| **S-02** | **実装済み** | `Tokenizer::sanitize_untrusted_text`＋OpenAI/Anthropic `role` 許可リスト検証＋`"llama" \| "spm"` 向け GGUF `token_types` `3 \| 4` 特殊トークン登録 |
| **S-03** | **実装済み** | `oneshot` アドミッション事前通知、全 3 SSE 経路の `error` イベント送出、Anthropic `StopReason::Cancelled` エラー化＋thinking `"signature": ""` |
| **S-04** | **実装済み** | `probe_device_info` 静的キャッシュ、`/v1/meminfo` `spawn_blocking` オフロード、`telemetry.rs` ステップ重複加算 (`1/B`) 修正・`ensure_slot -> Option<usize>`・`prefill_tok_s_mean` 計算 |
| **S-05** | **実装済み** | OpenAI 明示 `max_tokens: 0` / `stop` 上限検証、bounded `sync_channel(1024)`、`<\|channel>thought`/`<channel\|>` と DeepSeek-V4.1 DSML パーサ、JSON 引数厳格検証、`decode_incremental` flush 末尾保持、Jinja タグ/文字列限定書き換え＋UTC `strftime_now` |
| **P-01..P-04** | **一部/実装済み** | `P-01` (`mem::take` + `push_chunk` 確保削減)・`P-03` (`LK_*` フィールドキャッシュ + MTP バッチ化)・`P-04` (`Qwen4`/`DeepSeek41` 重み名事前構築) を実装。`P-02` は `RadixStats` 差分更新・境界分割を実装し、`SequenceRequest` の単一 `Vec<u32>` 統合は後続リファクタリング送り |
| **D-01** | **実装済み** | `README.md` / `AGENTS.md` / `docs/models.md` / `docs/plan.md` / `docs/feature.md` の実装事実への同期完了 |
| **A-01 / A-02** | **後続送り** | 大規模ファイル/トレイト構造分割 (`ComputeBackend` 分割、`lk_cuda.cu` / `moe.rs` / `ffi.rs` / `lib.rs` 分割) は回帰リスク抑制のため後続タスクとして切り出し |
