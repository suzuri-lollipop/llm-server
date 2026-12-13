# IR-02: スケジューリングと KV キャッシュ

参照 (いずれも `refs/` 内、仕様のみ抽出):

| エンジン | ファイル | 抽出した点 |
| :-- | :-- | :-- |
| vLLM V1 | `vllm/vllm/v1/core/sched/scheduler.py` | トークン予算、chunked prefill、RECOMPUTE プリエンプション、`watermark`、ドラフトが無駄になるステップの判定 (`_drafts_go_unused`) |
| vLLM V1 | `vllm/vllm/v1/core/sched/async_scheduler.py` | overlap scheduler: サンプリング前に次ステップを組み、`num_output_placeholders` で後からトークンを埋める |
| SGLang | `python/sglang/srt/mem_cache/radix_cache.py`, `unified_radix_cache.py` | RadixAttention の一致・lock・LRU 追い出し |
| SGLang | `python/sglang/srt/managers/cache_controller.py`, `mem_cache/hicache_storage.py`, `mem_cache/storage/` | HiCache: `write_policy` (default `write_through_selective`)、ストレージバックエンド (file / fast_file / hf3fs / lmcache / eic ...)、ホスト・ストレージ層への階層的オフロード |
| Strata | `strata/docs/BATCHING.md`, `engine/src/prefill/`, `engine/src/core/layer.cpp` (`g_kv_resident`) | 1 プリフィルをサブチャンクに分けて間に decode ウィンドウを入れる連続バッチング、KV のホスト常駑 (`--kv-resident`) による KV-streaming |

用語と予算の切り方は vLLM V1、prefix 共有は SGLang の RadixAttention に従う。

## 1. トークン予算の分離 (vLLM V1 `scheduler.schedule`)

1 ステップのバッチは 3 つの独立した予算で構成する。

- `max_num_batched_tokens`: ステップ全体のトークン数上限 (decode + prefill)
- `max_prefill_tokens`: ステップ全体の **prefill** 予算。decode が prefill によって飢餓にならないために分離
- `per_request_chunk_cap` (`long_prefill_token_threshold` 相当): 1 リクエストが 1 ステップに詰め込める上限。これがないと長いプロンプト 1 本がバッチを占有し、実効バッチサイズが 1 に潰れる

順序:
1. **Decode 最優先**: `running` の全 decode シーケンスに 1 トークンずつ割当 (各 1 token)。KV ブロックが足りなければプリエンプション (下記)。
2. **Prefill 継続**: 残予算で `running` の prefill 中シーケンスを chunk 単位で継続。`chunk = min(残り, chunk_cap, prefill 予算, 総予算)`。
3. **Admission**: `waiting` から FCFS で新規シーケンスを昇格。ただし KV 空きブロックが `必要数 + watermark` 以上ある時のみ (running を脅かさない)。

実装: `crates/scheduler/src/lib.rs::Scheduler::schedule`。テスト `decode_has_priority_and_prefill_is_chunked` がこの順序を固定している。

## 2. Paged KV とプリエンプション (RECOMPUTE)

- KV は `block_size` トークン単位のブロックに分割。`BlockPool` は free list と参照カウントを持ち、シーケンスは `KvBlockTable` で論理ブロック id を保持。物理ページは `ComputeBackend` が所有 (`allocate_kv_cache`)。
- 位置 `p` のスロット = `block_tables[s][p / bs] * bs + p % bs`。attention は新 K/V を `slot_mapping` に書いてから、query 位置 `pos` について `0..=pos` を block table 経由で読む。
- **RECOMPUTE プリエンプション**: KV 枯渇時、優先度最低 (キュー末尾) のシーケンスのブロックを全解放し、生成済みトークンを prompt に折り畳んで `waiting` 先頭へ戻す (`reset_for_recompute`)。ホストメモリへの swap より低コスト。`PreemptionMode::Swap` は予約。
- Copy-on-Write: 末尾ブロックの参照カウント > 1 のとき新ブロックを割り当て `kv_copy_blocks` でコピー (forward stream 上で直列化)。

## 3. Radix プレフィックスキャッシュ (SGLang RadixAttention)

- 共有単位は **1 ブロック**。ノードの key はブロック境界から始まる整数ブロック長で、子は「最初のブロック」をキーに持つ。これによりブロックとノードの対応が一意になる (最初のトークンだけで子を引くと、ブロック途中で分岐する系列が無限ループを起こす — 実際に踏んだ不具合)。
- `prefix_match(tokens)` はブロック整合な最長一致を返し、一致したノードに lock (ref_count) を掛ける。シーケンスは一致ブロックへの参照を自分のブロックテーブル経由で持つ。
- 実行中シーケンスの「埋まったブロック」はその場でキャッシュに公開 (`cache_filled_blocks`)。マルチターン会話で、完了を待たずに次のリクエストが prefix を再利用できる。
- Eviction は LRU で葉から。`ref_count > 0` のノードは追い出せない。ノード分割時は右ノードが lock を継承し、子の親ポインタを付け替える (ここでもバグを踏んだ)。
- 効果: `verify sched` の prefix 共有ケースで、8 token 共有の系列が 1 token の prefill だけで decode に入ることを確認。

## 4. Overlap スケジューラと stream 規約

- vLLM V1 は API server / EngineCore / GPU worker をプロセス分離し、ステップ N の GPU 実行中に CPU はステップ N-1 のサンプリング後処理を行う。`AsyncScheduler` はさらに一歩進み、サンプリング結果を待たずに次ステップをスケジュールし、トークン位置を placeholder (`-1`) としてモデルランナーに渡してから埋める。
- 本実装は `ForwardStream` (専用スレッド) に forward / KV copy / KV 確保 / sampling を **投入順に実行** させ、HTTP レイヤは `submit_step` → (前ステップの出力を処理) → `collect_step` という順で重畳する。placeholder トークンによる次ステップの先読みは未実装 (拡張点)。
- HiCache (SGLang) のようなホスト/ストレージ層への KV 階層化は未実装。`PreemptionMode::Swap` と `KVConnector` がその拡張口。
- 競合防止の規約: **KV キャッシュとリカレント状態のデータ操作はすべて forward stream 上で直列化する**。これは Mamba / DeltaNet 等のハイブリッドモデルで overlap scheduler が半更新状態を見ないための必要条件 (計画書 3.1-2)。
- `KVConnector` (PD 分離用の拡張口) は単一ノードでは no-op 実装とする。

## 5. 数値的不変性 (ゲート)

スケジューリング方法が結果を変えてはならない。`verify sched` は (a) single-sequence full prefill、(b) 1 token/step の chunked prefill、(c) 3 シーケンスのバッチ + プリエンプション + prefix 共有、の logits を比較し、**bit-identical** (max delta 0) を要求する。実測でも 0 を達成している。
