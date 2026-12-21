//! The two execution engines sharing one `Model` + `ComputeBackend`.

pub mod high_throughput;
pub mod low_latency;
pub mod stream;
pub mod suffix_drafter;

pub use high_throughput::{HighThroughputEngine, LookaheadTicket, SpecMetrics, StepTicket};
pub use low_latency::{LowLatencyEngine, LowLatencyStats, SequenceState};
pub use stream::{ForwardStream, OwnedAttentionMetadata, StreamTicket};
pub use suffix_drafter::SuffixDrafter;

/// Allocate main paged/SWA-ring KV caches plus model auxiliary KV caches
/// (indexer pools, compressed caches, drafter rings) shared by both engines.
pub(crate) fn allocate_model_kv_caches(
    config: &engine_core::EngineConfig,
    model: &dyn engine_core::CausalLM,
    backend: &dyn engine_core::ComputeBackend,
    max_chunk: usize,
) -> engine_core::Result<bool> {
    let (blocks, bs) = (config.scheduler.num_kv_blocks, config.scheduler.block_size);
    let pool_tokens = blocks * bs;
    for l in (0..model.num_layers()).filter(|&l| model.layer_needs_kv_cache(l)) {
        let win = model.layer_kv_window(l);
        if win > 0 && pool_tokens > win * 2 {
            // DeepSeek-V4.1 sub-chunks SWA prefill at 1024 tokens; Hy4 sub-chunks
            // SWA attention at `<= 1536` tokens (`hy4.rs::attn_sub_chunk`). Capping
            // `swa_max_chunk` keeps Hy4 SWA `ring_cap = 2112` (~39.6 MiB across
            // 30 layers) instead of `18,240` (~342 MiB), freeing ~303 MiB VRAM.
            let swa_max_chunk = if config.model.deepseek41.is_some() {
                max_chunk.min(1024)
            } else if config.model.hy4.is_some() {
                max_chunk.min(1536)
            } else {
                max_chunk
            };
            let ring_cap = (win + swa_max_chunk + 64).div_ceil(64) * 64;
            backend.allocate_kv_cache_window(
                &model.kv_cache_layer_prefix(l),
                blocks,
                bs,
                model.num_kv_heads(),
                model.head_dim(),
                win,
                ring_cap,
            )?;
        } else {
            backend.allocate_kv_cache(
                &model.kv_cache_layer_prefix(l),
                blocks,
                bs,
                model.num_kv_heads(),
                model.head_dim(),
            )?;
        }
    }
    model.allocate_aux_kv_caches(backend, blocks, bs)?;
    Ok(backend.has_swa_ring())
}
