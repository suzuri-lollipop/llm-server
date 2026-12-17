//! The engine configuration of a Hy4-flash pack (`meta.gguf_kv`).
//!
//! The keys are the source GGUF's (`hy_v4_flash.*`); `meta.geometry` repeats
//! most of them and is used only as a cross-check where both exist.

use engine_core::{
    Dfly2Config, EngineConfig, EngineError, EngramConfig, Hy4Config, ModelConfig, Result, RopeType,
    SchedulerConfig,
};

use crate::Pack;

fn num(v: Option<&serde_json::Value>) -> Option<f64> {
    v.and_then(serde_json::Value::as_f64)
}

fn int(v: Option<&serde_json::Value>) -> Option<u64> {
    v.and_then(serde_json::Value::as_u64)
}

fn bool(v: Option<&serde_json::Value>) -> Option<bool> {
    v.and_then(serde_json::Value::as_bool)
}

fn u64s(v: Option<&serde_json::Value>) -> Option<Vec<u64>> {
    v?.as_array()?
        .iter()
        .map(serde_json::Value::as_u64)
        .collect()
}

fn i64s(v: Option<&serde_json::Value>) -> Option<Vec<i64>> {
    v?.as_array()?
        .iter()
        .map(serde_json::Value::as_i64)
        .collect()
}

fn need<T>(v: Option<T>, key: &str) -> Result<T> {
    v.ok_or_else(|| EngineError::Format(format!("gguf_kv: missing {key}")))
}

/// Build the configuration from a pack.
pub fn pack_config(p: &Pack) -> Result<EngineConfig> {
    let kv = |k: &str| p.kv(k);
    let layers = need(int(kv("hy_v4_flash.block_count")), "block_count")? as usize;
    let n_embd = need(int(kv("hy_v4_flash.embedding_length")), "embedding_length")? as usize;
    let vocab = need(int(kv("hy_v4_flash.vocab_size")), "vocab_size")? as usize;
    let kv_lora = need(
        int(kv("hy_v4_flash.attention.kv_lora_rank")),
        "kv_lora_rank",
    )? as usize;
    let key_mla = need(
        int(kv("hy_v4_flash.attention.key_length_mla")),
        "key_length_mla",
    )? as usize;
    let val_mla = need(
        int(kv("hy_v4_flash.attention.value_length_mla")),
        "value_length_mla",
    )? as usize;
    let rope_dim = need(
        int(kv("hy_v4_flash.rope.dimension_count")),
        "rope.dimension_count",
    )? as usize;
    let head_counts: Vec<usize> = need(
        u64s(kv("hy_v4_flash.attention.head_count")),
        "attention.head_count",
    )?
    .into_iter()
    .map(|h| h as usize)
    .collect();
    let is_swa: Vec<bool> = need(
        bools(kv("hy_v4_flash.attention.sliding_window_pattern")),
        "sliding_window_pattern",
    )?;
    let is_indexed: Vec<bool> = need(
        bools(kv("hy_v4_flash.attention.indexer.types")),
        "indexer.types",
    )?;
    if head_counts.len() != layers || is_swa.len() != layers || is_indexed.len() != layers {
        return Err(EngineError::Format(format!(
            "hy4flash: {layers} layers but head_count {}, window pattern {}, indexer types {}",
            head_counts.len(),
            is_swa.len(),
            is_indexed.len()
        )));
    }
    let n_expert = need(int(kv("hy_v4_flash.expert_count")), "expert_count")? as usize;
    let n_used = need(
        int(kv("hy_v4_flash.expert_used_count")),
        "expert_used_count",
    )? as usize;
    let n_ff_exp = need(
        int(kv("hy_v4_flash.expert_feed_forward_length")),
        "expert_feed_forward_length",
    )? as usize;
    let n_shared = need(
        int(kv("hy_v4_flash.expert_shared_count")),
        "expert_shared_count",
    )? as usize;
    let n_latent = need(
        int(kv("hy_v4_flash.expert_latent_length")),
        "expert_latent_length",
    )? as usize;
    let n_dense = need(
        int(kv("hy_v4_flash.leading_dense_block_count")),
        "leading_dense_block_count",
    )? as usize;
    let clamp: Vec<f64> = need(
        kv("hy_v4_flash.swiglu_clamp_exp")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(serde_json::Value::as_f64).collect()),
        "swiglu_clamp_exp",
    )?;
    let clamp_first = clamp.first().copied().unwrap_or(0.0);
    if clamp.iter().any(|c| *c != clamp_first) {
        return Err(EngineError::UnsupportedArchitecture(
            "hy4flash: per-layer SwiGLU clamps differ; the engine applies one clamp".into(),
        ));
    }
    let gating = need(
        int(kv("hy_v4_flash.expert_gating_func")),
        "expert_gating_func",
    )?;
    let router_sigmoid = match gating {
        1 => false,
        2 => true,
        other => {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "hy4flash: expert gating func {other}"
            )));
        }
    };
    let engram = if p.engram.is_some() {
        let e = &p.meta["engram"];
        let layers: Vec<usize> = need(u64s(e.get("ple.layers")), "ple.layers")?
            .into_iter()
            .map(|l| l as usize)
            .collect();
        let ngram = need(int(e.get("ple.ngram_size")), "ple.ngram_size")? as usize;
        let heads = need(int(e.get("ple.heads_per_ngram")), "ple.heads_per_ngram")? as usize;
        let multipliers = need(
            u64s(e.get("ple.layer_multipliers")),
            "ple.layer_multipliers",
        )?;
        let offsets = need(u64s(e.get("ple.head_offsets")), "ple.head_offsets")?;
        let sizes = need(u64s(e.get("ple.head_vocab_sizes")), "ple.head_vocab_sizes")?;
        let cols = layers.len() * (ngram - 1) * heads;
        if multipliers.len() != layers.len() * ngram || offsets.len() != cols || sizes.len() != cols
        {
            return Err(EngineError::Format(format!(
                "hy4flash engram: {} layers, {} multipliers, {} offsets, {} sizes",
                layers.len(),
                multipliers.len(),
                offsets.len(),
                sizes.len()
            )));
        }
        let token_map: Vec<i32> =
            need(i64s(kv("hy_v4_flash.engram.token_map")), "engram.token_map")?
                .into_iter()
                .map(|v| v as i32)
                .collect();
        Some(EngramConfig {
            layers,
            ngram_size: ngram,
            heads_per_ngram: heads,
            head_dim: need(
                int(kv("hy_v4_flash.embedding_length_per_layer_input")),
                "embedding_length_per_layer",
            )? as usize,
            layer_multipliers: multipliers,
            head_offsets: offsets,
            head_vocab_sizes: sizes,
            pad_token_id: need(
                int(kv("hy_v4_flash.engram.pad_token_id")),
                "engram.pad_token_id",
            )? as u32,
            token_map,
        })
    } else {
        None
    };
    let window = need(
        int(kv("hy_v4_flash.attention.sliding_window")),
        "sliding_window",
    )? as usize;
    let dfly2 = if p.file.section("dfly").is_some() {
        p.meta.get("dfly2").and_then(|d| {
            let num_layers = int(d.get("layers"))? as usize;
            let mask_token_id = int(d.get("mask_token_id"))? as u32;
            let target_kv_layers: Vec<usize> = u64s(d.get("target_kv_layers"))?
                .into_iter()
                .map(|x| x as usize)
                .collect();
            let target_index_layers: Vec<usize> = u64s(d.get("target_index_layers"))?
                .into_iter()
                .map(|x| x as usize)
                .collect();
            let target_index_topk = int(d.get("target_index_topk")).unwrap_or(2048) as usize;
            if num_layers == 0
                || target_kv_layers.len() != num_layers
                || target_index_layers.len() != num_layers
            {
                return None;
            }
            Some(Dfly2Config {
                num_layers,
                mask_token_id,
                target_kv_layers,
                target_index_layers,
                target_index_topk,
                max_draft_tokens: 5,
            })
        })
    } else {
        None
    };
    let hy4 = Hy4Config {
        hc_count: need(
            int(kv("hy_v4_flash.hyper_connection.count")),
            "hyper_connection.count",
        )? as usize,
        hc_eps: need(
            num(kv("hy_v4_flash.hyper_connection.epsilon")),
            "hyper_connection.epsilon",
        )? as f32,
        hc_magnitude: need(
            num(kv("hy_v4_flash.hyper_connection.magnitude")),
            "magnitude",
        )? as f32,
        q_lora_rank: need(int(kv("hy_v4_flash.attention.q_lora_rank")), "q_lora_rank")? as usize,
        kv_lora_rank: kv_lora,
        key_length_mla: key_mla,
        value_length_mla: val_mla,
        rope_dim,
        head_counts: head_counts.clone(),
        is_swa: is_swa.clone(),
        is_indexed: is_indexed.clone(),
        sliding_window: window,
        rope_theta: need(num(kv("hy_v4_flash.rope.freq_base")), "rope.freq_base")? as f32,
        rope_theta_swa: need(
            num(kv("hy_v4_flash.rope.freq_base_swa")),
            "rope.freq_base_swa",
        )? as f32,
        indexer_heads: need(
            int(kv("hy_v4_flash.attention.indexer.head_count")),
            "indexer.head_count",
        )? as usize,
        indexer_key_length: need(
            int(kv("hy_v4_flash.attention.indexer.key_length")),
            "indexer.key_length",
        )? as usize,
        indexer_kpool: need(
            int(kv("hy_v4_flash.attention.indexer.kpool")),
            "indexer.kpool",
        )? as usize,
        indexer_top_k: need(
            int(kv("hy_v4_flash.attention.indexer.top_k")),
            "indexer.top_k",
        )? as usize,
        indexer_select_tail: bool(kv("hy_v4_flash.attention.indexer.kpool_select_tail"))
            .unwrap_or(true),
        expert_latent: n_latent,
        expert_ffn: n_ff_exp,
        router_sigmoid,
        expert_weights_scale: need(
            num(kv("hy_v4_flash.expert_weights_scale")),
            "expert_weights_scale",
        )? as f32,
        swiglu_clamp: clamp_first as f32,
        engram,
        dense_layers: n_dense,
        dfly2,
        mrope_sections: p
            .meta
            .get("rope")
            .and_then(|r| r.get("mrope_section"))
            .and_then(|v| v.as_array())
            .and_then(|a| {
                if a.len() >= 3 {
                    Some([
                        a[0].as_u64()? as usize,
                        a[1].as_u64()? as usize,
                        a[2].as_u64()? as usize,
                    ])
                } else {
                    None
                }
            })
            .unwrap_or([0, 0, 0]),
    };
    let max_heads = head_counts.iter().copied().max().unwrap_or(1);
    let model = ModelConfig {
        architecture: "hy4flash".into(),
        num_layers: layers,
        hidden_size: n_embd,
        num_attention_heads: max_heads,
        num_key_value_heads: 1,
        intermediate_size: need(
            int(kv("hy_v4_flash.feed_forward_length")),
            "feed_forward_length",
        )? as usize,
        vocab_size: vocab,
        rms_norm_eps: need(
            num(kv("hy_v4_flash.attention.layer_norm_rms_epsilon")),
            "layer_norm_rms_epsilon",
        )? as f32,
        rope_theta: hy4.rope_theta,
        // the weights keep the reference's interleaved rope pairs
        rope_type: RopeType::Norm,
        rope_dimension_count: Some(rope_dim),
        max_position_embeddings: need(int(kv("hy_v4_flash.context_length")), "context_length")?
            as usize,
        // one MLA cache row per token: the latent plus the roped key part
        head_dim: kv_lora + rope_dim,
        num_experts: n_expert,
        num_experts_per_tok: n_used,
        shared_expert_intermediate_size: n_ff_exp * n_shared,
        normalize_expert_weights: bool(kv("hy_v4_flash.expert_weights_norm")).unwrap_or(true),
        tie_word_embeddings: false,
        qwen4: None,
        hy4: Some(hy4),
    };
    let scheduler = SchedulerConfig {
        // the sparse layers attend every cell up to 2048 positions; the
        // indexer selection takes over beyond that; use 2048-token prefill
        // chunks so streamed MoE experts amortize across 2x more tokens while
        // keeping activation scratch comfortably under 1 GiB.
        context_len: model.max_position_embeddings,
        max_num_batched_tokens: 1024,
        max_prefill_tokens: 512,
        per_request_chunk_cap: 512,
        ..SchedulerConfig::local_default(model.max_position_embeddings)
    };
    Ok(EngineConfig {
        model,
        scheduler,
        layer_quant_policy: Default::default(),
        kv_cache_dtype: "auto".to_string(),
    })
}

fn bools(v: Option<&serde_json::Value>) -> Option<Vec<bool>> {
    v?.as_array()?
        .iter()
        .map(serde_json::Value::as_bool)
        .collect()
}
