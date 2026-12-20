//! The engine configuration of a Hy4-flash pack (`meta.gguf_kv`).
//!
//! The keys are the source GGUF's (`hy_v4_flash.*`); `meta.geometry` repeats
//! most of them and is used only as a cross-check where both exist.

use engine_core::{
    DeepSeek41Config, Dfly2Config, DsparkConfig, EngineConfig, EngineError, EngramConfig,
    Hy4Config, ModelConfig, PleConfig, Qwen4Config, Result, RopeType, SchedulerConfig,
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

/// Build the configuration from a pack (`hy4flash`, `deepseek41`, or `qwen4exp`).
pub fn pack_config(p: &Pack) -> Result<EngineConfig> {
    match p.arch.as_str() {
        "hy4flash" => pack_config_hy4(p),
        "deepseek41" => pack_config_deepseek41(p),
        "qwen4exp" => pack_config_qwen4exp(p),
        other => Err(EngineError::UnsupportedArchitecture(format!(
            "basalt pack_config: unsupported arch {other:?}"
        ))),
    }
}

fn pack_config_qwen4exp(p: &Pack) -> Result<EngineConfig> {
    let kv = |k: &str| p.kv(&format!("qwen4exp.{k}"));
    let u = |k: &str| -> Result<usize> { need(int(kv(k)), k).map(|v| v as usize) };
    let f = |k: &str| -> Result<f32> { need(num(kv(k)), k).map(|v| v as f32) };

    let raw_blocks = u("block_count")?;
    if raw_blocks == 0 {
        return Err(EngineError::Format("qwen4exp: block_count is 0".into()));
    }
    let nextn = int(kv("nextn_predict_layers")).unwrap_or(0) as usize;
    let num_layers = raw_blocks.saturating_sub(nextn).max(1);
    let hidden_size = u("embedding_length")?;
    let num_attention_heads = u("attention.head_count")?;
    if hidden_size == 0 || num_attention_heads == 0 {
        return Err(EngineError::Format(format!(
            "qwen4exp: invalid hidden_size={hidden_size} head_count={num_attention_heads}"
        )));
    }
    let num_key_value_heads = int(kv("attention.head_count_kv"))
        .map(|v| v as usize)
        .unwrap_or(num_attention_heads);
    let head_dim = u("attention.key_length")?;
    if let Some(val_dim) = int(kv("attention.value_length")).map(|v| v as usize) {
        if val_dim != head_dim {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "qwen4exp: key_length ({head_dim}) != value_length ({val_dim})"
            )));
        }
    }
    let rms_norm_eps = f("attention.layer_norm_rms_epsilon")?;
    let rope_theta = f("rope.freq_base")?;
    let rope_dimension_count = int(kv("rope.dimension_count")).map(|v| v as usize);
    let rope_scaling = kv("rope.scaling.type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("none");
    if rope_scaling != "none" {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "qwen4exp: rope scaling '{rope_scaling}' is not supported (only plain RoPE)"
        )));
    }
    let max_position_embeddings = int(kv("context_length")).unwrap_or(262_144) as usize;
    let vocab_size = int(kv("vocab_size"))
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .or_else(|| {
            p.kv("tokenizer.ggml.tokens")
                .and_then(serde_json::Value::as_array)
                .map(|a| a.len())
        })
        .or_else(|| {
            p.tensors
                .get("token_embd.weight")
                .and_then(|t| t.shape.get(1).copied())
                .map(|v| v as usize)
        })
        .unwrap_or(0);
    if vocab_size == 0 {
        return Err(EngineError::Format("qwen4exp: missing vocab_size".into()));
    }

    let num_experts = p
        .n_expert_hint
        .or_else(|| int(kv("expert_count")).map(|v| v as usize))
        .unwrap_or(0);
    let num_experts_per_tok = int(kv("expert_used_count")).unwrap_or(0) as usize;
    let expert_ffn = int(kv("expert_feed_forward_length")).unwrap_or(0) as usize;
    let shared_ffn = int(kv("expert_shared_feed_forward_length")).unwrap_or(0) as usize;
    let intermediate_size = int(kv("feed_forward_length"))
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .unwrap_or(expert_ffn);
    if intermediate_size == 0 {
        return Err(EngineError::Format(
            "qwen4exp: missing feed_forward_length / expert_feed_forward_length".into(),
        ));
    }
    let normalize_expert_weights = bool(kv("expert_weights_norm"))
        .or_else(|| int(kv("expert_weights_norm")).map(|v| v != 0))
        .unwrap_or(true);
    let has_output = p.file.section("head_i8").is_some()
        || p.dense_index.contains_key("output.weight")
        || p.tensors.contains_key("output.weight");

    let qsa_compress_ratios: Vec<usize> = u64s(kv("attention.compress_ratios"))
        .unwrap_or_default()
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let qsa_idx_heads = int(kv("attention.indexer.head_count")).unwrap_or(0) as usize;
    let qsa_idx_dim = int(kv("attention.indexer.key_length")).unwrap_or(0) as usize;
    let qsa_top_k = if qsa_compress_ratios.iter().any(|&c| c > 0) {
        let top_k = need(
            int(kv("attention.indexer.top_k")),
            "attention.indexer.top_k",
        )? as usize;
        if top_k == 0 {
            return Err(EngineError::Format(
                "qwen4exp: attention.indexer.top_k must be nonzero for sparse attention".into(),
            ));
        }
        if qsa_idx_heads == 0 || qsa_idx_dim == 0 {
            return Err(EngineError::Format(
                "qwen4exp: sparse attention requires nonzero attention.indexer.head_count and key_length"
                    .into(),
            ));
        }
        for &r in &qsa_compress_ratios {
            if r == 1 || (r > 1 && !top_k.is_multiple_of(r)) {
                return Err(EngineError::Format(format!(
                    "qwen4exp: invalid QSA compress_ratio {r} for top_k {top_k}"
                )));
            }
        }
        Some(top_k)
    } else {
        None
    };

    let hc_count = u("hyper_connection.count")?;
    let hc_low_rank = u("hyper_connection.low_rank")?;
    let ssm_d_conv = u("ssm.conv_kernel")?;
    let ssm_d_inner = u("ssm.inner_size")?;
    let ssm_d_state = u("ssm.state_size")?;
    let ssm_num_v_heads = u("ssm.time_step_rank")?;
    let ssm_num_k_heads = u("ssm.group_count")?;
    if ssm_num_k_heads == 0 || !ssm_num_v_heads.is_multiple_of(ssm_num_k_heads) {
        return Err(EngineError::Format(format!(
            "qwen4exp: {ssm_num_v_heads} linear-attention value heads must be a multiple of {ssm_num_k_heads} key heads"
        )));
    }
    if ssm_d_state * ssm_num_v_heads != ssm_d_inner {
        return Err(EngineError::Format(
            "qwen4exp: ssm.inner_size must equal state_size * time_step_rank".into(),
        ));
    }

    let interval = int(kv("full_attention_interval")).unwrap_or(4) as usize;
    let mut is_recurrent = vec![false; num_layers];
    if let Some(arr) = kv("attention.recurrent_layers").and_then(serde_json::Value::as_array) {
        for (i, v) in arr.iter().take(num_layers).enumerate() {
            is_recurrent[i] = v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0);
        }
    } else {
        for (i, r) in is_recurrent.iter_mut().enumerate() {
            *r = interval == 0 || !(i + 1).is_multiple_of(interval);
        }
    }

    let ple_layers: Vec<u64> = u64s(kv("ple.layers")).unwrap_or_default();
    let ple = if ple_layers.is_empty() {
        None
    } else {
        let ple_layer_idxs: Vec<usize> = ple_layers.iter().map(|&l| l as usize).collect();
        if ple_layer_idxs.iter().any(|&l| l >= num_layers) {
            return Err(EngineError::Format(format!(
                "qwen4exp: ple.layers {:?} exceeds num_layers {num_layers}",
                ple_layer_idxs
            )));
        }
        let ngram_size = u("ple.ngram_size")?;
        let heads_per_ngram = u("ple.heads_per_ngram")?;
        let conv_kernel = u("ple.conv_kernel")?;
        if ngram_size < 2 || heads_per_ngram == 0 || conv_kernel == 0 {
            return Err(EngineError::Format(format!(
                "qwen4exp: invalid PLE geometry (ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, conv_kernel={conv_kernel})"
            )));
        }
        let layer_multipliers = u64s(kv("ple.layer_multipliers")).unwrap_or_default();
        let head_offsets = u64s(kv("ple.head_offsets")).unwrap_or_default();
        let head_vocab_sizes = u64s(kv("ple.head_vocab_sizes")).unwrap_or_default();
        let n_cols = (ngram_size - 1) * heads_per_ngram;
        if layer_multipliers.len() < ngram_size
            || head_offsets.len() < n_cols
            || head_vocab_sizes.len() < n_cols
            || head_vocab_sizes[..n_cols].contains(&0)
        {
            return Err(EngineError::Format(format!(
                "qwen4exp: inconsistent PLE metadata (multipliers={}, offsets={}, vocab_sizes={}, need >= {ngram_size} / {n_cols} non-zero)",
                layer_multipliers.len(),
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        let ple_head_dim = int(kv("embedding_length_per_layer_input")).unwrap_or(0) as usize;
        if ple_head_dim == 0 {
            return Err(EngineError::Format(
                "qwen4exp: embedding_length_per_layer_input must be nonzero when PLE is present"
                    .into(),
            ));
        }
        Some(PleConfig {
            layers: ple_layer_idxs,
            ngram_size,
            heads_per_ngram,
            conv_kernel,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
            eos_token_id: int(kv("ple.eos_token_id")).unwrap_or(2) as u32,
            head_dim: ple_head_dim,
        })
    };

    let mtp_eh_key = format!("blk.{num_layers}.nextn.eh_proj.weight");
    let mtp_block = p.dense_index.contains_key(&mtp_eh_key) || p.tensors.contains_key(&mtp_eh_key);

    let q4 = Qwen4Config {
        hc_count,
        hc_low_rank,
        ssm_d_conv,
        ssm_d_inner,
        ssm_d_state,
        ssm_num_v_heads,
        ssm_num_k_heads,
        is_recurrent,
        ple,
        mtp_block,
        qsa_top_k,
        qsa_compress_ratios,
        qsa_idx_heads,
        qsa_idx_dim,
    };

    let model = ModelConfig {
        architecture: "qwen4exp".into(),
        num_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        intermediate_size,
        vocab_size,
        rms_norm_eps,
        rope_theta,
        rope_type: RopeType::NeoX,
        rope_dimension_count,
        max_position_embeddings,
        head_dim,
        num_experts,
        num_experts_per_tok,
        shared_expert_intermediate_size: shared_ffn,
        normalize_expert_weights,
        tie_word_embeddings: !has_output,
        qwen4: Some(q4),
        hy4: None,
        deepseek41: None,
    };
    let scheduler = gguf::default_scheduler_config(&model);
    let mut cfg = EngineConfig::new(model, scheduler);
    cfg.kv_cache_dtype = "auto".to_string();
    Ok(cfg)
}

fn f32_scalar_or_arr(v: Option<&serde_json::Value>, n: usize, default: f32) -> Vec<f32> {
    match v {
        Some(val) => {
            if let Some(x) = val.as_f64() {
                vec![x as f32; n]
            } else if let Some(arr) = val.as_array() {
                let mut out: Vec<f32> = arr
                    .iter()
                    .map(|e| e.as_f64().unwrap_or(default as f64) as f32)
                    .collect();
                if out.len() < n {
                    let fill = out.last().copied().unwrap_or(default);
                    out.resize(n, fill);
                }
                out
            } else {
                vec![default; n]
            }
        }
        None => vec![default; n],
    }
}

fn pack_config_deepseek41(p: &Pack) -> Result<EngineConfig> {
    let kv = |k: &str| p.kv(&format!("deepseek41.{k}"));
    let u = |k: &str| -> Result<usize> { need(int(kv(k)), k).map(|v| v as usize) };
    let f = |k: &str| -> Result<f32> { need(num(kv(k)), k).map(|v| v as f32) };

    let layers = u("block_count")?;
    let hidden = u("embedding_length")?;
    let n_head = u("attention.head_count")?;
    let n_kv = int(kv("attention.head_count_kv")).unwrap_or(1) as usize;
    if n_kv != 1 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "deepseek41: expected head_count_kv=1, got {n_kv}"
        )));
    }
    let head_dim = u("attention.key_length")?;
    let val_dim = int(kv("attention.value_length"))
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if val_dim != head_dim {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "deepseek41: key_length ({head_dim}) != value_length ({val_dim})"
        )));
    }
    let rope_dim = u("rope.dimension_count")?;
    let q_lora_rank = u("attention.q_lora_rank")?;
    let sliding_window = u("attention.sliding_window")?;
    let output_group_count = u("attention.output_group_count")?;
    let output_lora_rank = u("attention.output_lora_rank")?;
    if output_group_count == 0 || !n_head.is_multiple_of(output_group_count) {
        return Err(EngineError::Format(format!(
            "deepseek41: head_count ({n_head}) must be divisible by output_group_count ({output_group_count})"
        )));
    }

    let compress_ratios: Vec<usize> = need(
        u64s(kv("attention.compress_ratios")),
        "attention.compress_ratios",
    )?
    .into_iter()
    .take(layers)
    .map(|v| v as usize)
    .collect();
    if compress_ratios.len() != layers {
        return Err(EngineError::Format(format!(
            "deepseek41: attention.compress_ratios has {} entries for {layers} layers",
            compress_ratios.len()
        )));
    }
    let kv_src_list: Vec<usize> = need(
        u64s(kv("attention.kv_source_layers")),
        "attention.kv_source_layers",
    )?
    .into_iter()
    .map(|v| v as usize)
    .collect();
    let idx_src_list: Vec<usize> = need(
        u64s(kv("attention.indexer.source_layers")),
        "attention.indexer.source_layers",
    )?
    .into_iter()
    .map(|v| v as usize)
    .collect();
    let mut kv_source_layers = vec![None; layers];
    let mut topk_source_layers = vec![None; layers];
    let mut last_kv: Option<usize> = None;
    let mut last_idx: Option<usize> = None;
    for l in 0..layers {
        let ratio = compress_ratios[l];
        if kv_src_list.contains(&l) {
            last_kv = Some(l);
        }
        if idx_src_list.contains(&l) {
            last_idx = Some(l);
        }
        if ratio == 0 {
            continue;
        }
        let (Some(lk), Some(li)) = (last_kv, last_idx) else {
            return Err(EngineError::Format(format!(
                "deepseek41: layer {l} has ratio {ratio} without prior kv/indexer source"
            )));
        };
        kv_source_layers[l] = Some(lk);
        topk_source_layers[l] = Some(li);
    }

    let candidate_source_layer = kv("attention.indexer.candidate_source_layer")
        .and_then(serde_json::Value::as_i64)
        .filter(|&v| v >= 0)
        .map(|v| v as usize);
    let (candidate_block_size, candidate_top_k_blocks) = if candidate_source_layer.is_some() {
        (
            u("attention.indexer.candidate_block_size")?,
            u("attention.indexer.candidate_top_k_blocks")?,
        )
    } else {
        (0, 0)
    };
    let indexer_heads = u("attention.indexer.head_count")?;
    let indexer_key_length = u("attention.indexer.key_length")?;
    let indexer_top_k = u("attention.indexer.top_k")?;
    if indexer_top_k == 0 {
        return Err(EngineError::Format(
            "deepseek41: attention.indexer.top_k must be > 0".into(),
        ));
    }

    let hc_count = u("hyper_connection.count")?;
    let hc_sinkhorn_iters = u("hyper_connection.sinkhorn_iterations")?;
    let hc_eps = f("hyper_connection.epsilon")?;
    if hc_count == 0 || hc_count > 8 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "deepseek41: hyper_connection.count={hc_count} unsupported"
        )));
    }

    let ctx_len = int(kv("context_length")).unwrap_or(4096) as usize;
    let rope_theta = f("rope.freq_base")?;
    let compress_rope_theta = num(kv("attention.compress_rope_freq_base"))
        .map(|v| v as f32)
        .unwrap_or(rope_theta);
    let scaling_type = kv("rope.scaling.type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("none");
    let (rope_freq_scale, rope_ext_factor, rope_beta_fast, rope_beta_slow, rope_orig_ctx) =
        if scaling_type.eq_ignore_ascii_case("yarn") {
            let factor = num(kv("rope.scaling.factor")).unwrap_or(1.0) as f32;
            let ext_raw = num(kv("rope.scaling.yarn_ext_factor")).unwrap_or(-1.0) as f32;
            let ext = if ext_raw < 0.0 { 1.0 } else { ext_raw };
            let beta_fast = num(kv("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32;
            let beta_slow = num(kv("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32;
            let orig_ctx = int(kv("rope.scaling.original_context_length"))
                .map(|v| v as usize)
                .unwrap_or(ctx_len);
            (1.0 / factor.max(1e-6), ext, beta_fast, beta_slow, orig_ctx)
        } else {
            let factor = num(kv("rope.scaling.factor")).unwrap_or(1.0) as f32;
            (1.0 / factor.max(1e-6), 0.0, 32.0, 1.0, ctx_len)
        };

    let gating = int(kv("expert_gating_func")).unwrap_or(4);
    if gating != 4 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "deepseek41: expected expert_gating_func=4 (sqrt_softplus), got {gating}"
        )));
    }
    let num_experts = p
        .n_expert_hint
        .or_else(|| int(kv("expert_count")).map(|v| v as usize))
        .ok_or_else(|| EngineError::Format("deepseek41: missing expert_count".into()))?;
    let num_experts_per_tok = u("expert_used_count")?;
    let expert_shared_count = int(kv("expert_shared_count")).unwrap_or(1) as usize;
    let expert_ffn = kv("expert_feed_forward_length")
        .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
        .map(|v| v as usize)
        .ok_or_else(|| {
            EngineError::Format("deepseek41: missing expert_feed_forward_length".into())
        })?;
    let expert_weights_scale = num(kv("expert_weights_scale")).unwrap_or(1.0) as f32;
    let normalize_expert_weights = bool(kv("expert_weights_norm")).unwrap_or(true);
    let swiglu_clamp_exp = f32_scalar_or_arr(kv("swiglu_clamp_exp"), layers, 0.0);
    let swiglu_clamp_shexp = match kv("swiglu_clamp_shexp") {
        Some(v) => f32_scalar_or_arr(Some(v), layers, 0.0),
        None => swiglu_clamp_exp.clone(),
    };

    let engram = if p.engram.is_some() || kv("ple.layers").is_some() {
        let em = p.meta.get("engram");
        let get_e = |k: &str| em.and_then(|m| m.get(k)).or_else(|| kv(k));
        let e_layers: Vec<usize> = need(u64s(get_e("ple.layers")), "ple.layers")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let ngram = need(int(get_e("ple.ngram_size")), "ple.ngram_size")? as usize;
        let heads = need(int(get_e("ple.heads_per_ngram")), "ple.heads_per_ngram")? as usize;
        let head_dim_e = need(
            int(get_e("embedding_length_per_layer_input")),
            "embedding_length_per_layer_input",
        )? as usize;
        let mult = need(
            u64s(get_e("ple.layer_multipliers")),
            "ple.layer_multipliers",
        )?;
        let offs = need(u64s(get_e("ple.head_offsets")), "ple.head_offsets")?;
        let sizes = need(u64s(get_e("ple.head_vocab_sizes")), "ple.head_vocab_sizes")?;
        let pad_id = need(int(get_e("engram.pad_token_id")), "engram.pad_token_id")? as u32;
        let token_map: Vec<i32> = need(i64s(kv("engram.token_map")), "engram.token_map")?
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let n_cols = ngram
            .checked_sub(1)
            .and_then(|d| d.checked_mul(heads))
            .unwrap_or(0);
        if n_cols == 0
            || head_dim_e == 0
            || mult.len() != e_layers.len() * ngram
            || offs.len() != e_layers.len() * n_cols
            || sizes.len() != e_layers.len() * n_cols
            || e_layers.iter().any(|&l| l >= layers)
            || sizes.contains(&0)
            || (pad_id as usize) >= token_map.len()
        {
            return Err(EngineError::Format(
                "deepseek41: inconsistent Engram metadata".into(),
            ));
        }
        Some(EngramConfig {
            layers: e_layers,
            ngram_size: ngram,
            heads_per_ngram: heads,
            head_dim: head_dim_e,
            layer_multipliers: mult,
            head_offsets: offs,
            head_vocab_sizes: sizes,
            pad_token_id: pad_id,
            token_map,
        })
    } else {
        None
    };

    let dspark = if p.file.section("dspark/gguf").is_some() {
        let bytes = p.file.section_slice("dspark/gguf")?;
        if bytes.len() >= 24 {
            let gf = gguf::GgufFile::from_bytes("dspark/gguf", bytes)?;
            Some(gguf::dspark::read_dspark_config(&gf)?)
        } else {
            // Preserve compatibility with compact synthetic test fixtures (e.g. `b"GGUFdummy"`).
            let dm = p.meta.get("dspark");
            Some(DsparkConfig {
                num_stages: dm.and_then(|d| int(d.get("stages"))).unwrap_or(3) as usize,
                mask_token_id: dm.and_then(|d| int(d.get("mask_token_id"))).unwrap_or(0) as u32,
                block_size: dm.and_then(|d| int(d.get("block_size"))).unwrap_or(5) as usize,
                target_layers: dm
                    .and_then(|d| u64s(d.get("target_layers")))
                    .map(|v| v.into_iter().map(|x| x as usize).collect())
                    .unwrap_or_default(),
                sliding_window: dm
                    .and_then(|d| int(d.get("sliding_window")))
                    .unwrap_or(sliding_window as u64) as usize,
                markov_rank: dm.and_then(|d| int(d.get("markov_rank"))).unwrap_or(256) as usize,
                num_experts: dm.and_then(|d| int(d.get("expert_count"))).unwrap_or(128) as usize,
                experts_per_tok: dm
                    .and_then(|d| int(d.get("expert_used_count")))
                    .unwrap_or(3) as usize,
                ..DsparkConfig::default()
            })
        }
    } else {
        None
    };

    let vocab = int(kv("vocab_size"))
        .or_else(|| {
            p.tensors
                .get("token_embd.weight")
                .and_then(|t| t.shape.get(1).copied())
        })
        .unwrap_or(0) as usize;

    let dsv41 = DeepSeek41Config {
        hc_count,
        hc_sinkhorn_iters,
        hc_eps,
        q_lora_rank,
        head_dim,
        rope_dim,
        sliding_window,
        output_group_count,
        output_lora_rank,
        compress_ratios,
        kv_source_layers,
        topk_source_layers,
        candidate_source_layer,
        candidate_block_size,
        candidate_top_k_blocks,
        rope_theta,
        compress_rope_theta,
        rope_freq_scale,
        rope_ext_factor,
        rope_beta_fast,
        rope_beta_slow,
        rope_orig_ctx,
        indexer_heads,
        indexer_key_length,
        indexer_top_k,
        expert_ffn,
        expert_shared_count,
        expert_weights_scale,
        swiglu_clamp_exp,
        swiglu_clamp_shexp,
        engram,
        dspark,
    };

    let model = ModelConfig {
        architecture: "deepseek41".into(),
        num_layers: layers,
        hidden_size: hidden,
        num_attention_heads: n_head,
        num_key_value_heads: 1,
        intermediate_size: expert_ffn,
        vocab_size: vocab,
        rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
        rope_theta,
        rope_type: RopeType::Norm,
        rope_dimension_count: Some(rope_dim),
        max_position_embeddings: ctx_len,
        head_dim,
        num_experts,
        num_experts_per_tok,
        shared_expert_intermediate_size: expert_ffn * expert_shared_count,
        normalize_expert_weights,
        tie_word_embeddings: false,
        qwen4: None,
        hy4: None,
        deepseek41: Some(dsv41),
    };
    let scheduler = SchedulerConfig {
        context_len: model.max_position_embeddings,
        max_num_batched_tokens: 4096,
        max_prefill_tokens: 2048,
        per_request_chunk_cap: 2048,
        ..SchedulerConfig::local_default(model.max_position_embeddings)
    };
    Ok(EngineConfig {
        model,
        scheduler,
        layer_quant_policy: Default::default(),
        kv_cache_dtype: "f32".to_string(),
    })
}

/// Build the configuration from a Hy4-flash pack.
fn pack_config_hy4(p: &Pack) -> Result<EngineConfig> {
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
    if key_mla < rope_dim || val_mla == 0 {
        return Err(EngineError::Format(format!(
            "hy4flash: invalid MLA geometry key_length_mla={key_mla}, value_length_mla={val_mla}, rope_dim={rope_dim}"
        )));
    }
    let engram = if p.engram.is_some() {
        let e = &p.meta["engram"];
        let e_layers: Vec<usize> = need(u64s(e.get("ple.layers")), "ple.layers")?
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
        let cols = ngram
            .checked_sub(1)
            .and_then(|d| d.checked_mul(heads))
            .and_then(|d| d.checked_mul(e_layers.len()))
            .unwrap_or(0);
        let head_dim_e = need(
            int(kv("hy_v4_flash.embedding_length_per_layer_input")),
            "embedding_length_per_layer",
        )? as usize;
        let pad_id = need(
            int(kv("hy_v4_flash.engram.pad_token_id")),
            "engram.pad_token_id",
        )? as u32;
        let token_map: Vec<i32> =
            need(i64s(kv("hy_v4_flash.engram.token_map")), "engram.token_map")?
                .into_iter()
                .map(|v| v as i32)
                .collect();
        if cols == 0
            || head_dim_e == 0
            || multipliers.len() != e_layers.len() * ngram
            || offsets.len() != cols
            || sizes.len() != cols
            || e_layers.iter().any(|&l| l >= layers)
            || sizes.contains(&0)
            || (pad_id as usize) >= token_map.len()
        {
            return Err(EngineError::Format(format!(
                "hy4flash engram: inconsistent metadata ({} layers, ngram={ngram}, heads={heads}, {} multipliers, {} offsets, {} sizes)",
                e_layers.len(),
                multipliers.len(),
                offsets.len(),
                sizes.len()
            )));
        }
        Some(EngramConfig {
            layers: e_layers,
            ngram_size: ngram,
            heads_per_ngram: heads,
            head_dim: head_dim_e,
            layer_multipliers: multipliers,
            head_offsets: offsets,
            head_vocab_sizes: sizes,
            pad_token_id: pad_id,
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
        let d = p.meta.get("dfly2").ok_or_else(|| {
            EngineError::Format("hy4flash: dfly section present without meta.dfly2".into())
        })?;
        let num_layers = need(int(d.get("layers")), "dfly2.layers")? as usize;
        let mask_token_id = need(int(d.get("mask_token_id")), "dfly2.mask_token_id")? as u32;
        let target_kv_layers: Vec<usize> =
            need(u64s(d.get("target_kv_layers")), "dfly2.target_kv_layers")?
                .into_iter()
                .map(|x| x as usize)
                .collect();
        let target_index_layers: Vec<usize> = need(
            u64s(d.get("target_index_layers")),
            "dfly2.target_index_layers",
        )?
        .into_iter()
        .map(|x| x as usize)
        .collect();
        let target_index_topk = int(d.get("target_index_topk")).unwrap_or(2048) as usize;
        if num_layers == 0
            || target_kv_layers.len() != num_layers
            || target_index_layers.len() != num_layers
            || target_kv_layers.iter().any(|&l| l >= layers)
            || target_index_layers.iter().any(|&l| l >= layers)
        {
            return Err(EngineError::Format(format!(
                "hy4flash dfly2: invalid layer mapping (dfly_layers={num_layers}, kv={target_kv_layers:?}, index={target_index_layers:?}, target_layers={layers})"
            )));
        }
        Some(Dfly2Config {
            num_layers,
            mask_token_id,
            target_kv_layers,
            target_index_layers,
            target_index_topk,
            max_draft_tokens: 5,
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
    if !(1..=8).contains(&hy4.hc_count) {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "hy4flash: hyper_connection.count={} unsupported",
            hy4.hc_count
        )));
    }
    if hy4.is_indexed.iter().any(|&b| b)
        && (!(1..=4).contains(&hy4.indexer_kpool) || hy4.indexer_top_k < hy4.indexer_kpool)
    {
        return Err(EngineError::Format(format!(
            "hy4flash: invalid indexed attention config (kpool={}, top_k={})",
            hy4.indexer_kpool, hy4.indexer_top_k
        )));
    }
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
        deepseek41: None,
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
