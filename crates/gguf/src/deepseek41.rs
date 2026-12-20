//! `deepseek41` (DeepSeek-V4.1-Flash) GGUF loader: hyper-parameters and tensors
//! matching the clean-room IR spec in `docs/ir/05-deepseek41.md`.
//!
//! Weight names are the GGUF tensor names without `.weight` / `.bias`
//! (`blk.3.attn_output_b`, `output_norm`), with two structural splits:
//! - 3-D expert tensors `blk.{l}.ffn_{gate,up,down}_exps` -> `blk.{l}.experts.{e}.{gate,up,down}`
//!   plus a unit `blk.{l}.experts.{e}.scales` vector (`[1.0; 4]`).
//! - Grouped low-rank output projection `blk.{l}.attn_output_a` (`[d_g, r_o, G]` or `[d_g, G*r_o]`)
//!   -> `blk.{l}.attn_output_a.g{g}` (`[r_o, d_g]`) for `g = 0..G`.

use std::collections::HashMap;

use engine_core::{
    DeepSeek41Config, EngineConfig, EngineError, EngramConfig, ModelConfig, QuantType, Result,
    RopeType, SchedulerConfig, WeightData,
};

use crate::file::GgufFile;
use crate::GgufValue;

pub const ARCH: &str = "deepseek41";

pub fn is_deepseek41_arch(arch: &str) -> bool {
    matches!(arch, "deepseek41" | "deepseek4" | "deepseek_v41")
}

fn blk_layer_index(stem: &str) -> Option<usize> {
    stem.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn need<T>(v: Option<T>, key: &str) -> Result<T> {
    v.ok_or_else(|| EngineError::Format(format!("{ARCH}: missing {ARCH}.{key}")))
}

fn u64s(v: Option<&GgufValue>) -> Option<Vec<u64>> {
    v?.as_array()?.iter().map(GgufValue::as_u64).collect()
}

fn i64s(v: Option<&GgufValue>) -> Option<Vec<i64>> {
    v?.as_array()?.iter().map(GgufValue::as_i64).collect()
}

fn f32_scalar_or_arr(v: Option<&GgufValue>, n: usize, default: f32) -> Vec<f32> {
    match v {
        Some(val) => {
            if let Some(x) = val.as_f32() {
                vec![x; n]
            } else if let Some(arr) = val.as_array() {
                let mut out: Vec<f32> = arr.iter().map(|e| e.as_f32().unwrap_or(default)).collect();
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

/// Read the `deepseek41` model configuration from shard 0's GGUF metadata.
pub fn read_config(file: &GgufFile) -> Result<EngineConfig> {
    let ak = |k: &str| file.arch_key(k);
    let u = |k: &str| -> Result<usize> {
        need(ak(k).and_then(GgufValue::as_u64).map(|v| v as usize), k)
    };
    let f = |k: &str| -> Result<f32> { need(ak(k).and_then(GgufValue::as_f32), k) };
    let b = |k: &str, default: bool| ak(k).and_then(GgufValue::as_bool).unwrap_or(default);

    let layers = u("block_count")?;
    let hidden = u("embedding_length")?;
    let n_head = u("attention.head_count")?;
    let n_kv = ak("attention.head_count_kv")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1) as usize;
    if n_kv != 1 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "{ARCH}: expected single-KV MQA (head_count_kv=1), got {n_kv}"
        )));
    }
    let head_dim = u("attention.key_length")?;
    let val_dim = ak("attention.value_length")
        .and_then(GgufValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if val_dim != head_dim {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "{ARCH}: key_length ({head_dim}) != value_length ({val_dim})"
        )));
    }
    let rope_dim = u("rope.dimension_count")?;
    let q_lora_rank = u("attention.q_lora_rank")?;
    let sliding_window = u("attention.sliding_window")?;
    let output_group_count = u("attention.output_group_count")?;
    let output_lora_rank = u("attention.output_lora_rank")?;
    if output_group_count == 0 || !n_head.is_multiple_of(output_group_count) {
        return Err(EngineError::Format(format!(
            "{ARCH}: head_count ({n_head}) must be divisible by output_group_count ({output_group_count})"
        )));
    }

    let compress_ratios: Vec<usize> = need(
        u64s(ak("attention.compress_ratios")),
        "attention.compress_ratios",
    )?
    .into_iter()
    .take(layers)
    .map(|v| v as usize)
    .collect();
    if compress_ratios.len() != layers {
        return Err(EngineError::Format(format!(
            "{ARCH}: attention.compress_ratios has {} entries for {layers} layers",
            compress_ratios.len()
        )));
    }

    let kv_src_list: Vec<usize> = need(
        u64s(ak("attention.kv_source_layers")),
        "attention.kv_source_layers",
    )?
    .into_iter()
    .map(|v| v as usize)
    .collect();
    let idx_src_list: Vec<usize> = need(
        u64s(ak("attention.indexer.source_layers")),
        "attention.indexer.source_layers",
    )?
    .into_iter()
    .map(|v| v as usize)
    .collect();
    for &l in kv_src_list.iter().chain(idx_src_list.iter()) {
        if l >= layers {
            return Err(EngineError::Format(format!(
                "{ARCH}: kv/indexer source layer {l} >= block_count ({layers})"
            )));
        }
    }

    let mut kv_source_layers = vec![None; layers];
    let mut topk_source_layers = vec![None; layers];
    let mut last_kv: Option<usize> = None;
    let mut last_idx: Option<usize> = None;
    for l in 0..layers {
        let ratio = compress_ratios[l];
        let is_kv = kv_src_list.contains(&l);
        let is_idx = idx_src_list.contains(&l);
        if (is_kv || is_idx) && ratio == 0 {
            return Err(EngineError::Format(format!(
                "{ARCH}: source layer {l} has compress ratio 0"
            )));
        }
        if is_kv {
            last_kv = Some(l);
        }
        if is_idx {
            last_idx = Some(l);
        }
        if ratio == 0 {
            continue;
        }
        let (Some(lk), Some(li)) = (last_kv, last_idx) else {
            return Err(EngineError::Format(format!(
                "{ARCH}: layer {l} has ratio {ratio} without prior kv/indexer source"
            )));
        };
        if ratio > 2 || li < lk || compress_ratios[lk] != ratio || compress_ratios[li] != ratio {
            return Err(EngineError::Format(format!(
                "{ARCH}: layer {l} ratio {ratio} mismatches kv/indexer source ({lk}, {li})"
            )));
        }
        kv_source_layers[l] = Some(lk);
        topk_source_layers[l] = Some(li);
    }

    let candidate_source_layer = ak("attention.indexer.candidate_source_layer")
        .and_then(GgufValue::as_i64)
        .filter(|&v| v >= 0)
        .map(|v| v as usize);
    let (candidate_block_size, candidate_top_k_blocks) = if let Some(cs) = candidate_source_layer {
        let bs = u("attention.indexer.candidate_block_size")?;
        let topk_b = u("attention.indexer.candidate_top_k_blocks")?;
        if cs >= layers || topk_source_layers[cs] != Some(cs) || bs == 0 || topk_b == 0 {
            return Err(EngineError::Format(format!(
                "{ARCH}: invalid candidate_source_layer={cs} (bs={bs}, topk_blocks={topk_b})"
            )));
        }
        (bs, topk_b)
    } else {
        (0, 0)
    };

    let indexer_heads = u("attention.indexer.head_count")?;
    let indexer_key_length = u("attention.indexer.key_length")?;
    let indexer_top_k = u("attention.indexer.top_k")?;
    if indexer_top_k == 0 {
        return Err(EngineError::Format(format!(
            "{ARCH}: attention.indexer.top_k must be > 0"
        )));
    }

    let hc_count = u("hyper_connection.count")?;
    let hc_sinkhorn_iters = u("hyper_connection.sinkhorn_iterations")?;
    let hc_eps = f("hyper_connection.epsilon")?;
    if hc_count == 0 || hc_count > 8 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "{ARCH}: hyper_connection.count={hc_count} unsupported"
        )));
    }

    let ctx_len = ak("context_length")
        .and_then(GgufValue::as_u64)
        .unwrap_or(4096) as usize;
    let rope_theta = f("rope.freq_base")?;
    let compress_rope_theta = ak("attention.compress_rope_freq_base")
        .and_then(GgufValue::as_f32)
        .unwrap_or(rope_theta);
    let scaling_type = ak("rope.scaling.type")
        .and_then(GgufValue::as_str)
        .unwrap_or("none");
    let (rope_freq_scale, rope_ext_factor, rope_beta_fast, rope_beta_slow, rope_orig_ctx) =
        if scaling_type.eq_ignore_ascii_case("yarn") {
            let factor = ak("rope.scaling.factor")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1.0);
            let ext_raw = ak("rope.scaling.yarn_ext_factor")
                .and_then(GgufValue::as_f32)
                .unwrap_or(-1.0);
            let ext = if ext_raw < 0.0 { 1.0 } else { ext_raw };
            let beta_fast = ak("rope.scaling.yarn_beta_fast")
                .and_then(GgufValue::as_f32)
                .unwrap_or(32.0);
            let beta_slow = ak("rope.scaling.yarn_beta_slow")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1.0);
            let orig_ctx = ak("rope.scaling.original_context_length")
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .unwrap_or(ctx_len);
            (1.0 / factor.max(1e-6), ext, beta_fast, beta_slow, orig_ctx)
        } else {
            let factor = ak("rope.scaling.factor")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1.0);
            (1.0 / factor.max(1e-6), 0.0, 32.0, 1.0, ctx_len)
        };

    let gating = ak("expert_gating_func")
        .and_then(GgufValue::as_u64)
        .unwrap_or(4);
    if gating != 4 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "{ARCH}: expected expert_gating_func=4 (sqrt_softplus), got {gating}"
        )));
    }
    let num_experts = u("expert_count")?;
    let num_experts_per_tok = u("expert_used_count")?;
    let expert_shared_count = ak("expert_shared_count")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1) as usize;
    // expert_feed_forward_length may be scalar or per-layer array
    let expert_ffn = ak("expert_feed_forward_length")
        .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
        .map(|v| v as usize)
        .ok_or_else(|| {
            EngineError::Format(format!("{ARCH}: missing {ARCH}.expert_feed_forward_length"))
        })?;
    let expert_weights_scale = ak("expert_weights_scale")
        .and_then(GgufValue::as_f32)
        .unwrap_or(1.0);
    let normalize_expert_weights = b("expert_weights_norm", true);
    let swiglu_clamp_exp = f32_scalar_or_arr(ak("swiglu_clamp_exp"), layers, 0.0);
    let swiglu_clamp_shexp = match ak("swiglu_clamp_shexp") {
        Some(v) => f32_scalar_or_arr(Some(v), layers, 0.0),
        None => swiglu_clamp_exp.clone(),
    };

    let engram = if ak("ple.layers").is_some() {
        let e_layers: Vec<usize> = need(u64s(ak("ple.layers")), "ple.layers")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let ngram = u("ple.ngram_size")?;
        let heads = u("ple.heads_per_ngram")?;
        let head_dim_e = u("embedding_length_per_layer_input")?;
        let mult = need(u64s(ak("ple.layer_multipliers")), "ple.layer_multipliers")?;
        let offs = need(u64s(ak("ple.head_offsets")), "ple.head_offsets")?;
        let sizes = need(u64s(ak("ple.head_vocab_sizes")), "ple.head_vocab_sizes")?;
        let pad_id = need(
            ak("engram.pad_token_id").and_then(GgufValue::as_u64),
            "engram.pad_token_id",
        )? as u32;
        let token_map: Vec<i32> = need(i64s(ak("engram.token_map")), "engram.token_map")?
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
            return Err(EngineError::Format(format!(
                "{ARCH}: inconsistent Engram metadata"
            )));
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
        dspark: None,
    };

    let vocab_size = file
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_array)
        .map(|a| a.len())
        .or_else(|| {
            file.tensor("token_embd.weight")
                .or_else(|| file.tensor("token_embd"))
                .and_then(|t| t.dims.get(1).copied())
                .map(|v| v as usize)
        })
        .unwrap_or(0);

    let model = ModelConfig {
        architecture: ARCH.into(),
        num_layers: layers,
        hidden_size: hidden,
        num_attention_heads: n_head,
        num_key_value_heads: 1,
        intermediate_size: expert_ffn,
        vocab_size,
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
        ..crate::loader::default_scheduler_config(&model)
    };
    Ok(EngineConfig {
        model,
        scheduler,
        layer_quant_policy: HashMap::new(),
        kv_cache_dtype: "f32".to_string(),
    })
}

/// Engine weight names produced by one `deepseek41` GGUF tensor.
pub fn weight_names(t: &crate::TensorInfo, cfg: &ModelConfig) -> Result<Vec<(String, Vec<usize>)>> {
    let name = t.name.as_str();
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    // Skip trailing NextN/MTP blocks (e.g. blk.40..=42) beyond trunk `num_layers`.
    if let Some(layer) = blk_layer_index(stem) {
        if layer >= cfg.num_layers {
            return Ok(Vec::new());
        }
    }
    let d = &t.dims;
    if name.starts_with("blk.") && name.ends_with("_exps.weight") {
        let (in_dim, out_dim, n_e) = (d[0] as usize, d[1] as usize, d[2] as usize);
        let layer: usize = stem
            .split('.')
            .nth(1)
            .unwrap_or("0")
            .parse()
            .map_err(|_| EngineError::Format(format!("{name}: bad layer index")))?;
        let proj = if stem.ends_with("ffn_down_exps") {
            "down"
        } else if stem.ends_with("ffn_up_exps") {
            "up"
        } else if stem.ends_with("ffn_gate_exps") {
            "gate"
        } else {
            return Err(EngineError::Format(format!(
                "{name}: unknown expert tensor"
            )));
        };
        let mut out = Vec::with_capacity(n_e * 2);
        for e in 0..n_e {
            out.push((
                format!("blk.{layer}.experts.{e}.{proj}"),
                vec![out_dim, in_dim],
            ));
            if proj == "gate" {
                out.push((format!("blk.{layer}.experts.{e}.scales"), vec![4]));
            }
        }
        return Ok(out);
    }
    if stem.ends_with(".attn_output_a") {
        let d41 = cfg.deepseek41.as_ref().ok_or_else(|| {
            EngineError::Format("deepseek41 config missing during weight_names".into())
        })?;
        let g = d41.output_group_count;
        let r_o = d41.output_lora_rank;
        let d_g = d[0] as usize;
        return Ok((0..g)
            .map(|gi| (format!("{stem}.g{gi}"), vec![r_o, d_g]))
            .collect());
    }
    let shape = match d.len() {
        1 => vec![d[0] as usize],
        2 => vec![d[1] as usize, d[0] as usize],
        3 => vec![d[2] as usize, d[1] as usize, d[0] as usize],
        _ => d.iter().rev().map(|&v| v as usize).collect(),
    };
    Ok(vec![(stem.to_string(), shape)])
}

/// Load one `deepseek41` GGUF tensor into `backend` (zero-copy mmap slices).
pub fn load_tensor(
    file: &GgufFile,
    t: &crate::TensorInfo,
    cfg: &ModelConfig,
    backend: &dyn engine_core::ComputeBackend,
) -> Result<usize> {
    let stem = t
        .name
        .strip_suffix(".weight")
        .or_else(|| t.name.strip_suffix(".bias"))
        .unwrap_or(&t.name);
    // Skip trailing NextN/MTP blocks (e.g. blk.40..=42) beyond trunk `num_layers`.
    if let Some(layer) = blk_layer_index(stem) {
        if layer >= cfg.num_layers {
            return Ok(0);
        }
    }
    // DeepSeek-V4.1 GGUF Engram table stored as GGML type 43 is MXFP8 (33 B / 32 elem),
    // not Hy4 scalar E4M3 (1 B / elem).
    if stem == "per_layer_token_embd" && t.ggml_type.to_u32() == 43 && t.dims.len() == 2 {
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(EngineError::Format(format!(
                "{}: MXFP8 Engram cols {cols} must be a positive multiple of 32",
                t.name
            )));
        }
        let byte_len = rows * (cols / 32) * 33;
        let raw = file.raw_slice(t.offset, byte_len)?;
        let w = WeightData::new(vec![rows, cols], QuantType::Mxfp8, raw)?;
        backend.load_weight(stem, w)?;
        return Ok(1);
    }
    let w = file.weight(t)?;
    let mut n = 0;

    if stem.starts_with("blk.") && stem.ends_with("_exps") {
        if w.shape.len() != 3 {
            return Err(EngineError::Format(format!(
                "{}: expected 3D _exps tensor, got {:?}",
                t.name, w.shape
            )));
        }
        let (n_e, rows, cols) = (w.shape[0], w.shape[1], w.shape[2]);
        let proj = if stem.ends_with("ffn_down_exps") {
            "down"
        } else if stem.ends_with("ffn_up_exps") {
            "up"
        } else {
            "gate"
        };
        let layer: usize = stem
            .split('.')
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| EngineError::Format(format!("{}: cannot read layer", t.name)))?;
        let flat = WeightData::new(vec![n_e * rows, cols], w.dtype, w.data.clone())?;
        for e in 0..n_e {
            let part = flat.rows(e * rows, (e + 1) * rows)?;
            backend.load_weight(&format!("blk.{layer}.experts.{e}.{proj}"), part)?;
            n += 1;
        }
        if proj == "gate" {
            let ones: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
            let ones_b = bytes::Bytes::from(ones);
            for e in 0..n_e {
                backend.load_weight(
                    &format!("blk.{layer}.experts.{e}.scales"),
                    WeightData::new(vec![4], QuantType::F32, ones_b.clone())?,
                )?;
                n += 1;
            }
        }
        return Ok(n);
    }

    if stem.ends_with(".attn_output_a") {
        let d41 = cfg.deepseek41.as_ref().ok_or_else(|| {
            EngineError::Format("deepseek41 config missing during load_tensor".into())
        })?;
        let g = d41.output_group_count;
        let r_o = d41.output_lora_rank;
        let d_g = *w.shape.last().unwrap_or(&0);
        let flat = WeightData::new(vec![g * r_o, d_g], w.dtype, w.data.clone())?;
        for gi in 0..g {
            let part = flat.rows(gi * r_o, (gi + 1) * r_o)?;
            backend.load_weight(&format!("{stem}.g{gi}"), part)?;
            n += 1;
        }
        return Ok(n);
    }

    let force_f32 = stem.ends_with(".engram_gate")
        || stem.ends_with(".hc_attn_base")
        || stem.ends_with(".hc_attn_scale")
        || stem.ends_with(".hc_ffn_base")
        || stem.ends_with(".hc_ffn_scale")
        || stem.ends_with(".attn_sinks")
        || stem.ends_with(".exp_probs_b")
        || stem.ends_with(".exp_probs_b_vl")
        || stem.ends_with("_norm")
        || stem.ends_with(".k_norm");
    if force_f32 && w.dtype != QuantType::F32 {
        let f = crate::dequant::dequantize_weight(&w)?;
        let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
        backend.load_weight(
            stem,
            WeightData::new(w.shape, QuantType::F32, bytes::Bytes::from(bytes))?,
        )?;
    } else {
        backend.load_weight(stem, w)?;
    }
    Ok(1)
}
