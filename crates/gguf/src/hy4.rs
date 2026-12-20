//! `hy_v4_flash` (Hy4-flash) in GGUF: the hyper-parameters and the tensors,
//! as llama.cpp writes and reads them. The weight names are the GGUF tensor
//! names without `.weight` / `.bias` (`blk.3.attn_output`), the same names
//! the `.basalt` pack uses, so one model implementation serves both loaders.

use std::collections::HashMap;

use engine_core::{
    EngineConfig, EngineError, EngramConfig, Hy4Config, ModelConfig, QuantType, Result, RopeType,
    SchedulerConfig, WeightData,
};

use crate::file::GgufFile;
use crate::GgufValue;

pub const ARCH: &str = "hy_v4_flash";

fn need<T>(v: Option<T>, key: &str) -> Result<T> {
    v.ok_or_else(|| EngineError::Format(format!("{ARCH}: missing {ARCH}.{key}")))
}

fn u64s(v: Option<&GgufValue>) -> Option<Vec<u64>> {
    v?.as_array()?.iter().map(GgufValue::as_u64).collect()
}

fn i64s(v: Option<&GgufValue>) -> Option<Vec<i64>> {
    v?.as_array()?.iter().map(GgufValue::as_i64).collect()
}

fn bools(v: Option<&GgufValue>) -> Option<Vec<bool>> {
    v?.as_array()?.iter().map(GgufValue::as_bool).collect()
}

/// The model configuration of a `hy_v4_flash` GGUF header.
pub fn read_config(file: &GgufFile) -> Result<EngineConfig> {
    let ak = |k: &str| file.arch_key(k);
    let u = |k: &str| -> Result<usize> {
        need(ak(k).and_then(GgufValue::as_u64).map(|v| v as usize), k)
    };
    let f = |k: &str| -> Result<f32> { need(ak(k).and_then(GgufValue::as_f32), k) };
    let b = |k: &str, default: bool| ak(k).and_then(GgufValue::as_bool).unwrap_or(default);
    let layers = u("block_count")?;
    let head_counts: Vec<usize> = need(u64s(ak("attention.head_count")), "attention.head_count")?
        .into_iter()
        .map(|h| h as usize)
        .collect();
    let is_swa = need(
        bools(ak("attention.sliding_window_pattern")),
        "attention.sliding_window_pattern",
    )?;
    let is_indexed = need(
        bools(ak("attention.indexer.types")),
        "attention.indexer.types",
    )?;
    if head_counts.len() != layers || is_swa.len() != layers || is_indexed.len() != layers {
        return Err(EngineError::Format(format!(
            "{ARCH}: {layers} layers but head_count {}, window pattern {}, indexer types {}",
            head_counts.len(),
            is_swa.len(),
            is_indexed.len()
        )));
    }
    let kv_lora = u("attention.kv_lora_rank")?;
    let key_mla = u("attention.key_length_mla")?;
    let rope_dim = u("rope.dimension_count")?;
    let n_shared = ak("expert_shared_count")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1) as usize;
    let n_ff_exp = u("expert_feed_forward_length")?;
    let clamp = ak("swiglu_clamp_exp")
        .and_then(GgufValue::as_f32)
        .unwrap_or(0.0);
    let gating = ak("expert_gating_func")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1);
    let router_sigmoid = match gating {
        1 => false,
        2 => true,
        other => {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "{ARCH}: expert gating func {other}"
            )));
        }
    };
    let engram = if ak("ple.layers").is_some() {
        let e_layers: Vec<usize> = need(u64s(ak("ple.layers")), "ple.layers")?
            .into_iter()
            .map(|l| l as usize)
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
    let hy4 = Hy4Config {
        hc_count: u("hyper_connection.count")?,
        hc_eps: f("hyper_connection.epsilon")?,
        hc_magnitude: f("hyper_connection.magnitude")?,
        q_lora_rank: u("attention.q_lora_rank")?,
        kv_lora_rank: kv_lora,
        key_length_mla: key_mla,
        value_length_mla: u("attention.value_length_mla")?,
        rope_dim,
        head_counts: head_counts.clone(),
        is_swa: is_swa.clone(),
        is_indexed: is_indexed.clone(),
        sliding_window: u("attention.sliding_window")?,
        rope_theta: f("rope.freq_base")?,
        rope_theta_swa: f("rope.freq_base_swa")?,
        indexer_heads: u("attention.indexer.head_count")?,
        indexer_key_length: u("attention.indexer.key_length")?,
        indexer_kpool: u("attention.indexer.kpool")?,
        indexer_top_k: u("attention.indexer.top_k")?,
        indexer_select_tail: b("attention.indexer.kpool_select_tail", true),
        expert_latent: ak("expert_latent_length")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0) as usize,
        expert_ffn: n_ff_exp,
        router_sigmoid,
        expert_weights_scale: ak("expert_weights_scale")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1.0),
        swiglu_clamp: clamp,
        engram,
        dense_layers: ak("leading_dense_block_count")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0) as usize,
        dfly2: None,
        mrope_sections: ak("rope.dimension_sections")
            .and_then(GgufValue::as_array)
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
            "{ARCH}: hyper_connection.count={} unsupported",
            hy4.hc_count
        )));
    }
    if hy4.key_length_mla < hy4.rope_dim || hy4.value_length_mla == 0 {
        return Err(EngineError::Format(format!(
            "{ARCH}: invalid MLA geometry (key_length_mla={}, value_length_mla={}, rope_dim={})",
            hy4.key_length_mla, hy4.value_length_mla, hy4.rope_dim
        )));
    }
    if hy4.is_indexed.iter().any(|&b| b)
        && (!(1..=4).contains(&hy4.indexer_kpool) || hy4.indexer_top_k < hy4.indexer_kpool)
    {
        return Err(EngineError::Format(format!(
            "{ARCH}: invalid indexed attention config (kpool={}, top_k={})",
            hy4.indexer_kpool, hy4.indexer_top_k
        )));
    }
    let max_heads = head_counts.iter().copied().max().unwrap_or(1);
    let model = ModelConfig {
        architecture: ARCH.into(),
        num_layers: layers,
        hidden_size: u("embedding_length")?,
        num_attention_heads: max_heads,
        num_key_value_heads: 1,
        intermediate_size: u("feed_forward_length")?,
        vocab_size: file
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .map(|a| a.len())
            .unwrap_or(0),
        rms_norm_eps: f("attention.layer_norm_rms_epsilon")?,
        rope_theta: hy4.rope_theta,
        rope_type: RopeType::Norm,
        rope_dimension_count: Some(rope_dim),
        max_position_embeddings: ak("context_length")
            .and_then(GgufValue::as_u64)
            .unwrap_or(4096) as usize,
        head_dim: kv_lora + rope_dim,
        num_experts: u("expert_count")?,
        num_experts_per_tok: u("expert_used_count")?,
        shared_expert_intermediate_size: n_ff_exp * n_shared,
        normalize_expert_weights: b("expert_weights_norm", true),
        tie_word_embeddings: false,
        qwen4: None,
        hy4: Some(hy4),
        deepseek41: None,
    };
    let scheduler = SchedulerConfig {
        context_len: model.max_position_embeddings,
        ..SchedulerConfig::local_default(model.max_position_embeddings)
    };
    Ok(EngineConfig {
        model,
        scheduler,
        layer_quant_policy: HashMap::new(),
        kv_cache_dtype: "auto".to_string(),
    })
}

/// A tensor's engine weight name(s): the GGUF name without its suffix; the
/// 3-D MLA projections become one 2-D weight per head and the expert tensors
/// one weight per expert and projection.
pub fn weight_names(
    t: &crate::TensorInfo,
    _cfg: &ModelConfig,
) -> Result<Vec<(String, Vec<usize>)>> {
    let name = t.name.as_str();
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    let d = &t.dims;
    let is_expert = name.starts_with("blk.") && name.ends_with("_exps.weight");
    if is_expert {
        if d.len() != 3 {
            return Err(EngineError::Format(format!(
                "{name}: expected 3D _exps tensor, got {:?}",
                d
            )));
        }
        let (latent, ffn, n_e) = (d[0] as usize, d[1] as usize, d[2] as usize);
        let layer: usize = stem
            .split('.')
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| EngineError::Format(format!("{name}: cannot read the layer")))?;
        let (proj, rows, cols) = if stem.ends_with("ffn_down_exps") {
            ("down", latent, ffn)
        } else if stem.ends_with("ffn_up_exps") {
            ("up", ffn, latent)
        } else if stem.ends_with("ffn_gate_exps") {
            ("gate", ffn, latent)
        } else {
            return Err(EngineError::Format(format!(
                "{name}: unknown expert tensor"
            )));
        };
        return Ok((0..n_e)
            .flat_map(|e| {
                [
                    (format!("blk.{layer}.experts.{e}.{proj}"), vec![rows, cols]),
                    (format!("blk.{layer}.experts.{e}.scales"), vec![4]),
                ]
            })
            .collect());
    }
    if d.len() == 3 && (stem.ends_with("attn_k_b") || stem.ends_with("attn_v_b")) {
        let (d0, d1, n_head) = (d[0] as usize, d[1] as usize, d[2] as usize);
        let mut out = vec![(stem.to_string(), vec![n_head * d1, d0])];
        out.extend((0..n_head).map(|h| (format!("{stem}.h{h}"), vec![d1, d0])));
        return Ok(out);
    }
    let shape = if d.len() >= 2 {
        vec![d[1] as usize, d[0] as usize]
    } else {
        vec![d[0] as usize]
    };
    let mut out = vec![(stem.to_string(), shape)];
    if stem.ends_with("hc_attn_base") || stem.ends_with("hc_ffn_base") {
        let hc = d[0] as usize / 2;
        out.push((format!("{stem}.pre"), vec![hc]));
        out.push((format!("{stem}.post"), vec![hc]));
    }
    Ok(out)
}

/// Load one tensor of a `hy_v4_flash` file into the backend.
pub fn load_tensor(
    file: &GgufFile,
    t: &crate::TensorInfo,
    cfg: &ModelConfig,
    backend: &dyn engine_core::ComputeBackend,
) -> Result<usize> {
    let w = file.weight(t)?;
    let names = weight_names(t, cfg)?;
    let mut n = 0;
    let stem = t.name.trim_end_matches(".weight").trim_end_matches(".bias");
    if stem.ends_with("_exps") {
        if w.shape.len() != 3 {
            return Err(EngineError::Format(format!(
                "{}: expected 3D _exps tensor, got {:?}",
                t.name, w.shape
            )));
        }
        // ggml dims {inner, outer, experts}: the row-major weight is
        // [experts, outer, inner] and every expert's [outer, inner] block
        // is contiguous (gate / up: [ffn, latent]; down: [latent, ffn])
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
            .ok_or_else(|| EngineError::Format(format!("{}: cannot read the layer", t.name)))?;
        let flat = WeightData::new(vec![n_e * rows, cols], w.dtype, w.data.clone())?;
        for e in 0..n_e {
            let part = flat.rows(e * rows, (e + 1) * rows)?;
            backend.load_weight(&format!("blk.{layer}.experts.{e}.{proj}"), part)?;
            n += 1;
        }
        // a GGUF expert carries no per-matrix scale (NVFP4 packs do)
        let ones: Vec<u8> = [1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        for e in 0..n_e {
            backend.load_weight(
                &format!("blk.{layer}.experts.{e}.scales"),
                WeightData::new(vec![4], QuantType::F32, bytes::Bytes::from(ones.clone()))?,
            )?;
            n += 1;
        }
        return Ok(n);
    }
    if w.shape.len() == 3 && (stem.ends_with("attn_k_b") || stem.ends_with("attn_v_b")) {
        // the row-major weight is [heads, middle, innermost]
        let (heads, mid, inner) = (w.shape[0], w.shape[1], w.shape[2]);
        let bpb_unit = w.dtype.bytes_per_block().ok_or_else(|| {
            EngineError::Format(format!("{}: unsupported dtype {}", t.name, w.dtype))
        })?;
        let bs = w.dtype.block_size();
        if !inner.is_multiple_of(bs) {
            return Err(EngineError::Format(format!(
                "{}: inner dim {inner} not divisible by block size {bs}",
                t.name
            )));
        }
        let bpb = bpb_unit * (inner / bs);
        let block = mid * bpb;
        // the whole tensor as [heads * middle, innermost] rows (fused kernels)
        backend.load_weight(
            stem,
            WeightData::new(vec![heads * mid, inner], w.dtype, w.data.clone())?,
        )?;
        n += 1;
        for h in 0..heads {
            let data = w.data.slice(h * block..(h + 1) * block);
            backend.load_weight(
                &format!("{stem}.h{h}"),
                WeightData::new(vec![mid, inner], w.dtype, data)?,
            )?;
            n += 1;
        }
        return Ok(n);
    }
    for (name, shape) in &names {
        if name.ends_with(".pre") || name.ends_with(".post") {
            let hc = shape[0];
            let bpb_unit = w.dtype.bytes_per_block().ok_or_else(|| {
                EngineError::Format(format!("{}: unsupported dtype {}", t.name, w.dtype))
            })?;
            let half = hc * bpb_unit;
            let start = if name.ends_with(".post") { half } else { 0 };
            if start + half > w.data.len() {
                return Err(EngineError::Format(format!(
                    "{}: buffer too small for pre/post split",
                    t.name
                )));
            }
            let data = w.data.slice(start..start + half);
            backend.load_weight(name, WeightData::new(shape.clone(), w.dtype, data)?)?;
        } else {
            backend.load_weight(
                name,
                WeightData::new(shape.clone(), w.dtype, w.data.clone())?,
            )?;
        }
        n += 1;
    }
    Ok(n)
}
