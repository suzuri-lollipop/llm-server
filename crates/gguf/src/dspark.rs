//! Clean-room loader for the DeepSeek-V4.1-Flash DSpark (`dflash`) 3-stage
//! block speculative drafter GGUF (embedded in `.basalt` `dspark/gguf` or passed
//! externally via `--dspark`).
//!
//! All loaded weights are stored under the `"dspark.*"` namespace on the active
//! [`ComputeBackend`], preserving native tensor quantization (`Q8_0`, `F32`,
//! `MXFP4`, etc.) including `Q8_0` mHC projections (`hc_{attn,ffn}_fn.weight`).

use bytes::Bytes;
use engine_core::{ComputeBackend, DsparkConfig, EngineError, QuantType, Result, WeightData};

use crate::file::GgufFile;
use crate::GgufValue;

pub const ARCH: &str = "dflash";

/// Default per-stage routing rank order for the 3×128 DeepSeek-V4.1-Flash DSpark
/// drafter (extracted from `deepseek41-dspark-3x128.prof`, most-routed first).
pub const DEFAULT_DSPARK_RANK: [[u8; 128]; 3] = [
    // Stage 0
    [
        97, 8, 19, 33, 85, 43, 36, 117, 68, 47, 67, 93, 92, 17, 72, 5, 95, 123, 3, 61, 2, 101, 121,
        110, 62, 27, 14, 65, 71, 24, 73, 70, 23, 63, 64, 115, 59, 34, 96, 109, 11, 124, 15, 79, 58,
        26, 39, 113, 66, 51, 99, 54, 77, 57, 13, 49, 100, 74, 35, 21, 88, 60, 4, 126, 20, 89, 106,
        46, 76, 98, 108, 6, 31, 87, 118, 75, 48, 112, 119, 111, 50, 83, 90, 22, 105, 38, 42, 102,
        52, 30, 78, 80, 82, 114, 125, 120, 53, 28, 0, 56, 55, 107, 16, 122, 86, 69, 7, 45, 9, 29,
        41, 104, 32, 37, 1, 10, 12, 18, 25, 40, 44, 81, 84, 91, 94, 103, 116, 127,
    ],
    // Stage 1
    [
        121, 98, 109, 61, 113, 126, 58, 78, 24, 56, 114, 82, 26, 79, 63, 62, 29, 100, 25, 52, 10,
        66, 76, 49, 89, 122, 115, 90, 32, 19, 28, 11, 45, 97, 27, 36, 1, 68, 22, 111, 53, 123, 21,
        39, 30, 77, 101, 41, 37, 107, 64, 110, 18, 31, 47, 80, 118, 102, 124, 23, 43, 125, 116, 42,
        55, 112, 60, 96, 120, 75, 12, 35, 20, 108, 51, 6, 7, 127, 57, 74, 70, 4, 44, 5, 103, 38,
        46, 71, 83, 3, 50, 95, 0, 2, 8, 9, 13, 14, 15, 16, 17, 33, 34, 40, 48, 54, 59, 65, 67, 69,
        72, 73, 81, 84, 85, 86, 87, 88, 91, 92, 93, 94, 99, 104, 105, 106, 117, 119,
    ],
    // Stage 2
    [
        19, 101, 58, 98, 97, 81, 17, 103, 127, 78, 6, 80, 9, 122, 16, 53, 12, 39, 120, 102, 111,
        27, 83, 82, 96, 84, 88, 14, 49, 15, 93, 51, 21, 20, 13, 114, 67, 87, 112, 77, 38, 118, 79,
        91, 47, 119, 110, 48, 94, 52, 69, 59, 1, 24, 54, 11, 35, 40, 46, 66, 0, 2, 3, 4, 5, 7, 8,
        10, 18, 22, 23, 25, 26, 28, 29, 30, 31, 32, 33, 34, 36, 37, 41, 42, 43, 44, 45, 50, 55, 56,
        57, 60, 61, 62, 63, 64, 65, 68, 70, 71, 72, 73, 74, 75, 76, 85, 86, 89, 90, 92, 95, 99,
        100, 104, 105, 106, 107, 108, 109, 113, 115, 116, 117, 121, 123, 124, 125, 126,
    ],
];

fn need<T>(v: Option<T>, key: &str) -> Result<T> {
    v.ok_or_else(|| EngineError::Format(format!("dspark: missing {ARCH}.{key}")))
}

fn u64s(v: Option<&GgufValue>) -> Option<Vec<u64>> {
    v?.as_array()?.iter().map(GgufValue::as_u64).collect()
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

/// Parse [`DsparkConfig`] from a `dflash` GGUF container (embedded or standalone).
pub fn read_dspark_config(gguf: &GgufFile) -> Result<DsparkConfig> {
    let arch = gguf
        .arch()
        .ok_or_else(|| EngineError::Format("dspark: missing general.architecture".into()))?;
    if arch != ARCH {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "dspark: expected general.architecture={ARCH:?}, got {arch:?}"
        )));
    }
    let ak = |k: &str| gguf.get(&format!("{ARCH}.{k}"));
    let u = |k: &str| -> Result<usize> {
        need(ak(k).and_then(GgufValue::as_u64).map(|v| v as usize), k)
    };
    let f = |k: &str| -> Result<f32> { need(ak(k).and_then(GgufValue::as_f32), k) };
    let b = |k: &str, default: bool| ak(k).and_then(GgufValue::as_bool).unwrap_or(default);

    let num_stages = u("block_count")?;
    if num_stages == 0 {
        return Err(EngineError::Format(
            "dspark: block_count must be > 0".into(),
        ));
    }
    let hidden_size = u("embedding_length")?;
    let ffn_size = ak("expert_feed_forward_length")
        .or_else(|| ak("feed_forward_length"))
        .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
        .map(|v| v as usize)
        .ok_or_else(|| {
            EngineError::Format(
                "dspark: missing feed_forward_length / expert_feed_forward_length".into(),
            )
        })?;
    let num_heads = u("attention.head_count")?;
    let n_kv = ak("attention.head_count_kv")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1) as usize;
    if n_kv != 1 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "dspark: expected single-KV MQA (head_count_kv=1), got {n_kv}"
        )));
    }
    let head_dim = u("attention.key_length")?;
    let val_dim = ak("attention.value_length")
        .and_then(GgufValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if val_dim != head_dim {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "dspark: key_length ({head_dim}) != value_length ({val_dim})"
        )));
    }
    let rope_dim = u("rope.dimension_count")?;
    let rope_theta = ak("rope.freq_base")
        .and_then(GgufValue::as_f32)
        .unwrap_or(10000.0);
    let rms_norm_eps = f("attention.layer_norm_rms_epsilon")?;
    let q_lora_rank = u("attention.q_lora_rank")?;
    let sliding_window = u("attention.sliding_window")?;
    let output_group_count = u("attention.output_group_count")?;
    let output_lora_rank = u("attention.output_lora_rank")?;
    if output_group_count == 0 || !num_heads.is_multiple_of(output_group_count) {
        return Err(EngineError::Format(format!(
            "dspark: head_count ({num_heads}) not divisible by output_group_count ({output_group_count})"
        )));
    }

    if let Some(ratios) = u64s(ak("attention.compress_ratios")) {
        if ratios.iter().any(|&r| r != 0) {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "dspark: expected all-zero compress_ratios, got {ratios:?}"
            )));
        }
    }

    let hc_count = u("hyper_connection.count")?;
    let hc_sinkhorn_iters = u("hyper_connection.sinkhorn_iterations")?;
    let hc_eps = f("hyper_connection.epsilon")?;
    if !b("hyper_connection.single_pass", true) {
        return Err(EngineError::UnsupportedArchitecture(
            "dspark: expected hyper_connection.single_pass=true".into(),
        ));
    }

    let gating = ak("expert_gating_func")
        .and_then(GgufValue::as_u64)
        .unwrap_or(4);
    if gating != 4 {
        return Err(EngineError::UnsupportedArchitecture(format!(
            "dspark: expected expert_gating_func=4 (sqrt_softplus), got {gating}"
        )));
    }
    let num_experts = u("expert_count")?;
    let experts_per_tok = u("expert_used_count")?;
    let expert_shared_count = ak("expert_shared_count")
        .and_then(GgufValue::as_u64)
        .unwrap_or(1) as usize;
    let expert_weights_scale = ak("expert_weights_scale")
        .and_then(GgufValue::as_f32)
        .unwrap_or(1.5);
    let normalize_expert_weights = b("expert_weights_norm", true);
    let swiglu_clamp_exp = f32_scalar_or_arr(ak("swiglu_clamp_exp"), num_stages, 0.0);
    let swiglu_clamp_shexp = match ak("swiglu_clamp_shexp") {
        Some(v) => f32_scalar_or_arr(Some(v), num_stages, 0.0),
        None => swiglu_clamp_exp.clone(),
    };

    let block_size = u("block_size")?;
    let target_layers: Vec<usize> = need(u64s(ak("target_layers")), "target_layers")?
        .into_iter()
        .map(|v| v as usize)
        .collect();
    if target_layers.is_empty() {
        return Err(EngineError::Format(
            "dspark: target_layers must be non-empty".into(),
        ));
    }
    let sample_from_anchor = b("sample_from_anchor", true);
    let has_confidence_head = b("has_confidence_head", true);
    let mask_token_id = gguf
        .get_u64("tokenizer.ggml.mask_token_id")
        .or_else(|| ak("mask_token_id").and_then(GgufValue::as_u64))
        .ok_or_else(|| EngineError::Format("dspark: missing tokenizer.ggml.mask_token_id".into()))?
        as u32;
    let markov_rank = ak("markov_rank")
        .and_then(GgufValue::as_u64)
        .map(|v| v as usize)
        .or_else(|| {
            gguf.tensor("markov_w1.weight")
                .or_else(|| gguf.tensor("markov_w1"))
                .and_then(|t| t.dims.first().copied())
                .map(|v| v as usize)
        })
        .unwrap_or(0);

    Ok(DsparkConfig {
        num_stages,
        hidden_size,
        ffn_size,
        num_heads,
        head_dim,
        rope_dim,
        rope_theta,
        rms_norm_eps,
        q_lora_rank,
        sliding_window,
        output_group_count,
        output_lora_rank,
        hc_count,
        hc_sinkhorn_iters,
        hc_eps,
        num_experts,
        experts_per_tok,
        expert_shared_count,
        expert_weights_scale,
        normalize_expert_weights,
        swiglu_clamp_exp,
        swiglu_clamp_shexp,
        block_size,
        target_layers,
        sample_from_anchor,
        has_confidence_head,
        mask_token_id,
        markov_rank,
    })
}

/// Build the per-stage boolean keep mask for routed experts (`draft_experts == 0` keeps all).
fn build_keep_mask(
    cfg: &DsparkConfig,
    draft_experts: usize,
    rank_override: Option<&[(usize, usize)]>,
) -> Vec<Vec<bool>> {
    let keep = if draft_experts == 0 || draft_experts >= cfg.num_experts {
        cfg.num_experts
    } else {
        draft_experts.max(cfg.experts_per_tok).min(cfg.num_experts)
    };
    if keep >= cfg.num_experts {
        return vec![vec![true; cfg.num_experts]; cfg.num_stages];
    }
    let mut kept = vec![vec![false; cfg.num_experts]; cfg.num_stages];
    let mut counts = vec![0usize; cfg.num_stages];

    if let Some(pairs) = rank_override {
        for &(stage, exp) in pairs {
            if stage < cfg.num_stages
                && exp < cfg.num_experts
                && counts[stage] < keep
                && !kept[stage][exp]
            {
                kept[stage][exp] = true;
                counts[stage] += 1;
            }
        }
    } else if cfg.num_stages == 3 && cfg.num_experts == 128 {
        for s in 0..3 {
            for &exp in DEFAULT_DSPARK_RANK[s].iter().take(keep) {
                let e = exp as usize;
                if !kept[s][e] {
                    kept[s][e] = true;
                    counts[s] += 1;
                }
            }
        }
    }

    // Deterministically top up any stage that didn't reach `keep` (e.g. synthetic test configs).
    for s in 0..cfg.num_stages {
        for flag in kept[s].iter_mut().take(cfg.num_experts) {
            if counts[s] >= keep {
                break;
            }
            if !*flag {
                *flag = true;
                counts[s] += 1;
            }
        }
    }
    kept
}

/// Load all DSpark weights from `gguf` into `backend` under `"dspark.*"`.
///
/// Keeps only the top `draft_experts` routed experts per stage (`0` = all) using
/// `rank_override` or [`DEFAULT_DSPARK_RANK`], baking `-1.0e30` into
/// `dspark.blk.{s}.exp_probs_b` for non-kept experts so `sqrt(softplus(z)) + b`
/// never routes to pruned experts. Returns `(tensors_loaded, bytes_uploaded)`.
pub fn load_dspark_weights(
    gguf: &GgufFile,
    cfg: &DsparkConfig,
    backend: &dyn ComputeBackend,
    draft_experts: usize,
    rank_override: Option<&[(usize, usize)]>,
) -> Result<(usize, u64)> {
    let kept = build_keep_mask(cfg, draft_experts, rank_override);
    let ones_scales: Bytes = Bytes::from(
        [1.0f32, 1.0, 1.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );

    let mut tensors_loaded = 0usize;
    let mut bytes_uploaded = 0u64;

    for t in &gguf.tensors {
        let stem = t
            .name
            .strip_suffix(".weight")
            .or_else(|| t.name.strip_suffix(".bias"))
            .unwrap_or(&t.name);

        let w = gguf.weight(t)?;

        // 3-D routed experts: slice ONLY kept experts for each stage.
        if stem.starts_with("blk.") && stem.ends_with("_exps") {
            if w.shape.len() != 3 {
                return Err(EngineError::Format(format!(
                    "dspark: expected 3-D expert tensor {}, got {:?}",
                    t.name, w.shape
                )));
            }
            let (n_e, rows, cols) = (w.shape[0], w.shape[1], w.shape[2]);
            let stage: usize = stem
                .split('.')
                .nth(1)
                .ok_or_else(|| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?
                .parse()
                .map_err(|_| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?;
            if stage >= cfg.num_stages {
                continue;
            }
            let proj = if stem.ends_with("ffn_down_exps") {
                "down"
            } else if stem.ends_with("ffn_up_exps") {
                "up"
            } else if stem.ends_with("ffn_gate_exps") {
                "gate"
            } else {
                return Err(EngineError::Format(format!(
                    "dspark: unknown expert tensor {}",
                    t.name
                )));
            };
            let flat = WeightData::new(vec![n_e * rows, cols], w.dtype, w.data.clone())?;
            for (e, &is_kept) in kept[stage]
                .iter()
                .enumerate()
                .take(n_e.min(cfg.num_experts))
            {
                if !is_kept {
                    continue;
                }
                let part = flat.rows(e * rows, (e + 1) * rows)?;
                bytes_uploaded += part.data.len() as u64;
                backend.load_weight(&format!("dspark.blk.{stage}.experts.{e}.{proj}"), part)?;
                tensors_loaded += 1;
                if proj == "gate" {
                    bytes_uploaded += ones_scales.len() as u64;
                    backend.load_weight(
                        &format!("dspark.blk.{stage}.experts.{e}.scales"),
                        WeightData::new(vec![4], QuantType::F32, ones_scales.clone())?,
                    )?;
                    tensors_loaded += 1;
                }
            }
            continue;
        }

        // Grouped low-rank output projection: split along outer rows into `G` groups.
        if stem.starts_with("blk.") && stem.ends_with(".attn_output_a") {
            let stage: usize = stem
                .split('.')
                .nth(1)
                .ok_or_else(|| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?
                .parse()
                .map_err(|_| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?;
            if stage >= cfg.num_stages {
                continue;
            }
            let g = cfg.output_group_count;
            let r_o = cfg.output_lora_rank;
            let d_g = *w.shape.last().unwrap_or(&0);
            let flat = WeightData::new(vec![g * r_o, d_g], w.dtype, w.data.clone())?;
            for gi in 0..g {
                let part = flat.rows(gi * r_o, (gi + 1) * r_o)?;
                bytes_uploaded += part.data.len() as u64;
                backend.load_weight(&format!("dspark.blk.{stage}.attn_output_a.g{gi}"), part)?;
                tensors_loaded += 1;
            }
            continue;
        }

        // Router expert bias: bake `-1e30` for pruned experts (so `sqrt(softplus(z)) + b` never picks them).
        if stem.starts_with("blk.") && stem.ends_with(".exp_probs_b") {
            let stage: usize = stem
                .split('.')
                .nth(1)
                .ok_or_else(|| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?
                .parse()
                .map_err(|_| EngineError::Format(format!("dspark: bad stage in {}", t.name)))?;
            if stage >= cfg.num_stages {
                continue;
            }
            let mut bias = crate::dequant::dequantize_weight(&w)?;
            for (e, bval) in bias.iter_mut().enumerate().take(cfg.num_experts) {
                if !kept[stage][e] {
                    *bval = -1.0e30f32;
                }
            }
            let bytes: Bytes = Bytes::from(
                bias.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            bytes_uploaded += bytes.len() as u64;
            backend.load_weight(
                &format!("dspark.blk.{stage}.exp_probs_b"),
                WeightData::new(vec![bias.len()], QuantType::F32, bytes)?,
            )?;
            tensors_loaded += 1;
            continue;
        }

        // Skip any stage beyond `num_stages`.
        if let Some(rest) = stem.strip_prefix("blk.") {
            if let Some(s_str) = rest.split('.').next() {
                if let Ok(stage) = s_str.parse::<usize>() {
                    if stage >= cfg.num_stages {
                        continue;
                    }
                }
            }
        }

        // Confidence head projection is stored as 1-D `[hidden + markov_rank]` in GGUF;
        // reshape to `[1, cols]` so `ComputeBackend::linear` runs it as a 1-row matvec.
        if stem == "conf_proj" {
            let shape = if w.shape.len() == 1 {
                vec![1, w.shape[0]]
            } else {
                w.shape.clone()
            };
            let w2 = WeightData::new(shape, w.dtype, w.data)?;
            bytes_uploaded += w2.data.len() as u64;
            backend.load_weight("dspark.conf_proj", w2)?;
            tensors_loaded += 1;
            continue;
        }

        // Small F32 control / norm / sink vectors must stay F32; all linear matrices
        // (including `hc_{attn,ffn}_fn` which may be `Q8_0` or `F32`) keep their native quant!
        let force_f32 = stem.ends_with(".hc_attn_base")
            || stem.ends_with(".hc_attn_scale")
            || stem.ends_with(".hc_ffn_base")
            || stem.ends_with(".hc_ffn_scale")
            || stem.ends_with(".attn_sinks")
            || stem.ends_with("_norm")
            || stem == "output_norm"
            || stem == "enc.output_norm";

        let dst_name = format!("dspark.{stem}");
        if force_f32 && w.dtype != QuantType::F32 {
            let f = crate::dequant::dequantize_weight(&w)?;
            let bytes: Bytes =
                Bytes::from(f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            bytes_uploaded += bytes.len() as u64;
            backend.load_weight(&dst_name, WeightData::new(w.shape, QuantType::F32, bytes)?)?;
        } else {
            bytes_uploaded += w.data.len() as u64;
            backend.load_weight(&dst_name, w)?;
        }
        tensors_loaded += 1;
    }

    backend.finish_loading()?;
    Ok((tensors_loaded, bytes_uploaded))
}
