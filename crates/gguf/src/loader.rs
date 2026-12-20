//! GGUF -> engine glue: hyper-parameters, canonical tensor names, tokenizer
//! metadata and the actual weight upload into a `ComputeBackend`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine_core::{
    ComputeBackend, EngineConfig, EngineError, ModelConfig, PleConfig, QuantType, Qwen4Config,
    Result, RopeType, SchedulerConfig, WeightData,
};

use crate::file::{GgufFile, GgufValue};

/// Read the `qwen4exp` hyper-parameters across all GGUF shards.
fn read_qwen4_config(shards: &[GgufFile], num_layers: usize) -> Result<Qwen4Config> {
    let file = &shards[0];
    let ak = |name: &str| file.arch_key(name);
    let u = |name: &str| -> Result<usize> {
        ak(name)
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| EngineError::Format(format!("qwen4exp: missing {name}")))
    };
    let u64s = |name: &str| -> Vec<u64> {
        ak(name)
            .and_then(GgufValue::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default()
    };
    let compress: Vec<u64> = u64s("attention.compress_ratios");
    let qsa_compress_ratios: Vec<usize> = compress.iter().map(|&c| c as usize).collect();
    let qsa_idx_heads = ak("attention.indexer.head_count")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0) as usize;
    let qsa_idx_dim = ak("attention.indexer.key_length")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0) as usize;
    let qsa_top_k = if qsa_compress_ratios.iter().any(|&c| c > 0) {
        let top_k = ak("attention.indexer.top_k")
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| {
                EngineError::Format(
                    "qwen4exp: sparse attention without attention.indexer.top_k".into(),
                )
            })? as usize;
        if top_k == 0 {
            return Err(EngineError::Format(
                "qwen4exp: attention.indexer.top_k must be nonzero for sparse attention".into(),
            ));
        }
        if qsa_idx_heads == 0 || qsa_idx_dim == 0 {
            return Err(EngineError::Format(
                "qwen4exp: sparse attention requires nonzero attention.indexer.head_count and key_length".into(),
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
    if ssm_num_k_heads == 0 || ssm_num_v_heads % ssm_num_k_heads != 0 {
        return Err(EngineError::Format(format!(
            "qwen4exp: {ssm_num_v_heads} linear-attention value heads must be a multiple of the {ssm_num_k_heads} key heads"
        )));
    }
    if ssm_d_state * ssm_num_v_heads != ssm_d_inner {
        return Err(EngineError::Format(
            "qwen4exp: ssm.inner_size must equal state_size * time_step_rank".into(),
        ));
    }
    let nextn = ak("nextn_predict_layers")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0) as usize;
    let n_all = shards
        .iter()
        .flat_map(|s| &s.tensors)
        .filter(|t| t.name.starts_with("blk."))
        .filter_map(|t| t.name[4..].split('.').next())
        .filter_map(|d| d.parse::<usize>().ok())
        .max()
        .map(|m| m + 1)
        .unwrap_or(num_layers + nextn);
    let interval = ak("full_attention_interval")
        .and_then(GgufValue::as_u64)
        .unwrap_or(4) as usize;
    let mut is_recurrent = vec![false; num_layers];
    if let Some(arr) = ak("attention.recurrent_layers").and_then(GgufValue::as_array) {
        for (i, v) in arr.iter().take(num_layers).enumerate() {
            is_recurrent[i] = v.as_u64().unwrap_or(0) != 0;
        }
    } else {
        for (i, r) in is_recurrent.iter_mut().enumerate() {
            // interval 0: every layer is linear attention
            *r = interval == 0 || (i + 1) % interval != 0;
        }
    }
    let ple_layers: Vec<u64> = u64s("ple.layers");
    let ple = if ple_layers.is_empty() {
        None
    } else {
        let layers_usize: Vec<usize> = ple_layers.iter().map(|&l| l as usize).collect();
        if layers_usize.iter().any(|&l| l >= num_layers) {
            return Err(EngineError::Format(format!(
                "qwen4exp: ple.layers {:?} exceeds num_layers {num_layers}",
                layers_usize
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
        let layer_multipliers = u64s("ple.layer_multipliers");
        let head_offsets = u64s("ple.head_offsets");
        let head_vocab_sizes = u64s("ple.head_vocab_sizes");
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
        let ple_head_dim = u("embedding_length_per_layer_input")?;
        if ple_head_dim == 0 {
            return Err(EngineError::Format(
                "qwen4exp: embedding_length_per_layer_input must be nonzero when PLE is present"
                    .into(),
            ));
        }
        Some(PleConfig {
            layers: layers_usize,
            ngram_size,
            heads_per_ngram,
            conv_kernel,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
            eos_token_id: ak("ple.eos_token_id")
                .and_then(GgufValue::as_u64)
                .unwrap_or(2) as u32,
            head_dim: ple_head_dim,
        })
    };
    let mtp_block = nextn > 0 || n_all > num_layers;
    Ok(Qwen4Config {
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
    })
}

/// Tensors of blocks beyond the trunk (the qwen4exp MTP block): loaded when
/// `qwen4.mtp_block` is set (unless `LK_NO_MTP=1`); any blocks beyond the
/// single MTP layer are skipped, as are unused indexer weights on the MTP block
/// (which runs dense attention over a compact local ring).
fn is_trunk_excluded(name: &str, cfg: &EngineConfig) -> bool {
    let Some(q4) = cfg.model.qwen4.as_ref() else {
        return false;
    };
    let load_mtp = q4.mtp_block && std::env::var_os("LK_NO_MTP").is_none();
    let limit = cfg.model.num_layers + usize::from(load_mtp);
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer_s, tail)) = rest.split_once('.') else {
        return false;
    };
    let Ok(l) = layer_s.parse::<usize>() else {
        return false;
    };
    if l >= limit {
        return true;
    }
    load_mtp && l == cfg.model.num_layers && tail.starts_with("indexer.")
}

/// Trunk layer count of a `qwen4exp` file: `block_count` counts the in-file
/// MTP block, which is not part of the trunk.
fn qwen4_trunk_layers(file: &GgufFile, block_count: usize) -> usize {
    let nextn = file
        .arch_key("nextn_predict_layers")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0) as usize;
    block_count.saturating_sub(nextn).max(1)
}

/// Split the merged Qwen4 tensors into canonical parts. Returns `None` for
/// tensors that are not merged.
///
/// * `blk.l.attn_q` (attention layers): `[q_h | gate_h]` interleaved per
///   head -> `self_attn.q_proj` / `self_attn.gate_proj` (row gather, f32).
/// * `blk.l.attn_qkv_gate` (linear layers): `[wqkv | wqkv_gate]` ->
///   `linear_attn.qkv_proj` / `linear_attn.gate_proj` (zero-copy rows).
/// * `blk.l.ssm_beta_alpha`: `[beta | alpha]` (zero-copy rows).
///
/// `hc_*_down_inject` stays merged (`hc_*.down_inject`): one projection
/// feeds both the low-rank input and the inject weights.
fn split_qwen4_tensor(
    file: &GgufFile,
    t: &crate::TensorInfo,
    cfg: &EngineConfig,
) -> Result<Option<Vec<(String, WeightData)>>> {
    if cfg.model.qwen4.is_none() {
        return Ok(None);
    }
    let q4 = cfg.model.qwen4.as_ref().unwrap();
    let w = file.weight(t)?;
    if w.shape.len() < 2 {
        return Ok(None);
    }
    let (rows, cols) = (w.shape[0], w.shape[1]);
    let base = t.name.trim_end_matches(".weight").trim_end_matches(".bias");
    let Some(rest) = base.strip_prefix("blk.") else {
        return Ok(None);
    };
    let Some((layer_s, tail)) = rest.split_once('.') else {
        return Ok(None);
    };
    let Ok(layer) = layer_s.parse::<usize>() else {
        return Ok(None);
    };
    let max_layer = cfg.model.num_layers + usize::from(q4.mtp_block);
    if layer >= max_layer {
        return Ok(None);
    }
    let lp = format!("model.layers.{layer}");
    // Some converters write `ple_conv1d` as 3-D `[kernel, 1, hc_dim]` in
    // file order; the engine reads `[channels, taps]`, the same memory.
    if tail == "ple_conv1d" && w.shape.len() == 3 && w.shape[1] == 1 {
        return Ok(Some(vec![(
            format!("{lp}.ple.conv1d"),
            WeightData::new(vec![w.shape[0], w.shape[2]], w.dtype, w.data.clone())?,
        )]));
    }
    let part =
        |w: &WeightData, start: usize, end: usize| -> Result<WeightData> { w.rows(start, end) };
    let out = match tail {
        "attn_q" if !q4.is_recurrent(layer) => {
            // per-head interleave [q_h | gate_h], dh = head_dim; the head
            // blocks are whole rows, so the split is a packed byte copy
            // (no dequantization) and the parts keep their dtype
            let dh = cfg.model.head_dim();
            let exp_q = cfg.model.num_attention_heads * dh;
            if dh == 0 || exp_q == 0 {
                return Err(EngineError::Format(
                    "attn_q split: zero head_dim or num_attention_heads".into(),
                ));
            }
            if rows == exp_q {
                return Ok(None);
            }
            if rows != 2 * exp_q {
                return Err(EngineError::Format(format!(
                    "blk.{layer}.attn_q: rows {rows} is neither {exp_q} nor {}",
                    2 * exp_q
                )));
            }
            let heads = rows / (2 * dh);
            let bs = w.dtype.block_size();
            let bpb = w.dtype.bytes_per_block().unwrap_or(0);
            let row_bytes = if bpb > 0 { (cols / bs) * bpb } else { cols * 4 };
            let src = &w.data[..rows * row_bytes];
            let mut q = Vec::with_capacity(heads * dh * row_bytes);
            let mut g = Vec::with_capacity(heads * dh * row_bytes);
            for h in 0..heads {
                let rq = h * 2 * dh;
                q.extend_from_slice(&src[rq * row_bytes..(rq + dh) * row_bytes]);
                g.extend_from_slice(&src[(rq + dh) * row_bytes..(rq + 2 * dh) * row_bytes]);
            }
            let bytes = |v: Vec<u8>| bytes::Bytes::from(v);
            vec![
                (
                    format!("{lp}.self_attn.q_proj"),
                    WeightData::new(vec![heads * dh, cols], w.dtype, bytes(q))?,
                ),
                (
                    format!("{lp}.self_attn.gate_proj"),
                    WeightData::new(vec![heads * dh, cols], w.dtype, bytes(g))?,
                ),
            ]
        }
        "attn_qkv_gate" => {
            let h = q4.ssm_num_v_heads;
            let n_qkv = q4.ssm_num_k_heads * q4.ssm_d_state * 2 + h * q4.ssm_d_state;
            if rows <= n_qkv {
                return Ok(None);
            }
            vec![
                (format!("{lp}.linear_attn.qkv_proj"), part(&w, 0, n_qkv)?),
                (
                    format!("{lp}.linear_attn.gate_proj"),
                    part(&w, n_qkv, rows)?,
                ),
            ]
        }
        "ssm_beta_alpha" => {
            let h = q4.ssm_num_v_heads;
            if h == 0 || rows <= h {
                return Err(EngineError::Format(format!(
                    "blk.{layer}.ssm_beta_alpha: rows {rows} must exceed ssm_num_v_heads {h}"
                )));
            }
            vec![
                (format!("{lp}.linear_attn.beta_proj"), part(&w, 0, h)?),
                (format!("{lp}.linear_attn.alpha_proj"), part(&w, h, rows)?),
            ]
        }
        // the merged [down | inject] rows stay one weight: the mixer does a
        // single projection and splits the output columns
        _ => return Ok(None),
    };
    Ok(Some(out))
}

/// Architectures whose GGUF q/k weights are pre-permuted so that the
/// "interleaved pairs" (NORM) rotation is the correct one. Everything else uses
/// rotate-half (NEOX). Mirrors the reference implementation's arch table; the
/// logit-equivalence test against real files guards this list.
const NORM_ROPE_ARCHS: &[&str] = &[
    "llama",
    "llada",
    "llama4",
    "deci",
    "baichuan",
    "internlm2",
    "minicpm",
    "xverse",
    "command_r",
    "cohere2",
    "cohere2moe",
    "olmo",
    "arctic",
    "deepseek",
    "deepseek2",
    "deepseek4",
    "deepseek41",
    "granite",
    "granite_moe",
    "chameleon",
    "smollm3",
    "ernie4_5",
    "ernie4_5_moe",
    "mistral",
    "mistral3",
    "mixtral",
    "nanbeige",
    "llama_ebed",
    "maincoder",
];

pub fn rope_type_for_arch(arch: &str) -> RopeType {
    if NORM_ROPE_ARCHS.contains(&arch) {
        RopeType::Norm
    } else {
        RopeType::NeoX
    }
}

/// Tokenizer description carried in the GGUF metadata.
#[derive(Clone, Debug, Default)]
pub struct TokenizerMeta {
    pub model: String,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub pre: Option<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub chat_template: Option<String>,
}

/// Everything learned from the header of one GGUF file (or split set).
pub struct GgufModelInfo {
    /// The path that was passed (any shard of a split set).
    pub path: PathBuf,
    /// Every shard in `split.no` order; one entry when unsplit.
    pub shard_paths: Vec<PathBuf>,
    pub arch: String,
    pub config: EngineConfig,
    pub tokenizer: TokenizerMeta,
    /// Canonical weight name -> (gguf tensor name, quant type).
    pub weights: HashMap<String, (String, QuantType)>,
    pub num_expert_tensors_split: usize,
}

/// Read the model hyper-parameters of a single GGUF file.
pub fn read_model_config(file: &GgufFile) -> Result<ModelConfig> {
    read_model_config_shards(std::slice::from_ref(file))
}

/// Read the model hyper-parameters across all shards of a (possibly split) GGUF.
pub fn read_model_config_shards(shards: &[GgufFile]) -> Result<ModelConfig> {
    let file = shards
        .first()
        .ok_or_else(|| EngineError::Format("empty GGUF shard list".into()))?;
    let arch = file
        .arch()
        .ok_or_else(|| EngineError::Format("missing general.architecture".into()))?
        .to_string();
    if arch == crate::hy4::ARCH {
        return Ok(crate::hy4::read_config(file)?.model);
    }
    if crate::deepseek41::is_deepseek41_arch(&arch) {
        return Ok(crate::deepseek41::read_config(file)?.model);
    }
    let ak = |name: &str| file.arch_key(name);
    let u = |name: &str, default: usize| -> Result<usize> {
        match ak(name).and_then(GgufValue::as_u64) {
            Some(v) => Ok(v as usize),
            None => Ok(default),
        }
    };
    let f = |name: &str, default: f32| ak(name).and_then(GgufValue::as_f32).unwrap_or(default);

    let mut num_layers = u("block_count", 0)?;
    if num_layers == 0 {
        return Err(EngineError::Format(format!(
            "{arch}: missing {arch}.block_count"
        )));
    }
    // qwen4exp counts the in-file MTP block in block_count; the trunk is shorter.
    if arch == "qwen4exp" {
        num_layers = qwen4_trunk_layers(file, num_layers);
    }
    let hidden_size = u("embedding_length", 0)?;
    if hidden_size == 0 {
        return Err(EngineError::Format(format!(
            "{arch}: missing {arch}.embedding_length"
        )));
    }
    let num_attention_heads = u("attention.head_count", 0)?;
    if num_attention_heads == 0 {
        return Err(EngineError::Format(format!(
            "{arch}: missing attention.head_count"
        )));
    }
    let num_key_value_heads = u("attention.head_count_kv", num_attention_heads)?;
    let vocab_size = match u("vocab_size", 0)? {
        0 => file
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .map(|a| a.len())
            .unwrap_or(0),
        v => v,
    };
    let num_experts = u("expert_count", 0)?;
    let expert_ffn = u("expert_feed_forward_length", 0)?;
    let shared_ffn = u("expert_shared_feed_forward_length", 0)?;
    let intermediate_size = match u("feed_forward_length", 0)? {
        0 if num_experts > 0 => expert_ffn,
        0 => {
            return Err(EngineError::Format(format!(
                "{arch}: missing feed_forward_length"
            )))
        }
        v => v,
    };
    let head_dim = u("attention.key_length", 0)?;
    let rope_scaling = ak("rope.scaling.type")
        .and_then(GgufValue::as_str)
        .unwrap_or("none");
    if rope_scaling != "none" {
        return Err(EngineError::Format(format!(
            "{arch}: rope scaling '{rope_scaling}' is not supported (only plain RoPE)"
        )));
    }
    // Qwen4 (`qwen4exp`): hyper-connections, hybrid linear/full attention,
    // PLE n-gram embeddings, optional in-file MTP block.
    let qwen4 = if arch == "qwen4exp" {
        Some(read_qwen4_config(shards, num_layers)?)
    } else {
        None
    };
    let has_output = shards
        .iter()
        .any(|s| s.tensor("output.weight").is_some() || s.tensor("output").is_some());
    // HF `norm_topk_prob`: false for Qwen2-MoE, true for the rest; an explicit
    // `{arch}.expert_weights_norm` key wins when present.
    let normalize_expert_weights = ak("expert_weights_norm")
        .map(|v| v.as_u64().map(|b| b != 0).unwrap_or(true))
        .unwrap_or_else(|| arch != "qwen2moe");
    Ok(ModelConfig {
        architecture: arch.clone(),
        num_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        intermediate_size,
        vocab_size,
        rms_norm_eps: f("attention.layer_norm_rms_epsilon", 1e-5),
        rope_theta: f("rope.freq_base", 10000.0),
        rope_type: rope_type_for_arch(&arch),
        rope_dimension_count: ak("rope.dimension_count")
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize),
        max_position_embeddings: u("context_length", 2048)?,
        head_dim,
        num_experts,
        num_experts_per_tok: u("expert_used_count", 0)?,
        shared_expert_intermediate_size: shared_ffn,
        normalize_expert_weights,
        tie_word_embeddings: !has_output,
        qwen4,
        hy4: None,
        deepseek41: None,
    })
}

/// Read tokenizer metadata (nothing format-specific beyond GGUF keys).
pub fn read_tokenizer_meta(file: &GgufFile) -> TokenizerMeta {
    let strings = |k: &str| -> Vec<String> {
        file.get(k)
            .and_then(GgufValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let chat_template = match file.get("tokenizer.chat_template") {
        Some(GgufValue::String(s)) => Some(s.clone()),
        Some(GgufValue::Array(a)) => a.iter().find_map(|v| match v {
            GgufValue::String(s) => Some(s.clone()),
            GgufValue::Array(inner) => inner.iter().find_map(|x| x.as_str().map(str::to_string)),
            _ => None,
        }),
        _ => None,
    };
    TokenizerMeta {
        model: file
            .get_str("tokenizer.ggml.model")
            .unwrap_or("")
            .to_string(),
        tokens: strings("tokenizer.ggml.tokens"),
        scores: file
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_f32()).collect())
            .unwrap_or_default(),
        token_types: file
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|x| x as i32))
                    .collect()
            })
            .unwrap_or_default(),
        merges: strings("tokenizer.ggml.merges"),
        pre: file.get_str("tokenizer.ggml.pre").map(str::to_string),
        bos_token_id: file
            .get_u64("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32),
        eos_token_id: file
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
        pad_token_id: file
            .get_u64("tokenizer.ggml.pad_token_id")
            .map(|v| v as u32),
        add_bos: file
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_u64)
            .map(|v| v != 0)
            .unwrap_or(false),
        add_eos: file
            .get("tokenizer.ggml.add_eos_token")
            .and_then(GgufValue::as_u64)
            .map(|v| v != 0)
            .unwrap_or(false),
        chat_template,
    }
}

/// Default scheduler budgets for a model of this size.
pub fn default_scheduler_config(model: &ModelConfig) -> SchedulerConfig {
    let block_size = 16;
    let ctx = model.max_position_embeddings;
    let mut cfg = SchedulerConfig::local_default(ctx);
    cfg.block_size = block_size;
    // 512 blocks of 16 tokens = 8K cells per layer: enough for serving,
    // small enough to allocate on a 24 GB card (a 1M-context model would
    // otherwise reserve 8192 blocks per layer); `--kv-blocks` overrides
    cfg.num_kv_blocks = (ctx / block_size).clamp(64, 512) * 2;
    cfg.max_num_seqs = 32;
    cfg
}

/// Map a GGUF tensor name to the engine's canonical (HF-style) name.
///
/// Returns `None` for tensors the engine does not need (e.g. `rope_freqs`,
/// attention biases). 3-D expert tensors are expanded into one entry per
/// expert when `num_experts > 0`; the caller passes the tensor info so the
/// split can be validated.
pub fn map_tensor_name(arch: &str, gguf_name: &str, num_experts: usize) -> Option<MappedTensor> {
    let _ = arch;
    // Legacy files carry HF-style ".weight"/".bias" suffixes.
    let gguf_name = gguf_name
        .strip_suffix(".weight")
        .or_else(|| gguf_name.strip_suffix(".bias"))
        .unwrap_or(gguf_name);
    if let Some(rest) = gguf_name.strip_prefix("blk.") {
        let (layer, tail) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let p = format!("model.layers.{layer}");
        let name = |s: &str| Some(MappedTensor::Simple(format!("{p}.{s}")));
        return match tail {
            "attn_norm" => name("input_layernorm"),
            "attn_q" => name("self_attn.q_proj"),
            "attn_k" => name("self_attn.k_proj"),
            "attn_v" => name("self_attn.v_proj"),
            "attn_q_norm" => name("self_attn.q_norm"),
            "attn_k_norm" => name("self_attn.k_norm"),
            "attn_v_norm" => name("self_attn.v_norm"),
            "attn_output" => name("self_attn.o_proj"),
            "ffn_norm" => name("post_attention_layernorm"),
            "ffn_gate" => name("mlp.gate_proj"),
            "ffn_up" => name("mlp.up_proj"),
            "ffn_down" => name("mlp.down_proj"),
            "ffn_gate_inp" => name("mlp.gate"),
            "ffn_gate_exps" => Some(MappedTensor::Experts {
                layer,
                proj: "gate_proj",
                num_experts,
            }),
            "ffn_up_exps" => Some(MappedTensor::Experts {
                layer,
                proj: "up_proj",
                num_experts,
            }),
            "ffn_down_exps" => Some(MappedTensor::Experts {
                layer,
                proj: "down_proj",
                num_experts,
            }),
            "ffn_gate_shexp" => name("mlp.shared_expert.gate_proj"),
            "ffn_up_shexp" => name("mlp.shared_expert.up_proj"),
            "ffn_down_shexp" => name("mlp.shared_expert.down_proj"),
            "ffn_gate_inp_shexp" => name("mlp.shared_expert_gate"),
            "attn_qkv_gate" => name("self_attn.qkv_gate"),
            "attn_qkv" => name("self_attn.qkv_proj"),
            "attn_gate" => name("self_attn.gate_proj"),
            "ssm_beta_alpha" => Some(MappedTensor::Simple(format!("{p}.linear_attn.beta_alpha"))),
            "ssm_beta" => Some(MappedTensor::Simple(format!("{p}.linear_attn.beta_proj"))),
            "ssm_alpha" => Some(MappedTensor::Simple(format!("{p}.linear_attn.alpha_proj"))),
            "ssm_a" => Some(MappedTensor::Simple(format!("{p}.linear_attn.a_log"))),
            "ssm_dt" => Some(MappedTensor::Simple(format!("{p}.linear_attn.dt_bias"))),
            "ssm_conv1d" => Some(MappedTensor::Simple(format!("{p}.linear_attn.conv1d"))),
            "ssm_norm" => Some(MappedTensor::Simple(format!("{p}.linear_attn.norm"))),
            "ssm_out" => Some(MappedTensor::Simple(format!("{p}.linear_attn.out_proj"))),
            "hc_attn_norm" => Some(MappedTensor::Simple(format!("{p}.hc_attn.norm"))),
            "hc_attn_up" => Some(MappedTensor::Simple(format!("{p}.hc_attn.up"))),
            "hc_attn_down_inject" => Some(MappedTensor::Simple(format!("{p}.hc_attn.down_inject"))),
            "hc_attn_down" => Some(MappedTensor::Simple(format!("{p}.hc_attn.down"))),
            "hc_attn_inject" => Some(MappedTensor::Simple(format!("{p}.hc_attn.inject"))),
            "hc_ffn_norm" => Some(MappedTensor::Simple(format!("{p}.hc_ffn.norm"))),
            "hc_ffn_up" => Some(MappedTensor::Simple(format!("{p}.hc_ffn.up"))),
            "hc_ffn_down_inject" => Some(MappedTensor::Simple(format!("{p}.hc_ffn.down_inject"))),
            "hc_ffn_down" => Some(MappedTensor::Simple(format!("{p}.hc_ffn.down"))),
            "hc_ffn_inject" => Some(MappedTensor::Simple(format!("{p}.hc_ffn.inject"))),
            "ple_key" => Some(MappedTensor::Simple(format!("{p}.ple.key_proj"))),
            "ple_value" => Some(MappedTensor::Simple(format!("{p}.ple.value_proj"))),
            "ple_norm_key" => Some(MappedTensor::Simple(format!("{p}.ple.norm_key"))),
            "ple_norm_query" => Some(MappedTensor::Simple(format!("{p}.ple.norm_query"))),
            "ple_norm_conv" => Some(MappedTensor::Simple(format!("{p}.ple.norm_conv"))),
            "ple_conv1d" => Some(MappedTensor::Simple(format!("{p}.ple.conv1d"))),
            "indexer.q_proj" => name("self_attn.indexer.q_proj"),
            "indexer.k_proj" => name("self_attn.indexer.k_proj"),
            "indexer.q_norm" => name("self_attn.indexer.q_norm"),
            "indexer.k_norm" => name("self_attn.indexer.k_norm"),
            "nextn.eh_proj" => name("nextn.eh_proj"),
            "nextn.enorm" => name("nextn.enorm"),
            "nextn.hnorm" => name("nextn.hnorm"),
            "nextn.hc_head_norm" => name("nextn.hc_head.norm"),
            "nextn.hc_head_down" => name("nextn.hc_head.down"),
            "nextn.hc_head_up" => name("nextn.hc_head.up"),
            _ => None,
        };
    }
    match gguf_name {
        "token_embd" => Some(MappedTensor::Simple("model.embed_tokens".into())),
        "output_norm" => Some(MappedTensor::Simple("model.norm".into())),
        "output" => Some(MappedTensor::Simple("lm_head".into())),
        "output_hc_norm" => Some(MappedTensor::Simple("model.hc_head.norm".into())),
        "output_hc_up" => Some(MappedTensor::Simple("model.hc_head.up".into())),
        "output_hc_down" => Some(MappedTensor::Simple("model.hc_head.down".into())),
        "per_layer_token_embd" => Some(MappedTensor::Simple("model.ple_table".into())),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappedTensor {
    Simple(String),
    Experts {
        layer: usize,
        proj: &'static str,
        num_experts: usize,
    },
}

/// Loader for GGUF files.
pub struct GgufLoader {
    pub path: PathBuf,
}

impl GgufLoader {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    /// Parse the headers and resolve every tensor's canonical name. A split
    /// GGUF (`split.count > 1`) is read from all of its shards.
    pub fn inspect(&self) -> Result<GgufModelInfo> {
        let shards = crate::file::open_shards(&self.path)?;
        let file = &shards[0];
        let model = read_model_config_shards(&shards)?;
        let arch = model.architecture.clone();
        if arch == crate::hy4::ARCH {
            return inspect_hy4(&self.path, &shards);
        }
        if crate::deepseek41::is_deepseek41_arch(&arch) {
            return inspect_deepseek41(&shards);
        }
        let scheduler = default_scheduler_config(&model);
        let mut config = EngineConfig::new(model, scheduler);
        config.kv_cache_dtype = "auto".into();
        let tokenizer = read_tokenizer_meta(file);
        let mut weights = HashMap::new();
        let mut split = 0usize;
        for file in &shards {
            for t in &file.tensors {
                match map_tensor_name(&arch, &t.name, config.model.num_experts) {
                    Some(MappedTensor::Simple(name)) => {
                        let qt = t.quant_type().ok_or_else(|| {
                            EngineError::Format(format!(
                                "{}: unsupported tensor type {}",
                                t.name,
                                t.ggml_type.name()
                            ))
                        })?;
                        weights.insert(name, (t.name.clone(), qt));
                    }
                    Some(MappedTensor::Experts {
                        layer,
                        proj,
                        num_experts,
                    }) => {
                        let qt = t.quant_type().ok_or_else(|| {
                            EngineError::Format(format!(
                                "{}: unsupported tensor type {}",
                                t.name,
                                t.ggml_type.name()
                            ))
                        })?;
                        if t.dims.len() != 3 {
                            return Err(EngineError::Format(format!(
                                "{}: expert tensor must be 3-D, got {:?}",
                                t.name, t.dims
                            )));
                        }
                        if t.dims[2] as usize != num_experts {
                            return Err(EngineError::Format(format!(
                                "{}: holds {} experts but the header says {num_experts}",
                                t.name, t.dims[2]
                            )));
                        }
                        for e in 0..num_experts {
                            weights.insert(
                                format!("model.layers.{layer}.mlp.experts.{e}.{proj}"),
                                (t.name.clone(), qt),
                            );
                        }
                        split += 1;
                    }
                    None => {}
                }
            }
        }
        Ok(GgufModelInfo {
            path: self.path.clone(),
            shard_paths: shards.iter().map(|s| s.path.clone()).collect(),
            arch,
            config,
            tokenizer,
            weights,
            num_expert_tensors_split: split,
        })
    }

    /// Upload all weights into `backend`. Returns the number of weights stored.
    pub fn load(&self, _info: &GgufModelInfo, backend: &dyn ComputeBackend) -> Result<usize> {
        let shards = crate::file::open_shards(&self.path)?;
        let mut n = 0;
        for file in &shards {
            if _info.arch == crate::hy4::ARCH {
                for t in &file.tensors {
                    n += crate::hy4::load_tensor(file, t, &_info.config.model, backend)?;
                }
                continue;
            }
            if crate::deepseek41::is_deepseek41_arch(&_info.arch) {
                for t in &file.tensors {
                    n += crate::deepseek41::load_tensor(file, t, &_info.config.model, backend)?;
                }
                continue;
            }
            for t in &file.tensors {
                if is_trunk_excluded(&t.name, &_info.config) {
                    continue;
                }
                // Qwen4 merged tensors: split into the engine's canonical parts.
                if let Some(parts) = split_qwen4_tensor(file, t, &_info.config)? {
                    for (name, w) in parts {
                        backend.load_weight(&name, w)?;
                        n += 1;
                    }
                    continue;
                }
                match map_tensor_name(&_info.arch, &t.name, _info.config.model.num_experts) {
                    Some(MappedTensor::Simple(name)) => {
                        backend.load_weight(&name, file.weight(t)?)?;
                        n += 1;
                    }
                    Some(MappedTensor::Experts {
                        layer,
                        proj,
                        num_experts,
                    }) => {
                        // 3-D [experts, ffn, hidden] (expert-major) -> one 2-D
                        // weight per expert, zero-copy slices of the mmap
                        let w = file.weight(t)?;
                        if backend.load_expert_group(
                            &format!("model.layers.{layer}.mlp.experts"),
                            proj,
                            &w,
                        )? {
                            n += num_experts;
                            continue;
                        }
                        if w.shape.len() != 3 {
                            return Err(EngineError::Format(format!(
                                "{}: expected a 3-D expert tensor",
                                t.name
                            )));
                        }
                        let (n_e, ffn, hidden) = (w.shape[0], w.shape[1], w.shape[2]);
                        let flat =
                            WeightData::new(vec![n_e * ffn, hidden], w.dtype, w.data.clone())?;
                        for e in 0..num_experts.min(n_e) {
                            let part = flat.rows(e * ffn, (e + 1) * ffn)?;
                            backend.load_weight(
                                &format!("model.layers.{layer}.mlp.experts.{e}.{proj}"),
                                part,
                            )?;
                            n += 1;
                        }
                    }
                    None => {}
                }
            }
        }
        backend.finish_loading()?;
        Ok(n)
    }

    /// Inspect + load in one go.
    pub fn load_into(&self, backend: &dyn ComputeBackend) -> Result<(GgufModelInfo, usize)> {
        let info = self.inspect()?;
        let n = self.load(&info, backend)?;
        Ok((info, n))
    }
}

#[allow(dead_code)]
fn _weight_data_shape(w: &WeightData) -> Vec<usize> {
    w.shape.clone()
}

/// `inspect` for a `hy_v4_flash` file (single or multi-shard): the configuration
/// and the weight names across all shards.
fn inspect_hy4(passed_path: &Path, shards: &[GgufFile]) -> Result<GgufModelInfo> {
    let file = &shards[0];
    let config = crate::hy4::read_config(file)?;
    let tokenizer = read_tokenizer_meta(file);
    let mut weights = HashMap::new();
    let mut split = 0usize;
    for shard in shards {
        for t in &shard.tensors {
            let qt = if (t.name == "per_layer_token_embd.weight"
                || t.name == "per_layer_token_embd")
                && t.ggml_type.to_u32() == 43
            {
                engine_core::QuantType::Mxfp8
            } else {
                t.quant_type().ok_or_else(|| {
                    EngineError::Format(format!(
                        "{}: unsupported tensor type {}",
                        t.name,
                        t.ggml_type.name()
                    ))
                })?
            };
            for (name, _) in crate::hy4::weight_names(t, &config.model)? {
                weights.insert(name, (t.name.clone(), qt));
            }
            if t.name.ends_with("_exps.weight") {
                split += 1;
            }
        }
    }
    Ok(GgufModelInfo {
        path: passed_path.to_path_buf(),
        shard_paths: shards.iter().map(|s| s.path.clone()).collect(),
        arch: crate::hy4::ARCH.to_string(),
        config,
        tokenizer,
        weights,
        num_expert_tensors_split: split,
    })
}

/// `inspect` for a (possibly multi-shard) `deepseek41` GGUF model.
fn inspect_deepseek41(shards: &[GgufFile]) -> Result<GgufModelInfo> {
    let file0 = &shards[0];
    let config = crate::deepseek41::read_config(file0)?;
    let tokenizer = read_tokenizer_meta(file0);
    let mut weights = HashMap::new();
    let mut split = 0usize;
    for shard in shards {
        for t in &shard.tensors {
            let qt = if (t.name == "per_layer_token_embd.weight"
                || t.name == "per_layer_token_embd")
                && t.ggml_type.to_u32() == 43
            {
                engine_core::QuantType::Mxfp8
            } else {
                t.quant_type().ok_or_else(|| {
                    EngineError::Format(format!(
                        "{}: unsupported tensor type {}",
                        t.name,
                        t.ggml_type.name()
                    ))
                })?
            };
            for (name, _) in crate::deepseek41::weight_names(t, &config.model)? {
                weights.insert(name, (t.name.clone(), qt));
            }
            if t.name.ends_with("_exps.weight") {
                split += 1;
            }
        }
    }
    Ok(GgufModelInfo {
        path: file0.path.clone(),
        shard_paths: shards.iter().map(|s| s.path.clone()).collect(),
        arch: crate::deepseek41::ARCH.to_string(),
        config,
        tokenizer,
        weights,
        num_expert_tensors_split: split,
    })
}
