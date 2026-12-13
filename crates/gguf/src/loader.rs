//! GGUF -> engine glue: hyper-parameters, canonical tensor names, tokenizer
//! metadata and the actual weight upload into a `ComputeBackend`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine_core::{
    ComputeBackend, EngineConfig, EngineError, ModelConfig, QuantType, Result, RopeType,
    SchedulerConfig, WeightData,
};

use crate::file::{GgufFile, GgufValue};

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

/// Everything learned from the header of one GGUF file.
pub struct GgufModelInfo {
    pub path: PathBuf,
    pub arch: String,
    pub config: EngineConfig,
    pub tokenizer: TokenizerMeta,
    /// Canonical weight name -> (gguf tensor name, quant type).
    pub weights: HashMap<String, (String, QuantType)>,
    pub num_expert_tensors_split: usize,
}

/// Read the model hyper-parameters of a GGUF file.
pub fn read_model_config(file: &GgufFile) -> Result<ModelConfig> {
    let arch = file
        .arch()
        .ok_or_else(|| EngineError::Format("missing general.architecture".into()))?
        .to_string();
    let ak = |name: &str| file.arch_key(name);
    let u = |name: &str, default: usize| -> Result<usize> {
        match ak(name).and_then(GgufValue::as_u64) {
            Some(v) => Ok(v as usize),
            None => Ok(default),
        }
    };
    let f = |name: &str, default: f32| ak(name).and_then(GgufValue::as_f32).unwrap_or(default);

    let num_layers = u("block_count", 0)?;
    if num_layers == 0 {
        return Err(EngineError::Format(format!(
            "{arch}: missing {arch}.block_count"
        )));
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
    let has_output = file.tensor("output").is_some();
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
        max_position_embeddings: u("context_length", 2048)?,
        head_dim,
        num_experts,
        num_experts_per_tok: u("expert_used_count", 0)?,
        shared_expert_intermediate_size: shared_ffn,
        normalize_expert_weights,
        tie_word_embeddings: !has_output,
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
    cfg.num_kv_blocks = (ctx / block_size).clamp(64, 4096) * 2;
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
            _ => None,
        };
    }
    match gguf_name {
        "token_embd" => Some(MappedTensor::Simple("model.embed_tokens".into())),
        "output_norm" => Some(MappedTensor::Simple("model.norm".into())),
        "output" => Some(MappedTensor::Simple("lm_head".into())),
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

    /// Parse the header and resolve every tensor's canonical name.
    pub fn inspect(&self) -> Result<GgufModelInfo> {
        let file = GgufFile::open(&self.path)?;
        let model = read_model_config(&file)?;
        let arch = model.architecture.clone();
        let scheduler = default_scheduler_config(&model);
        let mut config = EngineConfig::new(model, scheduler);
        config.kv_cache_dtype = "f32".into();
        let tokenizer = read_tokenizer_meta(&file);
        let mut weights = HashMap::new();
        let mut split = 0usize;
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
        Ok(GgufModelInfo {
            path: self.path.clone(),
            arch,
            config,
            tokenizer,
            weights,
            num_expert_tensors_split: split,
        })
    }

    /// Upload all weights into `backend`. Returns the number of weights stored.
    pub fn load(&self, info: &GgufModelInfo, backend: &dyn ComputeBackend) -> Result<usize> {
        let file = GgufFile::open(&self.path)?;
        let mut n = 0;
        for t in &file.tensors {
            match map_tensor_name(&info.arch, &t.name, info.config.model.num_experts) {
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
                    if w.shape.len() != 3 {
                        return Err(EngineError::Format(format!(
                            "{}: expected a 3-D expert tensor",
                            t.name
                        )));
                    }
                    let (n_e, ffn, hidden) = (w.shape[0], w.shape[1], w.shape[2]);
                    let flat = WeightData::new(vec![n_e * ffn, hidden], w.dtype, w.data.clone())?;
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
