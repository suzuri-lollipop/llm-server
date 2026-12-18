//! Model implementations.
//!
//! Both models share one constructor signature `(config: &EngineConfig,
//! prefix: &str)` and never look at anything but `input_ids`, `positions`
//! and the opaque [`ForwardContext`], so they run unchanged under both
//! engines and on every backend.
//!
//! Weight names are canonical (HF style), e.g.
//! `model.layers.3.self_attn.q_proj`, `model.layers.3.mlp.experts.7.up_proj`.
//! A non-empty `prefix` (for a draft/MTP head) is prepended: `prefix.model...`.

use std::sync::Arc;

pub mod deepseek41;
pub mod dfly2;
pub mod dspark;
pub mod hy4;
pub mod qwen4;

pub use deepseek41::DeepSeek41ForCausalLM;
pub use hy4::Hy4ForCausalLM;
pub use qwen4::Qwen4ForCausalLM;

/// Factory for Qwen4 (`qwen4exp`).
pub fn qwen4_factory(config: &EngineConfig, prefix: &str) -> Arc<dyn CausalLM> {
    Arc::new(Qwen4ForCausalLM::new(config, prefix))
}

/// True when the model keeps recurrent state (prefix caching must then start
/// at position 0 and drafting must not skip state updates).
pub fn model_is_recurrent(model: &dyn CausalLM) -> bool {
    model.has_recurrent_state()
}

/// True when the model has any sliding-window attention layer (`layer_kv_window > 0`).
pub fn model_has_swa_layers(model: &dyn CausalLM) -> bool {
    (0..model.num_layers()).any(|l| model.layer_kv_window(l) > 0)
}

/// Factory for Hy4-flash (`hy4flash`).
pub fn hy4_factory(config: &EngineConfig, prefix: &str) -> Arc<dyn CausalLM> {
    Arc::new(Hy4ForCausalLM::new(config, prefix))
}

/// Factory for DeepSeek-V4.1-Flash (`deepseek41`).
pub fn deepseek41_factory(config: &EngineConfig, prefix: &str) -> Arc<dyn CausalLM> {
    Arc::new(DeepSeek41ForCausalLM::new(config, prefix))
}

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, ForwardContext, KernelDispatchProfile, ModelConfig,
    ModelRegistry, Result, RopeType, SupportsMTP, SupportsMoE, TensorHandle,
};

/// Join a module prefix: `"" + "model"` -> `"model"`, `"draft" + "model"` -> `"draft.model"`.
pub fn join_prefix(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Dense SwiGLU transformer in the Llama / Qwen3 family.
pub struct DenseForCausalLM {
    cfg: ModelConfig,
    prefix: String,
    arch: &'static str,
}

/// Sparse MoE transformer in the Qwen3-MoE / Mixtral family with an optional
/// shared expert.
pub struct MoeForCausalLM {
    cfg: ModelConfig,
    prefix: String,
    arch: &'static str,
    /// Weight prefix -> experts used in the most recent forward (per layer).
    last_usage: std::sync::Mutex<Vec<Vec<u32>>>,
}

/// Qwen3-style per-head q/k RMSNorm weights present?
fn has_qk_norm(be: &dyn ComputeBackend, prefix: &str, layer: usize) -> bool {
    let p = format!("{prefix}.layers.{layer}.self_attn");
    be.has_weight(&format!("{p}.q_norm")) && be.has_weight(&format!("{p}.k_norm"))
}

fn mlp(
    be: &dyn ComputeBackend,
    x: &TensorHandle,
    mlp_prefix: &str,
    profile: KernelDispatchProfile,
) -> Result<TensorHandle> {
    let w_gate = format!("{mlp_prefix}.gate_proj");
    let w_up = format!("{mlp_prefix}.up_proj");
    let mut proj = be.linears(x, &[&w_gate, &w_up], profile)?;
    let up = proj.pop().unwrap();
    let gate = proj.pop().unwrap();
    let act = be.silu_mul(&gate, &up)?;
    be.linear(&act, &format!("{mlp_prefix}.down_proj"), profile)
}

/// Shared transformer body. `attention_extra` lets MoE/dense variants share
/// everything else.
fn transformer_forward(
    be: &dyn ComputeBackend,
    cfg: &ModelConfig,
    prefix: &str,
    input_ids: &[u32],
    positions: &[u32],
    ctx: &ForwardContext,
    moe: Option<&MoeForCausalLM>,
) -> Result<TensorHandle> {
    let profile = ctx.profile;
    let (eps, theta, hd) = (cfg.rms_norm_eps, cfg.rope_theta, cfg.head_dim());
    let rope_type: RopeType = cfg.rope_type;
    let default_rows: Vec<u32>;
    let rows: &[u32] = match ctx.logit_rows {
        Some(r) => r,
        None => {
            default_rows = (0..ctx.seq_lens.len())
                .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
                .collect();
            &default_rows
        }
    };
    let all_rows =
        rows.len() == input_ids.len() && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
    let mut gathered_early = false;
    let mut h = embedding(be, input_ids, &format!("{prefix}.embed_tokens"))?;
    let qk_norm_layer0 = has_qk_norm(be, prefix, 0);
    for l in 0..cfg.num_layers {
        let lp = format!("{prefix}.layers.{l}");
        let attn_p = format!("{lp}.self_attn");
        let residual = h.clone();
        let normed = be.rmsnorm(&h, &format!("{lp}.input_layernorm"), eps)?;
        let wq = format!("{attn_p}.q_proj");
        let wk = format!("{attn_p}.k_proj");
        let wv = format!("{attn_p}.v_proj");
        let mut qkv = be.linears(&normed, &[&wq, &wk, &wv], profile)?;
        let v = qkv.pop().unwrap();
        let k = qkv.pop().unwrap();
        let q = qkv.pop().unwrap();
        let (q, k) = if qk_norm_layer0 && has_qk_norm(be, prefix, l) {
            (
                be.rmsnorm_per_head(&q, &format!("{attn_p}.q_norm"), eps, hd)?,
                be.rmsnorm_per_head(&k, &format!("{attn_p}.k_norm"), eps, hd)?,
            )
        } else {
            (q, k)
        };
        let rot = cfg.rope_dimension_count.unwrap_or(hd);
        let q = be.rope(&q, positions, theta, rope_type, hd, rot)?;
        let k = be.rope(&k, positions, theta, rope_type, hd, rot)?;
        let attn = be.attention(&q, &k, &v, &attn_p, ctx)?;
        let attn = be.linear(&attn, &format!("{attn_p}.o_proj"), profile)?;
        h = be.add(&residual, &attn)?;

        if l + 1 == cfg.num_layers {
            if rows.is_empty() {
                return Ok(TensorHandle::matrix(
                    0,
                    cfg.vocab_size,
                    Arc::new(Vec::<f32>::new()),
                ));
            }
            if !all_rows {
                h = be.gather_rows(&h, rows)?;
                gathered_early = true;
            }
        }

        let residual = h.clone();
        let normed = be.rmsnorm(&h, &format!("{lp}.post_attention_layernorm"), eps)?;
        let mlp_out = match moe {
            None => mlp(be, &normed, &format!("{lp}.mlp"), profile)?,
            Some(m) => m.sparse_mlp(be, &normed, &lp, l, profile)?,
        };
        h = be.add(&residual, &mlp_out)?;
    }
    if rows.is_empty() {
        return Ok(TensorHandle::matrix(
            0,
            cfg.vocab_size,
            Arc::new(Vec::<f32>::new()),
        ));
    }
    let last = if all_rows || gathered_early {
        h
    } else {
        be.gather_rows(&h, rows)?
    };
    let last = be.rmsnorm(&last, &format!("{prefix}.norm"), eps)?;
    be.lm_head(&last, profile)
}

fn embedding(be: &dyn ComputeBackend, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
    be.embedding(input_ids, prefix)
}

impl CausalLM for DenseForCausalLM {
    fn architecture(&self) -> &str {
        self.arch
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn forward(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        check_shapes(input_ids, positions, ctx)?;
        transformer_forward(
            ctx.backend,
            &self.cfg,
            &join_prefix(&self.prefix, "model"),
            input_ids,
            positions,
            ctx,
            None,
        )
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        embedding(
            backend,
            input_ids,
            &join_prefix(&self.prefix, "model.embed_tokens"),
        )
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        format!("{}.model.layers.{layer}.self_attn", self.prefix)
            .trim_start_matches('.')
            .to_string()
    }
}

impl CausalLM for MoeForCausalLM {
    fn architecture(&self) -> &str {
        self.arch
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn forward(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        check_shapes(input_ids, positions, ctx)?;
        transformer_forward(
            ctx.backend,
            &self.cfg,
            &join_prefix(&self.prefix, "model"),
            input_ids,
            positions,
            ctx,
            Some(self),
        )
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        embedding(
            backend,
            input_ids,
            &join_prefix(&self.prefix, "model.embed_tokens"),
        )
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        format!("{}.model.layers.{layer}.self_attn", self.prefix)
            .trim_start_matches('.')
            .to_string()
    }

    fn as_moe(&self) -> Option<&dyn SupportsMoE> {
        Some(self)
    }
}

fn check_shapes(input_ids: &[u32], positions: &[u32], ctx: &ForwardContext) -> Result<()> {
    if input_ids.len() != positions.len() || positions.len() != ctx.slot_mapping.len() {
        return Err(engine_core::EngineError::InvalidArgument(format!(
            "forward: {} ids, {} positions, {} slots",
            input_ids.len(),
            positions.len(),
            ctx.slot_mapping.len()
        )));
    }
    Ok(())
}

impl DenseForCausalLM {
    pub fn new(config: &EngineConfig, prefix: &str, arch: &'static str) -> Self {
        Self {
            cfg: config.model.clone(),
            prefix: prefix.to_string(),
            arch,
        }
    }
}

impl MoeForCausalLM {
    pub fn new(config: &EngineConfig, prefix: &str) -> Self {
        let n = config.model.num_layers;
        Self {
            cfg: config.model.clone(),
            prefix: prefix.to_string(),
            arch: "qwen3moe",
            last_usage: std::sync::Mutex::new(vec![Vec::new(); n]),
        }
    }

    fn sparse_mlp(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        lp: &str,
        _layer: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let k = self.cfg.num_experts_per_tok;
        let router = be.linear(x, &format!("{lp}.mlp.gate"), profile)?;
        if self.cfg.shared_expert_intermediate_size > 0 {
            let gate_prefix = format!("{lp}.mlp.shared_expert_gate");
            if be.has_weight(&gate_prefix) {
                return be.moe_with_shared(
                    x,
                    &router,
                    &format!("{lp}.mlp.experts"),
                    k,
                    self.cfg.normalize_expert_weights,
                    &format!("{lp}.mlp.shared_expert"),
                    &gate_prefix,
                    profile,
                );
            }
            let out = be.moe_routed(
                x,
                &router,
                &format!("{lp}.mlp.experts"),
                k,
                self.cfg.normalize_expert_weights,
                profile,
            )?;
            let shared = mlp(be, x, &format!("{lp}.mlp.shared_expert"), profile)?;
            return be.add(&out, &shared);
        }
        be.moe_routed(
            x,
            &router,
            &format!("{lp}.mlp.experts"),
            k,
            self.cfg.normalize_expert_weights,
            profile,
        )
    }
}

impl SupportsMoE for MoeForCausalLM {
    fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    fn experts_per_tok(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    fn expert_prefix(&self, layer: usize, expert: usize) -> String {
        join_prefix(
            &self.prefix,
            &format!("model.layers.{layer}.mlp.experts.{expert}"),
        )
    }

    fn last_expert_usage(&self, layer: usize) -> Vec<u32> {
        self.last_usage
            .lock()
            .map(|u| u.get(layer).cloned().unwrap_or_default())
            .unwrap_or_default()
    }
}

// The capability traits are attachable later; the dense model advertises the
// hook for speculative decoding so an MTP head can be mounted under `prefix`.
impl SupportsMTP for DenseForCausalLM {
    fn num_draft_tokens(&self) -> usize {
        0
    }

    fn draft(&self, _hidden: &TensorHandle, _backend: &dyn ComputeBackend) -> Result<TensorHandle> {
        Err(engine_core::EngineError::UnsupportedArchitecture(
            "this model has no MTP head".into(),
        ))
    }
}

/// Factory shared by every architecture that is structurally a Llama-style
/// dense decoder (llama, qwen2, qwen3, mistral, ...).
pub fn dense_factory(config: &EngineConfig, prefix: &str) -> Arc<dyn CausalLM> {
    let arch: &'static str = match config.model.architecture.to_ascii_lowercase().as_str() {
        "llama" => "llama",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        "mistral" | "mistral3" | "smollm3" => "llama",
        _ => "llama",
    };
    Arc::new(DenseForCausalLM::new(config, prefix, arch))
}

/// Factory for Mixtral / Qwen3-MoE style models (selected when
/// `config.model.num_experts > 0`).
pub fn moe_factory(config: &EngineConfig, prefix: &str) -> Arc<dyn CausalLM> {
    Arc::new(MoeForCausalLM::new(config, prefix))
}

/// Register all built-in architectures.
pub fn register_all(registry: &mut ModelRegistry) {
    for name in [
        "llama", "qwen2", "qwen3", "mistral", "mistral3", "smollm3", "granite", "olmo2",
    ] {
        registry.register_model(name, dense_factory);
    }
    for name in ["qwen2moe", "qwen3moe", "mixtral", "phimoe", "granite_moe"] {
        registry.register_model(name, moe_factory);
    }
    registry.register_model("qwen4exp", qwen4_factory);
    registry.register_model("qwen4", qwen4_factory);
    registry.register_model("hy4flash", hy4_factory);
    registry.register_model("hy_v4_flash", hy4_factory);
    registry.register_model("deepseek41", deepseek41_factory);
}

/// Convenience for binaries: register into the global registry once.
pub fn install_global() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut reg = engine_core::registry::global_registry()
            .write()
            .expect("registry poisoned");
        register_all(&mut reg);
    });
}
