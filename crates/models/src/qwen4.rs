//! Qwen4 (`qwen4exp`) — Qwen4-35B-A3B and siblings.
//!
//! Clean-room implementation of the architecture as served by llama.cpp /
//! SGLang / Strata (see `docs/ir/03-moe-speculative.md`):
//!
//! * **Hyper-connections** replace every layer norm: the residual is `hc`
//!   parallel streams; a mixer normalizes each stream, produces a low-rank
//!   gated mean that feeds the block, and per-stream scatter weights that add
//!   the block output back into every stream.
//! * **Hybrid attention**: every layer but each `full_attention_interval`-th
//!   is a gated DeltaNet (linear attention with a recurrent state); the rest
//!   are GQA attention with a sigmoid output gate (IM-RoPE, which for text is
//!   the rotate-half rotation).
//! * **PLE n-gram hash embeddings** on one layer (a table row per hashed
//!   n-gram, gated, plus a dilated depthwise conv).
//! * **MoE** with normalized top-k routing and a sigmoid-gated shared expert.
//! * An optional **in-file MTP block** after the trunk (`SupportsMTP`).
//!
//! The QSA sparse-attention indexer is refused at load time (fail-closed):
//! files without indexer tensors run the attention layers densely.

use std::sync::Arc;

use std::collections::HashMap;

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, ForwardContext, KernelDispatchProfile, ModelConfig,
    Qwen4Config, Result, RopeType, SupportsMTP, SupportsMoE, SupportsRecurrentState, TensorHandle,
    VerifyForwardOutput,
};

struct Qwen4LayerNames {
    attn_cache: String,
    blob_prefix: String,
    blob_probe: String,
    suffixes: HashMap<&'static str, String>,
}

impl Qwen4LayerNames {
    fn new(prefix: &str, mp: &str, layer: usize) -> Self {
        let lp = format!("{mp}.layers.{layer}");
        let blob_prefix = join(prefix, &format!("blk.{layer}.experts"));
        let blob_probe = format!("{blob_prefix}.0.gate");
        let attn_cache = format!("{lp}.self_attn");
        const LAYER_SUFFIXES: &[&str] = &[
            "hc_attn.norm",
            "hc_attn.down_inject",
            "hc_attn.down",
            "hc_attn.inject",
            "hc_attn.up",
            "hc_ffn.norm",
            "hc_ffn.down_inject",
            "hc_ffn.down",
            "hc_ffn.inject",
            "hc_ffn.up",
            "ple.key_proj",
            "ple.norm_key",
            "ple.norm_query",
            "ple.value_proj",
            "ple.norm_conv",
            "ple.conv",
            "ple.conv1d",
            "linear_attn.qkv_proj",
            "linear_attn.gate_proj",
            "linear_attn.beta_proj",
            "linear_attn.alpha_proj",
            "linear_attn.conv",
            "linear_attn.conv1d",
            "linear_attn.dt_bias",
            "linear_attn.a_log",
            "linear_attn.state",
            "linear_attn.norm",
            "linear_attn.out_proj",
            "self_attn.q_proj",
            "self_attn.gate_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
            "self_attn.o_proj",
            "self_attn.indexer.q_proj",
            "self_attn.indexer.k_proj",
            "self_attn.indexer.q_norm",
            "self_attn.indexer.k_norm",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "mlp.gate",
            "mlp.experts",
            "mlp.shared_expert",
            "mlp.shared_expert_gate",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
            "nextn.hnorm",
            "nextn.enorm",
            "nextn.eh_proj",
            "nextn.hc_head.norm",
            "nextn.hc_head.down_inject",
            "nextn.hc_head.down",
            "nextn.hc_head.inject",
            "nextn.hc_head.up",
        ];
        let mut suffixes = HashMap::with_capacity(LAYER_SUFFIXES.len() + 1);
        suffixes.insert("self_attn", attn_cache.clone());
        for &s in LAYER_SUFFIXES {
            suffixes.insert(s, format!("{lp}.{s}"));
        }
        Self {
            attn_cache,
            blob_prefix,
            blob_probe,
            suffixes,
        }
    }
}

struct Qwen4Names {
    embed_tokens: String,
    ple_table: String,
    lm_head: String,
    head_suffixes: HashMap<&'static str, String>,
    layers: Vec<Qwen4LayerNames>,
}

impl Qwen4Names {
    fn new(cfg: &ModelConfig, prefix: &str) -> Self {
        let mp = join(prefix, "model");
        let embed_tokens = format!("{mp}.embed_tokens");
        let ple_table = format!("{mp}.ple_table");
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            join(prefix, "lm_head")
        };
        const HEAD_SUFFIXES: &[&str] = &[
            "hc_head.norm",
            "hc_head.down_inject",
            "hc_head.down",
            "hc_head.inject",
            "hc_head.up",
        ];
        let mut head_suffixes = HashMap::with_capacity(HEAD_SUFFIXES.len());
        for &s in HEAD_SUFFIXES {
            head_suffixes.insert(s, format!("{mp}.{s}"));
        }
        // Include 0..=num_layers so optional in-file MTP block (layer = num_layers) is precomputed.
        let layers = (0..=cfg.num_layers)
            .map(|l| Qwen4LayerNames::new(prefix, &mp, l))
            .collect();
        Self {
            embed_tokens,
            ple_table,
            lm_head,
            head_suffixes,
            layers,
        }
    }
}

pub struct Qwen4ForCausalLM {
    cfg: ModelConfig,
    q4: Qwen4Config,
    prefix: String,
    names: Qwen4Names,
    /// Routed expert ids from the most recent forward pass per trunk layer
    /// (used by `--record-expert-profile` / `SupportsMoE::last_expert_usage`).
    last_usage: std::sync::Mutex<Vec<Vec<u32>>>,
}

fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

fn linear(
    be: &dyn ComputeBackend,
    x: &TensorHandle,
    w: &str,
    p: KernelDispatchProfile,
) -> Result<TensorHandle> {
    be.linear(x, w, p)
}

fn scale_host(be: &dyn ComputeBackend, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
    be.scale(x, s)
}

fn add_host(be: &dyn ComputeBackend, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
    be.add(a, b)
}

impl Qwen4ForCausalLM {
    pub fn new(config: &EngineConfig, prefix: &str) -> Self {
        let n_layers = config.model.num_layers;
        Self {
            cfg: config.model.clone(),
            q4: config.model.qwen4.clone().expect("qwen4 config"),
            prefix: prefix.to_string(),
            names: Qwen4Names::new(&config.model, prefix),
            last_usage: std::sync::Mutex::new(vec![Vec::new(); n_layers]),
        }
    }

    #[inline]
    fn n(&self, layer: Option<usize>, suffix: &str) -> &str {
        match layer {
            Some(l) => self.names.layers[l]
                .suffixes
                .get(suffix)
                .map(String::as_str)
                .expect("precomputed qwen4 layer weight suffix"),
            None => self
                .names
                .head_suffixes
                .get(suffix)
                .map(String::as_str)
                .expect("precomputed qwen4 head weight suffix"),
        }
    }

    /// Hyper-connection mixer over the residual `res` `[T, hc*n]`.
    /// Returns `(mixed [T, n], inject [T, hc])`.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        be: &dyn ComputeBackend,
        res: &TensorHandle,
        layer: Option<usize>,
        w_norm: &'static str,
        w_down_inject: &'static str,
        w_down: &'static str,
        w_inject: &'static str,
        w_up: &'static str,
        p: KernelDispatchProfile,
        has_inject: bool,
    ) -> Result<(TensorHandle, TensorHandle)> {
        let hc = self.q4.hc_count;
        let inv_hc = 1.0 / hc as f32;
        let merged = self.n(layer, w_down_inject);
        let norm_name = self.n(layer, w_norm);
        let up_name = self.n(layer, w_up);
        if has_inject && be.has_weight(merged) {
            if let Some((mixed, inject)) =
                be.hc_mix(res, norm_name, merged, up_name, hc, self.cfg.rms_norm_eps)?
            {
                return Ok((mixed, inject));
            }
        }
        let xn = be.rmsnorm_groups(res, norm_name, hc, self.cfg.rms_norm_eps)?;
        let (lo, inject) = if has_inject && be.has_weight(merged) {
            // one projection over the merged [down | inject] rows, then a
            // zero-copy split of the output columns
            let both = linear(be, &xn, merged, p)?;
            let cols = both.shape()[1];
            let (lo, inject) = be.split_cols(&both, cols - hc)?;
            (
                scale_host(be, &lo, inv_hc)?,
                scale_host(be, &inject, inv_hc)?,
            )
        } else if has_inject {
            // files with separate down / inject tensors
            let lo = scale_host(be, &linear(be, &xn, self.n(layer, w_down), p)?, inv_hc)?;
            let inject = scale_host(be, &linear(be, &xn, self.n(layer, w_inject), p)?, inv_hc)?;
            (lo, inject)
        } else {
            let lo = scale_host(be, &linear(be, &xn, self.n(layer, w_down), p)?, inv_hc)?;
            (lo, TensorHandle::matrix(0, 0, Arc::new(Vec::<f32>::new())))
        };
        let lo = be.silu(&lo)?;
        let gate = linear(be, &lo, up_name, p)?;
        let gated = be.mul_sigmoid(&xn, &gate)?;
        let mixed = be.group_mean(&gated, hc)?;
        Ok((mixed, inject))
    }

    /// `res[t, g, :] += block[t, :] * 2 * sigmoid(inject[t, g])`.
    fn hc_combine(
        &self,
        be: &dyn ComputeBackend,
        res: &TensorHandle,
        block: &TensorHandle,
        inject: &TensorHandle,
    ) -> Result<TensorHandle> {
        be.hc_combine(res, block, inject, self.q4.hc_count)
    }

    /// PLE n-gram hash embeddings; `table_rows` are gathered per token by the host side.
    fn ple(
        &self,
        be: &dyn ComputeBackend,
        res: &TensorHandle,
        table_rows: &TensorHandle,
        layer: usize,
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let lp = Some(layer);
        let hc = self.q4.hc_count;
        let key = be.rmsnorm_groups(
            &linear(be, table_rows, self.n(lp, "ple.key_proj"), p)?,
            self.n(lp, "ple.norm_key"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let query =
            be.rmsnorm_groups(res, self.n(lp, "ple.norm_query"), hc, self.cfg.rms_norm_eps)?;
        let gate = be.ple_gate(&key, &query, hc)?;
        let value = linear(be, table_rows, self.n(lp, "ple.value_proj"), p)?;
        let gated = be.mul_group_scale(&be.repeat_groups(&value, hc)?, &gate, hc)?;
        let normalized = be.rmsnorm_groups(
            &gated,
            self.n(lp, "ple.norm_conv"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let conv = be.depthwise_conv1d(
            self.n(lp, "ple.conv"),
            &normalized,
            self.n(lp, "ple.conv1d"),
            self.q4.ple.as_ref().map(|c| c.ngram_size).unwrap_or(1),
            ctx,
        )?;
        let conv = be.silu(&conv)?;
        add_host(be, &add_host(be, res, &gated)?, &conv)
    }

    /// Gated DeltaNet linear attention (one token at a time in sequence order).
    ///
    /// The q/k projections have `ssm_num_k_heads` heads and v `ssm_num_v_heads`;
    /// the GGUF stores the V heads in tiled order, so the backend pairs V head
    /// `j` with key head `j % ssm_num_k_heads`.
    fn linear_attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let lp = Some(layer);
        let (hv, hk, d) = (
            self.q4.ssm_num_v_heads,
            self.q4.ssm_num_k_heads,
            self.q4.ssm_d_state,
        );
        // qkv / gate / beta / alpha share the input: one grouped projection
        let [qkv, z, beta_p, alpha] = be
            .linears(
                cur,
                &[
                    self.n(lp, "linear_attn.qkv_proj"),
                    self.n(lp, "linear_attn.gate_proj"),
                    self.n(lp, "linear_attn.beta_proj"),
                    self.n(lp, "linear_attn.alpha_proj"),
                ],
                p,
            )?
            .try_into()
            .map_err(|_| engine_core::EngineError::TensorShape("linears: 4 outputs".into()))?; // qkv: [T, (2Hk+Hv)D]
        if alpha.shape()[1] != hv {
            return Err(engine_core::EngineError::WeightShape {
                prefix: self.n(lp, "linear_attn.alpha_proj").to_string(),
                expected: vec![hv],
                got: vec![alpha.shape()[1]],
            });
        }
        let eps = self.cfg.rms_norm_eps;
        let (q, k, v, g, beta) = be.gdn_prep(
            self.n(lp, "linear_attn.conv"),
            &qkv,
            self.n(lp, "linear_attn.conv1d"),
            &beta_p,
            &alpha,
            self.n(lp, "linear_attn.dt_bias"),
            self.n(lp, "linear_attn.a_log"),
            hk,
            hv,
            d,
            eps,
            ctx,
        )?;
        let o = be.gated_delta_net(self.n(lp, "linear_attn.state"), &q, &k, &v, &g, &beta, ctx)?; // [T, H, D]
        let out =
            be.rmsnorm_per_head_mul_sigmoid(&o, &z, self.n(lp, "linear_attn.norm"), eps, d)?;
        linear(be, &out, self.n(lp, "linear_attn.out_proj"), p)
    }

    /// Dense gated attention (used by `blk.40` MTP drafter over its compact local
    /// KV ring so drafting never allocates a 262k KV/QSA pool or runs QSA top-k).
    #[allow(clippy::too_many_arguments)]
    fn full_attention_dense(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let lp = Some(layer);
        let (dh, eps) = (self.cfg.head_dim(), self.cfg.rms_norm_eps);
        let [q, gate, k, v] = be
            .linears(
                cur,
                &[
                    self.n(lp, "self_attn.q_proj"),
                    self.n(lp, "self_attn.gate_proj"),
                    self.n(lp, "self_attn.k_proj"),
                    self.n(lp, "self_attn.v_proj"),
                ],
                p,
            )?
            .try_into()
            .map_err(|_| engine_core::EngineError::TensorShape("linears: 4 outputs".into()))?;
        let theta = self.cfg.rope_theta;
        let rot_dim = self.cfg.rope_dimension_count.unwrap_or(dh);
        let (q, k) = (
            be.rmsnorm_rope(
                &q,
                self.n(lp, "self_attn.q_norm"),
                positions,
                theta,
                RopeType::NeoX,
                dh,
                rot_dim,
                eps,
            )?,
            be.rmsnorm_rope(
                &k,
                self.n(lp, "self_attn.k_norm"),
                positions,
                theta,
                RopeType::NeoX,
                dh,
                rot_dim,
                eps,
            )?,
        );
        let a = be.attention(&q, &k, &v, &self.names.layers[layer].attn_cache, ctx)?;
        let a = be.mul_sigmoid(&a, &gate)?;
        linear(be, &a, self.n(lp, "self_attn.o_proj"), p)
    }

    /// Build a private rotating-ring `(block_table, slots, seq_len)` for the MTP
    /// layer's per-sequence KV ring (`base_block..base_block+cap_blocks`,
    /// `cap_blocks * block_size` physical slots), supporting arbitrary positions
    /// `0..262144` with zero trunk-KV or cross-sequence interference.
    fn mtp_ring_layout(
        start_pos: u32,
        n: usize,
        base_block: i32,
        cap_blocks: usize,
        block_size: usize,
    ) -> (Vec<i32>, Vec<i32>, usize) {
        let cap_tokens = cap_blocks * block_size;
        let base_slot = (base_block as usize) * block_size;
        let end_pos = start_pos as usize + n.saturating_sub(1);
        let slots: Vec<i32> = (0..n)
            .map(|i| (base_slot + ((start_pos as usize + i) % cap_tokens)) as i32)
            .collect();
        if end_pos < cap_tokens {
            let need_blks = (end_pos / block_size + 1).min(cap_blocks);
            let table: Vec<i32> = (0..need_blks as i32).map(|b| base_block + b).collect();
            (table, slots, end_pos + 1)
        } else {
            let cur_blk = (end_pos / block_size) % cap_blocks;
            let cur_off = end_pos % block_size;
            let table: Vec<i32> = (0..cap_blocks)
                .map(|i| base_block + ((cur_blk + 1 + i) % cap_blocks) as i32)
                .collect();
            let seq_len = (cap_blocks - 1) * block_size + cur_off + 1;
            (table, slots, seq_len)
        }
    }

    /// Full attention (dense or QSA sparse) with sigmoid output gate.
    #[allow(clippy::too_many_arguments)]
    fn full_attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let lp = Some(layer);
        let (dh, eps) = (self.cfg.head_dim(), self.cfg.rms_norm_eps);
        let [q, gate, k, v] = be
            .linears(
                cur,
                &[
                    self.n(lp, "self_attn.q_proj"),
                    self.n(lp, "self_attn.gate_proj"),
                    self.n(lp, "self_attn.k_proj"),
                    self.n(lp, "self_attn.v_proj"),
                ],
                p,
            )?
            .try_into()
            .map_err(|_| engine_core::EngineError::TensorShape("linears: 4 outputs".into()))?;
        // IM-RoPE: for text tokens every section carries the same position, so
        // the rotation is the rotate-half (NEOX) one. Fused per-head RMSNorm + RoPE.
        let theta = self.cfg.rope_theta;
        let rot_dim = self.cfg.rope_dimension_count.unwrap_or(dh);
        let (q, k) = (
            be.rmsnorm_rope(
                &q,
                self.n(lp, "self_attn.q_norm"),
                positions,
                theta,
                RopeType::NeoX,
                dh,
                rot_dim,
                eps,
            )?,
            be.rmsnorm_rope(
                &k,
                self.n(lp, "self_attn.k_norm"),
                positions,
                theta,
                RopeType::NeoX,
                dh,
                rot_dim,
                eps,
            )?,
        );
        let kpool = self.q4.qsa_compress(layer);
        let attn_cache = &self.names.layers[layer].attn_cache;
        let a = if kpool > 0 {
            let top_k = self.q4.qsa_top_k.ok_or_else(|| {
                engine_core::EngineError::UnsupportedArchitecture(
                    "qwen4exp: QSA compress_ratio set without qsa_top_k".into(),
                )
            })?;
            let idx_dim = self.q4.qsa_idx_dim;
            let [q_idx, k_raw] = be
                .linears(
                    cur,
                    &[
                        self.n(lp, "self_attn.indexer.q_proj"),
                        self.n(lp, "self_attn.indexer.k_proj"),
                    ],
                    p,
                )?
                .try_into()
                .map_err(|_| engine_core::EngineError::TensorShape("linears: 2 outputs".into()))?;
            let idx_rot = rot_dim.min(idx_dim);
            let q_idx = be.rmsnorm_rope(
                &q_idx,
                self.n(lp, "self_attn.indexer.q_norm"),
                positions,
                theta,
                RopeType::NeoX,
                idx_dim,
                idx_rot,
                eps,
            )?;
            be.attention_qsa(
                &q,
                &k,
                &v,
                &q_idx,
                &k_raw,
                attn_cache,
                self.n(lp, "self_attn.indexer.k_norm"),
                positions,
                ctx,
                kpool,
                top_k,
                theta,
                idx_rot,
                eps,
            )?
        } else {
            be.attention(&q, &k, &v, attn_cache, ctx)?
        };
        let a = be.mul_sigmoid(&a, &gate)?;
        linear(be, &a, self.n(lp, "self_attn.o_proj"), p)
    }

    fn ffn(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let lp = Some(layer);
        if self.cfg.num_experts == 0 {
            let (g, u) = (
                linear(be, cur, self.n(lp, "mlp.gate_proj"), p)?,
                linear(be, cur, self.n(lp, "mlp.up_proj"), p)?,
            );
            return linear(be, &be.silu_mul(&g, &u)?, self.n(lp, "mlp.down_proj"), p);
        }
        let k = self.cfg.num_experts_per_tok;
        let router = linear(be, cur, self.n(lp, "mlp.gate"), p)?;
        let ln = &self.names.layers[layer];
        if be.has_weight(&ln.blob_probe) {
            let (ids, weights) = be.topk_softmax(&router, k, self.cfg.normalize_expert_weights)?;
            if let Ok(mut usage) = self.last_usage.lock() {
                if layer < usage.len() {
                    usage[layer] = ids.clone();
                }
            }
            let mut out = be.moe_blob(cur, &ln.blob_prefix, &ids, &weights, 0.0, p)?;
            if self.cfg.shared_expert_intermediate_size > 0 {
                let [g_sh, u_sh] = be
                    .linears(
                        cur,
                        &[
                            self.n(lp, "mlp.shared_expert.gate_proj"),
                            self.n(lp, "mlp.shared_expert.up_proj"),
                        ],
                        p,
                    )?
                    .try_into()
                    .map_err(|_| {
                        engine_core::EngineError::TensorShape("linears: 2 outputs".into())
                    })?;
                let act_sh = be.silu_mul(&g_sh, &u_sh)?;
                let down_sh = linear(be, &act_sh, self.n(lp, "mlp.shared_expert.down_proj"), p)?;
                let sg = be.sigmoid(&linear(be, cur, self.n(lp, "mlp.shared_expert_gate"), p)?)?;
                let sh_out = be.mul_rows(&down_sh, &sg)?;
                out = add_host(be, &out, &sh_out)?;
            }
            return Ok(out);
        }
        // the shared expert rides along as one more always-selected expert
        if self.cfg.shared_expert_intermediate_size > 0 {
            return be.moe_with_shared(
                cur,
                &router,
                self.n(lp, "mlp.experts"),
                k,
                self.cfg.normalize_expert_weights,
                self.n(lp, "mlp.shared_expert"),
                self.n(lp, "mlp.shared_expert_gate"),
                p,
            );
        }
        be.moe_routed(
            cur,
            &router,
            self.n(lp, "mlp.experts"),
            k,
            self.cfg.normalize_expert_weights,
            p,
        )
    }

    /// Host-side PLE hash: rows of the shared table for every token.
    fn ple_rows(&self, input_ids: &[u32], ctx: &ForwardContext, table_rows: usize) -> Vec<u32> {
        let ple = self.q4.ple.as_ref().expect("ple");
        let n_gram = ple.ngram_size;
        let per_gram = ple.heads_per_ngram;
        let mut rows = Vec::with_capacity(input_ids.len() * self.q4.ple_num_heads());
        for seq in 0..ctx.seq_ids.len() {
            let (start, end) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let hist = ctx.history.get(seq).map(|h| h.as_slice()).unwrap_or(&[]);
            let mut all: Vec<u32> = hist.to_vec();
            all.extend_from_slice(&input_ids[start..end]);
            let base = hist.len();
            for i in start..end {
                let t = i - start + base;
                let mut ctx_n: Vec<u64> = vec![0; n_gram];
                ctx_n[0] = all[t] as u64;
                let mut cut = false;
                for (s, slot) in ctx_n.iter_mut().enumerate().skip(1).take(n_gram - 1) {
                    let idx = t as isize - s as isize;
                    let tok: Option<u32> = if cut || idx < 0 {
                        None
                    } else {
                        Some(all[idx as usize])
                    };
                    let tok = tok.filter(|&x| x != ple.eos_token_id);
                    cut |= tok.is_none();
                    *slot = tok.map(|x| x as u64).unwrap_or(ple.eos_token_id as u64);
                }
                for nn in 2..=n_gram {
                    let mut mixed: u64 = ctx_n[0].wrapping_mul(ple.layer_multipliers[0]);
                    for j in 1..nn {
                        mixed ^= ctx_n[j].wrapping_mul(ple.layer_multipliers[j]);
                    }
                    for g in 0..per_gram {
                        let hi = (nn - 2) * per_gram + g;
                        let vocab = ple.head_vocab_sizes[hi];
                        let off = ple.head_offsets[hi];
                        rows.push(((mixed % vocab + off) % table_rows as u64) as u32);
                    }
                }
            }
        }
        rows
    }
    /// Run trunk layers `0..num_layers` and return the pre-head `hc`-wide
    /// residual `[T, hc * hidden]` (or early-gathered `[R, hc * hidden]` when
    /// `gather_last_layer` is `Some(rows)` on the non-MTP `Standard` path).
    fn forward_trunk(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        gather_last_layer: Option<&[u32]>,
    ) -> Result<Option<TensorHandle>> {
        let be = ctx.backend;
        let p = ctx.profile;
        let hc = self.q4.hc_count;
        let emb = be.embedding(input_ids, &self.names.embed_tokens)?;
        let mut res = be.repeat_groups(&emb, hc)?; // [T, hc*n]
        for l in 0..self.cfg.num_layers {
            let lp = Some(l);
            if self.q4.is_ple(l) {
                let table_rows = be
                    .weight_shape(&self.names.ple_table)
                    .map(|s| s[0])
                    .unwrap_or(1);
                let rows = self.ple_rows(input_ids, ctx, table_rows);
                // heads are gathered separately and concatenated per token
                let gathered = be.embedding(&rows, &self.names.ple_table)?;
                let table = be.reshape(
                    &gathered,
                    input_ids.len(),
                    self.q4.ple_num_heads() * self.q4.ple.as_ref().map(|c| c.head_dim).unwrap_or(0),
                )?;
                res = self.ple(be, &res, &table, l, ctx, p)?;
            }
            let (cur, inject) = self.hc_mix(
                be,
                &res,
                lp,
                "hc_attn.norm",
                "hc_attn.down_inject",
                "hc_attn.down",
                "hc_attn.inject",
                "hc_attn.up",
                p,
                true,
            )?;
            let cur = if self.q4.is_recurrent(l) {
                self.linear_attention(be, &cur, l, ctx, p)?
            } else {
                self.full_attention(be, &cur, l, positions, ctx, p)?
            };
            res = self.hc_combine(be, &res, &cur, &inject)?;
            if l + 1 == self.cfg.num_layers {
                if let Some(rows) = gather_last_layer {
                    if rows.is_empty() {
                        return Ok(None);
                    }
                    let all_rows = rows.len() == input_ids.len()
                        && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
                    if !all_rows {
                        res = be.gather_rows(&res, rows)?;
                    }
                }
            }
            let (cur, inject) = self.hc_mix(
                be,
                &res,
                lp,
                "hc_ffn.norm",
                "hc_ffn.down_inject",
                "hc_ffn.down",
                "hc_ffn.inject",
                "hc_ffn.up",
                p,
                true,
            )?;
            let cur = self.ffn(be, &cur, l, p)?;
            res = self.hc_combine(be, &res, &cur, &inject)?;
        }
        Ok(Some(res))
    }

    /// Run one forward step of the in-file MTP block (`layer = num_layers`) on
    /// `(tokens, h [T, hc*n])`, updating its own KV cache and returning the
    /// output `hc`-wide residual `[T, hc*n]`.
    fn mtp_step(
        &self,
        be: &dyn ComputeBackend,
        tokens: &[u32],
        h: &TensorHandle,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let l = self.cfg.num_layers;
        let lp = Some(l);
        let hc = self.q4.hc_count;
        let n = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let t_len = tokens.len();

        let e = be.embedding(tokens, &self.names.embed_tokens)?;
        // Single RMSNorm across the full `hc * n` residual, and `n` for token embd.
        let h_norm = be.rmsnorm(h, self.n(lp, "nextn.hnorm"), eps)?;
        let e_norm = be.rmsnorm(&e, self.n(lp, "nextn.enorm"), eps)?;
        let e_rep = be.repeat_groups(&e_norm, hc)?;
        let e_2d = be.reshape(&e_rep, t_len * hc, n)?;
        let h_2d = be.reshape(&h_norm, t_len * hc, n)?;
        let eh_in = be.concat_cols(&e_2d, &h_2d)?; // [T * hc, 2 * n]
        let res_2d = linear(be, &eh_in, self.n(lp, "nextn.eh_proj"), p)?; // [T * hc, n]
        let mut res = be.reshape(&res_2d, t_len, hc * n)?;

        let (cur, inject) = self.hc_mix(
            be,
            &res,
            lp,
            "hc_attn.norm",
            "hc_attn.down_inject",
            "hc_attn.down",
            "hc_attn.inject",
            "hc_attn.up",
            p,
            true,
        )?;
        let cur = self.full_attention_dense(be, &cur, l, positions, ctx, p)?;
        res = self.hc_combine(be, &res, &cur, &inject)?;

        let (cur, inject) = self.hc_mix(
            be,
            &res,
            lp,
            "hc_ffn.norm",
            "hc_ffn.down_inject",
            "hc_ffn.down",
            "hc_ffn.inject",
            "hc_ffn.up",
            p,
            true,
        )?;
        let cur = self.ffn(be, &cur, l, p)?;
        self.hc_combine(be, &res, &cur, &inject)
    }

    fn mtp_head_argmax(
        &self,
        be: &dyn ComputeBackend,
        h_last: &TensorHandle,
        p: KernelDispatchProfile,
    ) -> Result<u32> {
        let lp = Some(self.cfg.num_layers);
        let (cur, _) = self.hc_mix(
            be,
            h_last,
            lp,
            "nextn.hc_head.norm",
            "nextn.hc_head.down_inject",
            "nextn.hc_head.down",
            "nextn.hc_head.inject",
            "nextn.hc_head.up",
            p,
            false,
        )?;
        let ids = be.argmax_linear(&cur, &self.names.lm_head, p)?;
        Ok(ids[0])
    }
}

impl CausalLM for Qwen4ForCausalLM {
    fn architecture(&self) -> &str {
        "qwen4exp"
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
        let be = ctx.backend;
        let p = ctx.profile;
        let default_ids: Vec<u32>;
        let last_ids: &[u32] = match ctx.logit_rows {
            Some(r) => r,
            None => {
                default_ids = (0..ctx.seq_ids.len())
                    .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
                    .collect();
                &default_ids
            }
        };
        let Some(last_res) = self.forward_trunk(input_ids, positions, ctx, Some(last_ids))? else {
            return Ok(TensorHandle::matrix(
                0,
                self.cfg.vocab_size,
                Arc::new(Vec::<f32>::new()),
            ));
        };
        if last_ids.is_empty() {
            return Ok(TensorHandle::matrix(
                0,
                self.cfg.vocab_size,
                Arc::new(Vec::<f32>::new()),
            ));
        }
        let (cur, _) = self.hc_mix(
            be,
            &last_res,
            None,
            "hc_head.norm",
            "hc_head.down_inject",
            "hc_head.down",
            "hc_head.inject",
            "hc_head.up",
            p,
            false,
        )?;
        if self.prefix.is_empty() {
            be.lm_head(&cur, p)
        } else {
            linear(be, &cur, &self.names.lm_head, p)
        }
    }

    fn supports_export_forward(&self) -> bool {
        true
    }

    fn forward_export(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        let be = ctx.backend;
        let p = ctx.profile;
        let res = self
            .forward_trunk(input_ids, positions, ctx, None)?
            .expect("full trunk residual");
        if logit_rows.is_empty() {
            let hc_dim = self.q4.hc_count * self.cfg.hidden_size;
            return Ok(VerifyForwardOutput {
                logits: TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                hidden: TensorHandle::matrix(0, hc_dim, Arc::new(Vec::<f32>::new())),
                target_selections: Vec::new(),
                target_selections_device: Vec::new(),
                mtp_all_hidden: Some(res),
                greedy_argmax_keys: None,
            });
        }
        let all_rows = logit_rows.len() == input_ids.len()
            && logit_rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        let rows_res = if all_rows {
            res.clone()
        } else {
            be.gather_rows(&res, logit_rows)?
        };
        let (cur, _) = self.hc_mix(
            be,
            &rows_res,
            None,
            "hc_head.norm",
            "hc_head.down_inject",
            "hc_head.down",
            "hc_head.inject",
            "hc_head.up",
            p,
            false,
        )?;
        let logits = if self.prefix.is_empty() {
            be.lm_head(&cur, p)?
        } else {
            linear(be, &cur, &self.names.lm_head, p)?
        };
        Ok(VerifyForwardOutput {
            logits,
            hidden: rows_res,
            target_selections: Vec::new(),
            target_selections_device: Vec::new(),
            mtp_all_hidden: (!all_rows).then_some(res),
            greedy_argmax_keys: None,
        })
    }

    fn forward_export_greedy(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        let be = ctx.backend;
        let p = ctx.profile;
        let res = self
            .forward_trunk(input_ids, positions, ctx, None)?
            .expect("full trunk residual");
        if logit_rows.is_empty() {
            let hc_dim = self.q4.hc_count * self.cfg.hidden_size;
            return Ok(VerifyForwardOutput {
                logits: TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                hidden: TensorHandle::matrix(0, hc_dim, Arc::new(Vec::<f32>::new())),
                target_selections: Vec::new(),
                target_selections_device: Vec::new(),
                mtp_all_hidden: Some(res),
                greedy_argmax_keys: None,
            });
        }
        let all_rows = logit_rows.len() == input_ids.len()
            && logit_rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        let rows_res = if all_rows {
            res.clone()
        } else {
            be.gather_rows(&res, logit_rows)?
        };
        let (cur, _) = self.hc_mix(
            be,
            &rows_res,
            None,
            "hc_head.norm",
            "hc_head.down_inject",
            "hc_head.down",
            "hc_head.inject",
            "hc_head.up",
            p,
            false,
        )?;
        if let Some(keys) = be.argmax_linear_device(&cur, &self.names.lm_head, p)? {
            return Ok(VerifyForwardOutput {
                logits: TensorHandle::matrix(0, 0, Arc::new(Vec::<f32>::new())),
                hidden: rows_res,
                target_selections: Vec::new(),
                target_selections_device: Vec::new(),
                mtp_all_hidden: (!all_rows).then_some(res),
                greedy_argmax_keys: Some(keys),
            });
        }
        let logits = if self.prefix.is_empty() {
            be.lm_head(&cur, p)?
        } else {
            linear(be, &cur, &self.names.lm_head, p)?
        };
        Ok(VerifyForwardOutput {
            logits,
            hidden: rows_res,
            target_selections: Vec::new(),
            target_selections_device: Vec::new(),
            mtp_all_hidden: (!all_rows).then_some(res),
            greedy_argmax_keys: None,
        })
    }

    fn extra_kv_cache_layers(&self, backend: &dyn ComputeBackend) -> Vec<String> {
        if self.supports_mtp(backend) {
            vec![self.kv_cache_layer_prefix(self.cfg.num_layers)]
        } else {
            Vec::new()
        }
    }

    fn supports_mtp(&self, backend: &dyn ComputeBackend) -> bool {
        if !self.q4.mtp_block {
            return false;
        }
        backend.has_weight(self.n(Some(self.cfg.num_layers), "nextn.eh_proj"))
    }

    fn mtp_max_draft_tokens(&self) -> usize {
        if self.q4.mtp_block {
            5
        } else {
            0
        }
    }

    fn mtp_sync_and_draft(
        &self,
        be: &dyn ComputeBackend,
        request_id: u64,
        sync_tokens: &[u32],
        sync_hiddens: Option<&TensorHandle>,
        seed_token: Option<u32>,
        seed_hidden: Option<&TensorHandle>,
        start_pos: u32,
        block_table: &[i32],
        block_size: usize,
        max_k: usize,
    ) -> Result<Vec<u32>> {
        let mut tokens0: Vec<u32> = Vec::with_capacity(sync_tokens.len() + 1);
        tokens0.extend_from_slice(sync_tokens);
        if let Some(st) = seed_token {
            tokens0.push(st);
        }
        if tokens0.is_empty() {
            return Ok(Vec::new());
        }
        let h0 = match (sync_hiddens, seed_hidden) {
            (Some(sh), Some(th)) => be.stack_rows(&[sh, th])?,
            (Some(sh), None) => sh.clone(),
            (None, Some(th)) => th.clone(),
            (None, None) => {
                return Err(engine_core::EngineError::TensorShape(
                    "mtp_sync_and_draft: missing hidden state".into(),
                ));
            }
        };
        let mtp_kv_prefix = self.kv_cache_layer_prefix(self.cfg.num_layers);
        let total_kv_blocks = be
            .kv_num_blocks(&mtp_kv_prefix)
            .unwrap_or(block_table.len())
            .max(1);
        let (base_block, cap_blocks) = if !block_table.is_empty()
            && block_table[0] >= 0
            && (block_table[0] as usize) + block_table.len() <= total_kv_blocks
        {
            (block_table[0], block_table.len().max(1))
        } else {
            (0, total_kv_blocks)
        };
        // Keep the sync batch strictly <= (cap_blocks - 1) * block_size so the
        // ring never wraps onto an entry written within the same step and
        // `seq_len >= n0` always holds.
        let max_ring_batch = cap_blocks.saturating_sub(1).max(1) * block_size;
        let (tokens_eff, h0_eff, eff_start_pos) = if tokens0.len() > max_ring_batch {
            let drop_n = tokens0.len() - max_ring_batch;
            (
                &tokens0[drop_n..],
                be.slice_rows(&h0, drop_n, max_ring_batch)?,
                start_pos + drop_n as u32,
            )
        } else {
            (&tokens0[..], h0, start_pos)
        };
        let n0 = tokens_eff.len();
        let positions0: Vec<u32> = (0..n0 as u32).map(|i| eff_start_pos + i).collect();
        let (ring_table0, slots0, seq_len0) =
            Self::mtp_ring_layout(eff_start_pos, n0, base_block, cap_blocks, block_size);
        let p = if n0 <= 8 {
            KernelDispatchProfile::LowLatencySingle
        } else {
            KernelDispatchProfile::HighThroughputBatched
        };
        let cu0 = [0i32, n0 as i32];
        let seq_lens0 = [seq_len0 as i32];
        let seq_ids = [request_id];
        let ctx0 = ForwardContext {
            profile: p,
            cu_seqlens_q: &cu0,
            slot_mapping: &slots0,
            seq_lens: &seq_lens0,
            block_tables: &ring_table0,
            max_blocks_per_seq: ring_table0.len(),
            max_seq_len: seq_len0,
            block_size,
            backend: be,
            seq_ids: &seq_ids,
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        };
        let res_hc = self.mtp_step(be, tokens_eff, &h0_eff, &positions0, &ctx0, p)?;
        if max_k == 0 || seed_token.is_none() {
            return Ok(Vec::new());
        }
        let mut h_cur = if n0 == 1 {
            res_hc
        } else {
            be.gather_rows(&res_hc, &[(n0 - 1) as u32])?
        };
        let mut drafts = Vec::with_capacity(max_k);
        let mut tok = self.mtp_head_argmax(be, &h_cur, KernelDispatchProfile::LowLatencySingle)?;
        drafts.push(tok);

        for step in 1..max_k {
            let next_pos = eff_start_pos + (n0 + step - 1) as u32;
            let (ring_table, slot, seq_len) =
                Self::mtp_ring_layout(next_pos, 1, base_block, cap_blocks, block_size);
            let pos_arr = [next_pos];
            let tok_arr = [tok];
            let cu = [0i32, 1i32];
            let sl = [seq_len as i32];
            let ctx_step = ForwardContext {
                profile: KernelDispatchProfile::LowLatencySingle,
                cu_seqlens_q: &cu,
                slot_mapping: &slot,
                seq_lens: &sl,
                block_tables: &ring_table,
                max_blocks_per_seq: ring_table.len(),
                max_seq_len: seq_len,
                block_size,
                backend: be,
                seq_ids: &seq_ids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: [0, 0, 0],
            };
            h_cur = self.mtp_step(
                be,
                &tok_arr,
                &h_cur,
                &pos_arr,
                &ctx_step,
                KernelDispatchProfile::LowLatencySingle,
            )?;
            tok = self.mtp_head_argmax(be, &h_cur, KernelDispatchProfile::LowLatencySingle)?;
            drafts.push(tok);
        }
        Ok(drafts)
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        backend.embedding(input_ids, &self.names.embed_tokens)
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        self.names
            .layers
            .get(layer)
            .map(|l| l.attn_cache.clone())
            .unwrap_or_else(|| join(&self.prefix, &format!("model.layers.{layer}.self_attn")))
    }

    fn layer_needs_kv_cache(&self, layer: usize) -> bool {
        !self.q4.is_recurrent(layer)
    }

    fn has_recurrent_state(&self) -> bool {
        self.q4.is_recurrent.iter().any(|&r| r) || self.q4.ple.is_some()
    }

    fn as_moe(&self) -> Option<&dyn SupportsMoE> {
        (self.cfg.num_experts > 0).then_some(self)
    }
}

impl SupportsMoE for Qwen4ForCausalLM {
    fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    fn experts_per_tok(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    fn expert_prefix(&self, layer: usize, expert: usize) -> String {
        if let Some(ln) = self.names.layers.get(layer) {
            format!("{}.{expert}", ln.blob_prefix)
        } else {
            join(&self.prefix, &format!("blk.{layer}.experts.{expert}"))
        }
    }

    fn last_expert_usage(&self, layer: usize) -> Vec<u32> {
        self.last_usage
            .lock()
            .map(|u| u.get(layer).cloned().unwrap_or_default())
            .unwrap_or_default()
    }
}

impl SupportsRecurrentState for Qwen4ForCausalLM {
    fn snapshot_state_on_forward_stream(&self, _request_id: u64) {}
    fn restore_state_on_forward_stream(&self, _request_id: u64) {}
}

/// In-file MTP: the draft head is block `num_layers` (attention + MoE over
/// the hc-wide trunk residual). Drafting is left to the engine's n-gram path
/// until state snapshots are available; the block is exposed for verification.
impl SupportsMTP for Qwen4ForCausalLM {
    fn num_draft_tokens(&self) -> usize {
        1
    }

    fn draft(&self, _hidden: &TensorHandle, _backend: &dyn ComputeBackend) -> Result<TensorHandle> {
        Err(engine_core::EngineError::UnsupportedArchitecture(
            "qwen4exp MTP drafting needs recurrent-state snapshots; using n-gram drafting".into(),
        ))
    }
}
