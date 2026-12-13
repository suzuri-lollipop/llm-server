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

use engine_core::{
    CausalLM, ComputeBackend, EngineConfig, ForwardContext, KernelDispatchProfile, ModelConfig,
    Qwen4Config, Result, RopeType, SupportsMTP, SupportsRecurrentState, TensorHandle,
};

pub struct Qwen4ForCausalLM {
    cfg: ModelConfig,
    q4: Qwen4Config,
    prefix: String,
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
    let v = be.get_floats(x)?;
    Ok(TensorHandle::new(
        x.shape().to_vec(),
        Arc::new(v.iter().map(|a| a * s).collect::<Vec<f32>>()),
    ))
}

fn add_host(be: &dyn ComputeBackend, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
    be.add(a, b)
}

impl Qwen4ForCausalLM {
    pub fn new(config: &EngineConfig, prefix: &str) -> Self {
        Self {
            cfg: config.model.clone(),
            q4: config.model.qwen4.clone().expect("qwen4 config"),
            prefix: prefix.to_string(),
        }
    }

    /// Hyper-connection mixer over the residual `res` `[T, hc*n]`.
    /// Returns `(mixed [T, n], inject [T, hc])`.
    fn hc_mix(
        &self,
        be: &dyn ComputeBackend,
        res: &TensorHandle,
        lp: &str,
        which: &str,
        p: KernelDispatchProfile,
        has_inject: bool,
    ) -> Result<(TensorHandle, TensorHandle)> {
        let hc = self.q4.hc_count;
        let xn = be.rmsnorm_groups(
            res,
            &format!("{lp}.hc_{which}.norm"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let inv_hc = 1.0 / hc as f32;
        let (lo, inject) = if has_inject {
            // the loader split the merged [down | inject] rows into two weights
            let lo = scale_host(
                be,
                &linear(be, &xn, &format!("{lp}.hc_{which}.down"), p)?,
                inv_hc,
            )?;
            let inject = scale_host(
                be,
                &linear(be, &xn, &format!("{lp}.hc_{which}.inject"), p)?,
                inv_hc,
            )?;
            (lo, inject)
        } else {
            let lo = scale_host(
                be,
                &linear(be, &xn, &format!("{lp}.hc_{which}.down"), p)?,
                1.0 / hc as f32,
            )?;
            (lo, TensorHandle::matrix(0, 0, Arc::new(Vec::<f32>::new())))
        };
        let lo = be.silu(&lo)?;
        let gate = linear(be, &lo, &format!("{lp}.hc_{which}.up"), p)?;
        let gated = be.mul(&xn, &be.sigmoid(&gate)?)?;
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
        let w = scale_host(be, &be.sigmoid(inject)?, 2.0)?;
        be.add_grouped_scale(res, block, &w, self.q4.hc_count)
    }

    /// PLE n-gram hash embeddings; `table_rows` are gathered per token by the host side.
    fn ple(
        &self,
        be: &dyn ComputeBackend,
        res: &TensorHandle,
        table_rows: &TensorHandle,
        lp: &str,
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let hc = self.q4.hc_count;
        let key = be.rmsnorm_groups(
            &linear(be, table_rows, &format!("{lp}.ple.key_proj"), p)?,
            &format!("{lp}.ple.norm_key"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let query = be.rmsnorm_groups(
            res,
            &format!("{lp}.ple.norm_query"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let gate = be.ple_gate(&key, &query, hc)?;
        let value = linear(be, table_rows, &format!("{lp}.ple.value_proj"), p)?;
        let gated = be.mul_group_scale(&be.repeat_groups(&value, hc)?, &gate, hc)?;
        let normalized = be.rmsnorm_groups(
            &gated,
            &format!("{lp}.ple.norm_conv"),
            hc,
            self.cfg.rms_norm_eps,
        )?;
        let conv = be.depthwise_conv1d(
            &format!("{lp}.ple.conv"),
            &normalized,
            &format!("{lp}.ple.conv1d"),
            self.q4.ple.as_ref().map(|c| c.ngram_size).unwrap_or(1),
            ctx,
        )?;
        let conv = be.silu(&conv)?;
        add_host(be, &add_host(be, res, &gated)?, &conv)
    }

    /// Gated DeltaNet linear attention (one token at a time in sequence order).
    fn linear_attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        lp: &str,
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (h, d) = (self.q4.ssm_num_v_heads, self.q4.ssm_d_state);
        let qkv = linear(be, cur, &format!("{lp}.linear_attn.qkv_proj"), p)?; // [T, 3HD]
        let conv = be.depthwise_conv1d(
            &format!("{lp}.linear_attn.conv"),
            &qkv,
            &format!("{lp}.linear_attn.conv1d"),
            1,
            ctx,
        )?;
        let conv = be.silu(&conv)?;
        let (q, rest) = be.split_cols(&conv, h * d)?;
        let (k, v) = be.split_cols(&rest, h * d)?;
        let eps = self.cfg.rms_norm_eps;
        let (q, k) = (be.l2norm_groups(&q, h, eps)?, be.l2norm_groups(&k, h, eps)?);
        // the loader split [beta | alpha] into two weights
        let beta = be.sigmoid(&linear(be, cur, &format!("{lp}.linear_attn.beta_proj"), p)?)?; // [T, H]
        let alpha = linear(be, cur, &format!("{lp}.linear_attn.alpha_proj"), p)?; // [T, H]
                                                                                  // g = -exp(A_log) * softplus(alpha + dt_bias), per head (tiny [T, H] tensors: host)
        let dt_bias = be.get_floats(&be.embedding(&[0], &format!("{lp}.linear_attn.dt_bias"))?)?;
        let a_log = be.get_floats(&be.embedding(&[0], &format!("{lp}.linear_attn.a_log"))?)?;
        let av = be.get_floats(&alpha)?;
        let (rows, h) = (av.len() / dt_bias.len(), dt_bias.len());
        let mut g = vec![0f32; av.len()];
        for t in 0..rows {
            for hh in 0..h {
                let x = av[t * h + hh] + dt_bias[hh];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                g[t * h + hh] = a_log[hh] * sp;
            }
        }
        let g = TensorHandle::matrix(rows, h, Arc::new(g));
        let o = be.gated_delta_net(
            &format!("{lp}.linear_attn.state"),
            &q,
            &k,
            &v,
            &g,
            &beta,
            ctx,
        )?; // [T, H, D]
        let z = linear(be, cur, &format!("{lp}.linear_attn.gate_proj"), p)?; // [T, H*D]
        let normed = be.rmsnorm_per_head(&o, &format!("{lp}.linear_attn.norm"), eps, d)?;
        let out = be.mul(&normed, &be.sigmoid(&z)?)?;
        linear(be, &out, &format!("{lp}.linear_attn.out_proj"), p)
    }

    /// Full attention with sigmoid output gate.
    fn full_attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        lp: &str,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (dh, eps) = (self.cfg.head_dim(), self.cfg.rms_norm_eps);
        let q = linear(be, cur, &format!("{lp}.self_attn.q_proj"), p)?;
        let gate = linear(be, cur, &format!("{lp}.self_attn.gate_proj"), p)?;
        let k = linear(be, cur, &format!("{lp}.self_attn.k_proj"), p)?;
        let v = linear(be, cur, &format!("{lp}.self_attn.v_proj"), p)?;
        let q = be.rmsnorm_per_head(&q, &format!("{lp}.self_attn.q_norm"), eps, dh)?;
        let k = be.rmsnorm_per_head(&k, &format!("{lp}.self_attn.k_norm"), eps, dh)?;
        // IM-RoPE: for text tokens every section carries the same position, so
        // the rotation is the rotate-half (NEOX) one.
        let theta = self.cfg.rope_theta;
        let (q, k) = (
            be.rope(
                &q,
                positions,
                theta,
                RopeType::NeoX,
                dh,
                self.cfg.rope_dimension_count.unwrap_or(dh),
            )?,
            be.rope(
                &k,
                positions,
                theta,
                RopeType::NeoX,
                dh,
                self.cfg.rope_dimension_count.unwrap_or(dh),
            )?,
        );
        let a = be.attention(&q, &k, &v, &format!("{lp}.self_attn"), ctx)?;
        let a = be.mul(&a, &be.sigmoid(&gate)?)?;
        linear(be, &a, &format!("{lp}.self_attn.o_proj"), p)
    }

    fn ffn(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        lp: &str,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        if self.cfg.num_experts == 0 {
            let (g, u) = (
                linear(be, cur, &format!("{lp}.mlp.gate_proj"), p)?,
                linear(be, cur, &format!("{lp}.mlp.up_proj"), p)?,
            );
            return linear(be, &be.silu_mul(&g, &u)?, &format!("{lp}.mlp.down_proj"), p);
        }
        let k = self.cfg.num_experts_per_tok;
        let router = linear(be, cur, &format!("{lp}.mlp.gate"), p)?;
        let (ids, weights) = be.topk_softmax(&router, k, self.cfg.normalize_expert_weights)?;
        let mut out = be.moe(cur, &format!("{lp}.mlp.experts"), &ids, &weights, p)?;
        if self.cfg.shared_expert_intermediate_size > 0 {
            let (gate_w, up_w) = (
                format!("{lp}.mlp.shared_expert.gate_proj"),
                format!("{lp}.mlp.shared_expert.up_proj"),
            );
            let (g, u) = (linear(be, cur, &gate_w, p)?, linear(be, cur, &up_w, p)?);
            let act = be.silu_mul(&g, &u)?;
            let down = linear(be, &act, &format!("{lp}.mlp.shared_expert.down_proj"), p)?;
            let sg = be.sigmoid(&linear(
                be,
                cur,
                &format!("{lp}.mlp.shared_expert_gate"),
                p,
            )?)?;
            let shared = be.mul_rows(&down, &sg)?;
            out = be.add(&out, &shared)?;
        }
        Ok(out)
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
        let hc = self.q4.hc_count;
        let mp = join(&self.prefix, "model");
        let emb = be.embedding(input_ids, &format!("{mp}.embed_tokens"))?;
        let mut res = be.repeat_groups(&emb, hc)?; // [T, hc*n]
        for l in 0..self.cfg.num_layers {
            let lp = format!("{mp}.layers.{l}");
            if self.q4.is_ple(l) {
                let table_rows = be
                    .weight_shape(&format!("{mp}.ple_table"))
                    .map(|s| s[0])
                    .unwrap_or(1);
                let rows = self.ple_rows(input_ids, ctx, table_rows);
                // heads are gathered separately and concatenated per token
                let gathered = be.embedding(&rows, &format!("{mp}.ple_table"))?;
                let table = be.reshape(
                    &gathered,
                    input_ids.len(),
                    self.q4.ple_num_heads() * self.q4.ple.as_ref().map(|c| c.head_dim).unwrap_or(0),
                )?;
                res = self.ple(be, &res, &table, &lp, ctx, p)?;
            }
            let (cur, inject) = self.hc_mix(be, &res, &lp, "attn", p, true)?;
            let cur = if self.q4.is_recurrent(l) {
                self.linear_attention(be, &cur, &lp, ctx, p)?
            } else {
                self.full_attention(be, &cur, &lp, positions, ctx, p)?
            };
            res = self.hc_combine(be, &res, &cur, &inject)?;
            let (cur, inject) = self.hc_mix(be, &res, &lp, "ffn", p, true)?;
            let cur = self.ffn(be, &cur, &lp, p)?;
            res = self.hc_combine(be, &res, &cur, &inject)?;
        }
        let (cur, _) = self.hc_mix(be, &res, &mp, "head", p, false)?;
        let last: Vec<u32> = (0..ctx.seq_ids.len())
            .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
            .collect();
        let last = be.gather_rows(&cur, &last)?;
        be.lm_head(&last, p)
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        backend.embedding(input_ids, &join(&self.prefix, "model.embed_tokens"))
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        format!("{}.model.layers.{layer}.self_attn", self.prefix)
            .trim_start_matches('.')
            .to_string()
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
