//! Hy4-flash (`hy4flash`): Tencent's Hy4-flash as served by Basalt /
//! llama.cpp (`hy_v4_flash`).
//!
//! Clean-room implementation of the architecture from its description and
//! the llama.cpp graph (see `docs/hy4-flash.md`):
//!
//! * **Identity hyper-connections** (`iHC`): the residual is `hc_count`
//!   parallel streams. A mixer RMS-norms the flattened streams, scores them
//!   with one small matrix and derives a per-stream input gate (sigmoid plus
//!   epsilon) and output gate (`magnitude * sigmoid` plus epsilon). Every
//!   stream keeps its own residual; there is no cross-stream mix.
//! * **MLA over one latent**: a 512-wide compressed KV with a 64-wide roped
//!   key part; queries are absorbed (`w_k_b` folded into the query) so the
//!   attention reads one 576-value cache row per token. A learnable sink per
//!   head joins the softmax; a sigmoid gate scales the output; a sandwich
//!   norm follows the projection.
//! * **Hybrid sparse / window layers**: 12 layers keep every position and
//!   select 2,048 cells per query through a pooled indexer (4-position pools,
//!   511 best plus the query's own partial pool); up to 2,048 positions the
//!   selection keeps everything, so the layer is dense. 30 layers attend the
//!   last 512 positions.
//! * **Engram**: hashed 3-gram rows of one E4M3 table (16 rows of 96 per
//!   token) on four layers, gated into every stream.
//! * **Latent MoE**: sigmoid routing with a selection bias over 512 experts
//!   (top 16), normalized and scaled; the experts work in a 1,536-wide latent
//!   (down projection, experts, up projection) beside a full-width shared
//!   expert. Layer 0 is a dense FFN.
//!
//! Weight names are the pack's tensor names without `.weight` /
//! `.bias` (`blk.3.attn_output`, `output_norm`); see `basalt::load`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use engine_core::{
    CausalLM, ComputeBackend, DraftProposal, EngineConfig, EngineError, ForwardContext, Hy4Config,
    KernelDispatchProfile, ModelConfig, Result, SparseSelectionDevice, SupportsMoE, TensorHandle,
    VerifyForwardOutput,
};

/// Norm epsilon of the Engram module (the reference leaves eps unset, so
/// fp32 machine epsilon applies).
pub const ENGRAM_EPS: f32 = 1.1920929e-07;

pub struct Hy4ForCausalLM {
    cfg: ModelConfig,
    hy4: Hy4Config,
    /// Interned weight names (one allocation per layer and suffix).
    names: Mutex<HashMap<(usize, &'static str), Arc<str>>>,
    /// Per layer `[attn_pre, attn_post, ffn_pre, ffn_post]` and the head's
    /// scale as a last entry, read from the weights at the first forward.
    scales: Mutex<Option<Vec<[f32; 4]>>>,
    /// Per layer router selection bias `blk.{l}.exp_probs_b`, cached once on
    /// host so generic/CPU routing does not re-read from the device every step.
    router_biases: Mutex<Option<Vec<Option<Vec<f32>>>>>,
    /// Cached `[1, hidden]` DFly2 mask-token embedding on device so host-resident
    /// `token_embd` is not re-gathered and re-uploaded every speculative round.
    dfly_mask_emb: Mutex<Option<TensorHandle>>,
    /// KV block size of the scheduler configuration (the indexer caches
    /// mirror the attention caches' geometry).
    block_size: usize,
}

impl Hy4ForCausalLM {
    pub fn new(config: &EngineConfig, _prefix: &str) -> Self {
        Self {
            cfg: config.model.clone(),
            hy4: config.model.hy4.clone().expect("hy4flash config"),
            names: Mutex::new(HashMap::new()),
            scales: Mutex::new(None),
            router_biases: Mutex::new(None),
            dfly_mask_emb: Mutex::new(None),
            block_size: config.scheduler.block_size,
        }
    }

    fn cached_dfly_mask_emb(
        &self,
        be: &dyn ComputeBackend,
        mask_token_id: u32,
    ) -> Result<TensorHandle> {
        let mut guard = self.dfly_mask_emb.lock().expect("dfly_mask_emb");
        if let Some(ref h) = *guard {
            return Ok(h.clone());
        }
        let emb = be.embedding(&[mask_token_id], "token_embd")?;
        *guard = Some(emb.clone());
        Ok(emb)
    }

    fn n(&self, layer: usize, suffix: &'static str) -> Arc<str> {
        let mut cache = self.names.lock().expect("names");
        Arc::clone(cache.entry((layer, suffix)).or_insert_with(|| {
            let s: Arc<str> = if layer == usize::MAX {
                suffix.to_string().into()
            } else {
                format!("blk.{layer}.{suffix}").into()
            };
            s
        }))
    }

    /// Weight name for a global tensor (layer `usize::MAX`).
    fn g(&self, name: &'static str) -> Arc<str> {
        self.n(usize::MAX, name)
    }

    fn eps(&self) -> f32 {
        self.cfg.rms_norm_eps
    }

    /// The mixer scales: per layer `[attn_pre, attn_post, ffn_pre, ffn_post]`
    /// stored as `[attn_scale[0], attn_scale[1], ffn_scale[0], ffn_scale[1]]`,
    /// plus the head's scale as a last entry.
    #[allow(clippy::needless_range_loop)]
    fn mixer_scales(&self, be: &dyn ComputeBackend) -> Result<Vec<[f32; 4]>> {
        let mut guard = self.scales.lock().expect("scales");
        if let Some(s) = guard.as_ref() {
            return Ok(s.clone());
        }
        let layers = self.cfg.num_layers;
        let mut out = Vec::with_capacity(layers + 1);
        let read = |p: &str| -> Result<[f32; 2]> {
            let t = be.embedding(&[0], p)?;
            let v = be.get_floats(&t)?;
            Ok([
                v.first().copied().unwrap_or(1.0),
                v.get(1).copied().unwrap_or(1.0),
            ])
        };
        for l in 0..layers {
            let a = read(&format!("blk.{l}.hc_attn_scale"))?;
            let f = read(&format!("blk.{l}.hc_ffn_scale"))?;
            out.push([a[0], a[1], f[0], f[1]]);
        }
        let h = read("output_hc_scale")?;
        out.push([h[0], 1.0, 1.0, 1.0]);
        *guard = Some(out.clone());
        Ok(out)
    }

    /// Router selection bias per layer (cached once on host for the fallback path).
    fn router_bias(&self, be: &dyn ComputeBackend, layer: usize, e: usize) -> Option<Vec<f32>> {
        let mut guard = self.router_biases.lock().expect("router_biases");
        let vec = guard.get_or_insert_with(|| {
            (0..self.cfg.num_layers)
                .map(|l| {
                    let name = self.n(l, "exp_probs_b");
                    if !be.has_weight(&name) {
                        return None;
                    }
                    be.embedding(&[0], &name)
                        .and_then(|t| be.get_floats(&t))
                        .ok()
                })
                .collect()
        });
        vec.get(layer)
            .and_then(|o| o.as_ref())
            .filter(|b| b.len() == e)
            .cloned()
    }

    /// Stream-wise RMSNorm of `x` `[T, hc * n]`: every stream normalized
    /// over its own `n` values, no weight.
    fn norm_streams(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        hc: usize,
        n: usize,
    ) -> Result<TensorHandle> {
        let t = x.shape()[0];
        let flat = be.reshape(x, t * hc, n)?;
        let normed = be.rmsnorm_plain(&flat, ENGRAM_EPS)?;
        be.reshape(&normed, t, hc * n)
    }

    /// Hyper-connection mixer over the streams `x` `[T, hc * n]`:
    /// `flat = rms(x)`, `mixes = fn . flat`, and the gates
    /// `pre = sigmoid(mixes[:hc] * s_pre + base_pre) + eps`,
    /// `post = magnitude * sigmoid(mixes[hc:] * s_post + base_post) + eps`.
    /// Returns `(cur = sum_i x_i pre_i [T, n], post [T, hc])`.
    fn hc_pre(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        lp: &str,
        which: &'static str,
        scales: [f32; 2],
        p: KernelDispatchProfile,
    ) -> Result<(TensorHandle, TensorHandle)> {
        let hc = self.hy4.hc_count;
        let fn_name = format!("{lp}.hc_{which}_fn");
        let base_pre = format!("{lp}.hc_{which}_base.pre");
        let base_post = format!("{lp}.hc_{which}_base.post");
        if let Some(fused) = be.hy4_hc_pre(
            x,
            &fn_name,
            &base_pre,
            &base_post,
            scales[0],
            scales[1],
            hc,
            self.hy4.hc_magnitude,
            self.hy4.hc_eps,
            self.eps(),
            p,
        )? {
            return Ok(fused);
        }
        let n = self.cfg.hidden_size;
        let t = x.shape()[0];
        let flat = be.reshape(x, t, hc * n)?;
        let normed = be.rmsnorm_plain(&flat, self.eps())?;
        let mixes = be.linear(&normed, &fn_name, p)?; // [T, 2hc]
        let (pre_raw, post_raw) = be.split_cols(&mixes, hc)?;
        let pre = be.add_bias(&be.scale(&pre_raw, scales[0])?, &base_pre)?;
        let pre = be.add_scalar(&be.sigmoid(&pre)?, self.hy4.hc_eps)?;
        let post = be.add_bias(&be.scale(&post_raw, scales[1])?, &base_post)?;
        let post = be.scale(&be.sigmoid(&post)?, self.hy4.hc_magnitude)?;
        let post = be.add_scalar(&post, self.hy4.hc_eps)?;
        // cur = sum_i x_i * pre_i  (group_mean scales by 1/hc; undo it)
        let weighted = be.mul_group_scale(x, &pre, hc)?;
        let cur = be.scale(&be.group_mean(&weighted, hc)?, hc as f32)?;
        Ok((cur, post))
    }

    /// Fused hyper-connection pre-mixer + trailing RMSNorm (`attn_norm` or `ffn_norm`).
    #[allow(clippy::too_many_arguments)]
    fn hc_pre_norm(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        lp: &str,
        which: &'static str,
        norm_weight: &str,
        scales: [f32; 2],
        p: KernelDispatchProfile,
    ) -> Result<(TensorHandle, TensorHandle)> {
        let hc = self.hy4.hc_count;
        let fn_name = format!("{lp}.hc_{which}_fn");
        let base_pre = format!("{lp}.hc_{which}_base.pre");
        let base_post = format!("{lp}.hc_{which}_base.post");
        if let Some(fused) = be.hy4_hc_pre_norm(
            x,
            &fn_name,
            &base_pre,
            &base_post,
            norm_weight,
            scales[0],
            scales[1],
            hc,
            self.hy4.hc_magnitude,
            self.hy4.hc_eps,
            self.eps(),
            p,
        )? {
            return Ok(fused);
        }
        let (cur, post) = self.hc_pre(be, x, lp, which, scales, p)?;
        let cur = be.rmsnorm(&cur, norm_weight, self.eps())?;
        Ok((cur, post))
    }

    /// `x_i += cur * post_i` for every stream.
    #[allow(dead_code)]
    fn hc_post(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        cur: &TensorHandle,
        post: &TensorHandle,
    ) -> Result<TensorHandle> {
        be.add_grouped_scale(x, cur, post, self.hy4.hc_count)
    }

    /// Engram module of `module` over the streams `x`: hashed rows of the
    /// table, normed per row and scaled by the head weights, a fused
    /// key/value projection with bias, DeepSeek's gate, and the delta
    /// `rms(value) * pre_gamma * (gate + hc_scale)` masked by validity.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    fn engram(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        input_ids: &[u32],
        ctx: &ForwardContext,
        layer: usize,
        module: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let eng = self.hy4.engram.as_ref().expect("engram");
        let cols = eng.num_heads();
        if !ctx.seq_ids.is_empty() && ctx.seq_ids.len() != ctx.seq_lens.len() {
            return Err(EngineError::InvalidArgument(format!(
                "engram: seq_ids len {} != seq_lens len {}",
                ctx.seq_ids.len(),
                ctx.seq_lens.len()
            )));
        }
        // row ids and validity per token (zero per-token heap allocations)
        let t = input_ids.len();
        let mut rows: Vec<u32> = vec![0u32; t * cols];
        let mut valid: Vec<f32> = Vec::with_capacity(t);
        let mut all_valid = true;
        let mut all_scratch: Vec<u32> = Vec::new();
        let mut tok_idx = 0usize;
        for seq in 0..ctx.seq_lens.len() {
            let (qs, qe) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let hist = ctx.history.get(seq).map(|h| h.as_slice()).unwrap_or(&[]);
            let base = hist.len();
            let all_slice: &[u32] = if hist.is_empty() {
                &input_ids[qs..qe]
            } else {
                all_scratch.clear();
                all_scratch.reserve(base + (qe - qs));
                all_scratch.extend_from_slice(hist);
                all_scratch.extend_from_slice(&input_ids[qs..qe]);
                &all_scratch
            };
            for i in qs..qe {
                let pos_in_all = i - qs + base;
                let start = pos_in_all.saturating_sub(eng.ngram_size - 1);
                let prev = &all_slice[start..pos_in_all];
                let v = eng.hash_into(
                    module,
                    input_ids[i],
                    prev,
                    &mut rows[tok_idx * cols..(tok_idx + 1) * cols],
                );
                if !v {
                    all_valid = false;
                }
                valid.push(if v { 1.0 } else { 0.0 });
                tok_idx += 1;
            }
        }
        const ENGRAM_SUB_CHUNK: usize = 512;
        if t > ENGRAM_SUB_CHUNK {
            let mut parts = Vec::with_capacity(t.div_ceil(ENGRAM_SUB_CHUNK));
            for s0 in (0..t).step_by(ENGRAM_SUB_CHUNK) {
                let s1 = (s0 + ENGRAM_SUB_CHUNK).min(t);
                let sub_t = s1 - s0;
                let x_sub = be.slice_rows(x, s0, sub_t)?;
                let sub_valid = &valid[s0..s1];
                let sub_all_valid = all_valid || sub_valid.iter().all(|&v| v == 1.0);
                let part = self.engram_chunk(
                    be,
                    &x_sub,
                    &rows[s0 * cols..s1 * cols],
                    sub_valid,
                    sub_all_valid,
                    layer,
                    p,
                )?;
                parts.push(part);
            }
            let refs: Vec<&TensorHandle> = parts.iter().collect();
            return be.concat_rows(&refs);
        }
        self.engram_chunk(be, x, &rows, &valid, all_valid, layer, p)
    }

    #[allow(clippy::too_many_arguments)]
    fn engram_chunk(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        rows: &[u32],
        valid: &[f32],
        all_valid: bool,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let eng = self.hy4.engram.as_ref().expect("engram");
        let (hc, n) = (self.hy4.hc_count, self.cfg.hidden_size);
        let cols = eng.num_heads();
        let t = valid.len();
        let gathered = be.embedding(rows, "per_layer_token_embd")?; // [T*cols, 96]
        let table = be.reshape(&gathered, t, cols * eng.head_dim)?;
        let r = be.rmsnorm_groups(
            &table,
            &self.n(layer, "engram_lookup_norm"),
            cols,
            ENGRAM_EPS,
        )?;
        let (valid_t, r) = if all_valid {
            (None, r)
        } else {
            let vt = be.host_tensor(t, 1, valid.to_vec())?;
            let r_masked = be.mul_rows(&r, &vt)?;
            (Some(vt), r_masked)
        };
        let kv = be.linear(&r, &self.n(layer, "engram_kv"), p)?; // [T, n*(hc+1)]
        let kv = be.add_bias(&kv, &self.n(layer, "engram_kv_b"))?;
        let (key, value) = be.split_cols(&kv, n * hc)?; // key [T, hc*n], value [T, n]
        drop(kv);
        // gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)),
        // dot = rms(x) . (egate * rms(key)) / sqrt(n)
        let xn = be.rmsnorm_groups(x, &self.n(layer, "engram_gate"), hc, ENGRAM_EPS)?;
        let keyn = self.norm_streams(be, &key, hc, n)?;
        drop(key);
        let gate = be.ple_gate(&xn, &keyn, hc)?; // [T, hc]
        drop(xn);
        drop(keyn);
        let signal = be.rmsnorm(&value, &self.n(layer, "engram_pre_gamma"), ENGRAM_EPS)?; // [T, n]
        drop(value);
        if let Some(fused) = be.hy4_engram_apply(
            x,
            &signal,
            &gate,
            &self.n(layer, "engram_hc_scale"),
            valid_t.as_ref(),
            hc,
        )? {
            return Ok(fused);
        }
        // the gate is per stream: [T, hc] -> [T*hc, 1] -> [T*hc, n] -> [T, hc*n],
        // so stream s's gate precedes its n channels (repeat_groups copies rows)
        let gate_wide = be.reshape(
            &be.repeat_groups(&be.reshape(&gate, t * hc, 1)?, n)?,
            t,
            hc * n,
        )?;
        let scale = be.add_bias(&gate_wide, &self.n(layer, "engram_hc_scale"))?; // [T, hc*n]
        drop(gate_wide);
        let delta = be.mul(&be.repeat_groups(&signal, hc)?, &scale)?;
        drop(scale);
        let delta = match valid_t {
            Some(ref vt) => be.mul_rows(&delta, vt)?,
            None => delta,
        };
        be.add(x, &delta)
    }

    /// Rope on the trailing `rot` of every `head`-wide head in `x` `[T, H*head]`
    /// (the leading part passes through): rows are reinterpreted as `[T*H*2,
    /// head/2]` so that every second half-row is rotated and the others see
    /// position 0 (an identity rotation).
    #[allow(clippy::too_many_arguments)]
    fn rope_tail(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head: usize,
        rot: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        be.rope_tail(x, positions, heads, head, rot, theta)
    }

    /// MLA attention of one layer over `cur` (the normed block input).
    /// When `export_sel` is `Some((rows, dst_host, dst_dev))`, saves the sparse
    /// indexer selection for each flat row in `rows` (empty `Vec` / `None` when
    /// dense) so DFly2 can reuse the target's exact selections without re-running
    /// the indexer. On CUDA, `dst_dev` carries zero-sync GPU-resident handles.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
        export_sel: Option<(
            &[u32],
            &mut Vec<Vec<i32>>,
            &mut Vec<Option<(SparseSelectionDevice, usize)>>,
        )>,
    ) -> Result<TensorHandle> {
        // Sub-chunk large prefills (both single-sequence and multi-sequence)
        // inside attention: keep <=1536 single-pass (1k-solo avoids any split),
        // and cap larger chunks at 1024 so 64-head MLA scratch stays comfortably
        // within the GPU0 reserve even under concurrent multi-request prefills.
        let t = positions.len();
        let attn_sub_chunk = if t <= 1536 { 1536 } else { 1024 };
        if t > attn_sub_chunk {
            let mut out_parts: Vec<TensorHandle> = Vec::with_capacity(t.div_ceil(attn_sub_chunk));
            let mut export_sel = export_sel;
            if let Some((rows, dst_host, dst_dev)) = export_sel.as_mut() {
                dst_host.clear();
                dst_host.resize(rows.len(), Vec::new());
                dst_dev.clear();
                dst_dev.resize(rows.len(), None);
            }
            let n_seqs = ctx.seq_lens.len();
            let max_blocks = ctx.max_blocks_per_seq;
            for s0 in (0..t).step_by(attn_sub_chunk) {
                let s1 = (s0 + attn_sub_chunk).min(t);
                let sub_t = s1 - s0;
                let cur_sub = be.slice_rows(cur, s0, sub_t)?;
                let mut sub_cu: Vec<i32> = Vec::with_capacity(n_seqs + 1);
                sub_cu.push(0);
                let mut sub_seq_lens: Vec<i32> = Vec::with_capacity(n_seqs);
                let mut sub_block_tables: Vec<i32> = Vec::with_capacity(n_seqs * max_blocks);
                let mut sub_seq_ids: Vec<u64> = Vec::with_capacity(n_seqs);
                for seq in 0..n_seqs {
                    let qs = ctx.cu_seqlens_q[seq] as usize;
                    let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                    if qe <= s0 || qs >= s1 {
                        continue;
                    }
                    let lo = qs.max(s0);
                    let hi = qe.min(s1);
                    let sub_n = hi - lo;
                    let prev = *sub_cu.last().unwrap();
                    sub_cu.push(prev + sub_n as i32);
                    sub_seq_lens.push(ctx.seq_lens[seq] - (qe - hi) as i32);
                    if max_blocks > 0 {
                        let base = seq * max_blocks;
                        sub_block_tables
                            .extend_from_slice(&ctx.block_tables[base..base + max_blocks]);
                    }
                    sub_seq_ids.push(ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64));
                }
                let sub_max_seq = sub_seq_lens.iter().copied().max().unwrap_or(0) as usize;
                let sub_ctx = ForwardContext {
                    cu_seqlens_q: &sub_cu,
                    slot_mapping: &ctx.slot_mapping[s0..s1],
                    seq_lens: &sub_seq_lens,
                    block_tables: &sub_block_tables,
                    max_seq_len: sub_max_seq,
                    seq_ids: &sub_seq_ids,
                    ..*ctx
                };
                let part = if let Some((rows, dst_host, dst_dev)) = export_sel.as_mut() {
                    let mut sub_rows = Vec::new();
                    let mut orig_idx = Vec::new();
                    for (idx, &r) in rows.iter().enumerate() {
                        let ru = r as usize;
                        if ru >= s0 && ru < s1 {
                            sub_rows.push((ru - s0) as u32);
                            orig_idx.push(idx);
                        }
                    }
                    if sub_rows.is_empty() {
                        self.attention_chunk(
                            be,
                            &cur_sub,
                            layer,
                            &positions[s0..s1],
                            &sub_ctx,
                            p,
                            None,
                        )?
                    } else {
                        let mut sub_dst_host = Vec::new();
                        let mut sub_dst_dev = Vec::new();
                        let res = self.attention_chunk(
                            be,
                            &cur_sub,
                            layer,
                            &positions[s0..s1],
                            &sub_ctx,
                            p,
                            Some((&sub_rows, &mut sub_dst_host, &mut sub_dst_dev)),
                        )?;
                        for (k, &oi) in orig_idx.iter().enumerate() {
                            if let Some(sel) = sub_dst_host.get(k) {
                                dst_host[oi] = sel.clone();
                            }
                            if let Some(dev) = sub_dst_dev.get(k) {
                                dst_dev[oi] = dev.clone();
                            }
                        }
                        res
                    }
                } else {
                    self.attention_chunk(
                        be,
                        &cur_sub,
                        layer,
                        &positions[s0..s1],
                        &sub_ctx,
                        p,
                        None,
                    )?
                };
                out_parts.push(part);
            }
            let refs: Vec<&TensorHandle> = out_parts.iter().collect();
            return be.concat_rows(&refs);
        }
        self.attention_chunk(be, cur, layer, positions, ctx, p, export_sel)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    #[allow(clippy::type_complexity)]
    fn attention_chunk(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
        export_sel: Option<(
            &[u32],
            &mut Vec<Vec<i32>>,
            &mut Vec<Option<(SparseSelectionDevice, usize)>>,
        )>,
    ) -> Result<TensorHandle> {
        let h4 = &self.hy4;
        let heads = h4.heads(layer);
        let (nope, rope) = (h4.key_length_mla - h4.rope_dim, h4.rope_dim);
        let kv_lora = h4.kv_lora_rank;
        let theta = if h4.is_swa(layer) {
            h4.rope_theta_swa
        } else {
            h4.rope_theta
        };
        // Fuse q_a, kv_a_mqa, and attn_gate over the same `cur`
        let n_qa = self.n(layer, "attn_q_a");
        let n_kva = self.n(layer, "attn_kv_a_mqa");
        let n_gate = self.n(layer, "attn_gate");
        let projs = be.linears(cur, &[&n_qa, &n_kva, &n_gate], p)?;
        let (qr_raw, kv_pe, gate_raw) = (&projs[0], &projs[1], &projs[2]);
        // q: low-rank query, per head [nope | rope]
        let qr = be.rmsnorm(qr_raw, &self.n(layer, "attn_q_a_norm"), self.eps())?;
        let q_raw = be.linear(&qr, &self.n(layer, "attn_q_b"), p)?; // [T, H*key_mla]
        let q = self.rope_tail(be, &q_raw, positions, heads, h4.key_length_mla, rope, theta)?;
        drop(q_raw);
        // k / v: fused [rmsnorm(c_kv) | rope(k_pe)] -> [T, 576]
        let k = be.hy4_kv_norm_rope(
            kv_pe,
            &self.n(layer, "attn_kv_a_norm"),
            positions,
            kv_lora,
            rope,
            theta,
            self.eps(),
        )?;
        // sparse selection for long contexts
        let export_rows = export_sel.as_ref().map(|(r, _, _)| *r);
        let sel_result = if h4.is_indexed(layer) {
            self.indexer_select(be, cur, &qr, positions, ctx, layer, p, export_rows)?
        } else {
            IndexerSelection::Dense
        };
        if let Some((rows, dst_host, dst_dev)) = export_sel {
            dst_host.clear();
            dst_host.reserve(rows.len());
            dst_dev.clear();
            dst_dev.reserve(rows.len());
            match &sel_result {
                IndexerSelection::Host(lists) => {
                    for &r in rows {
                        dst_host.push(lists.get(r as usize).cloned().unwrap_or_default());
                        dst_dev.push(None);
                    }
                }
                IndexerSelection::Device { exported } => {
                    dst_host.extend(exported.iter().cloned());
                    dst_dev.resize(rows.len(), None);
                }
                IndexerSelection::DeviceHandle { handle } => {
                    dst_host.resize(rows.len(), Vec::new());
                    if let Some(h) = handle {
                        for i in 0..rows.len() {
                            if i < h.num_rows {
                                dst_dev.push(Some((h.clone(), i)));
                            } else {
                                dst_dev.push(None);
                            }
                        }
                    } else {
                        dst_dev.resize(rows.len(), None);
                    }
                }
                IndexerSelection::Dense => {
                    dst_host.resize(rows.len(), Vec::new());
                    dst_dev.resize(rows.len(), None);
                }
            }
        }
        let selected_host = match &sel_result {
            IndexerSelection::Host(lists) => Some(lists.as_slice()),
            IndexerSelection::Dense
            | IndexerSelection::Device { .. }
            | IndexerSelection::DeviceHandle { .. } => None,
        };
        let window = if h4.is_swa(layer) {
            h4.sliding_window
        } else {
            0
        };
        let lp = format!("blk.{layer}.attn");
        let attn = be.mla_block(
            &q,
            &k,
            &lp,
            &self.n(layer, "attn_k_b"),
            &self.n(layer, "attn_v_b"),
            ctx,
            kv_lora,
            h4.key_length_mla,
            nope,
            h4.value_length_mla,
            h4.key_length_mla,
            &self.n(layer, "attn_sinks"),
            window,
            selected_host,
        )?; // [T, H*value_mla]
        let attn = be.mul_sigmoid(&attn, gate_raw)?;
        be.linear(&attn, &self.n(layer, "attn_output"), p)
    }

    /// The pooled indexer of a sparse layer: writes every new token's
    /// `[value | gate]` row to the layer's indexer cache and, when a query
    /// has more pools before it than the selection keeps, picks the cells it
    /// attends. Returns `None` when every query keeps everything (dense).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    fn indexer_select(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        qr: &TensorHandle,
        positions: &[u32],
        ctx: &ForwardContext,
        layer: usize,
        p: KernelDispatchProfile,
        export_rows: Option<&[u32]>,
    ) -> Result<IndexerSelection> {
        let h4 = &self.hy4;
        let idx_dim = h4.indexer_key_length;
        let kpool = h4.indexer_kpool;
        let main = format!("blk.{layer}.attn");
        let cache_prefix = format!("blk.{layer}.attn.indexer");
        // key side of the new tokens
        let ik = be.linear(cur, &self.n(layer, "indexer.attn_k"), p)?;
        let ik = be.rmsnorm(&ik, &self.n(layer, "indexer.k_norm"), self.eps())?;
        let n_iv = self.n(layer, "indexer_compressor_value");
        let n_ig = self.n(layer, "indexer_compressor_gate");
        let vg = be.linears(&ik, &[&n_iv, &n_ig], p)?;
        let packed = be.concat_cols(&vg[0], &vg[1])?; // [T, 2*idx_dim]
        let longest = ctx.seq_lens.iter().copied().max().unwrap_or(0) as usize;
        // a query at rank r sees r / kpool pools before it; every pool fits
        // while r < kpool * (top_k / kpool - select_tail)
        let keep_pools = h4.indexer_top_k / kpool - usize::from(h4.indexer_select_tail);

        // Fast incremental path: stores ONLY completed 4-token FP16 pooled keys
        // (16x smaller than raw FP32 [val|gate] cache, O(1) per decode token!)
        // and scores paged pooled keys directly on GPU up to 262k+ context.
        let used_incremental = be.hy4_indexer_update_pools(
            &main,
            &packed,
            positions,
            ctx,
            &self.n(layer, "indexer_compressor_ape"),
            &self.n(layer, "indexer_compressor_norm"),
            kpool,
            idx_dim,
            h4.rope_dim,
            h4.rope_theta,
            self.eps(),
        )?;
        if used_incremental {
            if longest <= keep_pools * kpool {
                return Ok(IndexerSelection::Dense);
            }
            let heads = h4.indexer_heads;
            let rope = h4.rope_dim;
            let iq = be.linear(qr, &self.n(layer, "indexer.attn_q_b"), p)?;
            let iq = self.rope_tail(be, &iq, positions, heads, idx_dim, rope, h4.rope_theta)?;
            let w = be.linear(cur, &self.n(layer, "indexer.proj"), p)?;
            let w = be.scale(&w, 1.0 / ((idx_dim * heads) as f32).sqrt())?;
            let max_sel = (keep_pools + 1) * kpool;
            if let Some(handle) = be.hy4_indexer_paged_select_device_handle(
                &main,
                &iq,
                &w,
                ctx,
                kpool,
                heads,
                idx_dim,
                keep_pools,
                max_sel,
                export_rows,
            )? {
                return Ok(IndexerSelection::DeviceHandle { handle });
            }
            if let Some(exported) = be.hy4_indexer_paged_select_device(
                &main,
                &iq,
                &w,
                ctx,
                kpool,
                heads,
                idx_dim,
                keep_pools,
                max_sel,
                export_rows,
            )? {
                return Ok(IndexerSelection::Device { exported });
            }
            if let Some(top_pools) =
                be.hy4_indexer_paged_topk(&main, &iq, &w, ctx, kpool, heads, idx_dim, keep_pools)?
            {
                let bs = self.cfg_block_size(ctx);
                let ranks: Vec<(usize, usize)> = token_seqs(ctx)
                    .iter()
                    .map(|&(seq, j)| {
                        let kv_len = ctx.seq_lens[seq] as usize;
                        let n_new =
                            ctx.cu_seqlens_q[seq + 1] as usize - ctx.cu_seqlens_q[seq] as usize;
                        (seq, kv_len - n_new + j)
                    })
                    .collect();
                let mut selected: Vec<Vec<i32>> = Vec::with_capacity(ranks.len());
                for (ti, &(seq, rank)) in ranks.iter().enumerate() {
                    let group = rank / kpool;
                    let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
                    let mut cells: Vec<i32> = Vec::with_capacity(h4.indexer_top_k);
                    for &g in &top_pools[ti] {
                        let base_pos = g * kpool;
                        let blk = table[base_pos / bs] * bs as i32;
                        let off = (base_pos % bs) as i32;
                        for m in 0..kpool as i32 {
                            cells.push(blk + off + m);
                        }
                    }
                    for m in 0..kpool {
                        let rm = group * kpool + m;
                        if rm <= rank {
                            cells.push(table[rm / bs] * bs as i32 + (rm % bs) as i32);
                        }
                    }
                    cells.dedup();
                    selected.push(cells);
                }
                return Ok(IndexerSelection::Host(selected));
            }
            return Err(EngineError::Backend(format!(
                "hy4_indexer_paged_topk returned None after hy4_indexer_update_pools succeeded for {main}"
            )));
        }

        // Generic / CPU fallback: keep raw [val|gate] rows in a shadow KV cache.
        let blocks = be.kv_num_blocks(&main).ok_or_else(|| {
            EngineError::Backend(format!(
                "no KV cache for {main}; allocate it before the first forward"
            ))
        })?;
        if be.kv_num_blocks(&cache_prefix) != Some(blocks) {
            be.allocate_kv_cache(
                &cache_prefix,
                blocks,
                self.cfg_block_size(ctx),
                1,
                2 * idx_dim,
            )?;
        }
        be.kv_write_rows(&cache_prefix, &packed, ctx.slot_mapping)?;
        if longest <= keep_pools * kpool {
            return Ok(IndexerSelection::Dense);
        }
        // query and weights
        let heads = h4.indexer_heads;
        let rope = h4.rope_dim;
        let iq = be.linear(qr, &self.n(layer, "indexer.attn_q_b"), p)?; // [T, heads*idx_dim]
        let iq = self.rope_tail(be, &iq, positions, heads, idx_dim, rope, h4.rope_theta)?;
        let w = be.linear(cur, &self.n(layer, "indexer.proj"), p)?; // [T, heads]
        let w = be.scale(&w, 1.0 / ((idx_dim * heads) as f32).sqrt())?;
        // pools: groups of kpool consecutive positions of each sequence
        let bs = self.cfg_block_size(ctx);
        let mut pool_slots: Vec<[i32; 4]> = Vec::new();
        let mut pool_pos: Vec<u32> = Vec::new();
        // pools of each sequence, in order
        let mut seq_pools: Vec<Vec<usize>> = Vec::with_capacity(ctx.seq_lens.len());
        for seq in 0..ctx.seq_lens.len() {
            let kv_len = ctx.seq_lens[seq] as usize;
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            let slot_of = |pos: usize| -> i32 { table[pos / bs] * bs as i32 + (pos % bs) as i32 };
            let mut mine = Vec::with_capacity(kv_len / kpool + 1);
            for g in 0..kv_len / kpool {
                let mut s = [0i32; 4];
                for m in 0..kpool {
                    s[m] = slot_of(g * kpool + m);
                }
                mine.push(pool_slots.len());
                pool_slots.push(s);
                pool_pos.push((g * kpool) as u32);
            }
            seq_pools.push(mine);
        }
        let n_pool = pool_slots.len();
        if n_pool == 0 {
            return Ok(IndexerSelection::Dense);
        }
        // pooled keys: softmax over the members of (gate + position bias)
        // per channel, weighted sum of the values, norm, rope at the first member
        let flat_slots: Vec<i32> = pool_slots.iter().flat_map(|s| s.iter().copied()).collect();
        let pooled = if let Some(p_gpu) = be.hy4_indexer_pool(
            &cache_prefix,
            &flat_slots,
            &self.n(layer, "indexer_compressor_ape"),
            n_pool,
            kpool,
            idx_dim,
        )? {
            p_gpu
        } else {
            let rows = be.kv_read_rows(&cache_prefix, &flat_slots)?; // [n_pool*kpool, 2*idx_dim]
            let rows = be.get_floats(&rows)?;
            let ape = be.get_floats(&be.embedding(
                &(0..kpool as u32).collect::<Vec<_>>(),
                &self.n(layer, "indexer_compressor_ape"),
            )?)?;
            let mut pooled = vec![0f32; n_pool * idx_dim];
            for pi in 0..pool_slots.len() {
                for c in 0..idx_dim {
                    let mut logits = [0f32; 8];
                    for m in 0..kpool {
                        let r = (pi * kpool + m) * 2 * idx_dim;
                        logits[m] = rows[r + idx_dim + c] + ape[m * idx_dim + c];
                    }
                    let max = logits[..kpool]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for m in 0..kpool {
                        logits[m] = (logits[m] - max).exp();
                        sum += logits[m];
                    }
                    let mut v = 0f32;
                    for m in 0..kpool {
                        let r = (pi * kpool + m) * 2 * idx_dim;
                        v += (logits[m] / sum) * rows[r + c];
                    }
                    pooled[pi * idx_dim + c] = v;
                }
            }
            be.host_tensor(n_pool, idx_dim, pooled)?
        };
        let pooled = be.rmsnorm(
            &pooled,
            &self.n(layer, "indexer_compressor_norm"),
            self.eps(),
        )?;
        let pooled = self.rope_tail(be, &pooled, &pool_pos, 1, idx_dim, rope, h4.rope_theta)?;
        // token -> (sequence, rank)
        let ranks: Vec<(usize, usize)> = token_seqs(ctx)
            .iter()
            .map(|&(seq, j)| {
                let kv_len = ctx.seq_lens[seq] as usize;
                let n_new = ctx.cu_seqlens_q[seq + 1] as usize - ctx.cu_seqlens_q[seq] as usize;
                (seq, kv_len - n_new + j)
            })
            .collect();
        // Prefer GPU-side exact scoring + top-K selection (zero D2H of iq/pooled/w!).
        let seq_pool_off: Vec<i32> = seq_pools
            .iter()
            .map(|v| v.first().copied().unwrap_or(0) as i32)
            .collect();
        let tok_seq: Vec<i32> = ranks.iter().map(|&(s, _)| s as i32).collect();
        let tok_vis: Vec<i32> = ranks
            .iter()
            .map(|&(s, r)| (r / kpool).min(seq_pools[s].len()) as i32)
            .collect();
        if let Some(top_pools) = be.hy4_indexer_topk(
            &iq,
            &w,
            &pooled,
            &tok_seq,
            &tok_vis,
            &seq_pool_off,
            heads,
            idx_dim,
            keep_pools,
        )? {
            let mut selected: Vec<Vec<i32>> = Vec::with_capacity(ranks.len());
            for (ti, &(seq, rank)) in ranks.iter().enumerate() {
                let group = rank / kpool;
                let mut cells: Vec<i32> = Vec::with_capacity(h4.indexer_top_k);
                for &pool in &top_pools[ti] {
                    cells.extend_from_slice(&pool_slots[pool]);
                }
                let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
                for m in 0..kpool {
                    let rm = group * kpool + m;
                    if rm <= rank {
                        cells.push(table[rm / bs] * bs as i32 + (rm % bs) as i32);
                    }
                }
                cells.dedup();
                selected.push(cells);
            }
            return Ok(IndexerSelection::Host(selected));
        }
        // CPU fallback: scores: sum_h w[t,h] * relu(iq[t,h,:] . pooled[pool,:]), masked
        // to the pools before the query of its own sequence
        let iq = be.get_floats(&iq)?;
        let w = be.get_floats(&w)?;
        let pooled = be.get_floats(&pooled)?;
        // every query scores the pools of its sequence in parallel (a
        // 1K-token chunk against a long context is billions of multiply-adds)
        use rayon::prelude::*;
        let selected: Vec<Vec<i32>> = ranks
            .par_iter()
            .enumerate()
            .map(|(ti, &(seq, rank))| {
                let group = rank / kpool;
                let pools = &seq_pools[seq];
                let visible = group.min(pools.len());
                let score = |pool: usize| -> f32 {
                    let mut s = 0f32;
                    for h in 0..heads {
                        let qo = ti * heads * idx_dim + h * idx_dim;
                        let po = pool * idx_dim;
                        let mut dot = 0f32;
                        for d in 0..idx_dim {
                            dot += iq[qo + d] * pooled[po + d];
                        }
                        if dot > 0.0 {
                            s += w[ti * heads + h] * dot;
                        }
                    }
                    s
                };
                let mut scored: Vec<(f32, usize)> =
                    (0..visible).map(|g| (score(pools[g]), pools[g])).collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut cells: Vec<i32> = Vec::with_capacity(h4.indexer_top_k);
                for (_, pool) in scored.iter().take(keep_pools) {
                    cells.extend_from_slice(&pool_slots[*pool]);
                }
                // the query's own partial pool, up to the query itself (the
                // reference pads the missing members with the query's own cell,
                // which the mask counts once; the cell is already in the tail)
                let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
                for m in 0..kpool {
                    let rm = group * kpool + m;
                    if rm <= rank {
                        cells.push(table[rm / bs] * bs as i32 + (rm % bs) as i32);
                    }
                }
                cells.dedup();
                cells
            })
            .collect();
        Ok(IndexerSelection::Host(selected))
    }

    fn cfg_block_size(&self, ctx: &ForwardContext) -> usize {
        if ctx.block_size > 0 {
            ctx.block_size
        } else {
            self.block_size
        }
    }

    /// FFN of a layer: dense on layer 0, latent MoE with a shared expert.
    /// Returns `(primary, optional_addend)` so the caller can fuse
    /// `primary + optional_addend` directly into `hy4_add_rmsnorm_hc_post`.
    fn ffn(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        let h4 = &self.hy4;
        if h4.is_dense_ffn(layer) {
            let n_g = self.n(layer, "ffn_gate");
            let n_u = self.n(layer, "ffn_up");
            let n_d = self.n(layer, "ffn_down");
            let t = cur.shape()[0];
            // Sub-chunk large prefills (`T > 1536`, e.g. `--pin-experts` T=4096)
            // in Layer-0 dense FFN: keeps gate+up+silu_mul scratch at ~162 MiB
            // instead of ~648 MiB so GPU0 stays well inside the 2 GiB VRAM reserve.
            if t > 1536 {
                let sub_chunk = 1024usize;
                let mut parts: Vec<TensorHandle> = Vec::with_capacity(t.div_ceil(sub_chunk));
                for s0 in (0..t).step_by(sub_chunk) {
                    let sub_t = (t - s0).min(sub_chunk);
                    let cur_sub = be.slice_rows(cur, s0, sub_t)?;
                    let gu = be.linears(&cur_sub, &[&n_g, &n_u], p)?;
                    let act = be.silu_mul(&gu[0], &gu[1])?;
                    drop(gu);
                    parts.push(be.linear(&act, &n_d, p)?);
                }
                let refs: Vec<&TensorHandle> = parts.iter().collect();
                return Ok((be.concat_rows(&refs)?, None));
            }
            let gu = be.linears(cur, &[&n_g, &n_u], p)?;
            let act = be.silu_mul(&gu[0], &gu[1])?;
            drop(gu);
            let out = be.linear(&act, &n_d, p)?;
            return Ok((out, None));
        }
        if let Some((moe, shared)) = be.hy4_ffn_fused(
            cur,
            &self.n(layer, "ffn_gate_inp"),
            &self.n(layer, "exp_probs_b"),
            &self.n(layer, "ffn_routed_down"),
            &self.n(layer, "ffn_routed_up"),
            &self.n(layer, "ffn_gate_shexp"),
            &self.n(layer, "ffn_up_shexp"),
            &self.n(layer, "ffn_down_shexp"),
            &format!("blk.{layer}.experts"),
            self.cfg.num_experts_per_tok,
            h4.router_sigmoid,
            self.cfg.normalize_expert_weights,
            h4.expert_weights_scale,
            h4.swiglu_clamp,
            p,
        )? {
            return Ok((moe, Some(shared)));
        }
        // router: sigmoid (or softmax) scores, biased selection, normalized
        // and scaled weights of the kept experts
        let logits = be.linear(cur, &self.n(layer, "ffn_gate_inp"), p)?;
        let n_rd = self.n(layer, "ffn_routed_down");
        let n_sg = self.n(layer, "ffn_gate_shexp");
        let n_su = self.n(layer, "ffn_up_shexp");
        let projs = be.linears(cur, &[&n_rd, &n_sg, &n_su], p)?;
        let (latent, g_sh, u_sh) = (&projs[0], &projs[1], &projs[2]);
        let (ids, weights) = self.route(be, &logits, layer)?;
        let out = be.hy4_moe_ffn(
            latent,
            g_sh,
            u_sh,
            &format!("blk.{layer}.experts"),
            &self.n(layer, "ffn_routed_up"),
            &self.n(layer, "ffn_down_shexp"),
            &ids,
            &weights,
            h4.swiglu_clamp,
            p,
        )?;
        Ok((out, None))
    }

    /// Routing: prefers device-side top-k, falls back to cached-bias host routing.
    #[allow(clippy::needless_range_loop)]
    fn route(
        &self,
        be: &dyn ComputeBackend,
        logits: &TensorHandle,
        layer: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h4 = &self.hy4;
        let k = self.cfg.num_experts_per_tok;
        if let Some(res) = be.hy4_route_topk(
            logits,
            &self.n(layer, "exp_probs_b"),
            k,
            h4.router_sigmoid,
            self.cfg.normalize_expert_weights,
            h4.expert_weights_scale,
        )? {
            return Ok(res);
        }
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        let x = be.get_floats(logits)?;
        let bias = self.router_bias(be, layer, e);
        let mut ids = Vec::with_capacity(t * k);
        let mut weights = Vec::with_capacity(t * k);
        for r in 0..t {
            let row = &x[r * e..(r + 1) * e];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let probs: Vec<f32> = if h4.router_sigmoid {
                row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()
            } else {
                let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.iter().map(|v| v / sum).collect()
            };
            // selection adds the bias to the scores; the weights keep the
            // unbiased ones
            let sel_score = |i: usize| probs[i] + bias.as_ref().map_or(0.0, |b| b[i]);
            let mut sel: Vec<usize> = (0..e).collect();
            sel.select_nth_unstable_by(k - 1, |&a, &b| sel_score(b).total_cmp(&sel_score(a)));
            sel.truncate(k);
            let mut ws: Vec<f32> = sel.iter().map(|&i| probs[i]).collect();
            let sum: f32 = ws.iter().sum();
            // the reference clamps the sum to the smallest f16; the weights
            // of a sigmoid router are positive so this never binds
            let sum = sum.max(6.103_515_6e-5);
            if self.cfg.normalize_expert_weights {
                ws.iter_mut().for_each(|w| *w /= sum);
            }
            if h4.expert_weights_scale != 1.0 {
                ws.iter_mut().for_each(|w| *w *= h4.expert_weights_scale);
            }
            for (i, w) in sel.into_iter().zip(ws) {
                ids.push(i as u32);
                weights.push(w);
            }
        }
        Ok((ids, weights))
    }

    /// Core forward implementation shared by [`CausalLM::forward`],
    /// [`CausalLM::forward_export`], and [`CausalLM::forward_export_greedy`].
    /// When `export_rows` is `Some(rows)`, returns logits (or 2-bit screened
    /// argmax keys when `greedy_head` is true), post-`output_norm` hidden
    /// states, and DFly2 target sparse selections for `rows`.
    #[allow(clippy::needless_range_loop)]
    fn forward_impl(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        export_rows: Option<&[u32]>,
        greedy_head: bool,
    ) -> Result<VerifyForwardOutput> {
        let be = ctx.backend;
        let p = ctx.profile;
        let hc = self.hy4.hc_count;
        if input_ids.len() != positions.len() || positions.len() != ctx.slot_mapping.len() {
            return Err(EngineError::InvalidArgument(format!(
                "forward: {} ids, {} positions, {} slots",
                input_ids.len(),
                positions.len(),
                ctx.slot_mapping.len()
            )));
        }
        let scales = self.mixer_scales(be)?;
        let emb = be.embedding(input_ids, &self.g("token_embd"))?;
        let mut x = be.repeat_groups(&emb, hc)?; // [T, hc*n]
        drop(emb);
        let module_of = |l: usize| -> Option<usize> {
            self.hy4
                .engram
                .as_ref()
                .and_then(|e| e.layers.iter().position(|&x| x == l))
        };
        let mut target_selections: Vec<Vec<Vec<i32>>> = match (export_rows, &self.hy4.dfly2) {
            (Some(_), Some(dfly)) => vec![Vec::new(); dfly.target_index_layers.len()],
            _ => Vec::new(),
        };
        let mut target_selections_device: Vec<Vec<Option<(SparseSelectionDevice, usize)>>> =
            match (export_rows, &self.hy4.dfly2) {
                (Some(_), Some(dfly)) => vec![Vec::new(); dfly.target_index_layers.len()],
                _ => Vec::new(),
            };
        let t = input_ids.len();
        let n = self.cfg.hidden_size;
        let default_rows: Vec<u32>;
        let rows: &[u32] = match export_rows.or(ctx.logit_rows) {
            Some(r) => r,
            None => {
                default_rows = (0..ctx.seq_lens.len())
                    .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
                    .collect();
                &default_rows
            }
        };
        let all_rows = rows.len() == t && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        let mut gathered_early = false;
        let prof = std::env::var_os("LK_HY4_PROFILE").is_some();
        let t_step0 = std::time::Instant::now();
        let (mut attn_us, mut ffn_us, mut engram_us) = (0u128, 0u128, 0u128);
        for l in 0..self.cfg.num_layers {
            let lp = format!("blk.{l}");
            if let Some(m) = module_of(l) {
                let te = std::time::Instant::now();
                x = self.engram(be, &x, input_ids, ctx, l, m, p)?;
                if prof {
                    engram_us += te.elapsed().as_micros();
                }
            }
            let ta = std::time::Instant::now();
            {
                let (attn_in, post) = self.hc_pre_norm(
                    be,
                    &x,
                    &lp,
                    "attn",
                    &self.n(l, "attn_norm"),
                    [scales[l][0], scales[l][1]],
                    p,
                )?;
                let export_slot = match (export_rows, &self.hy4.dfly2) {
                    (Some(rows), Some(dfly)) => dfly
                        .target_index_layers
                        .iter()
                        .position(|&tl| tl == l)
                        .map(|idx| (rows, idx)),
                    _ => None,
                };
                let attn_out = match export_slot {
                    Some((rows, idx)) => self.attention(
                        be,
                        &attn_in,
                        l,
                        positions,
                        ctx,
                        p,
                        Some((
                            rows,
                            &mut target_selections[idx],
                            &mut target_selections_device[idx],
                        )),
                    )?,
                    None => self.attention(be, &attn_in, l, positions, ctx, p, None)?,
                };
                drop(attn_in);
                x = be.hy4_add_rmsnorm_hc_post(
                    &attn_out,
                    None,
                    &self.n(l, "post_attention_norm"),
                    self.eps(),
                    &x,
                    &post,
                    hc,
                )?;
            }
            if prof {
                attn_us += ta.elapsed().as_micros();
            }
            // Bit-exact last-layer prompt-skip: after the final layer's attention
            // has written KV for all T tokens, FFN + output head are strictly
            // token-independent, so skip entirely when `rows` is empty or gather
            // only the emitting `rows` before MoE FFN!
            if l + 1 == self.cfg.num_layers {
                if rows.is_empty() {
                    return Ok(VerifyForwardOutput {
                        logits: TensorHandle::matrix(
                            0,
                            self.cfg.vocab_size,
                            Arc::new(Vec::<f32>::new()),
                        ),
                        hidden: TensorHandle::matrix(0, n, Arc::new(Vec::<f32>::new())),
                        target_selections,
                        target_selections_device,
                        mtp_all_hidden: None,
                        greedy_argmax_keys: None,
                    });
                }
                if !all_rows {
                    x = be.gather_rows(&x, rows)?;
                    gathered_early = true;
                }
            }
            let tf = std::time::Instant::now();
            {
                let (ffn_in, post) = self.hc_pre_norm(
                    be,
                    &x,
                    &lp,
                    "ffn",
                    &self.n(l, "ffn_norm"),
                    [scales[l][2], scales[l][3]],
                    p,
                )?;
                let (ffn_out, ffn_b) = self.ffn(be, &ffn_in, l, p)?;
                drop(ffn_in);
                x = be.hy4_add_rmsnorm_hc_post(
                    &ffn_out,
                    ffn_b.as_ref(),
                    &self.n(l, "post_ffw_norm"),
                    self.eps(),
                    &x,
                    &post,
                    hc,
                )?;
            }
            if prof {
                ffn_us += tf.elapsed().as_micros();
            }
        }
        if rows.is_empty() {
            return Ok(VerifyForwardOutput {
                logits: TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                hidden: TensorHandle::matrix(0, n, Arc::new(Vec::<f32>::new())),
                target_selections,
                target_selections_device,
                mtp_all_hidden: None,
                greedy_argmax_keys: None,
            });
        }
        // head: reuse early-gathered rows on the final layer (or all_rows on verify).
        let th = std::time::Instant::now();
        let x_rows = if all_rows || gathered_early {
            x
        } else {
            be.gather_rows(&x, rows)?
        };
        let r_cnt = rows.len();
        let hidden = if let Some(fused) = be.hy4_output_hc_norm(
            &x_rows,
            &self.g("output_hc_fn"),
            &self.g("output_hc_base"),
            &self.g("output_norm"),
            scales[self.cfg.num_layers][0],
            hc,
            self.hy4.hc_eps,
            self.eps(),
        )? {
            fused
        } else {
            let flat = be.reshape(&x_rows, r_cnt, hc * n)?;
            let normed = be.rmsnorm_plain(&flat, self.eps())?;
            let mixes = be.linear(&normed, &self.g("output_hc_fn"), p)?; // [R, hc]
            let pre = be.add_bias(
                &be.scale(&mixes, scales[self.cfg.num_layers][0])?,
                &self.g("output_hc_base"),
            )?;
            let pre = be.add_scalar(&be.sigmoid(&pre)?, self.hy4.hc_eps)?;
            let cur = be.scale(
                &be.group_mean(&be.mul_group_scale(&x_rows, &pre, hc)?, hc)?,
                hc as f32,
            )?;
            be.rmsnorm(&cur, &self.g("output_norm"), self.eps())?
        };
        let (logits, greedy_argmax_keys) = if greedy_head {
            if let Some(keys) = be.argmax_linear_device(&hidden, &self.g("output"), p)? {
                (
                    TensorHandle::matrix(0, 0, Arc::new(Vec::<f32>::new())),
                    Some(keys),
                )
            } else {
                (be.linear(&hidden, &self.g("output"), p)?, None)
            }
        } else {
            (be.linear(&hidden, &self.g("output"), p)?, None)
        };
        if prof {
            let head_us = th.elapsed().as_micros();
            let tot_us = t_step0.elapsed().as_micros();
            eprintln!(
                "[hy4 step T={t:4} seqs={}] total={:.2}ms | attn={:.2}ms ffn={:.2}ms engram={:.2}ms head={:.2}ms",
                ctx.seq_lens.len(),
                tot_us as f64 / 1000.0,
                attn_us as f64 / 1000.0,
                ffn_us as f64 / 1000.0,
                engram_us as f64 / 1000.0,
                head_us as f64 / 1000.0,
            );
        }
        Ok(VerifyForwardOutput {
            logits,
            hidden,
            target_selections,
            target_selections_device,
            mtp_all_hidden: None,
            greedy_argmax_keys,
        })
    }
}

impl CausalLM for Hy4ForCausalLM {
    fn architecture(&self) -> &str {
        "hy4flash"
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
        Ok(self
            .forward_impl(input_ids, positions, ctx, None, false)?
            .logits)
    }

    fn supports_dfly2(&self, backend: &dyn ComputeBackend) -> bool {
        self.hy4.dfly2.is_some() && backend.has_weight("dfly.final_norm")
    }

    fn dfly2_max_draft_tokens(&self) -> usize {
        self.hy4
            .dfly2
            .as_ref()
            .map(|d| d.max_draft_tokens)
            .unwrap_or(0)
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
        self.forward_impl(input_ids, positions, ctx, Some(logit_rows), false)
    }

    fn forward_export_greedy(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        self.forward_impl(input_ids, positions, ctx, Some(logit_rows), true)
    }

    fn draft_dfly2(
        &self,
        backend: &dyn ComputeBackend,
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<engine_core::DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        let dfly = self.hy4.dfly2.as_ref().ok_or_else(|| {
            EngineError::UnsupportedArchitecture("hy4flash: no DFly2 drafter configured".into())
        })?;
        let mask_emb = self.cached_dfly_mask_emb(backend, dfly.mask_token_id)?;
        crate::dfly2::propose_dfly2_device_with_mask(
            backend,
            &self.hy4,
            dfly,
            self.eps(),
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            &[],
            max_k,
            conf_threshold,
            early_stop,
            Some(&mask_emb),
        )
    }

    fn draft_dfly2_device(
        &self,
        backend: &dyn ComputeBackend,
        seeds: &[u32],
        positions: &[u32],
        target_hidden: &TensorHandle,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        target_selections: &[Vec<Vec<i32>>],
        target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<engine_core::DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        let dfly = self.hy4.dfly2.as_ref().ok_or_else(|| {
            EngineError::UnsupportedArchitecture("hy4flash: no DFly2 drafter configured".into())
        })?;
        let mask_emb = self.cached_dfly_mask_emb(backend, dfly.mask_token_id)?;
        crate::dfly2::propose_dfly2_device_with_mask(
            backend,
            &self.hy4,
            dfly,
            self.eps(),
            seeds,
            positions,
            target_hidden,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            target_selections,
            target_selections_device,
            max_k,
            conf_threshold,
            early_stop,
            Some(&mask_emb),
        )
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        backend.embedding(input_ids, &self.g("token_embd"))
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        format!("blk.{layer}.attn")
    }

    fn as_moe(&self) -> Option<&dyn SupportsMoE> {
        Some(self)
    }

    fn layer_kv_window(&self, layer: usize) -> usize {
        if self.hy4.is_swa(layer) {
            self.hy4.sliding_window
        } else {
            0
        }
    }

    fn allocate_aux_kv_caches(
        &self,
        backend: &dyn ComputeBackend,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<()> {
        let idx_dim = self.hy4.indexer_key_length;
        let kpool = self.hy4.indexer_kpool;
        for (layer, &is_indexed) in self.hy4.is_indexed.iter().enumerate() {
            if is_indexed {
                backend.allocate_hy4_indexer_pool(
                    &format!("blk.{layer}.attn.indexer"),
                    num_blocks,
                    block_size,
                    kpool,
                    idx_dim,
                )?;
            }
        }
        Ok(())
    }
}

impl SupportsMoE for Hy4ForCausalLM {
    fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    fn experts_per_tok(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    fn first_moe_layer(&self) -> usize {
        self.hy4.dense_layers
    }

    fn expert_prefix(&self, layer: usize, expert: usize) -> String {
        format!("blk.{layer}.experts.{expert}")
    }
}

/// Output of [`Hy4ForCausalLM::indexer_select`].
enum IndexerSelection {
    /// Context fits inside the selection budget; attend densely.
    Dense,
    /// Host-resident cell lists (CPU backend or fallback path).
    Host(Vec<Vec<i32>>),
    /// Device-resident cell lists staged directly inside the backend (zero D2H/H2D);
    /// `exported` holds only the few rows requested for DFly2 reuse.
    Device { exported: Vec<Vec<i32>> },
    /// Zero-sync device-resident cell lists staged inside the backend and exported
    /// as an opaque GPU handle (no D2H memcpy, no stream sync, no CPU MoE flush).
    DeviceHandle {
        handle: Option<SparseSelectionDevice>,
    },
}

/// Token -> (sequence, index within the sequence's new tokens).
fn token_seqs(ctx: &ForwardContext) -> Vec<(usize, usize)> {
    let n = ctx.slot_mapping.len();
    let mut out = vec![(0usize, 0usize); n];
    for seq in 0..ctx.seq_lens.len() {
        let (qs, qe) = (
            ctx.cu_seqlens_q[seq] as usize,
            ctx.cu_seqlens_q[seq + 1] as usize,
        );
        for (j, t) in (qs..qe).enumerate() {
            if t < n {
                out[t] = (seq, j);
            }
        }
    }
    out
}
