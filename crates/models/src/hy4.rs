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
    CausalLM, ComputeBackend, EngineConfig, EngineError, ForwardContext, Hy4Config,
    KernelDispatchProfile, ModelConfig, Result, RopeType, SupportsMoE, TensorHandle,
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
            block_size: config.scheduler.block_size,
        }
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
        let n = self.cfg.hidden_size;
        let t = x.shape()[0];
        let flat = be.reshape(x, t, hc * n)?;
        let normed = be.rmsnorm_plain(&flat, self.eps())?;
        let mixes = be.linear(&normed, &format!("{lp}.hc_{which}_fn"), p)?; // [T, 2hc]
        let (pre_raw, post_raw) = be.split_cols(&mixes, hc)?;
        let pre = be.add_bias(
            &be.scale(&pre_raw, scales[0])?,
            &format!("{lp}.hc_{which}_base.pre"),
        )?;
        let pre = add_scalar(be, &be.sigmoid(&pre)?, self.hy4.hc_eps)?;
        let post = be.add_bias(
            &be.scale(&post_raw, scales[1])?,
            &format!("{lp}.hc_{which}_base.post"),
        )?;
        let post = be.scale(&be.sigmoid(&post)?, self.hy4.hc_magnitude)?;
        let post = add_scalar(be, &post, self.hy4.hc_eps)?;
        // cur = sum_i x_i * pre_i  (group_mean scales by 1/hc; undo it)
        let weighted = be.mul_group_scale(x, &pre, hc)?;
        let cur = be.scale(&be.group_mean(&weighted, hc)?, hc as f32)?;
        Ok((cur, post))
    }

    /// `x_i += cur * post_i` for every stream.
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
        let (hc, n) = (self.hy4.hc_count, self.cfg.hidden_size);
        let cols = eng.num_heads();
        // row ids and validity per token
        let mut rows: Vec<u32> = Vec::with_capacity(input_ids.len() * cols);
        let mut valid: Vec<f32> = Vec::with_capacity(input_ids.len());
        for seq in 0..ctx.seq_ids.len() {
            let (qs, qe) = (
                ctx.cu_seqlens_q[seq] as usize,
                ctx.cu_seqlens_q[seq + 1] as usize,
            );
            let hist = ctx.history.get(seq).map(|h| h.as_slice()).unwrap_or(&[]);
            let mut all: Vec<u32> = hist.to_vec();
            all.extend_from_slice(&input_ids[qs..qe]);
            let base = hist.len();
            for i in qs..qe {
                let t = i - qs + base;
                let start = t.saturating_sub(eng.ngram_size - 1);
                let prev = &all[start..t];
                let (r, v) = eng.hash(module, input_ids[i], prev);
                rows.extend(r);
                valid.push(if v { 1.0 } else { 0.0 });
            }
        }
        let t = input_ids.len();
        let gathered = be.embedding(&rows, "per_layer_token_embd")?; // [T*cols, 96]
        let table = be.reshape(&gathered, t, cols * eng.head_dim)?;
        let r = be.rmsnorm_groups(
            &table,
            &self.n(layer, "engram_lookup_norm"),
            cols,
            ENGRAM_EPS,
        )?;
        let valid_t = be.host_tensor(t, 1, valid)?;
        let r = be.mul_rows(&r, &valid_t)?;
        let kv = be.linear(&r, &self.n(layer, "engram_kv"), p)?; // [T, n*(hc+1)]
        let kv = be.add_bias(&kv, &self.n(layer, "engram_kv_b"))?;
        let (key, value) = be.split_cols(&kv, n * hc)?; // key [T, hc*n], value [T, n]
                                                        // gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)),
                                                        // dot = rms(x) . (egate * rms(key)) / sqrt(n)
        let xn = be.rmsnorm_groups(x, &self.n(layer, "engram_gate"), hc, ENGRAM_EPS)?;
        let keyn = self.norm_streams(be, &key, hc, n)?;
        let gate = be.ple_gate(&xn, &keyn, hc)?; // [T, hc]
        let signal = be.rmsnorm(&value, &self.n(layer, "engram_pre_gamma"), ENGRAM_EPS)?; // [T, n]
                                                                                          // the gate is per stream: [T, hc] -> [T*hc, 1] -> [T*hc, n] -> [T, hc*n],
                                                                                          // so stream s's gate precedes its n channels (repeat_groups copies rows)
        let gate_wide = be.reshape(
            &be.repeat_groups(&be.reshape(&gate, t * hc, 1)?, n)?,
            t,
            hc * n,
        )?;
        let scale = be.add_bias(&gate_wide, &self.n(layer, "engram_hc_scale"))?; // [T, hc*n]
        let delta = be.mul(&be.repeat_groups(&signal, hc)?, &scale)?;
        let delta = be.mul_rows(&delta, &valid_t)?;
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
        let t = x.shape()[0];
        // per head: reshape to [T*H, head], split, rotate the trailing part
        let flat = be.reshape(x, t * heads, head)?;
        let (front, back) = be.split_cols(&flat, head - rot)?;
        let rotated = be.rope(
            &back,
            &Self::tail_positions(positions, heads),
            theta,
            RopeType::Norm,
            rot,
            rot,
        )?;
        let both = be.concat_cols(&front, &rotated)?;
        be.reshape(&both, t, heads * head)
    }

    /// Positions of the trailing half-rows of [`Self::rope_tail`] (`[T*H]`).
    fn tail_positions(positions: &[u32], heads: usize) -> Vec<u32> {
        positions
            .iter()
            .flat_map(|&p| std::iter::repeat_n(p, heads))
            .collect()
    }

    /// MLA attention of one layer over `cur` (the normed block input).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    fn attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        positions: &[u32],
        ctx: &ForwardContext,
        p: KernelDispatchProfile,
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
        // q: low-rank query, per head [nope | rope]
        let qr = be.linear(cur, &self.n(layer, "attn_q_a"), p)?;
        let qr = be.rmsnorm(&qr, &self.n(layer, "attn_q_a_norm"), self.eps())?;
        let q = be.linear(&qr, &self.n(layer, "attn_q_b"), p)?; // [T, H*key_mla]
        let q = self.rope_tail(be, &q, positions, heads, h4.key_length_mla, rope, theta)?;
        // k / v: the compressed row [c_kv | k_pe]; v = c_kv
        let kv_pe = be.linear(cur, &self.n(layer, "attn_kv_a_mqa"), p)?; // [T, kv_lora + rope]
        let (c_kv, k_pe) = be.split_cols(&kv_pe, kv_lora)?;
        let c_kv = be.rmsnorm(&c_kv, &self.n(layer, "attn_kv_a_norm"), self.eps())?;
        let k_pe = be.rope(&k_pe, positions, theta, RopeType::Norm, rope, rope)?;
        let k = be.concat_cols(&c_kv, &k_pe)?; // [T, 576]
                                               // sparse selection for long contexts
        let selected = if h4.is_indexed(layer) {
            self.indexer_select(be, cur, &qr, positions, ctx, layer, p)?
        } else {
            None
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
            selected.as_deref(),
        )?; // [T, H*value_mla]
        let gate = be.sigmoid(&be.linear(cur, &self.n(layer, "attn_gate"), p)?)?;
        let attn = be.mul(&attn, &gate)?;
        let out = be.linear(&attn, &self.n(layer, "attn_output"), p)?;
        be.rmsnorm(&out, &self.n(layer, "post_attention_norm"), self.eps())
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
    ) -> Result<Option<Vec<Vec<i32>>>> {
        let h4 = &self.hy4;
        let idx_dim = h4.indexer_key_length;
        let kpool = h4.indexer_kpool;
        let cache_prefix = format!("blk.{layer}.attn.indexer");
        // the indexer cache mirrors the layer's cache geometry
        let main = format!("blk.{layer}.attn");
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
        // key side of the new tokens
        let ik = be.linear(cur, &self.n(layer, "indexer.attn_k"), p)?;
        let ik = be.rmsnorm(&ik, &self.n(layer, "indexer.k_norm"), self.eps())?;
        let iv = be.linear(&ik, &self.n(layer, "indexer_compressor_value"), p)?;
        let ig = be.linear(&ik, &self.n(layer, "indexer_compressor_gate"), p)?;
        let packed = be.concat_cols(&iv, &ig)?; // [T, 2*idx_dim]
        be.kv_write_rows(&cache_prefix, &packed, ctx.slot_mapping)?;
        let longest = ctx.seq_lens.iter().copied().max().unwrap_or(0) as usize;
        // a query at rank r sees r / kpool pools before it; every pool fits
        // while r < kpool * (top_k / kpool - select_tail)
        let keep_pools = h4.indexer_top_k / kpool - usize::from(h4.indexer_select_tail);
        if longest <= keep_pools * kpool {
            return Ok(None);
        }
        // query and weights
        let heads = h4.indexer_heads;
        let rope = h4.rope_dim;
        let t = cur.shape()[0];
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
            return Ok(None);
        }
        // pooled keys: softmax over the members of (gate + position bias)
        // per channel, weighted sum of the values, norm, rope at the first member
        let flat_slots: Vec<i32> = pool_slots.iter().flat_map(|s| s.iter().copied()).collect();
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
        let pooled = be.host_tensor(n_pool, idx_dim, pooled)?;
        let pooled = be.rmsnorm(
            &pooled,
            &self.n(layer, "indexer_compressor_norm"),
            self.eps(),
        )?;
        let pooled = self.rope_tail(be, &pooled, &pool_pos, 1, idx_dim, rope, h4.rope_theta)?;
        // scores: sum_h w[t,h] * relu(iq[t,h,:] . pooled[pool,:]), masked
        // to the pools before the query of its own sequence
        let iq = be.get_floats(&iq)?;
        let w = be.get_floats(&w)?;
        let pooled = be.get_floats(&pooled)?;
        // token -> (sequence, rank)
        let ranks: Vec<(usize, usize)> = token_seqs(ctx)
            .iter()
            .map(|&(seq, j)| {
                let kv_len = ctx.seq_lens[seq] as usize;
                let n_new = ctx.cu_seqlens_q[seq + 1] as usize - ctx.cu_seqlens_q[seq] as usize;
                (seq, kv_len - n_new + j)
            })
            .collect();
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
        // token -> (sequence, rank)
        let tok_seq = token_seqs(ctx);
        let mut ranks: Vec<(usize, usize)> = vec![(0, 0); t];
        for (ti, &(seq, j)) in tok_seq.iter().enumerate() {
            let kv_len = ctx.seq_lens[seq] as usize;
            let n_new = ctx.cu_seqlens_q[seq + 1] as usize - ctx.cu_seqlens_q[seq] as usize;
            ranks[ti] = (seq, kv_len - n_new + j);
        }
        Ok(Some(selected))
    }

    fn cfg_block_size(&self, ctx: &ForwardContext) -> usize {
        if ctx.block_size > 0 {
            ctx.block_size
        } else {
            self.block_size
        }
    }

    /// FFN of a layer: dense on layer 0, latent MoE with a shared expert.
    fn ffn(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let h4 = &self.hy4;
        if h4.is_dense_ffn(layer) {
            let (g, u) = (
                be.linear(cur, &self.n(layer, "ffn_gate"), p)?,
                be.linear(cur, &self.n(layer, "ffn_up"), p)?,
            );
            return be.linear(&be.silu_mul(&g, &u)?, &self.n(layer, "ffn_down"), p);
        }
        // router: sigmoid (or softmax) scores, biased selection, normalized
        // and scaled weights of the kept experts
        let logits = be.linear(cur, &self.n(layer, "ffn_gate_inp"), p)?;
        let (ids, weights) = self.route(be, &logits, layer)?;
        let latent = be.linear(cur, &self.n(layer, "ffn_routed_down"), p)?; // [T, L]
        let moe = be.moe_blob(
            &latent,
            &format!("blk.{layer}.experts"),
            &ids,
            &weights,
            h4.swiglu_clamp,
            p,
        )?;
        let moe = be.linear(&moe, &self.n(layer, "ffn_routed_up"), p)?;
        let (g, u) = (
            be.linear(cur, &self.n(layer, "ffn_gate_shexp"), p)?,
            be.linear(cur, &self.n(layer, "ffn_up_shexp"), p)?,
        );
        let shared = be.linear(&be.silu_mul(&g, &u)?, &self.n(layer, "ffn_down_shexp"), p)?;
        be.add(&moe, &shared)
    }

    /// Host-side routing: returns the expert ids and weights `[T * k]`.
    #[allow(clippy::needless_range_loop)]
    fn route(
        &self,
        be: &dyn ComputeBackend,
        logits: &TensorHandle,
        layer: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h4 = &self.hy4;
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        let x = be.get_floats(logits)?;
        let bias = be
            .get_floats(&be.embedding(&[0], &self.n(layer, "exp_probs_b"))?)
            .ok()
            .filter(|b| b.len() == e);
        let k = self.cfg.num_experts_per_tok;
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
}

/// `x + s` element-wise.
fn add_scalar(be: &dyn ComputeBackend, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
    if s == 0.0 {
        return Ok(x.clone());
    }
    let (r, c) = (x.shape()[0], x.shape()[1]);
    be.add(x, &be.host_tensor(r, c, vec![s; r * c])?)
}

impl CausalLM for Hy4ForCausalLM {
    fn architecture(&self) -> &str {
        "hy4flash"
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    #[allow(clippy::needless_range_loop)]
    fn forward(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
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
        let module_of = |l: usize| -> Option<usize> {
            self.hy4
                .engram
                .as_ref()
                .and_then(|e| e.layers.iter().position(|&x| x == l))
        };
        for l in 0..self.cfg.num_layers {
            let lp = format!("blk.{l}");
            if let Some(m) = module_of(l) {
                x = self.engram(be, &x, input_ids, ctx, l, m, p)?;
            }
            let (cur, post) = self.hc_pre(be, &x, &lp, "attn", [scales[l][0], scales[l][1]], p)?;
            let cur = be.rmsnorm(&cur, &self.n(l, "attn_norm"), self.eps())?;
            let cur = self.attention(be, &cur, l, positions, ctx, p)?;
            x = self.hc_post(be, &x, &cur, &post)?;
            let (cur, post) = self.hc_pre(be, &x, &lp, "ffn", [scales[l][2], scales[l][3]], p)?;
            let cur = be.rmsnorm(&cur, &self.n(l, "ffn_norm"), self.eps())?;
            let cur = self.ffn(be, &cur, l, p)?;
            let cur = be.rmsnorm(&cur, &self.n(l, "post_ffw_norm"), self.eps())?;
            x = self.hc_post(be, &x, &cur, &post)?;
        }
        // head: a final mix of the streams, the output norm and the vocabulary
        let t = input_ids.len();
        let n = self.cfg.hidden_size;
        let flat = be.reshape(&x, t, hc * n)?;
        let normed = be.rmsnorm_plain(&flat, self.eps())?;
        let mixes = be.linear(&normed, &self.g("output_hc_fn"), p)?; // [T, hc]
        let pre = be.add_bias(
            &be.scale(&mixes, scales[self.cfg.num_layers][0])?,
            &self.g("output_hc_base"),
        )?;
        let pre = add_scalar(be, &be.sigmoid(&pre)?, self.hy4.hc_eps)?;
        let cur = be.scale(
            &be.group_mean(&be.mul_group_scale(&x, &pre, hc)?, hc)?,
            hc as f32,
        )?;
        let cur = be.rmsnorm(&cur, &self.g("output_norm"), self.eps())?;
        let last: Vec<u32> = (0..ctx.seq_lens.len())
            .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
            .collect();
        let last = be.gather_rows(&cur, &last)?;
        be.linear(&last, &self.g("output"), p)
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
}

impl SupportsMoE for Hy4ForCausalLM {
    fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    fn experts_per_tok(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    fn expert_prefix(&self, layer: usize, expert: usize) -> String {
        format!("blk.{layer}.experts.{expert}")
    }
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
