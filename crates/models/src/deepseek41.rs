//! DeepSeek-V4.1-Flash (`deepseek41`) clean-room model implementation
//! (see `docs/ir/05-deepseek41.md`).
//!
//! Key architectural elements:
//! - **Single-pass mHC (Sinkhorn-Knopp)**: 4 parallel residual streams with a
//!   1-sublayer lagged pre-mix (`X[0]` at layer 0 Attn, Attn `w_pre` at FFN,
//!   prev FFN `w_pre` at next Attn and final head collapse).
//! - **Single-KV MQA (`K = V`, `N_kv = 1`) + De-RoPE**: trailing `rot_dim`
//!   rotated with plain RoPE (`ratio == 0`) or YaRN with `mscale = 1.0`
//!   (`ratio != 0`), inverse RoPE (`-sin`) on attention output before grouped
//!   low-rank output projection (`wo_a` -> `wo_b`).
//! - **Shared compressed KV + 2-level sparse indexer**: KV-source layers pool
//!   groups of `ratio` tokens into `[comp | k_idx]` stored in paged cache
//!   `blk.{kv_src}.comp`; indexer-source layers score `sum_h relu(<Q_idx, K_idx>) * w_idx`
//!   with optional 2-level candidate block filtering (`candidate_source_layer`,
//!   newest visible block pinned by `+1e30`).
//! - **Engram**: 64-bit rolling XOR n-gram hash with blocked-latch semantics
//!   (`EngramConfig::hash_v41`), gated into all `H` residual streams.
//! - **MoE**: `sqrt(softplus(z))` router with selection-only bias, unbiased
//!   normalized & scaled weights, clamped SwiGLU on routed + shared experts.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use engine_core::{
    CausalLM, ComputeBackend, DeepSeek41Config, EngineConfig, EngineError, ForwardContext,
    KernelDispatchProfile, ModelConfig, Result, SupportsMoE, TensorHandle,
};
use rayon::prelude::*;

pub struct DeepSeek41ForCausalLM {
    cfg: ModelConfig,
    d41: DeepSeek41Config,
    names: Mutex<HashMap<(usize, &'static str), Arc<str>>>,
    router_biases: Mutex<Option<Vec<Option<Vec<f32>>>>>,
    last_usage: Mutex<Vec<Vec<u32>>>,
    block_size: usize,
}

impl DeepSeek41ForCausalLM {
    pub fn new(config: &EngineConfig, _prefix: &str) -> Self {
        let n_layers = config.model.num_layers;
        Self {
            cfg: config.model.clone(),
            d41: config.model.deepseek41.clone().expect("deepseek41 config"),
            names: Mutex::new(HashMap::new()),
            router_biases: Mutex::new(None),
            last_usage: Mutex::new(vec![Vec::new(); n_layers]),
            block_size: config.scheduler.block_size,
        }
    }

    fn n(&self, layer: usize, suffix: &'static str) -> Arc<str> {
        let mut cache = self.names.lock().expect("names");
        Arc::clone(cache.entry((layer, suffix)).or_insert_with(|| {
            if layer == usize::MAX {
                suffix.to_string().into()
            } else {
                format!("blk.{layer}.{suffix}").into()
            }
        }))
    }

    fn eps(&self) -> f32 {
        self.cfg.rms_norm_eps
    }

    fn cfg_block_size(&self, ctx: &ForwardContext) -> usize {
        if ctx.block_size > 0 {
            ctx.block_size
        } else {
            self.block_size
        }
    }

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

    /// Per-layer RoPE parameters `(freq_base, freq_scale, ext_factor, beta_fast, beta_slow, orig_ctx)`.
    fn rope_params(&self, layer: usize) -> (f32, f32, f32, f32, f32, usize) {
        if self.d41.compress_ratio(layer) == 0 {
            (self.d41.rope_theta, 1.0, 0.0, 0.0, 0.0, 0)
        } else {
            (
                self.d41.compress_rope_theta,
                self.d41.rope_freq_scale,
                self.d41.rope_ext_factor,
                self.d41.rope_beta_fast,
                self.d41.rope_beta_slow,
                self.d41.rope_orig_ctx,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_rope(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        layer: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        let (fb, fs, ext, bf, bs, orig) = self.rope_params(layer);
        be.rope_tail_yarn(
            x,
            positions,
            heads,
            head_dim,
            self.d41.rope_dim,
            fb,
            fs,
            ext,
            bf,
            bs,
            orig,
            inverse,
        )
    }

    /// Collapse `x` `[T, H*D]` with `pre` `[T, H]` -> `sum_s pre[t, s] * x[t, s, :]` `[T, D]`.
    fn hc_collapse(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        pre: &TensorHandle,
    ) -> Result<TensorHandle> {
        let hc = self.d41.hc_count;
        let weighted = be.mul_group_scale(x, pre, hc)?;
        be.scale(&be.group_mean(&weighted, hc)?, hc as f32)
    }

    /// Engram module for layer `layer` (module index `module`).
    #[allow(clippy::too_many_arguments)]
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
        let eng = self.d41.engram.as_ref().expect("engram config");
        let hc = self.d41.hc_count;
        let d = self.cfg.hidden_size;
        let cols = eng.num_heads();
        let t = input_ids.len();

        let mut rows: Vec<u32> = Vec::with_capacity(t * cols);
        let n_seqs = ctx.seq_lens.len();
        for seq in 0..n_seqs {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let hist = ctx.history.get(seq).map(|h| h.as_slice()).unwrap_or(&[]);
            let mut all: Vec<u32> = hist.to_vec();
            all.extend_from_slice(&input_ids[qs..qe]);
            let base = hist.len();
            for (off, &tok_id) in input_ids[qs..qe].iter().enumerate() {
                let pos_in_all = off + base;
                let start = pos_in_all.saturating_sub(eng.ngram_size - 1);
                let prev = &all[start..pos_in_all];
                let r = eng.hash_v41(module, tok_id, prev);
                rows.extend_from_slice(&r);
            }
        }
        let gathered = be.embedding(&rows, "per_layer_token_embd")?; // [T*cols, d_ple]
        let table = be.reshape(&gathered, t, cols * eng.head_dim)?;
        let kv = be.linear(&table, &self.n(layer, "engram_kv"), p)?; // [T, D*(H+1)]
        let (key, value) = be.split_cols(&kv, hc * d)?;

        // dot[t, s] = sum_j (rms(X[t, s])_j * rms(K[t, s])_j * egate[s, j]) / sqrt(D)
        let xn_gated = be.rmsnorm_groups(x, &self.n(layer, "engram_gate"), hc, self.eps())?;
        let key_flat = be.reshape(&key, t * hc, d)?;
        let key_norm = be.reshape(&be.rmsnorm_plain(&key_flat, self.eps())?, t, hc * d)?;
        let gate = be.ple_gate(&xn_gated, &key_norm, hc)?; // [T, hc]
        be.add_grouped_scale(x, &value, &gate, hc)
    }

    /// Ensure shared compressed KV cache (`blk.{layer}.comp`) and (for `ratio == 2`)
    /// pending-token cache (`blk.{layer}.comp_pending`) are allocated.
    fn ensure_comp_caches(
        &self,
        be: &dyn ComputeBackend,
        layer: usize,
        ratio: usize,
        ctx: &ForwardContext,
    ) -> Result<()> {
        let main = format!("blk.{layer}.attn");
        let blocks = be.kv_num_blocks(&main).ok_or_else(|| {
            EngineError::Backend(format!(
                "no KV cache for {main}; allocate it before the first forward"
            ))
        })?;
        let bs = self.cfg_block_size(ctx);
        let comp_prefix = format!("blk.{layer}.comp");
        let comp_width = self.d41.head_dim + self.d41.indexer_key_length;
        if be.kv_num_blocks(&comp_prefix) != Some(blocks) {
            be.allocate_kv_cache(&comp_prefix, blocks, bs, 1, comp_width)?;
        }
        if ratio == 2 {
            let pend_prefix = format!("blk.{layer}.comp_pending");
            if be.kv_num_blocks(&pend_prefix) != Some(blocks) {
                be.allocate_kv_cache(&pend_prefix, blocks, bs, 1, 2 * self.d41.head_dim)?;
            }
        }
        Ok(())
    }

    /// KV-source compressor: pools groups of `ratio` tokens into `[comp | k_idx]`
    /// and writes completed rows into `blk.{layer}.comp` at `slot_of(seq, r)`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    fn update_compressed_kv(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        layer: usize,
        ratio: usize,
        p: KernelDispatchProfile,
    ) -> Result<()> {
        self.ensure_comp_caches(be, layer, ratio, ctx)?;
        let bs = self.cfg_block_size(ctx);
        let d_h = self.d41.head_dim;
        let d_idx = self.d41.indexer_key_length;
        let comp_prefix = format!("blk.{layer}.comp");
        let slot_of = |seq: usize, pos: usize| -> i32 {
            let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            tbl[pos / bs] * bs as i32 + (pos % bs) as i32
        };

        let state_kv = be.linear(cur, &self.n(layer, "attn_compressor_kv"), p)?; // [T, d_h]

        if ratio == 1 {
            // Every token immediately completes compressed row r = pos (gate = 0 -> weight = 1)
            let comp_pre = be.rmsnorm(
                &state_kv,
                &self.n(layer, "attn_compressor_norm"),
                self.eps(),
            )?;
            let write_pos: Vec<u32> = tok_seq_pos.iter().map(|&(_, pos)| pos as u32).collect();
            let write_slots: Vec<i32> = tok_seq_pos
                .iter()
                .map(|&(seq, pos)| slot_of(seq, pos))
                .collect();
            let ik = be.rmsnorm(
                &be.linear(&comp_pre, &self.n(layer, "indexer.attn_k"), p)?,
                &self.n(layer, "indexer.k_norm"),
                self.eps(),
            )?;
            let ik = self.apply_rope(be, &ik, &write_pos, 1, d_idx, layer, false)?;
            let comp = self.apply_rope(be, &comp_pre, &write_pos, 1, d_h, layer, false)?;
            let row = be.concat_cols(&comp, &ik)?;
            be.kv_write_rows(&comp_prefix, &row, &write_slots)?;
            return Ok(());
        }

        // ratio == 2
        let state_score = be.linear(cur, &self.n(layer, "attn_compressor_gate"), p)?; // [T, d_h]
        let pend_prefix = format!("blk.{layer}.comp_pending");

        // Persist all even-position tokens into comp_pending at slot_of(seq, pos)
        let mut even_rows: Vec<u32> = Vec::new();
        let mut even_slots: Vec<i32> = Vec::new();
        let mut odd_indices: Vec<(usize, usize, usize)> = Vec::new(); // (ti, seq, pos)
        for (ti, &(seq, pos)) in tok_seq_pos.iter().enumerate() {
            if pos % 2 == 0 {
                even_rows.push(ti as u32);
                even_slots.push(slot_of(seq, pos));
            } else {
                odd_indices.push((ti, seq, pos));
            }
        }
        if !even_rows.is_empty() {
            let ev_kv = be.gather_rows(&state_kv, &even_rows)?;
            let ev_sc = be.gather_rows(&state_score, &even_rows)?;
            let ev_packed = be.concat_cols(&ev_kv, &ev_sc)?;
            be.kv_write_rows(&pend_prefix, &ev_packed, &even_slots)?;
        }

        if odd_indices.is_empty() {
            return Ok(());
        }

        // Read partner (pos - 1) from comp_pending for each odd token
        let prev_slots: Vec<i32> = odd_indices
            .iter()
            .map(|&(_, seq, pos)| slot_of(seq, pos - 1))
            .collect();
        let odd_rows: Vec<u32> = odd_indices.iter().map(|&(ti, _, _)| ti as u32).collect();
        let prev_packed = be.get_floats(&be.kv_read_rows(&pend_prefix, &prev_slots)?)?;
        let cur_kv = be.get_floats(&be.gather_rows(&state_kv, &odd_rows)?)?;
        let cur_sc = be.get_floats(&be.gather_rows(&state_score, &odd_rows)?)?;

        let n_blocks = odd_indices.len();
        let mut pooled = vec![0f32; n_blocks * d_h];
        for b in 0..n_blocks {
            let pv = &prev_packed[b * 2 * d_h..b * 2 * d_h + d_h];
            let ps = &prev_packed[b * 2 * d_h + d_h..(b + 1) * 2 * d_h];
            let cv = &cur_kv[b * d_h..(b + 1) * d_h];
            let cs = &cur_sc[b * d_h..(b + 1) * d_h];
            let dst = &mut pooled[b * d_h..(b + 1) * d_h];
            for c in 0..d_h {
                let m = ps[c].max(cs[c]);
                let w0 = (ps[c] - m).exp();
                let w1 = (cs[c] - m).exp();
                dst[c] = (w0 * pv[c] + w1 * cv[c]) / (w0 + w1);
            }
        }
        let pooled_t = be.host_tensor(n_blocks, d_h, pooled)?;
        let comp_pre = be.rmsnorm(
            &pooled_t,
            &self.n(layer, "attn_compressor_norm"),
            self.eps(),
        )?;

        // A compressed group represents its first token's position (pos - 1 = r * 2)
        let write_pos: Vec<u32> = odd_indices
            .iter()
            .map(|&(_, _, pos)| (pos - 1) as u32)
            .collect();
        let write_slots: Vec<i32> = odd_indices
            .iter()
            .map(|&(_, seq, pos)| slot_of(seq, pos / 2))
            .collect();
        let ik = be.rmsnorm(
            &be.linear(&comp_pre, &self.n(layer, "indexer.attn_k"), p)?,
            &self.n(layer, "indexer.k_norm"),
            self.eps(),
        )?;
        let ik = self.apply_rope(be, &ik, &write_pos, 1, d_idx, layer, false)?;
        let comp = self.apply_rope(be, &comp_pre, &write_pos, 1, d_h, layer, false)?;
        let row = be.concat_cols(&comp, &ik)?;
        be.kv_write_rows(&comp_prefix, &row, &write_slots)?;
        Ok(())
    }

    /// 2-level sparse indexer selection at an indexer-source layer.
    /// Returns per-token compressed cache slots (sorted ascending by compressed row id).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::needless_range_loop)]
    fn run_indexer(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        qr: &TensorHandle,
        positions: &[u32],
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        layer: usize,
        kv_src: usize,
        ratio: usize,
        cand_blocks: &mut Option<Vec<Vec<usize>>>,
        p: KernelDispatchProfile,
    ) -> Result<Vec<Vec<i32>>> {
        let t = positions.len();
        let n_vis_per_tok: Vec<usize> = tok_seq_pos
            .iter()
            .map(|&(_, pos)| (pos + 1) / ratio)
            .collect();
        let max_vis_all = n_vis_per_tok.iter().copied().max().unwrap_or(0);
        if max_vis_all == 0 {
            if self.d41.candidate_source_layer == Some(layer) {
                *cand_blocks = Some(vec![Vec::new(); t]);
            }
            return Ok(vec![Vec::new(); t]);
        }

        let bs = self.cfg_block_size(ctx);
        let d_h = self.d41.head_dim;
        let d_idx = self.d41.indexer_key_length;
        let n_idx_h = self.d41.indexer_heads;
        let top_k = self.d41.indexer_top_k;
        let comp_prefix = format!("blk.{kv_src}.comp");
        let comp_width = d_h + d_idx;

        let iq = be.linear(qr, &self.n(layer, "indexer.attn_q_b"), p)?; // [T, n_idx_h * d_idx]
        let iq = self.apply_rope(be, &iq, positions, n_idx_h, d_idx, layer, false)?;
        let iw = be.linear(cur, &self.n(layer, "indexer.proj"), p)?; // [T, n_idx_h]
        let iw = be.scale(&iw, 1.0 / ((n_idx_h * d_idx) as f32).sqrt())?;

        let iq_f = be.get_floats(&iq)?;
        let iw_f = be.get_floats(&iw)?;

        // Read all compressed rows visible to each sequence from `comp_prefix`
        let n_seqs = ctx.seq_lens.len();
        let mut seq_max_vis = vec![0usize; n_seqs];
        for (ti, &(seq, _)) in tok_seq_pos.iter().enumerate() {
            seq_max_vis[seq] = seq_max_vis[seq].max(n_vis_per_tok[ti]);
        }
        let mut seq_slots: Vec<Vec<i32>> = Vec::with_capacity(n_seqs);
        let mut flat_slots: Vec<i32> = Vec::new();
        let mut seq_off: Vec<usize> = Vec::with_capacity(n_seqs);
        for seq in 0..n_seqs {
            seq_off.push(flat_slots.len());
            let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            let mv = seq_max_vis[seq];
            let mut slots = Vec::with_capacity(mv);
            for r in 0..mv {
                let s = tbl[r / bs] * bs as i32 + (r % bs) as i32;
                slots.push(s);
                flat_slots.push(s);
            }
            seq_slots.push(slots);
        }
        let comp_rows = if flat_slots.is_empty() {
            Vec::new()
        } else {
            be.get_floats(&be.kv_read_rows(&comp_prefix, &flat_slots)?)?
        };

        let pick_blk = self.d41.candidate_source_layer == Some(layer);
        let use_blk =
            self.d41.candidate_source_layer.is_some_and(|cs| layer > cs) && cand_blocks.is_some();
        let cand_bs = self.d41.candidate_block_size;
        let cand_kb = self.d41.candidate_top_k_blocks;
        let prev_cands = cand_blocks.as_deref();

        let results: Vec<(Vec<i32>, Option<Vec<usize>>)> = (0..t)
            .into_par_iter()
            .map(|ti| {
                let (seq, _) = tok_seq_pos[ti];
                let n_vis = n_vis_per_tok[ti];
                if n_vis == 0 {
                    return (Vec::new(), if pick_blk { Some(Vec::new()) } else { None });
                }
                let base_row = seq_off[seq];
                let mut scores = vec![f32::NEG_INFINITY; n_vis];

                let allowed_row = |r: usize| -> bool {
                    if !use_blk {
                        return true;
                    }
                    let blk = r / cand_bs;
                    prev_cands
                        .and_then(|c| c.get(ti))
                        .is_some_and(|blks| blks.binary_search(&blk).is_ok())
                };

                for r in 0..n_vis {
                    if !allowed_row(r) {
                        continue;
                    }
                    let k_off = (base_row + r) * comp_width + d_h;
                    let kr = &comp_rows[k_off..k_off + d_idx];
                    let mut s = 0f32;
                    for h in 0..n_idx_h {
                        let q_off = (ti * n_idx_h + h) * d_idx;
                        let qr_h = &iq_f[q_off..q_off + d_idx];
                        let mut dot = 0f32;
                        for d in 0..d_idx {
                            dot += qr_h[d] * kr[d];
                        }
                        if dot > 0.0 {
                            s += dot * iw_f[ti * n_idx_h + h];
                        }
                    }
                    scores[r] = s;
                }

                // Level 1: select top candidate blocks (newest visible block pinned by +1e30)
                let new_cands = if pick_blk {
                    let n_blk = n_vis.div_ceil(cand_bs);
                    let mut bmax = vec![f32::NEG_INFINITY; n_blk];
                    for r in 0..n_vis {
                        let b = r / cand_bs;
                        if scores[r] > bmax[b] {
                            bmax[b] = scores[r];
                        }
                    }
                    let newest = (n_vis - 1) / cand_bs;
                    bmax[newest] += 1e30f32;
                    let mut bidx: Vec<usize> = (0..n_blk).collect();
                    let keep_b = cand_kb.min(n_blk);
                    bidx.sort_unstable_by(|&a, &b| bmax[b].total_cmp(&bmax[a]).then(a.cmp(&b)));
                    bidx.truncate(keep_b);
                    bidx.sort_unstable();
                    Some(bidx)
                } else {
                    None
                };

                // Select top `min(top_k, n_vis)` rows
                let keep = top_k.min(n_vis);
                let mut ridx: Vec<usize> = (0..n_vis).collect();
                if keep < n_vis {
                    ridx.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    ridx.truncate(keep);
                    ridx.sort_unstable();
                }
                let slots: Vec<i32> = ridx.into_iter().map(|r| seq_slots[seq][r]).collect();
                (slots, new_cands)
            })
            .collect();

        let mut out_slots = Vec::with_capacity(t);
        let mut out_cands = if pick_blk {
            Some(Vec::with_capacity(t))
        } else {
            None
        };
        for (s, c) in results {
            out_slots.push(s);
            if let (Some(dst), Some(cb)) = (out_cands.as_mut(), c) {
                dst.push(cb);
            }
        }
        if let Some(c) = out_cands {
            *cand_blocks = Some(c);
        }
        Ok(out_slots)
    }

    /// DeepSeek-V4.1 attention sublayer.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        positions: &[u32],
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        layer: usize,
        topk_by_src: &mut HashMap<usize, Vec<Vec<i32>>>,
        cand_blocks: &mut Option<Vec<Vec<usize>>>,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let n_h = self.cfg.num_attention_heads;
        let d_h = self.d41.head_dim;
        let ratio = self.d41.compress_ratio(layer);

        let qr_raw = be.linear(cur, &self.n(layer, "attn_q_a"), p)?;
        let qr = be.rmsnorm(&qr_raw, &self.n(layer, "attn_q_a_norm"), self.eps())?;
        let q = be.linear(&qr, &self.n(layer, "attn_q_b"), p)?; // [T, n_h * d_h]
        let q = self.apply_rope(be, &q, positions, n_h, d_h, layer, false)?;

        let kv_raw = be.rmsnorm(
            &be.linear(cur, &self.n(layer, "attn_kv"), p)?,
            &self.n(layer, "attn_kv_a_norm"),
            self.eps(),
        )?;
        let kv_raw = self.apply_rope(be, &kv_raw, positions, 1, d_h, layer, false)?;

        if ratio > 0 {
            if self.d41.kv_source(layer) == Some(layer) {
                self.update_compressed_kv(be, cur, tok_seq_pos, ctx, layer, ratio, p)?;
            }
            if self.d41.topk_source(layer) == Some(layer) {
                let kv_src = self.d41.kv_source(layer).ok_or_else(|| {
                    EngineError::Format(format!("layer {layer}: topk_source without kv_source"))
                })?;
                let sel = self.run_indexer(
                    be,
                    cur,
                    &qr,
                    positions,
                    tok_seq_pos,
                    ctx,
                    layer,
                    kv_src,
                    ratio,
                    cand_blocks,
                    p,
                )?;
                topk_by_src.insert(layer, sel);
            }
        }

        let comp_prefix = self.d41.kv_source(layer).map(|s| format!("blk.{s}.comp"));
        let comp_sel = self
            .d41
            .topk_source(layer)
            .and_then(|s| topk_by_src.get(&s))
            .map(|v| v.as_slice());

        let attn = be.dsv41_single_kv_attention(
            &q,
            &kv_raw,
            &format!("blk.{layer}.attn"),
            &self.n(layer, "attn_sinks"),
            self.d41.sliding_window,
            comp_prefix.as_deref(),
            comp_sel,
            ctx,
        )?;

        // De-RoPE (inverse rotation `-sin`) before grouped low-rank output projection
        let attn = self.apply_rope(be, &attn, positions, n_h, d_h, layer, true)?;

        // Grouped low-rank output projection: split [T, G*d_g] -> G slices of [T, d_g]
        let g_cnt = self.d41.output_group_count;
        let d_g = (n_h / g_cnt) * d_h;
        let mut rem = attn;
        let mut oa_parts: Vec<TensorHandle> = Vec::with_capacity(g_cnt);
        for gi in 0..g_cnt {
            let chunk = if gi + 1 < g_cnt {
                let (head, tail) = be.split_cols(&rem, d_g)?;
                rem = tail;
                head
            } else {
                rem.clone()
            };
            let proj = be.linear(&chunk, &format!("blk.{layer}.attn_output_a.g{gi}"), p)?;
            oa_parts.push(proj);
        }
        let mut oa = oa_parts.remove(0);
        for part in oa_parts {
            oa = be.concat_cols(&oa, &part)?;
        }
        be.linear(&oa, &self.n(layer, "attn_output_b"), p)
    }

    /// DeepSeek-V4.1 MoE + shared expert FFN sublayer.
    #[allow(clippy::needless_range_loop)]
    fn ffn_moe(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let t = cur.shape()[0];
        let e = self.cfg.num_experts;
        let k = self.cfg.num_experts_per_tok;

        let logits_t = be.linear(cur, &self.n(layer, "ffn_gate_inp"), p)?;
        let logits = be.get_floats(&logits_t)?;
        let bias = self.router_bias(be, layer, e);
        let normalize = self.cfg.normalize_expert_weights && k > 1;
        let scale = self.d41.expert_weights_scale;

        let mut ids = Vec::with_capacity(t * k);
        let mut weights = Vec::with_capacity(t * k);
        for ti in 0..t {
            let row = &logits[ti * e..(ti + 1) * e];
            let mut probs = vec![0f32; e];
            let mut sel_scores = vec![0f32; e];
            for i in 0..e {
                let z = row[i];
                let sp = if z > 0.0 {
                    z + (-z).exp().ln_1p()
                } else {
                    z.exp().ln_1p()
                };
                let pr = sp.max(0.0).sqrt();
                probs[i] = pr;
                sel_scores[i] = pr + bias.as_ref().map_or(0.0, |b| b[i]);
            }
            let mut idx: Vec<usize> = (0..e).collect();
            idx.sort_unstable_by(|&a, &b| sel_scores[b].total_cmp(&sel_scores[a]).then(a.cmp(&b)));
            idx.truncate(k);

            let mut w_sum = 0f32;
            let base = weights.len();
            for &id in &idx {
                let w = probs[id];
                ids.push(id as u32);
                weights.push(w);
                w_sum += w;
            }
            if normalize {
                let inv = 1.0 / (w_sum + 1e-20);
                for w in &mut weights[base..base + k] {
                    *w *= inv;
                }
            }
            if scale != 1.0 {
                for w in &mut weights[base..base + k] {
                    *w *= scale;
                }
            }
        }

        if let Ok(mut usage) = self.last_usage.lock() {
            if layer < usage.len() {
                usage[layer] = ids.clone();
            }
        }

        let clamp_exp = self.d41.swiglu_clamp_exp_at(layer);
        let moe = be.moe_blob(
            cur,
            &format!("blk.{layer}.experts"),
            &ids,
            &weights,
            clamp_exp,
            p,
        )?;

        if self.d41.expert_shared_count > 0 {
            let clamp_sh = self.d41.swiglu_clamp_shexp_at(layer);
            let n_g = self.n(layer, "ffn_gate_shexp");
            let n_u = self.n(layer, "ffn_up_shexp");
            let gu = be.linears(cur, &[&n_g, &n_u], p)?;
            let act = be.silu_mul_clamped(&gu[0], &gu[1], clamp_sh)?;
            let sh = be.linear(&act, &self.n(layer, "ffn_down_shexp"), p)?;
            be.add(&moe, &sh)
        } else {
            Ok(moe)
        }
    }
}

impl CausalLM for DeepSeek41ForCausalLM {
    fn architecture(&self) -> &str {
        "deepseek41"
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
        if input_ids.len() != positions.len() || positions.len() != ctx.slot_mapping.len() {
            return Err(EngineError::InvalidArgument(format!(
                "deepseek41 forward: {} ids, {} positions, {} slots",
                input_ids.len(),
                positions.len(),
                ctx.slot_mapping.len()
            )));
        }
        let be = ctx.backend;
        let p = ctx.profile;
        let hc = self.d41.hc_count;
        let d = self.cfg.hidden_size;
        let eps = self.eps();

        // Map each flat token to (seq, pos)
        let mut tok_seq_pos = Vec::with_capacity(input_ids.len());
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let kv_len = ctx.seq_lens[seq] as usize;
            let n_new = qe - qs;
            for j in 0..n_new {
                tok_seq_pos.push((seq, kv_len - n_new + j));
            }
        }

        let emb = be.embedding(input_ids, "token_embd")?;
        let mut x = be.repeat_groups(&emb, hc)?; // [T, H * D]
        let mut pre_prev: Option<TensorHandle> = None;
        let mut topk_by_src: HashMap<usize, Vec<Vec<i32>>> = HashMap::new();
        let mut cand_blocks: Option<Vec<Vec<usize>>> = None;

        for l in 0..self.cfg.num_layers {
            // (a) Engram
            if let Some(module) = self.d41.engram_module(l) {
                x = self.engram(be, &x, input_ids, ctx, l, module, p)?;
            }

            // (b) Single-Pass mHC (Attention)
            let residual = x.clone();
            let flat_norm = be.rmsnorm_plain(&x, eps)?;
            let attn_mixes_raw = be.linear(&flat_norm, &self.n(l, "hc_attn_fn"), p)?;
            let (attn_pre, attn_post, attn_comb) = be.dsv41_hc_mixes(
                &attn_mixes_raw,
                &self.n(l, "hc_attn_scale"),
                &self.n(l, "hc_attn_base"),
                hc,
                self.d41.hc_eps,
                self.d41.hc_sinkhorn_iters,
            )?;
            let cur = match pre_prev {
                Some(ref pp) => self.hc_collapse(be, &x, pp)?,
                None => be.split_cols(&x, d)?.0, // layer 0: stream 0
            };
            let cur = be.rmsnorm(&cur, &self.n(l, "attn_norm"), eps)?;

            // (c) Attention
            let y_a = self.attention(
                be,
                &cur,
                positions,
                &tok_seq_pos,
                ctx,
                l,
                &mut topk_by_src,
                &mut cand_blocks,
                p,
            )?;
            x = be.dsv41_hc_post(&y_a, &residual, &attn_post, &attn_comb, hc)?;

            // (d) Single-Pass mHC (FFN / MoE)
            let residual = x.clone();
            let flat_norm = be.rmsnorm_plain(&x, eps)?;
            let ffn_mixes_raw = be.linear(&flat_norm, &self.n(l, "hc_ffn_fn"), p)?;
            let (ffn_pre, ffn_post, ffn_comb) = be.dsv41_hc_mixes(
                &ffn_mixes_raw,
                &self.n(l, "hc_ffn_scale"),
                &self.n(l, "hc_ffn_base"),
                hc,
                self.d41.hc_eps,
                self.d41.hc_sinkhorn_iters,
            )?;
            pre_prev = Some(ffn_pre);

            let cur = self.hc_collapse(be, &x, &attn_pre)?;
            let cur = be.rmsnorm(&cur, &self.n(l, "ffn_norm"), eps)?;
            let y_f = self.ffn_moe(be, &cur, l, p)?;
            x = be.dsv41_hc_post(&y_f, &residual, &ffn_post, &ffn_comb, hc)?;
        }

        // Final output head: collapse with last FFN's `pre_prev` (no output_hc_fn in V4.1)
        let rows: Vec<u32> = (0..ctx.seq_lens.len())
            .map(|s| (ctx.cu_seqlens_q[s + 1] - 1) as u32)
            .collect();
        let x_last = be.gather_rows(&x, &rows)?;
        let pre_last = match pre_prev {
            Some(ref pp) => be.gather_rows(pp, &rows)?,
            None => be.host_tensor(rows.len(), hc, vec![1.0 / hc as f32; rows.len() * hc])?,
        };
        let cur = self.hc_collapse(be, &x_last, &pre_last)?;
        let cur = be.rmsnorm(&cur, "output_norm", eps)?;
        be.linear(&cur, "output", p)
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        backend.embedding(input_ids, "token_embd")
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        format!("blk.{layer}.attn")
    }

    fn allocate_aux_kv_caches(
        &self,
        backend: &dyn ComputeBackend,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<()> {
        let comp_width = self.d41.head_dim + self.d41.indexer_key_length;
        for layer in 0..self.cfg.num_layers {
            let ratio = self.d41.compress_ratio(layer);
            if ratio > 0 {
                backend.allocate_kv_cache(
                    &format!("blk.{layer}.comp"),
                    num_blocks,
                    block_size,
                    1,
                    comp_width,
                )?;
                if ratio == 2 {
                    backend.allocate_kv_cache(
                        &format!("blk.{layer}.comp_pending"),
                        num_blocks,
                        block_size,
                        1,
                        2 * self.d41.head_dim,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn as_moe(&self) -> Option<&dyn SupportsMoE> {
        Some(self)
    }
}

impl SupportsMoE for DeepSeek41ForCausalLM {
    fn num_experts(&self) -> usize {
        self.cfg.num_experts
    }

    fn experts_per_tok(&self) -> usize {
        self.cfg.num_experts_per_tok
    }

    fn expert_prefix(&self, layer: usize, expert: usize) -> String {
        format!("blk.{layer}.experts.{expert}")
    }

    fn last_expert_usage(&self, layer: usize) -> Vec<u32> {
        self.last_usage
            .lock()
            .map(|u| u.get(layer).cloned().unwrap_or_default())
            .unwrap_or_default()
    }
}
