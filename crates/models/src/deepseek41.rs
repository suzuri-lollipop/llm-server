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
    CausalLM, ComputeBackend, DeepSeek41Config, DraftEarlyStop, DraftProposal, Dsv41CandBlocks,
    Dsv41Selection, EngineConfig, EngineError, ForwardContext, KernelDispatchProfile, ModelConfig,
    Result, SparseSelectionDevice, SupportsMoE, TensorHandle, VerifyForwardOutput,
};
use rayon::prelude::*;

pub struct DeepSeek41ForCausalLM {
    cfg: ModelConfig,
    d41: DeepSeek41Config,
    names: Mutex<HashMap<(usize, &'static str), Arc<str>>>,
    last_usage: Mutex<Vec<Vec<u32>>>,
    block_size: usize,
    max_num_seqs: usize,
    dspark_mask_emb: Mutex<Option<TensorHandle>>,
}

impl DeepSeek41ForCausalLM {
    pub fn new(config: &EngineConfig, _prefix: &str) -> Self {
        let n_layers = config.model.num_layers;
        Self {
            cfg: config.model.clone(),
            d41: config.model.deepseek41.clone().expect("deepseek41 config"),
            names: Mutex::new(HashMap::new()),
            last_usage: Mutex::new(vec![Vec::new(); n_layers]),
            block_size: config.scheduler.block_size,
            max_num_seqs: config.scheduler.max_num_seqs.max(8),
            dspark_mask_emb: Mutex::new(None),
        }
    }

    fn has_dspark_loaded(&self, be: &dyn ComputeBackend) -> bool {
        self.d41.dspark.is_some() && be.has_weight("dspark.fc")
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

    #[inline]
    fn comp_block_size(bs: usize, ratio: usize) -> usize {
        if ratio > 1 && bs.is_multiple_of(ratio) {
            bs / ratio
        } else {
            bs
        }
    }

    #[inline]
    fn comp_slot_of(tbl: &[i32], bs: usize, comp_bs: usize, ratio: usize, r: usize) -> i32 {
        if comp_bs * ratio == bs {
            tbl[r / comp_bs] * comp_bs as i32 + (r % comp_bs) as i32
        } else {
            let pos0 = r * ratio;
            tbl[pos0 / bs] * comp_bs as i32 + (pos0 % bs) as i32
        }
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
        be.dsv41_hc_collapse(x, pre, self.d41.hc_count)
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
        let comp_bs = Self::comp_block_size(bs, ratio);
        let comp_prefix = format!("blk.{layer}.comp");
        if be.kv_num_blocks(&comp_prefix) != Some(blocks) {
            be.allocate_dsv41_comp_cache(
                &comp_prefix,
                blocks,
                comp_bs,
                self.d41.head_dim,
                self.d41.indexer_key_length,
            )?;
        }
        if ratio == 2 {
            let pend_prefix = format!("blk.{layer}.comp_pending");
            if be.kv_num_blocks(&pend_prefix) != Some(blocks) {
                be.allocate_dsv41_pending_cache(&pend_prefix, blocks, bs, self.d41.head_dim)?;
            }
        }
        Ok(())
    }

    /// KV-source compressor: pools groups of `ratio` tokens into `[comp | k_idx]`
    /// and writes completed rows into `blk.{layer}.comp`.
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
        let comp_bs = Self::comp_block_size(bs, ratio);
        let d_h = self.d41.head_dim;
        let d_idx = self.d41.indexer_key_length;
        let comp_prefix = format!("blk.{layer}.comp");
        let comp_slot = |seq: usize, r: usize| -> i32 {
            let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            Self::comp_slot_of(tbl, bs, comp_bs, ratio, r)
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
                .map(|&(seq, pos)| comp_slot(seq, pos))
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

        let Some(pooled_t) = be.dsv41_pool_and_stage_ratio2(
            &pend_prefix,
            &state_kv,
            &state_score,
            tok_seq_pos,
            ctx,
            d_h,
        )?
        else {
            return Ok(());
        };
        let comp_pre = be.rmsnorm(
            &pooled_t,
            &self.n(layer, "attn_compressor_norm"),
            self.eps(),
        )?;

        // A compressed group `r = (pos - 1) / 2` represents raw positions `[pos-1, pos]`.
        // With compact `comp_bs = bs / 2`, `r` sits inside the exact same physical block
        // `tbl[(pos - 1) / bs]` at intra-block index `r % comp_bs`, preserving RadixCache
        // prefix-block isolation while halving VRAM on all `ratio == 2` layers.
        let mut write_pos: Vec<u32> = Vec::new();
        let mut write_slots: Vec<i32> = Vec::new();
        for &(seq, pos) in tok_seq_pos {
            if !pos.is_multiple_of(2) {
                write_pos.push((pos - 1) as u32);
                write_slots.push(comp_slot(seq, (pos - 1) / 2));
            }
        }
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
        cand_blocks: &mut Option<Dsv41CandBlocks>,
        p: KernelDispatchProfile,
    ) -> Result<Dsv41Selection> {
        let t = positions.len();
        let n_vis_per_tok: Vec<usize> = tok_seq_pos
            .iter()
            .map(|&(_, pos)| (pos + 1) / ratio)
            .collect();
        let max_vis_all = n_vis_per_tok.iter().copied().max().unwrap_or(0);
        if max_vis_all == 0 {
            if self.d41.candidate_source_layer == Some(layer) {
                *cand_blocks = Some(Dsv41CandBlocks::Host(vec![Vec::new(); t]));
            }
            return Ok(Dsv41Selection::Host(vec![Vec::new(); t]));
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

        let pick_blk = self.d41.candidate_source_layer == Some(layer);
        let use_blk =
            self.d41.candidate_source_layer.is_some_and(|cs| layer > cs) && cand_blocks.is_some();
        let cand_bs = self.d41.candidate_block_size;
        let cand_kb = self.d41.candidate_top_k_blocks;

        // Fast device-resident GPU indexer (zero D2H of `.comp`, zero H2D re-upload!)
        if let Some((sel, new_cands)) = be.dsv41_sparse_indexer(
            &iq,
            &iw,
            &comp_prefix,
            d_h,
            d_idx,
            n_idx_h,
            ratio,
            top_k,
            pick_blk,
            use_blk,
            cand_bs,
            cand_kb,
            cand_blocks.as_ref(),
            ctx,
        )? {
            if let Some(c) = new_cands {
                *cand_blocks = Some(c);
            }
            return Ok(sel);
        }

        let iq = be.dsv41_round_indexer_q(&iq, d_idx)?;
        let iq_f = be.get_floats(&iq)?;
        let iw_f = be.get_floats(&iw)?;
        let comp_bs = Self::comp_block_size(bs, ratio);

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
                let s = Self::comp_slot_of(tbl, bs, comp_bs, ratio, r);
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

        let prev_cands: Option<&[Vec<usize>]> = match cand_blocks.as_ref() {
            Some(Dsv41CandBlocks::Host(v)) => Some(v.as_slice()),
            _ => None,
        };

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
            *cand_blocks = Some(Dsv41CandBlocks::Host(c));
        }
        Ok(Dsv41Selection::Host(out_slots))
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
        topk_by_src: &mut HashMap<usize, Dsv41Selection>,
        cand_blocks: &mut Option<Dsv41CandBlocks>,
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
            .and_then(|s| topk_by_src.get(&s));

        let attn = be.dsv41_single_kv_attention_sel(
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

        // Grouped low-rank output projection `[T, G*d_g]` -> `[T, G*r_o]` -> `[T, D]`
        let g_cnt = self.d41.output_group_count;
        let d_g = (n_h / g_cnt) * d_h;
        let oa = be.dsv41_attn_output_a(&attn, layer, g_cnt, d_g, p)?;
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
        let k = self.cfg.num_experts_per_tok;
        let logits_t = be.linear(cur, &self.n(layer, "ffn_gate_inp"), p)?;
        let normalize = self.cfg.normalize_expert_weights && k > 1;
        let scale = self.d41.expert_weights_scale;
        let bias_name = self.n(layer, "exp_probs_b");
        let (ids, weights) =
            be.dsv41_route_topk(&logits_t, Some(&bias_name), layer, k, normalize, scale)?;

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
    /// Shared forward pass supporting `ctx.logit_rows` / `export_rows` and
    /// bit-exact final-layer early gather / skip for intermediate prefill chunks.
    /// Returns `(logits, post_norm_hidden)`.
    fn forward_inner(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        export_rows: Option<&[u32]>,
    ) -> Result<(TensorHandle, TensorHandle)> {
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
        let t = input_ids.len();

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

        // Map each flat token to (seq, pos)
        let mut tok_seq_pos = Vec::with_capacity(t);
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let kv_len = ctx.seq_lens[seq] as usize;
            let n_new = qe - qs;
            for j in 0..n_new {
                tok_seq_pos.push((seq, kv_len - n_new + j));
            }
        }

        let dspark_cfg = if self.has_dspark_loaded(be) {
            self.d41.dspark.as_ref()
        } else {
            None
        };
        let mut inject_rows: Vec<u32> = Vec::new();
        let mut inject_seq_ids: Vec<u64> = Vec::new();
        let mut inject_pos: Vec<u32> = Vec::new();
        if let Some(ds) = dspark_cfg {
            let win = ds.sliding_window;
            for seq in 0..ctx.seq_lens.len() {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                let keep = n_new.min(win);
                let skip = n_new - keep;
                let kv_len = ctx.seq_lens[seq] as usize;
                let sid = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                for j in skip..n_new {
                    inject_rows.push((qs + j) as u32);
                    inject_seq_ids.push(sid);
                    inject_pos.push((kv_len - n_new + j) as u32);
                }
            }
        }
        let mut dspark_feats: Vec<Option<TensorHandle>> = dspark_cfg
            .map(|ds| vec![None; ds.target_layers.len()])
            .unwrap_or_default();
        let mut dspark_captured = 0usize;

        let emb = be.embedding(input_ids, "token_embd")?;
        let mut x = be.repeat_groups(&emb, hc)?; // [T, H * D]
        let mut pre_prev: Option<TensorHandle> = None;
        let mut topk_by_src: HashMap<usize, Dsv41Selection> = HashMap::new();
        let mut cand_blocks: Option<Dsv41CandBlocks> = None;
        let mut gathered_early = false;

        for l in 0..self.cfg.num_layers {
            // (a) Engram
            if let Some(module) = self.d41.engram_module(l) {
                x = self.engram(be, &x, input_ids, ctx, l, module, p)?;
            }

            // (a') DSpark target feature tap: stream-mean AFTER Engram and BEFORE
            // Attention mHC (and BEFORE final-layer post-attention early skip/gather).
            if let Some(ds) = dspark_cfg {
                if !inject_rows.is_empty() {
                    if let Some(slot_idx) = ds.target_layers.iter().position(|&tl| tl == l) {
                        let x_sub = if inject_rows.len() == t
                            && inject_rows
                                .iter()
                                .enumerate()
                                .all(|(i, &r)| r as usize == i)
                        {
                            x.clone()
                        } else {
                            be.gather_rows(&x, &inject_rows)?
                        };
                        let f_mean = be.group_mean(&x_sub, hc)?;
                        if dspark_feats[slot_idx].is_none() {
                            dspark_captured += 1;
                        }
                        dspark_feats[slot_idx] = Some(f_mean);
                        if dspark_captured == ds.target_layers.len() {
                            let mut parts: Vec<TensorHandle> = dspark_feats
                                .iter_mut()
                                .map(|opt| opt.take().expect("dspark target feature"))
                                .collect();
                            let mut feat_cat = parts.remove(0);
                            for part in parts {
                                feat_cat = be.concat_cols(&feat_cat, &part)?;
                            }
                            crate::dspark::inject_dspark_target_features(
                                be,
                                ds,
                                &feat_cat,
                                &inject_seq_ids,
                                &inject_pos,
                                p,
                            )?;
                        }
                    }
                }
            }

            // (b) Single-Pass mHC (Attention)
            let residual = x.clone();
            let flat_norm = be.rmsnorm_plain(&x, eps)?;
            let attn_mixes_raw = be.linear(&flat_norm, &self.n(l, "hc_attn_fn"), p)?;
            let (mut attn_pre, attn_post, attn_comb) = be.dsv41_hc_mixes(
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

            // Bit-exact final-layer early skip / gather: after layer `L - 1`'s attention has
            // populated KV / compressed KV caches for all tokens, FFN + head are strictly
            // token-independent.
            if l + 1 == self.cfg.num_layers && rows.is_empty() {
                return Ok((
                    TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                    TensorHandle::matrix(0, d, Arc::new(Vec::<f32>::new())),
                ));
            }
            x = be.dsv41_hc_post(&y_a, &residual, &attn_post, &attn_comb, hc)?;
            if l + 1 == self.cfg.num_layers && !all_rows {
                x = be.gather_rows(&x, rows)?;
                attn_pre = be.gather_rows(&attn_pre, rows)?;
                gathered_early = true;
            }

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

        if rows.is_empty() {
            return Ok((
                TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                TensorHandle::matrix(0, d, Arc::new(Vec::<f32>::new())),
            ));
        }

        // Final output head: collapse with last FFN's `pre_prev` (no output_hc_fn in V4.1)
        let (x_last, pre_last) = if gathered_early || all_rows {
            let pre_l = match pre_prev {
                Some(ref pp) => pp.clone(),
                None => be.host_tensor(rows.len(), hc, vec![1.0 / hc as f32; rows.len() * hc])?,
            };
            (x, pre_l)
        } else {
            let xl = be.gather_rows(&x, rows)?;
            let pl = match pre_prev {
                Some(ref pp) => be.gather_rows(pp, rows)?,
                None => be.host_tensor(rows.len(), hc, vec![1.0 / hc as f32; rows.len() * hc])?,
            };
            (xl, pl)
        };
        let cur = self.hc_collapse(be, &x_last, &pre_last)?;
        let hidden = be.rmsnorm(&cur, "output_norm", eps)?;
        let logits = be.linear(&hidden, "output", p)?;
        Ok((logits, hidden))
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
        Ok(self.forward_inner(input_ids, positions, ctx, None)?.0)
    }

    fn supports_export_forward(&self) -> bool {
        true
    }

    fn supports_dfly2(&self, backend: &dyn ComputeBackend) -> bool {
        self.has_dspark_loaded(backend)
    }

    fn dfly2_max_draft_tokens(&self) -> usize {
        self.d41
            .dspark
            .as_ref()
            .map(engine_core::DsparkConfig::max_draft_tokens)
            .unwrap_or(0)
    }

    fn draft_block_device(
        &self,
        backend: &dyn ComputeBackend,
        seq_ids: &[u64],
        seeds: &[u32],
        positions: &[u32],
        _target_hidden: &TensorHandle,
        _prefix_lens: &[i32],
        _block_tables: &[i32],
        _max_blocks_per_seq: usize,
        _block_size: usize,
        _target_selections: &[Vec<Vec<i32>>],
        _target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        max_k: usize,
        conf_threshold: f32,
        early_stop: Option<DraftEarlyStop<'_>>,
    ) -> Result<DraftProposal> {
        let Some(ds) = self.d41.dspark.as_ref() else {
            return Err(EngineError::UnsupportedArchitecture(
                "deepseek41: no DSpark drafter configured".into(),
            ));
        };
        let mask_emb = {
            let mut guard = self.dspark_mask_emb.lock().expect("dspark_mask_emb");
            if let Some(ref emb) = *guard {
                emb.clone()
            } else {
                let emb = backend.embedding(&[ds.mask_token_id], "token_embd")?;
                *guard = Some(emb.clone());
                emb
            }
        };
        crate::dspark::propose_dspark(
            backend,
            ds,
            seq_ids,
            seeds,
            positions,
            &mask_emb,
            max_k,
            conf_threshold,
            early_stop,
        )
    }

    fn draft_block_stochastic(
        &self,
        backend: &dyn ComputeBackend,
        seq_ids: &[u64],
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
        early_stop: Option<DraftEarlyStop<'_>>,
        _sampling: Option<&[engine_core::SamplingParams]>,
        _step_seeds: Option<&[u64]>,
    ) -> Result<DraftProposal> {
        self.draft_block_device(
            backend,
            seq_ids,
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
        )
    }

    fn forward_export(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        let (logits, hidden) = self.forward_inner(input_ids, positions, ctx, Some(logit_rows))?;
        Ok(VerifyForwardOutput {
            logits,
            hidden,
            target_selections: Vec::new(),
            target_selections_device: Vec::new(),
            mtp_all_hidden: None,
            greedy_argmax_keys: None,
        })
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

    fn layer_kv_window(&self, _layer: usize) -> usize {
        self.d41.sliding_window
    }

    fn allocate_aux_kv_caches(
        &self,
        backend: &dyn ComputeBackend,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<()> {
        for layer in 0..self.cfg.num_layers {
            let ratio = self.d41.compress_ratio(layer);
            // Only KV-source layers (`[2, 8, 14, 20]` in 1214) own `.comp` / `.comp_pending`;
            // downstream consumer layers read `blk.{kv_src}.comp`.
            if ratio > 0 && self.d41.kv_source(layer) == Some(layer) {
                let comp_bs = Self::comp_block_size(block_size, ratio);
                backend.allocate_dsv41_comp_cache(
                    &format!("blk.{layer}.comp"),
                    num_blocks,
                    comp_bs,
                    self.d41.head_dim,
                    self.d41.indexer_key_length,
                )?;
                if ratio == 2 {
                    backend.allocate_dsv41_pending_cache(
                        &format!("blk.{layer}.comp_pending"),
                        num_blocks,
                        block_size,
                        self.d41.head_dim,
                    )?;
                }
            }
        }
        if let Some(ds) = &self.d41.dspark {
            if backend.has_weight("dspark.fc") {
                for s in 0..ds.num_stages {
                    backend.allocate_dspark_kv_cache(
                        &format!("dspark.blk.{s}.attn"),
                        self.max_num_seqs,
                        ds.sliding_window,
                        ds.head_dim,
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
