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

fn join_prefix(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

struct DeepSeek41LayerNames {
    attn_cache: String,
    comp_cache: String,
    comp_pending: String,
    attn_output_a: String,
    experts: String,
    suffixes: HashMap<&'static str, String>,
}

impl DeepSeek41LayerNames {
    fn new(prefix: &str, layer: usize) -> Self {
        let lp = join_prefix(prefix, &format!("blk.{layer}"));
        const SUFFIXES: &[&str] = &[
            "engram_kv",
            "engram_gate",
            "attn_compressor_kv",
            "attn_compressor_norm",
            "attn_compressor_gate",
            "indexer.attn_k",
            "indexer.k_norm",
            "indexer.attn_q_b",
            "indexer.proj",
            "attn_q_a",
            "attn_q_a_norm",
            "attn_q_b",
            "attn_kv",
            "attn_kv_a_norm",
            "attn_sinks",
            "attn_output_b",
            "ffn_gate_inp",
            "exp_probs_b",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "attn_norm",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
            "ffn_norm",
        ];
        let mut suffixes = HashMap::with_capacity(SUFFIXES.len());
        for &s in SUFFIXES {
            suffixes.insert(s, format!("{lp}.{s}"));
        }
        Self {
            attn_cache: format!("{lp}.attn"),
            comp_cache: format!("{lp}.comp"),
            comp_pending: format!("{lp}.comp_pending"),
            attn_output_a: format!("{lp}.attn_output_a"),
            experts: format!("{lp}.experts"),
            suffixes,
        }
    }
}

struct DeepSeek41Names {
    prefix: String,
    token_embd: String,
    per_layer_token_embd: String,
    output_norm: String,
    output: String,
    dspark_fc: String,
    dspark_attn: Vec<String>,
    layers: Vec<DeepSeek41LayerNames>,
}

impl DeepSeek41Names {
    fn new(cfg: &ModelConfig, d41: &DeepSeek41Config, prefix: &str) -> Self {
        let layers = (0..cfg.num_layers)
            .map(|l| DeepSeek41LayerNames::new(prefix, l))
            .collect();
        let dspark_attn = d41
            .dspark
            .as_ref()
            .map(|ds| {
                (0..ds.num_stages)
                    .map(|s| format!("dspark.blk.{s}.attn"))
                    .collect()
            })
            .unwrap_or_default();
        Self {
            prefix: prefix.to_string(),
            token_embd: join_prefix(prefix, "token_embd"),
            per_layer_token_embd: join_prefix(prefix, "per_layer_token_embd"),
            output_norm: join_prefix(prefix, "output_norm"),
            output: join_prefix(prefix, "output"),
            dspark_fc: "dspark.fc".to_string(),
            dspark_attn,
            layers,
        }
    }
}

pub struct DeepSeek41ForCausalLM {
    cfg: ModelConfig,
    d41: DeepSeek41Config,
    names: DeepSeek41Names,
    last_usage: Mutex<Vec<Vec<u32>>>,
    block_size: usize,
    max_num_seqs: usize,
}

impl DeepSeek41ForCausalLM {
    pub fn new(config: &EngineConfig, prefix: &str) -> Self {
        let n_layers = config.model.num_layers;
        let d41 = config.model.deepseek41.clone().expect("deepseek41 config");
        let names = DeepSeek41Names::new(&config.model, &d41, prefix);
        Self {
            cfg: config.model.clone(),
            d41,
            names,
            last_usage: Mutex::new(vec![Vec::new(); n_layers]),
            block_size: config.scheduler.block_size,
            max_num_seqs: config.scheduler.max_num_seqs.max(8),
        }
    }

    fn has_dspark_loaded(&self, be: &dyn ComputeBackend) -> bool {
        self.d41.dspark.is_some() && be.has_weight(&self.names.dspark_fc)
    }

    #[inline]
    fn n(&self, layer: usize, suffix: &str) -> &str {
        self.names.layers[layer]
            .suffixes
            .get(suffix)
            .map(String::as_str)
            .expect("precomputed deepseek41 layer weight suffix")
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
        x: TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        layer: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        let (fb, fs, ext, bf, bs, orig) = self.rope_params(layer);
        be.rope_tail_yarn_owned(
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
    #[allow(dead_code)]
    fn hc_collapse(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        pre: &TensorHandle,
    ) -> Result<TensorHandle> {
        be.dsv41_hc_collapse(x, pre, self.d41.hc_count)
    }

    fn build_engram_rows(
        &self,
        input_ids: &[u32],
        ctx: &ForwardContext,
        module: usize,
    ) -> Vec<u32> {
        let eng = self.d41.engram.as_ref().expect("engram config");
        let cols = eng.num_heads();
        let t = input_ids.len();
        let prev_max = eng.ngram_size.saturating_sub(1);

        let mut rows: Vec<u32> = Vec::with_capacity(t * cols);
        let mut prev_stack = [0u32; 8];
        let mut prev_heap: Vec<u32> = Vec::new();
        let n_seqs = ctx.seq_lens.len();
        for seq in 0..n_seqs {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let hist = ctx.history.get(seq).map(|h| h.as_slice()).unwrap_or(&[]);
            let chunk = &input_ids[qs..qe];
            let base = hist.len();
            for (off, &tok_id) in chunk.iter().enumerate() {
                let pos_in_all = off + base;
                let start = pos_in_all.saturating_sub(prev_max);
                let prev_len = pos_in_all - start;
                let prev: &[u32] = if prev_len == 0 {
                    &[]
                } else if start >= base {
                    &chunk[start - base..off]
                } else if pos_in_all <= base {
                    &hist[start..pos_in_all]
                } else if prev_len <= prev_stack.len() {
                    let h_part = base - start;
                    prev_stack[..h_part].copy_from_slice(&hist[start..base]);
                    prev_stack[h_part..prev_len].copy_from_slice(&chunk[..off]);
                    &prev_stack[..prev_len]
                } else {
                    prev_heap.clear();
                    prev_heap.extend_from_slice(&hist[start..base]);
                    prev_heap.extend_from_slice(&chunk[..off]);
                    &prev_heap
                };
                let r = eng.hash_v41(module, tok_id, prev);
                rows.extend_from_slice(&r);
            }
        }
        rows
    }

    /// Engram module for layer `layer` (module index `module`).
    /// Zero-alloc rolling history window (`DS-4`), sub-chunked at `1024` tokens,
    /// consuming lookahead-prefetched rows when available, and fused `dsv41_engram_apply`.
    #[allow(clippy::too_many_arguments)]
    fn engram(
        &self,
        be: &dyn ComputeBackend,
        mut x: TensorHandle,
        input_ids: &[u32],
        ctx: &ForwardContext,
        layer: usize,
        module: usize,
        prefetch_tok: Option<u64>,
        batch_base: usize,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        const ENGRAM_SUB_CHUNK: usize = 4096;
        let eng = self.d41.engram.as_ref().expect("engram config");
        let hc = self.d41.hc_count;
        let cols = eng.num_heads();
        let t = input_ids.len();

        let take_or_embed = |sub_rows: &[u32], chunk_idx: usize| -> Result<TensorHandle> {
            if let Some(tok) = prefetch_tok {
                if let Some(h) =
                    be.take_prefetched_e4m3_slice(tok, batch_base + chunk_idx, 0, sub_rows.len())?
                {
                    return Ok(h);
                }
            }
            be.embedding(sub_rows, &self.names.per_layer_token_embd)
        };

        if t <= ENGRAM_SUB_CHUNK {
            let rows = self.build_engram_rows(input_ids, ctx, module);
            let gathered = take_or_embed(&rows, 0)?; // [T*cols, d_ple]
            let table = be.reshape(&gathered, t, cols * eng.head_dim)?;
            drop(gathered);
            let kv = be.linear(&table, self.n(layer, "engram_kv"), p)?; // [T, D*(H+1)]
            drop(table);
            return be.dsv41_engram_apply_slice(
                x,
                0,
                &kv,
                self.n(layer, "engram_gate"),
                hc,
                self.eps(),
            );
        }
        let rows = self.build_engram_rows(input_ids, ctx, module);
        let mut s0 = 0usize;
        let mut chunk_idx = 0usize;
        while s0 < t {
            let cnt = (t - s0).min(ENGRAM_SUB_CHUNK);
            let sub_rows = &rows[s0 * cols..(s0 + cnt) * cols];
            let gathered = take_or_embed(sub_rows, chunk_idx)?;
            let table = be.reshape(&gathered, cnt, cols * eng.head_dim)?;
            drop(gathered);
            let kv = be.linear(&table, self.n(layer, "engram_kv"), p)?;
            drop(table);
            x = be.dsv41_engram_apply_slice(
                x,
                s0,
                &kv,
                self.n(layer, "engram_gate"),
                hc,
                self.eps(),
            )?;
            s0 += cnt;
            chunk_idx += 1;
        }
        Ok(x)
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
        let main = &self.names.layers[layer].attn_cache;
        let blocks = be.kv_num_blocks(main).ok_or_else(|| {
            EngineError::Backend(format!(
                "no KV cache for {main}; allocate it before the first forward"
            ))
        })?;
        let bs = self.cfg_block_size(ctx);
        let comp_bs = Self::comp_block_size(bs, ratio);
        let comp_prefix = &self.names.layers[layer].comp_cache;
        if be.kv_num_blocks(comp_prefix) != Some(blocks) {
            be.allocate_dsv41_comp_cache(
                comp_prefix,
                blocks,
                comp_bs,
                self.d41.head_dim,
                self.d41.indexer_key_length,
            )?;
        }
        if ratio == 2 {
            let pend_prefix = &self.names.layers[layer].comp_pending;
            if be.kv_num_blocks(pend_prefix) != Some(blocks) {
                be.allocate_dsv41_pending_cache(pend_prefix, blocks, bs, self.d41.head_dim)?;
            }
        }
        Ok(())
    }

    /// Final compressed-KV source layer `yl` above which all layers `yl..L`
    /// share `kv_source == Some(yl)`, `compress_ratio == compress_ratio(yl) > 0`,
    /// `topk_source >= yl`, `candidate_source_layer >= yl`, and have no Engram,
    /// enabling bit-exact causal SWA receptive-field cone truncation (`DS-11`).
    fn causal_cone_skip_layer(&self) -> Option<usize> {
        if std::env::var_os("LK_NO_PROMPT_SKIP").is_some()
            || std::env::var_os("LK_TRACE_DIR").is_some()
            || self.d41.sliding_window == 0
        {
            return None;
        }
        let yl = (1..self.cfg.num_layers).find(|&l| {
            self.d41.compress_ratio(l) > 0
                && self.d41.kv_source(l) == Some(l)
                && ((l + 1)..self.cfg.num_layers).all(|fl| self.d41.kv_source(fl) == Some(l))
        })?;
        let r_yl = self.d41.compress_ratio(yl);
        if !self.d41.candidate_source_layer.is_none_or(|cs| cs >= yl) {
            return None;
        }
        let ok = (yl..self.cfg.num_layers).all(|l| {
            self.d41.compress_ratio(l) == r_yl
                && self.d41.kv_source(l) == Some(yl)
                && self.d41.topk_source(l).is_none_or(|ts| ts >= yl)
                && self.d41.engram_module(l).is_none()
        });
        ok.then_some(yl)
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
        let comp_prefix = &self.names.layers[layer].comp_cache;
        let comp_slot = |seq: usize, r: usize| -> i32 {
            let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            Self::comp_slot_of(tbl, bs, comp_bs, ratio, r)
        };

        if ratio == 1 {
            let state_kv = be.linear(cur, self.n(layer, "attn_compressor_kv"), p)?; // [T, d_h]
                                                                                    // Every token immediately completes compressed row r = pos (gate = 0 -> weight = 1)
            let comp_pre =
                be.rmsnorm(&state_kv, self.n(layer, "attn_compressor_norm"), self.eps())?;
            let write_pos: Vec<u32> = tok_seq_pos.iter().map(|&(_, pos)| pos as u32).collect();
            let write_slots: Vec<i32> = tok_seq_pos
                .iter()
                .map(|&(seq, pos)| comp_slot(seq, pos))
                .collect();
            let ik = be.rmsnorm(
                &be.linear(&comp_pre, self.n(layer, "indexer.attn_k"), p)?,
                self.n(layer, "indexer.k_norm"),
                self.eps(),
            )?;
            let ik = self.apply_rope(be, ik, &write_pos, 1, d_idx, layer, false)?;
            let comp = self.apply_rope(be, comp_pre, &write_pos, 1, d_h, layer, false)?;
            let row = be.concat_cols(&comp, &ik)?;
            be.kv_write_rows(comp_prefix, &row, &write_slots)?;
            return Ok(());
        }

        // ratio == 2: fuse `attn_compressor_kv` + `attn_compressor_gate` sharing `cur`
        let kv_gate = be.linears(
            cur,
            &[
                self.n(layer, "attn_compressor_kv"),
                self.n(layer, "attn_compressor_gate"),
            ],
            p,
        )?;
        let state_kv = &kv_gate[0];
        let state_score = &kv_gate[1];
        let pend_prefix = &self.names.layers[layer].comp_pending;

        let Some(pooled_t) = be.dsv41_pool_and_stage_ratio2(
            pend_prefix,
            state_kv,
            state_score,
            tok_seq_pos,
            ctx,
            d_h,
        )?
        else {
            return Ok(());
        };
        let comp_pre = be.rmsnorm(&pooled_t, self.n(layer, "attn_compressor_norm"), self.eps())?;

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
            &be.linear(&comp_pre, self.n(layer, "indexer.attn_k"), p)?,
            self.n(layer, "indexer.k_norm"),
            self.eps(),
        )?;
        let ik = self.apply_rope(be, ik, &write_pos, 1, d_idx, layer, false)?;
        let comp = self.apply_rope(be, comp_pre, &write_pos, 1, d_h, layer, false)?;
        let row = be.concat_cols(&comp, &ik)?;
        be.kv_write_rows(comp_prefix, &row, &write_slots)?;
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
        let comp_prefix = &self.names.layers[kv_src].comp_cache;
        let comp_width = d_h + d_idx;

        let iq = be.linear(qr, self.n(layer, "indexer.attn_q_b"), p)?; // [T, n_idx_h * d_idx]
        let iq = self.apply_rope(be, iq, positions, n_idx_h, d_idx, layer, false)?;
        let iw = be.linear(cur, self.n(layer, "indexer.proj"), p)?; // [T, n_idx_h]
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
            comp_prefix,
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
            be.get_floats(&be.kv_read_rows(comp_prefix, &flat_slots)?)?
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
        cur: TensorHandle,
        positions: &[u32],
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        layer: usize,
        topk_by_src: &mut HashMap<usize, Dsv41Selection>,
        cand_blocks: &mut Option<Dsv41CandBlocks>,
        skip_comp_update: bool,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let n_h = self.cfg.num_attention_heads;
        let d_h = self.d41.head_dim;
        let ratio = self.d41.compress_ratio(layer);

        let qkv_raw = be.linears(
            &cur,
            &[self.n(layer, "attn_q_a"), self.n(layer, "attn_kv")],
            p,
        )?;
        let qr = be.rmsnorm(&qkv_raw[0], self.n(layer, "attn_q_a_norm"), self.eps())?;
        let kv_raw = be.rmsnorm(&qkv_raw[1], self.n(layer, "attn_kv_a_norm"), self.eps())?;
        drop(qkv_raw);
        let kv_raw = self.apply_rope(be, kv_raw, positions, 1, d_h, layer, false)?;

        if ratio > 0 {
            if !skip_comp_update && self.d41.kv_source(layer) == Some(layer) {
                self.update_compressed_kv(be, &cur, tok_seq_pos, ctx, layer, ratio, p)?;
            }
            if self.d41.topk_source(layer) == Some(layer) {
                let kv_src = self.d41.kv_source(layer).ok_or_else(|| {
                    EngineError::Format(format!("layer {layer}: topk_source without kv_source"))
                })?;
                let sel = self.run_indexer(
                    be,
                    &cur,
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
                topk_by_src.retain(|&src, _| {
                    (layer..self.cfg.num_layers).any(|fl| self.d41.topk_source(fl) == Some(src))
                });
                topk_by_src.insert(layer, sel);
            }
        }
        if !((layer + 1)..self.cfg.num_layers).any(|fl| self.d41.topk_source(fl) == Some(fl)) {
            *cand_blocks = None;
        }
        drop(cur);

        let comp_prefix = self
            .d41
            .kv_source(layer)
            .map(|s| self.names.layers[s].comp_cache.as_str());
        let comp_sel = self
            .d41
            .topk_source(layer)
            .and_then(|s| topk_by_src.get(&s));
        let g_cnt = self.d41.output_group_count;
        let d_g = (n_h / g_cnt) * d_h;
        let t = positions.len();
        const ATTN_SUB_CHUNK: usize = 1024;
        if t <= ATTN_SUB_CHUNK {
            let q = be.linear(&qr, self.n(layer, "attn_q_b"), p)?; // [T, n_h * d_h]
            let q = self.apply_rope(be, q, positions, n_h, d_h, layer, false)?;
            let attn = be.dsv41_single_kv_attention_sel(
                &q,
                &kv_raw,
                &self.names.layers[layer].attn_cache,
                self.n(layer, "attn_sinks"),
                self.d41.sliding_window,
                comp_prefix,
                comp_sel,
                ctx,
            )?;
            let attn = self.apply_rope(be, attn, positions, n_h, d_h, layer, true)?;
            let oa = be.dsv41_attn_output_a_prefixed(
                &attn,
                &self.names.layers[layer].attn_output_a,
                g_cnt,
                d_g,
                p,
            )?;
            return be.linear(&oa, self.n(layer, "attn_output_b"), p);
        }

        // Sub-chunk wide `[T, 32768]` Q / Attention / De-RoPE tensors to <= 1024 rows
        // (128 MiB per tensor, matching SWA ring capacity, in-place RoPE/De-RoPE) while writing into pre-allocated `y_a`.
        let mb = ctx.max_blocks_per_seq;
        let mut y_a = be.alloc_2d_uninit(t, self.cfg.hidden_size)?;
        let mut s0 = 0usize;
        while s0 < t {
            let cnt = (t - s0).min(ATTN_SUB_CHUNK);
            let s1 = s0 + cnt;
            let qr_s = be.slice_rows(&qr, s0, cnt)?;
            let kv_s = be.slice_rows(&kv_raw, s0, cnt)?;
            let pos_s = &positions[s0..s1];

            let mut sub_cu = Vec::with_capacity(ctx.seq_lens.len() + 1);
            sub_cu.push(0i32);
            let mut sub_seq_lens = Vec::with_capacity(ctx.seq_lens.len());
            let mut sub_tables = Vec::new();
            let mut sub_seq_ids = Vec::with_capacity(ctx.seq_lens.len());
            let mut sub_max_seq_len = 0usize;
            for seq in 0..ctx.seq_lens.len() {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let ov_s = qs.max(s0);
                let ov_e = qe.min(s1);
                if ov_s >= ov_e {
                    continue;
                }
                let kv_len = ctx.seq_lens[seq] as usize;
                let sub_len = kv_len - (qe - ov_e);
                sub_cu.push(sub_cu.last().copied().unwrap() + (ov_e - ov_s) as i32);
                sub_seq_lens.push(sub_len as i32);
                sub_max_seq_len = sub_max_seq_len.max(sub_len);
                sub_tables.extend_from_slice(&ctx.block_tables[seq * mb..(seq + 1) * mb]);
                sub_seq_ids.push(ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64));
            }
            let sub_ctx = ForwardContext {
                profile: ctx.profile,
                cu_seqlens_q: &sub_cu,
                slot_mapping: &ctx.slot_mapping[s0..s1],
                seq_lens: &sub_seq_lens,
                block_tables: &sub_tables,
                max_blocks_per_seq: mb,
                max_seq_len: sub_max_seq_len,
                block_size: ctx.block_size,
                backend: ctx.backend,
                seq_ids: &sub_seq_ids,
                history: &[],
                logit_rows: None,
                vision_embeds: &[],
                mrope_positions: None,
                seq_mrope: None,
                mrope_sections: ctx.mrope_sections,
            };
            let sub_sel = match comp_sel {
                Some(Dsv41Selection::Device {
                    slots,
                    counts,
                    max_sel,
                }) => Some(Dsv41Selection::Device {
                    slots: be.slice_rows(slots, s0, cnt)?,
                    counts: be.slice_rows(counts, s0, cnt)?,
                    max_sel: *max_sel,
                }),
                Some(Dsv41Selection::Host(lists)) => {
                    Some(Dsv41Selection::Host(lists[s0..s1].to_vec()))
                }
                None => None,
            };

            let q_s = be.linear(&qr_s, self.n(layer, "attn_q_b"), p)?;
            drop(qr_s);
            let q_s = self.apply_rope(be, q_s, pos_s, n_h, d_h, layer, false)?;
            let attn_s = be.dsv41_single_kv_attention_sel(
                &q_s,
                &kv_s,
                &self.names.layers[layer].attn_cache,
                self.n(layer, "attn_sinks"),
                self.d41.sliding_window,
                comp_prefix,
                sub_sel.as_ref(),
                &sub_ctx,
            )?;
            drop(q_s);
            drop(kv_s);
            let attn_s = self.apply_rope(be, attn_s, pos_s, n_h, d_h, layer, true)?;
            let oa_s = be.dsv41_attn_output_a_prefixed(
                &attn_s,
                &self.names.layers[layer].attn_output_a,
                g_cnt,
                d_g,
                p,
            )?;
            drop(attn_s);
            let out_s = be.linear(&oa_s, self.n(layer, "attn_output_b"), p)?;
            drop(oa_s);
            y_a = be.copy_into_rows(y_a, s0, &out_s)?;
            drop(out_s);
            s0 = s1;
        }
        drop(qr);
        drop(kv_raw);
        Ok(y_a)
    }

    /// Sub-chunk `rmsnorm_plain(x) @ hc_fn` to `<= 2048` rows so the wide `[T, H*D]`
    /// normalized scratch tensor stays bounded (`<= 160 MiB`) during large prefills.
    fn hc_fn_subchunked(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        eps: f32,
        weight_name: &str,
        p: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        const HC_SUB_CHUNK: usize = 2048;
        let (t, _) = x.try_dims2("hc_fn_subchunked")?;
        if t <= HC_SUB_CHUNK {
            let flat_norm = be.rmsnorm_plain(x, eps)?;
            return be.linear(&flat_norm, weight_name, p);
        }
        let mut out: Option<TensorHandle> = None;
        let mut s0 = 0usize;
        while s0 < t {
            let cnt = (t - s0).min(HC_SUB_CHUNK);
            let xs = be.slice_rows(x, s0, cnt)?;
            let flat_norm = be.rmsnorm_plain(&xs, eps)?;
            drop(xs);
            let out_s = be.linear(&flat_norm, weight_name, p)?;
            drop(flat_norm);
            let buf = match out {
                Some(b) => b,
                None => {
                    let (_, out_cols) = out_s.try_dims2("hc_fn out_s")?;
                    be.alloc_2d_uninit(t, out_cols)?
                }
            };
            out = Some(be.copy_into_rows(buf, s0, &out_s)?);
            drop(out_s);
            s0 += cnt;
        }
        match out {
            Some(b) => Ok(b),
            None => be.alloc_2d_uninit(0, 0),
        }
    }

    /// DeepSeek-V4.1 MoE + shared expert FFN sublayer returning `(moe, Option<shared>)`
    /// so the caller fuses `(moe + shared)` directly into `dsv41_hc_post_add` (`DS-2`).
    #[allow(clippy::needless_range_loop)]
    fn ffn_moe(
        &self,
        be: &dyn ComputeBackend,
        cur: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        let k = self.cfg.num_experts_per_tok;
        let logits_t = be.linear(cur, self.n(layer, "ffn_gate_inp"), p)?;
        let normalize = self.cfg.normalize_expert_weights && k > 1;
        let scale = self.d41.expert_weights_scale;
        let bias_name = self.n(layer, "exp_probs_b");
        let (ids, weights) = be.dsv41_route_topk_with_x(
            &logits_t,
            Some(cur),
            Some(bias_name),
            layer,
            k,
            normalize,
            scale,
        )?;

        if let Ok(mut usage) = self.last_usage.lock() {
            if layer < usage.len() {
                usage[layer] = ids.clone();
            }
        }

        let clamp_exp = self.d41.swiglu_clamp_exp_at(layer);
        if self.d41.expert_shared_count > 0 {
            let clamp_sh = self.d41.swiglu_clamp_shexp_at(layer);
            be.moe_blob_with_shared(
                cur,
                &self.names.layers[layer].experts,
                &ids,
                &weights,
                clamp_exp,
                self.n(layer, "ffn_gate_shexp"),
                self.n(layer, "ffn_up_shexp"),
                self.n(layer, "ffn_down_shexp"),
                clamp_sh,
                p,
            )
        } else {
            let moe = be.moe_blob(
                cur,
                &self.names.layers[layer].experts,
                &ids,
                &weights,
                clamp_exp,
                p,
            )?;
            Ok((moe, None))
        }
    }
    /// Compute `(yl, cut)` for the exact causal SWA receptive-field cone (`DS-11`).
    fn compute_causal_cone_cut(
        &self,
        be: &dyn ComputeBackend,
        ctx: &ForwardContext,
        t: usize,
        rows: &[u32],
        inject_rows: &[u32],
    ) -> Option<(usize, usize)> {
        if !(be.has_swa_ring() || std::env::var_os("LK_FORCE_PROMPT_SKIP").is_some())
            || ctx.seq_lens.len() != 1
            || ctx.cu_seqlens_q.len() != 2
            || ctx.cu_seqlens_q[0] != 0
            || ctx.cu_seqlens_q[1] as usize != t
        {
            return None;
        }
        let yl = self.causal_cone_skip_layer()?;
        let w = self.d41.sliding_window;
        let bs = self.cfg_block_size(ctx);
        let mut tail_anchor = t.saturating_sub(w + bs);
        if !rows.is_empty() {
            tail_anchor = tail_anchor.min(rows.iter().copied().min().unwrap() as usize);
        }
        if !inject_rows.is_empty() {
            tail_anchor = tail_anchor.min(inject_rows.iter().copied().min().unwrap() as usize);
        }
        let cone_span = (self.cfg.num_layers - yl) * w.saturating_sub(1);
        let cut = tail_anchor.saturating_sub(cone_span);
        (cut > 0 && cut < t).then_some((yl, cut))
    }

    /// Collapse residual streams with lagged `pre_prev` (or layer-0 unit weight) + `attn_norm`.
    fn collapse_attn_input(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        pre_prev: Option<&TensorHandle>,
        layer0_attn_cur: &mut Option<TensorHandle>,
        layer: usize,
        active_t: usize,
    ) -> Result<TensorHandle> {
        let hc = self.d41.hc_count;
        let eps = self.eps();
        match pre_prev {
            Some(pp) => be.dsv41_hc_collapse_rmsnorm(x, pp, self.n(layer, "attn_norm"), hc, eps),
            None => match layer0_attn_cur.take() {
                Some(c0) => Ok(c0),
                None => {
                    let mut unit = vec![0.0f32; active_t * hc];
                    for r in 0..active_t {
                        unit[r * hc] = 1.0;
                    }
                    let unit_pre = be.host_tensor(active_t, hc, unit)?;
                    be.dsv41_hc_collapse_rmsnorm(x, &unit_pre, self.n(layer, "attn_norm"), hc, eps)
                }
            },
        }
    }

    /// Compute attention-sublayer mHC `(pre, post, comb)` coefficients.
    fn compute_attn_hc_mixes(
        &self,
        be: &dyn ComputeBackend,
        x: &TensorHandle,
        layer: usize,
        p: KernelDispatchProfile,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let attn_mixes_raw =
            self.hc_fn_subchunked(be, x, self.eps(), self.n(layer, "hc_attn_fn"), p)?;
        let out = be.dsv41_hc_mixes(
            &attn_mixes_raw,
            self.n(layer, "hc_attn_scale"),
            self.n(layer, "hc_attn_base"),
            self.d41.hc_count,
            self.d41.hc_eps,
            self.d41.hc_sinkhorn_iters,
        )?;
        Ok(out)
    }

    /// Launch lookahead Engram prefetch overlapping direct `pread`/gather across layers.
    fn start_engram_prefetch(
        &self,
        be: &dyn ComputeBackend,
        input_ids: &[u32],
        ctx: &ForwardContext,
    ) -> (HashMap<usize, usize>, Option<u64>) {
        let mut engram_batch_base: HashMap<usize, usize> = HashMap::new();
        let Some(eng) = self.d41.engram.as_ref() else {
            return (engram_batch_base, None);
        };
        const ENGRAM_SUB_CHUNK: usize = 4096;
        let t = input_ids.len();
        let cols = eng.num_heads();
        let mut batches: Vec<Vec<u32>> = Vec::new();
        for l in 0..self.cfg.num_layers {
            if let Some(module) = self.d41.engram_module(l) {
                engram_batch_base.insert(l, batches.len());
                let all_rows = self.build_engram_rows(input_ids, ctx, module);
                if t <= ENGRAM_SUB_CHUNK {
                    batches.push(all_rows);
                } else {
                    let mut s0 = 0usize;
                    while s0 < t {
                        let cnt = (t - s0).min(ENGRAM_SUB_CHUNK);
                        batches.push(all_rows[s0 * cols..(s0 + cnt) * cols].to_vec());
                        s0 += cnt;
                    }
                }
            }
        }
        let tok = if batches.is_empty() {
            None
        } else {
            be.prefetch_e4m3_embeddings(&self.names.per_layer_token_embd, &batches)
        };
        (engram_batch_base, tok)
    }

    /// Tap stream-mean target features for the embedded DSpark drafter when `layer`
    /// is one of `ds.target_layers`, injecting into the DSpark ring once all are captured.
    #[allow(clippy::too_many_arguments)]
    fn tap_dspark_target_layer(
        &self,
        be: &dyn ComputeBackend,
        ds: &engine_core::DsparkConfig,
        x: &TensorHandle,
        layer: usize,
        active_t: usize,
        inject_rows: &[u32],
        inject_seq_ids: &[u64],
        inject_pos: &[u32],
        dspark_feats: &mut [Option<TensorHandle>],
        dspark_captured: &mut usize,
        p: KernelDispatchProfile,
    ) -> Result<()> {
        if inject_rows.is_empty() {
            return Ok(());
        }
        let Some(slot_idx) = ds.target_layers.iter().position(|&tl| tl == layer) else {
            return Ok(());
        };
        let x_sub = if inject_rows.len() == active_t
            && inject_rows
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == i)
        {
            x.clone()
        } else {
            be.gather_rows(x, inject_rows)?
        };
        let f_mean = be.group_mean(&x_sub, self.d41.hc_count)?;
        if dspark_feats[slot_idx].is_none() {
            *dspark_captured += 1;
        }
        dspark_feats[slot_idx] = Some(f_mean);
        if *dspark_captured == ds.target_layers.len() {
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
                inject_seq_ids,
                inject_pos,
                p,
            )?;
        }
        Ok(())
    }

    /// Shared forward pass supporting `ctx.logit_rows` / `export_rows`,
    /// optional screened greedy-only output head (`DS-7`), and
    /// bit-exact final-layer early gather / skip for intermediate prefill chunks.
    /// Returns `(logits, post_norm_hidden, greedy_argmax_keys)`.
    fn forward_inner(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        export_rows: Option<&[u32]>,
        greedy_only: bool,
    ) -> Result<(TensorHandle, TensorHandle, Option<TensorHandle>)> {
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

        // Clean-room causal SWA receptive-field cone (`DS-11`, cf. Basalt
        // `src/models/deepseek41/prefill.cpp` & `prefill_plan.hpp` `far_below`):
        // after final KV-source layer `yl` updates `blk.{yl}.comp` for all `t` tokens,
        // layers `yl..L` only need the trailing `cone_span + tail_anchor` tokens to
        // produce bit-exact SWA tails, DSpark features, and logits.
        let cone_cut = self.compute_causal_cone_cut(be, ctx, t, rows, &inject_rows);
        let mut active_off = 0usize;
        let mut active_t = t;
        let mut active_rows: Vec<u32> = rows.to_vec();
        let mut active_all_rows = all_rows;
        let tail_cut = cone_cut.map_or(0, |(_, c)| c);
        let tail_cu = [0i32, (t - tail_cut) as i32];
        let tail_ctx = ForwardContext {
            profile: ctx.profile,
            cu_seqlens_q: &tail_cu,
            slot_mapping: &ctx.slot_mapping[tail_cut..t],
            seq_lens: ctx.seq_lens,
            block_tables: ctx.block_tables,
            max_blocks_per_seq: ctx.max_blocks_per_seq,
            max_seq_len: ctx.max_seq_len,
            block_size: ctx.block_size,
            backend: ctx.backend,
            seq_ids: ctx.seq_ids,
            history: ctx.history,
            logit_rows: None,
            vision_embeds: ctx.vision_embeds,
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: ctx.mrope_sections,
        };

        let emb = be.embedding(input_ids, &self.names.token_embd)?;
        let mut layer0_attn_cur = if self.cfg.num_layers > 0 && self.d41.engram_module(0).is_none()
        {
            Some(be.rmsnorm(&emb, self.n(0, "attn_norm"), eps)?)
        } else {
            None
        };
        let mut x = be.repeat_groups(&emb, hc)?; // [T, H * D]
        drop(emb);
        let mut pre_prev: Option<TensorHandle> = None;
        let mut topk_by_src: HashMap<usize, Dsv41Selection> = HashMap::new();
        let mut cand_blocks: Option<Dsv41CandBlocks> = None;
        let mut gathered_early = false;

        // Lookahead Engram prefetch overlapping direct `pread`/gather across layers `[0..1, 1..14]`.
        struct EngramPrefetchGuard<'a> {
            be: &'a dyn ComputeBackend,
            tok: Option<u64>,
        }
        impl Drop for EngramPrefetchGuard<'_> {
            fn drop(&mut self) {
                if let Some(tok) = self.tok {
                    self.be.cancel_prefetched_e4m3(tok);
                }
            }
        }
        let (engram_batch_base, engram_prefetch_tok) =
            self.start_engram_prefetch(be, input_ids, ctx);
        let _engram_prefetch_guard = EngramPrefetchGuard {
            be,
            tok: engram_prefetch_tok,
        };

        static PROF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF_ON.get_or_init(|| {
            std::env::var_os("LK_DSV41_PROFILE").is_some_and(|v| !v.is_empty() && v != "0")
        });
        let step_t0 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut prof_engram_us = 0u64;
        let mut prof_attn_us = 0u64;
        let mut prof_moe_launch_us = 0u64;
        let mut prof_hc_post_us = 0u64;

        for l in 0..self.cfg.num_layers {
            // (a) Engram
            let tp = step_t0.map(|_| std::time::Instant::now());
            if let Some(module) = self.d41.engram_module(l) {
                let batch_base = engram_batch_base.get(&l).copied().unwrap_or(0);
                x = self.engram(
                    be,
                    x,
                    input_ids,
                    ctx,
                    l,
                    module,
                    engram_prefetch_tok,
                    batch_base,
                    p,
                )?;
            }
            if let Some(t0) = tp {
                prof_engram_us += t0.elapsed().as_micros() as u64;
            }

            // (a') DSpark target feature tap: stream-mean AFTER Engram and BEFORE
            // Attention mHC (and BEFORE final-layer post-attention early skip/gather).
            if let Some(ds) = dspark_cfg {
                self.tap_dspark_target_layer(
                    be,
                    ds,
                    &x,
                    l,
                    active_t,
                    &inject_rows,
                    &inject_seq_ids,
                    &inject_pos,
                    &mut dspark_feats,
                    &mut dspark_captured,
                    p,
                )?;
            }

            // (b) Single-Pass mHC (Attention)
            let tp_attn = step_t0.map(|_| std::time::Instant::now());
            let (residual, mut attn_pre, attn_post, attn_comb, cur, skip_comp_update) =
                if cone_cut == Some((l, tail_cut)) {
                    // Populate `blk.{yl}.comp` across all `t` tokens before truncating to `[cut..t)`.
                    let pp_owned = pre_prev.take();
                    let cur_full = self.collapse_attn_input(
                        be,
                        &x,
                        pp_owned.as_ref(),
                        &mut layer0_attn_cur,
                        l,
                        active_t,
                    )?;
                    self.update_compressed_kv(
                        be,
                        &cur_full,
                        &tok_seq_pos,
                        ctx,
                        l,
                        self.d41.compress_ratio(l),
                        p,
                    )?;
                    let tf = t - tail_cut;
                    let pre_cur = be.slice_rows(&cur_full, tail_cut, tf)?;
                    drop(cur_full);
                    x = be.slice_rows(&x, tail_cut, tf)?;
                    topk_by_src.clear();
                    cand_blocks = None;
                    active_off = tail_cut;
                    active_t = tf;
                    for r in &mut active_rows {
                        *r -= tail_cut as u32;
                    }
                    for ir in &mut inject_rows {
                        *ir -= tail_cut as u32;
                    }
                    active_all_rows = active_rows.len() == active_t
                        && active_rows
                            .iter()
                            .enumerate()
                            .all(|(i, &r)| r as usize == i);
                    let residual = x.clone();
                    let (apre, apost, acomb) = self.compute_attn_hc_mixes(be, &x, l, p)?;
                    (residual, apre, apost, acomb, pre_cur, true)
                } else {
                    let residual = x.clone();
                    let (apre, apost, acomb) = self.compute_attn_hc_mixes(be, &x, l, p)?;
                    let cur = self.collapse_attn_input(
                        be,
                        &x,
                        pre_prev.as_ref(),
                        &mut layer0_attn_cur,
                        l,
                        active_t,
                    )?;
                    (residual, apre, apost, acomb, cur, false)
                };

            // (c) Attention
            let y_a = self.attention(
                be,
                cur,
                &positions[active_off..t],
                &tok_seq_pos[active_off..t],
                if active_off > 0 { &tail_ctx } else { ctx },
                l,
                &mut topk_by_src,
                &mut cand_blocks,
                skip_comp_update,
                p,
            )?;
            if let Some(t0) = tp_attn {
                prof_attn_us += t0.elapsed().as_micros() as u64;
            }

            // Bit-exact final-layer early skip / gather: after layer `L - 1`'s attention has
            // populated KV / compressed KV caches for all tokens, FFN + head are strictly
            // token-independent.
            if l + 1 == self.cfg.num_layers && active_rows.is_empty() {
                return Ok((
                    TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                    TensorHandle::matrix(0, d, Arc::new(Vec::<f32>::new())),
                    None,
                ));
            }
            drop(x);
            x = be.dsv41_hc_post_owned(&y_a, residual, &attn_post, &attn_comb, hc)?;
            drop(y_a);
            drop(attn_post);
            drop(attn_comb);
            if l + 1 == self.cfg.num_layers && !active_all_rows {
                x = be.gather_rows(&x, &active_rows)?;
                attn_pre = be.gather_rows(&attn_pre, &active_rows)?;
                gathered_early = true;
            }

            // (d) Single-Pass mHC (FFN / MoE) — launch collapse + routing + MoE BEFORE
            //     `hc_ffn_fn` + Sinkhorn so GPU0 overlaps them with CPU/Peer MoE execution!
            let tp_moe = step_t0.map(|_| std::time::Instant::now());
            let residual = x.clone();
            let cur =
                be.dsv41_hc_collapse_rmsnorm(&x, &attn_pre, self.n(l, "ffn_norm"), hc, eps)?;
            drop(attn_pre);
            drop(x);
            let (moe, sh_opt) = self.ffn_moe(be, &cur, l, p)?;
            drop(cur);
            if let Some(t0) = tp_moe {
                prof_moe_launch_us += t0.elapsed().as_micros() as u64;
            }
            let tp_post = step_t0.map(|_| std::time::Instant::now());
            let ffn_mixes_raw =
                self.hc_fn_subchunked(be, &residual, eps, self.n(l, "hc_ffn_fn"), p)?;
            let (ffn_pre, ffn_post, ffn_comb) = be.dsv41_hc_mixes(
                &ffn_mixes_raw,
                self.n(l, "hc_ffn_scale"),
                self.n(l, "hc_ffn_base"),
                hc,
                self.d41.hc_eps,
                self.d41.hc_sinkhorn_iters,
            )?;
            drop(ffn_mixes_raw);
            pre_prev = Some(ffn_pre);
            x = match sh_opt {
                Some(ref sh) => {
                    be.dsv41_hc_post_add_owned(&moe, sh, residual, &ffn_post, &ffn_comb, hc)?
                }
                None => be.dsv41_hc_post_owned(&moe, residual, &ffn_post, &ffn_comb, hc)?,
            };
            drop(sh_opt);
            drop(moe);
            drop(ffn_post);
            drop(ffn_comb);
            if let Some(t0) = tp_post {
                prof_hc_post_us += t0.elapsed().as_micros() as u64;
            }
        }

        if active_rows.is_empty() {
            return Ok((
                TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                TensorHandle::matrix(0, d, Arc::new(Vec::<f32>::new())),
                None,
            ));
        }

        // Final output head: collapse with last FFN's `pre_prev` (no output_hc_fn in V4.1)
        let (x_last, pre_last) = if gathered_early || active_all_rows {
            let pre_l = match pre_prev {
                Some(ref pp) => pp.clone(),
                None => be.host_tensor(
                    active_rows.len(),
                    hc,
                    vec![1.0 / hc as f32; active_rows.len() * hc],
                )?,
            };
            (x, pre_l)
        } else {
            let xl = be.gather_rows(&x, &active_rows)?;
            let pl = match pre_prev {
                Some(ref pp) => be.gather_rows(pp, &active_rows)?,
                None => be.host_tensor(
                    active_rows.len(),
                    hc,
                    vec![1.0 / hc as f32; active_rows.len() * hc],
                )?,
            };
            (xl, pl)
        };
        let tp_head = step_t0.map(|_| std::time::Instant::now());
        let hidden =
            be.dsv41_hc_collapse_rmsnorm(&x_last, &pre_last, &self.names.output_norm, hc, eps)?;
        if greedy_only {
            if let Some(keys) = be.argmax_linear_device(&hidden, &self.names.output, p)? {
                if let (Some(t0), Some(th)) = (step_t0, tp_head) {
                    be.synchronize();
                    let head_us = th.elapsed().as_micros() as u64;
                    let tot_us = t0.elapsed().as_micros() as u64;
                    eprintln!(
                        "[dsv41 prof t={t}] tot={tot_us}us engram={prof_engram_us}us attn={prof_attn_us}us moe_launch={prof_moe_launch_us}us hc_post_wait={prof_hc_post_us}us head={head_us}us"
                    );
                }
                return Ok((
                    TensorHandle::matrix(0, self.cfg.vocab_size, Arc::new(Vec::<f32>::new())),
                    hidden,
                    Some(keys),
                ));
            }
        }
        let logits = be.linear(&hidden, &self.names.output, p)?;
        if let (Some(t0), Some(th)) = (step_t0, tp_head) {
            be.synchronize();
            let head_us = th.elapsed().as_micros() as u64;
            let tot_us = t0.elapsed().as_micros() as u64;
            eprintln!(
                "[dsv41 prof t={t}] tot={tot_us}us engram={prof_engram_us}us attn={prof_attn_us}us moe_launch={prof_moe_launch_us}us hc_post_wait={prof_hc_post_us}us head={head_us}us"
            );
        }
        Ok((logits, hidden, None))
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
        Ok(self
            .forward_inner(input_ids, positions, ctx, None, false)?
            .0)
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
        let mask_emb = backend.cached_token_embedding(ds.mask_token_id, &self.names.token_embd)?;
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
        sampling: Option<&[engine_core::SamplingParams]>,
        step_seeds: Option<&[u64]>,
    ) -> Result<DraftProposal> {
        let Some(ds) = self.d41.dspark.as_ref() else {
            return Err(EngineError::UnsupportedArchitecture(
                "deepseek41: no DSpark drafter configured".into(),
            ));
        };
        let mask_emb = backend.cached_token_embedding(ds.mask_token_id, &self.names.token_embd)?;
        crate::dspark::propose_dspark_stochastic(
            backend,
            ds,
            seq_ids,
            seeds,
            positions,
            &mask_emb,
            max_k,
            conf_threshold,
            early_stop,
            sampling,
            step_seeds,
        )
    }

    fn forward_export(
        &self,
        input_ids: &[u32],
        positions: &[u32],
        ctx: &ForwardContext,
        logit_rows: &[u32],
    ) -> Result<VerifyForwardOutput> {
        let (logits, hidden, _) =
            self.forward_inner(input_ids, positions, ctx, Some(logit_rows), false)?;
        Ok(VerifyForwardOutput {
            logits,
            hidden,
            target_selections: Vec::new(),
            target_selections_device: Vec::new(),
            mtp_all_hidden: None,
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
        let (logits, hidden, greedy_argmax_keys) =
            self.forward_inner(input_ids, positions, ctx, Some(logit_rows), true)?;
        Ok(VerifyForwardOutput {
            logits,
            hidden,
            target_selections: Vec::new(),
            target_selections_device: Vec::new(),
            mtp_all_hidden: None,
            greedy_argmax_keys,
        })
    }

    fn get_input_embeddings(
        &self,
        input_ids: &[u32],
        backend: &dyn ComputeBackend,
    ) -> Result<TensorHandle> {
        backend.embedding(input_ids, &self.names.token_embd)
    }

    fn kv_cache_layer_prefix(&self, layer: usize) -> String {
        self.names
            .layers
            .get(layer)
            .map(|l| l.attn_cache.clone())
            .unwrap_or_else(|| join_prefix(&self.names.prefix, &format!("blk.{layer}.attn")))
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
                    &self.names.layers[layer].comp_cache,
                    num_blocks,
                    comp_bs,
                    self.d41.head_dim,
                    self.d41.indexer_key_length,
                )?;
                if ratio == 2 {
                    backend.allocate_dsv41_pending_cache(
                        &self.names.layers[layer].comp_pending,
                        num_blocks,
                        block_size,
                        self.d41.head_dim,
                    )?;
                }
            }
        }
        if let Some(ds) = &self.d41.dspark {
            if backend.has_weight(&self.names.dspark_fc) {
                for kv_prefix in &self.names.dspark_attn {
                    backend.allocate_dspark_kv_cache(
                        kv_prefix,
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
        if let Some(ln) = self.names.layers.get(layer) {
            format!("{}.{expert}", ln.experts)
        } else {
            join_prefix(&self.names.prefix, &format!("blk.{layer}.experts.{expert}"))
        }
    }

    fn last_expert_usage(&self, layer: usize) -> Vec<u32> {
        self.last_usage
            .lock()
            .map(|u| u.get(layer).cloned().unwrap_or_default())
            .unwrap_or_default()
    }
}
