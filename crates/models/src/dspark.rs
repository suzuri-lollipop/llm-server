//! Clean-room DeepSeek-V4.1-Flash DSpark (`dflash`) 3-stage block speculative
//! drafter forward pass (see `docs/ir/05-deepseek41.md` §5).
//!
//! - Target feature tap (`inject_dspark_target_features`): after Engram and
//!   before Attention mHC on `target_layers` (`[37, 38, 39]`), takes the
//!   stream-mean `[N_inj, D]` for only the trailing `<= sliding_window` tokens
//!   of each sequence, projects through `dspark.fc` + `dspark.enc.output_norm`,
//!   and populates each stage's RoPE'd KV ring `dspark.blk.{s}.attn`.
//! - Block drafting (`propose_dspark`): runs `[anchor, MASK, ..., MASK]` through
//!   all 3 stages with non-causal block attention over `[valid ring | W block]`,
//!   computes `base_logits = output(RMSNorm(h_pre))` **once** for the entire
//!   block, and chains `markov_w1` + `conf_proj` + `markov_w2` + `argmax`.

use engine_core::{
    ComputeBackend, DraftEarlyStop, DraftProposal, DraftSparseDist, DsparkConfig,
    KernelDispatchProfile, Result, SamplingParams, TensorHandle, MAX_DRAFT_SUPP,
};

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Sample one draft token and build a compact sorted [`DraftSparseDist`] (`<= MAX_DRAFT_SUPP`)
/// matching the exact engine sampling order (`top_k -> temperature -> top_p -> multinomial`,
/// ties broken by ascending token ID).
fn sample_dspark_sparse_q(
    logits: &[f32],
    params: &SamplingParams,
    seed: u64,
) -> (u32, DraftSparseDist) {
    if logits.is_empty() {
        return (0, DraftSparseDist::deterministic(0));
    }
    if params.is_greedy() || params.top_k == 1 || logits.len() == 1 {
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        return (
            best_id as u32,
            DraftSparseDist::deterministic(best_id as u32),
        );
    }
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if cands.is_empty() {
        return (0, DraftSparseDist::deterministic(0));
    }
    let k_lim = if params.top_k > 0 {
        params.top_k.min(cands.len())
    } else {
        cands.len()
    };
    let take_n = k_lim.min(MAX_DRAFT_SUPP.max(k_lim));
    if take_n < cands.len() {
        cands.select_nth_unstable_by(take_n - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        cands.truncate(take_n);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let max_s = cands[0].1;
    let inv_t = 1.0f64 / (params.temperature as f64).max(1e-6);
    let mut weights: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut tot = 0.0f64;
    for &(id, sc) in &cands {
        let dz = (max_s as f64 - sc as f64) * inv_t;
        let w = if dz < 80.0 { (-dz).exp() } else { 0.0 };
        weights.push((id, w));
        tot += w;
    }
    if tot <= 0.0 {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    let mut keep = weights.len();
    if params.top_p < 1.0 {
        let mut cum = 0.0f64;
        for (i, &(_, w)) in weights.iter().enumerate() {
            cum += w;
            if cum / tot > params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    keep = keep.min(MAX_DRAFT_SUPP);
    let kept_sum: f64 = weights[..keep].iter().map(|&(_, w)| w).sum();
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(keep);
    let mut p_sum = 0.0f64;
    for &(id, w) in &weights[..keep] {
        let pi = (w / kept_sum) as f32;
        if pi > 0.0 {
            pairs.push((id, pi));
            p_sum += pi as f64;
        }
    }
    if pairs.is_empty() {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    if (p_sum - 1.0).abs() > 1e-6 {
        let mut ns = 0.0f64;
        for (_, p) in &mut pairs {
            *p = (*p as f64 / p_sum) as f32;
            ns += *p as f64;
        }
        p_sum = ns;
    }
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / 9007199254740992.0);
    let target = u * p_sum;
    let mut acc = 0.0f64;
    let (mut chosen, mut chosen_prob) = *pairs.last().unwrap();
    for &(id, p) in &pairs {
        acc += p as f64;
        if acc >= target {
            chosen = id;
            chosen_prob = p;
            break;
        }
    }
    pairs.sort_unstable_by_key(|&(id, _)| id);
    let ids = pairs.iter().map(|&(id, _)| id).collect();
    let probs = pairs.iter().map(|&(_, p)| p).collect();
    (
        chosen,
        DraftSparseDist {
            ids,
            probs,
            drafted_prob: chosen_prob,
        },
    )
}

#[inline]
fn apply_dspark_rope(
    be: &dyn ComputeBackend,
    dcfg: &DsparkConfig,
    x: &TensorHandle,
    positions: &[u32],
    heads: usize,
    inverse: bool,
) -> Result<TensorHandle> {
    be.rope_tail_yarn(
        x,
        positions,
        heads,
        dcfg.head_dim,
        dcfg.rope_dim,
        dcfg.rope_theta,
        1.0,
        0.0,
        0.0,
        0.0,
        0,
        inverse,
    )
}

/// Project concatenated target layer stream-means `[N_inj, len(target_layers) * D]`
/// into every DSpark stage's sliding-window KV ring (`dspark.blk.{s}.attn`).
pub fn inject_dspark_target_features(
    be: &dyn ComputeBackend,
    dcfg: &DsparkConfig,
    feat_cat: &TensorHandle,
    seq_ids: &[u64],
    positions: &[u32],
    p: KernelDispatchProfile,
) -> Result<()> {
    if seq_ids.is_empty() {
        return Ok(());
    }
    let eps = dcfg.rms_norm_eps;
    let enc = be.rmsnorm(
        &be.linear(feat_cat, "dspark.fc", p)?,
        "dspark.enc.output_norm",
        eps,
    )?;
    for s in 0..dcfg.num_stages {
        let kv_raw = be.rmsnorm(
            &be.linear(&enc, &format!("dspark.blk.{s}.attn_kv"), p)?,
            &format!("dspark.blk.{s}.attn_kv_a_norm"),
            eps,
        )?;
        let kv_roped = apply_dspark_rope(be, dcfg, &kv_raw, positions, 1, false)?;
        be.dspark_write_kv(
            &format!("dspark.blk.{s}.attn"),
            &kv_roped,
            seq_ids,
            positions,
        )?;
    }
    Ok(())
}

/// Run one 3-stage DSpark block draft pass for a batch of `B = seeds.len()`
/// decoding sequences (greedy).
#[allow(clippy::too_many_arguments)]
pub fn propose_dspark(
    be: &dyn ComputeBackend,
    dcfg: &DsparkConfig,
    seq_ids: &[u64],
    seeds: &[u32],
    positions: &[u32],
    mask_emb: &TensorHandle,
    max_k: usize,
    conf_threshold: f32,
    early_stop: Option<DraftEarlyStop<'_>>,
) -> Result<DraftProposal> {
    propose_dspark_stochastic(
        be,
        dcfg,
        seq_ids,
        seeds,
        positions,
        mask_emb,
        max_k,
        conf_threshold,
        early_stop,
        None,
        None,
    )
}

/// Run one 3-stage DSpark block draft pass supporting both 1-sync GPU-chained
/// greedy drafting (`dspark_chain_head`, `DS-7`) and lossless stochastic
/// Leviathan-Chen drafting (`DraftSparseDist` top-K/top-P sparse distributions).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn propose_dspark_stochastic(
    be: &dyn ComputeBackend,
    dcfg: &DsparkConfig,
    seq_ids: &[u64],
    seeds: &[u32],
    positions: &[u32],
    mask_emb: &TensorHandle,
    max_k: usize,
    conf_threshold: f32,
    early_stop: Option<DraftEarlyStop<'_>>,
    sampling: Option<&[SamplingParams]>,
    step_seeds: Option<&[u64]>,
) -> Result<DraftProposal> {
    let bsz = seeds.len();
    let i_beg = usize::from(!dcfg.sample_from_anchor);
    let w = (i_beg + max_k).min(dcfg.block_size);
    if bsz == 0 || max_k == 0 || w <= i_beg {
        return Ok(DraftProposal {
            tokens: vec![Vec::new(); bsz],
            confidences: vec![Vec::new(); bsz],
            distributions: Vec::new(),
        });
    }

    let p = KernelDispatchProfile::LowLatencySingle;
    let hc = dcfg.hc_count;
    let d = dcfg.hidden_size;
    let eps = dcfg.rms_norm_eps;
    let n_h = dcfg.num_heads;
    let d_h = dcfg.head_dim;
    let g_cnt = dcfg.output_group_count;
    let d_g = (n_h / g_cnt) * d_h;

    let seed_emb = be.embedding(seeds, "token_embd")?;
    let emb = be.dfly_build_block(&seed_emb, mask_emb, w)?; // [B*W, D]

    let mut pos_bw = Vec::with_capacity(bsz * w);
    for &p0 in positions {
        for r in 0..w {
            pos_bw.push(p0 + r as u32);
        }
    }

    let mut x = be.repeat_groups(&emb, hc)?; // [B*W, H*D]
    let mut pre_prev: Option<TensorHandle> = None;

    for s in 0..dcfg.num_stages {
        // (a) Single-Pass mHC (Attention)
        let residual = x.clone();
        let flat_norm = be.rmsnorm_plain(&x, eps)?;
        let attn_mixes_raw = be.linear(&flat_norm, &format!("dspark.blk.{s}.hc_attn_fn"), p)?;
        let (attn_pre, attn_post, attn_comb) = be.dsv41_hc_mixes(
            &attn_mixes_raw,
            &format!("dspark.blk.{s}.hc_attn_scale"),
            &format!("dspark.blk.{s}.hc_attn_base"),
            hc,
            dcfg.hc_eps,
            dcfg.hc_sinkhorn_iters,
        )?;
        let cur = match pre_prev {
            Some(ref pp) => {
                be.dsv41_hc_collapse_rmsnorm(&x, pp, &format!("dspark.blk.{s}.attn_norm"), hc, eps)?
            }
            None => {
                let s0 = be.split_cols(&x, d)?.0; // stage 0: stream 0
                be.rmsnorm(&s0, &format!("dspark.blk.{s}.attn_norm"), eps)?
            }
        };

        // (b) Non-Causal Block Single-KV MQA + De-RoPE + Grouped Output Projection
        let n_qa = format!("dspark.blk.{s}.attn_q_a");
        let n_kv = format!("dspark.blk.{s}.attn_kv");
        let qkv_raw = be.linears(&cur, &[&n_qa, &n_kv], p)?;
        let qr = be.rmsnorm(&qkv_raw[0], &format!("dspark.blk.{s}.attn_q_a_norm"), eps)?;
        let q = be.linear(&qr, &format!("dspark.blk.{s}.attn_q_b"), p)?;
        let q = apply_dspark_rope(be, dcfg, &q, &pos_bw, n_h, false)?;

        let k_blk = be.rmsnorm(&qkv_raw[1], &format!("dspark.blk.{s}.attn_kv_a_norm"), eps)?;
        let k_blk = apply_dspark_rope(be, dcfg, &k_blk, &pos_bw, 1, false)?;

        let attn = be.dspark_block_attention(
            &format!("dspark.blk.{s}.attn"),
            &q,
            &k_blk,
            &format!("dspark.blk.{s}.attn_sinks"),
            seq_ids,
            positions,
            w,
            n_h,
            d_h,
        )?;
        let attn = apply_dspark_rope(be, dcfg, &attn, &pos_bw, n_h, true)?;
        let oa = be.dsv41_attn_output_a_prefixed(
            &attn,
            &format!("dspark.blk.{s}.attn_output_a"),
            g_cnt,
            d_g,
            p,
        )?;
        let y_a = be.linear(&oa, &format!("dspark.blk.{s}.attn_output_b"), p)?;
        drop(x);
        x = be.dsv41_hc_post_owned(&y_a, residual, &attn_post, &attn_comb, hc)?;

        // (c) Single-Pass mHC (FFN / MoE)
        let residual = x.clone();
        let flat_norm = be.rmsnorm_plain(&x, eps)?;
        let ffn_mixes_raw = be.linear(&flat_norm, &format!("dspark.blk.{s}.hc_ffn_fn"), p)?;
        let (ffn_pre, ffn_post, ffn_comb) = be.dsv41_hc_mixes(
            &ffn_mixes_raw,
            &format!("dspark.blk.{s}.hc_ffn_scale"),
            &format!("dspark.blk.{s}.hc_ffn_base"),
            hc,
            dcfg.hc_eps,
            dcfg.hc_sinkhorn_iters,
        )?;
        pre_prev = Some(ffn_pre);

        let cur = be.dsv41_hc_collapse_rmsnorm(
            &x,
            &attn_pre,
            &format!("dspark.blk.{s}.ffn_norm"),
            hc,
            eps,
        )?;

        // Pass `layer = usize::MAX` to `dsv41_route_topk` so target `route_prior` is never applied.
        let router_logits = be.linear(&cur, &format!("dspark.blk.{s}.ffn_gate_inp"), p)?;
        let k_exp = dcfg.experts_per_tok;
        let normalize = dcfg.normalize_expert_weights && k_exp > 1;
        let bias_name = format!("dspark.blk.{s}.exp_probs_b");
        let (exp_ids, exp_wts) = be.dsv41_route_topk(
            &router_logits,
            Some(&bias_name),
            usize::MAX,
            k_exp,
            normalize,
            dcfg.expert_weights_scale,
        )?;
        let moe = be.moe_blob(
            &cur,
            &format!("dspark.blk.{s}.experts"),
            &exp_ids,
            &exp_wts,
            dcfg.swiglu_clamp_exp_at(s),
            p,
        )?;
        drop(x);
        x = if dcfg.expert_shared_count > 0 {
            let n_g = format!("dspark.blk.{s}.ffn_gate_shexp");
            let n_u = format!("dspark.blk.{s}.ffn_up_shexp");
            let gu = be.linears(&cur, &[&n_g, &n_u], p)?;
            let act = be.silu_mul_clamped(&gu[0], &gu[1], dcfg.swiglu_clamp_shexp_at(s))?;
            let sh = be.linear(&act, &format!("dspark.blk.{s}.ffn_down_shexp"), p)?;
            be.dsv41_hc_post_add_owned(&moe, &sh, residual, &ffn_post, &ffn_comb, hc)?
        } else {
            be.dsv41_hc_post_owned(&moe, residual, &ffn_post, &ffn_comb, hc)?
        };
    }

    // Final collapse: `h_pre` (un-normed) feeds `conf_proj`; `RMSNorm(h_pre)` feeds shared `output`.
    let pre_last = pre_prev.expect("dspark has >= 1 stage");
    let h_pre = be.dsv41_hc_collapse(&x, &pre_last, hc)?; // [B*W, D]
    let h_norm = be.rmsnorm(&h_pre, "dspark.output_norm", eps)?;
    // Stream the 520 MiB Q6_K `output` head ONCE over all `B * W` block rows!
    let base_logits = be.linear(&h_norm, "output", p)?; // [B*W, vocab]

    let has_markov = dcfg.markov_rank > 0
        && be.has_weight("dspark.markov_w1")
        && be.has_weight("dspark.markov_w2");
    let has_conf = dcfg.has_confidence_head && be.has_weight("dspark.conf_proj");

    let is_stochastic = sampling
        .is_some_and(|sp| sp.len() == bsz && sp.iter().any(|p| !p.is_greedy() && p.top_k != 1));

    let eff_conf_threshold = if is_stochastic && conf_threshold > 0.0 {
        let avg_temp = sampling
            .unwrap()
            .iter()
            .map(|sp| sp.temperature.max(0.0))
            .sum::<f32>()
            / (bsz as f32);
        conf_threshold / (1.0 + 0.6 * avg_temp.clamp(0.0, 1.5))
    } else {
        conf_threshold
    };

    // Fast 1-sync GPU-chained greedy Markov + conf + argmax path (`DS-7`).
    if !is_stochastic {
        if let Some((mut out_tokens, mut out_confs)) = be.dspark_chain_head(
            &h_pre,
            &base_logits,
            seeds,
            bsz,
            w,
            i_beg,
            conf_threshold,
            has_markov,
            has_conf,
            p,
        )? {
            if bsz == 1 {
                if let Some(stop_fn) = early_stop {
                    if let Some(cut) = (1..out_confs[0].len())
                        .find(|&si| stop_fn(&out_confs[0][..si], out_confs[0][si]))
                    {
                        out_tokens[0].truncate(cut);
                        out_confs[0].truncate(cut);
                    }
                }
            }
            return Ok(DraftProposal {
                tokens: out_tokens,
                confidences: out_confs,
                distributions: Vec::new(),
            });
        }
    } else if let Some(sp) = sampling {
        let n_steps = w - i_beg;
        let resolved_seeds: Vec<u64> = if let Some(ss) = step_seeds {
            if ss.len() >= bsz * max_k {
                ss.to_vec()
            } else {
                let mut v = Vec::with_capacity(bsz * max_k);
                for bi in 0..bsz {
                    for si in 0..max_k {
                        v.push(ss.get(bi * max_k + si).copied().unwrap_or(
                            ((bi as u64 + 1) << 32) ^ (si as u64 + 1) ^ 0x9E37_79B9_7F4A_7C15,
                        ));
                    }
                }
                v
            }
        } else {
            let mut v = Vec::with_capacity(bsz * max_k.max(n_steps));
            for bi in 0..bsz {
                for si in 0..max_k.max(n_steps) {
                    v.push(((bi as u64 + 1) << 32) ^ (si as u64 + 1) ^ 0x9E37_79B9_7F4A_7C15);
                }
            }
            v
        };
        if let Some((mut out_tokens, mut out_confs, mut out_dists)) = be
            .dspark_chain_head_stochastic(
                &h_pre,
                &base_logits,
                seeds,
                bsz,
                w,
                i_beg,
                eff_conf_threshold,
                has_markov,
                has_conf,
                sp,
                &resolved_seeds,
                max_k.max(n_steps),
                p,
            )?
        {
            if bsz == 1 {
                if let Some(stop_fn) = early_stop {
                    if let Some(cut) = (1..out_confs[0].len())
                        .find(|&si| stop_fn(&out_confs[0][..si], out_confs[0][si]))
                    {
                        out_tokens[0].truncate(cut);
                        out_confs[0].truncate(cut);
                        out_dists[0].truncate(cut);
                    }
                }
            }
            return Ok(DraftProposal {
                tokens: out_tokens,
                confidences: out_confs,
                distributions: out_dists,
            });
        }
    }

    let mut out_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(w - i_beg); bsz];
    let mut out_confs: Vec<Vec<f32>> = vec![Vec::with_capacity(w - i_beg); bsz];
    let mut out_dists: Vec<Vec<DraftSparseDist>> = if is_stochastic {
        vec![Vec::with_capacity(w - i_beg); bsz]
    } else {
        Vec::new()
    };
    let mut active: Vec<usize> = (0..bsz).collect();
    let mut prev_toks: Vec<u32> = seeds.to_vec();

    for step in i_beg..w {
        if active.is_empty() {
            break;
        }
        let n_act = active.len();
        let h_step = if bsz == 1 {
            be.slice_rows(&h_pre, step, 1)?
        } else {
            let row_ids: Vec<u32> = active.iter().map(|&bi| (bi * w + step) as u32).collect();
            be.gather_rows(&h_pre, &row_ids)?
        };

        let m_opt = if has_markov {
            let act_prev: Vec<u32> = active.iter().map(|&bi| prev_toks[bi]).collect();
            Some(be.embedding(&act_prev, "dspark.markov_w1")?)
        } else {
            None
        };

        let confs: Vec<f32> = if has_conf {
            let conf_in = match &m_opt {
                Some(m) => be.concat_cols(&h_step, m)?,
                None => h_step,
            };
            let clog = be.linear(&conf_in, "dspark.conf_proj", p)?;
            let cprob = be.sigmoid(&clog)?;
            be.get_floats(&cprob)?
        } else {
            vec![1.0f32; n_act]
        };

        let mut next_active = Vec::with_capacity(n_act);
        let mut kept_local: Vec<u32> = Vec::with_capacity(n_act);
        let mut kept_confs = Vec::with_capacity(n_act);
        for (li, &bi) in active.iter().enumerate() {
            let c = confs.get(li).copied().unwrap_or(1.0);
            if step > i_beg {
                if c < eff_conf_threshold {
                    continue;
                }
                if bsz == 1 {
                    if let Some(stop_fn) = early_stop {
                        if stop_fn(&out_confs[bi], c) {
                            continue;
                        }
                    }
                }
            }
            next_active.push(bi);
            kept_local.push(li as u32);
            kept_confs.push(c);
        }
        if next_active.is_empty() {
            break;
        }

        let base_step = if bsz == 1 {
            be.slice_rows(&base_logits, step, 1)?
        } else {
            let row_ids: Vec<u32> = next_active
                .iter()
                .map(|&bi| (bi * w + step) as u32)
                .collect();
            be.gather_rows(&base_logits, &row_ids)?
        };
        let logits_step = if let Some(m) = m_opt {
            let m_keep = if kept_local.len() == n_act {
                m
            } else {
                be.gather_rows(&m, &kept_local)?
            };
            let delta = be.linear(&m_keep, "dspark.markov_w2", p)?;
            be.add(&base_step, &delta)?
        } else {
            base_step
        };

        if is_stochastic {
            let sp = sampling.unwrap();
            let (_, vocab) = logits_step.try_dims2("dspark stochastic logits")?;
            let flat = be.get_floats(&logits_step)?;
            let step_idx = step - i_beg;
            for (k, &bi) in next_active.iter().enumerate() {
                let seed = step_seeds
                    .and_then(|ss| ss.get(bi * max_k + step_idx).copied())
                    .unwrap_or(
                        ((bi as u64 + 1) << 32) ^ (step_idx as u64 + 1) ^ 0x9E37_79B9_7F4A_7C15,
                    );
                let (tok, dist) =
                    sample_dspark_sparse_q(&flat[k * vocab..(k + 1) * vocab], &sp[bi], seed);
                out_tokens[bi].push(tok);
                out_confs[bi].push(kept_confs[k]);
                out_dists[bi].push(dist);
                prev_toks[bi] = tok;
            }
        } else {
            let next_toks = be.argmax(&logits_step)?;
            for (k, &bi) in next_active.iter().enumerate() {
                let tok = next_toks[k];
                out_tokens[bi].push(tok);
                out_confs[bi].push(kept_confs[k]);
                prev_toks[bi] = tok;
            }
        }
        active = next_active;
    }

    Ok(DraftProposal {
        tokens: out_tokens,
        confidences: out_confs,
        distributions: out_dists,
    })
}
