//! Clean-room DFly2 checkpoint-native speculative block drafter for Hy4-flash.
//!
//! One round runs a single forward over `[seed, MASK x max_k]` per sequence:
//! 1. `mtp_fusion`: fuses slot 0's token embedding with the target's post-norm
//!    hidden state from the last accepted position:
//!    `slot0 = seed_emb + gate * eh_proj([enorm(seed_emb), hnorm(target_hidden)])`.
//! 2. Five dense MLA + SwiGLU layers that read target KV caches
//!    (`target_kv_layers`, e.g. `[25, 29, 33, 37, 41]`) **read-only** plus the
//!    drafter's own block KV causally in scratch, never mutating target caches.
//! 3. `final_norm` over all block rows, followed by a sequential
//!    `hidden_correction` + `confidence_head` + target `output` (`lm_head`)
//!    head over slots `1..=max_k`, stopping early when stated acceptance
//!    confidence falls below threshold.

use engine_core::{
    ComputeBackend, Dfly2Config, DraftEarlyStop, DraftProposal, Hy4Config, KernelDispatchProfile,
    Result, SparseSelectionDevice, TensorHandle,
};

/// Run one DFly2 block draft pass for a batch of `B = seeds.len()` decoding
/// sequences (host sparse selections).
#[allow(clippy::too_many_arguments)]
pub fn propose_dfly2(
    be: &dyn ComputeBackend,
    hy4: &Hy4Config,
    dfly: &Dfly2Config,
    eps: f32,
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
    early_stop: Option<DraftEarlyStop<'_>>,
) -> Result<DraftProposal> {
    propose_dfly2_device_with_mask(
        be,
        hy4,
        dfly,
        eps,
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
        None,
    )
}

/// Run one DFly2 block draft pass for a batch of `B = seeds.len()` decoding
/// sequences with optional zero-sync device-resident sparse selections.
///
/// * `seeds[b]` is the last sampled/accepted token (placed at slot 0, position `positions[b]`).
/// * `target_hidden` has shape `[B, hidden]` (target post-`output_norm` state at `positions[b] - 1`).
/// * `prefix_lens[b]` is the number of committed target KV tokens (`== positions[b]`).
/// * `target_selections[layer_i][b]` / `target_selections_device[layer_i][b]` holds
///   the target sparse indexer slots for `dfly.target_index_layers[layer_i]`
///   (empty / `None` means dense prefix `0..prefix_lens[b]`).
#[allow(clippy::too_many_arguments)]
pub fn propose_dfly2_device(
    be: &dyn ComputeBackend,
    hy4: &Hy4Config,
    dfly: &Dfly2Config,
    eps: f32,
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
) -> Result<DraftProposal> {
    propose_dfly2_device_with_mask(
        be,
        hy4,
        dfly,
        eps,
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
        None,
    )
}

/// Like [`propose_dfly2_device`], optionally reusing a cached `[1, hidden]`
/// `mask_token_id` embedding tensor so host-resident `token_embd` is not
/// re-gathered and re-uploaded on every draft round.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn propose_dfly2_device_with_mask(
    be: &dyn ComputeBackend,
    hy4: &Hy4Config,
    dfly: &Dfly2Config,
    eps: f32,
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
    mask_emb_cached: Option<&TensorHandle>,
) -> Result<DraftProposal> {
    let bsz = seeds.len();
    if bsz == 0 || max_k == 0 {
        return Ok(DraftProposal {
            tokens: vec![Vec::new(); bsz],
            confidences: vec![Vec::new(); bsz],
        });
    }
    let prof = std::env::var_os("LK_DFLY_PROFILE").is_some();
    let t0 = std::time::Instant::now();
    let p = if bsz == 1 {
        KernelDispatchProfile::LowLatencySingle
    } else {
        KernelDispatchProfile::HighThroughputBatched
    };
    let width = 1 + max_k;
    let kv_lora = hy4.kv_lora_rank;
    let key_mla = hy4.key_length_mla;
    let rope = hy4.rope_dim;
    let nope = key_mla - rope;
    let val_mla = hy4.value_length_mla;
    let heads = hy4.heads(dfly.target_kv_layers[0]);
    let theta = hy4.rope_theta;

    // 1. Embeddings + slot-0 MTP fusion
    let seed_emb = be.embedding(seeds, "token_embd")?; // [B, H]
    let mask_emb = match mask_emb_cached {
        Some(m) => m.clone(),
        None => be.embedding(&[dfly.mask_token_id], "token_embd")?, // [1, H]
    };
    let e_norm = be.rmsnorm(&seed_emb, "dfly.mtp_fusion.enorm", eps)?;
    let h_norm = be.rmsnorm(target_hidden, "dfly.mtp_fusion.hnorm", eps)?;
    // Order is strictly [enorm(seed), hnorm(target_hidden)]!
    let eh_in = be.concat_cols(&e_norm, &h_norm)?; // [B, 2H]
    let fused = be.linear(&eh_in, "dfly.mtp_fusion.eh_proj", p)?; // [B, H]
    let gate_ids = vec![0u32; bsz];
    let gate = be.embedding(&gate_ids, "dfly.mtp_fusion.gate")?; // [B, H]
    let slot0 = be.add(&seed_emb, &be.mul(&fused, &gate)?)?; // [B, H]
    let mut x = be.dfly_build_block(&slot0, &mask_emb, width)?; // [B * W, H]

    // Positions for every row in the flattened [B, W] block
    let mut block_pos = Vec::with_capacity(bsz * width);
    for &anchor in positions {
        for r in 0..width {
            block_pos.push(anchor + r as u32);
        }
    }
    let t_fus = if prof { t0.elapsed().as_micros() } else { 0 };

    // 2. Five dense MLA + SwiGLU layers reading target KV read-only
    let tl0 = std::time::Instant::now();
    for i in 0..dfly.num_layers {
        let lp = format!("dfly.{i}");
        let target_layer = dfly.target_kv_layers[i];
        let target_kv = format!("blk.{target_layer}.attn");
        let h_in = be.rmsnorm(&x, &format!("{lp}.input_layernorm"), eps)?;

        // Attention projections: fuse Q8_0 (q_a + kv_a) separately from Q4_0 (attn_gate)
        // so both hit their respective fused Q8_1 __dp4a paths on CUDA!
        let q_a_name = format!("{lp}.q_a");
        let kv_a_name = format!("{lp}.kv_a");
        let gate_name = format!("{lp}.attn_gate");
        let mut proj = be.linears(&h_in, &[&q_a_name, &kv_a_name], p)?;
        let kv_a = proj.pop().unwrap();
        let q_a = proj.pop().unwrap();
        let gate_raw = be.linear(&h_in, &gate_name, p)?;

        let qr = be.rmsnorm(&q_a, &format!("{lp}.q_a_norm"), eps)?;
        let q = be.linear(&qr, &format!("{lp}.q_b"), p)?;
        let q = be.rope_tail(&q, &block_pos, heads, key_mla, rope, theta)?;

        let k_block = be.hy4_kv_norm_rope(
            &kv_a,
            &format!("{lp}.kv_a_norm"),
            &block_pos,
            kv_lora,
            rope,
            theta,
            eps,
        )?; // [B*W, 576]

        let sel_slice = target_selections.get(i).map(|v| v.as_slice());
        let sel_dev_slice = target_selections_device.get(i).map(|v| v.as_slice());
        let attn = be.dfly_mla_block_device(
            &q,
            &k_block,
            &target_kv,
            &format!("{lp}.attn_k_b"),
            &format!("{lp}.attn_v_b"),
            &format!("{lp}.attn_sinks"),
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            sel_slice,
            sel_dev_slice,
            bsz,
            width,
            kv_lora,
            key_mla,
            nope,
            val_mla,
            key_mla,
        )?;
        let attn = be.mul_sigmoid(&attn, &gate_raw)?;
        let o = be.linear(&attn, &format!("{lp}.attn_output"), p)?;
        let o = be.rmsnorm(&o, &format!("{lp}.post_proj_norm"), eps)?;
        x = be.add(&x, &o)?;

        // Dense SwiGLU MLP (no post_ffw_norm in DFly2)
        let mh = be.rmsnorm(&x, &format!("{lp}.post_attention_layernorm"), eps)?;
        let mg_name = format!("{lp}.mlp_gate");
        let mu_name = format!("{lp}.mlp_up");
        let mut mlp = be.linears(&mh, &[&mg_name, &mu_name], p)?;
        let mu = mlp.pop().unwrap();
        let mg = mlp.pop().unwrap();
        let mo = be.linear(&be.silu_mul(&mg, &mu)?, &format!("{lp}.mlp_down"), p)?;
        x = be.add(&x, &mo)?;
    }
    let state = be.rmsnorm(&x, "dfly.final_norm", eps)?; // [B * W, H]
    let t_layers = if prof { tl0.elapsed().as_micros() } else { 0 };

    // 3. Sequential hidden_correction + confidence_head + target lm_head over slots 1..=max_k.
    //    Compact active sequences after each confidence gate so stopped sequences
    //    do not waste hc / confidence / 120k-vocab lm_head work on later draft slots.
    let th0 = std::time::Instant::now();
    let has_conf = be.has_weight("dfly.conf.proj") && be.has_weight("dfly.conf.bias");
    let mut prev_emb = seed_emb;
    let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut confidences: Vec<Vec<f32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut active_idx: Vec<usize> = (0..bsz).collect();
    let mut cum_prob = vec![1.0f32; bsz];

    for step in 0..max_k {
        let n_act = active_idx.len();
        if n_act == 0 {
            break;
        }
        let rows: Vec<u32> = active_idx
            .iter()
            .map(|&b| (b * width + step + 1) as u32)
            .collect();
        let slot_state = be.gather_rows(&state, &rows)?; // [n_act, H]
                                                         // Order is strictly [hidden_norm(slot_state), embed_norm(prev_emb)]!
        let c = be.concat_cols(
            &be.rmsnorm(&slot_state, "dfly.hc.hidden_norm", eps)?,
            &be.rmsnorm(&prev_emb, "dfly.hc.embed_norm", eps)?,
        )?; // [n_act, 2H]
        let mut hc_gu = be.linears(&c, &["dfly.hc.gate", "dfly.hc.up"], p)?;
        let hu = hc_gu.pop().unwrap();
        let hg = hc_gu.pop().unwrap();
        let hd = be.linear(&be.silu_mul(&hg, &hu)?, "dfly.hc.down", p)?;
        let corrected = be.add(&slot_state, &hd)?; // [n_act, H]

        // Evaluate confidence + vocabulary argmax:
        // On high-acceptance early steps (`step <= 1`) and all parallel batches (`n_act >= 2`),
        // fuse `conf` + screened `output` argmax into ONE stream sync (eliminating 1 sync/step).
        // On solo tail steps (`n_act == 1 && step >= 2`), keep confidence-first so hopeless tail
        // drafts still skip the 104 MB vocabulary projection.
        let fused_head = if has_conf && (step <= 1 || n_act >= 2) {
            be.dfly_conf_and_argmax(&corrected, "dfly.conf.proj", "dfly.conf.bias", "output", p)?
        } else {
            None
        };
        let (probs, prefetched_ids): (Vec<f32>, Option<Vec<u32>>) = match fused_head {
            Some((probs, ids)) => (probs, Some(ids)),
            None if has_conf => {
                let clog = be.linear(&corrected, "dfly.conf.proj", p)?;
                let clog = be.add_bias(&clog, "dfly.conf.bias")?;
                let probs = be
                    .get_floats(&clog)?
                    .into_iter()
                    .map(|v| 1.0 / (1.0 + (-v).exp()))
                    .collect();
                (probs, None)
            }
            None => (vec![1.0f32; n_act], None),
        };

        let mut next_active: Vec<usize> = Vec::with_capacity(n_act);
        let mut kept_local: Vec<u32> = Vec::with_capacity(n_act);
        let mut kept_probs: Vec<f32> = Vec::with_capacity(n_act);
        for (local_i, &b) in active_idx.iter().enumerate() {
            let prob = probs[local_i];
            cum_prob[b] *= prob;
            // For step 0 use a gentler floor (0.5 * threshold) so we still draft
            // 1 token on borderline steps; for later steps cut when per-token
            // or cumulative acceptance probability drops below threshold.
            let min_p = if step == 0 {
                conf_threshold * 0.5
            } else {
                conf_threshold
            };
            let policy_stop =
                bsz == 1 && b == 0 && early_stop.is_some_and(|f| f(&confidences[0], prob));
            if !(policy_stop
                || (conf_threshold > 0.0 && (prob < min_p || (step > 0 && cum_prob[b] < 0.08))))
            {
                next_active.push(b);
                kept_local.push(local_i as u32);
                kept_probs.push(prob);
            }
        }
        if next_active.is_empty() {
            break;
        }
        let step_ids = if let Some(all_ids) = prefetched_ids {
            kept_local
                .iter()
                .map(|&li| all_ids[li as usize])
                .collect::<Vec<u32>>()
        } else {
            let corrected_kept = if kept_local.len() == n_act {
                corrected
            } else {
                be.gather_rows(&corrected, &kept_local)?
            };
            be.argmax_linear(&corrected_kept, "output", p)? // [kept]
        };
        for (k, &b) in next_active.iter().enumerate() {
            tokens[b].push(step_ids[k]);
            confidences[b].push(kept_probs[k]);
        }
        active_idx = next_active;
        if step + 1 < max_k {
            prev_emb = be.embedding(&step_ids, "token_embd")?;
        }
    }
    if prof {
        let t_head = th0.elapsed().as_micros();
        let tot = t0.elapsed().as_micros();
        eprintln!(
            "[dfly2 B={bsz} W={width}] total={:.2}ms | fusion={:.2}ms layers={:.2}ms head={:.2}ms | drafted={:?} confs={:?}",
            tot as f64 / 1000.0,
            t_fus as f64 / 1000.0,
            t_layers as f64 / 1000.0,
            t_head as f64 / 1000.0,
            tokens.iter().map(Vec::len).collect::<Vec<_>>(),
            confidences
                .first()
                .map(|c| c.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>())
                .unwrap_or_default(),
        );
    }

    Ok(DraftProposal {
        tokens,
        confidences,
    })
}

/// Online expected-tokens-per-millisecond draft policy for DFly2.
///
/// Tracks empirical acceptance rates across non-uniform confidence bins (with
/// higher resolution near 1.0) and per-window-size round times with cold-spike
/// protection and stale-window decay so dynamic truncation adapts cleanly to
/// the hardware's GPU/CPU MoE mix.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    /// Decayed accepted counts per confidence bin (`0..9`).
    bin_ok: [f64; 9],
    /// Decayed total counts per confidence bin (`0..9`).
    bin_n: [f64; 9],
    /// Decayed accepted/total counts for n-gram suffix lookup buckets (`[3..=4, 5..=7, >=8]`).
    lookup_ok: [f64; 3],
    lookup_n: [f64; 3],
    /// EMA round time (ms) per window size `1..=8` (window = `1 + n_drafts`).
    cost_ms: [f64; 9],
    cost_seen: [u32; 9],
    /// Round index when each window size was last observed (for stale decay).
    last_seen_round: [u64; 9],
    /// Total observed verification rounds.
    rounds: u64,
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftPolicy {
    /// Non-uniform upper bin edges giving fine resolution near high confidence.
    const BIN_EDGES: [f32; 8] = [0.30, 0.50, 0.70, 0.80, 0.88, 0.94, 0.975, 0.992];
    /// Prior mean acceptance rate for each bin.
    const BIN_CENTERS: [f64; 9] = [0.15, 0.40, 0.60, 0.75, 0.84, 0.91, 0.958, 0.984, 0.995];
    /// Calibrated prior round-cost multiplier shape for dual-GPU + NUMA-CPU Hy4-flash
    /// (includes DFly2 draft + target verify for window `w = 1..=8`).
    const PRIOR_SHAPE: [f64; 9] = [1.0, 1.0, 1.14, 1.24, 1.36, 1.46, 1.56, 1.68, 1.80];

    pub fn new() -> Self {
        let mut bin_ok = [0.0; 9];
        let bin_n = [4.0; 9];
        for i in 0..9 {
            bin_ok[i] = Self::BIN_CENTERS[i] * bin_n[i];
        }
        let base_ms = 32.0;
        let mut cost_ms = [base_ms; 9];
        for (c, &s) in cost_ms.iter_mut().zip(Self::PRIOR_SHAPE.iter()).skip(1) {
            *c = base_ms * s;
        }
        Self {
            bin_ok,
            bin_n,
            lookup_ok: [2.6, 3.4, 3.76],
            lookup_n: [4.0, 4.0, 4.0],
            cost_ms,
            cost_seen: [0; 9],
            last_seen_round: [0; 9],
            rounds: 0,
        }
    }

    fn bin(conf: f32) -> usize {
        for (i, &edge) in Self::BIN_EDGES.iter().enumerate() {
            if conf < edge {
                return i;
            }
        }
        8
    }

    pub fn empirical_rate(&self, conf: f32) -> f64 {
        let b = Self::bin(conf);
        (self.bin_ok[b] / self.bin_n[b].max(1e-6)).clamp(0.02, 0.996)
    }

    fn lookup_bin(match_len: usize) -> usize {
        if match_len >= 8 {
            2
        } else if match_len >= 5 {
            1
        } else {
            0
        }
    }

    pub fn lookup_rate(&self, match_len: usize) -> f64 {
        let b = Self::lookup_bin(match_len);
        (self.lookup_ok[b] / self.lookup_n[b].max(1e-6)).clamp(0.05, 0.995)
    }

    /// Choose total prefix length `k in 0..=(dfly_confs.len() + lookup_len).min(7)`
    /// for a pure-lookup or hybrid DFly2 + suffix continuation proposal.
    pub fn choose_k_with_lookup(
        &self,
        dfly_confs: &[f32],
        lookup_match_len: usize,
        lookup_len: usize,
    ) -> usize {
        let total = (dfly_confs.len() + lookup_len).min(7);
        let lrate = self.lookup_rate(lookup_match_len);
        let mut best_k = 0usize;
        let mut best_tps = 1.0 / self.cost_ms[1].max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        for i in 0..total {
            let p = if i < dfly_confs.len() {
                self.empirical_rate(dfly_confs[i])
            } else {
                lrate
            };
            prod *= p;
            exp_tok += prod;
            let w = i + 2;
            let tps = exp_tok / self.cost_ms[w].max(1.0);
            if tps > best_tps {
                best_tps = tps;
                best_k = i + 1;
            }
        }
        best_k
    }

    /// Update suffix lookup acceptance bucket after verifying a lookup or hybrid round.
    pub fn observe_lookup(&mut self, match_len: usize, drafted: usize, accepted: usize) {
        let b = Self::lookup_bin(match_len);
        let tested = (accepted + 1).min(drafted);
        for i in 0..tested {
            self.lookup_ok[b] = self.lookup_ok[b] * 0.98 + if i < accepted { 1.0 } else { 0.0 };
            self.lookup_n[b] = self.lookup_n[b] * 0.98 + 1.0;
        }
    }

    /// Estimate the effective upper bound `k in 1..=hard_cap` worth drafting
    /// BEFORE running the 5 DFly2 transformer layers, so DFly2 can shrink its
    /// block width `W = 1 + k` whenever higher windows cannot beat shorter ones
    /// even under high-confidence acceptance.
    pub fn effective_max_k(&self, hard_cap: usize) -> usize {
        let cap = hard_cap.clamp(1, 7);
        // Keep full width early on and periodically every 16 rounds to probe.
        if self.rounds < 12 || self.rounds.is_multiple_of(16) {
            return cap;
        }
        // Use high-but-realistic confidence (0.95) rather than 0.999 so stochastic
        // workloads with lower empirical top-bin acceptance shrink DFly2 width promptly.
        let high_rate = self.empirical_rate(0.95);
        let mut best_tps = 1.0 / self.cost_ms[1].max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        let mut max_useful = 1usize;
        for k in 1..=cap {
            prod *= high_rate;
            exp_tok += prod;
            let tps = exp_tok / self.cost_ms[k + 1].max(1.0);
            if tps >= best_tps * 0.97 {
                max_useful = k;
                if tps > best_tps {
                    best_tps = tps;
                }
            }
        }
        max_useful.max(1)
    }

    /// Returns `true` if extending `prev_confs` with `next_conf` (and up to
    /// `max_k` total drafts assuming optimistic future acceptance) can still
    /// beat the best expected tok/ms already achieved by a prefix of `prev_confs`.
    ///
    /// When this returns `false`, `choose_k` is mathematically guaranteed never
    /// to select length `> prev_confs.len()`, so DFly2 can stop immediately
    /// before paying for `output` lm_head and remaining correction steps.
    pub fn can_beat_prefix(&self, prev_confs: &[f32], next_conf: f32, max_k: usize) -> bool {
        let cap = max_k.min(7);
        let cur_k = prev_confs.len();
        if cur_k >= cap {
            return false;
        }
        let mut best_tps = 1.0 / self.cost_ms[1].max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        for (i, &c) in prev_confs.iter().enumerate() {
            prod *= self.empirical_rate(c);
            exp_tok += prod;
            let tps = exp_tok / self.cost_ms[i + 2].max(1.0);
            if tps > best_tps {
                best_tps = tps;
            }
        }
        // Evaluate adding `next_conf` plus optimistic future tokens (max bin rate).
        let max_rate = self.empirical_rate(0.999);
        let mut opt_prod = prod * self.empirical_rate(next_conf);
        let mut opt_exp = exp_tok + opt_prod;
        if opt_exp / self.cost_ms[cur_k + 2].max(1.0) > best_tps {
            return true;
        }
        for j in (cur_k + 1)..cap {
            opt_prod *= max_rate;
            opt_exp += opt_prod;
            if opt_exp / self.cost_ms[j + 2].max(1.0) > best_tps {
                return true;
            }
        }
        false
    }

    /// Choose the prefix length `k in 0..=confs.len()` maximizing
    /// `E[committed tokens(1 + k)] / cost_ms[1 + k]`.
    pub fn choose_k(&self, confs: &[f32]) -> usize {
        let max_k = confs.len().min(7);
        let mut best_k = 0usize;
        let mut best_tps = 1.0 / self.cost_ms[1].max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        for (i, &c) in confs.iter().enumerate().take(max_k) {
            prod *= self.empirical_rate(c);
            exp_tok += prod;
            let w = i + 2; // window = 1 + (i + 1)
            let tps = exp_tok / self.cost_ms[w].max(1.0);
            if tps > best_tps {
                best_tps = tps;
                best_k = i + 1;
            }
        }
        best_k
    }

    /// Estimate the baseline `T=1` cost anchored to our best observed windows.
    fn anchor_base_ms(&self) -> f64 {
        let mut sum = 0.0;
        let mut wt = 0.0;
        for w in 1..=8 {
            if self.cost_seen[w] > 0 {
                let weight = (self.cost_seen[w].min(8)) as f64;
                sum += (self.cost_ms[w] / Self::PRIOR_SHAPE[w]) * weight;
                wt += weight;
            }
        }
        if wt > 0.0 {
            sum / wt
        } else {
            self.cost_ms[1]
        }
    }

    /// Update empirical acceptance rates and round cost EMA after verification.
    pub fn observe(&mut self, confs: &[f32], accepted: usize, round_ms: f64) {
        self.rounds = self.rounds.saturating_add(1);
        let tested = (accepted + 1).min(confs.len());
        for (i, &c) in confs.iter().enumerate().take(tested) {
            let b = Self::bin(c);
            self.bin_ok[b] = self.bin_ok[b] * 0.985 + if i < accepted { 1.0 } else { 0.0 };
            self.bin_n[b] = self.bin_n[b] * 0.985 + 1.0;
        }
        let w = (1 + confs.len()).min(8);
        if round_ms > 0.5 && round_ms < 5000.0 {
            if self.cost_seen[w] == 0 {
                // Cold-spike protection: if the very first sample for window `w`
                // is an extreme cold-cache outlier (> 1.8x anchor prior), blend
                // gently instead of poisoning `cost_ms[w]` permanently.
                let prior_w = self.anchor_base_ms() * Self::PRIOR_SHAPE[w];
                if round_ms > prior_w * 1.8 {
                    self.cost_ms[w] = prior_w * 0.75 + (prior_w * 1.8) * 0.25;
                } else {
                    self.cost_ms[w] = round_ms;
                }
            } else {
                let clamped = round_ms.clamp(self.cost_ms[w] * 0.55, self.cost_ms[w] * 1.65);
                let alpha = if self.cost_seen[w] < 8 { 0.25 } else { 0.10 };
                self.cost_ms[w] = self.cost_ms[w] * (1.0 - alpha) + clamped * alpha;
            }
            self.cost_seen[w] = self.cost_seen[w].saturating_add(1);
            self.last_seen_round[w] = self.rounds;

            // Keep unobserved windows aligned with the live hardware scale and
            // gently decay stale windows (> 24 rounds unused) back toward the
            // anchor curve so a transient spike can never permanently lock out a window.
            let base = self.anchor_base_ms();
            for j in 1..=8 {
                let target = base * Self::PRIOR_SHAPE[j];
                if self.cost_seen[j] == 0 {
                    self.cost_ms[j] = target;
                } else if j != w && self.rounds.saturating_sub(self.last_seen_round[j]) > 24 {
                    self.cost_ms[j] = self.cost_ms[j] * 0.95 + target * 0.05;
                }
            }
            // Enforce non-decreasing cost curve across window sizes.
            for j in 2..=8 {
                if self.cost_ms[j] < self.cost_ms[j - 1] {
                    self.cost_ms[j] = self.cost_ms[j - 1];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_policy_resists_cold_spike_and_recovers() {
        let mut p = DraftPolicy::new();
        for _ in 0..5 {
            p.observe(&[0.9, 0.9], 2, 40.0);
        }
        // Simulate a 110 ms cold-engram outlier on the very first T=5 observation
        p.observe(&[0.95, 0.95, 0.95, 0.95], 4, 110.0);
        assert!(
            p.cost_ms[5] < 75.0,
            "cold spike poisoned cost_ms[5]={:.2}",
            p.cost_ms[5]
        );
        // With high confidence, T=5 must still be selectable
        let pick = p.choose_k(&[0.99, 0.99, 0.99, 0.99]);
        assert!(pick >= 3, "expected pick >= 3 after cold spike, got {pick}");
    }

    #[test]
    fn draft_policy_effective_max_k_adapts() {
        let mut p = DraftPolicy::new();
        for _ in 0..12 {
            p.observe(&[0.85, 0.85], 1, 38.0);
        }
        // Make w=5,6 artificially very expensive -> effective_max_k should shrink
        p.cost_ms[5] = 200.0;
        p.cost_ms[6] = 250.0;
        p.rounds = 17; // non-probe round
        let eff = p.effective_max_k(5);
        assert!(eff <= 3, "expected effective_max_k <= 3, got {eff}");
    }
}
