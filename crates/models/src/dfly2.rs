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
    ComputeBackend, Dfly2Config, DraftProposal, Hy4Config, KernelDispatchProfile, Result, RopeType,
    TensorHandle,
};

/// Run one DFly2 block draft pass for a batch of `B = seeds.len()` decoding
/// sequences.
///
/// * `seeds[b]` is the last sampled/accepted token (placed at slot 0, position `positions[b]`).
/// * `target_hidden` has shape `[B, hidden]` (target post-`output_norm` state at `positions[b] - 1`).
/// * `prefix_lens[b]` is the number of committed target KV tokens (`== positions[b]`).
/// * `target_selections[layer_i][b]` holds the target sparse indexer slots for
///   `dfly.target_index_layers[layer_i]` (empty means dense prefix `0..prefix_lens[b]`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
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
    let mask_emb = be.embedding(&[dfly.mask_token_id], "token_embd")?; // [1, H]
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

        // Attention projections
        let q_a = be.linear(&h_in, &format!("{lp}.q_a"), p)?;
        let kv_a = be.linear(&h_in, &format!("{lp}.kv_a"), p)?;
        let gate_raw = be.linear(&h_in, &format!("{lp}.attn_gate"), p)?;

        let qr = be.rmsnorm(&q_a, &format!("{lp}.q_a_norm"), eps)?;
        let q = be.linear(&qr, &format!("{lp}.q_b"), p)?;
        let q = be.rope_tail(&q, &block_pos, heads, key_mla, rope, theta)?;

        let (c_kv, k_pe) = be.split_cols(&kv_a, kv_lora)?;
        let c_kv = be.rmsnorm(&c_kv, &format!("{lp}.kv_a_norm"), eps)?;
        let k_pe = be.rope(&k_pe, &block_pos, theta, RopeType::Norm, rope, rope)?;
        let k_block = be.concat_cols(&c_kv, &k_pe)?; // [B*W, 576]

        let sel_slice = target_selections.get(i).map(|v| v.as_slice());
        let attn = be.dfly_mla_block(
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
            bsz,
            width,
            kv_lora,
            key_mla,
            nope,
            val_mla,
            key_mla,
        )?;
        let attn = be.mul(&attn, &be.sigmoid(&gate_raw)?)?;
        let o = be.linear(&attn, &format!("{lp}.attn_output"), p)?;
        let o = be.rmsnorm(&o, &format!("{lp}.post_proj_norm"), eps)?;
        x = be.add(&x, &o)?;

        // Dense SwiGLU MLP (no post_ffw_norm in DFly2)
        let mh = be.rmsnorm(&x, &format!("{lp}.post_attention_layernorm"), eps)?;
        let mg = be.linear(&mh, &format!("{lp}.mlp_gate"), p)?;
        let mu = be.linear(&mh, &format!("{lp}.mlp_up"), p)?;
        let mo = be.linear(&be.silu_mul(&mg, &mu)?, &format!("{lp}.mlp_down"), p)?;
        x = be.add(&x, &mo)?;
    }
    let state = be.rmsnorm(&x, "dfly.final_norm", eps)?; // [B * W, H]
    let t_layers = if prof { tl0.elapsed().as_micros() } else { 0 };

    // 3. Sequential hidden_correction + confidence_head + target lm_head over slots 1..=max_k
    let th0 = std::time::Instant::now();
    let has_conf = be.has_weight("dfly.conf.proj") && be.has_weight("dfly.conf.bias");
    let mut prev_emb = seed_emb;
    let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut confidences: Vec<Vec<f32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut active = vec![true; bsz];
    let mut cum_prob = vec![1.0f32; bsz];

    for step in 0..max_k {
        let rows: Vec<u32> = (0..bsz).map(|b| (b * width + step + 1) as u32).collect();
        let slot_state = be.gather_rows(&state, &rows)?; // [B, H]
                                                         // Order is strictly [hidden_norm(slot_state), embed_norm(prev_emb)]!
        let c = be.concat_cols(
            &be.rmsnorm(&slot_state, "dfly.hc.hidden_norm", eps)?,
            &be.rmsnorm(&prev_emb, "dfly.hc.embed_norm", eps)?,
        )?; // [B, 2H]
        let hg = be.linear(&c, "dfly.hc.gate", p)?;
        let hu = be.linear(&c, "dfly.hc.up", p)?;
        let hd = be.linear(&be.silu_mul(&hg, &hu)?, "dfly.hc.down", p)?;
        let corrected = be.add(&slot_state, &hd)?; // [B, H]

        // Evaluate confidence BEFORE the expensive lm_head so hopeless tail
        // drafts stop without running the vocabulary projection.
        let probs: Vec<f32> = if has_conf {
            let clog = be.linear(&corrected, "dfly.conf.proj", p)?;
            let clog = be.add_bias(&clog, "dfly.conf.bias")?;
            be.get_floats(&clog)?
                .into_iter()
                .map(|v| 1.0 / (1.0 + (-v).exp()))
                .collect()
        } else {
            vec![1.0f32; bsz]
        };

        let mut any_active = false;
        for b in 0..bsz {
            if !active[b] {
                continue;
            }
            let prob = probs[b];
            cum_prob[b] *= prob;
            // For step 0 use a gentler floor (0.5 * threshold) so we still draft
            // 1 token on borderline steps; for later steps cut when per-token
            // or cumulative acceptance probability drops below threshold.
            let min_p = if step == 0 {
                conf_threshold * 0.5
            } else {
                conf_threshold
            };
            if conf_threshold > 0.0 && (prob < min_p || (step > 0 && cum_prob[b] < 0.08)) {
                active[b] = false;
            } else {
                any_active = true;
            }
        }
        if !any_active {
            break;
        }

        let logits = be.linear(&corrected, "output", p)?; // [B, vocab]
        let step_ids = be.argmax(&logits)?; // [B]
        for b in 0..bsz {
            if active[b] {
                tokens[b].push(step_ids[b]);
                confidences[b].push(probs[b]);
            }
        }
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
/// Tracks per-confidence-bin empirical acceptance rates and per-window-size
/// round times so dynamic truncation adapts automatically to the hardware's
/// GPU/CPU MoE mix.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    /// Decayed accepted counts per confidence bin (`0..9`).
    bin_ok: [f64; 9],
    /// Decayed total counts per confidence bin (`0..9`).
    bin_n: [f64; 9],
    /// EMA round time (ms) per window size `1..=8` (window = `1 + n_drafts`).
    cost_ms: [f64; 9],
    cost_seen: [u32; 9],
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftPolicy {
    pub fn new() -> Self {
        // Prior: bin i centered at (i + 0.5) / 9 with weight 4.0.
        let mut bin_ok = [0.0; 9];
        let bin_n = [4.0; 9];
        for i in 0..9 {
            let p = (i as f64 + 0.5) / 9.0;
            bin_ok[i] = p * bin_n[i];
        }
        // Prior round cost shape for dual-GPU + NUMA-CPU Hy4-flash:
        // verifying 1..6 tokens grows sub-linearly (~1.0 -> 1.38x).
        let base_ms = 40.0;
        let shape = [1.0, 1.0, 1.12, 1.20, 1.27, 1.33, 1.38, 1.44, 1.50];
        let mut cost_ms = [base_ms; 9];
        for i in 1..=8 {
            cost_ms[i] = base_ms * shape[i];
        }
        Self {
            bin_ok,
            bin_n,
            cost_ms,
            cost_seen: [0; 9],
        }
    }

    fn bin(conf: f32) -> usize {
        ((conf.clamp(0.0, 0.9999) * 9.0) as usize).min(8)
    }

    pub fn empirical_rate(&self, conf: f32) -> f64 {
        let b = Self::bin(conf);
        (self.bin_ok[b] / self.bin_n[b].max(1e-6)).clamp(0.02, 0.995)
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

    /// Update empirical acceptance rates and round cost EMA after verification.
    pub fn observe(&mut self, confs: &[f32], accepted: usize, round_ms: f64) {
        let tested = (accepted + 1).min(confs.len());
        for (i, &c) in confs.iter().enumerate().take(tested) {
            let b = Self::bin(c);
            self.bin_ok[b] = self.bin_ok[b] * 0.985 + if i < accepted { 1.0 } else { 0.0 };
            self.bin_n[b] = self.bin_n[b] * 0.985 + 1.0;
        }
        let w = (1 + confs.len()).min(8);
        if round_ms > 0.5 && round_ms < 5000.0 {
            if self.cost_seen[w] == 0 {
                self.cost_ms[w] = round_ms;
            } else {
                let alpha = if self.cost_seen[w] < 8 { 0.25 } else { 0.08 };
                self.cost_ms[w] = self.cost_ms[w] * (1.0 - alpha) + round_ms * alpha;
            }
            self.cost_seen[w] = self.cost_seen[w].saturating_add(1);
        }
    }
}
