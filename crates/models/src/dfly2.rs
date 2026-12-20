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
    ComputeBackend, Dfly2Config, DraftEarlyStop, DraftProposal, DraftSparseDist, Hy4Config,
    KernelDispatchProfile, Result, SamplingParams, SparseSelectionDevice, TensorHandle,
};

fn parse_env_bool(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

fn env_bool(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .and_then(|v| parse_env_bool(&v))
        .unwrap_or(default)
}

static ALL_EXPERTS_GPU_RESIDENT_HINT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

struct DflyLayerNames {
    target_kv: String,
    input_layernorm: String,
    q_a: String,
    kv_a: String,
    attn_gate: String,
    q_a_norm: String,
    q_b: String,
    kv_a_norm: String,
    attn_k_b: String,
    attn_v_b: String,
    attn_sinks: String,
    attn_output: String,
    post_proj_norm: String,
    post_attention_layernorm: String,
    mlp_gate: String,
    mlp_up: String,
    mlp_down: String,
}

impl DflyLayerNames {
    fn new(i: usize, target_layer: usize) -> Self {
        let lp = format!("dfly.{i}");
        Self {
            target_kv: format!("blk.{target_layer}.attn"),
            input_layernorm: format!("{lp}.input_layernorm"),
            q_a: format!("{lp}.q_a"),
            kv_a: format!("{lp}.kv_a"),
            attn_gate: format!("{lp}.attn_gate"),
            q_a_norm: format!("{lp}.q_a_norm"),
            q_b: format!("{lp}.q_b"),
            kv_a_norm: format!("{lp}.kv_a_norm"),
            attn_k_b: format!("{lp}.attn_k_b"),
            attn_v_b: format!("{lp}.attn_v_b"),
            attn_sinks: format!("{lp}.attn_sinks"),
            attn_output: format!("{lp}.attn_output"),
            post_proj_norm: format!("{lp}.post_proj_norm"),
            post_attention_layernorm: format!("{lp}.post_attention_layernorm"),
            mlp_gate: format!("{lp}.mlp_gate"),
            mlp_up: format!("{lp}.mlp_up"),
            mlp_down: format!("{lp}.mlp_down"),
        }
    }
}

fn dfly_layer_names(target_kv_layers: &[usize]) -> std::sync::Arc<[DflyLayerNames]> {
    type Cache = (Vec<usize>, std::sync::Arc<[DflyLayerNames]>);
    static CACHE: std::sync::Mutex<Option<Cache>> = std::sync::Mutex::new(None);
    let mut g = CACHE.lock().expect("dfly_layer_names");
    if let Some((ref keys, ref names)) = *g {
        if keys.as_slice() == target_kv_layers {
            return std::sync::Arc::clone(names);
        }
    }
    let built: std::sync::Arc<[DflyLayerNames]> = target_kv_layers
        .iter()
        .enumerate()
        .map(|(i, &tl)| DflyLayerNames::new(i, tl))
        .collect::<Vec<_>>()
        .into();
    *g = Some((target_kv_layers.to_vec(), std::sync::Arc::clone(&built)));
    built
}

/// Hint to `DraftPolicy` that 100% of routed MoE experts reside in GPU VRAM
/// (overridden when `LK_DRAFT_GPU_COST` is explicitly set in the environment).
pub fn set_gpu_resident_cost_hint(resident: bool) {
    ALL_EXPERTS_GPU_RESIDENT_HINT.store(resident, std::sync::atomic::Ordering::Release);
}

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
    propose_dfly2_stochastic_with_mask(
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
        mask_emb_cached,
        None,
        None,
    )
}

/// Probabilistic counterpart of [`propose_dfly2_device_with_mask`]: when
/// `sampling` contains at least one stochastic sequence (`temperature > 0` and
/// `top_k != 1`), drafts `d_j ~ Q_j` over screened candidates and returns
/// compact sparse distributions `Q_j` for lossless Leviathan-Chen verification.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn propose_dfly2_stochastic_with_mask(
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
    sampling: Option<&[SamplingParams]>,
    step_seeds: Option<&[u64]>,
) -> Result<DraftProposal> {
    let bsz = seeds.len();
    if bsz == 0 || max_k == 0 {
        return Ok(DraftProposal {
            tokens: vec![Vec::new(); bsz],
            confidences: vec![Vec::new(); bsz],
            distributions: Vec::new(),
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

    // 1 + 2. Embeddings, slot-0 MTP fusion, and 5 dense MLA + SwiGLU layers.
    //        Piecewise CUDA Graph capture/replay is opt-in (`LK_DFLY_GRAPH=1`) because
    //        `cudaGraphInstantiate` (~180-220 ms) only amortizes over long constant-shape
    //        decodes; `dfly_head_two_steps` (zero-copy mapped host embd) remains active by default.
    let has_any_sparse_host = target_selections
        .iter()
        .any(|layer| layer.iter().take(bsz).any(|v| !v.is_empty()));
    let mut sparse_mask: u32 = 0;
    let mut uniform_sparse_dev = true;
    for i in 0..dfly.num_layers {
        if let Some(layer) = target_selections_device.get(i) {
            let mut n_some = 0usize;
            let mut layer_max_sel = 0usize;
            for (h, _) in layer.iter().take(bsz).flatten() {
                if h.max_sel == 0 {
                    uniform_sparse_dev = false;
                    break;
                }
                if n_some == 0 {
                    layer_max_sel = h.max_sel;
                } else if h.max_sel != layer_max_sel {
                    uniform_sparse_dev = false;
                    break;
                }
                n_some += 1;
            }
            if !uniform_sparse_dev || (n_some != 0 && n_some != bsz) {
                uniform_sparse_dev = false;
                break;
            }
            if n_some == bsz && i < 5 {
                sparse_mask |= 1u32 << i;
            }
        }
    }
    static DFLY_GRAPH_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dfly_graph_on = *DFLY_GRAPH_ENV.get_or_init(|| env_bool("LK_DFLY_GRAPH", false));
    let graph_ok = dfly_graph_on
        && !has_any_sparse_host
        && uniform_sparse_dev
        && bsz <= 8
        && width <= 8
        && max_blocks_per_seq <= 4096;
    let (eff_tables_vec, eff_max_blocks): (Vec<i32>, usize) = if graph_ok {
        let cap = max_blocks_per_seq.max(1).next_power_of_two().max(64);
        let mut padded = vec![0i32; bsz * cap];
        for b in 0..bsz {
            let src_start = b * max_blocks_per_seq;
            let copy_len = max_blocks_per_seq.min(block_tables.len().saturating_sub(src_start));
            if copy_len > 0 {
                padded[b * cap..b * cap + copy_len]
                    .copy_from_slice(&block_tables[src_start..src_start + copy_len]);
            }
        }
        (padded, cap)
    } else {
        (Vec::new(), max_blocks_per_seq)
    };
    let eff_tables: &[i32] = if graph_ok {
        &eff_tables_vec
    } else {
        block_tables
    };
    let max_kv_est = prefix_lens.iter().copied().max().unwrap_or(0).max(0) as usize + width;
    let split_k_tier: u32 = if max_kv_est < 64 {
        0
    } else if max_kv_est < 128 {
        1
    } else if max_kv_est < 256 {
        2
    } else if max_kv_est < 1024 {
        3
    } else {
        4
    };
    let graph_tag: u32 = ((sparse_mask & 0x1f) << 24)
        | ((bsz as u32) << 20)
        | ((width as u32) << 16)
        | (eff_max_blocks.trailing_zeros() << 8)
        | split_k_tier;

    // Positions for every row in the flattened [B, W] block
    let mut block_pos = Vec::with_capacity(bsz * width);
    for &anchor in positions {
        for r in 0..width {
            block_pos.push(anchor + r as u32);
        }
    }
    let gate_ids = vec![0u32; bsz];

    let (graph_hidden, graph_sparse_dev) = be.dfly_graph_begin_sparse(
        graph_tag,
        bsz * width,
        target_hidden,
        target_selections_device,
        graph_ok,
    )?;
    let eff_sel_dev: &[Vec<Option<(SparseSelectionDevice, usize)>>] = graph_sparse_dev
        .as_deref()
        .unwrap_or(target_selections_device);
    let trunk_res: Result<(TensorHandle, TensorHandle, u128, u128)> = (|| {
        let seed_emb = be.embedding(seeds, "token_embd")?; // [B, H]
        let mask_emb = match mask_emb_cached {
            Some(m) => m.clone(),
            None => be.embedding(&[dfly.mask_token_id], "token_embd")?, // [1, H]
        };
        let e_norm = be.rmsnorm(&seed_emb, "dfly.mtp_fusion.enorm", eps)?;
        let h_norm = be.rmsnorm(&graph_hidden, "dfly.mtp_fusion.hnorm", eps)?;
        // Order is strictly [enorm(seed), hnorm(target_hidden)]!
        let eh_in = be.concat_cols(&e_norm, &h_norm)?; // [B, 2H]
        let fused = be.linear(&eh_in, "dfly.mtp_fusion.eh_proj", p)?; // [B, H]
        let gate = be.embedding(&gate_ids, "dfly.mtp_fusion.gate")?; // [B, H]
        let slot0 = be.add(&seed_emb, &be.mul(&fused, &gate)?)?; // [B, H]
        let mut x = be.dfly_build_block(&slot0, &mask_emb, width)?; // [B * W, H]
        let t_fus = if prof { t0.elapsed().as_micros() } else { 0 };

        // 2. Five dense MLA + SwiGLU layers reading target KV read-only
        let tl0 = std::time::Instant::now();
        let layer_names = dfly_layer_names(&dfly.target_kv_layers);
        for (layer_idx, ln) in layer_names.iter().take(dfly.num_layers).enumerate() {
            let h_in = be.rmsnorm(&x, &ln.input_layernorm, eps)?;

            // Attention projections: fuse Q8_0 (q_a + kv_a) separately from Q4_0 (attn_gate)
            // so both hit their respective fused Q8_1 __dp4a paths on CUDA!
            let mut proj = be.linears(&h_in, &[&ln.q_a, &ln.kv_a], p)?;
            let kv_a = proj.pop().unwrap();
            let q_a = proj.pop().unwrap();
            let gate_raw = be.linear(&h_in, &ln.attn_gate, p)?;

            let qr = be.rmsnorm(&q_a, &ln.q_a_norm, eps)?;
            let q = be.linear(&qr, &ln.q_b, p)?;
            let q = be.rope_tail(&q, &block_pos, heads, key_mla, rope, theta)?;

            let k_block =
                be.hy4_kv_norm_rope(&kv_a, &ln.kv_a_norm, &block_pos, kv_lora, rope, theta, eps)?; // [B*W, 576]

            let sel_slice = target_selections.get(layer_idx).map(|v| v.as_slice());
            let sel_dev_slice = eff_sel_dev.get(layer_idx).map(|v| v.as_slice());
            let attn = be.dfly_mla_block_device(
                &q,
                &k_block,
                &ln.target_kv,
                &ln.attn_k_b,
                &ln.attn_v_b,
                &ln.attn_sinks,
                prefix_lens,
                eff_tables,
                eff_max_blocks,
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
            let o = be.linear(&attn, &ln.attn_output, p)?;
            let o = be.rmsnorm(&o, &ln.post_proj_norm, eps)?;
            x = be.add(&x, &o)?;

            // Dense SwiGLU MLP (no post_ffw_norm in DFly2)
            let mh = be.rmsnorm(&x, &ln.post_attention_layernorm, eps)?;
            let mut mlp = be.linears(&mh, &[&ln.mlp_gate, &ln.mlp_up], p)?;
            let mu = mlp.pop().unwrap();
            let mg = mlp.pop().unwrap();
            let mo = be.linear(&be.silu_mul(&mg, &mu)?, &ln.mlp_down, p)?;
            x = be.add(&x, &mo)?;
        }
        let state = be.rmsnorm(&x, "dfly.final_norm", eps)?; // [B * W, H]
        let t_layers = if prof { tl0.elapsed().as_micros() } else { 0 };
        Ok((seed_emb, state, t_fus, t_layers))
    })();
    be.dfly_graph_end(trunk_res.is_ok())?;
    let (seed_emb, state, t_fus, t_layers) = trunk_res?;

    // 3. Sequential hidden_correction + confidence_head + target lm_head over slots 1..=max_k.
    //    Compact active sequences after each confidence gate so stopped sequences
    //    do not waste hc / confidence / 120k-vocab lm_head work on later draft slots.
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
    let cum_floor = if is_stochastic { 0.035f32 } else { 0.08f32 };

    let th0 = std::time::Instant::now();
    let has_conf = be.has_weight("dfly.conf.proj") && be.has_weight("dfly.conf.bias");
    let mut prev_emb = seed_emb;
    let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut confidences: Vec<Vec<f32>> = vec![Vec::with_capacity(max_k); bsz];
    let mut distributions: Vec<Vec<DraftSparseDist>> = if is_stochastic {
        vec![Vec::with_capacity(max_k); bsz]
    } else {
        Vec::new()
    };
    let mut active_idx: Vec<usize> = (0..bsz).collect();
    let mut cum_prob = vec![1.0f32; bsz];
    let mut start_step = 0usize;

    let seed_for = |b: usize, step: usize| -> u64 {
        step_seeds
            .and_then(|ss| ss.get(b * max_k + step).copied())
            .unwrap_or(((b as u64 + 1) << 32) ^ (step as u64 + 1) ^ 0x9E37_79B9_7F4A_7C15)
    };

    // Fast batched 2-step GPU head (steps 0 and 1 back-to-back with device-side
    // Q8_0 embedding lookup from step-0 keys, 1 single stream sync total!).
    // Both step 0 and step 1 GPU work is already paid by the time this returns, so
    // only apply the confidence floor here and let post-draft `DraftPolicy::choose_k`
    // decide the final verify length without double-counting draft cost.
    if max_k >= 2 && has_conf {
        if is_stochastic {
            let sp = sampling.unwrap();
            let s0: Vec<u64> = (0..bsz).map(|b| seed_for(b, 0)).collect();
            let s1: Vec<u64> = (0..bsz).map(|b| seed_for(b, 1)).collect();
            if let Some((probs0, ids0, mut dists0, probs1, ids1, mut dists1)) = be
                .dfly_head_two_steps_sampled(
                    &state,
                    &prev_emb,
                    bsz,
                    width,
                    eps,
                    "token_embd",
                    "output",
                    sp,
                    &s0,
                    &s1,
                    p,
                )?
            {
                let mut next_active_0 = Vec::with_capacity(bsz);
                for b in 0..bsz {
                    let prob = probs0[b];
                    cum_prob[b] *= prob;
                    let min_p = eff_conf_threshold * 0.5;
                    if !(eff_conf_threshold > 0.0 && prob < min_p) {
                        tokens[b].push(ids0[b]);
                        confidences[b].push(prob);
                        distributions[b].push(std::mem::take(&mut dists0[b]));
                        next_active_0.push(b);
                    }
                }
                let mut next_active_1 = Vec::with_capacity(next_active_0.len());
                let mut step1_ids = Vec::with_capacity(next_active_0.len());
                for &b in &next_active_0 {
                    let prob = probs1[b];
                    cum_prob[b] *= prob;
                    if !(eff_conf_threshold > 0.0
                        && (prob < eff_conf_threshold || cum_prob[b] < cum_floor))
                    {
                        tokens[b].push(ids1[b]);
                        confidences[b].push(prob);
                        distributions[b].push(std::mem::take(&mut dists1[b]));
                        next_active_1.push(b);
                        step1_ids.push(ids1[b]);
                    }
                }
                active_idx = next_active_1;
                start_step = 2;
                if start_step < max_k && !active_idx.is_empty() {
                    prev_emb = be.embedding(&step1_ids, "token_embd")?;
                }
            }
        } else {
            let n_chained = std::env::var("LK_DFLY_HEAD_STEPS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|n| n.clamp(2, 5))
                .unwrap_or_else(|| {
                    if early_stop.is_none() && eff_conf_threshold <= 0.30 {
                        max_k.min(4)
                    } else {
                        2
                    }
                })
                .min(max_k)
                .min(5);
            if let Some((probs_all, ids_all)) = be.dfly_head_n_steps(
                &state,
                &prev_emb,
                bsz,
                width,
                n_chained,
                eps,
                "token_embd",
                "output",
                p,
            )? {
                let mut cur_active: Vec<usize> = (0..bsz).collect();
                for s in 0..n_chained {
                    let mut next_active = Vec::with_capacity(cur_active.len());
                    let min_p = if s == 0 {
                        eff_conf_threshold * 0.5
                    } else {
                        eff_conf_threshold
                    };
                    for &b in &cur_active {
                        let prob = probs_all[s][b];
                        cum_prob[b] *= prob;
                        if !(eff_conf_threshold > 0.0
                            && (prob < min_p || (s > 0 && cum_prob[b] < cum_floor)))
                        {
                            tokens[b].push(ids_all[s][b]);
                            confidences[b].push(prob);
                            next_active.push(b);
                        }
                    }
                    cur_active = next_active;
                    if cur_active.is_empty() {
                        break;
                    }
                }
                active_idx = cur_active;
                start_step = n_chained;
                if start_step < max_k && !active_idx.is_empty() {
                    let last_ids: Vec<u32> = active_idx
                        .iter()
                        .map(|&b| ids_all[n_chained - 1][b])
                        .collect();
                    prev_emb = be.embedding(&last_ids, "token_embd")?;
                }
            } else if let Some((probs0, ids0, probs1, ids1)) = be.dfly_head_two_steps(
                &state,
                &prev_emb,
                bsz,
                width,
                eps,
                "token_embd",
                "output",
                p,
            )? {
                let mut next_active_0 = Vec::with_capacity(bsz);
                for b in 0..bsz {
                    let prob = probs0[b];
                    cum_prob[b] *= prob;
                    let min_p = eff_conf_threshold * 0.5;
                    if !(eff_conf_threshold > 0.0 && prob < min_p) {
                        tokens[b].push(ids0[b]);
                        confidences[b].push(prob);
                        next_active_0.push(b);
                    }
                }
                let mut next_active_1 = Vec::with_capacity(next_active_0.len());
                let mut step1_ids = Vec::with_capacity(next_active_0.len());
                for &b in &next_active_0 {
                    let prob = probs1[b];
                    cum_prob[b] *= prob;
                    if !(eff_conf_threshold > 0.0
                        && (prob < eff_conf_threshold || cum_prob[b] < cum_floor))
                    {
                        tokens[b].push(ids1[b]);
                        confidences[b].push(prob);
                        next_active_1.push(b);
                        step1_ids.push(ids1[b]);
                    }
                }
                active_idx = next_active_1;
                start_step = 2;
                if start_step < max_k && !active_idx.is_empty() {
                    prev_emb = be.embedding(&step1_ids, "token_embd")?;
                }
            }
        }
    }

    for step in start_step..max_k {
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

        if is_stochastic {
            let sp = sampling.unwrap();
            let active_params: Vec<SamplingParams> =
                active_idx.iter().map(|&b| sp[b].clone()).collect();
            let active_seeds: Vec<u64> = active_idx.iter().map(|&b| seed_for(b, step)).collect();
            let fused_head = if has_conf && (step <= 1 || n_act >= 2) {
                be.dfly_conf_and_sample(
                    &corrected,
                    "dfly.conf.proj",
                    "dfly.conf.bias",
                    "output",
                    &active_params,
                    &active_seeds,
                    p,
                )?
            } else {
                None
            };
            #[allow(clippy::type_complexity)]
            let (probs, prefetched): (
                Vec<f32>,
                Option<(Vec<u32>, Vec<DraftSparseDist>)>,
            ) = match fused_head {
                Some((probs, ids, dists)) => (probs, Some((ids, dists))),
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
                let min_p = if step == 0 {
                    eff_conf_threshold * 0.5
                } else {
                    eff_conf_threshold
                };
                let policy_stop = prefetched.is_none()
                    && bsz == 1
                    && b == 0
                    && early_stop.is_some_and(|f| f(&confidences[0], prob));
                if !(policy_stop
                    || (eff_conf_threshold > 0.0
                        && (prob < min_p || (step > 0 && cum_prob[b] < cum_floor))))
                {
                    next_active.push(b);
                    kept_local.push(local_i as u32);
                    kept_probs.push(prob);
                }
            }
            if next_active.is_empty() {
                break;
            }
            let (step_ids, step_dists) = if let Some((all_ids, mut all_dists)) = prefetched {
                let s_ids: Vec<u32> = kept_local.iter().map(|&li| all_ids[li as usize]).collect();
                let s_dists: Vec<DraftSparseDist> = kept_local
                    .iter()
                    .map(|&li| std::mem::take(&mut all_dists[li as usize]))
                    .collect();
                (s_ids, s_dists)
            } else {
                let corrected_kept = if kept_local.len() == n_act {
                    corrected
                } else {
                    be.gather_rows(&corrected, &kept_local)?
                };
                let kept_params: Vec<SamplingParams> = kept_local
                    .iter()
                    .map(|&li| active_params[li as usize].clone())
                    .collect();
                let kept_seeds: Vec<u64> = kept_local
                    .iter()
                    .map(|&li| active_seeds[li as usize])
                    .collect();
                be.sample_linear_screened(&corrected_kept, "output", &kept_params, &kept_seeds, p)?
            };
            for ((k, &b), dist) in next_active.iter().enumerate().zip(step_dists) {
                tokens[b].push(step_ids[k]);
                confidences[b].push(kept_probs[k]);
                distributions[b].push(dist);
            }
            active_idx = next_active;
            if step + 1 < max_k {
                prev_emb = be.embedding(&step_ids, "token_embd")?;
            }
            continue;
        }

        // Greedy path: unchanged semantics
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
            let min_p = if step == 0 {
                eff_conf_threshold * 0.5
            } else {
                eff_conf_threshold
            };
            let policy_stop = prefetched_ids.is_none()
                && bsz == 1
                && b == 0
                && early_stop.is_some_and(|f| f(&confidences[0], prob));
            if !(policy_stop
                || (eff_conf_threshold > 0.0
                    && (prob < min_p || (step > 0 && cum_prob[b] < cum_floor))))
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
            "[dfly2 B={bsz} W={width} stoch={is_stochastic}] total={:.2}ms | fusion={:.2}ms layers={:.2}ms head={:.2}ms | drafted={:?} confs={:?}",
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
        distributions,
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
    /// Optional explicit override for GPU-resident MoE cost curve (`LK_DRAFT_GPU_COST` or tests);
    /// when `None`, dynamically tracks `ALL_EXPERTS_GPU_RESIDENT_HINT`.
    gpu_resident_override: Option<bool>,
    /// Curve mode currently baked into unseen entries of `cost_ms`.
    applied_gpu_resident: bool,
    /// True when drafting with a parallel 1-pass block drafter (e.g. DeepSeek-V4.1 DSpark).
    block_drafter: bool,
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
    /// Calibrated prior round-cost multiplier shape when 100% of routed MoE experts
    /// reside in local/peer GPU VRAM (zero CPU MoE / PCIe expert misses).
    const PRIOR_SHAPE_GPU_RESIDENT: [f64; 9] = [1.0, 1.0, 1.04, 1.08, 1.12, 1.16, 1.20, 1.25, 1.30];
    /// Calibrated prior round-cost multiplier shape for parallel 1-pass block drafters
    /// on host-offloaded DeepSeek-V4.1 STQ tiers (fitted to measured server points:
    /// w=1 -> 43ms, w=3.6 -> 95ms, w=5.7 -> 145ms).
    const PRIOR_SHAPE_BLOCK_DRAFTER: [f64; 9] =
        [1.0, 1.0, 1.22, 1.40, 1.58, 1.78, 2.00, 2.24, 2.50];

    pub fn new() -> Self {
        let mut bin_ok = [0.0; 9];
        let bin_n = [4.0; 9];
        for i in 0..9 {
            bin_ok[i] = Self::BIN_CENTERS[i] * bin_n[i];
        }
        let gpu_resident_override = std::env::var("LK_DRAFT_GPU_COST")
            .ok()
            .and_then(|v| parse_env_bool(&v));
        let use_gpu = gpu_resident_override.unwrap_or_else(|| {
            ALL_EXPERTS_GPU_RESIDENT_HINT.load(std::sync::atomic::Ordering::Acquire)
        });
        let shape = if use_gpu {
            &Self::PRIOR_SHAPE_GPU_RESIDENT
        } else {
            &Self::PRIOR_SHAPE
        };
        let base_ms = 32.0;
        let mut cost_ms = [base_ms; 9];
        for (c, &s) in cost_ms.iter_mut().zip(shape.iter()).skip(1) {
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
            gpu_resident_override,
            applied_gpu_resident: use_gpu,
            block_drafter: false,
        }
    }

    /// Select the parallel 1-pass block-drafter round-cost prior curve (e.g. DSpark).
    pub fn with_block_drafter(mut self, enabled: bool) -> Self {
        self.block_drafter = enabled;
        let base = self.anchor_base_ms();
        let shape = *self.prior_shape();
        for w in 1..=8 {
            if self.cost_seen[w] == 0 {
                self.cost_ms[w] = base * shape[w];
            }
        }
        self
    }

    #[inline]
    fn is_gpu_resident(&self) -> bool {
        self.gpu_resident_override.unwrap_or_else(|| {
            ALL_EXPERTS_GPU_RESIDENT_HINT.load(std::sync::atomic::Ordering::Acquire)
        })
    }

    #[inline]
    fn prior_shape(&self) -> &[f64; 9] {
        if self.is_gpu_resident() {
            &Self::PRIOR_SHAPE_GPU_RESIDENT
        } else if self.block_drafter {
            &Self::PRIOR_SHAPE_BLOCK_DRAFTER
        } else {
            &Self::PRIOR_SHAPE
        }
    }

    #[inline]
    fn effective_cost_ms(&self, w: usize) -> f64 {
        if self.cost_seen[w] == 0 {
            self.anchor_base_ms() * self.prior_shape()[w]
        } else {
            self.cost_ms[w]
        }
    }

    /// Switch the round-cost prior curve between CPU-offload and 100% GPU-resident MoE.
    pub fn set_all_experts_gpu_resident(&mut self, resident: bool) {
        self.gpu_resident_override = Some(resident);
        self.applied_gpu_resident = resident;
        let base = self.anchor_base_ms();
        let shape = *self.prior_shape();
        for w in 1..=8 {
            if self.cost_seen[w] == 0 {
                self.cost_ms[w] = base * shape[w];
            }
        }
        if resident {
            for j in 2..=8 {
                if self.cost_seen[j - 1] > 0 {
                    let cap = self.cost_ms[j - 1] * (shape[j] / shape[j - 1]) * 1.22;
                    if self.cost_ms[j] > cap {
                        self.cost_ms[j] = cap;
                    }
                }
            }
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
        let k0_cost = if self.block_drafter {
            (self.effective_cost_ms(2) * 0.92).max(self.effective_cost_ms(1))
        } else {
            self.effective_cost_ms(1)
        };
        let mut best_tps = 1.0 / k0_cost.max(1.0);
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
            let tps = exp_tok / self.effective_cost_ms(w).max(1.0);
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
        let warmup_rounds = if self.block_drafter && !self.is_gpu_resident() {
            3
        } else {
            12
        };
        if self.rounds < warmup_rounds || self.rounds.is_multiple_of(16) {
            return cap;
        }
        // Use high-but-realistic confidence (0.95) rather than 0.999 so stochastic
        // workloads with lower empirical top-bin acceptance shrink DFly2 width promptly.
        let high_rate = self.empirical_rate(0.95);
        let mut best_tps = 1.0 / self.effective_cost_ms(1).max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        let mut max_useful = 1usize;
        for k in 1..=cap {
            prod *= high_rate;
            exp_tok += prod;
            let tps = exp_tok / self.effective_cost_ms(k + 1).max(1.0);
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
        let mut best_tps = 1.0 / self.effective_cost_ms(1).max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        for (i, &c) in prev_confs.iter().enumerate() {
            prod *= self.empirical_rate(c);
            exp_tok += prod;
            let tps = exp_tok / self.effective_cost_ms(i + 2).max(1.0);
            if tps > best_tps {
                best_tps = tps;
            }
        }
        // Evaluate adding `next_conf` plus optimistic future tokens (max bin rate).
        let max_rate = self.empirical_rate(0.999);
        let mut opt_prod = prod * self.empirical_rate(next_conf);
        let mut opt_exp = exp_tok + opt_prod;
        if opt_exp / self.effective_cost_ms(cur_k + 2).max(1.0) > best_tps {
            return true;
        }
        for j in (cur_k + 1)..cap {
            opt_prod *= max_rate;
            opt_exp += opt_prod;
            if opt_exp / self.effective_cost_ms(j + 2).max(1.0) > best_tps {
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
        let k0_cost = if self.block_drafter {
            (self.effective_cost_ms(2) * 0.92).max(self.effective_cost_ms(1))
        } else {
            self.effective_cost_ms(1)
        };
        let mut best_tps = 1.0 / k0_cost.max(1.0);
        let mut exp_tok = 1.0;
        let mut prod = 1.0;
        for (i, &c) in confs.iter().enumerate().take(max_k) {
            prod *= self.empirical_rate(c);
            exp_tok += prod;
            let w = i + 2; // window = 1 + (i + 1)
            let tps = exp_tok / self.effective_cost_ms(w).max(1.0);
            if tps > best_tps {
                best_tps = tps;
                best_k = i + 1;
            }
        }
        best_k
    }

    /// Estimate the baseline `T=1` cost anchored to our most recently observed windows.
    /// Prefers fresh windows (`<= 24` rounds old) so stale cold-cache observations on
    /// larger windows never drag the baseline upward after warmup.
    fn anchor_base_ms(&self) -> f64 {
        let shape = self.prior_shape();
        let mut fresh_sum = 0.0;
        let mut fresh_wt = 0.0;
        let mut all_sum = 0.0;
        let mut all_wt = 0.0;
        for w in 1..=8 {
            if self.cost_seen[w] > 0 {
                let age = self.rounds.saturating_sub(self.last_seen_round[w]);
                let recency = if self.block_drafter {
                    1.0 / (1.0 + age as f64)
                } else {
                    1.0
                };
                let weight = ((self.cost_seen[w].min(8)) as f64) * recency;
                let norm = self.cost_ms[w] / shape[w];
                all_sum += norm * weight;
                all_wt += weight;
                if age <= 24 {
                    fresh_sum += norm * weight;
                    fresh_wt += weight;
                }
            }
        }
        if fresh_wt > 0.0 {
            fresh_sum / fresh_wt
        } else if all_wt > 0.0 {
            all_sum / all_wt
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
            let shape = *self.prior_shape();
            let any_seen = self.cost_seen.iter().any(|&c| c > 0);
            if self.cost_seen[w] == 0 {
                // Cold-spike protection: once we already have a hardware timescale
                // observation (`any_seen`), guard a newly-probed window `w` against
                // a >1.8x cold-cache spike. On the very first observation (`!any_seen`),
                // lock directly onto the machine's true round timescale (e.g. ~250ms on
                // host-offloaded DeepSeek-V4.1 vs ~26ms on Hy4-flash).
                let prior_w = self.anchor_base_ms() * shape[w];
                if !any_seen {
                    let base = round_ms / shape[w];
                    for j in 1..=8 {
                        self.cost_ms[j] = base * shape[j];
                    }
                } else if round_ms > prior_w * 1.8 {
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

            // Common-mode upward baseline drift tracking (e.g. context growing past
            // sparse-indexer activation): when a larger window `w` has at least two
            // observations showing a >18% higher normalized baseline than older
            // smaller windows `j < w`, gently pull stale lower windows upward so
            // periodic probes do not artificially inflate `cost_ms[w] / cost_ms[2]`.
            if self.cost_seen[w] >= 2 {
                let obs_norm = self.cost_ms[w] / shape[w];
                for j in 1..w {
                    if self.cost_seen[j] > 0
                        && self.rounds.saturating_sub(self.last_seen_round[j]) >= 6
                    {
                        let norm_j = self.cost_ms[j] / shape[j];
                        if obs_norm > norm_j * 1.18 {
                            let target_j = obs_norm * shape[j];
                            self.cost_ms[j] = self.cost_ms[j] * 0.80 + target_j * 0.20;
                        }
                    }
                }
            }
            // Symmetric downward baseline drift tracking (e.g. cold expert tier /
            // cold Engram warming up): when any warm window `w` has enough
            // observations showing a >=10% lower normalized baseline than
            // stale windows `j != w`, pull stale `cost_ms[j]` downward so cold
            // startup latency cannot distort relative window costs.
            let down_trigger = self.cost_seen[w] >= 2
                || (self.block_drafter && self.cost_seen[w] >= 1 && self.rounds >= 8);
            if down_trigger {
                let obs_norm = self.cost_ms[w] / shape[w];
                for j in 1..=8 {
                    if j == w {
                        continue;
                    }
                    if self.cost_seen[j] > 0
                        && self.rounds.saturating_sub(self.last_seen_round[j]) >= 2
                    {
                        let norm_j = self.cost_ms[j] / shape[j];
                        if obs_norm < norm_j * 0.90 {
                            let target_j = obs_norm * shape[j];
                            self.cost_ms[j] = self.cost_ms[j] * 0.60 + target_j * 0.40;
                        }
                    }
                }
            }

            if self.block_drafter && w >= 2 {
                for j in (w + 1)..=8 {
                    if self.cost_seen[j] > 0 && self.last_seen_round[w] >= self.last_seen_round[j] {
                        let cap = self.cost_ms[w] * (shape[j] / shape[w]) * 1.03;
                        if self.cost_ms[j] > cap {
                            self.cost_ms[j] = cap;
                        }
                    }
                }
            }

            // Keep unobserved windows aligned with the live hardware scale and
            // gently decay stale windows (> 24 rounds unused) back toward the
            // anchor curve so a transient spike can never permanently lock out a window.
            let base = self.anchor_base_ms();
            self.applied_gpu_resident = self.is_gpu_resident();
            for j in 1..=8 {
                let target = base * shape[j];
                if self.cost_seen[j] == 0 {
                    self.cost_ms[j] = target;
                } else if j != w && self.rounds.saturating_sub(self.last_seen_round[j]) > 24 {
                    self.cost_ms[j] = self.cost_ms[j] * 0.95 + target * 0.05;
                }
            }
            // Anchor-relative non-compounding cap: prevents cold-start / transient
            // spikes on stale larger windows from compounding `stale_slack^(j-w)`
            // across multiple steps and locking out `w >= 3`.
            let stale_slack = if self.block_drafter {
                1.03
            } else if self.is_gpu_resident() {
                1.08
            } else {
                1.16
            };
            let live_slack = if self.is_gpu_resident() { 1.22 } else { 1.28 };
            let cur_norm = self.cost_ms[w] / shape[w];
            for j in 2..=8 {
                if j > w && self.last_seen_round[j] < self.last_seen_round[w] {
                    let cap = cur_norm * shape[j] * stale_slack;
                    if self.cost_ms[j] > cap {
                        self.cost_ms[j] = cap;
                    }
                } else if self.cost_seen[j - 1] > 0 {
                    let cap = base * shape[j] * live_slack;
                    if self.cost_ms[j] > cap {
                        self.cost_ms[j] = cap;
                    }
                }
            }
            // For parallel 1-pass block drafters, anchor unobserved smaller windows `j < w`
            // directly from `cost_ms[w]` so stale cold-startup costs never push `cost_ms[w]`
            // upward through the non-decreasing enforcement loop.
            if self.block_drafter && w >= 2 {
                let w_norm = self.cost_ms[w] / shape[w];
                for j in 1..w {
                    if self.cost_seen[j] == 0 {
                        let cap = w_norm * shape[j];
                        if self.cost_ms[j] > cap {
                            self.cost_ms[j] = cap;
                        }
                    }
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
        p.cost_seen[5] = 1;
        p.cost_ms[6] = 250.0;
        p.cost_seen[6] = 1;
        p.rounds = 17; // non-probe round
        let eff = p.effective_max_k(5);
        assert!(eff <= 3, "expected effective_max_k <= 3, got {eff}");
    }

    #[test]
    fn draft_policy_recovers_from_cold_engram_lockout() {
        let mut p = DraftPolicy::new();
        // Simulate 12 cold-Engram rounds across w = 3..=6 at 70 ms/round.
        for _ in 0..3 {
            p.observe(&[0.60, 0.58], 1, 70.0);
            p.observe(&[0.60, 0.58, 0.55], 2, 70.0);
            p.observe(&[0.60, 0.58, 0.55, 0.52], 2, 70.0);
            p.observe(&[0.60, 0.58, 0.55, 0.52, 0.51], 3, 70.0);
        }
        // Now Engram warms up and w = 2 runs at 21.4 ms/round.
        for _ in 0..15 {
            p.observe(&[0.60], 1, 21.4);
        }
        assert!(
            p.can_beat_prefix(&[0.58], 0.56, 5),
            "warm w=2 must not lock out w>=3 via stale cold-Engram costs (cost_ms={:?})",
            p.cost_ms
        );
        let pick = p.choose_k(&[0.60, 0.58, 0.55, 0.52]);
        assert!(
            pick >= 2,
            "expected pick >= 2 after warmup recovery, got {pick} (cost_ms={:?})",
            p.cost_ms
        );
    }

    #[test]
    fn draft_policy_gpu_resident_sustains_multi_draft_in_think_prose() {
        let mut gpu_p = DraftPolicy::new();
        gpu_p.set_all_experts_gpu_resident(true);
        let mut cpu_p = DraftPolicy::new();

        // Calibrate moderate Think-phase acceptance (~52%) in bin [0.50, 0.70)
        // with warm GPU-resident vs CPU-offload window latencies.
        for i in 0..12 {
            let acc1 = usize::from(i % 2 == 0);
            gpu_p.observe(&[0.62], acc1, 21.4);
            cpu_p.observe(&[0.62], acc1, 21.4);
        }
        for _ in 0..6 {
            gpu_p.observe(&[0.62, 0.58, 0.55], 1, 23.0);
            cpu_p.observe(&[0.62, 0.58, 0.55], 1, 27.0);
        }

        let think_confs = [0.62, 0.58, 0.55, 0.52];
        let gpu_k = gpu_p.choose_k(&think_confs);
        let cpu_k = cpu_p.choose_k(&think_confs);
        assert!(
            gpu_k >= 3,
            "full-VRAM DraftPolicy should sustain >=3 drafts in Think prose, got {gpu_k} (cost_ms={:?})",
            gpu_p.cost_ms
        );
        assert!(
            cpu_k <= 2,
            "CPU-offload DraftPolicy should stay conservative at <=2 drafts, got {cpu_k} (cost_ms={:?})",
            cpu_p.cost_ms
        );
    }

    #[test]
    fn draft_policy_tracks_context_growth_baseline_drift() {
        let mut p = DraftPolicy::new();
        // Short-context phase: w=2 trained at 33.0 ms/round with high-confidence prose.
        for _ in 0..16 {
            p.observe(&[0.85], 1, 33.0);
        }
        // Context grows past sparse-indexer boundary (~44-48 ms baseline); periodic
        // full-width probes observe w=5 while w=2 still reflects short-context latency.
        p.rounds = 24;
        p.observe(&[0.85, 0.82, 0.78, 0.75], 3, 48.0);
        p.rounds = 40;
        p.observe(&[0.85, 0.82, 0.78, 0.75], 3, 46.0);
        p.rounds = 41; // non-probe round
        let pick = p.choose_k(&[0.92, 0.88, 0.84, 0.80]);
        assert!(
            pick >= 3,
            "context-growth probe must not lock out w>=4, got pick={pick} (cost_ms={:?})",
            p.cost_ms
        );
        let eff = p.effective_max_k(5);
        assert!(
            eff >= 3,
            "context-growth probe must not collapse effective_max_k, got eff={eff} (cost_ms={:?})",
            p.cost_ms
        );
    }

    #[test]
    fn draft_policy_recovers_from_cold_tier_warmup_at_normal_temp() {
        let mut p = DraftPolicy::new();
        // Phase 1: 16 cold-tier slow rounds (~45 ms/round) across w=2..5 at moderate acceptance.
        for i in 0..16 {
            let acc = usize::from(i % 2 == 0);
            match i % 4 {
                0 => p.observe(&[0.65], acc, 45.0),
                1 => p.observe(&[0.65, 0.62], acc, 45.5),
                2 => p.observe(&[0.65, 0.62, 0.58], acc + 1, 46.0),
                _ => p.observe(&[0.65, 0.62, 0.58, 0.55], acc + 1, 46.5),
            }
        }
        let cold_w2 = p.cost_ms[2];
        // Phase 2: Expert tier warms up; w=3..4 run fast (~16 ms/round) with 2..3 committed tokens.
        for i in 0..24 {
            if i % 2 == 0 {
                p.observe(&[0.72, 0.66], 1, 16.0);
            } else {
                p.observe(&[0.72, 0.66, 0.62], 2, 16.8);
            }
        }
        assert!(
            p.cost_ms[2] < cold_w2 * 0.65,
            "w=2 baseline must drift downward during warm multi-draft phase: cold={cold_w2:.1}ms now={:.1}ms",
            p.cost_ms[2]
        );
        let eff = p.effective_max_k(5);
        assert!(
            eff >= 3,
            "warm normal-temp phase must not lock out drafting: effective_max_k={eff} (cost_ms={:?})",
            p.cost_ms
        );
        let pick = p.choose_k(&[0.72, 0.66, 0.62, 0.58]);
        assert!(
            pick >= 2,
            "warm normal-temp phase must pick k >= 2, got {pick} (cost_ms={:?})",
            p.cost_ms
        );
    }

    #[test]
    fn draft_policy_block_drafter_recovers_from_cold_warmup() {
        let mut p = DraftPolicy::new().with_block_drafter(true);
        // Simulate cold Tier-1 startup rounds at w=5 (~180 ms/round).
        for _ in 0..4 {
            p.observe(&[0.62, 0.58, 0.55, 0.52], 2, 180.0);
        }
        let cold_w5 = p.cost_ms[5];
        // Once Tier-1 warms up, smaller window w=3 drops to ~86 ms/round.
        p.rounds = 10;
        p.observe(&[0.62, 0.58], 1, 86.0);
        assert!(
            p.cost_ms[5] < cold_w5 * 0.70,
            "block drafter w=5 must recover immediately from cold startup: cold={cold_w5:.1}ms now={:.1}ms",
            p.cost_ms[5]
        );
        // Moderate stochastic confidence trims low-return tail tokens 3-4 on host-offloaded STQ.
        let pick_mod = p.choose_k(&[0.65, 0.60, 0.52, 0.45]);
        assert!(
            (1..=3).contains(&pick_mod),
            "block drafter must trim moderate stochastic tail, got {pick_mod} (cost_ms={:?})",
            p.cost_ms
        );
        // High confidence still unlocks longer draft blocks.
        let pick_hi = p.choose_k(&[0.92, 0.90, 0.88, 0.85]);
        assert!(
            pick_hi >= 3,
            "block drafter must keep k >= 3 on high confidence, got {pick_hi} (cost_ms={:?})",
            p.cost_ms
        );
    }
}
