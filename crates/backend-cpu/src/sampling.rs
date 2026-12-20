//! Sampling on the CPU (greedy, top-k, top-p). Shared by all backends that
//! do not implement sampling on-device.

use engine_core::{DraftSparseDist, SamplingParams, SpecVerifyRowOut, SpecVerifyRowSpec};

#[inline]
pub fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Sample one token id from `row`.
///
/// Exact order: `top_k` (if > 0, floored by `min_k`) -> temperature scaling ->
/// `min_p` relative threshold (if > 0, floored by `min_k`) -> `top_p` nucleus
/// truncation (if < 1.0, floored by `min_k`) -> multinomial draw.
pub fn sample(row: &[f32], params: &SamplingParams, rng: &mut SmallRng) -> u32 {
    if row.is_empty() {
        return 0;
    }
    if params.is_greedy() || (params.top_k == 1 && params.min_k <= 1) {
        return argmax(row);
    }
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;

    // Fast path: pure temperature + top_p without sorting the entire vocab.
    if params.top_k == 0
        && params.top_p < 1.0
        && params.min_p <= 0.0
        && params.min_k <= 1
        && row.len() > 2048
    {
        let max = row
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return 0;
        }
        let mut total_mass = 0.0f64;
        for &v in row {
            if !v.is_finite() {
                continue;
            }
            let dz = (max - v) * inv_t;
            if dz < 80.0 {
                total_mass += (-dz).exp() as f64;
            }
        }
        if !total_mass.is_finite() || total_mass <= 0.0 {
            return 0;
        }
        // Any token with p_i >= 1/2048: by pigeonhole, at most 2048 tokens qualify.
        // If their mass already covers `top_p`, sorting only them is 100% exact.
        let cutoff = total_mass / 2048.0;
        let mut cands: Vec<(usize, f32, f32)> = Vec::with_capacity(256);
        let mut kept_mass = 0.0f64;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let dz = (max - v) * inv_t;
            if dz < 80.0 {
                let w = (-dz).exp();
                if (w as f64) >= cutoff {
                    cands.push((i, v, w));
                    kept_mass += w as f64;
                }
            }
        }
        if kept_mass >= (params.top_p as f64) * total_mass * (1.0 + 1e-6) && !cands.is_empty() {
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut cum = 0.0f64;
            let mut keep = cands.len();
            for (i, &(_, _, w)) in cands.iter().enumerate() {
                cum += w as f64;
                if cum / total_mass > params.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
            let r = (rng.next_f32() as f64) * cum;
            let mut acc = 0.0f64;
            for &(idx, _, w) in &cands[..keep] {
                acc += w as f64;
                if acc >= r {
                    return idx as u32;
                }
            }
            return cands[keep - 1].0 as u32;
        }
    }

    let mut candidates: Vec<(usize, f32)> = row
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    if candidates.is_empty() {
        return 0;
    }
    let min_keep = params.min_k.max(1).min(candidates.len());
    let eff_top_k = if params.top_k > 0 {
        params.top_k.max(min_keep)
    } else {
        0
    };
    if eff_top_k > 0 && eff_top_k < candidates.len() {
        // partial sort: keep the k largest
        candidates.select_nth_unstable_by(eff_top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(eff_top_k);
    }
    if params.min_p > 0.0 || params.top_p < 1.0 {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max = candidates[0].1;
        let mut weights: Vec<f32> = candidates
            .iter()
            .map(|(_, v)| ((v - max) * inv_t).exp())
            .collect();
        if params.min_p > 0.0 {
            let keep_min_p = weights
                .iter()
                .take_while(|&&w| w >= params.min_p)
                .count()
                .max(min_keep)
                .min(candidates.len());
            candidates.truncate(keep_min_p);
            weights.truncate(keep_min_p);
        }
        let total: f64 = weights.iter().map(|&w| w as f64).sum();
        if !total.is_finite() || total <= 0.0 {
            return candidates[0].0 as u32;
        }
        let (keep, cum) = if params.top_p < 1.0 {
            let mut c = 0.0f64;
            let mut k = candidates.len();
            for (i, &w) in weights.iter().enumerate() {
                c += w as f64;
                if i + 1 >= min_keep && c / total > params.top_p as f64 {
                    k = i + 1;
                    break;
                }
            }
            (k, c)
        } else {
            (candidates.len(), total)
        };
        let r = (rng.next_f32() as f64) * cum;
        let mut acc = 0.0f64;
        for (&(idx, _), &w) in candidates[..keep].iter().zip(&weights[..keep]) {
            acc += w as f64;
            if acc >= r {
                return idx as u32;
            }
        }
        return candidates[keep - 1].0 as u32;
    }
    let max = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = candidates
        .iter()
        .map(|(_, v)| ((v - max) * inv_t).exp())
        .collect();
    let sum: f64 = weights.iter().map(|&w| w as f64).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return candidates[0].0 as u32;
    }
    let r = (rng.next_f32() as f64) * sum;
    let mut acc = 0.0f64;
    for (&(idx, _), &w) in candidates.iter().zip(&weights) {
        acc += w as f64;
        if acc >= r {
            return idx as u32;
        }
    }
    candidates[candidates.len() - 1].0 as u32
}

/// xorshift64* generator: tiny, seedable, good enough for sampling.
pub struct SmallRng {
    state: u64,
}

impl SmallRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    pub fn seed_from_entropy() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E3779B97F4A7C15)
            | 1
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Compute the exact target distribution `P` matching [`sample`]'s order
/// (`top_k` -> `temperature` -> `top_p`, tie-breaking `(logit DESC, id ASC)`).
fn target_distribution(row: &[f32], params: &SamplingParams) -> Vec<(u32, f64)> {
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    if params.top_k == 0
        && params.top_p < 1.0
        && params.min_p <= 0.0
        && params.min_k <= 1
        && row.len() > 2048
    {
        let max = row
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return vec![(0, 1.0)];
        }
        let mut total_mass = 0.0f64;
        for &v in row {
            if !v.is_finite() {
                continue;
            }
            let dz = (max - v) * inv_t;
            if dz < 80.0 {
                total_mass += (-dz).exp() as f64;
            }
        }
        if total_mass.is_finite() && total_mass > 0.0 {
            let cutoff = total_mass / 2048.0;
            let mut cands: Vec<(usize, f32, f32)> = Vec::with_capacity(256);
            let mut kept_mass = 0.0f64;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let dz = (max - v) * inv_t;
                if dz < 80.0 {
                    let w = (-dz).exp();
                    if (w as f64) >= cutoff {
                        cands.push((i, v, w));
                        kept_mass += w as f64;
                    }
                }
            }
            if kept_mass >= (params.top_p as f64) * total_mass * (1.0 + 1e-6) && !cands.is_empty() {
                cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut cum = 0.0f64;
                let mut keep = cands.len();
                for (i, &(_, _, w)) in cands.iter().enumerate() {
                    cum += w as f64;
                    if cum / total_mass > params.top_p as f64 {
                        keep = i + 1;
                        break;
                    }
                }
                let inv = 1.0 / cum;
                return cands[..keep]
                    .iter()
                    .map(|&(idx, _, w)| (idx as u32, (w as f64) * inv))
                    .collect();
            }
        }
    }

    let mut candidates: Vec<(usize, f32)> = row
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    if candidates.is_empty() {
        return vec![(0, 1.0)];
    }
    let min_keep = params.min_k.max(1).min(candidates.len());
    let eff_top_k = if params.top_k > 0 {
        params.top_k.max(min_keep)
    } else {
        0
    };
    if eff_top_k > 0 && eff_top_k < candidates.len() {
        candidates.select_nth_unstable_by(eff_top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(eff_top_k);
    }
    if params.min_p > 0.0 || params.top_p < 1.0 {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max = candidates[0].1;
        let mut weights: Vec<f64> = candidates
            .iter()
            .map(|&(_, v)| {
                let dz = (max - v) * inv_t;
                if dz < 80.0 {
                    (-dz).exp() as f64
                } else {
                    0.0
                }
            })
            .collect();
        if params.min_p > 0.0 {
            let keep_min_p = weights
                .iter()
                .take_while(|&&w| w >= params.min_p as f64)
                .count()
                .max(min_keep)
                .min(candidates.len());
            candidates.truncate(keep_min_p);
            weights.truncate(keep_min_p);
        }
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return vec![(candidates[0].0 as u32, 1.0)];
        }
        let (keep, cum) = if params.top_p < 1.0 {
            let mut c = 0.0f64;
            let mut k = candidates.len();
            for (i, &w) in weights.iter().enumerate() {
                c += w;
                if i + 1 >= min_keep && c / total > params.top_p as f64 {
                    k = i + 1;
                    break;
                }
            }
            (k, c)
        } else {
            (candidates.len(), total)
        };
        let inv = 1.0 / cum;
        return candidates[..keep]
            .iter()
            .zip(&weights[..keep])
            .map(|(&(idx, _), &w)| (idx as u32, w * inv))
            .collect();
    }
    let max = candidates
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = candidates
        .iter()
        .map(|&(_, v)| {
            let dz = (max - v) * inv_t;
            if dz < 80.0 {
                (-dz).exp() as f64
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return vec![(candidates[0].0 as u32, 1.0)];
    }
    let inv = 1.0 / sum;
    candidates
        .iter()
        .zip(&weights)
        .map(|(&(idx, _), &w)| (idx as u32, w * inv))
        .collect()
}

/// Sample one draft token `d ~ Q` and build its compact sparse distribution `Q`
/// (`<= max_supp` entries, sorted ascending by token ID) from screened candidates.
pub fn sample_draft_q_from_candidates(
    cand_ids: &[u32],
    cand_logits: &[f32],
    params: &SamplingParams,
    seed: u64,
    max_supp: usize,
) -> (u32, DraftSparseDist) {
    let mut cands: Vec<(u32, f32)> = cand_ids
        .iter()
        .copied()
        .zip(cand_logits.iter().copied())
        .filter(|&(_, v)| v.is_finite())
        .collect();
    if cands.is_empty() {
        return (0, DraftSparseDist::deterministic(0));
    }
    // Sort by (id ASC, score DESC) to deduplicate any duplicate candidate IDs, then by (score DESC, id ASC).
    cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    cands.dedup_by_key(|x| x.0);
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.is_greedy() || params.top_k == 1 {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    let k_lim = if params.top_k > 0 && params.top_k < cands.len() {
        params.top_k
    } else {
        cands.len()
    };
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let max_v = cands[0].1;
    let weights: Vec<f64> = cands[..k_lim]
        .iter()
        .map(|&(_, v)| {
            let dz = (max_v - v) * inv_t;
            if dz < 80.0 {
                (-dz).exp() as f64
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    let mut keep = k_lim;
    if params.top_p < 1.0 {
        let mut cum = 0.0f64;
        for (i, &w) in weights.iter().enumerate() {
            cum += w;
            if cum / total > params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    keep = keep.min(max_supp.max(1));
    let kept_sum: f64 = weights[..keep].iter().sum();
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    let mut pairs: Vec<(u32, f32)> = cands[..keep]
        .iter()
        .zip(&weights[..keep])
        .map(|(&(id, _), &w)| (id, (w / kept_sum) as f32))
        .filter(|&(_, p)| p > 0.0)
        .collect();
    if pairs.is_empty() {
        let best = cands[0].0;
        return (best, DraftSparseDist::deterministic(best));
    }
    let p_sum: f64 = pairs.iter().map(|&(_, p)| p as f64).sum();
    if (p_sum - 1.0).abs() > 1e-6 {
        for (_, p) in &mut pairs {
            *p = ((*p as f64) / p_sum) as f32;
        }
    }
    let norm_sum: f64 = pairs.iter().map(|&(_, p)| p as f64).sum();
    let mut rng = SmallRng::new(seed);
    let r = rng.next_f64() * norm_sum;
    let mut acc = 0.0f64;
    let mut chosen = pairs.last().unwrap().0;
    for &(id, p) in &pairs {
        acc += p as f64;
        if acc >= r {
            chosen = id;
            break;
        }
    }
    pairs.sort_by_key(|&(id, _)| id);
    let mut ids = Vec::with_capacity(pairs.len());
    let mut probs = Vec::with_capacity(pairs.len());
    let mut drafted_prob = 0.0f32;
    for (id, p) in pairs {
        if id == chosen {
            drafted_prob = p;
        }
        ids.push(id);
        probs.push(p);
    }
    (
        chosen,
        DraftSparseDist {
            ids,
            probs,
            drafted_prob,
        },
    )
}

/// Lossless Leviathan-Chen speculative rejection verification for one row.
///
/// Matches exact target distribution `P` for any valid normalized draft
/// distribution `Q` (`P_out(x) == P(x)` for all `x`).
pub fn verify_speculative_row(
    row: &[f32],
    spec: &SpecVerifyRowSpec,
    rng: &mut SmallRng,
) -> SpecVerifyRowOut {
    if row.is_empty() {
        return SpecVerifyRowOut {
            accepted: false,
            token: 0,
        };
    }
    let Some((draft_tok, q_dist)) = &spec.draft else {
        return SpecVerifyRowOut {
            accepted: false,
            token: sample(row, &spec.params, rng),
        };
    };
    if spec.params.is_greedy() || spec.params.top_k == 1 {
        let y = argmax(row);
        return SpecVerifyRowOut {
            accepted: y == *draft_tok,
            token: y,
        };
    }
    let p_dist = target_distribution(row, &spec.params);
    let u_acc = rng.next_f64();
    let u_res = rng.next_f64();
    let p_d = p_dist
        .iter()
        .find(|&&(id, _)| id == *draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_d = q_dist.prob_of(*draft_tok) as f64;
    if q_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d) {
        return SpecVerifyRowOut {
            accepted: true,
            token: *draft_tok,
        };
    }
    let mut r_sum = 0.0f64;
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(p_dist.len());
    for &(id, p) in &p_dist {
        let q = q_dist.prob_of(id) as f64;
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            r_sum += diff;
            res.push((id, diff));
        }
    }
    if r_sum <= 0.0 || res.is_empty() {
        return SpecVerifyRowOut {
            accepted: false,
            token: p_dist.first().map(|&(id, _)| id).unwrap_or(*draft_tok),
        };
    }
    let target = u_res * r_sum;
    let mut acc = 0.0f64;
    for &(id, w) in &res {
        acc += w;
        if acc >= target {
            return SpecVerifyRowOut {
                accepted: false,
                token: id,
            };
        }
    }
    SpecVerifyRowOut {
        accepted: false,
        token: res.last().unwrap().0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax() {
        assert_eq!(
            sample(
                &[1.0, 3.0, 2.0],
                &SamplingParams::default(),
                &mut SmallRng::new(1)
            ),
            1
        );
    }

    #[test]
    fn sampling_is_reproducible_and_in_range() {
        let p = SamplingParams {
            temperature: 0.8,
            top_k: 2,
            ..SamplingParams::default()
        };
        let mut a = SmallRng::new(42);
        let mut b = SmallRng::new(42);
        let row = [0.1, 0.5, 0.2, 0.05];
        for _ in 0..50 {
            let x = sample(&row, &p, &mut a);
            assert_eq!(x, sample(&row, &p, &mut b));
            assert!(x == 1 || x == 2);
        }
    }

    #[test]
    fn non_finite_logits_do_not_panic_or_win() {
        let p = SamplingParams {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.9,
            ..SamplingParams::default()
        };
        let row = [f32::NAN, -1.0, f32::INFINITY, 2.5, f32::NEG_INFINITY];
        for seed in 1..=20 {
            let tok = sample(&row, &p, &mut SmallRng::new(seed));
            assert!(tok == 1 || tok == 3, "unexpected non-finite winner: {tok}");
        }
        assert_eq!(sample(&[f32::NAN, f32::NAN], &p, &mut SmallRng::new(7)), 0);
        assert_eq!(
            sample(
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                &p,
                &mut SmallRng::new(7)
            ),
            0
        );
        assert_eq!(
            sample(
                &[f32::NAN, 1.0, 2.0],
                &SamplingParams::default(),
                &mut SmallRng::new(1)
            ),
            2
        );
    }

    fn exact_target_probs(logits: &[f32], params: &SamplingParams) -> Vec<f64> {
        let mut idx: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if params.top_k > 0 && params.top_k < idx.len() {
            idx.truncate(params.top_k);
        }
        let max_v = idx[0].1;
        let inv_t = 1.0f64 / params.temperature.max(1e-6) as f64;
        let weights: Vec<f64> = idx
            .iter()
            .map(|&(_, v)| (((v - max_v) as f64) * inv_t).exp())
            .collect();
        let sum: f64 = weights.iter().sum();
        let mut keep = idx.len();
        if params.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &w) in weights.iter().enumerate() {
                cum += w;
                if cum / sum > params.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let ksum: f64 = weights[..keep].iter().sum();
        let mut p = vec![0.0f64; logits.len()];
        for i in 0..keep {
            p[idx[i].0] = weights[i] / ksum;
        }
        p
    }

    #[test]
    fn leviathan_chen_cpu_verify_matches_exact_target_distribution() {
        let logits: [f32; 16] = [
            2.1, 1.8, 1.4, 0.9, 0.6, 0.2, -0.1, -0.4, -0.8, -1.1, -1.5, -1.9, -2.2, -2.5, -3.0,
            -3.5,
        ];
        // Deliberately skewed + truncated draft Q over 4 tokens (including one low-prob token).
        let q_ids: [u32; 4] = [0, 1, 3, 7];
        let q_probs: [f32; 4] = [0.45, 0.20, 0.25, 0.10];
        let configs = [
            ("t0.9_p1.0_k0", 0.9f32, 1.0f32, 0usize),
            ("t0.7_p0.90_k0", 0.7f32, 0.90f32, 0usize),
            ("t0.8_p0.95_k5", 0.8f32, 0.95f32, 5usize),
        ];
        const TRIALS: usize = 8000;
        for (label, temperature, top_p, top_k) in configs {
            let params = SamplingParams {
                temperature,
                top_p,
                top_k,
                ..SamplingParams::default()
            };
            let p_exact = exact_target_probs(&logits, &params);
            let mut q_full = vec![0.0f64; logits.len()];
            for (&id, &qp) in q_ids.iter().zip(&q_probs) {
                q_full[id as usize] = qp as f64;
            }
            let exact_accept: f64 = p_exact.iter().zip(&q_full).map(|(&p, &q)| p.min(q)).sum();

            let mut counts = vec![0usize; logits.len()];
            let mut accepted = 0usize;
            let mut draw_rng = SmallRng::new(0x1234_5678_u64 ^ (top_k as u64 + 1));
            for trial in 0..TRIALS {
                let u = draw_rng.next_f64();
                let mut acc = 0.0;
                let mut d_idx = q_ids.len() - 1;
                for (i, &qp) in q_probs.iter().enumerate() {
                    acc += qp as f64;
                    if u < acc {
                        d_idx = i;
                        break;
                    }
                }
                let q_dist = DraftSparseDist {
                    ids: q_ids.to_vec(),
                    probs: q_probs.to_vec(),
                    drafted_prob: q_probs[d_idx],
                };
                let seed = (trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef;
                let mut row_params = params.clone();
                row_params.seed = Some(seed);
                let spec = SpecVerifyRowSpec {
                    params: row_params,
                    draft: Some((q_ids[d_idx], q_dist)),
                };
                let mut ver_rng = SmallRng::new(seed);
                let out = verify_speculative_row(&logits, &spec, &mut ver_rng);
                counts[out.token as usize] += 1;
                if out.accepted {
                    accepted += 1;
                }
            }
            let mut max_err = 0.0f64;
            for i in 0..logits.len() {
                let emp = counts[i] as f64 / TRIALS as f64;
                max_err = max_err.max((emp - p_exact[i]).abs());
            }
            let emp_accept = accepted as f64 / TRIALS as f64;
            assert!(
                max_err < 0.025,
                "{label}: max |freq - P| = {max_err:.4} >= 0.025"
            );
            assert!(
                (emp_accept - exact_accept).abs() < 0.025,
                "{label}: emp_accept={emp_accept:.4} vs exact_accept={exact_accept:.4}"
            );
        }
    }

    #[test]
    fn min_p_and_min_k_filtering_matches_target_distribution() {
        // Logits at temp=1.0 -> weights relative to max: [1.0, 0.5, 0.05, 0.01]
        let logits = [0.0f32, 0.5f32.ln(), 0.05f32.ln(), 0.01f32.ln()];
        let p_minp = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.2,
            min_k: 1,
            ..Default::default()
        };
        let dist = target_distribution(&logits, &p_minp);
        assert_eq!(dist.len(), 2, "min_p=0.2 must keep only tokens 0 and 1");
        let mut rng = SmallRng::new(99);
        for _ in 0..200 {
            let tok = sample(&logits, &p_minp, &mut rng);
            assert!(tok == 0 || tok == 1, "unexpected token {tok}");
        }

        // min_k=3 must preserve at least 3 tokens even under aggressive min_p=0.9 / top_p=0.1.
        let p_mink = SamplingParams {
            temperature: 1.0,
            top_p: 0.1,
            top_k: 1,
            min_p: 0.9,
            min_k: 3,
            ..Default::default()
        };
        let dist_k = target_distribution(&logits, &p_mink);
        assert_eq!(dist_k.len(), 3, "min_k=3 must keep top 3 tokens");
        let mut saw_2 = false;
        let mut rng2 = SmallRng::new(123);
        for _ in 0..400 {
            let tok = sample(&logits, &p_mink, &mut rng2);
            assert!(tok <= 2, "token {tok} should be excluded");
            if tok == 2 {
                saw_2 = true;
            }
        }
        assert!(saw_2, "min_k=3 must allow drawing the 3rd token");
    }
}
