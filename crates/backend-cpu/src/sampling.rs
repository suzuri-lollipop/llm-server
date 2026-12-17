//! Sampling on the CPU (greedy, top-k, top-p). Shared by all backends that
//! do not implement sampling on-device.

use engine_core::SamplingParams;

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
/// Exact order: `top_k` (if > 0) -> temperature scaling -> `top_p` nucleus
/// truncation (if < 1.0) -> multinomial draw.
pub fn sample(row: &[f32], params: &SamplingParams, rng: &mut SmallRng) -> u32 {
    if row.is_empty() {
        return 0;
    }
    if params.is_greedy() || params.top_k == 1 {
        return argmax(row);
    }
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;

    // Fast path: pure temperature + top_p without sorting the entire vocab.
    if params.top_k == 0 && params.top_p < 1.0 && row.len() > 2048 {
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
    if params.top_k > 0 && params.top_k < candidates.len() {
        // partial sort: keep the k largest
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    if params.top_p < 1.0 {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max = candidates[0].1;
        let weights: Vec<f32> = candidates
            .iter()
            .map(|(_, v)| ((v - max) * inv_t).exp())
            .collect();
        let total: f64 = weights.iter().map(|&w| w as f64).sum();
        if !total.is_finite() || total <= 0.0 {
            return candidates[0].0 as u32;
        }
        let mut cum = 0.0f64;
        let mut keep = candidates.len();
        for (i, &w) in weights.iter().enumerate() {
            cum += w as f64;
            if cum / total > params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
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
}
