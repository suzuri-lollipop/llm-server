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
pub fn sample(row: &[f32], params: &SamplingParams, rng: &mut SmallRng) -> u32 {
    if params.is_greedy() {
        return argmax(row);
    }
    let mut candidates: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
    if params.top_k > 0 && params.top_k < candidates.len() {
        // partial sort: keep the k largest
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        candidates.truncate(params.top_k);
    }
    if params.top_p < 1.0 {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max = candidates[0].1;
        let exp: f32 = candidates.iter().map(|(_, v)| (v - max).exp()).sum();
        let mut cum = 0f32;
        let mut keep = candidates.len();
        for (i, (_, v)) in candidates.iter().enumerate() {
            cum += (v - max).exp() / exp;
            if cum > params.top_p {
                keep = i + 1;
                break;
            }
        }
        candidates.truncate(keep);
    }
    let max = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = candidates
        .iter()
        .map(|(_, v)| ((v - max) / params.temperature).exp())
        .collect();
    let sum: f32 = weights.iter().sum();
    let r = rng.next_f32() * sum;
    let mut acc = 0f32;
    for ((idx, _), w) in candidates.iter().zip(&weights) {
        acc += w;
        if acc >= r {
            return *idx as u32;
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
}
