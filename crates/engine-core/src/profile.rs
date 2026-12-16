//! Basalt-compatible expert routing profile (`.prof`) binary reader, writer,
//! and online recorder.
//!
//! Binary layout (little-endian):
//! - Header (20 bytes): `[version: u32, layers: u32, experts: u32, slots: u32, ranked: u32]`
//!   where `version == 1`, `layers` is the number of MoE layers (0-based in the
//!   profile), `experts` is `expert_count` per layer, `slots` is an optional
//!   slot hint (`0` when recording), and `ranked` is the number of `(layer, expert)`
//!   pairs that follow.
//! - Body (`4 * ranked` bytes): `ranked` pairs of `(layer_0based: u16, expert: u16)`
//!   ordered from hottest (most frequently routed) to coldest.
//!
//! Because `hy4flash` has a leading dense layer (`first_moe_layer = 1`) while
//! `deepseek41` makes every layer MoE (`first_moe_layer = 0`), callers pass
//! `first_moe_layer` when mapping between 0-based profile indices and `blk.{l}`
//! indices.

use std::path::{Path, PathBuf};

use crate::{EngineError, Result, SupportsMoE};

/// Parsed Basalt `.prof` routing profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertProfile {
    pub version: u32,
    pub num_moe_layers: usize,
    pub num_experts: usize,
    pub slots_hint: usize,
    /// Ranked `(blk_layer, expert)` pairs after applying `first_moe_layer`.
    pub ranked: Vec<(usize, usize)>,
}

/// Read a Basalt `.prof` file and convert its 0-based MoE layer indices to
/// `blk.{l}` layer indices by adding `first_moe_layer`.
pub fn parse_expert_profile(path: &Path, first_moe_layer: usize) -> Result<ExpertProfile> {
    let raw = std::fs::read(path).map_err(EngineError::Io)?;
    parse_expert_profile_bytes(&raw, first_moe_layer, &path.display().to_string())
}

/// Parse a `.prof` payload from an in-memory byte slice.
pub fn parse_expert_profile_bytes(
    raw: &[u8],
    first_moe_layer: usize,
    label: &str,
) -> Result<ExpertProfile> {
    if raw.len() < 20 {
        return Err(EngineError::Format(format!(
            "{label}: too short for a .prof profile ({} < 20 bytes)",
            raw.len()
        )));
    }
    let version = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let num_moe_layers = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let num_experts = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let slots_hint = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let n_ranked = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
    if version != 1 {
        return Err(EngineError::Format(format!(
            "{label}: unsupported .prof version {version} (expected 1)"
        )));
    }
    let need = 20usize
        .checked_add(4usize.saturating_mul(n_ranked))
        .ok_or_else(|| EngineError::Format(format!("{label}: ranked count overflow")))?;
    if raw.len() < need {
        return Err(EngineError::Format(format!(
            "{label}: ranked list truncated ({} < {need} bytes)",
            raw.len()
        )));
    }
    let mut ranked = Vec::with_capacity(n_ranked);
    for i in 0..n_ranked {
        let off = 20 + 4 * i;
        let l = u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()) as usize;
        let e = u16::from_le_bytes(raw[off + 2..off + 4].try_into().unwrap()) as usize;
        ranked.push((l + first_moe_layer, e));
    }
    Ok(ExpertProfile {
        version,
        num_moe_layers,
        num_experts,
        slots_hint,
        ranked,
    })
}

/// Encode a `.prof` payload from `(blk_layer, expert)` pairs, subtracting
/// `first_moe_layer` to emit 0-based MoE layer indices.
pub fn encode_expert_profile(
    num_moe_layers: usize,
    num_experts: usize,
    first_moe_layer: usize,
    ranked_blk_pairs: &[(usize, usize)],
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(20 + 4 * ranked_blk_pairs.len());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(num_moe_layers as u32).to_le_bytes());
    out.extend_from_slice(&(num_experts as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(ranked_blk_pairs.len() as u32).to_le_bytes());
    for &(blk_l, e) in ranked_blk_pairs {
        let moe_l = blk_l.checked_sub(first_moe_layer).ok_or_else(|| {
            EngineError::InvalidArgument(format!(
                "expert profile layer {blk_l} < first_moe_layer {first_moe_layer}"
            ))
        })?;
        if moe_l > u16::MAX as usize || e > u16::MAX as usize {
            return Err(EngineError::InvalidArgument(format!(
                "expert profile index ({moe_l}, {e}) exceeds u16"
            )));
        }
        out.extend_from_slice(&(moe_l as u16).to_le_bytes());
        out.extend_from_slice(&(e as u16).to_le_bytes());
    }
    Ok(out)
}

/// Atomically write a `.prof` routing profile (writes `.tmp` sibling then renames).
pub fn write_expert_profile(
    path: &Path,
    num_moe_layers: usize,
    num_experts: usize,
    first_moe_layer: usize,
    ranked_blk_pairs: &[(usize, usize)],
) -> Result<()> {
    let bytes = encode_expert_profile(
        num_moe_layers,
        num_experts,
        first_moe_layer,
        ranked_blk_pairs,
    )?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(EngineError::Io)?;
        }
    }
    let tmp = path.with_extension("prof.tmp");
    std::fs::write(&tmp, &bytes).map_err(EngineError::Io)?;
    std::fs::rename(&tmp, path).map_err(EngineError::Io)?;
    Ok(())
}

/// Online hit-count accumulator for `--record-expert-profile <path.prof>`.
pub struct ExpertProfileRecorder {
    path: PathBuf,
    first_moe_layer: usize,
    num_moe_layers: usize,
    num_experts: usize,
    counts: Vec<u64>,
    steps_since_flush: usize,
    flush_interval: usize,
    total_hits: u64,
}

impl ExpertProfileRecorder {
    pub fn new(
        path: PathBuf,
        first_moe_layer: usize,
        total_layers: usize,
        num_experts: usize,
    ) -> Self {
        let num_moe_layers = total_layers.saturating_sub(first_moe_layer);
        Self {
            path,
            first_moe_layer,
            num_moe_layers,
            num_experts,
            counts: vec![0u64; num_moe_layers.saturating_mul(num_experts)],
            steps_since_flush: 0,
            flush_interval: 64,
            total_hits: 0,
        }
    }

    pub fn with_flush_interval(mut self, interval: usize) -> Self {
        self.flush_interval = interval.max(1);
        self
    }

    /// Record routed expert IDs for one block layer `blk_layer`.
    pub fn record_layer(&mut self, blk_layer: usize, expert_ids: &[u32]) {
        if blk_layer < self.first_moe_layer {
            return;
        }
        let moe_l = blk_layer - self.first_moe_layer;
        if moe_l >= self.num_moe_layers || self.num_experts == 0 {
            return;
        }
        let base = moe_l * self.num_experts;
        for &e in expert_ids {
            let ei = e as usize;
            if ei < self.num_experts {
                self.counts[base + ei] = self.counts[base + ei].saturating_add(1);
                self.total_hits = self.total_hits.saturating_add(1);
            }
        }
    }

    /// Snapshot all MoE layers from `moe.last_expert_usage(l)` after a forward step.
    /// Periodically flushes the sorted `.prof` file to disk.
    pub fn record_step_from_model(&mut self, moe: &dyn SupportsMoE) -> Result<bool> {
        let total_layers = self.first_moe_layer + self.num_moe_layers;
        let mut saw_any = false;
        for l in self.first_moe_layer..total_layers {
            let ids = moe.last_expert_usage(l);
            if !ids.is_empty() {
                self.record_layer(l, &ids);
                saw_any = true;
            }
        }
        if !saw_any {
            return Ok(false);
        }
        self.steps_since_flush += 1;
        if self.steps_since_flush >= self.flush_interval {
            self.flush()?;
            self.steps_since_flush = 0;
            return Ok(true);
        }
        Ok(false)
    }

    /// Return all `(blk_layer, expert)` pairs sorted descending by hit count
    /// (ties broken deterministically by `(blk_layer, expert)` ascending).
    pub fn ranked_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs: Vec<(u64, usize, usize)> = Vec::with_capacity(self.counts.len());
        for moe_l in 0..self.num_moe_layers {
            let base = moe_l * self.num_experts;
            for e in 0..self.num_experts {
                let c = self.counts[base + e];
                if c > 0 {
                    pairs.push((c, moe_l + self.first_moe_layer, e));
                }
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        pairs.into_iter().map(|(_, l, e)| (l, e)).collect()
    }

    /// Atomically flush the accumulated profile to `self.path`.
    pub fn flush(&self) -> Result<usize> {
        let ranked = self.ranked_pairs();
        if ranked.is_empty() {
            return Ok(0);
        }
        write_expert_profile(
            &self.path,
            self.num_moe_layers,
            self.num_experts,
            self.first_moe_layer,
            &ranked,
        )?;
        Ok(ranked.len())
    }

    pub fn total_hits(&self) -> u64 {
        self.total_hits
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ExpertProfileRecorder {
    fn drop(&mut self) {
        if self.total_hits > 0 {
            let _ = self.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_roundtrip_hy4_and_deepseek41() {
        let dir = std::env::temp_dir().join(format!("prof-rt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // DeepSeek-V4.1: first_moe_layer = 0 (48 MoE layers, 512 experts)
        let p0 = dir.join("dsv41.prof");
        let mut rec0 = ExpertProfileRecorder::new(p0.clone(), 0, 48, 512);
        rec0.record_layer(0, &[7, 7, 7, 3]);
        rec0.record_layer(47, &[511, 511]);
        let n = rec0.flush().unwrap();
        assert_eq!(n, 3);
        let parsed0 = parse_expert_profile(&p0, 0).unwrap();
        assert_eq!(parsed0.num_moe_layers, 48);
        assert_eq!(parsed0.num_experts, 512);
        assert_eq!(parsed0.ranked, vec![(0, 7), (47, 511), (0, 3)]);

        // Hy4-flash: first_moe_layer = 1 (41 MoE layers: blk.1..blk.41)
        let p1 = dir.join("hy4.prof");
        let mut rec1 = ExpertProfileRecorder::new(p1.clone(), 1, 42, 512);
        rec1.record_layer(0, &[1, 2]); // dense layer ignored
        rec1.record_layer(1, &[10, 10]);
        rec1.record_layer(41, &[5]);
        assert_eq!(rec1.flush().unwrap(), 2);
        let parsed1 = parse_expert_profile(&p1, 1).unwrap();
        assert_eq!(parsed1.num_moe_layers, 41);
        assert_eq!(parsed1.ranked, vec![(1, 10), (41, 5)]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
