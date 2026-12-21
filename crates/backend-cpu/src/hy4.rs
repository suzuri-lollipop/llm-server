//! CPU kernels of the Hy4-flash ops: absorbed MLA attention over paged
//! latent rows with sinks, window and sparse selection; blob experts with
//! per-matrix scales; paged row reads and writes for the indexer cache.

use std::sync::Arc;

use engine_core::{EngineError, ForwardContext, Result, TensorHandle};

use crate::{kernels, CpuBackend, CpuTensor, KvLayer};
use rayon::prelude::*;

/// The cache layer of `prefix` (read handle).
pub(crate) fn kv_layer(be: &CpuBackend, prefix: &str) -> Result<Arc<std::sync::RwLock<KvLayer>>> {
    be.kv
        .read()
        .expect("kv poisoned")
        .get(prefix)
        .cloned()
        .ok_or_else(|| EngineError::Backend(format!("no KV cache allocated for {prefix}")))
}

/// Token -> (sequence, index within the sequence's new tokens).
pub(crate) fn token_seqs(ctx: &ForwardContext) -> Vec<(usize, usize)> {
    let n = ctx.slot_mapping.len();
    let mut tok_seq = vec![(0usize, 0usize); n];
    for seq in 0..ctx.seq_lens.len() {
        let (qs, qe) = (
            ctx.cu_seqlens_q[seq] as usize,
            ctx.cu_seqlens_q[seq + 1] as usize,
        );
        for (j, t) in (qs..qe).enumerate() {
            if t < n {
                tok_seq[t] = (seq, j);
            }
        }
    }
    tok_seq
}

/// Absorbed MLA attention (see `ComputeBackend::mla_attention`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_attention(
    be: &CpuBackend,
    q: &TensorHandle,
    k: &TensorHandle,
    layer_prefix: &str,
    ctx: &ForwardContext,
    kv_lora: usize,
    scale_dim: usize,
    sinks: &[f32],
    window: usize,
    selected: Option<&[Vec<i32>]>,
) -> Result<TensorHandle> {
    let qv = be.tensor(q)?;
    let kv = be.tensor(k)?;
    let (n_tokens, q_cols) = q.try_dims2("mla q")?;
    let (n_kv, k_cols) = k.try_dims2("mla k")?;
    let row = k_cols; // the cache row is k's width
    if n_kv != n_tokens || k_cols < kv_lora || k_cols != row || q_cols % k_cols != 0 {
        return Err(EngineError::TensorShape(format!(
            "mla_attention: q {n_tokens}x{q_cols}, k {n_kv}x{k_cols}, kv_lora {kv_lora}"
        )));
    }
    let n_heads = q_cols / k_cols;
    if sinks.len() != n_heads {
        return Err(EngineError::TensorShape(format!(
            "mla_attention: {} sinks for {n_heads} heads",
            sinks.len()
        )));
    }
    let layer_arc = kv_layer(be, layer_prefix)?;
    let mut layer = layer_arc.write().expect("layer poisoned");
    if layer.num_kv_heads != 1 || layer.head_dim != k_cols {
        return Err(EngineError::TensorShape(format!(
            "mla_attention: cache {layer_prefix} is {} heads x {}, expected 1 x {k_cols}",
            layer.num_kv_heads, layer.head_dim
        )));
    }
    let bs = layer.block_size;
    if ctx.slot_mapping.len() != n_tokens {
        return Err(EngineError::TensorShape(format!(
            "mla_attention: {} slots for {n_tokens} tokens",
            ctx.slot_mapping.len()
        )));
    }
    // 1) write the new rows (matching CUDA's KV quantization when Int8/F16 is selected)
    write_rows(&mut layer, kv, ctx.slot_mapping)?;
    let kv_dt = be.effective_kv_dtype();
    if kv_dt == engine_core::KvDtype::Int8 && kv_lora.is_multiple_of(64) {
        for &slot in ctx.slot_mapping {
            if slot >= 0 {
                let r = layer.row(slot as usize);
                let dst = &mut layer.k[r];
                crate::quantize_group64_i8_roundtrip(&mut dst[..kv_lora]);
                crate::roundtrip_f16_slice(&mut dst[kv_lora..]);
            }
        }
    } else if kv_dt == engine_core::KvDtype::Fp8
        && k_cols > 64
        && (k_cols - kv_lora) == 64
        && kv_lora.is_multiple_of(16)
    {
        for &slot in ctx.slot_mapping {
            if slot >= 0 {
                let r = layer.row(slot as usize);
                let dst = &mut layer.k[r];
                if kv_lora.is_multiple_of(128) {
                    crate::quantize_group128_e4m3_roundtrip(&mut dst[..kv_lora]);
                } else {
                    crate::roundtrip_e4m3_slice(&mut dst[..kv_lora]);
                }
                crate::roundtrip_f16_slice(&mut dst[kv_lora..]);
            }
        }
    } else if kv_dt == engine_core::KvDtype::F16
        || (kv_dt == engine_core::KvDtype::Fp8 && k_cols.is_multiple_of(2))
    {
        for &slot in ctx.slot_mapping {
            if slot >= 0 {
                let r = layer.row(slot as usize);
                crate::roundtrip_f16_slice(&mut layer.k[r]);
            }
        }
    }
    // 2) attend: one task per query token over all heads
    let tok_seq = token_seqs(ctx);
    let scale = 1.0 / (scale_dim as f32).sqrt();
    let mut out = vec![0f32; n_tokens * n_heads * kv_lora];
    let sel_vecs: Vec<&[i32]> = match selected {
        Some(s) => s.iter().map(|v| v.as_slice()).collect(),
        None => Vec::new(),
    };
    out.par_chunks_exact_mut(n_heads * kv_lora)
        .zip(&tok_seq)
        .enumerate()
        .for_each(|(t, (orow, &(seq, j)))| {
            let q_start = ctx.cu_seqlens_q[seq] as usize;
            let tt = q_start + j;
            let kv_len = ctx.seq_lens[seq] as usize;
            let n_new = ctx.cu_seqlens_q[seq + 1] as usize - q_start;
            let pos = kv_len - n_new + j;
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
            let mut scores: Vec<f32> = Vec::with_capacity(kv_len.max(1));
            let qrow_t = &qv[tt * q_cols..(tt + 1) * q_cols];
            for h in 0..n_heads {
                let qrow = &qrow_t[h * k_cols..(h + 1) * k_cols];
                scores.clear();
                if let Some(slots) = sel_vecs.get(t) {
                    // the caller hands the cells the token may attend; the
                    // cache row is read through its slot
                    for &slot in slots.iter() {
                        let r = slot as usize * k_cols;
                        scores.push(kernels::dot_f32(qrow, &layer.k[r..r + k_cols]) * scale);
                    }
                } else {
                    let lo = if window > 0 {
                        pos.saturating_sub(window - 1)
                    } else {
                        0
                    };
                    scores.extend((lo..=pos).map(|p| {
                        let r = layer.row(slot_of(p)).start;
                        kernels::dot_f32(qrow, &layer.k[r..r + k_cols]) * scale
                    }));
                }
                softmax_with_sink(&mut scores, sinks[h]);
                let o = &mut orow[h * kv_lora..(h + 1) * kv_lora];
                o.iter_mut().for_each(|x| *x = 0.0);
                if let Some(slots) = sel_vecs.get(t) {
                    for (&slot, &prob) in slots.iter().zip(&scores) {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = slot as usize * k_cols;
                        let vr = &layer.k[r..r + kv_lora];
                        for (d, o_d) in o.iter_mut().enumerate() {
                            *o_d += prob * vr[d];
                        }
                    }
                } else {
                    let lo = if window > 0 {
                        pos.saturating_sub(window - 1)
                    } else {
                        0
                    };
                    for (i, &prob) in scores.iter().enumerate() {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(lo + i)).start;
                        let vr = &layer.k[r..r + kv_lora];
                        for (d, o_d) in o.iter_mut().enumerate() {
                            *o_d += prob * vr[d];
                        }
                    }
                }
            }
        });
    Ok(TensorHandle::matrix(
        n_tokens,
        n_heads * kv_lora,
        Arc::new(out),
    ))
}

/// Softmax with an extra logit (`sink`) that joins the denominator only.
pub(crate) fn softmax_with_sink(scores: &mut [f32], sink: f32) {
    let m = scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
        .max(sink);
    if !m.is_finite() {
        scores.iter_mut().for_each(|s| *s = 0.0);
        return;
    }
    let mut sum = (sink - m).exp();
    for s in scores.iter_mut() {
        *s = (*s - m).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    scores.iter_mut().for_each(|s| *s *= inv);
}

fn write_rows(layer: &mut KvLayer, rows: &[f32], slots: &[i32]) -> Result<()> {
    let width = layer.num_kv_heads * layer.head_dim;
    if rows.len() != slots.len() * width {
        return Err(EngineError::TensorShape(format!(
            "kv_write_rows: {} values for {} slots of {width}",
            rows.len(),
            slots.len()
        )));
    }
    let n = layer.num_blocks * layer.block_size;
    for (i, &slot) in slots.iter().enumerate() {
        let s = slot as usize;
        if s >= n {
            return Err(EngineError::InvalidArgument(format!(
                "kv_write_rows: slot {slot} outside the cache ({n} slots)"
            )));
        }
        let r = layer.row(s);
        layer.k[r].copy_from_slice(&rows[i * width..(i + 1) * width]);
    }
    Ok(())
}

/// See `ComputeBackend::kv_write_rows`.
pub(crate) fn kv_write_rows(
    be: &CpuBackend,
    layer_prefix: &str,
    rows: &TensorHandle,
    slots: &[i32],
) -> Result<()> {
    let layer_arc = kv_layer(be, layer_prefix)?;
    let mut layer = layer_arc.write().expect("layer poisoned");
    let r = be.tensor(rows)?;
    let dt = be.effective_kv_dtype();
    let comp_dims = be
        .dsv41_comp_dims
        .read()
        .expect("dsv41_comp_dims")
        .get(layer_prefix)
        .copied();
    if let Some((d_h, d_idx)) = comp_dims {
        let width = d_h + d_idx;
        if matches!(dt, engine_core::KvDtype::Fp4 | engine_core::KvDtype::Int8)
            && d_h.is_multiple_of(16)
            && d_idx.is_multiple_of(32)
            && r.len() == slots.len() * width
        {
            let mut rounded = r.to_vec();
            for row in rounded.chunks_exact_mut(width) {
                gguf::dequant::roundtrip_nvfp4_slice(&mut row[..d_h]);
                gguf::dequant::roundtrip_mxfp4_slice(&mut row[d_h..]);
            }
            return write_rows(&mut layer, &rounded, slots);
        } else if dt == engine_core::KvDtype::F16 {
            let mut rounded = r.to_vec();
            crate::roundtrip_f16_slice(&mut rounded);
            return write_rows(&mut layer, &rounded, slots);
        }
    } else if layer_prefix.ends_with(".attn")
        && matches!(dt, engine_core::KvDtype::Fp4 | engine_core::KvDtype::Int8)
        && layer.head_dim.is_multiple_of(32)
    {
        let mut rounded = r.to_vec();
        gguf::dequant::roundtrip_mxfp8_slice(&mut rounded);
        return write_rows(&mut layer, &rounded, slots);
    }
    write_rows(&mut layer, r, slots)
}

/// See `ComputeBackend::kv_read_rows`.
pub(crate) fn kv_read_rows(
    be: &CpuBackend,
    layer_prefix: &str,
    slots: &[i32],
) -> Result<TensorHandle> {
    let layer_arc = kv_layer(be, layer_prefix)?;
    let layer = layer_arc.read().expect("layer poisoned");
    let width = layer.num_kv_heads * layer.head_dim;
    let n = layer.num_blocks * layer.block_size;
    let mut out = vec![0f32; slots.len() * width];
    for (i, &slot) in slots.iter().enumerate() {
        let s = slot as usize;
        if s >= n {
            return Err(EngineError::InvalidArgument(format!(
                "kv_read_rows: slot {slot} outside the cache ({n} slots)"
            )));
        }
        let r = layer.row(s);
        out[i * width..(i + 1) * width].copy_from_slice(&layer.k[r]);
    }
    Ok(TensorHandle::matrix(slots.len(), width, Arc::new(out)))
}

/// Sparse MoE over blob experts with per-matrix scales and a SwiGLU clamp
/// (see `ComputeBackend::moe_blob`). Experts run concurrently, one task
/// each, every expert once for all its rows.
pub(crate) fn moe_blob(
    be: &CpuBackend,
    input: &TensorHandle,
    prefix: &str,
    topk_ids: &[u32],
    topk_weights: &[f32],
    limit: f32,
) -> Result<TensorHandle> {
    let x = be.tensor(input)?;
    let (m, hidden) = input.try_dims2("moe_blob")?;
    let k = topk_ids.len() / m.max(1);
    if k == 0 || topk_weights.len() != topk_ids.len() {
        return Err(EngineError::InvalidArgument(
            "moe_blob: topk ids/weights do not match input".into(),
        ));
    }
    let num_experts = topk_ids
        .iter()
        .copied()
        .max()
        .map(|e| e as usize + 1)
        .unwrap_or(0);
    let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
    for t in 0..m {
        for j in 0..k {
            by_expert[topk_ids[t * k + j] as usize].push((t, topk_weights[t * k + j]));
        }
    }
    type Contribution = Result<Option<(Vec<(usize, f32)>, Vec<f32>)>>;
    let contributions: Vec<Contribution> = by_expert
        .into_par_iter()
        .enumerate()
        .map(|(e, members)| -> Contribution {
            if members.is_empty() {
                return Ok(None);
            }
            let gate = be.weight(&format!("{prefix}.{e}.gate"))?;
            let up = be.weight(&format!("{prefix}.{e}.up"))?;
            let down = be.weight(&format!("{prefix}.{e}.down"))?;
            let scales = be
                .weight_f32(&format!("{prefix}.{e}.scales"))
                .ok_or_else(|| EngineError::MissingWeight(format!("{prefix}.{e}.scales")))?;
            let n = members.len();
            let mut xe = vec![0f32; n * hidden];
            for (i, &(t, _)) in members.iter().enumerate() {
                xe[i * hidden..(i + 1) * hidden].copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
            }
            let ff = gate.rows();
            if let (
                engine_core::QuantType::StqPair1(gu_n),
                engine_core::QuantType::StqPair1(up_n),
                engine_core::QuantType::StqPair1(d_n),
            ) = (gate.dtype(), up.dtype(), down.dtype())
            {
                let (Some(gu_r), Some(up_r), Some(d_r)) = (
                    gguf::stq::stq_pair1_rate_idx(gu_n),
                    gguf::stq::stq_pair1_rate_idx(up_n),
                    gguf::stq::stq_pair1_rate_idx(d_n),
                ) else {
                    return Err(EngineError::Backend(format!(
                        "{prefix}.{e}: invalid STQ PAIR1 rates ({gu_n}, {up_n}, {d_n})"
                    )));
                };
                let blob_w = be.weight(&format!("{prefix}.{e}.blob"))?;
                let blob_bytes = match &*blob_w {
                    crate::Weight::Packed { data, .. } => data.as_ref(),
                    _ => {
                        return Err(EngineError::Backend(format!(
                            "{prefix}.{e}.blob: expected packed STQ blob"
                        )));
                    }
                };
                let mut d = vec![0f32; n * hidden];
                if be.options.use_c_kernels && kernels_c::c_kernels_enabled() {
                    unsafe {
                        kernels_c::stq_pair1_expert_avx2(
                            blob_bytes, gu_r, up_r, d_r, &xe, n, hidden, ff, limit, &mut d,
                        );
                    }
                } else {
                    gguf::stq::stq_pair1_expert_ref(
                        blob_bytes, gu_r, up_r, d_r, &xe, n, hidden, ff, limit, &mut d,
                    );
                }
                return Ok(Some((members, d)));
            }
            let mut g = vec![0f32; n * ff];
            let mut u = vec![0f32; n * ff];
            be.matmul(&xe, n, hidden, &gate, ff, &mut g);
            be.matmul(&xe, n, hidden, &up, ff, &mut u);
            // the per-matrix scales are part of the weights: they apply to
            // the projections' outputs, before the SwiGLU clamp
            if scales[0] != 1.0 {
                g.par_iter_mut().for_each(|v| *v *= scales[0]);
            }
            if scales[1] != 1.0 {
                u.par_iter_mut().for_each(|v| *v *= scales[1]);
            }
            let mut act = vec![0f32; n * ff];
            silu_mul_clamped(&g, &u, limit, &mut act);
            let mut d = vec![0f32; n * hidden];
            be.matmul(&act, n, ff, &down, hidden, &mut d);
            if scales[2] != 1.0 {
                d.par_iter_mut().for_each(|v| *v *= scales[2]);
            }
            Ok(Some((members, d)))
        })
        .collect();
    let mut out = vec![0f32; m * hidden];
    for c in contributions {
        if let Some((members, d)) = c? {
            for (i, &(t, w)) in members.iter().enumerate() {
                for c in 0..hidden {
                    out[t * hidden + c] += w * d[i * hidden + c];
                }
            }
        }
    }
    Ok(TensorHandle::matrix(m, hidden, Arc::new(out)))
}

/// `silu(min(g, limit)) * clamp(u, -limit, limit)` per element (`limit <= 0`
/// disables the clamp).
pub(crate) fn silu_mul_clamped(g: &[f32], u: &[f32], limit: f32, out: &mut [f32]) {
    out.par_iter_mut()
        .zip(g)
        .zip(u)
        .for_each(|((o, &gv), &uv)| {
            let gv = if limit > 0.0 { gv.min(limit) } else { gv };
            let uv = if limit > 0.0 {
                uv.clamp(-limit, limit)
            } else {
                uv
            };
            *o = (gv / (1.0 + (-gv).exp())) * uv;
        });
}

/// `[rows, ca]` and `[rows, cb]` side by side.
pub(crate) fn concat(a: &[f32], b: &[f32], rows: usize, ca: usize, cb: usize) -> CpuTensor {
    if ca == 0 {
        return b.to_vec();
    }
    if cb == 0 {
        return a.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    for r in 0..rows {
        out.extend_from_slice(&a[r * ca..(r + 1) * ca]);
        out.extend_from_slice(&b[r * cb..(r + 1) * cb]);
    }
    out
}

/// DeepSeek-V4.1 single-KV MQA (`K = V`, `N_kv = 1`, `scale = 1/sqrt(head_dim)`)
/// with per-head sinks over `[raw sliding window | selected compressed rows]`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub(crate) fn dsv41_single_kv_attention(
    be: &CpuBackend,
    q: &TensorHandle,
    k_raw: &TensorHandle,
    raw_layer_prefix: &str,
    sinks: &[f32],
    window: usize,
    comp_prefix: Option<&str>,
    comp_selected: Option<&[Vec<i32>]>,
    ctx: &ForwardContext,
) -> Result<TensorHandle> {
    let raw_arc = kv_layer(be, raw_layer_prefix)?;
    let (n_tokens, q_cols) = q.try_dims2("dsv41_attn q")?;
    let (_, head_dim) = k_raw.try_dims2("dsv41_attn k_raw")?;
    let n_heads = q_cols / head_dim;
    let q_f = be.tensor(q)?;
    let k_f = be.tensor(k_raw)?;
    {
        let mut raw_w = raw_arc.write().expect("layer poisoned");
        let dt = be.effective_kv_dtype();
        if matches!(dt, engine_core::KvDtype::Fp4 | engine_core::KvDtype::Int8)
            && head_dim.is_multiple_of(32)
        {
            let mut k_rounded = k_f.to_vec();
            gguf::dequant::roundtrip_mxfp8_slice(&mut k_rounded);
            write_rows(&mut raw_w, &k_rounded, ctx.slot_mapping)?;
        } else if dt == engine_core::KvDtype::F16 {
            let mut k_rounded = k_f.to_vec();
            crate::roundtrip_f16_slice(&mut k_rounded);
            write_rows(&mut raw_w, &k_rounded, ctx.slot_mapping)?;
        } else {
            write_rows(&mut raw_w, k_f, ctx.slot_mapping)?;
        }
    }
    let raw_layer = raw_arc.read().expect("layer poisoned");
    let comp_arc = match comp_prefix {
        Some(p) => Some(kv_layer(be, p)?),
        None => None,
    };
    let comp_layer = comp_arc.as_ref().map(|a| a.read().expect("layer poisoned"));
    let comp_stride = comp_layer
        .as_ref()
        .map(|l| l.num_kv_heads * l.head_dim)
        .unwrap_or(0);
    let bs = raw_layer.block_size;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let n_seqs = ctx.seq_lens.len();

    // Map each flat token to (seq, pos)
    let mut tok_seq_pos = Vec::with_capacity(n_tokens);
    for seq in 0..n_seqs {
        let qs = ctx.cu_seqlens_q[seq] as usize;
        let qe = ctx.cu_seqlens_q[seq + 1] as usize;
        let kv_len = ctx.seq_lens[seq] as usize;
        let n_new = qe - qs;
        for j in 0..n_new {
            tok_seq_pos.push((seq, kv_len - n_new + j));
        }
    }

    let mut out = vec![0f32; n_tokens * q_cols];
    out.par_chunks_mut(q_cols)
        .enumerate()
        .for_each(|(ti, out_tok)| {
            let (seq, pos) = tok_seq_pos[ti];
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
            let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + (p % bs) };
            let lo = if window > 0 {
                pos.saturating_sub(window - 1)
            } else {
                0
            };
            let n_raw = pos - lo + 1;
            let comp_slots: &[i32] = comp_selected
                .and_then(|s| s.get(ti))
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let n_comp = if comp_layer.is_some() {
                comp_slots.len()
            } else {
                0
            };
            let mut scores = vec![0f32; n_raw + n_comp];
            for h in 0..n_heads {
                let qr = &q_f[(ti * n_heads + h) * head_dim..(ti * n_heads + h + 1) * head_dim];
                for i in 0..n_raw {
                    let s = slot_of(lo + i);
                    let kr = &raw_layer.k[s * head_dim..(s + 1) * head_dim];
                    let mut dot = 0f32;
                    for d in 0..head_dim {
                        dot += qr[d] * kr[d];
                    }
                    scores[i] = dot * scale;
                }
                if let Some(ref cl) = comp_layer {
                    for i in 0..n_comp {
                        let s = comp_slots[i] as usize;
                        let kr = &cl.k[s * comp_stride..s * comp_stride + head_dim];
                        let mut dot = 0f32;
                        for d in 0..head_dim {
                            dot += qr[d] * kr[d];
                        }
                        scores[n_raw + i] = dot * scale;
                    }
                }
                softmax_with_sink(&mut scores, sinks[h]);
                let o = &mut out_tok[h * head_dim..(h + 1) * head_dim];
                o.fill(0.0);
                for i in 0..n_raw {
                    let p = scores[i];
                    if p == 0.0 {
                        continue;
                    }
                    let s = slot_of(lo + i);
                    let vr = &raw_layer.k[s * head_dim..(s + 1) * head_dim];
                    for d in 0..head_dim {
                        o[d] += p * vr[d];
                    }
                }
                if let Some(ref cl) = comp_layer {
                    for i in 0..n_comp {
                        let p = scores[n_raw + i];
                        if p == 0.0 {
                            continue;
                        }
                        let s = comp_slots[i] as usize;
                        let vr = &cl.k[s * comp_stride..s * comp_stride + head_dim];
                        for d in 0..head_dim {
                            o[d] += p * vr[d];
                        }
                    }
                }
            }
        });
    Ok(TensorHandle::matrix(n_tokens, q_cols, Arc::new(out)))
}
