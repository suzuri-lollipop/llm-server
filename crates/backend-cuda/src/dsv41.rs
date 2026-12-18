//! DeepSeek-V4.1-Flash (`deepseek41`) and DSpark 3-stage speculative drafter
//! CUDA operations: De-RoPE YaRN, Sinkhorn-Knopp mHC, single-KV MQA with
//! compressed KV & 2-stage sparse indexer, FP4/MXFP8 auxiliary caches, and
//! DSpark circular KV rings + prefix snapshots.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{
    ComputeBackend, Dsv41CandBlocks, Dsv41Selection, EngineError, ForwardContext, Result,
    TensorHandle,
};

use crate::ffi;
use crate::kv::{
    CudaKvLayer, DsparkRingCuda, DsparkSnapshotLayer, Dsv41PendingLayer, IdxStageState, KvStorage,
    IDX_STAGE_ROWS,
};
use crate::memory::{bump_pool_drain_epoch, check, DeviceBuffer};
use crate::tier::flush_pending_cpu_moe;
use crate::{CudaBackend, CudaWeight};

/// Copy `saved_rows` circular rows ending at `prefix_tokens` out of a per-sequence
/// ring buffer (`ring_base = slot * ring_cap`) into a contiguous linear snapshot buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_ring_to_linear_d2d(
    dst_linear: *mut u8,
    src_ring: *const u8,
    ring_base: usize,
    ring_cap: usize,
    prefix_tokens: usize,
    saved_rows: usize,
    row_bytes: usize,
    label: &str,
) -> Result<()> {
    let lo = prefix_tokens - saved_rows;
    let start_off = lo % ring_cap;
    let first = saved_rows.min(ring_cap - start_off);
    let second = saved_rows - first;
    check(
        unsafe {
            ffi::lk_cuda_memcpy_d2d_stream(
                dst_linear as *mut c_void,
                src_ring.add((ring_base + start_off) * row_bytes) as *const c_void,
                first * row_bytes,
            )
        },
        label,
    )?;
    if second > 0 {
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2d_stream(
                    dst_linear.add(first * row_bytes) as *mut c_void,
                    src_ring.add(ring_base * row_bytes) as *const c_void,
                    second * row_bytes,
                )
            },
            label,
        )?;
    }
    Ok(())
}

/// Restore `saved_rows` contiguous linear snapshot rows back into a per-sequence
/// circular ring buffer (`ring_base = slot * ring_cap`) ending at `prefix_tokens`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_linear_to_ring_d2d(
    dst_ring: *mut u8,
    src_linear: *const u8,
    ring_base: usize,
    ring_cap: usize,
    prefix_tokens: usize,
    saved_rows: usize,
    row_bytes: usize,
    label: &str,
) -> Result<()> {
    let lo = prefix_tokens - saved_rows;
    let start_off = lo % ring_cap;
    let first = saved_rows.min(ring_cap - start_off);
    let second = saved_rows - first;
    check(
        unsafe {
            ffi::lk_cuda_memcpy_d2d_stream(
                dst_ring.add((ring_base + start_off) * row_bytes) as *mut c_void,
                src_linear as *const c_void,
                first * row_bytes,
            )
        },
        label,
    )?;
    if second > 0 {
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2d_stream(
                    dst_ring.add(ring_base * row_bytes) as *mut c_void,
                    src_linear.add(first * row_bytes) as *const c_void,
                    second * row_bytes,
                )
            },
            label,
        )?;
    }
    Ok(())
}

impl CudaBackend {
    pub(crate) fn save_dspark_ring_snapshots(
        &self,
        request_id: u64,
        prefix_tokens: usize,
    ) -> Result<Vec<DsparkSnapshotLayer>> {
        let dspark_list: Vec<(String, Arc<Mutex<DsparkRingCuda>>)> = self
            .dspark_rings
            .read()
            .expect("dspark rings")
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut saved = Vec::new();
        for (name, ring_mtx) in dspark_list {
            let rg = ring_mtx.lock().expect("dspark ring");
            let Some(&slot) = rg.seq_to_slot.get(&request_id) else {
                continue;
            };
            let saved_rows = prefix_tokens.min(rg.window);
            if saved_rows == 0 {
                continue;
            }
            let row_bytes = rg.head_dim * 2;
            let fp16_buf = DeviceBuffer::alloc_exact_bytes(saved_rows * row_bytes)?;
            let pos_buf = DeviceBuffer::alloc_exact_bytes(saved_rows * 4)?;
            let ring_base = slot * rg.ring_cap;
            copy_ring_to_linear_d2d(
                fp16_buf.as_mut_ptr() as *mut u8,
                rg.buf.as_ptr() as *const u8,
                ring_base,
                rg.ring_cap,
                prefix_tokens,
                saved_rows,
                row_bytes,
                "save_swa_snapshot dspark fp16",
            )?;
            copy_ring_to_linear_d2d(
                pos_buf.as_mut_ptr() as *mut u8,
                rg.slot_pos.as_ptr() as *const u8,
                ring_base,
                rg.ring_cap,
                prefix_tokens,
                saved_rows,
                4,
                "save_swa_snapshot dspark pos",
            )?;
            saved.push((name, saved_rows, rg.head_dim, fp16_buf, pos_buf));
        }
        Ok(saved)
    }

    pub(crate) fn restore_dspark_ring_snapshots(
        &self,
        request_id: u64,
        prefix_tokens: usize,
        dspark_layers: &[DsparkSnapshotLayer],
    ) -> Result<()> {
        if dspark_layers.is_empty() {
            return Ok(());
        }
        let drings = self.dspark_rings.read().expect("dspark rings");
        for (name, saved_rows, head_dim, fp16_buf, pos_buf) in dspark_layers {
            let Some(ring_mtx) = drings.get(name) else {
                continue;
            };
            let mut rg = ring_mtx.lock().expect("dspark ring");
            if rg.head_dim != *head_dim || *saved_rows == 0 {
                continue;
            }
            rg.release(request_id);
            let slot = rg.slot_for(request_id)?;
            let ring_base = slot * rg.ring_cap;
            let row_bytes = *head_dim * 2;
            copy_linear_to_ring_d2d(
                rg.buf.as_mut_ptr() as *mut u8,
                fp16_buf.as_ptr() as *const u8,
                ring_base,
                rg.ring_cap,
                prefix_tokens,
                *saved_rows,
                row_bytes,
                "restore_swa_snapshot dspark fp16",
            )?;
            copy_linear_to_ring_d2d(
                rg.slot_pos.as_mut_ptr() as *mut u8,
                pos_buf.as_ptr() as *const u8,
                ring_base,
                rg.ring_cap,
                prefix_tokens,
                *saved_rows,
                4,
                "restore_swa_snapshot dspark pos",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_single_kv_attention_impl(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected_host: Option<&[Vec<i32>]>,
        comp_selected_dev: Option<(&TensorHandle, &TensorHandle, usize)>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let raw_layer = self
            .kv
            .read()
            .expect("kv")
            .get(raw_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no KV cache for {raw_layer_prefix}"
                ))
            })?;
        let comp_layer = match comp_prefix {
            Some(p) => Some(self.kv.read().expect("kv").get(p).cloned().ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_single_kv_attention: no compressed KV cache for {p}"
                ))
            })?),
            None => None,
        };
        let (n_tokens, q_cols) = q.try_dims2("dsv41_attn q")?;
        let (_, head_dim) = k_raw.try_dims2("dsv41_attn k_raw")?;
        let n_heads = q_cols / head_dim;
        let qb = self.buf(q)?;
        let kb = self.buf(k_raw)?;
        let sinks_w = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks_w else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.host_input_i32(ctx.block_tables)?;

        let mut ring_guard = raw_layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let (raw_kc_mut, ring_bases_dev, ring_cap_i32, write_slots_dev) = if let Some(
            ref mut ring,
        ) = ring_guard
        {
            let n_seqs = ctx.seq_lens.len();
            let mut ring_bases = Vec::with_capacity(n_seqs);
            let mut write_slots = vec![-1i32; n_tokens];
            let rcap = ring.ring_cap;
            for seq in 0..n_seqs {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                if ring.window + n_new > rcap {
                    return Err(EngineError::Backend(format!(
                            "swa ring overflow on {raw_layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                            ring.window
                        )));
                }
                let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                let rslot = ring.slot_for(seq_id)?;
                let base = (rslot * rcap) as i32;
                ring_bases.push(base);
                let kv_len = ctx.seq_lens[seq] as usize;
                let start_pos = kv_len - n_new;
                for j in 0..n_new {
                    let pos = start_pos + j;
                    write_slots[qs + j] = base + (pos % rcap) as i32;
                }
            }
            let d_rb = self.host_input_i32(&ring_bases)?;
            let d_ws = self.host_input_i32(&write_slots)?;
            (ring.buf.as_mut_ptr(), Some(d_rb), rcap as i32, d_ws)
        } else {
            let d_ws = self.host_input_i32(ctx.slot_mapping)?;
            (raw_layer.k.as_mut_ptr(), None, 0i32, d_ws)
        };
        let ring_bases_ptr = ring_bases_dev
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);

        let raw_row_bytes = raw_layer.storage.row_bytes(head_dim) as i32;
        let raw_mode = match raw_layer.storage {
            KvStorage::F32 => 0i32,
            KvStorage::F16 => 1i32,
            KvStorage::Dsv41Mxfp8 => 2i32,
            KvStorage::MlaInt8 { .. }
            | KvStorage::MlaFp8 { .. }
            | KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                return Err(EngineError::Backend(format!(
                    "dsv41_attention: unsupported raw KV storage {:?} on {raw_layer_prefix}",
                    raw_layer.storage
                )));
            }
        };
        match raw_mode {
            2 => check(
                unsafe {
                    ffi::lk_dsv41_kv_write_mxfp8(
                        kb.as_ptr(),
                        raw_kc_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                        raw_row_bytes,
                    )
                },
                "dsv41 kv_write mxfp8",
            )?,
            1 => check(
                unsafe {
                    ffi::lk_kv_write_single_f16(
                        kb.as_ptr(),
                        raw_kc_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write f16",
            )?,
            _ => check(
                unsafe {
                    ffi::lk_kv_write_single(
                        kb.as_ptr(),
                        raw_kc_mut,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        head_dim as i32,
                    )
                },
                "dsv41 kv_write",
            )?,
        }

        let mut d_sel_owned: Option<DeviceBuffer> = None;
        let mut d_nsel_owned: Option<DeviceBuffer> = None;
        let (sel_ptr, nsel_ptr, max_sel) = if comp_layer.is_some() {
            if let Some((slots_t, counts_t, ms)) = comp_selected_dev {
                if ms > 0 {
                    let sb = self.buf(slots_t)?;
                    let cb = self.buf(counts_t)?;
                    (
                        sb.as_ptr() as *const i32,
                        cb.as_ptr() as *const i32,
                        ms as i32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), 0)
                }
            } else if let Some(lists) = comp_selected_host {
                let ms = lists.iter().map(Vec::len).max().unwrap_or(0);
                if ms > 0 {
                    let mut flat = vec![0i32; lists.len() * ms];
                    let mut counts = vec![0i32; lists.len()];
                    for (i, l) in lists.iter().enumerate() {
                        counts[i] = l.len() as i32;
                        flat[i * ms..i * ms + l.len()].copy_from_slice(l);
                    }
                    d_sel_owned = Some(self.host_input_i32(&flat)?);
                    d_nsel_owned = Some(self.host_input_i32(&counts)?);
                    (
                        d_sel_owned.as_ref().unwrap().as_ptr() as *const i32,
                        d_nsel_owned.as_ref().unwrap().as_ptr() as *const i32,
                        ms as i32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null(), 0)
                }
            } else {
                (std::ptr::null(), std::ptr::null(), 0)
            }
        } else {
            (std::ptr::null(), std::ptr::null(), 0)
        };
        let _ = (&d_sel_owned, &d_nsel_owned);

        let (comp_ptr, comp_mode, comp_row_bytes) = match comp_layer.as_ref() {
            Some(cl) => {
                let cm = match cl.storage {
                    KvStorage::F32 => 0i32,
                    KvStorage::F16 => 1i32,
                    KvStorage::Dsv41CompFp4 { .. } => 2i32,
                    KvStorage::MlaInt8 { .. }
                    | KvStorage::MlaFp8 { .. }
                    | KvStorage::StdInt8
                    | KvStorage::StdFp8
                    | KvStorage::Dsv41Mxfp8 => {
                        return Err(EngineError::Backend(format!(
                            "dsv41_attention: unsupported compressed KV storage {:?}",
                            cl.storage
                        )));
                    }
                };
                let rb = cl.storage.row_bytes(cl.num_kv_heads * cl.head_dim) as i32;
                (cl.k.as_ptr() as *const c_void, cm, rb)
            }
            None => (std::ptr::null(), 0, 0),
        };
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        check(
            unsafe {
                ffi::lk_dsv41_attention(
                    qb.as_ptr(),
                    raw_kc_mut as *const c_void,
                    raw_mode,
                    raw_row_bytes,
                    ring_bases_ptr,
                    ring_cap_i32,
                    comp_ptr,
                    comp_mode,
                    comp_row_bytes,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    ctx.seq_lens.len() as i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    raw_layer.block_size as i32,
                    n_heads as i32,
                    head_dim as i32,
                    1.0 / (head_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    n_tokens as i32,
                    out.as_mut_ptr(),
                )
            },
            "dsv41_attention",
        )?;
        drop(ring_guard);
        Ok(self.tensor(vec![n_tokens, q_cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rope_tail_yarn_impl(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail_yarn")?;
        if cols != heads * head_dim || positions.len() != t {
            return Err(EngineError::TensorShape(format!(
                "rope_tail_yarn: shape [{t}, {cols}] vs {heads}x{head_dim} / {} pos",
                positions.len()
            )));
        }
        let xb = self.buf(x)?;
        let d_pos = self.host_input_u32(positions)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_rope_tail_yarn(
                    xb.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    head_dim as i32,
                    rot_dim as i32,
                    freq_base,
                    freq_scale,
                    ext_factor,
                    beta_fast,
                    beta_slow,
                    n_ctx_orig as i32,
                    i32::from(inverse),
                )
            },
            "rope_tail_yarn",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_hc_mixes_impl(
        &self,
        mixes: &TensorHandle,
        scale_prefix: &str,
        base_prefix: &str,
        hc: usize,
        eps: f32,
        sinkhorn_iters: usize,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let (t, mdim) = mixes.try_dims2("dsv41_hc_mixes")?;
        let expect = (2 + hc) * hc;
        if mdim != expect {
            return Err(EngineError::TensorShape(format!(
                "dsv41_hc_mixes: expected {expect}, got {mdim}"
            )));
        }
        let mb = self.buf(mixes)?;
        let sc_w = self.weight(scale_prefix)?;
        let CudaWeight::F32 { data: sc, .. } = &*sc_w else {
            return Err(EngineError::MissingWeight(format!("{scale_prefix} (f32)")));
        };
        let bs_w = self.weight(base_prefix)?;
        let CudaWeight::F32 { data: bs, .. } = &*bs_w else {
            return Err(EngineError::MissingWeight(format!("{base_prefix} (f32)")));
        };
        let pre = DeviceBuffer::alloc(t * hc)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        let comb = DeviceBuffer::alloc(t * hc * hc)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_mixes(
                    mb.as_ptr(),
                    sc.as_ptr(),
                    bs.as_ptr(),
                    pre.as_mut_ptr(),
                    post.as_mut_ptr(),
                    comb.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    eps,
                    sinkhorn_iters as i32,
                )
            },
            "dsv41_hc_mixes",
        )?;
        Ok((
            self.tensor(vec![t, hc], pre),
            self.tensor(vec![t, hc], post),
            self.tensor(vec![t, hc * hc], comb),
        ))
    }

    pub(crate) fn dsv41_hc_post_impl(
        &self,
        x: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, d) = x.try_dims2("dsv41_hc_post x")?;
        let xb = self.buf(x)?;
        let rb = self.buf(residual)?;
        let pb = self.buf(post)?;
        let cb = self.buf(comb)?;
        let out = DeviceBuffer::alloc(t * hc * d)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_post(
                    xb.as_ptr(),
                    rb.as_ptr(),
                    pb.as_ptr(),
                    cb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                )
            },
            "dsv41_hc_post",
        )?;
        Ok(self.tensor(vec![t, hc * d], out))
    }

    pub(crate) fn dsv41_hc_collapse_impl(
        &self,
        x: &TensorHandle,
        pre: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, hc_d) = x.try_dims2("dsv41_hc_collapse x")?;
        if hc == 0 || !hc_d.is_multiple_of(hc) {
            return Err(EngineError::TensorShape(format!(
                "dsv41_hc_collapse: cols {hc_d} not divisible by hc={hc}"
            )));
        }
        let d = hc_d / hc;
        let xb = self.buf(x)?;
        let pb = self.buf(pre)?;
        let out = DeviceBuffer::alloc(t * d)?;
        check(
            unsafe {
                ffi::lk_dsv41_hc_collapse(
                    xb.as_ptr(),
                    pb.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                )
            },
            "dsv41_hc_collapse",
        )?;
        Ok(self.tensor(vec![t, d], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_pool_ratio2_impl(
        &self,
        pend_prefix: &str,
        prev_slots: &[i32],
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        odd_rows: &[u32],
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let n_blocks = odd_rows.len();
        if n_blocks != prev_slots.len() {
            return Err(EngineError::InvalidArgument(
                "dsv41_pool_ratio2: prev_slots and odd_rows length mismatch".into(),
            ));
        }
        let pend_layer = self
            .kv
            .read()
            .expect("kv")
            .get(pend_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_pool_ratio2: no pending KV cache for {pend_prefix}"
                ))
            })?;
        let pend_fp16 = match pend_layer.storage {
            KvStorage::F16 => 1i32,
            KvStorage::F32 => 0i32,
            other => {
                return Err(EngineError::Backend(format!(
                    "dsv41_pool_ratio2: {other:?} pending KV not supported on {pend_prefix}"
                )));
            }
        };
        let d_prev = self.host_input_i32(prev_slots)?;
        let d_odd = self.host_input_u32(odd_rows)?;
        let kvb = self.buf(state_kv)?;
        let scb = self.buf(state_score)?;
        let out = DeviceBuffer::alloc(n_blocks * head_dim)?;
        check(
            unsafe {
                ffi::lk_dsv41_pool_ratio2(
                    pend_layer.k.as_ptr() as *const c_void,
                    pend_fp16,
                    d_prev.as_ptr() as *const i32,
                    kvb.as_ptr(),
                    scb.as_ptr(),
                    d_odd.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    n_blocks as i32,
                    head_dim as i32,
                )
            },
            "dsv41_pool_ratio2",
        )?;
        Ok(self.tensor(vec![n_blocks, head_dim], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_pool_and_stage_ratio2_impl(
        &self,
        pend_prefix: &str,
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        head_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        let stage_arc = self
            .dsv41_pending
            .read()
            .expect("dsv41 pending")
            .get(pend_prefix)
            .map(|p| Arc::clone(&p.stage));
        let Some(stage_mtx) = stage_arc else {
            // Fallback to paged pending cache if allocated via legacy `allocate_kv_cache`
            let bs = if ctx.block_size > 0 {
                ctx.block_size
            } else {
                16
            };
            let slot_of = |seq: usize, pos: usize| -> i32 {
                let tbl = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];
                tbl[pos / bs] * bs as i32 + (pos % bs) as i32
            };
            let mut even_rows: Vec<u32> = Vec::new();
            let mut even_slots: Vec<i32> = Vec::new();
            let mut prev_slots: Vec<i32> = Vec::new();
            let mut odd_rows: Vec<u32> = Vec::new();
            for (ti, &(seq, pos)) in tok_seq_pos.iter().enumerate() {
                if pos.is_multiple_of(2) {
                    even_rows.push(ti as u32);
                    even_slots.push(slot_of(seq, pos));
                } else {
                    prev_slots.push(slot_of(seq, pos - 1));
                    odd_rows.push(ti as u32);
                }
            }
            if !even_rows.is_empty() {
                let ev_kv = self.gather_rows(state_kv, &even_rows)?;
                let ev_sc = self.gather_rows(state_score, &even_rows)?;
                let ev_packed = self.concat_cols(&ev_kv, &ev_sc)?;
                self.kv_write_rows(pend_prefix, &ev_packed, &even_slots)?;
            }
            if odd_rows.is_empty() {
                return Ok(None);
            }
            return self
                .dsv41_pool_ratio2(
                    pend_prefix,
                    &prev_slots,
                    state_kv,
                    state_score,
                    &odd_rows,
                    head_dim,
                )
                .map(Some);
        };

        let mut stage = stage_mtx.lock().expect("dsv41 pending");
        let mut even_rows: Vec<u32> = Vec::new();
        let mut even_slots: Vec<i32> = Vec::new();
        let mut prev_slots: Vec<i32> = Vec::new();
        let mut odd_rows: Vec<u32> = Vec::new();
        let n_seqs = ctx.seq_lens.len();
        for seq in 0..n_seqs {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            if n_new == 0 {
                continue;
            }
            let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
            let rslot = stage.slot_for(seq_id)?;
            for (ti, &(_, pos)) in tok_seq_pos.iter().enumerate().take(qe).skip(qs) {
                if pos.is_multiple_of(2) {
                    if n_new <= IDX_STAGE_ROWS || ti + 1 == qe {
                        even_rows.push(ti as u32);
                        even_slots
                            .push((rslot * IDX_STAGE_ROWS + ((pos / 2) % IDX_STAGE_ROWS)) as i32);
                    }
                } else {
                    odd_rows.push(ti as u32);
                    if ti > qs {
                        // Intra-chunk partner `ti - 1` lives directly in `(state_kv, state_score)`
                        prev_slots.push(-(ti as i32));
                    } else {
                        prev_slots.push(
                            (rslot * IDX_STAGE_ROWS + (((pos - 1) / 2) % IDX_STAGE_ROWS)) as i32,
                        );
                    }
                }
            }
        }
        if !even_rows.is_empty() {
            let ev_kv = self.gather_rows(state_kv, &even_rows)?;
            let ev_sc = self.gather_rows(state_score, &even_rows)?;
            let ev_packed = self.concat_cols(&ev_kv, &ev_sc)?;
            let d_eslots = self.host_input_i32(&even_slots)?;
            let rb = self.buf(&ev_packed)?;
            check(
                unsafe {
                    ffi::lk_kv_write_single(
                        rb.as_ptr(),
                        stage.buf.as_mut_ptr(),
                        d_eslots.as_ptr() as *const i32,
                        even_rows.len() as i32,
                        (2 * head_dim) as i32,
                    )
                },
                "dsv41 pending stage write",
            )?;
        }
        if odd_rows.is_empty() {
            return Ok(None);
        }
        let n_blocks = odd_rows.len();
        let d_prev = self.host_input_i32(&prev_slots)?;
        let d_odd = self.host_input_u32(&odd_rows)?;
        let kvb = self.buf(state_kv)?;
        let scb = self.buf(state_score)?;
        let out = DeviceBuffer::alloc(n_blocks * head_dim)?;
        check(
            unsafe {
                ffi::lk_dsv41_pool_ratio2(
                    stage.buf.as_ptr() as *const c_void,
                    0,
                    d_prev.as_ptr() as *const i32,
                    kvb.as_ptr(),
                    scb.as_ptr(),
                    d_odd.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    n_blocks as i32,
                    head_dim as i32,
                )
            },
            "dsv41_pool_ratio2 ring",
        )?;
        drop(stage);
        Ok(Some(self.tensor(vec![n_blocks, head_dim], out)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_route_topk_impl(
        &self,
        logits: &TensorHandle,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let (t, e) = logits.try_dims2("dsv41_route_topk")?;
        if e == 0 || e > 1024 || k == 0 || k > e {
            return Err(EngineError::InvalidArgument(format!(
                "dsv41_route_topk: invalid dims e={e}, k={k}"
            )));
        }
        let lb = self.buf(logits)?;
        let bias_upload: Option<DeviceBuffer>;
        let bias_ptr = match bias_prefix {
            Some(p) if self.has_weight(p) => match &*self.weight(p)? {
                CudaWeight::F32 { data, .. } => {
                    bias_upload = None;
                    data.as_ptr()
                }
                CudaWeight::HostF32 { data, .. } => {
                    let buf = DeviceBuffer::from_slice(data)?;
                    let ptr = buf.as_ptr();
                    bias_upload = Some(buf);
                    ptr
                }
                _ => {
                    bias_upload = None;
                    std::ptr::null()
                }
            },
            _ => {
                bias_upload = None;
                std::ptr::null()
            }
        };
        let prior = self.route_prior;
        let held_buf: Option<DeviceBuffer>;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let tier = self.expert_tier.lock().expect("tier").clone();
            match tier {
                Some(tier) => {
                    let held = tier.held_experts(layer, e);
                    let hu: Vec<u8> = held.iter().map(|&h| u8::from(h)).collect();
                    let buf = DeviceBuffer::from_bytes(&hu)?;
                    let ptr = buf.as_ptr() as *const u8;
                    held_buf = Some(buf);
                    ptr
                }
                None => {
                    held_buf = None;
                    std::ptr::null()
                }
            }
        } else {
            held_buf = None;
            std::ptr::null()
        };
        let n_out = t * k;
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_dsv41_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    held_ptr,
                    prior,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                )
            },
            "dsv41_route_topk",
        )?;
        let _ = (&bias_upload, &held_buf);
        let mut raw = vec![0u32; 2 * n_out];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    raw.as_mut_ptr() as *mut c_void,
                    d_both.as_ptr() as *const c_void,
                    2 * n_out * 4,
                )
            },
            "dsv41 route d2h",
        )?;
        let ids = raw[..n_out].to_vec();
        let ws: Vec<f32> = raw[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        Ok((ids, ws))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_sparse_indexer_impl(
        &self,
        iq: &TensorHandle,
        iw: &TensorHandle,
        comp_prefix: &str,
        d_h: usize,
        d_idx: usize,
        n_idx_h: usize,
        ratio: usize,
        top_k: usize,
        pick_blk: bool,
        use_blk: bool,
        cand_bs: usize,
        cand_kb: usize,
        prev_cands: Option<&Dsv41CandBlocks>,
        ctx: &ForwardContext,
    ) -> Result<Option<(Dsv41Selection, Option<Dsv41CandBlocks>)>> {
        if d_idx > 256 || ratio == 0 {
            return Ok(None);
        }
        let (prev_mask_ptr, prev_max_blks) = if use_blk {
            match prev_cands {
                Some(Dsv41CandBlocks::Device { mask, max_blocks }) => {
                    (self.buf(mask)?.as_ptr() as *const u8, *max_blocks as i32)
                }
                _ => return Ok(None),
            }
        } else {
            (std::ptr::null(), 0i32)
        };
        let comp_layer = self
            .kv
            .read()
            .expect("kv")
            .get(comp_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dsv41_sparse_indexer: no compressed KV cache for {comp_prefix}"
                ))
            })?;
        let comp_mode = match comp_layer.storage {
            KvStorage::F32 => 0i32,
            KvStorage::F16 => 1i32,
            KvStorage::Dsv41CompFp4 { .. } => 2i32,
            KvStorage::MlaInt8 { .. }
            | KvStorage::MlaFp8 { .. }
            | KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8 => {
                return Ok(None);
            }
        };
        let comp_row_bytes = comp_layer
            .storage
            .row_bytes(comp_layer.num_kv_heads * comp_layer.head_dim)
            as i32;
        let (t, _) = iq.try_dims2("dsv41_sparse_indexer iq")?;
        let n_seqs = ctx.seq_lens.len();
        let mut max_vis_all = 0usize;
        for s in 0..n_seqs {
            if ctx.cu_seqlens_q[s + 1] > ctx.cu_seqlens_q[s] {
                let max_pos = (ctx.seq_lens[s] as usize).saturating_sub(1);
                max_vis_all = max_vis_all.max((max_pos + 1) / ratio);
            }
        }
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_tables = self.host_input_i32(ctx.block_tables)?;
        let iqb_raw = self.buf(iq)?;
        let iq_rounded_buf = if comp_mode == 2 && d_idx.is_multiple_of(32) {
            let n_elems = t * n_idx_h * d_idx;
            let dst = DeviceBuffer::alloc(n_elems.max(1))?;
            check(
                unsafe {
                    ffi::lk_dsv41_round_mxfp4(
                        iqb_raw.as_ptr(),
                        dst.as_mut_ptr(),
                        (n_elems / 32) as i32,
                    )
                },
                "dsv41_round_mxfp4 iq",
            )?;
            Some(dst)
        } else {
            None
        };
        let iq_ptr = iq_rounded_buf
            .as_ref()
            .map_or(iqb_raw.as_ptr(), |b| b.as_ptr());
        let iwb = self.buf(iw)?;

        let out_max_blks = if pick_blk {
            max_vis_all.div_ceil(cand_bs.max(1)).max(1)
        } else {
            0
        };
        let cand_buf = if pick_blk {
            Some(DeviceBuffer::alloc((t * out_max_blks).div_ceil(4).max(1))?)
        } else {
            None
        };
        let max_sel = top_k.max(1);
        let sel_buf = DeviceBuffer::alloc(t * max_sel)?;
        let nsel_buf = DeviceBuffer::alloc(t.max(1))?;
        let raw_bs = if ctx.block_size > 0 {
            ctx.block_size
        } else {
            comp_layer.block_size * ratio
        };
        let comp_bs = comp_layer.block_size;
        check(
            unsafe {
                ffi::lk_dsv41_indexer_run(
                    iq_ptr,
                    iwb.as_ptr(),
                    comp_layer.k.as_ptr() as *const c_void,
                    comp_mode,
                    comp_row_bytes,
                    d_h as i32,
                    d_idx as i32,
                    n_idx_h as i32,
                    ratio as i32,
                    top_k as i32,
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    n_seqs as i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    raw_bs as i32,
                    comp_bs as i32,
                    t as i32,
                    max_vis_all as i32,
                    i32::from(pick_blk),
                    i32::from(use_blk),
                    cand_bs as i32,
                    cand_kb as i32,
                    prev_mask_ptr,
                    prev_max_blks,
                    cand_buf
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                    out_max_blks as i32,
                    sel_buf.as_mut_ptr() as *mut i32,
                    nsel_buf.as_mut_ptr() as *mut i32,
                )
            },
            "dsv41_indexer_run",
        )?;
        let sel = Dsv41Selection::Device {
            slots: self.tensor_unrecorded(vec![t, max_sel], sel_buf),
            counts: self.tensor_unrecorded(vec![t], nsel_buf),
            max_sel: top_k,
        };
        let new_cands = cand_buf.map(|b| Dsv41CandBlocks::Device {
            mask: self.tensor_unrecorded(vec![t, out_max_blks], b),
            max_blocks: out_max_blks,
        });
        Ok(Some((sel, new_cands)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsv41_attn_output_a_prefixed_impl(
        &self,
        attn: &TensorHandle,
        weight_prefix: &str,
        g_cnt: usize,
        d_g: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (t, cols) = attn.try_dims2("dsv41_attn_output_a")?;
        if g_cnt == 0 || cols != g_cnt * d_g {
            return Err(EngineError::TensorShape(format!(
                "dsv41_attn_output_a: expected cols={}, got {cols}",
                g_cnt * d_g
            )));
        }
        let ab = self.buf(attn)?;
        let mut weights = Vec::with_capacity(g_cnt);
        for gi in 0..g_cnt {
            let w = self.weight(&format!("{weight_prefix}.g{gi}"))?;
            weights.push(self.upload(&w)?);
        }
        let r_o = weights[0].rows();
        if t == 1 {
            let out = DeviceBuffer::alloc(g_cnt * r_o)?;
            for (gi, w) in weights.iter().enumerate() {
                self.matmul_ptr_into(
                    unsafe { ab.as_ptr().add(gi * d_g) },
                    1,
                    d_g,
                    w,
                    r_o,
                    unsafe { out.as_mut_ptr().add(gi * r_o) },
                    profile,
                )?;
            }
            return Ok(self.tensor(vec![1, g_cnt * r_o], out));
        }
        let perm_in = DeviceBuffer::alloc(t * g_cnt * d_g)?;
        check(
            unsafe {
                ffi::lk_dsv41_permute_groups_in(
                    ab.as_ptr(),
                    perm_in.as_mut_ptr(),
                    t as i32,
                    g_cnt as i32,
                    d_g as i32,
                )
            },
            "dsv41_permute_groups_in",
        )?;
        let perm_out = DeviceBuffer::alloc(t * g_cnt * r_o)?;
        for (gi, w) in weights.iter().enumerate() {
            self.matmul_ptr_into(
                unsafe { perm_in.as_ptr().add(gi * t * d_g) },
                t,
                d_g,
                w,
                r_o,
                unsafe { perm_out.as_mut_ptr().add(gi * t * r_o) },
                profile,
            )?;
        }
        let out = DeviceBuffer::alloc(t * g_cnt * r_o)?;
        check(
            unsafe {
                ffi::lk_dsv41_permute_groups_out(
                    perm_out.as_ptr(),
                    out.as_mut_ptr(),
                    t as i32,
                    g_cnt as i32,
                    r_o as i32,
                )
            },
            "dsv41_permute_groups_out",
        )?;
        Ok(self.tensor(vec![t, g_cnt * r_o], out))
    }

    pub(crate) fn allocate_dsv41_comp_cache_impl(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        comp_block_size: usize,
        d_h: usize,
        d_idx: usize,
    ) -> Result<()> {
        let dt = self.effective_kv_dtype();
        let width = d_h + d_idx;
        let storage = match dt {
            engine_core::KvDtype::F32 => KvStorage::F32,
            engine_core::KvDtype::Fp4 | engine_core::KvDtype::Fp8 | engine_core::KvDtype::Int8
                if d_h.is_multiple_of(32) && d_idx.is_multiple_of(32) =>
            {
                KvStorage::Dsv41CompFp4 { d_h, d_idx }
            }
            _ if width.is_multiple_of(2) => KvStorage::F16,
            _ => KvStorage::F32,
        };
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.ring.is_none()
                && l.num_blocks == num_blocks
                && l.block_size == comp_block_size
                && l.num_kv_heads == 1
                && l.head_dim == width
                && l.storage == storage
            {
                return Ok(());
            }
        }
        let row_floats = storage.row_floats(width);
        let alloc_floats = num_blocks * comp_block_size * row_floats;
        let k = DeviceBuffer::zeroed_exact_floats(alloc_floats)?;
        let replaced = kv
            .insert(
                layer_prefix.to_string(),
                Arc::new(CudaKvLayer {
                    block_size: comp_block_size,
                    num_blocks,
                    num_kv_heads: 1,
                    head_dim: width,
                    storage,
                    k,
                    ring: None,
                    v: Mutex::new(None),
                }),
            )
            .is_some();
        if replaced {
            bump_pool_drain_epoch();
        }
        Ok(())
    }

    pub(crate) fn allocate_dsv41_pending_cache_impl(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        _block_size: usize,
        d_h: usize,
    ) -> Result<()> {
        let mut map = self.dsv41_pending.write().expect("dsv41 pending");
        if let Some(p) = map.get(layer_prefix) {
            if p.num_blocks == num_blocks
                && p.stage.lock().expect("dsv41 pending").row_floats == 2 * d_h
            {
                return Ok(());
            }
        }
        let stage = IdxStageState::new(2 * d_h)?;
        map.insert(
            layer_prefix.to_string(),
            Dsv41PendingLayer {
                num_blocks,
                stage: Arc::new(Mutex::new(stage)),
            },
        );
        Ok(())
    }

    pub(crate) fn allocate_dspark_kv_cache_impl(
        &self,
        stage_prefix: &str,
        max_seqs: usize,
        window: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut map = self.dspark_rings.write().expect("dspark rings");
        if let Some(existing) = map.get(stage_prefix) {
            let rg = existing.lock().expect("dspark ring");
            if rg.window == window && rg.head_dim == head_dim {
                return Ok(());
            }
        }
        let ring = DsparkRingCuda::new(max_seqs, window, head_dim)?;
        map.insert(stage_prefix.to_string(), Arc::new(Mutex::new(ring)));
        Ok(())
    }

    pub(crate) fn dspark_write_kv_impl(
        &self,
        stage_prefix: &str,
        kv: &TensorHandle,
        seq_ids: &[u64],
        positions: &[u32],
    ) -> Result<()> {
        let (n_rows, head_dim) = kv.try_dims2("dspark_write_kv")?;
        if n_rows == 0 {
            return Ok(());
        }
        if seq_ids.len() != n_rows || positions.len() != n_rows {
            return Err(EngineError::InvalidArgument(format!(
                "dspark_write_kv: row count {n_rows} mismatches seq_ids ({}) / positions ({})",
                seq_ids.len(),
                positions.len()
            )));
        }
        let ring_mtx = self
            .dspark_rings
            .read()
            .expect("dspark rings")
            .get(stage_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dspark_write_kv: no DSpark KV cache allocated for {stage_prefix}"
                ))
            })?;
        let mut rg = ring_mtx.lock().expect("dspark ring");
        if rg.head_dim != head_dim {
            return Err(EngineError::TensorShape(format!(
                "dspark_write_kv: expected head_dim={}, got {head_dim}",
                rg.head_dim
            )));
        }
        let mut slots = Vec::with_capacity(n_rows);
        for &sid in seq_ids {
            slots.push(rg.slot_for(sid)? as i32);
        }
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_slots = self.host_input_i32(&slots)?;
        let d_pos = self.host_input_i32(&pos_i32)?;
        let kvb = self.buf(kv)?;
        check(
            unsafe {
                ffi::lk_dspark_write_kv(
                    rg.buf.as_mut_ptr() as *mut u16,
                    rg.slot_pos.as_mut_ptr() as *mut i32,
                    kvb.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    d_pos.as_ptr() as *const i32,
                    n_rows as i32,
                    rg.ring_cap as i32,
                    head_dim as i32,
                )
            },
            "lk_dspark_write_kv",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dspark_block_attention_impl(
        &self,
        stage_prefix: &str,
        q: &TensorHandle,
        k_block: &TensorHandle,
        sinks_weight: &str,
        seq_ids: &[u64],
        anchor_positions: &[u32],
        block_width: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let bsz = seq_ids.len();
        if anchor_positions.len() != bsz {
            return Err(EngineError::InvalidArgument(
                "dspark_block_attention: seq_ids and anchor_positions length mismatch".into(),
            ));
        }
        let bw = bsz * block_width;
        let qb = self.buf(q)?;
        let kb = self.buf(k_block)?;
        let sinks_w = self.weight(sinks_weight)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks_w else {
            return Err(EngineError::MissingWeight(format!("{sinks_weight} (f32)")));
        };
        let ring_mtx = self
            .dspark_rings
            .read()
            .expect("dspark rings")
            .get(stage_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dspark_block_attention: no DSpark KV cache allocated for {stage_prefix}"
                ))
            })?;
        let rg = ring_mtx.lock().expect("dspark ring");
        let slots: Vec<i32> = seq_ids
            .iter()
            .map(|sid| rg.seq_to_slot.get(sid).map(|&s| s as i32).unwrap_or(-1))
            .collect();
        let pos_i32: Vec<i32> = anchor_positions.iter().map(|&p| p as i32).collect();
        let d_slots = self.host_input_i32(&slots)?;
        let d_pos = self.host_input_i32(&pos_i32)?;
        let out = DeviceBuffer::alloc(bw * num_heads * head_dim)?;
        check(
            unsafe {
                ffi::lk_dspark_block_attention(
                    qb.as_ptr(),
                    kb.as_ptr(),
                    rg.buf.as_ptr() as *const u16,
                    rg.slot_pos.as_ptr() as *const i32,
                    sinks.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    d_pos.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    bsz as i32,
                    block_width as i32,
                    num_heads as i32,
                    head_dim as i32,
                    rg.window as i32,
                    rg.ring_cap as i32,
                )
            },
            "lk_dspark_block_attention",
        )?;
        Ok(self.tensor(vec![bw, num_heads * head_dim], out))
    }
}
