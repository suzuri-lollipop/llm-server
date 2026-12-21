//! Hy4-flash and absorbed/unabsorbed MLA CUDA operations: mHC, Engram,
//! routing, fused MoE/FFN, paged sparse indexer pools, and FlashMLA.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, QuantType, Result, RopeType,
    SparseSelectionDevice, TensorHandle,
};

use crate::kv::{
    CudaSparseSel, Hy4IdxPoolLayer, IdxStageState, KvStorage, PendingMlaSel, IDX_STAGE_ROWS,
};
use crate::memory::{bump_pool_drain_epoch, check, DeviceBuffer};
use crate::tier::flush_pending_cpu_moe;
use crate::{ffi, graph, CudaBackend, CudaWeight};

#[derive(Clone, Copy)]
enum IndexerKeySrc<'a> {
    Combined(&'a DeviceBuffer),
    Split(&'a DeviceBuffer, &'a DeviceBuffer),
}

impl CudaBackend {
    /// Inner MLA attention implementation shared by `mla_attention` (FP32 `q`)
    /// and `mla_block` (zero-copy preloaded FP16 `g_mla_q_fp16` when `q_opt` is `None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_mla_unabsorbed_prefill(
        &self,
        qb: &DeviceBuffer,
        wkb_ptr: *const u8,
        wvb_ptr: *const u8,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        n_tokens: usize,
        n_heads: usize,
        kv_lora: usize,
        rope: usize,
        value_mla: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
    ) -> Result<Option<TensorHandle>> {
        let row_len = k.try_dims2("mla k")?.1;
        if row_len != kv_lora + rope {
            return Ok(None);
        }
        let Some(layer) = self.kv.read().expect("kv").get(layer_prefix).cloned() else {
            return Ok(None);
        };
        if layer.head_dim != row_len || layer.num_kv_heads != 1 {
            return Ok(None);
        }
        let kv_mode = match layer.storage {
            KvStorage::F16 => 0i32,
            KvStorage::MlaInt8 {
                kv_lora: l_kv,
                rope: l_r,
            } if l_kv == kv_lora && l_r == rope => 1i32,
            KvStorage::MlaFp8 {
                kv_lora: l_kv,
                rope: l_r,
            } if l_kv == kv_lora && l_r == rope => 2i32,
            KvStorage::F32 => 3i32,
            _ => return Ok(None),
        };
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Ok(None);
        };
        if sinks.len != n_heads {
            return Ok(None);
        }

        let n_seqs = ctx.seq_lens.len();
        if n_seqs == 0 || ctx.cu_seqlens_q.len() != n_seqs + 1 {
            return Ok(None);
        }
        let mut seq_kv_off = Vec::with_capacity(n_seqs);
        let mut seq_kv_lo = Vec::with_capacity(n_seqs);
        let mut seq_kv_cnt = Vec::with_capacity(n_seqs);
        let mut u_total = 0usize;
        for seq in 0..n_seqs {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe.saturating_sub(qs);
            let kv_len = ctx.seq_lens[seq] as usize;
            if n_new == 0 || kv_len < n_new {
                seq_kv_off.push(u_total as i32);
                seq_kv_lo.push(0);
                seq_kv_cnt.push(0);
                continue;
            }
            let start_pos = kv_len - n_new;
            let lo = if window > 0 {
                start_pos.saturating_sub(window - 1)
            } else {
                0
            };
            let cnt = kv_len - lo;
            seq_kv_off.push(u_total as i32);
            seq_kv_lo.push(lo as i32);
            seq_kv_cnt.push(cnt as i32);
            u_total += cnt;
        }
        // Cap expanded FP16 K_nope + V workspace at 64 MiB (`2 * U * H * 128 * 2 B`).
        if u_total == 0 || u_total * n_heads > 131_072 {
            return Ok(None);
        }

        self.evict_dfly_graphs();
        let mut ring_guard = layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let mut gather_slots = Vec::with_capacity(u_total);
        let (kc_ptr_mut, write_slots_dev) = if let Some(ref mut ring) = ring_guard {
            let mut write_slots = vec![-1i32; n_tokens];
            let rcap = ring.ring_cap;
            for seq in 0..n_seqs {
                let qs = ctx.cu_seqlens_q[seq] as usize;
                let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                let n_new = qe - qs;
                if ring.window + n_new > rcap {
                    return Err(EngineError::Backend(format!(
                        "swa ring overflow on {layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                        ring.window
                    )));
                }
                let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                let rslot = ring.slot_for(seq_id)?;
                let base = (rslot * rcap) as i32;
                let kv_len = ctx.seq_lens[seq] as usize;
                let start_pos = kv_len - n_new;
                for j in 0..n_new {
                    write_slots[qs + j] = base + ((start_pos + j) % rcap) as i32;
                }
                let lo = seq_kv_lo[seq] as usize;
                let cnt = seq_kv_cnt[seq] as usize;
                for pos in lo..lo + cnt {
                    gather_slots.push(base + (pos % rcap) as i32);
                }
            }
            let d_ws = self.host_input_i32(&write_slots)?;
            (ring.buf.as_mut_ptr(), d_ws)
        } else {
            let bs = layer.block_size;
            for seq in 0..n_seqs {
                let table = &ctx.block_tables
                    [seq * ctx.max_blocks_per_seq..(seq + 1) * ctx.max_blocks_per_seq];
                let lo = seq_kv_lo[seq] as usize;
                let cnt = seq_kv_cnt[seq] as usize;
                for pos in lo..lo + cnt {
                    let blk = table[pos / bs];
                    gather_slots.push(if blk >= 0 {
                        blk * bs as i32 + (pos % bs) as i32
                    } else {
                        -1
                    });
                }
            }
            let d_ws = self.host_input_i32(ctx.slot_mapping)?;
            (layer.k.as_mut_ptr(), d_ws)
        };

        // Write `k` into the KV cache first so both cache state and quantization rounding
        // are identical to absorbed MLA.
        let kb = self.buf(k)?;
        match layer.storage {
            KvStorage::MlaInt8 { .. } => check(
                unsafe {
                    ffi::lk_kv_write_single_i8_mla(
                        kb.as_ptr(),
                        kc_ptr_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        kv_lora as i32,
                        rope as i32,
                    )
                },
                "mla unabsorbed kv_write i8",
            )?,
            KvStorage::MlaFp8 { .. } => check(
                unsafe {
                    ffi::lk_kv_write_single_fp8_mla(
                        kb.as_ptr(),
                        kc_ptr_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        kv_lora as i32,
                        rope as i32,
                    )
                },
                "mla unabsorbed kv_write fp8",
            )?,
            KvStorage::F16 => check(
                unsafe {
                    ffi::lk_kv_write_single_f16(
                        kb.as_ptr(),
                        kc_ptr_mut as *mut c_void,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        row_len as i32,
                    )
                },
                "mla unabsorbed kv_write f16",
            )?,
            KvStorage::F32 => check(
                unsafe {
                    ffi::lk_kv_write_single(
                        kb.as_ptr(),
                        kc_ptr_mut,
                        write_slots_dev.as_ptr() as *const i32,
                        n_tokens as i32,
                        row_len as i32,
                    )
                },
                "mla unabsorbed kv_write f32",
            )?,
            _ => return Ok(None),
        }
        // Clear any stale empty pending_mla_sel entry.
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);

        let d_gather = self.host_input_i32(&gather_slots)?;
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let d_kv_off = self.host_input_i32(&seq_kv_off)?;
        let d_kv_lo = self.host_input_i32(&seq_kv_lo)?;
        let d_kv_cnt = self.host_input_i32(&seq_kv_cnt)?;
        let out = DeviceBuffer::alloc(n_tokens * n_heads * value_mla)?;
        let rc = unsafe {
            ffi::lk_mla_unabsorbed_prefill(
                qb.as_ptr(),
                wkb_ptr,
                wvb_ptr,
                kc_ptr_mut as *const c_void,
                kv_mode,
                sinks.as_ptr(),
                d_gather.as_ptr() as *const i32,
                d_cu.as_ptr() as *const i32,
                d_lens.as_ptr() as *const i32,
                d_kv_off.as_ptr() as *const i32,
                d_kv_lo.as_ptr() as *const i32,
                d_kv_cnt.as_ptr() as *const i32,
                n_tokens as i32,
                n_heads as i32,
                u_total as i32,
                1.0 / (scale_dim as f32).sqrt(),
                window as i32,
                out.as_mut_ptr(),
            )
        };
        drop(ring_guard);
        if rc != 0 {
            return Ok(None);
        }
        Ok(Some(self.tensor(vec![n_tokens, n_heads * value_mla], out)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attention_inner(
        &self,
        q_opt: Option<&TensorHandle>,
        n_tokens: usize,
        n_heads: usize,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
        record_output: bool,
        out_to_fp16: bool,
    ) -> Result<TensorHandle> {
        if n_tokens > 64 && self.graph.mode() == graph::Mode::Idle {
            self.evict_dfly_graphs();
        }
        let row_len = k.try_dims2("mla k")?.1;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("mla_attention: no KV cache for {layer_prefix}"))
            })?;
        if layer.head_dim != row_len || layer.num_kv_heads != 1 || kv_lora > row_len {
            return Err(EngineError::Backend(format!(
                "mla_attention: cache {layer_prefix} is {} x {}, q row {row_len}, kv_lora {kv_lora}",
                layer.num_kv_heads, layer.head_dim
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        if sinks.len != n_heads {
            return Err(EngineError::WeightShape {
                prefix: sinks_prefix.to_string(),
                expected: vec![n_heads],
                got: vec![sinks.len],
            });
        }
        if let KvStorage::MlaInt8 {
            kv_lora: l_kv_lora,
            rope: l_rope,
        }
        | KvStorage::MlaFp8 {
            kv_lora: l_kv_lora,
            rope: l_rope,
        } = layer.storage
        {
            if kv_lora != l_kv_lora || (row_len - kv_lora) != l_rope {
                return Err(EngineError::Backend(format!(
                    "mla_attention: quantized MLA cache {layer_prefix} is ({l_kv_lora}+{l_rope}), got ({kv_lora}+{})",
                    row_len - kv_lora
                )));
            }
        }
        let d_cu = self.host_input_i32(ctx.cu_seqlens_q)?;
        let d_lens = self.host_input_i32(ctx.seq_lens)?;
        let idle_mode = self.graph.mode() == graph::Mode::Idle;
        // SWA ring layers never dereference `tables` (`ring_cap > 0`); in Idle mode
        // skip uploading up to 64 KiB of 262K block tables across all 30 SWA layers.
        let d_tables_opt = if layer.ring.is_some() && idle_mode {
            None
        } else {
            Some(self.graph.host_input_padded_i32(ctx.block_tables, 16384)?)
        };
        let d_tables_ptr = d_tables_opt
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);

        // SWA ring layers write/read a compact per-sequence ring instead of the full page pool.
        let mut ring_guard = layer.ring.as_ref().map(|m| m.lock().expect("swa ring"));
        let mut _keep_ring_meta: Option<DeviceBuffer> = None;
        let (kc_ptr_mut, ring_bases_ptr, ring_cap_i32, write_slots_ptr, _keep_write_slots) =
            if let Some(ref mut ring) = ring_guard {
                let n_seqs = ctx.seq_lens.len();
                let rcap = ring.ring_cap;
                if idle_mode {
                    // Pack `[ring_bases (n_seqs) | write_slots (n_tokens)]` into 1 arena upload.
                    let mut packed = vec![-1i32; n_seqs + n_tokens];
                    for seq in 0..n_seqs {
                        let qs = ctx.cu_seqlens_q[seq] as usize;
                        let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                        let n_new = qe - qs;
                        if ring.window + n_new > rcap {
                            return Err(EngineError::Backend(format!(
                                "swa ring overflow on {layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
                                ring.window
                            )));
                        }
                        let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
                        let rslot = ring.slot_for(seq_id)?;
                        let base = (rslot * rcap) as i32;
                        packed[seq] = base;
                        let kv_len = ctx.seq_lens[seq] as usize;
                        let start_pos = kv_len - n_new;
                        for j in 0..n_new {
                            let pos = start_pos + j;
                            packed[n_seqs + qs + j] = base + (pos % rcap) as i32;
                        }
                    }
                    let d_packed = self.host_input_i32(&packed)?;
                    let rb_ptr = d_packed.as_ptr() as *const i32;
                    let ws_ptr = unsafe { rb_ptr.add(n_seqs) };
                    _keep_ring_meta = Some(d_packed);
                    (ring.buf.as_mut_ptr(), rb_ptr, rcap as i32, ws_ptr, None)
                } else {
                    let mut ring_bases = Vec::with_capacity(n_seqs);
                    let mut write_slots = vec![-1i32; n_tokens];
                    for seq in 0..n_seqs {
                        let qs = ctx.cu_seqlens_q[seq] as usize;
                        let qe = ctx.cu_seqlens_q[seq + 1] as usize;
                        let n_new = qe - qs;
                        if ring.window + n_new > rcap {
                            return Err(EngineError::Backend(format!(
                                "swa ring overflow on {layer_prefix}: window {} + chunk {n_new} > ring_cap {rcap}",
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
                    let rb_ptr = d_rb.as_ptr() as *const i32;
                    let ws_ptr = d_ws.as_ptr() as *const i32;
                    _keep_ring_meta = Some(d_rb);
                    (
                        ring.buf.as_mut_ptr(),
                        rb_ptr,
                        rcap as i32,
                        ws_ptr,
                        Some(d_ws),
                    )
                }
            } else {
                let d_ws = self.host_input_i32(ctx.slot_mapping)?;
                let ws_ptr = d_ws.as_ptr() as *const i32;
                (
                    layer.k.as_mut_ptr(),
                    std::ptr::null(),
                    0i32,
                    ws_ptr,
                    Some(d_ws),
                )
            };

        // sparse selection: prefer explicit host list if provided, otherwise consume
        // GPU-resident cell list staged by `hy4_indexer_paged_select_device` (zero D2H/H2D!).
        let pending_sel = self
            .pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        let mut _keep_sel_host: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let mut _keep_sel_arc: Option<Arc<CudaSparseSel>> = None;
        let (sel_ptr, nsel_ptr, max_sel) = match selected {
            Some(lists) if !lists.is_empty() => {
                let max_sel = lists.iter().map(Vec::len).max().unwrap_or(0);
                let mut flat = vec![0i32; lists.len() * max_sel];
                let mut counts = vec![0i32; lists.len()];
                for (i, l) in lists.iter().enumerate() {
                    counts[i] = l.len() as i32;
                    flat[i * max_sel..i * max_sel + l.len()].copy_from_slice(l);
                }
                let d_sel = self.host_input_i32(&flat)?;
                let d_nsel = self.host_input_i32(&counts)?;
                let sp = d_sel.as_ptr() as *const i32;
                let np = d_nsel.as_ptr() as *const i32;
                _keep_sel_host = Some((d_sel, d_nsel));
                (sp, np, max_sel as i32)
            }
            _ => match pending_sel {
                Some(p) if p.sel.n_rows == n_tokens && p.sel.max_sel > 0 => {
                    let sp = p.sel.d_sel.as_ptr() as *const i32;
                    let np = p.sel.d_nsel.as_ptr() as *const i32;
                    let ms = p.sel.max_sel as i32;
                    _keep_sel_arc = Some(p.sel);
                    (sp, np, ms)
                }
                _ => (std::ptr::null(), std::ptr::null(), 0),
            },
        };
        if self.graph.mode() == graph::Mode::Replaying {
            drop(ring_guard);
            if record_output {
                return self
                    .replaying()
                    .ok_or_else(|| EngineError::Backend("mla_attention replay".into()));
            }
            return Ok(TensorHandle::new(
                vec![n_tokens, n_heads * kv_lora],
                Arc::new(()),
            ));
        }
        let qb_opt = match q_opt {
            Some(q) => Some(self.buf(q)?),
            None => None,
        };
        let kb = self.buf(k)?;

        match layer.storage {
            KvStorage::MlaInt8 { .. } => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_i8_mla(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_ptr,
                            n_tokens as i32,
                            kv_lora as i32,
                            (row_len - kv_lora) as i32,
                        )
                    },
                    "mla kv_write i8",
                )?;
            }
            KvStorage::MlaFp8 { .. } => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_fp8_mla(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_ptr,
                            n_tokens as i32,
                            kv_lora as i32,
                            (row_len - kv_lora) as i32,
                        )
                    },
                    "mla kv_write fp8",
                )?;
            }
            KvStorage::F16 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single_f16(
                            kb.as_ptr(),
                            kc_ptr_mut as *mut c_void,
                            write_slots_ptr,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write f16",
                )?;
            }
            KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: {:?} KV storage invalid for MLA layer {layer_prefix}",
                    layer.storage
                )));
            }
            KvStorage::F32 => {
                check(
                    unsafe {
                        ffi::lk_kv_write_single(
                            kb.as_ptr(),
                            kc_ptr_mut,
                            write_slots_ptr,
                            n_tokens as i32,
                            row_len as i32,
                        )
                    },
                    "mla kv_write",
                )?;
            }
        }
        let max_kv = if max_sel > 0 {
            max_sel
        } else {
            let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
            if window > 0 && m > window as i32 {
                m = window as i32;
            }
            m
        };
        if out_to_fp16
            && !matches!(
                layer.storage,
                KvStorage::MlaInt8 { .. } | KvStorage::MlaFp8 { .. } | KvStorage::F16
            )
        {
            drop(ring_guard);
            return Err(EngineError::Backend(format!(
                "mla_attention: direct FP16 output unsupported for {:?}",
                layer.storage
            )));
        }
        let mut out = if out_to_fp16 {
            None
        } else {
            Some(DeviceBuffer::alloc(n_tokens * n_heads * kv_lora)?)
        };
        let out_ptr = out
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let q_ptr = qb_opt.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        let rc = match layer.storage {
            KvStorage::MlaInt8 { .. } => unsafe {
                ffi::lk_mla_attention_i8(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables_ptr,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::MlaFp8 { .. } => unsafe {
                ffi::lk_mla_attention_fp8(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables_ptr,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::F16 => unsafe {
                ffi::lk_mla_attention_f16(
                    q_ptr,
                    kc_ptr_mut as *const c_void,
                    sinks.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables_ptr,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    kv_lora as i32,
                    (row_len - kv_lora) as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    window as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    ring_bases_ptr,
                    ring_cap_i32,
                    max_kv,
                    n_tokens as i32,
                    out_ptr,
                )
            },
            KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8
            | KvStorage::Dsv41CompFp4 { .. } => {
                drop(ring_guard);
                return Err(EngineError::Backend(format!(
                    "mla_attention: {:?} KV storage invalid for MLA layer {layer_prefix}",
                    layer.storage
                )));
            }
            KvStorage::F32 => {
                if q_ptr.is_null() {
                    return Err(EngineError::Backend(
                        "mla_attention: null FP32 q with F32 KV storage".into(),
                    ));
                }
                unsafe {
                    ffi::lk_mla_attention(
                        q_ptr,
                        kc_ptr_mut as *const f32,
                        sinks.as_ptr(),
                        d_cu.as_ptr() as *const i32,
                        d_lens.as_ptr() as *const i32,
                        d_tables_ptr,
                        ctx.max_blocks_per_seq as i32,
                        layer.block_size as i32,
                        n_heads as i32,
                        kv_lora as i32,
                        (row_len - kv_lora) as i32,
                        1.0 / (scale_dim as f32).sqrt(),
                        window as i32,
                        sel_ptr,
                        nsel_ptr,
                        max_sel,
                        ring_bases_ptr,
                        ring_cap_i32,
                        n_tokens as i32,
                        out_ptr,
                    )
                }
            }
        };
        drop(ring_guard);
        check(rc, "mla_attention")?;
        let Some(out) = out else {
            return Ok(TensorHandle::new(
                vec![n_tokens, n_heads * kv_lora],
                Arc::new(()),
            ));
        };
        if record_output {
            Ok(self.tensor(vec![n_tokens, n_heads * kv_lora], out))
        } else {
            Ok(self.tensor_unrecorded(vec![n_tokens, n_heads * kv_lora], out))
        }
    }

    /// Run GPU paged indexer top-k + pool-to-cell expansion, staging the result
    /// into `pending_mla_sel` and returning the shared `Arc<CudaSparseSel>` with
    /// zero host syncs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_hy4_indexer_paged_select_gpu(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        use_async_alloc: bool,
    ) -> Result<Option<Option<Arc<CudaSparseSel>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .remove(layer_prefix);
        if n_tokens == 0 || keep_pools == 0 || max_sel == 0 {
            return Ok(Some(None));
        }
        let mut meta = vec![0i32; 3 * n_tokens];
        let mut max_vis_i32 = 0i32;
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                let vis = (rank / kpool).min(total_pools) as i32;
                meta[t] = seq as i32;
                meta[n_tokens + t] = vis;
                meta[2 * n_tokens + t] = rank as i32;
                if vis > max_vis_i32 {
                    max_vis_i32 = vis;
                }
            }
        }
        let max_vis = max_vis_i32.max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_meta = self.host_input_i32(&meta)?;
        let p_tseq = d_meta.as_ptr() as *const i32;
        let p_tvis = unsafe { p_tseq.add(n_tokens) };
        let p_trank = unsafe { p_tseq.add(2 * n_tokens) };
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    p_tseq,
                    p_tvis,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let use_sparse_pool = use_async_alloc && n_tokens <= 32;
        let d_sel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens * max_sel)?
        } else {
            DeviceBuffer::alloc(n_tokens * max_sel)?
        };
        let d_nsel = if use_sparse_pool {
            DeviceBuffer::alloc_sparse_sel(n_tokens)?
        } else {
            DeviceBuffer::alloc(n_tokens)?
        };
        check(
            unsafe {
                ffi::lk_hy4_idx_expand_pools_to_cells(
                    d_out_pools as *const i32,
                    d_out_counts as *const i32,
                    p_tseq,
                    p_trank,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.block_size as i32,
                    kpool as i32,
                    keep_pools as i32,
                    max_sel as i32,
                    n_tokens as i32,
                    d_sel.as_mut_ptr() as *mut i32,
                    d_nsel.as_mut_ptr() as *mut i32,
                )
            },
            "hy4_idx_expand_pools_to_cells",
        )?;
        let sel = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel,
            n_rows: n_tokens,
        });
        self.pending_mla_sel
            .lock()
            .expect("pending_mla_sel")
            .insert(
                layer_prefix.to_string(),
                PendingMlaSel {
                    sel: Arc::clone(&sel),
                },
            );
        Ok(Some(Some(sel)))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre_norm_opt_impl(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        norm_weight: Option<&str>,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let label = if norm_weight.is_some() {
            "hy4_hc_pre_norm"
        } else {
            "hy4_hc_pre"
        };
        let (t, cols) = x.try_dims2(label)?;
        if hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if norm_weight.is_some() && n > 8192 {
            return Ok(None);
        }
        let [w_fn, bp, bq] = self.weights_batch([fn_prefix, base_pre, base_post])?;
        let nw_opt = match norm_weight {
            Some(nw_name) => Some(self.weight(nw_name)?),
            None => None,
        };
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: bqd, .. },
        ) = (&*w_fn, &*bp, &*bq)
        else {
            return Ok(None);
        };
        let norm_ptr = match nw_opt.as_deref() {
            Some(CudaWeight::F32 { data: nwd, .. }) => nwd.as_ptr(),
            Some(_) => return Ok(None),
            None => std::ptr::null(),
        };
        if w_fn.rows() != 2 * hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            let post = self
                .replaying()
                .ok_or_else(|| EngineError::Backend(format!("{label} replay")))?;
            return Ok(Some((cur, post)));
        }
        let xb = self.buf(x)?;
        let single_cta =
            norm_weight.is_some() && hc == 4 && n.is_multiple_of(4) && n <= 3072 && t >= 32;
        let scratch = if single_cta {
            None
        } else {
            Some(DeviceBuffer::alloc(t * 16 * (2 * hc + 1))?)
        };
        let scratch_ptr = scratch
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let cur = DeviceBuffer::alloc(t * n)?;
        let post = DeviceBuffer::alloc(t * hc)?;
        check(
            unsafe {
                ffi::lk_hy4_hc_pre_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    bqd.as_ptr(),
                    norm_ptr,
                    s_pre,
                    s_post,
                    magnitude,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch_ptr,
                    cur.as_mut_ptr(),
                    post.as_mut_ptr(),
                )
            },
            if norm_weight.is_some() {
                "hy4_hc_pre_norm_f32"
            } else {
                "hy4_hc_pre_f32"
            },
        )?;
        Ok(Some((
            self.tensor(vec![t, n], cur),
            self.tensor(vec![t, hc], post),
        )))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_hc_pre_impl(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        self.hy4_hc_pre_norm_opt_impl(
            x, fn_prefix, base_pre, base_post, None, s_pre, s_post, hc, magnitude, hc_eps, rms_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_hc_pre_norm_impl(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        base_post: &str,
        norm_weight: &str,
        s_pre: f32,
        s_post: f32,
        hc: usize,
        magnitude: f32,
        hc_eps: f32,
        rms_eps: f32,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        self.hy4_hc_pre_norm_opt_impl(
            x,
            fn_prefix,
            base_pre,
            base_post,
            Some(norm_weight),
            s_pre,
            s_post,
            hc,
            magnitude,
            hc_eps,
            rms_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_output_hc_norm_impl(
        &self,
        x: &TensorHandle,
        fn_prefix: &str,
        base_pre: &str,
        norm_weight: &str,
        s_pre: f32,
        hc: usize,
        hc_eps: f32,
        rms_eps: f32,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_output_hc_norm")?;
        if t == 0 || hc == 0 || hc > 8 || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n > 8192 {
            return Ok(None);
        }
        let (w_fn, bp, nw) = (
            self.weight(fn_prefix)?,
            self.weight(base_pre)?,
            self.weight(norm_weight)?,
        );
        let (
            CudaWeight::F32 { data: wf, .. },
            CudaWeight::F32 { data: bpd, .. },
            CudaWeight::F32 { data: nwd, .. },
        ) = (&*w_fn, &*bp, &*nw)
        else {
            return Ok(None);
        };
        if w_fn.rows() != hc || w_fn.cols() != cols {
            return Ok(None);
        }
        if let Some(cur) = self.replaying() {
            return Ok(Some(cur));
        }
        let xb = self.buf(x)?;
        let scratch = DeviceBuffer::alloc(t * 16 * (hc + 1))?;
        let cur = DeviceBuffer::alloc(t * n)?;
        check(
            unsafe {
                ffi::lk_hy4_output_hc_norm_f32(
                    xb.as_ptr(),
                    wf.as_ptr(),
                    bpd.as_ptr(),
                    nwd.as_ptr(),
                    s_pre,
                    hc_eps,
                    rms_eps,
                    t as i32,
                    hc as i32,
                    n as i32,
                    scratch.as_mut_ptr(),
                    cur.as_mut_ptr(),
                )
            },
            "hy4_output_hc_norm_f32",
        )?;
        Ok(Some(self.tensor(vec![t, n], cur)))
    }

    pub(crate) fn hy4_engram_apply_impl(
        &self,
        x: &TensorHandle,
        signal: &TensorHandle,
        gate: &TensorHandle,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_engram_apply x")?;
        let (ts, n) = signal.try_dims2("hy4_engram_apply signal")?;
        let (tg, gh) = gate.try_dims2("hy4_engram_apply gate")?;
        if t == 0 || hc == 0 || ts != t || tg != t || gh != hc || cols != hc * n {
            return Err(EngineError::TensorShape(format!(
                "hy4_engram_apply: x=[{t},{cols}] signal=[{ts},{n}] gate=[{tg},{gh}] hc={hc}"
            )));
        }
        let w = self.weight(hc_scale_prefix)?;
        let CudaWeight::F32 { data: hsd, .. } = &*w else {
            return Ok(None);
        };
        if hsd.len != cols {
            return Ok(None);
        }
        if let Some(out) = self.replaying() {
            return Ok(Some(out));
        }
        let xb = self.buf(x)?;
        let sb = self.buf(signal)?;
        let gb = self.buf(gate)?;
        let v_ptr = match valid {
            Some(vt) => {
                let vb = self.buf(vt)?;
                if vb.len != t {
                    return Err(EngineError::TensorShape(format!(
                        "hy4_engram_apply: valid len {} != {t}",
                        vb.len
                    )));
                }
                vb.as_ptr()
            }
            None => std::ptr::null(),
        };
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_engram_apply(
                    xb.as_ptr(),
                    sb.as_ptr(),
                    gb.as_ptr(),
                    hsd.as_ptr(),
                    v_ptr,
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    n as i32,
                )
            },
            "hy4_engram_apply",
        )?;
        Ok(Some(self.tensor(vec![t, cols], out)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_engram_kv_apply_impl(
        &self,
        x: &TensorHandle,
        kv: &TensorHandle,
        kv_b_prefix: &str,
        engram_gate_prefix: &str,
        pre_gamma_prefix: &str,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
        eps: f32,
    ) -> Result<Option<TensorHandle>> {
        let (t, cols) = x.try_dims2("hy4_engram_kv_apply x")?;
        let (tkv, kvc) = kv.try_dims2("hy4_engram_kv_apply kv")?;
        if t == 0 || hc == 0 || tkv != t || !cols.is_multiple_of(hc) {
            return Ok(None);
        }
        let n = cols / hc;
        if n == 0 || n > 8192 || kvc != (hc + 1) * n {
            return Ok(None);
        }
        let ws = self.weights_batch([
            kv_b_prefix,
            engram_gate_prefix,
            pre_gamma_prefix,
            hc_scale_prefix,
        ])?;
        let (
            CudaWeight::F32 { data: d_kvb, .. },
            CudaWeight::F32 { data: d_eg, .. },
            CudaWeight::F32 { data: d_pg, .. },
            CudaWeight::F32 { data: d_hs, .. },
        ) = (&*ws[0], &*ws[1], &*ws[2], &*ws[3])
        else {
            return Ok(None);
        };
        if d_kvb.len != kvc || d_eg.len != cols || d_pg.len != n || d_hs.len != cols {
            return Ok(None);
        }
        if let Some(out) = self.replaying() {
            return Ok(Some(out));
        }
        let xb = self.buf(x)?;
        let kvb = self.buf(kv)?;
        let v_ptr = match valid {
            Some(vt) => {
                let vb = self.buf(vt)?;
                if vb.len != t {
                    return Err(EngineError::TensorShape(format!(
                        "hy4_engram_kv_apply: valid len {} != {t}",
                        vb.len
                    )));
                }
                vb.as_ptr()
            }
            None => std::ptr::null(),
        };
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_engram_kv_apply(
                    xb.as_ptr(),
                    kvb.as_ptr(),
                    d_kvb.as_ptr(),
                    d_eg.as_ptr(),
                    d_pg.as_ptr(),
                    d_hs.as_ptr(),
                    v_ptr,
                    out.as_mut_ptr(),
                    t as i32,
                    hc as i32,
                    n as i32,
                    eps,
                )
            },
            "hy4_engram_kv_apply",
        )?;
        Ok(Some(self.tensor(vec![t, cols], out)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_engram_kv_apply_slice_inplace_impl(
        &self,
        x: TensorHandle,
        row_offset: usize,
        kv: &TensorHandle,
        kv_b_prefix: &str,
        engram_gate_prefix: &str,
        pre_gamma_prefix: &str,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
        eps: f32,
    ) -> Result<(TensorHandle, bool)> {
        let (total_t, cols) = x.try_dims2("hy4_engram_kv_apply_slice_inplace x")?;
        let (t, kvc) = kv.try_dims2("hy4_engram_kv_apply_slice_inplace kv")?;
        if t == 0 || hc == 0 || !cols.is_multiple_of(hc) || row_offset.saturating_add(t) > total_t {
            return Ok((x, false));
        }
        let n = cols / hc;
        if n == 0 || n > 8192 || kvc != (hc + 1) * n {
            return Ok((x, false));
        }
        let ws = self.weights_batch([
            kv_b_prefix,
            engram_gate_prefix,
            pre_gamma_prefix,
            hc_scale_prefix,
        ])?;
        let (
            CudaWeight::F32 { data: d_kvb, .. },
            CudaWeight::F32 { data: d_eg, .. },
            CudaWeight::F32 { data: d_pg, .. },
            CudaWeight::F32 { data: d_hs, .. },
        ) = (&*ws[0], &*ws[1], &*ws[2], &*ws[3])
        else {
            return Ok((x, false));
        };
        if d_kvb.len != kvc || d_eg.len != cols || d_pg.len != n || d_hs.len != cols {
            return Ok((x, false));
        }
        let is_full = row_offset == 0 && t == total_t;
        if self.graph.mode() == graph::Mode::Idle && x.is_unique_payload() {
            let xb = self.buf(&x)?;
            let kvb = self.buf(kv)?;
            let v_ptr = match valid {
                Some(vt) => {
                    let vb = self.buf(vt)?;
                    if vb.len != t {
                        return Err(EngineError::TensorShape(format!(
                            "hy4_engram_kv_apply_slice_inplace: valid len {} != {t}",
                            vb.len
                        )));
                    }
                    vb.as_ptr()
                }
                None => std::ptr::null(),
            };
            if Arc::strong_count(xb) == 1
                && xb.as_ptr() != kvb.as_ptr()
                && (v_ptr.is_null() || xb.as_ptr() != v_ptr)
            {
                let off_elems = row_offset * cols;
                check(
                    unsafe {
                        ffi::lk_hy4_engram_kv_apply(
                            xb.as_ptr().add(off_elems),
                            kvb.as_ptr(),
                            d_kvb.as_ptr(),
                            d_eg.as_ptr(),
                            d_pg.as_ptr(),
                            d_hs.as_ptr(),
                            v_ptr,
                            xb.as_mut_ptr().add(off_elems),
                            t as i32,
                            hc as i32,
                            n as i32,
                            eps,
                        )
                    },
                    "hy4_engram_kv_apply_slice_inplace",
                )?;
                return Ok((x, true));
            }
        }
        // Graph-capture or shared-handle COW fallback.
        if is_full {
            if let Some(out) = self.hy4_engram_kv_apply_impl(
                &x,
                kv,
                kv_b_prefix,
                engram_gate_prefix,
                pre_gamma_prefix,
                hc_scale_prefix,
                valid,
                hc,
                eps,
            )? {
                return Ok((out, true));
            }
            return Ok((x, false));
        }
        let x_sub = self.slice_rows(&x, row_offset, t)?;
        if let Some(part) = self.hy4_engram_kv_apply_impl(
            &x_sub,
            kv,
            kv_b_prefix,
            engram_gate_prefix,
            pre_gamma_prefix,
            hc_scale_prefix,
            valid,
            hc,
            eps,
        )? {
            drop(x_sub);
            let updated = self.copy_rows_into(x, row_offset, &part)?;
            return Ok((updated, true));
        }
        Ok((x, false))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_add_rmsnorm_hc_post_impl(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: &TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, n) = a.try_dims2("hy4_add_rmsnorm_hc_post")?;
        if hc > 0 && hc <= 8 && n <= 8192 {
            let nw = self.weight(norm_weight)?;
            if let CudaWeight::F32 { data: nwd, .. } = &*nw {
                if let Some(t_out) = self.replaying() {
                    return Ok(t_out);
                }
                let ab = self.buf(a)?;
                let b_ptr = match b {
                    Some(bt) => self.buf(bt)?.as_ptr(),
                    None => std::ptr::null(),
                };
                let xb = self.buf(x)?;
                let pb = self.buf(post)?;
                let out = DeviceBuffer::alloc(t * hc * n)?;
                check(
                    unsafe {
                        ffi::lk_hy4_add_rmsnorm_hc_post(
                            ab.as_ptr(),
                            b_ptr,
                            nwd.as_ptr(),
                            xb.as_ptr(),
                            pb.as_ptr(),
                            out.as_mut_ptr(),
                            eps,
                            t as i32,
                            hc as i32,
                            n as i32,
                        )
                    },
                    "hy4_add_rmsnorm_hc_post",
                )?;
                return Ok(self.tensor(x.shape().to_vec(), out));
            }
        }
        let sum = match b {
            Some(bt) => self.add(a, bt)?,
            None => a.clone(),
        };
        let normed = self.rmsnorm(&sum, norm_weight, eps)?;
        self.add_grouped_scale(x, &normed, post, hc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_add_rmsnorm_hc_post_inplace_impl(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, n) = a.try_dims2("hy4_add_rmsnorm_hc_post_inplace")?;
        if self.graph.mode() == graph::Mode::Idle
            && x.is_unique_payload()
            && hc > 0
            && hc <= 8
            && n <= 8192
        {
            let nw = self.weight(norm_weight)?;
            if let CudaWeight::F32 { data: nwd, .. } = &*nw {
                let ab = self.buf(a)?;
                let b_ptr = match b {
                    Some(bt) => self.buf(bt)?.as_ptr(),
                    None => std::ptr::null(),
                };
                let xb = self.buf(&x)?;
                let pb = self.buf(post)?;
                if Arc::strong_count(xb) == 1
                    && xb.as_ptr() != ab.as_ptr()
                    && (b_ptr.is_null() || xb.as_ptr() != b_ptr)
                    && xb.as_ptr() != pb.as_ptr()
                {
                    check(
                        unsafe {
                            ffi::lk_hy4_add_rmsnorm_hc_post(
                                ab.as_ptr(),
                                b_ptr,
                                nwd.as_ptr(),
                                xb.as_ptr(),
                                pb.as_ptr(),
                                xb.as_mut_ptr(),
                                eps,
                                t as i32,
                                hc as i32,
                                n as i32,
                            )
                        },
                        "hy4_add_rmsnorm_hc_post_inplace",
                    )?;
                    return Ok(x);
                }
            }
        }
        self.hy4_add_rmsnorm_hc_post_impl(a, b, norm_weight, eps, &x, post, hc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_route_topk_impl(
        &self,
        logits: &TensorHandle,
        bias_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let (t, e) = logits.try_dims2("hy4_route_topk")?;
        if e > 1024 || k == 0 || k > 32 || k > e {
            return Ok(None);
        }
        let lb = self.buf(logits)?;
        let bias_w = self.weight(bias_prefix).ok();
        let bias_ptr = match bias_w.as_deref() {
            Some(CudaWeight::F32 { data, cols, .. }) if *cols == e => data.as_ptr(),
            _ => std::ptr::null(),
        };
        let n_out = t * k;
        // Lossy decode routing (Basalt --route-prior): bias the selection score
        // of resident experts by `prior` so top-k prefers held experts (higher
        // tier hit rate); the weights stay the router's own. Decode only.
        let prior = self.route_prior;
        let held_buf;
        let held_ptr = if prior > 0.0 && t <= 32 {
            let layer: usize = bias_prefix
                .trim_start_matches("blk.")
                .split('.')
                .next()
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            let tier = self.expert_tier.lock().expect("tier").clone();
            match tier {
                Some(tier) => {
                    let held = tier.held_experts(layer, e);
                    let hi: Vec<i32> = held.iter().map(|&h| if h { 1 } else { -1 }).collect();
                    held_buf = self.host_input_i32(&hi)?;
                    held_buf.as_ptr() as *const i32
                }
                None => std::ptr::null(),
            }
        } else {
            std::ptr::null()
        };
        // Pack ids [0..n_out) and weights [n_out..2*n_out) into one buffer for a single D2H sync.
        let d_both = DeviceBuffer::alloc(2 * n_out)?;
        check(
            unsafe {
                ffi::lk_hy4_route_topk(
                    lb.as_ptr(),
                    bias_ptr,
                    t as i32,
                    e as i32,
                    k as i32,
                    i32::from(router_sigmoid),
                    i32::from(normalize),
                    scale,
                    d_both.as_mut_ptr() as *mut u32,
                    d_both.as_mut_ptr().add(n_out),
                    held_ptr,
                    prior,
                )
            },
            "hy4_route_topk",
        )?;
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
            "route d2h",
        )?;
        let ids = raw[..n_out].to_vec();
        let ws: Vec<f32> = raw[n_out..].iter().map(|&u| f32::from_bits(u)).collect();
        Ok(Some((ids, ws)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_moe_ffn_impl(
        &self,
        latent: &TensorHandle,
        g_sh: &TensorHandle,
        u_sh: &TensorHandle,
        experts_prefix: &str,
        routed_up_prefix: &str,
        shared_down_prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let tier = self.expert_tier.lock().expect("tier").clone();
        if let Some(tier) = tier {
            let (m, hidden) = latent.try_dims2("hy4_moe_ffn")?;
            let k = topk_ids.len() / m.max(1);
            if k == 0 || topk_weights.len() != topk_ids.len() {
                return Err(EngineError::InvalidArgument(
                    "hy4_moe_ffn: topk ids/weights do not match input".into(),
                ));
            }
            let n_expert = topk_ids
                .iter()
                .copied()
                .max()
                .map(|e| e as usize + 1)
                .unwrap_or(0);
            // Lossy decode routing (Basalt --route-tail-skip): an expert no GPU
            // holds is skipped when every window entry naming it ranks R or
            // lower by router weight in its token. Trades a little accuracy for
            // far fewer missed experts (the dominant decode cost). Decode only.
            let tail_skip = self.route_tail_skip;
            let mut ids: Vec<u32> = topk_ids.to_vec();
            let mut wts: Vec<f32> = topk_weights.to_vec();
            if tail_skip >= 1 && tail_skip < k && m * k <= 512 {
                let layer: usize = experts_prefix
                    .trim_start_matches("blk.")
                    .split('.')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let held = tier.held_experts(layer, n_expert);
                // weight rank of each entry within its token (heavier first)
                let mut tail = vec![false; m * k];
                for t in 0..m {
                    for j in 0..k {
                        let i = t * k + j;
                        let wi = wts[i];
                        let rank = (0..k)
                            .filter(|&jj| {
                                let wj = wts[t * k + jj];
                                wj > wi || (wj == wi && t * k + jj < i)
                            })
                            .count();
                        tail[i] = rank >= tail_skip;
                    }
                }
                // drop a non-resident expert only if EVERY entry naming it is tail
                for i in 0..m * k {
                    let e = ids[i] as usize;
                    if e >= n_expert || held[e] {
                        continue;
                    }
                    let all_tail = (0..m * k).filter(|&j| ids[j] == ids[i]).all(|j| tail[j]);
                    if all_tail {
                        ids[i] = u32::MAX;
                        wts[i] = 0.0;
                    }
                }
            }
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
            for t in 0..m {
                for j in 0..k {
                    let e = ids[t * k + j] as usize;
                    if e < n_expert {
                        by_expert[e].push((t, wts[t * k + j]));
                    }
                }
            }
            let x = Arc::new(self.buf(latent)?);
            let (moe, shared) = self.moe_blob_tier_with_shared(
                &x,
                &by_expert,
                experts_prefix,
                m,
                hidden,
                limit,
                &tier,
                Some((g_sh, u_sh, shared_down_prefix, profile)),
                None,
            )?;
            let moe = self.linear(&moe, routed_up_prefix, profile)?;
            let shared = shared.expect("shared_work produces Some");
            return self.add(&moe, &shared);
        }
        let moe = self.moe_blob(
            latent,
            experts_prefix,
            topk_ids,
            topk_weights,
            limit,
            profile,
        )?;
        let moe = self.linear(&moe, routed_up_prefix, profile)?;
        let shared = self.linear(&self.silu_mul(g_sh, u_sh)?, shared_down_prefix, profile)?;
        self.add(&moe, &shared)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attention_impl(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let (n_tokens, q_cols) = q.try_dims2("mla q")?;
        let row_len = k.try_dims2("mla k")?.1;
        let n_heads = q_cols / row_len;
        self.mla_attention_inner(
            Some(q),
            n_tokens,
            n_heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_block_impl(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        let generic = |s: &Self| {
            engine_core::mla_block_generic(
                s,
                q,
                k,
                layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                ctx,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
                sinks_prefix,
                window,
                selected,
            )
        };
        // the fused path needs the whole 3-D projections on the device
        let (Some(wk), Some(wv)) = self.weights_pair_opt(wk_b_prefix, wv_b_prefix) else {
            return generic(self);
        };
        let (t, q_cols) = (q.shape()[0], q.shape()[1]);
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        if heads == 0 || wk.cols() != nope || wv.cols() != kv_lora || wv.rows() != heads * value_mla
        {
            return generic(self);
        }
        // Direct Q8_0 MLA absorb & vproj: zero F32 dequant scratch and 4x less VRAM traffic!
        if let (
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wk_data,
                ..
            },
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                data: wv_data,
                ..
            },
        ) = (&*wk, &*wv)
        {
            if nope.is_multiple_of(32) && kv_lora.is_multiple_of(32) {
                if self.graph.mode() == graph::Mode::Replaying {
                    // Refresh `mla_attention_inner`'s host_input sites without launching kernels.
                    let _ = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    return self
                        .replaying()
                        .ok_or_else(|| EngineError::Backend("mla_block replay".into()));
                }
                let qb = self.buf(q)?;
                // Unabsorbed MLA FlashAttention-TC (`P-6a`): for dense/SWA prefill (`t >= 128`,
                // no sparse selection), expand only the `U` visible KV rows to `K_nope`/`V`
                // `[H, U, 128]` and run FlashAttention at `D_K=192, D_V=128` (3x less Q@K^T &
                // 4x less P@V FLOPs, skipping absorb & vproj on all `t` tokens!).
                if self.graph.mode() == graph::Mode::Idle
                    && std::env::var_os("LK_NO_UNABSORBED_MLA").is_none()
                    && std::env::var_os("LK_NO_MLA_TC").is_none()
                    && t >= 128
                    && kv_lora == 512
                    && nope == 128
                    && rope == 64
                    && value_mla == 128
                    && heads.is_multiple_of(16)
                    && selected.is_none_or(<[_]>::is_empty)
                {
                    let has_dev_sel = self
                        .pending_mla_sel
                        .lock()
                        .expect("pending_mla_sel")
                        .get(layer_prefix)
                        .is_some_and(|p| p.sel.n_rows == t && p.sel.max_sel > 0);
                    if !has_dev_sel {
                        if let Some(res) = self.try_mla_unabsorbed_prefill(
                            qb,
                            wk_data.as_ptr() as *const u8,
                            wv_data.as_ptr() as *const u8,
                            k,
                            layer_prefix,
                            ctx,
                            t,
                            heads,
                            kv_lora,
                            rope,
                            value_mla,
                            scale_dim,
                            sinks_prefix,
                            window,
                        )? {
                            return Ok(res);
                        }
                    }
                }
                // Direct FP16 absorb into `g_mla_q_fp16` and direct FP16 attn output
                // into `g_mla_attn_fp16` when TC FlashMLA-Prefill or sparse TC verify (`T >= 4`)
                // will run: skips FP32 scratch allocations AND `k_f32_to_fp16`!
                let can_direct_fp16 = t >= 4
                    && kv_lora == 512
                    && rope == 64
                    && heads.is_multiple_of(16)
                    && self
                        .kv
                        .read()
                        .expect("kv")
                        .get(layer_prefix)
                        .is_some_and(|l| {
                            matches!(
                                l.storage,
                                KvStorage::MlaInt8 { .. }
                                    | KvStorage::MlaFp8 { .. }
                                    | KvStorage::F16
                            )
                        })
                    && {
                        let (has_sparse_sel, max_kv_est) =
                            if let Some(lists) = selected.filter(|l| !l.is_empty()) {
                                (true, lists.iter().map(Vec::len).max().unwrap_or(0) as i32)
                            } else if let Some(p) = self
                                .pending_mla_sel
                                .lock()
                                .expect("pending_mla_sel")
                                .get(layer_prefix)
                                .filter(|p| p.sel.n_rows == t && p.sel.max_sel > 0)
                            {
                                (true, p.sel.max_sel as i32)
                            } else {
                                let mut m = ctx.seq_lens.iter().copied().max().unwrap_or(0);
                                if window > 0 && m > window as i32 {
                                    m = window as i32;
                                }
                                (false, m)
                            };
                        (t >= 9 && max_kv_est >= 32)
                            || (has_sparse_sel && t >= 4 && max_kv_est >= 256)
                    };
                let used_direct_fp16 = can_direct_fp16
                    && unsafe {
                        ffi::lk_mla_absorb_q8_to_fp16(
                            qb.as_ptr(),
                            wk_data.as_ptr() as *const u8,
                            t as i32,
                            heads as i32,
                            nope as i32,
                            kv_lora as i32,
                            rope as i32,
                        ) == 0
                    };
                let out = DeviceBuffer::alloc(t * heads * value_mla)?;
                if used_direct_fp16 && std::env::var_os("LK_NO_MLA_FP16_ATTN").is_none() {
                    let _ = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        true,
                    )?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                std::ptr::null(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8_fp16",
                    )?;
                } else if used_direct_fp16 {
                    let attn = self.mla_attention_inner(
                        None,
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    let ab = self.buf(&attn)?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                ab.as_ptr(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8",
                    )?;
                } else {
                    let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
                    check(
                        unsafe {
                            ffi::lk_mla_absorb_q8(
                                qb.as_ptr(),
                                wk_data.as_ptr() as *const u8,
                                absorbed.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                nope as i32,
                                kv_lora as i32,
                                rope as i32,
                            )
                        },
                        "mla_absorb_q8",
                    )?;
                    let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
                    let attn = self.mla_attention_inner(
                        Some(&qt),
                        t,
                        heads,
                        k,
                        layer_prefix,
                        ctx,
                        kv_lora,
                        scale_dim,
                        sinks_prefix,
                        window,
                        selected,
                        false,
                        false,
                    )?;
                    drop(qt);
                    let ab = self.buf(&attn)?;
                    check(
                        unsafe {
                            ffi::lk_mla_vproj_q8(
                                ab.as_ptr(),
                                wv_data.as_ptr() as *const u8,
                                out.as_mut_ptr(),
                                t as i32,
                                heads as i32,
                                value_mla as i32,
                                kv_lora as i32,
                            )
                        },
                        "mla_vproj_q8",
                    )?;
                }
                return Ok(self.tensor(vec![t, heads * value_mla], out));
            }
        }
        if self.graph.mode() == graph::Mode::Replaying {
            let _ = self.mla_attention_inner(
                None,
                t,
                heads,
                k,
                layer_prefix,
                ctx,
                kv_lora,
                scale_dim,
                sinks_prefix,
                window,
                selected,
                false,
                false,
            )?;
            return self
                .replaying()
                .ok_or_else(|| EngineError::Backend("mla_block f32 replay".into()));
        }
        // packed projections are dequantized into a scratch once per call
        let mut keep = Vec::new();
        let f32 = |w: &Arc<CudaWeight>, keep: &mut Vec<DeviceBuffer>| -> Result<*const f32> {
            match &**w {
                CudaWeight::F32 { data, .. } => Ok(data.as_ptr()),
                CudaWeight::Packed {
                    dtype,
                    data,
                    rows,
                    cols,
                    ..
                } => {
                    let scratch = DeviceBuffer::alloc(rows * cols)?;
                    let r = match dtype {
                        QuantType::Nvfp4 => unsafe {
                            ffi::lk_dequant_nvfp4(
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        other if crate::gguf_dtype_id(*other) >= 0 => unsafe {
                            ffi::lk_cuda_dequant_rows(
                                crate::gguf_dtype_id(*dtype),
                                data.as_ptr() as *const u8,
                                scratch.as_mut_ptr(),
                                *rows as i32,
                                *cols as i32,
                            )
                        },
                        _ => {
                            return Err(EngineError::Backend(format!(
                            "mla_block: {dtype:?} projections are not dequantizable on the device"
                        )))
                        }
                    };
                    check(r, "mla_block dequant")?;
                    let p = scratch.as_ptr();
                    keep.push(scratch);
                    Ok(p)
                }
                _ => Err(EngineError::Backend(
                    "mla_block: unsupported projection storage".into(),
                )),
            }
        };
        let wkd = f32(&wk, &mut keep)?;
        let wvd = f32(&wv, &mut keep)?;
        let qb = self.buf(q)?;
        let absorbed = DeviceBuffer::alloc(t * heads * (kv_lora + rope))?;
        // one block per (head, token): fine for decode; prefill tiles 16
        // tokens per block so each weight row is read once per tile
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_absorb_tiled(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_absorb(
                    qb.as_ptr(),
                    wkd,
                    absorbed.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    nope as i32,
                    kv_lora as i32,
                    rope as i32,
                )
            }
        };
        check(r, "mla_absorb")?;
        let qt = self.tensor_unrecorded(vec![t, heads * (kv_lora + rope)], absorbed);
        let attn = self.mla_attention_inner(
            Some(&qt),
            t,
            heads,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
            false,
            false,
        )?;
        let ab = self.buf(&attn)?;
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        let r = if t > 16 {
            unsafe {
                ffi::lk_mla_vproj_tiled(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        } else {
            unsafe {
                ffi::lk_mla_vproj(
                    ab.as_ptr(),
                    wvd,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            }
        };
        check(r, "mla_vproj")?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }

    pub(crate) fn hy4_indexer_pool_impl(
        &self,
        cache_prefix: &str,
        pool_slots: &[i32],
        ape_prefix: &str,
        n_pool: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        if n_pool == 0 || kpool > 8 || idx_dim > 1024 {
            return Ok(None);
        }
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(cache_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("hy4_indexer_pool: no KV cache for {cache_prefix}"))
            })?;
        if layer.storage != KvStorage::F32 {
            return Ok(None);
        }
        let ape_ids: Vec<u32> = (0..kpool as u32).collect();
        let ape = self.embedding(&ape_ids, ape_prefix)?;
        let d_slots = self.host_input_i32(pool_slots)?;
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let ape_b = self.buf(&ape)?;
        let out = DeviceBuffer::alloc(n_pool * idx_dim)?;
        check(
            unsafe {
                ffi::lk_hy4_indexer_pool(
                    layer.k.as_ptr(),
                    d_slots.as_ptr() as *const i32,
                    ape_b.as_ptr(),
                    n_pool as i32,
                    kpool as i32,
                    idx_dim as i32,
                    out.as_mut_ptr(),
                )
            },
            "hy4_indexer_pool",
        )?;
        Ok(Some(self.tensor(vec![n_pool, idx_dim], out)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_topk_impl(
        &self,
        iq: &TensorHandle,
        w: &TensorHandle,
        pooled: &TensorHandle,
        tok_seq: &[i32],
        tok_visible: &[i32],
        seq_pool_off: &[i32],
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let n_tokens = tok_seq.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let max_vis = tok_visible.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_pooled = self.buf(pooled)?;
        let d_tseq = self.host_input_i32(tok_seq)?;
        let d_tvis = self.host_input_i32(tok_visible)?;
        let d_soff = self.host_input_i32(seq_pool_off)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools_ptr = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts_ptr = unsafe { d_out_pools_ptr.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_indexer_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    d_pooled.as_ptr(),
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_soff.as_ptr() as *const i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools_ptr,
                    d_out_counts_ptr,
                )
            },
            "hy4_indexer_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_indexer_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_kv_norm_rope_impl(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        positions: &[u32],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = kv_pe.try_dims2("hy4_kv_norm_rope")?;
        if cols != kv_lora + rope_dim || positions.len() != t || !rope_dim.is_multiple_of(2) {
            let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
            let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
            let k_pe = self.rope(&k_pe, positions, theta, RopeType::Norm, rope_dim, rope_dim)?;
            return self.concat_cols(&c_kv, &k_pe);
        }
        let norm_w = self.weight(norm_prefix)?;
        let CudaWeight::F32 { data: nw, .. } = &*norm_w else {
            return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
        };
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let d_pos = self.host_input_i32(&pos_i32)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let src = self.buf(kv_pe)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_kv_norm_rope(
                    src.as_ptr(),
                    nw.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    t as i32,
                    kv_lora as i32,
                    rope_dim as i32,
                    theta,
                    eps,
                    out.as_mut_ptr(),
                )
            },
            "hy4_kv_norm_rope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_kv_norm_mrope_impl(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = kv_pe.try_dims2("hy4_kv_norm_mrope")?;
        if cols != kv_lora + rope_dim || mrope_pos.len() != t || !rope_dim.is_multiple_of(2) {
            let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
            let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
            let k_pe =
                self.rope_tail_mrope(&k_pe, mrope_pos, sections, 1, rope_dim, rope_dim, theta)?;
            return self.concat_cols(&c_kv, &k_pe);
        }
        let norm_w = self.weight(norm_prefix)?;
        let CudaWeight::F32 { data: nw, .. } = &*norm_w else {
            return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
        };
        let mut flat = Vec::with_capacity(t * 3);
        for p in mrope_pos {
            flat.push(p[0] as i32);
            flat.push(p[1] as i32);
            flat.push(p[2] as i32);
        }
        let d_pos = self.host_input_i32(&flat)?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let src = self.buf(kv_pe)?;
        let out = DeviceBuffer::alloc(t * cols)?;
        check(
            unsafe {
                ffi::lk_hy4_kv_norm_mrope(
                    src.as_ptr(),
                    nw.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    t as i32,
                    kv_lora as i32,
                    rope_dim as i32,
                    sections[1] as i32,
                    sections[2] as i32,
                    theta,
                    eps,
                    out.as_mut_ptr(),
                )
            },
            "hy4_kv_norm_mrope",
        )?;
        Ok(self.tensor(vec![t, cols], out))
    }

    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_update_pools_common(
        &self,
        layer_prefix: &str,
        src: IndexerKeySrc<'_>,
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        if kpool == 0 || kpool > 8 || idx_dim == 0 || idx_dim > 512 || !idx_dim.is_multiple_of(2) {
            return Ok(false);
        }
        let op_name = match src {
            IndexerKeySrc::Combined(_) => "hy4_indexer_update_pools",
            IndexerKeySrc::Split(_, _) => "hy4_indexer_update_pools_split",
        };
        let main_kv = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("{op_name}: no KV cache for {layer_prefix}"))
            })?;
        let bs = main_kv.block_size;
        let num_blocks = main_kv.num_blocks;
        if !bs.is_multiple_of(kpool) {
            return Ok(false);
        }
        let pools_per_block = bs / kpool;
        let idx_layer = {
            let existing = self
                .hy4_idx_pools
                .read()
                .expect("hy4 idx")
                .get(layer_prefix)
                .cloned();
            if let Some(l) = existing.filter(|l| {
                l.num_blocks == num_blocks
                    && l.block_size == bs
                    && l.kpool == kpool
                    && l.idx_dim == idx_dim
            }) {
                l
            } else {
                let mut map = self.hy4_idx_pools.write().expect("hy4 idx");
                let entry = map
                    .get(layer_prefix)
                    .filter(|l| {
                        l.num_blocks == num_blocks
                            && l.block_size == bs
                            && l.kpool == kpool
                            && l.idx_dim == idx_dim
                    })
                    .cloned();
                if let Some(l) = entry {
                    l
                } else {
                    let pool_floats = (num_blocks * pools_per_block * idx_dim).div_ceil(2);
                    let pool_f16 = DeviceBuffer::zeroed(pool_floats)?;
                    let l = Arc::new(Hy4IdxPoolLayer {
                        num_blocks,
                        block_size: bs,
                        kpool,
                        pools_per_block,
                        idx_dim,
                        pool_f16,
                        stage: Mutex::new(IdxStageState::new(2 * idx_dim)?),
                    });
                    let replaced = map
                        .insert(layer_prefix.to_string(), Arc::clone(&l))
                        .is_some();
                    if replaced {
                        bump_pool_drain_epoch();
                    }
                    l
                }
            }
        };

        let mut stage = idx_layer.stage.lock().expect("idx stage");
        let mut mem_srcs: Vec<i32> = Vec::new();
        let mut dst_pool_slots: Vec<i32> = Vec::new();
        let mut pool_pos: Vec<i32> = Vec::new();
        let mut pool_pos3: Vec<i32> = Vec::new();
        let use_mrope = ctx.seq_mrope.is_some() && ctx.mrope_sections[0] > 0;
        let mut copy_src_rows: Vec<i32> = Vec::new();
        let mut copy_dst_rows: Vec<i32> = Vec::new();

        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            if n_new == 0 {
                continue;
            }
            let kv_len = ctx.seq_lens[seq] as usize;
            let batch_start = kv_len - n_new;
            let seq_id = ctx.seq_ids.get(seq).copied().unwrap_or(seq as u64);
            let sslot = stage.slot_for(seq_id)?;
            let table = &ctx.block_tables[seq * ctx.max_blocks_per_seq..];

            // Any completed group g whose final member (g*kpool + kpool - 1) landed in this batch
            let g_first = batch_start / kpool;
            let g_end = kv_len / kpool;
            for gr in g_first..g_end {
                let g_base = gr * kpool;
                let g_last = g_base + kpool - 1;
                if g_last < batch_start || g_last >= kv_len {
                    continue;
                }
                for m in 0..kpool {
                    let p = g_base + m;
                    if p >= batch_start {
                        mem_srcs.push((qs + (p - batch_start)) as i32);
                    } else {
                        let st_row = sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS);
                        mem_srcs.push(-(1 + st_row as i32));
                    }
                }
                let blk = table[gr / pools_per_block];
                dst_pool_slots.push(blk * pools_per_block as i32 + (gr % pools_per_block) as i32);
                if use_mrope {
                    let p3 = ctx.mrope_for_seq_cell(seq, g_base);
                    pool_pos3.push(p3[0] as i32);
                    pool_pos3.push(p3[1] as i32);
                    pool_pos3.push(p3[2] as i32);
                } else {
                    pool_pos.push(g_base as i32);
                }
            }

            // Stage the trailing min(n_new, IDX_STAGE_ROWS) rows into mod-16 staging
            // AFTER pooling so speculative verify rollback never clobbers committed prefix rows.
            let keep_tail = n_new.min(IDX_STAGE_ROWS);
            let tail_start = n_new - keep_tail;
            for j in tail_start..n_new {
                let p = batch_start + j;
                copy_src_rows.push((qs + j) as i32);
                copy_dst_rows.push((sslot * IDX_STAGE_ROWS + (p % IDX_STAGE_ROWS)) as i32);
            }
        }

        if !dst_pool_slots.is_empty() {
            let ape_w = self.weight(ape_prefix)?;
            let _ape_fallback_handle: Option<TensorHandle>;
            let ape_ptr: *const f32 = match &*ape_w {
                CudaWeight::F32 {
                    data, rows, cols, ..
                } if *rows >= kpool && *cols == idx_dim => data.as_ptr(),
                _ => {
                    let ape_ids: Vec<u32> = (0..kpool as u32).collect();
                    let ape = self.embedding(&ape_ids, ape_prefix)?;
                    let ptr = self.buf(&ape)?.as_ptr();
                    _ape_fallback_handle = Some(ape);
                    ptr
                }
            };
            let norm_w = self.weight(norm_prefix)?;
            let CudaWeight::F32 { data: norm_b, .. } = &*norm_w else {
                return Err(EngineError::MissingWeight(format!("{norm_prefix} (f32)")));
            };
            let d_mems = self.host_input_i32(&mem_srcs)?;
            let d_dsts = self.host_input_i32(&dst_pool_slots)?;
            match (src, use_mrope) {
                (IndexerKeySrc::Combined(vg_buf), true) => {
                    let d_ppos3 = self.host_input_i32(&pool_pos3)?;
                    check(
                        unsafe {
                            ffi::lk_hy4_idx_pool_fuse_mrope_f16(
                                vg_buf.as_ptr(),
                                stage.buf.as_ptr(),
                                d_mems.as_ptr() as *const i32,
                                d_dsts.as_ptr() as *const i32,
                                d_ppos3.as_ptr() as *const i32,
                                ape_ptr,
                                norm_b.as_ptr(),
                                dst_pool_slots.len() as i32,
                                kpool as i32,
                                idx_dim as i32,
                                rope_dim as i32,
                                ctx.mrope_sections[1] as i32,
                                ctx.mrope_sections[2] as i32,
                                rope_theta,
                                eps,
                                idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                            )
                        },
                        "hy4_idx_pool_fuse_mrope_f16",
                    )?;
                }
                (IndexerKeySrc::Combined(vg_buf), false) => {
                    let d_ppos = self.host_input_i32(&pool_pos)?;
                    check(
                        unsafe {
                            ffi::lk_hy4_idx_pool_fuse_f16(
                                vg_buf.as_ptr(),
                                stage.buf.as_ptr(),
                                d_mems.as_ptr() as *const i32,
                                d_dsts.as_ptr() as *const i32,
                                d_ppos.as_ptr() as *const i32,
                                ape_ptr,
                                norm_b.as_ptr(),
                                dst_pool_slots.len() as i32,
                                kpool as i32,
                                idx_dim as i32,
                                rope_dim as i32,
                                rope_theta,
                                eps,
                                idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                            )
                        },
                        "hy4_idx_pool_fuse_f16",
                    )?;
                }
                (IndexerKeySrc::Split(v_buf, g_buf), true) => {
                    let d_ppos3 = self.host_input_i32(&pool_pos3)?;
                    check(
                        unsafe {
                            ffi::lk_hy4_idx_pool_fuse_split_mrope_f16(
                                v_buf.as_ptr(),
                                g_buf.as_ptr(),
                                stage.buf.as_ptr(),
                                d_mems.as_ptr() as *const i32,
                                d_dsts.as_ptr() as *const i32,
                                d_ppos3.as_ptr() as *const i32,
                                ape_ptr,
                                norm_b.as_ptr(),
                                dst_pool_slots.len() as i32,
                                kpool as i32,
                                idx_dim as i32,
                                rope_dim as i32,
                                ctx.mrope_sections[1] as i32,
                                ctx.mrope_sections[2] as i32,
                                rope_theta,
                                eps,
                                idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                            )
                        },
                        "hy4_idx_pool_fuse_split_mrope_f16",
                    )?;
                }
                (IndexerKeySrc::Split(v_buf, g_buf), false) => {
                    let d_ppos = self.host_input_i32(&pool_pos)?;
                    check(
                        unsafe {
                            ffi::lk_hy4_idx_pool_fuse_split_f16(
                                v_buf.as_ptr(),
                                g_buf.as_ptr(),
                                stage.buf.as_ptr(),
                                d_mems.as_ptr() as *const i32,
                                d_dsts.as_ptr() as *const i32,
                                d_ppos.as_ptr() as *const i32,
                                ape_ptr,
                                norm_b.as_ptr(),
                                dst_pool_slots.len() as i32,
                                kpool as i32,
                                idx_dim as i32,
                                rope_dim as i32,
                                rope_theta,
                                eps,
                                idx_layer.pool_f16.as_mut_ptr() as *mut c_void,
                            )
                        },
                        "hy4_idx_pool_fuse_split_f16",
                    )?;
                }
            }
        }

        if !copy_src_rows.is_empty() {
            let d_src = self.host_input_i32(&copy_src_rows)?;
            let d_dst = self.host_input_i32(&copy_dst_rows)?;
            match src {
                IndexerKeySrc::Combined(vg_buf) => check(
                    unsafe {
                        ffi::lk_hy4_idx_stage_copy(
                            vg_buf.as_ptr(),
                            stage.buf.as_mut_ptr(),
                            d_src.as_ptr() as *const i32,
                            d_dst.as_ptr() as *const i32,
                            copy_src_rows.len() as i32,
                            (2 * idx_dim) as i32,
                        )
                    },
                    "hy4_idx_stage_copy",
                )?,
                IndexerKeySrc::Split(v_buf, g_buf) => check(
                    unsafe {
                        ffi::lk_hy4_idx_stage_copy_split(
                            v_buf.as_ptr(),
                            g_buf.as_ptr(),
                            stage.buf.as_mut_ptr(),
                            d_src.as_ptr() as *const i32,
                            d_dst.as_ptr() as *const i32,
                            copy_src_rows.len() as i32,
                            idx_dim as i32,
                        )
                    },
                    "hy4_idx_stage_copy_split",
                )?,
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_update_pools_impl(
        &self,
        layer_prefix: &str,
        vg: &TensorHandle,
        _positions: &[u32],
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        let vg_buf = self.buf(vg)?;
        self.hy4_indexer_update_pools_common(
            layer_prefix,
            IndexerKeySrc::Combined(vg_buf),
            ctx,
            ape_prefix,
            norm_prefix,
            kpool,
            idx_dim,
            rope_dim,
            rope_theta,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_update_pools_split_impl(
        &self,
        layer_prefix: &str,
        v: &TensorHandle,
        g: &TensorHandle,
        _positions: &[u32],
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        let v_buf = self.buf(v)?;
        let g_buf = self.buf(g)?;
        self.hy4_indexer_update_pools_common(
            layer_prefix,
            IndexerKeySrc::Split(v_buf, g_buf),
            ctx,
            ape_prefix,
            norm_prefix,
            kpool,
            idx_dim,
            rope_dim,
            rope_theta,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_paged_topk_impl(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let Some(idx_layer) = self
            .hy4_idx_pools
            .read()
            .expect("hy4 idx")
            .get(layer_prefix)
            .cloned()
        else {
            return Ok(None);
        };
        let n_tokens = ctx.slot_mapping.len();
        if n_tokens == 0 || keep_pools == 0 {
            return Ok(Some(vec![Vec::new(); n_tokens]));
        }
        let mut tok_seq = vec![0i32; n_tokens];
        let mut tok_vis = vec![0i32; n_tokens];
        for seq in 0..ctx.seq_lens.len() {
            let qs = ctx.cu_seqlens_q[seq] as usize;
            let qe = ctx.cu_seqlens_q[seq + 1] as usize;
            let n_new = qe - qs;
            let kv_len = ctx.seq_lens[seq] as usize;
            let total_pools = kv_len / kpool;
            for j in 0..n_new {
                let t = qs + j;
                let rank = kv_len - n_new + j;
                tok_seq[t] = seq as i32;
                tok_vis[t] = (rank / kpool).min(total_pools) as i32;
            }
        }
        let max_vis = tok_vis.iter().copied().max().unwrap_or(0).max(1) as usize;
        let d_iq = self.buf(iq)?;
        let d_w = self.buf(w)?;
        let d_tseq = self.host_input_i32(&tok_seq)?;
        let d_tvis = self.host_input_i32(&tok_vis)?;
        let d_tables = self.graph.host_input_padded_i32(ctx.block_tables, 16384)?;
        let pools_elems = n_tokens * keep_pools;
        let d_packed = DeviceBuffer::alloc(pools_elems + n_tokens)?;
        let d_out_pools = d_packed.as_mut_ptr() as *mut i32;
        let d_out_counts = unsafe { d_out_pools.add(pools_elems) };
        check(
            unsafe {
                ffi::lk_hy4_idx_paged_topk(
                    d_iq.as_ptr(),
                    d_w.as_ptr(),
                    idx_layer.pool_f16.as_ptr() as *const c_void,
                    d_tseq.as_ptr() as *const i32,
                    d_tvis.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    idx_layer.pools_per_block as i32,
                    n_tokens as i32,
                    heads as i32,
                    idx_dim as i32,
                    keep_pools as i32,
                    max_vis as i32,
                    d_out_pools,
                    d_out_counts,
                )
            },
            "hy4_idx_paged_topk",
        )?;
        let mut h_packed = vec![0i32; pools_elems + n_tokens];
        flush_pending_cpu_moe();
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2h_stream(
                    h_packed.as_mut_ptr() as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    h_packed.len() * 4,
                )
            },
            "hy4_idx_paged_topk d2h",
        )?;
        let h_pools = &h_packed[..pools_elems];
        let h_counts = &h_packed[pools_elems..];
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let cnt = (h_counts[t] as usize).min(keep_pools);
            let row = &h_pools[t * keep_pools..t * keep_pools + cnt];
            out.push(row.iter().map(|&p| p as usize).collect());
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_paged_select_device_impl(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            false,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            let exported = export_rows
                .map(|r| vec![Vec::new(); r.len()])
                .unwrap_or_default();
            return Ok(Some(exported));
        };
        let n_tokens = sel.n_rows;
        // Copy back ONLY the few rows needed for DFly2 reuse (0 bytes D2H during prefill!).
        let exported = if let Some(rows) = export_rows {
            if rows.is_empty() {
                Vec::new()
            } else {
                flush_pending_cpu_moe();
                let mut h_nsel = vec![0i32; n_tokens];
                check(
                    unsafe {
                        ffi::lk_cuda_memcpy_d2h_stream(
                            h_nsel.as_mut_ptr() as *mut c_void,
                            sel.d_nsel.as_ptr() as *const c_void,
                            n_tokens * 4,
                        )
                    },
                    "hy4_idx_expand nsel d2h",
                )?;
                let mut out = Vec::with_capacity(rows.len());
                for &r in rows {
                    let ri = r as usize;
                    if ri >= n_tokens {
                        out.push(Vec::new());
                        continue;
                    }
                    let cnt = (h_nsel[ri].max(0) as usize).min(sel.max_sel);
                    let mut cells = vec![0i32; cnt];
                    if cnt > 0 {
                        check(
                            unsafe {
                                ffi::lk_cuda_memcpy_d2h_stream(
                                    cells.as_mut_ptr() as *mut c_void,
                                    (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel)
                                        as *const c_void,
                                    cnt * 4,
                                )
                            },
                            "hy4_idx_expand row d2h",
                        )?;
                    }
                    out.push(cells);
                }
                out
            }
        } else {
            Vec::new()
        };
        Ok(Some(exported))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hy4_indexer_paged_select_device_handle_impl(
        &self,
        layer_prefix: &str,
        iq: &TensorHandle,
        w: &TensorHandle,
        ctx: &ForwardContext,
        kpool: usize,
        heads: usize,
        idx_dim: usize,
        keep_pools: usize,
        max_sel: usize,
        export_rows: Option<&[u32]>,
    ) -> Result<Option<Option<SparseSelectionDevice>>> {
        let want_export = export_rows.is_some_and(|r| !r.is_empty());
        let Some(sel_opt) = self.run_hy4_indexer_paged_select_gpu(
            layer_prefix,
            iq,
            w,
            ctx,
            kpool,
            heads,
            idx_dim,
            keep_pools,
            max_sel,
            want_export,
        )?
        else {
            return Ok(None);
        };
        let Some(sel) = sel_opt else {
            return Ok(Some(None));
        };
        let Some(rows) = export_rows else {
            return Ok(Some(None));
        };
        if rows.is_empty() {
            return Ok(Some(None));
        }
        let n_tokens = sel.n_rows;
        let is_identity =
            rows.len() == n_tokens && rows.iter().enumerate().all(|(i, &r)| r as usize == i);
        if is_identity {
            // Common verify/decode path: share the already-computed GPU buffer with ZERO copy
            // and ZERO host sync!
            let handle = SparseSelectionDevice {
                num_rows: sel.n_rows,
                max_sel: sel.max_sel,
                data: sel,
            };
            return Ok(Some(Some(handle)));
        }
        // Prefill / subset export: compact only the requested rows on GPU via async D2D
        // (avoids retaining a 1024-row prefill table across steps, still ZERO host sync!).
        let n_exp = rows.len();
        let d_sel = DeviceBuffer::alloc_sparse_sel(n_exp * sel.max_sel)?;
        let d_nsel = DeviceBuffer::alloc_sparse_sel(n_exp)?;
        check(
            unsafe { ffi::lk_cuda_memset_async(d_nsel.as_mut_ptr() as *mut c_void, 0, n_exp * 4) },
            "hy4_idx_export memset nsel",
        )?;
        for (dst_i, &r) in rows.iter().enumerate() {
            let ri = r as usize;
            if ri >= n_tokens {
                continue;
            }
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_nsel.as_mut_ptr() as *mut i32).add(dst_i) as *mut c_void,
                        (sel.d_nsel.as_ptr() as *const i32).add(ri) as *const c_void,
                        4,
                    )
                },
                "hy4_idx_export nsel d2d",
            )?;
            check(
                unsafe {
                    ffi::lk_cuda_memcpy_d2d_stream(
                        (d_sel.as_mut_ptr() as *mut i32).add(dst_i * sel.max_sel) as *mut c_void,
                        (sel.d_sel.as_ptr() as *const i32).add(ri * sel.max_sel) as *const c_void,
                        sel.max_sel * 4,
                    )
                },
                "hy4_idx_export sel d2d",
            )?;
        }
        let compact = Arc::new(CudaSparseSel {
            d_sel,
            d_nsel,
            max_sel: sel.max_sel,
            n_rows: n_exp,
        });
        Ok(Some(Some(SparseSelectionDevice {
            num_rows: n_exp,
            max_sel: sel.max_sel,
            data: compact,
        })))
    }
}
