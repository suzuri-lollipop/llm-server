//! DSpark 3-stage speculative drafter CUDA operations: circular KV rings,
//! prefix snapshots, block attention, and greedy/stochastic chained heads.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use engine_core::{ComputeBackend, EngineError, Result, TensorHandle};

use crate::dsv41::{copy_linear_to_ring_d2d, copy_ring_to_linear_d2d};
use crate::ffi;
use crate::kv::{DsparkRingCuda, DsparkSnapshotLayer};
use crate::memory::{check, DeviceBuffer};
use crate::tier::flush_pending_cpu_moe;
use crate::{CudaBackend, CudaWeight};

type MarkovW1Spec = (i32, *const u8, usize, usize, Arc<CudaWeight>);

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

    fn resolve_dspark_markov_w1(&self, has_markov: bool) -> Option<Option<MarkovW1Spec>> {
        if !has_markov {
            return Some(None);
        }
        let w1 = self.weight("dspark.markov_w1").ok()?;
        let spec = match &*w1 {
            CudaWeight::F32 {
                rows, cols, data, ..
            } => (0i32, data.as_ptr() as *const u8, *rows, *cols),
            CudaWeight::Packed {
                dtype,
                rows,
                cols,
                data,
            } => {
                let dt = crate::gguf_dtype_id(*dtype);
                if dt < 0 {
                    return None;
                }
                (dt, data.as_ptr() as *const u8, *rows, *cols)
            }
            _ => return None,
        };
        Some(Some((spec.0, spec.1, spec.2, spec.3, w1)))
    }

    #[allow(clippy::too_many_arguments)]
    fn dspark_chain_step_logits(
        &self,
        h_pre: &TensorHandle,
        base_logits: &TensorHandle,
        bsz: usize,
        w: usize,
        step: usize,
        s_idx: usize,
        d_prev_ids: *const u32,
        markov_w1: &Option<MarkovW1Spec>,
        d_out_confs: Option<&DeviceBuffer>,
        profile: engine_core::KernelDispatchProfile,
        embed_label: &str,
        conf_label: &str,
    ) -> Result<TensorHandle> {
        let h_step = if bsz == 1 {
            self.slice_rows(h_pre, step, 1)?
        } else {
            let row_ids: Vec<u32> = (0..bsz).map(|bi| (bi * w + step) as u32).collect();
            self.gather_rows(h_pre, &row_ids)?
        };

        let m_opt = if let Some((w1_dt, w1_ptr, w1_rows, w1_cols, _)) = markov_w1 {
            let m_buf = DeviceBuffer::alloc(bsz * *w1_cols)?;
            check(
                unsafe {
                    ffi::lk_dspark_gather_embed_u32(
                        *w1_dt,
                        *w1_ptr,
                        d_prev_ids,
                        m_buf.as_mut_ptr(),
                        bsz as i32,
                        *w1_cols as i32,
                        *w1_rows as i32,
                    )
                },
                embed_label,
            )?;
            Some(self.tensor(vec![bsz, *w1_cols], m_buf))
        } else {
            None
        };

        if let Some(conf_buf) = d_out_confs {
            let conf_in = match &m_opt {
                Some(m) => self.concat_cols(&h_step, m)?,
                None => h_step,
            };
            let clog = self.linear(&conf_in, "dspark.conf_proj", profile)?;
            let cprob = self.sigmoid(&clog)?;
            let cprob_b = self.buf(&cprob)?;
            check(
                unsafe {
                    ffi::lk_copy_f32(
                        cprob_b.as_ptr(),
                        conf_buf.as_mut_ptr().add(s_idx * bsz),
                        bsz,
                    )
                },
                conf_label,
            )?;
        }

        let base_step = if bsz == 1 {
            self.slice_rows(base_logits, step, 1)?
        } else {
            let row_ids: Vec<u32> = (0..bsz).map(|bi| (bi * w + step) as u32).collect();
            self.gather_rows(base_logits, &row_ids)?
        };
        if let Some(m) = m_opt {
            let delta = self.linear(&m, "dspark.markov_w2", profile)?;
            self.add(&base_step, &delta)
        } else {
            Ok(base_step)
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn dspark_chain_head_impl(
        &self,
        h_pre: &TensorHandle,
        base_logits: &TensorHandle,
        seeds: &[u32],
        bsz: usize,
        w: usize,
        i_beg: usize,
        conf_threshold: f32,
        has_markov: bool,
        has_conf: bool,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<Vec<u32>>, Vec<Vec<f32>>)>> {
        if self.graph.mode() != crate::graph::Mode::Idle
            || bsz == 0
            || bsz > 32
            || w <= i_beg
            || seeds.len() != bsz
        {
            return Ok(None);
        }
        let n_steps = w - i_beg;
        let (_, vocab) = base_logits.try_dims2("dspark_chain_head base_logits")?;
        let Some(markov_w1_info) = self.resolve_dspark_markov_w1(has_markov) else {
            return Ok(None);
        };

        let seed_bytes: Vec<u8> = seeds.iter().flat_map(|s| s.to_le_bytes()).collect();
        let d_prev_ids = DeviceBuffer::from_bytes(&seed_bytes)?;
        let d_out_toks = DeviceBuffer::alloc(n_steps * bsz)?;
        let d_out_confs = if has_conf {
            Some(DeviceBuffer::alloc(n_steps * bsz)?)
        } else {
            None
        };

        for (s_idx, step) in (i_beg..w).enumerate() {
            let logits_step = self.dspark_chain_step_logits(
                h_pre,
                base_logits,
                bsz,
                w,
                step,
                s_idx,
                d_prev_ids.as_ptr() as *const u32,
                &markov_w1_info,
                d_out_confs.as_ref(),
                profile,
                "dspark_gather_embed_u32",
                "dspark conf copy",
            )?;
            let logits_b = self.buf(&logits_step)?;
            check(
                unsafe {
                    ffi::lk_dspark_argmax_step_u32(
                        logits_b.as_ptr(),
                        d_prev_ids.as_mut_ptr() as *mut u32,
                        (d_out_toks.as_mut_ptr() as *mut u32).add(s_idx * bsz),
                        bsz as i32,
                        vocab as i32,
                    )
                },
                "dspark_argmax_step_u32",
            )?;
        }

        // Single D2H sync for all `n_steps` tokens + confidences!
        flush_pending_cpu_moe();
        let total = n_steps * bsz;
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let need_u32 = if d_out_confs.is_some() {
            total * 2
        } else {
            total
        };
        let host = pinned.as_u32_slice_mut(need_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    d_out_toks.as_ptr() as *const c_void,
                    total * 4,
                )
            },
            "dspark chain toks d2h",
        )?;
        if let Some(ref conf_buf) = d_out_confs {
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(total) as *mut c_void,
                        conf_buf.as_ptr() as *const c_void,
                        total * 4,
                    )
                },
                "dspark chain confs d2h",
            )?;
        }
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dspark chain head sync",
        )?;

        let mut out_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_steps); bsz];
        let mut out_confs: Vec<Vec<f32>> = vec![Vec::with_capacity(n_steps); bsz];
        let mut alive = vec![true; bsz];
        for s_idx in 0..n_steps {
            let step = i_beg + s_idx;
            for bi in 0..bsz {
                if !alive[bi] {
                    continue;
                }
                let c = if d_out_confs.is_some() {
                    f32::from_bits(host[total + s_idx * bsz + bi])
                } else {
                    1.0f32
                };
                if step > i_beg && c < conf_threshold {
                    alive[bi] = false;
                    continue;
                }
                out_tokens[bi].push(host[s_idx * bsz + bi]);
                out_confs[bi].push(c);
            }
        }
        Ok(Some((out_tokens, out_confs)))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn dspark_chain_head_stochastic_impl(
        &self,
        h_pre: &TensorHandle,
        base_logits: &TensorHandle,
        seeds: &[u32],
        bsz: usize,
        w: usize,
        i_beg: usize,
        conf_threshold: f32,
        has_markov: bool,
        has_conf: bool,
        sampling: &[engine_core::SamplingParams],
        step_seeds: &[u64],
        max_k: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<Vec<u32>>,
            Vec<Vec<f32>>,
            Vec<Vec<engine_core::DraftSparseDist>>,
        )>,
    > {
        let supp_cap = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != crate::graph::Mode::Idle
            || bsz == 0
            || bsz > 32
            || w <= i_beg
            || seeds.len() != bsz
            || sampling.len() != bsz
            || step_seeds.len() < bsz * max_k
            || max_k < (w - i_beg)
            || sampling
                .iter()
                .any(|sp| sp.min_p > 0.0 || sp.min_k > 1 || sp.top_k > supp_cap)
        {
            return Ok(None);
        }
        let n_steps = w - i_beg;
        let (_, vocab) = base_logits.try_dims2("dspark_chain_head_stochastic base_logits")?;
        let Some(markov_w1_info) = self.resolve_dspark_markov_w1(has_markov) else {
            return Ok(None);
        };

        let off_prev = 0usize;
        let len_prev = bsz * 4;
        let off_temps = (off_prev + len_prev + 15) & !15;
        let len_temps = bsz * 4;
        let off_topks = (off_temps + len_temps + 15) & !15;
        let len_topks = bsz * 4;
        let off_topps = (off_topks + len_topks + 15) & !15;
        let len_topps = bsz * 4;
        let off_seeds = (off_topps + len_topps + 15) & !15;
        let len_seeds = n_steps * bsz * 8;
        let total_meta = (off_seeds + len_seeds + 15) & !15;
        let d_meta = crate::memory::upload_async_with(total_meta, total_meta.div_ceil(4), |dst| {
            for (bi, &seed_id) in seeds.iter().enumerate() {
                dst[off_prev + bi * 4..off_prev + (bi + 1) * 4]
                    .copy_from_slice(&seed_id.to_le_bytes());
            }
            for (bi, sp) in sampling.iter().enumerate() {
                dst[off_temps + bi * 4..off_temps + (bi + 1) * 4]
                    .copy_from_slice(&sp.temperature.to_le_bytes());
                dst[off_topks + bi * 4..off_topks + (bi + 1) * 4]
                    .copy_from_slice(&(sp.top_k as i32).to_le_bytes());
                dst[off_topps + bi * 4..off_topps + (bi + 1) * 4]
                    .copy_from_slice(&sp.top_p.to_le_bytes());
            }
            let mut at = off_seeds;
            for s_idx in 0..n_steps {
                for bi in 0..bsz {
                    dst[at..at + 8].copy_from_slice(&step_seeds[bi * max_k + s_idx].to_le_bytes());
                    at += 8;
                }
            }
        })?;
        let d_prev_ids = unsafe { (d_meta.as_mut_ptr() as *mut u8).add(off_prev) as *mut u32 };
        let d_temps = unsafe { (d_meta.as_ptr() as *const u8).add(off_temps) as *const f32 };
        let d_top_ks = unsafe { (d_meta.as_ptr() as *const u8).add(off_topks) as *const i32 };
        let d_top_ps = unsafe { (d_meta.as_ptr() as *const u8).add(off_topps) as *const f32 };
        let d_seeds = unsafe { (d_meta.as_ptr() as *const u8).add(off_seeds) as *const u64 };

        let total = n_steps * bsz;
        let d_out_toks = DeviceBuffer::alloc(total)?;
        let d_out_nsupp = DeviceBuffer::alloc(total)?;
        let d_out_draft_prob = DeviceBuffer::alloc(total)?;
        let d_out_ids = DeviceBuffer::alloc(total * supp_cap)?;
        let d_out_probs = DeviceBuffer::alloc(total * supp_cap)?;
        let d_out_confs = if has_conf {
            Some(DeviceBuffer::alloc(total)?)
        } else {
            None
        };

        for (s_idx, step) in (i_beg..w).enumerate() {
            let logits_step = self.dspark_chain_step_logits(
                h_pre,
                base_logits,
                bsz,
                w,
                step,
                s_idx,
                d_prev_ids as *const u32,
                &markov_w1_info,
                d_out_confs.as_ref(),
                profile,
                "dspark_gather_embed_u32 (stoch)",
                "dspark conf copy (stoch)",
            )?;
            let logits_b = self.buf(&logits_step)?;
            check(
                unsafe {
                    ffi::lk_dspark_stochastic_step_u32(
                        logits_b.as_ptr(),
                        bsz as i32,
                        vocab as i32,
                        d_temps,
                        d_top_ks,
                        d_top_ps,
                        d_seeds.add(s_idx * bsz),
                        d_prev_ids,
                        (d_out_toks.as_mut_ptr() as *mut u32).add(s_idx * bsz),
                        (d_out_nsupp.as_mut_ptr() as *mut u32).add(s_idx * bsz),
                        (d_out_ids.as_mut_ptr() as *mut u32).add(s_idx * bsz * supp_cap),
                        d_out_probs.as_mut_ptr().add(s_idx * bsz * supp_cap),
                        d_out_draft_prob.as_mut_ptr().add(s_idx * bsz),
                    )
                },
                "dspark_stochastic_step_u32",
            )?;
        }

        // Single D2H sync for all `n_steps` tokens, confidences, and sparse Q distributions!
        flush_pending_cpu_moe();
        let off_toks = 0usize;
        let off_nsupp = total;
        let off_dprob = total * 2;
        let off_conf = total * 3;
        let off_ids = total * if d_out_confs.is_some() { 4 } else { 3 };
        let off_probs = off_ids + total * supp_cap;
        let need_u32 = off_probs + total * supp_cap;

        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let host = pinned.as_u32_slice_mut(need_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_toks) as *mut c_void,
                    d_out_toks.as_ptr() as *const c_void,
                    total * 4,
                )
            },
            "dspark stoch toks d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_nsupp) as *mut c_void,
                    d_out_nsupp.as_ptr() as *const c_void,
                    total * 4,
                )
            },
            "dspark stoch nsupp d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_dprob) as *mut c_void,
                    d_out_draft_prob.as_ptr() as *const c_void,
                    total * 4,
                )
            },
            "dspark stoch dprob d2h",
        )?;
        if let Some(ref conf_buf) = d_out_confs {
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(off_conf) as *mut c_void,
                        conf_buf.as_ptr() as *const c_void,
                        total * 4,
                    )
                },
                "dspark stoch confs d2h",
            )?;
        }
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_ids) as *mut c_void,
                    d_out_ids.as_ptr() as *const c_void,
                    total * supp_cap * 4,
                )
            },
            "dspark stoch ids d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_probs) as *mut c_void,
                    d_out_probs.as_ptr() as *const c_void,
                    total * supp_cap * 4,
                )
            },
            "dspark stoch probs d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dspark stoch chain head sync",
        )?;

        let mut out_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_steps); bsz];
        let mut out_confs: Vec<Vec<f32>> = vec![Vec::with_capacity(n_steps); bsz];
        let mut out_dists: Vec<Vec<engine_core::DraftSparseDist>> =
            vec![Vec::with_capacity(n_steps); bsz];
        let mut alive = vec![true; bsz];
        for s_idx in 0..n_steps {
            let step = i_beg + s_idx;
            for bi in 0..bsz {
                if !alive[bi] {
                    continue;
                }
                let flat_i = s_idx * bsz + bi;
                let c = if d_out_confs.is_some() {
                    f32::from_bits(host[off_conf + flat_i])
                } else {
                    1.0f32
                };
                if step > i_beg && c < conf_threshold {
                    alive[bi] = false;
                    continue;
                }
                let tok = host[off_toks + flat_i];
                let nsupp = (host[off_nsupp + flat_i] as usize).min(supp_cap);
                let dprob = f32::from_bits(host[off_dprob + flat_i]);
                let base_q = flat_i * supp_cap;
                let ids = host[off_ids + base_q..off_ids + base_q + nsupp].to_vec();
                let probs = host[off_probs + base_q..off_probs + base_q + nsupp]
                    .iter()
                    .map(|&u| f32::from_bits(u))
                    .collect();
                out_tokens[bi].push(tok);
                out_confs[bi].push(c);
                out_dists[bi].push(engine_core::DraftSparseDist {
                    ids,
                    probs,
                    drafted_prob: dprob,
                });
            }
        }
        Ok(Some((out_tokens, out_confs, out_dists)))
    }
}
