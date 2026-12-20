//! DFly2 speculative drafter CUDA operations: piecewise CUDA graph capture/replay,
//! confidence & screened-sampling heads, chained multi-step heads, and block MLA.

use std::ffi::c_void;
use std::sync::Arc;

use engine_core::{
    ComputeBackend, EngineError, QuantType, Result, SamplingParams, SparseSelectionDevice,
    TensorHandle,
};

use crate::kv::{CudaSparseSel, KvStorage};
use crate::memory::{bump_pool_drain_epoch, check, DeviceBuffer};
use crate::tier::flush_pending_cpu_moe;
use crate::{ffi, graph, CudaBackend, CudaWeight, DflyGraphSlot, MappedHostSlice};

type DflyConfSampleOut = (Vec<f32>, Vec<u32>, Vec<engine_core::DraftSparseDist>);
type DflyGraphSparseOut = (
    TensorHandle,
    Option<Vec<Vec<Option<(engine_core::SparseSelectionDevice, usize)>>>>,
);

impl CudaBackend {
    fn resolve_dfly_q8_embd(
        &self,
        embd_prefix: &str,
    ) -> Option<(*const u8, usize, usize, Option<Arc<MappedHostSlice>>)> {
        let emb_w = self.weight(embd_prefix).ok()?;
        let (ptr, rows, cols, keep) = match &*emb_w {
            CudaWeight::Packed {
                dtype: QuantType::Q8_0,
                rows,
                cols,
                data,
            } => (data.as_ptr() as *const u8, *rows, *cols, None),
            CudaWeight::HostPacked {
                dtype: QuantType::Q8_0,
                ..
            } => {
                let mapped = self.try_map_host_q8_embd(embd_prefix)?;
                (mapped.dev_ptr, mapped.rows, mapped.cols, Some(mapped))
            }
            _ => return None,
        };
        if !cols.is_multiple_of(32) || rows == 0 {
            return None;
        }
        Some((ptr, rows, cols, keep))
    }

    #[allow(clippy::too_many_arguments)]
    fn dfly_hc_correlate_step(
        &self,
        state: &TensorHandle,
        prev_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        slot_idx: usize,
        eps: f32,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let rows: Vec<u32> = (0..bsz).map(|b| (b * width + slot_idx) as u32).collect();
        let slot = self.gather_rows(state, &rows)?;
        let c = self.concat_cols(
            &self.rmsnorm(&slot, "dfly.hc.hidden_norm", eps)?,
            &self.rmsnorm(prev_emb, "dfly.hc.embed_norm", eps)?,
        )?;
        let mut hc_gu = self.linears(&c, &["dfly.hc.gate", "dfly.hc.up"], profile)?;
        let hu = hc_gu.pop().unwrap();
        let hg = hc_gu.pop().unwrap();
        let hd = self.linear(&self.silu_mul(&hg, &hu)?, "dfly.hc.down", profile)?;
        self.add(&slot, &hd)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn dfly_head_two_steps_impl(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>)>> {
        let Some((mut probs, mut ids)) = self.dfly_head_n_steps_impl(
            state,
            seed_emb,
            bsz,
            width,
            2,
            eps,
            embd_prefix,
            head_prefix,
            profile,
        )?
        else {
            return Ok(None);
        };
        let ids1 = ids.pop().unwrap();
        let ids0 = ids.pop().unwrap();
        let probs1 = probs.pop().unwrap();
        let probs0 = probs.pop().unwrap();
        Ok(Some((probs0, ids0, probs1, ids1)))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn dfly_head_n_steps_impl(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        n_steps: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<u32>>)>> {
        if self.graph.mode() != graph::Mode::Idle
            || bsz == 0
            || bsz > 32
            || !(2..=5).contains(&n_steps)
            || width < n_steps + 1
        {
            return Ok(None);
        }
        let Some((emb_dev_ptr, vocab_rows, hidden, _keep_mapped)) =
            self.resolve_dfly_q8_embd(embd_prefix)
        else {
            return Ok(None);
        };

        let mut clog_handles: Vec<TensorHandle> = Vec::with_capacity(n_steps);
        let mut keys_handles: Vec<TensorHandle> = Vec::with_capacity(n_steps);
        let mut prev_emb = seed_emb.clone();

        for step in 0..n_steps {
            let corr =
                self.dfly_hc_correlate_step(state, &prev_emb, bsz, width, step + 1, eps, profile)?;
            let Some(keys) = self.argmax_linear_device(&corr, head_prefix, profile)? else {
                return Ok(None);
            };
            let clog = self.linear(&corr, "dfly.conf.proj", profile)?;
            let clog = self.add_bias(&clog, "dfly.conf.bias")?;
            if step + 1 < n_steps {
                let keys_buf = self.buf(&keys)?;
                let next_emb_buf = DeviceBuffer::alloc(bsz * hidden)?;
                check(
                    unsafe {
                        ffi::lk_embed_q8_from_argmax_keys(
                            emb_dev_ptr,
                            keys_buf.as_ptr() as *const u64,
                            next_emb_buf.as_mut_ptr(),
                            bsz as i32,
                            hidden as i32,
                            vocab_rows as i32,
                        )
                    },
                    "dfly_n_steps embed_q8_from_argmax_keys",
                )?;
                prev_emb = self.tensor(vec![bsz, hidden], next_emb_buf);
            }
            clog_handles.push(clog);
            keys_handles.push(keys);
        }

        // Single async D2H + 1 stream sync for all `n_steps`!
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = n_steps * bsz * 3;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        for (s, h) in clog_handles.iter().enumerate() {
            let cb = self.buf(h)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(s * bsz) as *mut c_void,
                        cb.as_ptr() as *const c_void,
                        bsz * 4,
                    )
                },
                "dfly_n_steps clog d2h",
            )?;
        }
        let keys_base = n_steps * bsz;
        for (s, h) in keys_handles.iter().enumerate() {
            let kb = self.buf(h)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(keys_base + s * bsz * 2) as *mut c_void,
                        kb.as_ptr() as *const c_void,
                        bsz * 8,
                    )
                },
                "dfly_n_steps keys d2h",
            )?;
        }
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly_n_steps head sync",
        )?;
        let mut probs_all = Vec::with_capacity(n_steps);
        let mut ids_all = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let mut probs = Vec::with_capacity(bsz);
            let mut ids = Vec::with_capacity(bsz);
            for i in 0..bsz {
                let v = f32::from_bits(host[s * bsz + i]);
                probs.push(1.0 / (1.0 + (-v).exp()));
                let off = keys_base + s * bsz * 2 + i * 2;
                let k = (host[off] as u64) | ((host[off + 1] as u64) << 32);
                ids.push(!(k as u32));
            }
            probs_all.push(probs);
            ids_all.push(ids);
        }
        Ok(Some((probs_all, ids_all)))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn dfly_head_two_steps_sampled_impl(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        params: &[SamplingParams],
        seeds_step0: &[u64],
        seeds_step1: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<f32>,
            Vec<u32>,
            Vec<engine_core::DraftSparseDist>,
            Vec<f32>,
            Vec<u32>,
            Vec<engine_core::DraftSparseDist>,
        )>,
    > {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle
            || bsz == 0
            || bsz > 32
            || width < 3
            || params.len() != bsz
            || seeds_step0.len() != bsz
            || seeds_step1.len() != bsz
        {
            return Ok(None);
        }
        let Some((emb_dev_ptr, vocab_rows, hidden, _keep_mapped)) =
            self.resolve_dfly_q8_embd(embd_prefix)
        else {
            return Ok(None);
        };

        // Step 0: slot 1 + seed_emb -> hc -> conf0 + screened stochastic Q0 & keys0 (d_0 ~ Q0)
        let corr0 = self.dfly_hc_correlate_step(state, seed_emb, bsz, width, 1, eps, profile)?;
        let Some((keys0_buf, packed0_buf)) =
            self.screen2_sample_device(&corr0, head_prefix, params, seeds_step0)?
        else {
            return Ok(None);
        };
        let clog0 = self.linear(&corr0, "dfly.conf.proj", profile)?;
        let clog0 = self.add_bias(&clog0, "dfly.conf.bias")?;

        // Zero-sync device-side Q8_0 embedding lookup for the SAMPLED token d_0!
        let prev_emb1_buf = DeviceBuffer::alloc(bsz * hidden)?;
        check(
            unsafe {
                ffi::lk_embed_q8_from_argmax_keys(
                    emb_dev_ptr,
                    keys0_buf.as_ptr() as *const u64,
                    prev_emb1_buf.as_mut_ptr(),
                    bsz as i32,
                    hidden as i32,
                    vocab_rows as i32,
                )
            },
            "dfly sampled embed_q8_from_argmax_keys",
        )?;
        let prev_emb1 = self.tensor(vec![bsz, hidden], prev_emb1_buf);

        // Step 1: slot 2 + emb(d_0) -> hc -> conf1 + screened stochastic Q1 & keys1 (d_1 ~ Q1)
        let corr1 = self.dfly_hc_correlate_step(state, &prev_emb1, bsz, width, 2, eps, profile)?;
        let Some((keys1_buf, packed1_buf)) =
            self.screen2_sample_device(&corr1, head_prefix, params, seeds_step1)?
        else {
            return Ok(None);
        };
        let clog1 = self.linear(&corr1, "dfly.conf.proj", profile)?;
        let clog1 = self.add_bias(&clog1, "dfly.conf.bias")?;

        // Single async pinned D2H + 1 stream sync for both stochastic steps!
        let clog0_buf = self.buf(&clog0)?;
        let clog1_buf = self.buf(&clog1)?;
        let packed_u32 = bsz * (2 + 2 * MAX_SUPP);
        let off_clog1 = bsz;
        let off_keys0 = bsz * 2;
        let off_keys1 = bsz * 4;
        let off_pack0 = bsz * 6;
        let off_pack1 = off_pack0 + packed_u32;
        let total_u32 = off_pack1 + packed_u32;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let host = pinned.as_u32_slice_mut(total_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog0_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 sampled clog0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_clog1) as *mut c_void,
                    clog1_buf.as_ptr() as *const c_void,
                    bsz * 4,
                )
            },
            "dfly2 sampled clog1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_keys0) as *mut c_void,
                    keys0_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 sampled keys0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_keys1) as *mut c_void,
                    keys1_buf.as_ptr() as *const c_void,
                    bsz * 8,
                )
            },
            "dfly2 sampled keys1 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_pack0) as *mut c_void,
                    packed0_buf.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly2 sampled pack0 d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(off_pack1) as *mut c_void,
                    packed1_buf.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly2 sampled pack1 d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly2 two-step sampled sync",
        )?;
        let mut probs0 = Vec::with_capacity(bsz);
        let mut probs1 = Vec::with_capacity(bsz);
        for i in 0..bsz {
            let v0 = f32::from_bits(host[i]);
            probs0.push(1.0 / (1.0 + (-v0).exp()));
            let v1 = f32::from_bits(host[off_clog1 + i]);
            probs1.push(1.0 / (1.0 + (-v1).exp()));
        }
        let (ids0, dists0) = Self::unpack_screen2_q(
            &host[off_keys0..off_keys0 + bsz * 2],
            &host[off_pack0..off_pack0 + packed_u32],
            bsz,
        );
        let (ids1, dists1) = Self::unpack_screen2_q(
            &host[off_keys1..off_keys1 + bsz * 2],
            &host[off_pack1..off_pack1 + packed_u32],
            bsz,
        );
        Ok(Some((probs0, ids0, dists0, probs1, ids1, dists1)))
    }

    /// Release any cached DFly2 piecewise CUDA graph + fixed-address input slot so
    /// large prefill passes reclaim 100% of graph scratch VRAM before allocating.
    pub(crate) fn evict_dfly_graphs(&self) {
        if self
            .dfly_graph_cached
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            self.graph.forget(graph::DFLY_GRAPH_OWNER);
            self.dfly_graph_inputs
                .lock()
                .expect("dfly_graph_inputs")
                .clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dfly_conf_and_sample_impl(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<DflyConfSampleOut>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, _) = corrected.try_dims2("dfly_conf_and_sample")?;
        if m == 0 {
            return Ok(Some((Vec::new(), Vec::new(), Vec::new())));
        }
        let Some((d_keys, d_packed)) =
            self.screen2_sample_device(corrected, head_prefix, params, seeds)?
        else {
            return Ok(None);
        };
        let clog = self.linear(corrected, conf_proj_prefix, profile)?;
        let clog = self.add_bias(&clog, conf_bias_prefix)?;
        let clog_buf = self.buf(&clog)?;
        let packed_u32 = m * (2 + 2 * MAX_SUPP);
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let total_u32 = m + m * 2 + packed_u32;
        let host = pinned.as_u32_slice_mut(total_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog_buf.as_ptr() as *const c_void,
                    m * 4,
                )
            },
            "dfly conf+sample clog d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m) as *mut c_void,
                    d_keys.as_ptr() as *const c_void,
                    m * 8,
                )
            },
            "dfly conf+sample keys d2h",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m + m * 2) as *mut c_void,
                    d_packed.as_ptr() as *const c_void,
                    packed_u32 * 4,
                )
            },
            "dfly conf+sample packed d2h",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly conf+sample sync",
        )?;
        let mut probs = Vec::with_capacity(m);
        for &bits in &host[..m] {
            let v = f32::from_bits(bits);
            probs.push(1.0 / (1.0 + (-v).exp()));
        }
        let (ids, dists) =
            Self::unpack_screen2_q(&host[m..m + m * 2], &host[m + m * 2..total_u32], m);
        Ok(Some((probs, ids, dists)))
    }

    pub(crate) fn dfly_conf_and_argmax_impl(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, _) = corrected.try_dims2("dfly_conf_and_argmax")?;
        if m == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let Some(keys_handle) = self.argmax_linear_device(corrected, head_prefix, profile)? else {
            return Ok(None);
        };
        let clog = self.linear(corrected, conf_proj_prefix, profile)?;
        let clog = self.add_bias(&clog, conf_bias_prefix)?;
        let clog_buf = self.buf(&clog)?;
        let keys_buf = self.buf(&keys_handle)?;
        flush_pending_cpu_moe();
        let mut pinned = self.route_pinned.lock().expect("route pinned");
        let n_u32 = m + m * 2;
        let host = pinned.as_u32_slice_mut(n_u32)?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    clog_buf.as_ptr() as *const c_void,
                    m * 4,
                )
            },
            "dfly conf d2h async",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_d2h_async(
                    host.as_mut_ptr().add(m) as *mut c_void,
                    keys_buf.as_ptr() as *const c_void,
                    m * 8,
                )
            },
            "dfly keys d2h async",
        )?;
        check(
            unsafe { ffi::lk_cuda_stream_synchronize() },
            "dfly conf+argmax sync",
        )?;
        let mut probs = Vec::with_capacity(m);
        let mut ids = Vec::with_capacity(m);
        for i in 0..m {
            let v = f32::from_bits(host[i]);
            probs.push(1.0 / (1.0 + (-v).exp()));
            let lo = host[m + i * 2] as u64;
            let hi = host[m + i * 2 + 1] as u64;
            let key = lo | (hi << 32);
            ids.push(!(key as u32));
        }
        Ok(Some((probs, ids)))
    }

    pub(crate) fn dfly_graph_begin_impl(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        enabled: bool,
    ) -> Result<TensorHandle> {
        let (h, _) = self.dfly_graph_begin_sparse(tag, n_tokens, target_hidden, &[], enabled)?;
        Ok(h)
    }

    pub(crate) fn dfly_graph_begin_sparse_impl(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        target_selections_device: &[Vec<Option<(engine_core::SparseSelectionDevice, usize)>>],
        enabled: bool,
    ) -> Result<DflyGraphSparseOut> {
        if !enabled
            || self.options.disable_graphs
            || std::env::var_os("LK_NO_DFLY_GRAPH").is_some()
            || self.graph.mode() != graph::Mode::Idle
        {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let (bsz, hidden) = target_hidden.try_dims2("dfly_graph_begin target_hidden")?;
        let need = bsz * hidden;
        if need == 0 {
            self.dfly_graph_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok((target_hidden.clone(), None));
        }
        let already_known = self.graph.has_key(graph::DFLY_GRAPH_OWNER, tag, n_tokens);
        if !already_known {
            // Single-entry eviction before VRAM check so stale graph scratch is reclaimed first.
            self.evict_dfly_graphs();
            let (mut free, mut _total) = (0usize, 0usize);
            unsafe {
                ffi::lk_cuda_memory(self.options.device, &mut free, &mut _total);
            }
            const MIN_DFLY_GRAPH_FREE_BYTES: usize = 512 << 20;
            if free < MIN_DFLY_GRAPH_FREE_BYTES {
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                return Ok((target_hidden.clone(), None));
            }
        }
        let src = self.buf(target_hidden)?;
        let (slot_hidden, fixed_sparse) = {
            let mut slots = self.dfly_graph_inputs.lock().expect("dfly_graph_inputs");
            slots.retain(|&k, _| k == (tag, n_tokens));
            let entry = if let Some(s) = slots.get_mut(&(tag, n_tokens)) {
                if s.hidden_buf.len != need {
                    s.hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                    s.sparse_layers.clear();
                    bump_pool_drain_epoch();
                }
                s
            } else {
                let hidden_buf = Arc::new(DeviceBuffer::alloc_exact_bytes(need * 4)?);
                slots.insert(
                    (tag, n_tokens),
                    DflyGraphSlot {
                        hidden_buf,
                        sparse_layers: Vec::new(),
                    },
                );
                slots.get_mut(&(tag, n_tokens)).unwrap()
            };
            check(
                unsafe { ffi::lk_copy_f32(src.as_ptr(), entry.hidden_buf.as_mut_ptr(), need) },
                "dfly_graph_begin copy hidden",
            )?;
            let fixed = if target_selections_device.is_empty() {
                None
            } else {
                if entry.sparse_layers.len() != target_selections_device.len() {
                    entry
                        .sparse_layers
                        .resize_with(target_selections_device.len(), || None);
                }
                let mut out_layers = Vec::with_capacity(target_selections_device.len());
                for (li, layer) in target_selections_device.iter().enumerate() {
                    let all_some =
                        layer.len() >= bsz && layer.iter().take(bsz).all(Option::is_some);
                    if all_some {
                        let max_sel = layer[0].as_ref().unwrap().0.max_sel;
                        let need_new = entry.sparse_layers[li]
                            .as_ref()
                            .is_none_or(|c| c.n_rows != bsz || c.max_sel != max_sel);
                        if need_new {
                            let d_sel = DeviceBuffer::alloc_exact_bytes(bsz * max_sel * 4)?;
                            let d_nsel = DeviceBuffer::alloc_exact_bytes(bsz * 4)?;
                            entry.sparse_layers[li] = Some(Arc::new(CudaSparseSel {
                                d_sel,
                                d_nsel,
                                max_sel,
                                n_rows: bsz,
                            }));
                            bump_pool_drain_epoch();
                        }
                        let dst = entry.sparse_layers[li].as_ref().unwrap();
                        for (b, item) in layer.iter().take(bsz).enumerate() {
                            let (handle, row_idx) = item.as_ref().unwrap();
                            let src_sel =
                                handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                                    EngineError::Backend(
                                        "dfly_graph_begin_sparse: invalid SparseSelectionDevice"
                                            .into(),
                                    )
                                })?;
                            if *row_idx >= src_sel.n_rows || src_sel.max_sel != max_sel {
                                return Err(EngineError::Backend(format!(
                                    "dfly_graph_begin_sparse: sparse selection mismatch row {row_idx}/{} max_sel {}/{max_sel}",
                                    src_sel.n_rows, src_sel.max_sel
                                )));
                            }
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                        (src_sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                            as *const c_void,
                                        4,
                                    )
                                },
                                "dfly_graph_begin_sparse nsel d2d",
                            )?;
                            check(
                                unsafe {
                                    ffi::lk_cuda_memcpy_d2d_stream(
                                        (dst.d_sel.as_mut_ptr() as *mut i32).add(b * max_sel)
                                            as *mut c_void,
                                        (src_sel.d_sel.as_ptr() as *const i32)
                                            .add(*row_idx * max_sel)
                                            as *const c_void,
                                        max_sel * 4,
                                    )
                                },
                                "dfly_graph_begin_sparse sel d2d",
                            )?;
                        }
                        let fixed_handle = engine_core::SparseSelectionDevice {
                            num_rows: bsz,
                            max_sel,
                            data: Arc::clone(dst) as Arc<dyn std::any::Any + Send + Sync>,
                        };
                        let rows = (0..bsz).map(|b| Some((fixed_handle.clone(), b))).collect();
                        out_layers.push(rows);
                    } else {
                        if entry.sparse_layers[li].is_some() {
                            entry.sparse_layers[li] = None;
                            bump_pool_drain_epoch();
                        }
                        out_layers.push(vec![None; bsz]);
                    }
                }
                Some(out_layers)
            };
            (Arc::clone(&entry.hidden_buf), fixed)
        };
        match self
            .graph
            .step_begin_tagged(graph::DFLY_GRAPH_OWNER, tag, n_tokens, false)
        {
            Ok(_) => {
                self.dfly_graph_cached
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.dfly_graph_active
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                Ok((
                    TensorHandle::new(vec![bsz, hidden], Arc::new(slot_hidden)),
                    fixed_sparse,
                ))
            }
            Err(_) => {
                self.graph.abort_to_idle();
                self.dfly_graph_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                Ok((target_hidden.clone(), None))
            }
        }
    }

    pub(crate) fn dfly_graph_end_impl(&self, ok: bool) -> Result<()> {
        if !self
            .dfly_graph_active
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(());
        }
        if ok {
            self.graph.step_end()
        } else {
            self.graph.abort_to_idle();
            Ok(())
        }
    }

    pub(crate) fn dfly_build_block_impl(
        &self,
        slot0: &TensorHandle,
        mask_emb: &TensorHandle,
        width: usize,
    ) -> Result<TensorHandle> {
        let (bsz, hidden) = slot0.try_dims2("dfly slot0")?;
        if let Some(t) = self.replaying() {
            return Ok(t);
        }
        let s0 = self.buf(slot0)?;
        let mk = self.buf(mask_emb)?;
        let out = DeviceBuffer::alloc(bsz * width * hidden)?;
        check(
            unsafe {
                ffi::lk_dfly_build_block(
                    s0.as_ptr(),
                    mk.as_ptr(),
                    out.as_mut_ptr(),
                    bsz as i32,
                    width as i32,
                    hidden as i32,
                )
            },
            "dfly_build_block",
        )?;
        Ok(self.tensor(vec![bsz * width, hidden], out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dfly_mla_block_impl(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        self.dfly_mla_block_device(
            q,
            k_block,
            target_layer_prefix,
            wk_b_prefix,
            wv_b_prefix,
            sinks_prefix,
            prefix_lens,
            block_tables,
            max_blocks_per_seq,
            block_size,
            selected,
            None,
            bsz,
            width,
            kv_lora,
            key_mla,
            nope,
            value_mla,
            scale_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dfly_mla_block_device_impl(
        &self,
        q: &TensorHandle,
        k_block: &TensorHandle,
        target_layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        sinks_prefix: &str,
        prefix_lens: &[i32],
        block_tables: &[i32],
        max_blocks_per_seq: usize,
        block_size: usize,
        selected: Option<&[Vec<i32>]>,
        selected_device: Option<&[Option<(SparseSelectionDevice, usize)>]>,
        bsz: usize,
        width: usize,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
    ) -> Result<TensorHandle> {
        let t = bsz * width;
        let q_cols = q.shape()[1];
        let heads = q_cols / key_mla;
        let rope = key_mla - nope;
        let (wk, wv) = (self.weight(wk_b_prefix)?, self.weight(wv_b_prefix)?);
        let fast_ok = kv_lora == 512
            && rope == 64
            && heads > 0
            && heads.is_multiple_of(16)
            && nope.is_multiple_of(32)
            && matches!(
                (&*wk, &*wv),
                (
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    },
                    CudaWeight::Packed {
                        dtype: QuantType::Q8_0,
                        ..
                    }
                )
            );
        if !fast_ok {
            return engine_core::dfly_mla_block_generic(
                self,
                q,
                k_block,
                target_layer_prefix,
                wk_b_prefix,
                wv_b_prefix,
                sinks_prefix,
                prefix_lens,
                block_tables,
                max_blocks_per_seq,
                block_size,
                selected,
                bsz,
                width,
                kv_lora,
                key_mla,
                nope,
                value_mla,
                scale_dim,
            );
        }
        let CudaWeight::Packed { data: wk_data, .. } = &*wk else {
            unreachable!()
        };
        let CudaWeight::Packed { data: wv_data, .. } = &*wv else {
            unreachable!()
        };
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(target_layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "dfly_mla_block: no KV cache for {target_layer_prefix}"
                ))
            })?;
        if layer.ring.is_some() {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "dfly_mla_block: SWA ring KV not supported for {target_layer_prefix}"
            )));
        }
        if matches!(layer.storage, KvStorage::StdInt8 | KvStorage::StdFp8) {
            return Err(EngineError::Backend(format!(
                "dfly_mla_block: std quantized KV storage invalid for MLA layer {target_layer_prefix}"
            )));
        }
        let sinks = self.weight(sinks_prefix)?;
        let CudaWeight::F32 { data: sinks, .. } = &*sinks else {
            return Err(EngineError::MissingWeight(format!("{sinks_prefix} (f32)")));
        };
        let d_pref = self.host_input_i32(prefix_lens)?;
        let dummy_tab = [0i32];
        let tab_slice = if block_tables.is_empty() {
            &dummy_tab[..]
        } else {
            block_tables
        };
        let d_tables = self.host_input_i32(tab_slice)?;
        let has_sel_host = selected
            .map(|l| l.iter().any(|x| !x.is_empty()))
            .unwrap_or(false);
        if !has_sel_host {
            if let Some(t) = self.replaying() {
                return Ok(t);
            }
        }
        let qb = self.buf(q)?;
        let kb = self.buf(k_block)?;
        // 1. Absorb q_nope via direct Q8_0 kernel -> [t, heads * 576]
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
            "dfly mla_absorb_q8",
        )?;
        // 2. Read-only target KV + causal scratch block KV attention -> [t, heads * 512]
        let mut _keep_sel_bufs: Option<(DeviceBuffer, DeviceBuffer)> = None;
        let (sel_ptr, nsel_ptr, max_sel) = if let Some(devs) =
            selected_device.filter(|d| d.iter().take(bsz).any(Option::is_some))
        {
            if bsz == 1 {
                let (handle, row_idx) = devs[0].as_ref().unwrap();
                let row_idx = *row_idx;
                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(|| {
                    EngineError::Backend("dfly_mla_block: invalid SparseSelectionDevice".into())
                })?;
                if row_idx >= sel.n_rows {
                    return Err(EngineError::Backend(format!(
                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                        sel.n_rows
                    )));
                }
                let sp = unsafe { (sel.d_sel.as_ptr() as *const i32).add(row_idx * sel.max_sel) };
                let np = unsafe { (sel.d_nsel.as_ptr() as *const i32).add(row_idx) };
                (sp, np, sel.max_sel as i32)
            } else {
                let contiguous_same = devs.len() >= bsz
                    && devs[0].as_ref().is_some_and(|(h0, r0)| {
                        *r0 == 0
                            && h0.data.downcast_ref::<CudaSparseSel>().is_some_and(|s0| {
                                s0.n_rows >= bsz
                                    && devs.iter().take(bsz).enumerate().all(|(b, item)| {
                                        item.as_ref().is_some_and(|(hb, rb)| {
                                            *rb == b
                                                && hb
                                                    .data
                                                    .downcast_ref::<CudaSparseSel>()
                                                    .is_some_and(|sb| std::ptr::eq(s0, sb))
                                        })
                                    })
                            })
                    });
                if contiguous_same {
                    let (handle, _) = devs[0].as_ref().unwrap();
                    let sel = handle.data.downcast_ref::<CudaSparseSel>().unwrap();
                    (
                        sel.d_sel.as_ptr() as *const i32,
                        sel.d_nsel.as_ptr() as *const i32,
                        sel.max_sel as i32,
                    )
                } else {
                    let max_sel_u = devs
                        .iter()
                        .take(bsz)
                        .flatten()
                        .map(|(h, _)| h.max_sel)
                        .max()
                        .unwrap_or(0);
                    if max_sel_u > 0 {
                        let d_sel = DeviceBuffer::alloc(bsz * max_sel_u)?;
                        let d_nsel = DeviceBuffer::zeroed(bsz)?;
                        for (b, item) in devs.iter().take(bsz).enumerate() {
                            if let Some((handle, row_idx)) = item {
                                let sel = handle.data.downcast_ref::<CudaSparseSel>().ok_or_else(
                                    || {
                                        EngineError::Backend(
                                            "dfly_mla_block: invalid SparseSelectionDevice".into(),
                                        )
                                    },
                                )?;
                                if *row_idx >= sel.n_rows {
                                    return Err(EngineError::Backend(format!(
                                        "dfly_mla_block: sparse selection row {row_idx} >= {}",
                                        sel.n_rows
                                    )));
                                }
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_nsel.as_mut_ptr() as *mut i32).add(b) as *mut c_void,
                                            (sel.d_nsel.as_ptr() as *const i32).add(*row_idx)
                                                as *const c_void,
                                            4,
                                        )
                                    },
                                    "dfly_mla_block nsel d2d",
                                )?;
                                check(
                                    unsafe {
                                        ffi::lk_cuda_memcpy_d2d_stream(
                                            (d_sel.as_mut_ptr() as *mut i32).add(b * max_sel_u)
                                                as *mut c_void,
                                            (sel.d_sel.as_ptr() as *const i32)
                                                .add(*row_idx * sel.max_sel)
                                                as *const c_void,
                                            sel.max_sel * 4,
                                        )
                                    },
                                    "dfly_mla_block sel d2d",
                                )?;
                            }
                        }
                        let sp = d_sel.as_ptr() as *const i32;
                        let np = d_nsel.as_ptr() as *const i32;
                        _keep_sel_bufs = Some((d_sel, d_nsel));
                        (sp, np, max_sel_u as i32)
                    } else {
                        (std::ptr::null(), std::ptr::null(), 0)
                    }
                }
            }
        } else if let Some(lists) = selected.filter(|l| l.iter().any(|x| !x.is_empty())) {
            let max_sel_u = lists.iter().map(Vec::len).max().unwrap_or(0);
            let mut flat = vec![0i32; bsz * max_sel_u];
            let mut counts = vec![0i32; bsz];
            for (i, l) in lists.iter().enumerate().take(bsz) {
                counts[i] = l.len() as i32;
                if !l.is_empty() {
                    flat[i * max_sel_u..i * max_sel_u + l.len()].copy_from_slice(l);
                }
            }
            let d_sel = self.host_input_i32(&flat)?;
            let d_nsel = self.host_input_i32(&counts)?;
            let sp = d_sel.as_ptr() as *const i32;
            let np = d_nsel.as_ptr() as *const i32;
            _keep_sel_bufs = Some((d_sel, d_nsel));
            (sp, np, max_sel_u as i32)
        } else {
            (std::ptr::null(), std::ptr::null(), 0)
        };
        let max_kv = if max_sel > 0 {
            max_sel + width as i32
        } else {
            prefix_lens.iter().copied().max().unwrap_or(0) + width as i32
        };
        let attn = DeviceBuffer::alloc(t * heads * kv_lora)?;
        check(
            unsafe {
                ffi::lk_dfly_mla_attention(
                    absorbed.as_ptr(),
                    layer.k.as_ptr() as *const c_void,
                    layer.storage.mla_mode_id(),
                    kb.as_ptr(),
                    sinks.as_ptr(),
                    d_pref.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    sel_ptr,
                    nsel_ptr,
                    max_sel,
                    max_kv,
                    bsz as i32,
                    width as i32,
                    heads as i32,
                    1.0 / (scale_dim as f32).sqrt(),
                    attn.as_mut_ptr(),
                )
            },
            "dfly_mla_attention",
        )?;
        // 3. Project latent attention output to value space via direct Q8_0 vproj -> [t, heads * 256]
        let out = DeviceBuffer::alloc(t * heads * value_mla)?;
        check(
            unsafe {
                ffi::lk_mla_vproj_q8(
                    attn.as_ptr(),
                    wv_data.as_ptr() as *const u8,
                    out.as_mut_ptr(),
                    t as i32,
                    heads as i32,
                    value_mla as i32,
                    kv_lora as i32,
                )
            },
            "dfly mla_vproj_q8",
        )?;
        Ok(self.tensor(vec![t, heads * value_mla], out))
    }
}
