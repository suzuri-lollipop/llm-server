//! GPU sampling, Leviathan-Chen speculative verification, and 2-bit screened
//! output-head argmax/sampling (`Q8Screen2`).

use std::ffi::c_void;
use std::sync::Arc;

use engine_core::{ComputeBackend, EngineError, QuantType, Result, SamplingParams, TensorHandle};

use crate::memory::{check, pool_drain_idle, DeviceBuffer};
use crate::tier::{flush_pending_cpu_moe, Q8Screen2};
use crate::{ffi, gguf_dtype_id, graph, CudaBackend, CudaWeight};

type Q8Screen2Entry = (i32, usize, usize, Arc<CudaWeight>, Arc<Q8Screen2>);

impl CudaBackend {
    /// Look up or build the 2-bit screening index for large `Q8_0` / `Q6_K` / `MXFP4`
    /// output heads (`rows >= 32768`, `cols <= 8192`).
    fn get_or_build_q8_screen2(
        &self,
        prefix: &str,
        expected_cols: Option<usize>,
        allow_pool_drain: bool,
    ) -> Option<Q8Screen2Entry> {
        if std::env::var_os("LK_NO_SCREEN_HEAD").is_some() {
            return None;
        }
        let w = self.weight(prefix).ok()?;
        let CudaWeight::Packed {
            dtype: dtype @ (QuantType::Q8_0 | QuantType::Q6K | QuantType::Mxfp4),
            rows,
            cols,
            data: w_packed,
        } = &*w
        else {
            return None;
        };
        let (rows, k) = (*rows, *cols);
        let align = if *dtype == QuantType::Q6K { 256 } else { 64 };
        if rows < 32768
            || k > 8192
            || !k.is_multiple_of(align)
            || expected_cols.is_some_and(|ek| ek != k)
        {
            return None;
        }
        let dt_id = gguf_dtype_id(*dtype);
        let sc = {
            let mut map = self.q8_screens.lock().expect("q8_screens");
            if let Some(Some(cached)) = map.get(prefix) {
                Arc::clone(cached)
            } else if self.graph.mode() == graph::Mode::Capturing {
                return None;
            } else {
                let nb64 = k / 64;
                let codes_u32 = rows * nb64 * 4;
                let scales_f32 = (rows * nb64).div_ceil(2);
                let need_bytes = (codes_u32 + scales_f32) * 4;
                let mut free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                if allow_pool_drain
                    && free < need_bytes + (64 << 20)
                    && self.graph.mode() == graph::Mode::Idle
                {
                    pool_drain_idle();
                    free = self.memory_info().map(|(f, _)| f).unwrap_or(0);
                }
                if free < need_bytes + (64 << 20) {
                    return None;
                }
                let (codes, scales) = (
                    DeviceBuffer::alloc_exact_bytes(codes_u32 * 4).ok()?,
                    DeviceBuffer::alloc_exact_bytes(scales_f32 * 4).ok()?,
                );
                let rc = unsafe {
                    ffi::lk_build_quant_screen2(
                        dt_id,
                        w_packed.as_ptr() as *const u8,
                        codes.as_mut_ptr() as *mut u32,
                        scales.as_mut_ptr() as *mut c_void,
                        rows as i32,
                        k as i32,
                    )
                };
                if rc != 0 {
                    return None;
                }
                let built = Arc::new(Q8Screen2 {
                    rows,
                    cols: k,
                    codes,
                    scales,
                });
                map.insert(prefix.to_string(), Some(Arc::clone(&built)));
                built
            }
        };
        if sc.rows != rows || sc.cols != k {
            return None;
        }
        Some((dt_id, rows, k, w, sc))
    }

    /// Eagerly build the 2-bit screening index for large output heads during
    /// `finish_loading()` so VRAM is reserved before KV cache / expert tier allocation.
    pub(crate) fn try_prebuild_q8_screen(&self, prefix: &str) {
        let _ = self.get_or_build_q8_screen2(prefix, None, false);
    }

    /// Run 2-bit screened rescore + stochastic sparse-Q sampling on GPU.
    /// Returns `(d_keys [m * u64], d_packed [m * (2 + 2 * MAX_DRAFT_SUPP) * u32])`.
    pub(crate) fn screen2_sample_device(
        &self,
        input: &TensorHandle,
        prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
    ) -> Result<Option<(DeviceBuffer, DeviceBuffer)>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        if self.graph.mode() != graph::Mode::Idle {
            return Ok(None);
        }
        let (m, k) = input.try_dims2("screen2_sample_device")?;
        if !(1..=32).contains(&m) || params.len() != m || seeds.len() != m {
            return Ok(None);
        }
        let Some((dt_id, rows, k, w, sc)) = self.get_or_build_q8_screen2(prefix, Some(k), true)
        else {
            return Ok(None);
        };
        let CudaWeight::Packed { data: w_packed, .. } = &*w else {
            return Ok(None);
        };
        let mut raw = Vec::with_capacity(m * 20);
        for &s in seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.temperature.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&(p.top_k as i32).to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.top_p.to_le_bytes());
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_keys = DeviceBuffer::zeroed_u64(m)?;
        let packed_u32 = m * (2 + 2 * MAX_SUPP);
        let d_packed = DeviceBuffer::alloc(packed_u32)?;
        let xb = self.buf(input)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_temps = unsafe { base_u8.add(m * 8) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(m * 12) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(m * 16) as *const f32 };
        let p_u32 = d_packed.as_mut_ptr() as *mut u32;
        let d_nsupp = p_u32;
        let d_draft_prob = unsafe { p_u32.add(m) as *mut f32 };
        let d_ids = unsafe { p_u32.add(2 * m) };
        let d_probs = unsafe { p_u32.add(2 * m + m * MAX_SUPP) as *mut f32 };
        check(
            unsafe {
                ffi::lk_quant_screen2_sample(
                    dt_id,
                    xb.as_ptr(),
                    w_packed.as_ptr() as *const u8,
                    sc.codes.as_ptr() as *const u32,
                    sc.scales.as_ptr() as *const c_void,
                    m as i32,
                    k as i32,
                    rows as i32,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_keys.as_mut_ptr() as *mut u64,
                    d_nsupp,
                    d_ids,
                    d_probs,
                    d_draft_prob,
                )
            },
            "quant_screen2_sample",
        )?;
        Ok(Some((d_keys, d_packed)))
    }

    pub(crate) fn argmax_linear_device_impl(
        &self,
        input: &TensorHandle,
        prefix: &str,
        _profile: engine_core::KernelDispatchProfile,
    ) -> Result<Option<TensorHandle>> {
        let (m, k) = input.try_dims2("argmax_linear_device")?;
        if !(1..=32).contains(&m) {
            return Ok(None);
        }
        let Some((dt_id, rows, k, w, sc)) = self.get_or_build_q8_screen2(prefix, Some(k), true)
        else {
            return Ok(None);
        };
        let CudaWeight::Packed { data: w_packed, .. } = &*w else {
            return Ok(None);
        };
        if let Some(t) = self.replaying() {
            return Ok(Some(t));
        }
        let xb = self.buf(input)?;
        let keys = DeviceBuffer::zeroed_u64(m)?;
        check(
            unsafe {
                ffi::lk_quant_screen2_argmax(
                    dt_id,
                    xb.as_ptr(),
                    w_packed.as_ptr() as *const u8,
                    sc.codes.as_ptr() as *const u32,
                    sc.scales.as_ptr() as *const c_void,
                    m as i32,
                    k as i32,
                    rows as i32,
                    keys.as_mut_ptr() as *mut u64,
                )
            },
            "quant_screen2_argmax",
        )?;
        Ok(Some(self.tensor(vec![m, 2], keys)))
    }
    pub(crate) fn unpack_screen2_q(
        keys_u32: &[u32],
        packed_u32: &[u32],
        m: usize,
    ) -> (Vec<u32>, Vec<engine_core::DraftSparseDist>) {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let mut chosen_ids = Vec::with_capacity(m);
        let mut dists = Vec::with_capacity(m);
        for i in 0..m {
            let key = (keys_u32[i * 2] as u64) | ((keys_u32[i * 2 + 1] as u64) << 32);
            let tok = !(key as u32);
            chosen_ids.push(tok);
            let nsupp = (packed_u32[i] as usize).min(MAX_SUPP);
            let drafted_prob = f32::from_bits(packed_u32[m + i]);
            let id_base = 2 * m + i * MAX_SUPP;
            let pr_base = 2 * m + m * MAX_SUPP + i * MAX_SUPP;
            let mut ids = Vec::with_capacity(nsupp);
            let mut probs = Vec::with_capacity(nsupp);
            for s in 0..nsupp {
                ids.push(packed_u32[id_base + s]);
                probs.push(f32::from_bits(packed_u32[pr_base + s]));
            }
            dists.push(engine_core::DraftSparseDist {
                ids,
                probs,
                drafted_prob,
            });
        }
        (chosen_ids, dists)
    }

    pub(crate) fn read_argmax_keys_impl(&self, keys: &TensorHandle) -> Result<Vec<u32>> {
        let (m, _) = keys.try_dims2("read_argmax_keys")?;
        let kb = self.buf(keys)?;
        Ok(kb
            .to_vec_u64(m)?
            .iter()
            .map(|k| {
                let id = !(*k as u32);
                if id == u32::MAX {
                    eprintln!(
                        "warning: argmax_linear produced all-NaN logits; clamping token id to 0"
                    );
                    0
                } else {
                    id
                }
            })
            .collect())
    }

    pub(crate) fn argmax_linear_impl(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<Vec<u32>> {
        if let Some(keys) = self.argmax_linear_device(input, prefix, profile)? {
            return self.read_argmax_keys(&keys);
        }
        let logits = self.linear(input, prefix, profile)?;
        self.argmax(&logits)
    }

    pub(crate) fn sample_linear_screened_impl(
        &self,
        input: &TensorHandle,
        prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<(Vec<u32>, Vec<engine_core::DraftSparseDist>)> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let (m, _) = input.try_dims2("sample_linear_screened")?;
        if m == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if let Some((d_keys, d_packed)) =
            self.screen2_sample_device(input, prefix, params, seeds)?
        {
            let packed_u32 = m * (2 + 2 * MAX_SUPP);
            flush_pending_cpu_moe();
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(m * 2 + packed_u32)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_keys.as_ptr() as *const c_void,
                        m * 8,
                    )
                },
                "screen2 sample keys d2h",
            )?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr().add(m * 2) as *mut c_void,
                        d_packed.as_ptr() as *const c_void,
                        packed_u32 * 4,
                    )
                },
                "screen2 sample packed d2h",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "screen2 sample sync",
            )?;
            return Ok(Self::unpack_screen2_q(
                &host[..m * 2],
                &host[m * 2..m * 2 + packed_u32],
                m,
            ));
        }
        // Fallback: full linear + host sparse-Q construction
        let logits = self.linear(input, prefix, profile)?;
        let (rows, cols) = logits.try_dims2("sample_linear_screened fallback")?;
        let flat = self.get_floats(&logits)?;
        let all_ids: Vec<u32> = (0..cols as u32).collect();
        let mut out_ids = Vec::with_capacity(rows);
        let mut out_dists = Vec::with_capacity(rows);
        for r in 0..rows {
            let (tok, dist) = backend_cpu::sampling::sample_draft_q_from_candidates(
                &all_ids,
                &flat[r * cols..(r + 1) * cols],
                &params[r],
                seeds[r],
                MAX_SUPP,
            );
            out_ids.push(tok);
            out_dists.push(dist);
        }
        Ok((out_ids, out_dists))
    }

    pub(crate) fn sample_next_tokens_impl(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let (rows, cols) = logits.try_dims2("logits")?;
        if rows != num_seqs || params.len() != num_seqs {
            return Err(EngineError::InvalidArgument(format!(
                "sample: {num_seqs} sequences expected, got {rows} rows and {} param sets",
                params.len()
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let needs_host_sample = std::env::var_os("LK_HOST_SAMPLE").is_some()
            || params
                .iter()
                .any(|p| !p.is_greedy() && (p.min_p > 0.0 || p.min_k > 1));
        if needs_host_sample {
            let flat = self.get_floats(logits)?;
            let mut rng = self.rng.lock().expect("rng");
            let mut out = Vec::with_capacity(rows);
            for (r, p) in params.iter().enumerate() {
                let row = &flat[r * cols..(r + 1) * cols];
                let tok = if let Some(s) = p.seed {
                    let mut row_rng = backend_cpu::SmallRng::new(s);
                    backend_cpu::sampling::sample(row, p, &mut row_rng)
                } else {
                    backend_cpu::sampling::sample(row, p, &mut rng)
                };
                out.push(tok);
            }
            return Ok(out);
        }
        // Pack per-row sampler parameters into one tiny async H2D buffer:
        // [seeds: rows*u64 (8-byte aligned) | temps: rows*f32 | top_ks: rows*i32 | top_ps: rows*f32]
        let mut seeds = Vec::with_capacity(rows);
        {
            let mut rng = self.rng.lock().expect("rng");
            for p in params {
                seeds.push(p.seed.unwrap_or_else(|| rng.next_u64()));
            }
        }
        let mut raw = Vec::with_capacity(rows * 20);
        for &s in &seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.temperature.to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&(p.top_k as i32).to_le_bytes());
        }
        for p in params {
            raw.extend_from_slice(&p.top_p.to_le_bytes());
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_out = DeviceBuffer::alloc(rows * 2)?;
        let b = self.buf(logits)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_temps = unsafe { base_u8.add(rows * 8) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(rows * 12) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(rows * 16) as *const f32 };
        let d_tokens = d_out.as_mut_ptr() as *mut u32;
        let d_fallback = unsafe { d_tokens.add(rows) };
        check(
            unsafe {
                ffi::lk_cuda_sample_rows(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_tokens,
                    d_fallback,
                )
            },
            "sample_rows",
        )?;
        flush_pending_cpu_moe();
        let (mut tokens, fallbacks) = {
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(rows * 2)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr() as *const c_void,
                        rows * 8,
                    )
                },
                "sample_rows d2h async",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "sample_rows sync",
            )?;
            (host[..rows].to_vec(), host[rows..rows * 2].to_vec())
        };
        // Rare exact host fallback ONLY for rows with ultra-flat nucleus (>2048 tokens)
        if fallbacks.iter().any(|&f| f != 0) {
            let mut row_buf = vec![0f32; cols];
            for r in 0..rows {
                if fallbacks[r] != 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2h_stream(
                                row_buf.as_mut_ptr() as *mut c_void,
                                b.as_ptr().add(r * cols) as *const c_void,
                                cols * 4,
                            )
                        },
                        "sample_rows fallback row d2h",
                    )?;
                    let mut rng = backend_cpu::SmallRng::new(seeds[r]);
                    tokens[r] = backend_cpu::sampling::sample(&row_buf, &params[r], &mut rng);
                }
            }
        }
        Ok(tokens)
    }

    pub(crate) fn verify_speculative_tokens_impl(
        &self,
        logits: &TensorHandle,
        specs: &[engine_core::SpecVerifyRowSpec],
    ) -> Result<Vec<engine_core::SpecVerifyRowOut>> {
        const MAX_SUPP: usize = engine_core::MAX_DRAFT_SUPP;
        let (rows, cols) = logits.try_dims2("verify_speculative_tokens")?;
        if rows != specs.len() {
            return Err(EngineError::InvalidArgument(format!(
                "verify_speculative_tokens: {rows} rows vs {} specs",
                specs.len()
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut seeds = Vec::with_capacity(rows);
        {
            let mut rng = self.rng.lock().expect("rng");
            for sp in specs {
                seeds.push(sp.params.seed.unwrap_or_else(|| rng.next_u64()));
            }
        }
        let needs_host_verify = std::env::var_os("LK_HOST_SAMPLE").is_some()
            || specs
                .iter()
                .any(|sp| !sp.params.is_greedy() && (sp.params.min_p > 0.0 || sp.params.min_k > 1));
        if needs_host_verify {
            let flat = self.get_floats(logits)?;
            let mut out = Vec::with_capacity(rows);
            for (r, sp) in specs.iter().enumerate() {
                let mut row_rng = backend_cpu::SmallRng::new(seeds[r]);
                out.push(backend_cpu::sampling::verify_speculative_row(
                    &flat[r * cols..(r + 1) * cols],
                    sp,
                    &mut row_rng,
                ));
            }
            return Ok(out);
        }
        // Pack all per-row verification inputs into a single contiguous H2D buffer:
        // [seeds: rows*8 | is_draft: rows*4 | draft_ids: rows*4 | q_lens: rows*4 |
        //  q_draft_probs: rows*4 | temps: rows*4 | top_ks: rows*4 | top_ps: rows*4 |
        //  q_ids_all: rows*128*4 | q_probs_all: rows*128*4]
        let meta_bytes = rows * (8 + 7 * 4 + 2 * MAX_SUPP * 4);
        let mut raw = Vec::with_capacity(meta_bytes);
        for &s in &seeds {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for sp in specs {
            let v: u32 = if sp.draft.is_some() { 1 } else { 0 };
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for sp in specs {
            let d: u32 = sp.draft.as_ref().map(|(tok, _)| *tok).unwrap_or(0);
            raw.extend_from_slice(&d.to_le_bytes());
        }
        for sp in specs {
            let ql: u32 = sp
                .draft
                .as_ref()
                .map(|(_, q)| q.ids.len().min(MAX_SUPP) as u32)
                .unwrap_or(0);
            raw.extend_from_slice(&ql.to_le_bytes());
        }
        for sp in specs {
            let qdp: f32 = sp
                .draft
                .as_ref()
                .map(|(_, q)| q.drafted_prob)
                .unwrap_or(0.0);
            raw.extend_from_slice(&qdp.to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&sp.params.temperature.to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&(sp.params.top_k as i32).to_le_bytes());
        }
        for sp in specs {
            raw.extend_from_slice(&sp.params.top_p.to_le_bytes());
        }
        for sp in specs {
            let mut written = 0usize;
            if let Some((_, q)) = &sp.draft {
                for &id in q.ids.iter().take(MAX_SUPP) {
                    raw.extend_from_slice(&id.to_le_bytes());
                    written += 1;
                }
            }
            for _ in written..MAX_SUPP {
                raw.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for sp in specs {
            let mut written = 0usize;
            if let Some((_, q)) = &sp.draft {
                for &pr in q.probs.iter().take(MAX_SUPP) {
                    raw.extend_from_slice(&pr.to_le_bytes());
                    written += 1;
                }
            }
            for _ in written..MAX_SUPP {
                raw.extend_from_slice(&0f32.to_le_bytes());
            }
        }
        let d_meta = DeviceBuffer::from_bytes(&raw)?;
        let d_out = DeviceBuffer::alloc(rows * 3)?;
        let b = self.buf(logits)?;
        let base_u8 = d_meta.as_ptr() as *const u8;
        let d_seeds = base_u8 as *const u64;
        let d_is_draft = unsafe { base_u8.add(rows * 8) as *const u32 };
        let d_draft_ids = unsafe { base_u8.add(rows * 12) as *const u32 };
        let d_q_lens = unsafe { base_u8.add(rows * 16) as *const u32 };
        let d_q_draft_probs = unsafe { base_u8.add(rows * 20) as *const f32 };
        let d_temps = unsafe { base_u8.add(rows * 24) as *const f32 };
        let d_top_ks = unsafe { base_u8.add(rows * 28) as *const i32 };
        let d_top_ps = unsafe { base_u8.add(rows * 32) as *const f32 };
        let d_q_ids = unsafe { base_u8.add(rows * 36) as *const u32 };
        let d_q_probs = unsafe { base_u8.add(rows * (36 + MAX_SUPP * 4)) as *const f32 };
        let d_tokens = d_out.as_mut_ptr() as *mut u32;
        let d_accepted = unsafe { d_tokens.add(rows) };
        let d_fallback = unsafe { d_tokens.add(rows * 2) };
        check(
            unsafe {
                ffi::lk_cuda_verify_spec_rows(
                    b.as_ptr(),
                    rows as i32,
                    cols as i32,
                    d_is_draft,
                    d_draft_ids,
                    d_q_lens,
                    d_q_ids,
                    d_q_probs,
                    d_q_draft_probs,
                    d_temps,
                    d_top_ks,
                    d_top_ps,
                    d_seeds,
                    d_tokens,
                    d_accepted,
                    d_fallback,
                )
            },
            "verify_spec_rows",
        )?;
        flush_pending_cpu_moe();
        let (tokens, accepted, fallbacks) = {
            let mut pinned = self.route_pinned.lock().expect("route pinned");
            let host = pinned.as_u32_slice_mut(rows * 3)?;
            check(
                unsafe {
                    ffi::lk_cuda_d2h_async(
                        host.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr() as *const c_void,
                        rows * 12,
                    )
                },
                "verify_spec_rows d2h async",
            )?;
            check(
                unsafe { ffi::lk_cuda_stream_synchronize() },
                "verify_spec_rows sync",
            )?;
            (
                host[..rows].to_vec(),
                host[rows..rows * 2].to_vec(),
                host[rows * 2..rows * 3].to_vec(),
            )
        };
        let mut out: Vec<engine_core::SpecVerifyRowOut> = (0..rows)
            .map(|r| engine_core::SpecVerifyRowOut {
                accepted: accepted[r] != 0,
                token: tokens[r],
            })
            .collect();
        if fallbacks.iter().any(|&f| f != 0) {
            let mut row_buf = vec![0f32; cols];
            let mut seq_rejected = false;
            for r in 0..rows {
                let is_draft = specs[r].draft.is_some();
                if seq_rejected {
                    if !is_draft {
                        seq_rejected = false;
                    }
                    continue;
                }
                if fallbacks[r] != 0 {
                    check(
                        unsafe {
                            ffi::lk_cuda_memcpy_d2h_stream(
                                row_buf.as_mut_ptr() as *mut c_void,
                                b.as_ptr().add(r * cols) as *const c_void,
                                cols * 4,
                            )
                        },
                        "verify_spec_rows fallback d2h",
                    )?;
                    let mut rng = backend_cpu::SmallRng::new(seeds[r]);
                    out[r] = backend_cpu::sampling::verify_speculative_row(
                        &row_buf, &specs[r], &mut rng,
                    );
                }
                if is_draft && !out[r].accepted {
                    seq_rejected = true;
                }
            }
        }
        Ok(out)
    }
}
