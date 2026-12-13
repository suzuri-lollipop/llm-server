//! Pure Rust CPU reference backend.
//!
//! * All arithmetic is FP32 on `Vec<f32>` tensors.
//! * Quantized weights are either dequantized at load time (`AlwaysF32`) or
//!   kept packed and dequantized block-by-block inside the GEMV. Packed
//!   Q8_0/Q4_0/Q4_K rows can additionally go through the C/AVX2 kernels of
//!   `kernels-c` when `use_c_kernels` is set; the logit-equivalence test
//!   checks both paths against each other.
//! * Paged KV cache with `block_tables`/`slot_mapping` semantics identical
//!   to the GPU backends, so the scheduler logic is exercised end-to-end on
//!   the CPU.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, KernelDispatchProfile, Result, RopeType,
    SamplingParams, TensorHandle, WeightData,
};
use rayon::prelude::*;

pub mod kernels;
pub mod sampling;
pub mod weights;

pub use sampling::SmallRng;
pub use weights::{Weight, WeightStorage};

/// Tensor payload type of this backend.
pub type CpuTensor = Vec<f32>;

/// One layer's paged KV cache: `[num_blocks * block_size, num_kv_heads * head_dim]`.
pub struct KvLayer {
    pub block_size: usize,
    pub num_blocks: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvLayer {
    fn new(num_blocks: usize, block_size: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let slots = num_blocks * block_size;
        let row = num_kv_heads * head_dim;
        Self {
            block_size,
            num_blocks,
            num_kv_heads,
            head_dim,
            k: vec![0f32; slots * row],
            v: vec![0f32; slots * row],
        }
    }

    #[inline]
    fn row(&self, slot: usize) -> std::ops::Range<usize> {
        let row = self.num_kv_heads * self.head_dim;
        slot * row..(slot + 1) * row
    }
}

#[derive(Clone, Debug)]
pub struct CpuBackendOptions {
    /// Rayon worker threads; `0` = rayon default (logical CPUs).
    pub threads: usize,
    pub storage: WeightStorage,
    /// Use the C/AVX2 kernels from `kernels-c` for packed GEMV.
    pub use_c_kernels: bool,
}

impl Default for CpuBackendOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            storage: WeightStorage::Auto,
            use_c_kernels: true,
        }
    }
}

pub struct CpuBackend {
    weights: RwLock<HashMap<String, Arc<Weight>>>,
    kv: RwLock<HashMap<String, Arc<RwLock<KvLayer>>>>,
    pub options: CpuBackendOptions,
    rng: Mutex<SmallRng>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new(CpuBackendOptions::default())
    }
}

impl CpuBackend {
    pub fn new(options: CpuBackendOptions) -> Self {
        if options.threads > 0 {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(options.threads)
                .build_global();
        }
        Self {
            weights: RwLock::new(HashMap::new()),
            kv: RwLock::new(HashMap::new()),
            options,
            rng: Mutex::new(SmallRng::new(SmallRng::seed_from_entropy())),
        }
    }

    pub fn weight(&self, prefix: &str) -> Result<Arc<Weight>> {
        self.weights
            .read()
            .expect("weights poisoned")
            .get(prefix)
            .cloned()
            .ok_or_else(|| EngineError::MissingWeight(prefix.to_string()))
    }

    pub fn weight_types(&self) -> HashMap<String, engine_core::QuantType> {
        self.weights
            .read()
            .expect("weights poisoned")
            .iter()
            .map(|(k, v)| (k.clone(), v.dtype()))
            .collect()
    }

    /// Dequantized copy of a weight (reference computations in tests).
    pub fn weight_f32(&self, prefix: &str) -> Option<Vec<f32>> {
        let w = self.weight(prefix).ok()?;
        let mut out = vec![0f32; w.rows() * w.cols()];
        let mut scratch = vec![0f32; w.cols()];
        for r in 0..w.rows() {
            out[r * w.cols()..(r + 1) * w.cols()].copy_from_slice(w.row_f32(r, &mut scratch));
        }
        Some(out)
    }

    /// Total bytes of weight storage.
    pub fn weight_bytes(&self) -> usize {
        self.weights
            .read()
            .expect("weights poisoned")
            .values()
            .map(|w| w.nbytes())
            .sum()
    }

    /// Reset all KV caches to zero (keeps the allocation).
    pub fn clear_kv(&self) {
        for layer in self.kv.read().expect("kv poisoned").values() {
            let mut l = layer.write().expect("layer poisoned");
            l.k.iter_mut().for_each(|x| *x = 0.0);
            l.v.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    fn tensor<'a>(&self, t: &'a TensorHandle) -> Result<&'a CpuTensor> {
        t.expect_payload::<CpuTensor>(self.name())
    }

    /// `x[m,k] @ W[n,k]^T` with packed/f32 dispatch.
    fn matmul(&self, x: &[f32], m: usize, k: usize, w: &Weight, n: usize, out: &mut [f32]) {
        match w {
            Weight::F32 { data, .. } => kernels::matmul_f32(x, m, k, data, n, out),
            Weight::Packed {
                dtype, cols, data, ..
            } => {
                let cols = *cols;
                if self.options.use_c_kernels && kernels_c::has_kernel(*dtype) {
                    let bs = dtype.block_size();
                    let bpb = dtype.bytes_per_block().unwrap();
                    let nb = cols / bs;
                    let mut tmp = vec![0f32; n * m];
                    tmp.par_chunks_exact_mut(m)
                        .enumerate()
                        .for_each(|(col, o)| {
                            let src = &data[col * nb * bpb..(col + 1) * nb * bpb];
                            for (i, o_i) in o.iter_mut().enumerate() {
                                let xi = &x[i * k..(i + 1) * k];
                                *o_i = match dtype {
                                    engine_core::QuantType::Q8_0 => unsafe {
                                        kernels_c::gemv_q8_0_avx2(src, xi)
                                    },
                                    engine_core::QuantType::Q4_0 => unsafe {
                                        kernels_c::gemv_q4_0_avx2(src, xi)
                                    },
                                    engine_core::QuantType::Q4K => unsafe {
                                        kernels_c::gemv_q4_k_avx2(src, xi)
                                    },
                                    _ => unreachable!("kernel listed as available"),
                                };
                            }
                        });
                    for i in 0..m {
                        for c in 0..n {
                            out[i * n + c] = tmp[c * m + i];
                        }
                    }
                } else {
                    kernels::matmul_packed(x, m, k, n, out, |col, buf| {
                        w.dequant_row_into(col, buf);
                    });
                }
            }
        }
    }

    fn linear_impl(&self, x: &TensorHandle, prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let (m, k) = x.try_dims2(prefix)?;
        let n = w.rows();
        if w.cols() != k {
            return Err(EngineError::WeightShape {
                prefix: prefix.to_string(),
                expected: vec![k],
                got: vec![w.cols()],
            });
        }
        let xi = self.tensor(x)?;
        let mut out = vec![0f32; m * n];
        self.matmul(xi, m, k, &w, n, &mut out);
        Ok(TensorHandle::matrix(m, n, Arc::new(out)))
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn device_description(&self) -> String {
        let threads = rayon::current_num_threads();
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        format!(
            "cpu (rayon threads={threads}, avx2={avx2}, c_kernels={})",
            self.options.use_c_kernels
        )
    }

    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()> {
        let w = Weight::from_weight_data(&weight, self.options.storage)?;
        self.weights
            .write()
            .expect("weights poisoned")
            .insert(prefix.to_string(), Arc::new(w));
        Ok(())
    }

    fn has_weight(&self, prefix: &str) -> bool {
        self.weights
            .read()
            .expect("weights poisoned")
            .contains_key(prefix)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>> {
        self.weights
            .read()
            .expect("weights poisoned")
            .get(prefix)
            .map(|w| vec![w.rows(), w.cols()])
    }

    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let hidden = w.cols();
        let mut out = vec![0f32; input_ids.len() * hidden];
        let mut scratch = vec![0f32; hidden];
        for (i, &id) in input_ids.iter().enumerate() {
            if id as usize >= w.rows() {
                return Err(EngineError::InvalidArgument(format!(
                    "token id {id} out of vocab ({} rows in {prefix})",
                    w.rows()
                )));
            }
            out[i * hidden..(i + 1) * hidden].copy_from_slice(w.row_f32(id as usize, &mut scratch));
        }
        Ok(TensorHandle::matrix(input_ids.len(), hidden, Arc::new(out)))
    }

    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        _profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.linear_impl(input, weight_prefix)
    }

    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let prefix = if self.has_weight("lm_head") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        self.linear(hidden, prefix, profile)
    }

    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle> {
        let w = self.weight(weight_prefix)?;
        let Weight::F32 { data, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{weight_prefix} (norm weights must be f32)"
            )));
        };
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols != data.len() {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![cols],
                got: vec![data.len()],
            });
        }
        let mut out = vec![0f32; rows * cols];
        kernels::rmsnorm_rows(x, rows, cols, data, eps, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} not divisible by head_dim {head_dim}"
            )));
        }
        let n_heads = cols / head_dim;
        let w = self.weight(weight_prefix)?;
        let Weight::F32 { data, .. } = &*w else {
            return Err(EngineError::MissingWeight(format!(
                "{weight_prefix} (norm weights must be f32)"
            )));
        };
        if data.len() != head_dim {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![head_dim],
                got: vec![data.len()],
            });
        }
        let mut out = vec![0f32; rows * cols];
        kernels::rmsnorm_rows(x, rows * n_heads, head_dim, data, eps, &mut out);
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn rope(
        &self,
        input: &TensorHandle,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (rows, cols) = input.try_dims2("rope")?;
        if positions.len() != rows {
            return Err(EngineError::TensorShape(format!(
                "rope: {} positions for {rows} tokens",
                positions.len()
            )));
        }
        if head_dim == 0 || cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "rope: {cols} cols not divisible by head_dim {head_dim}"
            )));
        }
        if rope_type == RopeType::None {
            return Ok(TensorHandle::matrix(rows, cols, Arc::new(x.clone())));
        }
        let n_heads = cols / head_dim;
        let mut out = x.clone();
        out.par_chunks_exact_mut(cols)
            .zip(positions)
            .for_each(|(row, &pos)| {
                kernels::rope_row(row, n_heads, head_dim, pos, theta, rope_type);
            });
        Ok(TensorHandle::matrix(rows, cols, Arc::new(out)))
    }

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (x, y) = (self.tensor(a)?, self.tensor(b)?);
        if x.len() != y.len() {
            return Err(EngineError::TensorShape(format!(
                "add: {} vs {}",
                x.len(),
                y.len()
            )));
        }
        let mut out = vec![0f32; x.len()];
        kernels::add(x, y, &mut out);
        Ok(TensorHandle::new(a.shape().to_vec(), Arc::new(out)))
    }

    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (_, cols) = input.try_dims2("gather_rows")?;
        let mut out = Vec::with_capacity(rows.len() * cols);
        for &r in rows {
            let r = r as usize;
            if r * cols + cols > x.len() {
                return Err(EngineError::TensorShape(format!(
                    "gather_rows: row {r} out of range"
                )));
            }
            out.extend_from_slice(&x[r * cols..(r + 1) * cols]);
        }
        Ok(TensorHandle::matrix(rows.len(), cols, Arc::new(out)))
    }

    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let out: Vec<f32> = v.iter().map(|a| 1.0 / (1.0 + (-a).exp())).collect();
        Ok(TensorHandle::new(x.shape().to_vec(), Arc::new(out)))
    }

    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle> {
        let v = self.tensor(x)?;
        let s = self.tensor(scale)?;
        let (m, n) = x.try_dims2("mul_rows")?;
        if s.len() == m {
            let mut out = vec![0f32; v.len()];
            for i in 0..m {
                for c in 0..n {
                    out[i * n + c] = v[i * n + c] * s[i];
                }
            }
            Ok(TensorHandle::matrix(m, n, Arc::new(out)))
        } else if s.len() == v.len() {
            Ok(TensorHandle::matrix(
                m,
                n,
                Arc::new(v.iter().zip(s).map(|(a, b)| a * b).collect::<Vec<f32>>()),
            ))
        } else {
            Err(EngineError::TensorShape(format!(
                "mul_rows: scale len {} for {m}x{n}",
                s.len()
            )))
        }
    }

    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle> {
        let (g, u) = (self.tensor(gate)?, self.tensor(up)?);
        if g.len() != u.len() {
            return Err(EngineError::TensorShape(format!(
                "silu_mul: {} vs {}",
                g.len(),
                u.len()
            )));
        }
        let mut out = vec![0f32; g.len()];
        kernels::silu_mul(g, u, &mut out);
        Ok(TensorHandle::new(gate.shape().to_vec(), Arc::new(out)))
    }

    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let qv = self.tensor(q)?;
        let kv = self.tensor(k)?;
        let vv = self.tensor(v)?;
        let (n_tokens, q_cols) = q.try_dims2("attention q")?;
        let (n_kv, kv_cols) = k.try_dims2("attention k")?;
        if n_kv != n_tokens || vv.len() != kv.len() {
            return Err(EngineError::TensorShape(
                "attention: q/k/v token counts differ".into(),
            ));
        }
        let layer_arc = self
            .kv
            .read()
            .expect("kv poisoned")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "attention: no KV cache allocated for {layer_prefix}"
                ))
            })?;
        let mut layer = layer_arc.write().expect("layer poisoned");
        let hd = layer.head_dim;
        let n_heads = q_cols / hd;
        let n_kv_heads = layer.num_kv_heads;
        if kv_cols != n_kv_heads * hd {
            return Err(EngineError::TensorShape(format!(
                "attention: k has {kv_cols} cols, cache expects {}",
                n_kv_heads * hd
            )));
        }
        let bs = layer.block_size;
        let attn = ctx.attention_metadata();
        if attn.slot_mapping.len() != n_tokens {
            return Err(EngineError::TensorShape(format!(
                "attention: {} slots for {n_tokens} tokens",
                attn.slot_mapping.len()
            )));
        }
        // Token -> (sequence, index within the sequence's new tokens).
        let mut tok_seq: Vec<(usize, usize)> = vec![(0, 0); n_tokens];
        for seq in 0..attn.num_seqs() {
            let (qs, qe) = (
                attn.cu_seqlens_q[seq] as usize,
                attn.cu_seqlens_q[seq + 1] as usize,
            );
            for (j, t) in (qs..qe).enumerate() {
                if t < n_tokens {
                    tok_seq[t] = (seq, j);
                }
            }
        }
        let row_len = n_kv_heads * hd;
        // 1) write new K/V into their slots (inverse map keeps the closure `Fn`)
        {
            let mut token_at_slot = vec![usize::MAX; layer.num_blocks * bs];
            for (t, &slot) in attn.slot_mapping.iter().enumerate() {
                token_at_slot[slot as usize] = t;
            }
            let kv = &kv[..];
            let vv = &vv[..];
            let KvLayer {
                k: kbuf, v: vbuf, ..
            } = &mut *layer;
            kbuf.par_chunks_exact_mut(row_len)
                .zip(vbuf.par_chunks_exact_mut(row_len))
                .enumerate()
                .for_each(|(slot, (kd, vd))| match token_at_slot[slot] {
                    usize::MAX => {}
                    t => {
                        kd.copy_from_slice(&kv[t * row_len..(t + 1) * row_len]);
                        vd.copy_from_slice(&vv[t * row_len..(t + 1) * row_len]);
                    }
                });
        }
        // 2) attend (one rayon task per query token; read-only on the cache)
        let mut out = vec![0f32; n_tokens * q_cols];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = n_heads / n_kv_heads;
        let max_seq = attn.max_seq_len.max(1);
        out.par_chunks_exact_mut(q_cols)
            .zip(&tok_seq)
            .for_each(|(orow, &(seq, j))| {
                let q_start = attn.cu_seqlens_q[seq] as usize;
                let t = q_start + j;
                let kv_len = attn.seq_lens[seq] as usize;
                let n_new = attn.cu_seqlens_q[seq + 1] as usize - q_start;
                let pos = kv_len - n_new + j; // causal: attend to 0..=pos
                let table = &attn.block_tables[seq * attn.max_blocks_per_seq..];
                let slot_of = |p: usize| -> usize { (table[p / bs] as usize) * bs + p % bs };
                let mut scores = vec![0f32; max_seq];
                for h in 0..n_heads {
                    let kvh = h / group;
                    let qrow = &qv[t * q_cols + h * hd..t * q_cols + (h + 1) * hd];
                    for (p, sc) in scores.iter_mut().enumerate().take(pos + 1) {
                        let r = layer.row(slot_of(p));
                        let kr = &layer.k[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        *sc = kernels::dot_f32(qrow, kr) * scale;
                    }
                    kernels::softmax_in_place(&mut scores[..=pos]);
                    let o = &mut orow[h * hd..(h + 1) * hd];
                    o.iter_mut().for_each(|x| *x = 0.0);
                    for (p, &prob) in scores.iter().enumerate().take(pos + 1) {
                        if prob == 0.0 {
                            continue;
                        }
                        let r = layer.row(slot_of(p));
                        let vr = &layer.v[r.start + kvh * hd..r.start + (kvh + 1) * hd];
                        for d in 0..hd {
                            o[d] += prob * vr[d];
                        }
                    }
                }
            });
        Ok(TensorHandle::matrix(n_tokens, q_cols, Arc::new(out)))
    }

    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let x = self.tensor(router_logits)?;
        let (rows, e) = router_logits.try_dims2("router")?;
        if k == 0 || k > e {
            return Err(EngineError::InvalidArgument(format!(
                "top-k={k} invalid for {e} experts"
            )));
        }
        let per_row: Vec<(Vec<u32>, Vec<f32>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut idx: Vec<usize> = (0..e).collect();
                idx.select_nth_unstable_by(k - 1, |&a, &b| x[r * e + b].total_cmp(&x[r * e + a]));
                idx.truncate(k);
                idx.sort_unstable_by(|&a, &b| x[r * e + b].total_cmp(&x[r * e + a]));
                let max = x[r * e + idx[0]];
                let exps: Vec<f32> = idx.iter().map(|&i| (x[r * e + i] - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let weights = if normalize {
                    exps.iter().map(|v| v / sum).collect::<Vec<f32>>()
                } else {
                    // softmax over all experts restricted to the selected k
                    let total: f32 = (0..e).map(|i| (x[r * e + i] - max).exp()).sum();
                    exps.iter().map(|v| v / total).collect::<Vec<f32>>()
                };
                (idx.iter().map(|&i| i as u32).collect(), weights)
            })
            .collect();
        let mut ids = Vec::with_capacity(rows * k);
        let mut weights = Vec::with_capacity(rows * k);
        for (i, w) in per_row {
            ids.extend(i);
            weights.extend(w);
        }
        Ok((ids, weights))
    }

    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        _profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let x = self.tensor(input)?;
        let (m, hidden) = input.try_dims2("moe")?;
        let k = topk_ids.len() / m.max(1);
        if k == 0 || topk_weights.len() != topk_ids.len() {
            return Err(EngineError::InvalidArgument(
                "moe: topk ids/weights do not match input".into(),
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
                let e = topk_ids[t * k + j] as usize;
                by_expert[e].push((t, topk_weights[t * k + j]));
            }
        }
        let mut out = vec![0f32; m * hidden];
        for (e, members) in by_expert.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let gate = self.weight(&format!("{prefix}.{e}.gate_proj"))?;
            let up = self.weight(&format!("{prefix}.{e}.up_proj"))?;
            let down = self.weight(&format!("{prefix}.{e}.down_proj"))?;
            let n = members.len();
            let mut xe = vec![0f32; n * hidden];
            for (i, &(t, _)) in members.iter().enumerate() {
                xe[i * hidden..(i + 1) * hidden].copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
            }
            let ff = gate.rows();
            let mut g = vec![0f32; n * ff];
            let mut u = vec![0f32; n * ff];
            self.matmul(&xe, n, hidden, &gate, ff, &mut g);
            self.matmul(&xe, n, hidden, &up, ff, &mut u);
            let mut act = vec![0f32; n * ff];
            kernels::silu_mul(&g, &u, &mut act);
            let mut d = vec![0f32; n * hidden];
            self.matmul(&act, n, ff, &down, hidden, &mut d);
            for (i, &(t, w)) in members.iter().enumerate() {
                for c in 0..hidden {
                    out[t * hidden + c] += w * d[i * hidden + c];
                }
            }
        }
        Ok(TensorHandle::matrix(m, hidden, Arc::new(out)))
    }

    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>> {
        let x = self.tensor(logits)?;
        let (rows, cols) = logits.try_dims2("argmax")?;
        Ok((0..rows)
            .into_par_iter()
            .map(|r| sampling::argmax(&x[r * cols..(r + 1) * cols]))
            .collect())
    }

    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let x = self.tensor(logits)?;
        let (rows, cols) = logits.try_dims2("logits")?;
        if rows != num_seqs || params.len() != num_seqs {
            return Err(EngineError::InvalidArgument(format!(
                "sample: {num_seqs} sequences expected, got {rows} rows and {} param sets",
                params.len()
            )));
        }
        let mut tokens = vec![0u32; num_seqs];
        for r in 0..num_seqs {
            let mut rng = SmallRng::new(
                params[r]
                    .seed
                    .unwrap_or_else(|| self.rng.lock().expect("rng").next_u64()),
            );
            tokens[r] = sampling::sample(&x[r * cols..(r + 1) * cols], &params[r], &mut rng);
        }
        Ok(tokens)
    }

    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut kv = self.kv.write().expect("kv poisoned");
        if let Some(existing) = kv.get(layer_prefix) {
            let l = existing.read().expect("layer poisoned");
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
            {
                return Ok(());
            }
        }
        kv.insert(
            layer_prefix.to_string(),
            Arc::new(RwLock::new(KvLayer::new(
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            ))),
        );
        Ok(())
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        self.kv
            .read()
            .expect("kv poisoned")
            .get(layer_prefix)
            .map(|l| l.read().expect("layer").num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
        if src_blocks.len() != dst_blocks.len() {
            return Err(EngineError::InvalidArgument(
                "kv_copy_blocks: src/dst length mismatch".into(),
            ));
        }
        for layer in self.kv.read().expect("kv poisoned").values() {
            let mut l = layer.write().expect("layer poisoned");
            let bs = l.block_size;
            let rows_per_block = bs * l.num_kv_heads * l.head_dim;
            for (&s, &d) in src_blocks.iter().zip(dst_blocks) {
                if s < 0 || d < 0 || (s as usize) >= l.num_blocks || (d as usize) >= l.num_blocks {
                    return Err(EngineError::InvalidArgument(format!(
                        "kv_copy_blocks: {s} -> {d} out of range"
                    )));
                }
                let src = (s as usize) * rows_per_block..((s as usize) + 1) * rows_per_block;
                let dst = (d as usize) * rows_per_block;
                l.k.copy_within(src.clone(), dst);
                l.v.copy_within(src, dst);
            }
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        Ok(self.tensor(t)?.clone())
    }

    fn synchronize(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use engine_core::{ForwardContext, QuantType};

    fn q4k_weight(rows: usize) -> WeightData {
        let mut data = vec![0u8; rows * 144];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (i * 7 % 251) as u8;
        }
        WeightData::new(vec![rows, 256], QuantType::Q4K, Bytes::from(data)).unwrap()
    }

    #[test]
    fn packed_and_f32_paths_agree() {
        let opts = CpuBackendOptions {
            storage: WeightStorage::AlwaysF32,
            ..Default::default()
        };
        let (b, b2) = (CpuBackend::default(), CpuBackend::new(opts));
        b.load_weight("w", q4k_weight(2)).unwrap();
        b2.load_weight("w", q4k_weight(2)).unwrap();
        let x = TensorHandle::matrix(
            3,
            256,
            Arc::new(
                (0..768)
                    .map(|i| (i as f32) * 0.01 - 3.0)
                    .collect::<Vec<f32>>(),
            ),
        );
        let p = KernelDispatchProfile::LowLatencySingle;
        let a = b.get_floats(&b.linear(&x, "w", p).unwrap()).unwrap();
        let c = b2.get_floats(&b2.linear(&x, "w", p).unwrap()).unwrap();
        assert_eq!(a.len(), 6);
        assert!(
            (a[0] - c[0]).abs() < 1e-5 && (a[5] - c[5]).abs() < 1e-5,
            "{a:?} vs {c:?}"
        );
    }

    #[test]
    fn paged_attention_matches_dense_math() {
        let b = CpuBackend::default();
        let (bs, hd, n_kv, n_heads) = (2usize, 4usize, 1usize, 2usize);
        b.allocate_kv_cache("l0", 4, bs, n_kv, hd).unwrap();
        let qf: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.1).sin()).collect(); // 3 tokens x 8
        let kf: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.2).cos()).collect(); // 3 tokens x 4
        let vf: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.3 + 1.0).cos()).collect();
        let q = TensorHandle::matrix(3, n_heads * hd, Arc::new(qf.clone()));
        let k = TensorHandle::matrix(3, n_kv * hd, Arc::new(kf.clone()));
        let v = TensorHandle::matrix(3, n_kv * hd, Arc::new(vf.clone()));
        // seq0: table [0,1], cached pos0,pos1 in slots 0,1; new pos2 (token 0) -> slot 2
        // seq1: table [2,3], cached pos0 in slot 4; new pos1,pos2 (tokens 1,2) -> slots 5,6
        let (cu, seq_lens, block_tables, slots) =
            ([0i32, 1, 3], [3i32, 3], [0i32, 1, 2, 3], [2i32, 5, 6]);
        {
            let l = b.kv.read().unwrap().get("l0").unwrap().clone();
            let mut l = l.write().unwrap();
            for slot in [0usize, 1, 4] {
                let r = l.row(slot);
                l.k[r.clone()].copy_from_slice(&kf[..hd]);
                l.v[r].copy_from_slice(&vf[..hd]);
            }
        }
        let ctx = ForwardContext {
            profile: KernelDispatchProfile::HighThroughputBatched,
            cu_seqlens_q: &cu,
            slot_mapping: &slots,
            seq_lens: &seq_lens,
            block_tables: &block_tables,
            max_blocks_per_seq: 2,
            max_seq_len: 3,
            backend: &b,
        };
        let out = b
            .get_floats(&b.attention(&q, &k, &v, "l0", &ctx).unwrap())
            .unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let cached = &kf[..hd];
        let cached_v = &vf[..hd];
        // per sequence: list of (K, V) for positions 0..3
        #[allow(clippy::type_complexity)]
        let seqs: [(usize, usize, Vec<(&[f32], &[f32])>); 2] = [
            (
                0,
                1,
                vec![
                    (cached, cached_v),
                    (cached, cached_v),
                    (&kf[0..hd], &vf[0..hd]),
                ],
            ),
            (
                1,
                2,
                vec![
                    (cached, cached_v),
                    (&kf[hd..2 * hd], &vf[hd..2 * hd]),
                    (&kf[2 * hd..], &vf[2 * hd..]),
                ],
            ),
        ];
        let mut expect = vec![0f32; 3 * n_heads * hd];
        for (qstart, n_new, kv) in seqs {
            for j in 0..n_new {
                let pos = 3 - n_new + j;
                for h in 0..n_heads {
                    let qrow = &qf[(qstart + j) * n_heads * hd + h * hd..][..hd];
                    let mut sc = vec![];
                    sc.extend(
                        kv.iter()
                            .take(pos + 1)
                            .map(|(k, _)| kernels::dot_f32(qrow, k) * scale),
                    );
                    kernels::softmax_in_place(&mut sc);
                    for p in 0..=pos {
                        for d in 0..hd {
                            expect[(qstart + j) * n_heads * hd + h * hd + d] += sc[p] * kv[p].1[d];
                        }
                    }
                }
            }
        }
        for (a, e) in out.iter().zip(&expect) {
            assert!((a - e).abs() < 1e-5, "{out:?} vs {expect:?}");
        }
    }
}
