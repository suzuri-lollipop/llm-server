//! The `ComputeBackend` trait: the single boundary between the Rust
//! orchestration layer and the C/C++/SIMD/GPU kernel layer.
//!
//! Design rules (see `docs/plan.md` section 3):
//!
//! * Models never see memory. They pass [`TensorHandle`]s back to the backend
//!   and address weights by *prefix* (e.g. `model.layers.3.mlp.up_proj`).
//! * The backend owns the paged KV storage. The scheduler only manages logical
//!   block ids; `slot_mapping` / `block_tables` tell the backend where the
//!   pages of each sequence live.
//! * All KV *data* operations (writing K/V during attention, copy-on-write of
//!   blocks) are issued in forward-stream order. A backend that has an
//!   asynchronous stream must serialize them there, which is the rule that
//!   keeps hybrid recurrent models (Mamba / DeltaNet) race free.

use std::any::Any;
use std::sync::Arc;

use crate::config::{KvDtype, RopeType, SamplingParams};
use crate::tensor::TensorHandle;
use crate::weights::WeightData;
use crate::Result;

/// Opaque backend-resident sparse KV cell selection table (`[num_rows, max_sel]`
/// plus per-row counts `[num_rows]`).
///
/// Allows target sparse attention to export selections to DFly2 without D2H/H2D
/// round-trips or mid-layer stream synchronizations.
#[derive(Clone)]
pub struct SparseSelectionDevice {
    pub num_rows: usize,
    pub max_sel: usize,
    pub data: Arc<dyn Any + Send + Sync>,
}

/// Per-row input specification for [`ComputeBackend::verify_speculative_tokens`].
#[derive(Clone, Debug)]
pub struct SpecVerifyRowSpec {
    /// `Some((draft_token, q_dist))` for draft verification rows `0..k`;
    /// `None` for bonus or non-speculative emitting rows.
    pub draft: Option<(u32, crate::model::DraftSparseDist)>,
    pub params: SamplingParams,
}

/// Per-row outcome of [`ComputeBackend::verify_speculative_tokens`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecVerifyRowOut {
    /// `true` iff this draft row was accepted (`token == draft_token`).
    pub accepted: bool,
    /// Accepted draft token, residual sample on rejection, or bonus sample.
    pub token: u32,
}

/// Slice of pre-encoded vision embeddings to scatter into a flattened step batch.
#[derive(Clone, Debug)]
pub struct BatchVisionSlice {
    /// First row index in the current flattened batch (`0..T`).
    pub batch_row_offset: usize,
    /// First row index inside `data` (`0..span_rows`).
    pub span_row_offset: usize,
    /// Number of rows to overwrite (`batch_row_offset + num_rows <= T`).
    pub num_rows: usize,
    /// Embedding width (`hidden_size`).
    pub hidden_size: usize,
    /// Shared row-major FP32 vision embedding table (`[span_rows, hidden_size]`).
    pub data: Arc<Vec<f32>>,
}

/// Interleaved 3D M-RoPE axis assignment for rotary pair `pair_i in 0..rot_dim/2`
/// with `sections = [s_t, s_h, s_w]` (e.g. `[12, 10, 10]` for Hy4-flash).
///
/// Returns `0` (`t`), `1` (`h`), or `2` (`w`).
#[inline]
pub const fn mrope_axis(pair_i: usize, sections: [usize; 3]) -> usize {
    let trip = pair_i / 3;
    match pair_i % 3 {
        1 if trip < sections[1] => 1,
        2 if trip < sections[2] => 2,
        _ => 0,
    }
}

/// Which family of kernels a call should dispatch to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelDispatchProfile {
    /// Single sequence, latency bound: fixed command graph, fused kernels.
    LowLatencySingle,
    /// Many sequences, throughput bound: tiled GEMM, FlashAttention prefill.
    HighThroughputBatched,
}

/// Concrete matmul kernel chosen for a batch of `m` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatmulKernel {
    /// Memory-bandwidth bound; one (or a few) rows against the weight matrix.
    Gemv,
    /// Compute bound; tiled matrix-matrix product.
    Gemm,
}

impl KernelDispatchProfile {
    /// Decode with `m` query tokens: small `m` is launch/bandwidth bound and
    /// wants GEMV, larger `m` is compute bound and wants a tiled GEMM. The
    /// low-latency engine keeps the GEMV path a little longer because it rarely
    /// batches and prefers the fixed, fused decode command graph.
    pub const fn matmul_kernel(self, m: usize) -> MatmulKernel {
        let threshold = match self {
            KernelDispatchProfile::LowLatencySingle => 4,
            KernelDispatchProfile::HighThroughputBatched => 8,
        };
        if m <= threshold {
            MatmulKernel::Gemv
        } else {
            MatmulKernel::Gemm
        }
    }
}

/// Per-step attention layout shared by both engines.
///
/// All sequences in a step are *flattened* into one ragged batch (no padding):
/// token `t` of sequence `i` lives at flat index `cu_seqlens_q[i] + t`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionMetadata<'a> {
    /// `[n_seqs + 1]` flat query offsets.
    pub cu_seqlens_q: &'a [i32],
    /// KV cache slot written for every flat token.
    pub slot_mapping: &'a [i32],
    /// KV length (cached + new) of every sequence.
    pub seq_lens: &'a [i32],
    /// Flattened block tables, row-major `[n_seqs][max_blocks_per_seq]`.
    pub block_tables: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub max_seq_len: usize,
}

impl<'a> AttentionMetadata<'a> {
    pub fn num_seqs(&self) -> usize {
        self.seq_lens.len()
    }

    /// Total number of flat query tokens.
    pub fn num_tokens(&self) -> usize {
        self.cu_seqlens_q
            .len()
            .saturating_sub(1)
            .max(self.slot_mapping.len())
    }

    /// Slot holding the KV of logical position `pos` of sequence `seq`.
    pub fn slot_of(&self, seq: usize, pos: usize, block_size: usize) -> i32 {
        let block = self.block_tables[seq * self.max_blocks_per_seq + pos / block_size];
        block * block_size as i32 + (pos % block_size) as i32
    }
}

/// Per-sequence `(prompt_mrope, rope_delta)` metadata entry.
pub type SeqMropeEntry = (Option<Arc<Vec<[u32; 3]>>>, i32);

/// Everything a model's `forward()` is allowed to know about the step.
///
/// The model receives flat `input_ids`/`positions` plus this context and
/// nothing else, so one model implementation runs unchanged under the
/// low-latency and the high-throughput engine (design principle 2).
pub struct ForwardContext<'a> {
    pub profile: KernelDispatchProfile,
    pub cu_seqlens_q: &'a [i32],
    pub slot_mapping: &'a [i32],
    pub seq_lens: &'a [i32],
    pub block_tables: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub max_seq_len: usize,
    /// Tokens per KV block of the scheduler that built this batch (0 = the
    /// model's configured block size).
    pub block_size: usize,
    pub backend: &'a dyn ComputeBackend,
    /// Request id of every sequence in the batch (recurrent state is keyed
    /// by request so it survives chunked prefill and batching).
    pub seq_ids: &'a [u64],
    /// Tokens of every sequence that precede this batch (for n-gram lookups).
    pub history: &'a [Vec<u32>],
    /// Optional explicit emitting row indices in `0..T` (`None` = default last
    /// token of every sequence; `Some(&[])` = non-emitting prefill chunk that
    /// may skip final-layer FFN / norm / `lm_head`).
    pub logit_rows: Option<&'a [u32]>,
    /// Optional pre-encoded vision embedding slices overwriting synthetic prompt rows.
    pub vision_embeds: &'a [BatchVisionSlice],
    /// Optional per-query-token 3D M-RoPE coordinates `[t, h, w]` (length `T`).
    pub mrope_positions: Option<&'a [[u32; 3]]>,
    /// Optional per-sequence `(prompt_mrope, rope_delta)` metadata (length `num_seqs`),
    /// used by sparse indexer key pooling to assign exact 3D rotary coordinates to
    /// pooled prefix cells across chunk boundaries.
    pub seq_mrope: Option<&'a [SeqMropeEntry]>,
    /// 3D interleaved M-RoPE pair sections `[s_t, s_h, s_w]` (set by the model when M-RoPE is active).
    pub mrope_sections: [usize; 3],
}

impl<'a> ForwardContext<'a> {
    pub fn new(
        profile: KernelDispatchProfile,
        attn: &AttentionMetadata<'a>,
        backend: &'a dyn ComputeBackend,
    ) -> Self {
        Self {
            profile,
            cu_seqlens_q: attn.cu_seqlens_q,
            slot_mapping: attn.slot_mapping,
            seq_lens: attn.seq_lens,
            block_tables: attn.block_tables,
            max_blocks_per_seq: attn.max_blocks_per_seq,
            max_seq_len: attn.max_seq_len,
            block_size: 0,
            backend,
            seq_ids: &[],
            history: &[],
            logit_rows: None,
            vision_embeds: &[],
            mrope_positions: None,
            seq_mrope: None,
            mrope_sections: [0, 0, 0],
        }
    }

    /// Look up the 3D M-RoPE coordinate `[t, h, w]` for logical cell `cell` of
    /// sequence `seq` (defaults to `[cell, cell, cell]` when M-RoPE is inactive).
    #[inline]
    pub fn mrope_for_seq_cell(&self, seq: usize, cell: usize) -> [u32; 3] {
        if let Some(sm) = self.seq_mrope.and_then(|v| v.get(seq)) {
            if let Some(pm) = &sm.0 {
                if let Some(&pos) = pm.get(cell) {
                    return pos;
                }
            }
            let p = (cell as i64 + sm.1 as i64).max(0) as u32;
            return [p, p, p];
        }
        let p = cell as u32;
        [p, p, p]
    }

    pub fn attention_metadata(&self) -> AttentionMetadata<'_> {
        AttentionMetadata {
            cu_seqlens_q: self.cu_seqlens_q,
            slot_mapping: self.slot_mapping,
            seq_lens: self.seq_lens,
            block_tables: self.block_tables,
            max_blocks_per_seq: self.max_blocks_per_seq,
            max_seq_len: self.max_seq_len,
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.slot_mapping.len()
    }
}

/// Device + kernel abstraction (`Backend` trait in the plan).
///
/// Implementations: `backend-cpu` (pure Rust FP32 reference + SIMD), and
/// `backend-cuda` (C ABI over nvcc-compiled kernels).
/// Sparse compressed-KV selection produced by [`ComputeBackend::dsv41_sparse_indexer`].
/// CPU backends return `Host`, while CUDA keeps indices device-resident (`Device`)
/// to avoid per-layer D2H/H2D transfers across all 38 consumer layers.
#[derive(Clone)]
pub enum Dsv41Selection {
    Host(Vec<Vec<i32>>),
    Device {
        /// `[T, max_sel]` `i32` compressed cache slot indices (opaque backend buffer).
        slots: TensorHandle,
        /// `[T]` `i32` valid selection counts per token (opaque backend buffer).
        counts: TensorHandle,
        max_sel: usize,
    },
}

/// Optional level-1 candidate block mask passed from `candidate_source_layer` (layer 20)
/// to subsequent indexer layers (`24, 28, 32, 36`).
#[derive(Clone)]
pub enum Dsv41CandBlocks {
    Host(Vec<Vec<usize>>),
    Device {
        /// `[T, max_blocks]` `u8` mask (opaque backend buffer).
        mask: TensorHandle,
        max_blocks: usize,
    },
}

pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// Human readable device description for logs and benchmarks.
    fn device_description(&self) -> String {
        self.name().to_string()
    }

    // ---------------------------------------------------------------- weights
    /// Store a weight under `prefix`. Quantized weights may stay quantized;
    /// the backend decides whether to keep them packed (fast kernels) or to
    /// dequantize once at load time (reference path).
    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()>;

    fn has_weight(&self, prefix: &str) -> bool;

    /// Upload one 3-D expert tensor `[experts, ffn, hidden]` for the MoE under
    /// `{prefix}.{e}.{proj}_proj` (e = expert). Backends that can share one
    /// allocation for all experts return `true`; the default returns `false`
    /// and the loader stores the experts one by one.
    fn load_expert_group(
        &self,
        _prefix: &str,
        _proj: &'static str,
        _weight: &WeightData,
    ) -> Result<bool> {
        Ok(false)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>>;

    /// Called once after the last weight; backends may finalize layouts here.
    fn finish_loading(&self) -> Result<()> {
        Ok(())
    }

    // -------------------------------------------------------------- primitives
    /// `embed_tokens[input_ids]` -> `[num_tokens, hidden]`.
    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle>;

    /// Start background host-RAM gathering for multiple upcoming E4M3 embedding
    /// row batches (e.g. Hy4 Engram layers 1, 5, 9, 13), overlapping page faults
    /// and gather copies with GPU layer computation. Returns a token for
    /// [`Self::take_prefetched_e4m3_slice`] or `None` if not supported / inactive.
    fn prefetch_e4m3_embeddings(&self, _prefix: &str, _batches: &[Vec<u32>]) -> Option<u64> {
        None
    }

    /// Consume `[row_start .. row_start + row_count)` rows from prefetched
    /// `batch_idx`, upload to device, and dequantize E4M3 -> FP32. Returns `None`
    /// if no valid prefetch matches so the caller can fall back to `embedding()`.
    fn take_prefetched_e4m3_slice(
        &self,
        _token: u64,
        _batch_idx: usize,
        _row_start: usize,
        _row_count: usize,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Cancel an in-flight E4M3 prefetch job on early return or error.
    fn cancel_prefetched_e4m3(&self, _token: u64) {}

    /// Overwrite selected row spans of `x` (`[T, cols]`) with host FP32 vision
    /// embeddings from `slices`, returning the updated `[T, cols]` tensor.
    fn overwrite_rows_host(
        &self,
        x: &TensorHandle,
        slices: &[BatchVisionSlice],
    ) -> Result<TensorHandle> {
        if slices.is_empty() {
            return Ok(x.clone());
        }
        let (rows, cols) = x.try_dims2("overwrite_rows_host")?;
        let mut buf = self.get_floats(x)?;
        for s in slices {
            if s.hidden_size != cols
                || s.batch_row_offset + s.num_rows > rows
                || (s.span_row_offset + s.num_rows) * cols > s.data.len()
            {
                return Err(crate::EngineError::TensorShape(format!(
                    "overwrite_rows_host: slice [{}..+{}) dim {} out of bounds for [{rows}, {cols}]",
                    s.batch_row_offset, s.num_rows, s.hidden_size
                )));
            }
            let src = &s.data[s.span_row_offset * cols..(s.span_row_offset + s.num_rows) * cols];
            let dst = &mut buf[s.batch_row_offset * cols..(s.batch_row_offset + s.num_rows) * cols];
            dst.copy_from_slice(src);
        }
        self.host_tensor(rows, cols, buf)
    }

    /// `input @ W^T` with `W` stored under `weight_prefix` as `[out, in]`.
    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle>;

    /// Several projections of the same input, one weight per prefix, in
    /// prefix order. Backends may run them as one kernel; the default loops.
    fn linears(
        &self,
        input: &TensorHandle,
        prefixes: &[&str],
        profile: KernelDispatchProfile,
    ) -> Result<Vec<TensorHandle>> {
        prefixes
            .iter()
            .map(|p| self.linear(input, p, profile))
            .collect()
    }

    /// Final vocabulary projection. Separate from `linear` so backends can
    /// fuse the last norm, use a tied embedding or restrict the vocabulary.
    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle>;

    /// `x / sqrt(mean(x^2) + eps) * w`.
    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle>;

    /// RMSNorm without a weight: `x / sqrt(mean(x^2) + eps)` over the last
    /// axis (the hyper-connection and Engram norms of Hy4-flash).
    fn rmsnorm_plain(&self, input: &TensorHandle, eps: f32) -> Result<TensorHandle>;

    /// `[T, a]` and `[T, b]` side by side -> `[T, a + b]`.
    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle>;

    /// A tensor from host values, row-major `[rows, cols]` (masks, routing
    /// results and other per-token data computed on the host).
    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle>;

    /// Rotary position embedding on `[num_tokens, num_heads * head_dim]`.
    /// `head_dim` fixes the pairing of the rotation; `rot_dim` (<= head_dim,
    /// even) is the number of leading head dimensions that rotate, the rest
    /// pass through unchanged (partial rotary, `rope.dimension_count`).
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        input: &TensorHandle,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<TensorHandle>;

    /// RMSNorm applied independently to every `head_dim`-sized group of the
    /// last axis (Qwen3-style `q_norm`/`k_norm`).
    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle>;

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle>;

    /// Pick rows `rows` out of a 2-D tensor -> `[rows.len(), cols]`. Used to
    /// compute the vocabulary projection only for the positions that emit.
    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle>;

    /// Slice contiguous rows `[start .. start + count)` from a 2-D tensor -> `[count, cols]`.
    fn slice_rows(&self, input: &TensorHandle, start: usize, count: usize) -> Result<TensorHandle> {
        let rows: Vec<u32> = (start..start + count).map(|r| r as u32).collect();
        self.gather_rows(input, &rows)
    }

    /// Allocate a 2-D `[rows, cols]` destination buffer to be filled via [`Self::copy_rows_into`].
    /// Contents are unspecified until overwritten.
    fn alloc_uninit_matrix(&self, rows: usize, cols: usize) -> Result<TensorHandle> {
        self.host_tensor(rows, cols, vec![0.0; rows * cols])
    }

    /// Copy `src` (`[src_rows, cols]`) into `dst` (`[dst_rows, cols]`) starting at
    /// `dst_row_offset`, mutating `dst` in-place when uniquely owned and outside graph capture.
    fn copy_rows_into(
        &self,
        dst: TensorHandle,
        dst_row_offset: usize,
        src: &TensorHandle,
    ) -> Result<TensorHandle> {
        let (dst_rows, dst_cols) = dst.try_dims2("copy_rows_into dst")?;
        let (src_rows, src_cols) = src.try_dims2("copy_rows_into src")?;
        if dst_cols != src_cols || dst_row_offset + src_rows > dst_rows {
            return Err(crate::EngineError::TensorShape(format!(
                "copy_rows_into: dst=[{dst_rows}, {dst_cols}] offset={dst_row_offset} src=[{src_rows}, {src_cols}]"
            )));
        }
        let mut out = self.get_floats(&dst)?;
        let s = self.get_floats(src)?;
        let start = dst_row_offset * dst_cols;
        out[start..start + src_rows * dst_cols].copy_from_slice(&s);
        self.host_tensor(dst_rows, dst_cols, out)
    }

    /// Concatenate 2-D tensors along the row axis -> `[sum(rows), cols]`.
    fn concat_rows(&self, parts: &[&TensorHandle]) -> Result<TensorHandle> {
        if parts.is_empty() {
            return Err(crate::EngineError::InvalidArgument(
                "concat_rows: empty".into(),
            ));
        }
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        let cols = parts[0].shape()[1];
        let mut total_rows = 0usize;
        let mut out = Vec::new();
        for p in parts {
            let (r, c) = p.try_dims2("concat_rows")?;
            if c != cols {
                return Err(crate::EngineError::InvalidArgument(format!(
                    "concat_rows: col mismatch {c} vs {cols}"
                )));
            }
            total_rows += r;
            out.extend_from_slice(&self.get_floats(p)?);
        }
        self.host_tensor(total_rows, cols, out)
    }

    /// `silu(x)` element-wise.
    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle>;

    /// Element-wise product.
    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle>;

    /// `sigmoid(x)` element-wise.
    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle>;

    /// Multiply every row of `x` (`[m, n]`) by `scale[i]` (`[m]` or `[m, 1]`).
    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle>;

    /// `x * s`, element-wise.
    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle>;

    /// `x + s`, element-wise.
    fn add_scalar(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        if s == 0.0 {
            return Ok(x.clone());
        }
        let (r, c) = (x.shape()[0], x.shape()[1]);
        self.add(x, &self.host_tensor(r, c, vec![s; r * c])?)
    }

    /// Rotary position embedding on the trailing `rot_dim` of every `head_dim`
    /// head in `x` `[T, heads * head_dim]` using `RopeType::Norm`; the leading
    /// `head_dim - rot_dim` channels pass through unchanged.
    #[allow(clippy::too_many_arguments)]
    fn rope_tail(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        let t = x.shape()[0];
        let flat = self.reshape(x, t * heads, head_dim)?;
        let (front, back) = self.split_cols(&flat, head_dim - rot_dim)?;
        let tail_pos: Vec<u32> = positions
            .iter()
            .flat_map(|&p| std::iter::repeat_n(p, heads))
            .collect();
        let rotated = self.rope(&back, &tail_pos, theta, RopeType::Norm, rot_dim, rot_dim)?;
        let both = self.concat_cols(&front, &rotated)?;
        self.reshape(&both, t, heads * head_dim)
    }

    /// Rotary position embedding (plain or YaRN, forward or inverse) on the
    /// trailing `rot_dim` channels of every `head_dim`-wide head in `x`
    /// `[T, heads * head_dim]` using `RopeType::Norm` and `mscale = 1.0`.
    /// When `inverse == true`, applies `-sin` (DeepSeek-V4.1 De-RoPE).
    #[allow(clippy::too_many_arguments)]
    fn rope_tail_yarn(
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
        let t = x.shape()[0];
        let mut data = self.get_floats(x)?;
        let nope = head_dim - rot_dim;
        let half = rot_dim / 2;
        let sin_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let corr_dim = |n_rot: f32| -> f32 {
            (rot_dim as f32) * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let (low, high) = if ext_factor != 0.0 && n_ctx_orig > 0 {
            let l = corr_dim(beta_fast).floor().max(0.0);
            let h = corr_dim(beta_slow).ceil().min((rot_dim - 1) as f32);
            (l, h)
        } else {
            (0.0, 0.0)
        };
        for ti in 0..t {
            let pos = positions[ti] as f32;
            for h in 0..heads {
                let row =
                    &mut data[(ti * heads + h) * head_dim + nope..(ti * heads + h + 1) * head_dim];
                for p in 0..half {
                    let i0 = 2 * p;
                    let inv_freq = freq_base.powf(-(i0 as f32) / rot_dim as f32);
                    let theta_extrap = pos * inv_freq;
                    let theta_interp = freq_scale * theta_extrap;
                    let theta = if ext_factor != 0.0 {
                        let y = (p as f32 - low) / (high - low).max(0.001);
                        let ramp = (1.0 - y.clamp(0.0, 1.0)) * ext_factor;
                        theta_interp * (1.0 - ramp) + theta_extrap * ramp
                    } else {
                        theta_interp
                    };
                    let c = theta.cos();
                    let s = theta.sin() * sin_sign;
                    let x0 = row[i0];
                    let x1 = row[i0 + 1];
                    row[i0] = x0 * c - x1 * s;
                    row[i0 + 1] = x0 * s + x1 * c;
                }
            }
        }
        self.host_tensor(t, heads * head_dim, data)
    }

    /// Owned variant of `rope_tail_yarn` allowing backends to rotate the trailing
    /// `rot_dim` channels in-place when `x` is uniquely owned and `rot_dim` is even.
    #[allow(clippy::too_many_arguments)]
    fn rope_tail_yarn_owned(
        &self,
        x: TensorHandle,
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
        self.rope_tail_yarn(
            &x, positions, heads, head_dim, rot_dim, freq_base, freq_scale, ext_factor, beta_fast,
            beta_slow, n_ctx_orig, inverse,
        )
    }

    /// Allocate a `[rows, cols]` 2D tensor whose contents will be overwritten via
    /// `copy_into_rows` (avoids keeping chunk Vecs + `concat_rows` duplicate live).
    fn alloc_2d_uninit(&self, rows: usize, cols: usize) -> Result<TensorHandle> {
        self.host_tensor(rows, cols, vec![0.0f32; rows * cols])
    }

    /// Copy `src` `[src_rows, cols]` into rows `dst_row_offset..dst_row_offset + src_rows`
    /// of `dst` `[dst_rows, cols]`, updating `dst` in-place when uniquely owned.
    fn copy_into_rows(
        &self,
        dst: TensorHandle,
        dst_row_offset: usize,
        src: &TensorHandle,
    ) -> Result<TensorHandle> {
        let (dst_rows, cols) = dst.try_dims2("copy_into_rows dst")?;
        let (src_rows, src_cols) = src.try_dims2("copy_into_rows src")?;
        if cols != src_cols || dst_row_offset + src_rows > dst_rows {
            return Err(crate::EngineError::TensorShape(format!(
                "copy_into_rows: src [{src_rows}, {src_cols}] at {dst_row_offset} into dst [{dst_rows}, {cols}]"
            )));
        }
        let mut v = self.get_floats(&dst)?;
        let sv = self.get_floats(src)?;
        v[dst_row_offset * cols..(dst_row_offset + src_rows) * cols].copy_from_slice(&sv);
        self.host_tensor(dst_rows, cols, v)
    }

    /// DeepSeek-V4.1 mHC Sinkhorn-Knopp mixer: from `mixes` `[T, (2 + hc) * hc]`,
    /// `scale` `[3]` (`scale_prefix`), and `base` `[(2 + hc) * hc]` (`base_prefix`),
    /// produces `(pre [T, hc], post [T, hc], comb [T, hc * hc])`.
    /// `comb` is laid out row-major `[src, dst]` (dst contiguous).
    #[allow(clippy::too_many_arguments)]
    fn dsv41_hc_mixes(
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
            return Err(crate::EngineError::TensorShape(format!(
                "dsv41_hc_mixes: expected {expect} cols, got {mdim}"
            )));
        }
        let m = self.get_floats(mixes)?;
        let sc = self.get_floats(&self.embedding(&[0], scale_prefix)?)?;
        let base = self.get_floats(&self.embedding(&[0], base_prefix)?)?;
        let (s_pre, s_post, s_comb) = (sc[0], sc[1], sc[2]);
        let mut pre = vec![0f32; t * hc];
        let mut post = vec![0f32; t * hc];
        let mut comb = vec![0f32; t * hc * hc];
        for ti in 0..t {
            let mr = &m[ti * mdim..(ti + 1) * mdim];
            for h in 0..hc {
                let v_pre = mr[h] * s_pre + base[h];
                pre[ti * hc + h] = 1.0 / (1.0 + (-v_pre).exp()) + eps;
                let v_post = mr[hc + h] * s_post + base[hc + h];
                post[ti * hc + h] = 2.0 / (1.0 + (-v_post).exp());
            }
            let c = &mut comb[ti * hc * hc..(ti + 1) * hc * hc];
            for src in 0..hc {
                let mut mx = f32::NEG_INFINITY;
                for dst in 0..hc {
                    let idx = 2 * hc + src * hc + dst;
                    let v = mr[idx] * s_comb + base[idx];
                    c[src * hc + dst] = v;
                    mx = mx.max(v);
                }
                let mut rsum = 0f32;
                for dst in 0..hc {
                    let e = (c[src * hc + dst] - mx).exp();
                    c[src * hc + dst] = e;
                    rsum += e;
                }
                let inv = 1.0 / rsum;
                for dst in 0..hc {
                    c[src * hc + dst] = c[src * hc + dst] * inv + eps;
                }
            }
            // Sinkhorn-Knopp: NormCols, then (iters - 1) x (NormRows -> NormCols)
            let norm_cols = |c: &mut [f32]| {
                for dst in 0..hc {
                    let mut csum = eps;
                    for src in 0..hc {
                        csum += c[src * hc + dst];
                    }
                    let inv = 1.0 / csum;
                    for src in 0..hc {
                        c[src * hc + dst] *= inv;
                    }
                }
            };
            let norm_rows = |c: &mut [f32]| {
                for src in 0..hc {
                    let mut rsum = eps;
                    for dst in 0..hc {
                        rsum += c[src * hc + dst];
                    }
                    let inv = 1.0 / rsum;
                    for dst in 0..hc {
                        c[src * hc + dst] *= inv;
                    }
                }
            };
            norm_cols(c);
            for _ in 1..sinkhorn_iters {
                norm_rows(c);
                norm_cols(c);
            }
        }
        Ok((
            self.host_tensor(t, hc, pre)?,
            self.host_tensor(t, hc, post)?,
            self.host_tensor(t, hc * hc, comb)?,
        ))
    }

    /// DeepSeek-V4.1 mHC post-mix expansion:
    /// `out[t, dst, j] = post[t, dst] * x[t, j] + sum_src comb[t, src * hc + dst] * residual[t, src, j]`.
    fn dsv41_hc_post(
        &self,
        x: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let (t, d) = x.try_dims2("dsv41_hc_post x")?;
        let xf = self.get_floats(x)?;
        let rf = self.get_floats(residual)?;
        let pf = self.get_floats(post)?;
        let cf = self.get_floats(comb)?;
        let mut out = vec![0f32; t * hc * d];
        for ti in 0..t {
            let xr = &xf[ti * d..(ti + 1) * d];
            for dst in 0..hc {
                let p = pf[ti * hc + dst];
                let o = &mut out[(ti * hc + dst) * d..(ti * hc + dst + 1) * d];
                for j in 0..d {
                    o[j] = xr[j] * p;
                }
                for src in 0..hc {
                    let w = cf[ti * hc * hc + src * hc + dst];
                    let r = &rf[(ti * hc + src) * d..(ti * hc + src + 1) * d];
                    for j in 0..d {
                        o[j] += r[j] * w;
                    }
                }
            }
        }
        self.host_tensor(t, hc * d, out)
    }

    /// DeepSeek-V4.1 mHC post-mix expansion fused with `(x1 + x2)` (`DS-2`):
    /// avoids an intermediate `add(moe, shared)` kernel launch and `[T, D]` buffer.
    fn dsv41_hc_post_add(
        &self,
        x1: &TensorHandle,
        x2: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let sum = self.add(x1, x2)?;
        self.dsv41_hc_post(&sum, residual, post, comb, hc)
    }

    /// Consuming variant of [`Self::dsv41_hc_post`] that allows backends to
    /// update `residual` in place when it is uniquely owned.
    fn dsv41_hc_post_owned(
        &self,
        x: &TensorHandle,
        residual: TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        self.dsv41_hc_post(x, &residual, post, comb, hc)
    }

    /// Consuming variant of [`Self::dsv41_hc_post_add`] that allows backends to
    /// update `residual` in place when it is uniquely owned.
    fn dsv41_hc_post_add_owned(
        &self,
        x1: &TensorHandle,
        x2: &TensorHandle,
        residual: TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        self.dsv41_hc_post_add(x1, x2, &residual, post, comb, hc)
    }

    /// DeepSeek-V4.1 mHC pre-mix collapse:
    /// `out[t, j] = sum_{s=0..hc-1} pre[t, s] * x[t, s * d + j]`.
    fn dsv41_hc_collapse(
        &self,
        x: &TensorHandle,
        pre: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let weighted = self.mul_group_scale(x, pre, hc)?;
        self.scale(&self.group_mean(&weighted, hc)?, hc as f32)
    }

    /// DeepSeek-V4.1 fused mHC pre-mix collapse + RMSNorm (`DS-5`):
    /// computes `rmsnorm(dsv41_hc_collapse(x, pre, hc), norm_prefix, eps)` in one pass.
    fn dsv41_hc_collapse_rmsnorm(
        &self,
        x: &TensorHandle,
        pre: &TensorHandle,
        norm_prefix: &str,
        hc: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let c = self.dsv41_hc_collapse(x, pre, hc)?;
        self.rmsnorm(&c, norm_prefix, eps)
    }

    /// DeepSeek-V4.1 fused Engram apply (`DS-4`):
    /// replaces `split_cols(kv)` + `rmsnorm_groups(x, gate)` + `rmsnorm_plain(k)` +
    /// `ple_gate` + `add_grouped_scale(x, v, g)` with a single pass.
    fn dsv41_engram_apply(
        &self,
        x: &TensorHandle,
        kv: &TensorHandle,
        gate_prefix: &str,
        hc: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, xd) = x.try_dims2("dsv41_engram_apply x")?;
        let d = xd / hc;
        let (key, value) = self.split_cols(kv, hc * d)?;
        let xn_gated = self.rmsnorm_groups(x, gate_prefix, hc, eps)?;
        let key_flat = self.reshape(&key, t * hc, d)?;
        let key_norm = self.reshape(&self.rmsnorm_plain(&key_flat, eps)?, t, hc * d)?;
        let gate = self.ple_gate(&xn_gated, &key_norm, hc)?;
        self.add_grouped_scale(x, &value, &gate, hc)
    }

    /// Apply fused DeepSeek-V4.1 Engram modulation to rows `row_offset..row_offset+cnt` of `x`.
    /// Takes `x` by value so unique buffers can update in-place without doubling `[T, H*D]`.
    fn dsv41_engram_apply_slice(
        &self,
        x: TensorHandle,
        row_offset: usize,
        kv: &TensorHandle,
        gate_prefix: &str,
        hc: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (t, _) = x.try_dims2("dsv41_engram_apply_slice x")?;
        let (cnt, _) = kv.try_dims2("dsv41_engram_apply_slice kv")?;
        if row_offset == 0 && cnt == t {
            return self.dsv41_engram_apply(&x, kv, gate_prefix, hc, eps);
        }
        let mut parts = Vec::with_capacity(3);
        if row_offset > 0 {
            parts.push(self.slice_rows(&x, 0, row_offset)?);
        }
        let x_sub = self.slice_rows(&x, row_offset, cnt)?;
        parts.push(self.dsv41_engram_apply(&x_sub, kv, gate_prefix, hc, eps)?);
        if row_offset + cnt < t {
            parts.push(self.slice_rows(&x, row_offset + cnt, t - (row_offset + cnt))?);
        }
        let refs: Vec<&TensorHandle> = parts.iter().collect();
        self.stack_rows(&refs)
    }

    /// Cached single-token embedding lookup (e.g. DSpark `mask_token_id` in `token_embd`)
    /// backed by a non-pooled persistent device buffer on CUDA so repeated draft rounds
    /// avoid host gather + H2D re-upload without colliding with `reset_pool()`.
    fn cached_token_embedding(&self, token_id: u32, weight_name: &str) -> Result<TensorHandle> {
        self.embedding(&[token_id], weight_name)
    }

    /// 1-sync GPU-chained DSpark Markov + confidence + argmax head over `i_beg..w` (`DS-7`).
    /// Returns `Ok(Some((tokens_per_seq, confs_per_seq)))` when executed on device, or `Ok(None)`
    /// to fall back to the step-by-step host-orchestrated loop.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dspark_chain_head(
        &self,
        _h_pre: &TensorHandle,
        _base_logits: &TensorHandle,
        _seeds: &[u32],
        _bsz: usize,
        _w: usize,
        _i_beg: usize,
        _conf_threshold: f32,
        _has_markov: bool,
        _has_conf: bool,
        _profile: KernelDispatchProfile,
    ) -> Result<Option<(Vec<Vec<u32>>, Vec<Vec<f32>>)>> {
        Ok(None)
    }

    /// 1-sync GPU-chained stochastic DSpark Markov + confidence + sparse-Q sampling head
    /// over `i_beg..w`, matching `sample_dspark_sparse_q` (`top_k -> temp -> top_p -> multinomial`).
    /// Returns `Ok(Some((tokens, confs, dists)))` on success or `Ok(None)` for host fallback.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dspark_chain_head_stochastic(
        &self,
        _h_pre: &TensorHandle,
        _base_logits: &TensorHandle,
        _seeds: &[u32],
        _bsz: usize,
        _w: usize,
        _i_beg: usize,
        _conf_threshold: f32,
        _has_markov: bool,
        _has_conf: bool,
        _sampling: &[SamplingParams],
        _step_seeds: &[u64],
        _max_k: usize,
        _profile: KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<Vec<u32>>,
            Vec<Vec<f32>>,
            Vec<Vec<crate::model::DraftSparseDist>>,
        )>,
    > {
        Ok(None)
    }

    /// DeepSeek-V4.1 `ratio == 2` compressed-KV pooling on odd token positions:
    /// reads partner `(pos - 1)` `[prev_kv | prev_score]` from `pend_prefix` at `prev_slots`
    /// and computes numerically-stable 2-way softmax weighted average with `state_kv` / `state_score`
    /// at `odd_rows`. Returns `[odd_rows.len(), head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_pool_ratio2(
        &self,
        pend_prefix: &str,
        prev_slots: &[i32],
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        odd_rows: &[u32],
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let prev_packed = self.get_floats(&self.kv_read_rows(pend_prefix, prev_slots)?)?;
        let cur_kv = self.get_floats(&self.gather_rows(state_kv, odd_rows)?)?;
        let cur_sc = self.get_floats(&self.gather_rows(state_score, odd_rows)?)?;
        let n_blocks = odd_rows.len();
        let mut pooled = vec![0f32; n_blocks * head_dim];
        for b in 0..n_blocks {
            let pv = &prev_packed[b * 2 * head_dim..b * 2 * head_dim + head_dim];
            let ps = &prev_packed[b * 2 * head_dim + head_dim..(b + 1) * 2 * head_dim];
            let cv = &cur_kv[b * head_dim..(b + 1) * head_dim];
            let cs = &cur_sc[b * head_dim..(b + 1) * head_dim];
            let dst = &mut pooled[b * head_dim..(b + 1) * head_dim];
            for c in 0..head_dim {
                let m = ps[c].max(cs[c]);
                let w0 = (ps[c] - m).exp();
                let w1 = (cs[c] - m).exp();
                dst[c] = (w0 * pv[c] + w1 * cv[c]) / (w0 + w1);
            }
        }
        self.host_tensor(n_blocks, head_dim, pooled)
    }

    /// DeepSeek-V4.1 `ratio == 2` compressed-KV staging + pooling: persists pending
    /// even-position rows in `pend_prefix` and returns `[n_odd, head_dim]` pooled rows
    /// for all odd positions in `tok_seq_pos` (or `None` if no odd positions completed).
    #[allow(clippy::too_many_arguments)]
    fn dsv41_pool_and_stage_ratio2(
        &self,
        pend_prefix: &str,
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        head_dim: usize,
    ) -> Result<Option<TensorHandle>> {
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
        self.dsv41_pool_ratio2(
            pend_prefix,
            &prev_slots,
            state_kv,
            state_score,
            &odd_rows,
            head_dim,
        )
        .map(Some)
    }

    /// DeepSeek-V4.1 `sqrt(softplus(z))` MoE top-`k` routing with selection-only bias.
    /// Returns flat `(ids [T * k], weights [T * k])`.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let _ = layer;
        let (t, e) = logits.try_dims2("dsv41_route_topk")?;
        let lf = self.get_floats(logits)?;
        let bias = bias_prefix
            .filter(|p| self.has_weight(p))
            .and_then(|p| {
                self.embedding(&[0], p)
                    .and_then(|x| self.get_floats(&x))
                    .ok()
            })
            .filter(|b| b.len() == e);
        let mut ids = Vec::with_capacity(t * k);
        let mut weights = Vec::with_capacity(t * k);
        let mut probs = vec![0f32; e];
        let mut sel_scores = vec![0f32; e];
        let mut idx: Vec<usize> = Vec::with_capacity(e);
        for ti in 0..t {
            let row = &lf[ti * e..(ti + 1) * e];
            for i in 0..e {
                let z = row[i];
                let sp = if z > 0.0 {
                    z + (-z).exp().ln_1p()
                } else {
                    z.exp().ln_1p()
                };
                let pr = sp.max(0.0).sqrt();
                probs[i] = pr;
                sel_scores[i] = pr + bias.as_ref().map_or(0.0, |b| b[i]);
            }
            idx.clear();
            idx.extend(0..e);
            idx.sort_unstable_by(|&a, &b| sel_scores[b].total_cmp(&sel_scores[a]).then(a.cmp(&b)));
            idx.truncate(k);
            let mut w_sum = 0f32;
            let base = weights.len();
            for &id in &idx {
                let w = probs[id];
                ids.push(id as u32);
                weights.push(w);
                w_sum += w;
            }
            if normalize {
                let inv = 1.0 / (w_sum + 1e-20);
                for w in &mut weights[base..base + k] {
                    *w *= inv;
                }
            }
            if scale != 1.0 {
                for w in &mut weights[base..base + k] {
                    *w *= scale;
                }
            }
        }
        Ok((ids, weights))
    }

    /// Variant of [`Self::dsv41_route_topk`] allowing GPU backends to piggyback the
    /// MoE input activation D2H onto the same route doorbell synchronization.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_route_topk_with_x(
        &self,
        logits: &TensorHandle,
        _x_for_moe: Option<&TensorHandle>,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.dsv41_route_topk(logits, bias_prefix, layer, k, normalize, scale)
    }

    /// DeepSeek-V4.1 2-level sparse compressed-KV indexer.
    /// Default implementation returns `None` so caller falls back to CPU reference.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_sparse_indexer(
        &self,
        _iq: &TensorHandle,
        _iw: &TensorHandle,
        _comp_prefix: &str,
        _d_h: usize,
        _d_idx: usize,
        _n_idx_h: usize,
        _ratio: usize,
        _top_k: usize,
        _pick_blk: bool,
        _use_blk: bool,
        _cand_bs: usize,
        _cand_kb: usize,
        _prev_cands: Option<&Dsv41CandBlocks>,
        _ctx: &ForwardContext,
    ) -> Result<Option<(Dsv41Selection, Option<Dsv41CandBlocks>)>> {
        Ok(None)
    }

    /// Round DeepSeek-V4.1 indexer queries (`[T, n_idx_h * d_idx]`) according to the
    /// active KV cache quantization (e.g. MXFP4 when `KvDtype::Fp4` is active on CPU).
    fn dsv41_round_indexer_q(&self, iq: &TensorHandle, _d_idx: usize) -> Result<TensorHandle> {
        Ok(iq.clone())
    }

    /// Grouped low-rank output projection with an explicit weight prefix
    /// (`{weight_prefix}.g{gi}`): splits `[T, G * d_g]` into `G` groups,
    /// multiplies each by `{weight_prefix}.g{gi}` (`[r_o, d_g]`), and
    /// concatenates into `[T, G * r_o]`.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_attn_output_a_prefixed(
        &self,
        attn: &TensorHandle,
        weight_prefix: &str,
        g_cnt: usize,
        d_g: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let mut rem = attn.clone();
        let mut oa_parts: Vec<TensorHandle> = Vec::with_capacity(g_cnt);
        for gi in 0..g_cnt {
            let chunk = if gi + 1 < g_cnt {
                let (head, tail) = self.split_cols(&rem, d_g)?;
                rem = tail;
                head
            } else {
                rem.clone()
            };
            let proj = self.linear(&chunk, &format!("{weight_prefix}.g{gi}"), profile)?;
            oa_parts.push(proj);
        }
        let mut oa = oa_parts.remove(0);
        for part in oa_parts {
            oa = self.concat_cols(&oa, &part)?;
        }
        Ok(oa)
    }

    /// Grouped low-rank output projection `attn_output_a`: splits `[T, G * d_g]`
    /// into `G` groups, multiplies each by `blk.{layer}.attn_output_a.g{gi}` (`[r_o, d_g]`),
    /// and concatenates into `[T, G * r_o]`.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_attn_output_a(
        &self,
        attn: &TensorHandle,
        layer: usize,
        g_cnt: usize,
        d_g: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.dsv41_attn_output_a_prefixed(
            attn,
            &format!("blk.{layer}.attn_output_a"),
            g_cnt,
            d_g,
            profile,
        )
    }

    /// DeepSeek-V4.1 single-KV MQA (`K = V`, `N_kv = 1`, `scale = 1/sqrt(head_dim)`)
    /// accepting either host- or device-resident sparse selections.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_single_kv_attention_sel(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&Dsv41Selection>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let host_slice = match comp_selected {
            Some(Dsv41Selection::Host(v)) => Some(v.as_slice()),
            Some(Dsv41Selection::Device { .. }) => {
                return Err(crate::EngineError::Backend(format!(
                    "{}: Device Dsv41Selection not supported by default dsv41_single_kv_attention_sel",
                    self.name()
                )));
            }
            None => None,
        };
        self.dsv41_single_kv_attention(
            q,
            k_raw,
            raw_layer_prefix,
            sinks_prefix,
            window,
            comp_prefix,
            host_slice,
            ctx,
        )
    }

    /// DeepSeek-V4.1 single-KV MQA (`K = V`, `N_kv = 1`, `scale = 1/sqrt(head_dim)`)
    /// with per-head attention sinks over `[raw sliding window | selected compressed rows]`.
    /// Writes `k_raw` (`[T, head_dim]`) into `raw_layer_prefix` at `ctx.slot_mapping`.
    /// When `comp_prefix` and `comp_selected` are `Some`, each token `t` also attends
    /// to the leading `head_dim` values of `comp_prefix` at the slots in `comp_selected[t]`.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_single_kv_attention(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&[Vec<i32>]>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let _ = (
            q,
            k_raw,
            raw_layer_prefix,
            sinks_prefix,
            window,
            comp_prefix,
            comp_selected,
            ctx,
        );
        Err(crate::EngineError::Backend(format!(
            "{}: dsv41_single_kv_attention is not implemented",
            self.name()
        )))
    }

    /// 3D interleaved M-RoPE variant of [`Self::rope_tail`]: rotates the
    /// trailing `rot_dim` channels of each `head_dim` head using per-token
    /// 3D coordinates `mrope_pos[t] = [pos_t, pos_h, pos_w]` and `sections`.
    #[allow(clippy::too_many_arguments)]
    fn rope_tail_mrope(
        &self,
        x: &TensorHandle,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        let (t, cols) = x.try_dims2("rope_tail_mrope")?;
        if mrope_pos.len() != t
            || cols != heads * head_dim
            || !rot_dim.is_multiple_of(2)
            || rot_dim > head_dim
        {
            return Err(crate::EngineError::TensorShape(format!(
                "rope_tail_mrope: shape [{t}, {cols}], pos {}, heads {heads}, hd {head_dim}, rot {rot_dim}",
                mrope_pos.len()
            )));
        }
        let mut buf = self.get_floats(x)?;
        let front = head_dim - rot_dim;
        let half = rot_dim / 2;
        let freqs: Vec<f32> = (0..half)
            .map(|i| theta.powf(-2.0 * i as f32 / rot_dim as f32))
            .collect();
        let axes: Vec<usize> = (0..half).map(|i| mrope_axis(i, sections)).collect();
        for (tok, &p3) in mrope_pos.iter().enumerate() {
            for h in 0..heads {
                let base = (tok * heads + h) * head_dim + front;
                for i in 0..half {
                    let angle = p3[axes[i]] as f32 * freqs[i];
                    let (sv, cv) = angle.sin_cos();
                    let a = buf[base + 2 * i];
                    let b = buf[base + 2 * i + 1];
                    buf[base + 2 * i] = a * cv - b * sv;
                    buf[base + 2 * i + 1] = a * sv + b * cv;
                }
            }
        }
        self.host_tensor(t, cols, buf)
    }

    /// Gated DeltaNet log decay per head: `a_log * softplus(alpha + dt_bias)`
    /// for `alpha` `[T, H]` and the per-head vectors `dt_bias`, `a_log`
    /// (`[H]` or `[1, H]`). Keeping this on the device avoids a host round
    /// trip per layer and token.
    /// `g = -exp(A_log) * softplus(alpha + dt_bias)` per head, device-side.
    fn gdn_log_decay(
        &self,
        alpha: &TensorHandle,
        dt_bias: &TensorHandle,
        a_log: &TensorHandle,
    ) -> Result<TensorHandle>;

    /// Weight-backed variant of `gdn_log_decay`: reads 1-D `dt_bias` and
    /// `a_log` weights directly without a per-layer `embedding(&[0], ...)`
    /// host upload + gather launch.
    fn gdn_log_decay_weights(
        &self,
        alpha: &TensorHandle,
        dt_bias_prefix: &str,
        a_log_prefix: &str,
    ) -> Result<TensorHandle> {
        let dt_bias = self.embedding(&[0], dt_bias_prefix)?;
        let a_log = self.embedding(&[0], a_log_prefix)?;
        self.gdn_log_decay(alpha, &dt_bias, &a_log)
    }

    /// Fused per-head RMSNorm followed by RoPE.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_rope(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        let normed = self.rmsnorm_per_head(input, weight_prefix, eps, head_dim)?;
        self.rope(&normed, positions, theta, rope_type, head_dim, rot_dim)
    }

    /// Fused hyper-connection combine: `res[t, g, :] + block[t, :] * 2 * sigmoid(inject[t, g])`.
    fn hc_combine(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        inject: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        let w = self.scale(&self.sigmoid(inject)?, 2.0)?;
        self.add_grouped_scale(res, block, &w, groups)
    }

    /// `silu(gate) * up`, element-wise.
    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle>;

    /// `x * sigmoid(gate)`, element-wise.
    fn mul_sigmoid(&self, x: &TensorHandle, gate: &TensorHandle) -> Result<TensorHandle> {
        let g = self.sigmoid(gate)?;
        self.mul(x, &g)
    }

    /// Paged causal attention of one layer.
    ///
    /// `q` is `[num_tokens, num_heads * head_dim]`, `k`/`v` are
    /// `[num_tokens, num_kv_heads * head_dim]` (already rotated). The backend
    /// first writes `k`/`v` to the slots in `ctx.slot_mapping`, then every
    /// query token at position `p` attends to positions `0..=p` of its own
    /// sequence, reading past KV through `ctx.block_tables`.
    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle>;

    /// Paged causal QSA sparse attention of one layer (Qwen4 `qwen4exp`).
    ///
    /// Writes `k`/`v` into the layer's KV cache and `k_raw` into the layer's
    /// paged pooled indexer cache (`kpool`-token mean -> `rmsnorm(idx_k_norm)`
    /// -> `rope_neox(first_member_pos)`). For each query token at logical cell
    /// `pos` (`n_vis = pos + 1`, `n_pools = n_vis / kpool`), attends densely
    /// when `n_pools <= top_k / kpool`, otherwise scores all visible pooled
    /// keys against `q_idx` (`sum_h relu(dot(q_idx[h], pooled[b]))`), keeps the
    /// top `top_k / kpool` pools (ties broken by ascending pool index) plus the
    /// incomplete tail (`n_vis % kpool`), and attends only those cells.
    #[allow(clippy::too_many_arguments)]
    fn attention_qsa(
        &self,
        _q: &TensorHandle,
        _k: &TensorHandle,
        _v: &TensorHandle,
        _q_idx: &TensorHandle,
        _k_raw: &TensorHandle,
        _layer_prefix: &str,
        _idx_k_norm: &str,
        _positions: &[u32],
        _ctx: &ForwardContext,
        _kpool: usize,
        _top_k: usize,
        _rope_theta: f32,
        _rope_dim: usize,
        _rms_norm_eps: f32,
    ) -> Result<TensorHandle> {
        Err(crate::EngineError::UnsupportedArchitecture(
            "backend does not implement QSA sparse attention".into(),
        ))
    }

    /// Absorbed MLA attention of one layer (DeepSeek / Hy4 style, "MQA over
    /// a latent"): the cache holds one row of `kv_lora + rope_dim` values per
    /// token. `q` is `[T, H * (kv_lora + rope_dim)]`: per head the query with
    /// its nope part already multiplied by the key up-projection, followed by
    /// the roped part. `k` is the new cache row per token, `[T, kv_lora +
    /// rope_dim]` = the normed latent followed by the roped key part; the
    /// value of a row is its first `kv_lora` values.
    ///
    /// Scores are `q . row / sqrt(scale_dim)`. A learnable **sink** per head
    /// (weight `sinks_prefix`, `[H]`) joins the softmax as an extra logit
    /// that contributes to the denominator only. `window > 0` restricts the
    /// query at position `p` to positions `> p - window`. `selected`, when
    /// given, holds for every query token the cache slots it may attend
    /// (sparse attention); the causal rule still applies within them.
    ///
    /// Returns `[T, H * kv_lora]`: the attention output in the latent space,
    /// before the per-head value up-projection.
    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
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
        let _ = (
            q,
            k,
            layer_prefix,
            ctx,
            kv_lora,
            scale_dim,
            sinks_prefix,
            window,
            selected,
        );
        Err(crate::EngineError::UnsupportedArchitecture(
            "this backend has no MLA attention".into(),
        ))
    }

    /// The whole attention block of an MLA layer, fused where the backend
    /// can: `q` `[T, H * key_mla]` holds per head the raw nope part followed
    /// by the roped part (`key_mla = nope + rope`); `wk_b_prefix` names the
    /// per-head key up-projections `{wk_b_prefix}.h{h}` (`[kv_lora, nope]`)
    /// and `wv_b_prefix` the per-head value up-projections (`[value_mla,
    /// kv_lora]`). The block absorbs the query (`w_k_b_h . q_nope_h`), attends
    /// as [`Self::mla_attention`], and projects the latent output back to
    /// `[T, H * value_mla]`. Backends that store the whole 3-D tensors may
    /// override this with fused kernels.
    #[allow(clippy::too_many_arguments)]
    fn mla_block(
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
        mla_block_generic(
            self,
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
    }

    /// `x + b` with the stored 1-D weight `bias_prefix` (`[cols]`) added to
    /// every row of `x` (`[T, cols]`).
    fn add_bias(&self, x: &TensorHandle, bias_prefix: &str) -> Result<TensorHandle> {
        let _ = (x, bias_prefix);
        Err(crate::EngineError::UnsupportedArchitecture(
            "this backend cannot add a bias".into(),
        ))
    }

    /// SwiGLU with a clamp on the gate (`min(g, limit)`) and the up value
    /// (`clamp(u, -limit, limit)`): `silu(min(g, limit)) * clamp(u, -limit, limit)`.
    fn silu_mul_clamped(
        &self,
        gate: &TensorHandle,
        up: &TensorHandle,
        limit: f32,
    ) -> Result<TensorHandle> {
        let _ = (gate, up, limit);
        Err(crate::EngineError::UnsupportedArchitecture(
            "this backend has no clamped SwiGLU".into(),
        ))
    }

    /// Sparse MoE over experts stored as blobs under `{prefix}.{e}`:
    /// `.gate` and `.up` are `[ffn, in]`, `.down` is `[in, ffn]`, and the
    /// F32 weight `.scales` `[4]` holds the per-matrix scales the three
    /// projections' outputs are multiplied by (1 for plain types). Every
    /// expert runs once for all the rows that routed to it, so its weights
    /// are read once per step. `limit > 0` clamps the SwiGLU.
    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle>;

    /// Evaluate sparse MoE experts together with an optional shared expert so
    /// multi-GPU backends can offload the shared expert onto the peer GPU while
    /// overlapping with local and CPU routed experts.
    #[allow(clippy::too_many_arguments)]
    fn moe_blob_with_shared(
        &self,
        x: &TensorHandle,
        experts_prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        clamp_routed: f32,
        shared_gate: &str,
        shared_up: &str,
        shared_down: &str,
        clamp_shared: f32,
        profile: KernelDispatchProfile,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        let moe = self.moe_blob(
            x,
            experts_prefix,
            topk_ids,
            topk_weights,
            clamp_routed,
            profile,
        )?;
        let gu = self.linears(x, &[shared_gate, shared_up], profile)?;
        let act = self.silu_mul_clamped(&gu[0], &gu[1], clamp_shared)?;
        let sh = self.linear(&act, shared_down, profile)?;
        Ok((moe, Some(sh)))
    }

    /// Paged rows of a cache layer: write `rows` (`[n, head_dim]`) to the
    /// slots (one row per slot). The cache has one "head" of `head_dim`.
    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()>;

    /// Read `slots` of a cache layer -> `[n, head_dim]`.
    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle>;

    /// Top-k ids and softmax weights of each router row; when `normalize` is
    /// set the k weights are renormalized to sum to one.
    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)>;

    /// Sparse MoE MLP. Weights live under `{prefix}.{expert}.{gate,up,down}_proj`.
    /// `topk_ids`/`topk_weights` are `[num_tokens * k]`.
    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle>;

    /// Sparse MoE with routing done by the backend: `router_logits` is
    /// `[num_tokens, num_experts]`. Backends that fuse the top-k with the
    /// expert computation override this to avoid a host round trip; the
    /// default composes `topk_softmax` and `moe`.
    fn moe_routed(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (ids, weights) = self.topk_softmax(router_logits, k, normalize)?;
        self.moe(input, prefix, &ids, &weights, profile)
    }

    /// Fused hyper-connection mixer (decode, one token):
    /// `xn = rmsnorm(res)` per group, `lo = silu((xn W_down) / hc)`,
    /// `inject = (xn W_inject) / hc`, `gate = lo W_up`,
    /// `mixed = mean_groups(xn * sigmoid(gate))`. Weights: `norm` (f32 gamma),
    /// `down_inject` `[n/hc + hc, n]` merged rows, `up` `[n, n/hc]`.
    /// Returns `None` when the backend cannot fuse it (the model then runs
    /// the generic op sequence).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        res: &TensorHandle,
        norm: &str,
        down_inject: &str,
        up: &str,
        groups: usize,
        eps: f32,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let _ = (res, norm, down_inject, up, groups, eps);
        Ok(None)
    }

    /// Fused Hy4-flash identity hyper-connection pre-mixer:
    /// `flat = rmsnorm_plain(x, rms_eps)`, `mixes = linear(flat, fn_prefix)`,
    /// `pre = sigmoid(mixes[:hc] * s_pre + base_pre) + hc_eps`,
    /// `post = magnitude * sigmoid(mixes[hc:] * s_post + base_post) + hc_eps`,
    /// `cur = sum_i x_i * pre_i`.
    /// Returns `None` when the backend cannot fuse it.
    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre(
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
        profile: KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let _ = (
            x, fn_prefix, base_pre, base_post, s_pre, s_post, hc, magnitude, hc_eps, rms_eps,
            profile,
        );
        Ok(None)
    }

    /// Fused Hy4-flash identity hyper-connection pre-mixer + trailing RMSNorm.
    /// Default falls back to `hy4_hc_pre` followed by `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    fn hy4_hc_pre_norm(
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
        profile: KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        if let Some((cur, post)) = self.hy4_hc_pre(
            x, fn_prefix, base_pre, base_post, s_pre, s_post, hc, magnitude, hc_eps, rms_eps,
            profile,
        )? {
            let cur = self.rmsnorm(&cur, norm_weight, rms_eps)?;
            return Ok(Some((cur, post)));
        }
        Ok(None)
    }

    /// Fused Hy4-flash final output hyper-connection + RMSNorm (collapses 10 ops
    /// into 2 kernels when supported; `Ok(None)` falls back to generic ops).
    #[allow(clippy::too_many_arguments)]
    fn hy4_output_hc_norm(
        &self,
        _x: &TensorHandle,
        _fn_prefix: &str,
        _base_pre: &str,
        _norm_weight: &str,
        _s_pre: f32,
        _hc: usize,
        _hc_eps: f32,
        _rms_eps: f32,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Fused Hy4-flash Engram tail application:
    /// `out[t, s*n + c] = x[t, s*n + c] + valid[t] * signal[t, c] * (gate[t, s] + hc_scale[s*n + c])`.
    fn hy4_engram_apply(
        &self,
        _x: &TensorHandle,
        _signal: &TensorHandle,
        _gate: &TensorHandle,
        _hc_scale_prefix: &str,
        _valid: Option<&TensorHandle>,
        _hc: usize,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Single-pass fused Hy4-flash post-`engram_kv`-GEMM kernel (`HY-2`):
    /// fuses `add_bias(kv_b) + split_cols(key|value) + rmsnorm_groups(x, engram_gate) +
    /// norm_streams(key) + ple_gate + rmsnorm(value, pre_gamma) + hy4_engram_apply`.
    #[allow(clippy::too_many_arguments)]
    fn hy4_engram_kv_apply(
        &self,
        _x: &TensorHandle,
        _kv: &TensorHandle,
        _kv_b_prefix: &str,
        _engram_gate_prefix: &str,
        _pre_gamma_prefix: &str,
        _hc_scale_prefix: &str,
        _valid: Option<&TensorHandle>,
        _hc: usize,
        _eps: f32,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Owned-value slice in-place counterpart of [`Self::hy4_engram_kv_apply`]:
    /// updates rows `row_offset..row_offset + kv.shape()[0]` of `x` in-place when
    /// uniquely owned and outside graph capture. Returns `(x_out, true)` if applied
    /// or `(x, false)` when unsupported (preserving ownership for unfused fallback).
    #[allow(clippy::too_many_arguments)]
    fn hy4_engram_kv_apply_slice_inplace(
        &self,
        x: TensorHandle,
        _row_offset: usize,
        _kv: &TensorHandle,
        _kv_b_prefix: &str,
        _engram_gate_prefix: &str,
        _pre_gamma_prefix: &str,
        _hc_scale_prefix: &str,
        _valid: Option<&TensorHandle>,
        _hc: usize,
        _eps: f32,
    ) -> Result<(TensorHandle, bool)> {
        Ok((x, false))
    }

    /// Fused Hy4-flash post-block op:
    /// `out[t, g, :] = x[t, g, :] + rmsnorm(a + b_opt, norm_weight, eps) * post[t, g]`.
    #[allow(clippy::too_many_arguments)]
    fn hy4_add_rmsnorm_hc_post(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: &TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        let sum = match b {
            Some(b) => self.add(a, b)?,
            None => a.clone(),
        };
        let normed = self.rmsnorm(&sum, norm_weight, eps)?;
        self.add_grouped_scale(x, &normed, post, hc)
    }

    /// Owned-value counterpart of [`Self::hy4_add_rmsnorm_hc_post`]: consumes `x`
    /// and may update it in-place when uniquely owned and outside graph capture.
    #[allow(clippy::too_many_arguments)]
    fn hy4_add_rmsnorm_hc_post_inplace(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        self.hy4_add_rmsnorm_hc_post(a, b, norm_weight, eps, &x, post, hc)
    }

    /// Hy4-flash router top-k on the device: sigmoid/softmax probabilities,
    /// additive selection bias (from `bias_prefix`), top-k selection, optional
    /// normalization and scaling. Returns `(ids, weights)` of length `T * k`.
    /// Returns `None` to fall back to host routing.
    #[allow(clippy::too_many_arguments)]
    fn hy4_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let _ = (logits, bias_prefix, k, router_sigmoid, normalize, scale);
        Ok(None)
    }

    /// Hy4-flash latent MoE combined with the data-independent shared expert
    /// (`routed_up(moe_blob(latent)) + shared_down(silu_mul(g_sh, u_sh))`).
    /// Backends override this to overlap GPU0 local experts, GPU1 peer experts,
    /// GPU0 shared expert, and NUMA CPU missed experts concurrently.
    #[allow(clippy::too_many_arguments)]
    fn hy4_moe_ffn(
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
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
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

    /// Fully fused Hy4-flash MoE + shared-expert FFN layer.
    ///
    /// Computes router logits + latent projection, queues async D2H of both
    /// routing indices and latent activations behind a single event, overlaps
    /// the entire shared expert on GPU0 while awaiting that single event, and
    /// immediately dispatches GPU0/GPU1/CPU experts concurrently with zero
    /// second host-GPU sync. Returns `Ok(Some((routed_out, shared_out)))` so
    /// the caller can fuse `routed_out + shared_out` directly into the
    /// trailing `hy4_add_rmsnorm_hc_post`, or `Ok(None)` to fall back.
    #[allow(clippy::too_many_arguments)]
    fn hy4_ffn_fused(
        &self,
        cur: &TensorHandle,
        gate_inp_prefix: &str,
        bias_prefix: &str,
        routed_down_prefix: &str,
        routed_up_prefix: &str,
        shared_gate_prefix: &str,
        shared_up_prefix: &str,
        shared_down_prefix: &str,
        experts_prefix: &str,
        k: usize,
        router_sigmoid: bool,
        normalize: bool,
        scale: f32,
        limit: f32,
        profile: KernelDispatchProfile,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        let _ = (
            cur,
            gate_inp_prefix,
            bias_prefix,
            routed_down_prefix,
            routed_up_prefix,
            shared_gate_prefix,
            shared_up_prefix,
            shared_down_prefix,
            experts_prefix,
            k,
            router_sigmoid,
            normalize,
            scale,
            limit,
            profile,
        );
        Ok(None)
    }

    /// Routed MoE plus the layer's shared expert: `routed + sigmoid(g) *
    /// down(silu(gate(x)) * up(x))` where `g = shared_gate_prefix . x` is the
    /// `[num_tokens, 1]` pre-activation. Backends that fuse the shared
    /// expert into the MoE kernels override this; the default composes.
    #[allow(clippy::too_many_arguments)]
    fn moe_with_shared(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared_prefix: &str,
        shared_gate_prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let mut out = self.moe_routed(input, router_logits, prefix, k, normalize, profile)?;
        let (g, u) = (
            self.linear(input, &format!("{shared_prefix}.gate_proj"), profile)?,
            self.linear(input, &format!("{shared_prefix}.up_proj"), profile)?,
        );
        let act = self.silu_mul(&g, &u)?;
        let down = self.linear(&act, &format!("{shared_prefix}.down_proj"), profile)?;
        let gate = self.linear(input, shared_gate_prefix, profile)?;
        let sg = self.sigmoid(&gate)?;
        let shared = self.mul_rows(&down, &sg)?;
        out = self.add(&out, &shared)?;
        Ok(out)
    }

    /// Argmax of every row (utility shared by samplers and tests).
    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>>;

    /// Sample one token per sequence from `logits` `[num_seqs, vocab]`.
    /// `params[i]` applies to row `i`.
    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>>;

    /// Lossless Leviathan-Chen speculative rejection verification (and bonus
    /// row sampling) over `logits` `[specs.len(), vocab]`.
    ///
    /// For each row `r`:
    /// - `specs[r].draft == None`: samples `y ~ P_r` (`accepted = false`).
    /// - `specs[r].draft == Some((d, Q))`: accepts `d` with probability
    ///   `min(1, P_r(d) / Q(d))`, otherwise draws `y ~ norm(max(0, P_r - Q))`.
    fn verify_speculative_tokens(
        &self,
        logits: &TensorHandle,
        specs: &[SpecVerifyRowSpec],
    ) -> Result<Vec<SpecVerifyRowOut>> {
        let (rows, cols) = logits.try_dims2("verify_speculative_tokens")?;
        if rows != specs.len() {
            return Err(crate::EngineError::InvalidArgument(format!(
                "verify_speculative_tokens: {rows} rows vs {} specs",
                specs.len()
            )));
        }
        let all_logits = self.get_floats(logits)?;
        let mut out = Vec::with_capacity(rows);
        for (r, spec) in specs.iter().enumerate() {
            let row = &all_logits[r * cols..(r + 1) * cols];
            out.push(verify_speculative_row_default(row, spec));
        }
        Ok(out)
    }

    // --------------------------------------------------------- grouped ops
    /// Reinterpret a tensor's elements as `[rows, cols]` (no data movement).
    fn reshape(&self, x: &TensorHandle, rows: usize, cols: usize) -> Result<TensorHandle>;
    /// Split `[T, a + b]` along the last axis into `[T, a]` and `[T, b]`.
    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)>;

    /// `x` `[T, n]` -> `[T, G*n]` with every row repeated per group.
    fn repeat_groups(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle>;

    /// `x` `[T, G*n]` viewed as `[T, G, n]`: normalize each group to unit
    /// L2 length (`x / max(|x|, eps)`), per `(T, G)`.
    fn l2norm_groups(&self, x: &TensorHandle, groups: usize, eps: f32) -> Result<TensorHandle>;

    /// `x` `[T, G*n]` scaled by `s[t, g]` per group -> `[T, G*n]`.
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle>;

    /// PLE gate: for `a`, `b` `[T, G*n]`, `s[t,g] = (a·b)/sqrt(n)`, returns
    /// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` as `[T, G]`.
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, groups: usize) -> Result<TensorHandle>;

    // ------------------------------------------------------- recurrent layers
    /// Grouped RMSNorm: `x` is `[T, G, n]`; normalize over `n` per group and
    /// scale by `gamma[g, :]` (`[G, n]`). Hyper-connection norms use this.
    fn rmsnorm_groups(
        &self,
        x: &TensorHandle,
        gamma_prefix: &str,
        groups: usize,
        eps: f32,
    ) -> Result<TensorHandle>;

    /// Mean over the group axis of `[T, G, n]` -> `[T, n]`.
    fn group_mean(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle>;

    /// `res[t, g, :] += block[t, :] * w[t, g]` for `res` `[T, G, n]`, `block`
    /// `[T, n]`, `w` `[T, G]`. Returns the updated residual.
    fn add_grouped_scale(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        w: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle>;

    /// Make room for the recurrent state of `n_seqs` sequences in `layer`.
    fn allocate_recurrent_state(
        &self,
        layer_prefix: &str,
        conv_channels: usize,
        conv_hist: usize,
        state_heads: usize,
        state_dim: usize,
    ) -> Result<()>;

    /// Drop the recurrent state (DeltaNet state and conv histories) of a request.
    fn reset_recurrent_state(&self, request_id: u64);

    /// Snapshot all recurrent state (DeltaNet state and conv histories) of
    /// `request_id` before a multi-token speculative verify pass, and record
    /// the pass's per-layer recurrent inputs so partial rejections can restore
    /// the snapshot and replay the committed prefix (`n_keep < n_total`).
    fn begin_recurrent_spec_verify(&self, _request_id: u64) -> Result<()> {
        Ok(())
    }

    /// Commit a speculative verify pass of `n_total` tokens for `request_id`
    /// where `n_keep` (`1 <= n_keep <= n_total`) tokens were accepted.
    /// Restores the pre-verify snapshot and replays `0..n_keep` when `n_keep < n_total`.
    fn commit_recurrent_spec_verify(
        &self,
        _request_id: u64,
        _n_keep: usize,
        _n_total: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Depthwise causal convolution with per-sequence history stored in the
    /// backend: `out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k) * dilation]`.
    /// `x` is `[T, C]` in batch order; tokens of a sequence are contiguous.
    fn depthwise_conv1d(
        &self,
        layer_prefix: &str,
        x: &TensorHandle,
        weight_prefix: &str,
        dilation: usize,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle>;

    /// Gated DeltaNet recurrence of one layer over the batch tokens, in
    /// sequence order, updating and reading the per-request state.
    /// `q`, `k` are `[T, H*dk]` (l2-normalized), `v` `[T, H*dv]`,
    /// `g` `[T, H]` (log decay), `beta` `[T, H]`. Returns `[T, H*dv]`.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net(
        &self,
        layer_prefix: &str,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        g: &TensorHandle,
        beta: &TensorHandle,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle>;

    /// Fused Qwen4 GDN pre-step: causal conv1d + SiLU + split(q, k, v) +
    /// per-head L2-norm(q, k) + sigmoid(beta_p) + log-decay(alpha, dt_bias, a_log).
    /// Returns `(q, k, v, g, beta)`. Default composes the primitive ops.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn gdn_prep(
        &self,
        conv_prefix: &str,
        qkv: &TensorHandle,
        conv_w: &str,
        beta_p: &TensorHandle,
        alpha: &TensorHandle,
        dt_bias: &str,
        a_log: &str,
        hk: usize,
        _hv: usize,
        d: usize,
        eps: f32,
        ctx: &ForwardContext,
    ) -> Result<(
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
    )> {
        let conv = self.depthwise_conv1d(conv_prefix, qkv, conv_w, 1, ctx)?;
        let conv = self.silu(&conv)?;
        let (q, rest) = self.split_cols(&conv, hk * d)?;
        let (k, v) = self.split_cols(&rest, hk * d)?;
        let q = self.l2norm_groups(&q, hk, eps)?;
        let k = self.l2norm_groups(&k, hk, eps)?;
        let beta = self.sigmoid(beta_p)?;
        let g = self.gdn_log_decay_weights(alpha, dt_bias, a_log)?;
        Ok((q, k, v, g, beta))
    }

    /// Fused per-head RMSNorm + elementwise sigmoid gate:
    /// `rmsnorm_per_head(x, weight_prefix, eps, head_dim) * sigmoid(gate)`.
    fn rmsnorm_per_head_mul_sigmoid(
        &self,
        x: &TensorHandle,
        gate: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let normed = self.rmsnorm_per_head(x, weight_prefix, eps, head_dim)?;
        self.mul_sigmoid(&normed, gate)
    }

    /// Optional GPU-side Hy4 sparse indexer key pooling over `cache_prefix`
    /// (`pool_slots` length `n_pool * kpool`, `ape_prefix` `[kpool, idx_dim]`).
    /// Returns `Ok(Some(pooled))` `[n_pool, idx_dim]` on GPU when supported.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_pool(
        &self,
        _cache_prefix: &str,
        _pool_slots: &[i32],
        _ape_prefix: &str,
        _n_pool: usize,
        _kpool: usize,
        _idx_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Optional GPU-side Hy4 sparse indexer scoring and exact top-`keep_pools`
    /// selection. Returns `Ok(Some(selected_pools))` where each element is the
    /// list of global pool indices selected for that query token.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_topk(
        &self,
        _iq: &TensorHandle,
        _w: &TensorHandle,
        _pooled: &TensorHandle,
        _tok_seq: &[i32],
        _tok_visible: &[i32],
        _seq_pool_off: &[i32],
        _heads: usize,
        _idx_dim: usize,
        _keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        Ok(None)
    }

    /// Stack multiple 2D tensors `[r_i, cols]` vertically along row dimension
    /// into `[sum(r_i), cols]`. Backends override this with a device-to-device
    /// copy so multi-stream DFly2 avoids `B` host syncs per round.
    fn stack_rows(&self, tensors: &[&TensorHandle]) -> Result<TensorHandle> {
        if tensors.is_empty() {
            return Err(crate::EngineError::InvalidArgument(
                "stack_rows: empty".into(),
            ));
        }
        if tensors.len() == 1 {
            return Ok(tensors[0].clone());
        }
        let (_, cols) = tensors[0].try_dims2("stack_rows")?;
        let total_rows: usize = tensors.iter().map(|t| t.shape()[0]).sum();
        let mut out = Vec::with_capacity(total_rows * cols);
        for t in tensors {
            let (_, c) = t.try_dims2("stack_rows")?;
            if c != cols {
                return Err(crate::EngineError::InvalidArgument(format!(
                    "stack_rows: col mismatch {c} vs {cols}"
                )));
            }
            out.extend_from_slice(&self.get_floats(t)?);
        }
        self.host_tensor(total_rows, cols, out)
    }

    /// Compute `argmax_j (input @ W^T)[i, j]` for each row `i` without
    /// necessarily materializing the full `[M, V]` logit matrix. Used by
    /// DFly2 speculative drafting where only the greedy draft token ID is
    /// needed (verification always uses exact `linear("output")`).
    fn argmax_linear(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<Vec<u32>> {
        let logits = self.linear(input, prefix, profile)?;
        self.argmax(&logits)
    }

    /// Device-only (CUDA-graph-capturable) counterpart to `argmax_linear`:
    /// returns an opaque device key tensor readable via `read_argmax_keys`, or
    /// `Ok(None)` when the backend has no fast screening path and callers
    /// should fall back to `linear` + `argmax`.
    fn argmax_linear_device(
        &self,
        _input: &TensorHandle,
        _prefix: &str,
        _profile: KernelDispatchProfile,
    ) -> Result<Option<TensorHandle>> {
        Ok(None)
    }

    /// Read the token IDs produced by `argmax_linear_device`.
    fn read_argmax_keys(&self, _keys: &TensorHandle) -> Result<Vec<u32>> {
        Err(crate::EngineError::Backend(
            "read_argmax_keys not supported by this backend".into(),
        ))
    }

    /// Sample draft tokens and compact sparse draft distributions `Q` (at most
    /// [`crate::model::MAX_DRAFT_SUPP`] support) from `input @ W^T` using
    /// per-row `params` and `seeds`. Backends with 2-bit screening override
    /// this to sample directly on the screened Q8_0 rescored candidates.
    fn sample_linear_screened(
        &self,
        input: &TensorHandle,
        prefix: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        profile: KernelDispatchProfile,
    ) -> Result<(Vec<u32>, Vec<crate::model::DraftSparseDist>)> {
        let logits = self.linear(input, prefix, profile)?;
        let (rows, cols) = logits.try_dims2("sample_linear_screened")?;
        if rows != params.len() || rows != seeds.len() {
            return Err(crate::EngineError::InvalidArgument(format!(
                "sample_linear_screened: {rows} rows vs {} params / {} seeds",
                params.len(),
                seeds.len()
            )));
        }
        let data = self.get_floats(&logits)?;
        let mut ids = Vec::with_capacity(rows);
        let mut dists = Vec::with_capacity(rows);
        for r in 0..rows {
            let (tok, dist) = sample_sparse_draft_from_row(
                &data[r * cols..(r + 1) * cols],
                &params[r],
                seeds[r],
                crate::model::MAX_DRAFT_SUPP,
            );
            ids.push(tok);
            dists.push(dist);
        }
        Ok((ids, dists))
    }

    /// Fused DFly2 confidence-head + screened stochastic sampling in one stream sync.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_conf_and_sample(
        &self,
        _corrected: &TensorHandle,
        _conf_proj_prefix: &str,
        _conf_bias_prefix: &str,
        _head_prefix: &str,
        _params: &[SamplingParams],
        _seeds: &[u64],
        _profile: KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<crate::model::DraftSparseDist>)>> {
        Ok(None)
    }

    /// Assemble a DFly2 input block `[bsz * width, hidden]` where row `b * width`
    /// comes from `slot0[b]` and rows `b * width + 1 .. (b + 1) * width` come from
    /// `mask_emb[0]`.
    fn dfly_build_block(
        &self,
        slot0: &TensorHandle,
        mask_emb: &TensorHandle,
        width: usize,
    ) -> Result<TensorHandle> {
        let (bsz, hidden) = slot0.try_dims2("dfly slot0")?;
        let s0 = self.get_floats(slot0)?;
        let mk = self.get_floats(mask_emb)?;
        let mut out = vec![0f32; bsz * width * hidden];
        for b in 0..bsz {
            let base = b * width * hidden;
            out[base..base + hidden].copy_from_slice(&s0[b * hidden..(b + 1) * hidden]);
            for r in 1..width {
                let dst = base + r * hidden;
                out[dst..dst + hidden].copy_from_slice(&mk[..hidden]);
            }
        }
        self.host_tensor(bsz * width, hidden, out)
    }

    /// Fused DFly2 confidence-head + screened vocabulary argmax executed with a
    /// single stream synchronization when supported by the backend (`Ok(None)`
    /// falls back to the separate `linear + add_bias + get_floats` / `argmax_linear` path).
    fn dfly_conf_and_argmax(
        &self,
        corrected: &TensorHandle,
        conf_proj_prefix: &str,
        conf_bias_prefix: &str,
        head_prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        let _ = (
            corrected,
            conf_proj_prefix,
            conf_bias_prefix,
            head_prefix,
            profile,
        );
        Ok(None)
    }

    /// Begin a piecewise CUDA Graph scope around the DFly2 5-layer trunk
    /// (`mtp_fusion` through `final_norm`), copying `target_hidden` into a
    /// fixed-address device buffer when graph capture/replay is active.
    fn dfly_graph_begin(
        &self,
        _tag: u32,
        _n_tokens: usize,
        target_hidden: &TensorHandle,
        _enabled: bool,
    ) -> Result<TensorHandle> {
        Ok(target_hidden.clone())
    }

    /// Variant of [`Self::dfly_graph_begin`] that also copies per-layer device
    /// sparse selections into fixed-address graph input slots before capture/replay.
    #[allow(clippy::type_complexity)]
    fn dfly_graph_begin_sparse(
        &self,
        tag: u32,
        n_tokens: usize,
        target_hidden: &TensorHandle,
        _target_selections_device: &[Vec<Option<(SparseSelectionDevice, usize)>>],
        enabled: bool,
    ) -> Result<(
        TensorHandle,
        Option<Vec<Vec<Option<(SparseSelectionDevice, usize)>>>>,
    )> {
        let h = self.dfly_graph_begin(tag, n_tokens, target_hidden, enabled)?;
        Ok((h, None))
    }

    /// End a piecewise DFly2 graph scope (instantiating/launching when `ok`,
    /// or cleanly aborting back to idle on error).
    fn dfly_graph_end(&self, _ok: bool) -> Result<()> {
        Ok(())
    }

    /// Execute steps 0 and 1 of the DFly2 sequential head back-to-back on GPU
    /// (using device-resident or zero-copy mapped Q8_0 `token_embd` lookup from
    /// step-0 argmax keys) with a single stream synchronization.
    /// Returns `(probs0, ids0, probs1, ids1)` when supported, or `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_head_two_steps(
        &self,
        state: &TensorHandle,
        seed_emb: &TensorHandle,
        bsz: usize,
        width: usize,
        eps: f32,
        embd_prefix: &str,
        head_prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>)>> {
        let Some((mut probs, mut ids)) = self.dfly_head_n_steps(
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

    /// Generalized `n_steps` (`2..=5`) GPU-chained greedy DFly2 draft head (`HY-3`):
    /// executes `n_steps` back-to-back on device with device-side Q8_0 embedding lookup
    /// and a single stream synchronization at the end.
    /// Returns `(probs_per_step[step][b], ids_per_step[step][b])` or `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_head_n_steps(
        &self,
        _state: &TensorHandle,
        _seed_emb: &TensorHandle,
        _bsz: usize,
        _width: usize,
        _n_steps: usize,
        _eps: f32,
        _embd_prefix: &str,
        _head_prefix: &str,
        _profile: KernelDispatchProfile,
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<u32>>)>> {
        Ok(None)
    }

    /// Probabilistic counterpart of [`Self::dfly_head_two_steps`]: executes
    /// steps 0 and 1 back-to-back on device using stochastic screened draft
    /// sampling (`d_0 ~ Q_0`, GPU Q8_0 embed lookup for `d_0`, `d_1 ~ Q_1`)
    /// with a single stream synchronization.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_head_two_steps_sampled(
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
        profile: KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<f32>,
            Vec<u32>,
            Vec<crate::model::DraftSparseDist>,
            Vec<f32>,
            Vec<u32>,
            Vec<crate::model::DraftSparseDist>,
        )>,
    > {
        let step_seeds = [seeds_step0.to_vec(), seeds_step1.to_vec()];
        let Some((mut probs, mut ids, mut dists)) = self.dfly_head_n_steps_sampled(
            state,
            seed_emb,
            bsz,
            width,
            2,
            eps,
            embd_prefix,
            head_prefix,
            params,
            &step_seeds,
            profile,
        )?
        else {
            return Ok(None);
        };
        let dists1 = dists.pop().unwrap();
        let dists0 = dists.pop().unwrap();
        let ids1 = ids.pop().unwrap();
        let ids0 = ids.pop().unwrap();
        let probs1 = probs.pop().unwrap();
        let probs0 = probs.pop().unwrap();
        Ok(Some((probs0, ids0, dists0, probs1, ids1, dists1)))
    }

    /// Probabilistic multi-step counterpart of [`Self::dfly_head_n_steps`]:
    /// executes `n_steps` (`2..=5`) stochastic screened draft steps back-to-back
    /// on device (`d_s ~ Q_s` -> GPU Q8_0 embed lookup -> next step) with a
    /// single stream synchronization.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn dfly_head_n_steps_sampled(
        &self,
        _state: &TensorHandle,
        _seed_emb: &TensorHandle,
        _bsz: usize,
        _width: usize,
        _n_steps: usize,
        _eps: f32,
        _embd_prefix: &str,
        _head_prefix: &str,
        _params: &[SamplingParams],
        _step_seeds: &[Vec<u64>],
        _profile: KernelDispatchProfile,
    ) -> Result<
        Option<(
            Vec<Vec<f32>>,
            Vec<Vec<u32>>,
            Vec<Vec<crate::model::DraftSparseDist>>,
        )>,
    > {
        Ok(None)
    }

    /// Read-only MLA attention block for DFly2 drafting: absorbs `q` through
    /// `wk_b_prefix`, attends target layer `target_layer_prefix`'s KV cache
    /// read-only (using `selected[b]` when non-empty, else `0..prefix_lens[b]`
    /// via `block_tables`) PLUS the drafter's own `k_block` rows causally
    /// (`0..=r`), and projects output through `wv_b_prefix`.
    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block(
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
        dfly_mla_block_generic(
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
        )
    }

    /// Read-only MLA attention block for DFly2 drafting with optional
    /// backend-resident sparse selections (`selected_device[b] = Some((handle, row_idx))`).
    /// Falls back to [`Self::dfly_mla_block`] when `selected_device` is empty/unused.
    #[allow(clippy::too_many_arguments)]
    fn dfly_mla_block_device(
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
        let _ = selected_device;
        self.dfly_mla_block(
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
        )
    }

    /// Fused Hy4/DFly2 MLA KV preparation: splits `kv_pe [T, kv_lora + rope]`
    /// into `(c_kv, k_pe)`, RMSNorms `c_kv` with `norm_prefix`, applies
    /// `RopeType::Norm` to `k_pe`, and concatenates `[c_kv_norm | k_pe_rot]`.
    #[allow(clippy::too_many_arguments)]
    fn hy4_kv_norm_rope(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        positions: &[u32],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
        let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
        let k_pe = self.rope(&k_pe, positions, theta, RopeType::Norm, rope_dim, rope_dim)?;
        self.concat_cols(&c_kv, &k_pe)
    }

    /// 3D interleaved M-RoPE variant of [`Self::hy4_kv_norm_rope`].
    #[allow(clippy::too_many_arguments)]
    fn hy4_kv_norm_mrope(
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
        let (c_kv, k_pe) = self.split_cols(kv_pe, kv_lora)?;
        let c_kv = self.rmsnorm(&c_kv, norm_prefix, eps)?;
        let k_pe =
            self.rope_tail_mrope(&k_pe, mrope_pos, sections, 1, rope_dim, rope_dim, theta)?;
        self.concat_cols(&c_kv, &k_pe)
    }

    /// Incremental pooled-key update for a Hy4 sparse indexer layer (`layer_prefix`,
    /// e.g. `"blk.3.attn"`): `vg` is `[T, 2 * idx_dim]` (`[value | gate]`).
    /// Maintains a compact paged FP16 pooled-key cache (`block_size / kpool` entries
    /// per KV block) plus a 16-row per-sequence partial staging ring, computing
    /// `rope_tail(rmsnorm(pool(val, gate + ape), norm_prefix), 4g)` only for newly
    /// completed `kpool`-token groups. Returns `Ok(true)` if handled by the backend.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_update_pools(
        &self,
        _layer_prefix: &str,
        _vg: &TensorHandle,
        _positions: &[u32],
        _ctx: &ForwardContext,
        _ape_prefix: &str,
        _norm_prefix: &str,
        _kpool: usize,
        _idx_dim: usize,
        _rope_dim: usize,
        _rope_theta: f32,
        _eps: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Split `(v, g)` counterpart of [`Self::hy4_indexer_update_pools`] (`HY-1`),
    /// avoiding `concat_cols(v, g)` on all indexed layers when supported.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_update_pools_split(
        &self,
        layer_prefix: &str,
        v: &TensorHandle,
        g: &TensorHandle,
        positions: &[u32],
        ctx: &ForwardContext,
        ape_prefix: &str,
        norm_prefix: &str,
        kpool: usize,
        idx_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<bool> {
        let packed = self.concat_cols(v, g)?;
        self.hy4_indexer_update_pools(
            layer_prefix,
            &packed,
            positions,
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

    /// Score all visible cached pooled keys of `layer_prefix` (paged via
    /// `ctx.block_tables`) against `iq [T, heads * idx_dim]` and `w [T, heads]`,
    /// returning the top `keep_pools` logical pool indices (`0..vis`) per query token.
    /// Returns `Ok(None)` when the backend has no paged pooled indexer cache.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_topk(
        &self,
        _layer_prefix: &str,
        _iq: &TensorHandle,
        _w: &TensorHandle,
        _ctx: &ForwardContext,
        _kpool: usize,
        _heads: usize,
        _idx_dim: usize,
        _keep_pools: usize,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        Ok(None)
    }

    /// GPU-resident paged indexer top-K selection + physical KV cell expansion on device.
    /// Stages `(d_sel, d_nsel, max_sel)` internally for the immediately following
    /// `mla_block`/`mla_attention` call on `layer_prefix` (zero D2H/H2D round-trip during
    /// prefill). When `export_rows` is `Some(rows)`, copies back ONLY those rows' cell lists
    /// for DFly2 reuse. Returns `Ok(None)` when not supported.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device(
        &self,
        _layer_prefix: &str,
        _iq: &TensorHandle,
        _w: &TensorHandle,
        _ctx: &ForwardContext,
        _kpool: usize,
        _heads: usize,
        _idx_dim: usize,
        _keep_pools: usize,
        _max_sel: usize,
        _export_rows: Option<&[u32]>,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        Ok(None)
    }

    /// Zero-sync variant of [`Self::hy4_indexer_paged_select_device`]: keeps
    /// exported `export_rows` cell lists device-resident in an opaque
    /// [`SparseSelectionDevice`] handle (no D2H memcpy, no stream sync, no CPU
    /// MoE flush). Returns `Ok(None)` if unsupported, `Ok(Some(None))` when
    /// handled with no exported handle (e.g. `export_rows` is `None` or empty),
    /// or `Ok(Some(Some(handle)))` with row `i` corresponding to `export_rows[i]`.
    #[allow(clippy::too_many_arguments)]
    fn hy4_indexer_paged_select_device_handle(
        &self,
        _layer_prefix: &str,
        _iq: &TensorHandle,
        _w: &TensorHandle,
        _ctx: &ForwardContext,
        _kpool: usize,
        _heads: usize,
        _idx_dim: usize,
        _keep_pools: usize,
        _max_sel: usize,
        _export_rows: Option<&[u32]>,
    ) -> Result<Option<Option<SparseSelectionDevice>>> {
        Ok(None)
    }

    // --------------------------------------------------------------- KV cache
    /// Set the numeric storage format for subsequently allocated KV cache layers.
    fn set_kv_cache_dtype(&self, _dtype: KvDtype) -> Result<()> {
        Ok(())
    }

    /// Create (or resize) the paged KV cache of one layer.
    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()>;

    /// Create (or resize) a sliding-window KV cache of `window` tokens for one
    /// layer (`ring_cap >= window` rows per active sequence). Backends without
    /// ring-buffer support fall back to standard paged allocation.
    #[allow(clippy::too_many_arguments)]
    fn allocate_kv_cache_window(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        _window: usize,
        _ring_cap: usize,
    ) -> Result<()> {
        self.allocate_kv_cache(layer_prefix, num_blocks, block_size, num_kv_heads, head_dim)
    }

    /// Pre-allocate a Hy4 sparse indexer cache for `layer_prefix` (`blk.L.attn.indexer`).
    /// Backends supporting incremental FP16 pooled indexers allocate only the compact
    /// pooled storage (`num_blocks * (block_size / kpool) * idx_dim * 2` bytes);
    /// fallback backends allocate the raw `[val|gate]` shadow cache.
    fn allocate_hy4_indexer_pool(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        _kpool: usize,
        idx_dim: usize,
    ) -> Result<()> {
        self.allocate_kv_cache(layer_prefix, num_blocks, block_size, 1, 2 * idx_dim)
    }

    /// Pre-allocate a DeepSeek-V4.1 compressed KV + indexer key cache (`blk.L.comp`)
    /// with `comp_block_size` rows per KV block and split `(d_h, d_idx)`.
    fn allocate_dsv41_comp_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        comp_block_size: usize,
        d_h: usize,
        d_idx: usize,
    ) -> Result<()> {
        self.allocate_kv_cache(layer_prefix, num_blocks, comp_block_size, 1, d_h + d_idx)
    }

    /// Pre-allocate a DeepSeek-V4.1 `ratio == 2` pending even-token cache (`blk.L.comp_pending`).
    /// Backends with per-sequence staging rings allocate O(active_seqs) memory instead of
    /// `num_blocks * block_size`.
    fn allocate_dsv41_pending_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        d_h: usize,
    ) -> Result<()> {
        self.allocate_kv_cache(layer_prefix, num_blocks, block_size, 1, 2 * d_h)
    }

    /// Pre-allocate a per-sequence DSpark sliding-window KV ring (`dspark.blk.{s}.attn`)
    /// storing target-injected RoPE'd keys (`head_dim` floats per row) tagged with
    /// their exact sequence position so rejected verify rows never corrupt `[P-W..P)`.
    fn allocate_dspark_kv_cache(
        &self,
        _stage_prefix: &str,
        _max_seqs: usize,
        _window: usize,
        _head_dim: usize,
    ) -> Result<()> {
        Err(crate::EngineError::Backend(
            "allocate_dspark_kv_cache not implemented for this backend".into(),
        ))
    }

    /// Write target-injected DSpark KV rows (`[N, head_dim]`) into each sequence's
    /// sliding-window ring at `positions[i]`.
    fn dspark_write_kv(
        &self,
        _stage_prefix: &str,
        _kv: &TensorHandle,
        _seq_ids: &[u64],
        _positions: &[u32],
    ) -> Result<()> {
        Err(crate::EngineError::Backend(
            "dspark_write_kv not implemented for this backend".into(),
        ))
    }

    /// DSpark non-causal block single-KV MQA (`K = V`, `scale = 1/sqrt(head_dim)`,
    /// per-head attention sinks): each query `(b, r in 0..W, h)` attends to all
    /// valid ring rows `p in max(0, anchor_pos[b] - window)..anchor_pos[b]` AND
    /// all `W` block rows `k_block[b*W .. (b+1)*W]` bidirectionally.
    #[allow(clippy::too_many_arguments)]
    fn dspark_block_attention(
        &self,
        _stage_prefix: &str,
        _q: &TensorHandle,
        _k_block: &TensorHandle,
        _sinks_weight: &str,
        _seq_ids: &[u64],
        _anchor_positions: &[u32],
        _block_width: usize,
        _num_heads: usize,
        _head_dim: usize,
    ) -> Result<TensorHandle> {
        Err(crate::EngineError::Backend(
            "dspark_block_attention not implemented for this backend".into(),
        ))
    }

    /// True when this backend has at least one sliding-window ring KV layer active.
    fn has_swa_ring(&self) -> bool {
        false
    }

    /// Save a compact tail-window snapshot of all SWA ring layers for `request_id`
    /// keyed by `(prefix_key, prefix_tokens)` so future prefix-cache hits on the
    /// exact same prefix can restore SWA state in O(window) D2D time.
    fn save_swa_snapshot(
        &self,
        _request_id: u64,
        _prefix_key: u128,
        _prefix_tokens: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Restore a previously saved SWA tail-window snapshot into `request_id`'s
    /// ring slot. Returns `Ok(true)` if restored, `Ok(false)` if unavailable.
    fn restore_swa_snapshot(
        &self,
        _request_id: u64,
        _prefix_key: u128,
        _prefix_tokens: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Number of blocks allocated for `layer_prefix`.
    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize>;

    /// Copy-on-write: for every layer, copy `src_blocks[i]` to `dst_blocks[i]`.
    /// Backends with asynchronous streams must queue this on the forward
    /// stream *before* the next forward that touches `dst_blocks`.
    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()>;

    // ------------------------------------------------------------ introspection
    /// Copy a tensor to host as `Vec<f32>` (row-major). Used by the numerical
    /// verification harness; never on the hot path.
    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>>;

    /// Named counters for the periodic engine log (expert tier hits, ...).
    fn stats(&self) -> Vec<(String, u64)> {
        Vec::new()
    }

    /// Page-lock a host range so kernels can read it directly (experts that
    /// stay in RAM). Backends without zero-copy access ignore it.
    fn register_host_memory(&self, _ptr: *const u8, _len: usize) -> Result<()> {
        Ok(())
    }

    /// Progressively page-lock a host range in 64 MiB chunks on a background
    /// thread so server startup does not block (`--bg-pin-experts`).
    fn register_host_memory_async(&self, ptr: *const u8, len: usize) -> Result<()> {
        self.register_host_memory(ptr, len)
    }

    /// True when the backend can capture a trunk CUDA graph for a forward pass
    /// with `n_tokens` tokens across `batch_size` concurrent sequences.
    fn can_capture_trunk_graph(&self, _n_tokens: usize, _batch_size: usize) -> bool {
        false
    }

    /// Block until all queued work finished.
    fn synchronize(&self) {}

    /// A forward of `input_ids` for `request_id` starts. Backends that replay
    /// a recorded decode step use this to pick the record; the default does
    /// nothing. `end_step` follows after the forward's last op.
    fn begin_step(&self, _request_id: u64, _input_ids: &[u32]) {}

    /// Variant of [`Self::begin_step`] with an explicit graph `tag` so
    /// different fixed shapes for the same request (e.g., `m = 1` decode vs
    /// `m = 4` speculative verify vs MTP draft) keep separate captured graphs.
    fn begin_step_tagged(&self, request_id: u64, _tag: u32, input_ids: &[u32]) {
        self.begin_step(request_id, input_ids);
    }

    /// The forward's logits are about to be read: finish or replay the
    /// recorded step.
    fn end_step(&self) -> Result<()> {
        Ok(())
    }
}

/// The generic MLA block (per-head gathers and projections around [`ComputeBackend::mla_attention`]);
/// the trait's default and the fallback of backends without the fused kernels.
#[allow(clippy::too_many_arguments)]
pub fn mla_block_generic<B: ComputeBackend + ?Sized>(
    be: &B,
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
    let t = q.shape()[0];
    let heads = q.shape()[1] / key_mla;
    let _ = value_mla;
    // per head [nope | rope] -> [T*H, key_mla]; the roped part stays as is
    let flat = be.reshape(q, t * heads, key_mla)?;
    let (q_nope, q_pe) = be.split_cols(&flat, nope)?;
    let mut q_parts = Vec::with_capacity(heads);
    for h in 0..heads {
        let rows: Vec<u32> = (0..t).map(|i| (i * heads + h) as u32).collect();
        let qn = be.gather_rows(&q_nope, &rows)?;
        let qabs = be.linear(&qn, &format!("{wk_b_prefix}.h{h}"), ctx.profile)?; // [T, kv_lora]
        let qpe = be.gather_rows(&q_pe, &rows)?;
        q_parts.push(be.concat_cols(&qabs, &qpe)?);
    }
    let q = concat_parts(be, &q_parts)?;
    let attn = be.mla_attention(
        &q,
        k,
        layer_prefix,
        ctx,
        kv_lora,
        scale_dim,
        sinks_prefix,
        window,
        selected,
    )?;
    // per head back to the value space: w_v_b_h . attn_h
    let attn = be.reshape(&attn, t * heads, kv_lora)?;
    let mut v_parts = Vec::with_capacity(heads);
    for h in 0..heads {
        let rows: Vec<u32> = (0..t).map(|i| (i * heads + h) as u32).collect();
        let a = be.gather_rows(&attn, &rows)?;
        v_parts.push(be.linear(&a, &format!("{wv_b_prefix}.h{h}"), ctx.profile)?);
    }
    concat_parts(be, &v_parts)
}

/// Generic reference implementation of [`ComputeBackend::dfly_mla_block`]
/// (reads target KV cache via `kv_read_rows` without writing to it, attends
/// prefix + causal block rows in FP32, and applies per-head projections).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn dfly_mla_block_generic<B: ComputeBackend + ?Sized>(
    be: &B,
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
    _value_mla: usize,
    scale_dim: usize,
) -> Result<TensorHandle> {
    let t = bsz * width;
    let heads = q.shape()[1] / key_mla;
    let rope = key_mla - nope;
    let row_len = kv_lora + rope;
    let profile = KernelDispatchProfile::LowLatencySingle;
    // Absorb q_nope per head -> [t, heads * row_len]
    let flat = be.reshape(q, t * heads, key_mla)?;
    let (q_nope, q_pe) = be.split_cols(&flat, nope)?;
    let mut q_parts = Vec::with_capacity(heads);
    for h in 0..heads {
        let rows: Vec<u32> = (0..t).map(|i| (i * heads + h) as u32).collect();
        let qn = be.gather_rows(&q_nope, &rows)?;
        let qabs = be.linear(&qn, &format!("{wk_b_prefix}.h{h}"), profile)?;
        let qpe = be.gather_rows(&q_pe, &rows)?;
        q_parts.push(be.concat_cols(&qabs, &qpe)?);
    }
    let q_abs = concat_parts(be, &q_parts)?;
    let q_f = be.get_floats(&q_abs)?;
    let kb_f = be.get_floats(k_block)?;
    let sinks_f = be.get_floats(&be.embedding(&[0], sinks_prefix)?)?;
    let scale = 1.0f32 / (scale_dim as f32).sqrt();
    let mut out_lat = vec![0f32; t * heads * kv_lora];
    for b in 0..bsz {
        let slots: Vec<i32> = match selected.and_then(|s| s.get(b)).filter(|v| !v.is_empty()) {
            Some(sel) => sel.clone(),
            None => {
                let plen = prefix_lens[b].max(0) as usize;
                let table = &block_tables[b * max_blocks_per_seq..];
                (0..plen)
                    .map(|pos| {
                        table[pos / block_size] * block_size as i32 + (pos % block_size) as i32
                    })
                    .collect()
            }
        };
        let pref_f = if slots.is_empty() {
            Vec::new()
        } else {
            be.get_floats(&be.kv_read_rows(target_layer_prefix, &slots)?)?
        };
        let n_pref = slots.len();
        for r in 0..width {
            let ti = b * width + r;
            let n_own = r + 1;
            let n_tot = n_pref + n_own;
            for h in 0..heads {
                let qr = &q_f[(ti * heads + h) * row_len..(ti * heads + h + 1) * row_len];
                let mut scores = Vec::with_capacity(n_tot);
                let mut max_s = sinks_f[h];
                for i in 0..n_tot {
                    let kr = if i < n_pref {
                        &pref_f[i * row_len..(i + 1) * row_len]
                    } else {
                        let bi = b * width + (i - n_pref);
                        &kb_f[bi * row_len..(bi + 1) * row_len]
                    };
                    let mut dot = 0f32;
                    for d in 0..row_len {
                        dot += qr[d] * kr[d];
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = (sinks_f[h] - max_s).exp();
                let mut acc = vec![0f32; kv_lora];
                for (i, &sc) in scores.iter().enumerate() {
                    let p = (sc - max_s).exp();
                    denom += p;
                    let kr = if i < n_pref {
                        &pref_f[i * row_len..i * row_len + kv_lora]
                    } else {
                        let bi = b * width + (i - n_pref);
                        &kb_f[bi * row_len..bi * row_len + kv_lora]
                    };
                    for d in 0..kv_lora {
                        acc[d] += p * kr[d];
                    }
                }
                let inv = 1.0 / denom;
                let dst = &mut out_lat[(ti * heads + h) * kv_lora..(ti * heads + h + 1) * kv_lora];
                for d in 0..kv_lora {
                    dst[d] = acc[d] * inv;
                }
            }
        }
    }
    let attn = be.host_tensor(t * heads, kv_lora, out_lat)?;
    let mut v_parts = Vec::with_capacity(heads);
    for h in 0..heads {
        let rows: Vec<u32> = (0..t).map(|i| (i * heads + h) as u32).collect();
        let a = be.gather_rows(&attn, &rows)?;
        v_parts.push(be.linear(&a, &format!("{wv_b_prefix}.h{h}"), profile)?);
    }
    concat_parts(be, &v_parts)
}

/// `[T, a]`, `[T, b]`, ... side by side.
fn concat_parts<B: ComputeBackend + ?Sized>(
    be: &B,
    parts: &[TensorHandle],
) -> Result<TensorHandle> {
    let mut it = parts.iter();
    let mut acc = it
        .next()
        .cloned()
        .ok_or_else(|| crate::EngineError::TensorShape("concat: no parts".into()))?;
    for p in it {
        acc = be.concat_cols(&acc, p)?;
    }
    Ok(acc)
}

#[inline]
fn xorshift64_star(state: &mut u64) -> u64 {
    let mut x = (*state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    (xorshift64_star(state) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

#[inline]
fn argmax_row_default(row: &[f32]) -> u32 {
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

/// Build the normalized target distribution `P` matching `top_k -> temp -> top_p`
/// with `(logit DESC, id ASC)` tie-breaks, returning `(id, prob)` pairs.
fn target_probs_default(row: &[f32], params: &SamplingParams) -> Vec<(u32, f64)> {
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut cands: Vec<(usize, f32)> = row
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    if params.top_k > 0 && params.top_k < cands.len() {
        cands.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        cands.truncate(params.top_k);
    }
    if params.top_p < 1.0 {
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max = cands[0].1;
        let weights: Vec<f64> = cands
            .iter()
            .map(|&(_, v)| {
                let dz = (max - v) * inv_t;
                if dz < 80.0 {
                    (-dz).exp() as f64
                } else {
                    0.0
                }
            })
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return vec![(cands[0].0 as u32, 1.0)];
        }
        let mut cum = 0.0f64;
        let mut keep = cands.len();
        for (i, &w) in weights.iter().enumerate() {
            cum += w;
            if cum / total > params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        let inv = 1.0 / cum;
        return cands[..keep]
            .iter()
            .zip(&weights[..keep])
            .map(|(&(idx, _), &w)| (idx as u32, w * inv))
            .collect();
    }
    let max = cands
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = cands
        .iter()
        .map(|&(_, v)| {
            let dz = (max - v) * inv_t;
            if dz < 80.0 {
                (-dz).exp() as f64
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return vec![(cands[0].0 as u32, 1.0)];
    }
    let inv = 1.0 / sum;
    cands
        .iter()
        .zip(&weights)
        .map(|(&(idx, _), &w)| (idx as u32, w * inv))
        .collect()
}

fn sample_sparse_draft_from_row(
    row: &[f32],
    params: &SamplingParams,
    seed: u64,
    max_supp: usize,
) -> (u32, crate::model::DraftSparseDist) {
    if row.is_empty() {
        return (0, crate::model::DraftSparseDist::deterministic(0));
    }
    if params.is_greedy() || params.top_k == 1 {
        let best = argmax_row_default(row);
        return (best, crate::model::DraftSparseDist::deterministic(best));
    }
    let mut probs = target_probs_default(row, params);
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    probs.truncate(max_supp.max(1));
    let sum: f64 = probs.iter().map(|&(_, p)| p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        let best = argmax_row_default(row);
        return (best, crate::model::DraftSparseDist::deterministic(best));
    }
    let mut pairs: Vec<(u32, f32)> = probs
        .into_iter()
        .map(|(id, p)| (id, (p / sum) as f32))
        .filter(|&(_, p)| p > 0.0)
        .collect();
    if pairs.is_empty() {
        let best = argmax_row_default(row);
        return (best, crate::model::DraftSparseDist::deterministic(best));
    }
    let p_sum: f64 = pairs.iter().map(|&(_, p)| p as f64).sum();
    let mut rng = seed.max(1);
    let r = rng_f64(&mut rng) * p_sum;
    let mut acc = 0.0f64;
    let mut chosen = pairs.last().unwrap().0;
    for &(id, p) in &pairs {
        acc += p as f64;
        if acc >= r {
            chosen = id;
            break;
        }
    }
    // Renormalize in f32 if rounding drifted slightly, then sort ascending by id.
    if (p_sum - 1.0).abs() > 1e-6 {
        for (_, p) in &mut pairs {
            *p = ((*p as f64) / p_sum) as f32;
        }
    }
    pairs.sort_by_key(|&(id, _)| id);
    let mut ids = Vec::with_capacity(pairs.len());
    let mut out_probs = Vec::with_capacity(pairs.len());
    let mut drafted_prob = 0.0f32;
    for (id, p) in pairs {
        if id == chosen {
            drafted_prob = p;
        }
        ids.push(id);
        out_probs.push(p);
    }
    (
        chosen,
        crate::model::DraftSparseDist {
            ids,
            probs: out_probs,
            drafted_prob,
        },
    )
}

fn verify_speculative_row_default(row: &[f32], spec: &SpecVerifyRowSpec) -> SpecVerifyRowOut {
    let mut rng = spec.params.seed.unwrap_or(1).max(1);
    if row.is_empty() {
        return SpecVerifyRowOut {
            accepted: false,
            token: 0,
        };
    }
    if spec.params.is_greedy() || spec.params.top_k == 1 {
        let y = argmax_row_default(row);
        let accepted = spec.draft.as_ref().is_some_and(|(d, _)| *d == y);
        return SpecVerifyRowOut { accepted, token: y };
    }
    let p_dist = target_probs_default(row, &spec.params);
    let Some((draft_tok, q_dist)) = &spec.draft else {
        let r = rng_f64(&mut rng);
        let mut acc = 0.0f64;
        for &(id, p) in &p_dist {
            acc += p;
            if acc >= r {
                return SpecVerifyRowOut {
                    accepted: false,
                    token: id,
                };
            }
        }
        return SpecVerifyRowOut {
            accepted: false,
            token: p_dist.last().map(|&(id, _)| id).unwrap_or(0),
        };
    };
    let u_acc = rng_f64(&mut rng);
    let u_res = rng_f64(&mut rng);
    let p_d = p_dist
        .iter()
        .find(|&&(id, _)| id == *draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_d = q_dist.prob_of(*draft_tok) as f64;
    if q_d > 0.0 && (p_d >= q_d || u_acc * q_d < p_d) {
        return SpecVerifyRowOut {
            accepted: true,
            token: *draft_tok,
        };
    }
    let mut r_sum = 0.0f64;
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(p_dist.len());
    for &(id, p) in &p_dist {
        let q = q_dist.prob_of(id) as f64;
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            r_sum += diff;
            res.push((id, diff));
        }
    }
    if r_sum <= 0.0 || res.is_empty() {
        return SpecVerifyRowOut {
            accepted: false,
            token: p_dist.first().map(|&(id, _)| id).unwrap_or(*draft_tok),
        };
    }
    let target = u_res * r_sum;
    let mut acc = 0.0f64;
    for &(id, w) in &res {
        acc += w;
        if acc >= target {
            return SpecVerifyRowOut {
                accepted: false,
                token: id,
            };
        }
    }
    SpecVerifyRowOut {
        accepted: false,
        token: res.last().unwrap().0,
    }
}
