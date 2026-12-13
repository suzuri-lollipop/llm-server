//! Weight storage of the CPU backend.

use bytes::Bytes;
use engine_core::{QuantType, WeightData};

/// How a quantized weight is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightStorage {
    /// Keep packed when a fast kernel exists for the type, otherwise
    /// dequantize once at load time.
    Auto,
    /// Always dequantize to FP32 at load time (reference path, most memory).
    AlwaysF32,
    /// Always keep packed (least memory; GEMV dequantizes blocks on the fly).
    AlwaysPacked,
}

pub enum Weight {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Packed {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: Bytes,
    },
}

impl Weight {
    pub fn from_weight_data(w: &WeightData, storage: WeightStorage) -> engine_core::Result<Weight> {
        // 1-D tensors (norm scales) are treated as one row.
        let (rows, cols) = if w.shape.len() == 2 {
            (w.shape[0], w.shape[1])
        } else {
            (1, w.shape[0])
        };
        let fast_kernel = matches!(w.dtype, QuantType::F32 | QuantType::Fp16 | QuantType::Bf16);
        let keep_packed = match storage {
            WeightStorage::AlwaysF32 => false,
            WeightStorage::AlwaysPacked => w.dtype.is_quantized(),
            WeightStorage::Auto => w.dtype.is_quantized() && !fast_kernel,
        };
        if keep_packed {
            Ok(Weight::Packed {
                dtype: w.dtype,
                rows,
                cols,
                data: w.data.clone(),
            })
        } else {
            let data = gguf::dequant::dequantize_weight(w)?;
            Ok(Weight::F32 { rows, cols, data })
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Weight::F32 { rows, .. } | Weight::Packed { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Weight::F32 { cols, .. } | Weight::Packed { cols, .. } => *cols,
        }
    }

    pub fn dtype(&self) -> QuantType {
        match self {
            Weight::F32 { .. } => QuantType::F32,
            Weight::Packed { dtype, .. } => *dtype,
        }
    }

    /// Bytes of storage.
    pub fn nbytes(&self) -> usize {
        match self {
            Weight::F32 { data, .. } => data.len() * 4,
            Weight::Packed { data, .. } => data.len(),
        }
    }

    /// Borrow the row `r` as `f32` (dequantizing into `scratch` when packed).
    pub fn row_f32<'a>(&'a self, r: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        match self {
            Weight::F32 { cols, data, .. } => &data[r * cols..(r + 1) * cols],
            Weight::Packed {
                dtype, cols, data, ..
            } => {
                let bs = dtype.block_size();
                let bpb = dtype.bytes_per_block().unwrap_or(0);
                let nb = cols / bs;
                let src = &data[r * nb * bpb..(r + 1) * nb * bpb];
                // reference dequantization cannot fail on a validated weight
                let _ = gguf::dequant::dequantize_into(*dtype, src, &mut scratch[..*cols]);
                &scratch[..*cols]
            }
        }
    }

    /// Dequantize row `r` into `out` (no-op for f32 weights, which returns `false`).
    pub fn dequant_row_into(&self, r: usize, out: &mut [f32]) -> bool {
        match self {
            Weight::F32 { .. } => false,
            Weight::Packed {
                dtype, cols, data, ..
            } => {
                let bs = dtype.block_size();
                let bpb = dtype.bytes_per_block().unwrap_or(0);
                let nb = cols / bs;
                let src = &data[r * nb * bpb..(r + 1) * nb * bpb];
                gguf::dequant::dequantize_into(*dtype, src, out).unwrap_or_else(|e| panic!("{e}"));
                true
            }
        }
    }
}
