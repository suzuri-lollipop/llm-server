use bytes::Bytes;

use crate::config::QuantType;
use crate::{EngineError, Result};

/// A weight tensor as delivered by a loader to a backend.
///
/// `shape` is in logical (row-major, `[out_features, in_features]`) order.
/// `data` is the raw storage in the layout implied by `dtype` (e.g. blocks of
/// 32 weights for Q4_0). The data is reference counted so that loaders can
/// hand out zero-copy slices of a memory-mapped file.
#[derive(Clone, Debug)]
pub struct WeightData {
    pub shape: Vec<usize>,
    pub dtype: QuantType,
    pub data: Bytes,
}

impl WeightData {
    pub fn new(shape: Vec<usize>, dtype: QuantType, data: Bytes) -> Result<Self> {
        let w = Self { shape, dtype, data };
        let expected = w.expected_bytes()?;
        if w.data.len() != expected {
            return Err(EngineError::Format(format!(
                "weight has {} bytes of data but its shape {:?} and type {} need {}",
                w.data.len(),
                w.shape,
                w.dtype,
                expected
            )));
        }
        Ok(w)
    }

    /// `(out_features, in_features)` for a 2-D weight.
    pub fn dims2(&self) -> Result<(usize, usize)> {
        if self.shape.len() != 2 {
            return Err(EngineError::Format(format!(
                "expected a 2-D weight, got shape {:?}",
                self.shape
            )));
        }
        Ok((self.shape[0], self.shape[1]))
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Storage size implied by shape and dtype.
    pub fn expected_bytes(&self) -> Result<usize> {
        let n = self.len();
        let bs = self.dtype.block_size();
        if bs > 1 && self.shape.len() >= 2 {
            let cols = self.shape.last().copied().unwrap_or(0);
            let rows = self.shape[self.shape.len() - 2];
            if matches!(self.dtype, QuantType::StqPair1(_)) {
                if !cols.is_multiple_of(16) || !rows.is_multiple_of(16) {
                    return Err(EngineError::Format(format!(
                        "tensor with shape {:?} is not aligned to 16x16 STQ tiles of {}",
                        self.shape, self.dtype
                    )));
                }
            } else if !cols.is_multiple_of(bs) {
                return Err(EngineError::Format(format!(
                    "tensor with shape {:?} has trailing dim {cols} not divisible by block size {bs} of {}",
                    self.shape, self.dtype
                )));
            }
        }
        if !n.is_multiple_of(bs) {
            return Err(EngineError::Format(format!(
                "tensor with {n} elements is not divisible by block size {bs} of {}",
                self.dtype
            )));
        }
        let bpb = self.dtype.bytes_per_block().ok_or_else(|| {
            EngineError::Format(format!("{} has no known block layout yet", self.dtype))
        })?;
        (n / bs).checked_mul(bpb).ok_or_else(|| {
            EngineError::Format(format!(
                "tensor byte size overflows usize for shape {:?}",
                self.shape
            ))
        })
    }

    /// Zero-copy view of the rows `[start, end)` (only valid when the row
    /// length is a multiple of the block size).
    pub fn rows(&self, start: usize, end: usize) -> Result<WeightData> {
        let (rows, cols) = self.dims2()?;
        if end > rows || start > end {
            return Err(EngineError::Format(format!(
                "row range {start}..{end} out of bounds for {rows}x{cols} tensor"
            )));
        }
        let bs = self.dtype.block_size();
        if cols % bs != 0 {
            return Err(EngineError::Format(format!(
                "cannot slice rows of a tensor whose row length {cols} is not a multiple of {bs}"
            )));
        }
        let bpb = self.dtype.bytes_per_block().ok_or_else(|| {
            EngineError::Format(format!("{} has no known block layout yet", self.dtype))
        })?;
        let row_bytes = cols / bs * bpb;
        Ok(WeightData {
            shape: vec![end - start, cols],
            dtype: self.dtype,
            data: self.data.slice(start * row_bytes..end * row_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_slicing_is_zero_copy() {
        let data = Bytes::from(vec![0u8; 4 * 18]); // 4 rows x 32 x Q4_0
        let w = WeightData::new(vec![4, 32], QuantType::Q4_0, data.clone()).unwrap();
        assert_eq!(w.expected_bytes().unwrap(), 72);
        let s = w.rows(1, 3).unwrap();
        assert_eq!(s.shape, vec![2, 32]);
        // zero-copy: the slice points 18 bytes (one row) into the same buffer
        assert_eq!(s.data.as_ptr() as usize - w.data.as_ptr() as usize, 18);
        assert!(w.rows(0, 5).is_err());
        assert!(w.rows(2, 2).unwrap().is_empty());
    }
}
