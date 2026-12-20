use std::any::Any;
use std::fmt;
use std::sync::Arc;

pub type TensorId = u64;

/// Opaque, reference-counted handle to a tensor that lives in a backend.
///
/// The handle itself carries only identity and logical shape; the payload is
/// private to the backend that created it (e.g. `Arc<Vec<f32>>` for the CPU
/// backend, a device buffer for CUDA). Models therefore never touch memory
/// layout: they only pass handles back to the [`crate::ComputeBackend`].
pub struct TensorHandle {
    id: TensorId,
    shape: Vec<usize>,
    payload: Arc<dyn Any + Send + Sync>,
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl TensorHandle {
    /// Create a handle around a backend-private payload.
    pub fn new(shape: Vec<usize>, payload: Arc<dyn Any + Send + Sync>) -> Self {
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self { id, shape, payload }
    }

    /// Create a 2-D handle `[rows, cols]`.
    pub fn matrix(rows: usize, cols: usize, payload: Arc<dyn Any + Send + Sync>) -> Self {
        Self::new(vec![rows, cols], payload)
    }

    pub fn id(&self) -> TensorId {
        self.id
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `(rows, cols)` for a 2-D tensor, panicking otherwise.
    pub fn dims2(&self) -> (usize, usize) {
        assert_eq!(
            self.shape.len(),
            2,
            "expected a 2-D tensor, got {:?}",
            self.shape
        );
        (self.shape[0], self.shape[1])
    }

    /// `(rows, cols)` for a 2-D tensor, or an error describing the mismatch.
    pub fn try_dims2(&self, what: &str) -> crate::Result<(usize, usize)> {
        if self.shape.len() != 2 {
            return Err(crate::EngineError::TensorShape(format!(
                "{what}: expected 2-D tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok((self.shape[0], self.shape[1]))
    }

    /// Clone of the reference-counted payload (lets backends re-shape a
    /// tensor without copying data).
    pub fn payload_arc(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.payload)
    }

    /// True when this handle is the sole owner of its backend payload (`strong == 1, weak == 0`).
    #[inline]
    pub fn is_unique_payload(&self) -> bool {
        Arc::strong_count(&self.payload) == 1 && Arc::weak_count(&self.payload) == 0
    }

    /// Borrow the backend-private payload if it has type `T`.
    pub fn payload<T: 'static>(&self) -> Option<&T> {
        self.payload.downcast_ref::<T>()
    }

    /// Borrow the payload or fail with "foreign tensor" (a handle produced by a
    /// different backend was passed in).
    pub fn expect_payload<T: 'static>(&self, backend: &str) -> crate::Result<&T> {
        self.payload::<T>().ok_or_else(|| {
            crate::EngineError::Backend(format!(
                "{backend}: received a tensor created by a different backend (id={}, shape={:?})",
                self.id, self.shape
            ))
        })
    }
}

impl Clone for TensorHandle {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            shape: self.shape.clone(),
            payload: Arc::clone(&self.payload),
        }
    }
}

impl fmt::Debug for TensorHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorHandle")
            .field("id", &self.id)
            .field("shape", &self.shape)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_downcast() {
        let t = TensorHandle::matrix(2, 3, Arc::new(vec![1.0f32; 6]));
        assert_eq!(t.dims2(), (2, 3));
        assert_eq!(t.len(), 6);
        assert!(t.payload::<Vec<f32>>().is_some());
        assert!(t.payload::<Vec<u8>>().is_none());
        let err = t.expect_payload::<Vec<u8>>("cpu").unwrap_err();
        assert!(matches!(err, crate::EngineError::Backend(_)));
    }
}
