use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("unsupported architecture: {0}")]
    UnsupportedArchitecture(String),

    #[error("model format error: {0}")]
    Format(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("backend error ({backend}): {msg}")]
    BackendOp { backend: String, msg: String },

    #[error("{0}")]
    Backend(String),

    #[error("missing weight: {0}")]
    MissingWeight(String),

    #[error("weight {prefix} has wrong shape: expected {expected:?}, got {got:?}")]
    WeightShape {
        prefix: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error("tensor shape error: {0}")]
    TensorShape(String),

    #[error("kv cache is full (need {needed} blocks, {available} available)")]
    KvCacheFull { needed: usize, available: usize },

    #[error("context length exceeded: {len} > {max}")]
    ContextLengthExceeded { len: usize, max: usize },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("numerical verification failed: {0}")]
    Verification(String),
}

impl EngineError {
    pub fn backend(backend: impl Into<String>, msg: impl std::fmt::Display) -> Self {
        EngineError::BackendOp {
            backend: backend.into(),
            msg: msg.to_string(),
        }
    }

    pub fn shape(msg: impl std::fmt::Display) -> Self {
        EngineError::TensorShape(msg.to_string())
    }
}
