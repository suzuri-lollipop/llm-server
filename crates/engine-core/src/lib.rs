//! Shared Core/Base layer of the inference engine.
//!
//! This crate is intentionally free of any model format, device or kernel
//! knowledge. It defines the vocabulary that every other crate speaks:
//!
//! * [`EngineConfig`] - the single configuration object handed to every
//!   constructor (`(config: &EngineConfig, prefix: &str)`).
//! * [`ComputeBackend`] - the device/kernel boundary (`Backend` abstraction).
//! * [`CausalLM`] - the minimal model interface plus capability traits
//!   (`SupportsMoE`, `SupportsMTP`, ...) that are attached later.
//! * [`ModelRegistry`] - plugin registry mapping architecture name -> factory.
//! * [`SequenceRequest`] - per-request bookkeeping shared by both engines.

pub mod backend;
pub mod config;
pub mod error;
pub mod model;
pub mod profile;
pub mod registry;
pub mod sequence;
pub mod tensor;
pub mod weights;

pub use backend::{
    dfly_mla_block_generic, mla_block_generic, mrope_axis, AttentionMetadata, BatchVisionSlice,
    ComputeBackend, Dsv41CandBlocks, Dsv41Selection, ForwardContext, KernelDispatchProfile,
    MatmulKernel, SeqMropeEntry, SparseSelectionDevice, SpecVerifyRowOut, SpecVerifyRowSpec,
};
pub use config::{
    DeepSeek41Config, Dfly2Config, DsparkConfig, EngineConfig, EngramConfig, Hy4Config, KvDtype,
    ModelConfig, PleConfig, PreemptionMode, QuantType, Qwen4Config, RopeType, SamplingParams,
    SchedulerConfig,
};
pub use error::EngineError;
pub use model::{
    CausalLM, DraftEarlyStop, DraftProposal, DraftSparseDist, SupportsMTP, SupportsMoE,
    SupportsRecurrentState, SupportsVision, VerifyForwardOutput, MAX_DRAFT_SUPP,
};
pub use registry::{ModelFactory, ModelRegistry};
pub use sequence::{ImageEmbeddingSpan, SequenceRequest, SequenceStatus, StopReason};
pub use tensor::{TensorHandle, TensorId};
pub use weights::WeightData;

pub type Result<T> = std::result::Result<T, EngineError>;
