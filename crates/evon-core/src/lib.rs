//! Core configuration, memory-budget enforcement, and reference math for `evonmaxinfer`.
//!
//! All Metal kernels in `evon-metal` are verified against the CPU reference implementations
//! exported here ([`HyperHadamard256`], [`evon_hc_lo_inject_ref`], [`evon_deltanet_ba_ref`],
//! and [`qsa_selvec_ref`]).

pub mod budget;
pub mod config;
pub mod hadamard;
pub mod ops;

pub use budget::{MemoryBudget, MemorySnapshot, HARD_ACTIVE_CORE_GIB, HARD_PEAK_RSS_GIB};
pub use config::{DType, MultimodalConfig, Qwen4Config};
pub use hadamard::{rademacher_sign_256, HyperHadamard256, HADAMARD_DIM};
pub use ops::{
    evon_deltanet_ba_ref, evon_ffn_merge_gated_ref, evon_hc_lo_inject_ref,
    evon_rms_norm_sigmoid_mul_ref, qsa_selvec_ref,
};

/// Shared error type for core validation and invariant failures.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// Physical memory budget exceeded or swap detected.
    #[error("memory budget violated: {0}")]
    MemoryBudgetViolated(String),
    /// Input tensor length or alignment does not match kernel requirements.
    #[error("invalid tensor shape: {0}")]
    InvalidShape(String),
}
