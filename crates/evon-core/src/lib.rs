//! Core configuration, memory-budget enforcement, and reference math for `evonmaxinfer`.
//!
//! All Metal kernels in `evon-metal` are verified against the CPU reference implementations
//! exported here ([`HyperHadamard256`], [`evon_hc_lo_inject_ref`], [`evon_deltanet_ba_ref`],
//! and [`qsa_selvec_ref`]).

pub mod budget;
pub mod config;
pub mod hadamard;
pub mod iq;
pub mod iq_tables;
pub mod ops;
pub mod qwen4;

pub use budget::{MemoryBudget, MemorySnapshot, HARD_ACTIVE_CORE_GIB, HARD_PEAK_RSS_GIB};
pub use config::{DType, MultimodalConfig, Qwen4Config};
pub use hadamard::{rademacher_sign_256, HyperHadamard256, HADAMARD_DIM};
pub use iq::{
    dequantize_iq1_m_row, dequantize_iq1_s_row, dequantize_iq2_xs_row, dequantize_iq2_xxs_row,
    dequantize_iq4_nl_row, matvec_iq1_m_ref, matvec_iq1_s_ref, matvec_iq2_xs_ref,
    matvec_iq2_xxs_ref, matvec_moe_expert_ref, moe_layer_ffn_ref, moe_route_top8_ref,
    KVALUES_IQ4_NL,
};
pub use ops::{
    bf16_to_f32, dequantize_q4_k_row, dequantize_q5_k_row, dequantize_q8_0_row,
    evon_deltanet_ba_ref, evon_ffn_merge_gated_ref, evon_hc_lo_inject_ref,
    evon_rms_norm_sigmoid_mul_ref, f16_to_f32, f32_to_bf16, f32_to_f16, ffn_shexp_and_router_ref,
    matvec_bf16_ref, matvec_q4_k_ref, matvec_q5_k_ref, matvec_q8_0_ref, mega_gdn_step_ref,
    mega_hc_down_q8_0_ref, mega_hc_norm_ref, mega_hc_post_norm_ref, mega_hc_up_mix_q4_k_ref,
    qsa_selvec_ref,
};
pub use qwen4::{
    imrope_inplace, mtp_step_ref, output_hc_collapse_ref, ple_step_ref, q4_0_dequantize_256,
    q4_0_quantize_256, qsa_attn_step_ref, qsa_build_sel_indices_ref, qsa_select_top_pools_ref,
    rms_norm_grouped_ref, MtpLayerWeights, MtpStepOutput, PleLayerWeights, QsaCpuCache, QsaKvMode,
    QsaLayerWeights,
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
