//! Wave 10 Stage 2B-2 zero-copy sparse MoE IQ Metal pipelines (`IQ2_XXS`/`IQ2_XS`/`IQ1_S`/`IQ1_M`)
//! and persistent single-dispatch MoE trunk integration.

#[cfg(target_os = "macos")]
use std::mem;

#[cfg(target_os = "macos")]
use evon_core::DType;
#[cfg(target_os = "macos")]
use metal::{
    BufferRef, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef, Library, MTLSize,
};

#[cfg(target_os = "macos")]
use crate::MetalError;

/// Embedded Metal source fragment appended to `SHADER_PERSISTENT_DECODE` + stripped `SHADER_MOE_IQ`.
pub const SHADER_PERSISTENT_MOE_ENTRY: &str = include_str!("persistent_moe_entry.metal.inc");

/// Extended scratch layout (`f32` elements, total `43_008` floats ≈ `168 KiB`) for persistent MoE.
pub mod moe_scratch_layout {
    pub use crate::persistent::scratch_layout::*;
    /// Sparse MoE intermediate SwiGLU activations `[8 * 512 = 4096]`.
    pub const OFF_MOE_MID: usize = 38_400;
    /// Selected expert IDs `[8]` (padded to `16` `u32` slots).
    pub const OFF_MOE_EXP_IDS: usize = 42_496;
    /// Selected normalized expert weights `[8]` (padded to `16` `f32` slots).
    pub const OFF_MOE_EXP_W: usize = 42_512;
    /// Total scratch buffer length in `f32` elements (`168 KiB`).
    pub const TOTAL_MOE_FLOATS: usize = 43_008;
}

/// Argument struct matching `EvonIqMvArgs` in `evon_moe_iq.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IqMvArgs {
    /// Input vector length (multiple of 256).
    pub k: u32,
    /// Output row count.
    pub n: u32,
    /// Expert index inside a 3D GGML `*_exps` tensor (`0` for 2D matrices).
    pub expert_id: u32,
    /// Low 32 bits of byte stride per expert slice.
    pub expert_stride_bytes_lo: u32,
    /// High 32 bits of byte stride per expert slice.
    pub expert_stride_bytes_hi: u32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonMoeGroupSortArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGroupSortArgs {
    /// Batch token count (`1..=32`).
    pub n_tok: u32,
    /// Active experts per token (`8`).
    pub top_k: u32,
    /// Total experts (`256`).
    pub n_expert: u32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonMoeRouteArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeRouteArgs {
    /// Total number of experts (`256`).
    pub n_expert: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
}

/// Argument struct matching `EvonMoeGateUpArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGateUpArgs {
    /// Input embedding width (`2048`).
    pub k: u32,
    /// Per-expert intermediate FFN width (`512`).
    pub n_ff: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// GGML dtype ID (`16=IQ2_XXS`, `19=IQ1_S`, `29=IQ1_M`, `12=Q4_K`).
    pub dtype: u32,
    /// Byte stride between adjacent experts in `gate_exps` / `up_exps`.
    pub expert_bytes: u64,
}

/// Argument struct matching `EvonMoeGateUpP1dArgs` in `evon_moe_iq.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGateUpP1dArgs {
    /// Input embedding width (`2048`).
    pub k: u32,
    /// Per-expert intermediate FFN width (`512`).
    pub n_ff: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// Batch token count (`1..=32`).
    pub n_tok: u32,
    /// Byte stride between adjacent experts in `gate_exps` / `up_exps`.
    pub expert_bytes: u64,
}

/// Argument struct matching `EvonMoeRouteGroupArgs` in `evon_moe_iq.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeRouteGroupArgs {
    /// Batch token count (`1..=32`).
    pub n_tok: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// Total number of experts (`256`).
    pub n_expert: u32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonMoeGateUpRoutedArgs` in `evon_moe_iq.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGateUpRoutedArgs {
    /// Input embedding width (`2048`).
    pub k: u32,
    /// Per-expert intermediate FFN width (`512`).
    pub n_ff: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// GGML dtype ID (`16=IQ2_XXS`, `19=IQ1_S`, `29=IQ1_M`).
    pub dtype: u32,
    /// Total number of experts (`256`).
    pub n_expert: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Byte stride between adjacent experts in `gate_exps` / `up_exps`.
    pub expert_bytes: u64,
}

/// Argument struct matching `EvonMoeDownMergeArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeDownMergeArgs {
    /// Per-expert intermediate FFN width (`512`).
    pub k: u32,
    /// Output embedding width (`2048`).
    pub n: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
    /// GGML dtype ID (`16=IQ2_XXS`, `17=IQ2_XS`, `12=Q4_K`).
    pub dtype: u32,
    /// `1` to add `shexp_in[row]` into `blk_out[row]`, `0` otherwise.
    pub has_shexp: u32,
    /// Explicit padding.
    pub _pad: u32,
    /// Byte stride between adjacent experts in `down_exps`.
    pub expert_bytes: u64,
}

/// Per-layer descriptor matching `EvonPersistentMoeLayerDesc` in `persistent_moe_entry.metal.inc`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PersistentMoeLayerDesc {
    /// `1` for DeltaNet linear-attention layers, `0` for QSA layers.
    pub is_recr: u32,
    /// Dense slot index (`0..29`) into DeltaNet state / conv buffers.
    pub gdn_slot: u32,
    /// `hc_attn_down_inject.weight` (`Q8_0 [8192, 260]`).
    pub hc_attn_down_off: u64,
    /// `hc_attn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_attn_up_off: u64,
    /// `hc_attn_norm.weight` (`F32 [8192]`).
    pub hc_attn_norm_off: u64,
    /// `hc_ffn_down_inject.weight` (`Q8_0 [8192, 260]`).
    pub hc_ffn_down_off: u64,
    /// `hc_ffn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_ffn_up_off: u64,
    /// `hc_ffn_norm.weight` (`F32 [8192]`).
    pub hc_ffn_norm_off: u64,
    /// `attn_qkv_gate.weight` (`Q4_K [2048, 12288]`).
    pub attn_qkv_gate_off: u64,
    /// `ssm_beta_alpha.weight` (`Q8_0 [2048, 64]`).
    pub ssm_beta_alpha_off: u64,
    /// `ssm_conv1d.weight` (`F32 [4, 8192]`).
    pub ssm_conv1d_off: u64,
    /// `ssm_dt.bias` (`F32 [32]`).
    pub ssm_dt_off: u64,
    /// `ssm_a` (`F32 [32]`).
    pub ssm_a_off: u64,
    /// `ssm_norm.weight` (`F32 [128]`).
    pub ssm_norm_off: u64,
    /// `ssm_out.weight` (`Q4_K [4096, 2048]`).
    pub ssm_out_off: u64,
    /// `ffn_gate_inp.weight` (`F32 [2048, 256]`).
    pub ffn_gate_inp_off: u64,
    /// `ffn_gate_inp_shexp.weight` (`F32 [2048]`).
    pub ffn_gate_inp_shexp_off: u64,
    /// `ffn_gate_shexp.weight` (`Q8_0 [2048, 512]`).
    pub ffn_gate_shexp_off: u64,
    /// `ffn_up_shexp.weight` (`Q8_0 [2048, 512]`).
    pub ffn_up_shexp_off: u64,
    /// `ffn_down_shexp.weight` (`Q8_0 [512, 2048]`).
    pub ffn_down_shexp_off: u64,
    /// `ffn_gate_exps.weight` (`[2048, 512, 256]`).
    pub ffn_gate_exps_off: u64,
    /// `ffn_up_exps.weight` (`[2048, 512, 256]`).
    pub ffn_up_exps_off: u64,
    /// `ffn_down_exps.weight` (`[512, 2048, 256]`).
    pub ffn_down_exps_off: u64,
    /// Byte stride per expert in `ffn_gate_exps` / `ffn_up_exps`.
    pub moe_gate_exp_bytes: u64,
    /// Byte stride per expert in `ffn_down_exps`.
    pub moe_down_exp_bytes: u64,
    /// GGML dtype ID for `ffn_gate_exps` / `ffn_up_exps`.
    pub moe_gate_dtype: u32,
    /// GGML dtype ID for `ffn_down_exps`.
    pub moe_down_dtype: u32,
    /// Per-expert FFN intermediate width (`512`).
    pub n_ff_exp: u32,
    /// Explicit padding.
    pub _pad_moe: u32,
}

/// Execution mode for `kernel_evon_persistent_layer_pre_moe`.
pub const PHASE_FULL_LAYER: u32 = 0;
/// Run optional previous FFN `HC_POST`, then attention `hc_down` + `hc_up_mix -> OFF_MIXED`.
pub const PHASE_ATTN_PRE_ONLY: u32 = 1;
/// Run QSA attention `HC_POST` + `hc_ffn_norm`, then FFN HC + router + shexp.
pub const PHASE_ATTN_POST_AND_FFN: u32 = 2;

/// Argument struct matching `EvonPersistentLayerStepArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PersistentLayerStepArgs {
    /// Current trunk layer index (`0..39`).
    pub layer_idx: u32,
    /// Resident persistent threadgroup count (`32` on M1 Max).
    pub n_tgs: u32,
    /// Total MoE experts (`256`).
    pub n_expert: u32,
    /// Active experts per token (`8`).
    pub top_k: u32,
    /// `1` to fuse previous layer's FFN `HC_POST` (+ current `hc_attn_norm`).
    pub do_prev_ffn_hc_post: u32,
    /// `1` after the final layer's `moe_down_merge` to apply final FFN `HC_POST` only.
    pub finalize_only: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Execution phase (`PHASE_FULL_LAYER`, `PHASE_ATTN_PRE_ONLY`, or `PHASE_ATTN_POST_AND_FFN`).
    pub phase_mode: u32,
}

/// Builds the combined Metal 3.2 source for `kernel_evon_persistent_moe_trunk_pass`.
#[must_use]
pub fn build_persistent_moe_source(persistent_decode_src: &str, moe_iq_src: &str) -> String {
    let stripped_moe: String = moe_iq_src
        .lines()
        .filter(|l| {
            let t = l.trim();
            t != "#include <metal_stdlib>" && t != "using namespace metal;"
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("{persistent_decode_src}\n{stripped_moe}\n{SHADER_PERSISTENT_MOE_ENTRY}")
}

/// Precompiled standalone IQ matvec & sparse MoE pipelines.
#[cfg(target_os = "macos")]
pub struct MoePipelines {
    /// `IQ2_XXS` matvec (halfwarp for `K=512`, full warp NR0=2 for `K>=1024`).
    pub mv_iq2_xxs: ComputePipelineState,
    /// `IQ2_XS` matvec (halfwarp for `K=512`, full warp NR0=2 for `K>=1024`).
    pub mv_iq2_xs: ComputePipelineState,
    /// `IQ1_S` matvec (halfwarp for `K=512`, full warp NR0=2 for `K>=1024`).
    pub mv_iq1_s: ComputePipelineState,
    /// `IQ1_M` matvec (halfwarp for `K=512`, full warp NR0=2 for `K>=1024`).
    pub mv_iq1_m: ComputePipelineState,
    /// Deterministic `softmax(256) -> top-8 -> normalize` router.
    pub route_top8: ComputePipelineState,
    /// Fused top-8 sparse MoE `gate + up + SiLU` (generic fallback, e.g. `Q4_K`).
    pub gate_up_silu: ComputePipelineState,
    /// Specialized `IQ2_XXS` `gate + up + SiLU` (`2 KiB tg_lut`, zero dtype branch).
    pub gu_iq2_xxs: ComputePipelineState,
    /// Specialized `IQ1_S` `gate + up + SiLU` (`8 KiB tg_lut`, zero dtype branch).
    pub gu_iq1_s: ComputePipelineState,
    /// Specialized `IQ1_M` `gate + up + SiLU` (`8 KiB tg_lut`, zero dtype branch).
    pub gu_iq1_m: ComputePipelineState,
    /// Inline-routed `IQ2_XXS` `route_top8 + gate + up + SiLU` (`B <= 8`, eliminates 40 barriers).
    pub gu_iq2_xxs_routed: ComputePipelineState,
    /// Inline-routed `IQ1_S` `route_top8 + gate + up + SiLU` (`8 KiB tg_lut`).
    pub gu_iq1_s_routed: ComputePipelineState,
    /// Inline-routed `IQ1_M` `route_top8 + gate + up + SiLU` (`8 KiB tg_lut`).
    pub gu_iq1_m_routed: ComputePipelineState,
    /// Inline-routed `IQ1_S` constant-cache LUT variant (`0 KiB tg_lut`, for A/B).
    pub gu_iq1_s_const: ComputePipelineState,
    /// Inline-routed `IQ1_M` constant-cache LUT variant (`0 KiB tg_lut`, for A/B).
    pub gu_iq1_m_const: ComputePipelineState,
    /// Compact 128-TG expert-grouped `IQ2_XXS` `gate + up + SiLU` (`B >= 9`, direct write).
    pub gu_iq2_xxs_grp: ComputePipelineState,
    /// Compact 128-TG expert-grouped `IQ1_S` `gate + up + SiLU` (`B >= 9`, direct write).
    pub gu_iq1_s_grp: ComputePipelineState,
    /// Compact 128-TG expert-grouped `IQ1_M` `gate + up + SiLU` (`B >= 9`, direct write).
    pub gu_iq1_m_grp: ComputePipelineState,
    /// 1D persistent streaming `IQ2_XXS` `gate + up + SiLU` (FP32 dot).
    pub gu_iq2_xxs_p1d: ComputePipelineState,
    /// 1D persistent streaming `IQ2_XXS` `gate + up + SiLU` (`half4` dot).
    pub gu_iq2_xxs_p1d_h4: ComputePipelineState,
    /// 1D persistent streaming `IQ1_S` `gate + up + SiLU` (FP32 dot).
    pub gu_iq1_s_p1d: ComputePipelineState,
    /// 1D persistent streaming `IQ1_S` `gate + up + SiLU` (`half4` dot).
    pub gu_iq1_s_p1d_h4: ComputePipelineState,
    /// 1D persistent streaming `IQ1_M` `gate + up + SiLU` (FP32 dot).
    pub gu_iq1_m_p1d: ComputePipelineState,
    /// 1D persistent streaming `IQ1_M` `gate + up + SiLU` (`half4` dot).
    pub gu_iq1_m_p1d_h4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` direct MoE GU pipelines (`IQ2_XXS`, `IQ1_S`, `IQ1_M`).
    pub gu_iq2_xxs_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` direct MoE GU (`IQ2_XXS`).
    pub gu_iq2_xxs_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` direct MoE GU (`IQ1_S`).
    pub gu_iq1_s_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` direct MoE GU (`IQ1_S`).
    pub gu_iq1_s_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` zero-`I2F` select direct MoE GU (`IQ1_S`).
    pub gu_iq1_s_nr8_sel: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` direct MoE GU (`IQ1_M`).
    pub gu_iq1_m_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` direct MoE GU (`IQ1_M`).
    pub gu_iq1_m_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` zero-`I2F` select direct MoE GU (`IQ1_M`).
    pub gu_iq1_m_nr8_sel: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` inline-routed MoE GU (`IQ2_XXS`).
    pub gu_iq2_xxs_routed_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` inline-routed MoE GU (`IQ2_XXS`).
    pub gu_iq2_xxs_routed_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` inline-routed MoE GU (`IQ1_S`).
    pub gu_iq1_s_routed_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` inline-routed MoE GU (`IQ1_S`).
    pub gu_iq1_s_routed_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` zero-`I2F` select inline-routed MoE GU (`IQ1_S`).
    pub gu_iq1_s_routed_nr8_sel: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=4` inline-routed MoE GU (`IQ1_M`).
    pub gu_iq1_m_routed_nr4: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` inline-routed MoE GU (`IQ1_M`).
    pub gu_iq1_m_routed_nr8: ComputePipelineState,
    /// Exact-FP32 hoisted-`y4` `NR0=8` zero-`I2F` select inline-routed MoE GU (`IQ1_M`).
    pub gu_iq1_m_routed_nr8_sel: ComputePipelineState,
    /// Read-only `32 KiB` `constant half4[4096]` LUT for zero-`I2F` / zero-`tg`-SRAM `IQ1_S`/`IQ1_M`.
    pub iq1_grid_h4_buf: metal::Buffer,
    /// Exact-FP32 `NR0=4` zero-`I2F` `constant half4` direct MoE GU (`IQ1_S`).
    pub gu_iq1_s_nr4_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=8` zero-`I2F` `constant half4` direct MoE GU (`IQ1_S`).
    pub gu_iq1_s_nr8_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=4` zero-`I2F` `constant half4` direct MoE GU (`IQ1_M`).
    pub gu_iq1_m_nr4_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=8` zero-`I2F` `constant half4` direct MoE GU (`IQ1_M`).
    pub gu_iq1_m_nr8_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=4` zero-`I2F` `constant half4` inline-routed MoE GU (`IQ1_S`).
    pub gu_iq1_s_routed_nr4_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=8` zero-`I2F` `constant half4` inline-routed MoE GU (`IQ1_S`).
    pub gu_iq1_s_routed_nr8_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=4` zero-`I2F` `constant half4` inline-routed MoE GU (`IQ1_M`).
    pub gu_iq1_m_routed_nr4_h4: ComputePipelineState,
    /// Exact-FP32 `NR0=8` zero-`I2F` `constant half4` inline-routed MoE GU (`IQ1_M`).
    pub gu_iq1_m_routed_nr8_h4: ComputePipelineState,
    /// Fused top-8 sparse MoE `down + weighted sum + EVFM merge` (generic fallback, e.g. `Q4_K`).
    pub down_merge: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ2_XXS` direct MoE GU.
    pub gu_iq2_xxs_t64: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ1_S` direct MoE GU.
    pub gu_iq1_s_t64: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ1_M` direct MoE GU.
    pub gu_iq1_m_t64: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ2_XXS` inline-routed MoE GU.
    pub gu_iq2_xxs_routed_t64: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ1_S` inline-routed MoE GU.
    pub gu_iq1_s_routed_t64: ComputePipelineState,
    /// Stage 2C-4O: Zero-k-loop hoisted-`y4` 64-thread/row `IQ1_M` inline-routed MoE GU.
    pub gu_iq1_m_routed_t64: ComputePipelineState,
    /// Stage 2C-4P: Extended `t64` direct MoE GU pipelines (`r32`, `sel`, `t256`).
    pub gu_iq2_xxs_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ2_XXS` `t64_t256` direct MoE GU.
    pub gu_iq2_xxs_t64_t256: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_r32` direct MoE GU.
    pub gu_iq1_s_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_r32` direct MoE GU.
    pub gu_iq1_m_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_sel` direct MoE GU.
    pub gu_iq1_s_t64_sel: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_sel` direct MoE GU.
    pub gu_iq1_m_t64_sel: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_t256` direct MoE GU.
    pub gu_iq1_s_t64_t256: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_t256` direct MoE GU.
    pub gu_iq1_m_t64_t256: ComputePipelineState,
    /// Stage 2C-4P: `IQ2_XXS` `t64_r32` routed MoE GU.
    pub gu_iq2_xxs_routed_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ2_XXS` `t64_t256` routed MoE GU.
    pub gu_iq2_xxs_routed_t64_t256: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_r32` routed MoE GU.
    pub gu_iq1_s_routed_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_r32` routed MoE GU.
    pub gu_iq1_m_routed_t64_r32: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_sel` routed MoE GU.
    pub gu_iq1_s_routed_t64_sel: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_sel` routed MoE GU.
    pub gu_iq1_m_routed_t64_sel: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_S` `t64_t256` routed MoE GU.
    pub gu_iq1_s_routed_t64_t256: ComputePipelineState,
    /// Stage 2C-4P: `IQ1_M` `t64_t256` routed MoE GU.
    pub gu_iq1_m_routed_t64_t256: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` direct `t64_const` (`r16`, `r32`, `t256`, `t64`).
    /// Specialized `IQ2_XXS` `down + weighted sum + EVFM merge` (`2 KiB tg_grid`).
    pub dn_iq2_xxs: ComputePipelineState,
    /// Specialized `IQ2_XS` `down + weighted sum + EVFM merge` (`4 KiB tg_grid`).
    pub dn_iq2_xs: ComputePipelineState,
    /// Stage 2C-4O: 32-row/TG `IQ2_XXS` `down + weighted sum + EVFM merge`.
    pub dn_iq2_xxs_r32: ComputePipelineState,
    /// Stage 2C-5E: Exact-FP32 64-row/TG `IQ2_XXS` `down + weighted sum + EVFM merge`.
    pub dn_iq2_xxs_r64: ComputePipelineState,
    /// Stage 2C-4O: 32-row/TG `IQ2_XS` `down + weighted sum + EVFM merge`.
    pub dn_iq2_xs_r32: ComputePipelineState,
    /// Expert-grouped `IQ2_XXS` `down` writing per-`(tok, slot)` partial rows.
    pub dn_iq2_xxs_grouped: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` direct `t64_const` (`r16`, `r32`, `t256`, `t64`).
    pub gu_iq1_s_t64_const_r16: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` direct `t64_const_r32`.
    pub gu_iq1_s_t64_const_r32: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` direct `t64_const_t256`.
    pub gu_iq1_s_t64_const_t256: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` direct `t64_const_t64` (`tpg=64`, 512 B SRAM).
    pub gu_iq1_s_t64_const_t64: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` direct `t64_const_r16`.
    pub gu_iq1_m_t64_const_r16: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` direct `t64_const_r32`.
    pub gu_iq1_m_t64_const_r32: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` direct `t64_const_t256`.
    pub gu_iq1_m_t64_const_t256: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` direct `t64_const_t64`.
    pub gu_iq1_m_t64_const_t64: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` routed `t64_const_r16`.
    pub gu_iq1_s_routed_t64_const_r16: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` routed `t64_const_r32`.
    pub gu_iq1_s_routed_t64_const_r32: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` routed `t64_const_t256`.
    pub gu_iq1_s_routed_t64_const_t256: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_S` routed `t64_const_t64`.
    pub gu_iq1_s_routed_t64_const_t64: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` routed `t64_const_r16`.
    pub gu_iq1_m_routed_t64_const_r16: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` routed `t64_const_r32`.
    pub gu_iq1_m_routed_t64_const_r32: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` routed `t64_const_t256`.
    pub gu_iq1_m_routed_t64_const_t256: ComputePipelineState,
    /// Stage 2C-4Q: Zero-LUT-init `IQ1_M` routed `t64_const_t64`.
    pub gu_iq1_m_routed_t64_const_t64: ComputePipelineState,
    /// Stage 2C-4S: Zero-SRAM algebraic-`KSIGNS` `IQ2_XXS` `gate + up + SiLU` (`h4_algsgn`/`u64_algsgn`).
    pub gu_iq2_xxs_t64_h4_algsgn_r16: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `r32`.
    pub gu_iq2_xxs_t64_h4_algsgn_r32: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `t256`.
    pub gu_iq2_xxs_t64_h4_algsgn_t256: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `t64`.
    pub gu_iq2_xxs_t64_h4_algsgn_t64: ComputePipelineState,
    /// Stage 2C-4S: Routed `h4_algsgn` `r16`.
    pub gu_iq2_xxs_routed_t64_h4_algsgn_r16: ComputePipelineState,
    /// Stage 2C-4S: Routed `h4_algsgn` `r32`.
    pub gu_iq2_xxs_routed_t64_h4_algsgn_r32: ComputePipelineState,
    /// Stage 2C-4S: Routed `h4_algsgn` `t256`.
    pub gu_iq2_xxs_routed_t64_h4_algsgn_t256: ComputePipelineState,
    /// Stage 2C-4S: Routed `h4_algsgn` `t64`.
    pub gu_iq2_xxs_routed_t64_h4_algsgn_t64: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XXS` `down` `r16`.
    pub dn_iq2_xxs_h4_algsgn_r16: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XXS` `down` `r32`.
    pub dn_iq2_xxs_h4_algsgn_r32: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XXS` `down` `r64`.
    pub dn_iq2_xxs_h4_algsgn_r64: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XS` `down` `r16`.
    pub dn_iq2_xs_h4_algsgn_r16: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XS` `down` `r32`.
    pub dn_iq2_xs_h4_algsgn_r32: ComputePipelineState,
    /// Stage 2C-4S: `h4_algsgn` `IQ2_XS` `down` `r64`.
    pub dn_iq2_xs_h4_algsgn_r64: ComputePipelineState,
    /// Stage 2C-4T: `iq1_s` `tg_b01_exact` `r16`.
    pub gu_iq1_s_tg_b01_exact_r16: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_s` `tg_b01_exact` `r16`.
    pub gu_iq1_s_routed_tg_b01_exact_r16: ComputePipelineState,
    /// Stage 2C-4T: `iq1_s` `tg_b01_exact` `r32`.
    pub gu_iq1_s_tg_b01_exact_r32: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_s` `tg_b01_exact` `r32`.
    pub gu_iq1_s_routed_tg_b01_exact_r32: ComputePipelineState,
    /// Stage 2C-4T: `iq1_s` `tg_b01_exact` `t256`.
    pub gu_iq1_s_tg_b01_exact_t256: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_s` `tg_b01_exact` `t256`.
    pub gu_iq1_s_routed_tg_b01_exact_t256: ComputePipelineState,
    /// Stage 2C-4T: `iq1_s` `tg_b01_exact` `t64`.
    pub gu_iq1_s_tg_b01_exact_t64: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_s` `tg_b01_exact` `t64`.
    pub gu_iq1_s_routed_tg_b01_exact_t64: ComputePipelineState,
    /// Stage 2C-4T: `iq1_m` `tg_b01_exact` `r16`.
    pub gu_iq1_m_tg_b01_exact_r16: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_m` `tg_b01_exact` `r16`.
    pub gu_iq1_m_routed_tg_b01_exact_r16: ComputePipelineState,
    /// Stage 2C-4T: `iq1_m` `tg_b01_exact` `r32`.
    pub gu_iq1_m_tg_b01_exact_r32: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_m` `tg_b01_exact` `r32`.
    pub gu_iq1_m_routed_tg_b01_exact_r32: ComputePipelineState,
    /// Stage 2C-4T: `iq1_m` `tg_b01_exact` `t256`.
    pub gu_iq1_m_tg_b01_exact_t256: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_m` `tg_b01_exact` `t256`.
    pub gu_iq1_m_routed_tg_b01_exact_t256: ComputePipelineState,
    /// Stage 2C-4T: `iq1_m` `tg_b01_exact` `t64`.
    pub gu_iq1_m_tg_b01_exact_t64: ComputePipelineState,
    /// Stage 2C-4T: Routed `iq1_m` `tg_b01_exact` `t64`.
    pub gu_iq1_m_routed_tg_b01_exact_t64: ComputePipelineState,
    /// Stage 2C-5B: Exact 2-bank `half4` P81 LUT (`0.000e0` bit-exact) `IQ1_S`/`IQ1_M`/`IQ2_XXS`.
    pub gu_iq1_s_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_s` `p81h_r16`.
    pub gu_iq1_s_routed_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: `iq1_s` `p81h_r32`.
    pub gu_iq1_s_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_s` `p81h_r32`.
    pub gu_iq1_s_routed_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: `iq1_s` `p81h_t256`.
    pub gu_iq1_s_p81h_t256: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_s` `p81h_t256`.
    pub gu_iq1_s_routed_p81h_t256: ComputePipelineState,
    /// Stage 2C-5B: `iq1_m` `p81h_r16`.
    pub gu_iq1_m_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_m` `p81h_r16`.
    pub gu_iq1_m_routed_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: `iq1_m` `p81h_r32`.
    pub gu_iq1_m_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_m` `p81h_r32`.
    pub gu_iq1_m_routed_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: `iq1_m` `p81h_t256`.
    pub gu_iq1_m_p81h_t256: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq1_m` `p81h_t256`.
    pub gu_iq1_m_routed_p81h_t256: ComputePipelineState,
    /// Stage 2C-5B: `iq2_xxs` `t64_p81h_r16`.
    pub gu_iq2_xxs_t64_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq2_xxs` `t64_p81h_r16`.
    pub gu_iq2_xxs_routed_t64_p81h_r16: ComputePipelineState,
    /// Stage 2C-5B: `iq2_xxs` `t64_p81h_r32`.
    pub gu_iq2_xxs_t64_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq2_xxs` `t64_p81h_r32`.
    pub gu_iq2_xxs_routed_t64_p81h_r32: ComputePipelineState,
    /// Stage 2C-5B: `iq2_xxs` `t64_p81h_t256`.
    pub gu_iq2_xxs_t64_p81h_t256: ComputePipelineState,
    /// Stage 2C-5B: Routed `iq2_xxs` `t64_p81h_t256`.
    pub gu_iq2_xxs_routed_t64_p81h_t256: ComputePipelineState,
    /// Stage 2C-5K: Packed-load + software-pipelined / ILP=2 exact-0.000e0 MoE GU/DN kernels.
    pub gu_iq1_s_p81h_pipe_t256: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_s` `p81h_pipe_t256`.
    pub gu_iq1_s_routed_p81h_pipe_t256: ComputePipelineState,
    /// Stage 2C-5K: `iq1_s` `p81h_i2_r16`.
    pub gu_iq1_s_p81h_i2_r16: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_s` `p81h_i2_r16`.
    pub gu_iq1_s_routed_p81h_i2_r16: ComputePipelineState,
    /// Stage 2C-5K: `iq1_s` `p81h_i2_r32`.
    pub gu_iq1_s_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_s` `p81h_i2_r32`.
    pub gu_iq1_s_routed_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5K: `iq1_m` `p81h_i2_t256`.
    pub gu_iq1_m_p81h_i2_t256: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_m` `p81h_i2_t256`.
    pub gu_iq1_m_routed_p81h_i2_t256: ComputePipelineState,
    /// Stage 2C-5K: `iq1_m` `p81h_i2_r32`.
    pub gu_iq1_m_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_m` `p81h_i2_r32`.
    pub gu_iq1_m_routed_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5K: `iq2_xxs` `p81h_spipe_r16`.
    pub gu_iq2_xxs_p81h_spipe_r16: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq2_xxs` `p81h_spipe_r16`.
    pub gu_iq2_xxs_routed_p81h_spipe_r16: ComputePipelineState,
    /// Stage 2C-5K: `iq2_xxs` `p81h_spipe_r32`.
    pub gu_iq2_xxs_p81h_spipe_r32: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq2_xxs` `p81h_spipe_r32`.
    pub gu_iq2_xxs_routed_p81h_spipe_r32: ComputePipelineState,
    /// Stage 2C-5K: `dn_iq2_xs_r32_ilp2`.
    pub dn_iq2_xs_r32_ilp2: ComputePipelineState,
    /// Stage 2C-5L: Pre-converted `6 KiB` `IQ2_XXS` `uint4` (`tg_grid_h[512] + tg_sgn_h[256]`) LUT.
    pub iq2xxs_lut_u4_buf: metal::Buffer,
    /// Stage 2C-5L: Pre-converted `10 KiB` `IQ2_XS` `uint4` (`tg_grid_h[1024] + tg_sgn_h[256]`) LUT.
    pub iq2xs_lut_u4_buf: metal::Buffer,
    /// Stage 2C-5L: `iq1_m` `p81h_qpipe_r16`.
    pub gu_iq1_m_p81h_qpipe_r16: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq1_m` `p81h_qpipe_r16`.
    pub gu_iq1_m_routed_p81h_qpipe_r16: ComputePipelineState,
    /// Stage 2C-5L: `iq1_m` `p81h_qpipe_r32`.
    pub gu_iq1_m_p81h_qpipe_r32: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq1_m` `p81h_qpipe_r32`.
    pub gu_iq1_m_routed_p81h_qpipe_r32: ComputePipelineState,
    /// Stage 2C-5L: `iq2_xxs` `pre_sp_r16`.
    pub gu_iq2_xxs_pre_sp_r16: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq2_xxs` `pre_sp_r16`.
    pub gu_iq2_xxs_routed_pre_sp_r16: ComputePipelineState,
    /// Stage 2C-5L: `iq2_xxs` `pre_i2_r16`.
    pub gu_iq2_xxs_pre_i2_r16: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq2_xxs` `pre_i2_r16`.
    pub gu_iq2_xxs_routed_pre_i2_r16: ComputePipelineState,
    /// Stage 2C-5L: `iq2_xxs` `pre_sp_r32`.
    pub gu_iq2_xxs_pre_sp_r32: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq2_xxs` `pre_sp_r32`.
    pub gu_iq2_xxs_routed_pre_sp_r32: ComputePipelineState,
    /// Stage 2C-5L: `iq2_xxs` `pre_i2_r32`.
    pub gu_iq2_xxs_pre_i2_r32: ComputePipelineState,
    /// Stage 2C-5L: Routed `iq2_xxs` `pre_i2_r32`.
    pub gu_iq2_xxs_routed_pre_i2_r32: ComputePipelineState,
    /// Stage 2C-5L: `dn_iq2_xxs_pre_r64`.
    pub dn_iq2_xxs_pre_r64: ComputePipelineState,
    /// Stage 2C-5M: `dn_iq2_xxs_pre_r32`.
    pub dn_iq2_xxs_pre_r32: ComputePipelineState,
    /// Stage 2C-5L: `dn_iq2_xs_pre_r32_ilp2`.
    pub dn_iq2_xs_pre_r32_ilp2: ComputePipelineState,
    /// Stage 2C-5M: `dn_iq2_xs_pre_r64`.
    pub dn_iq2_xs_pre_r64: ComputePipelineState,
    /// Stage 2C-5N: overflow-safe deterministic 1-TG pair/single sort for `B=24..32`.
    pub moe_pair_sort_5n: ComputePipelineState,
    /// Stage 2C-5N: `IQ2_XXS` `M=2` paired GU (`0.000e0`).
    pub gu_iq2_xxs_m2_5n: ComputePipelineState,
    /// Stage 2C-5N: `IQ2_XXS` `M=1` singleton GU (`0.000e0`).
    pub gu_iq2_xxs_m1_5n: ComputePipelineState,
    /// Stage 2C-5N: `IQ1_M` `M=2` paired GU (`0.000e0`).
    pub gu_iq1_m_m2_5n: ComputePipelineState,
    /// Stage 2C-5N: `IQ1_M` `M=1` singleton GU (`0.000e0`).
    pub gu_iq1_m_m1_5n: ComputePipelineState,
    /// Stage 2C-5O: `IQ1_S` `M=2` paired GU (`0.000e0`).
    pub gu_iq1_s_m2_5o: ComputePipelineState,
    /// Stage 2C-5O: `IQ1_S` `M=1` singleton GU (`0.000e0`).
    pub gu_iq1_s_m1_5o: ComputePipelineState,
    /// Stage 2C-5P: overflow-safe deterministic 1-TG capped-pair/singleton sort for `B=24..32`.
    pub moe_cap_sort_5p: ComputePipelineState,
    /// Stage 2C-5P: `IQ2_XXS` DN capped L1-hot `M=2` (`6 KiB` SRAM, `0.000e0`).
    pub dn_iq2_xxs_cap_hot_5p: ComputePipelineState,
    /// Stage 2C-5P: `IQ2_XS` DN capped L1-hot `M=2` (`10 KiB` SRAM, `0.000e0`).
    pub dn_iq2_xs_cap_hot_5p: ComputePipelineState,
    /// Stage 2C-5P: `IQ2_XXS` DN register-only `M=1` (`6 KiB` SRAM, `0.000e0`).
    pub dn_iq2_xxs_reg_m1_5p: ComputePipelineState,
    /// Stage 2C-5P: `IQ2_XS` DN register-only `M=1` (`10 KiB` SRAM, `0.000e0`).
    pub dn_iq2_xs_reg_m1_5p: ComputePipelineState,
    /// Stage 2C-5O: exact 8-slot reduction + `shexp` residual (in-place safe).
    pub moe_sum8_5o: ComputePipelineState,
    /// Deterministic atomic-free expert-grouping sort for batched MoE prefill.
    pub moe_group_sort: ComputePipelineState,
    /// Fused 8-simdgroup parallel top-8 router + deterministic group sort.
    pub moe_route_and_group_sort_batch: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=4` `IQ2_XXS` `gate + up + SiLU`.
    pub gu_iq2_xxs_grp2_nr4: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=8` `IQ2_XXS` `gate + up + SiLU`.
    pub gu_iq2_xxs_grp2_nr8: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=4` `IQ1_S` `gate + up + SiLU`.
    pub gu_iq1_s_grp2_nr4: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=8` `IQ1_S` `gate + up + SiLU`.
    pub gu_iq1_s_grp2_nr8: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=4` `IQ1_M` `gate + up + SiLU`.
    pub gu_iq1_m_grp2_nr4: ComputePipelineState,
    /// Low-reg exact-FP32 grouped `NR0=8` `IQ1_M` `gate + up + SiLU`.
    pub gu_iq1_m_grp2_nr8: ComputePipelineState,
    /// Fused 8-sg parallel top-8 router + deterministic flat-tile sort (`moe_grp[0..2048]`).
    pub moe_route_and_tile_sort_batch: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=4` `IQ2_XXS` `gate + up + SiLU`.
    pub gu_iq2_xxs_grp3_nr4: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=8` `IQ2_XXS` `gate + up + SiLU`.
    pub gu_iq2_xxs_grp3_nr8: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=4` `IQ1_S` `gate + up + SiLU`.
    pub gu_iq1_s_grp3_nr4: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=8` `IQ1_S` `gate + up + SiLU`.
    pub gu_iq1_s_grp3_nr8: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=4` `IQ1_M` `gate + up + SiLU`.
    pub gu_iq1_m_grp3_nr4: ComputePipelineState,
    /// Flat-tile pre-unpacked exact-FP32 `NR0=8` `IQ1_M` `gate + up + SiLU`.
    pub gu_iq1_m_grp3_nr8: ComputePipelineState,
    /// Expert-grouped `IQ2_XXS` `gate + up + SiLU` (reads each active expert ONCE per 4-token tile).
    pub gu_iq2_xxs_grouped: ComputePipelineState,
    /// Deterministic binary-tree reducer + optional shared-expert residual add.
    pub dn_reduce_add: ComputePipelineState,
    /// Spill-free single-layer persistent dense core + router (`STKL<=3, STKS<=3`).
    pub persistent_layer_pre_moe: ComputePipelineState,
}

#[cfg(target_os = "macos")]
impl MoePipelines {
    /// Compiles Stage 2B-2 MoE pipelines from `evon_moe_iq.metal` and combined persistent MoE source.
    pub fn from_libraries(
        device: &DeviceRef,
        lib_moe: &Library,
        lib_pmoe: &Library,
    ) -> Result<Self, MetalError> {
        let make = |lib: &Library, name: &str| -> Result<ComputePipelineState, MetalError> {
            let f = lib.get_function(name, None).map_err(MetalError::Compile)?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(MetalError::Compile)
        };
        Ok(Self {
            mv_iq2_xxs: make(lib_moe, "kernel_evon_mv_iq2_xxs_f32")?,
            mv_iq2_xs: make(lib_moe, "kernel_evon_mv_iq2_xs_f32")?,
            mv_iq1_s: make(lib_moe, "kernel_evon_mv_iq1_s_f32")?,
            mv_iq1_m: make(lib_moe, "kernel_evon_mv_iq1_m_f32")?,
            route_top8: make(lib_moe, "kernel_evon_moe_route_top8")?,
            gate_up_silu: make(lib_moe, "kernel_evon_moe_gate_up_silu")?,
            gu_iq2_xxs: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs")?,
            gu_iq1_s: make(lib_moe, "kernel_evon_moe_gu_iq1_s")?,
            gu_iq1_m: make(lib_moe, "kernel_evon_moe_gu_iq1_m")?,
            gu_iq2_xxs_routed: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_routed")?,
            gu_iq1_s_routed: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed")?,
            gu_iq1_m_routed: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed")?,
            gu_iq1_s_const: make(lib_moe, "kernel_evon_moe_gu_iq1_s_const")?,
            gu_iq1_m_const: make(lib_moe, "kernel_evon_moe_gu_iq1_m_const")?,
            gu_iq2_xxs_grp: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grp")?,
            gu_iq1_s_grp: make(lib_moe, "kernel_evon_moe_gu_iq1_s_grp")?,
            gu_iq1_m_grp: make(lib_moe, "kernel_evon_moe_gu_iq1_m_grp")?,
            gu_iq2_xxs_p1d: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_p1d")?,
            gu_iq2_xxs_p1d_h4: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_p1d_h4")?,
            gu_iq1_s_p1d: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p1d")?,
            gu_iq1_s_p1d_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p1d_h4")?,
            gu_iq1_m_p1d: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p1d")?,
            gu_iq1_m_p1d_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p1d_h4")?,
            gu_iq2_xxs_nr4: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_nr4")?,
            gu_iq2_xxs_nr8: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_nr8")?,
            gu_iq1_s_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_nr4")?,
            gu_iq1_s_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_s_nr8")?,
            gu_iq1_s_nr8_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_s_nr8_sel")?,
            gu_iq1_m_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_nr4")?,
            gu_iq1_m_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_m_nr8")?,
            gu_iq1_m_nr8_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_m_nr8_sel")?,
            gu_iq2_xxs_routed_nr4: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_routed_nr4")?,
            gu_iq2_xxs_routed_nr8: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_routed_nr8")?,
            gu_iq1_s_routed_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_nr4")?,
            gu_iq1_s_routed_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_nr8")?,
            gu_iq1_s_routed_nr8_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_nr8_sel")?,
            gu_iq1_m_routed_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_nr4")?,
            gu_iq1_m_routed_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_nr8")?,
            gu_iq1_m_routed_nr8_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_nr8_sel")?,
            iq1_grid_h4_buf: build_iq1_grid_h4_buf(device),
            gu_iq1_s_nr4_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_nr4_h4")?,
            gu_iq1_s_nr8_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_nr8_h4")?,
            gu_iq1_m_nr4_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_nr4_h4")?,
            gu_iq1_m_nr8_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_nr8_h4")?,
            gu_iq1_s_routed_nr4_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_nr4_h4")?,
            gu_iq1_s_routed_nr8_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_nr8_h4")?,
            gu_iq1_m_routed_nr4_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_nr4_h4")?,
            gu_iq1_m_routed_nr8_h4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_nr8_h4")?,
            down_merge: make(lib_moe, "kernel_evon_moe_down_merge")?,
            gu_iq2_xxs_t64: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64")?,
            gu_iq1_s_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64")?,
            gu_iq1_m_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64")?,
            gu_iq2_xxs_routed_t64: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_routed_t64")?,
            gu_iq1_s_routed_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_t64")?,
            gu_iq1_m_routed_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_t64")?,
            gu_iq2_xxs_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64_r32")?,
            gu_iq2_xxs_t64_t256: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64_t256")?,
            gu_iq1_s_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_r32")?,
            gu_iq1_m_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_r32")?,
            gu_iq1_s_t64_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_sel")?,
            gu_iq1_m_t64_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_sel")?,
            gu_iq1_s_t64_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_t256")?,
            gu_iq1_m_t64_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_t256")?,
            gu_iq2_xxs_routed_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_routed_t64_r32")?,
            gu_iq2_xxs_routed_t64_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_t256",
            )?,
            gu_iq1_s_routed_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_t64_r32")?,
            gu_iq1_m_routed_t64_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_t64_r32")?,
            gu_iq1_s_routed_t64_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_t64_sel")?,
            gu_iq1_m_routed_t64_sel: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_t64_sel")?,
            gu_iq1_s_routed_t64_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_t64_t256")?,
            gu_iq1_m_routed_t64_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_t64_t256")?,
            dn_iq2_xxs: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs")?,
            dn_iq2_xs: make(lib_moe, "kernel_evon_moe_dn_iq2_xs")?,
            dn_iq2_xxs_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_r32")?,
            dn_iq2_xxs_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_r64")?,
            dn_iq2_xs_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_r32")?,
            dn_iq2_xxs_grouped: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_grouped")?,
            gu_iq1_s_t64_const_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_const_r16")?,
            gu_iq1_s_t64_const_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_const_r32")?,
            gu_iq1_s_t64_const_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_const_t256")?,
            gu_iq1_s_t64_const_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_s_t64_const_t64")?,
            gu_iq1_m_t64_const_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_const_r16")?,
            gu_iq1_m_t64_const_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_const_r32")?,
            gu_iq1_m_t64_const_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_const_t256")?,
            gu_iq1_m_t64_const_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_m_t64_const_t64")?,
            gu_iq1_s_routed_t64_const_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_t64_const_r16",
            )?,
            gu_iq1_s_routed_t64_const_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_t64_const_r32",
            )?,
            gu_iq1_s_routed_t64_const_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_t64_const_t256",
            )?,
            gu_iq1_s_routed_t64_const_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_t64_const_t64",
            )?,
            gu_iq1_m_routed_t64_const_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_t64_const_r16",
            )?,
            gu_iq1_m_routed_t64_const_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_t64_const_r32",
            )?,
            gu_iq1_m_routed_t64_const_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_t64_const_t256",
            )?,
            gu_iq1_m_routed_t64_const_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_t64_const_t64",
            )?,
            moe_group_sort: make(lib_moe, "kernel_evon_moe_group_sort")?,
            moe_route_and_group_sort_batch: make(
                lib_moe,
                "kernel_evon_moe_route_and_group_sort_batch",
            )?,
            gu_iq2_xxs_grp2_nr4: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grp2_nr4")?,
            gu_iq2_xxs_grp2_nr8: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grp2_nr8")?,
            gu_iq1_s_grp2_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_grp2_nr4")?,
            gu_iq1_s_grp2_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_s_grp2_nr8")?,
            gu_iq1_m_grp2_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_grp2_nr4")?,
            gu_iq1_m_grp2_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_m_grp2_nr8")?,
            moe_route_and_tile_sort_batch: make(
                lib_moe,
                "kernel_evon_moe_route_and_tile_sort_batch",
            )?,
            gu_iq2_xxs_grp3_nr4: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grp3_nr4")?,
            gu_iq2_xxs_grp3_nr8: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grp3_nr8")?,
            gu_iq1_s_grp3_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_s_grp3_nr4")?,
            gu_iq1_s_grp3_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_s_grp3_nr8")?,
            gu_iq1_m_grp3_nr4: make(lib_moe, "kernel_evon_moe_gu_iq1_m_grp3_nr4")?,
            gu_iq1_m_grp3_nr8: make(lib_moe, "kernel_evon_moe_gu_iq1_m_grp3_nr8")?,
            gu_iq2_xxs_grouped: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_grouped")?,
            dn_reduce_add: make(lib_moe, "kernel_evon_moe_dn_reduce_add")?,
            persistent_layer_pre_moe: make(lib_pmoe, "kernel_evon_persistent_layer_pre_moe")?,
            gu_iq2_xxs_t64_h4_algsgn_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_t64_h4_algsgn_r16",
            )?,
            gu_iq2_xxs_t64_h4_algsgn_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_t64_h4_algsgn_r32",
            )?,
            gu_iq2_xxs_t64_h4_algsgn_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_t64_h4_algsgn_t256",
            )?,
            gu_iq2_xxs_t64_h4_algsgn_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_t64_h4_algsgn_t64",
            )?,
            gu_iq2_xxs_routed_t64_h4_algsgn_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_h4_algsgn_r16",
            )?,
            gu_iq2_xxs_routed_t64_h4_algsgn_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_h4_algsgn_r32",
            )?,
            gu_iq2_xxs_routed_t64_h4_algsgn_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_h4_algsgn_t256",
            )?,
            gu_iq2_xxs_routed_t64_h4_algsgn_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_h4_algsgn_t64",
            )?,
            dn_iq2_xxs_h4_algsgn_r16: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h4_algsgn_r16")?,
            dn_iq2_xxs_h4_algsgn_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h4_algsgn_r32")?,
            dn_iq2_xxs_h4_algsgn_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h4_algsgn_r64")?,
            dn_iq2_xs_h4_algsgn_r16: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_h4_algsgn_r16")?,
            dn_iq2_xs_h4_algsgn_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_h4_algsgn_r32")?,
            dn_iq2_xs_h4_algsgn_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_h4_algsgn_r64")?,
            gu_iq1_s_tg_b01_exact_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_tg_b01_exact_r16")?,
            gu_iq1_s_routed_tg_b01_exact_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_tg_b01_exact_r16",
            )?,
            gu_iq1_s_tg_b01_exact_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_tg_b01_exact_r32")?,
            gu_iq1_s_routed_tg_b01_exact_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_tg_b01_exact_r32",
            )?,
            gu_iq1_s_tg_b01_exact_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_tg_b01_exact_t256",
            )?,
            gu_iq1_s_routed_tg_b01_exact_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_tg_b01_exact_t256",
            )?,
            gu_iq1_s_tg_b01_exact_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_s_tg_b01_exact_t64")?,
            gu_iq1_s_routed_tg_b01_exact_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_tg_b01_exact_t64",
            )?,
            gu_iq1_m_tg_b01_exact_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_tg_b01_exact_r16")?,
            gu_iq1_m_routed_tg_b01_exact_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_tg_b01_exact_r16",
            )?,
            gu_iq1_m_tg_b01_exact_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_tg_b01_exact_r32")?,
            gu_iq1_m_routed_tg_b01_exact_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_tg_b01_exact_r32",
            )?,
            gu_iq1_m_tg_b01_exact_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_tg_b01_exact_t256",
            )?,
            gu_iq1_m_routed_tg_b01_exact_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_tg_b01_exact_t256",
            )?,
            gu_iq1_m_tg_b01_exact_t64: make(lib_moe, "kernel_evon_moe_gu_iq1_m_tg_b01_exact_t64")?,
            gu_iq1_m_routed_tg_b01_exact_t64: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_tg_b01_exact_t64",
            )?,
            gu_iq1_s_p81h_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_r16")?,
            gu_iq1_s_routed_p81h_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_p81h_r16")?,
            gu_iq1_s_p81h_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_r32")?,
            gu_iq1_s_routed_p81h_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_p81h_r32")?,
            gu_iq1_s_p81h_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_t256")?,
            gu_iq1_s_routed_p81h_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_routed_p81h_t256")?,
            gu_iq1_m_p81h_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_r16")?,
            gu_iq1_m_routed_p81h_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_p81h_r16")?,
            gu_iq1_m_p81h_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_r32")?,
            gu_iq1_m_routed_p81h_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_p81h_r32")?,
            gu_iq1_m_p81h_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_t256")?,
            gu_iq1_m_routed_p81h_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_routed_p81h_t256")?,
            gu_iq2_xxs_t64_p81h_r16: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64_p81h_r16")?,
            gu_iq2_xxs_routed_t64_p81h_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_p81h_r16",
            )?,
            gu_iq2_xxs_t64_p81h_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64_p81h_r32")?,
            gu_iq2_xxs_routed_t64_p81h_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_p81h_r32",
            )?,
            gu_iq2_xxs_t64_p81h_t256: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_t64_p81h_t256")?,
            gu_iq2_xxs_routed_t64_p81h_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_t64_p81h_t256",
            )?,
            gu_iq1_s_p81h_pipe_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_pipe_t256")?,
            gu_iq1_s_routed_p81h_pipe_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_p81h_pipe_t256",
            )?,
            gu_iq1_s_p81h_i2_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_i2_r16")?,
            gu_iq1_s_routed_p81h_i2_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_p81h_i2_r16",
            )?,
            gu_iq1_s_p81h_i2_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_p81h_i2_r32")?,
            gu_iq1_s_routed_p81h_i2_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_s_routed_p81h_i2_r32",
            )?,
            gu_iq1_m_p81h_i2_t256: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_i2_t256")?,
            gu_iq1_m_routed_p81h_i2_t256: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_p81h_i2_t256",
            )?,
            gu_iq1_m_p81h_i2_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_i2_r32")?,
            gu_iq1_m_routed_p81h_i2_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_p81h_i2_r32",
            )?,
            gu_iq2_xxs_p81h_spipe_r16: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_p81h_spipe_r16")?,
            gu_iq2_xxs_routed_p81h_spipe_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_p81h_spipe_r16",
            )?,
            gu_iq2_xxs_p81h_spipe_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_p81h_spipe_r32")?,
            gu_iq2_xxs_routed_p81h_spipe_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_p81h_spipe_r32",
            )?,
            dn_iq2_xs_r32_ilp2: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_r32_ilp2")?,
            iq2xxs_lut_u4_buf: build_iq2_lut_u4_buf(device, &evon_core::iq_tables::IQ2XXS_GRID),
            iq2xs_lut_u4_buf: build_iq2_lut_u4_buf(device, &evon_core::iq_tables::IQ2XS_GRID),
            gu_iq1_m_p81h_qpipe_r16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_qpipe_r16")?,
            gu_iq1_m_routed_p81h_qpipe_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_p81h_qpipe_r16",
            )?,
            gu_iq1_m_p81h_qpipe_r32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_p81h_qpipe_r32")?,
            gu_iq1_m_routed_p81h_qpipe_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq1_m_routed_p81h_qpipe_r32",
            )?,
            gu_iq2_xxs_pre_sp_r16: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_pre_sp_r16")?,
            gu_iq2_xxs_routed_pre_sp_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_pre_sp_r16",
            )?,
            gu_iq2_xxs_pre_i2_r16: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_pre_i2_r16")?,
            gu_iq2_xxs_routed_pre_i2_r16: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_pre_i2_r16",
            )?,
            gu_iq2_xxs_pre_sp_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_pre_sp_r32")?,
            gu_iq2_xxs_routed_pre_sp_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_pre_sp_r32",
            )?,
            gu_iq2_xxs_pre_i2_r32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_pre_i2_r32")?,
            gu_iq2_xxs_routed_pre_i2_r32: make(
                lib_moe,
                "kernel_evon_moe_gu_iq2_xxs_routed_pre_i2_r32",
            )?,
            dn_iq2_xxs_pre_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_pre_r64")?,
            dn_iq2_xxs_pre_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_pre_r32")?,
            dn_iq2_xs_pre_r32_ilp2: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_pre_r32_ilp2")?,
            dn_iq2_xs_pre_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_pre_r64")?,
            moe_pair_sort_5n: make(lib_moe, "kernel_evon_moe_pair_sort_5n")?,
            gu_iq2_xxs_m2_5n: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_m2_5n")?,
            gu_iq2_xxs_m1_5n: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_m1_5n")?,
            gu_iq1_m_m2_5n: make(lib_moe, "kernel_evon_moe_gu_iq1_m_m2_5n")?,
            gu_iq1_m_m1_5n: make(lib_moe, "kernel_evon_moe_gu_iq1_m_m1_5n")?,
            gu_iq1_s_m2_5o: make(lib_moe, "kernel_evon_moe_gu_iq1_s_m2_5o")?,
            gu_iq1_s_m1_5o: make(lib_moe, "kernel_evon_moe_gu_iq1_s_m1_5o")?,
            moe_cap_sort_5p: make(lib_moe, "kernel_evon_moe_cap_sort_5p")?,
            dn_iq2_xxs_cap_hot_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_cap_hot_5p")?,
            dn_iq2_xs_cap_hot_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_cap_hot_5p")?,
            dn_iq2_xxs_reg_m1_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_reg_m1_5p")?,
            dn_iq2_xs_reg_m1_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_reg_m1_5p")?,
            moe_sum8_5o: make(lib_moe, "kernel_evon_moe_sum8_5o")?,
        })
    }

    /// Stage 2C-5N/5O: Encodes overflow-safe pair/single sort + indirect `M=2`/`M=1` GU
    /// for `IQ2_XXS` (16), `IQ1_S` (19), and `IQ1_M` (29) at `n_tok = 24..=32, top_k = 8, n_expert <= 256`.
    /// Reuses `moe_grp` (`>= 8192 B`): `+0` pairs, `+2048` singles, `+6144` indirect args.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_split_m12_5n_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed_in: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
    ) {
        debug_assert!(
            (1..=32).contains(&n_tok) && args.top_k == 8 && matches!(args.dtype, 16 | 19 | 29)
        );
        debug_assert!(moe_grp.length() >= 6176);
        let ps_args: [u32; 4] = [n_tok, args.top_k, 8, 8];
        enc.set_compute_pipeline_state(&self.moe_pair_sort_5n);
        enc.set_bytes(0, 16, ps_args.as_ptr().cast());
        enc.set_buffer(1, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(2, Some(moe_grp), 0);
        enc.set_buffer(3, Some(moe_grp), 2048);
        enc.set_buffer(4, Some(moe_grp), 6144);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        enc.memory_barrier_with_resources(&[moe_grp]);

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SplitGuArgs {
            k: u32,
            n_ff: u32,
            top_k: u32,
            _pad: u32,
            expert_bytes: u64,
        }
        let sargs = SplitGuArgs {
            k: args.k,
            n_ff: args.n_ff,
            top_k: args.top_k,
            _pad: 0,
            expert_bytes: args.expert_bytes,
        };
        let (p_m2, p_m1, use_lut) = match args.dtype {
            16 => (&self.gu_iq2_xxs_m2_5n, &self.gu_iq2_xxs_m1_5n, true),
            19 => (&self.gu_iq1_s_m2_5o, &self.gu_iq1_s_m1_5o, false),
            _ => (&self.gu_iq1_m_m2_5n, &self.gu_iq1_m_m1_5n, false),
        };
        for (pso, work_off, ind_off) in [(p_m2, 0u64, 6144u64), (p_m1, 2048u64, 6160u64)] {
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<SplitGuArgs>() as u64,
                (&sargs as *const SplitGuArgs).cast(),
            );
            enc.set_buffer(1, Some(w_gate.0), w_gate.1);
            enc.set_buffer(2, Some(w_up.0), w_up.1);
            enc.set_buffer(3, Some(mixed_in.0), mixed_in.1);
            enc.set_buffer(4, Some(moe_grp), work_off);
            enc.set_buffer(5, Some(moe_mid_out.0), moe_mid_out.1);
            if use_lut {
                enc.set_buffer(6, Some(&self.iq2xxs_lut_u4_buf), 0);
            }
            enc.dispatch_thread_groups_indirect(moe_grp, ind_off, MTLSize::new(128, 1, 1));
        }
    }

    /// Stage 2C-5P: Encodes overflow-safe capped (`cap=3`) pair/singleton sort + indirect
    /// `IQ2_XXS`/`IQ2_XS` DN L1-hot `M=2` + register-only `M=1` (`ng=12`) + exact `sum8`
    /// (`0.000e0`). Reuses `moe_grp` (`>= 5152 B`) and `part_out` (`>= n_tok * 8 * n_embd * 4 B`).
    /// Safe in-place when `shexp_in == blk_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_cap_5p_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        part_out: &BufferRef,
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
    ) {
        debug_assert!(
            (1..=32).contains(&n_tok)
                && args.k == 512
                && args.top_k == 8
                && matches!(args.dtype, 16 | 17)
                && args.has_shexp == 1
        );
        debug_assert!(moe_grp.length() >= 5152);
        debug_assert!(part_out.length() >= u64::from(n_tok) * 8 * u64::from(args.n) * 4);
        let ps_args: [u32; 4] = [n_tok, args.top_k, 12, 3];
        enc.set_compute_pipeline_state(&self.moe_cap_sort_5p);
        enc.set_bytes(0, 16, ps_args.as_ptr().cast());
        enc.set_buffer(1, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(2, Some(moe_grp), 0);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        enc.memory_barrier_with_resources(&[moe_grp]);

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DnCapArgs {
            n_embd: u32,
            n_ff: u32,
            top_k: u32,
            _pad: u32,
            expert_bytes: u64,
        }
        let dargs = DnCapArgs {
            n_embd: args.n,
            n_ff: args.k,
            top_k: args.top_k,
            _pad: 0,
            expert_bytes: args.expert_bytes,
        };
        let (p_hot, p_m1, lut_buf) = if args.dtype == 16 {
            (
                &self.dn_iq2_xxs_cap_hot_5p,
                &self.dn_iq2_xxs_reg_m1_5p,
                &self.iq2xxs_lut_u4_buf,
            )
        } else {
            (
                &self.dn_iq2_xs_cap_hot_5p,
                &self.dn_iq2_xs_reg_m1_5p,
                &self.iq2xs_lut_u4_buf,
            )
        };
        enc.set_compute_pipeline_state(p_hot);
        enc.set_bytes(
            0,
            mem::size_of::<DnCapArgs>() as u64,
            (&dargs as *const DnCapArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(moe_grp), 1024);
        enc.set_buffer(4, Some(moe_grp), 0);
        enc.set_buffer(5, Some(exp_w.0), exp_w.1);
        enc.set_buffer(6, Some(part_out), 0);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(moe_grp, 5120, MTLSize::new(128, 1, 1));

        enc.set_compute_pipeline_state(p_m1);
        enc.set_bytes(
            0,
            mem::size_of::<DnCapArgs>() as u64,
            (&dargs as *const DnCapArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(moe_grp), 3072);
        enc.set_buffer(4, Some(moe_grp), 4096);
        enc.set_buffer(5, Some(exp_w.0), exp_w.1);
        enc.set_buffer(6, Some(part_out), 0);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(moe_grp, 5136, MTLSize::new(128, 1, 1));

        enc.memory_barrier_with_resources(&[part_out]);
        let n_embd = args.n;
        enc.set_compute_pipeline_state(&self.moe_sum8_5o);
        enc.set_bytes(0, 4, (&n_embd as *const u32).cast());
        enc.set_buffer(1, Some(part_out), 0);
        enc.set_buffer(2, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(3, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_embd.div_ceil(256)), u64::from(n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Selects the compiled IQ matvec pipeline for `dtype`.
    #[must_use]
    pub fn mv_pipeline(&self, dtype: DType) -> Option<&ComputePipelineState> {
        match dtype {
            DType::Iq2Xxs => Some(&self.mv_iq2_xxs),
            DType::Iq2Xs => Some(&self.mv_iq2_xs),
            DType::Iq1S => Some(&self.mv_iq1_s),
            DType::Iq1M => Some(&self.mv_iq1_m),
            _ => None,
        }
    }

    /// Encodes a zero-copy IQ matvec dispatch (`expert_id = 0` for 2D tensors).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mv_iq(
        &self,
        enc: &ComputeCommandEncoderRef,
        dtype: DType,
        weights: (&BufferRef, u64),
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        k: u32,
        n: u32,
        expert_id: u32,
        expert_stride_bytes: u64,
        n_tgs: u64,
        threads_per_tg: u64,
    ) -> Result<(), MetalError> {
        let pipe = self
            .mv_pipeline(dtype)
            .ok_or_else(|| MetalError::Compile(format!("unsupported IQ dtype {dtype:?}")))?;
        let args = IqMvArgs {
            k,
            n,
            expert_id,
            expert_stride_bytes_lo: expert_stride_bytes as u32,
            expert_stride_bytes_hi: (expert_stride_bytes >> 32) as u32,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<IqMvArgs>() as u64,
            (&args as *const IqMvArgs).cast(),
        );
        enc.set_buffer(1, Some(weights.0), weights.1);
        enc.set_buffer(2, Some(x.0), x.1);
        enc.set_buffer(3, Some(y.0), y.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
        Ok(())
    }

    /// Encodes deterministic `softmax(n_expert) -> top_k -> normalize`.
    pub fn encode_route_top8(
        &self,
        enc: &ComputeCommandEncoderRef,
        logits: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        n_expert: u32,
        top_k: u32,
    ) {
        let args = MoeRouteArgs {
            n_expert,
            top_k,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_compute_pipeline_state(&self.route_top8);
        enc.set_bytes(
            0,
            mem::size_of::<MoeRouteArgs>() as u64,
            (&args as *const MoeRouteArgs).cast(),
        );
        enc.set_buffer(1, Some(logits.0), logits.1);
        enc.set_buffer(2, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(3, Some(exp_w.0), exp_w.1);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    }

    /// Encodes fused top-K sparse MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.gu_iq2_xxs,
            19 => &self.gu_iq1_s,
            29 => &self.gu_iq1_m,
            _ => &self.gate_up_silu,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes 2D-batched top-K sparse MoE `gate + up + SiLU` (`n_tok` in `grid.y`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        if matches!(args.dtype, 16 | 19 | 29) {
            let pipe = match args.dtype {
                16 => &self.gu_iq2_xxs,
                19 => &self.gu_iq1_s,
                _ => &self.gu_iq1_m,
            };
            assert!(
                threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
                "gu_iq dtype={} tpg {threads_per_tg} > maxTPG {}",
                args.dtype,
                pipe.max_total_threads_per_threadgroup()
            );
            enc.set_compute_pipeline_state(pipe);
            enc.set_bytes(
                0,
                mem::size_of::<MoeGateUpArgs>() as u64,
                (args as *const MoeGateUpArgs).cast(),
            );
            enc.set_buffer(1, Some(w_gate.0), w_gate.1);
            enc.set_buffer(2, Some(w_up.0), w_up.1);
            enc.set_buffer(3, Some(mixed.0), mixed.1);
            enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
            enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
            enc.dispatch_thread_groups(
                MTLSize::new(n_tgs, u64::from(n_tok), 1),
                MTLSize::new(threads_per_tg, 1, 1),
            );
        } else {
            for b in 0..n_tok {
                self.encode_gate_up_silu(
                    enc,
                    args,
                    w_gate,
                    w_up,
                    (mixed.0, mixed.1 + u64::from(b * args.k) * 4),
                    (exp_ids.0, exp_ids.1 + u64::from(b * 16) * 4),
                    (
                        moe_mid.0,
                        moe_mid.1 + u64::from(b * args.top_k * args.n_ff) * 4,
                    ),
                    n_tgs,
                    threads_per_tg,
                );
            }
        }
    }

    /// Encodes inline-routed 2D-batched MoE `route_top8 + gate + up + SiLU` (`n_tok` in `grid.y`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.gu_iq2_xxs_routed,
            19 => &self.gu_iq1_s_routed,
            29 => &self.gu_iq1_m_routed,
            other => panic!("unsupported routed MoE dtype {other}"),
        };
        assert!(
            threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
            "gu_iq_routed dtype={} tpg {threads_per_tg} > maxTPG {}",
            args.dtype,
            pipe.max_total_threads_per_threadgroup()
        );
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes inline-routed constant-cache LUT `IQ1_S`/`IQ1_M` `gate + up + SiLU` (for A/B).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_const_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match args.dtype {
            19 => &self.gu_iq1_s_const,
            29 => &self.gu_iq1_m_const,
            other => panic!("unsupported const-LUT MoE dtype {other}"),
        };
        assert!(
            threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
            "gu_iq_const dtype={} tpg {threads_per_tg} > maxTPG {}",
            args.dtype,
            pipe.max_total_threads_per_threadgroup()
        );
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes compact persistent `128 x 128` expert-grouped MoE `gate + up + SiLU` (`B >= 9`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_grouped_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.gu_iq2_xxs_grp,
            19 => &self.gu_iq1_s_grp,
            29 => &self.gu_iq1_m_grp,
            other => panic!("unsupported grouped MoE dtype {other}"),
        };
        assert!(
            threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
            "gu_iq_grp dtype={} tpg {threads_per_tg} > maxTPG {}",
            args.dtype,
            pipe.max_total_threads_per_threadgroup()
        );
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.set_buffer(5, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes 1D persistent streaming MoE `gate + up + SiLU` (`use_h4` selects FP16 dot variant).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_p1d_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        dtype: u32,
        use_h4: bool,
        args: &MoeGateUpP1dArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match (dtype, use_h4) {
            (16, false) => &self.gu_iq2_xxs_p1d,
            (16, true) => &self.gu_iq2_xxs_p1d_h4,
            (19, false) => &self.gu_iq1_s_p1d,
            (19, true) => &self.gu_iq1_s_p1d_h4,
            (29, false) => &self.gu_iq1_m_p1d,
            (29, true) => &self.gu_iq1_m_p1d_h4,
            other => panic!("unsupported p1d MoE dtype/mode {other:?}"),
        };
        assert!(
            threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
            "gu_iq_p1d dtype={} h4={} tpg {threads_per_tg} > maxTPG {}",
            dtype,
            use_h4,
            pipe.max_total_threads_per_threadgroup()
        );
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpP1dArgs>() as u64,
            (args as *const MoeGateUpP1dArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes exact-FP32 hoisted-`y4` `NR0=4/8` direct 2D-batched MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_nr_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        use_sel: bool,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match (args.dtype, nr0, use_sel) {
            (16, 4, _) => &self.gu_iq2_xxs_nr4,
            (16, 8, _) => &self.gu_iq2_xxs_nr8,
            (19, 4, _) => &self.gu_iq1_s_nr4,
            (19, 8, false) => &self.gu_iq1_s_nr8,
            (19, 8, true) => &self.gu_iq1_s_nr8_sel,
            (29, 4, _) => &self.gu_iq1_m_nr4,
            (29, 8, false) => &self.gu_iq1_m_nr8,
            (29, 8, true) => &self.gu_iq1_m_nr8_sel,
            other => panic!("unsupported gu_nr config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Encodes exact-FP32 hoisted-`y4` `NR0=4/8` inline-routed 2D-batched MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_nr_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        use_sel: bool,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match (args.dtype, nr0, use_sel) {
            (16, 4, _) => &self.gu_iq2_xxs_routed_nr4,
            (16, 8, _) => &self.gu_iq2_xxs_routed_nr8,
            (19, 4, _) => &self.gu_iq1_s_routed_nr4,
            (19, 8, false) => &self.gu_iq1_s_routed_nr8,
            (19, 8, true) => &self.gu_iq1_s_routed_nr8_sel,
            (29, 4, _) => &self.gu_iq1_m_routed_nr4,
            (29, 8, false) => &self.gu_iq1_m_routed_nr8,
            (29, 8, true) => &self.gu_iq1_m_routed_nr8_sel,
            other => panic!("unsupported gu_routed_nr config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Encodes exact-FP32 `NR0=4/8` zero-`I2F` `constant half4` direct MoE GU for `IQ1_S`/`IQ1_M`
    /// (falls back cleanly to `gu_iq2_xxs_nr{4,8}` for `dtype == 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_nr_h4_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        if args.dtype == 16 {
            self.encode_gate_up_silu_nr_batch(
                enc,
                nr0,
                false,
                args,
                w_gate,
                w_up,
                mixed,
                exp_ids,
                moe_mid,
                n_tok,
                n_tgs,
                threads_per_tg,
            );
            return;
        }
        let pipe = match (args.dtype, nr0) {
            (19, 4) => &self.gu_iq1_s_nr4_h4,
            (19, 8) => &self.gu_iq1_s_nr8_h4,
            (29, 4) => &self.gu_iq1_m_nr4_h4,
            (29, 8) => &self.gu_iq1_m_nr8_h4,
            other => panic!("unsupported gu_nr_h4 config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(6, Some(&self.iq1_grid_h4_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4P: Encodes extended `t64` direct MoE GU (`variant`: `"base"`, `"r32"`, `"sel"`, `"t256"`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_t64_ex_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (16, "r32") => (&self.gu_iq2_xxs_t64_r32, 128u64),
            (16, "t256") => (&self.gu_iq2_xxs_t64_t256, 256u64),
            (16, _) => (&self.gu_iq2_xxs_t64, 128u64),
            (19, "r32") => (&self.gu_iq1_s_t64_r32, 128u64),
            (19, "sel") => (&self.gu_iq1_s_t64_sel, 128u64),
            (19, "t256") => (&self.gu_iq1_s_t64_t256, 256u64),
            (19, _) => (&self.gu_iq1_s_t64, 128u64),
            (29, "r32") => (&self.gu_iq1_m_t64_r32, 128u64),
            (29, "sel") => (&self.gu_iq1_m_t64_sel, 128u64),
            (29, "t256") => (&self.gu_iq1_m_t64_t256, 256u64),
            (29, _) => (&self.gu_iq1_m_t64, 128u64),
            other => panic!("unsupported gu_t64_ex {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4P: Encodes extended `t64` inline-routed MoE GU (`variant`: `"base"`, `"r32"`, `"sel"`, `"t256"`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_t64_ex_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (16, "r32") => (&self.gu_iq2_xxs_routed_t64_r32, 128u64),
            (16, "t256") => (&self.gu_iq2_xxs_routed_t64_t256, 256u64),
            (16, _) => (&self.gu_iq2_xxs_routed_t64, 128u64),
            (19, "r32") => (&self.gu_iq1_s_routed_t64_r32, 128u64),
            (19, "sel") => (&self.gu_iq1_s_routed_t64_sel, 128u64),
            (19, "t256") => (&self.gu_iq1_s_routed_t64_t256, 256u64),
            (19, _) => (&self.gu_iq1_s_routed_t64, 128u64),
            (29, "r32") => (&self.gu_iq1_m_routed_t64_r32, 128u64),
            (29, "sel") => (&self.gu_iq1_m_routed_t64_sel, 128u64),
            (29, "t256") => (&self.gu_iq1_m_routed_t64_t256, 256u64),
            (29, _) => (&self.gu_iq1_m_routed_t64, 128u64),
            other => panic!("unsupported gu_routed_t64_ex {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4O: Encodes zero-k-loop hoisted-`y4` 64-thread/row direct MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_t64_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.gu_iq2_xxs_t64,
            19 => &self.gu_iq1_s_t64,
            29 => &self.gu_iq1_m_t64,
            other => panic!("unsupported gu_t64 dtype {other}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Stage 2C-4O: Encodes zero-k-loop hoisted-`y4` 64-thread/row inline-routed MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_t64_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.gu_iq2_xxs_routed_t64,
            19 => &self.gu_iq1_s_routed_t64,
            29 => &self.gu_iq1_m_routed_t64,
            other => panic!("unsupported gu_routed_t64 dtype {other}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Stage 2C-4Q/4R: Zero-LUT-init direct MoE `gate + up + SiLU` for `IQ1_S`/`IQ1_M` (`r16`, `r32`, `t256`, `t64`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_t64_const_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (19, "r16") => (&self.gu_iq1_s_t64_const_r16, 128u64),
            (19, "r32") => (&self.gu_iq1_s_t64_const_r32, 128u64),
            (19, "t256") => (&self.gu_iq1_s_t64_const_t256, 256u64),
            (19, "t64") => (&self.gu_iq1_s_t64_const_t64, 64u64),
            (29, "r16") => (&self.gu_iq1_m_t64_const_r16, 128u64),
            (29, "r32") => (&self.gu_iq1_m_t64_const_r32, 128u64),
            (29, "t256") => (&self.gu_iq1_m_t64_const_t256, 256u64),
            (29, "t64") => (&self.gu_iq1_m_t64_const_t64, 64u64),
            other => panic!("unsupported gu_t64_const (dtype, variant) {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(6, Some(&self.iq1_grid_h4_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4Q: Zero-LUT-init inline-routed MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_t64_const_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (19, "r16") => (&self.gu_iq1_s_routed_t64_const_r16, 128u64),
            (19, "r32") => (&self.gu_iq1_s_routed_t64_const_r32, 128u64),
            (19, "t256") => (&self.gu_iq1_s_routed_t64_const_t256, 256u64),
            (19, "t64") => (&self.gu_iq1_s_routed_t64_const_t64, 64u64),
            (29, "r16") => (&self.gu_iq1_m_routed_t64_const_r16, 128u64),
            (29, "r32") => (&self.gu_iq1_m_routed_t64_const_r32, 128u64),
            (29, "t256") => (&self.gu_iq1_m_routed_t64_const_t256, 256u64),
            (29, "t64") => (&self.gu_iq1_m_routed_t64_const_t64, 64u64),
            other => panic!("unsupported gu_routed_t64_const (dtype, variant) {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.set_buffer(8, Some(&self.iq1_grid_h4_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4O: Encodes 32-row/TG 2D-batched sparse MoE `down + weighted sum + EVFM merge`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_r32_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, lut_buf) = match args.dtype {
            16 if n_tok == 4 || n_tok >= 17 => {
                (&self.dn_iq2_xxs_pre_r64, Some(&self.iq2xxs_lut_u4_buf))
            }
            16 => (&self.dn_iq2_xxs_pre_r32, Some(&self.iq2xxs_lut_u4_buf)),
            17 if n_tok == 4 || n_tok >= 17 => {
                (&self.dn_iq2_xs_pre_r64, Some(&self.iq2xs_lut_u4_buf))
            }
            17 => (&self.dn_iq2_xs_pre_r32_ilp2, Some(&self.iq2xs_lut_u4_buf)),
            _ => {
                self.encode_down_merge_batch(
                    enc, args, w_down, moe_mid, exp_ids, exp_w, shexp_in, blk_out, n_tok, n_tgs,
                    128,
                );
                return;
            }
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(4, Some(exp_w.0), exp_w.1);
        enc.set_buffer(5, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(6, Some(blk_out.0), blk_out.1);
        if let Some(lut) = lut_buf {
            enc.set_buffer(7, Some(lut), 0);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Encodes exact-FP32 `NR0=4/8` zero-`I2F` `constant half4` inline-routed MoE GU for `IQ1_S`/`IQ1_M`
    /// (falls back cleanly to `gu_iq2_xxs_routed_nr{4,8}` for `dtype == 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_nr_h4_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        if args.dtype == 16 {
            self.encode_gate_up_silu_routed_nr_batch(
                enc,
                nr0,
                false,
                args,
                w_gate,
                w_up,
                mixed,
                router_logits,
                exp_ids_out,
                exp_w_out,
                moe_mid_out,
                n_tok,
                n_tgs,
                threads_per_tg,
            );
            return;
        }
        let pipe = match (args.dtype, nr0) {
            (19, 4) => &self.gu_iq1_s_routed_nr4_h4,
            (19, 8) => &self.gu_iq1_s_routed_nr8_h4,
            (29, 4) => &self.gu_iq1_m_routed_nr4_h4,
            (29, 8) => &self.gu_iq1_m_routed_nr8_h4,
            other => panic!("unsupported gu_routed_nr_h4 config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.set_buffer(8, Some(&self.iq1_grid_h4_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4S: Zero-SRAM algebraic-`KSIGNS` direct `IQ2_XXS` MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_iq2_algsgn_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg, use_pre) = match variant {
            "h4_r16" => (&self.gu_iq2_xxs_t64_h4_algsgn_r16, 128u64, false),
            "h4_r32" => (&self.gu_iq2_xxs_t64_h4_algsgn_r32, 128u64, false),
            "h4_t256" => (&self.gu_iq2_xxs_t64_h4_algsgn_t256, 256u64, false),
            "h4_t64" => (&self.gu_iq2_xxs_t64_h4_algsgn_t64, 64u64, false),
            "p81h_r16" => (&self.gu_iq2_xxs_t64_p81h_r16, 128u64, false),
            "p81h_r32" => (&self.gu_iq2_xxs_t64_p81h_r32, 128u64, false),
            "p81h_t256" => (&self.gu_iq2_xxs_t64_p81h_t256, 256u64, false),
            "p81h_spipe_r16" => (&self.gu_iq2_xxs_p81h_spipe_r16, 128u64, false),
            "p81h_spipe_r32" => (&self.gu_iq2_xxs_p81h_spipe_r32, 128u64, false),
            "pre_sp_r16" => (&self.gu_iq2_xxs_pre_sp_r16, 128u64, true),
            "pre_i2_r16" => (&self.gu_iq2_xxs_pre_i2_r16, 128u64, true),
            "pre_sp_r32" => (&self.gu_iq2_xxs_pre_sp_r32, 128u64, true),
            "pre_i2_r32" => (&self.gu_iq2_xxs_pre_i2_r32, 128u64, true),
            other => panic!("unsupported gu_iq2_algsgn variant {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        if use_pre {
            enc.set_buffer(6, Some(&self.iq2xxs_lut_u4_buf), 0);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4S: Zero-SRAM algebraic-`KSIGNS` routed `IQ2_XXS` MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_iq2_algsgn_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg, use_pre) = match variant {
            "h4_r16" => (&self.gu_iq2_xxs_routed_t64_h4_algsgn_r16, 128u64, false),
            "h4_r32" => (&self.gu_iq2_xxs_routed_t64_h4_algsgn_r32, 128u64, false),
            "h4_t256" => (&self.gu_iq2_xxs_routed_t64_h4_algsgn_t256, 256u64, false),
            "h4_t64" => (&self.gu_iq2_xxs_routed_t64_h4_algsgn_t64, 64u64, false),
            "p81h_r16" => (&self.gu_iq2_xxs_routed_t64_p81h_r16, 128u64, false),
            "p81h_r32" => (&self.gu_iq2_xxs_routed_t64_p81h_r32, 128u64, false),
            "p81h_t256" => (&self.gu_iq2_xxs_routed_t64_p81h_t256, 256u64, false),
            "p81h_spipe_r16" => (&self.gu_iq2_xxs_routed_p81h_spipe_r16, 128u64, false),
            "p81h_spipe_r32" => (&self.gu_iq2_xxs_routed_p81h_spipe_r32, 128u64, false),
            "pre_sp_r16" => (&self.gu_iq2_xxs_routed_pre_sp_r16, 128u64, true),
            "pre_i2_r16" => (&self.gu_iq2_xxs_routed_pre_i2_r16, 128u64, true),
            "pre_sp_r32" => (&self.gu_iq2_xxs_routed_pre_sp_r32, 128u64, true),
            "pre_i2_r32" => (&self.gu_iq2_xxs_routed_pre_i2_r32, 128u64, true),
            other => panic!("unsupported gu_routed_iq2_algsgn variant {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        if use_pre {
            enc.set_buffer(8, Some(&self.iq2xxs_lut_u4_buf), 0);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4S: Zero-SRAM algebraic-`KSIGNS` MoE `down + weighted sum + EVFM merge`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_algsgn_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let pipe = match (args.dtype, variant) {
            (16, "h4_r16") => &self.dn_iq2_xxs_h4_algsgn_r16,
            (16, "h4_r32") => &self.dn_iq2_xxs_h4_algsgn_r32,
            (16, "h4_r64") => &self.dn_iq2_xxs_h4_algsgn_r64,
            (17, "h4_r16") => &self.dn_iq2_xs_h4_algsgn_r16,
            (17, "h4_r32") => &self.dn_iq2_xs_h4_algsgn_r32,
            (17, "h4_r64") => &self.dn_iq2_xs_h4_algsgn_r64,
            other => panic!("unsupported dn_algsgn (dtype, variant) {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(4, Some(exp_w.0), exp_w.1);
        enc.set_buffer(5, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(6, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(128, 1, 1),
        );
    }

    /// Stage 2C-4T: 4 KiB 2-bit `IQ1S_GRID_B01` direct `IQ1_S`/`IQ1_M` MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_iq1_b01_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (19, "tg_b01_exact_r16") => (&self.gu_iq1_s_tg_b01_exact_r16, 128u64),
            (19, "tg_b01_exact_r32") => (&self.gu_iq1_s_tg_b01_exact_r32, 128u64),
            (19, "tg_b01_exact_t256") => (&self.gu_iq1_s_tg_b01_exact_t256, 256u64),
            (19, "tg_b01_exact_t64") => (&self.gu_iq1_s_tg_b01_exact_t64, 64u64),
            (29, "tg_b01_exact_r16") => (&self.gu_iq1_m_tg_b01_exact_r16, 128u64),
            (29, "tg_b01_exact_r32") => (&self.gu_iq1_m_tg_b01_exact_r32, 128u64),
            (29, "tg_b01_exact_t256") => (&self.gu_iq1_m_tg_b01_exact_t256, 256u64),
            (29, "tg_b01_exact_t64") => (&self.gu_iq1_m_tg_b01_exact_t64, 64u64),
            (19, "p81h_r16") => (&self.gu_iq1_s_p81h_r16, 128u64),
            (19, "p81h_r32") => (&self.gu_iq1_s_p81h_r32, 128u64),
            (19, "p81h_t256") => (&self.gu_iq1_s_p81h_t256, 256u64),
            (29, "p81h_r16") => (&self.gu_iq1_m_p81h_r16, 128u64),
            (29, "p81h_r32") => (&self.gu_iq1_m_p81h_r32, 128u64),
            (29, "p81h_t256") => (&self.gu_iq1_m_p81h_t256, 256u64),
            (19, "p81h_pipe_t256") => (&self.gu_iq1_s_p81h_pipe_t256, 256u64),
            (19, "p81h_i2_r16") => (&self.gu_iq1_s_p81h_i2_r16, 128u64),
            (19, "p81h_i2_r32") => (&self.gu_iq1_s_p81h_i2_r32, 128u64),
            (29, "p81h_i2_t256") => (&self.gu_iq1_m_p81h_i2_t256, 256u64),
            (29, "p81h_i2_r32") => (&self.gu_iq1_m_p81h_i2_r32, 128u64),
            (29, "p81h_qpipe_r16") => (&self.gu_iq1_m_p81h_qpipe_r16, 128u64),
            (29, "p81h_qpipe_r32") => (&self.gu_iq1_m_p81h_qpipe_r32, 128u64),
            other => panic!("unsupported gu_iq1_b01 (dtype, variant) {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Stage 2C-4T: 4 KiB 2-bit `IQ1S_GRID_B01` routed `IQ1_S`/`IQ1_M` MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_routed_iq1_b01_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        variant: &str,
        args: &MoeGateUpRoutedArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_mid_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
    ) {
        let (pipe, tpg) = match (args.dtype, variant) {
            (19, "tg_b01_exact_r16") => (&self.gu_iq1_s_routed_tg_b01_exact_r16, 128u64),
            (19, "tg_b01_exact_r32") => (&self.gu_iq1_s_routed_tg_b01_exact_r32, 128u64),
            (19, "tg_b01_exact_t256") => (&self.gu_iq1_s_routed_tg_b01_exact_t256, 256u64),
            (19, "tg_b01_exact_t64") => (&self.gu_iq1_s_routed_tg_b01_exact_t64, 64u64),
            (29, "tg_b01_exact_r16") => (&self.gu_iq1_m_routed_tg_b01_exact_r16, 128u64),
            (29, "tg_b01_exact_r32") => (&self.gu_iq1_m_routed_tg_b01_exact_r32, 128u64),
            (29, "tg_b01_exact_t256") => (&self.gu_iq1_m_routed_tg_b01_exact_t256, 256u64),
            (29, "tg_b01_exact_t64") => (&self.gu_iq1_m_routed_tg_b01_exact_t64, 64u64),
            (19, "p81h_r16") => (&self.gu_iq1_s_routed_p81h_r16, 128u64),
            (19, "p81h_r32") => (&self.gu_iq1_s_routed_p81h_r32, 128u64),
            (19, "p81h_t256") => (&self.gu_iq1_s_routed_p81h_t256, 256u64),
            (29, "p81h_r16") => (&self.gu_iq1_m_routed_p81h_r16, 128u64),
            (29, "p81h_r32") => (&self.gu_iq1_m_routed_p81h_r32, 128u64),
            (29, "p81h_t256") => (&self.gu_iq1_m_routed_p81h_t256, 256u64),
            (19, "p81h_pipe_t256") => (&self.gu_iq1_s_routed_p81h_pipe_t256, 256u64),
            (19, "p81h_i2_r16") => (&self.gu_iq1_s_routed_p81h_i2_r16, 128u64),
            (19, "p81h_i2_r32") => (&self.gu_iq1_s_routed_p81h_i2_r32, 128u64),
            (29, "p81h_i2_t256") => (&self.gu_iq1_m_routed_p81h_i2_t256, 256u64),
            (29, "p81h_i2_r32") => (&self.gu_iq1_m_routed_p81h_i2_r32, 128u64),
            (29, "p81h_qpipe_r16") => (&self.gu_iq1_m_routed_p81h_qpipe_r16, 128u64),
            (29, "p81h_qpipe_r32") => (&self.gu_iq1_m_routed_p81h_qpipe_r32, 128u64),
            other => panic!("unsupported gu_routed_iq1_b01 (dtype, variant) {other:?}"),
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpRoutedArgs>() as u64,
            (args as *const MoeGateUpRoutedArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(router_logits.0), router_logits.1);
        enc.set_buffer(5, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(6, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(7, Some(moe_mid_out.0), moe_mid_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, u64::from(n_tok), 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Encodes fused top-K sparse MoE `down + weighted sum + EVFM merge`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match args.dtype {
            16 => &self.dn_iq2_xxs,
            17 => &self.dn_iq2_xs,
            _ => &self.down_merge,
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(4, Some(exp_w.0), exp_w.1);
        enc.set_buffer(5, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(6, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs, 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes 2D-batched top-K sparse MoE `down + weighted sum + EVFM merge` (`n_tok` in `grid.y`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        if args.dtype == 16 || args.dtype == 17 {
            let pipe = if args.dtype == 16 {
                &self.dn_iq2_xxs
            } else {
                &self.dn_iq2_xs
            };
            assert!(
                threads_per_tg <= pipe.max_total_threads_per_threadgroup(),
                "dn_iq2 tpg {threads_per_tg} > maxTPG {}",
                pipe.max_total_threads_per_threadgroup()
            );
            enc.set_compute_pipeline_state(pipe);
            enc.set_bytes(
                0,
                mem::size_of::<MoeDownMergeArgs>() as u64,
                (args as *const MoeDownMergeArgs).cast(),
            );
            enc.set_buffer(1, Some(w_down.0), w_down.1);
            enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
            enc.set_buffer(3, Some(exp_ids.0), exp_ids.1);
            enc.set_buffer(4, Some(exp_w.0), exp_w.1);
            enc.set_buffer(5, Some(shexp_in.0), shexp_in.1);
            enc.set_buffer(6, Some(blk_out.0), blk_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(n_tgs, u64::from(n_tok), 1),
                MTLSize::new(threads_per_tg, 1, 1),
            );
        } else {
            for b in 0..n_tok {
                let bo_off = u64::from(b * args.n) * 4;
                self.encode_down_merge(
                    enc,
                    args,
                    w_down,
                    (
                        moe_mid.0,
                        moe_mid.1 + u64::from(b * args.top_k * args.k) * 4,
                    ),
                    (exp_ids.0, exp_ids.1 + u64::from(b * 16) * 4),
                    (exp_w.0, exp_w.1 + u64::from(b * 16) * 4),
                    (shexp_in.0, shexp_in.1 + bo_off),
                    (blk_out.0, blk_out.1 + bo_off),
                    n_tgs,
                    threads_per_tg,
                );
            }
        }
    }

    /// Encodes deterministic atomic-free expert-grouping sort (`1 TG x 256 threads`).
    pub fn encode_moe_group_sort(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGroupSortArgs,
        exp_ids: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
    ) {
        assert!(args.n_tok * args.top_k <= 256);
        assert!(args.n_expert <= 256);
        enc.set_compute_pipeline_state(&self.moe_group_sort);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGroupSortArgs>() as u64,
            (args as *const MoeGroupSortArgs).cast(),
        );
        enc.set_buffer(1, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(2, Some(moe_grp.0), moe_grp.1);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes fused parallel top-8 router + deterministic atomic-free group sort (`1 TG x 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_route_and_group_sort_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeRouteGroupArgs,
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
    ) {
        assert!(args.n_tok * args.top_k <= 256);
        assert!(args.n_expert <= 256);
        enc.set_compute_pipeline_state(&self.moe_route_and_group_sort_batch);
        enc.set_bytes(
            0,
            mem::size_of::<MoeRouteGroupArgs>() as u64,
            (args as *const MoeRouteGroupArgs).cast(),
        );
        enc.set_buffer(1, Some(router_logits.0), router_logits.1);
        enc.set_buffer(2, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(3, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes fused parallel top-8 router + deterministic flat-tile sort (`moe_grp` >= `2048 * 4B`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_route_and_tile_sort_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeRouteGroupArgs,
        router_logits: (&BufferRef, u64),
        exp_ids_out: (&BufferRef, u64),
        exp_w_out: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
    ) {
        assert!(args.n_tok * args.top_k <= 256);
        assert!(args.n_expert <= 256);
        enc.set_compute_pipeline_state(&self.moe_route_and_tile_sort_batch);
        enc.set_bytes(
            0,
            mem::size_of::<MoeRouteGroupArgs>() as u64,
            (args as *const MoeRouteGroupArgs).cast(),
        );
        enc.set_buffer(1, Some(router_logits.0), router_logits.1);
        enc.set_buffer(2, Some(exp_ids_out.0), exp_ids_out.1);
        enc.set_buffer(3, Some(exp_w_out.0), exp_w_out.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes flat-tile pre-unpacked exact-FP32 `NR0=4/8` MoE `gate + up + SiLU` (`grp3`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_grp3_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match (args.dtype, nr0) {
            (16, 4) => &self.gu_iq2_xxs_grp3_nr4,
            (16, 8) => &self.gu_iq2_xxs_grp3_nr8,
            (19, 4) => &self.gu_iq1_s_grp3_nr4,
            (19, 8) => &self.gu_iq1_s_grp3_nr8,
            (29, 4) => &self.gu_iq1_m_grp3_nr4,
            (29, 8) => &self.gu_iq1_m_grp3_nr8,
            other => panic!("unsupported gu_grp3 config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(tpg, 1, 1));
    }

    /// Encodes low-register exact-FP32 grouped `NR0=4/8` MoE `gate + up + SiLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_grp2_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        nr0: u32,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tgs: u64,
        threads_per_tg: u64,
    ) {
        let pipe = match (args.dtype, nr0) {
            (16, 4) => &self.gu_iq2_xxs_grp2_nr4,
            (16, 8) => &self.gu_iq2_xxs_grp2_nr8,
            (19, 4) => &self.gu_iq1_s_grp2_nr4,
            (19, 8) => &self.gu_iq1_s_grp2_nr8,
            (29, 4) => &self.gu_iq1_m_grp2_nr4,
            (29, 8) => &self.gu_iq1_m_grp2_nr8,
            other => panic!("unsupported gu_grp2 config {other:?}"),
        };
        let tpg = threads_per_tg.min(pipe.max_total_threads_per_threadgroup());
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(tpg, 1, 1));
    }

    /// Encodes expert-grouped `IQ2_XXS` `gate + up + SiLU` (`grid.y = min(n_tok * top_k, 256)`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_iq2_xxs_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        n_tok: u32,
        n_tgs_x: u64,
        threads_per_tg: u64,
    ) {
        assert_eq!(args.dtype, 16);
        assert!(
            threads_per_tg <= self.gu_iq2_xxs_grouped.max_total_threads_per_threadgroup(),
            "gu_iq2_xxs_grouped tpg {threads_per_tg} > maxTPG {}",
            self.gu_iq2_xxs_grouped.max_total_threads_per_threadgroup()
        );
        let max_active = u64::from((n_tok * args.top_k).min(256));
        enc.set_compute_pipeline_state(&self.gu_iq2_xxs_grouped);
        enc.set_bytes(
            0,
            mem::size_of::<MoeGateUpArgs>() as u64,
            (args as *const MoeGateUpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed.0), mixed.1);
        enc.set_buffer(4, Some(moe_grp.0), moe_grp.1);
        enc.set_buffer(5, Some(moe_mid.0), moe_mid.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, max_active, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes expert-grouped `IQ2_XXS` `down` writing per-`(tok, slot)` partial vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_iq2_xxs_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        moe_grp: (&BufferRef, u64),
        moe_dn_part: (&BufferRef, u64),
        n_tok: u32,
        n_tgs_x: u64,
        threads_per_tg: u64,
    ) {
        assert_eq!(args.dtype, 16);
        assert!(
            threads_per_tg <= self.dn_iq2_xxs_grouped.max_total_threads_per_threadgroup(),
            "dn_iq2_xxs_grouped tpg {threads_per_tg} > maxTPG {}",
            self.dn_iq2_xxs_grouped.max_total_threads_per_threadgroup()
        );
        let max_active = u64::from((n_tok * args.top_k).min(256));
        enc.set_compute_pipeline_state(&self.dn_iq2_xxs_grouped);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(moe_grp.0), moe_grp.1);
        enc.set_buffer(4, Some(moe_dn_part.0), moe_dn_part.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, max_active, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes deterministic binary-tree reduction of grouped MoE down partials + optional shexp add.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_reduce_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        moe_dn_part: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
    ) {
        assert_eq!(args.top_k, 8);
        enc.set_compute_pipeline_state(&self.dn_reduce_add);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(moe_dn_part.0), moe_dn_part.1);
        enc.set_buffer(2, Some(exp_w.0), exp_w.1);
        enc.set_buffer(3, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(4, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n.div_ceil(256)), u64::from(n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes one spill-free persistent dense-core + top-8 router step (or final `HC_POST`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_persistent_layer_pre_moe(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PersistentLayerStepArgs,
        descs: (&BufferRef, u64),
        weights: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        ssm_state: (&BufferRef, u64),
        bar_state: (&BufferRef, u64),
        threads_per_tg: u64,
    ) {
        enc.set_compute_pipeline_state(&self.persistent_layer_pre_moe);
        enc.set_bytes(
            0,
            mem::size_of::<PersistentLayerStepArgs>() as u64,
            (args as *const PersistentLayerStepArgs).cast(),
        );
        enc.set_buffer(1, Some(descs.0), descs.1);
        enc.set_buffer(2, Some(weights.0), weights.1);
        enc.set_buffer(3, Some(scratch.0), scratch.1);
        enc.set_buffer(4, Some(conv_in.0), conv_in.1);
        enc.set_buffer(5, Some(conv_out.0), conv_out.1);
        enc.set_buffer(6, Some(ssm_state.0), ssm_state.1);
        enc.set_buffer(7, Some(bar_state.0), bar_state.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_tgs), 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }

    /// Encodes the full 40L spill-free persistent-core + sparse MoE + `lm_head` decode graph
    /// inside a single `ComputeCommandEncoder` (3 dispatches/layer + final `HC_POST` + `lm_head`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_moe_decode(
        &self,
        enc: &ComputeCommandEncoderRef,
        mega: &crate::MegaPipelines,
        layer_descs: &[PersistentMoeLayerDesc],
        descs_buf: (&BufferRef, u64),
        weights: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        ssm_state: (&BufferRef, u64),
        bar_state: (&BufferRef, u64),
        logits_out: (&BufferRef, u64),
        output_weight_off: u64,
        n_expert: u32,
        top_k: u32,
        rms_eps: f32,
        pre_moe_tpg: u64,
    ) {
        let scratch_buf = scratch.0;
        let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64 + scratch.1;
        let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64 + scratch.1;
        let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64 + scratch.1;
        let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64 + scratch.1;
        let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64 + scratch.1;

        for (il, desc) in layer_descs.iter().enumerate() {
            let step = PersistentLayerStepArgs {
                layer_idx: il as u32,
                n_tgs: 32,
                n_expert,
                top_k,
                do_prev_ffn_hc_post: u32::from(il > 0),
                finalize_only: 0,
                rms_eps,
                phase_mode: PHASE_FULL_LAYER,
            };
            self.encode_persistent_layer_pre_moe(
                enc,
                &step,
                descs_buf,
                weights,
                scratch,
                conv_in,
                conv_out,
                ssm_state,
                bar_state,
                pre_moe_tpg,
            );
            enc.memory_barrier_with_resources(&[scratch_buf]);

            let gu_args = MoeGateUpArgs {
                k: 2048,
                n_ff: desc.n_ff_exp,
                top_k,
                dtype: desc.moe_gate_dtype,
                expert_bytes: desc.moe_gate_exp_bytes,
            };
            self.encode_gate_up_silu(
                enc,
                &gu_args,
                (weights.0, weights.1 + desc.ffn_gate_exps_off),
                (weights.0, weights.1 + desc.ffn_up_exps_off),
                (scratch_buf, off_mixed),
                (scratch_buf, off_exp_ids),
                (scratch_buf, off_moe_mid),
                32,
                512,
            );
            enc.memory_barrier_with_resources(&[scratch_buf]);

            let dn_args = MoeDownMergeArgs {
                k: desc.n_ff_exp,
                n: 2048,
                top_k,
                dtype: desc.moe_down_dtype,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: desc.moe_down_exp_bytes,
            };
            self.encode_down_merge(
                enc,
                &dn_args,
                (weights.0, weights.1 + desc.ffn_down_exps_off),
                (scratch_buf, off_moe_mid),
                (scratch_buf, off_exp_ids),
                (scratch_buf, off_exp_w),
                (scratch_buf, off_blk_out),
                (scratch_buf, off_blk_out),
                64,
                256,
            );
            enc.memory_barrier_with_resources(&[scratch_buf]);
        }

        let fin = PersistentLayerStepArgs {
            layer_idx: (layer_descs.len() - 1) as u32,
            n_tgs: 32,
            n_expert,
            top_k,
            do_prev_ffn_hc_post: 1,
            finalize_only: 1,
            rms_eps,
            phase_mode: PHASE_FULL_LAYER,
        };
        self.encode_persistent_layer_pre_moe(
            enc,
            &fin,
            descs_buf,
            weights,
            scratch,
            conv_in,
            conv_out,
            ssm_state,
            bar_state,
            pre_moe_tpg,
        );
        enc.memory_barrier_with_resources(&[scratch_buf]);

        mega.encode_mv_q5_k(
            enc,
            (weights.0, weights.1 + output_weight_off),
            (scratch_buf, off_mixed),
            logits_out,
            2048,
            248_320,
            true,
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::EvonMetalContext;
    use evon_core::{
        matvec_iq1_m_ref, matvec_iq1_s_ref, matvec_iq2_xs_ref, matvec_iq2_xxs_ref,
        moe_layer_ffn_ref, moe_route_top8_ref,
    };
    use metal::MTLResourceOptions;

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
            .fold(0.0f32, f32::max)
    }

    fn make_iq_matrix(dtype: DType, k: usize, n: usize, seed: u32) -> Vec<u8> {
        let bb = dtype.block_bytes().unwrap();
        let nb = k / 256;
        let mut out = vec![0u8; n * nb * bb];
        let mut s = seed;
        let mut next_u8 = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        };
        for r in 0..n {
            for ib in 0..nb {
                let blk = &mut out[(r * nb + ib) * bb..(r * nb + ib + 1) * bb];
                for byte in blk.iter_mut() {
                    *byte = next_u8();
                }
                match dtype {
                    DType::Iq2Xxs | DType::Iq2Xs | DType::Iq1S => {
                        // Safe moderate f16 scale = 0.25 (0x3400)
                        blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                    }
                    DType::Iq1M => {
                        // Assemble f16 scale = 0.25 (0x3400) into top nibbles of sc[0..4]
                        for i in 0..4 {
                            let nib = (0x3400u16 >> (i * 4)) & 0xF;
                            let lo = u16::from(next_u8()) & 0x0FFF;
                            let w = lo | (nib << 12);
                            blk[48 + i * 2..50 + i * 2].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        out
    }

    fn run_mv(
        ctx: &EvonMetalContext,
        dtype: DType,
        w: &[u8],
        x: &[f32],
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let opts = MTLResourceOptions::StorageModeShared;
        let bw = ctx
            .device()
            .new_buffer_with_data(w.as_ptr().cast(), w.len() as u64, opts);
        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let by = ctx.device().new_buffer((n * 4) as u64, opts);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.moe()
            .encode_mv_iq(
                enc,
                dtype,
                (&bw, 0),
                (&bx, 0),
                (&by, 0),
                k as u32,
                n as u32,
                0,
                0,
                16,
                256,
            )
            .unwrap();
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        // SAFETY: Command buffer finished; buffer holds `n` f32 values.
        unsafe { std::slice::from_raw_parts(by.contents().cast::<f32>(), n).to_vec() }
    }

    #[test]
    fn moe_iq_synthetic_gpu_cpu_parity() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };

        let x_2048: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.017).sin() * 0.3).collect();
        let x_512: Vec<f32> = (0..512).map(|i| (i as f32 * 0.029).cos() * 0.3).collect();

        for &(dtype, seed) in &[
            (DType::Iq2Xxs, 1u32),
            (DType::Iq2Xs, 2u32),
            (DType::Iq1S, 3u32),
            (DType::Iq1M, 4u32),
        ] {
            for &(k, n, x) in &[(2048usize, 64usize, &x_2048[..]), (512, 64, &x_512[..])] {
                let w = make_iq_matrix(dtype, k, n, seed + k as u32);
                let cpu = match dtype {
                    DType::Iq2Xxs => matvec_iq2_xxs_ref(&w, x, k, n).unwrap(),
                    DType::Iq2Xs => matvec_iq2_xs_ref(&w, x, k, n).unwrap(),
                    DType::Iq1S => matvec_iq1_s_ref(&w, x, k, n).unwrap(),
                    DType::Iq1M => matvec_iq1_m_ref(&w, x, k, n).unwrap(),
                    _ => unreachable!(),
                };
                let gpu = run_mv(&ctx, dtype, &w, x, k, n);
                let err = max_rel(&cpu, &gpu);
                assert!(
                    cpu.iter().any(|v| v.abs() > 1e-3),
                    "synthetic {dtype:?} K={k} unexpectedly near-zero"
                );
                assert!(err < 1e-4, "{dtype:?} K={k} N={n} max_rel={err:.3e}");
            }
        }

        // Route top-8 parity
        let logits: Vec<f32> = (0..256).map(|i| ((i as f32 * 0.37).sin()) * 3.0).collect();
        let (cpu_ids, cpu_w) = moe_route_top8_ref(&logits, 8).unwrap();
        let opts = MTLResourceOptions::StorageModeShared;
        let bl = ctx
            .device()
            .new_buffer_with_data(logits.as_ptr().cast(), (256 * 4) as u64, opts);
        let bi = ctx.device().new_buffer(32, opts);
        let bw = ctx.device().new_buffer(32, opts);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.moe()
            .encode_route_top8(enc, (&bl, 0), (&bi, 0), (&bw, 0), 256, 8);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let gpu_ids: Vec<usize> = unsafe {
            std::slice::from_raw_parts(bi.contents().cast::<u32>(), 8)
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let gpu_w = unsafe { std::slice::from_raw_parts(bw.contents().cast::<f32>(), 8).to_vec() };
        assert_eq!(cpu_ids, gpu_ids);
        assert!(max_rel(&cpu_w, &gpu_w) < 1e-5);

        // Smoke full moe_layer_ffn_ref on small synthetic layer
        let n_embd = 256;
        let n_ff = 256;
        let n_exp = 16;
        let x_s: Vec<f32> = (0..n_embd).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        let wr = vec![0.05f32; n_embd * n_exp];
        let wsg = vec![0.0f32; n_embd];
        let q8 = vec![0u8; n_ff * (n_embd / 32) * 34];
        let wg = make_iq_matrix(DType::Iq2Xxs, n_embd, n_ff * n_exp, 11);
        let wu = make_iq_matrix(DType::Iq2Xxs, n_embd, n_ff * n_exp, 12);
        let wd = make_iq_matrix(DType::Iq2Xs, n_ff, n_embd * n_exp, 13);
        let out = moe_layer_ffn_ref(
            &x_s,
            &wr,
            &wsg,
            &q8,
            &q8,
            &q8,
            DType::Iq2Xxs,
            &wg,
            &wu,
            DType::Iq2Xs,
            &wd,
            n_embd,
            n_exp,
            8,
            n_ff,
            n_ff,
        )
        .unwrap();
        assert_eq!(out.len(), n_embd);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn moe_gu_iq_2d_batch_matches_single_token() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 64usize;
        let top_k = 8usize;
        let n_exp = 16usize;
        let n_tok = 3usize;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| (i as f32 * 0.013).sin() * 0.25)
            .collect();
        let mut exp_ids = vec![0u32; n_tok * 16];
        for b in 0..n_tok {
            for s in 0..top_k {
                exp_ids[b * 16 + s] = ((b * 5 + s * 3) % n_exp) as u32;
            }
        }
        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let bi = ctx.device().new_buffer_with_data(
            exp_ids.as_ptr().cast(),
            (exp_ids.len() * 4) as u64,
            opts,
        );

        for &(dtype, dt_id, seed) in &[
            (DType::Iq2Xxs, 16u32, 101u32),
            (DType::Iq1S, 19u32, 202u32),
            (DType::Iq1M, 29u32, 303u32),
        ] {
            let exp_bytes = (n_ff * (k / 256) * dtype.block_bytes().unwrap()) as u64;
            let wg = make_iq_matrix(dtype, k, n_ff * n_exp, seed);
            let wu = make_iq_matrix(dtype, k, n_ff * n_exp, seed + 17);
            let bwg = ctx
                .device()
                .new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = ctx
                .device()
                .new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let bmid_batch = ctx
                .device()
                .new_buffer((n_tok * top_k * n_ff * 4) as u64, opts);
            let bmid_single = ctx.device().new_buffer((top_k * n_ff * 4) as u64, opts);
            let args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes,
            };

            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            ctx.moe().encode_gate_up_silu_batch(
                enc,
                &args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi, 0),
                (&bmid_batch, 0),
                n_tok as u32,
                64,
                256,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let batch_out = unsafe {
                std::slice::from_raw_parts(
                    bmid_batch.contents().cast::<f32>(),
                    n_tok * top_k * n_ff,
                )
                .to_vec()
            };

            for b in 0..n_tok {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                ctx.moe().encode_gate_up_silu(
                    enc,
                    &args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, (b * k * 4) as u64),
                    (&bi, (b * 16 * 4) as u64),
                    (&bmid_single, 0),
                    64,
                    256,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let single_out = unsafe {
                    std::slice::from_raw_parts(bmid_single.contents().cast::<f32>(), top_k * n_ff)
                        .to_vec()
                };
                let slice = &batch_out[b * top_k * n_ff..(b + 1) * top_k * n_ff];
                assert_eq!(
                    slice,
                    &single_out[..],
                    "2D batch mismatch for {dtype:?} tok={b}"
                );
            }
        }
    }

    #[test]
    fn moe_gu_grouped_and_routed_match_direct_all_dtypes() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 64usize;
        let top_k = 8usize;
        let n_exp = 16usize;
        let n_tok = 16usize;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| (i as f32 * 0.011).sin() * 0.25)
            .collect();
        // Deterministic router logits producing duplicate active experts across 16 tokens.
        let logits: Vec<f32> = (0..n_tok * n_exp)
            .map(|i| ((i as f32 * 0.43).sin() + ((i / n_exp) as f32 * 0.17).cos()) * 2.5)
            .collect();

        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let blog = ctx.device().new_buffer_with_data(
            logits.as_ptr().cast(),
            (logits.len() * 4) as u64,
            opts,
        );
        let bi_ref = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_ref = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bi_rtd = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_rtd = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bgrp = ctx.device().new_buffer(1280 * 4, opts);

        // Compute reference top-8 routing per token + group sort
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for b in 0..n_tok {
            ctx.moe().encode_route_top8(
                enc,
                (&blog, (b * n_exp * 4) as u64),
                (&bi_ref, (b * 16 * 4) as u64),
                (&bw_ref, (b * 16 * 4) as u64),
                n_exp as u32,
                top_k as u32,
            );
        }
        enc.memory_barrier_with_resources(&[&bi_ref]);
        ctx.moe().encode_moe_group_sort(
            enc,
            &MoeGroupSortArgs {
                n_tok: n_tok as u32,
                top_k: top_k as u32,
                n_expert: n_exp as u32,
                _pad: 0,
            },
            (&bi_ref, 0),
            (&bgrp, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let ids_ref =
            unsafe { std::slice::from_raw_parts(bi_ref.contents().cast::<u32>(), n_tok * 16) };
        let w_ref =
            unsafe { std::slice::from_raw_parts(bw_ref.contents().cast::<f32>(), n_tok * 16) };

        for &(dtype, dt_id, seed) in &[
            (DType::Iq2Xxs, 16u32, 401u32),
            (DType::Iq1S, 19u32, 502u32),
            (DType::Iq1M, 29u32, 603u32),
        ] {
            let exp_bytes = (n_ff * (k / 256) * dtype.block_bytes().unwrap()) as u64;
            let wg = make_iq_matrix(dtype, k, n_ff * n_exp, seed);
            let wu = make_iq_matrix(dtype, k, n_ff * n_exp, seed + 23);
            let bwg = ctx
                .device()
                .new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = ctx
                .device()
                .new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let out_len = n_tok * top_k * n_ff;
            let bmid_ref = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let bmid_grp = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let bmid_rtd = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let bmid_cst = ctx.device().new_buffer((out_len * 4) as u64, opts);

            let gu_args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes,
            };
            let rtd_args = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert: n_exp as u32,
                _pad0: 0,
                expert_bytes: exp_bytes,
            };

            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            ctx.moe().encode_gate_up_silu_batch(
                enc,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_ref, 0),
                (&bmid_ref, 0),
                n_tok as u32,
                32,
                256,
            );
            ctx.moe().encode_gate_up_silu_grouped_batch(
                enc,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bgrp, 0),
                (&bmid_grp, 0),
                128,
                128,
            );
            ctx.moe().encode_gate_up_silu_routed_batch(
                enc,
                &rtd_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&blog, 0),
                (&bi_rtd, 0),
                (&bw_rtd, 0),
                (&bmid_rtd, 0),
                n_tok as u32,
                32,
                256,
            );
            if matches!(dt_id, 19 | 29) {
                ctx.moe().encode_gate_up_silu_const_batch(
                    enc,
                    &rtd_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&blog, 0),
                    (&bi_rtd, 0),
                    (&bw_rtd, 0),
                    (&bmid_cst, 0),
                    n_tok as u32,
                    32,
                    256,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let s_ref =
                unsafe { std::slice::from_raw_parts(bmid_ref.contents().cast::<f32>(), out_len) };
            let s_grp =
                unsafe { std::slice::from_raw_parts(bmid_grp.contents().cast::<f32>(), out_len) };
            let s_rtd =
                unsafe { std::slice::from_raw_parts(bmid_rtd.contents().cast::<f32>(), out_len) };
            let ids_rtd =
                unsafe { std::slice::from_raw_parts(bi_rtd.contents().cast::<u32>(), n_tok * 16) };
            let w_rtd =
                unsafe { std::slice::from_raw_parts(bw_rtd.contents().cast::<f32>(), n_tok * 16) };

            for b in 0..n_tok {
                assert_eq!(
                    &ids_rtd[b * 16..b * 16 + top_k],
                    &ids_ref[b * 16..b * 16 + top_k],
                    "routed exp_ids mismatch {dtype:?} tok={b}"
                );
                assert_eq!(
                    &w_rtd[b * 16..b * 16 + top_k],
                    &w_ref[b * 16..b * 16 + top_k],
                    "routed exp_w mismatch {dtype:?} tok={b}"
                );
            }
            let max_rel_f = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
                    .fold(0.0f32, f32::max)
            };
            let err_grp = max_rel_f(s_ref, s_grp);
            let err_rtd = max_rel_f(s_ref, s_rtd);
            assert!(
                err_grp < 1e-6,
                "grouped mismatch {dtype:?}: max_rel={err_grp:.3e}"
            );
            assert!(
                err_rtd < 1e-6,
                "routed mismatch {dtype:?}: max_rel={err_rtd:.3e}"
            );
            if matches!(dt_id, 19 | 29) {
                let s_cst = unsafe {
                    std::slice::from_raw_parts(bmid_cst.contents().cast::<f32>(), out_len)
                };
                let err_cst = max_rel_f(s_ref, s_cst);
                assert!(
                    err_cst < 1e-6,
                    "const-LUT mismatch {dtype:?}: max_rel={err_cst:.3e}"
                );
            }
        }
    }

    #[test]
    fn moe_gu_p1d_streaming_and_h4_match_direct_all_dtypes() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 64usize;
        let n_exp = 16usize;
        let top_k = 8usize;

        for &n_tok in &[1usize, 2usize, 8usize, 32usize] {
            let x: Vec<f32> = (0..n_tok * k)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let mut ids = vec![0u32; n_tok * 16];
            for b in 0..n_tok {
                for s in 0..top_k {
                    ids[b * 16 + s] = ((b * 3 + s * 5) % n_exp) as u32;
                }
            }
            let bx =
                ctx.device()
                    .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let bi = ctx.device().new_buffer_with_data(
                ids.as_ptr().cast(),
                (ids.len() * 4) as u64,
                opts,
            );

            for &(dtype, dt_id, seed) in &[
                (DType::Iq2Xxs, 16u32, 701u32),
                (DType::Iq1S, 19u32, 802u32),
                (DType::Iq1M, 29u32, 903u32),
            ] {
                let exp_bytes = (n_ff * (k / 256) * dtype.block_bytes().unwrap()) as u64;
                let wg = make_iq_matrix(dtype, k, n_ff * n_exp, seed);
                let wu = make_iq_matrix(dtype, k, n_ff * n_exp, seed + 19);
                let bwg =
                    ctx.device()
                        .new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
                let bwu =
                    ctx.device()
                        .new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
                let out_len = n_tok * top_k * n_ff;
                let b_ref = ctx.device().new_buffer((out_len * 4) as u64, opts);
                let b_f32 = ctx.device().new_buffer((out_len * 4) as u64, opts);
                let b_h4 = ctx.device().new_buffer((out_len * 4) as u64, opts);

                let gu_args = MoeGateUpArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    expert_bytes: exp_bytes,
                };
                let p1d_args = MoeGateUpP1dArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    n_tok: n_tok as u32,
                    expert_bytes: exp_bytes,
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                ctx.moe().encode_gate_up_silu_batch(
                    enc,
                    &gu_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bi, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    16,
                    128,
                );
                ctx.moe().encode_gate_up_silu_p1d_batch(
                    enc,
                    dt_id,
                    false,
                    &p1d_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bi, 0),
                    (&b_f32, 0),
                    76,
                    128,
                );
                ctx.moe().encode_gate_up_silu_p1d_batch(
                    enc,
                    dt_id,
                    true,
                    &p1d_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bi, 0),
                    (&b_h4, 0),
                    76,
                    128,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();

                let sr =
                    unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
                let sf =
                    unsafe { std::slice::from_raw_parts(b_f32.contents().cast::<f32>(), out_len) };
                let sh =
                    unsafe { std::slice::from_raw_parts(b_h4.contents().cast::<f32>(), out_len) };
                let mx_ref = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let e_f32 = sr
                    .iter()
                    .zip(sf.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx_ref);
                let e_h4 = sr
                    .iter()
                    .zip(sh.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx_ref);
                assert!(
                    e_f32 < 1e-6,
                    "p1d f32 mismatch {dtype:?} B={n_tok}: norm_err={e_f32:.3e}"
                );
                assert!(
                    e_h4 < 3e-3,
                    "p1d h4 mismatch {dtype:?} B={n_tok}: norm_err={e_h4:.3e}"
                );
            }
        }
    }

    #[test]
    fn moe_gu_nr4_nr8_and_sel_match_direct_all_dtypes() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 66usize; // non-multiple of 4 & 8 tail check
        let n_exp = 16usize;
        let top_k = 8usize;
        let n_tok = 3usize;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let logits: Vec<f32> = (0..n_tok * n_exp)
            .map(|i| ((i as f32) * 0.131).cos() * 1.7)
            .collect();
        let bx = ctx
            .device()
            .new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let blog = ctx.device().new_buffer_with_data(
            logits.as_ptr().cast(),
            (logits.len() * 4) as u64,
            opts,
        );
        let bi_ref = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_ref = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bi_rtd = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_rtd = ctx.device().new_buffer((n_tok * 16 * 4) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for b in 0..n_tok {
            ctx.moe().encode_route_top8(
                enc,
                (&blog, (b * n_exp * 4) as u64),
                (&bi_ref, (b * 16 * 4) as u64),
                (&bw_ref, (b * 16 * 4) as u64),
                n_exp as u32,
                top_k as u32,
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        for &(dtype, dt_id, seed) in &[
            (DType::Iq2Xxs, 16u32, 311u32),
            (DType::Iq1S, 19u32, 419u32),
            (DType::Iq1M, 29u32, 523u32),
        ] {
            let exp_bytes = (n_ff * (k / 256) * dtype.block_bytes().unwrap()) as u64;
            let wg = make_iq_matrix(dtype, k, n_ff * n_exp, seed);
            let wu = make_iq_matrix(dtype, k, n_ff * n_exp, seed + 29);
            let bwg = ctx
                .device()
                .new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = ctx
                .device()
                .new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let out_len = n_tok * top_k * n_ff;
            let b_ref = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_d4 = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_d8 = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_ds = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_r4 = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_r8 = ctx.device().new_buffer((out_len * 4) as u64, opts);
            let b_rs = ctx.device().new_buffer((out_len * 4) as u64, opts);

            let gu_args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes,
            };
            let rtd_args = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert: n_exp as u32,
                _pad0: 0,
                expert_bytes: exp_bytes,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let m = ctx.moe();
            m.encode_gate_up_silu_batch(
                enc,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_ref, 0),
                (&b_ref, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_nr_batch(
                enc,
                4,
                false,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_ref, 0),
                (&b_d4, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_nr_batch(
                enc,
                8,
                false,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_ref, 0),
                (&b_d8, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_routed_nr_batch(
                enc,
                4,
                false,
                &rtd_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&blog, 0),
                (&bi_rtd, 0),
                (&bw_rtd, 0),
                (&b_r4, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_routed_nr_batch(
                enc,
                8,
                false,
                &rtd_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&blog, 0),
                (&bi_rtd, 0),
                (&bw_rtd, 0),
                (&b_r8, 0),
                n_tok as u32,
                16,
                128,
            );
            if matches!(dt_id, 19 | 29) {
                m.encode_gate_up_silu_nr_batch(
                    enc,
                    8,
                    true,
                    &gu_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bi_ref, 0),
                    (&b_ds, 0),
                    n_tok as u32,
                    16,
                    128,
                );
                m.encode_gate_up_silu_routed_nr_batch(
                    enc,
                    8,
                    true,
                    &rtd_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&blog, 0),
                    (&bi_rtd, 0),
                    (&bw_rtd, 0),
                    (&b_rs, 0),
                    n_tok as u32,
                    16,
                    128,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let mx = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let check = |nm: &str, buf: &metal::Buffer| {
                let sv =
                    unsafe { std::slice::from_raw_parts(buf.contents().cast::<f32>(), out_len) };
                let e = sr
                    .iter()
                    .zip(sv.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx);
                assert!(e < 1e-6, "moe_gu_{nm} {dtype:?} norm_err={e:.3e}");
            };
            check("nr4", &b_d4);
            check("nr8", &b_d8);
            check("routed_nr4", &b_r4);
            check("routed_nr8", &b_r8);
            if matches!(dt_id, 19 | 29) {
                check("nr8_sel", &b_ds);
                check("routed_nr8_sel", &b_rs);
            }
        }
    }

    #[test]
    fn moe_gu_iq1_h4_matches_direct_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let m = ctx.moe();
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 256usize;
        let n_ff = 66usize;
        let n_exp = 16usize;
        let top_k = 8usize;
        let n_tok = 3usize;
        let out_len = n_tok * top_k * n_ff;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| ((i as f32) * 0.037).sin() * 0.4)
            .collect();
        let logits: Vec<f32> = (0..n_tok * n_exp)
            .map(|i| ((i as f32) * 0.19).cos() * 2.0)
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let blog =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);

        for (dt_id, bb) in [(19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * bb;
            let wg: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 73 + dt_id as usize * 19 + 11) % 256) as u8)
                .collect();
            let wu: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 41 + dt_id as usize * 29 + 7) % 256) as u8)
                .collect();
            let bwg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);

            let bi = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let bw = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let bi_r = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let bw_r = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let b_d4 = dev.new_buffer((out_len * 4) as u64, opts);
            let b_d8 = dev.new_buffer((out_len * 4) as u64, opts);
            let b_r4 = dev.new_buffer((out_len * 4) as u64, opts);
            let b_r8 = dev.new_buffer((out_len * 4) as u64, opts);

            let gu_args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            let rtd_args = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert: n_exp as u32,
                _pad0: 0,
                expert_bytes: exp_bytes as u64,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&m.route_top8);
            let route_args = [n_exp as u32, top_k as u32, 0u32, 0u32];
            for b in 0..n_tok {
                enc.set_bytes(0, 16, route_args.as_ptr().cast());
                enc.set_buffer(1, Some(&blog), (b * n_exp * 4) as u64);
                enc.set_buffer(2, Some(&bi), (b * 16 * 4) as u64);
                enc.set_buffer(3, Some(&bw), (b * 16 * 4) as u64);
                enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
            }
            enc.memory_barrier_with_resources(&[&bi]);
            m.encode_gate_up_silu_batch(
                enc,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi, 0),
                (&b_ref, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_nr_h4_batch(
                enc,
                4,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi, 0),
                (&b_d4, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_nr_h4_batch(
                enc,
                8,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi, 0),
                (&b_d8, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_routed_nr_h4_batch(
                enc,
                4,
                &rtd_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&blog, 0),
                (&bi_r, 0),
                (&bw_r, 0),
                (&b_r4, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_routed_nr_h4_batch(
                enc,
                8,
                &rtd_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&blog, 0),
                (&bi_r, 0),
                (&bw_r, 0),
                (&b_r8, 0),
                n_tok as u32,
                16,
                128,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let mx = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            for (nm, buf) in [
                ("nr4_h4", &b_d4),
                ("nr8_h4", &b_d8),
                ("routed_nr4_h4", &b_r4),
                ("routed_nr8_h4", &b_r8),
            ] {
                let sv =
                    unsafe { std::slice::from_raw_parts(buf.contents().cast::<f32>(), out_len) };
                let e = sr
                    .iter()
                    .zip(sv.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx);
                assert!(e < 1e-6, "moe_gu_{nm} dt={dt_id} norm_err={e:.3e}");
            }
        }
    }

    #[test]
    fn moe_route_group_and_grp2_nr4_match_direct_all_dtypes() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let m = ctx.moe();
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 256usize;
        let n_ff = 66usize;
        let n_exp = 32usize;
        let top_k = 8usize;
        let n_tok = 16usize;
        let out_len = n_tok * top_k * n_ff;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        // Skewed logits so active experts span counts 1..=6 (exercises both n_c==1 and n_c>=2)
        let logits: Vec<f32> = (0..n_tok * n_exp)
            .map(|i| {
                let b = i / n_exp;
                let e = i % n_exp;
                let bias = if e < 4 {
                    3.0
                } else if e < 12 {
                    1.0 + ((b + e) % 3) as f32 * 0.6
                } else {
                    0.0
                };
                bias + ((i as f32) * 0.27).cos() * 1.4
            })
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let blog =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);

        let bi_ref = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_ref = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let bi_grp = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_grp = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let b_mg_ref = dev.new_buffer(1280 * 4, opts);
        let b_mg_f = dev.new_buffer(1280 * 4, opts);

        let cb0 = ctx.queue().new_command_buffer();
        let enc0 = cb0.new_compute_command_encoder();
        enc0.set_compute_pipeline_state(&m.route_top8);
        let route_args = [n_exp as u32, top_k as u32, 0u32, 0u32];
        for b in 0..n_tok {
            enc0.set_bytes(0, 16, route_args.as_ptr().cast());
            enc0.set_buffer(1, Some(&blog), (b * n_exp * 4) as u64);
            enc0.set_buffer(2, Some(&bi_ref), (b * 16 * 4) as u64);
            enc0.set_buffer(3, Some(&bw_ref), (b * 16 * 4) as u64);
            enc0.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
        }
        enc0.memory_barrier_with_resources(&[&bi_ref]);
        m.encode_moe_group_sort(
            enc0,
            &MoeGroupSortArgs {
                n_tok: n_tok as u32,
                top_k: top_k as u32,
                n_expert: n_exp as u32,
                _pad: 0,
            },
            (&bi_ref, 0),
            (&b_mg_ref, 0),
        );
        m.encode_route_and_group_sort_batch(
            enc0,
            &MoeRouteGroupArgs {
                n_tok: n_tok as u32,
                top_k: top_k as u32,
                n_expert: n_exp as u32,
                _pad: 0,
            },
            (&blog, 0),
            (&bi_grp, 0),
            (&bw_grp, 0),
            (&b_mg_f, 0),
        );
        enc0.end_encoding();
        cb0.commit();
        cb0.wait_until_completed();

        let ri = unsafe { std::slice::from_raw_parts(bi_ref.contents().cast::<u32>(), n_tok * 16) };
        let gi = unsafe { std::slice::from_raw_parts(bi_grp.contents().cast::<u32>(), n_tok * 16) };
        let rw = unsafe { std::slice::from_raw_parts(bw_ref.contents().cast::<f32>(), n_tok * 16) };
        let gw = unsafe { std::slice::from_raw_parts(bw_grp.contents().cast::<f32>(), n_tok * 16) };
        for b in 0..n_tok {
            assert_eq!(
                &ri[b * 16..b * 16 + top_k],
                &gi[b * 16..b * 16 + top_k],
                "route ids b={b}"
            );
            assert_eq!(
                &rw[b * 16..b * 16 + top_k],
                &gw[b * 16..b * 16 + top_k],
                "route w b={b}"
            );
        }
        let mgr = unsafe { std::slice::from_raw_parts(b_mg_ref.contents().cast::<u32>(), 1280) };
        let mgf = unsafe { std::slice::from_raw_parts(b_mg_f.contents().cast::<u32>(), 1280) };
        assert_eq!(&mgr[..n_exp], &mgf[..n_exp], "moe_grp counts");
        assert_eq!(
            &mgr[256..256 + n_exp],
            &mgf[256..256 + n_exp],
            "moe_grp offs"
        );
        let n_act = mgr[768] as usize;
        assert_eq!(n_act, mgf[768] as usize, "moe_grp n_active");
        assert_eq!(
            &mgr[512..512 + n_act],
            &mgf[512..512 + n_act],
            "moe_grp active_eids"
        );
        assert_eq!(
            &mgr[1024..1024 + n_tok * top_k],
            &mgf[1024..1024 + n_tok * top_k],
            "moe_grp pairs"
        );
        let max_cnt = mgr[..n_exp].iter().copied().max().unwrap_or(0);
        let min_pos_cnt = mgr[..n_exp]
            .iter()
            .copied()
            .filter(|&c| c > 0)
            .min()
            .unwrap_or(0);
        assert!(
            min_pos_cnt == 1 && max_cnt >= 4,
            "expected counts spanning 1..>=4, got {min_pos_cnt}..={max_cnt}"
        );

        for (dt_id, bb) in [(16u32, 66usize), (19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * bb;
            let wg: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 73 + dt_id as usize * 19 + 11) % 256) as u8)
                .collect();
            let wu: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 41 + dt_id as usize * 29 + 7) % 256) as u8)
                .collect();
            let bwg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let b_g4 = dev.new_buffer((out_len * 4) as u64, opts);
            let b_g8 = dev.new_buffer((out_len * 4) as u64, opts);

            let gu_args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            m.encode_gate_up_silu_nr_batch(
                enc,
                4,
                false,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_ref, 0),
                (&b_ref, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_grp2_batch(
                enc,
                4,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&b_mg_f, 0),
                (&b_g4, 0),
                76,
                128,
            );
            m.encode_gate_up_silu_grp2_batch(
                enc,
                8,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&b_mg_f, 0),
                (&b_g8, 0),
                76,
                128,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let mx = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            for (nm, buf) in [("grp2_nr4", &b_g4), ("grp2_nr8", &b_g8)] {
                let sv =
                    unsafe { std::slice::from_raw_parts(buf.contents().cast::<f32>(), out_len) };
                let e = sr
                    .iter()
                    .zip(sv.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx);
                assert!(e < 1e-6, "moe_gu_{nm} dt={dt_id} norm_err={e:.3e}");
            }
        }
    }

    #[test]
    fn moe_route_tile_sort_and_grp3_match_direct_all_dtypes() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let m = ctx.moe();
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 256usize;
        let n_ff = 66usize;
        let n_exp = 32usize;
        let top_k = 8usize;
        let n_tok = 16usize;
        let out_len = n_tok * top_k * n_ff;

        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let logits: Vec<f32> = (0..n_tok * n_exp)
            .map(|i| {
                let b = i / n_exp;
                let e = i % n_exp;
                let bias = if e < 4 {
                    3.0
                } else if e < 12 {
                    1.0 + ((b + e) % 3) as f32 * 0.6
                } else {
                    0.0
                };
                bias + ((i as f32) * 0.27).cos() * 1.4
            })
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let blog =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let bi_grp = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let bw_grp = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let b_mg = dev.new_buffer(2048 * 4, opts);

        let cb0 = ctx.queue().new_command_buffer();
        let enc0 = cb0.new_compute_command_encoder();
        m.encode_route_and_tile_sort_batch(
            enc0,
            &MoeRouteGroupArgs {
                n_tok: n_tok as u32,
                top_k: top_k as u32,
                n_expert: n_exp as u32,
                _pad: 0,
            },
            (&blog, 0),
            (&bi_grp, 0),
            (&bw_grp, 0),
            (&b_mg, 0),
        );
        enc0.end_encoding();
        cb0.commit();
        cb0.wait_until_completed();

        let mg = unsafe { std::slice::from_raw_parts(b_mg.contents().cast::<u32>(), 2048) };
        let n_tiles = mg[769] as usize;
        let expected_tiles: usize = mg[..n_exp].iter().map(|&c| (c as usize).div_ceil(4)).sum();
        assert_eq!(n_tiles, expected_tiles, "tile count mismatch");
        let covered_pairs: usize = mg[1280..1280 + n_tiles]
            .iter()
            .map(|&td| (td & 0xFu32) as usize)
            .sum();
        assert_eq!(covered_pairs, n_tok * top_k, "tile pair coverage mismatch");
        let max_cnt = mg[..n_exp].iter().copied().max().unwrap_or(0);
        assert!(max_cnt >= 6, "expected hot expert cnt>=6, got {max_cnt}");

        for (dt_id, bb) in [(16u32, 66usize), (19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * bb;
            let wg: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 73 + dt_id as usize * 19 + 11) % 256) as u8)
                .collect();
            let wu: Vec<u8> = (0..n_exp * exp_bytes)
                .map(|i| ((i * 41 + dt_id as usize * 29 + 7) % 256) as u8)
                .collect();
            let bwg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let b_g4 = dev.new_buffer((out_len * 4) as u64, opts);
            let b_g8 = dev.new_buffer((out_len * 4) as u64, opts);

            let gu_args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            m.encode_gate_up_silu_nr_batch(
                enc,
                4,
                false,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&bi_grp, 0),
                (&b_ref, 0),
                n_tok as u32,
                16,
                128,
            );
            m.encode_gate_up_silu_grp3_batch(
                enc,
                4,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&b_mg, 0),
                (&b_g4, 0),
                76,
                128,
            );
            m.encode_gate_up_silu_grp3_batch(
                enc,
                8,
                &gu_args,
                (&bwg, 0),
                (&bwu, 0),
                (&bx, 0),
                (&b_mg, 0),
                (&b_g8, 0),
                76,
                128,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let mx = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            for (nm, buf) in [("grp3_nr4", &b_g4), ("grp3_nr8", &b_g8)] {
                let sv =
                    unsafe { std::slice::from_raw_parts(buf.contents().cast::<f32>(), out_len) };
                let e = sr
                    .iter()
                    .zip(sv.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
                    / (1.0 + mx);
                assert!(e < 1e-6, "moe_gu_{nm} dt={dt_id} norm_err={e:.3e}");
            }
        }
    }

    #[test]
    fn stage2c4o_moe_t64_and_dn_r32_match_reference() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let m = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 512usize;
        let top_k = 8usize;
        let n_expert = 16usize;

        for (dt_id, blk_bytes) in [(19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * (k / 256) * blk_bytes;
            let mut wg = vec![0u8; n_expert * exp_bytes];
            let mut wu = vec![0u8; n_expert * exp_bytes];
            for i in 0..wg.len() {
                wg[i] = ((i * 53 + dt_id as usize * 17 + 7) % 256) as u8;
                wu[i] = ((i * 41 + dt_id as usize * 29 + 3) % 256) as u8;
            }
            for e in 0..n_expert {
                for r in 0..n_ff {
                    for ib in 0..(k / 256) {
                        let off = e * exp_bytes + (r * (k / 256) + ib) * blk_bytes;
                        let dm = 0x2400u16.to_le_bytes();
                        if dt_id == 29 {
                            wg[off + 49] = (wg[off + 49] & 0x0F) | 0x20;
                            wg[off + 51] = (wg[off + 51] & 0x0F) | 0x40;
                            wg[off + 53] &= 0x0F;
                            wg[off + 55] = (wg[off + 55] & 0x0F) | 0x20;
                            wu[off + 49] = (wu[off + 49] & 0x0F) | 0x20;
                            wu[off + 51] = (wu[off + 51] & 0x0F) | 0x40;
                            wu[off + 53] &= 0x0F;
                            wu[off + 55] = (wu[off + 55] & 0x0F) | 0x20;
                        } else {
                            wg[off..off + 2].copy_from_slice(&dm);
                            wu[off..off + 2].copy_from_slice(&dm);
                        }
                    }
                }
            }
            let bwg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);

            for n_tok in [1usize, 2usize, 8usize, 32usize] {
                let x: Vec<f32> = (0..n_tok * k)
                    .map(|i| (i as f32 * 0.013 + dt_id as f32).sin() * 0.25)
                    .collect();
                let logits: Vec<f32> = (0..n_tok * n_expert)
                    .map(|i| (i as f32 * 0.37 + 0.1).cos())
                    .collect();
                let mut ids = vec![0u32; n_tok * 16];
                for b in 0..n_tok {
                    for s in 0..top_k {
                        ids[b * 16 + s] = ((b * 3 + s * 2) % n_expert) as u32;
                    }
                }
                let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
                let blog = dev.new_buffer_with_data(
                    logits.as_ptr().cast(),
                    (logits.len() * 4) as u64,
                    opts,
                );
                let bids =
                    dev.new_buffer_with_data(ids.as_ptr().cast(), (ids.len() * 4) as u64, opts);
                let out_len = n_tok * top_k * n_ff;
                let gu_args = MoeGateUpArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    expert_bytes: exp_bytes as u64,
                };
                let gur_args = MoeGateUpRoutedArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    n_expert: n_expert as u32,
                    _pad0: 0,
                    expert_bytes: exp_bytes as u64,
                };
                let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rref = dev.new_buffer((out_len * 4) as u64, opts);
                let b_ir = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_wr = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                m.encode_gate_up_silu_nr_batch(
                    enc,
                    4,
                    false,
                    &gu_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bids, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    32,
                    128,
                );
                m.encode_gate_up_silu_routed_nr_batch(
                    enc,
                    4,
                    false,
                    &gur_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&blog, 0),
                    (&b_ir, 0),
                    (&b_wr, 0),
                    (&b_rref, 0),
                    n_tok as u32,
                    32,
                    128,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
                let srr =
                    unsafe { std::slice::from_raw_parts(b_rref.contents().cast::<f32>(), out_len) };

                for gu_ng in [8u64, 16u64, 64u64] {
                    let b_t64 = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_rt64 = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_it = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let b_wt = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    m.encode_gate_up_silu_t64_batch(
                        enc,
                        &gu_args,
                        (&bwg, 0),
                        (&bwu, 0),
                        (&bx, 0),
                        (&bids, 0),
                        (&b_t64, 0),
                        n_tok as u32,
                        gu_ng,
                    );
                    m.encode_gate_up_silu_routed_t64_batch(
                        enc,
                        &gur_args,
                        (&bwg, 0),
                        (&bwu, 0),
                        (&bx, 0),
                        (&blog, 0),
                        (&b_it, 0),
                        (&b_wt, 0),
                        (&b_rt64, 0),
                        n_tok as u32,
                        gu_ng,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    let st = unsafe {
                        std::slice::from_raw_parts(b_t64.contents().cast::<f32>(), out_len)
                    };
                    let srt = unsafe {
                        std::slice::from_raw_parts(b_rt64.contents().cast::<f32>(), out_len)
                    };
                    let e1 = sr
                        .iter()
                        .zip(st.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let e2 = srr
                        .iter()
                        .zip(srt.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        e1 < 1e-4 && e2 < 1e-4,
                        "moe_gu_t64 dt={dt_id} n_tok={n_tok} gu_ng={gu_ng} err={e1:.3e}/{e2:.3e}"
                    );
                }
            }
        }

        // moe_dn r32 vs 16-row/TG reference (IQ2_XXS & IQ2_XS)
        for (dt_id, blk_bytes) in [(16u32, 66usize), (17u32, 74usize)] {
            let dk = 512usize;
            let dn = 2048usize;
            let exp_bytes = dn * (dk / 256) * blk_bytes;
            let mut wd = vec![0u8; n_expert * exp_bytes];
            for (i, b) in wd.iter_mut().enumerate() {
                *b = ((i * 61 + dt_id as usize * 13 + 5) % 256) as u8;
            }
            for e in 0..n_expert {
                for r in 0..dn {
                    for ib in 0..(dk / 256) {
                        let off = e * exp_bytes + (r * (dk / 256) + ib) * blk_bytes;
                        wd[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                    }
                }
            }
            let bwd = dev.new_buffer_with_data(wd.as_ptr().cast(), wd.len() as u64, opts);
            for n_tok in [1usize, 8usize, 32usize] {
                let mid: Vec<f32> = (0..n_tok * top_k * dk)
                    .map(|i| (i as f32 * 0.017).sin() * 0.25)
                    .collect();
                let shx: Vec<f32> = (0..n_tok * dn)
                    .map(|i| (i as f32 * 0.011).cos() * 0.1)
                    .collect();
                let mut ids = vec![0u32; n_tok * 16];
                let mut ew = vec![0.0f32; n_tok * 16];
                for b in 0..n_tok {
                    for s in 0..top_k {
                        ids[b * 16 + s] = ((b + s * 3) % n_expert) as u32;
                        ew[b * 16 + s] = 1.0 / top_k as f32;
                    }
                }
                let bm =
                    dev.new_buffer_with_data(mid.as_ptr().cast(), (mid.len() * 4) as u64, opts);
                let bs =
                    dev.new_buffer_with_data(shx.as_ptr().cast(), (shx.len() * 4) as u64, opts);
                let bi =
                    dev.new_buffer_with_data(ids.as_ptr().cast(), (ids.len() * 4) as u64, opts);
                let bw = dev.new_buffer_with_data(ew.as_ptr().cast(), (ew.len() * 4) as u64, opts);
                let br = dev.new_buffer((n_tok * dn * 4) as u64, opts);
                let bn = dev.new_buffer((n_tok * dn * 4) as u64, opts);
                let args = MoeDownMergeArgs {
                    k: dk as u32,
                    n: dn as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: exp_bytes as u64,
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                m.encode_down_merge_batch(
                    enc,
                    &args,
                    (&bwd, 0),
                    (&bm, 0),
                    (&bi, 0),
                    (&bw, 0),
                    (&bs, 0),
                    (&br, 0),
                    n_tok as u32,
                    32,
                    128,
                );
                m.encode_down_merge_r32_batch(
                    enc,
                    &args,
                    (&bwd, 0),
                    (&bm, 0),
                    (&bi, 0),
                    (&bw, 0),
                    (&bs, 0),
                    (&bn, 0),
                    n_tok as u32,
                    32,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(br.contents().cast::<f32>(), n_tok * dn) };
                let sn =
                    unsafe { std::slice::from_raw_parts(bn.contents().cast::<f32>(), n_tok * dn) };
                let e = sr
                    .iter()
                    .zip(sn.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    e < 1e-6,
                    "moe_dn_r32 dt={dt_id} n_tok={n_tok} max_abs={e:.3e}"
                );
            }
        }
    }

    #[test]
    fn stage2c4p_moe_t64_variants_match_reference() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let m = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 512usize;
        let top_k = 8usize;
        let n_expert = 16usize;

        for (dt_id, blk_bytes) in [(19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * (k / 256) * blk_bytes;
            let mut wg = vec![0u8; n_expert * exp_bytes];
            let mut wu = vec![0u8; n_expert * exp_bytes];
            for i in 0..wg.len() {
                wg[i] = ((i * 53 + dt_id as usize * 17 + 7) % 256) as u8;
                wu[i] = ((i * 41 + dt_id as usize * 29 + 3) % 256) as u8;
            }
            for e in 0..n_expert {
                for r in 0..n_ff {
                    for ib in 0..(k / 256) {
                        let off = e * exp_bytes + (r * (k / 256) + ib) * blk_bytes;
                        let dm = 0x2400u16.to_le_bytes();
                        if dt_id == 29 {
                            wg[off + 49] = (wg[off + 49] & 0x0F) | 0x20;
                            wg[off + 51] = (wg[off + 51] & 0x0F) | 0x40;
                            wg[off + 53] &= 0x0F;
                            wg[off + 55] = (wg[off + 55] & 0x0F) | 0x20;
                            wu[off + 49] = (wu[off + 49] & 0x0F) | 0x20;
                            wu[off + 51] = (wu[off + 51] & 0x0F) | 0x40;
                            wu[off + 53] &= 0x0F;
                            wu[off + 55] = (wu[off + 55] & 0x0F) | 0x20;
                        } else {
                            wg[off..off + 2].copy_from_slice(&dm);
                            wu[off..off + 2].copy_from_slice(&dm);
                        }
                    }
                }
            }
            let bwg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            for n_tok in [1usize, 8usize] {
                let x: Vec<f32> = (0..n_tok * k)
                    .map(|i| (i as f32 * 0.013 + dt_id as f32).sin() * 0.25)
                    .collect();
                let logits: Vec<f32> = (0..n_tok * n_expert)
                    .map(|i| (i as f32 * 0.37 + 0.1).cos())
                    .collect();
                let mut ids = vec![0u32; n_tok * 16];
                for b in 0..n_tok {
                    for s in 0..top_k {
                        ids[b * 16 + s] = ((b * 3 + s * 2) % n_expert) as u32;
                    }
                }
                let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
                let blog = dev.new_buffer_with_data(
                    logits.as_ptr().cast(),
                    (logits.len() * 4) as u64,
                    opts,
                );
                let bids =
                    dev.new_buffer_with_data(ids.as_ptr().cast(), (ids.len() * 4) as u64, opts);
                let out_len = n_tok * top_k * n_ff;
                let gu_args = MoeGateUpArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    expert_bytes: exp_bytes as u64,
                };
                let gur_args = MoeGateUpRoutedArgs {
                    k: k as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    dtype: dt_id,
                    n_expert: n_expert as u32,
                    _pad0: 0,
                    expert_bytes: exp_bytes as u64,
                };
                let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rref = dev.new_buffer((out_len * 4) as u64, opts);
                let b_ir = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_wr = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                m.encode_gate_up_silu_t64_batch(
                    enc,
                    &gu_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&bids, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    64,
                );
                m.encode_gate_up_silu_routed_t64_batch(
                    enc,
                    &gur_args,
                    (&bwg, 0),
                    (&bwu, 0),
                    (&bx, 0),
                    (&blog, 0),
                    (&b_ir, 0),
                    (&b_wr, 0),
                    (&b_rref, 0),
                    n_tok as u32,
                    64,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
                let srr =
                    unsafe { std::slice::from_raw_parts(b_rref.contents().cast::<f32>(), out_len) };
                for variant in ["r32", "sel", "t256"] {
                    let b_v = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_rv = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_iv = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let b_wv = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    m.encode_gate_up_silu_t64_ex_batch(
                        enc,
                        variant,
                        &gu_args,
                        (&bwg, 0),
                        (&bwu, 0),
                        (&bx, 0),
                        (&bids, 0),
                        (&b_v, 0),
                        n_tok as u32,
                        32,
                    );
                    m.encode_gate_up_silu_routed_t64_ex_batch(
                        enc,
                        variant,
                        &gur_args,
                        (&bwg, 0),
                        (&bwu, 0),
                        (&bx, 0),
                        (&blog, 0),
                        (&b_iv, 0),
                        (&b_wv, 0),
                        (&b_rv, 0),
                        n_tok as u32,
                        32,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    let sv = unsafe {
                        std::slice::from_raw_parts(b_v.contents().cast::<f32>(), out_len)
                    };
                    let srv = unsafe {
                        std::slice::from_raw_parts(b_rv.contents().cast::<f32>(), out_len)
                    };
                    let e1 = sr
                        .iter()
                        .zip(sv.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let e2 = srr
                        .iter()
                        .zip(srv.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        e1 < 1e-4 && e2 < 1e-4,
                        "moe_t64_{variant} dt={dt_id} n_tok={n_tok} err={e1:.3e}/{e2:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c4q_moe_gu_const_and_h4_match_t64_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 128usize;
        let top_k = 8usize;
        let n_tok = 4usize;
        let n_expert = 64u32;
        let mut ids = vec![0u32; n_tok * 16];
        let mut logits = vec![-20.0f32; n_tok * n_expert as usize];
        for b in 0..n_tok {
            for s in 0..top_k {
                let e = ((b * 7 + s * 5) % n_expert as usize) as u32;
                ids[b * 16 + s] = e;
                logits[b * n_expert as usize + e as usize] = 10.0 - s as f32 * 0.25;
            }
        }
        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| ((i * 17) as f32 * 0.013).sin() * 0.2)
            .collect();
        let b_x = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let b_ids = dev.new_buffer_with_data(ids.as_ptr().cast(), (ids.len() * 4) as u64, opts);
        let b_log =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let out_len = n_tok * top_k * n_ff;
        let scale_f16 = 0x2C00u16.to_le_bytes();
        for (dt_id, blk_bytes) in [(19u32, 50usize), (29u32, 56usize)] {
            let exp_bytes = n_ff * (k / 256) * blk_bytes;
            let mut wg = vec![0u8; n_expert as usize * exp_bytes];
            let mut wu = vec![0u8; n_expert as usize * exp_bytes];
            for e in 0..n_expert as usize {
                for r in 0..n_ff {
                    for ib in 0..(k / 256) {
                        let o = e * exp_bytes + (r * (k / 256) + ib) * blk_bytes;
                        if dt_id == 29 {
                            for j in 0..48 {
                                wg[o + j] = ((e * 3 + r * 7 + ib * 11 + j * 13) & 0xFF) as u8;
                                wu[o + j] = ((e * 5 + r * 9 + ib * 17 + j * 19) & 0xFF) as u8;
                            }
                            for j in 0..4 {
                                let sc = 0x2222u16.to_le_bytes();
                                wg[o + 48 + 2 * j] = sc[0];
                                wg[o + 48 + 2 * j + 1] = sc[1];
                                wu[o + 48 + 2 * j] = sc[0];
                                wu[o + 48 + 2 * j + 1] = sc[1];
                            }
                            wg[o + 49] &= 0x0F;
                            wg[o + 51] &= 0x0F;
                            wg[o + 53] = (wg[o + 53] & 0x0F) | 0xC0;
                            wg[o + 55] = (wg[o + 55] & 0x0F) | 0x20;
                            wu[o + 49] &= 0x0F;
                            wu[o + 51] &= 0x0F;
                            wu[o + 53] = (wu[o + 53] & 0x0F) | 0xC0;
                            wu[o + 55] = (wu[o + 55] & 0x0F) | 0x20;
                        } else {
                            wg[o] = scale_f16[0];
                            wg[o + 1] = scale_f16[1];
                            wu[o] = scale_f16[0];
                            wu[o + 1] = scale_f16[1];
                            for j in 2..blk_bytes {
                                wg[o + j] = ((e * 3 + r * 7 + ib * 11 + j * 13) & 0xFF) as u8;
                                wu[o + j] = ((e * 5 + r * 9 + ib * 17 + j * 19) & 0xFF) as u8;
                            }
                        }
                    }
                }
            }
            let b_wg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let b_wu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let args = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            let rargs = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert,
                _pad0: 0,
                expert_bytes: exp_bytes as u64,
            };
            {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_gate_up_silu_t64_ex_batch(
                    enc,
                    "r32",
                    &args,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_ids, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    32,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            for var in ["r16", "r32", "t256", "t64"] {
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rgot = dev.new_buffer((out_len * 4) as u64, opts);
                let b_oi = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_ow = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_gate_up_silu_t64_const_batch(
                    enc,
                    var,
                    &args,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_ids, 0),
                    (&b_got, 0),
                    n_tok as u32,
                    32,
                );
                moe.encode_gate_up_silu_routed_t64_const_batch(
                    enc,
                    var,
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_oi, 0),
                    (&b_ow, 0),
                    (&b_rgot, 0),
                    n_tok as u32,
                    32,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sg =
                    unsafe { std::slice::from_raw_parts(b_got.contents().cast::<f32>(), out_len) };
                let srg =
                    unsafe { std::slice::from_raw_parts(b_rgot.contents().cast::<f32>(), out_len) };
                let e1 = sr
                    .iter()
                    .zip(sg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let e2 = sr
                    .iter()
                    .zip(srg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = if var.starts_with("h4") { 1e-6 } else { 0.0 };
                assert!(
                    e1 <= tol && e2 <= tol,
                    "moe_gu_const_{var} dt={dt_id} err={e1:.3e}/{e2:.3e} tol={tol:.3e}"
                );
            }
        }
    }

    #[test]
    fn stage2c4s_algsgn_matches_tg_bit_exact() {
        // 1) Prove algebraic identity for ALL 128 entries of KSIGNS_IQ2XS!
        for s7 in 0..128usize {
            let want = evon_core::iq_tables::KSIGNS_IQ2XS[s7];
            let got = (s7 as u8) | (((s7.count_ones() as u8) & 1) << 7);
            assert_eq!(got, want, "KSIGNS_IQ2XS[{s7}] mismatch");
        }

        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let moe = ctx.moe();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_tok = 3usize;
        let k = 2048usize;
        let n_ff = 64usize;
        let n_exp = 16usize;
        let top_k = 8usize;
        let n_dn = 128usize;

        let x: Vec<f32> = (0..(n_tok * k))
            .map(|i| ((i as f32) * 0.137).sin() * 0.4)
            .collect();
        let ids: Vec<u32> = (0..(n_tok * 16))
            .map(|i| ((i * 5 + 3) % n_exp) as u32)
            .collect();
        let logits: Vec<f32> = (0..(n_tok * n_exp))
            .map(|i| ((i as f32) * 0.71).sin() * 2.0)
            .collect();
        let ew: Vec<f32> = (0..(n_tok * 16))
            .map(|i| 0.05 + ((i % 7) as f32) * 0.02)
            .collect();
        let shexp: Vec<f32> = (0..(n_tok * n_dn))
            .map(|i| ((i as f32) * 0.21).cos() * 0.3)
            .collect();
        let mid: Vec<f32> = (0..(n_tok * top_k * k))
            .map(|i| ((i as f32) * 0.091).cos() * 0.35)
            .collect();

        let b_x = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let b_ids = dev.new_buffer_with_data(ids.as_ptr().cast(), (ids.len() * 4) as u64, opts);
        let b_log =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let b_ew = dev.new_buffer_with_data(ew.as_ptr().cast(), (ew.len() * 4) as u64, opts);
        let b_shexp =
            dev.new_buffer_with_data(shexp.as_ptr().cast(), (shexp.len() * 4) as u64, opts);
        let b_mid = dev.new_buffer_with_data(mid.as_ptr().cast(), (mid.len() * 4) as u64, opts);
        let scale_f16 = 0x2C00u16.to_le_bytes();

        // 2) IQ2_XXS moe_gu (direct + routed) bit-exact vs t64_r32
        {
            let blk_bytes = 66usize;
            let row_bytes = (k / 256) * blk_bytes;
            let exp_bytes = n_ff * row_bytes;
            let mut wg = vec![0u8; n_exp * exp_bytes];
            let mut wu = vec![0u8; n_exp * exp_bytes];
            for e in 0..n_exp {
                for r in 0..n_ff {
                    for b in 0..(k / 256) {
                        let off = e * exp_bytes + r * row_bytes + b * blk_bytes;
                        wg[off..off + 2].copy_from_slice(&scale_f16);
                        wu[off..off + 2].copy_from_slice(&scale_f16);
                        for j in 2..blk_bytes {
                            wg[off + j] = ((e * 17 + r * 31 + b * 7 + j * 13) & 0xFF) as u8;
                            wu[off + j] = ((e * 23 + r * 19 + b * 11 + j * 5) & 0xFF) as u8;
                        }
                    }
                }
            }
            let b_wg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let b_wu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let out_len = n_tok * top_k * n_ff;
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let b_rids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let b_rew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let rargs = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: 16,
                n_expert: n_exp as u32,
                _pad0: 0,
                expert_bytes: exp_bytes as u64,
            };
            {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_gate_up_silu_routed_t64_ex_batch(
                    enc,
                    "r32",
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_rids, 0),
                    (&b_rew, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    8,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let dargs = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: 16,
                expert_bytes: exp_bytes as u64,
            };
            for var in ["h4_r16", "h4_r32", "h4_t256", "h4_t64"] {
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rgot = dev.new_buffer((out_len * 4) as u64, opts);
                let b_oids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_oew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_gate_up_silu_iq2_algsgn_batch(
                    enc,
                    var,
                    &dargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_rids, 0),
                    (&b_got, 0),
                    n_tok as u32,
                    8,
                );
                moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc,
                    var,
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_oids, 0),
                    (&b_oew, 0),
                    (&b_rgot, 0),
                    n_tok as u32,
                    8,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sg =
                    unsafe { std::slice::from_raw_parts(b_got.contents().cast::<f32>(), out_len) };
                let srg =
                    unsafe { std::slice::from_raw_parts(b_rgot.contents().cast::<f32>(), out_len) };
                let e1 = sr
                    .iter()
                    .zip(sg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let e2 = sr
                    .iter()
                    .zip(srg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = 0.0f32;
                assert!(
                    e1 <= tol && e2 <= tol,
                    "moe_gu_algsgn_{var} direct={e1:.3e} routed={e2:.3e} tol={tol:.1e}"
                );
            }
        }

        // 3) IQ2_XXS & IQ2_XS moe_dn bit-exact vs r32
        let out_len = n_tok * n_dn;
        for (dt_id, blk_bytes) in [(16u32, 66usize), (17u32, 74usize)] {
            let row_bytes = (k / 256) * blk_bytes;
            let exp_bytes = n_dn * row_bytes;
            let mut wd = vec![0u8; n_exp * exp_bytes];
            for e in 0..n_exp {
                for r in 0..n_dn {
                    for b in 0..(k / 256) {
                        let off = e * exp_bytes + r * row_bytes + b * blk_bytes;
                        wd[off..off + 2].copy_from_slice(&scale_f16);
                        for j in 2..blk_bytes {
                            wd[off + j] = ((e * 19 + r * 29 + b * 11 + j * 7) & 0xFF) as u8;
                        }
                    }
                }
            }
            let b_wd = dev.new_buffer_with_data(wd.as_ptr().cast(), wd.len() as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let args = MoeDownMergeArgs {
                k: k as u32,
                n: n_dn as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: exp_bytes as u64,
            };
            {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_down_merge_r32_batch(
                    enc,
                    &args,
                    (&b_wd, 0),
                    (&b_mid, 0),
                    (&b_ids, 0),
                    (&b_ew, 0),
                    (&b_shexp, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    32,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            for var in ["h4_r16", "h4_r32", "h4_r64"] {
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_down_merge_algsgn_batch(
                    enc,
                    var,
                    &args,
                    (&b_wd, 0),
                    (&b_mid, 0),
                    (&b_ids, 0),
                    (&b_ew, 0),
                    (&b_shexp, 0),
                    (&b_got, 0),
                    n_tok as u32,
                    32,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sg =
                    unsafe { std::slice::from_raw_parts(b_got.contents().cast::<f32>(), out_len) };
                let err = sr
                    .iter()
                    .zip(sg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = 0.0f32;
                assert!(
                    err <= tol,
                    "moe_dn_algsgn_{var} dt={dt_id} max_abs={err:.3e} tol={tol:.1e}"
                );
            }
        }
    }

    #[test]
    fn stage2c4t_iq1_b01_matches_t64_const() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let moe = ctx.moe();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_tok = 3usize;
        let k = 2048usize;
        let n_ff = 64usize;
        let n_exp = 16usize;
        let top_k = 8usize;

        let x: Vec<f32> = (0..(n_tok * k))
            .map(|i| ((i as f32) * 0.137).sin() * 0.4)
            .collect();
        let logits: Vec<f32> = (0..(n_tok * n_exp))
            .map(|i| ((i as f32) * 0.71).sin() * 2.0)
            .collect();
        let b_x = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let b_log =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let out_len = n_tok * top_k * n_ff;
        let scale_f16 = 0x2C00u16.to_le_bytes();

        for (dt_id, blk_bytes) in [(19u32, 50usize), (29u32, 56usize)] {
            let row_bytes = (k / 256) * blk_bytes;
            let exp_bytes = n_ff * row_bytes;
            let mut wg = vec![0u8; n_exp * exp_bytes];
            let mut wu = vec![0u8; n_exp * exp_bytes];
            for e in 0..n_exp {
                for r in 0..n_ff {
                    for b in 0..(k / 256) {
                        let off = e * exp_bytes + r * row_bytes + b * blk_bytes;
                        if dt_id == 19 {
                            wg[off..off + 2].copy_from_slice(&scale_f16);
                            wu[off..off + 2].copy_from_slice(&scale_f16);
                        }
                        let start = if dt_id == 19 { 2 } else { 0 };
                        for j in start..blk_bytes {
                            wg[off + j] = ((e * 17 + r * 31 + b * 7 + j * 13) & 0xFF) as u8;
                            wu[off + j] = ((e * 23 + r * 19 + b * 11 + j * 5) & 0xFF) as u8;
                        }
                    }
                }
            }
            let b_wg = dev.new_buffer_with_data(wg.as_ptr().cast(), wg.len() as u64, opts);
            let b_wu = dev.new_buffer_with_data(wu.as_ptr().cast(), wu.len() as u64, opts);
            let b_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let b_rids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let b_rew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
            let rargs = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert: n_exp as u32,
                _pad0: 0,
                expert_bytes: exp_bytes as u64,
            };
            {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_gate_up_silu_routed_t64_const_batch(
                    enc,
                    "r32",
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_rids, 0),
                    (&b_rew, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    8,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };
            let dargs = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            for mn in ["tg_b01_exact"] {
                for vn in ["r16", "r32", "t256", "t64"] {
                    let var = format!("{mn}_{vn}");
                    let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_rgot = dev.new_buffer((out_len * 4) as u64, opts);
                    let b_oids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let b_oew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        &var,
                        &dargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_rids, 0),
                        (&b_got, 0),
                        n_tok as u32,
                        8,
                    );
                    moe.encode_gate_up_silu_routed_iq1_b01_batch(
                        enc,
                        &var,
                        &rargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_log, 0),
                        (&b_oids, 0),
                        (&b_oew, 0),
                        (&b_rgot, 0),
                        n_tok as u32,
                        8,
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    let sg = unsafe {
                        std::slice::from_raw_parts(b_got.contents().cast::<f32>(), out_len)
                    };
                    let srg = unsafe {
                        std::slice::from_raw_parts(b_rgot.contents().cast::<f32>(), out_len)
                    };
                    let e1 = sr
                        .iter()
                        .zip(sg.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let e2 = sr
                        .iter()
                        .zip(srg.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        e1 == 0.0 && e2 == 0.0,
                        "iq1_b01_{var} dt={dt_id} direct={e1:.3e} routed={e2:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c5b_p81h_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let moe = ctx.moe();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n_ff = 512usize;
        let top_k = 8usize;
        let n_expert = 16usize;
        let n_tok = 3usize;
        let mut seed = 0x5B5B_2C5B_1234_5678u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let x: Vec<f32> = (0..n_tok * k)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let logits: Vec<f32> = (0..n_tok * n_expert)
            .map(|i| ((next_u32() & 0xFFFF) as f32 / 65535.0) + (i as f32) * 1e-4)
            .collect();
        let b_x = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let b_log =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let b_rids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let b_rew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
        let out_len = n_tok * top_k * n_ff;
        let b_ref = dev.new_buffer((out_len * 4) as u64, opts);

        for (dt_id, block_bytes) in [(19u32, 50usize), (29u32, 56usize), (16u32, 66usize)] {
            let exp_bytes = n_ff * (k / 256) * block_bytes;
            let nbytes = n_expert * exp_bytes;
            let make_w = |rng: &mut dyn FnMut() -> u32| {
                let buf = dev.new_buffer(nbytes as u64, opts);
                let p = buf.contents().cast::<u32>();
                for i in 0..(nbytes / 4) {
                    unsafe {
                        *p.add(i) = rng();
                    }
                }
                let bp = buf.contents().cast::<u8>();
                for e in 0..n_expert {
                    for r in 0..n_ff {
                        for b in 0..(k / 256) {
                            let off = e * exp_bytes + (r * (k / 256) + b) * block_bytes;
                            if block_bytes == 56 {
                                let s4 = [0x0000u16, 0x4000, 0x2000, 0x0000];
                                for (j, &s4j) in s4.iter().enumerate() {
                                    let cur = unsafe {
                                        u16::from_le_bytes([
                                            *bp.add(off + 48 + j * 2),
                                            *bp.add(off + 49 + j * 2),
                                        ])
                                    };
                                    let nb = ((cur & 0x0FFF) | s4j).to_le_bytes();
                                    unsafe {
                                        *bp.add(off + 48 + j * 2) = nb[0];
                                        *bp.add(off + 49 + j * 2) = nb[1];
                                    }
                                }
                            } else {
                                unsafe {
                                    *bp.add(off) = 0x00;
                                    *bp.add(off + 1) = 0x24;
                                }
                            }
                        }
                    }
                }
                buf
            };
            let b_wg = make_w(&mut next_u32);
            let b_wu = make_w(&mut next_u32);
            let rargs = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                n_expert: n_expert as u32,
                _pad0: 0,
                expert_bytes: exp_bytes as u64,
            };
            let dargs = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt_id,
                expert_bytes: exp_bytes as u64,
            };
            // Reference: existing b01_exact (IQ1_S/IQ1_M) or h4_algsgn (IQ2_XXS)
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            if dt_id == 16 {
                moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc,
                    "h4_r16",
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_rids, 0),
                    (&b_rew, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    16,
                );
            } else {
                moe.encode_gate_up_silu_routed_iq1_b01_batch(
                    enc,
                    "tg_b01_exact_r16",
                    &rargs,
                    (&b_wg, 0),
                    (&b_wu, 0),
                    (&b_x, 0),
                    (&b_log, 0),
                    (&b_rids, 0),
                    (&b_rew, 0),
                    (&b_ref, 0),
                    n_tok as u32,
                    16,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };

            for vn in ["r16", "r32", "t256"] {
                let var = format!("p81h_{vn}");
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rgot = dev.new_buffer((out_len * 4) as u64, opts);
                let b_oids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_oew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                if dt_id == 16 {
                    moe.encode_gate_up_silu_iq2_algsgn_batch(
                        enc,
                        &var,
                        &dargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_rids, 0),
                        (&b_got, 0),
                        n_tok as u32,
                        16,
                    );
                    moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                        enc,
                        &var,
                        &rargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_log, 0),
                        (&b_oids, 0),
                        (&b_oew, 0),
                        (&b_rgot, 0),
                        n_tok as u32,
                        16,
                    );
                } else {
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        &var,
                        &dargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_rids, 0),
                        (&b_got, 0),
                        n_tok as u32,
                        16,
                    );
                    moe.encode_gate_up_silu_routed_iq1_b01_batch(
                        enc,
                        &var,
                        &rargs,
                        (&b_wg, 0),
                        (&b_wu, 0),
                        (&b_x, 0),
                        (&b_log, 0),
                        (&b_oids, 0),
                        (&b_oew, 0),
                        (&b_rgot, 0),
                        n_tok as u32,
                        16,
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sg =
                    unsafe { std::slice::from_raw_parts(b_got.contents().cast::<f32>(), out_len) };
                let srg =
                    unsafe { std::slice::from_raw_parts(b_rgot.contents().cast::<f32>(), out_len) };
                let e1 = sr
                    .iter()
                    .zip(sg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let e2 = sr
                    .iter()
                    .zip(srg.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    e1 == 0.0 && e2 == 0.0,
                    "p81h dt={dt_id} var={var} direct={e1:.3e} routed={e2:.3e}"
                );
            }
        }
    }

    #[test]
    fn stage2c5e_dn_iq2_xxs_r64_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let moe = ctx.moe();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5E5E_2C5E_ABCD_1234u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let dk = 512usize;
        let dn = 2048usize;
        let top_k = 8usize;
        let n_expert = 16usize;
        let nt = 18usize;
        let d_exp_bytes = dn * (dk / 256) * 66usize;
        let d_nbytes = n_expert * d_exp_bytes;
        let b_wd = dev.new_buffer(d_nbytes as u64, opts);
        let wp = b_wd.contents().cast::<u32>();
        for i in 0..(d_nbytes / 4) {
            unsafe {
                *wp.add(i) = next_u32();
            }
        }
        let wbp = b_wd.contents().cast::<u8>();
        for e in 0..n_expert {
            for r in 0..dn {
                for b in 0..(dk / 256) {
                    let off = e * d_exp_bytes + (r * (dk / 256) + b) * 66usize;
                    unsafe {
                        *wbp.add(off) = 0x00;
                        *wbp.add(off + 1) = 0x24;
                    }
                }
            }
        }
        let dn_args = MoeDownMergeArgs {
            k: dk as u32,
            n: dn as u32,
            top_k: top_k as u32,
            dtype: 16,
            has_shexp: 1,
            _pad: 0,
            expert_bytes: d_exp_bytes as u64,
        };
        let mid: Vec<f32> = (0..nt * top_k * dk)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let shexp: Vec<f32> = (0..nt * dn)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let mut eids = vec![0u32; nt * 16];
        let mut ews = vec![0.0f32; nt * 16];
        for t in 0..nt {
            for s in 0..top_k {
                eids[t * 16 + s] = (next_u32() as usize % n_expert) as u32;
                ews[t * 16 + s] = ((next_u32() & 0xFFFF) as f32 / 65535.0) + 0.05;
            }
        }
        let b_mid = dev.new_buffer_with_data(mid.as_ptr().cast(), (mid.len() * 4) as u64, opts);
        let b_sh = dev.new_buffer_with_data(shexp.as_ptr().cast(), (shexp.len() * 4) as u64, opts);
        let b_ids = dev.new_buffer_with_data(eids.as_ptr().cast(), (eids.len() * 4) as u64, opts);
        let b_ew = dev.new_buffer_with_data(ews.as_ptr().cast(), (ews.len() * 4) as u64, opts);
        let b_dref = dev.new_buffer((nt * dn * 4) as u64, opts);
        let b_dgot = dev.new_buffer((nt * dn * 4) as u64, opts);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&moe.dn_iq2_xxs_r32);
        enc.set_bytes(
            0,
            mem::size_of::<MoeDownMergeArgs>() as u64,
            (&dn_args as *const MoeDownMergeArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wd), 0);
        enc.set_buffer(2, Some(&b_mid), 0);
        enc.set_buffer(3, Some(&b_ids), 0);
        enc.set_buffer(4, Some(&b_ew), 0);
        enc.set_buffer(5, Some(&b_sh), 0);
        enc.set_buffer(6, Some(&b_dref), 0);
        enc.dispatch_thread_groups(MTLSize::new(48, nt as u64, 1), MTLSize::new(128, 1, 1));
        moe.encode_down_merge_r32_batch(
            enc,
            &dn_args,
            (&b_wd, 0),
            (&b_mid, 0),
            (&b_ids, 0),
            (&b_ew, 0),
            (&b_sh, 0),
            (&b_dgot, 0),
            nt as u32,
            32,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let sr = unsafe { std::slice::from_raw_parts(b_dref.contents().cast::<f32>(), nt * dn) };
        let sg = unsafe { std::slice::from_raw_parts(b_dgot.contents().cast::<f32>(), nt * dn) };
        let max_abs = sr
            .iter()
            .zip(sg.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_abs, 0.0, "dn_iq2_xxs_r64 max_abs={max_abs:.3e}");
    }

    #[test]
    fn stage2c5k_moe_pipe_ilp2_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let moe = ctx.moe();
        let k = 2048usize;
        let n_ff = 64usize; // exercises chunking & tail bounds cleanly
        let n_out = 2048usize;
        let top_k = 8usize;
        let nt = 17u32;
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x2C5B_C0DE_1234_9999u64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let x = ctx.device().new_buffer((nt as usize * k * 4) as u64, opts);
        let rl = ctx.device().new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ids = ctx.device().new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ew = ctx.device().new_buffer((nt as usize * 16 * 4) as u64, opts);
        let mid_r = ctx
            .device()
            .new_buffer((nt as usize * top_k * n_ff * 4) as u64, opts);
        let mid_a = ctx
            .device()
            .new_buffer((nt as usize * top_k * n_ff * 4) as u64, opts);
        let ids_a = ctx.device().new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ew_a = ctx.device().new_buffer((nt as usize * 16 * 4) as u64, opts);
        let shexp = ctx
            .device()
            .new_buffer((nt as usize * n_out * 4) as u64, opts);
        let out_r = ctx
            .device()
            .new_buffer((nt as usize * n_out * 4) as u64, opts);
        let out_a = ctx
            .device()
            .new_buffer((nt as usize * n_out * 4) as u64, opts);
        unsafe {
            let px = x.contents().cast::<f32>();
            for i in 0..(nt as usize * k) {
                *px.add(i) = ((rng() & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.25;
            }
            let pr = rl.contents().cast::<f32>();
            for i in 0..(nt as usize * 16) {
                *pr.add(i) = ((rng() & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.0;
            }
            let pi = ids.contents().cast::<u32>();
            let pw = ew.contents().cast::<f32>();
            for b in 0..nt as usize {
                for s in 0..top_k {
                    *pi.add(b * 16 + s) = ((b + s) % 16) as u32;
                    *pw.add(b * 16 + s) = 0.125;
                }
            }
            let ps = shexp.contents().cast::<f32>();
            for i in 0..(nt as usize * n_out) {
                *ps.add(i) = ((rng() & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.25;
            }
        }
        let assert_bits = |a: &metal::BufferRef, b: &metal::BufferRef, n: usize, lbl: &str| unsafe {
            let sa = std::slice::from_raw_parts(a.contents().cast::<u32>(), n);
            let sb = std::slice::from_raw_parts(b.contents().cast::<u32>(), n);
            assert_eq!(
                sa.iter().zip(sb.iter()).filter(|(x, y)| x != y).count(),
                0,
                "stage2c5k mismatch in {lbl}"
            );
        };
        let mut fill_w = |bytes: usize| -> metal::Buffer {
            let buf = ctx.device().new_buffer(bytes as u64, opts);
            unsafe {
                let p = buf.contents().cast::<u8>();
                for i in 0..bytes {
                    *p.add(i) = (rng() & 0x7F) as u8;
                }
            }
            buf
        };
        // Check GU kernels (direct + routed) across IQ1_S(19), IQ1_M(29), IQ2_XXS(16)
        for &(dt, bb, v_ref, v_new) in &[
            (19u32, 50usize, "p81h_t256", "p81h_pipe_t256"),
            (19, 50, "p81h_r16", "p81h_i2_r16"),
            (19, 50, "p81h_r32", "p81h_i2_r32"),
            (29, 56, "p81h_t256", "p81h_i2_t256"),
            (29, 56, "p81h_r32", "p81h_i2_r32"),
            (16, 66, "p81h_r16", "p81h_spipe_r16"),
            (16, 66, "p81h_r32", "p81h_spipe_r32"),
        ] {
            let eb = (n_ff * (k / 256) * bb) as u64;
            let wg = fill_w(16 * eb as usize);
            let wu = fill_w(16 * eb as usize);
            let ga = MoeGateUpArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt,
                expert_bytes: eb,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            if dt == 16 {
                moe.encode_gate_up_silu_iq2_algsgn_batch(
                    enc,
                    v_ref,
                    &ga,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&ids, 0),
                    (&mid_r, 0),
                    nt,
                    38,
                );
                enc.memory_barrier_with_resources(&[&mid_r]);
                moe.encode_gate_up_silu_iq2_algsgn_batch(
                    enc,
                    v_new,
                    &ga,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&ids, 0),
                    (&mid_a, 0),
                    nt,
                    38,
                );
            } else {
                moe.encode_gate_up_silu_iq1_b01_batch(
                    enc,
                    v_ref,
                    &ga,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&ids, 0),
                    (&mid_r, 0),
                    nt,
                    38,
                );
                enc.memory_barrier_with_resources(&[&mid_r]);
                moe.encode_gate_up_silu_iq1_b01_batch(
                    enc,
                    v_new,
                    &ga,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&ids, 0),
                    (&mid_a, 0),
                    nt,
                    38,
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_bits(
                &mid_r,
                &mid_a,
                nt as usize * top_k * n_ff,
                &format!("GU dt={dt} {v_ref}->{v_new}"),
            );
            // Also verify routed wrapper for B=4
            let ra = MoeGateUpRoutedArgs {
                k: k as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt,
                n_expert: 16,
                _pad0: 0,
                expert_bytes: eb,
            };
            let cb2 = ctx.queue().new_command_buffer();
            let enc2 = cb2.new_compute_command_encoder();
            if dt == 16 {
                moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc2,
                    v_ref,
                    &ra,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&rl, 0),
                    (&ids, 0),
                    (&ew, 0),
                    (&mid_r, 0),
                    4,
                    38,
                );
                enc2.memory_barrier_with_resources(&[&mid_r]);
                moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc2,
                    v_new,
                    &ra,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&rl, 0),
                    (&ids_a, 0),
                    (&ew_a, 0),
                    (&mid_a, 0),
                    4,
                    38,
                );
            } else {
                moe.encode_gate_up_silu_routed_iq1_b01_batch(
                    enc2,
                    v_ref,
                    &ra,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&rl, 0),
                    (&ids, 0),
                    (&ew, 0),
                    (&mid_r, 0),
                    4,
                    38,
                );
                enc2.memory_barrier_with_resources(&[&mid_r]);
                moe.encode_gate_up_silu_routed_iq1_b01_batch(
                    enc2,
                    v_new,
                    &ra,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&rl, 0),
                    (&ids_a, 0),
                    (&ew_a, 0),
                    (&mid_a, 0),
                    4,
                    38,
                );
            }
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_bits(
                &mid_r,
                &mid_a,
                4 * top_k * n_ff,
                &format!("GU routed dt={dt} {v_ref}->{v_new}"),
            );
        }
        // Check DN kernel: r32 vs r32_ilp2 (17)
        for &(dt, bb, p_ref, p_new, ng) in &[(
            17u32,
            74usize,
            &moe.dn_iq2_xs_r32,
            &moe.dn_iq2_xs_r32_ilp2,
            38u64,
        )] {
            let eb = (n_out * bb) as u64;
            let wd = fill_w(16 * eb as usize);
            let da = MoeDownMergeArgs {
                k: 256,
                n: n_out as u32,
                top_k: top_k as u32,
                dtype: dt,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: eb,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (p, out) in [(p_ref, &out_r), (p_new, &out_a)] {
                enc.set_compute_pipeline_state(p);
                enc.set_bytes(
                    0,
                    mem::size_of::<MoeDownMergeArgs>() as u64,
                    (&da as *const MoeDownMergeArgs).cast(),
                );
                enc.set_buffer(1, Some(&wd), 0);
                enc.set_buffer(2, Some(&mid_r), 0);
                enc.set_buffer(3, Some(&ids), 0);
                enc.set_buffer(4, Some(&ew), 0);
                enc.set_buffer(5, Some(&shexp), 0);
                enc.set_buffer(6, Some(out), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(ng, u64::from(nt), 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.memory_barrier_with_resources(&[out]);
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_bits(&out_r, &out_a, nt as usize * n_out, &format!("DN dt={dt}"));
        }
    }

    #[test]
    fn stage2c5l_moe_q2pre_iq1mqp_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (nt, n_ff, top_k, n_exp, n_out) = (4u32, 64usize, 8usize, 16u32, 64usize);
        let mut seed = 0x2C5C_CAFE_BABE_1234u64;
        let next_f32 = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (((*s >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let fill_f32 = |s: &mut u64, n: usize| {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = next_f32(s);
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let fill_w = |s: &mut u64, nb: usize| {
            let mut v = vec![0u8; nb];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % 64 < 2 {
                    if i % 2 == 0 {
                        0x00
                    } else {
                        0x30
                    }
                } else {
                    (next_f32(s).to_bits() ^ (i as u32).wrapping_mul(0x9E37)) as u8
                };
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), nb as u64, opts)
        };
        let assert_bits = |a: &metal::Buffer, b: &metal::Buffer, n: usize, label: &str| {
            let mut diff = 0usize;
            unsafe {
                let pa = a.contents().cast::<f32>();
                let pb = b.contents().cast::<f32>();
                for i in 0..n {
                    if (*pa.add(i)).to_bits() != (*pb.add(i)).to_bits() {
                        diff += 1;
                    }
                }
            }
            assert_eq!(diff, 0, "{label}: {diff} bit diffs");
        };
        let x = fill_f32(&mut seed, nt as usize * 2048);
        let rl = fill_f32(&mut seed, nt as usize * n_exp as usize);
        let mut ids_v = vec![0u32; nt as usize * 16];
        let mut ew_v = vec![0.0f32; nt as usize * 16];
        for b in 0..nt as usize {
            for s in 0..top_k {
                ids_v[b * 16 + s] = ((b * 3 + s * 5) % n_exp as usize) as u32;
                ew_v[b * 16 + s] = 0.125;
            }
        }
        let ids = dev.new_buffer_with_data(ids_v.as_ptr().cast(), (ids_v.len() * 4) as u64, opts);
        let ew = dev.new_buffer_with_data(ew_v.as_ptr().cast(), (ew_v.len() * 4) as u64, opts);
        let shexp = fill_f32(&mut seed, nt as usize * n_out);
        let mid_dn = fill_f32(&mut seed, nt as usize * top_k * 256);
        let mid_r = dev.new_buffer((nt as usize * top_k * n_ff * 4) as u64, opts);
        let mid_a = dev.new_buffer((nt as usize * top_k * n_ff * 4) as u64, opts);
        let ids_r = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ids_a = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ew_r = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
        let ew_a = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
        let out_r = dev.new_buffer((nt as usize * n_out * 4) as u64, opts);
        let out_a = dev.new_buffer((nt as usize * n_out * 4) as u64, opts);

        for &(dt, bb, v_ref, v_new) in &[
            (29u32, 56usize, "p81h_r16", "p81h_qpipe_r16"),
            (29, 56, "p81h_r32", "p81h_qpipe_r32"),
            (16, 66, "p81h_r16", "pre_sp_r16"),
            (16, 66, "p81h_r16", "pre_i2_r16"),
            (16, 66, "p81h_r32", "pre_sp_r32"),
            (16, 66, "p81h_r32", "pre_i2_r32"),
        ] {
            let eb = (n_ff * 8 * bb) as u64;
            let wg = fill_w(&mut seed, 16 * eb as usize);
            let wu = fill_w(&mut seed, 16 * eb as usize);
            let ga = MoeGateUpArgs {
                k: 2048,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt,
                expert_bytes: eb,
            };
            let gr = MoeGateUpRoutedArgs {
                k: 2048,
                n_ff: n_ff as u32,
                n_expert: n_exp,
                top_k: top_k as u32,
                dtype: dt,
                _pad0: 0,
                expert_bytes: eb,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (v, m) in [(v_ref, &mid_r), (v_new, &mid_a)] {
                if dt == 16 {
                    moe.encode_gate_up_silu_iq2_algsgn_batch(
                        enc,
                        v,
                        &ga,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&ids, 0),
                        (m, 0),
                        nt,
                        4,
                    );
                } else {
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        v,
                        &ga,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&ids, 0),
                        (m, 0),
                        nt,
                        4,
                    );
                }
                enc.memory_barrier_with_resources(&[m]);
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_bits(
                &mid_r,
                &mid_a,
                nt as usize * top_k * n_ff,
                &format!("GU direct dt={dt} {v_ref}->{v_new}"),
            );
            let cb2 = ctx.queue().new_command_buffer();
            let enc2 = cb2.new_compute_command_encoder();
            for (v, oi, ow, m) in [
                (v_ref, &ids_r, &ew_r, &mid_r),
                (v_new, &ids_a, &ew_a, &mid_a),
            ] {
                if dt == 16 {
                    moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                        enc2,
                        v,
                        &gr,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&rl, 0),
                        (oi, 0),
                        (ow, 0),
                        (m, 0),
                        nt,
                        4,
                    );
                } else {
                    moe.encode_gate_up_silu_routed_iq1_b01_batch(
                        enc2,
                        v,
                        &gr,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&rl, 0),
                        (oi, 0),
                        (ow, 0),
                        (m, 0),
                        nt,
                        4,
                    );
                }
                enc2.memory_barrier_with_resources(&[m, oi, ow]);
            }
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_bits(
                &mid_r,
                &mid_a,
                nt as usize * top_k * n_ff,
                &format!("GU routed dt={dt} {v_ref}->{v_new}"),
            );
        }
        for &(dt, bb, p_ref, p_new, lut) in &[
            (
                16u32,
                66usize,
                &moe.dn_iq2_xxs_r64,
                &moe.dn_iq2_xxs_pre_r64,
                &moe.iq2xxs_lut_u4_buf,
            ),
            (
                17,
                74,
                &moe.dn_iq2_xs_r32,
                &moe.dn_iq2_xs_pre_r32_ilp2,
                &moe.iq2xs_lut_u4_buf,
            ),
            (
                16,
                66,
                &moe.dn_iq2_xxs_r32,
                &moe.dn_iq2_xxs_pre_r32,
                &moe.iq2xxs_lut_u4_buf,
            ),
            (
                17,
                74,
                &moe.dn_iq2_xs_r32,
                &moe.dn_iq2_xs_pre_r64,
                &moe.iq2xs_lut_u4_buf,
            ),
        ] {
            let eb = (n_out * bb) as u64;
            let wd = fill_w(&mut seed, 16 * eb as usize);
            let da = MoeDownMergeArgs {
                k: 256,
                n: n_out as u32,
                top_k: top_k as u32,
                dtype: dt,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: eb,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (p, out, use_lut) in [(p_ref, &out_r, false), (p_new, &out_a, true)] {
                enc.set_compute_pipeline_state(p);
                enc.set_bytes(
                    0,
                    mem::size_of::<MoeDownMergeArgs>() as u64,
                    (&da as *const MoeDownMergeArgs).cast(),
                );
                enc.set_buffer(1, Some(&wd), 0);
                enc.set_buffer(2, Some(&mid_dn), 0);
                enc.set_buffer(3, Some(&ids), 0);
                enc.set_buffer(4, Some(&ew), 0);
                enc.set_buffer(5, Some(&shexp), 0);
                enc.set_buffer(6, Some(out), 0);
                if use_lut {
                    enc.set_buffer(7, Some(lut), 0);
                }
                enc.dispatch_thread_groups(
                    MTLSize::new(4, u64::from(nt), 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.memory_barrier_with_resources(&[out]);
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_bits(
                &out_r,
                &out_a,
                nt as usize * n_out,
                &format!("DN pre dt={dt}"),
            );
        }
    }

    #[test]
    fn stage2c5n_split_moe_m2_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (n_ff, top_k, n_exp) = (512usize, 8usize, 256u32);
        let mut seed = 0x2C5F_9876_ABCD_4321u64;
        let next_f32 = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (((*s >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let fill_f32 = |s: &mut u64, n: usize| {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = next_f32(s);
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let fill_w = |s: &mut u64, nb: usize, bb: usize| {
            let mut v = vec![0u8; nb];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % bb < 2 {
                    if i % 2 == 0 {
                        0x00
                    } else {
                        0x30
                    }
                } else {
                    (next_f32(s).to_bits() ^ (i as u32).wrapping_mul(0x9E37)) as u8
                };
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), nb as u64, opts)
        };
        let x = fill_f32(&mut seed, 32 * 2048);
        let moe_grp = dev.new_buffer(2048 * 4, opts);
        let mid_r = dev.new_buffer((32 * top_k * n_ff * 4) as u64, opts);
        let mid_a = dev.new_buffer((32 * top_k * n_ff * 4) as u64, opts);
        for (dt, bb, var_ref) in [
            (16u32, 66usize, "pre_sp_r32"),
            (29u32, 56usize, "p81h_qpipe_r32"),
        ] {
            let eb = (n_ff * 8 * bb) as u64;
            let wg = fill_w(&mut seed, n_exp as usize * eb as usize, bb);
            let wu = fill_w(&mut seed, n_exp as usize * eb as usize, bb);
            let ga = MoeGateUpArgs {
                k: 2048,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt,
                expert_bytes: eb,
            };
            for (case, nt, mode) in [
                ("uniform32", 32u32, 0u32),
                ("skewed32", 32, 1),
                ("degen32", 32, 2),
                ("uniform24", 24, 0),
            ] {
                let mut ids_v = vec![0u32; nt as usize * 16];
                for b in 0..nt as usize {
                    for s in 0..top_k {
                        ids_v[b * 16 + s] = match mode {
                            0 => ((b * 17 + s * 31) % n_exp as usize) as u32,
                            1 => ((b * 7 + s * 11) % 32) as u32,
                            _ => 7,
                        };
                    }
                }
                let ids =
                    dev.new_buffer_with_data(ids_v.as_ptr().cast(), (ids_v.len() * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb
                    .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
                if dt == 16 {
                    moe.encode_gate_up_silu_iq2_algsgn_batch(
                        enc,
                        var_ref,
                        &ga,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&ids, 0),
                        (&mid_r, 0),
                        nt,
                        38,
                    );
                } else {
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        var_ref,
                        &ga,
                        (&wg, 0),
                        (&wu, 0),
                        (&x, 0),
                        (&ids, 0),
                        (&mid_r, 0),
                        nt,
                        48,
                    );
                }
                moe.encode_gate_up_silu_split_m12_5n_batch(
                    enc,
                    &ga,
                    (&wg, 0),
                    (&wu, 0),
                    (&x, 0),
                    (&ids, 0),
                    &moe_grp,
                    (&mid_a, 0),
                    nt,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let n = nt as usize * top_k * n_ff;
                let mut diff = 0usize;
                unsafe {
                    let pa = mid_r.contents().cast::<f32>();
                    let pb = mid_a.contents().cast::<f32>();
                    for i in 0..n {
                        if (*pa.add(i)).to_bits() != (*pb.add(i)).to_bits() {
                            diff += 1;
                        }
                    }
                }
                assert_eq!(diff, 0, "5N split dt={dt} {case}: {diff} bit diffs");
            }
        }
    }

    #[test]
    fn stage2c5p_1s_m2_and_dn_cap_hot_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (n_ff, n_embd, top_k, n_exp) = (512usize, 2048usize, 8usize, 256u32);
        let mut seed = 0x2C5F_1357_2468_ABCDu64;
        let next_f32 = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (((*s >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let fill_f32 = |s: &mut u64, n: usize| {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = next_f32(s);
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let fill_w = |s: &mut u64, nb: usize, bb: usize| {
            let mut v = vec![0u8; nb];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % bb < 2 {
                    if i % 2 == 0 {
                        0x00
                    } else {
                        0x30
                    }
                } else {
                    (next_f32(s).to_bits() ^ (i as u32).wrapping_mul(0x9E37)) as u8
                };
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), nb as u64, opts)
        };
        let x = fill_f32(&mut seed, 32 * n_embd);
        let moe_mid_in = fill_f32(&mut seed, 32 * top_k * n_ff);
        let exp_w = fill_f32(&mut seed, 32 * 16);
        let shexp = fill_f32(&mut seed, 32 * n_embd);
        let moe_grp = dev.new_buffer(2048 * 4, opts);
        let part_out = dev.new_buffer((32 * 8 * n_embd * 4) as u64, opts);
        let mid_r = dev.new_buffer((32 * top_k * n_ff * 4) as u64, opts);
        let mid_a = dev.new_buffer((32 * top_k * n_ff * 4) as u64, opts);
        let out_r = dev.new_buffer((32 * n_embd * 4) as u64, opts);
        let out_a = dev.new_buffer((32 * n_embd * 4) as u64, opts);

        let eb_1s = (n_ff * 8 * 50) as u64;
        let wg_1s = fill_w(&mut seed, n_exp as usize * eb_1s as usize, 50);
        let wu_1s = fill_w(&mut seed, n_exp as usize * eb_1s as usize, 50);
        let ga_1s = MoeGateUpArgs {
            k: n_embd as u32,
            n_ff: n_ff as u32,
            top_k: top_k as u32,
            dtype: 19,
            expert_bytes: eb_1s,
        };
        let eb_xxs = (n_embd * 2 * 66) as u64;
        let wd_xxs = fill_w(&mut seed, n_exp as usize * eb_xxs as usize, 66);
        let eb_xs = (n_embd * 2 * 74) as u64;
        let wd_xs = fill_w(&mut seed, n_exp as usize * eb_xs as usize, 74);

        for (case, nt, mode) in [
            ("uniform32", 32u32, 0u32),
            ("skewed32", 32, 1),
            ("degen32", 32, 2),
            ("uniform24", 24, 0),
        ] {
            let mut ids_v = vec![0u32; nt as usize * 16];
            for b in 0..nt as usize {
                for s in 0..top_k {
                    ids_v[b * 16 + s] = match mode {
                        0 => ((b * 17 + s * 31) % n_exp as usize) as u32,
                        1 => ((b * 7 + s * 11) % 32) as u32,
                        _ => 7,
                    };
                }
            }
            let ids =
                dev.new_buffer_with_data(ids_v.as_ptr().cast(), (ids_v.len() * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            moe.encode_gate_up_silu_iq1_b01_batch(
                enc,
                "p81h_i2_r32",
                &ga_1s,
                (&wg_1s, 0),
                (&wu_1s, 0),
                (&x, 0),
                (&ids, 0),
                (&mid_r, 0),
                nt,
                38,
            );
            moe.encode_gate_up_silu_split_m12_5n_batch(
                enc,
                &ga_1s,
                (&wg_1s, 0),
                (&wu_1s, 0),
                (&x, 0),
                (&ids, 0),
                &moe_grp,
                (&mid_a, 0),
                nt,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let pa = mid_r.contents().cast::<f32>();
                let pb = mid_a.contents().cast::<f32>();
                let mut d_gu = 0usize;
                for i in 0..(nt as usize * top_k * n_ff) {
                    if (*pa.add(i)).to_bits() != (*pb.add(i)).to_bits() {
                        d_gu += 1;
                    }
                }
                assert_eq!(d_gu, 0, "5O IQ1_S split {case}: {d_gu} bit diffs");
            }

            for (dt, wd, eb_dn) in [(16u32, &wd_xxs, eb_xxs), (17u32, &wd_xs, eb_xs)] {
                let da_dn = MoeDownMergeArgs {
                    k: n_ff as u32,
                    n: n_embd as u32,
                    top_k: top_k as u32,
                    dtype: dt,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: eb_dn,
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        shexp.contents().cast::<f32>(),
                        out_r.contents().cast::<f32>(),
                        nt as usize * n_embd,
                    );
                    std::ptr::copy_nonoverlapping(
                        shexp.contents().cast::<f32>(),
                        out_a.contents().cast::<f32>(),
                        nt as usize * n_embd,
                    );
                }
                let cb2 = ctx.queue().new_command_buffer();
                let enc2 = cb2
                    .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
                moe.encode_down_merge_r32_batch(
                    enc2,
                    &da_dn,
                    (wd, 0),
                    (&moe_mid_in, 0),
                    (&ids, 0),
                    (&exp_w, 0),
                    (&out_r, 0),
                    (&out_r, 0),
                    nt,
                    24,
                );
                moe.encode_down_merge_cap_5p_batch(
                    enc2,
                    &da_dn,
                    (wd, 0),
                    (&moe_mid_in, 0),
                    (&ids, 0),
                    (&exp_w, 0),
                    &moe_grp,
                    &part_out,
                    (&out_a, 0),
                    (&out_a, 0),
                    nt,
                );
                enc2.end_encoding();
                cb2.commit();
                cb2.wait_until_completed();
                unsafe {
                    let qa = out_r.contents().cast::<f32>();
                    let qb = out_a.contents().cast::<f32>();
                    let mut d_dn = 0usize;
                    for i in 0..(nt as usize * n_embd) {
                        if (*qa.add(i)).to_bits() != (*qb.add(i)).to_bits() {
                            d_dn += 1;
                        }
                    }
                    assert_eq!(
                        d_dn, 0,
                        "5P DN dt={dt} cap3_reg in-place {case}: {d_dn} bit diffs"
                    );
                }
            }
        }
    }
}

/// Stage 2C-5B/5K/5L: Optimal exact 2-bank `half4` P81 LUT (`p81h` packed/ILP2/pipe/qpipe, `0.000e0` bit-exact)
/// MoE `gate+up+SiLU` config for `IQ1_S` (19) and `IQ1_M` (29) across `B = 1..=32`.
/// Returns `None` for `IQ2_XXS` (16).
#[must_use]
pub fn iq1_b01_gu_cfg(n_tok: usize, dtype: u32) -> Option<(&'static str, u64)> {
    match (n_tok, dtype) {
        (1, 19) => Some(("p81h_pipe_t256", 76)),
        (1, 29) => Some(("p81h_i2_t256", 64)),
        (2, 19) => Some(("p81h_i2_r32", 76)),
        (2..=4, 29) => Some(("p81h_qpipe_r16", 96)),
        (3 | 4, 19) => Some(("p81h_i2_r16", 96)),
        (5, 19) => Some(("p81h_i2_r32", 64)),
        (5, 29) => Some(("p81h_qpipe_r32", 64)),
        (6, 19) => Some(("p81h_i2_r32", 48)),
        (6, 29) => Some(("p81h_qpipe_r32", 48)),
        (7 | 8, 19) => Some(("p81h_i2_r32", 57)),
        (7 | 8, 29) => Some(("p81h_qpipe_r32", 57)),
        (_, 19) => Some(("p81h_i2_r32", 38)),
        (_, 29) => Some(("p81h_qpipe_r32", 48)),
        _ => None,
    }
}

/// Stage 2C-4T/5E/5I/5K/5L/5M: 38-core M2 Max wave-aligned `moe_dn` threadgroup count (`0.000e0` bit-exact).
/// At `B=4`, `IQ2_XXS/XS` use `pre_r64 @ 32`; at `B>=17`, both use `pre_r64 @ 24` with `uint4` paired LUT loads.
#[must_use]
pub fn moe_dn_ng_dt(n_tok: usize, dtype: u32) -> u64 {
    match (n_tok, dtype) {
        (1, _) => 128,
        (2, _) => 76,
        (3, _) => 48,
        (4, 16 | 17) => 32,
        (4, _) => 96,
        (5..=16, _) => 48,
        (_, 16 | 17) => 24,
        _ => 32,
    }
}

/// Stage 2C-4T/5E: 38-core M2 Max wave-aligned `moe_dn` threadgroup count (dtype-agnostic fallback).
#[must_use]
pub fn moe_dn_ng(n_tok: usize) -> u64 {
    moe_dn_ng_dt(n_tok, 0)
}

/// Stage 2C-4S/5B/5I/5K/5L/5M: Optimal `uint4` paired `tg_g4^tg_s4` 6 KiB `IQ2_XXS` LUT (`0.000e0` bit-exact)
/// MoE `gate+up+SiLU` config for `IQ2_XXS` (16).
#[must_use]
pub fn iq2_algsgn_gu_cfg(n_tok: usize, dtype: u32) -> Option<(&'static str, u64)> {
    if dtype != 16 {
        return None;
    }
    match n_tok {
        1 => Some(("pre_sp_r16", 128)),
        2 | 3 => Some(("pre_i2_r16", 128)),
        4 => Some(("pre_sp_r16", 96)),
        5 => Some(("pre_sp_r32", 64)),
        6 => Some(("pre_sp_r32", 48)),
        7 | 8 => Some(("pre_sp_r32", 57)),
        _ => Some(("pre_sp_r32", 38)),
    }
}

/// Stage 2C-4S/5I: Optimal zero-SRAM algebraic-`KSIGNS` (`h4_algsgn`, `0.000e0` bit-exact)
/// MoE `down` config (`B=3` wins `-0.064..-0.092 ms` interleaved vs `encode_down_merge_batch`).
#[must_use]
pub fn iq2_algsgn_dn_cfg(n_tok: usize, dtype: u32) -> Option<(&'static str, u64)> {
    match (n_tok, dtype) {
        (3, 16 | 17) => Some(("h4_r16", 96)),
        _ => None,
    }
}

/// Stage 2C-4R: Optimal zero-LUT-init `constant EVON_IQ1S_GRID_GPU` MoE `gate+up+SiLU` config
/// for `IQ1_S` (19) and `IQ1_M` (29) across all batch sizes `B = 1..=32` (0.000e0 bit-exact).
/// Returns `None` for `IQ2_XXS` (16), which stays on 32-bank threadgroup SRAM (`t64_ex`).
#[must_use]
pub fn iq1_const_gu_cfg(n_tok: usize, dtype: u32) -> Option<(&'static str, u64)> {
    match (n_tok, dtype) {
        (1, 19) => Some(("r16", 128)),
        (1, 29) => Some(("t256", 128)),
        (2, 19 | 29) => Some(("r32", 64)),
        (3, 19) => Some(("t64", 128)),
        (3, 29) => Some(("r16", 128)),
        (4, 19 | 29) => Some(("r16", 128)),
        (5..=8, 19 | 29) => Some(("t64", 128)),
        (_, 19 | 29) => Some(("t64", 128)),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
fn build_iq1_grid_h4_buf(device: &DeviceRef) -> metal::Buffer {
    #[inline]
    fn nib_to_f16(n: u8) -> u16 {
        match n & 0x0F {
            0 => 0x0000,
            1 => 0x3C00,
            2 => 0x4000,
            v => panic!("unexpected IQ1 nibble {v}"),
        }
    }
    let mut table = vec![0u16; 2048 * 8];
    for (i, &g) in evon_core::iq_tables::IQ1S_GRID_GPU.iter().enumerate() {
        let b = g.to_le_bytes();
        let base = i * 8;
        for j in 0..4 {
            table[base + j] = nib_to_f16(b[j] & 0x0F);
            table[base + 4 + j] = nib_to_f16(b[j] >> 4);
        }
    }
    device.new_buffer_with_data(
        table.as_ptr().cast(),
        (table.len() * std::mem::size_of::<u16>()) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    )
}

#[cfg(target_os = "macos")]
fn build_iq2_lut_u4_buf(device: &DeviceRef, grid: &[u64]) -> metal::Buffer {
    let mut table = Vec::<u16>::with_capacity((grid.len() * 2 + 256) * 4);
    for &g in grid {
        for byte in g.to_le_bytes() {
            table.push(evon_core::ops::f32_to_f16(f32::from(byte)));
        }
    }
    for &s in &evon_core::iq_tables::KSIGNS_IQ2XS {
        for bit in 0..8 {
            table.push(if (s & (1u8 << bit)) != 0 {
                0x8000
            } else {
                0x0000
            });
        }
    }
    device.new_buffer_with_data(
        table.as_ptr().cast(),
        (table.len() * std::mem::size_of::<u16>()) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    )
}
