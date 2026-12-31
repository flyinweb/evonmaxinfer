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
    /// Fused top-8 sparse MoE `down + weighted sum + EVFM merge` (generic fallback, e.g. `Q4_K`).
    pub down_merge: ComputePipelineState,
    /// Specialized `IQ2_XXS` `down + weighted sum + EVFM merge` (`2 KiB tg_grid`).
    pub dn_iq2_xxs: ComputePipelineState,
    /// Specialized `IQ2_XS` `down + weighted sum + EVFM merge` (`4 KiB tg_grid`).
    pub dn_iq2_xs: ComputePipelineState,
    /// Stage 2C-5K: `iq1_s` `p81h_i2_r16`.
    pub gu_iq1_s_p81h_i2_r16: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_s` `p81h_i2_r16`.
    pub gu_iq1_s_routed_p81h_i2_r16: ComputePipelineState,
    /// Stage 2C-5K: `iq1_s` `p81h_i2_r32`.
    pub gu_iq1_s_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5K: Routed `iq1_s` `p81h_i2_r32`.
    pub gu_iq1_s_routed_p81h_i2_r32: ComputePipelineState,
    /// Stage 2C-5L: Pre-converted `6 KiB` `IQ2_XXS` `uint4` (`tg_grid_h[512] + tg_sgn_h[256]`) LUT.
    pub iq2xxs_lut_u4_buf: metal::Buffer,
    /// Stage 2C-5L: Pre-converted `10 KiB` `IQ2_XS` `uint4` (`tg_grid_h[1024] + tg_sgn_h[256]`) LUT.
    pub iq2xs_lut_u4_buf: metal::Buffer,
    /// Stage-3n: pre-unpacked 32 KiB `IQ1S_GRID_GPU` `half4` pair LUT (`uint4[2048]`) for direct L1 gather.
    pub iq1s_lut_h4_buf: metal::Buffer,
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
    /// Stage 2C-5L: `dn_iq2_xxs_pre_r64`.
    pub dn_iq2_xxs_pre_r64: ComputePipelineState,
    /// Stage 2C-5M: `dn_iq2_xxs_pre_r32`.
    pub dn_iq2_xxs_pre_r32: ComputePipelineState,
    /// Stage 2C-5L: `dn_iq2_xs_pre_r32_ilp2`.
    pub dn_iq2_xs_pre_r32_ilp2: ComputePipelineState,
    /// Stage 2C-5M: `dn_iq2_xs_pre_r64`.
    pub dn_iq2_xs_pre_r64: ComputePipelineState,
    /// Stage 2C-5N/5P/v0.1.4: fused top-8 routing + unified 5N/5P sort (`1` TG, `~5.1 KiB` SRAM).
    pub moe_route_sort_5np: ComputePipelineState,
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
    /// v0.1.36 (`FRN-050`): `half` `part_out` -> FP32 8-slot reduction + `shexp` residual.
    pub moe_sum8_5o_f16: ComputePipelineState,
    /// v0.1.28 (`FRN-035`): `IQ2_XXS` `32x8` FP32 MMA GU for hot buckets (`c>=6`, `B>=33`).
    pub gu_iq2_xxs_mma_32x8: ComputePipelineState,
    /// v0.1.28 (`FRN-034`): `IQ2_XXS` `32x8` FP32 MMA DN for hot buckets (`c>=6`, `B>=33`).
    pub dn_iq2_xxs_mma_32x8: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): vectorized `f32 -> f16` cast (`mixed -> mixed_f16`).
    pub cast_f32_to_f16: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): zero-atomic deterministic `B=129..1024` `M_TILE=16` sort.
    pub moe_sort_mma16_b1024: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): `IQ2_XXS` `h16_32x16` GU -> half `moe_mid`.
    pub gu_iq2_xxs_h16_32x16: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): `IQ1_S` `h16_32x16` GU -> half `moe_mid`.
    pub gu_iq1_s_h16_32x16: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): `IQ1_M` `h16_32x16` GU -> half `moe_mid`.
    pub gu_iq1_m_h16_32x16: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): `IQ2_XXS` `h16_32x16` DN from half `moe_mid`.
    pub dn_iq2_xxs_h16_32x16: ComputePipelineState,
    /// v0.1.36 (`FRN-050`): `IQ2_XS` `h16_32x16` DN from half `moe_mid` (M1 Pro 14c winner).
    pub dn_iq2_xs_h16_32x16: ComputePipelineState,
    /// Stage-3n: `IQ2_XXS` `h16_16x32` (`K_STEP=64`, `tpg=128`, `9.0 KiB`) GU.
    pub gu_iq2_xxs_h16_16x32: ComputePipelineState,
    /// Stage-3n: `IQ1_S` `h16_16x32` (`K_STEP=64`, `tpg=128`, `9.0 KiB`) GU.
    pub gu_iq1_s_h16_16x32: ComputePipelineState,
    /// Stage-3n: `IQ1_M` `h16_16x32` (`K_STEP=64`, `tpg=128`, `9.0 KiB`) GU.
    pub gu_iq1_m_h16_16x32: ComputePipelineState,
    /// v0.1.38 (`FRN-052`): `IQ2_XXS` `h16_32x32` (`K_STEP=64`, `tpg=128`, `9.0 KiB`) sorted-mid DN (`M2Max38c`).
    pub dn_iq2_xxs_h16_32x32: ComputePipelineState,
    /// v0.1.38 (`FRN-052`): `IQ2_XXS` `h16_64x32` (`K_STEP=32`, `tpg=256`, `7.5 KiB`) sorted-mid DN (`M1Pro14c`).
    pub dn_iq2_xxs_h16_64x32: ComputePipelineState,
    /// v0.1.38 (`FRN-052`): `IQ2_XS` `h16_64x32` (`K_STEP=32`, `tpg=256`, `7.5 KiB`) sorted-mid DN (dual-host).
    pub dn_iq2_xs_h16_64x32: ComputePipelineState,
    /// Active Apple Silicon GPU wave geometry profile (`M2Max38c` vs `M1Pro14c`).
    pub chip_profile: crate::ChipProfile,
    /// Spill-free single-layer persistent dense core + router (`STKL<=3, STKS<=3`).
    pub persistent_layer_pre_moe: ComputePipelineState,
}

#[cfg(target_os = "macos")]
/// Total `moe_grp` buffer size (`48 KiB = 49,152 B = 12,288 u32s`) for `BATCH_MAX = 128`.
pub const MOE_GRP_BYTES: u64 = 49_152;

#[cfg(target_os = "macos")]
/// Total `moe_grp` buffer size (`192 KiB = 196,608 B`) when `batch_cap > 128` (`<= 2048`).
pub const MOE_GRP_B2048_BYTES: u64 = 196_608;

#[cfg(target_os = "macos")]
/// 256-byte-aligned disjoint offset inside `moe_grp` (`192 KiB`) for `B=129..2048` `M_TILE=16` sort.
pub const MOE_GRP_B2048_OFF: u64 = 65_536;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for `pks[16384]` (`u32`, `65,536 B`).
pub const MOE_GRP_B2048_PKS_OFF: u64 = 65_536;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for hybrid small-tile descriptors (`descs_sm[512]`, `+32,768 B`).
pub const MOE_GRP_B2048_DESCS_SM_OFF: u64 = 32_768;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for GU indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_GU_OFF: u64 = 40_960;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for hybrid small-tile GU indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_GU_SM_OFF: u64 = 40_992;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for hybrid small-tile DN indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_DN_SM_OFF: u64 = 41_008;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for `32x32` DN indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_DN32_OFF: u64 = 41_024;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for `64x32` DN indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_DN64_OFF: u64 = 41_040;

#[cfg(target_os = "macos")]
/// Relative offset inside the `B2048` region for DN indirect dispatch args (`16 B`).
pub const MOE_GRP_B2048_IND_DN_OFF: u64 = 40_976;

#[cfg(target_os = "macos")]
/// Disjoint offset inside `moe_grp` for `5N` `singles[256]` (`uint4`, `+8,192..+12,288 B`).
pub const MOE_GRP_5N_SINGLES_OFF: u64 = 8_192;

#[cfg(target_os = "macos")]
/// Disjoint offset inside `moe_grp` for `5N` `M=2` indirect dispatch args (`+12,288 B`).
pub const MOE_GRP_5N_IND_P_OFF: u64 = 12_288;

#[cfg(target_os = "macos")]
/// Disjoint offset inside `moe_grp` for `5N` `M=1` indirect dispatch args (`+12,304 B`).
pub const MOE_GRP_5N_IND_S_OFF: u64 = 12_304;

#[cfg(target_os = "macos")]
/// 256-byte-aligned disjoint offset inside `moe_grp` (`48 KiB`) for the
/// Stage 2C-5P sort region (`12,544..26,912`), after the Stage 2C-5N region (`0..12,320`),
/// populated together by fused `kernel_evon_moe_route_sort_5np` (`B<=128`).
pub const MOE_GRP_5P_OFF: u64 = 12_544;

#[cfg(target_os = "macos")]
/// Relative offset inside the `5P` region for `ed_p[512]` (`uint4`, `+4,096..+12,288 B`).
pub const MOE_GRP_5P_ED_OFF: u64 = 4_096;

#[cfg(target_os = "macos")]
/// Relative offset inside the `5P` region for `e1[256]` (`u32`, `+12,288..+13,312 B`).
pub const MOE_GRP_5P_E1_OFF: u64 = 12_288;

#[cfg(target_os = "macos")]
/// Relative offset inside the `5P` region for `p1[256]` (`u32`, `+13,312..+14,336 B`).
pub const MOE_GRP_5P_P1_OFF: u64 = 13_312;

#[cfg(target_os = "macos")]
/// Relative offset inside the `5P` region for hot `M=2` indirect dispatch args (`+14,336 B`).
pub const MOE_GRP_5P_IND_HOT_OFF: u64 = 14_336;

#[cfg(target_os = "macos")]
/// Relative offset inside the `5P` region for `M=1` indirect dispatch args (`+14,352 B`).
pub const MOE_GRP_5P_IND_M1_OFF: u64 = 14_352;

#[cfg(target_os = "macos")]
/// 256-byte-aligned disjoint offset inside `moe_grp` (`48 KiB`) for the
/// v0.1.28/v0.1.30 MMA hot-bucket region (`27,136..35,360`: `descs[256]` + `pks[1024]` + `ind_gu/ind_dn`).
pub const MOE_GRP_MMA_OFF: u64 = 27_136;

#[cfg(target_os = "macos")]
/// Relative offset inside the `MMA` region for `mma_pks[1024]` (`u32`, `+4,096..+8,192 B`).
pub const MOE_GRP_MMA_PKS_OFF: u64 = 4_096;

#[cfg(target_os = "macos")]
/// Relative offset inside the `MMA` region for GU indirect dispatch args (`+8,192 B`).
pub const MOE_GRP_MMA_IND_GU_OFF: u64 = 8_192;

#[cfg(target_os = "macos")]
/// Relative offset inside the `MMA` region for DN indirect dispatch args (`+8,208 B`).
pub const MOE_GRP_MMA_IND_DN_OFF: u64 = 8_208;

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
            down_merge: make(lib_moe, "kernel_evon_moe_down_merge")?,
            dn_iq2_xxs: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs")?,
            dn_iq2_xs: make(lib_moe, "kernel_evon_moe_dn_iq2_xs")?,
            persistent_layer_pre_moe: make(lib_pmoe, "kernel_evon_persistent_layer_pre_moe")?,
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
            iq2xxs_lut_u4_buf: build_iq2_lut_u4_buf(device, &evon_core::iq_tables::IQ2XXS_GRID),
            iq2xs_lut_u4_buf: build_iq2_lut_u4_buf(device, &evon_core::iq_tables::IQ2XS_GRID),
            iq1s_lut_h4_buf: build_iq1s_lut_h4_buf(device),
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
            dn_iq2_xxs_pre_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_pre_r64")?,
            dn_iq2_xxs_pre_r32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_pre_r32")?,
            dn_iq2_xs_pre_r32_ilp2: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_pre_r32_ilp2")?,
            dn_iq2_xs_pre_r64: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_pre_r64")?,
            moe_route_sort_5np: make(lib_moe, "kernel_evon_moe_route_sort_5np")?,
            gu_iq2_xxs_m2_5n: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_m2_5n")?,
            gu_iq2_xxs_m1_5n: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_m1_5n")?,
            gu_iq1_m_m2_5n: make(lib_moe, "kernel_evon_moe_gu_iq1_m_m2_5n")?,
            gu_iq1_m_m1_5n: make(lib_moe, "kernel_evon_moe_gu_iq1_m_m1_5n")?,
            gu_iq1_s_m2_5o: make(lib_moe, "kernel_evon_moe_gu_iq1_s_m2_5o")?,
            gu_iq1_s_m1_5o: make(lib_moe, "kernel_evon_moe_gu_iq1_s_m1_5o")?,
            dn_iq2_xxs_cap_hot_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_cap_hot_5p")?,
            dn_iq2_xs_cap_hot_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_cap_hot_5p")?,
            dn_iq2_xxs_reg_m1_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_reg_m1_5p")?,
            dn_iq2_xs_reg_m1_5p: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_reg_m1_5p")?,
            moe_sum8_5o: make(lib_moe, "kernel_evon_moe_sum8_5o")?,
            moe_sum8_5o_f16: make(lib_moe, "kernel_evon_moe_sum8_5o_f16")?,
            gu_iq2_xxs_mma_32x8: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_mma_32x8")?,
            dn_iq2_xxs_mma_32x8: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_mma_32x8")?,
            cast_f32_to_f16: make(lib_moe, "kernel_evon_cast_f32_to_f16")?,
            moe_sort_mma16_b1024: make(lib_moe, "kernel_evon_moe_sort_mma16_b1024")?,
            gu_iq2_xxs_h16_32x16: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_h16_32x16")?,
            gu_iq1_s_h16_32x16: make(lib_moe, "kernel_evon_moe_gu_iq1_s_h16_32x16")?,
            gu_iq1_m_h16_32x16: make(lib_moe, "kernel_evon_moe_gu_iq1_m_h16_32x16")?,
            dn_iq2_xxs_h16_32x16: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h16_32x16")?,
            dn_iq2_xs_h16_32x16: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_h16_32x16")?,
            gu_iq2_xxs_h16_16x32: make(lib_moe, "kernel_evon_moe_gu_iq2_xxs_h16_16x32")?,
            gu_iq1_s_h16_16x32: make(lib_moe, "kernel_evon_moe_gu_iq1_s_h16_16x32")?,
            gu_iq1_m_h16_16x32: make(lib_moe, "kernel_evon_moe_gu_iq1_m_h16_16x32")?,
            dn_iq2_xxs_h16_32x32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h16_32x32")?,
            dn_iq2_xxs_h16_64x32: make(lib_moe, "kernel_evon_moe_dn_iq2_xxs_h16_64x32")?,
            dn_iq2_xs_h16_64x32: make(lib_moe, "kernel_evon_moe_dn_iq2_xs_h16_64x32")?,
            chip_profile: crate::ChipProfile::detect(device.name()),
        })
    }

    /// v0.1.36 (`FRN-050`): Vectorized `f32 -> f16` cast (`n_elems` must be a multiple of 4).
    pub fn encode_cast_f32_to_f16(
        &self,
        enc: &ComputeCommandEncoderRef,
        n_elems: u32,
        x_f32: (&BufferRef, u64),
        y_f16: (&BufferRef, u64),
    ) {
        debug_assert!(n_elems.is_multiple_of(4));
        let n_vec4 = n_elems / 4;
        enc.set_compute_pipeline_state(&self.cast_f32_to_f16);
        enc.set_bytes(0, 4, (&n_vec4 as *const u32).cast());
        enc.set_buffer(1, Some(x_f32.0), x_f32.1);
        enc.set_buffer(2, Some(y_f16.0), y_f16.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_vec4.div_ceil(256)), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// v0.1.36 (`FRN-050`): Zero-atomic deterministic stable sort of `exp_ids`.
    /// `mode`: `0` = `32x16` (`M_TILE=16`), `1` = `16x32` (`M_TILE=32`), `2` = hybrid (`lg 16x32 + sm 32x16`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sort_mma16_b1024_mode(
        &self,
        enc: &ComputeCommandEncoderRef,
        exp_ids: (&BufferRef, u64),
        moe_grp: &BufferRef,
        n_tok: u32,
        top_k: u32,
        n_expert: u32,
        mode: u32,
    ) {
        debug_assert!((1..=2048).contains(&n_tok) && top_k == 8 && n_expert <= 256 && mode <= 2);
        debug_assert!(moe_grp.length() >= MOE_GRP_B2048_BYTES);
        let top_k_packed = top_k | (mode << 16);
        let ps_args: [u32; 4] = [
            n_tok,
            top_k_packed,
            n_expert,
            (MOE_GRP_B2048_OFF / 4) as u32,
        ];
        enc.set_compute_pipeline_state(&self.moe_sort_mma16_b1024);
        enc.set_bytes(0, 16, ps_args.as_ptr().cast());
        enc.set_buffer(1, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(2, Some(moe_grp), 0);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// v0.1.36 (`FRN-050`): Convenience wrapper for `encode_sort_mma16_b1024_mode`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sort_mma16_b1024(
        &self,
        enc: &ComputeCommandEncoderRef,
        exp_ids: (&BufferRef, u64),
        moe_grp: &BufferRef,
        n_tok: u32,
        top_k: u32,
        n_expert: u32,
        tile32: bool,
    ) {
        self.encode_sort_mma16_b1024_mode(
            enc,
            exp_ids,
            moe_grp,
            n_tok,
            top_k,
            n_expert,
            u32::from(tile32),
        );
    }

    /// Stage-3n: Dispatches `h16_32x16` (`tile16x32=false`) or `h16_16x32` (`tile16x32=true`) MoE GU indirectly.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gu_h16_indirect_ex(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed_f16: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_mid_f16: (&BufferRef, u64),
        tile16x32: bool,
        desc_rel_off: u64,
        ind_rel_off: u64,
    ) {
        debug_assert!(args.top_k == 8 && moe_grp.length() >= MOE_GRP_B2048_BYTES);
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
        let (pso, lut_buf) = match (tile16x32, args.dtype) {
            (false, 16) => (&self.gu_iq2_xxs_h16_32x16, &self.iq2xxs_lut_u4_buf),
            (false, 19) => (&self.gu_iq1_s_h16_32x16, &self.iq1s_lut_h4_buf),
            (false, 29) => (&self.gu_iq1_m_h16_32x16, &self.iq1s_lut_h4_buf),
            (true, 16) => (&self.gu_iq2_xxs_h16_16x32, &self.iq2xxs_lut_u4_buf),
            (true, 19) => (&self.gu_iq1_s_h16_16x32, &self.iq1s_lut_h4_buf),
            (true, 29) => (&self.gu_iq1_m_h16_16x32, &self.iq1s_lut_h4_buf),
            (_, other) => panic!("unsupported gu_h16 dtype {other}"),
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            mem::size_of::<SplitGuArgs>() as u64,
            (&sargs as *const SplitGuArgs).cast(),
        );
        enc.set_buffer(1, Some(w_gate.0), w_gate.1);
        enc.set_buffer(2, Some(w_up.0), w_up.1);
        enc.set_buffer(3, Some(mixed_f16.0), mixed_f16.1);
        enc.set_buffer(4, Some(moe_grp), MOE_GRP_B2048_OFF + desc_rel_off);
        enc.set_buffer(5, Some(moe_grp), MOE_GRP_B2048_OFF + MOE_GRP_B2048_PKS_OFF);
        enc.set_buffer(6, Some(moe_mid_f16.0), moe_mid_f16.1);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(
            moe_grp,
            MOE_GRP_B2048_OFF + ind_rel_off,
            MTLSize::new(128, 1, 1),
        );
    }

    /// v0.1.36 (`FRN-050`): Dispatches `h16_32x16` (`tile32=false`) or `h16_16x32` (`tile32=true`) MoE GU indirectly.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gu_h16_32x16_indirect(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed_f16: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_mid_f16: (&BufferRef, u64),
        tile32: bool,
    ) {
        self.encode_gu_h16_indirect_ex(
            enc,
            args,
            w_gate,
            w_up,
            mixed_f16,
            moe_grp,
            moe_mid_f16,
            tile32,
            0,
            MOE_GRP_B2048_IND_GU_OFF,
        );
    }

    /// Stage-3n: Dispatches `h16_32x16` (`tile16x32=false`) or chip-specialized `32x32`/`64x32` (`tile16x32=true`) MoE DN indirectly.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_dn_h16_indirect_ex(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid_f16: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        part_out: (&BufferRef, u64),
        tile16x32: bool,
        desc_rel_off: u64,
        ind_rel_off: u64,
    ) {
        debug_assert!(args.top_k == 8 && moe_grp.length() >= MOE_GRP_B2048_BYTES);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SplitDnArgs {
            n_embd: u32,
            n_ff: u32,
            top_k: u32,
            _pad: u32,
            expert_bytes: u64,
        }
        let sargs = SplitDnArgs {
            n_embd: args.n,
            n_ff: args.k,
            top_k: args.top_k,
            _pad: 0,
            expert_bytes: args.expert_bytes,
        };
        let (pso, lut_buf, eff_ind_off, tpg) = match (tile16x32, self.chip_profile, args.dtype) {
            (false, _, 16) => (
                &self.dn_iq2_xxs_h16_32x16,
                &self.iq2xxs_lut_u4_buf,
                ind_rel_off,
                128u64,
            ),
            (false, _, 17) => (
                &self.dn_iq2_xs_h16_32x16,
                &self.iq2xs_lut_u4_buf,
                ind_rel_off,
                128u64,
            ),
            (true, crate::ChipProfile::M2Max38c, 16) => (
                &self.dn_iq2_xxs_h16_32x32,
                &self.iq2xxs_lut_u4_buf,
                MOE_GRP_B2048_IND_DN32_OFF,
                128u64,
            ),
            (true, _, 16) => (
                &self.dn_iq2_xxs_h16_64x32,
                &self.iq2xxs_lut_u4_buf,
                MOE_GRP_B2048_IND_DN64_OFF,
                256u64,
            ),
            (true, _, 17) => (
                &self.dn_iq2_xs_h16_64x32,
                &self.iq2xs_lut_u4_buf,
                MOE_GRP_B2048_IND_DN64_OFF,
                256u64,
            ),
            (_, _, other) => panic!("unsupported dn_h16 dtype {other}"),
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            mem::size_of::<SplitDnArgs>() as u64,
            (&sargs as *const SplitDnArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid_f16.0), moe_mid_f16.1);
        enc.set_buffer(3, Some(moe_grp), MOE_GRP_B2048_OFF + desc_rel_off);
        enc.set_buffer(4, Some(moe_grp), MOE_GRP_B2048_OFF + MOE_GRP_B2048_PKS_OFF);
        enc.set_buffer(5, Some(exp_w.0), exp_w.1);
        enc.set_buffer(6, Some(part_out.0), part_out.1);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(
            moe_grp,
            MOE_GRP_B2048_OFF + eff_ind_off,
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// v0.1.36 (`FRN-050`): Dispatches `h16_32x16` (`tile32=false`) or `h16_16x32` (`tile32=true`) MoE DN indirectly.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_dn_h16_32x16_indirect(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid_f16: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        part_out: (&BufferRef, u64),
        tile32: bool,
    ) {
        self.encode_dn_h16_indirect_ex(
            enc,
            args,
            w_down,
            moe_mid_f16,
            exp_w,
            moe_grp,
            part_out,
            tile32,
            0,
            MOE_GRP_B2048_IND_DN_OFF,
        );
    }

    /// v0.1.36 (`FRN-050`): Dispatches `moe_sum8_5o_f16` (reads `half` `part_out`, FP32 accum).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sum8_5o_f16_at(
        &self,
        enc: &ComputeCommandEncoderRef,
        n: u32,
        n_tok: u32,
        part_out: (&BufferRef, u64),
        shexp: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.moe_sum8_5o_f16);
        enc.set_bytes(0, 4, (&n as *const u32).cast());
        enc.set_buffer(1, Some(part_out.0), part_out.1);
        enc.set_buffer(2, Some(shexp.0), shexp.1);
        enc.set_buffer(3, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n.div_ceil(256)), u64::from(n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Dispatches `moe_sum8_5o` with explicit buffer offsets (supports aliased `phase_arena`).
    pub fn encode_sum8_5o_at(
        &self,
        enc: &ComputeCommandEncoderRef,
        n_embd: u32,
        n_tok: u32,
        part_out: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.moe_sum8_5o);
        enc.set_bytes(0, 4, (&n_embd as *const u32).cast());
        enc.set_buffer(1, Some(part_out.0), part_out.1);
        enc.set_buffer(2, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(3, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_embd.div_ceil(256)), u64::from(n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Stage 2C-5N/5P/v0.1.4/v0.1.28/v0.1.30: Encodes fused top-8 routing + unified `5N`/`5P`/`MMA` sort
    /// into disjoint 256B-aligned regions `moe_grp[0..12320]` (`5N`), `moe_grp[12544..26912]` (`5P`),
    /// and `moe_grp[27136..35360]` (`MMA` hot buckets `c>=6`) for `n_tok = 1..=128`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_route_sort_5np_mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_logits: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        n_tok: u32,
        top_k: u32,
        n_expert: u32,
        from_exp_ids: bool,
        split_gu_mma: bool,
        split_dn_mma: bool,
    ) {
        debug_assert!((1..=128).contains(&n_tok) && top_k == 8 && n_expert <= 256);
        debug_assert!(moe_grp.length() >= MOE_GRP_MMA_OFF + 8_224);
        let flags = u32::from(from_exp_ids)
            | (u32::from(split_gu_mma) << 1)
            | (u32::from(split_dn_mma) << 2);
        let ps_args: [u32; 4] = [n_tok, top_k, n_expert, flags];
        enc.set_compute_pipeline_state(&self.moe_route_sort_5np);
        enc.set_bytes(0, 16, ps_args.as_ptr().cast());
        enc.set_buffer(1, Some(router_logits.0), router_logits.1);
        enc.set_buffer(2, Some(exp_ids.0), exp_ids.1);
        enc.set_buffer(3, Some(exp_w.0), exp_w.1);
        enc.set_buffer(4, Some(moe_grp), 0);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Stage 2C-5N/5P/v0.1.4: Encodes the fused top-8 routing + unified `5N`/`5P` sort
    /// into disjoint 256B-aligned regions `moe_grp[0..8224]` (`5N`) and `moe_grp[8448..16672]` (`5P`).
    /// When `from_exp_ids` is `false`, routes from `router_logits` (bit-exact with
    /// `kernel_evon_moe_route_top8_batch`) and writes `exp_ids` and `exp_w`.
    /// When `from_exp_ids` is `true`, reads precomputed `exp_ids` and skips `router_logits`/`exp_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_route_sort_5np(
        &self,
        enc: &ComputeCommandEncoderRef,
        router_logits: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        n_tok: u32,
        top_k: u32,
        n_expert: u32,
        from_exp_ids: bool,
    ) {
        self.encode_route_sort_5np_mma(
            enc,
            router_logits,
            exp_ids,
            exp_w,
            moe_grp,
            n_tok,
            top_k,
            n_expert,
            from_exp_ids,
            false,
            false,
        );
    }

    /// Stage 2C-5N + v0.1.28 (`FRN-035`): Dispatches optional `IQ2_XXS` `32x8` MMA hot buckets
    /// (`c>=6`) followed by remainder split `M=2`/`M=1` gate+up+SiLU from presorted `moe_grp`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed_in: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_mid_out: (&BufferRef, u64),
        use_mma: bool,
    ) {
        debug_assert!(args.top_k == 8 && matches!(args.dtype, 16 | 19 | 29));
        debug_assert!(moe_grp.length() >= 12_320);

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
        if use_mma && args.dtype == 16 {
            debug_assert!(moe_grp.length() >= MOE_GRP_MMA_OFF + 8_224);
            enc.set_compute_pipeline_state(&self.gu_iq2_xxs_mma_32x8);
            enc.set_bytes(
                0,
                mem::size_of::<SplitGuArgs>() as u64,
                (&sargs as *const SplitGuArgs).cast(),
            );
            enc.set_buffer(1, Some(w_gate.0), w_gate.1);
            enc.set_buffer(2, Some(w_up.0), w_up.1);
            enc.set_buffer(3, Some(mixed_in.0), mixed_in.1);
            enc.set_buffer(4, Some(moe_grp), MOE_GRP_MMA_OFF);
            enc.set_buffer(5, Some(moe_grp), MOE_GRP_MMA_OFF + MOE_GRP_MMA_PKS_OFF);
            enc.set_buffer(6, Some(moe_mid_out.0), moe_mid_out.1);
            enc.set_buffer(7, Some(&self.iq2xxs_lut_u4_buf), 0);
            enc.dispatch_thread_groups_indirect(
                moe_grp,
                MOE_GRP_MMA_OFF + MOE_GRP_MMA_IND_GU_OFF,
                MTLSize::new(128, 1, 1),
            );
        }
        let (p_m2, p_m1, use_lut) = match args.dtype {
            16 => (&self.gu_iq2_xxs_m2_5n, &self.gu_iq2_xxs_m1_5n, true),
            19 => (&self.gu_iq1_s_m2_5o, &self.gu_iq1_s_m1_5o, false),
            _ => (&self.gu_iq1_m_m2_5n, &self.gu_iq1_m_m1_5n, false),
        };
        for (pso, work_off, ind_off) in [
            (p_m2, 0u64, MOE_GRP_5N_IND_P_OFF),
            (p_m1, MOE_GRP_5N_SINGLES_OFF, MOE_GRP_5N_IND_S_OFF),
        ] {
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

    /// Stage 2C-5N: Dispatches split `M=2`/`M=1` gate+up+SiLU assuming `moe_grp[0..8224]`
    /// has already been sorted and synchronized via a memory barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gate_up_silu_split_m12_5n_presorted_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeGateUpArgs,
        w_gate: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        mixed_in: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_mid_out: (&BufferRef, u64),
    ) {
        self.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
            enc,
            args,
            w_gate,
            w_up,
            mixed_in,
            moe_grp,
            moe_mid_out,
            false,
        );
    }

    /// Stage 2C-5N: Encodes fused `5N`/`5P` sort (`from_exp_ids = true`) + split `M=2`/`M=1`
    /// gate+up+SiLU for `IQ2_XXS` (16), `IQ1_S` (19), and `IQ1_M` (29) at `n_tok = 24..=128,
    /// top_k = 8, n_expert <= 256`. Requires `moe_grp >= MOE_GRP_BYTES` (`48 KiB`).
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
        let use_mma = n_tok == crate::BATCH_MAX as u32 && args.dtype == 16;
        self.encode_route_sort_5np_mma(
            enc, exp_ids, exp_ids, exp_ids, moe_grp, n_tok, args.top_k, 256, true, use_mma, false,
        );
        enc.memory_barrier_with_resources(&[moe_grp]);
        self.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
            enc,
            args,
            w_gate,
            w_up,
            mixed_in,
            moe_grp,
            moe_mid_out,
            use_mma,
        );
    }

    /// Stage 2C-5P + v0.1.28 (`FRN-034`): Dispatches optional `IQ2_XXS` `32x8` MMA hot buckets
    /// (`c>=6`) followed by remainder capped L1-hot `M=2` + register-only `M=1` + exact `sum8`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_cap_5p_presorted_mma_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_grp_off: u64,
        part_out: &BufferRef,
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
        use_mma: bool,
    ) {
        self.encode_down_merge_cap_5p_presorted_mma_batch_at(
            enc,
            args,
            w_down,
            moe_mid,
            exp_w,
            moe_grp,
            moe_grp_off,
            (part_out, 0),
            shexp_in,
            blk_out,
            n_tok,
            use_mma,
        );
    }

    /// Same as [`Self::encode_down_merge_cap_5p_presorted_mma_batch`] with an explicit byte offset
    /// on `part_out` (for aliased `phase_arena` scratch in `v0.1.36`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_cap_5p_presorted_mma_batch_at(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_grp_off: u64,
        part_out: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
        use_mma: bool,
    ) {
        debug_assert!(
            (1..=128).contains(&n_tok)
                && args.k == 512
                && args.top_k == 8
                && matches!(args.dtype, 16 | 17)
                && args.has_shexp == 1
        );
        debug_assert!(moe_grp_off.is_multiple_of(256) && moe_grp.length() >= moe_grp_off + 14_368);
        debug_assert!(
            part_out.0.length() >= part_out.1 + u64::from(n_tok) * 8 * u64::from(args.n) * 4
        );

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
        if use_mma && args.dtype == 16 {
            debug_assert!(moe_grp.length() >= MOE_GRP_MMA_OFF + 8_224);
            enc.set_compute_pipeline_state(&self.dn_iq2_xxs_mma_32x8);
            enc.set_bytes(
                0,
                mem::size_of::<DnCapArgs>() as u64,
                (&dargs as *const DnCapArgs).cast(),
            );
            enc.set_buffer(1, Some(w_down.0), w_down.1);
            enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
            enc.set_buffer(3, Some(moe_grp), MOE_GRP_MMA_OFF);
            enc.set_buffer(4, Some(moe_grp), MOE_GRP_MMA_OFF + MOE_GRP_MMA_PKS_OFF);
            enc.set_buffer(5, Some(exp_w.0), exp_w.1);
            enc.set_buffer(6, Some(part_out.0), part_out.1);
            enc.set_buffer(7, Some(&self.iq2xxs_lut_u4_buf), 0);
            enc.dispatch_thread_groups_indirect(
                moe_grp,
                MOE_GRP_MMA_OFF + MOE_GRP_MMA_IND_DN_OFF,
                MTLSize::new(128, 1, 1),
            );
        }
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
        enc.set_buffer(3, Some(moe_grp), moe_grp_off + MOE_GRP_5P_ED_OFF);
        enc.set_buffer(4, Some(moe_grp), moe_grp_off);
        enc.set_buffer(5, Some(exp_w.0), exp_w.1);
        enc.set_buffer(6, Some(part_out.0), part_out.1);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(
            moe_grp,
            moe_grp_off + MOE_GRP_5P_IND_HOT_OFF,
            MTLSize::new(128, 1, 1),
        );

        enc.set_compute_pipeline_state(p_m1);
        enc.set_bytes(
            0,
            mem::size_of::<DnCapArgs>() as u64,
            (&dargs as *const DnCapArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(moe_mid.0), moe_mid.1);
        enc.set_buffer(3, Some(moe_grp), moe_grp_off + MOE_GRP_5P_E1_OFF);
        enc.set_buffer(4, Some(moe_grp), moe_grp_off + MOE_GRP_5P_P1_OFF);
        enc.set_buffer(5, Some(exp_w.0), exp_w.1);
        enc.set_buffer(6, Some(part_out.0), part_out.1);
        enc.set_buffer(7, Some(lut_buf), 0);
        enc.dispatch_thread_groups_indirect(
            moe_grp,
            moe_grp_off + MOE_GRP_5P_IND_M1_OFF,
            MTLSize::new(128, 1, 1),
        );

        enc.memory_barrier_with_resources(&[part_out.0]);
        let n_embd = args.n;
        enc.set_compute_pipeline_state(&self.moe_sum8_5o);
        enc.set_bytes(0, 4, (&n_embd as *const u32).cast());
        enc.set_buffer(1, Some(part_out.0), part_out.1);
        enc.set_buffer(2, Some(shexp_in.0), shexp_in.1);
        enc.set_buffer(3, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_embd.div_ceil(256)), u64::from(n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Same as [`Self::encode_down_merge_cap_5p_batch`] with an explicit `part_out` offset.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_cap_5p_batch_at(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_ids: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        part_out: (&BufferRef, u64),
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
    ) {
        let use_mma = n_tok == crate::BATCH_MAX as u32 && args.dtype == 16;
        self.encode_route_sort_5np_mma(
            enc, exp_ids, exp_ids, exp_ids, moe_grp, n_tok, args.top_k, 256, true, false, use_mma,
        );
        enc.memory_barrier_with_resources(&[moe_grp]);
        self.encode_down_merge_cap_5p_presorted_mma_batch_at(
            enc,
            args,
            w_down,
            moe_mid,
            exp_w,
            moe_grp,
            MOE_GRP_5P_OFF,
            part_out,
            shexp_in,
            blk_out,
            n_tok,
            use_mma,
        );
    }

    /// Stage 2C-5P: Dispatches capped L1-hot `M=2` + register-only `M=1` (`ng=12`) + exact
    /// `sum8` (`0.000e0`) assuming `moe_grp[moe_grp_off .. moe_grp_off + 8224]` has already
    /// been sorted and synchronized via a memory barrier. Safe in-place when `shexp_in == blk_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_down_merge_cap_5p_presorted_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &MoeDownMergeArgs,
        w_down: (&BufferRef, u64),
        moe_mid: (&BufferRef, u64),
        exp_w: (&BufferRef, u64),
        moe_grp: &BufferRef,
        moe_grp_off: u64,
        part_out: &BufferRef,
        shexp_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        n_tok: u32,
    ) {
        self.encode_down_merge_cap_5p_presorted_mma_batch(
            enc,
            args,
            w_down,
            moe_mid,
            exp_w,
            moe_grp,
            moe_grp_off,
            part_out,
            shexp_in,
            blk_out,
            n_tok,
            false,
        );
    }

    /// Stage 2C-5P: Encodes fused `5N`/`5P` sort (`from_exp_ids = true`, `cap=3`) + indirect
    /// `IQ2_XXS`/`IQ2_XS` DN L1-hot `M=2` + register-only `M=1` (`ng=12`) + exact `sum8`
    /// (`0.000e0`). Requires `moe_grp >= 24576 B` (`5P` at `+8448`) and `part_out >= n_tok * 8 * n_embd * 4 B`.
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
        let use_mma = n_tok == crate::BATCH_MAX as u32 && args.dtype == 16;
        self.encode_route_sort_5np_mma(
            enc, exp_ids, exp_ids, exp_ids, moe_grp, n_tok, args.top_k, 256, true, false, use_mma,
        );
        enc.memory_barrier_with_resources(&[moe_grp]);
        self.encode_down_merge_cap_5p_presorted_mma_batch(
            enc,
            args,
            w_down,
            moe_mid,
            exp_w,
            moe_grp,
            MOE_GRP_5P_OFF,
            part_out,
            shexp_in,
            blk_out,
            n_tok,
            use_mma,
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
        let (pipe, grid_tgs, tpg) = match args.dtype {
            16 => (&self.gu_iq2_xxs, n_tgs, threads_per_tg),
            19 => (&self.gu_iq1_s, n_tgs, threads_per_tg),
            29 => (&self.gu_iq1_m, n_tgs, threads_per_tg),
            _ => {
                debug_assert_eq!(
                    args.dtype, 12,
                    "kernel_evon_moe_gate_up_silu is Q4_K-only (dtype=12)"
                );
                debug_assert_eq!(args.k % 256, 0);
                (
                    &self.gate_up_silu,
                    u64::from(args.top_k) * u64::from(args.n_ff.div_ceil(4)),
                    128,
                )
            }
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
        enc.dispatch_thread_groups(MTLSize::new(grid_tgs, 1, 1), MTLSize::new(tpg, 1, 1));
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
            "pre_sp_r16" => (&self.gu_iq2_xxs_pre_sp_r16, 128u64, true),
            "pre_i2_r16" => (&self.gu_iq2_xxs_pre_i2_r16, 128u64, true),
            "pre_sp_r32" => (&self.gu_iq2_xxs_pre_sp_r32, 128u64, true),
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
            "pre_sp_r16" => (&self.gu_iq2_xxs_routed_pre_sp_r16, 128u64, true),
            "pre_i2_r16" => (&self.gu_iq2_xxs_routed_pre_i2_r16, 128u64, true),
            "pre_sp_r32" => (&self.gu_iq2_xxs_routed_pre_sp_r32, 128u64, true),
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
            (19, "p81h_i2_r16") => (&self.gu_iq1_s_p81h_i2_r16, 128u64),
            (19, "p81h_i2_r32") => (&self.gu_iq1_s_p81h_i2_r32, 128u64),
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
            (19, "p81h_i2_r16") => (&self.gu_iq1_s_routed_p81h_i2_r16, 128u64),
            (19, "p81h_i2_r32") => (&self.gu_iq1_s_routed_p81h_i2_r32, 128u64),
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
        let (pipe, grid_tgs, tpg) = match args.dtype {
            16 => (&self.dn_iq2_xxs, n_tgs, threads_per_tg),
            17 => (&self.dn_iq2_xs, n_tgs, threads_per_tg),
            _ => {
                debug_assert_eq!(
                    args.dtype, 12,
                    "kernel_evon_moe_down_merge is Q4_K-only (dtype=12)"
                );
                assert!(
                    args.dtype == 12 && args.k == 512 && args.top_k == 8,
                    "kernel_evon_moe_down_merge requires Q4_K k=512 top_k=8 (got dtype={} k={} top_k={})",
                    args.dtype,
                    args.k,
                    args.top_k
                );
                (&self.down_merge, u64::from(args.n.div_ceil(8)), 128)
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
        enc.dispatch_thread_groups(MTLSize::new(grid_tgs, 1, 1), MTLSize::new(tpg, 1, 1));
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

        // 2) IQ2_XXS moe_gu (direct + routed) bit-exact vs reference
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
                moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc,
                    "pre_sp_r16",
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
            for var in ["pre_sp_r16", "pre_i2_r16", "pre_sp_r32"] {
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
            {
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_down_merge_batch(
                    enc,
                    &args,
                    (&b_wd, 0),
                    (&b_mid, 0),
                    (&b_ids, 0),
                    (&b_ew, 0),
                    (&b_shexp, 0),
                    (&b_got, 0),
                    n_tok as u32,
                    64,
                    128,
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
                    "moe_dn_r32_vs_base dt={dt_id} max_abs={err:.3e} tol={tol:.1e}"
                );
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
            // Reference: live primary kernel per dtype (v0.1.15 OCC-025-01 purged t64_ex + t256)
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            match dt_id {
                16 => moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                    enc,
                    "pre_sp_r16",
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
                ),
                19 => moe.encode_gate_up_silu_routed_iq1_b01_batch(
                    enc,
                    "p81h_i2_r16",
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
                ),
                _ => moe.encode_gate_up_silu_routed_iq1_b01_batch(
                    enc,
                    "p81h_qpipe_r16",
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
                ),
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), out_len) };

            let live_vars: &[&str] = match dt_id {
                16 => &["pre_sp_r16", "pre_i2_r16", "pre_sp_r32"],
                19 => &["p81h_i2_r16", "p81h_i2_r32"],
                _ => &["p81h_qpipe_r16", "p81h_qpipe_r32"],
            };
            for &var in live_vars {
                let b_got = dev.new_buffer((out_len * 4) as u64, opts);
                let b_rgot = dev.new_buffer((out_len * 4) as u64, opts);
                let b_oids = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let b_oew = dev.new_buffer((n_tok * 16 * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                if dt_id == 16 {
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
                        16,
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
                        16,
                    );
                } else {
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        var,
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
        let moe_grp = dev.new_buffer(MOE_GRP_BYTES, opts);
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
        let x = fill_f32(&mut seed, 64 * n_embd);
        let moe_mid_in = fill_f32(&mut seed, 64 * top_k * n_ff);
        let exp_w = fill_f32(&mut seed, 64 * 16);
        let shexp = fill_f32(&mut seed, 64 * n_embd);
        let moe_grp = dev.new_buffer(MOE_GRP_BYTES, opts);
        let part_out = dev.new_buffer((64 * 8 * n_embd * 4) as u64, opts);
        let mid_r = dev.new_buffer((64 * top_k * n_ff * 4) as u64, opts);
        let mid_a = dev.new_buffer((64 * top_k * n_ff * 4) as u64, opts);
        let out_r = dev.new_buffer((64 * n_embd * 4) as u64, opts);
        let out_a = dev.new_buffer((64 * n_embd * 4) as u64, opts);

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
            ("uniform64", 64, 0),
            ("skewed63", 63, 1),
            ("degen64", 64, 2),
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
                // Fused 5N+5P sort (from_exp_ids=true) behind a single barrier.
                moe.encode_route_sort_5np(
                    enc2,
                    (&ids, 0),
                    (&ids, 0),
                    (&ids, 0),
                    &moe_grp,
                    nt,
                    top_k as u32,
                    n_exp,
                    true,
                );
                enc2.memory_barrier_with_resources(&[&moe_grp]);
                moe.encode_gate_up_silu_split_m12_5n_presorted_batch(
                    enc2,
                    &ga_1s,
                    (&wg_1s, 0),
                    (&wu_1s, 0),
                    (&x, 0),
                    &moe_grp,
                    (&mid_a, 0),
                );
                moe.encode_down_merge_cap_5p_presorted_batch(
                    enc2,
                    &da_dn,
                    (wd, 0),
                    (&moe_mid_in, 0),
                    (&exp_w, 0),
                    &moe_grp,
                    MOE_GRP_5P_OFF,
                    &part_out,
                    (&out_a, 0),
                    (&out_a, 0),
                    nt,
                );
                enc2.end_encoding();
                cb2.commit();
                cb2.wait_until_completed();
                unsafe {
                    let pa = mid_r.contents().cast::<f32>();
                    let pb = mid_a.contents().cast::<f32>();
                    let mut d_gu = 0usize;
                    for i in 0..(nt as usize * top_k * n_ff) {
                        if (*pa.add(i)).to_bits() != (*pb.add(i)).to_bits() {
                            d_gu += 1;
                        }
                    }
                    assert_eq!(
                        d_gu, 0,
                        "5N+5P concurrent disjoint GU dt={dt} {case}: {d_gu} bit diffs"
                    );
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
                        "5P DN dt={dt} cap3_reg concurrent disjoint {case}: {d_dn} bit diffs"
                    );
                }
            }
        }

        // Verify fused routing + unified 5N/5P sort (from_exp_ids=false) is bit-exact
        // against encode_moe_route_top8_batch for exp_ids, exp_w, 5N GU, and 5P DN across B=24..=64.
        let bt = ctx.batch();
        for nt in [24u32, 32u32, 33u32, 45u32, 63u32, 64u32] {
            let logits = fill_f32(&mut seed, nt as usize * n_exp as usize);
            let r_ids = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
            let r_ew = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
            let f_ids = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
            let f_ew = dev.new_buffer((nt as usize * 16 * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc =
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            bt.encode_moe_route_top8_batch(
                enc,
                &crate::batch::EvbRouteTop8Args {
                    n_tok: nt,
                    n_expert: n_exp,
                    top_k: top_k as u32,
                    _pad: 0,
                },
                (&logits, 0),
                (&r_ids, 0),
                (&r_ew, 0),
            );
            moe.encode_route_sort_5np(
                enc,
                (&logits, 0),
                (&f_ids, 0),
                (&f_ew, 0),
                &moe_grp,
                nt,
                top_k as u32,
                n_exp,
                false,
            );
            enc.memory_barrier_with_resources(&[&r_ids, &r_ew, &f_ids, &f_ew, &moe_grp]);
            moe.encode_gate_up_silu_iq1_b01_batch(
                enc,
                "p81h_i2_r32",
                &ga_1s,
                (&wg_1s, 0),
                (&wu_1s, 0),
                (&x, 0),
                (&r_ids, 0),
                (&mid_r, 0),
                nt,
                38,
            );
            moe.encode_gate_up_silu_split_m12_5n_presorted_batch(
                enc,
                &ga_1s,
                (&wg_1s, 0),
                (&wu_1s, 0),
                (&x, 0),
                &moe_grp,
                (&mid_a, 0),
            );
            let da_xxs = MoeDownMergeArgs {
                k: n_ff as u32,
                n: n_embd as u32,
                top_k: top_k as u32,
                dtype: 16,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: eb_xxs,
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
            moe.encode_down_merge_r32_batch(
                enc,
                &da_xxs,
                (&wd_xxs, 0),
                (&moe_mid_in, 0),
                (&r_ids, 0),
                (&r_ew, 0),
                (&out_r, 0),
                (&out_r, 0),
                nt,
                24,
            );
            moe.encode_down_merge_cap_5p_presorted_batch(
                enc,
                &da_xxs,
                (&wd_xxs, 0),
                (&moe_mid_in, 0),
                (&f_ew, 0),
                &moe_grp,
                MOE_GRP_5P_OFF,
                &part_out,
                (&out_a, 0),
                (&out_a, 0),
                nt,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let p_ri = r_ids.contents().cast::<u32>();
                let p_fi = f_ids.contents().cast::<u32>();
                let p_rw = r_ew.contents().cast::<f32>();
                let p_fw = f_ew.contents().cast::<f32>();
                for b in 0..nt as usize {
                    for k in 0..top_k {
                        let idx = b * 16 + k;
                        assert_eq!(
                            *p_ri.add(idx),
                            *p_fi.add(idx),
                            "fused route_sort_5np exp_ids mismatch nt={nt} b={b} k={k}"
                        );
                        assert_eq!(
                            (*p_rw.add(idx)).to_bits(),
                            (*p_fw.add(idx)).to_bits(),
                            "fused route_sort_5np exp_w mismatch nt={nt} b={b} k={k}"
                        );
                    }
                }
                let pa = mid_r.contents().cast::<f32>();
                let pb = mid_a.contents().cast::<f32>();
                let mut d_gu = 0usize;
                for i in 0..(nt as usize * top_k * n_ff) {
                    if (*pa.add(i)).to_bits() != (*pb.add(i)).to_bits() {
                        d_gu += 1;
                    }
                }
                assert_eq!(d_gu, 0, "fused route_sort_5np GU nt={nt}: {d_gu} bit diffs");
                let qa = out_r.contents().cast::<f32>();
                let qb = out_a.contents().cast::<f32>();
                let mut d_dn = 0usize;
                for i in 0..(nt as usize * n_embd) {
                    if (*qa.add(i)).to_bits() != (*qb.add(i)).to_bits() {
                        d_dn += 1;
                    }
                }
                assert_eq!(d_dn, 0, "fused route_sort_5np DN nt={nt}: {d_dn} bit diffs");
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0128_moe_iq2_xxs_mma_32x8_and_asymmetric_sort_parity() {
        let Some(ctx) = crate::EvonMetalContext::new().ok() else {
            return;
        };
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (nt, top_k, n_exp, n_embd, n_ff) = (64usize, 8usize, 256usize, 2048usize, 512usize);
        let eb_gu = n_ff * (n_embd / 256) * 66;
        let eb_dn = n_embd * (n_ff / 256) * 66;

        let fill = |n: usize, seed0: u64, stride: usize, scale_u16: u16| -> metal::Buffer {
            let mut s = seed0;
            let mut v = vec![0u8; n];
            for (i, b) in v.iter_mut().enumerate() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
                if i % stride == 0 {
                    *b = (scale_u16 & 0xFF) as u8;
                } else if i % stride == 1 {
                    *b = (scale_u16 >> 8) as u8;
                }
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), v.len() as u64, opts)
        };
        let wg = fill(n_exp * eb_gu, 0xA101, 66, 0x1400);
        let wu = fill(n_exp * eb_gu, 0xA102, 66, 0x1400);
        let wd = fill(n_exp * eb_dn, 0xA103, 66, 0x1400);
        let mixed_v: Vec<f32> = (0..(nt * n_embd))
            .map(|i| ((i as f32) * 0.017).sin() * 0.15)
            .collect();
        let mixed =
            dev.new_buffer_with_data(mixed_v.as_ptr().cast(), (mixed_v.len() * 4) as u64, opts);
        let shexp_v: Vec<f32> = (0..(nt * n_embd))
            .map(|i| ((i as f32) * 0.009).cos() * 0.05)
            .collect();
        let shexp =
            dev.new_buffer_with_data(shexp_v.as_ptr().cast(), (shexp_v.len() * 4) as u64, opts);

        // Skewed router logits so hot experts hit c >= 6 (triggers MMA buckets + remainders).
        let mut rl_v = vec![0.0f32; nt * n_exp];
        let mut s = 0x2028_0128_CAFE_BABEu64;
        for b in 0..nt {
            for e in 0..n_exp {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bias = if e < 16 {
                    4.0
                } else if e < 48 {
                    1.5
                } else {
                    0.0
                };
                rl_v[b * n_exp + e] = bias + ((s >> 40) as f32) / (1u64 << 24) as f32;
            }
        }
        let rl = dev.new_buffer_with_data(rl_v.as_ptr().cast(), (rl_v.len() * 4) as u64, opts);
        let exp_ids = dev.new_buffer((nt * 16 * 4) as u64, opts);
        let exp_w = dev.new_buffer((nt * 16 * 4) as u64, opts);
        let grp_r = dev.new_buffer(MOE_GRP_BYTES, opts);
        let grp_m = dev.new_buffer(MOE_GRP_BYTES, opts);
        let mid_r = dev.new_buffer((nt * top_k * n_ff * 4) as u64, opts);
        let mid_m = dev.new_buffer((nt * top_k * n_ff * 4) as u64, opts);
        let part_r = dev.new_buffer((nt * top_k * n_embd * 4) as u64, opts);
        let part_m = dev.new_buffer((nt * top_k * n_embd * 4) as u64, opts);
        let out_r = dev.new_buffer((nt * n_embd * 4) as u64, opts);
        let out_m = dev.new_buffer((nt * n_embd * 4) as u64, opts);

        let gu_args = MoeGateUpArgs {
            k: n_embd as u32,
            n_ff: n_ff as u32,
            top_k: top_k as u32,
            dtype: 16,
            expert_bytes: eb_gu as u64,
        };
        let dn_args = MoeDownMergeArgs {
            k: n_ff as u32,
            n: n_embd as u32,
            top_k: top_k as u32,
            dtype: 16,
            has_shexp: 1,
            _pad: 0,
            expert_bytes: eb_dn as u64,
        };

        // Test all 3 MMA flag modes incl. asymmetric (false, true) and (true, false)
        for (split_gu, split_dn) in [(true, true), (false, true), (true, false)] {
            unsafe {
                std::slice::from_raw_parts_mut(mid_r.contents().cast::<f32>(), nt * top_k * n_ff)
                    .fill(f32::NAN);
                std::slice::from_raw_parts_mut(mid_m.contents().cast::<f32>(), nt * top_k * n_ff)
                    .fill(f32::NAN);
                std::slice::from_raw_parts_mut(out_r.contents().cast::<f32>(), nt * n_embd)
                    .fill(f32::NAN);
                std::slice::from_raw_parts_mut(out_m.contents().cast::<f32>(), nt * n_embd)
                    .fill(f32::NAN);
            }
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            moe.encode_route_sort_5np_mma(
                enc,
                (&rl, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_r,
                nt as u32,
                top_k as u32,
                n_exp as u32,
                false,
                false,
                false,
            );
            enc.memory_barrier_with_resources(&[&grp_r, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_r,
                (&mid_r, 0),
                false,
            );
            enc.memory_barrier_with_resources(&[&mid_r]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (&mid_r, 0),
                (&exp_w, 0),
                &grp_r,
                MOE_GRP_5P_OFF,
                &part_r,
                (&shexp, 0),
                (&out_r, 0),
                nt as u32,
                false,
            );

            moe.encode_route_sort_5np_mma(
                enc,
                (&rl, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_m,
                nt as u32,
                top_k as u32,
                n_exp as u32,
                false,
                split_gu,
                split_dn,
            );
            enc.memory_barrier_with_resources(&[&grp_m, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_m,
                (&mid_m, 0),
                split_gu,
            );
            enc.memory_barrier_with_resources(&[&mid_m]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (&mid_m, 0),
                (&exp_w, 0),
                &grp_m,
                MOE_GRP_5P_OFF,
                &part_m,
                (&shexp, 0),
                (&out_m, 0),
                nt as u32,
                split_dn,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            unsafe {
                let gm = std::slice::from_raw_parts(
                    grp_m.contents().cast::<u32>(),
                    (MOE_GRP_BYTES / 4) as usize,
                );
                let tot_mma = gm[((MOE_GRP_MMA_OFF + MOE_GRP_MMA_IND_GU_OFF) as usize / 4) + 1];
                assert!(tot_mma > 0, "expected hot MMA buckets c>=6, got 0");
                let check = |lbl: &str,
                             a: &metal::BufferRef,
                             b: &metal::BufferRef,
                             n: usize,
                             exact: bool| {
                    let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                    let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
                    let mut mr = 0.0f32;
                    let mut db = 0usize;
                    for (&x, &y) in sa.iter().zip(sb.iter()) {
                        assert!(x.is_finite() && y.is_finite(), "{lbl} non-finite");
                        if x.to_bits() != y.to_bits() {
                            db += 1;
                        }
                        mr = mr.max((x - y).abs() / x.abs().max(y.abs()).max(1.0));
                    }
                    if exact {
                        assert_eq!(
                            db, 0,
                            "{lbl} ({split_gu},{split_dn}) expected bit-exact, got db={db}"
                        );
                    } else {
                        assert!(mr < 1e-4, "{lbl} ({split_gu},{split_dn}) max_rel={mr:.3e}");
                    }
                };
                check("gu", &mid_r, &mid_m, nt * top_k * n_ff, !split_gu);
                check("dn", &out_r, &out_m, nt * n_embd, !split_gu && !split_dn);
            }
        }

        // LAW-054: 50-repeat strict bit-exactness determinism check for MMA sort+GU+DN.
        let run_mma = |mid_buf: &metal::BufferRef, out_buf: &metal::BufferRef| {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            moe.encode_route_sort_5np_mma(
                enc,
                (&rl, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_m,
                nt as u32,
                top_k as u32,
                n_exp as u32,
                false,
                true,
                true,
            );
            enc.memory_barrier_with_resources(&[&grp_m, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_m,
                (mid_buf, 0),
                true,
            );
            enc.memory_barrier_with_resources(&[mid_buf]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (mid_buf, 0),
                (&exp_w, 0),
                &grp_m,
                MOE_GRP_5P_OFF,
                &part_m,
                (&shexp, 0),
                (out_buf, 0),
                nt as u32,
                true,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_mma(&mid_r, &out_r);
        for rep in 1..50 {
            run_mma(&mid_m, &out_m);
            unsafe {
                let mr =
                    std::slice::from_raw_parts(mid_r.contents().cast::<u32>(), nt * top_k * n_ff);
                let mm =
                    std::slice::from_raw_parts(mid_m.contents().cast::<u32>(), nt * top_k * n_ff);
                let or_ = std::slice::from_raw_parts(out_r.contents().cast::<u32>(), nt * n_embd);
                let om = std::slice::from_raw_parts(out_m.contents().cast::<u32>(), nt * n_embd);
                let d_gu = mr.iter().zip(mm.iter()).filter(|(a, b)| a != b).count();
                let d_dn = or_.iter().zip(om.iter()).filter(|(a, b)| a != b).count();
                assert_eq!(
                    d_gu + d_dn,
                    0,
                    "non-deterministic MMA sort/dispatch at rep={rep}: d_gu={d_gu} d_dn={d_dn}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0130_b128_route_sort_5np_mma_parity_and_boundaries() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (n_embd, n_ff, top_k, n_exp) = (2048usize, 512usize, 8usize, 256usize);
        let eb_gu = (n_ff * (n_embd / 256) * 66) as u64;
        let eb_dn = (n_embd * (n_ff / 256) * 66) as u64;

        let mut seed = 0x2030_51A7_9911_0033u64;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let fill_f32 = |s: &mut u64, n: usize| {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = (((next_u64(s) >> 40) as f32) / (1u64 << 24) as f32) - 0.5;
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let fill_iq2 = |s: &mut u64, nb: usize| {
            let mut v = vec![0u8; nb];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % 66 == 0 {
                    0x00
                } else if i % 66 == 1 {
                    0x14
                } else {
                    (next_u64(s) >> 32) as u8
                };
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), nb as u64, opts)
        };

        let mixed = fill_f32(&mut seed, 128 * n_embd);
        let shexp = fill_f32(&mut seed, 128 * n_embd);
        let wg = fill_iq2(&mut seed, n_exp * eb_gu as usize);
        let wu = fill_iq2(&mut seed, n_exp * eb_gu as usize);
        let wd = fill_iq2(&mut seed, n_exp * eb_dn as usize);
        let exp_ids = dev.new_buffer((128 * 16 * 4) as u64, opts);
        let exp_w = dev.new_buffer((128 * 16 * 4) as u64, opts);
        let grp_r = dev.new_buffer(MOE_GRP_BYTES, opts);
        let grp_m = dev.new_buffer(MOE_GRP_BYTES, opts);
        let mid_r = dev.new_buffer((128 * top_k * n_ff * 4) as u64, opts);
        let mid_m = dev.new_buffer((128 * top_k * n_ff * 4) as u64, opts);
        let part_r = dev.new_buffer((128 * top_k * n_embd * 4) as u64, opts);
        let part_m = dev.new_buffer((128 * top_k * n_embd * 4) as u64, opts);
        let out_r = dev.new_buffer((128 * n_embd * 4) as u64, opts);
        let out_m = dev.new_buffer((128 * n_embd * 4) as u64, opts);

        let gu_args = MoeGateUpArgs {
            k: n_embd as u32,
            n_ff: n_ff as u32,
            top_k: top_k as u32,
            dtype: 16,
            expert_bytes: eb_gu,
        };
        let dn_args = MoeDownMergeArgs {
            k: n_ff as u32,
            n: n_embd as u32,
            top_k: top_k as u32,
            dtype: 16,
            has_shexp: 1,
            _pad: 0,
            expert_bytes: eb_dn,
        };

        let mut run_case = |nt: usize, mode: &str| {
            // Build deterministic router logits (skewed zipf or degenerate all-expert-7).
            let mut rl_v = vec![0.0f32; nt * n_exp];
            for b in 0..nt {
                for e in 0..n_exp {
                    let s = next_u64(&mut seed);
                    rl_v[b * n_exp + e] = match mode {
                        "degenerate" => {
                            if e == 7 || (e < 8 && e != 7) {
                                100.0 - (e as f32) * 0.01
                            } else {
                                -100.0
                            }
                        }
                        "single_hot" => {
                            if e < 8 {
                                10.0 - (e as f32) * 0.01
                            } else {
                                -50.0
                            }
                        }
                        _ => {
                            let bias = if e < 12 {
                                4.0
                            } else if e < 48 {
                                1.5
                            } else {
                                0.0
                            };
                            bias + ((s >> 40) as f32) / (1u64 << 24) as f32
                        }
                    };
                }
            }
            let rl = dev.new_buffer_with_data(rl_v.as_ptr().cast(), (rl_v.len() * 4) as u64, opts);

            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            // Scalar reference via from_exp_ids=false, split_mma=false.
            moe.encode_route_sort_5np_mma(
                enc,
                (&rl, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_r,
                nt as u32,
                top_k as u32,
                n_exp as u32,
                false,
                false,
                false,
            );
            enc.memory_barrier_with_resources(&[&grp_r, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_r,
                (&mid_r, 0),
                false,
            );
            enc.memory_barrier_with_resources(&[&mid_r]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (&mid_r, 0),
                (&exp_w, 0),
                &grp_r,
                MOE_GRP_5P_OFF,
                &part_r,
                (&shexp, 0),
                (&out_r, 0),
                nt as u32,
                false,
            );

            // MMA path (split_gu=true, split_dn=true).
            moe.encode_route_sort_5np_mma(
                enc,
                (&rl, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_m,
                nt as u32,
                top_k as u32,
                n_exp as u32,
                false,
                true,
                true,
            );
            enc.memory_barrier_with_resources(&[&grp_m, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_m,
                (&mid_m, 0),
                true,
            );
            enc.memory_barrier_with_resources(&[&mid_m]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (&mid_m, 0),
                (&exp_w, 0),
                &grp_m,
                MOE_GRP_5P_OFF,
                &part_m,
                (&shexp, 0),
                (&out_m, 0),
                nt as u32,
                true,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            unsafe {
                let gm = std::slice::from_raw_parts(
                    grp_m.contents().cast::<u32>(),
                    (MOE_GRP_BYTES / 4) as usize,
                );
                let tot_mma = gm[((MOE_GRP_MMA_OFF + MOE_GRP_MMA_IND_GU_OFF) as usize / 4) + 1];
                assert!(
                    tot_mma > 0 && tot_mma <= 256,
                    "nt={nt} {mode}: tot_mma={tot_mma}"
                );
                let tot_ed = gm[((MOE_GRP_5P_OFF + MOE_GRP_5P_IND_HOT_OFF) as usize / 4) + 1];
                assert!(tot_ed <= 512, "nt={nt} {mode}: tot_ed={tot_ed}");
                for (lbl, a, b, n) in [
                    ("gu", &mid_r, &mid_m, nt * top_k * n_ff),
                    ("dn", &out_r, &out_m, nt * n_embd),
                ] {
                    let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                    let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
                    let mut ma = 0.0f32;
                    let mut mr = 0.0f32;
                    let mut mv = 0.0f32;
                    for (&x, &y) in sa.iter().zip(sb.iter()) {
                        assert!(
                            x.is_finite() && y.is_finite(),
                            "nt={nt} {mode} {lbl} non-finite"
                        );
                        let diff = (x - y).abs();
                        ma = ma.max(diff);
                        mr = mr.max(diff / x.abs().max(y.abs()).max(1.0));
                        mv = mv.max(x.abs().max(y.abs()));
                    }
                    assert!(
                        mr < 1e-4 && ma < 1e-3,
                        "nt={nt} {mode} {lbl} max_rel={mr:.3e} max_abs={ma:.3e} max_val={mv:.3e}"
                    );
                }
            }
            rl
        };

        for nt in [65usize, 97, 127, 128] {
            let _ = run_case(nt, "zipf");
        }
        // True c=1024 degenerate single-expert stress via from_exp_ids=true (scalar db==0 + MMA).
        let degen_ids_v = {
            let mut v = vec![0u32; 128 * 16];
            for b in 0..128usize {
                for s in 0..top_k {
                    v[b * 16 + s] = 7u32;
                }
            }
            v
        };
        let degen_ids = dev.new_buffer_with_data(
            degen_ids_v.as_ptr().cast(),
            (degen_ids_v.len() * 4) as u64,
            opts,
        );
        let degen_w_v = vec![0.125f32; 128 * 16];
        let degen_w = dev.new_buffer_with_data(
            degen_w_v.as_ptr().cast(),
            (degen_w_v.len() * 4) as u64,
            opts,
        );
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        moe.encode_route_sort_5np_mma(
            enc,
            (&degen_ids, 0),
            (&degen_ids, 0),
            (&degen_w, 0),
            &grp_r,
            128,
            8,
            256,
            true,
            false,
            false,
        );
        enc.memory_barrier_with_resources(&[&grp_r]);
        moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
            enc,
            &gu_args,
            (&wg, 0),
            (&wu, 0),
            (&mixed, 0),
            &grp_r,
            (&mid_r, 0),
            false,
        );
        enc.memory_barrier_with_resources(&[&mid_r]);
        moe.encode_down_merge_cap_5p_presorted_mma_batch(
            enc,
            &dn_args,
            (&wd, 0),
            (&mid_r, 0),
            (&degen_w, 0),
            &grp_r,
            MOE_GRP_5P_OFF,
            &part_r,
            (&shexp, 0),
            (&out_r, 0),
            128,
            false,
        );
        // Second scalar run with precomputed path vs encode_gate_up_silu_split_m12_5n_batch
        moe.encode_route_sort_5np_mma(
            enc,
            (&degen_ids, 0),
            (&degen_ids, 0),
            (&degen_w, 0),
            &grp_m,
            128,
            8,
            256,
            true,
            true,
            true,
        );
        enc.memory_barrier_with_resources(&[&grp_m]);
        moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
            enc,
            &gu_args,
            (&wg, 0),
            (&wu, 0),
            (&mixed, 0),
            &grp_m,
            (&mid_m, 0),
            true,
        );
        enc.memory_barrier_with_resources(&[&mid_m]);
        moe.encode_down_merge_cap_5p_presorted_mma_batch(
            enc,
            &dn_args,
            (&wd, 0),
            (&mid_m, 0),
            (&degen_w, 0),
            &grp_m,
            MOE_GRP_5P_OFF,
            &part_m,
            (&shexp, 0),
            (&out_m, 0),
            128,
            true,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        unsafe {
            let gm = std::slice::from_raw_parts(
                grp_m.contents().cast::<u32>(),
                (MOE_GRP_BYTES / 4) as usize,
            );
            let tot_mma = gm[((MOE_GRP_MMA_OFF + MOE_GRP_MMA_IND_GU_OFF) as usize / 4) + 1];
            assert_eq!(
                tot_mma, 128,
                "c=1024 degenerate must emit exactly 128 MMA tiles"
            );
            for (lbl, a, b, n) in [
                ("degen_gu", &mid_r, &mid_m, 128 * top_k * n_ff),
                ("degen_dn", &out_r, &out_m, 128 * n_embd),
            ] {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
                let mut ma = 0.0f32;
                let mut mr = 0.0f32;
                let mut mv = 0.0f32;
                for (&x, &y) in sa.iter().zip(sb.iter()) {
                    assert!(x.is_finite() && y.is_finite(), "{lbl} non-finite");
                    let diff = (x - y).abs();
                    ma = ma.max(diff);
                    mr = mr.max(diff / x.abs().max(y.abs()).max(1.0));
                    mv = mv.max(x.abs().max(y.abs()));
                }
                assert!(
                    mr < 1e-4 && ma < 1e-3,
                    "{lbl} max_rel={mr:.3e} max_abs={ma:.3e} max_val={mv:.3e}"
                );
            }
        }

        // Exact scalar db==0 across nt=65,97,127,128 vs encode_gate_up_silu_iq2_algsgn_batch
        for nt in [65usize, 97, 127, 128] {
            let mut ids_v = vec![0u32; nt * 16];
            for b in 0..nt {
                for s in 0..top_k {
                    ids_v[b * 16 + s] = ((b * 17 + s * 31) % n_exp) as u32;
                }
            }
            let ids =
                dev.new_buffer_with_data(ids_v.as_ptr().cast(), (ids_v.len() * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            moe.encode_gate_up_silu_iq2_algsgn_batch(
                enc,
                "pre_sp_r32",
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                (&ids, 0),
                (&mid_r, 0),
                nt as u32,
                38,
            );
            moe.encode_route_sort_5np_mma(
                enc,
                (&ids, 0),
                (&ids, 0),
                (&degen_w, 0),
                &grp_m,
                nt as u32,
                8,
                256,
                true,
                false,
                false,
            );
            enc.memory_barrier_with_resources(&[&grp_m]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_m,
                (&mid_m, 0),
                false,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(mid_r.contents().cast::<u32>(), nt * top_k * n_ff);
                let sb =
                    std::slice::from_raw_parts(mid_m.contents().cast::<u32>(), nt * top_k * n_ff);
                let db = sa.iter().zip(sb.iter()).filter(|(a, b)| a != b).count();
                assert_eq!(db, 0, "B={nt} scalar 5N GU vs pre_sp_r32 db={db}");
            }
        }

        // 50x determinism at nt=128
        let rl_det = run_case(128, "single_hot");
        let run_mma128 = |mid_buf: &metal::BufferRef, out_buf: &metal::BufferRef| {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            moe.encode_route_sort_5np_mma(
                enc,
                (&rl_det, 0),
                (&exp_ids, 0),
                (&exp_w, 0),
                &grp_m,
                128,
                8,
                256,
                false,
                true,
                true,
            );
            enc.memory_barrier_with_resources(&[&grp_m, &exp_w]);
            moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                enc,
                &gu_args,
                (&wg, 0),
                (&wu, 0),
                (&mixed, 0),
                &grp_m,
                (mid_buf, 0),
                true,
            );
            enc.memory_barrier_with_resources(&[mid_buf]);
            moe.encode_down_merge_cap_5p_presorted_mma_batch(
                enc,
                &dn_args,
                (&wd, 0),
                (mid_buf, 0),
                (&exp_w, 0),
                &grp_m,
                MOE_GRP_5P_OFF,
                &part_m,
                (&shexp, 0),
                (out_buf, 0),
                128,
                true,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        run_mma128(&mid_r, &out_r);
        for rep in 1..50 {
            run_mma128(&mid_m, &out_m);
            unsafe {
                let mr =
                    std::slice::from_raw_parts(mid_r.contents().cast::<u32>(), 128 * top_k * n_ff);
                let mm =
                    std::slice::from_raw_parts(mid_m.contents().cast::<u32>(), 128 * top_k * n_ff);
                let or_ = std::slice::from_raw_parts(out_r.contents().cast::<u32>(), 128 * n_embd);
                let om = std::slice::from_raw_parts(out_m.contents().cast::<u32>(), 128 * n_embd);
                let d_gu = mr.iter().zip(mm.iter()).filter(|(a, b)| a != b).count();
                let d_dn = or_.iter().zip(om.iter()).filter(|(a, b)| a != b).count();
                assert_eq!(
                    d_gu + d_dn,
                    0,
                    "B=128 non-deterministic rep={rep}: d_gu={d_gu} d_dn={d_dn}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0136_sort_mma16_b1024_deterministic_parity() {
        let Some(ctx) = crate::EvonMetalContext::new().ok() else {
            return;
        };
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = MTLResourceOptions::StorageModeShared;
        let grp = dev.new_buffer(MOE_GRP_B2048_BYTES, opts);

        for &nt in &[129usize, 256, 512, 1024, 2048] {
            let mut rng: u64 = 0x1234_5678_9abc_def0u64 ^ (nt as u64);
            let mut next_u = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut exp_ids = vec![0u32; nt * 16];
            let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 256];
            for t in 0..nt {
                let mut used = [false; 256];
                for sl in 0..8 {
                    loop {
                        let e = (next_u() as usize) & 255;
                        if !used[e] {
                            used[e] = true;
                            exp_ids[t * 16 + sl] = e as u32;
                            buckets[e].push(((t as u32) << 8) | (sl as u32));
                            break;
                        }
                    }
                }
            }
            let ids_buf =
                dev.new_buffer_with_data(exp_ids.as_ptr().cast(), (exp_ids.len() * 4) as u64, opts);
            for tile32 in [false, true] {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_sort_mma16_b1024(enc, (&ids_buf, 0), &grp, nt as u32, 8, 256, tile32);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();

                let mut ref_pks = Vec::with_capacity(nt * 8);
                let mut ref_descs = Vec::<[u32; 4]>::new();
                for (eid, b) in buckets.iter().enumerate() {
                    if b.is_empty() {
                        continue;
                    }
                    for ch in b.chunks(if tile32 { 32 } else { 16 }) {
                        let off0 = ref_pks.len() as u32;
                        ref_pks.extend_from_slice(ch);
                        ref_descs.push([eid as u32, ch.len() as u32, off0, 0]);
                    }
                }

                unsafe {
                    let base = grp
                        .contents()
                        .cast::<u32>()
                        .add((MOE_GRP_B2048_OFF / 4) as usize);
                    let ind_gu = std::slice::from_raw_parts(base.add(10240), 4);
                    let ind_dn = std::slice::from_raw_parts(base.add(10244), 4);
                    let td = ref_descs.len() as u32;
                    let exp_gx_gu = if tile32 {
                        if td >= 256 {
                            4
                        } else if td >= 128 {
                            8
                        } else {
                            32
                        }
                    } else {
                        if td >= 256 {
                            2
                        } else if td >= 128 {
                            4
                        } else {
                            16
                        }
                    };
                    let exp_gx_dn = if tile32 {
                        if td >= 256 {
                            8
                        } else if td >= 128 {
                            16
                        } else {
                            128
                        }
                    } else {
                        if td >= 256 {
                            4
                        } else if td >= 128 {
                            8
                        } else {
                            64
                        }
                    };
                    assert_eq!(
                        ind_gu,
                        &[exp_gx_gu, td, 1, 0],
                        "nt={nt} tile32={tile32} ind_gu"
                    );
                    assert_eq!(
                        ind_dn,
                        &[exp_gx_dn, td, 1, 0],
                        "nt={nt} tile32={tile32} ind_dn"
                    );
                    let got_descs = std::slice::from_raw_parts(base, ref_descs.len() * 4);
                    for (i, d) in ref_descs.iter().enumerate() {
                        assert_eq!(
                            &got_descs[i * 4..(i + 1) * 4],
                            d,
                            "nt={nt} tile32={tile32} desc[{i}]"
                        );
                    }
                    let got_pks = std::slice::from_raw_parts(base.add(16384), nt * 8);
                    assert_eq!(
                        got_pks,
                        ref_pks.as_slice(),
                        "nt={nt} tile32={tile32} pks deterministic ascending"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0136_moe_h16_32x16_all_dtypes_parity() {
        let Some(ctx) = crate::EvonMetalContext::new().ok() else {
            return;
        };
        let dev = ctx.device();
        let moe = ctx.moe();
        let opts = MTLResourceOptions::StorageModeShared;
        for (name, pso) in [
            ("gu_iq2_xxs_32x16", &moe.gu_iq2_xxs_h16_32x16),
            ("gu_iq1_s_32x16", &moe.gu_iq1_s_h16_32x16),
            ("gu_iq1_m_32x16", &moe.gu_iq1_m_h16_32x16),
            ("dn_iq2_xxs_32x16", &moe.dn_iq2_xxs_h16_32x16),
            ("dn_iq2_xs_32x16", &moe.dn_iq2_xs_h16_32x16),
            ("gu_iq2_xxs_16x32", &moe.gu_iq2_xxs_h16_16x32),
            ("gu_iq1_s_16x32", &moe.gu_iq1_s_h16_16x32),
            ("gu_iq1_m_16x32", &moe.gu_iq1_m_h16_16x32),
            ("dn_iq2_xxs_32x32", &moe.dn_iq2_xxs_h16_32x32),
            ("dn_iq2_xxs_64x32", &moe.dn_iq2_xxs_h16_64x32),
            ("dn_iq2_xs_64x32", &moe.dn_iq2_xs_h16_64x32),
        ] {
            let max_tg = pso.max_total_threads_per_threadgroup();
            let sram = pso.static_threadgroup_memory_length();
            eprintln!("moe_pipe {name:18}: max_tg={max_tg} sram={sram}");
            assert!(max_tg >= 128, "{name}: max_tg {max_tg} < 128");
            assert!(sram <= 10 * 1024, "{name}: sram {sram} > 10 KiB");
        }
        let nt = 160usize; // > 128, exercises multiple M_TILE=16/32 tiles + tail + hybrid
        let n_embd = 2048usize;
        let n_ff = 512usize;
        let top_k = 8usize;
        let n_exp = 16usize;

        let make_bytes = |len: usize, seed: u64| -> Vec<u8> {
            let mut r = seed;
            (0..len)
                .map(|_| {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    (r & 0xFF) as u8
                })
                .collect()
        };
        // Set valid small F16 scales so IQ1_S/IQ2_XXS/IQ2_XS blocks never produce Inf/NaN.
        let patch_f16_d = |buf: &mut [u8], blk_sz: usize| {
            let d_bytes = evon_core::ops::f32_to_f16(0.02).to_le_bytes();
            for chunk in buf.chunks_exact_mut(blk_sz) {
                chunk[0] = d_bytes[0];
                chunk[1] = d_bytes[1];
            }
        };
        let patch_iq1m_d = |buf: &mut [u8]| {
            let s = evon_core::ops::f32_to_f16(0.02);
            for chunk in buf.chunks_exact_mut(56) {
                for j in 0..4 {
                    let nib = (s >> (j * 4)) & 0xF;
                    let base = 0x1111u16; // small sub-block scales (3)
                    let w = (base & 0x0FFF) | (nib << 12);
                    let lb = w.to_le_bytes();
                    chunk[48 + j * 2] = lb[0];
                    chunk[48 + j * 2 + 1] = lb[1];
                }
            }
        };

        let mut exp_ids = vec![0u32; nt * 16];
        let mut exp_w = vec![0.0f32; nt * 16];
        for t in 0..nt {
            for sl in 0..top_k {
                exp_ids[t * 16 + sl] = ((t * 3 + sl * 2) % n_exp) as u32;
                exp_w[t * 16 + sl] = 0.125;
            }
        }
        let mixed_f32: Vec<f32> = (0..(nt * n_embd))
            .map(|i| ((i % 53) as f32 - 26.0) * 0.01)
            .collect();
        let mid_ref_in: Vec<f32> = (0..(nt * top_k * n_ff))
            .map(|i| ((i % 41) as f32 - 20.0) * 0.01)
            .collect();
        let mid_ref_f16: Vec<u16> = mid_ref_in
            .iter()
            .map(|&v| evon_core::ops::f32_to_f16(v))
            .collect();
        let shexp_z = vec![0.0f32; nt * n_embd];

        let ids_buf =
            dev.new_buffer_with_data(exp_ids.as_ptr().cast(), (exp_ids.len() * 4) as u64, opts);
        let ew_buf =
            dev.new_buffer_with_data(exp_w.as_ptr().cast(), (exp_w.len() * 4) as u64, opts);
        let x_f32_buf = dev.new_buffer_with_data(
            mixed_f32.as_ptr().cast(),
            (mixed_f32.len() * 4) as u64,
            opts,
        );
        let x_f16_buf = dev.new_buffer((mixed_f32.len() * 2) as u64, opts);
        let grp_buf = dev.new_buffer(MOE_GRP_B2048_BYTES, opts);
        let mid_f32_buf = dev.new_buffer((nt * top_k * n_ff * 4) as u64, opts);
        let mid_f16_buf = dev.new_buffer((nt * top_k * n_ff * 2) as u64, opts);
        let mid_in_f32 = dev.new_buffer_with_data(
            mid_ref_in.as_ptr().cast(),
            (mid_ref_in.len() * 4) as u64,
            opts,
        );
        let mid_in_f16 = dev.new_buffer_with_data(
            mid_ref_f16.as_ptr().cast(),
            (mid_ref_f16.len() * 2) as u64,
            opts,
        );
        let shexp_buf =
            dev.new_buffer_with_data(shexp_z.as_ptr().cast(), (shexp_z.len() * 4) as u64, opts);
        let out_ref_buf = dev.new_buffer((nt * n_embd * 4) as u64, opts);
        let out_h16_buf = dev.new_buffer((nt * n_embd * 4) as u64, opts);
        let part_buf = dev.new_buffer((nt * top_k * n_embd * 4) as u64, opts);

        let rms_err = |a: &[f32], b: &[f32], label: &str| -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                assert!(y.is_finite(), "{label}: non-finite output");
                let d = (x - y) as f64;
                num += d * d;
                den += (x as f64) * (x as f64);
            }
            (num / den.max(1e-30)).sqrt()
        };

        // Test all 3 GU dtypes: IQ2_XXS (16), IQ1_S (19), IQ1_M (29)
        for &(dt, blk_sz) in &[(16u32, 66usize), (19, 50), (29, 56)] {
            let exp_bytes = (n_ff * (n_embd / 256) * blk_sz) as u64;
            let mut wg_b = make_bytes(n_exp * exp_bytes as usize, 0xaa00 + dt as u64);
            let mut wu_b = make_bytes(n_exp * exp_bytes as usize, 0xbb00 + dt as u64);
            if dt == 29 {
                patch_iq1m_d(&mut wg_b);
                patch_iq1m_d(&mut wu_b);
            } else {
                patch_f16_d(&mut wg_b, blk_sz);
                patch_f16_d(&mut wu_b, blk_sz);
            }
            let wg = dev.new_buffer_with_data(wg_b.as_ptr().cast(), wg_b.len() as u64, opts);
            let wu = dev.new_buffer_with_data(wu_b.as_ptr().cast(), wu_b.len() as u64, opts);
            let gu_args = MoeGateUpArgs {
                k: n_embd as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                dtype: dt,
                expert_bytes: exp_bytes,
            };

            for mode in [0u32, 1u32, 2u32] {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for t in 0..nt {
                    moe.encode_gate_up_silu(
                        enc,
                        &gu_args,
                        (&wg, 0),
                        (&wu, 0),
                        (&x_f32_buf, (t * n_embd * 4) as u64),
                        (&ids_buf, (t * 16 * 4) as u64),
                        (&mid_f32_buf, (t * top_k * n_ff * 4) as u64),
                        32,
                        128,
                    );
                }
                moe.encode_cast_f32_to_f16(
                    enc,
                    (nt * n_embd) as u32,
                    (&x_f32_buf, 0),
                    (&x_f16_buf, 0),
                );
                moe.encode_sort_mma16_b1024_mode(
                    enc,
                    (&ids_buf, 0),
                    &grp_buf,
                    nt as u32,
                    8,
                    256,
                    mode,
                );
                enc.memory_barrier_with_resources(&[&x_f16_buf, &grp_buf]);
                if mode == 2 {
                    moe.encode_gu_h16_indirect_ex(
                        enc,
                        &gu_args,
                        (&wg, 0),
                        (&wu, 0),
                        (&x_f16_buf, 0),
                        &grp_buf,
                        (&mid_f16_buf, 0),
                        true,
                        0,
                        MOE_GRP_B2048_IND_GU_OFF,
                    );
                    moe.encode_gu_h16_indirect_ex(
                        enc,
                        &gu_args,
                        (&wg, 0),
                        (&wu, 0),
                        (&x_f16_buf, 0),
                        &grp_buf,
                        (&mid_f16_buf, 0),
                        false,
                        MOE_GRP_B2048_DESCS_SM_OFF,
                        MOE_GRP_B2048_IND_GU_SM_OFF,
                    );
                } else {
                    moe.encode_gu_h16_32x16_indirect(
                        enc,
                        &gu_args,
                        (&wg, 0),
                        (&wu, 0),
                        (&x_f16_buf, 0),
                        &grp_buf,
                        (&mid_f16_buf, 0),
                        mode == 1,
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();

                unsafe {
                    let ref_s = std::slice::from_raw_parts(
                        mid_f32_buf.contents().cast::<f32>(),
                        nt * top_k * n_ff,
                    );
                    let got_sorted_h = std::slice::from_raw_parts(
                        mid_f16_buf.contents().cast::<u16>(),
                        nt * top_k * n_ff,
                    );
                    let pks_s = std::slice::from_raw_parts(
                        grp_buf
                            .contents()
                            .cast::<u32>()
                            .add(((MOE_GRP_B2048_OFF + MOE_GRP_B2048_PKS_OFF) / 4) as usize),
                        nt * top_k,
                    );
                    let mut got_s = vec![0.0f32; nt * top_k * n_ff];
                    for (mi, &pk) in pks_s.iter().enumerate() {
                        let t = (pk >> 8) as usize;
                        let s = (pk & 0xFF) as usize;
                        let dst_off = (t * top_k + s) * n_ff;
                        let src_off = mi * n_ff;
                        for r in 0..n_ff {
                            got_s[dst_off + r] =
                                evon_core::ops::f16_to_f32(got_sorted_h[src_off + r]);
                        }
                    }
                    let r = rms_err(ref_s, &got_s, &format!("GU dt={dt} mode={mode}"));
                    eprintln!("  GU dt={dt} mode={mode}: rel_rms={r:.3e}");
                    assert!(r < 5e-3, "GU dt={dt} mode={mode} rms={r:.3e} >= 5e-3");
                }
            }
        }

        // Test both DN dtypes: IQ2_XXS (16), IQ2_XS (17)
        for &(dt, blk_sz) in &[(16u32, 66usize), (17, 74usize)] {
            let exp_bytes = (n_embd * (n_ff / 256) * blk_sz) as u64;
            let mut wd_b = make_bytes(n_exp * exp_bytes as usize, 0xcc00 + dt as u64);
            patch_f16_d(&mut wd_b, blk_sz);
            let wd = dev.new_buffer_with_data(wd_b.as_ptr().cast(), wd_b.len() as u64, opts);
            let dn_args = MoeDownMergeArgs {
                k: n_ff as u32,
                n: n_embd as u32,
                top_k: top_k as u32,
                dtype: dt,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: exp_bytes,
            };

            let mid_sorted_f16 = dev.new_buffer((nt * top_k * n_ff * 2) as u64, opts);
            for mode in [0u32, 1u32, 2u32] {
                let cb_sort = ctx.queue().new_command_buffer();
                let enc_sort = cb_sort.new_compute_command_encoder();
                moe.encode_sort_mma16_b1024_mode(
                    enc_sort,
                    (&ids_buf, 0),
                    &grp_buf,
                    nt as u32,
                    8,
                    256,
                    mode,
                );
                enc_sort.end_encoding();
                cb_sort.commit();
                cb_sort.wait_until_completed();
                unsafe {
                    let pks_s = std::slice::from_raw_parts(
                        grp_buf
                            .contents()
                            .cast::<u32>()
                            .add(((MOE_GRP_B2048_OFF + MOE_GRP_B2048_PKS_OFF) / 4) as usize),
                        nt * top_k,
                    );
                    let src_h = std::slice::from_raw_parts(
                        mid_in_f16.contents().cast::<u16>(),
                        nt * top_k * n_ff,
                    );
                    let dst_h = std::slice::from_raw_parts_mut(
                        mid_sorted_f16.contents().cast::<u16>(),
                        nt * top_k * n_ff,
                    );
                    for (mi, &pk) in pks_s.iter().enumerate() {
                        let t = (pk >> 8) as usize;
                        let s = (pk & 0xFF) as usize;
                        let src_off = (t * top_k + s) * n_ff;
                        let dst_off = mi * n_ff;
                        dst_h[dst_off..dst_off + n_ff]
                            .copy_from_slice(&src_h[src_off..src_off + n_ff]);
                    }
                }
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                moe.encode_down_merge_batch(
                    enc,
                    &dn_args,
                    (&wd, 0),
                    (&mid_in_f32, 0),
                    (&ids_buf, 0),
                    (&ew_buf, 0),
                    (&shexp_buf, 0),
                    (&out_ref_buf, 0),
                    nt as u32,
                    64,
                    128,
                );
                if mode == 2 {
                    moe.encode_dn_h16_indirect_ex(
                        enc,
                        &dn_args,
                        (&wd, 0),
                        (&mid_sorted_f16, 0),
                        (&ew_buf, 0),
                        &grp_buf,
                        (&part_buf, 0),
                        true,
                        0,
                        MOE_GRP_B2048_IND_DN_OFF,
                    );
                    moe.encode_dn_h16_indirect_ex(
                        enc,
                        &dn_args,
                        (&wd, 0),
                        (&mid_sorted_f16, 0),
                        (&ew_buf, 0),
                        &grp_buf,
                        (&part_buf, 0),
                        false,
                        MOE_GRP_B2048_DESCS_SM_OFF,
                        MOE_GRP_B2048_IND_DN_SM_OFF,
                    );
                } else {
                    moe.encode_dn_h16_32x16_indirect(
                        enc,
                        &dn_args,
                        (&wd, 0),
                        (&mid_sorted_f16, 0),
                        (&ew_buf, 0),
                        &grp_buf,
                        (&part_buf, 0),
                        mode == 1,
                    );
                }
                enc.memory_barrier_with_resources(&[&part_buf]);
                moe.encode_sum8_5o_f16_at(
                    enc,
                    n_embd as u32,
                    nt as u32,
                    (&part_buf, 0),
                    (&shexp_buf, 0),
                    (&out_h16_buf, 0),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();

                unsafe {
                    let ref_s = std::slice::from_raw_parts(
                        out_ref_buf.contents().cast::<f32>(),
                        nt * n_embd,
                    );
                    let got_s = std::slice::from_raw_parts(
                        out_h16_buf.contents().cast::<f32>(),
                        nt * n_embd,
                    );
                    let r = rms_err(ref_s, got_s, &format!("DN dt={dt} mode={mode}"));
                    eprintln!("  DN dt={dt} mode={mode}: rel_rms={r:.3e}");
                    assert!(r < 5e-3, "DN dt={dt} mode={mode} rms={r:.3e} >= 5e-3");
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
    iq1_b01_gu_cfg_for(crate::ChipProfile::M2Max38c, n_tok, dtype)
}

/// Chip-profile-aware MoE `h16` dispatch mode (`v0.1.37` `B=2048`):
/// - `2`: adaptive hybrid (`16x32` `K_STEP=64` for `m_tok > 16` + `32x16` for remainder `1..=16`) —
///   wins on both M1 Pro `14c` (`B=1024`: `-5.72 s`) and M2 Max `38c` (`B=2048`: `38.884` vs `39.198 s`).
#[must_use]
pub fn moe_h16_mode(profile: crate::ChipProfile) -> u32 {
    match profile {
        crate::ChipProfile::M1Pro14c | crate::ChipProfile::M2Max38c => 2,
    }
}

/// Chip-profile-aware `M_TILE=32` vs `M_TILE=16` (`tpg=128`) MoE `h16` dispatch.
#[must_use]
pub fn moe_h16_use_tile32(profile: crate::ChipProfile) -> bool {
    moe_h16_mode(profile) == 1
}

/// Chip-profile-aware `IQ1_S` / `IQ1_M` `p81h` MoE `gate+up+SiLU` config (`0.000e0` bit-exact).
#[must_use]
pub fn iq1_b01_gu_cfg_for(
    profile: crate::ChipProfile,
    n_tok: usize,
    dtype: u32,
) -> Option<(&'static str, u64)> {
    let base = match (n_tok, dtype) {
        // v0.1.15: cold 40L AB/BA proved i2_r32 @64 beats pipe_t256 @76 (-0.038 ms 16/16),
        // qpipe_r16 @128 beats i2_t256 @64 (-0.032 ms 16/16), and dead-TG caps win at B=2..4.
        (1, 19) => Some(("p81h_i2_r32", 64)),
        (1, 29) => Some(("p81h_qpipe_r16", 128)),
        (2, 19) => Some(("p81h_i2_r32", 64)),
        (2..=4, 29) => Some(("p81h_qpipe_r16", 96)),
        (3, 19) => Some(("p81h_i2_r16", 64)),
        (4, 19) => Some(("p81h_i2_r16", 76)),
        (5, 19) => Some(("p81h_i2_r32", 64)),
        (5, 29) => Some(("p81h_qpipe_r32", 64)),
        (6, 19) => Some(("p81h_i2_r32", 48)),
        (6, 29) => Some(("p81h_qpipe_r32", 48)),
        (7 | 8, 19) => Some(("p81h_i2_r32", 57)),
        (7 | 8, 29) => Some(("p81h_qpipe_r32", 57)),
        (_, 19) => Some(("p81h_i2_r32", 38)),
        (_, 29) => Some(("p81h_qpipe_r32", 48)),
        _ => None,
    }?;
    if profile == crate::ChipProfile::M1Pro14c {
        // Keep exact 1-tile-per-TG counts (64/96/128/48) intact; only replace 38-core wave multiples.
        let aligned = match base.1 {
            76 => 56, // 4 waves of 14 cores (vs 76 % 14 = 6 tail)
            57 => 56, // eliminates lone 1-TG tail wave (57 % 14 = 1)!
            38 => 42, // 3 waves of 14 cores (vs 38 % 14 = 10 tail)
            other => other,
        };
        return Some((base.0, aligned));
    }
    Some(base)
}

/// Stage 2C-4T/5E/5I/5K/5L/5M + v0.1.15: 38-core M2 Max wave-aligned `moe_dn` threadgroup count (`0.000e0` bit-exact).
/// At `B=1`, `pre_r32 @ 64` beats `dn_iq2 @ 128` (`-0.082..-0.086 ms 16/16`);
/// at `B=2`, `pre_r32 @ 64` cuts 12/76 dead TGs (`-0.009 ms 16/16`);
/// at `B=3`, `pre_r32 @ 48` beats purged `h4_algsgn @ 96` (`-0.220..-0.252 ms 16/16`).
#[must_use]
pub fn moe_dn_ng_dt(n_tok: usize, dtype: u32) -> u64 {
    moe_dn_ng_dt_for(crate::ChipProfile::M2Max38c, n_tok, dtype)
}

/// Chip-profile-aware minimum batch width for MonoMoE `5N/5O/5P` presorted dispatch (`diff_bits==0`).
///
/// On M2 Max 38c (`EXP-031-04` / `EXP-032-01`), `B=10` wins both Zipfian (`-0.6736 ms, 16/16`)
/// and uniform (`-0.1173 ms, 16/16`) routing while `B=4..8` uniform regresses.
/// On M1 Pro 14c (`EXP-032-01`, `FRN-021`), `B=4..10` wins `16/16` on BOTH Zipfian
/// (`-1.262..-4.869 ms`) and uniform (`-0.142..-1.513 ms`) routing while `B=3` regresses.
#[must_use]
pub fn moe_5np_min_n_tok(profile: crate::ChipProfile) -> usize {
    match profile {
        crate::ChipProfile::M2Max38c => 10,
        crate::ChipProfile::M1Pro14c => 4,
    }
}

/// Chip-profile-aware wave-aligned `moe_dn` threadgroup count (`0.000e0` bit-exact).
#[must_use]
pub fn moe_dn_ng_dt_for(profile: crate::ChipProfile, n_tok: usize, dtype: u32) -> u64 {
    let base = match (n_tok, dtype) {
        (1, _) => 64,
        (2, _) => 64,
        (3, _) => 48,
        (4, 16 | 17) => 32,
        (4, _) => 96,
        (5..=16, _) => 48,
        (_, 16 | 17) => 24,
        _ => 32,
    };
    if profile == crate::ChipProfile::M1Pro14c {
        // Keep exact 1-tile-per-TG counts (64/48/32/96) intact; only align 24 -> 28 (2 waves of 14).
        return match base {
            24 => 28,
            other => other,
        };
    }
    base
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
    iq2_algsgn_gu_cfg_for(crate::ChipProfile::M2Max38c, n_tok, dtype)
}

/// Chip-profile-aware `IQ2_XXS` `tg_g4^tg_s4` MoE `gate+up+SiLU` config (`0.000e0` bit-exact).
#[must_use]
pub fn iq2_algsgn_gu_cfg_for(
    profile: crate::ChipProfile,
    n_tok: usize,
    dtype: u32,
) -> Option<(&'static str, u64)> {
    if dtype != 16 {
        return None;
    }
    let base = match n_tok {
        1 => ("pre_sp_r16", 128),
        2 | 3 => ("pre_i2_r16", 128),
        4 => ("pre_sp_r16", 96),
        5 => ("pre_sp_r32", 64),
        6 => ("pre_sp_r32", 48),
        7 | 8 => ("pre_sp_r32", 57),
        _ => ("pre_sp_r32", 38),
    };
    if profile == crate::ChipProfile::M1Pro14c {
        // Keep exact 1-tile-per-TG counts (128/96/64/48) intact; only replace 38-core wave multiples.
        let aligned = match base.1 {
            57 => 56, // eliminates lone 1-TG tail wave (57 % 14 = 1)!
            38 => 42, // 3 waves of 14 cores
            other => other,
        };
        return Some((base.0, aligned));
    }
    Some(base)
}

#[cfg(target_os = "macos")]
fn build_iq1s_lut_h4_buf(device: &DeviceRef) -> metal::Buffer {
    let mut table = Vec::<u16>::with_capacity(2048 * 8);
    for &g in &evon_core::iq_tables::IQ1S_GRID_GPU {
        let bytes = g.to_le_bytes();
        for &b in &bytes {
            table.push(evon_core::ops::f32_to_f16(f32::from(b & 0x0F)));
        }
        for &b in &bytes {
            table.push(evon_core::ops::f32_to_f16(f32::from(b >> 4)));
        }
    }
    debug_assert_eq!(table.len(), 2048 * 8);
    device.new_buffer_with_data(
        table.as_ptr().cast(),
        (table.len() * std::mem::size_of::<u16>()) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    )
}

/// Builds the pre-expanded FP16 `IQ2_XXS` grid & sign LUT buffer used by MoE kernels.
#[must_use]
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
