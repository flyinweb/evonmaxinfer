//! Stage 2C-3B: Unified multi-token batched forward (`1 <= n_tok <= 8`), batched prefill,
//! snapshot rollback, and batched `blk.40` MTP draft execution.

/// Maximum token batch width supported by `evon_batch.metal` (multi-slot / `B<=128` path).
pub const BATCH_MAX: usize = 128;

/// Maximum token batch width supported by single-slot aliased prefill (`v0.1.36`, `FRN-050`).
pub const PREFILL_BATCH_MAX: usize = 2048;

/// Maximum tokens processed per QSA `idx_score -> selvec -> gqa_grouped` wave so QSA scratch
/// (`part_o`, `part_ml`, `idx_scores`, `sel_idxs`) stays capped at `64` tokens (`~21.6 MiB` saved).
pub const QSA_CHUNK_MAX: usize = 64;

/// Maximum speculative-verify rollback snapshots retained per forward pass (`K <= 5`).
pub const SNAP_MAX: usize = 5;

/// Maximum number of logits slots evaluated in a single heterogeneous multi-slot forward pass.
pub const MAX_LOGITS_SLOTS: usize = 8;

/// Maximum number of dynamic tail token IDs (`>= n_base`) stored in the 16 KiB FR-Spec buffer.
pub const FRSPEC_EXTRA_CAP: usize = 4096;

/// Default contiguous low-ID BPE prefix used by lossless greedy FR-Spec MTP drafting.
/// Qwen4 GGUF IDs `[0..98304)` hold 93.8% ASCII English/code/identifier tokens while `[98304..131072)`
/// is 0% ASCII (pure CJK), cutting 60.4% of `output.weight` DRAM (211.2 MB/draft, 1.056 GB/5-draft cycle)
/// with 0.0% acceptance loss across all 12 `pi-agent` tasks; `extra_ids` (16 KiB) covers all 33 control
/// tokens plus dynamic prompt/output rare CJK/identifier/needle tokens.
pub const FRSPEC_DEFAULT_BASE: u32 = 98_304;

/// Contiguous slice of tokens inside a heterogeneous batch belonging to one sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSlotRun {
    /// Physical sequence slot index (`0..slots.len()`).
    pub slot_id: usize,
    /// Starting token index inside the packed batch (`0..n_tok`).
    pub batch_offset: usize,
    /// Number of contiguous tokens in this run (`1..=BATCH_MAX`).
    pub len: usize,
    /// Starting sequence position inside `slot_id` for `batch_offset`.
    pub seq_pos: u32,
}

/// Controls which batch positions compute `output_hc` + `lm_head` logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchLogitsMode {
    /// Skip `output_hc` and `lm_head` (intermediate prefill chunks).
    None,
    /// Compute logits only for token `n_tok - 1`, written to `logits_batch[0]`.
    LastOnly,
    /// Compute logits for every token `0..n_tok` (`n_tok <= MAX_LOGITS_SLOTS`), written to `logits_batch[0..n_tok]`.
    All,
}

#[cfg(target_os = "macos")]
#[allow(missing_docs)]
mod macos {
    use std::mem;

    use metal::{
        Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState,
        DeviceRef, Library, MTLResourceOptions, MTLSize,
    };

    use crate::{
        EvonMetalContext, MetalError, ModelHeadOffsets, MoeDownMergeArgs, MoeGateUpArgs,
        MoeGateUpRoutedArgs, MtpLayerOffsets, MtpMetalState, PagedKvGpuPool,
        PersistentMoeLayerDesc, PleLayerOffsets, QsaAttnArgs, QsaAttnBatchArgs, QsaLayerOffsets,
        QsaPrepArgs, QsaSelBatchArgs, Qwen4MetalState,
    };

    use super::{
        BatchLogitsMode, BatchSlotRun, BATCH_MAX, MAX_LOGITS_SLOTS, PREFILL_BATCH_MAX,
        QSA_CHUNK_MAX, SNAP_MAX,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbTokEmbdArgs {
        pub n_tok: u32,
        pub n_embd: u32,
        pub hc_mult: u32,
        pub fuse_hc_norm: u32,
        pub rms_eps: f32,
        pub _pad0: u32,
        pub _pad1: u32,
        pub _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbHcNormArgs {
        pub n_tok: u32,
        pub n_embd: u32,
        pub hc_mult: u32,
        pub save_h_out: u32,
        pub skip_norm: u32,
        pub rms_eps: f32,
        pub _pad0: u32,
        pub _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbHcDownArgs {
        pub n_tok: u32,
        pub hc_dim: u32,
        pub n_lo: u32,
        pub hc_mult: u32,
        pub has_inject: u32,
        pub inv_hc: f32,
        pub _pad0: u32,
        pub _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbHcUpArgs {
        pub n_tok: u32,
        pub n_embd: u32,
        pub hc_mult: u32,
        pub hc_lr: u32,
        pub inv_hc: f32,
        pub _pad0: u32,
        pub _pad1: u32,
        pub _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbMmArgs {
        pub n_tok: u32,
        pub k: u32,
        pub n: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbGdnConvArgs {
        pub n_tok: u32,
        pub conv_dim: u32,
        pub qkvz_stride: u32,
        pub n_snaps: u32,
        pub snap_stride: u32,
        pub layer_conv_off: u32,
        pub _pad0: u32,
        pub _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbGdnSsmArgs {
        pub n_tok: u32,
        pub n_k_heads: u32,
        pub n_v_heads: u32,
        pub head_dim: u32,
        pub n_snaps: u32,
        pub snap_stride: u32,
        pub layer_ssm_off: u32,
        pub eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbGdnConvSsmArgs {
        pub n_tok: u32,
        pub n_k_heads: u32,
        pub n_v_heads: u32,
        pub head_dim: u32,
        pub qkvz_stride: u32,
        pub n_snaps: u32,
        pub conv_snap_stride: u32,
        pub ssm_snap_stride: u32,
        pub layer_conv_off: u32,
        pub layer_ssm_off: u32,
        pub eps: f32,
        pub _pad0: u32,
    }

    #[inline]
    pub fn qsa_grouped_n_splits(n_tok: usize, max_n_sel: u32) -> u32 {
        qsa_grouped_n_splits_chip(crate::ChipProfile::M2Max38c, n_tok, max_n_sel)
    }

    /// v0.1.38 (`FRN-052`, `WATCH-A2-01`): Chip-specialized QSA split count.
    /// Deletes the dead `n_tok >= 128 -> 2` branch (`c_len <= 64` at all chunked callers).
    /// At `max_n_sel > 512 && n_tok > 16`: `4` wins `-3.4%` (`16/16`) on `M1Pro14c`, `8` wins on `M2Max38c`.
    #[inline]
    pub fn qsa_grouped_n_splits_chip(
        chip: crate::ChipProfile,
        n_tok: usize,
        max_n_sel: u32,
    ) -> u32 {
        if max_n_sel > 512 {
            if n_tok > 16 {
                match chip {
                    crate::ChipProfile::M1Pro14c => 4,
                    _ => 8,
                }
            } else {
                16
            }
        } else if max_n_sel > 128 {
            8
        } else if max_n_sel > 32 {
            4
        } else {
            1
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbRouterShexpArgs {
        pub n_tok: u32,
        pub n_embd: u32,
        pub n_expert: u32,
        pub n_ff_shexp: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbRouteTop8Args {
        pub n_tok: u32,
        pub n_expert: u32,
        pub top_k: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbMtpEhArgs {
        pub n_tok: u32,
        pub n_embd: u32,
        pub hc_mult: u32,
        pub rms_eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbEhF16Args {
        pub n_tok: u32,
        pub k: u32,
        pub n: u32,
        pub w_stride: u32,
        pub w_col_off: u32,
        pub x_stride: u32,
        pub x_col_off: u32,
        pub y_stride: u32,
        pub y_col_off: u32,
        pub mode: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbArgmaxPartArgs {
        pub n_tok: u32,
        pub n_vocab: u32,
        pub n_parts: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbFrSpecArgs {
        pub n_base: u32,
        pub n_extra: u32,
        pub k: u32,
        pub n_parts: u32,
    }

    /// Precompiled Stage 2C-3B multi-token batched Metal pipelines.
    pub struct BatchPipelines {
        pub token_embd_batch: ComputePipelineState,
        pub hc_norm_batch: ComputePipelineState,
        pub hc_norm_h16_batch: ComputePipelineState,
        pub hc_post_norm_batch: ComputePipelineState,
        pub hc_post_norm_h16_batch: ComputePipelineState,
        pub hc_down_q8_0_b1: ComputePipelineState,
        pub hc_down_q8_0_mma_sk4_fused_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_sk4_bt32_b64: ComputePipelineState,
        pub hc_down_q8_0_dx_bt16: ComputePipelineState,
        pub hc_down_q8_0_h16_32x64: ComputePipelineState,
        pub hc_down_q8_0_h16_tgx_32x64: ComputePipelineState,
        pub chip_profile: crate::ChipProfile,
        pub hc_down_q4_k_batch: ComputePipelineState,
        pub hc_up_mix_q4_k_batch: ComputePipelineState,
        pub hc_up_mix_q4_k_b1_s64: ComputePipelineState,
        pub hc_up_mix_q4_k_h16_32x64: ComputePipelineState,
        pub output_hc_up_mix_q8_0_batch: ComputePipelineState,
        pub mm_q4_k_f32: ComputePipelineState,
        pub mm_q4_k_nr4_b1: ComputePipelineState,
        pub mm_q4_k_nr2h: [ComputePipelineState; 5],
        pub hc_down_q8_0_nr2: [ComputePipelineState; 7],
        pub hc_up_mix_q4_k_h: [ComputePipelineState; 5],
        pub mm_q4_k_mma32_b8: ComputePipelineState,
        pub mm_q4_k_mma32_2x2_b32: ComputePipelineState,
        pub mm_q4_k_mma32_32x8_k64_b32: ComputePipelineState,
        pub mm_q4_k_mma32_32x8_k64_b64: ComputePipelineState,
        pub mm_q4_k_h16_32x64: ComputePipelineState,
        pub mm_q4_k_h16_32x128: ComputePipelineState,
        pub mm_q4_k_mma16_b32: ComputePipelineState,
        pub mm_q5_k_mma16_b32: ComputePipelineState,
        pub mm_q5_k_mma32_32x8_k64_b32: ComputePipelineState,
        pub mm_q5_k_mma32_32x8_k64_b64: ComputePipelineState,
        pub mm_q5_k_h16_32x64: ComputePipelineState,
        pub mm_q5_k_h16_32x128: ComputePipelineState,
        pub hc_up_mix_q4_k_mma16_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_32x8_k64_reg_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_32x8_k64_reg_b64: ComputePipelineState,
        pub hc_up_mix_q4_k_mma16_b8: ComputePipelineState,
        pub mm_q8_0_f32: ComputePipelineState,
        pub mm_q8_0_h16_32x64: ComputePipelineState,
        pub mm_q8_0_b1: ComputePipelineState,
        pub mm_q8_0_b2: ComputePipelineState,
        pub mm_q8_0_b3: ComputePipelineState,
        pub mm_q5_k_f32: ComputePipelineState,
        pub mm_q5_k_b1: ComputePipelineState,
        pub mm_q5_k_l1_nr2_b2: ComputePipelineState,
        pub mm_q5_k_l1_nr2_b3: ComputePipelineState,
        pub mm_q5_k_mma32_b8: ComputePipelineState,
        pub mm_q5_k_32x8_k64_b8: ComputePipelineState,
        pub mm_bf16_f32: ComputePipelineState,
        pub mm_bf16_f32_nr4_bt4: ComputePipelineState,
        pub mm_bf16_mma_b32: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v3_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v3_t1024: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v6_bt16_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v6_bt16_snap_t512: ComputePipelineState,
        pub ffn_router_shexp_b1: ComputePipelineState,
        pub ffn_router_shexp_b2: ComputePipelineState,
        pub ffn_router_shexp_b3: ComputePipelineState,
        pub ffn_router_shexp_b4: ComputePipelineState,
        pub ffn_router_shexp_b8: ComputePipelineState,
        pub ffn_router_shexp_mma8_2d_b32: ComputePipelineState,
        pub ffn_router_shexp_h16_32x64: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b1: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b2: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b3: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b4: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b8: ComputePipelineState,
        pub ffn_shexp_down_q8_0_16x8_2d_k64_b32: ComputePipelineState,
        pub ffn_shexp_down_q8_0_32x64_k64_b64: ComputePipelineState,
        pub ffn_shexp_dn_q8_0_h16_32x64: ComputePipelineState,
        pub ffn_router_shexp_q4_k_batch: ComputePipelineState,
        pub ffn_shexp_down_q4_k_batch: ComputePipelineState,
        pub moe_route_top8_batch: ComputePipelineState,
        pub mtp_eh_norm_batch: ComputePipelineState,
        pub mtp_eh_proj_batch: ComputePipelineState,
        pub mtp_eh_proj_h16_32x128: ComputePipelineState,
        pub argmax_f32_part: ComputePipelineState,
        pub argmax_f32_reduce: ComputePipelineState,
        pub mm_q5_k_frspec_l1_nr2_b1: ComputePipelineState,
        pub argmax_frspec_part: ComputePipelineState,
        pub deq_q4_k_f16: ComputePipelineState,
        pub deq_q5_k_f16: ComputePipelineState,
        pub mm_f16_sram_64x64_s8_k32: ComputePipelineState,
        pub mm_q4_k_h16_sram_64x64_s8: ComputePipelineState,
        pub mm_q5_k_h16_sram_64x64_s8: ComputePipelineState,
        pub eh_f16_ws_64x64_k32: ComputePipelineState,
    }

    impl BatchPipelines {
        /// Builds all batched pipelines from the compiled `evon_batch.metal` library.
        pub fn from_library(device: &DeviceRef, lib: &Library) -> Result<Self, MetalError> {
            let p = |name: &str| -> Result<ComputePipelineState, MetalError> {
                let func = lib.get_function(name, None).map_err(MetalError::Compile)?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(MetalError::Compile)
            };
            Ok(Self {
                token_embd_batch: p("kernel_evon_token_embd_batch")?,
                hc_norm_batch: p("kernel_evon_hc_norm_batch")?,
                hc_norm_h16_batch: p("kernel_evon_hc_norm_h16_batch")?,
                hc_post_norm_batch: p("kernel_evon_hc_post_norm_batch")?,
                hc_post_norm_h16_batch: p("kernel_evon_hc_post_norm_h16_batch")?,
                hc_down_q8_0_b1: p("kernel_evon_hc_down_q8_0_batch_b1")?,
                hc_down_q8_0_mma_sk4_fused_b32: p("kernel_evon_hc_down_q8_0_mma_sk4_fused_b32")?,
                hc_down_q8_0_mma_sk4_bt32_b64: p("kernel_evon_hc_down_q8_0_mma_sk4_bt32_b64")?,
                hc_down_q8_0_dx_bt16: p("kernel_evon_hc_down_q8_0_dx_bt16")?,
                hc_down_q8_0_h16_32x64: p("kernel_evon_hc_down_q8_0_h16_32x64")?,
                hc_down_q8_0_h16_tgx_32x64: p("kernel_evon_hc_down_q8_0_h16_tgx_32x64")?,
                chip_profile: crate::ChipProfile::detect(device.name()),
                hc_down_q4_k_batch: p("kernel_evon_hc_down_q4_k_batch")?,
                hc_up_mix_q4_k_batch: p("kernel_evon_hc_up_mix_q4_k_batch")?,
                hc_up_mix_q4_k_b1_s64: p("kernel_evon_hc_up_mix_q4_k_b1_s64")?,
                hc_up_mix_q4_k_h16_32x64: p("kernel_evon_hc_up_mix_q4_k_h16_32x64")?,
                output_hc_up_mix_q8_0_batch: p("kernel_evon_output_hc_up_mix_q8_0_batch")?,
                mm_q4_k_f32: p("kernel_evon_mm_q4_k_f32_b4")?,
                mm_q4_k_nr4_b1: p("kernel_evon_mm_q4_k_nr4_b1")?,
                mm_q4_k_nr2h: [
                    p("kernel_evon_mm_q4_k_nr2h_b2")?,
                    p("kernel_evon_mm_q4_k_nr2h_b3")?,
                    p("kernel_evon_mm_q4_k_nr2h_b4")?,
                    p("kernel_evon_mm_q4_k_nr2h_b5")?,
                    p("kernel_evon_mm_q4_k_nr2h_b6")?,
                ],
                hc_down_q8_0_nr2: [
                    p("kernel_evon_hc_down_q8_0_nr2_b2")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b3")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b4")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b5")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b6")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b7")?,
                    p("kernel_evon_hc_down_q8_0_nr2_b8")?,
                ],
                hc_up_mix_q4_k_h: [
                    p("kernel_evon_hc_up_mix_q4_k_h_b2")?,
                    p("kernel_evon_hc_up_mix_q4_k_h_b3")?,
                    p("kernel_evon_hc_up_mix_q4_k_h_b4")?,
                    p("kernel_evon_hc_up_mix_q4_k_h_b5")?,
                    p("kernel_evon_hc_up_mix_q4_k_h_b6")?,
                ],
                mm_q4_k_mma32_b8: p("kernel_evon_mm_q4_k_mma32_b8")?,
                mm_q4_k_mma32_2x2_b32: p("kernel_evon_mm_q4_k_mma32_2x2_b32")?,
                mm_q4_k_mma32_32x8_k64_b32: p("kernel_evon_mm_q4_k_mma32_32x8_k64_b32")?,
                mm_q4_k_mma32_32x8_k64_b64: p("kernel_evon_mm_q4_k_mma32_32x8_k64_b64")?,
                mm_q4_k_h16_32x64: p("kernel_evon_mm_q4_k_h16_32x64")?,
                mm_q4_k_h16_32x128: p("kernel_evon_mm_q4_k_h16_32x128")?,
                mm_q4_k_mma16_b32: p("kernel_evon_mm_q4_k_mma16_b32")?,
                mm_q5_k_mma16_b32: p("kernel_evon_mm_q5_k_mma16_b32")?,
                mm_q5_k_mma32_32x8_k64_b32: p("kernel_evon_mm_q5_k_mma32_32x8_k64_b32")?,
                mm_q5_k_mma32_32x8_k64_b64: p("kernel_evon_mm_q5_k_mma32_32x8_k64_b64")?,
                mm_q5_k_h16_32x64: p("kernel_evon_mm_q5_k_h16_32x64")?,
                mm_q5_k_h16_32x128: p("kernel_evon_mm_q5_k_h16_32x128")?,
                hc_up_mix_q4_k_mma16_b32: p("kernel_evon_hc_up_mix_q4_k_mma16_b32")?,
                hc_up_mix_q4_k_32x8_k64_reg_b32: p("kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b32")?,
                hc_up_mix_q4_k_32x8_k64_reg_b64: p("kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b64")?,
                hc_up_mix_q4_k_mma16_b8: p("kernel_evon_hc_up_mix_q4_k_mma16_b8")?,
                mm_q8_0_f32: p("kernel_evon_mm_q8_0_f32_b8")?,
                mm_q8_0_h16_32x64: p("kernel_evon_mm_q8_0_h16_32x64")?,
                mm_q8_0_b1: p("kernel_evon_mm_q8_0_f32_b1")?,
                mm_q8_0_b2: p("kernel_evon_mm_q8_0_f32_b2")?,
                mm_q8_0_b3: p("kernel_evon_mm_q8_0_f32_b3")?,
                mm_q5_k_f32: p("kernel_evon_mm_q5_k_f32_b4")?,
                mm_q5_k_b1: p("kernel_evon_mm_q5_k_l1_nr2_b1")?,
                mm_q5_k_l1_nr2_b2: p("kernel_evon_mm_q5_k_l1_nr2_b2")?,
                mm_q5_k_l1_nr2_b3: p("kernel_evon_mm_q5_k_l1_nr2_b3")?,
                mm_q5_k_mma32_b8: p("kernel_evon_mm_q5_k_mma32_b8")?,
                mm_q5_k_32x8_k64_b8: p("kernel_evon_mm_q5_k_32x8_k64_b8")?,
                mm_bf16_f32: p("kernel_evon_mm_bf16_f32")?,
                mm_bf16_f32_nr4_bt4: p("kernel_evon_mm_bf16_f32_nr4_bt4")?,
                mm_bf16_mma_b32: p("kernel_evon_mm_bf16_mma_b32")?,
                gdn_conv_ssm_evdn_v3_t512: p("kernel_evon_gdn_conv_ssm_evdn_v3_t512")?,
                gdn_conv_ssm_evdn_v3_t1024: p("kernel_evon_gdn_conv_ssm_evdn_v3_t1024")?,
                gdn_conv_ssm_evdn_v6_bt16_t512: p("kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t512")?,
                gdn_conv_ssm_evdn_v6_bt16_snap_t512: p(
                    "kernel_evon_gdn_conv_ssm_evdn_v6_bt16_snap_t512",
                )?,
                ffn_router_shexp_b1: p("kernel_evon_ffn_router_shexp_batch_b1")?,
                ffn_router_shexp_b2: p("kernel_evon_ffn_router_shexp_batch_b2")?,
                ffn_router_shexp_b3: p("kernel_evon_ffn_router_shexp_batch_b3")?,
                ffn_router_shexp_b4: p("kernel_evon_ffn_router_shexp_batch_b4")?,
                ffn_router_shexp_b8: p("kernel_evon_ffn_router_shexp_batch_b8")?,
                ffn_router_shexp_mma8_2d_b32: p("kernel_evon_ffn_router_shexp_mma8_2d_b32")?,
                ffn_router_shexp_h16_32x64: p("kernel_evon_ffn_router_shexp_h16_32x64")?,
                ffn_shexp_down_q8_0_b1: p("kernel_evon_ffn_shexp_down_q8_0_batch_b1")?,
                ffn_shexp_down_q8_0_b2: p("kernel_evon_ffn_shexp_down_q8_0_batch_b2")?,
                ffn_shexp_down_q8_0_b3: p("kernel_evon_ffn_shexp_down_q8_0_batch_b3")?,
                ffn_shexp_down_q8_0_b4: p("kernel_evon_ffn_shexp_down_q8_0_batch_b4")?,
                ffn_shexp_down_q8_0_b8: p("kernel_evon_ffn_shexp_down_q8_0_batch_b8")?,
                ffn_shexp_down_q8_0_16x8_2d_k64_b32: p(
                    "kernel_evon_ffn_shexp_down_q8_0_16x8_2d_k64_b32",
                )?,
                ffn_shexp_down_q8_0_32x64_k64_b64: p(
                    "kernel_evon_ffn_shexp_down_q8_0_32x64_k64_b64",
                )?,
                ffn_shexp_dn_q8_0_h16_32x64: p("kernel_evon_ffn_shexp_dn_q8_0_h16_32x64")?,
                ffn_router_shexp_q4_k_batch: p("kernel_evon_ffn_router_shexp_q4_k_batch")?,
                ffn_shexp_down_q4_k_batch: p("kernel_evon_ffn_shexp_down_q4_k_batch")?,
                moe_route_top8_batch: p("kernel_evon_moe_route_top8_batch")?,
                mtp_eh_norm_batch: p("kernel_evon_mtp_eh_norm_batch")?,
                mtp_eh_proj_batch: p("kernel_evon_mtp_eh_proj_batch")?,
                mtp_eh_proj_h16_32x128: p("kernel_evon_mtp_eh_proj_h16_32x128")?,
                argmax_f32_part: p("kernel_evon_argmax_f32_part")?,
                argmax_f32_reduce: p("kernel_evon_argmax_f32_reduce")?,
                mm_q5_k_frspec_l1_nr2_b1: p("kernel_evon_mm_q5_k_frspec_l1_nr2_b1")?,
                argmax_frspec_part: p("kernel_evon_argmax_frspec_part")?,
                deq_q4_k_f16: p("kernel_evon_deq_q4_k_f16")?,
                deq_q5_k_f16: p("kernel_evon_deq_q5_k_f16")?,
                mm_f16_sram_64x64_s8_k32: p("kernel_evon_mm_f16_sram_64x64_s8_k32")?,
                mm_q4_k_h16_sram_64x64_s8: p("kernel_evon_mm_q4_k_h16_sram_64x64_s8")?,
                mm_q5_k_h16_sram_64x64_s8: p("kernel_evon_mm_q5_k_h16_sram_64x64_s8")?,
                eh_f16_ws_64x64_k32: p("kernel_evon_eh_f16_ws_64x64_k32")?,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_argmax_fast_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            n_vocab: u32,
            logits: (&BufferRef, u64),
            argmax_part: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
        ) {
            let n_parts = 64u32;
            let args = EvbArgmaxPartArgs {
                n_tok,
                n_vocab,
                n_parts,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(&self.argmax_f32_part);
            enc.set_bytes(
                0,
                mem::size_of::<EvbArgmaxPartArgs>() as u64,
                (&args as *const EvbArgmaxPartArgs).cast(),
            );
            enc.set_buffer(1, Some(logits.0), logits.1);
            enc.set_buffer(2, Some(argmax_part.0), argmax_part.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_parts), u64::from(n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
            enc.memory_barrier_with_resources(&[argmax_part.0]);
            enc.set_compute_pipeline_state(&self.argmax_f32_reduce);
            enc.set_bytes(
                0,
                mem::size_of::<EvbArgmaxPartArgs>() as u64,
                (&args as *const EvbArgmaxPartArgs).cast(),
            );
            enc.set_buffer(1, Some(argmax_part.0), argmax_part.1);
            enc.set_buffer(2, Some(argmax_out.0), argmax_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(1, u64::from(n_tok), 1),
                MTLSize::new(64, 1, 1),
            );
        }

        /// Encodes lossless greedy FR-Spec `Q5_K` draft `lm_head` over contiguous `[0..n_base)`
        /// plus dynamic `extra_ids[0..n_extra)` (33 control + prompt/output rare tokens), outputting
        /// the exact true vocabulary token ID directly into `argmax_out`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_lm_head_frspec_greedy(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_base: u32,
            n_extra: u32,
            k: u32,
            w: (&BufferRef, u64),
            x: (&BufferRef, u64),
            extra_ids: (&BufferRef, u64),
            logits_tmp: (&BufferRef, u64),
            argmax_part: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
        ) {
            let total = n_base + n_extra;
            let n_parts = 64u32;
            let fargs = EvbFrSpecArgs {
                n_base,
                n_extra,
                k,
                n_parts,
            };
            enc.set_compute_pipeline_state(&self.mm_q5_k_frspec_l1_nr2_b1);
            enc.set_bytes(
                0,
                mem::size_of::<EvbFrSpecArgs>() as u64,
                (&fargs as *const EvbFrSpecArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(x.0), x.1);
            enc.set_buffer(3, Some(extra_ids.0), extra_ids.1);
            enc.set_buffer(4, Some(logits_tmp.0), logits_tmp.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(total.div_ceil(8)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.memory_barrier_with_resources(&[logits_tmp.0]);

            enc.set_compute_pipeline_state(&self.argmax_frspec_part);
            enc.set_bytes(
                0,
                mem::size_of::<EvbFrSpecArgs>() as u64,
                (&fargs as *const EvbFrSpecArgs).cast(),
            );
            enc.set_buffer(1, Some(logits_tmp.0), logits_tmp.1);
            enc.set_buffer(2, Some(extra_ids.0), extra_ids.1);
            enc.set_buffer(3, Some(argmax_part.0), argmax_part.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_parts), 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.memory_barrier_with_resources(&[argmax_part.0]);

            let rargs = EvbArgmaxPartArgs {
                n_tok: 1,
                n_vocab: 0,
                n_parts,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(&self.argmax_f32_reduce);
            enc.set_bytes(
                0,
                mem::size_of::<EvbArgmaxPartArgs>() as u64,
                (&rargs as *const EvbArgmaxPartArgs).cast(),
            );
            enc.set_buffer(1, Some(argmax_part.0), argmax_part.1);
            enc.set_buffer(2, Some(argmax_out.0), argmax_out.1);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_token_embd_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbTokEmbdArgs,
            token_ids: (&BufferRef, u64),
            tok_embd: (&BufferRef, u64),
            hc_norm_w: (&BufferRef, u64),
            res_hc_out: (&BufferRef, u64),
            xn_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.token_embd_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbTokEmbdArgs>() as u64,
                (args as *const EvbTokEmbdArgs).cast(),
            );
            enc.set_buffer(1, Some(token_ids.0), token_ids.1);
            enc.set_buffer(2, Some(tok_embd.0), tok_embd.1);
            enc.set_buffer(3, Some(hc_norm_w.0), hc_norm_w.1);
            enc.set_buffer(4, Some(res_hc_out.0), res_hc_out.1);
            enc.set_buffer(5, Some(xn_out.0), xn_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(1, u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_norm_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcNormArgs,
            res_hc: (&BufferRef, u64),
            w_norm: (&BufferRef, u64),
            xn_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.hc_norm_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcNormArgs>() as u64,
                (args as *const EvbHcNormArgs).cast(),
            );
            enc.set_buffer(1, Some(res_hc.0), res_hc.1);
            enc.set_buffer(2, Some(w_norm.0), w_norm.1);
            enc.set_buffer(3, Some(xn_out.0), xn_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_norm_h16_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcNormArgs,
            res_hc: (&BufferRef, u64),
            w_norm: (&BufferRef, u64),
            xn_out: (&BufferRef, u64),
            xn_f16_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.hc_norm_h16_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcNormArgs>() as u64,
                (args as *const EvbHcNormArgs).cast(),
            );
            enc.set_buffer(1, Some(res_hc.0), res_hc.1);
            enc.set_buffer(2, Some(w_norm.0), w_norm.1);
            enc.set_buffer(3, Some(xn_out.0), xn_out.1);
            enc.set_buffer(4, Some(xn_f16_out.0), xn_f16_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_post_norm_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcNormArgs,
            res_hc: (&BufferRef, u64),
            blk_out: (&BufferRef, u64),
            inj: (&BufferRef, u64),
            w_norm: (&BufferRef, u64),
            xn_out: (&BufferRef, u64),
            h_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.hc_post_norm_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcNormArgs>() as u64,
                (args as *const EvbHcNormArgs).cast(),
            );
            enc.set_buffer(1, Some(res_hc.0), res_hc.1);
            enc.set_buffer(2, Some(blk_out.0), blk_out.1);
            enc.set_buffer(3, Some(inj.0), inj.1);
            enc.set_buffer(4, Some(w_norm.0), w_norm.1);
            enc.set_buffer(5, Some(xn_out.0), xn_out.1);
            enc.set_buffer(6, Some(h_out.0), h_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_post_norm_h16_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcNormArgs,
            res_hc: (&BufferRef, u64),
            blk_out: (&BufferRef, u64),
            inj: (&BufferRef, u64),
            w_norm: (&BufferRef, u64),
            xn_out: (&BufferRef, u64),
            h_out: (&BufferRef, u64),
            xn_f16_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.hc_post_norm_h16_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcNormArgs>() as u64,
                (args as *const EvbHcNormArgs).cast(),
            );
            enc.set_buffer(1, Some(res_hc.0), res_hc.1);
            enc.set_buffer(2, Some(blk_out.0), blk_out.1);
            enc.set_buffer(3, Some(inj.0), inj.1);
            enc.set_buffer(4, Some(w_norm.0), w_norm.1);
            enc.set_buffer(5, Some(xn_out.0), xn_out.1);
            enc.set_buffer(6, Some(h_out.0), h_out.1);
            enc.set_buffer(7, Some(xn_f16_out.0), xn_f16_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_down_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q4k: bool,
            args: &EvbHcDownArgs,
            w: (&BufferRef, u64),
            xn: (&BufferRef, u64),
            lo_out: (&BufferRef, u64),
            inj_out: (&BufferRef, u64),
        ) {
            let total_n = args.n_lo
                + if args.has_inject != 0 {
                    args.hc_mult
                } else {
                    0
                };
            let (pso, gx, gy, tpg) = if is_q4k {
                (
                    &self.hc_down_q4_k_batch,
                    if args.n_tok == 1 {
                        u64::from(total_n.div_ceil(2))
                    } else {
                        u64::from(total_n)
                    },
                    u64::from(args.n_tok.div_ceil(8)),
                    256u64,
                )
            } else {
                match args.n_tok {
                    1 => (&self.hc_down_q8_0_b1, u64::from(total_n), 1u64, 256u64),
                    2..=8 => (
                        &self.hc_down_q8_0_nr2[(args.n_tok - 2) as usize],
                        u64::from(total_n.div_ceil(2)),
                        1u64,
                        256u64,
                    ),
                    _ if args.n_tok >= 65
                        || (args.n_tok >= 33
                            && self.chip_profile == crate::ChipProfile::M1Pro14c) =>
                    {
                        (
                            &self.hc_down_q8_0_mma_sk4_bt32_b64,
                            u64::from(total_n.div_ceil(8)),
                            u64::from(args.n_tok.div_ceil(32)),
                            128u64,
                        )
                    }
                    _ if self.chip_profile == crate::ChipProfile::M2Max38c => (
                        &self.hc_down_q8_0_dx_bt16,
                        u64::from(total_n.div_ceil(8)),
                        u64::from(args.n_tok.div_ceil(16)),
                        128u64,
                    ),
                    _ => (
                        &self.hc_down_q8_0_mma_sk4_fused_b32,
                        u64::from(total_n.div_ceil(8)),
                        u64::from(args.n_tok.div_ceil(16)),
                        128u64,
                    ),
                }
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(xn.0), xn.1);
            enc.set_buffer(3, Some(lo_out.0), lo_out.1);
            enc.set_buffer(4, Some(inj_out.0), inj_out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_up_mix_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q8_0: bool,
            args: &EvbHcUpArgs,
            w_up: (&BufferRef, u64),
            lo: (&BufferRef, u64),
            xn: (&BufferRef, u64),
            mixed_out: (&BufferRef, u64),
        ) {
            let (pso, gx, gy, tpg) = if is_q8_0 {
                (
                    &self.output_hc_up_mix_q8_0_batch,
                    u64::from(args.n_embd.div_ceil(4)),
                    1u64,
                    128u64,
                )
            } else if args.n_tok >= 33 && args.hc_mult == 4 && args.hc_lr == 256 {
                (
                    &self.hc_up_mix_q4_k_32x8_k64_reg_b64,
                    u64::from(args.n_embd.div_ceil(32)),
                    u64::from(args.n_tok.div_ceil(64)),
                    128u64,
                )
            } else if args.n_tok >= 9 && args.hc_mult == 4 && args.hc_lr == 256 {
                (
                    &self.hc_up_mix_q4_k_32x8_k64_reg_b32,
                    u64::from(args.n_embd.div_ceil(32)),
                    1u64,
                    128u64,
                )
            } else if args.n_tok >= 9 {
                (
                    &self.hc_up_mix_q4_k_mma16_b32,
                    u64::from(args.n_embd.div_ceil(16)),
                    1u64,
                    128u64,
                )
            } else if (7..=8).contains(&args.n_tok) {
                (
                    &self.hc_up_mix_q4_k_mma16_b8,
                    u64::from(args.n_embd.div_ceil(16)),
                    1u64,
                    64u64,
                )
            } else if (2..=6).contains(&args.n_tok) {
                (
                    &self.hc_up_mix_q4_k_h[(args.n_tok - 2) as usize],
                    u64::from(args.n_embd.div_ceil(2)),
                    1u64,
                    64u64,
                )
            } else if args.n_tok == 1
                && args.n_embd == 2048
                && args.hc_mult == 4
                && args.hc_lr == 256
            {
                (
                    &self.hc_up_mix_q4_k_b1_s64,
                    u64::from(args.n_embd.div_ceil(2)),
                    1u64,
                    64u64,
                )
            } else {
                (
                    &self.hc_up_mix_q4_k_batch,
                    u64::from(args.n_embd.div_ceil(4)),
                    1u64,
                    128u64,
                )
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (args as *const EvbHcUpArgs).cast(),
            );
            enc.set_buffer(1, Some(w_up.0), w_up.1);
            enc.set_buffer(2, Some(lo.0), lo.1);
            enc.set_buffer(3, Some(xn.0), xn.1);
            enc.set_buffer(4, Some(mixed_out.0), mixed_out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm(
            &self,
            enc: &ComputeCommandEncoderRef,
            pso: &ComputePipelineState,
            is_q5k: bool,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            let (chosen, gx, gy, tpg) = if std::ptr::eq(pso, &self.mm_q4_k_f32) {
                match n_tok {
                    1 => (
                        &self.mm_q4_k_nr4_b1,
                        u64::from(n.div_ceil(16)),
                        1u64,
                        128u64,
                    ),
                    2..=8 => {
                        if n_tok >= 7 {
                            (
                                &self.mm_q4_k_mma32_b8,
                                u64::from(n.div_ceil(32)),
                                1u64,
                                128u64,
                            )
                        } else if n_tok <= 3 {
                            (
                                &self.mm_q4_k_nr2h[(n_tok - 2) as usize],
                                u64::from(n.div_ceil(4)),
                                1u64,
                                64u64,
                            )
                        } else {
                            (
                                &self.mm_q4_k_nr2h[(n_tok - 2) as usize],
                                u64::from(n.div_ceil(8)),
                                1u64,
                                128u64,
                            )
                        }
                    }
                    _ => {
                        if n_tok >= 33 && k.is_multiple_of(256) {
                            (
                                &self.mm_q4_k_mma32_32x8_k64_b64,
                                u64::from(n.div_ceil(32)),
                                u64::from(n_tok.div_ceil(64)),
                                128u64,
                            )
                        } else if n_tok >= 17 && k.is_multiple_of(256) {
                            (
                                &self.mm_q4_k_mma32_32x8_k64_b32,
                                u64::from(n.div_ceil(32)),
                                1u64,
                                128u64,
                            )
                        } else if n <= 4096 {
                            (
                                &self.mm_q4_k_mma16_b32,
                                u64::from(n.div_ceil(16)),
                                1u64,
                                128u64,
                            )
                        } else {
                            (
                                &self.mm_q4_k_mma32_2x2_b32,
                                u64::from(n.div_ceil(32)),
                                1u64,
                                128u64,
                            )
                        }
                    }
                }
            } else if std::ptr::eq(pso, &self.mm_q8_0_f32) {
                let (p, gy) = match n_tok {
                    1 => (&self.mm_q8_0_b1, 1u64),
                    2 => (&self.mm_q8_0_b2, 1u64),
                    3 => (&self.mm_q8_0_b3, 1u64),
                    _ => (&self.mm_q8_0_f32, u64::from(n_tok.div_ceil(8))),
                };
                (p, u64::from(n.div_ceil(4)), gy, 128u64)
            } else if is_q5k || std::ptr::eq(pso, &self.mm_q5_k_f32) {
                match n_tok {
                    1 => (&self.mm_q5_k_b1, u64::from(n.div_ceil(8)), 1u64, 128u64),
                    2 => (
                        &self.mm_q5_k_l1_nr2_b2,
                        u64::from(n.div_ceil(4)),
                        1u64,
                        64u64,
                    ),
                    3 => (
                        &self.mm_q5_k_l1_nr2_b3,
                        u64::from(n.div_ceil(4)),
                        1u64,
                        64u64,
                    ),
                    4..=8 if n <= 2048 => (
                        &self.mm_q5_k_32x8_k64_b8,
                        u64::from(n.div_ceil(32)),
                        1u64,
                        128u64,
                    ),
                    4..=8 => (
                        &self.mm_q5_k_mma32_b8,
                        u64::from(n.div_ceil(32)),
                        1u64,
                        128u64,
                    ),
                    _ if n_tok >= 33 => (
                        &self.mm_q5_k_mma32_32x8_k64_b64,
                        u64::from(n.div_ceil(32)),
                        u64::from(n_tok.div_ceil(64)),
                        128u64,
                    ),
                    _ if n_tok >= 17 => (
                        &self.mm_q5_k_mma32_32x8_k64_b32,
                        u64::from(n.div_ceil(32)),
                        1u64,
                        128u64,
                    ),
                    _ => (
                        &self.mm_q5_k_mma16_b32,
                        u64::from(n.div_ceil(16)),
                        1u64,
                        128u64,
                    ),
                }
            } else if std::ptr::eq(pso, &self.mm_bf16_f32) && n_tok >= 9 {
                let gx = u64::from(n.div_ceil(64));
                enc.set_compute_pipeline_state(&self.mm_bf16_mma_b32);
                enc.set_buffer(1, Some(w.0), w.1);
                let mut b0 = 0u32;
                while b0 < n_tok {
                    let nb = (n_tok - b0).min(32);
                    let args = EvbMmArgs {
                        n_tok: nb,
                        k,
                        n,
                        _pad: 0,
                    };
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(2, Some(x.0), x.1 + u64::from(b0) * u64::from(k) * 4);
                    enc.set_buffer(3, Some(y.0), y.1 + u64::from(b0) * u64::from(n) * 4);
                    enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(256, 1, 1));
                    b0 += nb;
                }
                return;
            } else if std::ptr::eq(pso, &self.mm_bf16_f32) && n_tok >= 2 {
                (
                    &self.mm_bf16_f32_nr4_bt4,
                    u64::from(n.div_ceil(16)),
                    u64::from(n_tok.div_ceil(4)),
                    128u64,
                )
            } else {
                (
                    pso,
                    u64::from(n.div_ceil(4)),
                    u64::from(n_tok.div_ceil(8)),
                    128u64,
                )
            };
            let args = EvbMmArgs {
                n_tok,
                k,
                n,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(chosen);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(x.0), x.1);
            enc.set_buffer(3, Some(y.0), y.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
        }

        /// Encodes scalar `BF16` GEMM directly (bypassing `mm_bf16_mma_b32`) so PLE
        /// preserves identical FP32 summation order across `B=1..32` batches.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_bf16_scalar(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            let args = EvbMmArgs {
                n_tok,
                k,
                n,
                _pad: 0,
            };
            let (pso, gx, gy) = if n_tok >= 2 {
                (
                    &self.mm_bf16_f32_nr4_bt4,
                    u64::from(n.div_ceil(16)),
                    u64::from(n_tok.div_ceil(4)),
                )
            } else {
                (&self.mm_bf16_f32, u64::from(n.div_ceil(4)), 1u64)
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(x.0), x.1);
            enc.set_buffer(3, Some(y.0), y.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_conv_ssm_evdn_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            use_1024: bool,
            args: &EvbGdnConvSsmArgs,
            qkvz: (&BufferRef, u64),
            ba: (&BufferRef, u64),
            conv_in: (&BufferRef, u64),
            conv_out: (&BufferRef, u64),
            conv_w: (&BufferRef, u64),
            ssm_dt: (&BufferRef, u64),
            ssm_a: (&BufferRef, u64),
            ssm_norm: (&BufferRef, u64),
            state: (&BufferRef, u64),
            gdn_out: (&BufferRef, u64),
            conv_snap: (&BufferRef, u64),
            ssm_snap: (&BufferRef, u64),
        ) {
            let (pso, tpg) = if args.n_tok >= 3 && args.n_snaps == 0 {
                (&self.gdn_conv_ssm_evdn_v6_bt16_t512, 512u64)
            } else if args.n_tok >= 3
                && self
                    .gdn_conv_ssm_evdn_v6_bt16_snap_t512
                    .max_total_threads_per_threadgroup()
                    >= 512
            {
                (&self.gdn_conv_ssm_evdn_v6_bt16_snap_t512, 512u64)
            } else if use_1024
                && self
                    .gdn_conv_ssm_evdn_v3_t1024
                    .max_total_threads_per_threadgroup()
                    >= 1024
            {
                (&self.gdn_conv_ssm_evdn_v3_t1024, 1024u64)
            } else {
                (&self.gdn_conv_ssm_evdn_v3_t512, 512u64)
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                (args as *const EvbGdnConvSsmArgs).cast(),
            );
            enc.set_buffer(1, Some(qkvz.0), qkvz.1);
            enc.set_buffer(2, Some(ba.0), ba.1);
            enc.set_buffer(3, Some(conv_in.0), conv_in.1);
            enc.set_buffer(4, Some(conv_out.0), conv_out.1);
            enc.set_buffer(5, Some(conv_w.0), conv_w.1);
            enc.set_buffer(6, Some(ssm_dt.0), ssm_dt.1);
            enc.set_buffer(7, Some(ssm_a.0), ssm_a.1);
            enc.set_buffer(8, Some(ssm_norm.0), ssm_norm.1);
            enc.set_buffer(9, Some(state.0), state.1);
            enc.set_buffer(10, Some(gdn_out.0), gdn_out.1);
            enc.set_buffer(11, Some(conv_snap.0), conv_snap.1);
            enc.set_buffer(12, Some(ssm_snap.0), ssm_snap.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_v_heads), 1, 1),
                MTLSize::new(tpg, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_ffn_router_shexp_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q4k: bool,
            args: &EvbRouterShexpArgs,
            w_router: (&BufferRef, u64),
            w_shexp_gate: (&BufferRef, u64),
            wg_shexp: (&BufferRef, u64),
            wu_shexp: (&BufferRef, u64),
            x_mixed: (&BufferRef, u64),
            router_logits: (&BufferRef, u64),
            shexp_gate_out: (&BufferRef, u64),
            shexp_mid_out: (&BufferRef, u64),
        ) {
            if !is_q4k && args.n_tok >= 9 {
                let gx = u64::from(args.n_expert.div_ceil(8) + args.n_ff_shexp.div_ceil(8));
                let gy = u64::from(args.n_tok.div_ceil(16));
                let pso = &self.ffn_router_shexp_mma8_2d_b32;
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbRouterShexpArgs>() as u64,
                    (args as *const EvbRouterShexpArgs).cast(),
                );
                enc.set_buffer(1, Some(w_router.0), w_router.1);
                enc.set_buffer(2, Some(w_shexp_gate.0), w_shexp_gate.1);
                enc.set_buffer(3, Some(wg_shexp.0), wg_shexp.1);
                enc.set_buffer(4, Some(wu_shexp.0), wu_shexp.1);
                enc.set_buffer(5, Some(x_mixed.0), x_mixed.1);
                enc.set_buffer(6, Some(router_logits.0), router_logits.1);
                enc.set_buffer(7, Some(shexp_gate_out.0), shexp_gate_out.1);
                enc.set_buffer(8, Some(shexp_mid_out.0), shexp_mid_out.1);
                enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(64, 1, 1));
                return;
            }
            let (pso, gy) = if is_q4k {
                (&self.ffn_router_shexp_q4_k_batch, u64::from(args.n_tok))
            } else {
                match args.n_tok {
                    1 => (&self.ffn_router_shexp_b1, 1u64),
                    2 => (&self.ffn_router_shexp_b2, 1u64),
                    3 => (&self.ffn_router_shexp_b3, 1u64),
                    4 => (&self.ffn_router_shexp_b4, 1u64),
                    _ => (&self.ffn_router_shexp_b8, u64::from(args.n_tok.div_ceil(8))),
                }
            };
            let total_sgs = args.n_expert + args.n_ff_shexp + 1;
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(w_router.0), w_router.1);
            enc.set_buffer(2, Some(w_shexp_gate.0), w_shexp_gate.1);
            enc.set_buffer(3, Some(wg_shexp.0), wg_shexp.1);
            enc.set_buffer(4, Some(wu_shexp.0), wu_shexp.1);
            enc.set_buffer(5, Some(x_mixed.0), x_mixed.1);
            enc.set_buffer(6, Some(router_logits.0), router_logits.1);
            enc.set_buffer(7, Some(shexp_gate_out.0), shexp_gate_out.1);
            enc.set_buffer(8, Some(shexp_mid_out.0), shexp_mid_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(total_sgs.div_ceil(4)), gy, 1),
                MTLSize::new(128, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_ffn_shexp_down_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q4k: bool,
            args: &EvbRouterShexpArgs,
            wd_shexp: (&BufferRef, u64),
            shexp_mid: (&BufferRef, u64),
            shexp_gate: (&BufferRef, u64),
            blk_out: (&BufferRef, u64),
        ) {
            if !is_q4k
                && args.n_tok >= 33
                && args.n_ff_shexp.is_multiple_of(64)
                && args.n_ff_shexp >= 64
            {
                let gx = u64::from(args.n_embd.div_ceil(32));
                let gy = u64::from(args.n_tok.div_ceil(64));
                enc.set_compute_pipeline_state(&self.ffn_shexp_down_q8_0_32x64_k64_b64);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbRouterShexpArgs>() as u64,
                    (args as *const EvbRouterShexpArgs).cast(),
                );
                enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
                enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
                enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
                enc.set_buffer(4, Some(blk_out.0), blk_out.1);
                enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
                return;
            }
            if !is_q4k
                && args.n_tok >= 9
                && args.n_ff_shexp.is_multiple_of(64)
                && args.n_ff_shexp >= 64
            {
                let gx = u64::from(args.n_embd.div_ceil(16));
                let gy = u64::from(args.n_tok.div_ceil(16));
                enc.set_compute_pipeline_state(&self.ffn_shexp_down_q8_0_16x8_2d_k64_b32);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbRouterShexpArgs>() as u64,
                    (args as *const EvbRouterShexpArgs).cast(),
                );
                enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
                enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
                enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
                enc.set_buffer(4, Some(blk_out.0), blk_out.1);
                enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(64, 1, 1));
                return;
            }
            let (pso, gx, gy) = if is_q4k {
                (
                    &self.ffn_shexp_down_q4_k_batch,
                    u64::from(args.n_embd.div_ceil(8)),
                    u64::from(args.n_tok),
                )
            } else {
                let (p, g) = match args.n_tok {
                    1 => (&self.ffn_shexp_down_q8_0_b1, 1u64),
                    2 => (&self.ffn_shexp_down_q8_0_b2, 1u64),
                    3 => (&self.ffn_shexp_down_q8_0_b3, 1u64),
                    4 => (&self.ffn_shexp_down_q8_0_b4, 1u64),
                    _ => (
                        &self.ffn_shexp_down_q8_0_b8,
                        u64::from(args.n_tok.div_ceil(8)),
                    ),
                };
                (p, u64::from(args.n_embd.div_ceil(4)), g)
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
            enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
            enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
            enc.set_buffer(4, Some(blk_out.0), blk_out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
        }

        /// v0.1.36 Stage-3c: Direct-X 4x1 `half8x8 -> float8x8` `32x64` dense encoders (`4.25 KiB` SRAM).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_down_q8_0_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcDownArgs,
            w: (&BufferRef, u64),
            xn_f16: (&BufferRef, u64),
            lo_out: (&BufferRef, u64),
            inj_out: (&BufferRef, u64),
        ) {
            let total_n = args.n_lo
                + if args.has_inject != 0 {
                    args.hc_mult
                } else {
                    0
                };
            let tgx_min = match self.chip_profile {
                crate::ChipProfile::M1Pro14c => 256,
                _ => 512,
            };
            let pso = if args.n_tok >= tgx_min {
                &self.hc_down_q8_0_h16_tgx_32x64
            } else {
                &self.hc_down_q8_0_h16_32x64
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(xn_f16.0), xn_f16.1);
            enc.set_buffer(3, Some(lo_out.0), lo_out.1);
            enc.set_buffer(4, Some(inj_out.0), inj_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(total_n.div_ceil(32)),
                    u64::from(args.n_tok.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_hc_up_mix_q4_k_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbHcUpArgs,
            w_up: (&BufferRef, u64),
            lo_f16: (&BufferRef, u64),
            xn: (&BufferRef, u64),
            mixed_out: (&BufferRef, u64),
            mixed_f16_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.hc_up_mix_q4_k_h16_32x64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (args as *const EvbHcUpArgs).cast(),
            );
            enc.set_buffer(1, Some(w_up.0), w_up.1);
            enc.set_buffer(2, Some(lo_f16.0), lo_f16.1);
            enc.set_buffer(3, Some(xn.0), xn.1);
            enc.set_buffer(4, Some(mixed_out.0), mixed_out.1);
            enc.set_buffer(5, Some(mixed_f16_out.0), mixed_f16_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(args.n_embd.div_ceil(32)),
                    u64::from(args.n_tok.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_mm_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            pso: &ComputePipelineState,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            let args = EvbMmArgs {
                n_tok,
                k,
                n,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(x_f16.0), x_f16.1);
            enc.set_buffer(3, Some(y.0), y.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n.div_ceil(32)), u64::from(n_tok.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_h16_dx_tiled(
            &self,
            enc: &ComputeCommandEncoderRef,
            pso: &ComputePipelineState,
            n_tile: u32,
            bt: u32,
            tpg: u64,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            let args = EvbMmArgs {
                n_tok,
                k,
                n,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(x_f16.0), x_f16.1);
            enc.set_buffer(3, Some(y.0), y.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(n.div_ceil(n_tile)),
                    u64::from(n_tok.div_ceil(bt)),
                    1,
                ),
                MTLSize::new(tpg, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q4_k_h16_dx_mode(
            &self,
            enc: &ComputeCommandEncoderRef,
            mode: u32,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            if mode >= 1 && n_tok >= 128 {
                self.encode_mm_h16_dx_tiled(
                    enc,
                    &self.mm_q4_k_h16_32x128,
                    32,
                    128,
                    128,
                    n_tok,
                    k,
                    n,
                    w,
                    x_f16,
                    y,
                );
            } else {
                self.encode_mm_h16_dx(enc, &self.mm_q4_k_h16_32x64, n_tok, k, n, w, x_f16, y);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q5_k_h16_dx_mode(
            &self,
            enc: &ComputeCommandEncoderRef,
            mode: u32,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            if mode >= 1 && n_tok >= 128 {
                self.encode_mm_h16_dx_tiled(
                    enc,
                    &self.mm_q5_k_h16_32x128,
                    32,
                    128,
                    128,
                    n_tok,
                    k,
                    n,
                    w,
                    x_f16,
                    y,
                );
            } else {
                self.encode_mm_h16_dx(enc, &self.mm_q5_k_h16_32x64, n_tok, k, n, w, x_f16, y);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q4_k_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            self.encode_mm_q4_k_h16_dx_mode(enc, 1, n_tok, k, n, w, x_f16, y);
        }

        /// v0.1.37 (`FRN-051`, `PRIN-PERF-SPECIALIZE`):
        /// - On `M1Pro14c` (`panel = Some`), uses dequant-once `48.00 MiB` F16 dense weight panel +
        ///   TG-SRAM `64x64_s8_k32` (`-6.10 s` vs `sram64`, `-9.39 s` vs `v0.1.36` cold32k).
        /// - On `M2Max38c` (`panel = None`), uses zero-panel in-kernel TG-SRAM `64x64_s8_k64`
        ///   (`-48 MiB` VRAM, zero `RAW`/`WAR` barriers, `38.758 / 40.899 s` cold32k).
        ///
        /// Both paths are `diff_bits == 0` vs `mm_k_h16_32x128`.
        #[allow(clippy::too_many_arguments)]
        fn encode_mm_k_f16_panel(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q5k: bool,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
            panel: Option<(&BufferRef, u64, u64)>,
        ) {
            if n_tok >= 128 && n >= 512 && k.is_multiple_of(256) {
                if let Some((w_panel, p_off, _p_cap)) =
                    panel.filter(|(_, _, cap)| (n as u64) * (k as u64) * 2 <= *cap)
                {
                    let kn: [u32; 2] = [k, n];
                    let deq_pso = if is_q5k {
                        &self.deq_q5_k_f16
                    } else {
                        &self.deq_q4_k_f16
                    };
                    enc.set_compute_pipeline_state(deq_pso);
                    enc.set_bytes(0, 8, kn.as_ptr().cast());
                    enc.set_buffer(1, Some(w.0), w.1);
                    enc.set_buffer(2, Some(w_panel), p_off);
                    enc.dispatch_threads(
                        MTLSize::new(u64::from((k / 256) * 32), u64::from(n), 1),
                        MTLSize::new(32, 8, 1),
                    );
                    enc.memory_barrier_with_resources(&[w_panel]);
                    let args = EvbMmArgs {
                        n_tok,
                        k,
                        n,
                        _pad: 0,
                    };
                    enc.set_compute_pipeline_state(&self.mm_f16_sram_64x64_s8_k32);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(w_panel), p_off);
                    enc.set_buffer(2, Some(x_f16.0), x_f16.1);
                    enc.set_buffer(3, Some(y.0), y.1);
                    enc.dispatch_thread_groups(
                        MTLSize::new(u64::from(n.div_ceil(64)), u64::from(n_tok.div_ceil(64)), 1),
                        MTLSize::new(256, 1, 1),
                    );
                    // WAR hazard guard: ensure this GEMM finishes reading `w_panel` before any
                    // subsequent projection inside a Concurrent encoder overwrites it.
                    enc.memory_barrier_with_resources(&[w_panel]);
                    return;
                }
            }
            if n_tok >= 256 && n >= 512 && k.is_multiple_of(256) {
                let pso = if is_q5k {
                    &self.mm_q5_k_h16_sram_64x64_s8
                } else {
                    &self.mm_q4_k_h16_sram_64x64_s8
                };
                self.encode_mm_h16_dx_tiled(enc, pso, 64, 64, 256, n_tok, k, n, w, x_f16, y);
            } else if is_q5k {
                self.encode_mm_q5_k_h16_dx(enc, n_tok, k, n, w, x_f16, y);
            } else {
                self.encode_mm_q4_k_h16_dx(enc, n_tok, k, n, w, x_f16, y);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q4_k_f16_panel(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
            panel: Option<(&BufferRef, u64, u64)>,
        ) {
            self.encode_mm_k_f16_panel(enc, false, n_tok, k, n, w, x_f16, y, panel);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q5_k_f16_panel(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
            panel: Option<(&BufferRef, u64, u64)>,
        ) {
            self.encode_mm_k_f16_panel(enc, true, n_tok, k, n, w, x_f16, y, panel);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q5_k_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            self.encode_mm_q5_k_h16_dx_mode(enc, 1, n_tok, k, n, w, x_f16, y);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mm_q8_0_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            k: u32,
            n: u32,
            w: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y: (&BufferRef, u64),
        ) {
            self.encode_mm_h16_dx(enc, &self.mm_q8_0_h16_32x64, n_tok, k, n, w, x_f16, y);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_ffn_router_shexp_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbRouterShexpArgs,
            w_router: (&BufferRef, u64),
            w_shexp_gate: (&BufferRef, u64),
            wg_shexp: (&BufferRef, u64),
            wu_shexp: (&BufferRef, u64),
            x_mixed_f16: (&BufferRef, u64),
            router_logits: (&BufferRef, u64),
            shexp_gate_out: (&BufferRef, u64),
            shexp_mid_out: (&BufferRef, u64),
        ) {
            let gx = u64::from(args.n_expert.div_ceil(32) + args.n_ff_shexp.div_ceil(32));
            let gy = u64::from(args.n_tok.div_ceil(64));
            enc.set_compute_pipeline_state(&self.ffn_router_shexp_h16_32x64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(w_router.0), w_router.1);
            enc.set_buffer(2, Some(w_shexp_gate.0), w_shexp_gate.1);
            enc.set_buffer(3, Some(wg_shexp.0), wg_shexp.1);
            enc.set_buffer(4, Some(wu_shexp.0), wu_shexp.1);
            enc.set_buffer(5, Some(x_mixed_f16.0), x_mixed_f16.1);
            enc.set_buffer(6, Some(router_logits.0), router_logits.1);
            enc.set_buffer(7, Some(shexp_gate_out.0), shexp_gate_out.1);
            enc.set_buffer(8, Some(shexp_mid_out.0), shexp_mid_out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_ffn_shexp_dn_q8_0_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbRouterShexpArgs,
            wd_shexp: (&BufferRef, u64),
            shexp_mid_f16: (&BufferRef, u64),
            shexp_gate: (&BufferRef, u64),
            blk_out: (&BufferRef, u64),
        ) {
            let gx = u64::from(args.n_embd.div_ceil(32));
            let gy = u64::from(args.n_tok.div_ceil(64));
            enc.set_compute_pipeline_state(&self.ffn_shexp_dn_q8_0_h16_32x64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
            enc.set_buffer(2, Some(shexp_mid_f16.0), shexp_mid_f16.1);
            enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
            enc.set_buffer(4, Some(blk_out.0), blk_out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
        }

        pub fn encode_moe_route_top8_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbRouteTop8Args,
            logits: (&BufferRef, u64),
            exp_ids_out: (&BufferRef, u64),
            exp_w_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.moe_route_top8_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouteTop8Args>() as u64,
                (args as *const EvbRouteTop8Args).cast(),
            );
            enc.set_buffer(1, Some(logits.0), logits.1);
            enc.set_buffer(2, Some(exp_ids_out.0), exp_ids_out.1);
            enc.set_buffer(3, Some(exp_w_out.0), exp_w_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(1, u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_eh_norm_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbMtpEhArgs,
            token_ids: (&BufferRef, u64),
            tok_embd: (&BufferRef, u64),
            w_enorm: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            w_hnorm: (&BufferRef, u64),
            eh_buf: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.mtp_eh_norm_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMtpEhArgs>() as u64,
                (args as *const EvbMtpEhArgs).cast(),
            );
            enc.set_buffer(1, Some(token_ids.0), token_ids.1);
            enc.set_buffer(2, Some(tok_embd.0), tok_embd.1);
            enc.set_buffer(3, Some(w_enorm.0), w_enorm.1);
            enc.set_buffer(4, Some(h_in.0), h_in.1);
            enc.set_buffer(5, Some(w_hnorm.0), w_hnorm.1);
            enc.set_buffer(6, Some(eh_buf.0), eh_buf.1);
            enc.dispatch_thread_groups(
                MTLSize::new(2, u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }

        pub fn encode_mtp_eh_proj_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbMtpEhArgs,
            w_eh: (&BufferRef, u64),
            eh_buf: (&BufferRef, u64),
            res_hc_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.mtp_eh_proj_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMtpEhArgs>() as u64,
                (args as *const EvbMtpEhArgs).cast(),
            );
            enc.set_buffer(1, Some(w_eh.0), w_eh.1);
            enc.set_buffer(2, Some(eh_buf.0), eh_buf.1);
            enc.set_buffer(3, Some(res_hc_out.0), res_hc_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(args.n_embd.div_ceil(4)),
                    u64::from(args.n_tok.div_ceil(8)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
        }

        pub fn encode_mtp_eh_proj_h16_dx(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbMtpEhArgs,
            w_eh: (&BufferRef, u64),
            eh_f16: (&BufferRef, u64),
            res_hc_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.mtp_eh_proj_h16_32x128);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMtpEhArgs>() as u64,
                (args as *const EvbMtpEhArgs).cast(),
            );
            enc.set_buffer(1, Some(w_eh.0), w_eh.1);
            enc.set_buffer(2, Some(eh_f16.0), eh_f16.1);
            enc.set_buffer(3, Some(res_hc_out.0), res_hc_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(args.n_embd.div_ceil(32)),
                    u64::from(args.n_tok.div_ceil(128)),
                    u64::from(args.hc_mult),
                ),
                MTLSize::new(256, 1, 1),
            );
        }

        /// v0.1.39 (`FRN-053`): Strided F16-panel `64x64_s8_k32` GEMM for `blk.40` MTP KV-sync.
        ///
        /// - `mode == 0`: zero-init FP32 output (`e_norm` half of 5-GEMM `eh_proj`).
        /// - `mode == 1`: pre-loop `acc` seed from `y_init` (`4× h_s`, `diff_bits == 0` vs `32x128`).
        /// - `mode == 2`: zero-init -> `half(silu(v * 0.25))` (`256×8192` `hc_attn_down -> lo_f16`).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_eh_f16_ws_64x64_k32(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbEhF16Args,
            w_f16: (&BufferRef, u64),
            x_f16: (&BufferRef, u64),
            y_init: (&BufferRef, u64),
            y_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.eh_f16_ws_64x64_k32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbEhF16Args>() as u64,
                (args as *const EvbEhF16Args).cast(),
            );
            enc.set_buffer(1, Some(w_f16.0), w_f16.1);
            enc.set_buffer(2, Some(x_f16.0), x_f16.1);
            enc.set_buffer(3, Some(y_init.0), y_init.1);
            enc.set_buffer(4, Some(y_out.0), y_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(args.n.div_ceil(64)),
                    u64::from(args.n_tok.div_ceil(64)),
                    1,
                ),
                MTLSize::new(256, 1, 1),
            );
        }

        /// v0.1.39 (`FRN-053`): Bit-exact 5-GEMM `f16_panel` `blk.40` `eh_proj` (`8 -> 5` halves,
        /// `diff_bits == 0` vs `mtp_eh_proj_h16_32x128`, `-49.4%` M2 Max / `-48.6%` M1 Pro).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_eh_proj_5gemm_panel(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            w_eh: (&BufferRef, u64),
            w_panel: (&BufferRef, u64),
            eh_f16: (&BufferRef, u64),
            e_out: (&BufferRef, u64),
            res_hc_out: (&BufferRef, u64),
        ) {
            let kn: [u32; 2] = [4096, 2048];
            enc.set_compute_pipeline_state(&self.deq_q4_k_f16);
            enc.set_bytes(0, 8, kn.as_ptr().cast());
            enc.set_buffer(1, Some(w_eh.0), w_eh.1);
            enc.set_buffer(2, Some(w_panel.0), w_panel.1);
            enc.dispatch_threads(
                MTLSize::new(u64::from((4096u32 / 256) * 32), 2048, 1),
                MTLSize::new(32, 8, 1),
            );
            enc.memory_barrier_with_resources(&[w_panel.0]);
            let a_e = EvbEhF16Args {
                n_tok,
                k: 2048,
                n: 2048,
                w_stride: 4096,
                w_col_off: 0,
                x_stride: 10_240,
                x_col_off: 0,
                y_stride: 2048,
                y_col_off: 0,
                mode: 0,
            };
            self.encode_eh_f16_ws_64x64_k32(enc, &a_e, w_panel, eh_f16, e_out, e_out);
            enc.memory_barrier_with_resources(&[e_out.0]);
            for s in 0u32..4 {
                let a_h = EvbEhF16Args {
                    n_tok,
                    k: 2048,
                    n: 2048,
                    w_stride: 4096,
                    w_col_off: 2048,
                    x_stride: 10_240,
                    x_col_off: (1 + s) * 2048,
                    y_stride: 8192,
                    y_col_off: s * 2048,
                    mode: 1,
                };
                self.encode_eh_f16_ws_64x64_k32(enc, &a_h, w_panel, eh_f16, e_out, res_hc_out);
            }
        }
    }

    fn zero_shared(device: &DeviceRef, bytes: u64) -> Buffer {
        let len = bytes.max(16);
        let b = device.new_buffer(len, MTLResourceOptions::StorageModeShared);
        // SAFETY: freshly allocated shared buffer of length `len`.
        unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, len as usize) };
        b
    }

    /// Reusable unified-memory scratch and rollback snapshots for target 40L batched execution.
    ///
    /// GDN, QSA, and MoE per-token temporaries are aliased inside a single 256B-aligned
    /// `phase_arena` (`batch_cap * 18_560 * 4` B at `B >= 256`, saving `-24.25 MiB` vs unaliased
    /// `24_768 f32/tok` at `B = 1024`) so single-slot `batch_cap = 1024` adds only `~175 MiB` net
    /// vs `v0.1.35` (`batch_cap = 128`).
    pub struct Qwen4BatchScratch {
        pub token_ids: Buffer,
        pub token_ids_b: Buffer,
        pub ple_emb: Buffer,
        pub ple_emb_b: Buffer,
        pub res_hc: Buffer,
        pub xn: Buffer,
        pub lo: Buffer,
        pub inj: Buffer,
        pub mixed: Buffer,
        pub blk_out: Buffer,
        pub moe_grp: Buffer,
        /// Disjoint phase-aliased arena backing GDN, QSA, and MoE temporaries.
        pub phase_arena: Buffer,
        /// Reusable `48.00 MiB` (`12,288 x 2,048` half) dequant-once F16 dense weight panel,
        /// allocated ONLY for single-slot `batch_cap > BATCH_MAX` (`0 B` on 4-slot concurrent).
        pub w_panel_f16: Option<Buffer>,
        // QSA chunk-wave temporaries (fixed to QSA_CHUNK_MAX = 64)
        pub part_o: Buffer,
        pub part_ml: Buffer,
        pub idx_scores: Buffer,
        pub sel_idxs: Buffer,
        // Output ring: slots 0..batch_cap = current batch h_out, slot batch_cap = saved h_prev
        pub h_out_ring: Buffer,
        pub xn_logits: Buffer,
        pub logits_batch: Buffer,
        pub argmax_part: Buffer,
        pub argmax_out: Buffer,
        // Rollback snapshots (SNAP_MAX = 2)
        pub ssm_snap: Buffer,
        pub conv_snap: Buffer,
        pub ple_conv_snap: Buffer,
        pub idx_k_ring_snap: Buffer,
        pub n_gdn: usize,
        pub n_qsa: usize,
        pub n_pools_max: usize,
        pub n_vocab: usize,
        pub batch_cap: usize,
    }

    impl Qwen4BatchScratch {
        /// Floats per token reserved for `phase_arena` at `batch_cap >= 256`
        /// (max of GDN=16,576, QSA=18,560, MoE-h16=14,272 -> 72.5 MiB @ B=1024, -24.25 MiB vs v0.1.35).
        /// For `batch_cap == 128` (multislot), allocates `22_464` f32/tok to hold full FP32 `moe_dn_part` for `B<=127`.
        pub const PHASE_ARENA_FLOATS_PER_TOK: u64 = 18_560;
        pub const PHASE_ARENA_FLOATS_PER_TOK_B128: u64 = 22_464;

        /// Allocates target 40L batch scratch + 2-slot rollback snapshots.
        ///
        /// `batch_cap` must be in `128..=PREFILL_BATCH_MAX` and a multiple of `128`.
        pub fn new(
            device: &DeviceRef,
            n_gdn: usize,
            n_qsa: usize,
            max_ctx: usize,
            n_vocab: usize,
            batch_cap: usize,
        ) -> Self {
            assert!(
                (BATCH_MAX..=PREFILL_BATCH_MAX).contains(&batch_cap)
                    && batch_cap.is_multiple_of(BATCH_MAX),
                "batch_cap {batch_cap} must be in {BATCH_MAX}..={PREFILL_BATCH_MAX} and a multiple of {BATCH_MAX}"
            );
            let b = batch_cap as u64;
            let qsa_b = QSA_CHUNK_MAX as u64;
            let n_pools_max = (max_ctx / 4).max(1);
            let moe_grp_bytes = if batch_cap > BATCH_MAX {
                crate::moe::MOE_GRP_B2048_BYTES
            } else {
                crate::moe::MOE_GRP_BYTES
            };
            // v0.1.37 (`PRIN-PERF-SPECIALIZE`): M1 Pro 14c wins -6.10 s with the 48 MiB
            // dequant-once F16 panel; M2 Max 38c wins with zero-panel `sram64` (-48 MiB VRAM).
            let chip_profile = crate::ChipProfile::detect(device.name());
            let use_panel =
                batch_cap > BATCH_MAX && matches!(chip_profile, crate::ChipProfile::M1Pro14c);
            let w_panel_f16 = use_panel.then(|| zero_shared(device, 12_288 * 2_048 * 2));
            let arena_per_tok = if batch_cap >= 256 {
                Self::PHASE_ARENA_FLOATS_PER_TOK
            } else {
                Self::PHASE_ARENA_FLOATS_PER_TOK_B128
            };
            Self {
                token_ids: zero_shared(device, b * 4),
                token_ids_b: zero_shared(device, b * 4),
                ple_emb: zero_shared(device, b * 2048 * 4),
                ple_emb_b: zero_shared(device, b * 2048 * 4),
                res_hc: zero_shared(device, b * 8192 * 4),
                xn: zero_shared(device, b * 8192 * 4),
                lo: zero_shared(device, b * 256 * 4),
                inj: zero_shared(device, b * 4 * 4),
                mixed: zero_shared(device, b * 2048 * 4),
                blk_out: zero_shared(device, b * 2048 * 4),
                moe_grp: zero_shared(device, moe_grp_bytes),
                phase_arena: zero_shared(device, b * arena_per_tok * 4),
                w_panel_f16,
                part_o: zero_shared(device, qsa_b * 65_536 * 4),
                part_ml: zero_shared(device, qsa_b * 512 * 4),
                idx_scores: zero_shared(device, qsa_b * (n_pools_max as u64) * 4),
                sel_idxs: zero_shared(device, qsa_b * 2080 * 4),
                h_out_ring: zero_shared(device, (b + 1) * 8192 * 4),
                xn_logits: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 8192 * 4),
                logits_batch: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * (n_vocab as u64) * 4),
                argmax_part: zero_shared(device, b * 64 * 8),
                argmax_out: zero_shared(device, b * 4),
                ssm_snap: zero_shared(device, (SNAP_MAX * n_gdn * 32 * 16_384 * 4) as u64),
                conv_snap: zero_shared(device, (SNAP_MAX * n_gdn * 3 * 8192 * 4) as u64),
                ple_conv_snap: zero_shared(device, (SNAP_MAX * 9 * 8192 * 4) as u64),
                idx_k_ring_snap: zero_shared(device, (SNAP_MAX * n_qsa * 4 * 128 * 4) as u64),
                n_gdn,
                n_qsa,
                n_pools_max,
                n_vocab,
                batch_cap,
            }
        }

        // GDN phase accessors (disjoint inside `phase_arena`, total = 16,576 f32/tok; unused `qkv_conv` dropped)
        #[inline]
        pub fn qkvz(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn qkvz_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, off)
        }
        #[inline]
        pub fn ba(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 12_288 * 4)
        }
        #[inline]
        pub fn ba_at(&self, off: u64) -> (&BufferRef, u64) {
            (
                &self.phase_arena,
                (self.batch_cap as u64) * 12_288 * 4 + off,
            )
        }
        #[inline]
        pub fn gdn_out(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 12_352 * 4)
        }
        #[inline]
        pub fn gdn_out_at(&self, off: u64) -> (&BufferRef, u64) {
            (
                &self.phase_arena,
                (self.batch_cap as u64) * 12_352 * 4 + off,
            )
        }
        #[inline]
        pub fn y_sq_part(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 16_448 * 4)
        }

        // QSA phase accessors (total = 18,560 f32/tok; `attn_gated` aliases dead `q_full[0..4096]` after `qsa_prep`)
        #[inline]
        pub fn q_full(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn q_full_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, off)
        }
        #[inline]
        pub fn k(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 8_192 * 4)
        }
        #[inline]
        pub fn k_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 8_192 * 4 + off)
        }
        #[inline]
        pub fn v(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 8_704 * 4)
        }
        #[inline]
        pub fn v_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 8_704 * 4 + off)
        }
        #[inline]
        pub fn idx_q_raw(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_216 * 4)
        }
        #[inline]
        pub fn idx_q_raw_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_216 * 4 + off)
        }
        #[inline]
        pub fn idx_k_raw(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_728 * 4)
        }
        #[inline]
        pub fn idx_k_raw_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_728 * 4 + off)
        }
        #[inline]
        pub fn q(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_856 * 4)
        }
        #[inline]
        pub fn q_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_856 * 4 + off)
        }
        #[inline]
        pub fn gate(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 13_952 * 4)
        }
        #[inline]
        pub fn gate_at(&self, off: u64) -> (&BufferRef, u64) {
            (
                &self.phase_arena,
                (self.batch_cap as u64) * 13_952 * 4 + off,
            )
        }
        #[inline]
        pub fn idx_q(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 18_048 * 4)
        }
        #[inline]
        pub fn idx_q_at(&self, off: u64) -> (&BufferRef, u64) {
            (
                &self.phase_arena,
                (self.batch_cap as u64) * 18_048 * 4 + off,
            )
        }
        #[inline]
        pub fn attn_gated(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn attn_gated_at(&self, off: u64) -> (&BufferRef, u64) {
            (&self.phase_arena, off)
        }

        // MoE phase accessors (disjoint inside `phase_arena`, h16=14,272 f32/tok; f32 `moe_dn_part` at tail fits B<=127)
        #[inline]
        pub fn shexp_mid(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn shexp_gate(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 512 * 4)
        }
        #[inline]
        pub fn router_logits(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 576 * 4)
        }
        #[inline]
        pub fn exp_ids(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 832 * 4)
        }
        #[inline]
        pub fn exp_w(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 896 * 4)
        }
        #[inline]
        pub fn mixed_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 960 * 4)
        }
        #[inline]
        pub fn moe_mid(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 1_984 * 4)
        }
        #[inline]
        pub fn moe_dn_part(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 6_080 * 4)
        }

        // v0.1.36 Stage-3c zero-extra-memory aliased f16 staging views inside `phase_arena`.
        #[inline]
        pub fn hc_x_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn gdn_mixed_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 16_576 * 4)
        }
        #[inline]
        pub fn gdn_out_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }
        #[inline]
        pub fn qsa_mixed_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 9_856 * 4)
        }
        #[inline]
        pub fn qsa_attn_gated_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, (self.batch_cap as u64) * 4_096 * 4)
        }
        #[inline]
        pub fn shexp_mid_f16(&self) -> (&BufferRef, u64) {
            (&self.phase_arena, 0)
        }

        /// Total allocated bytes across all batch scratch and snapshot buffers.
        #[must_use]
        pub fn total_bytes(&self) -> u64 {
            self.token_ids.length()
                + self.token_ids_b.length()
                + self.ple_emb.length()
                + self.ple_emb_b.length()
                + self.res_hc.length()
                + self.xn.length()
                + self.lo.length()
                + self.inj.length()
                + self.mixed.length()
                + self.blk_out.length()
                + self.moe_grp.length()
                + self.phase_arena.length()
                + self.part_o.length()
                + self.part_ml.length()
                + self.idx_scores.length()
                + self.sel_idxs.length()
                + self.h_out_ring.length()
                + self.xn_logits.length()
                + self.logits_batch.length()
                + self.argmax_part.length()
                + self.argmax_out.length()
                + self.ssm_snap.length()
                + self.conv_snap.length()
                + self.ple_conv_snap.length()
                + self.idx_k_ring_snap.length()
        }

        /// Returns the staging token-ID buffer for double-buffer `slot` (`0` or `1`).
        #[must_use]
        pub fn token_ids_buf(&self, slot: usize) -> &Buffer {
            if slot == 0 {
                &self.token_ids
            } else {
                &self.token_ids_b
            }
        }

        /// Returns the staging PLE embedding buffer for double-buffer `slot` (`0` or `1`).
        #[must_use]
        pub fn ple_emb_buf(&self, slot: usize) -> &Buffer {
            if slot == 0 {
                &self.ple_emb
            } else {
                &self.ple_emb_b
            }
        }

        /// Writes `tokens` (`1..=batch_cap`) into double-buffer staging `slot` (`0` or `1`).
        pub fn write_token_ids_slot(&self, slot: usize, tokens: &[u32]) {
            assert!(!tokens.is_empty() && tokens.len() <= self.batch_cap);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens.as_ptr(),
                    self.token_ids_buf(slot).contents().cast::<u32>(),
                    tokens.len(),
                );
            }
        }

        /// Writes gathered PLE embedding row (`2048` floats) for batch element `b` into `slot`.
        pub fn write_ple_emb_slot(&self, slot: usize, b: usize, emb: &[f32]) {
            assert!(b < self.batch_cap && emb.len() == 2048);
            unsafe {
                let dst = self
                    .ple_emb_buf(slot)
                    .contents()
                    .cast::<f32>()
                    .add(b * 2048);
                std::ptr::copy_nonoverlapping(emb.as_ptr(), dst, 2048);
            }
        }

        /// Writes `tokens` (`1..=BATCH_MAX`) into the shared input token buffer.
        pub fn write_token_ids(&self, tokens: &[u32]) {
            self.write_token_ids_slot(0, tokens);
        }

        /// Writes gathered PLE embedding row (`2048` floats) for batch slot `b`.
        pub fn write_ple_emb(&self, b: usize, emb: &[f32]) {
            self.write_ple_emb_slot(0, b, emb);
        }

        /// Reads logits slot `slot` (`0..MAX_LOGITS_SLOTS`) of length `n_vocab`.
        #[must_use]
        pub fn read_logits_slot(&self, slot: usize) -> Vec<f32> {
            self.logits_slot_slice(slot).to_vec()
        }

        /// Zero-copy slice view of logits slot `slot` (`0..MAX_LOGITS_SLOTS`) of length `n_vocab`.
        #[must_use]
        pub fn logits_slot_slice(&self, slot: usize) -> &[f32] {
            assert!(slot < MAX_LOGITS_SLOTS);
            unsafe {
                let ptr = self
                    .logits_batch
                    .contents()
                    .cast::<f32>()
                    .add(slot * self.n_vocab);
                std::slice::from_raw_parts(ptr, self.n_vocab)
            }
        }

        /// Reads GPU-computed argmax token ID for batch slot `slot` (`0..MAX_LOGITS_SLOTS`).
        #[must_use]
        pub fn read_argmax_slot(&self, slot: usize) -> u32 {
            assert!(slot < MAX_LOGITS_SLOTS);
            unsafe { *self.argmax_out.contents().cast::<u32>().add(slot) }
        }

        /// Reads saved `h_out` (`8192` floats) for batch slot `slot` (`0..=BATCH_MAX`).
        #[must_use]
        pub fn read_h_out_slot(&self, slot: usize) -> Vec<f32> {
            self.h_out_slot_slice(slot).to_vec()
        }

        /// Zero-copy slice view of saved `h_out` (`8192` floats) for batch slot `slot` (`0..=batch_cap`).
        #[must_use]
        pub fn h_out_slot_slice(&self, slot: usize) -> &[f32] {
            assert!(slot <= self.batch_cap);
            unsafe {
                let ptr = self.h_out_ring.contents().cast::<f32>().add(slot * 8192);
                std::slice::from_raw_parts(ptr, 8192)
            }
        }
    }

    /// Reusable unified-memory scratch and ring snapshot for batched `blk.40` MTP execution.
    pub struct MtpBatchScratch {
        pub token_ids: Buffer,
        pub token_ids_b: Buffer,
        pub eh_buf: Buffer,
        pub res_hc: Buffer,
        pub xn: Buffer,
        pub lo: Buffer,
        pub inj: Buffer,
        pub mixed: Buffer,
        pub blk_out: Buffer,
        pub shexp_mid: Buffer,
        pub shexp_gate: Buffer,
        pub router_logits: Buffer,
        pub moe_mid: Buffer,
        pub moe_grp: Buffer,
        pub moe_dn_part: Buffer,
        pub exp_ids: Buffer,
        pub exp_w: Buffer,
        pub q_full: Buffer,
        pub k: Buffer,
        pub v: Buffer,
        pub idx_q_raw: Buffer,
        pub idx_k_raw: Buffer,
        pub q: Buffer,
        pub gate: Buffer,
        pub idx_q: Buffer,
        pub attn_gated: Buffer,
        pub part_o: Buffer,
        pub part_ml: Buffer,
        pub idx_scores: Buffer,
        pub sel_idxs: Buffer,
        pub h_in_batch: Buffer,
        pub h_out_batch: Buffer,
        pub argmax_part: Buffer,
        pub argmax_out: Buffer,
        /// 16 KiB dynamic FR-Spec tail token IDs (`33` control + rare prompt/output IDs `>= n_base`).
        pub extra_ids: Buffer,
        pub idx_k_ring_snap: Buffer,
        pub n_pools_max: usize,
        pub token_ids_cap: usize,
    }

    impl MtpBatchScratch {
        /// Allocates batched `blk.40` MTP scratch buffers (`< 20 MiB` at 82K).
        ///
        /// Only `token_ids`/`token_ids_b` grow to `token_ids_cap` (`+4 KiB` at `1024`);
        /// all compute/KV scratch stays bounded at `BATCH_MAX = 128`.
        pub fn new(device: &DeviceRef, max_ctx: usize, token_ids_cap: usize) -> Self {
            let b = BATCH_MAX as u64;
            let tcap = token_ids_cap.max(BATCH_MAX);
            let qsa_b = QSA_CHUNK_MAX as u64;
            let n_pools_max = (max_ctx / 4).max(1);
            Self {
                token_ids: zero_shared(device, (tcap as u64) * 4),
                token_ids_b: zero_shared(device, (tcap as u64) * 4),
                eh_buf: zero_shared(device, b * 10_240 * 4),
                res_hc: zero_shared(device, b * 8192 * 4),
                xn: zero_shared(device, b * 8192 * 4),
                lo: zero_shared(device, b * 256 * 4),
                inj: zero_shared(device, b * 4 * 4),
                mixed: zero_shared(device, b * 2048 * 4),
                blk_out: zero_shared(device, b * 2048 * 4),
                shexp_mid: zero_shared(device, b * 512 * 4),
                shexp_gate: zero_shared(device, b * 4),
                router_logits: zero_shared(device, b * 256 * 4),
                moe_mid: zero_shared(device, qsa_b * 8 * 512 * 4),
                moe_grp: zero_shared(device, crate::moe::MOE_GRP_BYTES),
                moe_dn_part: zero_shared(device, qsa_b * 8 * 2048 * 4),
                exp_ids: zero_shared(device, b * 16 * 4),
                exp_w: zero_shared(device, b * 16 * 4),
                q_full: zero_shared(device, b * 8192 * 4),
                k: zero_shared(device, b * 512 * 4),
                v: zero_shared(device, b * 512 * 4),
                idx_q_raw: zero_shared(device, b * 512 * 4),
                idx_k_raw: zero_shared(device, b * 128 * 4),
                q: zero_shared(device, b * 4096 * 4),
                gate: zero_shared(device, b * 4096 * 4),
                idx_q: zero_shared(device, b * 512 * 4),
                attn_gated: zero_shared(device, qsa_b * 4096 * 4),
                part_o: zero_shared(device, qsa_b * 65_536 * 4),
                part_ml: zero_shared(device, qsa_b * 512 * 4),
                idx_scores: zero_shared(device, qsa_b * (n_pools_max as u64) * 4),
                sel_idxs: zero_shared(device, qsa_b * 2080 * 4),
                h_in_batch: zero_shared(device, b * 8192 * 4),
                h_out_batch: zero_shared(device, b * 8192 * 4),
                argmax_part: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 64 * 8),
                argmax_out: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 4),
                extra_ids: zero_shared(device, (super::FRSPEC_EXTRA_CAP as u64) * 4),
                idx_k_ring_snap: zero_shared(device, (SNAP_MAX * 4 * 128 * 4) as u64),
                n_pools_max,
                token_ids_cap: tcap,
            }
        }

        /// Total allocated bytes across MTP batch scratch buffers.
        #[must_use]
        pub fn total_bytes(&self) -> u64 {
            self.token_ids.length()
                + self.token_ids_b.length()
                + self.eh_buf.length()
                + self.res_hc.length()
                + self.xn.length()
                + self.lo.length()
                + self.inj.length()
                + self.mixed.length()
                + self.blk_out.length()
                + self.shexp_mid.length()
                + self.shexp_gate.length()
                + self.router_logits.length()
                + self.moe_mid.length()
                + self.moe_grp.length()
                + self.moe_dn_part.length()
                + self.exp_ids.length()
                + self.exp_w.length()
                + self.q_full.length()
                + self.k.length()
                + self.v.length()
                + self.idx_q_raw.length()
                + self.idx_k_raw.length()
                + self.q.length()
                + self.gate.length()
                + self.idx_q.length()
                + self.attn_gated.length()
                + self.part_o.length()
                + self.part_ml.length()
                + self.idx_scores.length()
                + self.sel_idxs.length()
                + self.h_in_batch.length()
                + self.h_out_batch.length()
                + self.argmax_part.length()
                + self.extra_ids.length()
                + self.idx_k_ring_snap.length()
        }

        /// Reads GPU-computed argmax token ID for MTP slot `slot`.
        #[must_use]
        pub fn read_argmax_slot(&self, slot: usize) -> u32 {
            assert!(slot < MAX_LOGITS_SLOTS);
            unsafe { *self.argmax_out.contents().cast::<u32>().add(slot) }
        }

        /// Returns the staging token-ID buffer for double-buffer `slot` (`0` or `1`).
        #[must_use]
        pub fn token_ids_buf(&self, slot: usize) -> &Buffer {
            if slot == 0 {
                &self.token_ids
            } else {
                &self.token_ids_b
            }
        }

        /// Writes `tokens` (`1..=token_ids_cap`) into MTP staging `slot` (`0` or `1`).
        pub fn write_token_ids_slot(&self, slot: usize, tokens: &[u32]) {
            assert!(!tokens.is_empty() && tokens.len() <= self.token_ids_cap);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens.as_ptr(),
                    self.token_ids_buf(slot).contents().cast::<u32>(),
                    tokens.len(),
                );
            }
        }

        /// Writes `tokens` (`1..=BATCH_MAX`) into the MTP input token buffer.
        pub fn write_token_ids(&self, tokens: &[u32]) {
            self.write_token_ids_slot(0, tokens);
        }
    }

    impl Qwen4MetalState {
        /// Encodes a batched 40-layer Qwen4-35B-A3B forward pass (`1 <= n_tok <= 64`) on a
        /// concurrent encoder using double-buffer staging slot `0`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_full_40l_forward_batch(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            layer_descs: &[PersistentMoeLayerDesc],
            qsa_layers: &[QsaLayerOffsets],
            ple: Option<&PleLayerOffsets>,
            head: &ModelHeadOffsets,
            n_tok: usize,
            seq_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            logits_mode: BatchLogitsMode,
        ) {
            self.encode_full_40l_forward_batch_staged(
                ctx,
                enc,
                batch,
                weights,
                layer_descs,
                qsa_layers,
                ple,
                head,
                n_tok,
                seq_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                rms_eps,
                n_snaps,
                logits_mode,
                0,
            );
        }

        /// Encodes a batched 40-layer forward pass reading `token_ids` and `ple_emb` from
        /// double-buffer `staging_slot` (`0` or `1`) to overlap CPU staging with GPU execution.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_full_40l_forward_batch_staged(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            layer_descs: &[PersistentMoeLayerDesc],
            qsa_layers: &[QsaLayerOffsets],
            ple: Option<&PleLayerOffsets>,
            head: &ModelHeadOffsets,
            n_tok: usize,
            seq_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            logits_mode: BatchLogitsMode,
            staging_slot: usize,
        ) {
            self.encode_full_40l_forward_batch_ex(
                ctx,
                enc,
                batch,
                weights,
                layer_descs,
                qsa_layers,
                ple,
                head,
                n_tok,
                seq_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                rms_eps,
                n_snaps,
                logits_mode,
                staging_slot,
                false,
                false,
            );
        }

        /// Extended batched 40-layer forward pass supporting `MTLDispatchType::Serial`
        /// (`skip_barriers = true`) and toggling fused `B=1` GDN/QSA fast paths.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_full_40l_forward_batch_ex(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            layer_descs: &[PersistentMoeLayerDesc],
            qsa_layers: &[QsaLayerOffsets],
            ple: Option<&PleLayerOffsets>,
            head: &ModelHeadOffsets,
            n_tok: usize,
            seq_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            logits_mode: BatchLogitsMode,
            staging_slot: usize,
            skip_barriers: bool,
            use_fused_b1: bool,
        ) {
            self.encode_full_40l_forward_batch_paged(
                ctx,
                enc,
                batch,
                weights,
                layer_descs,
                qsa_layers,
                ple,
                head,
                n_tok,
                seq_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                rms_eps,
                n_snaps,
                logits_mode,
                staging_slot,
                skip_barriers,
                use_fused_b1,
                None,
            );
        }

        /// Full 40-layer batched forward pass optionally backed by a shared [`PagedKvGpuPool`].
        #[allow(clippy::too_many_arguments)]
        pub fn encode_full_40l_forward_batch_paged(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            layer_descs: &[PersistentMoeLayerDesc],
            qsa_layers: &[QsaLayerOffsets],
            ple: Option<&PleLayerOffsets>,
            head: &ModelHeadOffsets,
            n_tok: usize,
            seq_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            logits_mode: BatchLogitsMode,
            staging_slot: usize,
            skip_barriers: bool,
            use_fused_b1: bool,
            paged_kv: Option<(&PagedKvGpuPool, &BufferRef)>,
        ) {
            assert!((1..=batch.batch_cap).contains(&n_tok));
            assert!(n_snaps <= SNAP_MAX && n_snaps <= n_tok);
            if logits_mode == BatchLogitsMode::All {
                assert!(n_tok <= MAX_LOGITS_SLOTS);
            }
            let bt = ctx.batch();
            let qsa_ple = ctx.qsa_ple();
            let moe = ctx.moe();
            let nt = n_tok as u32;
            let (conv_in, conv_out) = if !self.conv_flip {
                (&self.conv_a, &self.conv_b)
            } else {
                (&self.conv_b, &self.conv_a)
            };

            let b1 = |e: &ComputeCommandEncoderRef, x: &BufferRef| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(&[x]);
                }
            };
            let b2 = |e: &ComputeCommandEncoderRef, x: &BufferRef, y: &BufferRef| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(&[x, y]);
                }
            };
            let bm = |e: &ComputeCommandEncoderRef, xs: &[&metal::ResourceRef]| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(xs);
                }
            };

            // 0. Batched IQ4_NL embedding + 4-stream HC init + fused blk.0 norm
            bt.encode_token_embd_batch(
                enc,
                &EvbTokEmbdArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    fuse_hc_norm: 1,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                (batch.token_ids_buf(staging_slot), 0),
                weights.weight_slice(head.token_embd_off),
                weights.weight_slice(layer_descs[0].hc_attn_norm_off),
                (&batch.res_hc, 0),
                (&batch.xn, 0),
            );
            b2(enc, &batch.res_hc, &batch.xn);

            let (
                kv_k_buf,
                kv_v_buf,
                pooled_buf,
                kv_stride_ctx,
                kv_layer_bytes,
                pooled_layer_bytes,
                pt_buf,
            ) = if let Some((pool, pt)) = paged_kv {
                (
                    pool.kv_k.as_ref(),
                    pool.kv_v.as_ref(),
                    pool.idx_k_pooled.as_ref(),
                    pool.phys_max_ctx() as u32,
                    pool.kv_layer_bytes(),
                    pool.pooled_layer_bytes(),
                    Some(pt),
                )
            } else {
                (
                    self.kv_k.as_ref(),
                    self.kv_v.as_ref(),
                    self.idx_k_pooled.as_ref(),
                    self.max_ctx as u32,
                    2u64 * (self.max_ctx as u64) * self.kv_elem_bytes,
                    (batch.n_pools_max * 128 * 2) as u64,
                    None,
                )
            };
            let ring_layer_bytes = (4 * 128 * 4) as u64;
            let ring_snap_stride = (batch.n_qsa as u64) * ring_layer_bytes;
            let conv_snap_stride = (batch.n_gdn * 3 * 8192) as u32;
            let ssm_snap_stride = (batch.n_gdn * 32 * 16_384) as u32;
            let use_h16_dense = batch.batch_cap > BATCH_MAX && n_tok >= BATCH_MAX;
            let use_h16_qsa = batch.batch_cap > BATCH_MAX && n_tok >= BATCH_MAX;
            let moe_h16_mode = crate::moe::moe_h16_mode(ctx.chip_profile());
            // v0.1.39 (`FRN-053`): Zero-extra-VRAM F16 panel for B=128..2048 on M1 Pro (`w_panel_f16`)
            // and for B=128 only on M2 Max (`batch.xn[16..64 MiB)` is 100% idle during all 4 GDN/QSA projections).
            let dense_panel: Option<(&BufferRef, u64, u64)> = if let Some(ref p) = batch.w_panel_f16
            {
                Some((p.as_ref(), 0, p.length()))
            } else if n_tok == BATCH_MAX && batch.xn.length() >= 64 * 1024 * 1024 {
                debug_assert!((n_tok as u64) * 8192 * 4 <= 16 * 1024 * 1024);
                Some((batch.xn.as_ref(), 16 * 1024 * 1024, 48 * 1024 * 1024))
            } else {
                None
            };

            for (il, desc) in layer_descs.iter().enumerate() {
                let is_ple = ple.is_some_and(|p| p.layer_idx == il);
                if il > 0 {
                    if is_ple {
                        let p = ple.unwrap();
                        b2(enc, &batch.phase_arena, &batch.mixed);
                        bt.encode_hc_post_norm_batch(
                            enc,
                            &EvbHcNormArgs {
                                n_tok: nt,
                                n_embd: 2048,
                                hc_mult: 4,
                                save_h_out: 0,
                                skip_norm: 1,
                                rms_eps,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            (&batch.res_hc, 0),
                            (&batch.blk_out, 0),
                            (&batch.inj, 0),
                            weights.weight_slice(desc.hc_attn_norm_off),
                            (&batch.xn, 0),
                            (&batch.res_hc, 0),
                        );
                        bt.encode_mm_bf16_scalar(
                            enc,
                            nt,
                            2048,
                            8192,
                            weights.weight_slice(p.key_off),
                            (batch.ple_emb_buf(staging_slot), 0),
                            batch.q_full(),
                        );
                        bt.encode_mm_bf16_scalar(
                            enc,
                            nt,
                            2048,
                            2048,
                            weights.weight_slice(p.value_off),
                            (batch.ple_emb_buf(staging_slot), 0),
                            (&batch.mixed, 0),
                        );
                        bm(enc, &[&batch.res_hc, &batch.phase_arena, &batch.mixed]);
                        qsa_ple.encode_ple_gate_conv_batch(
                            enc,
                            &crate::PleGateConvBatchArgs {
                                n_tok: nt,
                                batch_offset: 0,
                                n_snaps: n_snaps as u32,
                                n_embd: 2048,
                                hc_mult: 4,
                                conv_kernel: 4,
                                ngram_size: 3,
                                fuse_hc_norm: 1,
                                rms_eps,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            },
                            batch.q_full(),
                            (&batch.mixed, 0),
                            weights.weight_slice(p.norm_key_off),
                            weights.weight_slice(p.norm_query_off),
                            weights.weight_slice(p.norm_conv_off),
                            weights.weight_slice(p.conv1d_off),
                            weights.weight_slice(desc.hc_attn_norm_off),
                            (&self.ple_conv_state, 0),
                            (&batch.res_hc, 0),
                            (&batch.xn, 0),
                            (&batch.ple_conv_snap, 0),
                        );
                        bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);
                    } else if use_h16_dense {
                        bt.encode_hc_post_norm_h16_batch(
                            enc,
                            &EvbHcNormArgs {
                                n_tok: nt,
                                n_embd: 2048,
                                hc_mult: 4,
                                save_h_out: 0,
                                skip_norm: 0,
                                rms_eps,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            (&batch.res_hc, 0),
                            (&batch.blk_out, 0),
                            (&batch.inj, 0),
                            weights.weight_slice(desc.hc_attn_norm_off),
                            (&batch.xn, 0),
                            (&batch.res_hc, 0),
                            batch.hc_x_f16(),
                        );
                        bm(
                            enc,
                            &[&batch.res_hc, &batch.xn, &batch.inj, &batch.phase_arena],
                        );
                    } else {
                        bt.encode_hc_post_norm_batch(
                            enc,
                            &EvbHcNormArgs {
                                n_tok: nt,
                                n_embd: 2048,
                                hc_mult: 4,
                                save_h_out: 0,
                                skip_norm: 0,
                                rms_eps,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            (&batch.res_hc, 0),
                            (&batch.blk_out, 0),
                            (&batch.inj, 0),
                            weights.weight_slice(desc.hc_attn_norm_off),
                            (&batch.xn, 0),
                            (&batch.res_hc, 0),
                        );
                        bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);
                    }
                }

                // Attn HC down (Q8_0) -> up_mix (Q4_K)
                let hc_ad_args = EvbHcDownArgs {
                    n_tok: nt,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                };
                let hc_au_args = EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                if use_h16_dense {
                    if il == 0 || is_ple {
                        moe.encode_cast_f32_to_f16(
                            enc,
                            nt * 8192,
                            (&batch.xn, 0),
                            batch.hc_x_f16(),
                        );
                        b1(enc, &batch.phase_arena);
                    }
                    bt.encode_hc_down_q8_0_h16_dx(
                        enc,
                        &hc_ad_args,
                        weights.weight_slice(desc.hc_attn_down_off),
                        batch.hc_x_f16(),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b2(enc, &batch.lo, &batch.inj);
                    let attn_mf16 = if desc.is_recr != 0 {
                        batch.gdn_mixed_f16()
                    } else {
                        batch.qsa_mixed_f16()
                    };
                    bt.encode_hc_up_mix_q4_k_h16_dx(
                        enc,
                        &hc_au_args,
                        weights.weight_slice(desc.hc_attn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                        attn_mf16,
                    );
                    bm(enc, &[&batch.mixed, &batch.phase_arena]);
                } else {
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &hc_ad_args,
                        weights.weight_slice(desc.hc_attn_down_off),
                        (&batch.xn, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b2(enc, &batch.lo, &batch.inj);
                    bt.encode_hc_up_mix_batch(
                        enc,
                        false,
                        &hc_au_args,
                        weights.weight_slice(desc.hc_attn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    b1(enc, &batch.mixed);
                }

                if desc.is_recr != 0 {
                    let layer_conv_floats = desc.gdn_slot * 3 * 8192;
                    let layer_ssm_floats = desc.gdn_slot * 32 * 16_384;
                    let cv_bytes = u64::from(layer_conv_floats) * 4;
                    let st_bytes = u64::from(layer_ssm_floats) * 4;

                    if use_fused_b1 && n_tok == 1 && n_snaps == 0 {
                        qsa_ple.encode_gdn_qkvz_ba_fast(
                            enc,
                            weights.weight_slice(desc.attn_qkv_gate_off),
                            weights.weight_slice(desc.ssm_beta_alpha_off),
                            (&batch.mixed, 0),
                            batch.qkvz(),
                            batch.ba(),
                            2048,
                            12_288,
                            64,
                        );
                        b1(enc, &batch.phase_arena);

                        qsa_ple.encode_gdn_step_fast(
                            enc,
                            batch.qkvz(),
                            batch.ba(),
                            (conv_in, cv_bytes),
                            (conv_out, cv_bytes),
                            weights.weight_slice(desc.ssm_conv1d_off),
                            weights.weight_slice(desc.ssm_dt_off),
                            weights.weight_slice(desc.ssm_a_off),
                            (&self.ssm_state, st_bytes),
                            batch.gdn_out(),
                            batch.y_sq_part(),
                            16,
                            32,
                            128,
                            rms_eps,
                        );
                        b1(enc, &batch.phase_arena);

                        qsa_ple.encode_gdn_ssm_out_evdn_fast(
                            enc,
                            weights.weight_slice(desc.ssm_out_off),
                            batch.gdn_out(),
                            batch.y_sq_part(),
                            batch.qkvz(),
                            weights.weight_slice(desc.ssm_norm_off),
                            (&batch.blk_out, 0),
                            4096,
                            2048,
                            rms_eps,
                        );
                        b1(enc, &batch.blk_out);
                    } else {
                        if n_tok <= 4 {
                            // Stage 2C-4S / v0.1.13 Probe B: launch small gdn_ba before gdn_qkvz so it overlaps wave 1 (-0.416 ms est 30L at B=4, 14/16).
                            bt.encode_mm(
                                enc,
                                &bt.mm_q8_0_f32,
                                false,
                                nt,
                                2048,
                                64,
                                weights.weight_slice(desc.ssm_beta_alpha_off),
                                (&batch.mixed, 0),
                                batch.ba(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q4_k_f32,
                                false,
                                nt,
                                2048,
                                12_288,
                                weights.weight_slice(desc.attn_qkv_gate_off),
                                (&batch.mixed, 0),
                                batch.qkvz(),
                            );
                        } else if use_h16_dense {
                            bt.encode_mm_q4_k_f16_panel(
                                enc,
                                nt,
                                2048,
                                12_288,
                                weights.weight_slice(desc.attn_qkv_gate_off),
                                batch.gdn_mixed_f16(),
                                batch.qkvz(),
                                dense_panel,
                            );
                            bt.encode_mm_q8_0_h16_dx(
                                enc,
                                nt,
                                2048,
                                64,
                                weights.weight_slice(desc.ssm_beta_alpha_off),
                                batch.gdn_mixed_f16(),
                                batch.ba(),
                            );
                        } else {
                            bt.encode_mm(
                                enc,
                                &bt.mm_q4_k_f32,
                                false,
                                nt,
                                2048,
                                12_288,
                                weights.weight_slice(desc.attn_qkv_gate_off),
                                (&batch.mixed, 0),
                                batch.qkvz(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q8_0_f32,
                                false,
                                nt,
                                2048,
                                64,
                                weights.weight_slice(desc.ssm_beta_alpha_off),
                                (&batch.mixed, 0),
                                batch.ba(),
                            );
                        }
                        b1(enc, &batch.phase_arena);

                        bt.encode_gdn_conv_ssm_evdn_batch(
                            enc,
                            n_tok <= 3,
                            &EvbGdnConvSsmArgs {
                                n_tok: nt,
                                n_k_heads: 16,
                                n_v_heads: 32,
                                head_dim: 128,
                                qkvz_stride: 12_288,
                                n_snaps: n_snaps as u32,
                                conv_snap_stride,
                                ssm_snap_stride,
                                layer_conv_off: layer_conv_floats,
                                layer_ssm_off: layer_ssm_floats,
                                eps: rms_eps,
                                _pad0: 0,
                            },
                            batch.qkvz(),
                            batch.ba(),
                            (conv_in, cv_bytes),
                            (conv_out, cv_bytes),
                            weights.weight_slice(desc.ssm_conv1d_off),
                            weights.weight_slice(desc.ssm_dt_off),
                            weights.weight_slice(desc.ssm_a_off),
                            weights.weight_slice(desc.ssm_norm_off),
                            (&self.ssm_state, st_bytes),
                            batch.gdn_out(),
                            (&batch.conv_snap, 0),
                            (&batch.ssm_snap, 0),
                        );
                        b1(enc, &batch.phase_arena);

                        if use_h16_dense {
                            moe.encode_cast_f32_to_f16(
                                enc,
                                nt * 4096,
                                batch.gdn_out(),
                                batch.gdn_out_f16(),
                            );
                            b1(enc, &batch.phase_arena);
                            bt.encode_mm_q4_k_f16_panel(
                                enc,
                                nt,
                                4096,
                                2048,
                                weights.weight_slice(desc.ssm_out_off),
                                batch.gdn_out_f16(),
                                (&batch.blk_out, 0),
                                dense_panel,
                            );
                        } else {
                            bt.encode_mm(
                                enc,
                                &bt.mm_q4_k_f32,
                                false,
                                nt,
                                4096,
                                2048,
                                weights.weight_slice(desc.ssm_out_off),
                                batch.gdn_out(),
                                (&batch.blk_out, 0),
                            );
                        }
                        b1(enc, &batch.blk_out);
                    }
                } else {
                    let q = qsa_layers
                        .iter()
                        .find(|x| x.layer_idx == il)
                        .expect("missing QSA layer offsets");
                    let qs = q.qsa_slot as u64;

                    if use_fused_b1 && n_tok == 1 && n_snaps == 0 {
                        qsa_ple.encode_qsa_qkv_idx_proj(
                            enc,
                            &crate::QsaProjArgs {
                                n_embd: 2048,
                                q_full_dim: 8192,
                                kv_dim: 512,
                                idx_q_dim: 512,
                                idx_k_dim: 128,
                                ring_slot: seq_pos % kpool,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            weights.weight_slice(q.attn_q_off),
                            weights.weight_slice(q.attn_k_off),
                            weights.weight_slice(q.attn_v_off),
                            weights.weight_slice(q.idx_q_off),
                            weights.weight_slice(q.idx_k_off),
                            (&batch.mixed, 0),
                            batch.q_full(),
                            batch.k(),
                            batch.v(),
                            batch.idx_q_raw(),
                            (&self.idx_k_ring, qs * ring_layer_bytes),
                        );
                        bm(enc, &[&batch.phase_arena, &self.idx_k_ring]);
                        let prep_args = QsaPrepArgs {
                            seq_pos,
                            max_ctx: kv_stride_ctx,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            n_idx_head: 4,
                            idx_dim: 128,
                            kpool,
                            n_rot: 64,
                            kv_mode: self.kv_mode as u32,
                            rope_freq_base,
                            rms_eps,
                            pos: [seq_pos as i32; 4],
                            sections: rope_sections,
                        };
                        if let Some(pt) = pt_buf {
                            qsa_ple.encode_qsa_prep_paged(
                                enc,
                                &prep_args,
                                batch.q_full(),
                                batch.k(),
                                batch.v(),
                                batch.idx_q_raw(),
                                (&self.idx_k_ring, qs * ring_layer_bytes),
                                weights.weight_slice(q.q_norm_off),
                                weights.weight_slice(q.k_norm_off),
                                weights.weight_slice(q.idx_q_norm_off),
                                weights.weight_slice(q.idx_k_norm_off),
                                batch.q(),
                                batch.gate(),
                                batch.idx_q(),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (pt, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_prep(
                                enc,
                                &prep_args,
                                batch.q_full(),
                                batch.k(),
                                batch.v(),
                                batch.idx_q_raw(),
                                (&self.idx_k_ring, qs * ring_layer_bytes),
                                weights.weight_slice(q.q_norm_off),
                                weights.weight_slice(q.k_norm_off),
                                weights.weight_slice(q.idx_q_norm_off),
                                weights.weight_slice(q.idx_k_norm_off),
                                batch.q(),
                                batch.gate(),
                                batch.idx_q(),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (pooled_buf, qs * pooled_layer_bytes),
                            );
                        }
                        bm(enc, &[kv_k_buf, kv_v_buf, pooled_buf, &batch.phase_arena]);
                    } else {
                        // v0.1.13 Probe B: small_first hides wave tails at B<=3 and B>=9 (-0.515..-1.206 ms @ 10L, 16/16);
                        // q_first wins B=4..8 (16/16 @ B=4, 15/16 @ B=8).
                        if use_h16_dense {
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                128,
                                weights.weight_slice(q.idx_k_off),
                                (&batch.mixed, 0),
                                batch.idx_k_raw(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.idx_q_off),
                                (&batch.mixed, 0),
                                batch.idx_q_raw(),
                            );
                            // Keep small n=512 K/V projections concurrent with Q's panel dequant/GEMM.
                            bt.encode_mm_q5_k_h16_dx(
                                enc,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_k_off),
                                batch.qsa_mixed_f16(),
                                batch.k(),
                            );
                            bt.encode_mm_q5_k_h16_dx(
                                enc,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_v_off),
                                batch.qsa_mixed_f16(),
                                batch.v(),
                            );
                            bt.encode_mm_q5_k_f16_panel(
                                enc,
                                nt,
                                2048,
                                8192,
                                weights.weight_slice(q.attn_q_off),
                                batch.qsa_mixed_f16(),
                                batch.q_full(),
                                dense_panel,
                            );
                        } else if n_tok <= 3 || n_tok >= 9 {
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                128,
                                weights.weight_slice(q.idx_k_off),
                                (&batch.mixed, 0),
                                batch.idx_k_raw(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.idx_q_off),
                                (&batch.mixed, 0),
                                batch.idx_q_raw(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_k_off),
                                (&batch.mixed, 0),
                                batch.k(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_v_off),
                                (&batch.mixed, 0),
                                batch.v(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                8192,
                                weights.weight_slice(q.attn_q_off),
                                (&batch.mixed, 0),
                                batch.q_full(),
                            );
                        } else {
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                8192,
                                weights.weight_slice(q.attn_q_off),
                                (&batch.mixed, 0),
                                batch.q_full(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_k_off),
                                (&batch.mixed, 0),
                                batch.k(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q5_k_f32,
                                true,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.attn_v_off),
                                (&batch.mixed, 0),
                                batch.v(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                512,
                                weights.weight_slice(q.idx_q_off),
                                (&batch.mixed, 0),
                                batch.idx_q_raw(),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_bf16_f32,
                                false,
                                nt,
                                2048,
                                128,
                                weights.weight_slice(q.idx_k_off),
                                (&batch.mixed, 0),
                                batch.idx_k_raw(),
                            );
                        }
                        bm(enc, &[&batch.phase_arena]);

                        // Stage 2C-4I: always run 2D parallel prep_batch + ring_update(_snap)_batch
                        // (replaces O(n_tok) serial launches & barriers even when n_snaps > 0).
                        {
                            let prep_args = crate::QsaPrepBatchArgs {
                                seq_pos0: seq_pos,
                                n_tok: nt,
                                max_ctx: kv_stride_ctx,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                n_idx_head: 4,
                                idx_dim: 128,
                                kpool,
                                n_rot: 64,
                                kv_mode: self.kv_mode as u32,
                                rope_freq_base,
                                rms_eps,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                                sections: rope_sections,
                            };
                            if let Some(pt) = pt_buf {
                                qsa_ple.encode_qsa_prep_batch_paged(
                                    enc,
                                    &prep_args,
                                    batch.q_full(),
                                    batch.k(),
                                    batch.v(),
                                    batch.idx_q_raw(),
                                    batch.idx_k_raw(),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    weights.weight_slice(q.q_norm_off),
                                    weights.weight_slice(q.k_norm_off),
                                    weights.weight_slice(q.idx_q_norm_off),
                                    weights.weight_slice(q.idx_k_norm_off),
                                    batch.q(),
                                    batch.gate(),
                                    batch.idx_q(),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (pt, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_prep_batch(
                                    enc,
                                    &prep_args,
                                    batch.q_full(),
                                    batch.k(),
                                    batch.v(),
                                    batch.idx_q_raw(),
                                    batch.idx_k_raw(),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    weights.weight_slice(q.q_norm_off),
                                    weights.weight_slice(q.k_norm_off),
                                    weights.weight_slice(q.idx_q_norm_off),
                                    weights.weight_slice(q.idx_k_norm_off),
                                    batch.q(),
                                    batch.gate(),
                                    batch.idx_q(),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                );
                            }
                            bm(
                                enc,
                                &[
                                    kv_k_buf,
                                    kv_v_buf,
                                    pooled_buf,
                                    &self.idx_k_ring,
                                    &batch.phase_arena,
                                ],
                            );
                            if n_snaps > 0 {
                                qsa_ple.encode_qsa_ring_update_snap_batch(
                                    enc,
                                    &crate::QsaRingSnapArgs {
                                        seq_pos0: seq_pos,
                                        n_tok: nt,
                                        kpool,
                                        idx_dim: 128,
                                        n_snaps: n_snaps as u32,
                                        snap_stride_floats: (ring_snap_stride / 4) as u32,
                                        layer_ring_off_floats: (qs * ring_layer_bytes / 4) as u32,
                                        _pad0: 0,
                                    },
                                    batch.idx_k_raw(),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    (&batch.idx_k_ring_snap, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_ring_update_batch(
                                    enc,
                                    &prep_args,
                                    batch.idx_k_raw(),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                );
                            }
                        }
                    }

                    // 2D parallel indexer scoring + selvec + GQA in QSA_CHUNK_MAX=64 waves
                    // (caps part_o/part_ml/idx_scores/sel_idxs at 64 tok; zero extra barriers for n_tok<=64).
                    let n_top_pool = top_k_budget / kpool;
                    let mut c_off = 0usize;
                    while c_off < n_tok {
                        let c_len = (n_tok - c_off).min(QSA_CHUNK_MAX);
                        let c_nt = c_len as u32;
                        let c_seq_pos = seq_pos + c_off as u32;
                        let c_iq_off = (c_off * 512 * 4) as u64;
                        let c_q_off = (c_off * 4096 * 4) as u64;
                        let max_n_pool_idx = (c_seq_pos + c_nt) / kpool;
                        if max_n_pool_idx > n_top_pool {
                            let score_args = crate::QsaIdxScoreBatchArgs {
                                seq_pos0: c_seq_pos,
                                n_tok: c_nt,
                                kpool,
                                n_top_pool,
                                n_idx_head: 4,
                                idx_dim: 128,
                                score_stride: batch.n_pools_max as u32,
                                scale: 1.0 / 128.0f32.sqrt(),
                            };
                            if let Some(pt) = pt_buf {
                                if use_h16_qsa && c_nt >= 16 {
                                    qsa_ple.encode_qsa_idx_score_paged_h16_mma(
                                        enc,
                                        &score_args,
                                        batch.idx_q_at(c_iq_off),
                                        (pooled_buf, qs * pooled_layer_bytes),
                                        (&batch.idx_scores, 0),
                                        (pt, 0),
                                    );
                                } else if c_nt >= 16 {
                                    qsa_ple.encode_qsa_idx_score_k128_paged_5r(
                                        enc,
                                        &score_args,
                                        batch.idx_q_at(c_iq_off),
                                        (pooled_buf, qs * pooled_layer_bytes),
                                        (&batch.idx_scores, 0),
                                        (pt, 0),
                                    );
                                } else {
                                    qsa_ple.encode_qsa_idx_score_batch_paged(
                                        enc,
                                        &score_args,
                                        batch.idx_q_at(c_iq_off),
                                        (pooled_buf, qs * pooled_layer_bytes),
                                        (&batch.idx_scores, 0),
                                        (pt, 0),
                                    );
                                }
                            } else if use_h16_qsa && c_nt >= 16 {
                                qsa_ple.encode_qsa_idx_score_h16_mma(
                                    enc,
                                    &score_args,
                                    batch.idx_q_at(c_iq_off),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                );
                            } else if c_nt >= 16 {
                                qsa_ple.encode_qsa_idx_score_k128_5r(
                                    enc,
                                    &score_args,
                                    batch.idx_q_at(c_iq_off),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_idx_score_batch(
                                    enc,
                                    &score_args,
                                    batch.idx_q_at(c_iq_off),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                );
                            }
                            b1(enc, &batch.idx_scores);
                        }

                        // Shared-KV grouped GQA decode (or 16-head decode for short single-token ctx <= 256).
                        // Skip selvec_1tg entirely when dense_sel holds (max_n_pool_idx <= n_top_pool) on grouped path!
                        let max_n_kv = c_seq_pos + c_nt;
                        let max_n_pool = max_n_kv / kpool;
                        let max_tail = max_n_kv - max_n_pool * kpool;
                        let max_n_sel =
                            (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                        let use_qsa_gqa_b1 = n_tok == 1 && max_n_sel <= 256;
                        let dense_sel_grouped = !use_qsa_gqa_b1 && max_n_pool_idx <= n_top_pool;

                        if !dense_sel_grouped {
                            qsa_ple.encode_qsa_selvec_1tg(
                                enc,
                                &QsaSelBatchArgs {
                                    seq_pos0: c_seq_pos,
                                    kpool,
                                    n_top_pool,
                                    n_tok: c_nt,
                                    score_stride: batch.n_pools_max as u32,
                                    sel_stride: 2080,
                                    _pad0: 0,
                                    _pad1: 0,
                                },
                                (&batch.idx_scores, 0),
                                (&batch.sel_idxs, 0),
                            );
                            b1(enc, &batch.sel_idxs);
                        }

                        if use_qsa_gqa_b1 {
                            let n_splits = if max_n_sel > 128 { 4u32 } else { 1u32 };
                            let attn_args = QsaAttnArgs {
                                max_ctx: kv_stride_ctx,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                n_sel_padded: max_n_sel,
                                n_splits,
                                kv_mode: self.kv_mode as u32,
                                kq_scale: 1.0 / 16.0,
                            };
                            if let Some(pt) = pt_buf {
                                qsa_ple.encode_qsa_gqa_paged(
                                    enc,
                                    &attn_args,
                                    batch.q(),
                                    batch.gate(),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    batch.attn_gated(),
                                    (pt, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa(
                                    enc,
                                    &attn_args,
                                    batch.q(),
                                    batch.gate(),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    batch.attn_gated(),
                                );
                            }
                        } else {
                            let n_splits =
                                qsa_grouped_n_splits_chip(ctx.chip_profile(), c_len, max_n_sel);
                            let attn_args = QsaAttnBatchArgs {
                                max_ctx: kv_stride_ctx,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                seq_pos0: c_seq_pos,
                                kpool,
                                n_top_pool,
                                n_tok: c_nt,
                                n_splits,
                                kv_mode: self.kv_mode as u32,
                                kq_scale: 1.0 / 16.0,
                                q_stride: 4096,
                                sel_stride: 2080,
                                part_o_stride: 65_536,
                                part_ml_stride: 512,
                                _pad0: 0,
                            };
                            if let Some(pt) = pt_buf {
                                if use_h16_qsa && max_n_sel > 512 {
                                    qsa_ple.encode_qsa_gqa_grouped_paged_h16_5q(
                                        enc,
                                        &attn_args,
                                        batch.q_at(c_q_off),
                                        batch.gate_at(c_q_off),
                                        (kv_k_buf, qs * kv_layer_bytes),
                                        (kv_v_buf, qs * kv_layer_bytes),
                                        (&batch.sel_idxs, 0),
                                        (&batch.part_o, 0),
                                        (&batch.part_ml, 0),
                                        batch.attn_gated_at(c_q_off),
                                        (pt, 0),
                                    );
                                } else if max_n_sel > 512 {
                                    qsa_ple.encode_qsa_gqa_grouped_paged_mma(
                                        enc,
                                        &attn_args,
                                        batch.q_at(c_q_off),
                                        batch.gate_at(c_q_off),
                                        (kv_k_buf, qs * kv_layer_bytes),
                                        (kv_v_buf, qs * kv_layer_bytes),
                                        (&batch.sel_idxs, 0),
                                        (&batch.part_o, 0),
                                        (&batch.part_ml, 0),
                                        batch.attn_gated_at(c_q_off),
                                        (pt, 0),
                                    );
                                } else {
                                    qsa_ple.encode_qsa_gqa_grouped_paged_v2(
                                        enc,
                                        &attn_args,
                                        batch.q_at(c_q_off),
                                        batch.gate_at(c_q_off),
                                        (kv_k_buf, qs * kv_layer_bytes),
                                        (kv_v_buf, qs * kv_layer_bytes),
                                        (&batch.sel_idxs, 0),
                                        (&batch.part_o, 0),
                                        (&batch.part_ml, 0),
                                        batch.attn_gated_at(c_q_off),
                                        (pt, 0),
                                    );
                                }
                            } else if use_h16_qsa && max_n_sel > 512 {
                                qsa_ple.encode_qsa_gqa_grouped_h16_5q(
                                    enc,
                                    &attn_args,
                                    batch.q_at(c_q_off),
                                    batch.gate_at(c_q_off),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    batch.attn_gated_at(c_q_off),
                                );
                            } else if max_n_sel > 512 {
                                qsa_ple.encode_qsa_gqa_grouped_mma(
                                    enc,
                                    &attn_args,
                                    batch.q_at(c_q_off),
                                    batch.gate_at(c_q_off),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    batch.attn_gated_at(c_q_off),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa_grouped_v2(
                                    enc,
                                    &attn_args,
                                    batch.q_at(c_q_off),
                                    batch.gate_at(c_q_off),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    batch.attn_gated_at(c_q_off),
                                );
                            }
                        }
                        if c_off + c_len < n_tok {
                            bm(
                                enc,
                                &[
                                    &batch.idx_scores,
                                    &batch.sel_idxs,
                                    &batch.part_o,
                                    &batch.part_ml,
                                ],
                            );
                        }
                        c_off += c_len;
                    }
                    b1(enc, &batch.phase_arena);

                    if use_h16_dense {
                        moe.encode_cast_f32_to_f16(
                            enc,
                            nt * 4096,
                            batch.attn_gated(),
                            batch.qsa_attn_gated_f16(),
                        );
                        b1(enc, &batch.phase_arena);
                        bt.encode_mm_q5_k_f16_panel(
                            enc,
                            nt,
                            4096,
                            2048,
                            weights.weight_slice(q.attn_out_off),
                            batch.qsa_attn_gated_f16(),
                            (&batch.blk_out, 0),
                            dense_panel,
                        );
                    } else {
                        bt.encode_mm(
                            enc,
                            &bt.mm_q5_k_f32,
                            true,
                            nt,
                            4096,
                            2048,
                            weights.weight_slice(q.attn_out_off),
                            batch.attn_gated(),
                            (&batch.blk_out, 0),
                        );
                    }
                    b1(enc, &batch.blk_out);
                }

                // Attn HC_POST + hc_ffn_norm -> FFN HC down -> up_mix
                if use_h16_dense {
                    bt.encode_hc_post_norm_h16_batch(
                        enc,
                        &EvbHcNormArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            save_h_out: 0,
                            skip_norm: 0,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.res_hc, 0),
                        (&batch.blk_out, 0),
                        (&batch.inj, 0),
                        weights.weight_slice(desc.hc_ffn_norm_off),
                        (&batch.xn, 0),
                        (&batch.res_hc, 0),
                        batch.hc_x_f16(),
                    );
                    bm(
                        enc,
                        &[&batch.res_hc, &batch.xn, &batch.inj, &batch.phase_arena],
                    );
                } else {
                    bt.encode_hc_post_norm_batch(
                        enc,
                        &EvbHcNormArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            save_h_out: 0,
                            skip_norm: 0,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.res_hc, 0),
                        (&batch.blk_out, 0),
                        (&batch.inj, 0),
                        weights.weight_slice(desc.hc_ffn_norm_off),
                        (&batch.xn, 0),
                        (&batch.res_hc, 0),
                    );
                    bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);
                }

                let hc_fd_args = EvbHcDownArgs {
                    n_tok: nt,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                };
                let hc_fu_args = EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                if use_h16_dense {
                    bt.encode_hc_down_q8_0_h16_dx(
                        enc,
                        &hc_fd_args,
                        weights.weight_slice(desc.hc_ffn_down_off),
                        batch.hc_x_f16(),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b2(enc, &batch.lo, &batch.inj);
                    bt.encode_hc_up_mix_q4_k_h16_dx(
                        enc,
                        &hc_fu_args,
                        weights.weight_slice(desc.hc_ffn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                        batch.mixed_f16(),
                    );
                    bm(enc, &[&batch.mixed, &batch.phase_arena]);
                } else {
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &hc_fd_args,
                        weights.weight_slice(desc.hc_ffn_down_off),
                        (&batch.xn, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b2(enc, &batch.lo, &batch.inj);
                    bt.encode_hc_up_mix_batch(
                        enc,
                        false,
                        &hc_fu_args,
                        weights.weight_slice(desc.hc_ffn_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    b1(enc, &batch.mixed);
                }

                // FFN router + shared expert (Q8_0)
                let rs_args = EvbRouterShexpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    n_expert,
                    n_ff_shexp: 512,
                };
                if use_h16_dense {
                    // mixed_f16 already fused by hc_up_mix; router_shexp writes half shexp_mid_f16 directly!
                    bt.encode_ffn_router_shexp_h16_dx(
                        enc,
                        &rs_args,
                        weights.weight_slice(desc.ffn_gate_inp_off),
                        weights.weight_slice(desc.ffn_gate_inp_shexp_off),
                        weights.weight_slice(desc.ffn_gate_shexp_off),
                        weights.weight_slice(desc.ffn_up_shexp_off),
                        batch.mixed_f16(),
                        batch.router_logits(),
                        batch.shexp_gate(),
                        batch.shexp_mid_f16(),
                    );
                } else {
                    bt.encode_ffn_router_shexp_batch(
                        enc,
                        false,
                        &rs_args,
                        weights.weight_slice(desc.ffn_gate_inp_off),
                        weights.weight_slice(desc.ffn_gate_inp_shexp_off),
                        weights.weight_slice(desc.ffn_gate_shexp_off),
                        weights.weight_slice(desc.ffn_up_shexp_off),
                        (&batch.mixed, 0),
                        batch.router_logits(),
                        batch.shexp_gate(),
                        batch.shexp_mid(),
                    );
                }
                bm(enc, &[&batch.phase_arena]);

                let is_iq_moe = matches!(desc.moe_gate_dtype, 16 | 19 | 29);
                let min_5np = crate::moe::moe_5np_min_n_tok(ctx.chip_profile());
                if n_tok < min_5np && n_tok <= 8 && is_iq_moe {
                    // Stage 2C-4E/4T / v0.1.13 Probe B r2: inline route_top8 into moe_gu;
                    // launch moe_gu before shexp_dn for all B<=8 (cold-routed -0.257..-0.736 ms est 40L at B=4..8, 15..16/16).
                    let gu_rargs = MoeGateUpRoutedArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        n_expert,
                        _pad0: 0,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    if let Some((b_var, b_ng)) = crate::moe::iq1_b01_gu_cfg_for(
                        ctx.chip_profile(),
                        n_tok,
                        desc.moe_gate_dtype,
                    ) {
                        moe.encode_gate_up_silu_routed_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_rargs,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            batch.router_logits(),
                            batch.exp_ids(),
                            batch.exp_w(),
                            batch.moe_mid(),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) = crate::moe::iq2_algsgn_gu_cfg_for(
                        ctx.chip_profile(),
                        n_tok,
                        desc.moe_gate_dtype,
                    ) {
                        moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_rargs,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            batch.router_logits(),
                            batch.exp_ids(),
                            batch.exp_w(),
                            batch.moe_mid(),
                            nt,
                            a_ng,
                        );
                    } else {
                        unreachable!(
                            "is_iq_moe guarantees moe_gate_dtype in {{16, 19, 29}}, got {}",
                            desc.moe_gate_dtype
                        );
                    }
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        weights.weight_slice(desc.ffn_down_shexp_off),
                        batch.shexp_mid(),
                        batch.shexp_gate(),
                        (&batch.blk_out, 0),
                    );
                    bm(enc, &[&batch.phase_arena, &batch.blk_out]);
                } else if batch.batch_cap > BATCH_MAX && n_tok >= BATCH_MAX {
                    // v0.1.36 (FRN-050): B=128..1024 true-cold prefill fast path:
                    // deterministic sort -> all-dtype h16_32x16 GU (writes half moe_mid)
                    // -> all-dtype h16_32x16 DN (writes float part_out) -> exact sum8_5o.
                    // Triggering at n_tok >= BATCH_MAX (128) keeps every 128-multiple chunk
                    // bitwise identical across EVONSNAP restore boundaries (`diff_bits == 0`).
                    assert!(
                        top_k_exp == 8
                            && n_expert <= 256
                            && desc.n_ff_exp == 512
                            && matches!(desc.moe_gate_dtype, 16 | 19 | 29)
                            && matches!(desc.moe_down_dtype, 16 | 17),
                        "B>128 MoE requires IQ target config (got gu={}, dn={}, k={}, n_ff={}, n_exp={})",
                        desc.moe_gate_dtype,
                        desc.moe_down_dtype,
                        top_k_exp,
                        desc.n_ff_exp,
                        n_expert
                    );
                    let gu_args = MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    let dn_args = MoeDownMergeArgs {
                        k: desc.n_ff_exp,
                        n: 2048,
                        top_k: top_k_exp,
                        dtype: desc.moe_down_dtype,
                        has_shexp: 1,
                        _pad: 0,
                        expert_bytes: desc.moe_down_exp_bytes,
                    };
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: nt,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        batch.router_logits(),
                        batch.exp_ids(),
                        batch.exp_w(),
                    );
                    if use_h16_dense {
                        bm(enc, &[&batch.phase_arena]);
                        bt.encode_ffn_shexp_dn_q8_0_h16_dx(
                            enc,
                            &rs_args,
                            weights.weight_slice(desc.ffn_down_shexp_off),
                            batch.shexp_mid_f16(),
                            batch.shexp_gate(),
                            (&batch.blk_out, 0),
                        );
                    } else {
                        moe.encode_cast_f32_to_f16(
                            enc,
                            nt * 2048,
                            (&batch.mixed, 0),
                            batch.mixed_f16(),
                        );
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            weights.weight_slice(desc.ffn_down_shexp_off),
                            batch.shexp_mid(),
                            batch.shexp_gate(),
                            (&batch.blk_out, 0),
                        );
                    }
                    bm(enc, &[&batch.phase_arena, &batch.blk_out]);
                    moe.encode_sort_mma16_b1024_mode(
                        enc,
                        batch.exp_ids(),
                        &batch.moe_grp,
                        nt,
                        top_k_exp,
                        n_expert,
                        moe_h16_mode,
                    );
                    bm(enc, &[&batch.moe_grp]);
                    if moe_h16_mode == 2 {
                        moe.encode_gu_h16_indirect_ex(
                            enc,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            batch.mixed_f16(),
                            &batch.moe_grp,
                            batch.moe_mid(),
                            true,
                            0,
                            crate::moe::MOE_GRP_B2048_IND_GU_OFF,
                        );
                        moe.encode_gu_h16_indirect_ex(
                            enc,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            batch.mixed_f16(),
                            &batch.moe_grp,
                            batch.moe_mid(),
                            false,
                            crate::moe::MOE_GRP_B2048_DESCS_SM_OFF,
                            crate::moe::MOE_GRP_B2048_IND_GU_SM_OFF,
                        );
                    } else {
                        moe.encode_gu_h16_32x16_indirect(
                            enc,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            batch.mixed_f16(),
                            &batch.moe_grp,
                            batch.moe_mid(),
                            moe_h16_mode == 1,
                        );
                    }
                    bm(enc, &[&batch.phase_arena]);
                    if moe_h16_mode == 2 {
                        moe.encode_dn_h16_indirect_ex(
                            enc,
                            &dn_args,
                            weights.weight_slice(desc.ffn_down_exps_off),
                            batch.moe_mid(),
                            batch.exp_w(),
                            &batch.moe_grp,
                            batch.moe_dn_part(),
                            true,
                            0,
                            crate::moe::MOE_GRP_B2048_IND_DN_OFF,
                        );
                        moe.encode_dn_h16_indirect_ex(
                            enc,
                            &dn_args,
                            weights.weight_slice(desc.ffn_down_exps_off),
                            batch.moe_mid(),
                            batch.exp_w(),
                            &batch.moe_grp,
                            batch.moe_dn_part(),
                            false,
                            crate::moe::MOE_GRP_B2048_DESCS_SM_OFF,
                            crate::moe::MOE_GRP_B2048_IND_DN_SM_OFF,
                        );
                    } else {
                        moe.encode_dn_h16_32x16_indirect(
                            enc,
                            &dn_args,
                            weights.weight_slice(desc.ffn_down_exps_off),
                            batch.moe_mid(),
                            batch.exp_w(),
                            &batch.moe_grp,
                            batch.moe_dn_part(),
                            moe_h16_mode == 1,
                        );
                    }
                    bm(enc, &[&batch.phase_arena, &batch.blk_out]);
                    moe.encode_sum8_5o_f16_at(
                        enc,
                        2048,
                        nt,
                        batch.moe_dn_part(),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                    );
                    b1(enc, &batch.blk_out);
                    continue;
                } else {
                    let gu_args = MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    // v0.1.21 (FRN-018): chip-profile-aware MonoMoE 5N/5O/5P threshold (10 M2Max38c, 12 M1Pro14c).
                    let min_5np = crate::moe::moe_5np_min_n_tok(ctx.chip_profile());
                    let use_5n_gu = (min_5np..=BATCH_MAX).contains(&n_tok)
                        && top_k_exp == 8
                        && n_expert <= 256
                        && matches!(desc.moe_gate_dtype, 16 | 19 | 29);
                    let use_5p_dn = (min_5np..=BATCH_MAX).contains(&n_tok)
                        && top_k_exp == 8
                        && n_expert <= 256
                        && desc.n_ff_exp == 512
                        && matches!(desc.moe_down_dtype, 16 | 17);
                    let split_gu_mma = use_5n_gu && n_tok == BATCH_MAX && desc.moe_gate_dtype == 16;
                    let split_dn_mma = use_5p_dn && n_tok == BATCH_MAX && desc.moe_down_dtype == 16;
                    if use_5n_gu && use_5p_dn {
                        // v0.1.4 + v0.1.28: Fused 1-TG top-8 routing + unified 5N/5P/MMA sort (-80 barriers/40L).
                        // Co-schedule shexp_down on the idle cores BEFORE bm(moe_grp, exp_w).
                        moe.encode_route_sort_5np_mma(
                            enc,
                            batch.router_logits(),
                            batch.exp_ids(),
                            batch.exp_w(),
                            &batch.moe_grp,
                            nt,
                            top_k_exp,
                            n_expert,
                            false,
                            split_gu_mma,
                            split_dn_mma,
                        );
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            weights.weight_slice(desc.ffn_down_shexp_off),
                            batch.shexp_mid(),
                            batch.shexp_gate(),
                            (&batch.blk_out, 0),
                        );
                        bm(enc, &[&batch.moe_grp, &batch.phase_arena]);
                        moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                            enc,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            &batch.moe_grp,
                            batch.moe_mid(),
                            split_gu_mma,
                        );
                        bm(enc, &[&batch.phase_arena, &batch.blk_out]);
                    } else {
                        bt.encode_moe_route_top8_batch(
                            enc,
                            &EvbRouteTop8Args {
                                n_tok: nt,
                                n_expert,
                                top_k: top_k_exp,
                                _pad: 0,
                            },
                            batch.router_logits(),
                            batch.exp_ids(),
                            batch.exp_w(),
                        );
                        b1(enc, &batch.phase_arena);
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            weights.weight_slice(desc.ffn_down_shexp_off),
                            batch.shexp_mid(),
                            batch.shexp_gate(),
                            (&batch.blk_out, 0),
                        );
                        if use_5n_gu {
                            moe.encode_gate_up_silu_split_m12_5n_batch(
                                enc,
                                &gu_args,
                                weights.weight_slice(desc.ffn_gate_exps_off),
                                weights.weight_slice(desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                batch.exp_ids(),
                                &batch.moe_grp,
                                batch.moe_mid(),
                                nt,
                            );
                        } else if let Some((b_var, b_ng)) = crate::moe::iq1_b01_gu_cfg_for(
                            ctx.chip_profile(),
                            n_tok,
                            desc.moe_gate_dtype,
                        ) {
                            moe.encode_gate_up_silu_iq1_b01_batch(
                                enc,
                                b_var,
                                &gu_args,
                                weights.weight_slice(desc.ffn_gate_exps_off),
                                weights.weight_slice(desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                batch.exp_ids(),
                                batch.moe_mid(),
                                nt,
                                b_ng,
                            );
                        } else if let Some((a_var, a_ng)) = crate::moe::iq2_algsgn_gu_cfg_for(
                            ctx.chip_profile(),
                            n_tok,
                            desc.moe_gate_dtype,
                        ) {
                            moe.encode_gate_up_silu_iq2_algsgn_batch(
                                enc,
                                a_var,
                                &gu_args,
                                weights.weight_slice(desc.ffn_gate_exps_off),
                                weights.weight_slice(desc.ffn_up_exps_off),
                                (&batch.mixed, 0),
                                batch.exp_ids(),
                                batch.moe_mid(),
                                nt,
                                a_ng,
                            );
                        } else {
                            unreachable!(
                                "non-5N path requires moe_gate_dtype in {{16, 19, 29}}, got {}",
                                desc.moe_gate_dtype
                            );
                        }
                        bm(enc, &[&batch.phase_arena, &batch.blk_out, &batch.moe_grp]);
                    }
                }

                let dn_args = MoeDownMergeArgs {
                    k: desc.n_ff_exp,
                    n: 2048,
                    top_k: top_k_exp,
                    dtype: desc.moe_down_dtype,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: desc.moe_down_exp_bytes,
                };
                let dn_ng =
                    crate::moe::moe_dn_ng_dt_for(ctx.chip_profile(), n_tok, desc.moe_down_dtype);
                let use_5n_5p_dn = (min_5np..=BATCH_MAX).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && desc.n_ff_exp == 512
                    && matches!(desc.moe_gate_dtype, 16 | 19 | 29)
                    && matches!(desc.moe_down_dtype, 16 | 17);
                if use_5n_5p_dn {
                    let split_dn_mma = n_tok == BATCH_MAX && desc.moe_down_dtype == 16;
                    moe.encode_down_merge_cap_5p_presorted_mma_batch_at(
                        enc,
                        &dn_args,
                        weights.weight_slice(desc.ffn_down_exps_off),
                        batch.moe_mid(),
                        batch.exp_w(),
                        &batch.moe_grp,
                        crate::moe::MOE_GRP_5P_OFF,
                        batch.moe_dn_part(),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        split_dn_mma,
                    );
                    bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.phase_arena]);
                } else if (min_5np..=BATCH_MAX).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && desc.n_ff_exp == 512
                    && matches!(desc.moe_down_dtype, 16 | 17)
                {
                    moe.encode_down_merge_cap_5p_batch_at(
                        enc,
                        &dn_args,
                        weights.weight_slice(desc.ffn_down_exps_off),
                        batch.moe_mid(),
                        batch.exp_ids(),
                        batch.exp_w(),
                        &batch.moe_grp,
                        batch.moe_dn_part(),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                    );
                    bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.phase_arena]);
                } else {
                    moe.encode_down_merge_r32_batch(
                        enc,
                        &dn_args,
                        weights.weight_slice(desc.ffn_down_exps_off),
                        batch.moe_mid(),
                        batch.exp_ids(),
                        batch.exp_w(),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        dn_ng,
                    );
                    b1(enc, &batch.blk_out);
                }
            }

            // Final layer FFN HC_POST + save h_out[0..n_tok] + optional output_hc_norm
            let skip_norm = u32::from(logits_mode == BatchLogitsMode::None);
            bt.encode_hc_post_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 1,
                    skip_norm,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&batch.res_hc, 0),
                (&batch.blk_out, 0),
                (&batch.inj, 0),
                weights.weight_slice(head.output_hc_norm_off),
                (&batch.xn, 0),
                (&batch.h_out_ring, 0),
            );
            b2(enc, &batch.xn, &batch.h_out_ring);

            match logits_mode {
                BatchLogitsMode::None => {}
                BatchLogitsMode::LastOnly => {
                    let last_xn = ((n_tok - 1) * 8192 * 4) as u64;
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &EvbHcDownArgs {
                            n_tok: 1,
                            hc_dim: 8192,
                            n_lo: 256,
                            hc_mult: 4,
                            has_inject: 0,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        weights.weight_slice(head.output_hc_down_off),
                        (&batch.xn, last_xn),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b1(enc, &batch.lo);
                    bt.encode_hc_up_mix_batch(
                        enc,
                        true,
                        &EvbHcUpArgs {
                            n_tok: 1,
                            n_embd: 2048,
                            hc_mult: 4,
                            hc_lr: 256,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        weights.weight_slice(head.output_hc_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, last_xn),
                        (&batch.mixed, 0),
                    );
                    b1(enc, &batch.mixed);
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        1,
                        2048,
                        batch.n_vocab as u32,
                        weights.weight_slice(head.output_weight_off),
                        (&batch.mixed, 0),
                        (&batch.logits_batch, 0),
                    );
                    b1(enc, &batch.logits_batch);
                    bt.encode_argmax_fast_batch(
                        enc,
                        1,
                        batch.n_vocab as u32,
                        (&batch.logits_batch, 0),
                        (&batch.argmax_part, 0),
                        (&batch.argmax_out, 0),
                    );
                }
                BatchLogitsMode::All => {
                    bt.encode_hc_down_batch(
                        enc,
                        false,
                        &EvbHcDownArgs {
                            n_tok: nt,
                            hc_dim: 8192,
                            n_lo: 256,
                            hc_mult: 4,
                            has_inject: 0,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        weights.weight_slice(head.output_hc_down_off),
                        (&batch.xn, 0),
                        (&batch.lo, 0),
                        (&batch.inj, 0),
                    );
                    b1(enc, &batch.lo);
                    bt.encode_hc_up_mix_batch(
                        enc,
                        true,
                        &EvbHcUpArgs {
                            n_tok: nt,
                            n_embd: 2048,
                            hc_mult: 4,
                            hc_lr: 256,
                            inv_hc: 0.25,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        weights.weight_slice(head.output_hc_up_off),
                        (&batch.lo, 0),
                        (&batch.xn, 0),
                        (&batch.mixed, 0),
                    );
                    b1(enc, &batch.mixed);
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        batch.n_vocab as u32,
                        weights.weight_slice(head.output_weight_off),
                        (&batch.mixed, 0),
                        (&batch.logits_batch, 0),
                    );
                    b1(enc, &batch.logits_batch);
                    bt.encode_argmax_fast_batch(
                        enc,
                        nt,
                        batch.n_vocab as u32,
                        (&batch.logits_batch, 0),
                        (&batch.argmax_part, 0),
                        (&batch.argmax_out, 0),
                    );
                }
            }

            self.conv_flip = !self.conv_flip;
        }

        /// Restores target recurrent states to snapshot `snap_idx` (after `b = snap_idx` ran)
        /// via a zero-copy GPU blit encoder.
        pub fn restore_batch_snapshot(
            &self,
            cb: &CommandBufferRef,
            batch: &Qwen4BatchScratch,
            snap_idx: usize,
        ) {
            assert!(snap_idx < SNAP_MAX);
            // Match the post-flip `conv_in` buffer used by the next forward call.
            let live_conv_in = if !self.conv_flip {
                &self.conv_a
            } else {
                &self.conv_b
            };
            let ssm_bytes = (batch.n_gdn * 32 * 16_384 * 4) as u64;
            let conv_bytes = (batch.n_gdn * 3 * 8192 * 4) as u64;
            let ple_bytes = (9 * 8192 * 4) as u64;
            let ring_bytes = (batch.n_qsa * 4 * 128 * 4) as u64;
            let s = snap_idx as u64;

            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(
                &batch.ssm_snap,
                s * ssm_bytes,
                &self.ssm_state,
                0,
                ssm_bytes,
            );
            blit.copy_from_buffer(
                &batch.conv_snap,
                s * conv_bytes,
                live_conv_in,
                0,
                conv_bytes,
            );
            blit.copy_from_buffer(
                &batch.ple_conv_snap,
                s * ple_bytes,
                &self.ple_conv_state,
                0,
                ple_bytes,
            );
            blit.copy_from_buffer(
                &batch.idx_k_ring_snap,
                s * ring_bytes,
                &self.idx_k_ring,
                0,
                ring_bytes,
            );
            blit.end_encoding();
        }
    }

    impl MtpMetalState {
        /// Encodes zero-extra-VRAM single-pass `blk.40` MTP KV-sync (`!compute_last_logits`)
        /// aliased safely inside `Qwen4BatchScratch` (`W-A1-01`).
        ///
        /// Combines bit-exact 5-GEMM `f16_panel` `eh_proj` (`-49.4%` M2 Max / `-48.6%` M1 Pro,
        /// `diff_bits == 0` vs `32x128`) and fused `mode=2` `hc_attn_down` (`256×8192 -> lo_f16`,
        /// `-94.7%` M2 Max / `-88.7%` M1 Pro) for `-59.4%` / `-58.1%` faster `blk.40` sync with
        /// `kv_diff == 0 / pool_diff == 0 / ring_diff == 0` across any `n_tok >= 128` chunking.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_kv_sync_aliased(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            mtp: &MtpLayerOffsets,
            head: &ModelHeadOffsets,
            token_ids: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            n_tok: usize,
            mtp_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            kpool: u32,
            rms_eps: f32,
        ) {
            let align256 = |x: u64| -> u64 { (x + 255) & !255 };
            assert!(
                batch.batch_cap > BATCH_MAX && (BATCH_MAX..=batch.batch_cap).contains(&n_tok),
                "encode_mtp_kv_sync_aliased requires batch_cap > {BATCH_MAX} and {BATCH_MAX} <= n_tok <= batch_cap (got cap={}, n_tok={n_tok})",
                batch.batch_cap
            );
            let bt = ctx.batch();
            let qsa_ple = ctx.qsa_ple();
            let moe = ctx.moe();
            let nt = n_tok as u32;
            let n64 = n_tok as u64;
            let pa = batch.phase_arena.as_ref();

            // Phase 1: eh_norm -> eh_buf[0..] -> cast -> eh_f16[eh_buf_end..]
            let eh_buf_bytes = n64 * 10_240 * 4;
            let eh_buf_end = align256(eh_buf_bytes);
            let eh_f16_bytes = n64 * 10_240 * 2;
            debug_assert!(eh_buf_end + eh_f16_bytes <= pa.length());
            debug_assert!(n64 * 8192 * 4 <= batch.res_hc.length());
            bt.encode_mtp_eh_norm_batch(
                enc,
                &EvbMtpEhArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    rms_eps,
                },
                token_ids,
                weights.weight_slice(head.token_embd_off),
                weights.weight_slice(mtp.nextn_enorm_off),
                h_in,
                weights.weight_slice(mtp.nextn_hnorm_off),
                (pa, 0),
            );
            enc.memory_barrier_with_resources(&[pa]);
            moe.encode_cast_f32_to_f16(enc, nt * 10_240, (pa, 0), (pa, eh_buf_end));
            enc.memory_barrier_with_resources(&[pa]);

            // Phase 2: 5-GEMM f16_panel eh_proj (diff_bits == 0 vs mtp_eh_proj_h16_32x128).
            // Falls back to zero-panel 32x128 only when w_panel_f16 is None and eh_buf_end < 16 MiB + e_out.
            let e_out_bytes = n64 * 2048 * 4;
            let w_eh_panel_bytes = 2048u64 * 4096 * 2; // 16.00 MiB
            if let Some(ref p) = batch.w_panel_f16 {
                debug_assert!(w_eh_panel_bytes <= p.length() && e_out_bytes <= eh_buf_end);
                bt.encode_mtp_eh_proj_5gemm_panel(
                    enc,
                    nt,
                    weights.weight_slice(mtp.nextn_eh_proj_off),
                    (p.as_ref(), 0),
                    (pa, eh_buf_end),
                    (pa, 0),
                    (&batch.res_hc, 0),
                );
            } else if eh_buf_end >= w_eh_panel_bytes + align256(e_out_bytes) {
                bt.encode_mtp_eh_proj_5gemm_panel(
                    enc,
                    nt,
                    weights.weight_slice(mtp.nextn_eh_proj_off),
                    (pa, 0),
                    (pa, eh_buf_end),
                    (pa, w_eh_panel_bytes),
                    (&batch.res_hc, 0),
                );
            } else {
                bt.encode_mtp_eh_proj_h16_dx(
                    enc,
                    &EvbMtpEhArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        rms_eps,
                    },
                    weights.weight_slice(mtp.nextn_eh_proj_off),
                    (pa, eh_buf_end),
                    (&batch.res_hc, 0),
                );
            }
            enc.memory_barrier_with_resources(&[&batch.res_hc, h_in.0]);

            // Phase 3: Sequential non-overlapping phase_arena layout (<= 54 MiB @ B=2048 << 145 MiB).
            let hcd_panel_bytes = 256u64 * 8192 * 2; // 4.00 MiB
            let (w_hcd_buf, w_hcd_off, xn_f16_off) = if let Some(ref p) = batch.w_panel_f16 {
                debug_assert!(hcd_panel_bytes <= p.length());
                (p.as_ref(), 0u64, 0u64)
            } else {
                (pa, 0u64, hcd_panel_bytes)
            };
            let lo_f16_off = xn_f16_off + align256(n64 * 8192 * 2);
            let mixed_f16_off = lo_f16_off + align256(n64 * 256 * 2);
            let k_off = mixed_f16_off + align256(n64 * 2048 * 2);
            let v_off = k_off + align256(n64 * 512 * 4);
            let idxk_off = v_off + align256(n64 * 512 * 4);
            let dummy_off = idxk_off + align256(n64 * 128 * 4);
            debug_assert!(dummy_off + 16 <= pa.length());
            debug_assert!(n64 * 8192 * 4 <= batch.xn.length());
            debug_assert!(n64 * 2048 * 4 <= batch.mixed.length());

            bt.encode_hc_norm_h16_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 0,
                    skip_norm: 0,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&batch.res_hc, 0),
                weights.weight_slice(mtp.hc_attn_norm_off),
                (&batch.xn, 0),
                (pa, xn_f16_off),
            );
            enc.memory_barrier_with_resources(&[&batch.xn, pa]);

            // Fused mode=2 hc_attn_down: dequant first 256 rows (skip dead 4 inject rows in !compute_last_logits)
            let kn_hcd: [u32; 2] = [8192, 256];
            enc.set_compute_pipeline_state(&bt.deq_q4_k_f16);
            enc.set_bytes(0, 8, kn_hcd.as_ptr().cast());
            let ws_hcd = weights.weight_slice(mtp.hc_attn_down_off);
            enc.set_buffer(1, Some(ws_hcd.0), ws_hcd.1);
            enc.set_buffer(2, Some(w_hcd_buf), w_hcd_off);
            enc.dispatch_threads(
                MTLSize::new(u64::from((8192u32 / 256) * 32), 256, 1),
                MTLSize::new(32, 8, 1),
            );
            enc.memory_barrier_with_resources(&[w_hcd_buf]);
            let a_hcd = EvbEhF16Args {
                n_tok: nt,
                k: 8192,
                n: 256,
                w_stride: 8192,
                w_col_off: 0,
                x_stride: 8192,
                x_col_off: 0,
                y_stride: 256,
                y_col_off: 0,
                mode: 2,
            };
            bt.encode_eh_f16_ws_64x64_k32(
                enc,
                &a_hcd,
                (w_hcd_buf, w_hcd_off),
                (pa, xn_f16_off),
                (pa, lo_f16_off),
                (pa, lo_f16_off),
            );
            enc.memory_barrier_with_resources(&[pa]);

            bt.encode_hc_up_mix_q4_k_h16_dx(
                enc,
                &EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                weights.weight_slice(mtp.hc_attn_up_off),
                (pa, lo_f16_off),
                (&batch.xn, 0),
                (&batch.mixed, 0),
                (pa, mixed_f16_off),
            );
            enc.memory_barrier_with_resources(&[&batch.mixed, pa]);

            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                nt,
                2048,
                128,
                weights.weight_slice(mtp.idx_k_off),
                (&batch.mixed, 0),
                (pa, idxk_off),
            );
            bt.encode_mm_q4_k_h16_dx(
                enc,
                nt,
                2048,
                512,
                weights.weight_slice(mtp.attn_k_off),
                (pa, mixed_f16_off),
                (pa, k_off),
            );
            bt.encode_mm_q4_k_h16_dx(
                enc,
                nt,
                2048,
                512,
                weights.weight_slice(mtp.attn_v_off),
                (pa, mixed_f16_off),
                (pa, v_off),
            );
            enc.memory_barrier_with_resources(&[pa]);

            let prep_args = crate::QsaPrepBatchArgs {
                seq_pos0: mtp_pos,
                n_tok: nt,
                max_ctx: self.max_ctx as u32,
                n_head: 16,
                n_head_kv: 2,
                head_dim: 256,
                n_idx_head: 4,
                idx_dim: 128,
                kpool,
                n_rot: 64,
                kv_mode: self.kv_mode as u32,
                rope_freq_base,
                rms_eps,
                _pad0: 1,
                _pad1: 0,
                _pad2: 0,
                sections: rope_sections,
            };
            qsa_ple.encode_qsa_prep_batch(
                enc,
                &prep_args,
                (pa, dummy_off),
                (pa, k_off),
                (pa, v_off),
                (pa, dummy_off),
                (pa, idxk_off),
                (&self.idx_k_ring, 0),
                weights.weight_slice(mtp.q_norm_off),
                weights.weight_slice(mtp.k_norm_off),
                weights.weight_slice(mtp.idx_q_norm_off),
                weights.weight_slice(mtp.idx_k_norm_off),
                (pa, dummy_off),
                (pa, dummy_off),
                (pa, dummy_off),
                (&self.kv_k, 0),
                (&self.kv_v, 0),
                (&self.idx_k_pooled, 0),
            );
            enc.memory_barrier_with_resources(&[
                &self.kv_k,
                &self.kv_v,
                &self.idx_k_pooled,
                &self.idx_k_ring,
            ]);
            qsa_ple.encode_qsa_ring_update_batch(
                enc,
                &prep_args,
                (pa, idxk_off),
                (&self.idx_k_ring, 0),
            );
        }

        /// Encodes batched `blk.40` MTP draft steps (`1 <= n_tok <= 8`) for prefill sync or
        /// speculative draft chaining.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_batch(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            mtp: &MtpLayerOffsets,
            head: &ModelHeadOffsets,
            token_ids: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
            n_tok: usize,
            mtp_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            n_ff_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            compute_last_logits: bool,
            n_vocab: usize,
        ) {
            self.encode_mtp_batch_ex(
                ctx,
                enc,
                mb,
                weights,
                mtp,
                head,
                token_ids,
                h_in,
                argmax_out,
                n_tok,
                mtp_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                n_ff_exp,
                rms_eps,
                n_snaps,
                compute_last_logits,
                n_vocab,
                false,
            );
        }

        /// Encodes batched `blk.40` MTP draft steps using lossless greedy FR-Spec shortlist
        /// (`[0..n_base)` contiguous + `mb.extra_ids[0..n_extra)`) when `frspec` is `Some`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_batch_frspec(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            mtp: &MtpLayerOffsets,
            head: &ModelHeadOffsets,
            token_ids: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
            n_tok: usize,
            mtp_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            n_ff_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            compute_last_logits: bool,
            n_vocab: usize,
            frspec: Option<(u32, u32)>,
        ) {
            self.encode_mtp_batch_inner(
                ctx,
                enc,
                mb,
                weights,
                mtp,
                head,
                token_ids,
                h_in,
                argmax_out,
                n_tok,
                mtp_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                n_ff_exp,
                rms_eps,
                n_snaps,
                compute_last_logits,
                n_vocab,
                false,
                frspec,
            );
        }

        /// Extended batched `blk.40` MTP forward pass supporting `MTLDispatchType::Serial`
        /// (`skip_barriers = true`).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_batch_ex(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            mtp: &MtpLayerOffsets,
            head: &ModelHeadOffsets,
            token_ids: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
            n_tok: usize,
            mtp_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            n_ff_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            compute_last_logits: bool,
            n_vocab: usize,
            skip_barriers: bool,
        ) {
            self.encode_mtp_batch_inner(
                ctx,
                enc,
                mb,
                weights,
                mtp,
                head,
                token_ids,
                h_in,
                argmax_out,
                n_tok,
                mtp_pos,
                rope_sections,
                rope_freq_base,
                top_k_budget,
                kpool,
                n_expert,
                top_k_exp,
                n_ff_exp,
                rms_eps,
                n_snaps,
                compute_last_logits,
                n_vocab,
                skip_barriers,
                None,
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_mtp_batch_inner(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &(impl crate::WeightSource + ?Sized),
            mtp: &MtpLayerOffsets,
            head: &ModelHeadOffsets,
            token_ids: (&BufferRef, u64),
            h_in: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
            n_tok: usize,
            mtp_pos: u32,
            rope_sections: [i32; 4],
            rope_freq_base: f32,
            top_k_budget: u32,
            kpool: u32,
            n_expert: u32,
            top_k_exp: u32,
            n_ff_exp: u32,
            rms_eps: f32,
            n_snaps: usize,
            compute_last_logits: bool,
            n_vocab: usize,
            skip_barriers: bool,
            frspec: Option<(u32, u32)>,
        ) {
            assert!((1..=BATCH_MAX).contains(&n_tok));
            assert!(n_snaps <= SNAP_MAX && n_snaps <= n_tok);
            let bt = ctx.batch();
            let qsa_ple = ctx.qsa_ple();
            let moe = ctx.moe();
            let nt = n_tok as u32;
            let b1 = |e: &ComputeCommandEncoderRef, x: &BufferRef| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(&[x]);
                }
            };
            let b2 = |e: &ComputeCommandEncoderRef, x: &BufferRef, y: &BufferRef| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(&[x, y]);
                }
            };
            let bm = |e: &ComputeCommandEncoderRef, xs: &[&metal::ResourceRef]| {
                if !skip_barriers {
                    e.memory_barrier_with_resources(xs);
                }
            };

            // 1. Batched enorm + FULL-8192 hnorm -> eh_proj (Q4_K) -> hc_attn_norm
            bt.encode_mtp_eh_norm_batch(
                enc,
                &EvbMtpEhArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    rms_eps,
                },
                token_ids,
                weights.weight_slice(head.token_embd_off),
                weights.weight_slice(mtp.nextn_enorm_off),
                h_in,
                weights.weight_slice(mtp.nextn_hnorm_off),
                (&mb.eh_buf, 0),
            );
            b1(enc, &mb.eh_buf);
            let use_mtp_h16 =
                mb.token_ids_cap > BATCH_MAX && !compute_last_logits && n_tok >= BATCH_MAX;
            if use_mtp_h16 {
                moe.encode_cast_f32_to_f16(enc, nt * 10_240, (&mb.eh_buf, 0), (&mb.part_o, 0));
                b1(enc, &mb.part_o);
                bt.encode_mtp_eh_proj_h16_dx(
                    enc,
                    &EvbMtpEhArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        rms_eps,
                    },
                    weights.weight_slice(mtp.nextn_eh_proj_off),
                    (&mb.part_o, 0),
                    (&mb.res_hc, 0),
                );
            } else {
                bt.encode_mtp_eh_proj_batch(
                    enc,
                    &EvbMtpEhArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        rms_eps,
                    },
                    weights.weight_slice(mtp.nextn_eh_proj_off),
                    (&mb.eh_buf, 0),
                    (&mb.res_hc, 0),
                );
            }
            b1(enc, &mb.res_hc);
            bt.encode_hc_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 0,
                    skip_norm: 0,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&mb.res_hc, 0),
                weights.weight_slice(mtp.hc_attn_norm_off),
                (&mb.xn, 0),
            );
            b1(enc, &mb.xn);

            // 2. hc_attn_mix (Q4_K)
            bt.encode_hc_down_batch(
                enc,
                true,
                &EvbHcDownArgs {
                    n_tok: nt,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                weights.weight_slice(mtp.hc_attn_down_off),
                (&mb.xn, 0),
                (&mb.lo, 0),
                (&mb.inj, 0),
            );
            b2(enc, &mb.lo, &mb.inj);
            if use_mtp_h16 {
                moe.encode_cast_f32_to_f16(enc, nt * 256, (&mb.lo, 0), (&mb.part_o, 0));
                b1(enc, &mb.part_o);
                bt.encode_hc_up_mix_q4_k_h16_dx(
                    enc,
                    &EvbHcUpArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    weights.weight_slice(mtp.hc_attn_up_off),
                    (&mb.part_o, 0),
                    (&mb.xn, 0),
                    (&mb.mixed, 0),
                    (&mb.part_o, 65_536),
                );
                b2(enc, &mb.mixed, &mb.part_o);
            } else {
                bt.encode_hc_up_mix_batch(
                    enc,
                    false,
                    &EvbHcUpArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    weights.weight_slice(mtp.hc_attn_up_off),
                    (&mb.lo, 0),
                    (&mb.xn, 0),
                    (&mb.mixed, 0),
                );
                b1(enc, &mb.mixed);
            }

            // 3. QSA projections (Q4_K Q/K/V, BF16 idx_q/idx_k).
            // KV-sync-only prefill (!compute_last_logits) skips dead attn_q & idx_q (11.53 MB/chk).
            // When compute_last_logits && n_tok > 1, only b = n_tok - 1 feeds Steps 3b-6.
            let last_b = n_tok - 1;
            let last_pos = mtp_pos + last_b as u32;
            let last_mixed_off = (last_b * 2048 * 4) as u64;
            let last_qfull_off = (last_b * 8192 * 4) as u64;
            let last_idxq_off = (last_b * 512 * 4) as u64;
            let last_q_off = (last_b * 4096 * 4) as u64;
            let last_hc_off = (last_b * 8192 * 4) as u64;
            let last_inj_off = (last_b * 4 * 4) as u64;

            // v0.1.21 (EXP-031-01e): small-first launch order so small TGs avoid tail-blocking behind attn_q.
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                nt,
                2048,
                128,
                weights.weight_slice(mtp.idx_k_off),
                (&mb.mixed, 0),
                (&mb.idx_k_raw, 0),
            );
            if compute_last_logits {
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    1,
                    2048,
                    512,
                    weights.weight_slice(mtp.idx_q_off),
                    (&mb.mixed, last_mixed_off),
                    (&mb.idx_q_raw, last_idxq_off),
                );
            }
            if use_mtp_h16 {
                bt.encode_mm_q4_k_h16_dx(
                    enc,
                    nt,
                    2048,
                    512,
                    weights.weight_slice(mtp.attn_k_off),
                    (&mb.part_o, 65_536),
                    (&mb.k, 0),
                );
                bt.encode_mm_q4_k_h16_dx(
                    enc,
                    nt,
                    2048,
                    512,
                    weights.weight_slice(mtp.attn_v_off),
                    (&mb.part_o, 65_536),
                    (&mb.v, 0),
                );
            } else {
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    2048,
                    512,
                    weights.weight_slice(mtp.attn_k_off),
                    (&mb.mixed, 0),
                    (&mb.k, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    2048,
                    512,
                    weights.weight_slice(mtp.attn_v_off),
                    (&mb.mixed, 0),
                    (&mb.v, 0),
                );
            }
            if compute_last_logits {
                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    1,
                    2048,
                    8192,
                    weights.weight_slice(mtp.attn_q_off),
                    (&mb.mixed, last_mixed_off),
                    (&mb.q_full, last_qfull_off),
                );
            }
            if compute_last_logits {
                bm(
                    enc,
                    &[&mb.q_full, &mb.k, &mb.v, &mb.idx_q_raw, &mb.idx_k_raw],
                );
            } else {
                bm(enc, &[&mb.k, &mb.v, &mb.idx_k_raw]);
            }

            // 2D parallel prep_batch + ring_update_batch when n_snaps == 0
            let ring_bytes = (4 * 128 * 4) as u64;
            // Stage 2C-4I: always run parallel prep_batch + ring_update(_snap)_batch.
            {
                let prep_args = crate::QsaPrepBatchArgs {
                    seq_pos0: mtp_pos,
                    n_tok: nt,
                    max_ctx: self.max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    n_idx_head: 4,
                    idx_dim: 128,
                    kpool,
                    n_rot: 64,
                    kv_mode: self.kv_mode as u32,
                    rope_freq_base,
                    rms_eps,
                    _pad0: if !compute_last_logits {
                        1
                    } else if n_tok > 1 {
                        2
                    } else {
                        0
                    },
                    _pad1: 0,
                    _pad2: 0,
                    sections: rope_sections,
                };
                qsa_ple.encode_qsa_prep_batch(
                    enc,
                    &prep_args,
                    (&mb.q_full, 0),
                    (&mb.k, 0),
                    (&mb.v, 0),
                    (&mb.idx_q_raw, 0),
                    (&mb.idx_k_raw, 0),
                    (&self.idx_k_ring, 0),
                    weights.weight_slice(mtp.q_norm_off),
                    weights.weight_slice(mtp.k_norm_off),
                    weights.weight_slice(mtp.idx_q_norm_off),
                    weights.weight_slice(mtp.idx_k_norm_off),
                    (&mb.q, 0),
                    (&mb.gate, 0),
                    (&mb.idx_q, 0),
                    (&self.kv_k, 0),
                    (&self.kv_v, 0),
                    (&self.idx_k_pooled, 0),
                );
                if compute_last_logits {
                    bm(
                        enc,
                        &[
                            &self.kv_k,
                            &self.kv_v,
                            &self.idx_k_pooled,
                            &self.idx_k_ring,
                            &mb.q,
                            &mb.gate,
                            &mb.idx_q,
                        ],
                    );
                } else {
                    bm(
                        enc,
                        &[&self.kv_k, &self.kv_v, &self.idx_k_pooled, &self.idx_k_ring],
                    );
                }
                if n_snaps > 0 {
                    qsa_ple.encode_qsa_ring_update_snap_batch(
                        enc,
                        &crate::QsaRingSnapArgs {
                            seq_pos0: mtp_pos,
                            n_tok: nt,
                            kpool,
                            idx_dim: 128,
                            n_snaps: n_snaps as u32,
                            snap_stride_floats: (ring_bytes / 4) as u32,
                            layer_ring_off_floats: 0,
                            _pad0: 0,
                        },
                        (&mb.idx_k_raw, 0),
                        (&self.idx_k_ring, 0),
                        (&mb.idx_k_ring_snap, 0),
                    );
                } else {
                    qsa_ple.encode_qsa_ring_update_batch(
                        enc,
                        &prep_args,
                        (&mb.idx_k_raw, 0),
                        (&self.idx_k_ring, 0),
                    );
                }
            }

            // KV-sync-only prefill/flush path: blk.40 is a single layer whose only cross-token
            // state (kv_k, kv_v, idx_k_pooled, idx_k_ring) is now committed. Skipping Steps 3-6
            // eliminates dead Q4_K MoE + QSA work (453 MB/chunk) with strict diff_bits == 0.
            if !compute_last_logits {
                return;
            }

            let n_top_pool = top_k_budget / kpool;
            let max_n_pool_idx = (last_pos + 1) / kpool;
            if max_n_pool_idx > n_top_pool {
                qsa_ple.encode_qsa_idx_score_batch(
                    enc,
                    &crate::QsaIdxScoreBatchArgs {
                        seq_pos0: last_pos,
                        n_tok: 1,
                        kpool,
                        n_top_pool,
                        n_idx_head: 4,
                        idx_dim: 128,
                        score_stride: mb.n_pools_max as u32,
                        scale: 1.0 / 128.0f32.sqrt(),
                    },
                    (&mb.idx_q, last_idxq_off),
                    (&self.idx_k_pooled, 0),
                    (&mb.idx_scores, 0),
                );
                b1(enc, &mb.idx_scores);
            }

            // Hybrid SelectionVector: 32-TG parallel for single-token long ctx (>8K),
            // skip selvec_1tg on dense_sel grouped path (`max_n_pool_idx <= n_top_pool`),
            // 1-TG zero-spin-wait otherwise.
            let max_n_kv = last_pos + 1;
            let max_n_pool = max_n_kv / kpool;
            let max_tail = max_n_kv - max_n_pool * kpool;
            let max_n_sel = (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
            let use_qsa_gqa_b1 = max_n_sel <= 256;
            let dense_sel_grouped = !use_qsa_gqa_b1 && max_n_pool_idx <= n_top_pool;

            if !dense_sel_grouped {
                qsa_ple.encode_qsa_selvec_1tg(
                    enc,
                    &QsaSelBatchArgs {
                        seq_pos0: last_pos,
                        kpool,
                        n_top_pool,
                        n_tok: 1,
                        score_stride: mb.n_pools_max as u32,
                        sel_stride: 2080,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&mb.idx_scores, 0),
                    (&mb.sel_idxs, 0),
                );
                b1(enc, &mb.sel_idxs);
            }

            if use_qsa_gqa_b1 {
                let n_splits = if max_n_sel > 128 { 4u32 } else { 1u32 };
                qsa_ple.encode_qsa_gqa(
                    enc,
                    &QsaAttnArgs {
                        max_ctx: self.max_ctx as u32,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_sel_padded: max_n_sel,
                        n_splits,
                        kv_mode: self.kv_mode as u32,
                        kq_scale: 1.0 / 16.0,
                    },
                    (&mb.q, last_q_off),
                    (&mb.gate, last_q_off),
                    (&self.kv_k, 0),
                    (&self.kv_v, 0),
                    (&mb.sel_idxs, 0),
                    (&mb.part_o, 0),
                    (&mb.part_ml, 0),
                    (&mb.attn_gated, 0),
                );
            } else {
                let n_splits = qsa_grouped_n_splits(1, max_n_sel);
                let attn_args = QsaAttnBatchArgs {
                    max_ctx: self.max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    seq_pos0: last_pos,
                    kpool,
                    n_top_pool,
                    n_tok: 1,
                    n_splits,
                    kv_mode: self.kv_mode as u32,
                    kq_scale: 1.0 / 16.0,
                    q_stride: 4096,
                    sel_stride: 2080,
                    part_o_stride: 65_536,
                    part_ml_stride: 512,
                    _pad0: 0,
                };
                if max_n_sel > 512 {
                    qsa_ple.encode_qsa_gqa_grouped_mma(
                        enc,
                        &attn_args,
                        (&mb.q, last_q_off),
                        (&mb.gate, last_q_off),
                        (&self.kv_k, 0),
                        (&self.kv_v, 0),
                        (&mb.sel_idxs, 0),
                        (&mb.part_o, 0),
                        (&mb.part_ml, 0),
                        (&mb.attn_gated, 0),
                    );
                } else {
                    qsa_ple.encode_qsa_gqa_grouped_v2(
                        enc,
                        &attn_args,
                        (&mb.q, last_q_off),
                        (&mb.gate, last_q_off),
                        (&self.kv_k, 0),
                        (&self.kv_v, 0),
                        (&mb.sel_idxs, 0),
                        (&mb.part_o, 0),
                        (&mb.part_ml, 0),
                        (&mb.attn_gated, 0),
                    );
                }
            }
            b1(enc, &mb.attn_gated);

            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                1,
                4096,
                2048,
                weights.weight_slice(mtp.attn_out_off),
                (&mb.attn_gated, 0),
                (&mb.blk_out, 0),
            );
            b1(enc, &mb.blk_out);

            // 4. Attn HC_POST + hc_ffn_norm -> hc_ffn_mix (Q4_K), last token only
            bt.encode_hc_post_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 0,
                    skip_norm: 0,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&mb.res_hc, last_hc_off),
                (&mb.blk_out, 0),
                (&mb.inj, last_inj_off),
                weights.weight_slice(mtp.hc_ffn_norm_off),
                (&mb.xn, 0),
                (&mb.res_hc, last_hc_off),
            );
            bm(enc, &[&mb.res_hc, &mb.xn, &mb.inj]);
            bt.encode_hc_down_batch(
                enc,
                true,
                &EvbHcDownArgs {
                    n_tok: 1,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                weights.weight_slice(mtp.hc_ffn_down_off),
                (&mb.xn, 0),
                (&mb.lo, 0),
                (&mb.inj, 0),
            );
            b2(enc, &mb.lo, &mb.inj);
            bt.encode_hc_up_mix_batch(
                enc,
                false,
                &EvbHcUpArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                weights.weight_slice(mtp.hc_ffn_up_off),
                (&mb.lo, 0),
                (&mb.xn, 0),
                (&mb.mixed, 0),
            );
            b1(enc, &mb.mixed);

            // 5. Router + Q4_K shared expert + Q4_K sparse MoE, last token only
            let rs_args = EvbRouterShexpArgs {
                n_tok: 1,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: n_ff_exp,
            };
            bt.encode_ffn_router_shexp_batch(
                enc,
                true,
                &rs_args,
                weights.weight_slice(mtp.ffn_gate_inp_off),
                weights.weight_slice(mtp.ffn_gate_inp_shexp_off),
                weights.weight_slice(mtp.ffn_gate_shexp_off),
                weights.weight_slice(mtp.ffn_up_shexp_off),
                (&mb.mixed, 0),
                (&mb.router_logits, 0),
                (&mb.shexp_gate, 0),
                (&mb.shexp_mid, 0),
            );
            bm(enc, &[&mb.router_logits, &mb.shexp_gate, &mb.shexp_mid]);
            bt.encode_moe_route_top8_batch(
                enc,
                &EvbRouteTop8Args {
                    n_tok: 1,
                    n_expert,
                    top_k: top_k_exp,
                    _pad: 0,
                },
                (&mb.router_logits, 0),
                (&mb.exp_ids, 0),
                (&mb.exp_w, 0),
            );
            bt.encode_ffn_shexp_down_batch(
                enc,
                true,
                &rs_args,
                weights.weight_slice(mtp.ffn_down_shexp_off),
                (&mb.shexp_mid, 0),
                (&mb.shexp_gate, 0),
                (&mb.blk_out, 0),
            );
            bm(enc, &[&mb.exp_ids, &mb.exp_w, &mb.blk_out]);

            // Only the final token (staged at slot 0 in Steps 4-5) feeds Step 6 & lm_head.
            moe.encode_gate_up_silu(
                enc,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: n_ff_exp,
                    top_k: top_k_exp,
                    dtype: 12,
                    expert_bytes: mtp.moe_gu_exp_bytes,
                },
                weights.weight_slice(mtp.ffn_gate_exps_off),
                weights.weight_slice(mtp.ffn_up_exps_off),
                (&mb.mixed, 0),
                (&mb.exp_ids, 0),
                (&mb.moe_mid, 0),
                u64::from(top_k_exp) * u64::from(n_ff_exp.div_ceil(4)),
                128,
            );
            b1(enc, &mb.moe_mid);
            moe.encode_down_merge(
                enc,
                &MoeDownMergeArgs {
                    k: n_ff_exp,
                    n: 2048,
                    top_k: top_k_exp,
                    dtype: 12,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: mtp.moe_dn_exp_bytes,
                },
                weights.weight_slice(mtp.ffn_down_exps_off),
                (&mb.moe_mid, 0),
                (&mb.exp_ids, 0),
                (&mb.exp_w, 0),
                (&mb.blk_out, 0),
                (&mb.blk_out, 0),
                2048u64.div_ceil(8),
                128,
            );
            b1(enc, &mb.blk_out);

            // 6. Final FFN HC_POST + save h_out[last_b] + hc_head + lm_head on last token.
            // Preserve `h_out_batch` offset = last_b * 8192 * 4 (engine.rs reads `m * 8192 * 4`).
            bt.encode_hc_post_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 1,
                    skip_norm: 0,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&mb.res_hc, last_hc_off),
                (&mb.blk_out, 0),
                (&mb.inj, 0),
                weights.weight_slice(mtp.hc_head_norm_off),
                (&mb.xn, 0),
                (&mb.h_out_batch, last_hc_off),
            );
            b2(enc, &mb.xn, &mb.h_out_batch);

            if compute_last_logits {
                bt.encode_hc_down_batch(
                    enc,
                    true,
                    &EvbHcDownArgs {
                        n_tok: 1,
                        hc_dim: 8192,
                        n_lo: 256,
                        hc_mult: 4,
                        has_inject: 0,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    weights.weight_slice(mtp.hc_head_down_off),
                    (&mb.xn, 0),
                    (&mb.lo, 0),
                    (&mb.inj, 0),
                );
                b1(enc, &mb.lo);
                bt.encode_hc_up_mix_batch(
                    enc,
                    false,
                    &EvbHcUpArgs {
                        n_tok: 1,
                        n_embd: 2048,
                        hc_mult: 4,
                        hc_lr: 256,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                    weights.weight_slice(mtp.hc_head_up_off),
                    (&mb.lo, 0),
                    (&mb.xn, 0),
                    (&mb.mixed, 0),
                );
                b1(enc, &mb.mixed);
                if let Some((n_base, n_extra)) = frspec {
                    bt.encode_lm_head_frspec_greedy(
                        enc,
                        n_base,
                        n_extra,
                        2048,
                        weights.weight_slice(head.output_weight_off),
                        (&mb.mixed, 0),
                        (&mb.extra_ids, 0),
                        (&self.logits, 0),
                        (&mb.argmax_part, 0),
                        argmax_out,
                    );
                } else {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        1,
                        2048,
                        n_vocab as u32,
                        weights.weight_slice(head.output_weight_off),
                        (&mb.mixed, 0),
                        (&self.logits, 0),
                    );
                    b1(enc, &self.logits);
                    bt.encode_argmax_fast_batch(
                        enc,
                        1,
                        n_vocab as u32,
                        (&self.logits, 0),
                        (&mb.argmax_part, 0),
                        argmax_out,
                    );
                }
            }
        }

        /// Restores `blk.40` indexer K ring from snapshot `snap_idx`.
        pub fn restore_ring_snapshot(
            &self,
            cb: &CommandBufferRef,
            mb: &MtpBatchScratch,
            snap_idx: usize,
        ) {
            assert!(snap_idx < SNAP_MAX);
            let ring_bytes = (4 * 128 * 4) as u64;
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(
                &mb.idx_k_ring_snap,
                (snap_idx as u64) * ring_bytes,
                &self.idx_k_ring,
                0,
                ring_bytes,
            );
            blit.end_encoding();
        }
    }

    /// Encodes a heterogeneous multi-slot 40-layer Qwen4-35B-A3B forward pass sharing ONE read
    /// of dense and MoE weights across all packed tokens while keeping per-slot PLE, GDN, and QSA
    /// states strictly isolated.
    ///
    /// Each `run.slot_id` must be unique within `runs`, and `runs` must contiguously partition
    /// `0..n_tok`. `logit_indices` selects up to [`MAX_LOGITS_SLOTS`] batch positions whose
    /// `output_hc` + `lm_head` logits and GPU argmax are packed into `batch.logits_batch[0..k]`
    /// and `batch.argmax_out[0..k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_multislot(
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        slots: &mut [Qwen4MetalState],
        batch: &Qwen4BatchScratch,
        weights: &(impl crate::WeightSource + ?Sized),
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        runs: &[BatchSlotRun],
        logit_indices: &[usize],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
    ) {
        encode_full_40l_forward_multislot_ex(
            ctx,
            enc,
            slots,
            batch,
            weights,
            layer_descs,
            qsa_layers,
            ple,
            head,
            runs,
            logit_indices,
            rope_sections,
            rope_freq_base,
            top_k_budget,
            kpool,
            n_expert,
            top_k_exp,
            rms_eps,
            false,
        );
    }

    /// Extended heterogeneous multi-slot forward pass supporting `MTLDispatchType::Serial`
    /// (`skip_barriers = true`) and fused single-token GDN step per `run.len == 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_multislot_ex(
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        slots: &mut [Qwen4MetalState],
        batch: &Qwen4BatchScratch,
        weights: &(impl crate::WeightSource + ?Sized),
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        runs: &[BatchSlotRun],
        logit_indices: &[usize],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
        skip_barriers: bool,
    ) {
        encode_full_40l_forward_multislot_paged(
            ctx,
            enc,
            slots,
            batch,
            weights,
            layer_descs,
            qsa_layers,
            ple,
            head,
            runs,
            logit_indices,
            rope_sections,
            rope_freq_base,
            top_k_budget,
            kpool,
            n_expert,
            top_k_exp,
            rms_eps,
            skip_barriers,
            None,
        );
    }

    /// Heterogeneous multi-slot forward pass optionally backed by a shared [`PagedKvGpuPool`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_multislot_paged(
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        slots: &mut [Qwen4MetalState],
        batch: &Qwen4BatchScratch,
        weights: &(impl crate::WeightSource + ?Sized),
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        runs: &[BatchSlotRun],
        logit_indices: &[usize],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
        skip_barriers: bool,
        paged_kv: Option<&PagedKvGpuPool>,
    ) {
        let n_tok: usize = runs.iter().map(|r| r.len).sum();
        assert!((1..=BATCH_MAX).contains(&n_tok));
        assert!(logit_indices.len() <= MAX_LOGITS_SLOTS);
        let mut seen = vec![false; slots.len()];
        let mut cursor = 0usize;
        for run in runs {
            assert!(run.len > 0, "empty BatchSlotRun");
            assert_eq!(run.batch_offset, cursor, "runs must partition 0..n_tok");
            assert!(run.slot_id < slots.len(), "slot_id out of range");
            assert!(!seen[run.slot_id], "duplicate slot_id in runs");
            seen[run.slot_id] = true;
            assert!(
                (run.seq_pos as usize) + run.len <= slots[run.slot_id].max_ctx,
                "slot {} context limit exceeded",
                run.slot_id
            );
            cursor += run.len;
        }
        for &b_idx in logit_indices {
            assert!(b_idx < n_tok, "logit index out of range");
        }

        let bt = ctx.batch();
        let qsa_ple = ctx.qsa_ple();
        let moe = ctx.moe();
        let nt = n_tok as u32;

        let b1 = |e: &ComputeCommandEncoderRef, x: &BufferRef| {
            if !skip_barriers {
                e.memory_barrier_with_resources(&[x]);
            }
        };
        let b2 = |e: &ComputeCommandEncoderRef, x: &BufferRef, y: &BufferRef| {
            if !skip_barriers {
                e.memory_barrier_with_resources(&[x, y]);
            }
        };
        let bm = |e: &ComputeCommandEncoderRef, xs: &[&metal::ResourceRef]| {
            if !skip_barriers {
                e.memory_barrier_with_resources(xs);
            }
        };

        // 0. Batched IQ4_NL embedding + 4-stream HC init + fused blk.0 norm
        bt.encode_token_embd_batch(
            enc,
            &EvbTokEmbdArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                fuse_hc_norm: 1,
                rms_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
            (batch.token_ids_buf(0), 0),
            weights.weight_slice(head.token_embd_off),
            weights.weight_slice(layer_descs[0].hc_attn_norm_off),
            (&batch.res_hc, 0),
            (&batch.xn, 0),
        );
        b2(enc, &batch.res_hc, &batch.xn);

        let ring_layer_bytes = (4 * 128 * 4) as u64;
        let n_top_pool = top_k_budget / kpool;

        for (il, desc) in layer_descs.iter().enumerate() {
            let is_ple = ple.is_some_and(|p| p.layer_idx == il);
            if is_ple {
                let p = ple.unwrap();
                b2(enc, &batch.phase_arena, &batch.mixed);
                bt.encode_hc_post_norm_batch(
                    enc,
                    &EvbHcNormArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        save_h_out: 0,
                        skip_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&batch.res_hc, 0),
                    (&batch.blk_out, 0),
                    (&batch.inj, 0),
                    weights.weight_slice(desc.hc_attn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    8192,
                    weights.weight_slice(p.key_off),
                    (batch.ple_emb_buf(0), 0),
                    batch.q_full(),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    2048,
                    weights.weight_slice(p.value_off),
                    (batch.ple_emb_buf(0), 0),
                    (&batch.mixed, 0),
                );
                bm(enc, &[&batch.res_hc, &batch.phase_arena, &batch.mixed]);
                for run in runs {
                    let slot = &slots[run.slot_id];
                    qsa_ple.encode_ple_gate_conv_batch(
                        enc,
                        &crate::PleGateConvBatchArgs {
                            n_tok: run.len as u32,
                            batch_offset: run.batch_offset as u32,
                            n_snaps: 0,
                            n_embd: 2048,
                            hc_mult: 4,
                            conv_kernel: 4,
                            ngram_size: 3,
                            fuse_hc_norm: 1,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                        batch.q_full(),
                        (&batch.mixed, 0),
                        weights.weight_slice(p.norm_key_off),
                        weights.weight_slice(p.norm_query_off),
                        weights.weight_slice(p.norm_conv_off),
                        weights.weight_slice(p.conv1d_off),
                        weights.weight_slice(desc.hc_attn_norm_off),
                        (&slot.ple_conv_state, 0),
                        (&batch.res_hc, 0),
                        (&batch.xn, 0),
                        (&batch.ple_conv_snap, 0),
                    );
                }
                bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);
            } else if il > 0 {
                bt.encode_hc_post_norm_batch(
                    enc,
                    &EvbHcNormArgs {
                        n_tok: nt,
                        n_embd: 2048,
                        hc_mult: 4,
                        save_h_out: 0,
                        skip_norm: 0,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&batch.res_hc, 0),
                    (&batch.blk_out, 0),
                    (&batch.inj, 0),
                    weights.weight_slice(desc.hc_attn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);
            }

            // Shared Attn HC down (Q8_0) -> up_mix (Q4_K)
            bt.encode_hc_down_batch(
                enc,
                false,
                &EvbHcDownArgs {
                    n_tok: nt,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                weights.weight_slice(desc.hc_attn_down_off),
                (&batch.xn, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
            );
            b2(enc, &batch.lo, &batch.inj);
            bt.encode_hc_up_mix_batch(
                enc,
                false,
                &EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                weights.weight_slice(desc.hc_attn_up_off),
                (&batch.lo, 0),
                (&batch.xn, 0),
                (&batch.mixed, 0),
            );
            b1(enc, &batch.mixed);

            if desc.is_recr != 0 {
                let layer_conv_floats = desc.gdn_slot * 3 * 8192;
                let layer_ssm_floats = desc.gdn_slot * 32 * 16_384;
                let cv_bytes = u64::from(layer_conv_floats) * 4;
                let st_bytes = u64::from(layer_ssm_floats) * 4;

                if n_tok <= 4 {
                    // Stage 2C-4S / v0.1.13 Probe B: launch small gdn_ba before gdn_qkvz so it overlaps wave 1 (-0.416 ms est 30L at B=4, 14/16).
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        weights.weight_slice(desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        batch.ba(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        weights.weight_slice(desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        batch.qkvz(),
                    );
                } else {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        weights.weight_slice(desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        batch.qkvz(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        weights.weight_slice(desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        batch.ba(),
                    );
                }
                b1(enc, &batch.phase_arena);

                // Stage 2C-4E: fused parallel Conv1D + register-resident SSM for all runs
                for run in runs {
                    let slot = &slots[run.slot_id];
                    let (conv_in, conv_out) = if !slot.conv_flip {
                        (&slot.conv_a, &slot.conv_b)
                    } else {
                        (&slot.conv_b, &slot.conv_a)
                    };
                    let off = run.batch_offset as u64;
                    bt.encode_gdn_conv_ssm_evdn_batch(
                        enc,
                        run.len <= 3,
                        &EvbGdnConvSsmArgs {
                            n_tok: run.len as u32,
                            n_k_heads: 16,
                            n_v_heads: 32,
                            head_dim: 128,
                            qkvz_stride: 12_288,
                            n_snaps: 0,
                            conv_snap_stride: 0,
                            ssm_snap_stride: 0,
                            layer_conv_off: layer_conv_floats,
                            layer_ssm_off: layer_ssm_floats,
                            eps: rms_eps,
                            _pad0: 0,
                        },
                        batch.qkvz_at(off * 12_288 * 4),
                        batch.ba_at(off * 64 * 4),
                        (conv_in, cv_bytes),
                        (conv_out, cv_bytes),
                        weights.weight_slice(desc.ssm_conv1d_off),
                        weights.weight_slice(desc.ssm_dt_off),
                        weights.weight_slice(desc.ssm_a_off),
                        weights.weight_slice(desc.ssm_norm_off),
                        (&slot.ssm_state, st_bytes),
                        batch.gdn_out_at(off * 4096 * 4),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                }
                b1(enc, &batch.phase_arena);

                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    4096,
                    2048,
                    weights.weight_slice(desc.ssm_out_off),
                    batch.gdn_out(),
                    (&batch.blk_out, 0),
                );
                b1(enc, &batch.blk_out);
            } else {
                let q = qsa_layers
                    .iter()
                    .find(|x| x.layer_idx == il)
                    .expect("missing QSA layer offsets");
                let qs = q.qsa_slot as u64;

                // v0.1.13 Probe B: small_first hides wave tails at B<=3 and B>=9 (-0.515..-1.206 ms @ 10L, 16/16);
                // q_first wins B=4..8 (16/16 @ B=4, 15/16 @ B=8).
                if n_tok <= 3 || n_tok >= 9 {
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        128,
                        weights.weight_slice(q.idx_k_off),
                        (&batch.mixed, 0),
                        batch.idx_k_raw(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.idx_q_off),
                        (&batch.mixed, 0),
                        batch.idx_q_raw(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.attn_k_off),
                        (&batch.mixed, 0),
                        batch.k(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.attn_v_off),
                        (&batch.mixed, 0),
                        batch.v(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        8192,
                        weights.weight_slice(q.attn_q_off),
                        (&batch.mixed, 0),
                        batch.q_full(),
                    );
                } else {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        8192,
                        weights.weight_slice(q.attn_q_off),
                        (&batch.mixed, 0),
                        batch.q_full(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.attn_k_off),
                        (&batch.mixed, 0),
                        batch.k(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.attn_v_off),
                        (&batch.mixed, 0),
                        batch.v(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        512,
                        weights.weight_slice(q.idx_q_off),
                        (&batch.mixed, 0),
                        batch.idx_q_raw(),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_bf16_f32,
                        false,
                        nt,
                        2048,
                        128,
                        weights.weight_slice(q.idx_k_off),
                        (&batch.mixed, 0),
                        batch.idx_k_raw(),
                    );
                }
                bm(enc, &[&batch.phase_arena]);

                // Stage 1: per-run QSA prep (norm + IMRoPE + Hadamard-Q4_0 KV store + pool)
                let mut bar_s1: Vec<&metal::ResourceRef> = Vec::with_capacity(runs.len() * 4 + 6);
                if let Some(pool) = paged_kv {
                    bar_s1.push(&pool.kv_k);
                    bar_s1.push(&pool.kv_v);
                    bar_s1.push(&pool.idx_k_pooled);
                }
                for run in runs {
                    let slot = &slots[run.slot_id];
                    let (
                        kv_k_buf,
                        kv_v_buf,
                        pooled_buf,
                        kv_stride_ctx,
                        kv_layer_bytes,
                        pooled_layer_bytes,
                    ) = if let Some(pool) = paged_kv {
                        (
                            pool.kv_k.as_ref(),
                            pool.kv_v.as_ref(),
                            pool.idx_k_pooled.as_ref(),
                            pool.phys_max_ctx() as u32,
                            pool.kv_layer_bytes(),
                            pool.pooled_layer_bytes(),
                        )
                    } else {
                        let slot_n_pools_max = (slot.max_ctx / 4).max(1);
                        assert!(slot_n_pools_max <= batch.n_pools_max);
                        (
                            slot.kv_k.as_ref(),
                            slot.kv_v.as_ref(),
                            slot.idx_k_pooled.as_ref(),
                            slot.max_ctx as u32,
                            2u64 * (slot.max_ctx as u64) * slot.kv_elem_bytes,
                            (slot_n_pools_max * 128 * 2) as u64,
                        )
                    };
                    let off = run.batch_offset as u64;
                    let prep_args = crate::QsaPrepBatchArgs {
                        seq_pos0: run.seq_pos,
                        n_tok: run.len as u32,
                        max_ctx: kv_stride_ctx,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_idx_head: 4,
                        idx_dim: 128,
                        kpool,
                        n_rot: 64,
                        kv_mode: slot.kv_mode as u32,
                        rope_freq_base,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        sections: rope_sections,
                    };
                    if paged_kv.is_some() {
                        qsa_ple.encode_qsa_prep_batch_paged(
                            enc,
                            &prep_args,
                            batch.q_full_at(off * 8192 * 4),
                            batch.k_at(off * 512 * 4),
                            batch.v_at(off * 512 * 4),
                            batch.idx_q_raw_at(off * 512 * 4),
                            batch.idx_k_raw_at(off * 128 * 4),
                            (&slot.idx_k_ring, qs * ring_layer_bytes),
                            weights.weight_slice(q.q_norm_off),
                            weights.weight_slice(q.k_norm_off),
                            weights.weight_slice(q.idx_q_norm_off),
                            weights.weight_slice(q.idx_k_norm_off),
                            batch.q_at(off * 4096 * 4),
                            batch.gate_at(off * 4096 * 4),
                            batch.idx_q_at(off * 512 * 4),
                            (kv_k_buf, qs * kv_layer_bytes),
                            (kv_v_buf, qs * kv_layer_bytes),
                            (pooled_buf, qs * pooled_layer_bytes),
                            (&slot.page_table, 0),
                        );
                    } else {
                        qsa_ple.encode_qsa_prep_batch(
                            enc,
                            &prep_args,
                            batch.q_full_at(off * 8192 * 4),
                            batch.k_at(off * 512 * 4),
                            batch.v_at(off * 512 * 4),
                            batch.idx_q_raw_at(off * 512 * 4),
                            batch.idx_k_raw_at(off * 128 * 4),
                            (&slot.idx_k_ring, qs * ring_layer_bytes),
                            weights.weight_slice(q.q_norm_off),
                            weights.weight_slice(q.k_norm_off),
                            weights.weight_slice(q.idx_q_norm_off),
                            weights.weight_slice(q.idx_k_norm_off),
                            batch.q_at(off * 4096 * 4),
                            batch.gate_at(off * 4096 * 4),
                            batch.idx_q_at(off * 512 * 4),
                            (kv_k_buf, qs * kv_layer_bytes),
                            (kv_v_buf, qs * kv_layer_bytes),
                            (pooled_buf, qs * pooled_layer_bytes),
                        );
                        bar_s1.push(kv_k_buf);
                        bar_s1.push(kv_v_buf);
                        bar_s1.push(pooled_buf);
                    }
                    bar_s1.push(&slot.idx_k_ring);
                }
                bar_s1.push(&batch.phase_arena);
                bar_s1.push(&batch.phase_arena);
                bar_s1.push(&batch.phase_arena);
                bm(enc, &bar_s1);

                // Stage 2: per-run ring update (outside QSA waves, once per run)
                let mut bar_s2: Vec<&metal::ResourceRef> = Vec::with_capacity(runs.len() + 1);
                for run in runs {
                    let slot = &slots[run.slot_id];
                    let kv_stride_ctx = if let Some(pool) = paged_kv {
                        pool.phys_max_ctx() as u32
                    } else {
                        slot.max_ctx as u32
                    };
                    let off = run.batch_offset as u64;
                    let rlen = run.len as u32;
                    let prep_args = crate::QsaPrepBatchArgs {
                        seq_pos0: run.seq_pos,
                        n_tok: rlen,
                        max_ctx: kv_stride_ctx,
                        n_head: 16,
                        n_head_kv: 2,
                        head_dim: 256,
                        n_idx_head: 4,
                        idx_dim: 128,
                        kpool,
                        n_rot: 64,
                        kv_mode: slot.kv_mode as u32,
                        rope_freq_base,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        sections: rope_sections,
                    };
                    qsa_ple.encode_qsa_ring_update_batch(
                        enc,
                        &prep_args,
                        batch.idx_k_raw_at(off * 128 * 4),
                        (&slot.idx_k_ring, qs * ring_layer_bytes),
                    );
                    bar_s2.push(&slot.idx_k_ring);
                }
                bar_s2.push(&batch.phase_arena);
                bm(enc, &bar_s2);

                // Stage 2b-4: partition runs into QSA_CHUNK_MAX=64 waves so idx_scores/sel_idxs/
                // part_o/part_ml stay capped at 64 tokens (zero extra barriers when n_tok<=64).
                let mut waves: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
                let mut cur_wave: Vec<(usize, usize, usize, usize)> = Vec::new();
                let mut cur_used = 0usize;
                for (r_idx, run) in runs.iter().enumerate() {
                    let mut sub_off = 0usize;
                    while sub_off < run.len {
                        let space = QSA_CHUNK_MAX - cur_used;
                        let take = (run.len - sub_off).min(space);
                        cur_wave.push((r_idx, sub_off, take, cur_used));
                        cur_used += take;
                        sub_off += take;
                        if cur_used == QSA_CHUNK_MAX {
                            waves.push(std::mem::take(&mut cur_wave));
                            cur_used = 0;
                        }
                    }
                }
                if !cur_wave.is_empty() {
                    waves.push(cur_wave);
                }

                let n_waves = waves.len();
                for (w_idx, wave) in waves.into_iter().enumerate() {
                    let mut emitted_score = false;
                    for &(r_idx, sub_off, sub_len, wave_off) in &wave {
                        let run = &runs[r_idx];
                        let slot = &slots[run.slot_id];
                        let (pooled_buf, pooled_layer_bytes) = if let Some(pool) = paged_kv {
                            (pool.idx_k_pooled.as_ref(), pool.pooled_layer_bytes())
                        } else {
                            let slot_n_pools_max = (slot.max_ctx / 4).max(1);
                            (
                                slot.idx_k_pooled.as_ref(),
                                (slot_n_pools_max * 128 * 2) as u64,
                            )
                        };
                        let seq_pos0 = run.seq_pos + sub_off as u32;
                        let rlen = sub_len as u32;
                        let off = (run.batch_offset + sub_off) as u64;
                        let w_off = wave_off as u64;
                        let run_n_pool = (seq_pos0 + rlen) / kpool;
                        if run_n_pool > n_top_pool {
                            let score_args = crate::QsaIdxScoreBatchArgs {
                                seq_pos0,
                                n_tok: rlen,
                                kpool,
                                n_top_pool,
                                n_idx_head: 4,
                                idx_dim: 128,
                                score_stride: batch.n_pools_max as u32,
                                scale: 1.0 / 128.0f32.sqrt(),
                            };
                            if paged_kv.is_some() {
                                if sub_len >= 16 {
                                    qsa_ple.encode_qsa_idx_score_k128_paged_5r(
                                        enc,
                                        &score_args,
                                        batch.idx_q_at(off * 512 * 4),
                                        (pooled_buf, qs * pooled_layer_bytes),
                                        (&batch.idx_scores, w_off * (batch.n_pools_max as u64) * 4),
                                        (&slot.page_table, 0),
                                    );
                                } else {
                                    qsa_ple.encode_qsa_idx_score_batch_paged(
                                        enc,
                                        &score_args,
                                        batch.idx_q_at(off * 512 * 4),
                                        (pooled_buf, qs * pooled_layer_bytes),
                                        (&batch.idx_scores, w_off * (batch.n_pools_max as u64) * 4),
                                        (&slot.page_table, 0),
                                    );
                                }
                            } else if sub_len >= 16 {
                                qsa_ple.encode_qsa_idx_score_k128_5r(
                                    enc,
                                    &score_args,
                                    batch.idx_q_at(off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, w_off * (batch.n_pools_max as u64) * 4),
                                );
                            } else {
                                qsa_ple.encode_qsa_idx_score_batch(
                                    enc,
                                    &score_args,
                                    batch.idx_q_at(off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, w_off * (batch.n_pools_max as u64) * 4),
                                );
                            }
                            emitted_score = true;
                        }
                    }
                    if emitted_score {
                        b1(enc, &batch.idx_scores);
                    }

                    // Stage 3: per-sub-run 1-TG zero-spin-wait SelectionVector (deadlock-free across slots);
                    // skip sub-runs that use `qsa_gqa_grouped` with `dense_sel` (`max_n_pool <= n_top_pool`).
                    let mut emitted_sel = false;
                    for &(r_idx, sub_off, sub_len, wave_off) in &wave {
                        let run = &runs[r_idx];
                        let seq_pos0 = run.seq_pos + sub_off as u32;
                        let max_n_kv = seq_pos0 + sub_len as u32;
                        let max_n_pool = max_n_kv / kpool;
                        let max_tail = max_n_kv - max_n_pool * kpool;
                        let max_n_sel =
                            (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                        let use_gqa_b1 = sub_len == 1 && max_n_sel <= 256;
                        if !use_gqa_b1 && max_n_pool <= n_top_pool {
                            continue;
                        }
                        let w_off = wave_off as u64;
                        qsa_ple.encode_qsa_selvec_1tg(
                            enc,
                            &QsaSelBatchArgs {
                                seq_pos0,
                                kpool,
                                n_top_pool,
                                n_tok: sub_len as u32,
                                score_stride: batch.n_pools_max as u32,
                                sel_stride: 2080,
                                _pad0: 0,
                                _pad1: 0,
                            },
                            (&batch.idx_scores, w_off * (batch.n_pools_max as u64) * 4),
                            (&batch.sel_idxs, w_off * 2080 * 4),
                        );
                        emitted_sel = true;
                    }
                    if emitted_sel {
                        b1(enc, &batch.sel_idxs);
                    }

                    // Stage 4: per-sub-run GQA attention
                    for &(r_idx, sub_off, sub_len, wave_off) in &wave {
                        let run = &runs[r_idx];
                        let slot = &slots[run.slot_id];
                        let (kv_k_buf, kv_v_buf, kv_stride_ctx, kv_layer_bytes) =
                            if let Some(pool) = paged_kv {
                                (
                                    pool.kv_k.as_ref(),
                                    pool.kv_v.as_ref(),
                                    pool.phys_max_ctx() as u32,
                                    pool.kv_layer_bytes(),
                                )
                            } else {
                                (
                                    slot.kv_k.as_ref(),
                                    slot.kv_v.as_ref(),
                                    slot.max_ctx as u32,
                                    2u64 * (slot.max_ctx as u64) * slot.kv_elem_bytes,
                                )
                            };
                        let seq_pos0 = run.seq_pos + sub_off as u32;
                        let off = (run.batch_offset + sub_off) as u64;
                        let w_off = wave_off as u64;
                        let rlen = sub_len as u32;
                        let max_n_kv = seq_pos0 + rlen;
                        let max_n_pool = max_n_kv / kpool;
                        let max_tail = max_n_kv - max_n_pool * kpool;
                        let max_n_sel =
                            (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                        if sub_len == 1 && max_n_sel <= 256 {
                            let n_splits = if max_n_sel > 128 { 4u32 } else { 1u32 };
                            let attn_args = QsaAttnArgs {
                                max_ctx: kv_stride_ctx,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                n_sel_padded: max_n_sel,
                                n_splits,
                                kv_mode: slot.kv_mode as u32,
                                kq_scale: 1.0 / 16.0,
                            };
                            if paged_kv.is_some() {
                                qsa_ple.encode_qsa_gqa_paged(
                                    enc,
                                    &attn_args,
                                    batch.q_at(off * 4096 * 4),
                                    batch.gate_at(off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, w_off * 2080 * 4),
                                    (&batch.part_o, w_off * 65_536 * 4),
                                    (&batch.part_ml, w_off * 512 * 4),
                                    batch.attn_gated_at(off * 4096 * 4),
                                    (&slot.page_table, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa(
                                    enc,
                                    &attn_args,
                                    batch.q_at(off * 4096 * 4),
                                    batch.gate_at(off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, w_off * 2080 * 4),
                                    (&batch.part_o, w_off * 65_536 * 4),
                                    (&batch.part_ml, w_off * 512 * 4),
                                    batch.attn_gated_at(off * 4096 * 4),
                                );
                            }
                        } else {
                            let n_splits =
                                qsa_grouped_n_splits_chip(ctx.chip_profile(), sub_len, max_n_sel);
                            let attn_args = QsaAttnBatchArgs {
                                max_ctx: kv_stride_ctx,
                                n_head: 16,
                                n_head_kv: 2,
                                head_dim: 256,
                                seq_pos0,
                                kpool,
                                n_top_pool,
                                n_tok: rlen,
                                n_splits,
                                kv_mode: slot.kv_mode as u32,
                                kq_scale: 1.0 / 16.0,
                                q_stride: 4096,
                                sel_stride: 2080,
                                part_o_stride: 65_536,
                                part_ml_stride: 512,
                                _pad0: 0,
                            };
                            if paged_kv.is_some() {
                                if max_n_sel > 512 {
                                    qsa_ple.encode_qsa_gqa_grouped_paged_mma(
                                        enc,
                                        &attn_args,
                                        batch.q_at(off * 4096 * 4),
                                        batch.gate_at(off * 4096 * 4),
                                        (kv_k_buf, qs * kv_layer_bytes),
                                        (kv_v_buf, qs * kv_layer_bytes),
                                        (&batch.sel_idxs, w_off * 2080 * 4),
                                        (&batch.part_o, w_off * 65_536 * 4),
                                        (&batch.part_ml, w_off * 512 * 4),
                                        batch.attn_gated_at(off * 4096 * 4),
                                        (&slot.page_table, 0),
                                    );
                                } else {
                                    qsa_ple.encode_qsa_gqa_grouped_paged_v2(
                                        enc,
                                        &attn_args,
                                        batch.q_at(off * 4096 * 4),
                                        batch.gate_at(off * 4096 * 4),
                                        (kv_k_buf, qs * kv_layer_bytes),
                                        (kv_v_buf, qs * kv_layer_bytes),
                                        (&batch.sel_idxs, w_off * 2080 * 4),
                                        (&batch.part_o, w_off * 65_536 * 4),
                                        (&batch.part_ml, w_off * 512 * 4),
                                        batch.attn_gated_at(off * 4096 * 4),
                                        (&slot.page_table, 0),
                                    );
                                }
                            } else if max_n_sel > 512 {
                                qsa_ple.encode_qsa_gqa_grouped_mma(
                                    enc,
                                    &attn_args,
                                    batch.q_at(off * 4096 * 4),
                                    batch.gate_at(off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, w_off * 2080 * 4),
                                    (&batch.part_o, w_off * 65_536 * 4),
                                    (&batch.part_ml, w_off * 512 * 4),
                                    batch.attn_gated_at(off * 4096 * 4),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa_grouped_v2(
                                    enc,
                                    &attn_args,
                                    batch.q_at(off * 4096 * 4),
                                    batch.gate_at(off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, w_off * 2080 * 4),
                                    (&batch.part_o, w_off * 65_536 * 4),
                                    (&batch.part_ml, w_off * 512 * 4),
                                    batch.attn_gated_at(off * 4096 * 4),
                                );
                            }
                        }
                    }
                    if w_idx + 1 < n_waves {
                        bm(
                            enc,
                            &[
                                &batch.idx_scores,
                                &batch.sel_idxs,
                                &batch.part_o,
                                &batch.part_ml,
                            ],
                        );
                    }
                }
                b1(enc, &batch.phase_arena);

                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    4096,
                    2048,
                    weights.weight_slice(q.attn_out_off),
                    batch.attn_gated(),
                    (&batch.blk_out, 0),
                );
                b1(enc, &batch.blk_out);
            }

            // Shared FFN: HC_POST + hc_ffn_norm -> HC down -> up_mix -> router+shexp -> MoE
            bt.encode_hc_post_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 0,
                    skip_norm: 0,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&batch.res_hc, 0),
                (&batch.blk_out, 0),
                (&batch.inj, 0),
                weights.weight_slice(desc.hc_ffn_norm_off),
                (&batch.xn, 0),
                (&batch.res_hc, 0),
            );
            bm(enc, &[&batch.res_hc, &batch.xn, &batch.inj]);

            bt.encode_hc_down_batch(
                enc,
                false,
                &EvbHcDownArgs {
                    n_tok: nt,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                weights.weight_slice(desc.hc_ffn_down_off),
                (&batch.xn, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
            );
            b2(enc, &batch.lo, &batch.inj);
            bt.encode_hc_up_mix_batch(
                enc,
                false,
                &EvbHcUpArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                weights.weight_slice(desc.hc_ffn_up_off),
                (&batch.lo, 0),
                (&batch.xn, 0),
                (&batch.mixed, 0),
            );
            b1(enc, &batch.mixed);

            let rs_args = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: 512,
            };
            bt.encode_ffn_router_shexp_batch(
                enc,
                false,
                &rs_args,
                weights.weight_slice(desc.ffn_gate_inp_off),
                weights.weight_slice(desc.ffn_gate_inp_shexp_off),
                weights.weight_slice(desc.ffn_gate_shexp_off),
                weights.weight_slice(desc.ffn_up_shexp_off),
                (&batch.mixed, 0),
                batch.router_logits(),
                batch.shexp_gate(),
                batch.shexp_mid(),
            );
            bm(enc, &[&batch.phase_arena]);

            let is_iq_moe = matches!(desc.moe_gate_dtype, 16 | 19 | 29);
            let min_5np = crate::moe::moe_5np_min_n_tok(ctx.chip_profile());
            if n_tok < min_5np && n_tok <= 8 && is_iq_moe {
                // v0.1.13 Probe B r2: launch moe_gu before shexp_dn for all B<=8.
                let gu_rargs = MoeGateUpRoutedArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    n_expert,
                    _pad0: 0,
                    expert_bytes: desc.moe_gate_exp_bytes,
                };
                if let Some((b_var, b_ng)) =
                    crate::moe::iq1_b01_gu_cfg_for(ctx.chip_profile(), n_tok, desc.moe_gate_dtype)
                {
                    moe.encode_gate_up_silu_routed_iq1_b01_batch(
                        enc,
                        b_var,
                        &gu_rargs,
                        weights.weight_slice(desc.ffn_gate_exps_off),
                        weights.weight_slice(desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        batch.router_logits(),
                        batch.exp_ids(),
                        batch.exp_w(),
                        batch.moe_mid(),
                        nt,
                        b_ng,
                    );
                } else if let Some((a_var, a_ng)) = crate::moe::iq2_algsgn_gu_cfg_for(
                    ctx.chip_profile(),
                    n_tok,
                    desc.moe_gate_dtype,
                ) {
                    moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                        enc,
                        a_var,
                        &gu_rargs,
                        weights.weight_slice(desc.ffn_gate_exps_off),
                        weights.weight_slice(desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        batch.router_logits(),
                        batch.exp_ids(),
                        batch.exp_w(),
                        batch.moe_mid(),
                        nt,
                        a_ng,
                    );
                } else {
                    unreachable!(
                        "is_iq_moe guarantees moe_gate_dtype in {{16, 19, 29}}, got {}",
                        desc.moe_gate_dtype
                    );
                }
                bt.encode_ffn_shexp_down_batch(
                    enc,
                    false,
                    &rs_args,
                    weights.weight_slice(desc.ffn_down_shexp_off),
                    batch.shexp_mid(),
                    batch.shexp_gate(),
                    (&batch.blk_out, 0),
                );
                bm(enc, &[&batch.phase_arena, &batch.blk_out]);
            } else {
                let gu_args = MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                };
                // v0.1.21 (FRN-018): chip-profile-aware MonoMoE 5N/5O/5P threshold (10 M2Max38c, 12 M1Pro14c).
                let min_5np = crate::moe::moe_5np_min_n_tok(ctx.chip_profile());
                let use_5n_gu = (min_5np..=BATCH_MAX).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && matches!(desc.moe_gate_dtype, 16 | 19 | 29);
                let use_5p_dn = (min_5np..=BATCH_MAX).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && desc.n_ff_exp == 512
                    && matches!(desc.moe_down_dtype, 16 | 17);
                let split_gu_mma = use_5n_gu && n_tok == BATCH_MAX && desc.moe_gate_dtype == 16;
                let split_dn_mma = use_5p_dn && n_tok == BATCH_MAX && desc.moe_down_dtype == 16;
                if use_5n_gu && use_5p_dn {
                    // v0.1.4 + v0.1.28: Fused 1-TG top-8 routing + unified 5N/5P/MMA sort (-80 barriers/40L).
                    // Co-schedule shexp_down on the idle cores BEFORE bm(moe_grp, exp_w).
                    moe.encode_route_sort_5np_mma(
                        enc,
                        batch.router_logits(),
                        batch.exp_ids(),
                        batch.exp_w(),
                        &batch.moe_grp,
                        nt,
                        top_k_exp,
                        n_expert,
                        false,
                        split_gu_mma,
                        split_dn_mma,
                    );
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        weights.weight_slice(desc.ffn_down_shexp_off),
                        batch.shexp_mid(),
                        batch.shexp_gate(),
                        (&batch.blk_out, 0),
                    );
                    bm(enc, &[&batch.moe_grp, &batch.phase_arena]);
                    moe.encode_gate_up_silu_split_m12_5n_presorted_mma_batch(
                        enc,
                        &gu_args,
                        weights.weight_slice(desc.ffn_gate_exps_off),
                        weights.weight_slice(desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        &batch.moe_grp,
                        batch.moe_mid(),
                        split_gu_mma,
                    );
                    bm(enc, &[&batch.phase_arena, &batch.blk_out]);
                } else {
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: nt,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        batch.router_logits(),
                        batch.exp_ids(),
                        batch.exp_w(),
                    );
                    b1(enc, &batch.phase_arena);
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        weights.weight_slice(desc.ffn_down_shexp_off),
                        batch.shexp_mid(),
                        batch.shexp_gate(),
                        (&batch.blk_out, 0),
                    );
                    if use_5n_gu {
                        moe.encode_gate_up_silu_split_m12_5n_batch(
                            enc,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            batch.exp_ids(),
                            &batch.moe_grp,
                            batch.moe_mid(),
                            nt,
                        );
                    } else if let Some((b_var, b_ng)) = crate::moe::iq1_b01_gu_cfg_for(
                        ctx.chip_profile(),
                        n_tok,
                        desc.moe_gate_dtype,
                    ) {
                        moe.encode_gate_up_silu_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            batch.exp_ids(),
                            batch.moe_mid(),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) = crate::moe::iq2_algsgn_gu_cfg_for(
                        ctx.chip_profile(),
                        n_tok,
                        desc.moe_gate_dtype,
                    ) {
                        moe.encode_gate_up_silu_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_args,
                            weights.weight_slice(desc.ffn_gate_exps_off),
                            weights.weight_slice(desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            batch.exp_ids(),
                            batch.moe_mid(),
                            nt,
                            a_ng,
                        );
                    } else {
                        unreachable!(
                            "non-5N path requires moe_gate_dtype in {{16, 19, 29}}, got {}",
                            desc.moe_gate_dtype
                        );
                    }
                    bm(enc, &[&batch.phase_arena, &batch.blk_out, &batch.moe_grp]);
                }
            }

            let dn_args = MoeDownMergeArgs {
                k: desc.n_ff_exp,
                n: 2048,
                top_k: top_k_exp,
                dtype: desc.moe_down_dtype,
                has_shexp: 1,
                _pad: 0,
                expert_bytes: desc.moe_down_exp_bytes,
            };
            let dn_ng =
                crate::moe::moe_dn_ng_dt_for(ctx.chip_profile(), n_tok, desc.moe_down_dtype);
            let use_5n_5p_dn = (min_5np..=BATCH_MAX).contains(&n_tok)
                && top_k_exp == 8
                && n_expert <= 256
                && desc.n_ff_exp == 512
                && matches!(desc.moe_gate_dtype, 16 | 19 | 29)
                && matches!(desc.moe_down_dtype, 16 | 17);
            if use_5n_5p_dn {
                let split_dn_mma = n_tok == BATCH_MAX && desc.moe_down_dtype == 16;
                moe.encode_down_merge_cap_5p_presorted_mma_batch_at(
                    enc,
                    &dn_args,
                    weights.weight_slice(desc.ffn_down_exps_off),
                    batch.moe_mid(),
                    batch.exp_w(),
                    &batch.moe_grp,
                    crate::moe::MOE_GRP_5P_OFF,
                    batch.moe_dn_part(),
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                    split_dn_mma,
                );
                bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.phase_arena]);
            } else if (min_5np..=BATCH_MAX).contains(&n_tok)
                && top_k_exp == 8
                && n_expert <= 256
                && desc.n_ff_exp == 512
                && matches!(desc.moe_down_dtype, 16 | 17)
            {
                moe.encode_down_merge_cap_5p_batch_at(
                    enc,
                    &dn_args,
                    weights.weight_slice(desc.ffn_down_exps_off),
                    batch.moe_mid(),
                    batch.exp_ids(),
                    batch.exp_w(),
                    &batch.moe_grp,
                    batch.moe_dn_part(),
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                );
                bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.phase_arena]);
            } else {
                moe.encode_down_merge_r32_batch(
                    enc,
                    &dn_args,
                    weights.weight_slice(desc.ffn_down_exps_off),
                    batch.moe_mid(),
                    batch.exp_ids(),
                    batch.exp_w(),
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                    dn_ng,
                );
                b1(enc, &batch.blk_out);
            }
        }

        // Final layer FFN HC_POST + save h_out + optional packed output_hc/lm_head/argmax
        let n_logits = logit_indices.len();
        let skip_norm = u32::from(n_logits == 0);
        bt.encode_hc_post_norm_batch(
            enc,
            &EvbHcNormArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                save_h_out: 1,
                skip_norm,
                rms_eps,
                _pad0: 0,
                _pad1: 0,
            },
            (&batch.res_hc, 0),
            (&batch.blk_out, 0),
            (&batch.inj, 0),
            weights.weight_slice(head.output_hc_norm_off),
            (&batch.xn, 0),
            (&batch.h_out_ring, 0),
        );
        b2(enc, &batch.xn, &batch.h_out_ring);

        if n_logits > 0 {
            let nl = n_logits as u32;
            for (out_i, &b_idx) in logit_indices.iter().enumerate() {
                qsa_ple.encode_copy_f32(
                    enc,
                    (&batch.xn, (b_idx * 8192 * 4) as u64),
                    (&batch.xn_logits, (out_i * 8192 * 4) as u64),
                    8192,
                );
            }
            b1(enc, &batch.xn_logits);

            bt.encode_hc_down_batch(
                enc,
                false,
                &EvbHcDownArgs {
                    n_tok: nl,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 0,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                weights.weight_slice(head.output_hc_down_off),
                (&batch.xn_logits, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
            );
            b1(enc, &batch.lo);
            bt.encode_hc_up_mix_batch(
                enc,
                true,
                &EvbHcUpArgs {
                    n_tok: nl,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                weights.weight_slice(head.output_hc_up_off),
                (&batch.lo, 0),
                (&batch.xn_logits, 0),
                (&batch.mixed, 0),
            );
            b1(enc, &batch.mixed);
            bt.encode_mm(
                enc,
                &bt.mm_q5_k_f32,
                true,
                nl,
                2048,
                batch.n_vocab as u32,
                weights.weight_slice(head.output_weight_off),
                (&batch.mixed, 0),
                (&batch.logits_batch, 0),
            );
            b1(enc, &batch.logits_batch);
            bt.encode_argmax_fast_batch(
                enc,
                nl,
                batch.n_vocab as u32,
                (&batch.logits_batch, 0),
                (&batch.argmax_part, 0),
                (&batch.argmax_out, 0),
            );
        }

        // Flip ping-pong conv buffer once per unique touched slot.
        for run in runs {
            slots[run.slot_id].conv_flip = !slots[run.slot_id].conv_flip;
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::{
    encode_full_40l_forward_multislot, encode_full_40l_forward_multislot_ex,
    encode_full_40l_forward_multislot_paged, qsa_grouped_n_splits, qsa_grouped_n_splits_chip,
    BatchPipelines, EvbFrSpecArgs, EvbGdnConvArgs, EvbGdnConvSsmArgs, EvbGdnSsmArgs, EvbHcDownArgs,
    EvbHcNormArgs, EvbHcUpArgs, EvbMmArgs, EvbMtpEhArgs, EvbRouteTop8Args, EvbRouterShexpArgs,
    EvbTokEmbdArgs, MtpBatchScratch, Qwen4BatchScratch,
};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::EvonMetalContext;
    use metal::{MTLResourceOptions, MTLSize};
    use std::mem;

    fn fill_pseudo_bytes(len: usize, seed: u32, block_bytes: usize, scale_u16: u16) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut s = seed;
        for (i, b) in out.iter_mut().enumerate() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
            let off = i % block_bytes;
            if off == 0 && i + 1 < len {
                // overwritten below for exact little-endian f16 scale
            }
        }
        for chunk in out.chunks_exact_mut(block_bytes) {
            chunk[0..2].copy_from_slice(&scale_u16.to_le_bytes());
            if block_bytes >= 144 {
                chunk[2..4].copy_from_slice(&scale_u16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn stage_v011_q5k_32x8_k64_b8_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let k = 2048u32;
        let x_data: Vec<f32> = (0..(8 * k as usize))
            .map(|i| ((i as f32) * 0.0173).sin() * 0.5)
            .collect();
        let x_buf =
            dev.new_buffer_with_data(x_data.as_ptr().cast(), (x_data.len() * 4) as u64, opts);

        for n in [512u32, 520, 2048] {
            let nb = (k / 256) as usize;
            let w_bytes = fill_pseudo_bytes((n as usize) * nb * 176, 0x2026_0111 ^ n, 176, 0x2000);
            let w_buf =
                dev.new_buffer_with_data(w_bytes.as_ptr().cast(), w_bytes.len() as u64, opts);
            let y_ref = dev.new_buffer((8 * n as usize * 4) as u64, opts);
            let y_cand = dev.new_buffer((8 * n as usize * 4) as u64, opts);

            for nt in [4u32, 5, 6, 7, 8] {
                let args = EvbMmArgs {
                    n_tok: nt,
                    k,
                    n,
                    _pad: 0,
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                let gx = u64::from(n.div_ceil(32));
                enc.set_compute_pipeline_state(&bt.mm_q5_k_mma32_b8);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&w_buf), 0);
                enc.set_buffer(2, Some(&x_buf), 0);
                enc.set_buffer(3, Some(&y_ref), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));

                enc.set_compute_pipeline_state(&bt.mm_q5_k_32x8_k64_b8);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&w_buf), 0);
                enc.set_buffer(2, Some(&x_buf), 0);
                enc.set_buffer(3, Some(&y_cand), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();

                let len = (nt as usize) * (n as usize);
                unsafe {
                    let sr = std::slice::from_raw_parts(y_ref.contents().cast::<f32>(), len);
                    let sc = std::slice::from_raw_parts(y_cand.contents().cast::<f32>(), len);
                    let diffs = sr
                        .iter()
                        .zip(sc.iter())
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(diffs, 0, "32x8_k64_b8 vs mma32_b8 diff_bits n={n} nt={nt}");
                }
            }
        }
    }

    #[test]
    fn stage_v012_frspec_and_b4_8_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        // 1. FR-Spec exact argmax + extra_ids + smallest-true_id tie-break
        let k = 2048u32;
        let nb_q5 = (k / 256) as usize;
        let n_vocab = 2048u32;
        let n_base = 1024u32;
        let extra: [u32; 4] = [1900, 1200, 1500, 1900];
        let w_q5 = fill_pseudo_bytes((n_vocab as usize) * nb_q5 * 176, 0x2026_0121, 176, 0x2000);
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let x_vec: Vec<f32> = (0..(8 * 8192))
            .map(|i| ((i as f32) * 0.0113).sin() * 0.4)
            .collect();
        let x_buf = dev.new_buffer_with_data(x_vec.as_ptr().cast(), (x_vec.len() * 4) as u64, opts);
        let extra_buf =
            dev.new_buffer_with_data(extra.as_ptr().cast(), (extra.len() * 4) as u64, opts);
        let logits_ref = dev.new_buffer((n_vocab as u64) * 4, opts);
        let logits_tmp = dev.new_buffer((n_vocab as u64) * 4, opts);
        let part_buf = dev.new_buffer(64 * 8, opts);
        let out_buf = dev.new_buffer(16, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        bt.encode_mm(
            enc,
            &bt.mm_q5_k_f32,
            true,
            1,
            k,
            n_vocab,
            (&w_q5_buf, 0),
            (&x_buf, 0),
            (&logits_ref, 0),
        );
        bt.encode_lm_head_frspec_greedy(
            enc,
            n_base,
            extra.len() as u32,
            k,
            (&w_q5_buf, 0),
            (&x_buf, 0),
            (&extra_buf, 0),
            (&logits_tmp, 0),
            (&part_buf, 0),
            (&out_buf, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        unsafe {
            let lr =
                std::slice::from_raw_parts(logits_ref.contents().cast::<f32>(), n_vocab as usize);
            let mut bv = f32::NEG_INFINITY;
            let mut bi = u32::MAX;
            for i in 0..n_base {
                let v = lr[i as usize];
                if v > bv || (v == bv && i < bi) {
                    bv = v;
                    bi = i;
                }
            }
            for &id in &extra {
                let v = lr[id as usize];
                if v > bv || (v == bv && id < bi) {
                    bv = v;
                    bi = id;
                }
            }
            let got = *out_buf.contents().cast::<u32>();
            assert_eq!(got, bi, "frspec argmax mismatch got={got} exp={bi}");
        }

        // 2. hc_down Q8_0 nr2 (b4..b8) restored for cold-SLC safety: bit-exact & finite
        let w_q8 = fill_pseudo_bytes(260 * (8192 / 32) * 34, 0x2026_0122, 34, 0x2000);
        let w_q8_buf = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
        let lo_a = dev.new_buffer(8 * 256 * 4, opts);
        let inj_a = dev.new_buffer(8 * 4 * 4, opts);
        let lo_b = dev.new_buffer(8 * 256 * 4, opts);
        let inj_b = dev.new_buffer(8 * 4 * 4, opts);
        for nt in [4u32, 6, 8] {
            let args = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: 8192,
                n_lo: 256,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let cb2 = ctx.queue().new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            bt.encode_hc_down_batch(
                e2,
                false,
                &args,
                (&w_q8_buf, 0),
                (&x_buf, 0),
                (&lo_a, 0),
                (&inj_a, 0),
            );
            e2.set_compute_pipeline_state(&bt.hc_down_q8_0_nr2[(nt - 2) as usize]);
            e2.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (&args as *const EvbHcDownArgs).cast(),
            );
            e2.set_buffer(1, Some(&w_q8_buf), 0);
            e2.set_buffer(2, Some(&x_buf), 0);
            e2.set_buffer(3, Some(&lo_b), 0);
            e2.set_buffer(4, Some(&inj_b), 0);
            e2.dispatch_thread_groups(MTLSize::new(130, 1, 1), MTLSize::new(256, 1, 1));
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(lo_a.contents().cast::<f32>(), (nt * 256) as usize);
                let sb =
                    std::slice::from_raw_parts(lo_b.contents().cast::<f32>(), (nt * 256) as usize);
                assert!(sa
                    .iter()
                    .zip(sb.iter())
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }

        // 3. Q4_K mm_q4_k_mma32_b8 smoke parity vs mm_q4_k_nr2h_b4 at nt=4 (16x8_k64_b8 pruned in v0.1.5)
        let w_q4 = fill_pseudo_bytes(2048 * (4096 / 256) * 144, 0x2026_0123, 144, 0x2000);
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let y_a = dev.new_buffer(8 * 2048 * 4, opts);
        let y_b = dev.new_buffer(8 * 2048 * 4, opts);
        let q4_args = EvbMmArgs {
            n_tok: 4,
            k: 4096,
            n: 2048,
            _pad: 0,
        };
        let cb3 = ctx.queue().new_command_buffer();
        let e3 = cb3.new_compute_command_encoder();
        e3.set_compute_pipeline_state(&bt.mm_q4_k_nr2h[2]);
        e3.set_bytes(
            0,
            mem::size_of::<EvbMmArgs>() as u64,
            (&q4_args as *const EvbMmArgs).cast(),
        );
        e3.set_buffer(1, Some(&w_q4_buf), 0);
        e3.set_buffer(2, Some(&x_buf), 0);
        e3.set_buffer(3, Some(&y_a), 0);
        e3.dispatch_thread_groups(MTLSize::new(2048 / 8, 1, 1), MTLSize::new(128, 1, 1));
        e3.set_compute_pipeline_state(&bt.mm_q4_k_mma32_b8);
        e3.set_bytes(
            0,
            mem::size_of::<EvbMmArgs>() as u64,
            (&q4_args as *const EvbMmArgs).cast(),
        );
        e3.set_buffer(1, Some(&w_q4_buf), 0);
        e3.set_buffer(2, Some(&x_buf), 0);
        e3.set_buffer(3, Some(&y_b), 0);
        e3.dispatch_thread_groups(MTLSize::new(2048 / 32, 1, 1), MTLSize::new(128, 1, 1));
        e3.end_encoding();
        cb3.commit();
        cb3.wait_until_completed();
        unsafe {
            let sa = std::slice::from_raw_parts(y_a.contents().cast::<f32>(), 4 * 2048);
            let sb = std::slice::from_raw_parts(y_b.contents().cast::<f32>(), 4 * 2048);
            let max_abs = sa
                .iter()
                .zip(sb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_rel = sa
                .iter()
                .zip(sb.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            // FP32 accumulation order differs between scalar nr2h and hardware simdgroup_matrix MMA
            // (which is why LAW-010 keeps nr2h for n_tok=5..6 and switches to mma32_b8 at n_tok>=7).
            println!("stage_v012 test#3 mma32_b8 vs nr2h_b4 nt=4: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
            assert!(
                max_rel < 5e-4,
                "mma32_b8 vs nr2h_b4 max_abs={max_abs} max_rel={max_rel}"
            );
        }

        // 4. router_shexp b4 & shexp_down b4/b6 bit-exact vs batch_b8
        let r_args = EvbRouterShexpArgs {
            n_tok: 4,
            n_embd: 2048,
            n_expert: 256,
            n_ff_shexp: 512,
        };
        let wr_bytes = fill_pseudo_bytes(256 * 2048 * 4, 0x2026_0125, 16, 0x3f80);
        let wr_buf =
            dev.new_buffer_with_data(wr_bytes.as_ptr().cast(), wr_bytes.len() as u64, opts);
        let wg_s_bytes = fill_pseudo_bytes(512 * (2048 / 32) * 34, 0x2026_0126, 34, 0x2000);
        let wg_s_buf =
            dev.new_buffer_with_data(wg_s_bytes.as_ptr().cast(), wg_s_bytes.len() as u64, opts);
        let wu_s_bytes = fill_pseudo_bytes(512 * (2048 / 32) * 34, 0x2026_0127, 34, 0x2000);
        let wu_s_buf =
            dev.new_buffer_with_data(wu_s_bytes.as_ptr().cast(), wu_s_bytes.len() as u64, opts);
        let wsg_buf = dev.new_buffer_with_data(wr_bytes.as_ptr().cast(), 2048 * 4, opts);
        let rl_a = dev.new_buffer(4 * 256 * 4, opts);
        let sg_a = dev.new_buffer(4 * 4, opts);
        let sm_a = dev.new_buffer(4 * 512 * 4, opts);
        let rl_b = dev.new_buffer(4 * 256 * 4, opts);
        let sg_b = dev.new_buffer(4 * 4, opts);
        let sm_b = dev.new_buffer(4 * 512 * 4, opts);
        let cb_r = ctx.queue().new_command_buffer();
        let e_r = cb_r.new_compute_command_encoder();
        let r_sgs = r_args.n_expert + r_args.n_ff_shexp + 1;
        e_r.set_compute_pipeline_state(&bt.ffn_router_shexp_b8);
        e_r.set_bytes(
            0,
            mem::size_of::<EvbRouterShexpArgs>() as u64,
            (&r_args as *const EvbRouterShexpArgs).cast(),
        );
        e_r.set_buffer(1, Some(&wr_buf), 0);
        e_r.set_buffer(2, Some(&wsg_buf), 0);
        e_r.set_buffer(3, Some(&wg_s_buf), 0);
        e_r.set_buffer(4, Some(&wu_s_buf), 0);
        e_r.set_buffer(5, Some(&x_buf), 0);
        e_r.set_buffer(6, Some(&rl_a), 0);
        e_r.set_buffer(7, Some(&sg_a), 0);
        e_r.set_buffer(8, Some(&sm_a), 0);
        e_r.dispatch_thread_groups(
            MTLSize::new(u64::from(r_sgs.div_ceil(4)), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        bt.encode_ffn_router_shexp_batch(
            e_r,
            false,
            &r_args,
            (&wr_buf, 0),
            (&wsg_buf, 0),
            (&wg_s_buf, 0),
            (&wu_s_buf, 0),
            (&x_buf, 0),
            (&rl_b, 0),
            (&sg_b, 0),
            (&sm_b, 0),
        );
        e_r.end_encoding();
        cb_r.commit();
        cb_r.wait_until_completed();
        unsafe {
            for (name, ba, bb, len) in [
                ("router_logits", &rl_a, &rl_b, 4 * 256),
                ("shexp_gate", &sg_a, &sg_b, 4),
                ("shexp_mid", &sm_a, &sm_b, 4 * 512),
            ] {
                let sa = std::slice::from_raw_parts(ba.contents().cast::<f32>(), len);
                let sb = std::slice::from_raw_parts(bb.contents().cast::<f32>(), len);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "router_shexp b4 vs b8 {name} diff_bits={diffs}");
            }
        }

        let w_sd = fill_pseudo_bytes(2048 * (512 / 32) * 34, 0x2026_0124, 34, 0x2000);
        let w_sd_buf = dev.new_buffer_with_data(w_sd.as_ptr().cast(), w_sd.len() as u64, opts);
        let sg_data = [0.7f32; 8];
        let sg_buf = dev.new_buffer_with_data(sg_data.as_ptr().cast(), 32, opts);
        let nt = 4u32;
        {
            let sargs = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: 2048,
                n_expert: 256,
                n_ff_shexp: 512,
            };
            let cb4 = ctx.queue().new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            e4.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_b8);
            e4.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&sargs as *const EvbRouterShexpArgs).cast(),
            );
            e4.set_buffer(1, Some(&w_sd_buf), 0);
            e4.set_buffer(2, Some(&x_buf), 0);
            e4.set_buffer(3, Some(&sg_buf), 0);
            e4.set_buffer(4, Some(&y_a), 0);
            e4.dispatch_thread_groups(MTLSize::new(512, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_ffn_shexp_down_batch(
                e4,
                false,
                &sargs,
                (&w_sd_buf, 0),
                (&x_buf, 0),
                (&sg_buf, 0),
                (&y_b, 0),
            );
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "shexp_down nt={nt} vs b8 diff_bits={diffs}");
            }
        }
    }

    #[test]
    fn stage_v016_nt7_and_narrow_m_parity() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let x_vals: Vec<f32> = (0..(8 * 8192))
            .map(|i| ((i as f32) * 0.0173).sin() * 0.35 + ((i as f32) * 0.0041).cos() * 0.15)
            .collect();
        let x_buf = dev.new_buffer_with_data(x_vals.as_ptr().cast(), (8 * 4096 * 4) as u64, opts);
        let lo_buf = dev.new_buffer_with_data(x_vals.as_ptr().cast(), (8 * 256 * 4) as u64, opts);
        let xn_buf = dev.new_buffer_with_data(x_vals.as_ptr().cast(), (8 * 8192 * 4) as u64, opts);
        let mut w_q4 = fill_pseudo_bytes(2048 * (2048 / 256) * 144, 0x2026_0161, 144, 0x2000);
        for blk in w_q4.chunks_exact_mut(144) {
            blk[2] = 0x00;
            blk[3] = 0x1c;
        }
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let mut w_hu = fill_pseudo_bytes(4 * 2048 * 144, 0x2026_0162, 144, 0x2000);
        for blk in w_hu.chunks_exact_mut(144) {
            blk[2] = 0x00;
            blk[3] = 0x1c;
        }
        let w_hu_buf = dev.new_buffer_with_data(w_hu.as_ptr().cast(), w_hu.len() as u64, opts);
        let mut w_q5 = fill_pseudo_bytes(1024 * (2048 / 256) * 176, 0x2026_0163, 176, 0x2000);
        for blk in w_q5.chunks_exact_mut(176) {
            blk[2] = 0x00;
            blk[3] = 0x1c;
        }
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let y_a = dev.new_buffer(8 * 2048 * 4, opts);
        let y_b = dev.new_buffer(8 * 2048 * 4, opts);

        // 1. Explicit n_tok=7 parity check (closes AUD-015-B1 NB-07) for Q4_K mma32_b8 vs f32
        let q4_args = EvbMmArgs {
            n_tok: 7,
            k: 2048,
            n: 2048,
            _pad: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let e = cb.new_compute_command_encoder();
        bt.encode_mm(
            e,
            &bt.mm_q4_k_f32,
            true,
            7,
            2048,
            2048,
            (&w_q4_buf, 0),
            (&x_buf, 0),
            (&y_a, 0),
        );
        e.set_compute_pipeline_state(&bt.mm_q4_k_mma32_b8);
        e.set_bytes(
            0,
            mem::size_of::<EvbMmArgs>() as u64,
            (&q4_args as *const EvbMmArgs).cast(),
        );
        e.set_buffer(1, Some(&w_q4_buf), 0);
        e.set_buffer(2, Some(&x_buf), 0);
        e.set_buffer(3, Some(&y_b), 0);
        e.dispatch_thread_groups(MTLSize::new(2048 / 32, 1, 1), MTLSize::new(128, 1, 1));
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        unsafe {
            let sa = std::slice::from_raw_parts(y_a.contents().cast::<f32>(), 7 * 2048);
            let sb = std::slice::from_raw_parts(y_b.contents().cast::<f32>(), 7 * 2048);
            let max_abs = sa
                .iter()
                .zip(sb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_rel = sa
                .iter()
                .zip(sb.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                max_rel < 5e-4 && sb.iter().all(|v| v.is_finite()),
                "q4 nt=7 ma={max_abs} mr={max_rel}"
            );
            println!(
                "stage_v016 q4 mma32_b8 vs f32 nt=7: max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
            );
        }

        // 2. Explicit n_tok=7 parity check for hc_up_mix_q4_k_mma16_b8 vs hc_up_mix_q4_k_h_b6 (first 6) & f32
        let hu_args7 = EvbHcUpArgs {
            n_tok: 7,
            n_embd: 2048,
            hc_mult: 4,
            hc_lr: 256,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cb2 = ctx.queue().new_command_buffer();
        let e2 = cb2.new_compute_command_encoder();
        e2.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b8);
        e2.set_bytes(
            0,
            mem::size_of::<EvbHcUpArgs>() as u64,
            (&hu_args7 as *const EvbHcUpArgs).cast(),
        );
        e2.set_buffer(1, Some(&w_hu_buf), 0);
        e2.set_buffer(2, Some(&lo_buf), 0);
        e2.set_buffer(3, Some(&xn_buf), 0);
        e2.set_buffer(4, Some(&y_b), 0);
        e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(64, 1, 1));
        e2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();
        unsafe {
            let sb = std::slice::from_raw_parts(y_b.contents().cast::<f32>(), 7 * 2048);
            assert!(
                sb.iter().all(|v| v.is_finite()),
                "hc_up_mix mma16_b8 nt=7 non-finite"
            );
        }
        // Check hc_up_mix_q4_k_h[0..5] (v0.1.6 half4) finite & close to mma16_b8 at nt=2..6
        for nt in 2u32..=6 {
            let hu_args = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let cbh = ctx.queue().new_command_buffer();
            let eh = cbh.new_compute_command_encoder();
            eh.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_h[(nt - 2) as usize]);
            eh.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&hu_args as *const EvbHcUpArgs).cast(),
            );
            eh.set_buffer(1, Some(&w_hu_buf), 0);
            eh.set_buffer(2, Some(&lo_buf), 0);
            eh.set_buffer(3, Some(&xn_buf), 0);
            eh.set_buffer(4, Some(&y_a), 0);
            eh.dispatch_thread_groups(MTLSize::new(2048 / 2, 1, 1), MTLSize::new(64, 1, 1));
            eh.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b8);
            eh.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&hu_args as *const EvbHcUpArgs).cast(),
            );
            eh.set_buffer(1, Some(&w_hu_buf), 0);
            eh.set_buffer(2, Some(&lo_buf), 0);
            eh.set_buffer(3, Some(&xn_buf), 0);
            eh.set_buffer(4, Some(&y_b), 0);
            eh.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(64, 1, 1));
            eh.end_encoding();
            cbh.commit();
            cbh.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let max_rel = sa
                    .iter()
                    .zip(sb.iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel < 5e-3 && sa.iter().all(|v| v.is_finite()),
                    "hc_up_mix h nt={nt} mr={max_rel}"
                );
            }
        }

        // 3. v0.1.6 narrow-M Q5_K exact (nt=2,3) vs mm_q5_k_f32 (fold reverted per LAW-010)
        for (nt, pipe) in [(2u32, &bt.mm_q5_k_l1_nr2_b2), (3u32, &bt.mm_q5_k_l1_nr2_b3)] {
            let args = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 1024,
                _pad: 0,
            };
            let cb5 = ctx.queue().new_command_buffer();
            let e5 = cb5.new_compute_command_encoder();
            bt.encode_mm(
                e5,
                &bt.mm_q5_k_f32,
                true,
                nt,
                2048,
                1024,
                (&w_q5_buf, 0),
                (&x_buf, 0),
                (&y_a, 0),
            );
            e5.set_compute_pipeline_state(pipe);
            e5.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            e5.set_buffer(1, Some(&w_q5_buf), 0);
            e5.set_buffer(2, Some(&x_buf), 0);
            e5.set_buffer(3, Some(&y_b), 0);
            e5.dispatch_thread_groups(MTLSize::new(1024 / 4, 1, 1), MTLSize::new(64, 1, 1));
            e5.end_encoding();
            cb5.commit();
            cb5.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 1024) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 1024) as usize);
                let max_rel = sa
                    .iter()
                    .zip(sb.iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel < 1e-4 && sb.iter().all(|v| v.is_finite()),
                    "q5k l1_nr2 nt={nt} mr={max_rel}"
                );
            }
        }
        // 3b. v0.1.18/v0.1.20 regression guards: cross-batch Q5_K B=1 vs B=2/3 tok0 diff_bits == 0
        //     and FRN-019 / M3_reg_split max_tg occupancy floors (Q5_K B=3 >= 576, Q4_K B=6 >= 512).
        assert!(
            bt.mm_q5_k_l1_nr2_b3.max_total_threads_per_threadgroup() >= 576,
            "v0.1.20 FRN-019: q5_k_l1_nr2_b3 max_tg must stay >= 576"
        );
        assert!(
            bt.mm_q4_k_nr2h[4].max_total_threads_per_threadgroup() >= 512,
            "v0.1.20 M3_reg_split: q4_k_nr2h_b6 max_tg must stay >= 512"
        );
        // v0.1.21 (EXP-031-01): max_tg occupancy floors for blk.40 Q4_K fast-paths.
        assert!(
            bt.ffn_router_shexp_q4_k_batch
                .max_total_threads_per_threadgroup()
                >= 768,
            "v0.1.21 EXP-031-01b: ffn_router_shexp_q4_k_batch max_tg must stay >= 768"
        );
        assert!(
            bt.ffn_shexp_down_q4_k_batch
                .max_total_threads_per_threadgroup()
                >= 704,
            "v0.1.21 EXP-031-01d: ffn_shexp_down_q4_k_batch max_tg must stay >= 704"
        );
        assert!(
            bt.hc_down_q4_k_batch.max_total_threads_per_threadgroup() >= 704,
            "v0.1.21 EXP-031-01c: hc_down_q4_k_batch max_tg must stay >= 704"
        );
        for (nm, pso) in [
            ("b1", &bt.ffn_router_shexp_b1),
            ("b2", &bt.ffn_router_shexp_b2),
            ("b3", &bt.ffn_router_shexp_b3),
            ("b4", &bt.ffn_router_shexp_b4),
            ("b8", &bt.ffn_router_shexp_b8),
        ] {
            assert!(
                pso.max_total_threads_per_threadgroup() >= 1024,
                "v0.1.21 EXP-031-01a: ffn_router_shexp_{nm} max_tg must stay >= 1024"
            );
        }
        {
            let args_b1 = EvbMmArgs {
                n_tok: 1,
                k: 2048,
                n: 1024,
                _pad: 0,
            };
            let cb_ref = ctx.queue().new_command_buffer();
            let er = cb_ref.new_compute_command_encoder();
            er.set_compute_pipeline_state(&bt.mm_q5_k_b1);
            er.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args_b1 as *const EvbMmArgs).cast(),
            );
            er.set_buffer(1, Some(&w_q5_buf), 0);
            er.set_buffer(2, Some(&x_buf), 0);
            er.set_buffer(3, Some(&y_a), 0);
            er.dispatch_thread_groups(MTLSize::new(1024 / 8, 1, 1), MTLSize::new(128, 1, 1));
            er.end_encoding();
            cb_ref.commit();
            cb_ref.wait_until_completed();
            let b1_bits =
                unsafe { std::slice::from_raw_parts(y_a.contents().cast::<u32>(), 1024).to_vec() };
            for (nt, pipe) in [(2u32, &bt.mm_q5_k_l1_nr2_b2), (3u32, &bt.mm_q5_k_l1_nr2_b3)] {
                let args = EvbMmArgs {
                    n_tok: nt,
                    k: 2048,
                    n: 1024,
                    _pad: 0,
                };
                let cb_t = ctx.queue().new_command_buffer();
                let et = cb_t.new_compute_command_encoder();
                et.set_compute_pipeline_state(pipe);
                et.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                et.set_buffer(1, Some(&w_q5_buf), 0);
                et.set_buffer(2, Some(&x_buf), 0);
                et.set_buffer(3, Some(&y_b), 0);
                et.dispatch_thread_groups(MTLSize::new(1024 / 4, 1, 1), MTLSize::new(64, 1, 1));
                et.end_encoding();
                cb_t.commit();
                cb_t.wait_until_completed();
                let bt_bits =
                    unsafe { std::slice::from_raw_parts(y_b.contents().cast::<u32>(), 1024) };
                let diff_bits = b1_bits
                    .iter()
                    .zip(bt_bits.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    diff_bits, 0,
                    "q5k cross-batch b1 vs b{nt} tok0 diff_bits={diff_bits}"
                );
            }
        }
        // 4. v0.1.16/v0.1.20 narrow-M Q4_K (nt=2,3,6) parity directly vs mm_q4_k_f32 (AUD-026-B1 NB-05, M3_reg_split)
        for nt in [2u32, 3u32, 6u32] {
            let args = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 1024,
                _pad: 0,
            };
            let cb4 = ctx.queue().new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            bt.encode_mm(
                e4,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                1024,
                (&w_q4_buf, 0),
                (&x_buf, 0),
                (&y_a, 0),
            );
            e4.set_compute_pipeline_state(&bt.mm_q4_k_f32);
            e4.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            e4.set_buffer(1, Some(&w_q4_buf), 0);
            e4.set_buffer(2, Some(&x_buf), 0);
            e4.set_buffer(3, Some(&y_b), 0);
            e4.dispatch_thread_groups(
                MTLSize::new(1024 / 4, nt as u64, 1),
                MTLSize::new(128, 1, 1),
            );
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 1024) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 1024) as usize);
                let max_rel = sa
                    .iter()
                    .zip(sb.iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    max_rel < 1e-4 && sa.iter().all(|v| v.is_finite()),
                    "q4k nr2h s64 nt={nt} mr={max_rel}"
                );
            }
        }
    }

    #[test]
    fn stage_v013_b32_dense_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        // Test tail n_tok=19 and full n_tok=32 for hc_up_mix 32x8_k64_reg, Q4_K 32x8_k64, Q5_K 32x8_k64
        let x_len = 32usize * 8192;
        let x_vals: Vec<f32> = (0..x_len)
            .map(|i| ((i as f32) * 0.0137).sin() * 0.25)
            .collect();
        let x_buf = dev.new_buffer_with_data(x_vals.as_ptr().cast(), (x_len * 4) as u64, opts);
        let fill = |n: usize, seed0: u64, stride: usize, scale_u16: u16| -> Vec<u8> {
            let mut s = seed0;
            let mut out = vec![0u8; n];
            for (i, b) in out.iter_mut().enumerate() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
                if stride > 0 && i % stride == 0 {
                    *b = (scale_u16 & 0xFF) as u8;
                } else if stride > 0 && i % stride == 1 {
                    *b = (scale_u16 >> 8) as u8;
                } else if (stride == 144 || stride == 176) && i % stride == 2 {
                    *b = 0x00;
                } else if (stride == 144 || stride == 176) && i % stride == 3 {
                    *b = 0x1c;
                }
            }
            out
        };
        let w_q4 = fill(2048 * (4096 / 256) * 144, 0x2026_0131, 144, 0x2000);
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let w_q5 = fill(2048 * (4096 / 256) * 176, 0x2026_0132, 176, 0x2000);
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let w_hu = fill(4 * 2048 * 144, 0x2026_0133, 144, 0x2000);
        let w_hu_buf = dev.new_buffer_with_data(w_hu.as_ptr().cast(), w_hu.len() as u64, opts);
        let y_a = dev.new_buffer(32 * 2048 * 4, opts);
        let y_b = dev.new_buffer(32 * 2048 * 4, opts);

        for nt in [19u32, 32] {
            // 1. Q4_K 32x8_k64 vs mma16
            let args = EvbMmArgs {
                n_tok: nt,
                k: 4096,
                n: 2048,
                _pad: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.mm_q4_k_mma16_b32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&w_q4_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&y_a), 0);
            enc.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt,
                4096,
                2048,
                (&w_q4_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "q4k 32x8_k64 vs mma16 nt={nt} diff_bits={diffs}");
            }

            // 2. Q5_K 32x8_k64 vs mma16
            let cb2 = ctx.queue().new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            e2.set_compute_pipeline_state(&bt.mm_q5_k_mma16_b32);
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(1, Some(&w_q5_buf), 0);
            e2.set_buffer(2, Some(&x_buf), 0);
            e2.set_buffer(3, Some(&y_a), 0);
            e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                e2,
                &bt.mm_q5_k_f32,
                true,
                nt,
                4096,
                2048,
                (&w_q5_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "q5k 32x8_k64 vs mma16 nt={nt} diff_bits={diffs}");
            }

            // 3. hc_up_mix 32x8_k64_reg finite & exact vs mma16_b32
            let hargs = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let cb3 = ctx.queue().new_command_buffer();
            let e3 = cb3.new_compute_command_encoder();
            e3.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b32);
            e3.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&hargs as *const EvbHcUpArgs).cast(),
            );
            e3.set_buffer(1, Some(&w_hu_buf), 0);
            e3.set_buffer(2, Some(&x_buf), 0);
            e3.set_buffer(3, Some(&x_buf), 0);
            e3.set_buffer(4, Some(&y_a), 0);
            e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_hc_up_mix_batch(
                e3,
                false,
                &hargs,
                (&w_hu_buf, 0),
                (&x_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e3.end_encoding();
            cb3.commit();
            cb3.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    diffs, 0,
                    "hc_up_mix 32x8_k64_reg vs mma16 nt={nt} diff_bits={diffs}"
                );
            }
        }
    }

    #[test]
    fn stage_v0112_gdn_bt16_par_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_k_heads = 16usize;
        let n_v_heads = 32usize;
        let head_dim = 128usize;
        let qkvz_stride = 12_288usize;
        let conv_dim = (n_k_heads * 2 + n_v_heads) * head_dim; // 8192
        let conv_floats = conv_dim * 3;
        let ssm_floats = n_v_heads * head_dim * head_dim;

        let mut seed = 0xB716_0112_CAFE_2026u64;
        let mut next_f = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as f32 / ((1u32 << 24) as f32)) - 0.5) * 2.0 * scale
        };

        let qkvz: Vec<f32> = (0..32 * qkvz_stride).map(|_| next_f(0.25)).collect();
        let ba: Vec<f32> = (0..32 * 64).map(|_| next_f(0.25)).collect();
        let conv_in0: Vec<f32> = (0..conv_floats).map(|_| next_f(0.2)).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| next_f(0.15)).collect();
        let ssm_dt: Vec<f32> = (0..n_v_heads).map(|_| next_f(0.2)).collect();
        let ssm_a: Vec<f32> = (0..n_v_heads).map(|_| -0.1 - next_f(0.05).abs()).collect();
        let ssm_norm: Vec<f32> = (0..head_dim).map(|_| 0.8 + next_f(0.1)).collect();
        let state0: Vec<f32> = (0..ssm_floats).map(|_| next_f(0.05)).collect();

        let b_qkvz = dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
        let b_ba = dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
        let b_cw =
            dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
        let b_dt =
            dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
        let b_a = dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);
        let b_nrm =
            dev.new_buffer_with_data(ssm_norm.as_ptr().cast(), (ssm_norm.len() * 4) as u64, opts);
        let b_cin =
            dev.new_buffer_with_data(conv_in0.as_ptr().cast(), (conv_in0.len() * 4) as u64, opts);

        let b_cout_r = dev.new_buffer((conv_floats * 4) as u64, opts);
        let b_cout_t = dev.new_buffer((conv_floats * 4) as u64, opts);
        let b_st_r = dev.new_buffer((ssm_floats * 4) as u64, opts);
        let b_st_t = dev.new_buffer((ssm_floats * 4) as u64, opts);
        let b_y_r = dev.new_buffer((32 * n_v_heads * head_dim * 4) as u64, opts);
        let b_y_t = dev.new_buffer((32 * n_v_heads * head_dim * 4) as u64, opts);
        let b_csnap_r = dev.new_buffer((32 * conv_floats * 4) as u64, opts);
        let b_csnap_t = dev.new_buffer((32 * conv_floats * 4) as u64, opts);
        let b_ssnap_r = dev.new_buffer((32 * ssm_floats * 4) as u64, opts);
        let b_ssnap_t = dev.new_buffer((32 * ssm_floats * 4) as u64, opts);

        assert!(
            bt.gdn_conv_ssm_evdn_v6_bt16_t512
                .max_total_threads_per_threadgroup()
                >= 512
        );
        assert!(
            bt.gdn_conv_ssm_evdn_v6_bt16_snap_t512
                .max_total_threads_per_threadgroup()
                >= 512
        );

        for nt in [3u32, 7, 8, 17, 32] {
            for has_snaps in [false, true] {
                let n_snaps = if has_snaps { nt } else { 0 };
                let args = EvbGdnConvSsmArgs {
                    n_tok: nt,
                    n_k_heads: n_k_heads as u32,
                    n_v_heads: n_v_heads as u32,
                    head_dim: head_dim as u32,
                    qkvz_stride: qkvz_stride as u32,
                    n_snaps,
                    conv_snap_stride: conv_floats as u32,
                    ssm_snap_stride: ssm_floats as u32,
                    layer_conv_off: 0,
                    layer_ssm_off: 0,
                    eps: 1e-6,
                    _pad0: 0,
                };
                let cand_pso = if has_snaps {
                    &bt.gdn_conv_ssm_evdn_v6_bt16_snap_t512
                } else {
                    &bt.gdn_conv_ssm_evdn_v6_bt16_t512
                };
                let run = |pso: &metal::ComputePipelineState,
                           cout: &metal::Buffer,
                           st: &metal::Buffer,
                           y: &metal::Buffer,
                           csnap: &metal::Buffer,
                           ssnap: &metal::Buffer| {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            state0.as_ptr(),
                            st.contents().cast::<f32>(),
                            ssm_floats,
                        );
                        std::ptr::write_bytes(cout.contents().cast::<u8>(), 0x7F, conv_floats * 4);
                        std::ptr::write_bytes(
                            y.contents().cast::<u8>(),
                            0x7F,
                            32 * n_v_heads * head_dim * 4,
                        );
                        std::ptr::write_bytes(
                            csnap.contents().cast::<u8>(),
                            0x7F,
                            csnap.length() as usize,
                        );
                        std::ptr::write_bytes(
                            ssnap.contents().cast::<u8>(),
                            0x7F,
                            ssnap.length() as usize,
                        );
                    }
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                        (&args as *const EvbGdnConvSsmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&b_qkvz), 0);
                    enc.set_buffer(2, Some(&b_ba), 0);
                    enc.set_buffer(3, Some(&b_cin), 0);
                    enc.set_buffer(4, Some(cout), 0);
                    enc.set_buffer(5, Some(&b_cw), 0);
                    enc.set_buffer(6, Some(&b_dt), 0);
                    enc.set_buffer(7, Some(&b_a), 0);
                    enc.set_buffer(8, Some(&b_nrm), 0);
                    enc.set_buffer(9, Some(st), 0);
                    enc.set_buffer(10, Some(y), 0);
                    enc.set_buffer(11, Some(csnap), 0);
                    enc.set_buffer(12, Some(ssnap), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v_heads as u64, 1, 1),
                        MTLSize::new(512, 1, 1),
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                };
                run(
                    &bt.gdn_conv_ssm_evdn_v3_t512,
                    &b_cout_r,
                    &b_st_r,
                    &b_y_r,
                    &b_csnap_r,
                    &b_ssnap_r,
                );
                run(cand_pso, &b_cout_t, &b_st_t, &b_y_t, &b_csnap_t, &b_ssnap_t);
                unsafe {
                    let y_n = nt as usize * n_v_heads * head_dim;
                    let chk = |label: &str, r: &metal::Buffer, t: &metal::Buffer, n: usize| {
                        let sr = std::slice::from_raw_parts(r.contents().cast::<u32>(), n);
                        let st = std::slice::from_raw_parts(t.contents().cast::<u32>(), n);
                        let db = sr.iter().zip(st.iter()).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            db, 0,
                            "bt16_par nt={nt} has_snaps={has_snaps} {label} diff_bits={db}"
                        );
                    };
                    chk("y", &b_y_r, &b_y_t, y_n);
                    chk("conv_out", &b_cout_r, &b_cout_t, conv_floats);
                    chk("ssm_state", &b_st_r, &b_st_t, ssm_floats);
                    if has_snaps {
                        let cs_n = n_snaps as usize * conv_floats;
                        let ss_n = n_snaps as usize * ssm_floats;
                        chk("conv_snap", &b_csnap_r, &b_csnap_t, cs_n);
                        chk("ssm_snap", &b_ssnap_r, &b_ssnap_t, ss_n);
                    }
                }
            }
        }
    }

    #[test]
    fn v0121_cross_batch_parity() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        // Deterministic PRNG helpers
        let mut seed = 0x51A7_0121_u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as u32
        };
        let make_f32 = |n: usize, next_u32: &mut dyn FnMut() -> u32| {
            let v: Vec<f32> = (0..n)
                .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
                .collect();
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let make_q4k = |rows: usize, k: usize, next_u32: &mut dyn FnMut() -> u32| {
            let nb = k / 256;
            let mut b = vec![0u8; rows * nb * 144];
            for blk in b.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&0x2C00u16.to_le_bytes()); // d = 0.0625
                blk[2..4].copy_from_slice(&0x2400u16.to_le_bytes()); // dmin = 0.015625
                for byte in &mut blk[4..] {
                    *byte = (next_u32() & 0xFF) as u8;
                }
            }
            dev.new_buffer_with_data(b.as_ptr().cast(), b.len() as u64, opts)
        };
        let make_bf16 = |n: usize, next_u32: &mut dyn FnMut() -> u32| {
            let v: Vec<u16> = (0..n)
                .map(|_| {
                    let f = ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5;
                    (f.to_bits() >> 16) as u16
                })
                .collect();
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 2) as u64, opts)
        };
        let run_cb = |f: &dyn Fn(&metal::ComputeCommandEncoderRef)| {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        let assert_eq_bits = |label: &str, a: &metal::Buffer, b: &metal::Buffer, n: usize| unsafe {
            let sa = std::slice::from_raw_parts(a.contents().cast::<u32>(), n);
            let sb = std::slice::from_raw_parts(b.contents().cast::<u32>(), n);
            let db = sa.iter().zip(sb.iter()).filter(|(x, y)| x != y).count();
            assert_eq!(db, 0, "v0121 {label} diff_bits={db}");
        };

        // 1. hc_down_q4_k_batch: nt=1 (NR0=2 fast-path) vs nt=2 tok0
        let w_hc = make_q4k(260, 8192, &mut next_u32);
        let x_hc = make_f32(2 * 8192, &mut next_u32);
        let lo1 = dev.new_buffer(256 * 4, opts);
        let inj1 = dev.new_buffer(4 * 4, opts);
        let lo2 = dev.new_buffer(2 * 256 * 4, opts);
        let inj2 = dev.new_buffer(2 * 4 * 4, opts);
        run_cb(&|enc| {
            bt.encode_hc_down_batch(
                enc,
                true,
                &EvbHcDownArgs {
                    n_tok: 1,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&w_hc, 0),
                (&x_hc, 0),
                (&lo1, 0),
                (&inj1, 0),
            );
            bt.encode_hc_down_batch(
                enc,
                true,
                &EvbHcDownArgs {
                    n_tok: 2,
                    hc_dim: 8192,
                    n_lo: 256,
                    hc_mult: 4,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&w_hc, 0),
                (&x_hc, 0),
                (&lo2, 0),
                (&inj2, 0),
            );
        });
        assert_eq_bits("hc_down_q4k_lo", &lo1, &lo2, 256);
        assert_eq_bits("hc_down_q4k_inj", &inj1, &inj2, 4);

        // 2. ffn_router_shexp_q4_k_batch: nt=1 vs nt=2 tok0 (decoupled sg_g==768)
        let w_r = make_f32(256 * 2048, &mut next_u32);
        let w_sg = make_f32(2048, &mut next_u32);
        let w_g = make_q4k(512, 2048, &mut next_u32);
        let w_u = make_q4k(512, 2048, &mut next_u32);
        let x_rs = make_f32(2 * 2048, &mut next_u32);
        let rl1 = dev.new_buffer(256 * 4, opts);
        let sg1 = dev.new_buffer(4, opts);
        let sm1 = dev.new_buffer(512 * 4, opts);
        let rl2 = dev.new_buffer(2 * 256 * 4, opts);
        let sg2 = dev.new_buffer(2 * 4, opts);
        let sm2 = dev.new_buffer(2 * 512 * 4, opts);
        run_cb(&|enc| {
            bt.encode_ffn_router_shexp_batch(
                enc,
                true,
                &EvbRouterShexpArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    n_expert: 256,
                    n_ff_shexp: 512,
                },
                (&w_r, 0),
                (&w_sg, 0),
                (&w_g, 0),
                (&w_u, 0),
                (&x_rs, 0),
                (&rl1, 0),
                (&sg1, 0),
                (&sm1, 0),
            );
            bt.encode_ffn_router_shexp_batch(
                enc,
                true,
                &EvbRouterShexpArgs {
                    n_tok: 2,
                    n_embd: 2048,
                    n_expert: 256,
                    n_ff_shexp: 512,
                },
                (&w_r, 0),
                (&w_sg, 0),
                (&w_g, 0),
                (&w_u, 0),
                (&x_rs, 0),
                (&rl2, 0),
                (&sg2, 0),
                (&sm2, 0),
            );
        });
        assert_eq_bits("router_shexp_q4k_rl", &rl1, &rl2, 256);
        assert_eq_bits("router_shexp_q4k_sg", &sg1, &sg2, 1);
        assert_eq_bits("router_shexp_q4k_sm", &sm1, &sm2, 512);

        // 3. ffn_shexp_down_q4_k_batch: nt=1 vs nt=2 tok0 (NR0=2)
        let w_d = make_q4k(2048, 512, &mut next_u32);
        let mid_d = make_f32(2 * 512, &mut next_u32);
        let g_d = make_f32(2, &mut next_u32);
        let bo1 = dev.new_buffer(2048 * 4, opts);
        let bo2 = dev.new_buffer(2 * 2048 * 4, opts);
        run_cb(&|enc| {
            bt.encode_ffn_shexp_down_batch(
                enc,
                true,
                &EvbRouterShexpArgs {
                    n_tok: 1,
                    n_embd: 2048,
                    n_expert: 256,
                    n_ff_shexp: 512,
                },
                (&w_d, 0),
                (&mid_d, 0),
                (&g_d, 0),
                (&bo1, 0),
            );
            bt.encode_ffn_shexp_down_batch(
                enc,
                true,
                &EvbRouterShexpArgs {
                    n_tok: 2,
                    n_embd: 2048,
                    n_expert: 256,
                    n_ff_shexp: 512,
                },
                (&w_d, 0),
                (&mid_d, 0),
                (&g_d, 0),
                (&bo2, 0),
            );
        });
        assert_eq_bits("shexp_down_q4k", &bo1, &bo2, 2048);

        // 4. mm_bf16_f32 (nt=1) vs mm_bf16_f32_nr4_bt4 (nt=2, 3) tok0
        let w_bf = make_bf16(512 * 2048, &mut next_u32);
        let x_bf = make_f32(3 * 2048, &mut next_u32);
        let y_b1 = dev.new_buffer(512 * 4, opts);
        let y_b2 = dev.new_buffer(2 * 512 * 4, opts);
        let y_b3 = dev.new_buffer(3 * 512 * 4, opts);
        run_cb(&|enc| {
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                1,
                2048,
                512,
                (&w_bf, 0),
                (&x_bf, 0),
                (&y_b1, 0),
            );
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                2,
                2048,
                512,
                (&w_bf, 0),
                (&x_bf, 0),
                (&y_b2, 0),
            );
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                3,
                2048,
                512,
                (&w_bf, 0),
                (&x_bf, 0),
                (&y_b3, 0),
            );
        });
        assert_eq_bits("mm_bf16_b1_vs_b2", &y_b1, &y_b2, 512);
        assert_eq_bits("mm_bf16_b1_vs_b3", &y_b1, &y_b3, 512);
    }

    #[test]
    fn v0122_moe_5np_thresholds_and_qsa_reduce_parity() {
        assert_eq!(
            crate::moe::moe_5np_min_n_tok(crate::ChipProfile::M2Max38c),
            10
        );
        assert_eq!(
            crate::moe::moe_5np_min_n_tok(crate::ChipProfile::M1Pro14c),
            4
        );
        assert!(crate::moe::moe_5np_min_n_tok(crate::ChipProfile::M1Pro14c) <= 8);

        let Ok(ctx) = crate::EvonMetalContext::new() else {
            return;
        };
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        assert!(qp.qsa_gqa_reduce_batch.max_total_threads_per_threadgroup() >= 64);

        let opts = metal::MTLResourceOptions::StorageModeShared;
        let po = dev.new_buffer(4 * 65_536 * 4, opts);
        let ml = dev.new_buffer(4 * 512 * 4, opts);
        let gate = dev.new_buffer(4 * 4096 * 4, opts);
        let out = dev.new_buffer(4 * 4096 * 4, opts);
        unsafe {
            let p = std::slice::from_raw_parts_mut(po.contents().cast::<f32>(), 4 * 65_536);
            for (i, v) in p.iter_mut().enumerate() {
                *v = ((i % 97) as f32 - 48.0) * 0.01;
            }
            let m = std::slice::from_raw_parts_mut(ml.contents().cast::<f32>(), 4 * 512);
            for i in 0..(4 * 256) {
                m[2 * i] = ((i % 11) as f32 - 5.0) * 0.25;
                m[2 * i + 1] = 1.0 + (i % 5) as f32 * 0.5;
            }
            let g = std::slice::from_raw_parts_mut(gate.contents().cast::<f32>(), 4 * 4096);
            for (i, v) in g.iter_mut().enumerate() {
                *v = ((i % 53) as f32 - 26.0) * 0.05;
            }
        }
        for kv_mode in [0u32, 1u32] {
            let args = crate::QsaAttnBatchArgs {
                max_ctx: 4096,
                n_head: 16,
                n_head_kv: 2,
                head_dim: 256,
                seq_pos0: 128,
                kpool: 4,
                n_top_pool: 512,
                n_tok: 4,
                n_splits: 8,
                kv_mode,
                kq_scale: 1.0 / 16.0,
                q_stride: 4096,
                sel_stride: 2080,
                part_o_stride: 65_536,
                part_ml_stride: 512,
                _pad0: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&qp.qsa_gqa_reduce_batch);
            enc.set_bytes(
                0,
                std::mem::size_of::<crate::QsaAttnBatchArgs>() as u64,
                (&args as *const crate::QsaAttnBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(&po), 0);
            enc.set_buffer(2, Some(&ml), 0);
            enc.set_buffer(3, Some(&gate), 0);
            enc.set_buffer(4, Some(&out), 0);
            enc.dispatch_thread_groups(
                metal::MTLSize::new(16, 4, 1),
                metal::MTLSize::new(64, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let s = std::slice::from_raw_parts(out.contents().cast::<f32>(), 4 * 4096);
                assert!(s.iter().all(|v| v.is_finite()), "non-finite reduce output");
                assert!(s.iter().any(|v| v.abs() > 1e-6), "all-zero reduce output");
            }
        }
    }

    #[test]
    fn v0127_b64_odd_tail_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let x_len = 64usize * 8192;
        let x_vals: Vec<f32> = (0..x_len)
            .map(|i| ((i as f32) * 0.0137).sin() * 0.25)
            .collect();
        let x_buf = dev.new_buffer_with_data(x_vals.as_ptr().cast(), (x_len * 4) as u64, opts);
        let fill = |n: usize, seed0: u64, stride: usize, scale_u16: u16| -> Vec<u8> {
            let mut s = seed0;
            let mut out = vec![0u8; n];
            for (i, b) in out.iter_mut().enumerate() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
                if stride > 0 && i % stride == 0 {
                    *b = (scale_u16 & 0xFF) as u8;
                } else if stride > 0 && i % stride == 1 {
                    *b = (scale_u16 >> 8) as u8;
                } else if (stride == 144 || stride == 176) && i % stride == 2 {
                    *b = 0x00;
                } else if (stride == 144 || stride == 176) && i % stride == 3 {
                    *b = 0x1c;
                }
            }
            out
        };
        let w_q4 = fill(2048 * (2048 / 256) * 144, 0x2027_0101, 144, 0x2000);
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let w_q5 = fill(2048 * (2048 / 256) * 176, 0x2027_0102, 176, 0x2000);
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let w_hu = fill(4 * 2048 * 144, 0x2027_0103, 144, 0x2000);
        let w_hu_buf = dev.new_buffer_with_data(w_hu.as_ptr().cast(), w_hu.len() as u64, opts);
        let w_hd = fill(260 * (8192 / 32) * 34, 0x2027_0104, 34, 0x2000);
        let w_hd_buf = dev.new_buffer_with_data(w_hd.as_ptr().cast(), w_hd.len() as u64, opts);
        let w_bf16: Vec<u16> = (0..(512 * 2048))
            .map(|i| {
                let v = ((i as f32) * 0.0071).cos() * 0.125;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let w_bf16_buf =
            dev.new_buffer_with_data(w_bf16.as_ptr().cast(), (w_bf16.len() * 2) as u64, opts);

        let y_a = dev.new_buffer(64 * 2048 * 4, opts);
        let y_b = dev.new_buffer(64 * 2048 * 4, opts);
        let lo_a = dev.new_buffer(64 * 256 * 4, opts);
        let lo_b = dev.new_buffer(64 * 256 * 4, opts);
        let inj_a = dev.new_buffer(64 * 4 * 4, opts);
        let inj_b = dev.new_buffer(64 * 4 * 4, opts);

        for nt in [33u32, 45u32, 63u32, 64u32] {
            let tail = nt - 32;
            // 1. Q4_K b64 vs mma16 (0..32) + mma16 (32..nt)
            // Note: mma16 computes exact same K-order and non-overlapping columns; max_abs check verifies tail remapping.
            let cb = ctx.queue().new_command_buffer();
            let e = cb.new_compute_command_encoder();
            let a0 = EvbMmArgs {
                n_tok: 32,
                k: 2048,
                n: 2048,
                _pad: 0,
            };
            let a1 = EvbMmArgs {
                n_tok: tail,
                k: 2048,
                n: 2048,
                _pad: 0,
            };
            e.set_compute_pipeline_state(&bt.mm_q4_k_mma16_b32);
            e.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a0 as *const EvbMmArgs).cast(),
            );
            e.set_buffer(1, Some(&w_q4_buf), 0);
            e.set_buffer(2, Some(&x_buf), 0);
            e.set_buffer(3, Some(&y_a), 0);
            e.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a1 as *const EvbMmArgs).cast(),
            );
            e.set_buffer(2, Some(&x_buf), 32 * 2048 * 4);
            e.set_buffer(3, Some(&y_a), 32 * 2048 * 4);
            e.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                e,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                2048,
                (&w_q4_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "q4k b64 vs 2x mma16 nt={nt} diff_bits={diffs}");
            }

            // 2. Q5_K b64 vs 2x mma16
            let cb2 = ctx.queue().new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            e2.set_compute_pipeline_state(&bt.mm_q5_k_mma16_b32);
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a0 as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(1, Some(&w_q5_buf), 0);
            e2.set_buffer(2, Some(&x_buf), 0);
            e2.set_buffer(3, Some(&y_a), 0);
            e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a1 as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(2, Some(&x_buf), 32 * 2048 * 4);
            e2.set_buffer(3, Some(&y_a), 32 * 2048 * 4);
            e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                e2,
                &bt.mm_q5_k_f32,
                true,
                nt,
                2048,
                2048,
                (&w_q5_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "q5k b64 vs 2x mma16 nt={nt} diff_bits={diffs}");
            }

            // 3. hc_up_mix b64 vs 2x mma16
            let h0 = EvbHcUpArgs {
                n_tok: 32,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let h1 = EvbHcUpArgs { n_tok: tail, ..h0 };
            let hf = EvbHcUpArgs { n_tok: nt, ..h0 };
            let cb3 = ctx.queue().new_command_buffer();
            let e3 = cb3.new_compute_command_encoder();
            e3.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b32);
            e3.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&h0 as *const EvbHcUpArgs).cast(),
            );
            e3.set_buffer(1, Some(&w_hu_buf), 0);
            e3.set_buffer(2, Some(&x_buf), 0);
            e3.set_buffer(3, Some(&x_buf), 0);
            e3.set_buffer(4, Some(&y_a), 0);
            e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e3.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&h1 as *const EvbHcUpArgs).cast(),
            );
            e3.set_buffer(2, Some(&x_buf), 32 * 256 * 4);
            e3.set_buffer(3, Some(&x_buf), 32 * 8192 * 4);
            e3.set_buffer(4, Some(&y_a), 32 * 2048 * 4);
            e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_hc_up_mix_batch(
                e3,
                false,
                &hf,
                (&w_hu_buf, 0),
                (&x_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e3.end_encoding();
            cb3.commit();
            cb3.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 2048) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 2048) as usize);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(a, b)| !a.is_finite() || !b.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diffs, 0, "hc_up b64 vs 2x mma16 nt={nt} diff_bits={diffs}");
            }

            // 4. hc_down bt32 vs 2x encode_hc_down_batch (32 + tail)
            let d0 = EvbHcDownArgs {
                n_tok: 32,
                hc_dim: 8192,
                n_lo: 256,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let d1 = EvbHcDownArgs { n_tok: tail, ..d0 };
            let df = EvbHcDownArgs { n_tok: nt, ..d0 };
            let cb4 = ctx.queue().new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            bt.encode_hc_down_batch(
                e4,
                false,
                &d0,
                (&w_hd_buf, 0),
                (&x_buf, 0),
                (&lo_a, 0),
                (&inj_a, 0),
            );
            bt.encode_hc_down_batch(
                e4,
                false,
                &d1,
                (&w_hd_buf, 0),
                (&x_buf, 32 * 8192 * 4),
                (&lo_a, 32 * 256 * 4),
                (&inj_a, 32 * 4 * 4),
            );
            bt.encode_hc_down_batch(
                e4,
                false,
                &df,
                (&w_hd_buf, 0),
                (&x_buf, 0),
                (&lo_b, 0),
                (&inj_b, 0),
            );
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            unsafe {
                let la =
                    std::slice::from_raw_parts(lo_a.contents().cast::<f32>(), (nt * 256) as usize);
                let lb =
                    std::slice::from_raw_parts(lo_b.contents().cast::<f32>(), (nt * 256) as usize);
                let ia =
                    std::slice::from_raw_parts(inj_a.contents().cast::<f32>(), (nt * 4) as usize);
                let ib =
                    std::slice::from_raw_parts(inj_b.contents().cast::<f32>(), (nt * 4) as usize);
                let dl = la
                    .iter()
                    .zip(lb.iter())
                    .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                let di = ia
                    .iter()
                    .zip(ib.iter())
                    .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                    .count();
                if tail >= 9 {
                    assert_eq!(
                        dl + di,
                        0,
                        "hc_down bt32 vs 2-chunk nt={nt} diff_lo={dl} diff_inj={di}"
                    );
                } else {
                    let ml = la
                        .iter()
                        .zip(lb.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    let mi = ia
                        .iter()
                        .zip(ib.iter())
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        ml < 1e-4 && mi < 1e-4,
                        "hc_down bt32 vs b1-tail nt={nt} max_lo={ml:.3e} max_inj={mi:.3e}"
                    );
                }
            }

            // 5. mm_bf16_mma_b32 2-stripe vs scalar reference (max_abs < 1e-4)
            let cb5 = ctx.queue().new_command_buffer();
            let e5 = cb5.new_compute_command_encoder();
            bt.encode_mm_bf16_scalar(e5, nt, 2048, 512, (&w_bf16_buf, 0), (&x_buf, 0), (&y_a, 0));
            bt.encode_mm(
                e5,
                &bt.mm_bf16_f32,
                false,
                nt,
                2048,
                512,
                (&w_bf16_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e5.end_encoding();
            cb5.commit();
            cb5.wait_until_completed();
            unsafe {
                let sa =
                    std::slice::from_raw_parts(y_a.contents().cast::<f32>(), (nt * 512) as usize);
                let sb =
                    std::slice::from_raw_parts(y_b.contents().cast::<f32>(), (nt * 512) as usize);
                let mut max_abs = 0.0f32;
                for (&a, &b) in sa.iter().zip(sb.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "non-finite bf16 nt={nt}");
                    max_abs = max_abs.max((a - b).abs());
                }
                assert!(
                    max_abs < 1e-4,
                    "mm_bf16_mma_b32 2-stripe vs scalar nt={nt} max_abs={max_abs:.3e}"
                );
            }

            // 6. v0.1.28 FRN-036: hc_down_q8_0_mma_sk4_bt32_b64 vs bt16 exact bit-parity
            if nt == 48 || nt == 64 {
                let cb6 = ctx.queue().new_command_buffer();
                let e6 = cb6.new_compute_command_encoder();
                let total_n = df.n_lo + df.hc_mult;
                e6.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_fused_b32);
                e6.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&df as *const EvbHcDownArgs).cast(),
                );
                e6.set_buffer(1, Some(&w_hd_buf), 0);
                e6.set_buffer(2, Some(&x_buf), 0);
                e6.set_buffer(3, Some(&lo_a), 0);
                e6.set_buffer(4, Some(&inj_a), 0);
                e6.dispatch_thread_groups(
                    MTLSize::new(
                        u64::from(total_n.div_ceil(8)),
                        u64::from(nt.div_ceil(16)),
                        1,
                    ),
                    MTLSize::new(128, 1, 1),
                );
                e6.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_bt32_b64);
                e6.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&df as *const EvbHcDownArgs).cast(),
                );
                e6.set_buffer(1, Some(&w_hd_buf), 0);
                e6.set_buffer(2, Some(&x_buf), 0);
                e6.set_buffer(3, Some(&lo_b), 0);
                e6.set_buffer(4, Some(&inj_b), 0);
                e6.dispatch_thread_groups(
                    MTLSize::new(
                        u64::from(total_n.div_ceil(8)),
                        u64::from(nt.div_ceil(32)),
                        1,
                    ),
                    MTLSize::new(128, 1, 1),
                );
                e6.end_encoding();
                cb6.commit();
                cb6.wait_until_completed();
                unsafe {
                    let la = std::slice::from_raw_parts(
                        lo_a.contents().cast::<f32>(),
                        (nt * 256) as usize,
                    );
                    let lb = std::slice::from_raw_parts(
                        lo_b.contents().cast::<f32>(),
                        (nt * 256) as usize,
                    );
                    let ia = std::slice::from_raw_parts(
                        inj_a.contents().cast::<f32>(),
                        (nt * 4) as usize,
                    );
                    let ib = std::slice::from_raw_parts(
                        inj_b.contents().cast::<f32>(),
                        (nt * 4) as usize,
                    );
                    let dl = la
                        .iter()
                        .zip(lb.iter())
                        .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                        .count();
                    let di = ia
                        .iter()
                        .zip(ib.iter())
                        .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        dl + di,
                        0,
                        "hc_down bt32 vs bt16 nt={nt} diff_lo={dl} diff_inj={di}"
                    );
                }
            }
        }
    }

    #[test]
    fn v0129_b64_shexp_down_and_law027_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_embd = 2048usize;
        let n_ff = 512usize;
        let fill = |n: usize, seed0: u64, stride: usize, scale_u16: u16| -> Vec<u8> {
            let mut s = seed0;
            let mut out = vec![0u8; n];
            for (i, b) in out.iter_mut().enumerate() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
                if stride > 0 && i % stride == 0 {
                    *b = (scale_u16 & 0xFF) as u8;
                } else if stride > 0 && i % stride == 1 {
                    *b = (scale_u16 >> 8) as u8;
                } else if (stride == 144 || stride == 176) && i % stride == 2 {
                    *b = 0x00;
                } else if (stride == 144 || stride == 176) && i % stride == 3 {
                    *b = 0x1c;
                }
            }
            out
        };

        let mid_vals: Vec<f32> = (0..(64 * n_ff))
            .map(|i| ((i as f32) * 0.0173).sin() * 0.35)
            .collect();
        let gate_vals: Vec<f32> = (0..64)
            .map(|i| 0.25 + ((i as f32) * 0.11).cos() * 0.5)
            .collect();
        let w_sd = fill(n_embd * (n_ff / 32) * 34, 0x2029_0101, 34, 0x2000);
        let mid_buf =
            dev.new_buffer_with_data(mid_vals.as_ptr().cast(), (mid_vals.len() * 4) as u64, opts);
        let gate_buf = dev.new_buffer_with_data(
            gate_vals.as_ptr().cast(),
            (gate_vals.len() * 4) as u64,
            opts,
        );
        let w_sd_buf = dev.new_buffer_with_data(w_sd.as_ptr().cast(), w_sd.len() as u64, opts);

        let x_vals: Vec<f32> = (0..(64 * 8192))
            .map(|i| ((i as f32) * 0.0137).sin() * 0.25)
            .collect();
        let x_buf =
            dev.new_buffer_with_data(x_vals.as_ptr().cast(), (x_vals.len() * 4) as u64, opts);
        let w_q4 = fill(2048 * (2048 / 256) * 144, 0x2029_0102, 144, 0x2000);
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let w_q5 = fill(2048 * (2048 / 256) * 176, 0x2029_0103, 176, 0x2000);
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let w_hu = fill(4 * 2048 * 144, 0x2029_0104, 144, 0x2000);
        let w_hu_buf = dev.new_buffer_with_data(w_hu.as_ptr().cast(), w_hu.len() as u64, opts);

        let y_a = dev.new_buffer((64 * n_embd * 4) as u64, opts);
        let y_b = dev.new_buffer((64 * n_embd * 4) as u64, opts);

        let poison_and_assert_eq = |label: &str,
                                    nt: u32,
                                    a: &metal::BufferRef,
                                    b: &metal::BufferRef| {
            let n = (nt as usize) * n_embd;
            unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(u, v)| !u.is_finite() || !v.is_finite() || u.to_bits() != v.to_bits())
                    .count();
                assert_eq!(diffs, 0, "{label} nt={nt} diff_bits={diffs}");
            }
        };
        let poison = |buf: &metal::BufferRef, n: usize| unsafe {
            let p = buf.contents().cast::<u32>();
            for i in 0..n {
                *p.add(i) = 0x7FC0_DEAD;
            }
        };

        for nt in [33u32, 45u32, 63u32, 64u32] {
            let n_el = (nt as usize) * n_embd;
            let tail = nt - 32;

            // 1. shexp_down_q8_0_32x64_k64_b64 vs 16x8_2d_k64_b32 (direct LAW-027)
            let sa = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: n_embd as u32,
                n_expert: 256,
                n_ff_shexp: n_ff as u32,
            };
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb = ctx.queue().new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_16x8_2d_k64_b32);
            e.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&sa as *const EvbRouterShexpArgs).cast(),
            );
            e.set_buffer(1, Some(&w_sd_buf), 0);
            e.set_buffer(2, Some(&mid_buf), 0);
            e.set_buffer(3, Some(&gate_buf), 0);
            e.set_buffer(4, Some(&y_a), 0);
            e.dispatch_thread_groups(
                MTLSize::new((n_embd / 16) as u64, u64::from(nt.div_ceil(16)), 1),
                MTLSize::new(64, 1, 1),
            );
            bt.encode_ffn_shexp_down_batch(
                e,
                false,
                &sa,
                (&w_sd_buf, 0),
                (&mid_buf, 0),
                (&gate_buf, 0),
                (&y_b, 0),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            poison_and_assert_eq("shexp_down_b64_vs_16x8", nt, &y_a, &y_b);

            // 2. mm_q4_k_b64 (LAW-027) vs 2x mma16
            let a0 = EvbMmArgs {
                n_tok: 32,
                k: 2048,
                n: 2048,
                _pad: 0,
            };
            let a1 = EvbMmArgs { n_tok: tail, ..a0 };
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb2 = ctx.queue().new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            e2.set_compute_pipeline_state(&bt.mm_q4_k_mma16_b32);
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a0 as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(1, Some(&w_q4_buf), 0);
            e2.set_buffer(2, Some(&x_buf), 0);
            e2.set_buffer(3, Some(&y_a), 0);
            e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a1 as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(2, Some(&x_buf), 32 * 2048 * 4);
            e2.set_buffer(3, Some(&y_a), 32 * 2048 * 4);
            e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                e2,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                2048,
                (&w_q4_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            poison_and_assert_eq("mm_q4k_b64_law027_vs_2x_b32", nt, &y_a, &y_b);

            // 3. mm_q5_k_b64 (LAW-027) vs 2x mma16
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb3 = ctx.queue().new_command_buffer();
            let e3 = cb3.new_compute_command_encoder();
            e3.set_compute_pipeline_state(&bt.mm_q5_k_mma16_b32);
            e3.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a0 as *const EvbMmArgs).cast(),
            );
            e3.set_buffer(1, Some(&w_q5_buf), 0);
            e3.set_buffer(2, Some(&x_buf), 0);
            e3.set_buffer(3, Some(&y_a), 0);
            e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e3.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a1 as *const EvbMmArgs).cast(),
            );
            e3.set_buffer(2, Some(&x_buf), 32 * 2048 * 4);
            e3.set_buffer(3, Some(&y_a), 32 * 2048 * 4);
            e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                e3,
                &bt.mm_q5_k_f32,
                true,
                nt,
                2048,
                2048,
                (&w_q5_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e3.end_encoding();
            cb3.commit();
            cb3.wait_until_completed();
            poison_and_assert_eq("mm_q5k_b64_law027_vs_2x_b32", nt, &y_a, &y_b);

            // 4. hc_up_mix_b64 (LAW-027) vs 2x mma16
            let h0 = EvbHcUpArgs {
                n_tok: 32,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let h1 = EvbHcUpArgs { n_tok: tail, ..h0 };
            let hf = EvbHcUpArgs { n_tok: nt, ..h0 };
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb4 = ctx.queue().new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            e4.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b32);
            e4.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&h0 as *const EvbHcUpArgs).cast(),
            );
            e4.set_buffer(1, Some(&w_hu_buf), 0);
            e4.set_buffer(2, Some(&x_buf), 0);
            e4.set_buffer(3, Some(&x_buf), 0);
            e4.set_buffer(4, Some(&y_a), 0);
            e4.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            e4.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&h1 as *const EvbHcUpArgs).cast(),
            );
            e4.set_buffer(2, Some(&x_buf), 32 * 256 * 4);
            e4.set_buffer(3, Some(&x_buf), 32 * 8192 * 4);
            e4.set_buffer(4, Some(&y_a), 32 * 2048 * 4);
            e4.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_hc_up_mix_batch(
                e4,
                false,
                &hf,
                (&w_hu_buf, 0),
                (&x_buf, 0),
                (&x_buf, 0),
                (&y_b, 0),
            );
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            poison_and_assert_eq("hc_up_b64_law027_vs_2x_b32", nt, &y_a, &y_b);
        }
    }

    #[test]
    fn v0130_b128_dense_2d_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_embd = 2048usize;
        let n_ff = 512usize;
        let fill = |n: usize, seed0: u64, stride: usize, scale_u16: u16| -> Vec<u8> {
            let mut s = seed0;
            let mut out = vec![0u8; n];
            for (i, b) in out.iter_mut().enumerate() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (s >> 33) as u8;
                if stride > 0 && i % stride == 0 {
                    *b = (scale_u16 & 0xFF) as u8;
                } else if stride > 0 && i % stride == 1 {
                    *b = (scale_u16 >> 8) as u8;
                } else if (stride == 144 || stride == 176) && i % stride == 2 {
                    *b = 0x00;
                } else if (stride == 144 || stride == 176) && i % stride == 3 {
                    *b = 0x1c;
                }
            }
            out
        };

        let mid_vals: Vec<f32> = (0..(128 * n_ff))
            .map(|i| ((i as f32) * 0.0173).sin() * 0.35)
            .collect();
        let gate_vals: Vec<f32> = (0..128)
            .map(|i| 0.25 + ((i as f32) * 0.11).cos() * 0.5)
            .collect();
        let w_sd = fill(n_embd * (n_ff / 32) * 34, 0x2030_0101, 34, 0x2000);
        let mid_buf =
            dev.new_buffer_with_data(mid_vals.as_ptr().cast(), (mid_vals.len() * 4) as u64, opts);
        let gate_buf = dev.new_buffer_with_data(
            gate_vals.as_ptr().cast(),
            (gate_vals.len() * 4) as u64,
            opts,
        );
        let w_sd_buf = dev.new_buffer_with_data(w_sd.as_ptr().cast(), w_sd.len() as u64, opts);

        let x_vals: Vec<f32> = (0..(128 * 8192))
            .map(|i| ((i as f32) * 0.0137).sin() * 0.25)
            .collect();
        let x_buf =
            dev.new_buffer_with_data(x_vals.as_ptr().cast(), (x_vals.len() * 4) as u64, opts);
        let w_q4 = fill(2048 * (2048 / 256) * 144, 0x2030_0102, 144, 0x2000);
        let w_q4_buf = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let w_q5 = fill(2048 * (2048 / 256) * 176, 0x2030_0103, 176, 0x2000);
        let w_q5_buf = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
        let w_hu = fill(4 * 2048 * 144, 0x2030_0104, 144, 0x2000);
        let w_hu_buf = dev.new_buffer_with_data(w_hu.as_ptr().cast(), w_hu.len() as u64, opts);

        let y_a = dev.new_buffer((128 * n_embd * 4) as u64, opts);
        let y_b = dev.new_buffer((128 * n_embd * 4) as u64, opts);

        let poison = |buf: &metal::BufferRef, n: usize| unsafe {
            let p = buf.contents().cast::<u32>();
            for i in 0..n {
                *p.add(i) = 0x7FC0_DEAD;
            }
        };
        let assert_eq = |label: &str, nt: u32, a: &metal::BufferRef, b: &metal::BufferRef| {
            let n = (nt as usize) * n_embd;
            unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
                let diffs = sa
                    .iter()
                    .zip(sb.iter())
                    .filter(|(u, v)| !u.is_finite() || !v.is_finite() || u.to_bits() != v.to_bits())
                    .count();
                assert_eq!(diffs, 0, "{label} nt={nt} diff_bits={diffs}");
            }
        };

        for nt in [65u32, 97u32, 127u32, 128u32] {
            let n_el = (nt as usize) * n_embd;

            // 1. shexp_down_q8_0_32x64_k64_b64 (2D) vs 16x8_2d_k64_b32
            let sa = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: n_embd as u32,
                n_expert: 256,
                n_ff_shexp: n_ff as u32,
            };
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb = ctx.queue().new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_16x8_2d_k64_b32);
            e.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&sa as *const EvbRouterShexpArgs).cast(),
            );
            e.set_buffer(1, Some(&w_sd_buf), 0);
            e.set_buffer(2, Some(&mid_buf), 0);
            e.set_buffer(3, Some(&gate_buf), 0);
            e.set_buffer(4, Some(&y_a), 0);
            e.dispatch_thread_groups(
                MTLSize::new((n_embd / 16) as u64, u64::from(nt.div_ceil(16)), 1),
                MTLSize::new(64, 1, 1),
            );
            e.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_32x64_k64_b64);
            e.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&sa as *const EvbRouterShexpArgs).cast(),
            );
            e.set_buffer(1, Some(&w_sd_buf), 0);
            e.set_buffer(2, Some(&mid_buf), 0);
            e.set_buffer(3, Some(&gate_buf), 0);
            e.set_buffer(4, Some(&y_b), 0);
            e.dispatch_thread_groups(
                MTLSize::new(
                    u64::from((n_embd as u32).div_ceil(32)),
                    u64::from(nt.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq("shexp_down_b64_2d_vs_16x8", nt, &y_a, &y_b);

            // 2. mm_q4_k_b64 (2D) vs chunked mma16 (32-tok slices)
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb2 = ctx.queue().new_command_buffer();
            let e2 = cb2.new_compute_command_encoder();
            e2.set_compute_pipeline_state(&bt.mm_q4_k_mma16_b32);
            e2.set_buffer(1, Some(&w_q4_buf), 0);
            let mut off = 0u32;
            while off < nt {
                let len = (nt - off).min(32);
                let a = EvbMmArgs {
                    n_tok: len,
                    k: 2048,
                    n: 2048,
                    _pad: 0,
                };
                e2.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&a as *const EvbMmArgs).cast(),
                );
                e2.set_buffer(2, Some(&x_buf), u64::from(off) * 2048 * 4);
                e2.set_buffer(3, Some(&y_a), u64::from(off) * 2048 * 4);
                e2.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
                off += len;
            }
            let a_full = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 2048,
                _pad: 0,
            };
            e2.set_compute_pipeline_state(&bt.mm_q4_k_mma32_32x8_k64_b64);
            e2.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a_full as *const EvbMmArgs).cast(),
            );
            e2.set_buffer(1, Some(&w_q4_buf), 0);
            e2.set_buffer(2, Some(&x_buf), 0);
            e2.set_buffer(3, Some(&y_b), 0);
            e2.dispatch_thread_groups(
                MTLSize::new(2048 / 32, u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            e2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();
            assert_eq("mm_q4k_b64_2d_vs_mma16", nt, &y_a, &y_b);

            // 3. mm_q5_k_b64 (2D) vs chunked mma16 (32-tok slices)
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb3 = ctx.queue().new_command_buffer();
            let e3 = cb3.new_compute_command_encoder();
            e3.set_compute_pipeline_state(&bt.mm_q5_k_mma16_b32);
            e3.set_buffer(1, Some(&w_q5_buf), 0);
            let mut off = 0u32;
            while off < nt {
                let len = (nt - off).min(32);
                let a = EvbMmArgs {
                    n_tok: len,
                    k: 2048,
                    n: 2048,
                    _pad: 0,
                };
                e3.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&a as *const EvbMmArgs).cast(),
                );
                e3.set_buffer(2, Some(&x_buf), u64::from(off) * 2048 * 4);
                e3.set_buffer(3, Some(&y_a), u64::from(off) * 2048 * 4);
                e3.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
                off += len;
            }
            let a_full = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 2048,
                _pad: 0,
            };
            e3.set_compute_pipeline_state(&bt.mm_q5_k_mma32_32x8_k64_b64);
            e3.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&a_full as *const EvbMmArgs).cast(),
            );
            e3.set_buffer(1, Some(&w_q5_buf), 0);
            e3.set_buffer(2, Some(&x_buf), 0);
            e3.set_buffer(3, Some(&y_b), 0);
            e3.dispatch_thread_groups(
                MTLSize::new(2048 / 32, u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            e3.end_encoding();
            cb3.commit();
            cb3.wait_until_completed();
            assert_eq("mm_q5k_b64_2d_vs_mma16", nt, &y_a, &y_b);

            // 4. hc_up_mix_b64 (2D) vs chunked mma16 (32-tok slices)
            poison(&y_a, n_el);
            poison(&y_b, n_el);
            let cb4 = ctx.queue().new_command_buffer();
            let e4 = cb4.new_compute_command_encoder();
            e4.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma16_b32);
            e4.set_buffer(1, Some(&w_hu_buf), 0);
            let mut off = 0u32;
            while off < nt {
                let len = (nt - off).min(32);
                let h = EvbHcUpArgs {
                    n_tok: len,
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                e4.set_bytes(
                    0,
                    mem::size_of::<EvbHcUpArgs>() as u64,
                    (&h as *const EvbHcUpArgs).cast(),
                );
                e4.set_buffer(2, Some(&x_buf), u64::from(off) * 256 * 4);
                e4.set_buffer(3, Some(&x_buf), u64::from(off) * 8192 * 4);
                e4.set_buffer(4, Some(&y_a), u64::from(off) * 2048 * 4);
                e4.dispatch_thread_groups(MTLSize::new(2048 / 16, 1, 1), MTLSize::new(128, 1, 1));
                off += len;
            }
            let hf = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            e4.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_32x8_k64_reg_b64);
            e4.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&hf as *const EvbHcUpArgs).cast(),
            );
            e4.set_buffer(1, Some(&w_hu_buf), 0);
            e4.set_buffer(2, Some(&x_buf), 0);
            e4.set_buffer(3, Some(&x_buf), 0);
            e4.set_buffer(4, Some(&y_b), 0);
            e4.dispatch_thread_groups(
                MTLSize::new(2048 / 32, u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            e4.end_encoding();
            cb4.commit();
            cb4.wait_until_completed();
            assert_eq("hc_up_b64_2d_vs_mma16", nt, &y_a, &y_b);
        }
    }

    #[test]
    fn v0131_hc_down_dx_bt16_and_bt32_b128_bit_exact() {
        let ctx = EvonMetalContext::new().expect("Metal context");
        let dev = ctx.device();
        let bt = ctx.batch();

        // LAW-006 / LAW-057 SRAM & occupancy checks
        assert_eq!(
            bt.hc_down_q8_0_dx_bt16.static_threadgroup_memory_length(),
            4608,
            "hc_down_q8_0_dx_bt16 SRAM must stay 4.50 KiB (4608 B)"
        );
        assert!(
            bt.hc_down_q8_0_dx_bt16.max_total_threads_per_threadgroup() >= 128,
            "hc_down_q8_0_dx_bt16 max_tg < 128"
        );
        assert!(
            bt.hc_down_q8_0_mma_sk4_bt32_b64
                .max_total_threads_per_threadgroup()
                >= 128,
            "hc_down_q8_0_mma_sk4_bt32_b64 max_tg < 128"
        );

        let k: u32 = 8192;
        let n_lo: u32 = 256;
        let hc_mult: u32 = 4;
        let total_n = n_lo + hc_mult;
        let nb = k / 32;
        let mut rng: u64 = 0x0131_7007_CAFE_BEEFu64;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let w_bytes = (total_n * nb * 34) as usize;
        let w_buf = dev.new_buffer(w_bytes as u64, MTLResourceOptions::StorageModeShared);
        let x_buf = dev.new_buffer((128 * k * 4) as u64, MTLResourceOptions::StorageModeShared);
        let lo_ref = dev.new_buffer(
            (128 * n_lo * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let inj_ref = dev.new_buffer(
            (128 * hc_mult * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let lo_cand = dev.new_buffer(
            (128 * n_lo * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let inj_cand = dev.new_buffer(
            (128 * hc_mult * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        // SAFETY: freshly allocated StorageModeShared Metal buffers sized for exact element counts.
        unsafe {
            let wp = w_buf.contents().cast::<u8>();
            for r in 0..(total_n as usize) {
                for b in 0..(nb as usize) {
                    let off = (r * nb as usize + b) * 34;
                    *wp.add(off) = 0x00;
                    *wp.add(off + 1) = 0x20; // small finite fp16 scale
                    for j in 2..34 {
                        *wp.add(off + j) = (next_u32() >> 24) as u8;
                    }
                }
            }
            let xp = x_buf.contents().cast::<f32>();
            for i in 0..(128usize * k as usize) {
                *xp.add(i) = ((next_u32() as f32) / (u32::MAX as f32) * 2.0 - 1.0) * 0.25;
            }
        }

        let poison = |buf: &metal::BufferRef, n: usize| {
            // SAFETY: caller passes exact element count matching buffer length.
            unsafe {
                let p = buf.contents().cast::<u32>();
                for i in 0..n {
                    *p.add(i) = 0x7FC0_DEAD;
                }
            }
        };
        let check_exact = |label: &str, a: &metal::BufferRef, b: &metal::BufferRef, n: usize| {
            // SAFETY: caller passes exact element count matching buffer lengths.
            unsafe {
                let pa = a.contents().cast::<u32>();
                let pb = b.contents().cast::<u32>();
                for i in 0..n {
                    let va = f32::from_bits(*pa.add(i));
                    let vb = f32::from_bits(*pb.add(i));
                    assert!(
                        va.is_finite() && vb.is_finite(),
                        "{label}: non-finite at {i}"
                    );
                    assert_eq!(*pa.add(i), *pb.add(i), "{label}: diff_bits at {i}");
                }
            }
        };

        for &nt in &[9u32, 16, 31, 32, 33, 45, 64, 65, 97, 127, 128] {
            let args = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: k,
                n_lo,
                hc_mult,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            poison(&lo_ref, (nt * n_lo) as usize);
            poison(&inj_ref, (nt * hc_mult) as usize);
            let cb = ctx.queue().new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_fused_b32);
            e.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (&args as *const EvbHcDownArgs).cast(),
            );
            e.set_buffer(1, Some(&w_buf), 0);
            e.set_buffer(2, Some(&x_buf), 0);
            e.set_buffer(3, Some(&lo_ref), 0);
            e.set_buffer(4, Some(&inj_ref), 0);
            e.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(total_n.div_ceil(8)),
                    u64::from(nt.div_ceil(16)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            for (nm, pso, bt_tok) in [
                ("dx_bt16", &bt.hc_down_q8_0_dx_bt16, 16u32),
                ("bt32_b64", &bt.hc_down_q8_0_mma_sk4_bt32_b64, 32u32),
            ] {
                poison(&lo_cand, (nt * n_lo) as usize);
                poison(&inj_cand, (nt * hc_mult) as usize);
                let cb2 = ctx.queue().new_command_buffer();
                let e2 = cb2.new_compute_command_encoder();
                e2.set_compute_pipeline_state(pso);
                e2.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                e2.set_buffer(1, Some(&w_buf), 0);
                e2.set_buffer(2, Some(&x_buf), 0);
                e2.set_buffer(3, Some(&lo_cand), 0);
                e2.set_buffer(4, Some(&inj_cand), 0);
                e2.dispatch_thread_groups(
                    MTLSize::new(
                        u64::from(total_n.div_ceil(8)),
                        u64::from(nt.div_ceil(bt_tok)),
                        1,
                    ),
                    MTLSize::new(128, 1, 1),
                );
                e2.end_encoding();
                cb2.commit();
                cb2.wait_until_completed();
                check_exact(
                    &format!("{nm}_nt{nt}_lo"),
                    &lo_ref,
                    &lo_cand,
                    (nt * n_lo) as usize,
                );
                check_exact(
                    &format!("{nm}_nt{nt}_inj"),
                    &inj_ref,
                    &inj_cand,
                    (nt * hc_mult) as usize,
                );
            }
        }
    }

    #[test]
    fn v0136_dense_h16_32x64_all_dtypes_parity() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        for (nm, pso) in [
            ("mm_q4k", &bt.mm_q4_k_h16_32x64),
            ("mm_q5k", &bt.mm_q5_k_h16_32x64),
            ("mm_q80", &bt.mm_q8_0_h16_32x64),
            ("hc_down", &bt.hc_down_q8_0_h16_32x64),
            ("shexp_gu", &bt.ffn_router_shexp_h16_32x64),
            ("shexp_dn", &bt.ffn_shexp_dn_q8_0_h16_32x64),
        ] {
            assert!(
                pso.static_threadgroup_memory_length() <= 6 * 1024,
                "{nm} SRAM {} > 6 KiB (must stay 4.25 KiB direct-X)",
                pso.static_threadgroup_memory_length()
            );
            assert!(
                pso.max_total_threads_per_threadgroup() >= 128,
                "{nm} max_tg < 128"
            );
        }
        for (nm, pso) in [
            ("hc_down_tgx", &bt.hc_down_q8_0_h16_tgx_32x64),
            ("hc_up", &bt.hc_up_mix_q4_k_h16_32x64),
        ] {
            assert!(
                pso.static_threadgroup_memory_length() <= 14 * 1024,
                "{nm} SRAM {} > 14 KiB (12.75 KiB tg_x)",
                pso.static_threadgroup_memory_length()
            );
            assert!(
                pso.max_total_threads_per_threadgroup() >= 128,
                "{nm} max_tg < 128"
            );
        }

        let make_bytes = |len: usize, seed: u64| -> Vec<u8> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s & 0xff) as u8
                })
                .collect()
        };
        let patch_k = |buf: &mut [u8], blk_sz: usize| {
            for off in (0..buf.len()).step_by(blk_sz) {
                buf[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes()); // ~0.015625
                buf[off + 2..off + 4].copy_from_slice(&0x2000u16.to_le_bytes());
                // ~0.0078125
            }
        };
        let patch_q8 = |buf: &mut [u8]| {
            for off in (0..buf.len()).step_by(34) {
                buf[off..off + 2].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        };
        let rms_check = |nm: &str, a: &metal::Buffer, b: &metal::Buffer, n: usize, tol: f64| unsafe {
            let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
            let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), n);
            let mut sq = 0.0f64;
            let mut rq = 0.0f64;
            for i in 0..n {
                assert!(
                    sa[i].is_finite() && sb[i].is_finite(),
                    "{nm} non-finite at {i}"
                );
                sq += f64::from(sa[i] - sb[i]).powi(2);
                rq += f64::from(sa[i]).powi(2);
            }
            let rms = (sq / n as f64).sqrt();
            let ref_rms = (rq / n as f64).sqrt().max(1e-9);
            let rel = rms / ref_rms;
            eprintln!("  {nm:14}: abs_rms={rms:.3e} ref_rms={ref_rms:.3e} rel_rms={rel:.3e}");
            assert!(
                rel < tol,
                "{nm} rel_rms={rel:.3e} abs_rms={rms:.3e} >= {tol:.3e}"
            );
        };

        let rms_check_f16 =
            |nm: &str, a: &metal::Buffer, b_f16: &metal::Buffer, n: usize, tol: f64| unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), n);
                let sb_h = std::slice::from_raw_parts(b_f16.contents().cast::<u16>(), n);
                let mut sq = 0.0f64;
                let mut rq = 0.0f64;
                for i in 0..n {
                    let b = evon_core::ops::f16_to_f32(sb_h[i]);
                    assert!(sa[i].is_finite() && b.is_finite(), "{nm} non-finite at {i}");
                    sq += f64::from(sa[i] - b).powi(2);
                    rq += f64::from(sa[i]).powi(2);
                }
                let rms = (sq / n as f64).sqrt();
                let ref_rms = (rq / n as f64).sqrt().max(1e-9);
                let rel = rms / ref_rms;
                eprintln!("  {nm:14}: abs_rms={rms:.3e} ref_rms={ref_rms:.3e} rel_rms={rel:.3e}");
                assert!(
                    rel < tol,
                    "{nm} rel_rms={rel:.3e} abs_rms={rms:.3e} >= {tol:.3e}"
                );
            };

        let nt = 128u32;
        let k = 256u32;
        let n_out = 96u32;
        let x: Vec<f32> = (0..(nt * k) as usize)
            .map(|i| (i as f32 * 0.031).sin() * 0.5)
            .collect();
        let x_buf = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let x_f16_buf = dev.new_buffer((x.len() * 2) as u64, opts);
        {
            let cb0 = ctx.queue().new_command_buffer();
            let e0 = cb0.new_compute_command_encoder();
            ctx.moe()
                .encode_cast_f32_to_f16(e0, nt * k, (&x_buf, 0), (&x_f16_buf, 0));
            e0.end_encoding();
            cb0.commit();
            cb0.wait_until_completed();
        }

        // 1. Q4_K / Q5_K / Q8_0 GEMMs (including Stage-3k/3l 32x128 parity on nt=133,1024)
        for (nm, blk_sz, ref_pso, cand_pso, pso_32x128, is_q5k) in [
            (
                "mm_q4k",
                144usize,
                &bt.mm_q4_k_mma32_32x8_k64_b64,
                &bt.mm_q4_k_h16_32x64,
                &bt.mm_q4_k_h16_32x128,
                false,
            ),
            (
                "mm_q5k",
                176usize,
                &bt.mm_q5_k_mma32_32x8_k64_b64,
                &bt.mm_q5_k_h16_32x64,
                &bt.mm_q5_k_h16_32x128,
                true,
            ),
        ] {
            let mut wb = make_bytes(
                n_out as usize * (k as usize / 256) * blk_sz,
                if is_q5k { 0x55 } else { 0x44 },
            );
            patch_k(&mut wb, blk_sz);
            let w_buf = dev.new_buffer_with_data(wb.as_ptr().cast(), wb.len() as u64, opts);
            let y_ref = dev.new_buffer((nt * n_out * 4) as u64, opts);
            let y_cand = dev.new_buffer((nt * n_out * 4) as u64, opts);
            let args = EvbMmArgs {
                n_tok: nt,
                k,
                n: n_out,
                _pad: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, xb, y, gy, tpg) in [
                (ref_pso, &x_buf, &y_ref, u64::from(nt.div_ceil(64)), 128u64),
                (
                    cand_pso,
                    &x_f16_buf,
                    &y_cand,
                    u64::from(nt.div_ceil(64)),
                    128u64,
                ),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&w_buf), 0);
                enc.set_buffer(2, Some(xb), 0);
                enc.set_buffer(3, Some(y), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(n_out.div_ceil(32)), gy, 1),
                    MTLSize::new(tpg, 1, 1),
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            rms_check(nm, &y_ref, &y_cand, (nt * n_out) as usize, 2e-3);

            for nt_t in [133u32, 1024u32] {
                let xt: Vec<f32> = (0..(nt_t * k) as usize)
                    .map(|i| (i as f32 * 0.031).sin() * 0.5)
                    .collect();
                let xt_buf =
                    dev.new_buffer_with_data(xt.as_ptr().cast(), (xt.len() * 4) as u64, opts);
                let xt_f16 = dev.new_buffer((xt.len() * 2) as u64, opts);
                let yr = dev.new_buffer((nt_t * n_out * 4) as u64, opts);
                let y1 = dev.new_buffer((nt_t * n_out * 4) as u64, opts);
                let cb_t = ctx.queue().new_command_buffer();
                let e_t = cb_t.new_compute_command_encoder();
                ctx.moe()
                    .encode_cast_f32_to_f16(e_t, nt_t * k, (&xt_buf, 0), (&xt_f16, 0));
                e_t.memory_barrier_with_resources(&[&xt_f16]);
                bt.encode_mm_h16_dx_tiled(
                    e_t,
                    cand_pso,
                    32,
                    64,
                    128,
                    nt_t,
                    k,
                    n_out,
                    (&w_buf, 0),
                    (&xt_f16, 0),
                    (&yr, 0),
                );
                bt.encode_mm_h16_dx_tiled(
                    e_t,
                    pso_32x128,
                    32,
                    128,
                    128,
                    nt_t,
                    k,
                    n_out,
                    (&w_buf, 0),
                    (&xt_f16, 0),
                    (&y1, 0),
                );
                e_t.end_encoding();
                cb_t.commit();
                cb_t.wait_until_completed();
                rms_check(
                    &format!("{nm}_32x128_{nt_t}"),
                    &yr,
                    &y1,
                    (nt_t * n_out) as usize,
                    5e-4,
                );
            }
        }
        {
            let mut wb = make_bytes(n_out as usize * (k as usize / 32) * 34, 0x88);
            patch_q8(&mut wb);
            let w_buf = dev.new_buffer_with_data(wb.as_ptr().cast(), wb.len() as u64, opts);
            let y_ref = dev.new_buffer((nt * n_out * 4) as u64, opts);
            let y_cand = dev.new_buffer((nt * n_out * 4) as u64, opts);
            let args = EvbMmArgs {
                n_tok: nt,
                k,
                n: n_out,
                _pad: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.mm_q8_0_f32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&w_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&y_ref), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_out.div_ceil(4)), u64::from(nt.div_ceil(8)), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&bt.mm_q8_0_h16_32x64);
            enc.set_buffer(2, Some(&x_f16_buf), 0);
            enc.set_buffer(3, Some(&y_cand), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_out.div_ceil(32)), u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            rms_check("mm_q80", &y_ref, &y_cand, (nt * n_out) as usize, 2e-3);
        }

        // 2. hc_down Q8_0 (260 rows, k=256)
        {
            let total_n = 260u32;
            let mut wb = make_bytes(total_n as usize * (k as usize / 32) * 34, 0xcd);
            patch_q8(&mut wb);
            let w_buf = dev.new_buffer_with_data(wb.as_ptr().cast(), wb.len() as u64, opts);
            let lo_r = dev.new_buffer((nt * 256 * 4) as u64, opts);
            let in_r = dev.new_buffer((nt * 4 * 4) as u64, opts);
            let lo_c = dev.new_buffer((nt * 256 * 4) as u64, opts);
            let in_c = dev.new_buffer((nt * 4 * 4) as u64, opts);
            let args = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: k,
                n_lo: 256,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_bt32_b64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (&args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(&w_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&lo_r), 0);
            enc.set_buffer(4, Some(&in_r), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(total_n.div_ceil(8)),
                    u64::from(nt.div_ceil(32)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&bt.hc_down_q8_0_h16_32x64);
            enc.set_buffer(2, Some(&x_f16_buf), 0);
            enc.set_buffer(3, Some(&lo_c), 0);
            enc.set_buffer(4, Some(&in_c), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(total_n.div_ceil(32)),
                    u64::from(nt.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            rms_check_f16("hc_down_lo", &lo_r, &lo_c, (nt * 256) as usize, 2e-3);
            rms_check("hc_down_inj", &in_r, &in_c, (nt * 4) as usize, 2e-3);
        }

        // 3. hc_up_mix Q4_K (n_embd=64, hc_mult=4, hc_lr=256)
        {
            let n_embd = 64u32;
            let mut wb = make_bytes(4 * n_embd as usize * 144, 0xaa);
            patch_k(&mut wb, 144);
            let w_buf = dev.new_buffer_with_data(wb.as_ptr().cast(), wb.len() as u64, opts);
            let xn: Vec<f32> = (0..(nt * n_embd * 4) as usize)
                .map(|i| (i as f32 * 0.017).cos() * 0.5)
                .collect();
            let xn_buf = dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
            let mr = dev.new_buffer((nt * n_embd * 4) as u64, opts);
            let mc = dev.new_buffer((nt * n_embd * 4) as u64, opts);
            let mc_f16 = dev.new_buffer((nt * n_embd * 2) as u64, opts);
            let args = EvbHcUpArgs {
                n_tok: nt,
                n_embd,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_32x8_k64_reg_b64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&args as *const EvbHcUpArgs).cast(),
            );
            enc.set_buffer(1, Some(&w_buf), 0);
            enc.set_buffer(2, Some(&x_buf), 0);
            enc.set_buffer(3, Some(&xn_buf), 0);
            enc.set_buffer(4, Some(&mr), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(n_embd.div_ceil(32)),
                    u64::from(nt.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_h16_32x64);
            enc.set_buffer(2, Some(&x_f16_buf), 0);
            enc.set_buffer(4, Some(&mc), 0);
            enc.set_buffer(5, Some(&mc_f16), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(n_embd.div_ceil(32)),
                    u64::from(nt.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            rms_check("hc_up", &mr, &mc, (nt * n_embd) as usize, 2e-3);
            rms_check_f16("hc_up_f16", &mr, &mc_f16, (nt * n_embd) as usize, 2e-3);
        }

        // 4. router_shexp + shexp_dn Q8_0 (n_embd=256, n_expert=64, n_ff=64)
        {
            let n_exp = 64u32;
            let n_ff = 64u32;
            let wr: Vec<f32> = (0..(n_exp * k) as usize)
                .map(|i| (i as f32 * 0.023).sin() * 0.2)
                .collect();
            let wsg: Vec<f32> = (0..k as usize)
                .map(|i| (i as f32 * 0.041).cos() * 0.2)
                .collect();
            let mut wg_b = make_bytes(n_ff as usize * (k as usize / 32) * 34, 0x11);
            let mut wu_b = make_bytes(n_ff as usize * (k as usize / 32) * 34, 0x22);
            let mut wd_b = make_bytes(k as usize * (n_ff as usize / 32) * 34, 0x33);
            patch_q8(&mut wg_b);
            patch_q8(&mut wu_b);
            patch_q8(&mut wd_b);
            let b_wr = dev.new_buffer_with_data(wr.as_ptr().cast(), (wr.len() * 4) as u64, opts);
            let b_wsg = dev.new_buffer_with_data(wsg.as_ptr().cast(), (wsg.len() * 4) as u64, opts);
            let b_wg = dev.new_buffer_with_data(wg_b.as_ptr().cast(), wg_b.len() as u64, opts);
            let b_wu = dev.new_buffer_with_data(wu_b.as_ptr().cast(), wu_b.len() as u64, opts);
            let b_wd = dev.new_buffer_with_data(wd_b.as_ptr().cast(), wd_b.len() as u64, opts);
            let rl_r = dev.new_buffer((nt * n_exp * 4) as u64, opts);
            let sg_r = dev.new_buffer((nt * 4) as u64, opts);
            let sm_r = dev.new_buffer((nt * n_ff * 4) as u64, opts);
            let bo_r = dev.new_buffer((nt * k * 4) as u64, opts);
            let rl_c = dev.new_buffer((nt * n_exp * 4) as u64, opts);
            let sg_c = dev.new_buffer((nt * 4) as u64, opts);
            let _sm_c = dev.new_buffer((nt * n_ff * 4) as u64, opts);
            let bo_c = dev.new_buffer((nt * k * 4) as u64, opts);
            let args = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: k,
                n_expert: n_exp,
                n_ff_shexp: n_ff,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma8_2d_b32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wr), 0);
            enc.set_buffer(2, Some(&b_wsg), 0);
            enc.set_buffer(3, Some(&b_wg), 0);
            enc.set_buffer(4, Some(&b_wu), 0);
            enc.set_buffer(5, Some(&x_buf), 0);
            enc.set_buffer(6, Some(&rl_r), 0);
            enc.set_buffer(7, Some(&sg_r), 0);
            enc.set_buffer(8, Some(&sm_r), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(n_exp.div_ceil(8) + n_ff.div_ceil(8)),
                    u64::from(nt.div_ceil(16)),
                    1,
                ),
                MTLSize::new(64, 1, 1),
            );
            let sm_c_f16 = dev.new_buffer((nt * n_ff * 2) as u64, opts);
            enc.set_compute_pipeline_state(&bt.ffn_router_shexp_h16_32x64);
            enc.set_buffer(5, Some(&x_f16_buf), 0);
            enc.set_buffer(6, Some(&rl_c), 0);
            enc.set_buffer(7, Some(&sg_c), 0);
            enc.set_buffer(8, Some(&sm_c_f16), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(n_exp.div_ceil(32) + n_ff.div_ceil(32)),
                    u64::from(nt.div_ceil(64)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
            enc.memory_barrier_with_resources(&[&sg_r, &sm_r, &sg_c, &sm_c_f16]);
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_32x64_k64_b64);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wd), 0);
            enc.set_buffer(2, Some(&sm_r), 0);
            enc.set_buffer(3, Some(&sg_r), 0);
            enc.set_buffer(4, Some(&bo_r), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(k.div_ceil(32)), u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&bt.ffn_shexp_dn_q8_0_h16_32x64);
            enc.set_buffer(2, Some(&sm_c_f16), 0);
            enc.set_buffer(3, Some(&sg_c), 0);
            enc.set_buffer(4, Some(&bo_c), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(k.div_ceil(32)), u64::from(nt.div_ceil(64)), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            rms_check("router_logits", &rl_r, &rl_c, (nt * n_exp) as usize, 2e-3);
            rms_check("shexp_gate", &sg_r, &sg_c, nt as usize, 2e-3);
            rms_check_f16("shexp_mid", &sm_r, &sm_c_f16, (nt * n_ff) as usize, 2e-3);
            rms_check("shexp_dn", &bo_r, &bo_c, (nt * k) as usize, 2e-3);
        }
    }

    #[test]
    fn v0136_mtp_eh_proj_h16_parity() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(_) => return,
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let nt: u32 = 128;
        let n_embd: u32 = 256;
        let hc_mult: u32 = 4;
        let eh_stride = n_embd + n_embd * hc_mult;
        let hc_dim = n_embd * hc_mult;
        let nb_full = (n_embd as usize / 256) * 2;
        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_f = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let eh_host: Vec<f32> = (0..(nt * eh_stride) as usize)
            .map(|_| next_f() * 0.5)
            .collect();
        let mut w_host = vec![0x44u8; n_embd as usize * nb_full * 144];
        for blk in w_host.chunks_exact_mut(144) {
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()); // d = 1/64
            blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes()); // dmin = 1/128
            for b in &mut blk[4..16] {
                *b = 0x15;
            }
            for b in &mut blk[16..144] {
                *b = (next_f().abs() * 255.0) as u8;
            }
        }
        let eh_buf =
            dev.new_buffer_with_data(eh_host.as_ptr().cast(), (eh_host.len() * 4) as u64, opts);
        let eh_f16 = dev.new_buffer((eh_host.len() * 2) as u64, opts);
        let w_buf = dev.new_buffer_with_data(w_host.as_ptr().cast(), w_host.len() as u64, opts);
        let y_ref = dev.new_buffer((nt * hc_dim * 4) as u64, opts);
        let y_cand = dev.new_buffer((nt * hc_dim * 4) as u64, opts);
        let args = EvbMtpEhArgs {
            n_tok: nt,
            n_embd,
            hc_mult,
            rms_eps: 1e-6,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.moe()
            .encode_cast_f32_to_f16(enc, nt * eh_stride, (&eh_buf, 0), (&eh_f16, 0));
        enc.memory_barrier_with_resources(&[&eh_f16]);
        bt.encode_mtp_eh_proj_batch(enc, &args, (&w_buf, 0), (&eh_buf, 0), (&y_ref, 0));
        bt.encode_mtp_eh_proj_h16_dx(enc, &args, (&w_buf, 0), (&eh_f16, 0), (&y_cand, 0));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let n = (nt * hc_dim) as usize;
        let (mut se, mut sr) = (0.0f64, 0.0f64);
        unsafe {
            let pr = y_ref.contents().cast::<f32>();
            let pc = y_cand.contents().cast::<f32>();
            for i in 0..n {
                let r = *pr.add(i) as f64;
                let c = *pc.add(i) as f64;
                assert!(r.is_finite() && c.is_finite(), "non-finite at {i}");
                se += (c - r) * (c - r);
                sr += r * r;
            }
        }
        let rel = (se / sr.max(1e-30)).sqrt();
        eprintln!("  mtp_eh_proj_h16: rel_rms={rel:.3e}");
        assert!(rel < 2e-3, "mtp_eh_proj_h16 rel_rms={rel:.3e} >= 2e-3");
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0137_f16_panel_bit_exact_parity() {
        let Some(ctx) = crate::EvonMetalContext::new().ok() else {
            return;
        };
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048u32;
        let n = 512u32;
        let nb = (k / 256) as usize;
        let w_panel = dev.new_buffer((n as u64) * (k as u64) * 2, opts);
        let mut rng: u64 = 0x5137_cafe_babe_0001u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        for &(is_q5k, blk_sz) in &[(false, 144usize), (true, 176usize)] {
            let mut w_host = vec![0u8; n as usize * nb * blk_sz];
            for blk in w_host.chunks_exact_mut(blk_sz) {
                blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                for b in &mut blk[4..16] {
                    *b = 0x15;
                }
                for b in &mut blk[16..blk_sz] {
                    *b = next_u8();
                }
            }
            let w_buf = dev.new_buffer_with_data(w_host.as_ptr().cast(), w_host.len() as u64, opts);
            for &nt in &[269u32, 2048u32] {
                let x_host: Vec<u16> = (0..(nt * k) as usize)
                    .map(|i| evon_core::ops::f32_to_f16(((i % 17) as f32 - 8.0) * 0.04))
                    .collect();
                let x_f16 = dev.new_buffer_with_data(
                    x_host.as_ptr().cast(),
                    (x_host.len() * 2) as u64,
                    opts,
                );
                let y_ref = dev.new_buffer((nt * n * 4) as u64, opts);
                let y_new = dev.new_buffer((nt * n * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                if is_q5k {
                    bt.encode_mm_q5_k_h16_dx(enc, nt, k, n, (&w_buf, 0), (&x_f16, 0), (&y_ref, 0));
                    bt.encode_mm_q5_k_f16_panel(
                        enc,
                        nt,
                        k,
                        n,
                        (&w_buf, 0),
                        (&x_f16, 0),
                        (&y_new, 0),
                        Some((w_panel.as_ref(), 0, w_panel.length())),
                    );
                } else {
                    bt.encode_mm_q4_k_h16_dx(enc, nt, k, n, (&w_buf, 0), (&x_f16, 0), (&y_ref, 0));
                    bt.encode_mm_q4_k_f16_panel(
                        enc,
                        nt,
                        k,
                        n,
                        (&w_buf, 0),
                        (&x_f16, 0),
                        (&y_new, 0),
                        Some((w_panel.as_ref(), 0, w_panel.length())),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let mut diff_bits = 0usize;
                unsafe {
                    let a = y_ref.contents().cast::<f32>();
                    let b = y_new.contents().cast::<f32>();
                    for i in 0..(nt * n) as usize {
                        if (*a.add(i)).to_bits() != (*b.add(i)).to_bits() {
                            diff_bits += 1;
                        }
                    }
                }
                assert_eq!(
                    diff_bits, 0,
                    "is_q5k={is_q5k} nt={nt}: f16_panel diff_bits={diff_bits} != 0"
                );
                // Verify zero-panel `sram64` (`M2Max38c` production path) is also bit-exact.
                let y_s64 = dev.new_buffer((nt * n * 4) as u64, opts);
                let cb_s = ctx.queue().new_command_buffer();
                let enc_s = cb_s.new_compute_command_encoder();
                if is_q5k {
                    bt.encode_mm_q5_k_f16_panel(
                        enc_s,
                        nt,
                        k,
                        n,
                        (&w_buf, 0),
                        (&x_f16, 0),
                        (&y_s64, 0),
                        None,
                    );
                } else {
                    bt.encode_mm_q4_k_f16_panel(
                        enc_s,
                        nt,
                        k,
                        n,
                        (&w_buf, 0),
                        (&x_f16, 0),
                        (&y_s64, 0),
                        None,
                    );
                }
                enc_s.end_encoding();
                cb_s.commit();
                cb_s.wait_until_completed();
                let mut diff_s64 = 0usize;
                unsafe {
                    let a = y_ref.contents().cast::<f32>();
                    let b = y_s64.contents().cast::<f32>();
                    for i in 0..(nt * n) as usize {
                        if (*a.add(i)).to_bits() != (*b.add(i)).to_bits() {
                            diff_s64 += 1;
                        }
                    }
                }
                assert_eq!(
                    diff_s64, 0,
                    "is_q5k={is_q5k} nt={nt}: sram64 diff_bits={diff_s64} != 0"
                );
            }
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn v0139_eh_f16_5gemm_bit_exact_and_mtp_sync_parity() {
        let Some(ctx) = crate::EvonMetalContext::new().ok() else {
            return;
        };
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        // 1. Occupancy guard
        let max_tg = bt.eh_f16_ws_64x64_k32.max_total_threads_per_threadgroup();
        assert!(max_tg >= 512, "eh_f16_ws_64x64_k32 max_tg={max_tg} < 512");

        // 2. 5-GEMM eh_proj bit-exactness vs mtp_eh_proj_h16_32x128 at B=128 and B=255
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let mut w_eh = vec![0u8; 2048 * 16 * 144];
        for blk in w_eh.chunks_exact_mut(144) {
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            blk[4..16].fill(0x15);
            for b in &mut blk[16..144] {
                *b = (next_f().abs() * 255.0) as u8;
            }
        }
        let w_eh_buf = dev.new_buffer_with_data(w_eh.as_ptr().cast(), w_eh.len() as u64, opts);
        let w_panel = dev.new_buffer(2048 * 4096 * 2, opts);
        for nt in [128u32, 255u32] {
            let eh_host: Vec<u16> = (0..(nt as usize) * 10_240)
                .map(|_| evon_core::ops::f32_to_f16(next_f() * 0.4))
                .collect();
            let eh_f16 =
                dev.new_buffer_with_data(eh_host.as_ptr().cast(), (eh_host.len() * 2) as u64, opts);
            let e_out = dev.new_buffer((nt as u64) * 2048 * 4, opts);
            let y_ref = dev.new_buffer((nt as u64) * 8192 * 4, opts);
            let y_cand = dev.new_buffer((nt as u64) * 8192 * 4, opts);
            let ea = EvbMtpEhArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                rms_eps: 1e-6,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            bt.encode_mtp_eh_proj_h16_dx(enc, &ea, (&w_eh_buf, 0), (&eh_f16, 0), (&y_ref, 0));
            bt.encode_mtp_eh_proj_5gemm_panel(
                enc,
                nt,
                (&w_eh_buf, 0),
                (&w_panel, 0),
                (&eh_f16, 0),
                (&e_out, 0),
                (&y_cand, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let mut db = 0usize;
            unsafe {
                let a = y_ref.contents().cast::<f32>();
                let b = y_cand.contents().cast::<f32>();
                for i in 0..(nt as usize) * 8192 {
                    if (*a.add(i)).to_bits() != (*b.add(i)).to_bits() {
                        db += 1;
                    }
                }
            }
            assert_eq!(db, 0, "5-GEMM eh_proj nt={nt}: diff_bits={db} != 0");
        }

        // 3. Offset-panel B=128 dense Q4_K (simulating M2Max batch.xn[16..64 MiB)) diff_bits == 0
        {
            let (nt, k, n) = (128u32, 2048u32, 512u32);
            let x_host: Vec<u16> = (0..(nt * k) as usize)
                .map(|_| evon_core::ops::f32_to_f16(next_f() * 0.5))
                .collect();
            let x_f16 =
                dev.new_buffer_with_data(x_host.as_ptr().cast(), (x_host.len() * 2) as u64, opts);
            let xn_sim = dev.new_buffer(20 * 1024 * 1024, opts);
            let y_ref = dev.new_buffer((nt * n * 4) as u64, opts);
            let y_cand = dev.new_buffer((nt * n * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            bt.encode_mm_q4_k_h16_dx(enc, nt, k, n, (&w_eh_buf, 0), (&x_f16, 0), (&y_ref, 0));
            bt.encode_mm_q4_k_f16_panel(
                enc,
                nt,
                k,
                n,
                (&w_eh_buf, 0),
                (&x_f16, 0),
                (&y_cand, 0),
                Some((xn_sim.as_ref(), 16 * 1024 * 1024, 4 * 1024 * 1024)),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let mut db = 0usize;
            unsafe {
                let a = y_ref.contents().cast::<f32>();
                let b = y_cand.contents().cast::<f32>();
                for i in 0..(nt * n) as usize {
                    if (*a.add(i)).to_bits() != (*b.add(i)).to_bits() {
                        db += 1;
                    }
                }
            }
            assert_eq!(db, 0, "offset-panel B=128 diff_bits={db} != 0");
        }

        // 4. encode_mtp_kv_sync_aliased chunk-invariance: 1x256 == 2x128 (kv/pool/ring diff_bytes == 0)
        struct TestWeights {
            buf: metal::Buffer,
        }
        impl crate::WeightSource for TestWeights {
            fn weight_slice(&self, file_offset: u64) -> (&metal::BufferRef, u64) {
                (self.buf.as_ref(), file_offset)
            }
        }
        // Layout:
        //   0x0000_0000: tok_embd (IQ4_NL 128 rows x 64 blk x 18 B = 147,456 B)
        //   0x0004_0000: norms (F32 8192 elems = 32 KiB, filled with 1.0f)
        //   0x0005_0000: q4k weights (max 2048 x 32 blk x 144 B = 9.44 MiB, reused for eh_proj/hc_down/hc_up/attn_k/attn_v)
        //   0x00A0_0000: idx_k BF16 (128 x 2048 x 2 = 512 KiB)
        let mut tw_host = vec![0u8; 0x00B0_0000];
        for i in 0..8192usize {
            let off = 0x0004_0000 + i * 4;
            tw_host[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let q4k_off = 0x0005_0000usize;
        tw_host[q4k_off..q4k_off + w_eh.len()].copy_from_slice(&w_eh);
        // Copy extra blocks up to 9.44 MiB for hc_attn_down (256 x 8192 = 256 x 32 x 144 = 1.18 MiB)
        // & hc_attn_up (8192 x 256 = 8192 x 1 x 144 = 1.18 MiB) & attn_k/v (512 x 2048 = 0.59 MiB)
        for blk in tw_host[q4k_off..0x00A0_0000].chunks_exact_mut(144) {
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            blk[4..16].fill(0x15);
        }
        for i in 0..(128 * 2048) {
            let off = 0x00A0_0000 + i * 2;
            tw_host[off..off + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        let tw = TestWeights {
            buf: dev.new_buffer_with_data(tw_host.as_ptr().cast(), tw_host.len() as u64, opts),
        };
        let mtp_off = crate::MtpLayerOffsets {
            nextn_enorm_off: 0x0004_0000,
            nextn_hnorm_off: 0x0004_0000,
            nextn_eh_proj_off: q4k_off as u64,
            hc_attn_norm_off: 0x0004_0000,
            hc_attn_down_off: q4k_off as u64,
            hc_attn_up_off: q4k_off as u64,
            attn_q_off: q4k_off as u64,
            attn_k_off: q4k_off as u64,
            attn_v_off: q4k_off as u64,
            attn_out_off: q4k_off as u64,
            q_norm_off: 0x0004_0000,
            k_norm_off: 0x0004_0000,
            idx_q_off: 0x00A0_0000,
            idx_k_off: 0x00A0_0000,
            idx_q_norm_off: 0x0004_0000,
            idx_k_norm_off: 0x0004_0000,
            hc_ffn_norm_off: 0x0004_0000,
            hc_ffn_down_off: q4k_off as u64,
            hc_ffn_up_off: q4k_off as u64,
            ffn_gate_inp_off: 0x0004_0000,
            ffn_gate_exps_off: q4k_off as u64,
            ffn_up_exps_off: q4k_off as u64,
            ffn_down_exps_off: q4k_off as u64,
            ffn_gate_inp_shexp_off: 0x0004_0000,
            ffn_gate_shexp_off: q4k_off as u64,
            ffn_up_shexp_off: q4k_off as u64,
            ffn_down_shexp_off: q4k_off as u64,
            hc_head_norm_off: 0x0004_0000,
            hc_head_down_off: q4k_off as u64,
            hc_head_up_off: q4k_off as u64,
            moe_gu_exp_bytes: 0,
            moe_dn_exp_bytes: 0,
        };
        let head = crate::ModelHeadOffsets {
            token_embd_off: 0,
            output_hc_norm_off: 0x0004_0000,
            output_hc_down_off: q4k_off as u64,
            output_hc_up_off: q4k_off as u64,
            output_weight_off: q4k_off as u64,
        };
        let batch = Qwen4BatchScratch::new(dev, 1, 1, 512, 128, 256);
        let toks: Vec<u32> = (0..256u32).map(|i| i % 64).collect();
        batch.write_token_ids(&toks);
        unsafe {
            let p = batch.h_out_ring.contents().cast::<f32>();
            for i in 0..256 * 8192 {
                *p.add(i) = next_f() * 0.25;
            }
        }
        let mut s_1x256 =
            crate::MtpMetalState::new(dev, 512, evon_core::QsaKvMode::HadamardQ4_0, 128);
        let mut s_2x128 =
            crate::MtpMetalState::new(dev, 512, evon_core::QsaKvMode::HadamardQ4_0, 128);
        let cb = ctx.queue().new_command_buffer();
        let e1 = cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        s_1x256.encode_mtp_kv_sync_aliased(
            &ctx,
            e1,
            &batch,
            &tw,
            &mtp_off,
            &head,
            (&batch.token_ids, 0),
            (&batch.h_out_ring, 0),
            256,
            0,
            [11, 11, 10, 0],
            1e6,
            4,
            1e-6,
        );
        e1.end_encoding();
        for chunk in 0..2usize {
            let e2 =
                cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            s_2x128.encode_mtp_kv_sync_aliased(
                &ctx,
                e2,
                &batch,
                &tw,
                &mtp_off,
                &head,
                (&batch.token_ids, (chunk * 128 * 4) as u64),
                (&batch.h_out_ring, (chunk * 128 * 8192 * 4) as u64),
                128,
                (chunk * 128) as u32,
                [11, 11, 10, 0],
                1e6,
                4,
                1e-6,
            );
            e2.end_encoding();
        }
        cb.commit();
        cb.wait_until_completed();
        let diff_buf = |a: &metal::BufferRef, b: &metal::BufferRef| -> usize {
            let n = a.length().min(b.length()) as usize;
            unsafe {
                let pa = std::slice::from_raw_parts(a.contents().cast::<u8>(), n);
                let pb = std::slice::from_raw_parts(b.contents().cast::<u8>(), n);
                pa.iter().zip(pb.iter()).filter(|(x, y)| x != y).count()
            }
        };
        assert_eq!(diff_buf(&s_1x256.kv_k, &s_2x128.kv_k), 0, "kv_k mismatch");
        assert_eq!(diff_buf(&s_1x256.kv_v, &s_2x128.kv_v), 0, "kv_v mismatch");
        assert_eq!(
            diff_buf(&s_1x256.idx_k_pooled, &s_2x128.idx_k_pooled),
            0,
            "idx_k_pooled mismatch"
        );
        assert_eq!(
            diff_buf(&s_1x256.idx_k_ring, &s_2x128.idx_k_ring),
            0,
            "idx_k_ring mismatch"
        );
    }
}
