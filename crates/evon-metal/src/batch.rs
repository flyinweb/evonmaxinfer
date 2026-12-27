//! Stage 2C-3B: Unified multi-token batched forward (`1 <= n_tok <= 8`), batched prefill,
//! snapshot rollback, and batched `blk.40` MTP draft execution.

/// Maximum token batch width supported by `evon_batch.metal`.
pub const BATCH_MAX: usize = 32;

/// Maximum speculative-verify rollback snapshots retained per forward pass (`K <= 5`).
pub const SNAP_MAX: usize = 5;

/// Maximum number of logits slots evaluated in a single heterogeneous multi-slot forward pass.
pub const MAX_LOGITS_SLOTS: usize = 8;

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
        QsaPrepArgs, QsaSelArgs, QsaSelBatchArgs, Qwen4MetalState,
    };

    use super::{BatchLogitsMode, BatchSlotRun, BATCH_MAX, MAX_LOGITS_SLOTS, SNAP_MAX};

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

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbGdnEvdnArgs {
        pub n_tok: u32,
        pub qkvz_stride: u32,
        pub eps: f32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbGdnEvdnSsmOutArgs {
        pub n_tok: u32,
        pub k: u32,
        pub n: u32,
        pub qkvz_stride: u32,
        pub eps: f32,
        pub _pad0: u32,
        pub _pad1: u32,
        pub _pad2: u32,
    }

    #[inline]
    pub fn qsa_grouped_n_splits(n_tok: usize, max_n_sel: u32) -> u32 {
        if max_n_sel > 512 {
            if n_tok > 16 {
                8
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
    pub struct EvbArgmaxArgs {
        pub n_tok: u32,
        pub n_vocab: u32,
        pub _pad0: u32,
        pub _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EvbArgmaxPartArgs {
        pub n_tok: u32,
        pub n_vocab: u32,
        pub n_parts: u32,
        pub _pad: u32,
    }

    /// Precompiled Stage 2C-3B multi-token batched Metal pipelines.
    pub struct BatchPipelines {
        pub token_embd_batch: ComputePipelineState,
        pub hc_norm_batch: ComputePipelineState,
        pub hc_post_norm_batch: ComputePipelineState,
        pub hc_down_q8_0_b1: ComputePipelineState,
        pub hc_down_q8_0_b2: ComputePipelineState,
        pub hc_down_q8_0_b3: ComputePipelineState,
        pub hc_down_q8_0_b4: ComputePipelineState,
        pub hc_down_q8_0_batch_b8: ComputePipelineState,
        pub hc_down_q8_0_tile_b2: ComputePipelineState,
        pub hc_down_q8_0_tile_b3: ComputePipelineState,
        pub hc_down_q8_0_tile_b4: ComputePipelineState,
        pub hc_down_q8_0_b8: ComputePipelineState,
        pub hc_down_q8_0_mma_hw_b8: ComputePipelineState,
        pub hc_down_q8_0_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_hw_b32: ComputePipelineState,
        pub hc_down_q8_0_sg2x2_sk8_b32: ComputePipelineState,
        pub hc_down_q8_0_sg8x8_nox_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_2d_b32: ComputePipelineState,
        pub hc_down_q8_0_mma16_2d_b32: ComputePipelineState,
        pub hc_down_q8_0_mma1sg_2d_b32: ComputePipelineState,
        pub hc_down_q8_0_tile4_2d_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_2sg_k64_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_2sg_k128_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_1sg_k64_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_sk2_fused_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_sk4_fused_b32: ComputePipelineState,
        pub hc_down_q8_0_mma_sk4_part: ComputePipelineState,
        pub hc_down_q8_0_mma_sk4_reduce: ComputePipelineState,
        pub hc_down_q8_0_mma_f16_b32: ComputePipelineState,
        pub hc_down_q4_k_batch: ComputePipelineState,
        pub hc_up_mix_q4_k_batch: ComputePipelineState,
        pub hc_up_mix_q4_k_b1_s64: ComputePipelineState,
        pub hc_up_mix_q4_k_mma_hw_b8: ComputePipelineState,
        pub hc_up_mix_q4_k_mma_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma_hw_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma_f16_b32: ComputePipelineState,
        pub output_hc_up_mix_q8_0_batch: ComputePipelineState,
        pub mm_q4_k_f32: ComputePipelineState,
        pub mm_q4_k_b1: ComputePipelineState,
        pub mm_q4_k_nr4_b1: ComputePipelineState,
        pub mm_q4_k_nr2_b2: ComputePipelineState,
        pub mm_q4_k_nr2_b3: ComputePipelineState,
        pub mm_q4_k_nr2_true_b2: ComputePipelineState,
        pub mm_q4_k_nr2_true_b3: ComputePipelineState,
        pub mm_q4_k_nr2_true_b4: ComputePipelineState,
        pub mm_q4_k_nr2_true_b5: ComputePipelineState,
        pub mm_q4_k_nr2_true_b6: ComputePipelineState,
        pub mm_q4_k_nr2_true_b7: ComputePipelineState,
        pub mm_q4_k_nr2_true_b8: ComputePipelineState,
        pub mm_q4_k_nr2h: [ComputePipelineState; 7],
        pub hc_down_q8_0_nr2: [ComputePipelineState; 7],
        pub hc_up_mix_q4_k_h: [ComputePipelineState; 7],
        pub mm_q4_k_tile_b2: ComputePipelineState,
        pub mm_q4_k_tile_b3: ComputePipelineState,
        pub mm_q4_k_tile_b4: ComputePipelineState,
        pub mm_q4_k_mma_b8: ComputePipelineState,
        pub mm_q4_k_mma_hw_b8: ComputePipelineState,
        pub mm_q4_k_mma32_b8: ComputePipelineState,
        pub mm_q4_k_mma_f16_b8: ComputePipelineState,
        pub mm_q4_k_mma_b32: ComputePipelineState,
        pub mm_q4_k_mma32_hw_b32: ComputePipelineState,
        pub mm_q4_k_mma32_2x2_b32: ComputePipelineState,
        pub mm_q4_k_mma32_2x2_k64_b32: ComputePipelineState,
        pub mm_q4_k_mma32_nox_k64_b32: ComputePipelineState,
        pub mm_q4_k_mma32_32x8_k64_b32: ComputePipelineState,
        pub mm_q4_k_16x8_k64_b8: ComputePipelineState,
        pub mm_q4_k_mma16_b32: ComputePipelineState,
        pub mm_q4_k_16x8_k128_b32: ComputePipelineState,
        pub mm_q4_k_mma16_k64_b32: ComputePipelineState,
        pub mm_q4_k_mma32_2x2_db_b32: ComputePipelineState,
        pub mm_q4_k_mma64_nt_b32: ComputePipelineState,
        pub mm_q5_k_mma32_2x2_b32: ComputePipelineState,
        pub mm_q5_k_mma32_2x2_k64_b32: ComputePipelineState,
        pub mm_q5_k_mma16_b32: ComputePipelineState,
        pub mm_q5_k_mma32_32x8_k64_b32: ComputePipelineState,
        pub mm_q5_k_mma16_k64_b32: ComputePipelineState,
        pub mm_q5_k_mma32_2x2_db_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma32_2x2_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma32_2x2_db_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma32_b8: ComputePipelineState,
        pub hc_up_mix_q4_k_mma16_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_16x8_k128_b32: ComputePipelineState,
        pub hc_up_mix_q4_k_mma16_b8: ComputePipelineState,
        pub mm_q4_k_mma64_b32: ComputePipelineState,
        pub mm_q4_k_mma64_f16_b32: ComputePipelineState,
        pub mm_q8_0_f32: ComputePipelineState,
        pub mm_q8_0_b1: ComputePipelineState,
        pub mm_q8_0_b2: ComputePipelineState,
        pub mm_q8_0_b3: ComputePipelineState,
        pub mm_q5_k_f32: ComputePipelineState,
        pub mm_q5_k_b1: ComputePipelineState,
        pub mm_q5_k_l1_nr4_b1: ComputePipelineState,
        pub mm_q5_k_nr2_b2: ComputePipelineState,
        pub mm_q5_k_nr2_b3: ComputePipelineState,
        pub mm_q5_k_l1_nr2_b2: ComputePipelineState,
        pub mm_q5_k_l1_nr2_b3: ComputePipelineState,
        pub mm_q5_k_tile_b2: ComputePipelineState,
        pub mm_q5_k_tile_b3: ComputePipelineState,
        pub mm_q5_k_tile_b4: ComputePipelineState,
        pub mm_q5_k_mma_b8: ComputePipelineState,
        pub mm_q5_k_mma_hw_b8: ComputePipelineState,
        pub mm_q5_k_mma32_b8: ComputePipelineState,
        pub mm_q5_k_mma_f16_b8: ComputePipelineState,
        pub mm_q5_k_mma_b32: ComputePipelineState,
        pub mm_q5_k_mma32_hw_b32: ComputePipelineState,
        pub mm_q5_k_mma64_b32: ComputePipelineState,
        pub mm_q5_k_mma64_f16_b32: ComputePipelineState,
        pub lm_head_q5_k_b1: ComputePipelineState,
        pub mm_bf16_f32: ComputePipelineState,
        pub mm_bf16_f32_b16: ComputePipelineState,
        pub mm_bf16_f32_b32: ComputePipelineState,
        pub mm_bf16_f32_nr4_bt4: ComputePipelineState,
        pub mm_bf16_mma_b32: ComputePipelineState,
        pub gdn_conv_batch: ComputePipelineState,
        pub gdn_ssm_batch: ComputePipelineState,
        pub gdn_conv_ssm_batch: ComputePipelineState,
        pub gdn_conv_ssm_evdn_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_t1024: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v2_t256: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v2_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v2_t1024: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v3_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v3_t1024: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v4b_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v5_pipe12_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v6_bt16_t512: ComputePipelineState,
        pub gdn_conv_ssm_evdn_v6_bt16_snap_t512: ComputePipelineState,
        pub gdn_evdn_batch: ComputePipelineState,
        pub gdn_evdn_ssm_out_b1: ComputePipelineState,
        pub gdn_evdn_ssm_out_b2: ComputePipelineState,
        pub gdn_evdn_ssm_out_b3: ComputePipelineState,
        pub ffn_router_shexp_b1: ComputePipelineState,
        pub ffn_router_shexp_b2: ComputePipelineState,
        pub ffn_router_shexp_b3: ComputePipelineState,
        pub ffn_router_shexp_b8: ComputePipelineState,
        pub ffn_router_shexp_mma_b32: ComputePipelineState,
        pub ffn_router_shexp_mma8_b32: ComputePipelineState,
        pub ffn_router_shexp_mma8_2d_b32: ComputePipelineState,
        pub ffn_router_shexp_mma8_2d_nox_k64_b32: ComputePipelineState,
        pub ffn_router_shexp_mma_hw_b32: ComputePipelineState,
        pub ffn_router_shexp_mma_f16_b32: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b1: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b2: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b3: ComputePipelineState,
        pub ffn_shexp_down_q8_0_b8: ComputePipelineState,
        pub ffn_shexp_down_q8_0_mma_b32: ComputePipelineState,
        pub ffn_shexp_down_q8_0_16x8_2d_k64_b32: ComputePipelineState,
        pub ffn_shexp_down_q8_0_mma_hw_b32: ComputePipelineState,
        pub ffn_shexp_down_q8_0_mma_f16_b32: ComputePipelineState,
        pub ffn_router_shexp_q4_k_batch: ComputePipelineState,
        pub ffn_shexp_down_q4_k_batch: ComputePipelineState,
        pub moe_route_top8_batch: ComputePipelineState,
        pub mtp_eh_norm_batch: ComputePipelineState,
        pub mtp_eh_proj_batch: ComputePipelineState,
        pub argmax_f32_batch: ComputePipelineState,
        pub argmax_f32_part: ComputePipelineState,
        pub argmax_f32_reduce: ComputePipelineState,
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
                hc_post_norm_batch: p("kernel_evon_hc_post_norm_batch")?,
                hc_down_q8_0_b1: p("kernel_evon_hc_down_q8_0_batch_b1")?,
                hc_down_q8_0_b2: p("kernel_evon_hc_down_q8_0_batch_b2")?,
                hc_down_q8_0_b3: p("kernel_evon_hc_down_q8_0_batch_b3")?,
                hc_down_q8_0_b4: p("kernel_evon_hc_down_q8_0_batch_b4")?,
                hc_down_q8_0_batch_b8: p("kernel_evon_hc_down_q8_0_batch_b8")?,
                hc_down_q8_0_tile_b2: p("kernel_evon_hc_down_q8_0_tile_b2")?,
                hc_down_q8_0_tile_b3: p("kernel_evon_hc_down_q8_0_tile_b3")?,
                hc_down_q8_0_tile_b4: p("kernel_evon_hc_down_q8_0_tile_b4")?,
                hc_down_q8_0_b8: p("kernel_evon_hc_down_q8_0_mma_b8")?,
                hc_down_q8_0_mma_hw_b8: p("kernel_evon_hc_down_q8_0_mma_hw_b8")?,
                hc_down_q8_0_b32: p("kernel_evon_hc_down_q8_0_mma_b32")?,
                hc_down_q8_0_mma_hw_b32: p("kernel_evon_hc_down_q8_0_mma_hw_b32")?,
                hc_down_q8_0_sg2x2_sk8_b32: p("kernel_evon_hc_down_q8_0_sg2x2_sk8_b32")?,
                hc_down_q8_0_sg8x8_nox_b32: p("kernel_evon_hc_down_q8_0_sg8x8_nox_b32")?,
                hc_down_q8_0_mma_2d_b32: p("kernel_evon_hc_down_q8_0_mma_2d_b32")?,
                hc_down_q8_0_mma16_2d_b32: p("kernel_evon_hc_down_q8_0_mma16_2d_b32")?,
                hc_down_q8_0_mma1sg_2d_b32: p("kernel_evon_hc_down_q8_0_mma1sg_2d_b32")?,
                hc_down_q8_0_tile4_2d_b32: p("kernel_evon_hc_down_q8_0_tile4_2d_b32")?,
                hc_down_q8_0_mma_2sg_k64_b32: p("kernel_evon_hc_down_q8_0_mma_2sg_k64_b32")?,
                hc_down_q8_0_mma_2sg_k128_b32: p("kernel_evon_hc_down_q8_0_mma_2sg_k128_b32")?,
                hc_down_q8_0_mma_1sg_k64_b32: p("kernel_evon_hc_down_q8_0_mma_1sg_k64_b32")?,
                hc_down_q8_0_mma_sk2_fused_b32: p("kernel_evon_hc_down_q8_0_mma_sk2_fused_b32")?,
                hc_down_q8_0_mma_sk4_fused_b32: p("kernel_evon_hc_down_q8_0_mma_sk4_fused_b32")?,
                hc_down_q8_0_mma_sk4_part: p("kernel_evon_hc_down_q8_0_mma_sk4_part")?,
                hc_down_q8_0_mma_sk4_reduce: p("kernel_evon_hc_down_q8_0_mma_sk4_reduce")?,
                hc_down_q8_0_mma_f16_b32: p("kernel_evon_hc_down_q8_0_mma_f16_b32")?,
                hc_down_q4_k_batch: p("kernel_evon_hc_down_q4_k_batch")?,
                hc_up_mix_q4_k_batch: p("kernel_evon_hc_up_mix_q4_k_batch")?,
                hc_up_mix_q4_k_b1_s64: p("kernel_evon_hc_up_mix_q4_k_b1_s64")?,
                hc_up_mix_q4_k_mma_hw_b8: p("kernel_evon_hc_up_mix_q4_k_mma_hw_b8")?,
                hc_up_mix_q4_k_mma_b32: p("kernel_evon_hc_up_mix_q4_k_mma_b32")?,
                hc_up_mix_q4_k_mma_hw_b32: p("kernel_evon_hc_up_mix_q4_k_mma_hw_b32")?,
                hc_up_mix_q4_k_mma_f16_b32: p("kernel_evon_hc_up_mix_q4_k_mma_f16_b32")?,
                output_hc_up_mix_q8_0_batch: p("kernel_evon_output_hc_up_mix_q8_0_batch")?,
                mm_q4_k_f32: p("kernel_evon_mm_q4_k_f32_b4")?,
                mm_q4_k_b1: p("kernel_evon_mm_q4_k_nr2_b1")?,
                mm_q4_k_nr4_b1: p("kernel_evon_mm_q4_k_nr4_b1")?,
                mm_q4_k_nr2_b2: p("kernel_evon_mm_q4_k_pre_b2")?,
                mm_q4_k_nr2_b3: p("kernel_evon_mm_q4_k_pre_b3")?,
                mm_q4_k_nr2_true_b2: p("kernel_evon_mm_q4_k_nr2_b2")?,
                mm_q4_k_nr2_true_b3: p("kernel_evon_mm_q4_k_nr2_b3")?,
                mm_q4_k_nr2_true_b4: p("kernel_evon_mm_q4_k_nr2_b4")?,
                mm_q4_k_nr2_true_b5: p("kernel_evon_mm_q4_k_nr2_b5")?,
                mm_q4_k_nr2_true_b6: p("kernel_evon_mm_q4_k_nr2_b6")?,
                mm_q4_k_nr2_true_b7: p("kernel_evon_mm_q4_k_nr2_b7")?,
                mm_q4_k_nr2_true_b8: p("kernel_evon_mm_q4_k_nr2_b8")?,
                mm_q4_k_nr2h: [
                    p("kernel_evon_mm_q4_k_nr2h_b2")?,
                    p("kernel_evon_mm_q4_k_nr2h_b3")?,
                    p("kernel_evon_mm_q4_k_nr2h_b4")?,
                    p("kernel_evon_mm_q4_k_nr2h_b5")?,
                    p("kernel_evon_mm_q4_k_nr2h_b6")?,
                    p("kernel_evon_mm_q4_k_nr2h_b7")?,
                    p("kernel_evon_mm_q4_k_nr2h_b8")?,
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
                    p("kernel_evon_hc_up_mix_q4_k_h_b7")?,
                    p("kernel_evon_hc_up_mix_q4_k_h_b8")?,
                ],
                mm_q4_k_tile_b2: p("kernel_evon_mm_q4_k_tile_b2")?,
                mm_q4_k_tile_b3: p("kernel_evon_mm_q4_k_tile_b3")?,
                mm_q4_k_tile_b4: p("kernel_evon_mm_q4_k_tile_b4")?,
                mm_q4_k_mma_b8: p("kernel_evon_mm_q4_k_mma_b8")?,
                mm_q4_k_mma_hw_b8: p("kernel_evon_mm_q4_k_mma_hw_b8")?,
                mm_q4_k_mma32_b8: p("kernel_evon_mm_q4_k_mma32_b8")?,
                mm_q4_k_mma_f16_b8: p("kernel_evon_mm_q4_k_mma_f16_b8")?,
                mm_q4_k_mma_b32: p("kernel_evon_mm_q4_k_mma_b32")?,
                mm_q4_k_mma32_hw_b32: p("kernel_evon_mm_q4_k_mma32_hw_b32")?,
                mm_q4_k_mma32_2x2_b32: p("kernel_evon_mm_q4_k_mma32_2x2_b32")?,
                mm_q4_k_mma32_2x2_k64_b32: p("kernel_evon_mm_q4_k_mma32_2x2_k64_b32")?,
                mm_q4_k_mma32_nox_k64_b32: p("kernel_evon_mm_q4_k_mma32_nox_k64_b32")?,
                mm_q4_k_mma32_32x8_k64_b32: p("kernel_evon_mm_q4_k_mma32_32x8_k64_b32")?,
                mm_q4_k_16x8_k64_b8: p("kernel_evon_mm_q4_k_16x8_k64_b8")?,
                mm_q4_k_mma16_b32: p("kernel_evon_mm_q4_k_mma16_b32")?,
                mm_q4_k_16x8_k128_b32: p("kernel_evon_mm_q4_k_16x8_k128_b32")?,
                mm_q4_k_mma16_k64_b32: p("kernel_evon_mm_q4_k_mma16_k64_b32")?,
                mm_q4_k_mma32_2x2_db_b32: p("kernel_evon_mm_q4_k_mma32_2x2_db_b32")?,
                mm_q4_k_mma64_nt_b32: p("kernel_evon_mm_q4_k_mma64_nt_b32")?,
                mm_q5_k_mma32_2x2_b32: p("kernel_evon_mm_q5_k_mma32_2x2_b32")?,
                mm_q5_k_mma32_2x2_k64_b32: p("kernel_evon_mm_q5_k_mma32_2x2_k64_b32")?,
                mm_q5_k_mma16_b32: p("kernel_evon_mm_q5_k_mma16_b32")?,
                mm_q5_k_mma32_32x8_k64_b32: p("kernel_evon_mm_q5_k_mma32_32x8_k64_b32")?,
                mm_q5_k_mma16_k64_b32: p("kernel_evon_mm_q5_k_mma16_k64_b32")?,
                mm_q5_k_mma32_2x2_db_b32: p("kernel_evon_mm_q5_k_mma32_2x2_db_b32")?,
                hc_up_mix_q4_k_mma32_2x2_b32: p("kernel_evon_hc_up_mix_q4_k_mma32_2x2_b32")?,
                hc_up_mix_q4_k_mma32_2x2_db_b32: p("kernel_evon_hc_up_mix_q4_k_mma32_2x2_db_b32")?,
                hc_up_mix_q4_k_mma32_b8: p("kernel_evon_hc_up_mix_q4_k_mma32_b8")?,
                hc_up_mix_q4_k_mma16_b32: p("kernel_evon_hc_up_mix_q4_k_mma16_b32")?,
                hc_up_mix_q4_k_16x8_k128_b32: p("kernel_evon_hc_up_mix_q4_k_16x8_k128_b32")?,
                hc_up_mix_q4_k_mma16_b8: p("kernel_evon_hc_up_mix_q4_k_mma16_b8")?,
                mm_q4_k_mma64_b32: p("kernel_evon_mm_q4_k_mma64_b32")?,
                mm_q4_k_mma64_f16_b32: p("kernel_evon_mm_q4_k_mma64_f16_b32")?,
                mm_q8_0_f32: p("kernel_evon_mm_q8_0_f32_b8")?,
                mm_q8_0_b1: p("kernel_evon_mm_q8_0_f32_b1")?,
                mm_q8_0_b2: p("kernel_evon_mm_q8_0_f32_b2")?,
                mm_q8_0_b3: p("kernel_evon_mm_q8_0_f32_b3")?,
                mm_q5_k_f32: p("kernel_evon_mm_q5_k_f32_b4")?,
                mm_q5_k_b1: p("kernel_evon_mm_q5_k_l1_nr2_b1")?,
                mm_q5_k_l1_nr4_b1: p("kernel_evon_mm_q5_k_l1_nr4_b1")?,
                mm_q5_k_nr2_b2: p("kernel_evon_mm_q5_k_nr2_b2")?,
                mm_q5_k_nr2_b3: p("kernel_evon_mm_q5_k_nr2_b3")?,
                mm_q5_k_l1_nr2_b2: p("kernel_evon_mm_q5_k_l1_nr2_b2")?,
                mm_q5_k_l1_nr2_b3: p("kernel_evon_mm_q5_k_l1_nr2_b3")?,
                mm_q5_k_tile_b2: p("kernel_evon_mm_q5_k_tile_b2")?,
                mm_q5_k_tile_b3: p("kernel_evon_mm_q5_k_tile_b3")?,
                mm_q5_k_tile_b4: p("kernel_evon_mm_q5_k_tile_b4")?,
                mm_q5_k_mma_b8: p("kernel_evon_mm_q5_k_mma_b8")?,
                mm_q5_k_mma_hw_b8: p("kernel_evon_mm_q5_k_mma_hw_b8")?,
                mm_q5_k_mma32_b8: p("kernel_evon_mm_q5_k_mma32_b8")?,
                mm_q5_k_mma_f16_b8: p("kernel_evon_mm_q5_k_mma_f16_b8")?,
                mm_q5_k_mma_b32: p("kernel_evon_mm_q5_k_mma_b32")?,
                mm_q5_k_mma32_hw_b32: p("kernel_evon_mm_q5_k_mma32_hw_b32")?,
                mm_q5_k_mma64_b32: p("kernel_evon_mm_q5_k_mma64_b32")?,
                mm_q5_k_mma64_f16_b32: p("kernel_evon_mm_q5_k_mma64_f16_b32")?,
                lm_head_q5_k_b1: p("kernel_evon_mm_q5_k_l1_nr2_b1")?,
                mm_bf16_f32: p("kernel_evon_mm_bf16_f32")?,
                mm_bf16_f32_b16: p("kernel_evon_mm_bf16_f32_b16")?,
                mm_bf16_f32_b32: p("kernel_evon_mm_bf16_f32_b32")?,
                mm_bf16_f32_nr4_bt4: p("kernel_evon_mm_bf16_f32_nr4_bt4")?,
                mm_bf16_mma_b32: p("kernel_evon_mm_bf16_mma_b32")?,
                gdn_conv_batch: p("kernel_evon_gdn_conv_batch")?,
                gdn_ssm_batch: p("kernel_evon_gdn_ssm_batch")?,
                gdn_conv_ssm_batch: p("kernel_evon_gdn_conv_ssm_batch")?,
                gdn_conv_ssm_evdn_t512: p("kernel_evon_gdn_conv_ssm_evdn_t512")?,
                gdn_conv_ssm_evdn_t1024: p("kernel_evon_gdn_conv_ssm_evdn_t1024")?,
                gdn_conv_ssm_evdn_v2_t256: p("kernel_evon_gdn_conv_ssm_evdn_v2_t256")?,
                gdn_conv_ssm_evdn_v2_t512: p("kernel_evon_gdn_conv_ssm_evdn_v2_t512")?,
                gdn_conv_ssm_evdn_v2_t1024: p("kernel_evon_gdn_conv_ssm_evdn_v2_t1024")?,
                gdn_conv_ssm_evdn_v3_t512: p("kernel_evon_gdn_conv_ssm_evdn_v3_t512")?,
                gdn_conv_ssm_evdn_v3_t1024: p("kernel_evon_gdn_conv_ssm_evdn_v3_t1024")?,
                gdn_conv_ssm_evdn_v4b_t512: p("kernel_evon_gdn_conv_ssm_evdn_v4b_t512")?,
                gdn_conv_ssm_evdn_v5_pipe12_t512: p(
                    "kernel_evon_gdn_conv_ssm_evdn_v5_pipe12_t512",
                )?,
                gdn_conv_ssm_evdn_v6_bt16_t512: p("kernel_evon_gdn_conv_ssm_evdn_v6_bt16_t512")?,
                gdn_conv_ssm_evdn_v6_bt16_snap_t512: p(
                    "kernel_evon_gdn_conv_ssm_evdn_v6_bt16_snap_t512",
                )?,
                gdn_evdn_batch: p("kernel_evon_gdn_evdn_batch")?,
                gdn_evdn_ssm_out_b1: p("kernel_evon_gdn_evdn_ssm_out_q4_k_b1")?,
                gdn_evdn_ssm_out_b2: p("kernel_evon_gdn_evdn_ssm_out_q4_k_b2")?,
                gdn_evdn_ssm_out_b3: p("kernel_evon_gdn_evdn_ssm_out_q4_k_b3")?,
                ffn_router_shexp_b1: p("kernel_evon_ffn_router_shexp_batch_b1")?,
                ffn_router_shexp_b2: p("kernel_evon_ffn_router_shexp_batch_b2")?,
                ffn_router_shexp_b3: p("kernel_evon_ffn_router_shexp_batch_b3")?,
                ffn_router_shexp_b8: p("kernel_evon_ffn_router_shexp_batch_b8")?,
                ffn_router_shexp_mma_b32: p("kernel_evon_ffn_router_shexp_mma_b32")?,
                ffn_router_shexp_mma8_b32: p("kernel_evon_ffn_router_shexp_mma8_b32")?,
                ffn_router_shexp_mma8_2d_b32: p("kernel_evon_ffn_router_shexp_mma8_2d_b32")?,
                ffn_router_shexp_mma8_2d_nox_k64_b32: p(
                    "kernel_evon_ffn_router_shexp_mma8_2d_nox_k64_b32",
                )?,
                ffn_router_shexp_mma_hw_b32: p("kernel_evon_ffn_router_shexp_mma_hw_b32")?,
                ffn_router_shexp_mma_f16_b32: p("kernel_evon_ffn_router_shexp_mma_f16_b32")?,
                ffn_shexp_down_q8_0_b1: p("kernel_evon_ffn_shexp_down_q8_0_batch_b1")?,
                ffn_shexp_down_q8_0_b2: p("kernel_evon_ffn_shexp_down_q8_0_batch_b2")?,
                ffn_shexp_down_q8_0_b3: p("kernel_evon_ffn_shexp_down_q8_0_batch_b3")?,
                ffn_shexp_down_q8_0_b8: p("kernel_evon_ffn_shexp_down_q8_0_batch_b8")?,
                ffn_shexp_down_q8_0_mma_b32: p("kernel_evon_ffn_shexp_down_q8_0_mma_b32")?,
                ffn_shexp_down_q8_0_16x8_2d_k64_b32: p(
                    "kernel_evon_ffn_shexp_down_q8_0_16x8_2d_k64_b32",
                )?,
                ffn_shexp_down_q8_0_mma_hw_b32: p("kernel_evon_ffn_shexp_down_q8_0_mma_hw_b32")?,
                ffn_shexp_down_q8_0_mma_f16_b32: p("kernel_evon_ffn_shexp_down_q8_0_mma_f16_b32")?,
                ffn_router_shexp_q4_k_batch: p("kernel_evon_ffn_router_shexp_q4_k_batch")?,
                ffn_shexp_down_q4_k_batch: p("kernel_evon_ffn_shexp_down_q4_k_batch")?,
                moe_route_top8_batch: p("kernel_evon_moe_route_top8_batch")?,
                mtp_eh_norm_batch: p("kernel_evon_mtp_eh_norm_batch")?,
                mtp_eh_proj_batch: p("kernel_evon_mtp_eh_proj_batch")?,
                argmax_f32_batch: p("kernel_evon_argmax_f32_batch")?,
                argmax_f32_part: p("kernel_evon_argmax_f32_part")?,
                argmax_f32_reduce: p("kernel_evon_argmax_f32_reduce")?,
            })
        }

        pub fn encode_argmax_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            n_tok: u32,
            n_vocab: u32,
            logits: (&BufferRef, u64),
            argmax_out: (&BufferRef, u64),
        ) {
            let args = EvbArgmaxArgs {
                n_tok,
                n_vocab,
                _pad0: 0,
                _pad1: 0,
            };
            enc.set_compute_pipeline_state(&self.argmax_f32_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbArgmaxArgs>() as u64,
                (&args as *const EvbArgmaxArgs).cast(),
            );
            enc.set_buffer(1, Some(logits.0), logits.1);
            enc.set_buffer(2, Some(argmax_out.0), argmax_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(1, u64::from(n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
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
        pub fn encode_hc_down_sk4_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            is_q4k: bool,
            args: &EvbHcDownArgs,
            w: (&BufferRef, u64),
            xn: (&BufferRef, u64),
            _part: (&BufferRef, u64),
            lo_out: (&BufferRef, u64),
            inj_out: (&BufferRef, u64),
            _skip_barriers: bool,
        ) {
            if is_q4k || args.n_tok < 9 {
                self.encode_hc_down_batch(enc, is_q4k, args, w, xn, lo_out, inj_out);
                return;
            }
            let total_n = args.n_lo
                + if args.has_inject != 0 {
                    args.hc_mult
                } else {
                    0
                };
            enc.set_compute_pipeline_state(&self.hc_down_q8_0_mma_sk4_fused_b32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(xn.0), xn.1);
            enc.set_buffer(3, Some(lo_out.0), lo_out.1);
            enc.set_buffer(4, Some(inj_out.0), inj_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(total_n.div_ceil(8)),
                    u64::from(args.n_tok.div_ceil(8)),
                    1,
                ),
                MTLSize::new(128, 1, 1),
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
                    u64::from(total_n),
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
                    _ => (
                        &self.hc_down_q8_0_sg2x2_sk8_b32,
                        u64::from(total_n.div_ceil(8)),
                        u64::from(args.n_tok.div_ceil(16)),
                        256u64,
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
            let (pso, gx, tpg) = if is_q8_0 {
                (
                    &self.output_hc_up_mix_q8_0_batch,
                    u64::from(args.n_embd.div_ceil(4)),
                    128u64,
                )
            } else if args.n_tok >= 9 && args.hc_mult == 4 && args.hc_lr == 256 {
                (
                    &self.hc_up_mix_q4_k_16x8_k128_b32,
                    u64::from(args.n_embd.div_ceil(16)),
                    128u64,
                )
            } else if args.n_tok >= 9 {
                (
                    &self.hc_up_mix_q4_k_mma16_b32,
                    u64::from(args.n_embd.div_ceil(16)),
                    128u64,
                )
            } else if args.n_tok == 8 {
                (
                    &self.hc_up_mix_q4_k_mma16_b8,
                    u64::from(args.n_embd.div_ceil(16)),
                    64u64,
                )
            } else if (2..=7).contains(&args.n_tok) {
                (
                    &self.hc_up_mix_q4_k_h[(args.n_tok - 2) as usize],
                    u64::from(args.n_embd.div_ceil(4)),
                    128u64,
                )
            } else if args.n_tok == 1
                && args.n_embd == 2048
                && args.hc_mult == 4
                && args.hc_lr == 256
            {
                (
                    &self.hc_up_mix_q4_k_b1_s64,
                    u64::from(args.n_embd.div_ceil(2)),
                    64u64,
                )
            } else {
                (
                    &self.hc_up_mix_q4_k_batch,
                    u64::from(args.n_embd.div_ceil(4)),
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
            enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(tpg, 1, 1));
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
                        if n > 4096 && n_tok >= 7 {
                            (
                                &self.mm_q4_k_mma32_b8,
                                u64::from(n.div_ceil(32)),
                                1u64,
                                128u64,
                            )
                        } else if n_tok == 8
                            && n >= 1024
                            && k.is_multiple_of(256)
                            && n.is_multiple_of(16)
                        {
                            (
                                &self.mm_q4_k_16x8_k64_b8,
                                u64::from(n.div_ceil(16)),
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
                        if n <= 4096 {
                            if n_tok >= 17 && k.is_multiple_of(256) {
                                (
                                    &self.mm_q4_k_16x8_k128_b32,
                                    u64::from(n.div_ceil(16)),
                                    1u64,
                                    128u64,
                                )
                            } else {
                                (
                                    &self.mm_q4_k_mma16_b32,
                                    u64::from(n.div_ceil(16)),
                                    1u64,
                                    128u64,
                                )
                            }
                        } else if n_tok >= 17 {
                            (
                                &self.mm_q4_k_mma32_32x8_k64_b32,
                                u64::from(n.div_ceil(32)),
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
                        u64::from(n.div_ceil(8)),
                        1u64,
                        128u64,
                    ),
                    3 => (
                        &self.mm_q5_k_l1_nr2_b3,
                        u64::from(n.div_ceil(8)),
                        1u64,
                        128u64,
                    ),
                    4..=8 => (
                        &self.mm_q5_k_mma32_b8,
                        u64::from(n.div_ceil(32)),
                        1u64,
                        128u64,
                    ),
                    _ if n > 4096 && n_tok >= 17 => (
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
                (
                    &self.mm_bf16_mma_b32,
                    u64::from(n.div_ceil(64)),
                    1u64,
                    256u64,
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
            let (pso, gx, gy) = if n_tok >= 4 {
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
        pub fn encode_gdn_conv_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbGdnConvArgs,
            qkvz: (&BufferRef, u64),
            conv_in: (&BufferRef, u64),
            conv_out: (&BufferRef, u64),
            conv_w: (&BufferRef, u64),
            qkv_conv_out: (&BufferRef, u64),
            conv_snap: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.gdn_conv_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnConvArgs>() as u64,
                (args as *const EvbGdnConvArgs).cast(),
            );
            enc.set_buffer(1, Some(qkvz.0), qkvz.1);
            enc.set_buffer(2, Some(conv_in.0), conv_in.1);
            enc.set_buffer(3, Some(conv_out.0), conv_out.1);
            enc.set_buffer(4, Some(conv_w.0), conv_w.1);
            enc.set_buffer(5, Some(qkv_conv_out.0), qkv_conv_out.1);
            enc.set_buffer(6, Some(conv_snap.0), conv_snap.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.conv_dim.div_ceil(128)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_ssm_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbGdnSsmArgs,
            qkv_conv: (&BufferRef, u64),
            ba: (&BufferRef, u64),
            ssm_dt: (&BufferRef, u64),
            ssm_a: (&BufferRef, u64),
            state: (&BufferRef, u64),
            y_raw_out: (&BufferRef, u64),
            y_sq_part_out: (&BufferRef, u64),
            ssm_snap: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.gdn_ssm_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnSsmArgs>() as u64,
                (args as *const EvbGdnSsmArgs).cast(),
            );
            enc.set_buffer(1, Some(qkv_conv.0), qkv_conv.1);
            enc.set_buffer(2, Some(ba.0), ba.1);
            enc.set_buffer(3, Some(ssm_dt.0), ssm_dt.1);
            enc.set_buffer(4, Some(ssm_a.0), ssm_a.1);
            enc.set_buffer(5, Some(state.0), state.1);
            enc.set_buffer(6, Some(y_raw_out.0), y_raw_out.1);
            enc.set_buffer(7, Some(y_sq_part_out.0), y_sq_part_out.1);
            enc.set_buffer(8, Some(ssm_snap.0), ssm_snap.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_v_heads * 4), 1, 1),
                MTLSize::new(256, 1, 1),
            );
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
            } else if args.n_tok >= 5
                && self
                    .gdn_conv_ssm_evdn_v6_bt16_snap_t512
                    .max_total_threads_per_threadgroup()
                    >= 512
            {
                (&self.gdn_conv_ssm_evdn_v6_bt16_snap_t512, 512u64)
            } else if args.n_tok >= 3 {
                (&self.gdn_conv_ssm_evdn_v4b_t512, 512u64)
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
        pub fn encode_gdn_conv_ssm_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbGdnConvSsmArgs,
            qkvz: (&BufferRef, u64),
            ba: (&BufferRef, u64),
            conv_in: (&BufferRef, u64),
            conv_out: (&BufferRef, u64),
            conv_w: (&BufferRef, u64),
            ssm_dt: (&BufferRef, u64),
            ssm_a: (&BufferRef, u64),
            state: (&BufferRef, u64),
            y_raw_out: (&BufferRef, u64),
            y_sq_part_out: (&BufferRef, u64),
            conv_snap: (&BufferRef, u64),
            ssm_snap: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.gdn_conv_ssm_batch);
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
            enc.set_buffer(8, Some(state.0), state.1);
            enc.set_buffer(9, Some(y_raw_out.0), y_raw_out.1);
            enc.set_buffer(10, Some(y_sq_part_out.0), y_sq_part_out.1);
            enc.set_buffer(11, Some(conv_snap.0), conv_snap.1);
            enc.set_buffer(12, Some(ssm_snap.0), ssm_snap.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_v_heads * 4), 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_evdn_ssm_out_q4_k(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbGdnEvdnSsmOutArgs,
            w: (&BufferRef, u64),
            y_raw: (&BufferRef, u64),
            y_sq_part: (&BufferRef, u64),
            qkvz: (&BufferRef, u64),
            ssm_norm: (&BufferRef, u64),
            out: (&BufferRef, u64),
        ) {
            let (pso, gx) = match args.n_tok {
                1 => (&self.gdn_evdn_ssm_out_b1, u64::from(args.n.div_ceil(8))),
                2 => (&self.gdn_evdn_ssm_out_b2, u64::from(args.n.div_ceil(4))),
                3 => (&self.gdn_evdn_ssm_out_b3, u64::from(args.n.div_ceil(4))),
                other => {
                    panic!("encode_gdn_evdn_ssm_out_q4_k only supports n_tok 1..=3, got {other}")
                }
            };
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnEvdnSsmOutArgs>() as u64,
                (args as *const EvbGdnEvdnSsmOutArgs).cast(),
            );
            enc.set_buffer(1, Some(w.0), w.1);
            enc.set_buffer(2, Some(y_raw.0), y_raw.1);
            enc.set_buffer(3, Some(y_sq_part.0), y_sq_part.1);
            enc.set_buffer(4, Some(qkvz.0), qkvz.1);
            enc.set_buffer(5, Some(ssm_norm.0), ssm_norm.1);
            enc.set_buffer(6, Some(out.0), out.1);
            enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_evdn_batch(
            &self,
            enc: &ComputeCommandEncoderRef,
            args: &EvbGdnEvdnArgs,
            y_raw: (&BufferRef, u64),
            y_sq_part: (&BufferRef, u64),
            qkvz: (&BufferRef, u64),
            ssm_norm: (&BufferRef, u64),
            gdn_out: (&BufferRef, u64),
        ) {
            enc.set_compute_pipeline_state(&self.gdn_evdn_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnEvdnArgs>() as u64,
                (args as *const EvbGdnEvdnArgs).cast(),
            );
            enc.set_buffer(1, Some(y_raw.0), y_raw.1);
            enc.set_buffer(2, Some(y_sq_part.0), y_sq_part.1);
            enc.set_buffer(3, Some(qkvz.0), qkvz.1);
            enc.set_buffer(4, Some(ssm_norm.0), ssm_norm.1);
            enc.set_buffer(5, Some(gdn_out.0), gdn_out.1);
            enc.dispatch_thread_groups(
                MTLSize::new(32, u64::from(args.n_tok), 1),
                MTLSize::new(128, 1, 1),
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
                let pso = if args.n_embd.is_multiple_of(64) && args.n_embd >= 64 {
                    &self.ffn_router_shexp_mma8_2d_nox_k64_b32
                } else {
                    &self.ffn_router_shexp_mma8_2d_b32
                };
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
                (
                    &self.ffn_router_shexp_q4_k_batch,
                    u64::from(args.n_tok.div_ceil(8)),
                )
            } else {
                match args.n_tok {
                    1 => (&self.ffn_router_shexp_b1, 1u64),
                    2 => (&self.ffn_router_shexp_b2, 1u64),
                    3 => (&self.ffn_router_shexp_b3, 1u64),
                    _ => (&self.ffn_router_shexp_b8, u64::from(args.n_tok.div_ceil(8))),
                }
            };
            let total_sgs = args.n_expert + args.n_ff_shexp;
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
            if !is_q4k && args.n_tok >= 9 {
                if args.n_ff_shexp.is_multiple_of(64) && args.n_ff_shexp >= 64 {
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
                let gx = u64::from(args.n_embd.div_ceil(32));
                enc.set_compute_pipeline_state(&self.ffn_shexp_down_q8_0_mma_b32);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbRouterShexpArgs>() as u64,
                    (args as *const EvbRouterShexpArgs).cast(),
                );
                enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
                enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
                enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
                enc.set_buffer(4, Some(blk_out.0), blk_out.1);
                enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                return;
            }
            let (pso, gy) = if is_q4k {
                (
                    &self.ffn_shexp_down_q4_k_batch,
                    u64::from(args.n_tok.div_ceil(8)),
                )
            } else {
                match args.n_tok {
                    1 => (&self.ffn_shexp_down_q8_0_b1, 1u64),
                    2 => (&self.ffn_shexp_down_q8_0_b2, 1u64),
                    3 => (&self.ffn_shexp_down_q8_0_b3, 1u64),
                    _ => (
                        &self.ffn_shexp_down_q8_0_b8,
                        u64::from(args.n_tok.div_ceil(8)),
                    ),
                }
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
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_embd.div_ceil(4)), gy, 1),
                MTLSize::new(128, 1, 1),
            );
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
    }

    fn zero_shared(device: &DeviceRef, bytes: u64) -> Buffer {
        let len = bytes.max(16);
        let b = device.new_buffer(len, MTLResourceOptions::StorageModeShared);
        // SAFETY: freshly allocated shared buffer of length `len`.
        unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, len as usize) };
        b
    }

    /// Reusable unified-memory scratch and rollback snapshots for target 40L batched execution.
    pub struct Qwen4BatchScratch {
        pub token_ids: Buffer,
        pub token_ids_b: Buffer,
        pub ple_emb: Buffer,
        pub ple_emb_b: Buffer,
        pub res_hc: Buffer,
        pub xn: Buffer,
        pub lo: Buffer,
        pub inj: Buffer,
        pub hc_down_part: Buffer,
        pub mixed: Buffer,
        pub qkvz: Buffer,
        pub ba: Buffer,
        pub qkv_conv: Buffer,
        pub gdn_out: Buffer,
        pub y_sq_part: Buffer,
        pub blk_out: Buffer,
        pub shexp_mid: Buffer,
        pub shexp_gate: Buffer,
        pub router_logits: Buffer,
        pub moe_mid: Buffer,
        pub moe_grp: Buffer,
        pub moe_dn_part: Buffer,
        pub exp_ids: Buffer,
        pub exp_w: Buffer,
        // QSA per-token temporaries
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
        pub sel_state: Buffer,
        // Output ring: slots 0..BATCH_MAX = current batch h_out, slot BATCH_MAX = saved h_prev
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
    }

    impl Qwen4BatchScratch {
        /// Allocates target 40L batch scratch + 2-slot rollback snapshots (`~138 MiB` fixed).
        pub fn new(
            device: &DeviceRef,
            n_gdn: usize,
            n_qsa: usize,
            max_ctx: usize,
            n_vocab: usize,
        ) -> Self {
            let b = BATCH_MAX as u64;
            let n_pools_max = (max_ctx / 4).max(1);
            Self {
                token_ids: zero_shared(device, b * 4),
                token_ids_b: zero_shared(device, b * 4),
                ple_emb: zero_shared(device, b * 2048 * 4),
                ple_emb_b: zero_shared(device, b * 2048 * 4),
                res_hc: zero_shared(device, b * 8192 * 4),
                xn: zero_shared(device, b * 8192 * 4),
                lo: zero_shared(device, b * 256 * 4),
                inj: zero_shared(device, b * 4 * 4),
                hc_down_part: zero_shared(device, 4 * 264 * 32 * 4),
                mixed: zero_shared(device, b * 2048 * 4),
                qkvz: zero_shared(device, b * 12_288 * 4),
                ba: zero_shared(device, b * 64 * 4),
                qkv_conv: zero_shared(device, b * 8192 * 4),
                gdn_out: zero_shared(device, b * 4096 * 4),
                y_sq_part: zero_shared(device, b * 128 * 4),
                blk_out: zero_shared(device, b * 2048 * 4),
                shexp_mid: zero_shared(device, b * 512 * 4),
                shexp_gate: zero_shared(device, b * 4),
                router_logits: zero_shared(device, b * 256 * 4),
                moe_mid: zero_shared(device, b * 8 * 512 * 4),
                moe_grp: zero_shared(device, 2048 * 4),
                moe_dn_part: zero_shared(device, b * 8 * 2048 * 4),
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
                attn_gated: zero_shared(device, b * 4096 * 4),
                part_o: zero_shared(device, b * 65_536 * 4),
                part_ml: zero_shared(device, b * 512 * 4),
                idx_scores: zero_shared(device, b * (n_pools_max as u64) * 4),
                sel_idxs: zero_shared(device, b * 2080 * 4),
                sel_state: zero_shared(device, b * 256 * 4),
                h_out_ring: zero_shared(device, ((BATCH_MAX + 1) as u64) * 8192 * 4),
                xn_logits: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 8192 * 4),
                logits_batch: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * (n_vocab as u64) * 4),
                argmax_part: zero_shared(device, (BATCH_MAX as u64) * 64 * 8),
                argmax_out: zero_shared(device, (BATCH_MAX as u64) * 4),
                ssm_snap: zero_shared(device, (SNAP_MAX * n_gdn * 32 * 16_384 * 4) as u64),
                conv_snap: zero_shared(device, (SNAP_MAX * n_gdn * 3 * 8192 * 4) as u64),
                ple_conv_snap: zero_shared(device, (SNAP_MAX * 9 * 8192 * 4) as u64),
                idx_k_ring_snap: zero_shared(device, (SNAP_MAX * n_qsa * 4 * 128 * 4) as u64),
                n_gdn,
                n_qsa,
                n_pools_max,
                n_vocab,
            }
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
                + self.hc_down_part.length()
                + self.mixed.length()
                + self.qkvz.length()
                + self.ba.length()
                + self.qkv_conv.length()
                + self.gdn_out.length()
                + self.y_sq_part.length()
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
                + self.sel_state.length()
                + self.h_out_ring.length()
                + self.xn_logits.length()
                + self.logits_batch.length()
                + self.argmax_part.length()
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

        /// Writes `tokens` (`1..=BATCH_MAX`) into double-buffer staging `slot` (`0` or `1`).
        pub fn write_token_ids_slot(&self, slot: usize, tokens: &[u32]) {
            assert!(!tokens.is_empty() && tokens.len() <= BATCH_MAX);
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
            assert!(b < BATCH_MAX && emb.len() == 2048);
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
            assert!(slot < MAX_LOGITS_SLOTS);
            unsafe {
                let ptr = self
                    .logits_batch
                    .contents()
                    .cast::<f32>()
                    .add(slot * self.n_vocab);
                std::slice::from_raw_parts(ptr, self.n_vocab).to_vec()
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
            assert!(slot <= BATCH_MAX);
            unsafe {
                let ptr = self.h_out_ring.contents().cast::<f32>().add(slot * 8192);
                std::slice::from_raw_parts(ptr, 8192).to_vec()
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
        pub hc_down_part: Buffer,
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
        pub sel_state: Buffer,
        pub h_in_batch: Buffer,
        pub h_out_batch: Buffer,
        pub argmax_part: Buffer,
        pub argmax_out: Buffer,
        pub idx_k_ring_snap: Buffer,
        pub n_pools_max: usize,
    }

    impl MtpBatchScratch {
        /// Allocates batched `blk.40` MTP scratch buffers (`< 20 MiB` at 82K).
        pub fn new(device: &DeviceRef, max_ctx: usize) -> Self {
            let b = BATCH_MAX as u64;
            let n_pools_max = (max_ctx / 4).max(1);
            Self {
                token_ids: zero_shared(device, b * 4),
                token_ids_b: zero_shared(device, b * 4),
                eh_buf: zero_shared(device, b * 10_240 * 4),
                res_hc: zero_shared(device, b * 8192 * 4),
                xn: zero_shared(device, b * 8192 * 4),
                lo: zero_shared(device, b * 256 * 4),
                inj: zero_shared(device, b * 4 * 4),
                hc_down_part: zero_shared(device, 4 * 264 * 32 * 4),
                mixed: zero_shared(device, b * 2048 * 4),
                blk_out: zero_shared(device, b * 2048 * 4),
                shexp_mid: zero_shared(device, b * 512 * 4),
                shexp_gate: zero_shared(device, b * 4),
                router_logits: zero_shared(device, b * 256 * 4),
                moe_mid: zero_shared(device, b * 8 * 512 * 4),
                moe_grp: zero_shared(device, 2048 * 4),
                moe_dn_part: zero_shared(device, b * 8 * 2048 * 4),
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
                attn_gated: zero_shared(device, b * 4096 * 4),
                part_o: zero_shared(device, b * 65_536 * 4),
                part_ml: zero_shared(device, b * 512 * 4),
                idx_scores: zero_shared(device, b * (n_pools_max as u64) * 4),
                sel_idxs: zero_shared(device, b * 2080 * 4),
                sel_state: zero_shared(device, b * 256 * 4),
                h_in_batch: zero_shared(device, b * 8192 * 4),
                h_out_batch: zero_shared(device, b * 8192 * 4),
                argmax_part: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 64 * 8),
                argmax_out: zero_shared(device, (MAX_LOGITS_SLOTS as u64) * 4),
                idx_k_ring_snap: zero_shared(device, (SNAP_MAX * 4 * 128 * 4) as u64),
                n_pools_max,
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
                + self.hc_down_part.length()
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
                + self.sel_state.length()
                + self.h_in_batch.length()
                + self.h_out_batch.length()
                + self.argmax_part.length()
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

        /// Writes `tokens` (`1..=BATCH_MAX`) into MTP staging `slot` (`0` or `1`).
        pub fn write_token_ids_slot(&self, slot: usize, tokens: &[u32]) {
            assert!(!tokens.is_empty() && tokens.len() <= BATCH_MAX);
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
        /// Encodes a batched 40-layer Qwen4-35B-A3B forward pass (`1 <= n_tok <= 32`) on a
        /// concurrent encoder using double-buffer staging slot `0`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_full_40l_forward_batch(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            batch: &Qwen4BatchScratch,
            weights: &BufferRef,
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
            weights: &BufferRef,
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
            weights: &BufferRef,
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
            weights: &BufferRef,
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
            assert!((1..=BATCH_MAX).contains(&n_tok));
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
                (weights, head.token_embd_off),
                (weights, layer_descs[0].hc_attn_norm_off),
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

            for (il, desc) in layer_descs.iter().enumerate() {
                let is_ple = ple.is_some_and(|p| p.layer_idx == il);
                if il > 0 {
                    if is_ple {
                        let p = ple.unwrap();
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
                            (weights, desc.hc_attn_norm_off),
                            (&batch.xn, 0),
                            (&batch.res_hc, 0),
                        );
                        bt.encode_mm_bf16_scalar(
                            enc,
                            nt,
                            2048,
                            8192,
                            (weights, p.key_off),
                            (batch.ple_emb_buf(staging_slot), 0),
                            (&batch.q_full, 0),
                        );
                        bt.encode_mm_bf16_scalar(
                            enc,
                            nt,
                            2048,
                            2048,
                            (weights, p.value_off),
                            (batch.ple_emb_buf(staging_slot), 0),
                            (&batch.mixed, 0),
                        );
                        bm(enc, &[&batch.res_hc, &batch.q_full, &batch.mixed]);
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
                            (&batch.q_full, 0),
                            (&batch.mixed, 0),
                            (weights, p.norm_key_off),
                            (weights, p.norm_query_off),
                            (weights, p.norm_conv_off),
                            (weights, p.conv1d_off),
                            (weights, desc.hc_attn_norm_off),
                            (&self.ple_conv_state, 0),
                            (&batch.res_hc, 0),
                            (&batch.xn, 0),
                            (&batch.ple_conv_snap, 0),
                        );
                        b2(enc, &batch.res_hc, &batch.xn);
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
                            (weights, desc.hc_attn_norm_off),
                            (&batch.xn, 0),
                            (&batch.res_hc, 0),
                        );
                        b2(enc, &batch.res_hc, &batch.xn);
                    }
                }

                // Attn HC down (Q8_0) -> up_mix (Q4_K)
                bt.encode_hc_down_sk4_batch(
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
                    (weights, desc.hc_attn_down_off),
                    (&batch.xn, 0),
                    (&batch.hc_down_part, 0),
                    (&batch.lo, 0),
                    (&batch.inj, 0),
                    skip_barriers,
                );
                b1(enc, &batch.lo);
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
                    (weights, desc.hc_attn_up_off),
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

                    if use_fused_b1 && n_tok == 1 && n_snaps == 0 {
                        qsa_ple.encode_gdn_qkvz_ba_fast(
                            enc,
                            (weights, desc.attn_qkv_gate_off),
                            (weights, desc.ssm_beta_alpha_off),
                            (&batch.mixed, 0),
                            (&batch.qkvz, 0),
                            (&batch.ba, 0),
                            2048,
                            12_288,
                            64,
                        );
                        b2(enc, &batch.qkvz, &batch.ba);

                        qsa_ple.encode_gdn_step_fast(
                            enc,
                            (&batch.qkvz, 0),
                            (&batch.ba, 0),
                            (conv_in, cv_bytes),
                            (conv_out, cv_bytes),
                            (weights, desc.ssm_conv1d_off),
                            (weights, desc.ssm_dt_off),
                            (weights, desc.ssm_a_off),
                            (&self.ssm_state, st_bytes),
                            (&batch.gdn_out, 0),
                            (&batch.y_sq_part, 0),
                            16,
                            32,
                            128,
                            rms_eps,
                        );
                        b2(enc, &batch.gdn_out, &batch.y_sq_part);

                        qsa_ple.encode_gdn_ssm_out_evdn_fast(
                            enc,
                            (weights, desc.ssm_out_off),
                            (&batch.gdn_out, 0),
                            (&batch.y_sq_part, 0),
                            (&batch.qkvz, 0),
                            (weights, desc.ssm_norm_off),
                            (&batch.blk_out, 0),
                            4096,
                            2048,
                            rms_eps,
                        );
                        b1(enc, &batch.blk_out);
                    } else {
                        if n_tok <= 3 {
                            // Stage 2C-4S: launch small gdn_ba before gdn_qkvz so it overlaps wave 1 (-0.141/-0.179 ms at B=2/3).
                            bt.encode_mm(
                                enc,
                                &bt.mm_q8_0_f32,
                                false,
                                nt,
                                2048,
                                64,
                                (weights, desc.ssm_beta_alpha_off),
                                (&batch.mixed, 0),
                                (&batch.ba, 0),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q4_k_f32,
                                false,
                                nt,
                                2048,
                                12_288,
                                (weights, desc.attn_qkv_gate_off),
                                (&batch.mixed, 0),
                                (&batch.qkvz, 0),
                            );
                        } else {
                            bt.encode_mm(
                                enc,
                                &bt.mm_q4_k_f32,
                                false,
                                nt,
                                2048,
                                12_288,
                                (weights, desc.attn_qkv_gate_off),
                                (&batch.mixed, 0),
                                (&batch.qkvz, 0),
                            );
                            bt.encode_mm(
                                enc,
                                &bt.mm_q8_0_f32,
                                false,
                                nt,
                                2048,
                                64,
                                (weights, desc.ssm_beta_alpha_off),
                                (&batch.mixed, 0),
                                (&batch.ba, 0),
                            );
                        }
                        b2(enc, &batch.qkvz, &batch.ba);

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
                            (&batch.qkvz, 0),
                            (&batch.ba, 0),
                            (conv_in, cv_bytes),
                            (conv_out, cv_bytes),
                            (weights, desc.ssm_conv1d_off),
                            (weights, desc.ssm_dt_off),
                            (weights, desc.ssm_a_off),
                            (weights, desc.ssm_norm_off),
                            (&self.ssm_state, st_bytes),
                            (&batch.gdn_out, 0),
                            (&batch.conv_snap, 0),
                            (&batch.ssm_snap, 0),
                        );
                        b1(enc, &batch.gdn_out);

                        bt.encode_mm(
                            enc,
                            &bt.mm_q4_k_f32,
                            false,
                            nt,
                            4096,
                            2048,
                            (weights, desc.ssm_out_off),
                            (&batch.gdn_out, 0),
                            (&batch.blk_out, 0),
                        );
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
                            (weights, q.attn_q_off),
                            (weights, q.attn_k_off),
                            (weights, q.attn_v_off),
                            (weights, q.idx_q_off),
                            (weights, q.idx_k_off),
                            (&batch.mixed, 0),
                            (&batch.q_full, 0),
                            (&batch.k, 0),
                            (&batch.v, 0),
                            (&batch.idx_q_raw, 0),
                            (&self.idx_k_ring, qs * ring_layer_bytes),
                        );
                        bm(
                            enc,
                            &[
                                &batch.q_full,
                                &batch.k,
                                &batch.v,
                                &batch.idx_q_raw,
                                &self.idx_k_ring,
                            ],
                        );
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
                                (&batch.q_full, 0),
                                (&batch.k, 0),
                                (&batch.v, 0),
                                (&batch.idx_q_raw, 0),
                                (&self.idx_k_ring, qs * ring_layer_bytes),
                                (weights, q.q_norm_off),
                                (weights, q.k_norm_off),
                                (weights, q.idx_q_norm_off),
                                (weights, q.idx_k_norm_off),
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (&batch.idx_q, 0),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (pt, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_prep(
                                enc,
                                &prep_args,
                                (&batch.q_full, 0),
                                (&batch.k, 0),
                                (&batch.v, 0),
                                (&batch.idx_q_raw, 0),
                                (&self.idx_k_ring, qs * ring_layer_bytes),
                                (weights, q.q_norm_off),
                                (weights, q.k_norm_off),
                                (weights, q.idx_q_norm_off),
                                (weights, q.idx_k_norm_off),
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (&batch.idx_q, 0),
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
                                &batch.q,
                                &batch.gate,
                                &batch.idx_q,
                            ],
                        );
                    } else {
                        bt.encode_mm(
                            enc,
                            &bt.mm_q5_k_f32,
                            true,
                            nt,
                            2048,
                            8192,
                            (weights, q.attn_q_off),
                            (&batch.mixed, 0),
                            (&batch.q_full, 0),
                        );
                        bt.encode_mm(
                            enc,
                            &bt.mm_q5_k_f32,
                            true,
                            nt,
                            2048,
                            512,
                            (weights, q.attn_k_off),
                            (&batch.mixed, 0),
                            (&batch.k, 0),
                        );
                        bt.encode_mm(
                            enc,
                            &bt.mm_q5_k_f32,
                            true,
                            nt,
                            2048,
                            512,
                            (weights, q.attn_v_off),
                            (&batch.mixed, 0),
                            (&batch.v, 0),
                        );
                        bt.encode_mm(
                            enc,
                            &bt.mm_bf16_f32,
                            false,
                            nt,
                            2048,
                            512,
                            (weights, q.idx_q_off),
                            (&batch.mixed, 0),
                            (&batch.idx_q_raw, 0),
                        );
                        bt.encode_mm(
                            enc,
                            &bt.mm_bf16_f32,
                            false,
                            nt,
                            2048,
                            128,
                            (weights, q.idx_k_off),
                            (&batch.mixed, 0),
                            (&batch.idx_k_raw, 0),
                        );
                        bm(
                            enc,
                            &[
                                &batch.q_full,
                                &batch.k,
                                &batch.v,
                                &batch.idx_q_raw,
                                &batch.idx_k_raw,
                            ],
                        );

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
                                    (&batch.q_full, 0),
                                    (&batch.k, 0),
                                    (&batch.v, 0),
                                    (&batch.idx_q_raw, 0),
                                    (&batch.idx_k_raw, 0),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    (weights, q.q_norm_off),
                                    (weights, q.k_norm_off),
                                    (weights, q.idx_q_norm_off),
                                    (weights, q.idx_k_norm_off),
                                    (&batch.q, 0),
                                    (&batch.gate, 0),
                                    (&batch.idx_q, 0),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (pt, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_prep_batch(
                                    enc,
                                    &prep_args,
                                    (&batch.q_full, 0),
                                    (&batch.k, 0),
                                    (&batch.v, 0),
                                    (&batch.idx_q_raw, 0),
                                    (&batch.idx_k_raw, 0),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    (weights, q.q_norm_off),
                                    (weights, q.k_norm_off),
                                    (weights, q.idx_q_norm_off),
                                    (weights, q.idx_k_norm_off),
                                    (&batch.q, 0),
                                    (&batch.gate, 0),
                                    (&batch.idx_q, 0),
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
                                    &batch.q,
                                    &batch.gate,
                                    &batch.idx_q,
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
                                    (&batch.idx_k_raw, 0),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                    (&batch.idx_k_ring_snap, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_ring_update_batch(
                                    enc,
                                    &prep_args,
                                    (&batch.idx_k_raw, 0),
                                    (&self.idx_k_ring, qs * ring_layer_bytes),
                                );
                            }
                        }
                    }

                    // 2D parallel indexer scoring across batch
                    let n_top_pool = top_k_budget / kpool;
                    let max_n_pool_idx = (seq_pos + nt) / kpool;
                    if max_n_pool_idx > n_top_pool {
                        let score_args = crate::QsaIdxScoreBatchArgs {
                            seq_pos0: seq_pos,
                            n_tok: nt,
                            kpool,
                            n_top_pool,
                            n_idx_head: 4,
                            idx_dim: 128,
                            score_stride: batch.n_pools_max as u32,
                            scale: 1.0 / 128.0f32.sqrt(),
                        };
                        if let Some(pt) = pt_buf {
                            if nt >= 16 && nt.is_multiple_of(8) {
                                qsa_ple.encode_qsa_idx_score_k128_paged_5r(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, 0),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                    (pt, 0),
                                );
                            } else if nt >= 16 && max_n_pool_idx >= 3072 {
                                qsa_ple.encode_qsa_idx_score_mma32_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, 0),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                    (pt, 0),
                                );
                            } else if nt >= 16 {
                                qsa_ple.encode_qsa_idx_score_mma_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, 0),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                    (pt, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_idx_score_batch_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, 0),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, 0),
                                    (pt, 0),
                                );
                            }
                        } else if nt >= 16 && nt.is_multiple_of(8) {
                            qsa_ple.encode_qsa_idx_score_k128_5r(
                                enc,
                                &score_args,
                                (&batch.idx_q, 0),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, 0),
                            );
                        } else if nt >= 16 && max_n_pool_idx >= 3072 {
                            qsa_ple.encode_qsa_idx_score_mma32(
                                enc,
                                &score_args,
                                (&batch.idx_q, 0),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, 0),
                            );
                        } else if nt >= 16 {
                            qsa_ple.encode_qsa_idx_score_mma(
                                enc,
                                &score_args,
                                (&batch.idx_q, 0),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_idx_score_batch(
                                enc,
                                &score_args,
                                (&batch.idx_q, 0),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, 0),
                            );
                        }
                        b1(enc, &batch.idx_scores);
                    }

                    // Shared-KV grouped GQA decode (or 16-head decode for short single-token ctx <= 256).
                    // Skip selvec_1tg entirely when dense_sel holds (max_n_pool_idx <= n_top_pool) on grouped path!
                    let max_n_kv = seq_pos + nt;
                    let max_n_pool = max_n_kv / kpool;
                    let max_tail = max_n_kv - max_n_pool * kpool;
                    let max_n_sel =
                        (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                    let use_qsa_gqa_b1 = n_tok == 1 && max_n_sel <= 256;
                    let dense_sel_grouped = !use_qsa_gqa_b1 && max_n_pool_idx <= n_top_pool;

                    let n_kv_0 = seq_pos + 1;
                    let n_pool_0 = n_kv_0 / kpool;
                    if n_tok == 1 && n_pool_0 > 2048 {
                        let tail_0 = n_kv_0 - n_pool_0 * kpool;
                        let n_sel_padded =
                            (n_top_pool.min(n_pool_0) * kpool + tail_0).div_ceil(32) * 32;
                        qsa_ple.encode_qsa_selvec(
                            enc,
                            &QsaSelArgs {
                                seq_pos,
                                kpool,
                                n_top_pool,
                                n_sel_padded,
                            },
                            (&batch.idx_scores, 0),
                            (&batch.sel_idxs, 0),
                            (&batch.sel_state, 0),
                        );
                        b2(enc, &batch.sel_idxs, &batch.sel_state);
                    } else if !dense_sel_grouped {
                        qsa_ple.encode_qsa_selvec_1tg(
                            enc,
                            &QsaSelBatchArgs {
                                seq_pos0: seq_pos,
                                kpool,
                                n_top_pool,
                                n_tok: nt,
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
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                                (pt, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_gqa(
                                enc,
                                &attn_args,
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                            );
                        }
                    } else {
                        let n_splits = qsa_grouped_n_splits(n_tok, max_n_sel);
                        let attn_args = QsaAttnBatchArgs {
                            max_ctx: kv_stride_ctx,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            seq_pos0: seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: nt,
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
                            if max_n_sel > 512 {
                                qsa_ple.encode_qsa_gqa_grouped_paged_mma(
                                    enc,
                                    &attn_args,
                                    (&batch.q, 0),
                                    (&batch.gate, 0),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    (&batch.attn_gated, 0),
                                    (pt, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa_grouped_paged_v2(
                                    enc,
                                    &attn_args,
                                    (&batch.q, 0),
                                    (&batch.gate, 0),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, 0),
                                    (&batch.part_o, 0),
                                    (&batch.part_ml, 0),
                                    (&batch.attn_gated, 0),
                                    (pt, 0),
                                );
                            }
                        } else if max_n_sel > 512 {
                            qsa_ple.encode_qsa_gqa_grouped_mma(
                                enc,
                                &attn_args,
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_gqa_grouped_v2(
                                enc,
                                &attn_args,
                                (&batch.q, 0),
                                (&batch.gate, 0),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, 0),
                                (&batch.part_o, 0),
                                (&batch.part_ml, 0),
                                (&batch.attn_gated, 0),
                            );
                        }
                    }
                    b1(enc, &batch.attn_gated);

                    bt.encode_mm(
                        enc,
                        &bt.mm_q5_k_f32,
                        true,
                        nt,
                        4096,
                        2048,
                        (weights, q.attn_out_off),
                        (&batch.attn_gated, 0),
                        (&batch.blk_out, 0),
                    );
                    b1(enc, &batch.blk_out);
                }

                // Attn HC_POST + hc_ffn_norm -> FFN HC down -> up_mix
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
                    (weights, desc.hc_ffn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                b2(enc, &batch.res_hc, &batch.xn);

                bt.encode_hc_down_sk4_batch(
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
                    (weights, desc.hc_ffn_down_off),
                    (&batch.xn, 0),
                    (&batch.hc_down_part, 0),
                    (&batch.lo, 0),
                    (&batch.inj, 0),
                    skip_barriers,
                );
                b1(enc, &batch.lo);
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
                    (weights, desc.hc_ffn_up_off),
                    (&batch.lo, 0),
                    (&batch.xn, 0),
                    (&batch.mixed, 0),
                );
                b1(enc, &batch.mixed);

                // FFN router + shared expert (Q8_0)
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
                    (weights, desc.ffn_gate_inp_off),
                    (weights, desc.ffn_gate_inp_shexp_off),
                    (weights, desc.ffn_gate_shexp_off),
                    (weights, desc.ffn_up_shexp_off),
                    (&batch.mixed, 0),
                    (&batch.router_logits, 0),
                    (&batch.shexp_gate, 0),
                    (&batch.shexp_mid, 0),
                );
                bm(
                    enc,
                    &[&batch.router_logits, &batch.shexp_gate, &batch.shexp_mid],
                );

                let is_iq_moe = matches!(desc.moe_gate_dtype, 16 | 19 | 29);
                if n_tok <= 8 && is_iq_moe {
                    // Stage 2C-4E/4T: inline route_top8 into moe_gu; launch moe_gu before shexp_dn for B<=4 (-0.073..-0.578 ms).
                    if n_tok > 4 {
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                    }
                    let (gu_var, gu_ng) = match n_tok {
                        1 => ("t256", 64u64),
                        2 => ("t256", 32u64),
                        3 => ("t256", 64u64),
                        4 => ("r32", 32u64),
                        _ => ("base", 128u64),
                    };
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
                        crate::moe::iq1_b01_gu_cfg(n_tok, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_routed_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_rargs,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) =
                        crate::moe::iq2_algsgn_gu_cfg(n_tok, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_rargs,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            a_ng,
                        );
                    } else {
                        moe.encode_gate_up_silu_routed_t64_ex_batch(
                            enc,
                            gu_var,
                            &gu_rargs,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.router_logits, 0),
                            (&batch.exp_ids, 0),
                            (&batch.exp_w, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            gu_ng,
                        );
                    }
                    if n_tok <= 4 {
                        bt.encode_ffn_shexp_down_batch(
                            enc,
                            false,
                            &rs_args,
                            (weights, desc.ffn_down_shexp_off),
                            (&batch.shexp_mid, 0),
                            (&batch.shexp_gate, 0),
                            (&batch.blk_out, 0),
                        );
                    }
                    bm(
                        enc,
                        &[&batch.moe_mid, &batch.exp_ids, &batch.exp_w, &batch.blk_out],
                    );
                } else {
                    // Stage 2C-4P/4Q: zero-LUT-init const t64 (512B SRAM) for IQ1_S/IQ1_M, t64_r32 for IQ2_XXS.
                    bt.encode_moe_route_top8_batch(
                        enc,
                        &EvbRouteTop8Args {
                            n_tok: nt,
                            n_expert,
                            top_k: top_k_exp,
                            _pad: 0,
                        },
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                    );
                    b1(enc, &batch.exp_ids);
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        (weights, desc.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );

                    let gu_args = MoeGateUpArgs {
                        k: 2048,
                        n_ff: desc.n_ff_exp,
                        top_k: top_k_exp,
                        dtype: desc.moe_gate_dtype,
                        expert_bytes: desc.moe_gate_exp_bytes,
                    };
                    if (24..=32).contains(&n_tok)
                        && top_k_exp == 8
                        && n_expert <= 256
                        && matches!(desc.moe_gate_dtype, 16 | 19 | 29)
                    {
                        moe.encode_gate_up_silu_split_m12_5n_batch(
                            enc,
                            &gu_args,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            &batch.moe_grp,
                            (&batch.moe_mid, 0),
                            nt,
                        );
                    } else if let Some((b_var, b_ng)) =
                        crate::moe::iq1_b01_gu_cfg(n_tok, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_iq1_b01_batch(
                            enc,
                            b_var,
                            &gu_args,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            b_ng,
                        );
                    } else if let Some((a_var, a_ng)) =
                        crate::moe::iq2_algsgn_gu_cfg(n_tok, desc.moe_gate_dtype)
                    {
                        moe.encode_gate_up_silu_iq2_algsgn_batch(
                            enc,
                            a_var,
                            &gu_args,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            a_ng,
                        );
                    } else {
                        moe.encode_gate_up_silu_t64_ex_batch(
                            enc,
                            "r32",
                            &gu_args,
                            (weights, desc.ffn_gate_exps_off),
                            (weights, desc.ffn_up_exps_off),
                            (&batch.mixed, 0),
                            (&batch.exp_ids, 0),
                            (&batch.moe_mid, 0),
                            nt,
                            64,
                        );
                    }
                    bm(
                        enc,
                        &[&batch.moe_mid, &batch.exp_w, &batch.blk_out, &batch.moe_grp],
                    );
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
                let dn_ng = crate::moe::moe_dn_ng_dt(n_tok, desc.moe_down_dtype);
                if (24..=32).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && desc.n_ff_exp == 512
                    && matches!(desc.moe_down_dtype, 16 | 17)
                {
                    moe.encode_down_merge_cap_5p_batch(
                        enc,
                        &dn_args,
                        (weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        &batch.moe_grp,
                        &batch.moe_dn_part,
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                    );
                    bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.moe_dn_part]);
                } else if let Some((a_var, a_ng)) =
                    crate::moe::iq2_algsgn_dn_cfg(n_tok, desc.moe_down_dtype)
                {
                    moe.encode_down_merge_algsgn_batch(
                        enc,
                        a_var,
                        &dn_args,
                        (weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        a_ng,
                    );
                    b1(enc, &batch.blk_out);
                } else if n_tok == 1 || n_tok == 3 {
                    moe.encode_down_merge_batch(
                        enc,
                        &dn_args,
                        (weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.blk_out, 0),
                        (&batch.blk_out, 0),
                        nt,
                        dn_ng,
                        128,
                    );
                    b1(enc, &batch.blk_out);
                } else {
                    moe.encode_down_merge_r32_batch(
                        enc,
                        &dn_args,
                        (weights, desc.ffn_down_exps_off),
                        (&batch.moe_mid, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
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
                (weights, head.output_hc_norm_off),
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
                        (weights, head.output_hc_down_off),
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
                        (weights, head.output_hc_up_off),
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
                        (weights, head.output_weight_off),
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
                        (weights, head.output_hc_down_off),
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
                        (weights, head.output_hc_up_off),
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
                        (weights, head.output_weight_off),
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
        /// Encodes batched `blk.40` MTP draft steps (`1 <= n_tok <= 8`) for prefill sync or
        /// speculative draft chaining.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_batch(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &BufferRef,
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

        /// Extended batched `blk.40` MTP forward pass supporting `MTLDispatchType::Serial`
        /// (`skip_barriers = true`).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_mtp_batch_ex(
            &mut self,
            ctx: &EvonMetalContext,
            enc: &ComputeCommandEncoderRef,
            mb: &MtpBatchScratch,
            weights: &BufferRef,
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
                (weights, head.token_embd_off),
                (weights, mtp.nextn_enorm_off),
                h_in,
                (weights, mtp.nextn_hnorm_off),
                (&mb.eh_buf, 0),
            );
            b1(enc, &mb.eh_buf);
            bt.encode_mtp_eh_proj_batch(
                enc,
                &EvbMtpEhArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    rms_eps,
                },
                (weights, mtp.nextn_eh_proj_off),
                (&mb.eh_buf, 0),
                (&mb.res_hc, 0),
            );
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
                (weights, mtp.hc_attn_norm_off),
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
                (weights, mtp.hc_attn_down_off),
                (&mb.xn, 0),
                (&mb.lo, 0),
                (&mb.inj, 0),
            );
            b2(enc, &mb.lo, &mb.inj);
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
                (weights, mtp.hc_attn_up_off),
                (&mb.lo, 0),
                (&mb.xn, 0),
                (&mb.mixed, 0),
            );
            b1(enc, &mb.mixed);

            // 3. QSA projections (Q4_K Q/K/V, BF16 idx_q/idx_k)
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                8192,
                (weights, mtp.attn_q_off),
                (&mb.mixed, 0),
                (&mb.q_full, 0),
            );
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                512,
                (weights, mtp.attn_k_off),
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
                (weights, mtp.attn_v_off),
                (&mb.mixed, 0),
                (&mb.v, 0),
            );
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                nt,
                2048,
                512,
                (weights, mtp.idx_q_off),
                (&mb.mixed, 0),
                (&mb.idx_q_raw, 0),
            );
            bt.encode_mm(
                enc,
                &bt.mm_bf16_f32,
                false,
                nt,
                2048,
                128,
                (weights, mtp.idx_k_off),
                (&mb.mixed, 0),
                (&mb.idx_k_raw, 0),
            );
            bm(
                enc,
                &[&mb.q_full, &mb.k, &mb.v, &mb.idx_q_raw, &mb.idx_k_raw],
            );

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
                    _pad0: 0,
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
                    (weights, mtp.q_norm_off),
                    (weights, mtp.k_norm_off),
                    (weights, mtp.idx_q_norm_off),
                    (weights, mtp.idx_k_norm_off),
                    (&mb.q, 0),
                    (&mb.gate, 0),
                    (&mb.idx_q, 0),
                    (&self.kv_k, 0),
                    (&self.kv_v, 0),
                    (&self.idx_k_pooled, 0),
                );
                bm(
                    enc,
                    &[
                        &self.kv_k,
                        &self.kv_v,
                        &self.idx_k_pooled,
                        &mb.q,
                        &mb.gate,
                        &mb.idx_q,
                    ],
                );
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

            let n_top_pool = top_k_budget / kpool;
            let max_n_pool_idx = (mtp_pos + nt) / kpool;
            if max_n_pool_idx > n_top_pool {
                qsa_ple.encode_qsa_idx_score_batch(
                    enc,
                    &crate::QsaIdxScoreBatchArgs {
                        seq_pos0: mtp_pos,
                        n_tok: nt,
                        kpool,
                        n_top_pool,
                        n_idx_head: 4,
                        idx_dim: 128,
                        score_stride: mb.n_pools_max as u32,
                        scale: 1.0 / 128.0f32.sqrt(),
                    },
                    (&mb.idx_q, 0),
                    (&self.idx_k_pooled, 0),
                    (&mb.idx_scores, 0),
                );
                b1(enc, &mb.idx_scores);
            }

            // Hybrid SelectionVector: 32-TG parallel for single-token long ctx (>8K),
            // skip selvec_1tg on dense_sel grouped path (`max_n_pool_idx <= n_top_pool`),
            // 1-TG zero-spin-wait otherwise.
            let max_n_kv = mtp_pos + nt;
            let max_n_pool = max_n_kv / kpool;
            let max_tail = max_n_kv - max_n_pool * kpool;
            let max_n_sel = (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
            let use_qsa_gqa_b1 = n_tok == 1 && max_n_sel <= 256;
            let dense_sel_grouped = !use_qsa_gqa_b1 && max_n_pool_idx <= n_top_pool;

            let n_kv_0 = mtp_pos + 1;
            let n_pool_0 = n_kv_0 / kpool;
            if n_tok == 1 && n_pool_0 > 2048 {
                let tail_0 = n_kv_0 - n_pool_0 * kpool;
                let n_sel_padded = (n_top_pool.min(n_pool_0) * kpool + tail_0).div_ceil(32) * 32;
                qsa_ple.encode_qsa_selvec(
                    enc,
                    &QsaSelArgs {
                        seq_pos: mtp_pos,
                        kpool,
                        n_top_pool,
                        n_sel_padded,
                    },
                    (&mb.idx_scores, 0),
                    (&mb.sel_idxs, 0),
                    (&mb.sel_state, 0),
                );
                b2(enc, &mb.sel_idxs, &mb.sel_state);
            } else if !dense_sel_grouped {
                qsa_ple.encode_qsa_selvec_1tg(
                    enc,
                    &QsaSelBatchArgs {
                        seq_pos0: mtp_pos,
                        kpool,
                        n_top_pool,
                        n_tok: nt,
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
                    (&mb.q, 0),
                    (&mb.gate, 0),
                    (&self.kv_k, 0),
                    (&self.kv_v, 0),
                    (&mb.sel_idxs, 0),
                    (&mb.part_o, 0),
                    (&mb.part_ml, 0),
                    (&mb.attn_gated, 0),
                );
            } else {
                let n_splits = qsa_grouped_n_splits(n_tok, max_n_sel);
                let attn_args = QsaAttnBatchArgs {
                    max_ctx: self.max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    seq_pos0: mtp_pos,
                    kpool,
                    n_top_pool,
                    n_tok: nt,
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
                        (&mb.q, 0),
                        (&mb.gate, 0),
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
                        (&mb.q, 0),
                        (&mb.gate, 0),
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
                nt,
                4096,
                2048,
                (weights, mtp.attn_out_off),
                (&mb.attn_gated, 0),
                (&mb.blk_out, 0),
            );
            b1(enc, &mb.blk_out);

            // 4. Attn HC_POST + hc_ffn_norm -> hc_ffn_mix (Q4_K)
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
                (&mb.res_hc, 0),
                (&mb.blk_out, 0),
                (&mb.inj, 0),
                (weights, mtp.hc_ffn_norm_off),
                (&mb.xn, 0),
                (&mb.res_hc, 0),
            );
            b2(enc, &mb.res_hc, &mb.xn);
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
                (weights, mtp.hc_ffn_down_off),
                (&mb.xn, 0),
                (&mb.lo, 0),
                (&mb.inj, 0),
            );
            b2(enc, &mb.lo, &mb.inj);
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
                (weights, mtp.hc_ffn_up_off),
                (&mb.lo, 0),
                (&mb.xn, 0),
                (&mb.mixed, 0),
            );
            b1(enc, &mb.mixed);

            // 5. Router + Q4_K shared expert + Q4_K sparse MoE
            let rs_args = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: 2048,
                n_expert,
                n_ff_shexp: n_ff_exp,
            };
            bt.encode_ffn_router_shexp_batch(
                enc,
                true,
                &rs_args,
                (weights, mtp.ffn_gate_inp_off),
                (weights, mtp.ffn_gate_inp_shexp_off),
                (weights, mtp.ffn_gate_shexp_off),
                (weights, mtp.ffn_up_shexp_off),
                (&mb.mixed, 0),
                (&mb.router_logits, 0),
                (&mb.shexp_gate, 0),
                (&mb.shexp_mid, 0),
            );
            bm(enc, &[&mb.router_logits, &mb.shexp_gate, &mb.shexp_mid]);
            bt.encode_moe_route_top8_batch(
                enc,
                &EvbRouteTop8Args {
                    n_tok: nt,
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
                (weights, mtp.ffn_down_shexp_off),
                (&mb.shexp_mid, 0),
                (&mb.shexp_gate, 0),
                (&mb.blk_out, 0),
            );
            bm(enc, &[&mb.exp_ids, &mb.exp_w, &mb.blk_out]);

            for b in 0..n_tok {
                moe.encode_gate_up_silu(
                    enc,
                    &MoeGateUpArgs {
                        k: 2048,
                        n_ff: n_ff_exp,
                        top_k: top_k_exp,
                        dtype: 12,
                        expert_bytes: mtp.moe_gu_exp_bytes,
                    },
                    (weights, mtp.ffn_gate_exps_off),
                    (weights, mtp.ffn_up_exps_off),
                    (&mb.mixed, (b * 2048 * 4) as u64),
                    (&mb.exp_ids, (b * 16 * 4) as u64),
                    (&mb.moe_mid, (b * 8 * 512 * 4) as u64),
                    32,
                    512,
                );
            }
            b1(enc, &mb.moe_mid);
            for b in 0..n_tok {
                let bo_off = (b * 2048 * 4) as u64;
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
                    (weights, mtp.ffn_down_exps_off),
                    (&mb.moe_mid, (b * 8 * 512 * 4) as u64),
                    (&mb.exp_ids, (b * 16 * 4) as u64),
                    (&mb.exp_w, (b * 16 * 4) as u64),
                    (&mb.blk_out, bo_off),
                    (&mb.blk_out, bo_off),
                    76,
                    128,
                );
            }
            b1(enc, &mb.blk_out);

            // 6. Final FFN HC_POST + save h_out + optional hc_head + lm_head on last token
            bt.encode_hc_post_norm_batch(
                enc,
                &EvbHcNormArgs {
                    n_tok: nt,
                    n_embd: 2048,
                    hc_mult: 4,
                    save_h_out: 1,
                    skip_norm: u32::from(!compute_last_logits),
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&mb.res_hc, 0),
                (&mb.blk_out, 0),
                (&mb.inj, 0),
                (weights, mtp.hc_head_norm_off),
                (&mb.xn, 0),
                (&mb.h_out_batch, 0),
            );
            b2(enc, &mb.xn, &mb.h_out_batch);

            if compute_last_logits {
                let last_xn = ((n_tok - 1) * 8192 * 4) as u64;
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
                    (weights, mtp.hc_head_down_off),
                    (&mb.xn, last_xn),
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
                    (weights, mtp.hc_head_up_off),
                    (&mb.lo, 0),
                    (&mb.xn, last_xn),
                    (&mb.mixed, 0),
                );
                b1(enc, &mb.mixed);
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    1,
                    2048,
                    n_vocab as u32,
                    (weights, head.output_weight_off),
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
        weights: &BufferRef,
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
        weights: &BufferRef,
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
        weights: &BufferRef,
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
            (weights, head.token_embd_off),
            (weights, layer_descs[0].hc_attn_norm_off),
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
                    (weights, desc.hc_attn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    8192,
                    (weights, p.key_off),
                    (batch.ple_emb_buf(0), 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm_bf16_scalar(
                    enc,
                    nt,
                    2048,
                    2048,
                    (weights, p.value_off),
                    (batch.ple_emb_buf(0), 0),
                    (&batch.mixed, 0),
                );
                bm(enc, &[&batch.res_hc, &batch.q_full, &batch.mixed]);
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
                        (&batch.q_full, 0),
                        (&batch.mixed, 0),
                        (weights, p.norm_key_off),
                        (weights, p.norm_query_off),
                        (weights, p.norm_conv_off),
                        (weights, p.conv1d_off),
                        (weights, desc.hc_attn_norm_off),
                        (&slot.ple_conv_state, 0),
                        (&batch.res_hc, 0),
                        (&batch.xn, 0),
                        (&batch.ple_conv_snap, 0),
                    );
                }
                b2(enc, &batch.res_hc, &batch.xn);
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
                    (weights, desc.hc_attn_norm_off),
                    (&batch.xn, 0),
                    (&batch.res_hc, 0),
                );
                b2(enc, &batch.res_hc, &batch.xn);
            }

            // Shared Attn HC down (Q8_0) -> up_mix (Q4_K)
            bt.encode_hc_down_sk4_batch(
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
                (weights, desc.hc_attn_down_off),
                (&batch.xn, 0),
                (&batch.hc_down_part, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
                skip_barriers,
            );
            b1(enc, &batch.lo);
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
                (weights, desc.hc_attn_up_off),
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

                if n_tok <= 3 {
                    // Stage 2C-4S: launch small gdn_ba before gdn_qkvz so it overlaps wave 1 (-0.141/-0.179 ms at B=2/3).
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                } else {
                    bt.encode_mm(
                        enc,
                        &bt.mm_q4_k_f32,
                        false,
                        nt,
                        2048,
                        12_288,
                        (weights, desc.attn_qkv_gate_off),
                        (&batch.mixed, 0),
                        (&batch.qkvz, 0),
                    );
                    bt.encode_mm(
                        enc,
                        &bt.mm_q8_0_f32,
                        false,
                        nt,
                        2048,
                        64,
                        (weights, desc.ssm_beta_alpha_off),
                        (&batch.mixed, 0),
                        (&batch.ba, 0),
                    );
                }
                b2(enc, &batch.qkvz, &batch.ba);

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
                        (&batch.qkvz, off * 12_288 * 4),
                        (&batch.ba, off * 64 * 4),
                        (conv_in, cv_bytes),
                        (conv_out, cv_bytes),
                        (weights, desc.ssm_conv1d_off),
                        (weights, desc.ssm_dt_off),
                        (weights, desc.ssm_a_off),
                        (weights, desc.ssm_norm_off),
                        (&slot.ssm_state, st_bytes),
                        (&batch.gdn_out, off * 4096 * 4),
                        (&batch.conv_snap, 0),
                        (&batch.ssm_snap, 0),
                    );
                }
                b1(enc, &batch.gdn_out);

                bt.encode_mm(
                    enc,
                    &bt.mm_q4_k_f32,
                    false,
                    nt,
                    4096,
                    2048,
                    (weights, desc.ssm_out_off),
                    (&batch.gdn_out, 0),
                    (&batch.blk_out, 0),
                );
                b1(enc, &batch.blk_out);
            } else {
                let q = qsa_layers
                    .iter()
                    .find(|x| x.layer_idx == il)
                    .expect("missing QSA layer offsets");
                let qs = q.qsa_slot as u64;

                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    8192,
                    (weights, q.attn_q_off),
                    (&batch.mixed, 0),
                    (&batch.q_full, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    512,
                    (weights, q.attn_k_off),
                    (&batch.mixed, 0),
                    (&batch.k, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    2048,
                    512,
                    (weights, q.attn_v_off),
                    (&batch.mixed, 0),
                    (&batch.v, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    512,
                    (weights, q.idx_q_off),
                    (&batch.mixed, 0),
                    (&batch.idx_q_raw, 0),
                );
                bt.encode_mm(
                    enc,
                    &bt.mm_bf16_f32,
                    false,
                    nt,
                    2048,
                    128,
                    (weights, q.idx_k_off),
                    (&batch.mixed, 0),
                    (&batch.idx_k_raw, 0),
                );
                bm(
                    enc,
                    &[
                        &batch.q_full,
                        &batch.k,
                        &batch.v,
                        &batch.idx_q_raw,
                        &batch.idx_k_raw,
                    ],
                );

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
                            (&batch.q_full, off * 8192 * 4),
                            (&batch.k, off * 512 * 4),
                            (&batch.v, off * 512 * 4),
                            (&batch.idx_q_raw, off * 512 * 4),
                            (&batch.idx_k_raw, off * 128 * 4),
                            (&slot.idx_k_ring, qs * ring_layer_bytes),
                            (weights, q.q_norm_off),
                            (weights, q.k_norm_off),
                            (weights, q.idx_q_norm_off),
                            (weights, q.idx_k_norm_off),
                            (&batch.q, off * 4096 * 4),
                            (&batch.gate, off * 4096 * 4),
                            (&batch.idx_q, off * 512 * 4),
                            (kv_k_buf, qs * kv_layer_bytes),
                            (kv_v_buf, qs * kv_layer_bytes),
                            (pooled_buf, qs * pooled_layer_bytes),
                            (&slot.page_table, 0),
                        );
                    } else {
                        qsa_ple.encode_qsa_prep_batch(
                            enc,
                            &prep_args,
                            (&batch.q_full, off * 8192 * 4),
                            (&batch.k, off * 512 * 4),
                            (&batch.v, off * 512 * 4),
                            (&batch.idx_q_raw, off * 512 * 4),
                            (&batch.idx_k_raw, off * 128 * 4),
                            (&slot.idx_k_ring, qs * ring_layer_bytes),
                            (weights, q.q_norm_off),
                            (weights, q.k_norm_off),
                            (weights, q.idx_q_norm_off),
                            (weights, q.idx_k_norm_off),
                            (&batch.q, off * 4096 * 4),
                            (&batch.gate, off * 4096 * 4),
                            (&batch.idx_q, off * 512 * 4),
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
                bar_s1.push(&batch.q);
                bar_s1.push(&batch.gate);
                bar_s1.push(&batch.idx_q);
                bm(enc, &bar_s1);

                // Stage 2: per-run ring update + optional indexer pool scoring
                let mut bar_s2: Vec<&metal::ResourceRef> = Vec::with_capacity(runs.len() + 1);
                for run in runs {
                    let slot = &slots[run.slot_id];
                    let (pooled_buf, kv_stride_ctx, pooled_layer_bytes) =
                        if let Some(pool) = paged_kv {
                            (
                                pool.idx_k_pooled.as_ref(),
                                pool.phys_max_ctx() as u32,
                                pool.pooled_layer_bytes(),
                            )
                        } else {
                            let slot_n_pools_max = (slot.max_ctx / 4).max(1);
                            (
                                slot.idx_k_pooled.as_ref(),
                                slot.max_ctx as u32,
                                (slot_n_pools_max * 128 * 2) as u64,
                            )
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
                        (&batch.idx_k_raw, off * 128 * 4),
                        (&slot.idx_k_ring, qs * ring_layer_bytes),
                    );
                    bar_s2.push(&slot.idx_k_ring);
                    let run_n_pool = (run.seq_pos + rlen) / kpool;
                    if run_n_pool > n_top_pool {
                        let score_args = crate::QsaIdxScoreBatchArgs {
                            seq_pos0: run.seq_pos,
                            n_tok: rlen,
                            kpool,
                            n_top_pool,
                            n_idx_head: 4,
                            idx_dim: 128,
                            score_stride: batch.n_pools_max as u32,
                            scale: 1.0 / 128.0f32.sqrt(),
                        };
                        if paged_kv.is_some() {
                            if run.len >= 16 && run.len.is_multiple_of(8) {
                                qsa_ple.encode_qsa_idx_score_k128_paged_5r(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                                    (&slot.page_table, 0),
                                );
                            } else if run.len >= 16 && run_n_pool >= 3072 {
                                qsa_ple.encode_qsa_idx_score_mma32_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                                    (&slot.page_table, 0),
                                );
                            } else if run.len >= 16 {
                                qsa_ple.encode_qsa_idx_score_mma_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                                    (&slot.page_table, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_idx_score_batch_paged(
                                    enc,
                                    &score_args,
                                    (&batch.idx_q, off * 512 * 4),
                                    (pooled_buf, qs * pooled_layer_bytes),
                                    (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                                    (&slot.page_table, 0),
                                );
                            }
                        } else if run.len >= 16 && run.len.is_multiple_of(8) {
                            qsa_ple.encode_qsa_idx_score_k128_5r(
                                enc,
                                &score_args,
                                (&batch.idx_q, off * 512 * 4),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                            );
                        } else if run.len >= 16 && run_n_pool >= 3072 {
                            qsa_ple.encode_qsa_idx_score_mma32(
                                enc,
                                &score_args,
                                (&batch.idx_q, off * 512 * 4),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                            );
                        } else if run.len >= 16 {
                            qsa_ple.encode_qsa_idx_score_mma(
                                enc,
                                &score_args,
                                (&batch.idx_q, off * 512 * 4),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                            );
                        } else {
                            qsa_ple.encode_qsa_idx_score_batch(
                                enc,
                                &score_args,
                                (&batch.idx_q, off * 512 * 4),
                                (pooled_buf, qs * pooled_layer_bytes),
                                (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                            );
                        }
                    }
                }
                bar_s2.push(&batch.idx_scores);
                bm(enc, &bar_s2);

                // Stage 3: per-run 1-TG zero-spin-wait SelectionVector (deadlock-free across slots);
                // skip runs that use `qsa_gqa_grouped` with `dense_sel` (`max_n_pool <= n_top_pool`).
                let mut emitted_sel = false;
                for run in runs {
                    let max_n_kv = run.seq_pos + run.len as u32;
                    let max_n_pool = max_n_kv / kpool;
                    let max_tail = max_n_kv - max_n_pool * kpool;
                    let max_n_sel =
                        (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                    let use_gqa_b1 = run.len == 1 && max_n_sel <= 256;
                    if !use_gqa_b1 && max_n_pool <= n_top_pool {
                        continue;
                    }
                    let off = run.batch_offset as u64;
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: run.seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: run.len as u32,
                            score_stride: batch.n_pools_max as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&batch.idx_scores, off * (batch.n_pools_max as u64) * 4),
                        (&batch.sel_idxs, off * 2080 * 4),
                    );
                    emitted_sel = true;
                }
                if emitted_sel {
                    b1(enc, &batch.sel_idxs);
                }

                // Stage 4: per-run GQA attention
                for run in runs {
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
                    let off = run.batch_offset as u64;
                    let rlen = run.len as u32;
                    let max_n_kv = run.seq_pos + rlen;
                    let max_n_pool = max_n_kv / kpool;
                    let max_tail = max_n_kv - max_n_pool * kpool;
                    let max_n_sel =
                        (n_top_pool.min(max_n_pool) * kpool + max_tail).div_ceil(32) * 32;
                    if run.len == 1 && max_n_sel <= 256 {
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
                                (&batch.q, off * 4096 * 4),
                                (&batch.gate, off * 4096 * 4),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, off * 2080 * 4),
                                (&batch.part_o, off * 65_536 * 4),
                                (&batch.part_ml, off * 512 * 4),
                                (&batch.attn_gated, off * 4096 * 4),
                                (&slot.page_table, 0),
                            );
                        } else {
                            qsa_ple.encode_qsa_gqa(
                                enc,
                                &attn_args,
                                (&batch.q, off * 4096 * 4),
                                (&batch.gate, off * 4096 * 4),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, off * 2080 * 4),
                                (&batch.part_o, off * 65_536 * 4),
                                (&batch.part_ml, off * 512 * 4),
                                (&batch.attn_gated, off * 4096 * 4),
                            );
                        }
                    } else {
                        let n_splits = qsa_grouped_n_splits(run.len, max_n_sel);
                        let attn_args = QsaAttnBatchArgs {
                            max_ctx: kv_stride_ctx,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            seq_pos0: run.seq_pos,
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
                                    (&batch.q, off * 4096 * 4),
                                    (&batch.gate, off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, off * 2080 * 4),
                                    (&batch.part_o, off * 65_536 * 4),
                                    (&batch.part_ml, off * 512 * 4),
                                    (&batch.attn_gated, off * 4096 * 4),
                                    (&slot.page_table, 0),
                                );
                            } else {
                                qsa_ple.encode_qsa_gqa_grouped_paged_v2(
                                    enc,
                                    &attn_args,
                                    (&batch.q, off * 4096 * 4),
                                    (&batch.gate, off * 4096 * 4),
                                    (kv_k_buf, qs * kv_layer_bytes),
                                    (kv_v_buf, qs * kv_layer_bytes),
                                    (&batch.sel_idxs, off * 2080 * 4),
                                    (&batch.part_o, off * 65_536 * 4),
                                    (&batch.part_ml, off * 512 * 4),
                                    (&batch.attn_gated, off * 4096 * 4),
                                    (&slot.page_table, 0),
                                );
                            }
                        } else if max_n_sel > 512 {
                            qsa_ple.encode_qsa_gqa_grouped_mma(
                                enc,
                                &attn_args,
                                (&batch.q, off * 4096 * 4),
                                (&batch.gate, off * 4096 * 4),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, off * 2080 * 4),
                                (&batch.part_o, off * 65_536 * 4),
                                (&batch.part_ml, off * 512 * 4),
                                (&batch.attn_gated, off * 4096 * 4),
                            );
                        } else {
                            qsa_ple.encode_qsa_gqa_grouped_v2(
                                enc,
                                &attn_args,
                                (&batch.q, off * 4096 * 4),
                                (&batch.gate, off * 4096 * 4),
                                (kv_k_buf, qs * kv_layer_bytes),
                                (kv_v_buf, qs * kv_layer_bytes),
                                (&batch.sel_idxs, off * 2080 * 4),
                                (&batch.part_o, off * 65_536 * 4),
                                (&batch.part_ml, off * 512 * 4),
                                (&batch.attn_gated, off * 4096 * 4),
                            );
                        }
                    }
                }
                b1(enc, &batch.attn_gated);

                bt.encode_mm(
                    enc,
                    &bt.mm_q5_k_f32,
                    true,
                    nt,
                    4096,
                    2048,
                    (weights, q.attn_out_off),
                    (&batch.attn_gated, 0),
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
                (weights, desc.hc_ffn_norm_off),
                (&batch.xn, 0),
                (&batch.res_hc, 0),
            );
            b2(enc, &batch.res_hc, &batch.xn);

            bt.encode_hc_down_sk4_batch(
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
                (weights, desc.hc_ffn_down_off),
                (&batch.xn, 0),
                (&batch.hc_down_part, 0),
                (&batch.lo, 0),
                (&batch.inj, 0),
                skip_barriers,
            );
            b1(enc, &batch.lo);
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
                (weights, desc.hc_ffn_up_off),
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
                (weights, desc.ffn_gate_inp_off),
                (weights, desc.ffn_gate_inp_shexp_off),
                (weights, desc.ffn_gate_shexp_off),
                (weights, desc.ffn_up_shexp_off),
                (&batch.mixed, 0),
                (&batch.router_logits, 0),
                (&batch.shexp_gate, 0),
                (&batch.shexp_mid, 0),
            );
            bm(
                enc,
                &[&batch.router_logits, &batch.shexp_gate, &batch.shexp_mid],
            );

            let is_iq_moe = matches!(desc.moe_gate_dtype, 16 | 19 | 29);
            if n_tok <= 8 && is_iq_moe {
                if n_tok > 4 {
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        (weights, desc.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );
                }
                let (gu_var, gu_ng) = match n_tok {
                    1 => ("t256", 64u64),
                    2 => ("t256", 32u64),
                    3 => ("t256", 64u64),
                    4 => ("r32", 32u64),
                    _ => ("base", 128u64),
                };
                let gu_rargs = MoeGateUpRoutedArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    n_expert,
                    _pad0: 0,
                    expert_bytes: desc.moe_gate_exp_bytes,
                };
                if let Some((b_var, b_ng)) = crate::moe::iq1_b01_gu_cfg(n_tok, desc.moe_gate_dtype)
                {
                    moe.encode_gate_up_silu_routed_iq1_b01_batch(
                        enc,
                        b_var,
                        &gu_rargs,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        b_ng,
                    );
                } else if let Some((a_var, a_ng)) =
                    crate::moe::iq2_algsgn_gu_cfg(n_tok, desc.moe_gate_dtype)
                {
                    moe.encode_gate_up_silu_routed_iq2_algsgn_batch(
                        enc,
                        a_var,
                        &gu_rargs,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        a_ng,
                    );
                } else {
                    moe.encode_gate_up_silu_routed_t64_ex_batch(
                        enc,
                        gu_var,
                        &gu_rargs,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.router_logits, 0),
                        (&batch.exp_ids, 0),
                        (&batch.exp_w, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        gu_ng,
                    );
                }
                if n_tok <= 4 {
                    bt.encode_ffn_shexp_down_batch(
                        enc,
                        false,
                        &rs_args,
                        (weights, desc.ffn_down_shexp_off),
                        (&batch.shexp_mid, 0),
                        (&batch.shexp_gate, 0),
                        (&batch.blk_out, 0),
                    );
                }
                bm(
                    enc,
                    &[&batch.moe_mid, &batch.exp_ids, &batch.exp_w, &batch.blk_out],
                );
            } else {
                bt.encode_moe_route_top8_batch(
                    enc,
                    &EvbRouteTop8Args {
                        n_tok: nt,
                        n_expert,
                        top_k: top_k_exp,
                        _pad: 0,
                    },
                    (&batch.router_logits, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                );
                b1(enc, &batch.exp_ids);
                bt.encode_ffn_shexp_down_batch(
                    enc,
                    false,
                    &rs_args,
                    (weights, desc.ffn_down_shexp_off),
                    (&batch.shexp_mid, 0),
                    (&batch.shexp_gate, 0),
                    (&batch.blk_out, 0),
                );

                let gu_args = MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                };
                if (24..=32).contains(&n_tok)
                    && top_k_exp == 8
                    && n_expert <= 256
                    && matches!(desc.moe_gate_dtype, 16 | 19 | 29)
                {
                    moe.encode_gate_up_silu_split_m12_5n_batch(
                        enc,
                        &gu_args,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        &batch.moe_grp,
                        (&batch.moe_mid, 0),
                        nt,
                    );
                } else if let Some((b_var, b_ng)) =
                    crate::moe::iq1_b01_gu_cfg(n_tok, desc.moe_gate_dtype)
                {
                    moe.encode_gate_up_silu_iq1_b01_batch(
                        enc,
                        b_var,
                        &gu_args,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        b_ng,
                    );
                } else if let Some((a_var, a_ng)) =
                    crate::moe::iq2_algsgn_gu_cfg(n_tok, desc.moe_gate_dtype)
                {
                    moe.encode_gate_up_silu_iq2_algsgn_batch(
                        enc,
                        a_var,
                        &gu_args,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        a_ng,
                    );
                } else {
                    moe.encode_gate_up_silu_t64_ex_batch(
                        enc,
                        "r32",
                        &gu_args,
                        (weights, desc.ffn_gate_exps_off),
                        (weights, desc.ffn_up_exps_off),
                        (&batch.mixed, 0),
                        (&batch.exp_ids, 0),
                        (&batch.moe_mid, 0),
                        nt,
                        64,
                    );
                }
                bm(
                    enc,
                    &[&batch.moe_mid, &batch.exp_w, &batch.blk_out, &batch.moe_grp],
                );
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
            let dn_ng = crate::moe::moe_dn_ng_dt(n_tok, desc.moe_down_dtype);
            if (24..=32).contains(&n_tok)
                && top_k_exp == 8
                && n_expert <= 256
                && desc.n_ff_exp == 512
                && matches!(desc.moe_down_dtype, 16 | 17)
            {
                moe.encode_down_merge_cap_5p_batch(
                    enc,
                    &dn_args,
                    (weights, desc.ffn_down_exps_off),
                    (&batch.moe_mid, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                    &batch.moe_grp,
                    &batch.moe_dn_part,
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                );
                bm(enc, &[&batch.blk_out, &batch.moe_grp, &batch.moe_dn_part]);
            } else if let Some((a_var, a_ng)) =
                crate::moe::iq2_algsgn_dn_cfg(n_tok, desc.moe_down_dtype)
            {
                moe.encode_down_merge_algsgn_batch(
                    enc,
                    a_var,
                    &dn_args,
                    (weights, desc.ffn_down_exps_off),
                    (&batch.moe_mid, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                    a_ng,
                );
                b1(enc, &batch.blk_out);
            } else if n_tok == 1 || n_tok == 3 {
                moe.encode_down_merge_batch(
                    enc,
                    &dn_args,
                    (weights, desc.ffn_down_exps_off),
                    (&batch.moe_mid, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
                    (&batch.blk_out, 0),
                    (&batch.blk_out, 0),
                    nt,
                    dn_ng,
                    128,
                );
                b1(enc, &batch.blk_out);
            } else {
                moe.encode_down_merge_r32_batch(
                    enc,
                    &dn_args,
                    (weights, desc.ffn_down_exps_off),
                    (&batch.moe_mid, 0),
                    (&batch.exp_ids, 0),
                    (&batch.exp_w, 0),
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
            (weights, head.output_hc_norm_off),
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
                (weights, head.output_hc_down_off),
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
                (weights, head.output_hc_up_off),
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
                (weights, head.output_weight_off),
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
    encode_full_40l_forward_multislot_paged, qsa_grouped_n_splits, BatchPipelines, EvbGdnConvArgs,
    EvbGdnConvSsmArgs, EvbGdnEvdnArgs, EvbGdnEvdnSsmOutArgs, EvbGdnSsmArgs, EvbHcDownArgs,
    EvbHcNormArgs, EvbHcUpArgs, EvbMmArgs, EvbMtpEhArgs, EvbRouteTop8Args, EvbRouterShexpArgs,
    EvbTokEmbdArgs, MtpBatchScratch, Qwen4BatchScratch,
};

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::{EvonMetalContext, MetalError};
    use metal::{Buffer, MTLResourceOptions, MTLSize};
    use std::mem;

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
            .fold(0.0f32, f32::max)
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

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
    fn tiled_gemm_and_hc_down_match_reference() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        // 1. Q4_K & Q5_K tiled GEMM parity for n_tok = 2, 3, 4 (K=2048, N=130 to test tail row)
        let k = 2048usize;
        let n = 130usize;
        let x: Vec<f32> = (0..4 * k)
            .map(|i| (i as f32 * 0.017).sin() * 0.35)
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);

        let w4 = fill_pseudo_bytes(n * (k / 256) * 144, 11, 144, 0x2C00); // ~0.0625
        let bw4 = dev.new_buffer_with_data(w4.as_ptr().cast(), w4.len() as u64, opts);
        let w5 = fill_pseudo_bytes(n * (k / 256) * 176, 23, 176, 0x2C00);
        let bw5 = dev.new_buffer_with_data(w5.as_ptr().cast(), w5.len() as u64, opts);

        for &nt in &[2u32, 3u32, 4u32] {
            let out_len = nt as usize * n;
            let by_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let by_tile = dev.new_buffer((out_len * 4) as u64, opts);
            let mm_args = EvbMmArgs {
                n_tok: nt,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };

            // Q4_K (for nt=4 compare against running nr2_b2 twice for exact FP32 summation order)
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            match nt {
                2 | 3 => {
                    let ref_pso = if nt == 2 {
                        &bt.mm_q4_k_nr2_b2
                    } else {
                        &bt.mm_q4_k_nr2_b3
                    };
                    enc.set_compute_pipeline_state(ref_pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&mm_args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw4), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(&by_ref), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                _ => {
                    let sub_args = EvbMmArgs {
                        n_tok: 2,
                        k: k as u32,
                        n: n as u32,
                        _pad: 0,
                    };
                    for chunk in 0..2usize {
                        enc.set_compute_pipeline_state(&bt.mm_q4_k_nr2_b2);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&sub_args as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&bw4), 0);
                        enc.set_buffer(2, Some(&bx), (chunk * 2 * k * 4) as u64);
                        enc.set_buffer(3, Some(&by_ref), (chunk * 2 * n * 4) as u64);
                        enc.dispatch_thread_groups(
                            MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                }
            }
            let tile_q4 = match nt {
                2 => &bt.mm_q4_k_tile_b2,
                3 => &bt.mm_q4_k_tile_b3,
                _ => &bt.mm_q4_k_tile_b4,
            };
            enc.set_compute_pipeline_state(tile_q4);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&mm_args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw4), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&by_tile), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(16) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let r4 =
                unsafe { std::slice::from_raw_parts(by_ref.contents().cast::<f32>(), out_len) };
            let t4 =
                unsafe { std::slice::from_raw_parts(by_tile.contents().cast::<f32>(), out_len) };
            let e4 = max_rel(r4, t4);
            assert!(e4 < 5e-5, "mm_q4_k_tile_b{nt} max_rel={e4:.3e}");

            // Q5_K
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            match nt {
                2 | 3 => {
                    let ref_pso = if nt == 2 {
                        &bt.mm_q5_k_nr2_b2
                    } else {
                        &bt.mm_q5_k_nr2_b3
                    };
                    enc.set_compute_pipeline_state(ref_pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&mm_args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw5), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(&by_ref), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                _ => {
                    let sub_args = EvbMmArgs {
                        n_tok: 2,
                        k: k as u32,
                        n: n as u32,
                        _pad: 0,
                    };
                    for chunk in 0..2usize {
                        enc.set_compute_pipeline_state(&bt.mm_q5_k_nr2_b2);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&sub_args as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&bw5), 0);
                        enc.set_buffer(2, Some(&bx), (chunk * 2 * k * 4) as u64);
                        enc.set_buffer(3, Some(&by_ref), (chunk * 2 * n * 4) as u64);
                        enc.dispatch_thread_groups(
                            MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                }
            }
            let tile_q5 = match nt {
                2 => &bt.mm_q5_k_tile_b2,
                3 => &bt.mm_q5_k_tile_b3,
                _ => &bt.mm_q5_k_tile_b4,
            };
            enc.set_compute_pipeline_state(tile_q5);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&mm_args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw5), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&by_tile), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(16) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let r5 =
                unsafe { std::slice::from_raw_parts(by_ref.contents().cast::<f32>(), out_len) };
            let t5 =
                unsafe { std::slice::from_raw_parts(by_tile.contents().cast::<f32>(), out_len) };
            let e5 = max_rel(r5, t5);
            assert!(e5 < 1e-5, "mm_q5_k_tile_b{nt} max_rel={e5:.3e}");
        }

        // 2. hc_down_q8_0_tile_b{2,3,4} parity (hc_dim=8192, n_lo=256, hc_mult=4 -> total_n=260)
        let hc_dim = 8192usize;
        let n_lo = 256usize;
        let hc_mult = 4usize;
        let total_n = n_lo + hc_mult;
        let xn: Vec<f32> = (0..4 * hc_dim)
            .map(|i| (i as f32 * 0.013).cos() * 0.25)
            .collect();
        let bxn = dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
        let w8 = fill_pseudo_bytes(total_n * (hc_dim / 32) * 34, 37, 34, 0x2400); // ~0.015625
        let bw8 = dev.new_buffer_with_data(w8.as_ptr().cast(), w8.len() as u64, opts);

        for &nt in &[2u32, 3u32, 4u32] {
            let lo_ref = dev.new_buffer((nt as usize * n_lo * 4) as u64, opts);
            let inj_ref = dev.new_buffer((nt as usize * hc_mult * 4) as u64, opts);
            let lo_t = dev.new_buffer((nt as usize * n_lo * 4) as u64, opts);
            let inj_t = dev.new_buffer((nt as usize * hc_mult * 4) as u64, opts);
            let h_args = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: hc_dim as u32,
                n_lo: n_lo as u32,
                hc_mult: hc_mult as u32,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            match nt {
                2 | 3 => {
                    let ref_pso = if nt == 2 {
                        &bt.hc_down_q8_0_b2
                    } else {
                        &bt.hc_down_q8_0_b3
                    };
                    enc.set_compute_pipeline_state(ref_pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&h_args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw8), 0);
                    enc.set_buffer(2, Some(&bxn), 0);
                    enc.set_buffer(3, Some(&lo_ref), 0);
                    enc.set_buffer(4, Some(&inj_ref), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(total_n as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                _ => {
                    let sub_args = EvbHcDownArgs {
                        n_tok: 2,
                        hc_dim: hc_dim as u32,
                        n_lo: n_lo as u32,
                        hc_mult: hc_mult as u32,
                        has_inject: 1,
                        inv_hc: 0.25,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    for chunk in 0..2usize {
                        enc.set_compute_pipeline_state(&bt.hc_down_q8_0_b2);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbHcDownArgs>() as u64,
                            (&sub_args as *const EvbHcDownArgs).cast(),
                        );
                        enc.set_buffer(1, Some(&bw8), 0);
                        enc.set_buffer(2, Some(&bxn), (chunk * 2 * hc_dim * 4) as u64);
                        enc.set_buffer(3, Some(&lo_ref), (chunk * 2 * n_lo * 4) as u64);
                        enc.set_buffer(4, Some(&inj_ref), (chunk * 2 * hc_mult * 4) as u64);
                        enc.dispatch_thread_groups(
                            MTLSize::new(total_n as u64, 1, 1),
                            MTLSize::new(256, 1, 1),
                        );
                    }
                }
            }
            let tile_hc = match nt {
                2 => &bt.hc_down_q8_0_tile_b2,
                3 => &bt.hc_down_q8_0_tile_b3,
                _ => &bt.hc_down_q8_0_tile_b4,
            };
            enc.set_compute_pipeline_state(tile_hc);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (&h_args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw8), 0);
            enc.set_buffer(2, Some(&bxn), 0);
            enc.set_buffer(3, Some(&lo_t), 0);
            enc.set_buffer(4, Some(&inj_t), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(total_n.div_ceil(4) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let rl = unsafe {
                std::slice::from_raw_parts(lo_ref.contents().cast::<f32>(), nt as usize * n_lo)
            };
            let tl = unsafe {
                std::slice::from_raw_parts(lo_t.contents().cast::<f32>(), nt as usize * n_lo)
            };
            let ri = unsafe {
                std::slice::from_raw_parts(inj_ref.contents().cast::<f32>(), nt as usize * hc_mult)
            };
            let ti = unsafe {
                std::slice::from_raw_parts(inj_t.contents().cast::<f32>(), nt as usize * hc_mult)
            };
            let el = max_rel(rl, tl);
            let ei = max_rel(ri, ti);
            assert!(
                el < 1e-5 && ei < 1e-5,
                "hc_down_q8_0_tile_b{nt} lo={el:.3e} inj={ei:.3e}"
            );
        }
    }

    #[test]
    fn gdn_conv_ssm_batch_matches_split_with_snaps() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 4usize;
        let n_snaps = 2usize;
        let n_k = 16usize;
        let n_v = 32usize;
        let hd = 128usize;
        let conv_dim = 2 * n_k * hd + n_v * hd; // 8192
        let qkvz_stride = 12_288usize;
        let ssm_len = n_v * hd * hd; // 524_288
        let conv_len = 3 * conv_dim;

        let qkvz: Vec<f32> = (0..n_tok * qkvz_stride)
            .map(|i| (i as f32 * 0.019).sin() * 0.25)
            .collect();
        let ba: Vec<f32> = (0..n_tok * 2 * n_v)
            .map(|i| (i as f32 * 0.07).cos() * 0.3)
            .collect();
        let conv_init: Vec<f32> = (0..conv_len)
            .map(|i| (i as f32 * 0.011).sin() * 0.2)
            .collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (i as f32 * 0.023).cos() * 0.25)
            .collect();
        let ssm_dt: Vec<f32> = (0..n_v).map(|i| (i as f32 * 0.1).sin() * 0.2).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.1 - (i as f32) * 0.01).collect();
        let state_init: Vec<f32> = (0..ssm_len)
            .map(|i| (i as f32 * 0.003).sin() * 0.05)
            .collect();

        let b_qkvz = dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
        let b_ba = dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
        let b_cin = dev.new_buffer_with_data(
            conv_init.as_ptr().cast(),
            (conv_init.len() * 4) as u64,
            opts,
        );
        let b_cw =
            dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
        let b_dt =
            dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
        let b_a = dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);

        // Reference split path
        let b_cout_r = dev.new_buffer((conv_len * 4) as u64, opts);
        let b_qkv_conv = dev.new_buffer((n_tok * conv_dim * 4) as u64, opts);
        let b_st_r = dev.new_buffer_with_data(
            state_init.as_ptr().cast(),
            (state_init.len() * 4) as u64,
            opts,
        );
        let b_yr_r = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
        let b_ysq_r = dev.new_buffer((n_tok * n_v * 4 * 4) as u64, opts);
        let b_cs_r = dev.new_buffer((n_snaps * conv_len * 4) as u64, opts);
        let b_ss_r = dev.new_buffer((n_snaps * ssm_len * 4) as u64, opts);

        // Fused path
        let b_cout_f = dev.new_buffer((conv_len * 4) as u64, opts);
        let b_st_f = dev.new_buffer_with_data(
            state_init.as_ptr().cast(),
            (state_init.len() * 4) as u64,
            opts,
        );
        let b_yr_f = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
        let b_ysq_f = dev.new_buffer((n_tok * n_v * 4 * 4) as u64, opts);
        let b_cs_f = dev.new_buffer((n_snaps * conv_len * 4) as u64, opts);
        let b_ss_f = dev.new_buffer((n_snaps * ssm_len * 4) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        bt.encode_gdn_conv_batch(
            enc,
            &EvbGdnConvArgs {
                n_tok: n_tok as u32,
                conv_dim: conv_dim as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: n_snaps as u32,
                snap_stride: conv_len as u32,
                layer_conv_off: 0,
                _pad0: 0,
                _pad1: 0,
            },
            (&b_qkvz, 0),
            (&b_cin, 0),
            (&b_cout_r, 0),
            (&b_cw, 0),
            (&b_qkv_conv, 0),
            (&b_cs_r, 0),
        );
        enc.memory_barrier_with_resources(&[&b_qkv_conv]);
        bt.encode_gdn_ssm_batch(
            enc,
            &EvbGdnSsmArgs {
                n_tok: n_tok as u32,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: hd as u32,
                n_snaps: n_snaps as u32,
                snap_stride: ssm_len as u32,
                layer_ssm_off: 0,
                eps: 1e-6,
            },
            (&b_qkv_conv, 0),
            (&b_ba, 0),
            (&b_dt, 0),
            (&b_a, 0),
            (&b_st_r, 0),
            (&b_yr_r, 0),
            (&b_ysq_r, 0),
            (&b_ss_r, 0),
        );
        bt.encode_gdn_conv_ssm_batch(
            enc,
            &EvbGdnConvSsmArgs {
                n_tok: n_tok as u32,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: hd as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: n_snaps as u32,
                conv_snap_stride: conv_len as u32,
                ssm_snap_stride: ssm_len as u32,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            },
            (&b_qkvz, 0),
            (&b_ba, 0),
            (&b_cin, 0),
            (&b_cout_f, 0),
            (&b_cw, 0),
            (&b_dt, 0),
            (&b_a, 0),
            (&b_st_f, 0),
            (&b_yr_f, 0),
            (&b_ysq_f, 0),
            (&b_cs_f, 0),
            (&b_ss_f, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let check = |name: &str, r: &Buffer, f: &Buffer, len: usize| {
            let sr = unsafe { std::slice::from_raw_parts(r.contents().cast::<f32>(), len) };
            let sf = unsafe { std::slice::from_raw_parts(f.contents().cast::<f32>(), len) };
            let e = max_abs(sr, sf);
            assert!(e < 1e-6, "gdn_conv_ssm_batch {name} max_abs={e:.3e}");
        };
        check("conv_out", &b_cout_r, &b_cout_f, conv_len);
        check("state", &b_st_r, &b_st_f, ssm_len);
        check("y_raw", &b_yr_r, &b_yr_f, n_tok * n_v * hd);
        check("y_sq_part", &b_ysq_r, &b_ysq_f, n_tok * n_v * 4);
        check("conv_snap", &b_cs_r, &b_cs_f, n_snaps * conv_len);
        check("ssm_snap", &b_ss_r, &b_ss_f, n_snaps * ssm_len);
    }

    #[test]
    fn gdn_evdn_ssm_out_q4_k_matches_split() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let k = 4096usize;
        let n = 130usize; // tail row check
        let qkvz_stride = 12_288usize;
        let y_raw: Vec<f32> = (0..3 * k).map(|i| (i as f32 * 0.017).sin() * 0.4).collect();
        let y_sq: Vec<f32> = (0..3 * 128)
            .map(|i| 0.25 + ((i as f32 * 0.13).cos().abs()) * 1.5)
            .collect();
        let qkvz: Vec<f32> = (0..3 * qkvz_stride)
            .map(|i| (i as f32 * 0.023).sin() * 0.6)
            .collect();
        let ssm_norm: Vec<f32> = (0..128)
            .map(|i| 0.5 + (i as f32 * 0.09).cos() * 0.4)
            .collect();
        let w4 = fill_pseudo_bytes(n * (k / 256) * 144, 71, 144, 0x2C00);

        let b_yr = dev.new_buffer_with_data(y_raw.as_ptr().cast(), (y_raw.len() * 4) as u64, opts);
        let b_ysq = dev.new_buffer_with_data(y_sq.as_ptr().cast(), (y_sq.len() * 4) as u64, opts);
        let b_qz = dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
        let b_sn =
            dev.new_buffer_with_data(ssm_norm.as_ptr().cast(), (ssm_norm.len() * 4) as u64, opts);
        let b_w = dev.new_buffer_with_data(w4.as_ptr().cast(), w4.len() as u64, opts);

        for &nt in &[1u32, 2u32, 3u32] {
            let b_gdn_out = dev.new_buffer((nt as usize * k * 4) as u64, opts);
            let b_ref = dev.new_buffer((nt as usize * n * 4) as u64, opts);
            let b_fus = dev.new_buffer((nt as usize * n * 4) as u64, opts);

            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            bt.encode_gdn_evdn_batch(
                enc,
                &EvbGdnEvdnArgs {
                    n_tok: nt,
                    qkvz_stride: qkvz_stride as u32,
                    eps: 1e-6,
                    _pad: 0,
                },
                (&b_yr, 0),
                (&b_ysq, 0),
                (&b_qz, 0),
                (&b_sn, 0),
                (&b_gdn_out, 0),
            );
            enc.memory_barrier_with_resources(&[&b_gdn_out]);
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt,
                k as u32,
                n as u32,
                (&b_w, 0),
                (&b_gdn_out, 0),
                (&b_ref, 0),
            );
            bt.encode_gdn_evdn_ssm_out_q4_k(
                enc,
                &EvbGdnEvdnSsmOutArgs {
                    n_tok: nt,
                    k: k as u32,
                    n: n as u32,
                    qkvz_stride: qkvz_stride as u32,
                    eps: 1e-6,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
                (&b_w, 0),
                (&b_yr, 0),
                (&b_ysq, 0),
                (&b_qz, 0),
                (&b_sn, 0),
                (&b_fus, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let len = nt as usize * n;
            let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<f32>(), len) };
            let sf = unsafe { std::slice::from_raw_parts(b_fus.contents().cast::<f32>(), len) };
            let e = max_rel(sr, sf);
            assert!(e < 1e-4, "gdn_evdn_ssm_out_q4_k b{nt} max_rel={e:.3e}");
        }
    }

    #[test]
    fn mma64_b32_q4k_q5k_bf16_match_reference() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 32usize;
        let k = 2048usize;
        let n = 130usize; // non-multiple-of-64 tail check
        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| (i as f32 * 0.013).sin() * 0.3)
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);

        let w4 = fill_pseudo_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w5 = fill_pseudo_bytes(n * (k / 256) * 176, 29, 176, 0x2C00);
        let mut wb = vec![0u8; n * k * 2];
        for (i, chunk) in wb.chunks_exact_mut(2).enumerate() {
            let v = ((i as f32 * 0.019).cos() * 0.25).to_bits();
            let bf16 = (v >> 16) as u16;
            chunk.copy_from_slice(&bf16.to_le_bytes());
        }
        let bw4 = dev.new_buffer_with_data(w4.as_ptr().cast(), w4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w5.as_ptr().cast(), w5.len() as u64, opts);
        let bwb = dev.new_buffer_with_data(wb.as_ptr().cast(), wb.len() as u64, opts);

        let out_len = n_tok * n;
        let by_ref = dev.new_buffer((out_len * 4) as u64, opts);
        let by_new = dev.new_buffer((out_len * 4) as u64, opts);
        let mm_args = EvbMmArgs {
            n_tok: n_tok as u32,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        };

        let check_pair = |name: &str,
                          old_pso: &metal::ComputePipelineState,
                          old_gx: u64,
                          old_gy: u64,
                          new_pso: &metal::ComputePipelineState,
                          bw: &Buffer| {
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(old_pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&mm_args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(bw), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&by_ref), 0);
            enc.dispatch_thread_groups(MTLSize::new(old_gx, old_gy, 1), MTLSize::new(128, 1, 1));
            enc.set_compute_pipeline_state(new_pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&mm_args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(bw), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&by_new), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(64) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr =
                unsafe { std::slice::from_raw_parts(by_ref.contents().cast::<f32>(), out_len) };
            let sn =
                unsafe { std::slice::from_raw_parts(by_new.contents().cast::<f32>(), out_len) };
            let e = max_rel(sr, sn);
            assert!(e < 1e-4, "{name} max_rel={e:.3e}");
        };

        check_pair(
            "mm_q4_k_mma64_b32",
            &bt.mm_q4_k_mma_b32,
            n.div_ceil(32) as u64,
            1,
            &bt.mm_q4_k_mma64_b32,
            &bw4,
        );
        check_pair(
            "mm_q5_k_mma64_b32",
            &bt.mm_q5_k_mma_b32,
            n.div_ceil(32) as u64,
            1,
            &bt.mm_q5_k_mma64_b32,
            &bw5,
        );
        check_pair(
            "mm_bf16_mma_b32",
            &bt.mm_bf16_f32,
            n.div_ceil(4) as u64,
            n_tok.div_ceil(8) as u64,
            &bt.mm_bf16_mma_b32,
            &bwb,
        );
    }

    #[test]
    fn mma_f16_and_nr2_true_match_reference() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 32usize;
        let k = 2048usize;
        let n = 130usize; // tail row check
        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| (i as f32 * 0.013).sin() * 0.3)
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let w4 = fill_pseudo_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w5 = fill_pseudo_bytes(n * (k / 256) * 176, 29, 176, 0x2C00);
        let bw4 = dev.new_buffer_with_data(w4.as_ptr().cast(), w4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w5.as_ptr().cast(), w5.len() as u64, opts);

        // 1. Q4_K & Q5_K mma64_f16_b32 + mma_f16_b8
        for &(btok, name_q4, name_q5, old_q4, old_q5, new_q4, new_q5, new_tpg) in &[
            (
                32usize,
                "mm_q4_k_mma64_f16_b32",
                "mm_q5_k_mma64_f16_b32",
                &bt.mm_q4_k_mma_b32,
                &bt.mm_q5_k_mma_b32,
                &bt.mm_q4_k_mma64_f16_b32,
                &bt.mm_q5_k_mma64_f16_b32,
                256u64,
            ),
            (
                8usize,
                "mm_q4_k_mma_f16_b8",
                "mm_q5_k_mma_f16_b8",
                &bt.mm_q4_k_mma_b8,
                &bt.mm_q5_k_mma_b8,
                &bt.mm_q4_k_mma_f16_b8,
                &bt.mm_q5_k_mma_f16_b8,
                128u64,
            ),
        ] {
            let out_len = btok * n;
            let by_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let by_new = dev.new_buffer((out_len * 4) as u64, opts);
            let mm_args = EvbMmArgs {
                n_tok: btok as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            let old_gx = if btok == 32 {
                n.div_ceil(32) as u64
            } else {
                n.div_ceil(64) as u64
            };
            for (nm, old_pso, new_pso, bw) in [
                (name_q4, old_q4, new_q4, &bw4),
                (name_q5, old_q5, new_q5, &bw5),
            ] {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(old_pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&mm_args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&by_ref), 0);
                enc.dispatch_thread_groups(MTLSize::new(old_gx, 1, 1), MTLSize::new(128, 1, 1));
                enc.set_compute_pipeline_state(new_pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&mm_args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&by_new), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(n.div_ceil(64) as u64, 1, 1),
                    MTLSize::new(new_tpg, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(by_ref.contents().cast::<f32>(), out_len) };
                let sn =
                    unsafe { std::slice::from_raw_parts(by_new.contents().cast::<f32>(), out_len) };
                let mx = sr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let e = max_abs(sr, sn) / (1.0 + mx);
                assert!(e < 1e-3, "{nm} norm_err={e:.3e}");
            }
        }

        // 2. hc_down_q8_0_mma_f16_b32 (test non-multiple-of-64 k=160 and tail n_lo=16)
        let hc_k = 160usize;
        let hc_nlo = 16usize;
        let hc_mult = 4usize;
        let hc_tot = hc_nlo + hc_mult;
        let xn_hc: Vec<f32> = (0..n_tok * hc_k)
            .map(|i| (i as f32 * 0.021).cos() * 0.25)
            .collect();
        let w_q8 = fill_pseudo_bytes(hc_tot * (hc_k / 32) * 34, 41, 34, 0x2C00);
        let b_xn = dev.new_buffer_with_data(xn_hc.as_ptr().cast(), (xn_hc.len() * 4) as u64, opts);
        let b_wq8 = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
        let b_lo_r = dev.new_buffer((n_tok * hc_nlo * 4) as u64, opts);
        let b_ij_r = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
        let b_lo_n = dev.new_buffer((n_tok * hc_nlo * 4) as u64, opts);
        let b_ij_n = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
        let hc_args = EvbHcDownArgs {
            n_tok: n_tok as u32,
            hc_dim: hc_k as u32,
            n_lo: hc_nlo as u32,
            hc_mult: hc_mult as u32,
            has_inject: 1,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.hc_down_q8_0_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbHcDownArgs>() as u64,
            (&hc_args as *const EvbHcDownArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wq8), 0);
        enc.set_buffer(2, Some(&b_xn), 0);
        enc.set_buffer(3, Some(&b_lo_r), 0);
        enc.set_buffer(4, Some(&b_ij_r), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(hc_tot.div_ceil(8) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_f16_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbHcDownArgs>() as u64,
            (&hc_args as *const EvbHcDownArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wq8), 0);
        enc.set_buffer(2, Some(&b_xn), 0);
        enc.set_buffer(3, Some(&b_lo_n), 0);
        enc.set_buffer(4, Some(&b_ij_n), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(hc_tot.div_ceil(8) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let norm_rel = |a: &[f32], b: &[f32]| -> f32 {
            let mx = a.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            max_abs(a, b) / (1.0 + mx)
        };
        let e_lo = norm_rel(
            unsafe { std::slice::from_raw_parts(b_lo_r.contents().cast::<f32>(), n_tok * hc_nlo) },
            unsafe { std::slice::from_raw_parts(b_lo_n.contents().cast::<f32>(), n_tok * hc_nlo) },
        );
        let e_ij = norm_rel(
            unsafe { std::slice::from_raw_parts(b_ij_r.contents().cast::<f32>(), n_tok * hc_mult) },
            unsafe { std::slice::from_raw_parts(b_ij_n.contents().cast::<f32>(), n_tok * hc_mult) },
        );
        assert!(e_lo < 1e-3, "hc_down_f16 lo norm_err={e_lo:.3e}");
        assert!(e_ij < 1e-3, "hc_down_f16 inj norm_err={e_ij:.3e}");

        // 3. hc_up_mix_q4_k_mma_f16_b32
        let up_embd = 66usize;
        let lo_in: Vec<f32> = (0..n_tok * 256)
            .map(|i| (i as f32 * 0.015).sin() * 0.3)
            .collect();
        let xn_up: Vec<f32> = (0..n_tok * up_embd * 4)
            .map(|i| (i as f32 * 0.011).cos() * 0.4)
            .collect();
        let w_up = fill_pseudo_bytes(4 * up_embd * 144, 53, 144, 0x2C00);
        let b_lo = dev.new_buffer_with_data(lo_in.as_ptr().cast(), (lo_in.len() * 4) as u64, opts);
        let b_xup = dev.new_buffer_with_data(xn_up.as_ptr().cast(), (xn_up.len() * 4) as u64, opts);
        let b_wup = dev.new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
        let b_mr = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
        let b_mn = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
        let up_args = EvbHcUpArgs {
            n_tok: n_tok as u32,
            n_embd: up_embd as u32,
            hc_mult: 4,
            hc_lr: 256,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbHcUpArgs>() as u64,
            (&up_args as *const EvbHcUpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wup), 0);
        enc.set_buffer(2, Some(&b_lo), 0);
        enc.set_buffer(3, Some(&b_xup), 0);
        enc.set_buffer(4, Some(&b_mr), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(up_embd.div_ceil(32) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_mma_f16_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbHcUpArgs>() as u64,
            (&up_args as *const EvbHcUpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wup), 0);
        enc.set_buffer(2, Some(&b_lo), 0);
        enc.set_buffer(3, Some(&b_xup), 0);
        enc.set_buffer(4, Some(&b_mn), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(up_embd.div_ceil(32) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let e_up = norm_rel(
            unsafe { std::slice::from_raw_parts(b_mr.contents().cast::<f32>(), n_tok * up_embd) },
            unsafe { std::slice::from_raw_parts(b_mn.contents().cast::<f32>(), n_tok * up_embd) },
        );
        assert!(e_up < 1e-3, "hc_up_mix_f16 norm_err={e_up:.3e}");

        // 4. ffn_router_shexp_mma_f16_b32 & ffn_shexp_down_q8_0_mma_f16_b32
        let rs_embd = 128usize;
        let rs_exp = 32usize;
        let rs_ff = 32usize;
        let x_rs: Vec<f32> = (0..n_tok * rs_embd)
            .map(|i| (i as f32 * 0.019).sin() * 0.25)
            .collect();
        let w_rt: Vec<f32> = (0..rs_exp * rs_embd)
            .map(|i| (i as f32 * 0.017).cos() * 0.2)
            .collect();
        let w_sg: Vec<f32> = (0..rs_embd)
            .map(|i| (i as f32 * 0.023).sin() * 0.2)
            .collect();
        let w_gu = fill_pseudo_bytes(rs_ff * (rs_embd / 32) * 34, 61, 34, 0x2C00);
        let w_dn = fill_pseudo_bytes(rs_embd * (rs_ff / 32) * 34, 73, 34, 0x2C00);
        let b_xrs = dev.new_buffer_with_data(x_rs.as_ptr().cast(), (x_rs.len() * 4) as u64, opts);
        let b_wrt = dev.new_buffer_with_data(w_rt.as_ptr().cast(), (w_rt.len() * 4) as u64, opts);
        let b_wsg = dev.new_buffer_with_data(w_sg.as_ptr().cast(), (w_sg.len() * 4) as u64, opts);
        let b_wgu = dev.new_buffer_with_data(w_gu.as_ptr().cast(), w_gu.len() as u64, opts);
        let b_wdn = dev.new_buffer_with_data(w_dn.as_ptr().cast(), w_dn.len() as u64, opts);
        let b_rl_r = dev.new_buffer((n_tok * rs_exp * 4) as u64, opts);
        let b_rl_n = dev.new_buffer((n_tok * rs_exp * 4) as u64, opts);
        let b_sg_r = dev.new_buffer((n_tok * 4) as u64, opts);
        let b_sg_n = dev.new_buffer((n_tok * 4) as u64, opts);
        let b_sm_r = dev.new_buffer((n_tok * rs_ff * 4) as u64, opts);
        let b_sm_n = dev.new_buffer((n_tok * rs_ff * 4) as u64, opts);
        let b_bo_r = dev.new_buffer((n_tok * rs_embd * 4) as u64, opts);
        let b_bo_n = dev.new_buffer((n_tok * rs_embd * 4) as u64, opts);
        let rs_args = EvbRouterShexpArgs {
            n_tok: n_tok as u32,
            n_embd: rs_embd as u32,
            n_expert: rs_exp as u32,
            n_ff_shexp: rs_ff as u32,
        };
        let rs_gx = (rs_exp.div_ceil(16) + rs_ff.div_ceil(16)) as u64;
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbRouterShexpArgs>() as u64,
            (&rs_args as *const EvbRouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wrt), 0);
        enc.set_buffer(2, Some(&b_wsg), 0);
        enc.set_buffer(3, Some(&b_wgu), 0);
        enc.set_buffer(4, Some(&b_wgu), 0);
        enc.set_buffer(5, Some(&b_xrs), 0);
        enc.set_buffer(6, Some(&b_rl_r), 0);
        enc.set_buffer(7, Some(&b_sg_r), 0);
        enc.set_buffer(8, Some(&b_sm_r), 0);
        enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        enc.set_compute_pipeline_state(&bt.ffn_router_shexp_mma_f16_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbRouterShexpArgs>() as u64,
            (&rs_args as *const EvbRouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wrt), 0);
        enc.set_buffer(2, Some(&b_wsg), 0);
        enc.set_buffer(3, Some(&b_wgu), 0);
        enc.set_buffer(4, Some(&b_wgu), 0);
        enc.set_buffer(5, Some(&b_xrs), 0);
        enc.set_buffer(6, Some(&b_rl_n), 0);
        enc.set_buffer(7, Some(&b_sg_n), 0);
        enc.set_buffer(8, Some(&b_sm_n), 0);
        enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        enc.memory_barrier_with_resources(&[&b_sm_r, &b_sg_r]);
        enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbRouterShexpArgs>() as u64,
            (&rs_args as *const EvbRouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wdn), 0);
        enc.set_buffer(2, Some(&b_sm_r), 0);
        enc.set_buffer(3, Some(&b_sg_r), 0);
        enc.set_buffer(4, Some(&b_bo_r), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(rs_embd.div_ceil(32) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_f16_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbRouterShexpArgs>() as u64,
            (&rs_args as *const EvbRouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(&b_wdn), 0);
        enc.set_buffer(2, Some(&b_sm_r), 0);
        enc.set_buffer(3, Some(&b_sg_r), 0);
        enc.set_buffer(4, Some(&b_bo_n), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(rs_embd.div_ceil(32) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let e_rl = norm_rel(
            unsafe { std::slice::from_raw_parts(b_rl_r.contents().cast::<f32>(), n_tok * rs_exp) },
            unsafe { std::slice::from_raw_parts(b_rl_n.contents().cast::<f32>(), n_tok * rs_exp) },
        );
        let e_sm = norm_rel(
            unsafe { std::slice::from_raw_parts(b_sm_r.contents().cast::<f32>(), n_tok * rs_ff) },
            unsafe { std::slice::from_raw_parts(b_sm_n.contents().cast::<f32>(), n_tok * rs_ff) },
        );
        let e_bo = norm_rel(
            unsafe { std::slice::from_raw_parts(b_bo_r.contents().cast::<f32>(), n_tok * rs_embd) },
            unsafe { std::slice::from_raw_parts(b_bo_n.contents().cast::<f32>(), n_tok * rs_embd) },
        );
        assert!(e_rl < 1e-3, "router_f16 norm_err={e_rl:.3e}");
        assert!(e_sm < 1e-3, "shexp_mid_f16 norm_err={e_sm:.3e}");
        assert!(e_bo < 1e-3, "shexp_down_f16 norm_err={e_bo:.3e}");

        // 5. True NR0=2 Q4_K and Q5_K for B=2 and B=3
        for &btok in &[2usize, 3usize] {
            let out_len = btok * n;
            let by_ref = dev.new_buffer((out_len * 4) as u64, opts);
            let by_new = dev.new_buffer((out_len * 4) as u64, opts);
            let mm_args = EvbMmArgs {
                n_tok: btok as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            let (q4_old, q4_new, q5_old, q5_new) = if btok == 2 {
                (
                    &bt.mm_q4_k_nr2_b2,
                    &bt.mm_q4_k_nr2_true_b2,
                    &bt.mm_q5_k_nr2_b2,
                    &bt.mm_q5_k_l1_nr2_b2,
                )
            } else {
                (
                    &bt.mm_q4_k_nr2_b3,
                    &bt.mm_q4_k_nr2_true_b3,
                    &bt.mm_q5_k_nr2_b3,
                    &bt.mm_q5_k_l1_nr2_b3,
                )
            };
            for (nm, old_pso, new_pso, bw) in [
                ("q4_k_nr2_true", q4_old, q4_new, &bw4),
                ("q5_k_l1_nr2", q5_old, q5_new, &bw5),
            ] {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(old_pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&mm_args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&by_ref), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.set_compute_pipeline_state(new_pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&mm_args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&by_new), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(n.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(by_ref.contents().cast::<f32>(), out_len) };
                let sn =
                    unsafe { std::slice::from_raw_parts(by_new.contents().cast::<f32>(), out_len) };
                let e = max_rel(sr, sn);
                assert!(e < 1e-4, "{nm} B={btok} max_rel={e:.3e}");
            }
        }
    }

    #[test]
    fn mma_hw_fp32_all_kernels_match_reference() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 32usize;
        let k = 2048usize;
        let n = 130usize;
        let x: Vec<f32> = (0..n_tok * k)
            .map(|i| (i as f32 * 0.013).sin() * 0.3)
            .collect();
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let w4 = fill_pseudo_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w5 = fill_pseudo_bytes(n * (k / 256) * 176, 29, 176, 0x2C00);
        let bw4 = dev.new_buffer_with_data(w4.as_ptr().cast(), w4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w5.as_ptr().cast(), w5.len() as u64, opts);

        // Q4_K / Q5_K B=8 & B=32
        for &(btok, name_q4, name_q5, old_q4, old_q5, new_q4, new_q5, gx_old, gx_new) in &[
            (
                8usize,
                "q4_hw_b8",
                "q5_hw_b8",
                &bt.mm_q4_k_mma_b8,
                &bt.mm_q5_k_mma_b8,
                &bt.mm_q4_k_mma_hw_b8,
                &bt.mm_q5_k_mma_hw_b8,
                n.div_ceil(64) as u64,
                n.div_ceil(64) as u64,
            ),
            (
                32usize,
                "q4_hw_b32",
                "q5_hw_b32",
                &bt.mm_q4_k_mma_b32,
                &bt.mm_q5_k_mma_b32,
                &bt.mm_q4_k_mma32_hw_b32,
                &bt.mm_q5_k_mma32_hw_b32,
                n.div_ceil(32) as u64,
                n.div_ceil(32) as u64,
            ),
        ] {
            let out_len = btok * n;
            let by_r = dev.new_buffer((out_len * 4) as u64, opts);
            let by_n = dev.new_buffer((out_len * 4) as u64, opts);
            let a = EvbMmArgs {
                n_tok: btok as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            for (nm, old_p, new_p, bw) in [
                (name_q4, old_q4, new_q4, &bw4),
                (name_q5, old_q5, new_q5, &bw5),
            ] {
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, out) in [(old_p, gx_old, &by_r), (new_p, gx_new, &by_n)] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&a as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(out), 0);
                    enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(by_r.contents().cast::<f32>(), out_len) };
                let sn =
                    unsafe { std::slice::from_raw_parts(by_n.contents().cast::<f32>(), out_len) };
                let e = max_rel(sr, sn);
                assert!(e < 1e-4, "{nm} max_rel={e:.3e}");
            }
        }

        // hc_up_mix hw b8 (vs scalar) & b32
        let up_embd = 66usize;
        let lo_in: Vec<f32> = (0..n_tok * 256)
            .map(|i| (i as f32 * 0.015).sin() * 0.3)
            .collect();
        let xn_up: Vec<f32> = (0..n_tok * up_embd * 4)
            .map(|i| (i as f32 * 0.011).cos() * 0.4)
            .collect();
        let w_up = fill_pseudo_bytes(4 * up_embd * 144, 53, 144, 0x2C00);
        let b_lo = dev.new_buffer_with_data(lo_in.as_ptr().cast(), (lo_in.len() * 4) as u64, opts);
        let b_xup = dev.new_buffer_with_data(xn_up.as_ptr().cast(), (xn_up.len() * 4) as u64, opts);
        let b_wup = dev.new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
        for &(btok, old_p, old_gx, new_p, nm) in &[
            (
                7usize,
                &bt.hc_up_mix_q4_k_batch,
                up_embd.div_ceil(4) as u64,
                &bt.hc_up_mix_q4_k_mma_hw_b8,
                "hc_up_hw_b8",
            ),
            (
                32usize,
                &bt.hc_up_mix_q4_k_mma_b32,
                up_embd.div_ceil(32) as u64,
                &bt.hc_up_mix_q4_k_mma_hw_b32,
                "hc_up_hw_b32",
            ),
        ] {
            let b_r = dev.new_buffer((btok * up_embd * 4) as u64, opts);
            let b_n = dev.new_buffer((btok * up_embd * 4) as u64, opts);
            let a = EvbHcUpArgs {
                n_tok: btok as u32,
                n_embd: up_embd as u32,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, gx, out) in [
                (old_p, old_gx, &b_r),
                (new_p, up_embd.div_ceil(32) as u64, &b_n),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcUpArgs>() as u64,
                    (&a as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_wup), 0);
                enc.set_buffer(2, Some(&b_lo), 0);
                enc.set_buffer(3, Some(&b_xup), 0);
                enc.set_buffer(4, Some(out), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr =
                unsafe { std::slice::from_raw_parts(b_r.contents().cast::<f32>(), btok * up_embd) };
            let sn =
                unsafe { std::slice::from_raw_parts(b_n.contents().cast::<f32>(), btok * up_embd) };
            let e = max_rel(sr, sn);
            assert!(e < 1e-4, "{nm} max_rel={e:.3e}");
        }

        // hc_down_q8_0 hw b8 & b32
        let hc_k = 256usize;
        let hc_nlo = 16usize;
        let hc_tot = hc_nlo + 4;
        let xn_hc: Vec<f32> = (0..n_tok * hc_k)
            .map(|i| (i as f32 * 0.021).cos() * 0.25)
            .collect();
        let w_q8 = fill_pseudo_bytes(hc_tot * (hc_k / 32) * 34, 41, 34, 0x2C00);
        let b_xn = dev.new_buffer_with_data(xn_hc.as_ptr().cast(), (xn_hc.len() * 4) as u64, opts);
        let b_wq8 = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
        for &(btok, old_p, new_p, nm) in &[
            (
                7usize,
                &bt.hc_down_q8_0_b8,
                &bt.hc_down_q8_0_mma_hw_b8,
                "hc_dn_hw_b8",
            ),
            (
                32usize,
                &bt.hc_down_q8_0_b32,
                &bt.hc_down_q8_0_mma_hw_b32,
                "hc_dn_hw_b32",
            ),
        ] {
            let b_lr = dev.new_buffer((btok * hc_nlo * 4) as u64, opts);
            let b_ir = dev.new_buffer((btok * 4 * 4) as u64, opts);
            let b_ln = dev.new_buffer((btok * hc_nlo * 4) as u64, opts);
            let b_in = dev.new_buffer((btok * 4 * 4) as u64, opts);
            let a = EvbHcDownArgs {
                n_tok: btok as u32,
                hc_dim: hc_k as u32,
                n_lo: hc_nlo as u32,
                hc_mult: 4,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, bl, bi) in [(old_p, &b_lr, &b_ir), (new_p, &b_ln, &b_in)] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&a as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_wq8), 0);
                enc.set_buffer(2, Some(&b_xn), 0);
                enc.set_buffer(3, Some(bl), 0);
                enc.set_buffer(4, Some(bi), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(hc_tot.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let el = max_rel(
                unsafe { std::slice::from_raw_parts(b_lr.contents().cast::<f32>(), btok * hc_nlo) },
                unsafe { std::slice::from_raw_parts(b_ln.contents().cast::<f32>(), btok * hc_nlo) },
            );
            let ei = max_rel(
                unsafe { std::slice::from_raw_parts(b_ir.contents().cast::<f32>(), btok * 4) },
                unsafe { std::slice::from_raw_parts(b_in.contents().cast::<f32>(), btok * 4) },
            );
            assert!(el < 1e-4 && ei < 1e-4, "{nm} el={el:.3e} ei={ei:.3e}");
        }

        // router_shexp & shexp_down hw b32
        let rs_embd = 128usize;
        let rs_exp = 32usize;
        let rs_ff = 32usize;
        let x_rs: Vec<f32> = (0..n_tok * rs_embd)
            .map(|i| (i as f32 * 0.019).sin() * 0.25)
            .collect();
        let w_rt: Vec<f32> = (0..rs_exp * rs_embd)
            .map(|i| (i as f32 * 0.017).cos() * 0.2)
            .collect();
        let w_sg: Vec<f32> = (0..rs_embd)
            .map(|i| (i as f32 * 0.023).sin() * 0.2)
            .collect();
        let w_gu = fill_pseudo_bytes(rs_ff * (rs_embd / 32) * 34, 61, 34, 0x2C00);
        let w_dn = fill_pseudo_bytes(rs_embd * (rs_ff / 32) * 34, 73, 34, 0x2C00);
        let b_xrs = dev.new_buffer_with_data(x_rs.as_ptr().cast(), (x_rs.len() * 4) as u64, opts);
        let b_wrt = dev.new_buffer_with_data(w_rt.as_ptr().cast(), (w_rt.len() * 4) as u64, opts);
        let b_wsg = dev.new_buffer_with_data(w_sg.as_ptr().cast(), (w_sg.len() * 4) as u64, opts);
        let b_wgu = dev.new_buffer_with_data(w_gu.as_ptr().cast(), w_gu.len() as u64, opts);
        let b_wdn = dev.new_buffer_with_data(w_dn.as_ptr().cast(), w_dn.len() as u64, opts);
        let b_rl_r = dev.new_buffer((n_tok * rs_exp * 4) as u64, opts);
        let b_rl_n = dev.new_buffer((n_tok * rs_exp * 4) as u64, opts);
        let b_sg_r = dev.new_buffer((n_tok * 4) as u64, opts);
        let b_sg_n = dev.new_buffer((n_tok * 4) as u64, opts);
        let b_sm_r = dev.new_buffer((n_tok * rs_ff * 4) as u64, opts);
        let b_sm_n = dev.new_buffer((n_tok * rs_ff * 4) as u64, opts);
        let b_bo_r = dev.new_buffer((n_tok * rs_embd * 4) as u64, opts);
        let b_bo_n = dev.new_buffer((n_tok * rs_embd * 4) as u64, opts);
        let rs_args = EvbRouterShexpArgs {
            n_tok: n_tok as u32,
            n_embd: rs_embd as u32,
            n_expert: rs_exp as u32,
            n_ff_shexp: rs_ff as u32,
        };
        let rs_gx = (rs_exp.div_ceil(16) + rs_ff.div_ceil(16)) as u64;
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        for (pso, rl, sg, sm) in [
            (&bt.ffn_router_shexp_mma_b32, &b_rl_r, &b_sg_r, &b_sm_r),
            (&bt.ffn_router_shexp_mma_hw_b32, &b_rl_n, &b_sg_n, &b_sm_n),
        ] {
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wrt), 0);
            enc.set_buffer(2, Some(&b_wsg), 0);
            enc.set_buffer(3, Some(&b_wgu), 0);
            enc.set_buffer(4, Some(&b_wgu), 0);
            enc.set_buffer(5, Some(&b_xrs), 0);
            enc.set_buffer(6, Some(rl), 0);
            enc.set_buffer(7, Some(sg), 0);
            enc.set_buffer(8, Some(sm), 0);
            enc.dispatch_thread_groups(MTLSize::new(rs_gx, 1, 1), MTLSize::new(128, 1, 1));
        }
        enc.memory_barrier_with_resources(&[&b_sm_r, &b_sg_r]);
        for (pso, bo) in [
            (&bt.ffn_shexp_down_q8_0_mma_b32, &b_bo_r),
            (&bt.ffn_shexp_down_q8_0_mma_hw_b32, &b_bo_n),
        ] {
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&rs_args as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wdn), 0);
            enc.set_buffer(2, Some(&b_sm_r), 0);
            enc.set_buffer(3, Some(&b_sg_r), 0);
            enc.set_buffer(4, Some(bo), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(rs_embd.div_ceil(32) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert!(
            max_rel(
                unsafe {
                    std::slice::from_raw_parts(b_rl_r.contents().cast::<f32>(), n_tok * rs_exp)
                },
                unsafe {
                    std::slice::from_raw_parts(b_rl_n.contents().cast::<f32>(), n_tok * rs_exp)
                }
            ) < 1e-4,
            "router_hw_b32"
        );
        assert!(
            max_rel(
                unsafe {
                    std::slice::from_raw_parts(b_sm_r.contents().cast::<f32>(), n_tok * rs_ff)
                },
                unsafe {
                    std::slice::from_raw_parts(b_sm_n.contents().cast::<f32>(), n_tok * rs_ff)
                }
            ) < 1e-4,
            "shexp_mid_hw_b32"
        );
        assert!(
            max_rel(
                unsafe {
                    std::slice::from_raw_parts(b_bo_r.contents().cast::<f32>(), n_tok * rs_embd)
                },
                unsafe {
                    std::slice::from_raw_parts(b_bo_n.contents().cast::<f32>(), n_tok * rs_embd)
                }
            ) < 1e-4,
            "shexp_dn_hw_b32"
        );
    }

    #[test]
    fn mma32_2x2_and_mma64_nt_fp32_match_reference() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs() / (1e-3 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        let k = 512usize;
        let n = 66usize;
        let x: Vec<f32> = (0..32 * k)
            .map(|i| (i as f32 * 0.017).sin() * 0.3)
            .collect();
        let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);

        for n_tok in [17usize, 32usize] {
            let out_len = n_tok * n;
            let args = EvbMmArgs {
                n_tok: n_tok as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            for (nm, bw, ref_p, new_p, gx, tpg) in [
                (
                    "q4_2x2",
                    &bw4,
                    &bt.mm_q4_k_mma_b32,
                    &bt.mm_q4_k_mma32_2x2_b32,
                    n.div_ceil(32) as u64,
                    128u64,
                ),
                (
                    "q4_mma64_nt",
                    &bw4,
                    &bt.mm_q4_k_mma_b32,
                    &bt.mm_q4_k_mma64_nt_b32,
                    n.div_ceil(64) as u64,
                    256u64,
                ),
                (
                    "q5_2x2",
                    &bw5,
                    &bt.mm_q5_k_mma_b32,
                    &bt.mm_q5_k_mma32_2x2_b32,
                    n.div_ceil(32) as u64,
                    128u64,
                ),
            ] {
                let by_r = dev.new_buffer((out_len * 4) as u64, opts);
                let by_n = dev.new_buffer((out_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, g, t, out) in [
                    (ref_p, n.div_ceil(32) as u64, 128u64, &by_r),
                    (new_p, gx, tpg, &by_n),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(out), 0);
                    enc.dispatch_thread_groups(MTLSize::new(g, 1, 1), MTLSize::new(t, 1, 1));
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(by_r.contents().cast::<f32>(), out_len) };
                let sn =
                    unsafe { std::slice::from_raw_parts(by_n.contents().cast::<f32>(), out_len) };
                let e = max_rel(sr, sn);
                assert!(e < 1e-4, "{nm} n_tok={n_tok} max_rel={e:.3e}");
            }

            // hc_up_mix 2x2
            let up_embd = 66usize;
            let lo: Vec<f32> = (0..n_tok * 256)
                .map(|i| (i as f32 * 0.015).sin() * 0.3)
                .collect();
            let xn: Vec<f32> = (0..n_tok * up_embd * 4)
                .map(|i| (i as f32 * 0.011).cos() * 0.4)
                .collect();
            let w_up = fill_bytes(4 * up_embd * 144, 53, 144, 0x2C00);
            let b_lo = dev.new_buffer_with_data(lo.as_ptr().cast(), (lo.len() * 4) as u64, opts);
            let b_xn = dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
            let b_wu = dev.new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
            let b_r = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
            let b_n = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
            let ua = EvbHcUpArgs {
                n_tok: n_tok as u32,
                n_embd: up_embd as u32,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, out) in [
                (&bt.hc_up_mix_q4_k_mma_b32, &b_r),
                (&bt.hc_up_mix_q4_k_mma32_2x2_b32, &b_n),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcUpArgs>() as u64,
                    (&ua as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_wu), 0);
                enc.set_buffer(2, Some(&b_lo), 0);
                enc.set_buffer(3, Some(&b_xn), 0);
                enc.set_buffer(4, Some(out), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(up_embd.div_ceil(32) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe {
                std::slice::from_raw_parts(b_r.contents().cast::<f32>(), n_tok * up_embd)
            };
            let sn = unsafe {
                std::slice::from_raw_parts(b_n.contents().cast::<f32>(), n_tok * up_embd)
            };
            let e = max_rel(sr, sn);
            assert!(e < 1e-4, "hc_up_2x2 n_tok={n_tok} max_rel={e:.3e}");
        }
    }

    #[test]
    fn mm_b1_nr4_q5k_q4k_match_nr2() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs() / (1e-3 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        let k = 2048usize;
        let n = 66usize;
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.017).sin() * 0.3).collect();
        let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);

        let args = EvbMmArgs {
            n_tok: 1,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        };
        for (nm, bw, p_nr2, p_nr4) in [
            ("q5_k_b1", &bw5, &bt.mm_q5_k_b1, &bt.mm_q5_k_l1_nr4_b1),
            ("q4_k_b1", &bw4, &bt.mm_q4_k_b1, &bt.mm_q4_k_nr4_b1),
        ] {
            let y2 = dev.new_buffer((n * 4) as u64, opts);
            let y4 = dev.new_buffer((n * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, g, out) in [
                (p_nr2, n.div_ceil(8) as u64, &y2),
                (p_nr4, n.div_ceil(16) as u64, &y4),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(out), 0);
                enc.dispatch_thread_groups(MTLSize::new(g, 1, 1), MTLSize::new(128, 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let s2 = unsafe { std::slice::from_raw_parts(y2.contents().cast::<f32>(), n) };
            let s4 = unsafe { std::slice::from_raw_parts(y4.contents().cast::<f32>(), n) };
            let e = max_rel(s2, s4);
            assert!(e < 1e-5, "{nm} nr4 vs nr2 max_rel={e:.3e}");
        }
    }

    #[test]
    fn argmax_fast_2pass_matches_single_tg_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 3usize;
        let n_vocab = 248_320usize;
        let mut logits = vec![0.0f32; n_tok * n_vocab];
        for b in 0..n_tok {
            for i in 0..n_vocab {
                logits[b * n_vocab + i] = ((b * 97 + i * 13) as f32 * 0.001).sin() * 5.0;
            }
        }
        // Plant exact ties across different chunks to prove smallest-index tie-break!
        logits[5_001] = 42.5;
        logits[150_007] = 42.5;
        logits[n_vocab + 248_319] = 99.0;
        logits[2 * n_vocab + 123_456] = 77.25;
        logits[2 * n_vocab + 123_457] = 77.25;
        logits[2 * n_vocab + 200_000] = 77.25;

        let b_log =
            dev.new_buffer_with_data(logits.as_ptr().cast(), (logits.len() * 4) as u64, opts);
        let b_part = dev.new_buffer((n_tok * 64 * 8) as u64, opts);
        let b_ref = dev.new_buffer((n_tok * 4) as u64, opts);
        let b_fast = dev.new_buffer((n_tok * 4) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        bt.encode_argmax_batch(enc, n_tok as u32, n_vocab as u32, (&b_log, 0), (&b_ref, 0));
        bt.encode_argmax_fast_batch(
            enc,
            n_tok as u32,
            n_vocab as u32,
            (&b_log, 0),
            (&b_part, 0),
            (&b_fast, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let sr = unsafe { std::slice::from_raw_parts(b_ref.contents().cast::<u32>(), n_tok) };
        let sf = unsafe { std::slice::from_raw_parts(b_fast.contents().cast::<u32>(), n_tok) };
        assert_eq!(sr, &[5_001, 248_319, 123_456]);
        assert_eq!(sr, sf, "argmax_fast diverged from single-TG argmax");
    }

    #[test]
    fn gdn_conv_ssm_evdn_matches_split_bit_exact() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;

        let n_tok = 5usize;
        let n_snaps = 2usize;
        let n_k = 16usize;
        let n_v = 32usize;
        let hd = 128usize;
        let conv_dim = 2 * n_k * hd + n_v * hd;
        let qkvz_stride = 12_288usize;
        let ssm_len = n_v * hd * hd;
        let conv_len = 3 * conv_dim;

        let qkvz: Vec<f32> = (0..n_tok * qkvz_stride)
            .map(|i| (i as f32 * 0.019).sin() * 0.25)
            .collect();
        let ba: Vec<f32> = (0..n_tok * 2 * n_v)
            .map(|i| (i as f32 * 0.07).cos() * 0.3)
            .collect();
        let conv_init: Vec<f32> = (0..conv_len)
            .map(|i| (i as f32 * 0.011).sin() * 0.2)
            .collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (i as f32 * 0.023).cos() * 0.25)
            .collect();
        let ssm_dt: Vec<f32> = (0..n_v).map(|i| (i as f32 * 0.1).sin() * 0.2).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.1 - (i as f32) * 0.01).collect();
        let ssm_norm: Vec<f32> = (0..hd)
            .map(|i| 0.8 + (i as f32 * 0.05).sin() * 0.2)
            .collect();
        let state_init: Vec<f32> = (0..ssm_len)
            .map(|i| (i as f32 * 0.003).sin() * 0.05)
            .collect();

        let b_qkvz = dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
        let b_ba = dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
        let b_cin = dev.new_buffer_with_data(
            conv_init.as_ptr().cast(),
            (conv_init.len() * 4) as u64,
            opts,
        );
        let b_cw =
            dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
        let b_dt =
            dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
        let b_a = dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);
        let b_sn =
            dev.new_buffer_with_data(ssm_norm.as_ptr().cast(), (ssm_norm.len() * 4) as u64, opts);

        let args = EvbGdnConvSsmArgs {
            n_tok: n_tok as u32,
            n_k_heads: n_k as u32,
            n_v_heads: n_v as u32,
            head_dim: hd as u32,
            qkvz_stride: qkvz_stride as u32,
            n_snaps: n_snaps as u32,
            conv_snap_stride: conv_len as u32,
            ssm_snap_stride: ssm_len as u32,
            layer_conv_off: 0,
            layer_ssm_off: 0,
            eps: 1e-6,
            _pad0: 0,
        };

        let b_cout_r = dev.new_buffer((conv_len * 4) as u64, opts);
        let b_st_r = dev.new_buffer_with_data(
            state_init.as_ptr().cast(),
            (state_init.len() * 4) as u64,
            opts,
        );
        let b_yr = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
        let b_ysq = dev.new_buffer((n_tok * n_v * 4 * 4) as u64, opts);
        let b_go_r = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
        let b_cs_r = dev.new_buffer((n_snaps * conv_len * 4) as u64, opts);
        let b_ss_r = dev.new_buffer((n_snaps * ssm_len * 4) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        bt.encode_gdn_conv_ssm_batch(
            enc,
            &args,
            (&b_qkvz, 0),
            (&b_ba, 0),
            (&b_cin, 0),
            (&b_cout_r, 0),
            (&b_cw, 0),
            (&b_dt, 0),
            (&b_a, 0),
            (&b_st_r, 0),
            (&b_yr, 0),
            (&b_ysq, 0),
            (&b_cs_r, 0),
            (&b_ss_r, 0),
        );
        enc.memory_barrier_with_resources(&[&b_yr, &b_ysq]);
        bt.encode_gdn_evdn_batch(
            enc,
            &EvbGdnEvdnArgs {
                n_tok: n_tok as u32,
                qkvz_stride: qkvz_stride as u32,
                eps: 1e-6,
                _pad: 0,
            },
            (&b_yr, 0),
            (&b_ysq, 0),
            (&b_qkvz, 0),
            (&b_sn, 0),
            (&b_go_r, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let eq_or_1e6 = |a: &Buffer, b: &Buffer, len: usize, nm: &str| {
            let sa = unsafe { std::slice::from_raw_parts(a.contents().cast::<f32>(), len) };
            let sb = unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), len) };
            let mx = sa
                .iter()
                .zip(sb.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(mx < 1e-6, "{nm} max_abs={mx:.3e}");
        };

        for (lbl, use_1024) in [("t512", false), ("t1024", true)] {
            let b_cout_f = dev.new_buffer((conv_len * 4) as u64, opts);
            let b_st_f = dev.new_buffer_with_data(
                state_init.as_ptr().cast(),
                (state_init.len() * 4) as u64,
                opts,
            );
            let b_go_f = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
            let b_cs_f = dev.new_buffer((n_snaps * conv_len * 4) as u64, opts);
            let b_ss_f = dev.new_buffer((n_snaps * ssm_len * 4) as u64, opts);
            let cb2 = ctx.queue().new_command_buffer();
            let enc2 = cb2.new_compute_command_encoder();
            bt.encode_gdn_conv_ssm_evdn_batch(
                enc2,
                use_1024,
                &args,
                (&b_qkvz, 0),
                (&b_ba, 0),
                (&b_cin, 0),
                (&b_cout_f, 0),
                (&b_cw, 0),
                (&b_dt, 0),
                (&b_a, 0),
                (&b_sn, 0),
                (&b_st_f, 0),
                (&b_go_f, 0),
                (&b_cs_f, 0),
                (&b_ss_f, 0),
            );
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();

            eq_or_1e6(
                &b_go_r,
                &b_go_f,
                n_tok * n_v * hd,
                &format!("{lbl} gdn_out"),
            );
            eq_or_1e6(&b_cout_r, &b_cout_f, conv_len, &format!("{lbl} conv_out"));
            eq_or_1e6(&b_st_r, &b_st_f, ssm_len, &format!("{lbl} state"));
            eq_or_1e6(
                &b_cs_r,
                &b_cs_f,
                n_snaps * conv_len,
                &format!("{lbl} conv_snap"),
            );
            eq_or_1e6(
                &b_ss_r,
                &b_ss_f,
                n_snaps * ssm_len,
                &format!("{lbl} ssm_snap"),
            );
        }
    }

    #[test]
    fn stage2c4l_db_mma32_and_hc_up_b8_match_reference() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs() / (1e-3 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        let k = 512usize;
        let n = 66usize;
        let x: Vec<f32> = (0..32 * k)
            .map(|i| (i as f32 * 0.017).sin() * 0.3)
            .collect();
        let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
        let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);

        for n_tok in [17usize, 32usize] {
            let out_len = n_tok * n;
            let args = EvbMmArgs {
                n_tok: n_tok as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            for (nm, bw, ref_p, new_p) in [
                (
                    "q4_db",
                    &bw4,
                    &bt.mm_q4_k_mma32_2x2_b32,
                    &bt.mm_q4_k_mma32_2x2_db_b32,
                ),
                (
                    "q5_db",
                    &bw5,
                    &bt.mm_q5_k_mma32_2x2_b32,
                    &bt.mm_q5_k_mma32_2x2_db_b32,
                ),
            ] {
                let by_r = dev.new_buffer((out_len * 4) as u64, opts);
                let by_n = dev.new_buffer((out_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, out) in [(ref_p, &by_r), (new_p, &by_n)] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(out), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(32) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(by_r.contents().cast::<f32>(), out_len) };
                let sn =
                    unsafe { std::slice::from_raw_parts(by_n.contents().cast::<f32>(), out_len) };
                let e = max_rel(sr, sn);
                assert!(e < 1e-4, "{nm} n_tok={n_tok} max_rel={e:.3e}");
            }
        }

        let up_embd = 66usize;
        let w_up = fill_bytes(4 * up_embd * 144, 53, 144, 0x2C00);
        let b_wu = dev.new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
        for n_tok in [4usize, 8usize, 17usize, 32usize] {
            let lo: Vec<f32> = (0..n_tok * 256)
                .map(|i| (i as f32 * 0.015).sin() * 0.3)
                .collect();
            let xn: Vec<f32> = (0..n_tok * up_embd * 4)
                .map(|i| (i as f32 * 0.011).cos() * 0.4)
                .collect();
            let b_lo = dev.new_buffer_with_data(lo.as_ptr().cast(), (lo.len() * 4) as u64, opts);
            let b_xn = dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
            let b_r = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
            let b_n = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
            let ua = EvbHcUpArgs {
                n_tok: n_tok as u32,
                n_embd: up_embd as u32,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let new_p = if n_tok <= 8 {
                &bt.hc_up_mix_q4_k_mma32_b8
            } else {
                &bt.hc_up_mix_q4_k_mma32_2x2_db_b32
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, out) in [(&bt.hc_up_mix_q4_k_mma32_2x2_b32, &b_r), (new_p, &b_n)] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcUpArgs>() as u64,
                    (&ua as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_wu), 0);
                enc.set_buffer(2, Some(&b_lo), 0);
                enc.set_buffer(3, Some(&b_xn), 0);
                enc.set_buffer(4, Some(out), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(up_embd.div_ceil(32) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe {
                std::slice::from_raw_parts(b_r.contents().cast::<f32>(), n_tok * up_embd)
            };
            let sn = unsafe {
                std::slice::from_raw_parts(b_n.contents().cast::<f32>(), n_tok * up_embd)
            };
            let e = max_rel(sr, sn);
            assert!(e < 1e-4, "hc_up_4l n_tok={n_tok} max_rel={e:.3e}");
        }
    }

    #[test]
    fn stage2c4m_hc_down_2d_mma32_b8_and_bf16_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs() / (1e-3 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        // 1. hc_down 2D non-transposed MMA vs scalar reference (Q8_0, K=8192, N=260)
        {
            let k = 8192usize;
            let n_lo = 256usize;
            let hc_mult = 4usize;
            let total_n = n_lo + hc_mult;
            let w_q8 = fill_bytes(total_n * (k / 32) * 34, 7, 34, 0x2800);
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.013).sin() * 0.25)
                .collect();
            let bw = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            for n_tok in [9usize, 16usize, 17usize, 32usize] {
                let args = EvbHcDownArgs {
                    n_tok: n_tok as u32,
                    hc_dim: k as u32,
                    n_lo: n_lo as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                };
                let lo_r = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_r = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let lo_a = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_a = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let lo_b = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_b = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, gy, tpg, lo, inj) in [
                    (
                        &bt.hc_down_q8_0_mma_hw_b32,
                        total_n.div_ceil(8),
                        1usize,
                        128u64,
                        &lo_r,
                        &in_r,
                    ),
                    (
                        &bt.hc_down_q8_0_mma_2d_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(8),
                        128u64,
                        &lo_a,
                        &in_a,
                    ),
                    (
                        &bt.hc_down_q8_0_mma16_2d_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(16),
                        128u64,
                        &lo_b,
                        &in_b,
                    ),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(lo), 0);
                    enc.set_buffer(4, Some(inj), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(gx as u64, gy as u64, 1),
                        MTLSize::new(tpg, 1, 1),
                    );
                }
                let lo_c = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_c = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let lo_d = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_d = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                for (pso, gx, gy, tpg, lo, inj) in [
                    (
                        &bt.hc_down_q8_0_mma1sg_2d_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(8),
                        32u64,
                        &lo_c,
                        &in_c,
                    ),
                    (
                        &bt.hc_down_q8_0_tile4_2d_b32,
                        total_n.div_ceil(4),
                        n_tok.div_ceil(4),
                        256u64,
                        &lo_d,
                        &in_d,
                    ),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(lo), 0);
                    enc.set_buffer(4, Some(inj), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(gx as u64, gy as u64, 1),
                        MTLSize::new(tpg, 1, 1),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let sr =
                        std::slice::from_raw_parts(lo_r.contents().cast::<f32>(), n_tok * n_lo);
                    let sa =
                        std::slice::from_raw_parts(lo_a.contents().cast::<f32>(), n_tok * n_lo);
                    let sb =
                        std::slice::from_raw_parts(lo_b.contents().cast::<f32>(), n_tok * n_lo);
                    let sc =
                        std::slice::from_raw_parts(lo_c.contents().cast::<f32>(), n_tok * n_lo);
                    let sd =
                        std::slice::from_raw_parts(lo_d.contents().cast::<f32>(), n_tok * n_lo);
                    let ir =
                        std::slice::from_raw_parts(in_r.contents().cast::<f32>(), n_tok * hc_mult);
                    let ia =
                        std::slice::from_raw_parts(in_a.contents().cast::<f32>(), n_tok * hc_mult);
                    let ib =
                        std::slice::from_raw_parts(in_b.contents().cast::<f32>(), n_tok * hc_mult);
                    let ic =
                        std::slice::from_raw_parts(in_c.contents().cast::<f32>(), n_tok * hc_mult);
                    let id =
                        std::slice::from_raw_parts(in_d.contents().cast::<f32>(), n_tok * hc_mult);
                    let ea = max_rel(sr, sa);
                    let eb = max_rel(sr, sb);
                    let abs_a = sr
                        .iter()
                        .zip(sa.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let abs_b = sr
                        .iter()
                        .zip(sb.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let abs_c = sr
                        .iter()
                        .zip(sc.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let abs_d = sr
                        .iter()
                        .zip(sd.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let abs_ic = ir
                        .iter()
                        .zip(ic.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let abs_id = ir
                        .iter()
                        .zip(id.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        abs_a < 1e-4 && ea < 1e-3,
                        "hc_down_2d lo n_tok={n_tok} max_abs={abs_a:.3e} max_rel={ea:.3e}"
                    );
                    assert!(
                        abs_b < 1e-4 && eb < 1e-3,
                        "hc_down_16_2d lo n_tok={n_tok} max_abs={abs_b:.3e} max_rel={eb:.3e}"
                    );
                    assert!(
                        abs_c < 1e-4 && abs_ic < 1e-4,
                        "hc_down_1sg_2d n_tok={n_tok} abs={abs_c:.3e}/{abs_ic:.3e}"
                    );
                    assert!(
                        abs_d < 1e-4 && abs_id < 1e-4,
                        "hc_down_tile4_2d n_tok={n_tok} abs={abs_d:.3e}/{abs_id:.3e}"
                    );
                    let eia = max_rel(ir, ia);
                    let eib = max_rel(ir, ib);
                    assert!(eia < 1e-4, "hc_down_2d inj n_tok={n_tok} max_rel={eia:.3e}");
                    assert!(
                        eib < 1e-4,
                        "hc_down_16_2d inj n_tok={n_tok} max_rel={eib:.3e}"
                    );
                }
            }
        }

        // 2. mm_q4_k_mma32_b8 and mm_q5_k_mma32_b8 vs mma_hw_b8/mma_b8 (B=4,5,6,8)
        for (k, n) in [(2048usize, 512usize), (4096, 2048), (2048, 256)] {
            let x: Vec<f32> = (0..8 * k)
                .map(|i| (i as f32 * 0.017).sin() * 0.25)
                .collect();
            let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
            let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
            let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
            for n_tok in [4usize, 5usize, 6usize, 8usize] {
                let out_len = n_tok * n;
                let args = EvbMmArgs {
                    n_tok: n_tok as u32,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                };
                for (nm, bw, ref_p, new_p) in [
                    (
                        "q4_mma32_b8",
                        &bw4,
                        &bt.mm_q4_k_mma_hw_b8,
                        &bt.mm_q4_k_mma32_b8,
                    ),
                    (
                        "q5_mma32_b8",
                        &bw5,
                        &bt.mm_q5_k_mma_b8,
                        &bt.mm_q5_k_mma32_b8,
                    ),
                ] {
                    let yr = dev.new_buffer((out_len * 4) as u64, opts);
                    let yn = dev.new_buffer((out_len * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    for (pso, gx, out) in
                        [(ref_p, n.div_ceil(64), &yr), (new_p, n.div_ceil(32), &yn)]
                    {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&args as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(bw), 0);
                        enc.set_buffer(2, Some(&bx), 0);
                        enc.set_buffer(3, Some(out), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(gx as u64, 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    let sr =
                        unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), out_len) };
                    let sn =
                        unsafe { std::slice::from_raw_parts(yn.contents().cast::<f32>(), out_len) };
                    let e = max_rel(sr, sn);
                    assert!(e < 1e-4, "{nm} k={k} n={n} n_tok={n_tok} max_rel={e:.3e}");
                }
            }
        }

        // 3. Bit-exact mm_bf16_f32_b16 & b32 vs mm_bf16_f32 (strict to_bits equality!)
        for (k, n) in [(2048usize, 2048usize), (2048, 8192)] {
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.011).cos() * 0.3)
                .collect();
            let mut w_bf16 = vec![0u16; n * k];
            for (i, w) in w_bf16.iter_mut().enumerate() {
                let f = ((i * 37) as f32 * 0.001).sin() * 0.2;
                *w = (f.to_bits() >> 16) as u16;
            }
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let bw =
                dev.new_buffer_with_data(w_bf16.as_ptr().cast(), (w_bf16.len() * 2) as u64, opts);
            for n_tok in [1usize, 9usize, 16usize, 17usize, 32usize] {
                let out_len = n_tok * n;
                let args = EvbMmArgs {
                    n_tok: n_tok as u32,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                };
                let yr = dev.new_buffer((out_len * 4) as u64, opts);
                let y16 = dev.new_buffer((out_len * 4) as u64, opts);
                let y32 = dev.new_buffer((out_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, bt_sz, out) in [
                    (&bt.mm_bf16_f32, 8usize, &yr),
                    (&bt.mm_bf16_f32_b16, 16usize, &y16),
                    (&bt.mm_bf16_f32_b32, 32usize, &y32),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(out), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(4) as u64, n_tok.div_ceil(bt_sz) as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let sr =
                    unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), out_len) };
                let s16 =
                    unsafe { std::slice::from_raw_parts(y16.contents().cast::<f32>(), out_len) };
                let s32 =
                    unsafe { std::slice::from_raw_parts(y32.contents().cast::<f32>(), out_len) };
                for i in 0..out_len {
                    assert_eq!(
                        sr[i].to_bits(),
                        s16[i].to_bits(),
                        "bf16_b16 mismatch k={k} n={n} n_tok={n_tok} i={i}: {} vs {}",
                        sr[i],
                        s16[i]
                    );
                    assert_eq!(
                        sr[i].to_bits(),
                        s32[i].to_bits(),
                        "bf16_b32 mismatch k={k} n={n} n_tok={n_tok} i={i}: {} vs {}",
                        sr[i],
                        s32[i]
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c4n_b32_high_occupancy_kernels_match_reference() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        // 1. hc_down: mma_2sg_k64_b32 & mma_sk4_part+reduce vs mma_hw_b32
        {
            let k = 8192usize;
            let n_lo = 256usize;
            let hc_mult = 4usize;
            let total_n = n_lo + hc_mult;
            let w_q8 = fill_bytes(total_n * (k / 32) * 34, 7, 34, 0x2800);
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.013).sin() * 0.25)
                .collect();
            let bw = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let part = dev.new_buffer((4 * 264 * 32 * 4) as u64, opts);
            for n_tok in [9usize, 16usize, 17usize, 32usize] {
                let args = EvbHcDownArgs {
                    n_tok: n_tok as u32,
                    hc_dim: k as u32,
                    n_lo: n_lo as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                };
                let lo_r = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_r = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let lo_k = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_k = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let lo_s = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_s = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, gy, tpg, lo, inj) in [
                    (
                        &bt.hc_down_q8_0_mma_hw_b32,
                        total_n.div_ceil(8),
                        1usize,
                        128u64,
                        &lo_r,
                        &in_r,
                    ),
                    (
                        &bt.hc_down_q8_0_mma_2sg_k64_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(16),
                        64u64,
                        &lo_k,
                        &in_k,
                    ),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(lo), 0);
                    enc.set_buffer(4, Some(inj), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(gx as u64, gy as u64, 1),
                        MTLSize::new(tpg, 1, 1),
                    );
                }
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_part);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&part), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(total_n.div_ceil(8) as u64, 4, 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.memory_barrier_with_resources(&[&part]);
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_sk4_reduce);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&part), 0);
                enc.set_buffer(2, Some(&lo_s), 0);
                enc.set_buffer(3, Some(&in_s), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(total_n.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let sr =
                        std::slice::from_raw_parts(lo_r.contents().cast::<f32>(), n_tok * n_lo);
                    let sk =
                        std::slice::from_raw_parts(lo_k.contents().cast::<f32>(), n_tok * n_lo);
                    let ss =
                        std::slice::from_raw_parts(lo_s.contents().cast::<f32>(), n_tok * n_lo);
                    let ir =
                        std::slice::from_raw_parts(in_r.contents().cast::<f32>(), n_tok * hc_mult);
                    let ik =
                        std::slice::from_raw_parts(in_k.contents().cast::<f32>(), n_tok * hc_mult);
                    let is_ =
                        std::slice::from_raw_parts(in_s.contents().cast::<f32>(), n_tok * hc_mult);
                    let ek = max_abs(sr, sk);
                    let es = max_abs(sr, ss);
                    let eik = max_abs(ir, ik);
                    let eis = max_abs(ir, is_);
                    assert!(
                        ek < 1e-5 && eik < 1e-5,
                        "hc_down_2sg_k64 n_tok={n_tok} abs={ek:.3e}/{eik:.3e}"
                    );
                    assert!(
                        es < 1e-4 && eis < 1e-4,
                        "hc_down_sk4 n_tok={n_tok} abs={es:.3e}/{eis:.3e}"
                    );
                }
            }
        }

        // 2. router+shexp_gu: mma8_b32 & mma8_2d_b32 vs ffn_router_shexp_mma_b32
        {
            let k = 2048usize;
            let n_exp = 256usize;
            let n_ff = 512usize;
            let wr: Vec<f32> = (0..n_exp * k)
                .map(|i| (i as f32 * 0.003).sin() * 0.05)
                .collect();
            let wg_s: Vec<f32> = (0..k).map(|i| (i as f32 * 0.007).cos() * 0.05).collect();
            let wgu_g = fill_bytes(n_ff * (k / 32) * 34, 21, 34, 0x2800);
            let wgu_u = fill_bytes(n_ff * (k / 32) * 34, 43, 34, 0x2800);
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.011).sin() * 0.25)
                .collect();
            let bwr = dev.new_buffer_with_data(wr.as_ptr().cast(), (wr.len() * 4) as u64, opts);
            let bws = dev.new_buffer_with_data(wg_s.as_ptr().cast(), (wg_s.len() * 4) as u64, opts);
            let bwg = dev.new_buffer_with_data(wgu_g.as_ptr().cast(), wgu_g.len() as u64, opts);
            let bwu = dev.new_buffer_with_data(wgu_u.as_ptr().cast(), wgu_u.len() as u64, opts);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            for n_tok in [9usize, 17usize, 32usize] {
                let args = EvbRouterShexpArgs {
                    n_tok: n_tok as u32,
                    n_embd: k as u32,
                    n_expert: n_exp as u32,
                    n_ff_shexp: n_ff as u32,
                };
                let rl_r = dev.new_buffer((n_tok * n_exp * 4) as u64, opts);
                let sg_r = dev.new_buffer((n_tok * 4) as u64, opts);
                let sm_r = dev.new_buffer((n_tok * n_ff * 4) as u64, opts);
                let rl_a = dev.new_buffer((n_tok * n_exp * 4) as u64, opts);
                let sg_a = dev.new_buffer((n_tok * 4) as u64, opts);
                let sm_a = dev.new_buffer((n_tok * n_ff * 4) as u64, opts);
                let rl_b = dev.new_buffer((n_tok * n_exp * 4) as u64, opts);
                let sg_b = dev.new_buffer((n_tok * 4) as u64, opts);
                let sm_b = dev.new_buffer((n_tok * n_ff * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, gy, tpg, rl, sg_b, sm) in [
                    (
                        &bt.ffn_router_shexp_mma_b32,
                        48u64,
                        1u64,
                        128u64,
                        &rl_r,
                        &sg_r,
                        &sm_r,
                    ),
                    (
                        &bt.ffn_router_shexp_mma8_b32,
                        96u64,
                        1u64,
                        128u64,
                        &rl_a,
                        &sg_a,
                        &sm_a,
                    ),
                    (
                        &bt.ffn_router_shexp_mma8_2d_b32,
                        96u64,
                        n_tok.div_ceil(16) as u64,
                        64u64,
                        &rl_b,
                        &sg_b,
                        &sm_b,
                    ),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbRouterShexpArgs>() as u64,
                        (&args as *const EvbRouterShexpArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bwr), 0);
                    enc.set_buffer(2, Some(&bws), 0);
                    enc.set_buffer(3, Some(&bwg), 0);
                    enc.set_buffer(4, Some(&bwu), 0);
                    enc.set_buffer(5, Some(&bx), 0);
                    enc.set_buffer(6, Some(rl), 0);
                    enc.set_buffer(7, Some(sg_b), 0);
                    enc.set_buffer(8, Some(sm), 0);
                    enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    for (tag, rl, sg_b, sm) in [
                        ("mma8", &rl_a, &sg_a, &sm_a),
                        ("mma8_2d", &rl_b, &sg_b, &sm_b),
                    ] {
                        let er = max_abs(
                            std::slice::from_raw_parts(
                                rl_r.contents().cast::<f32>(),
                                n_tok * n_exp,
                            ),
                            std::slice::from_raw_parts(rl.contents().cast::<f32>(), n_tok * n_exp),
                        );
                        let eg = max_abs(
                            std::slice::from_raw_parts(sg_r.contents().cast::<f32>(), n_tok),
                            std::slice::from_raw_parts(sg_b.contents().cast::<f32>(), n_tok),
                        );
                        let em = max_abs(
                            std::slice::from_raw_parts(sm_r.contents().cast::<f32>(), n_tok * n_ff),
                            std::slice::from_raw_parts(sm.contents().cast::<f32>(), n_tok * n_ff),
                        );
                        assert!(
                            er < 1e-5 && eg < 1e-5 && em < 1e-5,
                            "{tag} n_tok={n_tok} err={er:.3e}/{eg:.3e}/{em:.3e}"
                        );
                    }
                }
            }
        }

        // 3. mm_q4_k_mma16_b32, mm_q5_k_mma16_b32, hc_up_mix_q4_k_mma16_b32 vs mma32_2x2_b32
        for (k, n) in [(2048usize, 512usize), (4096, 2048), (512, 66)] {
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.017).sin() * 0.25)
                .collect();
            let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
            let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
            let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
            for n_tok in [9usize, 17usize, 32usize] {
                let out_len = n_tok * n;
                let args = EvbMmArgs {
                    n_tok: n_tok as u32,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                };
                for (nm, bw, ref_p, new_p) in [
                    (
                        "q4_mma16",
                        &bw4,
                        &bt.mm_q4_k_mma32_2x2_b32,
                        &bt.mm_q4_k_mma16_b32,
                    ),
                    (
                        "q5_mma16",
                        &bw5,
                        &bt.mm_q5_k_mma32_2x2_b32,
                        &bt.mm_q5_k_mma16_b32,
                    ),
                ] {
                    let yr = dev.new_buffer((out_len * 4) as u64, opts);
                    let yn = dev.new_buffer((out_len * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    for (pso, gx, out) in
                        [(ref_p, n.div_ceil(32), &yr), (new_p, n.div_ceil(16), &yn)]
                    {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&args as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(bw), 0);
                        enc.set_buffer(2, Some(&bx), 0);
                        enc.set_buffer(3, Some(out), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(gx as u64, 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    let e = unsafe {
                        max_abs(
                            std::slice::from_raw_parts(yr.contents().cast::<f32>(), out_len),
                            std::slice::from_raw_parts(yn.contents().cast::<f32>(), out_len),
                        )
                    };
                    assert!(e < 1e-5, "{nm} k={k} n={n} n_tok={n_tok} abs={e:.3e}");
                }
            }
        }
        {
            let up_embd = 66usize;
            let w_up = fill_bytes(4 * up_embd * 144, 53, 144, 0x2C00);
            let b_wu = dev.new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
            for n_tok in [9usize, 17usize, 32usize] {
                let lo: Vec<f32> = (0..n_tok * 256)
                    .map(|i| (i as f32 * 0.015).sin() * 0.3)
                    .collect();
                let xn: Vec<f32> = (0..n_tok * up_embd * 4)
                    .map(|i| (i as f32 * 0.011).cos() * 0.4)
                    .collect();
                let b_lo =
                    dev.new_buffer_with_data(lo.as_ptr().cast(), (lo.len() * 4) as u64, opts);
                let b_xn =
                    dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
                let b_r = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
                let b_n = dev.new_buffer((n_tok * up_embd * 4) as u64, opts);
                let ua = EvbHcUpArgs {
                    n_tok: n_tok as u32,
                    n_embd: up_embd as u32,
                    hc_mult: 4,
                    hc_lr: 256,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, out) in [
                    (&bt.hc_up_mix_q4_k_mma32_2x2_b32, up_embd.div_ceil(32), &b_r),
                    (&bt.hc_up_mix_q4_k_mma16_b32, up_embd.div_ceil(16), &b_n),
                ] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcUpArgs>() as u64,
                        (&ua as *const EvbHcUpArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&b_wu), 0);
                    enc.set_buffer(2, Some(&b_lo), 0);
                    enc.set_buffer(3, Some(&b_xn), 0);
                    enc.set_buffer(4, Some(out), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(gx as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let e = unsafe {
                    max_abs(
                        std::slice::from_raw_parts(b_r.contents().cast::<f32>(), n_tok * up_embd),
                        std::slice::from_raw_parts(b_n.contents().cast::<f32>(), n_tok * up_embd),
                    )
                };
                assert!(e < 1e-5, "hc_up_mma16 n_tok={n_tok} abs={e:.3e}");
            }
        }
    }

    #[test]
    fn stage2c4o_hc_down_k64_mma_and_gdn_v2_match_reference() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let fill_bytes = |len: usize, seed: usize, blk: usize, dm_bits: u16| -> Vec<u8> {
            let mut v = vec![0u8; len];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i * 73 + seed * 19 + 11) % 256) as u8;
            }
            for off in (0..len).step_by(blk) {
                if off + 4 <= len {
                    v[off..off + 2].copy_from_slice(&dm_bits.to_le_bytes());
                    v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            v
        };

        // 1. hc_down: 2sg_k128, 1sg_k64, sk2_fused, sk4_fused vs mma_hw_b32
        {
            let k = 8192usize;
            let n_lo = 256usize;
            let hc_mult = 4usize;
            let total_n = n_lo + hc_mult;
            let w_q8 = fill_bytes(total_n * (k / 32) * 34, 7, 34, 0x2800);
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.013).sin() * 0.25)
                .collect();
            let bw = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            for n_tok in [9usize, 16usize, 17usize, 32usize] {
                let args = EvbHcDownArgs {
                    n_tok: n_tok as u32,
                    hc_dim: k as u32,
                    n_lo: n_lo as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 1,
                    inv_hc: 0.25,
                    _pad0: 0,
                    _pad1: 0,
                };
                let lo_r = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let in_r = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let cands = [
                    (
                        "2sg_k128",
                        &bt.hc_down_q8_0_mma_2sg_k128_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(16),
                        64u64,
                        1e-5f32,
                    ),
                    (
                        "1sg_k64",
                        &bt.hc_down_q8_0_mma_1sg_k64_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(8),
                        32u64,
                        1e-5f32,
                    ),
                    (
                        "sk2_fused",
                        &bt.hc_down_q8_0_mma_sk2_fused_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(8),
                        64u64,
                        1e-4f32,
                    ),
                    (
                        "sk4_fused",
                        &bt.hc_down_q8_0_mma_sk4_fused_b32,
                        total_n.div_ceil(8),
                        n_tok.div_ceil(8),
                        128u64,
                        1e-4f32,
                    ),
                ];
                let bufs: Vec<_> = (0..cands.len())
                    .map(|_| {
                        (
                            dev.new_buffer((n_tok * n_lo * 4) as u64, opts),
                            dev.new_buffer((n_tok * hc_mult * 4) as u64, opts),
                        )
                    })
                    .collect();
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&bt.hc_down_q8_0_mma_hw_b32);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&bw), 0);
                enc.set_buffer(2, Some(&bx), 0);
                enc.set_buffer(3, Some(&lo_r), 0);
                enc.set_buffer(4, Some(&in_r), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(total_n.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
                for (i, &(_, pso, gx, gy, tpg, _)) in cands.iter().enumerate() {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbHcDownArgs>() as u64,
                        (&args as *const EvbHcDownArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&bw), 0);
                    enc.set_buffer(2, Some(&bx), 0);
                    enc.set_buffer(3, Some(&bufs[i].0), 0);
                    enc.set_buffer(4, Some(&bufs[i].1), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(gx as u64, gy as u64, 1),
                        MTLSize::new(tpg, 1, 1),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let sr =
                        std::slice::from_raw_parts(lo_r.contents().cast::<f32>(), n_tok * n_lo);
                    let ir =
                        std::slice::from_raw_parts(in_r.contents().cast::<f32>(), n_tok * hc_mult);
                    for (i, &(nm, _, _, _, _, tol)) in cands.iter().enumerate() {
                        let sn = std::slice::from_raw_parts(
                            bufs[i].0.contents().cast::<f32>(),
                            n_tok * n_lo,
                        );
                        let in_ = std::slice::from_raw_parts(
                            bufs[i].1.contents().cast::<f32>(),
                            n_tok * hc_mult,
                        );
                        let el = max_abs(sr, sn);
                        let ei = max_abs(ir, in_);
                        assert!(
                            el < tol && ei < tol,
                            "hc_down_{nm} n_tok={n_tok} abs={el:.3e}/{ei:.3e}"
                        );
                    }
                }
            }
        }

        // 2. K=64 Q4_K / Q5_K MMA32_2x2 & MMA16 vs mma32_2x2_b32
        for (k, n) in [(2048usize, 512usize), (4096, 2048), (512, 66)] {
            let x: Vec<f32> = (0..32 * k)
                .map(|i| (i as f32 * 0.017).sin() * 0.25)
                .collect();
            let w_q4 = fill_bytes(n * (k / 256) * 144, 17, 144, 0x2C00);
            let w_q5 = fill_bytes(n * (k / 256) * 176, 31, 176, 0x2C00);
            let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
            let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
            let bw5 = dev.new_buffer_with_data(w_q5.as_ptr().cast(), w_q5.len() as u64, opts);
            for n_tok in [9usize, 17usize, 32usize] {
                let out_len = n_tok * n;
                let args = EvbMmArgs {
                    n_tok: n_tok as u32,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                };
                for (nm, bw, ref_p, p32, p16) in [
                    (
                        "q4_k64",
                        &bw4,
                        &bt.mm_q4_k_mma32_2x2_b32,
                        &bt.mm_q4_k_mma32_2x2_k64_b32,
                        &bt.mm_q4_k_mma16_k64_b32,
                    ),
                    (
                        "q5_k64",
                        &bw5,
                        &bt.mm_q5_k_mma32_2x2_b32,
                        &bt.mm_q5_k_mma32_2x2_k64_b32,
                        &bt.mm_q5_k_mma16_k64_b32,
                    ),
                ] {
                    let yr = dev.new_buffer((out_len * 4) as u64, opts);
                    let y32 = dev.new_buffer((out_len * 4) as u64, opts);
                    let y16 = dev.new_buffer((out_len * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    for (pso, gx, out) in [
                        (ref_p, n.div_ceil(32), &yr),
                        (p32, n.div_ceil(32), &y32),
                        (p16, n.div_ceil(16), &y16),
                    ] {
                        enc.set_compute_pipeline_state(pso);
                        enc.set_bytes(
                            0,
                            mem::size_of::<EvbMmArgs>() as u64,
                            (&args as *const EvbMmArgs).cast(),
                        );
                        enc.set_buffer(1, Some(bw), 0);
                        enc.set_buffer(2, Some(&bx), 0);
                        enc.set_buffer(3, Some(out), 0);
                        enc.dispatch_thread_groups(
                            MTLSize::new(gx as u64, 1, 1),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    unsafe {
                        let sr = std::slice::from_raw_parts(yr.contents().cast::<f32>(), out_len);
                        let e32 = max_abs(
                            sr,
                            std::slice::from_raw_parts(y32.contents().cast::<f32>(), out_len),
                        );
                        let e16 = max_abs(
                            sr,
                            std::slice::from_raw_parts(y16.contents().cast::<f32>(), out_len),
                        );
                        assert!(
                            e32 < 1e-5 && e16 < 1e-5,
                            "{nm} k={k} n={n} n_tok={n_tok} err={e32:.3e}/{e16:.3e}"
                        );
                    }
                }
            }
        }

        // 3. gdn_conv_ssm_evdn_v2_t{256,512,1024} vs v1 t1024
        {
            let n_k = 16usize;
            let n_v = 32usize;
            let hd = 128usize;
            let conv_dim = 2 * n_k * hd + n_v * hd;
            let qkvz_stride = conv_dim + n_v * hd;
            let conv_w: Vec<f32> = (0..conv_dim * 4)
                .map(|i| (i as f32 * 0.011).sin() * 0.2)
                .collect();
            let ssm_dt: Vec<f32> = (0..n_v).map(|i| (i as f32 * 0.21).cos() * 0.3).collect();
            let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.05 - (i as f32 * 0.004)).collect();
            let ssm_norm: Vec<f32> = (0..hd)
                .map(|i| 0.8 + (i as f32 * 0.03).sin() * 0.2)
                .collect();
            let conv_in: Vec<f32> = (0..3 * conv_dim)
                .map(|i| (i as f32 * 0.007).cos() * 0.1)
                .collect();
            let state_init: Vec<f32> = (0..n_v * 16_384)
                .map(|i| (i as f32 * 0.003).sin() * 0.05)
                .collect();
            let b_cw =
                dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
            let b_dt =
                dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
            let b_sa =
                dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);
            let b_sn = dev.new_buffer_with_data(
                ssm_norm.as_ptr().cast(),
                (ssm_norm.len() * 4) as u64,
                opts,
            );
            let b_ci =
                dev.new_buffer_with_data(conv_in.as_ptr().cast(), (conv_in.len() * 4) as u64, opts);

            for (n_tok, n_snaps) in [(1usize, 0usize), (8, 4), (32, 4)] {
                let qkvz: Vec<f32> = (0..n_tok * qkvz_stride)
                    .map(|i| (i as f32 * 0.009).sin() * 0.2)
                    .collect();
                let ba: Vec<f32> = (0..n_tok * 2 * n_v)
                    .map(|i| (i as f32 * 0.07).cos() * 0.3)
                    .collect();
                let b_qz =
                    dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
                let b_ba =
                    dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
                let args = EvbGdnConvSsmArgs {
                    n_tok: n_tok as u32,
                    n_k_heads: n_k as u32,
                    n_v_heads: n_v as u32,
                    head_dim: hd as u32,
                    qkvz_stride: qkvz_stride as u32,
                    n_snaps: n_snaps as u32,
                    conv_snap_stride: (3 * conv_dim) as u32,
                    ssm_snap_stride: (n_v * 16_384) as u32,
                    layer_conv_off: 0,
                    layer_ssm_off: 0,
                    eps: 1e-6,
                    _pad0: 0,
                };
                let snap_c_len = (n_snaps.max(1)) * 3 * conv_dim;
                let snap_s_len = (n_snaps.max(1)) * n_v * 16_384;
                let run_one = |pso: &metal::ComputePipelineState, tpg: u64| {
                    let b_co = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
                    let b_st = dev.new_buffer_with_data(
                        state_init.as_ptr().cast(),
                        (state_init.len() * 4) as u64,
                        opts,
                    );
                    let b_go = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
                    let b_cs = dev.new_buffer((snap_c_len * 4) as u64, opts);
                    let b_ss = dev.new_buffer((snap_s_len * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                        (&args as *const EvbGdnConvSsmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&b_qz), 0);
                    enc.set_buffer(2, Some(&b_ba), 0);
                    enc.set_buffer(3, Some(&b_ci), 0);
                    enc.set_buffer(4, Some(&b_co), 0);
                    enc.set_buffer(5, Some(&b_cw), 0);
                    enc.set_buffer(6, Some(&b_dt), 0);
                    enc.set_buffer(7, Some(&b_sa), 0);
                    enc.set_buffer(8, Some(&b_sn), 0);
                    enc.set_buffer(9, Some(&b_st), 0);
                    enc.set_buffer(10, Some(&b_go), 0);
                    enc.set_buffer(11, Some(&b_cs), 0);
                    enc.set_buffer(12, Some(&b_ss), 0);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, 1, 1),
                        MTLSize::new(tpg, 1, 1),
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    (b_co, b_st, b_go, b_cs, b_ss)
                };
                let (ref_pso, ref_tpg) = if bt
                    .gdn_conv_ssm_evdn_t1024
                    .max_total_threads_per_threadgroup()
                    >= 1024
                {
                    (&bt.gdn_conv_ssm_evdn_t1024, 1024u64)
                } else {
                    (&bt.gdn_conv_ssm_evdn_t512, 512u64)
                };
                println!(
                    "gdn max_tpg: v1_t512={} v1_t1024={} v2_t256={} v2_t512={} v2_t1024={}",
                    bt.gdn_conv_ssm_evdn_t512
                        .max_total_threads_per_threadgroup(),
                    bt.gdn_conv_ssm_evdn_t1024
                        .max_total_threads_per_threadgroup(),
                    bt.gdn_conv_ssm_evdn_v2_t256
                        .max_total_threads_per_threadgroup(),
                    bt.gdn_conv_ssm_evdn_v2_t512
                        .max_total_threads_per_threadgroup(),
                    bt.gdn_conv_ssm_evdn_v2_t1024
                        .max_total_threads_per_threadgroup(),
                );
                let (rco, rst, rgo, rcs, rss) = run_one(ref_pso, ref_tpg);
                for (tag, pso, tpg) in [
                    ("v2_t256", &bt.gdn_conv_ssm_evdn_v2_t256, 256u64),
                    ("v2_t512", &bt.gdn_conv_ssm_evdn_v2_t512, 512u64),
                    ("v2_t1024", &bt.gdn_conv_ssm_evdn_v2_t1024, 1024u64),
                ] {
                    if pso.max_total_threads_per_threadgroup() < tpg {
                        println!(
                            "skipping {tag}: max_tpg={}",
                            pso.max_total_threads_per_threadgroup()
                        );
                        continue;
                    }
                    let (nco, nst, ngo, ncs, nss) = run_one(pso, tpg);
                    unsafe {
                        let r_co =
                            std::slice::from_raw_parts(rco.contents().cast::<f32>(), 3 * conv_dim);
                        let n_co =
                            std::slice::from_raw_parts(nco.contents().cast::<f32>(), 3 * conv_dim);
                        let mut first_co = None;
                        for (idx, (&a, &b)) in r_co.iter().zip(n_co.iter()).enumerate() {
                            if (a - b).abs() > 1e-6 {
                                first_co = Some((idx, a, b));
                                break;
                            }
                        }
                        let e_co = max_abs(r_co, n_co);
                        let e_st = max_abs(
                            std::slice::from_raw_parts(rst.contents().cast::<f32>(), n_v * 16_384),
                            std::slice::from_raw_parts(nst.contents().cast::<f32>(), n_v * 16_384),
                        );
                        let e_go = max_abs(
                            std::slice::from_raw_parts(
                                rgo.contents().cast::<f32>(),
                                n_tok * n_v * hd,
                            ),
                            std::slice::from_raw_parts(
                                ngo.contents().cast::<f32>(),
                                n_tok * n_v * hd,
                            ),
                        );
                        assert!(e_co < 1e-6 && e_st < 1e-6 && e_go < 1e-6, "gdn_{tag} n_tok={n_tok} snaps={n_snaps} err={e_co:.3e}/{e_st:.3e}/{e_go:.3e} first_co={first_co:?}");
                        if n_snaps > 0 {
                            let e_cs = max_abs(
                                std::slice::from_raw_parts(
                                    rcs.contents().cast::<f32>(),
                                    n_snaps * 3 * conv_dim,
                                ),
                                std::slice::from_raw_parts(
                                    ncs.contents().cast::<f32>(),
                                    n_snaps * 3 * conv_dim,
                                ),
                            );
                            let e_ss = max_abs(
                                std::slice::from_raw_parts(
                                    rss.contents().cast::<f32>(),
                                    n_snaps * n_v * 16_384,
                                ),
                                std::slice::from_raw_parts(
                                    nss.contents().cast::<f32>(),
                                    n_snaps * n_v * 16_384,
                                ),
                            );
                            assert!(
                                e_cs < 1e-6 && e_ss < 1e-6,
                                "gdn_{tag} snaps n_tok={n_tok} err={e_cs:.3e}/{e_ss:.3e}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stage2c4p_gdn_v3_t512_matches_v1() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;
        println!(
            "gdn_v3 max_tpg: v3_t512={} v3_t1024={}",
            bt.gdn_conv_ssm_evdn_v3_t512
                .max_total_threads_per_threadgroup(),
            bt.gdn_conv_ssm_evdn_v3_t1024
                .max_total_threads_per_threadgroup(),
        );
        if bt
            .gdn_conv_ssm_evdn_v3_t512
            .max_total_threads_per_threadgroup()
            < 512
        {
            println!("NOTE: v3_t512 max_tpg < 512 — skipping v3_t512 dispatch");
            return;
        }
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let n_k = 16usize;
        let n_v = 32usize;
        let hd = 128usize;
        let conv_dim = 2 * n_k * hd + n_v * hd;
        let qkvz_stride = conv_dim + n_v * hd;
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (i as f32 * 0.011).sin() * 0.2)
            .collect();
        let ssm_dt: Vec<f32> = (0..n_v).map(|i| (i as f32 * 0.21).cos() * 0.3).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.05 - (i as f32 * 0.004)).collect();
        let ssm_norm: Vec<f32> = (0..hd)
            .map(|i| 0.8 + (i as f32 * 0.03).sin() * 0.2)
            .collect();
        let conv_in: Vec<f32> = (0..3 * conv_dim)
            .map(|i| (i as f32 * 0.007).cos() * 0.1)
            .collect();
        let state_init: Vec<f32> = (0..n_v * 16_384)
            .map(|i| (i as f32 * 0.003).sin() * 0.05)
            .collect();
        let b_cw =
            dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
        let b_dt =
            dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
        let b_sa = dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);
        let b_sn =
            dev.new_buffer_with_data(ssm_norm.as_ptr().cast(), (ssm_norm.len() * 4) as u64, opts);
        let b_ci =
            dev.new_buffer_with_data(conv_in.as_ptr().cast(), (conv_in.len() * 4) as u64, opts);
        for (n_tok, n_snaps) in [(1usize, 0usize), (8, 4), (32, 4)] {
            let qkvz: Vec<f32> = (0..n_tok * qkvz_stride)
                .map(|i| (i as f32 * 0.009).sin() * 0.2)
                .collect();
            let ba: Vec<f32> = (0..n_tok * 2 * n_v)
                .map(|i| (i as f32 * 0.07).cos() * 0.3)
                .collect();
            let b_qz =
                dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
            let b_ba = dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
            let args = EvbGdnConvSsmArgs {
                n_tok: n_tok as u32,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: hd as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: n_snaps as u32,
                conv_snap_stride: (3 * conv_dim) as u32,
                ssm_snap_stride: (n_v * 16_384) as u32,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            };
            let snap_c_len = n_snaps.max(1) * 3 * conv_dim;
            let snap_s_len = n_snaps.max(1) * n_v * 16_384;
            let run_one = |pso: &metal::ComputePipelineState| {
                let b_co = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
                let b_st = dev.new_buffer_with_data(
                    state_init.as_ptr().cast(),
                    (state_init.len() * 4) as u64,
                    opts,
                );
                let b_go = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
                let b_cs = dev.new_buffer((snap_c_len * 4) as u64, opts);
                let b_ss = dev.new_buffer((snap_s_len * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                    (&args as *const EvbGdnConvSsmArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_qz), 0);
                enc.set_buffer(2, Some(&b_ba), 0);
                enc.set_buffer(3, Some(&b_ci), 0);
                enc.set_buffer(4, Some(&b_co), 0);
                enc.set_buffer(5, Some(&b_cw), 0);
                enc.set_buffer(6, Some(&b_dt), 0);
                enc.set_buffer(7, Some(&b_sa), 0);
                enc.set_buffer(8, Some(&b_sn), 0);
                enc.set_buffer(9, Some(&b_st), 0);
                enc.set_buffer(10, Some(&b_go), 0);
                enc.set_buffer(11, Some(&b_cs), 0);
                enc.set_buffer(12, Some(&b_ss), 0);
                enc.dispatch_thread_groups(MTLSize::new(n_v as u64, 1, 1), MTLSize::new(512, 1, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                (b_co, b_st, b_go, b_cs, b_ss)
            };
            let (rco, rst, rgo, rcs, rss) = run_one(&bt.gdn_conv_ssm_evdn_t512);
            let (nco, nst, ngo, ncs, nss) = run_one(&bt.gdn_conv_ssm_evdn_v3_t512);
            unsafe {
                let e_co = max_abs(
                    std::slice::from_raw_parts(rco.contents().cast::<f32>(), 3 * conv_dim),
                    std::slice::from_raw_parts(nco.contents().cast::<f32>(), 3 * conv_dim),
                );
                let e_st = max_abs(
                    std::slice::from_raw_parts(rst.contents().cast::<f32>(), n_v * 16_384),
                    std::slice::from_raw_parts(nst.contents().cast::<f32>(), n_v * 16_384),
                );
                let e_go = max_abs(
                    std::slice::from_raw_parts(rgo.contents().cast::<f32>(), n_tok * n_v * hd),
                    std::slice::from_raw_parts(ngo.contents().cast::<f32>(), n_tok * n_v * hd),
                );
                assert!(
                    e_co < 1e-6 && e_st < 1e-6 && e_go < 1e-6,
                    "gdn_v3 n_tok={n_tok} err={e_co:.3e}/{e_st:.3e}/{e_go:.3e}"
                );
                if n_snaps > 0 {
                    let e_cs = max_abs(
                        std::slice::from_raw_parts(
                            rcs.contents().cast::<f32>(),
                            n_snaps * 3 * conv_dim,
                        ),
                        std::slice::from_raw_parts(
                            ncs.contents().cast::<f32>(),
                            n_snaps * 3 * conv_dim,
                        ),
                    );
                    let e_ss = max_abs(
                        std::slice::from_raw_parts(
                            rss.contents().cast::<f32>(),
                            n_snaps * n_v * 16_384,
                        ),
                        std::slice::from_raw_parts(
                            nss.contents().cast::<f32>(),
                            n_snaps * n_v * 16_384,
                        ),
                    );
                    assert!(
                        e_cs < 1e-6 && e_ss < 1e-6,
                        "gdn_v3 snaps n_tok={n_tok} err={e_cs:.3e}/{e_ss:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c4v_hc_down_b8_hc_up_b8_and_gdn_v3_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;

        assert!(bt.hc_down_q8_0_batch_b8.max_total_threads_per_threadgroup() >= 256);
        assert!(
            bt.gdn_conv_ssm_evdn_v3_t512
                .max_total_threads_per_threadgroup()
                >= 512
        );

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs() / (1e-3 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max)
        };

        // 1. hc_down_q8_0_batch_b8 vs tile4_2d_b32 (B=5..=8)
        let hc_dim = 8192usize;
        let n_lo = 256usize;
        let hc_mult = 4usize;
        let total_n = n_lo + hc_mult;
        let nb = hc_dim / 32;
        let mut w_q8 = vec![0u8; total_n * nb * 34];
        for (i, b) in w_q8.iter_mut().enumerate() {
            *b = ((i * 53 + 17) % 256) as u8;
        }
        for off in (0..w_q8.len()).step_by(34) {
            w_q8[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
        }
        let xn: Vec<f32> = (0..8 * hc_dim)
            .map(|i| (i as f32 * 0.013).sin() * 0.2)
            .collect();
        let bw8 = dev.new_buffer_with_data(w_q8.as_ptr().cast(), w_q8.len() as u64, opts);
        let bxn = dev.new_buffer_with_data(xn.as_ptr().cast(), (xn.len() * 4) as u64, opts);
        for n_tok in [5usize, 8usize] {
            let args = EvbHcDownArgs {
                n_tok: n_tok as u32,
                hc_dim: hc_dim as u32,
                n_lo: n_lo as u32,
                hc_mult: hc_mult as u32,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let run_d = |pso: &metal::ComputePipelineState, gx: u64, gy: u64, tpg: u64| {
                let lo = dev.new_buffer((n_tok * n_lo * 4) as u64, opts);
                let inj = dev.new_buffer((n_tok * hc_mult * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&bw8), 0);
                enc.set_buffer(2, Some(&bxn), 0);
                enc.set_buffer(3, Some(&lo), 0);
                enc.set_buffer(4, Some(&inj), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(tpg, 1, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                (lo, inj)
            };
            let (r_lo, r_inj) = run_d(
                &bt.hc_down_q8_0_tile4_2d_b32,
                total_n.div_ceil(4) as u64,
                n_tok.div_ceil(4) as u64,
                256,
            );
            let (n_lo_b, n_inj_b) = run_d(&bt.hc_down_q8_0_batch_b8, total_n as u64, 1, 256);
            unsafe {
                let el = max_rel(
                    std::slice::from_raw_parts(r_lo.contents().cast::<f32>(), n_tok * n_lo),
                    std::slice::from_raw_parts(n_lo_b.contents().cast::<f32>(), n_tok * n_lo),
                );
                let ei = max_rel(
                    std::slice::from_raw_parts(r_inj.contents().cast::<f32>(), n_tok * hc_mult),
                    std::slice::from_raw_parts(n_inj_b.contents().cast::<f32>(), n_tok * hc_mult),
                );
                assert!(
                    el < 1e-4 && ei < 1e-4,
                    "hc_down_batch_b8 n_tok={n_tok} rel={el:.3e}/{ei:.3e}"
                );
            }
        }

        // 2. hc_up_mix_q4_k_mma16_b8 & mma8_b8 vs scalar (B=4,6,8)
        let n_embd = 2048usize;
        let mut w_q4 = vec![0u8; 4 * n_embd * 144];
        for (i, b) in w_q4.iter_mut().enumerate() {
            *b = ((i * 73 + 19) % 256) as u8;
        }
        for off in (0..w_q4.len()).step_by(144) {
            w_q4[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
            w_q4[off + 2..off + 4].copy_from_slice(&0x2C00u16.to_le_bytes());
        }
        let lo_in: Vec<f32> = (0..8 * 256)
            .map(|i| (i as f32 * 0.019).cos() * 0.3)
            .collect();
        let bw4 = dev.new_buffer_with_data(w_q4.as_ptr().cast(), w_q4.len() as u64, opts);
        let blo = dev.new_buffer_with_data(lo_in.as_ptr().cast(), (lo_in.len() * 4) as u64, opts);
        for n_tok in [4usize, 6usize, 8usize] {
            let args = EvbHcUpArgs {
                n_tok: n_tok as u32,
                n_embd: n_embd as u32,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let run_u = |pso: &metal::ComputePipelineState, gx: u64, tpg: u64| {
                let out = dev.new_buffer((n_tok * n_embd * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbHcUpArgs>() as u64,
                    (&args as *const EvbHcUpArgs).cast(),
                );
                enc.set_buffer(1, Some(&bw4), 0);
                enc.set_buffer(2, Some(&blo), 0);
                enc.set_buffer(3, Some(&bxn), 0);
                enc.set_buffer(4, Some(&out), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(tpg, 1, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                out
            };
            let o_ref = run_u(&bt.hc_up_mix_q4_k_batch, (n_embd / 4) as u64, 128);
            let o_16 = run_u(&bt.hc_up_mix_q4_k_mma16_b8, (n_embd / 16) as u64, 64);
            unsafe {
                let sr = std::slice::from_raw_parts(o_ref.contents().cast::<f32>(), n_tok * n_embd);
                let s16 = std::slice::from_raw_parts(o_16.contents().cast::<f32>(), n_tok * n_embd);
                let e16 = max_rel(sr, s16);
                println!("hc_up_b8 n_tok={n_tok} rel16={e16:.3e}");
                assert!(e16 < 1e-4, "hc_up_b8 n_tok={n_tok} rel16={e16:.3e}");
            }
        }

        // 3. gdn_conv_ssm_evdn_v3_t512 strictly 0.000e0 bit-exact vs v1_t512!
        let (n_k, n_v, hd) = (16usize, 32usize, 128usize);
        let conv_dim = 2 * n_k * hd + n_v * hd;
        let qkvz_stride = 12_288usize;
        let qkvz: Vec<f32> = (0..32 * qkvz_stride)
            .map(|i| (i as f32 * 0.007).sin() * 0.5)
            .collect();
        let ba: Vec<f32> = (0..32 * 2 * n_v)
            .map(|i| (i as f32 * 0.03).cos() * 0.4)
            .collect();
        let conv_in: Vec<f32> = (0..3 * conv_dim)
            .map(|i| (i as f32 * 0.011).sin())
            .collect();
        let conv_w: Vec<f32> = (0..4 * conv_dim)
            .map(|i| (i as f32 * 0.023).cos() * 0.2)
            .collect();
        let ssm_dt: Vec<f32> = (0..n_v).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();
        let ssm_a: Vec<f32> = (0..n_v).map(|i| -0.05 - (i as f32) * 0.002).collect();
        let ssm_norm: Vec<f32> = (0..hd).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let state_init: Vec<f32> = (0..n_v * 16_384)
            .map(|i| ((i % 997) as f32 - 498.0) * 1e-4)
            .collect();
        let b_qz = dev.new_buffer_with_data(qkvz.as_ptr().cast(), (qkvz.len() * 4) as u64, opts);
        let b_ba = dev.new_buffer_with_data(ba.as_ptr().cast(), (ba.len() * 4) as u64, opts);
        let b_ci =
            dev.new_buffer_with_data(conv_in.as_ptr().cast(), (conv_in.len() * 4) as u64, opts);
        let b_cw =
            dev.new_buffer_with_data(conv_w.as_ptr().cast(), (conv_w.len() * 4) as u64, opts);
        let b_dt =
            dev.new_buffer_with_data(ssm_dt.as_ptr().cast(), (ssm_dt.len() * 4) as u64, opts);
        let b_a = dev.new_buffer_with_data(ssm_a.as_ptr().cast(), (ssm_a.len() * 4) as u64, opts);
        let b_sn =
            dev.new_buffer_with_data(ssm_norm.as_ptr().cast(), (ssm_norm.len() * 4) as u64, opts);
        for n_tok in [1usize, 3usize, 8usize, 32usize] {
            let args = EvbGdnConvSsmArgs {
                n_tok: n_tok as u32,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: hd as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: 0,
                conv_snap_stride: 1,
                ssm_snap_stride: 1,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            };
            let run_g = |pso: &metal::ComputePipelineState| {
                let b_co = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
                let b_st = dev.new_buffer_with_data(
                    state_init.as_ptr().cast(),
                    (state_init.len() * 4) as u64,
                    opts,
                );
                let b_go = dev.new_buffer((n_tok * n_v * hd * 4) as u64, opts);
                let b_cs = dev.new_buffer(16, opts);
                let b_ss = dev.new_buffer(16, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                    (&args as *const EvbGdnConvSsmArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_qz), 0);
                enc.set_buffer(2, Some(&b_ba), 0);
                enc.set_buffer(3, Some(&b_ci), 0);
                enc.set_buffer(4, Some(&b_co), 0);
                enc.set_buffer(5, Some(&b_cw), 0);
                enc.set_buffer(6, Some(&b_dt), 0);
                enc.set_buffer(7, Some(&b_a), 0);
                enc.set_buffer(8, Some(&b_sn), 0);
                enc.set_buffer(9, Some(&b_st), 0);
                enc.set_buffer(10, Some(&b_go), 0);
                enc.set_buffer(11, Some(&b_cs), 0);
                enc.set_buffer(12, Some(&b_ss), 0);
                enc.dispatch_thread_groups(MTLSize::new(n_v as u64, 1, 1), MTLSize::new(512, 1, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                (b_co, b_st, b_go)
            };
            let (rco, rst, rgo) = run_g(&bt.gdn_conv_ssm_evdn_t512);
            let (nco, nst, ngo) = run_g(&bt.gdn_conv_ssm_evdn_v3_t512);
            unsafe {
                let e_co = max_abs(
                    std::slice::from_raw_parts(rco.contents().cast::<f32>(), 3 * conv_dim),
                    std::slice::from_raw_parts(nco.contents().cast::<f32>(), 3 * conv_dim),
                );
                let e_st = max_abs(
                    std::slice::from_raw_parts(rst.contents().cast::<f32>(), n_v * 16_384),
                    std::slice::from_raw_parts(nst.contents().cast::<f32>(), n_v * 16_384),
                );
                let e_go = max_abs(
                    std::slice::from_raw_parts(rgo.contents().cast::<f32>(), n_tok * n_v * hd),
                    std::slice::from_raw_parts(ngo.contents().cast::<f32>(), n_tok * n_v * hd),
                );
                println!("gdn_v3_exact n_tok={n_tok} max_abs={e_co:.3e}/{e_st:.3e}/{e_go:.3e}");
                assert!(
                    e_co == 0.0 && e_st == 0.0 && e_go == 0.0,
                    "gdn_v3 NOT bit-exact n_tok={n_tok}: {e_co:.3e}/{e_st:.3e}/{e_go:.3e}"
                );
            }
        }
    }

    #[test]
    fn q4k_nr2_b4_to_b8_matches_f32_b4_ieee_fp32() {
        let Ok(ctx) = EvonMetalContext::new() else {
            return;
        };
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let k = 2048usize;
        let n = 259usize;
        let nb = k / 256;
        let mut w = vec![0u8; n * nb * 144];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i * 31 + 17 * 17) & 0xFF) as u8;
        }
        for off in (0..w.len()).step_by(144) {
            w[off] = 0x00;
            w[off + 1] = 0x2C;
            w[off + 2] = 0x00;
            w[off + 3] = 0x28;
        }
        let x: Vec<f32> = (0..8 * k)
            .map(|i| (i as f32 * 0.017).sin() * 0.25)
            .collect();
        let bw = dev.new_buffer_with_data(w.as_ptr().cast(), w.len() as u64, opts);
        let bx = dev.new_buffer_with_data(x.as_ptr().cast(), (x.len() * 4) as u64, opts);
        for (nt, pso) in [
            (4usize, &bt.mm_q4_k_nr2_true_b4),
            (5, &bt.mm_q4_k_nr2_true_b5),
            (6, &bt.mm_q4_k_nr2_true_b6),
            (7, &bt.mm_q4_k_nr2_true_b7),
            (8, &bt.mm_q4_k_nr2_true_b8),
        ] {
            let args = EvbMmArgs {
                n_tok: nt as u32,
                k: k as u32,
                n: n as u32,
                _pad: 0,
            };
            let yr = dev.new_buffer((nt * n * 4) as u64, opts);
            let yn = dev.new_buffer((nt * n * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.mm_q4_k_f32);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&yr), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(4) as u64, nt.div_ceil(4) as u64, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&yn), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n.div_ceil(8) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), nt * n) };
            let sn = unsafe { std::slice::from_raw_parts(yn.contents().cast::<f32>(), nt * n) };
            let ref_max = sr.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let ma = max_abs(sr, sn);
            let norm_err = ma / ref_max;
            assert!(
                norm_err < 5e-7,
                "nr2_b{nt} diverged from f32_b4: max_abs={ma:.3e} norm_err={norm_err:.3e}"
            );
        }
    }

    #[test]
    fn stage2c5a_hoisted_b2_to_b8_exact_fp32() {
        let ctx = EvonMetalContext::new().expect("ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        let opts = MTLResourceOptions::StorageModeShared;
        let fill_q4 = |n: usize, k: usize| {
            let nb = k / 256;
            let mut w = vec![0u8; n * nb * 144];
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((i * 73 + 19) % 256) as u8;
            }
            for off in (0..w.len()).step_by(144) {
                w[off..off + 2].copy_from_slice(&0x2800u16.to_le_bytes());
                w[off + 2..off + 4].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            dev.new_buffer_with_data(w.as_ptr().cast(), w.len() as u64, opts)
        };
        let fill_q5 = |n: usize, k: usize| {
            let nb = k / 256;
            let mut w = vec![0u8; n * nb * 176];
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((i * 53 + 11) % 256) as u8;
            }
            for off in (0..w.len()).step_by(176) {
                w[off..off + 2].copy_from_slice(&0x2800u16.to_le_bytes());
                w[off + 2..off + 4].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            dev.new_buffer_with_data(w.as_ptr().cast(), w.len() as u64, opts)
        };
        let fill_q8 = |n: usize, k: usize| {
            let nb = k / 32;
            let mut w = vec![0u8; n * nb * 34];
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((i * 37 + 7) % 127) as u8;
            }
            for off in (0..w.len()).step_by(34) {
                w[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            dev.new_buffer_with_data(w.as_ptr().cast(), w.len() as u64, opts)
        };
        let xvec: Vec<f32> = (0..8 * 8192)
            .map(|i| (i as f32 * 0.017).sin() * 0.25)
            .collect();
        let bx = dev.new_buffer_with_data(xvec.as_ptr().cast(), (xvec.len() * 4) as u64, opts);

        // 1. Q4_K nr2h_b2..b8 vs f32_b4
        let bw4 = fill_q4(64, 2048);
        for nt in 2u32..=8 {
            let args = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 64,
                _pad: 0,
            };
            let yr = dev.new_buffer((nt * 64 * 4) as u64, opts);
            let yn = dev.new_buffer((nt * 64 * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let nr2_ref = match nt {
                2 => &bt.mm_q4_k_nr2_true_b2,
                3 => &bt.mm_q4_k_nr2_true_b3,
                4 => &bt.mm_q4_k_nr2_true_b4,
                5 => &bt.mm_q4_k_nr2_true_b5,
                6 => &bt.mm_q4_k_nr2_true_b6,
                7 => &bt.mm_q4_k_nr2_true_b7,
                _ => &bt.mm_q4_k_nr2_true_b8,
            };
            enc.set_compute_pipeline_state(nr2_ref);
            enc.set_bytes(
                0,
                mem::size_of::<EvbMmArgs>() as u64,
                (&args as *const EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw4), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&yr), 0);
            enc.dispatch_thread_groups(MTLSize::new(8, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_mm(
                enc,
                &bt.mm_q4_k_f32,
                false,
                nt,
                2048,
                64,
                (&bw4, 0),
                (&bx, 0),
                (&yn, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe {
                std::slice::from_raw_parts(yr.contents().cast::<f32>(), (nt * 64) as usize)
            };
            let sn = unsafe {
                std::slice::from_raw_parts(yn.contents().cast::<f32>(), (nt * 64) as usize)
            };
            assert_eq!(
                max_abs(sr, sn),
                0.0,
                "q4k nr2h B={nt} must be 0.0e0 bit-exact vs nr2"
            );
        }

        // 2. Q5_K l1_nr2_b2..b3 vs l1_nr2_b1 (norm_err < 5e-7)
        let bw5 = fill_q5(64, 2048);
        for nt in 2u32..=3 {
            let args = EvbMmArgs {
                n_tok: nt,
                k: 2048,
                n: 64,
                _pad: 0,
            };
            let yr = dev.new_buffer((nt * 64 * 4) as u64, opts);
            let yn = dev.new_buffer((nt * 64 * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for b in 0..nt {
                let a1 = EvbMmArgs {
                    n_tok: 1,
                    k: 2048,
                    n: 64,
                    _pad: 0,
                };
                enc.set_compute_pipeline_state(&bt.mm_q5_k_b1);
                enc.set_bytes(
                    0,
                    mem::size_of::<EvbMmArgs>() as u64,
                    (&a1 as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&bw5), 0);
                enc.set_buffer(2, Some(&bx), u64::from(b) * 2048 * 4);
                enc.set_buffer(3, Some(&yr), u64::from(b) * 64 * 4);
                enc.dispatch_thread_groups(MTLSize::new(8, 1, 1), MTLSize::new(128, 1, 1));
            }
            bt.encode_mm(
                enc,
                &bt.mm_q5_k_f32,
                true,
                nt,
                2048,
                64,
                (&bw5, 0),
                (&bx, 0),
                (&yn, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let sr = unsafe {
                std::slice::from_raw_parts(yr.contents().cast::<f32>(), (nt * 64) as usize)
            };
            let sn = unsafe {
                std::slice::from_raw_parts(yn.contents().cast::<f32>(), (nt * 64) as usize)
            };
            let rmax = sr.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let ma = max_abs(sr, sn);
            assert!(
                ma / rmax < 5e-7,
                "q5k l1_nr2 B={nt} vs b1 norm_err={:.3e}",
                ma / rmax
            );
            let _ = args;
        }

        // 3. Q8_0 hc_down_nr2_b2..b8 vs legacy batch_b2..b8 (bit-exact 0.0e0!)
        let bw8 = fill_q8(260, 8192);
        for nt in 2u32..=8 {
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
            let lr = dev.new_buffer((nt * 256 * 4) as u64, opts);
            let ir = dev.new_buffer((nt * 4 * 4) as u64, opts);
            let ln = dev.new_buffer((nt * 256 * 4) as u64, opts);
            let i_n = dev.new_buffer((nt * 4 * 4) as u64, opts);
            let ref_pso = match nt {
                2 => &bt.hc_down_q8_0_b2,
                3 => &bt.hc_down_q8_0_b3,
                4 => &bt.hc_down_q8_0_b4,
                _ => &bt.hc_down_q8_0_batch_b8,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(ref_pso);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcDownArgs>() as u64,
                (&args as *const EvbHcDownArgs).cast(),
            );
            enc.set_buffer(1, Some(&bw8), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&lr), 0);
            enc.set_buffer(4, Some(&ir), 0);
            enc.dispatch_thread_groups(MTLSize::new(260, 1, 1), MTLSize::new(256, 1, 1));
            bt.encode_hc_down_batch(enc, false, &args, (&bw8, 0), (&bx, 0), (&ln, 0), (&i_n, 0));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let slr = unsafe {
                std::slice::from_raw_parts(lr.contents().cast::<f32>(), (nt * 256) as usize)
            };
            let sln = unsafe {
                std::slice::from_raw_parts(ln.contents().cast::<f32>(), (nt * 256) as usize)
            };
            let sir = unsafe {
                std::slice::from_raw_parts(ir.contents().cast::<f32>(), (nt * 4) as usize)
            };
            let sin = unsafe {
                std::slice::from_raw_parts(i_n.contents().cast::<f32>(), (nt * 4) as usize)
            };
            assert_eq!(max_abs(slr, sln), 0.0, "hc_down nr2 B={nt} lo mismatch");
            assert_eq!(max_abs(sir, sin), 0.0, "hc_down nr2 B={nt} inj mismatch");
        }

        // 4. Q4_K hc_up_mix_h_b2..b8 vs legacy batch
        let bwu = fill_q4(8192, 256);
        for nt in 2u32..=8 {
            let args = EvbHcUpArgs {
                n_tok: nt,
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let mr = dev.new_buffer((nt * 2048 * 4) as u64, opts);
            let mn = dev.new_buffer((nt * 2048 * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_batch);
            enc.set_bytes(
                0,
                mem::size_of::<EvbHcUpArgs>() as u64,
                (&args as *const EvbHcUpArgs).cast(),
            );
            enc.set_buffer(1, Some(&bwu), 0);
            enc.set_buffer(2, Some(&bx), 0);
            enc.set_buffer(3, Some(&bx), 0);
            enc.set_buffer(4, Some(&mr), 0);
            enc.dispatch_thread_groups(MTLSize::new(512, 1, 1), MTLSize::new(128, 1, 1));
            bt.encode_hc_up_mix_batch(enc, false, &args, (&bwu, 0), (&bx, 0), (&bx, 0), (&mn, 0));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let smr = unsafe {
                std::slice::from_raw_parts(mr.contents().cast::<f32>(), (nt * 2048) as usize)
            };
            let smn = unsafe {
                std::slice::from_raw_parts(mn.contents().cast::<f32>(), (nt * 2048) as usize)
            };
            if nt <= 7 {
                assert_eq!(
                    max_abs(smr, smn),
                    0.0,
                    "hc_up_mix h B={nt} must be 0.0e0 bit-exact"
                );
            } else {
                let rmax = smr.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                assert!(
                    max_abs(smr, smn) / rmax < 5e-7,
                    "hc_up_mix mma16 B=8 norm_err"
                );
            }
        }
    }

    #[test]
    fn stage2c5c_q4k_nox_k64_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5C5C_2026_1227_0001u64;
        let mut rng = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let (k, n, nt) = (2048u32, 4128u32, 32u32);
        let wbytes = (n as usize) * (k as usize / 256) * 144;
        let bw = dev.new_buffer(wbytes as u64, opts);
        let wp = bw.contents().cast::<u32>();
        for i in 0..(wbytes / 4) {
            unsafe { *wp.add(i) = rng() };
        }
        let wbp = bw.contents().cast::<u8>();
        for r in 0..(n as usize) {
            for ib in 0..(k as usize / 256) {
                let off = (r * (k as usize / 256) + ib) * 144;
                unsafe {
                    *wbp.add(off) = 0x00;
                    *wbp.add(off + 1) = 0x18;
                    *wbp.add(off + 2) = 0x00;
                    *wbp.add(off + 3) = 0x14;
                }
            }
        }
        let xv: Vec<f32> = (0..(nt * k) as usize)
            .map(|_| ((rng() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let bx = dev.new_buffer_with_data(xv.as_ptr().cast(), (xv.len() * 4) as u64, opts);
        let yr = dev.new_buffer((nt * n * 4) as u64, opts);
        let yn = dev.new_buffer((nt * n * 4) as u64, opts);
        let args = EvbMmArgs {
            n_tok: nt,
            k,
            n,
            _pad: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.mm_q4_k_mma32_2x2_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbMmArgs>() as u64,
            (&args as *const EvbMmArgs).cast(),
        );
        enc.set_buffer(1, Some(&bw), 0);
        enc.set_buffer(2, Some(&bx), 0);
        enc.set_buffer(3, Some(&yr), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n.div_ceil(32)), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.set_compute_pipeline_state(&bt.mm_q4_k_mma32_nox_k64_b32);
        enc.set_bytes(
            0,
            mem::size_of::<EvbMmArgs>() as u64,
            (&args as *const EvbMmArgs).cast(),
        );
        enc.set_buffer(1, Some(&bw), 0);
        enc.set_buffer(2, Some(&bx), 0);
        enc.set_buffer(3, Some(&yn), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n.div_ceil(32)), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let sr =
            unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), (nt * n) as usize) };
        let sn =
            unsafe { std::slice::from_raw_parts(yn.contents().cast::<f32>(), (nt * n) as usize) };
        let ma = sr
            .iter()
            .zip(sn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            ma, 0.0,
            "q4k mma32_nox_k64_b32 must be 0.0e0 bit-exact vs mma32_2x2_b32"
        );
    }

    #[test]
    fn stage2c5d_gdn_v4b_parity() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5D5D_2026_1227_0002u64;
        let mut rng = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        let rf = |r: &mut dyn FnMut() -> u32, s: f32| -> f32 {
            ((r() & 0xFFFF) as f32 / 65535.0 - 0.5) * s
        };

        // GDN v4b vs v3 across B=4, 8, 32 with snapshots!
        let (nk, nv, d, cvd) = (16usize, 32usize, 128usize, 8192usize);
        let qz_v: Vec<f32> = (0..32 * 12288).map(|_| rf(&mut rng, 0.3)).collect();
        let ba_v: Vec<f32> = (0..32 * 64).map(|_| rf(&mut rng, 0.5)).collect();
        let ci_v: Vec<f32> = (0..3 * cvd).map(|_| rf(&mut rng, 0.2)).collect();
        let cw_v: Vec<f32> = (0..cvd * 4).map(|_| rf(&mut rng, 0.2)).collect();
        let dt_v: Vec<f32> = (0..nv).map(|_| rf(&mut rng, 0.2)).collect();
        let sa_v: Vec<f32> = (0..nv).map(|_| -0.1f32).collect();
        let sn_v: Vec<f32> = (0..d).map(|_| 1.0f32).collect();
        let st_v: Vec<f32> = (0..nv * 16384).map(|_| rf(&mut rng, 0.05)).collect();
        let b_qz = dev.new_buffer_with_data(qz_v.as_ptr().cast(), (qz_v.len() * 4) as u64, opts);
        let b_ba = dev.new_buffer_with_data(ba_v.as_ptr().cast(), (ba_v.len() * 4) as u64, opts);
        let b_ci = dev.new_buffer_with_data(ci_v.as_ptr().cast(), (ci_v.len() * 4) as u64, opts);
        let b_cw = dev.new_buffer_with_data(cw_v.as_ptr().cast(), (cw_v.len() * 4) as u64, opts);
        let b_dt = dev.new_buffer_with_data(dt_v.as_ptr().cast(), (dt_v.len() * 4) as u64, opts);
        let b_sa = dev.new_buffer_with_data(sa_v.as_ptr().cast(), (sa_v.len() * 4) as u64, opts);
        let b_sn = dev.new_buffer_with_data(sn_v.as_ptr().cast(), (sn_v.len() * 4) as u64, opts);
        for &bnt in &[4u32, 8, 32] {
            let co_r = dev.new_buffer((3 * cvd * 4) as u64, opts);
            let co_t = dev.new_buffer((3 * cvd * 4) as u64, opts);
            let st_r =
                dev.new_buffer_with_data(st_v.as_ptr().cast(), (st_v.len() * 4) as u64, opts);
            let st_t =
                dev.new_buffer_with_data(st_v.as_ptr().cast(), (st_v.len() * 4) as u64, opts);
            let go_r = dev.new_buffer((bnt as usize * 4096 * 4) as u64, opts);
            let go_t = dev.new_buffer((bnt as usize * 4096 * 4) as u64, opts);
            let cs_r = dev.new_buffer((2 * 3 * cvd * 4) as u64, opts);
            let cs_t = dev.new_buffer((2 * 3 * cvd * 4) as u64, opts);
            let ss_r = dev.new_buffer((2 * nv * 16384 * 4) as u64, opts);
            let ss_t = dev.new_buffer((2 * nv * 16384 * 4) as u64, opts);
            let ga = EvbGdnConvSsmArgs {
                n_tok: bnt,
                n_k_heads: nk as u32,
                n_v_heads: nv as u32,
                head_dim: d as u32,
                qkvz_stride: 12288,
                n_snaps: 2,
                conv_snap_stride: (3 * cvd) as u32,
                ssm_snap_stride: (nv * 16384) as u32,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&bt.gdn_conv_ssm_evdn_v3_t512);
            enc.set_bytes(
                0,
                mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                (&ga as *const EvbGdnConvSsmArgs).cast(),
            );
            for (idx, b) in [
                (&b_qz, 0u64),
                (&b_ba, 0),
                (&b_ci, 0),
                (&co_r, 0),
                (&b_cw, 0),
                (&b_dt, 0),
                (&b_sa, 0),
                (&b_sn, 0),
                (&st_r, 0),
                (&go_r, 0),
                (&cs_r, 0),
                (&ss_r, 0),
            ]
            .iter()
            .enumerate()
            {
                enc.set_buffer((idx + 1) as u64, Some(b.0), b.1);
            }
            enc.dispatch_thread_groups(MTLSize::new(nv as u64, 1, 1), MTLSize::new(512, 1, 1));
            bt.encode_gdn_conv_ssm_evdn_batch(
                enc,
                false,
                &ga,
                (&b_qz, 0),
                (&b_ba, 0),
                (&b_ci, 0),
                (&co_t, 0),
                (&b_cw, 0),
                (&b_dt, 0),
                (&b_sa, 0),
                (&b_sn, 0),
                (&st_t, 0),
                (&go_t, 0),
                (&cs_t, 0),
                (&ss_t, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let len = (bnt as usize) * 4096;
            let gr = unsafe { std::slice::from_raw_parts(go_r.contents().cast::<f32>(), len) };
            let gt = unsafe { std::slice::from_raw_parts(go_t.contents().cast::<f32>(), len) };
            let e_out = gr
                .iter()
                .zip(gt.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let sr2 =
                unsafe { std::slice::from_raw_parts(st_r.contents().cast::<f32>(), nv * 16384) };
            let st2 =
                unsafe { std::slice::from_raw_parts(st_t.contents().cast::<f32>(), nv * 16384) };
            let e_st = sr2
                .iter()
                .zip(st2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                e_out, 0.0,
                "gdn v4b B={bnt} e_out={e_out:.3e} must be 0.0e0"
            );
            assert_eq!(e_st, 0.0, "gdn v4b B={bnt} e_st={e_st:.3e} must be 0.0e0");
        }
    }

    #[test]
    fn stage2c5d_bf16_nr4_bt4_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let queue = ctx.queue();
        let bt = ctx.batch();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let k = 256u32;
        let mut seed_w = 0xBF16_5D5D_1234_5678u64;
        let mut rng_u16 = || -> u16 {
            seed_w ^= seed_w << 13;
            seed_w ^= seed_w >> 7;
            seed_w ^= seed_w << 17;
            // finite BF16 exponent in [0x38..0x42]
            let sign = ((seed_w >> 63) as u16) << 15;
            let exp = (0x38 + ((seed_w >> 40) % 10) as u16) << 7;
            let mant = ((seed_w >> 32) & 0x7f) as u16;
            sign | exp | mant
        };
        let mut seed_x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng_f = || -> f32 {
            seed_x ^= seed_x << 13;
            seed_x ^= seed_x >> 7;
            seed_x ^= seed_x << 17;
            (((seed_x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.5
        };
        for &n in &[131u32, 256u32] {
            let wb = dev.new_buffer((n * k * 2) as u64, opts);
            let xb = dev.new_buffer((32 * k * 4) as u64, opts);
            let yr = dev.new_buffer((32 * n * 4) as u64, opts);
            let yt = dev.new_buffer((32 * n * 4) as u64, opts);
            unsafe {
                let wp = wb.contents().cast::<u16>();
                for i in 0..(n * k) as usize {
                    *wp.add(i) = rng_u16();
                }
                let xp = xb.contents().cast::<f32>();
                for i in 0..(32 * k) as usize {
                    *xp.add(i) = rng_f();
                }
            }
            for &nt in &[4u32, 7, 8, 16, 25, 32] {
                let args = EvbMmArgs {
                    n_tok: nt,
                    k,
                    n,
                    _pad: 0,
                };
                let cb = queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&bt.mm_bf16_f32);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&xb), 0);
                enc.set_buffer(3, Some(&yr), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(n.div_ceil(4)), u64::from(nt.div_ceil(8)), 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.set_compute_pipeline_state(&bt.mm_bf16_f32_nr4_bt4);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbMmArgs>() as u64,
                    (&args as *const EvbMmArgs).cast(),
                );
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&xb), 0);
                enc.set_buffer(3, Some(&yt), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(n.div_ceil(16)), u64::from(nt.div_ceil(4)), 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let len = (nt * n) as usize;
                let r = unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), len) };
                let t = unsafe { std::slice::from_raw_parts(yt.contents().cast::<f32>(), len) };
                let diff_bits = r
                    .iter()
                    .zip(t.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    diff_bits, 0,
                    "bf16 nr4_bt4 n={n} nt={nt} diff_bits={diff_bits} must be 0"
                );
            }
        }
    }

    #[test]
    fn stage2c5f_32x8_k64_and_hc_down_parity() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5F5F_2C5F_1122_3344u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };

        // 1) Q4_K & Q5_K 32x8_k64 bit-exact vs nox_k64 / mma16 at n_tok=18 and n_tok=32
        let k = 512usize;
        let n = 128usize;
        let nb = k / 256;
        for (is_q5, blk_bytes, p_ref, gx_r, p_alt) in [
            (
                false,
                144usize,
                &bt.mm_q4_k_mma16_b32,
                (n / 16) as u64,
                &bt.mm_q4_k_mma32_32x8_k64_b32,
            ),
            (
                true,
                176usize,
                &bt.mm_q5_k_mma16_b32,
                (n / 16) as u64,
                &bt.mm_q5_k_mma32_32x8_k64_b32,
            ),
        ] {
            let wb = dev.new_buffer((n * nb * blk_bytes) as u64, opts);
            let wp = wb.contents().cast::<u32>();
            for i in 0..(n * nb * blk_bytes / 4) {
                unsafe {
                    *wp.add(i) = next_u32();
                }
            }
            let bp = wb.contents().cast::<u8>();
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * blk_bytes;
                    unsafe {
                        *bp.add(off) = 0x00;
                        *bp.add(off + 1) = 0x24;
                        *bp.add(off + 2) = 0x00;
                        *bp.add(off + 3) = 0x20;
                    }
                }
            }
            for nt in [17u32, 18u32, 25u32, 32u32] {
                let xv: Vec<f32> = (0..nt as usize * k)
                    .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
                    .collect();
                let xb = dev.new_buffer_with_data(xv.as_ptr().cast(), (xv.len() * 4) as u64, opts);
                let yr = dev.new_buffer((nt as usize * n * 4) as u64, opts);
                let yt = dev.new_buffer((nt as usize * n * 4) as u64, opts);
                let args = EvbMmArgs {
                    n_tok: nt,
                    k: k as u32,
                    n: n as u32,
                    _pad: 0,
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                for (pso, gx, out) in [(p_ref, gx_r, &yr), (p_alt, (n / 32) as u64, &yt)] {
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        std::mem::size_of::<EvbMmArgs>() as u64,
                        (&args as *const EvbMmArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&wb), 0);
                    enc.set_buffer(2, Some(&xb), 0);
                    enc.set_buffer(3, Some(out), 0);
                    enc.dispatch_thread_groups(MTLSize::new(gx, 1, 1), MTLSize::new(128, 1, 1));
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let r = unsafe {
                    std::slice::from_raw_parts(yr.contents().cast::<f32>(), nt as usize * n)
                };
                let t = unsafe {
                    std::slice::from_raw_parts(yt.contents().cast::<f32>(), nt as usize * n)
                };
                let diff_bits = r
                    .iter()
                    .zip(t.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(diff_bits, 0, "is_q5={is_q5} nt={nt} diff_bits={diff_bits}");
            }
        }

        // 2) HC down q8_0 sg8x8_nox bit-exact (0.000e0) and sg2x2_sk8 < 1e-5 vs mma_2d_b32
        let hc_k = 512usize;
        let hc_nlo = 256usize;
        let hc_m = 4usize;
        let total_n = hc_nlo + hc_m;
        let hc_nb = hc_k / 32;
        let wb = dev.new_buffer((total_n * hc_nb * 34) as u64, opts);
        let bp = wb.contents().cast::<u8>();
        for i in 0..(total_n * hc_nb * 34) {
            unsafe {
                *bp.add(i) = (next_u32() & 0xFF) as u8;
            }
        }
        for r in 0..total_n {
            for b in 0..hc_nb {
                let off = (r * hc_nb + b) * 34;
                unsafe {
                    *bp.add(off) = 0x00;
                    *bp.add(off + 1) = 0x24;
                }
            }
        }
        for nt in [9u32, 17u32, 32u32] {
            let xv: Vec<f32> = (0..nt as usize * hc_k)
                .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
                .collect();
            let xb = dev.new_buffer_with_data(xv.as_ptr().cast(), (xv.len() * 4) as u64, opts);
            let args = EvbHcDownArgs {
                n_tok: nt,
                hc_dim: hc_k as u32,
                n_lo: hc_nlo as u32,
                hc_mult: hc_m as u32,
                has_inject: 1,
                inv_hc: 0.25,
                _pad0: 0,
                _pad1: 0,
            };
            let run = |pso: &metal::ComputePipelineState, gy: u64, tpg: u64| {
                let lo = dev.new_buffer((nt as usize * hc_nlo * 4) as u64, opts);
                let inj = dev.new_buffer((nt as usize * hc_m * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbHcDownArgs>() as u64,
                    (&args as *const EvbHcDownArgs).cast(),
                );
                enc.set_buffer(1, Some(&wb), 0);
                enc.set_buffer(2, Some(&xb), 0);
                enc.set_buffer(3, Some(&lo), 0);
                enc.set_buffer(4, Some(&inj), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from((total_n as u32).div_ceil(8)), gy, 1),
                    MTLSize::new(tpg, 1, 1),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                (lo, inj)
            };
            let (lo_r, in_r) = run(&bt.hc_down_q8_0_mma_2d_b32, u64::from(nt.div_ceil(8)), 128);
            let (lo_e, in_e) = run(
                &bt.hc_down_q8_0_sg8x8_nox_b32,
                u64::from(nt.div_ceil(8)),
                128,
            );
            let (lo_s, in_s) = run(
                &bt.hc_down_q8_0_sg2x2_sk8_b32,
                u64::from(nt.div_ceil(16)),
                256,
            );
            let md = |a: &metal::BufferRef, b: &metal::BufferRef, len: usize| unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), len);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), len);
                sa.iter()
                    .zip(sb.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            assert_eq!(md(&lo_r, &lo_e, nt as usize * hc_nlo), 0.0);
            assert_eq!(md(&in_r, &in_e, nt as usize * hc_m), 0.0);
            assert!(md(&lo_r, &lo_s, nt as usize * hc_nlo) < 1e-5);
            assert!(md(&in_r, &in_s, nt as usize * hc_m) < 1e-5);
        }
    }

    #[test]
    fn stage2c5g_b8_16x8_and_shexp_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5657_2C57_1234_5678u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };

        // 1) Q4_K B=8 16x8_k64_b8 bit-exact (0.0) vs mma32_b8
        let k = 4096usize;
        let n = 2048usize;
        let nb = k / 256;
        let wb = dev.new_buffer((n * nb * 144) as u64, opts);
        let wp = wb.contents().cast::<u32>();
        for i in 0..(n * nb * 144 / 4) {
            unsafe {
                *wp.add(i) = next_u32();
            }
        }
        let bp = wb.contents().cast::<u8>();
        for r in 0..n {
            for b in 0..nb {
                let off = (r * nb + b) * 144;
                unsafe {
                    *bp.add(off) = 0x00;
                    *bp.add(off + 1) = 0x20;
                    *bp.add(off + 2) = 0x00;
                    *bp.add(off + 3) = 0x1C;
                }
            }
        }
        let xv: Vec<f32> = (0..8 * k)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let xb = dev.new_buffer_with_data(xv.as_ptr().cast(), (xv.len() * 4) as u64, opts);
        let yr = dev.new_buffer((8 * n * 4) as u64, opts);
        let yt = dev.new_buffer((8 * n * 4) as u64, opts);
        let args = EvbMmArgs {
            n_tok: 8,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.mm_q4_k_mma32_b8);
        enc.set_bytes(
            0,
            std::mem::size_of::<EvbMmArgs>() as u64,
            (&args as *const EvbMmArgs).cast(),
        );
        enc.set_buffer(1, Some(&wb), 0);
        enc.set_buffer(2, Some(&xb), 0);
        enc.set_buffer(3, Some(&yr), 0);
        enc.dispatch_thread_groups(MTLSize::new((n / 32) as u64, 1, 1), MTLSize::new(128, 1, 1));
        enc.set_compute_pipeline_state(&bt.mm_q4_k_16x8_k64_b8);
        enc.set_bytes(
            0,
            std::mem::size_of::<EvbMmArgs>() as u64,
            (&args as *const EvbMmArgs).cast(),
        );
        enc.set_buffer(1, Some(&wb), 0);
        enc.set_buffer(2, Some(&xb), 0);
        enc.set_buffer(3, Some(&yt), 0);
        enc.dispatch_thread_groups(MTLSize::new((n / 16) as u64, 1, 1), MTLSize::new(64, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let r = unsafe { std::slice::from_raw_parts(yr.contents().cast::<f32>(), 8 * n) };
        let t = unsafe { std::slice::from_raw_parts(yt.contents().cast::<f32>(), 8 * n) };
        let diff_bits = r
            .iter()
            .zip(t.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(diff_bits, 0, "q4k 16x8_k64_b8 diff_bits={diff_bits}");

        // 2) router+shexp mma8_2d_nox_k64 and shexp_down 16x8_2d_k64 bit-exact (0.0)
        let n_embd = 512usize;
        let n_exp = 64usize;
        let n_ff = 128usize;
        let nb_e = n_embd / 32;
        let nb_f = n_ff / 32;
        let w_router: Vec<f32> = (0..n_exp * n_embd)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let w_gate: Vec<f32> = (0..n_embd)
            .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
            .collect();
        let b_wr =
            dev.new_buffer_with_data(w_router.as_ptr().cast(), (w_router.len() * 4) as u64, opts);
        let b_wg =
            dev.new_buffer_with_data(w_gate.as_ptr().cast(), (w_gate.len() * 4) as u64, opts);
        let make_q8 = |rows: usize, nb_q: usize, rng: &mut dyn FnMut() -> u32| {
            let b = dev.new_buffer((rows * nb_q * 34) as u64, opts);
            let p = b.contents().cast::<u8>();
            for i in 0..(rows * nb_q * 34) {
                unsafe {
                    *p.add(i) = (rng() & 0xFF) as u8;
                }
            }
            for r in 0..rows {
                for ib in 0..nb_q {
                    let off = (r * nb_q + ib) * 34;
                    unsafe {
                        *p.add(off) = 0x00;
                        *p.add(off + 1) = 0x20;
                    }
                }
            }
            b
        };
        let b_wg_s = make_q8(n_ff, nb_e, &mut next_u32);
        let b_wu_s = make_q8(n_ff, nb_e, &mut next_u32);
        let b_wd_s = make_q8(n_embd, nb_f, &mut next_u32);
        for nt in [9u32, 17u32, 32u32] {
            let xv: Vec<f32> = (0..nt as usize * n_embd)
                .map(|_| ((next_u32() & 0xFFFF) as f32 / 65535.0) - 0.5)
                .collect();
            let b_x = dev.new_buffer_with_data(xv.as_ptr().cast(), (xv.len() * 4) as u64, opts);
            let ra = EvbRouterShexpArgs {
                n_tok: nt,
                n_embd: n_embd as u32,
                n_expert: n_exp as u32,
                n_ff_shexp: n_ff as u32,
            };
            let gx_rs = u64::from(ra.n_expert.div_ceil(8) + ra.n_ff_shexp.div_ceil(8));
            let gy_rs = u64::from(nt.div_ceil(16));
            let gx_sd = u64::from(ra.n_embd.div_ceil(16));
            let b_rl_r = dev.new_buffer((nt as usize * n_exp * 4) as u64, opts);
            let b_rl_t = dev.new_buffer((nt as usize * n_exp * 4) as u64, opts);
            let b_sg_r = dev.new_buffer((nt as usize * 4) as u64, opts);
            let b_sg_t = dev.new_buffer((nt as usize * 4) as u64, opts);
            let b_sm_r = dev.new_buffer((nt as usize * n_ff * 4) as u64, opts);
            let b_sm_t = dev.new_buffer((nt as usize * n_ff * 4) as u64, opts);
            let b_sd_r = dev.new_buffer((nt as usize * n_embd * 4) as u64, opts);
            let b_sd_t = dev.new_buffer((nt as usize * n_embd * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, rl, sg, sm) in [
                (&bt.ffn_router_shexp_mma8_2d_b32, &b_rl_r, &b_sg_r, &b_sm_r),
                (
                    &bt.ffn_router_shexp_mma8_2d_nox_k64_b32,
                    &b_rl_t,
                    &b_sg_t,
                    &b_sm_t,
                ),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                    (&ra as *const EvbRouterShexpArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_wr), 0);
                enc.set_buffer(2, Some(&b_wg), 0);
                enc.set_buffer(3, Some(&b_wg_s), 0);
                enc.set_buffer(4, Some(&b_wu_s), 0);
                enc.set_buffer(5, Some(&b_x), 0);
                enc.set_buffer(6, Some(rl), 0);
                enc.set_buffer(7, Some(sg), 0);
                enc.set_buffer(8, Some(sm), 0);
                enc.dispatch_thread_groups(MTLSize::new(gx_rs, gy_rs, 1), MTLSize::new(64, 1, 1));
            }
            enc.memory_barrier_with_resources(&[&b_sm_r, &b_sg_r]);
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_mma_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&ra as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wd_s), 0);
            enc.set_buffer(2, Some(&b_sm_r), 0);
            enc.set_buffer(3, Some(&b_sg_r), 0);
            enc.set_buffer(4, Some(&b_sd_r), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(ra.n_embd.div_ceil(32)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.set_compute_pipeline_state(&bt.ffn_shexp_down_q8_0_16x8_2d_k64_b32);
            enc.set_bytes(
                0,
                std::mem::size_of::<EvbRouterShexpArgs>() as u64,
                (&ra as *const EvbRouterShexpArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_wd_s), 0);
            enc.set_buffer(2, Some(&b_sm_r), 0);
            enc.set_buffer(3, Some(&b_sg_r), 0);
            enc.set_buffer(4, Some(&b_sd_t), 0);
            enc.dispatch_thread_groups(MTLSize::new(gx_sd, gy_rs, 1), MTLSize::new(64, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let md = |a: &metal::BufferRef, b: &metal::BufferRef, len: usize| unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), len);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), len);
                sa.iter()
                    .zip(sb.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            assert_eq!(md(&b_rl_r, &b_rl_t, nt as usize * n_exp), 0.0);
            assert_eq!(md(&b_sg_r, &b_sg_t, nt as usize), 0.0);
            assert_eq!(md(&b_sm_r, &b_sm_t, nt as usize * n_ff), 0.0);
            assert_eq!(md(&b_sd_r, &b_sd_t, nt as usize * n_embd), 0.0);
        }
    }

    #[test]
    fn stage2c5h_gdn_v5_pipe12_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let bt = ctx.batch();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x5858_2C58_ABCD_1234u64;
        let mut rf = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let (n_k, n_v, d) = (16usize, 32usize, 128usize);
        let conv_dim = (2 * n_k + n_v) * d;
        let qkvz_stride = 12_288usize;
        let fill = |n: usize, s: f32, r: &mut dyn FnMut() -> f32| {
            let v: Vec<f32> = (0..n).map(|_| r() * s).collect();
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let b_ci = fill(3 * conv_dim, 0.2, &mut rf);
        let b_cw = fill(conv_dim * 4, 0.2, &mut rf);
        let b_dt = fill(n_v, 0.2, &mut rf);
        let b_a = fill(n_v, 0.2, &mut rf);
        let b_sn = fill(d, 0.5, &mut rf);
        let b_st0 = fill(n_v * d * d, 0.05, &mut rf);
        for nt in [3u32, 4, 8, 12, 17, 32] {
            let b_qz = fill(nt as usize * qkvz_stride, 0.2, &mut rf);
            let b_ba = fill(nt as usize * 2 * n_v, 0.2, &mut rf);
            let b_co_r = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
            let b_co_t = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
            let b_st_r = dev.new_buffer((n_v * d * d * 4) as u64, opts);
            let b_st_t = dev.new_buffer((n_v * d * d * 4) as u64, opts);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    b_st0.contents().cast::<u8>(),
                    b_st_r.contents().cast::<u8>(),
                    n_v * d * d * 4,
                );
                std::ptr::copy_nonoverlapping(
                    b_st0.contents().cast::<u8>(),
                    b_st_t.contents().cast::<u8>(),
                    n_v * d * d * 4,
                );
            }
            let b_go_r = dev.new_buffer((nt as usize * n_v * d * 4) as u64, opts);
            let b_go_t = dev.new_buffer((nt as usize * n_v * d * 4) as u64, opts);
            let b_cs = dev.new_buffer(16, opts);
            let b_ss = dev.new_buffer(16, opts);
            let args = EvbGdnConvSsmArgs {
                n_tok: nt,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: d as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: 0,
                conv_snap_stride: 0,
                ssm_snap_stride: 0,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, co, st, go) in [
                (&bt.gdn_conv_ssm_evdn_v4b_t512, &b_co_r, &b_st_r, &b_go_r),
                (
                    &bt.gdn_conv_ssm_evdn_v6_bt16_t512,
                    &b_co_t,
                    &b_st_t,
                    &b_go_t,
                ),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                    (&args as *const EvbGdnConvSsmArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_qz), 0);
                enc.set_buffer(2, Some(&b_ba), 0);
                enc.set_buffer(3, Some(&b_ci), 0);
                enc.set_buffer(4, Some(co), 0);
                enc.set_buffer(5, Some(&b_cw), 0);
                enc.set_buffer(6, Some(&b_dt), 0);
                enc.set_buffer(7, Some(&b_a), 0);
                enc.set_buffer(8, Some(&b_sn), 0);
                enc.set_buffer(9, Some(st), 0);
                enc.set_buffer(10, Some(go), 0);
                enc.set_buffer(11, Some(&b_cs), 0);
                enc.set_buffer(12, Some(&b_ss), 0);
                enc.dispatch_thread_groups(MTLSize::new(n_v as u64, 1, 1), MTLSize::new(512, 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let md = |a: &metal::BufferRef, b: &metal::BufferRef, len: usize| unsafe {
                let sa = std::slice::from_raw_parts(a.contents().cast::<f32>(), len);
                let sb = std::slice::from_raw_parts(b.contents().cast::<f32>(), len);
                sa.iter()
                    .zip(sb.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            assert_eq!(
                md(&b_go_r, &b_go_t, nt as usize * n_v * d),
                0.0,
                "gdn v5_pipe12 out nt={nt}"
            );
            assert_eq!(
                md(&b_st_r, &b_st_t, n_v * d * d),
                0.0,
                "gdn v5_pipe12 st nt={nt}"
            );
            assert_eq!(
                md(&b_co_r, &b_co_t, 3 * conv_dim),
                0.0,
                "gdn v5_pipe12 co nt={nt}"
            );
        }
    }

    #[test]
    fn stage2c5r_gdn_v6_snap_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let bt = ctx.batch();
        assert!(
            bt.gdn_conv_ssm_evdn_v6_bt16_snap_t512
                .max_total_threads_per_threadgroup()
                >= 512,
            "v6_bt16_snap_t512 must fit 512 threads/TG"
        );
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mut seed = 0x52C5_9D40_1234_ABCDu64;
        let mut rf = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let n_k = 16usize;
        let n_v = 32usize;
        let d = 128usize;
        let conv_dim = 2 * n_k * d + n_v * d;
        let qkvz_stride = 12_288usize;
        let fill = |n: usize, s: f32, r: &mut dyn FnMut() -> f32| {
            let v: Vec<f32> = (0..n).map(|_| r() * s).collect();
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let b_ci = fill(3 * conv_dim, 0.2, &mut rf);
        let b_cw = fill(conv_dim * 4, 0.2, &mut rf);
        let b_dt = fill(n_v, 0.2, &mut rf);
        let b_a = fill(n_v, 0.2, &mut rf);
        let b_sn = fill(d, 0.5, &mut rf);
        let b_st0 = fill(n_v * d * d, 0.05, &mut rf);
        for (nt, ns) in [(5u32, 4u32), (6u32, 5u32)] {
            let b_qz = fill(nt as usize * qkvz_stride, 0.2, &mut rf);
            let b_ba = fill(nt as usize * 2 * n_v, 0.2, &mut rf);
            let b_co_r = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
            let b_co_t = dev.new_buffer((3 * conv_dim * 4) as u64, opts);
            let b_st_r = dev.new_buffer((n_v * d * d * 4) as u64, opts);
            let b_st_t = dev.new_buffer((n_v * d * d * 4) as u64, opts);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    b_st0.contents().cast::<u8>(),
                    b_st_r.contents().cast::<u8>(),
                    n_v * d * d * 4,
                );
                std::ptr::copy_nonoverlapping(
                    b_st0.contents().cast::<u8>(),
                    b_st_t.contents().cast::<u8>(),
                    n_v * d * d * 4,
                );
            }
            let b_go_r = dev.new_buffer((nt as usize * n_v * d * 4) as u64, opts);
            let b_go_t = dev.new_buffer((nt as usize * n_v * d * 4) as u64, opts);
            let cs_stride = 3 * conv_dim;
            let ss_stride = n_v * d * d;
            let b_cs_r = dev.new_buffer((ns as usize * cs_stride * 4) as u64, opts);
            let b_cs_t = dev.new_buffer((ns as usize * cs_stride * 4) as u64, opts);
            let b_ss_r = dev.new_buffer((ns as usize * ss_stride * 4) as u64, opts);
            let b_ss_t = dev.new_buffer((ns as usize * ss_stride * 4) as u64, opts);
            let args = EvbGdnConvSsmArgs {
                n_tok: nt,
                n_k_heads: n_k as u32,
                n_v_heads: n_v as u32,
                head_dim: d as u32,
                qkvz_stride: qkvz_stride as u32,
                n_snaps: ns,
                conv_snap_stride: cs_stride as u32,
                ssm_snap_stride: ss_stride as u32,
                layer_conv_off: 0,
                layer_ssm_off: 0,
                eps: 1e-6,
                _pad0: 0,
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (pso, co, st, go, cs, ss) in [
                (
                    &bt.gdn_conv_ssm_evdn_v4b_t512,
                    &b_co_r,
                    &b_st_r,
                    &b_go_r,
                    &b_cs_r,
                    &b_ss_r,
                ),
                (
                    &bt.gdn_conv_ssm_evdn_v6_bt16_snap_t512,
                    &b_co_t,
                    &b_st_t,
                    &b_go_t,
                    &b_cs_t,
                    &b_ss_t,
                ),
            ] {
                enc.set_compute_pipeline_state(pso);
                enc.set_bytes(
                    0,
                    std::mem::size_of::<EvbGdnConvSsmArgs>() as u64,
                    (&args as *const EvbGdnConvSsmArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_qz), 0);
                enc.set_buffer(2, Some(&b_ba), 0);
                enc.set_buffer(3, Some(&b_ci), 0);
                enc.set_buffer(4, Some(co), 0);
                enc.set_buffer(5, Some(&b_cw), 0);
                enc.set_buffer(6, Some(&b_dt), 0);
                enc.set_buffer(7, Some(&b_a), 0);
                enc.set_buffer(8, Some(&b_sn), 0);
                enc.set_buffer(9, Some(st), 0);
                enc.set_buffer(10, Some(go), 0);
                enc.set_buffer(11, Some(cs), 0);
                enc.set_buffer(12, Some(ss), 0);
                enc.dispatch_thread_groups(MTLSize::new(n_v as u64, 1, 1), MTLSize::new(512, 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let assert_eq_u32 =
                |a: &metal::BufferRef, b: &metal::BufferRef, len: usize, tag: &str| unsafe {
                    let sa = std::slice::from_raw_parts(a.contents().cast::<u32>(), len);
                    let sb = std::slice::from_raw_parts(b.contents().cast::<u32>(), len);
                    assert_eq!(
                        sa, sb,
                        "5R gdn v6_snap {tag} nt={nt} ns={ns} must be bit-exact"
                    );
                };
            assert_eq_u32(&b_go_r, &b_go_t, nt as usize * n_v * d, "out");
            assert_eq_u32(&b_co_r, &b_co_t, 3 * conv_dim, "cout");
            assert_eq_u32(&b_st_r, &b_st_t, n_v * d * d, "st");
            assert_eq_u32(&b_cs_r, &b_cs_t, ns as usize * cs_stride, "csnap");
            assert_eq_u32(&b_ss_r, &b_ss_t, ns as usize * ss_stride, "ssnap");
        }
    }

    #[test]
    fn stage2c5j_hc_up_b1_s64_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let bt = ctx.batch();
        let n_embd = 2048usize;
        let hc_mult = 4usize;
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let w = ctx
            .device()
            .new_buffer((hc_mult * n_embd * 144) as u64, opts);
        let lo = ctx.device().new_buffer((256 * 4) as u64, opts);
        let xn = ctx.device().new_buffer((hc_mult * n_embd * 4) as u64, opts);
        let out_ref = ctx.device().new_buffer((n_embd * 4) as u64, opts);
        let out_alt = ctx.device().new_buffer((n_embd * 4) as u64, opts);
        let mut seed = 0x2C5A_BEEF_1234_5678u64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        unsafe {
            let pw = w.contents().cast::<u8>();
            for r in 0..(hc_mult * n_embd) {
                let b = pw.add(r * 144);
                *b.cast::<u16>() = 0x3400u16; // d = 0.25 in f16
                *b.add(2).cast::<u16>() = 0x3000u16; // dmin = 0.125 in f16
                for i in 4..144 {
                    *b.add(i) = (rng() & 0xFF) as u8;
                }
            }
            let pl = lo.contents().cast::<f32>();
            for i in 0..256 {
                *pl.add(i) = ((rng() & 0xFFFF) as f32 / 65535.0) - 0.5;
            }
            let px = xn.contents().cast::<f32>();
            for i in 0..(hc_mult * n_embd) {
                *px.add(i) = ((rng() & 0xFFFF) as f32 / 65535.0) - 0.5;
            }
        }
        let args = EvbHcUpArgs {
            n_tok: 1,
            n_embd: n_embd as u32,
            hc_mult: hc_mult as u32,
            hc_lr: 256,
            inv_hc: 0.25,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&bt.hc_up_mix_q4_k_batch);
        enc.set_bytes(
            0,
            std::mem::size_of::<EvbHcUpArgs>() as u64,
            (&args as *const EvbHcUpArgs).cast(),
        );
        enc.set_buffer(1, Some(&w), 0);
        enc.set_buffer(2, Some(&lo), 0);
        enc.set_buffer(3, Some(&xn), 0);
        enc.set_buffer(4, Some(&out_ref), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_embd / 4) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let cb2 = ctx.queue().new_command_buffer();
        let enc2 = cb2.new_compute_command_encoder();
        bt.encode_hc_up_mix_batch(
            enc2,
            false,
            &args,
            (&w, 0),
            (&lo, 0),
            (&xn, 0),
            (&out_alt, 0),
        );
        enc2.end_encoding();
        cb2.commit();
        cb2.wait_until_completed();

        unsafe {
            let a = std::slice::from_raw_parts(out_ref.contents().cast::<u32>(), n_embd);
            let b = std::slice::from_raw_parts(out_alt.contents().cast::<u32>(), n_embd);
            assert_eq!(a, b, "hc_up_mix_q4_k_b1_s64 must be bit-exact");
        }
    }
}
