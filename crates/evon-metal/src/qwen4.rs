//! Wave 10 Stage 2C-1: Pure Rust + Metal Qwen4-35B-A3B (`qwen4exp`) QSA, Engram PLE,
//! `IQ4_NL` token embedding, `output_hc` collapse, and complete 40-layer forward pass engine.

#[cfg(target_os = "macos")]
use std::mem;

#[cfg(target_os = "macos")]
use evon_core::QsaKvMode;
#[cfg(target_os = "macos")]
use metal::{
    Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef,
    Library, MTLResourceOptions, MTLSize,
};

#[cfg(target_os = "macos")]
use crate::{
    moe::{
        moe_scratch_layout, MoeDownMergeArgs, MoeGateUpArgs, PersistentLayerStepArgs,
        PersistentMoeLayerDesc, PHASE_ATTN_POST_AND_FFN, PHASE_ATTN_PRE_ONLY, PHASE_FULL_LAYER,
    },
    EvonMetalContext, MetalError,
};

/// Embedded Metal 3.2 source for QSA attention, Engram PLE, `IQ4_NL` embedding, and `output_hc`.
pub const SHADER_QSA_PLE: &str = include_str!("../shaders/evon_qsa_ple.metal");

/// Argument struct matching `EvonTokEmbdArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TokEmbdArgs {
    /// Vocabulary token ID to embed.
    pub token_id: u32,
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// `1` to fuse `blk.0.hc_attn_norm` into `OFF_XN`.
    pub fuse_hc_norm: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonPleProjArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PleProjArgs {
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
}

/// Argument struct matching `EvonPleGateConvArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PleGateConvArgs {
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// Causal conv kernel size (`4`).
    pub conv_kernel: u32,
    /// N-gram dilation (`3`).
    pub ngram_size: u32,
    /// `1` to fuse `blk.1.hc_attn_norm` into `OFF_XN`.
    pub fuse_hc_norm: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
}

/// Argument struct matching `EvonPleGateConvBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PleGateConvBatchArgs {
    /// Number of tokens in this contiguous run (`>= 1`).
    pub n_tok: u32,
    /// Starting token index inside `key_batch`, `val_batch`, `res_hc_batch`, `xn_batch`.
    pub batch_offset: u32,
    /// Number of rollback snapshots (`0..=SNAP_MAX`).
    pub n_snaps: u32,
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// Depthwise conv kernel width (`4`).
    pub conv_kernel: u32,
    /// N-gram dilation stride (`3`).
    pub ngram_size: u32,
    /// Non-zero to fuse `next_hc_norm_w` into `xn_batch`.
    pub fuse_hc_norm: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
    /// Explicit padding.
    pub _pad2: u32,
}

/// Argument struct matching `EvonQsaRingSnapArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaRingSnapArgs {
    /// Starting sequence position for batch token `0`.
    pub seq_pos0: u32,
    /// Number of tokens in the batch (`1..=BATCH_MAX`).
    pub n_tok: u32,
    /// Pool block size (`4`).
    pub kpool: u32,
    /// Indexer key dimension (`128`).
    pub idx_dim: u32,
    /// Number of rollback snapshots (`0..=SNAP_MAX`).
    pub n_snaps: u32,
    /// Stride in `f32` between snapshot slots (`snap_idx`).
    pub snap_stride_floats: u32,
    /// Offset in `f32` for this QSA layer inside each snapshot slot.
    pub layer_ring_off_floats: u32,
    /// Explicit padding.
    pub _pad0: u32,
}

/// Argument struct matching `EvonQsaProjArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaProjArgs {
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Combined `[Q|gate]` width (`8192`).
    pub q_full_dim: u32,
    /// Total KV projection width (`512`).
    pub kv_dim: u32,
    /// Indexer query width (`512`).
    pub idx_q_dim: u32,
    /// Indexer key width (`128`).
    pub idx_k_dim: u32,
    /// Rolling raw key slot (`seq_pos % kpool`).
    pub ring_slot: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
}

/// Argument struct matching `EvonQsaPrepArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaPrepArgs {
    /// Current sequence position (`0..max_ctx`).
    pub seq_pos: u32,
    /// Allocated KV cache capacity.
    pub max_ctx: u32,
    /// Query attention head count (`16`).
    pub n_head: u32,
    /// KV attention head count (`2`).
    pub n_head_kv: u32,
    /// Attention head dimension (`256`).
    pub head_dim: u32,
    /// Indexer head count (`4`).
    pub n_idx_head: u32,
    /// Indexer head dimension (`128`).
    pub idx_dim: u32,
    /// Pool block size (`4`).
    pub kpool: u32,
    /// Rotary dimension count (`64`).
    pub n_rot: u32,
    /// `0` = `F16`, `1` = `HyperHadamard-256 + Q4_0`.
    pub kv_mode: u32,
    /// Rotary frequency base (`1e7`).
    pub rope_freq_base: f32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Interleaved MRoPE 4D position (`[t, h, w, e]`).
    pub pos: [i32; 4],
    /// IMRoPE dimension sections (`[11, 11, 10, 0]`).
    pub sections: [i32; 4],
}

/// Argument struct matching `EvonQsaIdxScoreArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaIdxScoreArgs {
    /// Number of completed pooled keys.
    pub n_pool: u32,
    /// Indexer head count (`4`).
    pub n_idx_head: u32,
    /// Indexer head dimension (`128`).
    pub idx_dim: u32,
    /// Score scale (`1 / sqrt(128)`).
    pub scale: f32,
}

/// Argument struct matching `EvonQsaPrepBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaPrepBatchArgs {
    /// Starting sequence position for batch slot `0`.
    pub seq_pos0: u32,
    /// Number of tokens in the batch (`1..=32`).
    pub n_tok: u32,
    /// Allocated KV cache capacity.
    pub max_ctx: u32,
    /// Query attention head count (`16`).
    pub n_head: u32,
    /// KV attention head count (`2`).
    pub n_head_kv: u32,
    /// Attention head dimension (`256`).
    pub head_dim: u32,
    /// Indexer head count (`4`).
    pub n_idx_head: u32,
    /// Indexer head dimension (`128`).
    pub idx_dim: u32,
    /// Pool block size (`4`).
    pub kpool: u32,
    /// Rotary dimension count (`64`).
    pub n_rot: u32,
    /// `0` = `F16`, `1` = `HyperHadamard-256 + Q4_0`.
    pub kv_mode: u32,
    /// Rotary frequency base (`1e7`).
    pub rope_freq_base: f32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Explicit padding aligning `sections` (`int4`) to 16 bytes.
    pub _pad0: u32,
    /// Explicit padding aligning `sections` (`int4`) to 16 bytes.
    pub _pad1: u32,
    /// Explicit padding aligning `sections` (`int4`) to 16 bytes.
    pub _pad2: u32,
    /// IMRoPE dimension sections (`[11, 11, 10, 0]`).
    pub sections: [i32; 4],
}

/// Argument struct matching `EvonQsaIdxScoreBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaIdxScoreBatchArgs {
    /// Starting sequence position for batch slot `0`.
    pub seq_pos0: u32,
    /// Number of tokens in the batch (`1..=32`).
    pub n_tok: u32,
    /// Pool block size (`4`).
    pub kpool: u32,
    /// Maximum selected pools (`512`).
    pub n_top_pool: u32,
    /// Indexer head count (`4`).
    pub n_idx_head: u32,
    /// Indexer head dimension (`128`).
    pub idx_dim: u32,
    /// Stride in `f32` elements between per-token score slices.
    pub score_stride: u32,
    /// Score scale (`1 / sqrt(128)`).
    pub scale: f32,
}

/// Argument struct matching `EvonQsaSelArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaSelArgs {
    /// Current sequence position.
    pub seq_pos: u32,
    /// Pool block size (`4`).
    pub kpool: u32,
    /// Maximum selected pools (`512` for `top_k = 2048`).
    pub n_top_pool: u32,
    /// Padded output `SelectionVector` length (multiple of 32).
    pub n_sel_padded: u32,
}

/// Argument struct matching `EvonQsaAttnArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaAttnArgs {
    /// Allocated KV cache capacity.
    pub max_ctx: u32,
    /// Query head count (`16`).
    pub n_head: u32,
    /// KV head count (`2`).
    pub n_head_kv: u32,
    /// Head dimension (`256`).
    pub head_dim: u32,
    /// Padded `SelectionVector` length.
    pub n_sel_padded: u32,
    /// Split-KV parallel partitions per query head (`1` or `4`).
    pub n_splits: u32,
    /// `0` = `F16`, `1` = `HyperHadamard-256 + Q4_0`.
    pub kv_mode: u32,
    /// Attention scaling factor (`1 / sqrt(256)`).
    pub kq_scale: f32,
}

/// Argument struct matching `EvonQsaSelBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaSelBatchArgs {
    /// Starting sequence position for batch slot `0`.
    pub seq_pos0: u32,
    /// Indexer pooling stride (`4`).
    pub kpool: u32,
    /// Maximum number of top pools to keep (`512`).
    pub n_top_pool: u32,
    /// Number of tokens in the batch (`1..=8`).
    pub n_tok: u32,
    /// Stride in `f32` elements between per-token score slices.
    pub score_stride: u32,
    /// Stride in `i32` elements between per-token output `SelectionVector` slices.
    pub sel_stride: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
}

/// Argument struct matching `EvonQsaAttnBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaAttnBatchArgs {
    /// Allocated KV cache capacity.
    pub max_ctx: u32,
    /// Query head count (`16`).
    pub n_head: u32,
    /// KV head count (`2`).
    pub n_head_kv: u32,
    /// Head dimension (`256`).
    pub head_dim: u32,
    /// Starting sequence position for batch slot `0`.
    pub seq_pos0: u32,
    /// Indexer pooling stride (`4`).
    pub kpool: u32,
    /// Maximum number of top pools to keep (`512`).
    pub n_top_pool: u32,
    /// Number of tokens in the batch (`1..=8`).
    pub n_tok: u32,
    /// Split-KV parallel partitions per KV head (`1`, `4`, `8`, or `16`).
    pub n_splits: u32,
    /// `0` = `F16`, `1` = `HyperHadamard-256 + Q4_0`.
    pub kv_mode: u32,
    /// Attention scaling factor (`1 / sqrt(256)`).
    pub kq_scale: f32,
    /// Stride in `f32` elements between per-token `q`/`gate`/`out` slices (`4096`).
    pub q_stride: u32,
    /// Stride in `i32` elements between per-token `sel_idxs` slices (`2080`).
    pub sel_stride: u32,
    /// Stride in `f32` elements between per-token `part_o` slices (`65536`).
    pub part_o_stride: u32,
    /// Stride in `f32` elements between per-token `part_ml` slices (`512`).
    pub part_ml_stride: u32,
    /// Explicit padding.
    pub _pad0: u32,
}

/// Argument struct matching `EvonQsaOutArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QsaOutArgs {
    /// Input width (`4096`).
    pub k: u32,
    /// Output width (`2048`).
    pub n: u32,
}

/// Argument struct matching `EvonOutputHcArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OutputHcArgs {
    /// Embedding width (`2048`).
    pub n_embd: u32,
    /// HC stream count (`4`).
    pub hc_mult: u32,
    /// HC bottleneck dimension (`256`).
    pub hc_lr: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
}

/// Argument struct matching `EvonRouterShexpArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RouterShexpArgs {
    /// Embedding width (`2048`).
    pub n_embd: u32,
    /// Total experts (`256`).
    pub n_expert: u32,
    /// Shared expert FFN width (`512`).
    pub n_ff_shexp: u32,
    /// Active top-K experts (`8`).
    pub top_k: u32,
}

/// Argument struct matching `EvonHcDownFastArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcDownFastArgs {
    /// Concatenated hyper-connection input width (`8192`).
    pub hc_dim: u32,
    /// Bottleneck rank (`256`).
    pub n_lo: u32,
    /// Hyper-connection stream count (`4`).
    pub hc: u32,
    /// `1.0 / hc`.
    pub inv_hc: f32,
}

/// Argument struct matching `EvonGdnQkvzBaArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnQkvzBaArgs {
    /// Input width (`2048`).
    pub k: u32,
    /// Combined `qkv_gate` rows (`12288`).
    pub n_qkvz: u32,
    /// Combined `ssm_beta_alpha` rows (`64`).
    pub n_ba: u32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonGdnFastArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnFastArgs {
    /// Number of key heads (`16`).
    pub n_k_heads: u32,
    /// Number of value heads (`32`).
    pub n_v_heads: u32,
    /// Per-head dimension (`128`).
    pub head_dim: u32,
    /// RMSNorm / L2-norm epsilon (`1e-6`).
    pub eps: f32,
}

/// Argument struct matching `EvonSsmOutEvdnArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SsmOutEvdnArgs {
    /// Input width (`4096`).
    pub k: u32,
    /// Output width (`2048`).
    pub n: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Explicit padding.
    pub _pad: u32,
}

/// Argument struct matching `EvonCopyArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CopyArgs {
    /// Number of `f32` elements to copy (multiple of 4).
    pub count_f32: u32,
    /// Explicit padding.
    pub _pad0: u32,
    /// Explicit padding.
    pub _pad1: u32,
    /// Explicit padding.
    pub _pad2: u32,
}

/// Argument struct matching `EvonMtpEhArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpEhArgs {
    /// Token ID embedded for the draft step.
    pub token_id: u32,
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
}

/// Argument struct matching `EvonHcDownQ4KArgs`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcDownQ4KArgs {
    /// Model embedding dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc_mult: u32,
    /// Bottleneck rank (`256`).
    pub hc_lr: u32,
    /// `1` to emit `OFF_INJ[hc_mult]`, `0` for `hc_head_down`.
    pub has_inject: u32,
}

/// Byte offsets in shard 1 for Qwen4's `blk.40` MTP (`nextn`) draft layer.
#[derive(Clone, Copy, Debug)]
pub struct MtpLayerOffsets {
    /// `blk.40.nextn.enorm.weight` (`F32 [2048]`).
    pub nextn_enorm_off: u64,
    /// `blk.40.nextn.hnorm.weight` (`F32 [8192]`).
    pub nextn_hnorm_off: u64,
    /// `blk.40.nextn.eh_proj.weight` (`Q4_K [4096, 2048]`).
    pub nextn_eh_proj_off: u64,
    /// `blk.40.hc_attn_norm.weight` (`F32 [8192]`).
    pub hc_attn_norm_off: u64,
    /// `blk.40.hc_attn_down_inject.weight` (`Q4_K [8192, 260]`).
    pub hc_attn_down_off: u64,
    /// `blk.40.hc_attn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_attn_up_off: u64,
    /// `blk.40.attn_q.weight` (`Q4_K [2048, 8192]`).
    pub attn_q_off: u64,
    /// `blk.40.attn_k.weight` (`Q4_K [2048, 512]`).
    pub attn_k_off: u64,
    /// `blk.40.attn_v.weight` (`Q4_K [2048, 512]`).
    pub attn_v_off: u64,
    /// `blk.40.attn_output.weight` (`Q4_K [4096, 2048]`).
    pub attn_out_off: u64,
    /// `blk.40.attn_q_norm.weight` (`F32 [256]`).
    pub q_norm_off: u64,
    /// `blk.40.attn_k_norm.weight` (`F32 [256]`).
    pub k_norm_off: u64,
    /// `blk.40.indexer.q_proj.weight` (`BF16 [2048, 512]`).
    pub idx_q_off: u64,
    /// `blk.40.indexer.k_proj.weight` (`BF16 [2048, 128]`).
    pub idx_k_off: u64,
    /// `blk.40.indexer.q_norm.weight` (`F32 [128]`).
    pub idx_q_norm_off: u64,
    /// `blk.40.indexer.k_norm.weight` (`F32 [128]`).
    pub idx_k_norm_off: u64,
    /// `blk.40.hc_ffn_norm.weight` (`F32 [8192]`).
    pub hc_ffn_norm_off: u64,
    /// `blk.40.hc_ffn_down_inject.weight` (`Q4_K [8192, 260]`).
    pub hc_ffn_down_off: u64,
    /// `blk.40.hc_ffn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_ffn_up_off: u64,
    /// `blk.40.ffn_gate_inp.weight` (`F32 [2048, 256]`).
    pub ffn_gate_inp_off: u64,
    /// `blk.40.ffn_gate_inp_shexp.weight` (`F32 [2048]`).
    pub ffn_gate_inp_shexp_off: u64,
    /// `blk.40.ffn_gate_shexp.weight` (`Q4_K [2048, 512]`).
    pub ffn_gate_shexp_off: u64,
    /// `blk.40.ffn_up_shexp.weight` (`Q4_K [2048, 512]`).
    pub ffn_up_shexp_off: u64,
    /// `blk.40.ffn_down_shexp.weight` (`Q4_K [512, 2048]`).
    pub ffn_down_shexp_off: u64,
    /// `blk.40.ffn_gate_exps.weight` (`Q4_K [2048, 512, 256]`).
    pub ffn_gate_exps_off: u64,
    /// `blk.40.ffn_up_exps.weight` (`Q4_K [2048, 512, 256]`).
    pub ffn_up_exps_off: u64,
    /// `blk.40.ffn_down_exps.weight` (`Q4_K [512, 2048, 256]`).
    pub ffn_down_exps_off: u64,
    /// `blk.40.nextn.hc_head_norm.weight` (`F32 [8192]`).
    pub hc_head_norm_off: u64,
    /// `blk.40.nextn.hc_head_down.weight` (`Q4_K [8192, 256]`).
    pub hc_head_down_off: u64,
    /// `blk.40.nextn.hc_head_up.weight` (`Q4_K [256, 8192]`).
    pub hc_head_up_off: u64,
    /// Per-expert byte stride of `ffn_gate_exps` / `ffn_up_exps` (`Q4_K [2048, 512]`).
    pub moe_gu_exp_bytes: u64,
    /// Per-expert byte stride of `ffn_down_exps` (`Q4_K [512, 2048]`).
    pub moe_dn_exp_bytes: u64,
}

/// Byte offsets in shard 1 for one QSA full-attention layer.
#[derive(Clone, Copy, Debug)]
pub struct QsaLayerOffsets {
    /// Trunk layer index (`3, 7, 11, ..., 39`).
    pub layer_idx: usize,
    /// Compact QSA slot index (`0..10`).
    pub qsa_slot: usize,
    /// `attn_q.weight` (`Q5_K [2048, 8192]`).
    pub attn_q_off: u64,
    /// `attn_k.weight` (`Q5_K [2048, 512]`).
    pub attn_k_off: u64,
    /// `attn_v.weight` (`Q5_K [2048, 512]`).
    pub attn_v_off: u64,
    /// `attn_output.weight` (`Q5_K [4096, 2048]`).
    pub attn_out_off: u64,
    /// `attn_q_norm.weight` (`F32 [256]`).
    pub q_norm_off: u64,
    /// `attn_k_norm.weight` (`F32 [256]`).
    pub k_norm_off: u64,
    /// `indexer.q_proj.weight` (`BF16 [2048, 512]`).
    pub idx_q_off: u64,
    /// `indexer.k_proj.weight` (`BF16 [2048, 128]`).
    pub idx_k_off: u64,
    /// `indexer.q_norm.weight` (`F32 [128]`).
    pub idx_q_norm_off: u64,
    /// `indexer.k_norm.weight` (`F32 [128]`).
    pub idx_k_norm_off: u64,
}

/// Byte offsets in shard 1 for the Engram / PLE layer (`blk.1`).
#[derive(Clone, Copy, Debug)]
pub struct PleLayerOffsets {
    /// Trunk layer index (`1`).
    pub layer_idx: usize,
    /// `ple_key.weight` (`BF16 [2048, 8192]`).
    pub key_off: u64,
    /// `ple_value.weight` (`BF16 [2048, 2048]`).
    pub value_off: u64,
    /// `ple_norm_key.weight` (`F32 [8192]`).
    pub norm_key_off: u64,
    /// `ple_norm_query.weight` (`F32 [8192]`).
    pub norm_query_off: u64,
    /// `ple_norm_conv.weight` (`F32 [8192]`).
    pub norm_conv_off: u64,
    /// `ple_conv1d.weight` (`F16 [4, 8192]`).
    pub conv1d_off: u64,
}

/// Byte offsets in shard 1 for final `output_hc` mixer and `token_embd` / `output`.
#[derive(Clone, Copy, Debug)]
pub struct ModelHeadOffsets {
    /// `token_embd.weight` (`IQ4_NL [2048, 248320]`).
    pub token_embd_off: u64,
    /// `output_hc_norm.weight` (`F32 [8192]`).
    pub output_hc_norm_off: u64,
    /// `output_hc_down.weight` (`Q8_0 [8192, 256]`).
    pub output_hc_down_off: u64,
    /// `output_hc_up.weight` (`Q8_0 [256, 8192]`).
    pub output_hc_up_off: u64,
    /// `output.weight` (`Q5_K [2048, 248320]`).
    pub output_weight_off: u64,
}

/// Precompiled Stage 2C-1 Metal compute pipelines.
#[cfg(target_os = "macos")]
pub struct QsaPlePipelines {
    /// `IQ4_NL` token embedding + 4-stream HC init + fused `blk.0.hc_attn_norm`.
    pub token_embd_iq4_nl: ComputePipelineState,
    /// `BF16` PLE key & value projections.
    pub ple_proj: ComputePipelineState,
    /// PLE gating, dilated causal conv1d, state shift, residual add, and fused next `hc_attn_norm`.
    pub ple_gate_conv: ComputePipelineState,
    /// Batched PLE gate + dilated causal conv1d + optional snapshots & next `hc_attn_norm`.
    pub ple_gate_conv_batch: ComputePipelineState,
    /// Stage 2C-5J: 2D parallel PLE RMS/gate stats (`(hc_mult, n_tok) x 256`).
    pub ple_prep_2d: ComputePipelineState,
    /// Stage 2C-5J: 32-TG register-window PLE causal conv1d + state shift (`0` TG barriers).
    pub ple_conv_only_32tg: ComputePipelineState,
    /// Stage 2C-5J: 2D parallel next `hc_attn_norm` (`(hc_mult, n_tok) x 256`).
    pub ple_hcnorm_2d: ComputePipelineState,
    /// Combined QSA `attn_q/k/v` (`Q5_K`) + `indexer.q/k` (`BF16`) projections.
    pub qsa_qkv_idx_proj: ComputePipelineState,
    /// QSA norm + IMRoPE + optional Hadamard-256 + KV write + k-pool update.
    pub qsa_prep_kv_and_pool: ComputePipelineState,
    /// 2D parallel batched QSA prep (reads `idx_k_ring` read-only + `idx_k_raw_all`).
    pub qsa_prep_batch: ComputePipelineState,
    /// Updates `idx_k_ring` with the last `min(n_tok, kpool)` raw indexer keys.
    pub qsa_ring_update_batch: ComputePipelineState,
    /// Updates `idx_k_ring` sequentially while capturing `n_snaps` ring snapshots inline.
    pub qsa_ring_update_snap_batch: ComputePipelineState,
    /// QSA indexer pool scoring (`4×128` heads, `ReLU` sum).
    pub qsa_idx_score: ComputePipelineState,
    /// 2D parallel batched QSA indexer pool scoring across `n_tok`.
    pub qsa_idx_score_batch: ComputePipelineState,
    /// Bit-exact 8-token-tiled QSA indexer pool scoring (`16 KiB` SRAM).
    pub qsa_idx_score_tiled: ComputePipelineState,
    /// Bit-exact 8-token-tiled paged-KV QSA indexer pool scoring (`16 KiB` SRAM).
    pub qsa_idx_score_tiled_paged: ComputePipelineState,
    /// Stage 2C-4W exact-FP32 `simdgroup_matrix` QSA indexer pool scoring (`32×16` tile).
    pub qsa_idx_score_mma: ComputePipelineState,
    /// Stage 2C-4W exact-FP32 `simdgroup_matrix` paged-KV QSA indexer pool scoring (`32×16` tile).
    pub qsa_idx_score_mma_paged: ComputePipelineState,
    /// Stage 2C-4X exact-FP32 `simdgroup_matrix` QSA indexer pool scoring (`32×32` tile, `13.0 KiB`).
    pub qsa_idx_score_mma32: ComputePipelineState,
    /// Stage 2C-4X exact-FP32 `simdgroup_matrix` paged-KV QSA indexer pool scoring (`32×32` tile).
    pub qsa_idx_score_mma32_paged: ComputePipelineState,
    /// Stage 2C-5R single-K-load exact-FP32 `simdgroup_matrix` QSA indexer pool scoring (`16×128`, `10.25 KiB`, 3 TGs/core).
    pub qsa_idx_score_k128_5r: ComputePipelineState,
    /// Stage 2C-5R single-K-load exact-FP32 `simdgroup_matrix` paged-KV QSA indexer pool scoring (`16×128`, `10.25 KiB`).
    pub qsa_idx_score_k128_paged_5r: ComputePipelineState,
    /// Exact deterministic top-512 `SelectionVector` builder (radix select).
    pub qsa_selvec_top512: ComputePipelineState,
    /// 1-TG zero-spin-wait deterministic top-512 `SelectionVector` builder (batched or single).
    pub qsa_selvec_top512_1tg: ComputePipelineState,
    /// Stage 2C-4X nibble-skip + fused single-pass `gt/eq` emit `SelectionVector` builder.
    pub qsa_selvec_top512_1tg_fast: ComputePipelineState,
    /// Stage 2C-5F: 256-bucket (8-bit) radix `SelectionVector` (`tpg=1024`, `float4`, `0` mismatches).
    pub qsa_selvec_top512_1tg_r256_t1024: ComputePipelineState,
    /// Split-KV Flash-Decoding GQA (`F16` or `HyperHadamard-256 + Q4_0`).
    pub qsa_gqa_decode: ComputePipelineState,
    /// Shared-KV grouped GQA Flash-Decoding (loads K & V once per 8 query heads).
    pub qsa_gqa_grouped: ComputePipelineState,
    /// Double-buffered grouped GQA Flash-Decoding (`2` barriers/iter, cached `pc`).
    pub qsa_gqa_grouped_v2: ComputePipelineState,
    /// Double-buffered paged-KV grouped GQA Flash-Decoding (`2` barriers/iter, cached `pc`).
    pub qsa_gqa_grouped_paged_v2: ComputePipelineState,
    /// Stage 2C-4P: Hardware-MMA grouped GQA Flash-Decoding (`BK=32`, `n_splits >= 2`).
    pub qsa_gqa_grouped_mma: ComputePipelineState,
    /// Stage 2C-4P: Hardware-MMA paged-KV grouped GQA Flash-Decoding (`BK=32`, `n_splits >= 2`).
    pub qsa_gqa_grouped_paged_mma: ComputePipelineState,
    /// Stage 2C-5Q: Strictly `0.000e0` exact-FP32 QSA grouped GQA (`14.1 KiB`, 2 TGs/core).
    pub qsa_gqa_grouped_s14k_5q: ComputePipelineState,
    /// Stage 2C-5Q: Paged-KV strictly `0.000e0` exact-FP32 QSA grouped GQA (`14.1 KiB`, 2 TGs/core).
    pub qsa_gqa_grouped_paged_s14k_5q: ComputePipelineState,
    /// Split-KV reduction + optional inverse Hadamard-256 + sigmoid gate.
    pub qsa_gqa_reduce: ComputePipelineState,
    /// Batched split-KV reduction + optional inverse Hadamard-256 + sigmoid gate.
    pub qsa_gqa_reduce_batch: ComputePipelineState,
    /// QSA output projection (`Q5_K [4096, 2048]`).
    pub qsa_out_proj: ComputePipelineState,
    /// Final `output_hc` grouped RMSNorm.
    pub output_hc_norm: ComputePipelineState,
    /// Final `output_hc_down` (`Q8_0 [8192, 256]`) + SiLU.
    pub output_hc_down: ComputePipelineState,
    /// Final `output_hc_up` (`Q8_0 [256, 8192]`) + sigmoid gate + stream mean.
    pub output_hc_up_mix: ComputePipelineState,
    /// L1-cached non-persistent F32 router + shexp_gate + Q8_0 shexp gate/up/SiLU.
    pub ffn_router_shexp: ComputePipelineState,
    /// L1-cached non-persistent Q8_0 shexp down scaled by sigmoid gate.
    pub ffn_shexp_down: ComputePipelineState,
    /// High-occupancy split-K `Q8_0` HC down (`130` TGs × `256` threads).
    pub hc_down_q8_0_fast: ComputePipelineState,
    /// Fused high-occupancy `Q4_K` `attn_qkv_gate` + `Q8_0` `ssm_beta_alpha`.
    pub gdn_qkvz_ba_fast: ComputePipelineState,
    /// High-occupancy 4-TG/head split-row DeltaNet step (deterministic `y_sq_part`).
    pub gdn_step_fast: ComputePipelineState,
    /// Fused deterministic EVDN + high-occupancy `Q4_K` `ssm_out`.
    pub gdn_ssm_out_evdn_fast: ComputePipelineState,
    /// Tiny 32-TG deterministic EVDN tail (`y_raw + y_sq_part + z -> gdn_out`).
    pub gdn_evdn_fast: ComputePipelineState,
    /// Balanced 512-sg `router + shexp_gu` (`128` TGs × `128` threads).
    pub ffn_router_shexp_fast: ComputePipelineState,
    /// Full-GPU 1.000-wave `shexp_down` (`128` TGs × `128` threads).
    pub ffn_shexp_down_fast: ComputePipelineState,
    /// Fast `float4` device copy inside a single `ComputeCommandEncoder`.
    pub copy_f32: ComputePipelineState,
    /// `blk.40` MTP `enorm(tok_embd)` + full-8192 `hnorm(h_in)`.
    pub mtp_eh_norm: ComputePipelineState,
    /// `blk.40` MTP `eh_proj` (`Q4_K [4096, 2048]`) with 4× stream weight reuse.
    pub mtp_eh_proj: ComputePipelineState,
    /// `Q4_K` HC down projection (with or without `inject` rows).
    pub hc_down_q4_k: ComputePipelineState,
    /// `Q4_K` combined QSA `attn_q/k/v` + `BF16` indexer projections (`blk.40`).
    pub qsa_qkv_idx_proj_q4_k: ComputePipelineState,
    /// `Q4_K` QSA output projection (`blk.40`).
    pub qsa_out_proj_q4_k: ComputePipelineState,
    /// `Q4_K` FFN router + shared expert gate/up/SiLU (`blk.40`).
    pub ffn_router_shexp_q4_k: ComputePipelineState,
    /// `Q4_K` shared expert down projection (`blk.40`).
    pub ffn_shexp_down_q4_k: ComputePipelineState,
    /// Paged-KV single-token QSA prep (`page_table` indirection).
    pub qsa_prep_paged: ComputePipelineState,
    /// Paged-KV 2D parallel batched QSA prep (`page_table` indirection).
    pub qsa_prep_batch_paged: ComputePipelineState,
    /// Paged-KV 2D parallel batched QSA indexer pool scoring (`page_table` indirection).
    pub qsa_idx_score_batch_paged: ComputePipelineState,
    /// Paged-KV split-KV Flash-Decoding GQA (`page_table` indirection).
    pub qsa_gqa_decode_paged: ComputePipelineState,
    /// Paged-KV shared-KV grouped GQA Flash-Decoding (`page_table` indirection).
    pub qsa_gqa_grouped_paged: ComputePipelineState,
}

#[cfg(target_os = "macos")]
impl QsaPlePipelines {
    /// Compiles all Stage 2C-1..3A pipelines from `evon_qsa_ple.metal`.
    pub fn from_library(device: &DeviceRef, lib: &Library) -> Result<Self, MetalError> {
        let make = |name: &str| -> Result<ComputePipelineState, MetalError> {
            let f = lib.get_function(name, None).map_err(MetalError::Compile)?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(MetalError::Compile)
        };
        Ok(Self {
            token_embd_iq4_nl: make("kernel_evon_token_embd_iq4_nl")?,
            ple_proj: make("kernel_evon_ple_proj")?,
            ple_gate_conv: make("kernel_evon_ple_gate_conv")?,
            ple_gate_conv_batch: make("kernel_evon_ple_gate_conv_batch")?,
            ple_prep_2d: make("kernel_evon_ple_prep_2d")?,
            ple_conv_only_32tg: make("kernel_evon_ple_conv_only_32tg")?,
            ple_hcnorm_2d: make("kernel_evon_ple_hcnorm_2d")?,
            qsa_qkv_idx_proj: make("kernel_evon_qsa_qkv_idx_proj")?,
            qsa_prep_kv_and_pool: make("kernel_evon_qsa_prep_kv_and_pool")?,
            qsa_prep_batch: make("kernel_evon_qsa_prep_batch")?,
            qsa_ring_update_batch: make("kernel_evon_qsa_ring_update_batch")?,
            qsa_ring_update_snap_batch: make("kernel_evon_qsa_ring_update_snap_batch")?,
            qsa_idx_score: make("kernel_evon_qsa_idx_score")?,
            qsa_idx_score_batch: make("kernel_evon_qsa_idx_score_batch")?,
            qsa_idx_score_tiled: make("kernel_evon_qsa_idx_score_tiled")?,
            qsa_idx_score_tiled_paged: make("kernel_evon_qsa_idx_score_tiled_paged")?,
            qsa_idx_score_mma: make("kernel_evon_qsa_idx_score_mma")?,
            qsa_idx_score_mma_paged: make("kernel_evon_qsa_idx_score_mma_paged")?,
            qsa_idx_score_mma32: make("kernel_evon_qsa_idx_score_mma32")?,
            qsa_idx_score_mma32_paged: make("kernel_evon_qsa_idx_score_mma32_paged")?,
            qsa_idx_score_k128_5r: make("kernel_evon_qsa_idx_score_k128_5r")?,
            qsa_idx_score_k128_paged_5r: make("kernel_evon_qsa_idx_score_k128_paged_5r")?,
            qsa_selvec_top512: make("kernel_evon_qsa_selvec_top512")?,
            qsa_selvec_top512_1tg: make("kernel_evon_qsa_selvec_top512_1tg")?,
            qsa_selvec_top512_1tg_fast: make("kernel_evon_qsa_selvec_top512_1tg_fast")?,
            qsa_selvec_top512_1tg_r256_t1024: make("kernel_evon_qsa_selvec_top512_1tg_r256_t1024")?,
            qsa_gqa_decode: make("kernel_evon_qsa_gqa_decode")?,
            qsa_gqa_grouped: make("kernel_evon_qsa_gqa_grouped")?,
            qsa_gqa_grouped_v2: make("kernel_evon_qsa_gqa_grouped_v2")?,
            qsa_gqa_grouped_paged_v2: make("kernel_evon_qsa_gqa_grouped_paged_v2")?,
            qsa_gqa_grouped_mma: make("kernel_evon_qsa_gqa_grouped_mma")?,
            qsa_gqa_grouped_paged_mma: make("kernel_evon_qsa_gqa_grouped_paged_mma")?,
            qsa_gqa_grouped_s14k_5q: make("kernel_evon_qsa_gqa_grouped_s14k_5q")?,
            qsa_gqa_grouped_paged_s14k_5q: make("kernel_evon_qsa_gqa_grouped_paged_s14k_5q")?,
            qsa_gqa_reduce: make("kernel_evon_qsa_gqa_reduce")?,
            qsa_gqa_reduce_batch: make("kernel_evon_qsa_gqa_reduce_batch")?,
            qsa_out_proj: make("kernel_evon_qsa_out_proj")?,
            output_hc_norm: make("kernel_evon_output_hc_norm")?,
            output_hc_down: make("kernel_evon_output_hc_down")?,
            output_hc_up_mix: make("kernel_evon_output_hc_up_mix")?,
            ffn_router_shexp: make("kernel_evon_ffn_router_shexp")?,
            ffn_shexp_down: make("kernel_evon_ffn_shexp_down")?,
            hc_down_q8_0_fast: make("kernel_evon_hc_down_q8_0_fast")?,
            gdn_qkvz_ba_fast: make("kernel_evon_gdn_qkvz_ba_fast")?,
            gdn_step_fast: make("kernel_evon_gdn_step_fast")?,
            gdn_ssm_out_evdn_fast: make("kernel_evon_gdn_ssm_out_evdn_fast")?,
            gdn_evdn_fast: make("kernel_evon_gdn_evdn_fast")?,
            ffn_router_shexp_fast: make("kernel_evon_ffn_router_shexp_fast")?,
            ffn_shexp_down_fast: make("kernel_evon_ffn_shexp_down_fast")?,
            copy_f32: make("kernel_evon_copy_f32")?,
            mtp_eh_norm: make("kernel_evon_mtp_eh_norm")?,
            mtp_eh_proj: make("kernel_evon_mtp_eh_proj")?,
            hc_down_q4_k: make("kernel_evon_hc_down_q4_k")?,
            qsa_qkv_idx_proj_q4_k: make("kernel_evon_qsa_qkv_idx_proj_q4_k")?,
            qsa_out_proj_q4_k: make("kernel_evon_qsa_out_proj_q4_k")?,
            ffn_router_shexp_q4_k: make("kernel_evon_ffn_router_shexp_q4_k")?,
            ffn_shexp_down_q4_k: make("kernel_evon_ffn_shexp_down_q4_k")?,
            qsa_prep_paged: make("kernel_evon_qsa_prep_paged")?,
            qsa_prep_batch_paged: make("kernel_evon_qsa_prep_batch_paged")?,
            qsa_idx_score_batch_paged: make("kernel_evon_qsa_idx_score_batch_paged")?,
            qsa_gqa_decode_paged: make("kernel_evon_qsa_gqa_decode_paged")?,
            qsa_gqa_grouped_paged: make("kernel_evon_qsa_gqa_grouped_paged")?,
        })
    }

    /// Encodes high-occupancy split-K `Q8_0` `hc_down_inject` (`130` TGs × `256` threads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_hc_down_q8_0_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: (&BufferRef, u64),
        xn: (&BufferRef, u64),
        lo_out: (&BufferRef, u64),
        inj_out: (&BufferRef, u64),
        hc_dim: u32,
        n_lo: u32,
        hc: u32,
    ) {
        let args = HcDownFastArgs {
            hc_dim,
            n_lo,
            hc,
            inv_hc: 1.0 / (hc as f32),
        };
        let n_tgs = u64::from((n_lo + hc).div_ceil(2));
        enc.set_compute_pipeline_state(&self.hc_down_q8_0_fast);
        enc.set_bytes(
            0,
            mem::size_of::<HcDownFastArgs>() as u64,
            (&args as *const HcDownFastArgs).cast(),
        );
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(xn.0), xn.1);
        enc.set_buffer(3, Some(lo_out.0), lo_out.1);
        enc.set_buffer(4, Some(inj_out.0), inj_out.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes fused high-occupancy `Q4_K` `attn_qkv_gate` + `Q8_0` `ssm_beta_alpha`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_qkvz_ba_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_qkvz: (&BufferRef, u64),
        w_ba: (&BufferRef, u64),
        x_mixed: (&BufferRef, u64),
        qkvz_out: (&BufferRef, u64),
        ba_out: (&BufferRef, u64),
        k: u32,
        n_qkvz: u32,
        n_ba: u32,
    ) {
        let args = GdnQkvzBaArgs {
            k,
            n_qkvz,
            n_ba,
            _pad: 0,
        };
        let total_sg = u64::from(n_qkvz.div_ceil(2) + n_ba.div_ceil(2));
        let n_tgs = total_sg.div_ceil(4);
        enc.set_compute_pipeline_state(&self.gdn_qkvz_ba_fast);
        enc.set_bytes(
            0,
            mem::size_of::<GdnQkvzBaArgs>() as u64,
            (&args as *const GdnQkvzBaArgs).cast(),
        );
        enc.set_buffer(1, Some(w_qkvz.0), w_qkvz.1);
        enc.set_buffer(2, Some(w_ba.0), w_ba.1);
        enc.set_buffer(3, Some(x_mixed.0), x_mixed.1);
        enc.set_buffer(4, Some(qkvz_out.0), qkvz_out.1);
        enc.set_buffer(5, Some(ba_out.0), ba_out.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes high-occupancy 4-TG/head split-row DeltaNet step (`128` TGs × `256` threads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_step_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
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
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
    ) {
        let args = GdnFastArgs {
            n_k_heads,
            n_v_heads,
            head_dim,
            eps,
        };
        enc.set_compute_pipeline_state(&self.gdn_step_fast);
        enc.set_bytes(
            0,
            mem::size_of::<GdnFastArgs>() as u64,
            (&args as *const GdnFastArgs).cast(),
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
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_v_heads * 4), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes fused deterministic EVDN + high-occupancy `Q4_K` `ssm_out` (`128` TGs × `128` threads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_ssm_out_evdn_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_out: (&BufferRef, u64),
        y_raw: (&BufferRef, u64),
        y_sq_part: (&BufferRef, u64),
        qkvz: (&BufferRef, u64),
        ssm_norm: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
        k: u32,
        n: u32,
        eps: f32,
    ) {
        let args = SsmOutEvdnArgs { k, n, eps, _pad: 0 };
        let n_tgs = u64::from(n.div_ceil(16));
        enc.set_compute_pipeline_state(&self.gdn_ssm_out_evdn_fast);
        enc.set_bytes(
            0,
            mem::size_of::<SsmOutEvdnArgs>() as u64,
            (&args as *const SsmOutEvdnArgs).cast(),
        );
        enc.set_buffer(1, Some(w_out.0), w_out.1);
        enc.set_buffer(2, Some(y_raw.0), y_raw.1);
        enc.set_buffer(3, Some(y_sq_part.0), y_sq_part.1);
        enc.set_buffer(4, Some(qkvz.0), qkvz.1);
        enc.set_buffer(5, Some(ssm_norm.0), ssm_norm.1);
        enc.set_buffer(6, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes the tiny 32-TG deterministic EVDN tail (`y_raw + y_sq_part + z -> gdn_out`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_evdn_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        y_raw: (&BufferRef, u64),
        y_sq_part: (&BufferRef, u64),
        qkvz: (&BufferRef, u64),
        ssm_norm: (&BufferRef, u64),
        gdn_out: (&BufferRef, u64),
        eps: f32,
    ) {
        let args = SsmOutEvdnArgs {
            k: 4096,
            n: 2048,
            eps,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(&self.gdn_evdn_fast);
        enc.set_bytes(
            0,
            mem::size_of::<SsmOutEvdnArgs>() as u64,
            (&args as *const SsmOutEvdnArgs).cast(),
        );
        enc.set_buffer(1, Some(y_raw.0), y_raw.1);
        enc.set_buffer(2, Some(y_sq_part.0), y_sq_part.1);
        enc.set_buffer(3, Some(qkvz.0), qkvz.1);
        enc.set_buffer(4, Some(ssm_norm.0), ssm_norm.1);
        enc.set_buffer(5, Some(gdn_out.0), gdn_out.1);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes balanced 512-sg `router + shexp_gu` (`128` TGs × `128` threads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ffn_router_shexp_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &RouterShexpArgs,
        w_router: (&BufferRef, u64),
        w_shexp_gate: (&BufferRef, u64),
        wg_shexp: (&BufferRef, u64),
        wu_shexp: (&BufferRef, u64),
        x_mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        shexp_gate_out: (&BufferRef, u64),
        shexp_mid_out: (&BufferRef, u64),
    ) {
        let total_sg = u64::from(args.n_expert + args.n_ff_shexp.div_ceil(2));
        let n_tgs = total_sg.div_ceil(4);
        enc.set_compute_pipeline_state(&self.ffn_router_shexp_fast);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_router.0), w_router.1);
        enc.set_buffer(2, Some(w_shexp_gate.0), w_shexp_gate.1);
        enc.set_buffer(3, Some(wg_shexp.0), wg_shexp.1);
        enc.set_buffer(4, Some(wu_shexp.0), wu_shexp.1);
        enc.set_buffer(5, Some(x_mixed.0), x_mixed.1);
        enc.set_buffer(6, Some(router_logits.0), router_logits.1);
        enc.set_buffer(7, Some(shexp_gate_out.0), shexp_gate_out.1);
        enc.set_buffer(8, Some(shexp_mid_out.0), shexp_mid_out.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes full-GPU 1.000-wave `shexp_down` (`128` TGs × `128` threads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ffn_shexp_down_fast(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &RouterShexpArgs,
        wd_shexp: (&BufferRef, u64),
        shexp_mid: (&BufferRef, u64),
        shexp_gate: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
    ) {
        let n_tgs = u64::from(args.n_embd.div_ceil(16));
        enc.set_compute_pipeline_state(&self.ffn_shexp_down_fast);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
        enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
        enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
        enc.set_buffer(4, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes a vectorized `float4` copy inside the active compute command encoder.
    pub fn encode_copy_f32(
        &self,
        enc: &ComputeCommandEncoderRef,
        src: (&BufferRef, u64),
        dst: (&BufferRef, u64),
        count_f32: u32,
    ) {
        let args = CopyArgs {
            count_f32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let n4 = u64::from(count_f32 / 4);
        let n_tgs = n4.div_ceil(256).max(1);
        enc.set_compute_pipeline_state(&self.copy_f32);
        enc.set_bytes(
            0,
            mem::size_of::<CopyArgs>() as u64,
            (&args as *const CopyArgs).cast(),
        );
        enc.set_buffer(1, Some(src.0), src.1);
        enc.set_buffer(2, Some(dst.0), dst.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes `IQ4_NL` token embedding + 4-stream HC init (+ optional fused `blk.0.hc_attn_norm`).
    pub fn encode_token_embd(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &TokEmbdArgs,
        tok_embd: (&BufferRef, u64),
        hc_norm_w: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.token_embd_iq4_nl);
        enc.set_bytes(
            0,
            mem::size_of::<TokEmbdArgs>() as u64,
            (args as *const TokEmbdArgs).cast(),
        );
        enc.set_buffer(1, Some(tok_embd.0), tok_embd.1);
        enc.set_buffer(2, Some(hc_norm_w.0), hc_norm_w.1);
        enc.set_buffer(3, Some(scratch.0), scratch.1);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
    }

    /// Encodes PLE `BF16` key & value projections.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ple_proj(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PleProjArgs,
        w_key: (&BufferRef, u64),
        w_val: (&BufferRef, u64),
        ple_emb: (&BufferRef, u64),
        key_out: (&BufferRef, u64),
        val_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.ple_proj);
        enc.set_bytes(
            0,
            mem::size_of::<PleProjArgs>() as u64,
            (args as *const PleProjArgs).cast(),
        );
        enc.set_buffer(1, Some(w_key.0), w_key.1);
        enc.set_buffer(2, Some(w_val.0), w_val.1);
        enc.set_buffer(3, Some(ple_emb.0), ple_emb.1);
        enc.set_buffer(4, Some(key_out.0), key_out.1);
        enc.set_buffer(5, Some(val_out.0), val_out.1);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes PLE gating, dilated causal conv1d, state update, and optional next `hc_attn_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ple_gate_conv(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PleGateConvArgs,
        key_in: (&BufferRef, u64),
        val_in: (&BufferRef, u64),
        norm_key_w: (&BufferRef, u64),
        norm_query_w: (&BufferRef, u64),
        norm_conv_w: (&BufferRef, u64),
        conv1d_f16: (&BufferRef, u64),
        next_hc_norm_w: (&BufferRef, u64),
        ple_conv_state: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.ple_gate_conv);
        enc.set_bytes(
            0,
            mem::size_of::<PleGateConvArgs>() as u64,
            (args as *const PleGateConvArgs).cast(),
        );
        enc.set_buffer(1, Some(key_in.0), key_in.1);
        enc.set_buffer(2, Some(val_in.0), val_in.1);
        enc.set_buffer(3, Some(norm_key_w.0), norm_key_w.1);
        enc.set_buffer(4, Some(norm_query_w.0), norm_query_w.1);
        enc.set_buffer(5, Some(norm_conv_w.0), norm_conv_w.1);
        enc.set_buffer(6, Some(conv1d_f16.0), conv1d_f16.1);
        enc.set_buffer(7, Some(next_hc_norm_w.0), next_hc_norm_w.1);
        enc.set_buffer(8, Some(ple_conv_state.0), ple_conv_state.1);
        enc.set_buffer(9, Some(scratch.0), scratch.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.hc_mult), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes combined QSA `attn_q/k/v` + `indexer.q/k` projections.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_qkv_idx_proj(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaProjArgs,
        w_q: (&BufferRef, u64),
        w_k: (&BufferRef, u64),
        w_v: (&BufferRef, u64),
        w_idx_q: (&BufferRef, u64),
        w_idx_k: (&BufferRef, u64),
        x_mixed: (&BufferRef, u64),
        q_full_out: (&BufferRef, u64),
        k_out: (&BufferRef, u64),
        v_out: (&BufferRef, u64),
        idx_q_out: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.qsa_qkv_idx_proj);
        enc.set_bytes(
            0,
            mem::size_of::<QsaProjArgs>() as u64,
            (args as *const QsaProjArgs).cast(),
        );
        enc.set_buffer(1, Some(w_q.0), w_q.1);
        enc.set_buffer(2, Some(w_k.0), w_k.1);
        enc.set_buffer(3, Some(w_v.0), w_v.1);
        enc.set_buffer(4, Some(w_idx_q.0), w_idx_q.1);
        enc.set_buffer(5, Some(w_idx_k.0), w_idx_k.1);
        enc.set_buffer(6, Some(x_mixed.0), x_mixed.1);
        enc.set_buffer(7, Some(q_full_out.0), q_full_out.1);
        enc.set_buffer(8, Some(k_out.0), k_out.1);
        enc.set_buffer(9, Some(v_out.0), v_out.1);
        enc.set_buffer(10, Some(idx_q_out.0), idx_q_out.1);
        enc.set_buffer(11, Some(idx_k_ring.0), idx_k_ring.1);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes QSA norm, IMRoPE, optional Hadamard-256, KV cache store, and k-pool update.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaPrepArgs,
        q_full_in: (&BufferRef, u64),
        k_in: (&BufferRef, u64),
        v_in: (&BufferRef, u64),
        idx_q_in: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
        q_norm_w: (&BufferRef, u64),
        k_norm_w: (&BufferRef, u64),
        iq_norm_w: (&BufferRef, u64),
        ik_norm_w: (&BufferRef, u64),
        q_out: (&BufferRef, u64),
        gate_out: (&BufferRef, u64),
        idx_q_out: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
    ) {
        let n_tgs = u64::from(args.n_head + 2 * args.n_head_kv + args.n_idx_head + 1);
        enc.set_compute_pipeline_state(&self.qsa_prep_kv_and_pool);
        enc.set_bytes(
            0,
            mem::size_of::<QsaPrepArgs>() as u64,
            (args as *const QsaPrepArgs).cast(),
        );
        enc.set_buffer(1, Some(q_full_in.0), q_full_in.1);
        enc.set_buffer(2, Some(k_in.0), k_in.1);
        enc.set_buffer(3, Some(v_in.0), v_in.1);
        enc.set_buffer(4, Some(idx_q_in.0), idx_q_in.1);
        enc.set_buffer(5, Some(idx_k_ring.0), idx_k_ring.1);
        enc.set_buffer(6, Some(q_norm_w.0), q_norm_w.1);
        enc.set_buffer(7, Some(k_norm_w.0), k_norm_w.1);
        enc.set_buffer(8, Some(iq_norm_w.0), iq_norm_w.1);
        enc.set_buffer(9, Some(ik_norm_w.0), ik_norm_w.1);
        enc.set_buffer(10, Some(q_out.0), q_out.1);
        enc.set_buffer(11, Some(gate_out.0), gate_out.1);
        enc.set_buffer(12, Some(idx_q_out.0), idx_q_out.1);
        enc.set_buffer(13, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(14, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(15, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes paged-KV single-token QSA norm, IMRoPE, Hadamard-256, KV store, and k-pool update.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_prep_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaPrepArgs,
        q_full_in: (&BufferRef, u64),
        k_in: (&BufferRef, u64),
        v_in: (&BufferRef, u64),
        idx_q_in: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
        q_norm_w: (&BufferRef, u64),
        k_norm_w: (&BufferRef, u64),
        iq_norm_w: (&BufferRef, u64),
        ik_norm_w: (&BufferRef, u64),
        q_out: (&BufferRef, u64),
        gate_out: (&BufferRef, u64),
        idx_q_out: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let n_tgs = u64::from(args.n_head + 2 * args.n_head_kv + args.n_idx_head + 1);
        enc.set_compute_pipeline_state(&self.qsa_prep_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaPrepArgs>() as u64,
            (args as *const QsaPrepArgs).cast(),
        );
        enc.set_buffer(1, Some(q_full_in.0), q_full_in.1);
        enc.set_buffer(2, Some(k_in.0), k_in.1);
        enc.set_buffer(3, Some(v_in.0), v_in.1);
        enc.set_buffer(4, Some(idx_q_in.0), idx_q_in.1);
        enc.set_buffer(5, Some(idx_k_ring.0), idx_k_ring.1);
        enc.set_buffer(6, Some(q_norm_w.0), q_norm_w.1);
        enc.set_buffer(7, Some(k_norm_w.0), k_norm_w.1);
        enc.set_buffer(8, Some(iq_norm_w.0), iq_norm_w.1);
        enc.set_buffer(9, Some(ik_norm_w.0), ik_norm_w.1);
        enc.set_buffer(10, Some(q_out.0), q_out.1);
        enc.set_buffer(11, Some(gate_out.0), gate_out.1);
        enc.set_buffer(12, Some(idx_q_out.0), idx_q_out.1);
        enc.set_buffer(13, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(14, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(15, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(16, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes QSA indexer pool scoring.
    pub fn encode_qsa_idx_score(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreArgs,
        idx_q: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores: (&BufferRef, u64),
    ) {
        let n_tgs = u64::from((args.n_pool / 8).clamp(1, 64));
        enc.set_compute_pipeline_state(&self.qsa_idx_score);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreArgs>() as u64,
            (args as *const QsaIdxScoreArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q.0), idx_q.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores.0), pool_scores.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes 2D parallel batched QSA norm + IMRoPE + optional Hadamard-256 + KV write + k-pool update.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_prep_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaPrepBatchArgs,
        q_full_all: (&BufferRef, u64),
        k_all: (&BufferRef, u64),
        v_all: (&BufferRef, u64),
        idx_q_raw_all: (&BufferRef, u64),
        idx_k_raw_all: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
        q_norm_w: (&BufferRef, u64),
        k_norm_w: (&BufferRef, u64),
        iq_norm_w: (&BufferRef, u64),
        ik_norm_w: (&BufferRef, u64),
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        idx_q_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
    ) {
        let n_tgs_x = u64::from(args.n_head + 2 * args.n_head_kv + args.n_idx_head + 1);
        enc.set_compute_pipeline_state(&self.qsa_prep_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaPrepBatchArgs>() as u64,
            (args as *const QsaPrepBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_full_all.0), q_full_all.1);
        enc.set_buffer(2, Some(k_all.0), k_all.1);
        enc.set_buffer(3, Some(v_all.0), v_all.1);
        enc.set_buffer(4, Some(idx_q_raw_all.0), idx_q_raw_all.1);
        enc.set_buffer(5, Some(idx_k_raw_all.0), idx_k_raw_all.1);
        enc.set_buffer(6, Some(idx_k_ring.0), idx_k_ring.1);
        enc.set_buffer(7, Some(q_norm_w.0), q_norm_w.1);
        enc.set_buffer(8, Some(k_norm_w.0), k_norm_w.1);
        enc.set_buffer(9, Some(iq_norm_w.0), iq_norm_w.1);
        enc.set_buffer(10, Some(ik_norm_w.0), ik_norm_w.1);
        enc.set_buffer(11, Some(q_all.0), q_all.1);
        enc.set_buffer(12, Some(gate_all.0), gate_all.1);
        enc.set_buffer(13, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(14, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(15, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(16, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes paged-KV 2D parallel batched QSA prep using `page_table` indirection.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_prep_batch_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaPrepBatchArgs,
        q_full_all: (&BufferRef, u64),
        k_all: (&BufferRef, u64),
        v_all: (&BufferRef, u64),
        idx_q_raw_all: (&BufferRef, u64),
        idx_k_raw_all: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
        q_norm_w: (&BufferRef, u64),
        k_norm_w: (&BufferRef, u64),
        iq_norm_w: (&BufferRef, u64),
        ik_norm_w: (&BufferRef, u64),
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        idx_q_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let n_tgs_x = u64::from(args.n_head + 2 * args.n_head_kv + args.n_idx_head + 1);
        enc.set_compute_pipeline_state(&self.qsa_prep_batch_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaPrepBatchArgs>() as u64,
            (args as *const QsaPrepBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_full_all.0), q_full_all.1);
        enc.set_buffer(2, Some(k_all.0), k_all.1);
        enc.set_buffer(3, Some(v_all.0), v_all.1);
        enc.set_buffer(4, Some(idx_q_raw_all.0), idx_q_raw_all.1);
        enc.set_buffer(5, Some(idx_k_raw_all.0), idx_k_raw_all.1);
        enc.set_buffer(6, Some(idx_k_ring.0), idx_k_ring.1);
        enc.set_buffer(7, Some(q_norm_w.0), q_norm_w.1);
        enc.set_buffer(8, Some(k_norm_w.0), k_norm_w.1);
        enc.set_buffer(9, Some(iq_norm_w.0), iq_norm_w.1);
        enc.set_buffer(10, Some(ik_norm_w.0), ik_norm_w.1);
        enc.set_buffer(11, Some(q_all.0), q_all.1);
        enc.set_buffer(12, Some(gate_all.0), gate_all.1);
        enc.set_buffer(13, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(14, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(15, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(16, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(17, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes batched PLE gate + dilated causal conv1d + optional snapshots & next `hc_attn_norm`.
    /// For standard `(conv_kernel=4, ngram_size=3, n_embd=2048, fuse_hc_norm!=0)`, uses the
    /// Stage 2C-5J strictly `0.000e0` bit-exact 3-kernel parallel pipeline (`0.928 -> 0.037 ms @ B=32`).
    /// `key_batch` is overwritten in its per-`(s, bo)` `[0..2)` scalar slots after K1 finishes reading it.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ple_gate_conv_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PleGateConvBatchArgs,
        key_batch: (&BufferRef, u64),
        val_batch: (&BufferRef, u64),
        norm_key_w: (&BufferRef, u64),
        norm_query_w: (&BufferRef, u64),
        norm_conv_w: (&BufferRef, u64),
        conv1d_f16: (&BufferRef, u64),
        next_hc_norm_w: (&BufferRef, u64),
        ple_conv_state: (&BufferRef, u64),
        res_hc_batch: (&BufferRef, u64),
        xn_batch: (&BufferRef, u64),
        ple_conv_snap: (&BufferRef, u64),
    ) {
        if args.conv_kernel == 4
            && args.ngram_size == 3
            && args.n_embd == 2048
            && args.fuse_hc_norm != 0
            && args.n_tok > 0
        {
            enc.set_compute_pipeline_state(&self.ple_prep_2d);
            enc.set_bytes(
                0,
                mem::size_of::<PleGateConvBatchArgs>() as u64,
                (args as *const PleGateConvBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(key_batch.0), key_batch.1);
            enc.set_buffer(2, Some(val_batch.0), val_batch.1);
            enc.set_buffer(3, Some(norm_key_w.0), norm_key_w.1);
            enc.set_buffer(4, Some(norm_query_w.0), norm_query_w.1);
            enc.set_buffer(5, Some(res_hc_batch.0), res_hc_batch.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
            enc.memory_barrier_with_resources(&[key_batch.0]);

            enc.set_compute_pipeline_state(&self.ple_conv_only_32tg);
            enc.set_bytes(
                0,
                mem::size_of::<PleGateConvBatchArgs>() as u64,
                (args as *const PleGateConvBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(key_batch.0), key_batch.1);
            enc.set_buffer(2, Some(val_batch.0), val_batch.1);
            enc.set_buffer(3, Some(norm_conv_w.0), norm_conv_w.1);
            enc.set_buffer(4, Some(conv1d_f16.0), conv1d_f16.1);
            enc.set_buffer(5, Some(ple_conv_state.0), ple_conv_state.1);
            enc.set_buffer(6, Some(res_hc_batch.0), res_hc_batch.1);
            enc.set_buffer(7, Some(ple_conv_snap.0), ple_conv_snap.1);
            enc.dispatch_thread_groups(
                MTLSize::new(
                    u64::from(args.hc_mult),
                    u64::from(args.n_embd.div_ceil(256)),
                    1,
                ),
                MTLSize::new(256, 1, 1),
            );
            enc.memory_barrier_with_resources(&[res_hc_batch.0]);

            enc.set_compute_pipeline_state(&self.ple_hcnorm_2d);
            enc.set_bytes(
                0,
                mem::size_of::<PleGateConvBatchArgs>() as u64,
                (args as *const PleGateConvBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(next_hc_norm_w.0), next_hc_norm_w.1);
            enc.set_buffer(2, Some(res_hc_batch.0), res_hc_batch.1);
            enc.set_buffer(3, Some(xn_batch.0), xn_batch.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.hc_mult), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
            return;
        }
        enc.set_compute_pipeline_state(&self.ple_gate_conv_batch);
        enc.set_bytes(
            0,
            mem::size_of::<PleGateConvBatchArgs>() as u64,
            (args as *const PleGateConvBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(key_batch.0), key_batch.1);
        enc.set_buffer(2, Some(val_batch.0), val_batch.1);
        enc.set_buffer(3, Some(norm_key_w.0), norm_key_w.1);
        enc.set_buffer(4, Some(norm_query_w.0), norm_query_w.1);
        enc.set_buffer(5, Some(norm_conv_w.0), norm_conv_w.1);
        enc.set_buffer(6, Some(conv1d_f16.0), conv1d_f16.1);
        enc.set_buffer(7, Some(next_hc_norm_w.0), next_hc_norm_w.1);
        enc.set_buffer(8, Some(ple_conv_state.0), ple_conv_state.1);
        enc.set_buffer(9, Some(res_hc_batch.0), res_hc_batch.1);
        enc.set_buffer(10, Some(xn_batch.0), xn_batch.1);
        enc.set_buffer(11, Some(ple_conv_snap.0), ple_conv_snap.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.hc_mult), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Updates `idx_k_ring` sequentially while capturing `n_snaps` ring snapshots inline.
    pub fn encode_qsa_ring_update_snap_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaRingSnapArgs,
        idx_k_raw_all: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
        idx_k_ring_snap: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.qsa_ring_update_snap_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaRingSnapArgs>() as u64,
            (args as *const QsaRingSnapArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_k_raw_all.0), idx_k_raw_all.1);
        enc.set_buffer(2, Some(idx_k_ring.0), idx_k_ring.1);
        enc.set_buffer(3, Some(idx_k_ring_snap.0), idx_k_ring_snap.1);
        enc.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(u64::from(args.idx_dim), 1, 1),
        );
    }

    /// Updates `idx_k_ring` with the last `min(n_tok, kpool)` raw indexer keys.
    pub fn encode_qsa_ring_update_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaPrepBatchArgs,
        idx_k_raw_all: (&BufferRef, u64),
        idx_k_ring: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.qsa_ring_update_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaPrepBatchArgs>() as u64,
            (args as *const QsaPrepBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_k_raw_all.0), idx_k_raw_all.1);
        enc.set_buffer(2, Some(idx_k_ring.0), idx_k_ring.1);
        enc.dispatch_thread_groups(
            MTLSize::new(1, 1, 1),
            MTLSize::new(u64::from(args.idx_dim), 1, 1),
        );
    }

    /// Encodes 2D parallel batched QSA indexer pool scoring across `n_tok`.
    pub fn encode_qsa_idx_score_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from((max_n_pool / 8).clamp(1, 64));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes paged-KV 2D parallel batched QSA indexer pool scoring across `n_tok`.
    pub fn encode_qsa_idx_score_batch_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from((max_n_pool / 8).clamp(1, 64));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_batch_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(n_tgs_x, u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes bit-exact 8-token-tiled QSA indexer pool scoring across `n_tok`.
    pub fn encode_qsa_idx_score_tiled(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from((max_n_pool / 8).clamp(1, 128));
        let n_tgs_y = u64::from(args.n_tok.div_ceil(8));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_tiled);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, n_tgs_y, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes bit-exact 8-token-tiled paged-KV QSA indexer pool scoring across `n_tok`.
    pub fn encode_qsa_idx_score_tiled_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from((max_n_pool / 8).clamp(1, 128));
        let n_tgs_y = u64::from(args.n_tok.div_ceil(8));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_tiled_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, n_tgs_y, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes Stage 2C-4W exact-FP32 `simdgroup_matrix` QSA indexer pool scoring (`32×16` tile).
    pub fn encode_qsa_idx_score_mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(16).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_mma);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes Stage 2C-4W exact-FP32 `simdgroup_matrix` paged-KV QSA indexer pool scoring (`32×16` tile).
    pub fn encode_qsa_idx_score_mma_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(16).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_mma_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes Stage 2C-4X exact-FP32 `simdgroup_matrix` QSA indexer pool scoring (`32×32` tile).
    pub fn encode_qsa_idx_score_mma32(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(32).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_mma32);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes Stage 2C-4X exact-FP32 `simdgroup_matrix` paged-KV QSA indexer pool scoring (`32×32` tile).
    pub fn encode_qsa_idx_score_mma32_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(32).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_mma32_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes Stage 2C-5R single-K-load exact-FP32 QSA indexer pool scoring (`16×128`, `0.000e0`).
    /// Caller must ensure `args.n_tok >= 16 && args.n_tok.is_multiple_of(8)`.
    pub fn encode_qsa_idx_score_k128_5r(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(16).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_k128_5r);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(pool_scores_all.0), 0);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes Stage 2C-5R single-K-load exact-FP32 paged-KV QSA indexer pool scoring (`16×128`, `0.000e0`).
    /// Caller must ensure `args.n_tok >= 16 && args.n_tok.is_multiple_of(8)`.
    pub fn encode_qsa_idx_score_k128_paged_5r(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaIdxScoreBatchArgs,
        idx_q_all: (&BufferRef, u64),
        idx_k_pooled: (&BufferRef, u64),
        pool_scores_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let max_n_pool = (args.seq_pos0 + args.n_tok) / args.kpool;
        let n_tgs_x = u64::from(max_n_pool.div_ceil(16).max(1));
        enc.set_compute_pipeline_state(&self.qsa_idx_score_k128_paged_5r);
        enc.set_bytes(
            0,
            mem::size_of::<QsaIdxScoreBatchArgs>() as u64,
            (args as *const QsaIdxScoreBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(idx_q_all.0), idx_q_all.1);
        enc.set_buffer(2, Some(idx_k_pooled.0), idx_k_pooled.1);
        enc.set_buffer(3, Some(pool_scores_all.0), pool_scores_all.1);
        enc.set_buffer(4, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(MTLSize::new(n_tgs_x, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes 32-TG parallel deterministic exact top-K `SelectionVector` builder.
    pub fn encode_qsa_selvec(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaSelArgs,
        scores: (&BufferRef, u64),
        out_sel: (&BufferRef, u64),
        sel_state: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.qsa_selvec_top512);
        enc.set_bytes(
            0,
            mem::size_of::<QsaSelArgs>() as u64,
            (args as *const QsaSelArgs).cast(),
        );
        enc.set_buffer(1, Some(scores.0), scores.1);
        enc.set_buffer(2, Some(out_sel.0), out_sel.1);
        enc.set_buffer(3, Some(sel_state.0), sel_state.1);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes 1-TG zero-spin-wait deterministic top-K `SelectionVector` builder across `n_tok`.
    pub fn encode_qsa_selvec_1tg(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaSelBatchArgs,
        scores_all: (&BufferRef, u64),
        out_sel_all: (&BufferRef, u64),
    ) {
        let use_r256 = args.n_tok == 1 || (args.seq_pos0 + args.n_tok) / args.kpool >= 512;
        let (pso, tpg) = if use_r256 {
            (&self.qsa_selvec_top512_1tg_r256_t1024, 1024u64)
        } else {
            (&self.qsa_selvec_top512_1tg, 256u64)
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            mem::size_of::<QsaSelBatchArgs>() as u64,
            (args as *const QsaSelBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(scores_all.0), scores_all.1);
        enc.set_buffer(2, Some(out_sel_all.0), out_sel_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_tok), 1, 1),
            MTLSize::new(tpg, 1, 1),
        );
    }

    /// Encodes L1-cached non-persistent F32 router + shexp_gate + Q8_0 shexp gate/up/SiLU.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ffn_router_shexp(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &RouterShexpArgs,
        w_router: (&BufferRef, u64),
        w_shexp_gate: (&BufferRef, u64),
        wg_shexp: (&BufferRef, u64),
        wu_shexp: (&BufferRef, u64),
        x_mixed: (&BufferRef, u64),
        router_logits: (&BufferRef, u64),
        shexp_gate_out: (&BufferRef, u64),
        shexp_mid_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.ffn_router_shexp);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(w_router.0), w_router.1);
        enc.set_buffer(2, Some(w_shexp_gate.0), w_shexp_gate.1);
        enc.set_buffer(3, Some(wg_shexp.0), wg_shexp.1);
        enc.set_buffer(4, Some(wu_shexp.0), wu_shexp.1);
        enc.set_buffer(5, Some(x_mixed.0), x_mixed.1);
        enc.set_buffer(6, Some(router_logits.0), router_logits.1);
        enc.set_buffer(7, Some(shexp_gate_out.0), shexp_gate_out.1);
        enc.set_buffer(8, Some(shexp_mid_out.0), shexp_mid_out.1);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes L1-cached non-persistent Q8_0 shexp down scaled by sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ffn_shexp_down(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &RouterShexpArgs,
        wd_shexp: (&BufferRef, u64),
        shexp_mid: (&BufferRef, u64),
        shexp_gate: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.ffn_shexp_down);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(wd_shexp.0), wd_shexp.1);
        enc.set_buffer(2, Some(shexp_mid.0), shexp_mid.1);
        enc.set_buffer(3, Some(shexp_gate.0), shexp_gate.1);
        enc.set_buffer(4, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes split-KV Flash-Decoding GQA attention (plus optional reduction dispatch).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnArgs,
        q_in: (&BufferRef, u64),
        gate_in: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_idxs: (&BufferRef, u64),
        part_o: (&BufferRef, u64),
        part_ml: (&BufferRef, u64),
        out_gated: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated
        } else {
            part_o
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_decode);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnArgs>() as u64,
            (args as *const QsaAttnArgs).cast(),
        );
        enc.set_buffer(1, Some(q_in.0), q_in.1);
        enc.set_buffer(2, Some(gate_in.0), gate_in.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_idxs.0), sel_idxs.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml.0), part_ml.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_head * args.n_splits), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o.0, part_ml.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnArgs>() as u64,
                (args as *const QsaAttnArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o.0), part_o.1);
            enc.set_buffer(2, Some(part_ml.0), part_ml.1);
            enc.set_buffer(3, Some(gate_in.0), gate_in.1);
            enc.set_buffer(4, Some(out_gated.0), out_gated.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encodes paged-KV split-KV Flash-Decoding GQA attention (plus optional reduction dispatch).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnArgs,
        q_in: (&BufferRef, u64),
        gate_in: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_idxs: (&BufferRef, u64),
        part_o: (&BufferRef, u64),
        part_ml: (&BufferRef, u64),
        out_gated: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated
        } else {
            part_o
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_decode_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnArgs>() as u64,
            (args as *const QsaAttnArgs).cast(),
        );
        enc.set_buffer(1, Some(q_in.0), q_in.1);
        enc.set_buffer(2, Some(gate_in.0), gate_in.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_idxs.0), sel_idxs.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml.0), part_ml.1);
        enc.set_buffer(8, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_head * args.n_splits), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o.0, part_ml.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnArgs>() as u64,
                (args as *const QsaAttnArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o.0), part_o.1);
            enc.set_buffer(2, Some(part_ml.0), part_ml.1);
            enc.set_buffer(3, Some(gate_in.0), gate_in.1);
            enc.set_buffer(4, Some(out_gated.0), out_gated.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encodes shared-KV grouped GQA Flash-Decoding across `n_tok` (loads K & V once per 8 query heads).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated_all
        } else {
            part_o_all
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_grouped);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnBatchArgs>() as u64,
                (args as *const QsaAttnBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
            enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
            enc.set_buffer(3, Some(gate_all.0), gate_all.1);
            enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encodes paged-KV shared-KV grouped GQA Flash-Decoding across `n_tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped_paged(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated_all
        } else {
            part_o_all
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_grouped_paged);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        enc.set_buffer(8, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnBatchArgs>() as u64,
                (args as *const QsaAttnBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
            enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
            enc.set_buffer(3, Some(gate_all.0), gate_all.1);
            enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encodes double-buffered grouped GQA Flash-Decoding v2 across `n_tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped_v2(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated_all
        } else {
            part_o_all
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_grouped_v2);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnBatchArgs>() as u64,
                (args as *const QsaAttnBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
            enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
            enc.set_buffer(3, Some(gate_all.0), gate_all.1);
            enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Encodes double-buffered paged-KV grouped GQA Flash-Decoding v2 across `n_tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped_paged_v2(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        let out_buf = if args.n_splits == 1 {
            out_gated_all
        } else {
            part_o_all
        };
        enc.set_compute_pipeline_state(&self.qsa_gqa_grouped_paged_v2);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(out_buf.0), out_buf.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        enc.set_buffer(8, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        if args.n_splits > 1 {
            enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
            enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
            enc.set_bytes(
                0,
                mem::size_of::<QsaAttnBatchArgs>() as u64,
                (args as *const QsaAttnBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
            enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
            enc.set_buffer(3, Some(gate_all.0), gate_all.1);
            enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
                MTLSize::new(256, 1, 1),
            );
        }
    }

    /// Stage 2C-4P: Encodes hardware-MMA grouped GQA Flash-Decoding (`BK=32`, falls back to `v2` if `n_splits == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped_mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
    ) {
        if args.n_splits <= 1 {
            self.encode_qsa_gqa_grouped_v2(
                enc,
                args,
                q_all,
                gate_all,
                kv_k_cache,
                kv_v_cache,
                sel_all,
                part_o_all,
                part_ml_all,
                out_gated_all,
            );
            return;
        }
        let pso = if args.kv_mode == 1
            && args.n_head == 16
            && args.n_head_kv == 2
            && args.head_dim == 256
        {
            &self.qsa_gqa_grouped_s14k_5q
        } else {
            &self.qsa_gqa_grouped_mma
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(part_o_all.0), part_o_all.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        if args.kv_mode == 1 && args.n_head == 16 && args.n_head_kv == 2 && args.head_dim == 256 {
            enc.set_buffer(8, Some(part_ml_all.0), 0);
        }
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
        enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
        enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
        enc.set_buffer(3, Some(gate_all.0), gate_all.1);
        enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Stage 2C-4P: Encodes hardware-MMA paged-KV grouped GQA Flash-Decoding (`BK=32`, falls back to `paged_v2` if `n_splits == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qsa_gqa_grouped_paged_mma(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaAttnBatchArgs,
        q_all: (&BufferRef, u64),
        gate_all: (&BufferRef, u64),
        kv_k_cache: (&BufferRef, u64),
        kv_v_cache: (&BufferRef, u64),
        sel_all: (&BufferRef, u64),
        part_o_all: (&BufferRef, u64),
        part_ml_all: (&BufferRef, u64),
        out_gated_all: (&BufferRef, u64),
        page_table: (&BufferRef, u64),
    ) {
        if args.n_splits <= 1 {
            self.encode_qsa_gqa_grouped_paged_v2(
                enc,
                args,
                q_all,
                gate_all,
                kv_k_cache,
                kv_v_cache,
                sel_all,
                part_o_all,
                part_ml_all,
                out_gated_all,
                page_table,
            );
            return;
        }
        let pso = if args.kv_mode == 1
            && args.n_head == 16
            && args.n_head_kv == 2
            && args.head_dim == 256
        {
            &self.qsa_gqa_grouped_paged_s14k_5q
        } else {
            &self.qsa_gqa_grouped_paged_mma
        };
        enc.set_compute_pipeline_state(pso);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(q_all.0), q_all.1);
        enc.set_buffer(2, Some(gate_all.0), gate_all.1);
        enc.set_buffer(3, Some(kv_k_cache.0), kv_k_cache.1);
        enc.set_buffer(4, Some(kv_v_cache.0), kv_v_cache.1);
        enc.set_buffer(5, Some(sel_all.0), sel_all.1);
        enc.set_buffer(6, Some(part_o_all.0), part_o_all.1);
        enc.set_buffer(7, Some(part_ml_all.0), part_ml_all.1);
        enc.set_buffer(8, Some(page_table.0), page_table.1);
        enc.dispatch_thread_groups(
            MTLSize::new(
                u64::from(args.n_head_kv * args.n_splits),
                u64::from(args.n_tok),
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.memory_barrier_with_resources(&[part_o_all.0, part_ml_all.0]);
        enc.set_compute_pipeline_state(&self.qsa_gqa_reduce_batch);
        enc.set_bytes(
            0,
            mem::size_of::<QsaAttnBatchArgs>() as u64,
            (args as *const QsaAttnBatchArgs).cast(),
        );
        enc.set_buffer(1, Some(part_o_all.0), part_o_all.1);
        enc.set_buffer(2, Some(part_ml_all.0), part_ml_all.1);
        enc.set_buffer(3, Some(gate_all.0), gate_all.1);
        enc.set_buffer(4, Some(out_gated_all.0), out_gated_all.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_head), u64::from(args.n_tok), 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// Encodes QSA output projection (`Q5_K [4096, 2048]`).
    pub fn encode_qsa_out_proj(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &QsaOutArgs,
        w_out: (&BufferRef, u64),
        x_in: (&BufferRef, u64),
        blk_out: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.qsa_out_proj);
        enc.set_bytes(
            0,
            mem::size_of::<QsaOutArgs>() as u64,
            (args as *const QsaOutArgs).cast(),
        );
        enc.set_buffer(1, Some(w_out.0), w_out.1);
        enc.set_buffer(2, Some(x_in.0), x_in.1);
        enc.set_buffer(3, Some(blk_out.0), blk_out.1);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes final `output_hc` collapse (`norm -> Q8_0 down -> Q8_0 up_mix -> OFF_MIXED`).
    pub fn encode_output_hc(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &OutputHcArgs,
        w_norm: (&BufferRef, u64),
        w_down: (&BufferRef, u64),
        w_up: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
    ) {
        enc.set_compute_pipeline_state(&self.output_hc_norm);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(w_norm.0), w_norm.1);
        enc.set_buffer(2, Some(scratch.0), scratch.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.hc_mult), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.memory_barrier_with_resources(&[scratch.0]);

        enc.set_compute_pipeline_state(&self.output_hc_down);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(w_down.0), w_down.1);
        enc.set_buffer(2, Some(scratch.0), scratch.1);
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));
        enc.memory_barrier_with_resources(&[scratch.0]);

        enc.set_compute_pipeline_state(&self.output_hc_up_mix);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(w_up.0), w_up.1);
        enc.set_buffer(2, Some(scratch.0), scratch.1);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
    }
}

/// Shared physical GPU KV pool backing all concurrent slots via page-table indirection.
#[cfg(target_os = "macos")]
pub struct PagedKvGpuPool {
    /// Host page allocator, refcounts, prefix map, and LRU eviction queue.
    pub pool: evon_kv::PagedKvPool,
    /// Shared physical K cache (`[n_qsa, 2, total_pages * 64, kv_elem_bytes]`).
    pub kv_k: Buffer,
    /// Shared physical V cache (`[n_qsa, 2, total_pages * 64, kv_elem_bytes]`).
    pub kv_v: Buffer,
    /// Shared physical pooled indexer K cache (`[n_qsa, total_pages * 16, 128 * 2]`).
    pub idx_k_pooled: Buffer,
    /// Number of QSA layers (`10`).
    pub n_qsa: usize,
    /// KV cache encoding mode.
    pub kv_mode: QsaKvMode,
    /// Per-layer KV bytes per token per KV head (`512` for `F16`, `144` for `Q4_0`).
    pub kv_elem_bytes: u64,
}

#[cfg(target_os = "macos")]
impl PagedKvGpuPool {
    /// Allocates the single shared physical KV cache buffers sized by `pool.total_pages()`.
    pub fn new(
        device: &DeviceRef,
        pool: evon_kv::PagedKvPool,
        n_qsa: usize,
        kv_mode: QsaKvMode,
    ) -> Self {
        let opts = MTLResourceOptions::StorageModeShared;
        let zero_buf = |bytes: u64| -> Buffer {
            let len = bytes.max(16);
            let b = device.new_buffer(len, opts);
            // SAFETY: freshly allocated shared buffer of length `len`.
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, len as usize) };
            b
        };
        let kv_elem_bytes = match kv_mode {
            QsaKvMode::F16 => 256 * 2,
            QsaKvMode::HadamardQ4_0 => 144,
        };
        let total_pages = pool.total_pages();
        let phys_max_ctx = total_pages * evon_kv::PAGE_TOKENS;
        let kv_layer_bytes = 2u64 * (phys_max_ctx as u64) * kv_elem_bytes;
        let pooled_layer_bytes = (total_pages * (evon_kv::PAGE_TOKENS / 4) * 128 * 2) as u64;
        Self {
            pool,
            kv_k: zero_buf(kv_layer_bytes * (n_qsa as u64)),
            kv_v: zero_buf(kv_layer_bytes * (n_qsa as u64)),
            idx_k_pooled: zero_buf(pooled_layer_bytes * (n_qsa as u64)),
            n_qsa,
            kv_mode,
            kv_elem_bytes,
        }
    }

    /// Total physical pages allocated.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.pool.total_pages()
    }

    /// Physical token stride per KV head (`total_pages * 64`).
    #[must_use]
    pub fn phys_max_ctx(&self) -> usize {
        self.pool.total_pages() * evon_kv::PAGE_TOKENS
    }

    /// Byte stride between QSA layers in `kv_k` / `kv_v`.
    #[must_use]
    pub fn kv_layer_bytes(&self) -> u64 {
        2u64 * (self.phys_max_ctx() as u64) * self.kv_elem_bytes
    }

    /// Byte stride between QSA layers in `idx_k_pooled`.
    #[must_use]
    pub fn pooled_layer_bytes(&self) -> u64 {
        (self.pool.total_pages() * (evon_kv::PAGE_TOKENS / 4) * 128 * 2) as u64
    }

    /// Total GPU unified memory backing `kv_k`, `kv_v`, and `idx_k_pooled`.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        self.kv_k.length() + self.kv_v.length() + self.idx_k_pooled.length()
    }

    /// Copies one physical 64-token KV page (K, V, and 16 pooled indexer keys) across all QSA layers.
    pub fn encode_copy_page(&self, cb: &CommandBufferRef, src_pid: u32, dst_pid: u32) {
        let blit = cb.new_blit_command_encoder();
        let phys_max_ctx = self.phys_max_ctx() as u64;
        let kv_layer_bytes = self.kv_layer_bytes();
        let pooled_layer_bytes = self.pooled_layer_bytes();
        let page_tok = evon_kv::PAGE_TOKENS as u64;
        let page_kv_bytes = page_tok * self.kv_elem_bytes;
        let page_pool_bytes = ((evon_kv::PAGE_TOKENS / 4) * 128 * 2) as u64;
        let src_p = u64::from(src_pid);
        let dst_p = u64::from(dst_pid);

        for qs in 0..(self.n_qsa as u64) {
            for kh in 0..2u64 {
                let head_base = qs * kv_layer_bytes + kh * phys_max_ctx * self.kv_elem_bytes;
                let src_off = head_base + src_p * page_kv_bytes;
                let dst_off = head_base + dst_p * page_kv_bytes;
                blit.copy_from_buffer(&self.kv_k, src_off, &self.kv_k, dst_off, page_kv_bytes);
                blit.copy_from_buffer(&self.kv_v, src_off, &self.kv_v, dst_off, page_kv_bytes);
            }
            let p_base = qs * pooled_layer_bytes;
            blit.copy_from_buffer(
                &self.idx_k_pooled,
                p_base + src_p * page_pool_bytes,
                &self.idx_k_pooled,
                p_base + dst_p * page_pool_bytes,
                page_pool_bytes,
            );
        }
        blit.end_encoding();
    }
}

/// Lightweight single-entry recurrent state snapshot for zero-copy shared prompt prefixes.
#[cfg(target_os = "macos")]
pub struct RecurrentPrefixCache {
    /// DeltaNet SSM state snapshot (`30 * 32 * 128 * 128 * f32` = `60 MiB`).
    pub ssm_state: Buffer,
    /// Active DeltaNet conv state snapshot (`30 * 3 * 8192 * f32` = `2.8125 MiB`).
    pub conv_state: Buffer,
    /// PLE dilated causal conv state snapshot (`9 * 8192 * f32` = `0.28125 MiB`).
    pub ple_conv_state: Buffer,
    /// QSA rolling raw indexer K ring snapshot (`10 * 4 * 128 * f32` = `20 KiB`).
    pub idx_k_ring: Buffer,
    /// Exact cached prefix tokens (always a multiple of `evon_kv::PAGE_TOKENS = 64`).
    pub tokens: Vec<u32>,
    /// Chained FNV-1a 64-bit hashes per 64-token page (`len() == tokens.len() / 64`).
    pub page_hashes: Vec<u64>,
}

#[cfg(target_os = "macos")]
impl RecurrentPrefixCache {
    /// Allocates unified-memory snapshot buffers for one hot shared prompt prefix.
    pub fn new(device: &DeviceRef, n_gdn: usize, n_qsa: usize) -> Self {
        let opts = MTLResourceOptions::StorageModeShared;
        let zero_buf = |bytes: u64| -> Buffer {
            let len = bytes.max(16);
            let b = device.new_buffer(len, opts);
            // SAFETY: freshly allocated shared buffer of length `len`.
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, len as usize) };
            b
        };
        Self {
            ssm_state: zero_buf((n_gdn * 32 * 16_384 * 4) as u64),
            conv_state: zero_buf((n_gdn * 3 * 8192 * 4) as u64),
            ple_conv_state: zero_buf(9 * 8192 * 4),
            idx_k_ring: zero_buf((n_qsa * 4 * 128 * 4) as u64),
            tokens: Vec::new(),
            page_hashes: Vec::new(),
        }
    }

    /// Total unified memory bytes held by the recurrent prefix snapshot.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        self.ssm_state.length()
            + self.conv_state.length()
            + self.ple_conv_state.length()
            + self.idx_k_ring.length()
    }

    /// Drops the cached token/hash metadata (buffers remain allocated for reuse).
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.page_hashes.clear();
    }

    /// Computes deterministic chained 64-bit FNV-1a hashes for each full 64-token page.
    #[must_use]
    pub fn chained_page_hashes(tokens: &[u32]) -> Vec<u64> {
        let n_pages = tokens.len() / evon_kv::PAGE_TOKENS;
        let mut hashes = Vec::with_capacity(n_pages);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for chunk in tokens.chunks_exact(evon_kv::PAGE_TOKENS) {
            for &t in chunk {
                for b in t.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            hashes.push(h);
        }
        hashes
    }
}

/// Complete single-CommandBuffer 40-layer Qwen4-35B-A3B (`qwen4exp`) Metal execution state.
#[cfg(target_os = "macos")]
pub struct Qwen4MetalState {
    /// Per-layer descriptors buffer (`40 * sizeof(PersistentMoeLayerDesc)`).
    pub descs_buf: Buffer,
    /// Persistent scratch buffer (`43_008` floats ≈ `168 KiB`).
    pub scratch: Buffer,
    /// Double-buffered DeltaNet conv states (`30 * 3 * 8192` floats).
    pub conv_a: Buffer,
    /// Double-buffered DeltaNet conv states (`30 * 3 * 8192` floats).
    pub conv_b: Buffer,
    /// DeltaNet SSM states (`30 * 32 * 128 * 128` floats = `60 MiB`).
    pub ssm_state: Buffer,
    /// Device-scope grid barrier state (`64` u32s).
    pub bar_state: Buffer,
    /// PLE dilated causal conv state (`9 * 8192` floats).
    pub ple_conv_state: Buffer,
    /// PLE input embedding staging buffer (`2048` floats).
    pub ple_emb_buf: Buffer,
    /// PLE intermediate key (`8192` floats).
    pub ple_key_buf: Buffer,
    /// PLE intermediate value (`2048` floats).
    pub ple_val_buf: Buffer,
    /// QSA KV cache (`K`, `10` layers).
    pub kv_k: Buffer,
    /// QSA KV cache (`V`, `10` layers).
    pub kv_v: Buffer,
    /// QSA rolling raw indexer K ring (`10 * 4 * 128` floats).
    pub idx_k_ring: Buffer,
    /// QSA pooled indexer K cache (`10 * (max_ctx/4) * 128` f16).
    pub idx_k_pooled: Buffer,
    /// Logical-to-physical KV page table (`u32[max_ctx.div_ceil(64)]`, `16 B` stub in linear mode).
    pub page_table: Buffer,
    /// QSA temporary buffers (`q_full[8192]`, `k[512]`, `v[512]`, `idx_q_raw[512]`, `q[4096]`, `gate[4096]`, `idx_q[512]`, `attn_gated[4096]`, `part_o[64*256]`, `part_ml[64*2]`).
    pub qsa_tmp: Buffer,
    /// QSA indexer pool scores (`max_ctx/4` floats).
    pub idx_scores: Buffer,
    /// QSA `SelectionVector` output buffer (`n_sel_padded` i32s).
    pub sel_idxs: Buffer,
    /// Multi-TG `selvec_top512` barrier & histogram state (`256` u32s).
    pub sel_state: Buffer,
    /// Output logits buffer (`248_320` floats).
    pub logits: Buffer,
    /// Per-head partial `sum(y^2)` slots (`128` floats = `32 heads × 4 sub-TGs`, deterministic EVDN).
    pub gdn_y_sq: Buffer,
    /// Maximum context length allocated.
    pub max_ctx: usize,
    /// Number of QSA layers (`10`).
    pub n_qsa: usize,
    /// KV cache encoding mode.
    pub kv_mode: QsaKvMode,
    /// Toggle ping-pong conv state buffer.
    pub conv_flip: bool,
    /// Per-layer KV bytes per token per KV head (`512` for `F16`, `144` for `Q4_0`).
    pub kv_elem_bytes: u64,
}

#[cfg(target_os = "macos")]
impl Qwen4MetalState {
    /// Allocates all unified-memory buffers for the full 40L Qwen4-35B-A3B forward pass.
    pub fn new(
        device: &DeviceRef,
        layer_descs: &[PersistentMoeLayerDesc],
        n_gdn: usize,
        n_qsa: usize,
        max_ctx: usize,
        kv_mode: QsaKvMode,
        n_vocab: usize,
    ) -> Self {
        let opts = MTLResourceOptions::StorageModeShared;
        let zero_buf = |bytes: u64| -> Buffer {
            let b = device.new_buffer(bytes.max(16), opts);
            // SAFETY: freshly allocated shared buffer of length `bytes`.
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, bytes.max(16) as usize) };
            b
        };
        let descs_buf = device.new_buffer_with_data(
            layer_descs.as_ptr().cast(),
            mem::size_of_val(layer_descs) as u64,
            opts,
        );
        let kv_elem_bytes = match kv_mode {
            QsaKvMode::F16 => 256 * 2,
            QsaKvMode::HadamardQ4_0 => 144,
        };
        let kv_layer_bytes = 2u64 * (max_ctx as u64) * kv_elem_bytes;
        let n_pools_max = (max_ctx / 4).max(1);
        let conv_bytes = (n_gdn * 3 * 8192 * 4) as u64;
        let ssm_bytes = (n_gdn * 32 * 16_384 * 4) as u64;

        Self {
            descs_buf,
            scratch: zero_buf((moe_scratch_layout::TOTAL_MOE_FLOATS * 4) as u64),
            conv_a: zero_buf(conv_bytes),
            conv_b: zero_buf(conv_bytes),
            ssm_state: zero_buf(ssm_bytes),
            bar_state: zero_buf(64 * 4),
            ple_conv_state: zero_buf(9 * 8192 * 4),
            ple_emb_buf: zero_buf(2048 * 4),
            ple_key_buf: zero_buf(8192 * 4),
            ple_val_buf: zero_buf(2048 * 4),
            kv_k: zero_buf(kv_layer_bytes * (n_qsa as u64)),
            kv_v: zero_buf(kv_layer_bytes * (n_qsa as u64)),
            idx_k_ring: zero_buf((n_qsa * 4 * 128 * 4) as u64),
            idx_k_pooled: zero_buf((n_qsa * n_pools_max * 128 * 2) as u64),
            page_table: zero_buf(16),
            qsa_tmp: zero_buf(88_576 * 4),
            idx_scores: zero_buf((n_pools_max * 4) as u64),
            sel_idxs: zero_buf(2080 * 4),
            sel_state: zero_buf(256 * 4),
            logits: zero_buf((n_vocab * 4) as u64),
            gdn_y_sq: zero_buf(128 * 4),
            max_ctx,
            n_qsa,
            kv_mode,
            conv_flip: false,
            kv_elem_bytes,
        }
    }

    /// Allocates a concurrent slot backed by a shared [`PagedKvGpuPool`]: skips private
    /// `kv_k`/`kv_v`/`idx_k_pooled` allocations and allocates a compact `page_table` buffer.
    pub fn new_paged_slot(
        device: &DeviceRef,
        layer_descs: &[PersistentMoeLayerDesc],
        n_gdn: usize,
        n_qsa: usize,
        max_ctx: usize,
        kv_mode: QsaKvMode,
        n_vocab: usize,
    ) -> Self {
        let opts = MTLResourceOptions::StorageModeShared;
        let zero_buf = |bytes: u64| -> Buffer {
            let b = device.new_buffer(bytes.max(16), opts);
            // SAFETY: freshly allocated shared buffer of length `bytes`.
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, bytes.max(16) as usize) };
            b
        };
        let descs_buf = device.new_buffer_with_data(
            layer_descs.as_ptr().cast(),
            mem::size_of_val(layer_descs) as u64,
            opts,
        );
        let kv_elem_bytes = match kv_mode {
            QsaKvMode::F16 => 256 * 2,
            QsaKvMode::HadamardQ4_0 => 144,
        };
        let max_pages = max_ctx.div_ceil(evon_kv::PAGE_TOKENS).max(1);
        let conv_bytes = (n_gdn * 3 * 8192 * 4) as u64;
        let ssm_bytes = (n_gdn * 32 * 16_384 * 4) as u64;

        Self {
            descs_buf,
            scratch: zero_buf((moe_scratch_layout::TOTAL_MOE_FLOATS * 4) as u64),
            conv_a: zero_buf(conv_bytes),
            conv_b: zero_buf(conv_bytes),
            ssm_state: zero_buf(ssm_bytes),
            bar_state: zero_buf(64 * 4),
            ple_conv_state: zero_buf(9 * 8192 * 4),
            ple_emb_buf: zero_buf(2048 * 4),
            ple_key_buf: zero_buf(8192 * 4),
            ple_val_buf: zero_buf(2048 * 4),
            kv_k: zero_buf(16),
            kv_v: zero_buf(16),
            idx_k_ring: zero_buf((n_qsa * 4 * 128 * 4) as u64),
            idx_k_pooled: zero_buf(16),
            page_table: zero_buf((max_pages * 4) as u64),
            qsa_tmp: zero_buf(16),
            idx_scores: zero_buf(16),
            sel_idxs: zero_buf(16),
            sel_state: zero_buf(16),
            logits: zero_buf((n_vocab.min(1) * 4).max(16) as u64),
            gdn_y_sq: zero_buf(16),
            max_ctx,
            n_qsa,
            kv_mode,
            conv_flip: false,
            kv_elem_bytes,
        }
    }

    /// Writes a single `logical_page -> phys_page` mapping into the GPU page table buffer.
    pub fn write_page_table_entry(&self, logical_page: usize, phys_page: u32) {
        let cap = (self.page_table.length() as usize) / 4;
        assert!(logical_page < cap, "page_table logical_page out of bounds");
        // SAFETY: bounds checked above against shared `page_table` buffer.
        unsafe {
            self.page_table
                .contents()
                .cast::<u32>()
                .add(logical_page)
                .write(phys_page);
        }
    }

    /// Resets all recurrent DeltaNet, PLE conv, and indexer ring states for a fresh sequence.
    pub fn reset(&mut self) {
        let clear = |b: &Buffer| unsafe {
            std::ptr::write_bytes(b.contents().cast::<u8>(), 0, b.length() as usize);
        };
        clear(&self.conv_a);
        clear(&self.conv_b);
        clear(&self.ssm_state);
        clear(&self.bar_state);
        clear(&self.ple_conv_state);
        clear(&self.idx_k_ring);
        clear(&self.idx_k_pooled);
        clear(&self.sel_state);
        self.conv_flip = false;
    }

    /// Copies the gathered 2048-float PLE embedding vector into the staged shared buffer.
    pub fn write_ple_emb(&self, emb: &[f32]) {
        assert_eq!(emb.len(), 2048);
        // SAFETY: `ple_emb_buf` holds 2048 floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                emb.as_ptr(),
                self.ple_emb_buf.contents().cast::<f32>(),
                2048,
            );
        }
    }

    /// Returns the total QSA KV + pooled indexer + DeltaNet state bytes allocated.
    #[must_use]
    pub fn state_bytes(&self) -> u64 {
        self.kv_k.length()
            + self.kv_v.length()
            + self.idx_k_pooled.length()
            + self.idx_k_ring.length()
            + self.page_table.length()
            + self.ssm_state.length()
            + self.conv_a.length()
            + self.conv_b.length()
            + self.ple_conv_state.length()
    }

    /// Encodes a complete 40-layer Qwen4-35B-A3B decode forward pass into ONE `ComputeCommandEncoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward(
        &mut self,
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        token_id: u32,
        seq_pos: u32,
        pos_4d: [i32; 4],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
        pre_moe_tpg: u64,
    ) {
        self.encode_full_40l_forward_ex(
            ctx,
            enc,
            weights,
            layer_descs,
            qsa_layers,
            ple,
            head,
            token_id,
            seq_pos,
            pos_4d,
            rope_sections,
            rope_freq_base,
            top_k_budget,
            kpool,
            n_expert,
            top_k_exp,
            rms_eps,
            pre_moe_tpg,
            true,
            None,
        );
    }

    /// Extended 40-layer forward pass supporting optional `output_hc + lm_head` skip (prefill)
    /// and in-encoder `blk.39` `OFF_RES_HC` tap for the `blk.40` MTP draft layer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_ex(
        &mut self,
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        token_id: u32,
        seq_pos: u32,
        pos_4d: [i32; 4],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
        pre_moe_tpg: u64,
        compute_logits: bool,
        save_h_out: Option<(&BufferRef, u64)>,
    ) {
        let qsa_ple = ctx.qsa_ple();
        let moe = ctx.moe();
        let mega = ctx.mega();
        let (conv_in, conv_out) = if !self.conv_flip {
            (&self.conv_a, &self.conv_b)
        } else {
            (&self.conv_b, &self.conv_a)
        };
        let scratch = &self.scratch;
        let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64;
        let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64;
        let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64;
        let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64;
        let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64;

        // Byte layout inside `self.qsa_tmp` (f32 elements):
        let qt = &self.qsa_tmp;
        let o_qfull = 0u64;
        let o_k = 8192u64 * 4;
        let o_v = (8192 + 512) * 4;
        let o_iq_raw = (8192 + 1024) * 4;
        let o_q = (8192 + 1536) * 4;
        let o_gate = (8192 + 1536 + 4096) * 4;
        let o_iq = (8192 + 1536 + 8192) * 4;
        let o_attn_gated = (8192 + 1536 + 8192 + 512) * 4;
        let o_part_o = (8192 + 1536 + 8192 + 512 + 4096) * 4;
        let o_part_ml = (8192 + 1536 + 8192 + 512 + 4096 + 65_536) * 4;

        // 0. IQ4_NL token embedding + 4-stream HC init + fused blk.0.hc_attn_norm
        let emb_args = TokEmbdArgs {
            token_id,
            n_embd: 2048,
            hc_mult: 4,
            fuse_hc_norm: 1,
            rms_eps,
            _pad: 0,
        };
        qsa_ple.encode_token_embd(
            enc,
            &emb_args,
            (weights, head.token_embd_off),
            (weights, layer_descs[0].hc_attn_norm_off),
            (scratch, 0),
        );

        let kv_layer_bytes = 2u64 * (self.max_ctx as u64) * self.kv_elem_bytes;
        let ring_layer_bytes = (4 * 128 * 4) as u64;
        let pooled_layer_bytes = ((self.max_ctx / 4).max(1) * 128 * 2) as u64;

        let n_kv = seq_pos + 1;
        let n_pool = n_kv / kpool;
        let n_top_pool = top_k_budget / kpool;
        let tail_len = n_kv - n_pool * kpool;
        let n_sel_raw = n_top_pool.min(n_pool) * kpool + tail_len;
        let n_sel_padded = n_sel_raw.div_ceil(32) * 32;
        let n_splits = if n_sel_padded > 512 {
            16u32
        } else if n_sel_padded > 256 {
            8u32
        } else if n_sel_padded > 128 {
            4u32
        } else {
            1u32
        };

        for (il, desc) in layer_descs.iter().enumerate() {
            let is_ple = ple.is_some_and(|p| p.layer_idx == il);
            if is_ple {
                // Finalize previous layer's FFN HC_POST before PLE modifies OFF_RES_HC.
                let fin_prev = PersistentLayerStepArgs {
                    layer_idx: (il - 1) as u32,
                    n_tgs: 32,
                    n_expert,
                    top_k: top_k_exp,
                    do_prev_ffn_hc_post: 1,
                    finalize_only: 1,
                    rms_eps,
                    phase_mode: PHASE_FULL_LAYER,
                };
                moe.encode_persistent_layer_pre_moe(
                    enc,
                    &fin_prev,
                    (&self.descs_buf, 0),
                    (weights, 0),
                    (scratch, 0),
                    (conv_in, 0),
                    (conv_out, 0),
                    (&self.ssm_state, 0),
                    (&self.bar_state, 0),
                    pre_moe_tpg,
                );

                let p = ple.unwrap();
                qsa_ple.encode_ple_proj(
                    enc,
                    &PleProjArgs {
                        n_embd: 2048,
                        hc_mult: 4,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (weights, p.key_off),
                    (weights, p.value_off),
                    (&self.ple_emb_buf, 0),
                    (&self.ple_key_buf, 0),
                    (&self.ple_val_buf, 0),
                );
                qsa_ple.encode_ple_gate_conv(
                    enc,
                    &PleGateConvArgs {
                        n_embd: 2048,
                        hc_mult: 4,
                        conv_kernel: 4,
                        ngram_size: 3,
                        fuse_hc_norm: 1,
                        rms_eps,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    (&self.ple_key_buf, 0),
                    (&self.ple_val_buf, 0),
                    (weights, p.norm_key_off),
                    (weights, p.norm_query_off),
                    (weights, p.norm_conv_off),
                    (weights, p.conv1d_off),
                    (weights, desc.hc_attn_norm_off),
                    (&self.ple_conv_state, 0),
                    (scratch, 0),
                );
            }

            if desc.is_recr != 0 {
                // DeltaNet layer: single persistent dense-core + router dispatch.
                let step = PersistentLayerStepArgs {
                    layer_idx: il as u32,
                    n_tgs: 32,
                    n_expert,
                    top_k: top_k_exp,
                    do_prev_ffn_hc_post: u32::from(il > 0 && !is_ple),
                    finalize_only: 0,
                    rms_eps,
                    phase_mode: PHASE_FULL_LAYER,
                };
                moe.encode_persistent_layer_pre_moe(
                    enc,
                    &step,
                    (&self.descs_buf, 0),
                    (weights, 0),
                    (scratch, 0),
                    (conv_in, 0),
                    (conv_out, 0),
                    (&self.ssm_state, 0),
                    (&self.bar_state, 0),
                    pre_moe_tpg,
                );
            } else {
                // QSA full-attention layer:
                // (a) HC attn pre-mix -> OFF_MIXED
                let pre = PersistentLayerStepArgs {
                    layer_idx: il as u32,
                    n_tgs: 32,
                    n_expert,
                    top_k: top_k_exp,
                    do_prev_ffn_hc_post: u32::from(il > 0 && !is_ple),
                    finalize_only: 0,
                    rms_eps,
                    phase_mode: PHASE_ATTN_PRE_ONLY,
                };
                moe.encode_persistent_layer_pre_moe(
                    enc,
                    &pre,
                    (&self.descs_buf, 0),
                    (weights, 0),
                    (scratch, 0),
                    (conv_in, 0),
                    (conv_out, 0),
                    (&self.ssm_state, 0),
                    (&self.bar_state, 0),
                    pre_moe_tpg,
                );

                // (b) QSA Q/gate/K/V + indexer q/k projections
                let q = qsa_layers
                    .iter()
                    .find(|x| x.layer_idx == il)
                    .expect("missing QSA layer offsets");
                let qs = q.qsa_slot as u64;
                qsa_ple.encode_qsa_qkv_idx_proj(
                    enc,
                    &QsaProjArgs {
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
                    (scratch, off_mixed),
                    (qt, o_qfull),
                    (qt, o_k),
                    (qt, o_v),
                    (qt, o_iq_raw),
                    (&self.idx_k_ring, qs * ring_layer_bytes),
                );

                // (c) Norm + IMRoPE + optional Hadamard-256 + KV write + k-pool update
                qsa_ple.encode_qsa_prep(
                    enc,
                    &QsaPrepArgs {
                        seq_pos,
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
                        pos: pos_4d,
                        sections: rope_sections,
                    },
                    (qt, o_qfull),
                    (qt, o_k),
                    (qt, o_v),
                    (qt, o_iq_raw),
                    (&self.idx_k_ring, qs * ring_layer_bytes),
                    (weights, q.q_norm_off),
                    (weights, q.k_norm_off),
                    (weights, q.idx_q_norm_off),
                    (weights, q.idx_k_norm_off),
                    (qt, o_q),
                    (qt, o_gate),
                    (qt, o_iq),
                    (&self.kv_k, qs * kv_layer_bytes),
                    (&self.kv_v, qs * kv_layer_bytes),
                    (&self.idx_k_pooled, qs * pooled_layer_bytes),
                );

                // (d) Indexer pool scoring (only when context exceeds top_k budget) + SelectionVector
                if n_pool > n_top_pool {
                    qsa_ple.encode_qsa_idx_score(
                        enc,
                        &QsaIdxScoreArgs {
                            n_pool,
                            n_idx_head: 4,
                            idx_dim: 128,
                            scale: 1.0 / 128.0f32.sqrt(),
                        },
                        (qt, o_iq),
                        (&self.idx_k_pooled, qs * pooled_layer_bytes),
                        (&self.idx_scores, 0),
                    );
                }
                if n_pool > 2048 {
                    qsa_ple.encode_qsa_selvec(
                        enc,
                        &QsaSelArgs {
                            seq_pos,
                            kpool,
                            n_top_pool,
                            n_sel_padded,
                        },
                        (&self.idx_scores, 0),
                        (&self.sel_idxs, 0),
                        (&self.sel_state, 0),
                    );
                } else {
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: 1,
                            score_stride: (self.max_ctx / 4).max(1) as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&self.idx_scores, 0),
                        (&self.sel_idxs, 0),
                    );
                }

                // (e) Use 16-head Flash-Decoding for short ctx (<=256 -> 16-64 TGs) and Shared-KV Grouped GQA for >256
                if n_sel_padded <= 256 {
                    qsa_ple.encode_qsa_gqa(
                        enc,
                        &QsaAttnArgs {
                            max_ctx: self.max_ctx as u32,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            n_sel_padded,
                            n_splits,
                            kv_mode: self.kv_mode as u32,
                            kq_scale: 1.0 / 16.0,
                        },
                        (qt, o_q),
                        (qt, o_gate),
                        (&self.kv_k, qs * kv_layer_bytes),
                        (&self.kv_v, qs * kv_layer_bytes),
                        (&self.sel_idxs, 0),
                        (qt, o_part_o),
                        (qt, o_part_ml),
                        (qt, o_attn_gated),
                    );
                } else {
                    qsa_ple.encode_qsa_gqa_grouped(
                        enc,
                        &QsaAttnBatchArgs {
                            max_ctx: self.max_ctx as u32,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            seq_pos0: seq_pos,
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
                        },
                        (qt, o_q),
                        (qt, o_gate),
                        (&self.kv_k, qs * kv_layer_bytes),
                        (&self.kv_v, qs * kv_layer_bytes),
                        (&self.sel_idxs, 0),
                        (qt, o_part_o),
                        (qt, o_part_ml),
                        (qt, o_attn_gated),
                    );
                }

                qsa_ple.encode_qsa_out_proj(
                    enc,
                    &QsaOutArgs { k: 4096, n: 2048 },
                    (weights, q.attn_out_off),
                    (qt, o_attn_gated),
                    (scratch, off_blk_out),
                );

                // (f) Attn HC_POST + hc_ffn_norm + FFN HC + router + shexp
                let post = PersistentLayerStepArgs {
                    layer_idx: il as u32,
                    n_tgs: 32,
                    n_expert,
                    top_k: top_k_exp,
                    do_prev_ffn_hc_post: 0,
                    finalize_only: 0,
                    rms_eps,
                    phase_mode: PHASE_ATTN_POST_AND_FFN,
                };
                moe.encode_persistent_layer_pre_moe(
                    enc,
                    &post,
                    (&self.descs_buf, 0),
                    (weights, 0),
                    (scratch, 0),
                    (conv_in, 0),
                    (conv_out, 0),
                    (&self.ssm_state, 0),
                    (&self.bar_state, 0),
                    pre_moe_tpg,
                );
            }

            // Shared sparse MoE FFN (identical across all 40 layers)
            moe.encode_gate_up_silu(
                enc,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (weights, desc.ffn_gate_exps_off),
                (weights, desc.ffn_up_exps_off),
                (scratch, off_mixed),
                (scratch, off_exp_ids),
                (scratch, off_moe_mid),
                32,
                512,
            );

            moe.encode_down_merge(
                enc,
                &MoeDownMergeArgs {
                    k: desc.n_ff_exp,
                    n: 2048,
                    top_k: top_k_exp,
                    dtype: desc.moe_down_dtype,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: desc.moe_down_exp_bytes,
                },
                (weights, desc.ffn_down_exps_off),
                (scratch, off_moe_mid),
                (scratch, off_exp_ids),
                (scratch, off_exp_w),
                (scratch, off_blk_out),
                (scratch, off_blk_out),
                64,
                256,
            );
        }

        // Final layer FFN HC_POST
        let fin = PersistentLayerStepArgs {
            layer_idx: (layer_descs.len() - 1) as u32,
            n_tgs: 32,
            n_expert,
            top_k: top_k_exp,
            do_prev_ffn_hc_post: 1,
            finalize_only: 1,
            rms_eps,
            phase_mode: PHASE_FULL_LAYER,
        };
        moe.encode_persistent_layer_pre_moe(
            enc,
            &fin,
            (&self.descs_buf, 0),
            (weights, 0),
            (scratch, 0),
            (conv_in, 0),
            (conv_out, 0),
            (&self.ssm_state, 0),
            (&self.bar_state, 0),
            pre_moe_tpg,
        );

        // Optional in-encoder tap of finalized blk.39 OFF_RES_HC [8192] for blk.40 MTP.
        if let Some(dst) = save_h_out {
            qsa_ple.encode_copy_f32(enc, (scratch, 0), dst, 8192);
        }

        if compute_logits {
            // Final output_hc collapse (Q8_0 down/up) -> OFF_MIXED -> lm_head (Q5_K)
            qsa_ple.encode_output_hc(
                enc,
                &OutputHcArgs {
                    n_embd: 2048,
                    hc_mult: 4,
                    hc_lr: 256,
                    rms_eps,
                },
                (weights, head.output_hc_norm_off),
                (weights, head.output_hc_down_off),
                (weights, head.output_hc_up_off),
                (scratch, 0),
            );

            mega.encode_mv_q5_k(
                enc,
                (weights, head.output_weight_off),
                (scratch, off_mixed),
                (&self.logits, 0),
                2048,
                248_320,
                true,
            );
        }
        self.conv_flip = !self.conv_flip;
    }

    /// Encodes a complete 40-layer Qwen4-35B-A3B decode forward pass using the
    /// L1-cached non-persistent `MegaPipelines` dense core (no `coherent(device)`,
    /// no device grid barriers, no redundant serial `memory_barrier_with_resources`),
    /// template-specialized sparse MoE IQ kernels, deduplicated QSA QKV, vectorized
    /// `Q4_0` Flash-Decoding GQA, and 32-TG parallel exact top-512 `SelectionVector`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_fast(
        &mut self,
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        token_id: u32,
        seq_pos: u32,
        pos_4d: [i32; 4],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
    ) {
        self.encode_full_40l_forward_fast_ex(
            ctx,
            enc,
            weights,
            layer_descs,
            qsa_layers,
            ple,
            head,
            token_id,
            seq_pos,
            pos_4d,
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

    /// High-occupancy L1-cached 40-layer forward pass with optional `MTLDispatchType::Concurrent`
    /// explicit resource barriers (overlapping `qkvz ∥ ba` and `shexp_down ∥ route_top8 -> moe_gu`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_40l_forward_fast_ex(
        &mut self,
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        layer_descs: &[PersistentMoeLayerDesc],
        qsa_layers: &[QsaLayerOffsets],
        ple: Option<&PleLayerOffsets>,
        head: &ModelHeadOffsets,
        token_id: u32,
        seq_pos: u32,
        pos_4d: [i32; 4],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        rms_eps: f32,
        concurrent: bool,
    ) {
        let bar = |e: &ComputeCommandEncoderRef, bufs: &[&BufferRef]| {
            if concurrent {
                match bufs.len() {
                    1 => e.memory_barrier_with_resources(&[bufs[0]]),
                    2 => e.memory_barrier_with_resources(&[bufs[0], bufs[1]]),
                    4 => e.memory_barrier_with_resources(&[bufs[0], bufs[1], bufs[2], bufs[3]]),
                    _ => unreachable!("bar expects 1, 2, or 4 buffers"),
                }
            }
        };
        let qsa_ple = ctx.qsa_ple();
        let moe = ctx.moe();
        let mega = ctx.mega();
        let (conv_in, conv_out) = if !self.conv_flip {
            (&self.conv_a, &self.conv_b)
        } else {
            (&self.conv_b, &self.conv_a)
        };
        let scratch = &self.scratch;
        let off_res_hc = (moe_scratch_layout::OFF_RES_HC * 4) as u64;
        let off_xn = (moe_scratch_layout::OFF_XN * 4) as u64;
        let off_lo = (moe_scratch_layout::OFF_LO * 4) as u64;
        let off_inj = (moe_scratch_layout::OFF_INJ * 4) as u64;
        let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64;
        let off_qkvz = (moe_scratch_layout::OFF_QKVZ * 4) as u64;
        let off_ba = (moe_scratch_layout::OFF_BA * 4) as u64;
        let off_gdn_out = (moe_scratch_layout::OFF_GDN_OUT * 4) as u64;
        let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64;
        let off_shexp_mid = (moe_scratch_layout::OFF_SHEXP_MID * 4) as u64;
        let off_router_logit = (moe_scratch_layout::OFF_ROUTER_LOGIT * 4) as u64;
        let off_shexp_gate = (moe_scratch_layout::OFF_SHEXP_GATE * 4) as u64;
        let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64;
        let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64;
        let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64;

        let qt = &self.qsa_tmp;
        let o_qfull = 0u64;
        let o_k = 8192u64 * 4;
        let o_v = (8192 + 512) * 4;
        let o_iq_raw = (8192 + 1024) * 4;
        let o_q = (8192 + 1536) * 4;
        let o_gate = (8192 + 1536 + 4096) * 4;
        let o_iq = (8192 + 1536 + 8192) * 4;
        let o_attn_gated = (8192 + 1536 + 8192 + 512) * 4;
        let o_part_o = (8192 + 1536 + 8192 + 512 + 4096) * 4;
        let o_part_ml = (8192 + 1536 + 8192 + 512 + 4096 + 65_536) * 4;

        // 0. IQ4_NL token embedding + 4-stream HC init + fused blk.0.hc_attn_norm
        qsa_ple.encode_token_embd(
            enc,
            &TokEmbdArgs {
                token_id,
                n_embd: 2048,
                hc_mult: 4,
                fuse_hc_norm: 1,
                rms_eps,
                _pad: 0,
            },
            (weights, head.token_embd_off),
            (weights, layer_descs[0].hc_attn_norm_off),
            (scratch, 0),
        );
        bar(enc, &[scratch]);

        let kv_layer_bytes = 2u64 * (self.max_ctx as u64) * self.kv_elem_bytes;
        let ring_layer_bytes = (4 * 128 * 4) as u64;
        let pooled_layer_bytes = ((self.max_ctx / 4).max(1) * 128 * 2) as u64;
        let n_kv = seq_pos + 1;
        let n_pool = n_kv / kpool;
        let n_top_pool = top_k_budget / kpool;
        let tail_len = n_kv - n_pool * kpool;
        let n_sel_raw = n_top_pool.min(n_pool) * kpool + tail_len;
        let n_sel_padded = n_sel_raw.div_ceil(32) * 32;
        let n_splits = if n_sel_padded > 512 {
            16u32
        } else if n_sel_padded > 256 {
            8u32
        } else if n_sel_padded > 128 {
            4u32
        } else {
            1u32
        };

        for (il, desc) in layer_descs.iter().enumerate() {
            let is_ple = ple.is_some_and(|p| p.layer_idx == il);
            if il > 0 {
                // Fuse previous layer's FFN HC_POST + current layer's hc_attn_norm.
                // On PLE layer (blk.1), PLE modifies OFF_RES_HC before hc_attn_norm.
                if is_ple {
                    mega.encode_mega_hc_post_norm(
                        enc,
                        (scratch, off_res_hc),
                        (scratch, off_blk_out),
                        (scratch, off_inj),
                        (weights, desc.hc_attn_norm_off),
                        (scratch, off_xn),
                        2048,
                        4,
                        rms_eps,
                    );
                    bar(enc, &[scratch]);
                    let p = ple.unwrap();
                    qsa_ple.encode_ple_proj(
                        enc,
                        &PleProjArgs {
                            n_embd: 2048,
                            hc_mult: 4,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (weights, p.key_off),
                        (weights, p.value_off),
                        (&self.ple_emb_buf, 0),
                        (&self.ple_key_buf, 0),
                        (&self.ple_val_buf, 0),
                    );
                    bar(enc, &[&self.ple_key_buf, &self.ple_val_buf]);
                    qsa_ple.encode_ple_gate_conv(
                        enc,
                        &PleGateConvArgs {
                            n_embd: 2048,
                            hc_mult: 4,
                            conv_kernel: 4,
                            ngram_size: 3,
                            fuse_hc_norm: 1,
                            rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&self.ple_key_buf, 0),
                        (&self.ple_val_buf, 0),
                        (weights, p.norm_key_off),
                        (weights, p.norm_query_off),
                        (weights, p.norm_conv_off),
                        (weights, p.conv1d_off),
                        (weights, desc.hc_attn_norm_off),
                        (&self.ple_conv_state, 0),
                        (scratch, 0),
                    );
                    bar(enc, &[scratch, &self.ple_conv_state]);
                } else {
                    mega.encode_mega_hc_post_norm(
                        enc,
                        (scratch, off_res_hc),
                        (scratch, off_blk_out),
                        (scratch, off_inj),
                        (weights, desc.hc_attn_norm_off),
                        (scratch, off_xn),
                        2048,
                        4,
                        rms_eps,
                    );
                    bar(enc, &[scratch]);
                }
            }

            // Attn HC down (130x256 split-K Q8_0) -> up_mix (L1-cached!)
            qsa_ple.encode_hc_down_q8_0_fast(
                enc,
                (weights, desc.hc_attn_down_off),
                (scratch, off_xn),
                (scratch, off_lo),
                (scratch, off_inj),
                8192,
                256,
                4,
            );
            bar(enc, &[scratch]);
            mega.encode_mega_hc_up_mix_q4_k(
                enc,
                (weights, desc.hc_attn_up_off),
                (scratch, off_lo),
                (scratch, off_xn),
                (scratch, off_mixed),
                256,
                2048,
                4,
            );
            bar(enc, &[scratch]);

            if desc.is_recr != 0 {
                let cv_off = u64::from(desc.gdn_slot) * 3 * 8192 * 4;
                let st_off = u64::from(desc.gdn_slot) * 32 * 16_384 * 4;
                // Concurrent overlap: qkvz || ba (both read OFF_MIXED, disjoint outputs)
                mega.encode_mv_q4_k(
                    enc,
                    (weights, desc.attn_qkv_gate_off),
                    (scratch, off_mixed),
                    (scratch, off_qkvz),
                    2048,
                    12_288,
                    true,
                );
                mega.encode_mv_q8_0(
                    enc,
                    (weights, desc.ssm_beta_alpha_off),
                    (scratch, off_mixed),
                    (scratch, off_ba),
                    2048,
                    64,
                    true,
                );
                bar(enc, &[scratch]);
                qsa_ple.encode_gdn_step_fast(
                    enc,
                    (scratch, off_qkvz),
                    (scratch, off_ba),
                    (conv_in, cv_off),
                    (conv_out, cv_off),
                    (weights, desc.ssm_conv1d_off),
                    (weights, desc.ssm_dt_off),
                    (weights, desc.ssm_a_off),
                    (&self.ssm_state, st_off),
                    (scratch, off_gdn_out),
                    (&self.gdn_y_sq, 0),
                    16,
                    32,
                    128,
                    rms_eps,
                );
                bar(enc, &[scratch, &self.gdn_y_sq]);
                qsa_ple.encode_gdn_evdn_fast(
                    enc,
                    (scratch, off_gdn_out),
                    (&self.gdn_y_sq, 0),
                    (scratch, off_qkvz),
                    (weights, desc.ssm_norm_off),
                    (scratch, off_gdn_out),
                    rms_eps,
                );
                bar(enc, &[scratch]);
                mega.encode_mv_q4_k(
                    enc,
                    (weights, desc.ssm_out_off),
                    (scratch, off_gdn_out),
                    (scratch, off_blk_out),
                    4096,
                    2048,
                    false,
                );
                bar(enc, &[scratch]);
            } else {
                let q = qsa_layers
                    .iter()
                    .find(|x| x.layer_idx == il)
                    .expect("missing QSA layer offsets");
                let qs = q.qsa_slot as u64;
                qsa_ple.encode_qsa_qkv_idx_proj(
                    enc,
                    &QsaProjArgs {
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
                    (scratch, off_mixed),
                    (qt, o_qfull),
                    (qt, o_k),
                    (qt, o_v),
                    (qt, o_iq_raw),
                    (&self.idx_k_ring, qs * ring_layer_bytes),
                );
                bar(enc, &[qt, &self.idx_k_ring]);
                qsa_ple.encode_qsa_prep(
                    enc,
                    &QsaPrepArgs {
                        seq_pos,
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
                        pos: pos_4d,
                        sections: rope_sections,
                    },
                    (qt, o_qfull),
                    (qt, o_k),
                    (qt, o_v),
                    (qt, o_iq_raw),
                    (&self.idx_k_ring, qs * ring_layer_bytes),
                    (weights, q.q_norm_off),
                    (weights, q.k_norm_off),
                    (weights, q.idx_q_norm_off),
                    (weights, q.idx_k_norm_off),
                    (qt, o_q),
                    (qt, o_gate),
                    (qt, o_iq),
                    (&self.kv_k, qs * kv_layer_bytes),
                    (&self.kv_v, qs * kv_layer_bytes),
                    (&self.idx_k_pooled, qs * pooled_layer_bytes),
                );
                bar(enc, &[qt, &self.kv_k, &self.kv_v, &self.idx_k_pooled]);
                if n_pool > n_top_pool {
                    qsa_ple.encode_qsa_idx_score(
                        enc,
                        &QsaIdxScoreArgs {
                            n_pool,
                            n_idx_head: 4,
                            idx_dim: 128,
                            scale: 1.0 / 128.0f32.sqrt(),
                        },
                        (qt, o_iq),
                        (&self.idx_k_pooled, qs * pooled_layer_bytes),
                        (&self.idx_scores, 0),
                    );
                    bar(enc, &[&self.idx_scores]);
                }
                if n_pool > 2048 {
                    qsa_ple.encode_qsa_selvec(
                        enc,
                        &QsaSelArgs {
                            seq_pos,
                            kpool,
                            n_top_pool,
                            n_sel_padded,
                        },
                        (&self.idx_scores, 0),
                        (&self.sel_idxs, 0),
                        (&self.sel_state, 0),
                    );
                    bar(enc, &[&self.sel_idxs, &self.sel_state]);
                } else {
                    qsa_ple.encode_qsa_selvec_1tg(
                        enc,
                        &QsaSelBatchArgs {
                            seq_pos0: seq_pos,
                            kpool,
                            n_top_pool,
                            n_tok: 1,
                            score_stride: (self.max_ctx / 4).max(1) as u32,
                            sel_stride: 2080,
                            _pad0: 0,
                            _pad1: 0,
                        },
                        (&self.idx_scores, 0),
                        (&self.sel_idxs, 0),
                    );
                    bar(enc, &[&self.sel_idxs]);
                }
                if n_sel_padded <= 256 {
                    qsa_ple.encode_qsa_gqa(
                        enc,
                        &QsaAttnArgs {
                            max_ctx: self.max_ctx as u32,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            n_sel_padded,
                            n_splits,
                            kv_mode: self.kv_mode as u32,
                            kq_scale: 1.0 / 16.0,
                        },
                        (qt, o_q),
                        (qt, o_gate),
                        (&self.kv_k, qs * kv_layer_bytes),
                        (&self.kv_v, qs * kv_layer_bytes),
                        (&self.sel_idxs, 0),
                        (qt, o_part_o),
                        (qt, o_part_ml),
                        (qt, o_attn_gated),
                    );
                } else {
                    qsa_ple.encode_qsa_gqa_grouped(
                        enc,
                        &QsaAttnBatchArgs {
                            max_ctx: self.max_ctx as u32,
                            n_head: 16,
                            n_head_kv: 2,
                            head_dim: 256,
                            seq_pos0: seq_pos,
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
                        },
                        (qt, o_q),
                        (qt, o_gate),
                        (&self.kv_k, qs * kv_layer_bytes),
                        (&self.kv_v, qs * kv_layer_bytes),
                        (&self.sel_idxs, 0),
                        (qt, o_part_o),
                        (qt, o_part_ml),
                        (qt, o_attn_gated),
                    );
                }
                bar(enc, &[qt]);
                qsa_ple.encode_qsa_out_proj(
                    enc,
                    &QsaOutArgs { k: 4096, n: 2048 },
                    (weights, q.attn_out_off),
                    (qt, o_attn_gated),
                    (scratch, off_blk_out),
                );
                bar(enc, &[scratch]);
            }

            // Attn HC_POST + hc_ffn_norm -> FFN HC down -> up_mix
            mega.encode_mega_hc_post_norm(
                enc,
                (scratch, off_res_hc),
                (scratch, off_blk_out),
                (scratch, off_inj),
                (weights, desc.hc_ffn_norm_off),
                (scratch, off_xn),
                2048,
                4,
                rms_eps,
            );
            bar(enc, &[scratch]);
            qsa_ple.encode_hc_down_q8_0_fast(
                enc,
                (weights, desc.hc_ffn_down_off),
                (scratch, off_xn),
                (scratch, off_lo),
                (scratch, off_inj),
                8192,
                256,
                4,
            );
            bar(enc, &[scratch]);
            mega.encode_mega_hc_up_mix_q4_k(
                enc,
                (weights, desc.hc_ffn_up_off),
                (scratch, off_lo),
                (scratch, off_xn),
                (scratch, off_mixed),
                256,
                2048,
                4,
            );
            bar(enc, &[scratch]);

            // Balanced 512-sg Router + shexp gate/up/SiLU -> (route_top8 || shexp_down) -> moe_gu
            let rs_args = RouterShexpArgs {
                n_embd: 2048,
                n_expert,
                n_ff_shexp: 512,
                top_k: top_k_exp,
            };
            qsa_ple.encode_ffn_router_shexp_fast(
                enc,
                &rs_args,
                (weights, desc.ffn_gate_inp_off),
                (weights, desc.ffn_gate_inp_shexp_off),
                (weights, desc.ffn_gate_shexp_off),
                (weights, desc.ffn_up_shexp_off),
                (scratch, off_mixed),
                (scratch, off_router_logit),
                (scratch, off_shexp_gate),
                (scratch, off_shexp_mid),
            );
            bar(enc, &[scratch]);
            // route_top8 writes exp_ids/exp_w; shexp_down writes blk_out -> 100% disjoint!
            moe.encode_route_top8(
                enc,
                (scratch, off_router_logit),
                (scratch, off_exp_ids),
                (scratch, off_exp_w),
                n_expert,
                top_k_exp,
            );
            qsa_ple.encode_ffn_shexp_down_fast(
                enc,
                &rs_args,
                (weights, desc.ffn_down_shexp_off),
                (scratch, off_shexp_mid),
                (scratch, off_shexp_gate),
                (scratch, off_blk_out),
            );
            bar(enc, &[scratch]);

            // Template-specialized sparse MoE IQ gate+up+SiLU -> down+merge
            moe.encode_gate_up_silu(
                enc,
                &MoeGateUpArgs {
                    k: 2048,
                    n_ff: desc.n_ff_exp,
                    top_k: top_k_exp,
                    dtype: desc.moe_gate_dtype,
                    expert_bytes: desc.moe_gate_exp_bytes,
                },
                (weights, desc.ffn_gate_exps_off),
                (weights, desc.ffn_up_exps_off),
                (scratch, off_mixed),
                (scratch, off_exp_ids),
                (scratch, off_moe_mid),
                32,
                512,
            );
            bar(enc, &[scratch]);
            moe.encode_down_merge(
                enc,
                &MoeDownMergeArgs {
                    k: desc.n_ff_exp,
                    n: 2048,
                    top_k: top_k_exp,
                    dtype: desc.moe_down_dtype,
                    has_shexp: 1,
                    _pad: 0,
                    expert_bytes: desc.moe_down_exp_bytes,
                },
                (weights, desc.ffn_down_exps_off),
                (scratch, off_moe_mid),
                (scratch, off_exp_ids),
                (scratch, off_exp_w),
                (scratch, off_blk_out),
                (scratch, off_blk_out),
                64,
                256,
            );
            bar(enc, &[scratch]);
        }

        // Final layer FFN HC_POST + fused output_hc_norm!
        mega.encode_mega_hc_post_norm(
            enc,
            (scratch, off_res_hc),
            (scratch, off_blk_out),
            (scratch, off_inj),
            (weights, head.output_hc_norm_off),
            (scratch, off_xn),
            2048,
            4,
            rms_eps,
        );
        bar(enc, &[scratch]);

        // Final output_hc down/up_mix (Q8_0) -> lm_head (Q5_K)
        let ohc_args = OutputHcArgs {
            n_embd: 2048,
            hc_mult: 4,
            hc_lr: 256,
            rms_eps,
        };
        enc.set_compute_pipeline_state(&qsa_ple.output_hc_down);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (&ohc_args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), head.output_hc_down_off);
        enc.set_buffer(2, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));
        bar(enc, &[scratch]);

        enc.set_compute_pipeline_state(&qsa_ple.output_hc_up_mix);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (&ohc_args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), head.output_hc_up_off);
        enc.set_buffer(2, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
        bar(enc, &[scratch]);

        {
            let lm_args = crate::batch::EvbMmArgs {
                n_tok: 1,
                k: 2048,
                n: 248_320,
                _pad: 0,
            };
            enc.set_compute_pipeline_state(&ctx.batch().lm_head_q5_k_b1);
            enc.set_bytes(
                0,
                mem::size_of::<crate::batch::EvbMmArgs>() as u64,
                (&lm_args as *const crate::batch::EvbMmArgs).cast(),
            );
            enc.set_buffer(1, Some(weights), head.output_weight_off);
            enc.set_buffer(2, Some(scratch), off_mixed);
            enc.set_buffer(3, Some(&self.logits), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(248_320u32.div_ceil(8)), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        self.conv_flip = !self.conv_flip;
    }

    /// Reads the computed logits slice (`248_320` floats).
    #[must_use]
    pub fn read_logits(&self, n_vocab: usize) -> Vec<f32> {
        // SAFETY: Command buffer must have completed before calling.
        unsafe {
            std::slice::from_raw_parts(self.logits.contents().cast::<f32>(), n_vocab).to_vec()
        }
    }
}

/// Dedicated single-layer unified-memory state for Qwen4's `blk.40` MTP (`nextn`) draft block.
#[cfg(target_os = "macos")]
pub struct MtpMetalState {
    /// Scratch buffer (`43_008` floats ≈ `168 KiB`).
    pub scratch: Buffer,
    /// Staged `[e_norm(2048), h_norm(8192)]` buffer (`10_240` floats).
    pub eh_buf: Buffer,
    /// Input hidden state `h_res_hc` (`8192` floats) written by target `blk.39` or prior draft step.
    pub h_in: Buffer,
    /// Output hidden state `h_nextn` (`8192` floats) after `blk.40` FFN `HC_POST`.
    pub h_out: Buffer,
    /// QSA KV cache (`K`, 1 layer).
    pub kv_k: Buffer,
    /// QSA KV cache (`V`, 1 layer).
    pub kv_v: Buffer,
    /// QSA rolling raw indexer K ring (`4 * 128` floats).
    pub idx_k_ring: Buffer,
    /// QSA pooled indexer K cache (`(max_ctx/4) * 128` f16).
    pub idx_k_pooled: Buffer,
    /// QSA temporary scratch buffers.
    pub qsa_tmp: Buffer,
    /// QSA indexer pool scores (`max_ctx/4` floats).
    pub idx_scores: Buffer,
    /// QSA `SelectionVector` output buffer.
    pub sel_idxs: Buffer,
    /// Multi-TG `selvec_top512` barrier & histogram state.
    pub sel_state: Buffer,
    /// Draft logits buffer (`248_320` floats).
    pub logits: Buffer,
    /// Allocated maximum context length.
    pub max_ctx: usize,
    /// KV cache encoding mode.
    pub kv_mode: QsaKvMode,
    /// Per-layer KV bytes per token per KV head (`512` for `F16`, `144` for `Q4_0`).
    pub kv_elem_bytes: u64,
}

#[cfg(target_os = "macos")]
impl MtpMetalState {
    /// Allocates unified-memory state for the single `blk.40` MTP draft layer.
    pub fn new(device: &DeviceRef, max_ctx: usize, kv_mode: QsaKvMode, n_vocab: usize) -> Self {
        let opts = MTLResourceOptions::StorageModeShared;
        let zero_buf = |bytes: u64| -> Buffer {
            let b = device.new_buffer(bytes.max(16), opts);
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, bytes.max(16) as usize) };
            b
        };
        let kv_elem_bytes = match kv_mode {
            QsaKvMode::F16 => 256 * 2,
            QsaKvMode::HadamardQ4_0 => 144,
        };
        let kv_layer_bytes = 2u64 * (max_ctx as u64) * kv_elem_bytes;
        let n_pools_max = (max_ctx / 4).max(1);

        Self {
            scratch: zero_buf((moe_scratch_layout::TOTAL_MOE_FLOATS * 4) as u64),
            eh_buf: zero_buf((2048 + 8192) * 4),
            h_in: zero_buf(8192 * 4),
            h_out: zero_buf(8192 * 4),
            kv_k: zero_buf(kv_layer_bytes),
            kv_v: zero_buf(kv_layer_bytes),
            idx_k_ring: zero_buf(4 * 128 * 4),
            idx_k_pooled: zero_buf((n_pools_max * 128 * 2) as u64),
            qsa_tmp: zero_buf(88_576 * 4),
            idx_scores: zero_buf((n_pools_max * 4) as u64),
            sel_idxs: zero_buf(2080 * 4),
            sel_state: zero_buf(256 * 4),
            logits: zero_buf((n_vocab * 4) as u64),
            max_ctx,
            kv_mode,
            kv_elem_bytes,
        }
    }

    /// Resets the draft layer KV cache and indexer ring for a fresh sequence.
    pub fn reset(&mut self) {
        let clear = |b: &Buffer| unsafe {
            std::ptr::write_bytes(b.contents().cast::<u8>(), 0, b.length() as usize);
        };
        clear(&self.idx_k_ring);
        clear(&self.idx_k_pooled);
        clear(&self.sel_state);
        clear(&self.h_in);
        clear(&self.h_out);
    }

    /// Total draft KV + indexer state bytes allocated.
    #[must_use]
    pub fn state_bytes(&self) -> u64 {
        self.kv_k.length()
            + self.kv_v.length()
            + self.idx_k_pooled.length()
            + self.idx_k_ring.length()
    }

    /// Encodes one complete `blk.40` MTP draft step into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mtp_step(
        &mut self,
        ctx: &EvonMetalContext,
        enc: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        mtp: &MtpLayerOffsets,
        head: &ModelHeadOffsets,
        token_id: u32,
        h_in_buf: (&BufferRef, u64),
        seq_pos: u32,
        pos_4d: [i32; 4],
        rope_sections: [i32; 4],
        rope_freq_base: f32,
        top_k_budget: u32,
        kpool: u32,
        n_expert: u32,
        top_k_exp: u32,
        n_ff_exp: u32,
        rms_eps: f32,
        compute_logits: bool,
    ) {
        let qsa_ple = ctx.qsa_ple();
        let moe = ctx.moe();
        let mega = ctx.mega();
        let scratch = &self.scratch;
        let qt = &self.qsa_tmp;

        let off_res_hc = (moe_scratch_layout::OFF_RES_HC * 4) as u64;
        let off_xn = (moe_scratch_layout::OFF_XN * 4) as u64;
        let off_lo = (moe_scratch_layout::OFF_LO * 4) as u64;
        let off_inj = (moe_scratch_layout::OFF_INJ * 4) as u64;
        let off_mixed = (moe_scratch_layout::OFF_MIXED * 4) as u64;
        let off_blk_out = (moe_scratch_layout::OFF_BLK_OUT * 4) as u64;
        let off_shexp_mid = (moe_scratch_layout::OFF_SHEXP_MID * 4) as u64;
        let off_router_logit = (moe_scratch_layout::OFF_ROUTER_LOGIT * 4) as u64;
        let off_shexp_gate = (moe_scratch_layout::OFF_SHEXP_GATE * 4) as u64;
        let off_moe_mid = (moe_scratch_layout::OFF_MOE_MID * 4) as u64;
        let off_exp_ids = (moe_scratch_layout::OFF_MOE_EXP_IDS * 4) as u64;
        let off_exp_w = (moe_scratch_layout::OFF_MOE_EXP_W * 4) as u64;

        let o_qfull = 0u64;
        let o_k = 8192u64 * 4;
        let o_v = (8192 + 512) * 4;
        let o_iq_raw = (8192 + 1024) * 4;
        let o_q = (8192 + 1536) * 4;
        let o_gate = (8192 + 1536 + 4096) * 4;
        let o_iq = (8192 + 1536 + 8192) * 4;
        let o_attn_gated = (8192 + 1536 + 8192 + 512) * 4;
        let o_part_o = (8192 + 1536 + 8192 + 512 + 4096) * 4;
        let o_part_ml = (8192 + 1536 + 8192 + 512 + 4096 + 65_536) * 4;

        // 1. enorm(tok_embd) + full-8192 hnorm(h_in) -> eh_buf
        let eh_args = MtpEhArgs {
            token_id,
            n_embd: 2048,
            hc_mult: 4,
            rms_eps,
        };
        enc.set_compute_pipeline_state(&qsa_ple.mtp_eh_norm);
        enc.set_bytes(
            0,
            mem::size_of::<MtpEhArgs>() as u64,
            (&eh_args as *const MtpEhArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), head.token_embd_off);
        enc.set_buffer(2, Some(weights), mtp.nextn_enorm_off);
        enc.set_buffer(3, Some(h_in_buf.0), h_in_buf.1);
        enc.set_buffer(4, Some(weights), mtp.nextn_hnorm_off);
        enc.set_buffer(5, Some(&self.eh_buf), 0);
        enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(256, 1, 1));

        // 2. eh_proj (Q4_K [4096, 2048], 4x stream weight reuse) -> OFF_RES_HC
        enc.set_compute_pipeline_state(&qsa_ple.mtp_eh_proj);
        enc.set_bytes(
            0,
            mem::size_of::<MtpEhArgs>() as u64,
            (&eh_args as *const MtpEhArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.nextn_eh_proj_off);
        enc.set_buffer(2, Some(&self.eh_buf), 0);
        enc.set_buffer(3, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));

        // 3. hc_attn_mix (grouped RMSNorm -> Q4_K down_inject -> Q4_K up_mix)
        let ohc_args = OutputHcArgs {
            n_embd: 2048,
            hc_mult: 4,
            hc_lr: 256,
            rms_eps,
        };
        enc.set_compute_pipeline_state(&qsa_ple.output_hc_norm);
        enc.set_bytes(
            0,
            mem::size_of::<OutputHcArgs>() as u64,
            (&ohc_args as *const OutputHcArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.hc_attn_norm_off);
        enc.set_buffer(2, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(4, 1, 1), MTLSize::new(256, 1, 1));

        let hc_dn_inj = HcDownQ4KArgs {
            n_embd: 2048,
            hc_mult: 4,
            hc_lr: 256,
            has_inject: 1,
        };
        enc.set_compute_pipeline_state(&qsa_ple.hc_down_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<HcDownQ4KArgs>() as u64,
            (&hc_dn_inj as *const HcDownQ4KArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.hc_attn_down_off);
        enc.set_buffer(2, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));

        mega.encode_mega_hc_up_mix_q4_k(
            enc,
            (weights, mtp.hc_attn_up_off),
            (scratch, off_lo),
            (scratch, off_xn),
            (scratch, off_mixed),
            256,
            2048,
            4,
        );

        // 4. QSA full attention (Q4_K q/k/v/out + BF16 indexer)
        let proj_args = QsaProjArgs {
            n_embd: 2048,
            q_full_dim: 8192,
            kv_dim: 512,
            idx_q_dim: 512,
            idx_k_dim: 128,
            ring_slot: seq_pos % kpool,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_compute_pipeline_state(&qsa_ple.qsa_qkv_idx_proj_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<QsaProjArgs>() as u64,
            (&proj_args as *const QsaProjArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.attn_q_off);
        enc.set_buffer(2, Some(weights), mtp.attn_k_off);
        enc.set_buffer(3, Some(weights), mtp.attn_v_off);
        enc.set_buffer(4, Some(weights), mtp.idx_q_off);
        enc.set_buffer(5, Some(weights), mtp.idx_k_off);
        enc.set_buffer(6, Some(scratch), off_mixed);
        enc.set_buffer(7, Some(qt), o_qfull);
        enc.set_buffer(8, Some(qt), o_k);
        enc.set_buffer(9, Some(qt), o_v);
        enc.set_buffer(10, Some(qt), o_iq_raw);
        enc.set_buffer(11, Some(&self.idx_k_ring), 0);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));

        qsa_ple.encode_qsa_prep(
            enc,
            &QsaPrepArgs {
                seq_pos,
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
                pos: pos_4d,
                sections: rope_sections,
            },
            (qt, o_qfull),
            (qt, o_k),
            (qt, o_v),
            (qt, o_iq_raw),
            (&self.idx_k_ring, 0),
            (weights, mtp.q_norm_off),
            (weights, mtp.k_norm_off),
            (weights, mtp.idx_q_norm_off),
            (weights, mtp.idx_k_norm_off),
            (qt, o_q),
            (qt, o_gate),
            (qt, o_iq),
            (&self.kv_k, 0),
            (&self.kv_v, 0),
            (&self.idx_k_pooled, 0),
        );

        let n_kv = seq_pos + 1;
        let n_pool = n_kv / kpool;
        let n_top_pool = top_k_budget / kpool;
        let tail_len = n_kv - n_pool * kpool;
        let n_sel_raw = n_top_pool.min(n_pool) * kpool + tail_len;
        let n_sel_padded = n_sel_raw.div_ceil(32) * 32;
        let n_splits = if n_sel_padded > 512 {
            16u32
        } else if n_sel_padded > 256 {
            8u32
        } else if n_sel_padded > 128 {
            4u32
        } else {
            1u32
        };

        if n_pool > n_top_pool {
            qsa_ple.encode_qsa_idx_score(
                enc,
                &QsaIdxScoreArgs {
                    n_pool,
                    n_idx_head: 4,
                    idx_dim: 128,
                    scale: 1.0 / 128.0f32.sqrt(),
                },
                (qt, o_iq),
                (&self.idx_k_pooled, 0),
                (&self.idx_scores, 0),
            );
        }
        if n_pool > 2048 {
            qsa_ple.encode_qsa_selvec(
                enc,
                &QsaSelArgs {
                    seq_pos,
                    kpool,
                    n_top_pool,
                    n_sel_padded,
                },
                (&self.idx_scores, 0),
                (&self.sel_idxs, 0),
                (&self.sel_state, 0),
            );
        } else {
            qsa_ple.encode_qsa_selvec_1tg(
                enc,
                &QsaSelBatchArgs {
                    seq_pos0: seq_pos,
                    kpool,
                    n_top_pool,
                    n_tok: 1,
                    score_stride: (self.max_ctx / 4).max(1) as u32,
                    sel_stride: 2080,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&self.idx_scores, 0),
                (&self.sel_idxs, 0),
            );
        }
        if n_sel_padded <= 256 {
            qsa_ple.encode_qsa_gqa(
                enc,
                &QsaAttnArgs {
                    max_ctx: self.max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    n_sel_padded,
                    n_splits,
                    kv_mode: self.kv_mode as u32,
                    kq_scale: 1.0 / 16.0,
                },
                (qt, o_q),
                (qt, o_gate),
                (&self.kv_k, 0),
                (&self.kv_v, 0),
                (&self.sel_idxs, 0),
                (qt, o_part_o),
                (qt, o_part_ml),
                (qt, o_attn_gated),
            );
        } else {
            qsa_ple.encode_qsa_gqa_grouped(
                enc,
                &QsaAttnBatchArgs {
                    max_ctx: self.max_ctx as u32,
                    n_head: 16,
                    n_head_kv: 2,
                    head_dim: 256,
                    seq_pos0: seq_pos,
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
                },
                (qt, o_q),
                (qt, o_gate),
                (&self.kv_k, 0),
                (&self.kv_v, 0),
                (&self.sel_idxs, 0),
                (qt, o_part_o),
                (qt, o_part_ml),
                (qt, o_attn_gated),
            );
        }
        let out_args = QsaOutArgs { k: 4096, n: 2048 };
        enc.set_compute_pipeline_state(&qsa_ple.qsa_out_proj_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<QsaOutArgs>() as u64,
            (&out_args as *const QsaOutArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.attn_out_off);
        enc.set_buffer(2, Some(qt), o_attn_gated);
        enc.set_buffer(3, Some(scratch), off_blk_out);
        enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));

        // 5. Attn HC_POST + hc_ffn_norm -> Q4_K down_inject -> Q4_K up_mix
        mega.encode_mega_hc_post_norm(
            enc,
            (scratch, off_res_hc),
            (scratch, off_blk_out),
            (scratch, off_inj),
            (weights, mtp.hc_ffn_norm_off),
            (scratch, off_xn),
            2048,
            4,
            rms_eps,
        );
        enc.set_compute_pipeline_state(&qsa_ple.hc_down_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<HcDownQ4KArgs>() as u64,
            (&hc_dn_inj as *const HcDownQ4KArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.hc_ffn_down_off);
        enc.set_buffer(2, Some(scratch), 0);
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));

        mega.encode_mega_hc_up_mix_q4_k(
            enc,
            (weights, mtp.hc_ffn_up_off),
            (scratch, off_lo),
            (scratch, off_xn),
            (scratch, off_mixed),
            256,
            2048,
            4,
        );

        // 6. Router + Q4_K shexp + top-8 sparse Q4_K MoE
        let rs_args = RouterShexpArgs {
            n_embd: 2048,
            n_expert,
            n_ff_shexp: n_ff_exp,
            top_k: top_k_exp,
        };
        enc.set_compute_pipeline_state(&qsa_ple.ffn_router_shexp_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (&rs_args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.ffn_gate_inp_off);
        enc.set_buffer(2, Some(weights), mtp.ffn_gate_inp_shexp_off);
        enc.set_buffer(3, Some(weights), mtp.ffn_gate_shexp_off);
        enc.set_buffer(4, Some(weights), mtp.ffn_up_shexp_off);
        enc.set_buffer(5, Some(scratch), off_mixed);
        enc.set_buffer(6, Some(scratch), off_router_logit);
        enc.set_buffer(7, Some(scratch), off_shexp_gate);
        enc.set_buffer(8, Some(scratch), off_shexp_mid);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(256, 1, 1));

        moe.encode_route_top8(
            enc,
            (scratch, off_router_logit),
            (scratch, off_exp_ids),
            (scratch, off_exp_w),
            n_expert,
            top_k_exp,
        );

        enc.set_compute_pipeline_state(&qsa_ple.ffn_shexp_down_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<RouterShexpArgs>() as u64,
            (&rs_args as *const RouterShexpArgs).cast(),
        );
        enc.set_buffer(1, Some(weights), mtp.ffn_down_shexp_off);
        enc.set_buffer(2, Some(scratch), off_shexp_mid);
        enc.set_buffer(3, Some(scratch), off_shexp_gate);
        enc.set_buffer(4, Some(scratch), off_blk_out);
        enc.dispatch_thread_groups(MTLSize::new(32, 1, 1), MTLSize::new(256, 1, 1));

        moe.encode_gate_up_silu(
            enc,
            &MoeGateUpArgs {
                k: 2048,
                n_ff: n_ff_exp,
                top_k: top_k_exp,
                dtype: 12, // GGML Q4_K
                expert_bytes: mtp.moe_gu_exp_bytes,
            },
            (weights, mtp.ffn_gate_exps_off),
            (weights, mtp.ffn_up_exps_off),
            (scratch, off_mixed),
            (scratch, off_exp_ids),
            (scratch, off_moe_mid),
            32,
            512,
        );
        moe.encode_down_merge(
            enc,
            &MoeDownMergeArgs {
                k: n_ff_exp,
                n: 2048,
                top_k: top_k_exp,
                dtype: 12, // GGML Q4_K
                has_shexp: 1,
                _pad: 0,
                expert_bytes: mtp.moe_dn_exp_bytes,
            },
            (weights, mtp.ffn_down_exps_off),
            (scratch, off_moe_mid),
            (scratch, off_exp_ids),
            (scratch, off_exp_w),
            (scratch, off_blk_out),
            (scratch, off_blk_out),
            64,
            256,
        );

        // 7. FFN HC_POST + hc_head_norm -> save h_nextn -> optional hc_head + lm_head
        mega.encode_mega_hc_post_norm(
            enc,
            (scratch, off_res_hc),
            (scratch, off_blk_out),
            (scratch, off_inj),
            (weights, mtp.hc_head_norm_off),
            (scratch, off_xn),
            2048,
            4,
            rms_eps,
        );
        qsa_ple.encode_copy_f32(enc, (scratch, off_res_hc), (&self.h_out, 0), 8192);

        if compute_logits {
            let hc_dn_head = HcDownQ4KArgs {
                n_embd: 2048,
                hc_mult: 4,
                hc_lr: 256,
                has_inject: 0,
            };
            enc.set_compute_pipeline_state(&qsa_ple.hc_down_q4_k);
            enc.set_bytes(
                0,
                mem::size_of::<HcDownQ4KArgs>() as u64,
                (&hc_dn_head as *const HcDownQ4KArgs).cast(),
            );
            enc.set_buffer(1, Some(weights), mtp.hc_head_down_off);
            enc.set_buffer(2, Some(scratch), 0);
            enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));

            mega.encode_mega_hc_up_mix_q4_k(
                enc,
                (weights, mtp.hc_head_up_off),
                (scratch, off_lo),
                (scratch, off_xn),
                (scratch, off_mixed),
                256,
                2048,
                4,
            );
            mega.encode_mv_q5_k(
                enc,
                (weights, head.output_weight_off),
                (scratch, off_mixed),
                (&self.logits, 0),
                2048,
                248_320,
                true,
            );
        }
    }

    /// Reads the `h_nextn` output vector (`8192` floats).
    #[must_use]
    pub fn read_h_out(&self) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(self.h_out.contents().cast::<f32>(), 8192).to_vec() }
    }

    /// Reads the `cur` collapsed hidden vector (`2048` floats) stored in `OFF_MIXED`.
    #[must_use]
    pub fn read_cur(&self) -> Vec<f32> {
        unsafe {
            let base = self
                .scratch
                .contents()
                .cast::<f32>()
                .add(moe_scratch_layout::OFF_MIXED);
            std::slice::from_raw_parts(base, 2048).to_vec()
        }
    }

    /// Reads the computed draft logits slice (`n_vocab` floats).
    #[must_use]
    pub fn read_logits(&self, n_vocab: usize) -> Vec<f32> {
        unsafe {
            std::slice::from_raw_parts(self.logits.contents().cast::<f32>(), n_vocab).to_vec()
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use evon_core::{
        f32_to_bf16, f32_to_f16, ple_step_ref, qsa_build_sel_indices_ref, PleLayerWeights,
        QsaKvMode,
    };

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs() / (1.0 + x.abs()))
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn selvec_top512_synthetic_parity() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let b_state = ctx.device().new_buffer(256 * 4, opts);
        unsafe { std::ptr::write_bytes(b_state.contents().cast::<u8>(), 0, 256 * 4) };

        for case in 0..3 {
            let (_n_pool, seq_pos, s): (usize, usize, Vec<f32>) = match case {
                0 => {
                    let np = 600usize;
                    let mut v: Vec<f32> = (0..np)
                        .map(|i| ((i as f32 * 0.173).sin() * 2.0 + 2.0).max(0.0))
                        .collect();
                    v[10] = 3.5;
                    v[11] = 3.5;
                    v[250] = 3.5;
                    (np, np * 4 + 2, v)
                }
                1 => (16_384, 65_535, vec![0.0f32; 16_384]),
                _ => {
                    let np = 16_384usize;
                    let v: Vec<f32> = (0..np)
                        .map(|i| ((i as f32 * 0.031).cos() * 5.0 + 5.0).max(0.0))
                        .collect();
                    (np, np * 4 + 1, v)
                }
            };
            let cpu = qsa_build_sel_indices_ref(&s, seq_pos, 4, 2048);
            let bs =
                ctx.device()
                    .new_buffer_with_data(s.as_ptr().cast(), (s.len() * 4) as u64, opts);
            let bo = ctx.device().new_buffer((cpu.len() * 4) as u64, opts);
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            ctx.qsa_ple().encode_qsa_selvec(
                enc,
                &QsaSelArgs {
                    seq_pos: seq_pos as u32,
                    kpool: 4,
                    n_top_pool: 512,
                    n_sel_padded: cpu.len() as u32,
                },
                (&bs, 0),
                (&bo, 0),
                (&b_state, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let gpu = unsafe { std::slice::from_raw_parts(bo.contents().cast::<i32>(), cpu.len()) };

            let mut c_set = cpu[..2048].to_vec();
            let mut g_set = gpu[..2048].to_vec();
            c_set.sort_unstable();
            g_set.sort_unstable();
            assert_eq!(
                c_set, g_set,
                "case {case}: top-512 selected token sets must match"
            );
            assert_eq!(
                &cpu[2048..],
                &gpu[2048..],
                "case {case}: tail and -1 padding must match"
            );
        }
    }

    #[test]
    fn ple_synthetic_gpu_cpu_parity() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("Metal init failed: {e}"),
        };
        let n_embd = 2048usize;
        let hc_mult = 4usize;
        let hc_dim = n_embd * hc_mult;
        let emb: Vec<f32> = (0..n_embd)
            .map(|i| (i as f32 * 0.011).sin() * 0.2)
            .collect();
        let mut res_cpu: Vec<f32> = (0..hc_dim)
            .map(|i| (i as f32 * 0.007).cos() * 0.5)
            .collect();
        let mut state_cpu: Vec<f32> = (0..9 * hc_dim)
            .map(|i| (i as f32 * 0.003).sin() * 0.1)
            .collect();
        let w_key: Vec<u8> = (0..n_embd * hc_dim)
            .flat_map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.002).to_le_bytes())
            .collect();
        let w_val: Vec<u8> = (0..n_embd * n_embd)
            .flat_map(|i| f32_to_bf16(((i % 89) as f32 - 44.0) * 0.002).to_le_bytes())
            .collect();
        let nk: Vec<f32> = (0..hc_dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let nq: Vec<f32> = (0..hc_dim).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
        let nc: Vec<f32> = (0..hc_dim).map(|i| 0.7 + (i % 11) as f32 * 0.03).collect();
        let conv1d: Vec<u8> = (0..hc_dim * 4)
            .flat_map(|i| f32_to_f16(((i % 13) as f32 - 6.0) * 0.08).to_le_bytes())
            .collect();
        let next_norm = vec![1.0f32; hc_dim];

        let opts = MTLResourceOptions::StorageModeShared;
        let b_emb =
            ctx.device()
                .new_buffer_with_data(emb.as_ptr().cast(), (emb.len() * 4) as u64, opts);
        let b_wk =
            ctx.device()
                .new_buffer_with_data(w_key.as_ptr().cast(), w_key.len() as u64, opts);
        let b_wv =
            ctx.device()
                .new_buffer_with_data(w_val.as_ptr().cast(), w_val.len() as u64, opts);
        let b_key = ctx.device().new_buffer((hc_dim * 4) as u64, opts);
        let b_val = ctx.device().new_buffer((n_embd * 4) as u64, opts);
        let b_nk =
            ctx.device()
                .new_buffer_with_data(nk.as_ptr().cast(), (nk.len() * 4) as u64, opts);
        let b_nq =
            ctx.device()
                .new_buffer_with_data(nq.as_ptr().cast(), (nq.len() * 4) as u64, opts);
        let b_nc =
            ctx.device()
                .new_buffer_with_data(nc.as_ptr().cast(), (nc.len() * 4) as u64, opts);
        let b_conv =
            ctx.device()
                .new_buffer_with_data(conv1d.as_ptr().cast(), conv1d.len() as u64, opts);
        let b_nn =
            ctx.device()
                .new_buffer_with_data(next_norm.as_ptr().cast(), (hc_dim * 4) as u64, opts);
        let b_st = ctx.device().new_buffer_with_data(
            state_cpu.as_ptr().cast(),
            (state_cpu.len() * 4) as u64,
            opts,
        );
        let b_scr = ctx
            .device()
            .new_buffer((moe_scratch_layout::TOTAL_MOE_FLOATS * 4) as u64, opts);
        unsafe {
            std::ptr::copy_nonoverlapping(res_cpu.as_ptr(), b_scr.contents().cast::<f32>(), hc_dim);
        }

        let pw = PleLayerWeights {
            key_bf16: &w_key,
            value_bf16: &w_val,
            norm_key: &nk,
            norm_query: &nq,
            norm_conv: &nc,
            conv1d_f16: &conv1d,
        };
        ple_step_ref(
            &emb,
            &mut res_cpu,
            &mut state_cpu,
            &pw,
            n_embd,
            hc_mult,
            4,
            3,
            1e-6,
        )
        .unwrap();

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.qsa_ple().encode_ple_proj(
            enc,
            &PleProjArgs {
                n_embd: n_embd as u32,
                hc_mult: hc_mult as u32,
                _pad0: 0,
                _pad1: 0,
            },
            (&b_wk, 0),
            (&b_wv, 0),
            (&b_emb, 0),
            (&b_key, 0),
            (&b_val, 0),
        );
        enc.memory_barrier_with_resources(&[&b_key, &b_val]);
        ctx.qsa_ple().encode_ple_gate_conv(
            enc,
            &PleGateConvArgs {
                n_embd: n_embd as u32,
                hc_mult: hc_mult as u32,
                conv_kernel: 4,
                ngram_size: 3,
                fuse_hc_norm: 1,
                rms_eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
            },
            (&b_key, 0),
            (&b_val, 0),
            (&b_nk, 0),
            (&b_nq, 0),
            (&b_nc, 0),
            (&b_conv, 0),
            (&b_nn, 0),
            (&b_st, 0),
            (&b_scr, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let res_gpu = unsafe { std::slice::from_raw_parts(b_scr.contents().cast::<f32>(), hc_dim) };
        let err = max_rel(&res_cpu, res_gpu);
        assert!(err < 1e-4, "PLE GPU/CPU max_rel={err:.3e}");
        let _ = QsaKvMode::F16;
    }

    #[test]
    fn qsa_paged_matches_linear_bit_exact() {
        let Ok(ctx) = EvonMetalContext::new() else {
            return;
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let mk_f32 = |data: &[f32]| {
            ctx.device()
                .new_buffer_with_data(data.as_ptr().cast(), (data.len() * 4) as u64, opts)
        };
        let zero_buf = |bytes: u64| {
            let b = ctx.device().new_buffer(bytes.max(16), opts);
            unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, bytes.max(16) as usize) };
            b
        };

        let n_tok = 192usize; // spans 3 full 64-token pages + crosses page boundaries
        let max_ctx_lin = 256usize;
        let total_pages = 8usize;
        let phys_max_ctx = total_pages * evon_kv::PAGE_TOKENS;
        let n_head = 16usize;
        let n_kv = 2usize;
        let hd = 256usize;
        let n_ih = 4usize;
        let id = 128usize;
        let kpool = 4u32;
        let kv_elem_bytes = 144u64; // HadamardQ4_0
        let sections = [11i32, 11, 10, 0];
        let rope_base = 1_000_000.0f32;
        let eps = 1e-6f32;

        // Deterministic scrambled page table: logical [0,1,2,3] -> physical [7,2,5,0]
        let page_map = [7u32, 2u32, 5u32, 0u32];
        let pt_buf = ctx.device().new_buffer_with_data(
            page_map.as_ptr().cast(),
            (page_map.len() * 4) as u64,
            opts,
        );

        let rng_vec = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i as f32 * 1.13 + seed) * 0.37).sin()) * 0.25)
                .collect()
        };
        let q_full = mk_f32(&rng_vec(n_tok * n_head * hd * 2, 1.0));
        let k_in = mk_f32(&rng_vec(n_tok * n_kv * hd, 2.0));
        let v_in = mk_f32(&rng_vec(n_tok * n_kv * hd, 3.0));
        let iq_in = mk_f32(&rng_vec(n_tok * n_ih * id, 4.0));
        let ik_in = mk_f32(&rng_vec(n_tok * id, 5.0));
        let q_nw = mk_f32(&vec![1.0f32; hd]);
        let k_nw = mk_f32(&vec![1.0f32; hd]);
        let iq_nw = mk_f32(&vec![1.0f32; id]);
        let ik_nw = mk_f32(&vec![1.0f32; id]);
        let ring = zero_buf((4 * id * 4) as u64);

        let lin_kv_k = zero_buf(2 * max_ctx_lin as u64 * kv_elem_bytes);
        let lin_kv_v = zero_buf(2 * max_ctx_lin as u64 * kv_elem_bytes);
        let lin_pool = zero_buf((max_ctx_lin / 4 * id * 2) as u64);
        let lin_q = zero_buf((n_tok * n_head * hd * 4) as u64);
        let lin_gate = zero_buf((n_tok * n_head * hd * 4) as u64);
        let lin_iq = zero_buf((n_tok * n_ih * id * 4) as u64);
        let lin_scores = zero_buf((n_tok * 64 * 4) as u64);
        let lin_sel = zero_buf((n_tok * 256 * 4) as u64);
        let lin_po = zero_buf((n_tok * 16 * 16 * hd * 4) as u64);
        let lin_pml = zero_buf((n_tok * 16 * 16 * 2 * 4) as u64);
        let lin_out_grp = zero_buf((n_tok * n_head * hd * 4) as u64);
        let lin_out_dec = zero_buf((n_head * hd * 4) as u64);

        let pool = evon_kv::PagedKvPool::with_capacity_pages(total_pages, 2);
        let gpu_pool = PagedKvGpuPool::new(ctx.device(), pool, 1, QsaKvMode::HadamardQ4_0);
        let pag_q = zero_buf((n_tok * n_head * hd * 4) as u64);
        let pag_gate = zero_buf((n_tok * n_head * hd * 4) as u64);
        let pag_iq = zero_buf((n_tok * n_ih * id * 4) as u64);
        let pag_scores = zero_buf((n_tok * 64 * 4) as u64);
        let pag_po = zero_buf((n_tok * 16 * 16 * hd * 4) as u64);
        let pag_pml = zero_buf((n_tok * 16 * 16 * 2 * 4) as u64);
        let pag_out_grp = zero_buf((n_tok * n_head * hd * 4) as u64);
        let pag_out_dec = zero_buf((n_head * hd * 4) as u64);

        // Build exact logical selection vector [0..n_tok] padded with -1 for gqa_decode test
        let mut sel_data = vec![-1i32; 256];
        for (i, slot) in sel_data.iter_mut().take(n_tok).enumerate() {
            *slot = i as i32;
        }
        let dec_sel = ctx.device().new_buffer_with_data(
            sel_data.as_ptr().cast(),
            (sel_data.len() * 4) as u64,
            opts,
        );

        let prep_lin = QsaPrepBatchArgs {
            seq_pos0: 0,
            n_tok: n_tok as u32,
            max_ctx: max_ctx_lin as u32,
            n_head: n_head as u32,
            n_head_kv: n_kv as u32,
            head_dim: hd as u32,
            n_idx_head: n_ih as u32,
            idx_dim: id as u32,
            kpool,
            n_rot: 64,
            kv_mode: 1,
            rope_freq_base: rope_base,
            rms_eps: eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            sections,
        };
        let mut prep_pag = prep_lin;
        prep_pag.max_ctx = phys_max_ctx as u32;

        // Score with n_top_pool = 1 so pool scoring actually executes across all 48 pools.
        let score_args = QsaIdxScoreBatchArgs {
            seq_pos0: 0,
            n_tok: n_tok as u32,
            kpool,
            n_top_pool: 1,
            n_idx_head: n_ih as u32,
            idx_dim: id as u32,
            score_stride: 64,
            scale: 1.0 / 128.0f32.sqrt(),
        };
        let attn_grp_lin = QsaAttnBatchArgs {
            max_ctx: max_ctx_lin as u32,
            n_head: n_head as u32,
            n_head_kv: n_kv as u32,
            head_dim: hd as u32,
            seq_pos0: 0,
            kpool,
            n_top_pool: 512,
            n_tok: n_tok as u32,
            n_splits: 4,
            kv_mode: 1,
            kq_scale: 1.0 / 16.0,
            q_stride: (n_head * hd) as u32,
            sel_stride: 256,
            part_o_stride: (16 * 16 * hd) as u32,
            part_ml_stride: (16 * 16 * 2) as u32,
            _pad0: 0,
        };
        let mut attn_grp_pag = attn_grp_lin;
        attn_grp_pag.max_ctx = phys_max_ctx as u32;

        let attn_dec_lin = QsaAttnArgs {
            max_ctx: max_ctx_lin as u32,
            n_head: n_head as u32,
            n_head_kv: n_kv as u32,
            head_dim: hd as u32,
            n_sel_padded: 192,
            n_splits: 4,
            kv_mode: 1,
            kq_scale: 1.0 / 16.0,
        };
        let mut attn_dec_pag = attn_dec_lin;
        attn_dec_pag.max_ctx = phys_max_ctx as u32;

        let last_q_off = ((n_tok - 1) * n_head * hd * 4) as u64;
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        ctx.qsa_ple().encode_qsa_prep_batch(
            enc,
            &prep_lin,
            (&q_full, 0),
            (&k_in, 0),
            (&v_in, 0),
            (&iq_in, 0),
            (&ik_in, 0),
            (&ring, 0),
            (&q_nw, 0),
            (&k_nw, 0),
            (&iq_nw, 0),
            (&ik_nw, 0),
            (&lin_q, 0),
            (&lin_gate, 0),
            (&lin_iq, 0),
            (&lin_kv_k, 0),
            (&lin_kv_v, 0),
            (&lin_pool, 0),
        );
        ctx.qsa_ple().encode_qsa_prep_batch_paged(
            enc,
            &prep_pag,
            (&q_full, 0),
            (&k_in, 0),
            (&v_in, 0),
            (&iq_in, 0),
            (&ik_in, 0),
            (&ring, 0),
            (&q_nw, 0),
            (&k_nw, 0),
            (&iq_nw, 0),
            (&ik_nw, 0),
            (&pag_q, 0),
            (&pag_gate, 0),
            (&pag_iq, 0),
            (&gpu_pool.kv_k, 0),
            (&gpu_pool.kv_v, 0),
            (&gpu_pool.idx_k_pooled, 0),
            (&pt_buf, 0),
        );
        enc.memory_barrier_with_resources(&[
            &lin_kv_k,
            &lin_kv_v,
            &lin_pool,
            &lin_q,
            &lin_gate,
            &lin_iq,
            &gpu_pool.kv_k,
            &gpu_pool.kv_v,
            &gpu_pool.idx_k_pooled,
            &pag_q,
            &pag_gate,
            &pag_iq,
        ]);
        ctx.qsa_ple().encode_qsa_idx_score_batch(
            enc,
            &score_args,
            (&lin_iq, 0),
            (&lin_pool, 0),
            (&lin_scores, 0),
        );
        ctx.qsa_ple().encode_qsa_idx_score_batch_paged(
            enc,
            &score_args,
            (&pag_iq, 0),
            (&gpu_pool.idx_k_pooled, 0),
            (&pag_scores, 0),
            (&pt_buf, 0),
        );
        ctx.qsa_ple().encode_qsa_gqa_grouped(
            enc,
            &attn_grp_lin,
            (&lin_q, 0),
            (&lin_gate, 0),
            (&lin_kv_k, 0),
            (&lin_kv_v, 0),
            (&lin_sel, 0),
            (&lin_po, 0),
            (&lin_pml, 0),
            (&lin_out_grp, 0),
        );
        ctx.qsa_ple().encode_qsa_gqa_grouped_paged(
            enc,
            &attn_grp_pag,
            (&pag_q, 0),
            (&pag_gate, 0),
            (&gpu_pool.kv_k, 0),
            (&gpu_pool.kv_v, 0),
            (&lin_sel, 0),
            (&pag_po, 0),
            (&pag_pml, 0),
            (&pag_out_grp, 0),
            (&pt_buf, 0),
        );
        ctx.qsa_ple().encode_qsa_gqa(
            enc,
            &attn_dec_lin,
            (&lin_q, last_q_off),
            (&lin_gate, last_q_off),
            (&lin_kv_k, 0),
            (&lin_kv_v, 0),
            (&dec_sel, 0),
            (&lin_po, 0),
            (&lin_pml, 0),
            (&lin_out_dec, 0),
        );
        ctx.qsa_ple().encode_qsa_gqa_paged(
            enc,
            &attn_dec_pag,
            (&pag_q, last_q_off),
            (&pag_gate, last_q_off),
            (&gpu_pool.kv_k, 0),
            (&gpu_pool.kv_v, 0),
            (&dec_sel, 0),
            (&pag_po, 0),
            (&pag_pml, 0),
            (&pag_out_dec, 0),
            (&pt_buf, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let max_abs = |a: &Buffer, b: &Buffer, len: usize| -> f32 {
            let sa = unsafe { std::slice::from_raw_parts(a.contents().cast::<f32>(), len) };
            let sb = unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), len) };
            sa.iter()
                .zip(sb.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert_eq!(
            max_abs(&lin_scores, &pag_scores, n_tok * 64),
            0.0,
            "paged idx_score diverged from linear"
        );
        assert_eq!(
            max_abs(&lin_out_grp, &pag_out_grp, n_tok * n_head * hd),
            0.0,
            "paged gqa_grouped diverged from linear"
        );
        assert_eq!(
            max_abs(&lin_out_dec, &pag_out_dec, n_head * hd),
            0.0,
            "paged gqa_decode diverged from linear"
        );

        // Verify encode_copy_page CoW blit copies physical page 7 -> 3 bit-exact across K, V, pool
        let cb2 = ctx.queue().new_command_buffer();
        gpu_pool.encode_copy_page(cb2, 7, 3);
        cb2.commit();
        cb2.wait_until_completed();

        let check_page_eq =
            |buf: &Buffer, stride_bytes: usize, page_bytes: usize, a: usize, b: usize| {
                let ptr = buf.contents().cast::<u8>();
                let sa = unsafe { std::slice::from_raw_parts(ptr.add(a * page_bytes), page_bytes) };
                let sb = unsafe { std::slice::from_raw_parts(ptr.add(b * page_bytes), page_bytes) };
                assert_eq!(sa, sb, "copied page bytes mismatch (stride={stride_bytes})");
            };
        let page_kv_bytes = evon_kv::PAGE_TOKENS * kv_elem_bytes as usize;
        check_page_eq(&gpu_pool.kv_k, phys_max_ctx, page_kv_bytes, 7, 3);
        check_page_eq(&gpu_pool.kv_v, phys_max_ctx, page_kv_bytes, 7, 3);
        check_page_eq(&gpu_pool.idx_k_pooled, total_pages * 16, 16 * id * 2, 7, 3);
    }

    #[test]
    fn ple_gate_conv_batch_matches_serial_with_snaps() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let q = ctx.qsa_ple();

        let n_tok = 4usize;
        let n_snaps = 2usize;
        let n_embd = 64usize;
        let hc_mult = 4usize;
        let hc_dim = n_embd * hc_mult;
        let conv_kernel = 4usize;
        let ngram_size = 3usize;
        let hist = (conv_kernel - 1) * ngram_size;
        let rms_eps = 1e-6f32;

        let mk_f32 = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 + seed) * 0.137).sin() * 0.4)
                .collect()
        };
        let key_all = mk_f32(n_tok * hc_dim, 1.0);
        let val_all = mk_f32(n_tok * n_embd, 2.0);
        let res_init = mk_f32(n_tok * hc_dim, 3.0);
        let state_init = mk_f32(hist * hc_dim, 4.0);
        let nk_w = mk_f32(hc_dim, 5.0);
        let nq_w = mk_f32(hc_dim, 6.0);
        let nc_w = mk_f32(hc_dim, 7.0);
        let next_w = mk_f32(hc_dim, 8.0);
        let f32_to_f16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x7FFFFF;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };
        let conv_f16: Vec<u16> = (0..hc_dim * conv_kernel)
            .map(|i| f32_to_f16(((i as f32) * 0.071).cos() * 0.25))
            .collect();

        let b_key =
            dev.new_buffer_with_data(key_all.as_ptr().cast(), (key_all.len() * 4) as u64, opts);
        let b_val =
            dev.new_buffer_with_data(val_all.as_ptr().cast(), (val_all.len() * 4) as u64, opts);
        let b_nk = dev.new_buffer_with_data(nk_w.as_ptr().cast(), (nk_w.len() * 4) as u64, opts);
        let b_nq = dev.new_buffer_with_data(nq_w.as_ptr().cast(), (nq_w.len() * 4) as u64, opts);
        let b_nc = dev.new_buffer_with_data(nc_w.as_ptr().cast(), (nc_w.len() * 4) as u64, opts);
        let b_nw =
            dev.new_buffer_with_data(next_w.as_ptr().cast(), (next_w.len() * 4) as u64, opts);
        let b_cw =
            dev.new_buffer_with_data(conv_f16.as_ptr().cast(), (conv_f16.len() * 2) as u64, opts);

        let b_st_ref = dev.new_buffer_with_data(
            state_init.as_ptr().cast(),
            (state_init.len() * 4) as u64,
            opts,
        );
        let b_scr = dev.new_buffer((16_384 * 4) as u64, opts);
        let mut res_ref = vec![0.0f32; n_tok * hc_dim];
        let mut xn_ref = vec![0.0f32; n_tok * hc_dim];
        let mut snap_ref = vec![0.0f32; n_snaps * hist * hc_dim];

        for b in 0..n_tok {
            unsafe {
                let sp = b_scr.contents().cast::<f32>();
                std::ptr::copy_nonoverlapping(res_init[b * hc_dim..].as_ptr(), sp, hc_dim);
            }
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            q.encode_ple_gate_conv(
                enc,
                &PleGateConvArgs {
                    n_embd: n_embd as u32,
                    hc_mult: hc_mult as u32,
                    conv_kernel: conv_kernel as u32,
                    ngram_size: ngram_size as u32,
                    fuse_hc_norm: 1,
                    rms_eps,
                    _pad0: 0,
                    _pad1: 0,
                },
                (&b_key, (b * hc_dim * 4) as u64),
                (&b_val, (b * n_embd * 4) as u64),
                (&b_nk, 0),
                (&b_nq, 0),
                (&b_nc, 0),
                (&b_cw, 0),
                (&b_nw, 0),
                (&b_st_ref, 0),
                (&b_scr, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let sp = b_scr.contents().cast::<f32>();
                res_ref[b * hc_dim..(b + 1) * hc_dim]
                    .copy_from_slice(std::slice::from_raw_parts(sp, hc_dim));
                xn_ref[b * hc_dim..(b + 1) * hc_dim]
                    .copy_from_slice(std::slice::from_raw_parts(sp.add(8192), hc_dim));
                if b < n_snaps {
                    let stp = b_st_ref.contents().cast::<f32>();
                    snap_ref[b * hist * hc_dim..(b + 1) * hist * hc_dim]
                        .copy_from_slice(std::slice::from_raw_parts(stp, hist * hc_dim));
                }
            }
        }

        let b_st_bat = dev.new_buffer_with_data(
            state_init.as_ptr().cast(),
            (state_init.len() * 4) as u64,
            opts,
        );
        let b_res_bat =
            dev.new_buffer_with_data(res_init.as_ptr().cast(), (res_init.len() * 4) as u64, opts);
        let b_xn_bat = dev.new_buffer((n_tok * hc_dim * 4) as u64, opts);
        let b_sn_bat = dev.new_buffer((n_snaps * hist * hc_dim * 4) as u64, opts);
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        q.encode_ple_gate_conv_batch(
            enc,
            &PleGateConvBatchArgs {
                n_tok: n_tok as u32,
                batch_offset: 0,
                n_snaps: n_snaps as u32,
                n_embd: n_embd as u32,
                hc_mult: hc_mult as u32,
                conv_kernel: conv_kernel as u32,
                ngram_size: ngram_size as u32,
                fuse_hc_norm: 1,
                rms_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
            (&b_key, 0),
            (&b_val, 0),
            (&b_nk, 0),
            (&b_nq, 0),
            (&b_nc, 0),
            (&b_cw, 0),
            (&b_nw, 0),
            (&b_st_bat, 0),
            (&b_res_bat, 0),
            (&b_xn_bat, 0),
            (&b_sn_bat, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let max_d = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let s_res = unsafe {
            std::slice::from_raw_parts(b_res_bat.contents().cast::<f32>(), res_ref.len())
        };
        let s_xn =
            unsafe { std::slice::from_raw_parts(b_xn_bat.contents().cast::<f32>(), xn_ref.len()) };
        let s_st_r = unsafe {
            std::slice::from_raw_parts(b_st_ref.contents().cast::<f32>(), state_init.len())
        };
        let s_st_b = unsafe {
            std::slice::from_raw_parts(b_st_bat.contents().cast::<f32>(), state_init.len())
        };
        let s_sn = unsafe {
            std::slice::from_raw_parts(b_sn_bat.contents().cast::<f32>(), snap_ref.len())
        };
        assert!(
            max_d(&res_ref, s_res) < 1e-6,
            "ple res_hc diff={}",
            max_d(&res_ref, s_res)
        );
        assert!(
            max_d(&xn_ref, s_xn) < 1e-6,
            "ple xn diff={}",
            max_d(&xn_ref, s_xn)
        );
        assert!(
            max_d(s_st_r, s_st_b) < 1e-6,
            "ple state diff={}",
            max_d(s_st_r, s_st_b)
        );
        assert!(
            max_d(&snap_ref, s_sn) < 1e-6,
            "ple snap diff={}",
            max_d(&snap_ref, s_sn)
        );
    }

    #[test]
    fn qsa_prep_batch_with_ring_snap_matches_serial() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let opts = MTLResourceOptions::StorageModeShared;
        let qp = ctx.qsa_ple();

        let seq_pos0 = 2u32;
        let n_tok = 3usize;
        let n_snaps = 2usize;
        let max_ctx = 64usize;
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let hd = 256usize;
        let n_ih = 4usize;
        let id = 128usize;
        let kpool = 4u32;
        let kv_elem_bytes = 144usize;
        let rms_eps = 1e-6f32;
        let rope_freq_base = 1e7f32;
        let sections = [11i32, 11, 10, 0];

        let mk = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 + seed) * 0.113).sin() * 0.5)
                .collect()
        };
        let q_full = mk(n_tok * n_head * hd * 2, 1.0);
        let k_in = mk(n_tok * n_head_kv * hd, 2.0);
        let v_in = mk(n_tok * n_head_kv * hd, 3.0);
        let iq_raw = mk(n_tok * n_ih * id, 4.0);
        let ik_raw = mk(n_tok * id, 5.0);
        let ring_init = mk(4 * id, 6.0);
        let qn = mk(hd, 7.0);
        let kn = mk(hd, 8.0);
        let iqn = mk(id, 9.0);
        let ikn = mk(id, 10.0);

        let b_qf =
            dev.new_buffer_with_data(q_full.as_ptr().cast(), (q_full.len() * 4) as u64, opts);
        let b_k = dev.new_buffer_with_data(k_in.as_ptr().cast(), (k_in.len() * 4) as u64, opts);
        let b_v = dev.new_buffer_with_data(v_in.as_ptr().cast(), (v_in.len() * 4) as u64, opts);
        let b_iqr =
            dev.new_buffer_with_data(iq_raw.as_ptr().cast(), (iq_raw.len() * 4) as u64, opts);
        let b_ikr =
            dev.new_buffer_with_data(ik_raw.as_ptr().cast(), (ik_raw.len() * 4) as u64, opts);
        let b_qn = dev.new_buffer_with_data(qn.as_ptr().cast(), (qn.len() * 4) as u64, opts);
        let b_kn = dev.new_buffer_with_data(kn.as_ptr().cast(), (kn.len() * 4) as u64, opts);
        let b_iqn = dev.new_buffer_with_data(iqn.as_ptr().cast(), (iqn.len() * 4) as u64, opts);
        let b_ikn = dev.new_buffer_with_data(ikn.as_ptr().cast(), (ikn.len() * 4) as u64, opts);

        let r_ring = dev.new_buffer_with_data(
            ring_init.as_ptr().cast(),
            (ring_init.len() * 4) as u64,
            opts,
        );
        let r_snap = dev.new_buffer((n_snaps * 4 * id * 4) as u64, opts);
        let r_q = dev.new_buffer((n_tok * n_head * hd * 4) as u64, opts);
        let r_g = dev.new_buffer((n_tok * n_head * hd * 4) as u64, opts);
        let r_iq = dev.new_buffer((n_tok * n_ih * id * 4) as u64, opts);
        let r_kk = dev.new_buffer((n_head_kv * max_ctx * kv_elem_bytes) as u64, opts);
        let r_kv = dev.new_buffer((n_head_kv * max_ctx * kv_elem_bytes) as u64, opts);
        let r_pool = dev.new_buffer(((max_ctx / 4) * id * 2) as u64, opts);

        for b in 0..n_tok {
            let p_b = seq_pos0 + b as u32;
            let slot = (p_b % kpool) as u64;
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            qp.encode_copy_f32(
                enc,
                (&b_ikr, (b * id * 4) as u64),
                (&r_ring, slot * id as u64 * 4),
                id as u32,
            );
            enc.memory_barrier_with_resources(&[&r_ring]);
            if b < n_snaps {
                qp.encode_copy_f32(
                    enc,
                    (&r_ring, 0),
                    (&r_snap, (b * 4 * id * 4) as u64),
                    (4 * id) as u32,
                );
            }
            qp.encode_qsa_prep(
                enc,
                &QsaPrepArgs {
                    seq_pos: p_b,
                    max_ctx: max_ctx as u32,
                    n_head: n_head as u32,
                    n_head_kv: n_head_kv as u32,
                    head_dim: hd as u32,
                    n_idx_head: n_ih as u32,
                    idx_dim: id as u32,
                    kpool,
                    n_rot: 64,
                    kv_mode: 1,
                    rope_freq_base,
                    rms_eps,
                    pos: [p_b as i32; 4],
                    sections,
                },
                (&b_qf, (b * n_head * hd * 2 * 4) as u64),
                (&b_k, (b * n_head_kv * hd * 4) as u64),
                (&b_v, (b * n_head_kv * hd * 4) as u64),
                (&b_iqr, (b * n_ih * id * 4) as u64),
                (&r_ring, 0),
                (&b_qn, 0),
                (&b_kn, 0),
                (&b_iqn, 0),
                (&b_ikn, 0),
                (&r_q, (b * n_head * hd * 4) as u64),
                (&r_g, (b * n_head * hd * 4) as u64),
                (&r_iq, (b * n_ih * id * 4) as u64),
                (&r_kk, 0),
                (&r_kv, 0),
                (&r_pool, 0),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }

        let p_ring = dev.new_buffer_with_data(
            ring_init.as_ptr().cast(),
            (ring_init.len() * 4) as u64,
            opts,
        );
        let p_snap = dev.new_buffer((n_snaps * 4 * id * 4) as u64, opts);
        let p_q = dev.new_buffer((n_tok * n_head * hd * 4) as u64, opts);
        let p_g = dev.new_buffer((n_tok * n_head * hd * 4) as u64, opts);
        let p_iq = dev.new_buffer((n_tok * n_ih * id * 4) as u64, opts);
        let p_kk = dev.new_buffer((n_head_kv * max_ctx * kv_elem_bytes) as u64, opts);
        let p_kv = dev.new_buffer((n_head_kv * max_ctx * kv_elem_bytes) as u64, opts);
        let p_pool = dev.new_buffer(((max_ctx / 4) * id * 2) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        qp.encode_qsa_prep_batch(
            enc,
            &QsaPrepBatchArgs {
                seq_pos0,
                n_tok: n_tok as u32,
                max_ctx: max_ctx as u32,
                n_head: n_head as u32,
                n_head_kv: n_head_kv as u32,
                head_dim: hd as u32,
                n_idx_head: n_ih as u32,
                idx_dim: id as u32,
                kpool,
                n_rot: 64,
                kv_mode: 1,
                rope_freq_base,
                rms_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                sections,
            },
            (&b_qf, 0),
            (&b_k, 0),
            (&b_v, 0),
            (&b_iqr, 0),
            (&b_ikr, 0),
            (&p_ring, 0),
            (&b_qn, 0),
            (&b_kn, 0),
            (&b_iqn, 0),
            (&b_ikn, 0),
            (&p_q, 0),
            (&p_g, 0),
            (&p_iq, 0),
            (&p_kk, 0),
            (&p_kv, 0),
            (&p_pool, 0),
        );
        enc.memory_barrier_with_resources(&[&p_kk, &p_kv, &p_pool, &p_q, &p_g, &p_iq]);
        qp.encode_qsa_ring_update_snap_batch(
            enc,
            &QsaRingSnapArgs {
                seq_pos0,
                n_tok: n_tok as u32,
                kpool,
                idx_dim: id as u32,
                n_snaps: n_snaps as u32,
                snap_stride_floats: (4 * id) as u32,
                layer_ring_off_floats: 0,
                _pad0: 0,
            },
            (&b_ikr, 0),
            (&p_ring, 0),
            (&p_snap, 0),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        let approx_f32 = |a: &metal::Buffer, b: &metal::Buffer, n: usize, nm: &str| {
            let fa = unsafe { std::slice::from_raw_parts(a.contents().cast::<f32>(), n / 4) };
            let fb = unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), n / 4) };
            let d = fa
                .iter()
                .zip(fb.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(d < 1e-6, "{nm} max_abs={d:.3e}");
        };
        let eq_bytes = |a: &metal::Buffer, b: &metal::Buffer, n: usize, nm: &str| {
            let sa = unsafe { std::slice::from_raw_parts(a.contents().cast::<u8>(), n) };
            let sb = unsafe { std::slice::from_raw_parts(b.contents().cast::<u8>(), n) };
            assert_eq!(sa, sb, "{nm} byte mismatch");
        };
        approx_f32(&r_q, &p_q, n_tok * n_head * hd * 4, "q");
        eq_bytes(&r_g, &p_g, n_tok * n_head * hd * 4, "gate");
        approx_f32(&r_iq, &p_iq, n_tok * n_ih * id * 4, "idx_q");
        eq_bytes(&r_ring, &p_ring, 4 * id * 4, "idx_k_ring");
        eq_bytes(&r_snap, &p_snap, n_snaps * 4 * id * 4, "idx_k_ring_snap");
        let rp = unsafe { std::slice::from_raw_parts(r_pool.contents().cast::<u8>(), id * 2) };
        let pp = unsafe { std::slice::from_raw_parts(p_pool.contents().cast::<u8>(), id * 2) };
        assert_eq!(rp, pp, "idx_k_pooled[0] mismatch");
    }

    #[test]
    fn qsa_idx_score_tiled_and_gqa_v2_match_reference_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = MTLResourceOptions::StorageModeShared;
        let f32_to_f16_bits = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            if e <= 0 {
                s
            } else if e >= 31 {
                s | 0x7C00
            } else {
                s | ((e as u16) << 10) | (((b >> 13) & 0x3FF) as u16)
            }
        };

        let n_tok = 17usize;
        let seq_pos0 = 3000u32;
        let kpool = 4u32;
        let n_top_pool = 128u32;
        let n_head = 16u32;
        let n_head_kv = 2u32;
        let hd = 256u32;
        let n_ih = 4u32;
        let id = 128u32;
        let n_pages = 64u32;
        let max_ctx = n_pages * 64u32;
        let kv_elem_bytes = 144u64;
        let score_stride = max_ctx / kpool;
        let sel_stride = n_top_pool * kpool + kpool + 32u32;
        let q_stride = n_head * hd;

        // Permuted page table (bijection over 64 pages)
        let page_tbl: Vec<u32> = (0..n_pages).map(|p| (p * 17 + 5) % n_pages).collect();
        let b_pt =
            dev.new_buffer_with_data(page_tbl.as_ptr().cast(), (page_tbl.len() * 4) as u64, opts);

        let idx_q: Vec<f32> = (0..n_tok * (n_ih * id) as usize)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let n_phys_pools = (max_ctx / kpool) as usize;
        let mut idx_k_lin = vec![0u16; n_phys_pools * id as usize];
        let mut idx_k_pag = vec![0u16; n_phys_pools * id as usize];
        for p in 0..n_phys_pools {
            let pp = ((page_tbl[p / 16] * 16) + (p as u32 % 16)) as usize;
            for d in 0..id as usize {
                let f = (((p * 13 + d * 7) as f32) * 0.019).cos() * 0.25;
                let h = f32_to_f16_bits(f);
                idx_k_lin[p * id as usize + d] = h;
                idx_k_pag[pp * id as usize + d] = h;
            }
        }
        let b_iq = dev.new_buffer_with_data(idx_q.as_ptr().cast(), (idx_q.len() * 4) as u64, opts);
        let b_ikl = dev.new_buffer_with_data(
            idx_k_lin.as_ptr().cast(),
            (idx_k_lin.len() * 2) as u64,
            opts,
        );
        let b_ikp = dev.new_buffer_with_data(
            idx_k_pag.as_ptr().cast(),
            (idx_k_pag.len() * 2) as u64,
            opts,
        );
        let sc_bytes = (n_tok * score_stride as usize * 4) as u64;
        let sc_ref = dev.new_buffer(sc_bytes, opts);
        let sc_til = dev.new_buffer(sc_bytes, opts);
        let sc_pref = dev.new_buffer(sc_bytes, opts);
        let sc_ptil = dev.new_buffer(sc_bytes, opts);

        let ia = QsaIdxScoreBatchArgs {
            seq_pos0,
            n_tok: n_tok as u32,
            kpool,
            n_top_pool,
            n_idx_head: n_ih,
            idx_dim: id,
            score_stride,
            scale: 0.125,
        };

        // GQA inputs (kv_mode = 1, Q4_0)
        let q_all: Vec<f32> = (0..n_tok * q_stride as usize)
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let gate_all: Vec<f32> = (0..n_tok * q_stride as usize)
            .map(|i| ((i as f32) * 0.023).cos() * 0.4)
            .collect();
        let kv_bytes = (n_head_kv as u64 * max_ctx as u64 * kv_elem_bytes) as usize;
        let mut kk_lin = vec![0u8; kv_bytes];
        let mut kv_lin = vec![0u8; kv_bytes];
        let mut kk_pag = vec![0u8; kv_bytes];
        let mut kv_pag = vec![0u8; kv_bytes];
        let max_used = (seq_pos0 as usize) + n_tok + 1;
        for kh in 0..n_head_kv as usize {
            for pos in 0..max_used {
                let ppos = ((page_tbl[pos / 64] as usize) << 6) | (pos & 63);
                let lo = (kh * max_ctx as usize + pos) * kv_elem_bytes as usize;
                let po = (kh * max_ctx as usize + ppos) * kv_elem_bytes as usize;
                for j in 0..kv_elem_bytes as usize {
                    let v1 = ((pos * 29 + kh * 11 + j * 13) % 251) as u8;
                    let v2 = ((pos * 37 + kh * 7 + j * 17) % 251) as u8;
                    kk_lin[lo + j] = v1;
                    kk_pag[po + j] = v1;
                    kv_lin[lo + j] = v2;
                    kv_pag[po + j] = v2;
                }
                for blk in 0..8 {
                    let dm = f32_to_f16_bits(0.05).to_le_bytes();
                    kk_lin[lo + blk * 18..lo + blk * 18 + 2].copy_from_slice(&dm);
                    kk_pag[po + blk * 18..po + blk * 18 + 2].copy_from_slice(&dm);
                    kv_lin[lo + blk * 18..lo + blk * 18 + 2].copy_from_slice(&dm);
                    kv_pag[po + blk * 18..po + blk * 18 + 2].copy_from_slice(&dm);
                }
            }
        }
        let b_qa = dev.new_buffer_with_data(q_all.as_ptr().cast(), (q_all.len() * 4) as u64, opts);
        let b_ga =
            dev.new_buffer_with_data(gate_all.as_ptr().cast(), (gate_all.len() * 4) as u64, opts);
        let b_kkl = dev.new_buffer_with_data(kk_lin.as_ptr().cast(), kk_lin.len() as u64, opts);
        let b_kvl = dev.new_buffer_with_data(kv_lin.as_ptr().cast(), kv_lin.len() as u64, opts);
        let b_kkp = dev.new_buffer_with_data(kk_pag.as_ptr().cast(), kk_pag.len() as u64, opts);
        let b_kvp = dev.new_buffer_with_data(kv_pag.as_ptr().cast(), kv_pag.len() as u64, opts);
        let b_sel = dev.new_buffer((n_tok * sel_stride as usize * 4) as u64, opts);

        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        qp.encode_qsa_idx_score_batch(enc, &ia, (&b_iq, 0), (&b_ikl, 0), (&sc_ref, 0));
        qp.encode_qsa_idx_score_tiled(enc, &ia, (&b_iq, 0), (&b_ikl, 0), (&sc_til, 0));
        qp.encode_qsa_idx_score_batch_paged(
            enc,
            &ia,
            (&b_iq, 0),
            (&b_ikp, 0),
            (&sc_pref, 0),
            (&b_pt, 0),
        );
        qp.encode_qsa_idx_score_tiled_paged(
            enc,
            &ia,
            (&b_iq, 0),
            (&b_ikp, 0),
            (&sc_ptil, 0),
            (&b_pt, 0),
        );
        enc.memory_barrier_with_resources(&[&sc_ref]);
        qp.encode_qsa_selvec_1tg(
            enc,
            &QsaSelBatchArgs {
                seq_pos0,
                n_tok: n_tok as u32,
                kpool,
                n_top_pool,
                score_stride,
                sel_stride,
                _pad0: 0,
                _pad1: 0,
            },
            (&sc_ref, 0),
            (&b_sel, 0),
        );
        enc.memory_barrier_with_resources(&[&b_sel]);

        let mut gqa_outs = Vec::new();
        for n_splits in [1u32, 4u32] {
            let part_o_stride = n_head * n_splits * hd;
            let part_ml_stride = n_head * n_splits * 2;
            let aa = QsaAttnBatchArgs {
                seq_pos0,
                n_tok: n_tok as u32,
                max_ctx,
                n_head,
                n_head_kv,
                head_dim: hd,
                kpool,
                n_top_pool,
                n_splits,
                kv_mode: 1,
                q_stride,
                sel_stride,
                part_o_stride,
                part_ml_stride,
                kq_scale: 1.0 / (hd as f32).sqrt(),
                _pad0: 0,
            };
            let po = dev.new_buffer((n_tok * part_o_stride as usize * 4) as u64, opts);
            let pml = dev.new_buffer((n_tok * part_ml_stride as usize * 4) as u64, opts);
            let o_r = dev.new_buffer((n_tok * q_stride as usize * 4) as u64, opts);
            let o_v2 = dev.new_buffer((n_tok * q_stride as usize * 4) as u64, opts);
            let o_pr = dev.new_buffer((n_tok * q_stride as usize * 4) as u64, opts);
            let o_pv2 = dev.new_buffer((n_tok * q_stride as usize * 4) as u64, opts);
            qp.encode_qsa_gqa_grouped(
                enc,
                &aa,
                (&b_qa, 0),
                (&b_ga, 0),
                (&b_kkl, 0),
                (&b_kvl, 0),
                (&b_sel, 0),
                (&po, 0),
                (&pml, 0),
                (&o_r, 0),
            );
            qp.encode_qsa_gqa_grouped_v2(
                enc,
                &aa,
                (&b_qa, 0),
                (&b_ga, 0),
                (&b_kkl, 0),
                (&b_kvl, 0),
                (&b_sel, 0),
                (&po, 0),
                (&pml, 0),
                (&o_v2, 0),
            );
            qp.encode_qsa_gqa_grouped_paged(
                enc,
                &aa,
                (&b_qa, 0),
                (&b_ga, 0),
                (&b_kkp, 0),
                (&b_kvp, 0),
                (&b_sel, 0),
                (&po, 0),
                (&pml, 0),
                (&o_pr, 0),
                (&b_pt, 0),
            );
            qp.encode_qsa_gqa_grouped_paged_v2(
                enc,
                &aa,
                (&b_qa, 0),
                (&b_ga, 0),
                (&b_kkp, 0),
                (&b_kvp, 0),
                (&b_sel, 0),
                (&po, 0),
                (&pml, 0),
                (&o_pv2, 0),
                (&b_pt, 0),
            );
            gqa_outs.push((n_splits, o_r, o_v2, o_pr, o_pv2));
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();

        for b in 0..n_tok {
            let np = ((seq_pos0 + b as u32 + 1) / kpool) as usize;
            let base = b * score_stride as usize;
            let sr = unsafe {
                std::slice::from_raw_parts(
                    sc_ref.contents().cast::<f32>(),
                    n_tok * score_stride as usize,
                )
            };
            let st = unsafe {
                std::slice::from_raw_parts(
                    sc_til.contents().cast::<f32>(),
                    n_tok * score_stride as usize,
                )
            };
            let spr = unsafe {
                std::slice::from_raw_parts(
                    sc_pref.contents().cast::<f32>(),
                    n_tok * score_stride as usize,
                )
            };
            let spt = unsafe {
                std::slice::from_raw_parts(
                    sc_ptil.contents().cast::<f32>(),
                    n_tok * score_stride as usize,
                )
            };
            assert_eq!(
                &sr[base..base + np],
                &st[base..base + np],
                "idx_score tiled b={b}"
            );
            assert_eq!(
                &sr[base..base + np],
                &spr[base..base + np],
                "idx_score paged b={b}"
            );
            assert_eq!(
                &sr[base..base + np],
                &spt[base..base + np],
                "idx_score tiled_paged b={b}"
            );
        }
        let n_out = n_tok * q_stride as usize;
        for (ns, o_r, o_v2, o_pr, o_pv2) in gqa_outs {
            let sr = unsafe { std::slice::from_raw_parts(o_r.contents().cast::<u8>(), n_out * 4) };
            let sv = unsafe { std::slice::from_raw_parts(o_v2.contents().cast::<u8>(), n_out * 4) };
            let spr =
                unsafe { std::slice::from_raw_parts(o_pr.contents().cast::<u8>(), n_out * 4) };
            let spv =
                unsafe { std::slice::from_raw_parts(o_pv2.contents().cast::<u8>(), n_out * 4) };
            assert_eq!(sr, sv, "gqa_v2 bit-exact mismatch n_splits={ns}");
            assert_eq!(sr, spr, "gqa_paged bit-exact mismatch n_splits={ns}");
            assert_eq!(sr, spv, "gqa_paged_v2 bit-exact mismatch n_splits={ns}");
        }
    }

    #[test]
    fn stage2c4p_qsa_gqa_grouped_mma_matches_v2() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = metal::MTLResourceOptions::StorageModeShared;

        let n_head = 16u32;
        let n_head_kv = 2u32;
        let hd = 256u32;
        let max_ctx = 640u32;
        let kpool = 4u32;
        let n_top_pool = 32u32;
        let q_stride = n_head * hd;
        let sel_stride = 2080u32;
        let part_o_stride = 65_536u32;
        let part_ml_stride = 512u32;

        let page_size = 64u32;
        let n_pages = max_ctx / page_size;
        let page_table: Vec<u32> = (0..n_pages).rev().collect();
        let b_pt = dev.new_buffer_with_data(
            page_table.as_ptr().cast(),
            (page_table.len() * 4) as u64,
            opts,
        );

        for kv_mode in [1u32, 0u32] {
            let elem_bytes = if kv_mode == 1 { 144usize } else { 512usize };
            let cache_len = n_head_kv as usize * max_ctx as usize * elem_bytes;
            let mut k_lin = vec![0u8; cache_len];
            let mut v_lin = vec![0u8; cache_len];
            for i in 0..cache_len {
                k_lin[i] = ((i * 37 + 13) % 256) as u8;
                v_lin[i] = ((i * 53 + 7) % 256) as u8;
            }
            if kv_mode == 1 {
                for off in (0..cache_len).step_by(18) {
                    k_lin[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                    v_lin[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                }
            } else {
                for off in (0..cache_len).step_by(2) {
                    let h = 0x2000u16 | (((off * 17) & 0x0FFF) as u16);
                    k_lin[off..off + 2].copy_from_slice(&h.to_le_bytes());
                    v_lin[off..off + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            let mut k_pag = vec![0u8; cache_len];
            let mut v_pag = vec![0u8; cache_len];
            for h in 0..n_head_kv as usize {
                for pos in 0..max_ctx as usize {
                    let p_id = pos / page_size as usize;
                    let off_p = pos % page_size as usize;
                    let phys = page_table[p_id] as usize * page_size as usize + off_p;
                    let src = (h * max_ctx as usize + pos) * elem_bytes;
                    let dst = (h * max_ctx as usize + phys) * elem_bytes;
                    k_pag[dst..dst + elem_bytes].copy_from_slice(&k_lin[src..src + elem_bytes]);
                    v_pag[dst..dst + elem_bytes].copy_from_slice(&v_lin[src..src + elem_bytes]);
                }
            }
            let b_kkl = dev.new_buffer_with_data(k_lin.as_ptr().cast(), cache_len as u64, opts);
            let b_kvl = dev.new_buffer_with_data(v_lin.as_ptr().cast(), cache_len as u64, opts);
            let b_kkp = dev.new_buffer_with_data(k_pag.as_ptr().cast(), cache_len as u64, opts);
            let b_kvp = dev.new_buffer_with_data(v_pag.as_ptr().cast(), cache_len as u64, opts);

            for (n_tok, seq_pos0) in [(1usize, 64u32), (8, 512), (32, 512)] {
                let q_all: Vec<f32> = (0..n_tok * q_stride as usize)
                    .map(|i| (i as f32 * 0.013).sin() * 0.25)
                    .collect();
                let gate_all: Vec<f32> = (0..n_tok * q_stride as usize)
                    .map(|i| (i as f32 * 0.019).cos() * 0.5)
                    .collect();
                let mut sel_all = vec![-1i32; n_tok * sel_stride as usize];
                for b in 0..n_tok {
                    let n_kv = seq_pos0 + b as u32 + 1;
                    let n_pool = n_kv / kpool;
                    let take_p = n_top_pool.min(n_pool);
                    let mut idx = 0usize;
                    for p in 0..take_p {
                        let base_p = if n_pool <= n_top_pool {
                            p
                        } else {
                            (p * 3) % n_pool
                        };
                        for o in 0..kpool {
                            sel_all[b * sel_stride as usize + idx] = (base_p * kpool + o) as i32;
                            idx += 1;
                        }
                    }
                    for pos in (n_pool * kpool)..n_kv {
                        sel_all[b * sel_stride as usize + idx] = pos as i32;
                        idx += 1;
                    }
                }
                let b_qa =
                    dev.new_buffer_with_data(q_all.as_ptr().cast(), (q_all.len() * 4) as u64, opts);
                let b_ga = dev.new_buffer_with_data(
                    gate_all.as_ptr().cast(),
                    (gate_all.len() * 4) as u64,
                    opts,
                );
                let b_sel = dev.new_buffer_with_data(
                    sel_all.as_ptr().cast(),
                    (sel_all.len() * 4) as u64,
                    opts,
                );
                let n_out = n_tok * q_stride as usize;
                for n_splits in [2u32, 4, 8, 16] {
                    let aa = QsaAttnBatchArgs {
                        max_ctx,
                        n_head,
                        n_head_kv,
                        head_dim: hd,
                        seq_pos0,
                        kpool,
                        n_top_pool,
                        n_tok: n_tok as u32,
                        n_splits,
                        kv_mode,
                        q_stride,
                        sel_stride,
                        part_o_stride,
                        part_ml_stride,
                        kq_scale: 1.0 / (hd as f32).sqrt(),
                        _pad0: 0,
                    };
                    let po1 = dev.new_buffer((n_tok * part_o_stride as usize * 4) as u64, opts);
                    let pml1 = dev.new_buffer((n_tok * part_ml_stride as usize * 4) as u64, opts);
                    let po2 = dev.new_buffer((n_tok * part_o_stride as usize * 4) as u64, opts);
                    let pml2 = dev.new_buffer((n_tok * part_ml_stride as usize * 4) as u64, opts);
                    let po3 = dev.new_buffer((n_tok * part_o_stride as usize * 4) as u64, opts);
                    let pml3 = dev.new_buffer((n_tok * part_ml_stride as usize * 4) as u64, opts);
                    let o_ref = dev.new_buffer((n_out * 4) as u64, opts);
                    let o_mma = dev.new_buffer((n_out * 4) as u64, opts);
                    let o_pmma = dev.new_buffer((n_out * 4) as u64, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    qp.encode_qsa_gqa_grouped_v2(
                        enc,
                        &aa,
                        (&b_qa, 0),
                        (&b_ga, 0),
                        (&b_kkl, 0),
                        (&b_kvl, 0),
                        (&b_sel, 0),
                        (&po1, 0),
                        (&pml1, 0),
                        (&o_ref, 0),
                    );
                    qp.encode_qsa_gqa_grouped_mma(
                        enc,
                        &aa,
                        (&b_qa, 0),
                        (&b_ga, 0),
                        (&b_kkl, 0),
                        (&b_kvl, 0),
                        (&b_sel, 0),
                        (&po2, 0),
                        (&pml2, 0),
                        (&o_mma, 0),
                    );
                    qp.encode_qsa_gqa_grouped_paged_mma(
                        enc,
                        &aa,
                        (&b_qa, 0),
                        (&b_ga, 0),
                        (&b_kkp, 0),
                        (&b_kvp, 0),
                        (&b_sel, 0),
                        (&po3, 0),
                        (&pml3, 0),
                        (&o_pmma, 0),
                        (&b_pt, 0),
                    );
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    unsafe {
                        let sr = std::slice::from_raw_parts(o_ref.contents().cast::<f32>(), n_out);
                        let sm = std::slice::from_raw_parts(o_mma.contents().cast::<f32>(), n_out);
                        let sp = std::slice::from_raw_parts(o_pmma.contents().cast::<f32>(), n_out);
                        let em = sr
                            .iter()
                            .zip(sm.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let ep = sr
                            .iter()
                            .zip(sp.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            em < 1e-4 && ep < 1e-4,
                            "qsa_mma kv={kv_mode} n_tok={n_tok} sp0={seq_pos0} ns={n_splits} err={em:.3e}/{ep:.3e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn stage2c4w_qsa_idx_score_mma_matches_batch() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = MTLResourceOptions::StorageModeShared;

        let max_pools = 10_000usize;
        let kpool = 4u32;
        let n_pages = (max_pools * kpool as usize).div_ceil(64) + 1;
        let pt: Vec<u32> = (0..n_pages as u32)
            .map(|i| (n_pages as u32 - 1) - i)
            .collect();
        let b_pt = dev.new_buffer_with_data(pt.as_ptr().cast(), (pt.len() * 4) as u64, opts);

        let idx_q: Vec<f32> = (0..32 * 512)
            .map(|i| (i as f32 * 0.037).sin() * 0.5)
            .collect();
        let mut idx_k_lin = vec![0u16; max_pools * 128];
        let mut idx_k_pag = vec![0u16; n_pages * 16 * 128];
        for p in 0..max_pools {
            let log_pos = p * (kpool as usize);
            let phys_p = (pt[log_pos / 64] as usize) * 16 + (log_pos % 64) / (kpool as usize);
            for d in 0..128 {
                let v = ((p * 17 + d * 13) as f32 * 0.019).cos() * 0.4;
                let h = f32_to_f16(v);
                idx_k_lin[p * 128 + d] = h;
                idx_k_pag[phys_p * 128 + d] = h;
            }
        }
        let b_iq = dev.new_buffer_with_data(idx_q.as_ptr().cast(), (idx_q.len() * 4) as u64, opts);
        let b_kl = dev.new_buffer_with_data(
            idx_k_lin.as_ptr().cast(),
            (idx_k_lin.len() * 2) as u64,
            opts,
        );
        let b_kp = dev.new_buffer_with_data(
            idx_k_pag.as_ptr().cast(),
            (idx_k_pag.len() * 2) as u64,
            opts,
        );

        for seq_pos0 in [4096u32, 36_000u32] {
            for n_tok in [8u32, 16, 32] {
                let args = QsaIdxScoreBatchArgs {
                    seq_pos0,
                    n_tok,
                    kpool,
                    n_top_pool: 512,
                    n_idx_head: 4,
                    idx_dim: 128,
                    score_stride: max_pools as u32,
                    scale: 1.0 / 128.0f32.sqrt(),
                };
                let sc_ref = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let sc_lin = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let sc_pag = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                qp.encode_qsa_idx_score_batch(enc, &args, (&b_iq, 0), (&b_kl, 0), (&sc_ref, 0));
                qp.encode_qsa_idx_score_mma(enc, &args, (&b_iq, 0), (&b_kl, 0), (&sc_lin, 0));
                qp.encode_qsa_idx_score_mma_paged(
                    enc,
                    &args,
                    (&b_iq, 0),
                    (&b_kp, 0),
                    (&sc_pag, 0),
                    (&b_pt, 0),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let sr =
                        std::slice::from_raw_parts(sc_ref.contents().cast::<f32>(), 32 * max_pools);
                    let sl =
                        std::slice::from_raw_parts(sc_lin.contents().cast::<f32>(), 32 * max_pools);
                    let sp =
                        std::slice::from_raw_parts(sc_pag.contents().cast::<f32>(), 32 * max_pools);
                    let mut max_l = 0.0f32;
                    let mut max_p = 0.0f32;
                    for b in 0..n_tok as usize {
                        let np = ((seq_pos0 + b as u32 + 1) / kpool) as usize;
                        for p in 0..np {
                            let idx = b * max_pools + p;
                            max_l = max_l.max((sr[idx] - sl[idx]).abs());
                            max_p = max_p.max((sr[idx] - sp[idx]).abs());
                        }
                    }
                    println!("idx_mma sp0={seq_pos0} nt={n_tok}: lin={max_l:.3e} pag={max_p:.3e}");
                    assert!(
                        max_l < 1e-4 && max_p < 1e-4,
                        "idx_mma sp0={seq_pos0} nt={n_tok} err={max_l:.3e}/{max_p:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c4x_qsa_kernels_match_reference() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = MTLResourceOptions::StorageModeShared;

        // 1. idx_score_mma32(_paged) vs batch
        let max_pools = 10_000usize;
        let kpool = 4u32;
        let n_pages = (max_pools * kpool as usize).div_ceil(64) + 1;
        let pt: Vec<u32> = (0..n_pages as u32)
            .map(|i| (n_pages as u32 - 1) - i)
            .collect();
        let b_pt = dev.new_buffer_with_data(pt.as_ptr().cast(), (pt.len() * 4) as u64, opts);
        let idx_q: Vec<f32> = (0..32 * 512)
            .map(|i| (i as f32 * 0.037).sin() * 0.5)
            .collect();
        let mut idx_k_lin = vec![0u16; max_pools * 128];
        let mut idx_k_pag = vec![0u16; n_pages * 16 * 128];
        for p in 0..max_pools {
            let log_pos = p * (kpool as usize);
            let phys_p = (pt[log_pos / 64] as usize) * 16 + (log_pos % 64) / (kpool as usize);
            for d in 0..128 {
                let h = f32_to_f16(((p * 17 + d * 13) as f32 * 0.019).cos() * 0.4);
                idx_k_lin[p * 128 + d] = h;
                idx_k_pag[phys_p * 128 + d] = h;
            }
        }
        let b_iq = dev.new_buffer_with_data(idx_q.as_ptr().cast(), (idx_q.len() * 4) as u64, opts);
        let b_kl = dev.new_buffer_with_data(
            idx_k_lin.as_ptr().cast(),
            (idx_k_lin.len() * 2) as u64,
            opts,
        );
        let b_kp = dev.new_buffer_with_data(
            idx_k_pag.as_ptr().cast(),
            (idx_k_pag.len() * 2) as u64,
            opts,
        );
        for seq_pos0 in [4096u32, 36_000u32] {
            for n_tok in [8u32, 16, 32] {
                let args = QsaIdxScoreBatchArgs {
                    seq_pos0,
                    n_tok,
                    kpool,
                    n_top_pool: 512,
                    n_idx_head: 4,
                    idx_dim: 128,
                    score_stride: max_pools as u32,
                    scale: 1.0 / 128.0f32.sqrt(),
                };
                let sc_r = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let sc_l = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let sc_p = dev.new_buffer((32 * max_pools * 4) as u64, opts);
                let cb = ctx.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                qp.encode_qsa_idx_score_batch(enc, &args, (&b_iq, 0), (&b_kl, 0), (&sc_r, 0));
                qp.encode_qsa_idx_score_mma32(enc, &args, (&b_iq, 0), (&b_kl, 0), (&sc_l, 0));
                qp.encode_qsa_idx_score_mma32_paged(
                    enc,
                    &args,
                    (&b_iq, 0),
                    (&b_kp, 0),
                    (&sc_p, 0),
                    (&b_pt, 0),
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let sr =
                        std::slice::from_raw_parts(sc_r.contents().cast::<f32>(), 32 * max_pools);
                    let sl =
                        std::slice::from_raw_parts(sc_l.contents().cast::<f32>(), 32 * max_pools);
                    let sp =
                        std::slice::from_raw_parts(sc_p.contents().cast::<f32>(), 32 * max_pools);
                    let (mut ml, mut mp) = (0.0f32, 0.0f32);
                    for b in 0..n_tok as usize {
                        let np = ((seq_pos0 + b as u32 + 1) / kpool) as usize;
                        for p in 0..np {
                            let i = b * max_pools + p;
                            ml = ml.max((sr[i] - sl[i]).abs());
                            mp = mp.max((sr[i] - sp[i]).abs());
                        }
                    }
                    println!("idx_mma32 sp0={seq_pos0} nt={n_tok}: lin={ml:.3e} pag={mp:.3e}");
                    assert!(ml < 1e-4 && mp < 1e-4);
                }
            }
        }

        // 2. selvec_top512_1tg_fast strictly 0 diffs vs selvec_top512_1tg
        for n_pool in [600usize, 1024usize, 4096usize, 16384usize] {
            for mode in [0u32, 1u32, 2u32] {
                let scores: Vec<f32> = (0..n_pool)
                    .map(|i| match mode {
                        0 => ((i as f32 * 0.137).sin() * 12.34) + ((i as f32 * 0.011).cos() * 3.21),
                        1 => ((i * 37) % 13) as f32 - 6.0,
                        _ => 1.25,
                    })
                    .collect();
                let args = QsaSelBatchArgs {
                    seq_pos0: (n_pool * 4 - 1) as u32,
                    kpool: 4,
                    n_top_pool: 512,
                    n_tok: 1,
                    score_stride: n_pool as u32,
                    sel_stride: 2080,
                    _pad0: 0,
                    _pad1: 0,
                };
                let b_sc =
                    dev.new_buffer_with_data(scores.as_ptr().cast(), (n_pool * 4) as u64, opts);
                let run_s = |pso: &metal::ComputePipelineState| {
                    let b_sel = dev.new_buffer(2080 * 4, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<QsaSelBatchArgs>() as u64,
                        (&args as *const QsaSelBatchArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&b_sc), 0);
                    enc.set_buffer(2, Some(&b_sel), 0);
                    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    b_sel
                };
                let a_buf = run_s(&qp.qsa_selvec_top512_1tg);
                let b_buf = run_s(&qp.qsa_selvec_top512_1tg_fast);
                unsafe {
                    let a = std::slice::from_raw_parts(a_buf.contents().cast::<i32>(), 2080);
                    let b = std::slice::from_raw_parts(b_buf.contents().cast::<i32>(), 2080);
                    assert_eq!(
                        a.iter().zip(b.iter()).filter(|(x, y)| x != y).count(),
                        0,
                        "selvec_fast mismatch n_pool={n_pool} mode={mode}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c5f_selvec_r256_t1024_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("Metal context");
        let qp = ctx.qsa_ple();
        let dev = ctx.device();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        for n_pool in [513usize, 600, 1024, 4096, 16384] {
            for mode in [0u32, 1, 2] {
                let scores: Vec<f32> = (0..n_pool)
                    .map(|i| match mode {
                        0 => ((i as f32 * 0.137).sin() * 12.34) + ((i as f32 * 0.011).cos() * 3.21),
                        1 => ((i * 37) % 13) as f32 - 6.0,
                        _ => -1.25,
                    })
                    .collect();
                let args = QsaSelBatchArgs {
                    seq_pos0: (n_pool * 4 - 1) as u32,
                    kpool: 4,
                    n_top_pool: 512,
                    n_tok: 1,
                    score_stride: n_pool as u32,
                    sel_stride: 2080,
                    _pad0: 0,
                    _pad1: 0,
                };
                let b_sc =
                    dev.new_buffer_with_data(scores.as_ptr().cast(), (n_pool * 4) as u64, opts);
                let run_s = |pso: &metal::ComputePipelineState, tpg: u64| {
                    let b_sel = dev.new_buffer(2080 * 4, opts);
                    let cb = ctx.queue().new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(pso);
                    enc.set_bytes(
                        0,
                        mem::size_of::<QsaSelBatchArgs>() as u64,
                        (&args as *const QsaSelBatchArgs).cast(),
                    );
                    enc.set_buffer(1, Some(&b_sc), 0);
                    enc.set_buffer(2, Some(&b_sel), 0);
                    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(tpg, 1, 1));
                    enc.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    b_sel
                };
                let a_buf = run_s(&qp.qsa_selvec_top512_1tg_fast, 256);
                let b_buf = run_s(&qp.qsa_selvec_top512_1tg_r256_t1024, 1024);
                unsafe {
                    let a = std::slice::from_raw_parts(a_buf.contents().cast::<i32>(), 2080);
                    let b = std::slice::from_raw_parts(b_buf.contents().cast::<i32>(), 2080);
                    assert_eq!(
                        a.iter().zip(b.iter()).filter(|(x, y)| x != y).count(),
                        0,
                        "selvec_r256_t1024 mismatch n_pool={n_pool} mode={mode}"
                    );
                }
            }
        }
    }

    #[test]
    fn stage2c5j_ple_3k_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let qp = ctx.qsa_ple();
        let n_embd = 2048usize;
        let hc_mult = 4usize;
        let hc_dim = n_embd * hc_mult;
        let hist = 9usize;
        let max_b = 36usize;
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mk = |n: usize| ctx.device().new_buffer((n * 4) as u64, opts);
        let k_orig = mk(max_b * hc_dim);
        let k_ref = mk(max_b * hc_dim);
        let k_alt = mk(max_b * hc_dim);
        let val = mk(max_b * n_embd);
        let nk = mk(hc_dim);
        let nq = mk(hc_dim);
        let nc = mk(hc_dim);
        let nh = mk(hc_dim);
        let cv = ctx.device().new_buffer((hc_dim * 4 * 2) as u64, opts);
        let rhc_orig = mk(max_b * hc_dim);
        let rhc_ref = mk(max_b * hc_dim);
        let rhc_alt = mk(max_b * hc_dim);
        let xn_ref = mk(max_b * hc_dim);
        let xn_alt = mk(max_b * hc_dim);
        let st_orig = mk(hist * hc_dim);
        let st_ref = mk(hist * hc_dim);
        let st_alt = mk(hist * hc_dim);
        let sn_ref = mk(4 * hist * hc_dim);
        let sn_alt = mk(4 * hist * hc_dim);

        let mut seed = 0x2C5A_0001_CAFE_BABEu64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        unsafe {
            for (b, n) in [
                (&k_orig, max_b * hc_dim),
                (&val, max_b * n_embd),
                (&nk, hc_dim),
                (&nq, hc_dim),
                (&nc, hc_dim),
                (&nh, hc_dim),
                (&rhc_orig, max_b * hc_dim),
                (&st_orig, hist * hc_dim),
            ] {
                let p = b.contents().cast::<f32>();
                for i in 0..n {
                    *p.add(i) = rng() * 0.5;
                }
            }
            let cp = cv.contents().cast::<u16>();
            for i in 0..(hc_dim * 4) {
                *cp.add(i) = 0x3800u16; // +0.5 in f16
            }
        }
        let assert_eq_f32 = |a: &metal::BufferRef, b: &metal::BufferRef, n: usize, lbl: &str| {
            let mut diffs = 0usize;
            let mut ma = 0.0f32;
            let mut first = None;
            unsafe {
                let pa = a.contents().cast::<f32>();
                let pb = b.contents().cast::<f32>();
                for i in 0..n {
                    let va = *pa.add(i);
                    let vb = *pb.add(i);
                    if va.to_bits() != vb.to_bits() {
                        diffs += 1;
                        ma = ma.max((va - vb).abs());
                        if first.is_none() {
                            first = Some((i, va, vb));
                        }
                    }
                }
            }
            assert_eq!(
                diffs, 0,
                "stage2c5j_ple_3k_bit_exact mismatch in {lbl} max_abs={ma:.3e} first={first:?}"
            );
        };
        for &(nt, bo, nsn) in &[
            (1u32, 0u32, 0u32),
            (3, 0, 2),
            (4, 3, 2),
            (8, 0, 0),
            (32, 0, 0),
        ] {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_orig.contents(),
                    k_ref.contents(),
                    max_b * hc_dim * 4,
                );
                std::ptr::copy_nonoverlapping(
                    k_orig.contents(),
                    k_alt.contents(),
                    max_b * hc_dim * 4,
                );
                std::ptr::copy_nonoverlapping(
                    rhc_orig.contents(),
                    rhc_ref.contents(),
                    max_b * hc_dim * 4,
                );
                std::ptr::copy_nonoverlapping(
                    rhc_orig.contents(),
                    rhc_alt.contents(),
                    max_b * hc_dim * 4,
                );
                std::ptr::copy_nonoverlapping(
                    st_orig.contents(),
                    st_ref.contents(),
                    hist * hc_dim * 4,
                );
                std::ptr::copy_nonoverlapping(
                    st_orig.contents(),
                    st_alt.contents(),
                    hist * hc_dim * 4,
                );
            }
            let args = PleGateConvBatchArgs {
                n_tok: nt,
                batch_offset: bo,
                n_snaps: nsn,
                n_embd: n_embd as u32,
                hc_mult: hc_mult as u32,
                conv_kernel: 4,
                ngram_size: 3,
                fuse_hc_norm: 1,
                rms_eps: 1e-6,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            // Reference: original single-kernel ple_gate_conv_batch
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&qp.ple_gate_conv_batch);
            enc.set_bytes(
                0,
                std::mem::size_of::<PleGateConvBatchArgs>() as u64,
                (&args as *const PleGateConvBatchArgs).cast(),
            );
            enc.set_buffer(1, Some(&k_ref), 0);
            enc.set_buffer(2, Some(&val), 0);
            enc.set_buffer(3, Some(&nk), 0);
            enc.set_buffer(4, Some(&nq), 0);
            enc.set_buffer(5, Some(&nc), 0);
            enc.set_buffer(6, Some(&cv), 0);
            enc.set_buffer(7, Some(&nh), 0);
            enc.set_buffer(8, Some(&st_ref), 0);
            enc.set_buffer(9, Some(&rhc_ref), 0);
            enc.set_buffer(10, Some(&xn_ref), 0);
            enc.set_buffer(11, Some(&sn_ref), 0);
            enc.dispatch_thread_groups(MTLSize::new(hc_mult as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            // Candidate: encode_ple_gate_conv_batch (routes to 3-kernel path)
            let cb2 = ctx.queue().new_command_buffer();
            let enc2 =
                cb2.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            qp.encode_ple_gate_conv_batch(
                enc2,
                &args,
                (&k_alt, 0),
                (&val, 0),
                (&nk, 0),
                (&nq, 0),
                (&nc, 0),
                (&cv, 0),
                (&nh, 0),
                (&st_alt, 0),
                (&rhc_alt, 0),
                (&xn_alt, 0),
                (&sn_alt, 0),
            );
            enc2.end_encoding();
            cb2.commit();
            cb2.wait_until_completed();

            let off_n = bo as usize * hc_dim;
            let len_n = nt as usize * hc_dim;
            assert_eq_f32(
                &rhc_ref,
                &rhc_alt,
                off_n + len_n,
                &format!("rhc nt={nt} bo={bo}"),
            );
            assert_eq_f32(
                &xn_ref,
                &xn_alt,
                off_n + len_n,
                &format!("xn nt={nt} bo={bo}"),
            );
            assert_eq_f32(
                &st_ref,
                &st_alt,
                hist * hc_dim,
                &format!("st nt={nt} bo={bo}"),
            );
            if nsn > 0 {
                assert_eq_f32(
                    &sn_ref,
                    &sn_alt,
                    nsn as usize * hist * hc_dim,
                    &format!("snap nt={nt} bo={bo}"),
                );
            }
        }
    }

    #[test]
    fn stage2c5q_gqa_s14k_bit_exact() {
        let ctx = crate::EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let (max_ctx, n_head, n_head_kv, hd, nt, ns) = (1024usize, 16u32, 2u32, 256u32, 8u32, 4u32);
        let mut seed = 0x2C5A_0011_2233_4455u64;
        let next_f32 = |s: &mut u64| {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (((*s >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        let fill_f32 = |s: &mut u64, n: usize| {
            let mut v = vec![0.0f32; n];
            for x in &mut v {
                *x = next_f32(s) * 0.5;
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), (n * 4) as u64, opts)
        };
        let fill_q4 = |s: &mut u64, nb: usize| {
            let mut v = vec![0u8; nb];
            for off in (0..nb).step_by(18) {
                v[off] = 0x00;
                v[off + 1] = 0x2C;
                for j in 2..18 {
                    if off + j < nb {
                        v[off + j] = (next_f32(s).to_bits() ^ (j as u32 * 0x9E37)) as u8;
                    }
                }
            }
            dev.new_buffer_with_data(v.as_ptr().cast(), nb as u64, opts)
        };
        let b_q = fill_f32(&mut seed, nt as usize * 4096);
        let b_g = fill_f32(&mut seed, nt as usize * 4096);
        let b_kk = fill_q4(&mut seed, n_head_kv as usize * max_ctx * 144);
        let b_kv = fill_q4(&mut seed, n_head_kv as usize * max_ctx * 144);
        let mut sel = vec![-1i32; nt as usize * 640];
        for b in 0..nt as usize {
            for i in 0..600usize {
                sel[b * 640 + i] = ((i + b * 3) % 700) as i32;
            }
        }
        let b_sel = dev.new_buffer_with_data(sel.as_ptr().cast(), (sel.len() * 4) as u64, opts);
        let pt: Vec<u32> = (0..(max_ctx / 64) as u32).rev().collect();
        let b_pt = dev.new_buffer_with_data(pt.as_ptr().cast(), (pt.len() * 4) as u64, opts);
        let po_r = dev.new_buffer((nt as usize * 16 * ns as usize * 256 * 4) as u64, opts);
        let po_a = dev.new_buffer((nt as usize * 16 * ns as usize * 256 * 4) as u64, opts);
        let ml_r = dev.new_buffer((nt as usize * 16 * ns as usize * 2 * 4) as u64, opts);
        let ml_a = dev.new_buffer((nt as usize * 16 * ns as usize * 2 * 4) as u64, opts);
        let aa = QsaAttnBatchArgs {
            max_ctx: max_ctx as u32,
            n_head,
            n_head_kv,
            head_dim: hd,
            seq_pos0: 700,
            kpool: 4,
            n_top_pool: 140,
            n_tok: nt,
            n_splits: ns,
            kv_mode: 1,
            kq_scale: 1.0 / 16.0,
            q_stride: 4096,
            sel_stride: 640,
            part_o_stride: 16 * ns * 256,
            part_ml_stride: 16 * ns * 2,
            _pad0: 0,
        };
        for paged in [false, true] {
            let (p_ref, p_alt) = if paged {
                (
                    &qp.qsa_gqa_grouped_paged_mma,
                    &qp.qsa_gqa_grouped_paged_s14k_5q,
                )
            } else {
                (&qp.qsa_gqa_grouped_mma, &qp.qsa_gqa_grouped_s14k_5q)
            };
            let cb = ctx.queue().new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            for (p, po, ml) in [(p_ref, &po_r, &ml_r), (p_alt, &po_a, &ml_a)] {
                enc.set_compute_pipeline_state(p);
                enc.set_bytes(
                    0,
                    mem::size_of::<QsaAttnBatchArgs>() as u64,
                    (&aa as *const QsaAttnBatchArgs).cast(),
                );
                enc.set_buffer(1, Some(&b_q), 0);
                enc.set_buffer(2, Some(&b_g), 0);
                enc.set_buffer(3, Some(&b_kk), 0);
                enc.set_buffer(4, Some(&b_kv), 0);
                enc.set_buffer(5, Some(&b_sel), 0);
                enc.set_buffer(6, Some(po), 0);
                enc.set_buffer(7, Some(ml), 0);
                if paged || std::ptr::eq(p, &qp.qsa_gqa_grouped_s14k_5q) {
                    enc.set_buffer(8, Some(&b_pt), 0);
                }
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(n_head_kv * ns), u64::from(nt), 1),
                    MTLSize::new(128, 1, 1),
                );
                enc.memory_barrier_with_resources(&[po, ml]);
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            unsafe {
                let n_po = nt as usize * 16 * ns as usize * 256;
                let a = std::slice::from_raw_parts(po_r.contents().cast::<u32>(), n_po);
                let b = std::slice::from_raw_parts(po_a.contents().cast::<u32>(), n_po);
                assert_eq!(a, b, "5Q s14k paged={paged} part_o must be bit-exact");
                let n_ml = nt as usize * 16 * ns as usize * 2;
                let ma = std::slice::from_raw_parts(ml_r.contents().cast::<u32>(), n_ml);
                let mb = std::slice::from_raw_parts(ml_a.contents().cast::<u32>(), n_ml);
                assert_eq!(ma, mb, "5Q s14k paged={paged} part_ml must be bit-exact");
            }
        }
    }

    #[test]
    fn stage2c5r_idx_score_k128_bit_exact() {
        let ctx = EvonMetalContext::new().expect("metal ctx");
        let dev = ctx.device();
        let qp = ctx.qsa_ple();
        let opts = MTLResourceOptions::StorageModeShared;
        let seq_pos0 = 4096u32;
        let max_pools = 1040u32;
        let n_pages = ((seq_pos0 + 32) / 64 + 1) as usize;
        let b_iq = dev.new_buffer((32 * 512 * 4) as u64, opts);
        let b_kp = dev.new_buffer((max_pools as u64) * 128 * 2, opts);
        let b_pt = dev.new_buffer((n_pages * 4) as u64, opts);
        let sc_ref = dev.new_buffer((32 * max_pools as u64) * 4, opts);
        let sc_tst = dev.new_buffer((32 * max_pools as u64) * 4, opts);
        let mut seed = 0x52C5_1280_CAFE_BABEu64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 32) & 0xFFFF) as f32 / 65535.0) - 0.5
        };
        unsafe {
            let iq = b_iq.contents().cast::<f32>();
            for i in 0..(32 * 512) {
                *iq.add(i) = rng() * 2.0;
            }
            let kp = b_kp.contents().cast::<u16>();
            for i in 0..(max_pools as usize * 128) {
                let v = rng() * 0.5;
                let bits = v.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
                let h = if exp <= 0 {
                    sign
                } else if exp >= 31 {
                    sign | 0x7BFF
                } else {
                    sign | ((exp as u16) << 10) | (((bits >> 13) & 0x3FF) as u16)
                };
                *kp.add(i) = h;
            }
            let pt = b_pt.contents().cast::<u32>();
            for i in 0..n_pages {
                *pt.add(i) = ((n_pages - 1 - i) as u32).min(n_pages as u32 - 1);
            }
        }
        for nt in [16u32, 24u32, 32u32] {
            for paged in [false, true] {
                unsafe {
                    std::ptr::write_bytes(
                        sc_ref.contents().cast::<u8>(),
                        0,
                        sc_ref.length() as usize,
                    );
                    std::ptr::write_bytes(
                        sc_tst.contents().cast::<u8>(),
                        0,
                        sc_tst.length() as usize,
                    );
                }
                let args = QsaIdxScoreBatchArgs {
                    seq_pos0,
                    n_tok: nt,
                    kpool: 4,
                    n_top_pool: 512,
                    n_idx_head: 4,
                    idx_dim: 128,
                    score_stride: max_pools,
                    scale: 1.0 / 128.0f32.sqrt(),
                };
                let cb = ctx.queue().new_command_buffer();
                let enc = cb
                    .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
                if paged {
                    qp.encode_qsa_idx_score_mma32_paged(
                        enc,
                        &args,
                        (&b_iq, 0),
                        (&b_kp, 0),
                        (&sc_ref, 0),
                        (&b_pt, 0),
                    );
                    qp.encode_qsa_idx_score_k128_paged_5r(
                        enc,
                        &args,
                        (&b_iq, 0),
                        (&b_kp, 0),
                        (&sc_tst, 0),
                        (&b_pt, 0),
                    );
                } else {
                    qp.encode_qsa_idx_score_mma(enc, &args, (&b_iq, 0), (&b_kp, 0), (&sc_ref, 0));
                    qp.encode_qsa_idx_score_k128_5r(
                        enc,
                        &args,
                        (&b_iq, 0),
                        (&b_kp, 0),
                        (&sc_tst, 0),
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                unsafe {
                    let n = nt as usize * max_pools as usize;
                    let a = std::slice::from_raw_parts(sc_ref.contents().cast::<u32>(), n);
                    let b = std::slice::from_raw_parts(sc_tst.contents().cast::<u32>(), n);
                    assert_eq!(a, b, "5R k128 nt={nt} paged={paged} must be bit-exact");
                }
            }
        }
    }
}
