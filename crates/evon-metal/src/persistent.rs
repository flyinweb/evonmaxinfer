//! Persistent single-dispatch device-barrier decode mega-kernel (`0` Metal encoder barriers!).

#[cfg(target_os = "macos")]
use std::mem;

#[cfg(target_os = "macos")]
use metal::{
    BufferRef, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef, Library, MTLSize,
};

#[cfg(target_os = "macos")]
use crate::MetalError;

/// Fixed `f32` scratch offsets (all 16-byte aligned, total `38_400` floats = `150 KiB`).
pub mod scratch_layout {
    /// Hyper-connection residual stream `[8192]`.
    pub const OFF_RES_HC: usize = 0;
    /// Grouped-normed HC input `[8192]`.
    pub const OFF_XN: usize = 8_192;
    /// HC low-rank activation `[256]`.
    pub const OFF_LO: usize = 16_384;
    /// HC scatter inject weights `[4]` (padded to 16).
    pub const OFF_INJ: usize = 16_640;
    /// Mixed single-stream activation `[2048]`.
    pub const OFF_MIXED: usize = 16_656;
    /// DeltaNet fused QKVZ projection `[12288]`.
    pub const OFF_QKVZ: usize = 18_704;
    /// DeltaNet beta/alpha projection `[64]`.
    pub const OFF_BA: usize = 30_992;
    /// DeltaNet recurrent output `[4096]`.
    pub const OFF_GDN_OUT: usize = 31_056;
    /// Block output (`ssm_out` or `shexp_down`) `[2048]`.
    pub const OFF_BLK_OUT: usize = 35_152;
    /// Shared-expert intermediate SwiGLU activation `[512]`.
    pub const OFF_SHEXP_MID: usize = 37_200;
    /// MoE router logits `[256]`.
    pub const OFF_ROUTER_LOGIT: usize = 37_712;
    /// Shared-expert sigmoid scalar gate `[1]` (padded to 4).
    pub const OFF_SHEXP_GATE: usize = 37_968;
    /// Total scratch buffer size in `f32` elements (`150 KiB`).
    pub const TOTAL_FLOATS: usize = 38_400;
}

/// Argument struct for `kernel_evon_grid_barrier_stress`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BarrierStressArgs {
    /// Number of resident threadgroups.
    pub n_tgs: u32,
    /// Number of write-sync-verify-sync rounds.
    pub n_rounds: u32,
    /// Threads per threadgroup.
    pub tpg: u32,
    /// Struct padding.
    pub _pad: u32,
}

/// Per-layer weight-offset descriptor for `kernel_evon_persistent_decode_pass`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PersistentLayerDesc {
    /// `1` for DeltaNet linear-attention layers, `0` for QSA layers.
    pub is_recr: u32,
    /// Explicit struct padding.
    pub _pad: u32,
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
    /// Dense slot index (`0..29`) into DeltaNet state / conv buffers.
    pub gdn_slot: u32,
    /// Explicit struct padding.
    pub _pad2: u32,
}

/// Top-level arguments for `kernel_evon_persistent_decode_pass`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PersistentDecodeArgs {
    /// Number of trunk layers to execute (`40` for full model).
    pub n_layers: u32,
    /// Number of persistent resident threadgroups (`32` on M1 Max).
    pub n_tgs: u32,
    /// `0` = exact Stage 2A A/B (`1,321.29 MB`); `1` = include 40L F32 router + Q8_0 shexp.
    pub include_ffn_shexp: u32,
    /// Explicit struct padding.
    pub _pad: u32,
    /// Byte offset of `output.weight` (`Q5_K [2048, 248320]`).
    pub output_weight_off: u64,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Explicit struct padding.
    pub _pad2: u32,
}

/// Precompiled Stage 2B-1 persistent decode pipelines.
#[cfg(target_os = "macos")]
pub struct PersistentPipelines {
    /// Device-scope grid barrier coherence & latency stress test.
    pub grid_barrier_stress: ComputePipelineState,
    /// Persistent single-dispatch 40-layer decode mega-kernel (`0` encoder barriers).
    pub decode_pass: ComputePipelineState,
    /// Lean 40-layer persistent trunk without `Q5_K` `lm_head` (paired with `mv_q5_k_nr2`).
    pub trunk_pass: ComputePipelineState,
}

#[cfg(target_os = "macos")]
impl PersistentPipelines {
    /// Compiles Stage 2B-1 persistent pipelines from an already-built Metal library.
    pub fn from_library(device: &DeviceRef, lib: &Library) -> Result<Self, MetalError> {
        let make = |name: &str| -> Result<ComputePipelineState, MetalError> {
            let f = lib.get_function(name, None).map_err(MetalError::Compile)?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(MetalError::Compile)
        };
        Ok(Self {
            grid_barrier_stress: make("kernel_evon_grid_barrier_stress")?,
            decode_pass: make("kernel_evon_persistent_decode_pass")?,
            trunk_pass: make("kernel_evon_persistent_trunk_pass")?,
        })
    }

    /// Encodes `kernel_evon_persistent_decode_pass` as a single Metal dispatch (`0` encoder barriers).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_persistent_decode(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PersistentDecodeArgs,
        descs: (&BufferRef, u64),
        weights: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        ssm_state: (&BufferRef, u64),
        logits_out: (&BufferRef, u64),
        bar_state: (&BufferRef, u64),
        threads_per_tg: u64,
    ) {
        self.encode_pipe(
            &self.decode_pass,
            enc,
            args,
            descs,
            weights,
            scratch,
            conv_in,
            conv_out,
            ssm_state,
            logits_out,
            bar_state,
            threads_per_tg,
        );
    }

    /// Encodes lean `kernel_evon_persistent_trunk_pass` (no `Q5_K` `lm_head`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_persistent_trunk(
        &self,
        enc: &ComputeCommandEncoderRef,
        args: &PersistentDecodeArgs,
        descs: (&BufferRef, u64),
        weights: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        ssm_state: (&BufferRef, u64),
        logits_out: (&BufferRef, u64),
        bar_state: (&BufferRef, u64),
        threads_per_tg: u64,
    ) {
        self.encode_pipe(
            &self.trunk_pass,
            enc,
            args,
            descs,
            weights,
            scratch,
            conv_in,
            conv_out,
            ssm_state,
            logits_out,
            bar_state,
            threads_per_tg,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_pipe(
        &self,
        pipe: &ComputePipelineState,
        enc: &ComputeCommandEncoderRef,
        args: &PersistentDecodeArgs,
        descs: (&BufferRef, u64),
        weights: (&BufferRef, u64),
        scratch: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        ssm_state: (&BufferRef, u64),
        logits_out: (&BufferRef, u64),
        bar_state: (&BufferRef, u64),
        threads_per_tg: u64,
    ) {
        enc.set_compute_pipeline_state(pipe);
        enc.set_bytes(
            0,
            mem::size_of::<PersistentDecodeArgs>() as u64,
            (args as *const PersistentDecodeArgs).cast(),
        );
        enc.set_buffer(1, Some(descs.0), descs.1);
        enc.set_buffer(2, Some(weights.0), weights.1);
        enc.set_buffer(3, Some(scratch.0), scratch.1);
        enc.set_buffer(4, Some(conv_in.0), conv_in.1);
        enc.set_buffer(5, Some(conv_out.0), conv_out.1);
        enc.set_buffer(6, Some(ssm_state.0), ssm_state.1);
        enc.set_buffer(7, Some(logits_out.0), logits_out.1);
        enc.set_buffer(8, Some(bar_state.0), bar_state.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(args.n_tgs), 1, 1),
            MTLSize::new(threads_per_tg, 1, 1),
        );
    }
}
