//! Cross-platform Metal compute context and kernel launchers for `evonmaxinfer`.
//!
//! On Apple Silicon macOS, shaders are compiled directly via the Metal driver with optional
//! `MTLBinaryArchive` caching. On non-macOS hosts (e.g., Linux CI), calls return
//! [`MetalError::UnsupportedPlatform`] cleanly while still exposing embedded shader sources.

use evon_core::CoreError;

pub mod batch;
pub mod engine;
pub mod mega;
pub mod moe;
pub mod persistent;
pub mod qwen4;
pub mod scheduler;

/// Embedded Metal source for `HyperHadamard-256` rotation kernels.
pub const SHADER_HYPER_HADAMARD: &str = include_str!("../shaders/hyper_hadamard_256.metal");

/// Embedded Metal source for fused decode kernels (`EVHC`, `EVBA`, `EVDN`, `EVFM`).
pub const SHADER_DECODE_FUSE: &str = include_str!("../shaders/evon_decode_fuse.metal");

/// Embedded Metal source for QSA `SelectionVector` late-materialization kernel.
pub const SHADER_QSA_SELVEC: &str = include_str!("../shaders/qsa_selvec.metal");

/// Embedded Metal source for Stage 2A zero-copy mega-kernels (`Q8_0`/`Q4_K`/`Q5_K` + HC + DeltaNet).
pub const SHADER_MEGA_DECODE: &str = include_str!("../shaders/evon_mega_decode.metal");

/// Embedded Metal source for Stage 2B-1 persistent single-dispatch device-barrier decode mega-kernel.
pub const SHADER_PERSISTENT_DECODE: &str = include_str!("../shaders/evon_persistent_decode.metal");

/// Embedded Metal source for Stage 2B-2 zero-copy sparse MoE IQ kernels.
pub const SHADER_MOE_IQ: &str = include_str!("../shaders/evon_moe_iq.metal");

/// Embedded Metal source for Stage 2C-1 QSA attention, Engram PLE, `IQ4_NL` embedding, and `output_hc`.
pub const SHADER_QSA_PLE: &str = include_str!("../shaders/evon_qsa_ple.metal");

/// Embedded Metal source for Stage 2C-3B multi-token batched forward and MTP draft kernels.
pub const SHADER_BATCH: &str = include_str!("../shaders/evon_batch.metal");

#[cfg(target_os = "macos")]
pub use batch::{
    encode_full_40l_forward_multislot, encode_full_40l_forward_multislot_ex,
    encode_full_40l_forward_multislot_paged, BatchPipelines, MtpBatchScratch, Qwen4BatchScratch,
};
pub use batch::{
    BatchLogitsMode, BatchSlotRun, BATCH_MAX, MAX_LOGITS_SLOTS, PREFILL_BATCH_MAX, QSA_CHUNK_MAX,
    SNAP_MAX,
};
pub use scheduler::{BatchStepPlan, BatchTokenEntry, ContinuousBatchScheduler, SeqPhase, SeqSlot};

#[cfg(target_os = "macos")]
pub use engine::{
    AnchorBoundary, GenerateOptions, GenerateOutput, LiveEngineDiagnostics, PrefillStats,
    PrefixCacheConfig, PrefixCacheStats, Qwen4NativeEngine, WarmupPrefixSpec, WarmupReport,
    MAX_TOKEN_PROVENANCE_ENTRIES,
};
#[cfg(target_os = "macos")]
pub use mega::{
    command_buffer_gpu_seconds, MegaPipelines, ShardWeights, WeightSource, ZeroCopyMmapView,
};
#[cfg(target_os = "macos")]
pub use moe::{
    build_persistent_moe_source, moe_scratch_layout, MoeDownMergeArgs, MoeGateUpArgs,
    MoeGateUpP1dArgs, MoeGateUpRoutedArgs, MoeGroupSortArgs, MoePipelines, MoeRouteArgs,
    MoeRouteGroupArgs, PersistentLayerStepArgs, PersistentMoeLayerDesc,
};
#[cfg(target_os = "macos")]
pub use persistent::{PersistentDecodeArgs, PersistentLayerDesc, PersistentPipelines};
#[cfg(target_os = "macos")]
pub use qwen4::{
    CopyArgs, GdnFastArgs, GdnQkvzBaArgs, HcDownFastArgs, HcDownQ4KArgs, ModelHeadOffsets,
    MtpEhArgs, MtpLayerOffsets, MtpMetalState, OutputHcArgs, PagedKvGpuPool, PleGateConvArgs,
    PleGateConvBatchArgs, PleLayerOffsets, PleProjArgs, QsaAttnArgs, QsaAttnBatchArgs,
    QsaIdxScoreArgs, QsaIdxScoreBatchArgs, QsaLayerOffsets, QsaOutArgs, QsaPlePipelines,
    QsaPrepArgs, QsaPrepBatchArgs, QsaProjArgs, QsaRingSnapArgs, QsaSelBatchArgs, Qwen4MetalState,
    RecurrentPrefixCache, RouterShexpArgs, SsmOutEvdnArgs, TokEmbdArgs,
};

/// Phase-1 bare-metal Apple Silicon GPU specialization profiles (`0` new PSOs, bit-exact).
/// Performance is strictly #1 — zero generic fallback overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipProfile {
    /// Apple M2 Max (`38` GPU cores, `48 MiB` SLC, `346.48 GB/s` measured read-only DRAM ceiling).
    M2Max38c,
    /// Apple M1 Pro (`14` GPU cores, `24 MiB` SLC, `16 GiB` physical RAM reference MacBook Pro).
    M1Pro14c,
}

impl ChipProfile {
    /// Detects the active Phase-1 profile from the Metal device name, honoring optional
    /// `EVON_CHIP_PROFILE=m2max|m1pro` for cross-profile A/B benchmarking.
    #[must_use]
    pub fn detect(device_name: &str) -> Self {
        if let Ok(ov) = std::env::var("EVON_CHIP_PROFILE") {
            match ov.trim().to_ascii_lowercase().as_str() {
                "m2max" | "m2-max" | "m2max38c" => return Self::M2Max38c,
                "m1pro" | "m1-pro" | "m1pro14c" => return Self::M1Pro14c,
                _ => {}
            }
        }
        if device_name.contains("M1 Pro") {
            Self::M1Pro14c
        } else {
            Self::M2Max38c
        }
    }

    /// Returns the short canonical label for telemetry and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M2Max38c => "m2max-38c",
            Self::M1Pro14c => "m1pro-14c",
        }
    }
}

/// Errors returned by Metal initialization, shader compilation, or kernel dispatch.
#[derive(Debug, thiserror::Error)]
pub enum MetalError {
    /// Host OS does not support Apple Metal (expected on Linux CI).
    #[error("metal backend is only supported on macOS Apple Silicon")]
    UnsupportedPlatform,
    /// No Metal-capable GPU was found (e.g., headless CI VM).
    #[error("no Metal system default device available")]
    NoDevice,
    /// Shader compilation or pipeline creation failed.
    #[error("metal compile error: {0}")]
    Compile(String),
    /// Input tensor validation failed.
    #[error(transparent)]
    Core(#[from] CoreError),
    /// GGUF shard or tokenizer load error.
    #[error(transparent)]
    Gguf(#[from] evon_gguf::GgufError),
    /// Runtime inference error (e.g. context limit exceeded).
    #[error("inference error: {0}")]
    Runtime(String),
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::mem;

    use evon_core::{CoreError, HADAMARD_DIM};
    use metal::{
        CommandQueue, CompileOptions, ComputePipelineState, Device, DeviceRef, MTLResourceOptions,
        MTLSize,
    };

    use super::{
        mega::{MegaPipelines, ZeroCopyMmapView},
        moe::{build_persistent_moe_source, MoePipelines},
        persistent::{BarrierStressArgs, PersistentPipelines},
        qwen4::QsaPlePipelines,
        BatchPipelines, ChipProfile, MetalError, SHADER_BATCH, SHADER_DECODE_FUSE,
        SHADER_HYPER_HADAMARD, SHADER_MEGA_DECODE, SHADER_MOE_IQ, SHADER_PERSISTENT_DECODE,
        SHADER_QSA_PLE, SHADER_QSA_SELVEC,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HadamardArgs {
        n_rows: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HcArgs {
        n_lo: i32,
        hc: i32,
        nt: i32,
        inv_hc: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BaArgs {
        h: i32,
        nt: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DnArgs {
        d: i32,
        h: i32,
        nt: i32,
        eps: f32,
        z_tok_stride: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FmArgs {
        d: i32,
        nt: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SelvecArgs {
        n_top_pool: i32,
        kpool: i32,
        n_tail: i32,
        n_sel_padded: i32,
        n_kv: i32,
        n_pool: i32,
    }

    /// Compiled Metal compute engine holding prebuilt pipeline states.
    pub struct EvonMetalContext {
        device: Device,
        chip_profile: ChipProfile,
        queue: CommandQueue,
        p_had_fwd: ComputePipelineState,
        p_had_inv: ComputePipelineState,
        p_had_inv_gated: ComputePipelineState,
        p_evhc: ComputePipelineState,
        p_evba: ComputePipelineState,
        p_evdn: ComputePipelineState,
        p_evfm: ComputePipelineState,
        p_selvec: ComputePipelineState,
        mega: MegaPipelines,
        persistent: PersistentPipelines,
        moe: MoePipelines,
        qsa_ple: QsaPlePipelines,
        batch: BatchPipelines,
    }

    impl EvonMetalContext {
        /// Initializes the default Apple Silicon Metal device and compiles embedded kernels.
        pub fn new() -> Result<Self, MetalError> {
            let device = Device::system_default().ok_or(MetalError::NoDevice)?;
            let queue = device.new_command_queue();
            let opts = CompileOptions::new();

            let lib_had = device
                .new_library_with_source(SHADER_HYPER_HADAMARD, &opts)
                .map_err(MetalError::Compile)?;
            let lib_fuse = device
                .new_library_with_source(SHADER_DECODE_FUSE, &opts)
                .map_err(MetalError::Compile)?;
            let lib_qsa = device
                .new_library_with_source(SHADER_QSA_SELVEC, &opts)
                .map_err(MetalError::Compile)?;
            let lib_mega = device
                .new_library_with_source(SHADER_MEGA_DECODE, &opts)
                .map_err(MetalError::Compile)?;
            let lib_persistent = device
                .new_library_with_source(SHADER_PERSISTENT_DECODE, &opts)
                .map_err(MetalError::Compile)?;
            let lib_moe = device
                .new_library_with_source(SHADER_MOE_IQ, &opts)
                .map_err(MetalError::Compile)?;
            let pmoe_src = build_persistent_moe_source(SHADER_PERSISTENT_DECODE, SHADER_MOE_IQ);
            let lib_pmoe = device
                .new_library_with_source(&pmoe_src, &opts)
                .map_err(MetalError::Compile)?;
            let lib_qsa_ple = device
                .new_library_with_source(SHADER_QSA_PLE, &opts)
                .map_err(MetalError::Compile)?;
            let lib_batch = device
                .new_library_with_source(SHADER_BATCH, &opts)
                .map_err(MetalError::Compile)?;

            let make_pipe = |lib: &metal::Library, name: &str| -> Result<_, MetalError> {
                let func = lib.get_function(name, None).map_err(MetalError::Compile)?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(MetalError::Compile)
            };

            let chip_profile = ChipProfile::detect(device.name());
            let mega = MegaPipelines::from_library(&device, &lib_mega)?;
            let persistent = PersistentPipelines::from_library(&device, &lib_persistent)?;
            let moe = MoePipelines::from_libraries(&device, &lib_moe, &lib_pmoe)?;
            let qsa_ple = QsaPlePipelines::from_library(&device, &lib_qsa_ple)?;
            let batch = BatchPipelines::from_library(&device, &lib_batch)?;

            Ok(Self {
                device: device.clone(),
                chip_profile,
                queue,
                p_had_fwd: make_pipe(&lib_had, "kernel_evon_hadamard_256_fwd")?,
                p_had_inv: make_pipe(&lib_had, "kernel_evon_hadamard_256_inv")?,
                p_had_inv_gated: make_pipe(&lib_had, "kernel_evon_hadamard_256_inv_gated")?,
                p_evhc: make_pipe(&lib_fuse, "kernel_evon_hc_lo_inject")?,
                p_evba: make_pipe(&lib_fuse, "kernel_evon_deltanet_ba")?,
                p_evdn: make_pipe(&lib_fuse, "kernel_evon_rms_norm_sigmoid_mul")?,
                p_evfm: make_pipe(&lib_fuse, "kernel_evon_ffn_merge_gated")?,
                p_selvec: make_pipe(&lib_qsa, "kernel_evon_qsa_selvec")?,
                mega,
                persistent,
                moe,
                qsa_ple,
                batch,
            })
        }

        /// Returns a borrowed handle to the underlying Metal device.
        #[must_use]
        pub fn device(&self) -> &DeviceRef {
            &self.device
        }

        /// Returns the active Apple Silicon GPU wave geometry profile.
        #[must_use]
        pub fn chip_profile(&self) -> ChipProfile {
            self.chip_profile
        }

        /// Returns a borrowed handle to the Metal command queue.
        #[must_use]
        pub fn queue(&self) -> &CommandQueue {
            &self.queue
        }

        /// Returns the precompiled Stage 2A mega-kernel pipelines.
        #[must_use]
        pub fn mega(&self) -> &MegaPipelines {
            &self.mega
        }

        /// Returns the precompiled Stage 2B-1 persistent decode pipelines.
        #[must_use]
        pub fn persistent(&self) -> &PersistentPipelines {
            &self.persistent
        }

        /// Returns the precompiled Stage 2B-2 sparse MoE IQ and persistent MoE trunk pipelines.
        #[must_use]
        pub fn moe(&self) -> &MoePipelines {
            &self.moe
        }

        /// Returns the precompiled Stage 2C-1 QSA, Engram PLE, `IQ4_NL`, and `output_hc` pipelines.
        #[must_use]
        pub fn qsa_ple(&self) -> &QsaPlePipelines {
            &self.qsa_ple
        }

        /// Returns the precompiled Stage 2C-3B multi-token batched pipelines.
        #[must_use]
        pub fn batch(&self) -> &BatchPipelines {
            &self.batch
        }

        /// Runs the cross-core `evon_grid_barrier` coherence & latency stress test.
        ///
        /// Returns `(err_count, gpu_seconds_per_barrier)`.
        pub fn stress_grid_barrier(
            &self,
            n_tgs: u32,
            tpg: u32,
            n_rounds: u32,
        ) -> Result<(u32, f64), MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let scratch_bytes = u64::from(n_tgs) * u64::from(tpg) * 4;
            let b_scratch = self.device.new_buffer(scratch_bytes, opts);
            let zeros_bar = [0u32; 64];
            let b_bar = self.device.new_buffer_with_data(
                zeros_bar.as_ptr().cast(),
                mem::size_of_val(&zeros_bar) as u64,
                opts,
            );
            let zero_err = [0u32; 4];
            let b_err = self
                .device
                .new_buffer_with_data(zero_err.as_ptr().cast(), 16, opts);
            let args = BarrierStressArgs {
                n_tgs,
                n_rounds,
                tpg,
                _pad: 0,
            };
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.persistent.grid_barrier_stress);
            enc.set_bytes(
                0,
                mem::size_of::<BarrierStressArgs>() as u64,
                (&args as *const BarrierStressArgs).cast(),
            );
            enc.set_buffer(1, Some(&b_scratch), 0);
            enc.set_buffer(2, Some(&b_bar), 0);
            enc.set_buffer(3, Some(&b_err), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_tgs), 1, 1),
                MTLSize::new(u64::from(tpg), 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let gpu_s = super::mega::command_buffer_gpu_seconds(cb);
            // SAFETY: Command buffer completed and `b_err` holds 4 `u32` values (`[err, timeout, spins, 0]`).
            let err_ptr = b_err.contents().cast::<u32>();
            let (err_count, timeouts) = unsafe { (*err_ptr, *err_ptr.add(1)) };
            if timeouts > 0 {
                return Err(MetalError::Compile(format!(
                    "grid barrier timed out {timeouts} times (n_tgs={n_tgs}, tpg={tpg}, err={err_count})"
                )));
            }
            let us_per_bar = (gpu_s * 1e6) / (2.0 * f64::from(n_rounds.max(1)));
            Ok((err_count, us_per_bar))
        }

        /// Wraps a page-aligned read-only slice (e.g. `GgufFile::as_bytes()`) with zero copies.
        pub fn map_zero_copy<'a>(
            &self,
            bytes: &'a [u8],
        ) -> Result<ZeroCopyMmapView<'a>, MetalError> {
            ZeroCopyMmapView::from_slice(&self.device, bytes)
        }

        /// Returns the active Metal GPU device name.
        #[must_use]
        pub fn device_name(&self) -> String {
            self.device.name().to_string()
        }

        /// Returns `(allocated_bytes, recommended_max_working_set_bytes, max_buffer_length_bytes, has_unified_memory)`.
        #[must_use]
        pub fn metal_memory_info(&self) -> (u64, u64, u64, bool) {
            (
                self.device.current_allocated_size(),
                self.device.recommended_max_working_set_size(),
                self.device.max_buffer_length(),
                self.device.has_unified_memory(),
            )
        }

        /// Runs `HyperHadamard-256` forward or inverse rotation on the GPU.
        pub fn hadamard_256(&self, input: &[f32], inv: bool) -> Result<Vec<f32>, MetalError> {
            if input.is_empty() || !input.len().is_multiple_of(HADAMARD_DIM) {
                return Err(CoreError::InvalidShape(format!(
                    "length must be nonzero multiple of {HADAMARD_DIM}"
                ))
                .into());
            }
            let n_rows = (input.len() / HADAMARD_DIM) as u32;
            let bytes = (mem::size_of_val(input)) as u64;
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_in = self
                .device
                .new_buffer_with_data(input.as_ptr().cast(), bytes, opts);
            let buf_out = self.device.new_buffer(bytes, opts);
            let args = HadamardArgs { n_rows };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(if inv {
                &self.p_had_inv
            } else {
                &self.p_had_fwd
            });
            enc.set_bytes(
                0,
                mem::size_of::<HadamardArgs>() as u64,
                (&args as *const HadamardArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_in), 0);
            enc.set_buffer(2, Some(&buf_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_rows), 1, 1),
                MTLSize::new(64, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; input.len()];
            // SAFETY: Command buffer completed and `buf_out` holds `input.len()` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    input.len(),
                );
            }
            Ok(out)
        }

        /// Runs fused inverse `HyperHadamard-256` + `sigmoid(gate)` (`HADG`) on the GPU.
        pub fn hadamard_256_inv_gated(
            &self,
            input: &[f32],
            gate: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            if input.len() != gate.len()
                || input.is_empty()
                || !input.len().is_multiple_of(HADAMARD_DIM)
            {
                return Err(CoreError::InvalidShape(
                    "input and gate must match and be multiples of 256".into(),
                )
                .into());
            }
            let n_rows = (input.len() / HADAMARD_DIM) as u32;
            let bytes = mem::size_of_val(input) as u64;
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_in = self
                .device
                .new_buffer_with_data(input.as_ptr().cast(), bytes, opts);
            let buf_g = self
                .device
                .new_buffer_with_data(gate.as_ptr().cast(), bytes, opts);
            let buf_out = self.device.new_buffer(bytes, opts);
            let args = HadamardArgs { n_rows };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_had_inv_gated);
            enc.set_bytes(
                0,
                mem::size_of::<HadamardArgs>() as u64,
                (&args as *const HadamardArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_in), 0);
            enc.set_buffer(2, Some(&buf_g), 0);
            enc.set_buffer(3, Some(&buf_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(u64::from(n_rows), 1, 1),
                MTLSize::new(64, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; input.len()];
            // SAFETY: Command buffer completed and `buf_out` holds `input.len()` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    input.len(),
                );
            }
            Ok(out)
        }

        /// Runs fused `EVHC` (`scale(1/hc) + silu(lo) + 2*sigmoid(inject/hc)`) on the GPU.
        pub fn evon_hc_lo_inject(
            &self,
            input: &[f32],
            n_lo: usize,
            hc: usize,
            nt: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let expected = (n_lo + hc) * nt;
            if input.len() != expected || hc == 0 || nt == 0 {
                return Err(CoreError::InvalidShape("EVHC shape mismatch".into()).into());
            }
            let bytes = mem::size_of_val(input) as u64;
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_in = self
                .device
                .new_buffer_with_data(input.as_ptr().cast(), bytes, opts);
            let buf_out = self.device.new_buffer(bytes, opts);
            let args = HcArgs {
                n_lo: n_lo as i32,
                hc: hc as i32,
                nt: nt as i32,
                inv_hc: 1.0 / (hc as f32),
            };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_evhc);
            enc.set_bytes(
                0,
                mem::size_of::<HcArgs>() as u64,
                (&args as *const HcArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_in), 0);
            enc.set_buffer(2, Some(&buf_out), 0);
            enc.dispatch_thread_groups(MTLSize::new(nt as u64, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; expected];
            // SAFETY: Command buffer completed and `buf_out` holds `expected` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    expected,
                );
            }
            Ok(out)
        }

        /// Runs fused `EVBA` (DeltaNet `beta/gate`) on the GPU.
        pub fn evon_deltanet_ba(
            &self,
            ba: &[f32],
            dt: &[f32],
            a: &[f32],
            nt: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let h = dt.len();
            let expected = 2 * h * nt;
            if a.len() != h || ba.len() != expected || h == 0 || nt == 0 {
                return Err(CoreError::InvalidShape("EVBA shape mismatch".into()).into());
            }
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_ba = self.device.new_buffer_with_data(
                ba.as_ptr().cast(),
                mem::size_of_val(ba) as u64,
                opts,
            );
            let buf_dt = self.device.new_buffer_with_data(
                dt.as_ptr().cast(),
                mem::size_of_val(dt) as u64,
                opts,
            );
            let buf_a = self.device.new_buffer_with_data(
                a.as_ptr().cast(),
                mem::size_of_val(a) as u64,
                opts,
            );
            let buf_out = self.device.new_buffer(mem::size_of_val(ba) as u64, opts);
            let args = BaArgs {
                h: h as i32,
                nt: nt as i32,
            };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_evba);
            enc.set_bytes(
                0,
                mem::size_of::<BaArgs>() as u64,
                (&args as *const BaArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_ba), 0);
            enc.set_buffer(2, Some(&buf_dt), 0);
            enc.set_buffer(3, Some(&buf_a), 0);
            enc.set_buffer(4, Some(&buf_out), 0);
            enc.dispatch_thread_groups(MTLSize::new(nt as u64, 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; expected];
            // SAFETY: Command buffer completed and `buf_out` holds `expected` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    expected,
                );
            }
            Ok(out)
        }

        /// Runs fused `EVDN` (DeltaNet `RMSNorm + sigmoid(z) *`) on the GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn evon_rms_norm_sigmoid_mul(
            &self,
            x: &[f32],
            w: &[f32],
            z: &[f32],
            d: usize,
            h: usize,
            nt: usize,
            z_tok_stride: usize,
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            let rows = h * nt;
            let expected = rows * d;
            if d == 0
                || h == 0
                || nt == 0
                || x.len() != expected
                || w.len() != d
                || z_tok_stride < h * d
                || z.len() < (nt - 1) * z_tok_stride + h * d
            {
                return Err(CoreError::InvalidShape("EVDN shape mismatch".into()).into());
            }
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_x = self.device.new_buffer_with_data(
                x.as_ptr().cast(),
                mem::size_of_val(x) as u64,
                opts,
            );
            let buf_w = self.device.new_buffer_with_data(
                w.as_ptr().cast(),
                mem::size_of_val(w) as u64,
                opts,
            );
            let buf_z = self.device.new_buffer_with_data(
                z.as_ptr().cast(),
                mem::size_of_val(z) as u64,
                opts,
            );
            let buf_out = self.device.new_buffer(mem::size_of_val(x) as u64, opts);
            let args = DnArgs {
                d: d as i32,
                h: h as i32,
                nt: nt as i32,
                eps,
                z_tok_stride: z_tok_stride as u64,
            };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_evdn);
            enc.set_bytes(
                0,
                mem::size_of::<DnArgs>() as u64,
                (&args as *const DnArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_x), 0);
            enc.set_buffer(2, Some(&buf_w), 0);
            enc.set_buffer(3, Some(&buf_z), 0);
            enc.set_buffer(4, Some(&buf_out), 0);
            enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; expected];
            // SAFETY: Command buffer completed and `buf_out` holds `expected` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    expected,
                );
            }
            Ok(out)
        }

        /// Runs fused `EVFM` (`moe + shexp * sigmoid(shared_gate)`) on the GPU.
        pub fn evon_ffn_merge_gated(
            &self,
            moe: &[f32],
            shexp: &[f32],
            sg: &[f32],
            d: usize,
            nt: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let expected = d * nt;
            if d == 0
                || nt == 0
                || moe.len() != expected
                || shexp.len() != expected
                || sg.len() != nt
            {
                return Err(CoreError::InvalidShape("EVFM shape mismatch".into()).into());
            }
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_moe = self.device.new_buffer_with_data(
                moe.as_ptr().cast(),
                mem::size_of_val(moe) as u64,
                opts,
            );
            let buf_shexp = self.device.new_buffer_with_data(
                shexp.as_ptr().cast(),
                mem::size_of_val(shexp) as u64,
                opts,
            );
            let buf_sg = self.device.new_buffer_with_data(
                sg.as_ptr().cast(),
                mem::size_of_val(sg) as u64,
                opts,
            );
            let buf_out = self.device.new_buffer(mem::size_of_val(moe) as u64, opts);
            let args = FmArgs {
                d: d as i32,
                nt: nt as i32,
            };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_evfm);
            enc.set_bytes(
                0,
                mem::size_of::<FmArgs>() as u64,
                (&args as *const FmArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_moe), 0);
            enc.set_buffer(2, Some(&buf_shexp), 0);
            enc.set_buffer(3, Some(&buf_sg), 0);
            enc.set_buffer(4, Some(&buf_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(nt as u64, d.div_ceil(256) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0.0f32; expected];
            // SAFETY: Command buffer completed and `buf_out` holds `expected` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<f32>(),
                    out.as_mut_ptr(),
                    expected,
                );
            }
            Ok(out)
        }

        /// Runs the QSA `SelectionVector` late-materialization kernel on the GPU.
        pub fn qsa_selvec(
            &self,
            top_k: &[i32],
            pool_scores: &[f32],
            pool_idxs: &[i32],
            kpool: usize,
            tail_idxs: &[i32],
            n_kv: i32,
        ) -> Result<Vec<i32>, MetalError> {
            let n_sel = top_k.len() * kpool + tail_idxs.len();
            let n_sel_padded = n_sel.div_ceil(32) * 32;
            let opts = MTLResourceOptions::StorageModeShared;
            let buf_tk = self.device.new_buffer_with_data(
                top_k.as_ptr().cast(),
                mem::size_of_val(top_k).max(4) as u64,
                opts,
            );
            let buf_sc = self.device.new_buffer_with_data(
                pool_scores.as_ptr().cast(),
                mem::size_of_val(pool_scores).max(4) as u64,
                opts,
            );
            let buf_pi = self.device.new_buffer_with_data(
                pool_idxs.as_ptr().cast(),
                mem::size_of_val(pool_idxs).max(4) as u64,
                opts,
            );
            let buf_ti = self.device.new_buffer_with_data(
                tail_idxs.as_ptr().cast(),
                mem::size_of_val(tail_idxs).max(4) as u64,
                opts,
            );
            let buf_out = self
                .device
                .new_buffer((n_sel_padded * mem::size_of::<i32>()) as u64, opts);
            let args = SelvecArgs {
                n_top_pool: top_k.len() as i32,
                kpool: kpool as i32,
                n_tail: tail_idxs.len() as i32,
                n_sel_padded: n_sel_padded as i32,
                n_kv,
                n_pool: pool_scores.len() as i32,
            };

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&self.p_selvec);
            enc.set_bytes(
                0,
                mem::size_of::<SelvecArgs>() as u64,
                (&args as *const SelvecArgs).cast(),
            );
            enc.set_buffer(1, Some(&buf_tk), 0);
            enc.set_buffer(2, Some(&buf_sc), 0);
            enc.set_buffer(3, Some(&buf_pi), 0);
            enc.set_buffer(4, Some(&buf_ti), 0);
            enc.set_buffer(5, Some(&buf_out), 0);
            enc.dispatch_thread_groups(
                MTLSize::new((n_sel_padded / 32) as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            let mut out = vec![0i32; n_sel_padded];
            // SAFETY: Command buffer completed and `buf_out` holds `n_sel_padded` i32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf_out.contents().cast::<i32>(),
                    out.as_mut_ptr(),
                    n_sel_padded,
                );
            }
            Ok(out)
        }

        fn copy_f32_buf(buf: &metal::BufferRef, len: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; len];
            // SAFETY: Callers wait for command buffer completion before reading `buf`.
            unsafe {
                std::ptr::copy_nonoverlapping(buf.contents().cast::<f32>(), out.as_mut_ptr(), len);
            }
            out
        }

        /// Runs native `Q8_0` matrix-vector multiply on the GPU.
        pub fn mv_q8_0_f32(
            &self,
            weights: &[u8],
            x: &[f32],
            k: usize,
            n: usize,
            nr2: bool,
        ) -> Result<Vec<f32>, MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let bw = self.device.new_buffer_with_data(
                weights.as_ptr().cast(),
                weights.len() as u64,
                opts,
            );
            let bx = self.device.new_buffer_with_data(
                x.as_ptr().cast(),
                mem::size_of_val(x) as u64,
                opts,
            );
            let by = self
                .device
                .new_buffer((n * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega
                .encode_mv_q8_0(enc, (&bw, 0), (&bx, 0), (&by, 0), k as u32, n as u32, nr2);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok(Self::copy_f32_buf(&by, n))
        }

        /// Runs native `Q4_K` matrix-vector multiply on the GPU.
        pub fn mv_q4_k_f32(
            &self,
            weights: &[u8],
            x: &[f32],
            k: usize,
            n: usize,
            nr2: bool,
        ) -> Result<Vec<f32>, MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let bw = self.device.new_buffer_with_data(
                weights.as_ptr().cast(),
                weights.len() as u64,
                opts,
            );
            let bx = self.device.new_buffer_with_data(
                x.as_ptr().cast(),
                mem::size_of_val(x) as u64,
                opts,
            );
            let by = self
                .device
                .new_buffer((n * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega
                .encode_mv_q4_k(enc, (&bw, 0), (&bx, 0), (&by, 0), k as u32, n as u32, nr2);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok(Self::copy_f32_buf(&by, n))
        }

        /// Runs native `Q5_K` matrix-vector multiply on the GPU.
        pub fn mv_q5_k_f32(
            &self,
            weights: &[u8],
            x: &[f32],
            k: usize,
            n: usize,
            nr2: bool,
        ) -> Result<Vec<f32>, MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let bw = self.device.new_buffer_with_data(
                weights.as_ptr().cast(),
                weights.len() as u64,
                opts,
            );
            let bx = self.device.new_buffer_with_data(
                x.as_ptr().cast(),
                mem::size_of_val(x) as u64,
                opts,
            );
            let by = self
                .device
                .new_buffer((n * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega
                .encode_mv_q5_k(enc, (&bw, 0), (&bx, 0), (&by, 0), k as u32, n as u32, nr2);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok(Self::copy_f32_buf(&by, n))
        }

        /// Runs grouped HC RMSNorm on the GPU.
        pub fn mega_hc_norm(
            &self,
            res_hc: &[f32],
            w_norm: &[f32],
            n_embd: usize,
            hc: usize,
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            let total = n_embd * hc;
            let opts = MTLResourceOptions::StorageModeShared;
            let br = self.device.new_buffer_with_data(
                res_hc.as_ptr().cast(),
                mem::size_of_val(res_hc) as u64,
                opts,
            );
            let bw = self.device.new_buffer_with_data(
                w_norm.as_ptr().cast(),
                mem::size_of_val(w_norm) as u64,
                opts,
            );
            let bo = self
                .device
                .new_buffer((total * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega.encode_mega_hc_norm(
                enc,
                (&br, 0),
                (&bw, 0),
                (&bo, 0),
                n_embd as u32,
                hc as u32,
                eps,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok(Self::copy_f32_buf(&bo, total))
        }

        /// Runs fused `HC_POST + RMSNorm(next)` on the GPU, updating `res_hc` in place.
        #[allow(clippy::too_many_arguments)]
        pub fn mega_hc_post_norm(
            &self,
            res_hc: &mut [f32],
            block_out: &[f32],
            inject: &[f32],
            w_norm_next: &[f32],
            n_embd: usize,
            hc: usize,
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            let total = n_embd * hc;
            let opts = MTLResourceOptions::StorageModeShared;
            let br = self.device.new_buffer_with_data(
                res_hc.as_ptr().cast(),
                mem::size_of_val(res_hc) as u64,
                opts,
            );
            let bb = self.device.new_buffer_with_data(
                block_out.as_ptr().cast(),
                mem::size_of_val(block_out) as u64,
                opts,
            );
            let bi = self.device.new_buffer_with_data(
                inject.as_ptr().cast(),
                mem::size_of_val(inject) as u64,
                opts,
            );
            let bw = self.device.new_buffer_with_data(
                w_norm_next.as_ptr().cast(),
                mem::size_of_val(w_norm_next) as u64,
                opts,
            );
            let bo = self
                .device
                .new_buffer((total * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega.encode_mega_hc_post_norm(
                enc,
                (&br, 0),
                (&bb, 0),
                (&bi, 0),
                (&bw, 0),
                (&bo, 0),
                n_embd as u32,
                hc as u32,
                eps,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            // SAFETY: Command buffer completed and `br` holds `total` f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    br.contents().cast::<f32>(),
                    res_hc.as_mut_ptr(),
                    total,
                );
            }
            Ok(Self::copy_f32_buf(&bo, total))
        }

        /// Runs fused `mega_hc_down_q8_0` (`Q8_0 matvec + EVHC`) on the GPU.
        pub fn mega_hc_down_q8_0(
            &self,
            w_down_inject: &[u8],
            xn: &[f32],
            hc_dim: usize,
            n_lo: usize,
            hc: usize,
        ) -> Result<(Vec<f32>, Vec<f32>), MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let bw = self.device.new_buffer_with_data(
                w_down_inject.as_ptr().cast(),
                w_down_inject.len() as u64,
                opts,
            );
            let bx = self.device.new_buffer_with_data(
                xn.as_ptr().cast(),
                mem::size_of_val(xn) as u64,
                opts,
            );
            let blo = self
                .device
                .new_buffer((n_lo * mem::size_of::<f32>()) as u64, opts);
            let binj = self
                .device
                .new_buffer((hc * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega.encode_mega_hc_down_q8_0(
                enc,
                (&bw, 0),
                (&bx, 0),
                (&blo, 0),
                (&binj, 0),
                hc_dim as u32,
                n_lo as u32,
                hc as u32,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok((
                Self::copy_f32_buf(&blo, n_lo),
                Self::copy_f32_buf(&binj, hc),
            ))
        }

        /// Runs fused `mega_hc_up_mix_q4_k` (`Q4_K matvec + sigmoid * xn + mean(hc)`) on the GPU.
        pub fn mega_hc_up_mix_q4_k(
            &self,
            w_up: &[u8],
            lo: &[f32],
            xn: &[f32],
            n_lo: usize,
            n_embd: usize,
            hc: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let opts = MTLResourceOptions::StorageModeShared;
            let bw =
                self.device
                    .new_buffer_with_data(w_up.as_ptr().cast(), w_up.len() as u64, opts);
            let bl = self.device.new_buffer_with_data(
                lo.as_ptr().cast(),
                mem::size_of_val(lo) as u64,
                opts,
            );
            let bx = self.device.new_buffer_with_data(
                xn.as_ptr().cast(),
                mem::size_of_val(xn) as u64,
                opts,
            );
            let bm = self
                .device
                .new_buffer((n_embd * mem::size_of::<f32>()) as u64, opts);
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega.encode_mega_hc_up_mix_q4_k(
                enc,
                (&bw, 0),
                (&bl, 0),
                (&bx, 0),
                (&bm, 0),
                n_lo as u32,
                n_embd as u32,
                hc as u32,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            Ok(Self::copy_f32_buf(&bm, n_embd))
        }

        /// Runs fused single-token DeltaNet step on the GPU, updating `conv_state` and `state`.
        #[allow(clippy::too_many_arguments)]
        pub fn mega_gdn_step(
            &self,
            qkvz: &[f32],
            ba: &[f32],
            conv_state: &mut [f32],
            conv_w: &[f32],
            ssm_dt: &[f32],
            ssm_a: &[f32],
            ssm_norm: &[f32],
            state: &mut [f32],
            n_k_heads: usize,
            n_v_heads: usize,
            head_dim: usize,
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            let value_dim = n_v_heads * head_dim;
            let opts = MTLResourceOptions::StorageModeShared;
            let b_qkvz = self.device.new_buffer_with_data(
                qkvz.as_ptr().cast(),
                mem::size_of_val(qkvz) as u64,
                opts,
            );
            let b_ba = self.device.new_buffer_with_data(
                ba.as_ptr().cast(),
                mem::size_of_val(ba) as u64,
                opts,
            );
            let b_cin = self.device.new_buffer_with_data(
                conv_state.as_ptr().cast(),
                mem::size_of_val(conv_state) as u64,
                opts,
            );
            let b_cout = self
                .device
                .new_buffer(mem::size_of_val(conv_state) as u64, opts);
            let b_cw = self.device.new_buffer_with_data(
                conv_w.as_ptr().cast(),
                mem::size_of_val(conv_w) as u64,
                opts,
            );
            let b_dt = self.device.new_buffer_with_data(
                ssm_dt.as_ptr().cast(),
                mem::size_of_val(ssm_dt) as u64,
                opts,
            );
            let b_a = self.device.new_buffer_with_data(
                ssm_a.as_ptr().cast(),
                mem::size_of_val(ssm_a) as u64,
                opts,
            );
            let b_sn = self.device.new_buffer_with_data(
                ssm_norm.as_ptr().cast(),
                mem::size_of_val(ssm_norm) as u64,
                opts,
            );
            let b_st = self.device.new_buffer_with_data(
                state.as_ptr().cast(),
                mem::size_of_val(state) as u64,
                opts,
            );
            let b_out = self
                .device
                .new_buffer((value_dim * mem::size_of::<f32>()) as u64, opts);

            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.mega.encode_mega_gdn_step(
                enc,
                (&b_qkvz, 0),
                (&b_ba, 0),
                (&b_cin, 0),
                (&b_cout, 0),
                (&b_cw, 0),
                (&b_dt, 0),
                (&b_a, 0),
                (&b_sn, 0),
                (&b_st, 0),
                (&b_out, 0),
                n_k_heads as u32,
                n_v_heads as u32,
                head_dim as u32,
                eps,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();

            // SAFETY: Command buffer completed and buffers hold the exact element counts.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    b_cout.contents().cast::<f32>(),
                    conv_state.as_mut_ptr(),
                    conv_state.len(),
                );
                std::ptr::copy_nonoverlapping(
                    b_st.contents().cast::<f32>(),
                    state.as_mut_ptr(),
                    state.len(),
                );
            }
            Ok(Self::copy_f32_buf(&b_out, value_dim))
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod stub_impl {
    use super::MetalError;

    /// Cross-platform stub returned on non-macOS hosts.
    pub struct EvonMetalContext;

    impl EvonMetalContext {
        /// Always returns [`MetalError::UnsupportedPlatform`] outside macOS.
        pub fn new() -> Result<Self, MetalError> {
            Err(MetalError::UnsupportedPlatform)
        }

        /// Returns the stub device name.
        #[must_use]
        pub fn device_name(&self) -> String {
            "unsupported".into()
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::EvonMetalContext;
#[cfg(not(target_os = "macos"))]
pub use stub_impl::EvonMetalContext;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_shaders_are_non_empty() {
        assert!(SHADER_HYPER_HADAMARD.contains("kernel_evon_hadamard_256_fwd"));
        assert!(SHADER_DECODE_FUSE.contains("kernel_evon_hc_lo_inject"));
        assert!(SHADER_DECODE_FUSE.contains("kernel_evon_deltanet_ba"));
        assert!(SHADER_DECODE_FUSE.contains("kernel_evon_rms_norm_sigmoid_mul"));
        assert!(SHADER_DECODE_FUSE.contains("kernel_evon_ffn_merge_gated"));
        assert!(SHADER_QSA_SELVEC.contains("kernel_evon_qsa_selvec"));
        assert!(SHADER_MEGA_DECODE.contains("kernel_evon_mega_gdn_step"));
        assert!(SHADER_MEGA_DECODE.contains("kernel_evon_mega_hc_down_q8_0"));
        assert!(SHADER_MEGA_DECODE.contains("kernel_evon_mega_hc_up_mix_q4_k"));
        assert!(SHADER_PERSISTENT_DECODE.contains("kernel_evon_grid_barrier_stress"));
        assert!(SHADER_PERSISTENT_DECODE.contains("kernel_evon_persistent_decode_pass"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_kernels_match_cpu_reference() {
        use evon_core::{
            evon_deltanet_ba_ref, evon_ffn_merge_gated_ref, evon_hc_lo_inject_ref,
            evon_rms_norm_sigmoid_mul_ref, qsa_selvec_ref, HyperHadamard256, HADAMARD_DIM,
        };

        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => {
                eprintln!("No Metal GPU available on this runner; skipping live GPU parity test.");
                return;
            }
            Err(e) => panic!("unexpected Metal init error: {e}"),
        };

        // 1) HyperHadamard-256 fwd / inv / inv_gated
        let n = HADAMARD_DIM * 4;
        let inp: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin() * 2.5).collect();
        let gate: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) - 3.0).collect();

        let mut cpu_fwd = vec![0.0f32; n];
        let mut cpu_inv = vec![0.0f32; n];
        let mut cpu_hadg = vec![0.0f32; n];
        HyperHadamard256::forward_rows(&inp, &mut cpu_fwd).unwrap();
        HyperHadamard256::inverse_rows(&cpu_fwd, &mut cpu_inv).unwrap();
        HyperHadamard256::inverse_gated_rows(&cpu_fwd, &gate, &mut cpu_hadg).unwrap();

        let gpu_fwd = ctx.hadamard_256(&inp, false).unwrap();
        let gpu_inv = ctx.hadamard_256(&gpu_fwd, true).unwrap();
        let gpu_hadg = ctx.hadamard_256_inv_gated(&gpu_fwd, &gate).unwrap();

        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(max_err(&cpu_fwd, &gpu_fwd) < 1e-5);
        assert!(max_err(&cpu_inv, &gpu_inv) < 1e-5);
        assert!(max_err(&cpu_hadg, &gpu_hadg) < 1e-5);

        // 2) EVHC
        let hc_in: Vec<f32> = (0..(128 + 4) * 3)
            .map(|i| (i as f32 * 0.19).cos() * 3.0)
            .collect();
        let mut cpu_hc = vec![0.0f32; hc_in.len()];
        evon_hc_lo_inject_ref(&hc_in, 128, 4, 3, &mut cpu_hc).unwrap();
        let gpu_hc = ctx.evon_hc_lo_inject(&hc_in, 128, 4, 3).unwrap();
        assert!(max_err(&cpu_hc, &gpu_hc) < 1e-5);

        // 3) EVBA
        let h = 48usize;
        let nt = 2usize;
        let ba: Vec<f32> = (0..2 * h * nt)
            .map(|i| (i as f32 * 0.17).sin() * 4.0)
            .collect();
        let dt: Vec<f32> = (0..h).map(|i| (i as f32 * 0.05) - 1.0).collect();
        let a: Vec<f32> = (0..h).map(|i| -((i as f32 + 1.0) * 0.1)).collect();
        let mut cpu_ba = vec![0.0f32; ba.len()];
        evon_deltanet_ba_ref(&ba, &dt, &a, nt, &mut cpu_ba).unwrap();
        let gpu_ba = ctx.evon_deltanet_ba(&ba, &dt, &a, nt).unwrap();
        assert!(max_err(&cpu_ba, &gpu_ba) < 1e-5);

        // 4) QSA SelectionVector
        let top_k = [0, 2, 1];
        let scores = [2.1f32, f32::NEG_INFINITY, 0.5];
        let pool_idxs = [10, 11, 20, 21, 30, 31];
        let tail = [100, 101, 9999];
        let cpu_sv = qsa_selvec_ref(&top_k, &scores, &pool_idxs, 2, &tail, 1024);
        let gpu_sv = ctx
            .qsa_selvec(&top_k, &scores, &pool_idxs, 2, &tail, 1024)
            .unwrap();
        assert_eq!(cpu_sv, gpu_sv);

        // 5) EVDN (DeltaNet RMSNorm + sigmoid(z) *)
        let d = 128usize;
        let dn_h = 8usize;
        let dn_nt = 2usize;
        let z_stride = dn_h * d + 64;
        let dn_x: Vec<f32> = (0..d * dn_h * dn_nt)
            .map(|i| (i as f32 * 0.07).sin() * 2.0)
            .collect();
        let dn_w: Vec<f32> = (0..d).map(|i| 0.5 + (i as f32 * 0.01)).collect();
        let dn_z: Vec<f32> = (0..dn_nt * z_stride)
            .map(|i| (i as f32 * 0.05).cos() * 3.0)
            .collect();
        let cpu_dn =
            evon_rms_norm_sigmoid_mul_ref(&dn_x, &dn_w, &dn_z, d, dn_h, dn_nt, z_stride, 1e-6)
                .unwrap();
        let gpu_dn = ctx
            .evon_rms_norm_sigmoid_mul(&dn_x, &dn_w, &dn_z, d, dn_h, dn_nt, z_stride, 1e-6)
            .unwrap();
        assert!(max_err(&cpu_dn, &gpu_dn) < 1e-5);

        // 6) EVFM (FFN moe + shexp * sigmoid(sg))
        let fm_d = 512usize;
        let fm_nt = 2usize;
        let moe: Vec<f32> = (0..fm_d * fm_nt)
            .map(|i| (i as f32 * 0.11).sin() * 1.5)
            .collect();
        let shexp: Vec<f32> = (0..fm_d * fm_nt)
            .map(|i| (i as f32 * 0.13).cos() * 2.0)
            .collect();
        let sg = [-0.7f32, 1.4f32];
        let cpu_fm = evon_ffn_merge_gated_ref(&moe, &shexp, &sg, fm_d, fm_nt).unwrap();
        let gpu_fm = ctx
            .evon_ffn_merge_gated(&moe, &shexp, &sg, fm_d, fm_nt)
            .unwrap();
        assert!(max_err(&cpu_fm, &gpu_fm) < 1e-5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mega_kernels_match_cpu_reference() {
        use evon_core::{
            matvec_q4_k_ref, matvec_q5_k_ref, matvec_q8_0_ref, mega_gdn_step_ref,
            mega_hc_down_q8_0_ref, mega_hc_norm_ref, mega_hc_post_norm_ref,
            mega_hc_up_mix_q4_k_ref,
        };

        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("unexpected Metal init error: {e}"),
        };
        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let max_rel_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs() / (1.0 + x.abs()))
                .fold(0.0f32, f32::max)
        };

        // Build deterministic non-trivial quantized weights with non-zero scales/mins/high bits.
        let make_q8 = |k: usize, n: usize| -> Vec<u8> {
            let nb = k / 32;
            let mut w = vec![0u8; nb * 34 * n];
            let scales = [0x2C00u16, 0x3000, 0x2E00, 0xB000]; // 0.0625, 0.125, 0.09375, -0.125
            for r in 0..n {
                for ib in 0..nb {
                    let off = (r * nb + ib) * 34;
                    let d = scales[(r + ib) % scales.len()];
                    w[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 0..32 {
                        let q = (((r * 13 + ib * 7 + j * 5) % 41) as i32 - 20) as i8;
                        w[off + 2 + j] = q as u8;
                    }
                }
            }
            w
        };
        let make_qk = |k: usize, n: usize, block_bytes: usize, is_q5: bool| -> Vec<u8> {
            let nb = k / 256;
            let mut w = vec![0u8; nb * block_bytes * n];
            let ds = [0x2800u16, 0x2C00, 0x3000, 0x2900];
            let dmins = [0x2400u16, 0x2800, 0x2000, 0x2600];
            for r in 0..n {
                for ib in 0..nb {
                    let off = (r * nb + ib) * block_bytes;
                    w[off..off + 2].copy_from_slice(&ds[(r + ib) % ds.len()].to_le_bytes());
                    w[off + 2..off + 4]
                        .copy_from_slice(&dmins[(r * 3 + ib) % dmins.len()].to_le_bytes());
                    for s in 0..12 {
                        w[off + 4 + s] = (((r * 7 + ib * 11 + s * 19) % 251) as u8) | 0x01;
                    }
                    if is_q5 {
                        for j in 0..32 {
                            w[off + 16 + j] = ((r * 17 + ib * 29 + j * 37) & 0xFF) as u8;
                        }
                        for j in 0..128 {
                            w[off + 48 + j] = ((r * 31 + ib * 13 + j * 23) & 0xFF) as u8;
                        }
                    } else {
                        for j in 0..128 {
                            w[off + 16 + j] = ((r * 31 + ib * 13 + j * 23) & 0xFF) as u8;
                        }
                    }
                }
            }
            w
        };

        // 1) Q8_0 matvec (NR0=4 and NR0=2) & mega_hc_down_q8_0
        let k8 = 512usize;
        let n_lo = 32usize;
        let hc = 4usize;
        let n8 = n_lo + hc;
        let w8 = make_q8(k8, n8);
        let x8: Vec<f32> = (0..k8).map(|i| (i as f32 * 0.031).sin() * 0.5).collect();
        let cpu_q8 = matvec_q8_0_ref(&w8, &x8, k8, n8).unwrap();
        assert!(max_err(&cpu_q8, &ctx.mv_q8_0_f32(&w8, &x8, k8, n8, false).unwrap()) < 1e-4);
        assert!(max_err(&cpu_q8, &ctx.mv_q8_0_f32(&w8, &x8, k8, n8, true).unwrap()) < 1e-4);
        let (cpu_lo, cpu_inj) = mega_hc_down_q8_0_ref(&w8, &x8, k8, n_lo, hc).unwrap();
        let (gpu_lo, gpu_inj) = ctx.mega_hc_down_q8_0(&w8, &x8, k8, n_lo, hc).unwrap();
        assert!(max_err(&cpu_lo, &gpu_lo) < 1e-4);
        assert!(max_err(&cpu_inj, &gpu_inj) < 1e-4);

        // 2) Q4_K matvec (NR0=4 and NR0=2) & mega_hc_up_mix_q4_k (hc=4, n_lo=256 fast path)
        let k4 = 512usize;
        let n4 = 37usize;
        let w4 = make_qk(k4, n4, 144, false);
        let x4: Vec<f32> = (0..k4).map(|i| (i as f32 * 0.043).cos() * 0.4).collect();
        let cpu_q4 = matvec_q4_k_ref(&w4, &x4, k4, n4).unwrap();
        let gpu_q4_4 = ctx.mv_q4_k_f32(&w4, &x4, k4, n4, false).unwrap();
        let gpu_q4_2 = ctx.mv_q4_k_f32(&w4, &x4, k4, n4, true).unwrap();
        assert!(max_rel_err(&cpu_q4, &gpu_q4_4) < 1e-5);
        assert!(max_rel_err(&cpu_q4, &gpu_q4_2) < 1e-5);

        let n_embd = 64usize;
        let w_up = make_qk(256, n_embd * hc, 144, false);
        let lo_in: Vec<f32> = (0..256).map(|i| (i as f32 * 0.07).sin() * 0.3).collect();
        let xn_in: Vec<f32> = (0..n_embd * hc).map(|i| (i as f32 * 0.11).cos()).collect();
        let cpu_mix = mega_hc_up_mix_q4_k_ref(&w_up, &lo_in, &xn_in, 256, n_embd, hc).unwrap();
        let gpu_mix = ctx
            .mega_hc_up_mix_q4_k(&w_up, &lo_in, &xn_in, 256, n_embd, hc)
            .unwrap();
        assert!(max_rel_err(&cpu_mix, &gpu_mix) < 1e-5);

        // 3) Q5_K matvec (NR0=4 and NR0=2)
        let k5 = 512usize;
        let n5 = 37usize;
        let w5 = make_qk(k5, n5, 176, true);
        let x5: Vec<f32> = (0..k5).map(|i| (i as f32 * 0.053).sin() * 0.3).collect();
        let cpu_q5 = matvec_q5_k_ref(&w5, &x5, k5, n5).unwrap();
        let gpu_q5_4 = ctx.mv_q5_k_f32(&w5, &x5, k5, n5, false).unwrap();
        let gpu_q5_2 = ctx.mv_q5_k_f32(&w5, &x5, k5, n5, true).unwrap();
        assert!(max_rel_err(&cpu_q5, &gpu_q5_4) < 1e-5);
        assert!(max_rel_err(&cpu_q5, &gpu_q5_2) < 1e-5);

        // 4) HC norm & fused HC_POST + RMSNorm(next)
        let mut res_cpu: Vec<f32> = (0..n_embd * hc).map(|i| (i as f32 * 0.09).sin()).collect();
        let mut res_gpu = res_cpu.clone();
        let w_norm: Vec<f32> = (0..n_embd * hc).map(|i| 0.8 + (i as f32 * 0.002)).collect();
        let blk_out: Vec<f32> = (0..n_embd).map(|i| (i as f32 * 0.13).cos() * 0.2).collect();
        let inj = [0.9f32, 1.1, 0.8, 1.2];
        let cpu_xn0 = mega_hc_norm_ref(&res_cpu, &w_norm, n_embd, hc, 1e-6).unwrap();
        let gpu_xn0 = ctx
            .mega_hc_norm(&res_gpu, &w_norm, n_embd, hc, 1e-6)
            .unwrap();
        assert!(max_err(&cpu_xn0, &gpu_xn0) < 1e-5);
        let cpu_xn1 =
            mega_hc_post_norm_ref(&mut res_cpu, &blk_out, &inj, &w_norm, n_embd, hc, 1e-6).unwrap();
        let gpu_xn1 = ctx
            .mega_hc_post_norm(&mut res_gpu, &blk_out, &inj, &w_norm, n_embd, hc, 1e-6)
            .unwrap();
        assert!(max_err(&res_cpu, &res_gpu) < 1e-5);
        assert!(max_err(&cpu_xn1, &gpu_xn1) < 1e-5);

        // 5) Full DeltaNet mega-kernel (real head_dim=128, nk=16, nv=32)
        let nk = 16usize;
        let nv = 32usize;
        let d = 128usize;
        let conv_dim = 2 * nk * d + nv * d;
        let value_dim = nv * d;
        let qkvz: Vec<f32> = (0..conv_dim + value_dim)
            .map(|i| (i as f32 * 0.017).sin() * 0.5)
            .collect();
        let ba: Vec<f32> = (0..2 * nv).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut cs_cpu: Vec<f32> = (0..3 * conv_dim)
            .map(|i| (i as f32 * 0.013).cos() * 0.2)
            .collect();
        let mut cs_gpu = cs_cpu.clone();
        let cw: Vec<f32> = (0..4 * conv_dim)
            .map(|i| (i as f32 * 0.023).sin() * 0.3)
            .collect();
        let dt: Vec<f32> = (0..nv).map(|i| (i as f32 * 0.07) - 1.0).collect();
        let a: Vec<f32> = (0..nv).map(|i| -0.05 * ((i % 7) as f32 + 1.0)).collect();
        let sn: Vec<f32> = (0..d).map(|i| 0.7 + (i as f32 * 0.005)).collect();
        let mut st_cpu: Vec<f32> = (0..nv * d * d)
            .map(|i| (i as f32 * 0.003).sin() * 0.05)
            .collect();
        let mut st_gpu = st_cpu.clone();

        let cpu_gdn = mega_gdn_step_ref(
            &qkvz,
            &ba,
            &mut cs_cpu,
            &cw,
            &dt,
            &a,
            &sn,
            &mut st_cpu,
            nk,
            nv,
            d,
            1e-6,
        )
        .unwrap();
        let gpu_gdn = ctx
            .mega_gdn_step(
                &qkvz,
                &ba,
                &mut cs_gpu,
                &cw,
                &dt,
                &a,
                &sn,
                &mut st_gpu,
                nk,
                nv,
                d,
                1e-6,
            )
            .unwrap();
        assert!(
            max_err(&cpu_gdn, &gpu_gdn) < 1e-4,
            "gdn out err {}",
            max_err(&cpu_gdn, &gpu_gdn)
        );
        assert!(max_err(&cs_cpu, &cs_gpu) < 1e-5, "conv_state err");
        assert!(max_err(&st_cpu, &st_gpu) < 1e-5, "ssm_state err");

        // 6) Verify direct objc_msgSend GPU timing helper returns a positive finite duration.
        let cb = ctx.queue().new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let bx = ctx.device().new_buffer_with_data(
            x8.as_ptr().cast(),
            (x8.len() * std::mem::size_of::<f32>()) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let bw = ctx.device().new_buffer_with_data(
            w8.as_ptr().cast(),
            w8.len() as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let by = ctx.device().new_buffer(
            (n8 * std::mem::size_of::<f32>()) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        ctx.mega().encode_mv_q8_0(
            enc,
            (&bw, 0),
            (&bx, 0),
            (&by, 0),
            k8 as u32,
            n8 as u32,
            false,
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let dt = command_buffer_gpu_seconds(cb);
        assert!(
            dt.is_finite() && dt > 0.0,
            "expected positive GPU duration, got {dt}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn persistent_grid_barrier_coherence_stress() {
        let ctx = match EvonMetalContext::new() {
            Ok(c) => c,
            Err(MetalError::NoDevice) => return,
            Err(e) => panic!("unexpected Metal init error: {e}"),
        };
        for &n_tgs in &[4u32, 8, 16, 24, 32, 64] {
            let (err_count, us_per_bar) = ctx.stress_grid_barrier(n_tgs, 256, 200).unwrap();
            eprintln!(
                "evon_grid_barrier stress ({n_tgs:2} TGs x 256 threads x 200 rounds): err_count={err_count}, {us_per_bar:.2} us/barrier"
            );
            assert_eq!(
                err_count, 0,
                "device-scope grid barrier lost L1/L2 coherence at n_tgs={n_tgs}: {err_count} mismatches"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ffn_shexp_and_router_ref_smoke() {
        use evon_core::ffn_shexp_and_router_ref;
        let x = vec![0.25f32; 32];
        let w_router = vec![0.1f32; 32 * 4];
        let w_sg = vec![0.0f32; 32]; // sigmoid(0) = 0.5
        let mut q8_gu = vec![0u8; 34 * 32]; // [32, 32] Q8_0
        let mut q8_d = vec![0u8; 34 * 32];
        for r in 0..32 {
            q8_gu[r * 34..r * 34 + 2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d=1.0
            q8_d[r * 34..r * 34 + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
            for j in 0..32 {
                q8_gu[r * 34 + 2 + j] = 1;
                q8_d[r * 34 + 2 + j] = 1;
            }
        }
        let (rl, sh) =
            ffn_shexp_and_router_ref(&x, &w_router, &w_sg, &q8_gu, &q8_gu, &q8_d, 32, 4, 32)
                .unwrap();
        assert_eq!(rl.len(), 4);
        assert_eq!(sh.len(), 32);
        assert!((rl[0] - 0.8).abs() < 1e-5);
        assert!(sh.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}
