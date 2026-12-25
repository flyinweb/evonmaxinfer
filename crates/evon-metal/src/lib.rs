//! Cross-platform Metal compute context and kernel launchers for `evonmaxinfer`.
//!
//! On Apple Silicon macOS, shaders are compiled directly via the Metal driver with optional
//! `MTLBinaryArchive` caching. On non-macOS hosts (e.g., Linux CI), calls return
//! [`MetalError::UnsupportedPlatform`] cleanly while still exposing embedded shader sources.

use evon_core::CoreError;

/// Embedded Metal source for `HyperHadamard-256` rotation kernels.
pub const SHADER_HYPER_HADAMARD: &str = include_str!("../shaders/hyper_hadamard_256.metal");

/// Embedded Metal source for fused decode kernels (`EVHC`, `EVBA`, `EVDN`, `EVFM`).
pub const SHADER_DECODE_FUSE: &str = include_str!("../shaders/evon_decode_fuse.metal");

/// Embedded Metal source for QSA `SelectionVector` late-materialization kernel.
pub const SHADER_QSA_SELVEC: &str = include_str!("../shaders/qsa_selvec.metal");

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
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::mem;

    use evon_core::{CoreError, HADAMARD_DIM};
    use metal::{
        CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
    };

    use super::{MetalError, SHADER_DECODE_FUSE, SHADER_HYPER_HADAMARD, SHADER_QSA_SELVEC};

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
        queue: CommandQueue,
        p_had_fwd: ComputePipelineState,
        p_had_inv: ComputePipelineState,
        p_had_inv_gated: ComputePipelineState,
        p_evhc: ComputePipelineState,
        p_evba: ComputePipelineState,
        p_evdn: ComputePipelineState,
        p_evfm: ComputePipelineState,
        p_selvec: ComputePipelineState,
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

            let make_pipe = |lib: &metal::Library, name: &str| -> Result<_, MetalError> {
                let func = lib.get_function(name, None).map_err(MetalError::Compile)?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(MetalError::Compile)
            };

            Ok(Self {
                device: device.clone(),
                queue,
                p_had_fwd: make_pipe(&lib_had, "kernel_evon_hadamard_256_fwd")?,
                p_had_inv: make_pipe(&lib_had, "kernel_evon_hadamard_256_inv")?,
                p_had_inv_gated: make_pipe(&lib_had, "kernel_evon_hadamard_256_inv_gated")?,
                p_evhc: make_pipe(&lib_fuse, "kernel_evon_hc_lo_inject")?,
                p_evba: make_pipe(&lib_fuse, "kernel_evon_deltanet_ba")?,
                p_evdn: make_pipe(&lib_fuse, "kernel_evon_rms_norm_sigmoid_mul")?,
                p_evfm: make_pipe(&lib_fuse, "kernel_evon_ffn_merge_gated")?,
                p_selvec: make_pipe(&lib_qsa, "kernel_evon_qsa_selvec")?,
            })
        }

        /// Returns the active Metal GPU device name.
        #[must_use]
        pub fn device_name(&self) -> String {
            self.device.name().to_string()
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
}
