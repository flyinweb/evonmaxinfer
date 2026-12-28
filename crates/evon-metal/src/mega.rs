//! Native Apple Silicon Metal mega-kernel encoders and zero-copy `mmap` buffer views.

#[cfg(target_os = "macos")]
use std::marker::PhantomData;
#[cfg(target_os = "macos")]
use std::mem;

#[cfg(target_os = "macos")]
use evon_core::CoreError;
#[cfg(target_os = "macos")]
use metal::foreign_types::{ForeignType, ForeignTypeRef};
#[cfg(target_os = "macos")]
use metal::{
    Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef,
    Library, MTLResourceOptions, MTLSize,
};

#[cfg(target_os = "macos")]
use crate::MetalError;

/// Argument struct for `kernel_evon_mv_*`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MvArgs {
    /// Input reduction dimension (`ne[0]`).
    pub k: u32,
    /// Output row count (`ne[1]`).
    pub n: u32,
}

/// Argument struct for `kernel_evon_mega_hc_norm` and `kernel_evon_mega_hc_post_norm`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcNormArgs {
    /// Per-stream hidden dimension (`2048`).
    pub n_embd: u32,
    /// Hyper-connection stream count (`4`).
    pub hc: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Explicit struct padding for 16-byte alignment.
    pub _pad: u32,
}

/// Argument struct for `kernel_evon_mega_hc_down_q8_0`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcDownArgs {
    /// Flattened HC input dimension (`hc * n_embd = 8192`).
    pub hc_dim: u32,
    /// Low-rank projection output count (`256`).
    pub n_lo: u32,
    /// Residual stream count (`4`).
    pub hc: u32,
    /// Precomputed `1.0 / hc`.
    pub inv_hc: f32,
}

/// Argument struct for `kernel_evon_mega_hc_up_mix_q4_k`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcUpMixArgs {
    /// Low-rank input dimension (`256`).
    pub n_lo: u32,
    /// Per-stream output dimension (`2048`).
    pub n_embd: u32,
    /// Residual stream count (`4`).
    pub hc: u32,
    /// Precomputed `1.0 / hc`.
    pub inv_hc: f32,
}

/// Argument struct for `kernel_evon_mega_gdn_step`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnStepArgs {
    /// Number of key/query heads (`16`).
    pub n_k_heads: u32,
    /// Number of value heads (`32`).
    pub n_v_heads: u32,
    /// Per-head state dimension (`128`).
    pub head_dim: u32,
    /// RMSNorm / L2-norm epsilon.
    pub eps: f32,
}

/// Precompiled Stage 2A mega-kernel compute pipelines.
#[cfg(target_os = "macos")]
pub struct MegaPipelines {
    /// `Q8_0` matvec (`NR0 = 4`).
    pub mv_q8_0: ComputePipelineState,
    /// `Q8_0` matvec (`NR0 = 2`).
    pub mv_q8_0_nr2: ComputePipelineState,
    /// Fused `Q8_0` `hc_down_inject` + `EVHC`.
    pub mega_hc_down_q8_0: ComputePipelineState,
    /// `Q4_K` matvec (`NR0 = 4`).
    pub mv_q4_k: ComputePipelineState,
    /// `Q4_K` matvec (`NR0 = 2`).
    pub mv_q4_k_nr2: ComputePipelineState,
    /// Fused `Q4_K` `hc_up` + `sigmoid` + stream mean.
    pub mega_hc_up_mix_q4_k: ComputePipelineState,
    /// `Q5_K` matvec (`NR0 = 4`).
    pub mv_q5_k: ComputePipelineState,
    /// `Q5_K` matvec (`NR0 = 2`).
    pub mv_q5_k_nr2: ComputePipelineState,
    /// Grouped HC RMSNorm.
    pub mega_hc_norm: ComputePipelineState,
    /// Fused `HC_POST + RMSNorm(next)`.
    pub mega_hc_post_norm: ComputePipelineState,
    /// Fused single-token DeltaNet step.
    pub mega_gdn_step: ComputePipelineState,
}

#[cfg(target_os = "macos")]
impl MegaPipelines {
    /// Compiles all Stage 2A mega-kernel pipelines from an already-built Metal library.
    pub fn from_library(device: &DeviceRef, lib: &Library) -> Result<Self, MetalError> {
        let make = |name: &str| -> Result<ComputePipelineState, MetalError> {
            let f = lib.get_function(name, None).map_err(MetalError::Compile)?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(MetalError::Compile)
        };
        Ok(Self {
            mv_q8_0: make("kernel_evon_mv_q8_0_f32")?,
            mv_q8_0_nr2: make("kernel_evon_mv_q8_0_f32_nr2")?,
            mega_hc_down_q8_0: make("kernel_evon_mega_hc_down_q8_0")?,
            mv_q4_k: make("kernel_evon_mv_q4_k_f32")?,
            mv_q4_k_nr2: make("kernel_evon_mv_q4_k_f32_nr2")?,
            mega_hc_up_mix_q4_k: make("kernel_evon_mega_hc_up_mix_q4_k")?,
            mv_q5_k: make("kernel_evon_mv_q5_k_f32")?,
            mv_q5_k_nr2: make("kernel_evon_mv_q5_k_f32_nr2")?,
            mega_hc_norm: make("kernel_evon_mega_hc_norm")?,
            mega_hc_post_norm: make("kernel_evon_mega_hc_post_norm")?,
            mega_gdn_step: make("kernel_evon_mega_gdn_step")?,
        })
    }

    /// Encodes a `Q8_0` matrix-vector multiply into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mv_q8_0(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: (&BufferRef, u64),
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        k: u32,
        n: u32,
        nr2: bool,
    ) {
        let nr0 = if nr2 { 2u64 } else { 4u64 };
        let args = MvArgs { k, n };
        enc.set_compute_pipeline_state(if nr2 {
            &self.mv_q8_0_nr2
        } else {
            &self.mv_q8_0
        });
        enc.set_bytes(
            0,
            mem::size_of::<MvArgs>() as u64,
            (&args as *const MvArgs).cast(),
        );
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(x.0), x.1);
        enc.set_buffer(3, Some(y.0), y.1);
        let tgs = (u64::from(n)).div_ceil(4 * nr0);
        enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes fused `mega_hc_down_q8_0` (`Q8_0 matvec + EVHC`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mega_hc_down_q8_0(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: (&BufferRef, u64),
        xn: (&BufferRef, u64),
        lo_out: (&BufferRef, u64),
        inject_out: (&BufferRef, u64),
        hc_dim: u32,
        n_lo: u32,
        hc: u32,
    ) {
        let total_n = n_lo + hc;
        let args = HcDownArgs {
            hc_dim,
            n_lo,
            hc,
            inv_hc: 1.0 / (hc as f32),
        };
        enc.set_compute_pipeline_state(&self.mega_hc_down_q8_0);
        enc.set_bytes(
            0,
            mem::size_of::<HcDownArgs>() as u64,
            (&args as *const HcDownArgs).cast(),
        );
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(xn.0), xn.1);
        enc.set_buffer(3, Some(lo_out.0), lo_out.1);
        enc.set_buffer(4, Some(inject_out.0), inject_out.1);
        let tgs = u64::from(total_n).div_ceil(16);
        enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes a `Q4_K` matrix-vector multiply into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mv_q4_k(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: (&BufferRef, u64),
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        k: u32,
        n: u32,
        nr2: bool,
    ) {
        let nr0 = if nr2 { 2u64 } else { 4u64 };
        let args = MvArgs { k, n };
        enc.set_compute_pipeline_state(if nr2 {
            &self.mv_q4_k_nr2
        } else {
            &self.mv_q4_k
        });
        enc.set_bytes(
            0,
            mem::size_of::<MvArgs>() as u64,
            (&args as *const MvArgs).cast(),
        );
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(x.0), x.1);
        enc.set_buffer(3, Some(y.0), y.1);
        let tgs = u64::from(n).div_ceil(4 * nr0);
        enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes fused `mega_hc_up_mix_q4_k` (`Q4_K matvec + sigmoid * xn + mean(hc)`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mega_hc_up_mix_q4_k(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_up: (&BufferRef, u64),
        lo: (&BufferRef, u64),
        xn: (&BufferRef, u64),
        mixed_out: (&BufferRef, u64),
        n_lo: u32,
        n_embd: u32,
        hc: u32,
    ) {
        let args = HcUpMixArgs {
            n_lo,
            n_embd,
            hc,
            inv_hc: 1.0 / (hc as f32),
        };
        enc.set_compute_pipeline_state(&self.mega_hc_up_mix_q4_k);
        enc.set_bytes(
            0,
            mem::size_of::<HcUpMixArgs>() as u64,
            (&args as *const HcUpMixArgs).cast(),
        );
        enc.set_buffer(1, Some(w_up.0), w_up.1);
        enc.set_buffer(2, Some(lo.0), lo.1);
        enc.set_buffer(3, Some(xn.0), xn.1);
        enc.set_buffer(4, Some(mixed_out.0), mixed_out.1);
        let tgs = u64::from(n_embd).div_ceil(4);
        enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes a `Q5_K` matrix-vector multiply into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mv_q5_k(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: (&BufferRef, u64),
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        k: u32,
        n: u32,
        nr2: bool,
    ) {
        let nr0 = if nr2 { 2u64 } else { 4u64 };
        let args = MvArgs { k, n };
        enc.set_compute_pipeline_state(if nr2 {
            &self.mv_q5_k_nr2
        } else {
            &self.mv_q5_k
        });
        enc.set_bytes(
            0,
            mem::size_of::<MvArgs>() as u64,
            (&args as *const MvArgs).cast(),
        );
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(x.0), x.1);
        enc.set_buffer(3, Some(y.0), y.1);
        let tgs = u64::from(n).div_ceil(4 * nr0);
        enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(128, 1, 1));
    }

    /// Encodes grouped HC RMSNorm into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mega_hc_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        res_hc: (&BufferRef, u64),
        w_norm: (&BufferRef, u64),
        xn_out: (&BufferRef, u64),
        n_embd: u32,
        hc: u32,
        eps: f32,
    ) {
        let args = HcNormArgs {
            n_embd,
            hc,
            eps,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(&self.mega_hc_norm);
        enc.set_bytes(
            0,
            mem::size_of::<HcNormArgs>() as u64,
            (&args as *const HcNormArgs).cast(),
        );
        enc.set_buffer(1, Some(res_hc.0), res_hc.1);
        enc.set_buffer(2, Some(w_norm.0), w_norm.1);
        enc.set_buffer(3, Some(xn_out.0), xn_out.1);
        enc.dispatch_thread_groups(MTLSize::new(u64::from(hc), 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes fused `HC_POST + RMSNorm(next)` into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mega_hc_post_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        res_hc: (&BufferRef, u64),
        block_out: (&BufferRef, u64),
        inject: (&BufferRef, u64),
        w_norm_next: (&BufferRef, u64),
        xn_out: (&BufferRef, u64),
        n_embd: u32,
        hc: u32,
        eps: f32,
    ) {
        let args = HcNormArgs {
            n_embd,
            hc,
            eps,
            _pad: 0,
        };
        enc.set_compute_pipeline_state(&self.mega_hc_post_norm);
        enc.set_bytes(
            0,
            mem::size_of::<HcNormArgs>() as u64,
            (&args as *const HcNormArgs).cast(),
        );
        enc.set_buffer(1, Some(res_hc.0), res_hc.1);
        enc.set_buffer(2, Some(block_out.0), block_out.1);
        enc.set_buffer(3, Some(inject.0), inject.1);
        enc.set_buffer(4, Some(w_norm_next.0), w_norm_next.1);
        enc.set_buffer(5, Some(xn_out.0), xn_out.1);
        enc.dispatch_thread_groups(MTLSize::new(u64::from(hc), 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Encodes fused single-token DeltaNet step into `enc`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mega_gdn_step(
        &self,
        enc: &ComputeCommandEncoderRef,
        qkvz: (&BufferRef, u64),
        ba: (&BufferRef, u64),
        conv_in: (&BufferRef, u64),
        conv_out: (&BufferRef, u64),
        conv_w: (&BufferRef, u64),
        ssm_dt: (&BufferRef, u64),
        ssm_a: (&BufferRef, u64),
        ssm_norm: (&BufferRef, u64),
        state: (&BufferRef, u64),
        out: (&BufferRef, u64),
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        eps: f32,
    ) {
        let args = GdnStepArgs {
            n_k_heads,
            n_v_heads,
            head_dim,
            eps,
        };
        enc.set_compute_pipeline_state(&self.mega_gdn_step);
        enc.set_bytes(
            0,
            mem::size_of::<GdnStepArgs>() as u64,
            (&args as *const GdnStepArgs).cast(),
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
        enc.set_buffer(10, Some(out.0), out.1);
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(n_v_heads), 1, 1),
            MTLSize::new(128, 1, 1),
        );
    }
}

#[cfg(target_os = "macos")]
struct MmapSliceView {
    start: u64,
    len: u64,
    buffer: Buffer,
}

/// Zero-copy `MTLBuffer` view(s) over a read-only memory-mapped GGUF shard on Apple Silicon.
///
/// Allocates zero extra weight copies; if the shard exceeds `device.max_buffer_length()`, it
/// transparently creates page-aligned overlapping sub-views with generous tensor overlap headroom.
#[cfg(target_os = "macos")]
pub struct ZeroCopyMmapView<'a> {
    views: Vec<MmapSliceView>,
    file_len: usize,
    page_size: usize,
    max_buf_len: u64,
    _lifetime: PhantomData<&'a [u8]>,
}

#[cfg(target_os = "macos")]
impl<'a> ZeroCopyMmapView<'a> {
    /// Wraps `bytes` (e.g. from `GgufFile::as_bytes()`) as zero-copy `StorageModeShared` Metal buffers.
    pub fn from_slice(device: &DeviceRef, bytes: &'a [u8]) -> Result<Self, MetalError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidShape("cannot map empty byte slice".into()).into());
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let page_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_raw > 0 {
            page_raw as usize
        } else {
            16_384
        };
        let base_addr = bytes.as_ptr() as usize;
        if !base_addr.is_multiple_of(page_size) {
            return Err(MetalError::Compile(format!(
                "mmap base address {base_addr:#x} is not aligned to page_size {page_size}"
            )));
        }

        let max_buf_len = device.max_buffer_length();
        let file_len = bytes.len();
        let mut views = Vec::new();
        let opts = MTLResourceOptions::StorageModeShared;

        // Round total length up to page boundary to satisfy newBufferWithBytesNoCopy;
        // POSIX mmap backs the final partial page with zero-filled mapped memory.
        let mapped_len = file_len.div_ceil(page_size) * page_size;
        let max_chunk = ((max_buf_len as usize) / page_size) * page_size;
        if max_chunk == 0 {
            return Err(MetalError::Compile(
                "device.max_buffer_length() smaller than one VM page".into(),
            ));
        }

        if mapped_len <= max_chunk {
            // Single zero-copy buffer covering the entire shard.
            let buf = device.new_buffer_with_bytes_no_copy(
                bytes.as_ptr().cast(),
                mapped_len as u64,
                opts,
                None,
            );
            if buf.as_ptr().is_null() {
                return Err(MetalError::Compile(format!(
                    "newBufferWithBytesNoCopy returned nil for {mapped_len} bytes"
                )));
            }
            views.push(MmapSliceView {
                start: 0,
                len: mapped_len as u64,
                buffer: buf,
            });
        } else {
            // Overlapping page-aligned views (384 MiB overlap exceeds largest tensor output.weight 333.44 MiB).
            let overlap = (384usize * 1024 * 1024).min(max_chunk / 4);
            let step = max_chunk - overlap;
            let mut off = 0usize;
            while off < mapped_len {
                let len = (mapped_len - off).min(max_chunk);
                // SAFETY: `off < mapped_len` and `off + len <= mapped_len`, page-aligned.
                let ptr = unsafe { bytes.as_ptr().add(off) };
                let buf = device.new_buffer_with_bytes_no_copy(ptr.cast(), len as u64, opts, None);
                if buf.as_ptr().is_null() {
                    return Err(MetalError::Compile(format!(
                        "newBufferWithBytesNoCopy returned nil at offset {off} len {len}"
                    )));
                }
                views.push(MmapSliceView {
                    start: off as u64,
                    len: len as u64,
                    buffer: buf,
                });
                if off + len >= mapped_len {
                    break;
                }
                off += step;
            }
        }

        Ok(Self {
            views,
            file_len,
            page_size,
            max_buf_len,
            _lifetime: PhantomData,
        })
    }

    /// Resolves `[file_offset, file_offset + byte_len)` to `(&BufferRef, buffer_offset)`.
    pub fn resolve(
        &self,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<(&BufferRef, u64), MetalError> {
        let end = file_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| CoreError::InvalidShape("tensor offset overflow".into()))?;
        if end as usize > self.file_len {
            return Err(CoreError::InvalidShape(format!(
                "tensor range [{file_offset}..{end}) exceeds file_len {}",
                self.file_len
            ))
            .into());
        }
        for v in &self.views {
            if file_offset >= v.start && end <= v.start + v.len {
                return Ok((v.buffer.as_ref(), file_offset - v.start));
            }
        }
        Err(MetalError::Compile(format!(
            "tensor range [{file_offset}..{end}) straddles mmap view boundary (views={})",
            self.views.len()
        )))
    }

    /// Number of underlying `MTLBuffer` views created.
    #[must_use]
    pub fn view_count(&self) -> usize {
        self.views.len()
    }

    /// Host VM page size used for zero-copy alignment.
    #[must_use]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Reported `device.max_buffer_length()`.
    #[must_use]
    pub fn max_buffer_length(&self) -> u64 {
        self.max_buf_len
    }

    /// Returns a cloned handle to the single backing `Buffer` (when the shard fits in one view).
    pub fn single_buffer(&self) -> Result<Buffer, MetalError> {
        if self.views.len() != 1 {
            return Err(MetalError::Compile(format!(
                "expected single zero-copy Metal buffer, got {} views",
                self.views.len()
            )));
        }
        Ok(self.views[0].buffer.clone())
    }

    /// Consumes this zero-copy mapping into an owned [`ShardWeights`] handle that transparently
    /// resolves GGUF file offsets across one or more overlapping `MTLBuffer` views (required on
    /// `16 GiB` Apple Silicon Macs where `device.max_buffer_length()` < shard 1 size).
    #[must_use]
    pub fn into_shard_weights(self) -> ShardWeights {
        let n = self.views.len();
        let mut owned = Vec::with_capacity(n);
        for (i, v) in self.views.iter().enumerate() {
            let usable_end = self.views.get(i + 1).map_or(u64::MAX, |next| next.start);
            owned.push(OwnedWeightSlice {
                start: v.start,
                usable_end,
                buffer: v.buffer.clone(),
            });
        }
        ShardWeights {
            views: owned,
            file_len: self.file_len,
            max_buf_len: self.max_buf_len,
        }
    }
}

#[cfg(target_os = "macos")]
struct OwnedWeightSlice {
    start: u64,
    usable_end: u64,
    buffer: Buffer,
}

/// Owned zero-copy weight backing spanning 1+ overlapping `MTLBuffer` views.
///
/// Safety: the backing mmap (`GgufFile`) **must** outlive this struct (drop `ShardWeights` first).
#[cfg(target_os = "macos")]
pub struct ShardWeights {
    views: Vec<OwnedWeightSlice>,
    file_len: usize,
    max_buf_len: u64,
}

#[cfg(target_os = "macos")]
impl ShardWeights {
    /// Number of underlying `MTLBuffer` views backing this shard (`1` on 96 GB M2 Max, `2` on 16 GB M1 Pro).
    #[must_use]
    pub fn view_count(&self) -> usize {
        self.views.len()
    }

    /// Reported `device.max_buffer_length()` at mapping time.
    #[must_use]
    pub fn max_buffer_length(&self) -> u64 {
        self.max_buf_len
    }

    /// Validates that `[file_offset, file_offset + byte_len)` falls entirely inside a single view.
    pub fn validate_range(&self, file_offset: u64, byte_len: usize) -> Result<(), MetalError> {
        let end = file_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| CoreError::InvalidShape("tensor offset overflow".into()))?;
        if end as usize > self.file_len {
            return Err(CoreError::InvalidShape(format!(
                "tensor range [{file_offset}..{end}) exceeds file_len {}",
                self.file_len
            ))
            .into());
        }
        let (buf, boff) = self.weight_slice(file_offset);
        if boff.saturating_add(byte_len as u64) > buf.length() {
            return Err(MetalError::Compile(format!(
                "tensor range [{file_offset}..{end}) straddles ShardWeights view boundary (views={}, boff={boff}, view_len={})",
                self.views.len(),
                buf.length()
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    fn from_views_for_test(views: Vec<(u64, u64, Buffer)>, file_len: usize) -> Self {
        let owned = views
            .into_iter()
            .map(|(start, usable_end, buffer)| OwnedWeightSlice {
                start,
                usable_end,
                buffer,
            })
            .collect();
        Self {
            views: owned,
            file_len,
            max_buf_len: 0,
        }
    }
}

/// Zero-overhead resolver mapping a tensor byte offset to its owning `(&BufferRef, buffer_offset)`.
#[cfg(target_os = "macos")]
pub trait WeightSource {
    /// Returns the `MTLBuffer` and buffer-relative byte offset for `file_offset`.
    fn weight_slice(&self, file_offset: u64) -> (&BufferRef, u64);
}

#[cfg(target_os = "macos")]
impl WeightSource for BufferRef {
    #[inline(always)]
    fn weight_slice(&self, file_offset: u64) -> (&BufferRef, u64) {
        (self, file_offset)
    }
}

#[cfg(target_os = "macos")]
impl WeightSource for Buffer {
    #[inline(always)]
    fn weight_slice(&self, file_offset: u64) -> (&BufferRef, u64) {
        (self.as_ref(), file_offset)
    }
}

#[cfg(target_os = "macos")]
impl WeightSource for ShardWeights {
    #[inline(always)]
    fn weight_slice(&self, file_offset: u64) -> (&BufferRef, u64) {
        let v0 = &self.views[0];
        if file_offset < v0.usable_end {
            return (v0.buffer.as_ref(), file_offset);
        }
        for v in &self.views[1..] {
            if file_offset >= v.start && file_offset < v.usable_end {
                return (v.buffer.as_ref(), file_offset - v.start);
            }
        }
        panic!(
            "ShardWeights offset {file_offset} out of bounds (file_len={}, views={})",
            self.file_len,
            self.views.len()
        );
    }
}

#[cfg(target_os = "macos")]
impl<T: WeightSource + ?Sized> WeightSource for &T {
    #[inline(always)]
    fn weight_slice(&self, file_offset: u64) -> (&BufferRef, u64) {
        (**self).weight_slice(file_offset)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod shard_weights_tests {
    use super::*;

    #[test]
    fn multiview_shard_weights_resolves_across_overlap() {
        let dev = metal::Device::system_default().expect("Metal device");
        let opts = MTLResourceOptions::StorageModeShared;
        let b0 = dev.new_buffer(1024, opts);
        let b1 = dev.new_buffer(1024, opts);
        // Simulate view 0 covering [0..1024), view 1 covering [512..1536) (overlap [512..1024)).
        let sw = ShardWeights::from_views_for_test(vec![(0, 512, b0), (512, u64::MAX, b1)], 1536);
        assert_eq!(sw.view_count(), 2);
        let (_, o0) = sw.weight_slice(128);
        assert_eq!(o0, 128);
        let (_, o_ov) = sw.weight_slice(512);
        assert_eq!(o_ov, 0);
        let (_, o1) = sw.weight_slice(1024);
        assert_eq!(o1, 512);
        assert!(sw.validate_range(256, 769).is_err()); // 256 resolves to view0 (len 1024): 256+769 > 1024
        assert!(sw.validate_range(256, 768).is_ok()); // 256+768 == 1024 fits view0
        assert!(sw.validate_range(512, 512).is_ok());
        assert!(sw.validate_range(1024, 512).is_ok());
        assert!(sw.validate_range(1024, 513).is_err());
    }
}

/// Returns GPU execution duration (`GPUEndTime - GPUStartTime`) in seconds for a completed command buffer.
#[cfg(target_os = "macos")]
#[must_use]
pub fn command_buffer_gpu_seconds(cb: &CommandBufferRef) -> f64 {
    use objc::runtime::{Object, Sel};
    extern "C" {
        fn objc_msgSend(obj: *const Object, sel: Sel) -> f64;
    }
    let obj = cb.as_ptr().cast::<Object>();
    // SAFETY: `cb` is a completed `MTLCommandBuffer`; `GPUStartTime` and `GPUEndTime`
    // return `CFTimeInterval` (`f64`). On `aarch64-apple-darwin`, `f64` returns in `d0`.
    let (start, end) = unsafe {
        (
            objc_msgSend(obj, Sel::register("GPUStartTime")),
            objc_msgSend(obj, Sel::register("GPUEndTime")),
        )
    };
    (end - start).max(0.0)
}
