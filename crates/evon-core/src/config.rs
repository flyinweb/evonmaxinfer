//! Model architecture metadata and GGML/GGUF tensor dtypes.

use serde::{Deserialize, Serialize};

/// Subset of GGML tensor element types used by Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DType {
    /// 32-bit IEEE float.
    F32 = 0,
    /// 16-bit IEEE half float.
    F16 = 1,
    /// 4-bit symmetric block quantization (32 values / 18 bytes).
    Q4_0 = 2,
    /// 5-bit K-quant (e.g., `lm_head`).
    Q5K = 13,
    /// 8-bit block quantization.
    Q8_0 = 8,
    /// 2-bit importance-matrix quantization (`IQ2_XXS`).
    Iq2Xxs = 16,
    /// 1.56-bit importance-matrix quantization (`IQ1_S`).
    Iq1S = 19,
    /// 1.75-bit importance-matrix quantization (`IQ1_M`).
    Iq1M = 29,
    /// Unrecognized GGML dtype ID.
    Unknown(u32),
}

impl From<u32> for DType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            13 => Self::Q5K,
            16 => Self::Iq2Xxs,
            19 => Self::Iq1S,
            29 => Self::Iq1M,
            other => Self::Unknown(other),
        }
    }
}

/// Native multimodal vision/audio configuration preserved from Qwen4-35B-A3B.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultimodalConfig {
    /// Keep OpenAI multimodal `content` parts (`image_url`, `input_audio`, `video_url`) enabled.
    pub enabled: bool,
    /// Optional path to a compatible Qwen4 `mmproj` vision projector shard.
    pub mmproj_path: Option<String>,
    /// Token ID substituted into PLE n-gram hashing at multimodal embedding slots (`LLM_KV_PLE_IMAGE_TOKEN_ID`).
    pub ple_image_token_id: u32,
    /// Upper bound on resized input image pixels for 16 GB unified-memory safety.
    pub max_image_pixels: usize,
}

impl Default for MultimodalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mmproj_path: None,
            ple_image_token_id: 0,
            max_image_pixels: 1_048_576,
        }
    }
}

/// Architecture hyperparameters for Qwen4-35B-A3B (hybrid 30L DeltaNet + 10L QSA + 1L MTP).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    /// Number of trunk transformer layers (`40`).
    pub n_layers: usize,
    /// Number of built-in MTP draft layers (`1`, `blk.40`).
    pub n_mtp_layers: usize,
    /// Model hidden dimension (`2048`).
    pub n_embd: usize,
    /// Hyper-connection residual stream multiplicity (`4`).
    pub hc_mult: usize,
    /// Query attention head count (`16`).
    pub n_head: usize,
    /// Key/value head count for GQA (`2`, 8:1 ratio).
    pub n_head_kv: usize,
    /// Per-head dimension (`256`, matching [`crate::HADAMARD_DIM`]).
    pub head_dim: usize,
    /// Maximum context window (`82944` = 64K input + 16K output headroom).
    pub ctx_size: usize,
    /// Bounded on-demand Engram/PLE `pread` LRU cache cap in MiB (`64`).
    pub ple_cache_mib: usize,
    /// Default MTP draft token count (`6`).
    pub mtp_draft_n_max: usize,
    /// Default MTP acceptance probability threshold (`0.5`).
    pub mtp_p_min: f32,
    /// Native multimodal projector & PLE image-token configuration.
    pub multimodal: MultimodalConfig,
}

impl Default for Qwen4Config {
    fn default() -> Self {
        Self {
            n_layers: 40,
            n_mtp_layers: 1,
            n_embd: 2048,
            hc_mult: 4,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            ctx_size: 82_944,
            ple_cache_mib: 64,
            mtp_draft_n_max: 6,
            mtp_p_min: 0.5,
            multimodal: MultimodalConfig::default(),
        }
    }
}
