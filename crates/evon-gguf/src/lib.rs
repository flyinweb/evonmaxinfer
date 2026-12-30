//! Zero-copy GGUF v3 parser and bounded on-demand Engram/PLE cache.

pub mod meta;
pub mod parser;
pub mod ple;
pub mod tokenizer;

pub use meta::Qwen4GgufMeta;
pub use parser::{GgufFile, GgufMetadataValue, GgufTensorInfo};
pub use ple::{
    qwen4_ple_ngram_hashes, qwen4_ple_ngram_hashes_multimodal, EngramPleCache, PleCacheStats,
    DEFAULT_PREAD_WORKERS, PARALLEL_PREAD_MIN_MISSES,
};
pub use tokenizer::{
    pretokenize_qwen4, render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool,
    ChatTemplateToolCall, Qwen4SpecialTokens, Qwen4Tokenizer,
};

/// Errors produced during GGUF parsing or PLE row reads.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    /// Underlying filesystem or mmap I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed or unsupported GGUF structure.
    #[error("invalid gguf: {0}")]
    Format(String),
    /// Requested row index exceeds table bounds.
    #[error("ple row {row} out of bounds (n_rows={n_rows})")]
    RowOutOfBounds {
        /// Requested row index.
        row: usize,
        /// Total rows in table.
        n_rows: usize,
    },
}
