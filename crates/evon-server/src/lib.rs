//! Production HTTP server library for `evonmaxinfer`.
//!
//! Exposes OpenAI-compatible inference endpoints (including native Tool Calling, SSE streaming,
//! and stateless history circuit breaking) alongside Prometheus `/metrics` with live macOS
//! `proc_pid_rusage` physical-memory tracking.

pub mod backend;
pub mod memory;
pub mod protocol;
pub mod routes;

pub use backend::{InferenceBackend, MockBackend, SidecarBackend};
pub use memory::read_process_memory;
pub use protocol::{
    ChatCompletionRequest, ChatCompletionResponse, CompletionChoice, CompletionMessage,
    ContentPart, FunctionCall, FunctionDefinition, ImageUrlPart, MessageContent, ToolCall,
    ToolChoice, ToolDefinition,
};
pub use routes::{build_router, AppState, ServerMetrics};

/// Server error type mapped to HTTP status codes.
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// Upstream or backend inference failure.
    #[error("backend error: {0}")]
    Backend(String),
    /// Invalid request parameter or violated coding-agent preset.
    #[error("bad request: {0}")]
    BadRequest(String),
}
