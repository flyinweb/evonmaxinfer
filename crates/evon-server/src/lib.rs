//! Production HTTP server library for `evonmaxinfer`.
//!
//! Exposes OpenAI-compatible inference endpoints alongside `EVONSNAP` prefix snapshot management
//! and Prometheus `/metrics` with live macOS `proc_pid_rusage` physical-memory tracking.

pub mod backend;
pub mod memory;
pub mod routes;

pub use backend::{
    ChatCompletionRequest, ChatCompletionResponse, CompletionChoice, CompletionMessage,
    InferenceBackend, MockBackend, SidecarBackend,
};
pub use memory::read_process_memory;
pub use routes::{build_router, AppState};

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
