//! Production pure-Rust + Metal HTTP server library for `evonmaxinfer`.
//!
//! Exposes OpenAI-compatible inference endpoints backed by `NativeMetalBackend`
//! (`--model-dir` on macOS Apple Silicon), with optional [`SidecarBackend`] HTTP proxying, `EvonTtftFramework`
//! `< 2 s` cold-session startup cartridges (`EVONSNAP` v2), native Tool Calling, SSE streaming,
//! stateless history circuit breaking, bounded concurrency control with a 2:1 tool-followup
//! priority queue, multi-user / multi-key SHA-256 authentication, frozen `evonwork-v1` LTS
//! contract compatibility, and Prometheus `/metrics` with live macOS `proc_pid_rusage`
//! physical-memory tracking.

pub mod auth;
pub mod backend;
pub mod memory;
#[cfg(target_os = "macos")]
pub mod native_backend;
pub mod policy;
pub mod protocol;
pub mod queue;
pub mod routes;
pub mod ttft;
pub mod ttft_packs;
pub mod ttft_script;
pub mod weights_manifest;

pub use auth::{
    scoped_cache_key, sha256, sha256_hex, AuthError, AuthenticatedCaller, CreateKeyRequest,
    IssuedKey, KeyRole, KeySlotGuard, KeyStore, KeySummary, KeyUsageSnapshot, UsageReport,
    UserUsageSummary, MAX_API_KEYS,
};
pub use backend::{InferenceBackend, MockBackend, SidecarBackend};
pub use memory::read_process_memory;
#[cfg(target_os = "macos")]
pub use native_backend::NativeMetalBackend;
pub use policy::{
    compute_recommendation_key, current_engine_digest, current_os_version,
    detect_chip_profile_label, detect_host_ram_bytes, max_supported_slots_for_host,
    parse_ssd_gb_to_bytes, plans_for_chip, resolve_execution_plan, validate_and_build_policy,
    EffectiveMemoryPolicy, ExecutionPlanSelection, ExecutionPlanSpec, MemoryPolicyInput,
    PolicyControlMeta, PolicyRejection, RecommendationKeyComponents, CANONICAL_WORKLOADS,
    DEFAULT_SSD_BYTES, DIAGNOSTICS_SCHEMA_VERSION, EXECUTION_PLAN_SCHEMA_VERSION,
    MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES, MIN_METAL_LIMIT_MIB, MIN_SSD_BYTES_WHEN_PINNED,
    POLICY_SCHEMA_VERSION,
};
pub use protocol::{
    CacheControlSpec, ChatCompletionRequest, ChatCompletionResponse, CompletionChoice,
    CompletionMessage, ContentPart, FunctionCall, FunctionDefinition, ImageUrlPart,
    LiveDiagnosticsSnapshot, MessageContent, PromptTokensDetails, RequestProvenance, ToolCall,
    ToolChoice, ToolDefinition, TtftStatusResponse, TtftWarmupRequest, Usage,
};
pub use queue::{
    ExecutionPermit, QueueError, QueuePriority, RequestScheduler, SchedulerConfig, SchedulerStats,
};
pub use routes::{build_router, AppState, ServerMetrics};
pub use ttft::{
    canonical_tool_json, canonicalize_json_value, normalize_reasoning_effort,
    AgentFrameworkAdapter, CartridgeSpec, DeepSeekHarnessAdapter, EvonWorkAdapter, PiAgentAdapter,
    TtftConfig, TtftFramework, TtftManifestFile, EVONWORK_STANDARD_40_FIXTURE_SHA256,
    EVONWORK_STANDARD_40_ID,
};
pub use ttft_packs::{
    canonical_tools_digest, contains_private_home_path, is_valid_pack_id, pack_digests,
    TtftPackPutRequest, TtftPackRecord, TtftPackRegistry, TTFT_PACK_SCHEMA_VERSION,
};
pub use ttft_script::{
    ScriptError, TtftNormalizerScript, MAX_SCRIPT_OPS, MAX_SCRIPT_SOURCE_BYTES,
    MAX_SCRIPT_STRING_BYTES,
};
pub use weights_manifest::{
    ShardCheckResult, WeightFileEntry, WeightsManifest, WeightsVerificationReport,
    EMBEDDED_WEIGHTS_MANIFEST_JSON,
};

/// Server error type mapped to OpenAI-compatible HTTP status codes and JSON error envelopes.
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// Missing or invalid bearer token (`HTTP 401`).
    #[error("unauthorized: {0}")]
    Unauthorized(String),
    /// Caller lacks required admin privileges or admin auth is unconfigured (`HTTP 403`).
    #[error("forbidden: {0}")]
    Forbidden(String),
    /// Requested resource (such as an API key ID) does not exist (`HTTP 404`).
    #[error("not found: {0}")]
    NotFound(String),
    /// Upstream or backend inference failure (`HTTP 502`).
    #[error("backend error: {0}")]
    Backend(String),
    /// Invalid request parameter or violated coding-agent preset (`HTTP 400`).
    #[error("bad request: {0}")]
    BadRequest(String),
    /// Prompt exceeds allocated engine context window (`HTTP 400`, `code: "context_length_exceeded"`).
    #[error("context length exceeded: {0}")]
    ContextLengthExceeded(String),
    /// Unsupported or malformed `response_format` JSON schema (`HTTP 400`, `code: "invalid_json_schema"`).
    #[error("invalid_json_schema: {0}")]
    InvalidJsonSchema(String),
    /// Invalid or conflicting `tool_choice` directive (`HTTP 400`, `code: "unsupported_tool_choice"`).
    #[error("unsupported_tool_choice: {0}")]
    UnsupportedToolChoice(String),
    /// Generated payload failed strict JSON/schema verification (`HTTP 502`, `code: "structured_output_invalid"`).
    #[error("structured_output_invalid: {0}")]
    StructuredOutputInvalid(String),
    /// Admission queue capacity saturated (`HTTP 429` + `Retry-After: 1`).
    #[error("{0}")]
    QueueFull(String),
    /// Per-key RPM or concurrency quota exceeded (`HTTP 429` + `Retry-After`).
    #[error("{message}")]
    RateLimited {
        /// Human-readable quota failure description.
        message: String,
        /// Suggested retry backoff in seconds.
        retry_after_secs: u64,
    },
    /// Request exceeded `queue_timeout_ms` while waiting in queue (`HTTP 503` + `Retry-After: 1`).
    #[error("{0}")]
    QueueTimeout(String),
    /// Server is shutting down and no longer accepts new inference work (`HTTP 503`).
    #[error("{0}")]
    ServiceUnavailable(String),
}
