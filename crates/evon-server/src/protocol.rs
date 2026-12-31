//! OpenAI-compatible Chat Completions protocol types with first-class native Tool Calling and SSE.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// OpenAI function schema definition passed inside `tools`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    /// Unique tool function name.
    pub name: String,
    /// Natural-language description of what the tool does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema describing accepted parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    /// Whether strict schema adherence is requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Anthropic-compatible explicit prefix-cache breakpoint hint (`<= 4` per request).
///
/// Stripped from rendered tool JSON (`canonical_tool_json`) so declaring or moving a breakpoint
/// never alters prompt tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheControlSpec {
    /// Breakpoint type (`"ephemeral"`).
    #[serde(default = "default_ephemeral_type")]
    pub r#type: String,
    /// Optional visibility scope (`"public"` or `"tenant"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Optional target Oracle SGA tier (`"keep"` or `"default"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

fn default_ephemeral_type() -> String {
    "ephemeral".to_string()
}

/// OpenAI tool wrapper (`{"type": "function", "function": {...}}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool type (typically `"function"`).
    pub r#type: String,
    /// Function schema definition.
    pub function: FunctionDefinition,
    /// Optional explicit prefix-cache breakpoint (never serialized into rendered `<tools>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControlSpec>,
}

/// Named tool selector used in [`ToolChoice::Named`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedFunction {
    /// Required function name.
    pub name: String,
}

/// OpenAI `tool_choice` directive (`"auto"`, `"none"`, `"required"`, or a named function).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    /// String mode (`"auto"`, `"none"`, `"required"`).
    Mode(String),
    /// Forced specific function call.
    Named {
        /// Tool type (`"function"`).
        r#type: String,
        /// Target function name.
        function: NamedFunction,
    },
}

impl ToolChoice {
    /// Returns `true` when tool calling is explicitly disabled (`"none"`).
    #[must_use]
    pub fn is_none_mode(&self) -> bool {
        matches!(self, Self::Mode(m) if m == "none")
    }

    /// Returns the forced function name when [`Self::Named`] is set.
    #[must_use]
    pub fn forced_name(&self) -> Option<&str> {
        match self {
            Self::Named { function, .. } => Some(&function.name),
            Self::Mode(_) => None,
        }
    }
}

/// Invoked function name and JSON-encoded arguments string.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    /// Tool function name.
    pub name: String,
    /// JSON-serialized arguments object.
    pub arguments: String,
}

/// Structured assistant tool call object matching OpenAI's schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Correlation ID referenced by subsequent `role: "tool"` messages.
    pub id: String,
    /// Tool type (`"function"`).
    pub r#type: String,
    /// Function name and serialized arguments.
    pub function: FunctionCall,
}

/// OpenAI multimodal `image_url` object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrlPart {
    /// Image URI or `data:image/...;base64,...` payload.
    pub url: String,
    /// Optional detail level (`"auto"`, `"low"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Single part inside an OpenAI multimodal `content` array.
///
/// Unknown multimodal variants (e.g., `input_audio`, `video_url`) are preserved losslessly via
/// [`Self::Other`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ContentPart {
    /// Plain text segment (`{"type": "text", "text": "..."}`).
    Text {
        /// Part tag (`"text"`).
        r#type: String,
        /// Segment text.
        text: String,
    },
    /// Image payload (`{"type": "image_url", "image_url": {"url": "..."}}`).
    ImageUrl {
        /// Part tag (`"image_url"`).
        r#type: String,
        /// Image reference or data URI.
        image_url: ImageUrlPart,
    },
    /// Lossless pass-through for `input_audio`, `video_url`, or future multimodal parts.
    Other(Value),
}

impl ContentPart {
    /// Returns `true` if this part carries non-text multimodal data.
    #[must_use]
    pub fn is_multimodal(&self) -> bool {
        !matches!(self, Self::Text { .. })
    }
}

/// OpenAI message content accepting either a plain string or multimodal parts array.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Standard plain-text message content.
    Text(String),
    /// Multimodal array of text, image, audio, or video parts.
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Returns the inner string if this content is plain text.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Parts(_) => None,
        }
    }

    /// Joins text parts for mock responses and diagnostics without discarding non-text parts.
    #[must_use]
    pub fn as_text_joined(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    /// Returns `true` if any part contains non-text multimodal content.
    #[must_use]
    pub fn has_multimodal_parts(&self) -> bool {
        match self {
            Self::Text(_) => false,
            Self::Parts(parts) => parts.iter().any(ContentPart::is_multimodal),
        }
    }
}

/// OpenAI-compatible chat message supporting text, multimodal parts, reasoning traces, and tool calls/results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionMessage {
    /// Role (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Text or multimodal content (nullable when assistant emits pure `tool_calls`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    /// Extracted `<think>` reasoning trace (DeepSeek / Qwen4 format).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Structured tool calls emitted by the assistant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Correlation ID when `role == "tool"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional sender/tool name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional explicit prefix-cache breakpoint on this message boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControlSpec>,
}

/// OpenAI-compatible `/v1/chat/completions` request payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// Model alias.
    pub model: String,
    /// Conversation history.
    pub messages: Vec<CompletionMessage>,
    /// Declared tools available for native tool calling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool selection policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Optional Manus "Mask, Don't Remove" allowed tool-name subset enforced at decode time
    /// without mutating the cached `<tools>` prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// Allow multiple tool calls in a single assistant turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Enable SSE streaming response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Additional streaming options (e.g., `{"include_usage": true}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<Value>,
    /// Sampling temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Top-k sampling cutoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Maximum generated output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    /// Presence penalty (enforced to `0.0` in coding mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Top-level reasoning effort (`"off"`, `"none"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// OpenAI alias for `max_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<usize>,
    /// Extra chat template toggles (e.g., `{"enable_thinking": false}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Value>,
    /// Optional end-user identifier for usage attribution and cache isolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Optional prefix-cache routing key (scoped per tenant key/user before forwarding).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Optional structured output format (`{"type":"text"|"json_object"|"json_schema",...}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    /// Optional stop sequence (string or array of strings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Value>,
    /// Internal flag populated from `X-EvonInfer-Fit-Output: 1` header.
    #[serde(skip)]
    pub fit_output_to_context: bool,
    /// Internal server-assigned correlation ID (`evon-<seq>`).
    #[serde(skip)]
    pub request_id: Option<String>,
    /// Internal opt-in flag populated from `X-Evon-Diagnostics: 1` header.
    #[serde(skip)]
    pub record_provenance: bool,
    /// Internal flag populated from `X-Evon-Decode-Mode: target_only` header.
    #[serde(skip)]
    pub force_target_only: bool,
}

/// Opt-in, authenticated, prompt-free per-request decode provenance (`evonwork-v1`).
///
/// Unavailable or unsupported observations are encoded explicitly as `null` plus a status
/// field so they remain distinct from `0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestProvenance {
    /// Engine request correlation ID matching the `x-request-id` HTTP response header.
    pub request_id: String,
    /// Active decode mode (`"target_only"`, `"target_plus_mtp"`, or `"unavailable"`).
    pub decode_mode: String,
    /// Total prompt tokens processed.
    pub prompt_tokens: usize,
    /// Leading prompt tokens served from prefix cache.
    pub cached_prompt_tokens: usize,
    /// Total generated completion tokens.
    pub completion_tokens: usize,
    /// Draft tokens proposed by built-in `blk.40` MTP (`null` if backend does not report).
    pub speculative_proposed: Option<usize>,
    /// Draft tokens proposed by built-in `blk.40` MTP (alias of `speculative_proposed`).
    pub speculative_drafted: Option<usize>,
    /// Draft tokens accepted from built-in `blk.40` MTP (`null` if backend does not report).
    pub speculative_accepted: Option<usize>,
    /// Lookup/n-gram speculative accepted count (`null` because lookup speculation is unsupported).
    pub lookup_accepted: Option<usize>,
    /// Explicit status for `lookup_accepted` (`"unsupported"`).
    pub lookup_status: String,
    /// Explicit status for `expert_path` (`"unavailable_gpu_resident"` on Metal).
    pub expert_routing_status: String,
    /// Ordered MoE expert IDs (`null` when GPU-resident without host readback).
    pub expert_path: Option<Vec<Vec<u32>>>,
    /// Bounded ordered per-token decode sources (`"target"`, `"draft"`, or `"forced"`).
    pub ordered_sources: Vec<String>,
    /// Whether `ordered_sources` / `token_path` was truncated at the server bound (`256` tokens).
    pub sources_truncated: bool,
    /// Total completion token count corresponding to `ordered_sources`.
    pub sources_total: usize,
    /// Compact `EvonWork`-compatible provenance string (`"T"` target, `"D"` draft, `"F"` forced).
    pub token_path: String,
    /// Configured `blk.40` MTP draft width (`null` if unavailable).
    pub mtp_draft_k: Option<usize>,
    /// Whether AIMD adaptive MTP width was enabled (`null` if unavailable).
    pub adaptive_mtp: Option<bool>,
    /// Final OpenAI finish reason (`"stop"`, `"length"`, `"tool_calls"`).
    pub finish_reason: String,
    /// Time to first token in milliseconds (`null` if unavailable).
    pub ttft_ms: Option<f64>,
    /// Decode phase wall-clock duration in milliseconds (`null` if unavailable).
    pub decode_ms: Option<f64>,
    /// Decode throughput in tokens per second (`null` if unavailable).
    pub decode_tok_s: Option<f64>,
    /// Cache tier that served the prefix hit (`"L1_SLOT"`, `"L2_HOT_RAM"`, `"SGA_KEEP"`, `"SGA_DEFAULT"`, `"PGA"`, `"MISS"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_hit_tier: Option<String>,
    /// First token index where prompt diverged from nearest `SGA_KEEP`/`SGA_DEFAULT` entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverged_at_token: Option<usize>,
    /// Nearest visible `SGA_KEEP`/`SGA_DEFAULT` candidate ID/label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_candidate_id: Option<String>,
}

/// Prompt prefix-cache breakdown matching OpenAI's `usage.prompt_tokens_details`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    /// Leading prompt tokens served from prefix cache instead of recomputed.
    pub cached_tokens: usize,
}

/// Token usage counts reported by OpenAI-compatible backends.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Completion token count.
    pub completion_tokens: usize,
    /// Sum of prompt and completion tokens.
    pub total_tokens: usize,
    /// Optional prompt-cache reuse details.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

/// Single completion choice returned to clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    /// Choice index.
    pub index: usize,
    /// Generated assistant message.
    pub message: CompletionMessage,
    /// Stop reason (`stop`, `length`, `tool_calls`).
    pub finish_reason: String,
}

/// OpenAI-compatible `/v1/chat/completions` response payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique response ID.
    pub id: String,
    /// Object type (`chat.completion`).
    pub object: String,
    /// Model alias.
    pub model: String,
    /// Completion choices.
    pub choices: Vec<CompletionChoice>,
    /// Optional token usage summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Incremental function call delta in SSE streaming mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCallDelta {
    /// Tool function name (emitted in first delta chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Partial JSON arguments fragment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// Incremental tool call delta in SSE streaming mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    /// Zero-based tool call index within the turn.
    pub index: usize,
    /// Correlation ID (emitted in first delta chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Tool type (`"function"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    /// Incremental function name/arguments delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

/// Assistant message delta in an SSE chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatDelta {
    /// Role (emitted in opening chunk).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Visible text delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning trace delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Incremental tool call deltas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// Single choice inside an SSE streaming chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    /// Choice index.
    pub index: usize,
    /// Incremental delta.
    pub delta: ChatDelta,
    /// Stop reason on final chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// OpenAI SSE chunk payload (`chat.completion.chunk`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Response ID matching the stream.
    pub id: String,
    /// Object type (`chat.completion.chunk`).
    pub object: String,
    /// Model alias.
    pub model: String,
    /// Chunk choices.
    pub choices: Vec<ChunkChoice>,
    /// Optional final usage chunk emitted when `stream_options.include_usage == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Declarative request payload for `POST /v1/ttft/warmup`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtftWarmupRequest {
    /// Stable cartridge identifier.
    pub id: String,
    /// Optional reasoning effort (`"off"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional OpenAI tool definitions rendered into `<tools>...</tools>`.
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    /// Optional leading system/prefix messages.
    #[serde(default)]
    pub messages: Vec<CompletionMessage>,
    /// Optional pre-rendered raw prompt text (overrides `messages`/`tools` if non-empty).
    #[serde(default)]
    pub raw_prompt: Option<String>,
    /// Keep final message open (omit trailing `<|im_end|>\n`) for dynamic trailing suffixes.
    #[serde(default)]
    pub open_last_message: bool,
    /// Optional scope (`"public"` or `"tenant"`).
    #[serde(default)]
    pub scope: Option<String>,
    /// Optional target Oracle SGA tier (`"keep"` or `"default"`).
    #[serde(default)]
    pub tier: Option<String>,
}

/// Status response returned by `GET /v1/ttft/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtftStatusResponse {
    /// Whether the TTFT acceleration framework is enabled.
    pub enabled: bool,
    /// Registered adapter identifiers (Phase 1: `pi-agent`, `deepseek-harness`, `evonwork`).
    pub registered_adapters: Vec<String>,
    /// Number of configured startup cartridges.
    pub configured_cartridges: usize,
    /// Number of indexed `.evonsnap` v2 files on NVMe SSD.
    pub nvme_entries: usize,
    /// Number of pinned startup cartridges ready for `< 2 s` Turn-1 TTFT.
    pub pinned_cartridges: usize,
    /// Total SSD bytes currently occupied by `.evonsnap` files.
    pub nvme_bytes: u64,
    /// Configured SSD pool ceiling in bytes (`20 GiB` default).
    pub max_ssd_bytes: u64,
    /// Total cache hits served since process start.
    pub cache_hits_total: u64,
    /// Total prompt tokens reused since process start.
    pub cached_tokens_total: u64,
    /// Total requests matched by each registered adapter.
    pub adapter_hits: std::collections::BTreeMap<String, u64>,
    /// Startup preset warmup duration in milliseconds (separated from runtime `/v1/ttft/warmup`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup_warmup_ms: Option<f64>,
    /// Effective concurrent conversation slots (`Issue #42`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_slots: Option<usize>,
    /// Maximum supported concurrent conversation slots on this host/budget (`Issue #42`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_supported_slots: Option<usize>,
    /// Whether mandatory pinned startup cartridges are warmed and ready (`Issue #42`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_ready: Option<bool>,
    /// Whether multi-slot prefix warmup + isolation is supported on this host (`Issue #42`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multislot_prefix_warmup_supported: Option<bool>,
    /// Active slot isolation mode (`Issue #42`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_isolation_mode: Option<String>,
    /// Policy schema version (`"evonwork-policy-v1"`, `Issue #43`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_schema_version: Option<String>,
    /// Effective validated memory & cache policy (`Issue #43`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<crate::policy::EffectiveMemoryPolicy>,
    /// Dynamic TTFT pack schema version (`"evonwork-ttft-packs-v1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack_schema_version: Option<String>,
    /// Stable list of configured built-in & file-loaded cartridge IDs (e.g. `evonwork-desktop-standard-40-low`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cartridge_ids: Vec<String>,
    /// Verified fixture SHA-256 digests keyed by cartridge ID (for drift detection by clients).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub cartridge_fixture_sha256: std::collections::BTreeMap<String, String>,
    /// Oracle 4-zone SGA/PGA entry and byte breakdown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sga_tiers: Option<evon_kv::SgaTierStats>,
}

/// Non-blocking snapshot of live Metal, KV, recurrent, and prefix memory (`Issue #41`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveDiagnosticsSnapshot {
    /// Sample timestamp in Unix epoch milliseconds.
    pub sample_ts_ms: u64,
    /// Monotonic worker generation incremented on every worker spawn/restart.
    pub worker_generation: u64,
    /// Opaque random hex worker identity (no paths/PIDs/secrets).
    pub worker_id: String,
    /// Whether values come from live native Metal instrumentation.
    pub native_live: bool,
    /// Live `MTLDevice::currentAllocatedSize()` in bytes.
    pub metal_allocated_bytes: Option<u64>,
    /// `MTLDevice::recommendedMaxWorkingSetSize()` in bytes.
    pub metal_recommended_max_working_set_bytes: Option<u64>,
    /// `MTLDevice::maxBufferLength()` in bytes.
    pub metal_max_buffer_length_bytes: Option<u64>,
    /// Whether host uses unified memory.
    pub has_unified_memory: Option<bool>,
    /// Sum of engine-allocated `MTLBuffer`s (KV + recurrent + scratch).
    pub metal_engine_buffers_bytes: Option<u64>,
    /// Zero-copy mmap Shard 1 weight bytes.
    pub mapped_weights_bytes: Option<u64>,
    /// Allocated KV + recurrent GPU buffers.
    pub kv_allocated_bytes: Option<u64>,
    /// Allocated QSA + MTP KV + pooled indexer bytes.
    pub qsa_mtp_kv_allocated_bytes: Option<u64>,
    /// Allocated recurrent state bytes.
    pub recurrent_allocated_bytes: Option<u64>,
    /// Live valid KV + active recurrent bytes (`0` when idle/reset).
    pub kv_valid_bytes: Option<u64>,
    /// Live valid tokens resident across active slots.
    pub kv_valid_tokens: Option<usize>,
    /// Number of slots holding live sequence state.
    pub resident_slots: Option<usize>,
    /// Number of slots currently executing a request.
    pub active_generating_slots: Option<usize>,
    /// Maximum slots allocated by this worker.
    pub max_slots: usize,
    /// Hot in-RAM prefix cache bytes currently occupied.
    pub prefix_hot_used_bytes: Option<u64>,
    /// Hot in-RAM prefix cache capacity in bytes.
    pub prefix_hot_budget_bytes: Option<u64>,
    /// Bounded Engram/PLE flat-slab LRU bytes (`64 MiB`).
    pub ple_lru_slab_bytes: Option<u64>,
    /// Disk-backed `EVONSNAP` v2 bytes currently indexed.
    pub prefix_disk_used_bytes: u64,
    /// Configured SSD ceiling in bytes.
    pub prefix_disk_budget_bytes: u64,
    /// Number of indexed `.evonsnap` files.
    pub nvme_entries: usize,
    /// Number of pinned startup cartridges.
    pub pinned_cartridges: usize,
    /// Whether engine uses paged multi-slot KV pool.
    pub paged_kv_mode: bool,
    /// Oracle 4-zone SGA/PGA breakdown (`Keep`, `Default`, `Recycle`, `Pga`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sga_tiers: Option<evon_kv::SgaTierStats>,
}
