//! `axum` HTTP route handlers, concurrency/queue gating, multi-user auth, and integration tests.

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, BodyDataStream, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use evon_core::MemoryBudget;
use evon_sampler::{
    CircuitDecision, CodingAgentSamplingPreset, StructuredOutputSpec, ToolCallCircuitBreaker,
    MAX_ENUM_VALUES, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES, MAX_SCHEMA_SPEC_BYTES,
};
use futures_util::Stream;
use serde_json::{json, Value};

use crate::auth::{scoped_cache_key, AuthError, CreateKeyRequest, KeySlotGuard, KeyStore};
use crate::backend::InferenceBackend;
use crate::memory::read_process_memory;
use crate::policy::{
    compute_recommendation_key, EffectiveMemoryPolicy, ExecutionPlanSelection,
    DIAGNOSTICS_SCHEMA_VERSION,
};
use crate::protocol::{
    ChatCompletionRequest, ChatCompletionResponse, MessageContent, TtftWarmupRequest,
};
use crate::queue::{ExecutionPermit, QueueError, QueuePriority, RequestScheduler};
use crate::ttft::{CartridgeSpec, TtftFramework};
use crate::ServerError;

/// Optional query parameters for `GET /v1/execution-plans`.
#[derive(Debug, Default, serde::Deserialize)]
pub struct ExecutionPlansQuery {
    /// Optional workload key (`default`, `agent-tools`, `long-iteration`, `cold-32k`, `bfcl-v4`, or custom).
    pub workload: Option<String>,
}

/// Atomic Prometheus counters tracking native tool-call reliability, multimodal traffic, and guardrails.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    /// Total valid structured tool calls returned by the server.
    pub tool_calls_total: AtomicU64,
    /// Total malformed/schema-invalid tool calls rejected by the server.
    pub tool_call_parse_errors_total: AtomicU64,
    /// Total consecutive byte-identical tool-call loops intercepted by the circuit breaker.
    pub tool_circuit_breaker_trips_total: AtomicU64,
    /// Total requests carrying non-text multimodal parts (`image_url`, `input_audio`, `video_url`).
    pub multimodal_requests_total: AtomicU64,
    /// Monotonic request ID sequence counter.
    pub request_seq: AtomicU64,
}

/// Shared application state injected into every HTTP handler.
#[derive(Clone)]
pub struct AppState {
    /// Active inference backend.
    pub backend: Arc<dyn InferenceBackend>,
    /// Hard 12.0 GiB physical-memory budget configuration.
    pub budget: MemoryBudget,
    /// Active model shard size in bytes (for active-core reporting).
    pub active_shard_bytes: u64,
    /// Optional path to a Qwen4 multimodal projector (`mmproj`) shard.
    pub mmproj_path: Option<String>,
    /// Enforce `presence_penalty == 0.0` for coding-agent safety.
    pub enforce_coding_preset: bool,
    /// Prometheus tool-call & guardrail metrics.
    pub metrics: Arc<ServerMetrics>,
    /// Bounded concurrency & 2:1 tool-followup priority scheduler.
    pub scheduler: Arc<RequestScheduler>,
    /// Multi-user / multi-key SHA-256 authentication & quota store.
    pub key_store: Arc<KeyStore>,
    /// Open TTFT acceleration framework (`pi-agent`, `deepseek-harness`, `evonwork`, custom).
    pub ttft: Arc<TtftFramework>,
    /// Validated versioned memory & cache policy (`Issue #43`).
    pub policy: EffectiveMemoryPolicy,
    /// Resolved chip/weights/workload execution plan selection (`Issue #44`).
    pub execution_plan: ExecutionPlanSelection,
}

impl From<AuthError> for ServerError {
    fn from(err: AuthError) -> Self {
        match err {
            AuthError::Unauthorized(m) => Self::Unauthorized(m),
            AuthError::Forbidden(m) => Self::Forbidden(m),
            AuthError::BadRequest(m) => Self::BadRequest(m),
            AuthError::NotFound(m) => Self::NotFound(m),
            AuthError::RateLimited {
                retry_after_secs,
                message,
            } => Self::RateLimited {
                message,
                retry_after_secs,
            },
            AuthError::ConcurrencyLimited(m) => Self::RateLimited {
                message: m,
                retry_after_secs: 1,
            },
            AuthError::Storage(m) => Self::Backend(m),
        }
    }
}

impl From<QueueError> for ServerError {
    fn from(err: QueueError) -> Self {
        match err {
            QueueError::QueueFull => Self::QueueFull(err.to_string()),
            QueueError::Timeout { .. } => Self::QueueTimeout(err.to_string()),
            QueueError::Closed => Self::ServiceUnavailable(err.to_string()),
        }
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, err_type, err_code, retry_after): (
            StatusCode,
            &'static str,
            &'static str,
            Option<u64>,
        ) = match &self {
            Self::Unauthorized(_) => (
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid_api_key",
                None,
            ),
            Self::Forbidden(_) => (StatusCode::FORBIDDEN, "permission_error", "forbidden", None),
            Self::NotFound(_) => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "not_found",
                None,
            ),
            Self::BadRequest(_)
            | Self::ContextLengthExceeded(_)
            | Self::InvalidJsonSchema(_)
            | Self::UnsupportedToolChoice(_) => {
                let code = match self {
                    Self::ContextLengthExceeded(_) => "context_length_exceeded",
                    Self::InvalidJsonSchema(_) => "invalid_json_schema",
                    Self::UnsupportedToolChoice(_) => "unsupported_tool_choice",
                    _ => "bad_request",
                };
                (StatusCode::BAD_REQUEST, "invalid_request_error", code, None)
            }
            Self::StructuredOutputInvalid(_) => (
                StatusCode::BAD_GATEWAY,
                "server_error",
                "structured_output_invalid",
                None,
            ),
            Self::QueueFull(_) => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "queue_full",
                Some(1),
            ),
            Self::RateLimited {
                retry_after_secs, ..
            } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "rate_limit_exceeded",
                Some(*retry_after_secs),
            ),
            Self::QueueTimeout(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "queue_timeout",
                Some(1),
            ),
            Self::ServiceUnavailable(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "queue_closed",
                Some(1),
            ),
            Self::Backend(_) => (
                StatusCode::BAD_GATEWAY,
                "server_error",
                "backend_error",
                None,
            ),
        };
        let mut resp = (
            status,
            Json(json!({
                "error": {
                    "message": self.to_string(),
                    "type": err_type,
                    "code": err_code,
                }
            })),
        )
            .into_response();
        if let Some(secs) = retry_after {
            if let Ok(val) = HeaderValue::from_str(&secs.to_string()) {
                resp.headers_mut().insert("retry-after", val);
            }
        }
        resp
    }
}

/// Safe `Unpin` SSE body wrapper retaining scheduler and per-key RAII permits for the full stream.
struct GuardedBodyStream {
    inner: Pin<Box<BodyDataStream>>,
    _permit: ExecutionPermit,
    _key_slot: Option<KeySlotGuard>,
}

impl Stream for GuardedBodyStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

/// Builds the complete `axum` router.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/nano/diagnostics", get(nano_diagnostics))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model_by_id))
        .route("/v1/weights/manifest", get(weights_manifest))
        .route("/v1/requests/{id}/provenance", get(request_provenance))
        .route("/v1/ttft/status", get(ttft_status))
        .route("/v1/ttft/warmup", post(ttft_warmup))
        .route("/v1/ttft/packs", get(ttft_list_packs))
        .route(
            "/v1/ttft/packs/{id}",
            get(ttft_get_pack)
                .put(ttft_put_pack)
                .delete(ttft_delete_pack),
        )
        .route("/v1/policy", get(memory_policy))
        .route("/v1/execution-plans", get(execution_plans))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/admin/keys", get(admin_list_keys).post(admin_create_key))
        .route("/admin/keys/{id}", delete(admin_revoke_key))
        .route("/admin/usage", get(admin_usage))
        .route("/metrics", get(metrics))
        .with_state(state)
}

fn auth_header(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
}

fn attach_trace_headers(headers: &mut HeaderMap, request_id: &str, wait_ms: u64, key_id: &str) {
    if let Ok(v) = HeaderValue::from_str(request_id) {
        headers.insert("x-request-id", v);
    }
    if let Ok(v) = HeaderValue::from_str(&wait_ms.to_string()) {
        headers.insert("x-evon-queue-wait-ms", v);
    }
    if let Ok(v) = HeaderValue::from_str(key_id) {
        headers.insert("x-evon-key-id", v);
    }
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let sched = state.scheduler.stats();
    let wm = crate::weights_manifest::WeightsManifest::embedded();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "lts": true,
        "release_channel": "lts",
        "contract_version": "evonwork-v1",
        "backend": state.backend.name(),
        "model": state.backend.model_alias(),
        "active_core_limit_gib": state.budget.max_active_core_gib,
        "policy_schema_version": state.policy.policy_schema_version,
        "execution_plan": {
            "schema_version": state.execution_plan.schema_version,
            "requested_plan_id": state.execution_plan.requested_plan_id,
            "effective_plan_id": state.execution_plan.effective_plan_id,
            "fallback_applied": state.execution_plan.fallback_applied,
        },
        "native_tool_calling": true,
        "multimodal_protocol": true,
        "mmproj_configured": state.mmproj_path.is_some(),
        "auth_enabled": state.key_store.auth_enabled(),
        "active_keys": state.key_store.active_key_count(),
        "structured_output": {
            "enabled": true,
            "json_object": true,
            "json_schema": true,
            "strict_only": true,
            "constrained_decoding": true,
            "independent_verifier": true,
            "supported_types": ["object", "array", "string", "integer", "number", "boolean", "null"],
            "max_depth": MAX_SCHEMA_DEPTH,
            "max_nodes": MAX_SCHEMA_NODES,
            "max_spec_bytes": MAX_SCHEMA_SPEC_BYTES,
            "max_enum_values": MAX_ENUM_VALUES,
        },
        "weights_manifest": {
            "package_id": wm.package_id,
            "display_name": wm.display_name,
            "reader": wm.reader,
            "revision": wm.revision,
            "manifest_sha256": crate::weights_manifest::WeightsManifest::embedded_sha256(),
            "endpoint": "/v1/weights/manifest",
        },
        "request_provenance": {
            "enabled": true,
            "endpoint": "/v1/requests/{id}/provenance",
            "header": "X-Evon-Diagnostics: 1",
            "decode_mode_header": "X-Evon-Decode-Mode: target_only | auto",
            "decode_modes": ["target_only", "target_plus_mtp"],
            "expert_routing": "unavailable_gpu_resident",
            "lookup_speculative": "unsupported",
        },
        "concurrency": {
            "max_concurrent": sched.max_concurrent,
            "max_queue_depth": sched.max_queue_depth,
            "active": sched.active,
            "queued": sched.queued,
        },
    }))
}

async fn weights_manifest(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let val: Value = serde_json::from_str(crate::weights_manifest::EMBEDDED_WEIGHTS_MANIFEST_JSON)
        .map_err(|e| ServerError::Backend(e.to_string()))?;
    Ok(Json(val))
}

async fn request_provenance(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let prov = state
        .backend
        .request_provenance(&id)
        .ok_or_else(|| ServerError::NotFound(format!("provenance for request '{id}' not found")))?;
    Ok(Json(
        serde_json::to_value(prov).map_err(|e| ServerError::Backend(e.to_string()))?,
    ))
}

async fn nano_diagnostics(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let live = state.backend.live_diagnostics().await;
    let (nvme_entries, pinned, nvme_bytes, max_ssd_bytes) = if let Some(ref d) = live {
        (
            d.nvme_entries,
            d.pinned_cartridges,
            d.prefix_disk_used_bytes,
            d.prefix_disk_budget_bytes,
        )
    } else {
        state.backend.prefix_cache_stats().await
    };
    let (fallback_gen, fallback_id) = state.backend.worker_identity();
    let ctx = state.backend.max_ctx();
    let sample_ts_ms = live.as_ref().map_or_else(
        || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64)
        },
        |d| d.sample_ts_ms,
    );
    let worker_generation = live.as_ref().map_or(fallback_gen, |d| d.worker_generation);
    let worker_id = live
        .as_ref()
        .map_or_else(|| fallback_id.clone(), |d| d.worker_id.clone());
    let native_live = live.as_ref().is_some_and(|d| d.native_live);
    let metal_alloc = live.as_ref().and_then(|d| d.metal_allocated_bytes);
    let metal_rec = live
        .as_ref()
        .and_then(|d| d.metal_recommended_max_working_set_bytes);
    let kv_alloc = live.as_ref().and_then(|d| d.kv_allocated_bytes);
    let kv_valid = live.as_ref().and_then(|d| d.kv_valid_bytes);
    let resident_slots = live.as_ref().and_then(|d| d.resident_slots);
    let active_gen_slots = live.as_ref().and_then(|d| d.active_generating_slots);
    let hot_used = live.as_ref().and_then(|d| d.prefix_hot_used_bytes);
    let hot_budget = live.as_ref().and_then(|d| d.prefix_hot_budget_bytes);
    let max_slots = live
        .as_ref()
        .map_or(state.policy.effective_slots, |d| d.max_slots);
    let disk_used = live
        .as_ref()
        .map_or(nvme_bytes, |d| d.prefix_disk_used_bytes);
    let disk_budget = live
        .as_ref()
        .map_or(max_ssd_bytes, |d| d.prefix_disk_budget_bytes);
    let live_nvme_entries = live.as_ref().map_or(nvme_entries, |d| d.nvme_entries);
    let live_pinned = live.as_ref().map_or(pinned, |d| d.pinned_cartridges);

    Ok(Json(json!({
        "diagnostics_schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "policy_schema_version": state.policy.policy_schema_version,
        "execution_plan_id": state.execution_plan.effective_plan_id,
        "worker_generation": worker_generation,
        "worker_id": worker_id,
        "model": state.backend.model_alias(),
        "context": ctx,
        "engine_profile": {
            "context": ctx,
            "max_tokens": 4096.min(ctx.saturating_sub(1)),
            "disk_backed": state.backend.disk_backed(),
            "backend": state.backend.name(),
            "max_slots": max_slots,
            "paged_kv_mode": live.as_ref().is_some_and(|d| d.paged_kv_mode),
        },
        "agent_prefix": {
            "enabled": live_nvme_entries > 0 || disk_budget > 0,
            "nvme_entries": live_nvme_entries,
            "pinned_cartridges": live_pinned,
            "nvme_bytes": disk_used,
            "max_ssd_bytes": disk_budget,
        },
        // EvonWork views.js flat live native memory snapshot (#41).
        "native": {
            "native_live": native_live,
            "metal_allocated_bytes": metal_alloc,
            "metal_recommended_bytes": metal_rec,
            "metal_max_buffer_length_bytes": live.as_ref().and_then(|d| d.metal_max_buffer_length_bytes),
            "has_unified_memory": live.as_ref().and_then(|d| d.has_unified_memory),
            "metal_engine_buffers_bytes": live.as_ref().and_then(|d| d.metal_engine_buffers_bytes),
            "mapped_weights_bytes": live.as_ref().and_then(|d| d.mapped_weights_bytes),
            "kv_allocated_bytes": kv_alloc,
            "qsa_mtp_kv_allocated_bytes": live.as_ref().and_then(|d| d.qsa_mtp_kv_allocated_bytes),
            "recurrent_allocated_bytes": live.as_ref().and_then(|d| d.recurrent_allocated_bytes),
            "kv_valid_bytes": kv_valid,
            "kv_valid_tokens": live.as_ref().and_then(|d| d.kv_valid_tokens),
            "resident_slots": resident_slots,
            "active_generating_slots": active_gen_slots,
            "sampled_at": sample_ts_ms,
            "prefix_storage_bytes": hot_used,
            "prefix_budget_bytes": hot_budget,
            "ple_lru_slab_bytes": live.as_ref().and_then(|d| d.ple_lru_slab_bytes),
            "prefix_disk_bytes": disk_used,
            "prefix_disk_limit": disk_budget,
            "parked_ring_bytes": 0u64,
            "admission_capacity": max_slots,
        },
        "availability": {
            "live_metal": if native_live { "live" } else { "unavailable_non_native_backend" },
            "kv_valid": if kv_valid.is_some() { "live" } else { "unavailable_non_native_backend" },
            "hot_prefix_ram": if max_slots > 1 {
                "shared_paged_kv_pool"
            } else if state.policy.hot_ram_budget_bytes > 0 {
                "sga_hot_ram_pool"
            } else {
                "disabled_disk_backed"
            },
            "resident_slots": if resident_slots.is_some() { "live" } else { "unavailable_non_native_backend" },
            "active_generating_slots": if active_gen_slots.is_some() { "live" } else { "unavailable_non_native_backend" },
        },
        "pack_schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
        "cartridge_ids": state.ttft.startup_cartridges_all().into_iter().map(|c| c.id).collect::<Vec<_>>(),
        "sga_tiers": live.as_ref().and_then(|d| d.sga_tiers.clone()),
        "memory_overlaps": {
            "metal_allocated_includes_engine_buffers": true,
            "mapped_weights_is_zero_copy_mmap": true,
            "kv_allocated_includes_qsa_mtp_and_recurrent": true,
            "ple_lru_slab_is_bounded_host_ram": true,
            "prefix_disk_bytes_is_nvme_not_ram": true,
        },
        "policy": state.policy,
    })))
}

async fn memory_policy(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    Ok(Json(
        serde_json::to_value(&state.policy).map_err(|e| ServerError::Backend(e.to_string()))?,
    ))
}

async fn execution_plans(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ExecutionPlansQuery>,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let mut sel = state.execution_plan.clone();
    if let Some(wl) = query
        .workload
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sel.workload = wl.to_string();
        sel.key_components.workload = wl.to_string();
        sel.recommendation_key = compute_recommendation_key(&sel.key_components);
    }
    Ok(Json(
        serde_json::to_value(&sel).map_err(|e| ServerError::Backend(e.to_string()))?,
    ))
}

async fn models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let ctx = state.backend.max_ctx();
    Ok(Json(json!({
        "object": "list",
        "data": [{
            "id": state.backend.model_alias(),
            "object": "model",
            "owned_by": "evonmaxinfer",
            "context_length": ctx,
            "max_model_len": ctx,
        }],
    })))
}

async fn model_by_id(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let alias = state.backend.model_alias();
    if id != alias && id != "qwen4-35b-a3b" {
        return Err(ServerError::NotFound(format!("model '{id}' not found")));
    }
    let ctx = state.backend.max_ctx();
    Ok(Json(json!({
        "id": alias,
        "object": "model",
        "owned_by": "evonmaxinfer",
        "context_length": ctx,
        "max_model_len": ctx,
    })))
}

async fn ttft_status(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let live = state.backend.live_diagnostics().await;
    let (nvme_entries, pinned, nvme_bytes, max_ssd_bytes) =
        state.backend.prefix_cache_stats().await;
    let mut snap = state.ttft.status_snapshot_with_policy(
        nvme_entries,
        pinned,
        nvme_bytes,
        max_ssd_bytes,
        &state.policy,
    );
    snap.sga_tiers = live.and_then(|d| d.sga_tiers);
    Ok(Json(
        serde_json::to_value(snap).map_err(|e| ServerError::Backend(e.to_string()))?,
    ))
}

async fn ttft_warmup(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<TtftWarmupRequest>,
) -> Result<Json<Value>, ServerError> {
    let caller = state.key_store.authenticate(auth_header(&headers))?;
    let id = req.id.clone();
    let req_scope = req.scope.clone();
    let req_tier = req.tier.clone();
    let spec = CartridgeSpec::from_warmup_request(req);
    let effective_scope = if caller.role == crate::auth::KeyRole::User {
        scoped_cache_key(&caller, None, req_scope.as_deref().or(Some(&id)))
    } else if req_scope.as_deref() == Some("tenant") {
        scoped_cache_key(&caller, None, Some(&id))
    } else {
        None
    };
    let tier = req_tier
        .as_deref()
        .map(evon_kv::SgaTier::from_label)
        .unwrap_or(evon_kv::SgaTier::Keep);
    let (cached_tokens, source, elapsed_ms, file_bytes, _preempted) = state
        .backend
        .warmup_pack(spec, effective_scope, tier, id.clone(), 1, false)
        .await?;
    Ok(Json(json!({
        "id": id,
        "cached_tokens": cached_tokens,
        "source": source,
        "elapsed_ms": elapsed_ms,
        "file_bytes": file_bytes,
    })))
}

async fn ttft_list_packs(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let packs = state.ttft.packs().list();
    Ok(Json(json!({
        "schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
        "packs": packs,
    })))
}

async fn ttft_get_pack(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let rec = state
        .ttft
        .packs()
        .get(&id)
        .ok_or_else(|| ServerError::NotFound(format!("ttft pack '{id}' not found")))?;
    Ok(Json(
        serde_json::to_value(rec).map_err(|e| ServerError::Backend(e.to_string()))?,
    ))
}

async fn ttft_put_pack(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<crate::ttft_packs::TtftPackPutRequest>,
) -> Result<Response, ServerError> {
    let caller = state.key_store.authenticate(auth_header(&headers))?;
    if !crate::ttft_packs::is_valid_pack_id(&id) {
        return Err(ServerError::BadRequest(format!("invalid pack id '{id}'")));
    }
    let has_script = req.normalizer_rhai.is_some();
    let compiled_script = if let Some(ref src) = req.normalizer_rhai {
        let _admin = state.key_store.require_admin(auth_header(&headers))?;
        Some(
            crate::ttft_script::TtftNormalizerScript::compile(&id, src)
                .map_err(|e| ServerError::BadRequest(format!("invalid normalizer_rhai: {e}")))?,
        )
    } else {
        None
    };

    let want_public = caller.role != crate::auth::KeyRole::User
        && req.scope.as_deref().unwrap_or("public") == "public";
    let scope_label = if want_public {
        "public".to_string()
    } else {
        scoped_cache_key(&caller, None, Some(&id)).unwrap_or_else(|| format!("tenant:{id}"))
    };
    let effective_scope = (!want_public).then(|| scope_label.clone());
    let tier = match req.tier.as_deref() {
        Some(t) => evon_kv::SgaTier::from_label(t),
        None if want_public => evon_kv::SgaTier::Keep,
        None => evon_kv::SgaTier::Pga,
    };
    let spec = CartridgeSpec {
        id: id.clone(),
        adapter_id: "pack".to_string(),
        reasoning_effort: req.reasoning_effort.unwrap_or_else(|| "low".to_string()),
        open_last_message: req.open_last_message,
        tools: req.tools,
        messages: req.messages,
        raw_prompt: req.raw_prompt,
    };
    let rendered = spec.render_prompt();
    if want_public
        && !req.allow_local_paths
        && crate::ttft_packs::contains_private_home_path(&rendered)
    {
        return Err(ServerError::BadRequest(
            "public pack prompt contains private local home path (/Users/, /home/, or C:\\Users\\); set scope=\"tenant\" or allow_local_paths=true".into(),
        ));
    }
    let (prompt_sha256, l0_tools_sha256) = crate::ttft_packs::pack_digests(&spec);
    if let Some(script) = compiled_script {
        state.ttft.packs().upsert_script(script);
    }

    if let Some(existing) = state
        .ttft
        .packs()
        .find_warm_match(&id, &prompt_sha256, &scope_label)
    {
        return Ok((
            StatusCode::OK,
            Json(json!({
                "schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
                "source": "already_warm",
                "pack": existing,
            })),
        )
            .into_response());
    }

    let rec = state.ttft.packs().begin_put(
        &id,
        "pack",
        &scope_label,
        tier.as_str(),
        prompt_sha256,
        l0_tools_sha256,
        has_script,
    );
    let generation = rec.generation;
    let is_bg = req.mode.eq_ignore_ascii_case("background");

    if is_bg {
        let backend = Arc::clone(&state.backend);
        let packs = state.ttft.packs();
        let pid = id.clone();
        tokio::spawn(async move {
            match backend
                .warmup_pack(spec, effective_scope, tier, pid.clone(), generation, true)
                .await
            {
                Ok((cached_tokens, src, elapsed_ms, _bytes, preempted)) => {
                    let st = if preempted { "preempted" } else { "ready" };
                    let _ = packs.finish_put(&pid, st, cached_tokens, &src, elapsed_ms, None);
                }
                Err(e) => {
                    let _ = packs.finish_put(&pid, "failed", 0, "error", 0.0, Some(e.to_string()));
                }
            }
        });
        return Ok((
            StatusCode::ACCEPTED,
            Json(json!({
                "schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
                "source": "background_queued",
                "pack": rec,
            })),
        )
            .into_response());
    }

    match state
        .backend
        .warmup_pack(spec, effective_scope, tier, id.clone(), generation, false)
        .await
    {
        Ok((cached_tokens, src, elapsed_ms, file_bytes, _preempted)) => {
            let done_rec =
                state
                    .ttft
                    .packs()
                    .finish_put(&id, "ready", cached_tokens, &src, elapsed_ms, None);
            Ok((
                StatusCode::OK,
                Json(json!({
                    "schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
                    "source": src,
                    "elapsed_ms": elapsed_ms,
                    "file_bytes": file_bytes,
                    "pack": done_rec,
                })),
            )
                .into_response())
        }
        Err(e) => {
            let _ =
                state
                    .ttft
                    .packs()
                    .finish_put(&id, "failed", 0, "error", 0.0, Some(e.to_string()));
            Err(e)
        }
    }
}

async fn ttft_delete_pack(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Result<Json<Value>, ServerError> {
    let _caller = state.key_store.authenticate(auth_header(&headers))?;
    let purge = q.get("purge").is_some_and(|v| v == "true" || v == "1");
    let removed_entries = state.backend.remove_pack(id.clone(), purge).await;
    if purge {
        state.ttft.packs().remove_script(&id);
    }
    let rec = state
        .ttft
        .packs()
        .delete(&id, purge)
        .ok_or_else(|| ServerError::NotFound(format!("ttft pack '{id}' not found")))?;
    Ok(Json(json!({
        "schema_version": crate::ttft_packs::TTFT_PACK_SCHEMA_VERSION,
        "deleted": purge,
        "recycled": !purge,
        "affected_entries": removed_entries,
        "pack": rec,
    })))
}

async fn admin_list_keys(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _admin = state.key_store.require_admin(auth_header(&headers))?;
    Ok(Json(json!({ "keys": state.key_store.list_keys() })))
}

async fn admin_create_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateKeyRequest>,
) -> Result<(StatusCode, Json<Value>), ServerError> {
    let _admin = state.key_store.require_admin(auth_header(&headers))?;
    let issued = state.key_store.issue_key(req)?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::to_value(issued).map_err(|e| ServerError::Backend(e.to_string()))?),
    ))
}

async fn admin_revoke_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ServerError> {
    let _admin = state.key_store.require_admin(auth_header(&headers))?;
    state.key_store.revoke_key(&id)?;
    Ok(Json(json!({ "revoked": true, "id": id })))
}

async fn admin_usage(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    let _admin = state.key_store.require_admin(auth_header(&headers))?;
    let usage = state.key_store.usage_report();
    let scheduler = state.scheduler.stats();
    Ok(Json(json!({
        "usage": usage,
        "scheduler": scheduler,
    })))
}

fn apply_history_circuit_breaker(
    req: &ChatCompletionRequest,
    resp: &mut ChatCompletionResponse,
    metrics: &ServerMetrics,
) {
    let Some(first_choice) = resp.choices.first_mut() else {
        return;
    };
    let Some(new_calls) = first_choice.message.tool_calls.clone() else {
        return;
    };
    if new_calls.is_empty() {
        return;
    }

    // Reconstruct trailing consecutive assistant tool-call streak statelessly from history.
    let mut breaker = ToolCallCircuitBreaker::new(2);
    for msg in &req.messages {
        if msg.role == "assistant" {
            if let Some(tcs) = &msg.tool_calls {
                for tc in tcs {
                    let args_val: Value =
                        serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
                    let _ = breaker.observe(&tc.function.name, &args_val);
                }
            } else {
                breaker.reset();
            }
        }
    }

    for tc in &new_calls {
        let args_val: Value =
            serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
        if let CircuitDecision::Trip { reminder, .. } =
            breaker.observe(&tc.function.name, &args_val)
        {
            metrics
                .tool_circuit_breaker_trips_total
                .fetch_add(1, Ordering::Relaxed);
            first_choice.message.tool_calls = None;
            first_choice.message.content = Some(MessageContent::Text(reminder));
            first_choice.finish_reason = "stop".into();
            return;
        }
    }

    metrics
        .tool_calls_total
        .fetch_add(new_calls.len() as u64, Ordering::Relaxed);
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Result<Response, ServerError> {
    // 1. Authenticate caller (passes as anonymous when auth is disabled).
    let caller = state.key_store.authenticate(auth_header(&headers))?;

    // 2. Validate coding-agent preset, structured output schema, and tool_choice before admitting.
    if state.enforce_coding_preset {
        let preset = CodingAgentSamplingPreset {
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            ..Default::default()
        };
        preset
            .validate()
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
    }
    let rf_spec = StructuredOutputSpec::from_response_format(req.response_format.as_ref())
        .map_err(|e| ServerError::InvalidJsonSchema(e.to_string()))?;
    if let Some(ref tc) = req.tool_choice {
        match tc {
            crate::protocol::ToolChoice::Mode(m)
                if matches!(m.as_str(), "auto" | "none" | "required") => {}
            crate::protocol::ToolChoice::Mode(m) => {
                return Err(ServerError::UnsupportedToolChoice(format!(
                    "unsupported tool_choice mode '{m}'; expected 'auto', 'none', or 'required'"
                )));
            }
            crate::protocol::ToolChoice::Named { r#type, function } => {
                if r#type != "function" {
                    return Err(ServerError::UnsupportedToolChoice(format!(
                        "unsupported tool_choice.type '{type}'"
                    )));
                }
                let exists = req
                    .tools
                    .as_deref()
                    .is_some_and(|ts| ts.iter().any(|t| t.function.name == function.name));
                if !exists {
                    return Err(ServerError::UnsupportedToolChoice(format!(
                        "tool_choice references undeclared function '{}'",
                        function.name
                    )));
                }
            }
        }
    }
    if rf_spec.is_json() && req.tools.as_deref().is_some_and(|t| !t.is_empty()) {
        let is_none = req
            .tool_choice
            .as_ref()
            .is_some_and(crate::protocol::ToolChoice::is_none_mode);
        if !is_none {
            return Err(ServerError::UnsupportedToolChoice(
                "response_format with tools requires tool_choice: \"none\"".into(),
            ));
        }
    }
    let mut cc_count = 0usize;
    if let Some(ref mut tools) = req.tools {
        for t in tools {
            if let Some(ref mut cc) = t.cache_control {
                cc_count += 1;
                if caller.role == crate::auth::KeyRole::User
                    && cc.scope.as_deref() == Some("public")
                {
                    cc.scope = Some("tenant".to_string());
                }
            }
        }
    }
    for m in &mut req.messages {
        if let Some(ref mut cc) = m.cache_control {
            cc_count += 1;
            if caller.role == crate::auth::KeyRole::User && cc.scope.as_deref() == Some("public") {
                cc.scope = Some("tenant".to_string());
            }
        }
    }
    if cc_count > 4 {
        return Err(ServerError::BadRequest(format!(
            "at most 4 cache_control breakpoints are allowed per request (got {cc_count})"
        )));
    }
    if let Some(ref allow) = req.allowed_tools {
        for name in allow {
            let declared = req
                .tools
                .as_deref()
                .is_some_and(|ts| ts.iter().any(|t| &t.function.name == name));
            if !declared {
                return Err(ServerError::BadRequest(format!(
                    "allowed_tools references undeclared tool '{name}'"
                )));
            }
        }
        if let Some(crate::protocol::ToolChoice::Named { function, .. }) = req.tool_choice.as_ref()
        {
            if !allow.iter().any(|a| a == &function.name) {
                return Err(ServerError::UnsupportedToolChoice(format!(
                    "tool_choice '{}' is excluded by allowed_tools",
                    function.name
                )));
            }
        }
    }
    let force_target_only = match headers
        .get("x-evon-decode-mode")
        .and_then(|v| v.to_str().ok())
    {
        None | Some("auto") => false,
        Some("target_only") => true,
        Some(other) => {
            return Err(ServerError::BadRequest(format!(
                "unsupported x-evon-decode-mode '{other}'; expected 'target_only' or 'auto'"
            )));
        }
    };

    // 3. Enforce per-key RPM and max_inflight quotas.
    let key_slot = state.key_store.acquire_key_quota(&caller)?;

    // 4. Prioritize active agent tool-loop continuations (`role == "tool"`) 2:1 over new prompts.
    let priority = if req.messages.last().is_some_and(|m| m.role == "tool") {
        QueuePriority::ToolFollowup
    } else {
        QueuePriority::Ordinary
    };
    let permit = state.scheduler.acquire(priority).await?;
    let wait_ms = permit.wait_ms();

    // 4.5. Apply EvonWork output-fit directive and TTFT harness canonicalization.
    if headers
        .get("x-evoninfer-fit-output")
        .and_then(|v| v.to_str().ok())
        == Some("1")
    {
        req.fit_output_to_context = true;
    }
    let matched_adapter = state.ttft.preprocess(&mut req);

    // 5. Isolate prompt-cache keys across tenants/users before forwarding to backend.
    req.prompt_cache_key = scoped_cache_key(
        &caller,
        req.user.as_deref(),
        req.prompt_cache_key
            .as_deref()
            .or(Some("__default_session__")),
    );

    if req.messages.iter().any(|m| {
        m.content
            .as_ref()
            .is_some_and(MessageContent::has_multimodal_parts)
    }) {
        state
            .metrics
            .multimodal_requests_total
            .fetch_add(1, Ordering::Relaxed);
    }

    let seq = state.metrics.request_seq.fetch_add(1, Ordering::Relaxed);
    let request_id = format!("evon-{seq}");
    let record_provenance = headers
        .get("x-evon-diagnostics")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    req.request_id = Some(request_id.clone());
    req.record_provenance = record_provenance;
    req.force_target_only = force_target_only;

    if req.stream == Some(true) {
        let body = match state.backend.chat_completion_stream(req).await {
            Ok(b) => b,
            Err(e) => {
                state.key_store.record_usage(&caller.key_id, 0, 0, true);
                return Err(e);
            }
        };
        state.key_store.record_usage(&caller.key_id, 0, 0, false);
        let guarded = GuardedBodyStream {
            inner: Box::pin(body.into_data_stream()),
            _permit: permit,
            _key_slot: key_slot,
        };
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(Body::from_stream(guarded))
            .map_err(|e| ServerError::Backend(e.to_string()))?;
        attach_trace_headers(resp.headers_mut(), &request_id, wait_ms, &caller.key_id);
        if let Some(ad) = matched_adapter {
            if let Ok(v) = HeaderValue::from_str(&ad) {
                resp.headers_mut().insert("x-evon-ttft-adapter", v);
            }
        }
        return Ok(resp);
    }

    let mut resp = match state.backend.chat_completion(req.clone()).await {
        Ok(r) => r,
        Err(e) => {
            if e.to_string().contains("tool parse") || e.to_string().contains("tool schema") {
                state
                    .metrics
                    .tool_call_parse_errors_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            state.key_store.record_usage(&caller.key_id, 0, 0, true);
            return Err(e);
        }
    };
    let (pt, ct) = resp.usage.as_ref().map_or((0, 0), |u| {
        (u.prompt_tokens as u64, u.completion_tokens as u64)
    });
    let cached_tok = resp
        .usage
        .as_ref()
        .and_then(|u| u.prompt_tokens_details.as_ref())
        .map_or(0, |d| d.cached_tokens);
    state.key_store.record_usage(&caller.key_id, pt, ct, false);
    apply_history_circuit_breaker(&req, &mut resp, &state.metrics);
    let mut http_resp = Json(resp).into_response();
    attach_trace_headers(
        http_resp.headers_mut(),
        &request_id,
        wait_ms,
        &caller.key_id,
    );
    if let Some(ad) = matched_adapter {
        if let Ok(v) = HeaderValue::from_str(&ad) {
            http_resp.headers_mut().insert("x-evon-ttft-adapter", v);
        }
    }
    if let Some((tier_lbl, div_at, nearest)) = state.backend.request_cache_diag(&request_id) {
        if let Ok(v) = HeaderValue::from_str(&tier_lbl) {
            http_resp.headers_mut().insert("x-evon-ttft-tier", v);
        }
        if let Some(d) = div_at {
            if let Ok(v) = HeaderValue::from_str(&d.to_string()) {
                http_resp.headers_mut().insert("x-evon-ttft-diverged-at", v);
            }
        }
        if let Some(np) = nearest {
            if let Ok(v) = HeaderValue::from_str(&np) {
                http_resp
                    .headers_mut()
                    .insert("x-evon-ttft-nearest-pack", v);
            }
        }
    }
    if let Ok(v) = HeaderValue::from_str(&cached_tok.to_string()) {
        http_resp.headers_mut().insert("x-evon-cached-tokens", v);
    }
    if let Ok(v) = HeaderValue::from_str(&pt.to_string()) {
        http_resp.headers_mut().insert("x-evon-prompt-tokens", v);
    }
    if record_provenance {
        if let Some(prov) = state.backend.request_provenance(&request_id) {
            if let Ok(v) = HeaderValue::from_str(&prov.decode_mode) {
                http_resp.headers_mut().insert("x-evon-decode-mode", v);
            }
        }
    }
    Ok(http_resp)
}

fn escape_prom_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let snap = read_process_memory(state.active_shard_bytes);
    let sched = state.scheduler.stats();
    let tc_total = state.metrics.tool_calls_total.load(Ordering::Relaxed);
    let tc_err = state
        .metrics
        .tool_call_parse_errors_total
        .load(Ordering::Relaxed);
    let cb_trips = state
        .metrics
        .tool_circuit_breaker_trips_total
        .load(Ordering::Relaxed);
    let mm_total = state
        .metrics
        .multimodal_requests_total
        .load(Ordering::Relaxed);
    let denied = state.key_store.denied_requests_total();
    let forbidden = state.key_store.forbidden_requests_total();
    let rate_limited = state.key_store.key_rate_limited_total();
    let keys = state.key_store.list_keys();
    let (nvme_entries, pinned_cartridges, nvme_bytes, max_ssd_bytes) =
        state.backend.prefix_cache_stats().await;
    let ttft_snap =
        state
            .ttft
            .status_snapshot(nvme_entries, pinned_cartridges, nvme_bytes, max_ssd_bytes);

    let mut body = format!(
        "# HELP evon_active_core_gib Active shard plus dirty phys_footprint in GiB.\n\
         # TYPE evon_active_core_gib gauge\n\
         evon_active_core_gib {:.4}\n\
         # HELP evon_dirty_footprint_gib Process dirty phys_footprint in GiB.\n\
         # TYPE evon_dirty_footprint_gib gauge\n\
         evon_dirty_footprint_gib {:.4}\n\
         # HELP evon_rss_gib Process resident set size in GiB.\n\
         # TYPE evon_rss_gib gauge\n\
         evon_rss_gib {:.4}\n\
         # HELP evon_swap_delta_mb Swap delta in MiB.\n\
         # TYPE evon_swap_delta_mb gauge\n\
         evon_swap_delta_mb {:.2}\n\
         # HELP evon_budget_limit_gib Configured active core ceiling in GiB.\n\
         # TYPE evon_budget_limit_gib gauge\n\
         evon_budget_limit_gib {:.2}\n\
         # HELP evon_tool_calls_total Valid structured tool calls emitted.\n\
         # TYPE evon_tool_calls_total counter\n\
         evon_tool_calls_total {tc_total}\n\
         # HELP evon_tool_call_parse_errors_total Tool call parse or schema validation failures.\n\
         # TYPE evon_tool_call_parse_errors_total counter\n\
         evon_tool_call_parse_errors_total {tc_err}\n\
         # HELP evon_tool_circuit_breaker_trips_total Consecutive duplicate tool call loops blocked.\n\
         # TYPE evon_tool_circuit_breaker_trips_total counter\n\
         evon_tool_circuit_breaker_trips_total {cb_trips}\n\
         # HELP evon_multimodal_requests_total Requests containing non-text multimodal parts.\n\
         # TYPE evon_multimodal_requests_total counter\n\
         evon_multimodal_requests_total {mm_total}\n\
         # HELP evon_requests_active Requests currently executing on the backend.\n\
         # TYPE evon_requests_active gauge\n\
         evon_requests_active {}\n\
         # HELP evon_requests_queued Requests currently waiting in the scheduler queue.\n\
         # TYPE evon_requests_queued gauge\n\
         evon_requests_queued {}\n\
         # HELP evon_requests_peak_outstanding High-water mark of active plus queued requests.\n\
         # TYPE evon_requests_peak_outstanding gauge\n\
         evon_requests_peak_outstanding {}\n\
         # HELP evon_requests_rejected_queue_full_total Requests rejected immediately with HTTP 429 queue_full.\n\
         # TYPE evon_requests_rejected_queue_full_total counter\n\
         evon_requests_rejected_queue_full_total {}\n\
         # HELP evon_requests_queue_timeout_total Requests timed out waiting in queue.\n\
         # TYPE evon_requests_queue_timeout_total counter\n\
         evon_requests_queue_timeout_total {}\n\
         # HELP evon_queue_wait_ms_total Cumulative queue wait time in milliseconds.\n\
         # TYPE evon_queue_wait_ms_total counter\n\
         evon_queue_wait_ms_total {}\n\
         # HELP evon_tool_followup_fastlane_total Tool-followup requests dispatched via the 2:1 fast-lane.\n\
         # TYPE evon_tool_followup_fastlane_total counter\n\
         evon_tool_followup_fastlane_total {}\n\
         # HELP evon_max_concurrent Configured maximum concurrent executions.\n\
         # TYPE evon_max_concurrent gauge\n\
         evon_max_concurrent {}\n\
         # HELP evon_max_queue_depth Configured maximum queued waiters.\n\
         # TYPE evon_max_queue_depth gauge\n\
         evon_max_queue_depth {}\n\
         # HELP evon_auth_denied_total Requests rejected with HTTP 401.\n\
         # TYPE evon_auth_denied_total counter\n\
         evon_auth_denied_total {denied}\n\
         # HELP evon_auth_forbidden_total Requests rejected with HTTP 403.\n\
         # TYPE evon_auth_forbidden_total counter\n\
         evon_auth_forbidden_total {forbidden}\n\
         # HELP evon_key_rate_limited_total Requests rejected by per-key RPM or concurrency quotas.\n\
         # TYPE evon_key_rate_limited_total counter\n\
         evon_key_rate_limited_total {rate_limited}\n\
         # HELP evon_api_keys_active Active issued application API keys.\n\
         # TYPE evon_api_keys_active gauge\n\
         evon_api_keys_active {}\n\
         # HELP evon_ttft_cache_hits_total Prefix cache hits served by EvonTtftFramework.\n\
         # TYPE evon_ttft_cache_hits_total counter\n\
         evon_ttft_cache_hits_total {}\n\
         # HELP evon_ttft_cached_tokens_total Prompt tokens reused via EvonTtftFramework.\n\
         # TYPE evon_ttft_cached_tokens_total counter\n\
         evon_ttft_cached_tokens_total {}\n\
         # HELP evon_ttft_nvme_entries Indexed EVONSNAP v2 files on NVMe SSD.\n\
         # TYPE evon_ttft_nvme_entries gauge\n\
         evon_ttft_nvme_entries {}\n\
         # HELP evon_ttft_nvme_bytes Total SSD bytes used by EVONSNAP v2 checkpoints.\n\
         # TYPE evon_ttft_nvme_bytes gauge\n\
         evon_ttft_nvme_bytes {}\n",
        snap.active_core_gib(),
        snap.dirty_gib(),
        snap.rss_gib(),
        snap.swap_delta_mb(),
        state.budget.max_active_core_gib,
        sched.active,
        sched.queued,
        sched.peak_outstanding,
        sched.rejected_queue_full,
        sched.timed_out,
        sched.queue_wait_ms_total,
        sched.followup_fastlane_total,
        sched.max_concurrent,
        sched.max_queue_depth,
        keys.len(),
        ttft_snap.cache_hits_total,
        ttft_snap.cached_tokens_total,
        ttft_snap.nvme_entries,
        ttft_snap.nvme_bytes,
    );

    if !keys.is_empty() {
        body.push_str(
            "# HELP evon_key_requests_total Completed requests attributed per API key and user.\n\
             # TYPE evon_key_requests_total counter\n",
        );
        for k in &keys {
            let key_id = escape_prom_label(&k.id);
            let user = escape_prom_label(&k.user_id);
            body.push_str(&format!(
                "evon_key_requests_total{{key_id=\"{key_id}\",user=\"{user}\"}} {}\n",
                k.usage.requests_total
            ));
        }
    }

    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4")],
        body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockBackend;
    use crate::protocol::{CompletionChoice, CompletionMessage, Usage};
    use crate::queue::SchedulerConfig;
    use async_trait::async_trait;
    use http_body_util::BodyExt;
    use std::time::Duration;
    use tower::ServiceExt;

    fn default_test_policy(max_slots: usize) -> EffectiveMemoryPolicy {
        crate::policy::validate_and_build_policy(&crate::policy::MemoryPolicyInput {
            max_ssd_bytes: 20 << 30,
            hot_ram_mib: 0,
            metal_limit_mib: 0,
            max_slots,
            max_ctx: 82_944,
            max_active_core_gib: 12.0,
            mandatory_pinned_presets: false,
            host_ram_bytes: 96 << 30,
            shard1_gib: 9.435,
        })
        .expect("default test policy")
    }

    fn default_test_plan(max_slots: usize) -> ExecutionPlanSelection {
        crate::policy::resolve_execution_plan(
            "auto",
            "m2max-38c",
            max_slots,
            96 << 30,
            "default",
            "test-digest".into(),
            "macOS test".into(),
        )
    }

    fn test_app() -> Router {
        build_router(AppState {
            backend: Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: RequestScheduler::new(SchedulerConfig::default()),
            key_store: KeyStore::open_dev(),
            ttft: Arc::new(TtftFramework::from_config(crate::ttft::TtftConfig::default()).unwrap()),
            policy: default_test_policy(1),
            execution_plan: default_test_plan(1),
        })
    }

    fn sample_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {
                            "path": {"type": "string"},
                            "offset": {"type": "integer"},
                            "limit": {"type": "integer"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "grep",
                    "parameters": {
                        "type": "object",
                        "required": ["pattern", "path"],
                        "properties": {
                            "pattern": {"type": "string"},
                            "path": {"type": "string"}
                        }
                    }
                }
            }
        ])
    }

    struct SlowMockBackend {
        delay: Duration,
    }

    #[async_trait]
    impl InferenceBackend for SlowMockBackend {
        fn name(&self) -> &str {
            "slow-mock"
        }

        fn model_alias(&self) -> &str {
            "qwen4-35b-a3b-iq1"
        }

        async fn chat_completion(
            &self,
            req: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, ServerError> {
            tokio::time::sleep(self.delay).await;
            Ok(ChatCompletionResponse {
                id: "chatcmpl-slow".into(),
                object: "chat.completion".into(),
                model: req.model,
                choices: vec![CompletionChoice {
                    index: 0,
                    message: CompletionMessage {
                        role: "assistant".into(),
                        content: Some(MessageContent::Text("slow_ok".into())),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        cache_control: None,
                    },
                    finish_reason: "stop".into(),
                }],
                usage: Some(Usage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                    prompt_tokens_details: None,
                }),
            })
        }

        async fn chat_completion_stream(
            &self,
            _req: ChatCompletionRequest,
        ) -> Result<Body, ServerError> {
            let stream = futures_util::stream::unfold(0u8, |step| async move {
                match step {
                    0 => Some((
                        Ok::<_, std::io::Error>(Bytes::from("data: {\"ok\":true}\n\n")),
                        1,
                    )),
                    1 => {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        Some((Ok(Bytes::from("data: [DONE]\n\n")), 2))
                    }
                    _ => None,
                }
            });
            Ok(Body::from_stream(stream))
        }
    }

    fn chat_req_json() -> Value {
        json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "hi"}]
        })
    }

    #[tokio::test]
    async fn health_models_and_metrics_respond_ok() {
        let app = test_app();
        let res = app
            .clone()
            .oneshot(
                axum::http::Request::get("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res = app
            .clone()
            .oneshot(
                axum::http::Request::get("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res = app
            .oneshot(
                axum::http::Request::get("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let txt = std::str::from_utf8(&bytes).unwrap();
        assert!(txt.contains("evon_budget_limit_gib 12.00"));
        assert!(txt.contains("evon_tool_calls_total 0"));
        assert!(txt.contains("evon_requests_active 0"));
        assert!(txt.contains("evon_requests_queued 0"));
    }

    #[tokio::test]
    async fn chat_rejects_nonzero_presence_penalty_in_coding_mode() {
        let app = test_app();
        let bad = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 1.5
        });
        let res = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(bad.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn native_tool_calling_choices_and_multiturn_roundtrip() {
        let app = test_app();

        let req_tc = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "read src/lib.rs"}],
            "tools": sample_tools()
        });
        let res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req_tc.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "read"
        );

        let req_none = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "explain"}],
            "tools": sample_tools(),
            "tool_choice": "none"
        });
        let res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req_none.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());

        let req_turn2 = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [
                {"role": "user", "content": "read src/lib.rs"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"src/lib.rs\",\"offset\":1,\"limit\":50}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_0", "content": "pub fn ok() {}"}
            ],
            "tools": sample_tools()
        });
        let res = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req_turn2.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert!(body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("tool_result_ack"));
    }

    #[tokio::test]
    async fn streaming_sse_emits_tool_call_deltas_and_done() {
        let app = test_app();
        let req = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "find symbol"}],
            "tools": sample_tools(),
            "tool_choice": {"type": "function", "function": {"name": "grep"}},
            "stream": true
        });
        let res = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            res.headers().get("content-type").unwrap().to_str().unwrap(),
            "text/event-stream"
        );
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let txt = std::str::from_utf8(&bytes).unwrap();
        assert!(txt.contains("\"tool_calls\""));
        assert!(txt.contains("\"name\":\"grep\""));
        assert!(txt.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn circuit_breaker_trips_on_third_identical_tool_call_and_updates_metrics() {
        let app = test_app();
        let same_args = "{\"path\":\"src/lib.rs\",\"offset\":1,\"limit\":50}";
        let req = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [
                {"role": "user", "content": "read src/lib.rs"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": same_args}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "truncated"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read", "arguments": same_args}}
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": "truncated"},
                {"role": "user", "content": "keep reading"}
            ],
            "tools": sample_tools()
        });
        let res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        assert!(body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("CIRCUIT BREAKER"));

        let res = app
            .oneshot(
                axum::http::Request::get("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let txt = std::str::from_utf8(&res.into_body().collect().await.unwrap().to_bytes())
            .unwrap()
            .to_string();
        assert!(txt.contains("evon_tool_circuit_breaker_trips_total 1"));
    }

    #[tokio::test]
    async fn multimodal_image_plus_tool_call_preserved() {
        let app = test_app();
        let req = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Fix the bug shown in this screenshot"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}}
                ]
            }],
            "tools": sample_tools()
        });
        let res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");

        let res = app
            .oneshot(
                axum::http::Request::get("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let txt = std::str::from_utf8(&res.into_body().collect().await.unwrap().to_bytes())
            .unwrap()
            .to_string();
        assert!(txt.contains("evon_multimodal_requests_total 1"));
    }

    #[tokio::test]
    async fn concurrency_burst_serializes_and_fast_fails_overflow_with_429() {
        let app = build_router(AppState {
            backend: Arc::new(SlowMockBackend {
                delay: Duration::from_millis(80),
            }),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: RequestScheduler::new(SchedulerConfig {
                max_concurrent: 1,
                max_queue_depth: 2,
                queue_timeout_ms: 5_000,
            }),
            key_store: KeyStore::open_dev(),
            ttft: Arc::new(TtftFramework::disabled()),
            policy: default_test_policy(1),
            execution_plan: default_test_plan(1),
        });

        let payload = chat_req_json().to_string();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let a = app.clone();
            let p = payload.clone();
            handles.push(tokio::spawn(async move {
                let res = a
                    .oneshot(
                        axum::http::Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(p))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = res.status();
                let retry_after = res
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let body: Value =
                    serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes())
                        .unwrap();
                (status, retry_after, body)
            }));
        }

        let mut ok_count = 0usize;
        let mut rejected_429 = 0usize;
        for h in handles {
            let (status, retry_after, body) = h.await.unwrap();
            match status {
                StatusCode::OK => ok_count += 1,
                StatusCode::TOO_MANY_REQUESTS => {
                    rejected_429 += 1;
                    assert_eq!(retry_after.as_deref(), Some("1"));
                    assert_eq!(body["error"]["code"], "queue_full");
                }
                other => panic!("unexpected status: {other}"),
            }
        }
        assert_eq!(ok_count, 3);
        assert_eq!(rejected_429, 1);

        let metrics_res = app
            .oneshot(
                axum::http::Request::get("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let txt = std::str::from_utf8(&metrics_res.into_body().collect().await.unwrap().to_bytes())
            .unwrap()
            .to_string();
        assert!(txt.contains("evon_requests_active 0"));
        assert!(txt.contains("evon_requests_queued 0"));
        assert!(txt.contains("evon_requests_rejected_queue_full_total 1"));
    }

    #[tokio::test]
    async fn queue_timeout_returns_503_with_retry_after() {
        let app = build_router(AppState {
            backend: Arc::new(SlowMockBackend {
                delay: Duration::from_millis(120),
            }),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: RequestScheduler::new(SchedulerConfig {
                max_concurrent: 1,
                max_queue_depth: 1,
                queue_timeout_ms: 25,
            }),
            key_store: KeyStore::open_dev(),
            ttft: Arc::new(TtftFramework::disabled()),
            policy: default_test_policy(1),
            execution_plan: default_test_plan(1),
        });
        let p = chat_req_json().to_string();
        let a1 = app.clone();
        let p1 = p.clone();
        let h1 = tokio::spawn(async move {
            a1.oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(p1))
                    .unwrap(),
            )
            .await
            .unwrap()
            .status()
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let res2 = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(p))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            res2.headers().get("retry-after").unwrap().to_str().unwrap(),
            "1"
        );
        let body: Value =
            serde_json::from_slice(&res2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["error"]["code"], "queue_timeout");
        assert_eq!(h1.await.unwrap(), StatusCode::OK);
    }

    #[tokio::test]
    async fn sse_stream_holds_permit_until_dropped_then_releases_cleanly() {
        let sched = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 0,
            queue_timeout_ms: 1_000,
        });
        let app = build_router(AppState {
            backend: Arc::new(SlowMockBackend {
                delay: Duration::from_millis(10),
            }),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: Arc::clone(&sched),
            key_store: KeyStore::open_dev(),
            ttft: Arc::new(TtftFramework::disabled()),
            policy: default_test_policy(1),
            execution_plan: default_test_plan(1),
        });
        let stream_req = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "stream"}],
            "stream": true
        })
        .to_string();

        // Keep 1st SSE response alive without draining it.
        let r1 = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(stream_req.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(sched.stats().active, 1);

        // 2nd request must be rejected with 429 while stream 1 is still open.
        let r2 = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(stream_req.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::TOO_MANY_REQUESTS);

        // Early client disconnect (drop unread stream body) releases permit immediately.
        drop(r1);
        assert_eq!(sched.stats().active, 0);

        // 3rd request now succeeds immediately.
        let r3 = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(stream_req))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);
        drop(r3);
        assert_eq!(sched.stats().active, 0);
    }

    #[tokio::test]
    async fn multi_user_multi_key_auth_quotas_usage_and_revocation() {
        let key_store = KeyStore::new(Some("owner-master"), None).unwrap();
        let app = build_router(AppState {
            backend: Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: RequestScheduler::new(SchedulerConfig::default()),
            key_store,
            ttft: Arc::new(TtftFramework::disabled()),
            policy: default_test_policy(1),
            execution_plan: default_test_plan(1),
        });

        // Unauthenticated call -> 401.
        let unauth = app
            .clone()
            .oneshot(
                axum::http::Request::get("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Admin creates alice (rpm_limit=2) and bob.
        let alice_res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/admin/keys")
                    .header("authorization", "Bearer owner-master")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"name": "alice-ide", "user_id": "alice", "rpm_limit": 2})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(alice_res.status(), StatusCode::CREATED);
        let alice: Value =
            serde_json::from_slice(&alice_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let alice_key = alice["key"].as_str().unwrap().to_string();
        let alice_id = alice["id"].as_str().unwrap().to_string();

        let bob_res = app
            .clone()
            .oneshot(
                axum::http::Request::post("/admin/keys")
                    .header("authorization", "Bearer owner-master")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"name": "bob-cli", "user_id": "bob"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bob_res.status(), StatusCode::CREATED);
        let bob: Value =
            serde_json::from_slice(&bob_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let bob_key = bob["key"].as_str().unwrap().to_string();

        // User key cannot access admin endpoints -> 403.
        let forbid = app
            .clone()
            .oneshot(
                axum::http::Request::get("/admin/keys")
                    .header("authorization", format!("Bearer {alice_key}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(forbid.status(), StatusCode::FORBIDDEN);

        // Alice makes 2 allowed calls, 3rd hits RPM 429; Bob still succeeds.
        for expected in [
            StatusCode::OK,
            StatusCode::OK,
            StatusCode::TOO_MANY_REQUESTS,
        ] {
            let r = app
                .clone()
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("authorization", format!("Bearer {alice_key}"))
                        .header("content-type", "application/json")
                        .body(Body::from(chat_req_json().to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), expected);
        }
        let bob_call = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("authorization", format!("Bearer {bob_key}"))
                    .header("content-type", "application/json")
                    .body(Body::from(chat_req_json().to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bob_call.status(), StatusCode::OK);

        // Inspect usage report.
        let usage_res = app
            .clone()
            .oneshot(
                axum::http::Request::get("/admin/usage")
                    .header("authorization", "Bearer owner-master")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(usage_res.status(), StatusCode::OK);
        let usage: Value =
            serde_json::from_slice(&usage_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(usage["usage"]["denied_requests_total"], 1);
        assert_eq!(usage["usage"]["forbidden_requests_total"], 1);
        assert_eq!(usage["usage"]["key_rate_limited_total"], 1);
        assert_eq!(usage["usage"]["active_keys"], 2);

        // Revoke alice -> alice gets 401, bob still 200.
        let del = app
            .clone()
            .oneshot(
                axum::http::Request::delete(format!("/admin/keys/{alice_id}"))
                    .header("authorization", "Bearer owner-master")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del.status(), StatusCode::OK);

        let alice_after = app
            .clone()
            .oneshot(
                axum::http::Request::get("/v1/models")
                    .header("authorization", format!("Bearer {alice_key}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(alice_after.status(), StatusCode::UNAUTHORIZED);

        let bob_after = app
            .oneshot(
                axum::http::Request::get("/v1/models")
                    .header("authorization", format!("Bearer {bob_key}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bob_after.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn admin_endpoints_fail_closed_when_auth_not_configured() {
        let app = test_app();
        for (method, path) in [("GET", "/admin/keys"), ("GET", "/admin/usage")] {
            let req = axum::http::Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .unwrap();
            let res = app.clone().oneshot(req).await.unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn ttft_status_warmup_diagnostics_fit_header_and_model_by_id_work() {
        let app = test_app();
        for path in [
            "/v1/models/qwen4-35b-a3b-iq1",
            "/v1/models/qwen4-35b-a3b",
            "/nano/diagnostics",
            "/v1/ttft/status",
        ] {
            let res = app
                .clone()
                .oneshot(axum::http::Request::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK, "path={path}");
        }
        let res_404 = app
            .clone()
            .oneshot(
                axum::http::Request::get("/v1/models/unknown-model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_404.status(), StatusCode::NOT_FOUND);

        let warmup = json!({
            "id": "custom-mcp",
            "reasoning_effort": "off",
            "messages": [{"role": "system", "content": "Custom MCP assistant."}]
        });
        let res_w = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/ttft/warmup")
                    .header("content-type", "application/json")
                    .body(Body::from(warmup.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_w.status(), StatusCode::OK);

        let fit_req = json!({
            "model": "qwen4-35b-a3b-iq1",
            "reasoning_effort": "off",
            "max_completion_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let res_fit = app
            .clone()
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-evoninfer-fit-output", "1")
                    .body(Body::from(fit_req.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_fit.status(), StatusCode::OK);
        assert_eq!(
            res_fit
                .headers()
                .get("x-evon-ttft-adapter")
                .and_then(|v| v.to_str().ok()),
            Some("evonwork")
        );

        let metrics_res = app
            .oneshot(
                axum::http::Request::get("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let txt = std::str::from_utf8(&metrics_res.into_body().collect().await.unwrap().to_bytes())
            .unwrap()
            .to_string();
        assert!(txt.contains("evon_ttft_cache_hits_total 0"));
        assert!(txt.contains("evon_ttft_nvme_entries 0"));
    }
}
