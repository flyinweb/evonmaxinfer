//! `axum` HTTP route handlers, stateless history circuit breaker, and integration tests.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use evon_core::MemoryBudget;
use evon_sampler::{CircuitDecision, CodingAgentSamplingPreset, ToolCallCircuitBreaker};
use serde_json::{json, Value};

use crate::backend::InferenceBackend;
use crate::memory::read_process_memory;
use crate::protocol::{ChatCompletionRequest, ChatCompletionResponse, MessageContent};
use crate::ServerError;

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
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let code = match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::Backend(_) => StatusCode::BAD_GATEWAY,
        };
        (
            code,
            Json(json!({ "error": { "message": self.to_string() } })),
        )
            .into_response()
    }
}

/// Builds the complete `axum` router.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/metrics", get(metrics))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "backend": state.backend.name(),
        "model": state.backend.model_alias(),
        "active_core_limit_gib": state.budget.max_active_core_gib,
        "native_tool_calling": true,
        "multimodal_protocol": true,
        "mmproj_configured": state.mmproj_path.is_some(),
    }))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.backend.model_alias(),
            "object": "model",
            "owned_by": "evonmaxinfer",
        }],
    }))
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
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ServerError> {
    if state.enforce_coding_preset {
        let preset = CodingAgentSamplingPreset {
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            ..Default::default()
        };
        preset
            .validate()
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
    }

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

    if req.stream == Some(true) {
        let body = state.backend.chat_completion_stream(req).await?;
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(body)
            .map_err(|e| ServerError::Backend(e.to_string()))?;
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
            return Err(e);
        }
    };
    apply_history_circuit_breaker(&req, &mut resp, &state.metrics);
    Ok(Json(resp).into_response())
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let snap = read_process_memory(state.active_shard_bytes);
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
    let body = format!(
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
         evon_multimodal_requests_total {mm_total}\n",
        snap.active_core_gib(),
        snap.dirty_gib(),
        snap.rss_gib(),
        snap.swap_delta_mb(),
        state.budget.max_active_core_gib,
    );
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
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_app() -> Router {
        build_router(AppState {
            backend: Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")),
            budget: MemoryBudget::default(),
            active_shard_bytes: 0,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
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

    #[tokio::test]
    async fn health_models_and_metrics_respond_ok() {
        let app = test_app();
        let res = app
            .clone()
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res = app
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let txt = std::str::from_utf8(&bytes).unwrap();
        assert!(txt.contains("evon_budget_limit_gib 12.00"));
        assert!(txt.contains("evon_tool_calls_total 0"));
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
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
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

        // 1) OpenAI tools -> structured tool_calls
        let req_tc = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "read src/lib.rs"}],
            "tools": sample_tools()
        });
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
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

        // 2) tool_choice: "none" -> no tool_calls
        let req_none = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "explain"}],
            "tools": sample_tools(),
            "tool_choice": "none"
        });
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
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

        // 3) Multi-turn role="tool" + tool_call_id -> final stop answer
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
                Request::post("/v1/chat/completions")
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
                Request::post("/v1/chat/completions")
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
                Request::post("/v1/chat/completions")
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
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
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
                Request::post("/v1/chat/completions")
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
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let txt = std::str::from_utf8(&res.into_body().collect().await.unwrap().to_bytes())
            .unwrap()
            .to_string();
        assert!(txt.contains("evon_multimodal_requests_total 1"));
    }
}
