//! `axum` HTTP route handlers and integration tests.

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use evon_core::MemoryBudget;
use evon_sampler::CodingAgentSamplingPreset;
use serde_json::json;

use crate::backend::{ChatCompletionRequest, InferenceBackend};
use crate::memory::read_process_memory;
use crate::ServerError;

/// Shared application state injected into every HTTP handler.
#[derive(Clone)]
pub struct AppState {
    /// Active inference backend.
    pub backend: Arc<dyn InferenceBackend>,
    /// Hard 12.0 GiB physical-memory budget configuration.
    pub budget: MemoryBudget,
    /// Active model shard size in bytes (for active-core reporting).
    pub active_shard_bytes: u64,
    /// Enforce `presence_penalty == 0.0` for coding-agent safety.
    pub enforce_coding_preset: bool,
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

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
        "backend": state.backend.name(),
        "model": state.backend.model_alias(),
        "active_core_limit_gib": state.budget.max_active_core_gib,
    }))
}

async fn models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.backend.model_alias(),
            "object": "model",
            "owned_by": "evonmaxinfer",
        }],
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<impl IntoResponse, ServerError> {
    if state.enforce_coding_preset {
        let preset = CodingAgentSamplingPreset {
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            ..Default::default()
        };
        preset
            .validate()
            .map_err(|e| ServerError::BadRequest(e.to_string()))?;
    }
    let resp = state.backend.chat_completion(req).await?;
    Ok(Json(resp))
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let snap = read_process_memory(state.active_shard_bytes);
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
         evon_budget_limit_gib {:.2}\n",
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
            enforce_coding_preset: true,
        })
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

        let good = json!({
            "model": "qwen4-35b-a3b-iq1",
            "messages": [{"role": "user", "content": "ping"}],
            "presence_penalty": 0.0
        });
        let res = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(good.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }
}
