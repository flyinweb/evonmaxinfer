//! Pluggable inference backends (`MockBackend` for CI and `SidecarBackend` for production).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::ServerError;

/// OpenAI-compatible chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionMessage {
    /// Role (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// OpenAI-compatible `/v1/chat/completions` request payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// Model alias.
    pub model: String,
    /// Conversation history.
    pub messages: Vec<CompletionMessage>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum output tokens.
    pub max_tokens: Option<usize>,
    /// Presence penalty (enforced to `0.0` in coding mode).
    pub presence_penalty: Option<f32>,
}

/// Single completion choice returned to clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    /// Choice index.
    pub index: usize,
    /// Generated assistant message.
    pub message: CompletionMessage,
    /// Stop reason (`stop`, `length`, `circuit_breaker`).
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
}

/// Abstract inference engine backend consumed by [`crate::build_router`].
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    /// Returns the backend identifier (e.g., `mock`, `sidecar-metal`).
    fn name(&self) -> &str;

    /// Returns the served model alias.
    fn model_alias(&self) -> &str;

    /// Handles a chat completion request.
    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError>;
}

/// Deterministic mock backend used in CI and router integration tests.
pub struct MockBackend {
    model: String,
}

impl MockBackend {
    /// Creates a new mock backend advertising `model`.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
        }
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn name(&self) -> &str {
        "mock"
    }

    fn model_alias(&self) -> &str {
        &self.model
    }

    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError> {
        let last = req
            .messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or_default();
        Ok(ChatCompletionResponse {
            id: "chatcmpl-evon-mock".into(),
            object: "chat.completion".into(),
            model: req.model,
            choices: vec![CompletionChoice {
                index: 0,
                message: CompletionMessage {
                    role: "assistant".into(),
                    content: format!("ok:{last}"),
                },
                finish_reason: "stop".into(),
            }],
        })
    }
}

/// Production bridge forwarding to the verified Waves 0–9 Metal backend (`no_proxy` localhost).
pub struct SidecarBackend {
    client: reqwest::Client,
    upstream_url: String,
    model: String,
}

impl SidecarBackend {
    /// Creates a localhost-only bridge bypassing system HTTP proxies.
    pub fn new(
        upstream_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self, ServerError> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|e| ServerError::Backend(e.to_string()))?;
        Ok(Self {
            client,
            upstream_url: upstream_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
        })
    }
}

#[async_trait]
impl InferenceBackend for SidecarBackend {
    fn name(&self) -> &str {
        "sidecar-metal"
    }

    fn model_alias(&self) -> &str {
        &self.model
    }

    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError> {
        let url = format!("{}/v1/chat/completions", self.upstream_url);
        let resp = self
            .client
            .post(url)
            .json(&req)
            .send()
            .await
            .map_err(|e| ServerError::Backend(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(ServerError::Backend(format!(
                "upstream HTTP {status}: {body}"
            )));
        }
        resp.json::<ChatCompletionResponse>()
            .await
            .map_err(|e| ServerError::Backend(e.to_string()))
    }
}
