//! Pluggable inference backends (`MockBackend` for CI and `SidecarBackend` for production).

use async_trait::async_trait;
use axum::body::Body;
use evon_sampler::{parse_qwen_tool_calls, validate_tool_call_against_schema, ToolSchemaRef};
use serde_json::json;

use crate::protocol::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChunkChoice,
    CompletionChoice, CompletionMessage, FunctionCall, FunctionCallDelta, MessageContent, ToolCall,
    ToolCallDelta, ToolDefinition,
};
use crate::ServerError;

/// Abstract inference engine backend consumed by [`crate::build_router`].
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    /// Returns the backend identifier (e.g., `mock`, `sidecar-metal`).
    fn name(&self) -> &str;

    /// Returns the served model alias.
    fn model_alias(&self) -> &str;

    /// Returns the maximum context length supported by this backend.
    fn max_ctx(&self) -> usize {
        82_944
    }

    /// Returns `(nvme_entries, pinned_cartridges, nvme_bytes, max_ssd_bytes)`.
    async fn prefix_cache_stats(&self) -> (usize, usize, u64, u64) {
        (0, 0, 0, 0)
    }

    /// Returns a non-blocking snapshot of live Metal, KV, recurrent, and prefix memory (`Issue #41`).
    async fn live_diagnostics(&self) -> Option<crate::protocol::LiveDiagnosticsSnapshot> {
        None
    }

    /// Returns `(worker_generation, worker_id)` identifying the active backend worker (`Issue #41`).
    fn worker_identity(&self) -> (u64, String) {
        (0, "mock-0".to_string())
    }

    /// Returns `true` when this backend runs native disk-backed GGUF inference (`Issue #41`).
    fn disk_backed(&self) -> bool {
        false
    }

    /// Dynamically compiles or loads one prefix cartridge into the NVMe SSD pool.
    /// Returns `(cached_tokens, source, elapsed_ms, file_bytes)`.
    async fn warmup_cartridge(
        &self,
        _spec: crate::ttft::CartridgeSpec,
    ) -> Result<(usize, String, f64, u64), ServerError> {
        Ok((0, "mock_noop".to_string(), 0.0, 0))
    }

    /// Dynamically compiles or promotes a pack with optional `L0` `<tools>` split, tier, scope,
    /// generation demotion, and preemptible `128`-token background mode.
    /// Returns `(cached_tokens, source, elapsed_ms, file_bytes, preempted)`.
    #[allow(clippy::too_many_arguments)]
    async fn warmup_pack(
        &self,
        spec: crate::ttft::CartridgeSpec,
        _scope: Option<String>,
        _tier: evon_kv::SgaTier,
        _pack_id: String,
        _generation: u64,
        _background: bool,
    ) -> Result<(usize, String, f64, u64, bool), ServerError> {
        let (toks, src, ms, bytes) = self.warmup_cartridge(spec).await?;
        Ok((toks, src, ms, bytes, false))
    }

    /// Demotes or deletes all cached entries belonging to `pack_id`.
    async fn remove_pack(&self, _pack_id: String, _purge_disk: bool) -> usize {
        0
    }

    /// Returns opt-in per-request decode provenance recorded for `request_id`, if available.
    fn request_provenance(&self, _request_id: &str) -> Option<crate::protocol::RequestProvenance> {
        None
    }

    /// Returns lightweight `(cache_hit_tier, diverged_at_token, nearest_candidate_id)` for HTTP headers.
    fn request_cache_diag(
        &self,
        _request_id: &str,
    ) -> Option<(String, Option<usize>, Option<String>)> {
        None
    }

    /// Handles a non-streaming OpenAI chat completion request.
    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError>;

    /// Handles a streaming SSE OpenAI chat completion request (`text/event-stream`).
    async fn chat_completion_stream(&self, req: ChatCompletionRequest)
        -> Result<Body, ServerError>;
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

    fn build_mock_response(&self, req: &ChatCompletionRequest) -> ChatCompletionResponse {
        let last_role = req.messages.last().map(|m| m.role.as_str()).unwrap_or("");
        let last_content = req
            .messages
            .last()
            .and_then(|m| m.content.as_ref())
            .map(MessageContent::as_text_joined)
            .unwrap_or_default();

        let tools_disabled = req
            .tool_choice
            .as_ref()
            .is_some_and(crate::protocol::ToolChoice::is_none_mode);

        // If tools are declared, allowed, and the turn is not already returning a tool result,
        // emit a deterministic OpenAI native tool call.
        if last_role != "tool" && !tools_disabled {
            if let Some(tools) = req.tools.as_deref().filter(|t| !t.is_empty()) {
                let allowed_ref = req.allowed_tools.as_deref();
                let eligible: Vec<&ToolDefinition> = tools
                    .iter()
                    .filter(|t| {
                        allowed_ref.is_none_or(|allow| allow.iter().any(|a| a == &t.function.name))
                    })
                    .collect();
                if !eligible.is_empty() {
                    let forced = req.tool_choice.as_ref().and_then(|tc| tc.forced_name());
                    let chosen = forced
                        .and_then(|name| eligible.iter().copied().find(|t| t.function.name == name))
                        .unwrap_or(eligible[0]);
                    let args = mock_args_for_tool(&chosen.function.name);
                    return ChatCompletionResponse {
                        id: "chatcmpl-evon-mock".into(),
                        object: "chat.completion".into(),
                        model: req.model.clone(),
                        choices: vec![CompletionChoice {
                            index: 0,
                            message: CompletionMessage {
                                role: "assistant".into(),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: "call_evon_mock_0".into(),
                                    r#type: "function".into(),
                                    function: FunctionCall {
                                        name: chosen.function.name.clone(),
                                        arguments: args,
                                    },
                                }]),
                                tool_call_id: None,
                                name: None,
                                cache_control: None,
                            },
                            finish_reason: "tool_calls".into(),
                        }],
                        usage: None,
                    };
                }
            }
        }

        let reply = if last_role == "tool" {
            format!("tool_result_ack:{last_content}")
        } else {
            format!("ok:{last_content}")
        };

        ChatCompletionResponse {
            id: "chatcmpl-evon-mock".into(),
            object: "chat.completion".into(),
            model: req.model.clone(),
            choices: vec![CompletionChoice {
                index: 0,
                message: CompletionMessage {
                    role: "assistant".into(),
                    content: Some(MessageContent::Text(reply)),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    cache_control: None,
                },
                finish_reason: "stop".into(),
            }],
            usage: None,
        }
    }
}

fn mock_args_for_tool(name: &str) -> String {
    match name {
        "read" => json!({"path": "src/lib.rs", "offset": 1, "limit": 50}).to_string(),
        "grep" => json!({"pattern": "EVON_KV_HADAMARD", "path": "src/"}).to_string(),
        "edit" => json!({
            "path": "src/lib.rs",
            "oldText": "cap - used",
            "newText": "cap.saturating_sub(used)"
        })
        .to_string(),
        _ => json!({}).to_string(),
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
        Ok(self.build_mock_response(&req))
    }

    async fn chat_completion_stream(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<Body, ServerError> {
        let resp = self.build_mock_response(&req);
        let choice = &resp.choices[0];
        let mut sse = String::new();

        let delta = if let Some(tcs) = &choice.message.tool_calls {
            let deltas = tcs
                .iter()
                .enumerate()
                .map(|(idx, tc)| ToolCallDelta {
                    index: idx,
                    id: Some(tc.id.clone()),
                    r#type: Some(tc.r#type.clone()),
                    function: Some(FunctionCallDelta {
                        name: Some(tc.function.name.clone()),
                        arguments: Some(tc.function.arguments.clone()),
                    }),
                })
                .collect();
            ChatDelta {
                role: Some("assistant".into()),
                content: None,
                reasoning_content: None,
                tool_calls: Some(deltas),
            }
        } else {
            ChatDelta {
                role: Some("assistant".into()),
                content: choice
                    .message
                    .content
                    .as_ref()
                    .map(MessageContent::as_text_joined),
                reasoning_content: choice.message.reasoning_content.clone(),
                tool_calls: None,
            }
        };

        let chunk1 = ChatCompletionChunk {
            id: resp.id.clone(),
            object: "chat.completion.chunk".into(),
            model: resp.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason: None,
            }],
            usage: None,
        };
        let chunk2 = ChatCompletionChunk {
            id: resp.id,
            object: "chat.completion.chunk".into(),
            model: resp.model,
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(choice.finish_reason.clone()),
            }],
            usage: None,
        };
        sse.push_str(&format!(
            "data: {}\n\n",
            serde_json::to_string(&chunk1).map_err(|e| ServerError::Backend(e.to_string()))?
        ));
        sse.push_str(&format!(
            "data: {}\n\n",
            serde_json::to_string(&chunk2).map_err(|e| ServerError::Backend(e.to_string()))?
        ));
        sse.push_str("data: [DONE]\n\n");
        Ok(Body::from(sse))
    }
}

/// Optional HTTP proxy backend forwarding to an external OpenAI-compatible server (`no_proxy` localhost).
///
/// For native bare-metal Apple Silicon inference, use `NativeMetalBackend` (`--model-dir`).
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

fn tool_schemas_from_defs(tools: &[ToolDefinition]) -> Vec<ToolSchemaRef> {
    tools
        .iter()
        .map(|t| ToolSchemaRef {
            name: t.function.name.clone(),
            parameters: t.function.parameters.clone().unwrap_or_else(|| json!({})),
        })
        .collect()
}

fn normalize_qwen_tool_calls_if_raw(
    req: &ChatCompletionRequest,
    resp: &mut ChatCompletionResponse,
) -> Result<(), ServerError> {
    let Some(tools) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
        return Ok(());
    };
    let schemas = tool_schemas_from_defs(tools);

    for choice in &mut resp.choices {
        let has_structured = choice
            .message
            .tool_calls
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        if has_structured {
            continue;
        }
        let Some(raw_content) = choice
            .message
            .content
            .as_ref()
            .and_then(MessageContent::as_str)
        else {
            continue;
        };
        if !raw_content.contains("<tool_call>") {
            continue;
        }
        let parsed = parse_qwen_tool_calls(raw_content)
            .map_err(|e| ServerError::Backend(format!("tool parse failed: {e}")))?;
        if parsed.tool_calls.is_empty() {
            continue;
        }
        let mut promoted = Vec::with_capacity(parsed.tool_calls.len());
        for (idx, tc) in parsed.tool_calls.iter().enumerate() {
            validate_tool_call_against_schema(tc, &schemas)
                .map_err(|e| ServerError::Backend(format!("tool schema error: {e}")))?;
            promoted.push(ToolCall {
                id: format!("call_evon_{idx}"),
                r#type: "function".into(),
                function: FunctionCall {
                    name: tc.name.clone(),
                    arguments: tc.arguments_json_ordered(),
                },
            });
        }
        if choice.message.reasoning_content.is_none() {
            choice.message.reasoning_content = parsed.reasoning;
        }
        choice.message.content = if parsed.content.is_empty() {
            None
        } else {
            Some(MessageContent::Text(parsed.content))
        };
        choice.message.tool_calls = Some(promoted);
        choice.finish_reason = "tool_calls".into();
    }
    Ok(())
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
        let mut parsed = resp
            .json::<ChatCompletionResponse>()
            .await
            .map_err(|e| ServerError::Backend(e.to_string()))?;
        normalize_qwen_tool_calls_if_raw(&req, &mut parsed)?;
        Ok(parsed)
    }

    async fn chat_completion_stream(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<Body, ServerError> {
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
        let stream = futures_util::stream::unfold(resp, |mut r| async move {
            match r.chunk().await {
                Ok(Some(chunk)) => Some((Ok::<_, std::io::Error>(chunk), r)),
                Ok(None) => None,
                Err(e) => Some((Err(std::io::Error::other(e)), r)),
            }
        });
        Ok(Body::from_stream(stream))
    }
}
