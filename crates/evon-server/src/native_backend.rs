//! Pure Rust + Metal `InferenceBackend` wrapping [`evon_metal::Qwen4NativeEngine`] on a
//! dedicated worker OS thread (zero `unsafe impl Send` for Metal objects).

#[cfg(target_os = "macos")]
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(target_os = "macos")]
use std::sync::Mutex;

#[cfg(target_os = "macos")]
use async_trait::async_trait;
#[cfg(target_os = "macos")]
use axum::body::Body;
#[cfg(target_os = "macos")]
use evon_core::QsaKvMode;
#[cfg(target_os = "macos")]
use evon_gguf::{
    render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool, ChatTemplateToolCall,
};
#[cfg(target_os = "macos")]
use evon_metal::{GenerateOptions, GenerateOutput, Qwen4NativeEngine};
#[cfg(target_os = "macos")]
use evon_sampler::{parse_qwen_tool_calls, validate_tool_call_against_schema, ToolSchemaRef};
#[cfg(target_os = "macos")]
use futures_util::stream;
#[cfg(target_os = "macos")]
use serde_json::{json, Value};

#[cfg(target_os = "macos")]
use crate::protocol::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChunkChoice,
    CompletionChoice, CompletionMessage, FunctionCall, MessageContent, ToolCall, Usage,
};
#[cfg(target_os = "macos")]
use crate::{InferenceBackend, ServerError};

#[cfg(target_os = "macos")]
enum NativeJob {
    Generate {
        prompt: String,
        opts: GenerateOptions,
        stream_tx: Option<tokio::sync::mpsc::UnboundedSender<Result<String, String>>>,
        reply: tokio::sync::oneshot::Sender<Result<GenerateOutput, String>>,
    },
}

/// Native pure Rust + Metal inference backend served by a single dedicated worker thread.
#[cfg(target_os = "macos")]
pub struct NativeMetalBackend {
    tx: Mutex<mpsc::Sender<NativeJob>>,
    model: String,
    active_shard_bytes: u64,
}

#[cfg(target_os = "macos")]
impl NativeMetalBackend {
    /// Loads both GGUF shards on a dedicated `"evon-metal-worker"` OS thread.
    pub fn load(
        model_dir: impl Into<PathBuf>,
        model_alias: impl Into<String>,
        max_ctx: usize,
        kv_mode: QsaKvMode,
    ) -> Result<Self, ServerError> {
        let dir = model_dir.into();
        let shard1_bytes = std::fs::metadata(dir.join("evon-00001-of-00002.gguf"))
            .map(|m| m.len())
            .unwrap_or(0);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let (job_tx, job_rx) = mpsc::channel::<NativeJob>();

        std::thread::Builder::new()
            .name("evon-metal-worker".into())
            .spawn(move || {
                let mut engine = match Qwen4NativeEngine::load(&dir, max_ctx, kv_mode) {
                    Ok(e) => {
                        let _ = init_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                while let Ok(job) = job_rx.recv() {
                    match job {
                        NativeJob::Generate {
                            prompt,
                            opts,
                            stream_tx,
                            reply,
                        } => {
                            let ids = engine.tokenizer.encode(&prompt, true);
                            let res = engine.generate_with_callback(&ids, &opts, |_id, delta| {
                                if let Some(tx) = &stream_tx {
                                    let _ = tx.send(Ok(delta.to_string()));
                                }
                            });
                            let mapped = res.map_err(|e| e.to_string());
                            if let (Err(e), Some(tx)) = (&mapped, &stream_tx) {
                                let _ = tx.send(Err(e.clone()));
                            }
                            let _ = reply.send(mapped);
                        }
                    }
                }
            })
            .map_err(|e| ServerError::Backend(format!("failed to spawn metal worker: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Mutex::new(job_tx),
                model: model_alias.into(),
                active_shard_bytes: shard1_bytes,
            }),
            Ok(Err(e)) => Err(ServerError::Backend(format!(
                "native Metal engine load failed: {e}"
            ))),
            Err(_) => Err(ServerError::Backend(
                "native Metal worker terminated during init".into(),
            )),
        }
    }

    /// Returns shard 1 byte length for accurate active-core reporting.
    #[must_use]
    pub fn active_shard_bytes(&self) -> u64 {
        self.active_shard_bytes
    }

    fn build_prompt_and_opts(req: &ChatCompletionRequest) -> (String, GenerateOptions) {
        let messages: Vec<ChatTemplateMessage> = req
            .messages
            .iter()
            .map(|m| {
                let content = m
                    .content
                    .as_ref()
                    .map(MessageContent::as_text_joined)
                    .unwrap_or_default();
                let tool_calls = m
                    .tool_calls
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|tc| {
                        let parsed_args =
                            serde_json::from_str::<Value>(&tc.function.arguments).ok();
                        let arguments = parsed_args
                            .as_ref()
                            .and_then(Value::as_object)
                            .map(|obj| {
                                obj.iter()
                                    .map(|(k, v)| {
                                        let vs = match v {
                                            Value::String(s) => s.clone(),
                                            other => other.to_string(),
                                        };
                                        (k.clone(), vs)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        ChatTemplateToolCall {
                            id: Some(tc.id.clone()),
                            name: tc.function.name.clone(),
                            arguments,
                        }
                    })
                    .collect();
                ChatTemplateMessage {
                    role: m.role.clone(),
                    content,
                    reasoning_content: m.reasoning_content.clone(),
                    tool_calls,
                    tool_call_id: m.tool_call_id.clone(),
                }
            })
            .collect();

        let tools: Vec<ChatTemplateTool> = req
            .tools
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|t| ChatTemplateTool {
                json: serde_json::to_string(t).unwrap_or_else(|_| "{}".into()),
            })
            .collect();

        let effort = req
            .chat_template_kwargs
            .as_ref()
            .and_then(|kw| {
                if let Some(e) = kw.get("reasoning_effort").and_then(Value::as_str) {
                    return Some(e);
                }
                match kw.get("enable_thinking").and_then(Value::as_bool) {
                    Some(false) => Some("off"),
                    Some(true) => Some("high"),
                    None => None,
                }
            })
            .unwrap_or("low");

        let reasoning_budget = req
            .chat_template_kwargs
            .as_ref()
            .and_then(|kw| kw.get("reasoning_budget").and_then(Value::as_u64))
            .map(|v| v as usize)
            .or(match effort {
                "off" => None,
                "low" => Some(512),
                "medium" => Some(1024),
                "high" => Some(2048),
                _ => Some(1024),
            });

        let prompt = render_qwen4_chat_prompt(&messages, &tools, effort, true, true);
        let opts = GenerateOptions {
            max_tokens: req.max_tokens.unwrap_or(512),
            temperature: req.temperature.unwrap_or(0.6),
            top_p: req.top_p.unwrap_or(0.95),
            top_k: req.top_k.unwrap_or(20),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            mtp_draft_k: 2,
            adaptive_mtp: true,
            reasoning_budget,
            seed: None,
        };
        (prompt, opts)
    }

    fn send_job(&self, job: NativeJob) -> Result<(), ServerError> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| ServerError::Backend("metal worker mutex poisoned".into()))?;
        guard
            .send(job)
            .map_err(|_| ServerError::Backend("metal worker channel closed".into()))
    }
}

#[cfg(target_os = "macos")]
#[async_trait]
impl InferenceBackend for NativeMetalBackend {
    fn name(&self) -> &str {
        "native-metal"
    }

    fn model_alias(&self) -> &str {
        &self.model
    }

    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError> {
        let (prompt, opts) = Self::build_prompt_and_opts(&req);
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.send_job(NativeJob::Generate {
            prompt,
            opts,
            stream_tx: None,
            reply: reply_tx,
        })?;
        let out = reply_rx
            .await
            .map_err(|_| ServerError::Backend("metal worker dropped reply".into()))?
            .map_err(ServerError::Backend)?;

        tracing::info!(
            prompt_tokens = out.prompt_tokens,
            cached_prompt_tokens = out.cached_prompt_tokens,
            completion_tokens = out.completion_tokens,
            ttft_ms = out.ttft_ms,
            prefill_tok_s = out.prefill_tok_s,
            decode_tok_s = out.decode_tok_s,
            mtp_drafted = out.mtp_drafted,
            mtp_accepted = out.mtp_accepted,
            reasoning_stop_reason = ?out.reasoning_stop_reason,
            phys_gib = out.phys_footprint_gib,
            "native-metal generation completed"
        );

        let parsed =
            parse_qwen_tool_calls(&out.text).unwrap_or(evon_sampler::ParsedAssistantOutput {
                reasoning: None,
                content: out.text.clone(),
                tool_calls: Vec::new(),
            });

        let mut finish_reason = out.finish_reason;
        let tool_calls = if !parsed.tool_calls.is_empty() {
            if let Some(tools) = req.tools.as_deref().filter(|t| !t.is_empty()) {
                let schemas: Vec<ToolSchemaRef> = tools
                    .iter()
                    .map(|t| ToolSchemaRef {
                        name: t.function.name.clone(),
                        parameters: t.function.parameters.clone().unwrap_or_else(|| json!({})),
                    })
                    .collect();
                for call in &parsed.tool_calls {
                    validate_tool_call_against_schema(call, &schemas)
                        .map_err(|e| ServerError::Backend(e.to_string()))?;
                }
            }
            finish_reason = "tool_calls".into();
            Some(
                parsed
                    .tool_calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, call)| ToolCall {
                        id: format!("call_evon_native_{idx}"),
                        r#type: "function".into(),
                        function: FunctionCall {
                            name: call.name,
                            arguments: call.arguments.to_string(),
                        },
                    })
                    .collect(),
            )
        } else {
            None
        };

        let content = if parsed.content.is_empty() && tool_calls.is_some() {
            None
        } else {
            Some(MessageContent::Text(parsed.content))
        };

        Ok(ChatCompletionResponse {
            id: "chatcmpl-evon-native".into(),
            object: "chat.completion".into(),
            model: req.model,
            choices: vec![CompletionChoice {
                index: 0,
                message: CompletionMessage {
                    role: "assistant".into(),
                    content,
                    reasoning_content: parsed.reasoning,
                    tool_calls,
                    tool_call_id: None,
                    name: None,
                },
                finish_reason,
            }],
            usage: Some(Usage {
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.completion_tokens,
                total_tokens: out.prompt_tokens + out.completion_tokens,
            }),
        })
    }

    async fn chat_completion_stream(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<Body, ServerError> {
        let (prompt, opts) = Self::build_prompt_and_opts(&req);
        let (stream_tx, stream_rx) = tokio::sync::mpsc::unbounded_channel();
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.send_job(NativeJob::Generate {
            prompt,
            opts,
            stream_tx: Some(stream_tx),
            reply: reply_tx,
        })?;

        let model = req.model;
        let state = (stream_rx, Some(reply_rx), true, false, model);
        let sse_stream = stream::unfold(
            state,
            |(mut rx, mut rep, mut first, mut done, model)| async move {
                if done {
                    return None;
                }
                match rx.recv().await {
                    Some(Ok(delta)) => {
                        let chunk = ChatCompletionChunk {
                            id: "chatcmpl-evon-native".into(),
                            object: "chat.completion.chunk".into(),
                            model: model.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: if first {
                                        Some("assistant".into())
                                    } else {
                                        None
                                    },
                                    content: Some(delta),
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                        };
                        first = false;
                        let line = format!(
                            "data: {}\n\n",
                            serde_json::to_string(&chunk).unwrap_or_default()
                        );
                        Some((
                            Ok::<String, std::io::Error>(line),
                            (rx, rep, first, done, model),
                        ))
                    }
                    Some(Err(err)) => {
                        done = true;
                        let line = format!("data: {{\"error\":{:?}}}\n\ndata: [DONE]\n\n", err);
                        Some((Ok(line), (rx, rep, first, done, model)))
                    }
                    None => {
                        done = true;
                        let finish = if let Some(r) = rep.take() {
                            r.await
                                .ok()
                                .and_then(Result::ok)
                                .map_or_else(|| "stop".to_string(), |o| o.finish_reason)
                        } else {
                            "stop".to_string()
                        };
                        let end_chunk = ChatCompletionChunk {
                            id: "chatcmpl-evon-native".into(),
                            object: "chat.completion.chunk".into(),
                            model: model.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: None,
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: Some(finish),
                            }],
                        };
                        let line = format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            serde_json::to_string(&end_chunk).unwrap_or_default()
                        );
                        Some((Ok(line), (rx, rep, first, done, model)))
                    }
                }
            },
        );
        Ok(Body::from_stream(sse_stream))
    }
}
