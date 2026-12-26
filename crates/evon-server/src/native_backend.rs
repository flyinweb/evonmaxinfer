//! Pure Rust + Metal `InferenceBackend` wrapping [`evon_metal::Qwen4NativeEngine`] on a
//! dedicated worker OS thread (zero `unsafe impl Send` for Metal objects).

#[cfg(target_os = "macos")]
use std::collections::VecDeque;
#[cfg(target_os = "macos")]
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(target_os = "macos")]
use std::sync::Mutex;
#[cfg(target_os = "macos")]
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
use evon_metal::{
    ContinuousBatchScheduler, GenerateOptions, GenerateOutput, Qwen4NativeEngine, BATCH_MAX,
    MAX_LOGITS_SLOTS,
};
#[cfg(target_os = "macos")]
use evon_sampler::{
    parse_qwen_tool_calls, validate_tool_call_against_schema, ReasoningBudgetSampler, StopReason,
    ToolSchemaRef,
};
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
struct ActiveRequest {
    request_id: u64,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    opts: GenerateOptions,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<Result<String, String>>>,
    reply: Option<tokio::sync::oneshot::Sender<Result<GenerateOutput, String>>>,
    rng: u64,
    started_at: Instant,
    first_token_at: Option<Instant>,
    prefill_ms: f64,
    prefill_tok_s: f64,
    generated: Vec<u32>,
    raw_bytes: Vec<u8>,
    emitted_len: usize,
    finish_reason: String,
    reasoning_sampler: Option<ReasoningBudgetSampler>,
}

#[cfg(target_os = "macos")]
impl ActiveRequest {
    fn format_stop(&self) -> Option<String> {
        self.reasoning_sampler.as_ref().and_then(|s| {
            s.last_stop_reason().map(|r| match r {
                StopReason::BudgetExhausted => "budget_exhausted".to_string(),
                StopReason::RepetitionLoop8Gram => "repetition_loop_8gram".to_string(),
            })
        })
    }

    fn emit_token(&mut self, engine: &Qwen4NativeEngine, tok: u32) {
        self.raw_bytes
            .extend_from_slice(engine.tokenizer.decode_token_bytes(tok));
        let full_str = String::from_utf8_lossy(&self.raw_bytes);
        if let Some(delta) = full_str.get(self.emitted_len..) {
            if !delta.is_empty() && !delta.ends_with('\u{FFFD}') {
                if let Some(tx) = &self.stream_tx {
                    let _ = tx.send(Ok(delta.to_string()));
                }
                self.emitted_len = full_str.len();
            }
        }
    }

    fn fail(mut self, err: String) {
        if let Some(tx) = self.stream_tx.take() {
            let _ = tx.send(Err(err.clone()));
        }
        if let Some(reply) = self.reply.take() {
            let _ = reply.send(Err(err));
        }
    }

    fn finish(mut self, engine: &Qwen4NativeEngine) {
        let decode_ms = self
            .first_token_at
            .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let decode_toks = self.generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 {
            (decode_toks as f64) / (decode_ms / 1e3)
        } else {
            0.0
        };
        let text = engine.tokenizer.decode(&self.generated, false);
        let out = GenerateOutput {
            completion_tokens: self.generated.len(),
            token_ids: self.generated.clone(),
            text,
            prompt_tokens: self.prompt_tokens,
            cached_prompt_tokens: self.cached_prompt_tokens,
            ttft_ms: self.prefill_ms,
            prefill_tok_s: self.prefill_tok_s,
            decode_ms,
            decode_tok_s,
            mtp_drafted: 0,
            mtp_accepted: 0,
            finish_reason: self.finish_reason.clone(),
            reasoning_stop_reason: self.format_stop(),
            phys_footprint_gib: Qwen4NativeEngine::phys_footprint_gib(),
        };
        // Drop stream_tx before sending reply so SSE observes EOF with final finish_reason.
        drop(self.stream_tx.take());
        if let Some(reply) = self.reply.take() {
            let _ = reply.send(Ok(out));
        }
    }
}

#[cfg(target_os = "macos")]
fn build_reasoning_sampler(
    engine: &Qwen4NativeEngine,
    prompt_tokens: &[u32],
    budget: usize,
) -> ReasoningBudgetSampler {
    let start_seq: Vec<i32> = engine
        .tokenizer
        .encode("<think>", true)
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let end_seq: Vec<i32> = engine
        .tokenizer
        .encode("</think>", true)
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let forced: Vec<i32> = engine
        .tokenizer
        .encode(
            "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n",
            true,
        )
        .into_iter()
        .map(|t| t as i32)
        .collect();
    let mut rs = ReasoningBudgetSampler::new(start_seq, end_seq, forced, budget);
    let tail_start = prompt_tokens.len().saturating_sub(16);
    for &pt in &prompt_tokens[tail_start..] {
        rs.accept(pt as i32, true);
    }
    rs
}

#[cfg(target_os = "macos")]
fn run_concurrent_worker(
    mut engine: Qwen4NativeEngine,
    job_rx: mpsc::Receiver<NativeJob>,
    max_slots: usize,
) {
    let mut scheduler = ContinuousBatchScheduler::new(max_slots, BATCH_MAX, 16);
    let mut pending: VecDeque<NativeJob> = VecDeque::new();
    let mut active: Vec<Option<ActiveRequest>> = (0..max_slots).map(|_| None).collect();
    let mut next_req_id = 1u64;

    loop {
        if scheduler.active_slots() == 0 && pending.is_empty() {
            match job_rx.recv() {
                Ok(job) => pending.push_back(job),
                Err(_) => break,
            }
        }
        while let Ok(job) = job_rx.try_recv() {
            pending.push_back(job);
        }

        // Admit waiting jobs into free slots.
        while scheduler.active_slots() < max_slots {
            let Some(job) = pending.pop_front() else {
                break;
            };
            let NativeJob::Generate {
                prompt,
                opts,
                stream_tx,
                reply,
            } = job;
            if opts.presence_penalty != 0.0 {
                let msg = format!(
                    "coding mode requires presence_penalty == 0.0, got {}",
                    opts.presence_penalty
                );
                if let Some(tx) = &stream_tx {
                    let _ = tx.send(Err(msg.clone()));
                }
                let _ = reply.send(Err(msg));
                continue;
            }
            let ids = engine.tokenizer.encode(&prompt, true);
            if ids.is_empty() {
                let msg = "empty prompt".to_string();
                if let Some(tx) = &stream_tx {
                    let _ = tx.send(Err(msg.clone()));
                }
                let _ = reply.send(Err(msg));
                continue;
            }
            if ids.len() >= engine.max_ctx() {
                let msg = format!(
                    "prompt length {} exceeds max_ctx {}",
                    ids.len(),
                    engine.max_ctx()
                );
                if let Some(tx) = &stream_tx {
                    let _ = tx.send(Err(msg.clone()));
                }
                let _ = reply.send(Err(msg));
                continue;
            }
            if opts.max_tokens == 0 {
                drop(stream_tx);
                let _ = reply.send(Ok(GenerateOutput {
                    token_ids: Vec::new(),
                    text: String::new(),
                    prompt_tokens: ids.len(),
                    cached_prompt_tokens: 0,
                    completion_tokens: 0,
                    ttft_ms: 0.0,
                    prefill_tok_s: 0.0,
                    decode_ms: 0.0,
                    decode_tok_s: 0.0,
                    mtp_drafted: 0,
                    mtp_accepted: 0,
                    finish_reason: "length".to_string(),
                    reasoning_stop_reason: None,
                    phys_footprint_gib: Qwen4NativeEngine::phys_footprint_gib(),
                }));
                continue;
            }

            let req_id = next_req_id;
            next_req_id += 1;
            let reasoning_sampler = opts
                .reasoning_budget
                .map(|b| build_reasoning_sampler(&engine, &ids, b));
            let rng = opts.seed.unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42)
                    .wrapping_add(req_id)
            });
            let prompt_len = ids.len();
            let max_tokens = opts.max_tokens;
            let Some(slot_id) = (0..max_slots).find(|&s| scheduler.slot(s).is_none()) else {
                pending.push_front(NativeJob::Generate {
                    prompt,
                    opts,
                    stream_tx,
                    reply,
                });
                break;
            };
            let cached_prefix = engine.attach_shared_prefix(slot_id, &ids).unwrap_or(0);
            if cached_prefix == 0 {
                engine.reset_slot(slot_id);
            }
            let Some(admitted_slot) =
                scheduler.admit_with_prefix(req_id, ids, cached_prefix, max_tokens)
            else {
                engine.reset_slot(slot_id);
                pending.push_front(NativeJob::Generate {
                    prompt,
                    opts,
                    stream_tx,
                    reply,
                });
                break;
            };
            debug_assert_eq!(admitted_slot, slot_id);
            active[slot_id] = Some(ActiveRequest {
                request_id: req_id,
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_prefix,
                opts,
                stream_tx,
                reply: Some(reply),
                rng,
                started_at: Instant::now(),
                first_token_at: None,
                prefill_ms: 0.0,
                prefill_tok_s: 0.0,
                generated: Vec::with_capacity(max_tokens.min(4096)),
                raw_bytes: Vec::new(),
                emitted_len: 0,
                finish_reason: "length".to_string(),
                reasoning_sampler,
            });
        }

        let plan = scheduler.plan_next_step();
        if plan.entries.is_empty() {
            continue;
        }
        let need_logits = plan.entries.iter().any(|e| {
            e.wants_logits
                && active[e.slot_id]
                    .as_ref()
                    .is_some_and(|r| r.opts.temperature > 0.0)
        });

        let step_res = engine.step_multislot(&plan.entries, need_logits);
        let outputs = match step_res {
            Ok(o) => o,
            Err(e) => {
                let msg = e.to_string();
                let mut fail_commits = Vec::new();
                for entry in &plan.entries {
                    if entry.wants_logits {
                        fail_commits.push((entry.slot_id, 0u32, true));
                    }
                }
                let _ = scheduler.commit_step(&plan, &fail_commits);
                for slot_opt in &mut active {
                    if let Some(req) = slot_opt.take() {
                        req.fail(msg.clone());
                    }
                }
                continue;
            }
        };

        let mut commit_outputs: Vec<(usize, u32, bool)> = Vec::with_capacity(outputs.len());
        for (slot_id, argmax_tok, logits_opt) in outputs {
            let Some(req) = active[slot_id].as_mut() else {
                continue;
            };
            let forced_tok = req
                .reasoning_sampler
                .as_ref()
                .and_then(ReasoningBudgetSampler::next_forced_token)
                .map(|t| t as u32);
            let next_tok = if let Some(ft) = forced_tok {
                ft
            } else if req.opts.temperature <= 0.0 {
                argmax_tok
            } else if let Some(logits) = logits_opt.as_deref() {
                Qwen4NativeEngine::sample_logits(logits, &req.opts, &mut req.rng)
            } else {
                argmax_tok
            };

            if req.first_token_at.is_none() {
                let now = Instant::now();
                let ttft_ms = (now - req.started_at).as_secs_f64() * 1e3;
                req.prefill_ms = ttft_ms;
                req.prefill_tok_s = (req.prompt_tokens as f64) / (ttft_ms / 1e3).max(1e-9);
                req.first_token_at = Some(now);
            }

            let is_eos = engine.tokenizer.is_eos(next_tok);
            let client_closed = req
                .stream_tx
                .as_ref()
                .is_some_and(tokio::sync::mpsc::UnboundedSender::is_closed);
            if is_eos {
                req.finish_reason = "stop".to_string();
            } else if !client_closed {
                req.generated.push(next_tok);
                req.emit_token(&engine, next_tok);
                if let Some(rs) = req.reasoning_sampler.as_mut() {
                    let utf8_ok = std::str::from_utf8(&req.raw_bytes).is_ok();
                    rs.accept(next_tok as i32, utf8_ok);
                }
            }

            let ctx_full = req.prompt_tokens + req.generated.len() + 1 >= engine.max_ctx();
            commit_outputs.push((slot_id, next_tok, is_eos || client_closed || ctx_full));
        }

        let finished_ids = scheduler.commit_step(&plan, &commit_outputs);
        // Capture full 64-token prefix snapshot when a fresh request finishes its last full page.
        for (sid, req_opt) in active.iter().enumerate().take(max_slots) {
            if let (Some(sl), Some(req)) = (scheduler.slot(sid), req_opt.as_ref()) {
                if sl.phase == evon_metal::SeqPhase::Prefill
                    && req.cached_prompt_tokens == 0
                    && sl.prompt_cursor >= 64
                    && sl.prompt_cursor.is_multiple_of(64)
                    && sl.prompt_tokens.len().saturating_sub(sl.prompt_cursor) < 64
                {
                    let _ = engine.capture_prefix_snapshot(sid);
                }
            }
        }
        for req_id in finished_ids {
            if let Some(pos) = active
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|r| r.request_id == req_id))
            {
                if let Some(req) = active[pos].take() {
                    req.finish(&engine);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl NativeMetalBackend {
    /// Loads both GGUF shards on a dedicated `"evon-metal-worker"` OS thread in single-slot mode.
    pub fn load(
        model_dir: impl Into<PathBuf>,
        model_alias: impl Into<String>,
        max_ctx: usize,
        kv_mode: QsaKvMode,
    ) -> Result<Self, ServerError> {
        Self::load_concurrent(model_dir, model_alias, max_ctx, kv_mode, 1)
    }

    /// Loads both GGUF shards on a dedicated `"evon-metal-worker"` OS thread supporting up to
    /// `max_concurrent` slots (`1` uses the single-stream MTP K=2 fast path; `> 1` enables the
    /// heterogeneous `ContinuousBatchScheduler` worker loop).
    pub fn load_concurrent(
        model_dir: impl Into<PathBuf>,
        model_alias: impl Into<String>,
        max_ctx: usize,
        kv_mode: QsaKvMode,
        max_concurrent: usize,
    ) -> Result<Self, ServerError> {
        let max_slots = max_concurrent.clamp(1, MAX_LOGITS_SLOTS);
        let dir = model_dir.into();
        let shard1_bytes = std::fs::metadata(dir.join("evon-00001-of-00002.gguf"))
            .map(|m| m.len())
            .unwrap_or(0);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let (job_tx, job_rx) = mpsc::channel::<NativeJob>();

        std::thread::Builder::new()
            .name("evon-metal-worker".into())
            .spawn(move || {
                let mut engine =
                    match Qwen4NativeEngine::load_concurrent(&dir, max_ctx, kv_mode, max_slots) {
                        Ok(e) => {
                            let _ = init_tx.send(Ok(()));
                            e
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                if max_slots > 1 {
                    run_concurrent_worker(engine, job_rx, max_slots);
                } else {
                    while let Ok(job) = job_rx.recv() {
                        match job {
                            NativeJob::Generate {
                                prompt,
                                opts,
                                stream_tx,
                                reply,
                            } => {
                                let ids = engine.tokenizer.encode(&prompt, true);
                                let res =
                                    engine.generate_with_callback(&ids, &opts, |_id, delta| {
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
