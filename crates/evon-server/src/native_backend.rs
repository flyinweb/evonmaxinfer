//! Pure Rust + Metal `InferenceBackend` wrapping [`evon_metal::Qwen4NativeEngine`] on a
//! dedicated worker OS thread (zero `unsafe impl Send` for Metal objects).

use evon_sampler::{
    parse_qwen_tool_calls_for_schemas, validate_tool_call_against_schema, ToolSchemaRef,
};
#[cfg(test)]
use serde_json::{json, Value};

use crate::protocol::{
    ChatCompletionChunk, ChatDelta, ChunkChoice, FunctionCallDelta, PromptTokensDetails,
    ToolCallDelta, Usage,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SsePhase {
    InThink,
    Body,
    InToolCalls,
}

fn partial_tag_len(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let idx = buf.len() - k;
        if buf.is_char_boundary(idx) && tag.starts_with(&buf[idx..]) {
            return k;
        }
    }
    0
}

fn encode_sse_chunk(chunk: &ChatCompletionChunk) -> String {
    format!(
        "data: {}\n\n",
        serde_json::to_string(chunk).unwrap_or_default()
    )
}

/// Incremental SSE state machine converting Qwen4 `<think>...</think>...<tool_call>...</tool_call>`
/// token deltas into OpenAI `chat.completion.chunk` events (`reasoning_content`, `content`,
/// validated `tool_calls`, and optional final `usage`).
pub struct QwenSseFramer {
    id: String,
    model: String,
    phase: SsePhase,
    pending: String,
    tool_buf: String,
    schemas: Vec<ToolSchemaRef>,
    include_usage: bool,
    single_tool_only: bool,
    sent_role: bool,
    stripped_leading_nl: bool,
}

impl QwenSseFramer {
    /// Creates a new framer matching Qwen4's prompt ending (`effort_is_off` starts in `Body`).
    #[must_use]
    pub fn new(
        model: String,
        effort_is_off: bool,
        schemas: Vec<ToolSchemaRef>,
        include_usage: bool,
    ) -> Self {
        Self {
            id: "chatcmpl-evon-native".to_string(),
            model,
            phase: if effort_is_off {
                SsePhase::Body
            } else {
                SsePhase::InThink
            },
            pending: String::new(),
            tool_buf: String::new(),
            schemas,
            include_usage,
            single_tool_only: false,
            sent_role: false,
            stripped_leading_nl: effort_is_off,
        }
    }

    /// Rejects multi-call responses when `parallel_tool_calls == false` (Issue `#39`).
    #[must_use]
    pub fn with_single_tool_only(mut self, single_tool_only: bool) -> Self {
        self.single_tool_only = single_tool_only;
        self
    }

    fn take_role(&mut self) -> Option<String> {
        if !self.sent_role {
            self.sent_role = true;
            Some("assistant".to_string())
        } else {
            None
        }
    }

    fn make_delta_sse(
        &mut self,
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<ToolCallDelta>>,
        finish_reason: Option<String>,
    ) -> String {
        let chunk = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_string(),
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: self.take_role(),
                    content,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason,
            }],
            usage: None,
        };
        encode_sse_chunk(&chunk)
    }

    /// Feeds one UTF-8 token delta and returns zero or more complete SSE frames.
    pub fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        match self.phase {
            SsePhase::InToolCalls => {
                // Issue #39: buffer entire `<tool_call>` until `finish()` so we never emit
                // a dangling empty-args stub before schema validation succeeds.
                self.tool_buf.push_str(delta);
                return out;
            }
            SsePhase::InThink | SsePhase::Body => {
                self.pending.push_str(delta);
            }
        }

        loop {
            match self.phase {
                SsePhase::InThink => {
                    const CLOSE: &str = "</think>";
                    if let Some(pos) = self.pending.find(CLOSE) {
                        let before = self.pending[..pos].to_string();
                        if !before.is_empty() {
                            out.push_str(&self.make_delta_sse(None, Some(before), None, None));
                        }
                        self.pending.drain(..pos + CLOSE.len());
                        self.phase = SsePhase::Body;
                        self.stripped_leading_nl = false;
                        continue;
                    }
                    let hold = partial_tag_len(&self.pending, CLOSE);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.pending[..emit_len].to_string();
                        self.pending.drain(..emit_len);
                        out.push_str(&self.make_delta_sse(None, Some(chunk), None, None));
                    }
                    break;
                }
                SsePhase::Body => {
                    if !self.stripped_leading_nl {
                        let trimmed = self.pending.trim_start_matches('\n');
                        let removed = self.pending.len() - trimmed.len();
                        if removed > 0 {
                            self.pending.drain(..removed);
                        }
                        if self.pending.is_empty() {
                            break;
                        }
                        self.stripped_leading_nl = true;
                    }
                    const TC_OPEN: &str = "<tool_call>";
                    if let Some(pos) = self.pending.find(TC_OPEN) {
                        let before = self.pending[..pos].to_string();
                        if !before.is_empty() {
                            out.push_str(&self.make_delta_sse(Some(before), None, None, None));
                        }
                        let rest = self.pending.split_off(pos);
                        self.pending.clear();
                        self.tool_buf.push_str(&rest);
                        self.phase = SsePhase::InToolCalls;
                        break;
                    }
                    let hold = partial_tag_len(&self.pending, TC_OPEN);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        let chunk = self.pending[..emit_len].to_string();
                        self.pending.drain(..emit_len);
                        out.push_str(&self.make_delta_sse(Some(chunk), None, None, None));
                    }
                    break;
                }
                SsePhase::InToolCalls => break,
            }
        }
        out
    }

    /// Flushes trailing buffered text, emits structured `tool_calls` before `finish_reason`,
    /// emits optional `usage`, and appends `data: [DONE]\n\n`.
    pub fn finish(
        &mut self,
        raw_finish_reason: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prompt_tokens: usize,
    ) -> String {
        let mut out = String::new();
        let mut finish_reason = raw_finish_reason.to_string();

        match self.phase {
            SsePhase::InThink => {
                if !self.pending.is_empty() {
                    let rem = std::mem::take(&mut self.pending);
                    out.push_str(&self.make_delta_sse(None, Some(rem), None, None));
                }
            }
            SsePhase::Body => {
                if !self.pending.is_empty() {
                    let rem = std::mem::take(&mut self.pending);
                    out.push_str(&self.make_delta_sse(Some(rem), None, None, None));
                }
            }
            SsePhase::InToolCalls => {
                let raw_tc = std::mem::take(&mut self.tool_buf);
                let parsed = parse_qwen_tool_calls_for_schemas(&raw_tc, &self.schemas).ok();
                if let Some(parsed) = parsed.filter(|p| !p.tool_calls.is_empty()) {
                    let single_ok = !self.single_tool_only || parsed.tool_calls.len() <= 1;
                    let valid = single_ok
                        && (self.schemas.is_empty()
                            || parsed.tool_calls.iter().all(|c| {
                                validate_tool_call_against_schema(c, &self.schemas).is_ok()
                            }));
                    if valid {
                        let deltas: Vec<ToolCallDelta> = parsed
                            .tool_calls
                            .into_iter()
                            .enumerate()
                            .map(|(idx, call)| {
                                let args_json = call.arguments_json_ordered();
                                ToolCallDelta {
                                    index: idx,
                                    id: Some(format!("call_evon_native_{idx}")),
                                    r#type: Some("function".to_string()),
                                    function: Some(FunctionCallDelta {
                                        name: Some(call.name),
                                        arguments: Some(args_json),
                                    }),
                                }
                            })
                            .collect();
                        out.push_str(&self.make_delta_sse(None, None, Some(deltas), None));
                        finish_reason = "tool_calls".to_string();
                    } else if !raw_tc.is_empty() {
                        out.push_str(&self.make_delta_sse(Some(raw_tc), None, None, None));
                    }
                } else if !raw_tc.is_empty() {
                    out.push_str(&self.make_delta_sse(Some(raw_tc), None, None, None));
                }
            }
        }

        // Emit final stop/tool_calls/length chunk.
        out.push_str(&self.make_delta_sse(None, None, None, Some(finish_reason)));

        if self.include_usage {
            let usage_chunk = ChatCompletionChunk {
                id: self.id.clone(),
                object: "chat.completion.chunk".to_string(),
                model: self.model.clone(),
                choices: Vec::new(),
                usage: Some(Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: Some(PromptTokensDetails {
                        cached_tokens: cached_prompt_tokens,
                    }),
                }),
            };
            out.push_str(&encode_sse_chunk(&usage_chunk));
        }

        out.push_str("data: [DONE]\n\n");
        out
    }
}

/// Finalizes non-streaming tool output with 1:1 parity against [`QwenSseFramer::finish`]:
/// emits validated `tool_calls` with `finish_reason = "tool_calls"`, or falls back to raw
/// post-`</think>` assistant text with `tool_calls = None` and original `finish_reason`
/// (zero empty-argument stubs, zero HTTP 500 on malformed/disallowed calls).
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn finalize_non_streaming_tool_output(
    raw_text: &str,
    raw_finish_reason: &str,
    schemas: &[ToolSchemaRef],
    single_tool_only: bool,
) -> (
    Option<String>,
    String,
    Option<Vec<evon_sampler::ParsedToolCall>>,
    String,
) {
    let raw_body = raw_text
        .split_once("</think>")
        .map_or(raw_text, |(_, after)| after)
        .trim_start_matches('\n');
    let parsed_opt = parse_qwen_tool_calls_for_schemas(raw_text, schemas).ok();
    if let Some(parsed) = parsed_opt {
        if !parsed.tool_calls.is_empty() {
            let single_ok = !single_tool_only || parsed.tool_calls.len() <= 1;
            let valid = single_ok
                && (schemas.is_empty()
                    || parsed
                        .tool_calls
                        .iter()
                        .all(|c| validate_tool_call_against_schema(c, schemas).is_ok()));
            if valid {
                return (
                    parsed.reasoning,
                    parsed.content,
                    Some(parsed.tool_calls),
                    "tool_calls".to_string(),
                );
            }
            return (
                parsed.reasoning,
                raw_body.to_string(),
                None,
                raw_finish_reason.to_string(),
            );
        }
        return (
            parsed.reasoning,
            parsed.content,
            None,
            raw_finish_reason.to_string(),
        );
    }
    (
        None,
        raw_body.to_string(),
        None,
        raw_finish_reason.to_string(),
    )
}

/// Returns `true` if `s` contains an algebraic power like `x^2` or `)^3`.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn has_algebraic_power(s: &str) -> bool {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] != b'^' {
            continue;
        }
        let mut l = i;
        while l > 0 && bytes[l - 1].is_ascii_whitespace() {
            l -= 1;
        }
        let mut r = i + 1;
        while r < bytes.len() && bytes[r].is_ascii_whitespace() {
            r += 1;
        }
        if r < bytes.len() && matches!(bytes[r], b'+' | b'-') {
            r += 1;
        }
        let left_ok = l > 0 && (bytes[l - 1].is_ascii_alphanumeric() || bytes[l - 1] == b')');
        let right_ok = r < bytes.len() && bytes[r].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Builds the general-purpose unprompted single-turn auto-tool grounding policy, appending
/// mathematical expression syntax clarification only when the prompt and tool schema warrant it.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn build_unprompted_auto_tool_policy(user_text: &str, tool_jsons: &[&str]) -> String {
    const BASE: &str = "Select the most specific function whose purpose and return value directly answer the exact quantity or action requested by the user. Use one call for one objective; treat background details as context, not extra tasks, and do not run preparatory or follow-up calls. Before calling, verify every argument against the user's words and parameter descriptions: include required fields and only optional fields requested or implied by the user; omit unspecified optional fields; preserve proper nouns, entity names, quoted text, and casing verbatim without expanding or abbreviating them; use exact schema types, units, formats, and enum values. Never invent unstated facts, measurements, or constants. If no provided function directly answers the exact request or essential input values are missing from the user's message, do not call any function—reply directly in one short sentence (under 25 words) without lists or explanations.";
    const MATH: &str = " For mathematical expression string arguments, rewrite ^ to ** for exponentiation and put spaces around binary + and - while preserving variable names, unless the parameter description explicitly requires another format.";
    let mut policy = BASE.to_string();
    if has_algebraic_power(user_text) && tool_jsons.iter().any(|j| schema_has_math_string_param(j))
    {
        policy.push_str(MATH);
    }
    policy
}

#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
fn schema_has_math_string_param(tool_json: &str) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(tool_json) else {
        return false;
    };
    let Some(props) = val
        .get("function")
        .and_then(|f| f.get("parameters"))
        .and_then(|p| p.get("properties"))
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    props.values().any(|spec| {
        let is_str = spec.get("type").and_then(serde_json::Value::as_str) == Some("string");
        if !is_str {
            return false;
        }
        let desc = spec
            .get("description")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        [
            "function",
            "expression",
            "polynomial",
            "equation",
            "formula",
        ]
        .iter()
        .any(|kw| desc.contains(kw))
    })
}

#[cfg(target_os = "macos")]
mod macos_backend {
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use async_trait::async_trait;
    use axum::body::Body;
    use evon_core::QsaKvMode;
    use evon_gguf::{
        render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool, ChatTemplateToolCall,
    };
    use evon_metal::{
        ContinuousBatchScheduler, GenerateOptions, GenerateOutput, PrefixCacheConfig,
        Qwen4NativeEngine, WarmupPrefixSpec, BATCH_MAX, MAX_LOGITS_SLOTS,
    };
    use evon_sampler::{
        parse_json_object_ordered, verify_structured_json, ReasoningBudgetSampler, StopReason,
        StructuredOutputSpec, ToolSchemaRef,
    };
    use futures_util::stream;
    use serde_json::{json, Value};

    use super::QwenSseFramer;
    use crate::protocol::{
        ChatCompletionRequest, ChatCompletionResponse, CompletionChoice, CompletionMessage,
        FunctionCall, MessageContent, PromptTokensDetails, RequestProvenance, ToolCall, Usage,
    };
    use crate::ttft::{
        canonical_tool_json, normalize_reasoning_effort, CartridgeSpec, TtftFramework,
    };
    use crate::{InferenceBackend, ServerError};

    enum NativeJob {
        Generate {
            prompt: String,
            sys_anchor_prompt: Option<String>,
            cache_scope: Option<String>,
            fit_output_to_context: bool,
            opts: Box<GenerateOptions>,
            stream_tx: Option<tokio::sync::mpsc::UnboundedSender<Result<String, String>>>,
            reply: tokio::sync::oneshot::Sender<Result<GenerateOutput, String>>,
        },
        Warmup {
            name: String,
            prompt: String,
            reply: tokio::sync::oneshot::Sender<Result<(usize, String, f64, u64), String>>,
        },
        Stats {
            reply: tokio::sync::oneshot::Sender<(usize, usize, u64, u64)>,
        },
    }

    /// Bounded ring buffer retaining opt-in per-request decode provenance without prompt text.
    const MAX_PROVENANCE_RING: usize = 64;

    /// Native pure Rust + Metal inference backend served by a single dedicated worker thread.
    pub struct NativeMetalBackend {
        tx: Mutex<mpsc::Sender<NativeJob>>,
        model: String,
        max_ctx: usize,
        active_shard_bytes: u64,
        ttft: Arc<TtftFramework>,
        provenance: Arc<Mutex<VecDeque<RequestProvenance>>>,
    }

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
                decode_mode: "target_only".to_string(),
                token_sources: vec![
                    "target".to_string();
                    self.generated
                        .len()
                        .min(evon_metal::MAX_TOKEN_PROVENANCE_ENTRIES)
                ],
                token_sources_truncated: self.generated.len()
                    > evon_metal::MAX_TOKEN_PROVENANCE_ENTRIES,
            };
            drop(self.stream_tx.take());
            if let Some(reply) = self.reply.take() {
                let _ = reply.send(Ok(out));
            }
        }
    }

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

    fn run_warmup_job(
        engine: &mut Qwen4NativeEngine,
        name: String,
        prompt: String,
    ) -> Result<(usize, String, f64, u64), String> {
        let tokens = engine.tokenizer.encode(&prompt, true);
        let spec = WarmupPrefixSpec { name, tokens };
        let reps = engine.warmup_prefixes(&[spec]).map_err(|e| e.to_string())?;
        let r = reps
            .into_iter()
            .next()
            .ok_or_else(|| "empty warmup report".to_string())?;
        Ok((
            r.cached_tokens,
            r.source.to_string(),
            r.elapsed_ms,
            r.file_bytes,
        ))
    }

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

            while scheduler.active_slots() < max_slots {
                let Some(job) = pending.pop_front() else {
                    break;
                };
                let (prompt, mut opts, fit_output_to_context, stream_tx, reply) = match job {
                    NativeJob::Stats { reply } => {
                        let st = engine.prefix_cache_stats();
                        let _ = reply.send((
                            st.nvme_entries,
                            st.pinned_cartridges,
                            st.nvme_bytes,
                            st.max_ssd_bytes,
                        ));
                        continue;
                    }
                    NativeJob::Warmup {
                        name,
                        prompt,
                        reply,
                    } => {
                        let _ = reply.send(run_warmup_job(&mut engine, name, prompt));
                        continue;
                    }
                    NativeJob::Generate {
                        prompt,
                        opts,
                        fit_output_to_context,
                        stream_tx,
                        reply,
                        ..
                    } => (prompt, *opts, fit_output_to_context, stream_tx, reply),
                };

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
                        "context_length_exceeded: prompt length {} exceeds max_ctx {}",
                        ids.len(),
                        engine.max_ctx()
                    );
                    if let Some(tx) = &stream_tx {
                        let _ = tx.send(Err(msg.clone()));
                    }
                    let _ = reply.send(Err(msg));
                    continue;
                }
                if fit_output_to_context {
                    opts.max_tokens = opts
                        .max_tokens
                        .min(engine.max_ctx().saturating_sub(ids.len() + 1).max(1));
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
                        decode_mode: "target_only".to_string(),
                        token_sources: Vec::new(),
                        token_sources_truncated: false,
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
                        sys_anchor_prompt: None,
                        cache_scope: None,
                        fit_output_to_context,
                        opts: Box::new(opts),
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
                        sys_anchor_prompt: None,
                        cache_scope: None,
                        fit_output_to_context,
                        opts: Box::new(opts),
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

    fn map_worker_err(err: String) -> ServerError {
        if let Some(msg) = err.strip_prefix("context_length_exceeded:") {
            ServerError::ContextLengthExceeded(msg.trim().to_string())
        } else {
            ServerError::Backend(err)
        }
    }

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

        /// Loads both GGUF shards supporting up to `max_concurrent` slots (TTFT warmup disabled).
        pub fn load_concurrent(
            model_dir: impl Into<PathBuf>,
            model_alias: impl Into<String>,
            max_ctx: usize,
            kv_mode: QsaKvMode,
            max_concurrent: usize,
        ) -> Result<Self, ServerError> {
            Self::load_with_ttft(
                model_dir,
                model_alias,
                max_ctx,
                kv_mode,
                max_concurrent,
                Arc::new(TtftFramework::disabled()),
            )
        }

        /// Loads both GGUF shards with [`TtftFramework`] NVMe `EVONSNAP` v2 storage and eager
        /// startup cartridge pre-warming completed **before** HTTP listening begins.
        pub fn load_with_ttft(
            model_dir: impl Into<PathBuf>,
            model_alias: impl Into<String>,
            max_ctx: usize,
            kv_mode: QsaKvMode,
            max_concurrent: usize,
            ttft: Arc<TtftFramework>,
        ) -> Result<Self, ServerError> {
            let max_slots = max_concurrent.clamp(1, MAX_LOGITS_SLOTS);
            let dir = model_dir.into();
            let shard1_bytes = std::fs::metadata(dir.join("evon-00001-of-00002.gguf"))
                .map(|m| m.len())
                .unwrap_or(0);
            let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
            let (job_tx, job_rx) = mpsc::channel::<NativeJob>();
            let ttft_worker = Arc::clone(&ttft);

            std::thread::Builder::new()
                .name("evon-metal-worker".into())
                .spawn(move || {
                    let mut engine =
                        match Qwen4NativeEngine::load_concurrent(&dir, max_ctx, kv_mode, max_slots)
                        {
                            Ok(e) => e,
                            Err(e) => {
                                let _ = init_tx.send(Err(e.to_string()));
                                return;
                            }
                        };

                    tracing::info!(
                        device = %engine.device_name(),
                        chip_profile = engine.chip_profile().as_str(),
                        max_ctx = engine.max_ctx(),
                        max_slots,
                        "native Metal engine loaded"
                    );

                    // Eagerly attach 20 GiB NVMe cache & pre-compile starter cartridges before serving.
                    if max_slots == 1 {
                        if let Some(cache_dir) = ttft_worker.config().cache_dir.clone() {
                            let cfg = PrefixCacheConfig {
                                snapshot_dir: Some(cache_dir),
                                max_ssd_bytes: ttft_worker.config().max_ssd_bytes,
                                hot_ram_budget_bytes: 0,
                                max_active_core_gib: 12.0,
                            };
                            if let Err(e) = engine.configure_prefix_cache(cfg) {
                                let _ = init_tx.send(Err(e.to_string()));
                                return;
                            }
                            let carts = ttft_worker.startup_cartridges();
                            if !carts.is_empty() {
                                let specs: Vec<WarmupPrefixSpec> = carts
                                    .into_iter()
                                    .map(|c| {
                                        let prompt = c.render_prompt();
                                        let tokens = engine.tokenizer.encode(&prompt, true);
                                        WarmupPrefixSpec { name: c.id, tokens }
                                    })
                                    .collect();
                                let t0 = Instant::now();
                                match engine.warmup_prefixes(&specs) {
                                    Ok(reports) => {
                                        let warmup_ms = t0.elapsed().as_secs_f64() * 1e3;
                                        ttft_worker.record_startup_warmup_ms(warmup_ms);
                                        let st = engine.prefix_cache_stats();
                                        tracing::info!(
                                            cartridges = reports.len(),
                                            warmup_ms = format!("{warmup_ms:.1}"),
                                            nvme_entries = st.nvme_entries,
                                            pinned = st.pinned_cartridges,
                                            nvme_mb = format!("{:.1}", st.nvme_bytes as f64 / (1024.0 * 1024.0)),
                                            "TTFT startup cartridge warmup completed"
                                        );
                                    }
                                    Err(e) => {
                                        let _ = init_tx.send(Err(e.to_string()));
                                        return;
                                    }
                                }
                            }
                        }
                    }

                    let _ = init_tx.send(Ok(()));

                    if max_slots > 1 {
                        run_concurrent_worker(engine, job_rx, max_slots);
                    } else {
                        while let Ok(job) = job_rx.recv() {
                            match job {
                                NativeJob::Stats { reply } => {
                                    let st = engine.prefix_cache_stats();
                                    let _ = reply.send((
                                        st.nvme_entries,
                                        st.pinned_cartridges,
                                        st.nvme_bytes,
                                        st.max_ssd_bytes,
                                    ));
                                }
                                NativeJob::Warmup {
                                    name,
                                    prompt,
                                    reply,
                                } => {
                                    let _ = reply.send(run_warmup_job(&mut engine, name, prompt));
                                }
                                NativeJob::Generate {
                                    prompt,
                                    sys_anchor_prompt,
                                    cache_scope,
                                    fit_output_to_context,
                                    mut opts,
                                    stream_tx,
                                    reply,
                                } => {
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
                                            "context_length_exceeded: prompt length {} exceeds max_ctx {}",
                                            ids.len(),
                                            engine.max_ctx()
                                        );
                                        if let Some(tx) = &stream_tx {
                                            let _ = tx.send(Err(msg.clone()));
                                        }
                                        let _ = reply.send(Err(msg));
                                        continue;
                                    }
                                    if fit_output_to_context {
                                        opts.max_tokens = opts.max_tokens.min(
                                            engine.max_ctx().saturating_sub(ids.len() + 1).max(1),
                                        );
                                    }
                                    let user_anchor_tokens = sys_anchor_prompt
                                        .as_deref()
                                        .map(|sp| engine.tokenizer.encode(sp, true).len());
                                    let res = engine.generate_with_scope_and_callback(
                                        &ids,
                                        opts.as_ref(),
                                        cache_scope.as_deref(),
                                        user_anchor_tokens,
                                        |_id, delta| {
                                            if let Some(tx) = &stream_tx {
                                                let _ = tx.send(Ok(delta.to_string()));
                                            }
                                        },
                                    );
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
                    max_ctx,
                    active_shard_bytes: shard1_bytes,
                    ttft,
                    provenance: Arc::new(Mutex::new(VecDeque::new())),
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

        /// Returns a recorded opt-in provenance entry by `request_id`.
        #[must_use]
        pub fn get_provenance(&self, request_id: &str) -> Option<RequestProvenance> {
            self.provenance
                .lock()
                .ok()
                .and_then(|ring| ring.iter().find(|p| p.request_id == request_id).cloned())
        }

        fn store_provenance(
            ring: &Mutex<VecDeque<RequestProvenance>>,
            request_id: String,
            opts: &GenerateOptions,
            out: &GenerateOutput,
        ) {
            let token_path: String = out
                .token_sources
                .iter()
                .map(|s| match s.as_str() {
                    "target" => 'T',
                    "draft" => 'D',
                    "forced" => 'F',
                    _ => '?',
                })
                .collect();
            let entry = RequestProvenance {
                request_id,
                decode_mode: out.decode_mode.clone(),
                prompt_tokens: out.prompt_tokens,
                cached_prompt_tokens: out.cached_prompt_tokens,
                completion_tokens: out.completion_tokens,
                speculative_proposed: Some(out.mtp_drafted),
                speculative_drafted: Some(out.mtp_drafted),
                speculative_accepted: Some(out.mtp_accepted),
                lookup_accepted: None,
                lookup_status: "unsupported".to_string(),
                expert_routing_status: "unavailable_gpu_resident".to_string(),
                expert_path: None,
                ordered_sources: out.token_sources.clone(),
                sources_truncated: out.token_sources_truncated,
                sources_total: out.completion_tokens,
                token_path,
                mtp_draft_k: Some(opts.mtp_draft_k),
                adaptive_mtp: Some(opts.adaptive_mtp),
                finish_reason: out.finish_reason.clone(),
                ttft_ms: Some(out.ttft_ms),
                decode_ms: Some(out.decode_ms),
                decode_tok_s: Some(out.decode_tok_s),
            };
            if let Ok(mut g) = ring.lock() {
                if g.len() >= MAX_PROVENANCE_RING {
                    g.pop_front();
                }
                g.push_back(entry);
            }
        }

        fn extract_stop_sequences(stop: Option<&Value>) -> Vec<String> {
            match stop {
                Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect(),
                _ => Vec::new(),
            }
        }

        fn build_prompt_and_opts(
            req: &ChatCompletionRequest,
            spec: StructuredOutputSpec,
        ) -> (String, Option<String>, &'static str, GenerateOptions) {
            let mut messages: Vec<ChatTemplateMessage> = req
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
                            let arguments = parse_json_object_ordered(&tc.function.arguments)
                                .map(|pairs| {
                                    pairs
                                        .into_iter()
                                        .map(|(k, v)| {
                                            let vs = match v {
                                                Value::String(s) => s,
                                                other => other.to_string(),
                                            };
                                            (k, vs)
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
                    json: canonical_tool_json(t),
                })
                .collect();

            let effort = if spec.is_json() {
                // Issue #31: force Qwen4 `<think></think>` closure so constrained JSON starts at token 0
                // and QwenSseFramer emits directly in `Body` phase even if caller sent reasoning_effort.
                "off"
            } else if let Some(ref raw) = req.reasoning_effort {
                normalize_reasoning_effort(Some(raw))
            } else {
                req.chat_template_kwargs
                    .as_ref()
                    .and_then(|kw| {
                        if let Some(e) = kw.get("reasoning_effort").and_then(Value::as_str) {
                            return Some(normalize_reasoning_effort(Some(e)));
                        }
                        match kw.get("enable_thinking").and_then(Value::as_bool) {
                            Some(false) => Some("off"),
                            Some(true) => Some("high"),
                            None => None,
                        }
                    })
                    .unwrap_or("low")
            };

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

            let leading_sys: Vec<ChatTemplateMessage> = messages
                .iter()
                .take_while(|m| {
                    m.role == "system"
                        || m.role == "developer"
                        || (m.role == "user" && m.content.starts_with("<system-reminder>\n"))
                })
                .cloned()
                .collect();
            let sys_anchor_prompt = if !tools.is_empty() || !leading_sys.is_empty() {
                Some(render_qwen4_chat_prompt(
                    &leading_sys,
                    &tools,
                    effort,
                    true,
                    false,
                ))
            } else {
                None
            };

            // Issue #32 fix: when a tool-followup request carries NO caller system message and NO
            // response_format (e.g. EvonWork startup receipt check after read_ci_run), insert an
            // unfenced-JSON system instruction right after `# Tools` while leaving `sys_anchor_prompt`
            // anchored on the unmodified `# Tools` block so Turn 1 and Turn 2 still share prefix cache,
            // and leaving caller system prompts / Work sessions untouched.
            let has_caller_system = messages
                .iter()
                .any(|m| m.role == "system" || m.role == "developer");
            let has_tool_result = messages.iter().any(|m| m.role == "tool");
            if has_tool_result && !has_caller_system && !spec.is_json() {
                messages.insert(
                    0,
                    ChatTemplateMessage {
                        role: "system".to_string(),
                        content: "When the user asks for JSON after a tool result, return the raw JSON value directly without Markdown code fences (no ```json or ```) and without preamble.".to_string(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                    },
                );
            }

            // Issue #31: after computing sys_anchor_prompt (preserving `# Tools` / Work prefix cache),
            // instruct the model on the exact JSON / JSON Schema contract without Markdown or commentary.
            if spec.is_json() {
                let mut instruction =
                    "Output exactly one JSON object without Markdown or commentary.".to_string();
                if let Some(schema_val) = req
                    .response_format
                    .as_ref()
                    .and_then(|rf| rf.get("json_schema"))
                    .and_then(|js| js.get("schema"))
                {
                    if let Ok(compact) = serde_json::to_string(schema_val) {
                        instruction.push_str(" Match this JSON Schema exactly: ");
                        instruction.push_str(&compact);
                    }
                }
                if let Some(first) = messages
                    .first_mut()
                    .filter(|m| m.role == "system" || m.role == "developer")
                {
                    if !first.content.is_empty() {
                        first.content.push_str("\n\n");
                    }
                    first.content.push_str(&instruction);
                } else {
                    messages.insert(
                        0,
                        ChatTemplateMessage {
                            role: "system".to_string(),
                            content: instruction,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        },
                    );
                }
            }

            let ban_tool_calls = spec.is_json()
                || req
                    .tool_choice
                    .as_ref()
                    .is_some_and(crate::protocol::ToolChoice::is_none_mode);

            // Issue #39: for unprompted single-turn user auto-tool requests (no caller system
            // message, no tool results, not JSON mode, no forced tool_choice), inject a concise
            // general-purpose tool-grounding & non-call abstention policy AFTER sys_anchor_prompt
            // so `# Tools` prefix caching stays untouched. Multi-turn / caller-system prompts
            // (including 32K Agent/Code, pi-agent, deepseek-harness, and EvonWork Work) are
            // completely untouched.
            let is_unprompted_first_user_auto_tool = !tools.is_empty()
                && !has_caller_system
                && !has_tool_result
                && !spec.is_json()
                && !ban_tool_calls
                && req
                    .tool_choice
                    .as_ref()
                    .and_then(crate::protocol::ToolChoice::forced_name)
                    .is_none()
                && messages.len() == 1
                && messages[0].role == "user";
            if is_unprompted_first_user_auto_tool {
                let tool_jsons: Vec<&str> = tools.iter().map(|t| t.json.as_str()).collect();
                let policy =
                    super::build_unprompted_auto_tool_policy(&messages[0].content, &tool_jsons);
                messages.insert(
                    0,
                    ChatTemplateMessage {
                        role: "system".to_string(),
                        content: policy,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                    },
                );
            } else if req.parallel_tool_calls == Some(false)
                && !tools.is_empty()
                && !ban_tool_calls
                && !spec.is_json()
            {
                const SINGLE: &str = "Emit at most one tool call in this turn.";
                if let Some(first) = messages
                    .first_mut()
                    .filter(|m| m.role == "system" || m.role == "developer")
                {
                    if !first.content.is_empty() {
                        first.content.push_str("\n\n");
                    }
                    first.content.push_str(SINGLE);
                } else {
                    messages.insert(
                        0,
                        ChatTemplateMessage {
                            role: "system".to_string(),
                            content: SINGLE.to_string(),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        },
                    );
                }
            }

            let target_only = req.force_target_only
                || ((spec.is_json() || ban_tool_calls) && req.temperature.unwrap_or(0.6) > 0.0);
            let stop_sequences = Self::extract_stop_sequences(req.stop.as_ref());
            let prompt = render_qwen4_chat_prompt(&messages, &tools, effort, true, true);
            let json_constraint = spec.is_json().then_some(spec);
            let opts = GenerateOptions {
                max_tokens: req.max_tokens.or(req.max_completion_tokens).unwrap_or(512),
                temperature: req.temperature.unwrap_or(0.6),
                top_p: req.top_p.unwrap_or(0.95),
                top_k: req.top_k.unwrap_or(20),
                presence_penalty: req.presence_penalty.unwrap_or(0.0),
                mtp_draft_k: if target_only { 0 } else { 5 },
                adaptive_mtp: !target_only,
                reasoning_budget: if json_constraint.is_some() {
                    None
                } else {
                    reasoning_budget
                },
                seed: None,
                json_constraint,
                ban_tool_calls,
                stop_sequences,
            };
            (prompt, sys_anchor_prompt, effort, opts)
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

    #[async_trait]
    impl InferenceBackend for NativeMetalBackend {
        fn name(&self) -> &str {
            "native-metal"
        }

        fn model_alias(&self) -> &str {
            &self.model
        }

        fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        fn request_provenance(&self, request_id: &str) -> Option<RequestProvenance> {
            self.get_provenance(request_id)
        }

        async fn prefix_cache_stats(&self) -> (usize, usize, u64, u64) {
            let (tx, rx) = tokio::sync::oneshot::channel();
            if self.send_job(NativeJob::Stats { reply: tx }).is_err() {
                return (0, 0, 0, 0);
            }
            rx.await.unwrap_or((0, 0, 0, 0))
        }

        async fn warmup_cartridge(
            &self,
            spec: CartridgeSpec,
        ) -> Result<(usize, String, f64, u64), ServerError> {
            let prompt = spec.render_prompt();
            let (tx, rx) = tokio::sync::oneshot::channel();
            self.send_job(NativeJob::Warmup {
                name: spec.id,
                prompt,
                reply: tx,
            })?;
            rx.await
                .map_err(|_| ServerError::Backend("metal worker dropped warmup reply".into()))?
                .map_err(map_worker_err)
        }

        async fn chat_completion(
            &self,
            req: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, ServerError> {
            let spec = StructuredOutputSpec::from_response_format(req.response_format.as_ref())
                .map_err(|e| ServerError::InvalidJsonSchema(e.to_string()))?;
            let is_json_mode = spec.is_json();
            let (prompt, sys_anchor_prompt, _effort, opts) =
                Self::build_prompt_and_opts(&req, spec.clone());
            let opts_snap = opts.clone();
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            self.send_job(NativeJob::Generate {
                prompt,
                sys_anchor_prompt,
                cache_scope: req.prompt_cache_key.clone(),
                fit_output_to_context: req.fit_output_to_context,
                opts: Box::new(opts),
                stream_tx: None,
                reply: reply_tx,
            })?;
            let out = reply_rx
                .await
                .map_err(|_| ServerError::Backend("metal worker dropped reply".into()))?
                .map_err(map_worker_err)?;

            self.ttft.record_cache_reuse(out.cached_prompt_tokens);
            if req.record_provenance {
                if let Some(ref rid) = req.request_id {
                    Self::store_provenance(&self.provenance, rid.clone(), &opts_snap, &out);
                }
            }

            tracing::info!(
                prompt_tokens = out.prompt_tokens,
                cached_prompt_tokens = out.cached_prompt_tokens,
                completion_tokens = out.completion_tokens,
                ttft_ms = out.ttft_ms,
                prefill_tok_s = out.prefill_tok_s,
                decode_tok_s = out.decode_tok_s,
                mtp_drafted = out.mtp_drafted,
                mtp_accepted = out.mtp_accepted,
                decode_mode = %out.decode_mode,
                reasoning_stop_reason = ?out.reasoning_stop_reason,
                phys_gib = out.phys_footprint_gib,
                "native-metal generation completed"
            );

            let single_tool_only = req.parallel_tool_calls == Some(false);
            let schemas: Vec<ToolSchemaRef> = if is_json_mode {
                Vec::new()
            } else {
                req.tools
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|t| ToolSchemaRef {
                        name: t.function.name.clone(),
                        parameters: t.function.parameters.clone().unwrap_or_else(|| json!({})),
                    })
                    .collect()
            };
            let (reasoning, parsed_content, validated_calls, finish_reason) = if is_json_mode {
                if out.finish_reason != "stop" {
                    return Err(ServerError::StructuredOutputInvalid(
                        "structured output truncated before stop".into(),
                    ));
                }
                let raw_body = out
                    .text
                    .split_once("</think>")
                    .map_or(out.text.as_str(), |(_, after)| after)
                    .trim();
                verify_structured_json(raw_body, &spec)
                    .map_err(|e| ServerError::StructuredOutputInvalid(e.to_string()))?;
                (None, raw_body.to_string(), None, out.finish_reason)
            } else {
                super::finalize_non_streaming_tool_output(
                    &out.text,
                    &out.finish_reason,
                    &schemas,
                    single_tool_only,
                )
            };

            let tool_calls = validated_calls.map(|calls| {
                calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, call)| {
                        let args_json = call.arguments_json_ordered();
                        ToolCall {
                            id: format!("call_evon_native_{idx}"),
                            r#type: "function".into(),
                            function: FunctionCall {
                                name: call.name,
                                arguments: args_json,
                            },
                        }
                    })
                    .collect::<Vec<_>>()
            });

            let content = if parsed_content.is_empty() && tool_calls.is_some() {
                None
            } else {
                Some(MessageContent::Text(parsed_content))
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
                        reasoning_content: reasoning,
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
                    prompt_tokens_details: Some(PromptTokensDetails {
                        cached_tokens: out.cached_prompt_tokens,
                    }),
                }),
            })
        }

        async fn chat_completion_stream(
            &self,
            req: ChatCompletionRequest,
        ) -> Result<Body, ServerError> {
            let spec = StructuredOutputSpec::from_response_format(req.response_format.as_ref())
                .map_err(|e| ServerError::InvalidJsonSchema(e.to_string()))?;
            let is_json_mode = spec.is_json();
            let (prompt, sys_anchor_prompt, effort, opts) =
                Self::build_prompt_and_opts(&req, spec.clone());
            let opts_snap = opts.clone();
            let rec_prov = req.record_provenance;
            let req_id_opt = req.request_id.clone();
            let prov_ring = Arc::clone(&self.provenance);
            let include_usage = req
                .stream_options
                .as_ref()
                .and_then(|so| so.get("include_usage"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let schemas: Vec<ToolSchemaRef> = if is_json_mode {
                Vec::new()
            } else {
                req.tools
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|t| ToolSchemaRef {
                        name: t.function.name.clone(),
                        parameters: t.function.parameters.clone().unwrap_or_else(|| json!({})),
                    })
                    .collect()
            };
            let (stream_tx, stream_rx) = tokio::sync::mpsc::unbounded_channel();
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            self.send_job(NativeJob::Generate {
                prompt,
                sys_anchor_prompt,
                cache_scope: req.prompt_cache_key.clone(),
                fit_output_to_context: req.fit_output_to_context,
                opts: Box::new(opts),
                stream_tx: Some(stream_tx),
                reply: reply_tx,
            })?;

            let single_tool_only = req.parallel_tool_calls == Some(false);
            let framer = QwenSseFramer::new(req.model, effort == "off", schemas, include_usage)
                .with_single_tool_only(single_tool_only);
            let ttft = Arc::clone(&self.ttft);
            let state = (
                stream_rx,
                Some(reply_rx),
                framer,
                false,
                ttft,
                String::new(),
                spec,
                prov_ring,
                rec_prov,
                req_id_opt,
                opts_snap,
            );
            let sse_stream = stream::unfold(
                state,
                |(
                    mut rx,
                    mut rep,
                    mut framer,
                    mut done,
                    ttft,
                    mut full_text,
                    spec,
                    prov_ring,
                    rec_prov,
                    req_id_opt,
                    opts_snap,
                )| async move {
                    if done {
                        return None;
                    }
                    loop {
                        match rx.recv().await {
                            Some(Ok(delta)) => {
                                if spec.is_json() {
                                    full_text.push_str(&delta);
                                }
                                let sse = framer.push(&delta);
                                if !sse.is_empty() {
                                    return Some((
                                        Ok::<String, std::io::Error>(sse),
                                        (
                                            rx, rep, framer, done, ttft, full_text, spec,
                                            prov_ring, rec_prov, req_id_opt, opts_snap,
                                        ),
                                    ));
                                }
                            }
                            Some(Err(err)) => {
                                done = true;
                                let line = format!(
                                    "data: {}\n\ndata: [DONE]\n\n",
                                    json!({"error": {"message": err, "type": "server_error"}})
                                );
                                return Some((
                                    Ok(line),
                                    (
                                        rx, rep, framer, done, ttft, full_text, spec, prov_ring,
                                        rec_prov, req_id_opt, opts_snap,
                                    ),
                                ));
                            }
                            None => {
                                done = true;
                                let (finish, pt, ct, cached) = if let Some(r) = rep.take() {
                                    r.await.ok().and_then(Result::ok).map_or_else(
                                        || ("stop".to_string(), 0, 0, 0),
                                        |o| {
                                            ttft.record_cache_reuse(o.cached_prompt_tokens);
                                            if rec_prov {
                                                if let Some(ref rid) = req_id_opt {
                                                    Self::store_provenance(
                                                        &prov_ring,
                                                        rid.clone(),
                                                        &opts_snap,
                                                        &o,
                                                    );
                                                }
                                            }
                                            (
                                                o.finish_reason,
                                                o.prompt_tokens,
                                                o.completion_tokens,
                                                o.cached_prompt_tokens,
                                            )
                                        },
                                    )
                                } else {
                                    ("stop".to_string(), 0, 0, 0)
                                };
                                if spec.is_json() {
                                    if finish != "stop" {
                                        let err_line = format!(
                                            "data: {}\n\ndata: [DONE]\n\n",
                                            json!({"error": {"message": "structured_output_invalid: structured output truncated before stop", "type": "server_error", "code": "structured_output_invalid"}})
                                        );
                                        return Some((
                                            Ok(err_line),
                                            (
                                                rx, rep, framer, done, ttft, full_text, spec,
                                                prov_ring, rec_prov, req_id_opt, opts_snap,
                                            ),
                                        ));
                                    }
                                    let body = full_text
                                        .split_once("</think>")
                                        .map_or(full_text.as_str(), |(_, after)| after)
                                        .trim();
                                    if let Err(e) = verify_structured_json(body, &spec) {
                                        let err_line = format!(
                                            "data: {}\n\ndata: [DONE]\n\n",
                                            json!({"error": {"message": e.to_string(), "type": "server_error", "code": "structured_output_invalid"}})
                                        );
                                        return Some((
                                            Ok(err_line),
                                            (
                                                rx, rep, framer, done, ttft, full_text, spec,
                                                prov_ring, rec_prov, req_id_opt, opts_snap,
                                            ),
                                        ));
                                    }
                                }
                                let line = framer.finish(&finish, pt, ct, cached);
                                return Some((
                                    Ok(line),
                                    (
                                        rx, rep, framer, done, ttft, full_text, spec, prov_ring,
                                        rec_prov, req_id_opt, opts_snap,
                                    ),
                                ));
                            }
                        }
                    }
                },
            );
            Ok(Body::from_stream(sse_stream))
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_backend::NativeMetalBackend;

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_sse_events(raw: &str) -> Vec<Value> {
        raw.split("\n\n")
            .filter_map(|blk| blk.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str::<Value>(d).expect("valid SSE JSON"))
            .collect()
    }

    #[test]
    fn issue39_sse_framer_emits_no_stub_on_invalid_tool_call() {
        let schemas = vec![ToolSchemaRef {
            name: "forest_growth_forecast".into(),
            parameters: json!({
                "type": "object",
                "required": ["include_human_impact", "years"],
                "properties": {
                    "include_human_impact": {"type": "boolean"},
                    "years": {"type": "integer"}
                }
            }),
        }];
        let mut f_bad = QwenSseFramer::new("test".into(), true, schemas.clone(), false);
        let s1 = f_bad.push("<tool_call>\n<function=forest_growth_forecast>\n<parameter=include_human_impact>\nTrue\n</parameter>\n");
        let s2 = f_bad.push("<parameter=years>\nfive\n</parameter>\n</function>\n</tool_call>");
        let s3 = f_bad.finish("stop", 10, 20, 0);
        let combined = format!("{s1}{s2}{s3}");
        assert!(
            !combined.contains("\"tool_calls\""),
            "must emit zero stub tool_calls: {combined}"
        );
        assert!(combined.contains("\"finish_reason\":\"stop\""));

        let mut f_ok = QwenSseFramer::new("test".into(), true, schemas, false);
        let o1 = f_ok.push("<tool_call>\n<function=forest_growth_forecast>\n<parameter=include_human_impact>\nTrue\n</parameter>\n<parameter=years>\n5\n</parameter>\n</function>\n</tool_call>");
        let o2 = f_ok.finish("stop", 10, 20, 0);
        let ok_all = format!("{o1}{o2}");
        assert!(ok_all.contains("\"finish_reason\":\"tool_calls\""));
        assert!(
            ok_all.contains(r#"\"include_human_impact\":true,\"years\":5"#),
            "{ok_all}"
        );
    }

    #[test]
    fn sse_framer_separates_think_and_tool_calls_before_finish_reason() {
        let schemas = vec![ToolSchemaRef {
            name: "read".to_string(),
            parameters: json!({
                "type": "object",
                "required": ["file_path"],
                "properties": {"file_path": {"type": "string"}}
            }),
        }];
        let mut f = QwenSseFramer::new("qwen4-35b-a3b".into(), false, schemas, true);
        let mut raw = String::new();
        let mut streamed_early_header = false;
        for piece in [
            "Need to inspect file.",
            "</thi",
            "nk>\n\n",
            "<tool",
            "_call>\n<function=read>\n<parameter=file_path>\nrelease.txt\n</parameter>\n</function>\n</tool_call>",
        ] {
            let chunk = f.push(piece);
            if chunk.contains("\"tool_calls\"") {
                streamed_early_header = true;
            }
            raw.push_str(&chunk);
        }
        assert!(
            !streamed_early_header,
            "Issue #39: must not stream partial tool header delta before validation"
        );
        raw.push_str(&f.finish("stop", 120, 32, 96));
        assert!(raw.ends_with("data: [DONE]\n\n"));

        let events = parse_sse_events(&raw);
        let reasoning: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(reasoning, "Need to inspect file.");
        assert!(
            content.is_empty(),
            "must not leak think/tool tags: {content}"
        );

        let tc_idx = events
            .iter()
            .position(|e| e["choices"][0]["delta"]["tool_calls"].is_array())
            .expect("tool_calls event");
        let fin_idx = events
            .iter()
            .position(|e| e["choices"][0]["finish_reason"] == "tool_calls")
            .expect("finish_reason tool_calls");
        assert!(tc_idx < fin_idx);
        assert_eq!(
            events[tc_idx]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "read"
        );
        let reconstructed_args: String = events
            .iter()
            .filter_map(|e| {
                e["choices"][0]["delta"]["tool_calls"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|tc| tc["function"]["arguments"].as_str())
            })
            .collect();
        assert_eq!(reconstructed_args, "{\"file_path\":\"release.txt\"}");
        let last = events.last().unwrap();
        assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 96);
    }

    #[test]
    fn sse_framer_effort_off_handles_false_alarm_tag_prefix() {
        let mut f = QwenSseFramer::new("qwen4-35b-a3b".into(), true, vec![], true);
        let mut raw = String::new();
        raw.push_str(&f.push("Value is <to"));
        raw.push_str(&f.push("tal> = 42."));
        raw.push_str(&f.finish("stop", 64, 10, 64));
        let events = parse_sse_events(&raw);
        let content: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(content, "Value is <total> = 42.");
        assert_eq!(
            events
                .iter()
                .find_map(|e| e["choices"][0]["finish_reason"].as_str()),
            Some("stop")
        );
    }

    #[test]
    fn stream_and_non_stream_tool_parity_and_single_tool_limit() {
        let schemas = vec![ToolSchemaRef {
            name: "lookup".into(),
            parameters: json!({
                "type": "object",
                "required": ["flag", "count"],
                "properties": {
                    "flag": {"type": "boolean"},
                    "count": {"type": ["integer", "null"]}
                }
            }),
        }];

        // Valid Python bool XML
        let ok_raw = "<tool_call>\n<function=lookup>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>";
        let (_r, c_ok, tc_ok, fin_ok) =
            finalize_non_streaming_tool_output(ok_raw, "stop", &schemas, true);
        assert_eq!(fin_ok, "tool_calls");
        assert!(c_ok.is_empty());
        assert_eq!(tc_ok.as_ref().unwrap().len(), 1);
        let mut f_ok = QwenSseFramer::new("m".into(), true, schemas.clone(), false)
            .with_single_tool_only(true);
        let sse_ok = format!("{}{}", f_ok.push(ok_raw), f_ok.finish("stop", 1, 1, 0));
        assert!(sse_ok.contains("\"finish_reason\":\"tool_calls\""));
        assert!(sse_ok.contains(r#"\"flag\":true,\"count\":3"#));

        // Invalid schema type -> parity: no tool_calls, original stop, raw text kept
        let bad_raw = "<tool_call>\n<function=lookup>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=count>\nbad\n</parameter>\n</function>\n</tool_call>";
        let (_r, c_bad, tc_bad, fin_bad) =
            finalize_non_streaming_tool_output(bad_raw, "stop", &schemas, false);
        assert_eq!(fin_bad, "stop");
        assert!(tc_bad.is_none());
        assert_eq!(c_bad, bad_raw);
        let mut f_bad = QwenSseFramer::new("m".into(), true, schemas.clone(), false);
        let sse_bad = format!("{}{}", f_bad.push(bad_raw), f_bad.finish("stop", 1, 1, 0));
        assert!(!sse_bad.contains("\"tool_calls\""));
        assert!(sse_bad.contains("\"finish_reason\":\"stop\""));

        // Two calls when parallel_tool_calls == false -> parity rejection
        let two_raw = format!("{ok_raw}{ok_raw}");
        let (_r, _c2, tc2, fin2) =
            finalize_non_streaming_tool_output(&two_raw, "stop", &schemas, true);
        assert_eq!(fin2, "stop");
        assert!(tc2.is_none());
        let mut f2 =
            QwenSseFramer::new("m".into(), true, schemas, false).with_single_tool_only(true);
        let sse2 = format!("{}{}", f2.push(&two_raw), f2.finish("stop", 1, 1, 0));
        assert!(!sse2.contains("\"tool_calls\""));
        assert!(sse2.contains("\"finish_reason\":\"stop\""));
    }

    #[test]
    fn unprompted_auto_tool_policy_math_detection() {
        let math_tool = r#"{"type":"function","function":{"name":"solve","parameters":{"type":"object","properties":{"expr":{"type":"string","description":"Math expression to evaluate"}}}}}"#;
        let plain_tool = r#"{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}}}}}"#;
        assert!(has_algebraic_power("f(x) = 3x^2"));
        assert!(!has_algebraic_power("hello world"));
        let p_math = build_unprompted_auto_tool_policy("Find derivative of 2x^2", &[math_tool]);
        assert!(p_math.contains("rewrite ^ to ** for exponentiation"));
        let p_plain = build_unprompted_auto_tool_policy("Find weather in Tokyo", &[plain_tool]);
        assert!(!p_plain.contains("rewrite ^ to ** for exponentiation"));
    }
}
