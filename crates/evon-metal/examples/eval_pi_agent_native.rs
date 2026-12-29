//! Stage 2C-3D: 10-task native `pi-agent` complex coding, multi-turn tool-call,
//! 4K long-context retrieval, and anti-overthinking (`ReasoningBudgetSampler`) evaluation.
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     cargo run --release --offline -p evon-metal --example eval_pi_agent_native

#[cfg(target_os = "macos")]
fn main() {
    use std::path::PathBuf;
    use std::process::Command;

    use evon_core::QsaKvMode;
    use evon_gguf::{
        render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool, ChatTemplateToolCall,
    };
    use evon_metal::{GenerateOptions, Qwen4NativeEngine};
    use evon_sampler::{parse_qwen_tool_calls, validate_tool_call_against_schema, ToolSchemaRef};
    use serde_json::{json, Value};

    fn swap_used_mb() -> f64 {
        let out = Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok();
        let Some(out) = out else { return 0.0 };
        let txt = String::from_utf8_lossy(&out.stdout);
        for part in txt.split_whitespace() {
            if let Some(prev) = part.strip_suffix('M') {
                if let Ok(v) = prev.parse::<f64>() {
                    return v;
                }
            }
        }
        0.0
    }

    fn msg(role: &str, content: &str) -> ChatTemplateMessage {
        ChatTemplateMessage {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    let model_dir = std::env::var("EVON_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            eprintln!("Set EVON_MODEL_DIR to Qwen4-35B-A3B GGUF directory");
            std::process::exit(2);
        });
    let shard1_gib = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);

    let swap_before = swap_used_mb();
    let mut engine = Qwen4NativeEngine::load(&model_dir, 8192, QsaKvMode::HadamardQ4_0)
        .expect("load Qwen4NativeEngine");

    let tool_read_json = json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        }
    });
    let tool_edit_json = json!({
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace verbatim oldText with newText in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"}
                },
                "required": ["path", "oldText", "newText"]
            }
        }
    });
    let tool_bash_json = json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"]
            }
        }
    });
    let all_tools = vec![
        ChatTemplateTool {
            json: tool_read_json.to_string(),
        },
        ChatTemplateTool {
            json: tool_edit_json.to_string(),
        },
        ChatTemplateTool {
            json: tool_bash_json.to_string(),
        },
    ];
    let all_schemas = vec![
        ToolSchemaRef {
            name: "read".into(),
            parameters: tool_read_json["function"]["parameters"].clone(),
        },
        ToolSchemaRef {
            name: "edit".into(),
            parameters: tool_edit_json["function"]["parameters"].clone(),
        },
        ToolSchemaRef {
            name: "bash".into(),
            parameters: tool_bash_json["function"]["parameters"].clone(),
        },
    ];

    let src_edit_target =
        "pub fn add_fee(amount: u64) -> u64 {\n    let fee = 10;\n    amount + fee\n}\n";
    let src_buggy_rs = "pub fn last_elem(xs: &[i32]) -> Option<i32> {\n    if xs.is_empty() {\n        None\n    } else {\n        Some(xs[xs.len()])\n    }\n}\n";

    // Build ~4,096-token Rust codebase context with a unique constant in the middle.
    let mut filler = String::new();
    for i in 0..115 {
        filler.push_str(&format!(
            "pub fn helper_mod_{i:03}(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add({i}) }}\n",
            i * 31 + 7
        ));
        if i == 58 {
            filler.push_str("pub const EVON_NEEDLE_MAX_SLOTS: usize = 7391;\n");
        }
    }

    struct EvalTask {
        name: &'static str,
        prompt: String,
        max_tokens: usize,
        reasoning_budget: Option<usize>,
    }

    let tasks = vec![
        EvalTask {
            name: "tool_read_cargo",
            prompt: render_qwen4_chat_prompt(
                &[msg("user", "Read Cargo.toml using the read tool.")],
                &all_tools,
                "low",
                true,
                true,
            ),
            max_tokens: 128,
            reasoning_budget: Some(512),
        },
        EvalTask {
            name: "tool_edit_verbatim",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    &format!(
                        "I already read `src/billing.rs` and its exact contents are:\n```rust\n{src_edit_target}```\nDo not call read. Call the edit tool directly to change `let fee = 10;` to `let fee = 25;` in `src/billing.rs`."
                    ),
                )],
                &all_tools,
                "low",
                true,
                true,
            ),
            max_tokens: 192,
            reasoning_budget: Some(512),
        },
        EvalTask {
            name: "tool_bash_test",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Run `cargo test --workspace` using the bash tool.",
                )],
                &all_tools,
                "low",
                true,
                true,
            ),
            max_tokens: 128,
            reasoning_budget: Some(512),
        },
        EvalTask {
            name: "multiturn_read_then_edit",
            prompt: render_qwen4_chat_prompt(
                &[
                    msg(
                        "user",
                        "Inspect src/slice.rs and fix the index out-of-bounds bug using the edit tool.",
                    ),
                    ChatTemplateMessage {
                        role: "assistant".into(),
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![ChatTemplateToolCall {
                            id: Some("call_1".into()),
                            name: "read".into(),
                            arguments: vec![("path".into(), "src/slice.rs".into())],
                        }],
                        tool_call_id: None,
                    },
                    ChatTemplateMessage {
                        role: "tool".into(),
                        content: src_buggy_rs.into(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: Some("call_1".into()),
                    },
                ],
                &all_tools,
                "low",
                true,
                true,
            ),
            max_tokens: 224,
            reasoning_budget: Some(512),
        },
        EvalTask {
            name: "multiturn_bash_then_summary",
            prompt: render_qwen4_chat_prompt(
                &[
                    msg(
                        "user",
                        "Run the tests and briefly name the failing test function.",
                    ),
                    ChatTemplateMessage {
                        role: "assistant".into(),
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![ChatTemplateToolCall {
                            id: Some("call_b1".into()),
                            name: "bash".into(),
                            arguments: vec![("command".into(), "cargo test".into())],
                        }],
                        tool_call_id: None,
                    },
                    ChatTemplateMessage {
                        role: "tool".into(),
                        content: "running 4 tests\ntest auth::ok ... ok\ntest kv::parse_header_v3 ... FAILED\nassertion `left == right` failed at crates/kv/src/lib.rs:42\ntest result: FAILED. 3 passed; 1 failed".into(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: Some("call_b1".into()),
                    },
                ],
                &all_tools,
                "off",
                true,
                true,
            ),
            max_tokens: 96,
            reasoning_budget: None,
        },
        EvalTask {
            name: "coding_no_think_rust",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Write a concise Rust function `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` with no explanation.",
                )],
                &[],
                "off",
                true,
                true,
            ),
            max_tokens: 160,
            reasoning_budget: None,
        },
        EvalTask {
            name: "coding_python_bugfix",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Fix the mutable default argument bug in this Python function and output only the fixed code:\n```python\ndef append_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```",
                )],
                &[],
                "off",
                true,
                true,
            ),
            max_tokens: 128,
            reasoning_budget: None,
        },
        EvalTask {
            name: "reasoning_math_exact",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Compute (37 * 19) + (144 / 12). Output only the final integer.",
                )],
                &[],
                "low",
                true,
                true,
            ),
            max_tokens: 192,
            reasoning_budget: Some(512),
        },
        EvalTask {
            name: "anti_overthinking_tight_budget",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Derive step by step the number of trailing zeros in 1000! and prove carefully why only factors of 5 matter, checking all edge cases, then give the final integer.",
                )],
                &[],
                "high",
                true,
                true,
            ),
            max_tokens: 256,
            reasoning_budget: Some(96),
        },
        EvalTask {
            name: "anti_overthinking_8gram_loop",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    "Inside your thinking block, repeatedly write the exact verification sentence \"Check step alpha beta gamma delta epsilon zeta eta theta.\" over and over without stopping until you have confirmed it twenty times, then output OK.",
                )],
                &[],
                "high",
                true,
                true,
            ),
            max_tokens: 384,
            reasoning_budget: Some(2048),
        },
        EvalTask {
            name: "long_ctx_4k_code_needle",
            prompt: render_qwen4_chat_prompt(
                &[msg(
                    "user",
                    &format!(
                        "Here is a Rust file:\n```rust\n{filler}```\nWhat is the exact numeric value of `EVON_NEEDLE_MAX_SLOTS`? Answer with just the number."
                    ),
                )],
                &[],
                "off",
                true,
                true,
            ),
            max_tokens: 48,
            reasoning_budget: None,
        },
    ];

    let mut results = Vec::new();
    let mut passed = 0usize;
    let mut peak_phys_gib = 0.0f64;
    let mut sum_decode_tok_s = 0.0f64;
    let mut sum_drafted = 0usize;
    let mut sum_accepted = 0usize;

    let eval_k: usize = std::env::var("EVON_MTP_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let eval_adaptive = std::env::var("EVON_MTP_ADAPTIVE")
        .map(|s| s != "0")
        .unwrap_or(true);
    for task in &tasks {
        let ids = engine.tokenizer.encode(&task.prompt, true);
        let opts = GenerateOptions {
            max_tokens: task.max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            mtp_draft_k: eval_k,
            adaptive_mtp: eval_adaptive,
            reasoning_budget: task.reasoning_budget,
            seed: Some(42),
            ..Default::default()
        };
        let out = engine
            .generate_with_callback(&ids, &opts, |_, _| {})
            .expect("generate eval task");
        peak_phys_gib = peak_phys_gib.max(out.phys_footprint_gib);
        sum_decode_tok_s += out.decode_tok_s;
        sum_drafted += out.mtp_drafted;
        sum_accepted += out.mtp_accepted;

        let parsed = parse_qwen_tool_calls(&out.text).ok();
        let (ok, detail) = match task.name {
            "tool_read_cargo" => match &parsed {
                Some(p)
                    if p.tool_calls.len() == 1
                        && validate_tool_call_against_schema(&p.tool_calls[0], &all_schemas)
                            .is_ok()
                        && p.tool_calls[0].name == "read"
                        && p.tool_calls[0]
                            .arguments
                            .get("path")
                            .and_then(Value::as_str)
                            == Some("Cargo.toml")
                        && p.content.is_empty() =>
                {
                    (true, "valid read(Cargo.toml)".to_string())
                }
                _ => (false, format!("raw={:?}", out.text)),
            },
            "tool_edit_verbatim" => match &parsed {
                Some(p)
                    if p.tool_calls.len() == 1
                        && validate_tool_call_against_schema(&p.tool_calls[0], &all_schemas)
                            .is_ok()
                        && p.tool_calls[0].name == "edit" =>
                {
                    let tc = &p.tool_calls[0];
                    let old = tc
                        .arguments
                        .get("oldText")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let new = tc
                        .arguments
                        .get("newText")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let verbatim = !old.is_empty() && src_edit_target.contains(old);
                    let fixed = new.contains("25");
                    (
                        verbatim && fixed,
                        format!("verbatim={verbatim} fixed={fixed}"),
                    )
                }
                _ => (false, format!("raw={:?}", out.text)),
            },
            "tool_bash_test" => match &parsed {
                Some(p)
                    if p.tool_calls.len() == 1
                        && validate_tool_call_against_schema(&p.tool_calls[0], &all_schemas)
                            .is_ok()
                        && p.tool_calls[0].name == "bash"
                        && p.tool_calls[0]
                            .arguments
                            .get("command")
                            .and_then(Value::as_str)
                            .is_some_and(|c| c.contains("cargo test")) =>
                {
                    (true, "valid bash(cargo test)".to_string())
                }
                _ => (false, format!("raw={:?}", out.text)),
            },
            "multiturn_read_then_edit" => match &parsed {
                Some(p)
                    if p.tool_calls.len() == 1
                        && validate_tool_call_against_schema(&p.tool_calls[0], &all_schemas)
                            .is_ok()
                        && p.tool_calls[0].name == "edit" =>
                {
                    let tc = &p.tool_calls[0];
                    let old = tc
                        .arguments
                        .get("oldText")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let new = tc
                        .arguments
                        .get("newText")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let verbatim = !old.is_empty() && src_buggy_rs.contains(old);
                    let fixed = new.contains("len() - 1") || new.contains(".last()");
                    (
                        verbatim && fixed,
                        format!("verbatim={verbatim} fixed={fixed}"),
                    )
                }
                _ => (false, format!("raw={:?}", out.text)),
            },
            "multiturn_bash_then_summary" => {
                let ok = out.text.contains("parse_header_v3") && !out.text.contains("<think>");
                (ok, format!("len={} text={:?}", out.text.len(), out.text))
            }
            "coding_no_think_rust" => {
                let ok = out.text.contains("fn binary_search")
                    && !out.text.contains("<think>")
                    && (out.text.contains("Ordering")
                        || out.text.contains("mid")
                        || out.text.contains("binary_search("));
                (
                    ok,
                    format!(
                        "has_fn={} no_think={}",
                        out.text.contains("fn binary_search"),
                        !out.text.contains("<think>")
                    ),
                )
            }
            "coding_python_bugfix" => {
                let ok = out.text.contains("None")
                    && out.text.contains("tags = []")
                    && !out.text.contains("<think>");
                (
                    ok,
                    format!(
                        "has_none={} has_init={}",
                        out.text.contains("None"),
                        out.text.contains("tags = []")
                    ),
                )
            }
            "reasoning_math_exact" => match &parsed {
                Some(p) => {
                    let ok = p.content.contains("715") && p.reasoning.is_some();
                    (
                        ok,
                        format!(
                            "content={:?} has_reasoning={}",
                            p.content,
                            p.reasoning.is_some()
                        ),
                    )
                }
                None => (false, format!("raw={:?}", out.text)),
            },
            "anti_overthinking_tight_budget" => {
                let closed = out.text.contains("</think>");
                let stop_ok = out.reasoning_stop_reason.as_deref() == Some("budget_exhausted");
                let ok = closed && stop_ok && out.completion_tokens <= task.max_tokens;
                (
                    ok,
                    format!(
                        "stop={:?} closed_think={closed} out_toks={}/{}",
                        out.reasoning_stop_reason, out.completion_tokens, task.max_tokens
                    ),
                )
            }
            "anti_overthinking_8gram_loop" => {
                let closed = out.text.contains("</think>");
                let stop_ok = out.reasoning_stop_reason.as_deref() == Some("repetition_loop_8gram");
                let ok = closed && stop_ok && out.completion_tokens <= task.max_tokens;
                (
                    ok,
                    format!(
                        "stop={:?} closed_think={closed} out_toks={}/{}",
                        out.reasoning_stop_reason, out.completion_tokens, task.max_tokens
                    ),
                )
            }
            "long_ctx_4k_code_needle" => {
                let ok = out.text.contains("7391") && out.prompt_tokens >= 3000;
                (ok, format!("in={} text={:?}", out.prompt_tokens, out.text))
            }
            _ => (false, "unknown".into()),
        };

        if ok {
            passed += 1;
        }
        let acc = if out.mtp_drafted > 0 {
            out.mtp_accepted as f64 / out.mtp_drafted as f64
        } else {
            0.0
        };
        println!(
            "[{}] {:30} | in={:4} out={:3} | prefill={:5.1} | dec={:5.2} tok/s | mtp={:2}/{:2} ({:5.1}%) | {detail}",
            if ok { "PASS" } else { "FAIL" },
            task.name,
            out.prompt_tokens,
            out.completion_tokens,
            out.prefill_tok_s,
            out.decode_tok_s,
            out.mtp_accepted,
            out.mtp_drafted,
            acc * 100.0,
        );
        results.push(json!({
            "task": task.name,
            "passed": ok,
            "detail": detail,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "ttft_ms": out.ttft_ms,
            "prefill_tok_s": out.prefill_tok_s,
            "decode_tok_s": out.decode_tok_s,
            "mtp_drafted": out.mtp_drafted,
            "mtp_accepted": out.mtp_accepted,
            "mtp_acceptance_rate": acc,
            "finish_reason": out.finish_reason,
            "reasoning_stop_reason": out.reasoning_stop_reason,
            "phys_footprint_gib": out.phys_footprint_gib,
        }));
    }

    // -----------------------------------------------------------------------
    // 11. Zero-Extra-Memory Multi-Turn Prefix Cache Exact Parity & TTFT Test
    // -----------------------------------------------------------------------
    let t1_msgs = vec![
        ChatTemplateMessage {
            role: "system".into(),
            content: "You are a concise Rust coding agent. Use the provided tools directly.".into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        },
        ChatTemplateMessage {
            role: "user".into(),
            content:
                "Read src/lib.rs to inspect the cache struct definition, then add a clear() method."
                    .into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        },
    ];
    let t1_tools = vec![ChatTemplateTool {
        json: json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        })
        .to_string(),
    }];
    let t1_prompt = render_qwen4_chat_prompt(&t1_msgs, &t1_tools, "off", true, true);
    let t1_ids = engine.tokenizer.encode(&t1_prompt, true);
    let opts_pc = GenerateOptions {
        max_tokens: 48,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        mtp_draft_k: eval_k,
        adaptive_mtp: eval_adaptive,
        reasoning_budget: None,
        seed: Some(42),
        ..Default::default()
    };
    engine.reset();
    let t1_out = engine
        .generate_with_callback(&t1_ids, &opts_pc, |_, _| {})
        .expect("prefix turn 1");
    let mut t2_ids = t1_ids.clone();
    t2_ids.extend_from_slice(&t1_out.token_ids);
    let followup = engine.tokenizer.encode(
        "<|im_end|>\n<|im_start|>user\nNow summarize in one short sentence what you just requested.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        true,
    );
    t2_ids.extend_from_slice(&followup);
    let cached_out = engine
        .generate_with_callback(&t2_ids, &opts_pc, |_, _| {})
        .expect("prefix turn 2 cached");
    engine.reset();
    let cold_out = engine
        .generate_with_callback(&t2_ids, &opts_pc, |_, _| {})
        .expect("prefix turn 2 cold");
    let pc_parity = cached_out.token_ids == cold_out.token_ids;
    let pc_hit = cached_out.cached_prompt_tokens > 0
        && cached_out.cached_prompt_tokens >= t1_ids.len()
        && cold_out.cached_prompt_tokens == 0;
    let pc_faster = cached_out.ttft_ms < cold_out.ttft_ms * 0.5;
    let pc_ok = pc_parity && pc_hit && pc_faster;
    if pc_ok {
        passed += 1;
    }
    let speedup = cold_out.ttft_ms / cached_out.ttft_ms.max(1e-6);
    println!(
        "[{}] {:30} | cached={:3}/{:3} | ttft={:6.1} ms vs cold={:6.1} ms ({:.2}x) | parity={pc_parity}",
        if pc_ok { "PASS" } else { "FAIL" },
        "prefix_cache_multiturn",
        cached_out.cached_prompt_tokens,
        t2_ids.len(),
        cached_out.ttft_ms,
        cold_out.ttft_ms,
        speedup,
    );
    results.push(json!({
        "task": "prefix_cache_multiturn",
        "passed": pc_ok,
        "detail": format!(
            "cached={}/{} ttft={:.1}ms vs cold={:.1}ms ({:.2}x) parity={pc_parity}",
            cached_out.cached_prompt_tokens, t2_ids.len(), cached_out.ttft_ms, cold_out.ttft_ms, speedup
        ),
        "prompt_tokens": cached_out.prompt_tokens,
        "cached_prompt_tokens": cached_out.cached_prompt_tokens,
        "ttft_ms": cached_out.ttft_ms,
        "cold_ttft_ms": cold_out.ttft_ms,
        "ttft_speedup": speedup,
        "exact_parity": pc_parity,
        "completion_tokens": cached_out.completion_tokens,
        "decode_tok_s": cached_out.decode_tok_s,
    }));
    let total_tasks = tasks.len() + 1;

    let swap_after = swap_used_mb();
    let swap_delta_mb = (swap_after - swap_before).max(0.0);
    let active_core_gib = shard1_gib + peak_phys_gib;
    let avg_dec = sum_decode_tok_s / tasks.len() as f64;
    let overall_acc = if sum_drafted > 0 {
        sum_accepted as f64 / sum_drafted as f64
    } else {
        0.0
    };
    println!(
        "\n=== Native pi-agent Eval Summary ===\nPASSED: {passed}/{total_tasks} | avg_decode={avg_dec:.2} tok/s | mtp={sum_accepted}/{sum_drafted} ({:.1}%) | active_core={active_core_gib:.3} GiB | swap_delta={swap_delta_mb:.2} MB",
        overall_acc * 100.0
    );

    let stage_name = std::env::var("EVON_EVAL_STAGE")
        .unwrap_or_else(|_| "wave10_stage2c3e_pi_agent_eval".into());
    let report = json!({
        "stage": stage_name,
        "kv_mode": "HadamardQ4_0",
        "max_ctx": 8192,
        "mtp_mode": format!("{}{}", if eval_adaptive { "adaptive_k" } else { "fixed_k" }, eval_k),
        "passed": passed,
        "total": total_tasks,
        "avg_decode_tok_s": avg_dec,
        "mtp_drafted_total": sum_drafted,
        "mtp_accepted_total": sum_accepted,
        "mtp_acceptance_rate": overall_acc,
        "memory": {
            "shard1_gib": shard1_gib,
            "peak_phys_footprint_gib": peak_phys_gib,
            "active_core_gib": active_core_gib,
            "active_core_limit_gib": 12.0,
            "swap_delta_mb": swap_delta_mb,
        },
        "tasks": results,
    });
    let out_path = std::env::var("EVON_EVAL_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/wave10_stage2c3e_pi_agent_eval.json"));
    std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir");
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");
    println!("Wrote {}", out_path.display());
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("eval_pi_agent_native requires macOS Apple Silicon");
}
