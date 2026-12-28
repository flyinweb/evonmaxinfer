//! Full-lifecycle TTFT & NVMe `EVONSNAP` v2 benchmark across Phase-1 agent frameworks:
//! `pi-agent`, `deepseek-harness` (`23` tools), `evonwork` (`standard`, `essentials`, `chat`),
//! plus an open declarative custom MCP cartridge and cross-tenant isolation check.
//!
//! Usage:
//!   EVON_MODEL_DIR=/path/to/iq1-research-v1 \
//!     cargo run --release --offline -p evon-metal --example bench_ttft_harnesses

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("bench_ttft_harnesses requires macOS Apple Silicon");
}

#[cfg(target_os = "macos")]
fn main() {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    use evon_core::QsaKvMode;
    use evon_gguf::{
        render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool, ChatTemplateToolCall,
    };
    use evon_kv::{NvmeCheckpointIndex, DEFAULT_NVME_CACHE_BYTES, KV_MODE_TAG_HADAMARD_Q4_0};
    use evon_metal::{GenerateOptions, PrefixCacheConfig, Qwen4NativeEngine, WarmupPrefixSpec};
    use serde_json::{json, Map, Value};

    const PHASE1_JSON: &str = include_str!("../../evon-server/data/phase1_cartridges.json");

    fn swap_used_mb() -> f64 {
        let out = Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok();
        let Some(o) = out else { return 0.0 };
        let s = String::from_utf8_lossy(&o.stdout);
        if let Some(idx) = s.find("used =") {
            let rest = s[idx + 6..].trim_start();
            let num: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            return num.parse::<f64>().unwrap_or(0.0);
        }
        0.0
    }

    fn canon_val(val: &Value) -> Value {
        match val {
            Value::Object(map) => {
                let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
                for (k, v) in map {
                    sorted.insert(k.clone(), canon_val(v));
                }
                let mut out = Map::new();
                for (k, v) in sorted {
                    out.insert(k, v);
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(canon_val).collect()),
            other => other.clone(),
        }
    }

    fn tools_from_cart(c: &Value) -> Vec<ChatTemplateTool> {
        c["tools"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|t| ChatTemplateTool {
                        json: serde_json::to_string(&canon_val(t)).unwrap_or_default(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn sys_text_from_cart(c: &Value) -> String {
        c["messages"][0]["content"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    fn render_cart_prefix(c: &Value) -> String {
        let effort = c["reasoning_effort"].as_str().unwrap_or("low");
        let open_last = c["open_last_message"].as_bool().unwrap_or(false);
        let tools = tools_from_cart(c);
        let sys_text = sys_text_from_cart(c);
        let msgs = if sys_text.is_empty() {
            Vec::new()
        } else {
            vec![ChatTemplateMessage {
                role: "system".into(),
                content: sys_text,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }]
        };
        let rendered = render_qwen4_chat_prompt(&msgs, &tools, effort, true, false);
        if open_last && !msgs.is_empty() {
            rendered
                .strip_suffix("<|im_end|>\n")
                .unwrap_or(&rendered)
                .to_string()
        } else {
            rendered
        }
    }

    fn diff_bits_f32(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    }

    fn user_msg(text: &str) -> ChatTemplateMessage {
        ChatTemplateMessage {
            role: "user".into(),
            content: text.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    fn sys_msg(text: &str) -> ChatTemplateMessage {
        ChatTemplateMessage {
            role: "system".into(),
            content: text.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    fn assistant_tc_msg(name: &str, args: Vec<(&str, &str)>) -> ChatTemplateMessage {
        ChatTemplateMessage {
            role: "assistant".into(),
            content: String::new(),
            reasoning_content: None, // <think> stripped by OpenAI/Pi/DSH client on Turn 2+!
            tool_calls: vec![ChatTemplateToolCall {
                id: Some("call_0".into()),
                name: name.into(),
                arguments: args
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
            }],
            tool_call_id: None,
        }
    }

    fn tool_msg(text: &str) -> ChatTemplateMessage {
        ChatTemplateMessage {
            role: "tool".into(),
            content: text.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_0".into()),
        }
    }

    // ~115-token realistic engineering user query.
    let user_query_110 = "Please inspect crates/evon-server/src/routes.rs and explain how the request admission scheduler enforces concurrency limits, how the 2:1 tool-followup fast lane prevents starvation of ordinary user prompts, how API keys are scoped onto prompt_cache_key for multi-tenant isolation, and whether streaming SSE holds execution permits until client disconnect or stream end. Include exact function names, line-level rationale, and any edge cases you spot before we make changes in the next step.";
    let user_followup_110 = "Now summarize the exact error codes returned on queue overflow versus queue timeout versus unauthorized bearer token, verify whether Retry-After headers are set consistently across both 429 and 503 responses, and outline a concise two-line patch if any mismatch exists. Do not modify files yet; report the findings clearly with bullet points and exact symbol names so I can approve the edit in the following turn.";

    let model_dir = PathBuf::from(
        std::env::var("EVON_MODEL_DIR").expect("set EVON_MODEL_DIR to iq1-research-v1 directory"),
    );
    let max_ctx: usize = std::env::var("EVON_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(82_944);
    let shard1_gib = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);

    let swap_before = swap_used_mb();
    let t_load = Instant::now();
    let mut engine = Qwen4NativeEngine::load(&model_dir, max_ctx, QsaKvMode::HadamardQ4_0)
        .expect("load Qwen4NativeEngine");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let tmp_nvme = tempfile::tempdir().expect("tempdir for EVONSNAP v2");
    engine
        .configure_prefix_cache(PrefixCacheConfig {
            snapshot_dir: Some(tmp_nvme.path().to_path_buf()),
            max_ssd_bytes: DEFAULT_NVME_CACHE_BYTES,
            hot_ram_budget_bytes: 0,
            max_active_core_gib: 12.0,
        })
        .expect("configure_prefix_cache");

    let parsed: Value = serde_json::from_str(PHASE1_JSON).expect("parse phase1_cartridges.json");
    let carts = parsed["cartridges"].as_array().expect("cartridges array");
    let find_cart = |id: &str| -> &Value {
        carts
            .iter()
            .find(|c| c["id"] == id)
            .unwrap_or_else(|| panic!("missing cartridge {id}"))
    };

    // Custom declarative MCP cartridge for open extensibility test.
    let custom_cart = json!({
        "id": "custom-mcp-agent",
        "adapter_id": "custom",
        "reasoning_effort": "off",
        "open_last_message": true,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "sql_query",
                    "description": "Execute a read-only SQLite query against the analytics catalog.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sql": {"type": "string", "description": "SELECT statement"}
                        },
                        "required": ["sql"]
                    }
                }
            }
        ],
        "messages": [
            {
                "role": "system",
                "content": "You are a specialized MCP analytics assistant for local hardware telemetry inspection. Answer concisely with exact numeric citations."
            }
        ]
    });

    // Stage A: Cold GPU warmup compilation -> EVONSNAP v2 on NVMe SSD.
    let mut specs: Vec<WarmupPrefixSpec> = carts
        .iter()
        .map(|c| {
            let prompt = render_cart_prefix(c);
            let tokens = engine.tokenizer.encode(&prompt, true);
            WarmupPrefixSpec {
                name: c["id"].as_str().unwrap().to_string(),
                tokens,
            }
        })
        .collect();
    specs.push(WarmupPrefixSpec {
        name: "custom-mcp-agent".into(),
        tokens: engine
            .tokenizer
            .encode(&render_cart_prefix(&custom_cart), true),
    });

    let t_warm = Instant::now();
    let warm_reports = engine.warmup_prefixes(&specs).expect("warmup_prefixes");
    let cold_warmup_total_ms = t_warm.elapsed().as_secs_f64() * 1e3;
    let st_after_warm = engine.prefix_cache_stats();

    let warm_report_json: Vec<Value> = warm_reports
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "cached_tokens": r.cached_tokens,
                "source": r.source,
                "elapsed_ms": r.elapsed_ms,
                "file_bytes": r.file_bytes,
            })
        })
        .collect();

    // Stage A3: Re-open NvmeCheckpointIndex header-only from SSD (simulating warm server restart).
    let t_reopen = Instant::now();
    let fp = engine.model_fingerprint();
    let reopened = NvmeCheckpointIndex::open(
        tmp_nvme.path().to_path_buf(),
        DEFAULT_NVME_CACHE_BYTES,
        &fp,
        KV_MODE_TAG_HADAMARD_Q4_0,
    )
    .expect("reopen NvmeCheckpointIndex");
    let reopen_index_ms = t_reopen.elapsed().as_secs_f64() * 1e3;
    let reopened_entries = reopened.len();
    drop(reopened);

    engine
        .configure_prefix_cache(PrefixCacheConfig {
            snapshot_dir: Some(tmp_nvme.path().to_path_buf()),
            max_ssd_bytes: DEFAULT_NVME_CACHE_BYTES,
            hot_ram_budget_bytes: 0,
            max_active_core_gib: 12.0,
        })
        .expect("reconfigure_prefix_cache");
    let t_warm_restart = Instant::now();
    let restart_reports = engine
        .warmup_prefixes(&specs)
        .expect("warm restart warmup_prefixes");
    let warm_restart_warmup_ms = t_warm_restart.elapsed().as_secs_f64() * 1e3;
    assert!(restart_reports
        .iter()
        .all(|r| r.source == "nvme_cached" || r.source == "skipped_short"));

    let gen_opts = GenerateOptions {
        max_tokens: 24,
        temperature: 0.0,
        mtp_draft_k: 2,
        adaptive_mtp: true,
        ..Default::default()
    };

    let mut peak_phys_gib = Qwen4NativeEngine::phys_footprint_gib();
    let mut all_ok = true;
    let mut scenarios: Vec<Value> = Vec::new();
    let mut restore_samples: Vec<Value> = Vec::new();
    let nvme_dir = tmp_nvme.path().to_path_buf();

    #[allow(clippy::too_many_arguments)]
    fn run_case(
        engine: &mut Qwen4NativeEngine,
        nvme_dir: &std::path::Path,
        gen_opts: &GenerateOptions,
        peak_phys_gib: &mut f64,
        all_ok: &mut bool,
        restore_samples: &mut Vec<Value>,
        label: &str,
        ids: &[u32],
        anchor_len: Option<usize>,
        scope: Option<&str>,
        measure_cold: bool,
        cold_override_ms: Option<f64>,
    ) -> Value {
        // 1. Fresh cold 0-cache reference (strictly no NVMe lookup).
        let (cold_logits, cold_toks, cold_ms) = if measure_cold {
            engine
                .configure_prefix_cache(PrefixCacheConfig {
                    snapshot_dir: None,
                    ..Default::default()
                })
                .expect("disable cache");
            engine.reset();
            let pf_cold = engine
                .prefill_tokens_scoped(ids, true, None, None)
                .expect("cold prefill");
            engine.reset();
            let g_cold = engine
                .generate_with_scope_and_callback(ids, gen_opts, None, None, |_, _| {})
                .expect("cold gen");
            engine
                .configure_prefix_cache(PrefixCacheConfig {
                    snapshot_dir: Some(nvme_dir.to_path_buf()),
                    max_ssd_bytes: DEFAULT_NVME_CACHE_BYTES,
                    hot_ram_budget_bytes: 0,
                    max_active_core_gib: 12.0,
                })
                .expect("re-enable cache");
            (
                Some(pf_cold.logits),
                Some(g_cold.token_ids),
                pf_cold.prefill_ms,
            )
        } else {
            (None, None, cold_override_ms.unwrap_or(0.0))
        };

        // 2. Warm server (fresh slot, restoring ONLY from NVMe EVONSNAP v2!).
        engine.reset();
        let pf_warm = engine
            .prefill_tokens_scoped(ids, true, scope, anchor_len)
            .expect("warm prefill");
        let restore_ms = engine.prefix_cache_stats().last_restore_ms;
        let bytes_restored = if pf_warm.cached_prompt_tokens > 0 {
            evon_kv::expected_v2_payload_bytes(
                pf_warm.cached_prompt_tokens as u32,
                KV_MODE_TAG_HADAMARD_Q4_0,
                true,
            )
            .unwrap_or(0)
        } else {
            0
        };
        let restore_gbs = if restore_ms > 0.0 && bytes_restored > 0 {
            (bytes_restored as f64 / 1e9) / (restore_ms / 1e3)
        } else {
            0.0
        };

        engine.reset();
        let g_warm = engine
            .generate_with_scope_and_callback(ids, gen_opts, scope, anchor_len, |_, _| {})
            .expect("warm gen");
        *peak_phys_gib = peak_phys_gib.max(g_warm.phys_footprint_gib);

        let diff_bits = cold_logits
            .as_ref()
            .map_or(0, |cl| diff_bits_f32(cl, &pf_warm.logits));
        let token_parity = cold_toks.as_ref().is_none_or(|ct| ct == &g_warm.token_ids);
        let uncached = ids.len().saturating_sub(pf_warm.cached_prompt_tokens);
        let speedup_x = if cold_ms > 0.0 && pf_warm.prefill_ms > 0.0 {
            cold_ms / pf_warm.prefill_ms
        } else {
            1.0
        };
        let sla_ok = pf_warm.prefill_ms < 2000.0 && diff_bits == 0 && token_parity;
        if !sla_ok {
            *all_ok = false;
        }
        if bytes_restored > 0 {
            restore_samples.push(json!({
                "scenario": label,
                "cached_tokens": pf_warm.cached_prompt_tokens,
                "payload_mb": bytes_restored as f64 / (1024.0 * 1024.0),
                "restore_ms": restore_ms,
                "effective_gb_s": restore_gbs,
            }));
        }
        println!(
            "[{}] {} | prompt={} cached={} tail={} | cold={:.1} ms warm={:.1} ms ({:.2}x) | restore={:.2} ms ({:.2} GB/s) | db={} parity={} | gen_tok={}",
            if sla_ok { "PASS" } else { "FAIL" },
            label,
            ids.len(),
            pf_warm.cached_prompt_tokens,
            uncached,
            cold_ms,
            pf_warm.prefill_ms,
            speedup_x,
            restore_ms,
            restore_gbs,
            diff_bits,
            token_parity,
            g_warm.completion_tokens,
        );
        json!({
            "scenario": label,
            "prompt_tokens": ids.len(),
            "cached_prompt_tokens": pf_warm.cached_prompt_tokens,
            "uncached_tail_tokens": uncached,
            "cold_0cache_ttft_ms": cold_ms,
            "warm_ttft_ms": pf_warm.prefill_ms,
            "gen_ttft_ms": g_warm.ttft_ms,
            "speedup_vs_cold_x": speedup_x,
            "restore_ms": restore_ms,
            "restore_gb_s": restore_gbs,
            "diff_bits": diff_bits,
            "exact_greedy_token_parity": token_parity,
            "decode_tok_s": g_warm.decode_tok_s,
            "mtp_accepted": g_warm.mtp_accepted,
            "mtp_drafted": g_warm.mtp_drafted,
            "sla_under_2s": pf_warm.prefill_ms < 2000.0,
        })
    }

    // === 1. pi-agent (verbatim 4 tools + <docs> + <cwd> + 110+ user tok) ===
    let pi_cart = find_cart("pi-agent-low");
    let pi_tools = tools_from_cart(pi_cart);
    let mut pi_sys = sys_text_from_cart(pi_cart);
    pi_sys.push_str("/app/pi/README.md\n- Additional docs: /app/pi/docs\n- Examples: /app/pi/examples\n</docs>\n\n<cwd>\n/workspace/demo\n</cwd>");
    let pi_t1_prompt = render_qwen4_chat_prompt(
        &[sys_msg(&pi_sys), user_msg(user_query_110)],
        &pi_tools,
        "low",
        true,
        true,
    );
    let pi_t1_ids = engine.tokenizer.encode(&pi_t1_prompt, true);
    let pi_sys_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(&[sys_msg(&pi_sys)], &pi_tools, "low", true, false),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "pi_agent_new_session1_turn1",
        &pi_t1_ids,
        Some(pi_sys_ids.len()),
        Some("pi:s1"),
        true,
        None,
    ));

    // Session #2 in a new session hits auto-sys promoted by Session #1!
    let pi_s2_prompt = render_qwen4_chat_prompt(
        &[sys_msg(&pi_sys), user_msg(user_followup_110)],
        &pi_tools,
        "low",
        true,
        true,
    );
    let pi_s2_ids = engine.tokenizer.encode(&pi_s2_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "pi_agent_new_session2_auto_anchor",
        &pi_s2_ids,
        Some(pi_sys_ids.len()),
        Some("pi:s2"),
        true,
        None,
    ));

    // Turn 2 (<think>-stripped tool result) + Turn 3 + /tree branch.
    let file_snip = "pub fn build_router(state: AppState) -> Router {\n    Router::new()\n        .route(\"/health\", get(health))\n        .route(\"/v1/chat/completions\", post(chat_completions))\n}\n".repeat(4);
    let pi_t2_prompt = render_qwen4_chat_prompt(
        &[
            sys_msg(&pi_sys),
            user_msg(user_query_110),
            assistant_tc_msg("read", vec![("path", "crates/evon-server/src/routes.rs")]),
            tool_msg(&file_snip),
        ],
        &pi_tools,
        "low",
        true,
        true,
    );
    let pi_t2_ids = engine.tokenizer.encode(&pi_t2_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "pi_agent_turn2_think_stripped_tool",
        &pi_t2_ids,
        Some(pi_sys_ids.len()),
        Some("pi:s1"),
        true,
        None,
    ));

    let pi_t3_prompt = render_qwen4_chat_prompt(
        &[
            sys_msg(&pi_sys),
            user_msg(user_query_110),
            assistant_tc_msg("read", vec![("path", "crates/evon-server/src/routes.rs")]),
            tool_msg(&file_snip),
            ChatTemplateMessage {
                role: "assistant".into(),
                content: "The router enforces bounded concurrency via RequestScheduler with a 2:1 fast lane.".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            user_msg(user_followup_110),
        ],
        &pi_tools,
        "low",
        true,
        true,
    );
    let pi_t3_ids = engine.tokenizer.encode(&pi_t3_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "pi_agent_turn3_followup",
        &pi_t3_ids,
        Some(pi_sys_ids.len()),
        Some("pi:s1"),
        true,
        None,
    ));

    let pi_branch_prompt = render_qwen4_chat_prompt(
        &[
            sys_msg(&pi_sys),
            user_msg(user_query_110),
            assistant_tc_msg("read", vec![("path", "crates/evon-server/src/routes.rs")]),
            tool_msg(&file_snip),
            user_msg("Instead of modifying routes.rs, propose unit tests for Retry-After headers on HTTP 429 and HTTP 503 responses and keep the reply concise."),
        ],
        &pi_tools,
        "low",
        true,
        true,
    );
    let pi_branch_ids = engine.tokenizer.encode(&pi_branch_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "pi_agent_tree_branch",
        &pi_branch_ids,
        Some(pi_sys_ids.len()),
        Some("pi:s1"),
        true,
        None,
    ));

    // === 2. deepseek-harness (verbatim 23 tools + complete static 2731-char system prompt) ===
    let dsh_cart = find_cart("dsh-23t-low");
    let dsh_tools = tools_from_cart(dsh_cart);
    let dsh_sys = sys_text_from_cart(dsh_cart);
    let dsh_sys_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(&[sys_msg(&dsh_sys)], &dsh_tools, "low", true, false),
        true,
    );
    let dsh_ctx = "<system-reminder>\nCurrent working directory: \"/workspace/demo\".\nCurrent DSH file policy: workspace-write.\n</system-reminder>";
    let dsh_t1_prompt = render_qwen4_chat_prompt(
        &[
            sys_msg(&dsh_sys),
            user_msg(user_query_110),
            user_msg(dsh_ctx),
        ],
        &dsh_tools,
        "low",
        true,
        true,
    );
    let dsh_t1_ids = engine.tokenizer.encode(&dsh_t1_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "dsh_23t_new_session1_turn1",
        &dsh_t1_ids,
        Some(dsh_sys_ids.len()),
        Some("dsh:s1"),
        true,
        None,
    ));

    let dsh_t2_prompt = render_qwen4_chat_prompt(
        &[
            sys_msg(&dsh_sys),
            user_msg(user_query_110),
            user_msg(dsh_ctx),
            assistant_tc_msg(
                "read",
                vec![("file_path", "crates/evon-server/src/routes.rs")],
            ),
            tool_msg(&file_snip),
        ],
        &dsh_tools,
        "low",
        true,
        true,
    );
    let dsh_t2_ids = engine.tokenizer.encode(&dsh_t2_prompt, true);
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "dsh_23t_turn2_think_stripped_tool",
        &dsh_t2_ids,
        Some(dsh_sys_ids.len()),
        Some("dsh:s1"),
        true,
        None,
    ));

    // === 3. evonwork (standard 23t, essentials 5t, chat off, and 4K repo tail edit) ===
    let ew_std = find_cart("evonwork-standard-low");
    let ew_std_tools = tools_from_cart(ew_std);
    let ew_std_sys = sys_text_from_cart(ew_std);
    let ew_std_sys_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(&[sys_msg(&ew_std_sys)], &ew_std_tools, "low", true, false),
        true,
    );
    let ew_std_t1_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[
                sys_msg(&ew_std_sys),
                user_msg(user_query_110),
                user_msg(dsh_ctx),
            ],
            &ew_std_tools,
            "low",
            true,
            true,
        ),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "evonwork_standard_new_session1_turn1",
        &ew_std_t1_ids,
        Some(ew_std_sys_ids.len()),
        Some("evonwork:std1"),
        true,
        None,
    ));

    let ew_ess = find_cart("evonwork-essentials-low");
    let ew_ess_tools = tools_from_cart(ew_ess);
    let ew_ess_sys = sys_text_from_cart(ew_ess);
    let ew_ess_sys_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(&[sys_msg(&ew_ess_sys)], &ew_ess_tools, "low", true, false),
        true,
    );
    let ew_ess_t1_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[sys_msg(&ew_ess_sys), user_msg(user_query_110)],
            &ew_ess_tools,
            "low",
            true,
            true,
        ),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "evonwork_essentials_new_session1_turn1",
        &ew_ess_t1_ids,
        Some(ew_ess_sys_ids.len()),
        Some("evonwork:ess1"),
        true,
        None,
    ));

    let ew_chat = find_cart("evonwork-chat-off");
    let ew_chat_sys = sys_text_from_cart(ew_chat);
    let ew_chat_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[sys_msg(&ew_chat_sys), user_msg(user_query_110)],
            &[],
            "off",
            true,
            true,
        ),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "evonwork_chat_off_new_session1_turn1",
        &ew_chat_ids,
        None,
        Some("evonwork:chat1"),
        true,
        None,
    ));

    // 4K-context repo read Turn 2 -> Turn 3 tail edit branch!
    let big_file = (0..120)
        .map(|i| {
            format!(
                "pub fn handler_{i}(req_id: u64, slots: usize) -> usize {{ req_id as usize % slots.max(1) }}\n"
            )
        })
        .collect::<String>();
    let ew_4k_t2_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[
                sys_msg(&ew_ess_sys),
                user_msg(user_query_110),
                assistant_tc_msg(
                    "read",
                    vec![("file_path", "crates/evon-server/src/routes.rs")],
                ),
                tool_msg(&big_file),
            ],
            &ew_ess_tools,
            "low",
            true,
            true,
        ),
        true,
    );
    // Warm Turn 2 checkpoint into scope `evonwork:4k`.
    engine.reset();
    let pf_4k_seed = engine
        .prefill_tokens_scoped(
            &ew_4k_t2_ids,
            true,
            Some("evonwork:4k"),
            Some(ew_ess_sys_ids.len()),
        )
        .expect("seed 4K evonwork");
    let ew_4k_t3_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[
                sys_msg(&ew_ess_sys),
                user_msg(user_query_110),
                assistant_tc_msg(
                    "read",
                    vec![("file_path", "crates/evon-server/src/routes.rs")],
                ),
                tool_msg(&big_file),
                user_msg(user_followup_110),
            ],
            &ew_ess_tools,
            "low",
            true,
            true,
        ),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "evonwork_4k_tail_edit_turn3",
        &ew_4k_t3_ids,
        Some(ew_ess_sys_ids.len()),
        Some("evonwork:4k"),
        true,
        Some(pf_4k_seed.prefill_ms),
    ));

    // === 4. Open declarative custom cartridge (custom-mcp-agent) ===
    let c_tools = tools_from_cart(&custom_cart);
    let c_sys = sys_text_from_cart(&custom_cart);
    let c_t1_ids = engine.tokenizer.encode(
        &render_qwen4_chat_prompt(
            &[sys_msg(&c_sys), user_msg(user_query_110)],
            &c_tools,
            "off",
            true,
            true,
        ),
        true,
    );
    scenarios.push(run_case(
        &mut engine,
        &nvme_dir,
        &gen_opts,
        &mut peak_phys_gib,
        &mut all_ok,
        &mut restore_samples,
        "custom_mcp_new_session1_turn1",
        &c_t1_ids,
        None,
        Some("custom:s1"),
        true,
        None,
    ));

    // === 5. Multi-tenant scope isolation check ===
    // Tenant B replays Tenant A's exact 4K prompt under a different scope; it must NOT reuse
    // Tenant A's private `tool_msg` tokens (only global `scope=None` anchor <= ew_ess_sys_ids.len()).
    engine.reset();
    let pf_tenant_b = engine
        .prefill_tokens_scoped(
            &ew_4k_t3_ids,
            true,
            Some("tenant_b:isolated"),
            Some(ew_ess_sys_ids.len()),
        )
        .expect("tenant b prefill");
    let global_bound = (ew_ess_sys_ids.len() + 64).min(ew_4k_t3_ids.len());
    let isolation_ok = pf_tenant_b.cached_prompt_tokens <= global_bound;
    if !isolation_ok {
        all_ok = false;
    }
    println!(
        "[{}] tenant_scope_isolation | tenant_b cached={} (global_sys_bound={})",
        if isolation_ok { "PASS" } else { "FAIL" },
        pf_tenant_b.cached_prompt_tokens,
        global_bound,
    );

    let swap_after = swap_used_mb();
    let swap_delta_mb = (swap_after - swap_before).max(0.0);
    let active_core_gib = shard1_gib + peak_phys_gib;
    let mem_ok = active_core_gib <= 12.0 && swap_delta_mb == 0.0;
    if !mem_ok {
        all_ok = false;
    }

    let final_stats = engine.prefix_cache_stats();
    let report = json!({
        "suite": "bench_ttft_harnesses",
        "device_name": engine.device_name(),
        "chip_profile": engine.chip_profile().as_str(),
        "max_ctx": max_ctx,
        "load_ms": load_ms,
        "startup": {
            "cold_warmup_total_ms": cold_warmup_total_ms,
            "warm_restart_index_scan_ms": reopen_index_ms,
            "warm_restart_entries_indexed": reopened_entries,
            "warm_restart_warmup_ms": warm_restart_warmup_ms,
            "nvme_entries": st_after_warm.nvme_entries,
            "nvme_pinned_cartridges": st_after_warm.pinned_cartridges,
            "nvme_total_mb": st_after_warm.nvme_bytes as f64 / (1024.0 * 1024.0),
            "nvme_final_total_mb": final_stats.nvme_bytes as f64 / (1024.0 * 1024.0),
            "nvme_quota_gb": final_stats.max_ssd_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            "cartridges": warm_report_json,
        },
        "nvme_restore_samples": restore_samples,
        "scenarios": scenarios,
        "tenant_scope_isolation": {
            "passed": isolation_ok,
            "tenant_b_cached_tokens": pf_tenant_b.cached_prompt_tokens,
            "global_sys_bound": global_bound,
        },
        "memory": {
            "shard1_gib": shard1_gib,
            "peak_phys_footprint_gib": peak_phys_gib,
            "active_core_gib": active_core_gib,
            "active_core_limit_gib": 12.0,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta_mb,
        },
        "all_passed": all_ok,
    });

    let out_path = std::env::var("EVON_TTFT_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("experiments/data/v0_1_17_m2max_ttft_harnesses.json"));
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir out parent");
    }
    let text = serde_json::to_string_pretty(&report).unwrap();
    let forbidden = format!("/{}sers/", "U");
    assert!(
        !text.contains(&forbidden),
        "output JSON must not contain local home directory paths"
    );
    std::fs::write(&out_path, text).expect("write json");
    println!(
        "\n=== TTFT Harness Summary ===\nPASSED={} | active_core={active_core_gib:.3} GiB | swap_delta={swap_delta_mb:.2} MB | nvme_mb={:.1} MB | reopen_idx={reopen_index_ms:.2} ms",
        all_ok,
        final_stats.nvme_bytes as f64 / (1024.0 * 1024.0),
    );
    println!("Wrote {}", out_path.display());

    assert!(all_ok, "one or more TTFT / parity / memory gates failed");
}
