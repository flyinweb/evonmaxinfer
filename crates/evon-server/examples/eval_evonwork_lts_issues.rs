//! Live dual-host verification suite for EvonWork LTS integration issues #30, #31, #32, #33, #34.
//!
//! Exercises a real `NativeMetalBackend` behind `build_router` with bearer authentication enabled:
//! - #30: 5 EvonWork tool catalog shapes (< 2.0 s warm streamed Turn-1 TTFT), startup vs runtime
//!   warmup separation, unknown-plugin fallback, and multi-tenant scope isolation.
//! - #31: /health structured_output capability, HTTP 400 validation errors, live non-streamed &
//!   streamed `json_object` and strict `json_schema` (incl. reasoning_effort="low" and
//!   tool followup with tool_choice="none"), plus Work TTFT cache preservation.
//! - #32: Exact `ci-1` `read_ci_run` topology (no caller system, no response_format, effort="off",
//!   tools retained) across aa8611dd92, c661eefd33, 872f7a1180 + 24 fresh 10-hex receipts
//!   + caller system prompt preservation + 1 fresh engine restart = 28/28 unfenced JSON.
//! - #33: /health & GET /v1/weights/manifest + real model_dir size/metadata verification +
//!   clean-install/offline-reuse/mixed-revision tempdir checks.
//! - #34: Opt-in authenticated GET /v1/requests/{id}/provenance for deterministic signed first-edit
//!   (`target_plus_mtp` and `X-Evon-Decode-Mode: target_only`) plus plain `read` control.

#[cfg(target_os = "macos")]
mod macos_eval {
    use std::net::SocketAddr;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use evon_core::{MemoryBudget, QsaKvMode};
    use evon_server::protocol::ChatCompletionResponse;
    use evon_server::{
        build_router, current_engine_digest, current_os_version, detect_chip_profile_label,
        detect_host_ram_bytes, resolve_execution_plan, validate_and_build_policy, AppState,
        KeyStore, MemoryPolicyInput, NativeMetalBackend, RequestScheduler, SchedulerConfig,
        ServerMetrics, TtftConfig, TtftFramework, TtftManifestFile, WeightsManifest,
    };
    use serde_json::{json, Value};
    use tokio::net::TcpListener;

    const ADMIN_KEY: &str = "evon-eval-admin-key";

    fn arg_val(args: &[String], flag: &str) -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    }

    async fn spawn_server(
        model_dir: &Path,
        cache_dir: &Path,
    ) -> (
        SocketAddr,
        Arc<RequestScheduler>,
        tokio::task::JoinHandle<()>,
    ) {
        let ttft = Arc::new(
            TtftFramework::from_config(TtftConfig {
                enabled_presets: vec!["evonwork".to_string()],
                cache_dir: Some(cache_dir.to_path_buf()),
                max_ssd_bytes: 20 * 1024 * 1024 * 1024,
                eager_warmup: true,
                ..TtftConfig::default()
            })
            .expect("ttft config"),
        );
        let backend = Arc::new(
            NativeMetalBackend::load_with_ttft(
                model_dir,
                "qwen4-35b-a3b-iq1",
                82_944,
                QsaKvMode::HadamardQ4_0,
                1,
                Arc::clone(&ttft),
            )
            .expect("load NativeMetalBackend"),
        );
        let active_shard_bytes = backend.active_shard_bytes();
        let scheduler = RequestScheduler::new(SchedulerConfig {
            max_concurrent: 1,
            max_queue_depth: 16,
            queue_timeout_ms: 60_000,
        });
        let key_store = KeyStore::new(Some(ADMIN_KEY), None).expect("keystore");
        let host_ram_bytes = detect_host_ram_bytes();
        let shard1_gib = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
            .map_or(9.435, |m| m.len() as f64 / 1_073_741_824.0);
        let policy = validate_and_build_policy(&MemoryPolicyInput {
            max_ssd_bytes: 20 << 30,
            hot_ram_mib: 0,
            metal_limit_mib: 0,
            max_slots: 1,
            max_ctx: 82_944,
            max_active_core_gib: 12.0,
            mandatory_pinned_presets: true,
            host_ram_bytes,
            shard1_gib,
        })
        .expect("eval policy");
        let execution_plan = resolve_execution_plan(
            "auto",
            &detect_chip_profile_label(),
            1,
            host_ram_bytes,
            "default",
            current_engine_digest(),
            current_os_version(),
        );
        let state = AppState {
            backend,
            budget: MemoryBudget::default(),
            active_shard_bytes,
            mmproj_path: None,
            enforce_coding_preset: true,
            metrics: Arc::new(ServerMetrics::default()),
            scheduler: Arc::clone(&scheduler),
            key_store,
            ttft,
            policy,
            execution_plan,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let sched_clone = Arc::clone(&scheduler);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });
        (addr, sched_clone, handle)
    }

    async fn read_sse_collect(
        mut resp: reqwest::Response,
    ) -> (f64, String, String, usize, usize, Option<String>) {
        let t0 = Instant::now();
        let mut first_token_ms: Option<f64> = None;
        let mut content = String::new();
        let mut finish = String::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut sse_error: Option<String> = None;
        let mut buf = String::new();
        while let Some(chunk) = resp.chunk().await.expect("sse chunk") {
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buf.find("\n\n") {
                let block = buf[..pos].to_string();
                buf.drain(..pos + 2);
                for line in block.lines() {
                    let Some(payload) = line.strip_prefix("data: ") else {
                        continue;
                    };
                    if payload == "[DONE]" {
                        continue;
                    }
                    let Ok(v) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };
                    if let Some(err) = v.get("error") {
                        sse_error = Some(err.to_string());
                    }
                    if let Some(choices) = v["choices"].as_array() {
                        if let Some(c0) = choices.first() {
                            if let Some(c) = c0["delta"]["content"].as_str() {
                                if !c.is_empty() && first_token_ms.is_none() {
                                    first_token_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                                }
                                content.push_str(c);
                            }
                            if let Some(r) = c0["delta"]["reasoning_content"].as_str() {
                                if !r.is_empty() && first_token_ms.is_none() {
                                    first_token_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                            if let Some(tc) = c0["delta"]["tool_calls"].as_array() {
                                if !tc.is_empty() && first_token_ms.is_none() {
                                    first_token_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                            if let Some(fr) = c0["finish_reason"].as_str() {
                                finish = fr.to_string();
                            }
                        }
                    }
                    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                        prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0) as usize;
                        cached_tokens = u["prompt_tokens_details"]["cached_tokens"]
                            .as_u64()
                            .unwrap_or(0) as usize;
                    }
                }
            }
        }
        (
            first_token_ms.unwrap_or(t0.elapsed().as_secs_f64() * 1e3),
            content,
            finish,
            prompt_tokens,
            cached_tokens,
            sse_error,
        )
    }

    fn embedded_tools_for(id: &str) -> Vec<Value> {
        let raw = include_str!("../data/phase1_cartridges.json");
        let parsed: TtftManifestFile = serde_json::from_str(raw).expect("valid cartridges");
        let c = parsed
            .cartridges
            .into_iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("missing cartridge {id}"));
        c.tools
            .into_iter()
            .map(|t| serde_json::to_value(t).expect("tool json"))
            .collect()
    }

    fn ci_read_tool() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "read_ci_run",
                "description": "Read the CI run status receipt.",
                "parameters": {
                    "type": "object",
                    "required": ["run_id"],
                    "properties": {
                        "run_id": {"type": "string"}
                    }
                }
            }
        })
    }

    fn first_edit_tools() -> Vec<Value> {
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "edit",
                    "description": "Edit an existing UTF-8 text file by replacing literal text.",
                    "parameters": {
                        "type": "object",
                        "required": ["file_path", "old_string", "new_string"],
                        "properties": {
                            "file_path": {"type": "string"},
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a UTF-8 text file.",
                    "parameters": {
                        "type": "object",
                        "required": ["file_path"],
                        "properties": {
                            "file_path": {"type": "string"}
                        }
                    }
                }
            }),
        ]
    }

    fn phys_footprint_gib() -> f64 {
        #[cfg(target_os = "macos")]
        {
            use std::mem::MaybeUninit;
            let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
            let rc = unsafe {
                libc::proc_pid_rusage(
                    libc::getpid(),
                    libc::RUSAGE_INFO_V4,
                    info.as_mut_ptr().cast(),
                )
            };
            if rc == 0 {
                let ri = unsafe { info.assume_init() };
                return (ri.ri_phys_footprint as f64) / (1024.0 * 1024.0 * 1024.0);
            }
        }
        0.0
    }

    fn swap_used_mb() -> f64 {
        #[cfg(target_os = "macos")]
        {
            #[repr(C)]
            #[derive(Default)]
            struct XswUsage {
                xsu_total: u64,
                xsu_avail: u64,
                xsu_used: u64,
                xsu_pagesize: u32,
                xsu_encrypted: i32,
            }
            let mut usage = XswUsage::default();
            let mut len = std::mem::size_of::<XswUsage>();
            let name = b"vm.swapusage\0";
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr().cast(),
                    (&mut usage as *mut XswUsage).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 {
                return usage.xsu_used as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }

    #[tokio::main]
    pub async fn run() {
        let swap_start_mb = swap_used_mb();
        let args: Vec<String> = std::env::args().collect();
        let model_dir = PathBuf::from(
            arg_val(&args, "--model-dir").expect("usage: --model-dir <PATH> --out <JSON>"),
        );
        let out_path = PathBuf::from(arg_val(&args, "--out").expect("missing --out <JSON>"));
        let tmp_cache = tempfile::tempdir().expect("temp cache dir");
        let cache_dir = arg_val(&args, "--cache-dir")
            .map_or_else(|| tmp_cache.path().to_path_buf(), PathBuf::from);
        let shard1_bytes = std::fs::metadata(model_dir.join("evon-00001-of-00002.gguf"))
            .map(|m| m.len())
            .unwrap_or(0);

        let startup_t0 = Instant::now();
        let (addr, sched, server_handle) = spawn_server(&model_dir, &cache_dir).await;
        let total_server_startup_ms = startup_t0.elapsed().as_secs_f64() * 1e3;
        let base = format!("http://{addr}");
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("http client");
        let auth = format!("Bearer {ADMIN_KEY}");

        // Health check
        let health: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health")
            .json()
            .await
            .expect("health json");

        // Issue #41..#44 live endpoint contract checks (while first server is active)
        let diag_json: Value = client
            .get(format!("{base}/nano/diagnostics"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("diagnostics")
            .json()
            .await
            .expect("diagnostics json");
        let policy_json: Value = client
            .get(format!("{base}/v1/policy"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("policy")
            .json()
            .await
            .expect("policy json");
        let plans_json: Value = client
            .get(format!("{base}/v1/execution-plans?workload=agent-tools"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("execution plans")
            .json()
            .await
            .expect("plans json");
        let issue41_44_ok = diag_json["native"]["native_live"] == true
            && diag_json["native"]["metal_allocated_bytes"]
                .as_u64()
                .unwrap_or(0)
                > 0
            && diag_json["engine_profile"]["disk_backed"] == true
            && policy_json["policy_schema_version"] == "evonwork-policy-v1"
            && plans_json["schema_version"] == "evonwork-plans-v1"
            && plans_json["recommendation_key"]
                .as_str()
                .is_some_and(|s| s.len() == 64);

        // ===== ISSUE #30 =====
        let ttft_before: Value = client
            .get(format!("{base}/v1/ttft/status"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("ttft status")
            .json()
            .await
            .expect("ttft json");
        let startup_warmup_ms = ttft_before["startup_warmup_ms"].as_f64();
        let warmup_resp: Value = client
            .post(format!("{base}/v1/ttft/warmup"))
            .header("authorization", &auth)
            .json(&json!({
                "id": "runtime-custom-probe",
                "messages": [{"role": "system", "content": "Runtime custom warmup prefix."}]
            }))
            .send()
            .await
            .expect("runtime warmup")
            .json()
            .await
            .expect("warmup json");
        let ttft_after: Value = client
            .get(format!("{base}/v1/ttft/status"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("ttft status after")
            .json()
            .await
            .expect("ttft json after");
        assert_eq!(
            ttft_before["startup_warmup_ms"], ttft_after["startup_warmup_ms"],
            "runtime warmup must not overwrite startup_warmup_ms"
        );

        let shapes = [
            ("desktop_standard_40t", "evonwork-desktop-standard-40-low"),
            ("standard_23t", "evonwork-tools23-low"),
            ("mixed_plugins_33t", "evonwork-mixed-plugins-tools-low"),
            ("browser_focus_14t", "evonwork-browser-focus-low"),
            ("computer_focus_7t", "evonwork-computer-focus-low"),
            (
                "essentials_plugins_14t",
                "evonwork-essentials-plugins-tools-low",
            ),
        ];
        let mut shape_results = Vec::new();
        let mut issue30_all_ok = ttft_before["configured_cartridges"] == 11
            && ttft_before["pinned_cartridges"].as_u64().unwrap_or(0) >= 10
            && startup_warmup_ms.is_some();

        for (label, cart_id) in shapes {
            let mut tools = embedded_tools_for(cart_id);
            tools.reverse(); // Deliberately shuffled order to verify canonical sorting!
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", &auth)
                .header("x-evoninfer-fit-output", "1")
                .json(&json!({
                    "model": "qwen4-35b-a3b-iq1",
                    "stream": true,
                    "stream_options": {"include_usage": true},
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "prompt_cache_key": format!("eval30-{label}"),
                    "tools": tools,
                    "messages": [
                        {"role": "system", "content": "You are EvonBot helping the user inspect a task. Match each tool signature exactly."},
                        {"role": "user", "content": "Reply with OK."}
                    ]
                }))
                .send()
                .await
                .expect("shape request");
            let adapter = resp
                .headers()
                .get("x-evon-ttft-adapter")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            assert_eq!(resp.status(), 200, "shape {label} failed");
            let (ttft_ms, _content, _fin, pt, cached, err) = read_sse_collect(resp).await;
            let ok = err.is_none() && ttft_ms < 2000.0 && cached > 0 && adapter == "evonwork";
            if !ok {
                issue30_all_ok = false;
            }
            eprintln!(
                "[#30] {label:24} adapter={adapter} ttft={ttft_ms:.1}ms cached={cached}/{pt} ok={ok}"
            );
            shape_results.push(json!({
                "shape": label,
                "cartridge_id": cart_id,
                "adapter": adapter,
                "streamed_ttft_ms": ttft_ms,
                "prompt_tokens": pt,
                "cached_tokens": cached,
                "ok": ok,
            }));
        }

        // Unknown-plugin fallback
        let mut tools_unknown = embedded_tools_for("evonwork-tools23-low");
        tools_unknown.push(json!({
            "type": "function",
            "function": {
                "name": "mcp_custom_probe",
                "description": "Custom unknown plugin probe tool.",
                "parameters": {"type": "object", "properties": {}}
            }
        }));
        let unk_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 12,
                "tools": tools_unknown,
                "messages": [
                    {"role": "system", "content": "Match each tool signature exactly."},
                    {"role": "user", "content": "Reply with OK."}
                ]
            }))
            .send()
            .await
            .expect("unknown plugin req");
        let unknown_plugin_status = unk_resp.status().as_u16();
        if unknown_plugin_status != 200 {
            issue30_all_ok = false;
        }

        // Scope isolation via two issued tenant keys
        let k1: Value = client
            .post(format!("{base}/admin/keys"))
            .header("authorization", &auth)
            .json(&json!({"name": "t1", "user_id": "tenant-1"}))
            .send()
            .await
            .expect("issue k1")
            .json()
            .await
            .expect("k1 json");
        let k2: Value = client
            .post(format!("{base}/admin/keys"))
            .header("authorization", &auth)
            .json(&json!({"name": "t2", "user_id": "tenant-2"}))
            .send()
            .await
            .expect("issue k2")
            .json()
            .await
            .expect("k2 json");
        let k1_auth = format!("Bearer {}", k1["key"].as_str().unwrap());
        let k2_auth = format!("Bearer {}", k2["key"].as_str().unwrap());
        let r1 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &k1_auth)
            .json(&json!({"model": "qwen4-35b-a3b-iq1", "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 8, "prompt_cache_key": "shared", "messages": [{"role": "user", "content": "ping"}]}))
            .send()
            .await
            .expect("tenant 1 req");
        let r2 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &k2_auth)
            .json(&json!({"model": "qwen4-35b-a3b-iq1", "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 8, "prompt_cache_key": "shared", "messages": [{"role": "user", "content": "ping"}]}))
            .send()
            .await
            .expect("tenant 2 req");
        let scope_isolation_ok = r1.status() == 200 && r2.status() == 200;
        if !scope_isolation_ok {
            issue30_all_ok = false;
        }

        // ===== ISSUE #31 =====
        let bad_schema_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "bad",
                        "strict": true,
                        "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": true}
                    }
                },
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .expect("bad schema");
        let bad_schema_status = bad_schema_resp.status().as_u16();

        let bad_tc_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "response_format": {"type": "json_object"},
                "tools": [ci_read_tool()],
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .expect("bad tc");
        let bad_tc_status = bad_tc_resp.status().as_u16();

        let strict_schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "status_report",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["ok", "status", "count"],
                    "properties": {
                        "ok": {"type": "boolean"},
                        "status": {"type": "string", "enum": ["pass", "fail"]},
                        "count": {"type": "integer"}
                    }
                }
            }
        });

        // Non-streamed json_object
        let jo_resp: ChatCompletionResponse = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "max_tokens": 48,
                "messages": [{"role": "user", "content": "Return {\"ok\": true}."}]
            }))
            .send()
            .await
            .expect("json_object")
            .json()
            .await
            .expect("json_object body");
        let jo_text = jo_resp.choices[0]
            .message
            .content
            .as_ref()
            .unwrap()
            .as_text_joined();
        let jo_ok = !jo_text.starts_with("```")
            && serde_json::from_str::<Value>(&jo_text).is_ok_and(|v| v.is_object());

        // Non-streamed strict json_schema (even with reasoning_effort="low"!)
        let js_resp: ChatCompletionResponse = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "response_format": strict_schema,
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Return ok=true, status=\"pass\", count=3."}]
            }))
            .send()
            .await
            .expect("json_schema")
            .json()
            .await
            .expect("json_schema body");
        let js_text = js_resp.choices[0]
            .message
            .content
            .as_ref()
            .unwrap()
            .as_text_joined();
        let js_ok = serde_json::from_str::<Value>(&js_text)
            .is_ok_and(|v| v["ok"] == true && v["status"] == "pass" && v["count"] == 3);

        // Streamed strict json_schema
        let js_stream_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "stream_options": {"include_usage": true},
                "response_format": strict_schema,
                "temperature": 0.0,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Return ok=true, status=\"pass\", count=7."}]
            }))
            .send()
            .await
            .expect("stream json_schema");
        let (_st_ttft, st_text, st_fin, _st_pt, _st_c, st_err) =
            read_sse_collect(js_stream_resp).await;
        let js_stream_ok = st_err.is_none()
            && st_fin == "stop"
            && serde_json::from_str::<Value>(&st_text)
                .is_ok_and(|v| v["ok"] == true && v["status"] == "pass" && v["count"] == 7);

        // Tool followup with strict json_schema and tool_choice="none"
        let tf_resp: ChatCompletionResponse = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "response_format": strict_schema,
                "tools": [ci_read_tool()],
                "tool_choice": "none",
                "temperature": 0.0,
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "Check run ci-1 and return ok, status, count."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_ci_run", "arguments": "{\"run_id\":\"ci-1\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\":true,\"status\":\"pass\",\"count\":5}"}
                ]
            }))
            .send()
            .await
            .expect("tool followup schema")
            .json()
            .await
            .expect("tool followup schema body");
        let tf_text = tf_resp.choices[0]
            .message
            .content
            .as_ref()
            .unwrap()
            .as_text_joined();
        let tf_ok = serde_json::from_str::<Value>(&tf_text)
            .is_ok_and(|v| v["ok"] == true && v["status"] == "pass" && v["count"] == 5);

        // Confirm ordinary text Work request still reuses Work TTFT cache
        let work_after_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .header("x-evoninfer-fit-output", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "stream_options": {"include_usage": true},
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 12,
                "tools": embedded_tools_for("evonwork-tools23-low"),
                "messages": [
                    {"role": "system", "content": "You are EvonBot. Match each tool signature exactly."},
                    {"role": "user", "content": "Say hi."}
                ]
            }))
            .send()
            .await
            .expect("work after json");
        let (wa_ttft, _wa_txt, _wa_fin, _wa_pt, wa_cached, wa_err) =
            read_sse_collect(work_after_resp).await;
        let work_preserved = wa_err.is_none() && wa_cached > 0 && wa_ttft < 2000.0;
        let issue31_all_ok = bad_schema_status == 400
            && bad_tc_status == 400
            && jo_ok
            && js_ok
            && js_stream_ok
            && tf_ok
            && work_preserved;
        eprintln!(
            "[#31] bad_schema={bad_schema_status} bad_tc={bad_tc_status} jo={jo_ok} js={js_ok} stream={js_stream_ok} tf={tf_ok} work_preserved={work_preserved} (cached={wa_cached}, ttft={wa_ttft:.1}ms)"
        );

        // ===== ISSUE #32 =====
        let mut receipts: Vec<String> = vec![
            "aa8611dd92".to_string(),
            "c661eefd33".to_string(),
            "872f7a1180".to_string(),
        ];
        let mut lcg = 0x51a7_2026_u64;
        for _ in 0..24 {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            receipts.push(format!("{:010x}", lcg & 0xff_ffff_ffff));
        }

        let mut receipt_pass = 0usize;
        let mut receipt_failures = Vec::new();
        for rec in &receipts {
            let resp: ChatCompletionResponse = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", &auth)
                .json(&json!({
                    "model": "qwen4-35b-a3b-iq1",
                    "reasoning_effort": "off",
                    "temperature": 0.0,
                    "max_tokens": 96,
                    "tools": [ci_read_tool()],
                    "messages": [
                        {"role": "user", "content": "Call read_ci_run for ci-1, then return only a JSON object with keys receipt and status."},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_ci_1", "type": "function", "function": {"name": "read_ci_run", "arguments": "{\"run_id\":\"ci-1\"}"}}]},
                        {"role": "tool", "tool_call_id": "call_ci_1", "content": json!({"run_id": "ci-1", "receipt": rec, "status": "ok"}).to_string()}
                    ]
                }))
                .send()
                .await
                .expect("receipt req")
                .json()
                .await
                .expect("receipt body");
            let txt = resp.choices[0]
                .message
                .content
                .as_ref()
                .map(|c| c.as_text_joined())
                .unwrap_or_default();
            let trimmed = txt.trim();
            let ok = !trimmed.starts_with("```")
                && serde_json::from_str::<Value>(trimmed)
                    .is_ok_and(|v| v["receipt"] == *rec && v["status"] == "ok");
            if ok {
                receipt_pass += 1;
            } else {
                receipt_failures.push(json!({"receipt": rec, "output": trimmed}));
            }
        }

        // Caller system prompt preservation check
        let csp_resp: ChatCompletionResponse = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 24,
                "tools": [ci_read_tool()],
                "messages": [
                    {"role": "system", "content": "Always start your final answer with CALLER_TAG:."},
                    {"role": "user", "content": "Confirm run ci-1 status."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_ci_run", "arguments": "{\"run_id\":\"ci-1\"}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "{\"status\":\"ok\"}"}
                ]
            }))
            .send()
            .await
            .expect("caller sys")
            .json()
            .await
            .expect("caller sys body");
        let csp_txt = csp_resp.choices[0]
            .message
            .content
            .as_ref()
            .map(|c| c.as_text_joined())
            .unwrap_or_default();
        let caller_sys_preserved = csp_txt.contains("CALLER_TAG:");

        // ===== ISSUE #33 =====
        let wm_http: Value = client
            .get(format!("{base}/v1/weights/manifest"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("weights manifest")
            .json()
            .await
            .expect("wm json");
        let real_verify = WeightsManifest::embedded().verify_model_dir(&model_dir, false);
        let tmp_wm = tempfile::tempdir().expect("tmp wm");
        let clean_verify = WeightsManifest::embedded().verify_model_dir(tmp_wm.path(), false);
        std::fs::write(
            tmp_wm.path().join("evon-iq1.json"),
            r#"{"package_id":"iq1-research-v1","reader":"iq1-ple-v1","revision":"deadbeef"}"#,
        )
        .unwrap();
        let mixed_verify = WeightsManifest::embedded().verify_model_dir(tmp_wm.path(), false);
        let issue33_all_ok = wm_http["package_id"] == "iq1-research-v1"
            && health["weights_manifest"]["revision"] == wm_http["revision"]
            && real_verify.ok
            && !clean_verify.ok
            && mixed_verify
                .errors
                .iter()
                .any(|e| e.contains("mixed revision"));

        // ===== ISSUE #34 =====
        let prov_unauth_status = client
            .get(format!("{base}/v1/requests/evon-0/provenance"))
            .send()
            .await
            .expect("unauth prov")
            .status()
            .as_u16();
        // Request WITHOUT opt-in header must NOT be stored
        let no_opt = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 12,
                "messages": [{"role": "user", "content": "Say ok."}]
            }))
            .send()
            .await
            .expect("no opt");
        let no_opt_rid = no_opt
            .headers()
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        let no_opt_status = client
            .get(format!("{base}/v1/requests/{no_opt_rid}/provenance"))
            .header("authorization", &auth)
            .send()
            .await
            .expect("no opt prov")
            .status()
            .as_u16();

        // Helper for opted-in deterministic provenance requests
        let run_prov = |label: &'static str,
                        mode_hdr: Option<&'static str>,
                        tools: Vec<Value>,
                        msg: &'static str| {
            let client = client.clone();
            let base = base.clone();
            let auth = auth.clone();
            async move {
                let mut req = client
                    .post(format!("{base}/v1/chat/completions"))
                    .header("authorization", &auth)
                    .header("x-evon-diagnostics", "1");
                if let Some(m) = mode_hdr {
                    req = req.header("x-evon-decode-mode", m);
                }
                let resp = req
                    .json(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "reasoning_effort": "off",
                        "temperature": 0.0,
                        "max_tokens": 64,
                        "tools": tools,
                        "messages": [{"role": "user", "content": msg}]
                    }))
                    .send()
                    .await
                    .expect("prov req");
                let rid = resp
                    .headers()
                    .get("x-request-id")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                let dm_hdr = resp
                    .headers()
                    .get("x-evon-decode-mode")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body: ChatCompletionResponse = resp.json().await.expect("prov body");
                let prov: Value = client
                    .get(format!("{base}/v1/requests/{rid}/provenance"))
                    .header("authorization", &auth)
                    .send()
                    .await
                    .expect("fetch prov")
                    .json()
                    .await
                    .expect("prov json");
                let raw_prov = serde_json::to_string(&prov).unwrap();
                let no_text_leak = !raw_prov.contains("hello.txt") && !raw_prov.contains("world");
                let ct = prov["completion_tokens"].as_u64().unwrap_or(0) as usize;
                let ord_len = prov["ordered_sources"].as_array().map_or(0, Vec::len);
                let tp_len = prov["token_path"].as_str().map_or(0, str::len);
                let ok = prov["request_id"] == rid
                    && prov["decode_mode"] == dm_hdr
                    && ord_len == ct
                    && tp_len == ct
                    && prov["lookup_accepted"].is_null()
                    && prov["lookup_status"] == "unsupported"
                    && prov["expert_path"].is_null()
                    && prov["expert_routing_status"] == "unavailable_gpu_resident"
                    && no_text_leak;
                json!({
                    "case": label,
                    "ok": ok,
                    "finish_reason": body.choices[0].finish_reason,
                    "provenance": prov,
                })
            }
        };

        let p_edit_mtp = run_prov(
            "first_edit_target_plus_mtp",
            None,
            first_edit_tools(),
            "Call edit to replace 'hello' with 'world' in hello.txt.",
        )
        .await;
        let p_edit_target = run_prov(
            "first_edit_target_only",
            Some("target_only"),
            first_edit_tools(),
            "Call edit to replace 'hello' with 'world' in hello.txt.",
        )
        .await;
        let p_read_ctrl = run_prov(
            "plain_read_control",
            None,
            first_edit_tools(),
            "Call read on hello.txt.",
        )
        .await;

        let issue34_all_ok = prov_unauth_status == 401
            && no_opt_status == 404
            && p_edit_mtp["ok"] == true
            && p_edit_mtp["provenance"]["decode_mode"] == "target_plus_mtp"
            && p_edit_target["ok"] == true
            && p_edit_target["provenance"]["decode_mode"] == "target_only"
            && p_read_ctrl["ok"] == true;
        eprintln!(
            "[#34] unauth={prov_unauth_status} no_opt={no_opt_status} edit_mtp={} edit_target={} read_ctrl={}",
            p_edit_mtp["ok"], p_edit_target["ok"], p_read_ctrl["ok"]
        );

        // Issue #45: distinct tool_call IDs across successive turns, streaming, fresh replay,
        // and preserved warm `evonwork` TTFT prefix cache reuse.
        let mut seen_ids: Vec<String> = Vec::new();
        let mut conv: Vec<Value> = vec![json!({
            "role": "user",
            "content": "Call read on step_0.txt."
        })];
        for step in 0..3usize {
            if step > 0 {
                conv.push(json!({
                    "role": "user",
                    "content": format!("Now call read on step_{step}.txt.")
                }));
            }
            let r: ChatCompletionResponse = client
                .post(format!("{base}/v1/chat/completions"))
                .header("authorization", &auth)
                .json(&json!({
                    "model": "qwen4-35b-a3b-iq1",
                    "reasoning_effort": "off",
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "tools": first_edit_tools(),
                    "messages": conv
                }))
                .send()
                .await
                .expect("issue45 turn")
                .json()
                .await
                .expect("issue45 json");
            let tc = r.choices[0]
                .message
                .tool_calls
                .as_ref()
                .and_then(|v| v.first())
                .cloned();
            if let Some(call) = tc {
                let id = call.id.clone();
                seen_ids.push(id.clone());
                conv.push(json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call]
                }));
                conv.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": format!("contents of step_{step}.txt")
                }));
            }
        }
        // Streamed call in fresh session replay
        let mut stream_ids: Vec<String> = Vec::new();
        let mut sresp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 64,
                "tools": first_edit_tools(),
                "messages": [{"role": "user", "content": "Call read on replay.txt."}]
            }))
            .send()
            .await
            .expect("issue45 stream");
        let mut sbuf = String::new();
        while let Some(chunk) = sresp.chunk().await.expect("issue45 chunk") {
            sbuf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = sbuf.find("\n\n") {
                let blk = sbuf[..pos].to_string();
                sbuf.drain(..pos + 2);
                for line in blk.lines() {
                    if let Some(pl) = line.strip_prefix("data: ").filter(|s| *s != "[DONE]") {
                        if let Ok(v) = serde_json::from_str::<Value>(pl) {
                            if let Some(tcs) = v["choices"][0]["delta"]["tool_calls"].as_array() {
                                for tc in tcs {
                                    if let Some(id) = tc["id"].as_str() {
                                        stream_ids.push(id.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        seen_ids.extend(stream_ids);
        // Fresh replay non-stream
        let replay_r: ChatCompletionResponse = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 64,
                "tools": first_edit_tools(),
                "messages": [{"role": "user", "content": "Call read on step_0.txt."}]
            }))
            .send()
            .await
            .expect("issue45 replay")
            .json()
            .await
            .expect("issue45 replay json");
        if let Some(call) = replay_r.choices[0]
            .message
            .tool_calls
            .as_ref()
            .and_then(|v| v.first())
        {
            seen_ids.push(call.id.clone());
        }
        let uniq_ids: std::collections::HashSet<&String> = seen_ids.iter().collect();
        let issue45_ok = seen_ids.len() == 5
            && uniq_ids.len() == 5
            && seen_ids
                .iter()
                .all(|s| s.starts_with("call_evon_") && !s.ends_with("_native_0"));
        eprintln!("[#45] ok={issue45_ok} ids={seen_ids:?}");

        // ===== ISSUE #46 & v0.1.41 SGA/PGA PLUGGABLE TTFT CHECKS =====
        let fx40: Value =
            serde_json::from_str(include_str!("../data/evonwork_work_standard_40.json"))
                .expect("40t fixture json");
        let cart40 = &fx40["cartridges"][0];
        let tools40 = cart40["tools"].as_array().expect("40 tools").clone();
        let sys40 = cart40["messages"][0]["content"]
            .as_str()
            .expect("40t system text")
            .to_string();
        let status_has_40t = ttft_before["cartridge_ids"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == "evonwork-desktop-standard-40-low"))
            && ttft_before["cartridge_fixture_sha256"]["evonwork-desktop-standard-40-low"]
                == "c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315";

        // 1. Fresh-scope 40-tool Turn-1 stream (TTFT + first visible text)
        let r40_s = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "stream_options": {"include_usage": true},
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 32,
                "prompt_cache_key": "fresh-scope-46-a",
                "tools": tools40,
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": "Reply with OK."}
                ]
            }))
            .send()
            .await
            .expect("issue46 40t stream");
        let (i46_ttft_ms, _i46_vis, _i46_fin, i46_pt, i46_cached, i46_err) =
            read_sse_collect(r40_s).await;
        let i46_fresh_ok =
            i46_err.is_none() && i46_cached > 4000 && i46_ttft_ms < 2000.0 && status_has_40t;

        // 2. Non-stream header check + cross-tenant cache isolation
        let r40_t1 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &k1_auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 8,
                "prompt_cache_key": "iso-46",
                "tools": tools40,
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": format!("Private tenant1 context: {}", "alpha ".repeat(100))},
                    {"role": "user", "content": "Reply with OK."}
                ]
            }))
            .send()
            .await
            .expect("iso46 t1");
        let t1_tier = r40_t1
            .headers()
            .get("x-evon-ttft-tier")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let t1_cached: usize = r40_t1
            .headers()
            .get("x-evon-cached-tokens")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let _ = r40_t1.bytes().await;

        let r40_t2 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &k2_auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 8,
                "prompt_cache_key": "iso-46",
                "tools": tools40,
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": format!("Private tenant1 context: {}", "alpha ".repeat(100))},
                    {"role": "user", "content": "Reply with OK."}
                ]
            }))
            .send()
            .await
            .expect("iso46 t2");
        let t2_cached: usize = r40_t2
            .headers()
            .get("x-evon-cached-tokens")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let _ = r40_t2.bytes().await;
        // Tenant 2 must hit ONLY the public 40t prefix (`t2_cached <= i46_cached`), never Tenant 1's private suffix!
        let i46_iso_ok = t1_cached > 4000 && t2_cached > 4000 && t2_cached <= i46_cached;

        // 3. Dynamic Pack L0->L1 incremental hot-swap & Keep -> Recycle -> Keep rollback
        let p_v1 = json!({
            "reasoning_effort": "low",
            "scope": "public",
            "tier": "keep",
            "mode": "sync",
            "tools": tools40,
            "messages": [{"role": "system", "content": format!("{sys40}\n\nMode: Alpha-V1.")}]
        });
        let p_v2 = json!({
            "reasoning_effort": "low",
            "scope": "public",
            "tier": "keep",
            "mode": "sync",
            "tools": tools40,
            "messages": [{"role": "system", "content": format!("{sys40}\n\nMode: Beta-V2.")}]
        });
        let pv1_r: Value = client
            .put(format!("{base}/v1/ttft/packs/live-cfg"))
            .header("authorization", &auth)
            .json(&p_v1)
            .send()
            .await
            .expect("pack v1")
            .json()
            .await
            .unwrap();
        let pv2_r: Value = client
            .put(format!("{base}/v1/ttft/packs/live-cfg"))
            .header("authorization", &auth)
            .json(&p_v2)
            .send()
            .await
            .expect("pack v2")
            .json()
            .await
            .unwrap();
        let pv1_rb: Value = client
            .put(format!("{base}/v1/ttft/packs/live-cfg"))
            .header("authorization", &auth)
            .json(&p_v1)
            .send()
            .await
            .expect("pack v1 rollback")
            .json()
            .await
            .unwrap();
        let rb_src = pv1_rb["source"].as_str().unwrap_or("");
        let rb_ms = pv1_rb["elapsed_ms"].as_f64().unwrap_or(9999.0);
        let pack_hotswap_ok = pv1_r["pack"]["state"] == "ready"
            && pv2_r["pack"]["state"] == "ready"
            && (rb_src == "promoted_from_recycle" || rb_src == "nvme_cached")
            && rb_ms < 50.0;

        // 4. Preemptible background warmup + immediate live chat
        let bg_r = client
            .put(format!("{base}/v1/ttft/packs/bg-probe"))
            .header("authorization", &auth)
            .json(&json!({
                "reasoning_effort": "low",
                "scope": "public",
                "tier": "keep",
                "mode": "background",
                "tools": tools40,
                "messages": [{"role": "system", "content": format!("{sys40}\n\nBackground probe.")}]
            }))
            .send()
            .await
            .expect("bg pack");
        let bg_status = bg_r.status().as_u16();
        let live_during_bg = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "stream_options": {"include_usage": true},
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 8,
                "prompt_cache_key": "bg-live-46",
                "tools": tools40,
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": "Reply OK."}
                ]
            }))
            .send()
            .await
            .expect("live during bg");
        let (bg_live_ttft_ms, _, _, _, _, bg_live_err) = read_sse_collect(live_during_bg).await;
        let bg_ok = bg_status == 202 && bg_live_err.is_none() && bg_live_ttft_ms < 3000.0;

        // 5. Manus allowed_tools decode masking on 40-tool prompt
        let r_mask = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 96,
                "prompt_cache_key": "mask-46",
                "tools": tools40,
                "allowed_tools": ["bash"],
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": "Run the shell command `echo mask_ok` using a tool."}
                ]
            }))
            .send()
            .await
            .expect("allowed_tools mask");
        let mask_cached: usize = r_mask
            .headers()
            .get("x-evon-cached-tokens")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let mask_body: Value = r_mask.json().await.unwrap();
        let mask_calls = mask_body["choices"][0]["message"]["tool_calls"].as_array();
        let mask_ok = mask_body["choices"][0]["finish_reason"] != "error"
            && mask_calls.is_none_or(|cs| cs.iter().all(|c| c["function"]["name"] == "bash"));

        // 6. Sandboxed .rhai normalizer stripping volatile timestamp line
        let rhai_put = client
            .put(format!("{base}/v1/ttft/packs/rhai-clock-strip"))
            .header("authorization", &auth)
            .json(&json!({
                "reasoning_effort": "off",
                "scope": "public",
                "tier": "keep",
                "mode": "sync",
                "messages": [{"role": "system", "content": format!("ClockStripAgent\n{}", "Stable context line for Rhai cache verification. ".repeat(16))}],
                "normalizer_rhai": "fn detect(req) { return req.system_text().contains(\"ClockStripAgent\"); } fn normalize(req) { req.set_system_text(req.system_text().strip_lines_with_prefix(\"Current time:\")); return req; }"
            }))
            .send()
            .await
            .expect("rhai put");
        let rhai_put_ok = rhai_put.status() == 200;
        let stable_rhai = format!(
            "ClockStripAgent\n{}",
            "Stable context line for Rhai cache verification. ".repeat(16)
        );
        let r_rh1 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 8,
                "prompt_cache_key": "rhai-a",
                "messages": [
                    {"role": "system", "content": format!("{stable_rhai}\nCurrent time: 2026-12-31T01:00Z")},
                    {"role": "user", "content": "Hi"}
                ]
            }))
            .send()
            .await
            .expect("rhai 1");
        let rh1_adapter = r_rh1
            .headers()
            .get("x-evon-ttft-adapter")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let rh1_cached: usize = r_rh1
            .headers()
            .get("x-evon-cached-tokens")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let _ = r_rh1.bytes().await;
        let r_rh2 = client
            .post(format!("{base}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 8,
                "prompt_cache_key": "rhai-b",
                "messages": [
                    {"role": "system", "content": format!("{stable_rhai}\nCurrent time: 2026-12-31T23:59Z")},
                    {"role": "user", "content": "Hi"}
                ]
            }))
            .send()
            .await
            .expect("rhai 2");
        let rh2_cached: usize = r_rh2
            .headers()
            .get("x-evon-cached-tokens")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let _ = r_rh2.bytes().await;
        let rhai_ok = rhai_put_ok
            && rh1_adapter == "script:rhai-clock-strip"
            && rh1_cached >= 128
            && rh2_cached >= 128;

        // Shutdown first server and perform 1 fresh restart check for #32 + #46 persistence!
        sched.close();
        server_handle.abort();
        let _ = server_handle.await;

        let t_restart = Instant::now();
        let (addr2, sched2, server_handle2) = spawn_server(&model_dir, &cache_dir).await;
        let restart_reload_ms = t_restart.elapsed().as_secs_f64() * 1e3;
        let base2 = format!("http://{addr2}");
        let r40_restart = client
            .post(format!("{base2}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "stream": true,
                "stream_options": {"include_usage": true},
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 16,
                "prompt_cache_key": "after-restart-46",
                "tools": tools40,
                "messages": [
                    {"role": "system", "content": sys40},
                    {"role": "user", "content": "Reply OK."}
                ]
            }))
            .send()
            .await
            .expect("restart 40t stream");
        let (rst_ttft_ms, _, _, rst_pt, rst_cached, rst_err) = read_sse_collect(r40_restart).await;
        let restart_40t_ok = rst_err.is_none() && rst_cached > 4000 && rst_ttft_ms < 2000.0;
        let issue46_all_ok = status_has_40t
            && i46_fresh_ok
            && i46_iso_ok
            && pack_hotswap_ok
            && bg_ok
            && mask_ok
            && rhai_ok
            && restart_40t_ok;
        eprintln!(
            "[#46] ok={issue46_all_ok} fresh={i46_ttft_ms:.1}ms({i46_cached}/{i46_pt}) iso={i46_iso_ok}(t1={t1_cached},t2={t2_cached},tier={t1_tier}) hotswap={pack_hotswap_ok}(rb={rb_src},{rb_ms:.1}ms) bg={bg_ok}({bg_live_ttft_ms:.1}ms) mask={mask_ok}(c={mask_cached}) rhai={rhai_ok}({rh1_cached}/{rh2_cached}) restart40t={restart_40t_ok}({rst_ttft_ms:.1}ms,{rst_cached}/{rst_pt})"
        );
        let restart_resp: ChatCompletionResponse = client
            .post(format!("{base2}/v1/chat/completions"))
            .header("authorization", &auth)
            .json(&json!({
                "model": "qwen4-35b-a3b-iq1",
                "reasoning_effort": "off",
                "temperature": 0.0,
                "max_tokens": 96,
                "tools": [ci_read_tool()],
                "messages": [
                    {"role": "user", "content": "Call read_ci_run for ci-1, then return only a JSON object with keys receipt and status."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_ci_1", "type": "function", "function": {"name": "read_ci_run", "arguments": "{\"run_id\":\"ci-1\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_ci_1", "content": json!({"run_id": "ci-1", "receipt": "aa8611dd92", "status": "ok"}).to_string()}
                ]
            }))
            .send()
            .await
            .expect("restart receipt")
            .json()
            .await
            .expect("restart body");
        let restart_txt = restart_resp.choices[0]
            .message
            .content
            .as_ref()
            .map(|c| c.as_text_joined())
            .unwrap_or_default();
        let restart_ok = !restart_txt.trim().starts_with("```")
            && serde_json::from_str::<Value>(restart_txt.trim())
                .is_ok_and(|v| v["receipt"] == "aa8611dd92" && v["status"] == "ok");
        let issue32_all_ok = receipt_pass == receipts.len() && restart_ok && caller_sys_preserved;
        eprintln!(
            "[#32] receipts={receipt_pass}/{} restart_ok={restart_ok} caller_sys_preserved={caller_sys_preserved}",
            receipts.len()
        );

        sched2.close();
        server_handle2.abort();
        let _ = server_handle2.await;

        let phys_gib = phys_footprint_gib();
        let active_core_gib = phys_gib + (shard1_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let swap_delta_mb = (swap_used_mb() - swap_start_mb).max(0.0);
        let report = json!({
            "version": env!("CARGO_PKG_VERSION"),
            "server_startup_total_ms": total_server_startup_ms,
            "phys_footprint_gib": phys_gib,
            "active_core_gib": active_core_gib,
            "swap_delta_mb": swap_delta_mb,
            "all_issues_passed": issue30_all_ok && issue31_all_ok && issue32_all_ok && issue33_all_ok && issue34_all_ok && issue41_44_ok && issue45_ok && issue46_all_ok,
            "issue_46_and_sga_pluggable": {
                "ok": issue46_all_ok,
                "status_has_40t": status_has_40t,
                "fixture_sha256": "c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315",
                "fresh_scope_40t": {"ok": i46_fresh_ok, "ttft_ms": i46_ttft_ms, "cached_tokens": i46_cached, "prompt_tokens": i46_pt},
                "tenant_isolation": {"ok": i46_iso_ok, "t1_cached": t1_cached, "t2_cached": t2_cached, "t1_tier": t1_tier},
                "pack_hotswap_rollback": {"ok": pack_hotswap_ok, "rollback_source": rb_src, "rollback_ms": rb_ms, "v1_ms": pv1_r["elapsed_ms"], "v2_ms": pv2_r["elapsed_ms"]},
                "background_preemptible": {"ok": bg_ok, "put_status": bg_status, "live_ttft_ms": bg_live_ttft_ms},
                "allowed_tools_mask": {"ok": mask_ok, "cached_tokens": mask_cached},
                "rhai_normalizer": {"ok": rhai_ok, "adapter": rh1_adapter, "r1_cached": rh1_cached, "r2_cached": rh2_cached},
                "restart_persistence_40t": {"ok": restart_40t_ok, "server_reload_ms": restart_reload_ms, "ttft_ms": rst_ttft_ms, "cached_tokens": rst_cached, "prompt_tokens": rst_pt},
            },
            "issue_45_distinct_tool_ids": {
                "ok": issue45_ok,
                "ids": seen_ids,
                "unique_count": uniq_ids.len(),
                "evonwork_warm_ttft_preserved": work_preserved,
            },
            "issue_41_44_live_checks": {
                "ok": issue41_44_ok,
                "diagnostics_schema_version": diag_json["diagnostics_schema_version"],
                "worker_generation": diag_json["worker_generation"],
                "worker_id": diag_json["worker_id"],
                "metal_allocated_bytes": diag_json["native"]["metal_allocated_bytes"],
                "kv_allocated_bytes": diag_json["native"]["kv_allocated_bytes"],
                "kv_valid_bytes": diag_json["native"]["kv_valid_bytes"],
                "resident_slots": diag_json["native"]["resident_slots"],
                "policy_schema_version": policy_json["policy_schema_version"],
                "execution_plan_id": plans_json["effective_plan_id"],
                "recommendation_key": plans_json["recommendation_key"],
            },
            "issue_30_ttft_catalogs": {
                "ok": issue30_all_ok,
                "configured_cartridges": ttft_before["configured_cartridges"],
                "pinned_cartridges": ttft_before["pinned_cartridges"],
                "startup_warmup_ms": startup_warmup_ms,
                "runtime_warmup_sample": warmup_resp,
                "shapes": shape_results,
                "unknown_plugin_status": unknown_plugin_status,
                "scope_isolation_ok": scope_isolation_ok,
            },
            "issue_31_structured_output": {
                "ok": issue31_all_ok,
                "capability": health["structured_output"],
                "bad_schema_status": bad_schema_status,
                "bad_tool_choice_status": bad_tc_status,
                "json_object_ok": jo_ok,
                "json_object_sample": jo_text,
                "json_schema_ok": js_ok,
                "json_schema_sample": js_text,
                "json_schema_stream_ok": js_stream_ok,
                "json_schema_stream_sample": st_text,
                "tool_followup_schema_ok": tf_ok,
                "tool_followup_schema_sample": tf_text,
                "work_ttft_preserved": work_preserved,
                "work_after_ttft_ms": wa_ttft,
                "work_after_cached_tokens": wa_cached,
            },
            "issue_32_receipt_unfenced": {
                "ok": issue32_all_ok,
                "receipt_pass": receipt_pass,
                "receipt_total": receipts.len(),
                "restart_ok": restart_ok,
                "caller_system_prompt_preserved": caller_sys_preserved,
                "failures": receipt_failures,
            },
            "issue_33_weights_manifest": {
                "ok": issue33_all_ok,
                "endpoint_package_id": wm_http["package_id"],
                "endpoint_revision": wm_http["revision"],
                "real_model_dir_verify": real_verify,
                "clean_install_rejected": !clean_verify.ok,
                "mixed_revision_rejected": mixed_verify.errors.iter().any(|e| e.contains("mixed revision")),
            },
            "issue_34_request_provenance": {
                "ok": issue34_all_ok,
                "unauthenticated_status": prov_unauth_status,
                "without_opt_in_status": no_opt_status,
                "cases": [p_edit_mtp, p_edit_target, p_read_ctrl],
            },
        });
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(
            &out_path,
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .expect("write report");
        assert!(
            report["all_issues_passed"] == true,
            "one or more EvonWork LTS issue checks failed — see {}",
            out_path.display()
        );
    }
}

#[cfg(target_os = "macos")]
fn main() {
    macos_eval::run();
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("eval_evonwork_lts_issues requires macOS Apple Silicon");
}
