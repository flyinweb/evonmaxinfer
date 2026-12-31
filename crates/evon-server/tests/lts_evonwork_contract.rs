//! LTS `evonwork-v1` external contract & reliability certification tests (`v0.1.23-lts`, `v0.1.24-lts` / `lts/v0.1.24`, `v0.1.25-lts` / `lts/v0.1.25`, `v0.1.37-lts` / `lts/v0.1.37`).
//!
//! Freezes CLI flags, `/health` & `--print-config-json` LTS metadata, OpenAI SSE streaming
//! wire format (`<think>` + `tool_calls` + `[DONE]`), tenant-isolated `prompt_cache_key`,
//! `EVONSNAP` v2 upgrade/corruption resilience, and RAII SSE cancellation permit safety.

use std::fs;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, Bytes};
use axum::http::{Request, StatusCode};
use evon_core::MemoryBudget;
use evon_kv::{
    read_v2_header_and_tokens, NvmeCheckpointIndex, KV_MODE_TAG_HADAMARD_Q4_0, SNAPSHOT_MAGIC,
    SNAPSHOT_V2_HEADER_BYTES, SNAPSHOT_VERSION,
};
use evon_server::{
    build_router, resolve_execution_plan, scoped_cache_key, validate_and_build_policy, AppState,
    AuthenticatedCaller, ChatCompletionRequest, ChatCompletionResponse, CompletionChoice,
    CompletionMessage, InferenceBackend, KeyRole, KeyStore, MemoryPolicyInput, MockBackend,
    RequestScheduler, SchedulerConfig, ServerError, ServerMetrics, TtftConfig, TtftFramework,
    Usage, DIAGNOSTICS_SCHEMA_VERSION, EXECUTION_PLAN_SCHEMA_VERSION, POLICY_SCHEMA_VERSION,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

fn lts_test_router(backend: Arc<dyn InferenceBackend>, max_concurrent: usize) -> axum::Router {
    let policy = validate_and_build_policy(&MemoryPolicyInput {
        max_ssd_bytes: 20 << 30,
        hot_ram_mib: 0,
        metal_limit_mib: 0,
        max_slots: max_concurrent,
        max_ctx: 82_944,
        max_active_core_gib: 12.0,
        mandatory_pinned_presets: false,
        host_ram_bytes: 96 << 30,
        shard1_gib: 9.435,
    })
    .expect("valid lts policy");
    let execution_plan = resolve_execution_plan(
        "auto",
        "m2max-38c",
        max_concurrent,
        96 << 30,
        "default",
        "test-digest".into(),
        "macOS test".into(),
    );
    build_router(AppState {
        backend,
        budget: MemoryBudget::default(),
        active_shard_bytes: 0,
        mmproj_path: None,
        enforce_coding_preset: true,
        metrics: Arc::new(ServerMetrics::default()),
        scheduler: RequestScheduler::new(SchedulerConfig {
            max_concurrent,
            max_queue_depth: 16,
            queue_timeout_ms: 5_000,
        }),
        key_store: KeyStore::open_dev(),
        ttft: Arc::new(
            TtftFramework::from_config(TtftConfig {
                enabled_presets: vec!["evonwork".into()],
                ..TtftConfig::default()
            })
            .expect("evonwork ttft config"),
        ),
        policy,
        execution_plan,
    })
}

struct DripSseBackend;

#[async_trait]
impl InferenceBackend for DripSseBackend {
    fn name(&self) -> &str {
        "lts-drip-mock"
    }

    fn model_alias(&self) -> &str {
        "qwen4-35b-a3b-iq1"
    }

    async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ServerError> {
        Ok(ChatCompletionResponse {
            id: "chatcmpl-lts".into(),
            object: "chat.completion".into(),
            model: req.model,
            choices: vec![CompletionChoice {
                index: 0,
                message: CompletionMessage {
                    role: "assistant".into(),
                    content: Some(evon_server::MessageContent::Text("ok".into())),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    cache_control: None,
                },
                finish_reason: "stop".into(),
            }],
            usage: Some(Usage {
                prompt_tokens: 4,
                completion_tokens: 1,
                total_tokens: 5,
                prompt_tokens_details: None,
            }),
        })
    }

    async fn chat_completion_stream(
        &self,
        _req: ChatCompletionRequest,
    ) -> Result<Body, ServerError> {
        let stream = futures_util::stream::unfold(0u8, |step| async move {
            match step {
                0 => Some((
                    Ok::<_, std::io::Error>(Bytes::from(
                        "data: {\"id\":\"chatcmpl-lts\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n",
                    )),
                    1,
                )),
                1 => {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    Some((Ok(Bytes::from("data: [DONE]\n\n")), 2))
                }
                _ => None,
            }
        });
        Ok(Body::from_stream(stream))
    }
}

#[test]
fn lts_cli_flags_and_print_config_json_contract_frozen() {
    let bin = env!("CARGO_BIN_EXE_evonmaxinfer-server");
    let tmp = tempfile::tempdir().expect("tempdir");
    let out = Command::new(bin)
        .args([
            "--model-dir",
            tmp.path().to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--max-ctx",
            "82944",
            "--ttft-presets",
            "evonwork",
            "--ttft-cache-dir",
            tmp.path().join("ttft_v2").to_str().unwrap(),
            "--ttft-ssd-gb",
            "20",
            "--no-ttft-warmup",
            "--print-config-json",
        ])
        .output()
        .expect("run evonmaxinfer-server --print-config-json");
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cfg: Value = serde_json::from_slice(&out.stdout).expect("valid JSON config");
    assert_eq!(cfg["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(cfg["lts"], true);
    assert_eq!(cfg["release_channel"], "lts");
    assert_eq!(cfg["contract_version"], "evonwork-v1");
    assert_eq!(cfg["host"], "127.0.0.1");
    assert_eq!(cfg["port"], 18080);
    assert_eq!(cfg["native_model_dir_configured"], true);
    assert_eq!(cfg["ttft"]["eager_warmup"], false);
    assert_eq!(cfg["ttft"]["enabled_presets"], json!(["evonwork"]));
}

#[tokio::test]
async fn lts_http_health_ttft_sse_and_tenant_isolation_contract() {
    let app = lts_test_router(Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")), 1);

    // 1. /health includes additive LTS metadata + legacy fields intact
    let res = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["status"], "ok");
    assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(body["lts"], true);
    assert_eq!(body["release_channel"], "lts");
    assert_eq!(body["contract_version"], "evonwork-v1");
    assert_eq!(body["native_tool_calling"], true);
    assert_eq!(body["active_core_limit_gib"], 12.0);

    // 2. /v1/ttft/status & /v1/ttft/warmup respond OK
    let res = app
        .clone()
        .oneshot(Request::get("/v1/ttft/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/ttft/warmup")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "id": "evonwork-lts-warmup",
                        "messages": [{"role": "system", "content": "evonwork lts warmup"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // 3. Streaming SSE /v1/chat/completions emits valid chunk + [DONE]
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "stream": true,
                        "prompt_cache_key": "sess-evonwork-1",
                        "messages": [{"role": "user", "content": "ping"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let sse = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
        .expect("utf8 sse");
    assert!(sse.contains("data: "), "missing SSE data frame: {sse}");
    assert!(sse.contains("data: [DONE]"), "missing [DONE]: {sse}");

    // 4. Tenant-isolated prompt_cache_key derivation
    let ca = AuthenticatedCaller {
        key_id: "key-a".into(),
        user_id: "tenant-a".into(),
        role: KeyRole::User,
        is_anonymous: false,
    };
    let cb = AuthenticatedCaller {
        key_id: "key-b".into(),
        user_id: "tenant-b".into(),
        role: KeyRole::User,
        is_anonymous: false,
    };
    let a = scoped_cache_key(&ca, None, Some("sess-shared"));
    let b = scoped_cache_key(&cb, None, Some("sess-shared"));
    assert_ne!(a, b);
    assert!(a.is_some() && b.is_some());
}

#[test]
fn lts_evonsnap_v2_upgrade_and_corruption_resilience() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fp = [0x42u8; 32];
    let other_fp = [0x99u8; 32];

    // 1. Bad magic
    fs::write(tmp.path().join("bad_magic.evonsnap"), b"NOTSNAP!").unwrap();
    // 2. Old v1 format header
    let mut v1 = Vec::new();
    v1.extend_from_slice(SNAPSHOT_MAGIC);
    v1.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    v1.extend_from_slice(&[0u8; 64]);
    fs::write(tmp.path().join("old_v1.evonsnap"), &v1).unwrap();
    // 3. Mismatched model fingerprint (upgrade across model/quant change)
    let mut wrong_fp = vec![0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
    wrong_fp[..8].copy_from_slice(SNAPSHOT_MAGIC);
    wrong_fp[8..12].copy_from_slice(&2u32.to_le_bytes());
    wrong_fp[12..44].copy_from_slice(&other_fp);
    wrong_fp[44] = KV_MODE_TAG_HADAMARD_Q4_0;
    fs::write(tmp.path().join("wrong_fp.evonsnap"), &wrong_fp).unwrap();
    // 4. Truncated v2 header
    let mut trunc = vec![0u8; 24];
    trunc[..8].copy_from_slice(SNAPSHOT_MAGIC);
    trunc[8..12].copy_from_slice(&2u32.to_le_bytes());
    fs::write(tmp.path().join("truncated.evonsnap"), &trunc).unwrap();
    // 5. Wrong kv_mode tag
    let mut wrong_kv = vec![0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
    wrong_kv[..8].copy_from_slice(SNAPSHOT_MAGIC);
    wrong_kv[8..12].copy_from_slice(&2u32.to_le_bytes());
    wrong_kv[12..44].copy_from_slice(&fp);
    wrong_kv[44] = 0; // F16 instead of HadamardQ4_0
    fs::write(tmp.path().join("wrong_kv.evonsnap"), &wrong_kv).unwrap();

    for name in [
        "bad_magic.evonsnap",
        "old_v1.evonsnap",
        "wrong_fp.evonsnap",
        "truncated.evonsnap",
        "wrong_kv.evonsnap",
    ] {
        let res = read_v2_header_and_tokens(&tmp.path().join(name), &fp, KV_MODE_TAG_HADAMARD_Q4_0);
        assert!(res.is_err(), "{name} must be rejected cleanly");
    }

    let idx = NvmeCheckpointIndex::open(
        tmp.path(),
        1024 * 1024 * 1024,
        &fp,
        KV_MODE_TAG_HADAMARD_Q4_0,
    )
    .expect("index opens cleanly skipping corrupt/stale files");
    assert_eq!(idx.len(), 0);
    assert_eq!(idx.total_disk_bytes(), 0);
}

#[tokio::test]
async fn lts_raii_sse_cancellation_leaks_zero_permits_across_50_cycles() {
    let app = lts_test_router(Arc::new(DripSseBackend), 1);
    for i in 0..50usize {
        let res = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen4-35b-a3b-iq1",
                            "stream": true,
                            "messages": [{"role": "user", "content": format!("abort-{i}")}]
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let mut body = res.into_body();
        // Read first SSE chunk then drop stream immediately before [DONE].
        let first = body.frame().await.expect("first frame").expect("ok frame");
        assert!(first.is_data());
        drop(body);
    }

    // Health check confirms zero leaked active or queued slots.
    let res = app
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let health: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health["concurrency"]["active"], 0);
    assert_eq!(health["concurrency"]["queued"], 0);
}

#[tokio::test]
async fn lts_v0125_evonwork_issues_30_31_33_34_contract() {
    let app = lts_test_router(Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")), 1);

    // Issue #46: evonwork preset now includes 11 cartridges (9 existing + 40-tool Standard + session variant)
    let res = app
        .clone()
        .oneshot(Request::get("/v1/ttft/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let st: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(st["registered_adapters"], json!(["evonwork"]));
    assert_eq!(st["configured_cartridges"], 11);
    assert_eq!(st["pack_schema_version"], "evonwork-ttft-packs-v1");
    assert!(st["cartridge_ids"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "evonwork-desktop-standard-40-low"));
    assert_eq!(
        st["cartridge_fixture_sha256"]["evonwork-desktop-standard-40-low"],
        "c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315"
    );

    // Issue #31: /health exposes structured_output capability + invalid schema/tool_choice return 400
    let res = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let health: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(health["structured_output"]["enabled"], true);
    assert_eq!(health["structured_output"]["json_object"], true);
    assert_eq!(health["structured_output"]["json_schema"], true);
    assert_eq!(health["structured_output"]["strict_only"], true);
    assert_eq!(health["structured_output"]["constrained_decoding"], true);
    assert_eq!(health["weights_manifest"]["package_id"], "iq1-research-v1");
    assert_eq!(
        health["weights_manifest"]["endpoint"],
        "/v1/weights/manifest"
    );
    assert_eq!(health["request_provenance"]["enabled"], true);
    assert_eq!(
        health["request_provenance"]["lookup_speculative"],
        "unsupported"
    );
    assert_eq!(
        health["request_provenance"]["expert_routing"],
        "unavailable_gpu_resident"
    );

    // Reject unsupported response_format schema with explicit HTTP 400 invalid_json_schema
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "bad_schema",
                                "strict": true,
                                "schema": {
                                    "type": "object",
                                    "properties": {},
                                    "required": [],
                                    "additionalProperties": true
                                }
                            }
                        },
                        "messages": [{"role": "user", "content": "hi"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let err: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err["error"]["code"], "invalid_json_schema");

    // Reject response_format + tools without tool_choice: "none"
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "response_format": {"type": "json_object"},
                        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
                        "tool_choice": "auto",
                        "messages": [{"role": "user", "content": "hi"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let err: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err["error"]["code"], "unsupported_tool_choice");

    // Reject unknown tool_choice mode
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "tool_choice": "bogus",
                        "messages": [{"role": "user", "content": "hi"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let err: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(err["error"]["code"], "unsupported_tool_choice");

    // Issue #33: GET /v1/weights/manifest + --print-weights-manifest CLI
    let res = app
        .clone()
        .oneshot(
            Request::get("/v1/weights/manifest")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let wm: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(wm["package_id"], "iq1-research-v1");
    assert_eq!(wm["revision"], "6b9bcef569dab934c21786cc4ac90adbb8a5062a");
    assert_eq!(wm["shards"].as_array().unwrap().len(), 2);

    let bin = env!("CARGO_BIN_EXE_evonmaxinfer-server");
    let out = Command::new(bin)
        .arg("--print-weights-manifest")
        .output()
        .expect("run --print-weights-manifest");
    assert!(out.status.success());
    let cli_wm: Value = serde_json::from_slice(&out.stdout).expect("valid manifest JSON");
    assert_eq!(cli_wm, wm);

    // Issue #34: unknown provenance returns 404; invalid x-evon-decode-mode returns 400
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-evon-decode-mode", "invalid_mode")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "messages": [{"role": "user", "content": "hi"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    let res = app
        .oneshot(
            Request::get("/v1/requests/evon-missing/provenance")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    // Verify RequestProvenance wire shape carries explicit null/status distinction
    let sample_prov = evon_server::RequestProvenance {
        request_id: "evon-0".into(),
        decode_mode: "target_only".into(),
        prompt_tokens: 10,
        cached_prompt_tokens: 0,
        completion_tokens: 3,
        speculative_proposed: Some(0),
        speculative_drafted: Some(0),
        speculative_accepted: Some(0),
        lookup_accepted: None,
        lookup_status: "unsupported".into(),
        expert_routing_status: "unavailable_gpu_resident".into(),
        expert_path: None,
        ordered_sources: vec!["target".into(), "draft".into(), "forced".into()],
        sources_truncated: false,
        sources_total: 3,
        token_path: "TDF".into(),
        mtp_draft_k: Some(0),
        adaptive_mtp: Some(false),
        finish_reason: "stop".into(),
        ttft_ms: Some(12.3),
        decode_ms: Some(45.6),
        decode_tok_s: Some(43.8),
        cache_hit_tier: Some("SGA_KEEP".into()),
        diverged_at_token: None,
        nearest_candidate_id: Some("evonwork-desktop-standard-40-low".into()),
    };
    let pj = serde_json::to_value(&sample_prov).unwrap();
    assert_eq!(pj["token_path"], "TDF");
    assert_eq!(pj["speculative_proposed"], 0);
    assert!(pj["lookup_accepted"].is_null());
    assert_eq!(pj["lookup_status"], "unsupported");
    assert!(pj["expert_path"].is_null());
    assert_eq!(pj["expert_routing_status"], "unavailable_gpu_resident");
}

#[tokio::test]
async fn lts_v0140_evonwork_issues_41_42_43_44_contract() {
    let app = lts_test_router(Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")), 1);

    // #41: /nano/diagnostics exposes schema version, worker identity, views.js native fields, availability, memory_overlaps
    let res = app
        .clone()
        .oneshot(
            Request::get("/nano/diagnostics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let diag: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        diag["diagnostics_schema_version"],
        DIAGNOSTICS_SCHEMA_VERSION
    );
    assert_eq!(diag["policy_schema_version"], POLICY_SCHEMA_VERSION);
    assert!(diag["worker_generation"].is_u64());
    assert!(diag["worker_id"].is_string());
    assert_eq!(diag["engine_profile"]["disk_backed"], false);
    for key in [
        "metal_allocated_bytes",
        "metal_recommended_bytes",
        "kv_allocated_bytes",
        "kv_valid_bytes",
        "resident_slots",
        "sampled_at",
        "prefix_storage_bytes",
        "prefix_budget_bytes",
        "prefix_disk_bytes",
        "prefix_disk_limit",
        "parked_ring_bytes",
        "admission_capacity",
    ] {
        assert!(
            diag["native"].get(key).is_some(),
            "missing native.{key} in /nano/diagnostics"
        );
    }
    assert_eq!(
        diag["availability"]["hot_prefix_ram"],
        "disabled_disk_backed"
    );
    assert_eq!(
        diag["memory_overlaps"]["prefix_disk_bytes_is_nvme_not_ram"],
        true
    );

    // #43: GET /v1/policy + /v1/ttft/status policy/slot fields
    let res = app
        .clone()
        .oneshot(Request::get("/v1/policy").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let pol: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(pol["policy_schema_version"], POLICY_SCHEMA_VERSION);
    assert_eq!(pol["restart_required"], true);
    assert_eq!(pol["persistent_across_restart"], true);
    assert_eq!(pol["zero_ssd_coexists_with_pinned_presets"], false);
    assert_eq!(pol["hot_ram_budget_bytes"], 0);
    assert_eq!(pol["hot_ram_budget_read_only"], true);
    assert_eq!(pol["first_checkpoint_tokens"], 128);
    assert_eq!(pol["first_checkpoint_read_only"], true);

    let res = app
        .clone()
        .oneshot(Request::get("/v1/ttft/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let ttft: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(ttft["effective_slots"], 1);
    assert_eq!(ttft["policy_schema_version"], POLICY_SCHEMA_VERSION);
    assert!(ttft["max_supported_slots"].as_u64().unwrap() >= 1);

    // #44: GET /v1/execution-plans + workload query key differentiation
    let res = app
        .clone()
        .oneshot(
            Request::get("/v1/execution-plans?workload=agent-tools")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let p_agent: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(p_agent["schema_version"], EXECUTION_PLAN_SCHEMA_VERSION);
    assert_eq!(p_agent["workload"], "agent-tools");
    assert_eq!(p_agent["alternatives"].as_array().unwrap().len(), 3);

    let res = app
        .oneshot(
            Request::get("/v1/execution-plans?workload=cold-32k")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let p_cold: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_ne!(p_agent["recommendation_key"], p_cold["recommendation_key"]);

    // CLI pre-allocation rejection: --ttft-ssd-gb 0 with mandatory pinned presets fails BEFORE creating cache dir
    let bin = env!("CARGO_BIN_EXE_evonmaxinfer-server");
    let tmp = tempfile::tempdir().expect("tempdir");
    let untouched = tmp.path().join("must_not_exist");
    let rej = Command::new(bin)
        .args([
            "--ttft-presets",
            "evonwork",
            "--ttft-cache-dir",
            untouched.to_str().unwrap(),
            "--ttft-ssd-gb",
            "0",
            "--print-config-json",
        ])
        .output()
        .expect("run zero ssd rejection");
    assert!(
        !rej.status.success(),
        "zero SSD with pinned presets must fail"
    );
    assert!(
        !untouched.exists(),
        "cache dir must not be created on rejection"
    );
    let stderr_json: Value =
        serde_json::from_slice(&rej.stderr).expect("structured PolicyRejection JSON on stderr");
    assert_eq!(
        stderr_json["code"],
        "zero_ssd_incompatible_with_pinned_presets"
    );

    // Invalid execution plan falls back safely to automatic on --print-config-json
    let fb = Command::new(bin)
        .args([
            "--ttft-presets",
            "evonwork",
            "--ttft-ssd-gb",
            "12",
            "--execution-plan",
            "nonexistent-plan-xyz",
            "--no-ttft-warmup",
            "--print-config-json",
        ])
        .output()
        .expect("run fallback plan");
    assert!(
        fb.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&fb.stderr)
    );
    let fb_json: Value = serde_json::from_slice(&fb.stdout).expect("valid config json");
    assert_eq!(fb_json["policy"]["max_ssd_bytes"], 12u64 << 30);
    assert_eq!(fb_json["execution_plan"]["fallback_applied"], true);
}

#[tokio::test]
async fn lts_v0141_issue46_packs_allowed_tools_cache_control_and_rhai_contract() {
    let ks = KeyStore::new(Some("evk-admin-secret-0123456789"), None).expect("admin keystore");
    let issued = ks
        .issue_key(evon_server::CreateKeyRequest {
            name: "tenant-u".into(),
            user_id: Some("u1".into()),
            role: Some(KeyRole::User),
            rpm_limit: None,
            max_inflight: None,
        })
        .expect("issue user key");
    let admin_auth = "Bearer evk-admin-secret-0123456789";
    let user_auth = format!("Bearer {}", issued.key);
    let policy = validate_and_build_policy(&MemoryPolicyInput {
        max_ssd_bytes: 20 << 30,
        hot_ram_mib: 0,
        metal_limit_mib: 0,
        max_slots: 1,
        max_ctx: 82_944,
        max_active_core_gib: 12.0,
        mandatory_pinned_presets: false,
        host_ram_bytes: 96 << 30,
        shard1_gib: 9.435,
    })
    .unwrap();
    let app = build_router(AppState {
        backend: Arc::new(MockBackend::new("qwen4-35b-a3b-iq1")),
        budget: MemoryBudget::default(),
        active_shard_bytes: 0,
        mmproj_path: None,
        enforce_coding_preset: true,
        metrics: Arc::new(ServerMetrics::default()),
        scheduler: RequestScheduler::new(SchedulerConfig::default()),
        key_store: ks,
        ttft: Arc::new(
            TtftFramework::from_config(TtftConfig {
                enabled_presets: vec!["evonwork".into()],
                ..TtftConfig::default()
            })
            .unwrap(),
        ),
        policy,
        execution_plan: resolve_execution_plan(
            "auto",
            "m2max-38c",
            1,
            96 << 30,
            "default",
            "test-digest".into(),
            "macOS test".into(),
        ),
    });

    // 1. PUT pack with private local path under scope=public -> 400 rejection
    let res = app
        .clone()
        .oneshot(
            Request::put("/v1/ttft/packs/leak-test")
                .header("authorization", admin_auth)
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "scope": "public",
                        "messages": [{"role": "system", "content": format!("Home is {}", concat!("/Us", "ers/alice/secret"))}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    // 2. Non-admin PUT with normalizer_rhai -> 403 Forbidden
    let res = app
        .clone()
        .oneshot(
            Request::put("/v1/ttft/packs/scripted")
                .header("authorization", &user_auth)
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "messages": [{"role": "system", "content": "CustomAgent"}],
                        "normalizer_rhai": "fn detect(req) { return true; }"
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);

    // 3. Admin PUT with valid pack + .rhai -> 200 OK; repeat PUT -> already_warm (< 1 ms)
    let put_body = serde_json::to_vec(&json!({
        "scope": "public",
        "messages": [{"role": "system", "content": "CustomAgent static prompt"}],
        "normalizer_rhai": "fn detect(req) { return req.system_text().contains(\"CustomAgent\"); } fn normalize(req) { req.set_system_text(req.system_text().strip_lines_with_prefix(\"Clock:\")); return req; }"
    }))
    .unwrap();
    let res = app
        .clone()
        .oneshot(
            Request::put("/v1/ttft/packs/scripted")
                .header("authorization", admin_auth)
                .header("content-type", "application/json")
                .body(Body::from(put_body.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let res2 = app
        .clone()
        .oneshot(
            Request::put("/v1/ttft/packs/scripted")
                .header("authorization", admin_auth)
                .header("content-type", "application/json")
                .body(Body::from(put_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res2.status(), StatusCode::OK);
    let b2: Value =
        serde_json::from_slice(&res2.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(b2["source"], "already_warm");

    // 4. DELETE demotes to SGA_RECYCLE; GET shows recycled
    let res_del = app
        .clone()
        .oneshot(
            Request::delete("/v1/ttft/packs/scripted")
                .header("authorization", admin_auth)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del.status(), StatusCode::OK);
    let bd: Value =
        serde_json::from_slice(&res_del.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(bd["recycled"], true);
    assert_eq!(bd["pack"]["tier"], "SGA_RECYCLE");

    // 5. allowed_tools filters MockBackend to allowed tool; >4 cache_control -> 400
    let res_at = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", admin_auth)
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "tools": [
                            {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
                            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}
                        ],
                        "allowed_tools": ["bash"],
                        "messages": [{"role": "user", "content": "run ls"}]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_at.status(), StatusCode::OK);
    let bat: Value =
        serde_json::from_slice(&res_at.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        bat["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "bash"
    );

    let res_cc5 = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("authorization", admin_auth)
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "qwen4-35b-a3b-iq1",
                        "messages": [
                            {"role": "system", "content": "a", "cache_control": {"type": "ephemeral"}},
                            {"role": "user", "content": "b", "cache_control": {"type": "ephemeral"}},
                            {"role": "assistant", "content": "c", "cache_control": {"type": "ephemeral"}},
                            {"role": "user", "content": "d", "cache_control": {"type": "ephemeral"}},
                            {"role": "user", "content": "e", "cache_control": {"type": "ephemeral"}}
                        ]
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_cc5.status(), StatusCode::BAD_REQUEST);

    // 6. CLI --ttft-builtin-cartridges false + --ttft-pack-dir
    let bin = env!("CARGO_BIN_EXE_evonmaxinfer-server");
    let pdir = tempfile::tempdir().unwrap();
    fs::write(
        pdir.path().join("custom.json"),
        r#"{"cartridges":[{"id":"byo-pack","messages":[{"role":"system","content":"BYO"}]}]}"#,
    )
    .unwrap();
    let out = Command::new(bin)
        .args([
            "--ttft-presets",
            "evonwork",
            "--ttft-builtin-cartridges",
            "false",
            "--ttft-pack-dir",
            pdir.path().to_str().unwrap(),
            "--no-ttft-warmup",
            "--print-config-json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cfg: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(cfg["ttft"]["builtin_cartridges"], false);
    assert_eq!(cfg["ttft"]["pack_dir_configured"], true);
    assert_eq!(cfg["ttft"]["cartridge_ids"], json!(["byo-pack"]));
}
