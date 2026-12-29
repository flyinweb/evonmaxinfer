//! LTS `evonwork-v1` external contract & reliability certification tests (`v0.1.23-lts`, `v0.1.24-lts` / `lts/v0.1.24`).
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
    build_router, scoped_cache_key, AppState, AuthenticatedCaller, ChatCompletionRequest,
    ChatCompletionResponse, CompletionChoice, CompletionMessage, InferenceBackend, KeyRole,
    KeyStore, MockBackend, RequestScheduler, SchedulerConfig, ServerError, ServerMetrics,
    TtftConfig, TtftFramework, Usage,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

fn lts_test_router(backend: Arc<dyn InferenceBackend>, max_concurrent: usize) -> axum::Router {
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
