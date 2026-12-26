//! CLI entrypoint for `evonmaxinfer-server`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use evon_core::{MemoryBudget, Qwen4Config};
use evon_server::{
    build_router, AppState, InferenceBackend, KeyStore, MockBackend, RequestScheduler,
    SchedulerConfig, ServerMetrics, SidecarBackend,
};
use tracing_subscriber::EnvFilter;

/// Production Rust + Metal inference server for 16 GB Apple Silicon Macs.
#[derive(Debug, Parser)]
#[command(name = "evonmaxinfer-server", version, about)]
struct Args {
    /// Listen host (defaults to loopback for safety).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Listen port.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Model alias exposed via `/v1/models`.
    #[arg(long, default_value = "qwen4-35b-a3b-iq1")]
    model: String,
    /// Upstream verified Metal backend URL (omit to run built-in mock backend).
    #[arg(long, env = "EVON_SIDECAR_URL")]
    sidecar_url: Option<String>,
    /// Local directory containing `evon-00001/00002-of-00002.gguf` for native pure Rust + Metal inference.
    #[arg(long, env = "EVON_MODEL_DIR")]
    model_dir: Option<PathBuf>,
    /// Maximum context length allocated for the native Metal backend.
    #[arg(long, default_value_t = 82_944, env = "EVON_MAX_CTX")]
    max_ctx: usize,
    /// Optional path to a Qwen4 multimodal projector (`mmproj`) GGUF shard.
    #[arg(long, env = "EVON_MMPROJ_PATH")]
    mmproj: Option<String>,
    /// Active shard file size in bytes (for accurate active-core reporting).
    #[arg(long, default_value_t = 0)]
    active_shard_bytes: u64,
    /// Hard active-core ceiling in GiB.
    #[arg(long, default_value_t = 12.0)]
    max_active_core_gib: f64,
    /// Maximum concurrent backend executions (default `1` for 16 GB / 80K safety).
    #[arg(long, default_value_t = 1, env = "EVON_MAX_CONCURRENT")]
    max_concurrent: usize,
    /// Maximum admitted requests waiting behind active executions.
    #[arg(long, default_value_t = 16, env = "EVON_MAX_QUEUE_DEPTH")]
    max_queue_depth: usize,
    /// Maximum milliseconds a request may wait in the queue before HTTP `503`.
    #[arg(long, default_value_t = 30_000, env = "EVON_QUEUE_TIMEOUT_MS")]
    queue_timeout_ms: u64,
    /// Owner admin bearer key enabling `/admin/*` and bearer auth on `/v1/*`.
    #[arg(long, env = "EVON_ADMIN_KEY")]
    admin_key: Option<String>,
    /// Optional JSON file storing issued key metadata and SHA-256 digests (`0o600`).
    #[arg(long, env = "EVON_KEYS_FILE")]
    keys_file: Option<PathBuf>,
    /// Print effective JSON configuration and exit (code-agent friendly introspection).
    #[arg(long)]
    print_config_json: bool,
}

async fn shutdown_signal(scheduler: Arc<RequestScheduler>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received; closing admission queue and draining active work");
    scheduler.close();
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let args = Args::parse();
    let mut cfg = Qwen4Config::default();
    cfg.multimodal.mmproj_path.clone_from(&args.mmproj);
    let budget = MemoryBudget {
        max_active_core_gib: args.max_active_core_gib,
        ..Default::default()
    };
    let sched_cfg = SchedulerConfig {
        max_concurrent: args.max_concurrent,
        max_queue_depth: args.max_queue_depth,
        queue_timeout_ms: args.queue_timeout_ms,
    };
    let key_store = KeyStore::new(args.admin_key.as_deref(), args.keys_file)?;

    if args.print_config_json {
        // Never print secret admin keys in config introspection output.
        let out = serde_json::json!({
            "model": args.model,
            "host": args.host,
            "port": args.port,
            "qwen4": cfg,
            "memory_budget": budget,
            "concurrency": sched_cfg,
            "auth_enabled": key_store.auth_enabled(),
            "sidecar_configured": args.sidecar_url.is_some(),
            "native_model_dir_configured": args.model_dir.is_some(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let mut active_shard_bytes = args.active_shard_bytes;
    let backend: Arc<dyn InferenceBackend> = if let Some(dir) = args.model_dir {
        #[cfg(target_os = "macos")]
        {
            let nb = evon_server::NativeMetalBackend::load_concurrent(
                dir,
                args.model.clone(),
                args.max_ctx,
                evon_core::QsaKvMode::HadamardQ4_0,
                sched_cfg.effective_max_concurrent(),
            )?;
            if active_shard_bytes == 0 {
                active_shard_bytes = nb.active_shard_bytes();
            }
            Arc::new(nb)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = dir;
            return Err("native Metal backend requires macOS Apple Silicon".into());
        }
    } else if let Some(url) = args.sidecar_url {
        Arc::new(SidecarBackend::new(url, args.model)?)
    } else {
        Arc::new(MockBackend::new(args.model))
    };

    let scheduler = RequestScheduler::new(sched_cfg);
    let state = AppState {
        backend,
        budget,
        active_shard_bytes,
        mmproj_path: args.mmproj,
        enforce_coding_preset: true,
        metrics: Arc::new(ServerMetrics::default()),
        scheduler: Arc::clone(&scheduler),
        key_store,
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        %addr,
        limit_gib = args.max_active_core_gib,
        max_concurrent = sched_cfg.effective_max_concurrent(),
        max_queue_depth = sched_cfg.max_queue_depth,
        auth_enabled = state.key_store.auth_enabled(),
        "evonmaxinfer-server listening"
    );
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal(scheduler))
        .await?;
    Ok(())
}
