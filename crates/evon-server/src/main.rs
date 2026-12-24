//! CLI entrypoint for `evonmaxinfer-server`.

use std::net::SocketAddr;
use std::sync::Arc;

use clap::Parser;
use evon_core::{MemoryBudget, Qwen4Config};
use evon_server::{
    build_router, AppState, InferenceBackend, MockBackend, ServerMetrics, SidecarBackend,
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
    /// Optional path to a Qwen4 multimodal projector (`mmproj`) GGUF shard.
    #[arg(long, env = "EVON_MMPROJ_PATH")]
    mmproj: Option<String>,
    /// Active shard file size in bytes (for accurate active-core reporting).
    #[arg(long, default_value_t = 0)]
    active_shard_bytes: u64,
    /// Hard active-core ceiling in GiB.
    #[arg(long, default_value_t = 12.0)]
    max_active_core_gib: f64,
    /// Print effective JSON configuration and exit (code-agent friendly introspection).
    #[arg(long)]
    print_config_json: bool,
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

    if args.print_config_json {
        let out = serde_json::json!({
            "model": args.model,
            "host": args.host,
            "port": args.port,
            "qwen4": cfg,
            "memory_budget": budget,
            "sidecar_configured": args.sidecar_url.is_some(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    let backend: Arc<dyn InferenceBackend> = match args.sidecar_url {
        Some(url) => Arc::new(SidecarBackend::new(url, args.model)?),
        None => Arc::new(MockBackend::new(args.model)),
    };

    let state = AppState {
        backend,
        budget,
        active_shard_bytes: args.active_shard_bytes,
        mmproj_path: args.mmproj,
        enforce_coding_preset: true,
        metrics: Arc::new(ServerMetrics::default()),
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, limit_gib = args.max_active_core_gib, "evonmaxinfer-server listening");
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}
