//! CLI entrypoint for `evonmaxinfer-server`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use evon_core::{MemoryBudget, Qwen4Config};
use evon_server::{
    build_router, current_engine_digest, current_os_version, detect_chip_profile_label,
    detect_host_ram_bytes, parse_ssd_gb_to_bytes, resolve_execution_plan,
    validate_and_build_policy, AppState, InferenceBackend, KeyStore, MemoryPolicyInput,
    MockBackend, RequestScheduler, SchedulerConfig, ServerMetrics, SidecarBackend, TtftConfig,
    TtftFramework, WeightsManifest,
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
    /// Comma-separated TTFT agent framework presets to enable (`all`, `none`, or IDs).
    #[arg(
        long,
        default_value = "pi-agent,deepseek-harness,evonwork",
        env = "EVON_TTFT_PRESETS"
    )]
    ttft_presets: String,
    /// Optional repeatable declarative JSON manifests declaring custom TTFT cartridges.
    #[arg(long, env = "EVON_TTFT_CONFIG")]
    ttft_config: Vec<PathBuf>,
    /// Optional dynamic TTFT pack directory scanned for `*.json` manifests and `*.rhai` plugins.
    #[arg(long, env = "EVON_TTFT_PACK_DIR")]
    ttft_pack_dir: Option<PathBuf>,
    /// Load built-in starter cartridge data alongside stateless adapters (`false` = BYO packs only).
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        env = "EVON_TTFT_BUILTIN_CARTRIDGES"
    )]
    ttft_builtin_cartridges: bool,
    /// Disable eager startup cartridge pre-compilation (keeps NVMe index/auto-anchors).
    #[arg(long, default_value_t = false, env = "EVON_NO_TTFT_WARMUP")]
    no_ttft_warmup: bool,
    /// Directory storing `EVONSNAP` v2 NVMe checkpoints (defaults to `$HOME/.cache/evonmaxinfer/ttft_v2`).
    #[arg(long, env = "EVON_TTFT_CACHE_DIR")]
    ttft_cache_dir: Option<PathBuf>,
    /// Maximum NVMe SSD pool size in GiB for `EVONSNAP` v2 cartridges/checkpoints.
    #[arg(long, default_value_t = 20.0, env = "EVON_TTFT_SSD_GB")]
    ttft_ssd_gb: f64,
    /// Optional hot in-RAM prefix tier budget in MiB (`0` = disabled in single-slot disk-backed mode).
    #[arg(long, default_value_t = 0, env = "EVON_TTFT_HOT_MIB")]
    ttft_hot_mib: u64,
    /// Optional independent Metal allocation limit in MiB (`0` = automatic device/active-core cap).
    #[arg(long, default_value_t = 0, env = "EVON_METAL_LIMIT_MIB")]
    metal_limit_mib: u64,
    /// Engine-owned execution plan ID (`auto` by default; invalid/cross-chip plans fall back safely).
    #[arg(long, default_value = "auto", env = "EVON_EXECUTION_PLAN")]
    execution_plan: String,
    /// Print effective JSON configuration and exit (code-agent friendly introspection).
    #[arg(long)]
    print_config_json: bool,
    /// Print authoritative embedded `weights-manifest.json` and exit.
    #[arg(long)]
    print_weights_manifest: bool,
    /// Verify local `--model-dir` GGUF shard SHA-256 digests against the approved manifest and exit.
    #[arg(long)]
    verify_weights_sha256: bool,
}

fn default_ttft_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|h| h.join(".cache").join("evonmaxinfer").join("ttft_v2"))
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
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let args = Args::parse();
    if args.print_weights_manifest {
        println!("{}", evon_server::EMBEDDED_WEIGHTS_MANIFEST_JSON.trim_end());
        return Ok(());
    }
    if args.verify_weights_sha256 {
        let dir = args
            .model_dir
            .as_deref()
            .ok_or("--verify-weights-sha256 requires --model-dir <PATH>")?;
        let report = WeightsManifest::embedded().verify_model_dir(dir, true);
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.ok {
            return Err("weights SHA-256 verification failed".into());
        }
        return Ok(());
    }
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
    let enabled_presets: Vec<String> = args
        .ttft_presets
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        .map(str::to_string)
        .collect();
    let cache_dir = args.ttft_cache_dir.clone().or_else(|| {
        args.model_dir
            .as_ref()
            .and_then(|_| default_ttft_cache_dir())
    });
    let max_ssd_bytes = match parse_ssd_gb_to_bytes(args.ttft_ssd_gb) {
        Ok(b) => b,
        Err(rej) => {
            eprintln!("{}", serde_json::to_string_pretty(&rej)?);
            std::process::exit(2);
        }
    };
    let mandatory_pinned_presets = !enabled_presets.is_empty() && !args.no_ttft_warmup;
    let host_ram_bytes = detect_host_ram_bytes();
    let shard1_gib = args
        .model_dir
        .as_deref()
        .and_then(|d| std::fs::metadata(d.join("evon-00001-of-00002.gguf")).ok())
        .map_or(9.435, |m| m.len() as f64 / 1_073_741_824.0);
    // Validate memory/cache/slot policy BEFORE touching cache directories or allocating Metal.
    let policy = match validate_and_build_policy(&MemoryPolicyInput {
        max_ssd_bytes,
        hot_ram_mib: args.ttft_hot_mib,
        metal_limit_mib: args.metal_limit_mib,
        max_slots: sched_cfg.effective_max_concurrent(),
        max_ctx: args.max_ctx,
        max_active_core_gib: args.max_active_core_gib,
        mandatory_pinned_presets,
        host_ram_bytes,
        shard1_gib,
    }) {
        Ok(p) => p,
        Err(rej) => {
            eprintln!("{}", serde_json::to_string_pretty(&rej)?);
            std::process::exit(2);
        }
    };
    let chip_profile = detect_chip_profile_label();
    let execution_plan = resolve_execution_plan(
        &args.execution_plan,
        &chip_profile,
        policy.effective_slots,
        host_ram_bytes,
        "default",
        current_engine_digest(),
        current_os_version(),
    );
    if execution_plan.fallback_applied {
        tracing::warn!(
            requested = %execution_plan.requested_plan_id,
            effective = %execution_plan.effective_plan_id,
            reason = ?execution_plan.rejection_reason,
            "requested execution plan unavailable; fell back to automatic"
        );
    }

    let ttft_cfg = TtftConfig {
        enabled_presets,
        manifest_path: None,
        manifest_paths: args.ttft_config.clone(),
        pack_dir: args.ttft_pack_dir.clone(),
        builtin_cartridges: args.ttft_builtin_cartridges,
        cache_dir,
        max_ssd_bytes,
        hot_ram_budget_bytes: policy.hot_ram_budget_bytes,
        eager_warmup: !args.no_ttft_warmup,
    };
    let ttft = Arc::new(TtftFramework::from_config(ttft_cfg)?);
    let key_store = KeyStore::new(args.admin_key.as_deref(), args.keys_file)?;

    if args.print_config_json {
        // Never print secret admin keys in config introspection output.
        let out = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "lts": true,
            "release_channel": "lts",
            "contract_version": "evonwork-v1",
            "policy_schema_version": policy.policy_schema_version,
            "model": args.model,
            "host": args.host,
            "port": args.port,
            "qwen4": cfg,
            "memory_budget": budget,
            "concurrency": sched_cfg,
            "auth_enabled": key_store.auth_enabled(),
            "sidecar_configured": args.sidecar_url.is_some(),
            "native_model_dir_configured": args.model_dir.is_some(),
            "ttft": {
                "enabled_presets": ttft.config().enabled_presets,
                "eager_warmup": ttft.config().eager_warmup,
                "builtin_cartridges": ttft.config().builtin_cartridges,
                "pack_dir_configured": ttft.config().pack_dir.is_some(),
                "hot_ram_budget_bytes": ttft.config().hot_ram_budget_bytes,
                "max_ssd_bytes": ttft.config().max_ssd_bytes,
                "configured_cartridges": ttft.startup_cartridges().len(),
                "cartridge_ids": ttft.startup_cartridges_all().into_iter().map(|c| c.id).collect::<Vec<_>>(),
            },
            "policy": policy,
            "execution_plan": execution_plan,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut active_shard_bytes = args.active_shard_bytes;
    let backend: Arc<dyn InferenceBackend> = if let Some(dir) = args.model_dir {
        #[cfg(target_os = "macos")]
        {
            if policy.effective_slots == 1 && std::env::var_os("EVON_PREFILL_BATCH_CAP").is_none() {
                std::env::set_var(
                    "EVON_PREFILL_BATCH_CAP",
                    execution_plan.effective_plan.prefill_batch_cap.to_string(),
                );
            }
            let nb = evon_server::NativeMetalBackend::load_with_ttft_and_plan(
                dir,
                args.model.clone(),
                args.max_ctx,
                evon_core::QsaKvMode::HadamardQ4_0,
                sched_cfg.effective_max_concurrent(),
                Arc::clone(&ttft),
                execution_plan.effective_plan.mtp_draft_k,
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
        ttft,
        policy,
        execution_plan,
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
