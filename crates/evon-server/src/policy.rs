//! Versioned memory/cache policy contract (`evonwork-policy-v1`, Issue `#43`),
//! multi-slot hardware admission (`#42`), and keyed execution plans (`#44`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::auth::sha256_hex;

/// Policy schema identifier exposed on `/v1/policy`, `/v1/ttft/status`, `/nano/diagnostics`, and `--print-config-json`.
pub const POLICY_SCHEMA_VERSION: &str = "evonwork-policy-v1";

/// Diagnostics schema identifier exposed on `/nano/diagnostics`.
pub const DIAGNOSTICS_SCHEMA_VERSION: &str = "evonwork-diagnostics-v1";

/// Execution-plan schema identifier exposed on `/v1/execution-plans`.
pub const EXECUTION_PLAN_SCHEMA_VERSION: &str = "evonwork-plans-v1";

/// Minimum SSD byte budget required when mandatory pinned startup presets are enabled (`1.0 GiB` = `1,024 MiB`).
///
/// Covers all 8 pinned `evonwork` cartridges (`~684 MiB`) plus working headroom for session anchors.
pub const MIN_SSD_BYTES_WHEN_PINNED: u64 = 1024 * 1024 * 1024;

/// Default SSD byte budget when `--ttft-ssd-gb` is omitted (`20.0 GiB`).
pub const DEFAULT_SSD_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// Minimum physical host RAM required before admitting multi-slot (`max_slots > 1`) with pinned presets (`24 GiB`).
pub const MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// Minimum explicit `--metal-limit-mib` allowed for Qwen4-35B-A3B (`Shard 1` `9.435 GiB` + minimal runtime state = `10,752 MiB`).
pub const MIN_METAL_LIMIT_MIB: u64 = 10_752;

/// Canonical workload identifiers used when keying execution-plan recommendations.
pub const CANONICAL_WORKLOADS: &[&str] = &[
    "default",
    "agent-tools",
    "long-iteration",
    "cold-32k",
    "bfcl-v4",
];

/// Converts `--ttft-ssd-gb` to exact integer bytes using rounding so `disk_mib / 1024.0`
/// round-trips losslessly to `disk_mib << 20`, rejecting negative, `NaN`, or infinite values.
pub fn parse_ssd_gb_to_bytes(gb: f64) -> Result<u64, PolicyRejection> {
    if !gb.is_finite() || gb < 0.0 {
        return Err(PolicyRejection {
            code: "invalid_ssd_budget",
            message: format!("--ttft-ssd-gb must be a finite non-negative number, got {gb}"),
            safe_fallback: Some(serde_json::json!({ "ttft_ssd_gb": 12.0 })),
        });
    }
    Ok((gb * 1_073_741_824.0).round() as u64)
}

/// Structured pre-allocation rejection returned before opening/modifying any cache directory or Metal buffer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicyRejection {
    /// Stable machine-readable rejection reason code.
    pub code: &'static str,
    /// Human-readable explanation.
    pub message: String,
    /// Optional safe fallback configuration preserving prior working setup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safe_fallback: Option<serde_json::Value>,
}

impl std::fmt::Display for PolicyRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for PolicyRejection {}

/// Input parameters checked before allocating Metal buffers or mutating the NVMe cache directory.
#[derive(Debug, Clone)]
pub struct MemoryPolicyInput {
    /// Effective SSD budget in bytes (`max_ssd_bytes`).
    pub max_ssd_bytes: u64,
    /// Requested hot RAM prefix budget in MiB (`0` = automatic/disabled in disk-backed mode).
    pub hot_ram_mib: u64,
    /// Requested independent Metal allocation limit in MiB (`0` = automatic).
    pub metal_limit_mib: u64,
    /// Requested concurrent conversation slots (`>= 1`).
    pub max_slots: usize,
    /// Requested per-slot context window in tokens.
    pub max_ctx: usize,
    /// Hard active-core ceiling in GiB (`12.0` default).
    pub max_active_core_gib: f64,
    /// Whether mandatory pinned startup presets are enabled (`!enabled_presets.is_empty() && eager_warmup`).
    pub mandatory_pinned_presets: bool,
    /// Host physical unified memory in bytes (detected via `sysctl hw.memsize` on macOS).
    pub host_ram_bytes: u64,
    /// Shard 1 size in GiB (defaults to `9.435` when model directory is not yet inspected).
    pub shard1_gib: f64,
}

/// Effective validated memory & cache policy exposed by `GET /v1/policy`, `/v1/ttft/status`, `/nano/diagnostics`, and `--print-config-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectiveMemoryPolicy {
    /// Schema version (`"evonwork-policy-v1"`).
    pub policy_schema_version: String,
    /// Whether configuration changes require a worker restart.
    pub restart_required: bool,
    /// Whether NVMe `EVONSNAP` v2 prefix cache persists across restarts and idle unloads.
    pub persistent_across_restart: bool,
    /// Whether `--ttft-ssd-gb 0` can coexist with mandatory pinned presets (`false`).
    pub zero_ssd_coexists_with_pinned_presets: bool,
    /// Minimum SSD bytes required when mandatory pinned presets are active (`1 GiB`).
    pub min_ssd_bytes_when_pinned: u64,
    /// Effective SSD cache budget in bytes.
    pub max_ssd_bytes: u64,
    /// Effective SSD cache budget in MiB.
    pub max_ssd_mib: u64,
    /// Whether mandatory pinned presets are active.
    pub mandatory_pinned_presets: bool,
    /// Effective hot RAM prefix budget in bytes (`0` in single-slot disk-backed mode).
    pub hot_ram_budget_bytes: u64,
    /// Whether hot RAM budget is read-only (`true` in single-slot disk-backed mode).
    pub hot_ram_budget_read_only: bool,
    /// Supported hot RAM budget mode description.
    pub hot_ram_mode: String,
    /// Effective independent Metal allocation limit in MiB (`0` = automatic device/active-core cap).
    pub metal_limit_mib: u64,
    /// Whether independent Metal allocation limit is enforced as a hard runtime knob (`false` = read-only ceiling guard).
    pub metal_limit_mode: String,
    /// Hard active-core ceiling in GiB (`active_shard + dirty_footprint`).
    pub active_core_limit_gib: f64,
    /// Initial prefix checkpoint alignment in tokens (`128`, read-only).
    pub first_checkpoint_tokens: usize,
    /// Whether `first_checkpoint_tokens` is read-only (`true`).
    pub first_checkpoint_read_only: bool,
    /// Underlying paged KV block size in tokens (`64`).
    pub page_tokens: usize,
    /// Effective concurrent conversation slots.
    pub effective_slots: usize,
    /// Maximum supported concurrent conversation slots on this host/context/budget.
    pub max_supported_slots: usize,
    /// Whether multi-slot prefix warmup + scoped isolation is supported on this host.
    pub multislot_prefix_warmup_supported: bool,
    /// Slot isolation model identifier.
    pub slot_isolation_mode: String,
    /// Field metadata describing units, bounds, automatic defaults, and mutability.
    pub controls: BTreeMap<String, PolicyControlMeta>,
}

/// Metadata describing one policy control field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyControlMeta {
    /// Measurement unit (`"bytes"`, `"mib"`, `"gib"`, `"tokens"`, `"slots"`).
    pub unit: String,
    /// Whether field is read-only in this engine mode.
    pub read_only: bool,
    /// Supported minimum value.
    pub min: u64,
    /// Supported maximum value.
    pub max: u64,
    /// Effective value (numeric representation).
    pub effective: u64,
    /// Automatic choice rule when left unset / `0`.
    pub automatic_rule: String,
    /// Restart requirement flag.
    pub restart_required: bool,
}

/// Detects host physical RAM in bytes (`sysctl hw.memsize` on macOS, `0` if unavailable).
#[must_use]
pub fn detect_host_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut size: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        // SAFETY: `name` is NUL-terminated static bytes; `size` and `len` match `u64`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr().cast(),
                (&mut size as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            return size;
        }
    }
    0
}

/// Computes the maximum number of conversation slots admissible for `max_ctx` under `max_active_core_gib`
/// and `host_ram_bytes` (`1` on `< 24 GiB` hosts when mandatory pinned presets are active).
#[must_use]
pub fn max_supported_slots_for_host(
    host_ram_bytes: u64,
    max_active_core_gib: f64,
    shard1_gib: f64,
    max_ctx: usize,
    mandatory_pinned_presets: bool,
) -> usize {
    if host_ram_bytes > 0
        && host_ram_bytes < MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES
        && mandatory_pinned_presets
    {
        return 1;
    }
    let kv_budget_gib = if host_ram_bytes >= MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES {
        max_active_core_gib.min(11.6)
    } else {
        max_active_core_gib.min(10.30)
    };
    let mut best = 1usize;
    for s in [2usize, 4usize] {
        let pool = evon_kv::PagedKvPool::for_memory_budget(kv_budget_gib, shard1_gib, 0.345, s);
        if pool.capacity_tokens() >= s.saturating_mul(max_ctx) {
            best = s;
        }
    }
    best
}

/// Validates memory, cache, and multi-slot admission **before** opening cache files or allocating Metal buffers.
pub fn validate_and_build_policy(
    input: &MemoryPolicyInput,
) -> Result<EffectiveMemoryPolicy, PolicyRejection> {
    if input.mandatory_pinned_presets && input.max_ssd_bytes == 0 {
        return Err(PolicyRejection {
            code: "zero_ssd_incompatible_with_pinned_presets",
            message: "max_ssd_bytes == 0 is unsupported while mandatory pinned startup presets are enabled".into(),
            safe_fallback: Some(serde_json::json!({
                "ttft_ssd_gb": 12.0,
                "min_ssd_bytes_when_pinned": MIN_SSD_BYTES_WHEN_PINNED,
            })),
        });
    }
    if input.mandatory_pinned_presets && input.max_ssd_bytes < MIN_SSD_BYTES_WHEN_PINNED {
        return Err(PolicyRejection {
            code: "ssd_budget_below_pinned_minimum",
            message: format!(
                "SSD budget {} bytes is below minimum {} bytes required for pinned presets",
                input.max_ssd_bytes, MIN_SSD_BYTES_WHEN_PINNED
            ),
            safe_fallback: Some(serde_json::json!({
                "min_ssd_bytes_when_pinned": MIN_SSD_BYTES_WHEN_PINNED,
            })),
        });
    }
    if input.max_slots == 1 && input.hot_ram_mib > 0 {
        let host_supports_hot = input.host_ram_bytes >= MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES;
        let max_hot_mib = 1024u64;
        let projected_gib = input.shard1_gib + (input.hot_ram_mib as f64 / 1024.0);
        if !host_supports_hot
            || input.hot_ram_mib > max_hot_mib
            || projected_gib > input.max_active_core_gib - 1.0
        {
            return Err(PolicyRejection {
                code: "hot_ram_tier_read_only_zero_in_disk_mode",
                message: format!(
                    "--ttft-hot-mib {} is unsupported in single-slot disk-backed mode (requires >= 24 GiB RAM and <= {} MiB within active-core budget)",
                    input.hot_ram_mib, max_hot_mib
                ),
                safe_fallback: Some(serde_json::json!({ "ttft_hot_mib": 0 })),
            });
        }
    }
    if input.metal_limit_mib > 0 && input.metal_limit_mib < MIN_METAL_LIMIT_MIB {
        return Err(PolicyRejection {
            code: "metal_limit_below_minimum_footprint",
            message: format!(
                "--metal-limit-mib {} is below minimum {} MiB required for Shard 1 and minimal state",
                input.metal_limit_mib, MIN_METAL_LIMIT_MIB
            ),
            safe_fallback: Some(serde_json::json!({ "metal_limit_mib": 0 })),
        });
    }
    if input.max_slots > 1 {
        if input.host_ram_bytes > 0
            && input.host_ram_bytes < MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES
            && input.mandatory_pinned_presets
        {
            return Err(PolicyRejection {
                code: "insufficient_host_ram_for_multislot_evonwork",
                message: format!(
                    "multi-slot ({} slots) with mandatory pinned presets requires >= 24 GiB RAM (detected {:.2} GiB)",
                    input.max_slots,
                    input.host_ram_bytes as f64 / 1_073_741_824.0
                ),
                safe_fallback: Some(serde_json::json!({ "max_concurrent": 1 })),
            });
        }
        let kv_budget_gib = if input.host_ram_bytes >= MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES {
            input.max_active_core_gib.min(11.6)
        } else {
            input.max_active_core_gib.min(10.30)
        };
        let pool = evon_kv::PagedKvPool::for_memory_budget(
            kv_budget_gib,
            input.shard1_gib,
            0.345,
            input.max_slots,
        );
        let needed_tokens = input.max_slots.saturating_mul(input.max_ctx);
        if pool.capacity_tokens() < needed_tokens {
            return Err(PolicyRejection {
                code: "kv_pool_below_per_slot_context",
                message: format!(
                    "paged KV pool capacity {} tokens cannot satisfy {} slots x {} ctx ({} tokens) under {:.2} GiB budget",
                    pool.capacity_tokens(),
                    input.max_slots,
                    input.max_ctx,
                    needed_tokens,
                    input.max_active_core_gib
                ),
                safe_fallback: Some(serde_json::json!({ "max_concurrent": 1 })),
            });
        }
    }

    let max_supported_slots = max_supported_slots_for_host(
        input.host_ram_bytes,
        input.max_active_core_gib,
        input.shard1_gib,
        input.max_ctx,
        input.mandatory_pinned_presets,
    );
    let mut controls = BTreeMap::new();
    controls.insert(
        "ttft_ssd_gb".into(),
        PolicyControlMeta {
            unit: "bytes".into(),
            read_only: false,
            min: if input.mandatory_pinned_presets {
                MIN_SSD_BYTES_WHEN_PINNED
            } else {
                0
            },
            max: 64 * 1024 * 1024 * 1024,
            effective: input.max_ssd_bytes,
            automatic_rule: "20 GiB default (EvonWork client passes 12 GiB)".into(),
            restart_required: true,
        },
    );
    let hot_read_only = input.max_slots == 1
        && (input.host_ram_bytes < MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES
            || input.hot_ram_mib == 0);
    controls.insert(
        "ttft_hot_mib".into(),
        PolicyControlMeta {
            unit: "mib".into(),
            read_only: hot_read_only,
            min: 0,
            max: if input.host_ram_bytes < MIN_HOST_RAM_FOR_MULTISLOT_PRESETS_BYTES {
                0
            } else if input.max_slots == 1 {
                1024
            } else {
                2048
            },
            effective: input.hot_ram_mib,
            automatic_rule:
                "0 MiB on <24 GiB hosts (disk-backed); opt-in 1..=1024 MiB L2 Hot-RAM SGA on >=24 GiB"
                    .into(),
            restart_required: true,
        },
    );
    controls.insert(
        "metal_limit_mib".into(),
        PolicyControlMeta {
            unit: "mib".into(),
            read_only: true,
            min: 0,
            max: 1_048_576,
            effective: input.metal_limit_mib,
            automatic_rule:
                "0 = follow device recommendedMaxWorkingSetSize and <=12.0 GiB active-core cap"
                    .into(),
            restart_required: true,
        },
    );
    controls.insert(
        "first_checkpoint_tokens".into(),
        PolicyControlMeta {
            unit: "tokens".into(),
            read_only: true,
            min: 128,
            max: 128,
            effective: 128,
            automatic_rule: "Fixed BATCH_MAX=128 alignment for db==0 phase parity (PAGE_TOKENS=64)"
                .into(),
            restart_required: true,
        },
    );
    controls.insert(
        "max_slots".into(),
        PolicyControlMeta {
            unit: "slots".into(),
            read_only: false,
            min: 1,
            max: max_supported_slots as u64,
            effective: input.max_slots as u64,
            automatic_rule: "1 slot default on all hosts; 2 or 4 slots eligible on >=24 GiB RAM"
                .into(),
            restart_required: true,
        },
    );

    Ok(EffectiveMemoryPolicy {
        policy_schema_version: POLICY_SCHEMA_VERSION.into(),
        restart_required: true,
        persistent_across_restart: true,
        zero_ssd_coexists_with_pinned_presets: false,
        min_ssd_bytes_when_pinned: MIN_SSD_BYTES_WHEN_PINNED,
        max_ssd_bytes: input.max_ssd_bytes,
        max_ssd_mib: input.max_ssd_bytes / (1024 * 1024),
        mandatory_pinned_presets: input.mandatory_pinned_presets,
        hot_ram_budget_bytes: if hot_read_only {
            0
        } else {
            input.hot_ram_mib * 1024 * 1024
        },
        hot_ram_budget_read_only: hot_read_only,
        hot_ram_mode: if input.max_slots > 1 {
            "shared_paged_kv_pool_with_evonsnap_v2".into()
        } else if input.hot_ram_mib > 0 && !hot_read_only {
            "sga_hot_ram_pool_with_evonsnap_v2".into()
        } else {
            "disabled_disk_backed_evonsnap_v2".into()
        },
        metal_limit_mib: input.metal_limit_mib,
        metal_limit_mode: if input.metal_limit_mib == 0 {
            "automatic_active_core_guarded".into()
        } else {
            "validated_ceiling_advisory".into()
        },
        active_core_limit_gib: input.max_active_core_gib,
        first_checkpoint_tokens: 128,
        first_checkpoint_read_only: true,
        page_tokens: evon_kv::PAGE_TOKENS,
        effective_slots: input.max_slots,
        max_supported_slots,
        multislot_prefix_warmup_supported: max_supported_slots > 1,
        slot_isolation_mode: if input.max_slots > 1 {
            "scope_salted_paged_kv_and_evonsnap_v2".into()
        } else {
            "single_slot_scoped_evonsnap_v2".into()
        },
        controls,
    })
}

/// One engine-owned execution plan eligible for the detected hardware & weights (`Issue #44`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlanSpec {
    /// Stable plan ID (e.g., `"m1pro-14c-auto-b2048-mtp5"`).
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Target chip profile (`"m1pro-14c"` or `"m2max-38c"`).
    pub chip_profile: String,
    /// Whether this is the automatic default plan.
    pub is_automatic: bool,
    /// Whether this is the default user-facing selection.
    pub is_default: bool,
    /// Default decode mode (`"target_plus_mtp"` or `"target_only"`).
    pub decode_mode: String,
    /// Maximum draft tokens proposed by `blk.40` MTP (`0` or `5`).
    pub mtp_draft_k: usize,
    /// Single-slot prefill batch cap (`128`, `1024`, or `2048`).
    pub prefill_batch_cap: usize,
    /// Keyed rationale for local tuning UI.
    pub description: String,
}

/// Exact invalidation key binding a recommendation to engine, weights, hardware, and workload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendationKeyComponents {
    /// SHA-256 hex digest of the running `evonmaxinfer-server` binary (or `"unavailable"`).
    pub engine_digest: String,
    /// Engine crate version (`CARGO_PKG_VERSION`).
    pub engine_version: String,
    /// Weights manifest package ID.
    pub weights_package_id: String,
    /// Weights manifest revision.
    pub weights_revision: String,
    /// Weights manifest SHA-256.
    pub weights_manifest_sha256: String,
    /// Detected chip profile label.
    pub hardware_chip: String,
    /// Physical unified memory in bytes.
    pub hardware_ram_bytes: u64,
    /// Host OS version label.
    pub os_version: String,
    /// Workload identifier.
    pub workload: String,
}

/// Resolved execution-plan selection + fallback diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlanSelection {
    /// Schema version (`"evonwork-plans-v1"`).
    pub schema_version: String,
    /// Plan ID requested via `--execution-plan` (`"auto"` by default).
    pub requested_plan_id: String,
    /// Applied effective plan ID.
    pub effective_plan_id: String,
    /// Whether an invalid/incompatible request fell back to automatic.
    pub fallback_applied: bool,
    /// Optional rejection explanation when `fallback_applied == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
    /// Active effective plan spec.
    pub effective_plan: ExecutionPlanSpec,
    /// Eligible alternatives for this chip/memory/weights/model.
    pub alternatives: Vec<ExecutionPlanSpec>,
    /// Active workload query key.
    pub workload: String,
    /// Deterministic SHA-256 invalidation key for `workload`.
    pub recommendation_key: String,
    /// Precomputed invalidation keys for canonical workloads.
    pub workload_keys: BTreeMap<String, String>,
    /// Exact structured components hashed into `recommendation_key`.
    pub key_components: RecommendationKeyComponents,
}

/// Computes the SHA-256 binary digest of the running executable (once per call; fast `< 1 ms`).
#[must_use]
pub fn current_engine_digest() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256_hex(&b))
        .unwrap_or_else(|| "unavailable".into())
}

/// Returns the detected OS version string without personal paths.
#[must_use]
pub fn current_os_version() -> String {
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 64];
        let mut len = buf.len();
        let name = b"kern.osproductversion\0";
        // SAFETY: `name` is NUL-terminated static bytes; `buf` holds `len` bytes.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr().cast(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len > 0 {
            let trimmed = &buf[..len.saturating_sub(1)];
            if let Ok(s) = std::str::from_utf8(trimmed) {
                return format!("macOS {s}");
            }
        }
    }
    std::env::consts::OS.to_string()
}

/// Detects the canonical Phase-1 chip profile label (`"m1pro-14c"` or `"m2max-38c"`).
#[must_use]
pub fn detect_chip_profile_label() -> String {
    if let Ok(ov) = std::env::var("EVON_CHIP_PROFILE") {
        match ov.trim().to_ascii_lowercase().as_str() {
            "m1pro" | "m1-pro" | "m1pro14c" => return "m1pro-14c".into(),
            "m2max" | "m2-max" | "m2max38c" => return "m2max-38c".into(),
            _ => {}
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 128];
        let mut len = buf.len();
        let name = b"machdep.cpu.brand_string\0";
        // SAFETY: `name` is NUL-terminated static bytes; `buf` holds `len` bytes.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr().cast(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len > 0 {
            let trimmed = &buf[..len.saturating_sub(1)];
            if let Ok(s) = std::str::from_utf8(trimmed) {
                if s.contains("M1 Pro") {
                    return "m1pro-14c".into();
                }
            }
        }
    }
    "m2max-38c".into()
}

/// Returns the ordered list of reviewed execution plans eligible for `chip_profile` and `max_slots`.
#[must_use]
pub fn plans_for_chip(chip_profile: &str, max_slots: usize) -> Vec<ExecutionPlanSpec> {
    let single_cap_max = if max_slots == 1 { 2048 } else { 128 };
    let single_cap_alt = if max_slots == 1 { 1024 } else { 128 };
    let mut plans = vec![
        ExecutionPlanSpec {
            id: format!("{chip_profile}-auto-b{single_cap_max}-mtp5"),
            label: format!("Automatic ({chip_profile}, B={single_cap_max}, MTP k=5)"),
            chip_profile: chip_profile.to_string(),
            is_automatic: true,
            is_default: true,
            decode_mode: "target_plus_mtp".into(),
            mtp_draft_k: 5,
            prefill_batch_cap: single_cap_max,
            description:
                "Default chip-specialized plan with adaptive blk.40 MTP speculative decoding."
                    .into(),
        },
        ExecutionPlanSpec {
            id: format!("{chip_profile}-target-only-b{single_cap_max}"),
            label: format!("Target-only ({chip_profile}, B={single_cap_max}, MTP k=0)"),
            chip_profile: chip_profile.to_string(),
            is_automatic: false,
            is_default: false,
            decode_mode: "target_only".into(),
            mtp_draft_k: 0,
            prefill_batch_cap: single_cap_max,
            description:
                "Disposable calibration baseline disabling MTP drafting (target-only decode)."
                    .into(),
        },
    ];
    if max_slots == 1 {
        plans.push(ExecutionPlanSpec {
            id: format!("{chip_profile}-auto-b{single_cap_alt}-mtp5"),
            label: format!("Low-scratch ({chip_profile}, B={single_cap_alt}, MTP k=5)"),
            chip_profile: chip_profile.to_string(),
            is_automatic: false,
            is_default: false,
            decode_mode: "target_plus_mtp".into(),
            mtp_draft_k: 5,
            prefill_batch_cap: single_cap_alt,
            description: "Reduces single-slot prefill scratch by ~202 MiB for tighter headroom."
                .into(),
        });
    }
    plans
}

/// Computes the deterministic SHA-256 invalidation key over all compatibility fields.
#[must_use]
pub fn compute_recommendation_key(c: &RecommendationKeyComponents) -> String {
    let canonical = format!(
        "v1|engine={}|ver={}|pkg={}|rev={}|manifest={}|chip={}|ram={}|os={}|workload={}",
        c.engine_digest,
        c.engine_version,
        c.weights_package_id,
        c.weights_revision,
        c.weights_manifest_sha256,
        c.hardware_chip,
        c.hardware_ram_bytes,
        c.os_version,
        c.workload
    );
    sha256_hex(canonical.as_bytes())
}

/// Resolves `--execution-plan` against the detected hardware & weights manifest, falling back
/// safely to automatic on unknown or cross-chip plan IDs.
#[must_use]
pub fn resolve_execution_plan(
    requested_plan_id: &str,
    chip_profile: &str,
    max_slots: usize,
    host_ram_bytes: u64,
    workload: &str,
    engine_digest: String,
    os_version: String,
) -> ExecutionPlanSelection {
    let wm = crate::weights_manifest::WeightsManifest::embedded();
    let manifest_sha = crate::weights_manifest::WeightsManifest::embedded_sha256();
    let plans = plans_for_chip(chip_profile, max_slots);
    let default_plan = plans[0].clone();
    let req = requested_plan_id.trim();
    let (effective_plan, fallback_applied, rejection_reason) = if req.is_empty()
        || req.eq_ignore_ascii_case("auto")
    {
        (default_plan.clone(), false, None)
    } else if let Some(found) = plans.iter().find(|p| p.id == req) {
        (found.clone(), false, None)
    } else {
        (
                default_plan.clone(),
                true,
                Some(format!(
                    "execution plan '{req}' is unsupported for chip '{chip_profile}' and max_slots={max_slots}; fell back to '{}'",
                    default_plan.id
                )),
            )
    };
    let effective_workload = if workload.trim().is_empty() {
        "default"
    } else {
        workload.trim()
    };
    let key_components = RecommendationKeyComponents {
        engine_digest,
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        weights_package_id: wm.package_id.clone(),
        weights_revision: wm.revision.clone(),
        weights_manifest_sha256: manifest_sha,
        hardware_chip: chip_profile.to_string(),
        hardware_ram_bytes: host_ram_bytes,
        os_version,
        workload: effective_workload.to_string(),
    };
    let recommendation_key = compute_recommendation_key(&key_components);
    let mut workload_keys = BTreeMap::new();
    for &wl in CANONICAL_WORKLOADS {
        let mut kc = key_components.clone();
        kc.workload = wl.to_string();
        workload_keys.insert(wl.to_string(), compute_recommendation_key(&kc));
    }
    ExecutionPlanSelection {
        schema_version: EXECUTION_PLAN_SCHEMA_VERSION.into(),
        requested_plan_id: if req.is_empty() {
            "auto".into()
        } else {
            req.into()
        },
        effective_plan_id: effective_plan.id.clone(),
        fallback_applied,
        rejection_reason,
        effective_plan,
        alternatives: plans,
        workload: effective_workload.to_string(),
        recommendation_key,
        workload_keys,
        key_components,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssd_gb_round_trips_exact_mib() {
        for mib in [1024u64, 12_288, 20_480] {
            let bytes = parse_ssd_gb_to_bytes(mib as f64 / 1024.0).unwrap();
            assert_eq!(bytes, mib << 20);
        }
        assert!(parse_ssd_gb_to_bytes(-1.0).is_err());
        assert!(parse_ssd_gb_to_bytes(f64::NAN).is_err());
        assert!(parse_ssd_gb_to_bytes(f64::INFINITY).is_err());
    }

    #[test]
    fn policy_rejects_zero_and_small_ssd_with_pinned_presets() {
        let base = MemoryPolicyInput {
            max_ssd_bytes: 0,
            hot_ram_mib: 0,
            metal_limit_mib: 0,
            max_slots: 1,
            max_ctx: 32_768,
            max_active_core_gib: 12.0,
            mandatory_pinned_presets: true,
            host_ram_bytes: 16 * 1024 * 1024 * 1024,
            shard1_gib: 9.435,
        };
        let err0 = validate_and_build_policy(&base).unwrap_err();
        assert_eq!(err0.code, "zero_ssd_incompatible_with_pinned_presets");

        let err_small = validate_and_build_policy(&MemoryPolicyInput {
            max_ssd_bytes: 200 * 1024 * 1024,
            ..base.clone()
        })
        .unwrap_err();
        assert_eq!(err_small.code, "ssd_budget_below_pinned_minimum");

        let ok = validate_and_build_policy(&MemoryPolicyInput {
            max_ssd_bytes: 12 * 1024 * 1024 * 1024,
            ..base
        })
        .unwrap();
        assert_eq!(ok.max_ssd_bytes, 12 << 30);
        assert_eq!(ok.max_supported_slots, 1);
    }

    #[test]
    fn policy_rejects_multislot_on_16gib_and_admits_on_96gib() {
        let m1_2slot = MemoryPolicyInput {
            max_ssd_bytes: 12 << 30,
            hot_ram_mib: 0,
            metal_limit_mib: 0,
            max_slots: 2,
            max_ctx: 32_768,
            max_active_core_gib: 12.0,
            mandatory_pinned_presets: true,
            host_ram_bytes: 16 << 30,
            shard1_gib: 9.435,
        };
        assert_eq!(
            validate_and_build_policy(&m1_2slot).unwrap_err().code,
            "insufficient_host_ram_for_multislot_evonwork"
        );

        let m2_4slot = MemoryPolicyInput {
            max_slots: 4,
            host_ram_bytes: 96 << 30,
            ..m1_2slot
        };
        let ok = validate_and_build_policy(&m2_4slot).unwrap();
        assert_eq!(ok.effective_slots, 4);
        assert!(ok.multislot_prefix_warmup_supported);
    }

    #[test]
    fn execution_plan_fallback_and_key_invalidation() {
        let a = resolve_execution_plan(
            "m2max-38c-auto-b2048-mtp5",
            "m1pro-14c",
            1,
            16 << 30,
            "agent-tools",
            "digest-a".into(),
            "macOS 15.0".into(),
        );
        assert!(a.fallback_applied);
        assert_eq!(a.effective_plan_id, "m1pro-14c-auto-b2048-mtp5");

        let b = resolve_execution_plan(
            "auto",
            "m1pro-14c",
            1,
            16 << 30,
            "agent-tools",
            "digest-b".into(),
            "macOS 15.0".into(),
        );
        assert!(!b.fallback_applied);
        assert_ne!(a.recommendation_key, b.recommendation_key);
        assert_ne!(b.workload_keys["agent-tools"], b.workload_keys["cold-32k"]);
    }
}
