//! Dynamic pluggable TTFT Pack Registry (`evonwork-ttft-packs-v1`).
//!
//! Supports idempotent HTTP `GET / PUT / DELETE /v1/ttft/packs/{pack_id}`, content-addressed
//! SHA-256 skip (`< 1 ms`), automatic `L0` `<tools>` + `L1` `system` splitting, Oracle
//! `SGA_KEEP -> SGA_RECYCLE` generation demotion, and optional sandboxed `.rhai` normalizers.

use std::collections::BTreeMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::auth::sha256_hex;
use crate::protocol::{CompletionMessage, ToolDefinition};
use crate::ttft::{canonical_tool_json, CartridgeSpec};
use crate::ttft_script::TtftNormalizerScript;

/// Schema version advertised by `/v1/ttft/packs` and `/v1/ttft/status`.
pub const TTFT_PACK_SCHEMA_VERSION: &str = "evonwork-ttft-packs-v1";

/// Request body for `PUT /v1/ttft/packs/{pack_id}`.
#[derive(Debug, Clone, Deserialize)]
pub struct TtftPackPutRequest {
    /// Reasoning effort baked into the Qwen4 system header (`"off"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Keep final message open (omit trailing `<|im_end|>\n`) for trailing workspace suffixes.
    #[serde(default)]
    pub open_last_message: bool,
    /// Visibility scope (`"public"` or `"tenant"`). User-role callers are always forced to tenant scope.
    #[serde(default)]
    pub scope: Option<String>,
    /// Target Oracle tier (`"keep"` or `"default"`).
    #[serde(default)]
    pub tier: Option<String>,
    /// Execution mode (`"sync"` returns `200`, `"background"` returns `202` with preemptible 128-tok warmup).
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Allows local machine paths (`/Users/`, `/home/`, `C:\Users\`) inside `scope == "public"`.
    #[serde(default)]
    pub allow_local_paths: bool,
    /// OpenAI-style tool definitions rendered into the shared `L0` `<tools>` block.
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    /// Static leading system/prefix messages (`L1`).
    #[serde(default)]
    pub messages: Vec<CompletionMessage>,
    /// Optional pre-rendered prompt text overriding `tools`/`messages`.
    #[serde(default)]
    pub raw_prompt: Option<String>,
    /// Optional sandboxed `.rhai` request normalizer script (requires admin auth over HTTP).
    #[serde(default)]
    pub normalizer_rhai: Option<String>,
}

fn default_mode() -> String {
    "sync".to_string()
}

/// Public summary metadata for a single registered cartridge or dynamic TTFT pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtftPackRecord {
    /// Stable pack or cartridge identifier.
    pub id: String,
    /// Source origin (`"builtin"`, `"config"`, `"pack-dir"`, or `"http"`).
    pub source: String,
    /// Owning adapter ID.
    pub adapter_id: String,
    /// Monotonic pack generation counter.
    pub generation: u64,
    /// Visibility scope (`"public"` or hashed tenant tag).
    pub scope: String,
    /// Oracle storage tier (`"SGA_KEEP"`, `"SGA_DEFAULT"`, `"SGA_RECYCLE"`, `"PGA"`).
    pub tier: String,
    /// Lifecycle state (`"ready"`, `"warming"`, `"preempted"`, `"recycled"`, `"failed"`).
    pub state: String,
    /// SHA-256 hex digest of the rendered prompt prefix.
    pub prompt_sha256: String,
    /// SHA-256 hex digest of the canonical `L0` `<tools>` prefix, if tools are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l0_tools_sha256: Option<String>,
    /// Cached token count reported after warmup (`0` while pending).
    pub cached_tokens: usize,
    /// Last warmup source (`"already_warm"`, `"compiled_to_nvme"`, `"promoted_from_recycle"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_warmup_source: Option<String>,
    /// Last warmup duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_warmup_ms: Option<f64>,
    /// Whether this pack carries an attached `.rhai` request normalizer plugin.
    pub has_normalizer_script: bool,
    /// Optional fixture SHA-256 (populated for verified built-in fixtures like Issue `#46`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixture_sha256: Option<String>,
    /// Optional last error message when `state == "failed"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

/// Checks if a public prompt accidentally leaks personal absolute home paths.
#[must_use]
pub fn contains_private_home_path(text: &str) -> bool {
    text.contains("/Users/") || text.contains("/home/") || text.contains("C:\\Users\\")
}

/// Computes canonical SHA-256 digests for a pack's rendered prompt and optional `L0` tools block.
#[must_use]
pub fn pack_digests(spec: &CartridgeSpec) -> (String, Option<String>) {
    let full = spec.render_prompt();
    let full_sha = sha256_hex(full.as_bytes());
    let l0_sha = if !spec.tools.is_empty() && spec.raw_prompt.as_deref().is_none_or(str::is_empty) {
        let mut l0_only = spec.clone();
        l0_only.messages = Vec::new();
        l0_only.open_last_message = false;
        Some(sha256_hex(l0_only.render_prompt().as_bytes()))
    } else {
        None
    };
    (full_sha, l0_sha)
}

/// Thread-safe registry tracking active dynamic packs and compiled `.rhai` normalizer scripts.
#[derive(Debug, Default)]
pub struct TtftPackRegistry {
    records: Mutex<BTreeMap<String, TtftPackRecord>>,
    scripts: Mutex<Vec<TtftNormalizerScript>>,
}

impl TtftPackRegistry {
    /// Creates an empty pack registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or refreshes a built-in/file-loaded cartridge record.
    pub fn seed_cartridge(
        &self,
        spec: &CartridgeSpec,
        source: &str,
        fixture_sha256: Option<String>,
        tier: &str,
        has_script: bool,
    ) {
        let (prompt_sha256, l0_tools_sha256) = pack_digests(spec);
        let rec = TtftPackRecord {
            id: spec.id.clone(),
            source: source.to_string(),
            adapter_id: spec.adapter_id.clone(),
            generation: 1,
            scope: "public".to_string(),
            tier: tier.to_string(),
            state: "configured".to_string(),
            prompt_sha256,
            l0_tools_sha256,
            cached_tokens: 0,
            last_warmup_source: None,
            last_warmup_ms: None,
            has_normalizer_script: has_script,
            fixture_sha256,
            last_error: None,
        };
        if let Ok(mut g) = self.records.lock() {
            g.insert(spec.id.clone(), rec);
        }
    }

    /// Inserts or replaces a compiled `.rhai` normalizer script by `id`.
    pub fn upsert_script(&self, script: TtftNormalizerScript) {
        if let Ok(mut g) = self.scripts.lock() {
            if let Some(pos) = g.iter().position(|s| s.id == script.id) {
                g[pos] = script;
            } else {
                g.push(script);
            }
        }
    }

    /// Removes a `.rhai` normalizer script by `id`.
    pub fn remove_script(&self, id: &str) {
        if let Ok(mut g) = self.scripts.lock() {
            g.retain(|s| s.id != id);
        }
    }

    /// Executes matching `.rhai` normalizers in registration order (fail-open on runtime error).
    pub fn apply_scripts(
        &self,
        req: &mut crate::protocol::ChatCompletionRequest,
    ) -> Option<String> {
        let scripts = self.scripts.lock().ok()?.clone();
        for s in scripts {
            if let Ok(true) = s.detect(req) {
                let _ = s.normalize(req);
                return Some(s.id);
            }
        }
        None
    }

    /// Returns a snapshot of all registered pack records.
    #[must_use]
    pub fn list(&self) -> Vec<TtftPackRecord> {
        self.records
            .lock()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Looks up one pack record by `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<TtftPackRecord> {
        self.records.lock().ok()?.get(id).cloned()
    }

    /// Returns the existing record if `id` is already active and matches `prompt_sha256` & `scope`.
    #[must_use]
    pub fn find_warm_match(
        &self,
        id: &str,
        prompt_sha256: &str,
        scope: &str,
    ) -> Option<TtftPackRecord> {
        let g = self.records.lock().ok()?;
        let rec = g.get(id)?;
        if rec.state == "ready" && rec.prompt_sha256 == prompt_sha256 && rec.scope == scope {
            Some(rec.clone())
        } else {
            None
        }
    }

    /// Allocates the next generation number and marks `id` as `"warming"`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_put(
        &self,
        id: &str,
        adapter_id: &str,
        scope: &str,
        tier: &str,
        prompt_sha256: String,
        l0_tools_sha256: Option<String>,
        has_script: bool,
    ) -> TtftPackRecord {
        let mut g = self.records.lock().expect("pack registry lock");
        let next_gen = g.get(id).map_or(1, |r| r.generation.saturating_add(1));
        let rec = TtftPackRecord {
            id: id.to_string(),
            source: "http".to_string(),
            adapter_id: adapter_id.to_string(),
            generation: next_gen,
            scope: scope.to_string(),
            tier: tier.to_string(),
            state: "warming".to_string(),
            prompt_sha256,
            l0_tools_sha256,
            cached_tokens: 0,
            last_warmup_source: None,
            last_warmup_ms: None,
            has_normalizer_script: has_script,
            fixture_sha256: None,
            last_error: None,
        };
        g.insert(id.to_string(), rec.clone());
        rec
    }

    /// Records completion (or preemption/failure) of a pack warmup operation.
    pub fn finish_put(
        &self,
        id: &str,
        state: &str,
        cached_tokens: usize,
        warmup_source: &str,
        elapsed_ms: f64,
        last_error: Option<String>,
    ) -> Option<TtftPackRecord> {
        let mut g = self.records.lock().ok()?;
        let rec = g.get_mut(id)?;
        rec.state = state.to_string();
        rec.cached_tokens = cached_tokens;
        rec.last_warmup_source = Some(warmup_source.to_string());
        rec.last_warmup_ms = Some(elapsed_ms);
        rec.last_error = last_error;
        Some(rec.clone())
    }

    /// Marks a pack recycled or removes it completely from the registry.
    pub fn delete(&self, id: &str, purge: bool) -> Option<TtftPackRecord> {
        let mut g = self.records.lock().ok()?;
        if purge {
            g.remove(id)
        } else {
            let rec = g.get_mut(id)?;
            rec.state = "recycled".to_string();
            rec.tier = "SGA_RECYCLE".to_string();
            Some(rec.clone())
        }
    }
}

/// Validates a pack ID (`1..=64` ASCII alphanumeric / `-` / `_` / `.`).
#[must_use]
pub fn is_valid_pack_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
}

/// Helper rendering canonical tool-list string length for diagnostics.
#[must_use]
pub fn canonical_tools_digest(tools: &[ToolDefinition]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let joined = tools
        .iter()
        .map(canonical_tool_json)
        .collect::<Vec<_>>()
        .join("\n");
    Some(sha256_hex(joined.as_bytes()))
}
