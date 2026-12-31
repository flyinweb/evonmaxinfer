//! Open, extensible TTFT acceleration framework (`EvonTtftFramework`).
//!
//! Phase 1 ships first-class adapters for:
//! - **`pi-agent`** (`@earendil-works/pi-coding-agent`)
//! - **`deepseek-harness`** (`@deepseek-ai/dsh-*`)
//! - **`evonwork`** (`EvonWork` `Work` / `EvonBot` + `BotGateway`)
//!
//! New agent frameworks can plug in via:
//! 1. Implementing [`AgentFrameworkAdapter`] in Rust and registering via [`TtftFramework::register`].
//! 2. Supplying a declarative JSON manifest via `--ttft-config <PATH>` (`EVON_TTFT_CONFIG`).
//! 3. Warming dynamic workspace/MCP prefixes live via `POST /v1/ttft/warmup`.
//! 4. Automatic System+Tools anchor promotion on the first unseen request (`EVONSNAP` v2 on NVMe).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use evon_gguf::{render_qwen4_chat_prompt, ChatTemplateMessage, ChatTemplateTool};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::protocol::{
    ChatCompletionRequest, CompletionMessage, MessageContent, ToolDefinition, TtftStatusResponse,
    TtftWarmupRequest,
};
use crate::ttft_packs::{TtftPackRegistry, TTFT_PACK_SCHEMA_VERSION};
use crate::ttft_script::TtftNormalizerScript;

/// Canonical cartridge ID for EvonWork's reviewed 40-tool Desktop Standard fixture (`Issue #46`).
pub const EVONWORK_STANDARD_40_ID: &str = "evonwork-desktop-standard-40-low";

/// Exact SHA-256 hex digest of EvonWork `src/evoninfer/data/work-standard.json@3c0dae9` (`Issue #46`).
pub const EVONWORK_STANDARD_40_FIXTURE_SHA256: &str =
    "c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315";

/// Canonical specification for one startup or dynamically warmed prefix cartridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CartridgeSpec {
    /// Stable cartridge identifier.
    pub id: String,
    /// Owning adapter ID (or `"custom"` for declarative manifests / live HTTP warmup).
    #[serde(default = "default_custom_adapter")]
    pub adapter_id: String,
    /// Reasoning effort baked into the Qwen4 system header (`"off"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default = "default_effort")]
    pub reasoning_effort: String,
    /// When `true`, omits the trailing `<|im_end|>\n` on the final message so live requests
    /// that append dynamic suffixes (`<docs>`, `<cwd>`, workspace rules) match strictly from token 0.
    #[serde(default)]
    pub open_last_message: bool,
    /// OpenAI-style tool definitions rendered into `<tools>...</tools>`.
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    /// Optional leading system/prefix messages.
    #[serde(default)]
    pub messages: Vec<CompletionMessage>,
    /// Optional pre-rendered prompt text (overrides `tools`/`messages` when set).
    #[serde(default)]
    pub raw_prompt: Option<String>,
}

fn default_custom_adapter() -> String {
    "custom".to_string()
}

fn default_effort() -> String {
    "low".to_string()
}

impl CartridgeSpec {
    /// Renders this cartridge into the exact Qwen4 chat prompt prefix (with
    /// `add_generation_prompt = false`) so token index `0` aligns identically with live calls.
    #[must_use]
    pub fn render_prompt(&self) -> String {
        if let Some(ref raw) = self.raw_prompt {
            if !raw.is_empty() {
                return raw.clone();
            }
        }
        let messages: Vec<ChatTemplateMessage> = self
            .messages
            .iter()
            .map(|m| ChatTemplateMessage {
                role: m.role.clone(),
                content: m
                    .content
                    .as_ref()
                    .map(MessageContent::as_text_joined)
                    .unwrap_or_default(),
                reasoning_content: m.reasoning_content.clone(),
                tool_calls: Vec::new(),
                tool_call_id: m.tool_call_id.clone(),
            })
            .collect();
        let tools: Vec<ChatTemplateTool> = self
            .tools
            .iter()
            .map(|t| ChatTemplateTool {
                json: canonical_tool_json(t),
            })
            .collect();
        let effort = normalize_reasoning_effort(Some(&self.reasoning_effort));
        let rendered = render_qwen4_chat_prompt(&messages, &tools, effort, true, false);
        if self.open_last_message && !self.messages.is_empty() {
            rendered
                .strip_suffix("<|im_end|>\n")
                .unwrap_or(&rendered)
                .to_string()
        } else {
            rendered
        }
    }

    /// Converts a live HTTP warmup request into a [`CartridgeSpec`].
    #[must_use]
    pub fn from_warmup_request(req: TtftWarmupRequest) -> Self {
        Self {
            id: req.id,
            adapter_id: "http".to_string(),
            reasoning_effort: req.reasoning_effort.unwrap_or_else(default_effort),
            open_last_message: req.open_last_message,
            tools: req.tools,
            messages: req.messages,
            raw_prompt: req.raw_prompt,
        }
    }
}

/// Embedded sanitized Phase-1 verbatim cartridge catalog (`pi-agent`, `deepseek-harness`, `evonwork`).
const PHASE1_CARTRIDGES_JSON: &str = include_str!("../data/phase1_cartridges.json");

fn load_phase1_cartridges_for(adapter_id: &str) -> Vec<CartridgeSpec> {
    let parsed: TtftManifestFile = serde_json::from_str(PHASE1_CARTRIDGES_JSON)
        .expect("embedded phase1_cartridges.json valid");
    parsed
        .cartridges
        .into_iter()
        .filter(|c| c.adapter_id == adapter_id)
        .collect()
}

/// Declarative JSON manifest loaded via `--ttft-config <PATH>`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TtftManifestFile {
    /// Custom prefix cartridges to eagerly pre-compile at server startup.
    #[serde(default)]
    pub cartridges: Vec<CartridgeSpec>,
}

/// Runtime configuration for [`TtftFramework`].
#[derive(Debug, Clone)]
pub struct TtftConfig {
    /// Enabled built-in adapter IDs (default: `["pi-agent", "deepseek-harness", "evonwork"]`).
    pub enabled_presets: Vec<String>,
    /// Optional legacy single declarative JSON manifest file.
    pub manifest_path: Option<PathBuf>,
    /// Repeatable declarative JSON manifest files (`--ttft-config`).
    pub manifest_paths: Vec<PathBuf>,
    /// Optional dynamic pack directory scanned for `*.json` manifests and `*.rhai` plugins.
    pub pack_dir: Option<PathBuf>,
    /// When `false`, built-in adapters keep stateless detect/normalize hooks without loading built-in cartridge data.
    pub builtin_cartridges: bool,
    /// NVMe SSD directory backing `EVONSNAP` v2 checkpoints (`None` disables persistence).
    pub cache_dir: Option<PathBuf>,
    /// Maximum SSD bytes allocated to `.evonsnap` files (default `20 GiB`).
    pub max_ssd_bytes: u64,
    /// Optional L2 Hot-RAM SGA payload budget in bytes (`0` on `< 24 GiB` hosts).
    pub hot_ram_budget_bytes: u64,
    /// When `false`, skips eager startup cartridge pre-warming (keeps index/auto-anchors if dir set).
    pub eager_warmup: bool,
}

impl Default for TtftConfig {
    fn default() -> Self {
        Self {
            enabled_presets: vec![
                "pi-agent".to_string(),
                "deepseek-harness".to_string(),
                "evonwork".to_string(),
            ],
            manifest_path: None,
            manifest_paths: Vec::new(),
            pack_dir: None,
            builtin_cartridges: true,
            cache_dir: None,
            max_ssd_bytes: evon_kv::DEFAULT_NVME_CACHE_BYTES,
            hot_ram_budget_bytes: 0,
            eager_warmup: true,
        }
    }
}

impl TtftConfig {
    /// Lightweight configuration disabling eager warmup and disk cache (for unit tests/smoke).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled_presets: Vec::new(),
            manifest_path: None,
            manifest_paths: Vec::new(),
            pack_dir: None,
            builtin_cartridges: true,
            cache_dir: None,
            max_ssd_bytes: 0,
            hot_ram_budget_bytes: 0,
            eager_warmup: false,
        }
    }
}

/// Open trait implemented by each agent harness adapter inside [`TtftFramework`].
pub trait AgentFrameworkAdapter: Send + Sync {
    /// Stable lowercase identifier (e.g., `"pi-agent"`).
    fn id(&self) -> &'static str;
    /// Short human-readable description.
    fn description(&self) -> &'static str;
    /// Returns `true` when an incoming OpenAI request originates from this harness.
    fn detect(&self, req: &ChatCompletionRequest) -> bool;
    /// Applies non-destructive request normalization (never drops tools or user text).
    fn normalize(&self, _req: &mut ChatCompletionRequest) {}
    /// Returns canonical starter cartridges eagerly warmed on server startup.
    fn starter_cartridges(&self) -> Vec<CartridgeSpec>;
}

/// Normalizes OpenAI / DeepSeek / Pi `reasoning_effort` values into Qwen4 chat template names.
#[must_use]
pub fn normalize_reasoning_effort(raw: Option<&str>) -> &'static str {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("off" | "none" | "disabled" | "false") => "off",
        Some("low") => "low",
        Some("medium" | "med") => "medium",
        Some("xhigh") => "xhigh",
        Some("high" | "max") => "high",
        _ => "low",
    }
}

/// Recursively sorts all JSON object keys so semantically identical tool schemas produce
/// byte-identical prompt tokens regardless of client JS/Python dict ordering.
#[must_use]
pub fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json_value(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json_value).collect()),
        other => other.clone(),
    }
}

/// Serializes an OpenAI [`ToolDefinition`] deterministically with sorted JSON keys.
///
/// Intentionally excludes `cache_control` metadata so declaring or moving breakpoints never
/// alters rendered `<tools>` prompt tokens (`diff_bits == 0`).
#[must_use]
pub fn canonical_tool_json(tool: &ToolDefinition) -> String {
    let v = json!({
        "type": tool.r#type,
        "function": tool.function,
    });
    serde_json::to_string(&canonicalize_json_value(&v)).unwrap_or_else(|_| "{}".to_string())
}

fn first_system_text(req: &ChatCompletionRequest) -> String {
    req.messages
        .iter()
        .find(|m| m.role == "system" || m.role == "developer")
        .and_then(|m| m.content.as_ref())
        .map(MessageContent::as_text_joined)
        .unwrap_or_default()
}

fn tool_names(req: &ChatCompletionRequest) -> Vec<&str> {
    req.tools
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|t| t.function.name.as_str())
        .collect()
}

#[cfg(test)]
fn mk_tool(name: &str, desc: &str, parameters: Value) -> ToolDefinition {
    ToolDefinition {
        r#type: "function".to_string(),
        function: crate::protocol::FunctionDefinition {
            name: name.to_string(),
            description: Some(desc.to_string()),
            parameters: Some(canonicalize_json_value(&parameters)),
            strict: None,
        },
        cache_control: None,
    }
}

#[cfg(test)]
fn pi_agent_core_tools() -> Vec<ToolDefinition> {
    vec![
        mk_tool(
            "read",
            "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). For text files, output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
                    "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
                    "limit": {"type": "number", "description": "Maximum number of lines to read"}
                },
                "required": ["path"]
            }),
        ),
        mk_tool(
            "bash",
            "Execute a bash command in the current working directory. Returns stdout and stderr.",
            json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"}
                },
                "required": ["command"]
            }),
        ),
        mk_tool(
            "edit",
            "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
                    "edits": {
                        "type": "array",
                        "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string", "description": "Exact text for one targeted replacement."},
                                "newText": {"type": "string", "description": "Replacement text for this targeted edit."}
                            },
                            "required": ["oldText", "newText"]
                        }
                    }
                },
                "required": ["path", "edits"]
            }),
        ),
        mk_tool(
            "write",
            "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
                    "content": {"type": "string", "description": "Content to write to the file"}
                },
                "required": ["path", "content"]
            }),
        ),
    ]
}

#[cfg(test)]
fn dsh_core_tools(with_describe_prefix: bool) -> Vec<ToolDefinition> {
    let fmt = |name: &str, sig: &str, desc: &str| {
        if with_describe_prefix {
            format!("{name}({sig}). {desc}")
        } else {
            desc.to_string()
        }
    };
    let mut tools = vec![
        mk_tool(
            "apply_patch",
            &fmt(
                "apply_patch",
                "patch",
                "Create, update, delete, or move UTF-8 text files with one patch; prefer it over multiple edit calls when a change spans several files or separated regions.",
            ),
            json!({
                "type": "object",
                "properties": {
                    "patch": {"type": "string", "description": "Patch text: start with *** Begin Patch and end with *** End Patch."}
                },
                "required": ["patch"]
            }),
        ),
        mk_tool(
            "bash",
            &fmt("bash", "description, command, timeout?, cwd?, run_in_background?", "Execute a bash command."),
            json!({
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "Clear, concise description of what this command does in active voice, 5-10 words."},
                    "command": {"type": "string", "description": "The bash command to execute."},
                    "timeout": {"type": "number", "description": "Timeout in milliseconds."},
                    "cwd": {"type": "string", "description": "Working directory for this command."},
                    "run_in_background": {"type": "boolean", "description": "Run in the background and return a job id immediately."}
                },
                "required": ["description", "command"]
            }),
        ),
        mk_tool(
            "edit",
            &fmt("edit", "file_path, old_string, new_string, replace_all?", "Edit an existing UTF-8 text file by replacing literal text."),
            json!({
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to edit, resolved by the filesystem backend."},
                    "old_string": {"type": "string", "description": "Literal text to replace."},
                    "new_string": {"type": "string", "description": "Literal replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all matches. Defaults to false."}
                },
                "required": ["file_path", "old_string", "new_string"]
            }),
        ),
        mk_tool(
            "glob",
            &fmt("glob", "pattern, path?", "Find files, not directories, whose paths match a glob pattern, including hidden and ignored files."),
            json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern to match file paths against."},
                    "path": {"type": "string", "description": "Directory to search in."}
                },
                "required": ["pattern"]
            }),
        ),
        mk_tool(
            "grep",
            &fmt("grep", "pattern, path?, glob?", "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file."),
            json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for (ripgrep syntax)."},
                    "path": {"type": "string", "description": "File or directory to search."},
                    "glob": {"type": "string", "description": "One glob filter for which files to search."}
                },
                "required": ["pattern"]
            }),
        ),
        mk_tool(
            "read",
            &fmt("read", "file_path, offset?, limit?", "Read a UTF-8 text file and return line-numbered content."),
            json!({
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to read, resolved by the filesystem backend."},
                    "offset": {"type": "number", "description": "1-based first line to return. Defaults to 1."},
                    "limit": {"type": "number", "description": "Maximum number of lines to return."}
                },
                "required": ["file_path"]
            }),
        ),
        mk_tool(
            "write",
            &fmt("write", "file_path, content", "Create or fully replace a UTF-8 text file."),
            json!({
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to write, resolved by the filesystem backend."},
                    "content": {"type": "string", "description": "Full UTF-8 text content to write."}
                },
                "required": ["file_path", "content"]
            }),
        ),
    ];
    tools.sort_by(|a, b| a.function.name.cmp(&b.function.name));
    tools
}

/// Discovers the installed `pi-coding-agent` package directory at runtime without
/// hardcoding any machine-specific path.
///
/// Checks `EVON_PI_PACKAGE_DIR` first, then scans `PATH` for an executable named `pi`,
/// canonicalizing symlinks and checking the candidate dir, its parent, and its grandparent
/// for both `README.md` and `docs/`.
#[must_use]
pub fn discover_pi_package_dir() -> Option<PathBuf> {
    let is_pi_pkg = |dir: &Path| dir.join("README.md").is_file() && dir.join("docs").is_dir();
    let resolve_candidate = |p: &Path| -> Option<PathBuf> {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        for anc in canon.ancestors().take(4) {
            if is_pi_pkg(anc) {
                return Some(anc.to_path_buf());
            }
        }
        None
    };

    if let Some(val) = std::env::var_os("EVON_PI_PACKAGE_DIR") {
        if !val.is_empty() {
            if let Some(found) = resolve_candidate(Path::new(&val)) {
                return Some(found);
            }
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let bin = dir.join("pi");
            if bin.is_file() {
                if let Some(found) = resolve_candidate(&bin) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Formats the static `<docs>` suffix emitted by `pi-coding-agent` for `pkg_dir`,
/// stopping right after `<cwd>\n` so sessions in any working directory share the anchor.
#[must_use]
pub fn pi_docs_suffix(pkg_dir: &Path) -> String {
    let p = pkg_dir.display();
    format!(
        "{p}/README.md\n\
         - Additional docs: {p}/docs\n\
         - Examples: {p}/examples (extensions, custom tools, SDK)\n\
         - When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory\n\
         - When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), pi packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)\n\
         - When working on pi topics, read the docs and examples, and follow .md cross-references before implementing\n\
         - Always read pi .md files completely and follow links to related docs (e.g., tui.md for TUI API details)\n\
         </docs>\n\n\
         <cwd>\n"
    )
}

/// Phase-1 adapter for `pi-agent` (`@earendil-works/pi-coding-agent`).
pub struct PiAgentAdapter;

impl AgentFrameworkAdapter for PiAgentAdapter {
    fn id(&self) -> &'static str {
        "pi-agent"
    }

    fn description(&self) -> &'static str {
        "pi-coding-agent (4-tool read/bash/edit/write harness)"
    }

    fn detect(&self, req: &ChatCompletionRequest) -> bool {
        let sys = first_system_text(req);
        if sys.contains("operating inside pi, a coding agent harness") {
            return true;
        }
        let names = tool_names(req);
        names.len() == 4
            && ["read", "bash", "edit", "write"]
                .iter()
                .all(|t| names.contains(t))
    }

    fn starter_cartridges(&self) -> Vec<CartridgeSpec> {
        let mut carts = load_phase1_cartridges_for(self.id());
        if let Some(pkg_dir) = discover_pi_package_dir() {
            let suffix = pi_docs_suffix(&pkg_dir);
            let mut locals = Vec::new();
            for base_id in ["pi-agent-off", "pi-agent-low"] {
                if let Some(base) = carts.iter().find(|c| c.id == base_id) {
                    let mut local = base.clone();
                    local.id = format!("pi-agent-local-{}", local.reasoning_effort);
                    local.open_last_message = true;
                    if let Some(m0) = local.messages.first_mut() {
                        if let Some(MessageContent::Text(ref mut txt)) = m0.content {
                            txt.push_str(&suffix);
                        }
                    }
                    locals.push(local);
                }
            }
            carts.extend(locals);
        }
        carts
    }
}

const DSH_REMINDER_HEADER: &str =
    "<system-reminder>\nThe following information describes your current session:\n\n";
const DSH_REMINDER_FOOTER: &str = "\n</system-reminder>";
const DSH_REMINDER_STATIC_PREFIX: &str = "<system-reminder>\n\
The following information describes your current session:\n\n\
Approval prompts are enabled in this session: operations that require approval may ask through the configured answerers; without an available answerer, the request fails closed.\n\n\
You are the root agent. Your name is \"lead\".\n\n\
To message other agents, use send_message({ agent: \"<agent-name>\", message: \"...\" }).\n\
Use list_agents({}) to find your collaborator agents and their names.\n\n\
Current DSH file policy: workspace-write. Any available operation enforced by the DSH file sandbox may modify files under the session workspace:";

/// Losslessly and idempotently hoists `dsh`/`evonwork`'s session `<system-reminder>` message
/// ahead of the first user query and groups its workspace-invariant paragraphs before the
/// directory-specific paragraphs so Turn 1 and Turn 2..N share maximum NVMe prefix cache.
pub fn normalize_dsh_session_reminder(req: &mut ChatCompletionRequest) {
    if req.messages.len() >= 3
        && (req.messages[0].role == "system" || req.messages[0].role == "developer")
        && req.messages[1].role == "user"
        && req.messages[2].role == "user"
    {
        let m1_text = req.messages[1]
            .content
            .as_ref()
            .map(MessageContent::as_text_joined)
            .unwrap_or_default();
        let m2_text = req.messages[2]
            .content
            .as_ref()
            .map(MessageContent::as_text_joined)
            .unwrap_or_default();
        if !m1_text.trim_start().starts_with("<system-reminder>")
            && m2_text.starts_with(
                "<system-reminder>\nThe following information describes your current session:",
            )
        {
            req.messages.swap(1, 2);
        }
    }

    if let Some(m1) = req.messages.get_mut(1) {
        if m1.role == "user" {
            if let Some(MessageContent::Text(ref mut txt)) = m1.content {
                if let Some(rest) = txt.strip_prefix(DSH_REMINDER_HEADER) {
                    if let Some(inner) = rest.strip_suffix(DSH_REMINDER_FOOTER) {
                        let mut static_paras = Vec::new();
                        let mut policy_paras = Vec::new();
                        let mut cwd_paras = Vec::new();
                        for para in inner.split("\n\n") {
                            if para.contains("session workspace:") {
                                policy_paras.push(para);
                            } else if para.contains("Current working directory:") {
                                cwd_paras.push(para);
                            } else {
                                static_paras.push(para);
                            }
                        }
                        if !static_paras.is_empty()
                            && (!policy_paras.is_empty() || !cwd_paras.is_empty())
                        {
                            let mut parts = static_paras;
                            parts.extend(policy_paras);
                            parts.extend(cwd_paras);
                            let mut reordered = String::with_capacity(txt.len());
                            reordered.push_str(DSH_REMINDER_HEADER);
                            reordered.push_str(&parts.join("\n\n"));
                            reordered.push_str(DSH_REMINDER_FOOTER);
                            *txt = reordered;
                        }
                    }
                }
            }
        }
    }
}

fn append_dsh_session_cartridge(carts: &mut Vec<CartridgeSpec>, base_id: &str, session_id: &str) {
    if let Some(base) = carts.iter().find(|c| c.id == base_id).cloned() {
        let mut session_cart = base;
        session_cart.id = session_id.to_string();
        session_cart.open_last_message = true;
        session_cart.messages.push(CompletionMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(DSH_REMINDER_STATIC_PREFIX.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            cache_control: None,
        });
        carts.push(session_cart);
    }
}

/// Phase-1 adapter for standalone DeepSeek Harness (`dsh`).
pub struct DeepSeekHarnessAdapter;

impl AgentFrameworkAdapter for DeepSeekHarnessAdapter {
    fn id(&self) -> &'static str {
        "deepseek-harness"
    }

    fn description(&self) -> &'static str {
        "Standalone DeepSeek Harness (Cordis dsh-* coding runtime)"
    }

    fn detect(&self, req: &ChatCompletionRequest) -> bool {
        let sys = first_system_text(req);
        if sys.contains("powered by DeepSeek Harness") {
            return true;
        }
        let names = tool_names(req);
        let core_hits = ["bash", "edit", "glob", "grep", "read", "write"]
            .iter()
            .filter(|t| names.contains(t))
            .count();
        core_hits >= 5
    }

    fn normalize(&self, req: &mut ChatCompletionRequest) {
        if let Some(ref mut tools) = req.tools {
            tools.sort_by(|a, b| a.function.name.cmp(&b.function.name));
        }
        normalize_dsh_session_reminder(req);
    }

    fn starter_cartridges(&self) -> Vec<CartridgeSpec> {
        let mut carts = load_phase1_cartridges_for(self.id());
        append_dsh_session_cartridge(&mut carts, "dsh-23t-low", "dsh-23t-session-low");
        carts
    }
}

/// Phase-1 adapter for `EvonWork` `Work` (`EvonBot` + `BotGateway`).
pub struct EvonWorkAdapter;

impl AgentFrameworkAdapter for EvonWorkAdapter {
    fn id(&self) -> &'static str {
        "evonwork"
    }

    fn description(&self) -> &'static str {
        "EvonWork Work module (EvonBot / DeepSeek Harness via BotGateway)"
    }

    fn detect(&self, req: &ChatCompletionRequest) -> bool {
        if req.fit_output_to_context {
            return true;
        }
        let sys = first_system_text(req);
        if sys.contains("You are EvonBot") || sys.contains("Match each tool signature exactly") {
            return true;
        }
        let names = tool_names(req);
        names.contains(&"browser_open")
            || names.contains(&"computer_use")
            || names.contains(&"ask_user_question")
    }

    fn normalize(&self, req: &mut ChatCompletionRequest) {
        if let Some(ref mut tools) = req.tools {
            tools.sort_by(|a, b| a.function.name.cmp(&b.function.name));
        }
        normalize_dsh_session_reminder(req);
    }

    fn starter_cartridges(&self) -> Vec<CartridgeSpec> {
        let mut carts = load_phase1_cartridges_for(self.id());
        append_dsh_session_cartridge(
            &mut carts,
            "evonwork-standard-low",
            "evonwork-standard-session-low",
        );
        append_dsh_session_cartridge(
            &mut carts,
            EVONWORK_STANDARD_40_ID,
            "evonwork-desktop-standard-40-session-low",
        );
        carts
    }
}

/// Extensible runtime registry orchestrating harness detection, canonicalization, and warmup.
pub struct TtftFramework {
    config: TtftConfig,
    adapters: Vec<Box<dyn AgentFrameworkAdapter>>,
    custom_cartridges: Vec<CartridgeSpec>,
    pack_registry: std::sync::Arc<TtftPackRegistry>,
    adapter_hits: Mutex<HashMap<&'static str, u64>>,
    cache_hits_total: AtomicU64,
    cached_tokens_total: AtomicU64,
    startup_warmup_ms_bits: AtomicU64,
}

impl TtftFramework {
    /// Builds a framework instance with Phase-1 built-in adapters enabled by `config`.
    pub fn from_config(config: TtftConfig) -> Result<Self, String> {
        let mut adapters: Vec<Box<dyn AgentFrameworkAdapter>> = Vec::new();
        let all_builtin: Vec<Box<dyn AgentFrameworkAdapter>> = vec![
            Box::new(EvonWorkAdapter),
            Box::new(PiAgentAdapter),
            Box::new(DeepSeekHarnessAdapter),
        ];
        let want_all = config.enabled_presets.iter().any(|p| p == "all");
        for ad in all_builtin {
            if want_all
                || config
                    .enabled_presets
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(ad.id()))
            {
                adapters.push(ad);
            }
        }
        let pack_registry = std::sync::Arc::new(TtftPackRegistry::new());
        let mut custom_cartridges = Vec::new();
        let mut loaded_from: HashMap<String, &'static str> = HashMap::new();
        if let Some(ref mp) = config.manifest_path {
            for c in load_manifest_cartridges(mp)? {
                loaded_from.insert(c.id.clone(), "config");
                custom_cartridges.push(c);
            }
        }
        for mp in &config.manifest_paths {
            for c in load_manifest_cartridges(mp)? {
                loaded_from.insert(c.id.clone(), "config");
                if let Some(pos) = custom_cartridges.iter().position(|x| x.id == c.id) {
                    custom_cartridges[pos] = c;
                } else {
                    custom_cartridges.push(c);
                }
            }
        }
        let mut script_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        if let Some(ref pdir) = config.pack_dir {
            if pdir.is_dir() {
                let mut entries: Vec<PathBuf> = std::fs::read_dir(pdir)
                    .map_err(|e| format!("failed to read ttft pack dir {}: {e}", pdir.display()))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .collect();
                entries.sort();
                for path in entries {
                    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
                    if ext.eq_ignore_ascii_case("json") {
                        for c in load_manifest_cartridges(&path)? {
                            loaded_from.insert(c.id.clone(), "pack-dir");
                            if let Some(pos) = custom_cartridges.iter().position(|x| x.id == c.id) {
                                custom_cartridges[pos] = c;
                            } else {
                                custom_cartridges.push(c);
                            }
                        }
                    } else if ext.eq_ignore_ascii_case("rhai") {
                        let sid = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("script")
                            .to_string();
                        let src = std::fs::read_to_string(&path).map_err(|e| {
                            format!("failed to read rhai plugin {}: {e}", path.display())
                        })?;
                        let compiled = TtftNormalizerScript::compile(&sid, &src)
                            .map_err(|e| format!("invalid rhai plugin {}: {e}", path.display()))?;
                        script_ids.insert(sid);
                        pack_registry.upsert_script(compiled);
                    }
                }
            }
        }
        let fw = Self {
            config,
            adapters,
            custom_cartridges,
            pack_registry,
            adapter_hits: Mutex::new(HashMap::new()),
            cache_hits_total: AtomicU64::new(0),
            cached_tokens_total: AtomicU64::new(0),
            startup_warmup_ms_bits: AtomicU64::new(f64::NAN.to_bits()),
        };
        for c in fw.startup_cartridges_all() {
            let src = loaded_from.get(&c.id).copied().unwrap_or("builtin");
            let fx = (c.id == EVONWORK_STANDARD_40_ID)
                .then(|| EVONWORK_STANDARD_40_FIXTURE_SHA256.to_string());
            let has_sc = script_ids.contains(&c.id);
            fw.pack_registry
                .seed_cartridge(&c, src, fx, "SGA_KEEP", has_sc);
        }
        Ok(fw)
    }

    /// Returns the thread-safe dynamic pack & `.rhai` plugin registry.
    #[must_use]
    pub fn packs(&self) -> std::sync::Arc<TtftPackRegistry> {
        std::sync::Arc::clone(&self.pack_registry)
    }

    /// Returns configured startup cartridges regardless of `eager_warmup` (for status/inventory).
    #[must_use]
    pub fn startup_cartridges_all(&self) -> Vec<CartridgeSpec> {
        let mut out = Vec::new();
        if self.config.builtin_cartridges {
            for ad in &self.adapters {
                out.extend(ad.starter_cartridges());
            }
        }
        for c in &self.custom_cartridges {
            if let Some(pos) = out.iter().position(|x| x.id == c.id) {
                out[pos] = c.clone();
            } else {
                out.push(c.clone());
            }
        }
        out
    }

    /// Creates a minimal disabled framework (zero startup warmup, canonicalization still active).
    #[must_use]
    pub fn disabled() -> Self {
        Self::from_config(TtftConfig::disabled()).expect("disabled config valid")
    }

    /// Registers an additional custom [`AgentFrameworkAdapter`] (open extension point).
    pub fn register(&mut self, adapter: Box<dyn AgentFrameworkAdapter>) {
        self.adapters.push(adapter);
    }

    /// Returns a reference to the active configuration.
    #[must_use]
    pub fn config(&self) -> &TtftConfig {
        &self.config
    }

    /// Returns all configured startup cartridges (built-in adapters + custom JSON manifest).
    #[must_use]
    pub fn startup_cartridges(&self) -> Vec<CartridgeSpec> {
        if !self.config.eager_warmup {
            return Vec::new();
        }
        self.startup_cartridges_all()
    }

    /// Detects the originating agent harness, runs sandboxed `.rhai` normalizers, updates telemetry, and canonicalizes tool JSON.
    pub fn preprocess(&self, req: &mut ChatCompletionRequest) -> Option<String> {
        if let Some(ref mut tools) = req.tools {
            for t in tools {
                if let Some(ref params) = t.function.parameters {
                    t.function.parameters = Some(canonicalize_json_value(params));
                }
            }
        }
        if let Some(script_id) = self.pack_registry.apply_scripts(req) {
            return Some(format!("script:{script_id}"));
        }
        for ad in &self.adapters {
            if ad.detect(req) {
                ad.normalize(req);
                if let Ok(mut map) = self.adapter_hits.lock() {
                    *map.entry(ad.id()).or_insert(0) += 1;
                }
                return Some(ad.id().to_string());
            }
        }
        None
    }

    /// Records prefix-cache reuse telemetry from a completed request.
    pub fn record_cache_reuse(&self, cached_tokens: usize) {
        if cached_tokens > 0 {
            self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
            self.cached_tokens_total
                .fetch_add(cached_tokens as u64, Ordering::Relaxed);
        }
    }

    /// Records startup preset warmup duration (distinct from runtime `/v1/ttft/warmup` calls).
    pub fn record_startup_warmup_ms(&self, ms: f64) {
        self.startup_warmup_ms_bits
            .store(ms.to_bits(), Ordering::Relaxed);
    }

    /// Returns a JSON-serializable status snapshot for `GET /v1/ttft/status`.
    #[must_use]
    pub fn status_snapshot(
        &self,
        nvme_entries: usize,
        pinned_cartridges: usize,
        nvme_bytes: u64,
        max_ssd_bytes: u64,
    ) -> TtftStatusResponse {
        let mut hits = BTreeMap::new();
        if let Ok(map) = self.adapter_hits.lock() {
            for (&k, &v) in map.iter() {
                hits.insert(k.to_string(), v);
            }
        }
        let warmup_raw = f64::from_bits(self.startup_warmup_ms_bits.load(Ordering::Relaxed));
        let cart_ids: Vec<String> = self
            .startup_cartridges_all()
            .into_iter()
            .map(|c| c.id)
            .collect();
        let mut fixture_sha = BTreeMap::new();
        if cart_ids.iter().any(|id| id == EVONWORK_STANDARD_40_ID) {
            fixture_sha.insert(
                EVONWORK_STANDARD_40_ID.to_string(),
                EVONWORK_STANDARD_40_FIXTURE_SHA256.to_string(),
            );
        }
        TtftStatusResponse {
            enabled: !self.adapters.is_empty() || !self.custom_cartridges.is_empty(),
            registered_adapters: self.adapters.iter().map(|a| a.id().to_string()).collect(),
            configured_cartridges: self.startup_cartridges().len(),
            nvme_entries,
            pinned_cartridges,
            nvme_bytes,
            max_ssd_bytes,
            cache_hits_total: self.cache_hits_total.load(Ordering::Relaxed),
            cached_tokens_total: self.cached_tokens_total.load(Ordering::Relaxed),
            adapter_hits: hits,
            startup_warmup_ms: warmup_raw.is_finite().then_some(warmup_raw),
            effective_slots: None,
            max_supported_slots: None,
            warmup_ready: None,
            multislot_prefix_warmup_supported: None,
            slot_isolation_mode: None,
            policy_schema_version: None,
            policy: None,
            pack_schema_version: Some(TTFT_PACK_SCHEMA_VERSION.to_string()),
            cartridge_ids: cart_ids,
            cartridge_fixture_sha256: fixture_sha,
            sga_tiers: None,
        }
    }

    /// Returns a status snapshot enriched with effective memory policy and multi-slot metadata (`#42`, `#43`).
    #[must_use]
    pub fn status_snapshot_with_policy(
        &self,
        nvme_entries: usize,
        pinned_cartridges: usize,
        nvme_bytes: u64,
        max_ssd_bytes: u64,
        policy: &crate::policy::EffectiveMemoryPolicy,
    ) -> TtftStatusResponse {
        let mut snap =
            self.status_snapshot(nvme_entries, pinned_cartridges, nvme_bytes, max_ssd_bytes);
        let warmup_ready =
            !policy.mandatory_pinned_presets || (pinned_cartridges >= 1 && nvme_entries >= 1);
        snap.effective_slots = Some(policy.effective_slots);
        snap.max_supported_slots = Some(policy.max_supported_slots);
        snap.warmup_ready = Some(warmup_ready);
        snap.multislot_prefix_warmup_supported = Some(policy.multislot_prefix_warmup_supported);
        snap.slot_isolation_mode = Some(policy.slot_isolation_mode.clone());
        snap.policy_schema_version = Some(policy.policy_schema_version.clone());
        snap.policy = Some(policy.clone());
        snap
    }
}

fn load_manifest_cartridges(path: &Path) -> Result<Vec<CartridgeSpec>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read ttft manifest {}: {e}", path.display()))?;
    let parsed: TtftManifestFile = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid ttft manifest JSON {}: {e}", path.display()))?;
    Ok(parsed.cartridges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_req(sys: &str, tools: Vec<ToolDefinition>, fit: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "qwen4-35b-a3b-iq1".to_string(),
            messages: vec![CompletionMessage {
                role: "system".to_string(),
                content: Some(MessageContent::Text(sys.to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                cache_control: None,
            }],
            tools: if tools.is_empty() { None } else { Some(tools) },
            tool_choice: None,
            allowed_tools: None,
            parallel_tool_calls: None,
            stream: None,
            stream_options: None,
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            max_tokens: None,
            presence_penalty: Some(0.0),
            reasoning_effort: None,
            max_completion_tokens: None,
            chat_template_kwargs: None,
            user: None,
            prompt_cache_key: None,
            response_format: None,
            stop: None,
            fit_output_to_context: fit,
            request_id: None,
            record_provenance: false,
            force_target_only: false,
        }
    }

    #[test]
    fn detects_all_phase1_frameworks_and_canonicalizes_keys() {
        let fw = TtftFramework::from_config(TtftConfig::default()).unwrap();
        let embedded: TtftManifestFile = serde_json::from_str(PHASE1_CARTRIDGES_JSON).unwrap();
        assert_eq!(embedded.cartridges.len(), 15);
        let all_specs = fw.startup_cartridges();
        assert!(all_specs.len() >= 15);
        assert!(
            !PHASE1_CARTRIDGES_JSON.contains("/Users/")
                && !PHASE1_CARTRIDGES_JSON.contains("/opt/")
                && !PHASE1_CARTRIDGES_JSON.contains("/private/var/")
        );

        let fake_pi = tempfile::tempdir().unwrap();
        std::fs::write(fake_pi.path().join("README.md"), "# pi").unwrap();
        std::fs::create_dir(fake_pi.path().join("docs")).unwrap();
        let suffix = pi_docs_suffix(fake_pi.path());
        assert!(suffix.contains(&format!("{}/README.md", fake_pi.path().display())));
        assert!(suffix.ends_with("</docs>\n\n<cwd>\n"));

        let mut r_pi = mk_req(
            "You are an expert coding assistant operating inside pi, a coding agent harness.",
            pi_agent_core_tools(),
            false,
        );
        assert_eq!(fw.preprocess(&mut r_pi).as_deref(), Some("pi-agent"));

        let mut r_dsh = mk_req(
            "You are an AI agent powered by DeepSeek Harness.",
            dsh_core_tools(false),
            false,
        );
        assert_eq!(
            fw.preprocess(&mut r_dsh).as_deref(),
            Some("deepseek-harness")
        );

        let mut r_ev = mk_req(
            "You are an AI agent powered by DeepSeek Harness.\n\nMatch each tool signature exactly.",
            dsh_core_tools(true),
            false,
        );
        assert_eq!(fw.preprocess(&mut r_ev).as_deref(), Some("evonwork"));

        // Key-order canonicalization yields identical serialized JSON.
        let t1 = mk_tool("read", "d", json!({"z": 1, "a": {"d": 2, "b": 3}}));
        let t2 = mk_tool("read", "d", json!({"a": {"b": 3, "d": 2}, "z": 1}));
        assert_eq!(canonical_tool_json(&t1), canonical_tool_json(&t2));

        // open_last_message omits premature <|im_end|> so live trailing <cwd> matches verbatim.
        let pi_off = all_specs.iter().find(|s| s.id == "pi-agent-off").unwrap();
        let prefix = pi_off.render_prompt();
        assert!(!prefix.ends_with("<|im_end|>\n"));
        let mut full_sys = pi_off.messages[0]
            .content
            .as_ref()
            .unwrap()
            .as_text_joined();
        full_sys.push_str("/some/install/README.md\n</docs>\n<cwd>/tmp/proj</cwd>");
        let full_prompt = render_qwen4_chat_prompt(
            &[
                ChatTemplateMessage {
                    role: "system".into(),
                    content: full_sys,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatTemplateMessage {
                    role: "user".into(),
                    content: "Read foo.rs".into(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            &pi_off
                .tools
                .iter()
                .map(|t| ChatTemplateTool {
                    json: canonical_tool_json(t),
                })
                .collect::<Vec<_>>(),
            "off",
            true,
            true,
        );
        assert!(full_prompt.starts_with(&prefix));
    }

    #[test]
    fn loads_custom_declarative_manifest_cartridge() {
        let dir = tempfile::tempdir().unwrap();
        let mp = dir.path().join("custom_ttft.json");
        std::fs::write(
            &mp,
            r#"{
              "cartridges": [{
                "id": "custom-mcp-agent",
                "reasoning_effort": "off",
                "messages": [{"role": "system", "content": "Custom MCP coding assistant."}]
              }]
            }"#,
        )
        .unwrap();
        let cfg = TtftConfig {
            enabled_presets: vec!["pi-agent".to_string()],
            manifest_path: Some(mp),
            manifest_paths: Vec::new(),
            pack_dir: None,
            builtin_cartridges: true,
            cache_dir: None,
            max_ssd_bytes: 0,
            hot_ram_budget_bytes: 0,
            eager_warmup: true,
        };
        let fw = TtftFramework::from_config(cfg).unwrap();
        let specs = fw.startup_cartridges();
        let expected_pi = PiAgentAdapter.starter_cartridges().len();
        assert_eq!(specs.len(), expected_pi + 1);
        assert!(specs.iter().any(|s| s.id == "custom-mcp-agent"));
        let rendered = specs.last().unwrap().render_prompt();
        assert!(rendered.contains("Reasoning effort is set to off."));
        assert!(rendered.contains("Custom MCP coding assistant."));
    }

    #[test]
    fn dsh_session_reminder_hoist_is_lossless_idempotent_and_matches_cartridge() {
        let reminder = "<system-reminder>\nThe following information describes your current session:\n\n\
Current working directory: \"/tmp/ws\".\n\n\
Current DSH file policy: workspace-write. Any available operation enforced by the DSH file sandbox may modify files under the session workspace: \"/tmp/ws\".\n\n\
Approval prompts are enabled in this session: operations that require approval may ask through the configured answerers; without an available answerer, the request fails closed.\n\n\
You are the root agent. Your name is \"lead\".\n\n\
To message other agents, use send_message({ agent: \"<agent-name>\", message: \"...\" }).\n\
Use list_agents({}) to find your collaborator agents and their names.\n</system-reminder>";
        let dsh_carts = DeepSeekHarnessAdapter.starter_cartridges();
        let sess_cart = dsh_carts
            .iter()
            .find(|c| c.id == "dsh-23t-session-low")
            .expect("dsh-23t-session-low");
        let sys_text = sess_cart.messages[0]
            .content
            .as_ref()
            .unwrap()
            .as_text_joined();
        let mut req = mk_req(&sys_text, sess_cart.tools.clone(), false);
        req.messages.push(CompletionMessage {
            role: "user".into(),
            content: Some(MessageContent::Text("Read release_note.txt.".into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            cache_control: None,
        });
        req.messages.push(CompletionMessage {
            role: "user".into(),
            content: Some(MessageContent::Text(reminder.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            cache_control: None,
        });

        let orig_len = reminder.len();
        normalize_dsh_session_reminder(&mut req);
        let once = req.messages.clone();
        // Idempotent!
        normalize_dsh_session_reminder(&mut req);
        assert_eq!(
            serde_json::to_string(&req.messages).unwrap(),
            serde_json::to_string(&once).unwrap()
        );
        let m1_norm = req.messages[1].content.as_ref().unwrap().as_text_joined();
        // Lossless exact character length preserved!
        assert_eq!(m1_norm.len(), orig_len);
        assert!(m1_norm.starts_with(DSH_REMINDER_STATIC_PREFIX));
        assert_eq!(
            req.messages[2].content.as_ref().unwrap().as_text_joined(),
            "Read release_note.txt."
        );

        let prefix = sess_cart.render_prompt();
        assert!(!prefix.ends_with("<|im_end|>\n"));
        let full_prompt = render_qwen4_chat_prompt(
            &req.messages
                .iter()
                .map(|m| ChatTemplateMessage {
                    role: m.role.clone(),
                    content: m
                        .content
                        .as_ref()
                        .map(MessageContent::as_text_joined)
                        .unwrap_or_default(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                })
                .collect::<Vec<_>>(),
            &sess_cart
                .tools
                .iter()
                .map(|t| ChatTemplateTool {
                    json: canonical_tool_json(t),
                })
                .collect::<Vec<_>>(),
            "low",
            true,
            true,
        );
        assert!(full_prompt.starts_with(&prefix));
    }

    #[test]
    fn evonwork_desktop_standard_40_fixture_sha256_and_render_parity() {
        let fx_bytes = include_bytes!("../data/evonwork_work_standard_40.json");
        let sha = crate::auth::sha256_hex(fx_bytes);
        assert_eq!(
            sha, EVONWORK_STANDARD_40_FIXTURE_SHA256,
            "Issue #46 fixture drifted!"
        );
        let fx_text = std::str::from_utf8(fx_bytes).expect("utf8 fixture");
        assert!(!fx_text.contains("/Users/") && !fx_text.contains("/home/"));
        let fx_mf: TtftManifestFile = serde_json::from_str(fx_text).expect("valid fixture JSON");
        assert_eq!(fx_mf.cartridges.len(), 1);
        let fx_cart = &fx_mf.cartridges[0];
        assert_eq!(fx_cart.id, EVONWORK_STANDARD_40_ID);
        assert_eq!(fx_cart.tools.len(), 40);
        assert!(fx_cart
            .tools
            .iter()
            .any(|t| t.function.name == "ask_user_question"));

        let ew_carts = EvonWorkAdapter.starter_cartridges();
        assert_eq!(ew_carts.len(), 11);
        let built_in = ew_carts
            .iter()
            .find(|c| c.id == EVONWORK_STANDARD_40_ID)
            .expect("evonwork-desktop-standard-40-low built in");
        assert_eq!(built_in.render_prompt(), fx_cart.render_prompt());
        assert!(ew_carts
            .iter()
            .any(|c| c.id == "evonwork-desktop-standard-40-session-low"));

        // cache_control must NEVER alter canonical_tool_json bytes.
        let t_plain = mk_tool("bash", "run", json!({"type": "object"}));
        let mut t_marked = t_plain.clone();
        t_marked.cache_control = Some(crate::protocol::CacheControlSpec {
            r#type: "ephemeral".into(),
            scope: Some("public".into()),
            tier: Some("keep".into()),
        });
        assert_eq!(
            canonical_tool_json(&t_plain),
            canonical_tool_json(&t_marked)
        );
    }
}
