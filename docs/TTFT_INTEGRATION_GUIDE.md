# TTFT Integration Guide (Human & AI Edition)

> Target release: **`v0.1.41-lts`** · Contract: **`evonwork-v1`** · Pack API: **`evonwork-ttft-packs-v1`**

This guide teaches **both human engineers and AI coding agents** how to achieve **`< 2.0 s` Turn-1 TTFT** for new sessions on **evonmaxinfer** (`Qwen4-35B-A3B`: `30L` Gated DeltaNet SSM + `10L` QSA Attention + `blk.40` MTP), including across daemon restarts, agent config edits, tool-subset toggles, and custom third-party agent frameworks.

<!-- ai-integration-contract -->
```yaml
schema: evonwork-ttft-packs-v1
target_turn1_ttft_ms: "< 2000 (cold session, excluding server startup)"
memory_invariants:
  active_core_max_gib: 12.0
  swap_delta_mb: 0.0
  hot_ram_default_bytes_16gib: 0
  diagnostics_10hz_overhead_max_pct: 1.0
endpoints:
  status: GET /v1/ttft/status
  diagnostics: GET /nano/diagnostics
  warmup_legacy: POST /v1/ttft/warmup
  packs_list: GET /v1/ttft/packs
  pack_get: GET /v1/ttft/packs/{pack_id}
  pack_put: PUT /v1/ttft/packs/{pack_id}
  pack_delete: DELETE /v1/ttft/packs/{pack_id}?purge=false|true
  chat: POST /v1/chat/completions
verification_headers:
  - x-evon-ttft-adapter
  - x-evon-ttft-tier          # L1_SLOT | L2_HOT_RAM | SGA_KEEP | SGA_DEFAULT | PGA | MISS
  - x-evon-cached-tokens
  - x-evon-prompt-tokens
  - x-evon-ttft-diverged-at   # exact first token index diverging from nearest SGA candidate
  - x-evon-ttft-nearest-pack
golden_rules:
  - Never put timestamps, UUIDs, or cwd paths in messages[0] (system). Put volatile context at the tail.
  - Never mutate the tools[] array between turns. Keep the superset static and pass allowed_tools[].
  - Never include cache_control inside canonical tool identity checks; evonmaxinfer strips it automatically.
  - Use mode="background" on PUT /v1/ttft/packs/{id} when warming during user typing or settings saves.
  - Always scope private/tenant prompts with scope="tenant" (never scope="public").
```
<!-- /ai-integration-contract -->

---

## 1. Architecture Overview (`HiRadixTree` + Oracle 4-Zone `SGA / PGA`)

```mermaid
flowchart TD
    Req["Incoming /v1/chat/completions"] --> Norm["Normalizer Layer<br/>(.rhai sandbox -> Built-in Adapters -> canonical_tool_json)"]
    Norm --> L1{"L1_SLOT<br/>Live GPU/SSM Match?"}
    L1 -- Yes --> Hit1["0 ms Restore"]
    L1 -- No --> L2{"L2_HOT_RAM<br/>(>=24 GiB opt-in)"}
    L2 -- Yes --> Hit2["< 3 ms memcpy"]
    L2 -- No --> L3["L3 NVMe EVONSNAP v2<br/>(F_NOCACHE direct stream, persists across restart)"]
    L3 --> Keep["SGA_KEEP<br/>L0 <tools> + L1 system<br/>(Never auto-evicted)"]
    L3 --> Def["SGA_DEFAULT<br/>HiRadix branch points<br/>(Marconi FLOP/byte eviction)"]
    L3 --> Rec["SGA_RECYCLE<br/>Previous pack gen<br/>(0 ms rollback; evicted after PGA)"]
    L3 --> Pga["PGA<br/>Tenant/session anchor & tail<br/>(Evicted first)"]
    Hit1 & Hit2 & Keep & Def & Pga --> Mask["AllowedToolsAutomaton<br/>(Manus 'Mask, Don't Remove')"]
```

Why this survives restarts, config edits, and workspace switches:

1. **Hierarchical `L0` + `L1` + `L2` Anchors**: `<tools>...</tools>` (`L0`) is checkpointed independently of the static `system` prompt (`L1`), which is checkpointed independently of per-session `<system-reminder>` / workspace context (`PGA`). Editing a system rule never invalidates the `4,000–12,000` token tool schema cache.
2. **Persistent `sga_radix_manifest.json`**: Alongside `EVONSNAP` v2 `.evonsnap` files inside `--ttft-cache-dir`, the engine persists zone tags, pack IDs, generations, hit counts, and estimated saved compute so offline restarts reload cleanly in `< 50 ms`.
3. **Zero-Downtime Generation Rollback (`Keep -> Recycle`)**: Updating a pack via `PUT /v1/ttft/packs/{id}` demotes the prior generation to `SGA_RECYCLE` instead of deleting it. Reverting settings promotes it back to `SGA_KEEP` in `< 1 ms` with `0` GPU recompute.
4. **Hardware-Aware Memory Safety**: `16 GiB` Macs default to `--ttft-hot-mib 0` (L3 `F_NOCACHE` NVMe streaming, `<= 12.0 GiB` Active Core, `0.00 MB` swap). Hosts with `>= 24 GiB` RAM may opt into `--ttft-hot-mib 1..=1024`.

---

## 2. Which Integration Mode Should I Pick?

| Scenario | Recommended Mode | Effort | Turn-1 Result |
| --- | --- | --- | --- |
| Using `evonwork`, `pi-agent`, or `deepseek-harness` defaults | **Mode 1: Zero-Config Built-ins** | None | `< 2 s` out of the box (incl. 40-tool `evonwork-desktop-standard-40-low`) |
| Your app lets users edit system prompts / MCP tools / presets | **Mode 2: Dynamic Pack API (`PUT /v1/ttft/packs/{id}`)** | Low | `< 2 s` incremental `L0 -> L1` re-warm; `< 1 ms` rollback |
| You toggle tool subsets per turn or manage multi-turn breakpoints | **Mode 3: `allowed_tools` + `cache_control`** | Low | `0 ms` re-warm when toggling tool subsets; explicit tier control |
| Integrating a 3rd-party agent that injects clocks/UUIDs or unsorted JSON | **Mode 4: Sandboxed `.rhai` Normalizer Plugin** | Medium | Strips volatile lines safely (`50,000` ops cap, zero I/O) |

---

## 3. Copy-Paste Recipes

### Mode 1: Zero-Config Built-ins (and Verifying Issue `#46` 40-Tool Cartridge)

Start the server with presets enabled (default is `pi-agent,deepseek-harness,evonwork`):

```bash
evonmaxinfer-server \
  --model-dir /path/to/iq1-research-v1 \
  --ttft-presets evonwork \
  --ttft-cache-dir ~/.cache/evonmaxinfer/ttft_v2 \
  --ttft-ssd-gb 12
```

Verify which built-in cartridges and fixture digests are loaded (clients use this to skip duplicate local supplements):

```bash
curl -s http://127.0.0.1:8080/v1/ttft/status | jq '{
  pack_schema_version,
  configured_cartridges,
  cartridge_ids,
  cartridge_fixture_sha256,
  sga_tiers
}'
```

Expected entry for EvonWork 40-tool Desktop Standard (`Issue #46`):

- `id`: `"evonwork-desktop-standard-40-low"` (plus derived `"evonwork-desktop-standard-40-session-low"`)
- `fixture_sha256`: `"c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315"`
- `configured_cartridges` (for `--ttft-presets evonwork`): **`11`** (all 9 existing variants preserved + 40-tool base + 40-tool session-reminder variant)

To supply **only** your own packs without loading built-in cartridge data:

```bash
evonmaxinfer-server \
  --model-dir /path/to/iq1-research-v1 \
  --ttft-builtin-cartridges false \
  --ttft-pack-dir ./my-packs \
  --ttft-config ./extra-pack.json
```

---

### Mode 2: Dynamic Pack API (`PUT /v1/ttft/packs/{pack_id}`)

Call this when a user saves agent settings or enables an MCP server. Identical SHA-256 content returns `source: "already_warm"` in `< 1 ms`. Editing only the system prompt reuses `L0` `<tools>`.

#### Background Preemptible Warmup (`curl`, HTTP `202 Accepted`)

```bash
curl -i -X PUT http://127.0.0.1:8080/v1/ttft/packs/my-agent-v1 \
  -H "Authorization: Bearer $EVON_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "reasoning_effort": "low",
    "open_last_message": true,
    "scope": "public",
    "tier": "keep",
    "mode": "background",
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "bash",
          "description": "Execute a shell command.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
        }
      }
    ],
    "messages": [
      {"role": "system", "content": "You are MyAgent. Follow workspace rules strictly."}
    ]
  }'
```

When `mode: "background"` runs, the engine compiles in `128`-token chunks. If a live `/v1/chat/completions` arrives, warmup checkpoints progress to `SGA_DEFAULT` and yields within `< 300 ms`.

#### Safe Demotion vs Permanent Delete

```bash
# Soft-delete: demotes SGA_KEEP -> SGA_RECYCLE (instant rollback if re-PUT!)
curl -X DELETE http://127.0.0.1:8080/v1/ttft/packs/my-agent-v1 \
  -H "Authorization: Bearer $EVON_ADMIN_KEY"

# Hard purge: removes files and metadata from disk
curl -X DELETE "http://127.0.0.1:8080/v1/ttft/packs/my-agent-v1?purge=true" \
  -H "Authorization: Bearer $EVON_ADMIN_KEY"
```

---

### Mode 3: Manus `allowed_tools` + Explicit `cache_control` Breakpoints

Keep the **entire tool superset static** on every request and mask disallowed tools at decode time:

#### Python (`httpx`)

```python
import httpx

resp = httpx.post(
    "http://127.0.0.1:8080/v1/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": "qwen4-35b-a3b-iq1",
        "prompt_cache_key": "workspace-42",
        "reasoning_effort": "low",
        "tools": FULL_40_TOOLS_LIST,        # static superset -> 100% L0 SGA_KEEP hit
        "allowed_tools": ["bash", "read"],  # 0 ms re-warm when toggling subsets!
        "messages": [
            {
                "role": "system",
                "content": STATIC_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral", "scope": "public", "tier": "keep"},
            },
            {
                "role": "user",
                "content": "Inspect Cargo.toml and list dependencies.",
            },
        ],
    },
    timeout=120,
)
print("tier:", resp.headers.get("x-evon-ttft-tier"))
print("cached:", resp.headers.get("x-evon-cached-tokens"), "/", resp.headers.get("x-evon-prompt-tokens"))
print("diverged_at:", resp.headers.get("x-evon-ttft-diverged-at"))
```

#### TypeScript (`fetch`)

```ts
const res = await fetch("http://127.0.0.1:8080/v1/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    Authorization: `Bearer ${apiKey}`,
  },
  body: JSON.stringify({
    model: "qwen4-35b-a3b-iq1",
    prompt_cache_key: "workspace-42",
    tools: fullToolsList,
    allowed_tools: ["read", "grep"],
    messages: [
      {
        role: "system",
        content: staticSystemPrompt,
        cache_control: { type: "ephemeral", scope: "tenant", tier: "default" },
      },
      { role: "user", content: "Search for TODO comments." },
    ],
  }),
});
console.log(res.headers.get("x-evon-ttft-tier"), res.headers.get("x-evon-cached-tokens"));
```

Rules for `cache_control` and `allowed_tools`:

- At most **`4`** `cache_control` breakpoints per request (excess returns HTTP `400`).
- Adding or moving `cache_control` on a tool **never** changes rendered `<tools>` tokens.
- Every name in `allowed_tools` must exist in `tools`; passing `allowed_tools: []` forbids all `<tool_call>` blocks.
- User-role bearer keys (`KeyRole::User`) attempting `scope: "public"` are automatically downgraded to tenant scope (`PGA`).

---

### Mode 4: Sandboxed `.rhai` Request-Normalizer Plugin

Drop a `*.rhai` file into `--ttft-pack-dir` (trusted local startup) **or** send `normalizer_rhai` on `PUT /v1/ttft/packs/{id}` (requires admin bearer key `--admin-key`).

```rhai
// Strip volatile per-request timestamp line and sort tools deterministically.
fn detect(req) {
    let s = req.system_text();
    return s.contains("MyCustomAgent");
}

fn normalize(req) {
    let cleaned = req.system_text().strip_lines_with_prefix("Current time:");
    req.set_system_text(cleaned);
    req.sort_tools();
    req.mark_tools_breakpoint("keep");
    return req;
}
```

Available sandbox methods (zero file/network/env/shell access, `50,000` ops cap, `1 MiB` string cap, `64 KiB` source cap):

- **Request `req`**: `req.model`, `req.reasoning_effort` (get/set), `req.tool_names`, `req.tool_count()`, `req.has_tool(name)`, `req.system_text()`, `req.set_system_text(s)`, `req.sort_tools()`, `req.swap_messages(i, j)`, `req.hoist_message_with_prefix(role, prefix, target_idx)`, `req.set_allowed_tools(arr)`, `req.mark_tools_breakpoint(tier)`, `req.mark_message_breakpoint(idx, tier)`
- **String**: `.len()`, `.is_empty()`, `.contains(s)`, `.starts_with(s)`, `.ends_with(s)`, `.trim()`, `.to_lower()`, `.to_upper()`, `.replace(a, b)`, `.split(sep)`, `.strip_lines_with_prefix(prefix)`
- **Array**: `.len()`, `.is_empty()`, `.contains(s)`, `.join(sep)`, `.push(v)`

---

## 4. Top-5 Cache-Killer Anti-Patterns

| Anti-Pattern | Why It Breaks TTFT | Fix |
| --- | --- | --- |
| Putting `Current time:` or request UUID in `messages[0]` (`system`) | Diverges at token ~20, invalidating `L1` and every downstream turn | Move volatile data to the end of the final `user` message or strip with `.rhai` |
| Removing/re-adding tools in `tools[]` per mode | Invalidates the entire `4,000–12,000` token `L0` prefix (`9–34 s` penalty) | Keep `tools[]` static and pass `allowed_tools: [...]` |
| Changing `reasoning_effort` between warmup and live call | Changes Qwen4's system header token 0..30 | Match `reasoning_effort` in pack and live requests |
| Using `scope: "public"` with host home paths or private rules | Leaks host paths into shared SGA (blocked by default with HTTP `400`) | Use `scope: "tenant"` or keep shared packs generic |
| Missing `open_last_message: true` when appending `<cwd>`/`<docs>` | Trailing `<|im_end|>\n` mismatches the live open system block | Set `open_last_message: true` on prefix packs |

---

## 5. Debugging Cache Misses in 30 Seconds

Check response headers on any non-streaming `/v1/chat/completions` call (or `GET /v1/requests/{id}/provenance` with `X-Evon-Diagnostics: 1`):

| Header | Meaning | Action |
| --- | --- | --- |
| `x-evon-ttft-tier: SGA_KEEP` | Full hit on pinned generation | Healthy (`< 2 s` expected) |
| `x-evon-ttft-tier: L1_SLOT` | In-place live GPU slot reuse | Fastest path |
| `x-evon-ttft-tier: L2_HOT_RAM` | RAM buffer-pool hit (`>= 24 GiB` opt-in) | `< 3 ms` restore |
| `x-evon-ttft-tier: PGA` | Tenant/session private checkpoint hit | Healthy multi-turn |
| `x-evon-ttft-tier: MISS` | Zero aligned prefix match | Inspect `x-evon-ttft-diverged-at` & `x-evon-ttft-nearest-pack` |

If `x-evon-ttft-diverged-at` is small (e.g., `18`), check `reasoning_effort` or volatile tokens in `messages[0]`. If it equals the end of `<tools>` (e.g., `4312`), `L0` matched and only `L1` `system` differed — update the pack via `PUT /v1/ttft/packs/{id}` for `< 2 s` incremental compile.

---

## 6. CLI & Environment Reference

| Flag | Env Var | Default | Notes |
| --- | --- | --- | --- |
| `--ttft-presets` | `EVON_TTFT_PRESETS` | `pi-agent,deepseek-harness,evonwork` | Comma-separated built-in adapters (`all` or `none`) |
| `--ttft-builtin-cartridges` | `EVON_TTFT_BUILTIN_CARTRIDGES` | `true` | `false` disables built-in cartridge data while keeping adapters |
| `--ttft-config` | `EVON_TTFT_CONFIG` | none | Repeatable JSON manifest file path |
| `--ttft-pack-dir` | `EVON_TTFT_PACK_DIR` | none | Directory scanned for `*.json` packs and `*.rhai` plugins |
| `--ttft-cache-dir` | `EVON_TTFT_CACHE_DIR` | `~/.cache/evonmaxinfer/ttft_v2` | Persistent `EVONSNAP` v2 + `sga_radix_manifest.json` dir |
| `--ttft-ssd-gb` | `EVON_TTFT_SSD_GB` | `20.0` | Must be `>= 1.0` when mandatory pinned presets are active |
| `--ttft-hot-mib` | `EVON_TTFT_HOT_MIB` | `0` | Must be `0` on `< 24 GiB` Macs; `1..=1024` opt-in on `>= 24 GiB` |
| `--no-ttft-warmup` | `EVON_NO_TTFT_WARMUP` | `false` | Skips eager startup compilation (preserves existing NVMe index) |
| `--admin-key` | `EVON_ADMIN_KEY` | none | Required for HTTP `normalizer_rhai` scripts and `/admin/*` |

Related docs: [TTFT_FRAMEWORK.md](TTFT_FRAMEWORK.md) · [ARCHITECTURE.md](../ARCHITECTURE.md) · [SECURITY.md](../SECURITY.md) · [llms.txt](../llms.txt)
