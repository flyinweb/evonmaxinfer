# `EvonTtftFramework` — Open `< 2 s` Cold-Session TTFT Acceleration Framework

> **Client & AI Agent Integration Guide:** Start with [`TTFT_INTEGRATION_GUIDE.md`](TTFT_INTEGRATION_GUIDE.md) for copy-paste HTTP examples (`GET/PUT/DELETE /v1/ttft/packs`), `cache_control` breakpoints, `allowed_tools` masking, `.rhai` normalizer scripts, and `evonwork-desktop-standard-40-low` setup.

`EvonTtftFramework` eliminates the 15–40 s+ first-turn stall when opening a brand-new session inside mainstream coding agent harnesses while strictly respecting the **16 GB Apple Silicon physical memory ceiling** (`Active Core <= 12.0 GiB`, `Swap Delta == 0.00 MB`) and maintaining **bit-exact parity (`diff_bits == 0`)** vs cold uncached prefill. Its `GET /v1/ttft/status`, `POST /v1/ttft/warmup`, and `GET/PUT/DELETE /v1/ttft/packs[/{id}]` HTTP endpoints form the pluggable TTFT contract alongside `evonwork-v1` (current LTS branch `lts/v0.1.41` / tag `v0.1.41-lts`).

## Architecture Overview

1. **HiRadix + Oracle 4-Zone `SGA / PGA` Memory Hierarchy (`crates/evon-kv/src/radix.rs`)**:
   - Prefix checkpoints are indexed in an in-memory **`HiRadixTree`** (128-token chunk boundaries via `& !127`) with exact divergence diagnostics (`DivergenceDiag`: `diverged_at_token`, `nearest_candidate_id`) exposed on non-streaming HTTP responses (`x-evon-ttft-tier`, `x-evon-ttft-diverged-at`, `x-evon-ttft-nearest-pack`) and on streaming requests via `GET /v1/requests/{id}/provenance` (`X-Evon-Diagnostics: 1`).
   - Checkpoints are classified into four Oracle-inspired zones:
     - **`SGA_KEEP`**: Pinned startup cartridges and active hot packs (never evicted under quota pressure).
     - **`SGA_DEFAULT`**: Automatically promoted shared `<tools>` / system anchors, evicted using **Marconi FLOP-per-byte utility** (`marconi_utility_score`).
     - **`SGA_RECYCLE`**: Demoted previous pack generations retained for `< 1 ms` rollback (`promote_recycle_if_exact` moves an exact match back from `SGA_RECYCLE` to `SGA_KEEP` without re-prefill).
     - **`PGA`**: Per-request/tenant-scoped private conversation turns (evicted first: non-anchors before anchors).
   - **Across-Restart Persistence**: `SgaRadixManifest` atomically persists metadata (`0o600` temp file + rename) to `sga_radix_manifest.json` inside the TTFT cache directory, allowing `evonmaxinfer-server` restarts to reload the full radix tree and Oracle zone state from NVMe without re-compiling prefixes.
   - **Bounded L2 Hot-RAM Cache (`HotRamSgaCache`)**: Default **`0 B`** on single-slot and `< 24 GiB` hosts (`16 GiB` M1 Pro rejects `--ttft-hot-mib > 0` pre-allocation with `rc=2`). Opt-in `--ttft-hot-mib 1..=1024` is admitted on `>= 24 GiB` hosts (e.g., `96 GiB` M2 Max).

2. **Eager & Preemptible Cartridge Pre-Compilation**:
   - Before binding its HTTP listener, `evonmaxinfer-server` runs `engine.warmup_prefixes(...)` over registered startup cartridges (`pi-agent`, `deepseek-harness`, `evonwork`, plus any `--ttft-config` / `--ttft-pack-dir` packs).
   - Server startup takes longer on first-ever boot; warm restarts reload `sga_radix_manifest.json` and perform header-only validation (`< 50 ms`).
   - Runtime `PUT /v1/ttft/packs/{id}` supports both blocking `mode: "sync"` (`200 OK`) and non-blocking `mode: "background"` (`202 Accepted`) via **`warmup_prefix_preemptible`**, yielding at every 128-token chunk boundary whenever live chat requests are waiting (`live_waiters` `AtomicUsize`).
   - Automatic **`L0 -> L1` Hierarchical Splitting**: `WarmupPrefixSpec` splits reusable `<tools>` blocks (`L0`, `l0_tools_tokens`) from harness system instructions (`L1`) so editing a system prompt re-prefills only `L1` (`~1–2 s`) rather than the entire 4K–10K-token tool schema.

3. **`20 GiB` NVMe Streaming `EVONSNAP` v2 Pool (`< 4 MiB` RAM Index)**:
   - Persistent hybrid state (`CHECKPOINT_FIXED_STATE_BYTES = 66,213,888 B`: 30L DeltaNet `ssm_state`, `conv`, `ple_conv`, QSA `idx_k_ring`, `h_prev`, and `blk.40` MTP `idx_k_ring`) plus variable QSA/MTP KV caches stream directly between NVMe SSD files and Metal `StorageModeShared` UMA buffers with zero large heap spikes.
   - Hardened format: `0o700` directory creation, `0o600` temp file creation from birth, symlink rejection, pre-allocation size validation, CRC32 checksum verification (auto-rollback + purge on failure), and a 32-byte model/tokenizer/quant/kv_mode compatibility fingerprint.
   - Default disk quota is `20 GiB` (`--ttft-ssd-gb 20`). Eviction follows the strict Oracle 4-zone order: `PGA` non-anchors -> `PGA` anchors -> `SGA_RECYCLE` -> `SGA_DEFAULT` (Marconi utility); `SGA_KEEP` is never evicted.

4. **`128`-Token (`BATCH_MAX = 128`) Chunk-Phase Law (`diff_bits == 0`)**:
   - All `EVONSNAP` v2 checkpoints align strictly to multiples of `128` (`BATCH_MAX = 128`; `PAGE_TOKENS = 64` remains the underlying paged-KV block alignment, and pre-existing odd-64 snapshots are filtered at LCP lookup), ensuring resumed prefill runs the exact same chunk boundaries and kernels as cold prefill.
   - At boundary `C`, `mtp_pos == C - 1`; `mtp_state.idx_k_pooled`, the 3 unpooled raw tail keys in `mtp_state.idx_k_ring`, and `h_target[C - 1]` are saved and restored atomically.

5. **Pre-`<think>` Multi-Turn Checkpoint & Auto-Cartridge Promotion**:
   - Clients strip prior `<think>...</think>` traces on Turn 2..N. Capturing checkpoints at `c_end = (tokens.len() - 1) & !127` **before** `<think>` decode gives `95–99%` reuse across multi-turn tool loops and `/tree` branches.
   - Unseen custom `<tools> + leading system` prefixes (`AGENTS.md`, extra MCP tools) automatically promote a global `auto-sys` anchor at `c_sys = user_anchor_tokens & !127`, while private user/tool turns stay isolated per `prompt_cache_key` (scoped by API key/user).

6. **Manus `"Mask, Don't Remove"` (`allowed_tools`) & Anthropic `cache_control`**:
   - **`allowed_tools`**: `AllowedToolsAutomaton` (`crates/evon-sampler/src/tool_mask.rs`) constrains both native Qwen4 XML (`<function=NAME>`) and Hermes JSON (`{"name": "NAME"}`) tool emissions outside `<think>...</think>` at decode time (`0 ms` re-warm verified via unit/contract tests; live `eval_evonwork_lts_issues` `mask-46` ran a negative `reasoning_effort="off"` smoke check with `cached_tokens=0`; warm `effort="low"` subset-switch check queued in `v0.1.42`).
   - **`cache_control: {"type": "ephemeral"}`**: Accepts up to `4` explicit cache breakpoints per request; stripped inside `canonical_tool_json` before template rendering so token sequences remain bit-identical (`diff_bits == 0`).

7. **Sandboxed `.rhai`-Subset Prompt Normalizer (`crates/evon-server/src/ttft_script.rs`)**:
   - Zero-dependency pure-Rust AST interpreter (`50,000` ops cap, `1 MiB` string cap, `64 KiB` source cap, zero I/O, zero env/net/unsafe) strips volatile timestamps/UUIDs before hashing and prefilling. HTTP registration of `normalizer_rhai` requires `--admin-key`.

8. **Bare-Metal Per-Chip Specialization (`ChipProfile`)**:
   - Phase 1 targets strictly two physical Apple Silicon specs with zero generic fallback overhead: **`M2Max38c`** (`38` GPU cores, `48 MiB` SLC, `96 GiB` UMA) and **`M1Pro14c`** (`14` GPU cores, `12 MiB` SLC, `16 GiB` physical RAM), overridable via `EVON_CHIP_PROFILE=m2max|m1pro` for controlled A/B benchmarking (`diff_bits == 0`).

## Phase-1 Built-In Adapters (`15` Embedded Cartridges)

Embedded verbatim (sanitized, zero local machine paths, **`15` total embedded cartridges**) in `crates/evon-server/data/phase1_cartridges.json` and `crates/evon-server/data/evonwork_work_standard_40.json`:

| Adapter ID | Harness | Cartridges |
| --- | --- | --- |
| `pi-agent` | `@earendil-works/pi-coding-agent` | `pi-agent-off`, `pi-agent-low` (`open_last_message: true`, 4 tools), plus runtime `pi-agent-local-off` / `pi-agent-local-low` via `EVON_PI_PACKAGE_DIR` or `PATH` `<docs>` discovery |
| `deepseek-harness` | Standalone `dsh` runtime | `dsh-tools23-low` (tools-only base), `dsh-23t-low`, `dsh-23t-off` (23 tools), `dsh-23t-session-low` (static `<system-reminder>` prefix), `dsh-core7-low` |
| `evonwork` | `EvonWork` `Work` (`EvonBot` + `BotGateway`) | **`11` configured cartridges** (`evonwork-desktop-standard-40-low` matching exact `work-standard.json@3c0dae9` SHA-256 `c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315`, `evonwork-desktop-standard-40-session-low`, `evonwork-tools23-low`, `evonwork-standard-low`, `evonwork-standard-session-low`, `evonwork-essentials-low`, `evonwork-chat-off`, `evonwork-mixed-plugins-tools-low` (33t), `evonwork-browser-focus-low` (14t), `evonwork-computer-focus-low` (7t), `evonwork-essentials-plugins-tools-low` (14t)) |

## Open 3-Layer Extension Points

1. **Layer 1 — Rust Adapter Trait & Declarative Manifest**: Implement `evon_server::AgentFrameworkAdapter` via `TtftFramework::register(...)`, pass repeatable `--ttft-config <path.json>` (`EVON_TTFT_CONFIG`), or point `--ttft-pack-dir <dir>` at drop-in pack manifests (`--ttft-builtin-cartridges` toggles embedded presets).
2. **Layer 2 — Hot-Pluggable HTTP Pack Registry (`evonwork-ttft-packs-v1`)**:
   - `GET /v1/ttft/packs` — list installed packs, `L0`/`L1` SHA-256 digests, active Oracle zone, and generation.
   - `PUT /v1/ttft/packs/{id}` — atomically register, update, or replace a pack (`mode: "sync"` `200` / `mode: "background"` `202` preemptible; SHA-256 unchanged skips work; old generation demotes to `SGA_RECYCLE` for `< 1 ms` rollback).
   - `DELETE /v1/ttft/packs/{id}` — demote/remove a pack (tenant-forced scope for `KeyRole::User`; `scope="public"` rejects host home paths).
3. **Layer 3 — Runtime Normalizer Scripts & Request Controls**:
   - Pure-Rust sandboxed `.rhai` normalizer hooks (`normalizer_rhai`, `--admin-key` gated over HTTP).
   - Per-request `cache_control: {"type": "ephemeral"}` (`<= 4` breakpoints) and `allowed_tools` subset masking.
4. **Live Introspection & Control Endpoints**:
   - `POST /v1/ttft/warmup` — compile and pin a dynamic workspace or MCP prefix cartridge at runtime.
   - `GET /v1/ttft/status` — inspect registered adapters, `cartridge_ids`, **`cartridge_fixture_sha256`**, NVMe entry count, disk usage, `startup_warmup_ms`, and cache hit counters.
   - `GET /nano/diagnostics` — live Metal, KV, prefix, `sga_tiers`, and concurrency diagnostics (`evonwork-diagnostics-v1`, `#41`). Returns a cached `RwLock` snapshot immediately (`< 0.1 ms` server-side) whenever `active_generating_slots > 0`, keeping `10 Hz` polling overhead **`<= 1.0%`**.
   - `GET /v1/policy` — authenticated effective cache policy & supported Metal memory controls (`evonwork-policy-v1`, `#43`). Pre-allocation validation rejects unsupported multi-slot/hot-RAM/low-SSD configs with exit code `2` and structured JSON before touching cache dir or Metal.
   - `GET /v1/execution-plans?workload=` — authenticated hardware/weights/workload-keyed execution plans (`evonwork-plans-v1`, `#44`).

## Multi-Slot Warmup & Tenant Isolation (`#42`)

- `engine.warmup_prefixes(...)` is enabled for **`max_slots >= 1`**, keeping startup cartridges warm in both single-slot and multi-slot (`2`/`4`-slot) modes.
- Private unscoped prefix snapshots are eliminated; paged NVMe LCP restores use `restore_paged_slot_lcp_nvme(slot_id, &ids, cache_scope.as_deref())` so distinct tenants never share private prefix state while preserving warm TTFT reuse.
- Successive completions emit globally distinct `chatcmpl-evon-{worker8}_{seq}` and `call_evon_{worker8}_{seq}_{idx}` IDs (`#45`) across both streaming and non-streaming responses without perturbing prompt tokens or warm prefix reuse.

## CLI Configuration

| Flag | Env Var | Default |
| --- | --- | --- |
| `--ttft-presets` | `EVON_TTFT_PRESETS` | `pi-agent,deepseek-harness,evonwork` |
| `--ttft-builtin-cartridges` | _(CLI flag)_ | `true` |
| `--ttft-config` | `EVON_TTFT_CONFIG` | _(none; repeatable)_ |
| `--ttft-pack-dir` | `EVON_TTFT_PACK_DIR` | _(none)_ |
| `--no-ttft-warmup` | `EVON_NO_TTFT_WARMUP` | `false` |
| `--ttft-cache-dir` | `EVON_TTFT_CACHE_DIR` | `$HOME/.cache/evonmaxinfer/ttft_v2` |
| `--ttft-ssd-gb` | `EVON_TTFT_SSD_GB` | `20.0` |
| `--ttft-hot-mib` | _(CLI flag)_ | `0` (`1..=1024` opt-in on `>= 24 GiB`) |
| `--metal-limit-mib` | _(CLI flag)_ | `0` (auto) |
| `--execution-plan` | _(CLI flag)_ | `auto` |

## Future Tier-2 Reserve (Last-Resort Model Co-Design)

If unseen zero-cache framework prompts ever exceed interactive TTFT budgets even after inference-side NVMe prefix caching, **post-training / prompt baking / context distillation** (internalizing mainstream agent tool protocols directly into model weights, analogous to `qwenfs`) is tracked in the out-of-repo RSI ledger as `PRIOR-TTFT-HARNESS-DISTILL`. This path is explicitly deferred until authorized.
