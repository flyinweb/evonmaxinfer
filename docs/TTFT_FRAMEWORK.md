# `EvonTtftFramework` — Open `< 2 s` Cold-Session TTFT Acceleration Framework

`EvonTtftFramework` eliminates the 15–40 s+ first-turn stall when opening a brand-new session inside mainstream coding agent harnesses while strictly respecting the **16 GB Apple Silicon physical memory ceiling** (`Active Core <= 12.0 GiB`, `Swap Delta == 0.00 MB`) and maintaining **bit-exact parity (`diff_bits == 0`)** vs cold uncached prefill. Its `GET /v1/ttft/status` and `POST /v1/ttft/warmup` HTTP endpoints are frozen as part of the `evonwork-v1` LTS contract (`v0.1.23-lts`, current LTS branch `lts/v0.1.40` / `v0.1.40-lts`).

## Architecture Overview

1. **Eager Server-Boot Cartridge Pre-Compilation**:
   - Before binding its HTTP listener, `evonmaxinfer-server` runs `engine.warmup_prefixes(...)` over registered startup cartridges (`pi-agent`, `deepseek-harness`, `evonwork`, plus any custom `--ttft-config` cartridges).
   - Server startup takes longer on first-ever boot; warm restarts perform only a header-only index scan (`< 25 ms`).
   - Subsequent **brand-new interactive sessions** hit the pre-compiled NVMe prefix on Turn 1 and process only the uncached user tail (`~100–250` tokens), achieving **`< 2,000 ms` Turn-1 TTFT**.

2. **`20 GiB` NVMe Streaming `EVONSNAP` v2 Pool (`< 4 MiB` RAM Index)**:
   - Persistent hybrid state (`CHECKPOINT_FIXED_STATE_BYTES = 66,213,888 B`: 30L DeltaNet `ssm_state`, `conv`, `ple_conv`, QSA `idx_k_ring`, `h_prev`, and `blk.40` MTP `idx_k_ring`) plus variable QSA/MTP KV caches stream directly between NVMe SSD files and Metal `StorageModeShared` UMA buffers with zero large heap spikes.
   - Hardened format: `0o700` directory creation, `0o600` temp file creation from birth, symlink rejection, pre-allocation size validation, CRC32 checksum verification (auto-rollback + purge on failure), and a 32-byte model/tokenizer/quant/kv_mode compatibility fingerprint.
   - Default disk quota is `20 GiB` (`--ttft-ssd-gb 20`), with LRU eviction of unpinned entries when full; pinned startup cartridges remain resident.

3. **`128`-Token (`BATCH_MAX = 128`) Chunk-Phase Law (`diff_bits == 0`)**:
   - All `EVONSNAP` v2 checkpoints align strictly to multiples of `128` (`BATCH_MAX = 128`; `PAGE_TOKENS = 64` remains the underlying paged-KV block alignment, and pre-existing odd-64 snapshots are filtered at LCP lookup), ensuring resumed prefill runs the exact same chunk boundaries and kernels as cold prefill.
   - At boundary `C`, `mtp_pos == C - 1`; `mtp_state.idx_k_pooled`, the 3 unpooled raw tail keys in `mtp_state.idx_k_ring`, and `h_target[C - 1]` are saved and restored atomically.

4. **Pre-`<think>` Multi-Turn Checkpoint & Auto-Cartridge Promotion**:
   - Clients strip prior `<think>...</think>` traces on Turn 2..N. Capturing checkpoints at `c_end = (tokens.len() - 1) & !127` **before** `<think>` decode gives `95–99%` reuse across multi-turn tool loops and `/tree` branches.
   - Unseen custom `<tools> + leading system` prefixes (`AGENTS.md`, extra MCP tools) automatically promote a global `auto-sys` anchor at `c_sys = user_anchor_tokens & !127`, while private user/tool turns stay isolated per `prompt_cache_key` (scoped by API key/user).

5. **Bare-Metal Per-Chip Specialization (`ChipProfile`)**:
   - Phase 1 targets strictly two physical Apple Silicon specs with zero generic fallback overhead: **`M2Max38c`** (`38` GPU cores, `48 MiB` SLC, `96 GiB` UMA) and **`M1Pro14c`** (`14` GPU cores, `12 MiB` SLC, `16 GiB` physical RAM), overridable via `EVON_CHIP_PROFILE=m2max|m1pro` for controlled A/B benchmarking (`diff_bits == 0`).

## Phase-1 Built-In Adapters

Embedded verbatim (sanitized, zero local machine paths, `14` total embedded cartridges) in `crates/evon-server/data/phase1_cartridges.json`:

| Adapter ID | Harness | Cartridges |
| --- | --- | --- |
| `pi-agent` | `@earendil-works/pi-coding-agent` | `pi-agent-off`, `pi-agent-low` (`open_last_message: true`, 4 tools), plus runtime `pi-agent-local-off` / `pi-agent-local-low` via `EVON_PI_PACKAGE_DIR` or `PATH` `<docs>` discovery |
| `deepseek-harness` | Standalone `dsh` runtime | `dsh-tools23-low` (tools-only base), `dsh-23t-low`, `dsh-23t-off` (23 tools), `dsh-23t-session-low` (static `<system-reminder>` prefix), `dsh-core7-low` |
| `evonwork` | `EvonWork` `Work` (`EvonBot` + `BotGateway`) | `9` configured cartridges (`5` core + `4` browser/computer/mixed): `evonwork-tools23-low`, `evonwork-standard-low`, `evonwork-standard-session-low`, `evonwork-essentials-low`, `evonwork-chat-off`, `evonwork-mixed-plugins-tools-low` (33t), `evonwork-browser-focus-low` (14t), `evonwork-computer-focus-low` (7t), `evonwork-essentials-plugins-tools-low` (14t) |

## Open Extension Points

1. **Rust Adapter Trait**: Implement `evon_server::AgentFrameworkAdapter` and register via `TtftFramework::register(...)`.
2. **Declarative JSON Manifest**: Pass `--ttft-config <path.json>` (`EVON_TTFT_CONFIG`) defining custom `cartridges`.
3. **Live HTTP Warmup & Introspection**:
   - `POST /v1/ttft/warmup` — compile and pin a dynamic workspace or MCP prefix cartridge at runtime.
   - `GET /v1/ttft/status` — inspect registered adapters, NVMe entry count, disk usage, `startup_warmup_ms` (separated from runtime `/v1/ttft/warmup` calls), and cache hit counters.
   - `GET /nano/diagnostics` — live Metal, KV, prefix, and concurrency diagnostics (`evonwork-diagnostics-v1`, `#41`). Returns a cached `RwLock` snapshot immediately (`< 0.1 ms` server-side) whenever `active_generating_slots > 0` and throttles multi-slot updates to admission/completion boundaries or `<= 4 Hz`, keeping `10 Hz` polling overhead **`<= 1.0%`** (verified ABBA: M2 Max 1-slot `-0.906%`, 4-slot `-0.870%`; M1 Pro 1-slot `+0.165%`).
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
| `--ttft-config` | `EVON_TTFT_CONFIG` | _(none)_ |
| `--no-ttft-warmup` | `EVON_NO_TTFT_WARMUP` | `false` |
| `--ttft-cache-dir` | `EVON_TTFT_CACHE_DIR` | `$HOME/.cache/evonmaxinfer/ttft_v2` |
| `--ttft-ssd-gb` | `EVON_TTFT_SSD_GB` | `20.0` |
| `--ttft-hot-mib` | _(CLI flag)_ | `0` |
| `--metal-limit-mib` | _(CLI flag)_ | `0` (auto) |
| `--execution-plan` | _(CLI flag)_ | `auto` |

## Future Tier-2 Reserve (Last-Resort Model Co-Design)

If unseen zero-cache framework prompts ever exceed interactive TTFT budgets even after inference-side NVMe prefix caching, **post-training / prompt baking / context distillation** (internalizing mainstream agent tool protocols directly into model weights, analogous to `qwenfs`) is tracked in the out-of-repo RSI ledger as `PRIOR-TTFT-HARNESS-DISTILL`. This path is explicitly deferred until authorized.
