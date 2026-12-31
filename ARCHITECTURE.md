# Architecture & Design Records (`evonmaxinfer`)

## 1. Design Goal & Phase-1 Dual-Host Invariants

`evonmaxinfer` is a pure **Rust + bare-metal Apple Metal 3.2/4** local inference engine and OpenAI-compatible HTTP server (`evonmaxinfer-server`) for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — `30L` DeltaNet GDN + `10L` QSA sparse attention + `40L` 256-expert top-8 MoE (`IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`) + `blk.40` `Q4_K` MTP + `output.weight` `Q5_K`.

Phase 1 specializes strictly for two physical Apple Silicon targets (zero generic fallback overhead):

| Target | Profile | GPU Cores / RAM | Measured DRAM Ceiling | Context Budget |
| :--- | :--- | :--- | :--- | :--- |
| **Apple M2 Max** | `ChipProfile::M2Max38c` | `38c`, `96 GiB` UMA, Metal 3.2 | `346.48 GB/s` | `82,944` tokens (single & 4-slot) |
| **Apple M1 Pro** | `ChipProfile::M1Pro14c` | `14c`, `16 GiB` UMA, Metal 4 | `180.58–181.87 GB/s` | `82,944` single-slot / `41,600` 4-slot |

Hard invariants enforced across both hosts:
- **Active Core**: `<= 12.0 GiB` (`active_shard + ri_phys_footprint`)
- **Swap Delta**: `0.00 MB` across all 6 acceptance suites
- **Kernel Rewrite Correctness**: `diff_bits == 0` vs verified baseline, `12/12` E2E greedy parity, `12/12` `pi-agent` eval, `4/4 + 3/3 + 4/4` concurrent parity with `0` starvation and bit-exact CoW
- **Turn-1 Cold-Session Agent TTFT**: `< 2,000 ms` via `EvonTtftFramework` + `EVONSNAP` v2 NVMe prefix pool
- **Coding Preset**: `presence_penalty == 0.0`
- **Frozen Integration Contract**: `evonwork-v1` (established at immutable tag `v0.1.23-lts`, active LTS branch `lts/v0.1.41` / tag `v0.1.41-lts`, guarded by `crates/evon-server/tests/lts_evonwork_contract.rs` `7/7`)
- **True-Cold 32K Guardrails**: `<= 44.0 s` Apple M2 Max (quiet-host `v0.1.38`: `35.108 / 37.272 s`; `v0.1.40` `AB/BA` same-env control vs `v0.1.39`: `+0.449%`), `<= 86.0 s` Apple M1 Pro (`80.847 / 81.493 s` on `v0.1.40`)

## 2. System Topology

```mermaid
flowchart LR
    Client["pi-agent / deepseek-harness /\nEvonWork / OpenAI SDK"] -->|OpenAI HTTP + SSE| Server["evon-server\n(axum + 2:1 priority queue +\nevk_ SHA-256 auth + evonwork-v1)"]
    Server --> TTFT["EvonTtftFramework\n(cartridges + auto-sys anchors +\n/v1/ttft/warmup & /status)"]
    Server --> Guard["evon-sampler\n(8-gram think loop-stop +\nToolCallCircuitBreaker +\npresence_penalty=0.0)"]
    Server --> Metrics["/metrics\n(proc_pid_rusage 12 GiB gate)"]
    Server --> Engine["NativeMetalBackend\n(Qwen4NativeEngine)"]
    Engine --> Metal["evon-metal (8 .metal shaders)\nM2Max38c & M1Pro14c\nGDN + QSA + 5N/5O/5P MoE + blk.40 MTP"]
    Engine --> Kv["evon-kv\n(HyperHadamard-256 Q4_0 +\nPagedKvPool CoW + EVONSNAP v2 F_NOCACHE)"]
    Engine --> Gguf["evon-gguf\n(multi-view zero-copy Shard 1 +\n64 MiB LRU pread Shard 2 PLE)"]
    Sidecar["Optional SidecarBackend\n(HTTP proxy)"] -.-> Server
```

## 3. Architecture Decision Records (ADRs)

### ADR-001: Multi-View Zero-Copy Shard 1 (`mmap`) & Bounded Shard 2 PLE (`64 MiB` LRU `pread`)
- **Problem**: Shard 2 (`10.73 GiB` n-gram Engram/PLE table) exceeds `16 GB` physical RAM if memory-mapped eagerly. On Apple M1 Pro `16 GiB`, `MTLDevice.maxBufferLength` is `8.880 GiB`, smaller than Shard 1 (`9.435 GiB`).
- **Decision**: Expose Shard 1 through `ShardWeights` + `WeightSource` (`1` zero-copy view on `96 GiB` M2 Max; `2` overlapping zero-copy views with `384 MiB` overlap on `16 GiB` M1 Pro), and stream Shard 2 PLE rows (`10.729 GiB`, `dims=(128, 160003584)`, `dtype=IQ4_NL(20)`, `row_bytes=72 B`) strictly via positional `read_at` (`pread`) behind a bounded `64 MiB` `O(1)` flat-slab intrusive doubly-linked-list LRU + `HashMap<u32, u32>` (`crates/evon-gguf/src/ple.rs`, `v0.1.35` / `FRN-049`). Capped at `HASHBROWN_1M_SAFE_CAP = 917_504` rows to avoid `hashbrown`'s `7/8` doubling cliff (`-20.77` to `-43.12 MiB` heap, `1,130x–1,187x` full-cache hit speedup). Batch sites (`prefill_chunks_range`, `step_multislot`, MTP verify loop) prefetch unique cold misses with `QD=8` parallel `pread` (`misses >= 8`, deterministic sequential-order LRU commit preserving exact eviction order & `diff_bits == 0`). `F_NOCACHE` stays OFF in production so XNU UBC serves free warm cross-process hits.

### ADR-002: `HyperHadamard-256` KV Rotation Before `Q4_0` Quantization
- **Problem**: Unrotated `Q4_0` KV cache degrades long-context precision (`top1 = 0.95`, `KLD = 0.101`, exact recall fails at 64K).
- **Decision**: Apply deterministic Rademacher-signed normalized Walsh-Hadamard-256 rotation (`0x9e3779b1`/`0x85ebca6b`/`0xc2b2ae35`) on Q/K/V before `Q4_0` storage and fuse its inverse with output sigmoid gating (`HADG` / vectorized `tpg=64` split-KV reduce).

### ADR-003: Parallel Radix Top-512 QSA `SelectionVector` & Bank-Conflict-Free MMA
- **Problem**: Dense `[n_kv, n_tokens]` F16 masks waste `~128 MiB` per QSA prefill batch at 64K; unpadded SRAM layouts trigger 4-way write bank conflicts on Apple's 32-bank × 4 B threadgroup memory.
- **Decision**: Emit compact `I32` selection vectors (`crates/evon-metal/shaders/qsa_selvec.metal`, `evon_qsa_ple.metal`) with 32-TG parallel top-512 selection. In `5R` indexer scoring (`kernel_evon_qsa_idx_score_k128_5r_t`), pad column-major keys to `tg_k[128][17]` (`gcd(17, 32) = 1`, `max_tg=1024`). In `5Q` attention (`kernel_evon_qsa_gqa_q4_0_5q_t`), lay out Phase-1 `my_kv[32][9]` (`stride=9`, non-transposed `simdgroup_load`, `4-way -> 2-way` write conflicts) and Phase-3 `my_kv[8][35]` scalar writes (`v0.1.26`: `-128 B` SRAM, `14,432 -> 14,304 B`, `-7.37%` M2 Max / `-7.40%` M1 Pro, `diff_bits == 0`). Vectorize `kernel_evon_qsa_gqa_reduce_batch` to `tpg=64` `float4` register-direct inverse Hadamard (`1,024 B` SRAM, `1` barrier).

### ADR-004: Bare-Metal Per-Chip Specialization (`ChipProfile::{M2Max38c, M1Pro14c}`) & `5N/5O/5P` MoE
- **Decision**: Drop generic fallback profiles (`GenericAppleGpu` removed in `v0.1.17`) and specialize dispatch thresholds directly per silicon profile (overridable via `EVON_CHIP_PROFILE=m2max|m1pro` for controlled A/B tests).
- **MoE Routing**: Use presorted `5N/5O/5P` `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS` kernels starting at `moe_5np_min_n_tok(M2Max38c) = 10` and `moe_5np_min_n_tok(M1Pro14c) = 4` (`v0.1.22`), cutting `B=8` `moe_gu` latency on M1 Pro by `12.3%` with `0` new PSOs and `diff_bits == 0`.

### ADR-005: Native 16-bit `ushort4` `Q4_K`/`Q5_K` & Zero-SRAM `blk.40` MTP MoE
- **Decision**: Upgrade narrow-M `Q5_K` (`b1`/`b2`/`b3`/`frspec`) and `Q4_K` (`b2`/`b6`) kernels in place to native 16-bit `ushort4` loads with single-block `pos/neg` FMA alignment and live-range decompression (`diff_bits == 0` across `B=1` vs `B=2/3/4`). Replace `blk.40` `Q4_K` MTP MoE with dedicated zero-SRAM `ushort4` `gate_up` (`max_tg=768`) and `256 B` SRAM half-warp-16 `down_merge` (`max_tg=832`, `3.00x` M2 Max / `4.24x` M1 Pro).

### ADR-006: Grafted `blk.40` MTP + `SAM` + `FR-Spec` & Async FIFO Rollback
- **Decision**: Pair the built-in `blk.40` `Q4_K` MTP head with adaptive draft width (`85.8%` acceptance on `eval_pi_agent_native`: `730/851`). Issue rollback blits asynchronously on the serial `MTLCommandQueue` without blocking before independent `blk.40` encoding, validating completion on the next CB wait and draining `pending_rb` unconditionally on every exit path before propagating primary errors.

### ADR-007: Paged-KV Copy-on-Write (`PAGE_TOKENS=64`) & Starvation-Free Continuous Batching
- **Decision**: Manage QSA/MTP KV caches in `PAGE_TOKENS = 64` blocks (`crates/evon-kv/src/paged.rs`, `PagedKvGpuPool`). Shared system prefixes reuse refcounted pages and fork bit-exactly on write (`cow_bit_exact_all_10_qsa == true`). `ContinuousBatchScheduler` interleaves prefill chunks with active decode slots so decode suffers `0` starvation steps (`M2 Max 1.69x–1.76x` / `M1 Pro 1.70x` aggregate decode speedup).

### ADR-008: `EvonTtftFramework` & `EVONSNAP` v2 `F_NOCACHE` Streaming Pool
- **Format (`crates/evon-kv/src/snapshot.rs`)**: `EVONSNAP` v2 (`SNAPSHOT_VERSION_V2`) stores checkpoints on `BATCH_MAX = 128` token boundaries (`v0.1.30`; `PAGE_TOKENS = 64` remains the underlying paged KV alignment, and pre-existing odd-64 `.evonsnap` files are filtered out at LCP lookup for `db == 0` phase parity), storing fixed recurrent state (`CHECKPOINT_FIXED_STATE_BYTES = 66,213,888 B`: 30L DeltaNet `ssm_state`, `conv`, `ple_conv`, QSA `idx_k_ring`, `h_prev`, `blk.40` MTP `idx_k_ring`) plus variable QSA/MTP KV, protected by `0o700` dir / `0o600` temp file, symlink rejection, `32 B` compatibility fingerprint, `CRC32`, and atomic rename.
- **16 GB Safety**: On macOS, streams checkpoints with `fcntl(F_NOCACHE, 1)` to bypass Unified Buffer Cache bloat, eliminating `~330 MiB` swap spikes on `16 GiB` M1 Pro (`swap_delta == 0.00 MB`).
- **Warmup & Adapters**: Eagerly pre-compiles `pi-agent`, `deepseek-harness`, `evonwork`, and `--ttft-config` cartridges at boot (`< 2,000 ms` Turn-1 TTFT) plus runtime `POST /v1/ttft/warmup` and automatic `auto-sys` anchor promotion. See [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md).

### ADR-009: Anti-Overthinking & Agent Guardrails (Never Use Global `presence_penalty`)
- **Decision**: Lock `presence_penalty = 0.0` in `CodingAgentSamplingPreset`, enforce reasoning budgets plus an in-`<think>` 8-gram repetition loop early-exit (`ReasoningBudgetSampler`), and break identical tool-call loops with `ToolCallCircuitBreaker`.

### ADR-010: Native Tool Calling, Multimodal Preservation, `2:1` Priority Queue & `evk_` Auth
- **Tool Calling & Multimodal**: Preserve full OpenAI `tools`, `tool_choice`, `parallel_tool_calls`, `tool_calls`, `tool_call_id`, `reasoning_content`, SSE `delta.tool_calls`, Qwen4 XML/Hermes JSON parsing (`parse_qwen_tool_calls`), and multimodal `MessageContent::Parts` (`image_url`, `input_audio`, `video_url`, `--mmproj`).
- **Queue (`crates/evon-server/src/queue.rs`)**: Bounded admission (`429 queue_full` + `Retry-After: 1`, `503 queue_timeout`), `2:1` priority fast-lane for `role == "tool"` follow-ups, RAII SSE disconnect permit guards, and graceful `Ctrl-C`/`SIGTERM` drain.
- **Auth (`crates/evon-server/src/auth.rs`)**: `evk_` 256-bit CSPRNG keys stored as pure-Rust SHA-256 digests (`0o600` atomic rename), constant-time comparison (`subtle`), fail-closed `/admin/*`, per-key RPM & `max_inflight`, and tenant-scoped `prompt_cache_key`.

### ADR-011: Frozen `evonwork-v1` LTS Integration Contract & `v0.1.37-lts` Stabilization
- **Decision**: Immutable tags `v0.1.23-lts`, `v0.1.24-lts` (`lts/v0.1.24`), `v0.1.25-lts` (`lts/v0.1.25`), and **`v0.1.37-lts` (`lts/v0.1.37`)** freeze the external `evonwork-v1` contract across subsequent `v0.1.x` releases: CLI flags (`--print-config-json`, `--print-weights-manifest`, `--verify-weights-sha256`), `GET /health` additive metadata (`version`, `lts`, `release_channel`, `contract_version`, `structured_output`, `weights_manifest`, `request_provenance`), `GET /v1/weights/manifest`, opt-in authenticated `GET /v1/requests/{id}/provenance` (`X-Evon-Diagnostics: 1`, `X-Evon-Decode-Mode: target_only | auto`), `POST /v1/chat/completions` streaming SSE with strict `json_object`/`json_schema` constrained decoding and independent verification, `1:1` stream/non-stream tool-call parity (`finalize_non_streaming_tool_output`), `parallel_tool_calls == false` enforcement, `prompt_cache_key` tenant isolation, `GET /v1/ttft/status` (`configured_cartridges = 9` for `evonwork`, `startup_warmup_ms`), `POST /v1/ttft/warmup`, and graceful `SIGTERM` drain. Enforced by `crates/evon-server/tests/lts_evonwork_contract.rs` (`5/5`).
- **Metal PSO Inventory (`v0.1.39` / `v0.1.40-lts`)**: **`237` live PSOs** (`Batch=100, Moe=59, QsaPle=56, Mega=11, Persistent=3, Context=8`, zero `.metal` changes in `v0.1.40-lts`).

### ADR-012: `v0.1.40-lts` Observability (`<= 1%`), Multi-Slot Isolation, Policy/Plan Schemas & BFCL Provenance (`#38, #39, #41..#45`)
- **Live Diagnostics (`#41`, `evonwork-diagnostics-v1`)**: `GET /nano/diagnostics` reads a cached `RwLock` `LiveEngineDiagnostics` snapshot immediately (`0` calls inside single-slot decode; multi-slot updates throttled to boundaries or `<= 4 Hz`), preserving `<= 1.0%` `10 Hz` ABBA polling overhead (M2 Max 1-slot `-0.906%`, 4-slot `-0.870%`; M1 Pro 1-slot `+0.165%`).
- **Multi-Slot Warmup & Tenant Isolation (`#42`)**: Enabled `warmup_prefixes` for `max_slots >= 1` and eliminated unscoped private snapshots via `restore_paged_slot_lcp_nvme(slot_id, &ids, cache_scope.as_deref())`.
- **Policy & Execution Plans (`#43`, `#44`)**: `crates/evon-server/src/policy.rs` adds authenticated `GET /v1/policy` (`evonwork-policy-v1`, pre-allocation `rc=2` JSON rejection before Metal/cache init) and `GET /v1/execution-plans?workload=` (`evonwork-plans-v1`, `recommendation_key`, safe fallback).
- **BFCL V4 Provenance & Distinct Tool IDs (`#39`, `#45`)**: Policy v4.5b + formal OpenAPI required-numeric provenance verifier (`verify_required_numeric_grounding`, zero dataset rules) achieves **`188/200` `multiple` + `30/30` `irrelevance` + `5/5` stream/non-stream parity** identically on both Macs; `COMPLETION_SEQ` + `worker_id[..8]` guarantees unique `chatcmpl-evon-*` / `call_evon_*` IDs across completions with `100%` warm prefix reuse.
- **Barrier Hygiene (`WATCH-4`)**: `crates/evon-metal/src/batch.rs:4818` passes `&[&batch.res_hc, h_in.0]` explicitly.

### ADR-013: HiRadix + Oracle 4-Zone `SGA / PGA` Prefix Engine, 3-Layer Pluggable TTFT Packs & Issue `#46`
- **Problem (`#46`)**: EvonWork Desktop Standard shipped 40 tools (`work-standard.json@3c0dae9`), while `v0.1.40-lts` still warmed 23/33-tool presets, causing Turn-1 cache misses on fresh sessions. In addition, daemon restarts discarded in-memory radix topology, system-prompt edits invalidated entire tool-schema prefixes, and clients had no hot-pluggable pack registry, `cache_control` breakpoint control, or zero-rewarm tool-subset masking.
- **Decision (`v0.1.41-lts`, zero `.metal` edits, zero new external crates)**:
  - **HiRadix + Oracle 4-Zone `SGA / PGA` (`crates/evon-kv/src/radix.rs`)**: `HiRadixTree` indexes 128-token checkpoints (`& !127`) with exact `DivergenceDiag` headers (`x-evon-ttft-tier`, `x-evon-ttft-diverged-at`, `x-evon-ttft-nearest-pack`). Oracle 4-zone eviction order is strictly `PGA` non-anchors -> `PGA` anchors -> `SGA_RECYCLE` -> `SGA_DEFAULT` (Marconi FLOP-per-byte utility `marconi_utility_score`); `SGA_KEEP` is never evicted. `SgaRadixManifest` atomically persists metadata (`0o600` `sga_radix_manifest.json`) across daemon restarts.
  - **Bounded L2 Hot-RAM (`HotRamSgaCache`)**: Default `0 B` on single-slot and `< 24 GiB` hosts (`16 GiB` M1 Pro rejects `--ttft-hot-mib > 0` pre-allocation with `rc=2`); `--ttft-hot-mib 1..=1024` is opt-in on `>= 24 GiB` hosts.
  - **Exact 40-Tool Cartridge Promotion (`#46`)**: Embedded `crates/evon-server/data/evonwork_work_standard_40.json` (`SHA-256 = c2b1c03154275d67803be56839ceef7c66c7bea05b25fe9cf30d8065e1111315`, `evonwork-desktop-standard-40-low` + `evonwork-desktop-standard-40-session-low`; `15` total embedded cartridges, `11` configured for `evonwork`). Drift is blocked by unit test `evonwork_desktop_standard_40_fixture_sha256_and_render_parity` and live `cartridge_fixture_sha256` exposure on `GET /v1/ttft/status`.
  - **3-Layer Pluggable TTFT (`evonwork-ttft-packs-v1`)**: `crates/evon-server/src/ttft_packs.rs` adds `GET/PUT/DELETE /v1/ttft/packs[/{id}]` with automatic `L0` (`<tools>`) / `L1` (`system`) split, `mode: "sync"` (`200`) / `mode: "background"` (`202` 128-token chunk-preemptible `warmup_prefix_preemptible`), SHA-256 skip, and `< 1 ms` `SGA_RECYCLE -> SGA_KEEP` rollback.
  - **Manus `"Mask, Don't Remove"` (`allowed_tools`) & Anthropic `cache_control`**: `AllowedToolsAutomaton` (`crates/evon-sampler/src/tool_mask.rs`) masks both XML `<function=NAME>` and Hermes JSON `{"name": "NAME"}` outside `<think>...</think>` at decode time (unit/contract verified `0 ms` prefix invariance; live `mask-46` exercised a negative `reasoning_effort="off"` smoke check); `cache_control` (`<= 4` breakpoints) is stripped before `canonical_tool_json` (`diff_bits == 0`).
  - **Zero-I/O `.rhai` Normalizer Sandbox (`crates/evon-server/src/ttft_script.rs`)**: Pure-Rust AST interpreter (`50,000` ops, `1 MiB` strings, `64 KiB` source, zero I/O/env/net/unsafe); HTTP registration gated by `--admin-key`; `scope="public"` rejects home paths; `KeyRole::User` is tenant-scoped.
  - **`WATCH-B1-03` Fix**: `native_backend.rs` checks `!says_default` when `"no default"`/`"without default"` appears in schema descriptions (`Policy v4.5b`).
