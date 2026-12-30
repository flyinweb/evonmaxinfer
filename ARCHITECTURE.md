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
- **Frozen Integration Contract**: `evonwork-v1` (established at immutable tag `v0.1.23-lts`, active LTS branch `lts/v0.1.25` / tag `v0.1.25-lts`, guarded by `crates/evon-server/tests/lts_evonwork_contract.rs`)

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

### ADR-011: Frozen `evonwork-v1` LTS Integration Contract & Additive `v0.1.25-lts` Capabilities
- **Decision**: Immutable tags `v0.1.23-lts`, `v0.1.24-lts`, and `v0.1.25-lts` (branch `lts/v0.1.25`) freeze the external `evonwork-v1` contract across subsequent `v0.1.x` releases: CLI flags (`--print-config-json`, `--print-weights-manifest`, `--verify-weights-sha256`), `GET /health` additive metadata (`version`, `lts`, `release_channel`, `contract_version`, `structured_output`, `weights_manifest`, `request_provenance`), `GET /v1/weights/manifest`, opt-in authenticated `GET /v1/requests/{id}/provenance` (`X-Evon-Diagnostics: 1`, `X-Evon-Decode-Mode: target_only | auto`), `POST /v1/chat/completions` streaming SSE with strict `json_object`/`json_schema` constrained decoding and independent verification, `prompt_cache_key` tenant isolation, `GET /v1/ttft/status` (`configured_cartridges = 9` for `evonwork`, `startup_warmup_ms`), `POST /v1/ttft/warmup`, and graceful `SIGTERM` drain. Enforced by `crates/evon-server/tests/lts_evonwork_contract.rs` (`5/5`).
- **Metal PSO Inventory (`v0.1.35`)**: Keeps **`200` live PSOs** unchanged from `v0.1.31`/`v0.1.33` (`Batch=81, Moe=45, QsaPle=52, Mega=11, Persistent=3, Context=8`, **`0` new PSOs, `0 B` extra GPU VRAM**). `v0.1.35` (`FRN-049`, `LAW-062`) upgrades `EngramPleCache` to `O(1)` flat-slab LRU (`917,504`-row `hashbrown 1M` bucket cap) + `QD=8` parallel deduplicated `pread` (`misses >= 8`, sequential LRU commit, `F_NOCACHE` OFF in production) and adds the `1`-LOC `flush_mtp_sync_chunks(BATCH_MAX - SNAP_MAX - 1)` guard at `engine.rs:3166`. Skipped `v0.1.34` (static `<think>` MTP width caps, `LAW-061`) was self-vetoed under warm-PLE AB/BA. Under `FRN-046` (`v0.1.33`, `PRIN-HARNESS-SPECIALIZE`), greedy constrained decoding (`json_schema`, `json_object`, `ban_tool_calls` with `temperature <= 0.0`) shares the unified `blk.40` MTP (`k=5`, `adaptive_mtp=true`) speculative verify loop with spaced/compact adaptive JSON FSM syntax drafting (`propose_canonical_literal_bytes`, `0.00 ms` GPU, exact deferred `blk.40` sync bounded to `BATCH_MAX - SNAP_MAX - 1`) and a zero-copy `logits_slot_slice` + `O(1)` GPU-argmax constrained fast path (`100% LAW-010` exact parity; `force_target_only` and `temperature > 0.0` remain strictly `target_only`). Naive prompt-lookup Dual SAM (`FRN-045`) was falsified (`LAW-060`) and pruned under `PRIN-OCCAM`; chunkwise WY FP32 GDN (`FRN-044`, `v0.1.32`) was self-vetoed under `LAW-010` (`LAW-059`). Under `LAW-057`, `hc_down Q8_0` specializes per chip (`M2Max38c`: `bt32` for `n_tok >= 65`, `dx_bt16` for `n_tok = 9..=64`; `M1Pro14c`: `bt32` for `n_tok >= 33`, `sk4_fused_b32` for `n_tok = 9..=32`). Retains `v0.1.30` `BATCH_MAX = 128` (`QSA_CHUNK_MAX = 64` wave chunking, `~21.6 MiB` saved, M2 Max 4-slot concurrent `11.805 <= 12.0 GiB`), 4-pass zero-atomic deterministic stable scatter (`48 KiB moe_grp`, `22,784 B` SRAM, `MMA_CMIN=6`, `CAP_5P=3`, `LAW-056`), 2D `uint2 tg` dense `b64` kernels, and strict `n_tok == BATCH_MAX` MoE MMA tail parity gating.
