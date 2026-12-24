# Architecture & Design Records (`evonmaxinfer`)

## 1. Design Goal

Run **Qwen4-35B-A3B** (`MemoryLake-Agent-IQ1`) locally on a **16 GB Apple Silicon MacBook** under a strict, enforced physical-memory ceiling for **`pi-agent` coding workloads**:

- **Active Core**: `<= 12.0 GiB` (`active_shard + ri_phys_footprint`)
- **Peak RSS**: `<= 11.5 GiB`
- **Swap Delta**: `0.0 MB`
- **Context Window**: `82,944` tokens (`64K` input + `16K` output headroom)
- **Correctness Gate**: `100%` greedy parity vs un-fused reference, `64K KLD <= 0.04`, `top1 = 1.0000`

## 2. System Topology

```mermaid
flowchart LR
    Client["pi-agent / IDE / CLI"] -->|OpenAI HTTP| Server["evon-server (axum)"]
    Server --> Guard["evon-sampler\n(8-gram think loop-stop +\nToolCallCircuitBreaker +\npresence_penalty=0.0)"]
    Server --> Metrics["/metrics\n(proc_pid_rusage 12 GiB gate)"]
    Server --> Backend{"InferenceBackend"}
    Backend -->|Production Bridge| Sidecar["Verified Metal Engine\n(Waves 0-9 Reference)"]
    Backend -->|Native Migration M1-M3| Metal["evon-metal + evon-kv + evon-gguf"]
    Metal --> Shards["Read-only GGUF Shards\n(9.44 GiB mmap + 10.73 GiB pread PLE)"]
    Metal --> Snap["EVONSNAP NVMe\n(<200 ms 64K restore)"]
```

## 3. Architecture Decision Records (ADRs)

### ADR-001: Split Active Shard (`mmap`) vs Engram/PLE Table (`64 MiB` LRU `pread`)
- **Problem**: Shard 2 (`10.73 GiB` n-gram Engram/PLE table) blows past 16 GB RAM if memory-mapped eagerly.
- **Decision**: Keep Shard 1 (`9.435 GiB`) mmap'd read-only and read Shard 2 rows strictly through positional `read_at` (`pread`) backed by a bounded `64 MiB` LRU heap cache (`crates/evon-gguf/src/ple.rs`).

### ADR-002: `HyperHadamard-256` KV Rotation Before `Q4_0` Quantization
- **Problem**: Unrotated `Q4_0` KV cache loses precision at 64K context (`top1 = 0.95`, `KLD = 0.101`, exact `saturating_sub` recall fails).
- **Decision**: Apply deterministic Rademacher-signed normalized Walsh-Hadamard-256 transform (`0x9e3779b1`/`0x85ebca6b`/`0xc2b2ae35`) on Q/K/V before `Q4_0` storage and fuse its inverse with output sigmoid gating (`HADG`). Restores `top1 = 1.0000`, cuts 64K KLD by ~4× (`0.024–0.026`).

### ADR-003: Velox-Style QSA `SelectionVector` Late Materialization
- **Problem**: Dense `[n_kv, n_tokens]` F16 attention masks allocate ~`128 MiB` per QSA prefill batch at 64K and waste DRAM bandwidth filling/scanning `-inf`.
- **Decision**: Emit a compact `I32` selection vector padded to 32 (`crates/evon-metal/shaders/qsa_selvec.metal`) and feed it directly into `evon_sparse_mma_q4_0_nobias`. Saves `~123 MiB` dirty RAM, accelerates 64K prefill, and improves KLD.

### ADR-004: Bit-Exact Decode Mega-Fusion (`EVHC`, `EVBA`) & Drop Non-Exact `EVSG`
- **Problem**: Single-token decode launches `~5,916` Metal nodes (~145 ops/layer), making decode launch/barrier-bound (~22% of M1 Max's 400 GB/s).
- **Decision**: Fuse `80×` HC `scale + silu(lo) + 2*sigmoid(inject)` (`EVHC`) and `30×` DeltaNet `sigmoid(beta) + softplus(alpha+dt)*a` (`EVBA`) with planar contiguous outputs — `parity = 192/192 (100.0%), dLP = 0.0`, boosting `target_only` decode `+1.01 t/s` (`41.80 -> 42.81 t/s`). Drop `EVSG` because it introduced a `nt=1024` logprob shift.

### ADR-005: Keep Metal Command Buffer Chunk Size at `256`
- **Finding**: Increasing `n_nodes_chunk` to `1024`/`4096` hurt decode (`40.9 -> 37.6 t/s`). Overlap of CPU encoding and GPU execution at `256` nodes/CB is critical.

### ADR-006: Anti-Overthinking & Agent Guardrails (Never Use Global `presence_penalty`)
- **Problem**: Qwen4-35B-A3B defaults to verbose circular `<think>` monologues and occasional byte-identical tool-call loops; global `--presence-penalty 1.5` drops multi-file coding accuracy by 15%–20%.
- **Decision**: Lock `presence_penalty = 0.0` in `CodingAgentSamplingPreset`, combine `--reasoning-effort low --reasoning-budget 1024 --no-reasoning-preserve` with an in-`<think>` 8-gram repetition loop early-exit (`ReasoningBudgetSampler`), and guard tool execution with `ToolCallCircuitBreaker`.

### ADR-007: `EVONSNAP` Versioned Binary Prefix Snapshots
- Format: `[8B "EVONSNAP"][u32 version=1][u64 n_tokens][u8 kv_hadamard][u64 payload_len][u32 crc32][payload]`.
- Persistence: Write temp file -> `sync_all()` -> atomic `rename`. Verified on read before loading.

### ADR-008: First-Class OpenAI Native Tool Calling & Preserved Multimodal Protocol
- **Tool Calling**: `evon-server` accepts and forwards full OpenAI `tools`, `tool_choice`, `parallel_tool_calls`, `tool_calls`, `tool_call_id`, `reasoning_content`, and SSE `delta.tool_calls` streams. Raw Qwen4 XML (`<function=...><parameter=...>`) or Hermes JSON `<tool_call>` blocks are parsed cleanly after stripping `<think>` (`evon_sampler::parse_qwen_tool_calls`), validated against JSON Schema, and guarded by a stateless history-based `ToolCallCircuitBreaker`.
- **Multimodal Preservation**: `Qwen4Config.multimodal` (`--mmproj` / `EVON_MMPROJ_PATH`), `MessageContent::Parts` (`text`, `image_url`, lossless `Other` for `input_audio`/`video_url`), and `evon_gguf::qwen4_ple_ngram_hashes_multimodal` ensure native Qwen4 multimodal capabilities are never dropped during text-agent optimization.

### ADR-009: Bounded Tool-Followup Priority Queue & Multi-Tenant SHA-256 API Keys
- **Admission & Concurrency (`crates/evon-server/src/queue.rs`)**: Mirrors `evoninfer`'s bounded admission gate (`max_concurrent + max_queue_depth`) with non-blocking `try_acquire_owned()` returning HTTP `429` (`code: "queue_full"`, `Retry-After: 1`) on saturation. Active agent tool-loop continuations (`role == "tool"`) get a **2:1 priority fast-lane** over ordinary turns without starving new prompts. Waiting requests enforce `--queue-timeout-ms` (`503 queue_timeout`).
- **Zero-Leak RAII Permits**: `ExecutionPermit` and per-key `KeySlotGuard` are moved inside a safe `Pin<Box<BodyDataStream>>` wrapper (`GuardedBodyStream`) for SSE streaming responses so early client disconnects immediately release both backend execution and per-key concurrency slots. Graceful shutdown (`Ctrl-C` / `SIGTERM`) closes admission while letting active work drain.
- **Multi-User / Multi-Key Auth (`crates/evon-server/src/auth.rs`)**: Generates `evk_<43 base64url>` secrets (256-bit OS CSPRNG entropy via `getrandom`), stores **SHA-256 digests only** (pure-Rust FIPS 180-4, zero plaintext at rest, Unix `0o600` atomic rename), compares digests in constant time (`subtle::ConstantTimeEq`), fails closed on `/admin/*` when `--admin-key` / `EVON_ADMIN_KEY` is unset, enforces per-key sliding-window `rpm_limit` and `max_inflight` quotas, tracks per-user/per-key usage, and tenant-scopes `prompt_cache_key` before forwarding.

## 4. Roadmap
- **M0 (Done)**: Waves 0–9 C++/Metal optimization, 64K KLD gate, 16-case `pi-agent` eval, 80K qualification.
- **M1 (In Progress)**: Native Metal `IQ1_S`/`IQ1_M`/`IQ2_XXS` MoE matvec & thin-dense matmul kernels + `MTLBinaryArchive` disk cache.
- **M2**: Full 40-layer native Rust+Metal graph (30L DeltaNet + 10L QSA + lazy Engram PLE) + native NVMe session pool.
- **M3**: Built-in `blk.40` MTP speculative decoding (`n_max=6, p_min=0.5`, `q4_0` draft KV) + streaming SSE.
- **M4**: Targeted post-training LoRA (frozen 20B Engram table / sparse indexers) guided by Wave 8 failure diagnostics.
