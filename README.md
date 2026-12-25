# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)

**Production Rust + Metal local inference engine for 16 GB Apple Silicon Macs**, built for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** and **`pi-agent` coding workloads** under a hard **12.0 GiB physical-memory budget, 0.0 MB swap, and 80K context (`64K` input + `16K` output)**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`experiments/manifest.json`](experiments/manifest.json)

## Verified Performance (Apple M1 Max, `-c 82944`, Hard `≤ 12.0 GiB / 0 Swap`)

| Metric | Baseline | Evolved (Waves 0–9) | Notes |
| :--- | ---: | ---: | :--- |
| **16K Target-Only Decode** | `41.16 t/s` | **`43.18 t/s`** (`~86.4 GB/s`, `26.9%` of `321.3 GB/s` ceiling) | `EVHC`+`EVBA`+`EVDN`+`EVFM`+`thin-dense`, `-140` dispatches/tok, `192/192` |
| **16K MTP Prefill (`n6_p5`)** | `406.89 t/s` | **`491.69–500.23 t/s`** | **`+20.8% ~ +22.9%`** (8:1 GQA `simdgroup` MMA QSA) |
| **80K T1 Cold 64K + Tool Call** | — | **`75.75 t/s` decode / `500.81 t/s` prefill** | `Active Core 10.915 GiB`, `tool_ok=True` |
| **80K T2 5-Turn `pi` Loop (64K→75K)** | — | **`76.5–82.47 t/s` decode** | `Active Core 11.028 GiB`, `final_edit_ok=True`, `0.0 MB` swap |
| **80K T3 (`65K + 16K` output)** | — | **`74.83 t/s` avg (`82.12 t/s` late)** | `Active Core 11.027 GiB`, `0.0 MB` swap |
| **64K NVMe Prefix Restore** | `121.35s` cold | **`0.176s` (`687.9×`)** | `636.23 MiB`, `96/96 (100%)` exact parity |
| **64K KLD vs `f16` KV (`20t`)** | `0.10113` (`sub=False`) | **`0.02377` tgt / `0.02562` MTP** | **`top1 = 1.0000`, `saturating_sub = True`** |
| **16-Case Complex `pi-agent` Eval** | — | **`14/16` (`bounded_think`) / `13/16`** `no_think` | `0` truncations, Wave 7d loop-stop verified live |
| **Native OpenAI Tool Calling E2E (`TC1–TC8`)** | — | **`8/8 (100%)`** through Rust `evonmaxinfer-server` | Parallel, multi-turn `tool_call_id`, `none`/forced, SSE, `bounded_think`, circuit breaker |
| **Native Multimodal Protocol** | — | **Preserved** (`image_url`, `input_audio`, `video_url`, `--mmproj`) | Lossless `MessageContent` parts + PLE `image_token_id` hashing |
| **Concurrency, Priority Queue & Multi-Key Auth** | — | **`6/6` live E2E** (real Qwen4-35B burst) | Bounded `429 queue_full` + `Retry-After`, 2:1 tool-followup fast-lane, `evk_` SHA-256 keys, per-key RPM/`max_inflight` |

Full scientific record & datasets: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json)

## Architecture

```mermaid
flowchart LR
    Client["pi-agent / IDE"] --> Server["evon-server (axum)"]
    Server --> Sampler["evon-sampler\n(8-gram loop-stop +\nToolCallCircuitBreaker)"]
    Server --> Metrics["/metrics (proc_pid_rusage)"]
    Server --> Backend["InferenceBackend"]
    Backend --> Metal["evon-metal\n(HyperHadamard-256, EVHC, EVBA, QSA SelectionVector)"]
    Backend --> Kv["evon-kv (Q4_0 + EVONSNAP CRC32)"]
    Backend --> Gguf["evon-gguf (mmap + 64 MiB LRU pread PLE)"]
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for ADRs and binary specifications.

## Workspace Crates

| Crate | Responsibility |
| :--- | :--- |
| [`evon-core`](crates/evon-core) | `Qwen4Config`, `MemoryBudget` (`≤ 12.0 GiB` guard), `DType`, `HyperHadamard256` & CPU reference ops |
| [`evon-gguf`](crates/evon-gguf) | Zero-copy `memmap2` GGUF v3 parser & bounded `64 MiB` LRU `pread` `EngramPleCache` |
| [`evon-metal`](crates/evon-metal) | Cross-platform Metal compute wrapper, embedded `.metal` shaders, live GPU parity tests (`< 1e-5`) |
| [`evon-kv`](crates/evon-kv) | `Q4_0` block packing w/ HyperHadamard rotation & atomic CRC32 `EVONSNAP` NVMe snapshots |
| [`evon-sampler`](crates/evon-sampler) | `ReasoningBudgetSampler` (8-gram loop early-exit), `ToolCallCircuitBreaker`, coding presets (`presence_penalty = 0.0`) |
| [`evon-server`](crates/evon-server) | Production `axum` HTTP server (`evonmaxinfer-server`) w/ bounded queue (`429`/`503`), 2:1 tool-followup priority, multi-user/multi-key `evk_` SHA-256 auth (`/admin/keys`, `/admin/usage`), `/v1/*`, `/metrics` |

## Quickstart

```sh
make ci                                                   # fmt + clippy -D warnings + tests + docs + metal-check
EVON_MODEL_DIR=/path/to/iq1-research-v1 make test-gguf-real  # read-only real 35B GGUF verification
cargo run -p evon-server -- --print-config-json           # machine-readable effective config
cargo run --release -p evon-server -- \
  --sidecar-url http://127.0.0.1:8081 \
  --max-concurrent 1 --max-queue-depth 16 --queue-timeout-ms 30000 \
  --admin-key "$EVON_ADMIN_KEY" --keys-file ./keys.json
```

## Roadmap & Collaboration

Tracked via [Milestones M0–M4](docs/PROJECT_BOARD.md), GitHub Issues, PR CI gates, and [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
