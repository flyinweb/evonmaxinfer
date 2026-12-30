# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.25-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.35`; active frozen LTS branch [`lts/v0.1.25`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25) / tag `v0.1.25-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.35`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all 6 pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`5/5`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **PLE `O(1)` LRU / `QD=8` Cold `pread` (`FRN-049`)** | **`164.0 ns/hit` (`1,130.0x`), `-20.77 MiB`**, **`B=128 7.69x`** | **`157.2 ns/hit` (`1,186.6x`), `-43.12 MiB`**, **`B=128 7.02x`** | **`parity=OK`**, `0` new PSOs / deps |
| **Greedy `json_schema` HTTP (`FRN-046`, `v0.1.33`)** | **`135.1–148.3 tok/s`** (**`1.97x–2.02x`** vs `v0.1.31`) | **`57.4–66.9 tok/s`** (**`1.45x–1.67x`** vs `v0.1.31`) | **`8/8` exact parity**, `0` new PSOs |
| **Native `pi-agent` (`eval_pi_agent_native`)** | **`122.47 tok/s`** avg (best `156.83`, `730/851` MTP) | **`57.81 tok/s`** avg (best `68.84`, `730/851` MTP) | **`12/12 PASS`**, `85.8%` MTP |
| **E2E `coding_lru` / `tool_call_read` (`adaptive`)** | **`132.66` / `142.72 tok/s`** | **`56.45` / `62.54 tok/s`** | **`12/12`** exact greedy parity |
| **4K Prefill Throughput (`bench_stage2c3b`)** | **`492.1 tok/s`** (`8,323.0 ms`; `pre2k 501.9 tok/s`) | **`217.1 tok/s`** (`18,862.7 ms`; `pre2k 219.8 tok/s`) | `swap_delta = 0.00 MB` |
| **Layer Profile `b128_p64` / `b128_p4096`** | **`236.643 ms (540.9 tok/s)` / `248.795 ms (514.5 tok/s)`** | **`557.056 ms (229.8 tok/s)` / `583.686 ms (219.3 tok/s)`** | `200` live PSOs (`0` new, `0 B` VRAM) |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | **`462.85 tok/s`** prefill, **`157.48 s`** TTFT, **`61.55 tok/s`** dec | **`209.75 tok/s`** prefill, **`347.50 s`** TTFT, **`20.69 tok/s`** dec | **`PASS 91847`**, `mtp=4/4` |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | **`85.62 tok/s` (`1.46x`)**, dec agg **`145.60 tok/s` (`1.91x`)** | **`38.54 tok/s` (`1.33x`)**, dec agg **`68.00 tok/s` (`1.59x`)** | **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`146.8–711.7 ms`** (up to **`39.46x`** speedup) | **`326.2–1,422.0 ms`** (up to **`39.45x`** speedup) | **`12/12 < 2.0 s`**, `db=0` |
| **EvonWork LTS Suite (`#30..#34` live)** | **`160.0–403.7 ms`** (`pinned=8`), `#31` `143.2 ms`, **`27/27 + 1/1`**, `#34` OK | **`342.5–797.0 ms`** (`pinned=8`), `#31` `307.7 ms`, **`27/27 + 1/1`**, `#34` OK | **`100% PASS`**, `#34` OK |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.117–11.805 GiB` / `0.00 MB`** | **`10.112–10.623 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`5/5 PASS`** | **`5/5 PASS`** | `evonwork-v1` frozen (`v0.1.23-lts+`) |

*`v0.1.35` replaces `EngramPleCache`'s `O(n)` `VecDeque` LRU with an **`O(1)` flat-slab intrusive doubly-linked-list LRU + `HashMap<u32, u32>`** capped at `HASHBROWN_1M_SAFE_CAP = 917_504` rows (dodging `hashbrown`'s `7/8` doubling cliff, **`-20.77 MiB` M2 Max / `-43.12 MiB` M1 Pro**, **`1,130.0x–1,186.6x` full-cache hit speedup**) plus **`QD=8` parallel deduplicated `pread` (`misses >= 8`, sequential-order LRU commit, `F_NOCACHE` OFF in production to keep free XNU UBC hits, `B=128` cold NVMe `7.69x / 7.02x`, `0` new PSOs / `200` total, `0 B` extra GPU VRAM, `0` new deps)**. Also includes the `1`-LOC `flush_mtp_sync_chunks` guard (`engine.rs:3242`). Skipped `v0.1.34` (static `<think>` MTP width caps, `LAW-061`) was honestly self-vetoed after warm-PLE AB/BA favored live AIMD `adaptive_k5` on both hosts. `126` workspace tests passed (`2` ignored).*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.35`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

## Architecture

```mermaid
flowchart LR
    Client["pi-agent / deepseek-harness /\nEvonWork / OpenAI SDK"] --> Server["evon-server (axum)\n2:1 Priority Queue · evk_ Auth · evonwork-v1"]
    Server --> TTFT["EvonTtftFramework\nCartridges + Auto-Anchors"]
    Server --> Sampler["evon-sampler\n8-gram Loop Stop · Circuit Breaker"]
    Server --> Backend["NativeMetalBackend\n(Qwen4NativeEngine)"]
    Backend --> Metal["evon-metal (8 .metal shaders)\nM2Max38c & M1Pro14c · SAM+MTP · Paged-KV CoW"]
    Backend --> Kv["evon-kv\nHyperHadamard-256 Q4_0 · EVONSNAP v2 (F_NOCACHE)"]
    Backend --> Gguf["evon-gguf\nMulti-View mmap + 64 MiB LRU pread PLE"]
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for ADRs (`ADR-001`–`ADR-011`) and [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) for the `< 2.0 s` TTFT framework.

## Workspace Crates

| Crate | Responsibility |
| :--- | :--- |
| [`evon-core`](crates/evon-core) | `Qwen4Config`, `MemoryBudget` (`<= 12.0 GiB` guard), `DType`, `HyperHadamard256`, IQ/K-quant CPU reference math |
| [`evon-gguf`](crates/evon-gguf) | Zero-copy `memmap2` GGUF v3 parser, tokenizer/chat template, bounded `64 MiB` `O(1)` flat-slab LRU (`917,504` rows) + `QD=8` parallel `pread` `EngramPleCache`, multimodal n-gram hasher |
| [`evon-metal`](crates/evon-metal) | `ChipProfile::{M2Max38c, M1Pro14c}`, multi-view `ShardWeights`, `Qwen4NativeEngine`, `ContinuousBatchScheduler`, `PagedKvGpuPool`, `8` embedded `.metal` shaders |
| [`evon-kv`](crates/evon-kv) | `Q4_0` block packing w/ HyperHadamard-256, `PagedKvPool` (`PAGE_TOKENS=64` CoW), `EVONSNAP` v2 streaming NVMe checkpoints (`0o600`, CRC32, `F_NOCACHE`) |
| [`evon-sampler`](crates/evon-sampler) | `ReasoningBudgetSampler` (8-gram loop early-exit), `ToolCallCircuitBreaker`, Qwen4 tool parser, coding presets (`presence_penalty = 0.0`) |
| [`evon-server`](crates/evon-server) | `evonmaxinfer-server` (`NativeMetalBackend`, optional `SidecarBackend`, `EvonTtftFramework`, `2:1` priority queue, `evk_` SHA-256 auth, `/v1/*`, `/v1/ttft/*`, `/admin/*`, `/metrics`, frozen `evonwork-v1` contract) |

## Quickstart

```sh
# 1. Build, lint, compile-check all 8 Metal 3.2 shaders (-Werror), and run workspace tests
make ci

# 2. Start native pure-Rust + Metal OpenAI-compatible server with <2s startup cartridges
cargo run --release -p evon-server -- \
  --model-dir /path/to/iq1-research-v1 \
  --ttft-presets pi-agent,deepseek-harness,evonwork \
  --max-concurrent 1 --max-queue-depth 16 --queue-timeout-ms 30000 \
  --admin-key "$EVON_ADMIN_KEY" --keys-file ./keys.json

# 3. Run config introspection or official acceptance suites
cargo run -p evon-server -- --print-config-json
cargo test -p evon-server --test lts_evonwork_contract --locked
EVON_MODEL_DIR=/path/to/iq1-research-v1 cargo run --release -p evon-metal --example eval_pi_agent_native
# 4. LTS Integration (EvonWork / downstream pinning): track branch `lts/v0.1.25` or tag `v0.1.25-lts`
git clone --branch lts/v0.1.25 https://github.com/flyinweb/evonmaxinfer.git
# (while `main` continues `v0.1.x` SOTA evolution)
```

## Documentation & Release Standards

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Dual-host topology and `ADR-001`–`ADR-011`
- [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) — Open `< 2.0 s` Turn-1 TTFT framework & `EVONSNAP` v2
- [`docs/CICD_MIGRATION.md`](docs/CICD_MIGRATION.md) — Self-hosted Apple M2 Max macOS + Linux Tart VM CI/CD & security hardening
- [`CHANGELOG.md`](CHANGELOG.md) — Semantic-version changelog (`v0.1.0` through `v0.1.25-lts` / branch `lts/v0.1.25`, immutable `v0.1.23-lts` & `v0.1.24-lts`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) — Includes mandatory release doc-parity rule (`PRIN-DOC-SYNC`)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
