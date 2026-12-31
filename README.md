# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.40-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.40)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.40`; active LTS branch [`lts/v0.1.40`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.40) / tag `v0.1.40-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `<= 86.0 s` M1 Pro / `<= 44.0 s` M2 Max true-cold 32K guardrail, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.40` / `v0.1.40-lts`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34, #41..#45`) + true-cold 32K (`cached=0`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`6/6`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil, `27–30%` bg GPU*) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil, headless) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **True-Cold 32K Agent (`27,688` tok, `cached=0`)** | `50.387 s`* (`AB/BA` vs `v0.1.39`: `46.758` vs `46.549 s`, **`+0.449%`**; quiet `v0.1.38`: `35.108 s`) | **`80.847 s`** (`342.47 tok/s`, dec `40.68`, `<= 86 s`) | **`grade=True`**, M1 Pro **`-0.035 s`** vs `v0.1.39` |
| **True-Cold 32K Code (`27,738` tok, `cached=0`)** | `54.662 s`* (`grade=True`, quiet `v0.1.38`: `37.272 s`) | **`81.493 s`** (`340.37 tok/s`, dec `52.50`, `<= 86 s`) | **`grade=True`**, M1 Pro **`-0.114 s`** vs `v0.1.39` |
| **4K Prefill Throughput (`bench_stage2c3b`)** | `601.6 tok/s` (`6,808.1 ms`; `pre2k 608.3 tok/s`) | **`364.1 tok/s`** (`11,249.8 ms`; `pre2k 368.5 tok/s`) | `12/12` parity, `swap_delta = 0.00 MB` |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | `584.94 tok/s` prefill, `124.61 s` TTFT, `69.95 tok/s` dec | **`344.03 tok/s`** prefill, **`211.87 s`** TTFT, **`31.02 tok/s`** dec | **`PASS **91847**`**, `mtp=5/5`, M1 Pro new record |
| **Native `pi-agent` (`eval_pi_agent_native`)** | `95.46 tok/s` avg (best `130.51`, `737/862` MTP) | **`56.34 tok/s`** avg (best `68.66`, `737/862` MTP) | **`12/12 PASS`**, `85.5%` MTP |
| **Layer Profile `b64_p4096` / `b128_p4096`** *(batch_cap=128)* | `174.778 ms` / `323.805 ms`* | **`315.333 ms` / `582.217 ms`** | `237` live PSOs (`0` `.metal` diffs) |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | `61.33 tok/s`, dec agg `104.50 tok/s`* | **`38.61 tok/s` (`1.32x`)**, dec agg **`68.05 tok/s` (`1.59x`)** | **`0.000e0` iso**, **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | `181.7–742.3 ms` (up to `26.12x` speedup) | **`309.4–1,196.8 ms`** (up to `24.47x`, `warmup 85.13 s`) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **EvonWork LTS Suite (`#30..#34, #41..#45` live)** | `163.2–500.0 ms` (`warmup 27.20 s` / `srv 27.55 s`) | **`342.5–842.1 ms`** (`warmup 46.81 s` / `srv 47.16 s`) | **`100% PASS`** (`5/5` distinct tool IDs) |
| **`#39` BFCL V4 (`multiple` / `irrelevance` / parity)** | **`188/200 (94.0%)` / `30/30 (100%)` / `5/5`** | **`188/200 (94.0%)` / `30/30 (100%)` / `5/5`** | `1:1` identical dual-host match |
| **`#41` `/nano/diagnostics` `10 Hz` ABBA Overhead** | 1-slot **`-0.906%`** · 4-slot **`-0.870%`** (med `0.46 ms`) | 1-slot **`+0.165%`** (`40.82 -> 40.76 tok/s`) | All **`<= 1.0%`** hard gate `PASS` |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.655–11.783 GiB` / `0.00 MB`** | **`10.525–11.067 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`6/6 PASS`** | **`6/6 PASS`** | `evonwork-v1` + `diagnostics/policy/plans-v1` |

*\*M2 Max runs overlapped continuous macOS Screen Sharing (`screensharingd`, `27%–30%` background GPU utilization) + background `pytest`; `AB/BA` same-env control against `v0.1.39` measured `+0.449%` (`46.549 -> 46.758 s`, `0%` regression).*

*`v0.1.40-lts` (`FRN-054`, `PRIN-ISSUE-LTS`) resolves **7** open EvonWork issues (`#38, #39, #41..#45`) with **zero `.metal` shader changes** (`237` PSOs, `147` tests passed, `lts_evonwork_contract 6/6`). Immutable prior LTS branches/tags `lts/v0.1.37` (`v0.1.37-lts`), `lts/v0.1.25` (`v0.1.25-lts`), `lts/v0.1.24` (`v0.1.24-lts`), and `v0.1.23-lts` remain untouched.*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.40`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for ADRs (`ADR-001`–`ADR-012`) and [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) for the `< 2.0 s` TTFT framework.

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
# 4. LTS Integration (EvonWork / downstream pinning): track branch `lts/v0.1.40` or tag `v0.1.40-lts`
git clone --branch lts/v0.1.40 https://github.com/flyinweb/evonmaxinfer.git
# (while `main` continues `v0.1.x` SOTA evolution)
```

## Documentation & Release Standards

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Dual-host topology and `ADR-001`–`ADR-012`
- [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) — Open `< 2.0 s` Turn-1 TTFT framework & `EVONSNAP` v2
- [`docs/CICD_MIGRATION.md`](docs/CICD_MIGRATION.md) — Self-hosted Apple M2 Max macOS + Linux Tart VM CI/CD & security hardening
- [`CHANGELOG.md`](CHANGELOG.md) — Semantic-version changelog (`v0.1.0` through `v0.1.40`, active LTS `v0.1.40-lts` / `lts/v0.1.40`, immutable `v0.1.23-lts`, `v0.1.24-lts`, `v0.1.25-lts`, `v0.1.37-lts`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) — Includes mandatory release doc-parity rule (`PRIN-DOC-SYNC`)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
