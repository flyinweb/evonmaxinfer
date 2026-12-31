# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.37-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.37)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.38`; frozen LTS branch [`lts/v0.1.37`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.37) / tag `v0.1.37-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `<= 86.0 s` M1 Pro / `<= 44.0 s` M2 Max true-cold 32K guardrail, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.38`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all 6 pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34`) + true-cold 32K (`cached=0`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`5/5`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **True-Cold 32K Agent (`27,688` tok, `cached=0`)** | **`35.108 s`** (`788.66 tok/s`, dec **`110.52`**, `<= 44 s`) | **`81.650 s`** (`339.10 tok/s`, dec **`39.71`**, `<= 86 s`) | **`grade=True`**, beats `v0.1.37` (`37.30 / 83.88 s`) & `v0.11.1` (`47.13 / 97.15 s`) |
| **True-Cold 32K Code (`27,738` tok, `cached=0`)** | **`37.272 s`** (`744.21 tok/s`, dec **`143.95`**, `<= 44 s`) | **`82.265 s`** (`337.18 tok/s`, dec **`52.31`**, `<= 86 s`) | **`grade=True`**, beats `v0.1.37` (`40.30 / 84.38 s`) & `v0.11.1` (`50.23 / 98.61 s`) |
| **4K Prefill Throughput (`bench_stage2c3b`)** | **`776.7 tok/s`** (`5,273.3 ms`; `pre2k 778.9 tok/s`) | **`360.5 tok/s`** (`11,361.4 ms`; `pre2k 364.1 tok/s`) | **`+8.0% / +2.9%`** vs `v0.1.37`, `swap_delta = 0.00 MB` |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | **`747.52 tok/s`** prefill, **`97.51 s`** TTFT, **`93.80 tok/s`** dec | **`340.88 tok/s`** prefill, **`213.83 s`** TTFT, **`17.11 tok/s`** dec | **`PASS **91847**`**, `mtp=5/5` (`-9.70 / -5.97 s` vs `v0.1.37`) |
| **Native `pi-agent` (`eval_pi_agent_native`)** | **`126.02 tok/s`** avg (best `163.16`, `737/862` MTP) | **`58.04 tok/s`** avg (best `68.55`, `737/862` MTP) | **`12/12 PASS`**, `85.5%` MTP |
| **E2E `coding_lru` / `tool_call_read` (`adaptive`)** | **`127.12` / `125.93 tok/s`** | **`56.24` / `56.57 tok/s`** | **`12/12`** exact greedy parity |
| **Layer Profile `b64_p4096` / `b128_p4096`** | **`145.255 ms` / `259.429 ms`** (`-3.46%`) | **`315.284 ms` / `582.048 ms`** | `236` live PSOs (`+2`), `0 B` extra VRAM |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | **`87.94 tok/s` (`1.42x`)**, dec agg **`148.83 tok/s` (`1.83x`)** | **`38.60 tok/s` (`1.33x`)**, dec agg **`67.99 tok/s` (`1.60x`)** | **`0.000e0` iso**, **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`146.8–586.4 ms`** (up to **`24.24x`** speedup) | **`316.7–1,233.8 ms`** (up to **`24.57x`** speedup) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **EvonWork LTS Suite (`#30..#34` live)** | **`156.0–413.1 ms`** (`warmup 20.43 s`), `#31..#34` OK | **`347.4–867.9 ms`** (`warmup 47.63 s`), `#31..#34` OK | **`100% PASS`** |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.495–11.784 GiB` / `0.00 MB`** | **`10.526–11.057 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`5/5 PASS`** | **`5/5 PASS`** | `evonwork-v1` frozen (`v0.1.23-lts`–`v0.1.37-lts`) |

*`v0.1.38` (`FRN-052`) adds contiguous `moe_mid_sorted` MoE GU/DN (`0 B` extra VRAM), chip-specialized `dn_iq2_xxs_{32x32,64x32}` & `dn_iq2_xs_64x32` (`diff_bits == 0`), `tg_x` `hc_up_mix` / `hc_down >= 512` (`12.75 KiB`), `qsa_grouped_n_splits_chip` (`M1Pro14c=4`, `M2Max38c=8`), and the Linux `#[cfg(target_os = "macos")]` fix in `moe.rs` (`236` live PSOs, `139` tests passed, `2` ignored). Frozen LTS branch `lts/v0.1.37` (`v0.1.37-lts`) keeps its verified `234`-PSO binary with `#38` receipt reuse & `#39` BFCL V4 `189/200` multiple intact.*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.38`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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
# 4. LTS Integration (EvonWork / downstream pinning): track branch `lts/v0.1.37` or tag `v0.1.37-lts`
git clone --branch lts/v0.1.37 https://github.com/flyinweb/evonmaxinfer.git
# (while `main` continues `v0.1.x` SOTA evolution)
```

## Documentation & Release Standards

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Dual-host topology and `ADR-001`–`ADR-011`
- [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) — Open `< 2.0 s` Turn-1 TTFT framework & `EVONSNAP` v2
- [`docs/CICD_MIGRATION.md`](docs/CICD_MIGRATION.md) — Self-hosted Apple M2 Max macOS + Linux Tart VM CI/CD & security hardening
- [`CHANGELOG.md`](CHANGELOG.md) — Semantic-version changelog (`v0.1.0` through `v0.1.38`, frozen LTS `v0.1.37-lts` / `lts/v0.1.37`, immutable `v0.1.23-lts`, `v0.1.24-lts`, `v0.1.25-lts`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) — Includes mandatory release doc-parity rule (`PRIN-DOC-SYNC`)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
