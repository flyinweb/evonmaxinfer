# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.25-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.30`; active frozen LTS branch [`lts/v0.1.25`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25) / tag `v0.1.25-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.30`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all 6 pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`5/5`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **Native `pi-agent` (`eval_pi_agent_native`)** | **`128.73 tok/s`** avg (best `164.33`, `730/851` MTP) | **`55.89 tok/s`** avg (`730/851` MTP) | **`12/12 PASS`**, `85.8%` MTP |
| **E2E `coding_lru` / `tool_call_read` (`adaptive`)** | **`110.99` / `123.89 tok/s`** | **`56.50` / `61.78 tok/s`** | **`12/12`** exact greedy parity |
| **4K Prefill Throughput (`bench_stage2c3b`)** | **`486.6 tok/s`** (`8,417.8 ms`; AB/BA **`+7.56%`**, `488.2 tok/s`) | **`216.9 tok/s`** (`18,882.9 ms`; AB/BA **`+4.74%`**, `217.1 tok/s`) | `swap_delta = 0.00 MB` |
| **Layer Profile `b128_p64` / `b128_p4096`** | **`234.247 ms (546.4 tok/s)` / `250.003 ms (512.0 tok/s)`** | **`557.164 ms (229.7 tok/s)` / `583.081 ms (219.5 tok/s)`** | `199` live PSOs, `0` new PSOs |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | **`466.08 tok/s`** prefill, **`156.39 s`** TTFT (**`-13.83 s`**), **`71.90 tok/s`** dec | **`209.52 tok/s`** prefill, **`347.88 s`** TTFT (**`-17.41 s`**), **`22.09 tok/s`** dec | **`PASS 91847`**, `mtp=4/4` |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | **`80.54 tok/s` (`1.41x`)**, dec agg **`136.94 tok/s` (`1.81x`)** | **`38.46 tok/s` (`1.47x`)**, dec agg **`67.81 tok/s` (`1.71x`)** | **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`175.4–690.6 ms`** (up to **`34.13x`** speedup) | **`337.4–1,490.2 ms`** (up to **`37.13x`** speedup) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **EvonWork LTS Suite (`#30..#34` live)** | **`156.9–414.3 ms`** (5 shapes, `pinned=8`), **`27/27 + 1/1 restart`**, `#31/#33/#34` OK | **`369.8–847.6 ms`** (5 shapes, `pinned=8`), **`27/27 + 1/1 restart`**, `#31/#33/#34` OK | **`100% PASS`**, `#34` OK |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.117–11.803 GiB` / `0.00 MB`** | **`10.111–10.618 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`5/5 PASS`** | **`5/5 PASS`** | `evonwork-v1` frozen (`v0.1.23-lts+`) |

*`v0.1.30` Cold Prefill Phase 4 raises **`BATCH_MAX: 64 -> 128`** with **`0` new PSOs (`199` total)** and only **`+0.04 GiB`** Active Core (QSA kept chunked at `2×64` via `QSA_CHUNK_MAX = 64`, saving `~21.6 MiB`). `kernel_evon_moe_route_sort_5np` upgrades in place to 4-pass zero-atomic deterministic stable scatter (`48 KiB moe_grp`, `22,784 B` SRAM, `MMA_CMIN=6`, `CAP_5P=3`), capping unique MoE expert reads at `<=256/layer` (`-35%` zipf / `-43%` uniform vs `2×B=64`), while the 3 `b64` dense kernels become 2D `uint2 tg` (`gy = ceil(n_tok/64)`). MoE MMA gates strictly on `n_tok == BATCH_MAX` (`128`) so partial tails stay `0.000e0` scalar-exact across prefix-cache splits (`pi_agent 12/12`, `ttft 12/12 db=0`). 4-leg AB/BA (`v0.1.29` vs `v0.1.30`): M2 Max `pre4096 9,027.3 -> 8,391.9 ms (-7.04%, +7.56% tok/s)` / `b128_p4096 263.256 -> 247.968 ms (-5.81%)`; M1 Pro `pre4096 19,762.6 -> 18,869.0 ms (-4.52%, +4.74% tok/s)` / `b128_p4096 611.601 -> 583.975 ms (-4.52%)`.

Full dual-host results, evolution milestones (`v0.1.0–v0.1.30`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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
| [`evon-gguf`](crates/evon-gguf) | Zero-copy `memmap2` GGUF v3 parser, tokenizer/chat template, bounded `64 MiB` LRU `pread` `EngramPleCache`, multimodal n-gram hasher |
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
