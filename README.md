# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.37-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.37)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.37`; active frozen LTS branch [`lts/v0.1.37`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.37) / tag `v0.1.37-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `<= 86.0 s` M1 Pro / `<= 44.0 s` M2 Max true-cold 32K guardrail, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.37`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all 6 pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34`) + true-cold 32K (`cached=0`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`5/5`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **True-Cold 32K Agent (`27,688` tok, `cached=0`)** | **`37.297 s`** (`742.37 tok/s`, dec **`111.26`**, `<= 44 s`) | **`83.882 s`** (`330.08 tok/s`, dec **`40.49`**, `<= 86 s`) | **`grade=True`**, beats `v0.1.36` (`39.31 / 93.27 s`) & `v0.11.1` (`47.13 / 97.15 s`) |
| **True-Cold 32K Code (`27,738` tok, `cached=0`)** | **`40.297 s`** (`688.33 tok/s`, dec **`131.46`**, `<= 44 s`) | **`84.380 s`** (`328.73 tok/s`, dec **`57.69`**, `<= 86 s`) | **`grade=True`**, beats `v0.1.36` (`41.78 / 93.89 s`) & `v0.11.1` (`50.23 / 98.61 s`) |
| **4K Prefill Throughput (`bench_stage2c3b`)** | **`719.2 tok/s`** (`5,695.4 ms`; `pre2k 747.9 tok/s`) | **`350.3 tok/s`** (`11,693.4 ms`; `pre2k 353.5 tok/s`) | **`+10.0%` M1 Pro** vs `v0.1.36`, `swap_delta = 0.00 MB` |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | **`679.90 tok/s`** prefill, **`107.21 s`** TTFT, **`93.71 tok/s`** dec | **`331.63 tok/s`** prefill, **`219.80 s`** TTFT, **`16.91 tok/s`** dec | **`PASS **91847**`**, `mtp=5/5` (`-2.18 / -24.37 s` vs `v0.1.36`) |
| **Native `pi-agent` (`eval_pi_agent_native`)** | **`112.39 tok/s`** avg (best `138.51`, `737/862` MTP) | **`58.22 tok/s`** avg (best `68.87`, `737/862` MTP) | **`12/12 PASS`**, `85.5%` MTP, `prefix parity=true` |
| **E2E `coding_lru` / `tool_call_read` (`adaptive`)** | **`132.74` / `118.20 tok/s`** | **`56.32` / `61.97 tok/s`** | **`12/12`** exact greedy parity |
| **Layer Profile `b128_p64` / `b128_p4096`** | `268.775 ms (476.2 tok/s)` / `268.715 ms (476.3 tok/s)` | **`557.220 ms (229.7 tok/s)` / `583.700 ms (219.3 tok/s)`** | `234` live PSOs (`+5`), `0 B` added on 4-slot concurrent |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | **`83.81 tok/s` (`1.33x`)**, dec agg **`134.96 tok/s` (`1.62x`)** | **`38.60 tok/s` (`1.33x`)**, dec agg **`68.02 tok/s` (`1.59x`)** | **`0.000e0` iso**, **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`140.9–742.0 ms`** (up to **`24.79x`** speedup) | **`312.4–1,227.7 ms`** (up to **`25.83x`** speedup) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **EvonWork LTS Suite (`#30..#34` live)** | **`148.6–439.2 ms`** (`warmup 20.87 s`), `#31` `150.8 ms`, **`27/27 + 1/1`**, `#34` OK | **`343.4–854.8 ms`** (`warmup 48.58 s`), `#31` `310.3 ms`, **`27/27 + 1/1`**, `#34` OK | **`100% PASS`**, union-type schema guardrail |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.495–11.787 GiB` / `0.00 MB`** | **`10.525–11.049 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **EvonWork LTS Continuation (`#38`, `27,502` tok)** | `Agent` `27,534` / `Code` **`27,569`** receipt reuse, **`+1,024` delta (`58.8–62.4 tok/s`)** | `Code` **`27,569`** receipt reuse, **`+1,024` delta (`38.65 tok/s`)** | **`PASS`**, resolves `v0.1.25-lts` `27,456` miss |
| **BFCL V4 Tool Calling (`#39`, Policy v3)** | **`189/200` (`94.5%`)** multiple, `26/30` irrelevance, **`5/5` stream parity** | `5/7` spot-check, `2/2` stream parity | **`0`** XML boolean stub fails (`+23` vs `v0.1.25-lts`) |
| **LTS Contract (`lts_evonwork_contract`)** | **`5/5 PASS`** | **`5/5 PASS`** | `evonwork-v1` frozen (`v0.1.23-lts`–`v0.1.37-lts`) |

*`v0.1.37-lts` (`lts/v0.1.37`) keeps all `234` Metal PSOs of `v0.1.37` bit-identical (`M1Pro14c` `48.00 MiB` `f16_panel` `3.41 TFLOPS`; `M2Max38c` zero-panel `sram64` `-48 MiB`; single-slot `PREFILL_BATCH_MAX = 2048`; `0 B` added on 4-slot concurrent) while fixing Issues `#38` & `#39` in `evon-sampler` and `evon-server`: JSON Schema union-type validation, Python `True`/`False`/`None` & container literal coercion, `1:1` streaming/non-streaming tool-call parity (`finalize_non_streaming_tool_output`), `parallel_tool_calls == false` enforcement, and general-purpose unprompted single-turn auto-tool grounding (`189/200` BFCL V4 multiple, `26/30` offset-3 irrelevance, `0` XML boolean stubs). **Cold-32K guardrails: `<= 44.0 s` M2 Max (`37.30 / 40.30 s`) and `<= 86.0 s` M1 Pro (`83.88 / 84.38 s`).** `139` workspace tests passed (`2` ignored).*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.37`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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
- [`CHANGELOG.md`](CHANGELOG.md) — Semantic-version changelog (`v0.1.0` through `v0.1.37-lts` / branch `lts/v0.1.37`, immutable `v0.1.23-lts`, `v0.1.24-lts`, `v0.1.25-lts`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) — Includes mandatory release doc-parity rule (`PRIN-DOC-SYNC`)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
