# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.41-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.41)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.41`; active LTS branch [`lts/v0.1.41`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.41) / tag `v0.1.41-lts`, `evonwork-v1` + `evonwork-ttft-packs-v1` contracts)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `<= 86.0 s` M1 Pro / `<= 44.0 s` M2 Max true-cold 32K guardrail, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Start Here (Humans & AI Agents):** [`docs/TTFT_INTEGRATION_GUIDE.md`](docs/TTFT_INTEGRATION_GUIDE.md) · [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.41` / `v0.1.41-lts`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34, #41..#46`, HiRadix/`SGA/PGA`, hot-swap rollback, `.rhai` normalizer, restart persistence) + true-cold 32K (`cached=0`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`7/7`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil, `ext_cpu~1,065%` pytest*) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil, headless) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **True-Cold 32K Agent (`27,688` tok, `cached=0`)** | `47.963 s`* (`AB/BA` vs `v0.1.40`: `47.048` vs `47.131 s`, **`+0.176%`**; quiet `v0.1.38`: `35.108 s`) | **`80.760 s`** (dec `41.92`, **`-0.087 s`** vs `v0.1.40`, `<= 86 s`) | **`grade=True`**, `0%` regression |
| **True-Cold 32K Code (`27,738` tok, `cached=0`)** | `50.060 s`* (`grade=True`, dec `102.38`, quiet `v0.1.38`: `37.272 s`) | **`81.461 s`** (dec `53.07`, **`-0.032 s`** vs `v0.1.40`, `<= 86 s`) | **`grade=True`**, M1 Pro new record |
| **4K Prefill Throughput (`bench_stage2c3b`)** | `577.5 tok/s` (`7,092.2 ms`; `pre2k 571.3 tok/s`)* | **`364.4 tok/s`** (`11,239.1 ms`; `pre2k 368.5 tok/s`) | `12/12` parity, `swap_delta = 0.00 MB` |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | `581.60 tok/s` prefill, `125.33 s` TTFT, `76.57 tok/s` dec | **`344.10 tok/s`** prefill, **`211.83 s`** TTFT, **`31.46 tok/s`** dec | **`PASS **91847**`**, `mtp=5/5`, M1 Pro new record |
| **Native `pi-agent` (`eval_pi_agent_native`)** | `92.65 tok/s` avg (best `115.89`, `737/862` MTP) | **`58.17 tok/s`** avg (best `68.74`, `737/862` MTP) | **`12/12 PASS`**, `85.5%` MTP |
| **Layer Profile `b64_p4096` / `b128_p4096`** *(batch_cap=128)* | `full 180.570 ms` / `328.048 ms` (`sum 162.680 / 303.745 ms`)* | **`full 315.271 ms` / `582.376 ms`** (`sum 288.616 / 538.787 ms`) | `237` live PSOs (`0` `.metal` diffs) |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | `56.83 tok/s`, dec agg `99.90 tok/s`* | **`38.64 tok/s` (`1.33x`)**, dec agg **`68.14 tok/s` (`1.60x`)** | **`0.000e0` iso**, **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`179.1–727.3 ms`** (max **`26.93x`**, scan `3.87 ms`) | **`313.2–1,191.4 ms`** (max **`24.88x`**, scan `4.56 ms`) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **`#46` 40-Tool Fresh-Scope (`cached=8,832/8,871`)** | TTFT **`193.10 ms`** · **First Visible Text `381.74 ms`** (vs `15.35 s` cold, **`40.2×`**) | TTFT **`482.23 ms`** · **First Visible Text `868.20 ms`** (vs `25.70 s` cold, **`29.6×`**) | `SHA-256 c2b1c031…1315`, `SGA_KEEP` |
| **EvonWork LTS Suite (`#30..#34, #41..#46` live)** | `167.3–512.0 ms` (`reload 346.0 ms`, `rollback 5.62 ms`) | **`314.1–844.6 ms`** (`reload 346.1 ms`, `rollback 2.10 ms`) | **`100% PASS`** (`11` cfg / `12` pinned) |
| **`#41` `/nano/diagnostics` `10 Hz` ABBA Overhead** | 1-slot **`-0.280%`** · 4-slot **`-0.328%`** (`p50 2.55–2.63 ms`) | 1-slot **`-0.055%`** (`43.09 -> 43.12 tok/s`, med `-0.175%`) | All **`<= 1.0%`** hard gate `PASS` |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.487–11.786 GiB` / `0.00 MB`** | **`10.525–11.035 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`7/7 PASS`** | **`7/7 PASS`** | `evonwork-v1` + `evonwork-ttft-packs-v1` |

*\*M2 Max runs overlapped an unrelated `2h18m+` CPU-only `pytest` job (`ext_cpu ~1,065%`, `gpu.device_util_pct = 0%`, `--max-ext-cpu 1500` recorded in `.guard.json` receipts) plus brief compositor GPU activity (`7%` at pre-check); `AB/BA` same-env control against `v0.1.40` measured `+0.176%` (`47.048 -> 47.131 s`, `0%` regression).*

*`v0.1.41-lts` (`FRN-055`, `PRIN-ISSUE-LTS`) resolves **GitHub Issue `#46`** and delivers the **HiRadix + Oracle 4-Zone `SGA / PGA` + 3-Layer Pluggable TTFT Architecture** (`evonwork-ttft-packs-v1`, `allowed_tools`, `cache_control`, zero-I/O `.rhai` normalizer sandbox, `sga_radix_manifest.json` restart survival) with **zero `.metal` shader edits** (`237` PSOs) and **zero new external crates** (`155` tests passed, `lts_evonwork_contract 7/7`). Immutable prior LTS branches/tags `lts/v0.1.40` (`v0.1.40-lts`), `lts/v0.1.37` (`v0.1.37-lts`), `lts/v0.1.25` (`v0.1.25-lts`), `lts/v0.1.24` (`v0.1.24-lts`), and `v0.1.23-lts` remain untouched.*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.41`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for ADRs (`ADR-001`–`ADR-013`), [`docs/TTFT_INTEGRATION_GUIDE.md`](docs/TTFT_INTEGRATION_GUIDE.md) for client/AI integration, and [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) for the `< 2.0 s` TTFT architecture.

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
# 4. LTS Integration (EvonWork / downstream pinning): track branch `lts/v0.1.41` or tag `v0.1.41-lts`
git clone --branch lts/v0.1.41 https://github.com/flyinweb/evonmaxinfer.git
# (while `main` continues `v0.1.x` SOTA evolution)
```

## Documentation & Release Standards

- [`docs/TTFT_INTEGRATION_GUIDE.md`](docs/TTFT_INTEGRATION_GUIDE.md) — Human & AI integration guide (`/v1/ttft/packs`, `cache_control`, `allowed_tools`, `.rhai`)
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Dual-host topology and `ADR-001`–`ADR-013`
- [`docs/TTFT_FRAMEWORK.md`](docs/TTFT_FRAMEWORK.md) — Open `< 2.0 s` Turn-1 TTFT framework, HiRadix, `SGA/PGA` & `EVONSNAP` v2
- [`docs/CICD_MIGRATION.md`](docs/CICD_MIGRATION.md) — Self-hosted Apple M2 Max macOS + Linux Tart VM CI/CD & security hardening
- [`CHANGELOG.md`](CHANGELOG.md) — Semantic-version changelog (`v0.1.0` through `v0.1.41`, active LTS `v0.1.41-lts` / `lts/v0.1.41`, immutable `v0.1.23-lts`, `v0.1.24-lts`, `v0.1.25-lts`, `v0.1.37-lts`, `v0.1.40-lts`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) — Includes mandatory release doc-parity rule (`PRIN-DOC-SYNC`)

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
