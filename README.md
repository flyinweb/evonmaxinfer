# EvonMaxInfer

[![CI](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/flyinweb/evonmaxinfer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](rust-toolchain.toml)
[![Budget](https://img.shields.io/badge/Active%20Core-%E2%89%A4%2012.0%20GiB-brightgreen.svg)](ARCHITECTURE.md)
[![Contract](https://img.shields.io/badge/LTS%20Contract-evonwork--v1-informational.svg)](docs/TTFT_FRAMEWORK.md)
[![LTS Branch](https://img.shields.io/badge/LTS%20Branch-lts%2Fv0.1.25-blue.svg)](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25)

**Pure-Rust + bare-metal Apple Metal 3.2/4 local inference engine and OpenAI-compatible HTTP server (`main`: `v0.1.36`; active frozen LTS branch [`lts/v0.1.25`](https://github.com/flyinweb/evonmaxinfer/tree/lts/v0.1.25) / tag `v0.1.25-lts`, `evonwork-v1` contract)** for **Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)** — built for coding agent harnesses (`pi-agent`, `deepseek-harness`, `EvonWork`) under a hard **`<= 12.0 GiB` Active Core budget, `0.00 MB` swap, `80K` context (`64K + 16K`), and `< 2.0 s` Turn-1 cold-session TTFT**.

> **Coding Agents Start Here:** [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · [`llms.txt`](llms.txt) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json)

## Verified Dual-Host Performance (`v0.1.36`, Hard `<= 12.0 GiB / 0.00 MB Swap`)

Every release passes all 6 pure-Rust acceptance suites + live `eval_evonwork_lts_issues` (`#30..#34`) on **both** Phase-1 physical Apple Silicon targets plus `lts_evonwork_contract` (`5/5`):

| Metric / Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) | Gate / Parity |
| :--- | ---: | ---: | :--- |
| **True-Cold 32K Agent (`27,688` tok, `cached=0`)** | **`39.312 s`** (`704.31 tok/s`, dec **`103.95`**) | **`93.274 s`** (`296.85 tok/s`, dec **`40.04`**) | **`grade=True`**, beats `v0.11.1` (`47.13 / 97.15 s`) & `v0.1.35` (`69.81 / 132.62 s`) |
| **True-Cold 32K Code (`27,738` tok, `cached=0`)** | **`41.779 s`** (`663.93 tok/s`, dec **`142.63`**) | **`93.892 s`** (`295.43 tok/s`, dec **`57.23`**) | **`grade=True`**, beats `v0.11.1` (`50.23 / 98.61 s`) & `v0.1.35` (`76.06 s`) |
| **4K Prefill Throughput (`bench_stage2c3b`)** | **`740.1 tok/s`** (`5,534.3 ms`; `pre2k 754.4 tok/s`) | **`318.4 tok/s`** (`12,863.8 ms`; `pre2k 321.6 tok/s`) | **`1.50x / 1.47x`** vs `v0.1.35`, `swap_delta = 0.00 MB` |
| **64K Needle (`eval_longctx_64k`, `72,890` tok)** | **`666.36 tok/s`** prefill, **`109.39 s`** TTFT, **`99.80 tok/s`** dec | **`298.52 tok/s`** prefill, **`244.17 s`** TTFT, **`29.78 tok/s`** dec | **`PASS **91847**`**, `mtp=5/5` (`-48.1 / -103.3 s` vs `v0.1.35`) |
| **Native `pi-agent` (`eval_pi_agent_native`)** | **`124.95 tok/s`** avg (best `156.61`, `737/862` MTP) | **`58.44 tok/s`** avg (best `69.25`, `737/862` MTP) | **`12/12 PASS`**, `85.5%` MTP, `prefix parity=true` |
| **E2E `coding_lru` / `tool_call_read` (`adaptive`)** | **`128.20` / `134.40 tok/s`** | **`56.22` / `61.52 tok/s`** | **`12/12`** exact greedy parity |
| **Layer Profile `b128_p64` / `b128_p4096`** | **`242.089 ms (528.7 tok/s)` / `258.303 ms (495.5 tok/s)`** | **`556.964 ms (229.8 tok/s)` / `582.875 ms (219.6 tok/s)`** | `229` live PSOs (`+29`, `phase_arena -24.25 MiB` vs unaliased @ `B=1024`) |
| **4-Way Concurrent + CoW (`bench_stage2c4b_concurrent`)** | **`87.06 tok/s` (`1.39x`)**, dec agg **`146.71 tok/s` (`1.77x`)** | **`38.59 tok/s` (`1.33x`)**, dec agg **`67.96 tok/s` (`1.59x`)** | **`0.000e0` iso**, **`4/4+3/3+4/4`**, `starv=0`, CoW bit-exact |
| **Turn-1 Harness TTFT (`bench_ttft_harnesses`)** | **`149.1–595.4 ms`** (up to **`29.62x`** speedup) | **`309.4–1,255.5 ms`** (up to **`27.82x`** speedup) | **`12/12 < 2.0 s`**, `db=0`, tenant iso `PASS` |
| **EvonWork LTS Suite (`#30..#34` live)** | **`146.7–425.4 ms`** (`pinned=8`), `#31` `141.9 ms`, **`27/27 + 1/1`**, `#34` OK | **`342.9–853.3 ms`** (`pinned=8`), `#31` `312.0 ms`, **`27/27 + 1/1`**, `#34` OK | **`100% PASS`**, Issue `#39` guardrails |
| **Peak Active Core / Swap Delta (All Suites)** | **`10.282–11.785 GiB` / `0.00 MB`** | **`10.273–10.796 GiB` / `0.00 MB`** | Cap `<= 12.0 GiB`, `0.00 MB` swap |
| **LTS Contract (`lts_evonwork_contract`)** | **`5/5 PASS`** | **`5/5 PASS`** | `evonwork-v1` frozen (`v0.1.23-lts+`) |

*`v0.1.36` introduces single-slot **`PREFILL_BATCH_MAX = 1024`** chunking (`batch_cap > BATCH_MAX && n_tok >= BATCH_MAX`, keeping multislot `batch_cap == 128` uniform FP32), **`half8x8 -> float8x8`** MMA prefill across dense `Q4_K`/`Q5_K` (`32x128`, `0.000e0` bit-exact vs `32x64`), QSA `h16_5q` (`8.0 KiB`, FP32 online softmax), `blk.40` MTP `eh_proj_h16`, and **MoE `32x16` L1-LUT + 32 KiB pre-unpacked `IQ1_S` `half4` LUT + fused single-pass `IQ2_XXS` GU** (`M2Max38c`: `mode=0`) / **adaptive hybrid `16x32 K_STEP=64 + 32x16`** (`M1Pro14c`: `mode=2`), plus zero-extra-VRAM `phase_arena` aliasing (`-24.25 MiB` vs unaliased `24,768 f32/tok` @ `B=1024`, `~175 MiB` net vs `v0.1.35` `B=128`) and Issue `#39` tool-parser/SSE hardening. **Cold-32K speedup: `1.78x–1.82x` on M2 Max (`39.31 / 41.78 s`) and `1.42x` on M1 Pro (`93.27 / 93.89 s`), beating legacy `v0.11.1` on both physical Macs.** `135` workspace tests passed (`2` ignored).*

Full dual-host results, evolution milestones (`v0.1.0–v0.1.36`), and archived historical Waves 0–9 data: [`experiments/REPORT.md`](experiments/REPORT.md) · [`experiments/manifest.json`](experiments/manifest.json) · [`weights-manifest.json`](weights-manifest.json) · [`CHANGELOG.md`](CHANGELOG.md)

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
