# AGENTS.md — Coding Agent Playbook for `evonmaxinfer`

This file is the single source of truth for coding agents (Claude Code, Codex, Antigravity, Cursor, pi-agent, etc.) working inside `flyinweb/evonmaxinfer`.

## Mission & Non-Negotiable Invariants

`evonmaxinfer` is a **pure Rust + bare-metal Apple Metal 3.2/4** local inference engine and OpenAI-compatible HTTP server targeting **16 GB Apple M1 Pro (`M1Pro14c`)** and **96 GB Apple M2 Max (`M2Max38c`)** running `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`).

Every change **must** preserve these hard invariants on both hosts:

| Invariant | Limit | Enforcement |
| :--- | :--- | :--- |
| Physical memory (`Active Core`) | `<= 12.0 GiB` | `evon_core::MemoryBudget::check()`, `evon-server /metrics`, all 6 acceptance suites |
| Swap delta | `0.00 MB` | All 6 acceptance suites (`bench_stage2c3b`, `eval_pi_agent_native`, `profile_stage2c3e`, `eval_longctx_64k`, `bench_stage2c4b_concurrent`, `bench_ttft_harnesses`) |
| E2E & concurrent greedy parity | `100%` (`12/12` E2E, `4/4+3/3+4/4` conc, `starv=0`, CoW bit-exact) | `bench_stage2c3b`, `bench_stage2c4b_concurrent` |
| Native `pi-agent` & 64K needle | `12/12` `pi-agent` (`730/851` MTP, `prefix_cache parity=true`), `64K` `PASS 91847` (`mtp=4/4`) | `eval_pi_agent_native`, `eval_longctx_64k` |
| Batch-max MMA tail invariant (`LAW-056`) | Gate MoE MMA strictly on `n_tok == BATCH_MAX` (`128`), never `n_tok >= 64` | `eval_pi_agent_native` (`prefix_cache_multiturn`) |
| Turn-1 warm harness TTFT | `12/12 < 2,000 ms`, `diff_bits == 0`, tenant isolation `PASS` | `bench_ttft_harnesses` |
| True-cold 32K guardrail | `<= 86.0 s` M1 Pro (`80.85 / 81.49 s`), `<= 44.0 s` M2 Max (quiet `35.11 / 37.27 s`; `AB/BA` `+0.449%`), `grade=True` | `bench_cold_32k.py` |
| Live diagnostics overhead (`#41`) | `<= 1.0%` throughput/wall impact under `10 Hz` `/nano/diagnostics` polling | `bench_diag_overhead.py` |
| Frozen `evonwork-v1` contract | `7/7 PASS` (CLI, `/health`, SSE, strict JSON Schema, `weights-manifest.json`, decode provenance, `#41..#44` diagnostics/policy/plans/multislot, `#46` `evonwork-ttft-packs-v1` / `SGA/PGA` / `hot-ram` policy, `EVONSNAP` v2 resilience) | `cargo test -p evon-server --test lts_evonwork_contract` |
| Issue-driven LTS rule (`PRIN-ISSUE-LTS`) | Issue-resolving releases auto-cut synchronized `lts/vX.Y.Z` + `vX.Y.Z-lts` without mutating prior `*-lts` tags; `0`-issue SOTA iterations ship on `main` only | Release workflow + Blind Tribunal Gate B |
| Coding sampling preset | `presence_penalty == 0.0` | `evon_sampler::CodingAgentSamplingPreset` |
| Release doc parity (`PRIN-DOC-SYNC`) | Every release syncs all docs, manifests & links; `0` stale claims / `0` personal home paths | Global-review audit before tagging/pushing `vX.Y.Z` |
| Zero warnings | `metal -std=metal3.2 -Wall -Wextra -Werror`, `clippy -D warnings`, `rustdoc -D warnings` | `.github/workflows/ci.yml` + `Makefile` |

## Fast Single-Command Entrypoints (`Makefile`)

Always prefer `make` targets over ad-hoc flags:

```sh
make fmt           # Check rustfmt formatting across all crates
make fmt-fix       # Auto-format all crates
make clippy        # Strict clippy (-D warnings) across all targets
make test          # Fast workspace unit + integration tests (runs Metal GPU tests on macOS)
make test-gguf-real # Real 35B GGUF read-only test (requires EVON_MODEL_DIR)
make metal-check   # Compile-check all 8 .metal shaders with -std=metal3.2 -Wall -Wextra -Werror
make doc           # Build API docs with RUSTDOCFLAGS="-D warnings"
make ci            # Full local CI mirror (fmt + clippy + test + doc + metal-check)
```

Official pure-Rust dual-host acceptance suites (set `EVON_MODEL_DIR=/path/to/iq1-research-v1`):

```sh
cargo run --release -p evon-metal --example bench_stage2c3b
cargo run --release -p evon-metal --example eval_pi_agent_native
cargo run --release -p evon-metal --example profile_stage2c3e
cargo run --release -p evon-metal --example eval_longctx_64k
cargo run --release -p evon-metal --example bench_stage2c4b_concurrent
cargo run --release -p evon-metal --example bench_ttft_harnesses
cargo test -p evon-server --test lts_evonwork_contract --locked
```

## Workspace Map (Crate Boundaries)

Each crate has a single responsibility, small modules, typed `thiserror` errors, and `//!` module docs:

```text
crates/
├── evon-core/     # Config, MemoryBudget (12 GiB cap), DType, HyperHadamard256, IQ/K-quant CPU ref math
├── evon-gguf/     # Zero-copy memmap2 GGUF v3 parser, tokenizer, 64 MiB O(1) flat-slab LRU + QD=8 pread PLE cache
├── evon-metal/    # ChipProfile::{M2Max38c, M1Pro14c}, Qwen4NativeEngine, PagedKvGpuPool, 8 .metal shaders
│   └── shaders/   # hyper_hadamard_256.metal, evon_decode_fuse.metal, qsa_selvec.metal,
│                  # evon_mega_decode.metal, evon_persistent_decode.metal, evon_moe_iq.metal,
│                  # evon_qsa_ple.metal, evon_batch.metal
├── evon-kv/       # Q4_0 block packing w/ HyperHadamard, PagedKvPool (PAGE_TOKENS=64), EVONSNAP v2 (F_NOCACHE), radix.rs (HiRadix + SGA/PGA)
├── evon-sampler/  # ReasoningBudgetSampler (8-gram loop stop), ToolCallCircuitBreaker, tool_mask.rs (allowed_tools), edit guards
└── evon-server/   # axum OpenAI server: NativeMetalBackend, EvonTtftFramework, ttft_packs.rs, ttft_script.rs, queue.rs, auth.rs, evonwork-v1
    └── tests/     # lts_evonwork_contract.rs (7/7 frozen contract, #41..#44, & #46 SGA/hot-ram suite)
docs/
├── TTFT_INTEGRATION_GUIDE.md # Human + AI integration guide (/v1/ttft/packs, cache_control, allowed_tools, .rhai)
├── TTFT_FRAMEWORK.md  # Open <2s cold-session TTFT framework design & extension guide
└── CICD_MIGRATION.md  # Self-hosted M2 Max macOS + Linux Tart VM runner setup & security hardening
experiments/
├── manifest.json  # Machine-readable index of dual-host v0.1.41 metrics, gates, and JSON artifacts
├── data/          # Sanitized reproducible benchmark & qualification JSON/JSONL records
├── scripts/       # Historical Wave 0–9 Python evaluation & parity scripts (preserved for archive)
└── REPORT.md      # Pure-Rust dual-host v0.1.41 report + Historical Waves 0–9 M1 Max archive
```

## How to Add or Modify a Metal Kernel (Required Checklist)

1. Keep exact CPU reference math in `crates/evon-core/src/ops.rs` (or `iq.rs`/`qwen4.rs`).
2. Add or edit the `.metal` kernel in `crates/evon-metal/shaders/` (`BATCH_MAX=128`, `PREFILL_BATCH_MAX=2048`, `QSA_CHUNK_MAX=64`, `237` live PSOs as of `v0.1.39`: `Batch=100, Moe=59, QsaPle=56, Mega=11, Persistent=3, Context=8`; preserve `ChipProfile::{M2Max38c, M1Pro14c}` specialization and gate single-slot `h16` prefill strictly on `batch.batch_cap > BATCH_MAX && n_tok >= BATCH_MAX`).
   - `FRN-049` / `LAW-062`: `EngramPleCache` uses an `O(1)` flat-slab intrusive doubly-linked-list LRU + `HashMap<u32, u32>` capped at `917,504` rows (`hashbrown 1M` bucket ceiling) with `QD=8` parallel deduplicated `pread` (`misses >= 8`, deterministic sequential-order LRU commit) and `F_NOCACHE` kept OFF in production. Static `<think>` MTP width caps (`FRN-047`, skipped `v0.1.34`, `LAW-061`) are proven dead ends vs live AIMD `adaptive_k5`.
   - `FRN-046` / `LAW-060`: Greedy constrained decoding (`json_schema`, `json_object`, `ban_tool_calls`, `temperature <= 0.0`) runs unified `blk.40` MTP (`k=5`, adaptive) + spaced/compact FSM syntax drafting + `O(1)` GPU-argmax fast path (`logits_slot_slice`, `100% LAW-010` exact parity); stochastic (`temperature > 0.0`) and `force_target_only: true` stay `target_only`. Naive prompt-lookup Dual SAM (`min_match ∈ {2,3,6,8}`) is a proven dead end (`LAW-060`: `65.3%–80.9%` vs `85.8%` native `blk.40` MTP).
   - `LAW-053` / `LAW-056`: `IQ2_XXS` `32x8` single-buffered 16B-aligned `float4` MoE MMA (`c>=6`) runs strictly on full `n_tok == BATCH_MAX` (`128`) chunks (never `n_tok >= 64` so partial tails stay `0.000e0` scalar-exact across prefix-cache splits).
   - `LAW-057` / `LAW-058`: For `hc_down Q8_0`, `M2Max38c` dispatches `bt32` for `n_tok >= 65` (`0` new PSOs) and direct-X `dx_bt16` (`4.50 KiB`, `4->2` SG-private barriers/ib, `diff_bits == 0`) for `n_tok = 9..=64`, while `M1Pro14c` retains `bt32` for `n_tok >= 33` and `tg_x`-staged `sk4_fused_b32` for `n_tok = 9..=32` (`0/16` on all direct-X variants on Apple7). MoE `32x16` MMA is a proven dead end (`LAW-058`, `0/16` both chips); keep `32x8` (`IQ2_XXS`) and `5O` (`IQ1_S`).
   - `LAW-054` / `LAW-056`: Hybrid MMA/scalar MoE route-sort uses zero-atomic 4-pass deterministic SIMD stable scatter (`ushort sg_cnt[32][256]`, `MOE_GRP_MMA_OFF=27136`, `48 KiB moe_grp`) to preserve `db == 0` TTFT prefix-cache bit-exactness.
3. Update the Rust launcher in `crates/evon-metal/src/` keeping non-macOS Linux CI compilation clean via `#[cfg(target_os = "macos")]`.
4. Prove **`diff_bits == 0`** (for bit-exact rewrites) or `max_abs_err < 1e-5` (for new ops) on both M2 Max and M1 Pro, and add GPU parity + `max_tg` occupancy unit tests.
5. Run `make metal-check && make fmt && make clippy && make doc && make test` and verify all 6 official acceptance suites on both hosts (`swap_delta == 0.00 MB`, `Active Core <= 12.0 GiB`).

## Forbidden Patterns

- **Never** modify read-only user model directories or external sibling repos (e.g., `evonwork`).
- **Never** modify or delete immutable LTS tags (`v0.1.23-lts`, `v0.1.24-lts`, `v0.1.25-lts`, `v0.1.37-lts`, `v0.1.40-lts`, `v0.1.41-lts`), rewrite LTS branches (`lts/v0.1.24`, `lts/v0.1.25`, `lts/v0.1.37`, `lts/v0.1.40`, `lts/v0.1.41`), break the `evonwork-v1` contract, or weaken `environment:` (`owner-approval` / `owner-main`) gates in `.github/workflows/*.yml`.
- **Never** commit personal absolute home paths, tokens, API keys, or model weights.
- **Never** set `presence_penalty > 0` for coding-agent presets (drops diff accuracy by 15%–20%).
- **Never** drop OpenAI native tool-calling fields (`tools`, `tool_choice`, `tool_calls`, `tool_call_id`, SSE `delta.tool_calls`) or multimodal `MessageContent::Parts` (`image_url`, `input_audio`, `video_url`, `--mmproj`).
- **Never** weaken `MemoryBudget`, swap, parity, or `64K` needle gates to make a test pass.
- **Never** leave `unsafe` blocks undocumented — every `unsafe` block requires a `// SAFETY:` comment and `unsafe_op_in_unsafe_fn` is denied workspace-wide.
- **Never** ignore `httpx` / HTTP proxy pitfalls: bypass proxy for `127.0.0.1` / `localhost` in HTTP clients and scripts.

## Commit & PR Conventions

- Use **Conventional Commits** (`feat(metal): ...`, `fix(sampler): ...`, `perf(kv): ...`, `docs: ...`, `chore(ci): ...`).
- Complete every checkbox in `.github/PULL_REQUEST_TEMPLATE.md`.
- Keep PRs small, focused, and strictly verified with `make ci`.
