# AGENTS.md — Coding Agent Playbook for `evonmaxinfer`

This file is the single source of truth for coding agents (Claude Code, Codex, Antigravity, Cursor, pi-agent, etc.) working inside `flyinweb/evonmaxinfer`.

## Mission & Non-Negotiable Invariants

`evonmaxinfer` is a **production Rust + Metal** local inference engine targeting **16 GB Apple Silicon MacBooks** running `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`) for `pi-agent` coding workloads.

Every PR **must** preserve these hard invariants:

| Invariant | Limit | Enforcement |
| :--- | :--- | :--- |
| Physical memory (`Active Core`) | `<= 12.0 GiB` | `evon_core::MemoryBudget::check()` + `evon-server /metrics` |
| Peak RSS at 80K (`64K + 16K`) | `<= 11.5 GiB` | `experiments/scripts/run_80k_qualified.py` |
| Swap delta | `0.0 MB` | `mem_watchdog.py` + `proc_pid_rusage` |
| Greedy parity vs reference | `100%` (`dLP <= 0.002`) | `experiments/scripts/evolve_gate.py` |
| 64K KLD vs `f16` KV | `KLD <= 0.04`, `top1 = 1.0000` | `experiments/scripts/kv_fidelity_eval.py` |
| Coding sampling preset | `presence_penalty == 0.0` | `evon_sampler::CodingAgentSamplingPreset` |
| Zero warnings | `clippy -D warnings`, `rustdoc -D warnings` | `.github/workflows/ci.yml` |

## Fast Single-Command Entrypoints (`Makefile`)

Always prefer `make` targets over ad-hoc flags:

```sh
make fmt           # Check rustfmt formatting across all crates
make fmt-fix       # Auto-format all crates
make clippy        # Strict clippy (-D warnings) across all targets
make test          # Fast workspace unit + integration tests (runs Metal GPU tests on macOS)
make test-gguf-real # Real 35B GGUF read-only test (requires EVON_MODEL_DIR)
make metal-check   # Compile-check all .metal shaders with xcrun metal
make doc           # Build API docs with RUSTDOCFLAGS="-D warnings"
make ci            # Full local CI mirror (fmt + clippy + test + doc + metal-check)
```

## Workspace Map (Crate Boundaries)

Each crate has a single responsibility, small modules, typed `thiserror` errors, and `//!` module docs:

```text
crates/
├── evon-core/     # Config, MemoryBudget (12 GiB cap), DType, HyperHadamard256 & CPU ref math
├── evon-gguf/     # Zero-copy memmap2 GGUF v3 parser + 64 MiB bounded LRU pread Engram/PLE cache
├── evon-metal/    # Metal device/pipeline/MTLBinaryArchive wrapper + embedded .metal shaders
│   └── shaders/   # hyper_hadamard_256.metal, evon_decode_fuse.metal, qsa_selvec.metal
├── evon-kv/       # Q4_0 block packing w/ HyperHadamard rotation + EVONSNAP NVMe prefix snapshots
├── evon-sampler/  # ReasoningBudgetSampler (8-gram loop stop), ToolCallCircuitBreaker, edit guards
└── evon-server/   # axum OpenAI server: queue.rs (2:1 priority), auth.rs (multi-key SHA-256), /metrics
experiments/
├── manifest.json  # Machine-readable index of all waves, metrics, thresholds, and JSON artifacts
├── data/          # Sanitized reproducible benchmark & qualification JSON/JSONL records
├── scripts/       # Parameterized Python evaluation & parity scripts
└── REPORT.md      # Full scientific log (Waves 0–9) + post-training recipe
```

## How to Add or Modify a Metal Kernel (Required Checklist)

1. Implement the exact **CPU reference** in `crates/evon-core/src/ops.rs`.
2. Add or edit the `.metal` kernel in `crates/evon-metal/shaders/`.
3. Add a Rust wrapper in `crates/evon-metal/src/lib.rs` (keeping non-macOS compilation clean via `cfg(target_os = "macos")`).
4. Add a **GPU vs CPU parity unit test** in `crates/evon-metal/src/lib.rs` asserting `max_abs_err < 1e-5` (gracefully returning early only when `Device::system_default()` is `None` in headless CI VMs).
5. Run `make metal-check && make test && make clippy`.

## Forbidden Patterns

- **Never** modify read-only user model directories (e.g., `~/.evoninfer/models/`).
- **Never** commit personal absolute paths (`/Users/<name>/...`), tokens, API keys, or model weights.
- **Never** set `presence_penalty > 0` for coding-agent presets (drops diff accuracy by 15%–20%).
- **Never** drop OpenAI native tool-calling fields (`tools`, `tool_choice`, `tool_calls`, `tool_call_id`, SSE `delta.tool_calls`) or multimodal `MessageContent::Parts` (`image_url`, `input_audio`, `video_url`, `--mmproj`).
- **Never** weaken `MemoryBudget`, KLD, or parity thresholds to make a test pass.
- **Never** leave `unsafe` blocks undocumented — every `unsafe` block requires a `// SAFETY:` comment and `unsafe_op_in_unsafe_fn` is denied workspace-wide.
- **Never** ignore `httpx` / HTTP proxy pitfalls: bypass proxy for `127.0.0.1` / `localhost` in benchmark scripts.

## Commit & PR Conventions

- Use **Conventional Commits** (`feat(metal): ...`, `fix(sampler): ...`, `perf(kv): ...`, `docs(experiments): ...`, `chore(ci): ...`).
- Reference the tracking GitHub Issue (`Refs #N` or `Closes #N`).
- Complete every checkbox in `.github/PULL_REQUEST_TEMPLATE.md`.
- Keep PRs small, focused, and strictly verified with `make ci`.
