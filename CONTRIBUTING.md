# Contributing to EvonMaxInfer

Thank you for contributing to `evonmaxinfer`! We follow strict production-grade Rust, Metal, and reproducible dual-host benchmark standards.

## Workflow

1. **Open or claim an Issue** using the structured templates in `.github/ISSUE_TEMPLATE/`.
2. **Create a focused branch**: `feat/<scope>-<slug>`, `fix/<scope>-<slug>`, `perf/<scope>-<slug>`, or `docs/<slug>`.
3. **Follow [AGENTS.md](./AGENTS.md)** invariants — especially `Active Core <= 12.0 GiB`, `0.00 MB` swap, `diff_bits == 0` for kernel rewrites, `12/12` `pi-agent`, `64K` needle `PASS **91847**`, `12/12 < 2,000 ms` TTFT, and frozen `evonwork-v1` contract compatibility.
4. **Run the full local gate**: `make ci` (plus `make test-gguf-real` when touching `evon-gguf`, and the 6 official Rust acceptance suites in `crates/evon-metal/examples/` when touching kernels or scheduling).
5. **Commit with Conventional Commits** (`feat(metal): ...`, `perf(kv): ...`, `docs: ...`, etc.).
6. **Open a PR** filling out `.github/PULL_REQUEST_TEMPLATE.md` and attaching sanitized dual-host benchmark JSONs when changing kernels, KV, MTP, or scheduling.

## Code Quality Bar

- `cargo fmt --all -- --check` must pass.
- `cargo clippy --workspace --all-targets -- -D warnings` must pass.
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` must pass.
- `make metal-check` (`-std=metal3.2 -Wall -Wextra -Werror`) must pass for all 8 `.metal` shaders.
- `cargo test -p evon-server --test lts_evonwork_contract --locked` must pass (`4/4`).
- **Release Documentation Parity (`PRIN-DOC-SYNC`)**: every release **must** update all relevant documentation (`README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `AGENTS.md`, `CLAUDE.md`, `llms.txt`, `SECURITY.md`, `docs/*`, `experiments/REPORT.md`, `experiments/manifest.json`), prune obsolete docs/sections, ensure zero broken relative links or stale `[Unreleased]` / legacy claims, and pass external developer review standards.
- All new public items need concise doc comments; all `unsafe` blocks require a `// SAFETY:` rationale.
- Never commit personal absolute paths, tokens, or multi-gigabyte model files.
