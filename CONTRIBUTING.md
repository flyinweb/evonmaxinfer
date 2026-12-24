# Contributing to EvonMaxInfer

Thank you for contributing to `evonmaxinfer`! We follow strict production-grade Rust, Metal, and reproducible-experiment standards.

## Workflow

1. **Open or claim an Issue** using the structured templates in `.github/ISSUE_TEMPLATE/`.
2. **Create a focused branch**: `feat/<scope>-<slug>`, `fix/<scope>-<slug>`, `perf/<scope>-<slug>`, or `docs/<slug>`.
3. **Follow [AGENTS.md](./AGENTS.md)** invariants — especially `Active Core <= 12.0 GiB`, `0.0 MB` swap, `100%` parity, and `64K KLD <= 0.04`.
4. **Run the full local gate**: `make ci` (and `make test-gguf-real` when touching `evon-gguf`).
5. **Commit with Conventional Commits** (`feat(metal): ...`, `perf(kv): ...`, etc.).
6. **Open a PR** filling out `.github/PULL_REQUEST_TEMPLATE.md` and attaching A/B experiment JSON when changing kernels or scheduling.

## Code Quality Bar

- `cargo fmt --all -- --check` must pass.
- `cargo clippy --workspace --all-targets -- -D warnings` must pass.
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` must pass.
- All new public items need concise doc comments; all `unsafe` blocks require a `// SAFETY:` rationale.
- Never commit personal absolute paths, tokens, or multi-gigabyte model files.
