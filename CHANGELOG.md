# Changelog

All notable changes to `evonmaxinfer` follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Wave 10 Stage 1 tail-fusion kernels: `EVDN` (`kernel_evon_rms_norm_sigmoid_mul` — 30L DeltaNet `RMSNorm + sigmoid(z) *`) and `EVFM` (`kernel_evon_ffn_merge_gated` — 40L FFN `moe + shexp * sigmoid(sg)`) with CPU references in `evon-core`, Metal kernels + live M1 Max GPU parity tests in `evon-metal`, and empirical `321.3 GB/s` bandwidth-ceiling & barrier-count profiling in `experiments/REPORT.md` (`1,909 -> 1,769` dispatches/tok, `42.85 -> 43.18 t/s`, `192/192` parity).
- Bounded concurrency control and 2:1 tool-followup priority queue (`evon-server::queue`) with fast-fail HTTP `429 queue_full` + `Retry-After`, configurable `--queue-timeout-ms` (`503 queue_timeout`), zero-leak RAII SSE stream permit guards, and graceful `Ctrl-C`/`SIGTERM` shutdown.
- Multi-user and multi-key API authentication (`evon-server::auth`) with `evk_` 256-bit CSPRNG keys, pure-Rust SHA-256 digest-only storage, constant-time comparison (`subtle`), atomic `0o600` persistence, per-key sliding-window RPM and `max_inflight` quotas, `/admin/keys` & `/admin/usage` endpoints (fail-closed), tenant-isolated `prompt_cache_key` derivation, and Prometheus queue/auth/per-key metrics.

## [0.1.0] - 2026-12-25

### Added
- Multi-crate production Rust + Metal workspace: `evon-core`, `evon-gguf`, `evon-metal`, `evon-kv`, `evon-sampler`, `evon-server`.
- Deterministic `HyperHadamard256` CPU reference and Metal kernels (`fwd`, `inv`, `inv_gated`) matching C++/Metal Rademacher signs bit-for-bit.
- Decode mega-fusion Metal kernels (`EVHC` HC `lo_inject`, `EVBA` DeltaNet `beta/gate`) and Velox `SelectionVector` QSA kernel.
- Zero-copy `memmap2` GGUF v3 parser with bounded 64 MiB LRU `pread` `EngramPleCache`.
- `EVONSNAP` binary NVMe prefix snapshot engine with CRC32 checksum and atomic write-then-rename.
- Anti-overthinking `ReasoningBudgetSampler` (in-`<think>` 8-gram repetition loop early-exit, UTF-8 safe forcing, multi-block re-arm) and `ToolCallCircuitBreaker`.
- `axum` OpenAI-compatible HTTP server with Prometheus `/metrics` (`proc_pid_rusage` physical memory watchdog on macOS).
- Full code-agent friendly standards (`AGENTS.md`, `CLAUDE.md`, `llms.txt`, `Makefile`, `experiments/manifest.json`) and GitHub Actions CI/CD.
- Archived Waves 0–9 C++/Metal reference benchmarks, 64K KLD gate, 16-case `pi-agent` accuracy suite, and 80K qualification data.
