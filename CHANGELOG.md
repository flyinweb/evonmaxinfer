# Changelog

All notable changes to `evonmaxinfer` follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Wave 10 Stage 1 tail-fusion kernels: `EVDN` (`kernel_evon_rms_norm_sigmoid_mul` — 30L DeltaNet `RMSNorm + sigmoid(z) *`) and `EVFM` (`kernel_evon_ffn_merge_gated` — 40L FFN `moe + shexp * sigmoid(sg)`) with CPU references in `evon-core`, Metal kernels + live M1 Max GPU parity tests in `evon-metal`, and empirical `321.3 GB/s` bandwidth-ceiling & barrier-count profiling in `experiments/REPORT.md` (`1,909 -> 1,769` dispatches/tok, `42.85 -> 43.18 t/s`, `192/192` parity).
- Bounded concurrency control and 2:1 tool-followup priority queue (`evon-server::queue`) with fast-fail HTTP `429 queue_full` + `Retry-After`, configurable `--queue-timeout-ms` (`503 queue_timeout`), zero-leak RAII SSE stream permit guards, and graceful `Ctrl-C`/`SIGTERM` shutdown.
- Multi-user and multi-key API authentication (`evon-server::auth`) with `evk_` 256-bit CSPRNG keys, pure-Rust SHA-256 digest-only storage, constant-time comparison (`subtle`), atomic `0o600` persistence, per-key sliding-window RPM and `max_inflight` quotas, `/admin/keys` & `/admin/usage` endpoints (fail-closed), tenant-isolated `prompt_cache_key` derivation, and Prometheus queue/auth/per-key metrics.

## [0.1.17] - 2026-12-29

### Added
- **Open TTFT Acceleration Framework (`EvonTtftFramework`)**: `AgentFrameworkAdapter` trait, `--ttft-config` JSON manifest, `POST /v1/ttft/warmup`, `GET /v1/ttft/status`, auto-anchor promotion, runtime `EVON_PI_PACKAGE_DIR` `<docs>` discovery, `10` sanitized embedded cartridges (`dsh-tools23-low` / `evonwork-tools23-low`), lossless `<system-reminder>` static/policy hoisting past token-4991 BPE boundary, and early tool-call SSE header streaming (`QwenSseFramer`).
- **`EVONSNAP` v2 NVMe Streaming Prefix Pool (`evon-kv`)**: `64`-tok-aligned (`2*BATCH_MAX`) paired `GDN + QSA + blk.40 MTP` atomic checkpoints (`66,213,888 B` fixed state), `0o600` temp files, symlink rejection, CRC32, `32 B` fingerprint, `canonical_scope_tag`, `20 GiB` LRU pool, and macOS `fcntl(F_NOCACHE, 1)` direct streaming eliminating `329.81 MB` UBC swap spike on `16 GB` RAM (`swap_delta = 0.00 MB`).
- **Phase-1 Bare-Metal Multi-Chip Specialization (`PRIN-PERF-SPECIALIZE`)**: strict `ChipProfile::{M2Max38c, M1Pro14c}` (removed dead `GenericAppleGpu` fallback per `OCC-027-01`), zero-overhead multi-view `ShardWeights` + `WeightSource` (`1` view on `96 GB` M2 Max; `2` overlapping views with `384 MiB` overlap on `16 GB` M1 Pro `max_buffer_length = 8.880 GiB`), `ensure_cb_completed()` command-buffer status checks, and `M1Pro14c` 4-slot working-set cap (`kv_budget_gib = 10.30` -> `slot_ctx = 41,600`, `mtp_ctx = 256` when `max_slots > 1`).
- **Dual-Host Acceptance (`scripts/accept_real_agents.py`, `bench_ttft_harnesses`, `docs/TTFT_FRAMEWORK.md`)**: `12/12` `bench_ttft_harnesses` `< 2,000 ms` (`diff_bits == 0`, up to `38.44×` speedup) and live 3-agent CLI `ALL_OK=True` on both Apple M2 Max (`96 GB`: `pi-agent 653.82 ms`, `dsh 652.30 ms`, `evonwork 616.82 ms`) and remote physical Apple M1 Pro `14c` (`16 GB`: `pi-agent 1,342.14 ms`, `dsh 1,567.26 ms`, `evonwork 1,407.05 ms`), `active_core <= 10.55 GiB`, `swap_delta == 0.00 MB`, `0`-line Metal shader diff (`8/8` Metal 3.2 shaders, `0` warnings).

### Changed
- `probe_metal_bw` and `bench_stage2c4b_concurrent` now derive nominal DRAM bandwidth (`200 GB/s` M1/M2 Pro vs `400 GB/s` Max) and chip-specific `slot_ctx` assertions dynamically, logging `max_buffer_length` and `recommended_max_working_set_size`.

### Removed
- Removed unused `ChipProfile::GenericAppleGpu` fallback variant (`OCC-027-01`).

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
