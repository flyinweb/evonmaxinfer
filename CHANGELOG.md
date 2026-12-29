# Changelog

All notable changes to `evonmaxinfer` follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Wave 10 Stage 1 tail-fusion kernels: `EVDN` (`kernel_evon_rms_norm_sigmoid_mul` — 30L DeltaNet `RMSNorm + sigmoid(z) *`) and `EVFM` (`kernel_evon_ffn_merge_gated` — 40L FFN `moe + shexp * sigmoid(sg)`) with CPU references in `evon-core`, Metal kernels + live M1 Max GPU parity tests in `evon-metal`, and empirical `321.3 GB/s` bandwidth-ceiling & barrier-count profiling in `experiments/REPORT.md` (`1,909 -> 1,769` dispatches/tok, `42.85 -> 43.18 t/s`, `192/192` parity).
- Bounded concurrency control and 2:1 tool-followup priority queue (`evon-server::queue`) with fast-fail HTTP `429 queue_full` + `Retry-After`, configurable `--queue-timeout-ms` (`503 queue_timeout`), zero-leak RAII SSE stream permit guards, and graceful `Ctrl-C`/`SIGTERM` shutdown.
- Multi-user and multi-key API authentication (`evon-server::auth`) with `evk_` 256-bit CSPRNG keys, pure-Rust SHA-256 digest-only storage, constant-time comparison (`subtle`), atomic `0o600` persistence, per-key sliding-window RPM and `max_inflight` quotas, `/admin/keys` & `/admin/usage` endpoints (fail-closed), tenant-isolated `prompt_cache_key` derivation, and Prometheus queue/auth/per-key metrics.

## [0.1.19] - 2026-12-29

### Changed
- **Async Mid-Loop Rollback & Zero-Alloc Host Buffers (`crates/evon-metal/src/engine.rs`, `batch.rs`, `0` new Metal PSOs)**:
  - Removed blocking `cb_rb.wait_until_completed()` between rollback blit and independent `blk.40` MTP encoding (FIFO-ordered on the serial `MTLCommandQueue`, `ensure_cb_completed()` checked after the next CB wait, and drained unconditionally on all loop exits including `EOS`, `max_tokens`, `max_ctx`, and `Err`). Stage-1 dual-host AB/BA: `-0.327 ms (-13.95%)` M2 Max / `-0.372 ms (-7.39%)` M1 Pro per rejected step (`LAW-037`).
  - Added zero-copy `Qwen4BatchScratch::h_out_slot_slice` and reused `ver_toks` across decode steps, pruning dead `copy_prev_h_to_slice` (`OCC-029-01`).
  - Preserved exact `v0.1.18` AIMD schedule so token trajectories remain bit-identical (`733/852` `pi_agent_native`, `12/12` on both hosts).

### Documented Falsifications
- `LAW-036`: Early command-buffer splitting excluded (Rust CPU encode is only `0.21-0.31 ms` vs `0.47-0.68 ms` commit/wake overhead and `12.0-22.8 ms` GPU).
- `LAW-038`: 4-gram pure-SAM + tail grafting pruned (`OCC-029-01`) after dual-host AB/BA showed regression (`-8.7%..-20.3%` e2e/pi-agent, `86.0% -> 78.0%` acc, `64K` `83.80 -> 40.84 tok/s`) because `MemoryLake-Agent-IQ1` `blk.40` MTP already achieves `86%-100%` acceptance.
- `LAW-039`: Wall-clock `Instant::now()` speculative width control and altered `next_adaptive_k` backoff pruned after tripping `LAW-010` on `anti_overthinking_8gram_loop` across `B=4..6` MMA boundaries (`11/12` M2 Max, `10/12` M1 Pro).

## [0.1.18] - 2026-12-29

### Changed
- **Native 16-bit `ushort4` `Q5_K` `u16m` + `half4` (`evon_batch.metal`, 0 new PSOs)**:
  - Upgraded `kernel_evon_mm_q5_k_l1_nr2_b1` and `kernel_evon_mm_q5_k_frspec_l1_nr2_b1` in place to native 16-bit `ushort4` `qh` loads merged directly into `q1/q2` (`8` `dot()` calls vs `16`, eliminating `8` `uchar4->float4` converts and `8` muls; `max_tg 576->640`).
  - Upgraded `kernel_evon_mm_q5_k_l1_nr2_t<BT>` (`b2`/`b3`) in place to `u16m` + exact `half4` weight staging (`max_tg 512->576` at `B=2`, keeping `if (t < args.n_tok)` guarded per `LAW-032`).
  - Aligned `b1`/`frspec` and `b2`/`b3` to the exact same single-block `pos/neg` `fma` tree (`second-half-first` in `b2`/`b3`), guaranteeing cross-batch `diff_bits == 0` between `B=1` and `B=2/3` AND preserving `B=1` vs `B=4` (`4/4 + 3/3 + 4/4`) concurrent parity.
- **Dedicated Zero-SRAM `Q4_K` `ushort4` `blk.40` MTP MoE (`evon_moe_iq.metal`, 0 new PSOs)**:
  - Replaced `kernel_evon_moe_gate_up_silu` in place with dedicated zero-SRAM L1-shared `Q4_K` `ushort4` (`ng = top_k * ceil(n_ff/4) = 1024`, `tpg = 128`, `max_tg 576->768`, `16 KiB -> 0 KiB` TG SRAM; Stage-2 AB/BA `-36.59%` M2 Max / `-47.41%` M1 Pro).
  - Replaced `kernel_evon_moe_down_merge` in place with dedicated `256 B` SRAM half-warp-16 `Q4_K` `ushort4` (`ng = ceil(n/8) = 256`, `tpg = 128`, `max_tg 448->832`, `5.1 KiB -> 256 B` TG SRAM; Stage-2 AB/BA `-66.69%` `3.00×` M2 Max / `-76.25%` `4.24×` M1 Pro).
  - Added `debug_assert_eq!(args.dtype, 12)` guards on the `moe.rs` `Q4_K` fallback arms and a cross-batch `Q5_K B=1 vs B=2/3 tok0 diff_bits == 0` unit test in `batch.rs`.

### Removed
- **Occam dead-code prune (`OCC-028-01`, `387 insertions / 733 deletions = -346 net LOC`, `0` new PSOs)**:
  - Deleted dead polymorphic `IQ1`/`IQ2` branches & TG LUTs inside `kernel_evon_moe_gate_up_silu`/`down_merge` plus 5 superseded/unused helpers (`eviq_q4_k_row_dot_swiz`, `eviq_q4_k_row_dot_dev`, `eviq_gate_up_nr2_swiz_tg`, `eviq_gate_up_spec_impl`, `eviq_down_merge_spec_impl`) and unused `EVON_DTYPE_Q4_K`.
  - Removed obsolete `ChipProfile::mtp_moe_dn_ng` (`lib.rs`) after unifying `Q4_K` `moe_dn` grid to `n.div_ceil(8) = 256` on both Apple7 and Apple8.

### Verified (Interleaved 4-Leg `v0.1.17` vs `v0.1.18` AB/BA & 6-Suite Dual-Host Acceptance)
- **Apple M2 Max (`38c`, `96 GB`, Metal 3.2)** *(AB/BA ran with `XProtectRemediatorAdload` `97.3% CPU`, `loadavg 9.39`)*:
  - `b1_p64`: `qsa_qkv 0.424->0.408 ms (-3.87%, 318.4 GB/s)`, `qsa_out 0.192->0.183 ms (-4.51%, 314.5 GB/s)`, `head 1.114->1.062 ms (-4.62%, 333.4 GB/s)`, `sum 6.751->6.730 ms (-0.32%)`, `full 11.646->11.740 ms (+0.80%` gap drift under host load).
  - `b2_p64`: `qsa_qkv 0.603->0.558 ms (-7.42%, 232.5 GB/s)`, `qsa_out 0.272->0.252 ms (-7.17%, 228.6 GB/s)`, `head 1.593->1.465 ms (-8.01%, 241.8 GB/s)`, `full 14.990->14.914 ms (-0.50%)`.
  - `b3_p64` (known parity tradeoff, tracked as `FRN-019`): `pos1/neg1` register pressure for `diff_bits == 0` single-block `pos/neg` adds `+0.146 ms` on `head` (`1.929->2.075 ms`), `+0.058 ms` on `qsa_qkv`, `+0.010 ms` on `qsa_out`, `full 19.155->19.501 ms (+1.81%)`.
  - `e2e adaptive`: `coding_lru 101.75->112.23 (+10.30%)`, `reasoning_low 76.81->80.75 (+5.13%)`, `tool_call_read 112.27->116.98 (+4.19%)`, `24/24` parity (`B1+B2`); `mtp_b1 pos_64 1.998->1.663 (-16.77%)`, `pos_4k 2.087->2.426 (+16.24%` noisy legs under contention), `ctx_64k 2.121->1.906 (-10.13%)`.
  - `eval_pi_agent_native`: `12/12` (`B1+B2`, `mtp=733/852`), `113.02->114.50 tok/s (+1.31%)`; `eval_longctx_64k`: `PASS` (`83.80 tok/s`, `196.9s`); `concurrent`: `4/4 + 3/3 + 4/4` (`0` starvation); `bench_ttft_harnesses`: `12/12 < 2,000 ms` (`394.9..927.3 ms`, `diff_bits == 0`); `active_core <= 11.720 GiB`, `swap_delta == 0.00 MB`.
- **Remote `Apple M1 Pro` (`14c`, `16 GB`, Metal 4)** *(idle `loadavg 1.47`)*:
  - `b1_p64`: `full 22.429->22.173 ms (-1.15%)` | `qsa_qkv -4.73% (117.3 GB/s)`, `qsa_out -4.54% (118.5 GB/s)`, `head -4.71% (118.0 GB/s)`.
  - `b2_p64`: `full 32.188->31.585 ms (-1.87%)` | `qsa_qkv -9.17% (85.6 GB/s)`, `qsa_out -7.47% (84.5 GB/s)`, `head -9.31% (86.1 GB/s)`.
  - `b3_p64`: `full 42.287->42.169 ms (-0.28%)` | `qsa_qkv -1.46% (63.5 GB/s)`, `qsa_out -8.08% (66.0 GB/s)`, `head -2.03% (64.0 GB/s)`.
  - `mtp_b1`: `pos_64 4.047->3.720 (-8.07%)`, `pos_4k 4.122->3.789 (-8.08%)`, `ctx_64k 4.177->3.847 (-7.89%)`.
  - `e2e`: `12/12` workloads faster (`coding_lru adaptive 54.99->56.29 +2.35%`, `reasoning_low adaptive 44.49->45.08 +1.33%`, `tool_call_read adaptive 60.29->61.52 +2.04%`), `24/24` parity (`B1+B2`).
  - `eval_pi_agent_native`: `12/12` (`B1+B2`, `mtp=733/852`), `53.81->57.06 tok/s (+6.04%; note A2 long_ctx_4k dip amplified mean delta, B1 single-pass=55.51 tok/s)`; `eval_longctx_64k`: `PASS **91847**` (`29.94 tok/s`, `413.4s`); `concurrent`: `4/4 + 3/3 + 4/4` (`0` starvation, `dec_agg=67.37 tok/s`); `bench_ttft_harnesses`: `12/12 < 2,000 ms` (`747.1..1811.0 ms`, `diff_bits == 0`); `active_core <= 10.540 GiB`, `swap_delta == 0.00 MB`.
- **Quality Gates**: `8/8` Metal 3.2 shaders (`0` warnings), `fmt`, `clippy -D warnings`, `doc -D warnings`, `cargo test --workspace --offline`, hygiene (`0` leaks), `evonwork` clean.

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
