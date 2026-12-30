# Changelog

All notable changes to `evonmaxinfer` follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.36] - 2026-12-30

### Added & Changed (`FRN-050`, `PRIN-FIRST` / `PRIN-PARETO` / `PRIN-PERF-SPECIALIZE` — `+29` PSOs -> `229`, `phase_arena -24.25 MiB` vs unaliased @ `B=1024`)
- **Single-Slot `PREFILL_BATCH_MAX = 1024` + Zero-Extra-VRAM `phase_arena` Aliasing (`crates/evon-metal/src/batch.rs`, `engine.rs`)**:
  - Enabled `B=128..1024` chunked prefill strictly for single-slot engines (`batch.batch_cap > BATCH_MAX && n_tok >= BATCH_MAX`), keeping multislot `batch_cap == 128` uniform FP32 across both `step_multislot` and `generate_with_callback` (`cross_slot_max_abs = 0.000e0`, `4/4+3/3+4/4` bit-exact CoW).
  - Consolidated disjoint phase temporaries into `phase_arena` (`18,560 f32/tok` @ `B>=256`, **`-24.25 MiB`** vs unaliased `24,768 f32/tok` @ `B=1024`, `~175 MiB` net vs `v0.1.35` `B=128`; `0 B` added on 4-slot concurrent `batch_cap=128`) with zero-extra-VRAM `f16` staging aliases (`hc_x_f16`, `gdn_mixed_f16`, `gdn_out_f16`, `qsa_mixed_f16`, `qsa_attn_gated_f16`, `shexp_mid_f16`).
- **`half8x8 -> float8x8` MMA Prefill Across Dense `Q4_K`/`Q5_K`/`Q8_0`, QSA & `blk.40` MTP (`evon_batch.metal`, `evon_qsa_ple.metal`, `batch.rs`, `qwen4.rs`)**:
  - Generalized dense `Q4_K`/`Q5_K` tiled MMA (`kernel_evon_mm_k_h16_tiled_t<IS_Q5K, N_TILE, BT>`) to **`32x128`** for `n_tok >= 128` (**`0.000e0` bit-exact** vs `32x64`; `-0.69 s` M1 Pro / `-0.07 s` M2 Max @ `27.7K`), plus `hc_down`/`hc_up_mix`/`router_shexp`/`shexp_dn`/`mtp_eh_proj` `h16` direct-X kernels.
  - Added `kernel_evon_qsa_gqa_grouped_h16_5q_t` (`7.97 KiB` TG SRAM, FP32 online softmax, `n_splits=8`) and `kernel_evon_qsa_idx_score_h16_mma_t` (`13.25 KiB` TG SRAM).
- **Direct-L1 MoE LUT + Pre-Unpacked `IQ1_S` `half4` LUT + Fused Single-Pass `IQ2_XXS` GU + M1 Pro Adaptive Hybrid `16x32` (`evon_moe_iq.metal`, `moe.rs`)**:
  - Eliminated 6–10 KiB TG SRAM LUT copies inside `h16` MoE kernels (`ev36_deq_*_l1`), added 32 KiB pre-unpacked `IQ1S_GRID_GPU` `half4` pair LUT (`iq1s_lut_h4_buf`, branchless indexing), and fused `IQ2_XXS` GU into a single pass (`5.625 KiB` SRAM, halving barriers on 16/40 GU layers).
  - Added **`16x32` (`K_STEP=64`, `tpg=128`, `stride=72` 16B-aligned, `9.0 / 6.75 KiB` SRAM)** and zero-atomic `encode_sort_mma16_b1024_mode` (`mode=2` hybrid: `m_tok > 16 -> 16x32`, remainder `1..=16 -> 32x16`). Specialized per chip (`moe_h16_mode`): **`M2Max38c -> 0` (`32x16_l1`, `13.96 -> 12.27 s`, `-12.1%`)** and **`M1Pro14c -> 2` (`hybrid`, `39.20 -> 33.48 s`, `-14.6%`, `gu 25.90 -> 21.14 s`)**.
- **EvonWork Issue `#39` Tool-Parser / SSE Guardrails (`crates/evon-sampler/src/{lib,tool_parser}.rs`, `crates/evon-server/src/{backend,native_backend}.rs`)**:
  - Hardened streaming SSE framing (`issue39_sse_framer_emits_no_stub_on_invalid_tool_call`) so invalid/malformed tool calls never emit empty argument stubs or leak raw boolean XML.
- **Bug Fix**: Restored field base offsets on 14 `multislot` `phase_arena` call sites (`qkvz_at`, `ba_at`, `gdn_out_at`, `q_full_at`, `k_at`, `v_at`, `idx_q_raw_at`, `idx_k_raw_at`) caught by `bench_stage2c4b_concurrent` Test 0.

### Falsified & Pruned (`PRIN-OCCAM` / `PRIN-EXPLAIN`, Honest Dual-Host Rejections)
- **`wy16_mma_t512` / `wy16_mma_t256` (Chunkwise WY-GDN `BT=16`)**: `t512` hit Apple7/8 `max_tg=384 < 512` (silent no-op); `t256` passed 7/7 parity (`max_tg=384 >= 256`) but regressed `3_gdn_conv_ssm_30L` **`+90.7%` (M2 Max) / `+70.2%` (M1 Pro)**. Reverted.
- **Dense `Q4_K`/`Q5_K` `64x128`**: Regressed **`+6.12 s` (M1 Pro) / `+2.36 s` (M2 Max)** vs `32x128`. Dropped.
- **MoE `32x32_t256` / `32x32_t128` / `gx_mode`**: `gx_mode` had zero effect on M1 Pro; `tile16` (`32x16`) beat both `32x32_t128` and `32x32_t256` on both Macs (`M2 Max 14.43 vs 14.71 / 16.33 s`; `M1 Pro 39.20 vs 40.98 / 45.72 s`). Removed unused `32x32` kernels.
- **QSA `n_splits < 8`**: `n_splits=8` won monotonically on both Macs (`M2 Max: 8.49/9.13/9.72/10.24 s`; `M1 Pro: 24.35/24.40/25.51/28.73 s` during `2048`-pool sweep).
- **`group4_h16` (`G=4` Cross-Token Pooled-KV FlashQSA)**: Passed 7/7 parity (`rel_rms 4.7e-8..2.1e-7`, `linear==paged`, real semantic overlap `2.78x` @ `seq_pos=5120`), **but regressed perf on both Macs (`M2 Max 0.76x–0.81x`: `3.20–3.40 vs 2.59 s`; `M1 Pro 0.77x–0.79x`: `8.68–8.86 vs 6.86 s`)** because Apple Silicon L2 already caches overlapping pools. Fixing the profiler's `n_top_pool` bug (`2048 -> 512`) also proved `5d_qsa_gqa` is only `7.1%` of total runtime (real 80.8% bottleneck: MoE + Dense + HC). Cleanly reverted.

### Verified (`135` Workspace Tests Passed + `2` Ignored, True-Cold 32K + `14/14` Acceptance Suites, All `CLEAN`, `swap_delta == 0.00 MB`)
- **True-Cold 32K (`cached=0`, `32K` ctx, excluding server startup, no warmup — beats legacy `v0.11.1` on BOTH physical Macs!)**:
  - **Apple M2 Max (`96 GiB`)**: Agent (`27,688` tok) **`39.312 s`** (`704.31 tok/s`, dec `103.95`, **`-30.503 s / 1.78x` vs `v0.1.35`**, **`-7.814 s` vs `v0.11.1`**); Code (`27,738` tok) **`41.779 s`** (`663.93 tok/s`, dec `142.63`, **`-34.284 s / 1.82x` vs `v0.1.35`**, **`-8.446 s` vs `v0.11.1`**); `core 10.439 GiB`, `swap_delta 0.0 MB`, `grade=True`.
  - **Apple M1 Pro (`16 GiB`)**: Agent (`27,688` tok) **`93.274 s`** (`296.85 tok/s`, dec `40.04`, **`-39.344 s / 1.42x` vs `v0.1.35`**, **`-3.879 s` vs `v0.11.1`**); Code (`27,738` tok) **`93.892 s`** (`295.43 tok/s`, dec `57.23`, **`-4.719 s` vs `v0.11.1`**); `core 10.430 GiB`, `swap_delta 0.0 MB`, `grade=True`.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `profile` `b32_p64 65.913` / `b32_p4096 70.819` / `b64_p64 136.754` / `b64_p4096 140.797` / `b128_p64 242.089 (528.7 tok/s)` / `b128_p4096 258.303 ms (495.5 tok/s)`, `e2e` `12/12` parity (`pre64 163.6 ms / 391.1 tok/s`, `pre512 892.2 ms / 573.9 tok/s`, **`pre2048 2,714.6 ms / 754.4 tok/s`**, **`pre4096 5,534.3 ms / 740.1 tok/s`**, `coding_lru 128.20`, `tool_call_read 134.40`, `reasoning_low 93.79`), **`64K` `PASS **91847**` (`666.36 tok/s`, `109.39 s` TTFT, `dec 99.80 tok/s`, `mtp=5/5`)**, **`pi_agent_native` `12/12` avg `124.95 tok/s` (best `156.61`, `737/862 [85.5%]`, `prefix_cache 73.1 ms / 8.36x / parity=true`)**, `concurrent` `0.000e0` iso / `4/4+3/3+4/4` (`conc 87.06 / 1.39x`, `dec_agg 146.71 / 1.77x`, `starv=0`, CoW `true`, `core 11.785 GiB`), **`ttft_harnesses` `12/12` (`149.1..595.4 ms`, max `29.62x`, `db=0`)**, **`evonwork_lts` `ALL PASS` (`#30: 146.7..425.4 ms`, `#31: 141.9 ms`, `#32: 27/27 + 1/1`, `#34: 131.98 / 73.03 / 107.11 tok/s OK`, `startup=23,190.8 ms`)**, `core 10.282–11.785 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `profile` `b32_p64 162.070` / `b32_p4096 169.724` / `b64_p64 301.628` / `b64_p4096 315.923` / `b128_p64 556.964 (229.8 tok/s)` / `b128_p4096 582.875 ms (219.6 tok/s)`, `e2e` `12/12` parity (`pre64 327.4 ms / 195.5 tok/s`, **`pre512 1,722.1 ms / 297.3 tok/s`**, **`pre2048 6,368.7 ms / 321.6 tok/s`**, **`pre4096 12,863.8 ms / 318.4 tok/s`**, `coding_lru 56.22`, `tool_call_read 61.52`, `reasoning_low 46.20`), **`64K` `PASS **91847**` (`298.52 tok/s`, `244.17 s` TTFT, `dec 29.78 tok/s`, `mtp=5/5`)**, **`pi_agent_native` `12/12` avg `58.44 tok/s` (best `69.25`, `737/862 [85.5%]`, `prefix_cache 159.1 ms / 7.18x / parity=true`)**, `concurrent` `0.000e0` iso / `4/4+3/3+4/4` (`conc 38.59 / 1.33x`, `dec_agg 67.96 / 1.59x`, `starv=0`, CoW `true`, `core 10.543 GiB`), **`ttft_harnesses` `12/12` (`309.4..1,255.5 ms`, max `27.82x`, `db=0`)**, **`evonwork_lts` `ALL PASS` (`#30: 342.9..853.3 ms`, `#31: 312.0 ms`, `#32: 27/27 + 1/1`, `#34: 63.13 / 43.89 / 45.61 tok/s OK`, `startup=54,291.2 ms`)**, `core 10.273–10.796 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.35] - 2026-12-30

### Added & Changed (`FRN-049`, `LAW-062`, `PRIN-FIRST` / `PRIN-PARETO` — `0` New PSOs -> Stays `200`, `0 B` Extra GPU VRAM, `0` New Crate Deps)
- **`EngramPleCache` `O(1)` Flat-Slab Intrusive LRU & `hashbrown 1M` Bucket Cap (`crates/evon-gguf/src/ple.rs`, `crates/evon-gguf/src/lib.rs`)**:
  - Replaced the `VecDeque::iter().position() + remove()` (`O(n)`) + `HashMap<usize, Vec<u8>>` LRU with an `O(1)` flat-slab intrusive doubly-linked-list LRU + `HashMap<u32, u32>` backed by a single contiguous byte arena.
  - Capped the default `64 MiB` Qwen4 Shard 2 PLE table (`10.729 GiB`, `dims=(128, 160003584)`, `dtype=IQ4_NL(20)`, `data_start=192`, `row_bytes=72 B`) at `HASHBROWN_1M_SAFE_CAP = 917_504` rows (avoiding `hashbrown`'s `7/8` doubling cliff at `917,505`: old `932,067` -> `2M` buckets vs new `917,504` -> `1M` buckets), cutting measured heap delta by **`-20.77 MiB` (M2 Max) / `-43.12 MiB` (M1 Pro)** while accelerating full-cache LRU hits **`1,130.0x` (M2 Max: `185,330.2 -> 164.0 ns/hit`) / `1,186.6x` (M1 Pro: `186,599.1 -> 157.2 ns/hit`)**.
- **`QD=8` Parallel Deduplicated `pread` & Sequential-Order LRU Commit (`crates/evon-gguf/src/ple.rs`, `crates/evon-metal/src/engine.rs`)**:
  - Added `prefetch_rows_parallel` (`DEFAULT_PREAD_WORKERS = 8`, `PARALLEL_PREAD_MIN_MISSES = 8`, `0` extra FDs) + `peek_row` + `max_rows`, reading unique cold Shard 2 rows concurrently and committing them to the LRU in deterministic sequential request order (**exact eviction order & `diff_bits == 0`**).
  - Kept `F_NOCACHE` **OFF** in production so XNU Unified Buffer Cache continues serving free warm cross-process hits (`0.44–1.24 us/row`); `open_nocache_for_bench` uses zero-dependency `extern "C" fn fcntl` solely for cold-NVMe micro-benchmarking. Fixed stale doc comment in `ple.rs`.
  - Added `gather_ple_batch_slot0` and wired `prefetch_rows_parallel` across all 3 batch sites (`prefill_chunks_range`, `step_multislot`, MTP verify loop), plus the `1`-LOC `self.flush_mtp_sync_chunks(BATCH_MAX - crate::SNAP_MAX - 1);` deferred-sync guard (`crates/evon-metal/src/engine.rs:3242`).
  - Added 2 unit tests: `o1_lru_and_parallel_prefetch_match_serial_eviction_and_bytes` and `hashbrown_1m_bucket_cap_applies_to_64mib_qwen4_table` (`evon-gguf`: `11` passed + `2` ignored; workspace total: **`126` passed + `2` ignored**).

### Skipped & Self-Vetoed (`v0.1.34` — `FRN-047`, `LAW-061`)
- **Skipped release number `v0.1.34` (Phase-Aware Static MTP Width Capping)**: Warm-PLE interleaved AB/BA proved live AIMD `adaptive_k5` strictly beats static `<think>` caps (`k<=1/2`) on total `decode_ms`: M2 Max `7,316.4 ms` vs `p_cap1_h2 +503.8 ms (-6.44%)` / `p_cap2_h2 +164.0 ms (-2.19%)`; M1 Pro `13,780.4 ms` vs `p_cap1_h2 +396.0 ms (-2.79%)` / `p_cap2_h2 +98.2 ms (-0.71%)`. Both `h3_need2` and `p_t1_u8_h2` also failed `LAW-010` exact greedy parity on 256–384 token `<think>` tasks. Honestly self-vetoed and deleted.

### Verified (`126` Workspace Tests Passed + `2` Ignored, `0` Warnings, Stage-1 Dual-Host Micro-Bench & `14/14` Acceptance Suites, `swap_delta == 0.00 MB`)
- **Stage-1 Dual-Host `EngramPleCache` Micro-Benchmark (`parity=OK`)**:
  - **Test A (Full-cache LRU `917,504` vs `932,067`)**: M2 Max `185,330.2 -> 164.0 ns/hit` (**`1,130.0x`**), `phys_delta 112.92 -> 92.16 MiB` (**`-20.77 MiB`**); M1 Pro `186,599.1 -> 157.2 ns/hit` (**`1,186.6x`**), `phys_delta 128.27 -> 85.14 MiB` (**`-43.12 MiB`**). *(Measured heap savings are below the `~62.6 MiB` analytical worst-case [`145.1 -> 82.50 MiB`] because macOS libmalloc page coalescing and initial arena sizing differ from raw struct totals.)*
  - **Test B (`F_NOCACHE=1` Cold NVMe `QD=1 -> 2 -> 4 -> 8`, `parity=OK`)**: `B=128 (2,048 rows)`: M2 Max `214.91 -> 107.25 -> 51.52 -> 27.96 ms` (`13.65 us/row`, **`7.69x`**; warm UBC `1.17 -> 1.94 ms`); M1 Pro `213.34 -> 109.64 -> 56.92 -> 30.40 ms` (`14.84 us/row`, **`7.02x`**; warm UBC `0.91 -> 2.54 ms`). `n_ver=6 (96 rows)`: M2 Max `9.69 -> 5.04 -> 2.66 -> 1.45 ms` (**`6.68x`**); M1 Pro `9.73 -> 5.05 -> 2.63 -> 1.59 ms` (**`6.12x`**).
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `profile` `b32_p64 65.934 ms` / `b32_p4096 69.023 ms` / `b64_p64 121.547 ms` / `b64_p4096 138.549 ms` / `b128_p64 236.643 ms (540.9 tok/s)` / `b128_p4096 248.795 ms (514.5 tok/s)`, `e2e` `12/12` parity (`pre64 172.0 ms / 372.2 tok/s`, `pre512 1,043.4 ms / 490.7 tok/s`, `pre2048 4,080.4 ms / 501.9 tok/s`, `pre4096 8,323.0 ms / 492.1 tok/s`, `coding_lru 132.66`, **`tool_call_read 142.72`**, `reasoning_low 79.28`, `pos_64 mtp_b1 1.570 ms`), `64K` `PASS 91847` (`462.85 tok/s`, `157.48 s` TTFT, `dec 61.55 tok/s`, `mtp=4/4`), `pi_agent_native` `12/12` avg `122.47 tok/s` (best `156.83`, `730/851 [85.8%]`, `prefix_cache 83.3 ms / 7.63x / parity=true`), **`concurrent` `4/4+3/3+4/4` (`conc 85.62 / 1.46x`, `dec_agg 145.60 / 1.91x`, `starv=0`, CoW `true`, `core 11.805 GiB`)**, **`ttft_harnesses` `12/12` (`146.8..711.7 ms`, max `39.46x`, `db=0`)**, **`evonwork_lts` `ALL PASS` (`#30: 160.0..403.7 ms`, `pinned=8`, `#31` `work_after=143.2 ms` exact parity, `#32: 27/27 + 1/1 restart`, `#33 OK`, `#34: 118.82 / 76.60 / 100.72 tok/s OK`, `startup=32,754.4 ms`)**, `core 10.117–11.805 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `profile` `b32_p64 162.123 ms` / `b32_p4096 169.865 ms` / `b64_p64 301.935 ms` / `b64_p4096 315.919 ms` / `b128_p64 557.056 ms (229.8 tok/s)` / `b128_p4096 583.686 ms (219.3 tok/s)`, `e2e` `12/12` parity (**`pre64 322.7 ms / 198.3 tok/s`**, `pre512 2,331.3 ms / 219.6 tok/s`, `pre2048 9,318.6 ms / 219.8 tok/s`, `pre4096 18,862.7 ms / 217.1 tok/s`, **`coding_lru 56.45`**, **`tool_call_read 62.54`**, **`reasoning_low 45.53`**, `pos_64 mtp_b1 3.633 ms`), `64K` `PASS 91847` (`209.75 tok/s`, `347.50 s` TTFT, `dec 20.69 tok/s`, `mtp=4/4`), **`pi_agent_native` `12/12` avg `57.81 tok/s` (best `68.84`, `730/851 [85.8%]`, `prefix_cache 159.0 ms / 7.09x / parity=true`)**, **`concurrent` `4/4+3/3+4/4` (`conc 38.54 / 1.33x`, `dec_agg 68.00 / 1.59x`, `starv=0`, CoW `true`, `core 10.563 GiB`)**, **`ttft_harnesses` `12/12` (`326.2..1,422.0 ms`, max `39.45x`, `db=0`)**, **`evonwork_lts` `ALL PASS` (`#30: 342.5..797.0 ms`, `pinned=8`, `#31` `work_after=307.7 ms` exact parity, `#32: 27/27 + 1/1 restart`, `#33 OK`, `#34: 62.94 / 43.47 / 60.21 tok/s OK`, `startup=75,252.2 ms`)**, `core 10.112–10.623 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.33] - 2026-12-30

### Added & Changed (`FRN-046`, `PRIN-HARNESS-SPECIALIZE` — `0` New PSOs -> Stays `200`, `0 B` Extra GPU VRAM)
- **Unified Greedy Constrained `blk.40` MTP + Adaptive Spaced/Compact JSON FSM Syntax Drafting (`crates/evon-sampler/src/json_schema.rs`, `crates/evon-metal/src/engine.rs`, `crates/evon-server/src/native_backend.rs`)**:
  - Previously, all `json_schema`, `json_object`, and `tool_choice="none"` (`ban_tool_calls`) requests forced `draft_k = 0` (`B=1 target_only`). In `v0.1.33`, greedy requests (`temperature <= 0.0`) run unified `blk.40` MTP (`mtp_draft_k = 5`, `adaptive_mtp = true`) with exact per-slot constrained verification and exact deferred `blk.40` sync (`flush_mtp_sync_chunks(BATCH_MAX - SNAP_MAX - 1)`). `native_backend.rs` also raised `mtp_draft_k` from `2 -> 5` for **all** non-`target_only` HTTP requests (moving `evonwork_lts #34` from `38/40` -> `45/48`, `109.63 -> 123.53 tok/s` M2 Max / `54.09 -> 58.59 tok/s` M1 Pro). Stochastic (`temperature > 0.0`) and `force_target_only: true` (`#34`) remain strictly `target_only`.
  - Added `JsonConstraintAutomaton::propose_canonical_literal_bytes` with automatic spaced-vs-compact delimiter adaptation (defaults to `": "` and `", "`, adapts automatically once `":"` or `","` is observed) plus roundtrip/ban-tag/cloned-automaton checks before proposing `>= 2` CPU syntax tokens (`0.00 ms` GPU).
  - Added zero-copy `logits_slot_slice` (`crates/evon-metal/src/batch.rs`) and `is_allowed_token` `O(1)` GPU-argmax constrained fast path across all 3 greedy verification sites (`single-step`, `verify loop`, `bonus slot`), falling back to `pick_constrained` only when the raw GPU argmax is masked by the automaton or `ban_tool_calls` (**100% bit-exact `LAW-010`**).
  - Added unit test `canonical_literal_proposal_covers_nested_object_enum_utf8_and_dup` (`evon-sampler`: `13/13`).

### Pruned & Falsified (`FRN-045`, `LAW-060`, `OCC-043-01`, `PRIN-OCCAM`; Prior `v0.1.32` Self-Veto `LAW-059`)
- **Dual SAM Prompt-Lookup Decoding (`FRN-045`, `LAW-060`)**: Tested `min_match ∈ {2, 3, 6, 8}` across both hosts (`100% LAW-010` parity, `0.00 MB` swap), but naive prompt-lookup strictly regressed MTP acceptance vs native `blk.40` (`730/851 = 85.8%`): `mm=2 -> 693/1061 (65.3%, M2 -20.0% / M1 -10.4%)`, `mm=3 -> 700/979 (71.5%, M2 -14.4% / M1 -11.3%)`, `mm=6 -> 722/892 (80.9%, M2 -2.8% / M1 -3.5%)`, `mm=8 -> 715/884 (80.9%, M2 -4.9%)`. Cleanly deleted `sam.rs` and all `sam_*` hooks under `PRIN-OCCAM`.
- **Skipped release number `v0.1.32`**: Chunkwise WY FP32 GDN (`FRN-044`, `LAW-059`) passed unit tests (`diff_bits == 0` across `{32, 64, 128}`) and delivered `-2.16%` `pre4096` (`-408.4 ms`) on M1 Pro, but was honestly self-vetoed under `LAW-010` because `ContinuousBatchScheduler` prefills in `<= 16`-token chunks (`v6_bt16`).

### Verified (`124` Workspace Tests Passed + `2` Ignored, `0` Warnings, Dual-Host HTTP A/B & `14/14` Acceptance Suites, `swap_delta == 0.00 MB`)
- **Dual-Host Real HTTP Parity & Speedup (`v0.1.31` `target_only` vs `v0.1.33` `target_plus_mtp`, `evonmaxinfer-server --max-ctx 8192 --no-ttft-warmup --ttft-presets none`, `8/8` exact text & token-count parity)**:
  - **Apple M2 Max (`38c`, `96 GiB`)**: `strict_receipt_short` `dec_tps 68.7 -> 135.1 (1.97x, wall 665.2 -> 452.5 ms [1.47x], mtp 24/28 [85.7%])`; `strict_nested_review` `dec_tps 73.5 -> 148.3 (2.02x, wall 921.8 -> 637.8 ms [1.45x], mtp 35/35 [100.0%])`; `json_object_plan` `dec_tps 80.4 -> 100.9 (1.25x, wall 966.5 -> 813.7 ms [1.19x], mtp 37/54 [68.5%])`; `tool_choice_none_followup` `dec_tps 70.8 -> 103.8 (1.47x, wall 1,658.0 -> 1,248.7 ms [1.33x], mtp 52/79 [65.8%])`.
  - **Apple M1 Pro (`14c`, `16 GiB`)**: `strict_receipt_short` `dec_tps 39.7 -> 57.4 (1.45x, wall 1,578.0 -> 1,181.0 ms [1.34x], mtp 24/28 [85.7%])`; `strict_nested_review` `dec_tps 40.0 -> 66.9 (1.67x, wall 2,135.2 -> 1,552.8 ms [1.38x], mtp 35/35 [100.0%])`; `json_object_plan` `dec_tps 38.6 -> 46.7 (1.21x, wall 2,179.4 -> 1,842.1 ms [1.18x], mtp 37/54 [68.5%])`; `tool_choice_none_followup` `dec_tps 40.4 -> 49.7 (1.23x, wall 4,036.5 -> 3,326.5 ms [1.21x], mtp 57/80 [71.3%])`.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `profile` `b32_p64 67.027 ms (477.4 tok/s)` / `b32_p4096 69.080 ms (463.2 tok/s)` / `b64_p64 113.844 ms (562.2 tok/s)` / `b64_p4096 135.751 ms (471.5 tok/s)` / **`b128_p64 232.229 ms (551.2 tok/s)` / `b128_p4096 242.592 ms (527.6 tok/s)`**, `e2e` `12/12` parity (`pre64 150.1 ms / 426.3 tok/s`, `pre512 1,085.2 ms / 471.8 tok/s`, **`pre2048 4,021.5 ms / 509.3 tok/s`**, **`pre4096 8,267.4 ms / 495.4 tok/s`**, `coding_lru 133.54`, `tool_call_read 137.24`, `reasoning_low 83.53`, `pos_64 mtp_b1 1.557 ms`), `64K` `PASS 91847` (`463.34 tok/s`, `157.31 s` TTFT, `dec 61.18 tok/s`, `mtp=4/4`), `pi_agent_native` `12/12` avg `124.27 tok/s` (best `161.80`, `730/851 [85.8%]`, `prefix_cache 77.2 ms / 7.26x / parity=true`), **`concurrent` `4/4+3/3+4/4` (`conc 85.17 / 1.38x`, `dec_agg 146.58 / 1.81x`, `starv=0`, CoW `true`, `core 11.804 GiB`)**, `ttft_harnesses` `12/12` (`181.2..723.3 ms`, max `35.21x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 178.4..408.8 ms`, `pinned=8`, `#31` exact parity `work_after=150.5 ms`, `#32: 27/27 + 1/1 restart`, `#33 OK`, `#34: 123.53 tok/s OK`), `core 10.117–11.804 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `profile` `b32_p64 162.153 ms (197.3 tok/s)` / `b32_p4096 169.866 ms (188.4 tok/s)` / `b64_p64 301.770 ms (212.1 tok/s)` / `b64_p4096 316.056 ms (202.5 tok/s)` / `b128_p64 557.084 ms (229.8 tok/s)` / `b128_p4096 583.213 ms (219.5 tok/s)`, `e2e` `12/12` parity (`pre64 363.7 ms / 176.0 tok/s`, `pre512 2,334.8 ms / 219.3 tok/s`, `pre2048 9,323.6 ms / 219.7 tok/s`, `pre4096 18,870.7 ms / 217.1 tok/s`, `coding_lru 56.08`, `tool_call_read 61.74`, `reasoning_low 45.43`, `pos_64 mtp_b1 3.682 ms`), `64K` `PASS 91847` (`209.68 tok/s`, `347.62 s` TTFT, `dec 19.71 tok/s`, `mtp=4/4`), **`pi_agent_native` `12/12` avg `56.34 tok/s` (best `68.43`, `730/851 [85.8%]`, `prefix_cache 176.7 ms / 6.49x / parity=true`)**, `concurrent` `4/4+3/3+4/4` (`conc 38.50 / 1.46x`, `dec_agg 68.00 / 1.70x`, `starv=0`, CoW `true`, `core 10.561 GiB`), `ttft_harnesses` `12/12` (`338.1..1,488.5 ms`, max `37.59x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 373.1..852.9 ms`, `pinned=8`, `#31` exact parity `work_after=330.6 ms`, `#32: 27/27 + 1/1 restart`, `#33 OK`, `#34: 58.59 tok/s OK`), `core 10.113–10.619 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.31] - 2026-12-30

### Added & Changed (`FRN-042`, `LAW-057`, `PRIN-PERF-SPECIALIZE` — `+1` PSO: `BatchPipelines: 80 -> 81`, Total Live PSOs `199 -> 200`, `0 B` Extra GPU Scratch)
- **Chip-Specialized `hc_down Q8_0` Direct-X & `bt32` Dispatch on Apple M2 Max (`crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`)**:
  - Added `kernel_evon_hc_down_q8_0_dx_bt16` (`4,608 B = 4.50 KiB` SRAM, `max_tg = 1,024`, direct-X loads eliminating `tg_x` staging and reducing SG-private barriers `4 -> 2` per `ib`, contiguous `N_SG = 4` split-K epilogue, **`diff_bits == 0`**).
  - Updated `encode_hc_down_batch`:
    - `n_tok >= 65` (both chips) and `n_tok >= 33` (`M1Pro14c`): dispatch existing `bt32` (`0` new PSOs on `B=128`, `132` TGs = `3.47` waves on M2 Max `38c`).
    - `n_tok = 9..=64` (`M2Max38c` only): dispatch `dx_bt16`.
    - `n_tok = 9..=32` (`M1Pro14c` only): retain `sk4_fused_b32` (`tg_x`-staged; Apple7 lost `0/16` on all direct-X `hc_down` pairs).
  - Added GPU unit test `v0131_hc_down_dx_bt16_and_bt32_b128_bit_exact` (`diff_bits == 0`).

### Pruned & Falsified (`FRN-043`, `LAW-058`, `OCC-041-01/02`, `PRIN-OCCAM`)
- **Stage-1a (`probe_v0131_stage1`)**: Killed `M1Pro14c` direct-X `hc_down` (`0/16` on all 6 pairs, `+0.200..+7.353 ms`), M2 Max `dx_bt64` (`+2.407 ms / +16.09%, 0/16`), `16x128_4sg` (`+25.8%..+29.3%, 0/16` both chips), and `32x128_8sg` (regressed `gdn_qkvz +1.440/+1.533 ms`, `qsa_q +0.271/+0.399 ms`, `hc_up`, `shexp_dn`). Pruned marginal M1 Pro `K=4096` `gdn_out` (`-0.342 ms`) / `qsa_out` (`-0.156 ms`) under `PRIN-OCCAM`.
- **Stage-1b (`probe_v0131_stage1b_moe32x16`, `LAW-058` `DEAD_END`)**: Decisively falsified widening MoE MMA from `32x8` (`11.62 KiB`) to `32x16` (`12.75 KiB`): **`0/16` across all 10 pairs on both chips** (`dn_xxs_zipf +11.30%/+11.04%`, `gu_xxs_zipf +13.17%/+10.90%`, `dn_xxs_unif +18.92%/+19.39%`, `gu_xxs_unif +15.39%/+19.81%`, `gu_1s_zipf +36.85%/+17.78%`). `32x8` remains strictly optimal for `IQ2_XXS` and `5O` for `IQ1_S`.

### Verified (`123` Workspace Tests Passed + `2` Ignored, `0` Warnings, Dual-Host 4-Leg AB/BA & `14/14` Acceptance Suites, `swap_delta == 0.00 MB`)
- **Stage-1a Winner Delta (`M2Max38c` ONLY, `16/16` wins, `diff_bits == 0`)**:
  - `B=128 hc_down bt16 -> bt32`: `14.956 -> 13.358 ms (-1.599 ms / -10.69%)` (`0` new PSOs).
  - `B=32 hc_down bt16 -> dx_bt16`: `6.433 -> 5.669 ms (-0.764 ms / -11.88%)`.
  - `B=64 hc_down bt16 -> dx_bt16`: `8.146 -> 7.737 ms (-0.409 ms / -5.03%)`.
- **Dual-Host 4-Leg Interleaved AB/BA (`v0.1.30` vs `v0.1.31`)**:
  - **M2 Max `38c` `96 GiB`**: `b128_p4096` `hc_dn 15.083 -> 11.922 ms (-3.160 ms)`, `full 246.980 -> 245.469 ms (-1.511 ms / -0.61%)`, `gap 24.805 -> 21.025 ms`; `b128_p64` `hc_dn 13.786 -> 12.184 ms (-1.602 ms)`, `full 234.361 -> 235.922 ms (+0.67%)`; E2E `pre64` **`182.0 -> 157.5 ms (-24.5 ms / -13.47%, 358.6 -> 407.7 tok/s)`**, `pre512` `1,105.8 -> 1,090.7 ms (-15.2 ms / -1.37%, 463.1 -> 469.4 tok/s)`, `pre2048` `4,121.1 -> 4,111.6 ms (-9.5 ms / -0.23%)`, `pre4096` `8,452.0 -> 8,417.4 ms (-34.6 ms / -0.41%, 484.6 -> 486.6 tok/s)`. *(Disclosure: ~10% ambient GPU jitter across leg3/leg4 affected `b32`/`b64` AB/BA means: `b32_p64 +0.857 ms`, `b32_p4096 +2.862 ms`, `b64_p64 +6.192 ms`, `b64_p4096 +6.411 ms`, while `b32_p64 B1=65.741` beat `A1=66.498` and standalone `profile` hit `b32_p64=65.661 ms` / `b32_p4096=68.594 ms` / `b64_p64=115.372 ms` / `b64_p4096=135.371 ms`.)*
  - **M1 Pro `14c` `16 GiB`**: `0.00%` regression across all 6 shapes (`b32_p64 -0.183 ms / -0.11%`, `b32_p4096 +0.025 ms / +0.01%`, `b64_p64 -0.023 ms / -0.01%`, `b64_p4096 -0.016 ms / -0.01%`, `b128_p64 -0.141 ms / -0.03%`, `b128_p4096 -0.389 ms / -0.07%`).
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `profile` `b32_p64 65.661 ms (487.4 tok/s)` / `b32_p4096 68.594 ms (466.5 tok/s)` / `b64_p64 115.372 ms (554.7 tok/s)` / `b64_p4096 135.371 ms (472.8 tok/s)` / `b128_p64 234.559 ms (545.7 tok/s)` / **`b128_p4096 245.450 ms (521.5 tok/s)`**, `e2e` `12/12` parity (`pre64 155.4 ms / 411.8 tok/s`, `pre512 1,095.1 ms / 467.5 tok/s`, `pre2048 4,106.0 ms / 498.8 tok/s`, **`pre4096 8,317.7 ms / 492.4 tok/s`**, `coding_lru 111.54`, `tool_call_read 123.33`, `reasoning_low 82.97`, `pos_64 mtp_b1 1.924 ms`), **`64K` `PASS 91847` (`473.15 tok/s` prefill [fastest yet], `154.05 s` TTFT, `dec 56.23 tok/s`, `mtp=4/4`)**, **`pi_agent_native` `12/12` avg `127.99 tok/s` (best `158.25`, `730/851 [85.8%]`, `prefix_cache 81.9 ms / 7.17x / parity=true`)**, `concurrent` `4/4+3/3+4/4` (`conc 79.52 / 1.33x`, `dec_agg 134.54 / 1.72x`, `starv=0`, CoW `true`, `core 11.803 GiB`), `ttft_harnesses` `12/12` (`167.8..723.6 ms`, max `30.84x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 168.5..433.6 ms`, `pinned=8`, `#31..#34 OK`), `core 10.116–11.803 GiB`, **`swap_delta = 0.00 MB`**. *(Disclosure: initial M2 Max `pi_agent` attempt-1 had identical `730/851` MTP counts but ambient GPU load lowered `avg` to `109.30 tok/s`; archived out-of-repo, clean standalone rerun recovered to `127.99 tok/s`.)*
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `profile` `b32_p64 161.880 ms (197.7 tok/s)` / `b32_p4096 169.725 ms (188.5 tok/s)` / `b64_p64 301.789 ms (212.1 tok/s)` / `b64_p4096 316.146 ms (202.4 tok/s)` / `b128_p64 557.418 ms (229.6 tok/s)` / `b128_p4096 583.642 ms (219.3 tok/s)`, `e2e` `12/12` parity (`pre64 365.1 ms / 175.3 tok/s`, `pre512 2,336.5 ms / 219.1 tok/s`, `pre2048 9,324.5 ms / 219.6 tok/s`, `pre4096 18,864.4 ms / 217.1 tok/s`, `coding_lru 55.73`, `tool_call_read 61.66`, `reasoning_low 45.20`, `pos_64 mtp_b1 3.634 ms`), **`64K` `PASS 91847` (`209.53 tok/s`, `347.87 s` TTFT, `dec 19.82 tok/s`, `mtp=4/4`)**, `pi_agent_native` `12/12` avg `55.78 tok/s` (best `67.53`, `730/851 [85.8%]`, `prefix_cache 183.8 ms / 6.23x / parity=true`), `concurrent` `4/4+3/3+4/4` (`conc 38.42 / 1.47x`, `dec_agg 67.77 / 1.70x`, `starv=0`, CoW `true`, `core 10.561 GiB`), `ttft_harnesses` `12/12` (`331.1..1,490.3 ms`, max `36.79x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 373.1..852.4 ms`, `pinned=8`, `#31..#34 OK`), `core 10.111–10.618 GiB`, **`swap_delta = 0.00 MB`**. *(Disclosure: attempt-1 [`swap=36.5 MB`] and attempt-2 [`swap=25.38 MB`, overlapped live external CI server on the 16 GiB host] are archived out-of-repo; clean standalone idle rerun passed `swap_delta = 0.00 MB`, motivating our out-of-repo CI contention-avoidance guard.)*
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.30] - 2026-12-30

### Changed (`FRN-040`, EvonWork `#37` Cold Prefill Phase 4 — `BATCH_MAX: 64 -> 128`, `0` New PSOs -> Stays `199`, `+0.04 GiB` Core via `2×64` QSA Chunking)
- **In-Place `B=128` MoE Route-Sort (`crates/evon-metal/shaders/evon_moe_iq.metal`, `crates/evon-metal/src/moe.rs`)**:
  - Upgraded `kernel_evon_moe_route_sort_5np` in place for `1 <= n_tok <= 128` (`top_k = 8`, `n_total <= 1,024`, `MMA_CMIN = 6u`, `CAP_5P = 3u`, `22,784 B = 22.25 KiB` SRAM, `max_tg = 1,024`, **`0` new PSOs**): aliased `tg_pk[1024]`, 4-pass zero-atomic deterministic SIMD stable scatter (`ushort sg_cnt[32][256]`), and exact `48 KiB` (`49,152 B`) disjoint 256B-aligned `moe_grp` layout (`5N +0..12,320`, `5P +12,544..26,912`, `MMA +27,136..35,360`).
  - Caps unique expert reads at `<= 256/layer` vs `~336–442` across `2×B=64` (**`-35%` zipf / `-43%` uniform**).
- **2D `uint2 tg` Dense `b64` Kernels (`crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`)**:
  - Upgraded `kernel_evon_mm_k_mma32_32x8_k64_b64_t<false/true>`, `kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b64`, and `kernel_evon_ffn_shexp_down_q8_0_32x64_k64_b64` to 2D `uint2 tg` (`gy = ceil(n_tok / 64)`), preserving **`diff_bits == 0`** across `nt = 65, 97, 127, 128`.
  - Fixed `evon_batch.metal:5099` barrier comment (`560` barriers `hc_up_mix` / `640` combined).
- **QSA `QSA_CHUNK_MAX = 64` Wave Chunking & `BATCH_MAX = 128` Engine Alignment (`crates/evon-metal/src/batch.rs`, `crates/evon-metal/src/lib.rs`, `crates/evon-metal/src/engine.rs`)**:
  - Kept `part_o`, `part_ml`, `idx_scores`, `sel_idxs` (plus MTP `moe_mid`, `moe_dn_part`, `attn_gated`) strictly capped at `64` tokens via `2×64` wave chunking (saves `~21.6 MiB`, zero extra barriers for `n_tok <= 64`).
  - Updated `warmup_prefixes`, `c_end`, and `c_sys` alignment from `& !63` to `& !127` (keeping `pool.capacity_tokens() & !63` aligned with `PAGE_TOKENS = 64`), and filtered `find_lcp_key` by `ent.tokens.len().is_multiple_of(BATCH_MAX)` so legacy odd-64 `.evonsnap` files never phase-shift `B=128` prefill.
  - Added GPU unit tests `v0130_b128_dense_2d_bit_exact` (`diff_bits == 0`) and `v0130_b128_route_sort_5np_mma_parity_and_boundaries` (`nt = 65, 97, 127, 128`, `c=1024` degenerate `tot_mma == 128`, scalar `db == 0`, `50x` determinism).

### Fixed (`LAW-056`, Corollary of `LAW-054` — Partial-Tail MMA Parity Gate)
- Tightened all 8 `split_gu_mma`/`split_dn_mma`/`use_mma` guards (`crates/evon-metal/src/batch.rs` [6], `crates/evon-metal/src/moe.rs` [2]) from `n_tok >= 64` to **`n_tok == BATCH_MAX` (`128`)**.
- Resolved `eval_pi_agent_native` attempt-1 `prefix_cache_multiturn` (`cached=212/237`) mismatch where partial tail chunks `84` vs `109` drifted hot-expert membership (`11/12 -> 12/12 PASS, parity=true`), with zero cost on full `B=128` prefill chunks (*disclosure*: M1 Pro synthetic partial-tail `b64_p4096` shifted `306.027 -> 316.254 ms` when scalar-gated).

### Pruned (`PRIN-OCCAM`, `EXP-040-02/03`, `OCC-040-01`)
- Rejected `MMA_CMIN = 4` (half-empty 8-col tiles regressed M1 Pro uniform **`+1.437 ms`, `0/16` wins**; lost `6–10 ms` on zipf) and `CAP_5P = 6` (tied `CAP_5P = 3` within `0.125 ms`).
- Rejected unchunked `128`-token QSA scratch (`~21.6 MiB` saved by `2×64` wave chunking).

### Verified (`122` Workspace Tests Passed + `2` Ignored, `0` Warnings, Dual-Host 4-Leg AB/BA & `14/14` Acceptance Suites, `swap_delta == 0.00 MB`)
- **M2 Max `38c` `96 GiB` 4-leg AB/BA (`v0.1.29` vs `v0.1.30`)**:
  - `bench_stage2c3b` real-token E2E: `pre2048` **`4,395.1 -> 4,065.8 ms` (`466.5 -> 503.9 tok/s`, `-329.3 ms / -7.49%`, `+8.02%` tok/s)**; `pre4096` **`9,027.3 -> 8,391.9 ms` (`453.9 -> 488.2 tok/s`, `-635.5 ms / -7.04%`, `+7.56%` tok/s, peak `494.5 tok/s`)**; `core 10.572 -> 10.613 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `2×b64_p4096 -> b128_p4096` **`263.256 -> 247.968 ms (-15.288 ms / -5.81%, 486.2 -> 516.2 tok/s)`**; `2×b64_p64 -> b128_p64` **`239.388 -> 237.245 ms (-2.143 ms / -0.90%, 534.7 -> 539.5 tok/s)`**.
- **M1 Pro `14c` `16 GiB` zero-jitter 4-leg AB/BA (`v0.1.29` vs `v0.1.30`)**:
  - `bench_stage2c3b` real-token E2E: `pre512` **`2,443.5 -> 2,334.9 ms` (`209.6 -> 219.3 tok/s`, `-108.7 ms / -4.45%`)**; `pre2048` **`9,775.0 -> 9,328.9 ms` (`209.5 -> 219.6 tok/s`, `-446.2 ms / -4.56%`)**; `pre4096` **`19,762.6 -> 18,869.0 ms` (`207.3 -> 217.1 tok/s`, `-893.6 ms / -4.52%`, `+4.74%` tok/s)**; `core 10.566 -> 10.606 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `2×b64_p4096 -> b128_p4096` **`611.601 -> 583.975 ms (-27.625 ms / -4.52%, 209.3 -> 219.2 tok/s)`**; `2×b64_p64 -> b128_p64` **`582.821 -> 557.327 ms (-25.494 ms / -4.37%, 219.6 -> 229.7 tok/s)`**.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `profile` `b128_p64 234.247 ms (546.4 tok/s)` / `b128_p4096 250.003 ms (512.0 tok/s)`, `e2e` **`pre2048 503.7 tok/s (4,066.2 ms)` / `pre4096 486.6 tok/s (8,417.8 ms)`**, `coding_lru 110.99`, `tool_call_read 123.89`, `reasoning_low 89.63`, `pos_64 mtp_b1 1.918 ms`, **`64K` `PASS 91847` (`466.08 tok/s`, `156.39 s` [-13.83 s vs `v0.1.29`], `dec 71.90 tok/s`, `mtp=4/4`)**, **`pi_agent_native` `12/12` avg `128.73 tok/s` (best `164.33`, `730/851 [85.8%]`, `prefix_cache 77.2 ms / 7.14x / parity=true`)**, `concurrent` `4/4+3/3+4/4` (`conc 80.54 / 1.41x`, `dec_agg 136.94 / 1.81x`, `starv=0`, CoW `true`, `core 11.803 GiB`), `ttft_harnesses` `12/12` (`175.4..690.6 ms`, max `34.13x`, `db=0`, tenant iso `PASS`), `evonwork_lts` `ALL PASS` (`#30: 156.9..414.3 ms`, `pinned=8`, `#31..#34 OK`), `core 10.117–11.803 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `profile` `b128_p64 557.164 ms (229.7 tok/s)` / `b128_p4096 583.081 ms (219.5 tok/s)`, `e2e` **`pre512 219.2 tok/s (2,335.8 ms)` / `pre2048 219.4 tok/s (9,333.2 ms)` / `pre4096 216.9 tok/s (18,882.9 ms)`**, `coding_lru 56.50`, `tool_call_read 61.78`, `reasoning_low 45.37`, `pos_64 mtp_b1 3.679 ms`, **`64K` `PASS 91847` (`209.52 tok/s`, `347.88 s` [-17.41 s vs `v0.1.29`], `dec 22.09 tok/s`, `mtp=4/4`)**, `pi_agent_native` `12/12` avg `55.89 tok/s` (`730/851 [85.8%]`), `concurrent` `4/4+3/3+4/4` (`conc 38.46 / 1.47x`, `dec_agg 67.81 / 1.71x`, `starv=0`, CoW `true`, `core 10.562 GiB`), **`ttft_harnesses` `12/12` (`337.4..1,490.2 ms`, max `37.13x`, `db=0`, tenant iso `PASS`)**, `evonwork_lts` `ALL PASS` (`#30: 369.8..847.6 ms`, `pinned=8`, `#31..#34 OK`), `core 10.111–10.618 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.29] - 2026-12-30

### Added (`FRN-037`, `FRN-038`, EvonWork `#37` Cold Prefill Phase 3 — `+1` PSO: `BatchPipelines: 79 -> 80`, Total PSOs `198 -> 199`, `0` Extra GPU Scratch Bytes)
- **`shexp_down Q8_0` `32x64` Direct-X `4sg2` Kernel (`FRN-038`, `EXP-039-01`, `crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`)**:
  - Added `kernel_evon_ffn_shexp_down_q8_0_32x64_k64_b64` (`tpg=128`, `8,704 B = 8.50 KiB`, `max_tg=640`, `gy=1` via 4sg2 direct-X `simdgroup_load`, `LAW-027` `thread_elements()` direct epilogue `* shexp_gate[b]`).
  - Dispatched in `encode_ffn_shexp_down_batch` for `!is_q4k && n_tok >= 33 && n_ff_shexp % 64 == 0 && n_ff_shexp >= 64` with `grid=(n_embd.div_ceil(32), 1, 1)` — **`diff_bits == 0`** vs `16x8_2d_k64_b32` across `nt = 33, 45, 63, 64` (`Stage-1`: **`-0.506 ms / -12.13%` [16/16]** M1 Pro, **`-0.024 ms / -1.31%` [12/16]** M2 Max; `AB/BA router+shexp`: **`-0.765 ms / -6.08%`** M1 Pro, **`-0.560 ms / -11.48%`** M2 Max).

### Changed (`LAW-027` — Direct `thread_elements()` Epilogues, `diff_bits == 0`, `0` Extra Scratch)
- **`kernel_evon_mm_k_mma32_32x8_k64_b64_t<false/true>` (`crates/evon-metal/shaders/evon_batch.metal`)**: Replaced `simdgroup_store` + epilogue barrier + scalar copy with odd-tail-guarded `LAW-027` `thread_elements()` direct stores (`-80` barriers / `-640` `simdgroup_store`s across 80L; `AB/BA` M1 Pro `gdn_qkvz+ba -0.136 ms`, `qsa_qkv -0.075 ms`, `qsa_out -0.027 ms`).
- **`kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b64` (`crates/evon-metal/shaders/evon_batch.metal`)**: Switched to `LAW-027` direct register accumulation `acc_out[2][4][2]`, eliminating `560` barriers (`7 × 80`) and `2,560` `simdgroup_store`s across 80L (`640` barriers / `3,200` stores combined with `mm_k_mma32`; **`hc_up_mix` AB/BA: `-0.697 ms / -7.02%` M1 Pro, `-0.338 ms / -7.91%` M2 Max**).
- Added GPU unit test `v0129_b64_shexp_down_and_law027_bit_exact` (`diff_bits == 0` across all 4 kernels and `nt = 33, 45, 63, 64`).

### Pruned (`PRIN-OCCAM`, `LAW-010`, `LAW-055` — All Losing & Sub-Threshold Stage-1/1b Candidates Rejected)
- Rejected all Stage-1 software `tg_x` staging, `64x64_8sg`, in-kernel `f16in`, `router_shexp_b64`, and `gdn_ba (gx=2)` candidates (`0/16` both chips), plus Stage-1b `fp32_dx_64x64_4sg_k32` (`+463%..+851%` 16-acc register spill), `f16_dx_64x64_4sg_k64` (`+5.5%..+24.8%`), `fp32_dx_32x64_k64_p65` (`+0.57%..+3.48%`), and `shexp_down_f16_dx_b64` (`+6.98% / +13.61%`).
- Pruned `f16_dx_32x64_4sg_k128` (`8.25 KiB`, pre-cast `x_h`, `rms_rel=1.97e-4..2.59e-4`, `64/64` wins totaling `-1.656 ms [-1.26% E2E]` M2 Max / `-5.316 ms [-1.73% E2E]` M1 Pro) strictly under **`LAW-010`** (`< 10%` E2E reopen threshold).

### Verified (`120` Workspace Tests Passed + `2` Ignored, `0` Warnings, Dual-Host 4-Leg AB/BA & `14/14` Acceptance Suites, `swap_delta == 0.00 MB`)
- **M1 Pro `14c` `16 GiB` zero-jitter 4-leg AB/BA (`v0.1.28` vs `v0.1.29`)**: `b64_p4096` `L1=307.995, L2=305.814, L3=306.039, L4=308.094` -> **`308.045 -> 305.926 ms (-2.118 ms / -0.69%)`**; `b64_p64` `L1=293.346, L2=291.485, L3=291.703, L4=293.634` -> **`293.490 -> 291.594 ms (-1.896 ms / -0.65%)`**; `b32_p4096 -0.029 ms (-0.02%)`; `b32_p64 -0.023 ms (-0.01%)`; `b8_p4096 +0.042 ms`; `b8_p64 +0.055 ms`; `b3_p64 -0.101 ms`; `b2_p64 -0.132 ms`; `b1_p64 -0.005 ms`.
- **M2 Max `38c` `96 GiB` 4-leg AB/BA (`v0.1.28` vs `v0.1.29`, all 4 legs disclosed)**: `b64_p4096` `L1=131.769, L2=132.568, L3=131.817, L4=135.124` -> **`133.447 -> 132.193 ms (-1.254 ms / -0.94%)`** (`router+shexp -0.560 ms / -11.48%`, `hc_up_mix -0.338 ms / -7.91%`, `qsa_qkv -0.235 ms / -5.64%`); *(disclosure: ambient M2 Max jitter visible in `b8`/`b32`/`b64_p64`, e.g., `b64_p64 A=112.007/129.448` -> `120.728 -> 128.219 ms`)*.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `e2e` **`12/12`** parity (`coding_lru 125.36`, `tool_call_read 119.88 [20/20]`, `reasoning_low 87.08`, `pre4k 464.9 tok/s / 8,810.5 ms` — *disclosure: `-0.88%` ambient jitter vs `v0.1.28` `469.0 tok/s`, while `profile b64_p4096` improved `131.626 -> 131.244 ms [487.6 tok/s]` and AB/BA `-1.254 ms`*, `pos_64 mtp_b1 1.862 ms`), `64K` `PASS 91847` (`428.21 tok/s`, `170.22 s`, `dec 62.92 tok/s`, `mtp=4/4`), `pi_agent_native` `12/12` avg `118.63 tok/s` (best `164.51`, `733/852 [86.0%]` MTP), `ttft_harnesses` `12/12` (`364.8..825.1 ms`, max `32.8x`, `db=0`, tenant iso `PASS`), `concurrent` `4/4+3/3+4/4` (`conc 73.39 / 1.22x`, `dec_agg 122.99 / 1.55x`, `starv=0`, CoW `true`), `evonwork_lts` `ALL PASS` (`#30: 150.1..279.5 ms`, `#32: 27/27 + 1/1 restart`, `#34: 109.51 tok/s OK`), `core 10.076–11.764 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `e2e` **`12/12`** parity (`coding_lru 55.83`, `tool_call_read 61.47 [20/20]`, `reasoning_low 45.56`, **`pre4k 207.3 tok/s / 19,758.8 ms` [+1.3 tok/s / +0.63% vs `v0.1.28`]**, `pos_64 mtp_b1 3.674 ms`), `profile` `b64_p64 291.689 ms (219.4 tok/s)` / `b64_p4096 306.110 ms (209.1 tok/s)`, **`64K` `PASS 91847` (`199.54 tok/s`, `365.29 s` [-2.41 s vs `v0.1.28`], `dec 22.35 tok/s`, `mtp=4/4`)**, `pi_agent_native` `12/12` avg `56.21 tok/s` (best `67.61`, `733/852 [86.0%]` MTP), `ttft_harnesses` `12/12` (`716.8..1,650.8 ms`, max `36.1x`, `db=0`, tenant iso `PASS`), `concurrent` `4/4+3/3+4/4` (`conc 38.62 / 1.43x`, `dec_agg 68.43 / 1.72x`, `starv=0`, CoW `true`), `evonwork_lts` `ALL PASS` (`#30: 298.4..545.6 ms`, `#32: 27/27 + 1/1 restart`, `#34: 53.60 tok/s OK`), `core 10.071–10.580 GiB`, **`swap_delta = 0.00 MB`**. *(Disclosure: first back-to-back M1 Pro run passed `12/12 db=0` parity but hit OS background Lark/Feishu swap noise: `attempt1_e2e` `1803.50 -> 1840.88 MB (+37.38 MB)` and `attempt1_ttft` `1840.88 -> 1870.62 MB (+29.74 MB)`; both attempt-1 records are preserved out-of-repo, and standalone re-runs passed `swap_delta = 0.00 MB` [`e2e`: `1862.62 -> 1862.62 MB`, `ttft`: `1862.62 -> 1854.62 MB`].)*
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.28] - 2026-12-30

### Added (`FRN-034..036`, EvonWork `#37` Cold Prefill Phase 2 — `+3` PSOs: `MoePipelines: 43 -> 45`, `BatchPipelines: 78 -> 79`, Total PSOs `195 -> 198`, `0` Extra GPU Scratch Bytes)
- **MoE `IQ2_XXS` `32x8` FP32 `simdgroup_matrix` MMA (`FRN-034`, `FRN-035`, `LAW-053`, `crates/evon-metal/shaders/evon_moe_iq.metal`, `crates/evon-metal/src/moe.rs`)**:
  - Added `kernel_evon_moe_dn_iq2_xxs_mma_32x8` (`32L`, `11,904 B = 11.62 KiB`, `max_tg=896`, `gx=32`, `c_min=6`) and `kernel_evon_moe_gu_iq2_xxs_mma_32x8` (`16L`, `11,904 B = 11.62 KiB`, `max_tg=768`, `gx=8`, `c_min=6`) using single-buffered 16B-aligned `threadgroup float4` tiles (`tg_w4[32*9]`, `tg_x4[8*9]`, `stride=36u`), multi-tile `row0` LUT amortization, hoisted superblock headers, and `LAW-027` `thread_elements()` epilogue.
  - Strictly gated to full `n_tok == 64` chunks (`desc.moe_*_dtype == 16`) in `forward_batch_inner` and `forward_batch_paged_inner`, preserving `12/12` E2E greedy parity across both chips.
  - Stage-1 v3 (`zipf128_b64_c6`): `dn_xxs_mma_32x8` won **`-9.60% (-4.327 ms, 16/16)`** M1 Pro / **`-5.08% (-1.213 ms, 14/16)`** M2 Max; `gu_xxs_mma_32x8` won **`-9.94% (-4.287 ms, 16/16)`** M1 Pro / **`-1.81% (-0.473 ms, 13/16)`** M2 Max.
- **Chip-Specialized `hc_down Q8_0` `bt32` for `M1Pro14c` (`FRN-036`, `PRIN-PERF-SPECIALIZE`, `LAW-053`, `crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`)**:
  - Added `kernel_evon_hc_down_q8_0_mma_sk4_bt32_b64` (`<4u, 4u>`, `9,216 B = 9.00 KiB`, `max_tg=832`, `66 TGs @ B=64`).
  - Enabled **strictly** for `n_tok >= 33 && ChipProfile::M1Pro14c`: **`-10.96% (-2.023 ms, 16/16, diff_bits=0/0)`** on M1 Pro (`14c`, `4.71` waves), while M2 Max (`38c`, `1.74` waves) stays on `bt16` to avoid **`+42.70% (+5.820 ms, 0/16)`** tail-wave starvation.

### Fixed (`LAW-054` — Deterministic Zero-Atomic Route-Sort & `n_tok == 64` Parity Gate)
- **Zero-Atomic Deterministic SIMD Stable Scatter (`kernel_evon_moe_route_sort_5np`, `crates/evon-metal/shaders/evon_moe_iq.metal`, `crates/evon-metal/src/moe.rs`)**:
  - Replaced non-deterministic `atomic_fetch_add_explicit` with zero-atomic deterministic SIMD stable scatter (`ushort sg_cnt[16][256]`, `14,592 B` total SRAM; supports degenerate `c=512` batches where `uchar` overflows), independent `split_gu_mma` (`flags & 2u`) / `split_dn_mma` (`flags & 4u`) prefix sums, and shared MMA hot-bucket (`c >= 6`) metadata at **`MOE_GRP_MMA_OFF = 16,896 B`** (`21,024 / 24,576 B`, **`0` extra GPU scratch bytes**).
  - Eliminated cross-run token-order drift between MMA and scalar `5N`/`5P` remainders (`db=248,320` -> **`12/12 db=0`** TTFT prefix-cache parity on both hosts, plus 50/50 repeat `diff_bits == 0` unit determinism in `v0128_moe_iq2_xxs_mma_32x8_and_asymmetric_sort_parity`).
- **Tightened MoE MMA Dispatch to Full `n_tok == 64`**: Resolved `reasoning_low_64tok/adaptive` (`in=61`) token-39 logit-tie flip, restoring **`12/12` E2E exact greedy parity** on both chips with zero loss on `B=64` prefill.
- Updated stale shader/engine comments (`evon_batch.metal:3391`, `engine.rs:2171`).

### Pruned (`PRIN-OCCAM` — 4 Stage-1 MMA Candidates Rejected Before Production)
- Rejected `dn_xs_mma_16x8` (`+51.4%` M2 / `+13.0%` M1 uniform), `dn_xs_mma_32x8` (`15.62 KiB`, marginal `-0.144 ms` M2 / `-0.173 ms` M1 at `c6`), `gu_1s_mma_32x8` (`0/16` both chips vs `5O`/`5N` `sumy` algebra), and `gu_1m_mma_32x8` (`0/16` both chips), keeping shader complexity and PSO count tight (`198` live PSOs).

### Verified (`107/107` Unit Tests, `0` Warnings, Dual-Host 4-Leg AB/BA & All 7 Acceptance Suites, `swap_delta == 0.00 MB`)
- **M1 Pro `14c` `16 GiB` zero-jitter 4-leg AB/BA (`v0.1.27` vs `v0.1.28`)**: `b64_p64` `L1=306.346, L2=293.528, L3=293.590, L4=306.237` -> **`306.291 -> 293.559 ms (-12.732 ms / -4.16%, 209.0 -> 218.0 tok/s)`**; `b64_p4096` `L1=320.604, L2=308.054, L3=308.125, L4=320.503` -> **`320.554 -> 308.089 ms (-12.464 ms / -3.89%, 199.7 -> 207.7 tok/s)`**; `b32_p64` `162.108 -> 162.044 (-0.064 ms / -0.04%)`; `b32_p4096` `169.825 -> 169.720 (-0.106 ms / -0.06%)`; `b8_p64` `63.734 -> 63.982 (+0.248 ms / +0.39%)`; `b8_p4096` `66.742 -> 66.900 (+0.158 ms / +0.24%)`; `b3_p64` `40.948 -> 40.893 (-0.055 ms / -0.13%)`; `b2_p64` `31.535 -> 31.256 (-0.279 ms / -0.88%)`; `b1_p64` `21.649 -> 22.069 (+0.420 ms / +1.94%)`.
- **M2 Max `38c` `96 GiB` 4-leg AB/BA (`v0.1.27` vs `v0.1.28`, all 4 legs disclosed)**: `b64_p4096` `L1=137.622, L2=134.162, L3=135.590, L4=138.230` -> **`137.926 -> 134.876 ms (-3.050 ms / -2.21%)`** (both `v0.1.28` legs beat both `v0.1.27` legs); `b64_p64` `128.325 -> 128.533 (+0.207 ms / +0.16%; L4=123.861)`; `b32_p4096` `75.070 -> 75.092 (+0.022 ms / +0.03%)`; `b32_p64` `69.701 -> 71.918 (+2.217 ms / +3.18%)`; `b1_p64` `11.748 -> 11.708 (-0.040 ms / -0.34%)`; `b2_p64` `14.480 -> 14.377 (-0.103 ms / -0.71%)`; `b3_p64` `18.561 -> 18.058 (-0.503 ms / -2.71%)`; *(disclosure: Leg 3 experienced a brief ambient spike on `b8_p64=35.776 ms` and `b8_p4096=33.747 ms`)*.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `e2e` **`12/12`** parity (`coding_lru 131.05`, `tool_call_read 144.64 [20/20]`, `reasoning_low 96.71`, **`pre4k 469.0 tok/s / 8,732.7 ms` [+24.1 tok/s / +5.4% vs `v0.1.27`]**, `pre2k 483.8 tok/s`, `pos_64 mtp_b1 1.559 ms`), `profile` `b64_p64 128.665 ms (497.4 tok/s)` / `b64_p4096 131.626 ms (486.2 tok/s)`, `64K` `PASS 91847` (`prefill 427.39 tok/s`, `ttft 170.55 s`, `decode 64.23 tok/s`, `mtp=4/4`), `pi_agent_native` `12/12` avg `117.46 tok/s` (best `163.94`, `733/852 [86.0%]` MTP), `ttft_harnesses` `12/12` (`355.5..796.1 ms`, max `33.8x`, `db=0`, tenant iso `PASS`), `concurrent` `4/4+3/3+4/4` (`conc 80.29 / 1.38x`, `dec_agg 133.27 / 1.76x`, `starv=0`), `evonwork_lts` `ALL PASS` (`#30: 143.0..285.1 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 116.26 tok/s`), `core 10.076–11.764 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `e2e` **`12/12`** parity (`coding_lru 55.79`, `tool_call_read 61.28 [20/20]`, `reasoning_low 45.19`, **`pre4k 206.0 tok/s / 19,882.6 ms` [+8.3 tok/s / +4.2% vs `v0.1.27`]**, `pre2k 208.2 tok/s`, `pos_64 mtp_b1 3.676 ms`), `profile` `b64_p64 293.449 ms (218.1 tok/s)` / `b64_p4096 307.971 ms (207.8 tok/s)`, **`64K` `PASS 91847` (`prefill 198.24 tok/s`, `ttft 367.69 s` [-11.95 s / +3.23% vs `v0.1.27`], `decode 20.75 tok/s`, `mtp=4/4`)**, `pi_agent_native` `12/12` avg `56.11 tok/s` (best `67.71`, `733/852 [86.0%]` MTP), `ttft_harnesses` `12/12` (`726.5..1,657.8 ms`, max `35.9x`, `db=0`, tenant iso `PASS`; *disclosure: clean standalone rerun passed `swap_delta=0.00 MB` after an earlier back-to-back run passed `12/12 db=0` with `15.25 MB` daemon swap noise*), `concurrent` `4/4+3/3+4/4` (`conc 38.55 / 1.43x`, `dec_agg 68.06 / 1.71x`, `starv=0`), `evonwork_lts` `ALL PASS` (`#30: 299.6..553.5 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 53.24 tok/s`), `core 10.071–10.580 GiB`, **`swap_delta = 0.00 MB`**.
- **Latency Conservation (`PRIN-EXPLAIN`)**: On M1 Pro `profile_stage2c3e`, the apparent `+6.01 ms` `gap_ms` delta (`27.715 -> 33.721 ms`) is **not** a barrier regression — `profile_stage2c3e` replays Layer 39's heavily Zipfian `exp_ids` across all 40 layers when timing isolated `moe_gu`/`moe_dn` (`-16.56 ms` isolated), while `full_ms` runs all 40 real layers (`~-10.4 ms` MoE + `-2.061 ms` `hc_down bt32` = `-12.464 ms`, matching AB/BA exactly).
- *Long-context note*: `64K` needle output shifted from `**91847**` (`7` tokens, `mtp=5/5`) in `v0.1.27` to `91847` (`5` tokens, `mtp=4/4`) in `v0.1.28` from FP32 accumulation reordering in `gu_xxs_mma_32x8` across `72,890` tokens; both hosts `PASS 91847` with `100%` MTP acceptance (`4/4`).
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.27] - 2026-12-30

### Added (`FRN-030..033` — `B=64` Cold Prefill Pipeline, `+3` `_b64` / `-1` Pruned PSO: `BatchPipelines: 76 -> 78`, Total PSOs `193 -> 195`)
- **Expanded Batch Width `BATCH_MAX: 32 -> 64` & `4sg2` `_b64` MMA Kernels (`FRN-031`, `EXP-037-01`, `crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`)**:
  - Added `kernel_evon_mm_q4_k_mma32_32x8_k64_b64`, `kernel_evon_mm_q5_k_mma32_32x8_k64_b64`, and `kernel_evon_hc_up_mix_q4_k_32x8_k64_reg_b64` (`n_tok >= 33`, odd-tail parity verified `diff_bits == 0` for `nt = 33, 45, 63, 64` via `v0127_b64_odd_tail_bit_exact`).
  - Upgraded `mm_bf16_mma_b32` dispatch to a 2-stripe loop (`b0 = 0, 32`) for `n_tok > 32`.
- **`hc_down Q8_0` `sk4_pad9_bt16` (`<4u, 2u>`, `FRN-032`, `EXP-037-02`, `0` new PSOs, `9.00 KiB` SRAM)**:
  - Upgraded `kernel_evon_hc_down_q8_0_mma_sk_fused_t<4u, 2u>` (`gy = n_tok.div_ceil(16)`), balancing tile reuse against barrier-isolated wave occupancy (`33 × 2 = 66` TGs at `B=32`, eliminating `bt32` single-wave starvation while cutting `hc_down` `-1.18 ms` vs `bt8` on M1 Pro `B=32` and `-2.42 ms` at `B=64`).
- **MoE `5N/5O/5P` Route-Sort Upgraded to `n_tok <= 64` (`FRN-033`, `EXP-037-03`, `crates/evon-metal/shaders/evon_moe_iq.metal`, `crates/evon-metal/src/moe.rs`)**:
  - Expanded `moe_grp` `12 KiB -> 24 KiB` (`5N +0/+4096/+8192`, `5P +8448: pks+0, ed+2048, e1+6144, p1+7168, ind+8192`), `tg_tok_ids[512]`, `sorted_pk[512]`, 2-pass `tid` loops, keeping `CAP_5P = 3u` (mathematically fits `ed_p[256]` for all `n_tok <= 64`). Extended all 8 trunk/MTP/multislot `5NP` dispatches to `(min_5np..=64)`.

### Fixed (6 Real GPU Correctness Bugs & Chunk-Size Invariance)
- **Bug #1 (`evon_qsa_ple.metal`)**: Wrapped `kernel_evon_qsa_idx_score_k128_5r_t` in a `b_base += 32u` stripe loop so `n_tok = 33..64` are computed (extended `stage2c5r_idx_score_k128_bit_exact` to `nt = 33, 45, 63, 64`).
- **Bug #2 (`evon_qsa_ple.metal`, `batch.rs`)**: Restored `qsa_grouped_n_splits` (`max_n_sel > 32 -> 4`) and clamped per-token `eff_splits = (n_sel_padded <= 32u) ? 1u : n_splits` inside `evq_gqa_grouped_v2_body`, making `B=64` chunk 0 bit-exact to `v0.1.26`'s `32 + tail` prefill (resolves `anti_overthinking_8gram_loop` and `reasoning_low_64tok/adaptive` parity across both chips).
- **Bug #3 (`batch.rs`, `evon_moe_iq.metal`)**: Added `&batch.inj` to `has_inject = 1` `hc_down` / `hc_post_norm` barriers and a `simdgroup_barrier` at the end of `route_sort_5np`'s `flags == 0` loop.
- **Bug #4 (`batch.rs`)**: Added `&self.idx_k_ring` WAR barrier before `encode_qsa_ring_update(_snap)_batch`.
- **Bug #5 (`batch.rs`, `qwen4.rs`)**: Fixed 4 `MTLDispatchType::Concurrent` WAR hazards (PLE `b2(&batch.q_full, &batch.mixed)`, `&batch.idx_k_raw` on single/multi-slot QSA end, `res_hc_batch.0` in `encode_ple_gate_conv_batch`).
- **Bug #6 (`evon_qsa_ple.metal`, `qwen4.rs`)**: Fixed latent cross-simdgroup WAR race on `tg_emit_eq` in `kernel_evon_qsa_selvec_top512_1tg_r256_t1024` (global aligned4, global unaligned, and SRAM paths) via zero-barrier disjoint per-SG ownership (`sg==0` owns `tg_emit_gt`; `sg==1` owns `tg_emit_eq`). Added `v0127_selvec_1tg_tie_determinism` (`n_tok=64, seq_pos0=5120`, 20 runs, heavy ties, `0xDEAD` sentinel).

### Removed (`PRIN-OCCAM` — `-1` Dead PSO) & Documented Falsifications
- Deleted unreachable `kernel_evon_ffn_shexp_down_q8_0_mma_b32` (`-1` PSO, `BatchPipelines: 76 + 3 - 1 = 78`, total live PSOs `195`: `Batch=78, Moe=43, QsaPle=52, Mega=11, Persistent=3, Context=8`).
- **Falsified `MTLBarrierScopeBuffers` workaround**: Reverted to precise `memory_barrier_with_resources` (plus Bug #3/#4/#5 resource lists) after proving `selvec_1tg` Bug #6 — not `Concurrent` resource barriers — caused the TTFT nondeterminism, and `MTLBarrierScopeBuffers` penalized `Prefill 4096` (`430.5 -> 454.9 tok/s` when reverted).
- **Falsified `hc_down bt32` (`<4u, 4u>`)**: `33 × 1 = 33` TGs at `B=32` caused barrier-isolated single-wave TG starvation hidden by unbarriered `bench_cb`, inflating M1 Pro `b32_p64` `gap_ms` `+15.98 -> +21.99 ms` (`+3.97 ms` net regression). Switching to `bt16` (`<4u, 2u>`, `66` TGs at `B=32`) snapped `gap_ms` back to `16.07 ms` and flipped M1 Pro `b32` to a clean net win (`-0.938 ms` / `-1.156 ms`).
- **Falsified `CAP_5P = 6u` vs `3u` hypothesis**: Zero-jitter M1 Pro sweep showed `CAP_5P = 3u` vs `6u` differed by `<= 0.5 ms`; kept `CAP_5P = 3u` (tighter Zipfian hot-expert straggler bound and guaranteed `ed_p[256]` fit for `B <= 64`).

### Verified (6 Local Quality Gates + Dual-Host 4-Leg AB/BA + All 7 Acceptance Suites, ALL 14 `swap_delta == 0.00 MB`)
- **M1 Pro `14c` `16 GiB` zero-jitter 4-leg AB/BA (`v0.1.26` ref vs `v0.1.27`)**: `b1_p64` `22.175 -> 22.126 ms (-0.048 ms / -0.22%)`, `b2_p64` `31.612 -> 31.504 ms (-0.109 ms / -0.34%)`, `b3_p64` `40.925 -> 40.989 ms (+0.063 ms / +0.15%)`, `b8_p64` `63.713 -> 63.832 ms (+0.119 ms / +0.19%)`, `b8_p4096` `66.640 -> 66.750 ms (+0.110 ms / +0.17%)`, `b32_p64` **`163.043 -> 162.105 ms (-0.938 ms / -0.58%)`**, `b32_p4096` **`171.029 -> 169.873 ms (-1.156 ms / -0.68%)`**, `b64_p64` **`306.294 ms (208.9 tok/s)`** (`-19.79 ms / -6.07%` vs `2×b32`), `b64_p4096` **`320.585 ms (199.6 tok/s)`** (`-21.47 ms / -6.28%` vs `2×b32`).
- **M2 Max `38c` `96 GiB` 4-leg AB/BA (`v0.1.26` ref vs `v0.1.27`, all 4 legs disclosed)**: `b1_p64` `A=(11.829,11.758) avg=11.793 -> B=(11.770,11.647) avg=11.709 (-0.084 ms / -0.72%)`, `b2_p64` `14.260 -> 14.448 (+0.189 ms / +1.32%)`, `b3_p64` `18.369 -> 17.956 (-0.413 ms / -2.25%)`, `b8_p64` `28.723 -> 29.877 (+1.154 ms / +4.02%)`, `b8_p4096` `29.834 -> 33.023 (+3.189 ms / +10.69%; B1=29.229, B2=36.818 ambient spike)`, `b32_p64` `69.486 -> 73.269 (+3.784 ms / +5.45%; B1=68.041, B2=78.498 ambient spike)`, `b32_p4096` `75.427 -> 75.809 (+0.382 ms / +0.51%; A1=75.883, A2=74.971, B1=74.042, B2=77.577)`, `b64_p64` **`132.523 ms (482.9 tok/s)`** (`B1=132.505, B2=132.540`), `b64_p4096` **`135.530 ms (472.2 tok/s)`** (`B1=133.118, B2=137.942`; `-15.32 ms / -10.16%` vs `2×b32_p4096`).
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `pi_agent_native` `12/12` avg **`119.94 tok/s`** (best `156.22`, `733/852` MTP), `e2e` `12/12` parity (`coding_lru 118.04`, `tool_call_read 121.33`, `reasoning_low 84.54`, **`pre4k 444.9 tok/s / 9,207.5 ms`**, `pos_64 mtp_b1 1.984 ms`), **`64K` `PASS **91847**` (`prefill 429.68 tok/s`, `ttft 169,635.9 ms` [-27.33 s / +16.1% vs `v0.1.26`], `decode 88.51 tok/s`, `mtp=5/5`)**, `concurrent` `4/4+3/3+4/4` (`conc 78.70 / 1.30x`, `dec_agg 129.40 / 1.63x`, `starv=0`), `ttft_harnesses` `12/12` (`373.5..871.4 ms`, max `32.18x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 145.7..285.0 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 112.19 tok/s`), `core 10.077–11.763 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `pi_agent_native` `12/12` avg **`55.23 tok/s`** (best `67.61`, `733/852` MTP), `e2e` `12/12` parity (`coding_lru 56.14`, `tool_call_read 62.09`, `reasoning_low 45.34`, **`pre4k 197.7 tok/s / 20,718.6 ms`**, `pos_64 mtp_b1 3.678 ms`), **`64K` `PASS **91847**` (`prefill 192.00 tok/s`, `ttft 379,641.4 ms` [-27.23 s / +7.2% vs `v0.1.26`], `decode 28.96 tok/s`, `mtp=5/5`)**, `concurrent` `4/4+3/3+4/4` (`conc 38.51 / 1.43x`, `dec_agg 67.90 / 1.70x`, `starv=0`), `ttft_harnesses` `12/12` (`733.6..1,697.6 ms`, max `36.53x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 301.3..554.5 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 53.76 tok/s`), `core 10.071–10.583 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.26] - 2026-12-30

### Changed & Removed (`PRIN-OCCAM` — `-1` PSO, `BatchPipelines: 77 -> 76`, Total PSOs `194 -> 193`, `diff_bits == 0`)
- **QSA `5Q` Phase-3 Scalar Writes `my_kv[8][35]` (`EXP-036-02`, `crates/evon-metal/shaders/evon_qsa_ple.metal`, `0` new PSOs, `diff_bits == 0`)**:
  - Replaced `my_kv[8][36]` `float4` Phase-3 write stride with `my_kv[8][35]` scalar writes (`-128 B` threadgroup SRAM: `14,432 -> 14,304 B`, `max_tg=512` preserved).
  - Stage-1 16-pair dual-host AB/BA: **`16/16` wins on both chips (`diff_bits=0/0`)** — M2 Max `p4096: 3.0488 -> 2.8240 ms (-0.2248 ms / -7.37%)`, `p16384: -0.2236 ms (-7.36%)`; M1 Pro `p4096: 8.9907 -> 8.3251 ms (-0.6656 ms / -7.40%)`, `p16384: -0.6657 ms (-7.40%)`.
- **Unified `hc_down Q8_0` Trunk onto Bank-Conflict-Free `sk4_8x8_pad9` (`EXP-036-03`, `crates/evon-metal/shaders/evon_batch.metal`, `crates/evon-metal/src/batch.rs`, `-1` PSO)**:
  - Upgraded `kernel_evon_hc_down_q8_0_mma_sk_fused_t<4u>` (`sk4_8x8_pad9`, `tg_x` stride `12u -> 9u`, `9.00 KiB` SRAM, 1-way `32/32` banks, `N_SG=4` contiguous split-K). Stage-1 beat `sk4_s12` **`16/16` on both chips** (`B=32`: M2 Max `3.4209 -> 3.0023 ms [-0.4186 ms / -12.24%]`, M1 Pro `10.1939 -> 9.1273 ms [-1.0667 ms / -10.46%]`).
  - Deleted `kernel_evon_hc_down_q8_0_sg2x2_sk8_b32` (`-1` PSO, `BatchPipelines: 77 -> 76`, total live PSOs `194 -> 193`) and `encode_hc_down_sk4_batch`, unifying all 4 trunk callers and `profile_stage2c3e` onto `encode_hc_down_batch` (`n_tok >= 9 && !is_q4k`). Note: `sg2x2_sk8_b32` (`N_SG=8` strided split-K) previously ran only inside `profile_stage2c3e` while trunk called `sk4_s12`; swapping `sg2x2_sk8_b32` into trunk caused M1 Pro concurrent Test 2 `decode_parity=2/3` (`EXP-036-04`, reverted under strict parity).

### Documented Falsifications (`EXP-036-01`, `EXP-036-04`)
- **`EXP-036-01` (`FRN-027` — MoE `5N/5O/5P` prefetch trim)**: Rejected (`0/16` across all variants/dtypes/distributions/chips: M2 Max `+5.60%..+15.79%`, M1 Pro `+4.33%..+11.93%`), extending `LAW-022` to Apple7 M1 Pro and `5N IQ2_XXS`.
- **`EXP-036-04` (`sg2x2_sk8_b32` trunk swap)**: Rejected (`REJECT_PRECISION`) after `N_SG=8` strided split-K flipped M1 Pro `bench_stage2c4b_concurrent` Test 2 decode parity `3/3 -> 2/3`; unified onto `N_SG=4` contiguous `sk4_8x8_pad9` (`3/3` restored).

### Verified (6 Local Quality Gates + Dual-Host 4-Leg AB/BA + All 7 Acceptance Suites, ALL 14 `swap_delta == 0.00 MB`)
- **M1 Pro `14c` `16 GiB` 4-leg AB/BA (`v0.1.25-lts` vs `v0.1.26`)**: `b8_p64` **`63.790 -> 63.631 ms (-0.159 ms / -0.25%)`**, `b8_p4096` **`66.900 -> 66.595 ms (-0.305 ms / -0.46%)`** (`qsa_core -0.204 ms / -6.37%`), `b32_p64` **`163.351 -> 162.904 ms (-0.447 ms / -0.27%)`**, `b32_p4096` **`172.107 -> 170.795 ms (-1.313 ms / -0.76%)`** (`qsa_core 10.115 -> 9.393 ms / -0.722 ms / -7.14%`). *(Standalone `hc_down` column in `profile_stage2c3e` rose `+1.499 ms` only because `v0.1.25` profiled `sg2x2_sk8_b32` instead of the trunk's `sk4_s12`.)*
- **M2 Max `38c` `96 GiB` 4-leg AB/BA (`v0.1.25-lts` vs `v0.1.26`)**: `b8_p4096` `full 34.908 -> 34.306 ms (-0.602 ms / -1.73%)` (`qsa_core -0.145 ms / -8.21%`), `b32_p64` `full 82.222 -> 78.664 ms (-3.559 ms / -4.33%)` (`qsa_core -0.069 ms / -6.61%`), `b32_p4096` `qsa_core -0.051 ms (-1.08%)`. *(Ambient contention caveat: `B2 b32_p4096` spiked `78.119 -> 94.540 ms` with `gap 8.972 -> 17.374 ms`, yielding mean `b2_p64 +0.939 ms (+6.49%)`, `b3_p64 +1.213 ms (+6.71%)`, and `b32_p4096 full +0.881 ms (+1.03%)` despite `qsa_core -0.051 ms`; clean M1 Pro OptA AB/BA was stable to `~0.1%`.)*
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `pi_agent_native` `12/12` avg **`110.60 tok/s`** (best `150.46`, `733/852` MTP), `e2e` `12/12` parity (`coding_lru 124.49`, `tool_call_read 126.18`, `reasoning_low 87.20`, `pre4k 401.7 tok/s`, `pos_64 mtp_b1 1.524 ms`), **`64K` `PASS **91847**` (`prefill 370.06 tok/s`, `ttft 196,966.0 ms` [-4.68 s], `decode 82.64 tok/s`, `mtp=5/5`)**, `concurrent` `4/4+3/3+4/4` (`conc 79.07 / 1.53x`, `dec_agg 124.51 / 1.78x`, `starv=0`), `ttft_harnesses` `12/12` (`371.6..875.7 ms`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 143.0..302.8 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 102.51 tok/s`), `core 10.036–11.719 GiB`, **`swap_delta = 0.00 MB`**.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `pi_agent_native` `12/12` avg **`56.65 tok/s`** (best `67.85`, `733/852` MTP), `e2e` `12/12` parity (`coding_lru 56.85`, `tool_call_read 62.17`, `reasoning_low 45.93`, `pre4k 184.7 tok/s`, `pos_64 mtp_b1 3.672 ms`), **`64K` `PASS **91847**` (`prefill 179.15 tok/s`, `ttft 406,869.8 ms` [-3.59 s], `decode 33.86 tok/s` [+10.8%], `mtp=5/5`)**, `concurrent` `4/4+3/3+4/4` (`conc 38.41 / 1.41x`, `dec_agg 68.11 / 1.70x`, `starv=0`, Test 2 `3/3`), `ttft_harnesses` `12/12` (`795.6..1,801.7 ms`, max `34.91x`, `db=0`), `evonwork_lts` `ALL PASS` (`#30: 281.7..589.4 ms`, `#32: 27/27 + 1/1 restart`, `#34: 38/40 53.68 tok/s`), `core 10.031–10.541 GiB`, **`swap_delta = 0.00 MB`**.
- *Note: Frozen LTS branch `lts/v0.1.25` (`v0.1.25-lts`) and `lts/v0.1.24` (`v0.1.24-lts`) remain intact and immutable.*

## [0.1.25-lts] - 2026-12-30

### Added (LTS Branch `lts/v0.1.25` & Release Tag `v0.1.25-lts` — EvonWork Issues `#30..#34`)
- Cut dedicated Long-Term Support branch **`lts/v0.1.25`** and immutable release tag **`v0.1.25-lts`** from verified `v0.1.25`, keeping `v0.1.23-lts`, `v0.1.24-lts`, and `lts/v0.1.24` intact and immutable.
- **Issue `#30` — Browser, Computer & Mixed `EvonWork` Tool Catalogs (`crates/evon-server/data/phase1_cartridges.json`, `ttft.rs`, `protocol.rs`)**:
  - Added 4 sanitized `<tools>`-only `evonwork` cartridges (`evonwork-mixed-plugins-tools-low` 33t, `evonwork-browser-focus-low` 14t, `evonwork-computer-focus-low` 7t, `evonwork-essentials-plugins-tools-low` 14t), bringing `--ttft-presets evonwork` from `5` to **`9`** configured cartridges (`14` embedded total across Phase-1 adapters).
  - Sorted tool catalogs by function name in `EvonWorkAdapter::normalize` and `DeepSeekHarnessAdapter::normalize`, added `startup_warmup_ms` to `GET /v1/ttft/status` (separated from runtime `/v1/ttft/warmup`), and added `x-evon-prompt-tokens` header on non-streamed responses.
  - Verified live post-readiness streamed Turn-1 TTFT with reversed tool order: **M2 Max `147.7–326.5 ms`** (`93.3%–99.3%` cached), **M1 Pro 16 GiB `284.7–571.8 ms`** (`93.3%–99.3%` cached), unknown-plugin fallback `200`, multi-tenant scope isolation `PASS`.
- **Issue `#31` — Native Structured Output & Strict JSON Schema (`crates/evon-sampler/src/json_schema.rs`, `evon-metal/src/engine.rs`, `evon-server/src/{protocol,native_backend,routes}.rs`)**:
  - Exposed additive `structured_output` capability metadata on `GET /health` (`json_object`, `json_schema`, `strict_only: true`, `constrained_decoding: true`, `independent_verifier: true`, `max_depth: 8`, `max_nodes: 128`, `max_spec_bytes: 32768`, `max_enum_values: 128`).
  - Added byte-level `JsonConstraintAutomaton` logit masking (blocking special tokens, Markdown fences, duplicate object keys, trailing junk, handling partial UTF-8 BPE splits), explicit HTTP `400` pre-admission validation (`invalid_json_schema`, `unsupported_tool_choice`), forced `effort = "off"` with schema instruction appended after `sys_anchor_prompt`, and independent strict verification on both non-streamed and streamed SSE responses (failing closed with `structured_output_invalid` on truncation or mismatch).
  - Verified live on both hosts (`bad_schema=400`, `bad_tc=400`, `json_object`, `json_schema` incl. `reasoning_effort="low"`, streamed SSE, tool follow-up with `tool_choice="none"`, Work TTFT cache preserved at `4480` tokens).
- **Issue `#32` — Unfenced JSON After `read_ci_run` & GGUF Chat Template Alignment (`crates/evon-gguf/src/tokenizer.rs`, `crates/evon-server/src/native_backend.rs`)**:
  - Aligned `render_qwen4_chat_prompt` with GGUF `tokenizer.chat_template` (contiguous text-only `tool_call_id` run sorting + literal `"xhigh"` effort).
  - When a tool-followup request carries no caller `system` message and no `response_format`, prepend an unfenced-JSON system instruction while keeping `sys_anchor_prompt` anchored on unmodified `# Tools` and preserving caller system prompts intact.
  - Verified **`27/27`** receipts (`aa8611dd92`, `c661eefd33`, `872f7a1180` + 24 randomized) + **`1/1`** fresh engine restart = **`28/28` unfenced exact JSON** on both M2 Max and M1 Pro 16 GiB (`caller_system_prompt_preserved=true`).
- **Issue `#33` — Authoritative `weights-manifest.json` (`weights-manifest.json`, `crates/evon-server/src/weights_manifest.rs`, `.github/workflows/release.yml`)**:
  - Published machine-readable `weights-manifest.json` (`iq1-research-v1` / `MemoryLake-Agent-IQ1`, revision `6b9bcef569dab934c21786cc4ac90adbb8a5062a`) both inside the release tarball and as a standalone asset with `.sha256`.
  - Added `GET /v1/weights/manifest`, `/health` `weights_manifest`, `--print-weights-manifest`, `--verify-weights-sha256` (pure-Rust streaming FIPS 180-4 SHA-256), and `verify_model_dir` (clean-install, offline reuse, and mixed-revision rejection).
- **Issue `#34` — Opt-In Authenticated Per-Request Decode Provenance (`crates/evon-server/src/{protocol,backend,native_backend,routes}.rs`, `evon-metal/src/engine.rs`)**:
  - Added opt-in (`X-Evon-Diagnostics: 1`), authenticated `GET /v1/requests/{id}/provenance` backed by a 64-entry prompt-free ring buffer (`401` unauthenticated, `404` without opt-in) plus `X-Evon-Decode-Mode: target_only | auto` header (`400` on invalid value).
  - Exposes `decode_mode` (`target_only` | `target_plus_mtp`), `ordered_sources` (`"target"` | `"draft"` | `"forced"`, bounded at `256`), compact `EvonWork`-compatible `token_path` (`"T"`/`"D"`/`"F"`), `speculative_proposed`/`speculative_drafted`/`speculative_accepted`, and explicit `null` + status (`lookup_accepted: null` / `"unsupported"`, `expert_path: null` / `"unavailable_gpu_resident"`).
  - Verified bit-identical trajectories on both hosts: deterministic `first_edit` (`59` tok, `38/40` accepted, M2 Max `106.86 tok/s` / M1 Pro `53.62 tok/s`), `target_only` (`59` tok, `62.30` / `42.47 tok/s`), `plain_read_control` (`25` tok, `17/17` accepted, `79.64` / `55.43 tok/s`).

## [0.1.25] - 2026-12-30

### Changed & Removed (`PRIN-OCCAM` — `-1` PSO, `BatchPipelines: 78 -> 77`, Total PSOs `195 -> 194`)
- **Removed Dead Metal Kernels & `v4b_t512` PSO (`EXP-035-02`, `OCC-035-02`, `crates/evon-metal/shaders/{evon_batch,evon_moe_iq}.metal`, `crates/evon-metal/src/batch.rs`, `diff_bits == 0`)**:
  - Stage-1 16-pair dual-host AB/BA proved `kernel_evon_gdn_conv_ssm_evdn_v6_bt16_snap_t512` beat `v4b_t512` `7/7` on M2 Max (`-1.0%..-14.2%`) and `5/7` on M1 Pro (`-0.3%..-3.6%`, 2 near-ties `+0.0044`/`+0.0574 ms`) with `diff_bits == 0`.
  - Deleted `v4b_t512` (`-1` PSO, routing `n_tok >= 3` snap to `v6_bt16_snap_t512`), `EvbGdnEvdnArgs`, `kernel_evon_gdn_evdn_batch`, and 7 uninstantiated `evon_moe_iq.metal` `kernel void` templates.

### Documented Falsifications (`OCC-035-01`)
- **`EXP-035-01` (`FRN-023` — `blk.1` `ple` `BF16` planar `tg_x` GEMM)**: Rejected (`REJECT_PERF`, `0/16` wins across `B=1..32` on both M2 Max `+20%..+237%` and M1 Pro `+2.4%..+327%`, `diff_bits == 0`). Shared-memory staging + barriers + register pressure lost to Apple Silicon SLC `float4` broadcast in `mm_bf16_f32_nr4_bt4`.

### Verified (6 `--locked` Gates + Dual-Host 4-Leg AB/BA + 6 Canonical Suites + Live `eval_evonwork_lts_issues`, ALL `swap_delta == 0.00 MB`)
- **M1 Pro `14c` `16 GiB` 4-leg AB/BA (`v0.1.24-lts` vs `v0.1.25`)**: `b3_p64` `41.059 -> 40.936 ms (-0.124 ms / -0.30%)`, `b8_p64` `-0.004 ms`, `b32_p64` `-0.127 ms (-0.08%)`, `b32_p4096` `-0.072 ms (-0.04%)`.
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**: `pi_agent_native` `12/12` avg `105.20 tok/s` (`best 139.74`), `e2e` `12/12` parity (`coding_lru 119.34`, `tool_call_read 126.63`, `pre4k 381.9 tok/s`, `ctx_64k bat_b1 12.304 / bat_b2 15.676 / bat_b3 23.194 ms`), `64K` `PASS **91847**` (`361.48 tok/s`, `79.64 tok/s`, `mtp=5/5`), `concurrent` `4/4+3/3+4/4` (`dec_agg 132.77 tok/s / 1.71x`, `starv=0`, CoW bit-exact), `ttft_harnesses` `12/12` (`381.7..895.1 ms`, max `35.54x`), `evonwork_lts` `ALL PASS` (`10.037–11.716 GiB`, `swap_delta = 0.00 MB`).
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**: `pi_agent_native` `12/12` avg **`56.24 tok/s`** (`best 67.83`), `e2e` `12/12` parity (`coding_lru 56.91`, `tool_call_read 61.95`, `pre4k 183.5 tok/s`), `64K` `PASS **91847**` (`177.58 tok/s`, `ttft 410.5 s`, `30.55 tok/s`, `mtp=5/5`), `concurrent` `4/4+3/3+4/4` (`dec_agg 67.86 tok/s / 1.70x`, `starv=0`, CoW bit-exact), `ttft_harnesses` `12/12` (`771.9..1,786.4 ms`, max `37.58x`), `evonwork_lts` `ALL PASS` (`10.032–10.541 GiB`, `swap_delta = 0.00 MB`).

## [0.1.24-lts] - 2026-12-30

### Added (LTS Branch `lts/v0.1.24` & Release Tag `v0.1.24-lts`)
- Cut dedicated Long-Term Support branch **`lts/v0.1.24`** and immutable release tag **`v0.1.24-lts`** from verified `v0.1.24` (`44282da` + Linux rustdoc fix `923eed9`), keeping `v0.1.23-lts` intact and immutable.
- Synchronized all repository documentation and metadata (`README.md`, `ARCHITECTURE.md`, `AGENTS.md`, `CLAUDE.md`, `llms.txt`, `SECURITY.md`, `docs/TTFT_FRAMEWORK.md`, `experiments/REPORT.md`, `experiments/manifest.json`, and `crates/evon-server/tests/lts_evonwork_contract.rs`) to reference `lts/v0.1.24` / `v0.1.24-lts` under `PRIN-DOC-SYNC`.
- Zero Metal kernel or PSO changes from `v0.1.24` (`EXP-034-02` `5Q` `my_kv[32][9]`, `diff_bits == 0`). `GET /health` and `--print-config-json` emit `"version": "0.1.24", "lts": true, "release_channel": "lts", "contract_version": "evonwork-v1"`; `lts_evonwork_contract` (`4/4`) passes unchanged.

## [0.1.24] - 2026-12-29

### Changed
- **QSA `5Q` Phase-1 Column-Major `my_kv[32][9]` SRAM Layout (`crates/evon-metal/shaders/evon_qsa_ple.metal`, `crates/evon-metal/src/qwen4.rs`, `EXP-034-02`, `0` new PSOs, `diff_bits == 0`)**:
  - Replaced `my_kv[8][36]` (4-way `float4` WRITE bank conflict on `8/32` banks + transposed `simdgroup_load`) with column-major `my_kv[32][9]` (`stride=9`, 2-way scalar scatter WRITE across `20/32` banks + non-transposed `simdgroup_load(..., 9u)`), keeping `4,608 B` `tg_kv` and `14,432 B` total SRAM identical while keeping Phase-3 `P*V` `float4`-aligned (`stride=36`).
  - Updated `qwen4.rs` occupancy assertion to match `max_tg >= 512` and exact `static_threadgroup_memory_length() == 14_432`.
  - Stage-1 16-pair dual-host AB/BA: **42/42 (`16/16`) wins**, `diff_bits == 0` — M2 Max `38c` `-9.34%..-15.52%` (`B=32 p=4K..72K`: `-0.397..-0.603 ms`), M1 Pro `14c` `-10.34%..-11.73%` (`B=32 p=4K..72K`: `-1.085..-1.179 ms`).
- **Repository-Wide Documentation Overhaul & Permanent Release Doc-Parity Rule (`PRIN-DOC-SYNC`)**:
  - Rewrote `README.md`, `ARCHITECTURE.md`, `AGENTS.md`, `CLAUDE.md`, `llms.txt`, `CONTRIBUTING.md`, `SECURITY.md`, and `experiments/REPORT.md` to reflect the pure-Rust + bare-metal Metal 3.2/4 dual-host architecture (`M2Max38c` & `M1Pro14c`, `8` `.metal` shaders, `EvonTtftFramework`, `EVONSNAP` v2 `F_NOCACHE`, frozen `evonwork-v1` contract).
  - Updated `Makefile` (`-std=metal3.2 -Wall -Wextra -Werror`), `docs/CICD_MIGRATION.md`, `docs/TTFT_FRAMEWORK.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/{bug_report,experiment_proposal}.yml`, `experiments/manifest.json` (version `0.1.24`, dual-host hardware + `v0.1.23-lts` & `v0.1.24` artifacts), and doc comments in `crates/evon-server/src/{backend,lib}.rs`.
  - Enshrined `PRIN-DOC-SYNC` in `AGENTS.md`, `CONTRIBUTING.md`, and `.github/PULL_REQUEST_TEMPLATE.md` so every release updates all docs, manifests, and links to withstand global developer review.

### Removed
- Deleted obsolete pre-Stage-2 documentation `docs/PROJECT_BOARD.md` and `docs/POST_TRAINING.md` and removed the stale Wave-10-Stage-1 `Unreleased` block in `CHANGELOG.md`.

### Documented Falsifications (`OCC-034-01`, `OCC-034-02`)
- `OCC-034-01` (`EXP-034-03`): Rejected `qsa_prep_batch` `tpg=64` rewrite — Round-1 `float4` `simd_sum` showed 1-ULP rounding diffs (`1.19e-7..4.77e-7`) + a WAR race; Round-2 `exact_t64` achieved `0` diffs across `160/160` configs but regressed `B=4,8` `+12.3%..+59.6%` (`0/16`) due to 4× strided scalar reads.
- `OCC-034-02` (`EXP-034-01`): Reverted `M1Pro14c` `5NP` `C2=(4,8,16,8)` at `n_tok=32` after `eval_longctx_64k` (`72,890` tok on Metal 4) shifted needle output `"**91847**" -> "91847"` (`7 tok 5/5 -> 5 tok 4/4`); a `2×2` `{M2Max, M1Pro} × {m2max, m1pro}` matrix isolated the shift strictly to `M1Pro` Metal 4 + `C2(4,8,16,8)`.

### Verified (Dual-Host 4-Leg AB/BA & All 6 Acceptance Suites, ALL 12 `swap_delta == 0.00 MB`)
- **Apple M2 Max (`38c`, `96 GiB`, Metal 3.2)**:
  - Idle 4-leg AB/BA steady-state (`B2` vs `A2`): `b32_p4096` `full 77.797 -> 75.418 ms`, `qsa_core 4.871 -> 4.624 ms (-0.247 ms / -5.07%)`; `b1_p64` `11.605 -> 11.595 ms`; `b8_p64` `33.017 -> 32.853 ms`; `b32_p64` `78.043 -> 77.498 ms`.
  - `bench_stage2c3b`: `12/12` greedy parity, `coding_lru adaptive = 127.31 tok/s`, `tool_call_read adaptive = 121.61 tok/s`, `prefill_4096 = 383.5 tok/s`, `mtp_b1 = 1.886 ms`, `active_core = 10.528 GiB`, `swap_delta = 0.00 MB`.
  - `eval_pi_agent_native`: `12/12 PASS`, avg `117.73 tok/s` (best `162.31`), `733/852` MTP (`86.0%`), `active_core = 10.035 GiB`, `swap_delta = 0.00 MB`.
  - `eval_longctx_64k`: **`PASS **91847**`**, `prefill = 363.12 tok/s`, `ttft = 200,733.4 ms (-1.31 s vs v0.1.23-lts)`, **`decode = 100.73 tok/s`**, `mtp=5/5`, `active_core = 10.536 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `conc = 79.44 tok/s (1.40x)`, `decode_agg = 132.00 tok/s (1.69x)`, `starv=0`, `cow=true`, `active_core = 11.719 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: `12/12 PASS`, `warm = 378.5..927.6 ms` (up to `36.88x`), `db=0`, `tenant_iso=PASS`, `active_core = 10.548 GiB`, `swap_delta = 0.00 MB`.
- **Apple M1 Pro (`14c`, `16 GiB`, Metal 4)**:
  - 4-leg AB/BA (`A1/A2` vs `B1/B2`, swap unchanged `1627.62M -> 1627.62M`): **`b32_p4096` `full 173.313 -> 172.131 ms (-1.183 ms / -0.68%)`, `qsa_core 11.252 -> 10.118 ms (-1.134 ms / -10.08%)`**; `b1_p64 21.296/22.113 -> 21.776/22.137 ms`; `b8_p64 63.530/63.681 -> 63.809/63.518 ms`; `b32_p64 163.437/163.495 -> 163.418/163.442 ms`.
  - `bench_stage2c3b`: `12/12` greedy parity, `coding_lru adaptive = 56.76 tok/s`, `tool_call_read adaptive = 61.88 tok/s`, `prefill_4096 = 183.4 tok/s`, `mtp_b1 = 3.676 ms`, `active_core = 10.523 GiB`, `swap_delta = 0.00 MB`.
  - `eval_pi_agent_native`: `12/12 PASS`, avg `55.17 tok/s` (best `67.81`), `733/852` MTP (`86.0%`), `active_core = 10.031 GiB`, `swap_delta = 0.00 MB`.
  - `eval_longctx_64k`: **`PASS **91847**`**, `prefill = 177.58 tok/s`, **`ttft = 410,468.8 ms (-2.71 s vs v0.1.23-lts)`**, `decode = 30.25 tok/s`, `mtp=5/5`, `active_core = 10.530 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `conc = 38.33 tok/s (1.42x)`, `decode_agg = 67.90 tok/s (1.70x)`, `starv=0`, `cow=true`, `active_core = 10.480 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: `12/12 PASS`, `warm = 763.1..1,796.2 ms` (up to `38.00x`), `db=0`, `tenant_iso=PASS`, `active_core = 10.540 GiB`, `swap_delta = 0.00 MB`.

## [0.1.23-lts] - 2026-12-29

### Added (First LTS Release — Frozen `evonwork-v1` Integration Contract)
- **Workspace Version & Additive LTS Metadata (`Cargo.toml`, `Cargo.lock`, `crates/evon-server/src/routes.rs`, `crates/evon-server/src/main.rs`)**:
  - Bumped workspace version to `0.1.23` (git tag `v0.1.23-lts`, synced `--locked` `Cargo.lock`).
  - Added additive LTS metadata (`"version": "0.1.23"`, `"lts": true`, `"release_channel": "lts"`, `"contract_version": "evonwork-v1"`) to both `GET /health` and `--print-config-json` without breaking any existing CLI flag, HTTP endpoint, or OpenAI SSE wire field.
  - Frozen `evonwork-v1` contract across future `v0.1.x` SOTA iterations: CLI flags, `GET /health`, `POST /v1/chat/completions` streaming SSE (`<think>` + `tool_calls` + `data: [DONE]`), `prompt_cache_key` tenant isolation, `GET /v1/ttft/status`, `POST /v1/ttft/warmup`, and graceful `SIGTERM` drain.
- **Automated LTS Contract & Resilience Test Suite (`crates/evon-server/tests/lts_evonwork_contract.rs`, `4/4` PASS)**:
  - Verifies CLI flag freeze & `--print-config-json` LTS metadata.
  - Verifies `GET /health`, `GET /v1/ttft/status`, `POST /v1/ttft/warmup`, SSE streaming wire format, and tenant `scoped_cache_key` isolation.
  - Verifies `EVONSNAP` v2 corruption/upgrade resilience (corrupt magic, old v1, wrong fingerprint, truncated file, wrong KV mode rejected cleanly without panic or state corruption).
  - Verifies 50× rapid SSE connect+abort cancellation leaves zero leaked permits (`active == 0`, `queued == 0`).

### Changed & Merged
- **Safe CI Security Merge (`origin/main` `d4dea679fc527ed0959d03ec40c1914a69dc3260`)**:
  - Merged `d4dea67` preserving **all 5** `environment:` owner-review gates (`owner-approval` on `bench-gate.yml` and `release.yml`; `owner-main`/`owner-approval` expression on all 3 `ci.yml` jobs) alongside SHA-pinned actions, least-privilege `permissions:`, and `[self-hosted, Linux/macOS, ARM64, evon-local]` runner labels.
- **Zero Metal Kernel / PSO Changes (`0` new PSOs, `diff_bits == 0`)**:
  - Fixed stale `x (256, 1, 1)` header comment to `x (64, 1, 1)` at `crates/evon-metal/shaders/evon_qsa_ple.metal:2834` (`AUD-032-B1` watch).

### Verified (6 `--locked` Gates + Dual-Host Live Server Smoke & 6-Suite LTS Certification, ALL `swap_delta == 0.00 MB`)
- **6 Quality Gates (`v0.1.23_lts_gates.log`, `run_id=2591`)**: `8/8` `.metal` shaders (`xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror`), `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --locked`, `cargo test --workspace --locked --offline` (incl. `lts_evonwork_contract` `4/4`), hygiene (`0` `/Users/` paths, `evonwork` clean). Release binary (`evonmaxinfer-server`, `--release --locked`) built separately and exercised in live smoke on both hosts.
- **Apple M2 Max (`38c`, `96 GB`, Metal 3.2, `run_id=2592, 2594..2599`)** *(load averages `6.92 4.51 2.89 -> 2.03 2.21 2.31`)*:
  - Live `evonmaxinfer-server` (`--ttft-presets evonwork`): `/health` (`version=0.1.23, lts=true, contract_version=evonwork-v1`), `/v1/ttft/status` OK, live SSE `data: [DONE]` OK, clean `SIGTERM`.
  - `bench_stage2c3b`: `12/12` workload×mode exact greedy parity, `coding_lru adaptive = 131.02 tok/s`, `tool_call_read adaptive = 144.53 tok/s`, `pos_64 mtp_b1 = 1.752 ms`, `prefill_4096 = 388.9 tok/s`, `active_core = 10.527 GiB`, `swap_delta = 0.00 MB`.
  - `eval_pi_agent_native`: `12/12` PASS, avg **`119.78 tok/s`**, best `tool_edit_verbatim = 163.53 tok/s`, `733/852` MTP (`86.0%`), `active_core = 10.035 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `b1_p64 = 11.776 ms`, `b3_p64 = 20.870 ms`, `b8_p64 = 31.553 ms`, `b32_p64 = 76.544 ms`, `b32_p4096 = 81.564 ms`.
  - `eval_longctx_64k`: `PASS **91847**` (`72,890` tok), `prefill = 360.8 tok/s`, `ttft = 202,044.4 ms`, `decode = 98.88 tok/s`, `mtp=5/5`, `active_core = 10.536 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `conc = 77.85 tok/s (1.40x)`, **`decode_agg = 135.37 tok/s (1.76x)`**, `ITL min=66.3 med=70.2 max=74.4 ms`, `cow_fork bit_exact=true`, `active_core = 11.718 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 383.1..935.9 ms` (`evonwork_4k_tail_edit_turn3 = 383.1 ms`, `evonwork_standard = 486.9 ms`, `dsh_23t = 486.2 ms`, `pi_turn1 = 478.4 ms`), `tenant_scope_isolation PASS`, `nvme = 1823.0 MB`, `reopen_idx = 2.26 ms`, `active_core = 10.548 GiB`, `swap_delta = 0.00 MB`.
- **Apple M1 Pro (`14c`, `16 GB` hard ceiling, Metal 4, `run_id=2593, 2600..2605`)** *(load averages `2.59 2.70 2.23 -> 1.20 1.34 1.55`; host swap `1741.31 -> 1709.31 MB`, net `-32.00 MB`)*:
  - Live `evonmaxinfer-server` (`--ttft-presets evonwork`): `/health` (`version=0.1.23, lts=true, contract_version=evonwork-v1`), `/v1/ttft/status` OK, live SSE `data: [DONE]` OK, clean `SIGTERM`.
  - `bench_stage2c3b`: `12/12` workload×mode exact greedy parity, `coding_lru adaptive = 56.64 tok/s`, `tool_call_read adaptive = 61.65 tok/s`, `pos_64 mtp_b1 = 3.672 ms`, `prefill_4096 = 182.7 tok/s`, `active_core = 10.522 GiB`, `swap_delta = 0.00 MB`.
  - `eval_pi_agent_native`: `12/12` PASS, avg `56.21 tok/s` *(matching `v0.1.22` `A1=56.18` under initial `load=2.59 2.70 2.23`; subsequent idle `profile` confirms zero kernel delta)*, best `multiturn_read_then_edit = 67.85 tok/s`, `733/852` MTP (`86.0%`), `active_core = 10.031 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `b1_p64 = 22.090 ms`, `b3_p64 = 41.188 ms`, `b8_p64 = 63.665 ms` *(vs `63.639 ms`, `+0.04%`)*, `b32_p64 = 163.550 ms`, `b32_p4096 = 173.357 ms` *(vs `173.289 ms`, `+0.04%`)*.
  - `eval_longctx_64k`: `PASS **91847**` (`72,890` tok), `prefill = 176.4 tok/s`, `ttft = 413,180.9 ms`, `decode = 30.65 tok/s`, `mtp=5/5`, `active_core = 10.531 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `conc = 38.31 tok/s (1.41x)`, `decode_agg = 67.93 tok/s (1.70x)`, `ITL min=137.2 med=140.9 max=159.3 ms`, `cow_fork bit_exact=true`, `active_core = 10.480 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 764.5..1,822.6 ms` (`evonwork_4k_tail_edit_turn3 = 764.5 ms`, `evonwork_standard = 1,063.8 ms`, `dsh_23t = 1,052.8 ms`, `pi_turn1 = 972.2 ms`), `tenant_scope_isolation PASS`, `nvme = 1823.0 MB`, `reopen_idx = 3.21 ms`, `active_core = 10.541 GiB`, `swap_delta = 0.00 MB`.

## [0.1.22] - 2026-12-29

### Changed
- **M1 Pro `14c` `5NP` MoE Threshold Lowering & Dispatch Bug Fixes (`crates/evon-metal/src/moe.rs`, `batch.rs`, `examples/profile_stage2c3e.rs`, `FRN-021`, `0` new Metal PSOs, `diff_bits == 0`)**:
  - Lowered `moe_5np_min_n_tok(ChipProfile::M1Pro14c)` from `12 -> 4` (Stage-1 16-pair AB/BA `run_id=2561`: `B=4..10` won `16/16` on **both** `zipf_code` **`-1.2620..-4.8687 ms (-9.01%..-15.19%)`** and `uniform` **`-0.1420..-1.5130 ms (-1.01%..-4.67%)`**, while `B=3` regressed `+0.0443/+0.3580 ms`). Kept `M2Max38c` at `10` (`run_id=2560`: `B=4..8` `uniform` regressed `+0.3267..+1.0703 ms`, `0/16`; `B=10` won both `zipf -0.6736 ms` and `uniform -0.1173 ms`, `16/16`).
  - Fixed two latent dispatch bugs in `batch.rs`: (1) `L2902, L5340` guarded `if n_tok <= 8 && is_iq_moe` *before* `min_5np` (now `n_tok < min_5np && n_tok <= 8 && is_iq_moe`); (2) `L3120, L3141, L5553, L5574` hardcoded `(12..=32).contains(&n_tok)` for presorted `5P` `moe_dn` (now `(min_5np..=32).contains(&n_tok)`, fixing `B=10..11` on M2 Max and `B=4..11` on M1 Pro!). Synced `profile_stage2c3e.rs` (`L972`, `L1052` `iq1_b01_gu_cfg_for`).
  - Added regression guard test `v0122_moe_5np_thresholds_and_qsa_reduce_parity` in `batch.rs`.
- **QSA Split-KV Reduce Vectorization (`crates/evon-metal/shaders/evon_qsa_ple.metal`, `crates/evon-metal/src/qwen4.rs`, `FRN-008`, `0` new Metal PSOs, `diff_bits == 0`)**:
  - Upgraded `kernel_evon_qsa_gqa_reduce_batch` in place to `tpg=64` `float4` register-direct inverse Hadamard-256 across all 5 `qwen4.rs` call sites (added `head_dim == 256` and 16-byte stride alignment `debug_assert!`s). Deletes `tg_o[256]`, halves SRAM (`2,048 -> 1,024 B`), cuts `threadgroup_barrier`s (`3 -> 1`), eliminates `75%` idle threads.
  - Stage-1 16-pair AB/BA (`16/16` wins on **every** case on **both** chips, `kv_mode=0 & 1` `diff_bits == 0`):
    - M2 Max: `B=1 -3.36%`, `B=4 -41.85%`, `B=8 -50.02%`, **`B=32 -0.0550 ms (-52.91%)`**.
    - M1 Pro: `B=1 -33.33%`, `B=4 -48.38%`, `B=8 -43.40%`, **`B=32 -0.1089 ms (-40.00%)`**.

### Documented Falsifications & Diagnostics (`OCC-032-01`, `EXP-032-03`)
- `OCC-032-01`: Rejected 8-SG SIMD `evq_q4_0_pack_256` rewrite — although edge-case parity passed (`diff_bytes == 0` across all-zero, `-0.0f`, exact `+/-amax` ties, subnormals), M1 Pro `B=32` regressed `+0.0012 ms (+5.76%, 1/16)` and M2 Max `B=32` saved only `-0.0005 ms` (`<< 0.15 ms` OCCAM gate).
- `EXP-032-03` (`AUD-031-B1` Watch #2 closed): Idle 16-sample check of untouched `mm_bf16_mma_b32` (`qsa_idx B=32`, `13,824 B` SRAM) measured `0.2909 ms` M2 Max (`0.2890..0.2951`, matching `v0.1.20` `0.291 ms`) and `0.5163 ms` M1 Pro (`min=0.4311..max=0.5561`, matching `v0.1.20` `0.433 ms`), confirming the `v0.1.21` profile uptick was host-load/DVFS variance.

### Verified (Dual-Host 4-Leg `v0.1.21` vs `v0.1.22` AB/BA & 6-Suite Acceptance, ALL `v0.1.22` `swap_delta == 0.00 MB`)
*(Note: on M1 Pro, cold baseline leg `e2e_v21_a1` saw `swap_delta=370.81 MB`; every `v0.1.22` run had `swap_delta == 0.00 MB`. On M2 Max, `bench_stage2c3b` started under transient host `load averages: 6.27 3.81 2.69`, settling to `1.55 2.78 2.55` before `eval_pi_agent_native` and acceptance suites.)*
- **Apple M2 Max (`38c`, `96 GB`, Metal 3.2)**:
  - `eval_pi_agent_native`: `12/12` (`733/852` MTP), mean `117.25 -> 118.32 tok/s` (`B1=120.51, B2=116.12`), `swap_delta = 0.00 MB`.
  - `bench_stage2c3b`: `48/48` greedy parity, `pos_64 bat_b3 22.114 -> 21.812 ms (-1.37%)`, `ctx_64k bat_b1 13.862 -> 13.774 ms (-0.63%)` *(raw 12-case mean `103.09 -> 97.57 tok/s` during `load=6.27` spike)*.
  - `profile_stage2c3e`: `b1_p64 11.799 -> 11.722 ms`, `b3_p64 27.706 -> 26.392 ms`, `b8_p64 34.372 -> 33.142 ms`, **`b32_p64 79.331 -> 77.247 ms` (`qsa_core 1.028 -> 0.927 ms`, `-9.8%`)**, `b32_p4096 82.290 -> 77.761 ms` *(mostly `gap_ms 13.995 -> 10.666 ms` and MoE variance; `qsa_core` `5.265 -> 5.299 ms`)*.
  - `eval_longctx_64k`: `PASS **91847**`, `prefill = 367.1 tok/s`, `ttft = 198,537.3 ms`, `decode = 99.74 tok/s`, `mtp=5/5`, `active_core = 10.536 GiB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, **`conc = 78.52 tok/s (1.35x, vs 76.68)`**, `decode_agg = 128.46 tok/s (1.62x)`, `active_core = 11.718 GiB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 394.2..923.4 ms`, `tenant_scope_isolation PASS`, `active_core = 10.549 GiB`.
- **Apple M1 Pro (`14c`, `16 GB` hard ceiling, Metal 4)**:
  - `eval_pi_agent_native`: `12/12` (`733/852` MTP), mean `58.17 (56.18/60.16) -> 60.15 (60.32/59.99) tok/s`, `swap_delta = 0.00 MB`.
  - `bench_stage2c3b`: `48/48` greedy parity, `7/12` workload wins (`49.94 -> 49.91 tok/s`), `pos_4k bat_b1 22.738 -> 22.343 ms (-1.74%)`, `ctx_64k bat_b1 23.316 -> 23.198 ms (-0.50%)`.
  - `profile_stage2c3e`: **`b8_p64 65.953 -> 63.639 ms (-2.314 ms, -3.51%, moe_gu 14.812 -> 12.985 ms [-12.3%])`**, **`b8_p4096 69.396 -> 67.097 ms (-2.299 ms, -3.31%)`**, **`b32_p4096 qsa_core 11.393 -> 11.246 ms (-0.147 ms)`**.
  - `eval_longctx_64k`: `PASS **91847**`, `prefill = 176.5 tok/s`, `ttft = 412,923.6 ms`, `decode = 29.25 tok/s`, `mtp=5/5`, `active_core = 10.531 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `conc = 38.29 tok/s (1.42x)`, `decode_agg = 67.83 tok/s (1.70x)`, `ITL min=137.2 med=140.6 max=160.9 ms`, `cow_fork bit_exact=true`, `active_core = 10.480 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 803.0..1,823.5 ms`, `tenant_scope_isolation PASS`, `active_core = 10.540 GiB`, `swap_delta = 0.00 MB` (`1749.31 -> 1741.31 MB` inside TTFT; outer 64K→TTFT snapshot `1757.31 -> 1741.31 MB`).

## [0.1.21] - 2026-12-29

### Changed
- **`blk.40` MTP & 40L Shared-Expert Sub-Op Optimizations (`evon_batch.metal`, `batch.rs`, `0` new Metal PSOs, `diff_bits == 0`)**:
  - Upgraded `hc_down_q4_k_batch` `b1` to `NR0=2` (`max_tg=704`): Stage-1 16-pair AB/BA **`-0.0310 ms (-22.88%, 16/16)`** M2 Max / **`-0.0717 ms (-29.45%, 16/16)`** M1 Pro.
  - Upgraded `kernel_evon_ffn_router_shexp_batch_t<BT>` (`blk.40` `Q4_K` & target 40L `Q8_0`) to single-pass interleaved `wg_shexp`/`wu_shexp` with decoupled `sg_g == 768` gate (`max_tg`: `blk.40` `448->832`, 40L `Q8_0` `1024`):
    - `blk.40 router_shexp_q4k (x8)`: **`-0.1206 ms (-56.66%, 16/16)`** M2 Max / **`-0.1689 ms (-51.55%, 16/16)`** M1 Pro.
    - `40L rs_q80 sg768` `B=1/2/3/6`: M2 Max **`-1.39% / -9.07% / -19.77% / -25.53%`** (`15..16/16`), M1 Pro **`-6.37% / -15.90% / -15.99% / -19.93%`** (`16/16`).
  - Upgraded `ffn_shexp_down_q4_k_batch` `b1` to `NR0=2` (`max_tg 512->768`): **`-0.0289 ms (-36.77%, 16/16)`** M2 Max / **`-0.2340 ms (-42.17%, 16/16)`** M1 Pro.
  - Reordered `blk.40` QSA Step 3 launches small-first: `B=1/2/3` **`-9.16% / -8.60% / -12.76%`** M2 Max / **`-4.56% / -8.60% / -9.03%`** M1 Pro (`16/16`).
  - *Note*: R1 (`run_id=2529`) missed the interleaved `wg_shexp`/`wu_shexp` single-pass loop and patched `encode_mm_bf16_scalar` instead of `encode_mm` (`n_tok 2..=8`); both fixed cleanly in R2 (`run_id=2530` gates passed).
- **BF16 `qsa_idx` Dispatch Routing (`crates/evon-metal/src/batch.rs`, `0` net new PSOs, `diff_bits == 0`)**:
  - Routed `n_tok >= 2` (`2..=8`) to `mm_bf16_f32_nr4_bt4` inside `encode_mm`, while keeping `mm_bf16_f32` for `B=1` (Stage-1 `B=1` `nr4_bt4` regressed `+30.60%` M2 Max / `+44.35%` M1 Pro, `0/16`, `OCC-031-03`).
  - Stage-1 `10L qsa_idx` `B=2/3/4/6/8`: M2 Max **`-10.95%..-52.43%`**, M1 Pro **`-6.21%..-48.67%`** (`16/16`).
  - `profile_stage2c3e` `b8_p64` `qsa_idx`: M2 Max `0.244 -> 0.125 ms (-48.8%)` (`b8_p4096`: `0.242 -> 0.139 ms`, `-42.4%` raw), M1 Pro `0.673 -> 0.347 ms (-48.4%)`. *(Note: untouched `n_tok >= 9` `b32_p64/b32_p4096 qsa_idx` ticked up `+24.8%/+27.6%` in profile; re-check idle in `v0.1.22`.)*
- **Chip-Specialized `5N/5O/5P` MoE Crossover (`crates/evon-metal/src/moe.rs`, `FRN-018`)**:
  - Lowered `moe_5np_min_n_tok(M2Max38c)` to `10` (Stage-1 `40L` `B=10`: `zipf -0.674 ms [-5.42%, 16/16]`, `uniform -0.106 ms [-0.84%, 14/16]`; `B=6` regressed `+0.502/+1.054 ms`, `0/16`).
  - Kept `M1Pro14c` at `12` in this frozen binary; Stage-1 `M1 Pro 14c` discovery queued as `FRN-021` for `v0.1.22` (`zipf B=6..12 -1.91..-6.01 ms [-9.57%..-16.05%, 16/16]`, `uniform -0.30..-1.55 ms [16/16]`).
- **Regression Guards (`crates/evon-metal/src/batch.rs`)**:
  - Added `v0121_cross_batch_parity()` and updated `max_tg` occupancy guards (`hc_down_q4k`, `router_shexp_q4k`, `40L rs_q80`, `shexp_dn_q4k`).

### Documented Falsifications (`OCC-031-01..03`, `LAW-043`)
- `OCC-031-01`: `mtp_eh_proj_batch` `nr1_h4` / `nr2` rejected (`max_tg=384`): M2 Max `+17.49% / +110.92% (0/16)`, M1 Pro `-0.55% (11/16) / +107.95% (0/16)`.
- `OCC-031-02` / `LAW-043` (`FRN-002` `KILLED`): `Q5_K` (`465 MB`) & `Q4_K` (`570 MB`) `mma32_b8` `packed_float4` (`S_w=33, S_x=9`, `5,376 B`) regressed on both Apple8 M2 Max (`Q5_K v2a +16.15..+17.09%`, `v2b +1.91..+2.04%`, `Q4_K v2 +2.77..+2.90%`) and Apple7 M1 Pro (`Q5_K v2a +13.48..+13.98%`, `v2b +2.13..+2.31%`, `Q4_K v2 +3.11..+3.19%`, `0/16`); hoist-only `v1c_u16_36` saved up to `-0.0324 ms` (M1 Pro `Q5_K B=8`, `4.6x` below the `0.15 ms` OCCAM gate).
- `OCC-031-03`: Kept `mm_bf16_f32` for `B=1` (`nr4_bt4` regresses `+30.60%` M2 Max / `+44.35%` M1 Pro, `0/16`).

### Verified (Dual-Host 4-Leg `v0.1.20` vs `v0.1.21` AB/BA & 6-Suite Acceptance, ALL `v0.1.21` `swap_delta == 0.00 MB`)
*(Note: on M1 Pro, the cold baseline `v0.1.20` `e2e_v20_a1` leg saw `swap_delta=82.31 MB` and `e2e_v20_a2` saw `4.75 MB`; every `v0.1.21` run across E2E/PI/64K/concurrent/TTFT had `swap_delta == 0.00 MB`.)*
- **Apple M2 Max (`38c`, `96 GB`, Metal 3.2)**:
  - `eval_pi_agent_native`: **`12/12` task wins**, mean `112.83 -> 116.87 tok/s` (**`+4.04 tok/s`, `+3.58%`**), best `tool_edit_verbatim 149.28 tok/s`, `733/852` MTP (`86.0%`), `active_core = 10.035 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c3b`: `48/48` greedy parity, `pos_64 bat_b1 11.999 -> 11.806 ms (-1.60%)`, `pos_64 bat_b3 22.400 -> 21.094 ms (-5.83%)`, `pos_64 mtp_b1 1.895 -> 1.792 ms (-5.46%)`, `ctx_64k bat_b3 24.869 -> 24.183 ms (-2.76%)`. *(Note: raw 12-case workload mean `99.84 -> 97.37 tok/s` due to cool-start burst in `A1` `reasoning_low k1=110.0` vs `A2=83.3 / B1=88.4`; `profile_stage2c3e` ran under host `load=2.61..2.90` inflating `gap_ms`.)*
  - `eval_longctx_64k`: `PASS **91847**`, `prefill = 370.1 tok/s`, `ttft = 196,930.7 ms`, `decode = 100.24 tok/s (+7.02 vs v0.1.20)`, `mtp=5/5`, `active_core = 10.536 GiB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `conc = 76.68 tok/s (1.32x)`, `decode_agg = 129.61 tok/s (1.62x)`, `active_core = 11.718 GiB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 379.2..936.6 ms`, `tenant_scope_isolation PASS`, `active_core = 10.548 GiB`, `nvme_mb = 1823.0 MB`, `reopen_idx = 2.38 ms`.
- **Apple M1 Pro (`14c`, `16 GB` hard ceiling, Metal 4)**:
  - `eval_pi_agent_native`: **`12/12` task wins**, mean `55.15 -> 60.17 tok/s` (**`+5.02 tok/s`, `+9.11%`**), best `tool_edit_verbatim 69.59 tok/s`, `733/852` MTP (`86.0%`), `active_core = 10.031 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c3b`: `48/48` greedy parity, **`9/12` workload wins (`49.02 -> 49.93 tok/s`, `+1.86%`)**, `pos_64 mtp_b1 3.719 -> 3.671 ms (-1.30%)`, `pos_64 bat_b3 41.915 -> 41.270 ms (-1.54%)`, `ctx_64k bat_b3 44.738 -> 44.103 ms (-1.42%)`.
  - `profile_stage2c3e`: `b8_p64` full `67.264 -> 65.953 ms (-1.311 ms, -1.95%)`, `router+shexp 4.675 -> 3.933 ms (-15.9%)`, `qsa_idx 0.673 -> 0.347 ms (-48.4%)`.
  - `eval_longctx_64k`: `PASS **91847**`, `prefill = 176.5 tok/s`, `ttft = 413,060.9 ms`, `decode = 31.36 tok/s`, `mtp=5/5`, `active_core = 10.531 GiB`, `swap_delta = 0.00 MB`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `conc = 38.38 tok/s (1.42x)`, `decode_agg = 68.28 tok/s (1.71x)`, `ITL min=137.2 med=140.9 max=160.0 ms`, `cow_fork=(16->3, rc=3/1, bit_exact=true)`, `active_core = 10.481 GiB`, `swap_delta = 0.00 MB`.
  - `bench_ttft_harnesses`: **`12/12 PASS`**, `db=0`, `warm = 803.5..1,825.0 ms`, `tenant_scope_isolation PASS`, `active_core = 10.540 GiB`, `swap_delta = 0.00 MB`, `nvme_mb = 1823.0 MB`, `reopen_idx = 2.85 ms`.

## [0.1.20] - 2026-12-29

### Changed
- **Narrow-M `Q5_K` & `Q4_K` Live-Range Decompression (`evon_batch.metal`, `0` new Metal PSOs, `diff_bits == 0`)**:
  - Upgraded `kernel_evon_mm_q5_k_l1_nr2_t<BT>` (`BT=2, 3`) in place (`M1_reg_split`): deferred `dm0`/`dm1` loads and scoped `(ha,hb)`/`(hc,hd)` and `(la,lb)`/`(lc,ld)` activation live ranges while preserving the exact IEEE-754 FMA tree and `LAW-032` `if (t < args.n_tok)` guard. Lifts `B=3` `max_tg` from `512 -> 576` (`FRN-019` resolved):
    - Stage-1 16-pair AB/BA (`run_id=2495/2496`): `B=3` **`-0.441 ms (-14.02%, 16/16)`** M2 Max / **`-0.377 ms (-4.72%, 16/16)`** M1 Pro; `B=2` `-0.034 ms (9/16)` M2 Max / **`-0.068 ms (-1.13%, 16/16)`** M1 Pro.
    - `profile_stage2c3e` `b3_p64` (`Q5_K` sum): M2 Max `3.145 -> 2.698 ms (-0.447 ms, head 2.040 -> 1.735 ms)`, M1 Pro `8.448 -> 8.170 ms (-0.278 ms, head 5.531 -> 5.315 ms)`.
  - Upgraded `kernel_evon_mm_q4_k_nr2h_t<BT>` (`BT == 2 || BT == 6`) in place (`M3_reg_split`, keeping `BT=3,4,5` unchanged after `B=3` dropped `max_tg 640->576`). Lifts `B=6` `max_tg` from `448 -> 512`:
    - Stage-1 16-pair AB/BA: `B=6` **`-0.530 ms (-7.57%, 16/16)`** M2 Max / **`-0.971 ms (-5.15%, 16/16)`** M1 Pro; `B=2` **`-0.062 ms (-1.68%, 13/16)`** M2 Max / **`-0.072 ms (-0.95%, 16/16)`** M1 Pro.
- **QSA `5R` Bank-Conflict-Free Padded Column-Major SRAM (`evon_qsa_ple.metal`, `0` new PSOs, `diff_bits == 0`)**:
  - Upgraded `kernel_evon_qsa_idx_score_k128_5r_t<PAGED>` in place to `tg_k[128][17]` (`8,704 B`, `gcd(17, 32) = 1` true 1-way bank-conflict-free on 32-bank × 4 B Apple SRAM) with non-transposed `simdgroup_load(..., 17u)` (`max_tg = 1024`, `0.000e0` across `nt=1..32` & `PAGED=false/true`):
    - Stage-1 16-pair AB/BA (`10L B=32`): M2 Max `p4K -0.038 ms (-10.82%, 16/16)`, `p32K -0.034 (-4.53%, 14/16)`, `p72K -0.066 (-5.21%, 15/16)`; M1 Pro `p4K -0.017 (-3.40%, 15/16)`, `p32K -0.084 (-5.01%, 16/16)`, `p72K -0.236 (-6.95%, 16/16)`.
- **Error-Priority Hygiene (`crates/evon-metal/src/engine.rs`, `AUD-029-B1` `FLAW-06`)**:
  - Drains `pending_rb` unconditionally on all exit paths before propagating `loop_res?; rb_res?;` so primary verify/MTP errors are never masked by rollback drain errors.
- **Regression Guards (`crates/evon-metal/src/batch.rs`)**:
  - Added `max_tg` occupancy floor assertions (`mm_q5_k_l1_nr2_b3 >= 576`, `mm_q4_k_nr2h_b6 >= 512`) and extended narrow-M `Q4_K` parity check to `nt=6`.

### Documented Falsifications (`OCC-030-01`)
- `LAW-040`: Multi-split `5Q` shared-`tg_q` (`Q1` `2sp K=64 t256` & `Q2` `4sp K=32 t512`) regressed `+10.2%..+22.1%` M2 Max (`0..1/16`) and `+10.2%..+18.1%` M1 Pro (`0/16`) due to cross-split `threadgroup_barrier` coupling and `max_tg 640->576`.
- `LAW-041`: Row-sequential `bl0`-then-`bl1` (`M2_row_seq`, `M3b_row_seq`) regressed `+18.8%..+54.7%` (`0/16`) on both chips despite higher `max_tg` due to 2× `y4` activation reload.
- `5R` `R2_32_pad36` (`tg_k[64][36]`, `9,216 B`) rejected for strict `diff_bits == 0` gate (`22,628` 1-ULP diffs, `max_abs=1.192e-7`) and `p4K` regression (`+0.035 ms` M2 Max, `0/16`).

### Verified (Dual-Host 4-Leg `v0.1.19` vs `v0.1.20` AB/BA & 6-Suite Acceptance, `v0.1.20` `swap_delta == 0.00 MB`)
*(Note: on M1 Pro, the initial `v0.1.19` `e2e_v19_a1` baseline leg saw `swap_delta_mb=+110.63 MB` (`2051.12 -> 2161.75 MB`); every `v0.1.20` leg stayed flat at `0.00 MB` delta.)*
- **Apple M2 Max (`38c`, `96 GB`, Metal 3.2)**:
  - `bench_stage2c3b`: `48/48` greedy parity (note: `B2` leg hit transient load/thermal drift visible on untouched `B=1` `k0` `-1.03%..-3.07%`).
  - `eval_pi_agent_native`: `12/12` (`733/852` MTP), mean `112.32 -> 113.73 tok/s (+1.25%; B-leg spread 115.91 vs 111.55)`.
  - `eval_longctx_64k`: `PASS **91847**`, `ttft = 196,094.0 ms (-174.7 ms vs v0.1.19)`, `decode = 93.22 tok/s (+3.87% vs 89.75)`, `mtp=5/5`.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `decode_agg = 118.31 tok/s`, `active_core = 11.719 GiB`.
  - `bench_ttft_harnesses`: `12/12 PASS`, `db=0`, `warm = 388.5..942.1 ms`.
- **Apple M1 Pro (`14c`, `16 GB` hard ceiling, Metal 4)**:
  - `bench_stage2c3b`: `48/48` greedy parity, **11/12 cells win (`+0.03%..+5.57%`)** (`coding_lru/k2 +1.52%`, `tool_call_read/adaptive +5.57%`; single `tool_call_read/k1` `B1` outlier `42.49` vs `51.51..52.02 tok/s`).
  - `eval_pi_agent_native`: `12/12` (`733/852` MTP), mean **`54.90 -> 57.26 tok/s (+4.29%; B-leg spread 55.53 vs 58.98)`**.
  - `eval_longctx_64k`: `PASS **91847**`, `ttft = 413,010.4 ms (-697.4 ms vs v0.1.19)`, `decode = 31.15 tok/s`, `mtp=5/5` *(note: `v0.1.19` emitted `"91847"` `5 tok`, `mtp=4/4`, `20.65 tok/s`; decode jump not credited to `v0.1.20` since kernels are `diff_bits == 0`)*.
  - `bench_stage2c4b_concurrent`: `4/4 + 3/3 + 4/4`, `0` starvation, `decode_agg = 67.48 tok/s`, `active_core = 10.480 GiB`.
  - `bench_ttft_harnesses`: `12/12 PASS`, `db=0`, `warm = 763.2..1,789.3 ms`.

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
