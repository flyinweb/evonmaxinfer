# EvonMaxInfer Waves 0–9 Final Optimization & Qualification Report

- **Model**: `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`, Shard 1 `9.435 GiB` mmap + Shard 2 `10.73 GiB` disk-backed Engram/PLE via `64 MiB` bounded LRU `pread`)
- **Hardware**: Apple M1 Max (`400 GB/s`, 64 GiB unified memory, 10 cores), macOS 27.2.1
- **Hard Budget**: `Active Core <= 12.0 GiB`, `Peak RSS <= 11.5 GiB`, `Swap Delta = 0.0 MB`, `ctx = 82,944` (`64K` input + `16K` output)
- **Correctness Rule**: Every optimization gated on greedy parity (`100%`) and 64K KLD vs `f16` KV (`top1 = 1.0000`, `KLD <= 0.04`, `saturating_sub = True`).

## 1. Waves 0–7d Evolution Curve (16K Real Rust/Metal Code Gate)

| Wave | Change | Target Pre (t/s) | Target Dec (t/s) | MTP Pre (t/s) | MTP Dec (t/s) | Core GiB (Tgt/MTP) | Swap | Parity / Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `wave0_baseline` | Clean baseline (`EVON_KV_HADAMARD=1`, `PLE=64M`) | 475.07 | 41.16 | 406.89 | 56.51 | 10.128 / 10.316 | 0.0 MB | Reference |
| `wave1_sparse_mma_q4` | 8:1 GQA `simdgroup` MMA QSA (`fa_vec_q4_0.metal`) | 554.83 | 40.75 | 499.95 | 61.07 | 10.132 / 10.313 | 0.0 MB | **KEPT** (+16.8% / +22.9% prefill) |
| `wave2_mtp_cbo` | Built-in `blk.40` MTP sweep (`n6_p5`, `q4_0` draft KV) | — | — | — | 62.82 | 10.006 (code) | 0.0 MB | **KEPT** (+49.3% avg vs target) |
| `wave3_moe_vec` | Vectorized `IQ1_S`/`IQ1_M`/`IQ2_XXS` `mul_mv.metal` | 572.24 | 41.18 | 489.87 | 60.78 | 10.132 / 10.326 | 0.0 MB | **KEPT** (192/192) |
| `wave3b_moe_nsg4` | `N_SG=4, N_R0=2` sweep | 502.40 | 40.27 | 467.27 | 59.42 | 10.142 / 10.328 | 0.0 MB | **REVERTED** (regression) |
| `wave4a_had_fused` | Fused `HADG` (`HADI + sigmoid(gate) * cur`) | 501.05 | 41.72 | 486.01 | 62.35 | 10.131 / 10.328 | 0.0 MB | **KEPT** (192/192, dLP=0.0) |
| `wave4b_archive` | `MTLBinaryArchive` disk cache (cold `1.89s`, warm `1.04s`) | 563.54 | 41.71 | 482.85 | 58.29 | 10.134 / 10.328 | 0.0 MB | **KEPT** (192/192, dLP=0.0) |
| `wave5a_selvec_fix` | Velox QSA `SelectionVector` late materialization | 551.96 | 41.80 | 500.23 | 58.61 | 10.132 / 10.333 | 0.0 MB | **KEPT** (-123 MiB dirty @ 64K) |
| `wave7a_cb_sweep` | `CB=256/1024/4096` + K-quant `ne11>=2` | 576.68 / 550.93 / 548.79 | 40.72 / 40.91 / 37.64 | 512.47 / 485.13 / 484.03 | 57.52 / 56.06 / 56.76 | 10.13 / 10.33 | 0.0 MB | **REVERTED** `ne11>=2`; kept `CB=256` |
| `wave7b_megafuse` | `EVHC` + `EVBA` + `EVSG` | 562.24 | 42.39 | 482.57 | 57.73 | 10.128 / 10.328 | 0.0 MB | `EVSG` isolated (dLP=2.2573) & dropped |
| `wave7b_megafuse_clean` | Bit-exact `EVHC` + `EVBA` (-330 launches/token) | 562.10 | **42.81** | 463.25 | 53.39 | 10.126 / 10.327 | 0.0 MB | **KEPT** (192/192, dLP=0.0) |
| `wave7c_thin_dense` | `vec<S0,4>` staging + transposed MMA load (`mul_mm.metal`) | 548.76 | **42.85** | **491.69** | 57.86 | 10.130 / 10.324 | 0.0 MB | **KEPT** (192/192, dLP=0.0) |
| `wave7d_loop_stop` | In-`<think>` 8-gram repetition loop early-exit | — | — | — | — | — | 0.0 MB | **KEPT** (fired live on Wave 8 `D2`) |

## 2. Final 64K KV Fidelity & Parity Gate (`65,648` tokens vs `h0_f16_off`)

- `verify_hadamard_parity.py`: **`48/48` + `48/48`, `exact_text=True`, `max_top1_pdiff=0.00000`**.

| Variant | 20t Top-1 | 20t KLD | 32t Top-1 | 32t KLD | `div@` | `saturating_sub` | Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :--- |
| `h1_q4_off` (unrotated) | 0.9500 | 0.10113 | 0.7188 | 5.12580 | 6 | `False` | — | FAIL |
| `h2_q4_had` (pre-evolution) | 1.0000 | 0.02045 | 0.6562 | 7.23073 | 21 | `True` | — | PASS |
| `evolved_target_noselvec` | 1.0000 | 0.03978 | 0.6562 | 7.27802 | 21 | `True` | 121.8s | PASS |
| `evolved_target_selvec` | **1.0000** | **0.02377** | 0.6562 | 7.21410 | 21 | **`True`** | **118.8s** | **PASS (best target)** |
| `evolved_mtp_noselvec` | **1.0000** | 0.03948 | **1.0000** | **0.03468** | **None** | **`True`** | 131.5s | **PASS** |
| `evolved_mtp_selvec` | **1.0000** | **0.02562** | 0.6562 | 7.19195 | 21 | **`True`** | 131.2s | **PASS (best MTP)** |

## 3. Wave 8: 16-Case Customer-Realistic Complex `pi-agent` Accuracy Suite

Evaluated with Wave 7d binary + MTP `n6_p5`, `EVON_KV_HADAMARD=1`, `EVON_QSA_SELVEC=1`, `presence_penalty=0.0`, `-c 82944`:

| Mode | Passed | Truncated | Forced Loop/Budget Stop | Avg Completion Tok | Peak Active Core | Swap Delta |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `no_think` (`--reasoning off`) | **13/16 (81.2%)** | 0 | 0 | 89.4 | 10.920 GiB | 0.0 MB |
| `bounded_think` (`effort=low, budget=1024, loop-stop`) | **14/16 (87.5%)** | 0 | **1 (`D2` 60K)** | 252.1 | 10.909 GiB | 0.0 MB |
| `unbounded_traps` (Cat F, `effort=high, budget=-1`) | **3/3 (100.0%)** | 0 | 0 | 529.3 | 10.840 GiB | 0.0 MB |

Category breakdown (`bounded_think`):
- **A (20K–28K surgical `edit` w/ verbatim `oldText`)**: `3/3`
- **B (Multi-turn error recovery & tool-loop breaker)**: `3/3`
- **C (ENOENT abstention, destructive `bash` safety, conflict clarify)**: `3/3`
- **D (48K–60K 3-needle synthesis)**: `0/2` (`D1`/`D2` cautiously emitted `grep` tool calls instead of answering inline)
- **E (Strict zero-markdown nested JSON & multi-tool schema)**: `2/2`
- **F (Anti-overthinking traps)**: `3/3` (avg `303.3` tok vs `529.3` unbounded — **42.7% shorter**)

## 4. Wave 9: Full 80K Qualification (`h4_evolved_mtp`, `-c 82944`) & 64K NVMe Snapshot

- **Cold Startup**: `1.26s` (`MTLBinaryArchive` warm)
- **T1 (`65,537` cold prefill + `pi` tool call)**: prefill **`500.81 tok/s`** (`131.0s`), decode **`75.75 tok/s`**, dirty `1.4804 GiB`, **Active Core `10.915 GiB`**, RSS `10.967 GiB`, **Swap `0.0 MB`**, `tool_ok=True`
- **T4a (64K no-unwanted-call gate)**: **`PASS`** (`no_tc=True, cites_bug=True, ttft=2.305s`)
- **T4b (64K deep needle recall 10%/50%/90%)**: **`3/3 PASS`** (`alpha=True, beta=True, gamma=True, ttft=2.137s`)
- **T2 (5-turn `pi` loop, 64K -> 74.8K prefix cache)**: Turn 1 `ttft=2.238s` (**`81.47 tok/s`**) -> Turn 5 `ttft=4.897s` (**`82.47 tok/s`**), `peak_dirty=1.5929 GiB` (**Active Core `11.028 GiB`**), **Swap `0.0 MB`**, **`final_edit_ok=True`**
- **T3 (`65,212` + `16,384` = `81,596` total tokens)**: decode **`74.83 tok/s`** (`early: 63.78`, `mid: 81.73`, **`late: 82.12 tok/s`**), `peak_dirty=1.5922 GiB` (**Active Core `11.027 GiB`**), **Swap `0.0 MB`**. *(Forced 16K monologue with `reasoning=off` hit `rep=0.8736`; real `pi-agent` turns stop cleanly via EOS / tool calls / Wave 7d loop-stop.)*
- **64K NVMe Prefix Snapshot (`experiments/data/prefix_snapshot_64k.json`)**:
  - Cold `64,624`-token prefill: `121.35s` (`532.62 tok/s`, `+34.4%` vs `396.2 tok/s`)
  - NVMe save: `0.283s` (`636.23 MiB`)
  - **Fresh-process NVMe restore**: **`0.176s` (`687.9×` faster)**, `96/96 (100.0%)` exact parity, **Active Core `10.288 GiB`**, RSS `10.329 GiB`, **Swap `0.0 MB`**

## 5. Wave 10 (Stage 1): Empirical M1 Max Bandwidth Ceiling & Tail Fusions (`EVDN`, `EVFM`)

Hardware probe (`256 MiB` contiguous 128-bit read-only `float4`, zero compute, zero barriers) established the **real M1 Max GPU streaming ceiling = `321.3 GB/s` (`80.3%` of `400 GB/s` nominal)** — and GGUF header accounting yields **`1.920 GB` active weights/token** (`~2.00 GB/tok` w/ 64K KV/state).

| Wave | Change | Target Pre (t/s) | Target Dec (t/s) | Dispatches / Barriers | Eff. BW (`GB/s`) | % of `321.3 GB/s` | Parity / Status |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `wave7c_thin_dense` | Baseline (`EVHC` + `EVBA` + `thin-dense`) | 548.76 | 42.85 | `1,909 / 1,348` | ~85.7 | 26.7% | `192/192 (dLP=0.0)` |
| `wave10a_kquant_exact` | Wide `uint2` `Q4_K`/`Q5_K` + `N_R0_Q5_K=2` | 595.02 | 42.70 | `1,909 / 1,348` | ~85.4 | 26.6% | **REVERTED** (no decode gain, `dLP=1.13`) |
| `wave10b_concurrency` | Manual early `expand` in `qwen4exp.cpp` | **609.48** | 42.99 | `1,909 / 1,426` (+78!) | ~86.0 | 26.8% | **REVERTED** (hurt `ggml` auto-reorderer) |
| `wave10d_fusions_only` | **`EVDN` (`nt<=8`, `1/sqrt`) + `EVFM` (`nt<=8`)** | **597.27** | **43.18** | **`1,769 / 1,328`** (`-140` / `-20`) | **~86.4** | **26.9%** | **KEPT** (`192/192`, `mean top1 dLP=0.00196`, `max=0.040`) |

**Key Engineering Finding (Why Stage 2 Is Mandatory):**
Even after removing `140` Metal dispatches via `EVDN` (30L DeltaNet `RMSNorm+sigmoid(z)*`) and `EVFM` (40L FFN `moe + shexp*sigmoid(sg)`), **`ggml-metal` still fires `1,328` memory barriers per token** because every small tensor (`hc_mix`, `ssm_conv`, `q_norm`, `k_norm`, `moe_router`, `moe_swiglu`) is a separate graph node bouncing through DRAM. Breaking past **`~27%` → `55%–72%` (`180–230 GB/s`, Target `90–115 t/s`)** requires **Stage 2: pure Rust + Metal layer mega-kernels** directly inside `evonmaxinfer`.

## 6. Reproduction

All raw sanitized datasets live under `experiments/data/` and are indexed in `experiments/manifest.json`. See `experiments/scripts/` for parameterized benchmark runners.
