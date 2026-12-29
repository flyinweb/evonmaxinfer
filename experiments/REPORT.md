# EvonMaxInfer Performance & Qualification Report (`v0.1.25-lts` / `lts/v0.1.25`)

- **Model**: `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`: Shard 1 `9.435 GiB` mmap + Shard 2 `10.73 GiB` disk-backed Engram/PLE via `64 MiB` bounded LRU `pread`; pinned manifest [`weights-manifest.json`](../weights-manifest.json))
- **Engine**: Pure Rust + bare-metal Apple Metal 3.2/4 (`8` embedded `.metal` shaders, `BatchPipelines: 77`, total PSOs `194`, `evonmaxinfer-server` `v0.1.25-lts` / branch `lts/v0.1.25`, frozen `evonwork-v1` LTS contract)
- **Hard Gates (Both Hosts)**: `Active Core <= 12.0 GiB`, `Swap Delta = 0.00 MB`, `12/12` E2E greedy parity, `12/12` `pi-agent`, `64K` `PASS **91847**` (`mtp=5/5`), `4/4+3/3+4/4` concurrent (`starv=0`, CoW bit-exact), `12/12 < 2,000 ms` warm Turn-1 TTFT (`db=0`, tenant isolation `PASS`), `eval_evonwork_lts_issues` (`#30..#34`) `100% PASS`.

## 1. Current Dual-Host Certification (`v0.1.25-lts`)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adap=119.34` · `tool_call_read adap=126.63` · `reasoning_low=81.57 tok/s` · `pre4k=381.9 tok/s` · `mtp_b1=1.995 ms` · `core=10.528 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=56.91` · `tool_call_read adap=61.95` · `reasoning_low=45.81 tok/s` · `pre4k=183.5 tok/s` · `mtp_b1=3.677 ms` · `core=10.523 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | `12/12 PASS` · avg `105.20 tok/s` (best `139.74`) · `mtp=733/852 (86.0%)` · `core=10.037 GiB` · `swap=0.00 MB` | `12/12 PASS` · avg **`56.24 tok/s`** (best `67.83`) · `mtp=733/852 (86.0%)` · `core=10.032 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b1=10.974` · `b2=15.880` · `b3=30.065` · `b8_64=38.806` · `b8_4k=34.821` · `b32_64=86.000` · `b32_4k=78.129 ms` | `b1=22.142` · `b2=31.596` · **`b3=40.960`** · `b8_64=63.821` · `b8_4k=66.880` · `b32_64=163.456` · `b32_4k=172.247 ms` |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS **91847**`** · `pre=361.48 tok/s` · `ttft=201,644.6 ms` · `dec=79.64 tok/s` · `mtp=5/5` · `core=10.534 GiB` · `swap=0.00 MB` | **`PASS **91847**`** · `pre=177.58 tok/s` · `ttft=410,463.7 ms` · `dec=30.55 tok/s` · `mtp=5/5` · `core=10.531 GiB` · `swap=0.00 MB` |
| **`bench_stage2c4b_concurrent`** | `4/4+3/3+4/4` · `conc=80.95 tok/s (1.41x)` · `dec_agg=132.77 tok/s (1.71x)` · `starv=0` · `cow=true` · `core=11.716 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.29 tok/s (1.42x)` · `dec_agg=67.86 tok/s (1.70x)` · `starv=0` · `cow=true` · `core=10.480 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · `warm=381.7..895.1 ms` (max `35.54x`) · `db=0` · `tenant_iso=PASS` · `core=10.549 GiB` · `swap=0.00 MB` | `12/12 PASS` · `warm=771.9..1,786.4 ms` (max `37.58x`) · `db=0` · `tenant_iso=PASS` · `core=10.541 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=147.7..326.5 ms` · `#31=OK` · `#32=28/28` · `#33=OK` · `#34=OK` (`38/40`, `106.86 tok/s`) · `core=10.519 GiB` | **`ALL PASS`** · `#30=284.7..571.8 ms` · `#31=OK` · `#32=28/28` · `#33=OK` · `#34=OK` (`38/40`, `53.62 tok/s`) · `core=10.525 GiB` |

### `v0.1.25` 4-Leg AB/BA Delta (`EXP-035-02`: Delete `v4b_t512` PSO, `diff_bits == 0`)

- **Apple M1 Pro (`14c`, `16 GiB`, `A=v0.1.24-lts`, `B=v0.1.25`)**: `b3_p64` **`41.059 -> 40.936 ms (-0.124 ms / -0.30%)`** (`A=(41.088, 41.030)`, `B=(40.922, 40.949)`), `b8_p64` `-0.004 ms (-0.01%)`, `b32_p64` `-0.127 ms (-0.08%)`, `b32_p4096` `-0.072 ms (-0.04%)`, while deleting `v4b_t512` (`BatchPipelines: 78 -> 77`) + 8 dead Metal definitions (`-448` lines).
- *Note on single-shot M2 Max variance*: `v0_1_25_m2max_profile.json` and `v0_1_25_m2max_pi_agent_native.json` were measured under concurrent host load/clock contention (untouched ops shifted `1.1–1.98x` uniformly at identical `86.0%` MTP); clean M1 Pro 4-leg AB/BA confirms zero kernel regression (`b1_p64 +0.101 ms`, `b2_p64 +0.152 ms` gap-dominated).
- **Stage-1 Falsification (`EXP-035-01` / `OCC-035-01`)**: Planar `tg_x` BF16 PLE GEMM lost `0/16` across `B=1..32` on both M2 Max (`+20%..+237%`) and M1 Pro (`+2.4%..+327%`, `diff_bits == 0`) due to threadgroup staging/barrier/register overhead beating Apple Silicon SLC `float4` broadcast; rejected cleanly without adding any PSO.

## 2. Pure-Rust Evolution Milestones (`v0.1.17` – `v0.1.25-lts`)

| Version | Key Technical Change | Verified Impact |
| :--- | :--- | :--- |
| **`v0.1.17`** | `EvonTtftFramework`, `EVONSNAP` v2 `F_NOCACHE`, `ChipProfile::{M2Max38c, M1Pro14c}`, multi-view `ShardWeights` | Eliminated `329.81 MB` swap spike on `16 GiB` M1 Pro; `12/12 < 2.0 s` warm TTFT on both hosts |
| **`v0.1.18`** | Native 16-bit `ushort4` `Q5_K` `u16m` + zero-SRAM `blk.40` `Q4_K` MTP MoE (`-346` net LOC) | `blk.40` `down_merge` `3.00x` M2 Max / `4.24x` M1 Pro; `mtp_b1` `-8.1%` M1 Pro |
| **`v0.1.19`** | Async FIFO mid-loop rollback & zero-alloc host buffers | `-0.327 ms (-13.95%)` M2 Max / `-0.372 ms (-7.39%)` M1 Pro per rejected step |
| **`v0.1.20`** | Narrow-M `Q5_K`/`Q4_K` live-range decompression + `5R` `tg_k[128][17]` bank-conflict-free MMA | `Q5_K B=3` `-14.02%` M2 Max / `-4.72%` M1 Pro; `5R` `-3.4%..-10.8%` |
| **`v0.1.21`** | `blk.40` MTP & 40L `shexp` single-pass `sg=768` + BF16 `qsa_idx nr4_bt4` + M2 Max `5NP>=10` | `pi-agent`: M2 Max `+3.58%` (`116.87 tok/s`), M1 Pro `+9.11%` (`60.17 tok/s`) |
| **`v0.1.22`** | M1 Pro `5NP>=4` + MoE dispatch fixes + `qsa_gqa_reduce_batch` `tpg=64` | M1 Pro `b8_p64` `-3.51%` (`moe_gu -12.3%`); QSA reduce `-40.0%..-52.9%` at `B=32` |
| **`v0.1.23-lts`** | Immutable first LTS release freezing `evonwork-v1` contract + `lts_evonwork_contract` (`4/4`) | Live `evonmaxinfer-server` SSE smoke & `12/12` dual-host certification |
| **`v0.1.24`** | `5Q` Phase-1 col-major `my_kv[32][9]` (`diff_bits == 0`) + full doc overhaul & `PRIN-DOC-SYNC` | `42/42 (16/16)` Stage-1 wins; `b32_p4096 qsa_core` `-10.08%` M1 Pro; `-1.31 s`/`-2.71 s` 64K TTFT |
| **`v0.1.24-lts`** | Dedicated LTS branch `lts/v0.1.24` (`v0.1.24-lts`) cut from `v0.1.24` (`0` kernel/PSO changes) | Synchronized docs (`PRIN-DOC-SYNC`), `evonwork-v1` (`4/4`), dual-host `12/12` `swap_delta=0.00 MB` |
| **`v0.1.25-lts`** | Issues `#30..#34` (`evonwork` 9 cartridges, strict JSON Schema automaton, `28/28` unfenced receipts, `weights-manifest.json`, decode provenance) + Occam `-1` PSO (`v4b_t512`) & 8 dead Metal defs | Dual-host `100% PASS`, `b3_p64 -0.124 ms` M1 Pro AB/BA, `147.7–571.8 ms` `#30` TTFT, `BatchPipelines: 77` |

## 3. Reproduction Commands

```sh
# Contract & unit tests (no model required for lts_evonwork_contract)
make ci
cargo test -p evon-server --test lts_evonwork_contract --locked

# Dual-host acceptance suites (set EVON_MODEL_DIR=/path/to/iq1-research-v1)
cargo run --release -p evon-metal --example bench_stage2c3b
cargo run --release -p evon-metal --example eval_pi_agent_native
cargo run --release -p evon-metal --example profile_stage2c3e
cargo run --release -p evon-metal --example eval_longctx_64k
cargo run --release -p evon-metal --example bench_stage2c4b_concurrent
cargo run --release -p evon-metal --example bench_ttft_harnesses
```

All sanitized raw datasets live under [`experiments/data/`](data/) and are indexed in [`experiments/manifest.json`](manifest.json).

## Appendix A. Historical Pre-Stage-2 Reference Archive (Apple M1 Max, 64 GiB)

*The following results were collected during the original C++/Metal Waves 0–9 feasibility study on Apple M1 Max (`64 GiB`, `400 GB/s` nominal / `321.3 GB/s` measured ceiling, macOS 27.2.1) prior to the pure-Rust engine rewrite (`v0.1.0+`). They are preserved solely as historical baselines for `HyperHadamard-256` KLD fidelity and the 16-case `pi-agent` accuracy benchmark.*

- **64K KV Fidelity vs `f16` (`experiments/data/fid64k_evolved_summary.json`)**: Unrotated `Q4_0` (`top1=0.9500`, `KLD=0.10113`, `saturating_sub=False`) -> `HyperHadamard-256` + `SelectionVector` (**`top1=1.0000`, `KLD=0.02377` tgt / `0.02562` MTP, `saturating_sub=True`**).
- **16-Case Complex `pi-agent` Suite (`experiments/data/pi_complex_eval.json`)**: `no_think` `13/16` (`81.2%`), `bounded_think` `14/16` (`87.5%`, `0` truncations, 8-gram loop-stop verified live), `unbounded_traps` `3/3` (`100.0%`).
- **Pre-Stage-2 Decode Ceiling Analysis (`experiments/data/evolution_log.jsonl`)**: Waves 0–10 Stage 1 peaked at `43.18 tok/s` target-only (`1,769` dispatches / `1,328` barriers per token, `~26.9%` of `321.3 GB/s`), motivating the pure-Rust + bare-metal Metal engine in `v0.1.0+` (which now achieves **`78.91 tok/s` `k0` / `127.31 tok/s` adaptive** on M2 Max and **`39.08 tok/s` `k0` / `56.76 tok/s` adaptive** on `16 GiB` M1 Pro).
