# EvonMaxInfer Performance & Qualification Report (`v0.1.26`, frozen LTS `v0.1.25-lts` / `lts/v0.1.25`)

- **Model**: `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`: Shard 1 `9.435 GiB` mmap + Shard 2 `10.73 GiB` disk-backed Engram/PLE via `64 MiB` bounded LRU `pread`; pinned manifest [`weights-manifest.json`](../weights-manifest.json))
- **Engine**: Pure Rust + bare-metal Apple Metal 3.2/4 (`8` embedded `.metal` shaders, `BatchPipelines: 76`, total PSOs `193`, `evonmaxinfer-server` `v0.1.26`; frozen LTS branch `lts/v0.1.25` / tag `v0.1.25-lts`, `evonwork-v1` contract)
- **Hard Gates (Both Hosts)**: `Active Core <= 12.0 GiB`, `Swap Delta = 0.00 MB`, `12/12` E2E greedy parity, `12/12` `pi-agent`, `64K` `PASS **91847**` (`mtp=5/5`), `4/4+3/3+4/4` concurrent (`starv=0`, CoW bit-exact), `12/12 < 2,000 ms` warm Turn-1 TTFT (`db=0`, tenant isolation `PASS`), `eval_evonwork_lts_issues` (`#30..#34`) `100% PASS`.

## 1. Current Dual-Host Certification (`v0.1.26`)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adap=124.49` · `tool_call_read adap=126.18` · `reasoning_low=87.20 tok/s` · `pre4k=401.7 tok/s` · `pos_64 mtp_b1=1.524 ms` · `core=10.529 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=56.85` · `tool_call_read adap=62.17` · `reasoning_low=45.93 tok/s` · `pre4k=184.7 tok/s` · `pos_64 mtp_b1=3.672 ms` · `core=10.522 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | `12/12 PASS` · avg **`110.60 tok/s`** (best `150.46`) · `mtp=733/852 (86.0%)` · `core=10.036 GiB` · `swap=0.00 MB` | `12/12 PASS` · avg **`56.65 tok/s`** (best `67.85`) · `mtp=733/852 (86.0%)` · `core=10.031 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b1=11.680` · `b2=14.532` · `b3=18.471` · `b8_64=29.985` · `b8_4k=31.394` · `b32_64=73.688` · `b32_4k=79.241 ms` | `b1=22.075` · `b2=31.501` · `b3=40.890` · `b8_64=63.656` · `b8_4k=66.611` · `b32_64=162.861` · `b32_4k=170.653 ms` |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS **91847**`** · `pre=370.06 tok/s` · **`ttft=196,966.0 ms` (`-4.68 s`)** · `dec=82.64 tok/s` · `mtp=5/5` · `core=10.536 GiB` · `swap=0.00 MB` | **`PASS **91847**`** · `pre=179.15 tok/s` · **`ttft=406,869.8 ms` (`-3.59 s`)** · **`dec=33.86 tok/s` (`+10.8%`)** · `mtp=5/5` · `core=10.531 GiB` · `swap=0.00 MB` |
| **`bench_stage2c4b_concurrent`** | `4/4+3/3+4/4` · `conc=79.07 tok/s (1.53x)` · `dec_agg=124.51 tok/s (1.78x)` · `starv=0` · `cow=true` · `core=11.719 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.41 tok/s (1.41x)` · `dec_agg=68.11 tok/s (1.70x)` · `starv=0` · `cow=true` · `core=10.480 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · `warm=371.6..875.7 ms` · `db=0` · `tenant_iso=PASS` · `core=10.551 GiB` · `swap=0.00 MB` | `12/12 PASS` · `warm=795.6..1,801.7 ms` (max `34.91x`) · `db=0` · `tenant_iso=PASS` · `core=10.541 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=143.0..302.8 ms` · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` (`38/40`, `102.51 tok/s`) · `core=10.527 GiB` | **`ALL PASS`** · `#30=281.7..589.4 ms` · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` (`38/40`, `53.68 tok/s`) · `core=10.519 GiB` |

### `v0.1.26` 4-Leg AB/BA Delta (`EXP-036-02` `5Q my_kv[8][35]` + `EXP-036-03` `sk4_8x8_pad9`, `-1` PSO, `diff_bits == 0`)

- **Apple M1 Pro (`14c`, `16 GiB`, `A=v0.1.25-lts`, `B=v0.1.26`)**: `b8_p64` **`63.790 -> 63.631 ms (-0.159 ms / -0.25%)`**, `b8_p4096` **`66.900 -> 66.595 ms (-0.305 ms / -0.46%)`** (`qsa_core 3.200 -> 2.997 ms / -6.37%`), `b32_p64` **`163.351 -> 162.904 ms (-0.447 ms / -0.27%)`**, `b32_p4096` **`172.107 -> 170.795 ms (-1.313 ms / -0.76%)`** (`qsa_core 10.115 -> 9.393 ms / -0.722 ms / -7.14%`).
- **Apple M2 Max (`38c`, `96 GiB`, `A=v0.1.25-lts`, `B=v0.1.26`)**: `b8_p4096` `full 34.908 -> 34.306 ms (-0.602 ms / -1.73%)` (`qsa_core -0.145 ms / -8.21%`), `b32_p64` `full 82.222 -> 78.664 ms (-3.559 ms / -4.33%)` (`qsa_core -0.069 ms / -6.61%`), `b32_p4096` `qsa_core -0.051 ms (-1.08%)`. *(Ambient contention caveat: `B2 b32_p4096` spiked `78.119 -> 94.540 ms` with `gap 8.972 -> 17.374 ms`, producing mean `b2_p64 +0.939 ms (+6.49%)`, `b3_p64 +1.213 ms (+6.71%)`, and `b32_p4096 full +0.881 ms (+1.03%)` despite `qsa_core -0.051 ms`; clean M1 Pro OptA AB/BA was stable to `~0.1%`.)*
- *Why standalone `hc_down` rose in `profile_stage2c3e`*: `v0.1.25` profiled `sg2x2_sk8_b32` (`N_SG=8` strided) while the 4 real trunk callers ran `sk4_s12` (`10.19 ms` M1 Pro / `3.42 ms` M2 Max). Swapping `sg2x2_sk8_b32` into trunk broke M1 Pro concurrent Test 2 (`3/3 -> 2/3`, `EXP-036-04`), so `v0.1.26` unified trunk & profiler onto `N_SG=4` contiguous `sk4_8x8_pad9` (`-10.46%` M1 Pro / `-12.24%` M2 Max vs `sk4_s12`, `3/3` restored) and deleted `sg2x2_sk8_b32` (`BatchPipelines: 77 -> 76`, total `194 -> 193`).
- **Stage-1 Falsification (`EXP-036-01` / `FRN-027`)**: MoE `5N/5O/5P` prefetch trim lost `0/16` across all variants/dtypes/distributions on both M2 Max (`+5.60%..+15.79%`) and M1 Pro (`+4.33%..+11.93%`), extending `LAW-022` to Apple7 M1 Pro and `5N IQ2_XXS`.

## 2. Pure-Rust Evolution Milestones (`v0.1.17` – `v0.1.26`)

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
| **`v0.1.26`** | `5Q` Phase-3 `my_kv[8][35]` (`-128 B` SRAM) + unified `hc_down` `sk4_8x8_pad9` (`-1` PSO, deleted `sg2x2_sk8_b32`) | **`-4.68 s` / `-3.59 s` 64K TTFT**, **`+10.8%` M1 Pro 64K decode**, `b32_p4096 -1.313 ms` M1 Pro AB/BA, `BatchPipelines: 76` (`193` PSOs) |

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
