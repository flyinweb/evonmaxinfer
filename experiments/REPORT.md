# EvonMaxInfer Performance & Qualification Report (`v0.1.24-lts` / `lts/v0.1.24`)

- **Model**: `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`: Shard 1 `9.435 GiB` mmap + Shard 2 `10.73 GiB` disk-backed Engram/PLE via `64 MiB` bounded LRU `pread`)
- **Engine**: Pure Rust + bare-metal Apple Metal 3.2/4 (`8` embedded `.metal` shaders, `evonmaxinfer-server` `v0.1.24-lts` / branch `lts/v0.1.24`, frozen `evonwork-v1` LTS contract)
- **Hard Gates (Both Hosts)**: `Active Core <= 12.0 GiB`, `Swap Delta = 0.00 MB`, `12/12` E2E greedy parity, `12/12` `pi-agent`, `64K` `PASS **91847**` (`mtp=5/5`), `4/4+3/3+4/4` concurrent (`starv=0`, CoW bit-exact), `12/12 < 2,000 ms` warm Turn-1 TTFT (`db=0`, tenant isolation `PASS`).

## 1. Current Dual-Host Certification (`v0.1.24`)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adaptive=127.31` · `tool_call_read adaptive=121.61` · `reasoning_low=85.99 tok/s` · `pre4k=383.5 tok/s` · `mtp_b1=1.886 ms` · `core=10.528 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adaptive=56.76` · `tool_call_read adaptive=61.88` · `reasoning_low=45.39 tok/s` · `pre4k=183.4 tok/s` · `mtp_b1=3.676 ms` · `core=10.523 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | `12/12 PASS` · avg `117.73 tok/s` (best `162.31`) · `mtp=733/852 (86.0%)` · `core=10.035 GiB` · `swap=0.00 MB` | `12/12 PASS` · avg `55.17 tok/s` (best `67.81`) · `mtp=733/852 (86.0%)` · `core=10.031 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b1=13.829` · `b2=14.459` · `b3=18.514` · `b8_64=29.311` · `b8_4k=30.541` · `b32_64=65.855` · `b32_4k=75.933 ms` (`qsa_core=4.280 ms`) | `b1=21.776` · `b2=31.523` · `b3=41.139` · `b8_64=63.809` · `b8_4k=66.971` · `b32_64=163.418` · `b32_4k=172.043 ms` (`qsa_core=10.128 ms`) |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS **91847**`** · `pre=363.12 tok/s` · `ttft=200,733.4 ms` · `dec=100.73 tok/s` · `mtp=5/5` · `core=10.536 GiB` · `swap=0.00 MB` | **`PASS **91847**`** · `pre=177.58 tok/s` · `ttft=410,468.8 ms` · `dec=30.25 tok/s` · `mtp=5/5` · `core=10.530 GiB` · `swap=0.00 MB` |
| **`bench_stage2c4b_concurrent`** | `4/4+3/3+4/4` · `conc=79.44 tok/s (1.40x)` · `dec_agg=132.00 tok/s (1.69x)` · `starv=0` · `cow=true` · `slot_ctx=82944` · `core=11.719 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.33 tok/s (1.42x)` · `dec_agg=67.90 tok/s (1.70x)` · `starv=0` · `cow=true` · `slot_ctx=41600` · `core=10.480 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · `warm=378.5..927.6 ms` (max `36.88x`) · `db=0` · `tenant_iso=PASS` · `nvme=1,823.0 MB` · `reopen=2.65 ms` · `core=10.548 GiB` · `swap=0.00 MB` | `12/12 PASS` · `warm=763.1..1,796.2 ms` (max `38.00x`) · `db=0` · `tenant_iso=PASS` · `nvme=1,823.0 MB` · `reopen=2.89 ms` · `core=10.540 GiB` · `swap=0.00 MB` |

### `v0.1.24` 4-Leg AB/BA Delta (`EXP-034-02`: `5Q` `my_kv[32][9]`, `diff_bits == 0`)

- **Apple M2 Max (`38c`, idle 4-leg AB/BA)**: `b32_p4096` `qsa_core` 4-leg mean `4.564 -> 4.486 ms (-0.078 ms / -1.71%)` (steady-state `B2` vs `A2`: `4.871 -> 4.624 ms`, `-0.247 ms / -5.07%`; `full 77.797 -> 75.418 ms` — `A1 -> A2` drifted `69.505 -> 77.797 ms`). `eval_longctx_64k` TTFT `202,044.4 -> 200,733.4 ms (-1.31 s)`.
- **Apple M1 Pro (`14c`, `A1/A2` vs `B1/B2`)**: `b32_p4096` `full 173.313 -> 172.131 ms (-1.183 ms / -0.68%)`, **`qsa_core 11.252 -> 10.118 ms (-1.134 ms / -10.08%)`**; `eval_longctx_64k` TTFT `413,180.9 -> 410,468.8 ms (-2.71 s)`.
- *Note on single-run `profile_stage2c3e`*: M2 Max `b1_p64` reported `full=13.829 ms` (vs `11.624 ms` idle AB/BA) solely due to host `gap_ms=7.049 ms`; every individual kernel op stayed within `±0.018 ms` of `v0.1.23-lts`.

## 2. Pure-Rust Evolution Milestones (`v0.1.17` – `v0.1.24`)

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
