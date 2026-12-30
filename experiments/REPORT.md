# EvonMaxInfer Performance & Qualification Report (`v0.1.33`, frozen LTS `v0.1.25-lts` / `lts/v0.1.25`)

- **Model**: `Qwen4-35B-A3B` (`MemoryLake-Agent-IQ1`: Shard 1 `9.435 GiB` mmap + Shard 2 `10.73 GiB` disk-backed Engram/PLE via `64 MiB` bounded LRU `pread`; pinned manifest [`weights-manifest.json`](../weights-manifest.json))
- **Engine**: Pure Rust + bare-metal Apple Metal 3.2/4 (`8` embedded `.metal` shaders, **`BATCH_MAX = 128`**, `QSA_CHUNK_MAX = 64`, `MoePipelines: 45`, `BatchPipelines: 81`, total PSOs **`200`** [`0` new PSOs, `0 B` extra GPU VRAM], `FRN-046` greedy constrained `blk.40` MTP + adaptive FSM syntax drafting + `O(1)` GPU-argmax fast path, `evonmaxinfer-server` `v0.1.33`; frozen LTS branch `lts/v0.1.25` / tag `v0.1.25-lts`, `evonwork-v1` contract)
- **Hard Gates (Both Hosts)**: `Active Core <= 12.0 GiB`, `Swap Delta = 0.00 MB`, `12/12` E2E greedy parity, `12/12` `pi-agent` (`prefix_cache_multiturn parity=true`), `64K` `PASS 91847` (`mtp=4/4`), `4/4+3/3+4/4` concurrent (`starv=0`, CoW bit-exact), `12/12 < 2,000 ms` warm Turn-1 TTFT (`db=0`, tenant isolation `PASS`), `eval_evonwork_lts_issues` (`#30..#34`) `100% PASS`.

## 1. Current Dual-Host Certification (`v0.1.33`)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **HTTP `FRN-046` vs `v0.1.31` (`8/8` parity)** | `strict_receipt 135.1 tok/s (1.97x, mtp=24/28)` · **`strict_nested 148.3 tok/s (2.02x, mtp=35/35)`** · `json_obj 100.9 (1.25x)` · `tc_none 103.8 (1.47x)` | `strict_receipt 57.4 tok/s (1.45x, mtp=24/28)` · **`strict_nested 66.9 tok/s (1.67x, mtp=35/35)`** · `json_obj 46.7 (1.21x)` · `tc_none 49.7 (1.23x)` |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · **`coding_lru adap=133.54` · `tool_call_read adap=137.24`** · `reasoning_low=83.53 tok/s` · **`pre64=426.3 tok/s (150.1 ms)` · `pre2k=509.3 tok/s (4,021.5 ms)` · `pre4k=495.4 tok/s (8,267.4 ms)`** · `pos_64 mtp_b1=1.557 ms` · `core=10.612 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=56.08` · `tool_call_read adap=61.74` · `reasoning_low=45.43 tok/s` · `pre64=176.0 tok/s (363.7 ms)` · `pre2k=219.7 tok/s (9,323.6 ms)` · `pre4k=217.1 tok/s (18,870.7 ms)` · `pos_64 mtp_b1=3.682 ms` · `core=10.606 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | `12/12 PASS` · `avg=124.27 tok/s` (best `161.80`) · `mtp=730/851 (85.8%)` · `prefix_cache 77.2 ms (7.26x, parity=true)` · `core=10.117 GiB` · `swap=0.00 MB` | **`12/12 PASS`** · **`avg=56.34 tok/s` (best `68.43`)** · `mtp=730/851 (85.8%)` · `prefix_cache 176.7 ms (6.49x, parity=true)` · `core=10.113 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b32_64=67.027` · `b32_4k=69.080` · `b64_64=113.844` · `b64_4k=135.751` · **`b128_64=232.229 (551.2 tok/s)` · `b128_4k=242.592 ms (527.6 tok/s)`** | `b32_64=162.153` · `b32_4k=169.866` · `b64_64=301.770` · `b64_4k=316.056` · **`b128_64=557.084 (229.8 tok/s)` · `b128_4k=583.213 ms (219.5 tok/s)`** |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS 91847`** · `pre=463.34 tok/s` · `ttft=157.31 s` · `dec=61.18 tok/s` · `mtp=4/4` · `core=10.616 GiB` · `swap=0.00 MB` | **`PASS 91847`** · **`pre=209.68 tok/s`** · **`ttft=347.62 s`** · `dec=19.71 tok/s` · `mtp=4/4` · `core=10.612 GiB` · `swap=0.00 MB` |
| **4-Way Concurrent (`bench_stage2c4b_concurrent`)** | `4/4+3/3+4/4` · **`conc=85.17 tok/s (1.38x)` · `dec_agg=146.58 tok/s (1.81x)`** · `starv=0` · `cow=true` · `core=11.804 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.50 tok/s (1.46x)` · `dec_agg=68.00 tok/s (1.70x)` · `starv=0` · `cow=true` · `core=10.561 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · `warm=181.2..723.3 ms` (max **`35.21x`**) · `db=0` · `core=10.631 GiB` · `swap=0.00 MB` | `12/12 PASS` · `warm=338.1..1,488.5 ms` (max **`37.59x`**) · `db=0` · `core=10.619 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=178.4..408.8 ms` (`pinned=8`) · `#31=OK` (`work_after=150.5 ms`, exact parity) · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=123.53 tok/s OK` · `core=10.601 GiB` | **`ALL PASS`** · `#30=373.1..852.9 ms` (`pinned=8`) · `#31=OK` (`work_after=330.6 ms`, exact parity) · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=58.59 tok/s OK` · `core=10.600 GiB` |

### `v0.1.33` Falsification & Self-Veto Notes (`FRN-045` / `LAW-060`, `v0.1.32` `LAW-059`)

- **Dual SAM Prompt-Lookup (`FRN-045`, `LAW-060`, pruned under `PRIN-OCCAM`)**: Evaluated `min_match ∈ {2, 3, 6, 8}` on both hosts (`100% LAW-010` parity, `0.00 MB` swap). Acceptance regressed sharply vs native `blk.40` MTP (`730/851 = 85.8%`): `mm=2 693/1061 (65.3%, M2 -20.0% / M1 -10.4%)`, `mm=3 700/979 (71.5%, M2 -14.4% / M1 -11.3%)`, `mm=6 722/892 (80.9%, M2 -2.8% / M1 -3.5%)`, `mm=8 715/884 (80.9%, M2 -4.9%)`. Removed `sam.rs` and all `sam_*` hooks cleanly.
- **Skipped `v0.1.32` (Chunkwise WY FP32 GDN, `FRN-044`, `LAW-059`)**: Passed `diff_bits == 0` chunk invariance across `{32, 64, 128}` and beat `v0.1.31` `pre4096` by `-408.4 ms (-2.16%)` on M1 Pro, but was self-vetoed under `LAW-010` because `ContinuousBatchScheduler` prefills in `<= 16`-token chunks (`v6_bt16`).
- **M1 Pro Non-Strict `FRN-046` Physics**: `json_object_plan` (`1.21x`) and `tool_choice_none_followup` (`1.23x`) reflect M1 Pro's `14c / 181 GB/s` `B=6`/`B=1` ratio at `68.5%–71.3%` freeform acceptance; strict `json_schema` hit **`1.45x–1.67x`** on M1 Pro and **`1.97x–2.02x`** on M2 Max (`8/8` exact parity).

## 2. Historical Dual-Host Certification (`v0.1.31`)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adap=111.54` · `tool_call_read adap=123.33` · `reasoning_low=82.97 tok/s` · **`pre64=411.8 tok/s (155.4 ms)` · `pre2k=498.8 tok/s (4,106.0 ms)` · `pre4k=492.4 tok/s (8,317.7 ms)`** · `pos_64 mtp_b1=1.924 ms` · `core=10.611 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=55.73` · `tool_call_read adap=61.66` · `reasoning_low=45.20 tok/s` · **`pre64=175.3 tok/s (365.1 ms)` · `pre2k=219.6 tok/s (9,324.5 ms)` · `pre4k=217.1 tok/s (18,864.4 ms)`** · `pos_64 mtp_b1=3.634 ms` · `core=10.606 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | **`12/12 PASS`** · **`avg=127.99 tok/s`** (best `158.25`) · `mtp=730/851 (85.8%)` · `prefix_cache 81.9 ms (7.17x, parity=true)` · `core=10.116 GiB` · `swap=0.00 MB` | **`12/12 PASS`** · `avg=55.78 tok/s` (best `67.53`) · `mtp=730/851 (85.8%)` · `prefix_cache 183.8 ms (6.23x, parity=true)` · `core=10.111 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b32_64=65.661` · `b32_4k=68.594` · `b64_64=115.372` · `b64_4k=135.371` · **`b128_64=234.559 (545.7 tok/s)` · `b128_4k=245.450 ms (521.5 tok/s)`** | `b32_64=161.880` · `b32_4k=169.725` · `b64_64=301.789` · `b64_4k=316.146` · **`b128_64=557.418 (229.6 tok/s)` · `b128_4k=583.642 ms (219.3 tok/s)`** |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS 91847`** · **`pre=473.15 tok/s`** (fastest yet) · **`ttft=154.05 s`** · `dec=56.23 tok/s` · `mtp=4/4` · `core=10.617 GiB` · `swap=0.00 MB` | **`PASS 91847`** · **`pre=209.53 tok/s`** · **`ttft=347.87 s`** · `dec=19.82 tok/s` · `mtp=4/4` · `core=10.612 GiB` · `swap=0.00 MB` |
| **4-Way Concurrent (`bench_stage2c4b_concurrent`)** | `4/4+3/3+4/4` · **`conc=79.52 tok/s (1.33x)` · `dec_agg=134.54 tok/s (1.72x)`** · `starv=0` · `cow=true` · `core=11.803 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.42 tok/s (1.47x)` · `dec_agg=67.77 tok/s (1.70x)` · `starv=0` · `cow=true` · `core=10.561 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · **`warm=167.8..723.6 ms`** (max `30.84x`) · `db=0` · `core=10.629 GiB` · `swap=0.00 MB` | `12/12 PASS` · **`warm=331.1..1,490.3 ms`** (max `36.79x`) · `db=0` · `core=10.618 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=168.5..433.6 ms` (`pinned=8`) · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` · `core=10.605 GiB` | **`ALL PASS`** · `#30=373.1..852.4 ms` (`pinned=8`) · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` · `core=10.597 GiB` |

### `v0.1.31` 4-Leg Interleaved AB/BA (`v0.1.30` vs `v0.1.31`)

- **Apple M2 Max (`38c`, `96 GiB`)**:
  - `profile_stage2c3e`: `b128_p4096` `hc_dn 15.083 -> 11.922 ms (-3.160 ms)`, `full 246.980 -> 245.469 ms (-1.511 ms / -0.61%)`, `gap 24.805 -> 21.025 ms`; `b128_p64` `hc_dn 13.786 -> 12.184 ms (-1.602 ms)`, `full 234.361 -> 235.922 ms (+0.67%)`.
  - `bench_stage2c3b` real-token E2E: `pre64` **`182.0 -> 157.5 ms (-24.5 ms / -13.47%, 358.6 -> 407.7 tok/s)`**; `pre512` `1,105.8 -> 1,090.7 ms (-15.2 ms / -1.37%, 463.1 -> 469.4 tok/s)`; `pre2048` `4,121.1 -> 4,111.6 ms (-9.5 ms / -0.23%)`; `pre4096` `8,452.0 -> 8,417.4 ms (-34.6 ms / -0.41%, 484.6 -> 486.6 tok/s)`.
  - *Disclosure (ambient GPU jitter)*: Leg 3/4 of M2 Max profile AB/BA showed ~10% ambient GPU jitter across `b32`/`b64` (`b32_p64 +0.857 ms`, `b32_p4096 +2.862 ms`, `b64_p64 +6.192 ms`, `b64_p4096 +6.411 ms`), while `b32_p64 B1=65.741` beat `A1=66.498` and standalone `profile` hit `b32_p64=65.661 ms`, `b32_p4096=68.594 ms`, `b64_p64=115.372 ms`, `b64_p4096=135.371 ms`. Similarly, initial M2 Max `pi_agent` attempt-1 had identical `730/851` MTP counts at `109.30 tok/s` due to ambient load (archived out-of-repo); the clean standalone rerun recovered to `127.99 tok/s`.
- **Apple M1 Pro (`14c`, `16 GiB`, `0.00%` regression)**:
  - `profile_stage2c3e`: `b32_p64 -0.183 ms (-0.11%)`, `b32_p4096 +0.025 ms (+0.01%)`, `b64_p64 -0.023 ms (-0.01%)`, `b64_p4096 -0.016 ms (-0.01%)`, `b128_p64 -0.141 ms (-0.03%)`, `b128_p4096 -0.389 ms (-0.07%)`.
  - *Disclosure (external CI overlap)*: M1 Pro `e2e` attempt-1 (`swap_delta=36.5 MB`) and attempt-2 (`swap_delta=25.38 MB`, overlapped a live external EvonWork CI server on the 16 GiB host) are archived out-of-repo. The clean idle standalone rerun passed `swap_delta = 0.00 MB`, motivating our out-of-repo dual-host CI contention-avoidance guard (`bench_guard.py`).
- **Stage-1a / Stage-1b Findings (`LAW-057`, `LAW-058`, `OCC-041-01/02`)**:
  - Winners (`M2Max38c` ONLY, `16/16`, `diff_bits == 0`): `B=128 hc_down bt16 -> bt32` (`14.956 -> 13.358 ms`, `-1.599 ms / -10.69%`, `0` new PSOs), `B=32 dx_bt16` (`6.433 -> 5.669 ms`, `-0.764 ms / -11.88%`), `B=64 dx_bt16` (`8.146 -> 7.737 ms`, `-0.409 ms / -5.03%`).
  - Killed/Pruned: `M1Pro14c` direct-X `hc_down` (`0/16` all 6 pairs), M2 Max `dx_bt64` (`+16.09%, 0/16`), `16x128_4sg` (`+25.8%..+29.3%`), `32x128_8sg` (regressed `K<=2048`), and **MoE `32x16` MMA (`LAW-058` `DEAD_END`, `0/16` all 10 pairs both chips, `+11%..+36.9%`)**.

### `v0.1.30` Historical Dual-Host Baseline (`BATCH_MAX = 128`, `199` PSOs)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adap=110.99` · `tool_call_read adap=123.89` · `reasoning_low=89.63 tok/s` · **`pre2k=503.7 tok/s (4,066.2 ms)` · `pre4k=486.6 tok/s (8,417.8 ms)`** · `pos_64 mtp_b1=1.918 ms` · `core=10.612 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=56.50` · `tool_call_read adap=61.78` · `reasoning_low=45.37 tok/s` · **`pre2k=219.4 tok/s (9,333.2 ms)` · `pre4k=216.9 tok/s (18,882.9 ms)`** · `pos_64 mtp_b1=3.679 ms` · `core=10.606 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | **`12/12 PASS`** · **`avg=128.73 tok/s`** (best `164.33`) · `mtp=730/851 (85.8%)` · `prefix_cache 77.2 ms (7.14x, parity=true)` · `core=10.117 GiB` · `swap=0.00 MB` | **`12/12 PASS`** · `avg=55.89 tok/s` · `mtp=730/851 (85.8%)` · `core=10.111 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e`** | `b64_4k=136.645` · **`b128_64=234.247 (546.4 tok/s)` · `b128_4k=250.003 ms (512.0 tok/s)`** | `b64_4k=316.254` (scalar-gated partial tail)* · **`b128_64=557.164 (229.7 tok/s)` · `b128_4k=583.081 ms (219.5 tok/s)`** |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS 91847`** · **`pre=466.08 tok/s`** · **`ttft=156.39 s (-13.83 s)`** · `dec=71.90 tok/s` · `mtp=4/4` · `core=10.617 GiB` · `swap=0.00 MB` | **`PASS 91847`** · **`pre=209.52 tok/s`** · **`ttft=347.88 s (-17.41 s)`** · `dec=22.09 tok/s` · `mtp=4/4` · `core=10.612 GiB` · `swap=0.00 MB` |
| **4-Way Concurrent (`bench_stage2c4b_concurrent`)** | `4/4+3/3+4/4` · **`conc=80.54 tok/s (1.41x)` · `dec_agg=136.94 tok/s (1.81x)`** · `starv=0` · `cow=true` · `core=11.803 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.46 tok/s (1.47x)` · `dec_agg=67.81 tok/s (1.71x)` · `starv=0` · `cow=true` · `core=10.562 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · **`warm=175.4..690.6 ms`** (max `34.13x`) · `db=0` · `tenant_iso=PASS` · `core=10.629 GiB` · `swap=0.00 MB` | `12/12 PASS` · **`warm=337.4..1,490.2 ms`** (max `37.13x`) · `db=0` · `tenant_iso=PASS` · `core=10.618 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=156.9..414.3 ms` (`pinned=8`) · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` · `core=10.609 GiB` | **`ALL PASS`** · `#30=369.8..847.6 ms` (`pinned=8`) · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` · `core=10.602 GiB` |

### `v0.1.30` 4-Leg Interleaved AB/BA (`v0.1.29` vs `v0.1.30`)

- **Apple M2 Max (`38c`, `96 GiB`)**:
  - `bench_stage2c3b` real-token E2E: `pre2048` `4,395.1 -> 4,065.8 ms` (**`466.5 -> 503.9 tok/s`, `-329.3 ms / -7.49%`, `+8.02%` tok/s**); `pre4096` `9,027.3 -> 8,391.9 ms` (**`453.9 -> 488.2 tok/s`, `-635.5 ms / -7.04%`, `+7.56%` tok/s**, peak `494.5 tok/s`); `core 10.572 -> 10.613 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `2×b64_p4096 -> b128_p4096` **`263.256 -> 247.968 ms (-15.288 ms / -5.81%, 486.2 -> 516.2 tok/s)`**; `2×b64_p64 -> b128_p64` **`239.388 -> 237.245 ms (-2.143 ms / -0.90%, 534.7 -> 539.5 tok/s)`**.
- **Apple M1 Pro (`14c`, `16 GiB`, zero-jitter `<0.02%`)**:
  - `bench_stage2c3b` real-token E2E: `pre512` `2,443.5 -> 2,334.9 ms` (**`209.6 -> 219.3 tok/s`, `-108.7 ms / -4.45%`**); `pre2048` `9,775.0 -> 9,328.9 ms` (**`209.5 -> 219.6 tok/s`, `-446.2 ms / -4.56%`**); `pre4096` `19,762.6 -> 18,869.0 ms` (**`207.3 -> 217.1 tok/s`, `-893.6 ms / -4.52%`, `+4.74%` tok/s**); `core 10.566 -> 10.606 GiB`, `swap_delta = 0.00 MB`.
  - `profile_stage2c3e`: `2×b64_p4096 -> b128_p4096` **`611.601 -> 583.975 ms (-27.625 ms / -4.52%, 209.3 -> 219.2 tok/s)`**; `2×b64_p64 -> b128_p64` **`582.821 -> 557.327 ms (-25.494 ms / -4.37%, 219.6 -> 229.7 tok/s)`**.
- **Disclosures (`LAW-056`, `PRIN-EXPLAIN`)**:
  - *Partial-tail MMA gate (`n_tok == BATCH_MAX`)*: Attempt-1 M2 Max `eval_pi_agent_native` failed `prefix_cache_multiturn` (`11/12`, `cached=212/237`, `parity=false`) because gating MMA on `n_tok >= 64` sent partial tail chunks (`84` vs `109`) down mismatched hot-expert buckets. Tightening all 8 guards strictly to `n_tok == BATCH_MAX` (`128`) restored `12/12 PASS (parity=true)` on both hosts with zero loss on full `B=128` prefill chunks (*cost*: M1 Pro synthetic partial-tail `b64_p4096` uses scalar `5N`/`5P`: `306.027 -> 316.254 ms`).
  - *Latency conservation*: M1 Pro `profile b128_p4096` savings (`-27.625 ms / 128 tok`) matches `32×128` E2E `pre4096` savings (`-893.6 ms = -27.93 ms / 128 tok`, `<1.1%` gap).

### `v0.1.29` Historical Dual-Host Baseline (`BATCH_MAX = 64`, `199` PSOs)

- **M2 Max**: `pre4k 464.9 tok/s (8,810.5 ms)`, `64K 170.22 s (428.21 tok/s)`, `pi_agent 12/12 (118.63 tok/s)`, `concurrent 73.39 / 122.99 dec_agg`, `ttft 364.8..825.1 ms`, `core 10.076–11.764 GiB`, `swap=0.00 MB`.
- **M1 Pro 16G**: `pre4k 207.3 tok/s (19,758.8 ms)`, `64K 365.29 s (199.54 tok/s)`, `pi_agent 12/12 (56.21 tok/s)`, `concurrent 38.62 / 68.43 dec_agg`, `ttft 716.8..1,650.8 ms`, `core 10.071–10.580 GiB`, `swap=0.00 MB`.

### `v0.1.29` 4-Leg Interleaved AB/BA (`v0.1.28` vs `v0.1.29`)

- **Apple M1 Pro (`14c`, `16 GiB`, zero-jitter)**: `b64_p4096` `L1=307.995, L2=305.814, L3=306.039, L4=308.094` -> **`308.045 -> 305.926 ms (-2.118 ms / -0.69%)`** (`router+shexp: 12.590 -> 11.824 ms [-0.765 ms / -6.08%]`, `hc_up_mix: 9.934 -> 9.237 ms [-0.697 ms / -7.02%]`, `gdn_qkvz+ba -0.136 ms`, `qsa_qkv -0.075 ms`, `qsa_out -0.027 ms`); `b64_p64` `L1=293.346, L2=291.485, L3=291.703, L4=293.634` -> **`293.490 -> 291.594 ms (-1.896 ms / -0.65%)`**; `b32_p4096 -0.029 ms (-0.02%)`; `b32_p64 -0.023 ms (-0.01%)`; `b8_p4096 +0.042 ms`; `b8_p64 +0.055 ms`; `b3_p64 -0.101 ms`; `b2_p64 -0.132 ms`; `b1_p64 -0.005 ms`.
- **Apple M2 Max (`38c`, `96 GiB`, all 4 legs disclosed)**: `b64_p4096` `L1=131.769, L2=132.568, L3=131.817, L4=135.124` -> **`133.447 -> 132.193 ms (-1.254 ms / -0.94%)`** (`router+shexp: 4.878 -> 4.318 ms [-0.560 ms / -11.48%]`, `hc_up_mix: 4.277 -> 3.938 ms [-0.338 ms / -7.91%]`, `qsa_qkv: 4.177 -> 3.942 ms [-0.235 ms / -5.64%]`); *(disclosure: ambient jitter affected M2 Max `b64_p64 [A=112.007/129.448]`, `b32`, `b8`, and `e2e p4096 [464.9 tok/s]`; first back-to-back M1 Pro run hit OS background swap noise before standalone `0.00 MB` re-run)*.

### `v0.1.28` 4-Leg Interleaved AB/BA (`v0.1.27` vs `v0.1.28`)

- **Apple M1 Pro (`14c`, `16 GiB`, zero-jitter `0.06 ms`!)**: `b64_p64` `L1=306.346, L2=293.528, L3=293.590, L4=306.237` -> **`306.291 -> 293.559 ms (-12.732 ms / -4.16%, 209.0 -> 218.0 tok/s)`**; `b64_p4096` `L1=320.604, L2=308.054, L3=308.125, L4=320.503` -> **`320.554 -> 308.089 ms (-12.464 ms / -3.89%, 199.7 -> 207.7 tok/s)`**; `b32_p64` `-0.064 ms (-0.04%)`; `b32_p4096` `-0.106 ms (-0.06%)`; `b8_p64` `+0.248 ms`; `b8_p4096` `+0.158 ms`; `b3_p64` `-0.055 ms`; `b2_p64` `-0.279 ms`; `b1_p64` `+0.420 ms`.
- **Apple M2 Max (`38c`, `96 GiB`, all 4 legs disclosed)**: `b64_p4096` `L1=137.622, L2=134.162, L3=135.590, L4=138.230` -> **`137.926 -> 134.876 ms (-3.050 ms / -2.21%)`**; `b64_p64` `128.325 -> 128.533 (+0.207 ms / +0.16%)`; `b32_p4096` `75.070 -> 75.092 (+0.022 ms)`; `b32_p64` `69.701 -> 71.918 (+2.217 ms)`; `b1_p64` `-0.040 ms`; `b2_p64` `-0.103 ms`; `b3_p64` `-0.503 ms`; *(disclosure: Leg 3 brief ambient spike on `b8_p64=35.776 ms`, `b8_p4096=33.747 ms`)*.
- **Disclosures & Latency Conservation (`PRIN-EXPLAIN`)**:
  - *M1 Pro `ttft_harnesses` standalone rerun*: An earlier back-to-back run right after `64K` + `pi_agent` passed `12/12 db=0` with `15.25 MB` daemon swap noise; the clean standalone rerun recorded here hit `12/12 db=0` and `swap_delta=0.00 MB`.
  - *M1 Pro `profile_stage2c3e` `gap_ms` (`27.715 -> 33.721 ms`)*: Not a barrier regression — `profile_stage2c3e` replays Layer 39's heavily Zipfian `exp_ids` across all 40 layers when timing isolated `moe_gu`/`moe_dn` (`-16.56 ms` isolated), whereas `full_ms` runs all 40 real layers (`~-10.4 ms` MoE + `-2.061 ms` `hc_down bt32` = `-12.464 ms`, matching AB/BA).
  - *64K needle formatting delta*: Output changed from `**91847**` (`7` tokens, `mtp=5/5`) in `v0.1.27` to `91847` (`5` tokens, `mtp=4/4`) in `v0.1.28` due to FP32 accumulation reordering across `72,890` tokens; both hosts still `PASS 91847` with `100%` MTP acceptance (`4/4`).
- **Stage-1 v3 Prunes (`PRIN-OCCAM`)**: Rejected `dn_xs_mma_16x8`, `dn_xs_mma_32x8` (`15.62 KiB`, `-0.14..-0.17 ms`), `gu_1s_mma_32x8` (`0/16` both chips), and `gu_1m_mma_32x8` (`0/16` both chips).

## 3. Historical Baseline Summary (`v0.1.27` Prior Release)

| Suite | Apple M2 Max (`38c`, `96 GiB`, Metal 3.2, `346.48 GB/s` ceil) | Apple M1 Pro (`14c`, `16 GiB`, Metal 4, `180.58–181.87 GB/s` ceil) |
| :--- | :--- | :--- |
| **`bench_stage2c3b` (E2E)** | `12/12` parity · `coding_lru adap=118.04` · `tool_call_read adap=121.33` · `reasoning_low=84.54 tok/s` · **`pre4k=444.9 tok/s (9,207.5 ms)`** · `pos_64 mtp_b1=1.984 ms` · `core=10.571 GiB` · `swap=0.00 MB` | `12/12` parity · `coding_lru adap=56.14` · `tool_call_read adap=62.09` · `reasoning_low=45.34 tok/s` · **`pre4k=197.7 tok/s (20,718.6 ms)`** · `pos_64 mtp_b1=3.678 ms` · `core=10.566 GiB` · `swap=0.00 MB` |
| **`eval_pi_agent_native`** | `12/12 PASS` · avg **`119.94 tok/s`** (best `156.22`) · `mtp=733/852 (86.0%)` · `core=10.077 GiB` · `swap=0.00 MB` | `12/12 PASS` · avg **`55.23 tok/s`** (best `67.61`) · `mtp=733/852 (86.0%)` · `core=10.071 GiB` · `swap=0.00 MB` |
| **`profile_stage2c3e` (`leg2`)** | `b1=11.770` · `b3=17.388` · `b8_64=28.549` · `b32_64=68.041` · `b32_4k=74.042` · **`b64_64=132.505` · `b64_4k=133.118 ms`** | `b1=22.140` · `b3=41.121` · `b8_64=63.920` · `b32_64=162.059` · `b32_4k=169.850` · **`b64_64=306.174` · `b64_4k=320.516 ms`** |
| **`eval_longctx_64k` (`72,890` tok)** | **`PASS **91847**`** · **`pre=429.68 tok/s`** · **`ttft=169,635.9 ms` (`-27.33 s / +16.1%`)** · **`dec=88.51 tok/s`** · `mtp=5/5` · `core=10.578 GiB` · `swap=0.00 MB` | **`PASS **91847**`** · **`pre=192.00 tok/s`** · **`ttft=379,641.4 ms` (`-27.23 s / +7.2%`)** · `dec=28.96 tok/s` · `mtp=5/5` · `core=10.572 GiB` · `swap=0.00 MB` |
| **`bench_stage2c4b_concurrent`** | `4/4+3/3+4/4` · `conc=78.70 tok/s (1.30x)` · `dec_agg=129.40 tok/s (1.63x)` · `starv=0` · `cow=true` · `core=11.763 GiB` · `swap=0.00 MB` | `4/4+3/3+4/4` · `conc=38.51 tok/s (1.43x)` · `dec_agg=67.90 tok/s (1.70x)` · `starv=0` · `cow=true` · `core=10.520 GiB` · `swap=0.00 MB` |
| **`bench_ttft_harnesses`** | `12/12 PASS` · `warm=373.5..871.4 ms` (max `32.18x`) · `db=0` · `tenant_iso=PASS` · `core=10.592 GiB` · `swap=0.00 MB` | `12/12 PASS` · `warm=733.6..1,697.6 ms` (max `36.53x`) · `db=0` · `tenant_iso=PASS` · `core=10.583 GiB` · `swap=0.00 MB` |
| **`eval_evonwork_lts_issues` (`#30..#34`)** | **`ALL PASS`** · `#30=145.7..285.0 ms` · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` (`38/40`, `112.19 tok/s`) · `core=10.566 GiB` | **`ALL PASS`** · `#30=301.3..554.5 ms` · `#31=OK` · `#32=27/27 + 1/1 restart` · `#33=OK` · `#34=OK` (`38/40`, `53.76 tok/s`) · `core=10.577 GiB` |

### `v0.1.27` 4-Leg AB/BA (`v0.1.26` ref vs `v0.1.27`, `bt16` + `CAP_5P=3` + `eff_splits` + `selvec_1tg` fix)

- **Apple M1 Pro (`14c`, `16 GiB`, zero-jitter)**: `b1_p64` `22.175 -> 22.126 ms (-0.048 ms / -0.22%)`, `b2_p64` `31.612 -> 31.504 ms (-0.109 ms / -0.34%)`, `b3_p64` `40.925 -> 40.989 ms (+0.063 ms / +0.15%)`, `b8_p64` `63.713 -> 63.832 ms (+0.119 ms / +0.19%)`, `b8_p4096` `66.640 -> 66.750 ms (+0.110 ms / +0.17%)`, `b32_p64` **`163.043 -> 162.105 ms (-0.938 ms / -0.58%)`**, `b32_p4096` **`171.029 -> 169.873 ms (-1.156 ms / -0.68%)`**, `b64_p64` **`306.294 ms (208.9 tok/s)`** (`-19.79 ms / -6.07%` vs `2×b32`), `b64_p4096` **`320.585 ms (199.6 tok/s)`** (`-21.47 ms / -6.28%` vs `2×b32`).
- **Apple M2 Max (`38c`, `96 GiB`, all 4 legs disclosed)**: `b1_p64` `11.793 -> 11.709 (-0.084 ms / -0.72%)`, `b2_p64` `14.260 -> 14.448 (+0.189 ms / +1.32%)`, `b3_p64` `18.369 -> 17.956 (-0.413 ms / -2.25%)`, `b8_p64` `28.723 -> 29.877 (+1.154 ms / +4.02%)`, `b8_p4096` `29.834 -> 33.023 (+3.189 ms / +10.69%; B1=29.229, B2=36.818)`, `b32_p64` `69.486 -> 73.269 (+3.784 ms / +5.45%; B1=68.041, B2=78.498)`, `b32_p4096` `75.427 -> 75.809 (+0.382 ms / +0.51%; A1=75.883, A2=74.971, B1=74.042, B2=77.577)`, `b64_p64` **`132.523 ms (482.9 tok/s)`** (`B1=132.505, B2=132.540`), `b64_p4096` **`135.530 ms (472.2 tok/s)`** (`B1=133.118, B2=137.942`; `-15.32 ms / -10.16%` vs `2×b32_p4096`).
- **Historical `v0.1.27` Issue `#37` Cold Prefill Tracking**: At `v0.1.27` M2 Max `64K` prefill rate (`429.68 tok/s`), projected uncached `27.7K` cold prefill was `~64.47 s` (`~58.66 s` at `b64_p4096` `472.2 tok/s`; `~76.26 s` for `32K`), down from `~79 s` on `v0.1.25-lts`. Subsequent releases `v0.1.28` (`b64_p4096 486.2 tok/s`) and `v0.1.29` (`b64_p4096 487.6 tok/s`, `64K 428.21 tok/s`) continued closing the gap.
- **Documented Falsifications**: (1) `MTLBarrierScopeBuffers` reverted after proving `selvec_1tg` cross-SG WAR race (Bug #6) caused TTFT nondeterminism (`Prefill 4096` jumped `430.5 -> 454.9 tok/s` when reverted); (2) `hc_down bt32` (`<4u, 4u>`) caused single-wave TG starvation at `B=32` (`33` TGs) hidden by unbarriered `bench_cb` (`gap +15.98 -> +21.99 ms` on M1 Pro), replaced by `bt16` (`66` TGs, `gap=16.07 ms`); (3) `CAP_5P = 6u` vs `3u` showed `<= 0.5 ms` diff on M1 Pro, keeping `CAP_5P = 3u`.

## 4. Pure-Rust Evolution Milestones (`v0.1.17` – `v0.1.33`)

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
| **`v0.1.27`** | `BATCH_MAX=64` (`3` `_b64` `4sg2` MMA kernels, `hc_down bt16`, `moe_grp 24 KiB`, `CAP_5P=3`, `-1` pruned `shexp_down_q8_0_mma_b32`) + `eff_splits` invariance + 6 real GPU bug fixes (incl. `selvec_1tg` cross-SG WAR race) | **`-27.33 s / +16.1%` M2 Max 64K TTFT (`169.6 s`!)**, **`-27.23 s / +7.2%` M1 Pro 64K TTFT**, `pre4k 444.9 / 197.7 tok/s`, `b32_p4096 -1.156 ms` M1 Pro AB/BA, `b64_p4096 472.2 / 199.6 tok/s`, `BatchPipelines: 78` (`195` PSOs) |
| **`v0.1.28`** | Cold Prefill Phase 2 (`FRN-034..036`): `IQ2_XXS` `32x8` FP32 MoE MMA (`dn` 32L + `gu` 16L, `c>=6`, `n_tok==64`), chip-specialized `hc_down Q8_0 bt32` (`M1Pro14c` only), zero-atomic deterministic SIMD stable scatter (`ushort sg_cnt[16][256]`, `LAW-054`, `0` extra scratch bytes) | **`pre4k 469.0 (+5.4%) / 206.0 (+4.2%) tok/s`**, **`b64_p4096 -3.050 ms (-2.21%)` M2 Max / `-12.464 ms (-3.89%)` M1 Pro AB/BA**, **`-11.95 s` M1 Pro 64K TTFT**, `12/12 db=0` TTFT, `Moe 45 / Batch 79` (`198` PSOs) |
| **`v0.1.29`** | Cold Prefill Phase 3 (`FRN-037..038`, `LAW-027`, `LAW-055`): `shexp_down Q8_0 32x64_k64_b64` (`8.50 KiB`, `gy=1`, `diff_bits==0`) + direct `thread_elements()` epilogues on `mm_{q4_k,q5_k}_b64` & `hc_up_mix_b64` (`-560` barriers [`-640` combined] / `-3,200` stores combined, `0` extra scratch bytes) | **`b64_p4096 -1.254 ms (-0.94%)` M2 Max / `-2.118 ms (-0.69%)` M1 Pro AB/BA**, **`router+shexp -11.48% / -6.08%`**, **`hc_up_mix -7.91% / -7.02%`**, **`-2.41 s` M1 Pro 64K TTFT**, `12/12 db=0` TTFT, `Batch 80` (`199` PSOs) |
| **`v0.1.30`** | Cold Prefill Phase 4 (`FRN-040`, `LAW-056`): `BATCH_MAX=128`, `QSA_CHUNK_MAX=64` (`2×64` wave chunking, `~21.6 MiB` saved), `0` new PSOs (`199` total), in-place 4-pass zero-atomic deterministic stable scatter (`ushort sg_cnt[32][256]`, `48 KiB moe_grp`), 2D `uint2 tg` on `b64` dense kernels, strict `n_tok == BATCH_MAX` MoE MMA tail parity gate | **`pre4k -635.5 ms (-7.04%, +7.56% tok/s)` M2 Max / `-893.6 ms (-4.52%, +4.74% tok/s)` M1 Pro AB/BA**, **`64K 156.39 s (-13.83 s)` / `347.88 s (-17.41 s)`**, `pi_agent 12/12`, `12/12 db=0` TTFT, `swap_delta=0.00 MB` |
| **`v0.1.31`** | `hc_down Q8_0` chip specialization (`FRN-042`, `LAW-057`, `+1` PSO -> `200` total, `Batch=81`, `0 B` extra scratch): `M2Max38c` uses `bt32` for `n_tok>=65` (`0` new PSOs) + direct-X `dx_bt16` (`4.50 KiB`, `4->2` SG-private barriers/ib, `diff_bits==0`) for `n_tok=9..=64`; `M1Pro14c` unchanged; MoE `32x16` falsified (`LAW-058`, `0/16` both chips) | **M2 Max `b128_p4096 hc_dn -3.160 ms` / `full -1.511 ms (-0.61%)`, E2E `pre64 -24.5 ms (-13.47%)`, `64K 473.15 tok/s (154.05 s)`, `pi_agent 127.99 tok/s (12/12)`**; **M1 Pro `0.00%` reg across all 6 shapes**; `swap_delta=0.00 MB` |

## 5. Reproduction Commands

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
