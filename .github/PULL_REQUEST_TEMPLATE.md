## Summary
<!-- Concise summary of changes and motivation. Link issue with Closes #N or Refs #N. -->

## Type of Change
- [ ] `feat` (new capability / kernel / endpoint)
- [ ] `perf` (verified optimization with dual-host A/B benchmark)
- [ ] `fix` (bug / correctness / safety fix)
- [ ] `docs` / `chore` / `test`

## Hard Invariant Gate (Required)
- [ ] `make fmt` passed
- [ ] `make clippy` (`-D warnings`) passed
- [ ] `make metal-check` (`-std=metal3.2 -Wall -Wextra -Werror` on all 8 `.metal` shaders) passed
- [ ] `make test` passed (including Metal GPU parity & `lts_evonwork_contract` `4/4`)
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passed
- [ ] No personal absolute paths, tokens, or model weights committed
- [ ] Every `unsafe` block includes a `// SAFETY:` comment
- [ ] Frozen `evonwork-v1` contract and `.github/workflows/*.yml` owner gates preserved
- [ ] **Release doc parity (`PRIN-DOC-SYNC`)**: relevant docs, `CHANGELOG.md`, `experiments/manifest.json`, and links match live code & telemetry (`0` stale claims)

## Dual-Host Performance & Accuracy Evidence (if touching kernels, KV, MTP, or sampling)
- Apple M2 Max (`38c/96G`) Active Core: `_____ GiB` (cap: `<= 12.0 GiB`), Swap Delta: `_____ MB` (`0.00 MB`)
- Apple M1 Pro (`14c/16G`) Active Core: `_____ GiB` (cap: `<= 12.0 GiB`), Swap Delta: `_____ MB` (`0.00 MB`)
- `bench_stage2c3b`: `__/12` parity | `eval_pi_agent_native`: `__/12` (`___/852` MTP)
- `eval_longctx_64k`: `PASS **91847**` (`mtp=5/5`) on both hosts
- `bench_stage2c4b_concurrent`: `4/4+3/3+4/4`, `starv=0`, `cow=true`
- `bench_ttft_harnesses`: `__/12 < 2,000 ms`, `db=0`, `tenant_iso=PASS`
- `presence_penalty`: `0.0` for coding-agent presets
